"""M30：`AZAI_POSPIN=ppo` —— **用 PPO 策略给阶段 1（类仲裁）出候选菜单**。

## 为什么需要（架构）

现役搜索管线是两段式：

| 段 | 做什么 | 现役实现 |
|---|---|---|
| **阶段 1** | 决定"考虑哪些**类**（以及每个类的哪些**位置**）" | `AZAI_POSPIN=mc_quiet`（安静 rollout 仲裁，实测 **330 ms/决策**）|
| **阶段 2** | 在候选菜单上打分选优 | `FlatRolloutGreedy` / `SparseUcbTree`（**本模块一行不碰**）|

这个文件只替换**阶段 1 的菜单来源**：用 PPO 的类分布**top-k 类**（默认 1）在该类的
位置候选上展开 top-K 格 / 候选塔，再加一个 HOLD。

* 阶段 1 成本：PPO 前向 **~3 ms**（比 mc_quiet 的 330 ms 便宜两个数量级），
  加上"建塔/闪电用 s1hp 打分"的 ~107/~67 ms（只在被选中的类是 0/17 时付）；
* 阶段 2 **完全不动**（同一份 `candidate_fn` 通道，见 `bundle_mcts.py:648-669`）。

## 复用而非重写

* 类分布：与 `ppo_v3_ai.PpoDecider.__call__` 同一条前向（`default_feat` + `available_classes`
  + `masked_log_softmax`）；
* 位置候选：直接调 `ppo_v3_pos` 的现成函数
  （`_bundles_for_class` / `score_cells_s1hp` / `_op_to_pos` / `make_build_op`），不另写一套；
* ⚠️ 不做"位置层的 rollout/UCB"（那是被否掉的方案）：位置候选只是**候选**，由阶段 2 打分。

## 缓存

`candidate_fn` 在**每个被展开的树节点**上都会被调用；s1hp 建塔打分 107 ms ⇒ 不缓存会爆炸。
按"局面指纹"（player/round/coins/塔数/蚂蚁数/base hp）缓存，命中率极高（HOLD 之后局面不变）。
`AZAI_POSPIN_PPO_BUILD_SCORE=catalog` 可切到"不跑 s1hp"的快档（~3 ms/决策）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_cls_prior import actor_observation

DEFAULT_CKPT = "training_history/ppo_v3_m5_long/iter0200.pt"
LIGHT_QDISTILL_TOPK = 24
MACRO_EXTRA_CKPT_SHA256 = "09b3957aa35e9ef0ca572855466fac6a0fe245cba72651d13f5a8d612efa2bd1"


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _resolve(path: str) -> str:
    """相对路径按**仓库根**解析（bridge 的 cwd 不一定是仓库根 —— 踩过）。"""
    p = Path(str(path))
    return str(p if p.is_absolute() else (_REPO_ROOT / p))


def _fingerprint(state: Any, player: int) -> tuple:
    """局面指纹（便宜、且**足够区分树里不同深度的节点**）。

    ⚠️ **2026-11-20 血案**：最初只放 (player/round/coins/塔数/蚂蚁数/hp)，结果同一决策下的
    "在建 A 格" 与 "在建 B 格" 两个兄弟节点**指纹相同** ⇒ 第二个节点拿到第一个节点的缓存菜单
    ⇒ 菜单里的建塔格在那个局面已**被占** ⇒ 引擎判非法（两局 `verdict=illegal_strict`，实验作废）。
    ⇒ 现在把**双方所有塔的 (x, y, 类型)** 也放进指纹（塔只有 0-3 座，成本可忽略）。
    """
    p = int(player)
    try:
        hp = (int(state.bases[0].hp), int(state.bases[1].hp))
    except Exception:                                     # noqa: BLE001
        hp = (-1, -1)
    towers = []
    for pl in (0, 1):
        try:
            towers.append(tuple(sorted((int(t.x), int(t.y), int(t.tower_type))
                                       for t in state.towers_of(pl))))
        except Exception:                                 # noqa: BLE001
            towers.append(())
    coins = np.asarray(state.coins)
    return (p, int(getattr(state, "round_index", -1)),
            int(coins[0]), int(coins[1]),
            len(state.ants_of(p)), len(state.ants_of(1 - p)), hp,
            towers[0], towers[1])


class PpoMenu:
    """把"局面 → 候选 bundle 列表"包起来（`bundle_mcts.candidate_fn` 的签名）。"""

    def __init__(self, ckpt: str = DEFAULT_CKPT, *, topk_cls: int = 1, k_pos: int = 8,
                 build_score: str = "s1hp", stats_dim: int | None = None,
                 posnet_ckpt: str = "", posnet_classes: Sequence[int] = (0, 17),
                 light_qdistill_ckpt: str = "", macro_extra_mode: str | None = None,
                 macro_extra_ckpt: str | None = None,
                 macro_extra_sha256: str | None = None) -> None:
        self.ckpt, self.topk_cls, self.k_pos = str(ckpt), int(topk_cls), int(k_pos)
        self.build_score = str(build_score).strip().lower()
        self._stats_dim = stats_dim
        self._pol = None
        self._posnet_ckpt = str(posnet_ckpt)
        self._posnet_classes = frozenset(int(c) for c in posnet_classes)
        self._posnet = None
        self.light_qdistill_ckpt = str(light_qdistill_ckpt).strip()
        self._light_qdistill = None
        if self.light_qdistill_ckpt and self._posnet_ckpt and 17 in self._posnet_classes:
            raise ValueError("AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT conflicts with "
                             "AZAI_POSPIN_PPO_POSNET_CKPT for cls 17; disable cls 17 in "
                             "AZAI_POSPIN_PPO_POSNET_CLASSES or unset one checkpoint")
        self._feat = None
        self._macro: tuple[int, ...] = ()
        self._cache: dict[tuple, list] = {}
        # The class log probabilities are retained only for the opt-in flat
        # score bonus. They come from the same masked forward as this menu.
        self._class_logp_bonus_enabled = (
            float(os.environ.get("AZAI_FLAT_CLASS_LOGP_BONUS_HP", "0") or 0.0) != 0.0)
        self._class_log_probs_by_state: dict[tuple, dict[int, float]] = {}
        self.n_calls = self.n_hit = 0
        self.n_empty = 0            # 菜单生成失败/为空的次数（**护栏**：应为 0）
        self.n_filtered = 0         # 被 can_apply 第二道防线滤掉的候选数（**护栏**：应很小）
        # **M47**（2026-11-22）：是否在菜单末尾补一个 HOLD 空束。
        #   `AZAI_POSPIN_PPO_HOLD=0` ⇒ **不补**（阶段 2 只能执行 PPO 想的那一类，没有退路）。
        #   动机：回放测（`docs/diag_ppo_argmax_vs_exec_20261122.md`）发现
        #   阶段 2 否决了 **58.0%** 的 PPO 决定、其中 **93.9% 是"PPO 说卖塔、阶段 2 改成 HOLD"**
        #   ⇒ 必须回答"M44 的 16/16 到底是 PPO 的功劳还是阶段 2 的功劳"。
        #   ⚠️ 语义边界：不补 HOLD 后若其它候选**全被合法性过滤** ⇒ `bundles=[]` ⇒
        #   上层**回退到原采样路径**（那条路照样能 HOLD）⇒ 必须看 `n_empty` 才知道测到了什么。
        self.add_hold = (os.environ.get("AZAI_POSPIN_PPO_HOLD", "1").strip() != "0")
        self.n_hold_added = 0       # 实际补了几次 HOLD（`add_hold=1` 时才是非零）
        self.n_hold_top1 = 0        # **只**因为"PPO 自己 top-1 是 HOLD"而补的次数（仅 `add_hold=0` 时有意义）
        # C022: opt-in counterfactual menu when PPO's legal top-1 is HOLD and
        # the exact masked runner-up is BUILD_BASIC. Default-off preserves C002.
        self.hold_runnerup_build = (
            os.environ.get("AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD", "0").strip() == "1")
        self.n_hold_build_runnerup_eligible = 0
        self.n_hold_build_runnerup_added = 0
        self.n_hold_build_runnerup_positions = 0
        self.build_extra_mode = os.environ.get("AZAI_POSPIN_PPO_BUILD_EXTRA_MODE", "off").strip().lower()
        if self.build_extra_mode not in ("off", "learned", "s1hp_next"):
            raise ValueError(f"invalid AZAI_POSPIN_PPO_BUILD_EXTRA_MODE={self.build_extra_mode!r}")
        self.build_extra_ckpt = _env("AZAI_POSPIN_PPO_BUILD_EXTRA_CKPT", "").strip()
        self.build_extra_sha256 = _env("AZAI_POSPIN_PPO_BUILD_EXTRA_SHA256", "").strip().lower()
        self._build_extra_model = None
        self._build_extra_torch = None
        if self.build_extra_mode != "off":
            if self.topk_cls != 1 or not self.add_hold or self.hold_runnerup_build:
                raise RuntimeError("C033 BUILD extra requires top1 class, standard HOLD, and HOLD-runner-up-build off")
            if self._posnet_ckpt or self.light_qdistill_ckpt:
                raise RuntimeError("C033 BUILD extra requires the unmodified C002 S1HP position menu")
            if self.build_extra_mode == "learned":
                if not self.build_extra_ckpt:
                    raise RuntimeError("learned BUILD extra requires AZAI_POSPIN_PPO_BUILD_EXTRA_CKPT")
                if self.build_extra_sha256 != "aca1a43116b5aa61d5eb526efbc01a56cb0ed086f42c219c730ce04b3f1d547e":
                    raise RuntimeError("learned BUILD extra checkpoint SHA256 is not the pinned provisional model")
        self.macro_extra_mode = (os.environ.get("AZAI_POSPIN_PPO_MACRO_EXTRA_MODE", "off").strip().lower()
                                 if macro_extra_mode is None else str(macro_extra_mode).strip().lower())
        if self.macro_extra_mode not in ("off", "learned", "build_first"):
            raise ValueError(f"invalid AZAI_POSPIN_PPO_MACRO_EXTRA_MODE={self.macro_extra_mode!r}")
        self.macro_extra_ckpt = (os.environ.get("AZAI_POSPIN_PPO_MACRO_EXTRA_CKPT", "").strip()
                                 if macro_extra_ckpt is None else str(macro_extra_ckpt).strip())
        self.macro_extra_sha256 = (os.environ.get("AZAI_POSPIN_PPO_MACRO_EXTRA_SHA256", "").strip().lower()
                                   if macro_extra_sha256 is None else str(macro_extra_sha256).strip().lower())
        self._macro_extra_model = None
        self._macro_extra_meta = None
        if self.macro_extra_mode != "off":
            if self.topk_cls != 1 or not self.add_hold or self.hold_runnerup_build:
                raise RuntimeError("C036 requires C002 top1, standard HOLD, and HOLD-runner-up-build off")
            if self.build_extra_mode != "off" or self._posnet_ckpt or self.light_qdistill_ckpt:
                raise RuntimeError("C036 requires the unmodified C002 position menu; disable C033/position overrides")
            if not self.macro_extra_ckpt:
                raise RuntimeError("C036 requires AZAI_POSPIN_PPO_MACRO_EXTRA_CKPT")
            if self.macro_extra_sha256 != MACRO_EXTRA_CKPT_SHA256:
                raise RuntimeError("C036 proposal checkpoint SHA256 is not the pinned locked-epoch checkpoint")
            import hashlib
            macro_path = Path(_resolve(self.macro_extra_ckpt))
            if not macro_path.is_file():
                raise FileNotFoundError(f"C036 proposal checkpoint not found: {macro_path}")
            actual_sha = hashlib.sha256(macro_path.read_bytes()).hexdigest()
            if actual_sha != self.macro_extra_sha256:
                raise RuntimeError(f"C036 proposal checkpoint SHA mismatch: {actual_sha}")
            print(f"[pospin=ppo] C036 macro_extra={self.macro_extra_mode} ckpt={macro_path} sha256={actual_sha}",
                  file=sys.stderr, flush=True)
        self.n_macro_extra_eligible = 0
        self.n_macro_extra_added = 0
        self.n_macro_extra_unavailable = 0
        self.n_macro_extra_model_forwards = 0
        self.macro_extra_class_counts: dict[int, int] = {}
        self.macro_extra_times_ms: list[float] = []
        self.macro_extra_model_times_ms: list[float] = []
        self.last_macro_extra: dict[str, Any] | None = None
        self.n_build_extra_eligible = 0
        self.n_build_extra_appended = 0
        self.n_build_extra_unavailable = 0
        self.n_build_extra_filtered = 0
        self.n_build_extra_model_forwards = 0
        self.build_extra_times_ms: list[float] = []
        self.build_extra_path_times_ms: list[float] = []
        self.last_build_extra: dict[str, Any] | None = None
        self.t_ms: list[float] = []
        no_producer = _env("AZAI_POSPIN_NO_BASIC_PRODUCER", "0").strip()
        if no_producer not in ("0", "1"):
            raise ValueError(f"invalid AZAI_POSPIN_NO_BASIC_PRODUCER={no_producer!r}")
        self.no_basic_producer = no_producer == "1"
        if self.no_basic_producer:
            if (self.topk_cls != 1 or not self.add_hold or self.hold_runnerup_build
                    or self.macro_extra_mode != "off" or self.build_extra_mode != "off"
                    or (self._posnet_ckpt and 13 in self._posnet_classes)):
                raise ValueError("C077 requires top-1, standard HOLD, catalog upgrades and no extra proposals")
            print("[pospin=ppo] C077 AZAI_POSPIN_NO_BASIC_PRODUCER=1", file=sys.stderr, flush=True)

    # ── 懒加载（避免 import 期就吃 torch/ckpt）───────────────────────────────
    def _load(self) -> None:
        if self._pol is not None:
            return
        from my_ai.az_intent.ppo_v3_collect import default_feat, policy_spec, policy_stats_dim
        from my_ai.az_intent.ppo_v3_train import load_ckpt

        pol, _meta = load_ckpt(self.ckpt, device="cpu")
        pol.eval()
        spec = policy_spec(pol, ckpt_path=None)
        self._pol = pol
        self._feat = default_feat()
        self._macro = tuple(int(c) for c in spec["macro"])
        if self._stats_dim is None:
            self._stats_dim = int(policy_stats_dim(pol))

    # ── 类分布 ───────────────────────────────────────────────────────────────
    def _menu_key(self, state: Any, player: int) -> tuple:
        if getattr(self._pol, "quiet_future", False) or getattr(self._macro_extra_model, "quiet_future", False):
            # Equal tower/ant counts can still give different future trajectories.
            from c002_branch_common import state_fingerprint

            return (int(player), *state_fingerprint(state))
        return _fingerprint(state, player)

    def class_probs(self, state: Any, player: int) -> dict[int, float]:
        """`{cls: prob}`（只在**可用类**上归一化；与 `ppo_v3_ai` 同一条前向）。"""
        import torch

        from my_ai.az_intent.ppo_v3 import masked_log_softmax
        from my_ai.az_intent.ppo_v3_pos import available_classes

        self._load()
        av = available_classes(state, int(player), macro=self._macro)
        mask = np.zeros(len(self._macro), dtype=bool)
        for m_id, _c in av:
            mask[int(m_id)] = True
        if not mask.any():
            return {}
        obs = self._feat.encode_observation(state, int(player), np.zeros(96))
        board = np.asarray(obs["board"], dtype=np.float32)
        stats = np.asarray(obs["stats"], dtype=np.float32)
        if stats.shape[0] != self._stats_dim:
            raise RuntimeError(f"obs stats {stats.shape[0]} ≠ 策略期望 {self._stats_dim}")
        with torch.no_grad():
            logits = self._pol(actor_observation(self._pol, state, int(player), self._feat, board, stats))
            logp = masked_log_softmax(logits.view(1, -1),
                                     torch.from_numpy(mask).view(1, -1))[0]
        if self._class_logp_bonus_enabled:
            key = self._menu_key(state, player)
            self._class_log_probs_by_state[key] = {
                int(c): float(logp[i].item())
                for i, c in enumerate(self._macro) if mask[i]}
        probs = logp.exp().cpu().numpy()
        return {int(c): float(probs[i]) for i, c in enumerate(self._macro) if mask[i]}

    def flat_class_logprob_deltas(self, state: Any, player: int,
                                  bundles: Sequence) -> list[float]:
        """Return ``log π(class)-log π(HOLD)`` per C022 single-action bundle.

        This consumes log probabilities saved during the menu's existing root
        forward. Unsupported/missing metadata raises instead of silently using
        a partial or differently normalized adjustment.
        """
        key = self._menu_key(state, player)
        log_probs = self._class_log_probs_by_state.get(key)
        if log_probs is None:
            raise RuntimeError("C023 class log probabilities missing for the C022 root menu")
        from my_ai.az_intent import ppo_v3_pos as P

        hold_logp = log_probs.get(int(P.HOLD_CLS))
        if hold_logp is None or not np.isfinite(hold_logp):
            raise RuntimeError("C023 requires a finite masked HOLD log probability")
        deltas: list[float] = []
        for index, bundle in enumerate(bundles):
            if len(bundle) == 0:
                cls = int(P.HOLD_CLS)
            elif len(bundle) == 1:
                op = P._pos_to_operation(bundle[0])
                cls = None if op is None else P._op_class(op)
                if cls is None:
                    raise RuntimeError(f"C023 cannot map candidate bundle {index} to a PPO class")
                cls = int(cls)
            else:
                raise RuntimeError(
                    f"C023 supports C022 single-action bundles plus HOLD; bundle {index} "
                    f"contains {len(bundle)} operations")
            class_logp = log_probs.get(cls)
            if class_logp is None or not np.isfinite(class_logp):
                raise RuntimeError(
                    f"C023 candidate class {cls} has no finite legal masked log probability")
            deltas.append(float(class_logp - hold_logp))
        return deltas

    # ── 某类的**位置候选**（已过 can_apply）──────────────────────────────────
    def positions(self, state: Any, player: int, cls: int, *, extra_build: int = 0) -> list[tuple[int, int, int]]:
        from my_ai.az_intent import ppo_v3_pos as P

        player, cls = int(player), int(cls)
        if self._posnet_ckpt and cls in self._posnet_classes and cls < 21:
            from my_ai.az_intent.ppo_position_train import legal_position_ops

            if self._posnet is None:
                self._posnet = P._PPOIndependentPosition(_resolve(self._posnet_ckpt))
            candidates = legal_position_ops(state, player, cls)
            if not candidates:
                return []
            self._load()
            scores = self._posnet.action_map_state(state, player, self._feat)[cls]
            cells = sorted(candidates, key=lambda xy: (-float(scores[xy]), xy[0], xy[1]))
            return [P._op_to_pos(candidates[xy]) for xy in cells[:self.k_pos]]
        out: list[tuple[int, int, int]] = []
        if cls == P.BUILD_CLS or cls == 17:
            if cls == P.BUILD_CLS and self.build_score == "catalog":
                return self._catalog_positions(state, player, cls)
            from my_ai.az_intent.light_s1hp import (make_build_op, order_cells_s1hp,
                                                    s1hp_tiebreak, score_cells_s1hp)
            from my_ai.decoder import make_position_masks

            cells = np.asarray(make_position_masks(state, player)[cls], dtype=bool)
            if not cells.any():
                return []
            light_qdistill = bool(cls == 17 and self.light_qdistill_ckpt)
            if light_qdistill:
                from my_ai.az_intent.ppo_position_train import legal_position_ops
                from my_ai.az_intent.position_distill_infer import AdaptivePositionDistill

                # Intersect with the existing S1HP board mask. The engine accepts
                # lightning coordinates outside the 271-cell hex board.
                # S1HP still scores and reranks this reduced set before stage 2.
                candidates = [xy for xy in legal_position_ops(state, player, cls) if cells[xy]]
                if not candidates:
                    return []
                if any(not cells[x, y] for x, y in candidates):
                    raise RuntimeError("engine-legal lightning positions disagree with the decoder mask")
                self._load()
                if self._light_qdistill is None:
                    self._light_qdistill = AdaptivePositionDistill(
                        _resolve(self.light_qdistill_ckpt))
                net_scores = self._light_qdistill.score_state(state, player, self._feat, cls)
                net_rank = sorted(candidates, key=lambda xy: (-float(net_scores[xy]), xy[0], xy[1]))
                chosen = net_rank[:LIGHT_QDISTILL_TOPK]
                cells = np.zeros((19, 19), dtype=bool)
                for x, y in chosen:
                    cells[x, y] = True
            if cls == P.BUILD_CLS:
                scores = score_cells_s1hp(state, player, cells, horizon=P.S1HP_H,
                                          make_op=make_build_op, prescreen=False)
            elif light_qdistill:
                scores = score_cells_s1hp(state, player, cells, horizon=P.S1HP_H,
                                          topk=0, prescreen=False)
            else:
                scores = score_cells_s1hp(state, player, cells, horizon=P.S1HP_H)
            # **M51**：平局键（`AZAI_S1HP_TIEBREAK`，默认 `x` = 现状逐位不变）。
            #   `random` ⇒ 同分（`==`）的那一段均匀随机；分数降序不变 ⇒ `[:k_pos]` 仍是最高分的 k 格。
            if s1hp_tiebreak() == "random":
                order = order_cells_s1hp(scores, state=state, player=player, cls=cls)
            else:
                order = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
            from SDK.backend.model import Operation
            from SDK.utils.constants import OperationType

            op_t = (OperationType.BUILD_TOWER if cls == P.BUILD_CLS
                    else OperationType.USE_LIGHTNING_STORM)
            for (x, y), _v in order[: self.k_pos]:
                op = Operation(op_t, int(x), int(y))
                if state.can_apply_operation(player, op):
                    out.append((int(op_t), int(x), int(y)))
            if extra_build and cls == P.BUILD_CLS:
                exact = self._exact_build_mask(state, player)
                existing = {(int(pos[1]), int(pos[2])) for pos in out}
                n_extra = 0
                for (x, y), _v in order[self.k_pos:]:
                    xy = (int(x), int(y))
                    if xy in existing or not bool(exact[xy]):
                        continue
                    op = Operation(op_t, int(x), int(y))
                    if not state.can_apply_operation(player, op):
                        continue
                    out.append((int(op_t), int(x), int(y)))
                    existing.add(xy)
                    n_extra += 1
                    if n_extra >= int(extra_build):
                        break
            return out
        if cls in P.BASE_UPGRADE_CLASSES:
            from SDK.utils.constants import OperationType

            op_t = (OperationType.UPGRADE_GENERATION_SPEED if cls == 21
                    else OperationType.UPGRADE_GENERATED_ANT)
            op = (int(op_t), -1, -1)
            return [op] if state.can_apply_operation(
                player, P._pos_to_operation(op)) else []
        return self._catalog_positions(state, player, cls)

    @staticmethod
    def _exact_build_mask(state: Any, player: int) -> np.ndarray:
        """Exact native legal BUILD mask with cold-rule parity to expert replay."""
        from SDK.backend.model import Operation
        from SDK.utils.constants import HIGHLAND_CELLS, OperationType

        mask = np.zeros((19, 19), dtype=bool)
        cold = getattr(state._g, "can_apply_cold", None)
        for x, y in HIGHLAND_CELLS[int(player)]:
            x, y = int(x), int(y)
            triple = [11, x, y]
            op = Operation(OperationType.BUILD_TOWER, x, y)
            if not state.can_apply_operation(int(player), op):
                continue
            if cold is not None and not bool(cold(int(player), triple, [])):
                continue
            mask[x, y] = True
        return mask

    def _load_build_extra_model(self) -> None:
        if self._build_extra_model is not None:
            return
        import hashlib
        import torch
        from my_ai.az_intent.train_expert_proposals import ProposalCNN

        path = Path(_resolve(self.build_extra_ckpt))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != self.build_extra_sha256:
            raise RuntimeError(f"C033 BUILD model checksum mismatch: {digest}")
        torch.set_num_threads(1)
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        model = ProposalCNN()
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()
        self._build_extra_torch = torch
        self._build_extra_model = model

    def _learned_build_extra(self, state: Any, player: int,
                             base_positions: Sequence[tuple[int, int, int]]) -> tuple[int, int, int] | None:
        import time as _time
        from SDK.utils.turns import DecisionContext

        t0 = _time.perf_counter()
        self._load_build_extra_model()
        torch = self._build_extra_torch
        obs = self._feat.encode_observation(
            state, int(player), np.zeros(96, dtype=np.int8),
            context=DecisionContext.for_player(int(player)))
        board = np.asarray(obs["board"], dtype=np.float32)
        stats = np.asarray(obs["stats"], dtype=np.float32).copy()
        if board.shape != (28, 19, 19) or stats.shape != (42,):
            raise RuntimeError(f"C033 feature shape mismatch board={board.shape} stats={stats.shape}")
        expected = np.asarray([player == 0, player == 1, player == 0, player == 1], dtype=np.float32)
        if not np.array_equal(stats[36:40], expected):
            raise RuntimeError("C033 player-relative stats identity mismatch")
        stats[36:40] = np.asarray([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        exact = self._exact_build_mask(state, player)
        used = {(int(pos[1]), int(pos[2])) for pos in base_positions}
        with torch.no_grad():
            logits = self._build_extra_model(
                torch.from_numpy(board).unsqueeze(0),
                torch.from_numpy(stats).unsqueeze(0),
            )[0, 0].numpy()
        self.n_build_extra_model_forwards += 1
        candidates = [(int(x), int(y)) for x, y in np.argwhere(exact) if (int(x), int(y)) not in used]
        candidates.sort(key=lambda xy: (-float(logits[xy]), xy[0], xy[1]))
        self.build_extra_times_ms.append((_time.perf_counter() - t0) * 1000.0)
        if not candidates:
            self.last_build_extra = None
            return None
        x, y = candidates[0]
        self.last_build_extra = {"mode": "learned", "xy": [x, y], "rank_outside_menu": 1,
                                 "legal_outside_count": len(candidates), "score": float(logits[x, y])}
        return (11, x, y)

    def _load_macro_extra_model(self) -> None:
        if self._macro_extra_model is not None:
            return
        import torch
        from my_ai.az_intent.ppo_v3_train import load_ckpt

        torch.set_num_threads(1)
        model, meta = load_ckpt(_resolve(self.macro_extra_ckpt), device="cpu")
        model.eval()
        macro = tuple(int(c) for c in getattr(model, "macro_classes", ()))
        if macro != self._macro:
            raise RuntimeError(f"C036 proposal macro mismatch: checkpoint={macro} C002={self._macro}")
        self._macro_extra_model = model
        self._macro_extra_meta = meta

    def _macro_extra_class_probs(self, state: Any, player: int) -> dict[int, float]:
        import time as _time
        import torch
        from my_ai.az_intent.ppo_v3 import masked_log_softmax
        from my_ai.az_intent.ppo_v3_pos import available_classes

        self._load_macro_extra_model()
        legal = available_classes(state, int(player), macro=self._macro)
        mask = np.zeros(len(self._macro), dtype=bool)
        for macro_id, _cls in legal:
            mask[int(macro_id)] = True
        if not mask.any():
            return {}
        obs = self._feat.encode_observation(state, int(player), np.zeros(96, dtype=np.int8))
        board = np.asarray(obs["board"], dtype=np.float32)
        stats = np.asarray(obs["stats"], dtype=np.float32)
        model_obs = actor_observation(self._macro_extra_model, state, int(player), self._feat, board, stats)
        t0 = _time.perf_counter()
        with torch.no_grad():
            logits = self._macro_extra_model(model_obs)
            logp = masked_log_softmax(logits.view(1, -1), torch.from_numpy(mask).view(1, -1))[0]
        self.macro_extra_model_times_ms.append((_time.perf_counter() - t0) * 1000.0)
        self.n_macro_extra_model_forwards += 1
        probs = logp.exp().cpu().numpy()
        return {int(cls): float(probs[i]) for i, cls in enumerate(self._macro) if mask[i]}

    def _macro_extra_candidate(self, state: Any, player: int, top1_cls: int,
                               e3_ranked: Sequence[tuple[int, float]], bundles: Sequence) -> tuple | None:
        """Choose one exact-legal tower action after the unchanged C002 menu."""
        if self.macro_extra_mode == "off" or int(top1_cls) not in (16, 23):
            return None
        import time as _time
        from my_ai.az_intent import ppo_v3_pos as P
        from SDK.utils.constants import OperationType

        t0 = _time.perf_counter()
        self.n_macro_extra_eligible += 1
        represented = set()
        for bundle in bundles:
            if not bundle:
                continue
            op = P._pos_to_operation(bundle[0])
            if op is not None:
                cls = P._op_class(op)
                if cls is not None:
                    represented.add(int(cls))
        legal_classes = {int(cls) for _macro_id, cls in P.available_classes(
            state, int(player), macro=self._macro) if 0 <= int(cls) <= 16}
        allowed = legal_classes - represented - {int(top1_cls)}
        if self.macro_extra_mode == "learned":
            proposal_probs = self._macro_extra_class_probs(state, player)
            proposal_order = sorted(proposal_probs.items(), key=lambda kv: -float(kv[1]))
            class_order = [int(cls) for cls, _p in proposal_order if int(cls) in allowed]
            class_scores = proposal_probs
        else:
            class_order = ([0] if 0 in allowed else [])
            class_order.extend(int(cls) for cls, _p in e3_ranked
                               if int(cls) in allowed and int(cls) not in class_order)
            class_scores = {int(cls): float(prob) for cls, prob in e3_ranked}

        seen = {tuple(tuple(int(v) for v in op) for op in (bundle or ())) for bundle in bundles}
        tried = []
        for cls in class_order:
            tried.append(cls)
            for pos in self.positions(state, int(player), cls):
                op = P._pos_to_operation(pos)
                if op is None or P._op_class(op) != cls:
                    continue
                if not state.can_apply_operation(int(player), op):
                    continue
                triple = (int(op.op_type), int(op.arg0), int(op.arg1))
                cold = getattr(state._g, "can_apply_cold", None)
                if cold is not None and not bool(cold(int(player), list(triple), [])):
                    continue
                bundle = (tuple(int(v) for v in pos),)
                key = (triple,)
                if key in seen:
                    continue
                self.last_macro_extra = {
                    "mode": self.macro_extra_mode, "trigger_top1": int(top1_cls),
                    "class_order_tried": tried, "selected_class": cls,
                    "selected_position": list(map(int, pos)), "class_score": class_scores.get(cls),
                }
                self.n_macro_extra_added += 1
                self.macro_extra_class_counts[cls] = self.macro_extra_class_counts.get(cls, 0) + 1
                self.macro_extra_times_ms.append((_time.perf_counter() - t0) * 1000.0)
                return bundle
        self.last_macro_extra = {"mode": self.macro_extra_mode, "trigger_top1": int(top1_cls),
                                 "class_order_tried": tried, "selected_class": None}
        self.n_macro_extra_unavailable += 1
        self.macro_extra_times_ms.append((_time.perf_counter() - t0) * 1000.0)
        return None

    def _catalog_positions(self, state: Any, player: int,
                           cls: int, *, uncapped: bool = False) -> list[tuple[int, int, int]]:
        """其它类：用 catalog 的候选生成器打分取 top-K（**不**跑 build，不 rerank）。"""
        from my_ai.az_intent import ppo_v3_pos as P

        rows: list[tuple[float, tuple[int, int, int]]] = []
        for bundle in P._bundles_for_class(state, int(player), int(cls)):
            if not bundle.operations:
                continue
            op = bundle.operations[0]
            if P._op_class(op) != int(cls):
                continue
            rows.append((float(bundle.score), P._op_to_pos(op)))
        if not rows:                                       # 门槛把候选全筛掉 ⇒ 走合法性兜底
            if uncapped and cls == 13:
                # C077 must not stop at the first legal tower if its target is 4.
                # This helper lists direct children in tower-id order without sampling.
                return [P._op_to_pos(op) for op in P._random_candidate_ops(state, int(player), cls)
                        if state.can_apply_operation(int(player), op)]
            pos = P._pos_legal_fallback(state, int(player), int(cls))
            return [] if pos is None else [pos]
        rows.sort(key=lambda t: (-t[0], t[1][1], t[1][2]))
        return [p for _s, p in (rows if uncapped else rows[:self.k_pos])]

    def _without_basic_producer(self, state: Any, player: int, ranked: list) -> tuple[list, list]:
        """C077 only. Class 13 merges targets 4 and 41. Filter before the position cap."""
        from SDK.utils.constants import OperationType, TowerType

        positions = self._catalog_positions(state, player, 13, uncapped=True)

        def banned(pos):
            return pos[0] == int(OperationType.UPGRADE_TOWER) and pos[2] == int(TowerType.PRODUCER)

        removed = sum(banned(pos) for pos in positions[:self.k_pos])
        kept = [pos for pos in positions if not banned(pos)][:self.k_pos]
        if not kept:
            # Ranking already contains only legal classes, including HOLD.
            ranked = ranked[1:]
        if removed:
            print(f"[pospin=ppo] C077 round={int(state.round_index)} player={int(player)} "
                  f"original_top1=13 selected_top1={int(ranked[0][0])} removed={removed}",
                  file=sys.stderr, flush=True)
        return ranked, kept

    # ── candidate_fn ─────────────────────────────────────────────────────────
    def __call__(self, state: Any, player: int, k: int = 1) -> list:
        import time as _time

        from my_ai.az_intent import ppo_v3_pos as P

        t0 = _time.perf_counter()
        self.n_calls += 1
        key = self._menu_key(state, player) if self._cache else None
        if key in self._cache:
            self.n_hit += 1
            self.t_ms.append((_time.perf_counter() - t0) * 1000.0)
            return self._cache[key]
        top1_is_hold = False
        hold_build_runnerup = False
        build_extra_bundle: tuple | None = None
        macro_extra_bundle: tuple | None = None
        try:
            probs = self.class_probs(state, player)
            ranked = sorted(probs.items(), key=lambda kv: -kv[1])
            producer_positions = None
            if self.no_basic_producer and ranked and ranked[0][0] == 13:
                ranked, producer_positions = self._without_basic_producer(state, player, ranked)
            top = ranked[: max(1, self.topk_cls)]
            top1_cls = int(top[0][0]) if top else None
            if self.hold_runnerup_build and self.topk_cls == 1 and len(probs) > 1:
                # Same stable descending-probability ordering as PpoMenu.__call__.
                # Dict insertion order is the policy macro order, so exact ties
                # resolve exactly as the existing top-1 path does.
                hold_build_runnerup = (
                    int(ranked[0][0]) == P.HOLD_CLS
                    and int(ranked[1][0]) == P.BUILD_CLS)
                if hold_build_runnerup:
                    self.n_hold_build_runnerup_eligible += 1
            bundles: list = []
            for cls, _p in top:
                # **2026-11-22**：若 PPO 的 top-1 就是 HOLD ⇒ 记下来，**在过滤之后**再追加空束
                #   （不能在这里 append：下面的"第二道防线"会对 `b[0]` 取下标，空 tuple 会抛异常被滤掉）。
                #   `AZAI_POSPIN_PPO_HOLD=0` 的语义是"**不额外追加** HOLD"，不是"连它自己想不动都不给"。
                if int(cls) == P.HOLD_CLS:
                    if int(cls) == int(top[0][0]):
                        top1_is_hold = True
                    continue
                if int(cls) == 13 and producer_positions is not None:
                    base_positions = producer_positions
                    extra_positions = []
                elif int(cls) == P.BUILD_CLS and self.build_extra_mode == "s1hp_next":
                    ranked_positions = self.positions(state, player, int(cls), extra_build=1)
                    base_positions = ranked_positions[:self.k_pos]
                    extra_positions = ranked_positions[self.k_pos:self.k_pos + 1]
                else:
                    base_positions = self.positions(state, player, int(cls))[:self.k_pos]
                    extra_positions = []
                for pos in base_positions:
                    bundles.append((pos,))
                if int(cls) == P.BUILD_CLS and self.build_extra_mode != "off":
                    import time as _time
                    extra_path_t0 = _time.perf_counter()
                    self.n_build_extra_eligible += 1
                    if self.build_extra_mode == "learned":
                        extra = self._learned_build_extra(state, player, base_positions)
                    else:
                        extra = extra_positions[0] if extra_positions else None
                        if extra is not None:
                            self.last_build_extra = {"mode": "s1hp_next", "xy": [int(extra[1]), int(extra[2])],
                                                     "s1hp_rank": self.k_pos + 1}
                    if extra is None:
                        self.n_build_extra_unavailable += 1
                    else:
                        xy = (int(extra[1]), int(extra[2]))
                        if xy in {(int(pos[1]), int(pos[2])) for pos in base_positions}:
                            raise RuntimeError(f"C033 extra duplicates base BUILD position {xy}")
                        build_extra_bundle = (extra,)
                    self.build_extra_path_times_ms.append((_time.perf_counter() - extra_path_t0) * 1000.0)
            if hold_build_runnerup:
                try:
                    # Existing BUILD S1HP/H32 order and KPOS cap are reused.
                    for pos in self.positions(state, player, P.BUILD_CLS)[: self.k_pos]:
                        bundles.append((pos,))
                except Exception as exc:                     # noqa: BLE001
                    # Keep the safe original HOLD-only menu if the optional
                    # runner-up position ranker fails on this state.
                    print(f"[pospin=ppo] hold_runnerup_build position error: "
                          f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            # **第二道防线**：菜单里的每个 op 必须对**这个** `state` 合法
            #   （缓存碰撞 / 兄弟节点串味 都会在这里被滤掉，绝不让非法 op 进阶段 2）
            legal: list = []
            for b in bundles:
                try:
                    op = P._pos_to_operation(b[0])
                    if op is not None and state.can_apply_operation(int(player), op):
                        legal.append(b)
                except Exception:                          # noqa: BLE001
                    continue
            if len(legal) != len(bundles):
                self.n_filtered += len(bundles) - len(legal)
            bundles = legal
            if (self.add_hold or top1_is_hold) and not any(len(b) == 0 for b in bundles):
                # `add_hold=True`（默认）⇒ HOLD 恒在菜单里；
                # `AZAI_POSPIN_PPO_HOLD=0` ⇒ **只在 PPO 自己 top-1 就是 HOLD 时**才给（否则不追加）
                bundles.append(())
                self.n_hold_added += 1
                if top1_is_hold and not self.add_hold:
                    self.n_hold_top1 += 1
            if self.macro_extra_mode != "off" and top1_cls in (16, 23):
                macro_extra_bundle = self._macro_extra_candidate(
                    state, player, top1_cls,
                    [(int(cls), float(prob)) for cls, prob in ranked], bundles)
            if build_extra_bundle is not None:
                op = P._pos_to_operation(build_extra_bundle[0])
                if op is None or not state.can_apply_operation(int(player), op):
                    self.n_build_extra_filtered += 1
                    raise RuntimeError("C033 extra failed final state legality validation")
                bundles.append(build_extra_bundle)
                self.n_build_extra_appended += 1
            if macro_extra_bundle is not None:
                op = P._pos_to_operation(macro_extra_bundle[0])
                if op is None or not state.can_apply_operation(int(player), op):
                    raise RuntimeError("C036 macro proposal failed final state legality validation")
                cold = getattr(state._g, "can_apply_cold", None)
                triple = (int(op.op_type), int(op.arg0), int(op.arg1))
                if cold is not None and not bool(cold(int(player), list(triple), [])):
                    raise RuntimeError("C036 macro proposal failed exact cold legality validation")
                bundles.append(macro_extra_bundle)
            if hold_build_runnerup:
                # Preserve C002's HOLD index 0, hence its candidate RNG stream;
                # put only legal, unique BUILD positions after it.
                hold_bundle = next((b for b in bundles if len(b) == 0), ())
                builds = []
                seen_builds = set()
                for b in bundles:
                    if len(b) != 1:
                        continue
                    op = P._pos_to_operation(b[0])
                    if op is None or P._op_class(op) != P.BUILD_CLS:
                        continue
                    bundle_key = tuple(tuple(int(v) for v in op) for op in b)
                    if bundle_key not in seen_builds:
                        seen_builds.add(bundle_key)
                        builds.append(b)
                if builds:
                    bundles = [hold_bundle] + builds
                    self.n_hold_build_runnerup_added += 1
                    self.n_hold_build_runnerup_positions += len(builds)
        except Exception as exc:                            # noqa: BLE001 —— fail-closed
            if self.no_basic_producer:
                raise RuntimeError(f"C077 strict menu generation failed: {type(exc).__name__}: {exc}") from exc
            if self.build_extra_mode != "off":
                raise RuntimeError(f"C033 strict menu generation failed: {type(exc).__name__}: {exc}") from exc
            if self.macro_extra_mode != "off":
                raise RuntimeError(f"C036 strict menu generation failed: {type(exc).__name__}: {exc}") from exc
            print(f"[pospin=ppo] !! 菜单生成失败 ⇒ 交回原采样：{type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            bundles = []
        if not bundles:
            self.n_empty += 1
        # First call lazily loads the checkpoint and determines the key format.
        if key is None:
            key = self._menu_key(state, player)
        self._cache[key] = bundles
        if len(self._cache) > 4096:
            current_log_probs = self._class_log_probs_by_state.get(key)
            self._cache.clear()
            self._class_log_probs_by_state.clear()
            if current_log_probs is not None:
                self._class_log_probs_by_state[key] = current_log_probs
        self.t_ms.append((_time.perf_counter() - t0) * 1000.0)
        return bundles

    def summary(self) -> str:
        if not self.t_ms:
            summary = ("pospin=ppo: 0 次调用"
                       + ("; hold_runnerup_build=on eligible=0 decisions_added=0 positions_added=0"
                          if self.hold_runnerup_build else ""))
            if self.macro_extra_mode != "off":
                summary += (f"; c036_macro_extra={self.macro_extra_mode} eligible={self.n_macro_extra_eligible} "
                            f"added={self.n_macro_extra_added} unavailable={self.n_macro_extra_unavailable} "
                            f"model_forwards={self.n_macro_extra_model_forwards} classes={self.macro_extra_class_counts} "
                            f"last={self.last_macro_extra}")
            return summary
        a = np.asarray(self.t_ms, dtype=float)
        summary = (f"pospin=ppo: 调用 {self.n_calls}（命中缓存 {self.n_hit}）；"
                f"每次 p50 {np.percentile(a, 50):.2f} ms / p95 {np.percentile(a, 95):.2f} ms / "
                f"max {a.max():.1f} ms；topk_cls={self.topk_cls} k_pos={self.k_pos} "
                f"build_score={self.build_score} posnet={self._posnet_ckpt or 'off'} "
                + (f"light_prescreen=position_q_top{LIGHT_QDISTILL_TOPK}:"
                   f"{self.light_qdistill_ckpt}->s1hp_rerank"
                   if self.light_qdistill_ckpt else "light_prescreen=s1hp_ant_density"))
        if self.hold_runnerup_build:
            summary += (f"; hold_runnerup_build=on eligible={self.n_hold_build_runnerup_eligible} "
                        f"decisions_added={self.n_hold_build_runnerup_added} "
                        f"positions_added={self.n_hold_build_runnerup_positions}")
        if self.build_extra_mode != "off":
            extra_ms = np.asarray(self.build_extra_times_ms, dtype=np.float64)
            latency = (f"mean_ms={float(extra_ms.mean()):.2f} p50_ms={float(np.percentile(extra_ms, 50)):.2f}"
                       if len(extra_ms) else "mean_ms=n/a p50_ms=n/a")
            path_ms = np.asarray(self.build_extra_path_times_ms, dtype=np.float64)
            path_latency = (f"path_mean_ms={float(path_ms.mean()):.2f} path_p50_ms={float(np.percentile(path_ms, 50)):.2f}"
                            if len(path_ms) else "path_mean_ms=n/a path_p50_ms=n/a")
            summary += (f"; c033_build_extra={self.build_extra_mode} eligible={self.n_build_extra_eligible} "
                        f"appended={self.n_build_extra_appended} unavailable={self.n_build_extra_unavailable} "
                        f"filtered={self.n_build_extra_filtered} model_forwards={self.n_build_extra_model_forwards} "
                        f"{latency} {path_latency} last={self.last_build_extra}")
        if self.macro_extra_mode != "off":
            path_ms = np.asarray(self.macro_extra_times_ms, dtype=np.float64)
            path_latency = (f"path_p50_ms={float(np.percentile(path_ms, 50)):.2f} "
                            f"path_p95_ms={float(np.percentile(path_ms, 95)):.2f}"
                            if len(path_ms) else "path_p50_ms=n/a path_p95_ms=n/a")
            model_ms = np.asarray(self.macro_extra_model_times_ms, dtype=np.float64)
            model_latency = (f"model_p50_ms={float(np.percentile(model_ms, 50)):.2f} "
                             f"model_p95_ms={float(np.percentile(model_ms, 95)):.2f}"
                             if len(model_ms) else "model_p50_ms=n/a model_p95_ms=n/a")
            summary += (f"; c036_macro_extra={self.macro_extra_mode} eligible={self.n_macro_extra_eligible} "
                        f"added={self.n_macro_extra_added} unavailable={self.n_macro_extra_unavailable} "
                        f"model_forwards={self.n_macro_extra_model_forwards} classes={self.macro_extra_class_counts} "
                        f"{path_latency} {model_latency} last={self.last_macro_extra}")
        return summary


def make_ppo_menu_fn(ckpt: str = "", **kw) -> Callable[..., list]:
    """工厂：返回 `candidate_fn(state, player, k)`（模块级单例，便于跨决策缓存）。

    2026-11-22：**默认 ckpt 已废除** —— `ckpt` 与 `AZAI_POSPIN_PPO_CKPT` 都没有 ⇒ `raise`
    （原来回退到 m5 ⇒ "忘了设"会静默跑成另一个 ckpt 的实验）。
    """
    _raw = (_env("AZAI_POSPIN_PPO_CKPT", "") or ckpt or "").strip()
    if not _raw:
        raise RuntimeError(
            "pos_menu_ppo: 必须显式给 ckpt（或 AZAI_POSPIN_PPO_CKPT）；默认值已废除。")
    menu = PpoMenu(_resolve(_raw),
                   topk_cls=int(_env("AZAI_POSPIN_PPO_TOPK", str(kw.pop("topk_cls", 1)))),
                   k_pos=int(_env("AZAI_POSPIN_PPO_KPOS", str(kw.pop("k_pos", 8)))),
                   build_score=_env("AZAI_POSPIN_PPO_BUILD_SCORE", "s1hp"),
                   posnet_ckpt=_env("AZAI_POSPIN_PPO_POSNET_CKPT", ""),
                   posnet_classes=tuple(int(s) for s in _env("AZAI_POSPIN_PPO_POSNET_CLASSES", "0,17").split(",") if s.strip()),
                   light_qdistill_ckpt=_env("AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT", ""),
                   macro_extra_mode=_env("AZAI_POSPIN_PPO_MACRO_EXTRA_MODE", "off"),
                   macro_extra_ckpt=_env("AZAI_POSPIN_PPO_MACRO_EXTRA_CKPT", ""),
                   macro_extra_sha256=_env("AZAI_POSPIN_PPO_MACRO_EXTRA_SHA256", ""),
                   **kw)
    return menu
