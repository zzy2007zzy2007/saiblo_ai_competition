"""P 网（类先验 MLP）在 **cd==0（能放闪电）** 时给闪电类打多少分、排第几？（2026-11-08）

P 网 = `training_history/qnet_action/stats_mlp_bce_e30.pt`
（42 维 stats → 128 → 128 → **24 类** Sigmoid，`sparse_ucb._StatsPriorNet.probs`）。

类别定义（`N_CLASS=24`）：
`0..15` 塔型（0=BASIC 建塔，1..15=升到对应塔型）、`16` 降级、`17..20` 超武
（**17 = 闪电**、18=EMP、19=偏转、20=紧急回避）、`21..22` 基地（产速/兵种）、`23` HOLD。

数据：`training_history/collect_v2_s1/`（256 局 unified 自对弈，`*.replay.json` 里
`steps=[{round, op0, op1}]` 就是每回合双方操作 ⇒ 直接重放出 cd==0 的局面）。
按 **我方闪电冷却 cd** 与 **金币** 分三组：
  · `cd==0 ∧ coins≥90`（**现在就能放闪电**）
  · `cd==0 ∧ coins<90`（能量好了但差钱）
  · `cd>0`（冷却中）

用法：
    python code/test_match/probe_pnet_cd0.py --games 40
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "test_match"))
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import torch  # noqa: E402

from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
from my_ai.az_intent.sparse_ucb import STATS_BASE_DIM, load_prior_net  # noqa: E402
from my_ai.fireable_features import FeatureExtractor  # noqa: E402

LIGHT = 17
HOLD = 23
CLASS_NAMES = {0: "建BASIC", 16: "降级", 17: "**闪电**", 18: "EMP", 19: "偏转", 20: "回避",
               21: "产速", 22: "兵种", 23: "HOLD"}
for i in range(1, 16):
    CLASS_NAMES.setdefault(i, f"升塔{i}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="training_history/collect_v2_s1")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--ckpt", default="training_history/qnet_action/stats_mlp_bce_e30.pt")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    d = Path(a.dir)
    d = d if d.is_absolute() else (REPO / d)
    files = sorted(d.glob("*.replay.json"))[: a.games]
    print(f"[data] {len(files)} 局（{d.name}）")

    net = load_prior_net(str(REPO / a.ckpt))
    feat = FeatureExtractor(max_actions=96)
    torch.set_grad_enabled(False)

    groups = defaultdict(list)      # group -> list of (probs[24], coins, cd)
    n_states = 0
    for f in files:
        rep = json.loads(f.read_text(encoding="utf-8"))
        seed = int(rep.get("seed", 0))
        # ⚠️ 必须用 **cpp 引擎 facade**：`PythonBackendState` 的 `weapon_cooldowns` 恒 0（不 track 冷却）。
        st = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=True)
        for step in rep.get("steps", []):
            if st.terminal:
                break
            for pl in (0, 1):
                ops = step.get(f"op{pl}") or []
                if ops:
                    try:
                        st.apply_operation_list(pl, ops)
                    except Exception:  # noqa: BLE001
                        pass
            # 记录本回合开始时的局面（双方）
            for pl in (0, 1):
                if st.terminal:
                    break
                cd = int(st.weapon_cooldowns[pl][1])
                coins = int(st.coins[pl])
                stats = np.asarray(feat.encode_stats(st, pl), dtype=np.float32)[:STATS_BASE_DIM]
                p = net.probs(stats)
                grp = ("cd0_can" if (cd == 0 and coins >= 90) else
                       ("cd0_needy" if cd == 0 else "cd_pos"))
                groups[grp].append((p, coins, cd))
                n_states += 1
            if not st.terminal:
                st.advance_round()
    print(f"[data] 共 {n_states} 个 (局面, 视角) 样本")

    for grp, nm in (("cd0_can", "cd==0 ∧ coins≥90（现在就能放）"),
                    ("cd0_needy", "cd==0 ∧ coins<90（差钱）"),
                    ("cd_pos", "cd>0（冷却中）")):
        xs = groups.get(grp) or []
        if not xs:
            continue
        P = np.stack([x[0] for x in xs])
        mean = P.mean(axis=0)
        order = np.argsort(-mean)
        rank_light = 1 + int((mean > mean[LIGHT]).sum())
        print(f"\n===== {nm}  n={len(xs)} =====")
        print(f"  **闪电类(17)：均分 {mean[LIGHT]:.4f} / 中位 "
              f"{np.median(P[:, LIGHT]):.4f}，在 24 类里排第 {rank_light}**")
        print(f"  建BASIC(0)：均分 {mean[0]:.4f}（排第 {1 + int((mean > mean[0]).sum())}）  "
              f"HOLD(23)：{mean[HOLD]:.4f}（排第 {1 + int((mean > mean[HOLD]).sum())}）")
        print(f"  {'名次':<5}{'类':<10}{'均分':>9}{'中位':>9}")
        for k, ci in enumerate(order[:10]):
            nm_c = CLASS_NAMES.get(int(ci), f"类{int(ci)}")
            print(f"  {k+1:<5}{nm_c:<10}{mean[ci]:>9.4f}{np.median(P[:, ci]):>9.4f}")
        # P 网"更想要闪电"的比例（逐样本比较，比均值更能说明问题）
        win_build = float((P[:, LIGHT] > P[:, 0]).mean())
        win_hold = float((P[:, LIGHT] > P[:, HOLD]).mean())
        win_both = float(((P[:, LIGHT] > P[:, 0]) & (P[:, LIGHT] > P[:, HOLD])).mean())
        nz = float((P[:, LIGHT] > 1e-6).mean())
        print(f"  逐样本：闪电 > 建BASIC 占 {100*win_build:.1f}%；闪电 > HOLD 占 {100*win_hold:.1f}%；"
              f"两者都超过 {100*win_both:.1f}%；闪电>0 的样本占 {100*nz:.1f}%")

    if a.json:
        jp = Path(a.json)
        jp = jp if jp.is_absolute() else (REPO / jp)
        out = {}
        for grp, xs in groups.items():
            if not xs:
                continue
            P = np.stack([x[0] for x in xs])
            out[grp] = dict(n=len(xs), mean=[float(x) for x in P.mean(axis=0)],
                            light_mean=float(P[:, LIGHT].mean()),
                            light_rank=1 + int((P.mean(axis=0) > P[:, LIGHT].mean()).sum()))
        jp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n[json] -> {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
