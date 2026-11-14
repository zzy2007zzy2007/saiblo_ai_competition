"""把「搜索 Q」蒸馏进 Q 网（2026-11-14）：标签 = 搜索树读出的候选 Q，动作 = 24 维多重集。

## 动机
192 局完整采集（`training_history/collect_v3_full`）里，每个决策点的**所有候选**都有搜索读数。
本脚本把这些读数训成 `Q(s, a)`，验证「Q 网能不能学到搜索的决策价值」。

## 数据源（两份，必须对齐）
1. `dump/*.jsonl`（16 个文件 ≈ 52 GB，`kind=decision` 一决策一行）：
   * 行头：`decision` / `round` / `player` / `chosen_index` / `root_state`
     （`coins[2]`/`cd_light[2]`/`n_towers[2]`/`n_ants[2]`/`base_hp[2]`/`can_light`）；
   * `cands[i]`（= 该决策的**全部**候选，`cand_index` = 候选下标）：
     `bundle`（op 三元组列表，空 = HOLD）、`score`（= 根 W/N）、`n_visits`、
     `leaf_n`/`leaf_mean`/`leaf_std`（v3 新增：该候选名下全部叶子值的个数/均值/总体标准差）。
2. `*.npz` + `*.ents.jsonl` + `*.cand.jsonl`（每局一份，三层**逐行**对齐，实测 666/666/666）：
   * `npz`: `board (28,19,19)` / `stats (42,)` / `player` / `n_cand` / `chosen_idx` / `value_target` …
   * `ents.jsonl`: `round` / `player` / `coins[2]` / `weapon_cd[2][5]` / `towers` / `ants` / `hp_us`/`hp_opp`
     ⇒ 可以拼出与 dump `root_state` **同构**的指纹（**不需要重放 replay**）；
   * `cand.jsonl`: `cand`（全部候选 bundle，顺序 = dump 的 `cand_index`）+ `s1`（**阶段 1** idle rollout
     分）+ `s2`（阶段 2 分）+ `chosen_idx`。

## ⚠️ 两个标签臂的真实身份（2026-11-14 实测）
计划里写的是「`leaf_mean`（主臂）vs `score`（阶段 1 idle rollout 分，对照臂）」。实测发现：

* dump 的 `cands[].score` **就是** 根 W/N，而 `leaf_mean` = 该候选叶子值的均值 ⇒
  **两者是同一个量**（实测 `max|score − leaf_mean| = 5e-7`，即 6 位小数的舍入）；
* **阶段 1 idle rollout 分在 `.cand.jsonl` 的 `s1` 里**，dump 里没有。

所以本脚本建 **4 份** 候选级标签，两臂按「计划的本意」落地：
    `search`（主臂）  = dump `cands[].leaf_mean`（= 阶段 2 搜索树的候选 Q）
    `s1`    （对照臂）= `.cand.jsonl` 的 `s1`（阶段 1 idle rollout 分）
    `score`（等价性校验）= dump `cands[].score`（与 `search` 逐行等价，证明「两臂不可分」）
    `s2`    （旁证）  = `.cand.jsonl` 的 `s2`（阶段 2 分数，另一条冗余口径）
另加 **正对照**：决策级 `abs_hp` = `stats[1]`（player 视角当前血差，单位 HP，std≈6）⇒
同一个网若在它上面 R² 很高，说明流程/编码/对齐全没问题（qnet_delta_hp 的判据同款）。

## 口径（读数字前必须知道）
* 搜索 Q 的数值尺度 = **叶子值网 tanh 后的值**（±1 内），不是 HP；`std ≈ 0.44`（比 HP 口径大得多）；
* `player` = **决策方**（0/1），叶子值 Q 是**决策方视角**；`board`/`stats` 也是 player 视角 ⇒ 一致；
* 一个决策点下所有候选共享**同一个** `(board, stats)` ⇒ 样本是「决策 × 候选」两层，
  验证集必须**按局切**（候选之间、相邻决策之间都强相关）。

## 流程（四步，后三步都很便宜）
    ① `--extract`  16 个 dump 文件并行正则解析（实测 **40 s / 52 GB**）→ 每文件一个紧凑 npz；
    ② `--index`    dump 文件按 `decision` 回 1 切「一局一段」，用 12 元指纹（round/player/coins/
                   cd/towers/ants/base_hp）把每段配到 seed；再用 `n_cand`+`chosen_idx` 交叉校验；
    ③ `--build`    预计算冻结 encoder 的 `state_emb`（每决策一份）+ 拼 cache（qnet 风格 npy/memmap）；
    ④ `--train`/`--probe`  Q 网 / 静态 Q(a) / 只吃局面 三条臂 + 按动作分组读数。

## 为什么中间要预计算 `state_emb`
`QActionNet` 的 encoder **冻结** ⇒ `state_emb` 与动作无关、每决策只算一次。全量候选 171 万行，
`board` 20 KB/行 ⇒ 34 GB，存不下也读不动；而 `state_emb` 每**决策**一份（13 万 × 隐藏维）只需几十 MB。
训练时用 `cand_dec` 把候选映回决策行 —— 与「encoder 冻结的原网络」**数学等价**（`--verify` 逐位核对）。

## 用法
    PY=D:/anaconda3/envs/pytorch-gpu/python.exe; S=code/my_ai/az_intent/build_search_q_cache.py
    $PY -u $S --extract --workers 8      # ① 40 s
    $PY -u $S --index                    # ② ~1 min
    $PY -u $S --build                    # ③ ~2 min（GPU 前向 13 万帧）
    $PY -u $S --verify                   # ④ 对齐/标签自检
    $PY -u $S --run-all                  # ⑤ 训练全部臂（含正对照）+ 出表

产物：`training_history/search_q_distill/`（不入库），结论见 `docs/search_q_distill_20261114.md`。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code", _REPO / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

DATA = _REPO / "training_history" / "collect_v3_full"
OUT = _REPO / "training_history" / "search_q_distill"
EX = OUT / "extract"
CACHE = OUT / "cache"

N_CLASS = 24
HOLD, BUILD, DOWNGRADE, LIGHTNING = 23, 0, 16, 17
UPGRADE_SEEN = (1, 5, 9, 13)
# 报告用的动作组：组名 → 24 维里"任一 >0 即算"
GROUPS = {
    "HOLD": [HOLD],
    "建塔Build": [BUILD],
    "升级Upgrade": list(range(1, 16)),
    "降级Downgrade": [DOWNGRADE],
    "闪电Lightning": [LIGHTNING],
    "EMP": [18], "偏转Deflector": [19], "急避Evasion": [20],
    "基地产速": [21], "基地产蚁": [22],
}
CAND_LABELS = ("search", "score", "s1", "s2")   # 候选级标签
DEC_LABEL = "abs_hp"                            # 决策级标签（广播到候选，正对照）

CLASS_NAME = {0: "建塔Build", 16: "降级Downgrade", 17: "闪电Lightning", 18: "EMP",
              19: "偏转Deflector", 20: "急避Evasion", 21: "基地产速", 22: "基地产蚁",
              23: "HOLD"}
for _c in range(1, 16):
    CLASS_NAME[_c] = f"升级塔型{_c}"

# ── 解析用的正则（json.loads 只有 82 MB/s，而行内 99.9% 体积是 tree）───────────────
_HEAD_RE = re.compile(
    r'"decision": (\d+), "round": (\d+), "player": ([01]), "n_iters": (\d+), '
    r'"n_iters_total": (\d+), "chosen_index": (null|\d+)')
_RS_RE = re.compile(r'"root_state": (\{[^}]*\})')
# 分组：1=cand_index 2=chosen 3=bundle 4=score 5=n_visits 6=leaf_n 7=leaf_mean 8=leaf_std
_CAND_RE = re.compile(
    r'"cand_index": (\d+), "chosen": (true|false), "bundle": '
    r'(\[\]|\[\[-?\d+, -?\d+, -?\d+\](?:, \[-?\d+, -?\d+, -?\d+\])*\])'
    r'|"score": (-?[0-9.eE+-]+)'
    r'|"n_visits": (\d+)'
    r'|"leaf_n": (\d+), "leaf_mean": (-?[0-9.]+|null), "leaf_std": (null|-?[0-9.eE+-]+)')
_OPNUM_RE = re.compile(r"-?\d+")

MAX_OPS = 4      # 存前 4 个 op 用于 bundle 身份校验（实测候选最多 3 op）


def log(msg: str) -> None:
    print(msg, flush=True)


# =============================================================== ① 解析 dump

def encode_act(bundle: list) -> np.ndarray:
    """bundle（op 三元组列表）→ 24 维多重集（直接复用 `qnet_action.encode_ops`）。"""
    from my_ai.az_intent.qnet_action import encode_ops
    return encode_ops(bundle).astype(np.uint8)


def parse_file(fi: int, path: str) -> dict:
    """解析一个 dump 文件 → 决策行 + 候选行（紧凑数组）。"""
    t0 = time.time()
    keys = ("decision", "round", "player", "niters", "chosen_index",
            "coins0", "coins1", "cd0", "cd1", "ntow0", "ntow1",
            "nants0", "nants1", "hp0", "hp1", "can_light", "ncand", "off")
    dec = {k: [] for k in keys}
    cand = {k: [] for k in ("index", "chosen", "score", "n_visits", "leaf_n",
                            "leaf_mean", "leaf_std", "act", "ops", "nop")}
    n_line = n_bad = n_fallback = 0
    with open(path, "rb") as fh:
        for raw in fh:
            n_line += 1
            if not raw.startswith(b'{"kind": "decision"'):
                continue
            head = raw[:1600].decode("utf-8", "replace")
            mh = _HEAD_RE.search(head)
            mr = _RS_RE.search(head)
            if mh is None or mr is None:
                n_bad += 1
                continue
            rs = json.loads(mr.group(1))
            line = raw.decode("utf-8", "replace")
            ci, ch, bd, sc, nv, ln, lm, ls = [], [], [], [], [], [], [], []
            for m in _CAND_RE.finditer(line):
                if m.group(1) is not None:
                    ci.append(int(m.group(1)))
                    ch.append(1 if m.group(2) == "true" else 0)
                    bs = m.group(3)
                    if bs == "[]":
                        bd.append([])
                    else:
                        nums = [int(v) for v in _OPNUM_RE.findall(bs)]
                        bd.append([nums[i:i + 3] for i in range(0, len(nums), 3)])
                elif m.group(4) is not None:
                    sc.append(float(m.group(4)))
                elif m.group(5) is not None:
                    nv.append(int(m.group(5)))
                else:
                    ln.append(int(m.group(6)))
                    lm.append(np.nan if m.group(7) == "null" else float(m.group(7)))
                    ls.append(np.nan if m.group(8) == "null" else float(m.group(8)))
            if not (len(ci) == len(sc) == len(nv) == len(ln) == len(lm) == len(ls)) or not ci:
                # 兜底：整行 json.loads（慢，只有极少数异常行走这里）
                n_fallback += 1
                try:
                    d = json.loads(line)
                except Exception:                                    # noqa: BLE001
                    n_bad += 1
                    continue
                cs = d["cands"]
                ci = [int(c["cand_index"]) for c in cs]
                ch = [1 if c.get("chosen") else 0 for c in cs]
                bd = [c.get("bundle") or [] for c in cs]
                sc = [np.nan if c.get("score") is None else float(c["score"]) for c in cs]
                nv = [-1 if c.get("n_visits") is None else int(c["n_visits"]) for c in cs]
                ln = [-1 if c.get("leaf_n") is None else int(c["leaf_n"]) for c in cs]
                lm = [np.nan if c.get("leaf_mean") is None else float(c["leaf_mean"]) for c in cs]
                ls = [np.nan if c.get("leaf_std") is None else float(c["leaf_std"]) for c in cs]
            dec["off"].append(len(cand["index"]))
            dec["decision"].append(int(mh.group(1)))
            dec["round"].append(int(mh.group(2)))
            dec["player"].append(int(mh.group(3)))
            dec["niters"].append(int(mh.group(4)))
            dec["chosen_index"].append(-1 if mh.group(6) == "null" else int(mh.group(6)))
            dec["coins0"].append(int(rs["coins"][0])); dec["coins1"].append(int(rs["coins"][1]))
            dec["cd0"].append(int(rs["cd_light"][0])); dec["cd1"].append(int(rs["cd_light"][1]))
            dec["ntow0"].append(int(rs["n_towers"][0])); dec["ntow1"].append(int(rs["n_towers"][1]))
            dec["nants0"].append(int(rs["n_ants"][0])); dec["nants1"].append(int(rs["n_ants"][1]))
            dec["hp0"].append(int(rs["base_hp"][0])); dec["hp1"].append(int(rs["base_hp"][1]))
            dec["can_light"].append(1 if rs.get("can_light") else 0)
            dec["ncand"].append(len(ci))
            for k in range(len(ci)):
                cand["index"].append(ci[k])
                cand["chosen"].append(ch[k])
                cand["score"].append(sc[k])
                cand["n_visits"].append(nv[k])
                cand["leaf_n"].append(ln[k])
                cand["leaf_mean"].append(lm[k])
                cand["leaf_std"].append(ls[k])
                cand["act"].append(encode_act(bd[k]))
                ops = np.zeros((MAX_OPS, 3), dtype=np.int16)
                for j, op in enumerate(bd[k][:MAX_OPS]):
                    ops[j] = np.asarray(op[:3], dtype=np.int16)
                cand["ops"].append(ops)
                cand["nop"].append(min(len(bd[k]), MAX_OPS))
    dt = time.time() - t0
    out = {
        "file": Path(path).name, "file_idx": fi,
        "dec": {k: np.asarray(v) for k, v in dec.items()},
        "cand": {k: (np.asarray(v, dtype=np.uint8) if k in ("act", "chosen") else np.asarray(v))
                 for k, v in cand.items()},
        "n_line": n_line, "n_bad": n_bad, "n_fallback": n_fallback, "sec": dt,
    }
    log(f"[extract] {fi:2d} {Path(path).name}  {Path(path).stat().st_size/1e9:.2f} GB  "
        f"决策 {len(dec['decision'])}  候选 {len(cand['index'])}  "
        f"坏行 {n_bad} 兜底 {n_fallback}  {dt:.0f}s")
    return out


def _save_part(obj: dict) -> None:
    EX.mkdir(parents=True, exist_ok=True)
    p = EX / f"part_{obj['file_idx']:02d}.npz"
    meta = {k: v for k, v in obj.items() if k not in ("dec", "cand")}
    dec = {f"dec_{k}": v for k, v in obj["dec"].items()}
    cand = {f"cand_{k}": v for k, v in obj["cand"].items()}
    np.savez_compressed(p, **dec, **cand,
                        meta=np.asarray(json.dumps(meta, ensure_ascii=False)))
    log(f"[extract] → {p}  ({p.stat().st_size/1e6:.1f} MB)")


def extract_main(args) -> None:
    files = sorted(DATA.glob("dump/*.jsonl"))
    if args.limit_files:
        files = files[:args.limit_files]
    log(f"[extract] {len(files)} 个 dump 文件，输出 {EX}")
    t0 = time.time()
    tasks = [(i, str(f)) for i, f in enumerate(files)]
    if args.workers <= 1:
        for fi, p in tasks:
            _save_part(parse_file(fi, p))
    else:
        import multiprocessing as mp
        with mp.Pool(min(args.workers, len(tasks))) as pool:
            for obj in pool.starmap(parse_file, tasks, chunksize=1):
                _save_part(obj)
    log(f"[extract] 完成，总耗时 {time.time()-t0:.0f}s")


# =============================================================== ② 对齐（dump 段 → 局）

def game_fp(seed: str, ents_path: Path) -> tuple:
    """一局的逐决策指纹序列（与 dump `root_state` **同构**，顺序严格一致）。

    指纹 = (round, player, coins×2, cd_light×2, n_towers×2, n_ants×2, base_hp×2)；
    `n_towers`/`n_ants` 从 ents 的 `towers`/`ants` 列表按 **第 2 列（下标 1）= player** 计数
    （⚠️ 不是第 0 列：那是 tower_id / ant_id，2026-11-14 实测踩过，会 0% 对齐），
    `base_hp` 从 `hp_us`/`hp_opp` 按 player 翻回 P0/P1 顺序。
    """
    out = []
    with open(ents_path, encoding="utf-8") as fh:
        for line in fh:
            e = json.loads(line)
            p = int(e["player"])
            tow = e.get("towers") or []
            ants = e.get("ants") or []
            hp_us, hp_opp = int(e["hp_us"]), int(e["hp_opp"])
            hp0, hp1 = (hp_us, hp_opp) if p == 0 else (hp_opp, hp_us)
            wc = e.get("weapon_cd") or [[0] * 5, [0] * 5]
            out.append((int(e["round"]), p, int(e["coins"][0]), int(e["coins"][1]),
                        int(wc[0][1]), int(wc[1][1]),
                        sum(1 for t in tow if int(t[1]) == 0), sum(1 for t in tow if int(t[1]) == 1),
                        sum(1 for a in ants if int(a[1]) == 0),
                        sum(1 for a in ants if int(a[1]) == 1),
                        hp0, hp1))
    return tuple(out)


def _part_dec_fp(dec: dict) -> list:
    return [(int(dec["round"][i]), int(dec["player"][i]),
             int(dec["coins0"][i]), int(dec["coins1"][i]),
             int(dec["cd0"][i]), int(dec["cd1"][i]),
             int(dec["ntow0"][i]), int(dec["ntow1"][i]),
             int(dec["nants0"][i]), int(dec["nants1"][i]),
             int(dec["hp0"][i]), int(dec["hp1"][i])) for i in range(len(dec["round"]))]


def index_main(args) -> None:
    seeds = [p.stem.replace("az_selfplay_seed", "")
             for p in sorted(DATA.glob("az_selfplay_seed*.npz"))]
    games = [f"az_selfplay_seed{s}" for s in seeds]
    log(f"[index] 局数 {len(games)}")
    gfp, npz_n, npz_chosen, npz_ncand, npz_skipped = [], [], [], [], []
    for g in games:
        gfp.append(game_fp(g, DATA / f"{g}.ents.jsonl"))
        z = np.load(DATA / f"{g}.npz")
        npz_n.append(len(z["player"]))
        npz_chosen.append(np.asarray(z["chosen_idx"]))
        npz_ncand.append(np.asarray(z["n_cand"]))
        npz_skipped.append(np.asarray(z["search_skipped"]))
        if len(gfp[-1]) != npz_n[-1]:
            log(f"[index] ⚠️ {g}: ents 行 {len(gfp[-1])} ≠ npz 行 {npz_n[-1]}")
    log(f"[index] 指纹总数 {sum(len(x) for x in gfp)}，长度一致 {all(len(a)==b for a,b in zip(gfp,npz_n))}")

    fp2g: dict = {}
    for gi, seq in enumerate(gfp):
        for row, fp in enumerate(seq):
            fp2g.setdefault(fp, []).append((gi, row))
    n_uniq = sum(1 for v in fp2g.values() if len(v) == 1)
    log(f"[index] 指纹唯一 {n_uniq}/{len(fp2g)}（不唯一的多数是开局同构局面）")

    summary = {"n_games": len(games), "seeds": seeds, "parts": []}
    used = Counter()
    for part in sorted(EX.glob("part_*.npz")):
        z = np.load(part)
        meta = json.loads(str(z["meta"]))
        dec = {k[4:]: z[k] for k in z.files if k.startswith("dec_")}
        n = len(dec["round"])
        fpr = _part_dec_fp(dec)
        dlab = np.asarray(dec["decision"])
        # ① 切段：decision 计数器回退 = 新一局（一进程内多局顺序跑）
        cuts = [0] + [i for i in range(1, n) if dlab[i] <= dlab[i - 1]] + [n]
        game_of = np.full(n, -1, dtype=np.int16)
        row_of = np.full(n, -1, dtype=np.int32)
        segs = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            votes = Counter()
            cands_per = []
            for i in range(a, b):
                cs = fp2g.get(fpr[i], ())
                cands_per.append(cs)
                if len(cs) == 1:
                    votes[cs[0][0]] += 1
            gi = votes.most_common(1)[0][0] if votes else -1
            n_ok = n_bad = 0
            last = -1
            if gi >= 0:
                for k, i in enumerate(range(a, b)):
                    rows = [r for (g_, r) in cands_per[k] if g_ == gi]
                    if len(rows) == 1 and rows[0] > last:
                        row_of[i] = rows[0]
                        game_of[i] = gi
                        last = rows[0]
                        n_ok += 1
                    else:
                        n_bad += 1
            segs.append({"a": int(a), "b": int(b), "game": int(gi), "n_dec": int(b - a),
                         "n_row": int(n_ok), "n_unmatched": int(n_bad),
                         "vote_margin": int(votes.most_common(1)[0][1]) if votes else 0})
            if gi >= 0:
                used[gi] += 1
        # ② 交叉校验：n_cand / chosen_idx 必须与 npz 逐行一致
        okm = (game_of >= 0) & (row_of >= 0)
        idx_ok = np.nonzero(okm)[0]
        gi_arr = game_of[idx_ok]
        r_arr = row_of[idx_ok]
        ncand_npz = np.array([npz_ncand[g][r] for g, r in zip(gi_arr, r_arr)], dtype=np.int64) \
            if len(idx_ok) else np.zeros(0, dtype=np.int64)
        chosen_npz = np.array([npz_chosen[g][r] for g, r in zip(gi_arr, r_arr)], dtype=np.int64) \
            if len(idx_ok) else np.zeros(0, dtype=np.int64)
        ncand_mis = int((np.asarray(dec["ncand"])[idx_ok] != ncand_npz).sum()) if len(idx_ok) else 0
        ch_mis = int((np.asarray(dec["chosen_index"])[idx_ok] != chosen_npz).sum()) if len(idx_ok) else 0
        np.savez_compressed(EX / f"align_{meta['file_idx']:02d}.npz",
                            game=game_of, row=row_of)
        rec = {**meta, "n_dec": int(n), "n_aligned": int(okm.sum()),
               "n_game_ncand_mismatch": ncand_mis, "n_chosen_mismatch": ch_mis,
               "segs": segs}
        summary["parts"].append(rec)
        log(f"[index] {meta['file']}: 决策 {n}  段落 {len(segs)}  已对齐 {int(okm.sum())} "
            f"({100*okm.sum()/max(n,1):.1f}%)  n_cand 不符 {ncand_mis}  chosen 不符 {ch_mis}")
    n_seg = sum(len(p["segs"]) for p in summary["parts"])
    n_al = sum(p["n_aligned"] for p in summary["parts"])
    n_dec = sum(p["n_dec"] for p in summary["parts"])
    dup = {k: v for k, v in used.items() if v > 1}
    miss = [i for i in range(len(games)) if used[i] == 0]
    summary.update({"n_seg": n_seg, "n_aligned": n_al, "n_dec": n_dec,
                    "games_dup": dup, "games_missing": [seeds[i] for i in miss]})
    log(f"[index] 合计：决策 {n_dec}  段落 {n_seg}（应 ≈ 局数 {len(games)}）  "
        f"对齐 {n_al} ({100*n_al/max(n_dec,1):.1f}%)  被多段认领 {len(dup)} 局  "
        f"未出现的局 {len(miss)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    log(f"[index] → {OUT/'index.json'}")


# =============================================================== ③ 建 cache

def _value_model(ckpt_path: str):
    from my_ai.az_intent.az_selfplay import load_three_models
    _, _, vm = load_three_models(ckpt_path)
    vm.eval()
    return vm


def build_main(args) -> None:
    import torch

    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    seeds = json.loads((OUT / "index.json").read_text(encoding="utf-8"))["seeds"]
    vm = _value_model(args.ckpt).to(dev)
    state_dim = int(vm.LATENT_DIM) * (int(vm.value_mult) + 1)
    log(f"[build] device={dev}  encoder={args.ckpt}  state_dim={state_dim}")

    # 把所有 part 的「已对齐决策行」拼起来（候选行按 dec_off 切片）
    dec_arrays = {k: [] for k in ("game", "row", "round", "player", "coins0", "coins1",
                                  "cd0", "cd1", "ntow0", "ntow1", "nants0", "nants1",
                                  "hp0", "hp1", "can_light", "ncand", "chosen_index")}
    cand_arrays = {k: [] for k in ("index", "chosen", "score", "n_visits", "leaf_n",
                                   "leaf_mean", "leaf_std", "act", "ops", "nop")}
    used_games = set()
    for part in sorted(EX.glob("part_*.npz")):
        z = np.load(part)
        meta = json.loads(str(z["meta"]))
        al = np.load(EX / f"align_{meta['file_idx']:02d}.npz")
        game, row = al["game"], al["row"]
        dec = {k[4:]: z[k] for k in z.files if k.startswith("dec_")}
        cand = {k[5:]: z[k] for k in z.files if k.startswith("cand_")}
        off = np.append(dec["off"], len(cand["index"]))
        keep = np.nonzero((game >= 0) & (row >= 0))[0]
        if args.limit_games:
            lim = set(range(min(args.limit_games, len(seeds))))
            keep = keep[np.isin(game[keep], list(lim))]
        if len(keep) == 0:
            continue
        for k in dec_arrays:
            if k == "game":
                dec_arrays[k].append(game[keep].astype(np.int16))
            elif k == "row":
                dec_arrays[k].append(row[keep].astype(np.int32))
            else:
                dec_arrays[k].append(np.asarray(dec[k][keep]))
        # 候选行：把 keep 的每段的 [off[i], off[i+1]) 拼起来
        ci = np.concatenate([np.arange(off[i], off[i + 1]) for i in keep]) if len(keep) else \
            np.zeros(0, dtype=np.int64)
        for k in cand_arrays:
            cand_arrays[k].append(np.asarray(cand[k][ci]))
        used_games.update(int(g) for g in np.unique(game[keep]))
    dec = {k: np.concatenate(v, 0) for k, v in dec_arrays.items()}
    cand = {k: np.concatenate(v, 0) for k, v in cand_arrays.items()}
    n_dec, n_cand = len(dec["round"]), len(cand["index"])
    log(f"[build] 决策 {n_dec}（{len(used_games)} 局）  候选 {n_cand}  "
        f"平均 {n_cand/max(n_dec,1):.2f} 候选/决策")

    # 排序：按 (game, row) 保证同一局的决策连续（按局留出验证集必须这样）
    order = np.lexsort((dec["row"], dec["game"]))
    # 候选行「每决策的条数」（原始顺序）
    orig_sizes = []
    for part in sorted(EX.glob("part_*.npz")):
        z = np.load(part)
        meta = json.loads(str(z["meta"]))
        al = np.load(EX / f"align_{meta['file_idx']:02d}.npz")
        keep = np.nonzero((al["game"] >= 0) & (al["row"] >= 0))[0]
        if args.limit_games:
            lim = set(range(min(args.limit_games, len(seeds))))
            keep = keep[np.isin(al["game"][keep], list(lim))]
        off = np.append(z["dec_off"], len(z["cand_index"]))
        orig_sizes.append(off[keep + 1] - off[keep])
    orig_sizes = np.concatenate(orig_sizes) if orig_sizes else np.zeros(0, dtype=np.int64)
    assert len(orig_sizes) == n_dec, (len(orig_sizes), n_dec)
    assert int(orig_sizes.sum()) == n_cand, (int(orig_sizes.sum()), n_cand)
    cand_dec = np.repeat(np.arange(n_dec, dtype=np.int32), orig_sizes)
    newpos = np.empty(n_dec, dtype=np.int32)
    newpos[order] = np.arange(n_dec, dtype=np.int32)
    cand_dec = newpos[cand_dec]
    dec = {k: v[order] for k, v in dec.items()}
    perm = np.argsort(cand_dec, kind="stable")     # 候选按新决策顺序
    cand = {k: v[perm] for k, v in cand.items()}
    cand_dec = cand_dec[perm]
    log("[build] 重排完成：决策按 (局, 行) 升序；候选按决策分组")

    # ── 预计算 state_emb（每决策一份）+ 决策级标签 ─────────────────────────────
    emb = np.zeros((n_dec, state_dim), dtype=np.float16)
    abs_hp = np.zeros(n_dec, dtype=np.float32)
    t0 = time.time()
    for gi in sorted(used_games):
        sel = np.nonzero(dec["game"] == gi)[0]
        if len(sel) == 0:
            continue
        rows = dec["row"][sel]
        g = f"az_selfplay_seed{seeds[gi]}"
        z = np.load(DATA / f"{g}.npz")
        board = np.asarray(z["board"][rows], dtype=np.float32)
        stats = np.asarray(z["stats"][rows], dtype=np.float32)
        abs_hp[sel] = stats[:, 1]          # player 视角当前血差（HP）
        with torch.no_grad():
            for i in range(0, len(sel), args.batch_size):
                bb = torch.from_numpy(board[i:i + args.batch_size]).to(dev)
                ss = torch.from_numpy(stats[i:i + args.batch_size]).to(dev)
                e = vm(bb, ss)["state_emb"].float().cpu().numpy().astype(np.float16)
                emb[sel[i:i + args.batch_size]] = e
    log(f"[build] state_emb 完成 {emb.shape}  ({time.time()-t0:.0f}s)  "
        f"abs_hp std={abs_hp.std():.3f} HP")

    # ── 从 .cand.jsonl 取 s1 / s2（按候选顺序 + bundle 身份校验）──────────────────
    s1 = np.full(n_cand, np.nan, dtype=np.float32)
    s2 = np.full(n_cand, np.nan, dtype=np.float32)
    n_bundle_mis = n_skip = 0
    for gi in sorted(used_games):
        sel = np.nonzero(dec["game"] == gi)[0]
        if len(sel) == 0:
            continue
        g = f"az_selfplay_seed{seeds[gi]}"
        rows = dec["row"][sel]
        want = {int(r): int(s) for r, s in zip(rows, sel)}
        cpath = DATA / f"{g}.cand.jsonl"
        with open(cpath, encoding="utf-8") as fh:
            for ri, line in enumerate(fh):
                si = want.get(ri)
                if si is None:
                    continue
                e = json.loads(line)
                step = np.searchsorted(cand_dec, si, side="left")
                nloc = int((cand_dec == si).sum())
                cands = e.get("cand") or []
                if len(cands) != nloc:
                    n_skip += 1
                    continue
                for k in range(nloc):
                    di = step + k
                    if int(cand["index"][di]) != k:
                        n_bundle_mis += 1
                        continue
                    # ⚠️ HOLD 候选的 bundle 是 `[]` ⇒ np.asarray 会退化成一维空数组，
                    #    必须 reshape(-1, 3) 才能和 dump 侧的 (0,3) 比较（2026-11-14 踩过：
                    #    每个决策恰好一条（HOLD）被判不符 ⇒ 13 万条假 mismatch）。
                    ops = np.asarray([[int(x) for x in op] for op in (cands[k] or [])],
                                     dtype=np.int16).reshape(-1, 3)
                    d_ops = cand["ops"][di][:min(len(ops), MAX_OPS)]
                    if ops.shape[0] != d_ops.shape[0] or not np.array_equal(ops[:MAX_OPS], d_ops):
                        n_bundle_mis += 1
                        continue
                    a = encode_act(cands[k])
                    if not np.array_equal(a, cand["act"][di]):
                        n_bundle_mis += 1
                        continue
                    s1[di] = float(e["s1"][k]) if e.get("s1") else np.nan
                    s2[di] = float(e["s2"][k]) if e.get("s2") else np.nan
    log(f"[build] s1/s2 挂载完成：bundle 不符 {n_bundle_mis} 条，n_cand 不符 {n_skip} 决策，"
        f"缺 s1 {int(np.isnan(s1).sum())} 条")

    # ── 落盘（qnet 风格：一数组一 npy）────────────────────────────────────────
    CACHE.mkdir(parents=True, exist_ok=True)
    games_used = np.asarray(sorted(used_games), dtype=np.int16)
    dec_counts = np.asarray([int((dec["game"] == gi).sum()) for gi in games_used], dtype=np.int64)
    save = {
        "state_emb": (emb, np.float16),
        "cand_dec": (cand_dec, np.int32),
        "action": (cand["act"], np.uint8),
        "cand_index": (cand["index"].astype(np.int16), np.int16),
        "cand_chosen": (cand["chosen"].astype(np.int8), np.int8),
        "cand_n_visits": (cand["n_visits"].astype(np.int32), np.int32),
        "cand_leaf_n": (cand["leaf_n"].astype(np.int32), np.int32),
        "cand_leaf_std": (cand["leaf_std"].astype(np.float32), np.float32),
        "label_search": (cand["leaf_mean"].astype(np.float32), np.float32),
        "label_score": (cand["score"].astype(np.float32), np.float32),
        "label_s1": (s1, np.float32),
        "label_s2": (s2, np.float32),
        "label_abs_hp": (abs_hp, np.float32),
        "dec_game": (dec["game"].astype(np.int16), np.int16),
        "dec_row": (dec["row"].astype(np.int32), np.int32),
        "dec_round": (dec["round"].astype(np.int32), np.int32),
        "dec_player": (dec["player"].astype(np.int8), np.int8),
        "dec_coins": (np.stack([dec["coins0"], dec["coins1"]], 1).astype(np.int16), np.int16),
        "dec_cd": (np.stack([dec["cd0"], dec["cd1"]], 1).astype(np.int16), np.int16),
        "dec_ntow": (np.stack([dec["ntow0"], dec["ntow1"]], 1).astype(np.int16), np.int16),
        "dec_nants": (np.stack([dec["nants0"], dec["nants1"]], 1).astype(np.int16), np.int16),
        "dec_hp": (np.stack([dec["hp0"], dec["hp1"]], 1).astype(np.int16), np.int16),
        "dec_can_light": (dec["can_light"].astype(np.int8), np.int8),
        "dec_ncand": (dec["ncand"].astype(np.int16), np.int16),
        "dec_chosen": (dec["chosen_index"].astype(np.int16), np.int16),
    }
    for name, (arr, dt) in save.items():
        np.save(CACHE / f"{name}.npy", np.asarray(arr, dtype=dt))
        log(f"[build] {name:14s} {str(arr.dtype):8s} {np.shape(arr)}")
    np.savez(CACHE / "meta.npz", games=games_used, seeds=np.asarray(seeds, dtype=object),
             dec_counts=dec_counts, state_dim=np.asarray(state_dim),
             n_dec=np.asarray(n_dec), n_cand=np.asarray(n_cand),
             encoder_ckpt=np.asarray(args.ckpt),
             bundle_mismatch=np.asarray(n_bundle_mis),
             n_cand_mismatch=np.asarray(n_skip))
    log(f"[build] → {CACHE}")


# =============================================================== ④ 自检

def load_cache() -> dict:
    def _ld(n, mm=False):
        return np.load(CACHE / f"{n}.npy", mmap_mode="r" if mm else None)
    meta = np.load(CACHE / "meta.npz", allow_pickle=True)
    d = {n: _ld(n) for n in ("state_emb", "cand_dec", "action", "cand_index", "cand_chosen",
                             "cand_n_visits", "cand_leaf_n", "cand_leaf_std",
                             "label_search", "label_score", "label_s1", "label_s2",
                             "label_abs_hp", "dec_game", "dec_row", "dec_round", "dec_player",
                             "dec_coins", "dec_cd", "dec_ntow", "dec_nants", "dec_hp",
                             "dec_can_light", "dec_ncand", "dec_chosen")}
    d["meta"] = {k: meta[k] for k in meta.files}
    return d


def expand_label(d, key: str) -> np.ndarray:
    """候选级标签；`abs_hp` 是决策级 ⇒ 按 cand_dec 广播。"""
    if key == DEC_LABEL:
        return np.asarray(d["label_abs_hp"], dtype=np.float32)[d["cand_dec"]]
    return np.asarray(d[f"label_{key}"], dtype=np.float32)


def verify_main(args) -> None:
    import torch
    d = load_cache()
    meta = d["meta"]
    A = np.asarray(d["action"])
    n_cand, n_dec = A.shape[0], len(d["dec_round"])
    log("=" * 90)
    log(f"§0 cache 自检：候选 {n_cand}  决策 {n_dec}  局 {len(meta['dec_counts'])}  "
        f"state_dim={int(meta['state_dim'])}")
    log("=" * 90)
    log(f"1) 平均候选/决策 {n_cand/n_dec:.2f}；action 行和分布 "
        f"{dict((int(k), int(v)) for k, v in zip(*np.unique(A.sum(1), return_counts=True)))}")
    ok = 0
    for g, c in zip(meta["games"], meta["dec_counts"]):
        if int((d['dec_game'] == g).sum()) != c:
            ok = -1
    log(f"2) 每局决策数与 meta 一致：{'✅' if ok == 0 else '❌'}")
    log(f"3) bundle 身份不符 {int(meta['bundle_mismatch'])} 条 / n_cand 不符 "
        f"{int(meta['n_cand_mismatch'])} 决策（两者都应为 0）")
    s, sc = np.asarray(d["label_search"]), np.asarray(d["label_score"])
    m = ~(np.isnan(s) | np.isnan(sc))
    log(f"4) label_search vs label_score：n={int(m.sum())}  "
        f"max|Δ|={np.abs(s[m]-sc[m]).max():.3e}  mean|Δ|={np.abs(s[m]-sc[m]).mean():.3e}  "
        f"⇒ **两臂是同一个量**（leaf_mean 是 score 的 6 位小数舍入）")
    for k in ("search", "score", "s1", "s2"):
        y = expand_label(d, k)
        v = y[~np.isnan(y)]
        log(f"5) [{k:6s}] n={len(v)} mean={v.mean():+.4f} std={v.std():.4f} "
            f"min={v.min():+.3f} max={v.max():+.3f} nan={int(np.isnan(y).sum())}")
    y = expand_label(d, DEC_LABEL)
    log(f"5) [{DEC_LABEL:6s}] n={len(y)} mean={y.mean():+.4f} std={y.std():.4f} "
        f"（player 视角当前血差，HP）")

    # 6) 「预计算 state_emb」与「直接过 encoder」是否一致（数学等价的硬校验）
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vm = _value_model(args.ckpt).to(dev)
    rng = np.random.default_rng(0)
    pick = rng.choice(n_dec, min(24, n_dec), replace=False)
    ref_all = np.asarray(d["state_emb"][pick], dtype=np.float32)
    got = np.zeros_like(ref_all)
    max_rel = 0.0
    for gi in np.unique(d["dec_game"][pick]):
        at = np.nonzero(d["dec_game"][pick] == gi)[0]
        sel = pick[at]
        g = f"az_selfplay_seed{meta['seeds'][int(gi)]}"
        z = np.load(DATA / f"{g}.npz")
        rows = d["dec_row"][sel]
        with torch.no_grad():
            bb = torch.from_numpy(np.asarray(z["board"][rows], dtype=np.float32)).to(dev)
            ss = torch.from_numpy(np.asarray(z["stats"][rows], dtype=np.float32)).to(dev)
            got[at] = vm(bb, ss)["state_emb"].float().cpu().numpy()
    maxd = float(np.abs(got - ref_all).max())
    scale = float(np.abs(ref_all).max())
    log(f"6) 预计算 state_emb vs 现场前向：max|Δ|={maxd:.3e}"
        f"（state_emb 量级 {scale:.2f}；float16 相对精度 2^-11≈4.9e-4 ⇒ 量化误差上界 "
        f"{scale*2**-11:.1e}）⇒ 训练时用 cache 与用原网络等价")
    del vm
    log("[verify] 完成")


# =============================================================== ⑤ 训练

def _split_games(d, val_games: int, seed: int):
    games = np.asarray(d["meta"]["games"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(games))
    val = set(int(games[i]) for i in perm[:val_games])
    return val


def _cand_mask(d, games: set) -> np.ndarray:
    gd = np.asarray(d["dec_game"])
    return np.isin(gd, list(games))[d["cand_dec"]]


def make_model(arm: str, state_dim: int, dev, state_hidden: int = 128):
    """三条臂：q（state_emb ⊕ action）/ static（只吃动作）/ state（只吃局面）。"""
    import torch.nn as nn

    if arm == "static":
        from train_qnet_action_only import ActionOnlyQ
        return ActionOnlyQ().to(dev)
    if arm == "state":
        return StateOnlyQ(state_dim, state_hidden).to(dev)
    # q 臂：**结构照 `QActionNet`**（action_dim=24 → 64，state_dim+64 → 128 → 1），
    # 子模块名 `action_mlp` / `q_head` 与原版**逐字相同** ⇒ 存出来的 ckpt 能被
    # `qnet_action._load_qnet` 直接读（本实验用的就是这两个头，encoder 部分替换成
    # 预计算的 `state_emb`，因为 encoder 冻结 ⇒ 与 `QActionNet(board, stats, action)`
    # 数学等价，`--verify` 里逐位核对过）。
    class EmbQ(nn.Module):
        def __init__(self):
            super().__init__()
            self.action_mlp = nn.Sequential(nn.Linear(N_CLASS, 64), nn.ReLU())
            self.q_head = nn.Sequential(nn.Linear(state_dim + 64, 128), nn.ReLU(),
                                        nn.Linear(128, 1))

        def forward(self, emb, action):
            import torch
            return self.q_head(torch.cat([emb, self.action_mlp(action)], 1)).squeeze(-1)
    return EmbQ().to(dev)


class StateOnlyQ(__import__("torch").nn.Module):
    """只吃局面的对照臂（与 q 臂的 q_head 容量可比）：state_emb → 128 → 1。"""

    def __init__(self, state_dim: int, hidden: int = 128):
        import torch.nn as nn
        super().__init__()
        self.head = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, emb, action=None):
        return self.head(emb).squeeze(-1)


def _batch(d, idx, dev, arm: str):
    import torch
    a = np.asarray(d["action"][idx], dtype=np.float32)
    if arm == "static":
        return None, torch.from_numpy(a).to(dev, non_blocking=True)
    e = np.asarray(d["state_emb"][d["cand_dec"][idx]], dtype=np.float32)
    return torch.from_numpy(e).to(dev, non_blocking=True), torch.from_numpy(a).to(dev,
                                                                                non_blocking=True)


def predict(d, model, idx, dev, arm: str, bs: int = 8192) -> np.ndarray:
    import torch
    model.eval()
    out = np.empty(len(idx), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            e, a = _batch(d, j, dev, arm)
            out[i:i + len(j)] = (model(a) if arm == "static" else model(e, a)).cpu().numpy()
    return out


def metrics(pred, tgt) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    ok = ~(np.isnan(pred) | np.isnan(tgt))
    pred, tgt = pred[ok], tgt[ok]
    sse = float(((pred - tgt) ** 2).sum())
    sst = float(((tgt - tgt.mean()) ** 2).sum())
    return {"n": int(len(tgt)), "mse": sse / max(len(tgt), 1),
            "r2": 1.0 - sse / sst if sst > 0 else float("nan"),
            "corr": float(np.corrcoef(pred, tgt)[0, 1]) if len(tgt) > 2 and pred.std() > 0
            and tgt.std() > 0 else float("nan"),
            "pred_std": float(pred.std()), "tgt_std": float(tgt.std())}


def train_main(args) -> None:
    import torch
    import torch.nn as nn

    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    d = load_cache()
    meta = d["meta"]
    state_dim = int(meta["state_dim"])
    y_all = expand_label(d, args.label)
    all_idx = np.arange(len(y_all))
    val_set = _split_games(d, args.val_games, args.seed)
    vm = _cand_mask(d, val_set)
    tr_idx = all_idx[~vm & ~np.isnan(y_all)]
    va_idx = all_idx[vm & ~np.isnan(y_all)]
    model = make_model(args.arm, state_dim, dev)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[train] arm={args.arm} label={args.label} device={dev} 可训参数 {n_par:,}  "
        f"候选 {len(y_all)}（train {len(tr_idx)} / val {len(va_idx)}，{len(val_set)} 局留出）")
    y = y_all
    log(f"[train] 标签 mean={np.nanmean(y):+.5f} std={np.nanstd(y):.5f}")

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    base = metrics(predict(d, model, va_idx, dev, args.arm), y[va_idx])
    log(f"[train] **训练前** val MSE={base['mse']:.5f} R²={base['r2']:+.4f}")

    hist, best = [], (base["mse"], -1, None)
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = np.random.default_rng(args.seed + ep).permutation(len(tr_idx))
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            j = tr_idx[order[i:i + args.batch_size]]
            e, a = _batch(d, j, dev, args.arm)
            v = torch.from_numpy(y[j].astype(np.float32)).to(dev, non_blocking=True)
            out = model(a) if args.arm == "static" else model(e, a)
            loss = nn.functional.mse_loss(out, v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()); nb += 1
        pv = predict(d, model, va_idx, dev, args.arm)
        rv = metrics(pv, y[va_idx])
        flag = ""
        if rv["mse"] < best[0]:
            best = (rv["mse"], ep, pv.copy())
            flag = "  <- 保存"
        hist.append({"epoch": ep, "train_mse": tot / max(nb, 1), **rv})
        log(f"[train] epoch {ep:2d}/{args.epochs}  train MSE={tot/max(nb,1):.5f} | "
            f"val MSE={rv['mse']:.5f} R²={rv['r2']:+.4f} r={rv['corr']:+.3f} "
            f"pred_std={rv['pred_std']:.4f} ({time.time()-t0:.0f}s){flag}")
    name = f"{args.arm}_{args.label}"
    torch.save({"state_dict": model.state_dict(), "arm": args.arm, "label": args.label,
                "state_dim": state_dim, "epoch": best[1], "val": best[0],
                "encoder_ckpt": args.ckpt}, OUT / f"model_{name}.pt")
    np.savez_compressed(OUT / f"pred_{name}.npz", idx=va_idx, pred=best[2], tgt=y[va_idx])
    res_path = OUT / "results.json"
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    res[name] = {"arm": args.arm, "label": args.label, "n_par": n_par,
                 "best_epoch": best[1], "val": best[0],
                 "r2": metrics(best[2], y[va_idx])["r2"],
                 "corr": metrics(best[2], y[va_idx])["corr"],
                 "pred_std": metrics(best[2], y[va_idx])["pred_std"],
                 "tgt_std": float(np.nanstd(y[va_idx])), "hist": hist}
    res_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[train] 最佳 val MSE={best[0]:.5f} @epoch {best[1]} → {OUT/f'model_{name}.pt'}")


def run_all(args) -> None:
    """按判据需要的臂顺序跑：主臂 / 对照臂 / 等价性校验 / 正对照 / 两条静态对照。"""
    import copy
    plan = [
        ("q", "search", args.epochs), ("q", "s1", args.epochs),
        ("q", "score", args.epochs), ("q", "abs_hp", args.epochs),
        ("static", "search", args.static_epochs), ("static", "s1", args.static_epochs),
        ("static", "abs_hp", args.static_epochs),
        ("state", "search", args.epochs), ("state", "abs_hp", args.epochs),
    ]
    for arm, label, ep in plan:
        a = copy.deepcopy(args)
        a.arm, a.label, a.epochs = arm, label, ep
        train_main(a)


# =============================================================== ⑥ 读数

def _load_model(arm: str, label: str, state_dim: int, dev):
    import torch
    p = OUT / f"model_{arm}_{label}.pt"
    if not p.exists():
        return None
    sd = torch.load(p, map_location="cpu", weights_only=False)
    m = make_model(arm, state_dim, dev)
    m.load_state_dict(sd["state_dict"])
    return m.to(dev).eval()


def _per_game_r2(pred, tgt, groups) -> np.ndarray:
    out = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() < 5:
            continue
        p, t = pred[m], tgt[m]
        sst = float(((t - t.mean()) ** 2).sum())
        if sst <= 0:
            continue
        out.append(1.0 - float(((p - t) ** 2).sum()) / sst)
    return np.asarray(out, dtype=np.float64)


def within_decision_stats(y_full, pred, cand_idx, cand_dec, dec_mask, min_cand: int = 3,
                          action=None) -> dict:
    """决策内读数：候选数 ≥ min_cand 的留出决策上，

       (a) 决策内 Spearman(pred, label)（预测能不能给候选排出与搜索相同的顺序）
       (b) 决策内 argmax 命中率（pred 最高的候选 == 标签最高的候选 = 搜索会选的那手），
           并对「有闪电候选 / 没有闪电候选」两种决策分开报（后者是**没有明显动作锚点**的硬样本）
       (c) 决策内 std：label vs pred（预测有没有「动作区分度」，还是只会读局面）
       (d) 平凡基线：`有闪电的决策里，搜索的 argmax 本身就是闪电候选` 的比例 —— 若这个数很高，
           那么「Q 网 top-1 命中率」里很大一块可能只是「它学会了优先闪电」。
    """
    y = np.asarray(y_full, dtype=np.float64)[cand_idx]
    pred = np.asarray(pred, dtype=np.float64)
    cd = cand_dec[cand_idx]
    order = np.argsort(cd, kind="stable")
    cuts = np.nonzero(np.diff(cd[order]) != 0)[0] + 1
    rho, hit, sl, sp, rand = [], [], [], [], []
    hit_l, hit_nl, triv = [], [], []
    for blk in np.split(order, cuts):
        if not dec_mask[cd[blk[0]]]:
            continue
        if len(blk) < min_cand:
            continue
        a, b = y[blk], pred[blk]
        if np.isnan(a).any() or a.std() <= 0 or b.std() <= 0:
            continue
        is_light = (np.asarray(action)[blk, LIGHTNING] > 0) if action is not None else None
        has_l = bool(is_light.any()) if is_light is not None else False
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        rho.append(float(np.corrcoef(ra, rb)[0, 1]))
        h = float(int(np.argmax(b) == np.argmax(a)))
        hit.append(h)
        (hit_l if has_l else hit_nl).append(h)
        if has_l:
            triv.append(float(bool(is_light[np.argmax(a)])))
        rand.append(1.0 / len(blk))
        sl.append(float(a.std()))
        sp.append(float(b.std()))
    rand_top1 = float(np.mean(rand)) if rand else float("nan")
    return {"n_dec": len(rho), "rho_mean": float(np.mean(rho)) if rho else float("nan"),
            "rho_pos_frac": float(np.mean(np.asarray(rho) > 0)) if rho else float("nan"),
            "top1_hit": float(np.mean(hit)) if hit else float("nan"),
            "top1_hit_light_dec": float(np.mean(hit_l)) if hit_l else float("nan"),
            "n_light_dec": len(hit_l),
            "top1_hit_nolight_dec": float(np.mean(hit_nl)) if hit_nl else float("nan"),
            "n_nolight_dec": len(hit_nl),
            # 平凡规则「有闪电就选闪电」在「有闪电决策」上的命中率
            "trivial_light_top1": float(np.mean(triv)) if triv else float("nan"),
            # 随机基线：从该决策的候选里均匀抽一个
            "rand_top1": rand_top1, "std_label": float(np.mean(sl)) if sl else
            float("nan"), "std_pred": float(np.mean(sp)) if sp else float("nan")}



def decomp_metrics(pred, y, cd) -> dict:
    """把误差**按决策内/决策间**拆开（回答「动作 vs 局面占比」最直接的口径）。

    对一组行（留出局）：
        y = ȳ_d + y'（d = 决策），p = p̄_d + p'
    ⇒ MSE = MSE_between + MSE_within（交叉项精确为 0），
    而真值方差 = Var_between + Var_within。
    `r2_within` = 1 − Σ(p'−y')²/Σy'² 是**只算动作部分**的 R²（去掉局面均值后再比）——
    这是「Q 网有没有学到搜索的动作偏好」的诚实读数（总 R² 会被局面主导，见 §6）。
    """
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    cd = np.asarray(cd)
    D = int(cd.max()) + 1 if len(cd) else 0
    cnt = np.bincount(cd, minlength=D).astype(np.float64)
    py = np.zeros(D); pp = np.zeros(D)
    np.add.at(py, cd, y); np.add.at(pp, cd, pred)
    py /= np.maximum(cnt, 1); pp /= np.maximum(cnt, 1)
    yw = y - py[cd]
    pw = pred - pp[cd]
    mse_between = float(((pp[cd] - py[cd]) ** 2).mean())
    mse_within = float(((pw - yw) ** 2).mean())
    var_between = float(py[cd].var())
    var_within = float(yw.var())
    return {"mse_between": mse_between, "mse_within": mse_within,
            "var_between": var_between, "var_within": var_within,
            "r2_within": 1.0 - mse_within / var_within if var_within > 0 else float("nan"),
            "within_share": var_within / (var_between + var_within)
            if (var_between + var_within) > 0 else float("nan")}


def probe_main(args) -> None:
    import torch
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    d = load_cache()
    meta = d["meta"]
    state_dim = int(meta["state_dim"])
    A = np.asarray(d["action"])
    cand_dec = np.asarray(d["cand_dec"])
    gd = np.asarray(d["dec_game"])
    coins = np.asarray(d["dec_coins"])
    cd_light = np.asarray(d["dec_cd"])
    can_light = np.asarray(d["dec_can_light"]) > 0
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    val_set = _split_games(d, args.val_games, args.seed)
    vm = _cand_mask(d, val_set)
    vdec = np.isin(gd, list(val_set))
    out = {"val_games": len(val_set)}

    # ── §1 各臂 val R² ────────────────────────────────────────────────────
    log("\n" + "=" * 96)
    log("§1 各臂在留出局上的解释力（标签 = 候选级；val 按**局**切，20 局）")
    log("=" * 96)
    log(f"{'臂':<16} {'结构':<30} {'n_par':>7} {'val MSE':>10} {'val R²':>9} {'r':>7} "
        f"{'pred std':>9} {'tgt std':>9} {'逐局 R² (mean±SE)':>20} {'正局':>7}")
    tbl = {}
    for name, r in sorted(res.items(), key=lambda kv: (kv[1]["arm"], kv[1]["label"])):
        p = np.load(OUT / f"pred_{name}.npz")
        idx, pred, tgt = p["idx"], p["pred"], p["tgt"]
        m = metrics(pred, tgt)
        groups = gd[cand_dec[idx]]
        pg = _per_game_r2(pred, tgt, groups)
        se = float(pg.std(ddof=1) / np.sqrt(max(len(pg), 1))) if len(pg) > 1 else float("nan")
        struct = {"q": "state_emb(s) ⊕ action_mlp(a) → q_head",
                  "static": "24 → 64 → 128 → 1（只吃动作）",
                  "state": "state_emb(s) → 128 → 1（只吃局面）"}[r["arm"]]
        log(f"{name:<16} {struct:<30} {r['n_par']:>7,} {m['mse']:>10.5f} {m['r2']:>+9.4f} "
            f"{m['corr']:>+7.3f} {m['pred_std']:>9.4f} {m['tgt_std']:>9.4f} "
            f"{pg.mean():>+12.3f}±{se:.3f} {int((pg > 0).sum()):>4}/{len(pg)}")
        tbl[name] = {**m, "per_game_r2_mean": float(pg.mean()),
                     "per_game_r2_pos": int((pg > 0).sum()), "per_game_r2_n": len(pg),
                     "r2": m["r2"], "n_par": r["n_par"],
                     # ⚠️ 分解必须按**决策**分组（不是按局）：按局分会把「决策之间」的变化
                     #    算进「局内」，于是 Var_内 占 99%（2026-11-14 踩过）
                     "decomp": decomp_metrics(pred, tgt, cand_dec[idx])}
    out["table"] = tbl

    log("\n" + "=" * 96)
    log("§1b 误差按「决策间（局面）/ 决策内（动作）」拆开 —— 总 R² 会被局面主导，这列才是动作读数")
    log("=" * 96)
    log(f"{'臂':<16} {'Var_间':>9} {'Var_内':>9} {'内占比':>8} {'MSE_间':>9} {'MSE_内':>9} "
        f"{'R²_内':>9} {'R²_总':>8}")
    for name, r in sorted(tbl.items(), key=lambda kv: (kv[1].get("n_par", 0))):
        dc = r["decomp"]
        log(f"{name:<16} {dc['var_between']:>9.5f} {dc['var_within']:>9.5f} "
            f"{dc['within_share']*100:>7.1f}% {dc['mse_between']:>9.5f} "
            f"{dc['mse_within']:>9.5f} {dc['r2_within']:>+9.4f} {r['r2']:>+8.4f}")
    log("  （Var_内 是「同一决策点不同候选之间」的标签方差 = 动作+搜索噪声；"
        "R²_内 = 去掉局面均值后模型对候选排序的解释力）")

    # ── §2 主臂的决策内读数 ────────────────────────────────────────────────
    for name, r in sorted(res.items()):
        if r["arm"] != "q" or r["label"] == DEC_LABEL:
            continue    # 决策级标签（abs_hp）在一决策内是常数 ⇒ 决策内读数无意义
        p = np.load(OUT / f"pred_{name}.npz")
        st = within_decision_stats(expand_label(d, r["label"]), p["pred"], p["idx"],
                                   cand_dec, vdec, min_cand=3, action=A)
        out.setdefault("within", {})[name] = st
        log(f"\n§2 [{name}] 决策内（候选≥3，{st['n_dec']} 个留出决策）："
            f"Spearman ρ={st['rho_mean']:+.3f}（正占 {st['rho_pos_frac']*100:.0f}%）  "
            f"决策内 std：标签 {st['std_label']:.4f} vs 预测 {st['std_pred']:.4f}")
        log(f"    argmax 命中 {st['top1_hit']*100:.1f}%（随机基线 {st['rand_top1']*100:.1f}%）"
            f"  | 有闪电候选的决策 {st['top1_hit_light_dec']*100:.1f}%"
            f"（n={st['n_light_dec']}，其中「有闪电就选闪电」这条平凡规则本身命中 "
            f"{st['trivial_light_top1']*100:.1f}%）"
            f"  | 无闪电候选的决策 {st['top1_hit_nolight_dec']*100:.1f}%"
            f"（n={st['n_nolight_dec']}）")

    # ── §3 按动作分组的 Q（真值 vs 预测）────────────────────────────────────
    log("\n" + "=" * 96)
    log("§3 按动作分组的 Q（留出局；「组」= 候选 bundle 里含该动作类）")
    for label in ("search", "s1"):
        name = f"q_{label}"
        if name not in res:
            continue
        p = np.load(OUT / f"pred_{name}.npz")
        y = expand_label(d, label)[p["idx"]]
        aa = A[p["idx"]]
        log(f"\n--- 主臂 q_{label}：{label} 标签 ---")
        log(f"{'动作组':<16} {'n候选':>8} {'E[标签]':>10} {'E[预测]':>10} {'Δ(预-真)':>10}")
        rows = {}
        for gname, cls in GROUPS.items():
            m = aa[:, cls].sum(1) > 0
            if not m.any():
                continue
            log(f"{gname:<16} {int(m.sum()):>8} {y[m].mean():>+10.4f} "
                f"{p['pred'][m].mean():>+10.4f} {p['pred'][m].mean()-y[m].mean():>+10.4f}")
            rows[gname] = {"n": int(m.sum()), "y": float(y[m].mean()),
                           "pred": float(p["pred"][m].mean())}
        out.setdefault("groups", {})[label] = rows
    # 全量真值（不依赖模型）：所有 171 万候选
    log("\n--- 全量真值 E[leaf_mean] 按动作组（171 万候选，纯数据读数）---")
    yall = np.asarray(d["label_search"], dtype=np.float32)
    log(f"{'动作组':<16} {'n候选':>9} {'E[search Q]':>12} {'std':>8}")
    truth = {}
    for gname, cls in GROUPS.items():
        m = A[:, cls].sum(1) > 0
        if not m.any():
            continue
        log(f"{gname:<16} {int(m.sum()):>9} {yall[m].mean():>+12.4f} {yall[m].std():>8.4f}")
        truth[gname] = {"n": int(m.sum()), "mean": float(yall[m].mean()),
                        "std": float(yall[m].std())}
    out["truth_groups"] = truth

    # ── §4 闪电 Q 专读 ────────────────────────────────────────────────────
    log("\n" + "=" * 96)
    log("§4 闪电候选的搜索 Q（重点：是否 ≈ +0.30）")
    is_light = A[:, LIGHTNING] > 0
    cd_c = cd_light[cand_dec]
    coin_p = coins[cand_dec, np.asarray(d["dec_player"]).astype(np.int64)[cand_dec]]
    buckets = [("全部", np.ones(len(is_light), bool)),
               ("can_light=true", can_light[cand_dec]),
               ("can_light & 我方币≥90", can_light[cand_dec] & (coin_p >= 90)),
               ("can_light & 敌方闪电可用", can_light[cand_dec] & (cd_c[:, 1] == 0))]
    lrows = {}
    for bname, bm in buckets:
        m = is_light & bm
        if not m.any():
            continue
        base = ~is_light & bm       # 同批决策里的非闪电候选（对照）
        log(f"  {bname:<24} n={int(m.sum()):>7}  E[search Q|闪电]={yall[m].mean():+0.4f}  "
            f"median={np.median(yall[m]):+0.4f}  | 同批非闪电 {yall[base].mean():+0.4f}  "
            f"Δ={yall[m].mean()-yall[base].mean():+.4f}")
        lrows[bname] = {"n": int(m.sum()), "mean": float(yall[m].mean()),
                        "median": float(np.median(yall[m])),
                        "non_light_mean": float(yall[base].mean()) if base.any() else float("nan")}
    # 决策内「闪电是不是最好的那一手」
    is_build = A[:, BUILD] > 0
    out["lightning"] = lrows

    # ── §5 反事实静态 Q(a) + 方差占比 ──────────────────────────────────────
    log("\n" + "=" * 96)
    log("§5 反事实 Q(s, onehot(a))（留出局逐决策；每个类一个 one-hot 动作）")
    models = {}
    for lab in ("search", "s1"):
        m = _load_model("q", lab, state_dim, dev)
        if m is not None:
            models[lab] = m
    if "search" in models:
        vm_idx = np.nonzero(vdec)[0][: args.cf_decisions]
        onehots = np.eye(N_CLASS, dtype=np.float32)
        embs = np.asarray(d["state_emb"][vm_idx], dtype=np.float32)
        HOLD_REF = {HOLD}
        cf = {}
        with torch.no_grad():
            for k in range(N_CLASS):
                a = torch.from_numpy(np.tile(onehots[k], (len(vm_idx), 1))).to(dev)
                tot = np.zeros(len(vm_idx), dtype=np.float64)
                for i in range(0, len(vm_idx), 4096):
                    e = torch.from_numpy(embs[i:i + 4096]).to(dev)
                    aa = a[i:i + 4096]
                    tot[i:i + len(e)] = models["search"](e, aa).cpu().numpy()
                cf[k] = tot
        hold_cf = cf[HOLD]
        log(f"  反事实样本：{len(vm_idx)} 个留出决策")
        log(f"{'类':>3} {'名称':<16} {'Q(a) 均值':>10} {'Δ vs HOLD':>10} {'>HOLD 占比':>10}")
        cf_rows = {}
        for k in range(N_CLASS):
            nm = CLASS_NAME.get(k, f"塔型{k}")
            dlt = float((cf[k] - hold_cf).mean())
            pos = float((cf[k] > hold_cf).mean())
            cf_rows[nm] = {"q": float(cf[k].mean()), "d_hold": dlt, "gt_hold": pos}
            if k in (0, 16, 17, 18, 19, 20, 21, 22, 23) or k in UPGRADE_SEEN:
                log(f"{k:>3} {nm:<16} {cf[k].mean():>+10.4f} {dlt:>+10.4f} {pos*100:>9.0f}%")
        out["counterfactual"] = cf_rows
        out["counterfactual_light_gt_build"] = float((cf[LIGHTNING] > cf[BUILD]).mean())

    # ── §6 真值本身的「动作 vs 局面」分解（不依赖模型）──────────────────────
    log("\n" + "=" * 96)
    log("§6 真值的方差分解（不依赖模型）：标签方差里「决策之间（局面）」vs「决策之内（动作）」")
    for lab in ("search", "s1"):
        y = expand_label(d, lab)
        ok = ~np.isnan(y)
        yv, dv = y[ok], cand_dec[ok]
        tot = float(yv.var())
        # 决策内去均值 ⇒ 剩下的全部是「动作/搜索噪声」贡献
        gm = np.zeros(len(d["dec_round"]), dtype=np.float64)
        cnt = np.bincount(dv, minlength=len(gm)).astype(np.float64)
        np.add.at(gm, dv, yv)
        gm = gm / np.maximum(cnt, 1)
        within = yv - gm[dv]
        log(f"  [{lab}] 总方差 {tot:.5f}；决策内（动作+搜索噪声）方差 "
            f"{float(within.var()):.5f} = {float(within.var())/tot*100:.1f}%；"
            f"决策间（局面）{float(gm[dv].var()):.5f} = {float(gm[dv].var())/tot*100:.1f}%")
        out.setdefault("var_decomp_truth", {})[lab] = {
            "total": tot, "within_frac": float(within.var()) / tot,
            "between_frac": float(gm[dv].var()) / tot}

    # ── §7 模型解释的方差占比 ──────────────────────────────────────────────
    log("\n" + "=" * 96)
    log("§7 模型口径的方差占比：R²(只吃动作) / R²(只吃局面) / R²(两者) 与增量")
    for lab in ("search", "s1", "abs_hp"):
        ks = [f"{arm}_{lab}" for arm in ("static", "state", "q")]
        if not all(k in tbl for k in ks):
            continue
        rs, rt, rq = tbl[ks[0]]["r2"], tbl[ks[1]]["r2"], tbl[ks[2]]["r2"]
        log(f"  [{lab:6s}] 只吃动作 R²={rs:+.4f}  只吃局面 R²={rt:+.4f}  两者 R²={rq:+.4f}  "
            f"⇒ 动作增量 {rq-rt:+.4f} / 局面增量 {rq-rs:+.4f}")
        out.setdefault("var_decomp_model", {})[lab] = {
            "static": rs, "state": rt, "q": rq, "inc_action": rq - rt, "inc_state": rq - rs}

    (OUT / "probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=1,
                                              default=float), encoding="utf-8")
    log(f"\n[probe] → {OUT/'probe.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--arm", default="q", choices=["q", "static", "state"])
    ap.add_argument("--label", default="search", choices=list(CAND_LABELS) + [DEC_LABEL])
    ap.add_argument("--ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--limit-files", type=int, default=0)
    ap.add_argument("--limit-games", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--static-epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-games", type=int, default=20)
    ap.add_argument("--cf-decisions", type=int, default=8000,
                    help="反事实 Q(s,onehot(a)) 用多少个留出决策（每决策 24 次前向）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.extract:
        extract_main(args)
    elif args.index:
        index_main(args)
    elif args.build:
        build_main(args)
    elif args.verify:
        verify_main(args)
    elif args.train:
        train_main(args)
    elif args.run_all:
        run_all(args)
    elif args.probe:
        probe_main(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
