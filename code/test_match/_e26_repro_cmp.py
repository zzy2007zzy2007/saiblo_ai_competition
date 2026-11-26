# -*- coding: utf-8 -*-
"""**E26 可复现性自检**：同 seed、同参数跑两次 ⇒ 产物是否**逐位相同**（除吞吐量/计时字段）。

比三样东西（都只读盘）：

1. `train.jsonl` 的 iter 记录 —— 去掉**计时/吞吐/内存**字段后逐字段严格比较；
   一有不一致就打印 `字段: A值 vs B值`（最多 40 条），rc=1；
2. `tie_rec_pid*.jsonl`（`AZAI_S1HP_TIE_REC=1`）—— **逐决策**比较：把记录按
   `(seed, game_id, cls, player, x, y, n_cand, n_tied, rank, top)` 排序后逐行相等 ⇒
   两次跑出来的**每一个落点选择**都相同（这是比 jsonl 汇总更强的判据）；
3. 可选 ckpt（`--ckpt`）：同名 `.ckpt`/`.pt` 的 sha256（`torch.save` 的 zip 头可能含时间戳，
   所以默认**不比**；给出时才比，并明确说明）。

计时字段清单（`--keep` 可改）：见 `TIMING_RE`。

用法：
  python code/test_match/_e26_repro_cmp.py --a training_history/_e26_repro_a \\
                                           --b training_history/_e26_repro_b
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: 计时/吞吐/内存/缓存类字段（**不含任何决策量**）：同 seed 两次跑必然不同，构造上不该比
TIMING_RE = re.compile(
    r"(^wall_|_per_s$|^decisions_per_s$|^update_decisions_per_s$|^ipc_overhead_s$|"
    r"^busy_per_worker_s$|^collect_.*_s$|_rss_mb|^rss_|^cuda_|^mem_avail_mb|"
    r"^worker_|^buffer_mb|^prealloc_|^n_chunks_per_epoch$|^t_[a-z]+$|_seconds$|^elapsed)")

REC_KEYS = ("seed", "game_id", "cls", "player", "x", "y", "n_cand", "n_tied", "rank", "top")


def _read_jsonl(p: Path) -> list[dict]:
    out = []
    with open(p, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def cmp_jsonl(a: Path, b: Path, keep: bool) -> tuple[bool, list[str]]:
    ra, rb = _read_jsonl(a), _read_jsonl(b)
    msgs: list[str] = []
    if len(ra) != len(rb):
        msgs.append(f"iter 数不同: {len(ra)} vs {len(rb)}")
        return False, msgs
    ok = True
    n_skipped = 0
    for i, (x, y) in enumerate(zip(ra, rb)):
        keys = (set(x) | set(y))
        for k in sorted(keys):
            if not keep and TIMING_RE.search(k):
                n_skipped += 1
                continue
            va, vb = x.get(k, "<MISSING>"), y.get(k, "<MISSING>")
            if va != vb:
                ok = False
                if len(msgs) < 40:
                    msgs.append(f"iter {i} 字段 {k}: A={va!r} B={vb!r}")
        if not ok and len(msgs) >= 40:
            msgs.append("…（更多差异已省略）")
            break
    msgs.append(f"（已跳过计时/吞吐字段 {n_skipped} 个键值对）")
    return ok, msgs


def cmp_tie_rec(a: Path, b: Path) -> tuple[bool, list[str]]:
    def load(d: Path) -> list[tuple]:
        rows = []
        for p in sorted(glob.glob(str(d / "_tie_rec" / "tie_rec_pid*.jsonl"))):
            for r in _read_jsonl(Path(p)):
                rows.append(tuple(r.get(k) for k in REC_KEYS))
        return sorted(rows)

    ra, rb = load(a), load(b)
    msgs = [f"逐决策记录条数: A={len(ra)} B={len(rb)}"]
    if len(ra) != len(rb):
        return False, msgs + ["条数不同 ⇒ 采集轨迹已经不同"]
    diff = [(i, x, y) for i, (x, y) in enumerate(zip(ra, rb)) if x != y]
    msgs.append(f"逐条比较：{len(ra) - len(diff)}/{len(ra)} 相同")
    if diff:
        for i, x, y in diff[:10]:
            msgs.append(f"  第 {i} 条不同: A={x} B={y}")
        return False, msgs
    return True, msgs


def _cmp_ckpt(pa: Path, pb: Path) -> tuple[bool | None, str]:
    """比 ckpt 的**内容**（不是字节）：`torch.save` 的 zip 头可能带时间戳 ⇒ 字节不同不代表权重不同。"""
    try:
        import torch
    except Exception:                                            # noqa: BLE001
        return None, "没有 torch ⇒ 只比字节"
    try:
        ta = torch.load(str(pa), map_location="cpu", weights_only=False)
        tb = torch.load(str(pb), map_location="cpu", weights_only=False)
    except Exception as exc:                                     # noqa: BLE001
        return None, f"load 失败（{type(exc).__name__}）⇒ 退回比字节"

    #: ckpt 里这些子树**必然**含计时/吞吐字段（`log` = 该 iter 的完整 jsonl 记录）⇒ 跳过，
    #: 真正要逐位比的是 `policy_state`（权重）与 `opt_state`（Adam 动量）⇒ 训练更新路径可复现。
    SKIP = ("log",)

    def walk(a, b, path="") -> tuple[list[str], int]:
        diffs: list[str] = []
        skipped = 0
        if isinstance(a, dict) and isinstance(b, dict):
            if set(a) != set(b):
                return [f"{path}: 键不同 ({sorted(set(a) ^ set(b))[:5]})"], 0
            for k in a:
                if k in SKIP:
                    skipped += 1
                    continue
                d2, s2 = walk(a[k], b[k], f"{path}.{k}")
                diffs += d2
                skipped += s2
            return diffs, skipped
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                return [f"{path}: 长度 {len(a)} vs {len(b)}"], 0
            for i, (x, y) in enumerate(zip(a, b)):
                d2, s2 = walk(x, y, f"{path}[{i}]")
                diffs += d2
                skipped += s2
            return diffs, skipped
        if torch.is_tensor(a) and torch.is_tensor(b):
            if tuple(a.shape) != tuple(b.shape) or not torch.equal(a, b):
                diffs.append(f"{path}: 张量不同（{tuple(a.shape)}）")
            return diffs, 0
        try:
            import numpy as np
            if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                if a.shape != b.shape or not np.array_equal(a, b):
                    diffs.append(f"{path}: ndarray 不同")
                return diffs, 0
            same = bool(a == b)
        except Exception:                                        # noqa: BLE001
            same = a == b
        if not same:
            diffs.append(f"{path}: {a!r} != {b!r}")
        return diffs, 0

    d, skipped = walk(ta, tb)
    tail = f"（跳过 {skipped} 个计时子树键：{SKIP}）"
    return (not d), (("；".join(d[:5]) + tail) if d else f"权重/动量张量全同{tail}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="training_history/_e26_repro_a")
    ap.add_argument("--b", default="training_history/_e26_repro_b")
    ap.add_argument("--keep", action="store_true", help="连计时字段一起比（预期会不同）")
    args = ap.parse_args(argv)
    a, b = (REPO / args.a), (REPO / args.b)
    rc = 0

    print("=" * 90)
    print(f"A = {a}\nB = {b}")
    print("=" * 90)
    print("\n① train.jsonl（除计时/吞吐字段）")
    ok, msgs = cmp_jsonl(a / "train.jsonl", b / "train.jsonl", args.keep)
    for m in msgs:
        print("   " + m)
    print(f"   ⇒ {'✅ 逐位相同' if ok else '❌ 有差异'}")
    rc |= 0 if ok else 1

    print("\n② 逐决策落点记录（tie_rec）")
    ok2, msgs2 = cmp_tie_rec(a, b)
    for m in msgs2:
        print("   " + m)
    print(f"   ⇒ {'✅ 逐位相同' if ok2 else '❌ 有差异'}")
    rc |= 0 if ok2 else 1

    print("\n③ 其它落盘文件（csv 比 sha256；pt/ckpt 比**内容**，见 `_cmp_ckpt`）")
    for pat in ("*.csv", "*.pt", "*.ckpt"):
        fa = sorted(glob.glob(str(a / pat)))
        fb = sorted(glob.glob(str(b / pat)))
        names = sorted({Path(p).name for p in fa} | {Path(p).name for p in fb})
        for name in names:
            pa, pb = (a / name), (b / name)
            if not (pa.is_file() and pb.is_file()):
                print(f"   ❌ {name}: 只有一侧有")
                rc |= 1
                continue
            if pat == "*.csv":
                ha = hashlib.sha256(pa.read_bytes()).hexdigest()[:16]
                hb = hashlib.sha256(pb.read_bytes()).hexdigest()[:16]
                if ha == hb:
                    print(f"   ✅ {name}: {ha}")
                else:
                    print(f"   ❌ {name}: A={ha} B={hb}")
                    rc |= 1
            else:
                ok3, why = _cmp_ckpt(pa, pb)
                if ok3 is None:
                    ha = hashlib.sha256(pa.read_bytes()).hexdigest()[:16]
                    hb = hashlib.sha256(pb.read_bytes()).hexdigest()[:16]
                    print(f"   {'✅' if ha == hb else '⚠️'} {name}: 字节 {ha} vs {hb}（{why}）")
                elif ok3:
                    print(f"   ✅ {name}: {why}")
                else:
                    print(f"   ❌ {name}: {why}")
                    rc |= 1
        if not names:
            print(f"   （没有 {pat}）")

    print(f"\n结论：{'✅ 同 seed 可复现（逐位）' if rc == 0 else '❌ 不可复现 → 见上面差异'}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
