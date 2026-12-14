#!/usr/bin/env python3
"""`replay_min_probe.py` —— 批量跑真对局并落盘"回放语料"（dump + 逐回合状态指纹）。

用法（例）：
```
python code/test_match/replay_min_probe.py --seeds 1-24 --out-dir match_results/replay_min_probe_20261130/scripted
python code/test_match/replay_min_probe.py --seeds 7,11 --ai0=code/test_match/rv4_pkg/main.py \
       --ai1=code/test_match/rv4_pkg/main.py --out-dir .../real_ai
```

## 它怎么拿到 `ops_history`（`match_via_sdk.py` 里那个 DUMP_ROUND 为什么不用）
`match_via_sdk.py` 的 `--dump-round=0` 会 `copy.deepcopy(state)`，而本仓的裁判状态是
`GameStateFacade` ⇒ 内部 `native_game.NativeGame` **不可 pickle**，实测直接
`TypeError: cannot pickle 'native_game.NativeGame' object`（2026-11-30）。
⇒ 这里改为**在驱动进程内挂两个钩子**（不改 `match_via_sdk.py` 一行）：
  · `parse_ops_text`：每回合被调用两次（p0、p1），把 `Operation.to_protocol_tokens()` 记下来
    ⇒ 拼成与官方 dump **逐条相同**的 `ops_history` 结构 `[op0..., None, op1...]`；
  · `state_to_text`：每回合推进后调用一次，正好是"本回合结算完"的那一拍
    ⇒ 记 `replay_state_fp.state_record()`（hp/coins/塔数/蚁数/全状态 sha1）。
产出的 dump 与官方 `state_dump.json` **同 schema**（seed/snapshot_round/state/ops_history），
所以 `state_dump_to_replay.py` 等既有工具可以直接吃。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import match_via_sdk as M  # noqa: E402
import cpp_probe_match as CPM  # noqa: E402
from replay_state_fp import state_record  # noqa: E402

CAP: dict = {"ops": [], "trace": []}
_ORIG_PARSE = M.parse_ops_text
_ORIG_STATE = M.state_to_text
_OP_NAMES = {11: "BUILD", 12: "UPGRADE", 13: "DOWNGRADE", 21: "LIGHTNING", 22: "EMP",
             23: "DEFLECTOR", 24: "EVASION", 31: "BASE_GEN", 32: "BASE_ANT"}


def _hooked_parse(text: str):
    ops = _ORIG_PARSE(text)
    CAP["ops"].append([op.to_protocol_tokens() for op in ops])
    return ops


def _hooked_state(state):
    rec, sha = state_record(state)
    rec["sha1"] = sha
    CAP["trace"].append(rec)
    return _ORIG_STATE(state)


def parse_seeds(spec: str) -> list[tuple[int, bool]]:
    """`1-24` / `7,11` / 混写；后缀 `r` = 第二个 AI 执先手（与 match_via_sdk 一致）。"""
    out: list[tuple[int, bool]] = []
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part and not part.endswith("r"):
            a, b = part.split("-", 1)
            out.extend((s, False) for s in range(int(a), int(b) + 1))
            continue
        if part.endswith("r"):
            out.append((int(part[:-1]), True))
        else:
            out.append((int(part), False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True, help="如 1-24 / 7,11 / 3r")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ai0", default="", help="默认 code/test_match/replay_min_ai.py")
    ap.add_argument("--ai1", default="")
    ap.add_argument("--max-rounds", type=int, default=0, help="0 = MAX_ROUND")
    ap.add_argument("--tag", default="replay_min")
    a = ap.parse_args()

    out = Path(a.out_dir)
    if not out.is_absolute():
        out = REPO / out
    (out / "dumps").mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)

    ai0 = Path(a.ai0).resolve() if a.ai0 else (HERE / "replay_min_ai.py")
    ai1 = Path(a.ai1).resolve() if a.ai1 else ai0
    M.AI0_EXE, M.AI1_EXE = ai0, ai1
    max_rounds = a.max_rounds or M.MAX_ROUND
    os.environ.setdefault("DSH_PROGRESS_TAG", a.tag)
    M.parse_ops_text = _hooked_parse
    M.state_to_text = _hooked_state

    print(f"[probe] ai0={ai0}\n[probe] ai1={ai1}\n[probe] out={out}", flush=True)
    rows = []
    for seed, first in parse_seeds(a.seeds):
        CAP["ops"].clear()
        CAP["trace"].clear()
        t0 = time.time()
        r = M.run_match(seed, out / "logs", max_rounds, runnerup_first=first)
        secs = time.time() - t0
        ncall = len(CAP["ops"])
        rounds = ncall // 2
        hist = [CAP["ops"][2 * i] + [None] + CAP["ops"][2 * i + 1] for i in range(rounds)]
        trace = CAP["trace"]
        n_ops = sum(len(h) - 1 for h in hist)     # None 不是 op
        valid = (not r.get("exception") and r.get("strict_illegal_side") is None
                 and int(r.get("illegal_total") or 0) == 0
                 and len(trace) == rounds and rounds > 0 and ncall == 2 * rounds)
        kinds: dict[str, int] = {}
        for h in hist:
            for tok in h:
                if tok is None:
                    continue
                kinds[_OP_NAMES.get(tok[0], str(tok[0]))] = kinds.get(_OP_NAMES.get(tok[0], str(tok[0])), 0) + 1
        name = f"seed{seed}{'r' if first else ''}"
        if valid:
            init = M.GameState.initial(seed=seed, cold_handle_rule_illegal=M.COLD_ILLEGAL)
            dump = {
                "seed": seed,
                "snapshot_round": 0,
                "state": CPM.dump_state(init),
                "ops_history": hist,
                "meta": {"p0_label": r.get("p0_label"), "p1_label": r.get("p1_label"),
                         "source": "replay_min_probe", "ai0": str(ai0), "ai1": str(ai1),
                         "rounds": rounds, "terminal": bool(r.get("terminal")),
                         "winner": r.get("winner"), "seconds": round(secs, 3)},
            }
            (out / "dumps" / f"dump_{name}.json").write_text(json.dumps(dump), encoding="utf-8")
            (out / "traces" / f"trace_{name}.json").write_text(json.dumps({
                "seed": seed, "first": first, "rounds": rounds,
                "terminal": bool(r.get("terminal")), "winner": r.get("winner"),
                "base_hp": r.get("base_hp"), "coins": r.get("coins"),
                "records": trace,
            }), encoding="utf-8")
        print(f"[probe] GAME seed={seed}{'r' if first else ''} rounds={rounds} ops={n_ops} "
              f"valid={int(valid)} illegal={int(r.get('illegal_total') or 0)} "
              f"exc={r.get('exception_type', '')} secs={secs:.1f} kinds={kinds}", flush=True)
        rows.append({"seed": seed, "first": first, "rounds": rounds, "ops": n_ops,
                     "valid": valid, "seconds": secs, "illegal": int(r.get("illegal_total") or 0),
                     "exception": r.get("exception_type", ""), "kinds": kinds})
    (out / "probe_summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    ok = sum(1 for x in rows if x["valid"])
    print(f"[probe] DONE games={len(rows)} valid={ok} "
          f"mean_rounds={sum(x['rounds'] for x in rows) / max(1, len(rows)):.1f} "
          f"mean_ops={sum(x['ops'] for x in rows) / max(1, len(rows)):.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
