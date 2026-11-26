# -*- coding: utf-8 -*-
"""**E26b：部署侧 s1hp 平局键 `random` vs 默认 `x`**（2026-11-26）。

任务（`docs/deploy_tiebreak_random_20261126.md`）：
* 现役部署口径（M48 臂，`code/test_match/az_bridge_ai_ppo_e3.py`）里
  `AZAI_S1HP_TIEBREAK` 默认 `x` ⇒ top-8 位置菜单被挤在"最贴我方基地那一列"
  （采集侧实测 `dx=0` 占 43.9%，见 `docs/pos_tiebreak_random_20261126.md` §4.1）。
* 假设：部署侧也换成 `random`（同分随机）⇒ 搜索能看到更分散的落点 ⇒ 强度不变差/变好。
  **只改一个 env，不训练。**

两个子命令：

    python code/test_match/_e26b_deploy_tiebreak.py mirror     # ① 镜像 A/B（32 局 = 16 seed × 2 座位）
    python code/test_match/_e26b_deploy_tiebreak.py runnerup   # ② 若 ① 不弱，打亚军 16 局（同 M48 token）

## 为什么这样传 env

`ab_search_modes.py` 的接口是 `--flat-env / --mcts-env`（`K=V;K2=V2`），两侧都跑同一个
`az_bridge_ai.py` ⇒ **A/B 的差别只能是 env 字符串里的字符**。我们把 M48 的 env 逐字写成
`M48_ENV`，A 侧 = `M48_ENV` + `;AZAI_S1HP_TIEBREAK=random`，B 侧 = `M48_ENV` 原样。

## 用 AST 复核（防"抄错一个字符 ⇒ 结论作废"）

`M48_ENV` 必须与两个已提交的臂文件里的 `BASE` 字典**逐键逐值相同**：
* `az_bridge_ai_ppo_e3.py`（B 侧 / 现役 M48）          ⇒ 完全相等；
* `az_bridge_ai_m51_tierandom.py`（A 侧 / M48+random） ⇒ 只多 `AZAI_S1HP_TIEBREAK(_SEED)`
  与 `AZAI_EXPECT_MECH`（后者是**纯断言**开关，不给就不做断言，不影响决策）。
本脚本用 `ast.literal_eval` 读这两个文件的 `BASE`，逐条比对，不等就 **exit 2 拒绝起臂**。
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "code" / "test_match"))

ARM_B = REPO / "code/test_match/az_bridge_ai_ppo_e3.py"          # 现役 M48（平局键默认 x）
ARM_A = REPO / "code/test_match/az_bridge_ai_m51_tierandom.py"   # M48 + 平局键 random
RUNNERUP = (REPO / "其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/build"
            / "ai_cpp_lure_v4.exe")

# M48 现役配置（任务书逐字；与 az_bridge_ai_ppo_e3.BASE 逐键相同 —— 下面 verify_env() 复核）
M48_ENV: dict[str, str] = {
    "AZAI_CKPT": "checkpoints/posnet_A_k5_m32.pt",
    "AZAI_ITERS": "256", "AZAI_DEPTH": "4", "AZAI_SAMPLE_MULT": "15",
    "AZAI_MODE": "pos-only", "AZAI_POSPIN": "ppo", "AZAI_MC_EVERY": "1",
    "AZAI_MC_ROOTONLY": "1", "AZAI_MC_CELLS": "4", "AZAI_SKIP1": "1",
    "AZAI_TCLASS": "0.5", "AZAI_TPOS": "1.0", "AZAI_TEMP": "1e-6",
    "AZAI_POSPRIOR": "off", "AZAI_SEARCH": "flat", "AZAI_MC_HORIZON": "16",
    "AZAI_MC_SCORE": "net", "AZAI_MC_NET_SAMPLES": "4", "AZAI_FLAT_BATCH": "32",
    "AZAI_FLAT_HORIZON": "16", "AZAI_FLAT_SHARE_PREFIX": "1", "AZAI_K": "48",
    "AZAI_FLAT_ROLLOUTS": "64", "AZAI_FLAT_ROLLOUT_MODE": "random",
    "AZAI_FLAT_RANDOM_SIDE": "opponent", "AZAI_FLAT_PROB_MODE": "decay",
    "AZAI_FLAT_DECAY_C": "1.0", "AZAI_FLAT_DECAY_K": "3.0",
    "AZAI_FLAT_ROUNDS": "49152", "AZAI_FLAT_SEED": "53",
    "AZAI_POSPIN_PPO_CKPT": "training_history/ppo_v3_e3_long/iter0150.pt",
    "AZAI_POSPIN_PPO_TOPK": "1", "AZAI_POSPIN_PPO_KPOS": "8",
    "AZAI_POSPIN_PPO_BUILD_SCORE": "s1hp",
}
# A 侧唯一的行为差别（`AZAI_S1HP_TIEBREAK_SEED` 只是把"默认取 AZAI_FLAT_SEED=53"写成显式，
# 常量与 M51 臂一致；两臂都带 ⇒ 差异仍然只有 TIEBREAK 一个键）
TIEBREAK_SEED = "53"
A_EXTRA = {"AZAI_S1HP_TIEBREAK": "random", "AZAI_S1HP_TIEBREAK_SEED": TIEBREAK_SEED}
B_EXTRA: dict[str, str] = {"AZAI_S1HP_TIEBREAK_SEED": TIEBREAK_SEED}

MIRROR_DIR = "match_results/e26b_deploy_tiebreak_random"
MIRROR_SEEDS = list(range(7, 23))          # 16 seed × 2 座位 = 32 局
RUNNERUP_TAG = "E26B_TIEBREAK_VS_RUNNERUP"
RUNNERUP_TOKENS = ["7", "7r", "8", "8r", "9", "9r", "10", "10r",
                   "11", "11r", "12", "12r", "13", "13r", "14", "14r"]   # 与 M48 逐字相同


def env_string(d: dict[str, str]) -> str:
    return ";".join(f"{k}={v}" for k, v in d.items())


def arm_base(path: Path) -> dict[str, str]:
    """从臂文件里读 `BASE = {...}`（不执行该文件：导入它会改 os.environ 并加载 bridge）。

    值可以是字面量，也可以引用模块级常量（`az_bridge_ai_m51_tierandom.py` 的
    `"AZAI_POSPIN_PPO_CKPT": CKPT`）⇒ 先把本文件里的 `名字 = 字面量` 收成 ns，再解析。
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    ns: dict = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            try:
                ns[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:      # noqa: BLE001  非常量赋值（如 Path(...)）⇒ 忽略
                pass
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "BASE" for t in node.targets):
            if not isinstance(node.value, ast.Dict):
                raise SystemExit(f"!! {path.name} 的 BASE 不是字典字面量")
            out: dict[str, str] = {}
            for knode, vnode in zip(node.value.keys, node.value.values):
                key = ast.literal_eval(knode)
                try:
                    out[key] = ast.literal_eval(vnode)
                except Exception:  # noqa: BLE001  引用模块级常量
                    if isinstance(vnode, ast.Name) and vnode.id in ns:
                        out[key] = ns[vnode.id]
                    else:
                        raise
            return out
    raise SystemExit(f"!! {path.name} 里没找到 BASE = {{...}} 字面量")


def verify_env() -> None:
    """M48_ENV 必须与已提交的臂文件逐键相同；A/B 字符串只差一个键。

    `AZAI_EXPECT_MECH` **不参与比对**：它是**纯断言**开关（M33 护栏：声明"这个机制必须被读到"，
    没读到就在收尾 FATAL），不改变任何决策。A/B 两侧都不给 ⇒ 两侧对称；"random 真的被用到"
    由 stderr 的 `[s1hptie] ... s1hp_tie_random_taken=N` 行证明（与 M51 同一判据）。
    """
    b = arm_base(ARM_B)
    b_core = {k: v for k, v in b.items() if k != "AZAI_EXPECT_MECH"}
    if b_core != M48_ENV:
        only_b = {k: v for k, v in b_core.items() if M48_ENV.get(k) != v}
        only_m = {k: v for k, v in M48_ENV.items() if b_core.get(k) != v}
        raise SystemExit(f"!! M48_ENV 与 {ARM_B.name}.BASE 不一致\n"
                         f"   臂文件有而我们写错: {only_b}\n   我们有而臂文件没有/不同: {only_m}")
    a = arm_base(ARM_A)
    drop = {"AZAI_S1HP_TIEBREAK", "AZAI_S1HP_TIEBREAK_SEED", "AZAI_EXPECT_MECH"}
    a_core = {k: v for k, v in a.items() if k not in drop}
    if a_core != b_core:
        raise SystemExit(f"!! {ARM_A.name}.BASE 去掉平局键/EXPECT_MECH 后与 {ARM_B.name}.BASE 不一致")
    if a.get("AZAI_S1HP_TIEBREAK") != "random":
        raise SystemExit(f"!! {ARM_A.name} 的 AZAI_S1HP_TIEBREAK 不是 random")
    env_a, env_b = env_string({**M48_ENV, **A_EXTRA}), env_string({**M48_ENV, **B_EXTRA})
    ka = dict(p.split("=", 1) for p in env_a.split(";"))
    kb = dict(p.split("=", 1) for p in env_b.split(";"))
    diff = sorted(k for k in set(ka) | set(kb) if ka.get(k) != kb.get(k))
    if diff != ["AZAI_S1HP_TIEBREAK"]:
        raise SystemExit(f"!! A/B 的差别不止一个键: {diff}")
    print(f"[env] ✅ 复核通过：M48_ENV == {ARM_B.name}.BASE（{len(M48_ENV)} 个键）")
    print(f"[env] ✅ A = M48_ENV + AZAI_S1HP_TIEBREAK=random（{ARM_A.name} 口径，仅此一处不同）")
    print(f"[env] ✅ B = M48_ENV 原样（平局键 = 默认 x）")


def run(cmd: list[str], extra_env: dict[str, str] | None = None) -> int:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    if extra_env:
        env.update(extra_env)
    print("[run] " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(REPO), env=env)


def do_mirror(args: argparse.Namespace) -> int:
    verify_env()
    cmd = [sys.executable, "-u", "code/test_match/ab_search_modes.py",
           "--seeds", *[str(s) for s in MIRROR_SEEDS],
           "--jobs", str(args.jobs),
           "--paired-sides",
           "--out-dir", MIRROR_DIR,
           "--flat-env", env_string({**M48_ENV, **A_EXTRA}),
           "--mcts-env", env_string({**M48_ENV, **B_EXTRA}),
           "--retry-invalid", str(args.retry_invalid),
           "--game-timeout-s", str(args.game_timeout_s)]
    if not args.no_resume:
        cmd.append("--resume")
    # `MVS_DEC_LAT=1`：逐决策墙钟（3s/手 那条规则的实测读数），默认关、只加一行 `[lat]`。
    # `MVS_STDERR_SUFFIX=1`：配对模式下同一 seed 的两局**并发**，不加后缀会写同一个
    #   `ai0_az_bridge_ai_seed<N>.stderr.log` 互相覆盖（`docs/oracle_inject_design.md` §4.3）。
    return run(cmd, {"MVS_DEC_LAT": "1", "MVS_STDERR_SUFFIX": "1"})


def do_runnerup(args: argparse.Namespace) -> int:
    verify_env()
    if not RUNNERUP.is_file():
        raise SystemExit(f"!! 亚军 exe 不存在: {RUNNERUP}")
    if not (REPO / "code/test_match/az_bridge_ai_m51_tierandom.py").is_file():
        raise SystemExit("!! 缺 A 臂文件 az_bridge_ai_m51_tierandom.py")
    cmd = [sys.executable, "-u", "_tmp_ladder.py",
           f"--tag={RUNNERUP_TAG}", f"--jobs={args.jobs}",
           "--retry-invalid", str(args.retry_invalid), "--final-sweep",
           "--ai0=code/test_match/az_bridge_ai_m51_tierandom.py",
           f"--ai1={RUNNERUP.as_posix()}",
           *RUNNERUP_TOKENS]
    return run(cmd, {"MVS_DEC_LAT": "1"})


def do_smoke(args: argparse.Namespace) -> int:
    """冒烟（不是数据）：1 seed × 2 座位 × 截断回合，只验证"env 能生效 + 日志/[lat]/落点能解析"。"""
    verify_env()
    out = "match_results/_e26b_smoke"
    cmd = [sys.executable, "-u", "code/test_match/ab_search_modes.py",
           "--seeds", "7", "--jobs", "1", "--paired-sides",
           "--out-dir", out,
           "--flat-env", env_string({**M48_ENV, **A_EXTRA}),
           "--mcts-env", env_string({**M48_ENV, **B_EXTRA}),
           "--rounds", str(args.rounds), "--retry-invalid", "0"]
    return run(cmd, {"MVS_DEC_LAT": "1"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["mirror", "runnerup", "verify", "smoke"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--retry-invalid", type=int, default=2)
    ap.add_argument("--game-timeout-s", type=float, default=5400.0)
    ap.add_argument("--rounds", type=int, default=25, help="冒烟用的回合上限")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    if args.task == "verify":
        verify_env()
        print("[env] A: " + env_string({**M48_ENV, **A_EXTRA}))
        print("[env] B: " + env_string({**M48_ENV, **B_EXTRA}))
        return 0
    if args.task == "smoke":
        return do_smoke(args)
    return do_mirror(args) if args.task == "mirror" else do_runnerup(args)


if __name__ == "__main__":
    raise SystemExit(main())
