"""测试进度输出（2026-10-23，用户要求：像 `az_progress_seed*.txt` 那样**逐回合实时**可看）。

输出到 `training_history/progress/`：

1. **逐局逐回合 trace**：`progress/<tag>_seed<seed>.txt`
   格式**完全照抄**用户给的参考文件（`az_bn_kgeo/.../az_progress_seed820000000.txt`）：
   ```
   round=0 HP0=50 HP1=50 G0=50 G1=50 P0=[]                               P1=[]
   round=2 HP0=50 HP1=50 G0=38 G1=53 P0=[BUILD(4,16)]                    P1=[]
   round=3 HP0=50 HP1=50 G0=54 G1=56 P0=[DOWNGRADE(id=0)]                P1=[]
   terminal winner=1 hp=[0, 2] rounds=441
   ```
   · `HP0/HP1` = 双方基地血量，`G0/G1` = 双方金币，取**本回合操作执行前**（= 决策时刻）的值；
   · `P0` 段补空格到 36 列再写 `P1`，与原文件对齐一致。

2. **整批进度**：`progress/<tag>_status.txt`（每完成一局覆盖重写）
   ```
   tag=VS_RU_newcfg  total=16  done=9  W=1 L=8  无效=0
   now=10:12:33  elapsed=36.0m  eta=28.0m
   inflight: 7 局（回合 210, 388, 120）
   最近完成: 9r 胜 9:5 (512 回合)
   ```

设计原则：**永不抛异常**（进度输出绝不能影响对局）；status 用 `.tmp` + `os.replace` 原子重写。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROGRESS_DIR = REPO / "training_history/progress"
P0_WIDTH = 36

# 操作类型 → 参考文件里的可读名字
_OP_NAME = {
    11: "BUILD", 12: "UPGRADE", 13: "DOWNGRADE",
    21: "LIGHTNING", 22: "EMP", 23: "DEFLECTOR", 24: "EVASION",
    31: "UP_SPEED", 32: "UP_ANT",
}


# 目录名时间戳：**进程内只算一次**（2026-10-31 修复 Bug ①）。
#   外层 `code/run_logged.sh`/`run_logged.ps1` 或批次驱动入口会
#   `os.environ.setdefault("DSH_PROGRESS_DIR_STAMP", ...)`；没设时在这里**懒算一次**兜底。
#   懒算（而非 import 时算）是为了兼容"先 import progress、后 setdefault"的调用顺序
#   （例如 `_tmp_ladder.py` 顶层 import 后再在 main() 里 setdefault）。
#   ⚠️ 绝不能每次调用 `_ensure_dir` 都 `time.strftime` 重算 —— 那样同一 tag 的每局会各进一个目录。
_dir_stamp_cache: str | None = None


def _dir_stamp() -> str:
    global _dir_stamp_cache
    if _dir_stamp_cache is None:
        _dir_stamp_cache = os.environ.get("DSH_PROGRESS_DIR_STAMP", "").strip() \
            or time.strftime("%Y%m%d_%H%M%S")
    return _dir_stamp_cache


def _ensure_dir(tag: str | None = None) -> Path:
    """**每条实验一个子目录**（2026-10-23 用户要求）：
    `training_history/progress/<tag>_<stamp>/`，避免所有实验的进度文件混在一个目录里。

    2026-10-31（修复 Bug ①）：目录名**必带时间戳后缀**（`<tag>_<stamp>`）。stamp 由
    `DSH_PROGRESS_DIR_STAMP` 提供（外层 run_logged / 驱动入口 setdefault），否则 `_dir_stamp()`
    兜底懒算一次；整批共享同一个值 ⇒ 同一 tag 反复续跑各落各的目录，不再堆一起。
    """
    if tag:
        name = f"{tag}_{_dir_stamp()}"
        d = PROGRESS_DIR / name
        d.mkdir(parents=True, exist_ok=True)
        return d
    PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    return PROGRESS_DIR


def progress_dir(tag: str | None = None) -> Path:
    """当前批次该 tag 的进度目录（= `_ensure_dir` 的返回）。消费者统一调这个，别各自手拼路径。"""
    return _ensure_dir(tag)


def progress_scan_dirs(tag: str | None = None) -> list[Path]:
    """该 tag **可能存在的所有**进度目录，**新目录在前**（向后兼容旧无后缀目录）：

    1. `<tag>_<stamp>`（新规则，本进程/本批共享的 stamp）
    2. `<tag>`（旧批次的无后缀目录，若存在）

    消费者扫进度文件时按此顺序取并集：新批次自然进新目录，旧目录仍能被 glob 到。
    """
    if not tag:
        return [PROGRESS_DIR]
    out: list[Path] = []
    new = _ensure_dir(tag)
    if new not in out:
        out.append(new)
    old = PROGRESS_DIR / str(tag)
    if old != new and old.is_dir() and old not in out:
        out.append(old)
    return out


def fmt_op(t: int, a0: int, a1: int) -> str:
    """单个操作 → `BUILD(4,16)` / `UPGRADE(id=3,tgt=2)` / `DOWNGRADE(id=0)` …"""
    t, a0, a1 = int(t), int(a0), int(a1)
    if t == 11:                      # BUILD_TOWER(x, y)
        return f"BUILD({a0},{a1})"
    if t == 12:                      # UPGRADE_TOWER(tower_id, target_type)
        return f"UPGRADE(id={a0},tgt={a1})"
    if t == 13:                      # DOWNGRADE_TOWER(tower_id)
        return f"DOWNGRADE(id={a0})"
    if t in (21, 22, 23, 24):        # 超级武器(x, y)
        return f"{_OP_NAME[t]}({a0},{a1})"
    if t in (31, 32):                # 基地升级，无位置
        return _OP_NAME[t]
    return f"OP{t}({a0},{a1})"


def fmt_ops(ops) -> str:
    if not ops:
        return "[]"
    try:
        return "[" + ", ".join(fmt_op(*o) for o in ops) + "]"
    except Exception:
        return "[]"


def _fmt_pair(v) -> str:
    if v is None:
        return "None"
    try:
        return f"[{int(v[0])}, {int(v[1])}]"
    except Exception:
        return "None"


class GameTrace:
    """逐回合 trace 写入器（追加 + 每行 flush，便于 `Get-Content -Tail` / `tail -f`）。"""

    def __init__(self, tag: str, seed, suffix: str = ""):
        # suffix：配对模式下同一 seed 有两局（A 坐 P0 / P1），必须区分，否则互相覆盖
        # 目录：每条实验一个子目录 training_history/progress/<tag>/
        self.path = _ensure_dir(tag) / f"az_progress_seed{seed}{suffix}.txt"
        try:
            self._fh = self.path.open("w", encoding="utf-8")
        except Exception:
            self._fh = None

    def round(self, rnd: int, p0_ops, p1_ops, hp=None, coins=None) -> None:
        """写一回合。`hp`/`coins` = 本回合操作执行前（决策时刻）的双方值。"""
        if self._fh is None:
            return
        try:
            hp0 = int(hp[0]) if hp else -1
            hp1 = int(hp[1]) if hp else -1
            g0 = int(coins[0]) if coins else -1
            g1 = int(coins[1]) if coins else -1
            p0s = "P0=" + fmt_ops(p0_ops)
            p1s = "P1=" + fmt_ops(p1_ops)
            _head = f"round={rnd} HP0={hp0} HP1={hp1} G0={g0} G1={g1} "
            _pad = f"{p0s:<{P0_WIDTH}}" if len(p0s) < P0_WIDTH else p0s + " "
            self._fh.write(_head + _pad + p1s + "\n")
            self._fh.flush()
        except Exception:
            pass

    def terminal(self, winner, hp, rounds, coins=None) -> None:
        """收尾行（格式与参考文件一致：`terminal winner=1 hp=[0, 2] rounds=441`）。

        `coins` 只为兼容调用方保留，不写进这一行（参考格式没有它）。**幂等**：第二次调用直接返回。
        """
        if self._fh is None:
            return
        try:
            w = "None" if winner is None else int(winner)
            self._fh.write(f"terminal winner={w} hp={_fmt_pair(hp)} rounds={int(rounds)}\n")
            self._fh.flush()
        except Exception:
            pass
        self.close()

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None


def write_status(tag: str, *, total: int, done: int, wins: int, losses: int, invalid: int = 0,
                 started: float | None = None, inflight_rounds: list[int] | None = None,
                 recent: list[str] | None = None, running: int = 0, pending: int = 0) -> None:
    """原子重写整批进度文件。任何异常都吞掉。

    2026-11-20（审计 `docs/progress_stats_audit_20261120.md` §1）：
    * `done` = **已结束**局数 = `W + L + 无效`（原来是 `W + L`，把无效局排除在进度之外）；
    * `无效` = **已结束但判词不可用**的局数 —— **不含在跑的局**（旧实现把在跑的算成"无效"）；
    * `running` / `pending` 非 0 时才追加 `在跑=N 未开始=M`（`done + 在跑 + 未开始 = total`）
      ⇒ 全跑完的老批次 status.txt 与改动前**逐字相同**。
    * `W` / `L` 是 **AI0 视角**（AI0 座位由 token 的 `r` 后缀定，胜负由 `winner_side` 定），
      `hp` 是 `(P0 血, P1 血)`。
    """
    try:
        d = _ensure_dir(tag)
        now = time.time()
        head = f"tag={tag}  total={total}  done={done}  W={wins} L={losses}  无效={invalid}"
        if running or pending:
            head += f"  在跑={running} 未开始={pending}"
        stamp = f"now={time.strftime('%H:%M:%S', time.localtime(now))}"
        if started:
            elapsed = (now - started) / 60.0
            stamp += f"  elapsed={elapsed:.1f}m"
            if done > 0:
                stamp += f"  eta={elapsed / done * (total - done):.1f}m"
        lines = [head, stamp]
        if inflight_rounds:
            rs = sorted(inflight_rounds, reverse=True)
            lines.append(f"inflight: {len(rs)} 局（回合 " + ", ".join(str(r) for r in rs[:10]) + "）")
        for r in (recent or [])[:6]:
            lines.append(f"最近完成: {r}")
        tmp = d / "status.txt.tmp"
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, d / "status.txt")
    except Exception:
        pass
