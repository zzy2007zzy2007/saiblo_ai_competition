"""单测 `append_goal_bias_games_csv` 的字段对齐（无偏行 / 被偏置行都必须 20 列、值落在对的列）。"""
import csv
import sys
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_train import (                              # noqa: E402
    GoalBiasController, append_goal_bias_games_csv, load_goal_bias_table)

macro = list(range(24))
tab = load_goal_bias_table("code/test_match/goal_bias_table_a1.json")
ctrl = GoalBiasController(24, 0.5, [5, 9], tab, macro, 0, seat=0)     # 只给 5/9，保证有偏置局
pick = {0: 5, 1: None, 2: None}                                       # 1 局偏置、2 局无偏
stats = [
    {"game_id": 0, "hp_final": [3, 7], "winner": 1, "rounds": 200, "decisions": 400},
    {"game_id": 1, "hp_final": [9, 0], "winner": 0, "rounds": 210, "decisions": 420},
    {"game_id": 2, "hp_final": [1, 2], "winner": -1, "rounds": 512, "decisions": 900},
]
d = Path(tempfile.mkdtemp())
append_goal_bias_games_csv(d, it=7, ctrl=ctrl, pick=pick, stats=stats, p_eff=0.5)
rows = list(csv.reader(open(d / "goal_bias_games.csv", encoding="utf-8")))
cols = rows[0]
print("表头列数", len(cols))
print("数据列数", [len(r) for r in rows[1:]])
ok = all(len(r) == len(cols) for r in rows[1:])
rec = {k: v for k, v in zip(cols, rows[1])}      # 第一行 = 被偏置局
rec1 = {k: v for k, v in zip(cols, rows[2])}     # 第二行 = 无偏局
print("偏置行", rec)
print("无偏行", rec1)
checks = {
    "全部 20 列": ok and len(cols) == 20,
    "偏置行 goal_cls=5": rec["goal_cls"] == "5",
    "偏置行 hp0/hp1/hp_diff = 3/7/-4": (rec["hp0"], rec["hp1"], rec["hp_diff"]) == ("3", "7", "-4"),
    "偏置行 winner/rounds/decisions = 1/200/400":
        (rec["winner"], rec["rounds"], rec["decisions"]) == ("1", "200", "400"),
    "偏置行 seat_mode=0": rec["seat_mode"] == "0",
    "无偏行 seat_mode=0 且 goal_cls 空": rec1["seat_mode"] == "0" and rec1["goal_cls"] == "",
    "无偏行 hp0/hp1/hp_diff = 9/0/9": (rec1["hp0"], rec1["hp1"], rec1["hp_diff"]) == ("9", "0", "9"),
    "无偏行 winner/rounds/decisions = 0/210/420":
        (rec1["winner"], rec1["rounds"], rec1["decisions"]) == ("0", "210", "420"),
    "无偏行 lg_* 全空": all(rec1[k] == "" for k in
                            ("lg_target", "lg_parent", "lg_hold", "lg_down", "lg_light")),
    "第三行 winner=-1 保留": {k: v for k, v in zip(cols, rows[3])}["winner"] == "-1",
    "iter 列 = 7": rec["iter"] == "7" and rec1["iter"] == "7",
}
bad = [k for k, v in checks.items() if not v]
print({k: v for k, v in checks.items()})
print("结论：", "✅ 字段对齐全部正确" if not bad else f"❌ {bad}")
raise SystemExit(0 if not bad else 1)
