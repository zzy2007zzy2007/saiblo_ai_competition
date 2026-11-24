"""修 `goal_bias_games.csv` 的**无偏局行右移 1 列**（`append_goal_bias_games_csv` 第一版多写了一个逗号）。

受影响的行：`biased == "0"`（无偏局），字段数 **21**（正常 20）：
```
原（错）： iter,game_id,0,'','','',seat,p_eff,'','','','','','','', hp0, hp1, hp_diff, winner, rounds, decisions
                                 ↑ seat 落进 p_eff 列                       ↑ hp0 落进 hp_diff 列
```
修复：`[0,1,2] + ['','',seat,p_eff] + ['']*7 + [hp0,hp1,hp_diff,winner,rounds,decisions]`（共 20 列）。
**只重排字段，不改任何数值**；原文件先备份成 `<name>.broken_cols`。

用法： python code/_tmp_fix_goal_csv.py <out-dir> [...]
"""
import shutil
import sys
from pathlib import Path

COLS = ("iter,game_id,biased,goal_cls,goal_name,seat_mode,p_eff,eta,norm,"
        "lg_target,lg_parent,lg_hold,lg_down,lg_light,"
        "hp0,hp1,hp_diff,winner,rounds,decisions").split(",")

for d in sys.argv[1:]:
    p = Path(d) / "goal_bias_games.csv"
    if not p.exists():
        print(f"{p} 不存在")
        continue
    lines = p.read_text(encoding="utf-8").splitlines()
    head, body = lines[0].split(","), lines[1:]
    assert head == COLS, f"表头不是预期的 20 列：{head}"
    out, n_fix, n_keep, n_bad = [",".join(COLS)], 0, 0, 0
    for ln in body:
        r = ln.split(",")
        if len(r) == 20:
            out.append(ln)                                      # 已正确（被偏置局）
            n_keep += 1
            continue
        if len(r) == 21 and r[2] == "0":
            seat, p_eff = r[6], r[7]
            hp0, hp1, hpd, win, rnd, dec = r[15], r[16], r[17], r[18], r[19], r[20]
            row = [r[0], r[1], r[2], "", "", seat, p_eff] + [""] * 7 \
                + [hp0, hp1, hpd, win, rnd, dec]
            assert len(row) == 20
            out.append(",".join(row))
            n_fix += 1
            continue
        n_bad += 1
        out.append(ln)
    bak = p.with_suffix(".csv.broken_cols")
    if n_fix and not bak.exists():
        shutil.copy2(p, bak)
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{p}: 共 {len(body)} 行 ⇒ 修复 {n_fix} / 保留 {n_keep} / 异常 {n_bad}"
          f"（备份 {bak.name if bak.exists() else '无'}）")
