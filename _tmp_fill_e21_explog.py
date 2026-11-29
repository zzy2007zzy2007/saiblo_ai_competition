# -*- coding: utf-8 -*-
"""把 E21 的 result 填进 docs/experiment_log.md（锚点 = 那条 run 的 output 行 + `_待填_`）。"""
import io

p = "docs/experiment_log.md"
s = io.open(p, encoding="utf-8").read()
old = ("- **output**: `training_history/runs/20261125_224917_e21_both_long/output.log`\n"
       "- **result**: _待填_")
new = io.open("_tmp_e21_explog_block.md", encoding="utf-8").read().rstrip("\n")
if old not in s:
    raise SystemExit("anchor not found")
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("OK, lines =", s.count("\n") + 1)
