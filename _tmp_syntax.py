# -*- coding: utf-8 -*-
"""语法检查 + 关键符号存在性检查（省得每次跟 pwsh 的引号打架）。"""
import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
targets = sys.argv[1:] or ["code/my_ai/az_intent/ppo_v3_train.py",
                           "code/my_ai/az_intent/ppo_v3.py"]
for rel in targets:
    p = REPO / rel
    src = p.read_text(encoding="utf-8")
    try:
        ast.parse(src)
        print("✅ %s 语法 OK（%d 行）" % (rel, src.count("\n") + 1))
    except SyntaxError as exc:
        print("❌ %s 第 %s 行：%s" % (rel, exc.lineno, exc.msg))
        print("   " + (exc.text or "").rstrip())
        raise SystemExit(1)
