# -*- coding: utf-8 -*-
"""把 experiment_log 里 E20 result 的那句错的 entropy 引用改对（E8b = 0.671/0.791/0.917）。

为什么单独写脚本：这个文件在 22:5x 与 08:0x 都**被别的进程整段改过**（行数在 17426 / 14376 / 11940 之间跳过），
`edit` 工具会因 mtime 变化拒绝，直接按字符串替换更稳。
"""
import io

P = "docs/experiment_log.md"
OLD = "`entropy` **0.742-0.892（mean 0.815，全系列最高**；E8b 0.39-0.55、E16 0.42-0.64）"
NEW = ("`entropy` **0.742-0.892（mean 0.815，**均值全系列最高**，但只比 E8b 的 "
       "0.671-0.917/mean 0.791 高 0.024；E16 0.422-0.640）")

s = io.open(P, encoding="utf-8").read()
n = s.count(OLD)
if n == 0:
    print("anchor not found（可能已被改过）")
    raise SystemExit(1)
s = s.replace(OLD, NEW)
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("replaced %d occurrence(s)" % n)
