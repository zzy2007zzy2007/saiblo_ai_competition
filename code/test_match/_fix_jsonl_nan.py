# -*- coding: utf-8 -*-
"""**后处理**：把 train.jsonl 里的非法 JSON 字面量 `NaN` / `Infinity` 改成 `null`
（只用于**已经写完**的文件，绝不碰正在写的文件）。

用法：`P -u code/test_match/_fix_jsonl_nan.py <file> [--inplace]`
不带 `--inplace` ⇒ 写到 `<file>.fixed`，并打印改了多少行。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

_NAN = re.compile(r"(?<![\"\w])(-?)(NaN|Infinity)(?![\"\w])")


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("用法：_fix_jsonl_nan.py <train.jsonl> [--inplace]")
        return 2
    src = Path(args[0])
    inplace = "--inplace" in args
    # ⚠️ 2026-11-27 血的教训：`dst = src if inplace` 之后再 `dst.unlink()` 会**把源文件删掉**
    #   （E30 的 `train.jsonl` 就这样被我删了）。现在：inplace 时**只写一次、绝不 unlink**。
    dst = src if inplace else src.with_suffix(src.suffix + ".fixed")
    lines = src.read_text(encoding="utf-8").splitlines()
    out, changed, bad = [], 0, 0
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        new = _NAN.sub("null", line)
        if new != line:
            changed += 1
            if changed <= 3:
                k = _NAN.search(line)
                print("  第 %d 行：%s ⇒ null（示例上下文：…%s…）"
                      % (i, k.group(2) if k else "?", line[max(0, (k.start() if k else 0) - 40):
                                                        (k.end() if k else 0) + 20]))
        try:
            json.loads(new)
        except Exception as exc:                      # noqa: BLE001
            bad += 1
            print("  ❌ 第 %d 行改后仍非法：%s" % (i, exc))
        out.append(new)
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n%s：%d 行 → %s（改了 %d 行，仍非法 %d 行）"
          % (src.name, len(out), dst.name, changed, bad))
    if inplace:
        # ⚠️ 只写一次，**绝不** unlink（dst 就是 src）
        tmp = src.with_suffix(src.suffix + ".tmp")
        tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
        tmp.replace(src)                       # 原子替换
        print("（已就地覆盖，源文件 %d 行）" % len(out))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
