"""统一进度看板（`python code/dash.py`）—— 网页 + CLI 一个入口。

```python
python code/dash.py                    # 起本地 HTTP 服务（默认 8770）+ 自动开浏览器
python code/dash.py --port 8801 --no-browser
python code/dash.py --list             # 纯文本总览（SSH / 手机 / 无浏览器）
```

* 网页：左栏 = 来源列表（**由注册表自动生成**），右栏 = 卡片/曲线/表格/原始路径；
  单页零构建、JS/CSS 全内联、图表用内联 SVG 自绘（离线可用，不引 CDN）。
* CLI：`--list` 走同一套 `registry.payload()`，所以网页和终端看到的数字一致。
* 加来源：`code/dash/sources/xxx.py` + `@register`，见 `docs/dashboard_20261121.md`。
"""

from __future__ import annotations

__version__ = "1.0"

from .sources.base import REPO  # noqa: E402,F401  （仓库根，方便外部 `dash.REPO`）

__all__ = ["REPO", "__version__"]
