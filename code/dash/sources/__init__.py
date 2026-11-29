"""来源包：实现"加一个文件就多一个来源"。

* `base.py`         —— 协议 / 数据结构 / `@register`（不要在这里注册来源）
* `_common.py`      —— 各来源共用的解析器 + 路径常量（下划线开头 ⇒ 不会被当成来源）
* `overview.py` `ppo_train.py` `ladder.py` `h2h_eval.py` `docs_log.py`  —— 首批五个来源

想加新来源：在这个目录里新建 `xxx.py`，末尾 `@register`，重启 `code/dash.py` 即可。
（如果你的模块名以 `_` 开头，会被跳过——那是给公共代码/草稿用的。）
"""
from __future__ import annotations

__all__ = ["base"]
