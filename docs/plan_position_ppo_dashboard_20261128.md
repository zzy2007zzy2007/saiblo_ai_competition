# 位置 PPO 训练看板适配计划

2026-11-28。现有 `#s=ppo_train` 将所有带 `train.jsonl` 的 run 当作动作类 PPO。位置训练日志没有 `class_hist`、`hold_pct`、`loss_pi` 等列，却有 `n_position`、`by_class`、`ratio_epoch0_logerr`、位置 `entropy/KL/clip_frac`。新看板的逐 iter 表对缺失的升级比例做 `round(None)`，抛 `TypeError`；旧 iframe 又把缺失的类直方图显示为 0%，使页面含义错误。

实现步骤：

1. 在 run 发现层用日志字段识别 `kind=position`，保留动作类 run 的原格式和原面板。
2. 位置 run 用新看板的通用 cards/tables/series 显示：iter、局数、位置更新数及占决策比、合法数、更新前 logp 误差、位置熵、KL、clip，以及逐类 `available/selected/n`。不显示没有定义的 HOLD/升级类占比。
3. 位置 run 的 `view()` 不嵌原版动作类 PPO iframe；动作类 run 继续使用原面板。两类 run 均可从同一选单切换。
4. 用正在运行的 `ppo_position_e3_150iter_20261128/train.jsonl` 和一个旧动作类 run 验证 payload 无报错、字段语义正确，再检查网页实时刷新。看板只读训练日志，不影响正在运行的训练。

## 实施与验证

- `code/dash/sources/_common.py` 从 `n_position + by_class` 识别位置 run；iter 数按日志里的实际 `iter` 计算，速度和 ETA 用相邻 checkpoint 的写入时间估计。首个 checkpoint 尚无间隔时 ETA 留空。
- `code/dash/sources/ppo_train.py` 为位置 run 生成独立的逐 iter 表、21 类采样覆盖表和位置 PPO 曲线，并使用新看板通用组件。动作类 run 继续嵌原面板；运行列表展示两种类型。
- 用当前 run 和 `ppo_v3_e3_long` 分别构造 `payload(light=True/False)`，均无报错，表格列数与行长度一致。重启 8770 服务后访问 `/api/source?name=ppo_train&p_run=ppo_position_e3_150iter_20261128&light=1`，返回 `ok=true`、3 张表、8 条曲线、21 行覆盖表、`errors=[]`；训练继续更新到第 4 个 iter。

## 补充：原版 `/ppo?run=...` 详情页

用户指出直接打开 `/ppo?run=ppo_position_cuda_smoke_20261128` 仍有问题。该页由 `check_progress_web.py` 和 `progress_web/app.js` 独立供数、绘制；上面的新看板修复不覆盖此路由。这里也要按日志类型分支：位置 run 不合成假的 `class_hist`，将 `by_class` 展平成各通道的 `available/selected/n`，绘制位置更新、熵、KL、clip、采样对齐误差和主要类样本曲线；数字表和概览卡片用位置口径。动作类 run 的 24 类图、桶明细与原面板保持原行为。切换 run 时同步更换图表和表头，并验证 `/api/progress` 两种响应及浏览器页面。

已实施：位置 run 的 `/api/progress` 返回 `kind=position`、实际 iter 编号、位置专用指标和 `class_hist=null`；旧动作类 run 仍返回 `kind=class`、原直方图。`progress_web/app.js` 按 kind 切换卡片、数字表、图表和逐 iter 明细。重启 8770 后，实际浏览器打开用户给的 CUDA 冒烟 URL，显示 `1 iter`、`7` 次位置更新、建塔/降级/闪电位置样本 `3/3/1`、非法 `0`，不再显示虚假的 HOLD/升级类占比；`node --check` 与 Python 编译检查通过。

布局补充：用户要求详情页始终保持左侧数字表、右侧明细。原有 `1100px` 窄屏断点会将两栏折成上下，已改为 700px 以上保持双栏；更窄的窗口也保持双栏并允许横向滚动。实际在 782px 宽的浏览器中核对，两栏分别位于 x=12 和 x=392。
