# 两个 `M` 的区别：`--explore-f-M1`（次数）vs `--goal-bias-anneal-M2`（iter）

> 2026-11-26。用户要求改名，避免两个高斯形式各有一个 `M` 却**量纲不同**造成的歧义。

## §1 一张表看懂

| | **`--explore-f-M1`** | **`--goal-bias-anneal-M2`** |
|---|---|---|
| 旧名（**保留为别名**） | `--explore-f-M` | `--goal-bias-anneal-M` |
| 用在哪 | 奖励侧的 `f`（`--explore-f gauss`） | goal-bias 的 η 退火（`--goal-bias-anneal-shape gauss`） |
| 公式 | `f_i = exp(−(N_i/M1)²)` | `η_eff/η_table = r + (1−r)·exp(−(tis/M2)²)`，`tis = t − t_open` |
| **量纲 / 单位** | **次数**（`N_i`，该类累计被执行次数） | **iter**（`t − t_open`） |
| 特征点 | `N_i = M1` ⇒ `f = 1/e ≈ 0.368` | `tis = M2` ⇒ `η = r + 0.368(1−r)` |
| **决定什么** | **形状**：谁该被奖励（`N≪M1` 的类拿满奖、`N≫M1` 的类退火） | **时机**：多少 iter 之后开始撤拐杖 |
| 典型取值 | 200 / 500 / 1000 / 2000（类 8 累计 ~80-500 次） | 20（40 iter、`t_open≈7` ⇒ 窗口 32） |
| 缺省 | `1e4` | `0`（= 用 `(T−1−t_open)/4`） |
| 读错会怎样 | 把 `M1` 当 iter ⇒ 给 SNIPER 设 20（它累计 80+ 次）⇒ **奖励完全失效** | 把 `M2` 当次数 ⇒ 设 500 ⇒ **40 iter 内从不退火** ⇒ 退火形同关掉 |

**一句话**：**`M1` 管"谁该被奖励"（形状），`M2` 管"何时撤拐杖"（时机）。**

## §2 实现细节

* 两个新名是**真名**；旧名是同义别名（argparse 两个 dest，解析后归一）。
* **同时给旧名与新名且值不同 ⇒ 直接报错**（防止静默取错）：
  ```
  ❌ `--explore-f-M1=500.0` 与旧名 `--explore-f-M=2000.0` 同时给出且**值不同**⇒ 拒绝（防止静默取错）
  ```
* 日志 / `summary.json` / `explore_state.json` **一律打印新名**：
  * 启动日志：``--explore-f gauss --explore-f-M1 500``（量纲 = 次数，管「形状」）
  * `summary.json`：`"explore_f_M1"`、`"goal_bias_anneal_shape"`、`"goal_bias_anneal_M2"`
  * `explore_state.json`：`explore_f_M1`
  * （`train.jsonl` 的 `explore_f_m` 字段随之改名为 `explore_f_M1`；读旧 jsonl 的脚本仍兼容
    `rec.get("explore_f_M1", rec.get("explore_f_m", …))`）

## §3 自检（`code/test_match/_selftest_M1M2_alias.py`，3/3 PASS）

| 检查 | 结果 |
|---|---|
| ① 新名 `--explore-f-M1 500` vs 旧名 `--explore-f-M 500`（同值） | `r_aux_std = **0.432499491002587**` 两臂**逐位相同** ✅ |
| ② 同时给且不等（500 vs 2000） | **rc=1 并给出明确报错** ✅ |
| ③ 只给旧名 `--goal-bias-anneal-M 20` | rc=0、数值不受影响 ✅ |

⇒ **只给旧名 ⇒ 与改动前逐位相同**（旧名走的是同一条归一化路径，最终值不变）。

## §4 E25g 的命令已改成新名

```bash
--goal-bias-anneal-shape gauss --goal-bias-anneal-M2 20    # ✅ 正确（iter）
# ❌ 不要写成 --goal-bias-anneal-M2 500（那是次数，40 iter 内永不退火）
# ❌ 也不要写成 --explore-f-M1 20（那是次数，SNIPER 累计 80+ ⇒ 奖励全灭）
```

⚠️ **E25g 是在改名之前启动的**（用的旧名 `--goal-bias-anneal-M 20`），所以它的日志里会显示旧名；
数值等价（同一份归一化逻辑），但**新起的臂请用新名**。
