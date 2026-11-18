# PPO v3 · 评估适配器计划（M2b 前置：让 PPO 策略进现有对战框架）

> 时间：2026-11-18 / 分支 `feat/rollout_search_20261021`
> 上游：`docs/ppo_v3_m2a_20261118.md`（训练主循环已就绪，ckpt `training_history/ppo_v3_m2a_v2/iter0005.pt`）
> 目标：**PPO 训出来的策略能被现有对战框架评测**（这是长跑的主判据），而不是再造一个评测器。

## 1. 为什么需要适配器（问题陈述）

PPO v3 的决策是 **in-process** 的：`available_classes(facade, player)` → 网络 logits →
`step_decision(...)`，全部吃 `GameStateFacade` 对象。

而现有两个评测入口都要求"另一侧也是个 AI"：

| 入口 | 形态 | 对被测臂的要求 |
|---|---|---|
| `code/test_match/match_via_sdk.py` | 外部 AI 走 **SDK 协议**（子进程 + stdin/stdout 二进制包） | 必须能当"SDK AI"：收 init 行、收局面文本、发操作包 |
| `code/test_match/ab_search_modes.py --paired-sides` | 镜像 A/B（我方 vs 我方） | 同上 |

⇒ 缺的只是一个**协议外壳**：把"收到的局面文本"变成"我们的 facade 状态"，再按 PPO 的决策路径出
一手，最后按协议发回去。

**可复用性结论（先给）**：能直接复用，不需要发明协议。`az_bridge_ai.py`（现役部署 AI 的适配壳）
已经解决了同一件事里最难的一块（影子状态逐回合对拍同步），PPO 只是把"搜索"换成"一次网络前向 +
规则位置"，**协议层与同步层一行逻辑都不用改**。理由见 §2。

## 2. 协议层怎么复用（照抄，不重写）

`az_bridge_ai.py` 的三段骨架**逐字照抄**到 `ppo_v3_ai.py`：

1. **stdout 纪律**（`az_bridge_ai.py:75-79`）：
   ```python
   _PROTO_OUT = sys.stdout.buffer   # 真正的协议通道
   sys.stdout = sys.stderr          # 任何漏出去的 print 都去 stderr
   ```
   stdout 只允许出现 `struct.pack(">I", len(data)) + data`；漏一个 `print`（torch/SDK/warning）
   就会把后续所有包的长度前缀冲掉 ⇒ 整局腐坏。
2. **模块来源唯一**（`_load_bridge_module()`）：`state_to_text` / `ops_to_text` / `parse_ops_text` /
   `GameState` **从 `match_via_sdk.py` 里 import**，绝不在这里重打一遍。重打 = 对拍失效。
3. **`ProtocolIO`**：`recv_line` / `recv_ops`（首行数量 + N 行 token）/ `send_ops`（长度前缀包）。

**状态同步（关键，也不需要新东西）**：裁判用的就是 `match_via_sdk` 进程内的
`GameStateFacade`，我们在子进程里用**同一个类 + 同一个 seed** 建影子局面，按裁判的确切顺序重放
（init → 每回合 p0 先动 → 收对手操作 → apply → `advance_round`）。两边状态**按构造同步**。
每回合再用 `state_to_text(facade)` 与收到的字节**对拍**，分歧计数并报警（`mismatch`）。

⇒ PPO 的 obs 与 SDK 的 state 结构**没有不一致**：我们从来不解析那份局面文本去猜状态，
只用它做对拍；决策吃的是自己影子 `GameStateFacade`（与训练时**同一个对象类型**）。

## 3. 决策路径（与训练严格同口径）

```
av   = available_classes(state, player)          # ppo_v3_pos：精确且便宜（不跑位置层）
obs  = feat.encode_observation(state, player, np.zeros(96))   # 与采集器同一编码器
pol.eval()                                        # ⚠️ BN：train 模式会让前向与训练不一致（P1 教训）
logits = policy({"board":…, "stats":…})           # (24,)
logp   = masked_log_softmax(logits, avail_mask)   # mask 在 softmax 之前（B2）
m_id   = argmax(logp)                             # --temp 0 = 确定；>0 ⇒ 按温度采样（固定种子可复现）
cls    = macro[m_id]
op     = step_decision(state, player, cls, av=av) # 只给被采到的类算位置；内含 B3 守卫
```

* **必须 `assert_cpp_engine`**：建局即过红线（`ppo_v3_pos.assert_cpp_engine`），
  `step_decision` 每决策再过一次 ⇒ 若有人把 Python 引擎接进来，**当场 raise**，不静默降级。
* **不许加载三网 ckpt 的搜索**：本适配器只 `torch.load` PPO 的 `ppo_v3_ckpt/1`，
  然后 `ppo_v3_collect.build_policy(spec, state)` 重建策略；**没有** `BundleMCTS` / `net_fn` /
  `AZAI_CKPT` 的任何引用（`AZAI_CKPT` 在本进程里是无关变量）。
* **fail-closed**：类解码失败（`DecodeMismatchError`）/ 决策异常 / `can_apply` 复核失败 ⇒
  **本回合 HOLD** 并计数（`decode_fail` / `error_hold` / `illegal_self`）。
  HOLD 恒合法；发一个非法 op 在严格模式下= 当场判负，宁可空过也不能发。

## 4. 环境变量（bridge 用 `Popen` 起 .py AI，不传参数 ⇒ 只能走 env）

| 变量 | 默认 | 含义 |
|---|---|---|
| `AZAI_PPO_CKPT` | 必填 | `ppo_v3_ckpt/1` 路径（相对路径按**仓库根**解析，因为 bridge 的 `cwd=exe.parent`） |
| `AZAI_PPO_TEMP` | `0` | 0 = argmax（确定）；>0 = 按温度采样（种子 = `sha256("ppov3\|seed\|player\|dec_n")` ⇒ 可复现） |
| `AZAI_PPO_POS_SOURCE` | `catalog` | 位置层来源；写进 `AZAI_PPO_V3_POS_SOURCE`。**评测默认 catalog**（毫秒级）；`s1hp` 更贵（107 ms/决策） |
| `AZAI_PPO_DEVICE` | `cpu` | 评测时**别抢 GPU**（训练在用） |
| `AZAI_PPO_TRACE` | `0` | 每回合一行轨迹（stderr） |
| `AZAI_PPO_LOG_EVERY` | `25` | 每 N 个决策打一行累计读数（`p50/p95/illegal`）——收尾 REPORT 常被 bridge 硬杀 |
| `AZAI_PPO_DEC_LOG` | 空 | 目录：逐决策 JSONL（`dec_seed*_p*.jsonl`）⇒ 评测器**精确**算 p50/p95/非法数 |
| `AZAI_PPO_SUMMARY` | 空 | 收尾把本局汇总 JSON 写进该文件（可选） |

## 5. 评测脚本 `eval_ppo_v3.py`（供长跑自动调用）

* 输入：`--ckpt`、`--games 64`、`--opponent rule_v4`（默认）、`--jobs`、`--seed-base`；
* 驱动：每个 token 起一个 `match_via_sdk.py` 子进程（`--ai0=code/test_match/ppo_v3_ai.py`
  `--ai1=code/test_match/rv4_pkg/main.py`，token 形如 `1000` / `1000r` = **paired sides**）；
* 输出**一行 JSON**（M2b 每 10 iter 追加到 `eval.jsonl`）：
  `iter / ckpt / opponent / games / wins / losses / draws / winrate / winrate_ci_low /
  winrate_ci_high / dhp_mean / decisions / illegal / p50_ms / p95_ms / engine`；
* **Wilson 95% CI**（不是正态近似）：64 局才能分辨 ±11pp —— 这是"为什么不能只用 8 局"的定量理由；
* `--ai/--ai-env` 同一个脚本也能评**现役部署 AI**（`az_bridge_ai.py` + `_us_vs_external.sh` 的 BASE）
  ⇒ **基线与 PPO 用同一把尺子**（同对手、同 seed、同座位镜像、同判据）。

## 6. 成本（必须先说清楚，机器上要跑长训练）

* PPO 侧：一次前向 ~2 ms + `available_classes` ~ms + catalog 位置层亚毫秒 ⇒ **每决策 ~3-5 ms**；
* 对手 `rule_v4` 每决策 ~155 ms（`catalog.build` + 候选打分）⇒ **一局 ~40-60 s**，瓶颈在对手；
* 8 局（4 seed × 2 座位）`--jobs 4` ≈ **2-4 min**（冒烟）；
* 64 局（32 seed × 2 座位）`--jobs 4` ≈ **15-25 min**（基线，现役 AI 侧也有搜索开销）。

## 7. 验收判据

1. 8 局冒烟：**非法 = 0（裁判侧 `illegal=0` + AI 侧 `illegal_total=0`）**、`verdict=engine`、
   `mismatch=0`、`engine=cpp_native`；胜负不作质量结论（5 iter 策略很弱）；
2. 64 局基线：现役 AI vs rule_v4 的胜率 + Wilson 95% CI（目标线 75%）⇒ M2b 胜率的**可比基准**；
3. `eval_ppo_v3.py` 的输出 JSON 字段齐全、可直接 append 到 `eval.jsonl`。
