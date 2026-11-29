# 解冻重训 + kgeo50 对照：V_HOLD 的"更钝"是冻结害的还是标签害的？（2026-11-02）

> 承接 `docs/qnet_hold_value_coinsens_20261102.md`：V_HOLD(s)=Q(s,HOLD) 的金币敏感度
> （+0.0046）比 V(s)（+0.0192）低 4~8 倍。用户提了两个检验：
> 1. **解冻 encoder 重训**——"更钝"会不会是 state_emb 冻结害的？
> 2. **kgeo50 臂对照**（便宜、不用重训）——换逐帧标签会不会让 V_HOLD 的金币敏感度更干净？
>
> 方法照 `docs/value_net_coin_probe_20261030.md` 的 P0-1/P0-2/P0-3，脚本
> `code/my_ai/az_intent/qnet_hold_value_coinsens.py`（现已支持 `--model` 参数），同 400 局面。

---

## §1 解冻怎么做的 + 训练结果

### 1.1 解冻方式（避开之前的 BN 坑）

- **解冻 conv/linear 权重**：`initial_conv.0`（Conv2d）、`resblocks.*.conv1/conv2`（Conv2d）、
  `stats_mlp`（Linear）——即 `state_emb` 依赖的 encoder 权重，共 **532,928** 参数。
- **BN 保持冻结**：`initial_conv.1`、`resblocks.*.bn1/bn2` 的 weight/bias 与 running 统计
  **全部 `requires_grad=False`**，且 encoder 恒在 `eval()`（BN 用 running 统计、不更新）。
  Conv/Linear 无 train/eval 差异，在 eval 下照常可训。
- **学习率分组**：encoder conv/linear `lr=1e-5`；`action_mlp + q_head` `lr=3e-4`。
- **监控 encoder 漂移**：每 epoch 打 encoder 权重相对初值的 |Δ|。

### 1.2 训练结果（terminal 标签，4 epoch，同款数据）

| epoch | train MSE | val MSE | val r | encoder 权重变化 max / mean |
|---|---|---|---|---|
| 1 | 0.17421 | 0.20562 | +0.643 | 0.0020 / 0.0002 |
| 2 | 0.16621 | 0.20276 | +0.648 | 0.0039 / 0.0003 |
| 3 | 0.16402 | 0.20338 | +0.648 | 0.0057 / 0.0005 |
| 4 | 0.16256 | **0.20204** | **+0.650** | 0.0075 / 0.0007 |

对照冻结版 terminal：val r +0.648。解冻后 val r 几乎不动（+0.650），**encoder 权重几乎没变**
（4 epoch 后 mean |Δ| 仅 0.0007、max 0.0075）⇒ terminal 标签根本没把 encoder 往"更金币敏感"的方向推。

---

## §2 解冻后 V_HOLD 的金币/冷却敏感度（对照冻结版 + V(s)）

同 400 局面（有塔 393 / 无塔 7），tower 组读数：

| 变体 | ∂/∂coins（P0-2 曲线斜率 /x） | autograd 中位 | 条件斜率比 cd=0 vs cd≥0.6 | 90 币折点 |
|---|---|---|---|---|
| **V(s)**（现役值网） | +0.0192 | +0.0229 | 0.94×（反） | 1.00 |
| V_HOLD terminal（**冻结**） | +0.0046 | +0.0029 | 0.93×（反） | 1.01 |
| V_HOLD terminal（**解冻**） | **+0.0050** | **+0.0027** | **0.98×（反）** | 1.01 |

**读法**：解冻后 V_HOLD 的金币敏感度**几乎没涨**（+0.0046 → +0.0050，差 +0.0004），冷却条件
仍 0.98×（**方向反**：cd=0 的金币斜率还比 cd≥0.6 低）。90 币仍无折点、∂V/∂cd 仍可加平移。

**顺带确认"闪电最值、建塔负"没坏**：解冻后 ∂Q/∂闪电 = +0.0409（100% 正，冻结版 +0.0402）、
∂Q/∂建塔 = −0.0070（冻结版 −0.0070）、闪电排名 #1 = 92.2%——**逐字没变**。

---

## §3 kgeo50 臂 V_HOLD 对照（逐帧标签，冻结 encoder，不用重训）

| 变体 | ∂/∂coins（曲线斜率 /x） | autograd 中位 | 条件斜率比 cd=0 vs cd≥0.6 | 90 币折点 |
|---|---|---|---|---|
| V(s) | +0.0192 | +0.0229 | 0.94×（反） | 1.00 |
| V_HOLD terminal（冻结） | +0.0046 | +0.0029 | 0.93×（反） | 1.01 |
| **V_HOLD kgeo50（冻结）** | **+0.0105** | **+0.0097** | **1.20×（正）** | 1.01 |

**读法**：kgeo50 臂的 V_HOLD 金币敏感度是 terminal 臂的 **2.3×**（+0.0105 vs +0.0046，autograd
+0.0097 vs +0.0029），但仍 < V(s) 的 +0.0192；**条件斜率比翻到了正确方向 1.20×**（cd=0 时金币
更值钱，cd=0 +0.0109 vs cd≥0.6 +0.0090），而 terminal 臂和 V(s) 都是 0.93×/0.94× 方向反。
但仍**无 90 折点**（1.01），∂V/∂cd 仍可加平移。

---

## §4 结论

> **"更钝"是标签害的，不是冻结害的；逐帧标签（kgeo50）部分缓解但还不够。**

1. **① 解冻怎么做的**：BN 层保持 `eval()`（统计冻结）、只解冻 encoder 的 conv/linear 权重
   （532,928 参数），encoder lr=1e-5、action_mlp+q_head lr=3e-4；每 epoch 监控 encoder 漂移
   （4 epoch 后 mean |Δ| 仅 0.0007，几乎没动）。
2. **② 解冻后 V_HOLD**：∂/∂coins = **+0.0050**（冻结版 +0.0046，V(s) +0.0192），**基本没涨**；
   条件斜率比 **0.98×**（方向仍反，冻结版 0.93×）⇒ **解冻没让冷却分层出现**。同时"闪电最值、建塔负"
   逐字没变（+0.041 / −0.007）。⇒ **"更钝"不是 state_emb 冻结造成的**——就算 encoder 可训，
   terminal 一局一值的标签也推不动它变得对金币更敏感。
3. **③ 结论**：坐实**标签问题**（terminal 一局一值没编码金币×冷却）。但 **kgeo50（逐帧标签）部分有救**：
   V_HOLD 的金币敏感度升到 +0.0105（2.3× terminal）、且**长出了方向正确的弱冷却分层 1.20×**
   （cd=0 金币更值钱，vs terminal/V(s) 的 0.93×/0.94× 反方向）；只是量级仍远小于人工模型的 ">>2×"，
   且 90 币仍无折点。⇒ 逐帧标签能缓解"钝"和"冷却盲"，但**不足以**长出真正的"该攒钱时机"判断。

---

## 附录：复现命令

```powershell
$env:PYTHONUTF8=1
# 解冻重训
D:\anaconda3\envs\pytorch-gpu\python.exe code/my_ai/az_intent/qnet_action.py --train \
  --cache training_history/qnet_action/cache --label-mode terminal \
  --ckpt checkpoints/posnet_A_k5_m32.pt --epochs 4 --unfreeze-encoder --encoder-lr 1e-5 \
  --out training_history/qnet_action/qnet_terminal_unfreeze.pt
# 敏感性（terminal 冻结 / terminal 解冻 / kgeo50）
D:\anaconda3\envs\pytorch-gpu\python.exe code/my_ai/az_intent/qnet_hold_value_coinsens.py \
  training_history/qnet_action/qnet_terminal.pt terminal
D:\anaconda3\envs\pytorch-gpu\python.exe code/my_ai/az_intent/qnet_hold_value_coinsens.py \
  training_history/qnet_action/qnet_terminal_unfreeze.pt unfreeze
D:\anaconda3\envs\pytorch-gpu\python.exe code/my_ai/az_intent/qnet_hold_value_coinsens.py \
  training_history/qnet_action/qnet_kgeo50.pt kgeo50
```

产物：`training_history/qnet_action/qnet_terminal_unfreeze.pt`、`hold_coinsens_{kgeo50,unfreeze}.log`、`train_unfreeze.log`。
