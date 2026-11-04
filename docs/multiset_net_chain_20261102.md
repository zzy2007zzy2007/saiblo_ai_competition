# 多重集输出网 P_multi + 串成 V_chain 的诊断（2026-11-02）

> 三步实验：① 训一个"输出多重集"的类网 P_multi(s)（行为克隆）；② 测它输出通道的
> ∂/∂coins、∂/∂cd（重点闪电[17]/建塔[0-15]/降级[16]）；③ 串成 V_chain(s)=Q(s, P_multi(s))
> 测金币/冷却敏感度。判断"先想动作再评估"这条路能不能比 V(s) 更干净地读出"该放闪电的时机"。
>
> 脚本：`code/my_ai/az_intent/pmulti_net.py`；数据 = collect_v2_s1 256 局；Q 网 = terminal 臂（冻结）。

---

## §1 P_multi 结构 + 训练结果

**结构**：`state_emb(128) → Linear(128→128)→ReLU→Linear(128→24)→Softplus`，输出 24 维非负多重集
（0-15 塔 / 16 降级 / 17 闪电 / 18-20 超武 / 21-22 基地 / 23 HOLD，与 Q 网动作编码同一套）。
encoder = 现役值网（**冻结**，同 Q 网/V_HOLD 口径）。目标 = chosen 动作多重集（cache 的 `action.npy`），
MSE 回归。可训参数 19,608。

| epoch | val MSE | argmax 命中率 |
|---|---|---|
| 1 | 0.02536 | 67.8% |
| 2 | 0.02444 | 68.0% |
| 3 | 0.02417 | 68.2% |
| 4 | **0.02403** | **68.3%** |

**读法**：argmax 命中率 68.3% ≈ "全预测 HOLD" 的基线 66.6%（chosen 里 66.5% 是 HOLD）⇒ P_multi
基本只会预测 HOLD，只比"永远 HOLD"高 1.7pp。**MSE 回归到多重集计数，天然把 1% 的稀有动作（闪电）
回归到均值 ≈ 0**——这是行为克隆 + MSE 的固有毛病（稀有类被淹没）。

---

## §2 P_multi 输出通道的偏导（∂/∂coins、∂/∂cd，autograd @400 真实局面）

| 通道 | ∂输出/∂(coins/300) 全体 | coins<90 | coins≥90 | ∂输出/∂(cd/35) 全体 | cd=0 | cd>0 |
|---|---|---|---|---|---|---|
| 建塔(0) | +0.0139 | **+0.0144** | **+0.0010** | +0.0311 | +0.0315 | +0.0302 |
| 降级(16) | +0.0021 | +0.0022 | +0.0002 | +0.0073 | +0.0080 | +0.0056 |
| **闪电(17)** | **+0.0007** | +0.0007 | +0.0001 | **+0.0016** | +0.0017 | +0.0012 |

**读法**：

1. **闪电通道几乎没有信号**：∂/∂coins ≈ +0.0007（coins≥90 时还掉到 +0.0001，**没有"跨 90 跳变"**）、
   ∂/∂cd ≈ +0.0016（cd=0 vs cd>0 只差 +0.0017 vs +0.0012，**没有"cd=0 才输出闪电"的条件**）。
   ⇒ P_multi **没学会"coins≥90 且 cd==0 → 输出闪电"**。
2. **建塔通道有一个弱的"coins≥90 截断"**：∂建塔/∂coins 从 coins<90 的 +0.0144 掉到 coins≥90 的
   +0.0010（~14× 下降），即"钱够 90 之后，再多的钱不再推高建塔输出"。这是 P_multi 里唯一看得出
   金币阈值的通道，但它反映的是"别再建塔"，不是"该放闪电"。
3. 降级通道同样在 coins≥90 掉（+0.0022 → +0.0002），cd 上 cd=0 略高。

**对比 V(s)（0.99× 冷却盲）**：P_multi 的闪电通道比 V(s) **更钝**（梯度 ≈ 0），**并没有**更干净地
学到"该放闪电的时机"——因为稀有动作在 MSE 克隆里被回归到均值。

---

## §3 V_chain(s) = Q(s, P_multi(s)) 的金币/冷却敏感度

| 变体（tower n=393/400） | ∂/∂coins（曲线斜率 /x） | autograd 中位 | 条件斜率比 cd=0 vs cd≥0.6 | 90 币折点 |
|---|---|---|---|---|
| V(s) | +0.0192 | +0.0229 | 0.94×（反） | 1.00 |
| V_HOLD terminal（冻结） | +0.0046 | +0.0029 | 0.93×（反） | 1.01 |
| V_HOLD kgeo50（冻结） | +0.0105 | +0.0097 | **1.20×（正）** | 1.01 |
| **V_chain = Q(s, P_multi(s))** | **+0.0040** | **+0.0022** | **0.93×（反）** | 1.05 |

**读法**：V_chain 的金币敏感度 +0.0040、条件比 0.93×（反方向）、无 90 折点——**和 V_HOLD terminal
（+0.0046 / 0.93×）几乎一模一样，比 V_HOLD_kgeo50（+0.0105 / 1.20×）还差**。原因是 P_multi 的输出
被 HOLD 主导（argmax 68% 是 HOLD、闪电输出 ≈ 0），所以 `Q(s, P_multi(s)) ≈ Q(s, HOLD) = V_HOLD_terminal`。
"先想动作再评估"这条链**没有带来任何新东西**。

---

## §4 结论

> **多重集输出网 P_multi 没比值网更干净地学到"该放闪电的时机"；串成 V_chain 也没有新东西。**

1. **① P_multi**：val MSE 0.024、argmax 命中率 68.3%（≈ 66.6% 全 HOLD 基线，只高 1.7pp）；
   闪电通道 ∂/∂coins ≈ +0.0007（coins≥90 **无跳变**）、∂/∂cd ≈ +0.0016（cd=0 vs cd>0 **无差**）
   ⇒ **没学会"coins≥90 & cd==0 → 闪电"**。（唯一弱信号在**建塔**通道：coins≥90 时 ∂建塔/∂coins
   从 +0.0144 掉到 +0.0010，即"钱够 90 别再建塔"，但没有对应的"该放闪电"。）
2. **② V_chain**：∂/∂coins **+0.0040**（autograd 中位 +0.0022），条件斜率比 **0.93×（反方向）**、
   90 币折点 1.05——**≈ V_HOLD terminal（+0.0046/0.93×），比 V_HOLD_kgeo50（+0.0105/1.20×）还钝**。
3. **③ 结论**：P_multi 作为"行为克隆到多重集"的网，**输给了 V(s) 和 kgeo50**——根因是 **MSE 回归到
   计数会把 1% 的稀有动作（闪电）回归到均值 ≈ 0**，所以它的闪电通道是空的、时机信号学不到；
   而 V_chain 因为 P_multi 输出被 HOLD 主导，退化成 V_HOLD_terminal，没带来新东西。
   这进一步坐实：**"该放闪电的时机"这个信号，在 terminal 标签 + 稀有事件下，无论走值网、Q 网、
   逐帧标签、还是行为克隆多重集，都长不出来**；要救得改监督（显式"金币×冷却"特征/分段价值头/把闪电
   当独立决策变量），而不是换网络结构。

---

## 附录：复现命令

```powershell
$env:PYTHONUTF8=1
D:\anaconda3\envs\pytorch-gpu\python.exe code/my_ai/az_intent/pmulti_net.py --train \
  --cache training_history/qnet_action/cache --ckpt checkpoints/posnet_A_k5_m32.pt --epochs 4 \
  --out training_history/qnet_action/pmulti.pt
D:\anaconda3\envs\pytorch-gpu\python.exe code/my_ai/az_intent/pmulti_net.py --probe \
  --cache training_history/qnet_action/cache --ckpt checkpoints/posnet_A_k5_m32.pt \
  --model training_history/qnet_action/pmulti.pt --qnet training_history/qnet_action/qnet_terminal.pt
```

产物：`training_history/qnet_action/{pmulti.pt,pmulti_train.log,pmulti_probe.log}`。
