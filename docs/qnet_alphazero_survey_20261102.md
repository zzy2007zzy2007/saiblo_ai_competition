# 文献调研：Q 网络（Q(s,a)）在 AlphaZero 式 RL（MCTS + 神经网络）里的角色

> 日期 **2026-11-02**。缘起：我们单独训了一个 `Q(s,a)`（局面 + 24 维动作多重集 → 终局血差回归），
> 发现它能稳定认出"闪电 >> 建塔/升级"（见 [`docs/qnet_action_gradient_20261102.md`](qnet_action_gradient_20261102.md)），
> 正打算把它当"类先验"接进搜索（给 bandit 类 UCB 初始化 / 混进 rollout 分数），替代/补充那个"坏掉的策略网"。
> 本文回答：学界业界有没有类似做法？Q 网在 MCTS/AlphaZero 里到底怎么用？
>
> 结论先行（对应文末三句话）：
> ① AlphaZero/MuZero **没有独立 Q 网络**，PUCT 里的 Q(s,a) 是搜索过程自己估出来的统计量（`W/N`，回传均值）；
> ② 文献里 Q 网替代/补充策略网、值网的主流做法是 **"Q 值当动作先验"**——softmax/Boltzmann 化成策略
> （SAC）、或用 Q 值做策略改进算子（Gumbel MuZero/Muesli）、或把策略网看成"搜索 Q 的蒸馏"（ExIt）；
> ③ 我们的做法最接近 **"动作价值先验 / Q-prior + 离线(off-policy)动作价值回归"** 这一族，有现成术语：
> *Q-value prior / action-value prior*、*Boltzmann policy*、*policy improvement operator*；其中
> "回归到终局标签 + 对**所有候选**算 ∂Q/∂a" 本质是 **Monte-Carlo 式离线 Q 估计**，不是 AlphaZero 的 on-policy 搜索 Q。

---

## §1 概念澄清：Q 网 / 策略网 / 值网各自角色；AlphaZero/MuZero 里 Q 怎么算

### 1.1 三个网络的角色

| 网络 | 输入 → 输出 | 在 AlphaZero 里的用途 |
|---|---|---|
| **策略网 π(a\|s)** | 局面 → 动作概率分布 | 给 MCTS 的每个边提供 **先验 P(s,a)**，进 PUCT 的探索项 `U`；也是"policy 要被训练去逼近的接口" |
| **值网 V(s)** | 局面 → 标量局面价值 | 当 **叶节点 bootstrap / 回传起点**（不用跑到终局），给搜索一个局面级的基线 |
| **动作价值 Q(s,a)** | 局面+动作 → 标量 | **不是独立网络**。它由搜索的访问/回报统计量算出：`Q(s,a)=W(s,a)/N(s,a)`（W=累计回传值，N=访问次数） |

要点：**AlphaZero 的神经网络只有两个头（policy + value），Q 不是网络的输出**。Q 是"搜索过程在线估出来的"，
是 MCTS 的中间产物——这正是它与 DQN 那一路（Q 是网络直接回归的）的根本区别。

### 1.2 AlphaZero 里 Q 的算法位置（PUCT）

每棵树的每条边 (s,a) 存四个量：`N(s,a)`（访问次数）、`W(s,a)`（累计动作价值）、`Q(s,a)=W/N`（均值）、`P(s,a)`（先验）。
选择时取 `a* = argmax_a ( Q(s,a) + U(s,a) )`，其中探索项

```
U(s,a) = c_puct · P(s,a) · sqrt( Σ_b N(s,b) ) / ( 1 + N(s,a) )
```

回传（backup）把叶子值 `v` 累加到路径上所有 `W`，`N += 1`；于是 `Q(s,a)` 是"在这个策略先验下、经搜索修正后的动作价值"。
根节点的 Q 常混入原始值网预测（AlphaGo Zero 用 λ=0.25 的 `(1-λ)·W/N + λ·v`）来稳方差。
策略改进目标来自访问计数 `π_target(a|s) ∝ N(s,a)^{1/τ}`——注意 **`π_target` 本身也是 Q 的单调函数**（访问越多的边
通常 Q 越高），所以"策略网"在某种意义上**一直是在蒸馏搜索出来的 Q**。

> 出处：Silver et al., *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*
> (AlphaZero), arXiv:1712.01815；原始 policy+value+`Q=W/N` 组合见 Silver et al., *Mastering the game of Go
> without human knowledge* (AlphaGo Zero), arXiv:1707.08674。

### 1.3 MuZero 里 Q 怎么算

MuZero 去掉了真模拟器，改学一个 latent 模型，每步预测三个量：**policy p、value v、reward r**。MCTS 结构不变：
Q(s,a) 依旧由搜索回传统计量算出（含 reward 的累计），叶子用学到的 value v bootstrap。所以 MuZero **也没有独立 Q 网**；
它的网络输出是 (p, v, r)，Q 仍是"搜索里算出来的"。

MuZero 的一个关键补充是 **Reanalyze**：用当前（更新的）模型 + 改进后策略，对旧轨迹**离线重算** p/v 目标——
这一步让 MuZero 能"离策略地"重用旧数据，和我们要讨论的 on/off-policy 动作价值直接相关（见 §4）。

> 出处：Schrittwieser et al., *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*
> (MuZero), arXiv:1911.08265；Reanalyze 见 *Online and Offline Reinforcement Learning by Planning with a
> Learned Model*, arXiv:2104.06294。

### 1.4 一句话

> AlphaZero/MuZero 的 Q 是 **on-policy 的搜索统计量**（当前先验 + 值网 bootstrap 下，通过访问/回传估出来的），
> 网络只负责提供 P（先验）和 V（局面值）。**没有任何独立 Q 网络**。

---

## §2 已知方法

### 2.1 用"动作价值网络 Q(s,a)"替代策略网引导搜索

- **策略网本来就是 Q 的蒸馏（ExIt / policy improvement）**：Expert Iteration 把"规划"（树搜索，输出更好的策略）
  和"泛化"（神经网络拟合这个策略）分开。树搜索给出的改进策略**源自 Q 值**（访问/价值高的动作被选中），
  策略网只是把"搜索出的 Q 排序"蒸馏成一个快速先验。所以"用 Q 引导搜索、用网络存 Q 的结论"是这个框架的主干，不是野路子。
  出处：Anthony, Tian & Barber, *Thinking Fast and Slow with Deep Learning and Tree Search* (ExIt), arXiv:1705.08439。
- **Gumbel AlphaZero / Gumbel MuZero（最接近"Q 当动作先验"）**：把 AlphaZero 里"用访问计数 N 选动作"的启发式做法，
  换成**基于 Q 值的策略改进算子**：改进策略 `π ∝ softmax( logits + σ(Q_completed) )`，其中 `logits` 是策略网原始输出、
  `Q_completed` 是完成（complete）动作的搜索 Q 值、σ 是温度/尺度。即**用 Q 值直接修正/替代策略网的概率**。
  它还用"无放回采样（Gumbel-Top-k）"保证根节点每个动作都被试过——这点对**大动作空间**（我们的 24 维多类动作）尤其相关。
  出处：Danihelka, Guez, Schrittwieser & Silver, *Policy Improvement by Planning with Gumbel*, ICLR 2022，
  [OpenReview](https://openreview.net/forum?id=bERaNdoegnO)。
- **Muesli（Q-learning + 策略改进 + MCTS 的统一）**：把 MuZero 的搜索策略、MPO（Maximum a posteriori Policy
  Optimization，一种**用 Q 值做策略改进**的方法）、以及 MuZero Reanalyze 的 Q 目标合成一个算法——策略头由
  Q 值驱动的 MPO 目标训练，值头用 n-step Q 目标。是"Q 网（Q-learning 一路）与 MCTS/策略网"结合得最干净的现代代表作。
  出处：Hessel et al., *Muesli: Combining Improvements in Policy Optimization*, arXiv:2104.06159。
- **DQN 的 Q 直接当策略（softmax/Boltzmann）**：模型自由一路里，Soft Actor-Critic 的策略**就是**
  `π ∝ exp(Q(s,a)/α)`——"Q 网输出通过 softmax 变成动作先验"是标准操作。若把这套"Q→策略"的映射搬到 MCTS，
  就是把 Q 网当 PUCT 的先验 P(s,a)。出处：Haarnoja et al., *Soft Actor-Critic*, arXiv:1801.01290。

### 2.2 用 Q 网当"动作先验 / action prior"

- **"Q-prior" 做 bandit/MCTS 初始化**：一条明确但文献里多为工程实践的路子——把预训练的动作价值 Q(s,a) 作为
  树节点/bandit 的**初值**（或与先验 P 按温度混合），让搜索在冷启动阶段就有动作级好坏信号，减少"坏策略网"
  导致的盲目探索。这与我们用 Q 给"类 UCB 初始化 / 混进 rollout 分数"**是同一个动作**。相关的冷启动类比是
  RAVE / AMAF（用"过去相似动作的统计"给新节点热身）这类 MCTS 增强。出处（冷启动类比）：RAVE 见
  Gelly & Silver, *Combining Online and Offline Knowledge in UCT*, ICML 2007。
- **策略网作为"Q 的蒸馏先验"这一视角**：AlphaZero 里 P(s,a) 的作用正是"先验"，而它的训练目标（访问计数 ∝ Q 排序）
  说明**P 和 Q 是同一信息的两张脸**。所以"用 Q 网直接当先验"等价于"跳过一次蒸馏、用更便宜的 Q 网顶替策略网"。
  出处：同 2.1 的 AlphaZero/ExIt。
- **大/组合动作空间下的 Q-prior**：我们的 24 维多类多重集是**组合动作空间**；Gumbel MuZero 那套
  "无放回采样 + Q 值策略改进"被推广到多智能体组合动作空间。出处：*Multiagent Gumbel MuZero: Efficient
  Planning in Combinatorial Action Spaces*, AAAI 2024（[PDF](https://ojs.aaai.org/index.php/AAAI/article/view/29121)）。

### 2.3 值网 V + 优势 A（dueling）在 AlphaZero 式 RL 里的变体

- **dueling 分解本身是模型自由的**：Dueling DQN 把 Q 分解成 `Q(s,a)=V(s)+A(s,a)`，好处是"很多动作价值相近时，
  单独学 V 让价值估计更稳"。出处：Wang et al., *Dueling Network Architectures for Deep RL*, arXiv:1511.06581。
- **在 AlphaZero 里，V 和 A 其实已经天然分开了**：值网 V(s) 就是 dueling 里的 V，搜索估出的
  `Q(s,a)−V(s)` 就是优势 A（搜索是"优势估计器"）。所以**没有公认的"Dueling AlphaZero"标准变体**——
  因为那会重复：值网已经承担了 V 的角色，搜索已经承担了 A 的角色。
- **可迁移的启示**：若要用一个"吃动作"的网络补值网，dueling 的结构（共享骨干 → V 头 + A 头）比"另起一个独立 Q 网"
  更省参数、且显式分离"局面价值"与"动作相对好坏"——我们现在的 Q 网是"独立头"，dueling 结构值得作为一个可选改造方向。
  出处：同上 Dueling DQN。

### 2.4 DQN / Q-learning 与 MCTS 的结合

- **最早的 DQN+MCTS**：Guo et al. 用离线 MCTS 规划 + DQN 评估 Atari 状态，是最早把"深度 Q 值"与"树搜索"拼起来的
  尝试之一（MCTS 负责向前看，DQN 负责评估叶子）。出处：Guo, Singh, Lee, Lewis & Wang, *Deep Learning for
  Real-Time Atari Game Play Using Offline Monte-Carlo Tree Search Planning*, NIPS 2014（[ACM](https://dl.acm.org/doi/10.5555/2969033.2969199)）。
- **MCTS 作为策略改进的"正则化器"**：Grill et al. 证明 MCTS 的目标可以写成"受约束的（正则化）策略优化"，
  Q 值是这个正则化目标里的核心项——把"MCTS 输出"和"Q 值"在优化视角下统一起来。出处：Grill et al.,
  *Monte-Carlo Tree Search as Regularized Policy Optimization*, ICML 2020, arXiv:2007.12509。
- **MuZero Reanalyze = 离策略 Q 目标进搜索**：用学到的模型离线重算目标，本质是把 Q-learning 的离策略更新
  引入 AlphaZero 的自对弈循环（见 §4）。出处：arXiv:2104.06294。
- **深度上，Muesli 是终点**：它把上述"Q-learning + MCTS + 策略改进"合成单一算法，证明了"Q 网那一路"与
  "AlphaZero 那一路"可以被统一，而非互斥。出处：arXiv:2104.06159。

---

## §3 我们的做法对应文献里哪个方向 + 术语

我们做的事拆成三块，各对应一个现成方向：

1. **"单独训 Q(s,a)，回归到终局血差标签"** = **离线（off-policy）Monte-Carlo 动作价值估计**。
   因为回归目标是**实际打出来的终局结果**（不是 TD bootstrap），这是 **MC 回报目标**；又因为我们对**所有候选动作**
   都算 Q/∂Q/∂a（不只在被选动作上更新），这是**全动作覆盖的离策略估计**。术语：*off-policy/offline Q-estimation*、
   *Monte-Carlo value estimation*、*fitted Q-evaluation*（离线 RL 语境）。对应文献：离线 RL 综述
   Levine et al., *Offline Reinforcement Learning*, arXiv:2005.01643（可引作者版）。
2. **"拿 Q(s,a) / ∂Q/∂a 当类先验接进搜索"** = **Q-value prior / action-value prior + policy improvement**。
   最接近的论文是 **Gumbel MuZero**（`π ∝ softmax(logits + σ·Q)`，直接用 Q 修策略）和 **SAC**（`π ∝ exp(Q/α)`）。
   我们"给 bandit 类 UCB 初始化 / 混进 rollout 分数"，就是**用 Q 当 PUCT 里的先验 P**（或对 Q 先验做温度化混合），
   术语就叫 *Q-prior* / *action-value prior* / *Boltzmann policy from Q*。
3. **"用 ∂Q/∂a 读动作好坏"** = **确定性策略梯度（DPG）里的 ∇_a Q**。我们拿它当**诊断探针**（读"每类动作的边际价值"），
   而 DPG/DDPG/SAC 拿它**训练 actor**——方向一致、用途不同。术语：*deterministic policy gradient*、
   *action sensitivity / Jacobian of Q*。出处：Silver et al., *Deterministic Policy Gradient Algorithms*, arXiv:1406.2665。

**最接近的统称**：我们的整体方案属于 **"用动作价值网络当搜索先验（value-based action prior），替代/补充策略网"** 这一族。
它不是文献空白，也不是标准 AlphaZero（标准 AlphaZero 用策略网当先验、Q 只在搜索里算）；它是把 DQN/SAC 那一路的
"Q→策略"映射搬到了 AlphaZero 的 MCTS 上，最贴切的引用锚点是 **Gumbel MuZero + SAC + ExIt**。

---

## §4 on-policy vs off-policy 动作价值的坑

AlphaZero 的 Q 和我们这个 Q 网，量纲/来源都不同，混用时要注意四点：

1. **它们根本不是同一个量**。AlphaZero 的 Q 是"**搜索值**"：在**当前先验 + 值网 bootstrap**下、经多步 lookahead
   修正后的动作价值，**on-policy**（自洽于当下策略）且通常远准于浅层网络。我们的 Q 是"**原始动作价值**"：
   一个前向网络直接回归终局标签，**没有 lookahead、没有 bootstrap**。用浅层离策略 Q 去"初始化/补充"搜索 Q，
   如果两者方向打架（比如 Q 网看走眼），**反而会误导搜索**——所以混入时一般要配**温度/衰减调度**（先让 Q-prior
   主导冷启动，随访问增多让搜索 Q 接管），这正是 PUCT 里 P 项 `sqrt(N)/(1+N)` 随访问衰减的用意。
2. **离策略 + 全动作回归 ≠ 反事实正确**。我们喂进"所有候选动作"、但标签只有**一个**（这局实际被选动作走完的终局血差）。
   对"没被选过的动作"而言，这个标签不是它的真实反事实结果——是**选择偏差/混淆**（好动作往往只在优势局面出现，
   见我们测到的"偏转恒负"，很可能就是"偏转只在劣势局面被选"的选择偏差，而不是偏转真坏）。这正是
   *off-policy evaluation / counterfactual* 的核心难点，文献术语：*selection bias*、*confounded outcomes*。
3. **覆盖不足 → 未见过动作的 Q 是外推噪声**。离线数据里 10 个塔类零频率，它们的 ∂Q/∂a 是随机初始化残留（我们已标注）。
   这是离线 RL 的经典 *distribution shift / coverage* 问题：Q 网在没数据的动作上不可信，直接当先验会在这些类上
   输出噪声先验。对策：对低覆盖动作的 Q-prior 压低置信度（或退化为均匀/策略网先验）。
4. **MC 目标 vs TD 目标**。我们回归终局标签 = **MC 目标（无偏、高方差）**；DQN 用 TD（有偏、低方差，且 max 算子带来
   *overestimation*，Double DQN 修正）。我们**没用 max 算子训练**（对所有候选直接回归），所以**高估偏置较小**，
   但代价是方差高 + 反事实标签问题（第 2 点）。离线/离策略动作价值估计的坑文献里成体系，见
   Levine et al. (arXiv:2005.01643) 与 van Hasselt et al., *Double Q-learning*, arXiv:1509.06461。

> 一句话：AlphaZero 的 Q 是**搜索内生、on-policy、有 lookahead**；我们的 Q 是**网络外生、off-policy、
> 无 lookahead、且被选择偏差+覆盖不足污染**。当"先验"可用，当"真相"不行——混入时要给温度调度 + 低覆盖动作降权。

---

## §5 参考链接列表

1. [AlphaZero — Mastering Chess and Shogi by Self-Play…, Silver et al., 2018](https://arxiv.org/abs/1712.01815)
2. [AlphaGo Zero — Mastering the game of Go without human knowledge, Silver et al., 2017](https://arxiv.org/abs/1707.08674)
3. [MuZero — Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model, Schrittwieser et al., 2020](https://arxiv.org/abs/1911.08265)
4. [MuZero Reanalyze — Online and Offline RL by Planning with a Learned Model, Schrittwieser et al., 2021](https://arxiv.org/abs/2104.06294)
5. [Policy Improvement by Planning with Gumbel (Gumbel AlphaZero/MuZero), Danihelka et al., ICLR 2022](https://openreview.net/forum?id=bERaNdoegnO)
6. [Muesli: Combining Improvements in Policy Optimization, Hessel et al., 2021](https://arxiv.org/abs/2104.06159)
7. [Thinking Fast and Slow with Deep Learning and Tree Search (Expert Iteration), Anthony et al., 2017](https://arxiv.org/abs/1705.08439)
8. [Monte-Carlo Tree Search as Regularized Policy Optimization, Grill et al., ICML 2020](https://arxiv.org/abs/2007.12509)
9. [Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL, Haarnoja et al., 2018](https://arxiv.org/abs/1801.01290)
10. [Deterministic Policy Gradient Algorithms, Silver et al., 2014](https://arxiv.org/abs/1406.2665)
11. [Dueling Network Architectures for Deep RL, Wang et al., 2016](https://arxiv.org/abs/1511.06581)
12. [Deep RL with Double Q-learning, van Hasselt et al., 2016](https://arxiv.org/abs/1509.06461)
13. [Offline Reinforcement Learning: Tutorial, Review, and Perspectives, Levine et al., 2020](https://arxiv.org/abs/2005.01643)
14. [Deep Learning for Real-Time Atari Game Play Using Offline MCTS Planning, Guo et al., NIPS 2014](https://dl.acm.org/doi/10.5555/2969033.2969199)
15. [Multiagent Gumbel MuZero: Efficient Planning in Combinatorial Action Spaces, AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/view/29121)
16. [Combining Online and Offline Knowledge in UCT (RAVE), Gelly & Silver, ICML 2007](https://dl.acm.org/doi/10.1145/1273496.1273541)

---

## 附录：三句话回答（交付要求）

1. **AlphaZero/MuZero 里 Q 值怎么算、有没有独立 Q 网**：**没有独立 Q 网**。网络只输出策略先验 P(s,a) 和局面值 v(s)
   （MuZero 多一个 reward r），PUCT 里的 Q(s,a) 是搜索回传的统计量 `Q=W/N`（累计回报/访问次数），是 **on-policy、
   搜索内生、有 lookahead** 的动作价值；策略改进目标 `π∝N^{1/τ}` 本身也是这个 Q 排序的蒸馏。
2. **文献里 Q 网替代/补充策略网、值网的主流做法**：核心是 **"Q 值当动作先验/策略改进"**——① softmax/Boltzmann 化
   `π∝exp(Q/α)`（SAC）；② 用 Q 修策略 `π∝softmax(logits+σQ)`（Gumbel MuZero）；③ 策略网本就是"搜索 Q 的蒸馏"
   （ExIt）；④ Q-learning 与 MCTS 的统一（Muesli、MuZero Reanalyze、DQN+UCT）。dueling（V/A 分解）在 AlphaZero 里
   因"值网=V、搜索=A"天然已分，无标准"Dueling AlphaZero"变体。
3. **我们的做法最接近哪个方向、有没有现成术语**：最接近 **"动作价值先验 / Q-prior（value-based action prior）+
   离线 Monte-Carlo 动作价值回归"**，锚点是 **Gumbel MuZero + SAC + ExIt**；"回归终局标签 + 对所有候选算 ∂Q/∂a"
   的现成术语是 **off-policy/offline Q-estimation（MC 目标）+ deterministic policy gradient（∇_a Q）**，不是标准
   AlphaZero 的 on-policy 搜索 Q。
