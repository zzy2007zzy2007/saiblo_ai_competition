# 文献调研：cosh 及其它非 MSE 损失（2026-11-02）

> 目的：给 `docs/higher_order_loss_rare_class_20261102.md` 里"`cosh(误差)-1` 当高阶损失最好用"这个实测结论
> 找文献坐标 + 找坑。**一句话结论：`cosh-1` 当损失在文献里基本没人用；但它的两个邻居（log-cosh、focal loss）
> 都有大量文献，而且方向相反 / 机制互补。我们做的其实是"回归版的 focal + 无界权重"，工程上唯一的真坑是
> 无界梯度（cosh 是唯一梯度可以指数爆炸的损失）。**

检索方式：`web_search` + arXiv Atom API（`all:"cosh loss"` 命中 6 条、`all:"log-cosh"` 命中 20 条，
注意 arXiv 的 `all:` 只覆盖标题/摘要/comment，不覆盖正文），再 `web_fetch` 看摘要细节。

---

## 0. 三句话结论

1. **`cosh-1` 当损失：没有先例。** 文献里的 cosh 全是 `log(cosh)`（log-cosh，鲁棒回归损失，**尾部线性、
   降权大误差**），和我们的 `cosh-1`（**尾部指数、升权大误差**）方向完全相反；两者只共享"小误差≈x²/2"。
   `cosh-1` 在文献里只作为"log-cosh 那个式子里被套了一层 log 的原始量"出现，从没被直接当训练目标。
2. **focal loss 和我们做的事完全同源，只是作用在另一个轴上。** focal 是"基础损失 × 难度权重
   `(1-p_t)^γ`（有界，∈[0,1]）"，`cosh-1` 恰好可以写成"基础损失 L2 × 难度权重
   `w(e)=1+e²/12+e⁴/360+…`（**无界**）"——即"回归版 focal，权重取指数型"。而"用损失的高阶项/多项式展开
   自动做难样本挖掘"这件事已有正式文献：**PolyLoss**（把分类损失按多项式基展开、调系数），我们相当于在
   回归上做了同一件事（cosh 的泰勒展开 = 固定系数、全偶次幂）。
3. **工程坑只有一个但很硬：`cosh` 的梯度是 `sinh`，无上界。** MSE 梯度最多是误差的线性、L4 是三次，
   `cosh` 是**指数**。具体到本仓库：head 结尾是 `Softplus`（输出**无上界**）且 24 维 channel 全部进 loss，
   任一无关 channel 漂到 5 就是 `sinh(5)=74` 倍的梯度；fp32 下 `|c·d|≈89` 就 `inf`，**AMP/fp16 下 `≈11.4` 就 inf**。
   必须 clamp 残差 + 用 `2·sinh²(d/2)` 而不是 `cosh(d)-1`（小数误差的相消误差）。

---

## 1. cosh-1 vs log-cosh：同名不同命，方向相反

### 1.1 定义与渐近行为

| | `cosh-1`（我们用的） | `log-cosh`（文献里的） |
|---|---|---|
| 形式 | `cosh(x)-1` | `log(cosh(x))` |
| 泰勒（小误差） | `x²/2 + x⁴/24 + x⁶/720 + …` | `x²/2 - x⁴/12 + x⁶/45 - …` |
| 小误差 | ≈ `x²/2`（同 MSE） | ≈ `x²/2`（同 MSE） |
| 大误差渐近 | `≈ e^{|x|}/2`（**指数**） | `≈ |x| - log 2`（**线性**，就是 L1 减个常数） |
| 影响函数 ψ(x)=L'(x) | `sinh(x)` —— **无界，指数增长** | `tanh(x)` —— **有界（≤1）** |
| 对离群点 | **放大**（越错越狠） | **压制**（错到一定程度梯度就饱和） |
| 隐含噪声分布 | `p(x) ∝ e^{-cosh x}`（超轻尾，见 §4.3） | `p(x) ∝ 1/cosh(x)`（= 双曲正割分布，重尾） |
| 用途 | 难样本挖掘 / 稀有类（我们） | 鲁棒回归（离群点、标注噪声） |

**为什么两者会搞混**：小误差段都是 `x²/2`，且都带 "cosh" 字样；很多博客/代码把 log-cosh 简写成 "cosh loss"。
但一阶导数 `sinh` vs `tanh` 是本质区别：`tanh` 在 `|x|>3` 之后基本是常数 1 —— 大误差的梯度**不再增长**（这就是
"鲁棒"），而 `sinh` 在 `|x|>3` 之后指数增长（这就是"anti-robust"，**主动追着大误差打**）。

数值对照（`D:\anaconda3\python` 算的）：

| 误差 e | `e²/2` | `e⁴` | `cosh(e)-1` | `log cosh(e)` | `|e|` |
|---|---|---|---|---|---|
| 0.1 | 0.0050 | 0.0001 | 0.0050 | 0.0050 | 0.10 |
| 0.5 | 0.1250 | 0.0625 | 0.1276 | 0.1201 | 0.50 |
| 1.0 | 0.5000 | 1.0000 | 0.5431 | 0.4338 | 1.00 |
| 2.0 | 2.0000 | 16.0000 | 2.7622 | 1.3250 | 2.00 |
| 5.0 | 12.5000 | 625.0000 | 73.2099 | 4.3069 | 5.00 |

读法：`cosh-1` 在 e=5 时是 MSE 的 5.9 倍、log-cosh 的 17 倍；而在 |x|≲1 时它和 MSE 只差 8.6%。
**→ cosh-1 的"高阶性"几乎全部来自误差 >1 的尾巴，这一点对 §5.5 的实验复现至关重要。**

### 1.2 文献里真的没有 cosh-1 吗

arXiv 标题/摘要级检索 `all:"cosh loss"` 只有 6 条，逐条看**全部是 log-cosh**：

- Saleh & Saleh, *Statistical Properties of the log-cosh Loss Function Used in Machine Learning*（唯一一篇专门
  分析这个损失的统计论文，2022/2024）：给出 log-cosh 对应的"cosh 分布"，与 Cauchy 对比，讨论 MLE 的渐近偏差、
  Fisher 信息，以及 log-cosh 版分位数回归。**注意它的"cosh distribution"是 `1/cosh` 那个重尾分布，和我们的
  `e^{-cosh}` 不是一回事。** <https://arxiv.org/abs/2208.04564>
- Jadon, *A survey of loss functions for semantic segmentation*（2020）：提出 **log-cosh Dice loss**，用于分割。
  <https://arxiv.org/abs/2006.14822>
- Kouni（2025）：log-cosh "**同时具有线性和二次行为**"（原文），用来让 loss landscape 更平滑。即：**线性的尾巴**
  是卖点。 <https://arxiv.org/abs/2502.01854>
- Jeendgar et al., *LogGENE*（2022）：log-cosh 作为不可导的 check loss（分位数回归）的光滑替代。即：**逼近 L1**。
  <https://arxiv.org/abs/2206.09333>
- Noel et al.（2023 / 2026）：提出 Square-Root Loss、Smooth MAE，比 Huber、log-cosh **更接近绝对误差**
  （= 更鲁棒），是"鲁棒方向"继续往前走的代表作。<https://arxiv.org/abs/2303.09935>、<https://arxiv.org/abs/2606.22068>
- Chen & Chen, *Log Hyperbolic Cosine Loss Improves Variational Auto-Encoder*（VAE 重建损失换 log-cosh）。
  <https://www.semanticscholar.org/paper/Log-Hyperbolic-Cosine-Loss-Improves-Variational-Chen-Chen/9b7e6a0ae37c5859dbfe47454bd69cc44ec9f00f>

**结论：整个"cosh 类损失"的文献传统，唯一目的一直是"让大误差的惩罚增长得比二次慢"。**
我们反过来用（"增长得比任何多项式都快"），在这个传统里是**空位**。这是"新想法"也可能是"没人踩过的坑"——
两者都得防（见 §5）。

### 1.3 所以我们的贡献应该怎么表述

不要写"提出了 cosh 损失"（容易和 log-cosh 撞车、审稿人/队友都会误读），建议写成：

> "在 1% 稀有类的 0/1 回归上，我们使用**超二次（superquadratic）、无界影响函数**的 `cosh(c·e)-1` 作为
> 难样本加权损失；它等价于对 L2 乘一个**误差自适应的权重** `w(e)=1+(ce)²/12+…`，且该权重随误差指数增长，
> 与 focal loss 的 `(1-p_t)^γ`（有界）方向一致但强度无上界。"

---

## 2. focal loss / 难样本挖掘 和我们 cosh 的关系

### 2.1 focal loss 在做什么

Lin et al., *Focal Loss for Dense Object Detection*（ICCV 2017，RetinaNet）：`FL = -α_t (1-p_t)^γ log(p_t)`，
γ=2。动机原文就是"**down-weights the loss assigned to well-classified examples**...focuses training on a
sparse set of hard examples and prevents the vast number of easy negatives from overwhelming the detector"。
<https://arxiv.org/abs/1708.02002>

**这和我们的动机逐字对应**（`docs/higher_order_loss_rare_class_20261102.md` §2：99% 的易样本梯度主导）。
区别只有"加权的形式"：

| | 加权对象 | 形式 | 范围 | 需要什么 |
|---|---|---|---|---|
| focal loss | `log(p_t)`（分类 NLL） | `(1-p_t)^γ` 乘性 | **有界 [0,1]** | 需要概率 `p_t`（softmax/sigmoid 输出） |
| cosh-1 | `e²/2`（回归 L2） | `w(e)=2(cosh(ce)-1)/(ce)²` 乘性 | **[1, ∞)，指数增长** | 只需要残差 `e`（连续目标、软标签都行） |

也就是说：**`cosh-1 = L2 × w(e)`，`w(e) = 1 + (ce)²/12 + (ce)⁴/360 + …`**。
focal 是"把易样本的权重往下压到 0"，cosh 是"把难样本的权重往上抬到无穷"——在只有两类样本时这是同一件事的
两种归一化，但当**难样本占比 1%** 时，"抬上去"比"压下去"更不容易把有效样本数压没（focal 的 γ 大了会把
信息量一起压掉）。这可以解释我们在 1% 稀有类上 cosh 比 focal 好用。

另外一个真实差别：**focal 只对分类（有 `p_t`）成立**。我们是"回归到 0/1 的多重集（24 类共存的 soft multisets）"，
没有可用的 `p_t` 归一化，所以 focal 形式**根本写不出来**；而 cosh 只依赖残差，天然适配。

### 2.2 难样本挖掘的其它标准做法（同一族）

- **OHEM**（Shrivastava et al., CVPR 2016）：直接按 loss 排序取 top-k 反传——最粗暴的"硬挖掘"，
  和 cosh 的"连续版硬挖掘"是离散/连续的两个极端。
  <https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html>
- **GHM**（Li, Liu, Wang, AAAI 2019）：把"难易不均"形式化为**梯度密度**，按梯度模长分桶做**归一化加权**，
  提出 GHM-C / GHM-R。它的洞见正好补上我们的短板：**"难样本"和"离群点"在梯度模长上无法区分，GHM 是
  "易样本大幅降权、离群点轻微降权"**（原文：very easy examples largely down-weighted and the outliers
  slightly down-weighted）。这正是我们该抄的防御手段（§5.4）。
  <https://arxiv.org/abs/1811.05181>
- **Class-Balanced Loss**（Cui et al., CVPR 2019）：按"有效样本数" `(1-β^n)/(1-β)` 重加权——注意这条轴是
  **按类别重加权**，不是按难度；我们的 `docs/...rare_class_20261102.md` §4.1 已经实测过（反频率加权把
  argmax 打到 26.5%）。**类别加权和难度加权是两个正交的旋钮。**
  <https://openaccess.thecvf.com/content_CVPR_2019/html/Cui_Class-Balanced_Loss_Based_on_Effective_Number_of_Samples_CVPR_2019_paper.html>

### 2.3 "用损失曲率/高阶项自动做难样本挖掘"有没有文献 —— 有，**PolyLoss**

Leng et al., *PolyLoss: A Polynomial Expansion Perspective of Classification Loss Functions*（ICLR 2022）：
把损失看成多项式基的线性组合，`PolyLoss = CE + Σ_j ε_j (1-p_t)^{j+1}`，**CE 和 focal 都是它的特例**；
只加一个超参（Poly-1）就在 2D 分类、检测、分割上超过 CE 和 focal。原文动机就是"用泰勒展开来设计损失"。
<https://arxiv.org/abs/2204.12511>

**这是离我们最近的一篇**：PolyLoss 说"分类损失按多项式展开、系数可调"；我们说"回归 MSE 按偶次幂展开、
系数由 cosh 固定"。差别在于：

- PolyLoss 的基是 `(1-p_t)^k`（在 [0,1] 内，**天然有界**），我们的基是 `e^{2k}`（无界）；
- PolyLoss 显式留了可调系数 ε，我们靠 cosh 把所有偶次幂系数**锁死**成 `1/(2k)!`（这正是我们说"免调参"的
  来源，但代价是没有"只想要一点点四阶"这种中间挡位——c 只能整体缩放）。

所以正确的表述是：**我们把 PolyLoss 的"多项式展开视角"从分类搬到了回归/稀有类，并用 cosh 给出了一组
不需要调系数、且增长最快的系数（指数增长）。**

> 旁证：我们没有找到"**仅用损失函数的曲率/高阶项自动做难样本挖掘**"的独立文献线索。文献走的是
> 三条路：(a) 显式重加权（focal/GHM/OHEM/类别加权），(b) 多项式展开调系数（PolyLoss），
> (c) 直接在样本分布上做尾部风险（CVaR/superquantile，见 §4.4）。"曲率自动成为难度信号"这件事，
> 是这三条的**推论**而不是独立流派——写论文时不要把功劳说成"提出了新范式"。

---

## 3. Lp（p>2）/ 高阶损失文献：统计学里很老，深度学习里很空

### 3.1 统计学：Lp 家族是"按尾部激进程度排序"的标准一参族

- 经典结论：`L1` 稳健（中位数/最小绝对偏差），`L2` 在高斯噪声下最优但**对离群点敏感**，`p→∞` 时
  Lp 拟合趋于 **Chebyshev / minimax（最小最大）** —— 即**整个拟合被最大的那一个残差支配**。
  所以 `p>2` 在统计里不是"更准"，而是"**刻意把拟合拉到最坏样本上**"（≈ 我们的 L∞ 警告）。
  NIST Dataplot 的 `FIT POWER` 手册页就直接把 Lp 拟合与 p=1/p=2/大 p 的行为并列说明：
  <https://itl.nist.gov/div898/software/dataplot/refman1/ch5/fit_powe.pdf>
- 影响函数/崩溃点是这套排序的正式语言（见 §4.2）：`Lp`（p>1）的影响函数 `∝ |r|^{p-1} sign(r)`
  **无界**，且 p 越大增长越快；破点（breakdown point）为 0。Berkeley 的稳健统计讲义：
  <https://www.stat.berkeley.edu/~stark/Teach/S240/Notes/ch9.pdf>
- **但注意反向的事实：`p<2`（p→1）那一侧才是文献主流**（Huber、log-cosh、Cauchy、Tukey、Barron 全在那一侧）。
  `p>2` 在统计学里主要是"Lp 估计的 p 该怎么选"这类方法论研究（例如 *The linear regression model: Lp norm
  estimation and the choice of p*），不是用来做稀有类检测的。

### 3.2 深度学习：没有找到"Lp(p>2) 用于类别不平衡/稀有类"的系统研究

搜下来**没有**发现把 `|y-ŷ|^p, p>2` 系统用于 class imbalance / rare class 的论文。最接近的四条线：

1. **难样本挖掘损失**（§2）：focal/GHM/OHEM —— 同样效果，但走乘性权重，不碰幂次。
2. **多项式展开损失**：PolyLoss（§2.3）。这是"系数可调的高阶项"的正式版本。
3. **不平衡回归**：`Delving into Deep Imbalanced Regression`（Yang et al., ICML 2021）指出连续目标的不平衡
   是独立问题，提出 label/feature distribution smoothing，**基线损失用的是 L1 而不是 MSE**，并给了
   逐 bin 的误差分析；<https://arxiv.org/abs/2102.09554>。它的结论"不平衡时 L1 比 L2 好"和我们的
   "L2 塌缩"是同一现象的两面（我们的稀有类误差大且少，L1 只给常数梯度，所以"不塌"但也"抬不高"）。
4. **尾部风险目标（CVaR / superquantile）**：这是"显式只优化最坏那部分残差"的最正式框架
   （Rockafellar & Royset 的 superquantile regression、Gotoh & Konno 的 CVaR norm）。
   它和 `p>2` 是"升权大误差"的两种正规化路线：CVaR 按**分位数**升权（只关心最坏 α 比例），
   高阶 Lp / cosh 按**残差大小**升权（连续的、处处可导）。工程上 CVaR 更可控（有明确的"最坏 α 比例"语义），
   但要写非光滑的 min-max 或采样近似；cosh 一行代码，代价是无界。

**对我们的意义**：`Lp(p>2)` 这条路"没有前人系统踩过"，所以 §4.1 那张表（L2/L4/L2+λL4/cosh 全测）
本身是有价值的实测；但也意味着**没有现成的调参经验可抄**，`p`/`c`/`λ` 只能自己扫（我们已经扫了）。
反过来说，写文档时**别把"L4 有效"当成已知结论引用**——我们能引用的只有 focal/GHM/PolyLoss 的机制类比。

---

## 4. 鲁棒 vs 敏感：术语怎么分

### 4.1 两个正交的轴（这是最容易混的地方）

| 轴 | 一端 | 另一端 | 我们的位置 |
|---|---|---|---|
| **A. 单样本损失的形状**（大残差时惩罚增长多快） | 鲁棒 / 降权：`L1`、Huber、Cauchy、Tukey、log-cosh、Barron(α<2) | **敏感 / 升权：`Lp(p>2)`、`cosh-1`、`L∞`、指数损失** | **敏感端** |
| **B. 样本怎么聚合**（哪些样本的损失说了算） | 平均（ERM，`1/N Σ`） | **尾部 / 风险敏感：CVaR、superquantile、OHEM（top-k）** | 介于中间（我们是"连续加权"） |

**我们同时站在 A 的敏感端 + B 的偏尾部端**，所以"稀有类（样本少 + 残差大）"被双重放大——这正是
`docs/...rare_class` §4.1 里"真最高但假也抬高、分离比不一定最好"的结构性原因。

### 4.2 鲁棒统计的正式术语（可以直接抄进文档/论文）

- **影响函数 influence function** `ψ(r) = L'(r)`：一个残差为 `r` 的污染点对估计量的影响。
  - `L1`: `sign(r)`（有界）；**`log-cosh`: `tanh(r)`（有界，→±1）**；Huber: `clip(r, ±δ)`（有界）；
    Cauchy: `2r/(1+r²)`（先增后**回落**）；Tukey biweight: 超过 c 直接 **=0**（"硬 redescending"）。
  - `L2`: `r`（无界线性）；`L4`: `4r³`；**`cosh-1`: `sinh(r)`（无界、指数）**。
- **redescending M-estimator**：影响函数在远处回落到 0 的估计量（Cauchy/Tukey/Welsch）。这是"鲁棒"最强的
  一档术语；**我们的 loss 是它的严格反面**。
- **breakdown point**：能容忍的污染比例。`L2`/`Lp` 都是 0（一个无穷大离群点就能毁掉解）；`L1` 是 1/2。
- **bounded vs unbounded influence**：一句"unbounded influence function"就把我们的损失定性了，比"高阶损失"精确。

### 4.3 用"隐含噪声模型"给损失排个序（最简洁的统一视角）

任何损失都可以看成某个噪声分布的负对数似然 `L(r) = -log p(r)`：

| 损失 | 隐含 `p(r)` | 尾部 | 名字 |
|---|---|---|---|
| `-log p` of Laplace | `e^{-|r|}` | 指数尾（重） | **L1**，最鲁棒 |
| Student-t / Cauchy | 多项式尾 | 重 | Cauchy、Geman-McClure、Barron(α≤0) |
| Gaussian | `e^{-r²/2}` | 高斯尾 | **L2 / MSE**，标准 |
| **`exp(-cosh r)`** | **`exp(-cosh r)`，超轻尾** | **比任何高斯幂都快** | **`cosh-1` / 我们** |

最后一行可以严格化：`∫ e^{-cosh x} dx = 2K₀(1) ≈ 0.842`（`K₀` 是第二类修正 Bessel 函数；我用 numpy 数值积分
核对过，0.842048876 = 2·K₀(1)），所以 `p(x) = e^{-(cosh x - 1)} / 2.289` 是一个**合法概率密度**。
它的物理含义很直白：**"这个模型坚信误差绝不可能大"，于是任何大误差都按指数级概率惩罚。**
这正是"稀有类大误差必须被立刻纠正"的贝叶斯版本——也是它为什么会过拟合标注噪声的根（真实数据里就是有
大误差的合法样本）。

> 一句话术语：**`cosh-1` 是"轻尾/超高斯噪声假设下的 NLL"，是 log-cosh 的镜像。** 业内没有专门名词，
> 最接近的表述是 *superquadratic / anti-robust / outlier-seeking loss*，或 *hard-example-emphasizing
> (risk-averse on residuals) loss*。Barron 的 α 参数族（α=2 为 L2，α≤0 为 Cauchy/Geman-McClure/Welsch）
> **故意只做到 α=2 为止**——因为再往激进方向走就不再是"鲁棒损失"了。
> <https://arxiv.org/abs/1701.03077>

### 4.4 一个必须澄清的术语陷阱

`CVaR`/`superquantile` 在金融里叫"**风险厌恶**（risk-averse）"，但它同时**升权大损失**——和"鲁棒损失降权大损失"
看起来相反。原因：鲁棒统计假设"大残差 = 数据脏，别听它的"；风险敏感优化假设"大残差 = 真实的坏情况，必须管"。
**同一个"大误差"，两种世界观。** 我们的 cosh 属于后一种世界观的极端版本（连"比例"都不限制，所有大误差都管）。

---

## 5. 工程注意事项（结合本仓库代码）

### 5.1 数值稳定：不要写 `cosh(d)-1`

`cosh(d)-1` 在小 `d` 处是 `1+ε` 减 `1`，`float32` 下 `|d|<1e-4` 时相对误差会掉到 ~1e-4 量级。用代数等价式：

```
cosh(d) - 1 = 2 * sinh(d/2)**2          # 全部精度都在，且不会先算出 1
```

（推论：`log(cosh(d)-1)` 也不能直接写，同样用 `2*sinh(d/2)**2` 再取 log。）

### 5.2 溢出与梯度爆炸（**本仓库当前的真实风险**）

- `cosh(x)` 在 fp32 下 `|x|≈89` 溢出成 `inf`（`cosh(89)≈2e38`）；**fp16/AMP 下 `|x|≈11.4` 就溢出**（max 65504）。
  梯度 `sinh(x)` 同量级。→ 混合精度下 `c·d>11` 就直接 NaN。
- 本仓库 `code/my_ai/az_intent/pmulti_net.py:206` / `:217` 用的是**裸 `torch.cosh`**，`p_head` 结尾是
  `nn.Softplus()`（`pmulti_net.py:50`）——**输出非负但无上界**。所以：
  - `lightning_only` 分支（`:204`）残差 `d` 可以 >1（输出漂到 3 就是 `d=3`，`sinh(3)=10`）；
  - 全 24 类分支（`:215`）的 `d = out - vv` 是 **24 维全通道**，那 23 个目标为 0 的 channel 输出是
    **完全不受约束的 softplus**，任何一个漂到 5，`sinh(5)=74`，且它对 loss 的贡献和闪电通道同级。
    这很可能是 §4.1 里"假也被抬高 0.147"的一部分机制（不是稀有类信号，而是无关通道的大残差被打了一顿）。
- **建议改法（三选一，按代价排序）**：
  1. `d = d.clamp(-D, D)`（D≈2/c）——最省事，等价于"Huber 化 cosh"，代价是变成非光滑但**有界影响函数**；
  2. 只对"有监督的 channel"算 cosh（用 mask），或对 24 维残差先做 `mean`/`sum` 归一化；
  3. 换 `softplus` 为 `sigmoid`（输出 ∈[0,1]，残差 ∈[-1,1]，`cosh` 完全安全）——但会改变任务语义（多重集
     本来允许 >1）。
- 训练时开 `torch.autograd.set_detect_anomaly` 或直接监控 `loss.isnan()`，并记录每 epoch 的
  `|d|` 分位数（`d.abs().quantile([0.5,0.99,1.0])`）。**只看 loss 值看不出爆炸**——`cosh` 会把一个样本
  的爆点平均掉，但梯度不会。

### 5.3 `c` 是什么：它是 1/误差尺度的"温度"，不是"阶数"

`cosh(c·d)` 里的 `c` 把误差换算成"多少个典型误差"。我们的任务里目标 ∈{0,1}、`|d|≲1`，所以：

- **等效阶数** `p_eff(e) = d log ψ / d log e = (ce)·coth(ce)`（L2 恒为 1，L4 恒为 3，cosh 会**随误差增长**）：

| e | L2 | L4 | cosh c=1: w(e) / p_eff | c=2 | c=3 |
|---|---|---|---|---|---|
| 0.10 | 1 | 3 | 1.002 / 1.003 | 1.007 / 1.013 | 1.015 / 1.030 |
| 0.50 | 1 | 3 | 1.042 / 1.082 | 1.175 / 1.313 | 1.420 / 1.657 |
| 0.66 | 1 | 3 | 1.074 / 1.141 | 1.317 / 1.523 | 1.794 / 2.057 |
| 1.00 | 1 | 3 | 1.175 / 1.313 | 1.813 / 2.075 | 3.339 / 3.015 |
| 3.00 | 1 | 3 | 3.339 / 3.015 | 33.6 / 6.0 | 450 / 9.0 |

（`w(e) = sinh(ce)/(ce)` 是相对 L2 的**梯度放大倍数**；`p_eff` 是等效幂次。用 numpy 算的。）

**这张表解释了我们实测的单调趋势**：`|d|≤1` 时 `cosh(c=1)` 的 `p_eff` 只在 1.00→1.31 之间——它就是一个
"**带一点点头部加权的大号 L2**"；`c=2,3` 把 `p_eff` 推到 2~3，才开始像 L4（更激进 → 真升高、假也升高、分离下降）。
**"c=1 最温和所以分离最好"不是巧合，是 `p_eff` 被误差量程卡住了。**

推论：**`c` 的含义依赖误差量程**。如果把目标改成"预测 0~100 的价值"，同样 `c=1` 会让 `p_eff` 直接飙到 100 量级
→ 训练必然炸。**正确用法是 `c ≈ 1/σ_err`（σ_err 用训练早期或 L2 基线的残差 RMS 估），别把 `c` 当"超参"扫。**

### 5.4 对标签噪声：cosh 是"最不抗噪"的一档

- 一个标错的样本，在 MSE 下是"一个中等梯度的点"，在 cosh 下是"**指数级独占梯度**的点"。理论上有硬结论：
  **任何凸的、增长足够快的潜在损失（potential），都能被随机分类噪声打败**（Long & Servedio,
  *Random Classification Noise Defeats All Convex Potential Boosters*, Machine Learning 2010）——指数损失
  是这条定理最经典的受害者；非凸/redescending 损失（如 RBoost）正是为了对抗它而提出的
  <https://ieeexplore.ieee.org/document/7273923>。
- **代价不对称**：`cosh-1` 把"标注噪声"和"稀有类真实大误差"当成同一件事（都是大残差）。这在 1% 稀有类上
  是致命的——两者都少、都是大残差。
- **工程折中**：GHM 的做法（按梯度密度分桶、离群点轻微降权）可以直接套：对残差大的样本查一个"是否孤立"
  的密度因子，再乘上去。或者最简单的 `clamp`（§5.2），clamp 之后的影响函数有界，等价于 Huber 化的 cosh
  ——**"难样本挖掘"与"抗噪"的旋钮就是 clamp 的位置 D**。

### 5.5 一个必须做的验证（否则"cosh 最好"这个结论站不住）

按 §5.3 的表，在我们的误差量程里 `cosh(c=1)` 相对 L2 的梯度放大**最多只有 17.5%**，loss 值最多差 8.6%
（e=1 时 0.543 vs 0.500）。但实测分离比从 1.5× 跳到 2.6×。**这么小的损失形状改动配这么大的效果差异，
必须先排除三种解释**：

1. **早期训练的大残差**：softplus 输出初期可能 >1（甚至 >3），此时 `cosh` 与 L2 差一个数量级——"效应全在
   前几个 epoch 的尾部事件"。**验证**：记录每 epoch 的 `d.abs()` 的 max/99 分位，看有没有 >1。
2. **24 通道的无关通道被当成难样本**（§5.2）：如果是这个机制，那"cosh 好"其实是"cosh 顺手正则化了无关通道"，
   与稀有类挖掘无关。**验证**：只对闪电通道 + 出现的类做 cosh（mask 版），看分离比是否还在。
3. **种子方差**：单 seed 的 1.5×→2.6× 完全可能是噪声（`docs/higher_order_loss` 里没有 seed 重复）。
   **验证**：3~5 个 seed 跑 L2 / cosh(c=1)，报均值±标准差；同时补一个"**匹配 p_eff 的对照**"——
   即 `L2 × w(e)` 用固定权重（如对 e>0.5 的样本乘 1.2），看是否等价于 cosh。

**建议的下一步实验（最省算力）**：`L2 + clamp(cosh(c·d)-1 的导数)` 的对照 + 3 seed 的 L2/cosh(c=1)
+ 残差分位数日志。这比再扫 `c=1.5/2.5` 有价值得多。

### 5.6 小抄：如果换到别的任务

- 目标有界（概率/0-1）→ 安全，`c=1~2`，`d` 自动 ≤1。
- 目标无界（价值、深度、时长）→ **先标准化到 ~O(1)**，`c ≈ 1/σ`，或者干脆 clamp。
- 多输出/多通道 → 先 mask 或按通道归一化，否则无关通道的大残差会吃掉所有梯度。
- 用 AMP → 直接把 `c·d` clamp 到 ±8 以内（fp16 的 `cosh` 上限约 11.4）。
- 有标签噪声/离群点 → 不要裸用；clamp 或 GHM 密度加权。
- 想复现性好 → 别吹"免调参"：`c` 就是"误差尺度的倒数"，换数据集必须重定。

---

## 参考链接（按主题）

**log-cosh（鲁棒方向，我们的镜像）**
- Saleh & Saleh, *Statistical Properties of the log-cosh Loss Function*：<https://arxiv.org/abs/2208.04564>
- Jadon, *A survey of loss functions for semantic segmentation*（log-cosh Dice）：<https://arxiv.org/abs/2006.14822>
- Kouni, *How to warm-start your unfolding network*（log-cosh 的"线性+二次"双行为）：<https://arxiv.org/abs/2502.01854>
- Jeendgar et al., *LogGENE*（log-cosh ≈ 光滑 check loss）：<https://arxiv.org/abs/2206.09333>
- Chen & Chen, *Log Hyperbolic Cosine Loss Improves VAE*：<https://www.semanticscholar.org/paper/Log-Hyperbolic-Cosine-Loss-Improves-Variational-Chen-Chen/9b7e6a0ae37c5859dbfe47454bd69cc44ec9f00f>
- Noel et al., *Alternate Loss Functions...*（比 log-cosh 更鲁棒的 SMAE/SRL）：<https://arxiv.org/abs/2303.09935>

**难样本挖掘 / focal / 加权**
- Lin et al., *Focal Loss for Dense Object Detection*：<https://arxiv.org/abs/1708.02002>
- Li, Liu, Wang, *Gradient Harmonized Single-stage Detector*（GHM）：<https://arxiv.org/abs/1811.05181>
- Shrivastava et al., *OHEM*：<https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html>
- Cui et al., *Class-Balanced Loss*：<https://openaccess.thecvf.com/content_CVPR_2019/html/Cui_Class-Balanced_Loss_Based_on_Effective_Number_of_Samples_CVPR_2019_paper.html>
- Leng et al., *PolyLoss*（多项式展开视角，最近的一篇）：<https://arxiv.org/abs/2204.12511>

**鲁棒损失家族 / 影响函数**
- Barron, *A General and Adaptive Robust Loss Function*（α 族，α≤2 为止）：<https://arxiv.org/abs/1701.03077>
- Berkeley 稳健统计讲义（影响函数、breakdown point）：<https://www.stat.berkeley.edu/~stark/Teach/S240/Notes/ch9.pdf>
- RBoost（非凸损失抗标签噪声）：<https://ieeexplore.ieee.org/document/7273923>

**Lp / 尾部风险 / 不平衡回归**
- NIST Dataplot, *FIT POWER*（Lp 拟合，p→∞ 即 minimax）：<https://itl.nist.gov/div898/software/dataplot/refman1/ch5/fit_powe.pdf>
- Yang et al., *Delving into Deep Imbalanced Regression*：<https://arxiv.org/abs/2102.09554>
