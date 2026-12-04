# 纯 PPO 无搜索（独立位置网）对 rule_v4：softmax / top-1 各 64 局

2026-12-04。**计划（先写再动手）**：
1. 给 `code/test_match/eval_ppo_v3_vs_rv4.py` 加"位置层"四路开关（pos/build/light/upgrade/downgrade）+ `--posnet` + `--rng-mode`，
   与 `eval_ppo_v3_vs_ppo.py` 的 `set_pos_source_override` 同一套机制；**纯网络决策，无 flat rollout / 无 UCB / 无叶值**。
2. 先 2 局冒烟（1 seed × 2 座位），确认 rule_v4 能正常起局、A 侧每步合法、位置网真的接管。
3. 批 1 = masked softmax 采样、批 2 = top-1（argmax），各 64 局（32 seed × 2 座位，seed 8300000–8300031）。
4. 对照批 = **M48 现役配置**（`az_bridge_ai_ppo_e3.py`：E3 类网 top-1 + s1hp 位置 + flat rollout 搜索）打同一批 seed 64 局。
5. 出两张表 + 与 `position_vs_s1hp_20261128`（同 seed 同口径）和 M48 的差值，写结论。

## 0. 命名先钉死（本仓库的历史坑）

`rule_v4` 与「亚军」在**本仓库是两个不同的对手**（`docs/find_pin_search_config_20261119.md` §0 第 3 条）：

| 名字 | 实体 | 说明 |
|---|---|---|
| **rule_v4**（本文 B 臂） | `其他版本ai/rule_v4/main.py`（= `code/test_match/rv4_pkg/main.py`，七个文件 SHA256 逐一相同） | 作者的参赛 AI（16/50）；仓库里全部「vs rule_v4」数字都是打它 |
| 亚军 | `其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/build/ai_cpp_lure_v4.exe` | C++ 本体，明显更强（同配置历史 0–27%，`find_pin_search_config_20261119.md` §0） |

本文按任务书的 "rule_v4" 取 B = **rule_v4**（`其他版本ai/rule_v4`）。M48 历史那次 8/16 是打**亚军本体**，
两者不可混读。这批批次全部打同一个 rule_v4、同一批 seed，所以内部可比。

## 1. A 配置（被测试臂）：纯 PPO，无搜索

| 项 | 值 |
|---|---|
| 动作类网 | `checkpoints/ppo_e3_s1hp_mlp_iter0150.pt`（= M48 的 E3/iter150 类网，scope=head, λ=0.1） |
| 位置网 | `checkpoints/ppo_position_e3_iter0150.pt`（独立 PPO 位置网，`format=ppo_independent_position/1`，55,128 参数；= `training_history/ppo_position_e3_150iter_20261128/iter0150.pt`） |
| 位置覆盖 | 动作类 **0–20 全部**走位置网 `action_map[cls]` 在合法落点上 argmax；类 21–23 无位置，回落 catalog |
| 类选择 | 批 1 `--policy-mode sample`（masked softmax 采样）；批 2 `--policy-mode argmax`（top-1） |
| 搜索 | **无**：没有 flat rollout、没有 UCB、没有叶值网、没有候选重排（`step_decision` 直接落 op） |
| 引擎 | `GameStateFacade`（C++ pybind；`engine=cpp_native`），建局 + 每回合前 `assert_cpp_engine` |
| 其它 | `rng-mode=actor`（采样流按座位播种），512 回合上限，每 seed 两座位，seed 8300000–8300031 |

**相关 env（逐字，也是 `training_history/runs/*/cmd.txt` 里记的）**：
```
AZAI_PPO_V3_POSNET_CLASSES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20
AZAI_PPO_V3_POS_SOURCE=catalog        # 只为了不让 `_install_pos_fns` 崩；真正的位置来源由 POS_CFG 覆盖
AZAI_PPO_V3_POSNET_CKPT=<repo>/checkpoints/ppo_position_e3_iter0150.pt
```
运行时的开关打印（两批都逐字打在同一位置）：
```
policy-mode=sample|argmax  rng-mode=actor  max-rounds=512
pos: main=posnet build=posnet light=posnet upgrade=posnet downgrade=posnet cat_tie=None ban_down_build=None
posnet ckpt=checkpoints/ppo_position_e3_iter0150.pt  classes=0..20
位置网调用 = 16518（softmax） / 16226（top-1）次   ← >0 才算位置网真的接管了（否则是静默回落）
```

## 2. B 配置（对手）：rule_v4

- in-process：`code/test_match/rv4_pkg/ai.py: AI(seed)`（与 `其他版本ai/rule_v4/ai.py` 逐字节相同）
- ladder/协议：`其他版本ai/rule_v4/main.py`
- 确定性；实测每决策约 40–150 ms。

## 3. 命令

```bash
# 批 1 / 批 2（A 臂）；批 2 只把 --policy-mode 换成 argmax
D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/eval_ppo_v3_vs_rv4.py \
  --ckpt checkpoints/ppo_e3_s1hp_mlp_iter0150.pt \
  --pos-source posnet --pos-build posnet --pos-light posnet --pos-upgrade posnet --pos-downgrade posnet \
  --posnet checkpoints/ppo_position_e3_iter0150.pt --posnet-classes 0,1,...,20 \
  --policy-mode sample --games 32 --seed0 8300000 --workers 8 --max-rounds 512 --rng-mode actor \
  --json match_results/posnet_vs_ru4_20261204/posnet_vs_ru4_softmax_64_20261204.json
# 对照批（M48 现役，协议桥 + ladder）；同一批 seed
D:/anaconda3/envs/pytorch-gpu/python.exe -u _tmp_ladder.py --tag=M48_E3TOP1_VS_RU4_64 --jobs=4 \
  --ai0=code/test_match/az_bridge_ai_ppo_e3.py \
  --ai1=D:/2026智能体大赛_新2_distill/其他版本ai/rule_v4/main.py --retry-invalid=1 \
  8300000 8300000r ... 8300031 8300031r
```
三批都走 `code/run_logged.sh` 的等价包装（本机 `bash` 只有 WSL 壳且脚本是 CRLF ⇒ 用同产物的
`code/run_logged.ps1`，并把 `$Repo` 钉到本 worktree）。日志：`training_history/runs/20261204_*`。

## 4. 结果

### 表 1 — A（纯 PPO + 独立位置网）对 rule_v4，每批 32 seed × 两座位 = 64 局

| 双方类选法 | A 胜 | Δhp(A−rule_v4) ± se | 局长均值 / 中位数 | A HOLD / rule_v4 HOLD | 终局 / 非法 |
|---|---:|---:|---:|---:|---:|
| masked softmax 采样 | **25/64 = 39.1%**（Wilson 95% CI 28.1%–51.3%） | **−3.83 ± 1.48** | 385.0 / 394.5（254–455） | 33.0% / 86.8% | 64/64 / 0 |
| top-1（argmax） | **31/64 = 48.4%**（Wilson 95% CI 36.6%–60.4%） | **−2.47 ± 1.25** | 393.9 / 393.0（275–478） | 35.6% / 87.0% | 64/64 / 0 |

座位：softmax 批 P0 10/32、P1 15/32；top-1 批 P0 19/32、P1 12/32。
配对（每 seed 两局）：softmax A 两局全胜 2 seed / 各胜一局 21 / B 两局全胜 9；top-1 为 7 / 17 / 8。
A 侧实际出招构成（softmax）：HOLD 33.0%、建塔 31.9%、拆塔 31.7%、闪电 2.6%，其余升级类 <1%。
两批都**逐局可复现**：把 `rule_v4` 侧 HOLD 计数加进去后复跑（`*_bh`，workers 1 vs 8），
64 局的 hp/rounds/winner **逐位相同**。

### 表 2 — 对照：M48 现役（E3 类网 top-1 + s1hp 位置 + flat rollout 搜索）对同一批 seed 的 rule_v4

⚠️ **这批跑到 29 局（seed 8300000–8300014 的两座位）时被父会话按用户决定中途停掉**，
下面只是**已完成 29 局**的读数，不是预定的 64 局；不要当成 64 局结论。

| 已完成局 | 我方胜 | Δhp(我方−rule_v4) ± se | 局长均值 / 中位数 | 终局 / 非法 |
|---|---:|---:|---:|---:|
| 29（共计划 64） | **29/29 = 100%**（Wilson 88.3%–100%） | **+25.93 ± 1.13** | 389.3 / 392.0（307–452） | 29/29 / 0 |

座位 15/15（P0）、14/14（P1）；14 个 seed 全是"两局全胜"；**29 局的 rule_v4 基地 hp 全部为 0**
（我方终局 hp 14–38）⇒ 不是险胜。逐局读数见 `match_results/ladder_logs/M48_E3TOP1_VS_RU4_64/`。

### 表 3 — **最重要的对照：同一对手、同一 E3 类网、都无搜索，只换位置层**

| A 的位置层 | vs rule_v4（同协议、无搜索） | Δhp | 出处 |
|---|---:|---:|---|
| **s1hp（H32，建塔/闪电）** | **55/64 = 85.9%**（Wilson 75.4–92.4） | **+11.39 ± 1.38** | `docs/ban_downgrade_building_20261121.md:36`、`docs/checkpoints.md:570` |
| **独立位置网 + softmax**（本批） | 25/64 = 39.1%（28.1–51.3） | −3.83 ± 1.48 | 本文 |
| **独立位置网 + top-1**（本批） | 31/64 = 48.4%（36.6–60.4） | −2.47 ± 1.25 | 本文 |

⇒ **用独立位置网替代 s1hp 会劣化约 37–47 个百分点 / 约 14–15 HP**：
以 top-1 计 **−37.5pp、−13.9 HP**（保守口径 ≈ −37pp / ≈ −14 HP）；以 softmax 计 −46.8pp、−15.2 HP。
**这不是"差不多"**，而是位置层这一项本身就把 A 拖到 40–48%。

⚠️ **口径限制（必须一起引用）**：s1hp 那 55/64 是**不同 seed 批**（历史批次），
所以上面是**量级对照，不是配对对照**——它不能给出"同一 seed 上逐个翻转"的 p 值。
能用来说的话只有一句：同一对手下 s1hp 位置层比位置网高一个数量级的差距，方向与量级都远超本批
softmax↔top-1 的差（9.3pp，Wilson 区间大幅重叠，不显著）。

### 表 4 — 与历史 `position_vs_s1hp_20261128` 的数字对照（同 seed 8300000–8300031、同 64 局口径）

| 批次 | A 臂 | B 臂（对手） | A 胜 | Δhp(A−B) ± se | A/B HOLD |
|---|---|---|---:|---:|---:|
| 历史 softmax | posnet（= 本条 A） | **s1hp 位置层**（也是我们的 E3 类网） | 7/64 = 10.9%（5.4–20.9） | −11.61 ± 1.20 | 54.4% / 38.2% |
| 历史 top-1 | posnet（= 本条 A） | **s1hp 位置层** | 3/64 = 4.7%（1.6–12.9） | −13.02 ± 1.03 | 68.6% / 43.3% |
| **本次 softmax** | posnet（同 A） | **rule_v4** | 25/64 = 39.1% | −3.83 ± 1.48 | 33.0% / 86.8% |
| **本次 top-1** | posnet（同 A） | **rule_v4** | 31/64 = 48.4% | −2.47 ± 1.25 | 35.6% / 87.0% |

读法（重要）：
1. 历史两行与本次两行**对手不同**（s1hp 位置层 vs rule_v4），**不能相减**；它们只说明同一个 A
   在两把不同尺子上的位置。
2. 历史镜像与本次对外**方向一致**：两侧都判 posnet 弱于 s1hp（镜像 10.9%/4.7%；对外对 s1hp 差
   −37~−47pp）。这给"位置网确实比 s1hp 弱"提供了**两个独立口径**。
3. 历史镜像里 softmax(10.9%) 好于 top-1(4.7%)，本次对外**反过来**（39.1% vs 48.4%）⇒
   "类选法"这一项**没有稳定方向**，不要据此下结论。
4. 本批 A 的 HOLD（33–36%）比历史镜像时低得多（54–69%）：对手是 rule_v4 时 A 更常出招
   （rule_v4 自己 HOLD 87%）。

## 5. 结论（一句话）

**在 rule_v4 这把尺子上，纯 PPO + 独立位置网（39.1% / 48.4%）明显不是 M48 现役配置的可部署替代**——
把位置层从 s1hp 换成位置网本身就掉约 37–47pp / 14–15 HP（表 3），再叠加 M48 的 flat rollout 搜索后差距拉到
约 60pp（表 2 的 29 局 100% vs 39–48%）；而"softmax 还是 top-1"只差 9.3pp 且不显著，**不是主要因素**。

## 6. 没跑完 / 没纳入结论的批次（明写，别让读者以为不存在）

1. **E3 + s1hp vs rule_v4，同 seed（8300000–8300031）64 局**：为把表 3 的"历史不同 seed"升级成**同 seed 配对**，
   曾用 `--pos-source s1hp --policy-mode argmax --workers 2` 起过一批
   （`training_history/runs/20261204_174807_e3_s1hp_vs_ru4_top1_64/`，run exit=-1，无 RESULT 产出）；
   它在与 M48 批争 CPU 的情况下 15.6 min 后被父会话**按用户决定整树停掉**，**没有任何逐局读数**，
   因此**未纳入本文件任何数字**。表 3 的 s1hp 那一行仍取历史批次（不同 seed）。
2. **M48 批只完成 29/64**（同上被停），表 2 已明标。

## 7. 原始数据与复现

- 逐局 JSON：`match_results/posnet_vs_ru4_20261204/posnet_vs_ru4_{softmax,top1}_64_20261204.json`
  与复跑 `*_bh_20261204.json`（含 `pos_cfg`、`env`、逐局 hp/rounds/winner/illegal/HOLD 直方图/位置网调用次数）
- M48（部分）：`match_results/ladder_logs/M48_E3TOP1_VS_RU4_64/`
- 代码改动：`code/test_match/eval_ppo_v3_vs_rv4.py` 新增 `--pos-build/--pos-light/--pos-upgrade/--pos-downgrade/`
  `--posnet/--posnet-classes/--pos-tie/--ban-down-build/--rng-mode`，并补上"逐条 `can_apply` 复核 + 非法计数"
  （原文件没有非法统计 ⇒ 无法报"非法 0"）与双方 HOLD 计数；默认参数下行为与本改动前逐位相同。
- 原始 stdout / commit / 命令：`docs/experiment_log.md` 的 `posnet_vs_ru4_*` 与 `m48_e3top1_vs_ru4_64` 条目。
