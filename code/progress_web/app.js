"use strict";
/* 训练进度面板前端：左侧数字表 + 右侧 canvas 折线图，定时轮询 /api/progress。
   零依赖（不用 CDN），所有图形手绘。 */

/* ============ 小工具 ============ */
const $ = (s, r = document) => r.querySelector(s);

const SERIES_COLORS = ["#7aa2f7", "#9ece6a", "#e0af68", "#f7768e", "#bb9af7", "#7dcfff", "#ff9e64", "#73daca"];
const C = { grid: "#2b303a", dim: "#8b93a1", text: "#dfe3ea", accent: "#7aa2f7" };

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const isNum = (v) => typeof v === "number" && Number.isFinite(v);

function compact(v) {
  if (!isNum(v)) return "—";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(1) + "k";
  if (a >= 1000) return v.toFixed(0);
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  if (a >= 0.01) return v.toFixed(3);
  if (a >= 1e-4) return v.toExponential(1);
  return v === 0 ? "0" : v.toExponential(1);
}

const f1 = (v) => (isNum(v) ? v.toFixed(1) : "—");
const f2 = (v) => (isNum(v) ? v.toFixed(2) : "—");
const f3 = (v) => (isNum(v) ? v.toFixed(3) : "—");
const f0 = (v) => (isNum(v) ? Math.round(v).toLocaleString("en-US") : "—");

/** 秒 → 紧凑时长：`93.4` → `1m33s`；`45` → `45s`；`3600` → `1h00m`；非数值 ⇒ `—` */
function secText(v) {
  if (!isNum(v) || v <= 0) return "—";
  const s = Math.round(v);
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m${String(s % 60).padStart(2, "0")}s`;
  return `${Math.floor(s / 3600)}h${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}m`;
}

/* 回归斜率：按量级选有效位数 */
function fmtSlope(b) {
  if (!isNum(b)) return "—";
  const a = Math.abs(b);
  let s;
  if (a >= 100) s = b.toFixed(0);
  else if (a >= 1) s = b.toFixed(2);
  else if (a >= 0.01) s = b.toFixed(3);
  else if (a >= 1e-4) s = b.toFixed(4);
  else if (a === 0) s = "0";
  else s = b.toExponential(1);
  return b > 0 ? "+" + s : s;
}

/* 坐标轴刻度：别太啰嗦（187.2 / 54.63 / -12.99 这种）
 * ⚠️ 单值版本，**已经不再用于 y 轴**（会出 `1.0k / 1.0k` 重复，见 makeTickFmt 的注释）；
 * 保留它只给"单点数值"的零散显示用。*/
function tickFmt(v) {
  if (!isNum(v)) return "";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e9) return (v / 1e9).toFixed(1) + "G";
  if (a >= 1e6) return (v / 1e6).toFixed(1) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(0) + "k";
  if (a >= 1e3) return (v / 1e3).toFixed(1) + "k";
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  if (a >= 1e-3) return v.toFixed(3);
  return v.toExponential(0);
}

/** y 轴刻度格式器：**按整条轴的量程**一次性决定"单位 + 小数位"，再逐刻度套用。
 *
 *  为什么不能按单个刻度值决定（v1.19 修）：局长度在 978~1010 之间时，978/986/994 按 "<1000"
 *  打成整数，1002/1010 走 ">=1000" 分支打成 `1.0k` ⇒ 同一根轴出现 `978 / 986 / 994 / 1.0k / 1.0k`
 *  （两个一模一样的标签，用户看到的就是"1000 以上全是 1.0K"）。
 *  现在：量程窄于一个数量级就不缩写（直接写 1010），宽了才用 k/M/G，且小数位由**刻度间隔**决定
 *  （间隔 8 ⇒ 0 位小数；间隔 0.02 ⇒ 2 位），保证相邻刻度一定不同。
 */
function makeTickFmt(lo, hi) {
  const a = Math.max(Math.abs(lo), Math.abs(hi));
  const u = a >= 1e9 ? 1e9 : a >= 1e6 ? 1e6 : a >= 1e4 ? 1e3 : 1;
  const su = u === 1e9 ? "G" : u === 1e6 ? "M" : u === 1e3 ? "k" : "";
  const step = Math.abs(hi - lo) / 4 || Math.abs(hi) / 4 || 1;      // 主图固定 5 个刻度
  const ss = step / u;                                              // 换算到显示单位后的间隔
  const need = Math.ceil(-Math.log10(ss));                          // 需要几位小数才能区分
  if (need > 4) {                                                   // 太小了：直接科学计数
    return (v) => (isNum(v) ? (v === 0 ? "0" : v.toExponential(1)) : "");
  }
  let d = Math.max(0, Math.min(4, need));
  if (u === 1 && a < 100 && d === 0) d = 1;                         // 小量程保留 1 位（和旧行为一致）
  return (v) => {
    if (!isNum(v)) return "";
    if (v === 0) return "0";
    return (v / u).toFixed(d) + su;
  };
}

/* log 轴刻度是 10 的整数次幂 */
function logTickFmt(pow) {
  const p = Math.pow(10, pow);
  if (p >= 1e9) return p / 1e9 + "G";
  if (p >= 1e6) return p / 1e6 + "M";
  if (p >= 1e3) return p / 1e3 + "k";
  if (p >= 1) return String(Math.round(p));
  return String(p);
}

/* iter 明细里的"全精度"显示 */
function fullFmt(v) {
  if (!isNum(v)) return "—";
  if (Number.isInteger(v)) return v.toLocaleString("en-US");
  const a = Math.abs(v);
  if (a >= 1e6) return v.toExponential(3);
  if (a >= 1000) return v.toFixed(1);
  if (a >= 1) return v.toFixed(4);
  if (a >= 1e-3) return v.toFixed(5);
  return v.toExponential(2);
}

function dur(s) {
  if (!isNum(s) || s < 0) return "—";
  s = Math.round(s);
  if (s < 60) return s + "s";
  if (s < 3600) return Math.floor(s / 60) + "m" + String(s % 60).padStart(2, "0") + "s";
  if (s < 86400) return Math.floor(s / 3600) + "h" + String(Math.floor((s % 3600) / 60)).padStart(2, "0") + "m";
  return Math.floor(s / 86400) + "d" + Math.floor((s % 86400) / 3600) + "h";
}

function ago(s) {
  if (!isNum(s) || s < 0) return "—";
  if (s < 20) return "刚刚";
  if (s < 120) return Math.round(s) + " 秒前";
  if (s < 7200) return (s / 60).toFixed(1) + " 分钟前";
  if (s < 172800) return (s / 3600).toFixed(1) + " 小时前";
  return (s / 86400).toFixed(1) + " 天前";
}

function clock(ts) {
  if (!isNum(ts)) return "—";
  const d = new Date(ts * 1000);
  const p = (n) => String(n).padStart(2, "0");
  return p(d.getHours()) + ":" + p(d.getMinutes()) + ":" + p(d.getSeconds());
}

function nowClock() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, "0");
  return p(d.getHours()) + ":" + p(d.getMinutes()) + ":" + p(d.getSeconds());
}

function debounce(fn, ms) {
  let t = null;
  return function () {
    clearTimeout(t);
    t = setTimeout(fn, ms);
  };
}

/* ============ 状态 ============ */
const state = {
  kind: "class",
  wallSource: null,     // 每 iter 耗时的来源：'jsonl'（原生）/ 'ckpt'（差值推算）/ null
  live: null,           // 采样阶段实时进度（payload.live；训练器每完成一局写 <run>/live.json）
  cols: [],
  rows: [],
  classHist: [],        // 每 iter 的 24 类原始计数（payload.class_hist；给"点数字看桶内明细"用）
  coinsHist: [],        // 每 iter 的金币直方图（5 桶老 run / 6 桶新 run；payload.coins_hist；没有则 null）
  exploreCounts: [],    // 每类的**累计**执行次数 N_i（payload.explore_counts；退火 f 用的那个值）
  exploreAvail: [],     // 每类的累计"可用"次数（payload.explore_avail）
  goalGames: {},        // {iter: {目标类名: 局数}}（payload.goal_games，来自 goal_bias_games.csv）
  meta: [],             // 每 iter 的字符串/字典型字段（payload.meta_rows；iter 详情窗用）
  IX: {},
  stats: null,
  total: null,
  ckpts: [],
  ckptCount: 0,
  run: "",
  runs: [],
  nRows: 6,
  xWindow: 0,
  hoverIdx: -1,
  hoverPanel: null,
  selIdx: -1,            // 表格选中的行（-1 = 跟随最新）
  custom: "entropy",
  intervalMs: 3000,
  timer: null,
  loading: false,
  lastLen: 0,
  sig: "",               // run|行数：数据没变就不重排 DOM
};

let panels = [];
let mouse = { x: 0, y: 0 };

/* ============ 取数 ============ */
function val(i, key) {
  const j = state.IX[key];
  if (j === undefined) return null;
  const r = state.rows[i];
  if (!r) return null;
  const v = r[j];
  if (v === null || v === undefined) return null;
  if (typeof v === "boolean") return v ? 1 : 0;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function xRange() {
  const n = state.rows.length;
  if (!n) return [0, 0];
  if (state.xWindow > 0 && n > state.xWindow) return [n - state.xWindow, n - 1];
  return [0, n - 1];
}

/* ============ 图表定义 ============ */
const PANELS = [
  {
    id: "time", title: "耗时 / iter (s)",
    series: [
      { k: "wall_iter_s", l: "总" },
      { k: "wall_rollout_s", l: "rollout" },
      { k: "wall_train_s", l: "train" },
    ],
  },
  {
    id: "speed", title: "吞吐 (决策/s，log 轴)", ylog: true,
    series: [
      { k: "decisions_per_s", l: "采样" },
      { k: "update_decisions_per_s", l: "更新" },
    ],
  },
  { id: "entropy", title: "策略熵", trend: true, series: [{ k: "entropy", l: "ent" }] },
  {
    id: "ppo", title: "PPO 诊断",
    series: [
      { k: "clip_frac", l: "clip_frac%", s: 100 },
      { k: "approx_kl", l: "approx_kl×1000", s: 1000 },
      { k: "ratio_p99", l: "ratio_p99" },
    ],
  },
  {
    id: "behav", title: "行为构成 (%) · 对数轴",
    // 各类占比差好几个量级（HOLD ~46% vs 升级 ~1% vs 闪 ~2.5%），线性轴上小类基本是贴地的一条线；
    // 固定 0.01%–100% 的对数轴，跨 run 也能直接比。0 画在 0.01 这条底线上（tooltip 里仍是真实的 0）。
    // 升级按**目标塔型**拆开（basic = 0 级）：升L1（目标塔型 < 10：HEAVY/QUICK/MORTAR）/
    // 升L2（目标塔型 ≥ 10：HEAVY+..MEDIC）/ 类13（**歧义**：24 类空间没有"升到 PRODUCER"的
    // 独立通道，`tower_type_to_class()` 把 PRODUCER(4) 也映射成 13 ⇒ 同一类号可能是
    // basic→Producer(L1) 或 Producer→Producer+(L2)，单列且不计入 L1/L2）。
    // 依据：SDK TOWER_UPGRADE_TREE / model.Tower.level + ppo_v3_pos.tower_type_to_class()。
    ylog: true, yMin: 0.01, yMax: 100, floor: 0.01,
    series: [
      { k: "calc.hold_pct", l: "HOLD" },
      { k: "calc.build_pct", l: "建" },
      { k: "calc.downgrade_pct", l: "拆" },
      { k: "calc.upgrade_l1_pct", l: "升L1" },
      { k: "calc.upgrade_l2_pct", l: "升L2" },
      { k: "calc.upgrade_ambig_pct", l: "类13" },
      { k: "calc.lightning_pct", l: "闪" },
      // 其他 = EMP(18)/偏转(19)/急避(20)/基地产速(21)/基地产蚁(22)。加上上面 7 条正好铺满 24 类。
      { k: "calc.other_pct", l: "其他" },
    ],
  },
  { id: "len", title: "局长度 (决策/局)", trend: true, series: [{ k: "calc.decisions_per_game", l: "决策/局" }] },
  {
    id: "reward", title: "奖励 / 强度代理",
    // 第 5 条「低频奖励/局」= `Σ|r_aux| / 局数`，与 `r_sum/局` **同量纲**（都是"每局多少奖励"）⇒ 可直接比大小。
    // 注意：仓库里**没有** `explore_r_aux_abs_sum` 这个键（全 107 个 run 都没有，trainer 只记了
    // `explore_r_aux_abs_mean` / `explore_over_r` / `explore_r_true_abs_sum`）⇒ 这里按优先级**换算**：
    //   ① `explore_r_aux_sum`（带符号总和，若有）② `explore_r_aux_abs_sum` ③ `abs_mean × decisions`
    //   ④ `over_r × Σ|r_true|`；都没有 ⇒ 这条线不画（其余四条照旧）。
    // 两条换算已互校：e32r iter25 = 315.4 vs 313.7、e22c = 691 vs 692（差 <0.5%）。
    series: [
      { k: "r_sum_per_game", l: "r_sum/局" },
      { k: "G_abs_mean", l: "|G|均值" },
      { k: "dmg_dealt_per_game", l: "伤害/局" },
      { k: "coins_p50", l: "金币 p50" },
      { l: "低频奖励/局", fn: (i) => auxPerGame(i), color: "#bb9af7",
        // 这条线是"派生"的：本 run 至少要有一个 r_aux 相关的键才画（否则连图例一起不显示）
        need: ["explore_r_aux_sum", "explore_r_aux_abs_sum", "explore_r_aux_abs_mean", "explore_over_r"],
        tip: "= Σ|r_aux| / 局数（由 explore_r_aux_abs_mean×decisions 等换算，见代码注释）" },
    ],
    tipExtra: [
      { k: "explore_beta", l: "β_eff", nd: 3 },
      { k: "explore_dose_std_env_pct", l: "dose_std %", nd: 2 },
      { l: "Σ|r_aux|", fn: (i) => auxTotal(i),
        need: ["explore_r_aux_sum", "explore_r_aux_abs_sum", "explore_r_aux_abs_mean", "explore_over_r"] },
      { k: "explore_r_aux_abs_mean", l: "|r_aux|/决策", nd: 4 },
    ],
  },
  {
    id: "loss", title: "loss / grad",
    series: [
      { k: "loss_pi", l: "loss_pi×1000", s: 1000 },
      { k: "grad_norm", l: "grad_norm" },
      { k: "loss_v", l: "loss_v" },
    ],
  },
  { id: "gate", title: "闸门 gates_pass (0-7)", series: [{ k: "gates_pass", l: "通过项数" }] },
  // ── 机制状态（v1.9）：只有开了对应开关的 run 才有这些列 —— 没有就整块隐藏（见 hideEmptyPanels）
  {
    id: "goal", title: "目标条件探索 goal-bias（p_eff / η）",
    series: [
      { k: "goal_bias_p_eff", l: "p_eff" },
      { k: "goal_bias_eta_scale", l: "η_scale" },
    ],
  },
  {
    id: "explore", title: "低频动作奖励 explore（β_eff）",
    series: [
      { k: "explore_beta", l: "β_eff" },
      { k: "explore_beta_eps_used", l: "ε_used" },
    ],
  },
  {
    // 剂量：两张线量级差很大（dose_ratio ~90% vs dose_std ~10%），同轴还看得清，就跟 β 分开放两个图
    id: "dose", title: "探索剂量 dose（%，目标带 10–25）", band: [10, 25],
    series: [
      { k: "explore_dose_ratio_agg_pct", l: "dose_ratio" },
      { k: "explore_dose_std_env_pct", l: "dose_std" },
    ],
  },
  {
    id: "mem", title: "内存 (MB)",
    series: [
      { k: "rss_mb_total_peak", l: "RSS 峰值(总)" },
      { k: "buffer_mb", l: "buffer" },
      { k: "mem_avail_mb_min", l: "系统可用 min" },
    ],
  },
  { id: "custom", title: "自定义指标", custom: true, series: [] },
];

const POSITION_PANELS = [
  { id: "poscount", title: "位置更新 / iter", trend: true,
    series: [{ k: "n_position", l: "更新数" }, { k: "calc.position_pct", l: "占总决策%" }] },
  // 每 iter 耗时（jsonl 有 wall_iter_s 就用它；没有就用相邻 ckpt 的 mtime 差值，后端算好塞进来）
  { id: "time", title: "每 iter 耗时 (s)", trend: true,
    series: [{ k: "wall_iter_s", l: "耗时" }] },
  { id: "entropy", title: "位置策略熵", trend: true, series: [{ k: "entropy", l: "ent" }] },
  { id: "ppo", title: "位置 PPO 诊断",
    series: [{ k: "clip_frac", l: "clip_frac%", s: 100 },
             { k: "approx_kl", l: "KL×1000", s: 1000 }] },
  { id: "ratio", title: "更新前 logp 对齐误差",
    series: [{ k: "ratio_epoch0_logerr", l: "最大误差" }] },
  { id: "classes", title: "主要通道的位置样本数",
    series: [{ k: "pos.0.n", l: "建塔" }, { k: "pos.16.n", l: "降级" },
             { k: "pos.17.n", l: "闪电" }] },
  { id: "len", title: "局长度 (决策/局)", trend: true,
    series: [{ k: "calc.decisions_per_game", l: "决策/局" }] },
  { id: "custom", title: "自定义指标", custom: true, series: [] },
];

/* ══════════ 叶子评分 PPO（ppo_leaf_train.py，2026-12-14 新版）══════════════════════════
 * 每个决策根：冻结动作网给合法 Top-2 类 → 展开全部候选落点 → 每个候选做一次静默 H16 →
 * 冻结 critic 打底 b + 可训练修正 fθ → 联合概率 P(类)·P(位置|类) 采样。
 * 字段和动作类/位置模式完全不同（见 `check_progress_web.LEAF_ORDER`）：
 *   decisions 全部训练方决策 / active 参与更新的决策（去掉全终局·单候选的强制步）/ leaves 候选叶总数
 *   greedy_* 是"新分数 argmax vs 零修正 base argmax"的差异比例（0..1）；*_change 是**小数**，画图要 ×100
 */
const LEAF_PANELS = [
  { id: "time", title: "耗时 / iter (s)", trend: true,
    series: [{ k: "wall_iter_s", l: "总" }, { k: "rollout_s", l: "rollout/采样" },
             { k: "update_s", l: "update" }] },
  { id: "cand", title: "候选叶（每个根）", trend: true,
    series: [{ k: "mean_candidates", l: "均值" }, { k: "p95_candidates", l: "p95" },
             { k: "max_candidates", l: "max" }] },
  { id: "decisions", title: "决策数 / iter",
    series: [{ k: "decisions", l: "全部决策" }, { k: "active", l: "可训练（active）" }] },
  { id: "leaves", title: "候选叶总数 / iter", trend: true,
    series: [{ k: "leaves", l: "叶数" }] },
  // 局长度 = decisions / games（和动作类模式同一张图、同一个派生列名）
  { id: "len", title: "局长度 (决策/局)", trend: true,
    series: [{ k: "calc.decisions_per_game", l: "决策/局" }] },
  { id: "entropy", title: "联合策略熵（nats）", trend: true,
    series: [{ k: "entropy", l: "总" }, { k: "class_entropy", l: "类 H" },
             { k: "pos_entropy", l: "位置 H" }] },
  { id: "ppo", title: "PPO 诊断",
    series: [{ k: "clip_frac", l: "clip_frac%", s: 100 },
             { k: "approx_kl", l: "approx_kl×1000", s: 1000 }] },
  { id: "nll", title: "采样损失 nll / 类内采样损失",
    series: [{ k: "sample_nll", l: "nll" }, { k: "sampled_position_gap", l: "类内 gap" }] },
  { id: "change", title: "贪心改动作（新分数 vs 零修正）",
    series: [{ k: "greedy_action_change", l: "改动作%", s: 100 },
             { k: "greedy_class_change", l: "跨类%", s: 100 },
             { k: "second_class_rate", l: "二类采样%", s: 100 }] },
  { id: "corr", title: "修正幅度 |f| 与梯度",
    series: [{ k: "mean_abs_correction", l: "mean|f|" }, { k: "grad_norm", l: "grad_norm" }] },
  { id: "satur", title: "修正饱和 / 两个最高类的分差",
    series: [{ k: "saturated_frac", l: "饱和率%", s: 100 },
             { k: "gap_over6", l: "类差>6 占比%", s: 100 }] },
  { id: "win", title: "训练对局胜率（vs C015，含采样温度）", trend: true,
    series: [{ k: "calc.win_rate_pct", l: "胜率%" }] },
  { id: "hp", title: "平均血差 hp_diff（训练方视角）", trend: true,
    series: [{ k: "hp_diff", l: "血差" }] },
  { id: "behav", title: "行为构成 (%) · 对数轴（由 actions 计数换算）",
    ylog: true, yMin: 0.01, yMax: 100, floor: 0.01,
    series: [
      { k: "calc.hold_pct", l: "HOLD" }, { k: "calc.build_pct", l: "建" },
      { k: "calc.downgrade_pct", l: "拆" }, { k: "calc.upgrade_pct", l: "升级(1-15)" },
      { k: "calc.lightning_pct", l: "闪" }, { k: "calc.other_pct", l: "其他" },
    ] },
  { id: "adv", title: "原始优势均值（两个座位）",
    series: [{ k: "adv0_mean", l: "seat0" }, { k: "adv1_mean", l: "seat1" }] },
  { id: "mem", title: "内存 (MB)",
    series: [{ k: "cuda_mib", l: "CUDA 峰值" }, { k: "board_mib", l: "叶棋盘(压缩)" }] },
  { id: "custom", title: "自定义指标", custom: true, series: [] },
];

/** 树搜索 PPO（ppo_tree_train.py，2026-12-17：quiet-PUCT 整棵树的 Q-softmax PPO）。
 *  行里没有 leaf 的 候选叶 / 贪心改动作 / class_entropy / pos_entropy / timing.* …；
 *  "改动作"看 audit 口径：sample_changed = Q softmax 采样 ≠ 访问次数贪心；q_changed = Q argmax ≠ 访问次数贪心。 */
const TREE_PANELS = [
  { id: "time", title: "耗时 / iter (s)", trend: true,
    series: [{ k: "wall_iter_s", l: "总" }, { k: "rollout_s", l: "rollout/采样" },
             { k: "update_s", l: "update" }] },
  { id: "decisions", title: "决策数 / iter",
    series: [{ k: "decisions", l: "全部决策" }, { k: "active", l: "可训练（active）" }] },
  { id: "len", title: "局长度 (决策/局)", trend: true,
    series: [{ k: "calc.decisions_per_game", l: "决策/局" }] },
  { id: "entropy", title: "策略熵（nats）", trend: true,
    series: [{ k: "entropy", l: "熵" }] },
  { id: "ppo", title: "PPO 诊断",
    series: [{ k: "clip_frac", l: "clip_frac%", s: 100 },
             { k: "approx_kl", l: "approx_kl×1000", s: 1000 }] },
  { id: "change", title: "改动作（vs 访问次数贪心）",
    series: [{ k: "calc.sample_changed_pct", l: "采样(Q softmax)改%" },
             { k: "calc.q_changed_pct", l: "Q argmax 改%" },
             { k: "calc.forced_pct", l: "强制步%" }] },
  { id: "corr", title: "修正幅度 |f| 与梯度",
    series: [{ k: "mean_abs_correction", l: "mean|f|" }, { k: "grad_norm", l: "grad_norm" }] },
  { id: "satur", title: "修正饱和", trend: true,
    series: [{ k: "saturated_frac", l: "饱和率%", s: 100 }] },
  { id: "win", title: "训练对局：P0 胜率（自对弈，含采样温度）", trend: true,
    series: [{ k: "calc.win_rate_pct", l: "胜率%" }] },
  { id: "hp", title: "平均血差 hp_diff（P0 视角）", trend: true,
    series: [{ k: "hp_diff", l: "血差" }] },
  { id: "behav", title: "行为构成 (%) · 对数轴（由 actions 计数换算）",
    ylog: true, yMin: 0.01, yMax: 100, floor: 0.01,
    series: [
      { k: "calc.hold_pct", l: "HOLD" }, { k: "calc.build_pct", l: "建" },
      { k: "calc.downgrade_pct", l: "拆" }, { k: "calc.upgrade_pct", l: "升级(1-15)" },
      { k: "calc.lightning_pct", l: "闪" }, { k: "calc.other_pct", l: "其他" },
    ] },
  { id: "gold", title: "金币 / 闪电",
    series: [{ k: "mean_gold", l: "平均金币" }, { k: "lightning_per_1k", l: "闪电/1000 决策" },
             { k: "short_at_expiry", l: "到期时短钱率", s: 100 }] },
  { id: "adv", title: "原始优势均值（两个座位）",
    series: [{ k: "adv0_mean", l: "seat0" }, { k: "adv1_mean", l: "seat1" }] },
  { id: "mem", title: "内存 (MB)",
    series: [{ k: "gpu_peak_mib", l: "CUDA 峰值" }, { k: "board_mib", l: "叶棋盘(压缩)" }] },
  { id: "custom", title: "自定义指标", custom: true, series: [] },
];

/** 小数 → 百分比文本（0.2268 ⇒ "22.7"）；缺失 ⇒ "—" */
const asPct = (v) => (isNum(v) ? (v * 100).toFixed(1) : "—");

const LEAF_TABLE_COLS = [
  // 用户要求（2026-12-15）：采样/更新 挪到最左边；不再显示 候选叶 / 叶÷根 / 胜率% / 血差 / 熵 / KL / clip%，
  // 换成"动作类比例"—— 这些**有记录**：jsonl 的 `actions.{cls}` 是该 iter 各动作类被选次数（和 == decisions），
  // 后端 `_leaf_pcts()` 换算成 calc.*_pct（和动作类模式同名）；六项合计 100%。
  // 注意：leaf 的 actions 只按 24 类计数 ⇒ 升级没能按目标塔型拆成 升L1/升L2/类13（class 模式的 class_hist 才可以）。
  // 用户要求（2026-12-15 第二轮）：最左边还是 `iter`，采样/更新紧跟在 iter 右边
  { k: "iter", h: "iter", f: f0 },
  { k: "rollout_s", h: "采样", f: secText, title: "rollout（打局）的墙钟秒数" },
  { k: "update_s", h: "更新", f: secText, title: "update 的墙钟秒数" },
  // 用户要求（2026-12-15 第三轮）：删掉「局」列（一直在 64 局，没什么信息量；局数仍在 iter 详情窗里）
  { k: "decisions", h: "决策", f: f0 },
  { k: "calc.decisions_per_game", h: "决策/局", f: f0, title: "局长度 = decisions / games" },
  { k: "active", h: "可训练", f: f0, title: "参与更新的决策数 = decisions − 强制步（只剩一个候选 / 所有叶都终局）" },
  { k: "greedy_action_change", h: "改动作%", f: asPct,
    title: "贪心（base+f 的 argmax）与零修正（base 的 argmax）选出的**具体动作**不同的比例" },
  { k: "greedy_class_change", h: "跨类%", f: asPct, title: "上面那些改动里跨了动作类的比例（同根比较）" },
  { k: "mean_abs_correction", h: "|f|均值", f: f3 },
  { k: "calc.hold_pct", h: "HOLD%", f: f1, title: "HOLD（类 23）被选次数 / decisions（含强制步）" },
  { k: "calc.build_pct", h: "建%", f: f1, title: "建塔（类 0）被选次数 / decisions" },
  { k: "calc.downgrade_pct", h: "拆%", f: f1, title: "拆塔（类 16）被选次数 / decisions" },
  { k: "calc.upgrade_pct", h: "升级%", f: f2,
    title: "升级类 1..15 被选次数 / decisions。leaf 的 actions 只按 24 类计数 ⇒ 没有按目标塔型拆成 升L1/升L2/类13" },
  { k: "calc.lightning_pct", h: "闪%", f: f2, title: "闪电（类 17）被选次数 / decisions" },
  { k: "calc.other_pct", h: "其他%", f: f2, title: "其他动作 18..22（EMP/偏转/急避/基地产速/基地产蚁）/ decisions" },
  // 同动作类：有 rollout/update 拆分就不放「每iter」列（总共 210 ≈ 147+63）
];

/** 树搜索 PPO（tree）的数字表列：沿用 leaf 的偏好（iter / 采样 / 更新 / 决策 / 可训练 …），
 *  "改动作%" 换成 tree 自己 audit 口径：采样改%（sample_changed/decisions）、Q改%（q_changed/decisions）。 */
const TREE_TABLE_COLS = [
  { k: "iter", h: "iter", f: f0 },
  { k: "rollout_s", h: "采样", f: secText, title: "rollout（打局）的墙钟秒数" },
  { k: "update_s", h: "更新", f: secText, title: "update 的墙钟秒数" },
  { k: "decisions", h: "决策", f: f0 },
  { k: "calc.decisions_per_game", h: "决策/局", f: f0, title: "局长度 = decisions / games" },
  { k: "active", h: "可训练", f: f0, title: "有可训练根的决策数（active）" },
  { k: "calc.sample_changed_pct", h: "采样改%", f: f1,
    title: "按 Q softmax（温度 1）采样出的动作 ≠ 按访问次数贪心 的决策数 / decisions" },
  { k: "calc.q_changed_pct", h: "Q改%", f: f1,
    title: "根上 Q 的 argmax 动作 ≠ 按访问次数贪心 的决策数 / decisions" },
  { k: "mean_abs_correction", h: "|f|均值", f: f3 },
  { k: "calc.hold_pct", h: "HOLD%", f: f1, title: "HOLD（类 23）被选次数 / decisions" },
  { k: "calc.build_pct", h: "建%", f: f1, title: "建塔（类 0）被选次数 / decisions" },
  { k: "calc.downgrade_pct", h: "拆%", f: f1, title: "拆塔（类 16）被选次数 / decisions" },
  { k: "calc.upgrade_pct", h: "升级%", f: f2,
    title: "升级类 1..15 被选次数 / decisions。actions 只按 24 类计数 ⇒ 没有按目标塔型拆的 升L1/升L2/类13" },
  { k: "calc.lightning_pct", h: "闪%", f: f2, title: "闪电（类 17）被选次数 / decisions" },
  { k: "calc.other_pct", h: "其他%", f: f2, title: "其他动作 18..22（EMP/偏转/急避/基地产速/基地产蚁）/ decisions" },
];

function seriesOf(p) {
  if (p.def.custom) return currentCustomSeries();
  // `need`：派生线（如「低频奖励/局」）要求本 run 至少有一个相关键，否则连图例一起不显示
  return (p.def.series || []).filter((s) => !s.need || s.need.some((k) => _has2(k)));
}

/* ── 派生线（`fn`）：不绑定某个列，按几个键换算出来 ────────────────────────────
   现有用法只有「低频奖励/局」= Σ|r_aux| / 局数；仓库里没有 `explore_r_aux_abs_sum`，
   所以按优先级从 `abs_mean × decisions`（或 `over_r × Σ|r_true|`）换算。 */
function _has2(k) { return state.IX[k] !== undefined; }
/** 该 iter 的 Σ|r_aux|（没有就 null） */
function auxTotal(i) {
  if (_has2("explore_r_aux_sum")) {
    const v = val(i, "explore_r_aux_sum");
    if (v !== null) return v;
  }
  if (_has2("explore_r_aux_abs_sum")) {
    const v = val(i, "explore_r_aux_abs_sum");
    if (v !== null) return v;
  }
  const dec = val(i, "decisions");
  if (_has2("explore_r_aux_abs_mean") && dec) {
    const m = val(i, "explore_r_aux_abs_mean");
    if (m !== null) return m * dec;
  }
  if (_has2("explore_over_r") && _has2("explore_r_true_abs_sum")) {
    const o = val(i, "explore_over_r");
    const t = val(i, "explore_r_true_abs_sum");
    if (o !== null && t !== null) return o * t;
  }
  return null;
}
/** 该 iter 的「低频奖励/局」（没有就 null ⇒ 这条线断掉/不画） */
function auxPerGame(i) {
  const total = auxTotal(i);
  const g = val(i, "games");
  if (total === null || !g) return null;
  return total / g;
}

/** 一条 series 在 iter i 的原始值：`fn`（派生）或列；非有限值 ⇒ null */
function seriesRawValue(s, i) {
  const v = typeof s.fn === "function" ? s.fn(i) : val(i, s.k);
  if (v === null || v === undefined || !Number.isFinite(v)) return null;
  return v;
}

/** 这张图"能画"的 series（`fn` 派生的也算；纯列要求该列存在） */
function visibleSeries(p) {
  return seriesOf(p).filter((s) => typeof s.fn === "function" || state.IX[s.k] !== undefined);
}

function currentCustomSeries() {
  const k = state.custom;
  return k ? [{ k, l: k }] : [];
}

/* ============ 建 DOM ============ */
function buildPanels() {
  const host = $("#charts");
  host.innerHTML = "";
  panels = (state.kind === "position" ? POSITION_PANELS
    : state.kind === "leaf" ? LEAF_PANELS
      : state.kind === "tree" ? TREE_PANELS : PANELS).map((def) => {
    const sec = document.createElement("section");
    sec.className = "panel";
    sec.dataset.id = def.id;

    const head = document.createElement("header");
    const h3 = document.createElement("h3");
    h3.textContent = def.title;
    head.appendChild(h3);

    let sel = null;
    if (def.custom) {
      sel = document.createElement("select");
      sel.title = "选一个数值列";
      sel.addEventListener("change", () => {
        state.custom = sel.value;
        const cp = panels.find((q) => q.def.id === "custom");
        buildLegend(cp);
        updateLegendValues(cp);
        savePrefs();
        drawAll();
      });
      head.appendChild(sel);
    }

    const legend = document.createElement("div");
    legend.className = "legend";
    head.appendChild(legend);

    let trendEl = null;
    if (def.trend) {                       // 回归斜率的小标注（只给开了 trend:true 的图）
      trendEl = document.createElement("span");
      trendEl.className = "trend";
      trendEl.title = "虚线 = 对当前时间窗内的点做最小二乘线性拟合；这里显示斜率";
      head.appendChild(trendEl);
    }

    const wrap = document.createElement("div");
    wrap.className = "cvwrap";
    const cv = document.createElement("canvas");
    wrap.appendChild(cv);

    sec.append(head, wrap);
    host.appendChild(sec);

    const p = { def, sec, cv, ctx: cv.getContext("2d"), legend, valSpans: [], legendKeys: "",
                sel, trendEl, slopes: {} };

    cv.addEventListener("mousemove", (ev) => {
      const r = cv.getBoundingClientRect();
      const [i0, i1] = xRange();
      const padL = 56, padR = 14;
      const pw = Math.max(1, r.width - padL - padR);
      const t = (ev.clientX - r.left - padL) / pw;
      let i = Math.round(i0 + Math.min(1, Math.max(0, t)) * (i1 - i0));
      i = Math.min(i1, Math.max(i0, i));
      mouse = { x: ev.clientX, y: ev.clientY };
      setHover(i, p);
    });
    cv.addEventListener("mouseleave", () => setHover(-1, null));

    return p;
  });
}

function rebuildCustomOptions() {
  const p = panels.find((q) => q.def.id === "custom");
  if (!p || !p.sel) return;
  if (p.sel.dataset.built === String(state.cols.length) + state.custom) return;
  const cur = state.custom;
  p.sel.innerHTML = "";
  for (const c of state.cols) {
    const o = document.createElement("option");
    o.value = c;
    o.textContent = c;
    if (c === cur) o.selected = true;
    p.sel.appendChild(o);
  }
  p.sel.dataset.built = String(state.cols.length) + state.custom;
}

function buildLegend(p) {
  if (!p) return;
  const series = seriesOf(p);
  p.legendKeys = series.map((s) => s.k || ("fn:" + (s.l || ""))).join("|");
  p.legend.innerHTML = "";
  p.valSpans = series.map((s, si) => {
    const span = document.createElement("span");
    span.className = "lg";
    if (s.tip) span.title = s.tip;                    // 悬停图例能看"这条线怎么来的"
    const dot = document.createElement("i");
    dot.style.background = s.color || SERIES_COLORS[si % SERIES_COLORS.length];
    const lab = document.createElement("em");
    lab.textContent = s.l || s.k;
    const b = document.createElement("b");
    b.textContent = "—";
    span.append(dot, lab, b);
    p.legend.appendChild(span);
    return b;
  });
}

function updateLegendValues(p) {
  const series = seriesOf(p);
  if ((p.legendKeys || "") !== series.map((s) => s.k || ("fn:" + (s.l || ""))).join("|")) buildLegend(p);
  const i = focusIdx();
  series.forEach((s, si) => {
    const span = p.valSpans[si];
    if (!span) return;
    const v = seriesRawValue(s, i);
    span.textContent = v === null ? "—" : compact(v * (s.s || 1));
  });
}

/* 当前"焦点"行：鼠标悬停优先，其次是在表格里点选的行，最后是最新一行 */
function focusIdx() {
  const n = state.rows.length;
  if (!n) return -1;
  if (state.hoverIdx >= 0 && state.hoverIdx < n) return state.hoverIdx;
  if (state.selIdx >= 0 && state.selIdx < n) return state.selIdx;
  return n - 1;
}

/* ============ 画图 ============ */
function syncTheme() {
  const cs = getComputedStyle(document.body);
  C.grid = (cs.getPropertyValue("--grid") || "").trim() || C.grid;
  C.dim = (cs.getPropertyValue("--dim") || "").trim() || C.dim;
  C.text = (cs.getPropertyValue("--text") || "").trim() || C.text;
  C.accent = (cs.getPropertyValue("--accent") || "").trim() || C.accent;
}

function drawAll() {
  hideEmptyPanels();
  for (const p of panels) drawPanel(p);
}

/** 某个 run 根本没有这张图需要的列（例：早期臂没有 goal_bias_* / explore_*）⇒ 整块隐藏，
 *  省得右下一排"这些列没有数据"的空框。`自定义指标` 那块永远留着（它有下拉框）。 */
function hideEmptyPanels() {
  const noData = !state.rows.length;
  for (const p of panels) {
    if (p.def.custom) { p.sec.style.display = ""; continue; }
    const has = noData || visibleSeries(p).length > 0;
    p.sec.style.display = has ? "" : "none";
  }
}

function drawPanel(p) {
  const cv = p.cv, ctx = p.ctx;
  const w = Math.round(cv.clientWidth), h = Math.round(cv.clientHeight);
  if (!w || !h) return;
  const dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const padL = 56, padR = 14, padT = 10, padB = 20;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';

  if (!state.rows.length) {
    ctx.fillStyle = C.dim;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("没有数据", padL, padT + 6);
    return;
  }

  const series = visibleSeries(p);
  const [i0, i1] = xRange();
  const def = p.def;

  // 取数 + y 轴范围
  let lo = Infinity, hi = -Infinity;
  const vals = series.map((s) => {
    const arr = new Float64Array(i1 - i0 + 1).fill(NaN);
    for (let i = i0; i <= i1; i++) {
      let v = seriesRawValue(s, i);        // 派生线（fn）或普通列；已经是 null / 有限值
      if (v === null) continue;
      v *= s.s || 1;
      if (def.ylog) {
        const floor = def.floor || 0;
        if (!(v > 0)) {                       // 对数轴画不了 0 / 负数
          if (floor > 0) v = floor;           // 有底线就压到底线（tooltip 里仍是真值）
          else continue;                      // 没有就断开
        } else if (floor > 0 && v < floor) {
          v = floor;
        }
        v = Math.log10(v);
      }
      arr[i - i0] = v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    return arr;
  });

  if (!isFinite(lo) || !isFinite(hi)) {
    ctx.fillStyle = C.dim;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(series.length ? "这些列没有数据" : "没有可画的列", padL, padT + 6);
    return;
  }

  if (def.ylog) {
    // 面板写死上下限（如 0.01%–100%）时用它，跨 run/跨时间段轴都稳定；否则按数据取整到 10 的幂
    let loL = def.yMin ? Math.log10(def.yMin) : Math.floor(lo);
    let hiL = def.yMax ? Math.log10(def.yMax) : Math.ceil(hi);
    if (!(hiL > loL)) hiL = loL + 1;
    lo = loL;
    hi = hiL;
  } else {
    if (hi - lo < 1e-12) {
      const m = Math.abs(hi) || 1;
      lo -= m * 0.1;
      hi += m * 0.1;
    }
    const pad = (hi - lo) * 0.08;
    lo -= pad;
    hi += pad;
  }

  const X = (i) => padL + (i1 === i0 ? pw / 2 : ((i - i0) / (i1 - i0)) * pw);
  const Y = (v) => padT + (1 - (v - lo) / (hi - lo)) * ph;

  // 网格 + y 刻度
  const ticks = [];
  if (def.ylog) {
    for (let e = Math.ceil(lo); e <= hi; e++) ticks.push(e);
    if (ticks.length < 2) ticks.push(lo + 1);
  } else {
    for (let t = 0; t <= 4; t++) ticks.push(lo + ((hi - lo) * t) / 4);
  }

  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  ctx.strokeStyle = C.grid;
  ctx.fillStyle = C.dim;
  ctx.lineWidth = 1;
  const fmtTick = makeTickFmt(lo, hi);          // 单位/小数位整条轴统一决定
  for (const v of ticks) {
    const y = Math.round(Y(v)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + pw, y);
    ctx.stroke();
    ctx.fillText(def.ylog ? logTickFmt(v) : fmtTick(v), padL - 8, y);
  }

  // x 刻度（iter 值）
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillStyle = C.dim;
  const xs = i1 > i0 ? [i0, Math.round((i0 + i1) / 2), i1] : [i0];
  const seenX = new Set();
  for (const i of xs) {
    if (seenX.has(i)) continue;
    seenX.add(i);
    const itv = val(i, "iter");
    const lab = String(itv === null ? i : Math.round(itv));
    const x = X(i);
    ctx.fillText(lab, Math.min(Math.max(x, padL + 14), padL + pw - 14), padT + ph + 6);
  }

  // 目标带（如探索剂量的 [10,25]）：两条虚线 + 右上角标数值
  if (def.band) {
    ctx.save();
    ctx.strokeStyle = "rgba(224,179,65,.75)";
    ctx.fillStyle = "rgba(224,179,65,.9)";
    ctx.setLineDash([3, 3]);
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    for (const v of def.band) {
      if (v < lo || v > hi) continue;
      const y = Math.round(Y(v)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + pw, y);
      ctx.stroke();
      ctx.fillText(String(v), padL + pw - 2, y - 2);
    }
    ctx.restore();
  }

  // 折线
  series.forEach((s, si) => {
    const arr = vals[si];
    const color = s.color || SERIES_COLORS[si % SERIES_COLORS.length];
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = "round";
    ctx.beginPath();
    let started = false;
    for (let k = 0; k < arr.length; k++) {
      const v = arr[k];
      if (!Number.isFinite(v)) {
        started = false;
        continue;
      }
      const x = X(i0 + k), y = Y(v);
      if (started) ctx.lineTo(x, y);
      else { ctx.moveTo(x, y); started = true; }
    }
    ctx.stroke();
    if (i1 - i0 < 1 && Number.isFinite(arr[0])) {       // 单点也要看得见
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(X(i0), Y(arr[0]), 3, 0, Math.PI * 2);
      ctx.fill();
    }
  });

  // iter 编号回退 = 这个 run 的 jsonl 里有多段（典型：先 ban 20 iter，再 resume 跑 20 iter，
  // 两段都 `--iters 20` 因而编号又从 0 开始）。画条竖虚线，免得 x 轴"倒回"让人以为数据坏了。
  for (let i = Math.max(i0, 0) + 1; i <= i1; i++) {
    const a = val(i - 1, "iter");
    const b = val(i, "iter");
    if (a !== null && b !== null && b < a) {
      const x = X(i) - 0.5;
      ctx.save();
      ctx.strokeStyle = "rgba(224,175,104,.5)";
      ctx.setLineDash([2, 4]);
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + ph);
      ctx.stroke();
      ctx.restore();
    }
  }

  // 线性回归趋势线（只有 def.trend 的图有：局长度、策略熵）
  // 拟合范围 = 当前时间窗内可见的点，所以在"最近 30"下看到的就是最近 30 iter 的斜率
  if (def.trend) {
    p.slopes = {};
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, pw, ph);          // 拟合线越界也只在画布内可见
    ctx.clip();
    series.forEach((s, si) => {
      const arr = vals[si];
      let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
      for (let k = 0; k < arr.length; k++) {
        const v = arr[k];
        if (!Number.isFinite(v)) continue;
        const x = i0 + k;
        n++; sx += x; sy += v; sxx += x * x; sxy += x * v;
      }
      const den = n * sxx - sx * sx;
      if (n < 3 || !den) return;
      const b = (n * sxy - sx * sy) / den;
      const a = (sy - b * sx) / n;
      p.slopes[s.k] = b;
      ctx.strokeStyle = s.color || SERIES_COLORS[si % SERIES_COLORS.length];
      ctx.globalAlpha = 0.75;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(X(i0), Y(a + b * i0));
      ctx.lineTo(X(i1), Y(a + b * i1));
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    });
    ctx.restore();

    if (p.trendEl) {
      const b = p.slopes[series[0] ? series[0].k : ""];
      p.trendEl.textContent = b == null ? "" : `斜率 ${fmtSlope(b)}/iter`;
    }
  }

  // 焦点行十字线 + 点位（鼠标悬停优先，其次是表格里点选的那行）
  const hv = state.hoverIdx >= 0 || state.selIdx >= 0 ? focusIdx() : -1;
  if (hv >= i0 && hv <= i1) {
    const x = X(hv);
    ctx.save();
    ctx.strokeStyle = "rgba(160,170,190,.45)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + ph);
    ctx.stroke();
    ctx.restore();
    series.forEach((s, si) => {
      const v = vals[si][hv - i0];
      if (!Number.isFinite(v)) return;
      ctx.fillStyle = s.color || SERIES_COLORS[si % SERIES_COLORS.length];
      ctx.beginPath();
      ctx.arc(x, Y(v), 3, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  // 边框
  ctx.strokeStyle = C.grid;
  ctx.lineWidth = 1;
  ctx.strokeRect(padL + 0.5, padT + 0.5, pw, ph);
}

/* ============ 悬停 ============ */
function setHover(idx, panel) {
  const pid = panel ? panel.def.id : null;
  if (state.hoverIdx === idx && state.hoverPanel === pid) return;
  state.hoverIdx = idx;
  state.hoverPanel = pid;
  updateTip();
  for (const p of panels) {
    updateLegendValues(p);
    drawPanel(p);
  }
}

function updateTip() {
  const tip = $("#tip");
  if (state.hoverIdx < 0 || !state.hoverPanel) {
    tip.classList.add("hidden");
    return;
  }
  const p = panels.find((q) => q.def.id === state.hoverPanel);
  if (!p) {
    tip.classList.add("hidden");
    return;
  }
  const i = state.hoverIdx;
  const series = seriesOf(p);
  const itv = val(i, "iter");
  let html = `<div class="tip-h">iter ${itv === null ? i : Math.round(itv)}</div>`;
  for (const s of series) {
    const v = seriesRawValue(s, i);
    if (typeof s.fn === "function" && v === null) continue;    // 派生线：算不出来就不占一行
    html += `<div class="tip-r"><span>${esc(s.l || s.k)}</span><b>${compact(v === null ? null : v * (s.s || 1))}</b></div>`;
  }
  // 面板额外想让你看到的量（例：奖励图里的 β_eff / dose_std / Σ|r_aux|）
  for (const e of p.def.tipExtra || []) {
    if (e.need && !e.need.some((k) => _has2(k))) continue;     // 该 run 没有相关键 ⇒ 不占一行
    const v = typeof e.fn === "function" ? e.fn(i) : val(i, e.k);
    if (typeof e.fn !== "function" && !_has2(e.k)) continue;   // 该 run 没这个字段 ⇒ 不占一行
    html += `<div class="tip-r"><span>${esc(e.l || e.k)}</span><b>${compact(v === null ? null : v * (e.s || 1))}</b></div>`;
  }
  html += `<div class="tip-r"><span>决策 / 局</span><b>${f0(val(i, "decisions"))} / ${f0(val(i, "games"))}</b></div>`;
  tip.innerHTML = html;
  tip.classList.remove("hidden");

  const r = tip.getBoundingClientRect();
  let x = mouse.x + 14, y = mouse.y + 14;
  if (x + r.width > window.innerWidth - 8) x = Math.max(8, mouse.x - r.width - 14);
  if (y + r.height > window.innerHeight - 8) y = Math.max(8, mouse.y - r.height - 14);
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}

/* ============ 概览卡片 ============ */
function renderCards() {
  const host = $("#cards");
  const st = state.stats;
  if (!st) {
    host.innerHTML = "";
    return;
  }
  const it = st.iters_done || 0;
  const total = state.total;
  const pct = total ? Math.min(100, (100 * it) / total) : 0;
  const age = st.age_s;

  const cards = [];

  // 采样阶段的**实时进度**（训练器每完成一局/一块写一次 <run>/live.json；90 s 没更新就当没有）
  const liveCard = (() => {
    const L = state.live;
    if (!L || !isNum(L.total) || L.total <= 0) return "";
    const done = Math.min(isNum(L.done) ? L.done : 0, L.total);
    const lpct = (100 * done) / L.total;
    const phase = L.phase || "rollout";
    const what = phase === "rollout" ? "采样中"
      : phase === "assemble" ? "采样完·组装/写入"
        : phase === "update" ? "更新中" : "";
    const head = `本轮${isNum(L.iter) ? ` · iter ${Math.round(L.iter)}` : ""}${what ? ` · ${what}` : ""}`;
    const el = isNum(L.elapsed_s) ? dur(L.elapsed_s) : "—";
    const eta = phase === "rollout" && isNum(L.eta_s) ? ` · 剩约 ${dur(L.eta_s)}` : "";
    return `<div class="card live"><div class="k">${head}</div>
      <div class="v">${f0(done)}/${f0(L.total)} <small>局 · ${lpct.toFixed(0)}%</small></div>
      <div class="bar"><i style="width:${lpct.toFixed(2)}%"></i></div>
      <div class="k" style="margin-top:2px">已 ${el}${eta}${isNum(L.age_s) ? ` · ${ago(L.age_s)}更新` : ""}</div></div>`;
  })();
  if (liveCard) cards.push(liveCard);

  cards.push(`
    <div class="card">
      <div class="k">进度</div>
      <div class="v">${total ? `${it}/${total} <small>${pct.toFixed(1)}%</small>` : `${it} iter <small>总数未知</small>`}</div>
      <div class="bar"><i style="width:${pct.toFixed(2)}%"></i></div>
    </div>`);

  if (state.kind === "position") {
    const i = state.rows.length - 1;
    const npos = val(i, "n_position");
    const ck = state.ckpts[state.ckpts.length - 1];
    cards.push(`<div class="card"><div class="k">位置更新（最新 iter）</div>
      <div class="v">${f0(npos)}</div>
      <div class="k">占双方总决策 ${f2(val(i, "calc.position_pct"))}%</div></div>`);
    cards.push(`<div class="card"><div class="k">ETA</div>
      <div class="v">${st.eta_s ? dur(st.eta_s) : "—"}</div>
      <div class="k">每 iter ≈ ${dur(st.per_iter_avg_s)}</div></div>`);
    cards.push(`<div class="card"><div class="k">状态</div><div class="v">${ago(age)}</div>
      <div class="k">非法动作 ${f0(val(i, "illegal"))} · epoch0 误差 ${compact(val(i, "ratio_epoch0_logerr"))}</div></div>`);
    cards.push(`<div class="card"><div class="k">ckpt</div><div class="v">${state.ckptCount} 个</div>
      <div class="k">${ck ? `${esc(ck.name)} · ${ck.mb} MB · ${ago(ck.age_s)}` : "还没有"}</div></div>`);
    cards.push(`<div class="card"><div class="k">决策数</div><div class="v">${f0(st.decisions_total)}</div>
      <div class="k">每 iter ${f0(val(i, "decisions"))} · ${f0(val(i, "games"))} 局</div></div>`);
    host.innerHTML = cards.join("");
    return;
  }

  if (state.kind === "leaf") {
    // ── 叶子评分 PPO（ppo_leaf_train.py，2026-12-14）──
    const i = state.rows.length - 1;
    const ck = state.ckpts[state.ckpts.length - 1];
    cards.push(`<div class="card good"><div class="k">训练胜率（最新 iter）</div>
      <div class="v">${f1(val(i, "calc.win_rate_pct"))}% <small>${f0(val(i, "wins"))}/${f0(val(i, "games"))} 胜</small></div>
      <div class="k">血差 ${f2(val(i, "hp_diff"))} · 含采样温度，非贪心评测</div></div>`);
    cards.push(`<div class="card"><div class="k">候选叶 / 根</div>
      <div class="v">${f1(val(i, "mean_candidates"))}</div>
      <div class="k">p95 ${f0(val(i, "p95_candidates"))} · max ${f0(val(i, "max_candidates"))} · ${f0(val(i, "leaves"))} 叶</div></div>`);
    // 用户要求（2026-12-14）：「决策数」和「贪心改动作」两张卡从顶部卡片栏删掉
    // （信息没丢：决策/局在数字表 col，改动作% / 跨类% 在数字表 + 「贪心改动作」那张图里）
    cards.push(`<div class="card"><div class="k">ETA</div>
      <div class="v">${st.eta_s ? dur(st.eta_s) : "—"}</div>
      <div class="k">每 iter ≈ ${dur(st.per_iter_avg_s)}</div></div>`);
    cards.push(`<div class="card ${total && it >= total ? "good" : ""}"><div class="k">状态${total && it >= total ? "（已跑完）" : ""}</div>
      <div class="v">${ago(age)}</div>
      <div class="k">可训练 ${f0(val(i, "active"))}/${f0(val(i, "decisions"))} · 回退 ${f0(val(i, "fallback"))}</div></div>`);
    cards.push(`<div class="card"><div class="k">ckpt</div><div class="v">${state.ckptCount} 个</div>
      <div class="k">${ck ? `${esc(ck.name)} · ${ck.mb} MB · ${ago(ck.age_s)}` : "还没有"}</div></div>`);
    host.innerHTML = cards.join("");
    return;
  }

  if (state.kind === "tree") {
    // ── 树搜索 PPO（ppo_tree_train.py，2026-12-17）──
    const i = state.rows.length - 1;
    const ck = state.ckpts[state.ckpts.length - 1];
    cards.push(`<div class="card"><div class="k">P0 胜率（最新 iter）</div>
      <div class="v">${f1(val(i, "calc.win_rate_pct"))}% <small>${f0(val(i, "wins"))}/${f0(val(i, "games"))} 胜</small></div>
      <div class="k">血差 ${f2(val(i, "hp_diff"))} · 自对弈，含采样温度</div></div>`);
    cards.push(`<div class="card"><div class="k">改动作（vs 访问次数贪心）</div>
      <div class="v">${f1(val(i, "calc.sample_changed_pct"))}% <small>采样</small></div>
      <div class="k">Q argmax ${f1(val(i, "calc.q_changed_pct"))}% · 强制步 ${f1(val(i, "calc.forced_pct"))}%</div></div>`);
    cards.push(`<div class="card"><div class="k">ETA</div>
      <div class="v">${st.eta_s ? dur(st.eta_s) : "—"}</div>
      <div class="k">每 iter ≈ ${dur(st.per_iter_avg_s)}</div></div>`);
    cards.push(`<div class="card ${total && it >= total ? "good" : ""}"><div class="k">状态${total && it >= total ? "（已跑完）" : ""}</div>
      <div class="v">${ago(age)}</div>
      <div class="k">可训练 ${f0(val(i, "active"))}/${f0(val(i, "decisions"))} · 平均金币 ${f1(val(i, "mean_gold"))}</div></div>`);
    cards.push(`<div class="card"><div class="k">ckpt</div><div class="v">${state.ckptCount} 个</div>
      <div class="k">${ck ? `${esc(ck.name)} · ${ck.mb} MB · ${ago(ck.age_s)}` : "还没有"}</div></div>`);
    host.innerHTML = cards.join("");
    return;
  }

  cards.push(`
    <div class="card">
      <div class="k">决策数</div>
      <div class="v">${f0(st.decisions_total)}</div>
      <div class="k" style="margin-top:2px">最近 ${f0(st.speed_last)}/s · 均 ${f0(st.speed_avg)}/s</div>
    </div>`);

  cards.push(`
    <div class="card">
      <div class="k">ETA</div>
      <div class="v">${st.eta_s ? `${dur(st.eta_s)} <small>约 ${clock(st.last_write_ts + st.eta_s)}</small>` : "—"}</div>
      <div class="k" style="margin-top:2px">每 iter ≈ ${dur(st.per_iter_avg_s)}</div>
    </div>`);

  const done = total && it >= total;
  const warns = done ? "good" : age > 600 ? (age > 3600 ? "bad" : "warn") : "";
  const statusNote = done ? "（已跑完）" : warns ? "（>10 分钟无更新，可能卡住/休眠）" : "";
  cards.push(`
    <div class="card ${warns}">
      <div class="k">状态${statusNote}</div>
      <div class="v">${done ? "已完成全部 iter" : ago(age)}</div>
      <div class="k" style="margin-top:2px">开始于 ${clock(st.started_ts)}</div>
    </div>`);

  const ck = state.ckpts[state.ckpts.length - 1];
  cards.push(`
    <div class="card">
      <div class="k">ckpt</div>
      <div class="v">${state.ckptCount} 个</div>
      <div class="k" style="margin-top:2px">${ck ? `${esc(ck.name)} · ${ck.mb} MB · ${ago(ck.age_s)}` : "还没有"}</div>
    </div>`);

  const dpg = averageOf((r) => (r.games ? r.decisions / r.games : null), state.rows.length, 3);
  cards.push(`
    <div class="card">
      <div class="k">局长度（最近 3 iter 均）</div>
      <div class="v">${dpg === null ? "—" : Math.round(dpg) + " <small>决策/局</small>"}</div>
      <div class="k" style="margin-top:2px">共 ${f0(val(state.rows.length - 1, "games"))} 局/iter</div>
    </div>`);

  host.innerHTML = cards.join("");
}

function averageOf(fn, n, k) {
  if (!n) return null;
  let s = 0, c = 0;
  for (let i = Math.max(0, n - k); i < n; i++) {
    const v = fn({
      games: val(i, "games"),
      decisions: val(i, "decisions"),
    });
    if (v !== null && Number.isFinite(v)) {
      s += v;
      c++;
    }
  }
  return c ? s / c : null;
}

/* ============ 数字表 ============ */
//: 动作类模式只有"总耗时"、没有 rollout/update 拆分时才补这一列；有拆分就不显示（用户要求：
//: `每iter` ≈ rollout + update，两列已经在旁边了，再来一列是冗余）。
const ITER_TIME_COL = {
  k: "wall_iter_s", h: "每iter", f: secText,
  title: "该 iter 的总墙钟（rollout + update + 存盘）；这一个 run 的 jsonl 没有 rollout/update 拆分，所以才补这一列",
};
const TABLE_COLS = [
  { k: "iter", h: "iter", f: (v) => (isNum(v) ? String(Math.round(v)) : "—") },
  { k: "wall_rollout_s", h: "rollout", f: (v) => f1(v) + "s" },
  { k: "wall_train_s", h: "update", f: (v) => f1(v) + "s" },
  { k: "decisions", h: "决策", f: f0 },
  { k: "calc.decisions_per_game", h: "决策/局", f: (v) => (isNum(v) ? v.toFixed(0) : "—") },
  { k: "entropy", h: "ent", f: f3 },
  { k: "calc.hold_pct", h: "HOLD%", f: f1 },
  { k: "calc.build_pct", h: "建%", f: f1 },
  { k: "calc.downgrade_pct", h: "拆%", f: f1 },
  // 升级% 拆成"升L1 / 升L2 / 类13"（basic = 0 级）。三列之和 = 原来的 升级%；
  // 分类维度是**目标塔型**：< 10 = L1，≥ 10 = L2。类 13 是**歧义类**（同一类号可能落成
  // basic→Producer(L1) 或 Producer→Producer+(L2)，24 类空间没有 PRODUCER 的独立通道），
  // 所以单列、**不计入** L1/L2。
  { k: "calc.upgrade_l1_pct", h: "升L1%", f: f2, title: "目标塔型 < 10 的升级（HEAVY/QUICK/MORTAR，类 1/5/9）占决策比" },
  { k: "calc.upgrade_l2_pct", h: "升L2%", f: f2, title: "目标塔型 ≥ 10 的升级（HEAVY+..MEDIC，类 2/3/4/6/7/8/10/11/12/14/15）占决策比" },
  { k: "calc.upgrade_ambig_pct", h: "类13%", f: f2, title: "歧义类 13（混合）：basic→Producer 是 L1（60 金）、Producer→Producer+ 是 L2（200 金），同一个类号分不开 ⇒ 不计入 L1/L2" },
  { k: "calc.lightning_pct", h: "闪%", f: f2 },
  // 其他动作% = 18 EMP / 19 偏转 / 20 急避 / 21 基地产速 / 22 基地产蚁（剩下没单列的 5 个类）。
  // 加上 HOLD/建/拆/升L1/升L2/类13/闪 ⇒ 正好铺满 24 类，各项之和 = 100%。
  { k: "calc.other_pct", h: "其他%", f: f2, title: "其他动作（EMP 18 / 偏转 19 / 急避 20 / 基地产速 21 / 基地产蚁 22）占决策比；与 HOLD/建/拆/升L1/升L2/类13/闪 合起来铺满 24 类 = 100%" },
  { k: "gates_pass", h: "闸门", f: (v) => (isNum(v) ? String(Math.round(v)) : "—") },
];

const POSITION_TABLE_COLS = [
  { k: "iter", h: "iter", f: f0 },
  { k: "games", h: "局", f: f0 },
  { k: "decisions", h: "决策", f: f0 },
  // 每 iter 耗时：jsonl 有 `wall_iter_s` 就用它；没有的话后端用相邻 ckpt 的 mtime 差值推算（表注会说明来源）
  { k: "wall_iter_s", h: "每iter", f: secText,
    title: "该 iter 的墙钟耗时（采样 + 更新 + 存盘）；来源见表格下方注释" },
  { k: "n_position", h: "位置更新", f: f0 },
  { k: "calc.position_pct", h: "位置%", f: f2 },
  { k: "entropy", h: "位置熵", f: f3 },
  { k: "approx_kl", h: "KL", f: compact },
  { k: "clip_frac", h: "clip", f: f3 },
  { k: "ratio_epoch0_logerr", h: "epoch0误差", f: compact },
  { k: "illegal", h: "非法", f: f0 },
  { k: "pos.0.n", h: "建塔", f: f0 },
  { k: "pos.16.n", h: "降级", f: f0 },
  { k: "pos.17.n", h: "闪电", f: f0 },
];

/** 这次显示哪些列：
 *  · 位置模式 ⇒ 固定 `POSITION_TABLE_COLS`（那张表本来就没有 rollout/update）；
 *  · 叶子模式（ppo_leaf）⇒ `LEAF_TABLE_COLS`；
 *  · 动作类模式 ⇒ `TABLE_COLS`；**只有当这个 run 没有 rollout/update 拆分时**才补一列 `每iter`
 *    （有拆分就不补 —— 用户要求：`每iter` ≈ rollout+update，三列并排是冗余）。
 */
function tableColsFor() {
  if (state.kind === "position") return POSITION_TABLE_COLS;
  if (state.kind === "leaf") return LEAF_TABLE_COLS;
  if (state.kind === "tree") return TREE_TABLE_COLS;
  const hasSplit = state.IX["wall_rollout_s"] !== undefined && state.IX["wall_train_s"] !== undefined;
  if (hasSplit) return TABLE_COLS;
  const cols = TABLE_COLS.slice();
  cols.splice(1, 0, ITER_TIME_COL);          // 插在 iter 后面
  return cols;
}

function renderTable() {
  const table = $("#table");
  const thead = table.querySelector("thead");
  const tbody = table.querySelector("tbody");
  const wrap = table.parentElement;
  const rows = state.rows;
  const tableCols = tableColsFor();

  const keepTop = wrap.scrollTop;
  const atBottom = keepTop + wrap.clientHeight >= wrap.scrollHeight - 12;

  thead.innerHTML = "<tr>" + tableCols.map((c) =>
    `<th${c.title ? ` title="${esc(c.title)}"` : ""}>${esc(c.h)}</th>`).join("") + "</tr>";

  if (!rows.length) {
    tbody.innerHTML = "";
    $("#table-note").textContent = "";
    closeBucketPop();
    return;
  }

  const count = state.nRows > 0 ? Math.min(state.nRows, rows.length) : rows.length;
  const start = rows.length - count;
  const sel = state.selIdx >= 0 ? Math.min(state.selIdx, rows.length - 1) : -1;
  // 每 iter 耗时的中位数（只统计**当前显示的行**）——用来标出"异常慢"的 iter（重启/换 ckpt/卡住）
  const wallVals = [];
  for (let i = start; i < rows.length; i++) {
    const w = val(i, "wall_iter_s");
    if (isNum(w) && w > 0) wallVals.push(w);
  }
  wallVals.sort((a, b) => a - b);
  const wallMed = wallVals.length >= 3 ? wallVals[Math.floor(wallVals.length / 2)] : null;
  const html = [];
  for (let i = start; i < rows.length; i++) {
    const cls = [];
    if (i === rows.length - 1) cls.push("last");
    if (i === sel) cls.push("sel");
    const cells = tableCols.map((c) => {
      const v = val(i, c.k);
      const txt = c.f(v);
      // 「点数字看桶内每个类」：动作类模式用 `class_hist`；叶子模式（leaf）用 `actions.<cls>`
      // （该 iter 各动作类被选次数，jsonl 里有）⇒ 两种模式都能弹（见 `bucketCounts`）。
      // 位置模式没有类占比（它的 calc.* 是位置样本数）⇒ 不弹。
      const bk = state.kind !== "position" ? BUCKETS[c.k] : null;
      if (bk) {
        return `<td class="bk" data-i="${i}" data-bk="${esc(c.k)}" title="点一下看「${esc(bk.h)}」桶里每个类各多少">${txt}</td>`;
      }
      // 慢 iter：> 中位数 1.8× 且差值 > 15 s（避免小数值抖动误报）
      if (c.k === "wall_iter_s" && wallMed && isNum(v) && v > wallMed * 1.8 && v - wallMed > 15) {
        const ratio = (v / wallMed).toFixed(1);
        return `<td class="slow" title="比本次显示的 iter 中位数（${secText(wallMed)}）慢 ${ratio}×：可能是重启 / 续训 / 卡住">${txt}</td>`;
      }
      return `<td>${txt}</td>`;
    }).join("");
    html.push(`<tr data-i="${i}"${cls.length ? ` class="${cls.join(" ")}"` : ""}>${cells}</tr>`);
  }
  tbody.innerHTML = html.join("");
  // 跟最新行时自动滚到底（新 iter 一进来就能看到），否则保持用户自己的滚动位置
  wrap.scrollTop = atBottom ? wrap.scrollHeight : keepTop;

  // 『每iter』的说明**只在这列真的显示时**才附上（有 rollout/update 拆分的 run 不显示这列）
  const showIterTime = tableCols.some((c) => c.k === "wall_iter_s");
  const wallNote = !showIterTime ? ""
    : state.wallSource === "ckpt"
      ? "『每iter』= 相邻 ckpt 的 mtime 差值推算（该 run 的 train.jsonl 没记 wall_iter_s），±存盘耗时；第一个 iter 没有前一个 ckpt ⇒ —"
      : (state.wallSource === "jsonl" ? "『每iter』= train.jsonl 的 wall_iter_s（精确）"
        : "『每iter』该 run 拿不到（既没 wall_iter_s 也没 ckpt 序列）");
  const base = state.kind === "position"
    ? `第 ${start + 1}–${rows.length} 行 / 共 ${rows.length} iter；位置更新只来自轮换的训练座位；建塔/降级/闪电是位置样本数，不是动作类占比`
    : state.kind === "tree"
      ? `第 ${start + 1}–${rows.length} 行 / 共 ${rows.length} iter · 树搜索 PPO（ppo_tree，quiet-PUCT）：根保留的具体动作按 Q 做温度 1 的 softmax 采样，部署按访问次数贪心`
        + "；『采样改%』= 按 Q softmax 采到的动作 ≠ 访问贪心 的决策占比；『Q改%』= 根上 Q 的 argmax ≠ 访问贪心 的占比；"
        + "『可训练』= active（有可训练根的决策）；『升级%』= 类 1..15 合并（actions 只按 24 类计数，不分目标塔型）；行为构成六项合计 100%"
      : state.kind === "leaf"
      ? `第 ${start + 1}–${rows.length} 行 / 共 ${rows.length} iter · 叶子评分 PPO（ppo_leaf）：冻结动作网给合法 Top-2 类 → 全部候选落点各做一次静默 H16 → 冻结 critic 打底 b + 可训练修正 fθ → 联合概率 P(类)·P(位置|类) 采样`
        + "；『可训练』= active（去掉全终局/单候选的强制步）；『叶/根』= 每个根平均候选叶数；『改动作%』= 新分数 argmax 与零修正 argmax 不同的比例（同根比较）；『行为构成』由 actions 被选次数换算，合计 100%"
      : `第 ${start + 1}–${rows.length} 行 / 共 ${rows.length} iter（点行看右侧明细；点**数字**看这个桶里每个类各多少；图表里有 ${state.cols.length} 个指标可选）`
        + "；升L1%/升L2% 按目标塔型判等级（<10 / ≥10）；类13% 是歧义类（basic→Producer 与 Producer→Producer+ 共用一个类号），不计入 L1/L2"
        + "；HOLD+建+拆+升L1+升L2+类13+闪+其他 = 100%";
  $("#table-note").textContent = wallNote ? `${base}；${wallNote}` : base;

  if (pop.el && pop.key) refreshBucketPop();      // 弹着的时候刷新一下数字（不重建 DOM 骨架）
  refreshRowDetail();                             // 行详情窗同理（窗口跟着数据走）
}

/* ============ 桶内明细：点数字弹出「这个桶里每个类各多少」 ============ */
// 类号短名，照 `code/my_ai/az_intent/ppo_v3_pos.py: CLASS_SHORT`（改那边记得同步这里）
const CLS_NAME = [
  "BUILD_BASIC", "UP_HEAVY", "UP_HEAVY_PLUS", "UP_ICE", "UP_BEWITCH",
  "UP_QUICK", "UP_QUICK_PLUS", "UP_DOUBLE", "UP_SNIPER", "UP_MORTAR",
  "UP_MORTAR_PLUS", "UP_PULSE", "UP_MISSILE", "UP_PRODUCER_FAST",
  "UP_PRODUCER_SIEGE", "UP_PRODUCER_MEDIC", "DOWNGRADE", "LIGHTNING",
  "EMP", "DEFLECTOR", "EVASION", "UP_BASE_SPEED", "UP_BASE_ANT", "HOLD",
];
//: 哪些列是"类的集合"⇒ 点数字能看桶内明细。集合口径与 `check_progress_web.UPGRADE*_CLASSES` 一致。
const BUCKETS = {
  "calc.hold_pct": { h: "HOLD", cls: [23] },
  "calc.build_pct": { h: "建", cls: [0] },
  "calc.downgrade_pct": { h: "拆", cls: [16] },
  "calc.upgrade_l1_pct": { h: "升L1", cls: [1, 5, 9] },
  "calc.upgrade_l2_pct": { h: "升L2", cls: [2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15] },
  "calc.upgrade_ambig_pct": { h: "类13", cls: [13] },
  "calc.lightning_pct": { h: "闪", cls: [17] },
  "calc.other_pct": { h: "其他", cls: [18, 19, 20, 21, 22] },
  // 叶子评分 PPO（leaf）：只有合并的 升级% = 类 1..15（它的 actions 只按 24 类计数，
  // 没有"目标塔型"信息 ⇒ 拆不出 升L1/升L2/类13）。动作类模式不显示这一列，加了不影响它。
  "calc.upgrade_pct": { h: "升级", cls: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] },
};
const pop = { el: null, key: null, iter: -1 };   // 当前打开的那个（key = "i|列名"）

/** 该 iter 的 24 类计数取值函数 `(cls) => n`：
 *  · 动作类模式 = `class_hist`（24 桶直方图）；
 *  · 叶子评分 PPO（leaf）= `actions.<cls>` 列（该 iter 各动作类被选次数，和 == decisions）。
 *    这是 jsonl 里 `actions` 字典展开出来的列（v1.21 起 payload 就有），所以桶内明细也能画。
 *  没有数据 ⇒ null（浮层显示"没有 …"）。 */
function bucketCounts(i) {
  if (state.kind === "leaf" || state.kind === "tree") {
    if (!state.cols.some((k) => k.startsWith("actions."))) return null;
    return (c) => val(i, "actions." + c) || 0;
  }
  const h = (state.classHist || [])[i];
  if (!h) return null;
  return (c) => h[c] || 0;
}

function _popEl() {
  if (!pop.el) {
    pop.el = document.createElement("div");
    pop.el.id = "bucketpop";
    pop.el.className = "bpop";
    pop.el.style.display = "none";
    document.body.appendChild(pop.el);
    document.addEventListener("click", (e) => {          // 点外面就关
      if (pop.el.style.display === "none") return;
      if (e.target.closest("#bucketpop") || e.target.closest("td.bk")) return;
      closeBucketPop();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      closeBucketPop();
      if (typeof closeRowDetail === "function") closeRowDetail();   // 行详情窗也一起关
    });
    // 滚动时**跟随**锚点（而不是关闭）：面板自己也会 `wrap.scrollTop = …`，关掉会让浮层每次刷新就消失
    document.querySelector(".tablewrap").addEventListener("scroll", () => {
      if (!pop.el || pop.el.style.display === "none" || !pop.key) return;
      const [iStr, key] = pop.key.split("|");
      const td = document.querySelector(`#table tbody td.bk[data-i="${iStr}"][data-bk="${key}"]`);
      if (!td) { closeBucketPop(); return; }
      const r = td.getBoundingClientRect();
      const wr = document.querySelector(".tablewrap").getBoundingClientRect();
      if (r.bottom < wr.top || r.top > wr.bottom) { closeBucketPop(); return; }   // 锚点滚出视野才关
      placeBucketPop(td);
    });
  }
  return pop.el;
}

function bucketPopHtml(i, key) {
  const b = BUCKETS[key];
  const d = Math.max(1, Number(val(i, "decisions")) || 0);
  const itv = val(i, "iter");
  const cnt = bucketCounts(i);          // 动作类 = class_hist；叶子模式 = actions.<cls>
  if (!b || !cnt) {
    const what = (state.kind === "leaf" || state.kind === "tree") ? "actions.* 计数" : "class_hist";
    return `<div class="bpop-h">iter ${itv} · ${esc(b ? b.h : key)}</div><div class="bpop-r">没有 ${what}</div>`;
  }
  let tot = 0;
  for (const c of b.cls) tot += cnt(c);
  const rows2 = b.cls.map((c) => {
    const n = cnt(c);
    const pctD = 100 * n / d;
    return `<tr${n ? "" : ' class="z"'}>` +
      `<td>${c}</td><td class="nm">${esc(CLS_NAME[c] || "?")}</td>` +
      `<td class="num">${n.toLocaleString("en-US")}</td>` +
      `<td class="num">${pctD.toFixed(pctD < 0.01 && n > 0 ? 4 : 3)}%</td>` +
      `<td class="num">${tot ? (100 * n / tot).toFixed(1) + "%" : "—"}</td></tr>`;
  }).join("");
  const src = state.kind === "leaf" ? "leaf · actions 被选次数（含强制步）"
    : state.kind === "tree" ? "tree · actions 被选次数" : "";
  // 24 类合计（只有它 ≠ 决策数时才在脚注里额外提一下）
  let all = 0;
  if (state.kind === "leaf" || state.kind === "tree") {
    for (const k of state.cols) if (k.startsWith("actions.")) all += val(i, k) || 0;
  } else {
    const h = (state.classHist || [])[i];
    all = h ? h.reduce((a, x) => a + x, 0) : 0;
  }
  return `<div class="bpop-h">iter ${Math.round(itv)} · <b>${esc(b.h)}</b> 桶内明细` +
    `<span class="bpop-sub">类 ${b.cls.join("/")}${src ? " · " + src : ""}</span></div>` +
    `<table class="bpop-t"><thead><tr><th>类</th><th>名称</th><th>次数</th><th>占决策</th><th>占桶</th></tr></thead>` +
    `<tbody>${rows2}</tbody></table>` +
    `<div class="bpop-f">合计 <b>${tot.toLocaleString("en-US")}</b> 次 · 占决策 ${(100 * tot / d).toFixed(3)}%` +
    `<span class="dim">（该 iter 共 ${d.toLocaleString("en-US")} 决策${all && all !== d ? `，24 类合计 ${all.toLocaleString("en-US")} 次` : ""}；灰行 = 0 次）</span></div>`;
}

function placeBucketPop(td) {
  const el = _popEl();
  const r = td.getBoundingClientRect();
  el.style.display = "block";     // 桶内明细是普通块（不是 flex）
  const w = el.offsetWidth, hh = el.offsetHeight;
  let left = r.left, top = r.bottom + 6;
  if (left + w > window.innerWidth - 8) left = Math.max(8, window.innerWidth - w - 8);
  if (top + hh > window.innerHeight - 8) top = Math.max(8, r.top - hh - 6);   // 下面放不下就翻到上面
  el.style.left = `${left}px`;
  el.style.top = `${top}px`;
}

function toggleBucketPop(td, i, key) {
  if (pop.key === `${i}|${key}` && pop.el && pop.el.style.display !== "none") { closeBucketPop(); return; }
  pop.key = `${i}|${key}`;
  pop.iter = i;
  const el = _popEl();
  el.innerHTML = bucketPopHtml(i, key);
  placeBucketPop(td);
}

function refreshBucketPop() {
  if (!pop.key) return;
  const [iStr, key] = pop.key.split("|");
  const i = parseInt(iStr, 10);
  if (!BUCKETS[key] || i < 0 || i >= state.rows.length) { closeBucketPop(); return; }
  const el = _popEl();
  el.innerHTML = bucketPopHtml(i, key);
  const td = document.querySelector(`#table tbody td.bk[data-i="${i}"][data-bk="${key}"]`);
  if (td) placeBucketPop(td);
}

function closeBucketPop() {
  if (pop.el) pop.el.style.display = "none";
  pop.key = null;
}

/* ============ iter 详情窗：点表格的**行**（任意位置）弹出 ============
   内容：① 金币（分位数 + 直方图 + 90/200 门槛线）② goal-bias 状态（+ p_eff/η 退火折线）
        ③ 低频动作奖励状态（+ β/剂量折线 + [10,25] 目标带）④ 该 iter 抽到哪些目标类（按类名）
   缺字段就优雅降级：整块标"该 run 无此字段"，不报错。 */
const DET = { el: null, iter: -1, skipEvt: null };
//: 金币直方图的桶（与 `ppo_v3_collect` 里 `coins_hist` 的 bins 一致）。
//: 新 run 6 桶（2026-12-13 起，把 200+ 拆成 200-260 / 260+）；老 run 5 桶（末尾 200+）。
//: 具体用哪套由 `coinHistSvg` 按 `hist.length` 决定。
//: 门槛线：闪电 90 / 二级塔 200 / **连升两级 260**（`need260` ⇒ 只有在数据里有 6 桶时才画）。
const COIN_GATES = [{ v: 90, l: "⚡闪电 90" }, { v: 200, l: "L2 塔 200" },
  { v: 260, l: "连升两级 260", need260: true }];

function _detEl() {
  if (!DET.el) {
    DET.el = document.createElement("div");
    DET.el.id = "rowdetail";
    DET.el.className = "rdet";
    DET.el.style.display = "none";
    document.body.appendChild(DET.el);
    DET.el.addEventListener("click", (e) => {           // 点窗内的 × 关掉
      if (e.target.closest(".rdet-close")) { closeRowDetail(); e.stopPropagation(); }
    });
    // 点窗口**外面**也关（和"点数字"的小窗一致）。两个例外：
    //   · `DET.skipEvt`：就是"点表格行"的那一次事件 —— 开/关由行自己的 handler 决定，别在这儿抢
    //     （用**事件对象本身**判断，不用计时器：同步连点也不会误判）
    //   · 点在窗内（看内容、拖滚动条）不关
    document.addEventListener("click", (e) => {
      if (!DET.el || DET.el.style.display === "none") return;
      if (e === DET.skipEvt) return;
      if (e.target.closest("#rowdetail")) return;
      closeRowDetail();
    });
    // Esc 自己也能关（不能指望"点数字"那个浮层的 keydown —— 人家可能从没被创建过）
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && DET.el && DET.el.style.display !== "none") closeRowDetail();
    });
  }
  return DET.el;
}

function _has(k) { return state.IX[k] !== undefined; }
function _val(k) { return _has(k) ? val(DET.iter, k) : null; }
function _meta(k) { const m = (state.meta || [])[DET.iter] || {}; return m[k]; }
function _fmt(v, nd) {
  if (v === null || v === undefined || v === "" || (typeof v === "number" && !isFinite(v))) return "—";
  if (typeof v === "boolean") return v ? "开" : "关";
  if (typeof v !== "number") return String(v);
  return nd === 0 ? String(Math.round(v)) : v.toFixed(nd);
}
/** 一个"指标格"：没有该字段 ⇒ 显示 —，title 说明。（`k` 用于判断字段存在） */
function _cell(label, k, nd, unit) {
  const has = _has(k);
  const v = has ? val(DET.iter, k) : null;
  const txt = has ? `${_fmt(v, nd)}${unit || ""}` : "—";
  return `<span class="rdet-kv${has ? "" : " miss"}"${has ? "" : ' title="该 run 无此字段"'}>` +
    `<i>${esc(label)}</i><b>${esc(txt)}</b></span>`;
}
function _seriesUpTo(k) {
  const out = [];
  for (let j = 0; j <= DET.iter; j++) {
    const v = _has(k) ? val(j, k) : null;
    out.push(v === null || v === undefined || !isFinite(v) ? null : Number(v));
  }
  return out;
}
/** 迷你折线：series = [{ys, color, label}]；band = [lo, hi] 画两条虚线 */
function miniChart(series, opts) {
  const W = 520, H = 64, L = 40, R = 10, T = 10, B = 14;
  // 只画真正有数据的序列（该 run 缺某字段时，别留一条空线/别把 y 轴拉歪）
  series = series.filter((s) => s.ys.some((y) => y !== null));
  if (!series.length) return "";
  const band = (opts && opts.band) || null;
  const all = [];
  for (const s of series) for (const y of s.ys) if (y !== null) all.push(y);
  if (band) all.push(band[0], band[1]);
  if (!all.length) return "";
  let mn = Math.min(...all), mx = Math.max(...all);
  if (mn === mx) { mn -= 1; mx += 1; }
  const pad = (mx - mn) * 0.12; mn -= pad; mx += pad;
  // 同样按"整条轴"决定格式（只有上下两个标签，但 978/986/1.0k 混排一样难看）
  const ft = makeTickFmt(mn, mx);
  const n = Math.max(1, series[0].ys.length);
  const X = (i) => L + (n <= 1 ? (W - L - R) / 2 : (W - L - R) * i / (n - 1));
  const Y = (v) => T + (H - T - B) * (1 - (v - mn) / (mx - mn));
  let g = `<line x1="${L}" y1="${Y(mx - pad).toFixed(1)}" x2="${W - R}" y2="${Y(mx - pad).toFixed(1)}" stroke="#232d38"/>`;
  g += `<line x1="${L}" y1="${(H - B).toFixed(1)}" x2="${W - R}" y2="${(H - B).toFixed(1)}" stroke="#232d38"/>`;
  g += `<text x="${L - 5}" y="${(Y(mx - pad) + 3).toFixed(1)}" fill="#6b7b8b" font-size="9" text-anchor="end">${esc(ft(mx - pad))}</text>`;
  g += `<text x="${L - 5}" y="${(H - B + 3).toFixed(1)}" fill="#6b7b8b" font-size="9" text-anchor="end">${esc(ft(mn + pad))}</text>`;
  if (band) {
    for (const v of band) {
      if (v < mn || v > mx) continue;
      g += `<line x1="${L}" y1="${Y(v).toFixed(1)}" x2="${W - R}" y2="${Y(v).toFixed(1)}" stroke="#e0b341" stroke-dasharray="3 3" opacity="0.7"/>`;
      g += `<text x="${W - R - 2}" y="${(Y(v) - 2).toFixed(1)}" fill="#e0b341" font-size="8.5" text-anchor="end">${esc(String(v))}</text>`;
    }
  }
  for (const s of series) {
    let seg = [];
    const flush = () => {
      if (seg.length > 1) g += `<polyline fill="none" stroke="${s.color}" stroke-width="1.4" points="${seg.join(" ")}"/>`;
      seg = [];
    };
    s.ys.forEach((y, i) => { if (y === null) flush(); else seg.push(`${X(i).toFixed(1)},${Y(y).toFixed(1)}`); });
    flush();
    const lastI = s.ys.map((y, i) => (y === null ? -1 : i)).filter((i) => i >= 0).pop();
    if (lastI !== undefined && lastI >= 0) {
      g += `<circle cx="${X(lastI).toFixed(1)}" cy="${Y(s.ys[lastI]).toFixed(1)}" r="2.2" fill="${s.color}"/>`;
    }
  }
  g += `<text x="${L}" y="${H - 4}" fill="#6b7b8b" font-size="9">iter 0</text>`;
  g += `<text x="${W - R}" y="${H - 4}" fill="#6b7b8b" font-size="9" text-anchor="end">iter ${DET.iter}</text>`;
  const legend = series.map((s) => `<span class="rdet-lg"><i style="background:${s.color}"></i>${esc(s.label)}</span>`).join("");
  return `<div class="rdet-lgbox">${legend}</div><svg viewBox="0 0 ${W} ${H}" class="rdet-svg">${g}</svg>`;
}
function fmtShort(v) {
  const a = Math.abs(v);
  if (a >= 1000) return (v / 1000).toFixed(1) + "k";
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return v.toFixed(2);
  return v.toPrecision(2);
}
/** 金币直方图（5 或 6 桶）+ 90 / 200 / 260 门槛线
 *
 *  6 桶（新 run，2026-12-13 起）：<50 / 50-100 / 100-150 / 150-200 / 200-260 / 260+
 *  5 桶（老 run）：末尾那一桶是 200+，**没有 260 的拆分** ⇒ 不画 260 线（画了会从 200+ 那根
 *  柱子中间切过去，但数据里其实分不出来），只在脚注里说明。
 */
function coinHistSvg(hist) {
  const W = 520, H = 92, L = 34, R = 10, T = 12, B = 20;
  const D = 300;                       // 横轴 = 金币 0..300（最后一桶画到 300）
  const has260 = hist.length >= 6;
  const bins = has260
    ? [[0, 50], [50, 100], [100, 150], [150, 200], [200, 260], [260, 300]]
    : [[0, 50], [50, 100], [100, 150], [150, 200], [200, 300]];
  const nb = bins.length;
  const mx = Math.max(1, ...hist);
  const X = (v) => L + (W - L - R) * Math.min(1, Math.max(0, v / D));
  let g = "";
  g += `<line x1="${L}" y1="${(H - B)}" x2="${W - R}" y2="${(H - B)}" stroke="#2b303a"/>`;
  for (let b = 0; b < nb; b++) {
    const [lo, hi] = bins[b];
    const x0 = X(lo), x1 = X(Math.min(hi, D));
    const h = (H - T - B) * (hist[b] / mx);
    g += `<rect x="${(x0 + 1).toFixed(1)}" y="${(H - B - h).toFixed(1)}" width="${Math.max(1, x1 - x0 - 2).toFixed(1)}" ` +
      `height="${h.toFixed(1)}" fill="#4aa8ff" opacity="0.55"/>`;
    if (hist[b]) {
      g += `<text x="${((x0 + x1) / 2).toFixed(1)}" y="${(H - B - h - 2).toFixed(1)}" fill="#9fd2ff" font-size="8.5" text-anchor="middle">${hist[b]}</text>`;
    }
    const lab = b === nb - 1 ? `${lo}+` : `${lo}-${hi}`;
    g += `<text x="${((x0 + x1) / 2).toFixed(1)}" y="${H - 6}" fill="#6b7b8b" font-size="8.5" text-anchor="middle">${lab}</text>`;
  }
  const noteGates = [];
  for (const gt of COIN_GATES) {
    if (gt.need260 && !has260) continue;
    noteGates.push(gt.l);
    g += `<line x1="${X(gt.v).toFixed(1)}" y1="${T - 4}" x2="${X(gt.v).toFixed(1)}" y2="${H - B}" stroke="#e0b341" stroke-dasharray="3 3" opacity="0.85"/>`;
    g += `<text x="${X(gt.v).toFixed(1)}" y="${T - 6}" fill="#e0b341" font-size="8.5" text-anchor="middle">${esc(gt.l)}</text>`;
  }
  const tot = hist.reduce((a, b) => a + b, 0);
  const tail = has260 ? ""
    : "；⚠️ 该 run 的 coins_hist 只有 5 桶（末尾 = 200+），260 档要**新跑的训练**才有（采集器 2026-12-13 起 6 桶）";
  return `<svg viewBox="0 0 ${W} ${H}" class="rdet-svg">${g}</svg>` +
    `<div class="rdet-note">逐决策金币分布（${tot.toLocaleString("en-US")} 个决策）；虚线 = ${noteGates.join(" / ")}${tail}</div>`;
}
/** ④ 该 iter 抽到哪些目标类：CSV（goal_games）优先 → train.jsonl 的 goal_bias_group_cnt → 无 */
function goalGroupsHtml() {
  const itv = val(DET.iter, "iter");
  const itKey = String(Math.round(itv === null ? DET.iter : itv));
  const fromCsv = (state.goalGames || {})[itKey];
  let src = "goal_bias_games.csv";
  let groups = fromCsv;
  if (!groups) {
    const g = _meta("goal_bias_group_cnt");
    if (g && typeof g === "object") { groups = g; src = "train.jsonl 的 goal_bias_group_cnt"; }
  }
  if (!groups) return `<div class="rdet-miss">该 run 无此字段（既没有 goal_bias_games.csv，也没有 goal_bias_group_cnt）</div>`;
  const chips = Object.keys(groups).sort().map((name) => {
    const n = groups[name];
    let label = name;
    if (/^cls\d+$/.test(name)) label = CLS_NAME[parseInt(name.slice(3), 10)] || name;
    else if (/^\d+$/.test(name)) label = CLS_NAME[parseInt(name, 10)] || ("类 " + name);
    const cls = name === "none" || name === "CTRL" ? " muted" : "";
    return `<span class="rdet-chip${cls || ""}">${esc(label)} <b>${esc(String(n))}</b></span>`;
  }).join("");
  const total = Object.values(groups).reduce((a, b) => a + Number(b || 0), 0);
  return `<div class="rdet-chips">${chips}</div>` +
    `<div class="rdet-note">来源：${esc(src)} · 共 ${total} 局</div>`;
}

/** 取"第一个存在的标量参数"；都没有 ⇒ null。**不提供默认值** —— 缺参数时宁可显示 `—`，
 *  也不要用一个假默认值算出一个差好几个数量级的数（2026-11-27 的教训：E33 的 M1 没回显，
 *  用 1e4 兜底 ⇒ f(LIGHTNING, N=2784) 显示 0.925，真值 M1=300 时是 4e-38 ≈ 0）。 */
function _paramAny(keys) {
  for (const k of keys) {
    if (_has(k)) {
      const v = _val(k);
      if (v !== null && Number.isFinite(v)) return v;
    }
  }
  return null;
}

/** 探索奖励的 `f(x)` —— **与 `ppo_v3_train.explore_f()` 同一套公式**（改那边记得同步这里）
 *  inv   : f = 1/(max(0, x-K) + eps)      ← 默认
 *  share : f = -x / Σ_j N_j               （负份额，尺度无关）
 *  gauss : f = exp(-(x/M)^2)              （有界 (0,1] + 软阈值 M）
 *  ⚠️ 参数缺了就返回 `null`（= 显示 `—`），**不做任何默认值兜底**。
 */
function exploreF(x, mode, eps, shift, total, m) {
  if (mode === "gauss") {
    if (!(m > 0)) return null;                 // 没有 M1 ⇒ 算不了
    return Math.exp(-Math.pow(x / m, 2));
  }
  if (mode === "share") return total > 0 ? -x / total : 0;
  if (!(eps > 0)) return null;                 // inv 需要 ε
  return 1 / (Math.max(0, x - (shift || 0)) + eps);
}

/** ⑤ 每类累计"释放"次数 N_i（= 该类被真正执行/选中的累计次数；explore 退火 f 用的那个值）
 *  参数一律**只认 train.jsonl 里回显的**，缺了就显示 `—`（不用默认值，理由见 `_paramAny`）。 */
function classCountsHtml(i) {
  const N = (state.exploreCounts || [])[i];
  if (!N) {
    return `<div class="rdet-miss">该 run 无此字段（explore_counts 只在开了探索奖励的臂里才记）</div>`;
  }
  const perIter = (state.classHist || [])[i] || [];
  const avail = (state.exploreAvail || [])[i] || [];
  const mode = _meta("explore_f") || "inv";
  // ε：奖励 f 真正用的那个（`--explore-beta-eps` 优先，否则 `--explore-eps`）
  const eps = _paramAny(["explore_beta_eps", "explore_eps"]);
  const shift = _paramAny(["explore_f_shift", "explore_f_K"]);
  // M1：新键 `explore_f_M1` 优先，兼容旧的 `explore_f_m` / `explore_f_M`
  const M1 = _paramAny(["explore_f_M1", "explore_f_m", "explore_f_M"]);
  // Mp：`N_i/Mp` 的归一化阈值；count 模式回显为 `anneal_Mp`
  const Mp = _paramAny(["anneal_Mp", "anneal_mp"]);
  const fMode = mode === "gauss" ? "gauss" : (mode === "share" ? "share" : "inv");
  const fOk = fMode === "gauss" ? (M1 !== null && M1 > 0) : (fMode === "share" ? true : (eps !== null && eps > 0));
  const total = N.reduce((a, b) => a + b, 0);
  const items = N.map((n, c) => {
    const f = fOk ? exploreF(n, fMode, eps, shift, total, M1) : null;
    const zero = n === 0 ? " zero" : "";
    const ni = perIter[c] || 0;
    const av = avail[c];
    const fTxt = f === null ? `<em class="na">f=—</em>`
      : `<em>f=${f < 0.0001 && f > 0 ? f.toExponential(1) : f.toFixed(3)}</em>`;
    const mpTxt = Mp ? `<em>N/Mp=${(n / Mp).toFixed(2)}</em>` : "";
    return `<span class="rdet-nv${zero}" title="类 ${c} ${esc(CLS_NAME[c] || "")}：累计释放 ${n.toLocaleString("en-US")} 次"` +
      `｜本 iter ${ni}｜累计可用 ${av === undefined ? "—" : av.toLocaleString("en-US")}` +
      `${Mp ? "｜N/Mp=" + (n / Mp).toFixed(3) : "｜N/Mp 无（缺 anneal_Mp）"}">` +
      `<i>${c}</i> ${esc(CLS_NAME[c] || "?")} <b>N=${n.toLocaleString("en-US")}</b>` +
      `<em>+${ni.toLocaleString("en-US")}</em> ${fTxt}${mpTxt}</span>`;
  }).join("");
  const zeroCnt = N.filter((x) => x === 0).length;
  // 参数说明（**缺什么就写什么，别假装知道**）
  let why;
  if (fMode === "gauss") {
    why = fOk
      ? `f = exp(−(N/M1)²)，M1=${M1}`
      : `<b>⚠️ 该 run 缺 <code>explore_f_M1</code>（trainer 没回显 M1）⇒ f 不算</b>（不拿默认值兜底：` +
        `M=1e4 与真值 300 会差几十个数量级）`;
  } else if (fMode === "share") {
    why = `f = −N/ΣN（ΣN=${total.toLocaleString("en-US")}）`;
  } else {
    why = fOk ? `f = 1/(max(0,N−K)+ε)，ε=${eps}${shift ? `、K=${shift}` : ""}`
      : `<b>⚠️ 该 run 缺 ε（<code>explore_beta_eps</code>/<code>explore_eps</code>）⇒ f 不算</b>`;
  }
  return `<div class="rdet-nvbox">${items}</div>` +
    `<div class="rdet-note">N = 该类被真正执行（选中）的累计次数（train.jsonl 的 explore_counts，与 ` +
    `explore_counts.csv 的 n_cum 逐位一致）；<b>N=0 的类有 ${zeroCnt} 个</b>（标色 = 还没被释放过，f 还是满的）。` +
    `f 用本 run 记的口径现算：mode=${esc(fMode)}，${why}` +
    `；${Mp ? `Mp=${Mp}（N/Mp 的"练够"线在 1.0）` : "缺 anneal_Mp ⇒ 不显示 N/Mp"}` +
    `；Σ N = ${total.toLocaleString("en-US")}。</div>`;
}

/** 叶子评分 PPO（ppo_leaf）的 iter 详情窗（v1.26 起，点表格行弹出）。
 *  它**没有**动作类那套 金币/goal-bias/explore/目标类/每类N 通道 ⇒ 换成这个模式**有记录**的东西：
 *   ① 本 iter 概览（决策/可训练/候选叶/叶根/胜率/血差 …）
 *   ② 24 类动作分布表（`actions.<cls>` 被选次数 → 次数 / 占决策%，按次数降序）
 *   ③ 修正网 / 训练（改动作%、跨类%、二类采样%、饱和、|f|、grad、熵、KL、clip、loss …）
 *   ④ 耗时分解（`timing.*` worker 内累加秒数 + 占比；rollout_s/update_s 是主进程墙钟）
 *   ⑤ 训练对局（wins/games、血差、两个座位的原始优势均值/std）
 */
function leafRowDetailHtml(i) {
  DET.iter = i;
  const itv = val(i, "iter");
  const d = Math.max(1, Number(val(i, "decisions")) || 0);
  const ent = [];
  const pct = (v, nd = 1) => (isNum(v) ? (v * 100).toFixed(nd) + "%" : "—");
  // 小数（0..1）→ 百分比格的版本
  const pv = (label, k, nd = 1) => {
    if (!_has(k)) return `<span class="rdet-kv miss" title="该 run 无此字段"><i>${esc(label)}</i><b>—</b></span>`;
    return `<span class="rdet-kv"><i>${esc(label)}</i><b>${pct(val(DET.iter, k), nd)}</b></span>`;
  };
  // ── ① 概览 ──────────────────────────────────────────────────────────────
  ent.push(`<section class="rdet-sec"><h4>① 本 iter 概览</h4><div class="rdet-kvs">` +
    _cell("决策", "decisions", 0) + _cell("可训练", "active", 0) + _cell("局", "games", 0) +
    _cell("决策/局", "calc.decisions_per_game", 0) + _cell("候选叶", "leaves", 0) +
    _cell("叶/根", "mean_candidates", 1) + _cell("p95", "p95_candidates", 0) +
    _cell("max", "max_candidates", 0) + _cell("胜率", "calc.win_rate_pct", 1, "%") +
    _cell("血差", "hp_diff", 2) + _cell("回退", "fallback", 0) + `</div>` +
    `<div class="rdet-note">每 iter ${f0(val(i, "games"))} 局、训练方 ${d.toLocaleString("en-US")} 个决策；` +
    `可训练 = active（去掉全终局/单候选的强制步）⇒ ${_fmt(val(i, "calc.trainable_pct"), 1)}%</div></section>`);
  // ── ② 24 类动作分布 ─────────────────────────────────────────────────────
  const parts = [];
  let sum = 0;
  for (let c = 0; c < 24; c++) {
    const n = val(i, "actions." + c) || 0;
    sum += n;
    parts.push([c, n]);
  }
  parts.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  const arows = parts.map(([c, n]) => `<tr${n ? "" : ' class="z"'}>` +
    `<td>${c}</td><td class="nm">${esc(CLS_NAME[c] || "?")}</td>` +
    `<td class="num">${n.toLocaleString("en-US")}</td>` +
    `<td class="num">${(100 * n / d).toFixed(2)}%</td></tr>`).join("");
  ent.push(`<section class="rdet-sec"><h4>② 动作分布（该 iter 训练方实际选的动作，按次数降序）</h4>` +
    `<table class="bpop-t"><thead><tr><th>类</th><th>名称</th><th>次数</th><th>占决策</th></tr></thead>` +
    `<tbody>${arows}</tbody></table>` +
    `<div class="rdet-note">合计 ${sum.toLocaleString("en-US")} 次 · 占决策 ${(100 * sum / d).toFixed(2)}%` +
    `（decisions = ${d.toLocaleString("en-US")}）。来源：jsonl 的 \`actions\`（各动作类被选次数，**含强制步**）。` +
    `「升级」= 类 1..15 合并 —— leaf 的 actions 只按 24 类计数，不按目标塔型拆，所以没有 升L1/升L2/类13 之分。</div></section>`);
  // ── ③ 修正网 / 训练 ─────────────────────────────────────────────────────
  ent.push(`<section class="rdet-sec"><h4>③ 修正网 / 训练</h4><div class="rdet-kvs">` +
    pv("改动作", "greedy_action_change", 1) + pv("跨类", "greedy_class_change", 1) +
    pv("二类采样", "second_class_rate", 1) + pv("饱和", "saturated_frac", 2) + pv("类差>6", "gap_over6", 2) +
    _cell("mean|f|", "mean_abs_correction", 3) + _cell("grad_norm", "grad_norm", 3) +
    _cell("熵", "entropy", 3) + _cell("类熵", "class_entropy", 3) + _cell("位置熵", "pos_entropy", 3) +
    _cell("nll", "sample_nll", 3) + _cell("KL", "approx_kl", 6) + pv("clip", "clip_frac", 2) +
    _cell("loss_pi", "loss_pi", 5) + _cell("epoch0 |Δlogp|", "ratio_epoch0_logerr", 6) +
    _cell("two_class 根数", "two_class", 0) + `</div>` +
    `<div class="rdet-note">改动作 = 贪心（base+f 的 argmax）与零修正（base 的 argmax）选出的具体动作不同的比例（同根比较）；` +
    `跨类 = 其中跨了动作类的比例；饱和 = |f|&gt;2.95 的叶占比；类差&gt;6 = 两个最高类的分差 &gt;6 的根占比。</div></section>`);
  // ── ④ 耗时分解 ───────────────────────────────────────────────────────────
  // `timing.total_s` = 一次 `score_candidates` 的墙钟累加（菜单阶段之和的包络）；
  // `timing.decision_s` = 整个决策的累加（= total_s + 采样/合法性检查）。
  // ⚠️ 别把两者都当"阶段"加起来算占比（v1.26 初版就是这个错：decision_s 显示成 100%、其余全被稀释）。
  const timingKeys = state.cols.filter((k) => k.startsWith("timing."));
  if (timingKeys.length) {
    const tv = (nm) => val(i, "timing." + nm);
    const stageDefs = [["candidates_s", "候选生成"], ["advance_s", "静默推进 H16"],
      ["encode_s", "叶编码"], ["critic_s", "冻结 critic"]].filter(([nm]) => _has("timing." + nm));
    const total = tv("total_s");
    let ssum = 0;
    const trs = stageDefs.map(([nm, label]) => {
      const v = tv(nm) || 0;
      ssum += v;
      return `<tr><td class="nm">${label}（${nm}）</td><td class="num">${secText(v)}</td>` +
        `<td class="num">${total ? (100 * v / total).toFixed(1) + "%" : "—"}</td></tr>`;
    }).join("");
    const rest = total ? total - ssum : null;
    const restRow = (rest !== null && rest > 0.5)
      ? `<tr><td class="nm">其他（采样 / 合法性检查等）</td><td class="num">${secText(rest)}</td>` +
        `<td class="num">${(100 * rest / total).toFixed(1)}%</td></tr>` : "";
    ent.push(`<section class="rdet-sec"><h4>④ 耗时分解（\`timing.*\`，worker 内训练方决策累加）</h4>` +
      `<table class="bpop-t"><thead><tr><th>阶段</th><th style="text-align:right">秒</th>` +
      `<th style="text-align:right">占 total_s</th></tr></thead>` +
      `<tbody>${trs}${restRow}` +
      (total ? `<tr><td class="nm"><b>total_s</b> 一次 score_candidates</td><td class="num">${secText(total)}</td><td class="num">100.0%</td></tr>` : "") +
      `</tbody></table>` +
      `<div class="rdet-note">占比的分母 = \`timing.total_s\`（一次 score_candidates 的墙钟累加）；` +
      `\`decision_s\` = 整个决策的累加（total_s + 采样/合法性检查等） = ${secText(tv("decision_s"))}。` +
      `timing.* 都是各 worker 内训练方决策的累加秒数，**不是墙面时间**。<br>` +
      `主进程墙钟：rollout_s = ${_fmt(val(i, "rollout_s"), 1)}s · update_s = ${_fmt(val(i, "update_s"), 1)}s · ` +
      `wall_iter_s = ${_fmt(val(i, "wall_iter_s"), 1)}s（含 IPC/等待/存盘）。</div></section>`);
  }
  // ── ⑤ 训练对局 ───────────────────────────────────────────────────────────
  ent.push(`<section class="rdet-sec"><h4>⑤ 训练对局</h4><div class="rdet-kvs">` +
    _cell("胜", "wins", 0) + _cell("局", "games", 0) + _cell("胜率", "calc.win_rate_pct", 1, "%") +
    _cell("平均血差", "hp_diff", 2) + _cell("adv seat0 均值", "adv0_mean", 3) +
    _cell("adv seat0 std", "adv0_std", 3) + _cell("adv seat1 均值", "adv1_mean", 3) +
    _cell("adv seat1 std", "adv1_std", 3) + `</div>` +
    `<div class="rdet-note">胜/血差 = **训练对局**（有采样温度），不是贪心评测；原始优势在逐座位归一化之前统计。</div></section>`);
  // ── ⑥ 贪心换类（class_changes.*，jsonl 里的 top 项；没有就算了）────────────
  const chKeys = state.cols.filter((k) => k.startsWith("class_changes."));
  if (chKeys.length) {
    const pairs2 = chKeys.map((k) => [k.slice("class_changes.".length), val(i, k) || 0])
      .sort((a, b) => b[1] - a[1]);
    const chips = pairs2.slice(0, 8).map(([p, n]) => `<span class="rdet-chip">${esc(p)} <b>${n.toLocaleString("en-US")}</b></span>`).join("");
    ent.push(`<section class="rdet-sec"><h4>⑥ 贪心换类 top（零修正的类 → 新分数的类）</h4>` +
      `<div class="rdet-chips">${chips}</div>` +
      `<div class="rdet-note">同根比较：base 的 argmax 类 → base+f 的 argmax 类，计数（该 iter 全部根）。</div></section>`);
  }
  return `<div class="rdet-h">iter ${Math.round(itv === null ? i : itv)} · 详情（叶子评分 PPO）` +
    `<span class="rdet-sub">${esc(state.run || "")}</span>` +
    `<button class="rdet-close" title="关闭（Esc）">×</button></div>` +
    `<div class="rdet-body">${ent.join("")}</div>`;
}

/** 树搜索 PPO（ppo_tree_train.py，2026-12-17）的 iter 详情窗（点表格行弹出）。
 *  它没有动作类那套 金币/goal-bias/explore/目标类 通道，也没有 leaf 的 leaves/mean_candidates/greedy_* …
 *  换成 tree 有记录的东西：
 *   ① 本 iter 概览（决策/可训练/局/决策/局/来源/根/胜率/血差/强制步 …）
 *   ② 24 类动作分布表（`actions.<cls>` 被选次数 → 次数 / 占决策%，按次数降序）
 *   ③ 修正网 / 训练（采样改动作%、Q 改动作%、强制步%、饱和、|f|、grad、熵、KL、clip、loss、q/logp 误差 …）
 *   ④ 耗时（rollout_s / update_s / wall_iter_s）
 *   ⑤ 训练对局（wins/games、血差、adv、金币、闪电、短钱率、内存）
 */
function treeRowDetailHtml(i) {
  DET.iter = i;
  const itv = val(i, "iter");
  const d = Math.max(1, Number(val(i, "decisions")) || 0);
  const ent = [];
  const pct = (v, nd = 1) => (isNum(v) ? (v * 100).toFixed(nd) + "%" : "—");
  // 小数（0..1）→ 百分比格的版本
  const pv = (label, k, nd = 1) => {
    if (!_has(k)) return `<span class="rdet-kv miss" title="该 run 无此字段"><i>${esc(label)}</i><b>—</b></span>`;
    return `<span class="rdet-kv"><i>${esc(label)}</i><b>${pct(val(DET.iter, k), nd)}</b></span>`;
  };
  // ── ① 概览 ──────────────────────────────────────────────────────────────
  ent.push(`<section class="rdet-sec"><h4>① 本 iter 概览</h4><div class="rdet-kvs">` +
    _cell("决策", "decisions", 0) + _cell("可训练", "active", 0) + _cell("局", "games", 0) +
    _cell("决策/局", "calc.decisions_per_game", 0) + _cell("来源/根", "mean_sources", 1) +
    _cell("强制步", "audit.forced", 0) + _cell("平均金币", "mean_gold", 1) +
    _cell("胜率", "calc.win_rate_pct", 1, "%") + _cell("血差", "hp_diff", 2) + `</div>` +
    `<div class="rdet-note">每 iter ${f0(val(i, "games"))} 局、训练方 ${d.toLocaleString("en-US")} 个决策；` +
    `可训练 = active（有可训练根的决策）⇒ ${_fmt(val(i, "calc.trainable_pct"), 1)}%；` +
    `来源/根 = 每个根平均的评分来源数；平均金币 ${_fmt(val(i, "mean_gold"), 1)} · 闪电/1000 决策 ${_fmt(val(i, "lightning_per_1k"), 1)} · ` +
    `闪电到期时短钱率 ${_fmt(val(i, "short_at_expiry"), 3)}（${f0(val(i, "audit.expiry"))} 次到期 / ${f0(val(i, "audit.short"))} 次钱不够）</div></section>`);
  // ── ② 24 类动作分布 ─────────────────────────────────────────────────────
  const parts = [];
  let sum = 0;
  for (let c = 0; c < 24; c++) {
    const n = val(i, "actions." + c) || 0;
    sum += n;
    parts.push([c, n]);
  }
  parts.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  const arows = parts.map(([c, n]) => `<tr${n ? "" : ' class="z"'}>` +
    `<td>${c}</td><td class="nm">${esc(CLS_NAME[c] || "?")}</td>` +
    `<td class="num">${n.toLocaleString("en-US")}</td>` +
    `<td class="num">${(100 * n / d).toFixed(2)}%</td></tr>`).join("");
  ent.push(`<section class="rdet-sec"><h4>② 动作分布（该 iter 训练方实际选的动作，按次数降序）</h4>` +
    `<table class="bpop-t"><thead><tr><th>类</th><th>名称</th><th>次数</th><th>占决策</th></tr></thead>` +
    `<tbody>${arows}</tbody></table>` +
    `<div class="rdet-note">合计 ${sum.toLocaleString("en-US")} 次 · 占决策 ${(100 * sum / d).toFixed(2)}%` +
    `（decisions = ${d.toLocaleString("en-US")}）。来源：jsonl 的 \`actions\`（各动作类被选次数，和 == decisions）。` +
    `「升级」= 类 1..15 合并 —— actions 只按 24 类计数，不按目标塔型拆。</div></section>`);
  // ── ③ 修正网 / 训练 ─────────────────────────────────────────────────────
  ent.push(`<section class="rdet-sec"><h4>③ 修正网 / 训练</h4><div class="rdet-kvs">` +
    _cell("采样改%", "calc.sample_changed_pct", 1, "%") + _cell("Q改%", "calc.q_changed_pct", 1, "%") +
    _cell("强制步%", "calc.forced_pct", 1, "%") +
    pv("饱和", "saturated_frac", 2) + _cell("mean|f|", "mean_abs_correction", 3) +
    _cell("grad_norm", "grad_norm", 3) + _cell("熵", "entropy", 3) + _cell("nll", "sample_nll", 3) +
    _cell("KL", "approx_kl", 6) + pv("clip", "clip_frac", 2) + _cell("loss_pi", "loss_pi", 5) +
    _cell("epoch0 |Δlogp|", "ratio_epoch0_logerr", 6) + _cell("q 最大误差", "q_max_error", 8) +
    _cell("q 误差 p99", "q_error_p99", 8) + _cell("logp 误差 p99", "logp_error_p99", 8) + `</div>` +
    `<div class="rdet-note">采样改% = 按 Q softmax（温度 1）采到的动作 ≠ 按访问次数贪心 的决策占比；` +
    `Q改% = 根上 Q 的 argmax ≠ 访问次数贪心 的占比；强制步% = 菜单 forced 的占比；` +
    `饱和 = |f|&gt;2.95 的叶占比；q/logp 误差 = 更新前用同一批轨迹重算的最大误差（ppo_tree_update 的 q_max_error / logp_error_p99）。</div></section>`);
  // ── ④ 耗时 ──────────────────────────────────────────────────────────────
  ent.push(`<section class="rdet-sec"><h4>④ 耗时（主进程墙钟）</h4><div class="rdet-kvs">` +
    _cell("rollout", "rollout_s", 1, "s") + _cell("update", "update_s", 1, "s") +
    _cell("wall_iter", "wall_iter_s", 1, "s") + `</div>` +
    `<div class="rdet-note">tree 的 jsonl 没有 \`timing.*\` 的分阶段累加秒数；rollout_s = 打局墙钟，update_s = 更新墙钟，wall_iter_s 含 IPC/等待/存盘。</div></section>`);
  // ── ⑤ 训练对局 ───────────────────────────────────────────────────────────
  ent.push(`<section class="rdet-sec"><h4>⑤ 训练对局</h4><div class="rdet-kvs">` +
    _cell("胜", "wins", 0) + _cell("局", "games", 0) + _cell("胜率", "calc.win_rate_pct", 1, "%") +
    _cell("平均血差", "hp_diff", 2) + _cell("终局局数", "terminal_games", 0) +
    _cell("adv seat0 均值", "adv0_mean", 3) + _cell("adv seat0 std", "adv0_std", 3) +
    _cell("adv seat1 均值", "adv1_mean", 3) + _cell("adv seat1 std", "adv1_std", 3) +
    _cell("平均金币", "mean_gold", 1) + _cell("闪电/1000 决策", "lightning_per_1k", 1) +
    _cell("到期短钱率", "short_at_expiry", 3) + _cell("来源/根", "mean_sources", 1) + `</div>` +
    `<div class="rdet-note">胜/血差 = 训练对局（P0 视角，self_play；有采样温度），不是贪心评测；原始优势在逐座位归一化之前统计。</div></section>`);
  // ── ⑥ 搜索 / 内存 ────────────────────────────────────────────────────────
  ent.push(`<section class="rdet-sec"><h4>⑥ 搜索 / 内存</h4><div class="rdet-kvs">` +
    _cell("visits", "audit.visits", 0) + _cell("expanded", "audit.expanded", 0) +
    _cell("金币和", "audit.gold", 0) + _cell("到期次数", "audit.expiry", 0) +
    _cell("短钱次数", "audit.short", 0) + _cell("board MiB", "board_mib", 1) +
    _cell("GPU 峰值 MiB", "gpu_peak_mib", 1) + `</div>` +
    `<div class="rdet-note">visits = Σ 根上访问数（校验：visits == budget × (decisions − forced)）；expanded = 展开次数；` +
    `gold = 决策时金币之和（mean_gold = gold / decisions）。</div></section>`);
  return `<div class="rdet-h">iter ${Math.round(itv === null ? i : itv)} · 详情（树搜索 PPO · quiet-PUCT）` +
    `<span class="rdet-sub">${esc(state.run || "")}</span>` +
    `<button class="rdet-close" title="关闭（Esc）">×</button></div>` +
    `<div class="rdet-body">${ent.join("")}</div>`;
}

function rowDetailHtml(i) {
  if (state.kind === "leaf") return leafRowDetailHtml(i);   // 叶子模式另一套内容
  if (state.kind === "tree") return treeRowDetailHtml(i);   // 树搜索 PPO 另一套内容
  DET.iter = i;
  const itv = val(i, "iter");
  const ent = [];
  // ── ① 金币 ────────────────────────────────────────────────────────────────
  const coinKeys = ["coins_p10", "coins_p50", "coins_p90", "coins_ge90_pct", "coins_ge260_pct"];
  const hasCoin = coinKeys.some((k) => _has(k));
  const hist = (state.coinsHist || [])[i];
  ent.push(`<section class="rdet-sec"><h4>① 金币</h4>`);
  if (!hasCoin) {
    ent.push(`<div class="rdet-miss">该 run 无 coins_* 字段</div>`);
  } else {
    ent.push(`<div class="rdet-kvs">` +
      _cell("p10", "coins_p10", 1) + _cell("p50", "coins_p50", 1) + _cell("p90", "coins_p90", 1) +
      _cell("≥90 占比", "coins_ge90_pct", 2, "%") +
      // 260 = 一次连升两级；老 run 没这个计数 ⇒ `_cell` 显示 "—" 并标注"该 run 无此字段"
      _cell("≥260 占比", "coins_ge260_pct", 2, "%") + `</div>`);
    ent.push(hist && hist.length >= 5
      ? coinHistSvg(hist)
      : `<div class="rdet-miss">该 run 无逐决策金币直方图（字段 coins_hist，老 run 没记；只显示上面的分位数）</div>`);
  }
  ent.push(`</section>`);
  // ── ② goal-bias ──────────────────────────────────────────────────────────
  const gKeys = ["goal_bias_p_eff", "goal_bias_eta_scale", "goal_bias_c", "goal_bias_w_sum",
    "goal_bias_gate_open", "goal_bias_gate_t_open", "goal_bias_gate_min_hit"];
  const hasG = gKeys.some((k) => _has(k)) || _meta("goal_bias_eta_eff");
  ent.push(`<section class="rdet-sec"><h4>② 目标条件探索（goal-bias）</h4>`);
  if (!hasG) {
    ent.push(`<div class="rdet-miss">该 run 无 goal_bias_* 字段（该臂没开 goal-bias）</div>`);
  } else {
    ent.push(`<div class="rdet-kvs">` +
      _cell("p_eff", "goal_bias_p_eff", 3) + _cell("η_scale", "goal_bias_eta_scale", 3) +
      _cell("c", "goal_bias_c", 3) + _cell("w_sum", "goal_bias_w_sum", 3) +
      _cell("门控", "goal_bias_gate_open", 0) + _cell("t_open", "goal_bias_gate_t_open", 0) +
      _cell("K₁(min_hit)", "goal_bias_gate_min_hit", 0) +
      _cell("min_draw", "goal_bias_gate_min_draw", 0) + `</div>`);
    const etaEff = _meta("goal_bias_eta_eff");
    if (etaEff && typeof etaEff === "object") {
      const items = Object.keys(etaEff).map((c) => {
        const nm = CLS_NAME[parseInt(c, 10)] || ("类 " + c);
        return `<span class="rdet-chip">${esc(nm)} <b>${esc(_fmt(etaEff[c], 2))}</b></span>`;
      }).join("");
      ent.push(`<div class="rdet-chips">${items}</div><div class="rdet-note">η_eff（按目标类）</div>`);
    }
    // 按目标类的"抽到局数 / 命中次数"——goal-bias 的门控 K₁（gate_min_hit）就是拿 n_hit 比的
    const draw = _meta("goal_bias_n_draw");
    const hit = _meta("goal_bias_n_hit");
    if (draw && typeof draw === "object") {
      const its = Object.keys(draw).map((c) => {
        const nm = CLS_NAME[parseInt(c, 10)] || ("类 " + c);
        const hh = hit && hit[c] !== undefined && hit[c] !== null ? _fmt(hit[c], 0) : "—";
        return `<span class="rdet-chip">${esc(nm)} <b>抽 ${esc(_fmt(draw[c], 0))}</b> / 中 ${esc(hh)}</span>`;
      }).join("");
      const k1 = _has("goal_bias_gate_min_hit") ? _fmt(_val("goal_bias_gate_min_hit"), 0) : "—";
      ent.push(`<div class="rdet-chips">${its}</div>` +
        `<div class="rdet-note">按目标类：抽到的局数 / 命中次数（该 iter）；门控 K₁ = ${esc(k1)} 就是拿"命中次数"比</div>`);
    }
    const pSer = _seriesUpTo("goal_bias_p_eff");
    const eSer = _seriesUpTo("goal_bias_eta_scale");
    if (pSer.some((v) => v !== null) || eSer.some((v) => v !== null)) {
      ent.push(miniChart([
        { ys: pSer, color: "#4aa8ff", label: "p_eff" },
        { ys: eSer, color: "#3ddc84", label: "η_scale" },
      ]));
    }
  }
  ent.push(`</section>`);
  // ── ③ 低频动作奖励（explore）────────────────────────────────────────────
  const eKeys = ["explore_beta", "explore_beta_gate_min", "explore_beta_gate_open",
    "explore_dose_std_env_pct", "explore_dose_ratio_agg_pct"];
  const hasE = eKeys.some((k) => _has(k)) || _meta("explore_f");
  ent.push(`<section class="rdet-sec"><h4>③ 低频动作奖励（explore）</h4>`);
  if (!hasE) {
    ent.push(`<div class="rdet-miss">该 run 无 explore_* 字段（该臂没开探索奖励）</div>`);
  } else {
    const f = _meta("explore_f"), fs = _meta("explore_f_shift"), sc = _meta("explore_scope");
    ent.push(`<div class="rdet-kvs">` +
      _cell("β_eff", "explore_beta", 3) +
      `<span class="rdet-kv${f === undefined ? " miss" : ""}"${f === undefined ? ' title="该 run 无此字段"' : ""}><i>f 模式</i><b>${esc(f === undefined ? "—" : String(f))}</b></span>` +
      `<span class="rdet-kv${fs === undefined ? " miss" : ""}"${fs === undefined ? ' title="该 run 无此字段"' : ""}><i>f_shift</i><b>${esc(fs === undefined ? "—" : String(fs))}</b></span>` +
      `<span class="rdet-kv${sc === undefined ? " miss" : ""}"${sc === undefined ? ' title="该 run 无此字段"' : ""}><i>scope</i><b>${esc(sc === undefined ? "—" : String(sc))}</b></span>` +
      _cell("K₂(gate_min)", "explore_beta_gate_min", 0) +
      _cell("门控", "explore_beta_gate_open", 0) +
      _cell("dose_std", "explore_dose_std_env_pct", 2, "%") +
      _cell("dose_ratio", "explore_dose_ratio_agg_pct", 2, "%") + `</div>`);
    const bSer = _seriesUpTo("explore_beta");
    const dSer = _seriesUpTo("explore_dose_ratio_agg_pct");
    const hasDose = dSer.some((v) => v !== null);
    // 两张小图分开画：β_eff 量级 ~1，剂量 ~10-100 —— 画在一个 y 轴上会把 β 压成一条贴地线
    if (bSer.some((v) => v !== null)) {
      ent.push(miniChart([{ ys: bSer, color: "#bb9af7", label: "β_eff" }]));
    }
    if (hasDose) {
      ent.push(miniChart([{ ys: dSer, color: "#e0af68", label: "dose_ratio %" }], { band: [10, 25] }));
      ent.push(`<div class="rdet-note">虚线 = 剂量目标带 [10, 25]%（dose_ratio_agg_pct 的目标区间）</div>`);
    }
  }
  ent.push(`</section>`);
  // ── ④ 该 iter 抽到哪些目标类 ────────────────────────────────────────────
  ent.push(`<section class="rdet-sec"><h4>④ 这一 iter 抽到的目标类</h4>${goalGroupsHtml()}</section>`);
  // ── ⑤ 每类的累计"释放"次数 N_i（explore 退火用的那个值）──────────────────
  ent.push(`<section class="rdet-sec"><h4>⑤ 每类累计释放次数 N（explore 退火用的那个值）</h4>${classCountsHtml(i)}</section>`);

  return `<div class="rdet-h">iter ${Math.round(itv === null ? i : itv)} · 详情` +
    `<span class="rdet-sub">${esc(state.run || "")}</span>` +
    `<button class="rdet-close" title="关闭（Esc）">×</button></div>` +
    `<div class="rdet-body">${ent.join("")}</div>`;
}

function placeRowDetail(tr) {  const el = _detEl();
  el.style.display = "flex";   // flex（不是 block）：CSS 的 .rdet 是 flex 列，才能在超高时让 body 内部滚动
  const r = tr.getBoundingClientRect();
  const w = el.offsetWidth, h = el.offsetHeight;
  let left = r.right + 8;
  if (left + w > window.innerWidth - 8) left = Math.max(8, r.left - w - 8);
  let top = r.top - 4;
  if (top + h > window.innerHeight - 8) top = Math.max(8, window.innerHeight - h - 8);
  el.style.left = `${left}px`;
  el.style.top = `${top}px`;
}

function openRowDetail(i, tr) {
  DET.iter = i;
  const el = _detEl();
  el.innerHTML = rowDetailHtml(i);
  placeRowDetail(tr);
}

function closeRowDetail() {
  if (DET.el) DET.el.style.display = "none";
  DET.iter = -1;
}

function refreshRowDetail() {
  if (!DET.el || DET.el.style.display === "none" || DET.iter < 0) return;
  if (state.kind === "position") { closeRowDetail(); return; }   // 位置模式没有行详情窗
  if (DET.iter >= state.rows.length) { closeRowDetail(); return; }
  const tr = document.querySelector(`#table tbody tr[data-i="${DET.iter}"]`);
  if (!tr) { closeRowDetail(); return; }          // 那一行不在当前"行数"窗口里了
  const keep = DET.el.querySelector(".rdet-body");
  const sp = keep ? keep.scrollTop : 0;
  DET.el.innerHTML = rowDetailHtml(DET.iter);
  const body = DET.el.querySelector(".rdet-body");
  if (body) body.scrollTop = sp;
  placeRowDetail(tr);
}

/* ============ iter 明细 ============ */
function setInspectCollapsed(collapsed) {
  const el = $("#inspect");
  el.classList.toggle("collapsed", !!collapsed);
  $("#inspect-toggle").textContent = collapsed ? "▸ 展开" : "▾ 折叠";
  for (const p of panels) drawPanel(p);      // 图表区域变大/变小了，重画
}

function renderInspect() {
  const host = $("#inspect-kv");
  const rows = state.rows;
  const label = $("#inspect-iter");
  if (!rows.length) {
    host.innerHTML = "";
    label.textContent = "—";
    return;
  }
  const i = state.selIdx >= 0 ? Math.min(state.selIdx, rows.length - 1) : rows.length - 1;
  const itv = val(i, "iter");
  label.textContent = `iter ${itv === null ? i : Math.round(itv)}` +
    (state.selIdx >= 0 ? "（已选中，点表格行可换）" : "（最新；点表格行可换）");

  const filter = ($("#inspect-filter").value || "").trim().toLowerCase();
  const hideNull = $("#inspect-nonull").checked;
  const out = [];
  for (let c = 0; c < state.cols.length; c++) {
    const name = state.cols[c];
    if (filter && !name.toLowerCase().includes(filter)) continue;
    const v = rows[i] ? rows[i][c] : null;
    const isNull = v === null || v === undefined;
    if (isNull && hideNull) continue;
    out.push(`<div class="row${isNull ? " null" : ""}"><span title="${esc(name)}">${esc(name)}</span><b>${isNull ? "—" : fullFmt(Number(v))}</b></div>`);
  }
  const keepTop = host.scrollTop;         // 别让自动刷新把正在翻的明细顶回去
  host.innerHTML = out.length ? out.join("") : '<div class="empty">没有匹配的指标</div>';
  host.scrollTop = keepTop;
}

/* ============ 趋势文字 ============ */
function renderTrends() {
  const host = $("#trends");
  const rows = state.rows;
  if (state.kind === "position") {
    const i = rows.length - 1;
    host.textContent = i < 0 ? "" :
      `位置更新 ${f0(val(i, "n_position"))} · 建塔 ${f0(val(i, "pos.0.n"))} · 降级 ${f0(val(i, "pos.16.n"))} · 闪电 ${f0(val(i, "pos.17.n"))}\n` +
      `零样本通道正常：固定 E3 类网主要选择少数类。`;
    return;
  }
  if (state.kind === "leaf") {
    // 叶子评分 PPO：一行摘要（最新 iter）
    const i = rows.length - 1;
    if (i < 0) { host.textContent = ""; return; }
    const tot = state.total;
    host.textContent =
      `候选叶/根 ${f1(val(i, "mean_candidates"))}（p95 ${f0(val(i, "p95_candidates"))}） · 可训练 ${f0(val(i, "active"))}/${f0(val(i, "decisions"))} 决策\n` +
      `训练胜率 ${f1(val(i, "calc.win_rate_pct"))}%（${f0(val(i, "wins"))}/${f0(val(i, "games"))}） · 血差 ${f2(val(i, "hp_diff"))} · ` +
      `改动作 ${asPct(val(i, "greedy_action_change"))}%（跨类 ${asPct(val(i, "greedy_class_change"))}%）\n` +
      `每 iter ${dur(val(i, "wall_iter_s"))} = 采样 ${dur(val(i, "rollout_s"))} + 更新 ${dur(val(i, "update_s"))}` +
      (tot ? ` · 进度 ${Math.round(val(i, "iter") ?? i) + 1} / ${tot}` : "");
    return;
  }
  if (state.kind === "tree") {
    // 树搜索 PPO（ppo_tree）：一行摘要（最新 iter）
    const i = rows.length - 1;
    if (i < 0) { host.textContent = ""; return; }
    const tot = state.total;
    host.textContent =
      `树搜索 PPO（quiet-PUCT）· 可训练 ${f0(val(i, "active"))}/${f0(val(i, "decisions"))} 决策 · 来源/根 ${f1(val(i, "mean_sources"))} · 强制步 ${f0(val(i, "audit.forced"))}\n` +
      `P0 胜率 ${f1(val(i, "calc.win_rate_pct"))}%（${f0(val(i, "wins"))}/${f0(val(i, "games"))}） · 血差 ${f2(val(i, "hp_diff"))} · ` +
      `采样改动作 ${f1(val(i, "calc.sample_changed_pct"))}%（Q argmax 改 ${f1(val(i, "calc.q_changed_pct"))}%）\n` +
      `每 iter ${dur(val(i, "wall_iter_s"))} = 采样 ${dur(val(i, "rollout_s"))} + 更新 ${dur(val(i, "update_s"))}` +
      (tot ? ` · 进度 ${Math.round(val(i, "iter") ?? i) + 1} / ${tot}` : "");
    return;
  }
  if (rows.length < 4) {
    host.textContent = "";
    return;
  }
  const dpg = (i) => {
    const g = val(i, "games"), d = val(i, "decisions");
    return g ? d / g : null;
  };
  const avg = (from, to) => {
    let s = 0, c = 0;
    for (let i = from; i < to; i++) {
      const v = dpg(i);
      if (v !== null) { s += v; c++; }
    }
    return c ? s / c : null;
  };
  const head = avg(0, Math.min(3, rows.length));
  const tail = avg(Math.max(0, rows.length - 3), rows.length);

  const lines = [];
  if (head !== null && tail !== null) {
    const delta = tail - head;
    lines.push(`局长度  最早 3 iter 均 ${head.toFixed(0)} → 最近 3 iter 均 ${tail.toFixed(0)}（${delta >= 0 ? "+" : ""}${delta.toFixed(0)}；升 = 局变长/更磨，降 = 更快见分晓）`);
  }
  const it = val(rows.length - 1, "iter");
  const tot = state.total;
  if (tot) {
    lines.push(`进度    ${it === null ? rows.length : Math.round(it) + 1} / ${tot} iter`);
  }
  const restarts = countRestarts();
  if (restarts) {
    lines.push(`⚠ iter 编号回退 ${restarts} 次（这个 run 的 train.jsonl 有多段，图表里的橙色虚线是分段处）`);
  }
  host.textContent = lines.join("\n");
}

/* jsonl 里 iter 编号回退的次数（多段训练写了同一个 out-dir 时会这样） */
function countRestarts() {
  let c = 0;
  for (let i = 1; i < state.rows.length; i++) {
    const a = val(i - 1, "iter");
    const b = val(i, "iter");
    if (a !== null && b !== null && b < a) c++;
  }
  return c;
}

/* ============ 状态条 ============ */
function setStatus(kind, text) {
  const el = $("#status");
  el.className = "status " + (kind || "");
  el.textContent = text;
}

/* ============ 刷新 ============ */
async function refresh(manual) {
  if (state.loading) return;
  if (document.hidden && !manual) return;
  state.loading = true;
  setStatus("busy", nowClock() + " 刷新中…");
  try {
    const runQS = state.run ? "?run=" + encodeURIComponent(state.run) : "";
    const [pr, rr] = await Promise.all([
      fetch("/api/progress" + runQS, { cache: "no-store" }).then((r) => r.json()),
      fetch("/api/runs", { cache: "no-store" }).then((r) => r.json()),
    ]);
    if (rr && rr.runs) applyRuns(rr.runs);
    applyData(pr);
  } catch (err) {
    setStatus("err", nowClock() + " 请求失败：" + err.message);
  } finally {
    state.loading = false;
  }
}

function applyRuns(runs) {
  state.runs = runs;
  const sel = $("#runsel");
  const cur = state.run;
  const sig = runs.map((r) => r.name + ":" + (r.iters || 0) + ":" + Math.round(r.age_s / 30)).join("|");
  if (sel.dataset.sig === sig) return;
  sel.innerHTML = "";
  for (const r of runs) {
    const o = document.createElement("option");
    o.value = r.name;
    o.textContent = `${r.name}  ·  ${r.iters === null ? "?" : r.iters} iter  ·  ${ago(r.age_s)}`;
    if (r.name === cur) o.selected = true;
    sel.appendChild(o);
  }
  sel.dataset.sig = sig;
}

function applyData(j) {
  if (!j || !j.ok) {
    const msg = (j && j.error) || "未知错误";
    setStatus("err", nowClock() + " " + msg);
    if (!state.rows.length) {
      $("#runname").textContent = (j && j.run && j.run.rel) || "—";
      $("#cards").innerHTML = "";
      $("#trends").textContent = "";
      renderTable();
      renderInspect();
      drawAll();
    }
    return;
  }

  const prevRun = state.run;
  const prevKind = state.kind;
  const prevLen = state.rows.length;
  state.cols = j.cols || [];
  state.kind = j.kind || "class";
  state.wallSource = j.wall_source || null;      // 每 iter 耗时是「jsonl 原生」还是「ckpt 差值推算」
  state.live = j.live || null;                   // 采样阶段实时进度（没有/过期 ⇒ null）
  state.rows = j.rows || [];
  state.classHist = j.class_hist || [];
  state.coinsHist = j.coins_hist || [];
  state.exploreCounts = j.explore_counts || [];
  state.exploreAvail = j.explore_avail || [];
  state.goalGames = j.goal_games || {};
  state.meta = j.meta_rows || [];
  state.IX = {};
  state.cols.forEach((c, i) => { state.IX[c] = i; });
  state.stats = j.stats || null;
  state.total = j.total;
  state.ckpts = j.ckpts || [];
  state.ckptCount = j.ckpt_count || 0;
  state.run = j.run.name;
  $("#runname").textContent = j.run.rel;
  $("#runname").title = j.run.rel;

  if (state.IX[state.custom] === undefined) state.custom = pickCustomDefault();

  const runChanged = prevRun !== state.run;
  if (runChanged) {
    state.selIdx = -1;
    state.hoverIdx = -1;
    state.hoverPanel = null;
    updateTip();
  }
  if (state.hoverIdx >= state.rows.length) state.hoverIdx = -1;
  if (state.hoverIdx < 0) state.hoverPanel = null;

  const n = state.rows.length;
  const sig = state.run + "|" + state.kind + "|" + n;

  // 只有数据真的变了才重排 DOM（否则每 3s 重建 tbody 会让点行/悬停被打断、图表也闪）
  if (sig !== state.sig) {
    state.sig = sig;
    if (prevKind !== state.kind) buildPanels();
    renderTrends();
    renderTable();
    renderInspect();
    rebuildCustomOptions();
    for (const p of panels) updateLegendValues(p);
    drawAll();
  }
  renderCards();          // age / ETA / 状态这些随时间变，每次都刷

  const grew = n !== prevLen;
  setStatus(
    grew || runChanged ? "ok" : "dim",
    `${nowClock()} ${grew || runChanged ? "已更新" : "无新数据"} · ${n} iter · ${state.cols.length} 指标`
  );
  state.lastLen = n;

  // 标签页标题也带上进度，切到别的标签也能瞄一眼
  const it = state.stats ? state.stats.iters_done : n;
  const tot = state.total;
  document.title = tot
    ? `${((100 * it) / tot).toFixed(1)}% · ${it}/${tot} · 训练进度`
    : `${it} iter · 训练进度`;
}

function pickCustomDefault() {
  const pref = ["entropy", "clip_frac", "approx_kl", "grad_norm", "coins_p50", "hold_pct"];
  for (const k of pref) if (state.IX[k] !== undefined) return k;
  const first = state.cols.find((c) => !c.startsWith("calc."));
  return first || state.cols[0] || "";
}

/* ============ 控件 ============ */
function bindControls() {
  $("#runsel").addEventListener("change", (e) => {
    state.run = e.target.value;
    state.hoverIdx = -1;
    state.hoverPanel = null;
    const u = new URL(location.href);
    u.searchParams.set("run", state.run);
    history.replaceState(null, "", u.toString());
    refresh(true);
  });

  $("#nrows").addEventListener("change", (e) => {
    state.nRows = parseInt(e.target.value, 10) || 0;
    savePrefs();
    renderTable();
  });

  $("#xwin").addEventListener("change", (e) => {
    state.xWindow = parseInt(e.target.value, 10) || 0;
    savePrefs();
    drawAll();
  });

  $("#interval").addEventListener("change", (e) => {
    state.intervalMs = parseInt(e.target.value, 10) || 0;
    savePrefs();
    scheduleRefresh();
    setStatus("dim", state.intervalMs ? `每 ${state.intervalMs / 1000}s 自动刷新` : "自动刷新已关闭");
  });

  $("#refresh").addEventListener("click", () => refresh(true));

  // 点表格行 → 右侧"iter 明细"看这一 iter 的全部指标
  // 点**数字**（`.bk` 单元格）→ 弹出/收起"桶内每个类"的小表（**不冒泡**，避免顺带弹出行详情）
  // 点行的**其它任意位置** → 弹出该 iter 的详情窗（金币 / goal-bias / explore / 目标类），再点同一行 = 收起
  $("#table tbody").addEventListener("click", (e) => {
    const bk = e.target.closest("td.bk");
    if (bk) {
      e.stopPropagation();
      closeRowDetail();          // 点"数字"也算点了别处（两个浮层不叠着看）
      toggleBucketPop(bk, parseInt(bk.dataset.i, 10), bk.dataset.bk);
      return;
    }
    const tr = e.target.closest("tr");
    if (!tr || !tr.dataset.i) return;
    const i = parseInt(tr.dataset.i, 10);
    const wasDetail = DET.iter === i && DET.el && DET.el.style.display !== "none";
    state.selIdx = i === state.rows.length - 1 ? -1 : i;
    state.hoverIdx = i;
    if ($("#inspect").classList.contains("collapsed")) setInspectCollapsed(false);   // 点了行就把明细展开
    renderTable();
    renderInspect();
    for (const p of panels) updateLegendValues(p);
    drawAll();
    // 行详情窗：动作类 = 金币/goal-bias/explore/目标类/每类N；叶子模式（leaf）= 它的
    // iter 详情（概览 + 24 类动作分布表 + 修正网/训练指标 + 耗时分解，见 `leafRowDetailHtml`）；
    // 位置模式没有对应的记录 ⇒ 不弹。
    if (state.kind === "position") closeRowDetail();
    else if (wasDetail) closeRowDetail();
    else openRowDetail(i, document.querySelector(`#table tbody tr[data-i="${i}"]`) || tr);
    // 记下这一次事件：document 上的"点外面关闭"要放行它（否则刚开就被关）
    DET.skipEvt = e;
  });

  $("#inspect-toggle").addEventListener("click", () => {
    setInspectCollapsed(!$("#inspect").classList.contains("collapsed"));
    savePrefs();
  });

  $("#inspect-filter").addEventListener("input", debounce(renderInspect, 120));
  $("#inspect-nonull").addEventListener("change", renderInspect);

  $("#theme").addEventListener("click", () => {
    document.body.classList.toggle("light");
    try { localStorage.setItem("cp_theme", document.body.classList.contains("light") ? "light" : "dark"); } catch (_) {}
    syncTheme();
    drawAll();
  });
}

function scheduleRefresh() {
  if (state.timer) {
    clearInterval(state.timer);
    state.timer = null;
  }
  if (state.intervalMs > 0) {
    state.timer = setInterval(() => refresh(false), state.intervalMs);
  }
}

/* ============ 偏好 ============ */
function savePrefs() {
  try {
    localStorage.setItem("cp_prefs", JSON.stringify({
      nRows: state.nRows,
      xWindow: state.xWindow,
      intervalMs: state.intervalMs,
      custom: state.custom,
      inspectCollapsed: $("#inspect").classList.contains("collapsed"),
      theme: document.body.classList.contains("light") ? "light" : "dark",
    }));
  } catch (_) {}
}

function loadPrefs() {
  let p = null;
  try { p = JSON.parse(localStorage.getItem("cp_prefs") || "null"); } catch (_) { p = null; }
  if (p) {
    if (isNum(p.nRows)) state.nRows = p.nRows;
    if (isNum(p.xWindow)) state.xWindow = p.xWindow;
    if (isNum(p.intervalMs)) state.intervalMs = p.intervalMs;
    if (p.custom) state.custom = p.custom;
    if (p.theme === "light") document.body.classList.add("light");
  }
  try {
    if (localStorage.getItem("cp_theme") === "light") document.body.classList.add("light");
  } catch (_) {}
  $("#nrows").value = String(state.nRows);
  $("#xwin").value = String(state.xWindow);
  $("#interval").value = String(state.intervalMs);
  setInspectCollapsed(p ? !!p.inspectCollapsed : false);
}

/* ============ 启动 ============ */
function init() {
  syncTheme();
  loadPrefs();
  buildPanels();
  bindControls();

  const u = new URL(location.href);
  const qrun = u.searchParams.get("run");
  if (qrun) state.run = qrun;

  refresh(true);
  scheduleRefresh();

  window.addEventListener("resize", debounce(() => {
    syncTheme();
    drawAll();
  }, 120));

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refresh(false);
  });
}

document.addEventListener("DOMContentLoaded", init);
