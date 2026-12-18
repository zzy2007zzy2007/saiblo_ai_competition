"""对局批次详情页（`GET /ladder?tag=<TAG>`）。

从主页「对局批次」的批次 TAG 表点一行 → `location.href = "/ladder?tag=<TAG>"`。
页面上还有一个像 PPO 面板那样的**批次下拉框**（选别的批次 → 换 URL 重新加载）。

内容（数据来自 `/api/ladder_detail?tag=..[&token=..]`）：
  * 顶部：← 返回看板 · 批次下拉框 · 刷新 · 自动刷新 5s · 最后更新时间
  * 概览 chips：status done/total · 进度文件 N 局（已终局 / 进行中）· elapsed · ETA · status W/L（仅对照）
  * **status.txt 解析后的表**（v1.30 起不再直接显示原文）：
      - 第一行 kv → 一行表（tag / total / done / W / L / 无效 / 在跑 / 未开始）
      - now / elapsed / ETA / in-flight 回合
      - 「最近完成」→ 表：局 | 结果 | hp (P0, P1) | 回合
      - 原文放在 `<details>` 里（想看才展开）
  * **逐局进度日志 `az_progress_seed*.txt` 解析成表**（第二行起每回合一行）：
      | 回合 | HP0 | HP1 | G0 | G1 | P0 操作 | P1 操作 |，末行 terminal 单独一行；
      左列一局一行（点一局换右栏），原文同样在 `<details>` 里。
  解析在服务端 `_common.parse_status_detail` / `_common.parse_az_progress`（`ladder_detail` 里带
  `status.detail` / `log.parsed`）；认不出的行只计数，不丢数据（原文还能展开）。
"""
from __future__ import annotations

import html as _html
import json

__all__ = ["render"]


def _esc(s) -> str:
    return _html.escape(str(s), quote=True)


_PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>对局批次 · __TITLE__</title>
<style>
*{box-sizing:border-box}
:root{--bg:#0f1419;--panel:#161c24;--panel2:#1c242e;--line:#2a3441;--fg:#d7e2ec;--dim:#8b9bab;
--run:#3ddc84;--done:#5b6b7c;--stale:#e0b341;--acc:#4aa8ff}
html,body{margin:0;background:var(--bg);color:var(--fg);
font:13px/1.5 "Segoe UI","Microsoft YaHei",system-ui,sans-serif}
#wrap{max-width:1560px;margin:0 auto;padding:10px 16px 40px}
#bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:8px 0 10px;
border-bottom:1px solid var(--line);margin-bottom:8px;position:sticky;top:0;background:var(--bg);z-index:5}
#bar a{color:var(--acc);text-decoration:none}
#bar a:hover{text-decoration:underline}
#bar b{font-size:15px}
#bar select{background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:4px;
padding:3px 6px;max-width:min(720px,62vw)}
button{background:var(--panel2);color:var(--fg);border:1px solid var(--line);border-radius:4px;
padding:3px 10px;cursor:pointer}
button:hover{border-color:var(--acc)}
#stamp{color:var(--dim);font-size:11.5px;margin-left:auto}
h4{margin:12px 0 4px;font-size:12.5px;color:var(--acc)}
.ldchips{display:flex;flex-wrap:wrap;gap:6px 16px;margin:2px 0 4px;color:var(--dim);font-size:12px}
.ldchips b{color:var(--fg)}
.ldpre{background:#0b1016;border:1px solid var(--line);border-radius:5px;margin:0;padding:8px 10px;
font-size:11.5px;line-height:1.45;color:#a8bccd;white-space:pre;overflow:auto}
/* status 的两张表（总进度 kv / 最近完成）：**按内容宽度收缩**，不要撑满整页（v1.31 用户：太稀疏了） */
.ldtabwrap{display:inline-block;max-width:100%;vertical-align:top;border:1px solid var(--line);border-radius:5px;
background:var(--panel);overflow:auto}
.ldtab{border-collapse:collapse;font-size:11.5px;width:auto}
/* 逐局回合表（在 #logbox 里）仍撑满右栏 */
.ldtab.ldlogtab{width:100%}
.ldtab th{color:var(--dim);font-weight:500;text-align:left;padding:3px 8px;
border-bottom:1px solid var(--line);white-space:nowrap;background:var(--panel)}
.ldtab td{padding:2px 8px;border-bottom:1px solid #1a222c;white-space:nowrap}
.ldtab tr:last-child td{border-bottom:none}
.ldtab td.num{text-align:right;font-variant-numeric:tabular-nums}
.ldtab td.ops{white-space:normal;min-width:130px}
.ldtab th.num{text-align:right}
.ldsub{color:var(--dim);font-size:11.5px;margin:8px 0 2px}
/* 动作分布的「双方 / 仅 P0 / 仅 P1」切换按钮 */
.ldtgbox{display:inline-flex;gap:4px}
.ldtg{font-size:11px;padding:1px 9px;border:1px solid var(--line);border-radius:10px;
background:var(--panel);color:var(--dim);cursor:pointer;line-height:1.5}
.ldtg:hover{border-color:var(--acc);color:var(--fg)}
.ldtg.on{color:#0f1419;background:var(--acc);border-color:var(--acc);font-weight:600}
.ldtab tr.z td{opacity:.45}
/* 动作分布表：照抄 PPO 面板的 `.bpop-t`（code/progress_web/style.css）—— 用户觉得那个样式好看。
   唯一改动：--text → --fg（本页的变量名）。无逐行分割线；类/名称左对齐、数字右对齐；零次行淡灰。 */
.ppotab{width:100%;border-collapse:collapse;font-size:11.5px}
.ppotab th{color:var(--dim);font-weight:500;text-align:right;padding:1px 5px;
border-bottom:1px solid var(--line);background:none}
.ppotab th:nth-child(1),.ppotab th:nth-child(2){text-align:left}
.ppotab td{padding:1px 5px;border-bottom:none;text-align:right;white-space:nowrap}
.ppotab td.nm{text-align:left;color:var(--fg)}
.ppotab td.num{text-align:right}
.ppotab tr.z td{color:color-mix(in srgb,var(--dim) 65%,transparent)}
.ldterm{margin-top:6px;color:var(--dim);font-size:12px}
.ldterm b{color:var(--fg)}
details.ldraw{margin-top:6px;color:var(--dim);font-size:11.5px}
details.ldraw summary{cursor:pointer}
details.ldraw .ldpre{margin-top:4px;max-height:220px}
#logbox{max-height:62vh;overflow:auto;border:1px solid var(--line);border-radius:5px;background:var(--panel)}
#logbox .ldtab th{position:sticky;top:0;z-index:1}
#logbox details.ldraw{padding:0 8px 8px}
.ldcols{display:flex;gap:10px;align-items:flex-start;min-height:0}
.ldlist{flex:0 0 340px;max-height:62vh;overflow:auto;border:1px solid var(--line);border-radius:5px;
background:var(--panel)}
.ldg{padding:4px 8px;border-bottom:1px solid #1a222c;cursor:pointer;font-size:12px;display:flex;gap:8px;
align-items:baseline;white-space:nowrap}
.ldg:hover{background:var(--panel2)}
.ldg.on{background:var(--panel2);outline:1px solid var(--acc)}
.ldg .t{font-weight:600;min-width:54px}
.ldg .s{color:var(--dim);font-size:11px;overflow:hidden;text-overflow:ellipsis}
.ldg .run{color:var(--run)}
.ldg .term{color:var(--dim)}
.ldlogwrap{flex:1;min-width:0;display:flex;flex-direction:column}
.ldloghead{color:var(--dim);font-size:11.5px;margin-bottom:3px}
/* ---- 卡片式布局（v1.36）：顶部 = status 卡（左，按内容宽）+ 分析卡（右，占满） ---- */
#main{display:flex;flex-direction:column;gap:12px}
.card{background:#141b24;border:1px solid var(--line);border-radius:8px;padding:10px 12px 12px}
.sec{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;margin:0 0 6px;font-size:12.5px;color:var(--acc)}
.sec .hint,.ldsub .hint{color:var(--dim);font-size:11px;font-weight:400}
.toprow{display:flex;gap:12px;align-items:flex-start;flex-wrap:wrap}
.statuscol{flex:0 0 auto;max-width:100%}       /* 内容多宽就多宽（在跑的批次 8 列 → ~467px；跑完只剩 6 列 → ~377px） */
.analysiscol{flex:1 1 620px;min-width:0}
/* 分析卡内部：两方概览表 | 动作分布表 横着并排（v1.36：竖着并列把逐局日志挤到最底下了） */
.anacols{display:flex;gap:20px;align-items:flex-start;flex-wrap:wrap}
.anaover{flex:0 0 auto;max-width:100%}
.anadist{flex:1 1 430px;min-width:400px}
.anacols .ldsub{margin:0 0 4px}
.anaover details.ldraw{margin-top:8px;max-width:100%}
#anaTok{color:var(--fg)}
.ana-sub{color:var(--dim);font-size:11.5px;margin:8px 0 0;line-height:1.6}
.err{background:#3a1d1d;border:1px solid #6b2f2f;color:#ffb4b4;border-radius:6px;padding:8px 12px;
margin-bottom:10px;font-size:12px;white-space:pre-wrap}
.muted{color:#5b6b7c}
</style></head><body>
<div id="wrap">
  <div id="bar">
    <a href="__BACK__">← 返回看板</a>
    <b>对局批次详情</b>
    <label>批次 <select id="tags">__OPTIONS__</select></label>
    <button id="reload">刷新</button>
    <label class="muted"><input type="checkbox" id="auto" checked> 自动刷新 5s</label>
    <span id="stamp"></span>
  </div>
  <div id="err"></div>
  <div class="ldchips" id="chips"></div>
  <div id="main">
    <div class="toprow">
      <section class="card statuscol">
        <h4 class="sec">status.txt · 总进度 <span class="hint">解析成表；原文可展开</span></h4>
        <div id="statusbox"><div class="muted">加载中…</div></div>
      </section>
      <section class="card analysiscol">
        <h4 class="sec">对局分析 · <span id="anaTok">—</span>　<span class="hint">默认 = 全批所有对局汇总（可切「当前局」）· 两方 = 实际测试双方 AI0 / 对手（按换座归并）</span></h4>
        <div id="analysis"><div class="muted">加载中…</div></div>
      </section>
    </div>
    <section class="card logcard">
      <h4 class="sec">逐局进度日志 · az_progress_seed*.txt <span class="hint">每局一个文件；点左边一局看右栏逐回合表 · 表里 HP0/HP1、G0/G1、P0/P1 是座位（AI0 会换座）</span></h4>
      <div class="ldcols">
        <div class="ldlist" id="list"></div>
        <div class="ldlogwrap">
          <div class="ldloghead" id="loghead"></div>
          <div id="logbox"></div>
        </div>
      </div>
    </section>
  </div>
</div>
<script>
var TAG = __TAGJSON__;
var sel = "", D = null, lastText = "", lastStatus = "", lastTok = "", scrolledFor = "";

function $(id){ return document.getElementById(id); }
function esc(s){ return String(s == null ? "" : s).replace(/[&<>"']/g, function(c){
  return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]; }); }
function isNum(v){ return typeof v === "number" && isFinite(v); }
function ldDur(s){
  if(!isNum(s)) return "—";
  s = Math.round(s);
  if(s < 60) return s + "s";
  if(s < 3600) return Math.floor(s/60) + "m" + String(s % 60).padStart(2, "0") + "s";
  return Math.floor(s/3600) + "h" + String(Math.floor((s % 3600)/60)).padStart(2, "0") + "m";
}
function ldAge(s){
  if(!isNum(s)) return "—";
  if(s < 60) return Math.round(s) + "s 前";
  if(s < 3600) return (s/60).toFixed(1) + "m 前";
  return (s/3600).toFixed(1) + "h 前";
}

function load(){
  fetch("/api/ladder_detail?tag=" + encodeURIComponent(TAG), {cache: "no-store"})
    .then(function(r){ return r.json(); })
    .then(function(d){
      if(!d.ok){ $("err").innerHTML = '<div class="err">' + esc(d.error || "没有数据") + "</div>";
                 $("stamp").textContent = ""; return; }
      $("err").innerHTML = "";
      D = d;
      if(!sel || !d.games.some(function(g){ return g.token === sel; })) sel = defaultTok(d);
      renderAll();
      syncLog();
      $("stamp").textContent = "已更新 " + new Date().toLocaleTimeString();
    })
    .catch(function(e){ $("stamp").textContent = "读不了：" + e; });
}
function defaultTok(d){
  var best = null;
  d.games.forEach(function(g){ if(!best || (g.mtime || 0) > (best.mtime || 0)) best = g; });
  return best ? best.token : "";
}

function renderAll(){
  var d = D, st = (d.status && d.status.parsed) || {};
  document.title = TAG + " · 对局批次";
  var chips = [];
  if(st.total != null) chips.push("status done <b>" + (st.done == null ? "?" : st.done) + "</b> / total <b>" + st.total + "</b>");
  chips.push("进度文件 <b>" + d.n_games + "</b> 局：已终局 <b>" + d.n_terminal + "</b> · 进行中 <b style='color:var(--run)'>" + d.n_inflight + "</b>");
  if(st.elapsed_s != null) chips.push("elapsed <b>" + ldDur(st.elapsed_s) + "</b>");
  if(st.eta_s != null) chips.push("ETA <b>" + ldDur(st.eta_s) + "</b>");
  if(st.status_w != null) chips.push("status W/L <b>" + st.status_w + "/" + st.status_l + "</b>（仅对照，别当 AI0 胜率）");
  $("chips").innerHTML = chips.map(function(x){ return "<span>" + x + "</span>"; }).join("");
  // status 区（解析成表）：只在 status.txt 原文变了才重建，免得 5s 刷新把展开的 <details> 合上
  var s = d.status || {};
  if((s.text || "") !== lastStatus){ renderStatus(s); lastStatus = s.text || ""; }
  var list = $("list"), top = list.scrollTop;
  var h = "";
  d.games.forEach(function(g){
    var meta = g.terminal
      ? ("终局 " + (g.rounds != null ? g.rounds + " 回合" : "") + " · winner " + (g.winner == null ? "?" : g.winner))
      : ("进行中 · 第 " + (g.round == null ? "?" : g.round) + " 回合");
    var hp = g.hp ? ("HP " + g.hp[0] + "," + g.hp[1]) : "";
    h += '<div class="ldg' + (g.token === sel ? " on" : "") + '" data-tok="' + esc(g.token) + '">'
      + '<span class="t">' + esc(g.token) + '</span>'
      + '<span class="' + (g.terminal ? "term" : "run") + '">' + esc(meta) + '</span>'
      + '<span class="s">' + esc(hp + " · " + g.lines + " 行") + '</span></div>';
  });
  list.innerHTML = h || '<div class="muted" style="padding:8px">（没有 az_progress 进度文件）</div>';
  list.scrollTop = top;
  Array.prototype.forEach.call(list.querySelectorAll(".ldg"), function(el){
    el.onclick = function(){
      sel = el.getAttribute("data-tok"); lastText = ""; scrolledFor = sel;
      renderAll(); syncLog();
    };
  });
  var on = list.querySelector(".ldg.on");
  if(on && scrolledFor !== sel){
    // 只滚 #list 自己（不用 scrollIntoView —— 它会把整页也带着往下滚，把 chips/h4 顶出视口）
    var lr = list.getBoundingClientRect(), er = on.getBoundingClientRect();
    if(er.top < lr.top) list.scrollTop -= (lr.top - er.top);
    else if(er.bottom > lr.bottom) list.scrollTop += (er.bottom - lr.bottom);
    scrolledFor = sel;
  }
}

/* ---------- status.txt → 表 ---------- */
function renderStatus(s){
  var box = $("statusbox");
  if(!s || !s.exists){ box.innerHTML = '<div class="muted">该批次没有 status.txt（进度只能从 az_progress 推断）</div>'; return; }
  var det = s.detail || {};
  var h = "";
  var pairs = det.pairs || [];
  if(pairs.length){
    var th = pairs.map(function(kv){ return "<th>" + esc(kv[0]) + "</th>"; }).join("");
    var td = pairs.map(function(kv){ return "<td>" + esc(kv[1]) + "</td>"; }).join("");
    h += '<div class="ldtabwrap"><table class="ldtab"><thead><tr>' + th + '</tr></thead><tbody><tr>' + td
       + '</tr></tbody></table></div>';
  }
  var meta = [];
  if(det.now != null) meta.push("now <b>" + esc(det.now) + "</b>");
  if(isNum(det.elapsed_s)) meta.push("elapsed <b>" + ldDur(det.elapsed_s) + "</b>");
  if(isNum(det.eta_s)) meta.push("ETA <b>" + ldDur(det.eta_s) + "</b>");
  if(det.inflight_rounds && det.inflight_rounds.length)
    meta.push("in-flight 局当前回合 <b>" + det.inflight_rounds.join(" · ") + "</b>");
  if(meta.length) h += '<div class="ldchips" style="margin-top:6px">'
    + meta.map(function(x){ return "<span>" + x + "</span>"; }).join("") + "</div>";
  if(det.recent && det.recent.length){
    h += '<div class="ldsub">最近完成（status.txt 的「最近完成」行）</div>'
       + '<div class="ldtabwrap"><table class="ldtab"><thead><tr><th>局</th><th>结果</th>'
       + '<th>hp (P0, P1)</th><th class="num">回合</th></tr></thead><tbody>';
    det.recent.forEach(function(r){
      h += "<tr><td>" + esc(r.token) + "</td><td>" + esc(r.result) + "</td><td>"
        + esc(r.hp ? r.hp.join(", ") : "—") + "</td><td class='num'>" + esc(r.rounds) + "</td></tr>";
    });
    h += "</tbody></table></div>";
  }
  h += '<details class="ldraw"><summary>看 status.txt 原文</summary><pre class="ldpre">' + esc(s.text || "") + "</pre></details>";
  box.innerHTML = h;
}

/* ---------- az_progress_seed*.txt → 表（回合 | HP0 | HP1 | G0 | G1 | P0 操作 | P1 操作）---------- */
function renderLog(lg){
  var pd = lg.parsed || {};
  var box = $("logbox");
  var h = '<table class="ldtab ldlogtab"><thead><tr><th>回合</th><th class="num">HP0</th><th class="num">HP1</th>'
        + '<th class="num">G0</th><th class="num">G1</th><th>P0 操作</th><th>P1 操作</th></tr></thead><tbody>';
  var rows = pd.rows || [];
  for(var i = 0; i < rows.length; i++){
    var r = rows[i];
    h += "<tr><td class='num'>" + r.round + "</td><td class='num'>" + r.hp0 + "</td><td class='num'>" + r.hp1
       + "</td><td class='num'>" + r.g0 + "</td><td class='num'>" + r.g1 + "</td><td class='ops'>"
       + esc((r.p0 || []).join(", ")) + "</td><td class='ops'>" + esc((r.p1 || []).join(", ")) + "</td></tr>";
  }
  h += "</tbody></table>";
  if(pd.terminal){
    var tm = pd.terminal;
    h += '<div class="ldterm" style="padding:0 8px">terminal · winner <b>' + esc(tm.winner) + "</b> · rounds <b>"
       + esc(tm.rounds) + "</b> · hp [" + esc((tm.hp || []).join(", ")) + "]</div>";
  }
  if(pd.bad_lines) h += '<div class="muted" style="padding:0 8px">（有 ' + pd.bad_lines + " 行没认出来，可展开下面原文看）</div>";
  h += '<details class="ldraw"><summary>看这个文件的原文（az_progress_seed*.txt）</summary><pre class="ldpre">'
     + esc(lg.text || "") + "</pre></details>";
  box.innerHTML = h;
}

/* ---------- 对局分析：默认 = **整个批次的所有对局**汇总；可切「当前局」 ----------
   两方按**实际测试的双方**：AI0（被测方） / 对手。座位每局会交换（ladder token 以 r 结尾 ⇒ AI0 坐 P1；
 换座 A/B 的 token 以 _p1/_p0 结尾 ⇒ AI0 坐 P1/P0 —— 见 `_common.ai0_seat_for`），
   服务端 analyze_az_progress(parsed, token) / analyze_az_batch 已把座位 P0/P1 归并成 ai0 / opp。
   数据：D.batch_analysis / lastLg.analysis。
   两组切换：anaScope = batch(全批) / one(当前局)；anaSide = both / ai0 / opp。 */
var anaSide = "both";
var anaScope = "batch";
var lastLg = null;
var lastAnaSig = "";

function _bindAna(box){
  Array.prototype.forEach.call(box.querySelectorAll(".ldtg"), function(b){
    b.onclick = function(){
      if(b.hasAttribute("data-side")) anaSide = b.getAttribute("data-side");
      else anaScope = b.getAttribute("data-scope");
      renderAnalysis(lastLg);
    };
  });
}

function renderAnalysis(lg){
  if(lg) lastLg = lg;
  var box = $("analysis");
  var batch = D && D.batch_analysis;
  var one = lastLg && lastLg.analysis;
  var an = anaScope === "batch" ? batch : one;
  var nm = (batch && batch.names) || {};
  var colA = "AI0" + (nm.ai0 ? " · " + nm.ai0 : "");
  var colO = "对手" + (nm.opp ? " · " + nm.opp : "");
  var scopeBtns = '<span class="ldtgbox">'
    + [["batch", "全批 " + (D ? D.n_games : "?") + " 局"], ["one", "当前局" + (lastLg ? " " + lastLg.token : "")]].map(function(o){
        return '<button class="ldtg' + (anaScope === o[0] ? " on" : "") + '" data-scope="' + o[0] + '">' + o[1] + '</button>';
      }).join("")
    + '</span>';
  if(!an){
    $("anaTok").textContent = anaScope === "batch" ? "全批" : "当前局";
    box.innerHTML = '<div class="ldchips" style="margin-top:2px;align-items:center">' + scopeBtns + '</div>'
      + '<div class="muted">' + (anaScope === "batch" ? "这个批次还没有可统计的回合（az_progress 还是空的？）"
                                                       : "当前局没有可统计的回合（az_progress 还是空的？）") + '</div>';
    _bindAna(box);
    return;
  }
  // 数据没变就不重画（否则 5s 自动刷新会把用户展开的「口径说明」折叠合上、也会抢走文本选择）
  var sig = anaScope + "|" + anaSide + "|" + JSON.stringify(an) + "|" + JSON.stringify(nm)
          + "|" + (D ? D.n_games : "") + "|" + (lastLg ? lastLg.token : "");
  if(sig === lastAnaSig) return;
  lastAnaSig = sig;
  var chips = [];
  var sub1, sub2, over;
  if(anaScope === "batch"){
    /* ===== 全批（默认）：所有有 az_progress 的局汇总，两方 = AI0 / 对手（已按换座归并） ===== */
    $("anaTok").textContent = "全批 · " + an.n_games + " 局（已终局 " + an.n_terminal + "）";
    chips.push("局数 <b>" + an.n_games + "</b>（已终局 " + an.n_terminal + "）");
    chips.push("总回合 <b>" + an.rounds_total + "</b>（平均 " + an.rounds_avg.toFixed(1) + " / 局 · 最长 " + an.rounds_max + "）");
    chips.push("战绩 <b>AI0 " + an.winner.ai0 + " 胜 · 对手 " + an.winner.opp + " 胜</b>");
    chips.push("座位交换：AI0 坐 P0 <b>" + an.n_p0 + "</b> 局 · 坐 P1 <b>" + an.n_r + "</b> 局（已按实际方归并）");
    chips.push("平均 HP 差 (AI0−对手) <b>" + (an.hp.diff > 0 ? "+" : "") + an.hp.diff.toFixed(2) + "</b>");
    chips.push("平均末 HP <b>AI0 " + an.hp.ai0.toFixed(1) + " · 对手 " + an.hp.opp.toFixed(1) + "</b>");
    chips.push("操作总数 <b>AI0 " + an.ops.ai0 + " · 对手 " + an.ops.opp + "</b>（不含 HOLD）");
    chips.push("HOLD（空回合）<b>AI0 " + an.hold.ai0 + " · 对手 " + an.hold.opp + "</b>");
    chips.push("动作组（单回合 ≥2 个操作）：AI0 <b>" + an.multi_rounds.ai0 + "</b> 回合 · 对手 <b>" + an.multi_rounds.opp + "</b> 回合（多出的操作：AI0 " + an.extra_ops.ai0 + " · 对手 " + an.extra_ops.opp + "）");
    sub1 = '两方概览 · 全批 ' + an.n_games + ' 局 <span class="hint">HP / 金币 = 各局末行均值 · 操作 = 求和</span>';
    sub2 = '动作分布 · 全批 ' + an.n_games + ' 局合计 · 24 类 <span class="hint">按次数降序 · 占决策 = 次数 ÷ 回合数（动作组的每个 op 各计一次）</span>';
    over = '<div class="ldtabwrap"><table class="ldtab"><thead><tr><th>指标</th><th class="num">' + esc(colA) + '</th><th class="num">' + esc(colO) + '</th></tr></thead><tbody>'
       + '<tr><td>平均末 HP</td><td class="num">' + an.hp.ai0.toFixed(2) + '</td><td class="num">' + an.hp.opp.toFixed(2) + '</td></tr>'
       + '<tr><td>平均每局 HP 最高</td><td class="num">' + an.hp_max_avg.ai0.toFixed(2) + '</td><td class="num">' + an.hp_max_avg.opp.toFixed(2) + '</td></tr>'
       + '<tr><td>平均末金币</td><td class="num">' + an.gold.ai0.toFixed(1) + '</td><td class="num">' + an.gold.opp.toFixed(1) + '</td></tr>'
       + '<tr><td>操作总数（不含 HOLD）</td><td class="num">' + an.ops.ai0 + '</td><td class="num">' + an.ops.opp + '</td></tr>'
       + '<tr><td>HOLD（空回合）</td><td class="num">' + an.hold.ai0 + '</td><td class="num">' + an.hold.opp + '</td></tr>'
       + '<tr><td>总动作数（操作 + HOLD）</td><td class="num">' + an.total_actions.ai0 + '</td><td class="num">' + an.total_actions.opp + '</td></tr>'
       + '</tbody></table></div>';
  } else {
    /* ===== 当前局（可选）：只统计选中的这一局（同样按实际方 AI0 / 对手） ===== */
    $("anaTok").textContent = lastLg.token + (lastLg.terminal ? " · 终局" : " · 进行中");
    var t = an.terminal || null;
    var seat = an.seat_ai0 === "p1" ? "P1" : "P0";
    chips.push("回合 <b>" + an.n_rounds + "</b>（round 0 – " + an.round_last + "）");
    if(t){
      var ai0won = (t.winner === (an.seat_ai0 === "p1" ? 1 : 0));
      chips.push("终局 · <b>" + (ai0won ? "AI0 胜" : "对手 胜") + "</b> · rounds <b>" + t.rounds + "</b>");
    } else chips.push("进行中（还没 terminal 行）");
    chips.push("AI0 本局坐 <b>" + seat + "</b>（token " + esc(lastLg.token) + "）");
    chips.push("HP 差 (AI0−对手) <b>" + (an.hp.diff > 0 ? "+" : "") + an.hp.diff + "</b>");
    chips.push("末 HP <b>AI0 " + an.hp.ai0 + " · 对手 " + an.hp.opp + "</b>");
    chips.push("操作总数 <b>AI0 " + an.ops.ai0 + " · 对手 " + an.ops.opp + "</b>（不含 HOLD）");
    chips.push("HOLD（空回合）<b>AI0 " + an.hold.ai0 + " · 对手 " + an.hold.opp + "</b>");
    chips.push("动作组（单回合 ≥2 个操作）：AI0 <b>" + an.multi_rounds.ai0 + "</b> 回合 · 对手 <b>" + an.multi_rounds.opp + "</b> 回合（多出的操作：AI0 " + an.extra_ops.ai0 + " · 对手 " + an.extra_ops.opp + "）");
    sub1 = '两方概览 · 当前局 ' + esc(lastLg.token) + ' <span class="hint">本局 AI0 坐 ' + seat + '</span>';
    sub2 = '动作分布 · 当前局 · 24 类 <span class="hint">按次数降序 · 占决策 = 次数 ÷ 回合数（动作组的每个 op 各计一次）</span>';
    over = '<div class="ldtabwrap"><table class="ldtab"><thead><tr><th>指标</th><th class="num">' + esc(colA) + '</th><th class="num">' + esc(colO) + '</th></tr></thead><tbody>'
       + '<tr><td>当前 HP（最后一行）</td><td class="num">' + an.hp.ai0 + '</td><td class="num">' + an.hp.opp + '</td></tr>'
       + '<tr><td>HP 最高 / 最低</td><td class="num">' + an.hp_max.ai0 + ' / ' + an.hp_min.ai0 + '</td><td class="num">' + an.hp_max.opp + ' / ' + an.hp_min.opp + '</td></tr>'
       + '<tr><td>金币（最后一行）</td><td class="num">' + an.gold.ai0 + '</td><td class="num">' + an.gold.opp + '</td></tr>'
       + '<tr><td>金币最高</td><td class="num">' + an.gold_max.ai0 + '</td><td class="num">' + an.gold_max.opp + '</td></tr>'
       + '<tr><td>操作总数（不含 HOLD）</td><td class="num">' + an.ops.ai0 + '</td><td class="num">' + an.ops.opp + '</td></tr>'
       + '<tr><td>HOLD（空回合）</td><td class="num">' + an.hold.ai0 + '</td><td class="num">' + an.hold.opp + '</td></tr>'
       + '<tr><td>总动作数（操作 + HOLD）</td><td class="num">' + an.total_actions.ai0 + '</td><td class="num">' + an.total_actions.opp + '</td></tr>'
       + '</tbody></table></div>';
  }
  /* --- 右列：动作分布（完整 24 类；PPO .bpop-t 样式 .ppotab） --- */
  var dist = '<div class="ldsub" style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">'
      + '<span>' + sub2 + '</span>'
      + '<span class="ldtgbox">'
      + [["both", "双方"], ["ai0", "仅 AI0"], ["opp", "仅 对手"]].map(function(o){
          return '<button class="ldtg' + (anaSide === o[0] ? " on" : "") + '" data-side="' + o[0] + '">' + o[1] + '</button>';
        }).join("")
      + '</span></div>';
  var cls = (an.classes || []).slice();
  var tot0 = an.total_actions.ai0, tot1 = an.total_actions.opp;
  // v1.38：分母改成「决策数 = 回合数」（同 PPO 的「占决策」）—— 一回合多操作（动作组）每个 op 各算一次 ⇒ 合计可以 >100%
  var decRounds = (anaScope === "batch") ? an.rounds_total : an.n_rounds;
  var pct = function(n, tot){ return tot ? (100 * n / tot).toFixed(2) + "%" : "0.00%"; };
  var shown = 0;
  if(anaSide === "both"){
    // v1.37 用户：占比为 0 的动作类不显示（双方都 0 ⇒ 隐藏）
    cls = cls.filter(function(k){ return (k.ai0 + k.opp) > 0; });
    shown = cls.length;
    cls.sort(function(a, b){ return (b.ai0 + b.opp) - (a.ai0 + a.opp) || a.cls - b.cls; });
    dist += '<div class="ldtabwrap"><table class="ppotab"><thead><tr><th>类</th><th>名称</th><th>AI0 次数</th>'
       + '<th>AI0 占决策</th><th>对手 次数</th><th>对手 占决策</th></tr></thead><tbody>';
    cls.forEach(function(k){
      dist += '<tr><td>' + k.cls + '</td><td class="nm">' + esc(k.name) + '</td>'
         + '<td class="num">' + k.ai0 + '</td><td class="num">' + pct(k.ai0, decRounds) + '</td>'
         + '<td class="num">' + k.opp + '</td><td class="num">' + pct(k.opp, decRounds) + '</td></tr>';
    });
    dist += '<tr><td></td><td class="nm"><b>合计</b></td><td class="num"><b>' + tot0 + '</b></td><td class="num">' + pct(tot0, decRounds) + '</td>'
       + '<td class="num"><b>' + tot1 + '</b></td><td class="num">' + pct(tot1, decRounds) + '</td></tr>';
  } else {
    var side = anaSide;
    var tot = side === "ai0" ? tot0 : tot1;
    var slabel = side === "ai0" ? "AI0" : "对手";
    // 只看一方时：这一方 0 次的类隐藏
    cls = cls.filter(function(k){ return k[side] > 0; });
    shown = cls.length;
    cls.sort(function(a, b){ return (b[side] - a[side]) || a.cls - b.cls; });
    dist += '<div class="ldtabwrap"><table class="ppotab"><thead><tr><th>类</th><th>名称</th><th>' + slabel
       + ' 次数</th><th>占决策</th></tr></thead><tbody>';
    cls.forEach(function(k){
      dist += '<tr><td>' + k.cls + '</td><td class="nm">' + esc(k.name) + '</td>'
         + '<td class="num">' + k[side] + '</td><td class="num">' + pct(k[side], decRounds) + '</td></tr>';
    });
    dist += '<tr><td></td><td class="nm"><b>合计</b></td><td class="num"><b>' + tot + '</b></td><td class="num">' + pct(tot, decRounds) + '</td></tr>';
  }
  dist += '</tbody></table></div>';
  dist += '<div class="muted" style="font-size:11px;padding:3px 4px 0">显示 ' + shown + ' / 24 类（次数为 0 的类已隐藏）· 占决策分母 = ' + decRounds + ' 回合</div>';
  /* --- 组装：chips → [两方概览（下挂口径折叠） | 动作分布] 横着并排（v1.36） --- */
  var note;
  if(anaScope === "batch"){
    note = '数据：本批所有有 az_progress 的局（' + an.n_games + ' 局）逐回合行汇总 —— '
       + 'HP / 金币 = 各局最后一行的平均（HP 差 = 逐局 (AI0−对手) 的平均），操作数 / 动作分布 = 逐局求和。'
       + '两方 = 实际测试的双方：<b>AI0（被测方）</b> = ' + esc(nm.ai0 || "?") + '，<b>对手</b> = ' + esc(nm.opp || "?") + '。'
       + '座位每局交换 —— 座次口径：ladder 的 token 以 r 结尾 ⇒ AI0 坐 P1，否则 P0；换座 A/B 的 token 以 _p1/_p0 结尾 ⇒ AI0 坐 P1/P0（后缀 = A 臂席位）。'
       + '本批 AI0 坐 P1 ' + an.n_r + ' 局 · 坐 P0 ' + an.n_p0 + ' 局；'
       + '以上数字已把日志里的座位 P0/P1 按实际方归并（逐局表的 HP0/P0 仍是座位）。'
       + '动作按 24 类（同 PPO 叶子面板：0 BUILD_BASIC、1..15 UP_*、16 DOWNGRADE、17 LIGHTNING … 23 HOLD）；'
       + 'UPGRADE 按 tgt= 目标塔型归到对应类。空回合（P0=[]）记 HOLD（类 23）。'
       + '动作组（一回合出多个操作，如 DOWNGRADE(id=4), BUILD(11,4)）：组里每个操作按自己的类各计一次（→ 类 16 + 类 0），不把整组算成一类。'
       + '占决策 = 次数 ÷ 该方决策数（= 回合数 ' + an.rounds_total + '，双方同分母）⇒ 动作组让合计 >100%：AI0 ' + pct(an.total_actions.ai0, decRounds) + ' · 对手 ' + pct(an.total_actions.opp, decRounds) + '。本批动作组：AI0 ' + an.multi_rounds.ai0 + ' 回合 · 对手 ' + an.multi_rounds.opp + ' 回合（多出操作 AI0 ' + an.extra_ops.ai0 + ' / 对手 ' + an.extra_ops.opp + '）。'
       + ((an.unknown && (an.unknown.ai0 || an.unknown.opp)) ? ' ⚠ 有认不出类的操作：AI0 ' + an.unknown.ai0 + ' / 对手 ' + an.unknown.opp + '（未计入）。' : '');
  } else {
    note = '数据：该局 az_progress_seed*.txt 的逐回合行（日志里 HP0/HP1、G0/G1、P0/P1 是<b>座位</b>）。'
       + '本局 AI0 坐 ' + (an.seat_ai0 === "p1" ? "P1" : "P0") + '（token ' + esc(lastLg.token) + '）⇒ 上表按实际方 AI0 / 对手 归并。'
       + '动作按 24 类（类号/类名同 PPO 叶子面板：0 BUILD_BASIC、1..15 UP_*、16 DOWNGRADE、17 LIGHTNING … 23 HOLD）；'
       + 'UPGRADE 按 tgt= 目标塔型归到对应类。空回合（P0=[]）记 HOLD（类 23）。'
       + '动作组（一回合多个操作）里每个操作按自己的类各计一次；占决策 = 次数 ÷ 回合数 ' + an.n_rounds + ' ⇒ 动作组让合计 >100%：AI0 ' + pct(an.total_actions.ai0, decRounds) + ' · 对手 ' + pct(an.total_actions.opp, decRounds) + '。本局动作组：AI0 ' + an.multi_rounds.ai0 + ' 回合 · 对手 ' + an.multi_rounds.opp + ' 回合。'
       + ((an.unknown && (an.unknown.ai0 || an.unknown.opp)) ? ' ⚠ 有认不出类的操作：AI0 ' + an.unknown.ai0 + ' / 对手 ' + an.unknown.opp + '（未计入）。' : '')
       + ' 胜负以逐局日志的 RESULT 为准。';
  }
  var h = '<div class="ldchips" style="margin-top:0;align-items:center">' + scopeBtns
      + chips.map(function(x){ return "<span>" + x + "</span>"; }).join("") + '</div>';
  h += '<div class="anacols"><div class="anaover"><div class="ldsub">' + sub1 + '</div>' + over
     + '<details class="ldraw"><summary>口径说明 / 数据来源</summary><div class="ana-sub">' + note + '</div></details>'
     + '</div><div class="anadist">' + dist + '</div></div>';
  box.innerHTML = h;
  _bindAna(box);
}

function syncLog(){
  if(!sel || !D){ $("logbox").innerHTML = ""; $("loghead").textContent = ""; return; }
  var tok = sel;
  var box = $("logbox");
  fetch("/api/ladder_detail?tag=" + encodeURIComponent(TAG) + "&token=" + encodeURIComponent(tok), {cache: "no-store"})
    .then(function(r){ return r.json(); })
    .then(function(d){
      if(tok !== sel) return;                 // 期间又点了别的局
      if(!d.ok || !d.log){ $("loghead").textContent = "读不了：" + ((d && d.error) || "?"); return; }
      var lg = d.log;
      $("loghead").textContent = lg.file + " · " + lg.lines + " 行 · " + (lg.size/1024).toFixed(1)
        + " KB · 最后写入 " + ldAge(lg.age_s)
        + (lg.rounds != null ? " · 终局 " + lg.rounds + " 回合" : (lg.round != null ? " · 进行到第 " + lg.round + " 回合" : ""));
      renderAnalysis(lg);                     // 右上「对局分析」跟着当前局走（实际双方 AI0 / 对手）
      if(lg.text !== lastText){
        var atBottom = box.scrollTop + box.clientHeight >= box.scrollHeight - 40;
        renderLog(lg);
        lastText = lg.text;
        // 换了局 ⇒ 直接滚到最新回合；同一局刷新 ⇒ 只有原来贴着底部才跟着滚
        if(tok !== lastTok || atBottom) box.scrollTop = box.scrollHeight;
        lastTok = tok;
      } else if(tok !== lastTok){
        box.scrollTop = box.scrollHeight; lastTok = tok;
      }
    })
    .catch(function(e){ $("loghead").textContent = "读不了：" + e; });
}

(function init(){
  $("tags").onchange = function(){ location.href = "/ladder?tag=" + encodeURIComponent(this.value); };
  $("reload").onclick = function(){ load(); };
  load();
  setInterval(function(){ if($("auto").checked) load(); }, 5000);
})();
</script>
</body></html>
"""


def render(tag: str, options: list[tuple[str, str]]) -> str:
    """`tag` = 当前批次（TAG）；`options` = [(value, label), ...]（下拉框，和 ladder 的 params 同一份）。"""
    tag = str(tag or "")
    opts = []
    for value, label in (options or []):
        v = _esc(value)
        lab = _esc(label)
        opts.append(f'<option value="{v}"' + (" selected" if str(value) == tag else "") + f">{lab}</option>")
    back = "/#?s=ladder&p_tag=" + _esc(tag) if tag else "/#?s=ladder"
    return (_PAGE.replace("__TAGJSON__", json.dumps(tag, ensure_ascii=False))
                 .replace("__TITLE__", _esc(tag))
                 .replace("__BACK__", back)
                 .replace("__OPTIONS__", "\n".join(opts)))
