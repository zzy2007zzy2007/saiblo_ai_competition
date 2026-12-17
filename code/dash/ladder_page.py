"""对局批次详情页（`GET /ladder?tag=<TAG>`）。

v1.28 的对局批次详情原来是 dash 主页里的一个浮层；v1.29 起改成**独立页面**：
从主页「对局批次」的批次 TAG 表点一行 → `location.href = "/ladder?tag=<TAG>"`。
页面上另有一个像 PPO 面板那样的**批次下拉框**（选别的批次 → 换 URL 重新加载）。

内容（数据来自同一个 `/api/ladder_detail?tag=..[&token=..]`）：
  * 顶部：← 返回看板 · 批次下拉框 · 刷新 · 自动刷新 5s · 最后更新时间
  * 概览 chips：status done/total · 进度文件 N 局（已终局 / 进行中）· elapsed · ETA · status W/L（仅对照）
  * `status.txt` 原文
  * 逐局进度日志 `az_progress_seed*.txt`：左列一局一行（终局/进行中 · 回合 · HP · 行数），
    点一局 → 右栏逐回合全文（默认选 mtime 最新的一局，滚到最新回合）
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
.ldlog{max-height:62vh;white-space:pre}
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
    <h4>status.txt · 总进度（原文）</h4>
    <pre class="ldpre" id="status">加载中…</pre>
    <h4>逐局进度日志 · az_progress_seed*.txt（每局一个文件；点左边一局看它的逐回合记录）</h4>
    <div class="ldcols">
      <div class="ldlist" id="list"></div>
      <div class="ldlogwrap">
        <div class="ldloghead" id="loghead"></div>
        <pre class="ldpre ldlog" id="log"></pre>
      </div>
    </div>
  </div>
</div>
<script>
var TAG = __TAGJSON__;
var sel = "", D = null, lastText = "", scrolledFor = "";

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
  $("status").textContent = d.status.exists ? d.status.text : "该批次没有 status.txt（进度只能从 az_progress 推断）";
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
  if(on && on.scrollIntoView && scrolledFor !== sel){
    on.scrollIntoView({block: "nearest"});
    scrolledFor = sel;
  }
}

function syncLog(){
  if(!sel || !D){ $("log").textContent = "（没有可选的局）"; $("loghead").textContent = ""; return; }
  var tok = sel;
  var log = $("log");
  fetch("/api/ladder_detail?tag=" + encodeURIComponent(TAG) + "&token=" + encodeURIComponent(tok), {cache: "no-store"})
    .then(function(r){ return r.json(); })
    .then(function(d){
      if(tok !== sel) return;                 // 期间又点了别的局
      if(!d.ok || !d.log){ $("loghead").textContent = "读不了：" + ((d && d.error) || "?"); return; }
      var atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 40;
      $("loghead").textContent = d.log.file + " · " + d.log.lines + " 行 · " + (d.log.size/1024).toFixed(1)
        + " KB · 最后写入 " + ldAge(d.log.age_s);
      if(d.log.text !== lastText){ log.textContent = d.log.text; lastText = d.log.text; }
      if(atBottom) log.scrollTop = log.scrollHeight;   // 跟着最新回合走（用户往上翻看时不动）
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
