"""HTTP 服务 + 单页前端（只用标准库 `http.server`，零构建、零 CDN、图表内联 SVG）。

路由：

    GET /                     单页应用（HTML/CSS/JS 全内联）
    GET /api/sources          来源列表（注册表自动生成）
    GET /api/source?name=..   单个来源的 payload；`p_xxx=yyy` 透传给来源的 params
    GET /api/raw?path=..&n=.. 看底层文件前 n 行（只允许仓库内路径）
    GET /api/ping             存活 + 缓存命中率

后台线程每 5 s 把"正在跑"的部分（总览 payload）预热一遍，让 HTTP 响应走缓存。
"""
from __future__ import annotations

import json
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import cache, registry
from .sources.base import REPO

DEFAULT_PORT = 8770
DEFAULT_REFRESH = 5.0
WARM_INTERVAL = 5.0
RAW_MAX_BYTES = 256_000


# --------------------------------------------------------------------------- 内联前端
PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>进度看板 · dash</title>
<style>
*{box-sizing:border-box}
:root{--bg:#0f1419;--panel:#161c24;--panel2:#1c242e;--line:#2a3441;--fg:#d7e2ec;--dim:#8b9bab;
--run:#3ddc84;--done:#5b6b7c;--stale:#e0b341;--acc:#4aa8ff}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);
font:13px/1.5 "Segoe UI","Microsoft YaHei",system-ui,sans-serif}
#app{display:flex;height:100vh;overflow:hidden}
#side{width:196px;min-width:196px;background:var(--panel);border-right:1px solid var(--line);
display:flex;flex-direction:column;overflow:hidden}
#side h1{font-size:14px;margin:0;padding:12px 14px 10px;border-bottom:1px solid var(--line);letter-spacing:.5px}
#side h1 small{color:var(--dim);font-weight:400;font-size:11px}
#srclist{flex:1;overflow:auto;padding:6px 0}
.src{padding:8px 14px;cursor:pointer;border-left:3px solid transparent;color:var(--dim);white-space:nowrap;
overflow:hidden;text-overflow:ellipsis}
.src:hover{background:var(--panel2);color:var(--fg)}
.src.on{background:var(--panel2);color:#fff;border-left-color:var(--acc);font-weight:600}
.src .slug{color:#5b6b7c;font-size:11px;margin-left:4px}
#sidefoot{padding:8px 12px;border-top:1px solid var(--line);color:#5b6b7c;font-size:11px;line-height:1.4}
#main{flex:1;overflow:auto;padding:0 16px 60px}
#topbar{position:sticky;top:0;z-index:5;background:linear-gradient(var(--bg) 78%,transparent);
padding:12px 0 8px;display:flex;align-items:center;gap:12px;flex-wrap:wrap}
#title{font-size:16px;font-weight:600}
#topbar .tools{margin-left:auto;display:flex;align-items:center;gap:8px;color:var(--dim);font-size:12px}
select,button,input{background:var(--panel2);color:var(--fg);border:1px solid var(--line);border-radius:4px;
padding:3px 6px;font:inherit;font-size:12px}
button{cursor:pointer}button:hover{border-color:var(--acc)}
#params{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:2px 0 10px}
#params label{color:var(--dim);font-size:12px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(248px,1fr));gap:10px;margin-bottom:14px}
.card{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--done);border-radius:6px;
padding:9px 11px;text-decoration:none;color:inherit;display:block}
a.card:hover{border-color:var(--acc)}
.card.running{border-left-color:var(--run)}
.card.warn{border-left-color:var(--stale)}
.card.stale{border-left-color:var(--done)}
.card .t{color:var(--dim);font-size:11px;margin-bottom:3px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.card .v{font-size:17px;font-weight:600;word-break:break-all}
.card .s{color:#7f8f9f;font-size:11px;margin-top:3px;line-height:1.35}
.charts{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:10px;margin-bottom:14px}
.chart{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px 10px}
.chart .h{font-size:12px;color:var(--dim);margin-bottom:4px}
.chart svg{width:100%;height:auto;display:block}
.chart .n{font-size:11px;color:#6b7b8b;margin-top:3px}
.tbl{background:var(--panel);border:1px solid var(--line);border-radius:6px;margin-bottom:14px;overflow:hidden}
.tbl .th{display:flex;align-items:center;gap:10px;padding:8px 10px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.tbl .th .name{font-weight:600;font-size:13px}
.tbl .th .info{color:var(--dim);font-size:12px}
.tbl .th .sp{margin-left:auto;display:flex;gap:6px;align-items:center}
.tbl .note{padding:6px 10px;color:#8b9bab;font-size:11px;background:#12181f;border-bottom:1px solid var(--line)}
.wrap{overflow:auto;max-height:66vh}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
th,td{padding:4px 8px;text-align:left;border-bottom:1px solid #1e2630;white-space:nowrap}
th{position:sticky;top:0;background:#1a2230;color:#a9bccd;cursor:pointer;user-select:none;font-weight:600}
th:hover{color:#fff}
td{color:#c8d6e2}
tbody tr:hover{background:#1a2230}
tbody tr:nth-child(even){background:#141a21}
.pager{display:flex;gap:8px;align-items:center;padding:6px 10px;color:var(--dim);font-size:12px;
border-top:1px solid var(--line)}
.paths{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px 10px;margin-bottom:14px}
.paths .h{font-size:12px;color:var(--dim);margin-bottom:6px}
.pathrow{display:flex;gap:8px;align-items:center;padding:2px 0}
.pathrow code{color:#9fd2ff;font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pathrow button{padding:1px 7px;font-size:11px}
pre.rawbox{background:#0b1016;border:1px solid var(--line);border-radius:4px;padding:8px;max-height:340px;
overflow:auto;font-size:11px;color:#a8bccd;margin:6px 0 0}
.notes{background:#141a21;border:1px solid var(--line);border-left:3px solid var(--acc);border-radius:6px;
padding:8px 12px;margin-bottom:14px;color:#93a4b5;font-size:11.5px}
.notes b{color:#c8d6e2}
.notes ul{margin:4px 0 0;padding-left:18px}
.notes li{margin:2px 0}
details.text{background:var(--panel);border:1px solid var(--line);border-radius:6px;margin-bottom:14px}
details.text>summary{padding:8px 10px;cursor:pointer;font-weight:600;font-size:13px}
details.text>pre{margin:0;padding:10px;background:#0b1016;max-height:60vh;overflow:auto;
font-size:11.5px;color:#a8bccd;white-space:pre-wrap;word-break:break-word}
.err{background:#3a1d1d;border:1px solid #6b2f2f;color:#ffb4b4;border-radius:6px;padding:8px 12px;
margin-bottom:12px;font-size:12px;white-space:pre-wrap}
.muted{color:#5b6b7c}
/* ---- 自定义视图（来源的 view() 返回的 HTML）：PPO 用原版面板 iframe ---- */
.pv-bar{display:flex;align-items:center;gap:10px;margin:2px 0 8px;color:var(--dim);font-size:12px;flex-wrap:wrap}
.pv-bar .pv-t{font-weight:600;color:var(--fg);font-size:13px}
.pv-link{margin-left:auto;color:var(--acc);text-decoration:none}
.pv-link:hover{text-decoration:underline}
iframe.dashframe{width:100%;height:calc(100vh - 172px);min-height:560px;border:1px solid var(--line);
border-radius:6px;background:#12161c;display:block}
body.viewmode #refreshlbl, body.viewmode #refreshsel, body.viewmode #reloadbtn{display:none}
body.viewmode #viewhint{display:inline !important}
/* ---- 对局批次详情浮层（点 ladder 批次表的行 → openLadderDetail）---- */
tr.rowlink{cursor:pointer}
tr.rowlink:hover td{background:var(--panel2)}
#ldet{position:fixed;inset:0;z-index:200;background:rgba(0,0,0,.62);display:none;align-items:flex-start;
justify-content:center;padding:3vh 16px}
#ldet.on{display:flex}
#ldet .ldbox{width:min(1480px,97vw);max-height:94vh;display:flex;flex-direction:column;background:var(--bg);
border:1px solid var(--line);border-radius:8px;box-shadow:0 12px 40px rgba(0,0,0,.6);overflow:hidden}
#ldet .ldhead{display:flex;align-items:center;gap:10px;padding:10px 14px;border-bottom:1px solid var(--line);
background:var(--panel);flex-wrap:wrap}
#ldet .ldhead b{font-size:14px}
#ldet .ldhead #ldreload{margin-left:auto}
#ldet .ldbody{overflow:auto;padding:10px 14px 16px}
#ldet h4{margin:12px 0 4px;font-size:12.5px;color:var(--acc)}
#ldet .ldchips{display:flex;flex-wrap:wrap;gap:6px 16px;margin:2px 0 4px;color:var(--dim);font-size:12px}
#ldet .ldchips b{color:var(--fg)}
.ldpre{background:#0b1016;border:1px solid var(--line);border-radius:5px;margin:0;padding:8px 10px;
font-size:11.5px;line-height:1.45;color:#a8bccd;white-space:pre;overflow:auto}
.ldcols{display:flex;gap:10px;align-items:flex-start;min-height:0}
.ldlist{flex:0 0 330px;max-height:54vh;overflow:auto;border:1px solid var(--line);border-radius:5px;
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
.ldlog{max-height:54vh;white-space:pre}
</style></head><body>
<div id="app">
  <aside id="side">
    <h1>进度看板 <small>dash</small></h1>
    <div id="srclist"></div>
    <div id="sidefoot">只读 · 零依赖<br><span id="sideinfo"></span></div>
  </aside>
  <main id="main">
    <div id="topbar">
      <div id="title">加载中…</div>
      <div class="tools">
        <span id="refreshlbl">自动刷新</span>
        <select id="refreshsel"></select>
        <button id="reloadbtn">立即刷新</button>
        <span id="viewhint" class="muted" style="display:none">（本页由面板自己刷新）</span>
        <span id="stamp"></span>
      </div>
    </div>
    <div id="params"></div>
    <div id="err"></div>
    <div id="custom"></div>
    <div id="cards" class="cards"></div>
    <div id="charts" class="charts"></div>
    <div id="texts"></div>
    <div id="tables"></div>
    <div id="paths"></div>
    <div id="notes"></div>
  </main>
</div>
<script>
"use strict";
var DEF_REFRESH = __REFRESH__;
  var S = {sources: [], cur: null, params: {}, data: null, refresh: DEF_REFRESH,
           timer: 0, tstate: {}, last: 0, viewHTML: null, hasView: false};

function $(sel, el){ return (el||document).querySelector(sel); }
function esc(s){ return String(s==null?"":s).replace(/[&<>"']/g, function(c){
  return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]; }); }
/* 极简 markdown：只有 `代码` 和 **粗体** 两种（说明文字里用得多，别整段显示反引号） */
function md(s){
  return esc(s).replace(/`([^`]+)`/g, '<code style="color:#9fd2ff">$1</code>')
               .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
}
function fmtNum(v){
  if(v==null||v===""||isNaN(v)) return esc(v==null?"":v);
  var n = Number(v);
  if(Math.abs(n)>=1e6||(Math.abs(n)<1e-3&&n!==0)) return n.toExponential(3);
  if(Number.isInteger(n)) return n.toLocaleString();
  return (Math.abs(n)>=100? n.toFixed(1) : n.toPrecision(4));
}
function isNum(v){ return typeof v==="number" && isFinite(v); }

/* ---------------------------------------------------------------- 路由（hash） */
function parseHash(){
  var h = (location.hash||"").replace(/^#\??/,"");
  var q = {};
  h.split("&").forEach(function(kv){
    if(!kv) return;
    var i = kv.indexOf("=");
    if(i<0) { q.s = decodeURIComponent(kv); }
    else q[decodeURIComponent(kv.slice(0,i))] = decodeURIComponent(kv.slice(i+1));
  });
  var out = {s: q.s||"overview", params: {}};
  Object.keys(q).forEach(function(k){ if(k.indexOf("p_")===0) out.params[k.slice(2)] = q[k]; });
  return out;
}
function writeHash(){
  var parts = ["s="+encodeURIComponent(S.cur)];
  Object.keys(S.params).forEach(function(k){
    if(S.params[k]) parts.push("p_"+encodeURIComponent(k)+"="+encodeURIComponent(S.params[k]));
  });
  try{ history.replaceState(null,"","#"+parts.join("&")); }catch(e){}
}
function go(name, params){
  if(name && name!==S.cur) S.tstate = {};
  S.cur = name||S.cur;
  if(params) S.params = Object.assign({}, params);
  writeHash();
  renderSidebar();
  loadData();
}

/* ---------------------------------------------------------------- 数据 */
function loadSources(){
  return fetch("api/sources",{cache:"no-store"}).then(function(r){return r.json();}).then(function(d){
    S.sources = d.sources||[];
    var h = parseHash();
    S.cur = h.s; S.params = h.params;
    if(!S.sources.some(function(s){return s.name===S.cur;})) S.cur = (S.sources[0]||{}).name;
    $("#sideinfo").textContent = "来源 "+S.sources.length+" 个 · v"+(d.version||"?");
    renderSidebar();
    return loadData();
  }).catch(function(e){ $("#err").innerHTML = '<div class="err">拉 /api/sources 失败：'+esc(e)+'</div>'; });
}
function loadData(){
  var q = ["name="+encodeURIComponent(S.cur)];
  Object.keys(S.params).forEach(function(k){ if(S.params[k]) q.push("p_"+encodeURIComponent(k)+"="+encodeURIComponent(S.params[k])); });
  if(S.hasView) q.push("light=1");          // 上一步发现这个来源有自定义视图 ⇒ 只拉 view
  var t0 = Date.now();
  return fetch("api/source?"+q.join("&"),{cache:"no-store"}).then(function(r){return r.json();}).then(function(d){
    S.data = d; S.hasView = !!d.view; S.last = Date.now();
    render(d, Date.now()-t0);
  }).catch(function(e){
    $("#err").innerHTML = '<div class="err">拉数据失败：'+esc(e)+'（'+(S.refresh>0?S.refresh+"s 后重试":"点『立即刷新』重试")+'）</div>';
    schedule();
  });
}
function schedule(){
  if(S.timer) clearTimeout(S.timer);
  if(S.refresh>0) S.timer = setTimeout(loadData, S.refresh*1000);
}

/* ---------------------------------------------------------------- 侧栏 */
function renderSidebar(){
  var h = "";
  S.sources.forEach(function(s){
    h += '<div class="src'+(s.name===S.cur?" on":"")+'" data-name="'+esc(s.name)+'">'
       + esc(s.title)+'<span class="slug">'+esc(s.name)+'</span></div>';
  });
  $("#srclist").innerHTML = h;
  Array.prototype.forEach.call(document.querySelectorAll(".src"), function(el){
    el.onclick = function(){ go(el.getAttribute("data-name"), {}); };
  });
}

/* ---------------------------------------------------------------- 渲染 */
function render(d, ms){
  $("#title").textContent = (d.title||d.name||"?") + (d.ok?"":"  ⚠");
  $("#stamp").textContent = new Date().toLocaleTimeString() + " · " + ms + "ms";
  $("#err").innerHTML = "";
  if(d.errors && d.errors.length)
    $("#err").innerHTML = '<div class="err">'+(d.errors.map(esc).join("\n"))+'</div>';
  if(!d.ok){
    $("#err").innerHTML += '<div class="err">'+esc(d.error||"未知错误")+'</div>';
    ["#custom","#cards","#charts","#tables","#texts","#paths","#notes"].forEach(function(x){ $(x).innerHTML=""; });
    schedule(); return;
  }
  renderParams(d);
  document.body.classList.toggle("viewmode", !!d.view);
  if(d.view){ renderCustom(d); } else { renderGeneric(d); }
  renderNotes(d.notes||[]);
  schedule();
}
/* 来源自定义视图：HTML 只在内容变化时重建（iframe 不会每 5s 重载）；
   里面 <script type="text/x-dash-view"> 会被 eval，可以定义 window.__dashView(d, host) 做动态更新。 */
function renderCustom(d){
  ["#cards","#charts","#tables","#texts","#paths"].forEach(function(x){ $(x).innerHTML=""; });
  var host = $("#custom");
  if(S.viewHTML !== d.view){
    host.innerHTML = d.view;
    S.viewHTML = d.view;
    Array.prototype.forEach.call(host.querySelectorAll('script[type="text/x-dash-view"]'), function(sc){
      try{ (0, eval)(sc.textContent); }catch(e){ console.error("dash view script:", e); }
    });
  }
  if(typeof window.__dashView === "function"){
    try{ window.__dashView(d, host); }catch(e){ console.error("dash view:", e); }
  }
}
function renderGeneric(d){
  $("#custom").innerHTML = ""; S.viewHTML = null;
  renderCards(d.cards||[]);
  renderCharts(d.series||[]);
  renderTexts(d.texts||[]);
  renderTables(d.tables||[]);
  renderPaths(d.paths||[]);
}
function renderParams(d){
  var ps = d.params||[], cur = d.params_value||{};
  if(!ps.length){ $("#params").innerHTML=""; return; }
  var h = "";
  ps.forEach(function(p){
    h += '<label>'+esc(p.label)+' <select data-p="'+esc(p.name)+'">';
    (p.options||[]).forEach(function(o){
      var sel = String(cur[p.name]||p.default||"")===String(o.value) ? " selected":"";
      h += '<option value="'+esc(o.value)+'"'+sel+'>'+esc(o.label)+'</option>';
    });
    h += '</select></label>';
  });
  $("#params").innerHTML = h;
  Array.prototype.forEach.call(document.querySelectorAll("#params select"), function(el){
    el.onchange = function(){
      var np = Object.assign({}, S.params);
      np[el.getAttribute("data-p")] = el.value;
      S.tstate = {};
      go(S.cur, np);
    };
  });
}
function renderCards(cards){
  var h = "";
  cards.forEach(function(c){
    var cls = "card" + (c.state==="running"?" running":(c.state==="stale"?" stale":""));
    var inner = '<div class="t">'+esc(c.title)+'</div><div class="v">'+esc(c.value)+'</div>'
              + (c.sub? '<div class="s">'+md(c.sub)+'</div>' : "");
    h += c.href
      ? '<a class="'+cls+'" href="'+esc(c.href)+'" data-href="'+esc(c.href)+'">'+inner+'</a>'
      : '<div class="'+cls+'">'+inner+'</div>';
  });
  $("#cards").innerHTML = h;
  Array.prototype.forEach.call(document.querySelectorAll("a.card"), function(a){
    a.onclick = function(ev){
      ev.preventDefault();
      var h2 = a.getAttribute("data-href").replace(/^#\??/,"");
      var q = {};
      h2.split("&").forEach(function(kv){
        var i = kv.indexOf("=");
        if(i>0) q[kv.slice(0,i)] = decodeURIComponent(kv.slice(i+1));
      });
      var name = q.s || S.cur, np = {};
      Object.keys(q).forEach(function(k){ if(k.indexOf("p_")===0) np[k.slice(2)] = q[k]; });
      go(name, np);
    };
  });
}

/* ---------------------------------------------------------------- 内联 SVG 图表 */
function chartSVG(s){
  var W=620,H=170,L=52,R=12,T=12,B=24;
  var xs = s.x||[], ys = s.y||[];
  var pts = [];
  for(var i=0;i<ys.length;i++){ if(isNum(ys[i])) pts.push({i:i, x:xs[i], y:ys[i]}); }
  if(!pts.length) return '<div class="muted">（没有数据）</div>';
  var mn=pts[0].y, mx=pts[0].y;
  pts.forEach(function(p){ if(p.y<mn)mn=p.y; if(p.y>mx)mx=p.y; });
  if(mn===mx){ mn-=1; mx+=1; }
  var pad=(mx-mn)*0.10; mn-=pad; mx+=pad;
  var n = ys.length;
  var X = function(i){ return L + (n<=1? (W-L-R)/2 : (W-L-R)*i/(n-1)); };
  var Y = function(v){ return T + (H-T-B)*(1-(v-mn)/(mx-mn)); };
  var g = "";
  // 网格 + y 轴刻度
  for(var k=0;k<=2;k++){
    var v = mn + (mx-mn)*k/2, yy = Y(v);
    g += '<line x1="'+L+'" y1="'+yy.toFixed(1)+'" x2="'+(W-R)+'" y2="'+yy.toFixed(1)+'" stroke="#232d38"/>';
    g += '<text x="'+(L-6)+'" y="'+(yy+3.5).toFixed(1)+'" fill="#6b7b8b" font-size="10" text-anchor="end">'
       + esc(fmtNum(Math.abs(v)>=100? +v.toFixed(0) : +v.toPrecision(3)))+'</text>';
  }
  if(mn<0 && mx>0){
    g += '<line x1="'+L+'" y1="'+Y(0).toFixed(1)+'" x2="'+(W-R)+'" y2="'+Y(0).toFixed(1)
       + '" stroke="#3a4a5c" stroke-dasharray="3 3"/>';
  }
  if(s.kind==="bar"){
    var bw = Math.max(1.5, Math.min(14, (W-L-R)/Math.max(1,n)*0.7));
    var y0 = Y(Math.min(Math.max(0,mn),mx));
    pts.forEach(function(p){
      var y1 = Y(p.y), y = Math.min(y0,y1), hh = Math.max(1,Math.abs(y0-y1));
      g += '<rect x="'+(X(p.i)-bw/2).toFixed(1)+'" y="'+y.toFixed(1)+'" width="'+bw.toFixed(1)
         + '" height="'+hh.toFixed(1)+'" fill="'+(p.y>=0?"#4aa8ff":"#e0704a")+'" opacity="0.85"/>';
    });
  }else{
    var seg=[], last=null;
    pts.forEach(function(p){
      if(last!==null && p.i!==last+1){ g += poly(seg); seg=[]; }
      seg.push(p); last=p.i;
    });
    if(seg.length) g += poly(seg);
    if(pts.length<=80){
      pts.forEach(function(p){
        g += '<circle cx="'+X(p.i).toFixed(1)+'" cy="'+Y(p.y).toFixed(1)+'" r="1.8" fill="#4aa8ff"/>';
      });
    }
  }
  function poly(arr){
    if(arr.length<2) return "";
    var d = arr.map(function(p){ return X(p.i).toFixed(1)+","+Y(p.y).toFixed(1); }).join(" ");
    return '<polyline fill="none" stroke="#4aa8ff" stroke-width="1.6" points="'+d+'"/>';
  }
  // x 轴首尾标签
  var first = xs[0], lastx = xs[xs.length-1];
  g += '<text x="'+L+'" y="'+(H-6)+'" fill="#6b7b8b" font-size="10">'+esc(first==null?"":first)+'</text>';
  g += '<text x="'+(W-R)+'" y="'+(H-6)+'" fill="#6b7b8b" font-size="10" text-anchor="end">'+esc(lastx==null?"":lastx)+'</text>';
  g += '<rect x="0" y="0" width="'+W+'" height="'+H+'" fill="none" stroke="#232d38"/>';
  return '<svg viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none">'+g+'</svg>';
}
function renderCharts(series){
  if(!series.length){ $("#charts").innerHTML=""; return; }
  var h = "";
  series.forEach(function(s){
    h += '<div class="chart"><div class="h">'+esc(s.title||s.name)+''
       + (s.unit? ' <span class="muted">('+esc(s.unit)+')</span>':'')+'</div>'
       + chartSVG(s)
       + (s.note? '<div class="n">'+md(s.note)+'</div>':'')+'</div>';
  });
  $("#charts").innerHTML = h;
}

/* ---------------------------------------------------------------- 表格（排序/翻页/筛选） */
var PAGE = 50;
function cmpVal(a,b){
  var an = (a===null||a===undefined||a===""), bn = (b===null||b===undefined||b==="");
  if(an&&bn) return 0; if(an) return 1; if(bn) return -1;
  var na = Number(a), nb = Number(b);
  if(!isNaN(na) && !isNaN(nb) && String(a).trim()!=="" && String(b).trim()!=="") return na-nb;
  return String(a).localeCompare(String(b),"zh-CN");
}
function renderTables(tables){
  var host = $("#tables");
  if(!tables.length){ host.innerHTML=""; return; }
  var h = "";
  tables.forEach(function(t, ti){
    var key = (S.data&&S.data.name||"?")+"#"+ti;
    var st = S.tstate[key] || (S.tstate[key]={sort:-1,dir:1,page:0,q:""});
    var cols = t.columns||[], all = t.rows||[];
    var rows = all.map(function(r,i){ return {r:r,i:i}; });
    if(st.q){
      var re=null; try{ re = new RegExp(st.q,"i"); }catch(e){ re=null; }
      if(re) rows = rows.filter(function(o){ return re.test(o.r.join(" ")); });
    }
    if(st.sort>=0){
      rows.sort(function(a,b){ return cmpVal(a.r[st.sort], b.r[st.sort])*st.dir; });
    }
    var npages = Math.max(1, Math.ceil(rows.length/PAGE));
    if(st.page>=npages) st.page = npages-1;
    var page = rows.slice(st.page*PAGE, st.page*PAGE+PAGE);
    h += '<div class="tbl" data-ti="'+ti+'">'
       + '<div class="th"><span class="name">'+esc(t.title||("表 "+(ti+1)))+'</span>'
       + '<span class="info">'+rows.length+' / '+all.length+' 行</span>'
       + '<span class="sp"><input type="text" placeholder="筛选(正则)" data-q="'+ti+'" value="'+esc(st.q)+'" style="width:150px">'
       + '<button data-reset="'+ti+'">重置</button></span></div>'
       + (t.note? '<div class="note">'+md(t.note)+'</div>':'')
       + '<div class="wrap"><table><thead><tr>';
    cols.forEach(function(c,ci){
      var arrow = st.sort===ci ? (st.dir>0?" ▲":" ▼") : "";
      h += '<th data-sort="'+ti+':'+ci+'">'+esc(c)+arrow+'</th>';
    });
    h += '</tr></thead><tbody>';
    page.forEach(function(o){
      // `detail==="ladder"` 的行（批次 TAG 表）可点 → `openLadderDetail(tag)` 看该批次详情
      h += (t.detail==="ladder")
         ? '<tr class="rowlink" data-ltag="'+esc(o.r[0])+'" title="点一下看这个批次的详情（status.txt + 每局进度日志）">'
         : '<tr>';
      for(var ci=0; ci<cols.length; ci++){
        var v = o.r[ci];
        var txt = (typeof v==="number") ? fmtNum(v) : esc(v);
        if((typeof v==="string") && v.length>90) txt = '<span title="'+esc(v)+'">'+esc(v)+'</span>';
        h += '<td>'+txt+'</td>';
      }
      h += '</tr>';
    });
    if(!page.length) h += '<tr><td colspan="'+cols.length+'" class="muted">（没有匹配的行）</td></tr>';
    h += '</tbody></table></div>'
       + '<div class="pager"><button data-pg="'+ti+':-1"'+(st.page<=0?" disabled":"")+'>‹ 上一页</button>'
       + '<span>第 '+(st.page+1)+' / '+npages+' 页 · 每页 '+PAGE+' 行 · 共 '+rows.length+' 行</span>'
       + '<button data-pg="'+ti+':1"'+(st.page>=npages-1?" disabled":"")+'>下一页 ›</button></div></div>';
  });
  host.innerHTML = h;
  Array.prototype.forEach.call(host.querySelectorAll("tr[data-ltag]"), function(tr){
    tr.onclick = function(){ openLadderDetail(tr.getAttribute("data-ltag")); };
  });
  Array.prototype.forEach.call(host.querySelectorAll("th[data-sort]"), function(th){
    th.onclick = function(){
      var p = th.getAttribute("data-sort").split(":"), ti=+p[0], ci=+p[1];
      var key = (S.data&&S.data.name||"?")+"#"+ti;
      var st = S.tstate[key];
      if(st.sort===ci) st.dir = -st.dir; else { st.sort=ci; st.dir=1; }
      st.page = 0; renderTables(tables);
    };
  });
  Array.prototype.forEach.call(host.querySelectorAll("button[data-pg]"), function(b){
    b.onclick = function(){
      var p = b.getAttribute("data-pg").split(":"), ti=+p[0], d=+p[1];
      var key = (S.data&&S.data.name||"?")+"#"+ti;
      S.tstate[key].page += d; renderTables(tables);
    };
  });
  Array.prototype.forEach.call(host.querySelectorAll("button[data-reset]"), function(b){
    b.onclick = function(){
      var ti = +b.getAttribute("data-reset");
      S.tstate[(S.data&&S.data.name||"?")+"#"+ti] = {sort:-1,dir:1,page:0,q:""};
      renderTables(tables);
    };
  });
  Array.prototype.forEach.call(host.querySelectorAll("input[data-q]"), function(inp){
    inp.oninput = function(){
      var ti = +inp.getAttribute("data-q");
      var st = S.tstate[(S.data&&S.data.name||"?")+"#"+ti];
      st.q = inp.value; st.page = 0;
      var pos = inp.selectionStart;
      renderTables(tables);
      var again = document.querySelector('input[data-q="'+ti+'"]');
      if(again && document.activeElement!==again){ again.focus(); try{ again.setSelectionRange(pos,pos); }catch(e){} }
    };
  });
}

/* ---------------------------------------------------------------- 文本 / 路径 / 口径 */
function renderTexts(texts){
  if(!texts.length){ $("#texts").innerHTML=""; return; }
  var h = "";
  texts.forEach(function(t, i){
    h += '<details class="text"'+(i===0?"":"")+'><summary>'+esc(t.title)
       + (t.note? ' <span class="muted" style="font-weight:400;font-size:11px">'+md(t.note)+'</span>':'')
       + '</summary><pre>'+esc(t.body)+'</pre></details>';
  });
  $("#texts").innerHTML = h;
}
function renderPaths(paths){
  if(!paths.length){ $("#paths").innerHTML=""; return; }
  var h = '<div class="paths"><div class="h">原始路径（点『看』预览前 120 行，方便复制去 grep）</div>';
  paths.forEach(function(p, i){
    h += '<div class="pathrow"><code title="'+esc(p)+'">'+esc(p)+'</code>'
       + '<button data-raw="'+i+'">看</button>'
       + '<button data-copy="'+i+'">复制</button></div>';
  });
  h += '<pre class="rawbox" id="rawbox" style="display:none"></pre></div>';
  $("#paths").innerHTML = h;
  var box = $("#rawbox");
  Array.prototype.forEach.call(document.querySelectorAll("button[data-raw]"), function(b){
    b.onclick = function(){
      var p = paths[+b.getAttribute("data-raw")];
      box.style.display="block";
      box.textContent = "加载中… "+p;
      fetch("api/raw?n=120&path="+encodeURIComponent(p),{cache:"no-store"})
        .then(function(r){return r.json();})
        .then(function(d){
          box.textContent = d.ok ? ("# "+d.path+"  ("+(d.size/1024).toFixed(1)+" KB"
            + (d.truncated?", 已截断":"")+")\n"+d.text) : ("读不了："+(d.error||"?"));
        }).catch(function(e){ box.textContent = "读不了："+e; });
    };
  });
  Array.prototype.forEach.call(document.querySelectorAll("button[data-copy]"), function(b){
    b.onclick = function(){
      var p = paths[+b.getAttribute("data-copy")], old=b.textContent;
      var done = function(){ b.textContent="已复制"; setTimeout(function(){b.textContent=old;},1200); };
      if(navigator.clipboard) navigator.clipboard.writeText(p).then(done, function(){ b.textContent=p; });
      else b.textContent = p;
    };
  });
}
function renderNotes(notes){
  if(!notes.length){ $("#notes").innerHTML=""; return; }
  var h = '<div class="notes"><b>口径提示（别读反）</b><ul>';
  notes.forEach(function(n){ h += '<li>'+md(n)+'</li>'; });
  h += '</ul></div>';
  $("#notes").innerHTML = h;
}

/* ---------------------------------------------------------------- 对局批次详情浮层 */
/* 点 ladder 页面「批次 TAG」表的一行 → 浮层：status.txt 原文 + 逐局 az_progress_seed*.txt 进度日志。
   数据：GET api/ladder_detail?tag=<TAG>（清单 + status.txt） / &token=<tok>（那一局的逐回合正文）。 */
var LD = {tag: "", sel: "", d: null};
function ldDur(s){
  if(!isNum(s)) return "—";
  s = Math.round(s);
  if(s < 60) return s + "s";
  if(s < 3600) return Math.floor(s/60) + "m" + String(s%60).padStart(2, "0") + "s";
  return Math.floor(s/3600) + "h" + String(Math.floor((s%3600)/60)).padStart(2, "0") + "m";
}
function ldAge(s){
  if(!isNum(s)) return "—";
  if(s < 60) return Math.round(s) + "s 前";
  if(s < 3600) return (s/60).toFixed(1) + "m 前";
  return (s/3600).toFixed(1) + "h 前";
}
function _ldetEl(){
  var el = document.getElementById("ldet");
  if(el) return el;
  el = document.createElement("div"); el.id = "ldet";
  el.innerHTML = '<div class="ldbox"><div class="ldhead"><b id="ldtitle"></b>'
    + '<button id="ldreload">刷新</button><button id="ldclose">× 关闭（Esc）</button></div>'
    + '<div class="ldbody" id="ldbody"></div></div>';
  document.body.appendChild(el);
  el.addEventListener("click", function(e){ if(e.target === el) closeLadderDetail(); });
  document.getElementById("ldclose").onclick = closeLadderDetail;
  document.getElementById("ldreload").onclick = function(){ if(LD.tag) openLadderDetail(LD.tag, true); };
  document.addEventListener("keydown", function(e){ if(e.key === "Escape") closeLadderDetail(); });
  return el;
}
function closeLadderDetail(){
  var el = document.getElementById("ldet");
  if(el) el.classList.remove("on");
}
function openLadderDetail(tag, keepSel){
  tag = String(tag || "");
  var el = _ldetEl();
  if(!keepSel || LD.tag !== tag) LD.sel = "";
  LD.tag = tag;
  el.classList.add("on");
  document.getElementById("ldtitle").textContent = "批次详情 · " + tag;
  if(!LD.d || LD.d.tag !== tag) document.getElementById("ldbody").innerHTML = '<div class="muted">加载中…</div>';
  fetch("api/ladder_detail?tag=" + encodeURIComponent(tag), {cache: "no-store"})
    .then(function(r){ return r.json(); })
    .then(function(d){
      if(LD.tag !== tag) return;              // 期间又点了别的批次
      LD.d = d; renderLadderDetail();
    })
    .catch(function(e){ document.getElementById("ldbody").textContent = "读不了：" + e; });
}
function renderLadderDetail(){
  var d = LD.d, body = document.getElementById("ldbody");
  if(!d || !d.ok){ body.innerHTML = '<div class="err">' + esc((d && d.error) || "没有数据") + '</div>'; return; }
  var st = (d.status && d.status.parsed) || {};
  var chips = [];
  if(st.total != null) chips.push("status done <b>" + (st.done == null ? "?" : st.done) + "</b> / total <b>" + st.total + "</b>");
  chips.push("进度文件 <b>" + d.n_games + "</b> 局：已终局 <b>" + d.n_terminal + "</b> · 进行中 <b class='run'>" + d.n_inflight + "</b>");
  if(st.elapsed_s != null) chips.push("elapsed <b>" + ldDur(st.elapsed_s) + "</b>");
  if(st.eta_s != null) chips.push("ETA <b>" + ldDur(st.eta_s) + "</b>");
  if(st.status_w != null) chips.push("status W/L <b>" + st.status_w + "/" + st.status_l + "</b>（仅对照，别当 AI0 胜率）");
  var h = '<div class="ldchips">' + chips.map(function(x){ return "<span>" + x + "</span>"; }).join("") + "</div>";
  h += '<h4>status.txt · 总进度（原文）</h4>';
  h += d.status.exists
     ? '<pre class="ldpre">' + esc(d.status.text) + '</pre>'
     : '<div class="muted">该批次没有 status.txt（进度只能从 az_progress 推断）</div>';
  h += '<h4>逐局进度日志 · az_progress_seed*.txt（每局一个文件；点左边一局看它的逐回合记录）</h4>';
  h += '<div class="ldcols"><div class="ldlist" id="ldlist">';
  d.games.forEach(function(g){
    var meta = g.terminal
      ? ("终局 " + (g.rounds != null ? g.rounds + " 回合" : "") + " · winner " + (g.winner == null ? "?" : g.winner))
      : ("进行中 · 第 " + (g.round == null ? "?" : g.round) + " 回合");
    var hp = g.hp ? ("HP " + g.hp[0] + "," + g.hp[1]) : "";
    h += '<div class="ldg' + (g.token === LD.sel ? " on" : "") + '" data-tok="' + esc(g.token) + '">'
       + '<span class="t">' + esc(g.token) + '</span>'
       + '<span class="' + (g.terminal ? "term" : "run") + '">' + esc(meta) + '</span>'
       + '<span class="s">' + esc(hp + " · " + g.lines + " 行") + '</span></div>';
  });
  h += '</div><div class="ldlogwrap"><div class="ldloghead" id="ldloghead">（点左边一局）</div>'
     + '<pre class="ldpre ldlog" id="ldlog"></pre></div></div>';
  body.innerHTML = h;
  Array.prototype.forEach.call(body.querySelectorAll(".ldg"), function(el){
    el.onclick = function(){ selectLadderLog(el.getAttribute("data-tok")); };
  });
  var pick = LD.sel;
  if(!pick){
    var best = null;
    d.games.forEach(function(g){ if(!best || (g.mtime || 0) > (best.mtime || 0)) best = g; });
    pick = best ? best.token : "";
  }
  if(pick) selectLadderLog(pick);
  else document.getElementById("ldlog").textContent = "（没有 az_progress 文件）";
}
function selectLadderLog(tok){
  LD.sel = tok;
  var body = document.getElementById("ldbody");
  if(!body) return;
  Array.prototype.forEach.call(body.querySelectorAll(".ldg"), function(el){
    el.classList.toggle("on", el.getAttribute("data-tok") === tok);
  });
  var on = body.querySelector(".ldg.on");
  if(on && on.scrollIntoView) on.scrollIntoView({block: "nearest"});
  var log = document.getElementById("ldlog"), head = document.getElementById("ldloghead");
  if(!log) return;
  log.textContent = "加载中…";
  if(head) head.textContent = "az_progress · " + tok;
  fetch("api/ladder_detail?tag=" + encodeURIComponent(LD.tag) + "&token=" + encodeURIComponent(tok), {cache: "no-store"})
    .then(function(r){ return r.json(); })
    .then(function(d){
      if(LD.sel !== tok) return;
      if(!d.ok || !d.log){ log.textContent = "读不了：" + ((d && d.error) || "?"); return; }
      if(head) head.textContent = d.log.file + " · " + d.log.lines + " 行 · " + (d.log.size/1024).toFixed(1)
        + " KB · 最后写入 " + ldAge(d.log.age_s);
      log.textContent = d.log.text;
      log.scrollTop = log.scrollHeight;       // 最新回合在最后一行
    })
    .catch(function(e){ log.textContent = "读不了：" + e; });
}

/* ---------------------------------------------------------------- 启动 */
(function init(){
  var sel = $("#refreshsel");
  [0,2,5,10,30].forEach(function(v){
    var o = document.createElement("option");
    o.value = v; o.textContent = v? (v+"s") : "关";
    if(v===DEF_REFRESH) o.selected = true;
    sel.appendChild(o);
  });
  S.refresh = DEF_REFRESH;
  var q = new URLSearchParams(location.search);
  if(q.has("refresh")){ S.refresh = Number(q.get("refresh"))||0; sel.value = S.refresh; }
  sel.onchange = function(){ S.refresh = Number(sel.value); schedule(); };
  $("#reloadbtn").onclick = function(){ loadData(); };
  window.addEventListener("hashchange", function(){
    var h = parseHash();
    if(h.s && h.s!==S.cur){ S.cur = h.s; S.params = h.params; S.tstate={}; renderSidebar(); }
    loadData();
  });
  loadSources();
})();
</script></body></html>
"""


# --------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "dash/1.0"
    verbose = False

    def log_message(self, fmt, *args):        # noqa: A003
        if self.verbose:
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code: int = 200) -> None:
        # NaN/Inf → None（见 `check_progress_web.json_safe` 的说明）：没有这层的话，
        # 只要某个 run 的 jsonl 里有一个 NaN，`allow_nan=False` 就会把整个接口打成 500。
        body = json.dumps(_safe_json(obj), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def do_GET(self):                          # noqa: N802
        t0 = time.time()
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                html = PAGE.replace("__REFRESH__", _num_repr(_DEFAULT_REFRESH[0]))
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            elif u.path == "/api/sources":
                srcs = registry.all_sources()
                self._json({
                    "sources": [{"name": s.name, "title": s.title, "order": getattr(s, "order", 100)}
                                for s in srcs],
                    "version": _VERSION[0],
                    "errors": registry.load_errors()[-3:],
                    "warnings": registry.warnings()[-10:],
                    "cache": cache.stats(),
                    "server_ts": time.time(),
                })
            elif u.path == "/api/source":
                name = (qs.get("name") or [""])[0].strip()
                params = {k[2:]: v[0] for k, v in qs.items() if k.startswith("p_") and v}
                light = (qs.get("light") or ["0"])[0] not in ("0", "", "false")
                self._json(registry.payload(name, params, light=light))
            elif u.path == "/api/ladder_detail":
                # 对局批次详情：tag → status.txt 原文 + az_progress 清单；再给 token → 那一局的逐回合日志正文
                from .sources import _common as _CM           # noqa: PLC0415
                tag = (qs.get("tag") or [""])[0].strip()
                token = (qs.get("token") or [""])[0].strip() or None
                self._json(_CM.ladder_detail(tag, token))
            elif u.path == "/api/raw":
                self._json(_read_raw((qs.get("path") or [""])[0],
                                     int((qs.get("n") or ["120"])[0] or 120)))
            # ---- 原版 PPO 面板（check_progress_web 的静态前端 + 它的两个 API）----
            elif u.path in ("/ppo", "/ppo/"):
                self._send(200, _asset("index.html"), "text/html; charset=utf-8")
            elif u.path in ("/app.js", "/style.css"):
                ctype = ("text/javascript; charset=utf-8" if u.path.endswith(".js")
                         else "text/css; charset=utf-8")
                self._send(200, _asset(u.path.lstrip("/")), ctype)
            elif u.path == "/api/runs":
                self._json(_cpp().payload_runs())
            elif u.path == "/api/progress":
                run = _cpp()._find_run((qs.get("run") or [""])[0].strip())
                if run is None:
                    self._json({"ok": False, "error": "找不到这个 run（没有 train.jsonl）"}, 404)
                else:
                    self._json(_cpp().payload_progress(run))
            elif u.path == "/api/ping":
                self._json({"ok": True, "version": _VERSION[0], "cache": cache.stats(),
                            "ts": time.time()})
            elif u.path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")
        except Exception as exc:                                # noqa: BLE001
            sys.stderr.write(traceback.format_exc(limit=4))
            self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)
        if self.verbose:
            sys.stderr.write("   %.0f ms\n" % ((time.time() - t0) * 1000))


def _num_repr(v: float) -> str:
    return (f"{v:g}" if isinstance(v, float) else str(v))


#: 原版 PPO 面板的静态文件（`code/progress_web/`）—— 直接复用，不复制一份
PPO_STATIC = REPO / "code" / "progress_web"
_CPP_MOD = None


def _cpp():
    """懒加载 `check_progress_web`（它自己会 import `check_progress`，统计口径与 CLI 一致）。"""
    global _CPP_MOD
    if _CPP_MOD is None:
        if str(REPO / "code") not in sys.path:
            sys.path.insert(0, str(REPO / "code"))
        import check_progress_web as m          # noqa: PLC0415
        _CPP_MOD = m
    return _CPP_MOD


def _safe_json(obj):
    """复用 `check_progress_web.json_safe`（NaN/Inf → None）；拿不到模块时就地兜一个。"""
    try:
        return _cpp().json_safe(obj)
    except Exception:                                     # noqa: BLE001
        def walk(o):
            if isinstance(o, float):
                return o if o == o and o not in (float("inf"), float("-inf")) else None
            if isinstance(o, dict):
                return {str(k): walk(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [walk(v) for v in o]
            return o
        return walk(obj)


def _asset(name: str) -> bytes:
    """读 `code/progress_web/<name>`（按 mtime/size 缓存，37KB 的 app.js 不用每次读盘）。"""
    p = PPO_STATIC / name
    data = cache.cached("asset", p, lambda q: Path(q).read_bytes())
    return data if isinstance(data, bytes) else b""


def _read_raw(path: str, n: int = 120) -> dict:
    """只允许读仓库内的普通文本文件，且最多 256 KB / n 行。"""
    if not path:
        return {"ok": False, "error": "缺少 path 参数"}
    p = Path(path)
    if not p.is_absolute():
        p = REPO / p
    try:
        p = p.resolve()
    except OSError:
        return {"ok": False, "error": f"路径不合法：{path}"}
    if p != REPO and not p.is_relative_to(REPO):
        return {"ok": False, "error": "只允许读仓库内的文件"}
    if not p.is_file():
        # 支持 `dir/<TAG>/<token>.log` 这种带占位符的展示路径
        return {"ok": False, "error": f"不是文件（可能是通配/目录）：{path}"}
    size = p.stat().st_size
    try:
        raw = p.open("rb").read(RAW_MAX_BYTES)
    except OSError as exc:
        return {"ok": False, "error": f"读不了：{exc}"}
    text = raw.decode("utf-8", "replace")
    lines = text.splitlines()
    cut = len(lines) > n
    return {"ok": True, "path": str(p.relative_to(REPO).as_posix()), "size": size,
            "truncated": cut or size > RAW_MAX_BYTES,
            "text": "\n".join(lines[:n]), "n_lines": min(n, len(lines)), "total_lines_hint": len(lines)}


# --------------------------------------------------------------------------- 预热线程
_DEFAULT_REFRESH = [DEFAULT_REFRESH]
_VERSION = ["1.0"]


def _warm_loop(stop: threading.Event, interval: float = WARM_INTERVAL) -> None:
    """后台轻量预热：只算"正在跑"的总览（走缓存，正常情况下 10~30 ms）。"""
    while not stop.wait(interval):
        try:
            registry.payload("overview")
        except Exception:                                       # noqa: BLE001
            pass
        try:
            for name in ("ppo_train", "ladder"):
                src = registry.get(name)
                if src is not None:
                    src.cards()
        except Exception:                                       # noqa: BLE001
            pass


def serve(host: str = "127.0.0.1", port: int = DEFAULT_PORT, tries: int = 20,
          open_browser: bool = True, refresh: float = DEFAULT_REFRESH,
          verbose: bool = False, warm: bool = True) -> int:
    _DEFAULT_REFRESH[0] = refresh
    Handler.verbose = verbose

    srcs = registry.all_sources()
    if not srcs:
        print("!! 没有发现任何来源（code/dash/sources/ 下没有 @register 的类）")
        return 1

    httpd = None
    use_port = port
    for _ in range(max(1, tries)):
        try:
            httpd = ThreadingHTTPServer((host, use_port), Handler)
            break
        except OSError as exc:
            print(f"端口 {use_port} 不可用（{exc}），换下一个…")
            use_port += 1
    if httpd is None:
        print("没找到可用端口")
        return 1
    httpd.daemon_threads = True

    stop = threading.Event()
    if warm:
        threading.Thread(target=_warm_loop, args=(stop,), daemon=True).start()

    url = f"http://{host}:{use_port}/"
    print(f"进度看板已启动：{url}")
    print("  来源：" + " · ".join(f"{s.title}[{s.name}]" for s in srcs))
    print(f"  参数：页面默认 {refresh:g}s 自动刷新（?refresh=0 关掉，页面右上角也能改）")
    print(f"  纯文本：python code/dash.py --list   （无浏览器环境用这个）")
    print("  Ctrl+C 退出")
    sys.stdout.flush()

    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:                                       # noqa: BLE001
            pass
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\n再见。")
    finally:
        stop.set()
        httpd.shutdown()
        httpd.server_close()
    return 0
