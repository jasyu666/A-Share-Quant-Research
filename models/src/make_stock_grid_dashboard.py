# -*- coding: utf-8 -*-
"""Phase K-2 个股网格交互仪表盘: 大组(投资/国标) -> 类目(6主题) -> 个股(每股独立小图)。
每卡片: 勾选框(隐藏/显示) + 代码名称 + 累计收益 + 迷你净值图(策略线+自身B&H虚线)。
单文件HTML, plotly.min.js内嵌, 离线可用。输出 figures/stock_grid_dashboard.html。
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402
from tau_sweep import hysteresis_roll  # noqa: E402
from expanded_common import load_members  # noqa: E402

import plotly  # noqa: E402

COST = 10 / 1e4
RUN = RESULTS_DIR / "runs_expanded"


def per_stock(runs):
    """单一规则: 纯多 + |组合预测|>0.5% + 两seed同向(共识+绝对带)。
    仓位干净0/1; 净值/买卖点/仓位同源。"""
    from consensus_test import per_seed
    names = {}
    for r in runs:
        for c, v in r["per_stock"].items():
            names[c] = v.get("name", c)
    out = {}
    for c, (ds, p42, p7, y) in per_seed(runs).items():
        mp = (p42 + p7) / 2
        s42, s7 = np.sign(p42), np.sign(p7)
        agree = (s42 == s7) & (s42 != 0)
        # 横盘(带内或反向)=不買不賣=维持原仓位; 强正共识买/强负共识卖
        pos = np.zeros(len(mp)); cur = 0.0
        for t in range(len(mp)):
            if agree[t] and mp[t] > 0.005:
                cur = 1.0
            elif agree[t] and mp[t] < -0.005:
                cur = 0.0
            pos[t] = cur   # 其余(带内/反向)横盘持有
        turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
        net = pos * y - turn * COST
        nav, bh = np.cumprod(1 + net), np.cumprod(1 + y)
        dp = np.diff(np.concatenate([[0.0], pos]))
        bi, si = np.where(dp > 1e-9)[0], np.where(dp < -1e-9)[0]
        out[c] = {"name": names.get(c, c), "dates": ds,
                  "bh": [round(float(x), 4) for x in bh],
                  "nav": [round(float(x), 4) for x in nav],
                  "pos": [round(float(x), 2) for x in pos],
                  "cum": round(float(nav[-1] - 1), 4),
                  "sharpe": round(float(net.mean() / (net.std() + 1e-9) * np.sqrt(252)), 2),
                  "mdd": round(float((nav / np.maximum.accumulate(nav) - 1).min()), 4),
                  # 买卖点标在入场/出场价(持有段收益之前/之后), 垂直差=该笔利润
                  "buys": [{"d": ds[i], "v": round(float(nav[max(i - 1, 0)]), 4)} for i in bi],
                  "sells": [{"d": ds[i], "v": round(float(nav[max(i - 1, 0)]), 4)} for i in si]}
    return out


def main():
    members = load_members()
    runs = []
    for p in RUN.glob("match__*.json"):
        try:
            runs.append(json.load(open(p, encoding="utf-8")))
        except (json.JSONDecodeError, ValueError):
            continue   # 跳过正在被重跑写入的文件
    data = {}
    for g in ("inv", "csrc"):
        data[g] = {}
        for t in members:
            rs = [r for r in runs if r["theme"] == t and r["grouping"] == g]
            data[g][t] = per_stock(rs)
    pj = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    plotly_js = pj.read_text(encoding="utf-8")
    html = TEMPLATE.replace("__PLOTLY_JS__", plotly_js) \
                   .replace("__DATA__", json.dumps(data, ensure_ascii=False)) \
                   .replace("__THEMES__", json.dumps(list(members), ensure_ascii=False))
    out = FIG_DIR / "05_csrc" / "stock_grid_dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"saved {out} ({out.stat().st_size/1e6:.1f} MB)")


TEMPLATE = r"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>个股网格收益仪表盘</title>
<script>__PLOTLY_JS__</script>
<style>
 body{font-family:"Microsoft YaHei",sans-serif;margin:0;background:#f5f6f8;}
 header{position:sticky;top:0;background:#fff;padding:10px 16px;box-shadow:0 1px 4px rgba(0,0,0,.15);z-index:10;}
 h1{font-size:17px;margin:0 0 4px;} .sub{font-size:12px;color:#666;}
 .ctl{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-top:8px;font-size:13px;}
 select,button{font-size:13px;padding:3px 8px;}
 #checks{display:flex;flex-wrap:wrap;gap:6px;padding:8px 16px;background:#fff;border-bottom:1px solid #ddd;}
 #checks label{font-size:12px;background:#eef1f5;border-radius:4px;padding:2px 6px;cursor:pointer;}
 #grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px;padding:12px 16px;}
 .card{background:#fff;border-radius:6px;box-shadow:0 1px 3px rgba(0,0,0,.12);padding:6px;}
 .card h3{font-size:12px;margin:2px 4px;display:flex;justify-content:space-between;align-items:center;}
 .pos{color:#c0392b;} .neg{color:#27ae60;}
 .mini{width:100%;height:170px;}
 .card{cursor:pointer;} .card:hover{box-shadow:0 2px 8px rgba(0,0,0,.25);}
 #modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.5);z-index:100;}
 #mbox{position:absolute;inset:3% 4%;background:#fff;border-radius:8px;padding:12px 16px;overflow:auto;}
 #mhead{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;}
 #mtitle{font-size:16px;font-weight:bold;} #mstats{font-size:13px;color:#444;}
 #mbtns button{font-size:13px;padding:3px 10px;margin-left:6px;}
 #big{width:100%;height:70vh;}
</style></head><body>
<header>
 <h1>扩样本池化 · 个股网格收益仪表盘(大组 → 类目 → 个股)</h1>
 <div class="sub"><b>规则: 纯多 + |组合预测|&gt;0.5% + 两seed同向(共识+绝对横盘带)</b> · 反向/带内=横盘不交易 · 仓位0/1 · 净值/买卖点/仓位同源 · 10bp/边 · cc口径</div>
 <div class="ctl">
  <span>大组:</span>
  <label><input type="radio" name="g" value="inv" checked> 投资分组(申万)</label>
  <label><input type="radio" name="g" value="csrc"> 国标分组(证监会)</label>
  <span>类目:</span><select id="theme"></select>
  <button id="all">全选</button><button id="none">全不选</button>
  <label><input type="checkbox" id="showBS" checked> 买卖点(共识+0.5%带)</label>
  <span id="stat"></span>
 </div>
</header>
<div id="checks"></div>
<div id="grid"></div>
<div id="modal"><div id="mbox">
  <div id="mhead">
    <span id="mtitle"></span><span id="mstats"></span>
    <span id="mbtns"><button id="mprev">← 上一只</button><button id="mnext">下一只 →</button><button id="mclose">关闭 ✕</button></span>
  </div>
  <div id="big"></div>
</div></div>
<script>
const DATA=__DATA__, THEMES=__THEMES__;
const COL={inv:'#d62728',csrc:'#1f77b4'};
let curG='inv', curT=THEMES[0], hidden={};
const themeSel=document.getElementById('theme');
THEMES.forEach(t=>{const o=document.createElement('option');o.value=t;o.textContent=t;themeSel.appendChild(o);});
function stocks(){return DATA[curG][curT];}
function renderChecks(){
 const box=document.getElementById('checks');box.innerHTML='';
 Object.entries(stocks()).forEach(([c,d])=>{
  const l=document.createElement('label');
  const cb=document.createElement('input');cb.type='checkbox';cb.checked=!hidden[curG+curT+c];
  cb.onchange=()=>{hidden[curG+curT+c]=!cb.checked;renderGrid();};
  l.appendChild(cb);l.append(' '+c+' '+d.name);box.appendChild(l);});
}
function renderGrid(){
 const grid=document.getElementById('grid');grid.innerHTML='';
 const col=COL[curG];let n=0;
 Object.entries(stocks()).forEach(([c,d])=>{
  if(hidden[curG+curT+c])return;n++;
  const card=document.createElement('div');card.className='card';
  const h=document.createElement('h3');
  const m=d;
  const pct=(m.cum*100).toFixed(1);
  h.innerHTML='<span>'+c+' '+d.name+'</span><span class="'+(m.cum>=0?'pos':'neg')+'">'+(m.cum>=0?'+':'')+pct+'%</span>';
  const mini=document.createElement('div');mini.className='mini';
  card.appendChild(h);card.appendChild(mini);grid.appendChild(card);
  card.onclick=()=>openDetail(c);
  const tr=[
   {x:d.dates,y:m.nav,mode:'lines',name:'策略',line:{color:col,width:1.6},hovertemplate:'策略 %{y:.3f}<extra></extra>'},
   {x:d.dates,y:d.bh,mode:'lines',name:'买入持有',line:{color:'#999',width:1,dash:'dash'},hovertemplate:'B&H %{y:.3f}<extra></extra>'}];
  if(document.getElementById('showBS').checked){
   tr.push({x:(m.buys||[]).map(p=>p.d),y:(m.buys||[]).map(p=>p.v),mode:'markers',name:'buy',
     marker:{symbol:'triangle-up',size:7,color:'#c0392b',line:{color:'#fff',width:.5}},
     hovertemplate:'BUY %{x}<br>净值 %{y:.3f}<extra></extra>'});
   tr.push({x:(m.sells||[]).map(p=>p.d),y:(m.sells||[]).map(p=>p.v),mode:'markers',name:'sell',
     marker:{symbol:'triangle-down',size:7,color:'#27ae60',line:{color:'#fff',width:.5}},
     hovertemplate:'SELL %{x}<br>净值 %{y:.3f}<extra></extra>'});
  }
  Plotly.newPlot(mini,tr,{margin:{l:38,r:8,t:6,b:26},showlegend:false,hovermode:'closest',
     xaxis:{tickfont:{size:9}},yaxis:{tickfont:{size:9}},
     shapes:[{type:'line',x0:d.dates[0],x1:d.dates[d.dates.length-1],y0:1,y1:1,line:{color:'#000',width:.5}}]},
   {displayModeBar:false,responsive:true});
 });
 document.getElementById('stat').textContent='显示 '+n+' / '+Object.keys(stocks()).length+' 只';
}
function refresh(){renderChecks();renderGrid();}
document.querySelectorAll('input[name=g]').forEach(r=>r.onchange=()=>{curG=r.value;refresh();});
themeSel.onchange=()=>{curT=themeSel.value;refresh();};
document.getElementById('showBS').onchange=renderGrid;
document.getElementById('all').onclick=()=>{Object.keys(stocks()).forEach(c=>hidden[curG+curT+c]=false);refresh();};
document.getElementById('none').onclick=()=>{Object.keys(stocks()).forEach(c=>hidden[curG+curT+c]=true);refresh();};
let curStock=null;
function visibleCodes(){return Object.keys(stocks()).filter(c=>!hidden[curG+curT+c]);}
function openDetail(c){
 curStock=c;const d=stocks()[c];if(!d)return;
 document.getElementById('modal').style.display='block';
 document.getElementById('mtitle').textContent=c+' '+d.name+'  ['+(curG==='inv'?'投资分组':'国标分组')+' / '+curT+']';
 const m=d;
 document.getElementById('mstats').textContent='[纯多+共识+0.5%带] 累计 '+(m.cum*100).toFixed(1)+'% · Sharpe '+m.sharpe+' · 最大回撤 '+(m.mdd*100).toFixed(1)+'% · buy '+m.buys.length+' / sell '+m.sells.length+' 次';
 const col=COL[curG];
 const tr=[
  {x:d.dates,y:m.nav,mode:'lines',name:'策略净值',line:{color:col,width:2},xaxis:'x',yaxis:'y',hovertemplate:'策略 %{y:.3f}<extra></extra>'},
  {x:d.dates,y:d.bh,mode:'lines',name:'买入持有',line:{color:'#999',width:1.2,dash:'dash'},xaxis:'x',yaxis:'y',hovertemplate:'B&H %{y:.3f}<extra></extra>'},
  {x:m.buys.map(p=>p.d),y:m.buys.map(p=>p.v),mode:'markers',name:'BUY',marker:{symbol:'triangle-up',size:11,color:'#c0392b',line:{color:'#fff',width:1}},xaxis:'x',yaxis:'y',hovertemplate:'BUY %{x}<br>%{y:.3f}<extra></extra>'},
  {x:m.sells.map(p=>p.d),y:m.sells.map(p=>p.v),mode:'markers',name:'SELL',marker:{symbol:'triangle-down',size:11,color:'#27ae60',line:{color:'#fff',width:1}},xaxis:'x',yaxis:'y',hovertemplate:'SELL %{x}<br>%{y:.3f}<extra></extra>'},
  {x:d.dates,y:m.pos,mode:'lines',name:'仓位(共识+0.5%带)',line:{color:'#8e44ad',width:1.2,shape:'hv'},xaxis:'x2',yaxis:'y2',hovertemplate:'仓位 %{y}<extra></extra>'}];
 Plotly.newPlot('big',tr,{margin:{l:52,r:20,t:10,b:40},hovermode:'closest',
  yaxis:{domain:[0.30,1],title:'净值'},yaxis2:{domain:[0,0.22],title:'仓位',range:[-1.4,1.4]},
  xaxis:{anchor:'y'},xaxis2:{anchor:'y2',matches:'x'},
  legend:{orientation:'h',y:1.08},
  shapes:[{type:'line',xref:'x',yref:'y',x0:d.dates[0],x1:d.dates[d.dates.length-1],y0:1,y1:1,line:{color:'#000',width:.6}}]},
  {responsive:true});
}
function closeDetail(){document.getElementById('modal').style.display='none';curStock=null;}
function step(dir){const l=visibleCodes();if(!l.length)return;let i=l.indexOf(curStock);i=(i+dir+l.length)%l.length;openDetail(l[i]);}
document.getElementById('mclose').onclick=closeDetail;
document.getElementById('mprev').onclick=()=>step(-1);
document.getElementById('mnext').onclick=()=>step(1);
document.getElementById('modal').onclick=e=>{if(e.target.id==='modal')closeDetail();};
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeDetail();});
refresh();
</script></body></html>"""


if __name__ == "__main__":
    main()
