# -*- coding: utf-8 -*-
"""交互噪声仪表盘: 看 1 日噪声交易有多严重。
阈值可切: abs0.3/abs0.5/abs滞回.5/.3/滚动分位/扩张分位; 主题可切; 点个股看大图
(1日交易红色高亮 + 仓位子图 + 持仓天数分布 + 成本拆解)。
输出 figures/05_csrc/noise_dashboard.html。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402
from tau_sweep import hysteresis_lo, hysteresis_lo_exp  # noqa: E402
from abs_band_test import abs_pos, ensemble  # noqa: E402
from expanded_common import load_members  # noqa: E402

import plotly  # noqa: E402

COST = 10 / 1e4
RUN = RESULTS_DIR / "runs_expanded"
TH = [("abs0.3%", lambda mp: abs_pos(mp, 0.003)),
      ("abs0.5%", lambda mp: abs_pos(mp, 0.005)),
      ("abs滞回.5/.3", lambda mp: abs_pos(mp, 0.005, 0.003)),
      ("滚动分位.8/.5", lambda mp: hysteresis_lo(mp, 0.8, 0.5)),
      ("扩张分位.8/.5", lambda mp: hysteresis_lo_exp(mp, 0.8, 0.5))]


def analyze(ds, mp, y, pos):
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = pos * y - turn * COST
    nav = np.cumprod(1 + net)
    trades = []; i = 0
    while i < len(pos):
        if pos[i] > 0:
            j = i
            while j + 1 < len(pos) and pos[j + 1] > 0:
                j += 1
            gross = float(np.prod(1 + y[i:j + 1]) - 1)
            trades.append({"e": ds[i], "x": ds[j], "h": j - i + 1,
                           "net": round(gross - 2 * COST, 4)})
            i = j + 1
        else:
            i += 1
    one = [t for t in trades if t["h"] == 1]
    cost = float(turn.sum() * COST)
    gross = float(np.prod(1 + y[pos > 0]) - 1) if (pos > 0).any() else 0.0
    return {"dates": ds, "nav": [round(float(v), 4) for v in nav],
            "bh": [round(float(v), 4) for v in np.cumprod(1 + y)],
            "pos": [round(float(v), 2) for v in pos],
            "trades": trades,
            "ntr": len(trades), "one": len(one),
            "one_frac": round(len(one) / max(len(trades), 1), 3),
            "cost": round(cost, 4),
            "net_one": round(float(np.mean([t["net"] for t in one])), 4) if one else 0,
            "cum": round(float(nav[-1] - 1), 4)}


def main():
    members = load_members()
    runs = [json.load(open(p, encoding="utf-8")) for p in RUN.glob("match__*.json")]
    data = {}
    for name, _ in TH:
        data[name] = {}
        for t in members:
            rs = [r for r in runs if r["theme"] == t and r["grouping"] == "inv"]
            ens = ensemble(rs)
            data[name][t] = {}
            for c, (ds, mp, y) in ens.items():
                fn = dict(TH)[name]
                data[name][t][c] = analyze(ds, mp, y, fn(mp))
    pj = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    html = TEMPLATE.replace("__PLOTLY_JS__", pj.read_text(encoding="utf-8")) \
                   .replace("__DATA__", json.dumps(data, ensure_ascii=False)) \
                   .replace("__THEMES__", json.dumps(list(members), ensure_ascii=False)) \
                   .replace("__THS__", json.dumps([n for n, _ in TH], ensure_ascii=False))
    out = FIG_DIR / "05_csrc" / "noise_dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"saved {out} ({out.stat().st_size/1e6:.1f} MB)")


TEMPLATE = r"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>交易噪声仪表盘</title><script>__PLOTLY_JS__</script>
<style>
 body{font-family:"Microsoft YaHei",sans-serif;margin:0;background:#f5f6f8;}
 header{position:sticky;top:0;background:#fff;padding:10px 16px;box-shadow:0 1px 4px rgba(0,0,0,.15);z-index:10;}
 h1{font-size:16px;margin:0 0 4px;} .sub{font-size:12px;color:#666;}
 .ctl{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:6px;font-size:13px;}
 #grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px;padding:12px 16px;}
 .card{background:#fff;border-radius:6px;box-shadow:0 1px 3px rgba(0,0,0,.12);padding:6px;cursor:pointer;}
 .card h3{font-size:12px;margin:2px 4px;display:flex;justify-content:space-between;}
 .bad{color:#c0392b;font-weight:bold;} .ok{color:#27ae60;}
 .mini{width:100%;height:150px;}
 #modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.5);z-index:100;}
 #mbox{position:absolute;inset:3% 4%;background:#fff;border-radius:8px;padding:12px 16px;overflow:auto;}
 #mhead{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;}
 #mtitle{font-size:15px;font-weight:bold;} #mstats{font-size:12px;color:#444;}
 #big{width:100%;height:52vh;} #hist{width:100%;height:160px;}
</style></head><body>
<header><h1>交易噪声仪表盘 · 1日噪声交易有多严重</h1>
<div class="sub">红=1日持仓(噪声)/绿=多日 · 成本=10bp/边×换手 · 点卡片看大图+持仓分布+成本拆解 · 纯多口径</div>
<div class="ctl"><span>阈值:</span><span id="ths"></span><span>主题:</span><select id="theme"></select>
<label><input type="checkbox" id="only1"> 只看1日交易</label><span id="stat"></span></div></header>
<div id="grid"></div>
<div id="modal"><div id="mbox">
 <div id="mhead"><span id="mtitle"></span><span id="mstats"></span>
 <span><button id="mclose">关闭✕</button></span></div>
 <div id="big"></div><div id="hist"></div>
</div></div>
<script>
const DATA=__DATA__,THEMES=__THEMES__,THS=__THS__;
let curTH=THS[0],curT=THEMES[0];
const thBox=document.getElementById('ths');
THS.forEach((n,i)=>{const l=document.createElement('label');l.innerHTML='<input type="radio" name="th" value="'+n+'"'+(i==0?' checked':'')+'> '+n+' ';thBox.appendChild(l);});
const tSel=document.getElementById('theme');
THEMES.forEach(t=>{const o=document.createElement('option');o.value=t;o.textContent=t;tSel.appendChild(o);});
function stocks(){return DATA[curTH][curT];}
function renderGrid(){
 const g=document.getElementById('grid');g.innerHTML='';let n=0;
 const only1=document.getElementById('only1').checked;
 Object.entries(stocks()).forEach(([c,d])=>{
  if(only1&&d.one==0)return;n++;
  const card=document.createElement('div');card.className='card';
  const h=document.createElement('h3');
  h.innerHTML='<span>'+c+'</span><span class="'+(d.one_frac>0.4?'bad':'ok')+'">1日'+(d.one_frac*100).toFixed(0)+'% ('+d.one+'/'+d.ntr+')</span>';
  const mini=document.createElement('div');mini.className='mini';
  card.appendChild(h);card.appendChild(mini);g.appendChild(card);
  card.onclick=()=>openDetail(c);
  const tr=[{x:d.dates,y:d.nav,mode:'lines',line:{color:'#d62728',width:1.4},name:'净值'}];
  d.trades.forEach(t=>{if(t.h==1)tr.push({x:[t.e],y:[d.nav[d.dates.indexOf(t.e)]],mode:'markers',marker:{symbol:'x',size:6,color:'#c0392b'},name:'1日'});});
  Plotly.newPlot(mini,tr,{margin:{l:36,r:6,t:4,b:22},showlegend:false,hovermode:'closest',xaxis:{tickfont:{size:8}},yaxis:{tickfont:{size:8}}},{displayModeBar:false,responsive:true});
 });
 document.getElementById('stat').textContent='显示'+n+'只';
}
function openDetail(c){
 const d=stocks()[c];document.getElementById('modal').style.display='block';
 document.getElementById('mtitle').textContent=c+' ['+curTH+' / '+curT+']';
 document.getElementById('mstats').textContent='累计'+(d.cum*100).toFixed(1)+'% · 交易'+d.ntr+'笔 · 1日'+d.one+'笔('+(d.one_frac*100).toFixed(0)+'%) · 1日平均净'+(d.net_one*100).toFixed(2)+'% · 总成本'+(d.cost*100).toFixed(1)+'%';
 const shapes=d.trades.filter(t=>t.h==1).map(t=>({type:'rect',x0:t.e,x1:t.x,y0:0,y1:1,yref:'paper',fillcolor:'#c0392b',opacity:0.15,line:{width:0}}));
 const tr=[{x:d.dates,y:d.nav,mode:'lines',name:'净值',line:{color:'#d62728',width:1.8},xaxis:'x',yaxis:'y'},
  {x:d.dates,y:d.bh,mode:'lines',name:'B&H',line:{color:'#999',width:1,dash:'dash'},xaxis:'x',yaxis:'y'},
  {x:d.dates,y:d.pos,mode:'lines',name:'仓位',line:{color:'#8e44ad',width:1,shape:'hv'},xaxis:'x2',yaxis:'y2'}];
 Plotly.newPlot('big',tr,{margin:{l:46,r:16,t:8,b:34},shapes:shapes,hovermode:'closest',
  yaxis:{domain:[0.3,1],title:'净值'},yaxis2:{domain:[0,0.22],title:'仓位',range:[-0.1,1.1]},
  xaxis:{anchor:'y'},xaxis2:{anchor:'y2',matches:'x'},legend:{orientation:'h',y:1.06}},{responsive:true});
 const holds=d.trades.map(t=>t.h);
 Plotly.newPlot('hist',[{x:holds,type:'histogram',marker:{color:'#8e44ad'},xbins:{size:1}}],
  {margin:{l:40,r:16,t:24,b:34},title:{text:'持仓天数分布(1日=噪声)',font:{size:12}},xaxis:{title:'天数'},yaxis:{title:'笔数'},bargap:0.1},{responsive:true});
}
document.getElementById('mclose').onclick=()=>document.getElementById('modal').style.display='none';
document.getElementById('modal').onclick=e=>{if(e.target.id==='modal')document.getElementById('modal').style.display='none';};
document.addEventListener('keydown',e=>{if(e.key==='Escape')document.getElementById('modal').style.display='none';});
thBox.onchange=e=>{curTH=e.target.value;renderGrid();};
tSel.onchange=()=>{curT=tSel.value;renderGrid();};
document.getElementById('only1').onchange=renderGrid;
renderGrid();
</script></body></html>"""


if __name__ == "__main__":
    main()
