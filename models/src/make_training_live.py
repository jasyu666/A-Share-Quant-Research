# -*- coding: utf-8 -*-
"""生成实时训练 HTML(供 live_server.py  serve): plotly 内联 + 每2秒 fetch /data 刷新。
与静态版区别: 数据不嵌入, 动态拉取; 顶部实时状态 + 训练中 run 进度列表。
输出 figures/02_model/training_live.html。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ASSETS, FIG_DIR  # noqa: E402
import plotly.offline as po  # noqa: E402

LABEL = {"cnn_cfc_ts_attn": "1D-CfC-ts", "cnn_cfc_ts_noattn": "1D-CfC-ts-去注意",
         "cnn2d_cfc_ts_attn": "2D-CfC-ts", "cnn2d_cfc_ts_noattn": "2D-CfC-ts-去注意",
         "cnn2d1d_cfc_ts_attn": "2D+1D融合-CfC-ts",
         "cnn2d_flatten16_cfc_ts_attn": "2D展平16-CfC-ts",
         "cnn2d_flatten16_cfc_ts_noattn": "2D展平16-CfC-去注意",
         "cnn_lstm_attn": "1D-LSTM", "cnn_lstm_noattn": "1D-LSTM-去注意",
         "cnn2d_lstm_attn": "2D-LSTM", "cnn2d_lstm_noattn": "2D-LSTM-去注意"}
PAIR = {"cnn2d_cfc_ts_attn": "cnn_cfc_ts_attn", "cnn_cfc_ts_attn": "cnn2d_cfc_ts_attn",
        "cnn2d_cfc_ts_noattn": "cnn_cfc_ts_noattn", "cnn_cfc_ts_noattn": "cnn2d_cfc_ts_noattn",
        "cnn2d1d_cfc_ts_attn": "cnn2d_cfc_ts_attn",
        "cnn2d_flatten16_cfc_ts_attn": "cnn_cfc_ts_attn",
        "cnn2d_flatten16_cfc_ts_noattn": "cnn_cfc_ts_noattn",
        "cnn2d_lstm_attn": "cnn_lstm_attn", "cnn_lstm_attn": "cnn2d_lstm_attn",
        "cnn2d_lstm_noattn": "cnn_lstm_noattn", "cnn_lstm_noattn": "cnn2d_lstm_noattn"}
MODELS = list(LABEL)

HTML = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>训练实时仪表盘</title>
<script>__PLOTLYJS__</script>
<style>
body{font-family:"Microsoft YaHei",sans-serif;margin:16px;background:#fafafa;color:#222}
h1{font-size:19px} .bar{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:10px 0}
select,label{font-size:14px} select{padding:3px 6px}
#status{font-size:13px;padding:4px 10px;border-radius:6px;background:#e8f5e9;display:inline-block}
#status.off{background:#ffebee}
#trainlist{font-size:12px;color:#555;margin:6px 0;line-height:1.7}
.prog{display:inline-block;width:120px;height:8px;background:#eee;border-radius:4px;overflow:hidden;vertical-align:middle;margin:0 6px}
.prog>i{display:block;height:100%;background:#2ca02c}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.card{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:8px}
.card h3{font-size:14px;margin:4px 6px} .plot{height:300px}
#summary{font-size:13px;color:#444;margin:6px 0}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
</style></head><body>
<h1>训练实时仪表盘 — 边训边看(每 2 秒刷新)</h1>
<div id="status">连接中…</div>
<div id="trainlist"></div>
<div class="bar">
<label>模型 <select id="model"></select></label>
<label>资产 <select id="code"></select></label>
<label>seed <select id="seed"><option>42</option><option>7</option><option>2024</option></select></label>
<label><input type="checkbox" id="overlay" checked> 叠加配对(2D↔1D)</label>
</div>
<div id="summary"></div>
<div class="grid">
<div class="card"><h3>损失曲线(train 实线 / val 虚线;竖线=warmup ep5 / SWA ep10)</h3><div id="loss" class="plot"></div></div>
<div class="card"><h3>学习率(warmup + cosine)</h3><div id="lr" class="plot"></div></div>
<div class="card"><h3>注意力 36 步平均权重(越右越近预测日)</h3><div id="attn" class="plot"></div></div>
<div class="card"><h3>测试段:预测 vs 实际(次日对数收益)</h3><div id="pred" class="plot"></div></div>
</div>
<script>
const ASSETS=__ASSETS__; const LABEL=__LABEL__; const PAIR=__PAIR__; const MODELS=__MODELS__;
let DATA={};
const $=id=>document.getElementById(id);
function fill(sel,opts,fmt){sel.innerHTML='';opts.forEach(o=>{const e=document.createElement('option');e.value=o;e.textContent=fmt?fmt(o):o;sel.appendChild(e);});}
fill($('model'),MODELS,m=>LABEL[m]); fill($('code'),Object.keys(ASSETS),c=>c+' '+ASSETS[c]);
function key(m,c,s){return m+'__'+c+'__'+s;}
function lossTraces(d,name,color){const ep=d.history.map(h=>h.ep);
  return [{x:ep,y:d.history.map(h=>h.train),name:name+' train',mode:'lines+markers',line:{color:color}},
          {x:ep,y:d.history.map(h=>h.val),name:name+' val',mode:'lines+markers',line:{color:color,dash:'dash'}}];}
const SHAPES=[{type:'line',x0:5,x1:5,yref:'paper',y0:0,y1:1,line:{color:'#bbb',dash:'dot'}},
              {type:'line',x0:10,x1:10,yref:'paper',y0:0,y1:1,line:{color:'#bbb',dash:'dot'}}];
const BASE={margin:{l:48,r:12,t:10,b:36},font:{size:11}};
function render(){
  const m=$('model').value,c=$('code').value,s=$('seed').value; const d=DATA[key(m,c,s)];
  if(!d){$('summary').textContent='该组合无数据(2D 仅 seed 42/7)';return;}
  const ov=$('overlay').checked,pk=PAIR[m],dp=ov?DATA[key(pk,c,s)]:null;
  const live=d.status==='training'?` [训练中 ep ${d.ep}/59]`:'';
  $('summary').textContent=`${LABEL[m]} | ${c} ${ASSETS[c]} | seed ${s}${live} | IC ${d.ic!=null?d.ic.toFixed(4):'—'} | acc ${d.acc!=null?d.acc.toFixed(3):'—'} | 纯多 ${d.cum_lo!=null?d.cum_lo.toFixed(3):'—'} | 参数 ${d.params} | ${d.time||0}s`
    +(dp?`  ||  配对 ${LABEL[pk]}: IC ${dp.ic!=null?dp.ic.toFixed(4):'—'}`:'');
  if(d.history&&d.history.length){
    let lt=lossTraces(d,LABEL[m],'#d62728'); if(dp&&dp.history)lt=lt.concat(lossTraces(dp,LABEL[pk],'#1f77b4'));
    Plotly.react('loss',lt,{...BASE,shapes:SHAPES,legend:{orientation:'h',y:1.12},xaxis:{title:'epoch'},yaxis:{title:'Huber loss'}},{displayModeBar:false,responsive:true});
    Plotly.react('lr',[{x:d.history.map(h=>h.ep),y:d.history.map(h=>h.lr),mode:'lines',line:{color:'#2ca02c'}}],{...BASE,xaxis:{title:'epoch'},yaxis:{title:'lr'}},{displayModeBar:false,responsive:true});
  }
  if(d.attn){Plotly.react('attn',[{x:d.attn.map((_,i)=>i-35),y:d.attn,type:'bar',marker:{color:'#ff7f0e'}}],{...BASE,xaxis:{title:'相对预测日(天)'},yaxis:{title:'权重'}},{displayModeBar:false,responsive:true});}
  if(d.pred&&d.dates){Plotly.react('pred',[{x:d.dates,y:d.y,name:'实际',mode:'lines',line:{color:'#999',width:1}},
    {x:d.dates,y:d.pred,name:'预测',mode:'lines',line:{color:'#d62728',width:1}}],{...BASE,legend:{orientation:'h',y:1.12},xaxis:{title:'日期'},yaxis:{title:'次日对数收益'}},{displayModeBar:false,responsive:true});}
}
function trainList(){
  const t=Object.entries(DATA).filter(([k,v])=>v.status==='training');
  if(!t.length){$('trainlist').innerHTML='当前无训练中 run(全部完成或未开始)';return;}
  $('trainlist').innerHTML='训练中 '+t.length+' 个: '+t.map(([k,v])=>{
    const p=Math.max(0,(v.ep+1))/60*100; const m=k.split('__')[0];
    return `${LABEL[m]||m} ${k.split('__')[1]} s${k.split('__')[2]} <span class="prog"><i style="width:${p}%"></i></span>ep${v.ep}`;
  }).join(' &nbsp;|&nbsp; ');
}
async function poll(){
  try{const r=await fetch('/data',{cache:'no-store'}); DATA=await r.json();
    const n=Object.values(DATA).filter(v=>v.status==='training').length;
    $('status').className=''; $('status').textContent=`● 实时 · 更新 ${new Date().toLocaleTimeString()} · 训练中 ${n} 个 · 共 ${Object.keys(DATA).length} run`;
    trainList(); render();
  }catch(e){$('status').className='off'; $('status').textContent='○ 服务未连接(确认 live_server.py 在跑)';}
}
['model','code','seed','overlay'].forEach(id=>$(id).addEventListener('change',render));
setInterval(poll,2000); poll();
</script></body></html>"""


def main():
    html = (HTML.replace("__PLOTLYJS__", po.get_plotlyjs())
            .replace("__ASSETS__", json.dumps({c: ASSETS[c]["name"] for c in ASSETS}, ensure_ascii=False))
            .replace("__LABEL__", json.dumps(LABEL, ensure_ascii=False))
            .replace("__PAIR__", json.dumps(PAIR, ensure_ascii=False))
            .replace("__MODELS__", json.dumps(MODELS)))
    out = FIG_DIR / "02_model" / "training_live.html"
    out.write_text(html, encoding="utf-8")
    print(f"saved {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()