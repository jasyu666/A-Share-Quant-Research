# -*- coding: utf-8 -*-
"""训练过程可交互仪表盘(离线 HTML, plotly 内联)。
面板: train/val 损失曲线(warmup/SWA 标注) · 学习率 · 注意力 36 步分布 · 测试预测 vs 实际。
可选 模型/资产/seed; "叠加配对" 把 2D 与对应 1D 基线同图对照。
数据: runs_2d(2D) + runs_thesis(1D 基线)。输出 figures/02_model/training_dashboard.html。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ASSETS, RESULTS_DIR, FIG_DIR  # noqa: E402

import plotly.offline as po  # noqa: E402

R2D = RESULTS_DIR / "runs_2d"
R1D = RESULTS_DIR / "runs_thesis"
MODELS = ["cnn_cfc_ts_attn", "cnn_cfc_ts_noattn", "cnn2d_cfc_ts_attn", "cnn2d_cfc_ts_noattn",
          "cnn2d1d_cfc_ts_attn", "cnn2d_flatten16_cfc_ts_attn", "cnn2d_flatten16_cfc_ts_noattn",
          "cnn_lstm_attn", "cnn_lstm_noattn", "cnn2d_lstm_attn", "cnn2d_lstm_noattn"]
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


def collect():
    data = {}
    for m in MODELS:
        src = R2D if m.startswith("cnn2d") else R1D
        for code in ASSETS:
            for seed in (42, 7, 2024):
                fp = src / f"{m}__{code}__{seed}.json"
                if not fp.exists():
                    continue
                r = json.load(open(fp, encoding="utf-8"))
                data[f"{m}__{code}__{seed}"] = {
                    "history": r["history"], "attn": r.get("attn_mean"),
                    "pred": r["pred_test"], "y": r["y_test"],
                    "dates": r["test_dates"], "ic": r["metrics"]["ic"],
                    "acc": r["metrics"]["dir_acc"],
                    "cum_lo": r["backtest"].get("cum_ret_lo"),
                    "best_ep": r["best_epoch"], "params": r["n_params"],
                    "time": r["train_time_s"],
                }
    return data


HTML = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>训练过程仪表盘</title>
<script>__PLOTLYJS__</script>
<style>
body{font-family:"Microsoft YaHei",sans-serif;margin:16px;background:#fafafa;color:#222}
h1{font-size:19px} .bar{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:10px 0}
select,label{font-size:14px} select{padding:3px 6px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.card{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:8px}
.card h3{font-size:14px;margin:4px 6px} .plot{height:300px}
#summary{font-size:13px;color:#444;margin:6px 0}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
</style></head><body>
<h1>训练过程仪表盘 — 2D 前端消融 vs 1D 基线(窗口36)</h1>
<div class="bar">
<label>模型 <select id="model"></select></label>
<label>资产 <select id="code"></select></label>
<label>seed <select id="seed"><option>42</option><option>7</option><option>2024</option></select></label>
<label><input type="checkbox" id="overlay" checked> 叠加配对(2D↔1D)</label>
</div>
<div id="summary"></div>
<div class="grid">
<div class="card"><h3>损失曲线(train 实线 / val 虚线;竖线=warmup结束ep5 / SWA起ep10)</h3><div id="loss" class="plot"></div></div>
<div class="card"><h3>学习率(warmup + cosine)</h3><div id="lr" class="plot"></div></div>
<div class="card"><h3>注意力在 36 步上的平均权重(越靠右=越近预测日)</h3><div id="attn" class="plot"></div></div>
<div class="card"><h3>测试段:预测 vs 实际(次日对数收益)</h3><div id="pred" class="plot"></div></div>
</div>
<script>
const DATA=__DATA__; const ASSETS=__ASSETS__; const LABEL=__LABEL__; const PAIR=__PAIR__;
const MODELS=__MODELS__;
const $=id=>document.getElementById(id);
function fill(sel,opts,fmt){sel.innerHTML='';opts.forEach(o=>{const e=document.createElement('option');e.value=o;e.textContent=fmt?fmt(o):o;sel.appendChild(e);});}
fill($('model'),MODELS,m=>LABEL[m]);
fill($('code'),Object.keys(ASSETS),c=>c+' '+ASSETS[c]);
function key(m,c,s){return m+'__'+c+'__'+s;}
function lossTraces(d,name,color){
  const ep=d.history.map(h=>h.ep);
  return [{x:ep,y:d.history.map(h=>h.train),name:name+' train',mode:'lines+markers',line:{color:color}},
          {x:ep,y:d.history.map(h=>h.val),name:name+' val',mode:'lines+markers',line:{color:color,dash:'dash'}}];
}
const LAYOUT={margin:{l:48,r:12,t:10,b:36},font:{size:11},legend:{orientation:'h',y:1.12},
  shapes:[{type:'line',x0:5,x1:5,yref:'paper',y0:0,y1:1,line:{color:'#bbb',dash:'dot'}},
          {type:'line',x0:10,x1:10,yref:'paper',y0:0,y1:1,line:{color:'#bbb',dash:'dot'}}]};
function render(){
  const m=$('model').value,c=$('code').value,s=$('seed').value;
  const d=DATA[key(m,c,s)];
  if(!d){$('summary').textContent='该组合无数据(2D 仅 seed 42/7;部分 run 仍在训练)';
    ['loss','lr','attn','pred'].forEach(id=>Plotly.purge($(id)));return;}
  const ov=$('overlay').checked; const pk=PAIR[m]; const dp=ov?DATA[key(pk,c,s)]:null;
  $('summary').textContent=`${LABEL[m]} | ${c} ${ASSETS[c]} | seed ${s} | IC ${d.ic.toFixed(4)} | acc ${d.acc.toFixed(3)} | 纯多累计 ${(d.cum_lo??NaN).toFixed(3)} | best_ep ${d.best_ep} | 参数 ${d.params} | ${d.time}s`
    +(dp?`  ||  配对 ${LABEL[pk]}: IC ${dp.ic.toFixed(4)} 纯多 ${(dp.cum_lo??NaN).toFixed(3)}`:'');
  let lt=lossTraces(d,LABEL[m],'#d62728'); if(dp)lt=lt.concat(lossTraces(dp,LABEL[pk],'#1f77b4'));
  Plotly.newPlot('loss',lt,{...LAYOUT,xaxis:{title:'epoch'},yaxis:{title:'Huber loss'}},{displayModeBar:false,responsive:true});
  let lr=[{x:d.history.map(h=>h.ep),y:d.history.map(h=>h.lr),name:LABEL[m],mode:'lines',line:{color:'#2ca02c'}}];
  Plotly.newPlot('lr',lr,{margin:{l:56,r:12,t:10,b:36},font:{size:11},xaxis:{title:'epoch'},yaxis:{title:'lr'}},{displayModeBar:false,responsive:true});
  if(d.attn){const x=d.attn.map((_,i)=>i-35);
    Plotly.newPlot('attn',[{x:x,y:d.attn,type:'bar',marker:{color:'#ff7f0e'}}],
      {margin:{l:48,r:12,t:10,b:36},font:{size:11},xaxis:{title:'相对预测日(天)'},yaxis:{title:'权重'}},{displayModeBar:false,responsive:true});}
  const dates=d.dates;
  let pt=[{x:dates,y:d.y,name:'实际',mode:'lines',line:{color:'#999',width:1}},
          {x:dates,y:d.pred,name:'预测',mode:'lines',line:{color:'#d62728',width:1}}];
  Plotly.newPlot('pred',pt,{margin:{l:48,r:12,t:10,b:36},font:{size:11},legend:{orientation:'h',y:1.12},xaxis:{title:'日期'},yaxis:{title:'次日对数收益'}},{displayModeBar:false,responsive:true});
}
['model','code','seed','overlay'].forEach(id=>$(id).addEventListener('change',render));
render();
</script></body></html>"""


def main():
    data = collect()
    html = (HTML.replace("__PLOTLYJS__", po.get_plotlyjs())
            .replace("__DATA__", json.dumps(data, ensure_ascii=False))
            .replace("__ASSETS__", json.dumps({c: ASSETS[c]["name"] for c in ASSETS}, ensure_ascii=False))
            .replace("__LABEL__", json.dumps(LABEL, ensure_ascii=False))
            .replace("__PAIR__", json.dumps(PAIR, ensure_ascii=False))
            .replace("__MODELS__", json.dumps(MODELS)))
    out = FIG_DIR / "02_model" / "training_dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"saved {out}  ({len(data)} runs, {out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()