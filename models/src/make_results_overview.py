# -*- coding: utf-8 -*-
"""所有结果总可视化: 10 执行规则 × 12 组(6主题×投资/国标)。
规则: baseline纯多 / abs0.3 / abs0.5 / abs滞回.5/.3 / 滚动分位 / 扩张分位 /
      共识C0 / C1 / C2 / 持续性N20p0.8。
输出 results/results_overview.csv + figures/05_csrc/results_overview.png(12面板叠加),
     results_heatmap.png(累计热力), results_overview.html(交互: 规则勾选+组切换+指标表)。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402
from tau_sweep import hysteresis_lo, hysteresis_lo_exp  # noqa: E402
from tau_sweep2 import persistence_causal  # noqa: E402
from abs_band_test import abs_pos, ensemble  # noqa: E402
from consensus_test import per_seed  # noqa: E402
from expanded_common import load_members  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import plotly  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
COST = 10 / 1e4
RUN = RESULTS_DIR / "runs_expanded"


def all_rules(ds, p42, p7, y):
    mp = (p42 + p7) / 2
    s42, s7 = np.sign(p42), np.sign(p7)
    agree = (s42 == s7) & (s42 != 0)
    roll = hysteresis_lo(mp, 0.8, 0.5)
    return {
        "baseline纯多": np.maximum(np.sign(mp), 0),
        "abs0.3%": abs_pos(mp, 0.003),
        "abs0.5%": abs_pos(mp, 0.005),
        "abs滞回.5/.3": abs_pos(mp, 0.005, 0.003),
        "滚动分位.8/.5": roll,
        "扩张分位.8/.5": hysteresis_lo_exp(mp, 0.8, 0.5),
        "共识C0": np.maximum(np.where(agree, s42, 0), 0),
        "共识C1+abs": np.where(agree & (np.abs(mp) > 0.005), np.maximum(s42, 0), 0.0),
        "共识C2+滚动": np.where(agree, roll, 0.0),
        "持续性N20p.8": np.maximum(persistence_causal(mp, 20, 0.8), 0),
    }


def main():
    members = load_members()
    runs = [json.load(open(p, encoding="utf-8")) for p in RUN.glob("match__*.json")]
    groups = [(t, g) for t in members for g in ("inv", "csrc")]
    curves = {}; rows = []
    for t, g in groups:
        rs = [r for r in runs if r["theme"] == t and r["grouping"] == g]
        ps = per_seed(rs)
        acc = defaultdict(lambda: defaultdict(list))
        for c, (ds, p42, p7, y) in ps.items():
            for name, pos in all_rules(ds, p42, p7, y).items():
                turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
                net = pos * y - turn * COST
                for d, n in zip(ds, net):
                    acc[name][d].append(n)
        curves[(t, g)] = {}
        for name, dd in acc.items():
            ds = sorted(dd)
            s = np.array([np.mean(dd[d]) for d in ds])
            nav = np.cumprod(1 + s)
            turn = np.abs(np.diff(np.concatenate([[0.0], s])))  # placeholder
            curves[(t, g)][name] = (ds, nav)
            rows.append({"主题": t, "分组": g, "规则": name,
                         "累计": round(float(nav[-1] - 1), 4),
                         "Sharpe": round(float(s.mean() / (s.std() + 1e-9) * np.sqrt(252)), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "results_overview.csv", index=False, encoding="utf-8-sig")

    # 静态 12 面板叠加
    fig, axes = plt.subplots(3, 4, figsize=(20, 11))
    names = list(curves[groups[0]])
    cmap = plt.get_cmap("tab10")
    for ax, (t, g) in zip(axes.flat, groups):
        for i, n in enumerate(names):
            ds, nav = curves[(t, g)][n]
            ax.plot(ds, nav, lw=1.0, color=cmap(i), label=n)
        ax.axhline(1, color="k", lw=0.5)
        ax.set_title(f"{t} {'投资' if g == 'inv' else '国标'}", fontsize=10)
        ax.grid(alpha=0.3); ax.tick_params(axis="x", rotation=30, labelsize=6)
    axes.flat[0].legend(fontsize=6, ncol=2, loc="upper left")
    fig.suptitle("所有执行规则 × 12组 净值叠加(纯多, 10bp)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "05_csrc" / "results_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 热力图
    piv = df.pivot_table(index=["主题", "分组"], columns="规则", values="累计")
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(piv.values, cmap="RdYlGn", aspect="auto", vmin=-0.3, vmax=0.35)
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([f"{a}{'投' if b == 'inv' else '国'}" for a, b in piv.index], fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:+.0%}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="累计收益")
    ax.set_title("累计收益热力图: 组 × 执行规则(纯多)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_csrc" / "results_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 交互 html
    data = {f"{t}|{g}": {n: {"dates": ds, "nav": [round(float(v), 4) for v in nav]}
                         for n, (ds, nav) in curves[(t, g)].items()} for t, g in groups}
    pj = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    html = TEMPLATE.replace("__PLOTLY_JS__", pj.read_text(encoding="utf-8")) \
                   .replace("__DATA__", json.dumps(data, ensure_ascii=False)) \
                   .replace("__GROUPS__", json.dumps([f"{t}|{g}" for t, g in groups], ensure_ascii=False)) \
                   .replace("__RULES__", json.dumps(names, ensure_ascii=False)) \
                   .replace("__TABLE__", df.to_json(orient="records", force_ascii=False))
    out = FIG_DIR / "05_csrc" / "results_overview.html"
    out.write_text(html, encoding="utf-8")
    print(f"saved results_overview.csv/png, results_heatmap.png, results_overview.html ({out.stat().st_size/1e6:.1f}MB)")


TEMPLATE = r"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>所有结果总览</title><script>__PLOTLY_JS__</script>
<style>body{font-family:"Microsoft YaHei",sans-serif;margin:0;background:#f5f6f8;}
header{position:sticky;top:0;background:#fff;padding:10px 16px;box-shadow:0 1px 4px rgba(0,0,0,.15);z-index:10;}
h1{font-size:16px;margin:0 0 4px;}.ctl{display:flex;gap:10px;flex-wrap:wrap;align-items:center;font-size:13px;margin-top:6px;}
#rules label{background:#eef1f5;border-radius:4px;padding:2px 6px;margin-right:4px;}
#chart{width:100%;height:60vh;} table{border-collapse:collapse;font-size:12px;margin:10px 16px;}
td,th{border:1px solid #ddd;padding:3px 7px;} th{background:#f0f0f0;}
.pos{color:#c0392b;}.neg{color:#27ae60;}</style></head><body>
<header><h1>所有结果总览 · 执行规则 × 组(纯多, 10bp)</h1>
<div class="ctl"><span>组:</span><select id="grp"></select><span>规则(勾选叠加):</span><span id="rules"></span></div></header>
<div id="chart"></div><div id="tbl"></div>
<script>
const DATA=__DATA__,GROUPS=__GROUPS__,RULES=__RULES__,TABLE=__TABLE__;
const COL=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf'];
let curG=GROUPS[0], on={};RULES.forEach((r,i)=>on[r]=(i<5));
const gSel=document.getElementById('grp');GROUPS.forEach(g=>{const o=document.createElement('option');o.value=g;o.textContent=g.replace('|',' / ');gSel.appendChild(o);});
const rBox=document.getElementById('rules');
RULES.forEach((r,i)=>{const l=document.createElement('label');l.innerHTML='<input type="checkbox" data-r="'+r+'"'+(on[r]?' checked':'')+'> '+r;rBox.appendChild(l);});
function render(){
 const tr=[];RULES.forEach((r,i)=>{if(!on[r])return;const d=DATA[curG][r];
  tr.push({x:d.dates,y:d.nav,mode:'lines',name:r,line:{color:COL[i],width:1.6}});});
 Plotly.newPlot('chart',tr,{margin:{l:50,r:20,t:30,b:40},hovermode:'x unified',legend:{orientation:'h',y:1.06},yaxis:{title:'净值'},title:{text:curG.replace('|',' / '),font:{size:14}}},{responsive:true});
 const rows=TABLE.filter(x=>(x['主题']+'|'+x['分组'])===curG);
 let h='<table><tr><th>规则</th><th>累计</th><th>Sharpe</th></tr>';
 rows.forEach(x=>{h+='<tr><td>'+x['规则']+'</td><td class="'+(x['累计']>=0?'pos':'neg')+'">'+(x['累计']*100).toFixed(1)+'%</td><td>'+x['Sharpe']+'</td></tr>';});
 document.getElementById('tbl').innerHTML=h+'</table>';
}
gSel.onchange=()=>{curG=gSel.value;render();};
rBox.onchange=e=>{on[e.target.dataset.r]=e.target.checked;render();};
render();
</script></body></html>"""


if __name__ == "__main__":
    main()
