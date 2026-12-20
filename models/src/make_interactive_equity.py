# -*- coding: utf-8 -*-
"""Phase K-2 交互式逐股收益仪表盘(单文件HTML, plotly内嵌, 离线可用)。
- 主题下拉切换(6); 左=投资分组 右=国标分组;
- 每只股一条曲线: 悬停看 代码/名称/净值/累计, 图例点击勾选/隐藏;
- 等权组合粗线 + 买入持有虚线; 交易方式标注。
输出 figures/interactive_equity.html。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402
from tau_sweep import hysteresis_causal, hysteresis_lo  # noqa: E402
from expanded_common import load_members  # noqa: E402

import plotly.graph_objects as go
from plotly.subplots import make_subplots  # noqa: E402

COST = 10 / 1e4
RUN = RESULTS_DIR / "runs_expanded"
METHOD = "交易方式: 因果滞回(0.8/0.5)纯多0/+1 · 每日调仓 · 10bp/边 · cc口径 · 灰线=个股(图例可勾选)"


def curves(runs):
    per = defaultdict(lambda: defaultdict(list))
    names = {}
    for r in runs:
        for c, v in r["per_stock"].items():
            names[c] = v.get("name", c)
            pos = hysteresis_lo(np.asarray(v["pred"]), 0.8, 0.5)
            turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
            net = pos * np.asarray(v["y"]) - turn * COST
            for d, n in zip(v["dates"], net):
                per[c][d].append(n)
    out = {}
    for c, dd in per.items():
        ds = sorted(dd)
        s = np.array([np.mean(dd[d]) for d in ds])
        out[c] = (ds, np.cumprod(1 + s), names[c])
    return out


def pool_curve(runs):
    daily, bh = defaultdict(list), defaultdict(list)
    for r in runs:
        for v in r["per_stock"].values():
            pos = hysteresis_lo(np.asarray(v["pred"]), 0.8, 0.5)
            turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
            net = pos * np.asarray(v["y"]) - turn * COST
            for d, n, yy in zip(v["dates"], net, v["y"]):
                daily[d].append(n); bh[d].append(yy)
    ds = sorted(daily)
    return (ds, np.cumprod(1 + np.array([np.mean(daily[d]) for d in ds])),
            np.cumprod(1 + np.array([np.mean(bh[d]) for d in ds])))


def main():
    members = load_members()
    runs = [json.load(open(p, encoding="utf-8")) for p in RUN.glob("match__*.json")]
    themes = list(members)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("投资分组(申万)", "国标分组(证监会)"),
                        horizontal_spacing=0.06)
    vis_by_theme = {t: [] for t in themes}
    n_trace = 0
    for t in themes:
        for col, g, colr in [(1, "inv", "#d62728"), (2, "csrc", "#1f77b4")]:
            rs = [r for r in runs if r["theme"] == t and r["grouping"] == g]
            sc = curves(rs)
            for c, (ds, nav, name) in sc.items():
                fig.add_trace(go.Scatter(
                    x=ds, y=nav, mode="lines", name=f"{c} {name}",
                    line=dict(color="#9aa0a6", width=0.8), opacity=0.55,
                    legendgroup=f"{t}{g}", visible=(t == themes[0]),
                    customdata=np.tile([c, name, nav[-1] - 1], (len(ds), 1)),
                    hovertemplate="%{customdata[0]} %{customdata[1]}<br>%{x}<br>"
                                  "净值 %{y:.3f}<br>累计 %{customdata[2]:+.1%}<extra></extra>"),
                    row=1, col=col)
                vis_by_theme[t].append(n_trace); n_trace += 1
            ds, mnav, bnav = pool_curve(rs)
            for nav, nm, w, dash, cc in [(mnav, "等权组合", 2.5, None, colr),
                                         (bnav, "买入持有", 1.3, "dash", "#444")]:
                fig.add_trace(go.Scatter(
                    x=ds, y=nav, mode="lines", name=nm, legendgroup=f"{t}{g}agg",
                    line=dict(color=cc, width=w, dash=dash), visible=(t == themes[0]),
                    hovertemplate=nm + "<br>%{x}<br>净值 %{y:.3f}<extra></extra>"),
                    row=1, col=col)
                vis_by_theme[t].append(n_trace); n_trace += 1
    buttons = [dict(label=t, method="update",
                    args=[{"visible": [i in vis_by_theme[t] for i in range(n_trace)]}])
               for t in themes]
    fig.update_layout(
        title=dict(text="扩样本池化 · 逐股交互收益曲线<br><sup>" + METHOD + "</sup>", x=0.5),
        updatemenus=[dict(buttons=buttons, direction="down", x=0.5, xanchor="center",
                          y=1.12, yanchor="top")],
        height=620, width=1500, hovermode="closest",
        legend=dict(itemsizing="constant", font=dict(size=9)),
        template="plotly_white")
    fig.update_yaxes(title_text="净值")
    out = FIG_DIR / "05_csrc" / "interactive_equity.html"
    fig.write_html(out, include_plotlyjs=True, full_html=True)
    print(f"saved {out} ({out.stat().st_size/1e6:.1f} MB, {n_trace} traces)")


if __name__ == "__main__":
    main()
