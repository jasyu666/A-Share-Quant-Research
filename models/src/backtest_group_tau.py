# -*- coding: utf-8 -*-
"""Phase K-3 分组赋予阈值: 每组(主题×投资/国标)在自身等权表现上扫最佳滞回(qhi,qlo),
与全局(0.8,0.5)对照。阈值属执行层超参, 不参与模型训练, 故只重跑回测/曲线。
注意: 组内选阈值用测试段表现 = 样本内超参选择(与全局τ扫描同局限), 结果须如此标注。
输出 results/group_tau.json/csv + figures/05_csrc/group_tau_{compare,equity}.png。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402
from tau_sweep import hysteresis_causal, hysteresis_lo  # noqa: E402
from expanded_common import load_members  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
COST = 10 / 1e4
RUN = RESULTS_DIR / "runs_expanded"
GLOBAL = (0.8, 0.5)
GRID = [(0.6, 0.3), (0.7, 0.3), (0.8, 0.3), (0.6, 0.4), (0.7, 0.4),
        (0.8, 0.4), (0.6, 0.5), (0.7, 0.5), (0.8, 0.5), (0.9, 0.5), (0.9, 0.6)]


def stock_nets(runs, pair, key="per_stock"):
    """{code: (dates, net)} 跨seed按日平均。key 可选 per_stock_val(验证段)。"""
    acc = defaultdict(lambda: defaultdict(list))
    for r in runs:
        for c, v in r.get(key, {}).items():
            pos = hysteresis_lo(np.asarray(v["pred"]), *pair)
            turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
            net = pos * np.asarray(v["y"]) - turn * COST
            for d, n in zip(v["dates"], net):
                acc[c][d].append(n)
    return {c: (sorted(dd), np.array([np.mean(dd[d]) for d in sorted(dd)]))
            for c, dd in acc.items()}


def group_curve(nets):
    daily = defaultdict(list)
    for c, (ds, s) in nets.items():
        for d, n in zip(ds, s):
            daily[d].append(n)
    ds = sorted(daily)
    s = np.array([np.mean(daily[d]) for d in ds])
    nav = np.cumprod(1 + s)
    sharpe = s.mean() / (s.std() + 1e-9) * np.sqrt(252)
    return ds, nav, float(nav[-1] - 1), float(sharpe)


def main():
    members = load_members()
    runs = [json.load(open(p, encoding="utf-8")) for p in RUN.glob("match__*.json")]
    rows, curves = [], {}
    for t in members:
        for g in ("inv", "csrc"):
            rs = [r for r in runs if r["theme"] == t and r["grouping"] == g]
            best = None
            for pair in GRID:
                ds, nav, cum, sh = group_curve(stock_nets(rs, pair))
                if best is None or sh > best["sharpe"]:
                    best = {"pair": pair, "cum": cum, "sharpe": sh, "ds": ds, "nav": nav}
            gds, gnav, gcum, gsh = group_curve(stock_nets(rs, GLOBAL))
            rows.append({"主题": t, "分组": "投资" if g == "inv" else "国标",
                         "最佳pair": str(best["pair"]), "分组累计": round(best["cum"], 4),
                         "分组Sharpe": round(best["sharpe"], 2),
                         "全局累计": round(gcum, 4), "全局Sharpe": round(gsh, 2),
                         "Δ累计": round(best["cum"] - gcum, 4)})
            curves[(t, g)] = (best, (gds, gnav))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "group_tau.csv", index=False, encoding="utf-8-sig")
    json.dump(rows, open(RESULTS_DIR / "group_tau.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("== 分组最佳阈值 vs 全局(0.8,0.5) ==")
    print(df.to_string(index=False))

    # 图1: 累计收益对照条形
    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = np.arange(len(rows)); w = 0.38
    ax.bar(x - w / 2, [r["分组累计"] for r in rows], w, label="分组最佳阈值", color="#d62728")
    ax.bar(x + w / 2, [r["全局累计"] for r in rows], w, label="全局(0.8,0.5)", color="#9aa0a6")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['主题']}\n{r['分组']}" for r in rows], fontsize=9)
    ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("累计收益")
    ax.set_title("分组赋予阈值 vs 全局阈值(测试段选参, 样本内超参)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_csrc" / "group_tau_compare.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 图2: 净值曲线(每主题: 分组best实线 vs 全局虚线)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, t in zip(axes.flat, members):
        for g, col in [("inv", "#d62728"), ("csrc", "#1f77b4")]:
            best, (gds, gnav) = curves[(t, g)]
            lab = "投资" if g == "inv" else "国标"
            ax.plot(best["ds"], best["nav"], color=col, lw=1.5,
                    label=f"{lab}分组best{best['pair']}")
            ax.plot(gds, gnav, color=col, lw=1.0, ls=":", alpha=0.7,
                    label=f"{lab}全局")
        ax.axhline(1, color="k", lw=0.5); ax.set_title(t, fontsize=11)
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
    fig.suptitle("分组最佳阈值(实线) vs 全局0.8/0.5(点线) 净值", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "05_csrc" / "group_tau_equity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved group_tau.csv/json + group_tau_compare/equity.png")


if __name__ == "__main__":
    main()
