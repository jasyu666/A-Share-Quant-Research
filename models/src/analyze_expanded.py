# -*- coding: utf-8 -*-
"""Phase K-2 扩样本分析:
- 匹配对比: 每主题 投资 vs 国标 的池化IC + 池内平均相关系数(共同信号强度);
- 池内相关系数: 用各股测试段日收益在共同日期上的两两 Pearson 相关均值;
- 缩放曲线: 池化IC 与 池内相关 随 N 变化(投资 vs 国标)。
输出 results/expanded_analysis.json + figures/expanded_*.png。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402
from expanded_common import load_members  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RUN = RESULTS_DIR / "runs_expanded"


def pool_corr(per_stock):
    """池内测试段日收益两两相关均值(共同日期)。"""
    series = {}
    for c, v in per_stock.items():
        s = pd.Series(v["y"], index=pd.to_datetime(v["dates"]))
        series[c] = s[~s.index.duplicated()]
    if len(series) < 2:
        return np.nan, 0
    df = pd.DataFrame(series).dropna()
    if len(df) < 30:
        return np.nan, len(series)
    cm = df.corr().to_numpy()
    iu = np.triu_indices(len(cm), 1)
    return float(cm[iu].mean()), len(series)


def load_runs(tag):
    out = []
    for p in sorted(RUN.glob(f"{tag}__*.json")):
        out.append(json.load(open(p, encoding="utf-8")))
    return out


def matched():
    runs = load_runs("match")
    agg = defaultdict(lambda: {"ic": [], "corr": [], "n": []})
    for r in runs:
        key = (r["theme"], r["grouping"])
        agg[key]["ic"].append(r["sector_ic_mean"])
        c, n = pool_corr(r["per_stock"])
        agg[key]["corr"].append(c)
        agg[key]["n"].append(r["n_stocks_used"])
    members = load_members()
    rows = []
    for theme in members:
        for g in ("inv", "csrc"):
            a = agg.get((theme, g))
            if not a:
                continue
            rows.append({"主题": theme, "分组": "投资" if g == "inv" else "国标",
                         "N": int(np.mean(a["n"])),
                         "池化IC": round(float(np.mean(a["ic"])), 4),
                         "池内相关": round(float(np.nanmean(a["corr"])), 3),
                         "重叠": members[theme]["overlap"]})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "expanded_matched.csv", index=False, encoding="utf-8-sig")
    print("== 匹配对比(跨seed均值) ==")
    print(df.to_string(index=False))
    return df


def fig_matched(df):
    themes = list(dict.fromkeys(df["主题"]))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    x = np.arange(len(themes)); w = 0.38
    for ax, col, title in [(axes[0], "池化IC", "池化 IC(M2-ts, N≈30)"),
                           (axes[1], "池内相关", "池内平均相关系数(共同信号强度)")]:
        inv = [df[(df["主题"] == t) & (df["分组"] == "投资")][col].values for t in themes]
        cs = [df[(df["主题"] == t) & (df["分组"] == "国标")][col].values for t in themes]
        inv = [v[0] if len(v) else np.nan for v in inv]
        cs = [v[0] if len(v) else np.nan for v in cs]
        ax.bar(x - w / 2, inv, w, label="申万投资分组", color="#d62728")
        ax.bar(x + w / 2, cs, w, label="证监会国标分组", color="#1f77b4")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(x); ax.set_xticklabels(themes, rotation=20, fontsize=9)
        ax.set_title(title); ax.legend(fontsize=9); ax.grid(alpha=0.3, axis="y")
    fig.suptitle("扩样本匹配池化: 同一主题, 投资分组 vs 国标大类(各 N≈30, 无联动特征)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "05_csrc" / "expanded_matched.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved expanded_matched.png")


def scaling():
    # 收集 scale 标签 run, 按 (theme, grouping, n) 聚合 IC
    runs = [json.load(open(p, encoding="utf-8")) for p in RUN.glob("scale*.json")]
    if not runs:
        return
    agg = defaultdict(list)
    for r in runs:
        n = r.get("n_target") or r["n_stocks_used"]
        agg[(r["theme"], r["grouping"], n)].append(r["sector_ic_mean"])
    themes = sorted({k[0] for k in agg})
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for theme in themes:
        for g, col, lab in [("inv", "#d62728", "投资"), ("csrc", "#1f77b4", "国标")]:
            ns = sorted({k[2] for k in agg if k[0] == theme and k[1] == g})
            if not ns:
                continue
            ys = [np.mean(agg[(theme, g, n)]) for n in ns]
            ax.plot(ns, ys, "o-", color=col, label=f"{theme}-{lab}")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("池内股票数 N"); ax.set_ylabel("池化 IC")
    ax.set_title("样本量缩放: 池化 IC 随 N 变化"); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_csrc" / "expanded_scaling.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved expanded_scaling.png")


def main():
    df = matched()
    if not df.empty:
        fig_matched(df)
    scaling()
    json.dump({"matched": df.to_dict("records")},
              open(RESULTS_DIR / "expanded_analysis.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
