# -*- coding: utf-8 -*-
"""H7 融合分析: 2D+1D融合-CfC vs 纯1D-CfC vs 纯2D-CfC(同 seed, 逐资产)。
融合=cnn2d1d_cfc_ts_attn(runs_2d); 纯2D=cnn2d_cfc_ts_attn(runs_2d); 纯1D=cnn_cfc_ts_attn(runs_thesis)。
ΔIC(融合−1D)/(融合−2D) + 资产分组 + 动量回声 lag 检查(lag−1 vs lag0)。
输出 results/fusion_vs_1d2d.csv + figures/02_model/fusion_vs_1d2d.png。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR, ASSETS  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
R2 = RESULTS_DIR / "runs_2d"
R1 = RESULTS_DIR / "runs_thesis"
ETF = ["510300", "510050", "510500", "588000", "518880"]
HI = ["688981", "600276", "300059", "300750"]


def load(fp):
    return json.load(open(fp, encoding="utf-8")) if fp.exists() else None


def lagcorr(p, y, lag):
    if lag < 0:
        a, b = p[-lag:], y[:lag]
    elif lag > 0:
        a, b = p[:-lag], y[lag:]
    else:
        a, b = p, y
    return np.corrcoef(a, b)[0, 1]


def main():
    rows = []
    for code in ASSETS:
        for seed in (42, 7):
            fu = load(R2 / f"cnn2d1d_cfc_ts_attn__{code}__{seed}.json")
            p2 = load(R2 / f"cnn2d_cfc_ts_attn__{code}__{seed}.json")
            p1 = load(R1 / f"cnn_cfc_ts_attn__{code}__{seed}.json")
            if fu is None:
                continue
            pf, yf = np.array(fu["pred_test"]), np.array(fu["y_test"])
            rows.append({
                "code": code, "name": ASSETS[code]["name"], "seed": seed,
                "type": "ETF" if code in ETF else "stock",
                "ic_fusion": round(fu["metrics"]["ic"], 4),
                "ic_2d": round(p2["metrics"]["ic"], 4) if p2 else np.nan,
                "ic_1d": round(p1["metrics"]["ic"], 4) if p1 else np.nan,
                "cum_fusion": round(fu["backtest"].get("cum_ret_lo", np.nan), 4),
                "cum_2d": round(p2["backtest"].get("cum_ret_lo", np.nan), 4) if p2 else np.nan,
                "cum_1d": round(p1["backtest"].get("cum_ret_lo", np.nan), 4) if p1 else np.nan,
                "lag0": round(lagcorr(pf, yf, 0), 4),
                "lagm1": round(lagcorr(pf, yf, -1), 4),
                "echo": "回声!" if lagcorr(pf, yf, -1) > lagcorr(pf, yf, 0) + 0.05 else "",
            })
    d = pd.DataFrame(rows)
    if d.empty:
        print("无融合结果(训练未完成?)"); return
    d["d_ic_1d"] = (d["ic_fusion"] - d["ic_1d"]).round(4)
    d["d_ic_2d"] = (d["ic_fusion"] - d["ic_2d"]).round(4)
    d.to_csv(RESULTS_DIR / "fusion_vs_1d2d.csv", index=False, encoding="utf-8-sig")
    print("== 2D+1D融合 vs 纯1D / 纯2D(CfC-ts) ==")
    print(f"n={len(d)}  IC均值: 融合 {d['ic_fusion'].mean():+.4f} / 2D {d['ic_2d'].mean():+.4f} / 1D {d['ic_1d'].mean():+.4f}")
    print(f"ΔIC(融合−1D) {d['d_ic_1d'].mean():+.4f}  ΔIC(融合−2D) {d['d_ic_2d'].mean():+.4f}")
    print(f"纯多累计: 融合 {d['cum_fusion'].mean():+.3f} / 2D {d['cum_2d'].mean():+.3f} / 1D {d['cum_1d'].mean():+.3f}")
    print("资产分组 ΔIC(融合−1D):")
    print(d.groupby("type")["d_ic_1d"].mean().round(4).to_string())
    print(f"高波动信号股 ΔIC(融合−1D) {d[d.code.isin(HI)]['d_ic_1d'].mean():+.4f}")
    print("动量回声检查(lag−1 > lag0+0.05 标记):")
    print(d[["code", "seed", "lag0", "lagm1", "echo"]].to_string(index=False))
    print(d[["code", "name", "seed", "ic_1d", "ic_2d", "ic_fusion", "d_ic_1d",
             "cum_1d", "cum_fusion"]].to_string(index=False))
    # 图
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    ga = d.groupby("code")[["d_ic_1d", "d_ic_2d"]].mean().reindex(list(ASSETS))
    x = np.arange(len(ga)); w = 0.38
    axes[0].bar(x - w / 2, ga["d_ic_1d"], w, label="融合−1D", color="#d62728")
    axes[0].bar(x + w / 2, ga["d_ic_2d"], w, label="融合−2D", color="#1f77b4")
    axes[0].set_xticks(x); axes[0].set_xticklabels([ASSETS[c]["name"] for c in ga.index], rotation=45, fontsize=8)
    axes[0].axhline(0, color="k", lw=0.6); axes[0].legend(); axes[0].grid(alpha=0.3, axis="y")
    axes[0].set_title("ΔIC(融合 vs 纯1D/纯2D)"); axes[0].set_ylabel("ΔIC")
    axes[1].scatter(d["lag0"], d["lagm1"], c=["#d62728" if e else "#1f77b4" for e in d["echo"]])
    axes[1].plot([-0.2, 0.3], [-0.2, 0.3], "k--", lw=0.8)
    axes[1].set_xlabel("lag0 相关(预测次日,本意)"); axes[1].set_ylabel("lag−1 相关(复述前一日)")
    axes[1].set_title("动量回声检查(对角线上方=回声退化)"); axes[1].grid(alpha=0.3)
    fig.suptitle("H7: 2D+1D融合-CfC vs 纯1D/纯2D", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "02_model" / "fusion_vs_1d2d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved fusion_vs_1d2d.csv + 02_model/fusion_vs_1d2d.png")


if __name__ == "__main__":
    main()