# -*- coding: utf-8 -*-
"""展平消融: 单层16核+展平576维(cnn2d_flatten16_cfc_ts_attn) vs 纯1D vs 2D平均池化。
决定性: ΔIC(展平−1D)>0 → 2D失败是池化稀释主因; ≈0/负 → 2D表示本身冗余。
输出 results/flatten_vs_1d2d.csv + figures/02_model/flatten_vs_1d2d.png。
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
            fl = load(R2 / f"cnn2d_flatten16_cfc_ts_attn__{code}__{seed}.json")
            fn = load(R2 / f"cnn2d_flatten16_cfc_ts_noattn__{code}__{seed}.json")
            p2 = load(R2 / f"cnn2d_cfc_ts_attn__{code}__{seed}.json")
            p1 = load(R1 / f"cnn_cfc_ts_attn__{code}__{seed}.json")
            if fl is None and fn is None:
                continue
            base = fl if fl is not None else fn
            pf, yf = np.array(base["pred_test"]), np.array(base["y_test"])
            rows.append({
                "code": code, "name": ASSETS[code]["name"], "seed": seed,
                "type": "ETF" if code in ETF else "stock",
                "ic_flatten": round(fl["metrics"]["ic"], 4) if fl else np.nan,
                "ic_flat_noattn": round(fn["metrics"]["ic"], 4) if fn else np.nan,
                "cum_flat_noattn": round(fn["backtest"].get("cum_ret_lo", np.nan), 4) if fn else np.nan,
                "ic_2d": round(p2["metrics"]["ic"], 4) if p2 else np.nan,
                "ic_1d": round(p1["metrics"]["ic"], 4) if p1 else np.nan,
                "cum_flatten": round(fl["backtest"].get("cum_ret_lo", np.nan), 4),
                "cum_1d": round(p1["backtest"].get("cum_ret_lo", np.nan), 4) if p1 else np.nan,
                "lag0": round(lagcorr(pf, yf, 0), 4),
                "lagm1": round(lagcorr(pf, yf, -1), 4),
                "echo": "回声!" if lagcorr(pf, yf, -1) > lagcorr(pf, yf, 0) + 0.05 else "",
            })
    d = pd.DataFrame(rows)
    if d.empty:
        print("无展平结果(训练未完成?)"); return
    d["d_ic_1d"] = (d["ic_flatten"] - d["ic_1d"]).round(4)
    d["d_ic_2d"] = (d["ic_flatten"] - d["ic_2d"]).round(4)
    d.to_csv(RESULTS_DIR / "flatten_vs_1d2d.csv", index=False, encoding="utf-8-sig")
    print("== 单层16核展平576 vs 纯1D / 2D平均(CfC-ts) ==")
    print(f"n={len(d)}  IC均值: 展平 {d['ic_flatten'].mean():+.4f} / 2D平均 {d['ic_2d'].mean():+.4f} / 1D {d['ic_1d'].mean():+.4f}")
    print(f"ΔIC(展平−1D) {d['d_ic_1d'].mean():+.4f}  ΔIC(展平−2D平均) {d['d_ic_2d'].mean():+.4f}")
    print(f"纯多累计: 展平 {d['cum_flatten'].mean():+.3f} / 1D {d['cum_1d'].mean():+.3f}")
    if d["ic_flat_noattn"].notna().any():
        dn = d.dropna(subset=["ic_flat_noattn", "ic_1d"])
        print(f"[去注意力] 展平noattn IC均值 {dn['ic_flat_noattn'].mean():+.4f} / 1D {dn['ic_1d'].mean():+.4f}"
              f"  ΔIC(展平noattn−1D) {(dn['ic_flat_noattn'] - dn['ic_1d']).mean():+.4f}  (n={len(dn)})")
        print(f"  展平noattn 纯多 {dn['cum_flat_noattn'].mean():+.3f}  高波动股ΔIC "
              f"{(dn[dn.code.isin(HI)]['ic_flat_noattn'] - dn[dn.code.isin(HI)]['ic_1d']).mean():+.4f}")
    print("资产分组 ΔIC(展平−1D):")
    print(d.groupby("type")["d_ic_1d"].mean().round(4).to_string())
    print(f"高波动信号股 ΔIC(展平−1D) {d[d.code.isin(HI)]['d_ic_1d'].mean():+.4f}")
    print("动量回声检查:")
    print(d[["code", "seed", "lag0", "lagm1", "echo"]].to_string(index=False))
    print(d[["code", "name", "seed", "ic_1d", "ic_2d", "ic_flatten", "d_ic_1d",
             "cum_1d", "cum_flatten"]].to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    ga = d.groupby("code")[["d_ic_1d", "d_ic_2d"]].mean().reindex(list(ASSETS))
    x = np.arange(len(ga)); w = 0.38
    axes[0].bar(x - w / 2, ga["d_ic_1d"], w, label="展平−1D", color="#d62728")
    axes[0].bar(x + w / 2, ga["d_ic_2d"], w, label="展平−2D平均", color="#1f77b4")
    axes[0].set_xticks(x); axes[0].set_xticklabels([ASSETS[c]["name"] for c in ga.index], rotation=45, fontsize=8)
    axes[0].axhline(0, color="k", lw=0.6); axes[0].legend(); axes[0].grid(alpha=0.3, axis="y")
    axes[0].set_title("ΔIC(展平 vs 1D/2D平均)"); axes[0].set_ylabel("ΔIC")
    axes[1].scatter(d["lag0"], d["lagm1"], c=["#d62728" if e else "#1f77b4" for e in d["echo"]])
    axes[1].plot([-0.2, 0.3], [-0.2, 0.3], "k--", lw=0.8)
    axes[1].set_xlabel("lag0(预测次日)"); axes[1].set_ylabel("lag−1(复述前一日)")
    axes[1].set_title("动量回声检查(对角线上方=回声)"); axes[1].grid(alpha=0.3)
    fig.suptitle("展平消融: 单层16核576维 vs 1D/2D平均", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "02_model" / "flatten_vs_1d2d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved flatten_vs_1d2d.csv + 02_model/flatten_vs_1d2d.png")


if __name__ == "__main__":
    main()