# -*- coding: utf-8 -*-
"""H3 分析: 2D 前端 vs 1D 基线(runs_thesis), 逐资产同 seed 配对。
映射: cnn2d_cfc_ts_attn->cnn_cfc_ts_attn; cnn2d_lstm_attn->cnn_lstm_attn。
输出 results/2d_vs_1d.csv + figures/02_model/2d_vs_1d.png。
判定: 配对 ΔIC(2D-1D) 均值 + 配对 t; 纯多累计/夏普对照。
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

R2D = RESULTS_DIR / "runs_2d"
R1D = RESULTS_DIR / "runs_thesis"
MAP = {"cnn2d_cfc_ts_attn": "cnn_cfc_ts_attn", "cnn2d_lstm_attn": "cnn_lstm_attn"}


def load(fp):
    if not fp.exists():
        return None
    return json.load(open(fp, encoding="utf-8"))


def main():
    from scipy.stats import ttest_rel
    rows = []
    for m2, m1 in MAP.items():
        for code in ASSETS:
            for seed in (42, 7):
                r2 = load(R2D / f"{m2}__{code}__{seed}.json")
                r1 = load(R1D / f"{m1}__{code}__{seed}.json")
                if r2 is None or r1 is None:
                    continue
                ic2, ic1 = r2["metrics"]["ic"], r1["metrics"]["ic"]
                rows.append({
                    "model": m2, "base": m1, "code": code,
                    "name": ASSETS[code]["name"], "seed": seed,
                    "ic_2d": round(ic2, 4), "ic_1d": round(ic1, 4),
                    "d_ic": round(ic2 - ic1, 4),
                    "acc_2d": round(r2["metrics"]["dir_acc"], 3),
                    "acc_1d": round(r1["metrics"]["dir_acc"], 3),
                    "cum_lo_2d": round(r2["backtest"].get("cum_ret_lo", np.nan), 4),
                    "cum_lo_1d": round(r1["backtest"].get("cum_ret_lo", np.nan), 4),
                    "sharpe_lo_2d": round(r2["backtest"].get("sharpe_lo", np.nan), 3),
                    "sharpe_lo_1d": round(r1["backtest"].get("sharpe_lo", np.nan), 3),
                    "params_2d": r2["n_params"], "params_1d": r1["n_params"],
                    "time_2d": r2["train_time_s"], "time_1d": r1["train_time_s"],
                })
    d = pd.DataFrame(rows)
    if d.empty:
        print("无配对结果(训练未完成?)"); return
    d.to_csv(RESULTS_DIR / "2d_vs_1d.csv", index=False, encoding="utf-8-sig")

    print("== 2D 前端 vs 1D 基线(配对, 全资产×seed) ==")
    for m2, g in d.groupby("model"):
        dic = g["d_ic"].values
        t, p = ttest_rel(g["ic_2d"], g["ic_1d"])
        print(f"\n{m2}  (n={len(g)})")
        print(f"  IC 均值: 2D {g['ic_2d'].mean():+.4f} / 1D {g['ic_1d'].mean():+.4f}"
              f"  ΔIC {dic.mean():+.4f}  配对t={t:.2f} p={p:.3f}")
        print(f"  纯多累计均值: 2D {g['cum_lo_2d'].mean():+.3f} / 1D {g['cum_lo_1d'].mean():+.3f}"
              f"  夏普: 2D {g['sharpe_lo_2d'].mean():+.2f} / 1D {g['sharpe_lo_1d'].mean():+.2f}")
        print(f"  ΔIC>0 占比 {(dic > 0).mean():.2f}  训练时长 2D {g['time_2d'].mean():.0f}s / 1D {g['time_1d'].mean():.0f}s")
        print(g[["code", "name", "seed", "ic_1d", "ic_2d", "d_ic",
                 "cum_lo_1d", "cum_lo_2d"]].to_string(index=False))

    # 图: 逐资产 ΔIC(平均 across seed) + 汇总
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, (m2, g) in zip(axes, d.groupby("model")):
        ga = g.groupby("code")["d_ic"].mean().reindex(list(ASSETS))
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in ga.values]
        ax.bar(range(len(ga)), ga.values, color=colors)
        ax.set_xticks(range(len(ga)))
        ax.set_xticklabels([ASSETS[c]["name"] for c in ga.index], rotation=45, fontsize=8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{m2}\nΔIC(2D−1D) 均值 {g['d_ic'].mean():+.4f}")
        ax.set_ylabel("ΔIC"); ax.grid(alpha=0.3, axis="y")
    fig.suptitle("H3: 2D 前端 vs 1D 基线(窗口36, stride1, 特征聚类排序, 序列层不变)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "02_model" / "2d_vs_1d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved 2d_vs_1d.csv + 02_model/2d_vs_1d.png")


if __name__ == "__main__":
    main()