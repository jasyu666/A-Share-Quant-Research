# -*- coding: utf-8 -*-
"""H3 注意力消融: 2D 去注意力 vs 2D 带注意力(只开关注意力, 前端/序列层/特征排序一致)。
映射: cnn2d_cfc_ts_noattn->cnn2d_cfc_ts_attn; cnn2d_lstm_noattn->cnn2d_lstm_attn(均在 runs_2d)。
参考列: 1D 带注意力(runs_thesis)。ΔIC=noattn−attn>0 表示去注意力更好(注意力在稀释)。
输出 results/2d_noattn_vs_attn.csv + figures/02_model/2d_noattn_vs_attn.png。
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
MAP = {"cnn2d_cfc_ts_noattn": "cnn2d_cfc_ts_attn", "cnn2d_lstm_noattn": "cnn2d_lstm_attn"}
REF = {"cnn2d_cfc_ts_noattn": "cnn_cfc_ts_attn", "cnn2d_lstm_noattn": "cnn_lstm_attn"}
ETF = ["510300", "510050", "510500", "588000", "518880"]
HI = ["688981", "600276", "300059", "300750"]


def load(fp):
    return json.load(open(fp, encoding="utf-8")) if fp.exists() else None


def main():
    from scipy.stats import ttest_rel
    rows = []
    for mno, mat in MAP.items():
        for code in ASSETS:
            for seed in (42, 7):
                rno = load(R2D / f"{mno}__{code}__{seed}.json")
                rat = load(R2D / f"{mat}__{code}__{seed}.json")
                if rno is None or rat is None:
                    continue
                r1 = load(R1D / f"{REF[mno]}__{code}__{seed}.json")
                rows.append({
                    "model": mno, "code": code, "name": ASSETS[code]["name"], "seed": seed,
                    "type": "ETF" if code in ETF else "stock",
                    "ic_noattn": round(rno["metrics"]["ic"], 4),
                    "ic_attn": round(rat["metrics"]["ic"], 4),
                    "d_ic": round(rno["metrics"]["ic"] - rat["metrics"]["ic"], 4),
                    "ic_1d": round(r1["metrics"]["ic"], 4) if r1 else np.nan,
                    "cum_noattn": round(rno["backtest"].get("cum_ret_lo", np.nan), 4),
                    "cum_attn": round(rat["backtest"].get("cum_ret_lo", np.nan), 4),
                })
    d = pd.DataFrame(rows)
    if d.empty:
        print("无配对结果(训练未完成?)"); return
    d.to_csv(RESULTS_DIR / "2d_noattn_vs_attn.csv", index=False, encoding="utf-8-sig")
    print("== 2D 去注意力 vs 2D 带注意力(ΔIC=noattn−attn, >0=去注意力更好) ==")
    for mno, g in d.groupby("model"):
        t, p = ttest_rel(g["ic_noattn"], g["ic_attn"])
        print(f"\n{mno}  (n={len(g)})")
        print(f"  IC: noattn {g['ic_noattn'].mean():+.4f} / attn {g['ic_attn'].mean():+.4f}"
              f" / 1D {g['ic_1d'].mean():+.4f}  ΔIC {g['d_ic'].mean():+.4f} t={t:.2f} p={p:.3f}")
        print(f"  纯多: noattn {g['cum_noattn'].mean():+.3f} / attn {g['cum_attn'].mean():+.3f}"
              f"  ΔIC>0占比 {(g['d_ic'] > 0).mean():.2f}")
        print(g.groupby("type")["d_ic"].mean().round(4).to_string())
        print(f"  高波动信号股 ΔIC {g[g.code.isin(HI)]['d_ic'].mean():+.4f}")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, (mno, g) in zip(axes, d.groupby("model")):
        ga = g.groupby("code")["d_ic"].mean().reindex(list(ASSETS))
        ax.bar(range(len(ga)), ga.values,
               color=["#d62728" if v > 0 else "#1f77b4" for v in ga.values])
        ax.set_xticks(range(len(ga)))
        ax.set_xticklabels([ASSETS[c]["name"] for c in ga.index], rotation=45, fontsize=8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{mno}\nΔIC(去注意力−带注意力) 均值 {g['d_ic'].mean():+.4f}")
        ax.set_ylabel("ΔIC"); ax.grid(alpha=0.3, axis="y")
    fig.suptitle("H3 注意力消融: 2D 去注意力 vs 带注意力(>0=去注意力更好, 注意力在稀释)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "02_model" / "2d_noattn_vs_attn.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved 2d_noattn_vs_attn.csv + 02_model/2d_noattn_vs_attn.png")


if __name__ == "__main__":
    main()