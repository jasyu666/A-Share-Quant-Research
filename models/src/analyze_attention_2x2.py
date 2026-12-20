# -*- coding: utf-8 -*-
"""注意力 × 前端 2×2 消融: 前端{1D,2D} × 注意力{有,无} × 序列层{CfC-ts,LSTM}。
1D 在 runs_thesis(原特征序), 2D 在 runs_2d(聚类序)。窗口36, 双seed。
回答: 注意力对 1D/2D 各是助是损; 2D 优势是否只在去注意力时成立。
输出 results/attention_2x2.csv + figures/02_model/attention_2x2.png。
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
R1 = RESULTS_DIR / "runs_thesis"
R2 = RESULTS_DIR / "runs_2d"
ETF = ["510300", "510050", "510500", "588000", "518880"]
HI = ["688981", "600276", "300059", "300750"]
CELLS = {  # (seq, frontend, attn) -> (dir, model)
    ("cfc", "1d", "attn"): (R1, "cnn_cfc_ts_attn"),
    ("cfc", "1d", "noattn"): (R1, "cnn_cfc_ts_noattn"),
    ("cfc", "2d", "attn"): (R2, "cnn2d_cfc_ts_attn"),
    ("cfc", "2d", "noattn"): (R2, "cnn2d_cfc_ts_noattn"),
    ("lstm", "1d", "attn"): (R1, "cnn_lstm_attn"),
    ("lstm", "1d", "noattn"): (R1, "cnn_lstm_noattn"),
    ("lstm", "2d", "attn"): (R2, "cnn2d_lstm_attn"),
    ("lstm", "2d", "noattn"): (R2, "cnn2d_lstm_noattn"),
}


def main():
    from scipy.stats import ttest_rel
    rows = []
    for (seq, fe, at), (src, m) in CELLS.items():
        for code in ASSETS:
            for seed in (42, 7):
                fp = src / f"{m}__{code}__{seed}.json"
                if not fp.exists():
                    continue
                r = json.load(open(fp, encoding="utf-8"))
                rows.append({"seq": seq, "frontend": fe, "attn": at, "code": code,
                             "seed": seed, "type": "ETF" if code in ETF else "stock",
                             "ic": r["metrics"]["ic"],
                             "cum_lo": r["backtest"].get("cum_ret_lo", np.nan)})
    d = pd.DataFrame(rows)
    if d.empty:
        print("无数据"); return
    d.to_csv(RESULTS_DIR / "attention_2x2.csv", index=False, encoding="utf-8-sig")
    for seq in ("cfc", "lstm"):
        g = d[d.seq == seq]
        print(f"\n===== {seq.upper()} =====")
        piv = g.pivot_table(index="frontend", columns="attn", values="ic", aggfunc="mean")
        print("IC 均值 2×2(行=前端, 列=注意力):\n", piv.round(4).to_string())
        for fe in ("1d", "2d"):
            a = g[(g.frontend == fe) & (g.attn == "attn")].set_index(["code", "seed"])["ic"]
            n = g[(g.frontend == fe) & (g.attn == "noattn")].set_index(["code", "seed"])["ic"]
            j = pd.concat([a, n], axis=1, keys=["attn", "noattn"]).dropna()
            if len(j) < 3:
                print(f"  {fe}: 配对不足({len(j)})"); continue
            dic = j["noattn"] - j["attn"]
            t, p = ttest_rel(j["noattn"], j["attn"])
            print(f"  {fe} 注意力效应 ΔIC(去−带)={dic.mean():+.4f} t={t:.2f} p={p:.3f} "
                  f"去更好占比{(dic > 0).mean():.2f} (n={len(j)})")
        # 前端效应(分注意力)
        for at in ("attn", "noattn"):
            a = g[(g.frontend == "1d") & (g.attn == at)].set_index(["code", "seed"])["ic"]
            b = g[(g.frontend == "2d") & (g.attn == at)].set_index(["code", "seed"])["ic"]
            j = pd.concat([a, b], axis=1, keys=["1d", "2d"]).dropna()
            if len(j) >= 3:
                print(f"  [{at}] 前端效应 ΔIC(2D−1D)={(j['2d'] - j['1d']).mean():+.4f} (n={len(j)})")
    # 图: 每序列层 2×2 IC 柱状
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, seq in zip(axes, ("cfc", "lstm")):
        g = d[d.seq == seq]
        piv = g.pivot_table(index="frontend", columns="attn", values="ic", aggfunc="mean")
        x = np.arange(len(piv.index)); w = 0.35
        ax.bar(x - w / 2, piv.get("attn", pd.Series(0, index=piv.index)), w, label="带注意力", color="#1f77b4")
        ax.bar(x + w / 2, piv.get("noattn", pd.Series(0, index=piv.index)), w, label="去注意力", color="#d62728")
        ax.set_xticks(x); ax.set_xticklabels([f"{fe.upper()}" for fe in piv.index])
        ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("IC 均值"); ax.legend()
        ax.set_title(f"{seq.upper()}: 前端×注意力"); ax.grid(alpha=0.3, axis="y")
    fig.suptitle("注意力×前端 2×2(IC均值, 窗口36)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "02_model" / "attention_2x2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved attention_2x2.csv + 02_model/attention_2x2.png")


if __name__ == "__main__":
    main()