# -*- coding: utf-8 -*-
"""MA5 分类信号策略收益对照: MA5模型方向(纯多) vs 朴素5日动量(纯多) vs 买入持有。
判定用收益/夏普/换手/回撤(而非正确率, 因 MA5 标签被已知动量主导)。
输出 results/ma5_strategy.csv + figures/05_csrc/ma5_strategy.png。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR, RAW_DIR, ASSETS  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
COST = 10 / 1e4
RUN = RESULTS_DIR / "runs_ma5cls"


def perf(pos, y):
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = pos * y - turn * COST
    nav = np.cumprod(1 + net)
    return {"cum": round(float(nav[-1] - 1), 4),
            "sharpe": round(float(net.mean() / (net.std() + 1e-9) * np.sqrt(252)), 2),
            "turn": round(float(turn.mean()), 3),
            "mdd": round(float((nav / np.maximum.accumulate(nav) - 1).min()), 3)}


def main():
    rows = []
    for model in ["cnn_cfc_ts_attn", "cnn_lstm_attn"]:
        for code in ASSETS:
            fp = RUN / f"ma5__{model}__{code}__42.json"
            if not fp.exists():
                continue
            r = json.load(open(fp, encoding="utf-8"))
            p = np.array(r["pred"]); y = np.array(r["y_test"]); ds = r["test_dates"]
            df = pd.read_csv(RAW_DIR / f"{code}.csv", parse_dates=["date"]).set_index("date")
            mom = (df["close"] > df["close"].shift(4)).astype(float)
            mpos = np.array([mom.get(pd.Timestamp(d), 0.0) for d in ds])
            pos = (p > 0).astype(float)
            rows.append({"model": model, "code": code,
                         **{f"MA5模型_{k}": v for k, v in perf(pos, y).items()},
                         **{f"动量_{k}": v for k, v in perf(mpos, y).items()},
                         **{f"BH_{k}": v for k, v in perf(np.ones(len(y)), y).items()}})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS_DIR / "ma5_strategy.csv", index=False, encoding="utf-8-sig")
    print("== MA5模型 vs 朴素动量 vs B&H (累计/夏普) ==")
    for model, g in d.groupby("model"):
        print(model)
        print(g[["code", "MA5模型_cum", "MA5模型_sharpe", "动量_cum", "动量_sharpe", "BH_cum"]].to_string(index=False))
        print("均值: MA5模型 %.3f/%.2f  动量 %.3f/%.2f  BH %.3f" % (
            g["MA5模型_cum"].mean(), g["MA5模型_sharpe"].mean(),
            g["动量_cum"].mean(), g["动量_sharpe"].mean(), g["BH_cum"].mean()))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, model in zip(axes, ["cnn_cfc_ts_attn", "cnn_lstm_attn"]):
        g = d[d["model"] == model]
        x = np.arange(len(g)); w = 0.27
        ax.bar(x - w, g["MA5模型_cum"], w, label="MA5模型", color="#d62728")
        ax.bar(x, g["动量_cum"], w, label="朴素5日动量", color="#1f77b4")
        ax.bar(x + w, g["BH_cum"], w, label="买入持有", color="#999")
        ax.set_xticks(x); ax.set_xticklabels(g["code"], rotation=45, fontsize=8)
        ax.axhline(0, color="k", lw=0.5); ax.set_title(model); ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y"); ax.set_ylabel("累计收益")
    fig.suptitle("MA5 分类信号策略 vs 朴素动量 vs B&H(纯多, 10bp, cc)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "05_csrc" / "ma5_strategy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved ma5_strategy.csv + ma5_strategy.png")


if __name__ == "__main__":
    main()
