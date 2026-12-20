# -*- coding: utf-8 -*-
"""Phase E 窗口扫描图: IC/训练时间/近期注意力占比 vs 窗口 (CfC vs LSTM)。"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR, ASSETS  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SWEEP_DIR = RESULTS_DIR / "runs_sweep"
COLORS = {"cnn_cfc_attn": "#d62728", "cnn_lstm_attn": "#1f77b4"}
LABEL = {"cnn_cfc_attn": "CfC (M2)", "cnn_lstm_attn": "LSTM (M1)"}


def main():
    runs = [json.load(open(p, encoding="utf-8")) for p in sorted(SWEEP_DIR.glob("*.json"))]
    if not runs:
        print("no runs")
        return
    models = sorted({r["model"] for r in runs})
    windows = sorted({r["window"] for r in runs})

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (a) IC vs window
    ax = axes[0, 0]
    for m in models:
        ys = [np.mean([r["ic"] for r in runs if r["model"] == m and r["window"] == w]) for w in windows]
        es = [np.std([r["ic"] for r in runs if r["model"] == m and r["window"] == w]) for w in windows]
        ax.errorbar(windows, ys, yerr=es, marker="o", label=LABEL[m], color=COLORS[m], capsize=3)
    ax.set_xlabel("窗口长度(交易日)"); ax.set_ylabel("测试 IC")
    ax.set_title("(a) 预测力 vs 窗口 — 找甜区"); ax.legend(); ax.grid(alpha=0.3)

    # (b) train time vs window
    ax = axes[0, 1]
    for m in models:
        ys = [np.mean([r["train_time_s"] for r in runs if r["model"] == m and r["window"] == w]) for w in windows]
        ax.plot(windows, ys, marker="s", label=LABEL[m], color=COLORS[m])
    ax.set_xlabel("窗口长度(交易日)"); ax.set_ylabel("训练时间 (s)")
    ax.set_title("(b) 训练开销 vs 窗口"); ax.legend(); ax.grid(alpha=0.3)

    # (c) recent5 attention vs window (dilution)
    ax = axes[1, 0]
    for m in models:
        ys = [np.mean([r["recent5_attn"] for r in runs if r["model"] == m and r["window"] == w
                       and r["recent5_attn"] is not None]) for w in windows]
        ax.plot(windows, ys, marker="^", label=LABEL[m], color=COLORS[m])
    ax.set_xlabel("窗口长度(交易日)"); ax.set_ylabel("最近5天注意力占比")
    ax.set_title("(c) 短期信号稀释检验 (下降=稀释)"); ax.legend(); ax.grid(alpha=0.3)

    # (d) per-asset IC vs window (CfC)
    ax = axes[1, 1]
    codes = sorted({r["code"] for r in runs})
    for code in codes:
        ys = [np.mean([r["ic"] for r in runs if r["model"] == "cnn_cfc_attn"
                       and r["code"] == code and r["window"] == w]) for w in windows]
        ax.plot(windows, ys, marker="o", label=ASSETS.get(code, {}).get("name", code))
    ax.set_xlabel("窗口长度(交易日)"); ax.set_ylabel("测试 IC")
    ax.set_title("(d) CfC 分资产 IC vs 窗口"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle("窗口扫描: 预测力甜区 / 训练开销 / 短期稀释 / 资产依赖", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = FIG_DIR / "04_window" / "window_sweep.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
