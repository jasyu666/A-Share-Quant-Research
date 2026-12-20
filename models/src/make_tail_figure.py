# -*- coding: utf-8 -*-
"""尾部风险图: 崩盘漏判率/崩盘准确率 vs 窗口 (CfC vs LSTM)。"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

a = json.load(open(RESULTS_DIR / "tail_sweep_analysis.json", encoding="utf-8"))
COLORS = {"cnn_cfc_attn": "#d62728", "cnn_lstm_attn": "#1f77b4"}
LABEL = {"cnn_cfc_attn": "CfC (M2)", "cnn_lstm_attn": "LSTM (M1)"}

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, key, title in [(axes[0], "crash_miss", "崩盘日漏判率 (越低越好)"),
                       (axes[1], "crash_acc", "崩盘日方向准确率 (越高越好)")]:
    for m in ["cnn_cfc_attn", "cnn_lstm_attn"]:
        ws = sorted(int(w) for w in a[m])
        ys = [a[m][str(w)][key] for w in ws]
        ax.plot(ws, ys, marker="o", label=LABEL[m], color=COLORS[m])
    ax.set_xlabel("窗口长度(交易日)"); ax.set_title(title)
    ax.legend(); ax.grid(alpha=0.3)
axes[0].axvspan(36, 60, alpha=0.12, color="green")
axes[0].text(48, axes[0].get_ylim()[1] * 0.95, "CfC 尾部安全区", ha="center", fontsize=9, color="green")
fig.suptitle("尾部风险 vs 窗口: CfC 崩盘识别呈 U 形(甜区 W36–60), LSTM 随窗口单调改善",
             fontsize=12, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = FIG_DIR / "04_window" / "tail_risk_window.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
