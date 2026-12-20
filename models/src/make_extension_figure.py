# -*- coding: utf-8 -*-
"""扩展阶段图形摘要: 关键配对效应森林图(ΔIC ± 95%CI) -> figures/extension_forest.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

a1 = json.load(open(RESULTS_DIR / "analysis.json", encoding="utf-8"))
ap = json.load(open(RESULTS_DIR / "pool_analysis.json", encoding="utf-8"))
am = json.load(open(RESULTS_DIR / "m4_analysis.json", encoding="utf-8"))


def get(d, k, dk="d_ic_mean", sk="d_ic_se"):
    p = d["paired"][k]
    mean = p.get("d_ic_mean", p.get("d_ic"))
    se = p.get("d_ic_se", p.get("se"))
    return mean, se, p.get("t", p.get("d_ic_t"))


# (标签, ΔIC, SE, 来源说明)
b_ext = ap["ext_pair"]["cnn_cfc_attn"]
rows = [
    ("Phase1: M2(CfC) − M1(LSTM)", *get(a1, "cnn_lstm_attn_vs_cnn_cfc_attn")[:2], "单标的11资产"),
    ("PhaseA: M2 − M1(池化)", *get(ap, "M2_vs_M1")[:2], "6板块25股"),
    ("PhaseA: M2-ts − M1(池化)", *get(ap, "M2ts_vs_M1")[:2], "日历Δt"),
    ("PhaseA: LSTM去注意力 − 有", *get(ap, "LSTM_noattn_minus_attn")[:2], "注意力消融"),
    ("PhaseB: CfC 加因子 − 无因子", b_ext["d_ic_mean"], b_ext["d_ic_se"], "非市场因子静态"),
    ("PhaseC: M4双流 − 单流M2-ts", *get(am, "m4cfc_vs_singleA")[:2], "连续时间融合"),
    ("PhaseC: M4-CfC − M4-LSTM", *get(am, "m4cfc_vs_m4lstm")[:2], "融合vs前向填充"),
    ("PhaseC: M4-CfC − nodt消融", *get(am, "m4cfc_vs_nodt")[:2], "因子Δt机制"),
]
# Phase1 的 key 方向是 lstm−cfc, 需翻转为 cfc−lstm
rows[0] = ("Phase1: M2(CfC) − M1(LSTM)", -rows[0][1], rows[0][2], rows[0][3])

labels = [r[0] for r in rows]
means = np.array([r[1] for r in rows])
ses = np.array([r[2] for r in rows])
y = np.arange(len(rows))[::-1]

fig, ax = plt.subplots(figsize=(11, 6))
colors = ["#2ca02c" if m > 0 else "#d62728" for m in means]
ax.errorbar(means, y, xerr=1.96 * ses, fmt="none", ecolor="#888", elinewidth=1.5, capsize=3)
ax.scatter(means, y, c=colors, s=70, zorder=3)
ax.axvline(0, color="k", lw=0.8, ls="--")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel("配对 ΔIC(前者 − 后者),误差棒 = 95% CI", fontsize=10)
ax.set_title("四层递进结论: CfC优于LSTM(绿/显著) → 池化有益 → 非市场因子无益/有害(红)",
             fontsize=11, fontweight="bold")
for yi, m, se in zip(y, means, ses):
    ax.text(m + 1.96 * se + 0.002, yi, f"{m:+.3f}", va="center", fontsize=8, color="#333")
ax.grid(alpha=0.3, axis="x")
ax.set_xlim(means.min() - 1.96 * ses.max() - 0.01, means.max() + 1.96 * ses.max() + 0.02)
fig.tight_layout()
out = FIG_DIR / "04_window" / "extension_forest.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
