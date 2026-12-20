# -*- coding: utf-8 -*-
"""2D 模型训练路线图解: 架构流程(带张量形状/颜色分区/风险标注) + 1D vs 2D 前端对比。
输出 figures/02_model/2d_pipeline.png。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIG_DIR  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_DATA = "#dbe9f6"; C_PRE = "#e8eef5"; C_2D = "#ffe0b2"; C_SEQ = "#c8e6c9"
C_ATT = "#e1d5e7"; C_HEAD = "#f8cecc"; C_SIDE = "#fff9c4"; C_RISK = "#ffcdd2"


def box(ax, x, y, w, h, text, fc, fs=10, ec="#555", weight="normal"):
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                       boxstyle="round,pad=0.02,rounding_size=0.08",
                       fc=fc, ec=ec, lw=1.2)
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight=weight, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color="#444"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=16, lw=1.6, color=color))


fig, ax = plt.subplots(figsize=(16, 18))
ax.set_xlim(0, 16); ax.set_ylim(0, 18); ax.axis("off")
ax.text(8, 17.5, "2D 模型训练路线图解(单标的消融线)", ha="center", fontsize=18, weight="bold")
ax.text(8, 17.0, "窗口36 · 36基础特征 · stride1 · 仅train标准化 · 序列层/注意力/头与1D一致",
        ha="center", fontsize=11, color="#555")

# ---- 主流程(中左列 x=4.6) ----
cx = 4.6; w = 6.6; h = 0.92
steps = [
    (15.7, "① 原始日线 OHLCV\ndata/raw/{code}.csv(11资产)", C_DATA),
    (14.5, "② 特征工程:36 基础特征/天\n动量·均线·波动·RSI·MACD·量能·日内·ATR·日历", C_PRE),
    (13.3, "③ 滑窗 stride1 → (M, 36, 36)\nwalk-forward 70/15/15 + embargo", C_PRE),
    (12.1, "④ 标准化(仅train段 z-score)\n目标 = 次日对数收益 / 波动率(缩放)", C_PRE),
    (10.9, "⑤ 特征聚类排序(Pearson 层次聚类叶序)\n重排特征轴 → 造 2D 卷积 y 轴局部性", C_PRE),
    (9.7, "⑥ 视为单通道 2D 图像 → (B, 1, 36, 36)\n时间轴 × 特征轴", C_2D),
    (8.5, "⑦ Conv2D 前端 [32,64] 核(3,3)\nBN2d + GELU + Dropout → (B, 64, 36, 36)", C_2D),
    (7.3, "⑧ 特征轴平均池化(mean over F) → (B, 36, 64)\n[!] 抹平特征差异 = 信息稀释来源", C_RISK),
    (6.1, "⑨ 序列层 CfC-ts / LSTM(hidden64)\n沿时间建模 → (B, 36, 64)", C_SEQ),
    (4.9, "⑩ 时间注意力 additive(可选 none)\nscore=v^T·tanh(W h_t)→softmax→ctx=Σα_t·h_t → (B,64)", C_ATT),
    (3.7, "(11) MLP 头 →32→1 → (B,)\n去注意力时 ctx = h[:,-1](最后隐状态)", C_HEAD),
    (2.5, "(12) 输出:次日对数收益预测\n还原 (pred_s·y_std+y_mean)·波动率", C_HEAD),
]
for i, (y, txt, c) in enumerate(steps):
    box(ax, cx, y, w, h, txt, c, fs=9.5)
    if i < len(steps) - 1:
        arrow(ax, cx, y - h / 2, cx, steps[i + 1][0] + h / 2)

# ---- 右侧:训练协议 ----
rx = 12.0; rw = 6.4
box(ax, rx, 15.0, rw, 2.0,
    "训练协议(train_torch)\nAdamW lr5e-4 wd1e-5 · Huber δ1 · grad-clip5\n60ep + warmup5 + cosine + SWA(ep10起)\nbatch64 · seeds[42,7,2024] · CPU",
    C_SIDE, fs=9.5)
box(ax, rx, 12.7, rw, 1.7,
    "评估\nIC / RankIC / dir_acc + 回测(cc/oo)\n10bp/边 · long_only(主) / long_short(理想上限)",
    C_SIDE, fs=9.5)
box(ax, rx, 10.6, rw, 1.7,
    "实时与归档\nLIVE_LOG_DIR → results/live/(逐epoch)\nrun_2d.py → results/runs_2d/\nlive_server.py :8766 仪表盘",
    C_SIDE, fs=9.5)

# ---- 右侧:1D vs 2D 前端对比 ----
box(ax, rx, 8.0, rw, 2.6,
    "1D vs 2D 前端(唯一结构差异)\n\n1D:(B,36,36)→(B,36通道,36时间)\nConv1D 沿时间卷积,特征当通道 → (B,36,64)\n\n2D:(B,1,36,36) 图像\nConv2D 时间×特征联合 → 特征轴池化 → (B,36,64)",
    "#e0f2f1", fs=9.5)

# ---- 右侧:关键风险/结论 ----
box(ax, rx, 4.7, rw, 2.6,
    "关键诊断教训\n\n① 特征轴平均池化 → 稀释高波动个股信号\n   (H3:ETF +0.027 / 高波动股 -0.075)\n② 去注意力 + 2D → 动量回声退化\n   (510050:lag-1 corr 0.283 >> lag0 0.064)\n③ IC高 ≠ 可交易:查符号-幅度对齐 + 滞后峰值",
    C_RISK, fs=9.5)
box(ax, rx, 2.2, rw, 1.6,
    "当前地位\n1D 带注意力(CfC-ts)仍主口径\n2D 线总体不推荐,作消融对照保留",
    "#d7ccc8", fs=10, weight="bold")

# 连接线:主流程→右侧说明
arrow(ax, cx + w / 2, 8.5, rx - rw / 2, 8.0, color="#999")
arrow(ax, cx + w / 2, 4.9, rx - rw / 2, 4.7, color="#999")

fig.tight_layout()
out = FIG_DIR / "02_model" / "2d_pipeline.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved", out)