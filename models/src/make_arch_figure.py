# -*- coding: utf-8 -*-
"""论文用架构框图: M1 / M2(-ts) / M3 三联图 -> figures/architecture.png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIG_DIR  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_IN = "#e8f0fe"; C_CNN = "#d7e8d4"; C_RNN = "#fde9d9"; C_Q = "#e4dfec"
C_ATTN = "#fff2cc"; C_HEAD = "#f8cecc"; C_OUT = "#d5e8f7"


def box(ax, x, y, w, h, text, fc, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec="#555", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, style="-|>", color="#333", ls="-", lw=1.2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=10, color=color, lw=lw, linestyle=ls))


def panel(ax, title, seq_kind):
    ax.set_xlim(0, 10); ax.set_ylim(0, 12.5); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
    W, X0 = 6.4, 1.8
    # 输入
    box(ax, X0, 11.2, W, 0.9, "输入窗口 X ∈ R$^{30×36}$\n(30交易日 × 36后视特征, z-score)", C_IN, 8.5)
    arrow(ax, 5, 11.2, 5, 10.75)
    # CNN
    box(ax, X0, 9.35, W, 1.35, "CNN 前端(局部形态)\nConv1d(36→32,k3)+BN+GELU+Drop\nConv1d(32→64,k3)+BN+GELU+Drop", C_CNN, 8.5)
    arrow(ax, 5, 9.35, 5, 8.9)
    ax.text(8.5, 9.1, "Z ∈ R$^{30×64}$", fontsize=7.5, color="#666")
    # 序列层
    if seq_kind == "lstm":
        box(ax, X0, 7.3, W, 1.55, "LSTM(64→64, 1层)\n门控: i,f,o + 细胞态 c_t\n(固定步长, Δt 不可见)", C_RNN, 8.5)
    elif seq_kind == "cfc":
        box(ax, X0, 7.3, W, 1.55, "CfC 液态层(hidden 64)\nz=LeCunTanh(W_b[I_t;y$_{t-1}$])\ng,h=tanh(W$_{1,2}$z); gate=σ(W_a z·Δt+W_c z)\ny$_t$=g(1−gate)+gate·h", C_RNN, 8.0)
    arrow(ax, 5, 7.3, 5, 6.85)
    ax.text(8.5, 7.05, "H ∈ R$^{30×64}$", fontsize=7.5, color="#666")
    # 注意力
    box(ax, X0, 5.35, W, 1.45, "加性时间注意力\nscore$_t$=v$^T$tanh(Wh$_t$); α=softmax(score)\nctx=Σ α$_t$ h$_t$  (α 可视化为解释)", C_ATTN, 8.5)
    arrow(ax, 5, 5.35, 5, 4.9)
    ax.text(8.5, 5.1, "ctx ∈ R$^{64}$", fontsize=7.5, color="#666")
    return X0, W


def head_mlp(ax, X0, W, y=3.4, h=1.4):
    box(ax, X0, y, W, h, "MLP 预测头\nLinear(64→32)+GELU+Drop(0.2)\nLinear(32→1)", C_HEAD, 8.5)
    arrow(ax, 5, y, 5, y - 0.45)
    box(ax, X0, y - 1.35, W, 0.8, "ŷ: 波动率缩放次日对数收益\n(Huber δ=1; SWA ep10–59)", C_OUT, 8.0)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 8.2))

    # --- M1 ---
    ax = axes[0]
    X0, W = panel(ax, "M1: CNN-LSTM-Attention", "lstm")
    head_mlp(ax, X0, W)
    ax.text(5, 0.55, "参数量 ≈ 49.5k", ha="center", fontsize=8.5, color="#444")

    # --- M2-ts ---
    ax = axes[1]
    X0, W = panel(ax, "M2 / M2-ts: CNN-CfC-Attention", "cfc")
    head_mlp(ax, X0, W)
    # Δt 输入箭头(M2-ts)
    arrow(ax, 0.45, 8.1, X0 - 0.05, 8.1, color="#b45f06", lw=1.6)
    ax.text(0.35, 8.55, "Δt$_t$=日历间隔\n{1,2,3,4,9}天\n(M2: Δt≡1)", fontsize=7.5,
            color="#b45f06", ha="left", va="bottom")
    ax.text(5, 0.55, "参数量 ≈ 65.8k(M2-ts 相同, 仅 Δt 输入不同)", ha="center",
            fontsize=8.5, color="#444")

    # --- M3 ---
    ax = axes[2]
    X0, W = panel(ax, "M3: CNN-CfC-量子头(混合量子-经典)", "cfc")
    box(ax, X0, 3.1, W, 2.3, "VQC 变分量子电路头(4比特)\nθ=π·tanh(W$_{enc}$ctx)  角度编码 RY(θ)\n2层: RY(w)RZ(w) + CNOT环(q→q+1)\n观测 <Z$_q$>, q=1..4 → Linear(4→1)", C_Q, 8.0)
    arrow(ax, 5, 3.1, 5, 2.65)
    box(ax, X0, 1.85, W, 0.8, "ŷ(同左, Huber+SWA)\n纯torch态矢量模拟≡PennyLane(1.4e-7)", C_OUT, 8.0)
    ax.text(5, 0.55, "量子参数 281(经典头 1/8); 经典模拟 2$^4$=16 维", ha="center",
            fontsize=8.5, color="#444")

    fig.suptitle("模型架构总览: 三模型共享 CNN 前端与加性注意力, 差异仅在序列层(LSTM↔CfC)与预测头(MLP↔VQC)",
                 fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = FIG_DIR / "02_model" / "architecture.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
