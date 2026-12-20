# -*- coding: utf-8 -*-
"""结果可视化: 注意力热图、回测净值、跨模型对比条形图。

用法: python figures.py [--models m1 m2 ...] [--codes ...]
依赖 results/runs/*.json 与 results/summary_by_run.csv
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR, ASSETS, SEQ_LEN  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RUN_DIR = RESULTS_DIR / "runs"


def _load(model, code, seed):
    p = RUN_DIR / f"{model}__{code}__{seed}.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def plot_backtest(model, code, seed=42):
    r = _load(model, code, seed)
    if r is None:
        return
    pred, y = np.array(r["pred_test"]), np.array(r["y_test"])
    pos = np.sign(pred)  # pred[t] 与 y[t]=ln(c_{t+1}/c_t) 已对齐, 不再滞后
    net = pos * y - np.abs(np.diff(np.concatenate([[0], pos]))) * 10 / 1e4
    nav_m = np.cumprod(1 + net)
    nav_b = np.cumprod(1 + y)
    name = ASSETS.get(code, {}).get("name", code)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1, 1]})
    axes[0].plot(nav_m, label=f"{model} 多空策略", lw=1.3)
    axes[0].plot(nav_b, label="买入持有", lw=1.1, alpha=0.8)
    axes[0].set_title(f"{name}({code}) 测试段净值 | {model} seed{seed}")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    dd = nav_m / np.maximum.accumulate(nav_m) - 1
    axes[1].fill_between(range(len(dd)), dd, 0, alpha=0.4, color="crimson")
    axes[1].set_ylabel("回撤"); axes[1].grid(alpha=0.3)

    w = 30
    axes[2].plot(pd.Series(pred).rolling(w).mean(), label=f"预测(30日均)", lw=1.0)
    axes[2].plot(pd.Series(y).rolling(w).mean(), label="实际(30日均)", lw=1.0, alpha=0.8)
    axes[2].axhline(0, color="k", lw=0.6)
    axes[2].legend(); axes[2].grid(alpha=0.3); axes[2].set_ylabel("对数收益")
    fig.tight_layout()
    out = FIG_DIR / "01_phase1" / f"backtest_{model}_{code}.png"
    fig.savefig(out, dpi=130); plt.close(fig)
    return out


def plot_attention(model, code, seed=42):
    r = _load(model, code, seed)
    if r is None or not r.get("attn_mean"):
        return
    a = np.array(r["attn_mean"])          # (T,) 测试段平均注意力
    name = ASSETS.get(code, {}).get("name", code)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(range(-len(a) + 1, 1), a, color="steelblue")
    ax.set_xlabel("相对当前日的滞后(交易日)")
    ax.set_ylabel("平均注意力权重")
    ax.set_title(f"{model} @ {name}({code}) 注意力时间分布")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = FIG_DIR / "01_phase1" / f"attention_{model}_{code}.png"
    fig.savefig(out, dpi=130); plt.close(fig)
    return out


def plot_model_bars(models, metric="m_dir_acc__mean"):
    df = pd.read_csv(RESULTS_DIR / "summary_by_run.csv")
    df = df[df["model"].isin(models)] if models else df
    col = metric.replace("__mean", "")        # run级CSV列名无 __mean 后缀
    g = df.groupby(["model", "name"])[col].mean().reset_index()
    piv = g.pivot(index="name", columns="model", values=col)
    fig, ax = plt.subplots(figsize=(max(8, len(piv.columns) * 2.4), 4.5))
    piv.plot(kind="bar", ax=ax, width=0.8)
    ax.set_title(metric)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    out = FIG_DIR / "01_phase1" / f"compare_{metric.replace('__', '_')}.png"
    fig.savefig(out, dpi=130); plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--codes", nargs="+", default=list(ASSETS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    models = a.models or sorted({p.name.split("__")[0] for p in RUN_DIR.glob("*.json")})
    for m in models:
        for c in a.codes:
            f1 = plot_backtest(m, c, a.seed)
            f2 = plot_attention(m, c, a.seed)
            if f1: print("saved", f1)
            if f2: print("saved", f2)
    for metric in ("m_dir_acc__mean", "m_ic__mean", "bt_sharpe__mean", "m_rmse__mean"):
        f = plot_model_bars(models, metric)
        if f: print("saved", f)
