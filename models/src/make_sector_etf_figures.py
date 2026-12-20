# -*- coding: utf-8 -*-
"""分板块池化 + ETF 训练收益率曲线图。
sector_equity.png: 6板块, M2-ts vs M1 vs 买入持有(成分股等权, 滞回执行)。
etf_equity.png: 5 ETF, M2-ts vs 买入持有。
"""
import json
import glob
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR, SECTOR_UNIVERSE, TRAIN  # noqa: E402
from tau_sweep import hysteresis_causal  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
COST = 10 / 1e4
RULE = lambda pr: hysteresis_causal(pr, 0.8, 0.5)


def daily_net(pred, y):
    pos = RULE(np.asarray(pred))
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return pos * np.asarray(y) - turn * COST


def aggregate(runs, per_stock=True):
    daily = defaultdict(list); bh = defaultdict(list)
    for r in runs:
        items = r["per_stock"].values() if per_stock else [r]
        for v in items:
            pred = v.get("pred", v.get("pred_test"))
            y = v.get("y", v.get("y_test"))
            dates = v.get("dates", v.get("test_dates"))
            net = daily_net(pred, y)
            for d, n, yy in zip(dates, net, y):
                daily[d].append(n); bh[d].append(yy)
    ds = sorted(daily)
    s = np.array([np.mean(daily[d]) for d in ds])
    b = np.array([np.mean(bh[d]) for d in ds])
    return ds, np.cumprod(1 + s), np.cumprod(1 + b)


def load_pool(sector, model):
    return [json.load(open(p, encoding="utf-8"))
            for p in glob.glob(str(RESULTS_DIR / "runs_pool" / f"{model}__{sector}__*.json"))
            if json.load(open(p, encoding="utf-8")).get("use_linkage", True)
            and not json.load(open(p, encoding="utf-8")).get("use_external")]


def sector_fig():
    sectors = list(SECTOR_UNIVERSE)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    finals = []
    for ax, sec in zip(axes.flat, sectors):
        ts = aggregate(load_pool(sec, "cnn_cfc_ts_attn"))
        m1 = aggregate(load_pool(sec, "cnn_lstm_attn"))
        ax.plot(ts[0], ts[1], label="M2-ts CfC(Δt)", color="#d62728", lw=1.4)
        ax.plot(m1[0], m1[1], label="M1 LSTM", color="#1f77b4", lw=1.1, alpha=0.8)
        ax.plot(ts[0], ts[2], label="买入持有", color="#888", lw=1.0, ls="--")
        ax.axhline(1.0, color="k", lw=0.5)
        ax.set_title(f"{sec}板块", fontsize=11, fontweight="bold")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        finals.append((sec, ts[1][-1] - 1, m1[1][-1] - 1, ts[2][-1] - 1))
    fig.suptitle("分板块池化训练收益率曲线(成分股等权, 滞回执行, 10bp成本)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "03_pool" / "sector_equity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("== 板块累计收益 (M2-ts / M1 / B&H) ==")
    for sec, a, b, c in finals:
        print(f"  {sec}: {a:+.1%} / {b:+.1%} / {c:+.1%}")
    print("saved sector_equity.png")


def etf_fig():
    etfs = {"510300": "沪深300ETF", "510050": "上证50ETF", "510500": "中证500ETF",
            "588000": "科创50ETF", "518880": "黄金ETF"}
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    finals = []
    for ax, (code, name) in zip(axes.flat, etfs.items()):
        runs = [json.load(open(p, encoding="utf-8"))
                for p in glob.glob(str(RESULTS_DIR / "runs_thesis" / f"cnn_cfc_ts_attn__{code}__*.json"))]
        ds, nav_s, nav_b = aggregate(runs, per_stock=False)
        ax.plot(ds, nav_s, label="M2-ts CfC(Δt)", color="#d62728", lw=1.4)
        ax.plot(ds, nav_b, label="买入持有", color="#888", lw=1.0, ls="--")
        ax.axhline(1.0, color="k", lw=0.5)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        finals.append((name, nav_s[-1] - 1, nav_b[-1] - 1))
    axes.flat[5].axis("off")
    txt = "ETF 累计收益\n" + "\n".join(f"{n}: {s:+.1%} (B&H {b:+.1%})" for n, s, b in finals)
    axes.flat[5].text(0.1, 0.5, txt, fontsize=11, va="center", family="monospace")
    fig.suptitle("ETF 训练收益率曲线(窗口36, M2-ts CfC, 滞回执行, 10bp成本)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "03_pool" / "etf_equity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\n== ETF 累计收益 (M2-ts / B&H) ==")
    for n, s, b in finals:
        print(f"  {n}: {s:+.1%} / {b:+.1%}")
    print("saved etf_equity.png")


if __name__ == "__main__":
    sector_fig()
    etf_fig()
