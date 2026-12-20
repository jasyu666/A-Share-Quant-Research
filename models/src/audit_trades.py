# -*- coding: utf-8 -*-
"""换手-阈值曲线 + 逐笔交易审计(纯多口径), 排查不合理交易。
- 阈值扫描: qhi 网格(qlo=qhi-0.3), 画 换手/累计/Sharpe vs qhi(分组+全体);
- 逐笔交易: 集成预测→hysteresis_lo 单一0/1仓位, 切出多头段, 统计持仓天数/毛盈亏/成本/净盈亏,
  标记: 1日持仓(噪声翻转)、净亏、边际信号(|pred|刚过τ);
- 校验: 阈值因果(仅用t之前)、对齐(pos[t]作用于y[t]=t→t+1)。
输出 results/turnover_threshold.csv, trade_audit_stats.csv, trade_audit_{code}.csv
     figures/05_csrc/turnover_threshold.png, trade_audit_{code}.png。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402
from tau_sweep import hysteresis_causal, hysteresis_lo  # noqa: E402
from expanded_common import load_members  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
COST = 10 / 1e4
RUN = RESULTS_DIR / "runs_expanded"
FOCUS = ["600197", "300750", "600519"]


def ensemble(runs):
    """{code: (dates, mean_pred, y)} 跨seed平均预测(单一可执行策略基础)。"""
    pa, ya = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for r in runs:
        for c, v in r["per_stock"].items():
            for d, p, y in zip(v["dates"], v["pred"], v["y"]):
                pa[c][d].append(p); ya[c][d].append(y)
    out = {}
    for c in pa:
        ds = sorted(pa[c])
        out[c] = (ds, np.array([np.mean(pa[c][d]) for d in ds]),
                  np.array([np.mean(ya[c][d]) for d in ds]))
    return out


def trades_of(ds, mp, y, qhi, qlo):
    pos = hysteresis_lo(mp, qhi, qlo)
    ap = np.abs(mp)
    tr = []
    i = 0
    while i < len(pos):
        if pos[i] > 0:
            j = i
            while j + 1 < len(pos) and pos[j + 1] > 0:
                j += 1
            gross = float(np.prod(1 + y[i:j + 1]) - 1)
            cost = 2 * COST
            tau = np.quantile(ap[:i], qhi) if i > 0 else 0.0
            tr.append({"entry": ds[i], "exit": ds[j], "hold": j - i + 1,
                       "gross": round(gross, 4), "cost": cost,
                       "net": round(gross - cost, 4),
                       "margin": round(float(ap[i] / (tau + 1e-9)), 2)})
            i = j + 1
        else:
            i += 1
    return pos, tr


def main():
    members = load_members()
    runs = [json.load(open(p, encoding="utf-8")) for p in RUN.glob("match__*.json")]
    # ---- 阈值扫描: 换手/累计/Sharpe vs qhi (分组+全体) ----
    rows = []
    curves = defaultdict(list)
    for qhi in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        qlo = max(qhi - 0.3, 0.1)
        allnet = defaultdict(list)
        for t in members:
            for g in ("inv", "csrc"):
                rs = [r for r in runs if r["theme"] == t and r["grouping"] == g]
                ens = ensemble(rs)
                daily, turns = defaultdict(list), []
                for c, (ds, mp, y) in ens.items():
                    pos = hysteresis_lo(mp, qhi, qlo)
                    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
                    net = pos * y - turn * COST
                    turns.append(turn.mean())
                    for d, n in zip(ds, net):
                        daily[d].append(n); allnet[d].append(n)
                ds = sorted(daily)
                s = np.array([np.mean(daily[d]) for d in ds])
                nav = np.cumprod(1 + s)
                rows.append({"qhi": qhi, "主题": t, "分组": g,
                             "换手": round(float(np.mean(turns)), 4),
                             "累计": round(float(nav[-1] - 1), 4),
                             "Sharpe": round(float(s.mean() / (s.std() + 1e-9) * np.sqrt(252)), 2)})
        ds = sorted(allnet)
        s = np.array([np.mean(allnet[d]) for d in ds])
        nav = np.cumprod(1 + s)
        curves["all"].append((qhi, float(np.mean([r["换手"] for r in rows if r["qhi"] == qhi])),
                              float(nav[-1] - 1),
                              float(s.mean() / (s.std() + 1e-9) * np.sqrt(252))))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "turnover_threshold.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, key, lab in [(axes[0], 1, "换手"), (axes[1], 2, "累计"), (axes[2], 3, "Sharpe")]:
        for t in members:
            for g, col, ls in [("inv", "#d62728", "-"), ("csrc", "#1f77b4", "--")]:
                sub = df[(df["主题"] == t) & (df["分组"] == g)]
                ax.plot(sub["qhi"], sub[lab], ls, color=col, lw=1.0, alpha=0.7,
                        label=f"{t}{'投' if g == 'inv' else '国'}")
        ax.set_xlabel("qhi (阈值分位)"); ax.set_title(lab + " vs 阈值(纯多)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle("换手-阈值曲线: 阈值↑→换手↓, 收益/Sharpe 权衡(纯多0/+1)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "05_csrc" / "turnover_threshold.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 逐笔审计(全局阈值0.8/0.5) + 聚焦股 ----
    stats = []
    for t in members:
        for g in ("inv", "csrc"):
            rs = [r for r in runs if r["theme"] == t and r["grouping"] == g]
            ens = ensemble(rs)
            ntr = nh1 = nloss = 0
            holds, nets = [], []
            for c, (ds, mp, y) in ens.items():
                _, tr = trades_of(ds, mp, y, 0.8, 0.5)
                for x in tr:
                    ntr += 1; holds.append(x["hold"]); nets.append(x["net"])
                    nh1 += x["hold"] == 1; nloss += x["net"] < 0
                if c in FOCUS and g == "inv":
                    pd.DataFrame(tr).to_csv(RESULTS_DIR / f"trade_audit_{c}.csv",
                                            index=False, encoding="utf-8-sig")
                    pos, _ = trades_of(ds, mp, y, 0.8, 0.5)
                    fig, ax = plt.subplots(2, 1, figsize=(13, 6),
                                           gridspec_kw={"height_ratios": [3, 1]})
                    nav = np.cumprod(1 + (pos * y - np.abs(np.diff(np.concatenate([[0.], pos]))) * COST))
                    ax[0].plot(ds, nav, color="#d62728", lw=1.4, label="纯多净值")
                    ax[0].plot(ds, np.cumprod(1 + y), color="#999", lw=1, ls="--", label="B&H")
                    for x in tr:
                        col = "#27ae60" if x["net"] >= 0 else "#c0392b"
                        ax[0].axvspan(x["entry"], x["exit"], color=col, alpha=0.10)
                    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
                    ax[0].set_title(f"{c} 逐笔多头段(绿=盈/红=亏) 1日持仓={sum(x['hold']==1 for x in tr)}")
                    ax[1].hist(holds, bins=range(1, max(holds) + 2), color="#8e44ad")
                    ax[1].set_xlabel("持仓天数"); ax[1].set_ylabel("笔数"); ax[1].grid(alpha=0.3)
                    fig.tight_layout()
                    fig.savefig(FIG_DIR / "05_csrc" / f"trade_audit_{c}.png",
                                dpi=150, bbox_inches="tight")
                    plt.close(fig)
            stats.append({"主题": t, "分组": g, "笔数": ntr,
                          "1日持仓占比": round(nh1 / max(ntr, 1), 3),
                          "净亏占比": round(nloss / max(ntr, 1), 3),
                          "平均持仓": round(float(np.mean(holds)), 1) if holds else 0,
                          "平均净盈亏": round(float(np.mean(nets)), 4) if nets else 0})
    sdf = pd.DataFrame(stats)
    sdf.to_csv(RESULTS_DIR / "trade_audit_stats.csv", index=False, encoding="utf-8-sig")
    print("== 交易审计(纯多, 全局0.8/0.5) ==")
    print(sdf.to_string(index=False))
    print("saved turnover_threshold.csv/png, trade_audit_stats.csv, trade_audit_{600197,300750,600519}.csv/png")


if __name__ == "__main__":
    main()
