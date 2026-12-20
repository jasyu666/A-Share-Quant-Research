# -*- coding: utf-8 -*-
"""实验: 反向(两seed分歧)信号=横盘, 不買不賣。
C0 纯共识: 两seed同向才持仓, 分歧=0;
C1 共识+绝对带0.5%; C2 共识+滚动分位; R 单策略反向即归0(不反手);
对照: 滚动分位(现默认)/绝对带0.5%。分组+688256。输出 consensus.csv + consensus_688256.png。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402
from tau_sweep import hysteresis_lo, hysteresis_roll  # noqa: E402
from expanded_common import load_members  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
COST = 10 / 1e4
RUN = RESULTS_DIR / "runs_expanded"


def per_seed(runs):
    """{code: (dates, p42, p7, y)} 按日期对齐两seed。"""
    a, b, yy = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for r in runs:
        tgt = a if r["seed"] == 42 else b
        for c, v in r["per_stock"].items():
            for d, p, y in zip(v["dates"], v["pred"], v["y"]):
                tgt[c][d] = p; yy[c][d] = y
    out = {}
    for c in a:
        ds = sorted(set(a[c]) & set(b[c]))
        out[c] = (ds, np.array([a[c][d] for d in ds]),
                  np.array([b[c][d] for d in ds]), np.array([yy[c][d] for d in ds]))
    return out


def rules(ds, p42, p7, y):
    mp = (p42 + p7) / 2
    s42, s7 = np.sign(p42), np.sign(p7)
    agree = (s42 == s7) & (s42 != 0)
    base = np.where(agree, s42, 0.0)
    roll = hysteresis_lo(mp, 0.8, 0.5)
    tau = np.array([np.quantile(np.abs(mp)[max(0, t - 90):t], 0.8) if t > 20 else np.inf
                    for t in range(len(mp))])
    out = {
        "C0纯共识": np.maximum(base, 0),
        "C1共识+abs0.5": np.where(agree & (np.abs(mp) > 0.005), np.maximum(s42, 0), 0.0),
        "C2共识+滚动": np.where(agree, roll, 0.0),
        "R反向归0": None,
        "滚动分位(默认)": roll,
        "abs0.5%": np.where(np.abs(mp) > 0.005, np.maximum(np.sign(mp), 0), 0.0),
    }
    # R: 单策略(滚动)但符号与当前仓相反时归0(不反手)
    r = np.zeros(len(mp)); cur = 0.0
    for t in range(len(mp)):
        want = roll[t]
        if want > 0 and cur < 0:
            cur = 0.0
        elif want > 0:
            cur = want
        elif want == 0:
            cur = 0.0
        r[t] = cur
    out["R反向归0"] = r
    return out


def perf(pos, y):
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = pos * y - turn * COST
    nav = np.cumprod(1 + net)
    zero = (pos == 0); best = cur = 0
    for z in zero:
        cur = cur + 1 if z else 0; best = max(best, cur)
    holds = []; i = 0
    while i < len(pos):
        if pos[i] > 0:
            j = i
            while j + 1 < len(pos) and pos[j + 1] > 0:
                j += 1
            holds.append(j - i + 1); i = j + 1
        else:
            i += 1
    return {"cum": round(float(nav[-1] - 1), 4),
            "sharpe": round(float(net.mean() / (net.std() + 1e-9) * np.sqrt(252)), 2),
            "turn": round(float(turn.mean()), 4), "dead": best,
            "pos": round(float(pos.mean()), 3),
            "1day": round(float(np.mean([h == 1 for h in holds])), 3) if holds else 0}


def main():
    members = load_members()
    runs = [json.load(open(p, encoding="utf-8")) for p in RUN.glob("match__*.json")]
    rows = []; focus = {}
    for t in members:
        for g in ("inv", "csrc"):
            rs = [r for r in runs if r["theme"] == t and r["grouping"] == g]
            ps = per_seed(rs)
            acc = defaultdict(lambda: defaultdict(list))
            for c, (ds, p42, p7, y) in ps.items():
                for name, pos in rules(ds, p42, p7, y).items():
                    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
                    net = pos * y - turn * COST
                    for d, n in zip(ds, net):
                        acc[name][d].append(n)
                    if c == "688256" and g == "inv":
                        focus[name] = (ds, y, pos)
            for name, dd in acc.items():
                ds = sorted(dd)
                s = np.array([np.mean(dd[d]) for d in ds])
                nav = np.cumprod(1 + s)
                rows.append({"主题": t, "分组": g, "规则": name,
                             "累计": round(float(nav[-1] - 1), 4),
                             "Sharpe": round(float(s.mean() / (s.std() + 1e-9) * np.sqrt(252)), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "consensus.csv", index=False, encoding="utf-8-sig")
    print("== 分组累计: 反向=横盘(共识) vs 对照 ==")
    print(df.pivot_table(index=["主题", "分组"], columns="规则", values="累计").to_string())
    fig, axes = plt.subplots(len(focus), 1, figsize=(13, 2.0 * len(focus)), sharex=True)
    for ax, (name, (ds, y, pos)) in zip(axes, focus.items()):
        p = perf(pos, y)
        ax.fill_between(ds, pos, 0, color="#d62728", alpha=0.6)
        ax.set_ylim(-0.1, 1.1); ax.set_ylabel(name, fontsize=9)
        ax.set_title(f"{name}: 累计{p['cum']:+.1%} 持仓{p['pos']:.0%} 空仓{p['dead']}天 1日{p['1day']:.0%} 换手{p['turn']:.3f}",
                     fontsize=9, loc="left")
        ax.grid(alpha=0.3)
    fig.suptitle("688256: 反向信号=横盘(共识过滤) vs 对照", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG_DIR / "05_csrc" / "consensus_688256.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved consensus.csv + consensus_688256.png")


if __name__ == "__main__":
    main()
