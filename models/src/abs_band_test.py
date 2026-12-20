# -*- coding: utf-8 -*-
"""实验(不改默认): 绝对横盘带阈值 = 相对昨收 ±0.3%~0.5%。
|pred| 在带内=横盘不交易; 带外按符号开仓(纯多)。完全局部/无历史/可解释。
对照: 滚动分位(现默认) / 扩张分位(legacy)。重点 688256 死区 + 分组收益/换手/1日占比。
输出 results/abs_band.csv + figures/05_csrc/abs_band_688256.png, abs_band_group.png。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402
from tau_sweep import hysteresis_lo, hysteresis_lo_exp  # noqa: E402
from expanded_common import load_members  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
COST = 10 / 1e4
RUN = RESULTS_DIR / "runs_expanded"


def ensemble(runs):
    pa, ya = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for r in runs:
        for c, v in r["per_stock"].items():
            for d, p, y in zip(v["dates"], v["pred"], v["y"]):
                pa[c][d].append(p); ya[c][d].append(y)
    return {c: (sorted(pa[c]), np.array([np.mean(pa[c][d]) for d in sorted(pa[c])]),
                np.array([np.mean(ya[c][d]) for d in sorted(pa[c])])) for c in pa}


def abs_pos(mp, hi, lo=None):
    """绝对横盘带: |pred|>hi 开仓; 若给 lo 则滞回(|pred|<lo 平, 中间持有); 纯多。"""
    s = np.sign(mp); ap = np.abs(mp)
    if lo is None:
        return np.where(ap > hi, np.maximum(s, 0), 0.0)
    pos = np.zeros(len(mp)); cur = 0.0
    for t in range(len(mp)):
        if ap[t] > hi:
            cur = max(s[t], 0.0)
        elif ap[t] < lo:
            cur = 0.0
        pos[t] = cur
    return pos


def perf(pos, y):
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = pos * y - turn * COST
    nav = np.cumprod(1 + net)
    zero = (pos == 0); best = cur = 0
    for z in zero:
        cur = cur + 1 if z else 0; best = max(best, cur)
    # 1日持仓占比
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
            "pos_frac": round(float(pos.mean()), 3),
            "1day": round(float(np.mean([h == 1 for h in holds])), 3) if holds else 0}


def main():
    members = load_members()
    runs = [json.load(open(p, encoding="utf-8")) for p in RUN.glob("match__*.json")]
    cfgs = [("abs0.3%", lambda mp: abs_pos(mp, 0.003)),
            ("abs0.4%", lambda mp: abs_pos(mp, 0.004)),
            ("abs0.5%", lambda mp: abs_pos(mp, 0.005)),
            ("abs滞回.5/.3", lambda mp: abs_pos(mp, 0.005, 0.003)),
            ("滚动分位.8/.5", lambda mp: hysteresis_lo(mp, 0.8, 0.5)),
            ("扩张分位.8/.5", lambda mp: hysteresis_lo_exp(mp, 0.8, 0.5))]
    rows = []
    focus = {}
    for t in members:
        for g in ("inv", "csrc"):
            rs = [r for r in runs if r["theme"] == t and r["grouping"] == g]
            ens = ensemble(rs)
            for name, fn in cfgs:
                daily = defaultdict(list)
                for c, (ds, mp, y) in ens.items():
                    pos = fn(mp)
                    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
                    net = pos * y - turn * COST
                    for d, n in zip(ds, net):
                        daily[d].append(n)
                    if c == "688256" and g == "inv":
                        focus[name] = (ds, mp, y, pos)
                ds = sorted(daily)
                s = np.array([np.mean(daily[d]) for d in ds])
                nav = np.cumprod(1 + s)
                rows.append({"主题": t, "分组": g, "阈值": name,
                             "累计": round(float(nav[-1] - 1), 4),
                             "Sharpe": round(float(s.mean() / (s.std() + 1e-9) * np.sqrt(252)), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "abs_band.csv", index=False, encoding="utf-8-sig")
    print("== 分组累计: 绝对横盘带 vs 分位 ==")
    piv = df.pivot_table(index=["主题", "分组"], columns="阈值", values="累计")
    print(piv.to_string())

    # 688256 对比图
    fig, axes = plt.subplots(len(cfgs), 1, figsize=(13, 2.2 * len(cfgs)), sharex=True)
    for ax, (name, _) in zip(axes, cfgs):
        ds, mp, y, pos = focus[name]
        p = perf(pos, y)
        ax.fill_between(ds, pos, 0, color="#d62728", alpha=0.6)
        ax.set_ylim(-0.1, 1.1); ax.set_ylabel(name, fontsize=9)
        ax.set_title(f"{name}: 累计{p['cum']:+.1%} 持仓{p['pos_frac']:.0%} 最长空仓{p['dead']}天 1日{p['1day']:.0%}",
                     fontsize=9, loc="left")
        ax.grid(alpha=0.3)
    fig.suptitle("688256: 绝对横盘带(±0.3~0.5%) vs 分位阈值 仓位对比", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG_DIR / "05_csrc" / "abs_band_688256.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved abs_band.csv + abs_band_688256.png")


if __name__ == "__main__":
    main()
