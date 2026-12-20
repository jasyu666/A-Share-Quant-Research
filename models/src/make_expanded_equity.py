# -*- coding: utf-8 -*-
"""Phase K-2 扩样本收益曲线: 6主题, 投资分组 vs 国标分组 vs 买入持有。
成分股等权 + 因果滞回(0.8,0.5) + 10bp成本, cc口径(与sector图一致)。
跨seed平均日净收益。输出 figures/expanded_equity.png + 控制台累计收益。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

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


def daily_net(pred, y):
    pos = hysteresis_lo(np.asarray(pred), 0.8, 0.5)
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return pos * np.asarray(y) - turn * COST


def curve(runs):
    daily, bh = defaultdict(list), defaultdict(list)
    for r in runs:
        for v in r["per_stock"].values():
            net = daily_net(v["pred"], v["y"])
            for d, n, yy in zip(v["dates"], net, v["y"]):
                daily[d].append(n); bh[d].append(yy)
    ds = sorted(daily)
    s = np.array([np.mean(daily[d]) for d in ds])
    b = np.array([np.mean(bh[d]) for d in ds])
    return ds, np.cumprod(1 + s), np.cumprod(1 + b)


def main():
    members = load_members()
    runs = [json.load(open(p, encoding="utf-8")) for p in RUN.glob("match__*.json")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    finals = []
    for ax, theme in zip(axes.flat, members):
        inv = curve([r for r in runs if r["theme"] == theme and r["grouping"] == "inv"])
        cs = curve([r for r in runs if r["theme"] == theme and r["grouping"] == "csrc"])
        ax.plot(inv[0], inv[1], label="投资分组", color="#d62728", lw=1.4)
        ax.plot(cs[0], cs[1], label="国标分组", color="#1f77b4", lw=1.2)
        ax.plot(inv[0], inv[2], label="买入持有", color="#888", lw=1.0, ls="--")
        ax.axhline(1.0, color="k", lw=0.5)
        ax.set_title(f"{theme}(N≈{members[theme]['n']})", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        finals.append((theme, inv[1][-1] - 1, cs[1][-1] - 1, inv[2][-1] - 1))
    fig.suptitle("扩样本池化收益曲线(成分股等权, 纯多0/+1滞回, 10bp成本, cc口径)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "05_csrc" / "expanded_equity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("== 累计收益 (投资 / 国标 / B&H) ==")
    for t, a, b, c in finals:
        print(f"  {t}: {a:+.1%} / {b:+.1%} / {c:+.1%}")
    print("saved expanded_equity.png")


if __name__ == "__main__":
    main()
