# -*- coding: utf-8 -*-
"""Phase K-2 逐股收益曲线: 每只股在 投资/国标 池模型下的独立净值(不平均)。
交易方式: 因果滞回(0.8,0.5)多空±1仓, 每日调仓, 10bp/边, cc口径; 跨seed按日平均净收益。
输出: results/perstock_equity.csv(逐股累计/Sharpe/回撤/换手)
      figures/perstock_equity_{theme}.png(每主题2面板: 全部个股细线+等权粗线+B&H)。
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
METHOD = "交易方式: 因果滞回(0.8/0.5)纯多0/+1, 每日调仓, 10bp/边, cc口径"


def stock_curves(runs):
    """{code: (dates, nav, cum, sharpe, mdd, turn, name)} 跨seed按日平均净收益。"""
    per = defaultdict(lambda: defaultdict(list))
    bh = defaultdict(lambda: defaultdict(list))
    names = {}
    for r in runs:
        for c, v in r["per_stock"].items():
            names[c] = v.get("name", c)
            pos = hysteresis_lo(np.asarray(v["pred"]), 0.8, 0.5)
            turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
            net = pos * np.asarray(v["y"]) - turn * COST
            for d, n, yy, t in zip(v["dates"], net, v["y"], turn):
                per[c][d].append(n); bh[c][d].append(yy)
    out = {}
    for c, dd in per.items():
        ds = sorted(dd)
        s = np.array([np.mean(dd[d]) for d in ds])
        nav = np.cumprod(1 + s)
        sharpe = s.mean() / (s.std() + 1e-9) * np.sqrt(252)
        mdd = float((nav / np.maximum.accumulate(nav) - 1).min())
        out[c] = {"dates": ds, "nav": nav, "cum": nav[-1] - 1,
                  "sharpe": sharpe, "mdd": mdd, "name": names[c]}
    return out


def main():
    members = load_members()
    runs = [json.load(open(p, encoding="utf-8")) for p in RUN.glob("match__*.json")]
    rows = []
    for theme in members:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, g, col, lab in [(axes[0], "inv", "#d62728", "投资分组"),
                                (axes[1], "csrc", "#1f77b4", "国标分组")]:
            rs = [r for r in runs if r["theme"] == theme and r["grouping"] == g]
            sc = stock_curves(rs)
            allbh = defaultdict(list)
            for c, d in sc.items():
                ax.plot(d["dates"], d["nav"], color="#bbbbbb", lw=0.6, alpha=0.6)
                rows.append({"主题": theme, "分组": lab, "代码": c, "名称": d["name"],
                             "累计收益": round(d["cum"], 4), "Sharpe": round(d["sharpe"], 2),
                             "最大回撤": round(d["mdd"], 4)})
            # 等权粗线
            daily = defaultdict(list)
            for r in rs:
                for v in r["per_stock"].values():
                    pos = hysteresis_lo(np.asarray(v["pred"]), 0.8, 0.5)
                    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
                    net = pos * np.asarray(v["y"]) - turn * COST
                    for dd, n, yy in zip(v["dates"], net, v["y"]):
                        daily[dd].append(n); allbh[dd].append(yy)
            ds = sorted(daily)
            mean_nav = np.cumprod(1 + np.array([np.mean(daily[d]) for d in ds]))
            bh_nav = np.cumprod(1 + np.array([np.mean(allbh[d]) for d in ds]))
            ax.plot(ds, mean_nav, color=col, lw=2.2, label="等权组合")
            ax.plot(ds, bh_nav, color="#444", lw=1.2, ls="--", label="买入持有(等权)")
            ax.axhline(1.0, color="k", lw=0.5)
            ax.set_title(f"{theme} {lab}(灰=个股, N={len(sc)})", fontsize=11)
            ax.legend(fontsize=9); ax.grid(alpha=0.3)
            ax.tick_params(axis="x", rotation=30, labelsize=7)
        fig.suptitle(f"{theme} 逐股收益曲线  |  {METHOD}", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(FIG_DIR / "05_csrc" / f"perstock_equity_{theme}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"saved perstock_equity_{theme}.png")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "perstock_equity.csv", index=False, encoding="utf-8-sig")
    print(f"saved perstock_equity.csv ({len(df)} stock×grouping rows)")


if __name__ == "__main__":
    main()
