# -*- coding: utf-8 -*-
"""Phase K-4 阈值样本外选择: 在验证段(per_stock_val)选每组最佳滞回pair, 冻结后套测试段。
修正 K-3 的测试段样本内选参。对照: 全局(0.8,0.5) 与 K-3 测试段选参(乐观上限)。
仅用 seed42 重跑 run(含 per_stock_val)。输出 group_tau_val.csv/json + 05_csrc/group_tau_val.png。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR  # noqa: E402
from expanded_common import load_members  # noqa: E402
from backtest_group_tau import stock_nets, group_curve, GRID, GLOBAL  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
RUN = RESULTS_DIR / "runs_expanded"


def main():
    members = load_members()
    runs = [json.load(open(p, encoding="utf-8")) for p in RUN.glob("match__*__42.json")]
    runs = [r for r in runs if r.get("per_stock_val")]
    k3 = {(r["主题"], r["分组"]): r for r in
          json.load(open(RESULTS_DIR / "group_tau.json", encoding="utf-8"))}
    rows = []
    for t in members:
        for g, lab in [("inv", "投资"), ("csrc", "国标")]:
            rs = [r for r in runs if r["theme"] == t and r["grouping"] == g]
            if not rs:
                continue
            # 验证段选参
            best = None
            for pair in GRID:
                _, _, vcum, vsh = group_curve(stock_nets(rs, pair, key="per_stock_val"))
                if best is None or vsh > best[1]:
                    best = (pair, vsh)
            pair = best[0]
            # 冻结套测试段
            _, _, tcum, tsh = group_curve(stock_nets(rs, pair))
            _, _, gcum, gsh = group_curve(stock_nets(rs, GLOBAL))
            opt = k3.get((t, lab), {}).get("分组累计", np.nan)
            rows.append({"主题": t, "分组": lab, "验证段最佳pair": str(pair),
                         "验证Sharpe": round(best[1], 2),
                         "测试累计_验证选参": round(tcum, 4), "测试Sharpe_验证选参": round(tsh, 2),
                         "测试累计_全局": round(gcum, 4),
                         "测试累计_K3乐观": round(opt, 4),
                         "Δvs全局": round(tcum - gcum, 4)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "group_tau_val.csv", index=False, encoding="utf-8-sig")
    json.dump(rows, open(RESULTS_DIR / "group_tau_val.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("== 验证段选参(样本外) vs 全局 vs K3测试段选参(乐观) ==")
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = np.arange(len(rows)); w = 0.27
    ax.bar(x - w, [r["测试累计_验证选参"] for r in rows], w, label="验证段选参(样本外)", color="#2ca02c")
    ax.bar(x, [r["测试累计_全局"] for r in rows], w, label="全局(0.8,0.5)", color="#9aa0a6")
    ax.bar(x + w, [r["测试累计_K3乐观"] for r in rows], w, label="K3测试段选参(乐观上限)", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['主题']}\n{r['分组']}" for r in rows], fontsize=9)
    ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("测试段累计收益")
    ax.set_title("阈值选择口径对照: 验证段样本外 vs 全局 vs 测试段样本内(乐观)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_csrc" / "group_tau_val.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved group_tau_val.csv/json + group_tau_val.png")


if __name__ == "__main__":
    main()
