# -*- coding: utf-8 -*-
"""Phase K 分类体系消融分析:
- 逐股 IC 表(申万分组 vs 国标分组, 跨seed均值);
- 配对 ΔIC = 国标 − 申万: 全体 / 处理组(分组被拆改的13只) / 对照组(成员不变的12只);
  对照组 Δ≈0 为内置健全性检查(同成员同协议同seed应逐位一致);
- 收益率曲线: 25股等权, M2-ts, 因果滞回(0.8,0.5), cc口径, 10bp成本。
输出 results/csrc_analysis.json + csrc_per_stock.csv + figures/csrc_ablation_equity.png。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR, SECTOR_UNIVERSE  # noqa: E402
from tau_sweep import hysteresis_causal  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CSRC_DIR = RESULTS_DIR / "runs_csrc"
COST = 10 / 1e4
# 处理组: 国标下分组被拆/改的股票(新能源5+半导体4+医药4); 其余12只为对照组
TREAT = {c for sec in ("新能源", "半导体", "医药")
         for c in SECTOR_UNIVERSE[sec]["stocks"]}


def load():
    runs = [json.load(open(p, encoding="utf-8")) for p in sorted(CSRC_DIR.glob("*.json"))]
    return [r for r in runs if r.get("grouping") in ("inv", "csrc")]


def tstat(d):
    d = np.asarray(d, float)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return {"n": n, "mean": float(d.mean()), "se": float(se),
            "t": float(d.mean() / (se + 1e-12)),
            "win": float((d > 0).mean())}


def main():
    runs = load()
    # (grouping, model, stock, seed) -> ic
    ic = {}
    for r in runs:
        for c, v in r["per_stock"].items():
            ic[(r["grouping"], r["model"], c, r["seed"])] = v["metrics"]["ic"]
    models = sorted({k[1] for k in ic})
    stocks = sorted({k[2] for k in ic})
    seeds = sorted({k[3] for k in ic})

    # ---- 逐股配对 ----
    rows, diffs_all, diffs_treat, diffs_ctrl = [], [], [], []
    per_stock_delta = defaultdict(list)
    for m in models:
        for c in stocks:
            ds = [ic[("csrc", m, c, s)] - ic[("inv", m, c, s)]
                  for s in seeds if ("csrc", m, c, s) in ic and ("inv", m, c, s) in ic]
            if not ds:
                continue
            inv_m = np.mean([ic[("inv", m, c, s)] for s in seeds if ("inv", m, c, s) in ic])
            csrc_m = np.mean([ic[("csrc", m, c, s)] for s in seeds if ("csrc", m, c, s) in ic])
            rows.append({"model": m, "code": c, "处理组": c in TREAT,
                         "IC_申万": round(inv_m, 4), "IC_国标": round(csrc_m, 4),
                         "ΔIC": round(csrc_m - inv_m, 4)})
            diffs_all.extend(ds)
            (diffs_treat if c in TREAT else diffs_ctrl).extend(ds)
            per_stock_delta[c].extend(ds)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "csrc_per_stock.csv", index=False, encoding="utf-8-sig")

    out = {"paired_all": tstat(diffs_all), "paired_treat": tstat(diffs_treat),
           "paired_ctrl": tstat(diffs_ctrl)}
    # 股票级(跨seed均值后, n=股票数, 更保守)
    stock_d = [np.mean(v) for v in per_stock_delta.values()]
    out["stock_level"] = tstat(stock_d)
    treat_d = [np.mean(per_stock_delta[c]) for c in per_stock_delta if c in TREAT]
    out["stock_level_treat"] = tstat(treat_d)

    print("== 配对 ΔIC = 国标 − 申万 (单位 stock×model×seed) ==")
    for k in ("paired_all", "paired_treat", "paired_ctrl"):
        p = out[k]
        print(f"{k:14s} n={p['n']:3d} Δ={p['mean']:+.4f}±{p['se']:.4f} "
              f"t={p['t']:+.2f} win={p['win']:.2f}")
    print("== 股票级(跨seed均值) ==")
    for k in ("stock_level", "stock_level_treat"):
        p = out[k]
        print(f"{k:18s} n={p['n']:2d} Δ={p['mean']:+.4f}±{p['se']:.4f} t={p['t']:+.2f}")

    print("\n== 逐股 IC(跨seed均值, M2-ts) ==")
    sub = df[df["model"] == "cnn_cfc_ts_attn"].sort_values("ΔIC")
    print(sub.to_string(index=False))

    # ---- 收益率曲线: 25股等权, M2-ts ----
    def daily_net(pred, y):
        pos = hysteresis_causal(np.asarray(pred), 0.8, 0.5)
        turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
        return pos * np.asarray(y) - turn * COST

    curves = {}
    for g in ("inv", "csrc"):
        daily, bh = defaultdict(list), defaultdict(list)
        for r in runs:
            if r["grouping"] != g or r["model"] != "cnn_cfc_ts_attn":
                continue
            for v in r["per_stock"].values():
                net = daily_net(v["pred"], v["y"])
                for d, n, yy in zip(v["dates"], net, v["y"]):
                    daily[d].append(n); bh[d].append(yy)
        ds = sorted(daily)
        curves[g] = (ds, np.cumprod(1 + [np.mean(daily[d]) for d in ds]),
                     np.cumprod(1 + [np.mean(bh[d]) for d in ds]))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    ax = axes[0]
    ax.plot(curves["inv"][0], curves["inv"][1], label="申万投资分组", color="#d62728", lw=1.5)
    ax.plot(curves["csrc"][0], curves["csrc"][1], label="证监会国标分组", color="#1f77b4", lw=1.5)
    ax.plot(curves["inv"][0], curves["inv"][2], label="买入持有(等权)", color="#888", lw=1.0, ls="--")
    ax.axhline(1.0, color="k", lw=0.5)
    ax.set_title("25股等权组合净值(M2-ts CfC, 滞回执行, 10bp)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    ax.tick_params(axis="x", rotation=30, labelsize=8)

    # 右图: 处理组逐股 ΔIC 条形
    ax = axes[1]
    sub2 = df[(df["model"] == "cnn_cfc_ts_attn") & df["处理组"]].sort_values("ΔIC")
    names = [f"{r['code']}" for _, r in sub2.iterrows()]
    colors = ["#d62728" if v < 0 else "#2ca02c" for v in sub2["ΔIC"]]
    ax.barh(names, sub2["ΔIC"], color=colors)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_title("处理组逐股 ΔIC(国标−申万, M2-ts)")
    ax.set_xlabel("ΔIC"); ax.grid(alpha=0.3, axis="x")
    fig.suptitle("分类体系消融: 同一批股票, 申万投资分组 vs 证监会国标大类分组(均无联动特征)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "05_csrc" / "csrc_ablation_equity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    out["equity_final"] = {g: float(curves[g][1][-1] - 1) for g in curves}
    out["bh_final"] = float(curves["inv"][2][-1] - 1)
    json.dump(out, open(RESULTS_DIR / "csrc_analysis.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n组合累计: 申万 {out['equity_final']['inv']:+.1%} / "
          f"国标 {out['equity_final']['csrc']:+.1%} / B&H {out['bh_final']:+.1%}")
    print("saved csrc_analysis.json + csrc_per_stock.csv + csrc_ablation_equity.png")


if __name__ == "__main__":
    main()
