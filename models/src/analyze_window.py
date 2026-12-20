# -*- coding: utf-8 -*-
"""Phase D 分析: 三条件配对(单位 model×asset×seed)。
  W24_long − W24_short  : 长期摘要特征的价值
  W24_long − W120_short : 短窗+摘要 vs 长原始窗口
  W120_short − W24_short: 长原始窗口是否有害
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, ASSETS  # noqa: E402

WIN_DIR = RESULTS_DIR / "runs_window"
CONDS = ["W24_short", "W24_long", "W120_short"]


def load():
    runs = [json.load(open(p, encoding="utf-8")) for p in sorted(WIN_DIR.glob("*.json"))]
    return runs


def ic_map(runs):
    d = {}
    for r in runs:
        d[(r["model"], r["code"], r["seed"], r["cond"])] = r["metrics"]["ic"]
    return d


def contrast(ic, cA, cB, model=None):
    diffs, wins = [], []
    for (m, code, seed, cond), va in ic.items():
        if cond != cA or (model and m != model):
            continue
        vb = ic.get((m, code, seed, cB))
        if vb is None:
            continue
        dd = va - vb
        diffs.append(dd); wins.append(1.0 if dd > 0 else 0.0)
    if not diffs:
        return None
    n = len(diffs); se = np.std(diffs, ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "d_ic": float(np.mean(diffs)), "se": float(se),
            "t": float(np.mean(diffs) / (se + 1e-12)), "win": float(np.mean(wins))}


def main():
    runs = load()
    if not runs:
        print("no window runs")
        return
    ic = ic_map(runs)
    out = {"cond_mean": {}, "paired": {}, "per_asset": {}}

    # 各条件平均 IC(按模型)
    cm = defaultdict(lambda: defaultdict(list))
    for r in runs:
        cm[r["model"]][r["cond"]].append(r["metrics"]["ic"])
    print("== 各条件平均 IC ==")
    for m, cc in cm.items():
        out["cond_mean"][m] = {c: float(np.mean(v)) for c, v in cc.items()}
        print(f"  {m}: " + ", ".join(f"{c}={np.mean(cc[c]):+.4f}" for c in CONDS if c in cc))

    # 配对(全体 + 分模型)
    pairs = {"longFeat_value": ("W24_long", "W24_short"),
             "summary_vs_longwin": ("W24_long", "W120_short"),
             "longwin_harm": ("W120_short", "W24_short")}
    print("\n== 配对对比(Δ=前者−后者, 全体模型) ==")
    for k, (cA, cB) in pairs.items():
        p = contrast(ic, cA, cB)
        if p:
            out["paired"][k] = p
            print(f"  {k:22s} n={p['n']:2d} ΔIC={p['d_ic']:+.4f}±{p['se']:.4f} t={p['t']:+.2f} win={p['win']:.2f}")
    print("\n== 分模型配对 ==")
    for m in cm:
        for k, (cA, cB) in pairs.items():
            p = contrast(ic, cA, cB, model=m)
            if p:
                out["paired"][f"{m}|{k}"] = p
                print(f"  {m:16s} {k:22s} ΔIC={p['d_ic']:+.4f} t={p['t']:+.2f} win={p['win']:.2f}")

    # 分资产 W24_long vs W24_short
    print("\n== 分资产: 长期特征价值(W24_long−W24_short, 跨模型跨seed) ==")
    for code in sorted({r["code"] for r in runs}):
        diffs = []
        for (m, c, seed, cond), va in ic.items():
            if c != code or cond != "W24_long":
                continue
            vb = ic.get((m, c, seed, "W24_short"))
            if vb is not None:
                diffs.append(va - vb)
        if diffs:
            name = ASSETS.get(code, {}).get("name", code)
            out["per_asset"][code] = float(np.mean(diffs))
            print(f"  {name}({code}): ΔIC={np.mean(diffs):+.4f} (n={len(diffs)})")

    json.dump(out, open(RESULTS_DIR / "window_analysis.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved results/window_analysis.json")


if __name__ == "__main__":
    main()
