# -*- coding: utf-8 -*-
"""深度统计分析(论文级):

1. seed 集成: 同一 (model, code) 多 seed 的 test 预测取均值 -> 集成指标;
2. 重叠窗口修正: IC 的 t 统计量按有效样本 n/L 保守计算 + 移动块自助法 95% CI;
3. 配对比较: 同 (code, seed) 下 M2-M1 的 IC/acc 差, 均值±SE 与胜率;
4. 输出 results/analysis.json 与控制台表。

用法: python analyze.py [--models ...]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, SEQ_LEN  # noqa: E402

RUN_DIR = RESULTS_DIR / "runs"
RNG = np.random.default_rng(0)


def load_runs(models=None):
    runs = []
    for p in sorted(RUN_DIR.glob("*.json")):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        if models and r["model"] not in models:
            continue
        runs.append(r)
    return runs


def ic_with_ci(pred, y, block=None, n_boot=2000):
    """Spearman IC + 移动块自助 95% CI + 重叠修正 t 统计量。"""
    n = len(pred)
    ic = stats.spearmanr(pred, y).statistic
    # 重叠窗口: 相邻样本共享 L-1 行输入 -> 有效样本量 ≈ n/L
    eff_n = max(n / (block or SEQ_LEN), 2)
    t_stat = ic * np.sqrt(eff_n - 1) / np.sqrt(max(1e-12, 1 - ic ** 2))
    # 移动块自助(块长=SEQ_LEN, 保留局部相关结构)
    L = block or SEQ_LEN
    n_blocks = int(np.ceil(n / L))
    boots = []
    for _ in range(n_boot):
        starts = RNG.integers(0, n - L + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + L) for s in starts])[:n]
        boots.append(stats.spearmanr(pred[idx], y[idx]).statistic)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"ic": float(ic), "ic_ci95": [float(lo), float(hi)],
            "t_overlap_adj": float(t_stat), "n": n}


def dir_acc_ci(pred, y_dir, block=None, n_boot=2000):
    n = len(pred)
    hit = ((pred > 0).astype(int) == y_dir).astype(float)
    acc = hit.mean()
    L = block or SEQ_LEN
    n_blocks = int(np.ceil(n / L))
    boots = []
    for _ in range(n_boot):
        starts = RNG.integers(0, n - L + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + L) for s in starts])[:n]
        boots.append(hit[idx].mean())
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"acc": float(acc), "acc_ci95": [float(lo), float(hi)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    runs = load_runs(a.models)
    if not runs:
        print("no runs")
        return

    by_mc = defaultdict(list)
    for r in runs:
        by_mc[(r["model"], r["code"])].append(r)

    out = {"per_asset": {}, "ensemble": {}, "paired": {}}

    # ---- 1. seed 集成 + CI ----
    for (m, c), rs in sorted(by_mc.items()):
        preds = np.array([r["pred_test"] for r in rs])
        y = np.array(rs[0]["y_test"])
        y_dir = (y > 0).astype(int)
        ens = preds.mean(0)
        e_ic = ic_with_ci(ens, y, n_boot=a.boot)
        e_acc = dir_acc_ci(ens, y_dir, n_boot=a.boot)
        seed_ics = [r["metrics"]["ic"] for r in rs]
        out["ensemble"][f"{m}|{c}"] = {
            "n_seeds": len(rs), "ens": {**e_ic, **e_acc},
            "seed_ic_mean": float(np.mean(seed_ics)),
            "seed_ic_std": float(np.std(seed_ics)),
        }

    # ---- 2. 配对比较(同 code+seed)----
    models = sorted({m for m, _ in by_mc})
    for i, m1 in enumerate(models):
        for m2 in models[i + 1:]:
            diffs_ic, diffs_acc, wins_ic = [], [], []
            for (mm, c), rs in by_mc.items():
                if mm != m1:
                    continue
                for r1 in rs:
                    r2s = [x for x in by_mc.get((m2, c), [])
                           if x["seed"] == r1["seed"]]
                    if not r2s:
                        continue
                    r2 = r2s[0]
                    d_ic = r2["metrics"]["ic"] - r1["metrics"]["ic"]
                    d_acc = r2["metrics"]["dir_acc"] - r1["metrics"]["dir_acc"]
                    diffs_ic.append(d_ic); diffs_acc.append(d_acc)
                    wins_ic.append(1.0 if d_ic > 0 else (0.5 if d_ic == 0 else 0.0))
            if diffs_ic:
                n = len(diffs_ic)
                se = np.std(diffs_ic, ddof=1) / np.sqrt(n)
                out["paired"][f"{m2}_vs_{m1}"] = {
                    "n_pairs": n,
                    "d_ic_mean": float(np.mean(diffs_ic)),
                    "d_ic_se": float(se),
                    "d_ic_t": float(np.mean(diffs_ic) / (se + 1e-12)),
                    "d_acc_mean": float(np.mean(diffs_acc)),
                    "win_rate_ic": float(np.mean(wins_ic)),
                }

    out_path = RESULTS_DIR / "analysis.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"saved {out_path}")

    # ---- 控制台摘要 ----
    pd.set_option("display.width", 220)
    rows = []
    for k, v in out["ensemble"].items():
        m, c = k.split("|")
        e = v["ens"]
        rows.append({"model": m, "code": c, "seeds": v["n_seeds"],
                     "ens_ic": round(e["ic"], 4),
                     "ic_ci": f"[{e['ic_ci95'][0]:.3f},{e['ic_ci95'][1]:.3f}]",
                     "t_adj": round(e["t_overlap_adj"], 2),
                     "ens_acc": round(e["acc"], 3),
                     "seed_ic": f"{v['seed_ic_mean']:+.3f}±{v['seed_ic_std']:.3f}"})
    print("\n== seed集成(per asset) ==")
    print(pd.DataFrame(rows).to_string(index=False))
    if out["paired"]:
        print("\n== 配对比较(同 code+seed) ==")
        pr = pd.DataFrame(out["paired"]).T
        print(pr.round(4).to_string())


if __name__ == "__main__":
    main()
