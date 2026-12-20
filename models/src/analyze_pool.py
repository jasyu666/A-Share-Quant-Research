# -*- coding: utf-8 -*-
"""Phase A 池化结果分析:
- 板块级模型对比(sector_ic_mean);
- 逐股配对(单位=sector×stock×seed): M2 vs M1 / M2-ts vs M2 / M2-ts vs M1 的 ΔIC±SE, t, 胜率;
- 联动特征/股票嵌入消融(若存在 nolink/noemb 运行)。
输出 results/pool_analysis.json + 控制台表。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR  # noqa: E402

POOL_DIR = RESULTS_DIR / "runs_pool"


def load():
    runs = []
    for p in sorted(POOL_DIR.glob("*.json")):
        runs.append(json.load(open(p, encoding="utf-8")))
    return runs


def paired(runs, mA, mB, suffix=""):
    """Δ = mA − mB, 逐 (sector, stock, seed) 配对。"""
    idxB = {(r["sector"], r["seed"]): r for r in runs
            if r["model"] == mB and r.get("_tag", "") == suffix}
    diffs, wins = [], []
    for r in runs:
        if r["model"] != mA or r.get("_tag", "") != suffix:
            continue
        rb = idxB.get((r["sector"], r["seed"]))
        if not rb:
            continue
        for c, va in r["per_stock"].items():
            if c in rb["per_stock"]:
                d = va["metrics"]["ic"] - rb["per_stock"][c]["metrics"]["ic"]
                diffs.append(d)
                wins.append(1.0 if d > 0 else (0.5 if d == 0 else 0.0))
    if not diffs:
        return None
    n = len(diffs)
    se = np.std(diffs, ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return {"n_pairs": n, "d_ic_mean": float(np.mean(diffs)),
            "d_ic_se": float(se), "t": float(np.mean(diffs) / (se + 1e-12)),
            "win_rate": float(np.mean(wins))}


def main():
    runs = load()
    if not runs:
        print("no pool runs")
        return
    for r in runs:
        tag = ""
        if not r["use_linkage"]:
            tag += "nolink"
        if r["stock_emb"] == 0:
            tag += "noemb"
        if r.get("use_external"):
            tag += "ext"
        r["_tag"] = tag

    main_runs = [r for r in runs if r["_tag"] == ""]
    ext_runs = [r for r in runs if r["_tag"] == "ext"]
    out = {"sector_table": {}, "paired": {}}

    # 板块级表
    rows = []
    for r in main_runs:
        rows.append({"model": r["model"], "sector": r["sector"], "seed": r["seed"],
                     "stocks": r["n_stocks_used"], "F": r["n_features"],
                     "n_train": r["n_train"], "ic": r["sector_ic_mean"],
                     "acc": r["sector_acc_mean"]})
    df = pd.DataFrame(rows)
    if not df.empty:
        piv = df.groupby(["sector", "model"])[["ic", "acc"]].mean().reset_index()
        out["sector_table"] = piv.to_dict("records")
        pd.set_option("display.width", 200)
        print("== 板块级 IC(跨seed均值) ==")
        print(piv.pivot(index="sector", columns="model", values="ic").round(4).to_string())
        print("\n== 板块级 dir-acc ==")
        print(piv.pivot(index="sector", columns="model", values="acc").round(3).to_string())

    # 配对
    for key, (mA, mB) in {
        "M2_vs_M1": ("cnn_cfc_attn", "cnn_lstm_attn"),
        "M2ts_vs_M2": ("cnn_cfc_ts_attn", "cnn_cfc_attn"),
        "M2ts_vs_M1": ("cnn_cfc_ts_attn", "cnn_lstm_attn"),
        "LSTM_noattn_minus_attn": ("cnn_lstm_noattn", "cnn_lstm_attn"),
        "CfC_noattn_minus_attn": ("cnn_cfc_noattn", "cnn_cfc_attn"),
    }.items():
        p = paired(main_runs, mA, mB)
        if p:
            out["paired"][key] = p

    # 消融(联动/嵌入): 与 full 对比, 同 model+sector+seed
    for abl, suffix in [("nolink", "nolink"), ("noemb", "noemb")]:
        abl_runs = [r for r in runs if r["_tag"] == suffix]
        if abl_runs:
            for m in ["cnn_lstm_attn", "cnn_cfc_attn"]:
                p = paired(runs, m, m, suffix="")  # placeholder
                # full − abl
                idxA = {(r["sector"], r["seed"]): r for r in abl_runs if r["model"] == m}
                diffs = []
                for r in main_runs:
                    if r["model"] != m:
                        continue
                    ra = idxA.get((r["sector"], r["seed"]))
                    if not ra:
                        continue
                    for c, va in r["per_stock"].items():
                        if c in ra["per_stock"]:
                            diffs.append(va["metrics"]["ic"] - ra["per_stock"][c]["metrics"]["ic"])
                if diffs:
                    n = len(diffs); se = np.std(diffs, ddof=1)/np.sqrt(n)
                    out["paired"][f"{m}_full_minus_{abl}"] = {
                        "n_pairs": n, "d_ic_mean": float(np.mean(diffs)),
                        "d_ic_se": float(se), "t": float(np.mean(diffs)/(se+1e-12))}

    # Phase B: 外部因子 ext vs no-ext(同 model+sector+seed, 逐股)
    if ext_runs:
        out["ext_pair"] = {}
        out["ext_sector"] = {}
        noext_idx = {(r["model"], r["sector"], r["seed"]): r for r in main_runs}
        for m in sorted({r["model"] for r in ext_runs}):
            diffs, wins, sec_diff = [], [], defaultdict(list)
            for r in ext_runs:
                if r["model"] != m:
                    continue
                rb = noext_idx.get((m, r["sector"], r["seed"]))
                if not rb:
                    continue
                for c, va in r["per_stock"].items():
                    if c in rb["per_stock"]:
                        d = va["metrics"]["ic"] - rb["per_stock"][c]["metrics"]["ic"]
                        diffs.append(d); wins.append(1.0 if d > 0 else 0.0)
                        sec_diff[r["sector"]].append(d)
            if diffs:
                n = len(diffs); se = np.std(diffs, ddof=1) / np.sqrt(n)
                out["ext_pair"][m] = {"n_pairs": n, "d_ic_mean": float(np.mean(diffs)),
                                      "d_ic_se": float(se), "t": float(np.mean(diffs)/(se+1e-12)),
                                      "win_rate": float(np.mean(wins))}
                out["ext_sector"][m] = {s: float(np.mean(v)) for s, v in sec_diff.items()}

    json.dump(out, open(RESULTS_DIR / "pool_analysis.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n== 逐股配对(Δ=前者−后者, 单位 sector×stock×seed) ==")
    for k, p in out["paired"].items():
        print(f"{k:32s} n={p['n_pairs']:3d} ΔIC={p['d_ic_mean']:+.4f}±{p['d_ic_se']:.4f} "
              f"t={p['t']:+.2f} win={p.get('win_rate', float('nan')):.2f}")
    if out.get("ext_pair"):
        print("\n== Phase B: 外部因子 ext − no-ext(Δ>0 = 因子有益) ==")
        for m, p in out["ext_pair"].items():
            print(f"{m:20s} n={p['n_pairs']:2d} ΔIC={p['d_ic_mean']:+.4f}±{p['d_ic_se']:.4f} "
                  f"t={p['t']:+.2f} win={p['win_rate']:.2f} | 分板块: "
                  + ", ".join(f"{s}:{v:+.3f}" for s, v in out["ext_sector"][m].items()))
    print("\nsaved results/pool_analysis.json")


if __name__ == "__main__":
    main()
