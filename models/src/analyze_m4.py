# -*- coding: utf-8 -*-
"""Phase C M4 分析: 逐股配对(单位 sector×stock×seed)。
对比:
  m4_cfc − m4_lstm        连续时间融合 vs LSTM前向填充
  m4_cfc − m4_cfc_nodt    因子流 staleness Δt 机制的价值
  m4_cfc − cnn_cfc_attn(ext)  双流融合 vs 静态因子特征(Phase B)
  m4_cfc − cnn_cfc_ts_attn    双流+因子 vs 最优单流(Phase A, 无因子)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR  # noqa: E402

M4_DIR = RESULTS_DIR / "runs_m4"
POOL_DIR = RESULTS_DIR / "runs_pool"


def load_m4():
    return [json.load(open(p, encoding="utf-8")) for p in sorted(M4_DIR.glob("*.json"))]


def load_pool(model, ext):
    out = []
    for p in sorted(POOL_DIR.glob(f"{model}__*.json")):
        r = json.load(open(p, encoding="utf-8"))
        if bool(r.get("use_external")) == ext and r.get("use_linkage", True) \
                and r.get("stock_emb", 8) > 0:
            out.append(r)
    return out


def per_stock_ic(runs):
    """(model, sector, seed, code) -> ic"""
    d = {}
    for r in runs:
        for c, v in r["per_stock"].items():
            d[(r["model"], r["sector"], r["seed"], c)] = v["metrics"]["ic"]
    return d


def pair(icA, icB, mA, mB):
    diffs, wins = [], []
    for (m, sec, seed, c), va in icA.items():
        if m != mA:
            continue
        vb = icB.get((mB, sec, seed, c))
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
    m4 = load_m4()
    if not m4:
        print("no m4 runs")
        return
    ic_m4 = per_stock_ic(m4)
    ic_b_ext = per_stock_ic(load_pool("cnn_cfc_attn", True))
    ic_a_ts = per_stock_ic(load_pool("cnn_cfc_ts_attn", False))
    # 合并以便跨目录配对
    ic_all = {**ic_m4, **ic_b_ext, **ic_a_ts}

    out = {"sector_table": {}, "paired": {}}
    # 板块级
    sec = defaultdict(lambda: defaultdict(list))
    for r in m4:
        sec[r["sector"]][r["model"]].append(r["sector_ic_mean"])
    out["sector_table"] = {s: {m: float(np.mean(v)) for m, v in mm.items()}
                           for s, mm in sec.items()}
    print("== M4 板块级 IC(跨seed均值) ==")
    for s, mm in out["sector_table"].items():
        print(f"  {s}: " + ", ".join(f"{m}={v:+.4f}" for m, v in sorted(mm.items())))

    comparisons = {
        "m4cfc_vs_m4lstm": ("m4_cfc", "m4_lstm"),
        "m4cfc_vs_nodt": ("m4_cfc", "m4_cfc_nodt"),
        "m4cfc_vs_staticB": ("m4_cfc", "cnn_cfc_attn"),
        "m4cfc_vs_singleA": ("m4_cfc", "cnn_cfc_ts_attn"),
        "m4lstm_vs_singleA": ("m4_lstm", "cnn_cfc_ts_attn"),
    }
    print("\n== 逐股配对(Δ=前者−后者) ==")
    for k, (mA, mB) in comparisons.items():
        p = pair(ic_all, ic_all, mA, mB)
        if p:
            out["paired"][k] = p
            print(f"  {k:24s} n={p['n']:2d} ΔIC={p['d_ic']:+.4f}±{p['se']:.4f} "
                  f"t={p['t']:+.2f} win={p['win']:.2f}")
    json.dump(out, open(RESULTS_DIR / "m4_analysis.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved results/m4_analysis.json")


if __name__ == "__main__":
    main()
