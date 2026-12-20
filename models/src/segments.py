# -*- coding: utf-8 -*-
"""分段稳健性分析: 按市场状态(MA60上/下)与年份分解各模型测试段 IC / dir-acc。

读取 results/runs/*.json(pred_test/test_dates) + data/raw 价格,
输出 results/segments.csv 与控制表。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, RAW_DIR, ASSETS  # noqa: E402

RUN_DIR = RESULTS_DIR / "runs"


def regime_map(code: str) -> dict:
    """date(str) -> 'up'/'down'(收盘 vs MA60)"""
    df = pd.read_csv(RAW_DIR / f"{code}.csv", parse_dates=["date"])
    ma60 = df["close"].rolling(60).mean()
    up = (df["close"] > ma60).fillna(False)
    return {d.strftime("%Y-%m-%d"): ("up" if u else "down")
            for d, u in zip(df["date"], up)}


def main():
    regimes = {c: regime_map(c) for c in ASSETS}
    rows = defaultdict(lambda: defaultdict(list))   # model -> seg -> list of (pred,y) pairs
    for p in sorted(RUN_DIR.glob("*.json")):
        r = json.load(open(p, encoding="utf-8"))
        pred = np.array(r["pred_test"]); y = np.array(r["y_test"])
        dates = r.get("test_dates") or []
        if len(dates) != len(pred):
            continue
        reg = regimes.get(r["code"], {})
        for i, d in enumerate(dates):
            yr = d[:4]
            rows[r["model"]][f"year_{yr}"].append((pred[i], y[i]))
            g = reg.get(d)
            if g:
                rows[r["model"]][f"regime_{g}"].append((pred[i], y[i]))
            rows[r["model"]]["all"].append((pred[i], y[i]))

    out = []
    for m, segs in rows.items():
        for seg, pts in segs.items():
            if len(pts) < 100:
                continue
            pr = np.array([x[0] for x in pts]); yy = np.array([x[1] for x in pts])
            ic = stats.spearmanr(pr, yy).statistic if pr.std() > 1e-12 else np.nan
            acc = float(((pr > 0) == (yy > 0)).mean())
            out.append({"model": m, "segment": seg, "n": len(pts),
                        "ic": round(float(ic), 4), "acc": round(acc, 4)})
    df = pd.DataFrame(out).sort_values(["segment", "model"])
    df.to_csv(RESULTS_DIR / "segments.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    for seg in sorted(df["segment"].unique()):
        sub = df[df["segment"] == seg][["model", "n", "ic", "acc"]]
        print(f"\n== {seg} ==")
        print(sub.to_string(index=False))


if __name__ == "__main__":
    main()
