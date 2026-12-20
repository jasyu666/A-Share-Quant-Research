# -*- coding: utf-8 -*-
"""汇总 results/runs/*.json -> 汇总表(CSV) + 控制台报告。

产出:
    results/summary_by_run.csv      每次运行一行
    results/summary_by_model.csv    model 维度均值±std(跨资产、跨seed)
    results/summary_by_asset.csv    model × asset 维度(跨seed均值)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, ASSETS  # noqa: E402

RUN_DIR = RESULTS_DIR / "runs"
METRIC_KEYS = ["rmse", "mae", "dir_acc", "ic", "rank_ic", "auc"]
BT_KEYS = ["cum_ret", "ann_ret", "sharpe", "max_dd", "win_rate", "bh_cum_ret", "bh_sharpe"]


def collect() -> pd.DataFrame:
    rows = []
    for p in sorted(RUN_DIR.glob("*.json")):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        row = {"model": r["model"], "code": r["code"], "seed": r["seed"],
               "n_params": r.get("n_params"), "train_time_s": r.get("train_time_s")}
        row.update({f"m_{k}": r["metrics"].get(k) for k in METRIC_KEYS})
        row.update({f"bt_{k}": r["backtest"].get(k) for k in BT_KEYS})
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["name"] = df["code"].map(lambda c: ASSETS.get(c, {}).get("name", c))
        df["sector"] = df["code"].map(lambda c: ASSETS.get(c, {}).get("sector", ""))
        df["type"] = df["code"].map(lambda c: ASSETS.get(c, {}).get("type", ""))
    return df


def agg(df: pd.DataFrame, by: list) -> pd.DataFrame:
    val_cols = [c for c in df.columns if c.startswith(("m_", "bt_"))]
    g = df.groupby(by, dropna=False)[val_cols].agg(["mean", "std", "count"])
    g.columns = ["__".join(c) for c in g.columns]
    return g.reset_index()


def main():
    df = collect()
    if df.empty:
        print("no runs found")
        return
    df.to_csv(RESULTS_DIR / "summary_by_run.csv", index=False, encoding="utf-8-sig")
    agg(df, ["model"]).to_csv(RESULTS_DIR / "summary_by_model.csv",
                              index=False, encoding="utf-8-sig")
    agg(df, ["model", "code", "name", "type"]).to_csv(
        RESULTS_DIR / "summary_by_asset.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    print("== 按模型汇总(跨资产跨seed) ==")
    t = agg(df, ["model"])[["model", "m_dir_acc__mean", "m_dir_acc__std", "m_ic__mean",
                            "m_rank_ic__mean", "m_rmse__mean", "m_auc__mean",
                            "bt_sharpe__mean", "bt_cum_ret__mean", "bt_max_dd__mean",
                            "bt_bh_sharpe__mean"]]
    print(t.round(4).to_string(index=False))
    print("\n== 按资产汇总(跨seed) ==")
    t2 = agg(df, ["model", "code"])[["model", "code", "m_dir_acc__mean", "m_ic__mean",
                                     "m_auc__mean", "bt_sharpe__mean"]]
    print(t2.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
