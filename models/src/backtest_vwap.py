# -*- coding: utf-8 -*-
"""VWAP 口径回测(最贴近现实的可成交价基准)。

执行模型: t 收盘出信号 -> t+1 全天按 VWAP 买入 -> t+2 按 VWAP 卖出(T+1)。
收益 r_vwap[t] = ln(VWAP_{t+2}/VWAP_{t+1})。
VWAP = 成交额/成交量; 自动识别东财"手"(×100)与新浪"股"。
对比 cc(理想)/oo(开盘)/vwap(现实) 三口径, 叠加降换手规则。
"""
import json
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, RAW_DIR, RAW_POOL, ASSETS  # noqa: E402
from backtest_turnover import positions, perf, RULES  # noqa: E402


def vwap_series(df):
    v = df["amount"].astype(float) / df["volume"].astype(float)
    if v.median() > 10 * df["close"].median():   # 东财"手" -> 股
        v = v / 100.0
    return v


def asset_returns(code):
    """date -> (r_cc, r_oo, r_vwap), 按交易日历前瞻。"""
    for d in (RAW_DIR, RAW_POOL):
        p = d / f"{code}.csv"
        if p.exists():
            df = pd.read_csv(p, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
            break
    else:
        return None
    df["vwap"] = vwap_series(df)
    c, o, vw = df["close"], df["open"], df["vwap"]
    r_cc = np.log(c.shift(-1) / c)
    r_oo = np.log(o.shift(-2) / o.shift(-1))
    r_vw = np.log(vw.shift(-2) / vw.shift(-1))
    out = {}
    for i, dt in enumerate(df["date"]):
        out[dt.strftime("%Y-%m-%d")] = (
            float(r_cc.iloc[i]) if pd.notna(r_cc.iloc[i]) else np.nan,
            float(r_oo.iloc[i]) if pd.notna(r_oo.iloc[i]) else np.nan,
            float(r_vw.iloc[i]) if pd.notna(r_vw.iloc[i]) else np.nan)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="phase1", choices=["phase1", "w36"])
    a = ap.parse_args()
    if a.source == "w36":
        runs = [json.load(open(p, encoding="utf-8"))
                for p in glob.glob(str(RESULTS_DIR / "runs_sweep" / "*.json"))]
        runs = [r for r in runs if r.get("window") == 36 and "pred_test" in r]
    else:
        runs = [json.load(open(p, encoding="utf-8"))
                for p in glob.glob(str(RESULTS_DIR / "runs" / "*.json"))]

    ret_cache = {}
    date_cache = {}
    # 三口径 × 规则 聚合
    agg = defaultdict(list)        # (口径, rule) -> perf list
    by_model = defaultdict(list)   # (model, 口径, rule) -> perf list
    for r in runs:
        code = r["code"]
        if code not in ret_cache:
            ret_cache[code] = asset_returns(code)
        rm = ret_cache[code]
        if rm is None:
            continue
        pred = np.array(r["pred_test"])
        dates = r.get("test_dates")
        if dates is None:                       # 扫描运行未存日期, 按窗口重建
            key = (code, r.get("window", 30))
            if key not in date_cache:
                from dataset import AssetDataset
                ds = AssetDataset(code, seq_len=key[1])
                date_cache[key] = [str(np.datetime_as_string(d, unit="D"))
                                   for d in ds.dates[ds.idx_test]]
            dates = date_cache[key]
        cc = np.array([rm.get(d, (np.nan,)*3)[0] for d in dates])
        oo = np.array([rm.get(d, (np.nan,)*3)[1] for d in dates])
        vw = np.array([rm.get(d, (np.nan,)*3)[2] for d in dates])
        mask = np.isfinite(cc) & np.isfinite(oo) & np.isfinite(vw)
        pred, cc, oo, vw = pred[mask], cc[mask], oo[mask], vw[mask]
        if len(pred) < 30:
            continue
        for rule in RULES:
            pos = positions(pred, rule)
            for name, ret in [("cc", cc), ("oo", oo), ("vwap", vw)]:
                p = perf(pos, ret)
                agg[(name, rule)].append(p)
                by_model[(r["model"], name, rule)].append(p)

    def m(lst, k):
        return np.nanmean([x[k] for x in lst])

    print("== 三口径 × 全规则 (全模型平均, %s) ==" % a.source)
    print("%-6s %-13s %9s %8s %8s %9s" % ("口径", "规则", "累计收益", "Sharpe", "换手", "最大回撤"))
    for name in ["cc", "oo", "vwap"]:
        for rule in RULES:
            lst = agg[(name, rule)]
            print("%-6s %-13s %+8.1f%% %+8.2f %8.3f %+8.1f%%" %
                  (name, rule, 100 * m(lst, "cum"), m(lst, "sharpe"),
                   m(lst, "turn"), 100 * m(lst, "mdd")))
        print()

    print("\n== VWAP口径 分模型 (baseline vs hysteresis) ==")
    for mdl in ["cnn_cfc_attn", "cnn_lstm_attn", "cnn_lstm_qhead", "cnn_only"]:
        b = by_model.get((mdl, "vwap", "baseline")); h = by_model.get((mdl, "vwap", "hysteresis"))
        if b and h:
            print("  %-18s baseline %+6.1f%%(Sh%+.2f) → hysteresis %+6.1f%%(Sh%+.2f)" %
                  (mdl, 100 * m(b, "cum"), m(b, "sharpe"), 100 * m(h, "cum"), m(h, "sharpe")))

    out = {f"{n}|{ru}": {"cum": float(m(agg[(n, ru)], "cum")),
                         "sharpe": float(m(agg[(n, ru)], "sharpe")),
                         "turn": float(m(agg[(n, ru)], "turn")),
                         "mdd": float(m(agg[(n, ru)], "mdd"))}
           for n in ["cc", "oo", "vwap"] for ru in RULES}
    json.dump(out, open(RESULTS_DIR / f"vwap_backtest_{a.source}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved results/vwap_backtest_%s.json" % a.source)


if __name__ == "__main__":
    main()
