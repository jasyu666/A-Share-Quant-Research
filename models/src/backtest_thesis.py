# -*- coding: utf-8 -*-
"""Phase J 论文回测汇总: 8模型 × 三口径(cc/oo/vwap) × 三执行(无降换手/滞回/持续性)。
另汇总预测指标(IC/acc)。输出 thesis_backtest.json + thesis_prediction.csv + 控制台表。
"""
import json
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, ASSETS  # noqa: E402
from backtest_vwap import asset_returns  # noqa: E402
from backtest_turnover import perf, positions  # noqa: E402
from tau_sweep import hysteresis_causal  # noqa: E402
from tau_sweep2 import persistence_causal  # noqa: E402

THESIS_DIR = RESULTS_DIR / "runs_thesis"
ORDER = ["lstm_only", "cnn_only", "lgbm", "ridge",
         "cnn_lstm_attn", "cnn_cfc_attn", "cnn_cfc_ts_attn", "cnn_lstm_qhead"]
LABEL = {"lstm_only": "纯LSTM", "cnn_only": "纯CNN", "lgbm": "LightGBM", "ridge": "Ridge",
         "cnn_lstm_attn": "M1 CNN-LSTM-Attn", "cnn_cfc_attn": "M2 CNN-CfC-Attn",
         "cnn_cfc_ts_attn": "M2-ts CfC(Δt)", "cnn_lstm_qhead": "M3 LSTM-量子头"}
RULES = {"无降换手": lambda pr: positions(pr, "baseline"),
         "滞回(0.8,0.5)": lambda pr: hysteresis_causal(pr, 0.8, 0.5),
         "持续性N20p0.8": lambda pr: persistence_causal(pr, 20, 0.8)}


def main():
    runs = [json.load(open(p, encoding="utf-8")) for p in glob.glob(str(THESIS_DIR / "*.json"))]
    cache = {}
    bt = defaultdict(list)   # (model, 口径, rule) -> perf list
    pred = defaultdict(lambda: defaultdict(list))  # model -> metric
    for r in runs:
        c = r["code"]
        if c not in cache:
            cache[c] = asset_returns(c)
        rm = cache[c]
        if rm is None:
            continue
        for k in ["ic", "rank_ic", "dir_acc", "auc", "rmse"]:
            pred[r["model"]][k].append(r["metrics"].get(k, np.nan))
        p = np.array(r["pred_test"]); dates = r["test_dates"]
        cc = np.array([rm.get(d, (np.nan,) * 3)[0] for d in dates])
        oo = np.array([rm.get(d, (np.nan,) * 3)[1] for d in dates])
        vw = np.array([rm.get(d, (np.nan,) * 3)[2] for d in dates])
        mk = np.isfinite(cc) & np.isfinite(oo) & np.isfinite(vw)
        p, cc, oo, vw = p[mk], cc[mk], oo[mk], vw[mk]
        if len(p) < 30:
            continue
        for rn, fn in RULES.items():
            pos = fn(p)
            for nm, ret in [("cc", cc), ("oo", oo), ("vwap", vw)]:
                bt[(r["model"], nm, rn)].append(perf(pos, ret))

    def m(l, k):
        return np.nanmean([x[k] for x in l]) if l else np.nan

    # 预测指标表
    prow = []
    for mdl in ORDER:
        if mdl not in pred:
            continue
        prow.append({"模型": LABEL[mdl],
                     "IC": round(np.nanmean(pred[mdl]["ic"]), 4),
                     "RankIC": round(np.nanmean(pred[mdl]["rank_ic"]), 4),
                     "方向acc": round(np.nanmean(pred[mdl]["dir_acc"]), 3),
                     "AUC": round(np.nanmean(pred[mdl]["auc"]), 3)})
    pdf = pd.DataFrame(prow)
    pdf.to_csv(RESULTS_DIR / "thesis_prediction.csv", index=False, encoding="utf-8-sig")
    print("== 预测指标(窗口36, 跨资产跨seed) ==")
    print(pdf.to_string(index=False))

    # 回测表: 每口径一张 (模型 × 规则)
    out = {}
    for nm in ["cc", "oo", "vwap"]:
        print(f"\n== 回测 {nm} 口径 (累计收益% / Sharpe) ==")
        print("%-18s %16s %16s %16s" % ("模型", "无降换手", "滞回(0.8,0.5)", "持续性N20p0.8"))
        for mdl in ORDER:
            cells = []
            for rn in RULES:
                l = bt[(mdl, nm, rn)]
                cells.append("%+6.1f%%/%+.2f" % (100 * m(l, "cum"), m(l, "sharpe")))
                out[f"{mdl}|{nm}|{rn}"] = {"cum": float(m(l, "cum")), "sharpe": float(m(l, "sharpe")),
                                           "turn": float(m(l, "turn")), "mdd": float(m(l, "mdd"))}
            print("%-18s %16s %16s %16s" % (LABEL[mdl], *cells))
    json.dump(out, open(RESULTS_DIR / "thesis_backtest.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved thesis_backtest.json + thesis_prediction.csv")


if __name__ == "__main__":
    main()
