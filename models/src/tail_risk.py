# -*- coding: utf-8 -*-
"""尾部风险/异常信号识别分析(回应"平均IC上升不能证明正确")。

平均IC对尾部盲视。本脚本专看极端日:
  - 异常日(|y|>=90分位)的方向准确率 / IC
  - 崩盘日(y<=10分位)漏判率(pred>0 占比, 没识别下跌)
  - 策略最坏单日损失 / 最大回撤
对比短窗 vs 长窗(稀释)在异常识别上的差异。
数据: Phase D runs_window(含pred_test/y_test), W24_short vs W120_short。
"""
import json
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, ASSETS  # noqa: E402


def tail_metrics(pred, y):
    ap = np.abs(y)
    thr_anom = np.quantile(ap, 0.90)
    thr_crash = np.quantile(y, 0.10)
    anom = ap >= thr_anom
    crash = y <= thr_crash
    sign_ok = (np.sign(pred) == np.sign(y))
    # 策略最坏单日(pos=sign(pred))
    pos = np.sign(pred)
    day_pnl = pos * y
    return {
        "acc_all": float(sign_ok.mean()),
        "acc_anom": float(sign_ok[anom].mean()) if anom.any() else np.nan,
        "ic_anom": float(np.corrcoef(pred[anom], y[anom])[0, 1]) if anom.sum() > 3 else np.nan,
        "crash_miss": float((pred[crash] > 0).mean()) if crash.any() else np.nan,  # 崩盘日漏判
        "crash_acc": float(sign_ok[crash].mean()) if crash.any() else np.nan,
        "worst_day": float(day_pnl.min()),
        "mean_abs_pred_anom": float(np.abs(pred[anom]).mean()) if anom.any() else np.nan,
        "mean_abs_pred_norm": float(np.abs(pred[~anom]).mean()) if (~anom).any() else np.nan,
        "n_anom": int(anom.sum()),
    }


def main():
    runs = [json.load(open(p, encoding="utf-8"))
            for p in glob.glob(str(RESULTS_DIR / "runs_window" / "*.json"))]
    # 按 model×cond 聚合
    agg = defaultdict(lambda: defaultdict(list))
    for r in runs:
        pred = np.array(r["pred_test"]); y = np.array(r["y_test"])
        if len(pred) < 30:
            continue
        tm = tail_metrics(pred, y)
        for k, v in tm.items():
            agg[(r["model"], r["cond"])][k].append(v)

    keys = ["acc_all", "acc_anom", "crash_acc", "crash_miss", "ic_anom", "worst_day"]
    print("== 异常信号识别: 短窗 W24 vs 长窗 W120 (跨资产跨seed均值) ==")
    print("%-16s %-12s %8s %8s %8s %9s %8s %9s" %
          ("模型", "条件", "总acc", "异常acc", "崩盘acc", "崩盘漏判", "异常IC", "最坏日"))
    for m in ["cnn_cfc_attn", "cnn_lstm_attn"]:
        for cond in ["W24_short", "W120_short"]:
            a = agg.get((m, cond))
            if not a:
                continue
            mean = {k: np.nanmean(a[k]) for k in keys}
            print("%-16s %-12s %8.3f %8.3f %8.3f %9.3f %+8.3f %+8.2f%%" %
                  (m, cond, mean["acc_all"], mean["acc_anom"], mean["crash_acc"],
                   mean["crash_miss"], mean["ic_anom"], 100 * mean["worst_day"]))

    # 异常日预测幅度是否放大(模型是否把大波动预测为大)
    print("\n== 异常日 vs 正常日 平均|预测| (是否识别波动放大) ==")
    for m in ["cnn_cfc_attn", "cnn_lstm_attn"]:
        for cond in ["W24_short", "W120_short"]:
            a = agg.get((m, cond))
            if not a:
                continue
            an = np.nanmean(a["mean_abs_pred_anom"]); no = np.nanmean(a["mean_abs_pred_norm"])
            print("  %-16s %-12s 异常|pred|=%.4f 正常|pred|=%.4f 比=%.2f" %
                  (m, cond, an, no, an / (no + 1e-12)))

    out = {f"{m}|{c}": {k: float(np.nanmean(v)) for k, v in agg[(m, c)].items()}
           for (m, c) in agg}
    json.dump(out, open(RESULTS_DIR / "tail_risk_analysis.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved results/tail_risk_analysis.json")


def sweep_tail():
    """崩盘识别 vs 窗口曲线(需 runs_sweep 含 pred_test/y_test)。"""
    runs = [json.load(open(p, encoding="utf-8"))
            for p in glob.glob(str(RESULTS_DIR / "runs_sweep" / "*.json"))]
    runs = [r for r in runs if "pred_test" in r]
    if not runs:
        print("sweep 无预测数据, 请先重跑 exp_windowsweep(已存预测)")
        return
    agg = defaultdict(lambda: defaultdict(list))
    for r in runs:
        tm = tail_metrics(np.array(r["pred_test"]), np.array(r["y_test"]))
        for k, v in tm.items():
            agg[(r["model"], r["window"])][k].append(v)
    windows = sorted({w for _, w in agg})
    out = {}
    for m in ["cnn_cfc_attn", "cnn_lstm_attn"]:
        print(f"\n== {m}: 崩盘识别 vs 窗口 ==")
        print("%5s %9s %9s %9s %9s" % ("窗口", "崩盘漏判", "崩盘acc", "异常acc", "异常IC"))
        out[m] = {}
        for w in windows:
            a = agg.get((m, w))
            if not a:
                continue
            cm = np.nanmean(a["crash_miss"]); ca = np.nanmean(a["crash_acc"])
            aa = np.nanmean(a["acc_anom"]); ia = np.nanmean(a["ic_anom"])
            out[m][w] = {"crash_miss": float(cm), "crash_acc": float(ca),
                         "acc_anom": float(aa), "ic_anom": float(ia)}
            print("%5d %9.3f %9.3f %9.3f %+9.3f" % (w, cm, ca, aa, ia))
    json.dump(out, open(RESULTS_DIR / "tail_sweep_analysis.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved results/tail_sweep_analysis.json")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true", help="分析窗口扫描的崩盘识别曲线")
    a = ap.parse_args()
    if a.sweep:
        sweep_tail()
    else:
        main()
