# -*- coding: utf-8 -*-
"""降换手执行规则实验: 对已落盘预测换不同交易规则回测(无需重训)。

检验"交易成本/换手是瓶颈"假设: 能否把平均收益从负转正。
规则(全部因果, 无前视):
  baseline : 每日 pos=sign(pred), 全仓
  deadband : |pred|>τ 才持仓, 否则空仓(τ=|pred|分位数)
  smooth   : pred 经 EMA(span) 平滑后 sign
  weekly   : 每5交易日才调仓, 其余持有
  sizing   : pos=clip(pred/(2σ), -1, 1) 按置信度分级仓位
  hysteresis: |pred|>τ_hi 进场, |pred|<τ_lo 离场, 其间持有
成本 10bp×|Δpos|。聚合 across 资产, 看哪种规则转正。
"""
import json
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, ASSETS  # noqa: E402

COST = 10 / 1e4


def ema(x, span):
    a = 2 / (span + 1)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def perf(pos, r):
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = pos * r - turn * COST
    cum = float(np.prod(1 + net) - 1)
    sh = float(net.mean() / (net.std() + 1e-12) * np.sqrt(252))
    nav = np.cumprod(1 + net)
    mdd = float((nav / np.maximum.accumulate(nav) - 1).min())
    return {"cum": cum, "sharpe": sh, "mdd": mdd, "turn": float(turn.mean())}


def positions(pred, rule):
    s = np.sign(pred)
    ap = np.abs(pred)
    if rule == "baseline":
        return s
    if rule.startswith("deadband"):
        q = float(rule.split("_")[1])
        tau = np.quantile(ap, q)
        return np.where(ap > tau, s, 0.0)
    if rule.startswith("smooth"):
        span = int(rule.split("_")[1])
        return np.sign(ema(pred, span))
    if rule == "weekly":
        pos = np.zeros(len(pred))
        cur = 0.0
        for i in range(len(pred)):
            if i % 5 == 0:
                cur = s[i]
            pos[i] = cur
        return pos
    if rule == "sizing":
        return np.clip(pred / (2 * pred.std() + 1e-12), -1, 1)
    if rule == "hysteresis":
        hi, lo = np.quantile(ap, 0.7), np.quantile(ap, 0.4)
        pos = np.zeros(len(pred))
        cur = 0.0
        for i in range(len(pred)):
            if ap[i] > hi:
                cur = s[i]
            elif ap[i] < lo:
                cur = 0.0
            pos[i] = cur
        return pos
    raise ValueError(rule)


RULES = ["baseline", "deadband_0.5", "deadband_0.7", "smooth_3", "smooth_5",
         "weekly", "sizing", "hysteresis"]


def load_runs(source):
    if source == "w36":
        rs = [json.load(open(p, encoding="utf-8"))
              for p in glob.glob(str(RESULTS_DIR / "runs_sweep" / "*.json"))]
        return [r for r in rs if r.get("window") == 36 and "pred_test" in r]
    return [json.load(open(p, encoding="utf-8"))
            for p in glob.glob(str(RESULTS_DIR / "runs" / "*.json"))]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="phase1", choices=["phase1", "w36"])
    a = ap.parse_args()
    runs = load_runs(a.source)
    print("数据源: %s, %d runs" % (a.source, len(runs)))
    # 按模型聚合各规则
    by_model = defaultdict(lambda: defaultdict(list))
    overall = defaultdict(list)
    bh = []
    for r in runs:
        pred = np.array(r["pred_test"]); y = np.array(r["y_test"])
        if len(pred) < 30:
            continue
        bh.append(float(np.prod(1 + y) - 1))
        for rule in RULES:
            p = perf(positions(pred, rule), y)
            by_model[r["model"]][rule].append(p)
            overall[rule].append(p)

    def agg(lst):
        return (100 * np.mean([x["cum"] for x in lst]),
                np.mean([x["sharpe"] for x in lst]),
                np.mean([x["turn"] for x in lst]),
                100 * np.mean([x["mdd"] for x in lst]))

    print("买入持有平均累计: %+.1f%%" % (100 * np.mean(bh)))
    print("\n== 全模型平均 (11资产×多seed) ==")
    print("%-14s %9s %8s %9s %8s" % ("规则", "累计收益", "Sharpe", "日均换手", "最大回撤"))
    for rule in RULES:
        c, s, t, m = agg(overall[rule])
        print("%-14s %+8.1f%% %+8.2f %9.3f %+7.1f%%" % (rule, c, s, t, m))

    print("\n== 分模型: baseline vs 最佳降换手规则 ==")
    focus = ["cnn_cfc_attn", "cnn_cfc_ts_attn", "cnn_lstm_attn", "cnn_lstm_qhead", "cnn_only"]
    for m in focus:
        if m not in by_model:
            continue
        base_c, base_s, base_t, _ = agg(by_model[m]["baseline"])
        best_rule = max(RULES[1:], key=lambda ru: agg(by_model[m][ru])[0])
        bc, bs, bt, _ = agg(by_model[m][best_rule])
        print("  %-18s baseline %+6.1f%%(Sh%+.2f,turn%.2f) → %s %+6.1f%%(Sh%+.2f,turn%.2f)"
              % (m, base_c, base_s, base_t, best_rule, bc, bs, bt))

    out = {"overall": {ru: dict(zip(["cum", "sharpe", "turn", "mdd"], agg(overall[ru]))) for ru in RULES},
           "bh_mean": float(np.mean(bh))}
    json.dump(out, open(RESULTS_DIR / "turnover_analysis.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved results/turnover_analysis.json")


if __name__ == "__main__":
    main()
