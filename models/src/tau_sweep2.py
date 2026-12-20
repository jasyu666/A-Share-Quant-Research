# -*- coding: utf-8 -*-
"""阈值加密加宽 + 持续性规则(回应"过强阈值忽略长期稳健信号")。

① deadband 细网格 q∈[0.1,0.95](下探低阈值);
② persistence: N天同号比例 |mean(sign(pred[t-N+1:t+1]))|>τ_p 则持仓(捕捉稳定趋势, 不看瞬时幅度);
③ combined: |pred|>τ_mag(因果分位) OR 持续性达标。
全部因果, VWAP 口径。
"""
import json
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR  # noqa: E402
from tau_sweep import get_pred_vwap, deadband_causal, WARMUP  # noqa: E402
from backtest_turnover import perf  # noqa: E402


def persistence_causal(pred, N, tau_p):
    s = np.sign(pred)
    pos = np.zeros(len(pred))
    for t in range(max(N, WARMUP), len(pred)):
        stable = np.mean(s[t - N + 1:t + 1])
        pos[t] = np.sign(stable) if abs(stable) > tau_p else 0.0
    return pos


def combined_causal(pred, q_mag, N, tau_p):
    ap = np.abs(pred); s = np.sign(pred)
    pos = np.zeros(len(pred))
    for t in range(max(N, WARMUP), len(pred)):
        tau = np.quantile(ap[:t], q_mag)
        stable = np.mean(s[t - N + 1:t + 1])
        if ap[t] > tau:
            pos[t] = s[t]
        elif abs(stable) > tau_p:
            pos[t] = np.sign(stable)
        else:
            pos[t] = 0.0
    return pos


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="w36", choices=["phase1", "w36"])
    a = ap.parse_args()
    if a.source == "w36":
        runs = [json.load(open(p, encoding="utf-8"))
                for p in glob.glob(str(RESULTS_DIR / "runs_sweep" / "*.json"))]
        runs = [r for r in runs if r.get("window") == 36 and "pred_test" in r]
    else:
        runs = [json.load(open(p, encoding="utf-8"))
                for p in glob.glob(str(RESULTS_DIR / "runs" / "*.json"))]
    data = get_pred_vwap(runs)

    def evaluate(fn):
        agg = defaultdict(list)
        for m, pred, vw in data:
            if len(pred) < 30:
                continue
            p = perf(fn(pred), vw)
            agg["all"].append(p); agg[m].append(p)
        return agg

    def m(lst, k):
        return np.nanmean([x[k] for x in lst]) if lst else np.nan

    def row(label, agg, res, key):
        cfc = m(agg.get("cnn_cfc_attn", []), "cum")
        print("%-18s %+8.1f%% %+7.2f %7.3f %+7.1f%% | %+6.1f%%" %
              (label, 100 * m(agg["all"], "cum"), m(agg["all"], "sharpe"),
               m(agg["all"], "turn"), 100 * m(agg["all"], "mdd"), 100 * cfc))
        res[key] = {"cum": float(m(agg["all"], "cum")), "sharpe": float(m(agg["all"], "sharpe")),
                    "turn": float(m(agg["all"], "turn")), "mdd": float(m(agg["all"], "mdd")),
                    "cfc_cum": float(cfc)}

    res = {}
    print("== deadband 细网格 (因果, VWAP, %s) ==" % a.source)
    print("%-18s %9s %7s %7s %8s | %s" % ("q", "累计", "Sharpe", "换手", "回撤", "CfC"))
    for q in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
        row(f"q={q}", evaluate(lambda pr, q=q: deadband_causal(pr, q)), res, f"db_{q}")

    print("\n== persistence 持续性 (N天同号比例>τ_p, 因果, VWAP, %s) ==" % a.source)
    print("%-18s %9s %7s %7s %8s | %s" % ("(N,τ_p)", "累计", "Sharpe", "换手", "回撤", "CfC"))
    for N in [5, 10, 20]:
        for tp in [0.5, 0.6, 0.7, 0.8]:
            row(f"N{N},p{tp}", evaluate(lambda pr, N=N, tp=tp: persistence_causal(pr, N, tp)),
                res, f"pers_{N}_{tp}")

    print("\n== combined (幅度 OR 持续性, 因果, VWAP, %s) ==" % a.source)
    print("%-18s %9s %7s %7s %8s | %s" % ("(q,N,τ_p)", "累计", "Sharpe", "换手", "回撤", "CfC"))
    for q, N, tp in [(0.7, 10, 0.6), (0.8, 10, 0.6), (0.7, 10, 0.7),
                     (0.8, 10, 0.7), (0.8, 20, 0.6), (0.7, 5, 0.6)]:
        row(f"q{q},N{N},p{tp}",
            evaluate(lambda pr, q=q, N=N, tp=tp: combined_causal(pr, q, N, tp)),
            res, f"comb_{q}_{N}_{tp}")

    json.dump(res, open(RESULTS_DIR / f"tau_sweep2_{a.source}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved results/tau_sweep2_%s.json" % a.source)


if __name__ == "__main__":
    main()
