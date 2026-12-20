# -*- coding: utf-8 -*-
"""τ 阈值精修(因果版, 无前视)。

修正: 阈值用扩张窗口(仅 t 之前的预测分位数), 而非全测试集分位数(前视)。
扫描:
  deadband  q ∈ {0.3..0.9}        τ_t = quantile(|pred[:t]|, q)
  hysteresis (q_hi,q_lo) 组合      τ_hi/lo 同样因果扩张
评估: VWAP 现实口径, 收益/Sharpe/换手/回撤。
用法: python tau_sweep.py --source w36
"""
import json
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR  # noqa: E402
from backtest_vwap import asset_returns  # noqa: E402
from backtest_turnover import perf  # noqa: E402

WARMUP = 20


def deadband_causal(pred, q):
    ap = np.abs(pred); s = np.sign(pred)
    pos = np.zeros(len(pred))
    for t in range(WARMUP, len(pred)):
        tau = np.quantile(ap[:t], q)
        pos[t] = s[t] if ap[t] > tau else 0.0
    return pos


def hysteresis_causal(pred, qhi, qlo):
    ap = np.abs(pred); s = np.sign(pred)
    pos = np.zeros(len(pred)); cur = 0.0
    for t in range(WARMUP, len(pred)):
        hi = np.quantile(ap[:t], qhi); lo = np.quantile(ap[:t], qlo)
        if ap[t] > hi:
            cur = s[t]
        elif ap[t] < lo:
            cur = 0.0
        pos[t] = cur
    return pos


EXEC_W = 90   # 执行层滚动窗口( regime 尺度, ~4.5月), 与模型局部自适应一致


def hysteresis_lo(pred, qhi, qlo, W=EXEC_W):
    """纯多+局部性一致: 默认滚动(遗忘)窗口滞回再截断[0,1]。
    禁用扩张全历史门控(其被极值投毒→长死区, 且抵消 CfC 局部自适应, 见 DESIGN§7/REPORT§15.6 D1)。"""
    return hysteresis_roll(pred, qhi, qlo, W=W, lo_only=True)


def hysteresis_lo_exp(pred, qhi, qlo):
    """legacy 对照: 扩张全历史分位纯多(已知缺陷 D1, 仅留作消融)。"""
    return np.maximum(hysteresis_causal(pred, qhi, qlo), 0.0)


def hysteresis_roll(pred, qhi, qlo, W=90, lo_only=True):
    """滚动(遗忘)窗口因果滞回: tau_t=quantile(|pred[t-W:t]|, q)。
    修正扩张窗口"阈值追波动+永不遗忘"导致的高波动股死区/踏空爆发。仍因果(仅用t之前)。"""
    ap = np.abs(pred); s = np.sign(pred)
    pos = np.zeros(len(pred)); cur = 0.0
    for t in range(WARMUP, len(pred)):
        win = ap[max(0, t - W):t]
        hi = np.quantile(win, qhi); lo = np.quantile(win, qlo)
        if ap[t] > hi:
            cur = s[t]
        elif ap[t] < lo:
            cur = 0.0
        pos[t] = cur
    return np.maximum(pos, 0.0) if lo_only else pos


def get_pred_vwap(runs):
    """返回 [(model, pred, vwap_ret)] 对齐有限值。"""
    cache = {}; date_cache = {}
    out = []
    for r in runs:
        code = r["code"]
        if code not in cache:
            cache[code] = asset_returns(code)
        rm = cache[code]
        if rm is None:
            continue
        pred = np.array(r["pred_test"])
        dates = r.get("test_dates")
        if dates is None:
            key = (code, r.get("window", 30))
            if key not in date_cache:
                from dataset import AssetDataset
                ds = AssetDataset(code, seq_len=key[1])
                date_cache[key] = [str(np.datetime_as_string(d, unit="D"))
                                   for d in ds.dates[ds.idx_test]]
            dates = date_cache[key]
        vw = np.array([rm.get(d, (np.nan,) * 3)[2] for d in dates])
        n = min(len(pred), len(vw))
        pred, vw = pred[:n], vw[:n]
        mask = np.isfinite(vw)
        out.append((r["model"], pred[mask], vw[mask]))
    return out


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

    def evaluate(rule_fn):
        agg = defaultdict(list)
        for m, pred, vw in data:
            if len(pred) < 30:
                continue
            p = perf(rule_fn(pred), vw)
            agg["all"].append(p); agg[m].append(p)
        return agg

    def m(lst, k):
        return np.nanmean([x[k] for x in lst]) if lst else np.nan

    results = {}
    print("== deadband τ 扫描 (因果扩张窗口, VWAP口径, %s) ==" % a.source)
    print("%6s %9s %8s %8s %9s | %s" % ("q", "累计", "Sharpe", "换手", "回撤", "CfC累计"))
    for q in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        agg = evaluate(lambda pr, q=q: deadband_causal(pr, q))
        cfc = m(agg.get("cnn_cfc_attn", []), "cum")
        print("%6.1f %+8.1f%% %+8.2f %8.3f %+8.1f%% | %+6.1f%%" %
              (q, 100 * m(agg["all"], "cum"), m(agg["all"], "sharpe"),
               m(agg["all"], "turn"), 100 * m(agg["all"], "mdd"), 100 * cfc))
        results[f"deadband_{q}"] = {"cum": float(m(agg["all"], "cum")),
                                    "sharpe": float(m(agg["all"], "sharpe")),
                                    "turn": float(m(agg["all"], "turn")),
                                    "mdd": float(m(agg["all"], "mdd")),
                                    "cfc_cum": float(cfc)}

    print("\n== hysteresis (q_hi,q_lo) 扫描 (因果, VWAP, %s) ==" % a.source)
    print("%12s %9s %8s %8s %9s | %s" % ("(hi,lo)", "累计", "Sharpe", "换手", "回撤", "CfC累计"))
    for qhi, qlo in [(0.6, 0.3), (0.7, 0.3), (0.8, 0.3), (0.7, 0.4),
                     (0.8, 0.4), (0.6, 0.4), (0.8, 0.5), (0.9, 0.5)]:
        agg = evaluate(lambda pr, h=qhi, l=qlo: hysteresis_causal(pr, h, l))
        cfc = m(agg.get("cnn_cfc_attn", []), "cum")
        print("%12s %+8.1f%% %+8.2f %8.3f %+8.1f%% | %+6.1f%%" %
              (f"({qhi},{qlo})", 100 * m(agg["all"], "cum"), m(agg["all"], "sharpe"),
               m(agg["all"], "turn"), 100 * m(agg["all"], "mdd"), 100 * cfc))
        results[f"hyst_{qhi}_{qlo}"] = {"cum": float(m(agg["all"], "cum")),
                                        "sharpe": float(m(agg["all"], "sharpe")),
                                        "turn": float(m(agg["all"], "turn")),
                                        "mdd": float(m(agg["all"], "mdd")),
                                        "cfc_cum": float(cfc)}

    json.dump(results, open(RESULTS_DIR / f"tau_sweep_{a.source}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved results/tau_sweep_%s.json" % a.source)


if __name__ == "__main__":
    main()
