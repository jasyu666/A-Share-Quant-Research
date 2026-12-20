# -*- coding: utf-8 -*-
"""IC 对比: 深度模型预测信号 vs 传统规则策略信号(RSI/网格) 对次日收益的预测力。

问题: 深度模型相对课堂规则策略的优势是否体现在"预测力"上?
口径: 与 baseline_strategies 完全相同的掩码; 目标 y = 次日对数收益 r_cc = ln(c[t+1]/c[t]);
      信号均为 t 日收盘可得(因果)。窗口: ① 样本外测试窗(与模型可比) ② 全区间 2017-01 起(仅规则信号,
      用于检验规则信号 IC 是否窗口依赖; 模型无全区间样本外预测)。
信号定义(越大=预期次日收益越高):
  RSI(14)/RSI(6): 50 − RSI(超卖程度);
  网格-固定锚: (P0 − c_t)/P0(相对锚价折价);  网格-滚动锚: (MA20 − c_t)/c_t;
  M1/M2/M2-ts: 模型预测 pred_test(另报 3 seed 一致性)。
输出: results/ic_compare.csv + figures/06_baseline/ic_compare.png + 控制台表。

注意(读表必读): 网格"折价"是慢变状态信号而非预测模型, 且 11 个资产共享同一段行情,
资产间 IC 非独立样本, t 值偏乐观; 状态信号的 IC 高低与窗口行情强相关(本脚本双窗口即为检验此事)。
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR, ASSETS  # noqa: E402
from baseline_strategies import load_px, returns_frame, rsi_wilder  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

THESIS_DIR = RESULTS_DIR / "runs_thesis"
FIG_BASE = FIG_DIR / "06_baseline"
FULL_START = "2017-01-01"
ML = {"cnn_lstm_attn": "M1 CNN-LSTM-Attn 预测",
      "cnn_cfc_attn": "M2 CNN-CfC-Attn 预测(1D-CFC-注意力)",
      "cnn_cfc_ts_attn": "M2-ts CfC(Δt) 预测",
      "lstm_only": "纯LSTM 预测"}
# 报告用"时序模型对比"子集(纯LSTM 与 CfC 系; 传统决策模型不参与 IC 对比)
MODEL_IC_ROWS = ["纯LSTM 预测", "M2 CNN-CfC-Attn 预测(1D-CFC-注意力)", "M2-ts CfC(Δt) 预测"]


def ic_row(score, y):
    s, yy = pd.Series(score), pd.Series(y)
    return (float(s.corr(yy)), float(s.corr(yy, method="spearman")),
            float((np.sign(score) == np.sign(y)).mean()))


def rule_signals(df, ev, mk):
    c = df["close"]
    cc_t = c.to_numpy()[ev][mk]
    p0 = float(c.iloc[ev[0]])
    ma20 = c.rolling(20, min_periods=20).mean().fillna(c).to_numpy()[ev][mk]
    return {
        "RSI(14) 超卖度 50−RSI": 50.0 - rsi_wilder(c, 14).to_numpy()[ev][mk],
        "RSI(6) 超卖度 50−RSI": 50.0 - rsi_wilder(c, 6).to_numpy()[ev][mk],
        "网格-固定锚 相对折价": (p0 - cc_t) / p0,
        "网格-滚动锚 相对折价": (ma20 - cc_t) / cc_t,
    }


def main():
    runs = [json.load(open(p, encoding="utf-8")) for p in glob.glob(str(THESIS_DIR / "*.json"))]
    test_win, preds = {}, defaultdict(list)
    for r in runs:
        test_win.setdefault(r["code"], r["test_dates"])
        if r["model"] in ML:
            preds[(r["model"], r["code"])].append((np.array(r["pred_test"]), r.get("seed")))

    rows = defaultdict(list)        # (窗口, 信号) -> [(ic, ric, da)]
    seed_pos = defaultdict(list)    # 信号 -> [该资产各 seed IC>0 的比例]
    for code in ASSETS:
        df = load_px(code)
        if df is None:
            continue
        rdf = returns_frame(df)
        for window, pick in [
            ("测试窗", lambda: np.where(df["date"].isin(pd.to_datetime(test_win.get(code, []))))[0]),
            ("全区间", lambda: np.where((df["date"] >= FULL_START) & (df["close"] > 0))[0]),
        ]:
            ev = pick()
            if len(ev) < 30:
                continue
            sub = rdf.iloc[ev]
            mk = (np.isfinite(sub["r_cc"]) & np.isfinite(sub["r_oo"]) & np.isfinite(sub["r_vw"])).to_numpy()
            y = sub["r_cc"].to_numpy()[mk]
            if len(y) < 30:
                continue
            for name, s in rule_signals(df, ev, mk).items():
                ok = np.isfinite(s)
                if ok.sum() >= 30:
                    rows[(window, name)].append(ic_row(s[ok], y[ok]))
            if window == "测试窗":
                for (mdl, cd), lst in preds.items():
                    if cd != code:
                        continue
                    arrs = [p[mk] for p, _ in lst if len(p) == len(ev)]
                    if not arrs:
                        continue
                    name = ML[mdl]
                    rows[(window, name)].append(ic_row(np.mean(arrs, axis=0), y))
                    ics = [ic_row(a, y)[0] for a in arrs]
                    seed_pos[name].append(float(np.mean([v > 0 for v in ics])))

    out = []
    for (window, name), lst in rows.items():
        ic = np.array([x[0] for x in lst])
        ric = np.array([x[1] for x in lst])
        da = np.array([x[2] for x in lst])
        t = ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic))) if len(ic) > 1 else np.nan
        sp = seed_pos.get(name)
        out.append({"窗口": window, "信号": name, "IC均值": ic.mean(), "t值": t,
                    "RankIC均值": ric.mean(), "方向准确率": da.mean(),
                    "IC>0资产数": int((ic > 0).sum()), "n资产": len(ic),
                    "跨seed IC>0比例": float(np.mean(sp)) if sp else np.nan})
    d = pd.DataFrame(out)
    for c in ["IC均值", "t值", "RankIC均值", "方向准确率", "跨seed IC>0比例"]:
        d[c] = d[c].round(4)
    d = d.sort_values(["窗口", "IC均值"], ascending=[True, False])
    d.to_csv(RESULTS_DIR / "ic_compare.csv", index=False, encoding="utf-8-sig")
    print("== IC 对比(目标=次日对数收益 r_cc; 测试窗=与模型同窗, 全区间=仅规则信号稳健性) ==")
    print(d.to_string(index=False))

    # 图: 双面板
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    for ax, window in zip(axes, ["测试窗", "全区间"]):
        dd = d[d["窗口"] == window].sort_values("IC均值", ascending=False)
        x = np.arange(len(dd))
        w = 0.38
        ax.bar(x - w / 2, dd["IC均值"], w, label="IC(Pearson)", color="#1f77b4")
        ax.bar(x + w / 2, dd["RankIC均值"], w, label="RankIC(Spearman)", color="#ff7f0e")
        for xi, (v, t) in enumerate(zip(dd["IC均值"], dd["t值"])):
            ax.annotate(f"t={t:.2f}", (xi - w / 2, v), textcoords="offset points",
                        xytext=(0, 3 if v >= 0 else -12), ha="center", fontsize=8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(dd["信号"], rotation=18, fontsize=8)
        ax.set_title(window + ("(2025-05~2026-11, 与模型同窗)" if window == "测试窗"
                               else "(2017-01~2026-11, 仅规则信号)"), fontsize=11)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("IC")
    axes[0].legend(fontsize=9)
    fig.suptitle("信号预测力对比:深度模型 vs 传统规则策略(目标=次日收益)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_BASE / "ic_compare.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved ic_compare.csv + 06_baseline/ic_compare.png")

    # ---- 报告用: 时序模型族内 IC 对比(纯LSTM vs CfC 系; 传统决策模型不参与) ----
    dm = d[(d["窗口"] == "测试窗") & (d["信号"].isin(MODEL_IC_ROWS))].copy()
    dm["_o"] = dm["信号"].map({s: i for i, s in enumerate(MODEL_IC_ROWS)})
    dm = dm.sort_values("_o").drop(columns=["_o", "窗口"])
    dm.to_csv(RESULTS_DIR / "ic_models.csv", index=False, encoding="utf-8-sig")
    print("\n== 时序模型 IC 对比(报告表: 纯LSTM vs CfC 系) ==")
    print(dm.to_string(index=False))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(dm))
    w = 0.36
    ax.bar(x - w / 2, dm["IC均值"], w, label="IC(Pearson)", color="#1f77b4")
    ax.bar(x + w / 2, dm["RankIC均值"], w, label="RankIC(Spearman)", color="#ff7f0e")
    for xi, (v, t) in enumerate(zip(dm["IC均值"], dm["t值"])):
        ax.annotate(f"t={t:.2f}", (xi - w / 2, v), textcoords="offset points",
                    xytext=(0, 3 if v >= 0 else -12), ha="center", fontsize=9)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" 预测", "") for s in dm["信号"]], fontsize=10)
    ax.set_ylabel("IC")
    ax.set_title("时序模型预测力对比:纯LSTM vs CfC 系(目标=次日收益, 样本外测试窗)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_BASE / "ic_models.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved ic_models.csv + 06_baseline/ic_models.png")


if __name__ == "__main__":
    main()
