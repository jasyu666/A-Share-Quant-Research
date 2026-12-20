# -*- coding: utf-8 -*-
"""传统策略基线对比: 买入持有 / RSI 超卖超买 / 网格交易 vs 深度模型(1D-CFC-注意力等)。

对应结课作业"策略回测"要求: 标的、数据来源与区间、买卖规则、信号与成交时点、
成交价与费用、扣费后累计收益与最大回撤、交易次数(规则全文见 results/section_baselines.md)。

统一口径(与项目全部回测一致, 详见 REPORT §6 / DESIGN):
- 数据: data/raw/(akshare 东财源, 前复权日线), 同一 11 资产;
- 信号时点: 收盘 t 已知信息决策(全部后视, 无前视);
- 成交: cc=收盘 t 成交(理想对照) / oo=次日开盘 o[t+1] 成交(A股 T+1 现实口径, 主结果)
        / vwap=次日 VWAP 成交; 持仓收益分别 r_cc=ln(c[t+1]/c[t]),
        r_oo=ln(o[t+2]/o[t+1]), r_vw=ln(vw[t+2]/vw[t+1]);
- 费用: 单边 10bp × |Δpos|(佣金+印花税+滑点合并, 同 config.BACKTEST);
- 对比窗口①: 与深度模型完全相同的样本外测试窗(runs_thesis 各资产 test_dates);
- 对比窗口②: 全区间 2017-01-01 起(前复权负价段剔除, 网格需正价格锚), 仅规则策略。

策略(pos∈[0,1] 纯多, A股融券受限; 多空 ±1 仅作理想上限对照):
- 买入持有 BH: pos=1;
- RSI(n; lo/hi): Wilder RSI, 空仓时 RSI≤lo 次日买入满仓, 持仓时 RSI≥hi 次日清仓;
- 网格-固定锚: 锚 P0=窗口首日收盘价, 档距 g, N 档, 初始 u0 档;
  u_t = clip(u0 + floor((P0 - px_t)/(g·P0) + 0.5), 0, N), pos=u/N(px_t=成交价);
- 网格-滚动锚: 同上, 锚换为截至 t 的 20 日均线(改造变体, 解决固定锚趋势市钝化);
- 深度模型: runs_thesis 落盘预测 + 项目既定规则(纯多滞回(0.8,0.5)/多空滞回/纯多sign/多空sign)。

输出: results/baseline_compare.csv(主表) / baseline_perasset.csv / baseline_sensitivity.csv
     / baseline_fullperiod.csv + figures/06_baseline/{nav_compare,nav_fullperiod,perasset_compare}.png
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR, RAW_DIR, RAW_POOL, ASSETS  # noqa: E402
from backtest_turnover import perf  # noqa: E402
from backtest_vwap import vwap_series  # noqa: E402
from tau_sweep import hysteresis_causal, hysteresis_lo  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COST = 10 / 1e4
THESIS_DIR = RESULTS_DIR / "runs_thesis"
FIG_BASE = FIG_DIR / "06_baseline"
FIG_BASE.mkdir(parents=True, exist_ok=True)
FULL_START = "2017-01-01"   # 全区间起点(600519 前复权 2016-07 起为正)

RSI_MAIN = (14, 30.0, 70.0)
GRID_MAIN = {"g": 0.02, "N": 5, "u0": 2}
LABEL = {
    "BH": "买入持有",
    "RSI": "RSI(14;30/70)",
    "RSI_fast": "RSI(6;20/80)",
    "GridFix": "网格-固定锚(g=2%)",
    "GridMA": "网格-滚动锚MA20(g=2%)",
}
ML_MODELS = {"cnn_cfc_attn": "M2", "cnn_cfc_ts_attn": "M2ts", "cnn_lstm_attn": "M1",
             "lstm_only": "L0"}
_ML_NAME = {"M2": "M2 CNN-CfC-Attn", "M2ts": "M2-ts CNN-CfC(Δt)", "M1": "M1 CNN-LSTM-Attn",
            "L0": "纯LSTM"}
_RULE_NAME = {"lo": "纯多滞回(0.8,0.5)", "losign": "纯多sign",
              "ls": "多空滞回(0.8,0.5)", "lssign": "多空sign(理想上限)"}
for _mp in _ML_NAME:
    for _sf in _RULE_NAME:
        LABEL[f"{_mp}_{_sf}"] = f"{_ML_NAME[_mp]} {_RULE_NAME[_sf]}"
KJ = {"cc": "r_cc", "oo": "r_oo", "vw": "r_vw"}


# ---------------- 数据 ----------------
def load_px(code):
    for d in (RAW_DIR, RAW_POOL):
        p = d / f"{code}.csv"
        if p.exists():
            return pd.read_csv(p, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    return None


def returns_frame(df):
    """date 对齐的三口径前瞻收益 + 成交价序列(与 backtest_vwap.asset_returns 同式)。"""
    df = df.copy()
    df["vwap"] = vwap_series(df)
    c, o, vw = df["close"], df["open"], df["vwap"]
    return pd.DataFrame({
        "date": df["date"],
        "r_cc": np.log(c.shift(-1) / c),
        "r_oo": np.log(o.shift(-2) / o.shift(-1)),
        "r_vw": np.log(vw.shift(-2) / vw.shift(-1)),
        "px_cc": c,
        "px_oo": o.shift(-1),      # 信号日 t 的成交发生在次日开盘
        "px_vw": vw.shift(-1),
        "key": df["date"].dt.strftime("%Y-%m-%d"),
    })


# ---------------- 规则策略 ----------------
def rsi_wilder(close, n):
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = -delta.clip(upper=0.0)
    au = up.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    ad = dn.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100.0 - 100.0 / (1.0 + au / ad)   # ad=0 且 au>0 → 100; 0/0 → NaN(无信息)
    return rsi


def rsi_pos(rsi, lo, hi):
    """空仓遇 RSI≤lo 买入, 持仓遇 RSI≥hi 清仓(逐日因果状态机)。"""
    pos = np.zeros(len(rsi))
    cur = 0.0
    for t, v in enumerate(rsi.to_numpy()):
        if np.isnan(v):
            pos[t] = cur
            continue
        if cur == 0.0 and v <= lo:
            cur = 1.0
        elif cur == 1.0 and v >= hi:
            cur = 0.0
        pos[t] = cur
    return pos


def grid_pos(exec_px, anchor, g, N, u0):
    """等比网格目标档位: 跌破一档加一档, 涨破一档减一档, pos=u/N。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        u = u0 + np.floor((anchor - exec_px) / (g * anchor) + 0.5)
    return np.clip(u, 0, N) / N


# ---------------- 绩效辅助 ----------------
def perf_ext(pos, r):
    """perf() + 交易次数(调仓日数)与交易量。"""
    d = np.abs(np.diff(np.concatenate([[0.0], pos])))
    out = perf(pos, r)
    out["n_trades"] = int((d > 0).sum())
    out["volume"] = float(d.sum())
    return out


def mean_perf(perfs):
    keys = ["cum", "sharpe", "mdd", "turn", "n_trades", "volume"]
    return {k: float(np.mean([p[k] for p in perfs])) for k in keys}


def net_series(pos, r):
    d = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return pos * r - d * COST


# ---------------- 策略仓位 ----------------
def rule_positions(df, rdf, ev_idx, rsi_params=(14, 30.0, 70.0), grid=None):
    """规则策略 pos 全历史因果计算后切片 -> {key: {口径: pos}}"""
    grid = grid or GRID_MAIN
    c = df["close"]
    p_rsi = rsi_pos(rsi_wilder(c, rsi_params[0]), rsi_params[1], rsi_params[2])
    p_bh = np.ones(len(df))
    # 滚动锚: MA20 不足 20 日(上市初期)退化为当日收盘价 → 维持初始档位, 仍因果
    ma20 = c.rolling(20, min_periods=20).mean().fillna(c).to_numpy()

    out = {"BH": {}, "GridFix": {}, "GridMA": {}}
    anchor0 = float(c.iloc[ev_idx[0]])
    assert anchor0 > 0, "网格锚价格须为正(前复权负价段已剔除)"
    anchor_fix = np.full(len(df), anchor0)
    for kj, col in [("cc", "px_cc"), ("oo", "px_oo"), ("vw", "px_vw")]:
        px = rdf[col].to_numpy()
        out["BH"][kj] = p_bh[ev_idx]
        out.setdefault("RSI", {})[kj] = p_rsi[ev_idx]
        out["GridFix"][kj] = grid_pos(px, anchor_fix, grid["g"], grid["N"], grid["u0"])[ev_idx]
        out["GridMA"][kj] = grid_pos(px, ma20, grid["g"], grid["N"], grid["u0"])[ev_idx]
    return out


def ml_eval(frames):
    """runs_thesis 预测 -> 逐 run 绩效 + 逐日净收益(供组合净值)。

    返回 run_rows:[{strategy, code, 口径, perf...}]
           nav:{key -> [(date_keys, net_array)]}(seed=42 单 seed 组合净值)
    """
    runs = [json.load(open(p, encoding="utf-8")) for p in glob.glob(str(THESIS_DIR / "*.json"))]
    run_rows, nav = [], defaultdict(lambda: defaultdict(list))
    for r in runs:
        mdl, code = r["model"], r["code"]
        if mdl not in ML_MODELS or code not in frames:
            continue
        df, rdf = frames[code]
        sub = rdf.set_index("key").loc[r["test_dates"]] if set(r["test_dates"]) <= set(rdf["key"]) else None
        if sub is None:
            continue
        mk = (np.isfinite(sub["r_cc"]) & np.isfinite(sub["r_oo"]) & np.isfinite(sub["r_vw"])).to_numpy()
        if mk.sum() < 30:
            continue
        pred = np.array(r["pred_test"])[mk]
        ds = np.array(r["test_dates"])[mk]
        rules = {
            f"{ML_MODELS[mdl]}_lo": hysteresis_lo(pred, 0.8, 0.5),
            f"{ML_MODELS[mdl]}_losign": np.maximum(np.sign(pred), 0.0),
            f"{ML_MODELS[mdl]}_ls": hysteresis_causal(pred, 0.8, 0.5),
            f"{ML_MODELS[mdl]}_lssign": np.sign(pred),
        }
        for key, pos in rules.items():
            for kj, col in KJ.items():
                rr = sub[col].to_numpy()[mk]
                run_rows.append({"window": "test", "key": key, "strategy": LABEL[key],
                                 "code": code, "seed": r.get("seed"), "口径": kj,
                                 **perf_ext(pos, rr)})
                nav[key][kj].append((ds, net_series(pos, rr)))
    return run_rows, nav


# ---------------- 图 ----------------
SHOW = [("BH", "买入持有", "#888", "--"),
        ("RSI", "RSI(14;30/70)", "#1f77b4", "-"),
        ("GridFix", "网格-固定锚(g=2%)", "#2ca02c", "-"),
        ("GridMA", "网格-滚动锚MA20(g=2%)", "#9467bd", "-"),
        ("M2_lo", "M2 CNN-CfC-Attn 纯多滞回", "#d62728", "-"),
        ("M2_lssign", "M2 多空sign(理想上限)", "#ff7f0e", "-")]


def _port_nav(nav_lists):
    """[(date_keys, net)] -> (日期索引, 组合净值): 逐日对在场资产等权平均后累乘。"""
    if not nav_lists:
        return None
    sers = [pd.Series(net, index=pd.to_datetime(dk)) for dk, net in nav_lists]
    joined = pd.concat(sers, axis=1, sort=True)
    net = joined.mean(axis=1)
    return net.index, np.cumprod(1 + net.to_numpy())


def plot_nav(nav_daily, filename, show, title):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for key, lab, color, ls in show:
        pn = _port_nav(nav_daily.get(key, {}).get("oo", []))
        if pn is None:
            continue
        idx, nav = pn
        axes[0].plot(idx, nav, label=lab, color=color, ls=ls, lw=1.3)
        axes[1].plot(idx, nav / np.maximum.accumulate(nav) - 1, label=lab, color=color, ls=ls, lw=1.1)
    axes[0].set_title("等权组合净值(T+1开盘成交, 扣10bp)")
    axes[0].set_ylabel("净值")
    axes[0].legend(fontsize=8)
    axes[1].set_title("回撤")
    axes[1].set_ylabel("回撤")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_BASE / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------- 主流程 ----------------
def main():
    frames = {}
    for code in ASSETS:
        df = load_px(code)
        if df is not None:
            frames[code] = (df, returns_frame(df))

    # 各资产深度模型样本外测试窗(runs_thesis 落盘, 逐资产日历不同)
    runs_meta = [json.load(open(p, encoding="utf-8")) for p in glob.glob(str(THESIS_DIR / "*.json"))]
    test_win = {}
    for r in runs_meta:
        test_win.setdefault(r["code"], r["test_dates"])

    rows, perasset = [], []
    nav_by_window = {}
    for window_name in ["test", "full"]:
        strat_perf = defaultdict(lambda: defaultdict(list))
        nav_daily = defaultdict(lambda: defaultdict(list))
        for code, (df, rdf) in frames.items():
            if window_name == "test":
                ev = np.where(df["date"].isin(pd.to_datetime(test_win.get(code, []))))[0]
            else:
                # 全区间: 前复权负价段剔除(600519 至 2016-07 / 300750 上市首两日),
                # 网格锚与档位需要正价格; RSI 用差分不受影响, 但为口径统一同时剔除。
                ev = np.where((df["date"] >= FULL_START) & (df["close"] > 0))[0]
            if len(ev) < 30:
                continue
            # 与 ML 同一掩码口径: 三口径收益同时有限(丢弃数据末端 2 日)
            sub = rdf.iloc[ev]
            mk = (np.isfinite(sub["r_cc"]) & np.isfinite(sub["r_oo"]) & np.isfinite(sub["r_vw"])).to_numpy()
            if mk.sum() < 30:
                continue
            ds = sub["key"].to_numpy()[mk]
            rpos = rule_positions(df, rdf, ev)
            for key, by_kj in rpos.items():
                for kj, pos in by_kj.items():
                    rr = rdf[KJ[kj]].to_numpy()[ev][mk]
                    p = perf_ext(pos[mk], rr)
                    strat_perf[key][kj].append(p)
                    perasset.append({"window": window_name, "key": key, "strategy": LABEL[key],
                                     "code": code, "seed": "", "口径": kj, **p})
                    nav_daily[key][kj].append((ds, net_series(pos[mk], rr)))
        if window_name == "test":
            ml_rows, ml_nav = ml_eval(frames)
            perasset.extend(ml_rows)
            # 按 (规则key, 口径) 聚合 ML 逐 run 绩效
            ml_group = defaultdict(list)
            for r in ml_rows:
                ml_group[(r["key"], r["口径"])].append(r)
            for (key, kj), ps in ml_group.items():
                strat_perf[key][kj].extend(ps)
            for key, by_kj in ml_nav.items():
                nav_daily[key].update(by_kj)
        # 聚合输出: 逐资产(×seed)均值 + 等权组合口径(与净值图同口径)
        for key, by_kj in strat_perf.items():
            for kj, ps in by_kj.items():
                pn = _port_nav(nav_daily.get(key, {}).get(kj, []))
                if pn is None:
                    pf = {"pf_cum": np.nan, "pf_sharpe": np.nan, "pf_mdd": np.nan}
                else:
                    nav = pn[1]
                    net = nav / np.concatenate([[1.0], nav[:-1]]) - 1
                    pf = {"pf_cum": 100 * (nav[-1] - 1),
                          "pf_sharpe": float(net.mean() / (net.std() + 1e-12) * np.sqrt(252)),
                          "pf_mdd": 100 * float((nav / np.maximum.accumulate(nav) - 1).min())}
                rows.append({"window": window_name, "strategy": key, "口径": kj,
                             "n": len(ps), **mean_perf(ps), **pf})
        nav_by_window[window_name] = nav_daily

    d = pd.DataFrame(rows)
    d["strategy"] = d["strategy"].map(lambda s: LABEL.get(s, s))
    d = d.rename(columns={
        "n": "资产×seed数",
        "pf_cum": "组合累计收益%", "pf_sharpe": "组合年化Sharpe", "pf_mdd": "组合最大回撤%",
        "cum": "逐资产均值累计收益%", "sharpe": "逐资产均值Sharpe", "mdd": "逐资产均值最大回撤%",
        "turn": "日均换手", "n_trades": "调仓次数(均值)", "volume": "交易量Σ|Δpos|(均值)"})
    # 逐资产均值口径原为比例, 统一换百分数
    d["逐资产均值累计收益%"] = 100 * d["逐资产均值累计收益%"]
    d["逐资产均值最大回撤%"] = 100 * d["逐资产均值最大回撤%"]
    for c in ["组合累计收益%", "组合年化Sharpe", "组合最大回撤%",
              "逐资产均值累计收益%", "逐资产均值Sharpe", "逐资产均值最大回撤%",
              "日均换手", "交易量Σ|Δpos|(均值)"]:
        d[c] = d[c].astype(float).round(3)
    cols = ["strategy", "口径", "资产×seed数", "组合累计收益%", "组合年化Sharpe", "组合最大回撤%",
            "逐资产均值累计收益%", "逐资产均值Sharpe", "逐资产均值最大回撤%",
            "日均换手", "调仓次数(均值)", "交易量Σ|Δpos|(均值)"]
    d_test = d[d["window"] == "test"][cols].rename(columns={"strategy": "策略"})
    d_full = d[d["window"] == "full"][cols].rename(columns={"strategy": "策略"})
    d_test.to_csv(RESULTS_DIR / "baseline_compare.csv", index=False, encoding="utf-8-sig")
    d_full.to_csv(RESULTS_DIR / "baseline_fullperiod.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(perasset).to_csv(RESULTS_DIR / "baseline_perasset.csv", index=False, encoding="utf-8-sig")

    order = [LABEL[k] for k in ["BH", "RSI", "RSI_fast", "GridFix", "GridMA",
                                "M1_lo", "M2_lo", "M2ts_lo", "M2_losign", "M2_ls", "M2_lssign"]]
    show_cols = ["策略", "口径", "组合累计收益%", "组合年化Sharpe", "组合最大回撤%",
                 "调仓次数(均值)", "日均换手"]
    for nm, dd in [("主对比表: 同深度模型样本外测试窗(2025-05~2026-11), oo=T+1开盘成交", d_test),
                   ("cc 收盘成交(理想对照)", d_test),
                   ("全区间 2017-01 起(仅规则策略)", d_full)]:
        show = dd[dd["口径"] == ("cc" if "cc" in nm else "oo")].copy()
        show["_o"] = show["策略"].map({s: i for i, s in enumerate(order)})
        show = show.sort_values("_o").drop(columns="_o")
        print(f"\n== {nm} ==")
        print(show[show_cols].to_string(index=False))

    # ---- 敏感性(测试窗, oo) ----
    sens = []
    for code, (df, rdf) in frames.items():
        ev = np.where(df["date"].isin(pd.to_datetime(test_win.get(code, []))))[0]
        if len(ev) < 30:
            continue
        sub = rdf.iloc[ev]
        mk = (np.isfinite(sub["r_cc"]) & np.isfinite(sub["r_oo"]) & np.isfinite(sub["r_vw"])).to_numpy()
        rr = rdf["r_oo"].to_numpy()[ev][mk]
        c = df["close"]
        px = rdf["px_oo"].to_numpy()
        ma20 = c.rolling(20, min_periods=20).mean().to_numpy()
        for n, lo, hi in [(6, 20, 80), (6, 30, 70), (14, 20, 80), (14, 30, 70)]:
            pos = rsi_pos(rsi_wilder(c, n), float(lo), float(hi))[ev][mk]
            sens.append({"策略": f"RSI(n={n};{lo}/{hi})", **perf_ext(pos, rr)})
        anchor0 = float(c.iloc[ev[0]])
        for tag, anchor in [("固定锚", np.full(len(df), anchor0)), ("滚动锚MA20", ma20)]:
            for g in [0.01, 0.02, 0.03]:
                pos = grid_pos(px, anchor, g, GRID_MAIN["N"], GRID_MAIN["u0"])[ev][mk]
                sens.append({"策略": f"网格-{tag}(g={int(g*100)}%)", **perf_ext(pos, rr)})
    s = pd.DataFrame(sens).groupby("策略").mean(numeric_only=True)
    s[["cum", "sharpe", "mdd", "turn"]] = s[["cum", "sharpe", "mdd", "turn"]].round(4)
    s.to_csv(RESULTS_DIR / "baseline_sensitivity.csv", encoding="utf-8-sig")
    print("\n== 参数敏感性(测试窗, oo, 跨资产均值) ==")
    print(s[["cum", "sharpe", "mdd", "n_trades"]].to_string())

    # ---- 图 ----
    plot_nav(nav_by_window["test"], "nav_compare.png", SHOW,
             "传统策略(RSI/网格/买入持有) vs 1D-CFC-注意力 深度模型(样本外测试窗)")
    plot_nav(nav_by_window["full"], "nav_fullperiod.png", SHOW[:4],
             "规则策略全区间净值(2017-01 起)")

    pa = pd.DataFrame(perasset)
    pa = pa[(pa["window"] == "test") & (pa["口径"] == "oo")]
    keys = [LABEL[k] for k in ["BH", "RSI", "GridFix", "GridMA", "M2_lo"]]
    piv = (pa[pa["strategy"].isin(keys)]
           .pivot_table(index="code", columns="strategy", values="cum", aggfunc="mean")
           .reindex(columns=keys))
    fig, ax = plt.subplots(figsize=(13, 5))
    piv.plot.bar(ax=ax, width=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("累计收益")
    ax.set_title("分资产策略累计收益对比(测试窗, oo 口径, 扣10bp)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_BASE / "perasset_compare.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 核验: 复算 M2 多空sign/cc 与 thesis_backtest.json 对照 ----
    try:
        ref = json.load(open(RESULTS_DIR / "thesis_backtest.json", encoding="utf-8"))
        mine = d[(d["window"] == "test") & (d["strategy"] == LABEL["M2_lssign"]) & (d["口径"] == "cc")]
        v_ref = ref["cnn_cfc_attn|cc|无降换手"]["cum"]
        v_mine = float(mine["逐资产均值累计收益%"].iloc[0]) / 100
        print("\n== 核验: M2 多空sign/cc 累计收益 复算 %.4f vs thesis_backtest.json %.4f (差 %.4f) =="
              % (v_mine, v_ref, abs(v_mine - v_ref)))
    except Exception as e:  # noqa: BLE001
        print("核验跳过:", e)
    print("saved baseline_compare/fullperiod/perasset/sensitivity.csv + 06_baseline/*.png")


if __name__ == "__main__":
    main()
