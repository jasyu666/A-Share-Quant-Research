# -*- coding: utf-8 -*-
"""特征工程: 全部为后视(look-back)特征, 目标为前瞻收益, 无前视偏差。

输入: data/raw/{code}.csv (date, open, high, low, close, volume, amount, ...)
输出: DataFrame = date + close/open + F_* 特征列 + y_* 目标列
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_DIR, HORIZON  # noqa: E402

EPS = 1e-12


def _rsi(close: pd.Series, n: int) -> pd.Series:
    diff = close.diff()
    up = diff.clip(lower=0.0)
    dn = (-diff).clip(lower=0.0)
    # Wilder 平滑
    au = up.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    ad = dn.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = au / (ad + EPS)
    return 100.0 - 100.0 / (1.0 + rs)


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def build_features(df: pd.DataFrame, long: bool = False) -> pd.DataFrame:
    with np.errstate(invalid="ignore", divide="ignore"):
        return _build_features(df, long=long)


def _rolling_slope(y: pd.Series, k: int) -> pd.Series:
    """滚动 OLS 斜率(y 对时间 0..k-1), 向量化权重点积。"""
    t = np.arange(k, dtype=float)
    w = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
    return y.rolling(k).apply(lambda x: np.dot(x, w), raw=True)


def _build_features(df: pd.DataFrame, long: bool = False) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    c, h, l, o = df["close"], df["high"], df["low"], df["open"]
    v = df["volume"].astype(float)
    logr = np.log(c / c.shift(1))

    # --- 动量/收益 ---
    for k in (1, 2, 3, 5, 10, 20):
        out[f"F_ret_{k}"] = np.log(c / c.shift(k))
    out["F_ret_60"] = np.log(c / c.shift(60))

    # --- 均线偏离 ---
    for k in (5, 10, 20, 60):
        ma = c.rolling(k).mean()
        out[f"F_ma_ratio_{k}"] = c / ma - 1.0

    # --- 波动率 ---
    for k in (5, 10, 20):
        out[f"F_vol_std_{k}"] = logr.rolling(k).std()
    out["F_ret_skew_20"] = logr.rolling(20).skew()
    out["F_ret_kurt_20"] = logr.rolling(20).kurt()

    # --- RSI ---
    out["F_rsi_6"] = _rsi(c, 6) / 100.0
    out["F_rsi_14"] = _rsi(c, 14) / 100.0

    # --- MACD(除以价格归一) ---
    dif = _ema(c, 12) - _ema(c, 26)
    dea = _ema(dif, 9)
    out["F_macd_dif"] = dif / c
    out["F_macd_dea"] = dea / c
    out["F_macd_hist"] = (dif - dea) / c

    # --- 布林带 ---
    ma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std()
    out["F_boll_pos"] = (c - ma20) / (2.0 * sd20 + EPS)
    out["F_boll_width"] = 4.0 * sd20 / (ma20 + EPS)

    # --- 量能 ---
    out["F_vol_ratio_5"] = v / (v.rolling(5).mean() + EPS) - 1.0
    out["F_vol_ratio_20"] = v / (v.rolling(20).mean() + EPS) - 1.0
    lv = np.log(v + 1.0)
    out["F_vol_z_20"] = (lv - lv.rolling(20).mean()) / (lv.rolling(20).std() + EPS)

    # --- 换手率(个股有, ETF 可能缺失) ---
    if "turnover" in df.columns and df["turnover"].notna().any():
        tv = df["turnover"].astype(float)
        out["F_turn_z_20"] = (tv - tv.rolling(20).mean()) / (tv.rolling(20).std() + EPS)
    else:
        out["F_turn_z_20"] = 0.0

    # --- 日内形态 ---
    out["F_amplitude"] = (h - l) / (c + EPS)
    out["F_close_pos"] = (c - l) / (h - l + EPS)          # 收盘在日内区间位置
    out["F_gap"] = o / c.shift(1) - 1.0                   # 今开/昨收(信息在 t 日已知)
    out["F_body"] = (c - o) / (o + EPS)                   # 实体
    out["F_upper_shadow"] = (h - np.maximum(c, o)) / (c + EPS)
    out["F_lower_shadow"] = (np.minimum(c, o) - l) / (c + EPS)

    # --- ATR ---
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    out["F_atr_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean() / c

    # --- 日历效应 ---
    dow = df["date"].dt.dayofweek if "date" in df.columns else pd.Series(0, index=df.index)
    out["F_dow_sin"] = np.sin(2 * np.pi * dow / 5.0)
    out["F_dow_cos"] = np.cos(2 * np.pi * dow / 5.0)

    # --- 长期摘要特征(Phase D: 多尺度, 全部后视且平稳) ---
    if long:
        for k in (120, 250):
            out[f"F_ret_{k}"] = np.log(c / c.shift(k))            # 6月/12月动量
            out[f"F_ma_ratio_{k}"] = c / c.rolling(k).mean() - 1.0  # 半年/年线偏离
        out["F_vol_std_60"] = logr.rolling(60).std()              # 长期波动
        out["F_vol_std_120"] = logr.rolling(120).std()
        out["F_high_250"] = c / h.rolling(250).max() - 1.0        # 距52周高点
        out["F_low_250"] = c / l.rolling(250).min() - 1.0         # 距52周低点
        for k in (60, 120):
            out[f"F_trend_{k}"] = _rolling_slope(np.log(c), k) * k  # 区间总漂移(趋势斜率)
        out["F_ma_align"] = c.rolling(20).mean() / c.rolling(120).mean() - 1.0  # 短长期均线排列

    # ================= 目标 =================
    h = HORIZON
    out["y_ret"] = np.log(c.shift(-h) / c)                 # 次日(对数)收益: close->close
    if "open" in df.columns:
        out["y_ret_oo"] = np.log(df["open"].shift(-(h + 1)) / df["open"].shift(-h))  # 现实成交: t+1开->t+2开
    else:
        out["y_ret_oo"] = out["y_ret"]
    out["y_dir"] = (out["y_ret"] > 0).astype(float)

    out.insert(0, "date", df["date"])
    out["close"] = c.values
    out["open"] = df["open"].values

    # 去掉暖机期与末尾无目标行
    out = out.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return out


def feature_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c.startswith("F_")]


def add_linkage_features(df: pd.DataFrame, board: pd.DataFrame) -> pd.DataFrame:
    """Phase A: 板块联动特征(全部后视)。board 为行业板块指数日线。

    按日期对齐到个股交易日(板块缺失日前向填充, 后视安全), 追加:
      板块指数动量 ret_1/5/20、均线偏离、波动率;
      个股相对板块超额动量 ret_5/20(联动+相对强弱)。
    """
    b = board[["date", "close"]].copy().rename(columns={"close": "bclose"})
    b = b.sort_values("date")
    b["b_ret1"] = np.log(b["bclose"] / b["bclose"].shift(1))
    b["b_ret5"] = np.log(b["bclose"] / b["bclose"].shift(5))
    b["b_ret20"] = np.log(b["bclose"] / b["bclose"].shift(20))
    b["b_ma20"] = b["bclose"] / b["bclose"].rolling(20).mean() - 1.0
    b["b_vol20"] = b["b_ret1"].rolling(20).std()
    b = b.set_index("date")

    out = df.copy()
    aligned = b.reindex(pd.to_datetime(out["date"])).ffill()
    out["F_b_ret1"] = aligned["b_ret1"].values
    out["F_b_ret5"] = aligned["b_ret5"].values
    out["F_b_ret20"] = aligned["b_ret20"].values
    out["F_b_ma20"] = aligned["b_ma20"].values
    out["F_b_vol20"] = aligned["b_vol20"].values
    # 个股相对板块超额(个股动量已在 F_ret_5/20)
    out["F_excess_5"] = out["F_ret_5"] - out["F_b_ret5"]
    out["F_excess_20"] = out["F_ret_20"] - out["F_b_ret20"]
    return out


def load_features(code: str, raw_dir=None, long: bool = False) -> pd.DataFrame:
    raw = pd.read_csv((raw_dir or RAW_DIR) / f"{code}.csv", parse_dates=["date"])
    return build_features(raw, long=long)


if __name__ == "__main__":
    from config import ASSETS
    for code in ASSETS:
        p = RAW_DIR / f"{code}.csv"
        if not p.exists():
            continue
        df = load_features(code)
        fcols = feature_cols(df)
        print(f"{code} {ASSETS[code]['name']}: rows={len(df)}, n_features={len(fcols)}, "
              f"{df['date'].min().date()} ~ {df['date'].max().date()}, "
              f"y_ret mean={df['y_ret'].mean():.5f} std={df['y_ret'].std():.4f}")
