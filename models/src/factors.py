# -*- coding: utf-8 -*-
"""Phase B/C: 非市场数值因子的发布时点对齐 + 平稳化。

两条防前视/防分布漂移原则:
1. 发布日对齐: 每个因子值带 release_date(市场实际可得知日期), 按 release_date<=t
   做 backward asof —— 绝不用所属期直接对齐;
2. 平稳化: 价格/收益率类因子用对数收益或差分(原始水平值非平稳, 训练段z-score后
   测试段会严重外推, 已实证导致预测失效); 指数类(GPR/CPI)本身近似平稳, 用水平值。
同时产出 F_stale_<key> = t - release_date(距上次更新天数), 即 Phase C 液态网络 Δt 信号。

发布滞后(保守): 月频GPR次月5日/CPI次月9日; 日频SOX/美债/中债/碳酸锂次日。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR  # noqa: E402

FDIR = DATA_DIR / "factors"


def _monthly_release(month_series, lag_day):
    m = pd.to_datetime(month_series)
    return m + pd.DateOffset(months=1) + pd.Timedelta(days=lag_day - 1)


def _daily_stationary(name, col, kind="logret", lag=1, k=1):
    df = pd.read_csv(FDIR / f"{name}.csv", parse_dates=["date"]).sort_values("date")
    s = df[col].astype(float)
    if kind == "logret":
        val = np.log(s / s.shift(k))
    elif kind == "diff":
        val = s.diff(k)
    else:
        val = s
    out = pd.DataFrame({"release_date": df["date"] + pd.Timedelta(days=lag),
                        "value": val.values}).dropna()
    return out.sort_values("release_date").reset_index(drop=True)


def load_gpr(col="GPRC_CHN"):
    df = pd.read_excel(FDIR / "gpr_monthly.xls")
    df = df.drop(columns=[c for c in ("var_name", "var_label") if c in df.columns])
    df = df[["month", col]].dropna()
    df["month"] = pd.to_datetime(df["month"])
    out = pd.DataFrame({"release_date": _monthly_release(df["month"], 5),
                        "value": df[col].astype(float).values})
    return out.sort_values("release_date").reset_index(drop=True)


def load_cpi():
    df = pd.read_csv(FDIR / "cpi.csv")
    date_col = [c for c in df.columns if "日期" in c][0]
    val_col = [c for c in df.columns if "今值" in c][0]
    df = df[[date_col, val_col]].dropna()
    df[date_col] = pd.to_datetime(df[date_col])
    out = pd.DataFrame({"release_date": _monthly_release(df[date_col], 9),
                        "value": df[val_col].astype(float).values})
    return out.sort_values("release_date").reset_index(drop=True)


FACTORS = {
    "sox_r1": lambda: _daily_stationary("sox", "sox", "logret", 1, 1),
    "sox_r5": lambda: _daily_stationary("sox", "sox", "logret", 1, 5),
    "lithium_r1": lambda: _daily_stationary("lithium", "lithium", "logret", 1, 1),
    "cn10y_d": lambda: _daily_stationary("bond", "cn10y", "diff", 1, 1),
    "us10y_d": lambda: _daily_stationary("bond", "us10y", "diff", 1, 1),
    "gprc_chn": lambda: load_gpr("GPRC_CHN"),
    "gpr": lambda: load_gpr("GPR"),
    "cpi": load_cpi,
}

SECTOR_FACTORS = {
    "半导体": ["sox_r1", "sox_r5", "gprc_chn"],
    "新能源": ["lithium_r1", "gprc_chn"],
    "银行": ["cn10y_d", "us10y_d", "gprc_chn"],
    "券商": ["gprc_chn", "cpi"],
    "医药": ["gprc_chn", "cpi"],
    "白酒": ["cpi", "gprc_chn"],
}


def build_external_factors(trading_dates, sector):
    """按发布日 backward-asof 对齐板块因子(平稳化后)。

    返回 F_ext_<key>(因子值, 缺失填0) + F_stale_<key>(距发布天数, 缺失填999)。
    """
    dates = pd.to_datetime(pd.Series(trading_dates)).reset_index(drop=True)
    out = pd.DataFrame({"date": dates})
    for fk in SECTOR_FACTORS.get(sector, ["gprc_chn"]):
        try:
            fdf = FACTORS[fk]()
        except Exception:  # noqa: BLE001
            fdf = pd.DataFrame({"release_date": [], "value": []})
        if len(fdf) == 0:
            out[f"F_ext_{fk}"] = 0.0
            out[f"F_stale_{fk}"] = 999.0
            continue
        merged = pd.merge_asof(out.sort_values("date"),
                               fdf.sort_values("release_date"),
                               left_on="date", right_on="release_date",
                               direction="backward").sort_index()
        val = merged["value"].astype(float)
        stale = (dates - merged["release_date"]).dt.days.astype(float)
        out[f"F_ext_{fk}"] = val.fillna(0.0).values
        out[f"F_stale_{fk}"] = stale.fillna(999.0).values
    return out


if __name__ == "__main__":
    td = pd.date_range("2024-01-01", "2026-11-01", freq="B")
    for sec in ["半导体", "新能源", "银行"]:
        f = build_external_factors(td, sec)
        ext_cols = [c for c in f.columns if c.startswith("F_ext")]
        print(sec, ext_cols)
        print("  范围:", {c: (round(f[c].min(), 4), round(f[c].max(), 4)) for c in ext_cols})
