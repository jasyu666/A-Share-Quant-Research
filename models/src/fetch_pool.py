# -*- coding: utf-8 -*-
"""Phase A 数据拉取(绕开东财 push2 封禁):
- 个股: 新浪源 ak.stock_zh_a_daily(qfq), 写入 data/raw_pool/{code}.csv;
- 板块联动: 申万一级行业指数 ak.index_hist_sw(深历史), 写入 board_{sector}.csv。
统一列 schema 与 Phase-1 一致; 新浪 turnover 为小数 -> ×100 转百分比。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import SECTOR_UNIVERSE, POOL_STOCKS, RAW_POOL, START_DATE, END_DATE  # noqa: E402

KEEP = ["date", "open", "high", "low", "close", "volume", "amount",
        "amplitude", "pct_chg", "change", "turnover"]
PACE = 1.0


def _prefix(code):
    if code[0] in ("6",):
        return "sh" + code
    if code[0] in ("0", "3"):
        return "sz" + code
    return "bj" + code


def fetch_stock_sina(code):
    import akshare as ak
    end = END_DATE or pd.Timestamp.now().strftime("%Y%m%d")
    df = ak.stock_zh_a_daily(symbol=_prefix(code), start_date=START_DATE,
                             end_date=end, adjust="qfq")
    df = df.rename(columns={"outstanding_share": "oshare"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    c = df["close"]
    df["amplitude"] = (df["high"] - df["low"]) / c.shift(1) * 100
    df["pct_chg"] = c.pct_change() * 100
    df["change"] = c.diff()
    df["turnover"] = df["turnover"].astype(float) * 100.0   # 小数->百分比
    for col in KEEP:
        if col not in df.columns:
            df[col] = np.nan
    return df[KEEP].copy()


def fetch_board_sw(sw_code):
    import akshare as ak
    df = ak.index_hist_sw(symbol=sw_code, period="day")
    df = df.rename(columns={"日期": "date", "收盘": "close", "开盘": "open",
                            "最高": "high", "最低": "low", "成交量": "volume",
                            "成交额": "amount"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for col in ("amplitude", "pct_chg", "change", "turnover"):
        df[col] = np.nan
    return df[KEEP].copy()


def main():
    ok, fail = [], []
    # 板块指数(申万)
    for sec, meta in SECTOR_UNIVERSE.items():
        out = RAW_POOL / f"board_{sec}.csv"
        if out.exists():
            print(f"[cache] board {sec}", flush=True)
            continue
        try:
            df = fetch_board_sw(meta["sw"])
            df.to_csv(out, index=False, encoding="utf-8-sig")
            print(f"[ok] board {sec}(SW {meta['sw']}): {len(df)} rows "
                  f"{df['date'].min().date()}~{df['date'].max().date()}", flush=True)
            ok.append("board_" + sec)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] board {sec}: {repr(e)[:140]}", flush=True)
            fail.append("board_" + sec)
        time.sleep(PACE)
    # 个股(新浪)
    for code, name in POOL_STOCKS.items():
        out = RAW_POOL / f"{code}.csv"
        if out.exists():
            print(f"[cache] {code} {name}", flush=True)
            ok.append(code)
            continue
        try:
            df = fetch_stock_sina(code)
            df.to_csv(out, index=False, encoding="utf-8-sig")
            print(f"[ok] {code} {name}: {len(df)} rows "
                  f"{df['date'].min().date()}~{df['date'].max().date()}", flush=True)
            ok.append(code)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {code} {name}: {repr(e)[:140]}", flush=True)
            fail.append(code)
        time.sleep(PACE)
    print(f"\ndone: {len(ok)} ok / {len(fail)} fail"
          + (f" -> {fail}" if fail else ""), flush=True)


if __name__ == "__main__":
    main()
