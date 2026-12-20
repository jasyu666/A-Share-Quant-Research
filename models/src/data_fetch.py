# -*- coding: utf-8 -*-
"""akshare 数据拉取与缓存: A股个股 + ETF 日线(前复权)。

产出 data/raw/{code}.csv, 统一列:
date, open, high, low, close, volume, amount, amplitude, pct_chg, change, turnover
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ASSETS, RAW_DIR, START_DATE, END_DATE  # noqa: E402

COLMAP = {
    "日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
    "成交量": "volume", "成交额": "amount", "振幅": "amplitude",
    "涨跌幅": "pct_chg", "涨跌额": "change", "换手率": "turnover",
}
KEEP = ["date", "open", "high", "low", "close", "volume", "amount",
        "amplitude", "pct_chg", "change", "turnover"]


def _today() -> str:
    return pd.Timestamp.now().strftime("%Y%m%d")


def fetch_one(code: str, kind: str, retries: int = 3) -> pd.DataFrame:
    import akshare as ak
    end = END_DATE or _today()
    last_err = None
    for i in range(retries):
        try:
            if kind == "stock":
                df = ak.stock_zh_a_hist(symbol=code, period="daily",
                                        start_date=START_DATE, end_date=end, adjust="qfq")
            else:
                df = ak.fund_etf_hist_em(symbol=code, period="daily",
                                         start_date=START_DATE, end_date=end, adjust="qfq")
            if df is None or df.empty:
                raise RuntimeError("empty dataframe")
            df = df.rename(columns=COLMAP)
            for c in KEEP:
                if c not in df.columns:
                    df[c] = pd.NA
            df = df[KEEP].copy()
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)
            df = df.drop_duplicates(subset="date")
            return df
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2 + 3 * i)
    raise RuntimeError(f"fetch {code} failed after {retries} tries: {last_err}")


def main(force: bool = False):
    ok, fail = [], []
    for code, meta in ASSETS.items():
        out = RAW_DIR / f"{code}.csv"
        if out.exists() and not force:
            df = pd.read_csv(out, parse_dates=["date"])
            print(f"[cache] {code} {meta['name']}: {len(df)} rows "
                  f"({df['date'].min().date()} ~ {df['date'].max().date()})")
            ok.append(code)
            continue
        try:
            df = fetch_one(code, meta["type"])
            df.to_csv(out, index=False, encoding="utf-8-sig")
            print(f"[ok] {code} {meta['name']} ({meta['sector']}): {len(df)} rows "
                  f"({df['date'].min().date()} ~ {df['date'].max().date()})")
            ok.append(code)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {code} {meta['name']}: {e}")
            fail.append(code)
        time.sleep(1.0)  # 限速, 避免被封
    print(f"\ndone: {len(ok)} ok, {len(fail)} fail" + (f" -> {fail}" if fail else ""))


if __name__ == "__main__":
    main(force="--force" in sys.argv)
