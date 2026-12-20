# -*- coding: utf-8 -*-
"""证监会行业分类(国标 GB/T 4754)数据抓取与缓存。
1) 现行分类全表: stock_industry_category_cninfo(symbol="证监会行业分类标准")
2) 个股行业变更历史: stock_industry_change_cninfo(symbol, ...)
全部落盘 data/csrc/, 避免重复请求。
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_DIR, POOL_STOCKS  # noqa: E402

CSRC_DIR = RAW_DIR.parent / "csrc"
CSRC_DIR.mkdir(parents=True, exist_ok=True)


def fetch_latest(force=False):
    out = CSRC_DIR / "csrc_latest.csv"
    if out.exists() and not force:
        return pd.read_csv(out, dtype=str)
    import akshare as ak
    df = ak.stock_industry_category_cninfo(symbol="证监会行业分类标准")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"latest: {len(df)} rows, cols={list(df.columns)}")
    return df


def fetch_changes(codes, force=False):
    import akshare as ak
    res = {}
    for c in codes:
        out = CSRC_DIR / f"change_{c}.csv"
        if out.exists() and not force:
            res[c] = pd.read_csv(out, dtype=str)
            continue
        try:
            df = ak.stock_industry_change_cninfo(symbol=c,
                                                 start_date="19900101",
                                                 end_date="20261231")
            df.to_csv(out, index=False, encoding="utf-8-sig")
            res[c] = df
            print(f"{c}: {len(df)} changes, cols={list(df.columns)}")
        except Exception as e:  # noqa: BLE001
            print(f"{c}: ERROR {e}")
        time.sleep(0.8)
    return res


if __name__ == "__main__":
    df = fetch_latest()
    print(df.head(3).to_string())
    fetch_changes(list(POOL_STOCKS))
