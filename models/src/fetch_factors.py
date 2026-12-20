# -*- coding: utf-8 -*-
"""Phase B 非市场/产业数值因子缓存(持续更新数值序列, 弃资讯类)。

数据源(均非东财push2, 不受封禁影响):
- GPR/GPRC_CHN: matteoiacoviello.com 月频xls(已下载 gpr_monthly.xls);
- SOX 费城半导体: 新浪 index_us_stock_sina('.SOX') 日频;
- 中美国债收益率: bond_zh_us_rate 日频;
- 碳酸锂现货LC: 生意社 futures_spot_price_daily 日频(2024+);
- CPI/PMI: akshare macro 月频。
缓存到 data/factors/。发布时点对齐在 factors.py 处理(防前视)。
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR  # noqa: E402

FDIR = DATA_DIR / "factors"
FDIR.mkdir(parents=True, exist_ok=True)


def cache(name, fn):
    out = FDIR / f"{name}.csv"
    if out.exists():
        print(f"[cache] {name}", flush=True)
        return
    try:
        df = fn()
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"[ok] {name}: {len(df)} rows", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {name}: {repr(e)[:160]}", flush=True)
    time.sleep(1.0)


def main():
    import akshare as ak

    def sox():
        d = ak.index_us_stock_sina(symbol=".SOX")
        d["date"] = pd.to_datetime(d["date"])
        return d[["date", "close"]].rename(columns={"close": "sox"})

    def bond():
        d = ak.bond_zh_us_rate(start_date="20140101")
        d = d.rename(columns={"日期": "date", "中国国债收益率10年": "cn10y",
                              "美国国债收益率10年": "us10y",
                              "中国国债收益率2年": "cn2y", "美国国债收益率2年": "us2y"})
        d["date"] = pd.to_datetime(d["date"])
        return d[["date", "cn10y", "us10y", "cn2y", "us2y"]]

    def lithium():
        d = ak.futures_spot_price_daily(start_day="20230101", end_day="20261120",
                                        vars_list=["LC"])
        d["date"] = pd.to_datetime(d["date"])
        d = d[["date", "spot_price"]].rename(columns={"spot_price": "lithium"})
        return d.dropna().sort_values("date")

    def cpi():
        d = ak.macro_china_cpi()
        return d

    def pmi():
        d = ak.macro_china_pmi()
        return d

    cache("sox", sox)
    cache("bond", bond)
    cache("lithium", lithium)
    cache("cpi", cpi)
    cache("pmi", pmi)
    print("done", flush=True)


if __name__ == "__main__":
    main()
