# -*- coding: utf-8 -*-
"""生成本地数据缓存清单 data/MANIFEST.md + manifest.json。

记录每个缓存文件的来源/行数/日期范围/抓取时间, 使本地数据显式可审计、可复现。
所有 fetch 脚本均"文件存在则跳过", 重跑不会重复抓取、不触发限额。
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, RAW_DIR, RAW_POOL  # noqa: E402

FDIR = DATA_DIR / "factors"

SOURCE = {
    "raw": "akshare 东财 stock_zh_a_hist / fund_etf_hist_em (前复权)",
    "raw_pool": "akshare 新浪 stock_zh_a_daily (前复权) + 申万 index_hist_sw",
    "factors": "GPR:matteoiacoviello.com / SOX:新浪 / 国债:akshare / 碳酸锂:生意社 / CPI&PMI:akshare",
}


def describe_csv(p: Path):
    try:
        df = pd.read_csv(p, parse_dates=["date"] if "date" in pd.read_csv(p, nrows=0).columns else None)
        info = {"rows": len(df), "cols": list(df.columns)}
        if "date" in df.columns:
            d = pd.to_datetime(df["date"])
            info["date_min"] = str(d.min().date())
            info["date_max"] = str(d.max().date())
        return info
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:80]}


def main():
    entries = []
    for sub in ("raw", "raw_pool", "factors"):
        d = DATA_DIR / sub
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in (".csv", ".xls", ".xlsx"):
                continue
            mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            e = {"dir": sub, "file": p.name, "size_kb": round(p.stat().st_size / 1024, 1),
                 "fetched": mtime, "source": SOURCE[sub]}
            if p.suffix.lower() == ".csv":
                e.update(describe_csv(p))
            else:
                try:
                    xl = pd.read_excel(p)
                    e["rows"] = len(xl)
                except Exception as ex:  # noqa: BLE001
                    e["error"] = repr(ex)[:80]
            entries.append(e)

    (DATA_DIR / "manifest.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# 本地数据缓存清单 (MANIFEST)", "",
             f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
             "**所有 fetch 脚本均「文件存在则跳过」, 重跑不重复抓取、不触发数据限额。**",
             "训练/分析全程只读本地缓存, 不触网。如需强制刷新: 删除对应文件或 data_fetch.py --force。", ""]
    for sub in ("raw", "raw_pool", "factors"):
        es = [e for e in entries if e["dir"] == sub]
        if not es:
            continue
        lines += [f"## data/{sub}/  ({len(es)} 文件)", f"来源: {SOURCE[sub]}", "",
                  "| 文件 | 行数 | 日期范围 | 大小KB | 抓取时间 |",
                  "|---|---|---|---|---|"]
        for e in es:
            rng = f"{e.get('date_min','?')} ~ {e.get('date_max','?')}" if "date_min" in e else "—"
            lines.append(f"| {e['file']} | {e.get('rows','?')} | {rng} | {e['size_kb']} | {e['fetched']} |")
        lines.append("")
    (DATA_DIR / "MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"manifest: {len(entries)} files -> data/MANIFEST.md + manifest.json")
    for sub in ("raw", "raw_pool", "factors"):
        es = [e for e in entries if e["dir"] == sub]
        print(f"  data/{sub}: {len(es)} files, "
              f"{sum(e.get('rows',0) for e in es)} total rows")


if __name__ == "__main__":
    main()
