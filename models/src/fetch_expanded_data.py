# -*- coding: utf-8 -*-
"""Phase K-2 扩样本日线抓取: 254 只(新浪源), 缓存 data/expanded/raw/{code}.csv。
限速 + 重试退避; 已缓存跳过。I/O 任务, 不占训练内存。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_DIR  # noqa: E402
from fetch_pool import fetch_stock_sina  # noqa: E402

EXP_DIR = RAW_DIR.parent / "expanded"
RAW = EXP_DIR / "raw"
RAW.mkdir(parents=True, exist_ok=True)
PACE = 1.2


def main():
    codes = json.load(open(EXP_DIR / "all_codes.json", encoding="utf-8"))
    ok, fail, cache = [], [], []
    for i, c in enumerate(codes, 1):
        out = RAW / f"{c}.csv"
        if out.exists():
            cache.append(c)
            continue
        got = False
        for k in range(4):
            try:
                df = fetch_stock_sina(c)
                if len(df) < 120:
                    raise ValueError(f"too short {len(df)}")
                df.to_csv(out, index=False, encoding="utf-8-sig")
                ok.append(c)
                got = True
                print(f"[{i}/{len(codes)}] ok {c}: {len(df)} rows", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                time.sleep(3.0 * (k + 1))
                if k == 3:
                    print(f"[{i}/{len(codes)}] FAIL {c}: {repr(e)[:100]}", flush=True)
                    fail.append(c)
        time.sleep(PACE)
    print(f"\ndone: {len(ok)} new / {len(cache)} cached / {len(fail)} fail", flush=True)
    if fail:
        print("fail:", fail, flush=True)
    json.dump(fail, open(EXP_DIR / "fetch_fail.json", "w"))


if __name__ == "__main__":
    main()
