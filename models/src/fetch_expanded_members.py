# -*- coding: utf-8 -*-
"""Phase K-2 扩样本成员构建: 每主题 投资分组(申万二级) vs 国标大类, 各取前N。
投资侧: sw_index_third_cons(申万二级代码), 按市值排名;
国标侧: PDF 2021Q3 成员, 按腾讯快照流通市值(ltsz)排名。
N = min(30, 投资侧可用, 国标侧可用)。落盘 data/expanded/members.json。
"""
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_DIR  # noqa: E402

EXP_DIR = RAW_DIR.parent / "expanded"
EXP_DIR.mkdir(parents=True, exist_ok=True)
CSRC_DIR = RAW_DIR.parent / "csrc"

# 主题 -> (申万二级代码列表, 国标大类两位码)
THEMES = {
    "白酒":   (["801125.SI"], "15"),
    "电池":   (["801731.SI"], "38"),
    "半导体": (["801081.SI"], "39"),
    "化学制药": (["801151.SI"], "27"),
    "券商":   (["801193.SI"], "67"),
    "银行":   (["801782.SI", "801783.SI", "801784.SI", "801785.SI"], "66"),
}
N_MAX = 30


def code6(s):
    return re.sub(r"\D", "", str(s))[:6]


def tencent_ltsz():
    fp = EXP_DIR / "tx_spot.csv"
    if fp.exists():
        df = pd.read_csv(fp, dtype={"code": str})
    else:
        import akshare as ak
        df = _retry(lambda: ak.stock_zh_a_spot_tx())
        df.to_csv(fp, index=False, encoding="utf-8-sig")
    # code 形如 sh600519 -> 600519; ltsz 流通市值(元)
    m = {}
    for _, r in df.iterrows():
        c = code6(r["code"])
        try:
            m[c] = float(r["ltsz"])
        except (ValueError, TypeError):
            pass
    return m


def _retry(fn, tries=4, base=3.0):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(base * (k + 1))


def sw_members(codes):
    import akshare as ak
    rows = {}
    for sc in codes:
        fp = EXP_DIR / f"sw_{sc.replace('.', '_')}.csv"
        if fp.exists():
            df = pd.read_csv(fp, dtype=str)
        else:
            df = _retry(lambda: ak.sw_index_third_cons(symbol=sc))
            df.to_csv(fp, index=False, encoding="utf-8-sig")
            time.sleep(1.5)
        for _, r in df.iterrows():
            c = code6(r.iloc[1])
            try:
                mv = float(r.iloc[12])   # 市值(亿)
            except (ValueError, TypeError):
                mv = 0.0
            rows[c] = {"name": str(r.iloc[2]), "mv": mv}
    return rows


def csrc_members():
    raw = json.load(open(CSRC_DIR / "csrc_members_2021q3.json", encoding="utf-8"))
    by_code = {}
    for k, v in raw.items():
        dl = k.split(" ")[0]
        by_code.setdefault(dl, set()).update(v)
    return by_code


def main():
    ltsz = tencent_ltsz()
    csrc = csrc_members()
    out = {}
    for theme, (sw_codes, dl) in THEMES.items():
        inv = sw_members(sw_codes)
        cs = {c for c in csrc.get(dl, set())}
        # 投资侧按市值降序; 国标侧按流通市值降序
        inv_rank = sorted(inv, key=lambda c: -inv[c]["mv"])
        cs_rank = sorted(cs, key=lambda c: -ltsz.get(c, 0.0))
        n = min(N_MAX, len(inv_rank), len(cs_rank))
        inv_sel, cs_sel = inv_rank[:n], cs_rank[:n]
        overlap = len(set(inv_sel) & set(cs_sel))
        out[theme] = {"n": n, "csrc_dl": dl,
                      "inv": [{"code": c, "name": inv[c]["name"]} for c in inv_sel],
                      "csrc": [{"code": c, "ltsz": ltsz.get(c, 0.0)} for c in cs_sel],
                      "overlap": overlap,
                      "inv_avail": len(inv_rank), "csrc_avail": len(cs_rank)}
        print(f"{theme}: N={n} 投资{len(inv_rank)}只/国标{len(cs_rank)}只 重叠{overlap}")
    json.dump(out, open(EXP_DIR / "members.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    allcodes = sorted({m["code"] for t in out.values()
                       for m in t["inv"] + t["csrc"]})
    json.dump(allcodes, open(EXP_DIR / "all_codes.json", "w", encoding="utf-8"))
    print(f"total unique codes to fetch: {len(allcodes)}")
    print("saved expanded/members.json + all_codes.json")


if __name__ == "__main__":
    main()
