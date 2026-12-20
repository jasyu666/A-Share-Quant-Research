# -*- coding: utf-8 -*-
"""Phase K-2 扩样本公共: 从 members.json 构建投资/国标两套分组 universe。
支持按 N 截取前缀(供样本量缩放)。数据目录 data/expanded/raw。
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_DIR  # noqa: E402

EXP_DIR = RAW_DIR.parent / "expanded"
EXP_RAW = EXP_DIR / "raw"


def _names():
    fp = EXP_DIR / "tx_spot.csv"
    m = {}
    if fp.exists():
        df = pd.read_csv(fp, dtype={"code": str})
        for _, r in df.iterrows():
            c = "".join(ch for ch in str(r["code"]) if ch.isdigit())[:6]
            m[c] = str(r.get("name", c))
    return m


def load_members():
    return json.load(open(EXP_DIR / "members.json", encoding="utf-8"))


def build_universe(n_override=None):
    """返回 {group_name: {'stocks': {code: name}, 'theme':, 'grouping':}}。
    group_name = f'{theme}|inv' 或 f'{theme}|csrc'。n_override 用于缩放。"""
    members = load_members()
    names = _names()
    uni = {}
    for theme, t in members.items():
        n = n_override if n_override else t["n"]
        for g in ("inv", "csrc"):
            sel = t[g][:n]
            stocks = {m["code"]: names.get(m["code"], m.get("name", m["code"]))
                      for m in sel}
            uni[f"{theme}|{g}"] = {"stocks": stocks, "theme": theme, "grouping": g}
    return uni


if __name__ == "__main__":
    uni = build_universe()
    for k, v in uni.items():
        print(k, len(v["stocks"]))
