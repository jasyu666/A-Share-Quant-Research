# -*- coding: utf-8 -*-
"""Phase K 分类体系消融: 同一批25只股, 两种分组, 池化机制/协议完全一致。

分组A = 申万投资板块(SECTOR_UNIVERSE, 6组);
分组B = 证监会国标大类(CSRC_UNIVERSE 7个多股组 + 3个单例组)。
两侧均 use_linkage=False, use_external=False —— 隔离"分组"单变量。
模型 = M1(cnn_lstm_attn) 与 M2-ts(cnn_cfc_ts_attn), 3 seed。
结果存 results/runs_csrc/{grouping}__{model}__{group}__{seed}.json, 可断点续跑。
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (SECTOR_UNIVERSE, CSRC_UNIVERSE, CSRC_SINGLETONS,  # noqa: E402
                    RESULTS_DIR, TRAIN)
from train_pool import train_pooled  # noqa: E402

OUT = RESULTS_DIR / "runs_csrc"
MODELS = ["cnn_lstm_attn", "cnn_cfc_ts_attn"]

# 国标侧补上3个单例组(1股), 使每只股都有国标分组结果
CSRC_ALL = dict(CSRC_UNIVERSE)
for c, (n, dl) in CSRC_SINGLETONS.items():
    CSRC_ALL[f"CSRC_{dl.split(' ')[0]}"] = {"stocks": {c: n}}

GROUPINGS = {"inv": SECTOR_UNIVERSE, "csrc": CSRC_ALL}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groupings", nargs="+", default=list(GROUPINGS))
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=TRAIN["seeds"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    jobs = [(g, grp, m, s)
            for g in a.groupings for grp in GROUPINGS[g]
            for m in a.models for s in a.seeds]
    for i, (g, grp, m, s) in enumerate(jobs, 1):
        tag = f"{g}__{m}__{grp}__{s}"
        fp = OUT / f"{tag}.json"
        if fp.exists() and not a.force:
            print(f"[{i}/{len(jobs)}] skip {tag}", flush=True)
            continue
        try:
            r = train_pooled(m, grp, s, use_linkage=False,
                             universe=GROUPINGS[g])
            r["grouping"] = g
            json.dump(r, open(fp, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"[{i}/{len(jobs)}] {tag}: stocks={r['n_stocks_used']} "
                  f"IC={r['sector_ic_mean']:+.4f} ({r['train_time_s']}s)", flush=True)
        except Exception:  # noqa: BLE001
            print(f"[{i}/{len(jobs)}] ERROR {tag}\n" + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()
