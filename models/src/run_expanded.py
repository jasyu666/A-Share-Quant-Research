# -*- coding: utf-8 -*-
"""Phase K-2 扩样本池化训练 —— 串行(一次一个, 防内存不足), 可断点续跑。
用法:
  python run_expanded.py                       # 匹配对比: 6主题×inv/csrc×M2-ts×3seed
  python run_expanded.py --n 5 --tag scale5 --themes 电池   # 缩放子集
结果 results/runs_expanded/{tag}__{grouping}__{model}__{theme}__{seed}.json
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, TRAIN  # noqa: E402
from train_pool import train_pooled  # noqa: E402
from expanded_common import build_universe, EXP_RAW  # noqa: E402

OUT = RESULTS_DIR / "runs_expanded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["cnn_cfc_ts_attn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=TRAIN["seeds"])
    ap.add_argument("--themes", nargs="+", default=None)
    ap.add_argument("--groupings", nargs="+", default=["inv", "csrc"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--tag", default="match")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    uni = build_universe(n_override=a.n)

    jobs = []
    for gname, meta in uni.items():
        theme, g = meta["theme"], meta["grouping"]
        if a.themes and theme not in a.themes:
            continue
        if g not in a.groupings:
            continue
        for m in a.models:
            for s in a.seeds:
                jobs.append((gname, theme, g, m, s))
    for i, (gname, theme, g, m, s) in enumerate(jobs, 1):
        tag = f"{a.tag}__{g}__{m}__{theme}__{s}"
        fp = OUT / f"{tag}.json"
        if fp.exists() and not a.force:
            print(f"[{i}/{len(jobs)}] skip {tag}", flush=True)
            continue
        try:
            r = train_pooled(m, gname, s, use_linkage=False,
                             universe=uni, raw_dir=EXP_RAW)
            r["grouping"] = g
            r["theme"] = theme
            r["n_target"] = a.n
            json.dump(r, open(fp, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"[{i}/{len(jobs)}] {tag}: stocks={r['n_stocks_used']} "
                  f"IC={r['sector_ic_mean']:+.4f} ({r['train_time_s']}s)", flush=True)
        except Exception:  # noqa: BLE001
            print(f"[{i}/{len(jobs)}] ERROR {tag}\n" + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()
