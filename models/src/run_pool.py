# -*- coding: utf-8 -*-
"""Phase A 池化实验编排: model × sector × seed。断点续跑。"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import SECTOR_UNIVERSE, TRAIN  # noqa: E402
from train_pool import train_pooled, save_pool, POOL_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["cnn_lstm_attn", "cnn_cfc_attn", "cnn_cfc_ts_attn"])
    ap.add_argument("--sectors", nargs="+", default=list(SECTOR_UNIVERSE.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=TRAIN["seeds"])
    ap.add_argument("--nolink", action="store_true")
    ap.add_argument("--noemb", action="store_true")
    ap.add_argument("--ext", action="store_true", help="加入板块非市场数值因子(Phase B)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    total = len(a.models) * len(a.sectors) * len(a.seeds)
    i = 0
    for m in a.models:
        for sec in a.sectors:
            for seed in a.seeds:
                i += 1
                tag = f"{m}__{sec}__{seed}"
                if a.nolink:
                    tag += "__nolink"
                if a.noemb:
                    tag += "__noemb"
                if a.ext:
                    tag += "__ext"
                if (POOL_DIR / f"{tag}.json").exists() and not a.force:
                    print(f"[{i}/{total}] skip {tag}", flush=True)
                    continue
                try:
                    r = train_pooled(m, sec, seed, use_linkage=not a.nolink,
                                     stock_emb=0 if a.noemb else 8,
                                     use_external=a.ext)
                    save_pool(r)
                    print(f"[{i}/{total}] {m} {sec} s{seed}: "
                          f"stocks={r['n_stocks_used']} IC={r['sector_ic_mean']:+.4f} "
                          f"acc={r['sector_acc_mean']:.3f} ({r['train_time_s']}s)", flush=True)
                except Exception:  # noqa: BLE001
                    print(f"[{i}/{total}] ERROR {m} {sec} s{seed}\n"
                          + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()
