# -*- coding: utf-8 -*-
"""Phase C M4 实验编排: model × sector × seed。断点续跑。"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TRAIN  # noqa: E402
from train_m4 import train_m4, save_m4, M4_DIR  # noqa: E402

SECTORS = ["半导体", "新能源", "银行"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["m4_cfc", "m4_lstm", "m4_cfc_nodt"])
    ap.add_argument("--sectors", nargs="+", default=SECTORS)
    ap.add_argument("--seeds", nargs="+", type=int, default=TRAIN["seeds"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    M4_DIR.mkdir(parents=True, exist_ok=True)
    total = len(a.models) * len(a.sectors) * len(a.seeds)
    i = 0
    for m in a.models:
        for sec in a.sectors:
            for seed in a.seeds:
                i += 1
                tag = f"{m}__{sec}__{seed}"
                if (M4_DIR / f"{tag}.json").exists() and not a.force:
                    print(f"[{i}/{total}] skip {tag}", flush=True)
                    continue
                try:
                    r = train_m4(m, sec, seed)
                    save_m4(r)
                    print(f"[{i}/{total}] {m} {sec} s{seed}: IC={r['sector_ic_mean']:+.4f} "
                          f"acc={r['sector_acc_mean']:.3f} ({r['train_time_s']}s)", flush=True)
                except Exception:  # noqa: BLE001
                    print(f"[{i}/{total}] ERROR {m} {sec} s{seed}\n"
                          + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()
