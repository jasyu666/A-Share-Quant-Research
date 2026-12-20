# -*- coding: utf-8 -*-
"""Phase J: 窗口36 统一论文实验。8模型 × 11资产 × 3seed。
存 results/runs_thesis/。M4 证伪用 Phase C 结果(另跑)。
用法: python run_thesis.py --models cnn_cfc_attn cnn_cfc_ts_attn
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ASSETS, RESULTS_DIR, TRAIN  # noqa: E402
from train import run_one  # noqa: E402

THESIS_DIR = RESULTS_DIR / "runs_thesis"
SEQ_LEN = 36
ALL_MODELS = ["lstm_only", "cnn_only", "lgbm", "ridge",
              "cnn_lstm_attn", "cnn_cfc_attn", "cnn_cfc_ts_attn", "cnn_lstm_qhead"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--codes", nargs="+", default=list(ASSETS.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=TRAIN["seeds"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    THESIS_DIR.mkdir(parents=True, exist_ok=True)
    total = len(a.models) * len(a.codes) * len(a.seeds)
    i = 0
    for m in a.models:
        for code in a.codes:
            for seed in a.seeds:
                i += 1
                tag = f"{m}__{code}__{seed}"
                if (THESIS_DIR / f"{tag}.json").exists() and not a.force:
                    print(f"[{i}/{total}] skip {tag}", flush=True)
                    continue
                try:
                    r = run_one(m, code, seed, seq_len=SEQ_LEN)
                    r["window"] = SEQ_LEN
                    json.dump(r, open(THESIS_DIR / f"{tag}.json", "w", encoding="utf-8"),
                              ensure_ascii=False)
                    mt = r["metrics"]
                    print(f"[{i}/{total}] {m} {code} s{seed}: ic={mt['ic']:+.4f} "
                          f"acc={mt['dir_acc']:.3f} ({r['train_time_s']}s)", flush=True)
                except Exception:  # noqa: BLE001
                    print(f"[{i}/{total}] ERROR {tag}\n" + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()
