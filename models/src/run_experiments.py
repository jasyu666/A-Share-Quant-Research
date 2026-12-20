# -*- coding: utf-8 -*-
"""实验编排: 对指定 model × asset × seed 组合逐个训练评估并落盘。

用法:
    python run_experiments.py --models cnn_lstm_attn cnn_cfc_attn --seeds 42 7 2024
    python run_experiments.py --models lgbm ridge --seeds 42
已存在结果文件则跳过(可 --force 重跑)。
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ASSETS, RESULTS_DIR, TRAIN  # noqa: E402
from train import run_one, save_run  # noqa: E402

RUN_DIR = RESULTS_DIR / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--codes", nargs="+", default=list(ASSETS.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=TRAIN["seeds"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    total = len(a.models) * len(a.codes) * len(a.seeds)
    i = 0
    for model in a.models:
        for code in a.codes:
            for seed in a.seeds:
                i += 1
                out = RUN_DIR / f"{model}__{code}__{seed}.json"
                if out.exists() and not a.force:
                    print(f"[{i}/{total}] skip {out.name}", flush=True)
                    continue
                try:
                    r = run_one(model, code, seed)
                    save_run(r)
                    m, bt = r["metrics"], r["backtest"]
                    print(f"[{i}/{total}] {model} {code} s{seed}: "
                          f"acc={m['dir_acc']:.3f} ic={m['ic']:.4f} rmse={m['rmse']:.5f} "
                          f"auc={m['auc']:.3f} | bt cum={bt.get('cum_ret', float('nan')):.3f} "
                          f"sharpe={bt.get('sharpe', float('nan')):.2f} "
                          f"({r['train_time_s']}s)", flush=True)
                except Exception:  # noqa: BLE001
                    print(f"[{i}/{total}] ERROR {model} {code} s{seed}:\n"
                          + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()
