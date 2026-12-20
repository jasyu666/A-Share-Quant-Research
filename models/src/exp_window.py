# -*- coding: utf-8 -*-
"""Phase D: 短窗口+长期摘要特征 多尺度实验。

三条件隔离两个变量:
  W24_short  : 窗口24, 仅短期特征(基线)
  W24_long   : 窗口24, 短期+120/250日长期摘要特征(用户提案)
  W120_short : 窗口120, 仅短期特征(长原始窗口控制)
对比: W24_long−W24_short=长期特征价值; W24_long−W120_short=摘要vs长窗口;
      W120_short−W24_short=长窗口是否有害。
用法: python exp_window.py --models cnn_cfc_attn --codes 688981 600276 510300 600519
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, TRAIN  # noqa: E402
from dataset import AssetDataset  # noqa: E402
from train import train_torch  # noqa: E402

WIN_DIR = RESULTS_DIR / "runs_window"
CONDITIONS = {
    "W24_short": (24, False),
    "W24_long": (24, True),
    "W120_short": (120, False),
}


def run_cond(model, code, cond, seed):
    seq_len, long = CONDITIONS[cond]
    ds = AssetDataset(code, seq_len=seq_len, long=long)
    r = train_torch(model, ds, seed)
    return {"model": model, "code": code, "cond": cond, "seq_len": seq_len,
            "long": long, "seed": seed, "n_features": ds.n_features(),
            "n_train": len(ds.idx_train), "n_test": len(ds.idx_test),
            "metrics": r["metrics"], "backtest": r["backtest"],
            "train_time_s": r["train_time_s"],
            "pred_test": r["pred_test"], "y_test": r["y_test"],
            "test_dates": r["test_dates"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["cnn_cfc_attn", "cnn_lstm_attn"])
    ap.add_argument("--codes", nargs="+", default=["688981", "600276", "510300", "600519"])
    ap.add_argument("--seeds", nargs="+", type=int, default=TRAIN["seeds"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    WIN_DIR.mkdir(parents=True, exist_ok=True)
    total = len(a.models) * len(a.codes) * len(CONDITIONS) * len(a.seeds)
    i = 0
    for m in a.models:
        for code in a.codes:
            for cond in CONDITIONS:
                for seed in a.seeds:
                    i += 1
                    tag = f"{m}__{code}__{cond}__{seed}"
                    if (WIN_DIR / f"{tag}.json").exists() and not a.force:
                        print(f"[{i}/{total}] skip {tag}", flush=True)
                        continue
                    try:
                        r = run_cond(m, code, cond, seed)
                        json.dump(r, open(WIN_DIR / f"{tag}.json", "w", encoding="utf-8"),
                                  ensure_ascii=False)
                        print(f"[{i}/{total}] {m} {code} {cond} s{seed}: "
                              f"F={r['n_features']} ic={r['metrics']['ic']:+.4f} "
                              f"acc={r['metrics']['dir_acc']:.3f} ({r['train_time_s']}s)",
                              flush=True)
                    except Exception:  # noqa: BLE001
                        print(f"[{i}/{total}] ERROR {tag}\n" + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()
