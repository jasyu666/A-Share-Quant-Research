# -*- coding: utf-8 -*-
"""Phase E: 窗口扫描找甜区。

回应"长窗口稀释短期信号+训练开销大, 24+适度延长可行":
窗口 [12,24,36,48,60,90,120], 测三维度:
  IC(预测力甜区) / 训练时间(开销) / 近期5天注意力占比(稀释假设)。
纯短期特征隔离窗口变量。
用法: python exp_windowsweep.py --models cnn_cfc_attn --codes 688981 510300 600276
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR  # noqa: E402
from dataset import AssetDataset  # noqa: E402
from train import train_torch  # noqa: E402

SWEEP_DIR = RESULTS_DIR / "runs_sweep"
WINDOWS = [12, 24, 36, 48, 60, 90, 120]


def run_one(model, code, window, seed):
    ds = AssetDataset(code, seq_len=window, long=False)
    r = train_torch(model, ds, seed)
    attn = r.get("attn_mean")
    recent5 = float(sum(attn[-5:])) if attn else None
    recent1 = float(attn[-1]) if attn else None
    return {"model": model, "code": code, "window": window, "seed": seed,
            "ic": r["metrics"]["ic"], "dir_acc": r["metrics"]["dir_acc"],
            "rmse": r["metrics"]["rmse"], "train_time_s": r["train_time_s"],
            "recent5_attn": recent5, "recent1_attn": recent1,
            "n_test": r["metrics"]["n"],
            "pred_test": r["pred_test"], "y_test": r["y_test"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["cnn_cfc_attn", "cnn_lstm_attn"])
    ap.add_argument("--codes", nargs="+", default=["688981", "510300", "600276"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7])
    ap.add_argument("--windows", nargs="+", type=int, default=WINDOWS)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    total = len(a.models) * len(a.codes) * len(a.windows) * len(a.seeds)
    i = 0
    for m in a.models:
        for code in a.codes:
            for w in a.windows:
                for seed in a.seeds:
                    i += 1
                    tag = f"{m}__{code}__W{w}__{seed}"
                    if (SWEEP_DIR / f"{tag}.json").exists() and not a.force:
                        print(f"[{i}/{total}] skip {tag}", flush=True)
                        continue
                    try:
                        r = run_one(m, code, w, seed)
                        json.dump(r, open(SWEEP_DIR / f"{tag}.json", "w", encoding="utf-8"),
                                  ensure_ascii=False)
                        print(f"[{i}/{total}] {m} {code} W{w} s{seed}: "
                              f"ic={r['ic']:+.4f} t={r['train_time_s']}s "
                              f"recent5={r['recent5_attn']:.3f}", flush=True)
                    except Exception:  # noqa: BLE001
                        print(f"[{i}/{total}] ERROR {tag}\n" + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()
