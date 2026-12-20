# -*- coding: utf-8 -*-
"""H3: 2D 前端消融。Conv2D 前端(时间×特征图像, 特征聚类排序) + 原 LSTM/CfC 序列层。
对照 runs_thesis 的 1D 同配置基线(cnn_lstm_attn / cnn_cfc_ts_attn), 窗口36, stride1。
只换前端, 序列层/注意力/头/训练协议完全一致 -> 干净归因于"2D 表示 vs 1D 表示"。
用法: python run_2d.py --models cnn2d_cfc_ts_attn cnn2d_lstm_attn --seeds 42 7
      (可 --no-cluster 关闭特征聚类排序做子消融; --codes 限定标的)
结果 results/runs_2d/{model}__{code}__{seed}.json (含特征排序)。
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ASSETS, RESULTS_DIR, TRAIN  # noqa: E402
from dataset import AssetDataset  # noqa: E402
from train import train_torch  # noqa: E402

OUT = RESULTS_DIR / "runs_2d"
SEQ_LEN = 36


def cluster_order(X_raw_train: np.ndarray) -> np.ndarray:
    """训练段特征 Pearson 相关 -> 平均连接层次聚类 -> 叶序(相关特征排相邻, 造 y 轴局部性)。"""
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform
    flat = X_raw_train.reshape(-1, X_raw_train.shape[-1])
    corr = np.nan_to_num(np.corrcoef(flat.T), nan=0.0)
    dist = 1.0 - np.abs(corr)
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0
    Z = linkage(squareform(dist, checks=False), method="average")
    return leaves_list(Z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["cnn2d_cfc_ts_attn", "cnn2d_lstm_attn"])
    ap.add_argument("--codes", nargs="+", default=list(ASSETS.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7])
    ap.add_argument("--no-cluster", action="store_true", help="关闭特征聚类排序(子消融)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    total = len(a.models) * len(a.codes) * len(a.seeds)
    i = 0
    for m in a.models:
        for code in a.codes:
            for seed in a.seeds:
                i += 1
                tag = f"{m}__{code}__{seed}"
                fp = OUT / f"{tag}.json"
                if fp.exists() and not a.force:
                    print(f"[{i}/{total}] skip {tag}", flush=True)
                    continue
                try:
                    ds = AssetDataset(code, seq_len=SEQ_LEN)
                    if a.no_cluster:
                        order = np.arange(ds.n_features())
                    else:
                        order = cluster_order(ds.X_raw[ds.idx_train])
                    ds.X = ds.X[:, :, order].astype(np.float32)   # 仅重排标准化窗口特征轴
                    r = train_torch(m, ds, seed)
                    r["window"] = SEQ_LEN
                    r["frontend"] = "2d"
                    r["clustered"] = not a.no_cluster
                    r["feature_order"] = order.tolist()
                    r["fcols_ordered"] = [ds.fcols[j] for j in order]
                    json.dump(r, open(fp, "w", encoding="utf-8"), ensure_ascii=False)
                    mt = r["metrics"]
                    print(f"[{i}/{total}] {m} {code} s{seed}: ic={mt['ic']:+.4f} "
                          f"acc={mt['dir_acc']:.3f} ({r['train_time_s']}s)", flush=True)
                except Exception:  # noqa: BLE001
                    print(f"[{i}/{total}] ERROR {tag}\n" + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()