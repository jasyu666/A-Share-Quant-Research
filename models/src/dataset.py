# -*- coding: utf-8 -*-
"""数据集构建: 滑窗样本 + walk-forward 划分 + 仅用训练段拟合的标准化。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (SEQ_LEN, SPLIT, EMBARGO, PROC_DIR, RAW_DIR,  # noqa: E402
                    RAW_POOL, SECTOR_UNIVERSE)
from features import load_features, feature_cols, add_linkage_features  # noqa: E402
from factors import build_external_factors  # noqa: E402

EMBARGO_DAYS = 48   # 池化共同日历划分的隔离带(≈33交易日)


def make_windows(feat: np.ndarray, seq_len: int) -> np.ndarray:
    """(N, F) -> (N - seq_len + 1, seq_len, F)"""
    n = feat.shape[0] - seq_len + 1
    idx = np.arange(seq_len)[None, :] + np.arange(n)[:, None]
    return feat[idx]


class AssetDataset:
    """单标的数据集: X 窗口, 回归/分类目标, 三段的行索引。

    scaler 只用 train 段拟合; 回归目标 y 也用 train 段统计标准化(评估时还原)。
    """

    def __init__(self, code: str, seq_len: int = SEQ_LEN, long: bool = False):
        df = load_features(code, long=long)
        self.code = code
        self.df = df
        self.fcols = feature_cols(df)
        dates = df["date"].values

        raw_feat = df[self.fcols].to_numpy(np.float64)
        y_ret = df["y_ret"].to_numpy(np.float64)
        y_oo = df["y_ret_oo"].to_numpy(np.float64)
        y_dir = df["y_dir"].to_numpy(np.float64)
        # 波动率缩放因子: t 日已知的过去20日已实现波动(后视, 无泄漏), 下限防除零
        sigma = np.maximum(df["F_vol_std_20"].to_numpy(np.float64), 0.002)

        X = make_windows(raw_feat, seq_len)              # (M, T, F)
        self.y_ret = y_ret[seq_len - 1:]
        self.y_oo = y_oo[seq_len - 1:]
        self.y_dir = y_dir[seq_len - 1:]
        self.sigma = sigma[seq_len - 1:]
        self.dates = dates[seq_len - 1:]
        self.X_raw = X

        # 日历感知时间步长: 每行与前一行的日历天间隔(周末/长假 > 1)
        d = pd.to_datetime(df["date"])
        ts1 = d.diff().dt.days.fillna(1).clip(1, 15).to_numpy(np.float32)
        self.TS = make_windows(ts1.reshape(-1, 1), seq_len).squeeze(-1)  # (M, T)

        m = len(self.y_ret)
        n_tr = int(m * SPLIT["train"])
        n_va = int(m * SPLIT["val"])
        # walk-forward: train | embargo | val | embargo | test
        self.idx_train = np.arange(0, n_tr)
        s_va = n_tr + EMBARGO
        e_va = s_va + n_va
        self.idx_val = np.arange(s_va, min(e_va, m))
        s_te = e_va + EMBARGO
        self.idx_test = np.arange(s_te, m)
        assert len(self.idx_test) > 60, f"{code}: test set too small"

        # ---- 标准化(仅 train 段) ----
        tr_feat = X[self.idx_train].reshape(-1, X.shape[-1])
        self.feat_mean = tr_feat.mean(0)
        self.feat_std = tr_feat.std(0) + 1e-8
        Xs = (X - self.feat_mean) / self.feat_std
        self.X = Xs.astype(np.float32)

        # 目标 = 波动率缩放收益 y_ret/σ̂_t(跨波动状态平稳), 再做 train 段 z-score
        y_scaled = self.y_ret / self.sigma
        self.y_mean = float(y_scaled[self.idx_train].mean())
        self.y_std = float(y_scaled[self.idx_train].std() + 1e-8)
        self.y_ret_s = ((y_scaled - self.y_mean) / self.y_std).astype(np.float32)

    def split(self, part: str):
        idx = {"train": self.idx_train, "val": self.idx_val, "test": self.idx_test}[part]
        return self.X[idx], self.y_ret_s[idx], self.y_dir[idx].astype(np.int64), idx

    def split_ts(self, part: str):
        idx = {"train": self.idx_train, "val": self.idx_val, "test": self.idx_test}[part]
        return self.TS[idx].astype(np.float32)

    def n_features(self) -> int:
        return self.X.shape[-1]

    def save_processed(self):
        np.savez_compressed(PROC_DIR / f"{self.code}.npz",
                            X=self.X, y_ret_s=self.y_ret_s,
                            y_ret=self.y_ret, y_oo=self.y_oo,
                            y_dir=self.y_dir, dates=self.dates.astype(str),
                            idx_train=self.idx_train, idx_val=self.idx_val,
                            idx_test=self.idx_test,
                            feat_mean=self.feat_mean, feat_std=self.feat_std,
                            y_mean=self.y_mean, y_std=self.y_std,
                            fcols=np.array(self.fcols))


# ================= Phase A: 板块池化数据集 =================
def _stock_arrays(code, board, seq_len, use_linkage, sector=None, use_external=False,
                  raw_dir=None):
    df = load_features(code, raw_dir=raw_dir if raw_dir is not None else RAW_POOL)
    if use_linkage and board is not None:
        df = add_linkage_features(df, board)
        df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    if use_external and sector is not None:
        ext = build_external_factors(df["date"], sector)   # 发布日对齐, 无NaN(缺失填0/999)
        df = df.merge(ext, on="date", how="left")
        df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    fcols = feature_cols(df)
    raw = df[fcols].to_numpy(np.float64)
    X = make_windows(raw, seq_len)
    sl = seq_len - 1
    sigma = np.maximum(df["F_vol_std_20"].to_numpy(np.float64), 0.002)[sl:]
    ts1 = (pd.to_datetime(df["date"]).diff().dt.days.fillna(1)
           .clip(1, 15).to_numpy(np.float32))
    TS = make_windows(ts1.reshape(-1, 1), seq_len).squeeze(-1)
    stale_cols = [c for c in fcols if c.startswith("F_stale_")]
    stale_raw = (make_windows(df[stale_cols].to_numpy(np.float64), seq_len)
                 if stale_cols else np.zeros((len(X), seq_len, 0)))
    return {"X": X, "y_ret": df["y_ret"].to_numpy(np.float64)[sl:],
            "y_oo": df["y_ret_oo"].to_numpy(np.float64)[sl:],
            "y_dir": df["y_dir"].to_numpy(np.float64)[sl:],
            "sigma": sigma, "dates": df["date"].values[sl:], "TS": TS,
            "stale_raw": stale_raw, "fcols": fcols}


class SectorDataset:
    """同板块多股池化: 共同日历 walk-forward 划分 + 每股独立标准化 + 股票id。

    防泄漏: 划分按全板块 pooled 日期的 70/85 分位日历切点, 段间 EMBARGO_DAYS 隔离;
    每股特征/目标标准化仅用该股训练段(日期<切点)统计量。
    """

    def __init__(self, sector: str, seq_len: int = SEQ_LEN, use_linkage: bool = True,
                 use_external: bool = False, universe=None, raw_dir=None):
        meta = (universe if universe is not None else SECTOR_UNIVERSE)[sector]
        self.raw_dir = raw_dir
        self.sector = sector
        self.codes = list(meta["stocks"].keys())
        self.names = meta["stocks"]
        self.sid_map = {c: i for i, c in enumerate(self.codes)}
        bp = RAW_POOL / f"board_{sector}.csv"
        board = pd.read_csv(bp, parse_dates=["date"]) if bp.exists() else None
        self.use_linkage = use_linkage and board is not None
        self.use_external = use_external

        arrs = {c: _stock_arrays(c, board, seq_len, self.use_linkage,
                                 sector=sector, use_external=use_external,
                                 raw_dir=self.raw_dir)
                for c in self.codes}
        self.fcols = arrs[self.codes[0]]["fcols"]
        all_dates = np.sort(np.unique(np.concatenate([a["dates"] for a in arrs.values()])))
        self.D_train = all_dates[int(len(all_dates) * SPLIT["train"])]
        self.D_val = all_dates[int(len(all_dates) * (SPLIT["train"] + SPLIT["val"]))]
        emb = np.timedelta64(EMBARGO_DAYS, "D")

        keys = ["X", "y_s", "y_ret", "y_oo", "y_dir", "sigma", "dates", "TS",
                "sid", "ym", "ys", "part", "stale_raw"]
        pool = {k: [] for k in keys}
        self.stock_stats = {}
        self.used_codes = []
        for c in self.codes:
            a = arrs[c]
            d = a["dates"]
            tr = d < self.D_train
            va = (d >= self.D_train + emb) & (d < self.D_val)
            te = d >= self.D_val + emb
            if tr.sum() < 50:
                continue                      # 训练样本不足, 剔除该股
            self.used_codes.append(c)
            sid = self.sid_map[c]
            fm = a["X"][tr].reshape(-1, a["X"].shape[-1]).mean(0)
            fs = a["X"][tr].reshape(-1, a["X"].shape[-1]).std(0) + 1e-8
            Xs = ((a["X"] - fm) / fs).astype(np.float32)
            ysc = a["y_ret"] / a["sigma"]
            ym, ys = float(ysc[tr].mean()), float(ysc[tr].std() + 1e-8)
            y_s = ((ysc - ym) / ys).astype(np.float32)
            self.stock_stats[c] = {"y_mean": ym, "y_std": ys}
            for part_id, mask in enumerate((tr, va, te)):
                idx = np.where(mask)[0]
                if len(idx) == 0:
                    continue
                pool["X"].append(Xs[idx])
                pool["y_s"].append(y_s[idx])
                pool["y_ret"].append(a["y_ret"][idx])
                pool["y_oo"].append(a["y_oo"][idx])
                pool["y_dir"].append(a["y_dir"][idx])
                pool["sigma"].append(a["sigma"][idx])
                pool["dates"].append(a["dates"][idx])
                pool["TS"].append(a["TS"][idx])
                pool["stale_raw"].append(a["stale_raw"][idx])
                pool["sid"].append(np.full(len(idx), sid, np.int64))
                pool["ym"].append(np.full(len(idx), ym))
                pool["ys"].append(np.full(len(idx), ys))
                pool["part"].append(np.full(len(idx), part_id, np.int64))
        self.data = {k: np.concatenate(v) for k, v in pool.items()}
        self.n_features = self.data["X"].shape[-1]
        self.n_stocks = len(self.codes)
        self.idx_train = np.where(self.data["part"] == 0)[0]
        self.idx_val = np.where(self.data["part"] == 1)[0]
        self.idx_test = np.where(self.data["part"] == 2)[0]

    def split(self, part):
        idx = {"train": self.idx_train, "val": self.idx_val, "test": self.idx_test}[part]
        d = self.data
        return (d["X"][idx], d["y_s"][idx], d["sid"][idx], d["TS"][idx], idx)

    def split_m4(self, part):
        """M4 双流: 价量流 Xpv + 因子流 Xext + 日历Δt(TS) + 因子 staleness Δt。"""
        idx = {"train": self.idx_train, "val": self.idx_val, "test": self.idx_test}[part]
        d = self.data
        pv_idx = [i for i, c in enumerate(self.fcols)
                  if not c.startswith(("F_ext_", "F_stale_"))]
        ext_idx = [i for i, c in enumerate(self.fcols) if c.startswith("F_ext_")]
        Xpv = d["X"][idx][:, :, pv_idx]
        if ext_idx:
            Xext = d["X"][idx][:, :, ext_idx]
        else:
            Xext = np.zeros((len(idx), d["X"].shape[1], 0), np.float32)
        sr = d["stale_raw"][idx]
        dt_ext = np.clip(sr.mean(-1) if sr.shape[-1] else np.ones(sr.shape[:2]),
                         1, 45).astype(np.float32)
        return (Xpv.astype(np.float32), Xext.astype(np.float32),
                d["TS"][idx].astype(np.float32), dt_ext,
                d["sid"][idx], d["y_s"][idx], idx)

    def invert_pred(self, pred_s, idx):
        d = self.data
        return (pred_s * d["ys"][idx] + d["ym"][idx]) * d["sigma"][idx]

    def test_by_stock(self):
        """返回 {code: (global_test_idx, pred位置)} 供逐股评估。"""
        d = self.data
        out = {}
        for c in self.used_codes:
            sid = self.sid_map[c]
            pos = np.where(d["sid"][self.idx_test] == sid)[0]
            out[c] = (self.idx_test[pos], pos)
        return out

    def val_by_stock(self):
        """验证段逐股索引(供阈值样本外选择)。"""
        d = self.data
        out = {}
        for c in self.used_codes:
            sid = self.sid_map[c]
            pos = np.where(d["sid"][self.idx_val] == sid)[0]
            out[c] = (self.idx_val[pos], pos)
        return out


if __name__ == "__main__":
    from config import ASSETS
    import os
    for code in ASSETS:
        if not os.path.exists(Path(PROC_DIR).parent / "raw" / f"{code}.csv"):
            continue
        d = AssetDataset(code)
        d.save_processed()
        print(f"{code} {ASSETS[code]['name']}: M={len(d.y_ret)} "
              f"train={len(d.idx_train)} val={len(d.idx_val)} test={len(d.idx_test)} "
              f"F={d.n_features()} window={d.X.shape[1]}")
