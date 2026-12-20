# -*- coding: utf-8 -*-
"""评估指标(预测质量) + 简易向量化回测(策略表现)。"""
import numpy as np
from scipy import stats  # type: ignore


def pred_metrics(pred: np.ndarray, y_ret: np.ndarray, y_dir: np.ndarray) -> dict:
    """pred/y_ret 均为原始收益单位(非标准化)。"""
    rmse = float(np.sqrt(np.mean((pred - y_ret) ** 2)))
    mae = float(np.mean(np.abs(pred - y_ret)))
    dir_pred = (pred > 0).astype(np.int64)
    acc = float((dir_pred == y_dir).mean())
    # IC / RankIC
    ic = float(np.corrcoef(pred, y_ret)[0, 1]) if pred.std() > 1e-12 else 0.0
    rank_ic = float(stats.spearmanr(pred, y_ret).statistic) if pred.std() > 1e-12 else 0.0
    # AUC(以回归输出为分数)
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y_dir, pred)) if len(np.unique(y_dir)) > 1 else np.nan
    except Exception:  # noqa: BLE001
        auc = np.nan
    return {"rmse": rmse, "mae": mae, "dir_acc": acc, "ic": ic,
            "rank_ic": rank_ic, "auc": auc, "n": int(len(pred))}


def backtest(pred: np.ndarray, ret_cc: np.ndarray, ret_oo: np.ndarray | None = None,
             cost_bps: float = 10.0, mode: str = "long_short",
             deadband: float = 0.0) -> dict:
    """向量化回测。

    对齐约定: pred[t] 由 t 日收盘前信息生成; ret_cc[t]=ln(c_{t+1}/c_t),
    ret_oo[t]=ln(o_{t+2}/o_{t+1})(A股T+1: t+1开盘买入, t+2开盘卖出)。
    因此 pos[t]=sign(pred[t]) 直接作用于 ret[t], 不再额外滞后。
    mode: long_short -> pos=sign(pred); long_only -> pos=max(sign,0)
    cost_bps: 单边成本(基点), 按 |Δpos| 计。
    """
    sig = np.sign(pred)
    if deadband > 0:
        sig = np.where(np.abs(pred) > deadband, sig, 0.0)
    if mode == "long_only":
        pos = np.maximum(sig, 0.0)
    else:
        pos = sig

    for name, r in (("cc", ret_cc), ("oo", ret_oo)):
        if r is None:
            continue
        gross = pos * r
        turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
        cost = turn * cost_bps / 1e4
        net = gross - cost
        cum = float(np.prod(1.0 + net) - 1.0)
        n = len(net)
        ann = float((1.0 + cum) ** (252.0 / max(n, 1)) - 1.0)
        sd = float(net.std())
        sharpe = float(net.mean() / (sd + 1e-12) * np.sqrt(252))
        nav = np.cumprod(1.0 + net)
        mdd = float((nav / np.maximum.accumulate(nav) - 1.0).min())
        win = float((net[pos != 0] > 0).mean()) if (pos != 0).any() else np.nan
        bh = float(np.prod(1.0 + r) - 1.0)
        if name == "cc":
            out = {"cum_ret": cum, "ann_ret": ann, "sharpe": sharpe, "max_dd": mdd,
                   "win_rate": win, "turnover": float(turn.mean()),
                   "bh_cum_ret": bh, "bh_sharpe": float(r.mean() / (r.std() + 1e-12) * np.sqrt(252))}
        else:
            out["cum_ret_oo"] = cum
            out["ann_ret_oo"] = ann
            out["sharpe_oo"] = sharpe
            out["max_dd_oo"] = mdd
    return out
