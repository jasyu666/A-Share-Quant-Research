# -*- coding: utf-8 -*-
"""统一训练框架: torch 模型(早停+多seed) 与 sklearn 风格基线。

对外接口:
    run_one(model_name, code, seed) -> dict(指标/回测/耗时/注意力)
所有回归预测在评估前还原到原始对数收益单位。
"""
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TRAIN, MODEL_CFG, RESULTS_DIR, BACKTEST, SEQ_LEN  # noqa: E402
from dataset import AssetDataset  # noqa: E402
from models import build_model, count_params  # noqa: E402
from metrics import pred_metrics, backtest  # noqa: E402

DEVICE = torch.device("cpu")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def _live_dump(fp: Path, obj: dict):
    """原子写实时训练状态(供 live 服务读取)。尽力而为: Windows 下服务正读该文件时
    os.replace 会 PermissionError, 此时跳过本次更新, 绝不拖垮训练。"""
    try:
        tmp = fp.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, fp)
    except OSError:
        pass


def _to_loader(X, y, batch_size, shuffle, ts=None):
    tensors = [torch.from_numpy(X), torch.from_numpy(y)]
    if ts is not None:
        tensors.append(torch.from_numpy(ts))
    tds = torch.utils.data.TensorDataset(*tensors)
    return torch.utils.data.DataLoader(tds, batch_size=batch_size, shuffle=shuffle)


def _fwd(model, xb, tb):
    """统一前向: CnnRnnAttention 接受 (x, ts); 基线只接受 x。"""
    out = model(xb, tb) if hasattr(model, "use_attn") else model(xb)
    return out[0] if isinstance(out, tuple) else out


def train_torch(model_name: str, ds: AssetDataset, seed: int, return_model: bool = False):
    set_seed(seed)
    torch.set_num_threads(4)
    cfg = MODEL_CFG[model_name]
    if cfg is None:                       # 消融变体复用主模型配置
        cfg = MODEL_CFG[CFG_ALIAS[model_name]]
    model = build_model(model_name, ds.n_features(), cfg).to(DEVICE)
    n_par = count_params(model)
    need_ts = getattr(model, "use_ts", False)

    live_dir = os.environ.get("LIVE_LOG_DIR")
    live_fp = None
    if live_dir:
        Path(live_dir).mkdir(parents=True, exist_ok=True)
        live_fp = Path(live_dir) / f"{model_name}__{ds.code}__{seed}.json"
        _live_dump(live_fp, {"model": model_name, "code": ds.code, "seed": seed,
                             "status": "training", "ep": -1, "n_params": n_par, "history": []})

    Xtr, ytr, _, _ = ds.split("train")
    Xva, yva, _, _ = ds.split("val")
    Xte, _, _, idx_te = ds.split("test")
    TS = {p: (ds.split_ts(p) if need_ts else None)
          for p in ("train", "val", "test")}

    tr_ld = _to_loader(Xtr, ytr, TRAIN["batch_size"], True, TS["train"])
    va_ld = _to_loader(Xva, yva, TRAIN["batch_size"], False, TS["val"])

    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN["lr"],
                            weight_decay=TRAIN["weight_decay"])
    # warmup + cosine, 固定预算(不早停)
    warm = TRAIN.get("warmup_epochs", 0)
    T_ep = TRAIN["max_epochs"]

    def lr_lambda(ep):
        if warm and ep < warm:
            return (ep + 1) / warm
        prog = (ep - warm) / max(T_ep - warm, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    lossfn = nn.HuberLoss(delta=1.0)

    from torch.optim.swa_utils import AveragedModel, update_bn
    swa_model = AveragedModel(model)
    swa_start = TRAIN.get("swa_start", T_ep)

    best_val, best_ep = np.inf, -1        # 仅诊断记录, 不用于选择
    t0 = time.time()
    history = []
    for ep in range(T_ep):
        model.train()
        tr_loss = 0.0
        for batch in tr_ld:
            xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
            tb = batch[2].to(DEVICE) if need_ts else None
            opt.zero_grad()
            loss = lossfn(_fwd(model, xb, tb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad_clip"])
            opt.step()
            tr_loss += loss.item() * len(xb)
        sched.step()
        tr_loss /= len(Xtr)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for batch in va_ld:
                xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
                tb = batch[2].to(DEVICE) if need_ts else None
                va_loss += lossfn(_fwd(model, xb, tb), yb).item() * len(xb)
        va_loss /= len(Xva)
        history.append({"ep": ep, "train": tr_loss, "val": va_loss,
                        "lr": sched.get_last_lr()[0]})
        if live_fp:
            _live_dump(live_fp, {"model": model_name, "code": ds.code, "seed": seed,
                                 "status": "training", "ep": ep, "n_params": n_par,
                                 "history": history, "train_time_s": round(time.time() - t0, 1)})
        if va_loss < best_val:
            best_val, best_ep = va_loss, ep
        if ep >= swa_start:
            swa_model.update_parameters(model)
    train_time = time.time() - t0

    # SWA: 平均权重 + 用训练集重估 BN 统计
    if swa_start < T_ep:
        update_bn(tr_ld, swa_model, device=DEVICE)
        eval_model = swa_model
        protocol = "swa"
    else:
        eval_model = model
        protocol = "last"
    eval_model.eval()
    core = getattr(eval_model, "module", eval_model)

    def predict(X, TSx=None):
        preds, alphas = [], []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                xb = torch.from_numpy(X[i:i + 256]).to(DEVICE)
                tb = torch.from_numpy(TSx[i:i + 256]).to(DEVICE) if TSx is not None else None
                out = eval_model(xb, tb) if hasattr(core, "use_attn") else eval_model(xb)
                preds.append(out[0].cpu().numpy())
                if isinstance(out, tuple) and out[1] is not None:
                    alphas.append(out[1].cpu().numpy())
        p = np.concatenate(preds)
        a = np.concatenate(alphas) if alphas else None
        return p, a

    pred_va_s, _ = predict(Xva, TS["val"])
    pred_te_s, alpha_te = predict(Xte, TS["test"])

    # 还原到原始收益单位: z-score 逆变换 × 波动率缩放逆变换
    pred_te = (pred_te_s * ds.y_std + ds.y_mean) * ds.sigma[idx_te]
    y_te = ds.y_ret[idx_te]
    y_dir_te = ds.y_dir[idx_te]
    m = pred_metrics(pred_te, y_te, y_dir_te)

    bt = backtest(pred_te, y_te, ds.y_oo[idx_te],
                  cost_bps=BACKTEST["cost_bps"], mode="long_short")
    bt_lo = backtest(pred_te, y_te, ds.y_oo[idx_te],
                     cost_bps=BACKTEST["cost_bps"], mode="long_only")
    bt = {f"{k}": v for k, v in bt.items()}
    bt = {**{k: v for k, v in bt.items()}, **{f"{k}_lo": v for k, v in bt_lo.items()
                                              if k in ("cum_ret", "sharpe", "max_dd")}}

    attn_mean = alpha_te.mean(0).tolist() if alpha_te is not None else None
    if live_fp:
        _live_dump(live_fp, {"model": model_name, "code": ds.code, "seed": seed,
                             "status": "done", "ep": T_ep - 1, "n_params": n_par,
                             "history": history, "best_epoch": best_ep,
                             "train_time_s": round(train_time, 1),
                             "ic": m["ic"], "acc": m["dir_acc"],
                             "cum_lo": bt.get("cum_ret_lo")})
    res = {
        "model": model_name, "code": ds.code, "seed": seed,
        "n_params": n_par, "best_epoch": best_ep, "val_loss": float(best_val),
        "protocol": protocol,
        "train_time_s": round(train_time, 1),
        "metrics": m, "backtest": bt,
        "history": history[::5],
        "attn_mean": attn_mean,
        "pred_test": pred_te.tolist(),
        "y_test": y_te.tolist(),
        "test_dates": [str(np.datetime_as_string(d, unit="D")) for d in ds.dates[idx_te]],
    }
    if return_model:
        return res, core, ds
    return res


# ---------------------------------------------------------------- sklearn 基线
def _flatten_for_tree(X):
    """窗口 -> [最后一日特征, 窗口均值, 窗口标准差]"""
    last = X[:, -1, :]
    mean = X.mean(1)
    std = X.std(1)
    return np.concatenate([last, mean, std], axis=1)


def train_sklearn(model_name: str, ds: AssetDataset, seed: int) -> dict:
    from config import MODEL_CFG
    t0 = time.time()
    Xtr, ytr, _, _ = ds.split("train")
    Xva, yva, _, _ = ds.split("val")
    Xte, _, _, idx_te = ds.split("test")
    Ftr, Fva, Fte = map(_flatten_for_tree, (Xtr, Xva, Xte))

    if model_name == "lgbm":
        import lightgbm as lgb
        cfg = MODEL_CFG["lgbm"]
        model = lgb.LGBMRegressor(random_state=seed, verbosity=-1, **cfg)
        model.fit(Ftr, ytr, eval_set=[(Fva, yva)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    elif model_name == "ridge":
        from sklearn.linear_model import RidgeCV
        model = RidgeCV(alphas=np.logspace(-3, 3, 13))
        model.fit(Ftr, ytr)
    else:
        raise ValueError(model_name)

    pred_te_s = model.predict(Fte)
    pred_te = (pred_te_s * ds.y_std + ds.y_mean) * ds.sigma[idx_te]
    y_te = ds.y_ret[idx_te]
    m = pred_metrics(pred_te, y_te, ds.y_dir[idx_te])
    bt = backtest(pred_te, y_te, ds.y_oo[idx_te],
                  cost_bps=BACKTEST["cost_bps"], mode="long_short")
    return {
        "model": model_name, "code": ds.code, "seed": seed,
        "n_params": None, "best_epoch": None, "val_loss": None,
        "train_time_s": round(time.time() - t0, 1),
        "metrics": m, "backtest": bt, "history": [], "attn_mean": None,
        "pred_test": pred_te.tolist(), "y_test": y_te.tolist(),
        "test_dates": [str(np.datetime_as_string(d, unit="D")) for d in ds.dates[idx_te]],
    }


NEURAL_MODELS = {"cnn_lstm_attn", "cnn_cfc_attn", "cnn_cfc_ts_attn",
                 "cnn_lstm_noattn", "cnn_cfc_noattn", "cnn_cfc_ts_noattn", "cnn_cfc_qhead",
                 "cnn_lstm_qhead", "lstm_only", "cnn_only",
                 "cnn2d_lstm_attn", "cnn2d_cfc_attn", "cnn2d_cfc_ts_attn",
                 "cnn2d_lstm_noattn", "cnn2d_cfc_ts_noattn", "cnn2d1d_cfc_ts_attn",
                 "cnn2d_flatten16_cfc_ts_attn", "cnn2d_flatten16_cfc_ts_noattn"}
CFG_ALIAS = {"cnn_lstm_noattn": "cnn_lstm_attn", "cnn_cfc_noattn": "cnn_cfc_attn",
             "cnn_cfc_ts_attn": "cnn_cfc_attn", "cnn_cfc_ts_noattn": "cnn_cfc_attn",
             "cnn_cfc_qhead": "cnn_cfc_attn",
             "cnn_lstm_qhead": "cnn_lstm_attn",
             "cnn2d_lstm_attn": "cnn_lstm_attn", "cnn2d_cfc_attn": "cnn_cfc_attn",
             "cnn2d_cfc_ts_attn": "cnn_cfc_attn",
             "cnn2d_lstm_noattn": "cnn_lstm_attn", "cnn2d_cfc_ts_noattn": "cnn_cfc_attn",
             "cnn2d1d_cfc_ts_attn": "cnn_cfc_attn",
             "cnn2d_flatten16_cfc_ts_attn": "cnn_cfc_attn",
             "cnn2d_flatten16_cfc_ts_noattn": "cnn_cfc_attn"}


def run_one(model_name: str, code: str, seed: int, seq_len: int = SEQ_LEN) -> dict:
    ds = AssetDataset(code, seq_len=seq_len)
    if model_name in NEURAL_MODELS:
        return train_torch(model_name, ds, seed)
    return train_sklearn(model_name, ds, seed)


def save_run(res: dict):
    out = RESULTS_DIR / "runs" / f"{res['model']}__{res['code']}__{res['seed']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    r = run_one(a.model, a.code, a.seed)
    save_run(r)
    print(json.dumps({k: r[k] for k in
                      ("model", "code", "seed", "n_params", "best_epoch",
                       "train_time_s", "metrics", "backtest")},
                     ensure_ascii=False, indent=1))
