# -*- coding: utf-8 -*-
"""Phase A 池化训练: 同板块多股共享模型 + 股票嵌入 + 联动特征。

协议与 Phase-1 一致(固定60ep+warmup5+cosine+SWA ep10起), 但:
- 数据为 SectorDataset(共同日历划分, 每股标准化);
- 模型带股票嵌入, BN 重估只作用于 CNN 前端(避免 sid 依赖);
- 评估逐股还原 + 板块聚合, 落盘每股指标供跨模型配对(单位=sector×stock×seed)。
"""
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TRAIN, MODEL_CFG, RESULTS_DIR, BACKTEST  # noqa: E402
from dataset import SectorDataset  # noqa: E402
from models import build_model, count_params  # noqa: E402
from metrics import pred_metrics, backtest  # noqa: E402
from train import set_seed, CFG_ALIAS  # noqa: E402

DEVICE = torch.device("cpu")
POOL_DIR = RESULTS_DIR / "runs_pool"


def _loader(X, y, sid, ts, bs, shuffle):
    tds = torch.utils.data.TensorDataset(
        torch.from_numpy(X), torch.from_numpy(y),
        torch.from_numpy(sid), torch.from_numpy(ts))
    return torch.utils.data.DataLoader(tds, batch_size=bs, shuffle=shuffle)


def _refresh_bn(core, loader):
    """只对 CNN 前端重估 BN 统计(股票嵌入不影响前端激活)。"""
    cnn = core.cnn
    for m in cnn.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()
            m.momentum = None
    cnn.train()
    with torch.no_grad():
        for batch in loader:
            cnn(batch[0].to(DEVICE))
    cnn.eval()


def train_pooled(model_name, sector, seed, use_linkage=True, stock_emb=8,
                 use_external=False, universe=None, raw_dir=None, seq_len=None):
    set_seed(seed)
    torch.set_num_threads(4)
    ds = SectorDataset(sector, use_linkage=use_linkage, use_external=use_external,
                       universe=universe, raw_dir=raw_dir,
                       **({"seq_len": seq_len} if seq_len else {}))
    cfg = dict(MODEL_CFG[model_name] or MODEL_CFG[CFG_ALIAS[model_name]])
    cfg["stock_emb"] = stock_emb
    cfg["n_stocks"] = ds.n_stocks
    model = build_model(model_name, ds.n_features, cfg).to(DEVICE)
    n_par = count_params(model)
    need_ts = getattr(model, "use_ts", False)

    Xtr, ytr, sidtr, tstr, _ = ds.split("train")
    Xva, yva, sidva, tsva, _ = ds.split("val")
    tr_ld = _loader(Xtr, ytr, sidtr, tstr, TRAIN["batch_size"], True)
    va_ld = _loader(Xva, yva, sidva, tsva, TRAIN["batch_size"], False)

    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN["lr"],
                            weight_decay=TRAIN["weight_decay"])
    warm, T_ep = TRAIN.get("warmup_epochs", 5), TRAIN["max_epochs"]

    def lr_lambda(ep):
        if ep < warm:
            return (ep + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min((ep - warm) / max(T_ep - warm, 1), 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    lossfn = nn.HuberLoss(delta=1.0)
    from torch.optim.swa_utils import AveragedModel
    swa = AveragedModel(model)
    swa_start = TRAIN.get("swa_start", 10)

    def fwd(m, xb, tb, sb):
        out = m(xb, tb, sb)
        return out[0] if isinstance(out, tuple) else out

    t0, hist, best_val, best_ep = time.time(), [], np.inf, -1
    for ep in range(T_ep):
        model.train()
        tl = 0.0
        for xb, yb, sb, tb in tr_ld:
            xb, yb, sb, tb = xb.to(DEVICE), yb.to(DEVICE), sb.to(DEVICE), tb.to(DEVICE)
            opt.zero_grad()
            loss = lossfn(fwd(model, xb, tb if need_ts else None, sb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad_clip"])
            opt.step()
            tl += loss.item() * len(xb)
        sched.step()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yb, sb, tb in va_ld:
                xb, yb, sb, tb = xb.to(DEVICE), yb.to(DEVICE), sb.to(DEVICE), tb.to(DEVICE)
                vl += lossfn(fwd(model, xb, tb if need_ts else None, sb), yb).item() * len(xb)
        vl /= max(len(Xva), 1)
        hist.append({"ep": ep, "train": tl / len(Xtr), "val": vl})
        if vl < best_val:
            best_val, best_ep = vl, ep
        if ep >= swa_start:
            swa.update_parameters(model)
    train_time = time.time() - t0

    _refresh_bn(swa.module, tr_ld)
    swa.eval()
    core = swa.module

    def predict(X, sid, ts):
        ps = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                xb = torch.from_numpy(X[i:i + 256]).to(DEVICE)
                sb = torch.from_numpy(sid[i:i + 256]).to(DEVICE)
                tb = torch.from_numpy(ts[i:i + 256]).to(DEVICE) if need_ts else None
                ps.append(fwd(swa, xb, tb, sb).cpu().numpy())
        return np.concatenate(ps)

    # 逐股评估
    d = ds.data
    per_stock = {}
    for c, (gidx, pos) in ds.test_by_stock().items():
        if len(gidx) < 30:
            continue
        pred_s = predict(d["X"][gidx], d["sid"][gidx], d["TS"][gidx])
        pred = ds.invert_pred(pred_s, gidx)
        y = d["y_ret"][gidx]
        m = pred_metrics(pred, y, d["y_dir"][gidx].astype(int))
        bt = backtest(pred, y, d["y_oo"][gidx], cost_bps=BACKTEST["cost_bps"])
        per_stock[c] = {"name": ds.names[c], "metrics": m, "backtest": bt,
                        "pred": pred.tolist(), "y": y.tolist(),
                        "dates": [str(np.datetime_as_string(x, unit="D")) for x in d["dates"][gidx]]}

    # 验证段逐股预测(供阈值样本外选择, 不用于任何测试段决策)
    per_stock_val = {}
    for c, (gidx, pos) in ds.val_by_stock().items():
        if len(gidx) < 30:
            continue
        pred_s = predict(d["X"][gidx], d["sid"][gidx], d["TS"][gidx])
        pred = ds.invert_pred(pred_s, gidx)
        per_stock_val[c] = {"pred": pred.tolist(), "y": d["y_ret"][gidx].tolist(),
                            "dates": [str(np.datetime_as_string(x, unit="D"))
                                      for x in d["dates"][gidx]]}

    ic_mean = float(np.mean([v["metrics"]["ic"] for v in per_stock.values()])) if per_stock else 0.0
    acc_mean = float(np.mean([v["metrics"]["dir_acc"] for v in per_stock.values()])) if per_stock else 0.0
    return {"model": model_name, "sector": sector, "seed": seed,
            "use_linkage": use_linkage, "stock_emb": stock_emb,
            "use_external": use_external,
            "n_params": n_par, "n_stocks_used": len(ds.used_codes),
            "used_codes": ds.used_codes, "n_features": ds.n_features,
            "n_train": len(ds.idx_train), "n_test": len(ds.idx_test),
            "D_train": str(np.datetime_as_string(ds.D_train, unit="D")),
            "D_val": str(np.datetime_as_string(ds.D_val, unit="D")),
            "best_epoch": best_ep, "val_loss": float(best_val),
            "train_time_s": round(train_time, 1),
            "sector_ic_mean": ic_mean, "sector_acc_mean": acc_mean,
            "per_stock": per_stock, "per_stock_val": per_stock_val,
            "history": hist[::5]}


def save_pool(res):
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{res['model']}__{res['sector']}__{res['seed']}"
    if not res["use_linkage"]:
        tag += "__nolink"
    if res["stock_emb"] == 0:
        tag += "__noemb"
    if res.get("use_external"):
        tag += "__ext"
    with open(POOL_DIR / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sector", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nolink", action="store_true")
    ap.add_argument("--noemb", action="store_true")
    a = ap.parse_args()
    r = train_pooled(a.model, a.sector, a.seed,
                     use_linkage=not a.nolink, stock_emb=0 if a.noemb else 8)
    save_pool(r)
    print(f"{a.model} {a.sector} s{a.seed}: stocks={r['n_stocks_used']} "
          f"F={r['n_features']} train={r['n_train']} test={r['n_test']} "
          f"IC={r['sector_ic_mean']:+.4f} acc={r['sector_acc_mean']:.3f} "
          f"({r['train_time_s']}s)")
    for c, v in r["per_stock"].items():
        print(f"   {c} {v['name']}: ic={v['metrics']['ic']:+.4f} acc={v['metrics']['dir_acc']:.3f}")
