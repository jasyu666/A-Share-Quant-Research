# -*- coding: utf-8 -*-
"""Phase C: M4 异频多流模型训练。协议同 Phase A/B(60ep+SWA)。
模型: m4_cfc(双流CfC, 因子流用staleness Δt) / m4_lstm(双流LSTM基线) /
      m4_cfc_nodt(消融: 因子流Δt≡1)。
"""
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
from m4 import build_m4  # noqa: E402
from models import count_params  # noqa: E402
from metrics import pred_metrics, backtest  # noqa: E402
from train import set_seed  # noqa: E402
from train_pool import _refresh_bn  # noqa: E402

DEVICE = torch.device("cpu")
M4_DIR = RESULTS_DIR / "runs_m4"
EXT_DT = {"m4_cfc": True, "m4_lstm": False, "m4_cfc_nodt": False}


def _loader(parts, bs, shuffle):
    Xpv, Xext, dt_cal, dt_ext, sid, y, _ = parts
    tds = torch.utils.data.TensorDataset(*[torch.from_numpy(a) for a in
                                           (Xpv, Xext, dt_cal, dt_ext, sid, y)])
    return torch.utils.data.DataLoader(tds, batch_size=bs, shuffle=shuffle)


def train_m4(model_name, sector, seed, stock_emb=8):
    set_seed(seed)
    torch.set_num_threads(4)
    ds = SectorDataset(sector, use_external=True)
    cfg = dict(MODEL_CFG["cnn_cfc_attn"])
    cfg["stock_emb"] = stock_emb
    cfg["n_stocks"] = ds.n_stocks
    cfg["ext_dt"] = EXT_DT[model_name]
    pv_idx = [i for i, c in enumerate(ds.fcols) if not c.startswith(("F_ext_", "F_stale_"))]
    ext_idx = [i for i, c in enumerate(ds.fcols) if c.startswith("F_ext_")]
    n_pv, n_ext = len(pv_idx), len(ext_idx)
    model = build_m4(model_name, n_pv, n_ext, cfg).to(DEVICE)
    n_par = count_params(model)

    tr = ds.split_m4("train"); va = ds.split_m4("val")
    tr_ld = _loader(tr, TRAIN["batch_size"], True)
    va_ld = _loader(va, TRAIN["batch_size"], False)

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

    def fwd(m, b):
        xpv, xext, dc, de, sid, y = [t.to(DEVICE) for t in b]
        out = m(xpv, xext, dc, de, sid)
        return out[0], y

    t0, hist, best_val, best_ep = time.time(), [], np.inf, -1
    for ep in range(T_ep):
        model.train()
        tl = 0.0
        for b in tr_ld:
            opt.zero_grad()
            pred, y = fwd(model, b)
            loss = lossfn(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad_clip"])
            opt.step()
            tl += loss.item() * len(y)
        sched.step()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for b in va_ld:
                pred, y = fwd(model, b)
                vl += lossfn(pred, y).item() * len(y)
        vl /= max(len(va[0]), 1)
        hist.append({"ep": ep, "train": tl / len(tr[0]), "val": vl})
        if vl < best_val:
            best_val, best_ep = vl, ep
        if ep >= swa_start:
            swa.update_parameters(model)
    train_time = time.time() - t0
    _refresh_bn(swa.module, tr_ld)
    swa.eval()

    def predict(parts):
        Xpv, Xext, dc, de, sid, y, idx = parts
        ps = []
        with torch.no_grad():
            for i in range(0, len(Xpv), 256):
                b = [torch.from_numpy(a[i:i + 256]).to(DEVICE)
                     for a in (Xpv, Xext, dc, de, sid)]
                ps.append(swa(*b)[0].cpu().numpy())
        return np.concatenate(ps), idx

    d = ds.data
    te = ds.split_m4("test")
    per_stock = {}
    for c, (gidx, pos) in ds.test_by_stock().items():
        if len(gidx) < 30:
            continue
        sub = tuple(a[pos] for a in te[:6]) + (gidx,)
        pred_s, _ = predict(sub)
        pred = ds.invert_pred(pred_s, gidx)
        y = d["y_ret"][gidx]
        m = pred_metrics(pred, y, d["y_dir"][gidx].astype(int))
        bt = backtest(pred, y, d["y_oo"][gidx], cost_bps=BACKTEST["cost_bps"])
        per_stock[c] = {"name": ds.names[c], "metrics": m, "backtest": bt,
                        "pred": pred.tolist(), "y": y.tolist()}
    ic_mean = float(np.mean([v["metrics"]["ic"] for v in per_stock.values()])) if per_stock else 0.0
    acc_mean = float(np.mean([v["metrics"]["dir_acc"] for v in per_stock.values()])) if per_stock else 0.0
    return {"model": model_name, "sector": sector, "seed": seed,
            "n_params": n_par, "n_pv": n_pv, "n_ext": n_ext,
            "ext_dt": cfg["ext_dt"], "n_stocks_used": len(ds.used_codes),
            "best_epoch": best_ep, "val_loss": float(best_val),
            "train_time_s": round(train_time, 1),
            "sector_ic_mean": ic_mean, "sector_acc_mean": acc_mean,
            "per_stock": per_stock, "history": hist[::5]}


def save_m4(res):
    M4_DIR.mkdir(parents=True, exist_ok=True)
    with open(M4_DIR / f"{res['model']}__{res['sector']}__{res['seed']}.json",
              "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sector", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    r = train_m4(a.model, a.sector, a.seed)
    save_m4(r)
    print(f"{a.model} {a.sector} s{a.seed}: pv={r['n_pv']} ext={r['n_ext']} "
          f"IC={r['sector_ic_mean']:+.4f} acc={r['sector_acc_mean']:.3f} ({r['train_time_s']}s)")
    for c, v in r["per_stock"].items():
        print(f"   {c} {v['name']}: ic={v['metrics']['ic']:+.4f}")
