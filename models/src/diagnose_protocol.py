# -*- coding: utf-8 -*-
"""训练协议诊断(只用验证段, 不触碰测试段):

对指定 model×asset: 固定 60 epoch(warmup5+cosine), 逐 epoch 记录
val loss / val IC / val dir-acc; 训练后离线构造 SWA(start∈{10,20,30,40})
平均权重 + BN 重估, 再评 val 指标; 同时给出"逐epoch最优"(oracle上界, 仅参考)。

目的: 确定正式实验的 epoch 预算与 SWA 窗口。
用法: python diagnose_protocol.py --model cnn_lstm_attn --codes 510300 600519 300059
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TRAIN, MODEL_CFG, RESULTS_DIR  # noqa: E402
from dataset import AssetDataset  # noqa: E402
from models import build_model  # noqa: E402
from train import set_seed, _to_loader, _fwd, CFG_ALIAS  # noqa: E402

DEVICE = torch.device("cpu")
EPOCHS = 60
SWA_STARTS = [10, 20, 30, 40]


def val_ic_acc(pred_s, ds, idx_va):
    pred = pred_s * ds.y_std + ds.y_mean          # 波动率缩放单位(比较用, 单调变换不影响IC)
    y = ds.y_ret[idx_va] / ds.sigma[idx_va]       # 同单位实际值
    ic = stats.spearmanr(pred, y).statistic
    acc = float(((pred > 0) == (ds.y_dir[idx_va] > 0.5)).mean())
    return float(ic), acc


def diagnose(model_name: str, code: str, seed: int = 42):
    set_seed(seed)
    torch.set_num_threads(6)
    ds = AssetDataset(code)
    cfg = MODEL_CFG[model_name] or MODEL_CFG[CFG_ALIAS[model_name]]
    model = build_model(model_name, ds.n_features(), cfg).to(DEVICE)
    need_ts = getattr(model, "use_ts", False)

    Xtr, ytr, _, _ = ds.split("train")
    Xva, yva, _, idx_va = ds.split("val")
    TS = {p: (ds.split_ts(p) if need_ts else None) for p in ("train", "val")}
    tr_ld = _to_loader(Xtr, ytr, 64, True, TS["train"])
    va_ld = _to_loader(Xva, yva, 256, False, TS["val"])

    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN["lr"],
                            weight_decay=TRAIN["weight_decay"])
    warm = TRAIN.get("warmup_epochs", 5)

    def lr_lambda(ep):
        if ep < warm:
            return (ep + 1) / warm
        prog = (ep - warm) / max(EPOCHS - warm, 1)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    lossfn = nn.HuberLoss(delta=1.0)

    def predict(mdl, X, TSx):
        out_s = []
        mdl.eval()
        with torch.no_grad():
            for i in range(0, len(X), 256):
                xb = torch.from_numpy(X[i:i + 256])
                tb = torch.from_numpy(TSx[i:i + 256]) if TSx is not None else None
                out_s.append(_fwd(mdl, xb, tb).numpy())
        return np.concatenate(out_s)

    def val_eval(mdl):
        p = predict(mdl, Xva, TS["val"])
        loss = float(np.mean([0.5 * min(abs(e), 1) ** 2 if abs(e) < 1 else abs(e) - 0.5
                              for e in (p - yva)]))
        ic, acc = val_ic_acc(p, ds, idx_va)
        return loss, ic, acc

    snaps, curve = [], []
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        for batch in tr_ld:
            xb, yb = batch[0], batch[1]
            tb = batch[2] if need_ts else None
            opt.zero_grad()
            lossfn(_fwd(model, xb, tb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad_clip"])
            opt.step()
        sched.step()
        vl, vic, vacc = val_eval(model)
        curve.append({"ep": ep, "val_loss": vl, "val_ic": vic, "val_acc": vacc})
        snaps.append({k: v.detach().clone() for k, v in model.state_dict().items()
                      if v.dtype.is_floating_point})

    # SWA 离线构造
    swa_rows = []
    for st in SWA_STARTS:
        avg = {k: torch.mean(torch.stack([s[k] for s in snaps[st:]]), 0)
               for k in snaps[0]}
        model.load_state_dict(avg, strict=False)
        from torch.optim.swa_utils import update_bn
        update_bn(tr_ld, model, device=DEVICE)
        vl, vic, vacc = val_eval(model)
        swa_rows.append({"swa_start": st, "n_avg": EPOCHS - st,
                         "val_loss": vl, "val_ic": vic, "val_acc": vacc})

    best_ep = max(curve, key=lambda r: r["val_ic"])
    res = {"model": model_name, "code": code, "seed": seed,
           "train_time_s": round(time.time() - t0, 1),
           "curve": curve, "swa": swa_rows, "oracle_best_ep": best_ep}
    out = RESULTS_DIR / "diagnose" / f"{model_name}__{code}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f)
    print(f"\n=== {model_name} @ {code} ({res['train_time_s']}s) ===")
    print("  epoch曲线(每5):", [(c["ep"], round(c["val_ic"], 4)) for c in curve[::5]])
    print(f"  oracle最优epoch: {best_ep['ep']} val_ic={best_ep['val_ic']:.4f}")
    for r in swa_rows:
        print(f"  SWA start={r['swa_start']:2d} (avg {r['n_avg']}): "
              f"loss={r['val_loss']:.4f} ic={r['val_ic']:+.4f} acc={r['val_acc']:.3f}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--codes", nargs="+", default=["510300", "600519", "300059"])
    a = ap.parse_args()
    for c in a.codes:
        diagnose(a.model, c)
