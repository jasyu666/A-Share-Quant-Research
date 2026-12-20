# -*- coding: utf-8 -*-
"""滚动/扩张重训对照(论文1 walk-forward 思想): 测试期按季度切块(~7块),
每块用"截至块前(留embargo)"的全部数据重训, 预测该块; 拼接成完整测试预测。
对照固定切分(runs_thesis)。每块标准化仅用该块训练段(防泄漏)。
用法: python run_rolling.py --model cnn_cfc_ts_attn --codes ...
结果 results/runs_rolling/{model}__{code}__{seed}.json (含逐块与拼接指标)。
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TRAIN, MODEL_CFG, RESULTS_DIR, ASSETS, SEQ_LEN, EMBARGO  # noqa: E402
from dataset import AssetDataset  # noqa: E402
from models import build_model  # noqa: E402
from metrics import pred_metrics, backtest  # noqa: E402
from train import set_seed, CFG_ALIAS  # noqa: E402

OUT = RESULTS_DIR / "runs_rolling"
DEVICE = torch.device("cpu")
W = 36                 # 与论文主口径一致(输入窗)
EMB = W + 1 + 2        # embargo >= 输入窗+horizon, 防训练标签落入测试回看窗


def train_block(Xtr, ytr, tstr, Xte, tste, model_name, n_feat, seed):
    set_seed(seed)
    torch.set_num_threads(4)
    cfg = dict(MODEL_CFG[model_name] or MODEL_CFG[CFG_ALIAS[model_name]])
    m = build_model(model_name, n_feat, cfg).to(DEVICE)
    need_ts = getattr(m, "use_ts", False)

    def ld(X, y, ts, sh):
        t = [torch.from_numpy(X), torch.from_numpy(y)]
        if ts is not None:
            t.append(torch.from_numpy(ts))
        return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*t),
                                           batch_size=TRAIN["batch_size"], shuffle=sh)
    trl = ld(Xtr, ytr, tstr if need_ts else None, True)
    opt = torch.optim.AdamW(m.parameters(), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"])
    warm, T = TRAIN["warmup_epochs"], TRAIN["max_epochs"]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm
                                            else 0.5 * (1 + math.cos(math.pi * min((e - warm) / max(T - warm, 1), 1))))
    lossfn = nn.HuberLoss(delta=1.0)
    from torch.optim.swa_utils import AveragedModel, update_bn
    swa = AveragedModel(m)
    for ep in range(T):
        m.train()
        for b in trl:
            xb, yb = b[0].to(DEVICE), b[1].to(DEVICE)
            tb = b[2].to(DEVICE) if need_ts else None
            opt.zero_grad()
            o = m(xb, tb) if hasattr(m, "use_attn") else m(xb)
            lossfn(o[0] if isinstance(o, tuple) else o, yb).backward()
            nn.utils.clip_grad_norm_(m.parameters(), TRAIN["grad_clip"])
            opt.step()
        sch.step()
        if ep >= TRAIN["swa_start"]:
            swa.update_parameters(m)
    update_bn(trl, swa, device=DEVICE)
    swa.eval()
    core = getattr(swa, "module", swa)
    ps = []
    with torch.no_grad():
        for i in range(0, len(Xte), 256):
            xb = torch.from_numpy(Xte[i:i + 256]).to(DEVICE)
            tb = torch.from_numpy(tste[i:i + 256]).to(DEVICE) if need_ts else None
            o = core(xb, tb) if hasattr(core, "use_attn") else core(xb)
            ps.append((o[0] if isinstance(o, tuple) else o).cpu().numpy())
    return np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn_cfc_ts_attn")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--codes", nargs="+", default=list(ASSETS))
    ap.add_argument("--freq", default="Q", choices=["Q", "2Q", "Y"],
                    help="重训块频率: Q季度 / 2Q半年 / Y年")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if a.freq == "Q" else f"__{a.freq}"
    for code in a.codes:
        fp = OUT / f"{a.model}__{code}__{a.seed}{suffix}.json"
        if fp.exists() and not a.force:
            print("skip", code); continue
        ds = AssetDataset(code, seq_len=W)
        dates = pd.to_datetime(ds.dates)
        Xraw, yret, sigma, TS = ds.X_raw, ds.y_ret, ds.sigma, ds.TS
        t0 = dates[ds.idx_test[0]]
        months = {"Q": {1, 4, 7, 10}, "2Q": {1, 7}, "Y": {1}}[a.freq]
        starts = sorted({pd.Timestamp(year=d.year, month=m, day=1)
                         for d in dates[ds.idx_test] for m in months
                         if pd.Timestamp(year=d.year, month=m, day=1) <= d})
        bounds = [t0] + [q for q in starts if q > t0] + [dates[-1] + pd.Timedelta(days=1)]
        allp, ally, alld, blocks = [], [], [], []
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            tr = dates < (b0 - pd.Timedelta(days=EMB))
            te = (dates >= b0) & (dates < b1)
            if tr.sum() < 100 or te.sum() < 10:
                continue
            fm = Xraw[tr].reshape(-1, Xraw.shape[-1]).mean(0)
            fs = Xraw[tr].reshape(-1, Xraw.shape[-1]).std(0) + 1e-8
            Xs = ((Xraw - fm) / fs).astype(np.float32)
            ysc = yret / sigma
            ym, ys = ysc[tr].mean(), ysc[tr].std() + 1e-8
            y_s = ((ysc - ym) / ys).astype(np.float32)
            p = train_block(Xs[tr], y_s[tr], TS[tr], Xs[te], TS[te], a.model, Xraw.shape[-1], a.seed)
            pred = (p * ys + ym) * sigma[te]
            allp.append(pred); ally.append(yret[te]); alld.append(ds.dates[te])
            blocks.append({"start": str(b0.date()), "end": str(b1.date()),
                           "n_train": int(tr.sum()), "n_test": int(te.sum())})
        P, Y, D = np.concatenate(allp), np.concatenate(ally), np.concatenate(alld)
        m = pred_metrics(P, Y, (Y > 0).astype(int))
        bt = backtest(P, Y, cost_bps=10.0, mode="long_only")
        r = {"model": a.model, "code": code, "seed": a.seed, "freq": a.freq,
             "n_blocks": len(blocks),
             "blocks": blocks, "metrics": m, "backtest": bt,
             "pred": P.tolist(), "y": Y.tolist(),
             "dates": [str(np.datetime_as_string(d, unit="D")) for d in D]}
        json.dump(r, open(fp, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{code}: blocks={len(blocks)} ic={m['ic']:+.3f} acc={m['dir_acc']:.3f} cum_lo={bt['cum_ret']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
