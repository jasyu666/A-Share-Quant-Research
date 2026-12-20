# -*- coding: utf-8 -*-
"""MA5 方向分类重训实验: 标签=sign(MA5[t+1]-MA5[t]), 分类(BCE), 判定=测试集正确率。
对照: 次日方向分类(y_dir)。同协议(窗口36, 固定60ep+warmup+cosine+SWA, 仅train标准化特征)。
用法: python run_ma5_cls.py --target ma5 --model cnn_cfc_ts_attn --seed 42
结果 results/runs_ma5cls/{target}__{model}__{code}__{seed}.json (acc 等)。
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TRAIN, MODEL_CFG, RESULTS_DIR, ASSETS, SEQ_LEN  # noqa: E402
from dataset import AssetDataset  # noqa: E402
from models import build_model  # noqa: E402
from train import set_seed, CFG_ALIAS  # noqa: E402

OUT = RESULTS_DIR / "runs_ma5cls"
DEVICE = torch.device("cpu")


def labels(ds, target):
    if target == "next":
        return ds.y_dir.astype(np.float32)
    k = {"ma5": 5, "ma10": 10, "ma20": 20}[target]
    ma = ds.df["close"].rolling(k).mean()
    md = (ma.shift(-1) > ma).astype(float).to_numpy()[SEQ_LEN - 1:]
    return md.astype(np.float32)


def run(model, code, seed, target):
    set_seed(seed)
    torch.set_num_threads(4)
    ds = AssetDataset(code, seq_len=SEQ_LEN)
    y = labels(ds, target)
    cfg = dict(MODEL_CFG[model] or MODEL_CFG[CFG_ALIAS[model]])
    m = build_model(model, ds.n_features(), cfg).to(DEVICE)
    need_ts = getattr(m, "use_ts", False)
    Xtr, _, _, idx_tr = ds.split("train")
    Xva, _, _, idx_va = ds.split("val")
    Xte, _, _, idx_te = ds.split("test")
    TS = {p: (ds.split_ts(p) if need_ts else None) for p in ("train", "val", "test")}
    ytr, yva, yte = y[idx_tr], y[idx_va], y[idx_te]

    def ld(X, yy, ts, sh):
        t = [torch.from_numpy(X), torch.from_numpy(yy)]
        if ts is not None:
            t.append(torch.from_numpy(ts))
        return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*t),
                                           batch_size=TRAIN["batch_size"], shuffle=sh)
    trl, val = ld(Xtr, ytr, TS["train"], True), ld(Xva, yva, TS["val"], False)
    opt = torch.optim.AdamW(m.parameters(), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"])
    warm, T = TRAIN["warmup_epochs"], TRAIN["max_epochs"]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm
                                            else 0.5 * (1 + math.cos(math.pi * min((e - warm) / max(T - warm, 1), 1))))
    lossfn = nn.BCEWithLogitsLoss()
    from torch.optim.swa_utils import AveragedModel, update_bn
    swa = AveragedModel(m)
    t0 = time.time()
    for ep in range(T):
        m.train()
        for b in trl:
            xb, yb = b[0].to(DEVICE), b[1].to(DEVICE)
            tb = b[2].to(DEVICE) if need_ts else None
            opt.zero_grad()
            out = m(xb, tb) if hasattr(m, "use_attn") else m(xb)
            logit = out[0] if isinstance(out, tuple) else out
            lossfn(logit, yb).backward()
            nn.utils.clip_grad_norm_(m.parameters(), TRAIN["grad_clip"])
            opt.step()
        sch.step()
        if ep >= TRAIN["swa_start"]:
            swa.update_parameters(m)
    update_bn(trl, swa, device=DEVICE)
    swa.eval()
    core = getattr(swa, "module", swa)

    def acc(X, yy, ts):
        ps = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                xb = torch.from_numpy(X[i:i + 256]).to(DEVICE)
                tb = torch.from_numpy(ts[i:i + 256]).to(DEVICE) if ts is not None else None
                o = core(xb, tb) if hasattr(core, "use_attn") else core(xb)
                ps.append((o[0] if isinstance(o, tuple) else o).cpu().numpy())
        p = np.concatenate(ps)
        return float(((p > 0) == (yy > 0.5)).mean()), float((p > 0).mean()), p
    a_te, posrate, p_te = acc(Xte, yte, TS["test"])
    a_va, _, _ = acc(Xva, yva, TS["val"])
    return {"target": target, "model": model, "code": code, "seed": seed,
            "acc_test": round(a_te, 4), "acc_val": round(a_va, 4),
            "pos_rate": round(posrate, 3), "time_s": round(time.time() - t0, 1),
            "pred": p_te.tolist(), "y_test": ds.y_ret[idx_te].tolist(),
            "test_dates": [str(np.datetime_as_string(d, unit="D")) for d in ds.dates[idx_te]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="ma5", choices=["ma5", "ma10", "ma20", "next"])
    ap.add_argument("--model", default="cnn_cfc_ts_attn")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--codes", nargs="+", default=list(ASSETS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for c in a.codes:
        fp = OUT / f"{a.target}__{a.model}__{c}__{a.seed}.json"
        if fp.exists() and not a.force:
            print("skip", fp.name); continue
        r = run(a.model, c, a.seed, a.target)
        json.dump(r, open(fp, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{a.target} {a.model} {c} s{a.seed}: acc_test={r['acc_test']:.3f} acc_val={r['acc_val']:.3f} ({r['time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
