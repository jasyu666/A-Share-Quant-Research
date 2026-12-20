# -*- coding: utf-8 -*-
"""归因诊断(学习思考 §6/§7/§8): 验证注意力是否忽略异动 + 哪些因子驱动 + 稳定性 + 回声。
A 注意力-异动相关: corr(逐样本α_t, anomaly_t); 异常日预测误差。
B 特征级归因: Integrated Gradients 把预测归因到每个输入特征, 聚合排名。
C 稳定性: 跨 seed 特征重要性 Spearman 秩相关 + top-k 重叠(真因子判据)。
D 回声: lag−1 vs lag0 + 符号-幅度。
主对象 cnn_cfc_ts_attn(主口径, 有注意力, 3seed); 对照 cnn_cfc_ts_noattn(IG对比)。
重训(可复现)捕获模型, 推理算 α/IG。结果 results/attribution/ + attribution_summary.csv + 图。
用法: python diagnose_attribution.py --seeds 42 7 2024 --codes 688981 300750 510300 510050 510500
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, FIG_DIR, ASSETS  # noqa: E402
from dataset import AssetDataset  # noqa: E402
from train import train_torch  # noqa: E402

OUT = RESULTS_DIR / "attribution"
SEQ_LEN = 36
ANOM_FEATS = ["F_ret_1", "F_vol_z_20", "F_turn_z_20", "F_vol_std_5"]  # 理论异动: 价格跳/量/换手/波动


def anomaly_score(X, fcols):
    """逐时间步异动分 = 选定理论特征绝对值均值(标准化空间)。X:(B,T,F)→(B,T)。"""
    idx = [fcols.index(f) for f in ANOM_FEATS if f in fcols]
    if not idx:
        return np.abs(X).mean(-1)
    return np.abs(X[:, :, idx]).mean(-1)


def integrated_gradients(model, x, ts, steps=20, batch=64):
    """IG: baseline=0(标准化均值), 沿路径积分梯度×输入差。返回 (B,T,F) 归因。"""
    model.eval()
    igs = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).float()
        tb = torch.from_numpy(ts[i:i + batch]).float() if ts is not None else None
        diff = xb.clone()
        grads = torch.zeros_like(xb)
        for k in range(steps):
            a = (k + 0.5) / steps
            xi = (a * diff).clone().requires_grad_(True)
            out, _ = model(xi, tb)
            g = torch.autograd.grad(out.sum(), xi)[0]
            grads += g.detach()
        grads /= steps
        igs.append((diff * grads).numpy())
    return np.concatenate(igs)


def lagcorr(p, y, lag):
    a, b = (p[-lag:], y[:lag]) if lag < 0 else ((p[:-lag], y[lag:]) if lag > 0 else (p, y))
    return float(np.corrcoef(a, b)[0, 1])


def diagnose_one(model_name, code, seed, ig_steps):
    fp = OUT / f"{model_name}__{code}__{seed}.json"
    if fp.exists():
        return json.load(open(fp, encoding="utf-8"))
    ds = AssetDataset(code, seq_len=SEQ_LEN)
    res, model, ds = train_torch(model_name, ds, seed, return_model=True)
    Xte, _, _, idx_te = ds.split("test")
    TSte = ds.split_ts("test") if getattr(model, "use_ts", False) else None
    yte = ds.y_ret[idx_te]
    pred = np.array(res["pred_test"])

    # 逐样本 α + 异动分
    with torch.no_grad():
        xb = torch.from_numpy(Xte).float()
        tb = torch.from_numpy(TSte).float() if TSte is not None else None
        _, alpha = model(xb, tb)
    alpha = alpha.numpy() if alpha is not None else None      # (B,T)
    anom = anomaly_score(Xte, ds.fcols)                       # (B,T)
    if alpha is not None:
        aa_corr = float(np.corrcoef(alpha.ravel(), anom.ravel())[0, 1])
        # 异常日(窗口末日异动 top25%)预测误差 vs 正常
        last_anom = anom[:, -1]
        hi = last_anom > np.quantile(last_anom, 0.75)
        err = np.abs(pred - yte)
        err_hi, err_lo = float(err[hi].mean()), float(err[~hi].mean())
    else:
        aa_corr, err_hi, err_lo = np.nan, np.nan, np.nan

    # IG 特征归因
    ig = integrated_gradients(model, Xte, TSte, steps=ig_steps)   # (B,T,F)
    feat_imp = np.abs(ig).mean(axis=(0, 1))                       # (F,)
    order = np.argsort(feat_imp)[::-1]
    top = [(ds.fcols[j], round(float(feat_imp[j]), 5)) for j in order[:8]]

    r = {"model": model_name, "code": code, "seed": seed,
         "alpha_anomaly_corr": round(aa_corr, 4) if not np.isnan(aa_corr) else None,
         "err_anomaly_hi": round(err_hi, 5) if not np.isnan(err_hi) else None,
         "err_anomaly_lo": round(err_lo, 5) if not np.isnan(err_lo) else None,
         "ic": res["metrics"]["ic"],
         "lag0": round(lagcorr(pred, yte, 0), 4),
         "lagm1": round(lagcorr(pred, yte, -1), 4),
         "echo": lagcorr(pred, yte, -1) > lagcorr(pred, yte, 0) + 0.05,
         "feat_importance": {ds.fcols[j]: float(feat_imp[j]) for j in range(len(ds.fcols))},
         "top_features": top}
    json.dump(r, open(fp, "w", encoding="utf-8"), ensure_ascii=False)
    return r


def main():
    from scipy.stats import spearmanr
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["cnn_cfc_ts_attn", "cnn_cfc_ts_noattn"])
    ap.add_argument("--codes", nargs="+", default=["688981", "300750", "510300", "510050", "510500"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 2024])
    ap.add_argument("--ig-steps", type=int, default=20)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.force:
        for f in OUT.glob("*.json"):
            f.unlink()
    rows = []
    for m in a.models:
        for code in a.codes:
            for seed in a.seeds:
                print(f"诊断 {m} {code} s{seed} ...", flush=True)
                r = diagnose_one(m, code, seed, a.ig_steps)
                rows.append(r)
                print(f"   α-异动corr={r['alpha_anomaly_corr']} IC={r['ic']:+.3f} "
                      f"回声={r['echo']} top={r['top_features'][:3]}", flush=True)
    d = pd.DataFrame([{k: v for k, v in r.items() if k != "feat_importance"} for r in rows])
    d.to_csv(RESULTS_DIR / "attribution_summary.csv", index=False, encoding="utf-8-sig")

    print("\n== A 注意力-异动相关(>0=盯异动, ≈0/负=忽略) ==")
    print(d[["model", "code", "seed", "alpha_anomaly_corr", "err_anomaly_hi", "err_anomaly_lo"]].to_string(index=False))
    print("\n== C 跨seed稳定性(特征重要性 Spearman, 真因子判据) ==")
    stab = []
    for m in a.models:
        for code in a.codes:
            rs = [r for r in rows if r["model"] == m and r["code"] == code]
            if len(rs) < 2:
                continue
            fcols = list(rs[0]["feat_importance"])
            imps = np.array([[r["feat_importance"][f] for f in fcols] for r in rs])
            rhos = [spearmanr(imps[i], imps[j]).correlation for i in range(len(rs)) for j in range(i + 1, len(rs))]
            topk = [set(np.argsort(imps[i])[::-1][:5]) for i in range(len(rs))]
            overlap = np.mean([len(topk[i] & topk[j]) / 5 for i in range(len(rs)) for j in range(i + 1, len(rs))])
            stab.append({"model": m, "code": code, "spearman_mean": round(float(np.mean(rhos)), 3),
                         "top5_overlap": round(float(overlap), 3)})
    sdf = pd.DataFrame(stab)
    print(sdf.to_string(index=False))
    sdf.to_csv(RESULTS_DIR / "attribution_stability.csv", index=False, encoding="utf-8-sig")
    print("\nsaved attribution_summary.csv + attribution_stability.csv + results/attribution/")


if __name__ == "__main__":
    main()