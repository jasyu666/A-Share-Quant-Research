# -*- coding: utf-8 -*-
"""Phase E 窗口扫描分析: IC/训练时间/近期注意力占比 vs 窗口。
检验: 甜区(IC峰值窗口)、开销(时间随窗口)、稀释(近期注意力占比随窗口下降?)。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, ASSETS  # noqa: E402

SWEEP_DIR = RESULTS_DIR / "runs_sweep"


def load():
    return [json.load(open(p, encoding="utf-8")) for p in sorted(SWEEP_DIR.glob("*.json"))]


def main():
    runs = load()
    if not runs:
        print("no sweep runs")
        return
    out = {"by_model_window": {}, "dilution": {}, "optimal": {}}
    models = sorted({r["model"] for r in runs})
    windows = sorted({r["window"] for r in runs})

    for m in models:
        mr = [r for r in runs if r["model"] == m]
        agg = {}
        for w in windows:
            wr = [r for r in mr if r["window"] == w]
            if not wr:
                continue
            agg[w] = {"ic": float(np.mean([r["ic"] for r in wr])),
                      "ic_std": float(np.std([r["ic"] for r in wr])),
                      "time": float(np.mean([r["train_time_s"] for r in wr])),
                      "recent5": float(np.mean([r["recent5_attn"] for r in wr if r["recent5_attn"] is not None])),
                      "n": len(wr)}
        out["by_model_window"][m] = agg
        opt_w = max(agg, key=lambda w: agg[w]["ic"])
        out["optimal"][m] = opt_w
        # 稀释检验: window 与 recent5 的相关(负=支持稀释)
        ws = np.array([w for w in agg]); rc = np.array([agg[w]["recent5"] for w in agg])
        if len(ws) > 2 and rc.std() > 1e-6:
            rho, pval = stats.spearmanr(ws, rc)
            out["dilution"][m] = {"spearman_window_recent5": float(rho), "p": float(pval)}

    print("== IC / 训练时间 / 近期5天注意力占比 vs 窗口 ==")
    for m in models:
        print(f"\n{m}  (IC最优窗口={out['optimal'][m]})")
        print(f"  {'窗口':>5} {'IC':>8} {'±std':>7} {'时间s':>7} {'近期5占比':>9}")
        for w, v in out["by_model_window"][m].items():
            print(f"  {w:>5} {v['ic']:>+8.4f} {v['ic_std']:>7.4f} {v['time']:>7.1f} {v['recent5']:>9.3f}")
        if m in out["dilution"]:
            d = out["dilution"][m]
            print(f"  稀释检验: window~recent5 Spearman={d['spearman_window_recent5']:+.3f} "
                  f"(p={d['p']:.3f}) {'→支持稀释' if d['spearman_window_recent5'] < -0.5 else ''}")

    # 分资产 IC vs 窗口
    print("\n== 分资产 IC vs 窗口 ==")
    for code in sorted({r["code"] for r in runs}):
        name = ASSETS.get(code, {}).get("name", code)
        line = f"  {name}({code}): "
        for m in models:
            wr = defaultdict(list)
            for r in runs:
                if r["code"] == code and r["model"] == m:
                    wr[r["window"]].append(r["ic"])
            best = max(wr, key=lambda w: np.mean(wr[w])) if wr else None
            line += f"{m.split('_')[1]}最优W{best} "
        print(line)

    json.dump(out, open(RESULTS_DIR / "sweep_analysis.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved results/sweep_analysis.json")


if __name__ == "__main__":
    main()
