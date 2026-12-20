# -*- coding: utf-8 -*-
"""读取汇总/分析结果, 生成 REPORT.md 第7节(实验结果)的 markdown 内容
-> results/section7.md。人工合并或脚本替换到 REPORT.md。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, ASSETS  # noqa: E402

pd.set_option("display.width", 250)

MODEL_ORDER = ["cnn_lstm_attn", "cnn_cfc_attn", "cnn_cfc_ts_attn",
               "cnn_lstm_noattn", "cnn_cfc_noattn",
               "cnn_cfc_qhead", "cnn_lstm_qhead",
               "lstm_only", "cnn_only", "lgbm", "ridge"]
MODEL_LABEL = {
    "cnn_lstm_attn": "M1 CNN-LSTM-Attn",
    "cnn_cfc_attn": "M2 CNN-CfC-Attn",
    "cnn_cfc_ts_attn": "M2-ts CNN-CfC(Δt)-Attn",
    "cnn_lstm_noattn": "消融: M1去注意力",
    "cnn_cfc_noattn": "消融: M2去注意力",
    "cnn_cfc_qhead": "M3 CNN-CfC-量子头",
    "cnn_lstm_qhead": "M3' CNN-LSTM-量子头",
    "lstm_only": "基线 LSTM",
    "cnn_only": "基线 CNN",
    "lgbm": "基线 LightGBM",
    "ridge": "基线 Ridge",
}


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    runs = pd.read_csv(RESULTS_DIR / "summary_by_run.csv")
    analysis = json.load(open(RESULTS_DIR / "analysis.json", encoding="utf-8"))
    out = []

    # ---------- 7.1 主结果(跨资产) ----------
    out.append("### 7.1 主结果表(测试段, 跨资产)")
    out.append("")
    out.append("*每格 = 该模型在全部资产上的 seed 集成指标均值(集成=同资产多seed预测平均);IC 括号内为重叠修正 t 统计量均值;acc 为方向准确率。*")
    out.append("")
    rows = []
    ens = analysis["ensemble"]
    for m in MODEL_ORDER:
        keys = [k for k in ens if k.startswith(m + "|")]
        if not keys:
            continue
        ics = [ens[k]["ens"]["ic"] for k in keys]
        ts_ = [ens[k]["ens"]["t_overlap_adj"] for k in keys]
        accs = [ens[k]["ens"]["acc"] for k in keys]
        seeds = int(np.mean([ens[k]["n_seeds"] for k in keys]))
        rows.append({"模型": MODEL_LABEL.get(m, m), "资产数": len(keys), "seeds": seeds,
                     "IC均值": f"{np.mean(ics):+.4f}",
                     "IC(t修正)": f"{np.mean(ts_):+.2f}",
                     "dir-acc": f"{np.mean(accs):.3f}",
                     "IC>0资产": f"{sum(1 for i in ics if i > 0)}/{len(ics)}"})
    out.append(md_table(pd.DataFrame(rows)))

    # ---------- 7.2 分资产 ----------
    out.append("")
    out.append("### 7.2 分资产 IC / dir-acc(seed 集成)")
    out.append("")
    codes = list(ASSETS.keys())
    hdr = {"资产": []}
    for m in MODEL_ORDER:
        if any(k.startswith(m + "|") for k in ens):
            hdr[MODEL_LABEL[m] + " IC"] = []
            hdr[MODEL_LABEL[m] + " acc"] = []
    for c in codes:
        hdr["资产"].append(f"{ASSETS[c]['name']}({c})")
        for m in MODEL_ORDER:
            k = f"{m}|{c}"
            if k in ens:
                hdr[MODEL_LABEL[m] + " IC"].append(f"{ens[k]['ens']['ic']:+.3f}")
                hdr[MODEL_LABEL[m] + " acc"].append(f"{ens[k]['ens']['acc']:.3f}")
            elif any(kk.startswith(m + "|") for kk in ens):
                hdr[MODEL_LABEL[m] + " IC"].append("–")
                hdr[MODEL_LABEL[m] + " acc"].append("–")
    out.append(md_table(pd.DataFrame(hdr)))

    # ---------- 7.3-7.5 配对比较 ----------
    def paired_block(title, key, note=""):
        if key not in analysis["paired"]:
            return
        p = analysis["paired"][key]
        out.append("")
        out.append(title)
        if note:
            out.append("")
            out.append(note)
        out.append("")
        df = pd.DataFrame([{
            "配对数": int(p["n_pairs"]),
            "ΔIC均值": f"{p['d_ic_mean']:+.4f}",
            "ΔIC SE": f"{p['d_ic_se']:.4f}" if p["d_ic_se"] == p["d_ic_se"] else "–",
            "t": f"{p['d_ic_t']:+.2f}" if p["d_ic_t"] == p["d_ic_t"] else "–",
            "Δacc": f"{p['d_acc_mean']:+.4f}",
            "IC胜率": f"{p['win_rate_ic']:.2f}",
        }])
        out.append(md_table(df))

    out.append("")
    out.append("### 7.3 关键配对比较(同资产同seed, Δ=前者−后者)")
    paired_block("**M2(CfC) vs M1(LSTM)**", "cnn_cfc_attn_vs_cnn_lstm_attn")
    paired_block("**M2-ts(日历Δt) vs M2(Δt≡1)** —— 结构创新点的受控检验",
                 "cnn_cfc_ts_attn_vs_cnn_cfc_attn")
    paired_block("**M1 vs 去注意力消融**", "cnn_lstm_attn_vs_cnn_lstm_noattn")
    paired_block("**M2 vs 去注意力消融**", "cnn_cfc_attn_vs_cnn_cfc_noattn")
    paired_block("**M3 量子头 vs M2 经典头(CfC)**", "cnn_cfc_qhead_vs_cnn_cfc_attn")
    paired_block("**M3' 量子头 vs M1 经典头(LSTM)**", "cnn_lstm_qhead_vs_cnn_lstm_attn")

    # ---------- 7.6 回测 ----------
    out.append("")
    out.append("### 7.6 回测汇总(测试段; 多空=sign(pred), 纯多=A股T+1现实; 成本10bp/边)")
    out.append("")
    g = runs.groupby("model").agg(
        cum=("bt_cum_ret", "mean"), sharpe=("bt_sharpe", "mean"),
        mdd=("bt_max_dd", "mean"), bh=("bt_bh_cum_ret", "mean"),
        bh_sh=("bt_bh_sharpe", "mean")).reset_index()
    g["模型"] = g["model"].map(lambda m: MODEL_LABEL.get(m, m))
    avail = set(g["model"])
    g = g.set_index("model").loc[[m for m in MODEL_ORDER if m in avail]].reset_index()
    tab = pd.DataFrame({
        "模型": g["模型"],
        "多空累计": g["cum"].map("{:+.1%}".format),
        "多空Sharpe": g["sharpe"].map("{:+.2f}".format),
        "多空MDD": g["mdd"].map("{:.1%}".format),
        "B&H累计": g["bh"].map("{:+.1%}".format),
        "B&H Sharpe": g["bh_sh"].map("{:+.2f}".format),
    })
    out.append(md_table(tab))
    out.append("")
    out.append("*注: 个股多空在 A 股不可直接执行(融券受限), 仅 ETF 有现实意义; 纯多与 open-open 口径见 summary_by_asset.csv 与 figures/。*")

    # ---------- 7.8 分段 ----------
    seg_path = RESULTS_DIR / "segments.csv"
    if seg_path.exists():
        seg = pd.read_csv(seg_path)
        out.append("")
        out.append("### 7.8 分段稳健性(MA60 上/下行市; 年份)")
        out.append("")
        for s in ["regime_up", "regime_down"]:
            sub = seg[seg["segment"] == s].copy()
            if sub.empty:
                continue
            sub["模型"] = sub["model"].map(lambda m: MODEL_LABEL.get(m, m))
            avail_s = set(sub["model"])
            sub = sub.set_index("model").loc[[m for m in MODEL_ORDER if m in avail_s]].reset_index()
            out.append(f"**{s.replace('regime_', '')} 段** (n={int(sub['n'].iloc[0])} 样本/模型)")
            out.append("")
            out.append(md_table(sub[["模型", "ic", "acc"]].rename(
                columns={"ic": "IC", "acc": "dir-acc"})))
            out.append("")

    txt = "\n".join(out)
    (RESULTS_DIR / "section7.md").write_text(txt, encoding="utf-8")
    print(txt[:3000])
    print(f"\n... saved results/section7.md ({len(txt)} chars)")


if __name__ == "__main__":
    main()
