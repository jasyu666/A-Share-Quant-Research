# -*- coding: utf-8 -*-
"""2D 模型线实验套件(统一注册/运行/分析)。

把分散的 2D 实验(H3 / noattn / 2×2 / 融合 / 展平)收口到一个编排层。
**模型定义仍在 models.py(共享框架),训练逻辑仍在 train.py / run_2d.py;本文件不重复实现,
只做实验注册 + 调度运行 + 调度分析 + 状态文档。**

用法:
  python experiments_2d.py --list                 # 列出所有实验 + 状态 + 结论
  python experiments_2d.py --run H3 --seeds 42 7  # 跑某实验(调 run_2d/run_thesis)
  python experiments_2d.py --run all --seeds 42   # 跑全部
  python experiments_2d.py --analyze flatten      # 跑某分析
  python experiments_2d.py --analyze all          # 跑全部分析

实验结论详见 REPORT §21/§22 与 2D模型训练路线.md。
"""
import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
PY = sys.executable

# 实验注册表:models / runner / analyze / 报告位置 / 状态结论
EXPERIMENTS = {
    "H3": {
        "desc": "2D vs 1D 前端消融(只换前端 Conv1D→Conv2D, 序列层/注意力/头不变)",
        "models": ["cnn2d_cfc_ts_attn", "cnn2d_lstm_attn"],
        "runner": "run_2d.py", "analyze": "analyze_2d.py",
        "report": "REPORT §21", "status": "完成",
        "verdict": "负结果:ΔIC(2D−1D)CfC−0.0057/LSTM−0.0051(n.s.),成本5-11×;资产分化 ETF+0.027/高波动股−0.075",
    },
    "noattn": {
        "desc": "2D 去注意力 vs 带注意力(只开关注意力)",
        "models": ["cnn2d_cfc_ts_noattn", "cnn2d_lstm_noattn"],
        "runner": "run_2d.py", "analyze": "analyze_2d_noattn.py",
        "report": "REPORT §22", "status": "完成",
        "verdict": "2D去注意力ΔIC CfC+0.0167/LSTM+0.0320;但2D-noattn有动量回声退化(510050 lag−1≫lag0)",
    },
    "2x2": {
        "desc": "注意力×前端 2×2(前端{1D,2D}×注意力{有,无}×{CfC,LSTM}, 双seed)",
        "models": ["cnn_cfc_ts_noattn", "cnn_lstm_noattn"],  # 1D-noattn 走 run_thesis; 2D-noattn 见 noattn
        "runner": "run_thesis.py", "analyze": "analyze_attention_2x2.py",
        "report": "REPORT §22", "status": "完成",
        "verdict": "复现Phase1不对称:1D LSTM去注意力+0.0464(p0.006显著),1D CfC去−0.0035(n.s.);最佳LSTM=1D-noattn,CfC=2D-noattn",
    },
    "fusion": {
        "desc": "2D特征图+1D原始 拼接→CfC(1D保真旁路修2D池化稀释)",
        "models": ["cnn2d1d_cfc_ts_attn"],
        "runner": "run_2d.py", "analyze": "analyze_fusion.py",
        "report": "2D模型训练路线.md §4.4", "status": "完成(seed42)",
        "verdict": "融合≈1D(ΔIC+0.0007),>纯2D(+0.0163);高波动股没修好(−0.031);2D分支无净增益(同源冗余)",
    },
    "flatten": {
        "desc": "单层16核+逐时间步展平576维→CfC(不平均池化, 检验'稀释vs表示冗余')",
        "models": ["cnn2d_flatten16_cfc_ts_attn"],
        "runner": "run_2d.py", "analyze": "analyze_flatten.py",
        "report": "2D模型训练路线.md §4.5", "status": "完成(seed42)",
        "verdict": "展平≈2D平均(ΔIC−0.0013),仍<1D(ΔIC−0.0169);高波动股−0.0505;无回声。去池化没救回→稀释非主因,2D表示本身冗余。2D线关闭",
    },
    "flatten_noattn": {
        "desc": "展平576维 + 去注意力(给2D最佳shot, 排除注意力拖累)",
        "models": ["cnn2d_flatten16_cfc_ts_noattn"],
        "runner": "run_2d.py", "analyze": "analyze_flatten.py",
        "report": "2D模型训练路线.md §4.5", "status": "完成(seed42)",
        "verdict": "IC+0.0306看似>1D(+0.0071)但是动量回声假象(lag−1≫lag0,acc~50%,收益−0.104)。2D+去注意力→回声坍缩(平均/展平皆然),注意力反防回声。2D表示本身冗余铁证,线关闭",
    },
}


def list_experiments():
    print("== 2D 模型线实验套件 ==")
    for name, e in EXPERIMENTS.items():
        print(f"\n[{name}] {e['desc']}")
        print(f"  模型: {', '.join(e['models'])}")
        print(f"  runner={e['runner']}  analyze={e['analyze']}  报告={e['report']}")
        print(f"  状态: {e['status']}")
        print(f"  结论: {e['verdict']}")


def run_experiment(name, seeds, force=False):
    e = EXPERIMENTS[name]
    cmd = [PY, str(SRC / e["runner"]), "--models", *e["models"],
           "--seeds", *[str(s) for s in seeds]]
    if force:
        cmd.append("--force")
    print(f">>> 运行 [{name}]: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=False)


def analyze_experiment(name):
    e = EXPERIMENTS[name]
    print(f">>> 分析 [{name}]: {e['analyze']}", flush=True)
    subprocess.run([PY, str(SRC / e["analyze"])], check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", help="实验名 或 all")
    ap.add_argument("--analyze", help="实验名 或 all")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.list or (not a.run and not a.analyze):
        list_experiments()
    if a.run:
        names = list(EXPERIMENTS) if a.run == "all" else [a.run]
        for n in names:
            run_experiment(n, a.seeds, a.force)
    if a.analyze:
        names = list(EXPERIMENTS) if a.analyze == "all" else [a.analyze]
        for n in names:
            analyze_experiment(n)


if __name__ == "__main__":
    main()