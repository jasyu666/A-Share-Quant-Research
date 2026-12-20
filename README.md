# 连续时间归纳偏置在金融低信噪比时序预测中的价值与边界

### ——基于 CNN-液态网络(CfC)-注意力架构的 A 股与 ETF 实证研究

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Assets" src="https://img.shields.io/badge/assets-6%20stocks%20%2B%205%20ETFs-2ea44f">
  <img alt="Runs" src="https://img.shields.io/badge/training%20runs-231-informational">
  <img alt="Status" src="https://img.shields.io/badge/status-research%20%2F%20study-orange">
</p>

---

## 项目简介

金融日频时序预测具有**低信噪比、非平稳、尾部风险不对称**等特征，对模型的归纳偏置提出特殊要求。**液态神经网络**（Liquid Neural Network）源于连续时间递归网络，隐状态由常微分方程定义、时间常数随输入动态变化，原生支持不规则采样；其闭式解版本 **CfC**（Closed-form Continuous-time Neural Network）在保持表达力的同时免去了 ODE 数值积分的开销——原论文将金融时序列为推荐应用领域，但**未提供金融实证**。

本项目在 11 个 A 股个股与 ETF 的日频数据上，以"**CNN → 序列层 → 注意力 → MLP 头**"为统一骨架，**只替换序列层**（LSTM ↔ CfC），系统检验连续时间归纳偏置在金融低信噪比时序中的价值与边界：

- **主对比**：M1（CNN-LSTM-Attention）vs M2（CNN-CfC-Attention），同构、同数据、同协议
- **结构创新**：M2-ts **日历感知变体**——A 股交易日间隔天然不规则（周末 Δt=3、长假 Δt=9），LSTM 对此不敏感，而 CfC 的连续时间门控可以直接吸收真实 Δt
- **消融与扩展**：注意力 2×2 消融、4 比特变分量子电路（VQC）头、板块池化、外生因子、异频双流融合、窗口选择、尾部风险、执行现实化、2D 前端……
- **共 231 次训练 run**，所有正结果与负结果（证伪）均如实保留

### 核心发现（TL;DR）

- **CfC 显著优于 LSTM**：同资产同 seed 的 33 组配对检验，**M2 − M1 = ΔIC +0.0213 ± 0.0077（t = 2.77，IC 胜率 70%，p≈0.009）**；日历感知 M2-ts − M1 = ΔIC +0.0252 ± 0.0100（t = 2.53，胜率 70%，p≈0.017）。
- **日历感知 Δt 方向为正但未达显著**：M2-ts − M2 = ΔIC +0.0039 ± 0.0052（t = 0.74，胜率 52%）——11 资产 × 3 seed 的检验功效不足以检出 ~0.004 量级的效应；但 M2-ts 拿到了**全表最高的平均集成 IC（+0.0279）**。
- **注意力机制收益不对称**："助 CfC、损 LSTM"。LSTM 去掉注意力 IC 反而 +0.041（t = 1.81，胜率 73%）；CfC 去掉注意力 −0.021（t = −0.78）。而且**去注意力后 2D 模型会发生"动量回声"坍缩**——注意力同时起到了防回声的正则化作用。
- **量子 VQC 头的作用相反**："助 LSTM、损 CfC"。M3'（LSTM+VQC 头）− M1 = ΔIC +0.0376（t = 2.41，胜率 82%），回测 Sharpe +0.41 为全场唯一正均值；M3（CfC+VQC 头）− M2 = −0.0241（t = −1.82）。
- **信号结构**：信号富集于宽基 / 行业 ETF 与高波动个股（中芯国际 IC +0.11 ~ +0.14，上证50ETF M2-ts +0.104）；贵州茅台、平安银行、黄金 ETF 全模型无信号。**CfC 系在下行市优势扩大**（M2 IC +0.0228 vs M1 −0.0193）。
- **IC ≠ 可交易**：日频 IC 在 10bp 成本、sign 全仓、每日换手之下大多无法盈利；降换手（滞回阈值 / 持续性规则）是多数模型的生死线。
- **证伪同样是一等公民**：外生数值因子零贡献、异频双流融合 M4 显著更差（t = −2.87）、MA5 分类目标是动量假象、滚动重训更差、2D 前端线整套关闭。
- **数据勘误**：发现东财加性前复权导致茅台 2015–2016 年 369 行负价格并污染训练标签，已披露并改用新浪乘性复权源。

> 本仓库只包含**研究源码（`models/src/`）、README 与 README 引用的图**；原始数据与 231 次 run 的原始输出未随仓库分发。

---

## 仓库结构

```text
.
├── README.md
├── figures/                      # README 引用的 7 张图
└── models/
    └── src/                      # 研究源码（81 个 Python 文件）
        ├── cfc.py                # CfC 液态神经元（按论文公式自实现）
        ├── models.py             # M1 / M2 / M2-ts / 基线 / 消融，统一 (B,T,F)->(B,) 接口
        ├── quantum.py            # 4 比特变分量子电路头（经典态矢量模拟，≡ PennyLane）
        ├── m4.py / train_m4.py   # M4 异频双流连续时间融合架构
        ├── features.py           # 36 维后视特征 + 前瞻目标
        ├── dataset.py            # 滑窗样本 + walk-forward 划分 + embargo + 训练段标准化
        ├── train.py              # 训练循环（固定预算 + warmup + cosine + SWA）
        ├── metrics.py            # RMSE / MAE / Acc / IC / RankIC / AUC + 向量化回测
        ├── run_thesis.py         # 窗口 36 主实验训练（11 资产 × 3 seed）
        ├── backtest_thesis.py    # 主实验回测汇总
        ├── ic_comparison.py      # IC 对比
        ├── baseline_strategies.py # 规则策略基线同口径对比
        ├── experiments_2d.py / run_2d.py / analyze_2d*.py   # 2D 前端消融线
        ├── tau_sweep*.py / backtest_turnover.py / backtest_vwap.py  # 阈值 / 降换手 / VWAP
        ├── diagnose_attribution.py  # 积分梯度归因与稳定性诊断
        └── test_cfc_equivalence.py / test_quantum.py        # 正确性验证
```

---

## 一、研究设计

### 1.1 标的与数据

- **个股（6）**：600519 贵州茅台（消费）、300750 宁德时代（新能源）、000001 平安银行（银行）、600276 恒瑞医药（医药）、688981 中芯国际（半导体）、300059 东方财富（券商）
- **ETF（5）**：510300 沪深300ETF、510050 上证50ETF、510500 中证500ETF、588000 科创50ETF、518880 黄金ETF
- **数据**：akshare 东方财富源前复权日线，2015-01 ~ 2026-11-05

> ⚠️ **已知数据缺陷**：东财前复权为**加性复权**，600519 在 2015–2016 年有 369 行收盘价为负，会使对数收益符号翻转、污染训练标签。项目在用数据自带 `pct_chg` 交叉核验时识别出该问题，研究侧已改用新浪乘性复权源；本 README 中的结果未用修复后数据重训。

### 1.2 模型

| 模型 | 结构 |
|---|---|
| **M1** CNN-LSTM-Attn | Conv1D 局部形态提取 → LSTM → 加性时间注意力池化 → MLP 预测头（约 49.5k 参数） |
| **M2** CNN-CfC-Attn | 同构骨架，以 CfC 替换 LSTM（约 65.8k 参数） |
| **M2-ts** CNN-CfC(Δt)-Attn | M2 + 日历感知时间步长：真实交易日间隔 Δt 进入 CfC 的时间常数门控 |
| **M3 / M3'** | 4 比特变分量子电路（VQC）替换预测头（CfC / LSTM 两版；经典态矢量模拟，非真机） |
| **基线** | 纯 LSTM、纯 CNN、LightGBM、Ridge |
| **消融** | M1 / M2 去注意力 |

![模型架构](figures/architecture.png)

*图 1 · 模型架构与对比设计*

**代表配置（当前最优）**：1D CNN-CfC-ts-Attn（CNN 前端 [32, 64] 核 3 → CfC-ts hidden 64 → additive 注意力 → MLP 32→1）；窗口 36；36 维后视特征；固定 60 epoch + warmup 5 + cosine 退火 + SWA（末 10 epoch 权重平均），AdamW lr 5e-4，Huber δ=1。

**关键协议（防前视偏差）**

- 特征全部后视；目标 `y_ret[t] = ln(c[t+1]/c[t])`，T+1 现实目标 `y_ret_oo[t] = ln(o[t+2]/o[t+1])`
- walk-forward 70/15/15 时序划分，段间 **embargo** = 窗口 + 预测期 + 2
- 特征与目标标准化仅用训练段统计量，评估时还原到原始收益单位
- 多 seed（42 / 7 / 2024）报均值 ± std；显著性用**同资产同 seed 配对检验** + 移动块自助 95% CI（block=30）+ 重叠修正 t（n_eff = n/30）
- 回测三口径：cc（收盘-收盘，理想对照）/ oo（次日开盘，A 股 T+1 现实口径）/ vwap（次日 VWAP）；单边 10bp 成本
- 全部 231 次 run 落盘可追溯；CfC 自实现与官方 `ncps` 库**逐位一致**（最大偏差 0），VQC 与 PennyLane 交叉验证误差 1.4e-7

---

## 二、主要结果

### 2.1 模型预测对比（窗口 36，11 资产）

*每格 = 该模型在全部资产上的 seed 集成指标均值（集成 = 同资产多 seed 预测平均）；测试段 2024-06 ~ 2026-11。*

| 模型 | seeds | 集成 IC 均值 | 方向准确率 | IC>0 资产 | 多空 Sharpe 均值 |
|---|---:|---:|---:|---:|---:|
| M1 CNN-LSTM-Attn | 3 | −0.0042 | 0.493 | 5/11 | −0.05 |
| **M2 CNN-CfC-Attn** | 3 | **+0.0188** | 0.504 | **7/11** | −0.13 |
| **M2-ts CNN-CfC(Δt)-Attn** | 3 | **+0.0279** | 0.497 | 6/11 | −0.03 |
| 消融：M1 去注意力 | 1 | +0.0220 | **0.518** | 7/11 | −0.18 |
| 消融：M2 去注意力 | 1 | +0.0093 | 0.500 | 4/11 | −0.75 |
| M3 CNN-CfC-量子头 | 1 | −0.0032 | 0.494 | 6/11 | −0.33 |
| M3' CNN-LSTM-量子头 | 1 | +0.0248 | 0.503 | 7/11 | **+0.41** |
| 基线：纯 LSTM | 3 | +0.0191 | 0.502 | 6/11 | −0.26 |
| 基线：纯 CNN | 3 | +0.0180 | 0.498 | 7/11 | +0.29 |
| 基线：LightGBM | 1 | −0.0056 | 0.486 | 8/11 | −0.30 |
| 基线：Ridge | 1 | +0.0143 | 0.509 | 7/11 | −0.02 |

![模型 IC 对比](figures/ic_models.png)

*图 2 · 各模型 IC 对比（窗口 36，11 资产 × 3 seed 口径）*

### 2.2 核心发现一：CfC 显著优于 LSTM

**同资产同 seed 配对检验（n = 33）**

| 对比 | ΔIC | t | IC 胜率 | 结论 |
|---|---:|---:|---:|---|
| **M2 − M1** | **+0.0213 ± 0.0077** | **+2.77** | 70% | 显著（p≈0.009） |
| **M2-ts − M1** | **+0.0252 ± 0.0100** | **+2.53** | 70% | 显著（p≈0.017） |
| M2-ts − M2 | +0.0039 ± 0.0052 | +0.74 | 52% | 方向为正，不显著 |
| 纯 LSTM − M1 | +0.0292 ± 0.0108 | +2.70 | 70% | M1 组合反而受损 |
| 纯 CNN − M1 | +0.0214 ± 0.0060 | +3.56 | 70% | 同上 |
| M3'（LSTM+VQC 头）− M1 | +0.0376 ± 0.0156 | +2.41 | 82% | 显著；Sharpe +0.41 |
| M3（CfC+VQC 头）− M2 | −0.0241 ± 0.0133 | −1.82 | 27% | 有害 |

> 统计诚实性说明：单资产测试段约 350 个样本，经重叠修正后 n_eff ≈ 12，任何单资产 IC 均不显著；显著性证据来自**跨资产配对检验（n = 33）**与集成自助 CI。

连续时间动态在高波动状态的优势更明显——按 MA60 划分市场状态：

| 市场状态 | M1 CNN-LSTM-Attn | M2 CNN-CfC-Attn | M2-ts CNN-CfC(Δt) |
|---|---:|---:|---:|
| 上行段 IC（n=5121） | +0.0119 | +0.0105 | +0.0171 |
| **下行段 IC（n=4830）** | **−0.0193** | **+0.0228** | **+0.0245** |

### 2.3 核心发现二：日历感知 Δt（M2-ts）

A 股交易日间隔不规则（周末 Δt=3、长假 Δt=9）。M2-ts 把真实间隔喂进 CfC 的时间常数门控后：

- 平均集成 IC **+0.0279**，为全部 11 个模型最高；相对 M2 的增益 **+0.0039（t = 0.74，胜率 52%）方向为正但未达显著**，相对 M1 的增益 **+0.0252（t = 2.53）显著**
- 机制解释：非交易日期间可能有行情信息释出，真实 Δt 让连续时间门控"感知"到这段间隔；LSTM 没有这个参数控制

### 2.4 核心发现三：注意力收益的不对称性

| 家族 | 有注意力 IC | 去注意力 IC | 配对差 | 解读 |
|---|---:|---:|---:|---|
| LSTM | −0.0042 | +0.0220 | 去注意力 **+0.041**（t=1.81，胜率 73%） | 注意力在 LSTM 上有害 |
| CfC | +0.0254 | +0.0149 | 去注意力 −0.021（t=−0.78，胜率 45%） | 注意力在 CfC 上有益（不显著） |

![注意力 2x2 消融](figures/attention_2x2.png)

*图 3 · 注意力 × 序列层的 2×2 消融*

- M1 被自身组件（纯 LSTM t=2.70、纯 CNN t=3.56）显著击败，而去注意力的 M1 骨架反而最好（acc 0.518 全场最高）——低信噪比日频数据下，"CNN+LSTM+注意力"的标准组合存在**容量过剩**。
- CfC 隐状态因连续时间记忆而沿序列分布，软加权（注意力）有信息增益；LSTM 末端集中型隐状态让注意力成为冗余参数。
- **经验规律**："注意力是否有用取决于序列层的记忆分布形态"；去掉注意力后 2D 模型出现"动量回声"坍缩——注意力还能**防动量回声**。

### 2.5 核心发现四：量子 VQC 头的条件性价值（M3）

4 比特 VQC 头（281 参数，⟨Z⟩ 有界观测）是一个**强瓶颈正则化器**：

| 对比 | ΔIC | t | 胜率 | 回测 Sharpe |
|---|---:|---:|---:|---:|
| M3'（LSTM+VQC 头）− M1 | **+0.0376 ± 0.0156** | **+2.41** | 82% | **+0.41（全场唯一正均值）** |
| M3（CfC+VQC 头）− M2 | −0.0241 ± 0.0133 | −1.82 | 27% | −0.33 |

它拯救了过拟合的 LSTM+注意力组合（IC 显著提升、回测 Sharpe 全场第一），却损害了表征本已紧凑的 CfC——与 2.4 的注意力发现共同指向同一条主线：**低信噪比下的容量-正则化权衡**。结论限定为"VQC 作为参数高效正则化头"，未在真机运行。

### 2.6 分资产结构：信号在哪里

- **信号富集**：宽基 / 行业 ETF 与高波动个股——中芯国际 M1 +0.137 / M2 +0.113 / M2-ts +0.108；东方财富 M2 +0.095；上证50ETF M2 +0.095、M2-ts +0.104；科创50ETF M2-ts +0.098；中证500ETF M2-ts +0.087
- **全模型失败资产**：贵州茅台（约 −0.06，低波动白马）、平安银行、黄金 ETF（外生宏观驱动，量价特征失效）
- **注意力可解释性**：M2 在东方财富上的注意力集中于最近 0~8 个交易日（当日权重 ~0.095 峰值）——主要依据最近一周多的形态预测次日
- **归因诊断**（积分梯度 + 逐样本 α + 稳定性）：驱动因子是**量 / 换手 / 波动**（信息到达 / 注意力 / 波动率风险），而不是纯动量；注意力对异动日的关注度很低（与异动的相关性仅 0.09）

### 2.7 从 IC 到可交易性：回测

**主回测（测试段，多空 sign 全仓，cc 口径，10bp/边）**

| 模型 | 累计收益 | Sharpe | 最大回撤 |
|---|---:|---:|---:|
| M3' LSTM-量子头 | **+9.4%** | **+0.41** | −24.0% |
| 基线 CNN | +6.8% | +0.29 | −28.5% |
| M2-ts CfC(Δt) | −2.8% | −0.03 | −29.2% |
| M1 CNN-LSTM-Attn | −2.3% | −0.05 | −30.8% |
| M2 CNN-CfC-Attn | −6.1% | −0.13 | −29.3% |
| 买入持有（对照） | −3.0% | +0.08 | — |

**执行现实化（测试窗，oo 口径：信号 t 收盘 → t+1 开盘成交，10bp/边）**

| 模型 / 执行规则 | 累计收益 | Sharpe | 最大回撤 | 调仓次数/资产 |
|---|---:|---:|---:|---:|
| 买入持有（对照） | +3.23% | 0.22 | −19.7% | 1.0 |
| 纯 LSTM 纯多滞回 (0.8, 0.5) | +1.65% | 0.27 | −4.5% | 20.2 |
| M2-ts CfC(Δt) 纯多滞回 | +1.39% | 0.28 | −2.9% | 10.7 |
| M1 CNN-LSTM-Attn 纯多滞回 | +1.37% | 0.30 | −3.2% | 5.8 |
| M2 CNN-CfC-Attn 纯多滞回 | +0.87% | 0.18 | −3.4% | 9.0 |
| M2 多空 sign（理想上限对照） | −3.53% | −0.23 | −11.7% | 24.4 |

![测试窗等权组合净值对比](figures/nav_models.png)

*图 4 · 测试窗（2025-05 ~ 2026-11）等权组合净值与回撤对比*

**诚实结论**：日频 IC（0.01~0.14）在 sign 全仓、每日换手 + 10bp 成本下大多无法覆盖成本。把"预测为正就买卖"改成**滞回阈值**（进场 0.8 / 离场 0.5，因果分位）后，换手从 ~0.15 降到 0.03~0.06，M2 / M2-ts 扣费收益由负转正；CfC 系回撤控制突出（−2.9% ~ −3.4%，约为买入持有的 1/6）。但收益端仍跑不过简单规则策略——**深度模型当前是回撤控制与研究工具，不是收益引擎**。

---

## 三、迭代与证伪记录

| 阶段 | 尝试 | 结果 | 决策 |
|---|---|---|---|
| Phase 1 / J | M1 vs M2 同构对比（只换序列层） | ΔIC +0.021，t 2.77，胜率 70% | **主线切 CfC** |
| 主线二 | M2-ts 日历感知 Δt | 全表最高平均 IC；相对 M2 不显著 | **当前最优配置核心** |
| Phase A | 板块池化 + 行业联动（25 股 6 板块） | CfC 优势更稳（M2-ts vs M1 t=3.06, n=75）；医药板块 IC≈0.10（单股 0.02） | 保留 |
| Phase B | 非市场数值因子（GPR / SOX / 碳酸锂 / 国债 / CPI） | 日频零贡献 | **证伪存档** |
| Phase C | M4 异频双流连续时间融合 | 双流显著劣于最优单流（t=−2.87） | **证伪** |
| Phase D/E/F | 窗口扫描 + 长期摘要特征 + 尾部风险 | 甜区 W36–60；长窗口有益（t=+3.23）；**平均 IC 对崩盘盲视** | 窗口 36 |
| Phase G/H/I | 降换手阈值 + VWAP 口径 + 阈值精修 | 滞回使扣费收益由负转正，换手 0.15→0.03~0.06 | 纯多 0.8/0.5 全局阈值 |
| Phase K–K4 | 分类体系消融（投资分组 vs 证监会国标）+ 分组阈值 | 分组阈值过拟合 | 回到全局阈值 |
| Phase L | 滚动 / 扩张季度重训 | 均劣于固定切分 | **证伪** |
| Phase M/N/H7 | 2D 前端 vs 1D → 2D+1D 融合 → 展平进序列层 | 2D 负且成本高 5–11×；融合≈1D（同源冗余）；展平后去注意力即动量回声坍缩 | **2D 线关闭**（2D 表示冗余） |
| — | MA5 方向分类目标 | 高准确率是动量假象，跑输动量基线 | **证伪** |
| 数据 | 东财加性复权 → 新浪乘性复权 | 茅台 369 行负价污染标签 | 换源，遗留修复 |

![窗口扫描](figures/window_sweep.png)

*图 5 · 窗口长度扫描（Phase E）：IC 甜区、训练开销与注意力稀释*

![2D vs 1D](figures/2d_vs_1d.png)

*图 6 · 2D 前端 vs 1D（Phase M / H3）*

![降换手阈值](figures/turnover_threshold.png)

*图 7 · 降换手阈值扫描（Phase G）*

### 沉淀的五条规律

1. **CfC > LSTM**：连续时间门控适配金融时序（33 组配对显著）。
2. **注意力助 CfC、损 LSTM**（容量-正则化权衡），且注意力能防"动量回声"。
3. **2D 表示冗余**：问题不在融合方式，而在 2D 表示本身。
4. **驱动因子是量 / 换手 / 波动**，不是纯动量。
5. **日频反转主导**：动量延续信号反预测。

---

## 四、局限与后续

- **单次 walk-forward 划分**（非滚动重训）；滚动重训实验被证伪（均劣于固定切分）
- **测试段 IC 的统计功效有限**：单资产不显著；M2-ts 的 ~0.004 增益需更大资产池验证
- **日频数据信息量有限**：模型对分钟级 L2 微观结构（订单流不平衡、大单净额）的迁移未验证——连续时间模型在日内不规则事件流上可能更有价值
- **量子头为经典模拟**（4 比特），非真机；NISQ 真机需考虑噪声与 shot 数
- **数据复权缺陷尚未重训核验**：已披露并换源，遗留修复
- 回测未建模冲击成本，个股多空受融券限制仅作理想对照

---

## 五、复现

源码位于 `models/src/`，依赖**完整实验数据目录**（约 230 MB 的 `data/`、`results/` 与全部图表未随仓库分发）。代码以 `models/` 为根目录（`config.py` 中 `ROOT = parents[1]`），将数据放回 `models/data/`、结果写到 `models/results/` 即可：

```bash
python models/src/data_fetch.py      # 拉取 11 资产日线数据
python models/src/dataset.py         # 构建数据集自检
python models/src/run_experiments.py --models cnn_lstm_attn cnn_cfc_attn
python models/src/aggregate.py       # 汇总 runs -> CSV
python models/src/figures.py         # 出图
```

核心验证：

```bash
python models/src/test_cfc_equivalence.py   # CfC 自实现 vs 官方 ncps 逐位对比
python models/src/test_quantum.py           # VQC vs PennyLane 交叉验证
```

依赖：Python 3.12、PyTorch（CPU）、numpy、pandas、matplotlib、scikit-learn、lightgbm（基线）。

---

## 六、参考文献

- Hasani, R., Lechner, M., Amini, A., Liebenwein, L., Ray, A., Tschaikowski, M., Tresp, V., Rus, D. *Liquid Time-constant Networks*. AAAI 2021. arXiv:2006.04439
- Hasani, R., Lechner, M., Amini, A., Rus, D., Grosu, R. *Closed-form Continuous-time Neural Networks*. Nature Machine Intelligence, 2022. arXiv:2106.13898

---

## English Summary

This repository hosts the source code of an empirical study on **whether continuous-time inductive bias helps in low signal-to-noise financial forecasting**. Using a unified CNN → sequence layer → attention → MLP backbone, we replace only the sequence layer — LSTM vs. Closed-form Continuous-time Neural Network (CfC) — and compare them on daily data of 11 China A-share stocks and ETFs under a strict leakage-free protocol (walk-forward 70/15/15 split with embargo, train-only normalization, multi-seed paired tests, 10 bp costs, T+1 open execution). We also propose a **calendar-aware CfC variant (M2-ts)** that feeds real trading-day gaps (Δt) into the CfC time-constant gate, and run ablations and extensions on attention, a 4-qubit VQC head, sector pooling, exogenous factors, multi-rate fusion, window selection, tail risk, execution rules and a 2D front-end.

**Highlights**: (1) CNN-CfC-Attn significantly outperforms its LSTM counterpart (33 paired tests: ΔIC = +0.0213, t = 2.77, 70% win rate); (2) calendar-aware Δt is directionally positive but not significant; (3) attention helps CfC yet hurts LSTM, and prevents "momentum-echo" collapse; (4) the VQC head shows the opposite asymmetry (helps LSTM, hurts CfC); (5) predictions are rich in broad-based ETFs and high-volatility stocks, and CfC's advantage widens in down markets; (6) daily IC rarely survives 10 bp transaction costs — turnover-reduction rules are essential. All results, including falsified hypotheses, are reported as-is.

---

## 免责声明 / Disclaimer

本项目仅用于学习与研究，不构成任何投资建议。市场有风险，历史回测不代表未来表现。

This project is for research and educational purposes only and does not constitute investment advice.