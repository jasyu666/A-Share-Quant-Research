# -*- coding: utf-8 -*-
"""全局配置: 标的、路径、实验超参数。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # experiment/
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_POOL = DATA_DIR / "raw_pool"      # Phase A 池化数据(新浪源, 与Phase-1东财源隔离)
PROC_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
LOG_DIR = RESULTS_DIR / "logs"          # 运行日志归档
FIG_DIR = ROOT / "figures"
# 图按阶段分类子目录(画图脚本写入 FIG_DIR/<cat>/; 此处统一创建)
FIG_CATS = ("01_phase1", "02_model", "03_pool", "04_window", "05_csrc")
for _d in (RAW_DIR, RAW_POOL, PROC_DIR, RESULTS_DIR, LOG_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)
for _c in FIG_CATS:
    (FIG_DIR / _c).mkdir(parents=True, exist_ok=True)

# ---------------- 数据范围 ----------------
START_DATE = "20150101"
END_DATE = None  # None = 至今

# 个股: 覆盖不同板块(代码 -> 元信息)
STOCKS = {
    "600519": {"name": "贵州茅台", "sector": "消费/白酒",     "list_year": 2001},
    "300750": {"name": "宁德时代", "sector": "新能源/电池",   "list_year": 2018},
    "000001": {"name": "平安银行", "sector": "金融/银行",     "list_year": 1991},
    "600276": {"name": "恒瑞医药", "sector": "医药",          "list_year": 2000},
    "688981": {"name": "中芯国际", "sector": "科技/半导体",   "list_year": 2020},
    "300059": {"name": "东方财富", "sector": "券商/互联网金融", "list_year": 2010},
}

# ETF: 宽基 + 行业 + 商品
ETFS = {
    "510300": {"name": "沪深300ETF", "sector": "宽基/大盘",   "list_year": 2012},
    "510050": {"name": "上证50ETF",  "sector": "宽基/大盘",   "list_year": 2005},
    "510500": {"name": "中证500ETF", "sector": "宽基/中盘",   "list_year": 2013},
    "588000": {"name": "科创50ETF",  "sector": "科技宽基",    "list_year": 2020},
    "518880": {"name": "黄金ETF",    "sector": "商品/黄金",   "list_year": 2013},
}

ASSETS = {}
for _code, _m in STOCKS.items():
    ASSETS[_code] = {**_m, "type": "stock"}
for _code, _m in ETFS.items():
    ASSETS[_code] = {**_m, "type": "etf"}

# ================= Phase A: 板块池化股票池 =================
# 按投资板块分组(非严格证监会分类), 每板块4-5只, 共享一个池化模型;
# board = 东财行业板块名(用于联动特征: 板块指数)。含原 Phase-1 锚定股。
SECTOR_UNIVERSE = {
    "白酒": {
        "board": "酿酒行业", "sw": "801120",   # 申万一级: 食品饮料
        "stocks": {"600519": "贵州茅台", "000858": "五粮液",
                   "000568": "泸州老窖", "600809": "山西汾酒"},
    },
    "新能源": {
        "board": "电池", "sw": "801730",       # 电力设备
        "stocks": {"300750": "宁德时代", "002594": "比亚迪",
                   "300014": "亿纬锂能", "002460": "赣锋锂业", "601012": "隆基绿能"},
    },
    "半导体": {
        "board": "半导体", "sw": "801080",     # 电子
        "stocks": {"688981": "中芯国际", "002371": "北方华创",
                   "603501": "韦尔股份", "688012": "中微公司"},
    },
    "医药": {
        "board": "化学制药", "sw": "801150",   # 医药生物
        "stocks": {"600276": "恒瑞医药", "600196": "复星医药",
                   "002422": "科伦药业", "000963": "华东医药"},
    },
    "券商": {
        "board": "证券", "sw": "801790",       # 非银金融
        "stocks": {"300059": "东方财富", "600030": "中信证券",
                   "601995": "中金公司", "000776": "广发证券"},
    },
    "银行": {
        "board": "银行", "sw": "801780",       # 银行
        "stocks": {"000001": "平安银行", "600036": "招商银行",
                   "601166": "兴业银行", "600000": "浦发银行"},
    },
}
# 池化实验用的全部个股代码
POOL_STOCKS = {c: n for sec in SECTOR_UNIVERSE.values() for c, n in sec["stocks"].items()}

# Phase K 分类体系消融: 同一批股票按证监会国标大类(GB/T 4754, 现行上市公司协会版)分组。
# 依据 data/csrc/universe_classification.csv 时点核对(2026-11 现行标签)。
# 单例组(无法池化, 不跑): C36 比亚迪 / C32 赣锋锂业 / F52 华东医药。
CSRC_UNIVERSE = {
    "CSRC_C15": {"stocks": {"600519": "贵州茅台", "000858": "五粮液",
                            "000568": "泸州老窖", "600809": "山西汾酒"}},
    "CSRC_C27": {"stocks": {"600276": "恒瑞医药", "600196": "复星医药",
                            "002422": "科伦药业"}},
    "CSRC_C35": {"stocks": {"002371": "北方华创", "688012": "中微公司"}},
    "CSRC_C38": {"stocks": {"300750": "宁德时代", "300014": "亿纬锂能",
                            "601012": "隆基绿能"}},
    "CSRC_C39": {"stocks": {"688981": "中芯国际", "603501": "韦尔股份"}},
    "CSRC_J66": {"stocks": {"000001": "平安银行", "600036": "招商银行",
                            "601166": "兴业银行", "600000": "浦发银行"}},
    "CSRC_J67": {"stocks": {"300059": "东方财富", "600030": "中信证券",
                            "601995": "中金公司", "000776": "广发证券"}},
}
CSRC_SINGLETONS = {"002594": ("比亚迪", "C36 汽车制造业"),
                   "002460": ("赣锋锂业", "C32 有色金属冶炼和压延加工业"),
                   "000963": ("华东医药", "F52 零售业")}

# ---------------- 特征/数据集 ----------------
SEQ_LEN = 30          # 输入窗口(交易日)
HORIZON = 1           # 预测期(天)
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}  # walk-forward 时序划分
EMBARGO = SEQ_LEN + HORIZON + 2   # 段间隔离带, 防窗口跨界泄漏

# ---------------- 训练 ----------------
TRAIN = {
    "batch_size": 64,
    # 低信噪比目标下, 验证损失早停≈随机检查点选择(冒烟实验证实 ep0-4 即停)。
    # 改用: 固定预算 + warmup + cosine 退火 + SWA(末段权重平均, Izmailov et al. 2018)
    "max_epochs": 60,
    "warmup_epochs": 5,
    "swa_start": 10,         # 诊断确定: 第10 epoch 起收集权重做 SWA(平均50个检查点)
    "lr": 5e-4,
    "weight_decay": 1e-5,
    "grad_clip": 5.0,
    "seeds": [42, 7, 2024],
}

# ---------------- 模型 ----------------
MODEL_CFG = {
    "cnn_lstm_attn": {
        "cnn_channels": [32, 64],
        "cnn_kernels": [3, 3],
        "rnn_hidden": 64,
        "rnn_layers": 1,
        "dropout": 0.2,
        "attention": "additive",   # additive | dot
        "head_hidden": 32,
    },
    "cnn_cfc_attn": {
        "cnn_channels": [32, 64],
        "cnn_kernels": [3, 3],
        "rnn_hidden": 64,
        "dropout": 0.2,
        "attention": "additive",
        "head_hidden": 32,
        "cfc_backbone": "lecun_tanh",
    },
    # 消融变体(与主模型同配置, attention=none)
    "cnn_lstm_noattn": None,   # None = 运行时复用 cnn_lstm_attn 配置
    "cnn_cfc_noattn": None,
    # 日历感知时间步长 CfC 变体(复用 cnn_cfc_attn 配置 + cfc_timespans=True)
    "cnn_cfc_ts_attn": None,
    "cnn_cfc_ts_noattn": None,
    # M3 量子变体: 复用主模型配置 + head=vqc(4比特, depth 2)
    "cnn_cfc_qhead": None,
    "cnn_lstm_qhead": None,
    # H3 2D 前端消融: 复用主模型配置 + frontend=2d(build_model 内注入)
    "cnn2d_lstm_attn": None,
    "cnn2d_cfc_attn": None,
    "cnn2d_cfc_ts_attn": None,
    "cnn2d_lstm_noattn": None,
    "cnn2d_cfc_ts_noattn": None,
    "cnn2d1d_cfc_ts_attn": None,
    "cnn2d_flatten16_cfc_ts_attn": None,
    "cnn2d_flatten16_cfc_ts_noattn": None,
    "lstm_only":  {"rnn_hidden": 64, "rnn_layers": 1, "dropout": 0.1},
    "cnn_only":   {"cnn_channels": [32, 64], "cnn_kernels": [3, 3], "dropout": 0.2},
    "lgbm":       {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31},
    "ridge":      {},
}

# ---------------- 回测 ----------------
BACKTEST = {
    "cost_bps": 10.0,        # 单边交易成本(基点): 佣金+滑点近似
    "deadband": 0.0,         # |pred|>deadband 才开仓(回归信号用)
    "annual_factor": 252,
}
