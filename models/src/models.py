# -*- coding: utf-8 -*-
"""模型库:
M1  CNN-LSTM-Attention   (cnn_lstm_attn)
M2  CNN-CfC-Attention    (cnn_cfc_attn, CfC=闭式连续时间液态网络, 见 cfc.py)
基线 lstm_only / cnn_only

统一约定: 输入 (B, T, F) 已标准化特征窗口; 输出 (B,) 标准化次日对数收益;
注意力模型额外返回注意力权重 (B, T) 供可视化。
"""
import torch
import torch.nn as nn


# ---------------------------------------------------------------- CNN 前端
class CNNFrontend(nn.Module):
    """Conv1D 堆叠, stride=1 + same padding 保持时间长度 T 不变。"""

    def __init__(self, in_ch: int, channels: list, kernels: list, dropout: float = 0.1):
        super().__init__()
        layers = []
        c_prev = in_ch
        for c, k in zip(channels, kernels):
            layers += [nn.Conv1d(c_prev, c, k, padding=k // 2),
                       nn.BatchNorm1d(c), nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            c_prev = c
        self.net = nn.Sequential(*layers)
        self.out_dim = c_prev

    def forward(self, x):                 # (B,T,F)
        x = x.transpose(1, 2)             # (B,F,T)
        x = self.net(x)
        return x.transpose(1, 2)          # (B,T,C)


class CNN2DFrontend(nn.Module):
    """Conv2D 前端(H3 消融): 把 (B,T,F) 当单通道图像 (B,1,T,F), 二维卷积提取
    "时间×特征"联合局部模式(2D motif), 再沿特征轴平均池化 collapse 回 (B,T,C),
    接口与 CNNFrontend 一致, 后续 LSTM/CfC 序列层不变。特征行宜先聚类排序造 y 轴局部性。"""

    def __init__(self, in_ch: int, channels: list, kernels: list, dropout: float = 0.1):
        super().__init__()
        layers = []
        c_prev = 1                          # 单通道图像
        for c, k in zip(channels, kernels):
            layers += [nn.Conv2d(c_prev, c, (k, k), padding=(k // 2, k // 2)),
                       nn.BatchNorm2d(c), nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            c_prev = c
        self.net = nn.Sequential(*layers)
        self.out_dim = c_prev

    def forward(self, x):                 # (B,T,F)
        x = x.unsqueeze(1)                # (B,1,T,F)
        x = self.net(x)                   # (B,C,T,F)
        x = x.mean(dim=-1)                # 沿特征轴平均 -> (B,C,T)
        return x.transpose(1, 2)          # (B,T,C)


class CNN2D1DFrontend(nn.Module):
    """H7 融合前端: 2D 特征图 + 1D 原始数据 拼接, 修复 2D 特征轴池化的信息稀释。
    2D 流: Conv2D + 特征轴池化 → (B,T,C)(联合模式); 1D 流: 原始 (B,T,F) 保真旁路;
    拼接 → (B,T,C+F) 喂序列层。注意: 两流同源(同一窗口), 属跳连/保真, 不增新信息。"""

    def __init__(self, n_features: int, channels: list, kernels: list, dropout: float = 0.1):
        super().__init__()
        self.cnn2d = CNN2DFrontend(n_features, channels, kernels, dropout)
        self.out_dim = self.cnn2d.out_dim + n_features

    def forward(self, x):                 # (B,T,F)
        z2d = self.cnn2d(x)               # (B,T,C)
        return torch.cat([z2d, x], dim=-1)  # (B,T,C+F)


class CNN2DFlattenFrontend(nn.Module):
    """单层 Conv2D + 逐时间步展平(通道×特征), 不做平均池化 → 保特征信息不稀释。
    (B,1,T,F) → Conv2D(C核) → (B,C,T,F) → (B,T,C*F) 喂序列层。D=C*F(C=16,F=36→576)。
    检验"2D 失败是池化稀释还是表示本身冗余": 展平若超 1D→稀释主因; 若≈1D→表示冗余。"""

    def __init__(self, n_features: int, channels: list, kernels: list, dropout: float = 0.1):
        super().__init__()
        c = channels[0] if channels else 16     # 单层, 取首通道数
        k = kernels[0] if kernels else 3
        self.net = nn.Sequential(
            nn.Conv2d(1, c, (k, k), padding=(k // 2, k // 2)),
            nn.BatchNorm2d(c), nn.GELU(), nn.Dropout(dropout))
        self.out_dim = c * n_features

    def forward(self, x):                 # (B,T,F)
        B, T, F = x.shape
        x = x.unsqueeze(1)                # (B,1,T,F)
        x = self.net(x)                   # (B,C,T,F)
        x = x.permute(0, 2, 1, 3).reshape(B, T, -1)  # (B,T,C*F)
        return x


# ---------------------------------------------------------------- 注意力
class TemporalAttention(nn.Module):
    """时间维注意力池化。

    additive: score_t = v^T tanh(W h_t)   (Bahdanau 式)
    dot:      score_t = w^T h_t           (线性打分)
    """

    def __init__(self, dim: int, kind: str = "additive"):
        super().__init__()
        self.kind = kind
        if kind == "additive":
            self.W = nn.Linear(dim, dim)
            self.v = nn.Linear(dim, 1, bias=False)
        else:
            self.v = nn.Linear(dim, 1, bias=False)

    def forward(self, h, mask=None):      # h: (B,T,D)
        if self.kind == "additive":
            score = self.v(torch.tanh(self.W(h))).squeeze(-1)
        else:
            score = self.v(h).squeeze(-1)
        if mask is not None:
            score = score.masked_fill(~mask, float("-inf"))
        alpha = torch.softmax(score, dim=1)          # (B,T)
        ctx = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)  # (B,D)
        return ctx, alpha


# ---------------------------------------------------------------- RNN 单元封装
class LSTMBlock(nn.Module):
    def __init__(self, in_dim, hidden, layers=1, dropout=0.0):
        super().__init__()
        self.rnn = nn.LSTM(in_dim, hidden, num_layers=layers,
                           batch_first=True, dropout=dropout if layers > 1 else 0.0)

    def forward(self, x, ts=None):        # (B,T,D); ts 忽略(接口对齐 CfC)
        out, _ = self.rnn(x)
        return out                        # (B,T,H)


# ---------------------------------------------------------------- M1 / M2 主体
class CnnRnnAttention(nn.Module):
    """CNN 前端 -> 序列模型(LSTM 或 CfC) -> 时间注意力 -> MLP 头。

    cfg["attention"]="none" 时为消融变体: 取最后时刻隐状态, 不用注意力。
    """

    def __init__(self, n_features: int, cfg: dict, rnn_kind: str = "lstm"):
        super().__init__()
        _fe = cfg.get("frontend", "1d")
        _dp = cfg.get("dropout", 0.1) * 0.5
        if _fe == "2d1d":
            self.cnn = CNN2D1DFrontend(n_features, cfg["cnn_channels"], cfg["cnn_kernels"], dropout=_dp)
        elif _fe == "2dflatten":
            self.cnn = CNN2DFlattenFrontend(n_features, cfg["cnn_channels"], cfg["cnn_kernels"], dropout=_dp)
        elif _fe == "2d":
            self.cnn = CNN2DFrontend(n_features, cfg["cnn_channels"], cfg["cnn_kernels"], dropout=_dp)
        else:
            self.cnn = CNNFrontend(n_features, cfg["cnn_channels"], cfg["cnn_kernels"], dropout=_dp)
        h = cfg["rnn_hidden"]
        self.use_ts = False
        if rnn_kind == "lstm":
            self.seq = LSTMBlock(self.cnn.out_dim, h,
                                 layers=cfg.get("rnn_layers", 1),
                                 dropout=cfg.get("dropout", 0.0))
        elif rnn_kind == "cfc":
            from cfc import CfCLayer
            self.seq = CfCLayer(self.cnn.out_dim, h,
                                backbone=cfg.get("cfc_backbone", "lecun_tanh"),
                                dropout=cfg.get("dropout", 0.0))
            self.use_ts = bool(cfg.get("cfc_timespans", False))
        else:
            raise ValueError(rnn_kind)
        self.use_attn = cfg.get("attention", "additive") != "none"
        self.attn = TemporalAttention(h, cfg.get("attention", "additive")) if self.use_attn else None
        # Phase A 池化: 股票嵌入(可选), 拼接到注意力上下文后入头
        self.emb_dim = int(cfg.get("stock_emb", 0))
        if self.emb_dim > 0:
            self.stock_emb = nn.Embedding(int(cfg["n_stocks"]), self.emb_dim)
        head_in = h + self.emb_dim
        if cfg.get("head", "mlp") == "vqc":           # 量子变分电路头(M3)
            from quantum import VQCHead
            self.head = VQCHead(head_in, n_qubits=cfg.get("n_qubits", 4),
                                depth=cfg.get("vqc_depth", 2))
        else:
            self.head = nn.Sequential(
                nn.Linear(head_in, cfg.get("head_hidden", 32)), nn.GELU(),
                nn.Dropout(cfg.get("dropout", 0.2)),
                nn.Linear(cfg.get("head_hidden", 32), 1),
            )

    def forward(self, x, ts=None, sid=None):   # (B,T,F) [, (B,T) Δt, (B,) 股票id]
        z = self.cnn(x)                   # (B,T,C)
        h = self.seq(z, ts if self.use_ts else None)   # (B,T,H)
        if self.use_attn:
            ctx, alpha = self.attn(h)     # (B,H), (B,T)
        else:
            ctx, alpha = h[:, -1], None
        if self.emb_dim > 0:
            ctx = torch.cat([ctx, self.stock_emb(sid)], dim=-1)
        out = self.head(ctx).view(-1)     # (B,)
        return out, alpha


# ---------------------------------------------------------------- 基线
class LSTMOnly(nn.Module):
    def __init__(self, n_features: int, cfg: dict):
        super().__init__()
        self.rnn = nn.LSTM(n_features, cfg["rnn_hidden"],
                           num_layers=cfg.get("rnn_layers", 1), batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(cfg.get("dropout", 0.1)),
            nn.Linear(cfg["rnn_hidden"], 1))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1), None


class CNNOnly(nn.Module):
    def __init__(self, n_features: int, cfg: dict):
        super().__init__()
        self.cnn = CNNFrontend(n_features, cfg["cnn_channels"], cfg["cnn_kernels"],
                               dropout=cfg.get("dropout", 0.1))
        self.head = nn.Sequential(
            nn.Dropout(cfg.get("dropout", 0.2)),
            nn.Linear(self.cnn.out_dim, 1))

    def forward(self, x):
        z = self.cnn(x)                   # (B,T,C)
        z = z.mean(dim=1)                 # 全局平均池化
        return self.head(z).squeeze(-1), None


def build_model(name: str, n_features: int, cfg: dict) -> nn.Module:
    if name == "cnn_lstm_attn":
        return CnnRnnAttention(n_features, cfg, rnn_kind="lstm")
    if name == "cnn_lstm_noattn":                     # 消融: 去注意力
        cfg = {**cfg, "attention": "none"}
        return CnnRnnAttention(n_features, cfg, rnn_kind="lstm")
    if name == "cnn_cfc_attn":
        return CnnRnnAttention(n_features, cfg, rnn_kind="cfc")
    if name == "cnn_cfc_ts_attn":                       # 日历感知时间步长变体
        cfg = {**cfg, "cfc_timespans": True}
        return CnnRnnAttention(n_features, cfg, rnn_kind="cfc")
    if name in ("cnn_cfc_qhead", "cnn_lstm_qhead"):     # M3: 量子 VQC 头
        cfg = {**cfg, "head": "vqc"}
        return CnnRnnAttention(n_features, cfg,
                               rnn_kind="cfc" if "cfc" in name else "lstm")
    if name == "cnn_cfc_noattn":                      # 消融: 去注意力
        cfg = {**cfg, "attention": "none"}
        return CnnRnnAttention(n_features, cfg, rnn_kind="cfc")
    if name == "cnn_cfc_ts_noattn":                   # 消融: 日历 CfC + 去注意力
        cfg = {**cfg, "cfc_timespans": True, "attention": "none"}
        return CnnRnnAttention(n_features, cfg, rnn_kind="cfc")
    if name == "cnn2d_lstm_attn":                     # H3: 2D 前端 + LSTM
        cfg = {**cfg, "frontend": "2d"}
        return CnnRnnAttention(n_features, cfg, rnn_kind="lstm")
    if name == "cnn2d_cfc_attn":                      # H3: 2D 前端 + CfC
        cfg = {**cfg, "frontend": "2d"}
        return CnnRnnAttention(n_features, cfg, rnn_kind="cfc")
    if name == "cnn2d_cfc_ts_attn":                   # H3: 2D 前端 + 日历 CfC
        cfg = {**cfg, "frontend": "2d", "cfc_timespans": True}
        return CnnRnnAttention(n_features, cfg, rnn_kind="cfc")
    if name == "cnn2d_lstm_noattn":                   # H3 注意力消融: 2D + LSTM + 去注意力
        cfg = {**cfg, "frontend": "2d", "attention": "none"}
        return CnnRnnAttention(n_features, cfg, rnn_kind="lstm")
    if name == "cnn2d_cfc_ts_noattn":                 # H3 注意力消融: 2D + 日历 CfC + 去注意力
        cfg = {**cfg, "frontend": "2d", "attention": "none", "cfc_timespans": True}
        return CnnRnnAttention(n_features, cfg, rnn_kind="cfc")
    if name == "cnn2d1d_cfc_ts_attn":                 # H7: 2D特征图+1D原始 融合 + 日历 CfC
        cfg = {**cfg, "frontend": "2d1d", "cfc_timespans": True}
        return CnnRnnAttention(n_features, cfg, rnn_kind="cfc")
    if name == "cnn2d_flatten16_cfc_ts_attn":         # 单层16核+展平576维 + 日历 CfC
        cfg = {**cfg, "frontend": "2dflatten", "cfc_timespans": True,
               "cnn_channels": [16], "cnn_kernels": [3]}
        return CnnRnnAttention(n_features, cfg, rnn_kind="cfc")
    if name == "cnn2d_flatten16_cfc_ts_noattn":       # 展平576维 + 去注意力(给2D最佳shot)
        cfg = {**cfg, "frontend": "2dflatten", "cfc_timespans": True, "attention": "none",
               "cnn_channels": [16], "cnn_kernels": [3]}
        return CnnRnnAttention(n_features, cfg, rnn_kind="cfc")
    if name == "lstm_only":
        return LSTMOnly(n_features, cfg)
    if name == "cnn_only":
        return CNNOnly(n_features, cfg)
    raise ValueError(name)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
