# -*- coding: utf-8 -*-
"""CfC(Closed-form Continuous-time Neural Network)自实现。

论文: Hasani, Lechner et al., "Closed-form Continuous-time Neural Networks",
ICML 2022 (arXiv:2106.13898)。核心闭式解(default 模式, 离散时间步):

    z_t      = backbone([x_t, h_{t-1}])                (可选 MLP)
    ff1      = tanh(W_1 z_t + b_1)                     # h 路径
    ff2      = tanh(W_2 z_t + b_2)                     # g 路径
    σ_gate   = sigmoid(W_a z_t · Δt + W_b z_t)         # 时间常数门
    h_t      = ff1 · (1 - σ_gate) + σ_gate · ff2

对应论文 x(t) = σ(-[W_f x + I_c]t + φ)⊙g + (1-σ(...))⊙h:
    σ_gate ↔ σ(-[W_f x + I_c]t + φ)   (time_a 吸收 -[W_f x + I_c], time_b 吸收 φ)
    ff2 ↔ g(x,t;θ_f),  ff1 ↔ h(x,t;θ_h)

Δt(时间步长)显式进入门控 —— 天然支持非均匀采样。金融日频数据中
Δt = 相邻交易日的日历间隔(周末/长假 > 1), 即"日历感知液态网络"。

参数命名与 ncps.torch.CfCCell 保持一致, 可互相加载权重做数值交叉验证
(见 test_cfc_equivalence.py)。
"""
import torch
import torch.nn as nn

ACTS = {
    "lecun_tanh": lambda: _LeCunTanh(),
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


class _LeCunTanh(nn.Module):
    def forward(self, x):
        return 1.7159 * torch.tanh(0.666 * x)


class CfCCell(nn.Module):
    """单步 CfC 单元(与 ncps.torch.CfCCell 结构一致)。"""

    def __init__(self, input_size: int, hidden_size: int, mode: str = "default",
                 backbone_activation: str = "lecun_tanh", backbone_units: int = 128,
                 backbone_layers: int = 1, backbone_dropout: float = 0.0):
        super().__init__()
        if mode not in ("default", "pure", "no_gate"):
            raise ValueError(mode)
        self.mode = mode
        self.backbone_layers = backbone_layers
        act = ACTS[backbone_activation]

        self.backbone = None
        if backbone_layers > 0:
            layers = [nn.Linear(input_size + hidden_size, backbone_units), act()]
            for _ in range(1, backbone_layers):
                layers += [nn.Linear(backbone_units, backbone_units), act()]
                if backbone_dropout > 0:
                    layers.append(nn.Dropout(backbone_dropout))
            self.backbone = nn.Sequential(*layers)

        cat = backbone_units if backbone_layers > 0 else input_size + hidden_size
        self.ff1 = nn.Linear(cat, hidden_size)
        if mode == "pure":
            self.w_tau = nn.Parameter(torch.zeros(1, hidden_size))
            self.A = nn.Parameter(torch.ones(1, hidden_size))
        else:
            self.ff2 = nn.Linear(cat, hidden_size)
            self.time_a = nn.Linear(cat, hidden_size)
            self.time_b = nn.Linear(cat, hidden_size)
        self.init_weights()

    def init_weights(self):
        for w in self.parameters():
            if w.dim() == 2 and w.requires_grad:
                nn.init.xavier_uniform_(w)

    def forward(self, inp, hx, ts):
        x = torch.cat([inp, hx], 1)
        if self.backbone is not None:
            x = self.backbone(x)
        ff1 = self.ff1(x)
        if self.mode == "pure":
            return (-self.A * torch.exp(-ts * (torch.abs(self.w_tau) + torch.abs(ff1)))
                    * ff1 + self.A)
        ff2 = torch.tanh(self.ff2(x))
        ff1 = torch.tanh(ff1)
        gate = torch.sigmoid(self.time_a(x) * ts + self.time_b(x))
        if self.mode == "no_gate":
            return ff1 + gate * ff2
        return ff1 * (1.0 - gate) + gate * ff2


class CfCLayer(nn.Module):
    """整段序列封装: (B,T,D_in) [+ (B,T) Δt] -> (B,T,H)。

    ts=None 时取 Δt≡1(等间隔假设, 与 LSTM 对齐可比);
    ts 提供时使用日历感知时间步长。
    """

    def __init__(self, in_dim: int, hidden: int, backbone: str = "lecun_tanh",
                 dropout: float = 0.0, backbone_units: int = 128,
                 backbone_layers: int = 1, mode: str = "default"):
        super().__init__()
        self.cell = CfCCell(in_dim, hidden, mode=mode,
                            backbone_activation=backbone,
                            backbone_units=backbone_units,
                            backbone_layers=backbone_layers,
                            backbone_dropout=dropout)
        self.hidden = hidden

    def forward(self, x, ts=None):
        b, t_max, _ = x.shape
        hx = torch.zeros(b, self.hidden, dtype=x.dtype, device=x.device)
        outs = []
        for t in range(t_max):
            ts_t = ts[:, t].unsqueeze(1) if ts is not None else torch.ones(
                b, 1, dtype=x.dtype, device=x.device)
            h_out = self.cell(x[:, t], hx, ts_t)
            hx = h_out if not isinstance(h_out, tuple) else h_out[0]
            outs.append(hx)
        return torch.stack(outs, dim=1)
