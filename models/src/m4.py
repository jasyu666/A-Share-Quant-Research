# -*- coding: utf-8 -*-
"""M4: 异频多流连续时间融合架构(Phase C 结构创新)。

双流:
  价量流: CNN 前端 -> CfC/LSTM, 时间步长 = 日历间隔 Δt_cal(交易日内不规则);
  因子流: 外部因子投影 -> CfC/LSTM, 时间步长 = 因子 staleness Δt_ext(距上次发布天数,
          日频因子 0-3 天、月频 0-30 天 —— 天然异频不规则)。
两流隐状态拼接 -> 时间注意力 -> (+股票嵌入) -> 预测头。

核心假设: CfC 的时间常数门 σ(W_a z·Δt + W_c z) 原生消化因子流的不规则更新,
优于 LSTM 的前向填充(Δt 不可见)。消融 ext_dt=False 令因子流 Δt≡1 以隔离该机制。
"""
import torch
import torch.nn as nn

from models import CNNFrontend, LSTMBlock, TemporalAttention
from cfc import CfCLayer


class DualStreamAttention(nn.Module):
    def __init__(self, n_pv: int, n_ext: int, cfg: dict, seq_kind: str = "cfc"):
        super().__init__()
        h = cfg["rnn_hidden"]
        self.n_ext = n_ext
        self.seq_kind = seq_kind
        self.use_ext_dt = bool(cfg.get("ext_dt", True))
        self.cnn = CNNFrontend(n_pv, cfg["cnn_channels"], cfg["cnn_kernels"],
                               dropout=cfg.get("dropout", 0.1) * 0.5)
        self.ext_proj = nn.Sequential(nn.Linear(max(n_ext, 1), h), nn.GELU())
        if seq_kind == "cfc":
            self.pv_seq = CfCLayer(self.cnn.out_dim, h,
                                   backbone=cfg.get("cfc_backbone", "lecun_tanh"),
                                   dropout=cfg.get("dropout", 0.0))
            self.ext_seq = CfCLayer(h, h, backbone=cfg.get("cfc_backbone", "lecun_tanh"),
                                    dropout=cfg.get("dropout", 0.0))
        else:
            self.pv_seq = LSTMBlock(self.cnn.out_dim, h)
            self.ext_seq = LSTMBlock(h, h)
        self.attn = TemporalAttention(2 * h, cfg.get("attention", "additive"))
        self.emb_dim = int(cfg.get("stock_emb", 0))
        if self.emb_dim > 0:
            self.stock_emb = nn.Embedding(int(cfg["n_stocks"]), self.emb_dim)
        head_in = 2 * h + self.emb_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, cfg.get("head_hidden", 32)), nn.GELU(),
            nn.Dropout(cfg.get("dropout", 0.2)),
            nn.Linear(cfg.get("head_hidden", 32), 1))

    def forward(self, xpv, xext, dt_cal, dt_ext, sid):
        z = self.cnn(xpv)                              # (B,T,C)
        hp = self.pv_seq(z, dt_cal)                    # (B,T,h) 价量流(日历Δt)
        if self.n_ext > 0:
            e = self.ext_proj(xext)                    # (B,T,h)
        else:
            e = torch.zeros(xpv.shape[0], xpv.shape[1],
                            self.ext_seq.hidden if self.seq_kind == "cfc"
                            else self.ext_seq.rnn.hidden_size,
                            dtype=xpv.dtype, device=xpv.device)
        ext_dt = dt_ext if (self.use_ext_dt and self.seq_kind == "cfc") else None
        he = self.ext_seq(e, ext_dt)                   # (B,T,h) 因子流(staleness Δt)
        h = torch.cat([hp, he], dim=-1)                # (B,T,2h)
        ctx, alpha = self.attn(h)
        if self.emb_dim > 0:
            ctx = torch.cat([ctx, self.stock_emb(sid)], dim=-1)
        return self.head(ctx).view(-1), alpha


def build_m4(name, n_pv, n_ext, cfg):
    kind = "lstm" if "lstm" in name else "cfc"
    return DualStreamAttention(n_pv, n_ext, cfg, seq_kind=kind)
