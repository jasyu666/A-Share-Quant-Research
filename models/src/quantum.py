# -*- coding: utf-8 -*-
"""变分量子电路(VQC)预测头: 纯 PyTorch 态矢量模拟, 复数自动微分, 支持批量广播。

设计(混合量子-经典, 常见 QML 模式):
    context(B,D) --Linear--> 角度(B,n) --RY 编码--> |ψ>
    -- depth 层 [RY+RZ(可学习) + CNOT 环] --> 测量 <Z_i>(B,n) --Linear--> 标量

n=4~6 比特、depth=2 的小电路在 CPU 上开销可忽略(2^n 维态矢量)。
若安装了 PennyLane, 可用 test_quantum_equivalence.py 与 default.qubit 交叉验证。
"""
import math

import torch
import torch.nn as nn

CMPLX = torch.complex64


def _ry(theta):
    """批量 RY 门矩阵: theta (...,) -> (...,2,2) complex"""
    c = torch.cos(theta / 2).to(CMPLX)
    s = torch.sin(theta / 2).to(CMPLX)
    m = torch.stack([torch.stack([c, -s], -1),
                     torch.stack([s, c], -1)], -2)
    return m


def _rz(theta):
    e_neg = torch.exp(-1j * theta / 2).to(CMPLX)
    e_pos = torch.exp(1j * theta / 2).to(CMPLX)
    zero = torch.zeros_like(e_neg)
    return torch.stack([torch.stack([e_neg, zero], -1),
                        torch.stack([zero, e_pos], -1)], -2)


def _apply_1q(state, mat, qubit, n):
    """state (B, 2^n) complex; mat (B,2,2); 作用在 qubit 位(0=最高位约定)。"""
    B = state.shape[0]
    s = state.view(B, *([2] * n))
    # 把目标轴移到最后
    s = torch.moveaxis(s, qubit + 1, -1)          # +1 跳过 batch 维
    while mat.dim() < s.dim():                    # 广播批次维 (B,1,..,1,2,2)
        mat = mat.unsqueeze(1)
    s = torch.matmul(s, mat.transpose(-1, -2))    # (B,...,2)
    s = torch.moveaxis(s, -1, qubit + 1)
    return s.reshape(B, -1)


def _cnot(state, control, target, n):
    B = state.shape[0]
    s = state.view(B, *([2] * n))
    idx0 = [slice(None)] * (n + 1)
    idx0[control + 1] = 1                          # control=|1> 的分支
    sub = s[tuple(idx0)]                           # 缺 control 轴, 其后各轴左移一位
    # target 轴在 sub 中的位置: target<control 时不变(target+1), 否则左移(target)
    dim_t = target + 1 if target < control else target
    flip = torch.flip(sub, dims=[dim_t])
    out = s.clone()
    out[tuple(idx0)] = flip
    return out.reshape(B, -1)


class VQCHead(nn.Module):
    def __init__(self, in_dim: int, n_qubits: int = 4, depth: int = 2):
        super().__init__()
        self.n = n_qubits
        self.depth = depth
        self.encode = nn.Linear(in_dim, n_qubits)
        # 每层每比特: RY 角 + RZ 角
        self.weights = nn.Parameter(torch.randn(depth, n_qubits, 2) * 0.3)
        self.readout = nn.Linear(n_qubits, 1)

    def statevector(self, angles):
        """angles (B,n) -> 初态 |0..0> 经 RY 编码 + 变分层 -> (B, 2^n)"""
        B = angles.shape[0]
        state = torch.zeros(B, 2 ** self.n, dtype=CMPLX, device=angles.device)
        state[:, 0] = 1.0
        n = self.n
        # 编码层
        for q in range(n):
            state = _apply_1q(state, _ry(angles[:, q]), q, n)
        # 变分层: RY-RZ + CNOT 环
        for d in range(self.depth):
            for q in range(n):
                state = _apply_1q(state, _ry(self.weights[d, q, 0].expand(B)), q, n)
                state = _apply_1q(state, _rz(self.weights[d, q, 1].expand(B)), q, n)
            for q in range(n):
                state = _cnot(state, q, (q + 1) % n, n)
        return state

    def expvals_z(self, state):
        """<Z_i> for each qubit: (B, n)"""
        B = state.shape[0]
        probs = (state * state.conj()).real.view(B, *([2] * self.n))
        outs = []
        for q in range(self.n):
            p = probs.sum(dim=[j + 1 for j in range(self.n) if j != q])  # (B,2)
            outs.append(p[..., 0] - p[..., 1])
        return torch.stack(outs, dim=1)

    def forward(self, ctx):
        angles = self.encode(ctx)                     # (B,n)
        # 缩放到 (-π, π)
        angles = torch.tanh(angles) * math.pi
        state = self.statevector(angles)
        z = self.expvals_z(state)                     # (B,n) 实数
        return self.readout(z)                        # (B,1)
