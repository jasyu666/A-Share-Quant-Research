# -*- coding: utf-8 -*-
"""VQC 头的正确性测试:
1. 态矢量归一化;
2. 已知解析结果: 编码角=0 -> |0..0>, <Z_i>=+1; 编码角=π -> X基翻转检查;
3. CNOT 真值表(Bell 态制备);
4. 若 PennyLane 可用: 与 default.qubit 的期望值交叉验证。
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantum import VQCHead, _apply_1q, _cnot, _ry, CMPLX  # noqa: E402

torch.manual_seed(0)


def test_norm_and_known():
    head = VQCHead(in_dim=8, n_qubits=3, depth=2)
    ctx = torch.randn(5, 8)
    angles = torch.tanh(head.encode(ctx)) * math.pi
    st = head.statevector(angles)
    norms = (st * st.conj()).real.sum(-1)
    assert torch.allclose(norms, torch.ones(5), atol=1e-5), f"norm {norms}"
    # 解析检查: 变分权重置零 -> 编码层 + CNOT 环的确定性行为
    head.weights.data.zero_()
    # 角度全 0 -> |000>, CNOT 环不动 -> <Z>=(1,1,1)
    st0 = head.statevector(torch.zeros(5, 3))
    assert abs(st0[0, 0].real - 1.0) < 1e-6
    z = head.expvals_z(st0)
    assert torch.allclose(z, torch.ones(5, 3), atol=1e-6), f"<Z>={z}"
    # 角度全 π -> |111>; depth=2 -> CNOT 环作用两次:
    # 环1: |111>->|101>->|101>->|001>; 环2: |001>->|001>->|001>->|101>(index 5)
    st1 = head.statevector(torch.full((5, 3), math.pi))
    assert abs(st1[0, 5].real - 1.0) < 1e-5, st1
    z1 = head.expvals_z(st1)                            # |101> -> <Z>=(-1,+1,-1)
    expect = torch.tensor([[-1.0, 1.0, -1.0]]).expand(5, 3)
    assert torch.allclose(z1, expect, atol=1e-4), f"<Z>pi={z1}"
    print("[1] 归一化 + 解析基态检查 OK")


def test_cnot_truth():
    n = 2
    # |10> --CNOT(0->1)--> |11>
    s = torch.zeros(1, 4, dtype=CMPLX); s[0, 2] = 1.0   # |10> = index 2
    s2 = _cnot(s, 0, 1, n)
    assert abs(s2[0, 3].real - 1.0) < 1e-6, s2           # |11>
    # |01> --CNOT(0->1)--> |01> (control=0 不动)
    s = torch.zeros(1, 4, dtype=CMPLX); s[0, 1] = 1.0
    s2 = _cnot(s, 0, 1, n)
    assert abs(s2[0, 1].real - 1.0) < 1e-6, s2
    # Bell: H|0>⊗|0> 再 CNOT -> (|00>+|11>)/√2  (用 RY(π/2) 代替 H)
    s = torch.zeros(1, 4, dtype=CMPLX); s[0, 0] = 1.0
    s = _apply_1q(s, _ry(torch.tensor([math.pi / 2])), 0, n)
    s = _cnot(s, 0, 1, n)
    inv = 1 / math.sqrt(2)
    assert abs(s[0, 0].real - inv) < 1e-5 and abs(s[0, 3].real - inv) < 1e-5, s
    print("[2] CNOT 真值表 + Bell 态 OK")


def test_grad():
    head = VQCHead(in_dim=6, n_qubits=3, depth=2)
    ctx = torch.randn(4, 6)
    out = head(ctx)
    out.sum().backward()
    gn = head.weights.grad.norm().item()
    ge = head.encode.weight.grad.norm().item()
    assert gn > 0 and ge > 0, (gn, ge)
    print(f"[3] 反向传播 OK (|grad_w|={gn:.4f}, |grad_encode|={ge:.4f})")


def test_pennylane():
    try:
        import pennylane as qml
    except ImportError:
        print("[4] PennyLane 未安装, 跳过交叉验证")
        return
    import numpy as np
    n, depth = 3, 2
    head = VQCHead(in_dim=n, n_qubits=n, depth=depth)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(angles, w):
        for q in range(n):
            qml.RY(angles[q], wires=q)
        for d in range(depth):
            for q in range(n):
                qml.RY(w[d, q, 0], wires=q)
                qml.RZ(w[d, q, 1], wires=q)
            for q in range(n):
                qml.CNOT(wires=[q, (q + 1) % n])
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]

    angles = torch.randn(1, n)
    w = head.weights.detach().numpy()
    pl_z = np.array(circuit(angles[0].numpy(), w))
    my_z = head.expvals_z(head.statevector(angles)).detach().numpy()[0]
    d = np.abs(pl_z - my_z).max()
    print(f"[4] PennyLane 交叉验证 maxdiff={d:.2e} {'OK' if d < 1e-5 else 'FAIL'}")
    assert d < 1e-5


if __name__ == "__main__":
    test_norm_and_known()
    test_cnot_truth()
    test_grad()
    test_pennylane()
    print("\nALL PASS")
