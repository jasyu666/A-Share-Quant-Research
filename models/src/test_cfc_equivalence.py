# -*- coding: utf-8 -*-
"""自实现 CfC 与 ncps 官方 CfCCell 的数值等价性测试(权重直接互载)。"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfc import CfCCell as MyCell, CfCLayer  # noqa: E402
from ncps.torch.cfc_cell import CfCCell as RefCell  # noqa: E402


def test_cell():
    torch.manual_seed(0)
    ok = True
    for mode in ("default", "pure", "no_gate"):
        for bl in (0, 1):
            my = MyCell(8, 6, mode=mode, backbone_layers=bl)
            ref = RefCell(8, 6, mode=mode, backbone_layers=bl)
            ref.load_state_dict(my.state_dict())       # 参数名完全一致
            x = torch.randn(4, 8)
            h = torch.randn(4, 6)
            ts = torch.rand(4, 1) * 3.0 + 0.5
            h_my = my(x, h, ts)
            h_ref = ref(x, h, ts)
            h_ref = h_ref[0] if isinstance(h_ref, tuple) else h_ref
            d = (h_my - h_ref).abs().max().item()
            status = "OK" if d < 1e-6 else "FAIL"
            ok &= d < 1e-6
            print(f"[cell] mode={mode:8s} backbone={bl} maxdiff={d:.2e} {status}")
    return ok


def test_layer_sequence():
    """CfCLayer 整段前向: 与逐步调用 cell 一致性 + ts 敏感性。"""
    torch.manual_seed(1)
    layer = CfCLayer(5, 4, backbone_layers=0)
    x = torch.randn(2, 7, 5)
    ts = torch.full((2, 7), 1.0)
    h1 = layer(x, ts)
    # 手工逐步
    hx = torch.zeros(2, 4)
    outs = []
    for t in range(7):
        hx = layer.cell(x[:, t], hx, ts[:, t:t + 1])
        outs.append(hx)
    h2 = torch.stack(outs, 1)
    d = (h1 - h2).abs().max().item()
    print(f"[layer] 逐步一致性 maxdiff={d:.2e} {'OK' if d < 1e-6 else 'FAIL'}")
    # ts 敏感性: 不同 Δt 应产生不同输出
    ts9 = torch.full((2, 7), 9.0)
    h3 = layer(x, ts9)
    sens = (h1 - h3).abs().mean().item()
    print(f"[layer] Δt=1 vs Δt=9 输出平均差={sens:.4f} (应>0: 时间感知生效)")
    return d < 1e-6 and sens > 1e-4


if __name__ == "__main__":
    a = test_cell()
    b = test_layer_sequence()
    print("\nALL PASS" if (a and b) else "\nSOME FAILED")
    sys.exit(0 if (a and b) else 1)
