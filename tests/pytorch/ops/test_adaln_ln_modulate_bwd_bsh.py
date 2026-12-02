###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Wan AdaLN LayerNorm family: single-pass backward ops vs the plain expression (fp32 autograd) and an fp64 truth."""

import pytest
import torch

pytest.importorskip("triton")
import primus_turbo.pytorch.ops.adaln_bsh as M  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
EPS = 1e-6


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def _stock_norm13(x, scale_p1, shift, resid_fn=None):
    out = torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), None, None, EPS)
    return (out * scale_p1 + shift).to(x.dtype)


def _data(B, S, H, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s, dt=torch.bfloat16: torch.randn(*s, device="cuda", dtype=dt, generator=g)
    x = (r(B, S, H) * 2 + 0.3).requires_grad_()
    sc = r(B, 1, H, dt=torch.float32).mul(0.3).add(1.0).requires_grad_()
    sh = r(B, 1, H, dt=torch.float32).mul(0.3).requires_grad_()
    return x, sc, sh, r


@pytest.mark.parametrize("B,S,H,ns", [(2, 37, 256, 4), (2, 64, 5120, 8), (1, 5, 5120, 3)])
@pytest.mark.parametrize("alias", [False, True])
def test_adaln_modulate_backward_matches_stock(B, S, H, ns, alias):
    x, sc, sh, r = _data(B, S, H)
    gy, gres = r(B, S, H), r(B, S, H)
    # stock: separate autograd expression; the residual gradient reaches x through the engine's accumulation
    xs, scs, shs = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
    ys = _stock_norm13(xs, scs, shs)
    if alias:
        (ys * gy).sum().backward(retain_graph=True)  # d y
        (xs.float() * gres.float()).sum().backward()  # residual-path gradient
    else:
        ys.backward(gy)
    # fused
    if alias:
        y, xa = M.adaln_modulate_bsh_alias(x, sc, sh, EPS, ns)
        torch.autograd.backward([y, xa], [gy, gres])
    else:
        y = M.adaln_modulate_bsh(x, sc, sh, EPS, ns)
        y.backward(gy)
    assert torch.equal(y, ys)
    # fp64 truth of the same math (no intermediate rounding)
    xt, sct, sht = (t.detach().double().requires_grad_() for t in (x, sc, sh))
    yt = torch.nn.functional.layer_norm(xt, (H,), None, None, EPS) * sct + sht
    (yt * gy.double()).sum().backward()
    dx_true = xt.grad + (gres.double() if alias else 0)
    for name, got, stock, true in (
        ("dx", x.grad, xs.grad, dx_true),
        ("dscale", sc.grad, scs.grad, sct.grad),
        ("dshift", sh.grad, shs.grad, sht.grad),
    ):
        assert _rel(got, true) <= 1.5 * _rel(stock, true) + 1e-4, (name, _rel(got, true), _rel(stock, true))


@pytest.mark.parametrize("B,S,H,ns", [(2, 37, 256, 4), (2, 64, 5120, 8)])
def test_ln_gated_residual_backward_matches_stock(B, S, H, ns):
    x, gate, _, r = _data(B, S, H)
    attn = r(B, S, H).requires_grad_()
    gamma = (r(H) * 0.1 + 1).requires_grad_()
    beta = (r(H) * 0.1).requires_grad_()
    gn2, gh2 = r(B, S, H), r(B, S, H)

    def stock(h1, attn, gate, gamma, beta):
        h2 = (h1.float() + attn * gate).to(h1.dtype)
        n2 = torch.nn.functional.layer_norm(h2.float(), (H,), gamma.float(), beta.float(), EPS).to(h1.dtype)
        return h2, n2

    ref = [t.detach().clone().requires_grad_() for t in (x, attn, gate, gamma, beta)]
    h2s, n2s = stock(*ref)
    torch.autograd.backward([h2s, n2s], [gh2, gn2])
    h2, n2 = M.ln_gated_residual_bsh(x, attn, gate, gamma, beta, EPS, ns)
    torch.autograd.backward([h2, n2], [gh2, gn2])
    assert torch.equal(h2, h2s) and torch.equal(n2, n2s)
    # fp64 truth of the same math (no intermediate rounding); the fused backward must be as close to it as the stock one
    t = [v.detach().double().requires_grad_() for v in (x, attn, gate, gamma, beta)]
    h2t = t[0] + t[1] * t[2]
    n2t = torch.nn.functional.layer_norm(h2t, (H,), t[3], t[4], EPS)
    torch.autograd.backward([h2t, n2t], [gh2.double(), gn2.double()])
    for name, got, stock, true in (
        ("dh1", x.grad, ref[0].grad, t[0].grad),
        ("dattn", attn.grad, ref[1].grad, t[1].grad),
        ("dgate", gate.grad, ref[2].grad, t[2].grad),
        ("dgamma", gamma.grad, ref[3].grad, t[3].grad),
        ("dbeta", beta.grad, ref[4].grad, t[4].grad),
    ):
        assert _rel(got, true) <= 1.5 * _rel(stock, true) + 1e-4, (name, _rel(got, true), _rel(stock, true))


def test_inputs_are_checked():
    x, sc, sh, _ = _data(1, 4, 256)
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x.detach().float(), sc, sh)
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x, sc.detach().bfloat16(), sh)
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x.detach().transpose(0, 1), sc, sh)
