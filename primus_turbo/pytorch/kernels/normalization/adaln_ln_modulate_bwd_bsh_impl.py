###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Launch helpers, ``torch.library`` operators (``primus_turbo::adaln_ln_bwd_bsh``, ``primus_turbo::ln2_gate_bwd_bsh``, with fake
implementations so torch.compile traces through them) and input checks of the Wan AdaLN LayerNorm-family backward."""

import torch
import triton

from primus_turbo.triton.normalization.adaln_ln_modulate_bwd_bsh_kernel import (
    adaln_ln2_gate_bwd_kernel,
    adaln_ln_mod_bwd_kernel,
    adaln_reduce_partials_kernel,
)

# Launch configuration from a sweep at Wan 14B block shapes: norm1 / norm3 4 warps x 64 slices, norm2 + gate
# 16 warps x 32 slices.
NS_LN_MOD = 64
NS_LN2 = 32
NUM_WARPS_LN_MOD = 4
NUM_WARPS_LN2 = 16
_BLOCK_H_MAX = 8192


def _block_h(H):
    bh = triton.next_power_of_2(H)
    if bh > _BLOCK_H_MAX:
        raise ValueError(f"adaln_ln_modulate_bwd_bsh: H={H} exceeds {_BLOCK_H_MAX}")
    return bh


def _reduce(p, groups, nsum, H):
    out = torch.empty((groups, H), dtype=torch.float32, device=p.device)
    BLOCK = 1024
    adaln_reduce_partials_kernel[(groups, triton.cdiv(H, BLOCK))](p, out, nsum, H, BLOCK=BLOCK, num_warps=4)
    return out


# ------------------------------------------------------------------------------------------- operators
_LIB = torch.library.Library("primus_turbo", "FRAGMENT")
_LIB.define(
    "adaln_ln_bwd_bsh(Tensor g, Tensor x, Tensor? r, Tensor mean, Tensor rstd, Tensor scale, int ns) "
    "-> (Tensor, Tensor, Tensor)"
)
_LIB.define(
    "ln2_gate_bwd_bsh(Tensor g, Tensor? r, Tensor x, Tensor a, Tensor mean, Tensor rstd, Tensor gamma, Tensor gate, int ns) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor)"
)


def _adaln_ln_bwd_impl(g, x, r, mean, rstd, scale, ns):
    B, S, H = x.shape
    g = g.contiguous()
    r = r.contiguous() if r is not None else None
    dx = torch.empty_like(x)
    dscale_p = torch.empty((B, ns, H), dtype=torch.float32, device=x.device)
    dshift_p = torch.empty_like(dscale_p)
    scale2 = scale.reshape(B, H)
    adaln_ln_mod_bwd_kernel[(B, ns)](
        g,
        x,
        r if r is not None else g,
        mean,
        rstd,
        scale2,
        dx,
        dscale_p,
        dshift_p,
        S,
        H,
        scale2.stride(0),
        BLOCK_H=_block_h(H),
        NS=ns,
        HAS_R=r is not None,
        num_warps=NUM_WARPS_LN_MOD,
    )
    dscale = _reduce(dscale_p, B, ns, H).view(B, 1, H)
    dshift = _reduce(dshift_p, B, ns, H).view(B, 1, H)
    return dx, dscale, dshift


def _adaln_ln_bwd_fake(g, x, r, mean, rstd, scale, ns):
    B, S, H = x.shape
    return (
        torch.empty_like(x),
        x.new_empty((B, 1, H), dtype=torch.float32),
        x.new_empty((B, 1, H), dtype=torch.float32),
    )


def _ln2_gate_bwd_impl(g, r, x, a, mean, rstd, gamma, gate, ns):
    B, S, H = x.shape
    g = g.contiguous()
    r = r.contiguous() if r is not None else None
    a = a.contiguous()
    dh = torch.empty_like(x)
    da = torch.empty_like(a)
    dgate_p = torch.empty((B, ns, H), dtype=torch.float32, device=x.device)
    dgamma_p = torch.empty_like(dgate_p)
    dbeta_p = torch.empty_like(dgate_p)
    gate2 = gate.reshape(B, H)
    adaln_ln2_gate_bwd_kernel[(B, ns)](
        g,
        r if r is not None else g,
        x,
        a,
        mean,
        rstd,
        gamma,
        gate2,
        dh,
        da,
        dgate_p,
        dgamma_p,
        dbeta_p,
        S,
        H,
        gate2.stride(0),
        BLOCK_H=_block_h(H),
        NS=ns,
        HAS_R=r is not None,
        num_warps=NUM_WARPS_LN2,
    )
    dgate = _reduce(dgate_p, B, ns, H).view(B, 1, H)
    dgamma = _reduce(dgamma_p, 1, B * ns, H).view(H)
    dbeta = _reduce(dbeta_p, 1, B * ns, H).view(H)
    return dh, da, dgate, dgamma, dbeta


def _ln2_gate_bwd_fake(g, r, x, a, mean, rstd, gamma, gate, ns):
    B, S, H = x.shape
    f32 = dict(dtype=torch.float32)
    return (
        torch.empty_like(x),
        torch.empty_like(a),
        x.new_empty((B, 1, H), **f32),
        x.new_empty((H,), **f32),
        x.new_empty((H,), **f32),
    )


_LIB.impl("adaln_ln_bwd_bsh", _adaln_ln_bwd_impl, "CUDA")
_LIB.impl("ln2_gate_bwd_bsh", _ln2_gate_bwd_impl, "CUDA")
torch.library.register_fake("primus_turbo::adaln_ln_bwd_bsh", _adaln_ln_bwd_fake, lib=_LIB)
torch.library.register_fake("primus_turbo::ln2_gate_bwd_bsh", _ln2_gate_bwd_fake, lib=_LIB)


# ------------------------------------------------------------------------------------------- autograd glue
def adaln_check_bsh(x, name):
    if x.dim() != 3 or x.dtype != torch.bfloat16:
        raise ValueError(f"{name}: expected a bf16 [B, S, H] tensor, got {tuple(x.shape)} {x.dtype}")
    if not x.is_contiguous():
        raise ValueError(f"{name}: x must be contiguous")


def adaln_check_mod(t, B, H, name):
    if t.dtype != torch.float32 or t.shape not in ((B, 1, H), (B, H)):
        raise ValueError(
            f"{name}: expected an fp32 [B, 1, H] modulation tensor, got {tuple(t.shape)} {t.dtype}"
        )
