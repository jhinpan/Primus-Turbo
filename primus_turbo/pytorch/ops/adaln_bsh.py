###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Single-pass backward of the Wan AdaLN LayerNorm family, [B, S, H] layout (bf16 activations, fp32 per-batch modulation).

Wan's transformer block runs three LayerNorms per block (diffusers ``WanTransformerBlock.forward``):

  norm1:  y = LN(x.float()) * (1 + scale) + shift                    -> self-attention input
  norm2:  h2 = (h1.float() + attn * gate).bf16 ; n2 = LN(h2.float(); gamma, beta).bf16   -> cross-attention input
  norm3:  y = LN(x.float()) * (1 + c_scale) + c_shift                -> FFN input

Inductor compiles each backward into two passes over the activations (the per-batch column reductions dscale / dshift /
dgate and the per-row reductions of dx do not mix-order-fuse), and the norm2 chain additionally materialises two activation-sized fp32
tensors. Here a program owns one batch element, a slice of S (strided over S) and all of H, so the row reductions of dx and
the column reductions share one read of grad_output and x; per-slice fp32 partials are reduced in a fixed order by a second
tiny kernel. The design follows the single-pass backward of ``adaln_ln_modulate_kernel.py`` (Flux, S-major layout), adapted to
[B, S, H] and extended with (a) an optional residual gradient added to dx in registers (norm3: the residual path's gradient
arrives at the same tensor) and (b) the norm2 variant: LayerNorm with weight/bias, the gated-residual gradients
(d attn = dh2 * gate, dgate = sum_t dh2 * attn) and dgamma / dbeta in the same pass.

Numerics follow the compiled path: fp32 math, a single bf16 rounding at the dx / d-attn stores (Inductor does not round
between the fused backward ops); partial sums are regrouped, so dscale / dshift / dgate / dgamma / dbeta differ from the
two-kernel path at fp32 summation-order level.

Operators (``primus_turbo::adaln_ln_bwd_bsh``, ``primus_turbo::ln2_gate_bwd_bsh``) are registered with fake implementations
so torch.compile traces through them. The forward expressions are left to the caller (plain torch ops that Inductor keeps
fused with their neighbours); ``AdaLNModulate`` / ``AdaLNModulateAlias`` / ``LNGatedResidual`` are thin autograd functions
whose backward calls these operators.
"""

import torch

from primus_turbo.pytorch.kernels.normalization.adaln_ln_modulate_bwd_bsh_impl import (
    NS_LN2,
    NS_LN_MOD,
    adaln_check_bsh,
    adaln_check_mod,
)

__all__ = ["adaln_modulate_bsh", "adaln_modulate_bsh_alias", "ln_gated_residual_bsh"]


class AdaLNModulate(torch.autograd.Function):
    """y = (LN(x.float()) * scale_p1 + shift).to(x.dtype); the backward is the single-pass operator.

    ``scale_p1`` is (1 + scale), computed by the caller. With ``alias=True`` the function also returns ``x`` itself as a
    second output; consumers of that output (the residual path) send their gradient into the same backward call, which
    then adds it to dx in registers (norm3: Inductor's compiled backward fuses exactly this add).
    """

    @staticmethod
    def forward(ctx, x, scale_p1, shift, eps, ns, alias):
        adaln_check_bsh(x, "AdaLNModulate")
        B, S, H = x.shape
        adaln_check_mod(scale_p1, B, H, "AdaLNModulate.scale")
        adaln_check_mod(shift, B, H, "AdaLNModulate.shift")
        out, mean, rstd = torch.native_layer_norm(x.float(), (H,), None, None, eps)
        y = (out * scale_p1 + shift).to(x.dtype)
        ctx.save_for_backward(x, mean, rstd, scale_p1)
        ctx.ns = ns
        ctx.alias = alias
        if alias:
            return y, x.view_as(x)
        return y

    @staticmethod
    def backward(ctx, gy, galias=None):
        x, mean, rstd, scale_p1 = ctx.saved_tensors
        r = galias if ctx.alias else None
        dx, dscale, dshift = torch.ops.primus_turbo.adaln_ln_bwd_bsh(gy, x, r, mean, rstd, scale_p1, ctx.ns)
        return dx, dscale, dshift, None, None, None


class LNGatedResidual(torch.autograd.Function):
    """h2 = (h1.float() + attn * gate).to(h1.dtype); n2 = LN(h2.float(); gamma, beta).to(h1.dtype). Returns (h2, n2).

    The gradient of h2 from the cross-attention residual path arrives as ``gh2`` and is added to the LayerNorm gradient in
    registers; the backward returns dh1 (= dh2), d attn (= dh2 * gate), dgate, dgamma, dbeta in one pass.
    """

    @staticmethod
    def forward(ctx, h1, attn, gate, gamma, beta, eps, ns):
        adaln_check_bsh(h1, "LNGatedResidual")
        B, S, H = h1.shape
        adaln_check_mod(gate, B, H, "LNGatedResidual.gate")
        h2 = (h1.float() + attn * gate).to(h1.dtype)
        out, mean, rstd = torch.native_layer_norm(h2.float(), (H,), gamma.float(), beta.float(), eps)
        n2 = out.to(h1.dtype)
        ctx.save_for_backward(h2, attn, gate, gamma, mean, rstd)
        ctx.ns = ns
        ctx.beta_dtype = beta.dtype
        return h2, n2

    @staticmethod
    def backward(ctx, gh2, gn2):
        h2, attn, gate, gamma, mean, rstd = ctx.saved_tensors
        dh, da, dgate, dgamma, dbeta = torch.ops.primus_turbo.ln2_gate_bwd_bsh(
            gn2, gh2, h2, attn, mean, rstd, gamma, gate, ctx.ns
        )
        return dh, da, dgate, dgamma.to(gamma.dtype), dbeta.to(ctx.beta_dtype), None, None


def adaln_modulate_bsh(x, scale_p1, shift, eps=1e-6, ns=None):
    ns = NS_LN_MOD if ns is None else ns
    return AdaLNModulate.apply(x, scale_p1, shift, eps, ns, False)


def adaln_modulate_bsh_alias(x, scale_p1, shift, eps=1e-6, ns=None):
    """Returns (y, x_alias); use x_alias for the residual path so its gradient is added inside the backward kernel."""
    ns = NS_LN_MOD if ns is None else ns
    return AdaLNModulate.apply(x, scale_p1, shift, eps, ns, True)


def ln_gated_residual_bsh(h1, attn, gate, gamma, beta, eps=1e-6, ns=None):
    ns = NS_LN2 if ns is None else ns
    return LNGatedResidual.apply(h1, attn, gate, gamma, beta, eps, ns)
