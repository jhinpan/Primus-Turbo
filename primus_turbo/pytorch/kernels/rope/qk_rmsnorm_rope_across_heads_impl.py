###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Launch helpers, ``torch.library`` operators (with fake implementations) and input validation for the fused QK RMSNorm (across all
heads, N = 5120) + interleaved RoPE of Wan DiT self-attention. The operators are traced by torch.compile (dynamo / AOTAutograd) instead
of breaking the graph around raw Triton launches; the autograd formula lives in ``primus_turbo.pytorch.ops.rope``."""

from __future__ import annotations

import torch

from primus_turbo.triton.rope.qk_rmsnorm_rope_across_heads_kernel import (
    HD,
    N,
    qk_rmsnorm_rope_across_heads_bwd_kernel,
    qk_rmsnorm_rope_across_heads_fwd_kernel,
)

FWD_WARPS = 8
BWD_WARPS = 4
BWD_PROGS = 1024


def fwd_one(x2d, gamma, cos, sin, S, eps, out=None):
    T = x2d.shape[0]
    assert x2d.stride(1) == 1 and x2d.shape[1] == N
    out = torch.empty(T, N, dtype=torch.bfloat16, device=x2d.device) if out is None else out
    rstd = torch.empty(T, dtype=torch.float32, device=x2d.device)
    qk_rmsnorm_rope_across_heads_fwd_kernel[(T,)](
        x2d, x2d.stride(0), gamma, cos, sin, out, rstd, S, eps, N=N, BLOCK=8192, num_warps=FWD_WARPS
    )
    return out, rstd


def bwd_one(d2d, x2d, gamma, cos, sin, rstd, S, dx2d):
    T = x2d.shape[0]
    nprog = min(BWD_PROGS, T)
    dgp = torch.empty(nprog, N, dtype=torch.float32, device=x2d.device)
    qk_rmsnorm_rope_across_heads_bwd_kernel[(nprog,)](
        d2d,
        d2d.stride(0),
        x2d,
        x2d.stride(0),
        gamma,
        cos,
        sin,
        rstd,
        dx2d,
        dx2d.stride(0),
        dgp,
        T,
        S,
        N=N,
        BLOCK=8192,
        num_warps=BWD_WARPS,
    )
    return dgp.sum(0).to(gamma.dtype)


_SUPPORTED_N = 5120
_LIB = torch.library.Library("primus_turbo", "FRAGMENT")
_LIB.define(
    "qk_rmsnorm_rope_across_heads(Tensor qkv, Tensor gamma_q, Tensor gamma_k, Tensor cos, Tensor sin, float eps) "
    "-> (Tensor, Tensor, Tensor, Tensor)"
)
_LIB.define(
    "qk_rmsnorm_rope_across_heads_bwd(Tensor dq, Tensor dk, Tensor dv, Tensor qkv, Tensor gamma_q, Tensor gamma_k, "
    "Tensor cos, Tensor sin, Tensor rstd_q, Tensor rstd_k) -> (Tensor, Tensor, Tensor)"
)


def qk_rmsnorm_rope_across_heads_fwd_impl(qkv, gamma_q, gamma_k, cos, sin, eps):
    S = cos.shape[0]
    q, rq = fwd_one(qkv[:, :N], gamma_q, cos, sin, S, eps)
    k, rk = fwd_one(qkv[:, N : 2 * N], gamma_k, cos, sin, S, eps)
    return q, k, rq, rk


def _fwd_fake(qkv, gamma_q, gamma_k, cos, sin, eps):
    T = qkv.shape[0]
    q = qkv.new_empty((T, _SUPPORTED_N), dtype=torch.bfloat16)
    k = qkv.new_empty((T, _SUPPORTED_N), dtype=torch.bfloat16)
    rq = qkv.new_empty((T,), dtype=torch.float32)
    rk = qkv.new_empty((T,), dtype=torch.float32)
    return q, k, rq, rk


def qk_rmsnorm_rope_across_heads_bwd_impl(dq, dk, dv, qkv, gamma_q, gamma_k, cos, sin, rstd_q, rstd_k):
    S = cos.shape[0]
    # The kernels need unit stride along the channel axis; anything else (expanded or transposed grads) is made contiguous.
    dq = dq if dq.stride(1) == 1 else dq.contiguous()
    dk = dk if dk.stride(1) == 1 else dk.contiguous()
    dqkv = torch.empty_like(qkv)
    dgq = bwd_one(dq, qkv[:, :N], gamma_q, cos, sin, rstd_q, S, dqkv[:, :N])
    dgk = bwd_one(dk, qkv[:, N : 2 * N], gamma_k, cos, sin, rstd_k, S, dqkv[:, N : 2 * N])
    dqkv[:, 2 * N :].copy_(dv)
    return dqkv, dgq, dgk


def _bwd_fake(dq, dk, dv, qkv, gamma_q, gamma_k, cos, sin, rstd_q, rstd_k):
    return torch.empty_like(qkv), torch.empty_like(gamma_q), torch.empty_like(gamma_k)


_LIB.impl("qk_rmsnorm_rope_across_heads", qk_rmsnorm_rope_across_heads_fwd_impl, "CUDA")
_LIB.impl("qk_rmsnorm_rope_across_heads_bwd", qk_rmsnorm_rope_across_heads_bwd_impl, "CUDA")
torch.library.register_fake("primus_turbo::qk_rmsnorm_rope_across_heads", _fwd_fake, lib=_LIB)
torch.library.register_fake("primus_turbo::qk_rmsnorm_rope_across_heads_bwd", _bwd_fake, lib=_LIB)


def qk_rmsnorm_rope_across_heads_check(qkv, gamma_q, gamma_k, freqs_cos, freqs_sin, eps):
    if qkv.dim() != 2 or qkv.shape[1] != 3 * _SUPPORTED_N:
        raise ValueError(
            f"qk_rmsnorm_rope_across_heads: qkv must be [T, {3 * _SUPPORTED_N}] (N={_SUPPORTED_N} only), got {tuple(qkv.shape)}"
        )
    if qkv.dtype != torch.bfloat16:
        raise ValueError(f"qk_rmsnorm_rope_across_heads: qkv must be bfloat16, got {qkv.dtype}")
    if qkv.stride(1) != 1:
        raise ValueError("qk_rmsnorm_rope_across_heads: qkv needs unit stride along the channel axis")
    if eps is None:
        raise ValueError("qk_rmsnorm_rope_across_heads: eps must be a float, got None")
    for name, g in (("gamma_q", gamma_q), ("gamma_k", gamma_k)):
        if g.shape != (_SUPPORTED_N,):
            raise ValueError(
                f"qk_rmsnorm_rope_across_heads: {name} must have shape ({_SUPPORTED_N},), got {tuple(g.shape)}"
            )
    if gamma_q.dtype != gamma_k.dtype:
        raise ValueError("qk_rmsnorm_rope_across_heads: gamma_q and gamma_k must share a dtype")
    if freqs_cos.shape != freqs_sin.shape or freqs_cos.dim() != 4:
        raise ValueError("qk_rmsnorm_rope_across_heads: freqs_cos / freqs_sin must both be [1, S, 1, 128]")
    if freqs_cos.shape[0] != 1 or freqs_cos.shape[2] != 1 or freqs_cos.shape[3] != HD.value:
        raise ValueError(
            f"qk_rmsnorm_rope_across_heads: freqs must be [1, S, 1, {HD.value}], got {tuple(freqs_cos.shape)}"
        )
    if not (freqs_cos.is_floating_point() and freqs_sin.is_floating_point()):
        raise ValueError("qk_rmsnorm_rope_across_heads: freqs must be floating point")
    if qkv.shape[0] % freqs_cos.shape[1] != 0:
        raise ValueError(
            f"qk_rmsnorm_rope_across_heads: T={qkv.shape[0]} is not a multiple of S={freqs_cos.shape[1]}"
        )
