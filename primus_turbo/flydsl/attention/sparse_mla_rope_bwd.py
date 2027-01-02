###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Sparse-MLA backward for gfx950 with a scored RoPE tail (DeepSeek-V3.2 / GLM-5.3 form), 64 heads.

Two stages, in balanced token chunks: (1) a 4-wave fused dQ + per-slot dKV-contribution (interm) kernel
in 160 KiB LDS that eliminates all P/dS HBM traffic and duplicate Q/dO reads; (2) a stream-overlapped
index sort and a 7-wave segmented gather-reduce of interm per kv row into fp32 dKV, then a cast to bf16.
Columns 512..575 of dQ and dKV carry the score term only, with fp32 delta-rounding correction on dQ_rope.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

import primus_turbo.common.envs as envs
from primus_turbo.flydsl.utils import buffer_ops

LOG2E = 1.4426950408889634
_LOG2E = LOG2E
_QDO_AUX = 3
_CHUNK_GRAIN = 256

# Scratch bytes per (token, slot) pair: interm_nope (512 bf16) + interm_rope (64 bf16).
# Fusing dQ + interm removes the P and dS scratch buffers (-256 B/slot vs the 3-stage layout).
_SLOT_SCRATCH_BYTES = 576 * 2


def is_rope_bwd_supported() -> bool:
    """True when the installed FlyDSL has the APIs these kernels use (0.3.x and 0.5.x do)."""
    return (
        T is not None and hasattr(rocdl, "cdna4") and hasattr(fx, "struct") and hasattr(fx, "SharedAllocator")
    )


_KERNEL_CACHE = {}
_AUX_STREAMS = {}


def _build_bwd_kernels(H: int, D_V: int, D_QK: int):
    assert H == 64 and D_V == 512 and D_QK == 576
    D_ROPE = D_QK - D_V
    assert D_ROPE == 64

    @fx.struct
    class FusedRoPEShared:
        k0_lds: fx.Array[fx.BFloat16, 64 * D_V, 16]  # 64 KB: Phase-0 Q, K[64,512], interm Q, epilogue dQ
        do_lds: fx.Array[fx.BFloat16, 64 * D_V, 16]  # 64 KB: permanent 3-bit XOR-swizzled dO[64,512]
        dsp_lds: fx.Array[fx.BFloat16, 2 * 64 * 64, 16]  # 16 KB: dS[64,64] + P[64,64]
        kr_lds: fx.Array[fx.BFloat16, 64 * 64, 16]
        epi_lds: fx.Array[
            fx.BFloat16, 4 * 16 * 64, 16
        ]  #  8 KB: 4 waves x [16,64] Interm NT-store staging (total 152 KB)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _bwd_fused_rope_kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        O: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dQ: fx.Tensor,
        Interm: fx.Tensor,
        Interm_rope: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        scale: fx.Float32,
        fill_empty: fx.Int32,
        num_kv: fx.Int32,
    ):
        """4-wave (1 wave/SIMD = 512 vec regs/wave, 152 KB LDS, 0 spills) B_K=64 fused dQ + dKV_interm kernel.

        Eliminates all P/dS HBM traffic and the second Q/dO HBM read:
        - do_lds (64 KB) holds 3-bit XOR-swizzled dO permanently.
        - Register-only shuffle_xor Phase-0 delta reduction + depth-2 PV tr16 + pipelined Interm tr16.
        """
        v8bf_ty = Vec.make_type(8, fx.BFloat16)

        lds = fx.SharedAllocator().allocate(FusedRoPEShared).peek()
        k0_ptr = lds.k0_lds.ptr
        do_lds_ptr = lds.do_lds.ptr
        ds_lds_ptr = lds.dsp_lds.ptr
        p_lds_ptr = lds.dsp_lds.ptr + 64 * 64
        kr0_ptr = lds.kr_lds.ptr
        epi_lds_ptr = lds.epi_lds.ptr

        tid = fx.Int32(gpu.thread_idx.x)
        local_t = t_chunk - 1 - fx.Int32(gpu.block_idx.x)
        tok64 = fx.Int64(t_start + local_t)

        wave = tid // 64
        lane = tid % 64
        lane_row = lane % 16
        lane_grp = lane // 16
        r_in8 = lane // 8
        c_in64 = (lane % 8) * 8

        dq_tok = fx.get_iter(dQ) + tok64 * (H * D_QK)
        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        lse_tok = fx.get_iter(LSE) + tok64 * H
        delta_tok = fx.get_iter(Delta) + tok64 * H
        inope_tok_bytes = fx.Int64(K_len) * fx.Int64(D_V * 2)
        irope_tok_bytes = fx.Int64(K_len) * fx.Int64(64 * 2)
        inope_rsrc = buffer_ops.create_buffer_resource(
            Interm,
            max_size=False,
            num_records_bytes=inope_tok_bytes,
            base_byte_offset=fx.Int64(local_t) * inope_tok_bytes,
        )
        irope_rsrc = buffer_ops.create_buffer_resource(
            Interm_rope,
            max_size=False,
            num_records_bytes=irope_tok_bytes,
            base_byte_offset=fx.Int64(local_t) * irope_tok_bytes,
        )

        # Per-token Q/dO/O buffer resources: these rows are read once per token, so they go
        # through the buffer descriptor with the streaming cache policy (keeping KV cached).
        v4i32_ty = Vec.make_type(4, fx.Int32)
        q_tok_bytes = H * D_QK * 2
        d_tok_bytes = H * D_V * 2
        q_rsrc = buffer_ops.create_buffer_resource(
            Q,
            max_size=False,
            num_records_bytes=fx.Int64(q_tok_bytes),
            base_byte_offset=tok64 * fx.Int64(q_tok_bytes),
        )
        do_rsrc = buffer_ops.create_buffer_resource(
            dO,
            max_size=False,
            num_records_bytes=fx.Int64(d_tok_bytes),
            base_byte_offset=tok64 * fx.Int64(d_tok_bytes),
        )
        o_rsrc = buffer_ops.create_buffer_resource(
            O,
            max_size=False,
            num_records_bytes=fx.Int64(d_tok_bytes),
            base_byte_offset=tok64 * fx.Int64(d_tok_bytes),
        )

        zero_f = fx.Float32(0.0)
        zero_v4f = fx.full(4, 0.0, fx.Float32)
        c_log2e = fx.Float32(_LOG2E)
        lse_floor = fx.Float32(-3.0e38)

        # Phase 0: 2x8 burst coalesced load of Q, dO, NT O; register-only shuffle_xor delta reduction
        delta_h = zero_f
        for r2 in range(0, 2):
            r_base = fx.Int32(r2) * 8
            h_qr = wave * 16 + r_base + r_in8
            qv_rope = Vec(
                rocdl.raw_ptr_buffer_load(
                    v4i32_ty, q_rsrc, (h_qr * D_QK + D_V + c_in64) * 2, fx.Int32(0), aux=_QDO_AUX
                )
            ).bitcast(fx.BFloat16)
            swz_qr = (((h_qr & 1) ^ ((h_qr >> 3) & 1)) * 16) ^ (((h_qr >> 1) & 1) * 32)
            fx.ptr_store(qv_rope, kr0_ptr + (h_qr * 64 + (c_in64 ^ swz_qr)))
            qvs = [None] * 8
            dovs = [None] * 8
            ovs = [None] * 8
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                qvs[ru] = Vec(
                    rocdl.raw_ptr_buffer_load(
                        v4i32_ty, q_rsrc, (h_row * D_QK + lane * 8) * 2, fx.Int32(0), aux=_QDO_AUX
                    )
                ).bitcast(fx.BFloat16)
                dovs[ru] = Vec(
                    rocdl.raw_ptr_buffer_load(
                        v4i32_ty, do_rsrc, (h_row * D_V + lane * 8) * 2, fx.Int32(0), aux=_QDO_AUX
                    )
                ).bitcast(fx.BFloat16)
                ovs[ru] = Vec(
                    rocdl.raw_ptr_buffer_load(
                        v4i32_ty, o_rsrc, (h_row * D_V + lane * 8) * 2, fx.Int32(0), aux=_QDO_AUX
                    )
                ).bitcast(fx.BFloat16)
            p_sums = [None] * 8
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                swz_h = (
                    ((h_row & 3) * 16) ^ ((((h_row >> 2) ^ (h_row >> 3)) & 1) * 64) ^ (((h_row >> 4) & 1) * 8)
                )
                swz_col = (lane * 8) ^ swz_h
                fx.ptr_store(qvs[ru], k0_ptr + (h_row * D_V + swz_col))
                fx.ptr_store(dovs[ru], do_lds_ptr + (h_row * D_V + swz_col))
                p_sum = zero_f
                for i in range_constexpr(8):
                    p_sum = p_sum + ovs[ru][i].to(fx.Float32) * dovs[ru][i].to(fx.Float32)
                for xor_s in range_constexpr(6):
                    p_sum = p_sum + fx.gpu.shuffle_xor(p_sum, 32 >> xor_s, 64)
                p_sums[ru] = p_sum
                delta_h = (lane_row == (r_base + ru)).select(p_sum, delta_h)
            # One exec-guarded store block per r2 half instead of one branch per head: no
            # control-flow edge between the 8 independent shuffle_xor chains, so the
            # scheduler can overlap their ds_swizzle latency and waits.
            if lane == 0:
                for ru in range_constexpr(8):
                    fx.ptr_store(p_sums[ru], delta_tok + fx.Int64(wave * 16 + r_base + ru))

        k_chk0 = fx.Int32(-1)
        if lane < K_len:
            k_chk0 = fx.ptr_load(topk_tok + fx.Int64(lane))
        k_chk1 = fx.Int32(-1)
        if (64 + lane) < K_len:
            k_chk1 = fx.ptr_load(topk_tok + fx.Int64(64 + lane))
        vmask0 = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(k_chk0 >= 0).ir_value()))

        h_own = wave * 16 + lane_row
        lse_raw = fx.ptr_load(lse_tok + fx.Int64(h_own))
        lse_h = (lse_raw > lse_floor).select(lse_raw, lse_floor)
        swz3_own = ((h_own & 3) * 16) ^ ((((h_own >> 2) ^ (h_own >> 3)) & 1) * 64) ^ (((h_own >> 4) & 1) * 8)
        q_reg = [
            fx.ptr_load(k0_ptr + (h_own * D_V + ((ds_i * 32 + lane_grp * 8) ^ swz3_own)), result_type=v8bf_ty)
            for ds_i in range_constexpr(16)
        ]
        q_rope_reg = [
            fx.ptr_load(
                kr0_ptr
                + (
                    h_own * 64
                    + (
                        (rs * 32 + lane_grp * 8)
                        ^ (((h_own & 1) ^ ((h_own >> 3) & 1)) * 16 ^ (((h_own >> 1) & 1) * 32))
                    )
                ),
                result_type=v8bf_ty,
            )
            for rs in range_constexpr(2)
        ]
        do_base4 = [
            do_lds_ptr + (h_own * D_V + ((s * 32 + lane_grp * 8) ^ swz3_own)) for s in range_constexpr(4)
        ]

        gpu.barrier()

        num_k64 = (K_len + 63) // 64
        k_r0 = (lane_row // 4) * 8 + (lane_row % 4)
        swz_k0 = ((k_r0 & 3) * 16) ^ (((k_r0 >> 3) & 1) * 64) ^ (((k_r0 >> 4) & 1) * 8)
        s_off0 = [k_r0 * D_V + ((s * 32 + lane_grp * 8) ^ swz_k0) for s in range_constexpr(4)]
        swz_kr0 = (((k_r0 & 1) ^ ((k_r0 >> 3) & 1)) * 16) ^ (((k_r0 >> 1) & 1) * 32)
        sr_off0 = [k_r0 * 64 + ((s * 32 + lane_grp * 8) ^ swz_kr0) for s in range_constexpr(2)]

        tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)
        tr_layout = fx.make_layout(4, 1)
        tr_r0 = lane_grp * 8 + (lane_row // 4)
        tr_r1 = tr_r0 + 4
        tr_swz0 = ((tr_r0 & 3) * 16) ^ (((tr_r0 >> 3) & 1) * 64) ^ (((tr_r0 >> 4) & 1) * 8)
        tr_swz1 = tr_swz0 ^ 64
        tr_c_lane = (lane_row % 4) * 4
        dq_off0 = [tr_r0 * D_V + ((d * 16 + tr_c_lane) ^ tr_swz0) for d in range_constexpr(8)]
        tr_swz_r0 = (((tr_r0 & 1) ^ ((tr_r0 >> 3) & 1)) * 16) ^ (((tr_r0 >> 1) & 1) * 32)
        dqr_off0 = [tr_r0 * 64 + ((d * 16 + tr_c_lane) ^ tr_swz_r0) for d in range_constexpr(4)]

        scale_log2e = scale * c_log2e
        neg_lse_log2e = (zero_f - lse_h) * c_log2e
        neg_scale_delta = (zero_f - scale) * delta_h

        dsp_r_swz = ((lane_row >> 1) & 7) * 8
        dsp_r0_c = (lane_grp * 8) ^ dsp_r_swz
        dsp_r1_c = (32 + lane_grp * 8) ^ dsp_r_swz
        wave_epi = epi_lds_ptr + wave * (16 * 64)
        epi_r_in_8 = lane // 8
        epi_c_in_64 = (lane % 8) * 8

        # K-tile prefetch: async global -> LDS DMA through a bounded buffer resource over the
        # num_kv-row KV tensor. The 16-byte chunk a lane writes is fixed to its lane id, so the
        # 3-bit XOR swizzle the S/dP and dQ readers expect (chunk_lds = chunk_global ^ swz(lk),
        # swz(lk) = ((lk & 3) << 1) ^ ((((lk >> 2) ^ (lk >> 3)) & 1) << 3) ^ ((lk >> 4) & 1)) is
        # applied to the global source column instead. lk = r_step * 4 + wave, so the wave term is
        # loop-invariant and the r_step term is a compile-time constant.
        num_kv_bytes = num_kv * fx.Int32(D_QK * 2)
        kv_rsrc = buffer_ops.create_buffer_resource(KV, max_size=False, num_records_bytes=num_kv_bytes)
        lds_ptr_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16)
        k0_lds_i32 = fx.Int32(fx.ptrtoint(k0_ptr))
        kr0_lds_i32 = fx.Int32(fx.ptrtoint(kr0_ptr))
        swz_kr_dma0 = (r_in8 & 3) * 16
        col_kr_dma0 = (D_V + (c_in64 ^ swz_kr_dma0)) * 2
        col_kr_dma1 = (D_V + (c_in64 ^ (swz_kr_dma0 ^ 16))) * 2
        row_bytes_i32 = fx.Int32(D_QK * 2)
        wave_s = fx.Int32(rocdl.readfirstlane(T.i32, wave.ir_value()))
        lane_swz = lane ^ ((wave_s & fx.Int32(3)) << fx.Int32(1))

        def _issue_k_dma(idx_vec):
            # Pre-scale the per-lane slot index once in the vector domain (a negative -1 gives an
            # unsigned byte offset past num_kv_bytes; the hardware zero-fills it and never forms an
            # address from the index), so each of the 16 DMAs only needs a readlane of the finished
            # byte offset instead of a scalar mul/cmp/cselect chain on the issue path.
            soff_lane = (idx_vec >= 0).select(idx_vec * row_bytes_i32, num_kv_bytes)
            for r_step in range_constexpr(16):
                lk = wave_s + r_step * 4
                soff = fx.Int32(rocdl.readlane(T.i32, soff_lane, lk))
                sl = (((r_step ^ (r_step >> 1)) & 1) << 3) ^ ((r_step >> 2) & 1)
                voff = (lane_swz ^ fx.Int32(sl)) << fx.Int32(4)
                dst_p = fx.inttoptr(lds_ptr_ty, k0_lds_i32 + lk * (D_V * 2)).llvm_ptr
                rocdl.raw_ptr_buffer_load_lds(kv_rsrc, dst_p, fx.Int32(16), voff, soff, fx.Int32(0), 0)
            for r_step_r in range_constexpr(2):
                lk_r = wave * 16 + r_step_r * 8 + r_in8
                nkr_r = fx.Int32(rocdl.ds_bpermute(T.i32, (lk_r * 4).ir_value(), idx_vec.ir_value()))
                col_b = col_kr_dma0 if const_expr(r_step_r == 0) else col_kr_dma1
                voff_r = (nkr_r >= 0).select(nkr_r * row_bytes_i32 + col_b, num_kv_bytes)
                dst_pr = fx.inttoptr(lds_ptr_ty, kr0_lds_i32 + (wave * 16 + r_step_r * 8) * (64 * 2)).llvm_ptr
                rocdl.raw_ptr_buffer_load_lds(
                    kv_rsrc, dst_pr, fx.Int32(16), voff_r, fx.Int32(0), fx.Int32(0), 0
                )

        # Prologue: tile 0's K rows (k0_lds is free once Phase 0 has read Q out of it).
        if ((vmask0 != fx.Int64(0)) | (fill_empty != 0)) & (K_len > 0):
            _issue_k_dma(k_chk0)
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)

        dq_init = [zero_v4f for _ in range_constexpr(40)] + [zero_f, vmask0, k_chk1]
        for kt, st in range(0, num_k64, 1, init=dq_init):
            dq_acc = [st[i] for i in range_constexpr(36)]
            pk_rope_acc = [st[36 + i] for i in range_constexpr(4)]
            pdp_acc = [fx.Float32(st[40])]
            vmask = fx.Int64(st[41])
            idx_next = fx.Int32(st[42])
            tile_start = fx.Int32(kt) * 64
            next_start = tile_start + 64
            # A tile whose slots are all -1 stores zeros when it runs. The closed-form dKV kernels read
            # every slot without reading topk_indices, so their callers set fill_empty.
            will_run = (vmask != fx.Int64(0)) | (fill_empty != 0)
            # 1. This tile's K rows were prefetched into k0_lds at the end of the previous tile (or in
            # the prologue). Counted wait so the 8 dh=1 Interm stores of the previous tile (issued
            # after the DMA) stay in flight; in-order completion guarantees the 16 DMAs landed.
            if will_run:
                rocdl.s_waitcnt(vmcnt=8, lgkmcnt=0)
                rocdl.s_barrier()
            nvmask = fx.Int64(0)
            nnk_chk = fx.Int32(-1)

            if will_run:
                nnk_chk = fx.Int32(-1)
                nn_slot = next_start + 64 + lane
                if nn_slot < K_len:
                    nnk_chk = fx.ptr_load(topk_tok + fx.Int64(nn_slot))

                # 2. Per k32 half: S, dP -> softmax -> dS/P into dsp_lds -> dQ += dS @ K
                k_off_0 = 0
                k_off_1 = 32 * D_V
                kr_off_0 = 0
                kr_off_1 = 32 * 64

                def _load_k_tr(d_idx, k_off_kh, kr_off_kh):
                    if const_expr(d_idx < 32):
                        col_hi_off = (d_idx // 8) * 128 + k_off_kh
                        d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(
                            tr_atom, fx.make_view(k0_ptr + (dq_off0[d_idx % 8] + col_hi_off), tr_layout), d0_v
                        )
                        fx.copy(
                            tr_atom,
                            fx.make_view(
                                k0_ptr + (dq_off0[(d_idx % 8) ^ 4] + (4 * D_V + col_hi_off)), tr_layout
                            ),
                            d1_v,
                        )
                        return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))
                    else:
                        ri = d_idx - 32
                        d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, fx.make_view(kr0_ptr + (dqr_off0[ri] + kr_off_kh), tr_layout), d0_v)
                        fx.copy(
                            tr_atom,
                            fx.make_view(kr0_ptr + (dqr_off0[ri] + (4 * 64 + kr_off_kh)), tr_layout),
                            d1_v,
                        )
                        return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

                # ---- Stage A: S0 & dP0 (kh = 0, 68 MFMAs) ----
                s0_0, dp0_0 = zero_v4f, zero_v4f
                s1_0, dp1_0 = zero_v4f, zero_v4f
                kv0_c = fx.ptr_load(k0_ptr + (s_off0[0] + k_off_0), result_type=v8bf_ty)
                kv1_c = fx.ptr_load(k0_ptr + (s_off0[2] + (4 * D_V + k_off_0)), result_type=v8bf_ty)
                dov_c = fx.ptr_load(do_base4[0], result_type=v8bf_ty)
                for d_step in range_constexpr(18):
                    if const_expr(d_step < 15):
                        dn = d_step + 1
                        d_hi_off = (dn // 4) * 128 + k_off_0
                        kv0_n = fx.ptr_load(k0_ptr + (s_off0[dn % 4] + d_hi_off), result_type=v8bf_ty)
                        kv1_n = fx.ptr_load(
                            k0_ptr + (s_off0[(dn % 4) ^ 2] + (4 * D_V + d_hi_off)), result_type=v8bf_ty
                        )
                        dov_n = fx.ptr_load(do_base4[dn % 4] + (dn // 4) * 128, result_type=v8bf_ty)
                    elif const_expr(d_step < 17):
                        rs_n = d_step - 15
                        kv0_n = fx.ptr_load(kr0_ptr + (sr_off0[rs_n] + kr_off_0), result_type=v8bf_ty)
                        kv1_n = fx.ptr_load(
                            kr0_ptr + (sr_off0[rs_n] + (4 * 64 + kr_off_0)), result_type=v8bf_ty
                        )
                    if const_expr(d_step < 16):
                        qv = q_reg[d_step]
                        dov_u = dov_c
                        s0_0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, qv, s0_0]))
                        dp0_0 = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, dov_u, dp0_0])
                        )
                        s1_0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, qv, s1_0]))
                        dp1_0 = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, dov_u, dp1_0])
                        )
                    else:
                        qrv = q_rope_reg[d_step - 16]
                        s0_0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, qrv, s0_0]))
                        s1_0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, qrv, s1_0]))
                    if const_expr(d_step < 17):
                        kv0_c, kv1_c = kv0_n, kv1_n
                        if const_expr(d_step < 15):
                            dov_c = dov_n

                # ---- Stage B: S1 & dP1 (kh = 1, 68 MFMAs) OVERLAPPED with Softmax0 + dsp_lds writes! ----
                vm8_0 = fx.Int32(vmask) >> (lane_grp * 8)
                ds0_elems = [None] * 8
                p0_elems = [None] * 8
                s0_1, dp0_1 = zero_v4f, zero_v4f
                s1_1, dp1_1 = zero_v4f, zero_v4f
                kv0_c = fx.ptr_load(k0_ptr + (s_off0[0] + k_off_1), result_type=v8bf_ty)
                kv1_c = fx.ptr_load(k0_ptr + (s_off0[2] + (4 * D_V + k_off_1)), result_type=v8bf_ty)
                dov_c = fx.ptr_load(do_base4[0], result_type=v8bf_ty)
                for d_step in range_constexpr(18):
                    if const_expr(d_step < 15):
                        dn = d_step + 1
                        d_hi_off = (dn // 4) * 128 + k_off_1
                        kv0_n = fx.ptr_load(k0_ptr + (s_off0[dn % 4] + d_hi_off), result_type=v8bf_ty)
                        kv1_n = fx.ptr_load(
                            k0_ptr + (s_off0[(dn % 4) ^ 2] + (4 * D_V + d_hi_off)), result_type=v8bf_ty
                        )
                        dov_n = fx.ptr_load(do_base4[dn % 4] + (dn // 4) * 128, result_type=v8bf_ty)
                    elif const_expr(d_step < 17):
                        rs_n = d_step - 15
                        kv0_n = fx.ptr_load(kr0_ptr + (sr_off0[rs_n] + kr_off_1), result_type=v8bf_ty)
                        kv1_n = fx.ptr_load(
                            kr0_ptr + (sr_off0[rs_n] + (4 * 64 + kr_off_1)), result_type=v8bf_ty
                        )
                    if const_expr(d_step < 16):
                        qv = q_reg[d_step]
                        dov_u = dov_c
                        s0_1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, qv, s0_1]))
                        dp0_1 = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, dov_u, dp0_1])
                        )
                        s1_1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, qv, s1_1]))
                        dp1_1 = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, dov_u, dp1_1])
                        )
                    else:
                        qrv = q_rope_reg[d_step - 16]
                        s0_1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, qrv, s0_1]))
                        s1_1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, qrv, s1_1]))

                    # Hide 1 element of Softmax0 + dsp_lds writes per d_step behind S1/dP1 MFMAs!
                    if const_expr(d_step < 4):
                        e = d_step
                        kl0 = lane_grp * 8 + e
                        v0_b = (vm8_0 & (1 << e)) != 0
                        p0_v = v0_b.select(
                            fx.Float32(
                                rocdl.exp2(T.f32, fx.fma(s0_0[e], scale_log2e, neg_lse_log2e).ir_value())
                            ),
                            zero_f,
                        )
                        ds0_bf = (p0_v * fx.fma(dp0_0[e], scale, neg_scale_delta)).to(fx.BFloat16)
                        p0_bf = p0_v.to(fx.BFloat16)
                        p0_elems[e] = p0_bf
                        ds0_elems[e] = ds0_bf
                        pdp_acc[0] = fx.fma(p0_v, dp0_0[e], pdp_acc[0])
                        h_swz0 = h_own ^ (((kl0 >> 1) & 7) * 8)
                        fx.ptr_store(ds0_bf, ds_lds_ptr + (kl0 * 64 + h_swz0))
                        fx.ptr_store(p0_bf, p_lds_ptr + (kl0 * 64 + h_swz0))
                    elif const_expr(d_step < 8):
                        e = d_step - 4
                        kl1 = lane_grp * 8 + 4 + e
                        v1_b = (vm8_0 & (1 << (4 + e))) != 0
                        p1_v = v1_b.select(
                            fx.Float32(
                                rocdl.exp2(T.f32, fx.fma(s1_0[e], scale_log2e, neg_lse_log2e).ir_value())
                            ),
                            zero_f,
                        )
                        ds1_bf = (p1_v * fx.fma(dp1_0[e], scale, neg_scale_delta)).to(fx.BFloat16)
                        p1_bf = p1_v.to(fx.BFloat16)
                        p0_elems[4 + e] = p1_bf
                        ds0_elems[4 + e] = ds1_bf
                        pdp_acc[0] = fx.fma(p1_v, dp1_0[e], pdp_acc[0])
                        h_swz1 = h_own ^ (((kl1 >> 1) & 7) * 8)
                        fx.ptr_store(ds1_bf, ds_lds_ptr + (kl1 * 64 + h_swz1))
                        fx.ptr_store(p1_bf, p_lds_ptr + (kl1 * 64 + h_swz1))

                    if const_expr(d_step < 17):
                        kv0_c, kv1_c = kv0_n, kv1_n
                        if const_expr(d_step < 15):
                            dov_c = dov_n
                ds0_a = Vec.from_elements(ds0_elems, fx.BFloat16)
                p0_a = Vec.from_elements(p0_elems, fx.BFloat16)

                # ---- Stage C: dQ0 (kh = 0, 36 MFMAs) OVERLAPPED with Softmax1 + dsp_lds writes! ----
                vm8_1 = fx.Int32(vmask >> fx.Int64(32)) >> (lane_grp * 8)
                ds1_elems = [None] * 8
                p1_elems = [None] * 8
                b_cur = _load_k_tr(0, k_off_0, kr_off_0)
                b_nxt1 = _load_k_tr(1, k_off_0, kr_off_0)
                for d_blk in range_constexpr(36):
                    if const_expr(d_blk < 34):
                        b_nxt2 = _load_k_tr(d_blk + 2, k_off_0, kr_off_0)
                    dq_acc[d_blk] = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [ds0_a, b_cur, dq_acc[d_blk]])
                    )
                    if const_expr(d_blk >= 32):
                        pk_rope_acc[d_blk - 32] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [p0_a, b_cur, pk_rope_acc[d_blk - 32]]
                            )
                        )

                    if const_expr(d_blk < 16 and (d_blk % 2 == 0)):
                        idx_e = d_blk // 2
                        if const_expr(idx_e < 4):
                            e = idx_e
                            kl0 = 32 + lane_grp * 8 + e
                            v0_b = (vm8_1 & (1 << e)) != 0
                            p0_v = v0_b.select(
                                fx.Float32(
                                    rocdl.exp2(T.f32, fx.fma(s0_1[e], scale_log2e, neg_lse_log2e).ir_value())
                                ),
                                zero_f,
                            )
                            ds0_bf = (p0_v * fx.fma(dp0_1[e], scale, neg_scale_delta)).to(fx.BFloat16)
                            p0_bf = p0_v.to(fx.BFloat16)
                            p1_elems[e] = p0_bf
                            ds1_elems[e] = ds0_bf
                            pdp_acc[0] = fx.fma(p0_v, dp0_1[e], pdp_acc[0])
                            h_swz0 = h_own ^ (((kl0 >> 1) & 7) * 8)
                            fx.ptr_store(ds0_bf, ds_lds_ptr + (kl0 * 64 + h_swz0))
                            fx.ptr_store(p0_bf, p_lds_ptr + (kl0 * 64 + h_swz0))
                        else:
                            e = idx_e - 4
                            kl1 = 32 + lane_grp * 8 + 4 + e
                            v1_b = (vm8_1 & (1 << (4 + e))) != 0
                            p1_v = v1_b.select(
                                fx.Float32(
                                    rocdl.exp2(T.f32, fx.fma(s1_1[e], scale_log2e, neg_lse_log2e).ir_value())
                                ),
                                zero_f,
                            )
                            ds1_bf = (p1_v * fx.fma(dp1_1[e], scale, neg_scale_delta)).to(fx.BFloat16)
                            p1_bf = p1_v.to(fx.BFloat16)
                            p1_elems[4 + e] = p1_bf
                            ds1_elems[4 + e] = ds1_bf
                            pdp_acc[0] = fx.fma(p1_v, dp1_1[e], pdp_acc[0])
                            h_swz1 = h_own ^ (((kl1 >> 1) & 7) * 8)
                            fx.ptr_store(ds1_bf, ds_lds_ptr + (kl1 * 64 + h_swz1))
                            fx.ptr_store(p1_bf, p_lds_ptr + (kl1 * 64 + h_swz1))

                    if const_expr(d_blk < 35):
                        b_cur = b_nxt1
                    if const_expr(d_blk < 34):
                        b_nxt1 = b_nxt2
                ds1_a = Vec.from_elements(ds1_elems, fx.BFloat16)
                p1_a = Vec.from_elements(p1_elems, fx.BFloat16)

                # ---- Stage D: dQ1 (kh = 1, 36 MFMAs) ----
                b_cur = _load_k_tr(0, k_off_1, kr_off_1)
                b_nxt1 = _load_k_tr(1, k_off_1, kr_off_1)
                for d_blk in range_constexpr(36):
                    if const_expr(d_blk < 34):
                        b_nxt2 = _load_k_tr(d_blk + 2, k_off_1, kr_off_1)
                    dq_acc[d_blk] = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [ds1_a, b_cur, dq_acc[d_blk]])
                    )
                    if const_expr(d_blk >= 32):
                        pk_rope_acc[d_blk - 32] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [p1_a, b_cur, pk_rope_acc[d_blk - 32]]
                            )
                        )
                    if const_expr(d_blk < 35):
                        b_cur = b_nxt1
                    if const_expr(d_blk < 34):
                        b_nxt1 = b_nxt2

                # 3. Stage register-resident q_reg into k0_ptr (do_lds already permanent)
                gpu.barrier()
                swz_kr_own = (((h_own & 1) ^ ((h_own >> 3) & 1)) * 16) ^ (((h_own >> 1) & 1) * 32)
                for ds_i in range_constexpr(16):
                    d0 = ds_i * 32 + lane_grp * 8
                    fx.ptr_store(q_reg[ds_i], k0_ptr + (h_own * D_V + (d0 ^ swz3_own)))
                for rs in range_constexpr(2):
                    d0 = rs * 32 + lane_grp * 8
                    fx.ptr_store(q_rope_reg[rs], kr0_ptr + (h_own * 64 + (d0 ^ swz_kr_own)))
                gpu.barrier()
                # Next tile's slot mask, computed here (before the dh=0 stores are issued) so the
                # compiler's wait for the topk load only drains ops that are already a third of a
                # tile old instead of the freshly issued dh=1 stores.
                nvmask = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(idx_next >= 0).ir_value()))

                # 4. Interm[64, 512] = dS^T @ Q + P^T @ dO (2 x 64-dim halves/wave).
                # Per-kb loop: the four 16-col tiles of one 16-slot kb are accumulated by 4 groups
                # of 4 independent MFMAs, staged into the wave-private LDS buffer, read back and
                # stored.  The 16 global stores of a tile are thus spread over the 128-MFMA dh
                # stretch (2 stores per 16 MFMAs) instead of issued in two 8-store bursts, and the
                # read-back latency of a kb is hidden behind the next kb's MFMAs (the two v8
                # values stay in registers for one iteration).
                epi_r0_off = epi_r_in_8 * 64 + (((lane % 8) ^ ((epi_r_in_8 >> 1) & 7)) * 8)
                epi_r1_off = (8 + epi_r_in_8) * 64 + (((lane % 8) ^ (((8 + epi_r_in_8) >> 1) & 7)) * 8)

                def _read_and_swap_epi():
                    v0 = fx.ptr_load(wave_epi + epi_r0_off, result_type=v8bf_ty).bitcast(fx.Int32)  # noqa: B023
                    v1 = fx.ptr_load(wave_epi + epi_r1_off, result_type=v8bf_ty).bitcast(fx.Int32)  # noqa: B023
                    return v0, v1

                # ---- Full-line 128B coalesced Interm_rope FIRST (wave w handles kb = w x ALL 64 cols!) ----
                def _load_tr_rope_col(d_blk, h_off):
                    col_raw = d_blk * 16 + tr_c_lane
                    d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(
                        tr_atom,
                        fx.make_view(kr0_ptr + (tr_r0 * 64 + (col_raw ^ tr_swz_r0) + h_off), tr_layout),
                        d0_v,
                    )
                    fx.copy(
                        tr_atom,
                        fx.make_view(kr0_ptr + (tr_r1 * 64 + (col_raw ^ tr_swz_r0) + h_off), tr_layout),
                        d1_v,
                    )
                    return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

                ds0_r = fx.ptr_load(
                    ds_lds_ptr + ((wave * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty
                )
                ds1_r = fx.ptr_load(
                    ds_lds_ptr + ((wave * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty
                )
                acc_r = [zero_v4f for _ in range_constexpr(4)]
                for d_blk in range_constexpr(4):
                    qr0_d = _load_tr_rope_col(d_blk, 0)
                    acc_r[d_blk] = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [qr0_d, ds0_r, acc_r[d_blk]])
                    )
                for d_blk in range_constexpr(4):
                    qr1_d = _load_tr_rope_col(d_blk, 32 * 64)
                    acc_r[d_blk] = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [qr1_d, ds1_r, acc_r[d_blk]])
                    )
                for d_blk in range_constexpr(4):
                    v = acc_r[d_blk]
                    epi_chunk = (d_blk * 2 + (lane_grp >> 1)) ^ ((lane_row >> 1) & 7)
                    epi_col = epi_chunk * 8 + (lane_grp & 1) * 4
                    fx.ptr_store(
                        Vec.from_elements([v[0], v[1], v[2], v[3]], fx.Float32).to(fx.BFloat16),
                        wave_epi + (lane_row * 64 + epi_col),
                    )

                # ---- Interm_nope[64, 512]: 2 x 64-col dh halves, 1-step pipelined epi + smooth 128B NT buffer_store ----
                for dh in range_constexpr(2):
                    d_wave_base = wave * 128 + dh * 64
                    h_off1 = 32 * D_V

                    def _load_tr(base_ptr, d_blk, h_off=0, d_wave_base=d_wave_base):
                        col_raw = d_wave_base + d_blk * 16 + tr_c_lane
                        d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(
                            tr_atom,
                            fx.make_view(base_ptr + (tr_r0 * D_V + (col_raw ^ tr_swz0) + h_off), tr_layout),
                            d0_v,
                        )
                        fx.copy(
                            tr_atom,
                            fx.make_view(base_ptr + (tr_r1 * D_V + (col_raw ^ tr_swz1) + h_off), tr_layout),
                            d1_v,
                        )
                        return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

                    def _ld_dsp(kb):
                        return (
                            fx.ptr_load(
                                ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty
                            ),
                            fx.ptr_load(
                                p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty
                            ),
                            fx.ptr_load(
                                ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty
                            ),
                            fx.ptr_load(
                                p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty
                            ),
                        )

                    ds0, p0, ds1, p1 = _ld_dsp(0)
                    qf0 = [_load_tr(k0_ptr, d, 0) for d in range_constexpr(4)]
                    dof0 = [_load_tr(do_lds_ptr, d, 0) for d in range_constexpr(4)]
                    qf1 = [_load_tr(k0_ptr, d, h_off1) for d in range_constexpr(4)]
                    dof1 = [_load_tr(do_lds_ptr, d, h_off1) for d in range_constexpr(4)]

                    if const_expr(dh == 1):
                        # BOTH k0_lds AND kr0_lds are 100% dead! Fire ALL 18 async K DMAs for tile (kt+1)!
                        gpu.barrier()
                        if (next_start < K_len) & ((nvmask != fx.Int64(0)) | (fill_empty != 0)):
                            _issue_k_dma(idx_next)

                    def _emit_nope_store(v0_i4, v1_i4, kb_idx):
                        k0 = tile_start + kb_idx * 16 + epi_r_in_8  # noqa: B023
                        voff0 = (k0 * D_V + d_wave_base + epi_c_in_64) * 2  # noqa: B023
                        voff1 = ((k0 + 8) * D_V + d_wave_base + epi_c_in_64) * 2  # noqa: B023
                        buffer_ops.buffer_store(
                            v0_i4, inope_rsrc, voff0, cache_modifier=2, offset_is_bytes=True
                        )
                        buffer_ops.buffer_store(
                            v1_i4, inope_rsrc, voff1, cache_modifier=2, offset_is_bytes=True
                        )

                    for kb in range_constexpr(4):
                        acc = [zero_v4f for _ in range_constexpr(4)]
                        for d_blk in range_constexpr(4):
                            acc[d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [qf0[d_blk], ds0, acc[d_blk]])
                            )
                        if const_expr(kb > 0 or dh == 0):
                            pv0, pv1 = _read_and_swap_epi()
                        for d_blk in range_constexpr(4):
                            acc[d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [dof0[d_blk], p0, acc[d_blk]])
                            )
                        for d_blk in range_constexpr(4):
                            acc[d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [qf1[d_blk], ds1, acc[d_blk]])
                            )
                        if const_expr(kb > 0):
                            _emit_nope_store(pv0, pv1, kb - 1)
                        elif const_expr(dh == 0):
                            kr0_row = tile_start + wave * 16 + epi_r_in_8
                            buffer_ops.buffer_store(
                                pv0,
                                irope_rsrc,
                                (kr0_row * 64 + epi_c_in_64) * 2,
                                cache_modifier=2,
                                offset_is_bytes=True,
                            )
                            buffer_ops.buffer_store(
                                pv1,
                                irope_rsrc,
                                ((kr0_row + 8) * 64 + epi_c_in_64) * 2,
                                cache_modifier=2,
                                offset_is_bytes=True,
                            )
                        for d_blk in range_constexpr(4):
                            acc[d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [dof1[d_blk], p1, acc[d_blk]])
                            )
                        if const_expr(kb < 3):
                            n_ds0, n_p0, n_ds1, n_p1 = _ld_dsp(kb + 1)
                        for d_blk in range_constexpr(4):
                            v = acc[d_blk]
                            epi_chunk = (d_blk * 2 + (lane_grp >> 1)) ^ ((lane_row >> 1) & 7)
                            epi_col = epi_chunk * 8 + (lane_grp & 1) * 4
                            fx.ptr_store(
                                Vec.from_elements([v[0], v[1], v[2], v[3]], fx.Float32).to(fx.BFloat16),
                                wave_epi + (lane_row * 64 + epi_col),
                            )
                        if const_expr(kb < 3):
                            ds0, p0, ds1, p1 = n_ds0, n_p0, n_ds1, n_p1

                    pv0, pv1 = _read_and_swap_epi()
                    _emit_nope_store(pv0, pv1, 3)
            else:
                nnk_chk = fx.Int32(-1)
                nn_slot = next_start + 64 + lane
                if nn_slot < K_len:
                    nnk_chk = fx.ptr_load(topk_tok + fx.Int64(nn_slot))
                nvmask = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(idx_next >= 0).ir_value()))
                if (next_start < K_len) & ((nvmask != fx.Int64(0)) | (fill_empty != 0)):
                    _issue_k_dma(idx_next)
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)

            final_st = yield dq_acc + pk_rope_acc + [pdp_acc[0], nvmask, nnk_chk]

        # Epilogue: bank-conflict-free swizzled wave-private dQ_nope + dQ_rope staging -> 128B full-line NT stores
        gpu.barrier()
        wave_dq_epi = k0_ptr + wave * (16 * D_V)
        dq_epi_swz = lane_grp * 16
        for d_sub in range_constexpr(32):
            v = final_st[d_sub]
            d_col_swz = (d_sub * 16 + lane_row) ^ dq_epi_swz
            b01 = Vec.from_elements([v[0], v[1]], fx.Float32).to(fx.BFloat16)
            b23 = Vec.from_elements([v[2], v[3]], fx.Float32).to(fx.BFloat16)
            h0 = lane_grp * 4
            fx.ptr_store(b01[0], wave_dq_epi + (h0 * D_V + d_col_swz))
            fx.ptr_store(b01[1], wave_dq_epi + ((h0 + 1) * D_V + d_col_swz))
            fx.ptr_store(b23[0], wave_dq_epi + ((h0 + 2) * D_V + d_col_swz))
            fx.ptr_store(b23[1], wave_dq_epi + ((h0 + 3) * D_V + d_col_swz))
        for r_step in range_constexpr(16):
            r_col_swz = (lane * 8) ^ (((r_step >> 2) & 3) * 16)
            v8 = fx.ptr_load(wave_dq_epi + (r_step * D_V + r_col_swz), result_type=v8bf_ty)
            fx.generic_store(dq_tok + fx.Int64((wave * 16 + r_step) * D_QK + lane * 8), v8, nontemporal=True)

        pdp_h = fx.Float32(final_st[40])
        pdp_h = pdp_h + gpu.shuffle_xor(pdp_h, 16, 64)
        pdp_h = pdp_h + gpu.shuffle_xor(pdp_h, 32, 64)
        corr_h = zero_f - neg_scale_delta - scale * pdp_h
        corr_bits = Vec.from_elements([corr_h], fx.Float32).bitcast(fx.Int32)[0]
        corr = [
            Vec.from_elements(
                [
                    fx.Int32(
                        rocdl.ds_bpermute(T.i32, ((lane_grp * 4 + e) * 4).ir_value(), corr_bits.ir_value())
                    )
                ],
                fx.Int32,
            ).bitcast(fx.Float32)[0]
            for e in range_constexpr(4)
        ]

        wave_dqr_epi = kr0_ptr + wave * (16 * 64)
        for d_sub in range_constexpr(4):
            v_acc = final_st[32 + d_sub]
            pk = final_st[36 + d_sub]
            v = [fx.fma(corr[e], pk[e], v_acc[e]) for e in range_constexpr(4)]
            d_col_swz = (d_sub * 16 + lane_row) ^ dq_epi_swz
            b01 = Vec.from_elements([v[0], v[1]], fx.Float32).to(fx.BFloat16)
            b23 = Vec.from_elements([v[2], v[3]], fx.Float32).to(fx.BFloat16)
            h0 = lane_grp * 4
            fx.ptr_store(b01[0], wave_dqr_epi + (h0 * 64 + d_col_swz))
            fx.ptr_store(b01[1], wave_dqr_epi + ((h0 + 1) * 64 + d_col_swz))
            fx.ptr_store(b23[0], wave_dqr_epi + ((h0 + 2) * 64 + d_col_swz))
            fx.ptr_store(b23[1], wave_dqr_epi + ((h0 + 3) * 64 + d_col_swz))
        for r2 in range_constexpr(2):
            h_local = r2 * 8 + r_in8
            c_swz_r = c_in64 ^ (((h_local >> 2) & 3) * 16)
            v8 = fx.ptr_load(wave_dqr_epi + (h_local * 64 + c_swz_r), result_type=v8bf_ty)
            fx.generic_store(
                dq_tok + fx.Int64((wave * 16 + h_local) * D_QK + D_V + c_in64), v8, nontemporal=True
            )

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _prep_i16_key_kernel(
        TopK: fx.Tensor,
        Key16: fx.Tensor,
        N_total: fx.Int32,
        bias: fx.Int32,
        clamp_zero: fx.Int32,
    ):
        v4i32_ty = Vec.make_type(4, fx.Int32)
        idx = (fx.Int32(gpu.block_idx.x) * 256 + fx.Int32(gpu.thread_idx.x)) * 4
        if idx + 4 <= N_total:
            v = fx.ptr_load(fx.get_iter(TopK) + fx.Int64(idx), result_type=v4i32_ty)
            elems = []
            for i in range_constexpr(4):
                x = v[i]
                if clamp_zero != 0:
                    x = (x < 0).select(fx.Int32(0), x)
                elems.append((x - bias).to(fx.Int16))
            fx.ptr_store(Vec.from_elements(elems, fx.Int16), fx.get_iter(Key16) + fx.Int64(idx))
        else:
            for i in range_constexpr(4):
                j = idx + i
                if j < N_total:
                    x = fx.ptr_load(fx.get_iter(TopK) + fx.Int64(j))
                    if clamp_zero != 0:
                        x = (x < 0).select(fx.Int32(0), x)
                    fx.ptr_store((x - bias).to(fx.Int16), fx.get_iter(Key16) + fx.Int64(j))

    def _make_gather_kernel(use_i16_sv: bool, clamp_zero: bool, rev_bid: bool = True):
        @flyc.kernel(known_block_size=[64, 1, 1])
        def _dkv_segmented_gather_kernel(
            Interm_nope: fx.Tensor,
            Interm_rope: fx.Tensor,
            SortedKV: fx.Tensor,
            InvData: fx.Tensor,
            TopK_flat: fx.Tensor,
            dKV_f32: fx.Tensor,
            N_total: fx.Int32,
            g_tile: fx.Int32,
            n_blocks: fx.Int32,
            is_first_chunk: fx.Int32,
            kv_bias: fx.Int32,
        ):
            """Sum the interm rows of each kv row, in the order of the sorted indices, into the fp32 dKV."""
            v4f_ty = Vec.make_type(4, fx.Float32)

            bid = (
                (n_blocks - 1 - fx.Int32(gpu.block_idx.x))
                if const_expr(rev_bid)
                else fx.Int32(gpu.block_idx.x)
            )
            lane = fx.Int32(gpu.thread_idx.x)

            start = bid * g_tile
            end = start + g_tile
            if end > N_total:
                end = N_total

            if start < end:
                sv_base = fx.get_iter(SortedKV)
                id_base = fx.get_iter(InvData)
                tk_base = fx.get_iter(TopK_flat)
                inope_base = fx.get_iter(Interm_nope)
                irope_base = fx.get_iter(Interm_rope)
                dkv_base = fx.get_iter(dKV_f32)

                def load_kv(idx_i32):
                    v = fx.ptr_load(sv_base + fx.Int64(idx_i32))
                    if const_expr(use_i16_sv):
                        return v.to(fx.Int32) + kv_bias
                    else:
                        return v

                last_kv = load_kv(end - 1)
                if last_kv >= 0:
                    prev_kv = fx.Int32(-1)
                    if start > 0:
                        prev_kv = load_kv(start - 1)
                    next_kv = fx.Int32(-1)
                    if end < N_total:
                        next_kv = load_kv(end)

                    zero_f = fx.Float32(0.0)
                    d_off = fx.Int64(lane * 8)
                    dkv_off_r = fx.Int64(D_V + lane * 8)

                    pos = start
                    cur_kv = fx.Int32(-1)
                    a0, a1, a2, a3 = zero_f, zero_f, zero_f, zero_f
                    a4, a5, a6, a7 = zero_f, zero_f, zero_f, zero_f
                    r0, r1, r2, r3 = zero_f, zero_f, zero_f, zero_f
                    r4, r5, r6, r7 = zero_f, zero_f, zero_f, zero_f

                    while pos < end:
                        kv0 = load_kv(pos)
                        if kv0 < 0:
                            pos = pos + 1
                        else:
                            if kv0 != cur_kv:
                                if cur_kv >= 0:
                                    row_base = dkv_base + fx.Int64(cur_kv) * D_QK
                                    row_ptr = row_base + d_off
                                    is_boundary = (cur_kv == prev_kv) | (cur_kv == next_kv)
                                    if is_boundary:
                                        fx.llvm.atomic_add(row_ptr + 0, a0, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 1, a1, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 2, a2, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 3, a3, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 4, a4, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 5, a5, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 6, a6, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 7, a7, syncscope="agent")
                                        if lane < 8:
                                            rptr = row_base + dkv_off_r
                                            fx.llvm.atomic_add(rptr + 0, r0, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 1, r1, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 2, r2, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 3, r3, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 4, r4, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 5, r5, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 6, r6, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 7, r7, syncscope="agent")
                                    else:
                                        if is_first_chunk != 0:
                                            fx.ptr_store(
                                                Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr
                                            )
                                            fx.ptr_store(
                                                Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4
                                            )
                                            if lane < 8:
                                                rptr = row_base + dkv_off_r
                                                fx.ptr_store(
                                                    Vec.from_elements([r0, r1, r2, r3], fx.Float32), rptr
                                                )
                                                fx.ptr_store(
                                                    Vec.from_elements([r4, r5, r6, r7], fx.Float32), rptr + 4
                                                )
                                        else:
                                            old0 = fx.ptr_load(row_ptr, result_type=v4f_ty)
                                            old1 = fx.ptr_load(row_ptr + 4, result_type=v4f_ty)
                                            fx.ptr_store(
                                                Vec.from_elements(
                                                    [old0[0] + a0, old0[1] + a1, old0[2] + a2, old0[3] + a3],
                                                    fx.Float32,
                                                ),
                                                row_ptr,
                                            )
                                            fx.ptr_store(
                                                Vec.from_elements(
                                                    [old1[0] + a4, old1[1] + a5, old1[2] + a6, old1[3] + a7],
                                                    fx.Float32,
                                                ),
                                                row_ptr + 4,
                                            )
                                            if lane < 8:
                                                rptr = row_base + dkv_off_r
                                                rold0 = fx.ptr_load(rptr, result_type=v4f_ty)
                                                rold1 = fx.ptr_load(rptr + 4, result_type=v4f_ty)
                                                fx.ptr_store(
                                                    Vec.from_elements(
                                                        [
                                                            rold0[0] + r0,
                                                            rold0[1] + r1,
                                                            rold0[2] + r2,
                                                            rold0[3] + r3,
                                                        ],
                                                        fx.Float32,
                                                    ),
                                                    rptr,
                                                )
                                                fx.ptr_store(
                                                    Vec.from_elements(
                                                        [
                                                            rold1[0] + r4,
                                                            rold1[1] + r5,
                                                            rold1[2] + r6,
                                                            rold1[3] + r7,
                                                        ],
                                                        fx.Float32,
                                                    ),
                                                    rptr + 4,
                                                )
                                cur_kv = kv0
                                a0, a1, a2, a3 = zero_f, zero_f, zero_f, zero_f
                                a4, a5, a6, a7 = zero_f, zero_f, zero_f, zero_f
                                r0, r1, r2, r3 = zero_f, zero_f, zero_f, zero_f
                                r4, r5, r6, r7 = zero_f, zero_f, zero_f, zero_f

                            do_cz = fx.Int32(0)
                            if const_expr(clamp_zero):
                                if cur_kv == 0:
                                    do_cz = fx.Int32(1)
                            if do_cz != 0:
                                can64_skip = fx.Int32(0)
                                if pos + 64 <= end:
                                    if load_kv(pos + 63) == 0:
                                        s_p = fx.ptr_load(id_base + fx.Int64(pos + lane))
                                        is_v = fx.ptr_load(tk_base + fx.Int64(s_p)) >= 0
                                        vm = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(is_v).ir_value()))
                                        if vm == fx.Int64(0):
                                            can64_skip = fx.Int32(1)
                                if can64_skip != 0:
                                    pos = pos + 64
                                else:
                                    s0 = fx.ptr_load(id_base + fx.Int64(pos))
                                    if fx.ptr_load(tk_base + fx.Int64(s0)) >= 0:
                                        v0 = fx.generic_load(
                                            inope_base + fx.Int64(s0) * D_V + d_off,
                                            dtype=fx.BFloat16,
                                            count=8,
                                            nontemporal=True,
                                        )
                                        a0 = a0 + v0[0].to(fx.Float32)
                                        a1 = a1 + v0[1].to(fx.Float32)
                                        a2 = a2 + v0[2].to(fx.Float32)
                                        a3 = a3 + v0[3].to(fx.Float32)
                                        a4 = a4 + v0[4].to(fx.Float32)
                                        a5 = a5 + v0[5].to(fx.Float32)
                                        a6 = a6 + v0[6].to(fx.Float32)
                                        a7 = a7 + v0[7].to(fx.Float32)
                                        if lane < 8:
                                            v0_r = fx.generic_load(
                                                irope_base + fx.Int64(s0) * D_ROPE + d_off,
                                                dtype=fx.BFloat16,
                                                count=8,
                                                nontemporal=True,
                                            )
                                            r0 = r0 + v0_r[0].to(fx.Float32)
                                            r1 = r1 + v0_r[1].to(fx.Float32)
                                            r2 = r2 + v0_r[2].to(fx.Float32)
                                            r3 = r3 + v0_r[3].to(fx.Float32)
                                            r4 = r4 + v0_r[4].to(fx.Float32)
                                            r5 = r5 + v0_r[5].to(fx.Float32)
                                            r6 = r6 + v0_r[6].to(fx.Float32)
                                            r7 = r7 + v0_r[7].to(fx.Float32)
                                    pos = pos + 1
                            else:
                                can8 = fx.Int32(0)
                                if pos + 8 <= end:
                                    if load_kv(pos + 7) == cur_kv:
                                        can8 = fx.Int32(1)
                                if can8 != 0:
                                    s_lane = fx.Int32(0)
                                    if lane < 8:
                                        s_lane = fx.ptr_load(id_base + fx.Int64(pos + lane))
                                    ss = [
                                        fx.Int32(rocdl.readlane(T.i32, s_lane, u)) for u in range_constexpr(8)
                                    ]
                                    rs = [
                                        fx.generic_load(
                                            inope_base + fx.Int64(ss[u]) * D_V + d_off,
                                            dtype=fx.BFloat16,
                                            count=8,
                                            nontemporal=True,
                                        )
                                        for u in range_constexpr(8)
                                    ]
                                    rocdl.sched_barrier(0)
                                    if lane < 8:
                                        rs_r = [
                                            fx.generic_load(
                                                irope_base + fx.Int64(ss[u]) * D_ROPE + d_off,
                                                dtype=fx.BFloat16,
                                                count=8,
                                                nontemporal=True,
                                            )
                                            for u in range_constexpr(8)
                                        ]
                                        for u in range_constexpr(8):
                                            r0 = r0 + rs_r[u][0].to(fx.Float32)
                                            r1 = r1 + rs_r[u][1].to(fx.Float32)
                                            r2 = r2 + rs_r[u][2].to(fx.Float32)
                                            r3 = r3 + rs_r[u][3].to(fx.Float32)
                                            r4 = r4 + rs_r[u][4].to(fx.Float32)
                                            r5 = r5 + rs_r[u][5].to(fx.Float32)
                                            r6 = r6 + rs_r[u][6].to(fx.Float32)
                                            r7 = r7 + rs_r[u][7].to(fx.Float32)
                                    for u in range_constexpr(8):
                                        a0 = a0 + rs[u][0].to(fx.Float32)
                                        a1 = a1 + rs[u][1].to(fx.Float32)
                                        a2 = a2 + rs[u][2].to(fx.Float32)
                                        a3 = a3 + rs[u][3].to(fx.Float32)
                                        a4 = a4 + rs[u][4].to(fx.Float32)
                                        a5 = a5 + rs[u][5].to(fx.Float32)
                                        a6 = a6 + rs[u][6].to(fx.Float32)
                                        a7 = a7 + rs[u][7].to(fx.Float32)
                                    pos = pos + 8
                                else:
                                    can4 = fx.Int32(0)
                                    if pos + 4 <= end:
                                        if load_kv(pos + 3) == cur_kv:
                                            can4 = fx.Int32(1)
                                    if can4 != 0:
                                        s_lane = fx.Int32(0)
                                        if lane < 4:
                                            s_lane = fx.ptr_load(id_base + fx.Int64(pos + lane))
                                        ss = [
                                            fx.Int32(rocdl.readlane(T.i32, s_lane, u))
                                            for u in range_constexpr(4)
                                        ]
                                        rs = [
                                            fx.generic_load(
                                                inope_base + fx.Int64(ss[u]) * D_V + d_off,
                                                dtype=fx.BFloat16,
                                                count=8,
                                                nontemporal=True,
                                            )
                                            for u in range_constexpr(4)
                                        ]
                                        if lane < 8:
                                            rs_r = [
                                                fx.generic_load(
                                                    irope_base + fx.Int64(ss[u]) * D_ROPE + d_off,
                                                    dtype=fx.BFloat16,
                                                    count=8,
                                                    nontemporal=True,
                                                )
                                                for u in range_constexpr(4)
                                            ]
                                            for u in range_constexpr(4):
                                                r0 = r0 + rs_r[u][0].to(fx.Float32)
                                                r1 = r1 + rs_r[u][1].to(fx.Float32)
                                                r2 = r2 + rs_r[u][2].to(fx.Float32)
                                                r3 = r3 + rs_r[u][3].to(fx.Float32)
                                                r4 = r4 + rs_r[u][4].to(fx.Float32)
                                                r5 = r5 + rs_r[u][5].to(fx.Float32)
                                                r6 = r6 + rs_r[u][6].to(fx.Float32)
                                                r7 = r7 + rs_r[u][7].to(fx.Float32)
                                        for u in range_constexpr(4):
                                            a0 = a0 + rs[u][0].to(fx.Float32)
                                            a1 = a1 + rs[u][1].to(fx.Float32)
                                            a2 = a2 + rs[u][2].to(fx.Float32)
                                            a3 = a3 + rs[u][3].to(fx.Float32)
                                            a4 = a4 + rs[u][4].to(fx.Float32)
                                            a5 = a5 + rs[u][5].to(fx.Float32)
                                            a6 = a6 + rs[u][6].to(fx.Float32)
                                            a7 = a7 + rs[u][7].to(fx.Float32)
                                        pos = pos + 4
                                    else:
                                        s0 = fx.ptr_load(id_base + fx.Int64(pos))
                                        v0 = fx.generic_load(
                                            inope_base + fx.Int64(s0) * D_V + d_off,
                                            dtype=fx.BFloat16,
                                            count=8,
                                            nontemporal=True,
                                        )
                                        a0 = a0 + v0[0].to(fx.Float32)
                                        a1 = a1 + v0[1].to(fx.Float32)
                                        a2 = a2 + v0[2].to(fx.Float32)
                                        a3 = a3 + v0[3].to(fx.Float32)
                                        a4 = a4 + v0[4].to(fx.Float32)
                                        a5 = a5 + v0[5].to(fx.Float32)
                                        a6 = a6 + v0[6].to(fx.Float32)
                                        a7 = a7 + v0[7].to(fx.Float32)
                                        if lane < 8:
                                            v0_r = fx.generic_load(
                                                irope_base + fx.Int64(s0) * D_ROPE + d_off,
                                                dtype=fx.BFloat16,
                                                count=8,
                                                nontemporal=True,
                                            )
                                            r0 = r0 + v0_r[0].to(fx.Float32)
                                            r1 = r1 + v0_r[1].to(fx.Float32)
                                            r2 = r2 + v0_r[2].to(fx.Float32)
                                            r3 = r3 + v0_r[3].to(fx.Float32)
                                            r4 = r4 + v0_r[4].to(fx.Float32)
                                            r5 = r5 + v0_r[5].to(fx.Float32)
                                            r6 = r6 + v0_r[6].to(fx.Float32)
                                            r7 = r7 + v0_r[7].to(fx.Float32)
                                        pos = pos + 1

                    if cur_kv >= 0:
                        row_base = dkv_base + fx.Int64(cur_kv) * D_QK
                        row_ptr = row_base + d_off
                        is_boundary = (cur_kv == prev_kv) | (cur_kv == next_kv)
                        if is_boundary:
                            fx.llvm.atomic_add(row_ptr + 0, a0, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 1, a1, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 2, a2, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 3, a3, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 4, a4, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 5, a5, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 6, a6, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 7, a7, syncscope="agent")
                            if lane < 8:
                                rptr = row_base + dkv_off_r
                                fx.llvm.atomic_add(rptr + 0, r0, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 1, r1, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 2, r2, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 3, r3, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 4, r4, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 5, r5, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 6, r6, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 7, r7, syncscope="agent")
                        else:
                            if is_first_chunk != 0:
                                fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr)
                                fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4)
                                if lane < 8:
                                    rptr = row_base + dkv_off_r
                                    fx.ptr_store(Vec.from_elements([r0, r1, r2, r3], fx.Float32), rptr)
                                    fx.ptr_store(Vec.from_elements([r4, r5, r6, r7], fx.Float32), rptr + 4)
                            else:
                                old0 = fx.ptr_load(row_ptr, result_type=v4f_ty)
                                old1 = fx.ptr_load(row_ptr + 4, result_type=v4f_ty)
                                fx.ptr_store(
                                    Vec.from_elements(
                                        [old0[0] + a0, old0[1] + a1, old0[2] + a2, old0[3] + a3], fx.Float32
                                    ),
                                    row_ptr,
                                )
                                fx.ptr_store(
                                    Vec.from_elements(
                                        [old1[0] + a4, old1[1] + a5, old1[2] + a6, old1[3] + a7], fx.Float32
                                    ),
                                    row_ptr + 4,
                                )
                                if lane < 8:
                                    rptr = row_base + dkv_off_r
                                    rold0 = fx.ptr_load(rptr, result_type=v4f_ty)
                                    rold1 = fx.ptr_load(rptr + 4, result_type=v4f_ty)
                                    fx.ptr_store(
                                        Vec.from_elements(
                                            [rold0[0] + r0, rold0[1] + r1, rold0[2] + r2, rold0[3] + r3],
                                            fx.Float32,
                                        ),
                                        rptr,
                                    )
                                    fx.ptr_store(
                                        Vec.from_elements(
                                            [rold1[0] + r4, rold1[1] + r5, rold1[2] + r6, rold1[3] + r7],
                                            fx.Float32,
                                        ),
                                        rptr + 4,
                                    )

        @flyc.jit
        def _launch_g(
            Interm_nope: fx.Tensor,
            Interm_rope: fx.Tensor,
            SortedKV: fx.Tensor,
            InvData: fx.Tensor,
            TopK_flat: fx.Tensor,
            dKV_f32: fx.Tensor,
            N_total: fx.Int32,
            g_tile: fx.Int32,
            is_first_chunk: fx.Int32,
            kv_bias: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            n_blocks = (N_total + g_tile - 1) // g_tile
            _dkv_segmented_gather_kernel(
                Interm_nope,
                Interm_rope,
                SortedKV,
                InvData,
                TopK_flat,
                dKV_f32,
                N_total,
                g_tile,
                n_blocks,
                is_first_chunk,
                kv_bias,
            ).launch(grid=(n_blocks, 1, 1), block=(64, 1, 1), stream=stream)

        return _launch_g

    launch_gather_i16 = _make_gather_kernel(use_i16_sv=True, clamp_zero=False, rev_bid=True)
    launch_gather_i16_cz = _make_gather_kernel(use_i16_sv=True, clamp_zero=True, rev_bid=False)
    launch_gather_i32 = _make_gather_kernel(use_i16_sv=False, clamp_zero=False, rev_bid=True)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _dkv_cast_zero_rope_kernel(
        dKV_f32: fx.Tensor,
        dKV_out: fx.Tensor,
    ):
        v2f_ty = Vec.make_type(2, fx.Float32)
        row = fx.Int64(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        src_base = fx.get_iter(dKV_f32) + row * D_QK
        dst_base = fx.get_iter(dKV_out) + row * D_QK
        vf = fx.ptr_load(src_base + fx.Int64(tid * 2), result_type=v2f_ty)
        vbf = Vec.from_elements([vf[0].to(fx.BFloat16), vf[1].to(fx.BFloat16)], fx.BFloat16)
        fx.ptr_store(vbf, dst_base + fx.Int64(tid * 2))
        if tid < (D_ROPE // 2):
            vfr = fx.ptr_load(src_base + fx.Int64(D_V + tid * 2), result_type=v2f_ty)
            vbfr = Vec.from_elements([vfr[0].to(fx.BFloat16), vfr[1].to(fx.BFloat16)], fx.BFloat16)
            fx.ptr_store(vbfr, dst_base + fx.Int64(D_V + tid * 2))

    @fx.struct
    class SinkShared:
        red: fx.Array[fx.Float32, 256, 16]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _dsink_reduce_kernel(
        Sink: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dSink: fx.Tensor,
        T_len: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SinkShared).peek()
        red_ptr = lds.red.ptr
        h = fx.Int32(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        sink_h = fx.ptr_load(fx.get_iter(Sink) + fx.Int64(h))
        lse_base = fx.get_iter(LSE)
        delta_base = fx.get_iter(Delta)
        c_log2e = fx.Float32(LOG2E)

        num_steps = (T_len + 255) // 256
        acc_init = [fx.Float32(0.0)]
        for st, state in range(0, num_steps, 1, init=acc_init):
            t_idx = fx.Int32(st) * 256 + tid
            acc = state[0]
            if t_idx < T_len:
                off = fx.Int64(t_idx) * H + fx.Int64(h)
                lse_v = fx.ptr_load(lse_base + off)
                del_v = fx.ptr_load(delta_base + off)
                arg = (sink_h - lse_v) * c_log2e
                p_s = fx.Float32(rocdl.exp2(T.f32, arg.ir_value()))
                acc = acc - p_s * del_v
            acc_final = yield [acc]

        fx.ptr_store(acc_final, red_ptr + tid)
        gpu.barrier()
        for stride in range_constexpr(8):
            s = 128 >> stride
            if tid < s:
                v = fx.ptr_load(red_ptr + tid) + fx.ptr_load(red_ptr + (tid + s))
                fx.ptr_store(v, red_ptr + tid)
            gpu.barrier()
        if tid == 0:
            fx.ptr_store(fx.ptr_load(red_ptr), fx.get_iter(dSink) + fx.Int64(h))

    @flyc.jit
    def launch_fused(
        Q: fx.Tensor,
        KV: fx.Tensor,
        O: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dQ: fx.Tensor,
        Interm_nope: fx.Tensor,
        Interm_rope: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        scale: fx.Float32,
        fill_empty: fx.Int32,
        num_kv: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_fused_rope_kernel(
            Q,
            KV,
            O,
            dO,
            TopK,
            LSE,
            Delta,
            dQ,
            Interm_nope,
            Interm_rope,
            t_start,
            t_chunk,
            K_len,
            scale,
            fill_empty,
            num_kv,
        ).launch(grid=(t_chunk, 1, 1), block=(256, 1, 1), stream=stream)

    @flyc.jit
    def launch_prep_i16(
        TopK: fx.Tensor,
        Key16: fx.Tensor,
        N_total: fx.Int32,
        bias: fx.Int32,
        clamp_zero: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        n_blocks = (N_total + 1023) // 1024
        _prep_i16_key_kernel(TopK, Key16, N_total, bias, clamp_zero).launch(
            grid=(n_blocks, 1, 1), block=(256, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_cast(
        dKV_f32: fx.Tensor,
        dKV_out: fx.Tensor,
        num_kv: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dkv_cast_zero_rope_kernel(dKV_f32, dKV_out).launch(
            grid=(num_kv, 1, 1), block=(256, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_dsink(
        Sink: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dSink: fx.Tensor,
        T_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dsink_reduce_kernel(Sink, LSE, Delta, dSink, T_len).launch(
            grid=(H, 1, 1), block=(256, 1, 1), stream=stream
        )

    return (
        launch_fused,
        launch_prep_i16,
        launch_gather_i16,
        launch_gather_i16_cz,
        launch_gather_i32,
        launch_cast,
        launch_dsink,
    )


def _get_entry(H, D_V, D_QK, device):
    key = (H, D_V, D_QK, device.index)
    entry = _KERNEL_CACHE.get(key)
    if entry is None:
        (
            launch_fused,
            launch_prep_i16,
            launch_gather_i16,
            launch_gather_i16_cz,
            launch_gather_i32,
            launch_cast,
            launch_dsink,
        ) = _build_bwd_kernels(H, D_V, D_QK)
        entry = {
            "launch_fused": launch_fused,
            "launch_prep_i16": launch_prep_i16,
            "launch_gather_i16": launch_gather_i16,
            "launch_gather_i16_cz": launch_gather_i16_cz,
            "launch_gather_i32": launch_gather_i32,
            "launch_cast": launch_cast,
            "launch_dsink": launch_dsink,
            "fused": None,
            "prep_i16": None,
            "gather_i16": None,
            "gather_i16_cz": None,
            "gather_i32": None,
            "cast": None,
            "dsink": None,
        }
        _KERNEL_CACHE[key] = entry
    return entry


def _run_or_compile(entry, name, args):
    fn = entry[name]
    if fn is None:
        entry[name] = flyc.compile(entry["launch_" + name], *args)
    else:
        fn(*args)


def sparse_mla_rope_bwd_flydsl(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None):
    """Returns (dq, dkv, d_sink): dq like q, dkv like kv, d_sink (H,) fp32 or None.

    The tokens are processed in balanced chunks whose per-slot interm scratch fits
    PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB; one token's slots are the smallest chunk."""
    assert q.is_contiguous() and kv.is_contiguous() and o.is_contiguous() and do.is_contiguous()
    assert topk_indices.is_contiguous() and lse.is_contiguous()
    assert q.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16 and topk_indices.dtype == torch.int32
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    D_ROPE = D_QK - D_V
    K_len = topk_indices.shape[1]
    assert K_len % 64 == 0, "topk must be a multiple of 64 (pad with -1)"
    assert o.shape == (T_len, H, D_V) and do.shape == o.shape and lse.shape == (T_len, H)
    if attn_sink is not None:
        assert attn_sink.dtype == torch.float32 and attn_sink.shape == (H,) and attn_sink.is_contiguous()
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)

    kv_orig_shape = kv.shape
    kv_2d = kv.reshape(-1, D_QK)
    num_kv = kv_2d.shape[0]
    dev = q.device
    if T_len == 0:
        d_sink0 = None if attn_sink is None else torch.zeros_like(attn_sink)
        return torch.empty_like(q), torch.zeros_like(kv), d_sink0

    dq = torch.empty_like(q)
    dkv_f32 = torch.empty((num_kv, D_QK), dtype=torch.float32, device=dev)
    dkv_2d = torch.empty((num_kv, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)

    scratch_bytes = envs.PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB << 20
    t_chunk_cap = max(1, min(T_len, scratch_bytes // (K_len * _SLOT_SCRATCH_BYTES)))
    n_chunks = (T_len + t_chunk_cap - 1) // t_chunk_cap
    t_chunk_max = (T_len + n_chunks - 1) // n_chunks
    if t_chunk_max >= _CHUNK_GRAIN and t_chunk_cap >= _CHUNK_GRAIN:
        t_chunk_max = min(t_chunk_cap, ((t_chunk_max + _CHUNK_GRAIN - 1) // _CHUNK_GRAIN) * _CHUNK_GRAIN)

    interm_nope = torch.empty((t_chunk_max, K_len, D_V), dtype=torch.bfloat16, device=dev)
    interm_rope = torch.empty((t_chunk_max, K_len, D_ROPE), dtype=torch.bfloat16, device=dev)

    main_s = torch.cuda.current_stream(dev)
    aux_s = _AUX_STREAMS.get(dev)
    if aux_s is None:
        aux_s = torch.cuda.Stream(device=dev)
        _AUX_STREAMS[dev] = aux_s

    stream = fx.Stream(main_s)
    aux_fx_stream = fx.Stream(aux_s)
    entry = _get_entry(H, D_V, D_QK, dev)

    if num_kv <= 32768:
        sort_mode = "i16"
        kv_bias = 0
        clamp_zero = 0
        gather_key = "gather_i16"
    elif num_kv <= 65535:
        sort_mode = "i16"
        kv_bias = 32767
        clamp_zero = 0
        gather_key = "gather_i16"
    elif num_kv == 65536:
        sort_mode = "i16"
        kv_bias = 32768
        clamp_zero = 1
        gather_key = "gather_i16_cz"
    else:
        sort_mode = "i32"
        kv_bias = 0
        clamp_zero = 0
        gather_key = "gather_i32"

    key16_buf = (
        torch.empty((t_chunk_max * K_len,), dtype=torch.int16, device=dev) if sort_mode == "i16" else None
    )
    d_sink = torch.empty((H,), dtype=torch.float32, device=dev) if attn_sink is not None else None
    dsink_launched_aux = False

    for chunk_idx, t_start in enumerate(range(0, T_len, t_chunk_max)):
        t_chunk = min(t_chunk_max, T_len - t_start)
        is_last_chunk = (t_start + t_chunk) >= T_len
        inope_slice = interm_nope[:t_chunk]
        irope_slice = interm_rope[:t_chunk]

        n_total = t_chunk * K_len
        flat_topk = topk_indices[t_start : t_start + t_chunk].reshape(-1)
        ovl_mode = "fused" if n_total >= 512 * 1024 else "none"

        if sort_mode == "i16" and entry["prep_i16"] is None and ovl_mode != "none":
            key16_slice = key16_buf[:n_total]
            _run_or_compile(entry, "prep_i16", (flat_topk, key16_slice, n_total, kv_bias, clamp_zero, stream))
            prep_done_on_main = True
        else:
            prep_done_on_main = False

        def _launch_aux_sort():
            aux_s.wait_stream(main_s)
            with torch.cuda.stream(aux_s):
                if chunk_idx == 0:  # noqa: B023
                    dkv_f32.zero_()
                if sort_mode == "i16":
                    key16_slice = key16_buf[:n_total]  # noqa: B023
                    if not prep_done_on_main:  # noqa: B023
                        entry["prep_i16"](flat_topk, key16_slice, n_total, kv_bias, clamp_zero, aux_fx_stream)  # noqa: B023
                    s_kv, s_i64 = torch.sort(key16_slice)
                else:
                    s_kv, s_i64 = torch.sort(flat_topk)  # noqa: B023
                i_data = s_i64.to(torch.int32)
            if chunk_idx == 0:  # noqa: B023
                dkv_f32.record_stream(aux_s)
            flat_topk.record_stream(aux_s)  # noqa: B023
            if key16_buf is not None:
                key16_buf.record_stream(aux_s)
            return s_kv, i_data

        if ovl_mode == "fused":
            sorted_kv, inv_data = _launch_aux_sort()
        elif chunk_idx == 0:
            dkv_f32.zero_()

        _run_or_compile(
            entry,
            "fused",
            (
                q,
                kv_2d,
                o,
                do,
                topk_indices,
                lse,
                delta,
                dq,
                inope_slice,
                irope_slice,
                t_start,
                t_chunk,
                K_len,
                float(scale),
                0,
                num_kv,
                stream,
            ),
        )

        if ovl_mode != "none":
            main_s.wait_stream(aux_s)
            sorted_kv.record_stream(main_s)
            inv_data.record_stream(main_s)
        else:
            if sort_mode == "i16":
                key16_slice = key16_buf[:n_total]
                _run_or_compile(
                    entry, "prep_i16", (flat_topk, key16_slice, n_total, kv_bias, clamp_zero, stream)
                )
                sorted_kv, si64 = torch.sort(key16_slice)
            else:
                sorted_kv, si64 = torch.sort(flat_topk)
            inv_data = si64.to(torch.int32)

        if is_last_chunk and attn_sink is not None and entry["dsink"] is not None:
            aux_s.wait_stream(main_s)
            entry["dsink"](attn_sink, lse, delta, d_sink, T_len, aux_fx_stream)
            d_sink.record_stream(aux_s)
            delta.record_stream(aux_s)
            dsink_launched_aux = True

        g_tile = 1024 if n_total >= 24 * 1024 * 1024 else (512 if n_total >= 4 * 1024 * 1024 else 256)
        _run_or_compile(
            entry,
            gather_key,
            (
                inope_slice,
                irope_slice,
                sorted_kv,
                inv_data,
                flat_topk,
                dkv_f32,
                n_total,
                g_tile,
                1 if chunk_idx == 0 else 0,
                kv_bias,
                stream,
            ),
        )

    _run_or_compile(entry, "cast", (dkv_f32, dkv_2d, num_kv, stream))

    if attn_sink is not None:
        if dsink_launched_aux:
            main_s.wait_stream(aux_s)
            d_sink.record_stream(aux_s)
        else:
            _run_or_compile(entry, "dsink", (attn_sink, lse, delta, d_sink, T_len, stream))

    return dq, dkv_2d.reshape(kv_orig_shape), d_sink
