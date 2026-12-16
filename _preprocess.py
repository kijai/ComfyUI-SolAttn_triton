"""Block summaries and routing thresholds shared by both forward kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._autotune_log import (
    AUTOTUNE_EXTRAS as _AUTOTUNE_EXTRAS,
    bucket_t as _bucket_t,
    wrap as _wrap_autotune,
)


BLOCK_SIZE = 64
# kc/vc are zero-padded to this many blocks so group tiles load unmasked;
# covers every GROUP the forward kernels autotune over.
GROUP_PAD = 64


def tau_vector(tau, heads, device):
    """Broadcast tau to the per-head vector the kernels index."""
    return torch.full((heads,), float(tau), device=device, dtype=torch.float32)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=warps, num_stages=2)
        for warps in (4, 8)
    ],
    key=["T_BUCKET"],
    **_AUTOTUNE_EXTRAS,
)
@triton.jit
def _reduce_kc_kernel(
    k_ptr,
    kc,
    T,
    T_BUCKET,
    s_b, s_t, s_h,  # k strides; last dim contiguous
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_D: tl.constexpr,
):
    d_tile, block, batch_head = (
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
    )
    batch, head = batch_head // H, batch_head % H
    block_len = tl.minimum(BLOCK, T - block * BLOCK)
    rows = block * BLOCK + tl.arange(0, BLOCK)
    offsets = d_tile * TILE_D + tl.arange(0, TILE_D)
    values = tl.load(
        k_ptr + batch * s_b + rows[:, None].to(tl.int64) * s_t + head * s_h + offsets[None, :],
        mask=(rows < T)[:, None] & (offsets < D)[None, :],
        other=0.0,
    )
    summary = tl.sum(values, axis=0) / block_len
    tl.store(
        kc + ((batch * N + block) * H + head) * D + offsets,
        summary,
        mask=offsets < D,
    )


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=warps, num_stages=2)
        for warps in (4, 8)
    ],
    key=["T_BUCKET"],
    **_AUTOTUNE_EXTRAS,
)
@triton.jit
def _reduce_vc_kernel(
    v_ptr,
    vc,
    vamax,
    T,
    T_BUCKET,
    s_b, s_t, s_h,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_D: tl.constexpr,
    WRITE_AMAX: tl.constexpr,
):
    d_tile, block, batch_head = (
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
    )
    batch, head = batch_head // H, batch_head % H
    rows = block * BLOCK + tl.arange(0, BLOCK)
    offsets = d_tile * TILE_D + tl.arange(0, TILE_D)
    values = tl.load(
        v_ptr + batch * s_b + rows[:, None].to(tl.int64) * s_t + head * s_h + offsets[None, :],
        mask=(rows < T)[:, None] & (offsets < D)[None, :],
        other=0.0,
    )
    summary = tl.sum(values, axis=0)
    tl.store(
        vc + ((batch * N + block) * H + head) * D + offsets,
        summary,
        mask=offsets < D,
    )
    if WRITE_AMAX:
        # Per-block half of the per-channel |V| max, from the load this kernel
        # already does. Masked rows read 0.0, which can never raise a max.
        tl.store(
            vamax + ((batch * N + block) * H + head) * D + offsets,
            tl.max(tl.abs(values.to(tl.float32)), axis=0),
            mask=offsets < D,
        )


@triton.autotune(
    configs=[triton.Config({}, num_warps=4, num_stages=2)],
    key=["T_BUCKET"],
    **_AUTOTUNE_EXTRAS,
)
@triton.jit
def _diag_threshold_kernel(
    q_ptr,
    kc_mean,
    kc_var_diag,
    global_threshold,
    softmax_scale,
    T,
    T_BUCKET,
    s_b, s_t, s_h,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_D: tl.constexpr,
    tau_ptr,
):
    q_block, batch_head = tl.program_id(0), tl.program_id(1)
    batch, head = batch_head // H, batch_head % H
    q_start = q_block * BLOCK
    q_len = tl.minimum(BLOCK, T - q_start).to(tl.float32)
    d_offsets = tl.arange(0, TILE_D)
    valid_d = d_offsets < D
    q_rows = q_start + tl.arange(0, BLOCK)
    q_values = tl.load(
        q_ptr + batch * s_b + q_rows[:, None].to(tl.int64) * s_t + head * s_h + d_offsets[None, :],
        mask=(q_rows < T)[:, None] & valid_d[None, :],
        other=0.0,
    )
    q_centroid = tl.sum(q_values.to(tl.float32), axis=0) / q_len
    mean_kc = tl.load(kc_mean + batch_head * D + d_offsets, mask=valid_d, other=0.0)
    var_kc = tl.load(kc_var_diag + batch_head * D + d_offsets, mask=valid_d, other=0.0)

    TAU = tl.load(tau_ptr + head)
    log2_scale = softmax_scale * 1.4426950408889634
    mean = tl.sum(q_centroid * mean_kc, axis=0) * log2_scale
    variance = tl.sum(
        q_centroid * q_centroid * var_kc, axis=0
    ) * (log2_scale * log2_scale)
    std = tl.sqrt(tl.maximum(variance, 0.0) + 1.0e-6)

    tl.store(
        global_threshold + (batch * N + q_block) * H + head,
        mean + TAU * std,
    )


_wrap_autotune(_reduce_kc_kernel, "kc reduction")
_wrap_autotune(_reduce_vc_kernel, "vc reduction")
_wrap_autotune(_diag_threshold_kernel, "routing threshold")


def _reduce_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    tokens: int | None = None,
    v_absmax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``v_absmax`` also returns V's per-(head, channel) |max|, computed from the
    load this pass already does. Getting it from ``v.abs().amax()`` instead costs
    a third full read of V plus a full-size temporary."""
    batch, padded, heads, head_dim = k.shape
    tokens = padded if tokens is None else int(tokens)
    blocks = triton.cdiv(tokens, BLOCK_SIZE)
    tile_d = min(128, triton.next_power_of_2(head_dim))
    blocks_padded = ((blocks + GROUP_PAD - 1) // GROUP_PAD) * GROUP_PAD
    kc = torch.zeros(
        (batch, blocks_padded, heads, head_dim),
        device=k.device,
        dtype=torch.bfloat16,
    )
    vc = torch.zeros_like(kc)
    t_bucket = _bucket_t(tokens)
    grid = (triton.cdiv(head_dim, tile_d), blocks, batch * heads)
    _reduce_kc_kernel[grid](
        k,
        kc,
        tokens,
        t_bucket,
        k.stride(0), k.stride(1), k.stride(2),
        blocks,
        heads,
        head_dim,
        BLOCK_SIZE,
        tile_d,
    )
    amax_partial = (
        torch.empty((batch, blocks, heads, head_dim), device=v.device, dtype=torch.float32)
        if v_absmax else None
    )
    _reduce_vc_kernel[grid](
        v,
        vc,
        amax_partial if v_absmax else vc,
        tokens,
        t_bucket,
        v.stride(0), v.stride(1), v.stride(2),
        blocks,
        heads,
        head_dim,
        BLOCK_SIZE,
        tile_d,
        v_absmax,
    )
    if v_absmax:
        # [B, blocks, H, D] -> [B, H, D]; blocks is small, so torch is fine here.
        return kc, vc, amax_partial.amax(dim=1)
    return kc, vc


def _compute_diag_threshold(
    q: torch.Tensor,
    kc: torch.Tensor,
    *,
    tau: float,
    scale: float,
    tokens: int | None = None,
) -> torch.Tensor:
    batch, padded, heads, head_dim = q.shape
    tokens = padded if tokens is None else int(tokens)
    blocks = triton.cdiv(tokens, BLOCK_SIZE)
    tile_d = min(128, triton.next_power_of_2(head_dim))

    # kc is small enough that the moments are cheaper in torch than a kernel.
    kv = kc[:, :blocks].float().permute(0, 2, 1, 3)            # [B,H,blocks,D]
    kc_mean = kv.mean(dim=2).contiguous()
    kc_var_diag = (kv - kc_mean.unsqueeze(2)).pow(2).mean(dim=2).contiguous()

    global_threshold = torch.empty(
        (batch, blocks, heads),
        device=q.device,
        dtype=torch.float32,
    )
    _diag_threshold_kernel[(blocks, batch * heads)](
        q,
        kc_mean,
        kc_var_diag,
        global_threshold,
        scale,
        tokens,
        _bucket_t(tokens),
        q.stride(0), q.stride(1), q.stride(2),
        blocks,
        heads,
        head_dim,
        BLOCK_SIZE,
        tile_d,
        tau_vector(tau, heads, q.device),
    )
    return global_threshold


def prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tau: float,
    scale: float,
    tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (kc, vc, threshold). ``tokens`` is the true sequence length."""
    kc, vc = _reduce_kv(k, v, tokens)
    threshold = _compute_diag_threshold(q, kc, tau=tau, scale=scale, tokens=tokens)
    return kc, vc, threshold


__all__ = ["prepare"]
