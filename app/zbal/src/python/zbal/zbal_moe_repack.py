"""DFC expert weight repack: checkpoint layout -> ``dispatch_ffn_combine`` weight ABI.

Framework-agnostic: it only moves tensors and computes byte counts, never deciding
"when/where to allocate". The caller must run these allocations inside the symmetric
pool scope so peers can prefetch the weights by GVA.

Two entry points:
  * ``repacked_shapes`` / ``repack_into`` - the caller preallocates the ABI tensors (inside
    the pool scope) and the packing writes them one expert at a time, so every temporary
    stays native and O(one expert): the pool peak is the ABI size itself.
  * ``repack_expert_weights`` - allocates the ABI tensors itself and delegates to
    ``repack_into``; keep the call inside the pool scope.

Supported ABIs:
  * ``fp8`` (MXFP8 e4m3/e5m2): the payload stays ND ``[E, N, K]``; the e8m0 block scale
    ``[E, N, K/32]`` is padded to the k-tile (8 bytes) and flattened to ``[E, N*kb_pad]``.
  * ``int8``: the payload becomes zN ``[E, K, N]``; the per-channel scale ``[E, N]`` is
    packed into the kernel-native int64 (low 32 bits = the fp32 bit pattern).
  * ``w4a8`` (MXFP4): the payload is the packed ``[E, N, K/2]`` uint8 (two fp4 codes per
    byte); the e8m0 scale is laid out exactly like fp8's.

To add a quantization format, add one ABI branch here: callers keep a single format tag
instead of each re-implementing the layout.
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Optional

import torch

logger = logging.getLogger(__name__)

LAYOUT_FP8 = "fp8"
LAYOUT_INT8 = "int8"
LAYOUT_W4A8 = "w4a8"
# All supported ABIs; both the pool upper bound and new-format registration key off this list.
_LAYOUTS = (LAYOUT_FP8, LAYOUT_INT8, LAYOUT_W4A8)

# Symmetric-pool per-slice granule (2 MiB huge page); the byte counts and the pool budget use it alike.
POOL_ALLOC_ALIGN = 2 * 1024 * 1024
# MXFP8 e8m0 scale k-tile: one k-tile = 256 K elements = 8 e8m0 bytes.
MX_SCALE_TILE = 8


class RepackedWeights(NamedTuple):
    """Products of one repack plus the bytes each of them occupies in the pool (granule-aligned).

    ``offset_bytes`` is non-zero only for the int8 ABI: DFC does not consume offset, but the
    parameter still stays in the pool, so counting it gives the caller the true per-layer pool
    footprint.
    """

    payload: torch.Tensor
    scale: torch.Tensor
    payload_bytes: int
    scale_bytes: int
    offset_bytes: int


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _alloc_bytes(tensor: torch.Tensor) -> int:
    return _align_up(tensor.numel() * tensor.element_size(), POOL_ALLOC_ALIGN)


def _kb_pad(kb: int) -> int:
    """e8m0 columns per row: K/32 blocks padded to the 8-byte k-tile granule."""
    return _align_up(kb, MX_SCALE_TILE)


def infer_layout(weight: torch.Tensor) -> str:
    """Pick the ABI from the weight dtype: int8 uses the zN layout, a packed fp4 tensor uses
    W4A8, fp8 (e4m3/e5m2) uses MXFP8.

    A W4A8 payload carried as plain uint8 has fp8's itemsize, so pass ``layout="w4a8"``
    explicitly for it; the dtype cannot tell them apart. Any other dtype is rejected: the ABI
    never takes an un-quantised weight, and silently treating one as fp8 would hand the kernel
    garbage."""
    if weight.dtype is torch.int8:
        return LAYOUT_INT8
    fp4 = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4 is not None and weight.dtype is fp4:
        return LAYOUT_W4A8
    if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return LAYOUT_FP8
    logger.error(
        "zbal repack: unsupported weight dtype %s (expected int8, a packed float4, or float8)",
        weight.dtype,
    )
    raise ValueError(f"DFC unsupported weight dtype: {weight.dtype}")


def repacked_shapes(
    weight: torch.Tensor, scale: torch.Tensor, *, layout: Optional[str] = None
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(payload_shape, scale_shape) of the ABI tensors, for sizing a preallocated pair."""
    if weight.dim() != 3:
        raise ValueError("DFC expert weights must be a 3D [E, N, K] tensor")
    layout = layout or infer_layout(weight)
    _check_layout(layout)
    e, n, k = weight.shape
    if layout == LAYOUT_INT8:
        return (e, k, n), (e, n)
    # fp8 / w4a8: the payload keeps the weight's ND shape (w4a8 is already packed), and the
    # e8m0 scale is k-tile padded per row.
    return tuple(weight.shape), (e, n * _kb_pad(scale.shape[-1]))


def repacked_dtypes(
    weight: torch.Tensor, *, layout: Optional[str] = None
) -> tuple[torch.dtype, torch.dtype]:
    """(payload_dtype, scale_dtype) of the ABI tensors, paired with ``repacked_shapes``."""
    layout = layout or infer_layout(weight)
    _check_layout(layout)
    if layout == LAYOUT_INT8:
        return torch.int8, torch.int64
    return weight.dtype, torch.uint8


def _check_layout(layout: str) -> None:
    if layout not in _LAYOUTS:
        logger.error(
            "zbal repack: unknown layout %r (supported: %s)",
            layout,
            ", ".join(_LAYOUTS),
        )
        raise ValueError(f"DFC unsupported weight layout: {layout!r}")


def _check_inputs(
    weight: torch.Tensor, scale: torch.Tensor, layout: str, label: str
) -> None:
    """Shape/dtype contract shared by ``repack_into`` and ``repack_expert_weights``."""
    if weight.dim() != 3:
        logger.error(
            "zbal repack: %s weight must be [E, N, K], got shape=%s",
            label,
            tuple(weight.shape),
        )
        raise ValueError("DFC expert weights must be a 3D [E, N, K] tensor")
    _check_layout(layout)
    e, n, k = weight.shape
    if layout == LAYOUT_INT8:
        if tuple(scale.shape) != (e, n):
            logger.error(
                "zbal repack: %s int8 scale shape=%s, expected (%s, %s)",
                label,
                tuple(scale.shape),
                e,
                n,
            )
            raise ValueError("DFC int8 scale must be [E, N] per output channel")
        return
    # MX ABIs: the weight's last dim is K for fp8 and the packed K/2 for w4a8.
    logical_k = k * 2 if layout == LAYOUT_W4A8 else k
    if logical_k % 32 != 0 or scale.shape[-1] != logical_k // 32:
        logger.error(
            "zbal repack: %s e8m0 scale last dim=%s but K/32=%s (K=%s)",
            label,
            scale.shape[-1],
            logical_k // 32,
            logical_k,
        )
        raise ValueError("DFC MX scale must be [E, N, K//32]")
    if tuple(scale.shape[:-1]) != (e, n):
        logger.error(
            "zbal repack: %s e8m0 scale shape=%s, expected (%s, %s, ...)",
            label,
            tuple(scale.shape),
            e,
            n,
        )
        raise ValueError("DFC MX scale must be [E, N, K//32]")


def repack_into(
    weight: torch.Tensor,
    scale: torch.Tensor,
    payload: torch.Tensor,
    packed_scale: torch.Tensor,
    *,
    layout: Optional[str] = None,
    offset: Optional[torch.Tensor] = None,
    label: str = "",
) -> None:
    """Lay one weight set into caller-preallocated ABI tensors, one expert at a time.

    ``payload``/``packed_scale`` must match ``repacked_shapes`` and already live where the
    kernel reads them (the symmetric pool). Per-expert transpose/pad temporaries stay on the
    native allocator and are O(one expert), so the pool only ever holds the ABI tensors.
    """
    layout = layout or infer_layout(weight)
    _check_inputs(weight, scale, layout, label)
    want_payload, want_scale = repacked_shapes(weight, scale, layout=layout)
    if tuple(payload.shape) != want_payload or tuple(packed_scale.shape) != want_scale:
        logger.error(
            "zbal repack: %s out shape mismatch, payload=%s scale=%s, expected %s/%s",
            label,
            tuple(payload.shape),
            tuple(packed_scale.shape),
            want_payload,
            want_scale,
        )
        raise ValueError("DFC repack_into buffers must match repacked_shapes")
    if not (payload.is_contiguous() and packed_scale.is_contiguous()):
        logger.error(
            "zbal repack: %s out buffers must be contiguous, payload=%s scale=%s",
            label,
            payload.is_contiguous(),
            packed_scale.is_contiguous(),
        )
        raise ValueError("DFC repack_into buffers must be contiguous")
    if layout == LAYOUT_INT8:
        _repack_int8_into(weight, scale, payload, packed_scale, offset, label)
    else:
        _repack_mx_into(weight, scale, payload, packed_scale, label)


def repack_expert_weights(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    layout: Optional[str] = None,
    offset: Optional[torch.Tensor] = None,
    label: str = "",
) -> RepackedWeights:
    """Lay one set of expert weights ``[E, N, K]`` out into the DFC ABI.

    Allocations happen in the caller's scope, so run it inside the symmetric pool scope;
    the packing itself is streamed per expert (see ``repack_into``). The source storage is
    released as soon as the layer is repacked, which keeps the pool peak within one layer
    of slack; the caller should replace the original parameter right away.
    """
    layout = layout or infer_layout(weight)
    _check_inputs(weight, scale, layout, label)
    payload_shape, scale_shape = repacked_shapes(weight, scale, layout=layout)
    payload_dtype, scale_dtype = repacked_dtypes(weight, layout=layout)
    payload = torch.empty(payload_shape, dtype=payload_dtype, device=weight.device)
    packed = torch.empty(scale_shape, dtype=scale_dtype, device=weight.device)
    repack_into(weight, scale, payload, packed, layout=layout, offset=offset, label=label)
    offset_bytes = 0
    if layout == LAYOUT_INT8:
        if offset is not None:
            offset_bytes = _alloc_bytes(offset)
        weight.data = weight.new_empty(0)
    return RepackedWeights(
        payload,
        packed,
        _alloc_bytes(payload),
        _alloc_bytes(packed),
        offset_bytes,
    )


def moe_group_weight_bytes(
    layout: str, *, group: str, num_local_experts: int, hidden: int, ffn: int
) -> int:
    """Pool bytes of one weight group's ABI tensors (``w13`` or ``w2``), granule-aligned.

    w13 is [E, 2*ffn, hidden] and w2 is [E, hidden, ffn]; the pool budget of a layer whose two
    groups may use different ABIs is the sum of their ``moe_group_weight_bytes``.
    """
    if group not in ("w13", "w2"):
        logger.error("zbal repack: unknown weight group %r (expected w13 or w2)", group)
        raise ValueError(f"DFC unsupported weight group: {group!r}")
    if layout not in _LAYOUTS:
        logger.error(
            "zbal repack: unknown layout %r in weight-byte estimate (supported: %s)",
            layout,
            ", ".join(_LAYOUTS),
        )
        raise ValueError(f"DFC unsupported weight layout: {layout!r}")
    experts = num_local_experts
    n, k = (2 * ffn, hidden) if group == "w13" else (hidden, ffn)
    if layout == LAYOUT_W4A8:
        payload = _align_up(experts * n * k // 2, POOL_ALLOC_ALIGN)
        scale = _align_up(experts * n * _align_up(k // 32, MX_SCALE_TILE), POOL_ALLOC_ALIGN)
        return payload + scale
    payload = _align_up(experts * n * k, POOL_ALLOC_ALIGN)
    if layout == LAYOUT_INT8:
        # One int64 per output channel plus the same-shaped fp32 offset: DFC does not consume the
        # offset, but it stays in the pool.
        scale = _align_up(experts * n * 8, POOL_ALLOC_ALIGN) + _align_up(
            experts * n * 4, POOL_ALLOC_ALIGN
        )
    else:
        scale = _align_up(experts * n * _align_up(k // 32, MX_SCALE_TILE), POOL_ALLOC_ALIGN)
    return payload + scale


def moe_layer_weight_bytes(
    layout: str, *, num_local_experts: int, hidden: int, ffn: int
) -> int:
    """Pool bytes of one layer's expert weights (w13 + w2) when both groups share one ABI.

    Payloads are 1 byte/element except w4a8's packed fp4 (0.5). Scales depend on the ABI: fp8
    and w4a8 use one e8m0 byte per K/32 (padded to 8), int8 uses one int64 per output channel
    plus a same-shaped fp32 offset.
    """
    return sum(
        moe_group_weight_bytes(layout, group=group, num_local_experts=num_local_experts,
                               hidden=hidden, ffn=ffn)
        for group in ("w13", "w2")
    )


def moe_layer_weight_bytes_upper_bound(
    *, num_local_experts: int, hidden: int, ffn: int
) -> int:
    """Largest per-layer byte count across all supported ABIs, for budgeting before the pool exists.

    The pool is created before the weights exist, so the dtype is unknown and only an upper bound
    is available: fp8's payload (1 byte/element) covers w4a8's packed payload, and its e8m0 scale
    (at least 8 bytes per row) covers int8's per-channel int64, so the current bound is the fp8
    formula; adding a format takes the max here automatically.
    """
    return max(
        moe_layer_weight_bytes(
            layout, num_local_experts=num_local_experts, hidden=hidden, ffn=ffn
        )
        for layout in _LAYOUTS
    )


def _repack_mx_into(
    weight: torch.Tensor,
    scale: torch.Tensor,
    payload: torch.Tensor,
    packed_scale: torch.Tensor,
    label: str,
) -> None:
    """fp8 / w4a8: ND payload copy plus the k-tile-padded e8m0 scale, one expert at a time."""
    if payload.numel() != weight.numel() or payload.element_size() != weight.element_size():
        logger.error(
            "zbal repack: %s payload numel/itemsize %s/%s does not match weight %s/%s",
            label,
            payload.numel(),
            payload.element_size(),
            weight.numel(),
            weight.element_size(),
        )
        raise ValueError("DFC MX payload must have the weight's shape and element size")
    e, n, _ = weight.shape
    kb = scale.shape[-1]
    kb_pad = _kb_pad(kb)
    # An MX payload needs no transformation, so callers may pass the already pool-resident source
    # as the destination: skip the self-copy instead of writing every byte back onto itself.
    same_storage = payload.data_ptr() == weight.data_ptr()
    for e_i in range(e):
        if not same_storage:
            src = weight[e_i]
            src = src if src.is_contiguous() else src.contiguous()
            if src.dtype is payload.dtype:
                payload[e_i].copy_(src)
            else:
                # Same itemsize, different view (e.g. float4_e2m1fn_x2 over uint8 data).
                payload[e_i].view(torch.uint8).copy_(src.view(torch.uint8))
        dst = packed_scale[e_i].view(n, kb_pad)
        if kb_pad != kb:
            # Dead k-tile columns must read as zero so every tile stages whole.
            dst[:, kb:].zero_()
        dst[:, :kb].copy_(scale[e_i])


def _zn_into(dst2d: torch.Tensor, src2d: torch.Tensor, label: str) -> None:
    """Write src's ND [K, N] bytes into dst in zN order (same element count).

    zN per catlass GetOffset: n-fractal OUTER (stride K*32), k-fractal inner (stride 512),
    fractal itself 16k x 32n row-major - the byte order ``npu_format_cast(x, 29)`` produces.
    """
    k, n = src2d.shape
    if k % 16 != 0 or n % 32 != 0:
        logger.error(
            "zbal repack: %s zN layout needs K%%16==0 and N%%32==0, got K=%s N=%s",
            label,
            k,
            n,
        )
        raise ValueError("DFC int8 payload requires K%16==0 and N%32==0")
    dst2d.reshape(-1).view(n // 32, k // 16, 16, 32).copy_(
        src2d.view(k // 16, 16, n // 32, 32).permute(2, 0, 1, 3)
    )


def _repack_int8_into(
    weight: torch.Tensor,
    scale: torch.Tensor,
    payload: torch.Tensor,
    packed_scale: torch.Tensor,
    offset: Optional[torch.Tensor],
    label: str,
) -> None:
    """INT8: zN payload [E, K, N] plus the kernel-native int64 scale, one expert at a time."""
    if offset is not None and torch.count_nonzero(offset).item() != 0:
        logger.error(
            "zbal repack: %s has non-zero int8 weight offsets; the DFC op takes scale only",
            label,
        )
        raise ValueError("DFC int8 weight offsets are not supported")

    e, n, _ = weight.shape
    for e_i in range(e):
        # ND [K, N] per expert (the transpose temporary is one expert, not the layer).
        nd = weight[e_i].detach().transpose(0, 1).contiguous()
        _zn_into(payload[e_i], nd, label)
        # per-channel fp32 -> int64 (low 32 bits are the fp32 bit pattern), as the C++ auto-packing.
        src_scale = scale[e_i].detach().float()
        packed_scale[e_i].copy_(src_scale.contiguous().view(torch.int32).to(torch.int64))
