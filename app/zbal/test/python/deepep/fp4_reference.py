"""Test-only E2M1 codec. Production DFC accepts native packed weights, not a quantizer.

Two implementations of the same codec live here. The numpy one is the bit-exact oracle kept for
``--self-check-fp4``. The torch one runs the identical float32/integer steps elementwise on the
tensor's own device, so a precision case no longer has to round-trip every weight element through
the host: the numpy path costs one D2H copy plus ~117 MB of float32 work per expert, which is
minutes at hundreds of experts, while the torch path is a single pass over the same bytes at device
bandwidth. ``self_check_fp4`` proves the two agree bit for bit.
"""

import os

import numpy as np
import torch


E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
# Round-to-nearest-even grid: mids[i] splits codes i and i+1, and a tie lands on the even code, which
# is the lower one only when i is even.
MIDS = (E2M1[:-1] + E2M1[1:]) / 2
TIE_UP = np.array([bool(i % 2) for i in range(len(MIDS))])


def encode_e2m1(values):
    """Round to nearest, ties to even code, saturate finite values to +/-6."""
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("FP4 test weights must be finite")
    mag = np.abs(values)
    code = np.zeros(values.shape, dtype=np.uint8)
    for lower, midpoint in enumerate(MIDS):
        code += ((mag > midpoint) | ((mag == midpoint) & (lower % 2 == 1))).astype(np.uint8)
    return code | (np.signbit(values).astype(np.uint8) << 3)


def decode_e2m1(codes):
    codes = np.asarray(codes, dtype=np.uint8)
    return np.copysign(E2M1[codes & 7], np.where(codes & 8, -1.0, 1.0)).astype(np.float32)


def pack_e2m1(codes):
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.shape[-1] % 2 or np.any(codes > 15):
        raise ValueError("FP4 codes require an even last dimension and values in [0,15]")
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def unpack_e2m1(packed):
    packed = np.asarray(packed, dtype=np.uint8)
    codes = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.uint8)
    codes[..., 0::2], codes[..., 1::2] = packed & 15, packed >> 4
    return decode_e2m1(codes)


def quantize_fp4(values, axis):
    """Return packed ND bytes (K last), padded E8M0 rows, and logical FP32 decode."""
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("MXFP4 weights contain nonfinite values")
    rows = np.moveaxis(values, axis, -1).copy()
    k = rows.shape[-1]
    if k == 0 or k % 64:
        raise ValueError(f"DFC MXFP4 needs positive logical K divisible by 64, got {k}")
    blocks = rows.reshape(*rows.shape[:-1], k // 32, 32)
    maximum = np.max(np.abs(blocks), axis=-1)
    exponent = np.where(maximum > 0, np.floor(np.log2(np.maximum(maximum, np.float32(2.0 ** -126)))) - 2, 0)
    exponent = np.clip(exponent, -127, 127).astype(np.int32)
    scale = np.exp2(exponent.astype(np.float32))
    codes = encode_e2m1(blocks / scale[..., None])
    payload = pack_e2m1(codes.reshape(rows.shape))
    # Decode the packed bytes independently, so nibble order participates in every reference.
    deq = unpack_e2m1(payload).reshape(blocks.shape) * scale[..., None]
    kb = k // 32
    scales = np.zeros((*rows.shape[:-1], (kb + 7) // 8 * 8), dtype=np.uint8)
    scales[..., :kb] = (exponent + 127).astype(np.uint8)
    return payload, scales, np.moveaxis(deq.reshape(rows.shape), -1, axis).copy()


def _contiguous(values):
    return values if values.is_contiguous() else values.contiguous()


def _negative(values):
    """Sign bit predicate (true for -0.0) without depending on torch.signbit's device support."""
    return _contiguous(values).view(torch.int32) < 0


def _scale_from_exponent(exponent):
    """2**exponent for exponent in [-127, 127], exact in float32 including the subnormal edge."""
    biased = torch.bitwise_left_shift(exponent + 127, 23)
    # exponent == -127 is subnormal (2**-127 = 2**22 * 2**-149): a lone mantissa bit, zero biased field.
    # The shift is clamped so the discarded normal branch never asks for an out-of-range shift.
    shift = torch.clamp(exponent + 149, 0, 22)
    subnormal = torch.bitwise_left_shift(torch.ones_like(exponent), shift)
    bits = torch.where(exponent >= -126, biased, subnormal)
    return bits.view(torch.float32)


def _encode_e2m1_t(values):
    """Torch port of encode_e2m1 (round to nearest, ties to even, saturate at 6).

    Bit work runs in int32 so the code does not depend on uint8 shift support on the device.
    """
    if not bool(torch.isfinite(values).all()):
        raise ValueError("FP4 test weights must be finite")
    mag = values.abs()
    code = torch.zeros(mag.shape, dtype=torch.int32, device=values.device)
    for lower, midpoint in enumerate(MIDS):
        hit = mag > float(midpoint)
        if TIE_UP[lower]:
            hit = hit | (mag == float(midpoint))
        code = code + hit.to(torch.int32)
    sign = torch.bitwise_left_shift(_negative(values).to(torch.int32), 3)
    return (code | sign).to(torch.uint8)


def _decode_e2m1_t(codes):
    """Torch port of decode_e2m1; -0.0 is preserved because the sign is applied after the table."""
    wide = codes.to(torch.int32)
    table = torch.tensor(E2M1, dtype=torch.float32, device=codes.device)
    mag = table[torch.bitwise_and(wide, 7).to(torch.long)]
    neg = torch.bitwise_and(wide, 8) != 0
    return torch.where(neg, -mag, mag)


def _pack_e2m1_t(codes):
    wide = codes.to(torch.int32)
    if wide.shape[-1] % 2 or int(wide.max()) > 15:
        raise ValueError("FP4 codes require an even last dimension and values in [0,15]")
    pair = wide.reshape(*wide.shape[:-1], wide.shape[-1] // 2, 2)
    return (pair[..., 0] | torch.bitwise_left_shift(pair[..., 1], 4)).to(torch.uint8)


def _unpack_e2m1_t(packed):
    wide = packed.to(torch.int32)
    lo = torch.bitwise_and(wide, 15)
    hi = torch.bitwise_right_shift(wide, 4)
    codes = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return _decode_e2m1_t(codes)


def quantize_fp4_t(values, axis, need_deq=True):
    """Torch port of quantize_fp4, same float32 steps, run on the tensor's device."""
    if not bool(torch.isfinite(values).all()):
        raise ValueError("MXFP4 weights contain nonfinite values")
    rows = values.movedim(axis, -1)
    k = rows.shape[-1]
    if k == 0 or k % 64:
        raise ValueError(f"DFC MXFP4 needs positive logical K divisible by 64, got {k}")
    blocks = rows.reshape(*rows.shape[:-1], k // 32, 32)
    maximum = blocks.abs().amax(dim=-1)
    # floor(log2(max)) - 2 by exponent bits: reinterpreting the float32 avoids log2 rounding on device.
    clamped = torch.clamp(maximum, min=2.0 ** -126)
    exponent = torch.bitwise_and(torch.bitwise_right_shift(clamped.view(torch.int32), 23), 0xFF) - 129
    exponent = torch.clamp(torch.where(maximum > 0, exponent, torch.zeros_like(exponent)), -127, 127)
    scale = _scale_from_exponent(exponent)
    codes = _encode_e2m1_t(blocks / scale.unsqueeze(-1))
    payload = _pack_e2m1_t(codes.reshape(*rows.shape))
    kb = k // 32
    scales = torch.zeros((*rows.shape[:-1], (kb + 7) // 8 * 8), dtype=torch.uint8, device=values.device)
    scales[..., :kb] = (exponent + 127).to(torch.uint8)
    if not need_deq:
        return payload, scales, None
    deq = _unpack_e2m1_t(payload).reshape(blocks.shape) * scale.unsqueeze(-1)
    return payload, scales, deq.reshape(*rows.shape).movedim(-1, axis)


def _fp4_on_host():
    """Pack on the host on 950PR (override with ZBAL_FP4_DEVICE=cpu|npu).

    950PR aborts inside the torch elementwise chain used by the FP4 encoder
    (rtsFuncGetByEntry driver error:internal error surfaces at a broadcast divide after a
    dozen or so ops, independent of which op it lands on). The bytes are identical on the
    host; only the speed differs, and packing sits outside the timed region. 950DT (A57)
    keeps the device path.
    """
    override = os.environ.get("ZBAL_FP4_DEVICE", "").strip().lower()
    if override in ("cpu", "npu"):
        return override == "cpu"
    try:
        name = torch.npu.get_device_name()
    except Exception:
        return False
    return "950PR" in name


def fp4_roundtrip(mat, axis):
    """Return the independently decoded FP4 weights for the reference (outside timing).

    One expert per pass keeps the value tensor rank 2: a chunked leading dim would hand
    quantize_fp4_t a rank-4 broadcast divide, which 950PR also aborts on. Same arithmetic,
    only the batch shape changes.
    """
    out = torch.empty(mat.shape, dtype=torch.float32, device=mat.device)
    host = _fp4_on_host()
    for i in range(mat.shape[0]):
        # mat[i] is one expert, so the K axis moved from `axis` to `axis - 1` once the leading dim is gone.
        expert = mat[i].detach().float()
        if host:
            expert = expert.cpu()
        _, _, deq = quantize_fp4_t(expert, axis - 1)
        if host:
            deq = deq.to(mat.device)
        out[i] = deq
    return out


def weight4bit_nz_view(packed):
    """CATLASS K32 x N16 fractals over ColumnMajor FP4 bytes [experts, N, K/2]."""
    experts, n, k_bytes = packed.shape
    if not n or n % 16 or not k_bytes or k_bytes % 16:
        raise ValueError(f"Weight4BitnZ requires N aligned to 16 and K to 32, got N={n}, K={2 * k_bytes}")
    # The two FP4 values in each byte stay adjacent and in the same nibble order.
    return packed.reshape(experts, n, k_bytes // 16, 16).permute(0, 2, 1, 3)


def prepare_w1_fp4(weights, channel_scales, check_exact=False, payload=None, scales=None, *, nz=False):
    """Pack [nle, K, N] weights to FP4 one expert per pass, device-side unless ZBAL_FP4_DEVICE=cpu.

    ``nz`` writes the CATLASS K32 x N16 fractal payload the prefill kernel reads; the
    ABI shape and byte count stay unchanged, only the layout inside each slab moves.
    ``payload``/``scales`` may be preallocated by the caller (e.g. inside the symmetric
    pool scope), so this function's own temporary stays one expert's float32 view.

    The per-expert loop keeps quantize_fp4_t's value tensor rank 2 on purpose: packing a
    leading expert chunk would broadcast the scale over a rank-4 tensor, and the 950PR
    device aborts on that divide (rtsFuncGetByEntry driver error). prepare_w1_fp8 packs
    per expert for the same reason.
    """
    nle, k, n = weights.shape
    if k == 0 or k % 64:
        raise ValueError(f"DFC MXFP4 needs positive logical K divisible by 64, got {k}")
    host = _fp4_on_host()
    kb_pad = ((k // 32) + 7) // 8 * 8
    if payload is None:
        payload = torch.empty((nle, n, k // 2), dtype=torch.uint8, device=weights.device)
    if scales is None:
        scales = torch.empty((nle, n * kb_pad), dtype=torch.uint8, device=weights.device)
    if tuple(payload.shape) != (nle, n, k // 2) or tuple(scales.shape) != (nle, n * kb_pad):
        raise ValueError(f"prepare_w1_fp4: out buffer shape mismatch, got payload={tuple(payload.shape)} "
                         f"scales={tuple(scales.shape)}, expected ({nle}, {n}, {k // 2})/({nle}, {n * kb_pad})")
    for i in range(nle):
        w_i = weights[i].float()
        s_i = channel_scales[i]
        if host:
            w_i = w_i.cpu()
            s_i = s_i.cpu()
        # One expert is [K, N]: K is axis 0 here (it is axis 1 on the [nle, K, N] bank).
        values = w_i * s_i.unsqueeze(0)
        packed, scale, deq = quantize_fp4_t(values, 0, need_deq=check_exact)
        if host:
            packed = packed.to(weights.device)
            scale = scale.to(weights.device)
        if nz:
            # Write directly into the final slab while keeping the ABI shape and byte count.
            dst_nz = payload[i].view(k // 32, n, 16)
            src_nz = weight4bit_nz_view(packed.unsqueeze(0))[0]
            if os.environ.get("ZBAL_FP4_DEBUG", "") not in ("", "0") and i == 0:
                print(f"[fp4] k={k} n={n} payload={tuple(payload.shape)} packed={tuple(packed.shape)} "
                      f"dst={tuple(dst_nz.shape)}{dst_nz.stride()} src={tuple(src_nz.shape)}{src_nz.stride()}",
                      flush=True)
            dst_nz.copy_(src_nz)
        else:
            payload[i] = packed
        scales[i] = scale.reshape(n * kb_pad)
        if check_exact and not bool(torch.equal(deq, values)):
            raise AssertionError(f"exact W4A8 table is not E2M1 invariant, expert {i}")
    return payload.contiguous().view(torch.float4_e2m1fn_x2), scales.contiguous()


def _torch_oracle_check():
    """Prove the torch codec matches the numpy oracle bit for bit (CPU torch, no device needed)."""
    edges = np.array([0.0, -0.0, 0.25, -0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -100.0, 100.0], np.float32)
    np.testing.assert_array_equal(_encode_e2m1_t(torch.from_numpy(edges)).numpy(), encode_e2m1(edges))
    codes = np.arange(16, dtype=np.uint8)
    cand = torch.from_numpy(codes)
    np.testing.assert_array_equal(_pack_e2m1_t(cand).numpy(), pack_e2m1(codes))
    np.testing.assert_array_equal(_unpack_e2m1_t(torch.from_numpy(pack_e2m1(codes))).numpy().view(np.uint32),
                                  decode_e2m1(codes).view(np.uint32))
    rng = np.random.default_rng(20261114)
    cases = [((3, 256, 320), 1), ((2, 96, 64), 2), ((2, 320, 384), 1)]
    for shape, axis in cases:
        raw = (rng.standard_normal(shape) * 0.37).astype(np.float32)
        payload_np, scales_np, deq_np = quantize_fp4(raw, axis)
        payload_t, scales_t, deq_t = quantize_fp4_t(torch.from_numpy(raw), axis)
        np.testing.assert_array_equal(payload_t.numpy(), payload_np)
        np.testing.assert_array_equal(scales_t.numpy(), scales_np)
        np.testing.assert_array_equal(np.ascontiguousarray(deq_t.numpy()).view(np.uint32),
                                      np.ascontiguousarray(deq_np).view(np.uint32))
        if axis == 1:
            # Read each packed byte using its CATLASS fractal offset. K320/N384 has both W13 tile tails.
            experts, k, n = shape
            nz = weight4bit_nz_view(payload_t).contiguous().view(experts, -1).numpy()
            k_byte = np.arange(k // 2)
            byte_offset = (k_byte // 16) * n * 16 + np.arange(n)[:, None] * 16 + k_byte % 16
            np.testing.assert_array_equal(nz[:, byte_offset], payload_np)
    # Sparse blocks drive the exponent to its clamp and the -127 subnormal scale.
    tiny = np.zeros((2, 64, 64), dtype=np.float32)
    tiny[0, 0, 0] = np.float32(2.0 ** -130)
    tiny[1, 3, 7] = np.float32(1e-30)
    payload_np, scales_np, deq_np = quantize_fp4(tiny, 1)
    payload_t, scales_t, deq_t = quantize_fp4_t(torch.from_numpy(tiny), 1)
    np.testing.assert_array_equal(payload_t.numpy(), payload_np)
    np.testing.assert_array_equal(scales_t.numpy(), scales_np)
    np.testing.assert_array_equal(np.ascontiguousarray(deq_t.numpy()).view(np.uint32),
                                  np.ascontiguousarray(deq_np).view(np.uint32))


def self_check_fp4():
    codes = np.arange(16, dtype=np.uint8)
    values = decode_e2m1(codes)
    np.testing.assert_array_equal(encode_e2m1(values), codes)
    np.testing.assert_array_equal(pack_e2m1(codes), np.arange(0x10, 0x100, 0x22, dtype=np.uint8))
    np.testing.assert_array_equal(unpack_e2m1(pack_e2m1(codes)).view(np.uint32), values.view(np.uint32))
    midpoints = (E2M1[:-1] + E2M1[1:]) / 2
    np.testing.assert_array_equal(encode_e2m1(midpoints), [0, 2, 2, 4, 4, 6, 6])
    np.testing.assert_array_equal(encode_e2m1([-100, 100]), [15, 7])
    for k, n in ((2048, 1536), (2112, 1792), (768, 2048), (896, 2112)):
        # Vary expert, column, K block and exponent, including signed zero and tail blocks.
        expert = np.arange(2)[:, None, None]
        column = np.arange(n)[None, None, :]
        codes = ((expert * 5 + np.arange(k)[None, :, None] + column * 3) % 16).astype(np.uint8)
        powers = ((expert + np.arange(k // 32)[None, :, None] * 3 + column) % 9 - 4).astype(np.float32)
        raw = decode_e2m1(codes) * np.exp2(np.repeat(powers, 32, axis=1))
        payload, scales, deq = quantize_fp4(raw, 1)
        assert payload.shape == (2, n, k // 2)
        assert scales.shape == (2, n, ((k // 32 + 7) // 8) * 8)
        np.testing.assert_array_equal(raw.view(np.uint32), deq.view(np.uint32))
        np.testing.assert_array_equal(payload, pack_e2m1(np.moveaxis(codes, 1, -1)))
        np.testing.assert_array_equal(scales[..., :k // 32], np.moveaxis(powers + 127, 1, -1).astype(np.uint8))
        assert not np.any(scales[..., k // 32:])
    print("FP4_FORMAT PASS codes=16 signed_zero=1 ties=7 saturation=2 layouts=4", flush=True)
    _torch_oracle_check()
    print("FP4_TORCH PASS edge=13 layouts=3 subnormal_scale=1 nz_layouts=2", flush=True)


if __name__ == "__main__":
    self_check_fp4()
