"""Test-only E2M1 codec. Production DFC accepts native packed weights, not a quantizer."""

import numpy as np


E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def encode_e2m1(values):
    """Round to nearest, ties to even code, saturate finite values to +/-6."""
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("FP4 test weights must be finite")
    mag = np.abs(values)
    code = np.zeros(values.shape, dtype=np.uint8)
    for lower, midpoint in enumerate((E2M1[:-1] + E2M1[1:]) / 2):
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


def fp4_roundtrip(mat, axis):
    """Return the independently decoded FP4 weights for the reference (outside timing)."""
    import torch

    _, _, deq = quantize_fp4(mat.detach().float().cpu().numpy(), axis)
    return torch.from_numpy(deq).to(mat.device)


def prepare_w1_fp4(weights, channel_scales, check_exact=False):
    import torch

    payloads, scales = [], []
    for expert in range(weights.shape[0]):
        values = (weights[expert].float() * channel_scales[expert].unsqueeze(0)).detach().cpu().numpy()
        packed, scale, deq = quantize_fp4(values, 0)
        if check_exact and not np.array_equal(deq, values):
            raise AssertionError(f"exact W4A8 table is not E2M1 invariant, expert={expert}")
        payloads.append(torch.from_numpy(packed).to(weights.device))
        scales.append(torch.from_numpy(scale.flatten()).to(weights.device))
    return (torch.stack(payloads).contiguous().view(torch.float4_e2m1fn_x2),
            torch.stack(scales).contiguous())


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


if __name__ == "__main__":
    self_check_fp4()
