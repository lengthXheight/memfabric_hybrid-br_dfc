#!/usr/bin/env python3
"""Smoke test for the pool budget API and the streaming repack.

One rank, small shapes:
  * ``static_pool_stats`` / ``static_pool_peak`` track a known pool allocation;
  * ``repacked_shapes`` + ``repack_into`` fill pool-resident ABI tensors for int8 and fp8,
    with the e8m0 dead k-tile columns read back as zero;
  * the zN write is an exact permutation of the source bytes (invertibility, on CPU before
    the pool exists).

Usage (single card): python3 pool_budget_smoke.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "deepep"))
from utils import init_dist  # noqa: E402

from zbal import static_pool_peak, static_pool_stats  # noqa: E402
from zbal import static_pool_contains, static_pool_tensor  # noqa: E402
from zbal import zbal_moe_repack as repack  # noqa: E402
from zbal.zbal_module import get_static_pool  # noqa: E402

POOL_BYTES = 64 << 20


def _pool_scope():
    return torch.npu.use_mem_pool(get_static_pool())


def check_zn_permutation():
    """zN must only permute bytes: the write has to be invertible back to the source."""
    k, n = 64, 128
    src = (torch.arange(k * n, dtype=torch.int32) % 97).to(torch.int8).reshape(k, n)
    dst = torch.zeros(k * n, dtype=torch.int8)
    repack._zn_into(dst, src, "smoke")
    # dst[nf, kf, i, j] holds src[kf*16+i, nf*32+j]; invert that to prove no byte is lost.
    back = dst.view(n // 32, k // 16, 16, 32).permute(1, 2, 0, 3).reshape(k, n)
    assert torch.equal(back, src), "zN write is not an invertible permutation of the source"
    print("SMOKE_ZN PASS", flush=True)


def check_pool_peak():
    """used/peak must move with a pool allocation and never exceed the reservation.

    NOTE: this is the MemPool path. With PYTORCH_NPU_ALLOC_CONF=expandable_segments set the
    native allocator silently ignores the scope, so run this case with the variable unset;
    check_pool_tensor() below covers the env-independent route.
    """
    used0, total0 = static_pool_stats()
    peak0 = static_pool_peak()
    with _pool_scope():
        buf = torch.empty(1 << 20, dtype=torch.uint8, device="npu")
    used1, total1 = static_pool_stats()
    peak1 = static_pool_peak()
    assert total1 == total0 and total1 >= POOL_BYTES, f"pool total moved: {total0} -> {total1}"
    assert used1 >= used0 + (1 << 20), f"used did not grow with a 1 MiB slice: {used0} -> {used1}"
    assert peak0 <= peak1 and peak1 >= used1, f"peak not a high-water mark: {peak0} {peak1} {used1}"
    assert peak1 <= total1, f"peak {peak1} exceeds capacity {total1}"
    print(f"SMOKE_PEAK PASS used0={used0} used1={used1} peak={peak1} total={total1}", flush=True)
    del buf


def check_pool_tensor():
    """static_pool_tensor must grow the pool and land inside the window, whatever the alloc conf."""
    used0, total = static_pool_stats()
    tensor = static_pool_tensor((1 << 20,), torch.uint8)
    used1, _ = static_pool_stats()
    assert used1 >= used0 + (1 << 20), f"static_pool_tensor did not grow the pool: {used0} -> {used1}"
    assert static_pool_contains(
        tensor.data_ptr()
    ), f"static_pool_tensor returned a pointer outside the window: {tensor.data_ptr():#x}"
    assert static_pool_contains(tensor.data_ptr() + tensor.numel() - 1), "pool slice tail is outside the window"
    print(
        f"SMOKE_TENSOR PASS used0={used0} used1={used1} ptr={tensor.data_ptr():#x} total={total}",
        flush=True,
    )
    del tensor


def check_repack(layout):
    """repack_into writes the ABI tensors in place; the scale tail must be zeroed."""
    e, n, k = 2, 128, 320  # K%64==0 and K/32 not on the 8-byte granule, so the tail is exercised
    if layout == repack.LAYOUT_INT8:
        weight = torch.randint(-8, 8, (e, n, k), dtype=torch.int8, device="npu")
        scale = torch.rand((e, n), dtype=torch.float32, device="npu") * 0.003 + 0.0015
        payload_dtype, scale_dtype = torch.int8, torch.int64
    else:
        weight = torch.randint(0, 120, (e, n, k), dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn)
        scale = torch.randint(100, 140, (e, n, k // 32), dtype=torch.uint8, device="npu")
        payload_dtype, scale_dtype = torch.float8_e4m3fn, torch.uint8
    payload_shape, scale_shape = repack.repacked_shapes(weight, scale, layout=layout)
    with _pool_scope():
        payload = torch.empty(payload_shape, dtype=payload_dtype, device="npu")
        packed = torch.empty(scale_shape, dtype=scale_dtype, device="npu")
    repack.repack_into(weight, scale, payload, packed, layout=layout, label="smoke")
    torch.npu.synchronize()

    if layout == repack.LAYOUT_INT8:
        assert torch.equal(packed.to(torch.int32), scale.view(torch.int32)), \
            "int8 scale bits do not match the fp32 source"
        print(f"SMOKE_REPACK int8 PASS payload={tuple(payload.shape)} scale={tuple(packed.shape)}", flush=True)
        return
    kb = scale.shape[-1]
    kb_pad = repack._kb_pad(kb)
    rows = packed.view(e, n, kb_pad)
    assert int(rows[..., kb:].count_nonzero()) == 0, "dead k-tile columns are not zeroed"
    assert torch.equal(rows[..., :kb].contiguous(), scale), "e8m0 scale payload does not round-trip"
    assert torch.equal(payload.view(torch.uint8), weight.view(torch.uint8)), \
        "fp8 payload is not a byte copy of the source"
    print(f"SMOKE_REPACK fp8 PASS payload={tuple(payload.shape)} scale={tuple(packed.shape)} kb_pad={kb_pad}",
          flush=True)


def check_group_bytes():
    """moe_group_weight_bytes must equal the bytes repack_expert_weights actually allocates."""
    e, hidden, ffn = 2, 1024, 512
    cases = {
        repack.LAYOUT_INT8: (torch.int8, (e, 2 * ffn, hidden), (e, 2 * ffn)),
        repack.LAYOUT_FP8: (torch.float8_e4m3fn, (e, 2 * ffn, hidden), (e, 2 * ffn, hidden // 32)),
        repack.LAYOUT_W4A8: (torch.uint8, (e, 2 * ffn, hidden // 2), (e, 2 * ffn, hidden // 32)),
    }
    for layout, (payload_dtype, payload_shape, scale_shape) in cases.items():
        # uint8 payloads stand in for the packed fp4/fp8 views: the layout tag decides the ABI, and
        # A3's op-plugin has no fp8 fill kernels, so never zero a float8 tensor directly.
        if payload_dtype is torch.float8_e4m3fn:
            weight = torch.zeros(payload_shape, dtype=torch.uint8, device="npu").view(payload_dtype)
        else:
            weight = torch.zeros(payload_shape, dtype=payload_dtype, device="npu")
        if layout == repack.LAYOUT_INT8:
            scale = torch.zeros(scale_shape, dtype=torch.float32, device="npu")
            offset = torch.zeros(scale_shape, dtype=torch.float32, device="npu")
        else:
            scale = torch.full(scale_shape, 127, dtype=torch.uint8, device="npu")
            offset = None
        with _pool_scope():
            repacked = repack.repack_expert_weights(
                weight, scale, layout=layout, offset=offset, label="smoke")
        actual = repacked.payload_bytes + repacked.scale_bytes + repacked.offset_bytes
        expect = repack.moe_group_weight_bytes(
            layout, group="w13", num_local_experts=e, hidden=hidden, ffn=ffn)
        assert actual == expect, f"{layout} group bytes {actual} != ledger {expect}"
        print(f"SMOKE_GROUP {layout} PASS bytes={actual}", flush=True)


def main():
    check_zn_permutation()  # pure layout math: run it before the device context exists
    init_dist(0, 1, "zbal", pool_bytes=POOL_BYTES)
    check_pool_peak()
    check_pool_tensor()
    check_repack(repack.LAYOUT_INT8)
    check_repack(repack.LAYOUT_FP8)
    check_group_bytes()
    print(f"SMOKE_ALL PASS used={static_pool_stats()[0]} peak={static_pool_peak()} "
          f"total={static_pool_stats()[1]}", flush=True)


if __name__ == "__main__":
    main()
