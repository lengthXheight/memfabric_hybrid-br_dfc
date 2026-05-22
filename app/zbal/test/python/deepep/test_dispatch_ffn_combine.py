#!/usr/bin/env python3
"""
Precision test for Buffer.dispatch_ffn_combine.

The kernel implements:
    x (bf16) -> dynamic INT8 quant -> EP dispatch -> GMM1 -> dequant -> SwiGLU
    -> dynamic INT8 quant -> GMM2 -> dequant -> EP combine -> weighted output

This test compares the fused kernel output against an unfused reference that
uses the same NPU operator stack (low_latency_dispatch + grouped_matmul +
low_latency_combine), matching the validation approach in test_fused_deep_moe.py.

Usage:
    python test_dispatch_ffn_combine.py
    python test_dispatch_ffn_combine.py --num-processes 2 --num-tokens 64 \
                                        --hidden 7168 --ffn-dim 4096 --num-experts 64 --num-topk 2
"""

import argparse
import logging
import math
import os
import sys

import torch
import torch.distributed as dist
import torch_npu

from zbal import Buffer
from utils import calc_diff, init_dist

torch_npu.npu.config.allow_internal_format = True

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def generate_data(rank, bs, hidden, ffn_dim, num_global_experts, num_topk, num_ranks):
    """Generate test data for both fused and unfused paths.

    Aligned with test_fused_deep_moe.py generate_data: same seed strategy,
    same scale distribution, NZ-format weights for fused kernel + float32
    scales for unfused reference.  Returns packed int64 scales for the fused
    INT8 kernel (dispatch_ffn_combine requires packed scales unlike fused_deep_moe).

    Returns:
        x, expert_ids (int32), expert_scales (float32, NOT normalized),
        w1_nz, s1 (packed int64), w2_nz, s2 (packed int64),
        s1_f (float32), s2_f (float32),
        topk_idx (int64), topk_weights (float32 clone), nle
    """
    torch.manual_seed(42 + rank)

    nle = num_global_experts // num_ranks

    x = (torch.rand((bs, hidden), device="npu") * 10 - 5).to(torch.bfloat16)

    # Global expert IDs in [0, num_global_experts)
    expert_ids = torch.randint(0, num_global_experts, (bs, num_topk), dtype=torch.int32, device="npu")
    expert_ids = expert_ids % num_global_experts
    expert_scales = torch.rand((bs, num_topk), dtype=torch.float32, device="npu")
    # NOTE: unlike the old version, expert_scales are NOT normalized here,
    # matching test_fused_deep_moe.py behaviour.

    g2_dim = ffn_dim // 2
    # Base weights (standard format → NZ cast for both fused + unfused)
    w1 = torch.randint(-16, 16, (nle, hidden, ffn_dim), dtype=torch.int8, device="npu")
    s1_f = torch.rand((nle, ffn_dim), dtype=torch.float32, device="npu") * 0.003 + 0.0015
    w2 = torch.randint(-16, 16, (nle, g2_dim, hidden), dtype=torch.int8, device="npu")
    s2_f = torch.rand((nle, hidden), dtype=torch.float32, device="npu") * 0.003 + 0.0015

    # The kernel expects int64-packed scales (bit-cast from float32).
    # Two float32 values are packed into one int64.
    def pack_float_to_int64(scale):
        import numpy as np
        return torch.from_numpy(
            np.frombuffer(
                scale.cpu().to(torch.float32).numpy().tobytes(), dtype=np.int32
            ).astype(np.int64)
        ).to(scale.device)

    s1 = pack_float_to_int64(s1_f).contiguous()
    s2 = pack_float_to_int64(s2_f).contiguous()

    # NZ format for both fused kernel and grouped-matmul unfused ops
    w1_nz = torch_npu.npu_format_cast(w1, 29)
    w2_nz = torch_npu.npu_format_cast(w2, 29)

    # int64 topk_idx for unfused dispatch; topk_weights clone
    topk_idx = expert_ids.to(torch.int64)
    topk_weights = expert_scales.clone()

    return x, expert_ids, expert_scales, w1_nz, s1, w2_nz, s2, s1_f, s2_f, topk_idx, topk_weights, nle


def run_fused(buffer, x, expert_ids, topk_weights, w1, s1, w2, s2, max_output_size, num_experts):
    """Fused dispatch_ffn_combine kernel (INT8 quantization path).

    Data format aligned with --backend deepep in perf_fused_deep_moe.py:
    expert_ids is int32, scales are packed int64.
    """
    return buffer.dispatch_ffn_combine(
        x=x,
        topk_idx=expert_ids,
        weight1=w1,
        scale1=s1,
        weight2=w2,
        scale2=s2,
        topk_weights=topk_weights,
        max_output_size=max_output_size,
        num_experts=num_experts,
        quant_mode=1,
    )


def run_unfused(buffer, x, topk_idx, topk_weights,
                w1_nz, s1_f, w2_nz, s2_f,
                num_experts, num_ranks):
    """Unfused reference using low_latency_dispatch + grouped GEMM + low_latency_combine.

    Pipeline (matches test_fused_deep_moe.py approach):
      1. low_latency_dispatch(use_fp8=True)  → FP8 tokens + per-token scale
      2. npu_grouped_matmul_swiglu_quant_v2   → GMM1 + SwiGLU + INT8 quant
      3. npu_grouped_matmul                   → GMM2 + dequant
      4. low_latency_combine                  → weighted output

    NOTE: The grouped matmul ops accept NZ-format weights.  We pass w1_nz/w2_nz
    directly (already cast to format 29 by generate_data), together with the
    unpacked float32 scales.

    Returns (output, expert_token_nums).
    """
    hidden = x.shape[1]
    input_dtype = x.dtype
    num_max_dispatch = x.shape[0]  # at most all tokens go to a single rank

    # Step 1: FP8 dispatch → [num_local_experts, padded, hidden] int8 + per-token scale
    recv_x_pack, packed_recv_count, handle, _, _ = buffer.low_latency_dispatch(
        x=x,
        topk_idx=topk_idx,
        num_max_dispatch_tokens_per_rank=num_max_dispatch * num_ranks,
        num_experts=num_experts,
        use_fp8=True,
        async_finish=False,
        return_recv_hook=False,
    )
    recv_x, recv_x_scale = recv_x_pack

    group_list_type = 1
    group_list = packed_recv_count

    # Step 2: GMM1 + SwiGLU + INT8 quant (NZ weights, float32 scales)
    hidden_states, hidden_states_scale = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
        x=recv_x,
        weight=[w1_nz],
        weight_scale=[s1_f],
        x_scale=recv_x_scale,
        group_list_type=group_list_type,
        group_list=group_list
    )

    # Step 3: GMM2 + dequant → fp16 (NZ weights, float32 scales)
    hidden_states = torch.ops.npu.npu_grouped_matmul(
        x=[hidden_states],
        weight=[w2_nz],
        scale=[s2_f],
        per_token_scale=[hidden_states_scale],
        split_item=2,
        group_list_type=group_list_type,
        group_type=0,
        group_list=group_list,
        output_dtype=torch.float16
    )[0]

    hidden_states = hidden_states.to(input_dtype)

    # Step 4: Combine
    combined_x, _, _ = buffer.low_latency_combine(
        x=hidden_states,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        handle=handle,
        async_finish=False,
        return_recv_hook=False,
    )

    return combined_x, packed_recv_count


def test_dispatch_ffn_combine(rank, num_ranks, args):
    _, _, group = init_dist(rank, num_ranks)

    bs = args.num_tokens
    hidden = args.hidden
    ffn = args.ffn_dim
    ne = args.num_experts
    tk = args.num_topk

    assert ne % num_ranks == 0, f"num_experts ({ne}) must be divisible by num_ranks ({num_ranks})"
    nle = ne // num_ranks
    max_output_size = bs * tk * num_ranks

    # Create two buffers: one for fused kernel, one for unfused reference.
    # The unfused reference needs low_latency_mode=True + RDMA buffers for
    # low_latency_dispatch/combine.  The fused kernel uses zbal metadata for
    # GVA exchange and does not need RDMA.
    num_rdma_bytes = Buffer.get_low_latency_rdma_size_hint(bs, hidden, num_ranks, ne)
    buffer_fused = Buffer(
        group,
        num_nvl_bytes=0,
        num_rdma_bytes=0,
        low_latency_mode=False,
    )
    buffer_unfused = Buffer(
        group,
        num_nvl_bytes=0,
        num_rdma_bytes=num_rdma_bytes,
        low_latency_mode=True,
        num_qps_per_rank=nle,
    )

    tag = f"bs{bs}_h{hidden}_ffn{ffn}_E{ne}_topk{tk}_R{num_ranks}"
    logging.info(f"[rank {rank}] Config: {tag}")

    x, expert_ids, expert_scales, w1_nz, s1, w2_nz, s2, s1_f, s2_f, topk_idx, topk_weights, nle = generate_data(
        rank, bs, hidden, ffn, ne, tk, num_ranks)

    # ===== Fused kernel (self-consistency: run N times, check each matches prior) =====
    num_iters = getattr(args, 'num_iters', 1)
    fused_out, fused_token_nums = None, None
    for it in range(num_iters):
        torch.npu.synchronize()
        dist.barrier()
        cur_out, cur_tn = run_fused(
            buffer_fused, x, expert_ids, topk_weights, w1_nz, s1, w2_nz, s2, max_output_size, ne)
        if fused_out is not None:
            out_diff = (cur_out.float() - fused_out.float()).abs().max().item()
            tn_diff = (cur_tn - fused_token_nums).abs().max().item()
            if out_diff > 0 or tn_diff > 0:
                logging.error(
                    f"[rank {rank}] SELF-CONSISTENCY FAIL at iter {it+1}/{num_iters}: "
                    f"out_diff={out_diff:.6f} tn_diff={tn_diff}")
                return False
        fused_out, fused_token_nums = cur_out, cur_tn
        if num_iters > 1 and (it + 1) % 10 == 0:
            logging.info(f"[rank {rank}] self-consistency {it+1}/{num_iters} OK")

    torch.npu.synchronize()
    dist.barrier()

    # ===== Unfused reference =====
    unfused_out, unfused_token_nums = run_unfused(
        buffer_unfused, x, topk_idx, topk_weights,
        w1_nz, s1_f, w2_nz, s2_f,
        ne, num_ranks)

    torch.npu.synchronize()
    dist.barrier()

    # ===== Compare expert token counts =====
    tn_match = False
    if fused_token_nums.numel() == unfused_token_nums.numel():
        tn_diff = (fused_token_nums - unfused_token_nums).abs().max().item()
        tn_match = (tn_diff == 0)
        logging.info(f"[rank {rank}] expert_token_nums: max_diff={tn_diff} "
                     f"({'MATCH' if tn_match else 'MISMATCH'})")
    else:
        logging.error(f"[rank {rank}] expert_token_nums size mismatch: "
                      f"fused={fused_token_nums.numel()} unfused={unfused_token_nums.numel()}")

    # ===== Compare output precision (same method as test_fused_deep_moe.py) =====
    fused_f = fused_out.float()
    unfused_f = unfused_out.float()
    abs_all = (fused_f - unfused_f).abs()
    max_diff = abs_all.max().item()
    mean_diff = abs_all.mean().item()

    diff_marker = 0
    for idx in range(bs):
        fused_per = fused_out[idx]
        unfused_per = unfused_out[idx]

        abs_diff = (fused_per.float() - unfused_per.float()).abs()
        diff_val = calc_diff(fused_per.contiguous(), unfused_per.contiguous())

        diff_val = diff_val.item() if isinstance(diff_val, torch.Tensor) else diff_val
        if math.isnan(diff_val) or math.isinf(diff_val) or diff_val >= 1e-2:
            diff_marker += 1
            logging.info(f"[rank {rank}][token {idx}] max_abs_diff={abs_diff.max().item():.6f} "
                         f"mean_abs_diff={abs_diff.mean().item():.6f}")
            logging.info(f"[rank {rank}][token {idx}] calc_diff(fused, unfused) = {diff_val:.6f}")

    # Stricter than test_fused_deep_moe.py: ANY token failure is a test failure
    if diff_marker > 0:
        logging.error(f"[rank {rank}] FAILED: {diff_marker}/{bs} tokens exceed precision threshold")
        return False

    logging.info(f"[rank {rank}] fused_out: MATCH (max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f})")

    if not tn_match:
        logging.error(f"[rank {rank}] FAILED: expert_token_nums mismatch")
        return False

    # ===== Self-consistency check (secondary) =====
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()
    dist.barrier()

    fused_out2, fused_token_nums2 = run_fused(
        buffer_fused, x, expert_ids, topk_weights, w1_nz, s1, w2_nz, s2, max_output_size, ne)

    torch.npu.synchronize()
    dist.barrier()

    sc_max_diff = (fused_out - fused_out2).abs().max().item()
    sc_tn_diff = (fused_token_nums - fused_token_nums2).abs().max().item()
    logging.info(f"[rank {rank}] self-consistency: output_max_diff={sc_max_diff:.6f} tn_diff={sc_tn_diff}")

    if sc_max_diff > 0 or sc_tn_diff > 0:
        logging.error(f"[rank {rank}] FAILED self-consistency")
        return False

    logging.info(f"[rank {rank}] PASSED")
    return True


def test_loop(local_rank, num_local_ranks, args):
    success = test_dispatch_ffn_combine(local_rank, num_local_ranks, args)
    if not success:
        logging.error(f"[rank {local_rank}] TEST FAILED")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ZBAL dispatch_ffn_combine precision test")
    parser.add_argument("--num-processes", type=int, default=2,
                        help="Number of NPU processes (default: 2)")
    parser.add_argument("--num-tokens", type=int, default=64,
                        help="Batch size / num tokens per rank (default: 64)")
    parser.add_argument("--hidden", type=int, default=7168,
                        help="Hidden dimension (default: 7168)")
    parser.add_argument("--ffn-dim", type=int, default=4096,
                        help="FFN intermediate dimension (default: 4096)")
    parser.add_argument("--num-experts", type=int, default=64,
                        help="Total number of experts (default: 64)")
    parser.add_argument("--num-topk", type=int, default=2,
                        help="Top-K experts per token (default: 2)")
    parser.add_argument("--num-iters", type=int, default=1,
                        help="Self-consistency iterations (default: 1)")
    args = parser.parse_args()

    if args.num_processes < 2:
        parser.error(
            "dispatch_ffn_combine is a multi-rank EP kernel. "
            "EP=1 is not supported because the zbal state window is too small "
            "for soft-sync. Use --num-processes >= 2."
        )

    os.environ["HCCL_BUFFSIZE"] = "800"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29502"

    torch.multiprocessing.spawn(
        test_loop, args=(args.num_processes, args), nprocs=args.num_processes, join=True)
