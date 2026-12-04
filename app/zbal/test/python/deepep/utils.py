import inspect
import json
import logging
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.distributed as dist
import torch_npu

logger = logging.getLogger(__name__)


def register_zbal(local_rank, rank, world_size, ip, port, pool_bytes=None):
    from zbal import zbal_init, zbal_init_static_pool, zbal_set_logger_level

    # 60 GB default exchange-memory slice (raised from 40 GB, 2026-10-15:
    # t=16384 base runs size the workspace by the maxOut worst case - fp8 needs
    # 33.8 GiB and OOMed against the ~39.5 GiB effective cap of the 40 GB slice;
    # 40 GB itself was raised from 20 GB for the t=8192 prefill runs, 2026-10-13).
    # Ascend950PR (~123 GiB/card, 1 rank/card) fits 60 GB slice + 33.8 GiB
    # workspace + weights. Override via ZBAL_LOCAL_MEM_SIZE (bytes) or
    # ZBAL_LOCAL_MEM_SIZE_MB when memory-constrained test environments fail
    # to allocate the slice.
    local_mem_size_mb = int(os.getenv("ZBAL_LOCAL_MEM_SIZE_MB", "61440"))
    local_mem_size = int(os.getenv("ZBAL_LOCAL_MEM_SIZE", str(local_mem_size_mb * 1024 * 1024)))
    # dispatch_ffn_combine uses 1/3 of the exchange space as the zbal state
    # window; 2048 KB is too small for the soft-sync offset. 8192 KB gives
    # ~2.6 MB state window, which is enough. Unit is KB.
    local_meta_size = int(os.getenv("ZBAL_COMM_META_SPACE_SIZE_KB", "8192"))
    # Fixed default for back-compat; ZBAL_STORE_PORT lets RC/batch runs dodge
    # transient collisions when another process on the host holds 23350 (the
    # smem TCP store bind failure cascades into "gva space not inited").
    g_ip_port = f"tcp://{ip}:{os.getenv('ZBAL_STORE_PORT', '23350')}"
    zbal_set_logger_level(3)
    # Bring-up knob for the AIV-UDMA transport (0 = MTE, 3 = AIV_UDMA); the default keeps today's behavior.
    data_op_type = int(os.getenv("ZBAL_DATA_OP_TYPE", "0"))

    if pool_bytes is not None:
        # Pool-only mode: caller-sized symmetric pool, torch keeps its native allocator. The pool runs AIV for
        # dispatch and combine; the bootstrap adds the UDMA data path on its own for the weight prefetch.
        zbal_init_static_pool(world_size, local_rank, rank, pool_bytes,
                       comm_meta_space_size=local_meta_size,
                       data_op_type=data_op_type,
                       ip_port=g_ip_port)
    else:
        zbal_init(world_size, local_rank, rank, device_mem_size=local_mem_size,
                  comm_meta_space_size=local_meta_size,
                  data_op_type=data_op_type,
                  ip_port=g_ip_port)
    meta_addr = 0

    npu_tensor = torch.zeros(10, device="npu")
    mode = "pool" if pool_bytes is not None else "takeover"
    logging.info(f"rank[{rank}] register zbal mode={mode} pool_bytes={pool_bytes} "
                 f"slice={local_mem_size if pool_bytes is None else '-'} "
                 f"{meta_addr=} {local_meta_size=} {npu_tensor=}")


def init_dist(local_rank: int, num_local_ranks: int, backend="zbal", pool_bytes=None):
    # NOTES: you may rewrite this function with your own cluster settings
    ip = os.getenv("MASTER_ADDR", "127.0.0.1")
    port = int(os.getenv("MASTER_PORT", "8365"))
    num_nodes = int(os.getenv("WORLD_SIZE", 1))
    node_rank = int(os.getenv("RANK", 0))

    global_rank = node_rank * num_local_ranks + local_rank
    world_size = num_nodes * num_local_ranks
    if backend == "zbal":
        register_zbal(local_rank, global_rank, world_size, ip, port, pool_bytes=pool_bytes)

    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")

    # 切换 hccl/zbal
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://{ip}:{port}",
        world_size=world_size,
        rank=global_rank,
    )
    logging.info(f"init group success on rank {local_rank=} {world_size=}")

    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(device)
    group = dist.new_group(list(range(world_size)))
    return dist.get_rank(), dist.get_world_size(), group


def inplace_unique(x: torch.Tensor, num_slots: int):
    assert x.dim() == 2
    mask = x < 0
    x_padded = x.masked_fill(mask, num_slots)
    bin_count = torch.zeros((x.size(0), num_slots + 1), dtype=x.dtype, device=x.device)
    bin_count.scatter_add_(1, x_padded, torch.ones_like(x_padded))
    bin_count = bin_count[:, :num_slots]
    sorted_bin_count, sorted_bin_idx = torch.sort(bin_count, dim=-1, descending=True)
    sorted_bin_idx.masked_fill_(sorted_bin_count == 0, -1)
    sorted_bin_idx = torch.sort(sorted_bin_idx, descending=True, dim=-1).values
    x[:, :].fill_(-1)
    valid_len = min(num_slots, x.size(1))
    x[:, :valid_len] = sorted_bin_idx[:, :valid_len]


def bench(fn, num_warmups: int = 50, num_tests: int = 50, post_fn=None):
    logging.info("inside bench")
    device = torch.device("npu")
    torch.npu.synchronize()

    # Flush L2 cache with 256 MB data
    cache = torch.empty(int(256e6 // 4), dtype=torch.int32, device=device)

    # Warmup
    for _ in range(num_warmups):
        fn()

    # Flush L2 cache
    cache.zero_()
    torch.npu.synchronize()

    # Timing
    times = []
    for _ in range(num_tests):
        torch.npu.synchronize()
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)

        start.record()
        fn()
        end.record()

        if post_fn is not None:
            post_fn()

        torch.npu.synchronize()
        elapsed_time = start.elapsed_time(end) / 1e3  # ms -> s
        times.append(elapsed_time)

    times = np.array(times[1:])  # Remove the first timing
    return np.average(times), np.min(times), np.max(times)


def per_token_cast_back(x_fp8: torch.Tensor, x_scales: torch.Tensor):
    if x_fp8.numel() == 0:
        return x_fp8.to(torch.bfloat16)
    if x_scales.dtype == torch.int:
        x_scales = x_scales.view(dtype=torch.int8).to(torch.int) << 23
        x_scales = x_scales.view(dtype=torch.float)
    x_fp32 = x_fp8.to(torch.float32).view(x_fp8.size(0), -1, 128)
    x_scales = x_scales.view(x_fp8.size(0), -1, 1)
    return (x_fp32 * x_scales).view(x_fp8.shape).to(torch.bfloat16)


def per_block_cast_back(x_fp8: torch.Tensor, x_scales: torch.Tensor, block_size: int = 32):
    """Dequantize MXFP8 data (e8m0 block scales) back to bf16, mirroring the kernel quant."""
    if x_fp8.numel() == 0:
        return x_fp8.to(torch.bfloat16)
    exp = x_scales.view(dtype=torch.uint8).to(torch.int32) - 127
    scales = torch.exp2(exp.to(torch.float32))
    x_f32 = x_fp8.to(torch.float32).view(x_fp8.size(0), -1, block_size)
    scales = scales.view(x_fp8.size(0), -1, 1)
    return (x_f32 * scales).view(x_fp8.shape).to(torch.bfloat16)


def calc_diff(x: torch.Tensor, y: torch.Tensor):
    x, y = x.double() + 1, y.double() + 1
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return (1 - sim).item()


class EmptySuppress:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


class SuppressStdoutStderr:
    def __enter__(self):
        self.outnull_file = open(os.devnull, "w")
        self.errnull_file = open(os.devnull, "w")

        self.old_stdout_fileno_undup = sys.stdout.fileno()
        self.old_stderr_fileno_undup = sys.stderr.fileno()

        self.old_stdout_fileno = os.dup(sys.stdout.fileno())
        self.old_stderr_fileno = os.dup(sys.stderr.fileno())

        self.old_stdout = sys.stdout
        self.old_stderr = sys.stderr

        os.dup2(self.outnull_file.fileno(), self.old_stdout_fileno_undup)
        os.dup2(self.errnull_file.fileno(), self.old_stderr_fileno_undup)

        sys.stdout = self.outnull_file
        sys.stderr = self.errnull_file
        return self

    def __exit__(self, *_):
        sys.stdout = self.old_stdout
        sys.stderr = self.old_stderr

        os.dup2(self.old_stdout_fileno, self.old_stdout_fileno_undup)
        os.dup2(self.old_stderr_fileno, self.old_stderr_fileno_undup)

        os.close(self.old_stdout_fileno)
        os.close(self.old_stderr_fileno)

        self.outnull_file.close()
        self.errnull_file.close()


def bench_kineto(
        fn,
        kernel_names: Union[str, tuple],
        num_tests: int = 100,
        suppress_kineto_output: bool = False,
        trace_path: Optional[str] = None,
        barrier_comm_profiling: bool = False,
        num_kernels_per_period: int = 1,
        return_raw: bool = False,
):
    # Profile
    suppress = SuppressStdoutStderr if suppress_kineto_output else EmptySuppress
    with suppress():
        schedule = torch_npu.profiler.schedule(wait=1, warmup=0, active=1, repeat=1)
        with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU], schedule=schedule
        ) as prof:
            for i in range(2):
                # NOTES: use a large kernel and a barrier to eliminate the unbalanced CPU launch overhead
                if barrier_comm_profiling:
                    lhs = torch.randn((8192, 8192), dtype=torch.float, device="npu")
                    rhs = torch.randn((8192, 8192), dtype=torch.float, device="npu")
                    lhs @ rhs
                    dist.all_reduce(torch.ones(1, dtype=torch.float, device="npu"))
                dist.barrier()
                for _ in range(num_tests):
                    fn()
                torch.npu.synchronize()
                prof.step()

    # Parse the profiling table
    assert isinstance(kernel_names, str) or isinstance(kernel_names, tuple)
    is_tuple = isinstance(kernel_names, tuple)

    kernel_names = (kernel_names,) if not is_tuple else kernel_names
    assert all(isinstance(name, str) for name in kernel_names)
    # Expand the kernels by periods

    # If the json file exists, `torch_npu.profiler.export_chrome_trace` will use the append write mode,
    # which will cause problems with the json format,
    # so here we use a random file name instead of creating a temporary file
    temp_path = Path(tempfile.gettempdir()) / f"trace_{uuid.uuid4().hex}.json"

    prof.export_chrome_trace(temp_path)
    profile_data = json.loads(Path(temp_path).read_text())

    # Return average kernel durations
    kernel_durations = []
    for kernel_prefix in kernel_names:
        events = [event for event in profile_data if event["name"].startswith(kernel_prefix)]
        assert len(events) > 0, f"No kernel with prefix '{kernel_prefix}' found in trace"
        matched_names = set(event["name"] for event in events)
        assert len(matched_names) == 1, (
            f"Prefix '{kernel_prefix}' matches multiple kernels: {matched_names}"
        )
        events = sorted(events, key=lambda event: event["ts"])
        durations = [event["dur"] / 1e6 for event in events]  # seconds (from chrome trace µs)
        dur_us = [f"{d * 1e6:.1f}" for d in durations]         # µs for logging
        logging.info(f"[PROF] Kernel duration (us) = [{', '.join(dur_us)}]")

        if num_kernels_per_period > 1:
            assert len(durations) % num_kernels_per_period == 0
            num_kernel_patterns = len(durations) // num_kernels_per_period
            kernel_durations.append(
                [
                    sum(durations[j::num_kernels_per_period]) / num_kernel_patterns
                    for j in range(num_kernels_per_period)
                ]
            )
        else:
            num_kernel_patterns = len(durations)
            kernel_durations.append(sum(durations) / num_kernel_patterns)

    # Save chrome traces
    if trace_path is not None:
        prof.export_chrome_trace(trace_path)

    os.unlink(temp_path)

    # Return execution durations (seconds)
    result = kernel_durations if is_tuple else kernel_durations[0]
    # If raw durations requested, also return the list for stats
    return (result, durations) if return_raw else result


def hash_tensor(t: torch.Tensor):
    return t.view(torch.int8).sum().item()


def get_moe_expert_token_nums_type() -> int:
    """Dispatch token-count output format: 0 = prefix sum, 1 = per-expert count (default)."""
    raw = os.getenv("MOE_EXPERT_TOKEN_NUMS_TYPE", "1")
    assert raw in ("0", "1"), f"invalid MOE_EXPERT_TOKEN_NUMS_TYPE: {raw}, expect 0 or 1"
    return int(raw)


def calc_recv_tokens_per_expert_golden(
    topk_idx: torch.Tensor,
    num_local_experts: int,
    expert_offset: int,
    alignment: int = 1,
    group=None,
    num_total_experts: int = None,
) -> torch.Tensor:
    """Golden per-expert received token counts derived from topk_idx (global expert ids, < 0 dropped).

    Each rank only knows its own topk_idx, while the dispatch receive count aggregates selections
    from all ranks. When `group` is given, per-expert counts are aggregated across the group.

    NOTES: aggregation uses `all_gather_into_tensor` on the default group (same pattern as
    `calculate_avg_stats`, verified to coexist with live low-latency buffers). A zbal-backend
    `all_reduce` on a `new_group` subgroup deadlocks with the LL dispatch/combine channels.
    """
    valid = topk_idx.detach().cpu().flatten()
    valid = valid[valid >= 0].to(torch.long)
    counts = torch.bincount(valid, minlength=expert_offset + num_local_experts)
    if group is not None:
        assert num_total_experts is not None, "num_total_experts is required for cross-rank aggregation"
        counts = torch.bincount(valid, minlength=num_total_experts)
        local_counts = counts.to(torch.int).to("npu")
        world_size = dist.get_world_size()
        gather_counts = torch.zeros((world_size, num_total_experts), dtype=torch.int, device="npu")
        dist.all_gather_into_tensor(gather_counts, local_counts)
        counts = gather_counts.sum(dim=0).cpu().to(torch.long)
    local = counts[expert_offset : expert_offset + num_local_experts].clone()
    if alignment > 1:
        local = torch.div(local + alignment - 1, alignment, rounding_mode="floor") * alignment
    return local


def verify_recv_tokens_per_expert(
    recv_tokens_per_expert,
    topk_idx: torch.Tensor,
    num_local_experts: int,
    expert_offset: int,
    alignment: int = 1,
    rank: int = 0,
    group=None,
    num_total_experts: int = None,
    golden_counts: torch.Tensor = None,
):
    """Verify dispatch token-count output against the golden reference.

    The output format follows MOE_EXPERT_TOKEN_NUMS_TYPE: 1 (default) per-expert count, 0 prefix sum.
    `recv_tokens_per_expert` can be a device tensor or a python list (normal-mode dispatch output).

    Golden source, either one:
    - `golden_counts`: precomputed cross-rank per-expert counts of this rank's local experts
      (raw counts, NOT prefix-summed). Use it when the caller already holds an aggregated
      ground truth (e.g. an all-reduced num_tokens_per_expert) to avoid a duplicate collective.
    - topk_idx-derived: pass `group` (+ `num_total_experts`) to aggregate selections from all ranks.
    """
    token_nums_type = get_moe_expert_token_nums_type()
    if golden_counts is not None:
        golden = golden_counts.detach().cpu().to(torch.long).flatten()
        assert golden.numel() == num_local_experts, (
            f"[rank {rank}] golden_counts size {golden.numel()} != num_local_experts {num_local_experts}"
        )
    else:
        golden = calc_recv_tokens_per_expert_golden(
            topk_idx, num_local_experts, expert_offset, alignment, group=group, num_total_experts=num_total_experts
        )
    if token_nums_type == 0:
        golden = torch.cumsum(golden, dim=0)
    if isinstance(recv_tokens_per_expert, torch.Tensor):
        actual = recv_tokens_per_expert.detach().cpu().to(torch.long).flatten()
    else:
        # device="cpu" is required: tests set a global npu default device, which would
        # otherwise place this tensor on npu and break the CPU-side torch.equal below.
        actual = torch.tensor(list(recv_tokens_per_expert), dtype=torch.long, device="cpu")
    assert actual.numel() == num_local_experts, (
        f"[rank {rank}] recv token nums size {actual.numel()} != num_local_experts {num_local_experts}"
    )
    assert torch.equal(actual, golden), (
        f"[rank {rank}] dispatch token count verification FAILED (MOE_EXPERT_TOKEN_NUMS_TYPE={token_nums_type}, "
        f"alignment={alignment}): actual={actual.tolist()}, golden={golden.tolist()}"
    )
    shown = actual.tolist() if num_local_experts <= 16 else f"sum={int(actual.sum())}"
    logger.info(
        f"[rank {rank}] dispatch token count format verified (MOE_EXPERT_TOKEN_NUMS_TYPE={token_nums_type}): {shown}"
    )


def calculate_avg_stats(
    dispatch_t,
    num_dispatch_comm_bytes,
    combine_t,
    num_combine_comm_bytes,
    rank,
    num_ranks,
    root_rank: 0,
    quant_type: str = "",
):
    # dispatch_t / combine_t: the unit is second
    local_stats = torch.tensor(
        [
            dispatch_t * 1e6,
            num_dispatch_comm_bytes,
            combine_t * 1e6,
            num_combine_comm_bytes,
        ],
        dtype=torch.float64,
        device="npu",
    )

    # 创建用于 all_gather 的输出张量（[num_ranks, 4]）
    gather_stats = torch.zeros(
        (num_ranks, 4), dtype=torch.float64, device="npu"
    )
    dist.all_gather_into_tensor(gather_stats, local_stats, group=None)
    if rank == root_rank:
        dispatch_latency = gather_stats[:, 0]  # us
        dispatch_bytes = gather_stats[:, 1]  # bytes
        combine_latency = gather_stats[:, 2]  # us
        combine_bytes = gather_stats[:, 3]  # bytes

        avg_dispatch_lat = torch.mean(dispatch_latency)
        avg_dispatch_bytes = torch.mean(dispatch_bytes)
        avg_combine_lat = torch.mean(combine_latency)
        avg_combine_bytes = torch.mean(combine_bytes)

        avg_dispatch_bw = avg_dispatch_bytes / avg_dispatch_lat * 1e-3  # GB/s
        avg_combine_bw = avg_combine_bytes / avg_combine_lat * 1e-3  # GB/s
        quant_tag = f" (quant_type={quant_type})" if quant_type else ""
        logging.info(
            "\n\n"
            f"Average Dispatch bandwidth{quant_tag}: {avg_dispatch_bw:.2f} GB/s, "
            f"avg_t={avg_dispatch_lat:.2f} us\n"
            f"Average Combine bandwidth{quant_tag}: {avg_combine_bw:.2f} GB/s, "
            f"avg_t={avg_combine_lat:.2f} us\n\n"
        )
