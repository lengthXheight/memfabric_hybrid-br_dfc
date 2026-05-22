#!/usr/bin/env python3
"""
Cross-backend performance comparison for dispatch_ffn_combine.

Compares three backends under identical configs & data:
  1. deep_ep    — deep_ep fused_deep_moe with DISPATCH_FFN_COMBINE (INT8, original HCCL)
  2. zbal-dfc   — zbal dispatch_ffn_combine (INT8, our migration)
  3. zbal-fmoe  — zbal fused_deep_moe (BF16 path, previously migrated)

deep_ep runs first via init_dist("hccl") in a separate spawn; zbal backends
run second via init_dist("zbal").  Results merged into a single report.

Usage:
  python cmp_dispatch_ffn_combine.py                                # DSv3-style
  python cmp_dispatch_ffn_combine.py -p 4 -t 32 --hidden 2048 --ffn-dim 1536 -e 64 -k 8
"""

import argparse
import json
import logging
import os
import sys
import tempfile

import numpy as np
import torch
import torch.distributed as dist
import torch_npu
from utils import bench_kineto, init_dist

torch_npu.npu.config.allow_internal_format = True

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def scale_from_float_to_int64(scale):
    return torch.from_numpy(
        np.frombuffer(scale.cpu().float().numpy().tobytes(), dtype=np.int32).astype(np.int64)
    ).to(scale.device)


def generate_data(rank, bs, hidden, ffn_dim, num_experts, num_topk, num_ranks):
    # Deterministic seed from config — same inputs across runs, no random variance.
    seed = hash((bs, hidden, ffn_dim, num_experts, num_topk, num_ranks)) & 0x7FFFFFFF
    torch.manual_seed(seed + rank)  # per-rank different seed from same config base
    nle = num_experts // num_ranks
    x = (torch.rand((bs, hidden), device="npu") * 10 - 5).to(torch.bfloat16)
    # Random expert routing with deterministic seed: experts naturally spread
    # across ranks, ensuring cross-rank VECIN remote reads are exercised.
    eid = torch.randint(0, num_experts, (bs, num_topk), dtype=torch.int32, device="npu")
    esc = torch.rand((bs, num_topk), dtype=torch.float32, device="npu")
    g2_dim = ffn_dim // 2
    w1 = torch.randint(-16, 16, (nle, hidden, ffn_dim), dtype=torch.int8, device="npu")
    s1_f = torch.rand((nle, ffn_dim), dtype=torch.float32, device="npu") * 0.003 + 0.0015
    w2 = torch.randint(-16, 16, (nle, g2_dim, hidden), dtype=torch.int8, device="npu")
    s2_f = torch.rand((nle, hidden), dtype=torch.float32, device="npu") * 0.003 + 0.0015
    s1 = scale_from_float_to_int64(s1_f).contiguous()
    s2 = scale_from_float_to_int64(s2_f).contiguous()
    w1_nz = torch_npu.npu_format_cast(w1, 29)
    w2_nz = torch_npu.npu_format_cast(w2, 29)
    return x, eid, esc, w1_nz, s1, s1_f, w2_nz, s2, s2_f, nle


def kineto_stats(fn, kernel_name, num_warmups, num_iters, num_ranks):
    """Warmup + bench_kineto → aggregated avg/min/max/p95 across all ranks.

    max is the average of per-iteration cross-rank maximums: for each of the
    num_iters iterations we take max kernel time across all ranks (slowest rank
    gates the EP step), then average those per-iteration max values.  This is
    more stable than the single global max which is just one outlier sample.
    """
    for _ in range(num_warmups):
        fn()
        torch.npu.synchronize()
    dist.barrier()
    avg_s, raw_s = bench_kineto(fn, kernel_names=kernel_name, num_tests=num_iters,
                                suppress_kineto_output=True, barrier_comm_profiling=True,
                                trace_path=None, return_raw=True)
    raw_us = [d * 1e6 for d in raw_s]
    # Gather unsorted (chronological order preserved) so we can pair iterations
    # across ranks by index.
    all_raw = [None] * num_ranks
    dist.all_gather_object(all_raw, raw_us)

    # Per-iteration max across ranks.  Iterations are aligned by dist.barrier()
    # before the kernel loop, so index i on rank A ≈ index i on rank B.
    per_iter_max = [max(rank_us[i] for rank_us in all_raw if i < len(rank_us))
                    for i in range(num_iters)]
    avg_per_iter_max = sum(per_iter_max) / len(per_iter_max)

    # Per-rank stats (using unsorted per-rank data)
    per_rank = {}
    for r in range(num_ranks):
        data = all_raw[r]
        if data:
            per_rank[r] = {"avg": sum(data) / len(data), "max": max(data)}

    # Global (merged) stats for avg/min/p95
    merged = sorted(sum(all_raw, []))
    n = len(merged)
    return {"avg": sum(merged)/n, "min": min(merged),
            "max": avg_per_iter_max,
            "p95": merged[int(n*0.95)], "per_rank": per_rank}


# ---------------------------------------------------------------------------
# Step 1: deep_ep (HCCL backend, runs first — no zbal loaded)
# ---------------------------------------------------------------------------
DEEP_EP_OUT = os.environ.get("DEEP_EP_OUT", os.path.join(tempfile.gettempdir(), "deep_ep_cmp.json"))


def run_deep_ep(rank, num_ranks, args):
    import deep_ep
    from deep_ep.buffer import FuseMode

    _, _, group = init_dist(rank, num_ranks, "hccl")
    bs, h, ffn, ne, tk = args.num_tokens, args.hidden, args.ffn_dim, args.num_experts, args.num_topk
    nle = ne // num_ranks
    x, eid, esc, w1, s1, _, w2, s2, _, _ = generate_data(rank, bs, h, ffn, ne, tk, num_ranks)
    max_out = bs * tk * num_ranks

    num_rdma = deep_ep.Buffer.get_low_latency_rdma_size_hint(bs, h, num_ranks, ne)
    buf = deep_ep.Buffer(group, num_nvl_bytes=0, num_rdma_bytes=num_rdma,
                          low_latency_mode=True, num_qps_per_rank=nle)

    def fn():
        dist.barrier()
        return buf.fused_deep_moe(
            x=x, topk_idx=eid, topk_weights=esc,
            gmm1_permuted_weight=w1, gmm1_permuted_weight_scale=s1,
            gmm2_weight=w2, gmm2_weight_scale=s2,
            num_max_dispatch_tokens_per_rank=max_out,
            num_experts=ne, quant_mode=1, fuse_mode=FuseMode.DISPATCH_FFN_COMBINE)

    stats = kineto_stats(fn, "DispatchFFNCombine", args.num_warmups, args.num_iters, num_ranks)
    if args.single_backend:
        if rank == 0:
            print(f"RESULT backend=deep-ep avg_us={stats['avg']:.1f} min_us={stats['min']:.1f} max_us={stats['max']:.1f} p95_us={stats['p95']:.1f}",
                  file=sys.stdout)
    else:
        if rank == 0:
            with open(DEEP_EP_OUT, "w") as f:
                json.dump(stats, f)
            logging.info(f"[deep-ep] stats saved to {DEEP_EP_OUT}: {stats}")
    dist.barrier()


# ---------------------------------------------------------------------------
# Step 2: zbal backends
# ---------------------------------------------------------------------------
def run_cmp_zbal(rank, num_ranks, args, backend_name):
    """Benchmark a single zbal backend in its own spawn process."""
    _, _, group = init_dist(rank, num_ranks, "zbal")
    bs, h, ffn, ne, tk = args.num_tokens, args.hidden, args.ffn_dim, args.num_experts, args.num_topk
    nle = ne // num_ranks
    max_out = bs * tk * num_ranks
    tag = f"h{h}_f{ffn}_ep{num_ranks}_bs{bs}_e{ne}_k{tk}"
    logging.info(f"[rank {rank}] Config: {tag}  backend: {backend_name}")

    x, eid, esc, w1_nz, s1, s1_f, w2_nz, s2, s2_f, _ = generate_data(rank, bs, h, ffn, ne, tk, num_ranks)
    from zbal import Buffer

    if backend_name == "zbal-dfc":
        buf = Buffer(group, num_nvl_bytes=0, num_rdma_bytes=0, low_latency_mode=False)
        def fn():
            dist.barrier()
            return buf.dispatch_ffn_combine(
                x=x, topk_idx=eid, weight1=w1_nz, scale1=s1, weight2=w2_nz, scale2=s2,
                topk_weights=esc, max_output_size=max_out, num_experts=ne, quant_mode=1)
        kernel_name = "dispatch_ffn_combine"
    else:  # zbal-fmoe
        buf = Buffer(group, num_nvl_bytes=0, num_rdma_bytes=0, low_latency_mode=False)
        def fn():
            dist.barrier()
            return buf.fused_deep_moe(
                x=x, topk_idx=eid,
                gmm1_permuted_weight=w1_nz, gmm1_permuted_weight_scale=s1_f,
                gmm2_weight=w2_nz, gmm2_weight_scale=s2_f.to(torch.bfloat16).contiguous(),
                topk_weights=esc,
                num_experts=ne, quant_mode=0, num_max_dispatch_tokens_per_rank=0)
        kernel_name = "fused_deep_moe"

    logging.info(f"[rank {rank}] Benchmarking {backend_name}...")
    result = kineto_stats(fn, kernel_name, args.num_warmups, args.num_iters, num_ranks)

    if args.single_backend:
        if rank == 0:
            print(f"RESULT backend={backend_name} avg_us={result['avg']:.1f} min_us={result['min']:.1f} max_us={result['max']:.1f} p95_us={result['p95']:.1f}",
                  file=sys.stdout)
    else:
        out_path = os.environ.get("ZBAL_" + backend_name.upper().replace("-", "_") + "_OUT",
                                   os.path.join(tempfile.gettempdir(), f"zbal_{backend_name}.json"))
        if rank == 0:
            with open(out_path, "w") as f:
                json.dump({backend_name: result}, f)
            logging.info(f"[{backend_name}] stats saved to {out_path}")
    dist.barrier()


def aggregate_and_report(args, tag):
    """Load results from all backends (file-based IPC) and print report."""
    order = ["deep-ep", "zbal-dfc", "zbal-fmoe"]
    results = {}

    for name in order:
        if name == "deep-ep":
            path = os.environ.get("DEEP_EP_OUT", os.path.join(tempfile.gettempdir(), "deep_ep_cmp.json"))
        else:
            path = os.path.join(tempfile.gettempdir(), f"zbal_{name}.json")
        try:
            with open(path) as f:
                data = json.load(f)
            # deep-ep saves raw stats dict; zbal backends save {name: stats}
            if name in data:
                stats = data[name]
            else:
                stats = data  # raw deep-ep format
            if "per_rank" in stats:
                stats["per_rank"] = {int(k): v for k, v in stats["per_rank"].items()}
            results[name] = stats
            os.unlink(path)
        except FileNotFoundError:
            pass

    valid = {n: r for n, r in results.items() if r and n in order}
    hdr = f"{'backend':12s} | {'avg(us)':>10s} | {'min(us)':>10s} | {'max(us)':>10s} | {'p95(us)':>10s}"
    sep = "-" * len(hdr)
    print(f"\n=== {tag} ===\n{sep}\n{hdr}\n{sep}")
    for name in order:
        r = valid.get(name)
        if r:
            print(f"{name:12s} | {r['avg']:10.1f} | {r['min']:10.1f} | {r['max']:10.1f} | {r['p95']:10.1f}")
    print(sep)

    if valid:
        base_key = "deep-ep" if "deep-ep" in valid else next(iter(valid))
        base = valid[base_key]["avg"]
        print(f"\nRelative to {base_key} (kernel avg):")
        for name in order:
            if name in valid:
                print(f"  {name:12s}: {valid[name]['avg']/base:.2f}x" if base > 0 else f"  {name:12s}: inf")

    # Per-rank breakdown
    base_pr = valid.get("deep-ep", {}).get("per_rank", {}) if "deep-ep" in valid else {}
    for name in order:
        r = valid.get(name)
        if r and "per_rank" in r:
            pr = r["per_rank"]
            avgs_desc = sorted([pr[rk]["avg"] for rk in pr], reverse=True)
            maxs_desc = sorted([pr[rk]["max"] for rk in pr], reverse=True)
            avgs_s = ",".join(f"{v:.0f}" for v in avgs_desc)
            maxs_s = ",".join(f"{v:.0f}" for v in maxs_desc)
            print(f"\n  {name} per-rank  avg(us): [{avgs_s}]")
            print(f"  {name} per-rank  max(us): [{maxs_s}]")
            if base_pr and name != "deep-ep":
                base_worst = max(base_pr[rk]["max"] for rk in base_pr)
                our_worst = max(pr[rk]["max"] for rk in pr)
                print(f"  {name} per-rank max/ deep-ep: {our_worst/base_worst:.2f}x")
    print()


# ---------------------------------------------------------------------------
# Entry point: each backend in its own spawn (fresh process per backend)
# ---------------------------------------------------------------------------
def run_deep_ep_entry(rank, num_ranks, args):
    run_deep_ep(rank, num_ranks, args)


def run_zbal_dfc_entry(rank, num_ranks, args):
    run_cmp_zbal(rank, num_ranks, args, "zbal-dfc")


def run_zbal_fmoe_entry(rank, num_ranks, args):
    run_cmp_zbal(rank, num_ranks, args, "zbal-fmoe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-backend dispatch_ffn_combine perf comparison")
    parser.add_argument("-p", "--num-processes", type=int, default=4)
    parser.add_argument("-t", "--num-tokens", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--ffn-dim", type=int, default=4096)
    parser.add_argument("-e", "--num-experts", type=int, default=256)
    parser.add_argument("-k", "--num-topk", type=int, default=8)
    parser.add_argument("-w", "--num-warmups", type=int, default=10)
    parser.add_argument("-i", "--num-iters", type=int, default=100)
    parser.add_argument("--backend", choices=["deep-ep", "zbal-dfc", "zbal-fmoe"],
                        default="", help="run single backend only")
    args = parser.parse_args()
    args.single_backend = bool(args.backend)

    bs, h, ffn, ep, ne, tk = args.num_tokens, args.hidden, args.ffn_dim, args.num_processes, args.num_experts, args.num_topk
    tag = f"h{h}_f{ffn}_ep{ep}_bs{bs}_e{ne}_k{tk}"

    os.environ["HCCL_BUFFSIZE"] = "800"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29505"

    deep_ep_ok = False
    try:
        import deep_ep
        deep_ep_ok = True
    except ImportError:
        logging.warning("deep_ep not installed, skipping deep-ep backend")

    if args.single_backend:
        if args.backend == "deep-ep":
            if not deep_ep_ok:
                logging.error("deep_ep not installed")
                sys.exit(1)
            torch.multiprocessing.spawn(run_deep_ep_entry, args=(args.num_processes, args),
                                        nprocs=args.num_processes, join=True)
        elif args.backend == "zbal-dfc":
            torch.multiprocessing.spawn(run_zbal_dfc_entry, args=(args.num_processes, args),
                                        nprocs=args.num_processes, join=True)
        elif args.backend == "zbal-fmoe":
            torch.multiprocessing.spawn(run_zbal_fmoe_entry, args=(args.num_processes, args),
                                        nprocs=args.num_processes, join=True)
    else:
        # Original multi-backend comparison path
        import time

        if deep_ep_ok:
            logging.info("=== Step 1/3: deep_ep (HCCL) ===")
            torch.multiprocessing.spawn(run_deep_ep_entry, args=(args.num_processes, args),
                                        nprocs=args.num_processes, join=True)
            torch.npu.synchronize()
            torch.npu.empty_cache()
            time.sleep(2)

        logging.info("=== Step 2/3: zbal-dfc ===")
        torch.multiprocessing.spawn(run_zbal_dfc_entry, args=(args.num_processes, args),
                                    nprocs=args.num_processes, join=True)
        torch.npu.synchronize()
        torch.npu.empty_cache()
        time.sleep(2)

        logging.info("=== Step 3/3: zbal-fmoe ===")
        torch.multiprocessing.spawn(run_zbal_fmoe_entry, args=(args.num_processes, args),
                                    nprocs=args.num_processes, join=True)

        aggregate_and_report(args, tag)
