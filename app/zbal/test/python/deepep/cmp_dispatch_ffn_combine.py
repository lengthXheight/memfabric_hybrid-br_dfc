#!/usr/bin/env python3
"""
Cross-backend performance comparison for dispatch_ffn_combine.

Compares backends under identical configs & data:
  1. deep_ep    — deep_ep fused_deep_moe with DISPATCH_FFN_COMBINE (INT8, original HCCL)
  2. zbal-dfc   — zbal dispatch_ffn_combine (INT8, our migration)

deep_ep runs first via init_dist("hccl") in a separate spawn; the zbal backend
runs second via init_dist("zbal").  Results merged into a single report.

Usage:
  python cmp_dispatch_ffn_combine.py                                # DSv3-style
  python cmp_dispatch_ffn_combine.py -p 4 -t 32 --hidden 2048 --ffn-dim 1536 -e 64 -k 8
  ZBAL_DFC_BALANCE_TOKEN=256 ZBAL_DFC_BALANCE_SLOTS=4 python cmp_dispatch_ffn_combine.py ...  # balance on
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

from utils import bench_kineto, hash_tensor, init_dist

torch_npu.npu.config.allow_internal_format = True

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")

# ZBAL_CMP_DEBUG=1: per-stage trace logs (off by default, zero perf effect).
# ZBAL_CMP_HANG_TIMEOUT=<s>: faulthandler watchdog that dumps stacks and exits on a stuck rank.
CMP_DEBUG = os.environ.get("ZBAL_CMP_DEBUG", "") not in ("", "0")

# Expert-balance knobs are env-only - the single source of truth shared with the
# C++ chain. Spawned ranks inherit the parent env, so module-level reads agree.
BALANCE_TK = int(os.environ.get("ZBAL_DFC_BALANCE_TOKEN", "0") or 0)
BALANCE_SLOTS = int(os.environ.get("ZBAL_DFC_BALANCE_SLOTS", "4") or 4)


def install_hang_watchdog():
    try:
        timeout = int(os.environ.get("ZBAL_CMP_HANG_TIMEOUT", "0"))
    except ValueError:
        timeout = 0
    if timeout > 0:
        import faulthandler
        faulthandler.dump_traceback_later(timeout, exit=True)
        logging.info(f"hang watchdog armed: {timeout}s")

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
# Env-driven, not a module global: spawn workers re-import this module without
# running __main__, so a global assigned there never reaches them. Round-robins
# expert ids so every expert gets exactly bs*num_topk/num_experts rows, pinning
# per-expert M on the 16-row fractal boundary (mRound 16 vs 32).


def scale_from_float_to_int64(scale):
    return torch.from_numpy(
        np.frombuffer(scale.cpu().float().numpy().tobytes(), dtype=np.int32).astype(np.int64)
    ).to(scale.device)


# ---------------------------------------------------------------------------
# MXFP8 (weight1) support: module global set from --w1-fp8 before data gen.
# Per-32-block e8m0 = floor(log2(amax)) - emax, biased byte = e + 127 (OCP),
# payload = clamp(x/scale, ±fp8_max) rounded to fp8 (catlass ex53 semantics).
# ---------------------------------------------------------------------------
W1_FP8_FMT = None  # None = int8 W8A8; "e4m3"/"e5m2" = MXFP8 weight1 (zbal-dfc only)
# x dtype for the whole chain; --x-fp16 switches generate_data AND the
# closed-form check to fp16 (zbal-dfc only; the contract covers both dtypes).
X_DTYPE = torch.bfloat16
# Scenario mode (zbal-dfc only): "prefill" (default) or "decode"; P0 decode keeps
# prefill behavior - the flag exercises the mode plumbing end to end.
MODE = "prefill"
_FP8_PARAMS = {
    "e4m3": dict(emax=8, max_value=448.0, dtype=torch.float8_e4m3fn),
    "e5m2": dict(emax=15, max_value=57344.0, dtype=torch.float8_e5m2),
}


def mx_quant_along(mat, fmt, axis):
    """Per-32-block MX quantize along `axis`. Returns (payload fp8 tensor with
    the original layout, e_unbiased [..., kb] float, dequant float)."""
    p = _FP8_PARAMS[fmt]
    m = mat.float().movedim(axis, -1).contiguous()
    n = m.shape[-1]
    kb = (n + 31) // 32
    pad = kb * 32 - n
    if pad:
        m = torch.nn.functional.pad(m, (0, pad))
    blocks = m.view(*m.shape[:-1], kb, 32)
    amax = blocks.abs().amax(dim=-1)
    e = torch.where(amax > 0,
                    (amax.clamp_min(1e-30).log2().floor() - p["emax"]).clamp(-127, 127),
                    torch.zeros_like(amax))
    scale = torch.exp2(e)
    scaled = (blocks / scale.unsqueeze(-1)).clamp(-p["max_value"], p["max_value"])
    payload = scaled.to(p["dtype"])
    deq = payload.float() * scale.unsqueeze(-1)
    deq = deq.view(*m.shape)[..., :n].movedim(-1, axis).contiguous()
    payload = payload.view(*m.shape)[..., :n].movedim(-1, axis).contiguous()
    return payload, e, deq


def _zn_swizzle_2d(bytes2d):
    """ND [K, N] int8/uint8 -> catlass zN / CANN NZ fractal storage (same
    element count). Physical order per catlass zN GetOffset: n-fractal OUTER
    (stride K*32), k-fractal inner (stride 512), fractal itself 16k x 32n
    row-major — matches the green int8 chain's npu_format_cast(, 29) bytes and
    the kernel's CopyGmToL1<zN> block reads (blockLen 32B-units per col-fractal
    slice). Requires K%16==0 and N%32==0 (all test configs satisfy this)."""
    k, n = bytes2d.shape
    assert k % 16 == 0 and n % 32 == 0, f"zN swizzle needs K%16==0/N%32==0, got K={k} N={n}"
    return bytes2d.view(k // 16, 16, n // 32, 32).permute(2, 0, 1, 3).contiguous().view(k, n)


def prepare_w1_fp8(w1_int8, s1_f, fmt, nd_payload=False):
    """w1 logical [nle, K, N] int8 (+ per-channel scales s1_f [nle, N]) ->
    (fp8 payload tensor, logical shape kept, zN storage; MX scale uint8 [nle,
    kb*2*N] in the official [kbPair, N, 2] RowMajor-B layout the kernel's Nd2Nz
    staging expects; fp32 dequant [nle, K, N] for the reference).  The
    per-channel scale is folded into the fp8 values BEFORE quantization (e8m0
    absorbs any magnitude) so the fp8 chain computes the same math as the int8
    one; without it y1/y2 run ~1e5x larger and the fp16 gmC2 overflows."""
    p = _FP8_PARAMS[fmt]
    nle, k_dim, n_dim = w1_int8.shape
    kb = (k_dim + 31) // 32
    assert n_dim % 2 == 0 and k_dim % 64 == 0, "MX weight1 needs even N and K%64==0"
    pays, sbs, deqs = [], [], []
    for l in range(nle):
        w_scaled = w1_int8[l].float() * s1_f[l].unsqueeze(0)  # fold per-channel scale
        payload, e, deq = mx_quant_along(w_scaled, fmt, axis=0)  # blocks along K
        if nd_payload:
            # Official LayoutTagB=ColumnMajor ND storage: [n, k] linear bytes.
            pays.append(payload.t().contiguous().view(torch.uint8))
        else:
            sw = _zn_swizzle_2d(payload.view(torch.uint8))
            pays.append(sw)
        # B scale e8m0 packed per k-tile in the nN L1 byte order
        # [kTile][nGroup][pair][16n][2]; plain DataCopy staging (no Nd2Nz),
        # L1 K 256 -> capKb 8 -> 4 pairs per tile.
        sb = (e + 127).clamp(0, 254).to(torch.uint8)  # [N, kb] biased e8m0 bytes
        pairs = kb // 2
        tile_pairs = 4  # kernel MX capacity: L1 K 256 -> capKb 8 -> 4 pairs per tile
        tiles = (pairs + tile_pairs - 1) // tile_pairs
        if pairs % tile_pairs != 0:
            # Pad dead kb columns to full pair capacity so every k-tile stages whole.
            pad_kb = tiles * tile_pairs * 2 - kb
            sb = torch.nn.functional.pad(sb, (0, pad_kb))
            pairs = tiles * tile_pairs
        # Official ColumnMajor-isB GM layout: [N, kbRow] with kb padded to tile
        # capacity; staged via the Dn2Nz MxScaleB-ColumnMajor specialization, no repack.
        sbs.append(sb.contiguous().view(-1))
        deqs.append(deq)
    # [nle, N, K] view: the fp8 host/adaptor reads N from shape[1]; the zN bytes
    # are a permutation of the K*N region - the kernel takes pointer + tiling only.
    out_view = (nle, n_dim, k_dim)
    w1_nz = torch.stack(pays).view(p["dtype"]).view(*out_view).contiguous()
    s1_mx = torch.stack(sbs).contiguous()
    w1_deq = torch.stack(deqs).contiguous()
    return w1_nz, s1_mx, w1_deq


def generate_data(rank, bs, hidden, ffn_dim, num_experts, num_topk, num_ranks):
    # Deterministic seed from config — same inputs across runs, no random variance.
    seed = hash((bs, hidden, ffn_dim, num_experts, num_topk, num_ranks)) & 0x7FFFFFFF
    torch.manual_seed(seed + rank)  # per-rank different seed from same config base
    nle = num_experts // num_ranks
    x = (torch.rand((bs, hidden), device="npu") * 10 - 5).to(X_DTYPE)
    if os.environ.get("ZBAL_FP8_ONEHOT", "") not in ("", "0"):
        # A-leg address probe: token t is one-hot at k = t*hop (amplitude 4); a
        # best-k fit of gmC rows against dequant(w1) reveals where the A leg read.
        hop = 160 if os.environ.get("ZBAL_FP8_ONEHOT") in ("", "160") else int(os.environ["ZBAL_FP8_ONEHOT"])
        off = 16 if hop >= 32 else 0  # hop=1: positions t (window-boundary test)
        x = torch.zeros((bs, hidden), dtype=X_DTYPE, device="npu")
        for t in range(bs):
            x[t, t * hop + off] = 4.0
    # Random expert routing with deterministic seed: experts naturally spread
    # across ranks, ensuring cross-rank VECIN remote reads are exercised.
    eid = torch.randint(0, num_experts, (bs, num_topk), dtype=torch.int32, device="npu")
    if os.environ.get("ZBAL_UNIFORM_ROUTING", "") not in ("", "0"):
        # Cyclic round-robin with a per-rank offset of one local-expert block; the
        # non-divisible remainder lands in each rank's OWN block so per-expert group
        # sizes stay uniform. The randint above still consumes the same RNG state,
        # so downstream tensors stay bit-identical to random-routing runs.
        off = rank * (num_experts // num_ranks)
        eid = ((torch.arange(bs * num_topk, device="npu") + off) % num_experts).reshape(
            bs, num_topk).to(torch.int32)
        print(f"[uniform-routing] rank={rank} active: per-expert rows/rank="
              f"{bs * num_topk // num_experts} (+1 for first {bs * num_topk % num_experts} of own block)",
              file=sys.stdout, flush=True)
    esc = torch.rand((bs, num_topk), dtype=torch.float32, device="npu")
    g2_dim = ffn_dim // 2
    w1 = torch.randint(-16, 16, (nle, hidden, ffn_dim), dtype=torch.int8, device="npu")
    s1_f = torch.rand((nle, ffn_dim), dtype=torch.float32, device="npu") * 0.003 + 0.0015
    if os.environ.get("ZBAL_W1_EYE", "") not in ("", "0"):
        # B-leg oracle: B[k, n] = delta(k, n - shift) (MX-exact on one nonzero).
        # With the ONEHOT x, gmC row t must be 4.0 at column t+shift; the kmap fit
        # returns best-k == t iff the whole GEMM path (A leg, B leg, scales, C
        # write) is sound - a structural pattern independent of t convicts the
        # staging. ZBAL_W1_EYE=<shift> shifts the diagonal. Downstream stages are
        # meaningless under this override; only gmC probes matter.
        v_shift = os.environ.get("ZBAL_W1_EYE", "1")
        eye_shift = int(v_shift) if v_shift.isdigit() else 0
        w1 = torch.zeros((nle, hidden, ffn_dim), dtype=torch.int8, device="npu")
        d = min(hidden, ffn_dim - eye_shift)
        idx = torch.arange(d, device="npu")
        w1[:, idx, idx + eye_shift] = 1
        s1_f = torch.ones((nle, ffn_dim), dtype=torch.float32, device="npu")
    w2 = torch.randint(-16, 16, (nle, g2_dim, hidden), dtype=torch.int8, device="npu")
    s2_f = torch.rand((nle, hidden), dtype=torch.float32, device="npu") * 0.003 + 0.0015
    s1 = scale_from_float_to_int64(s1_f).contiguous()
    s2 = scale_from_float_to_int64(s2_f).contiguous()
    if W1_FP8_FMT is not None:
        # The 3510 official Gmm1/Gmm2OfficialMx LayoutTagB=ColumnMajor expects
        # ND [n, k] storage; ZBAL_FP8_ND_B=0 falls back to the zN packing (A/B check).
        nd_b = os.environ.get("ZBAL_FP8_ND_B", "1") not in ("", "0")
        w1_nz, s1, w1_deq_tmp = prepare_w1_fp8(w1, s1_f, W1_FP8_FMT, nd_payload=nd_b)
        del w1_deq_tmp  # 3.75GB fp32 per rank; the reference dequantizes lazily
        w2_nz, s2, _ = prepare_w1_fp8(w2, s2_f, W1_FP8_FMT, nd_payload=nd_b)
        # e8m0=255 census: 255 -> 2^128 -> fp16 inf on hardware (correlates with gmC tile inf).
        s1u = s1.view(torch.uint8)
        n255 = int((s1u == 255).sum())
        pos = (s1u == 255).nonzero().flatten()[:8].tolist()
        print(f"FP8P s1mx255: n={n255}/{s1u.numel()} first={pos}", file=sys.stdout, flush=True)
    else:
        w1_nz = torch_npu.npu_format_cast(w1, 29)
        w2_nz = torch_npu.npu_format_cast(w2, 29)
    return x, eid, esc, w1_nz, s1, s1_f, w2_nz, s2, s2_f, nle


def aggregate_cross_rank(all_raw, num_iters):
    """Aggregate per-rank chronological per-iteration durations (us) into stats.

    max is the average of per-iteration cross-rank maximums: for each of the
    num_iters iterations we take max kernel time across all ranks (slowest rank
    gates the EP step), then average those per-iteration max values.  This is
    more stable than the single global max which is just one outlier sample.
    """
    # Per-iteration max across ranks.  Iterations are aligned by dist.barrier()
    # before the kernel loop, so index i on rank A ≈ index i on rank B.
    per_iter_max = [max(rank_us[i] for rank_us in all_raw if i < len(rank_us))
                    for i in range(num_iters)]
    avg_per_iter_max = sum(per_iter_max) / len(per_iter_max)

    # Per-rank stats (using unsorted per-rank data)
    per_rank = {}
    for r in range(len(all_raw)):
        data = all_raw[r]
        if data:
            per_rank[r] = {"avg": sum(data) / len(data), "max": max(data)}

    # Global (merged) stats for avg/min/p95
    merged = sorted(sum(all_raw, []))
    n = len(merged)
    return {"avg": sum(merged)/n, "min": min(merged),
            "max": avg_per_iter_max,
            "p95": merged[int(n*0.95)], "per_rank": per_rank}


def kineto_stats(fn, kernel_name, num_warmups, num_iters, num_ranks):
    """Warmup + bench_kineto → aggregated avg/min/max/p95 across all ranks."""
    for i in range(num_warmups):
        fn()
        torch.npu.synchronize()
        if CMP_DEBUG:
            logging.info(f"[trace] {kernel_name}: warmup {i + 1}/{num_warmups} synced")
    dist.barrier()
    if CMP_DEBUG:
        logging.info(f"[trace] {kernel_name}: pre-bench barrier ok, entering bench_kineto")
    avg_s, raw_s = bench_kineto(fn, kernel_names=kernel_name, num_tests=num_iters,
                                suppress_kineto_output=True, barrier_comm_profiling=True,
                                trace_path=None, return_raw=True)
    raw_us = [d * 1e6 for d in raw_s]
    # Gather unsorted (chronological order preserved) so we can pair iterations
    # across ranks by index.
    all_raw = [None] * num_ranks
    dist.all_gather_object(all_raw, raw_us)
    return aggregate_cross_rank(all_raw, num_iters)


# ---------------------------------------------------------------------------
# Step 1: deep_ep (HCCL backend, runs first — no zbal loaded)
# ---------------------------------------------------------------------------
def output_hash_probe(rank, backend_name, fn):
    """Run fn a few times and print a per-tensor signature of the results.

    Two components per returned tensor: an exact byte hash (stable for
    expert_token_nums — must match across builds) and a float L1 checksum
    (robust to fp accumulation-order noise in the output, which is
    run-to-run nondeterministic on some configs, while still catching lost
    work: a collapsed computation shifts it by orders of magnitude).
    Three iterations expose iteration-to-iteration drift within one process.
    """
    fn()
    torch.npu.synchronize()
    sigs = []
    for _ in range(3):
        out = fn()
        parts = out if isinstance(out, tuple) else (out,)
        sigs.append("|".join(f"{hash_tensor(t)}:{t.float().abs().sum().item():.4e}" for t in parts))
    print(f"HASH backend={backend_name} rank={rank} sigs={';'.join(sigs)}",
          file=sys.stdout, flush=True)


def regenerate_weights(rank_q, bs, hidden, ffn, ne, tk, num_ranks):
    """Regenerate one rank's plain-ND expert weights from the shared seed.

    Mirrors generate_data's RNG consumption order exactly (x, eid, esc, w1,
    s1_f, w2, s2_f), so the returned weights are bit-identical to what the op
    under test consumed — without any cross-rank communication.
    """
    seed = hash((bs, hidden, ffn, ne, tk, num_ranks)) & 0x7FFFFFFF
    torch.manual_seed(seed + rank_q)
    nle = ne // num_ranks
    g2 = ffn // 2
    _ = (torch.rand((bs, hidden), device="npu") * 10 - 5).to(torch.bfloat16)
    _ = torch.randint(0, ne, (bs, tk), dtype=torch.int32, device="npu")
    _ = torch.rand((bs, tk), dtype=torch.float32, device="npu")
    w1 = torch.randint(-16, 16, (nle, hidden, ffn), dtype=torch.int8, device="npu")
    s1_f = torch.rand((nle, ffn), dtype=torch.float32, device="npu") * 0.003 + 0.0015
    w2 = torch.randint(-16, 16, (nle, g2, hidden), dtype=torch.int8, device="npu")
    s2_f = torch.rand((nle, hidden), dtype=torch.float32, device="npu") * 0.003 + 0.0015
    return w1, s1_f, w2, s2_f


def _ref_chunk_size(h, ffn):
    """Experts per batched-GEMM chunk, capped so the fp32 weight working set
    (chunk + MX round-trip intermediates, ~3x chunk) stays well under a GiB:
    a fixed chunk of 8 OOM'd ranks already at ~17 GiB device residency
    (8 ranks x 17 GiB ~= HBM) at h7168/ffn4096, where one expert's fp32 w1 is
    ~117 MiB (8 x 117 MiB = the failed 898 MiB allocation)."""
    return max(1, int(128 * 1024 * 1024 // max(h * ffn * 4, 1)))


def _ref_weight_batch(q, ls, bank, fp8_fmt, fp8_w1_bank, fp8_w2_bank):
    """Dequantized (and, in MXFP8 mode, MX round-tripped) weights for the
    local experts `ls` of owner rank q, stacked [g,h,ffn]/[g,ffn//2,h] for
    one batched GEMM (axis=1 batching preserves the per-expert 32-blocks)."""
    ls_t = torch.tensor(ls, device=bank[q][0].device)
    if fp8_fmt is None:
        w1_e = bank[q][0][ls_t].to(torch.float32) * bank[q][1][ls_t].unsqueeze(1)
        w2_e = bank[q][2][ls_t].to(torch.float32) * bank[q][3][ls_t].unsqueeze(1)
        return w1_e, w2_e
    w1_raw, s1_q = fp8_w1_bank[q]
    w1s = w1_raw[ls_t].float() * s1_q[ls_t].unsqueeze(1)
    w1_e = mx_quant_along(w1s, fp8_fmt, axis=1)[2]
    w2_raw, s2_q = fp8_w2_bank[q]
    w2s = w2_raw[ls_t].float() * s2_q[ls_t].unsqueeze(1)
    w2_e = mx_quant_along(w2s, fp8_fmt, axis=1)[2]
    return w1_e, w2_e


def reference_on_cpu():
    """Run the fp32 reference on the host instead of the NPU.

    A3 (910_9382) faults (507057) in the device-side reference chain after the
    DFC op although the op itself is exact, so the host is the reference there;
    A5 keeps the device path.
    """
    try:
        name = torch.npu.get_device_name()
    except Exception:
        return False
    return "950" not in name


def reference_dispatch_ffn(x, eid, esc, bank, num_ranks, nle, fp8_fmt=None, fp8_w1_bank=None, x_mx=None,
                           fp8_w2_bank=None, return_pairs=False, rank=None):
    """Pure-torch fp32 reference of the dispatch_ffn_combine math chain.

    bank: rank_q -> (w1 int8 [nle,h,ffn], s1_f [nle,ffn], w2 [nle,ffn//2,h],
    s2_f [nle,h]).  Computes x @ W1 -> SwiGLU -> @ W2 -> topK weighted
    combine in fp32, skipping the kernel's INT8 quantization (the tolerance
    absorbs that error, ~1e-2 relative).

    MXFP8 mode: pass fp8_fmt + fp8_w1_bank / fp8_w2_bank (rank_q -> the raw
    int8 w1/w2) and x_mx (MX-quantize-dequant emulated x). The GMM2 leg
    mirrors the kernel's full fp8 chain: the SwiGLU output is MX-emulated
    before @ dequant-w2.  Experts are bucketed by (token count, owner rank)
    and computed in batched bmm chunks (weight transforms stay lazy - a
    prebuilt fp32 bank for all ranks OOMs the device - and chunked to bound
    the transient fp32 working set)."""
    F = torch.nn.functional
    # A3's device-side fp32 reference faults (507057) after the exact DFC op - run on host there.
    use_cpu = reference_on_cpu()
    out_dev = x.device
    if use_cpu:
        bank = {q: tuple(t.cpu() for t in v) for q, v in bank.items()}
        if fp8_w1_bank is not None:
            fp8_w1_bank = {q: tuple(t.cpu() for t in v) for q, v in fp8_w1_bank.items()}
        if fp8_w2_bank is not None:
            fp8_w2_bank = {q: tuple(t.cpu() for t in v) for q, v in fp8_w2_bank.items()}
        if x_mx is not None:
            x_mx = x_mx.cpu()
        x, eid, esc = x.cpu(), eid.cpu(), esc.cpu()
    dev = x.device
    bs, h = x.shape
    tk = eid.shape[1]
    ffn = bank[0][0].shape[2]
    g2 = ffn // 2
    out = torch.zeros((bs, h), dtype=torch.float32, device=dev)
    tok_all = torch.arange(bs, device=dev).repeat_interleave(tk)
    eid_flat = eid.long().view(-1)
    src = (x_mx if x_mx is not None else x).to(torch.float32)
    wts_all = esc.view(-1).to(torch.float32)
    # Per-(token, topk-slot) contribution y2*wt in token-major order, for the
    # dead-pair attribution probe: the kernel's combine output equals this sum
    # minus whichever pairs landed in GMM1's dead tail.
    contribs = torch.zeros((bs * tk, h), dtype=torch.float32, device=x.device) if return_pairs else None
    pairs = {}
    for idx in range(bs * tk):
        pairs.setdefault(int(eid_flat[idx]), []).append(idx)
    buckets = {}
    for e, idxs in pairs.items():
        buckets.setdefault((len(idxs), e // nle), []).append((e, idxs))
    # Consume one owner rank's banks at a time and drop them after: all 8 int8
    # banks (~17 GiB) plus a ~0.9 GiB transient exceed the ~20 GiB per-process
    # device quota. Post-run probes only need this rank's OWN bank.
    for q in sorted({qq for _, qq in buckets}):
        for (c, _), group in sorted((k, v) for k, v in buckets.items() if k[1] == q):
            for g0 in range(0, len(group), _ref_chunk_size(h, ffn)):
                sub = group[g0:g0 + _ref_chunk_size(h, ffn)]
                flat = [i for _, idxs in sub for i in idxs]
                # Python-list indexing of an NPU tensor takes an implicit H2D copy that
                # faults on A3 (507057); an explicit device index tensor is supported.
                flat_t = torch.tensor(flat, dtype=torch.long, device=src.device)
                tok_sel = tok_all.index_select(0, flat_t)
                w1_e, w2_e = _ref_weight_batch(q, [e % nle for e, _ in sub], bank, fp8_fmt, fp8_w1_bank,
                                               fp8_w2_bank)
                rows = src.index_select(0, tok_sel).view(len(sub), c, h)
                y1 = torch.bmm(rows, w1_e)
                hid = F.silu(y1[..., :g2]) * y1[..., g2:]
                if fp8_fmt is not None and fp8_w2_bank is not None:
                    hid = mx_quant_along(hid, fp8_fmt, axis=2)[2]
                y2 = torch.bmm(hid, w2_e)
                yw = y2 * wts_all.index_select(0, flat_t).view(len(sub), c, 1)
                out.index_add_(0, tok_sel, yw.reshape(-1, h))
                if return_pairs:
                    contribs.index_copy_(0, flat_t, yw.reshape(-1, h))
                if os.environ.get("ZBAL_REF_SYNC", "") == "1":
                    # Force this bucket to complete so a fault is attributed to it.
                    torch.npu.synchronize()
                    print(f"REFSYNC rank={getattr(reference_dispatch_ffn, '_rank', -1)} q={q} "
                          f"flat={len(flat)} c={c} ok", file=sys.stdout, flush=True)
        if rank is None or q != rank:
            bank.pop(q, None)
            if fp8_w1_bank is not None:
                fp8_w1_bank.pop(q, None)
            if fp8_w2_bank is not None:
                fp8_w2_bank.pop(q, None)
            torch.npu.empty_cache()
    if use_cpu:
        out = out.to(out_dev)
        if contribs is not None:
            contribs = contribs.to(out_dev)
    if return_pairs:
        return out, contribs
    return out


def precision_report(rank, out, ref, rtol):
    """Compare against the fp32 reference with a noise model that matches the
    kernel: INT8 per-token quantization error is an absolute noise scaled by
    the token-row amplitude, and outputs are zero-centered, so element-wise
    rtol explodes on the ~half of elements where |ref| ~ 0.  The verdict
    therefore uses row-amplitude-normalized error; absolute stats and L1
    norms are printed alongside for diagnosis."""
    out_f = out.to(torch.float32)
    # NaN compares False against any threshold - zero it so it counts as bad.
    nan_mask = ~torch.isfinite(out_f)
    bad_nonfinite = int(nan_mask.sum().item())
    out_f = torch.where(nan_mask, torch.zeros_like(out_f), out_f)
    abs_err = (out_f - ref).abs()
    row_amp = ref.abs().amax(dim=1, keepdim=True).clamp_min(1e-3)
    row_rel = abs_err / row_amp
    max_row_rel = row_rel.max().item()
    p95_row_rel = torch.quantile(row_rel.flatten(), 0.95).item()
    bad = int((row_rel > rtol).sum().item())
    worst_tok = int(row_rel.max(dim=1).values.argmax().item())
    verdict = "PASS" if bad == 0 and bad_nonfinite == 0 else "FAIL"
    xdtype = "fp16" if X_DTYPE == torch.float16 else "bf16"
    print(f"PRECISION backend=zbal-dfc mode={MODE} x={xdtype} rank={rank} {verdict} max_row_rel={max_row_rel:.4f} "
          f"p95_row_rel={p95_row_rel:.4f} bad={bad}/{row_rel.numel()} nonfinite={bad_nonfinite} "
          f"worst_token={worst_tok} "
          f"max_abs={abs_err.max().item():.4f} out_l1={out_f.abs().sum().item():.3e} "
                  f"ref_l1={ref.abs().sum().item():.3e}", file=sys.stdout, flush=True)


def dead_pair_attribution(rank, out_t, ref, contribs, eid, rtol):
    """Attribute the remaining --check-precision error to GMM1 dead-tail rows
    vs independent combine/quantization error, without touching the kernel.

    The combine output of a token should equal the reference sum of its topK
    pair contributions minus whichever pairs landed in GMM1's dead tail (those
    rows compute to zero in gmC).  For each token a subset search over its tk
    pair contributions (drop 0/1/2) finds the best-fit live-only reference;
    tokens whose row error collapses under the drop are dead-row victims, the
    rest carry error the dead rows cannot explain."""
    import itertools
    from collections import Counter
    out_f = out_t.to(torch.float32)
    bs, h = out_f.shape
    tk = eid.shape[1]
    row_amp = ref.abs().amax(dim=1).clamp_min(1e-3)
    bad_full = int((((out_f - ref).abs() / row_amp.unsqueeze(1)) > rtol).sum())
    drops = []
    dead_pairs = []
    bad_adj = 0
    rel_after = []
    unexp = []
    for t in range(bs):
        pairs = contribs[t * tk:(t + 1) * tk]
        target = out_f[t]
        base = ref[t]
        best_err, best_s = None, ()
        for size in range(0, min(3, tk) + 1):
            for combo in itertools.combinations(range(tk), size):
                adj = base - pairs[list(combo)].sum(dim=0) if combo else base
                err = float((target - adj).abs().max())
                if best_err is None or err < best_err:
                    best_err, best_s = err, combo
        drops.append(len(best_s))
        dead_pairs.extend((t, int(eid[t, k])) for k in best_s)
        adj = base - pairs[list(best_s)].sum(dim=0) if best_s else base
        rr = (target - adj).abs() / row_amp[t]
        bad_adj += int((rr > rtol).sum())
        rel_after.append(float(rr.max()))
        if float(rr.max()) > rtol:
            unexp.append(t)
    rel_sorted = sorted(rel_after)
    p95_adj = rel_sorted[int(len(rel_sorted) * 0.95)] if rel_sorted else float("nan")
    hist = Counter(drops)
    print(f"FP8ATTR rank={rank} drop_hist={dict(sorted(hist.items()))} dead_pairs={len(dead_pairs)} "
          f"bad_full={bad_full}/{bs * h} bad_adj={bad_adj}/{bs * h} p95_adj={p95_adj:.4f} "
          f"unexplained_tok={len(unexp)}/{bs} {unexp[:12]} "
          f"unexp_maxrel={[(t, round(rel_after[t], 3)) for t in unexp[:8]]} "
          f"dead_first={[(t, e) for t, e in dead_pairs[:12]]}", file=sys.stdout, flush=True)


def precision_counts_check(rank, got, eid, ne, num_ranks):
    """Ground-truth check of expert_token_nums: bincount of ALL ranks' eid.

    Routing counts are exactly computable — each (token, k) pair contributes
    one row to its expert, so a mismatch here indicts routing/dispatch; a
    match moves suspicion to the GEMM/combine/unpermute stages (or weights).
    Supports both a global [ne] count vector and a local [nle] slice.
    """
    eids = [torch.empty_like(eid, dtype=torch.int64) for _ in range(num_ranks)]
    dist.all_gather(eids, eid.to(torch.int64))
    expected = torch.bincount(torch.cat([e.flatten() for e in eids]), minlength=ne)
    got = got.to(torch.int64).flatten()
    nle = ne // num_ranks
    if got.numel() == ne:
        pass
    elif got.numel() == nle:
        expected = expected[rank * nle:(rank + 1) * nle]
    else:
        print(f"COUNTS rank={rank} SKIP unexpected_shape={tuple(got.shape)}", file=sys.stdout, flush=True)
        return
    diff = (got - expected).abs()
    bad = int((diff != 0).sum().item())
    detail = ""
    if bad:
        idx = diff.nonzero().flatten()[:8].tolist()
        detail = " first_bad=" + str([(i, int(got[i]), int(expected[i])) for i in idx])
    print(f"COUNTS rank={rank} {'OK' if bad == 0 else 'MISMATCH'} bad={bad}/{expected.numel()}{detail}",
          file=sys.stdout, flush=True)


# ids 1 (uniform), 2 (random), 3 (singlehot), 4 (zipf) and 7 (dsv41 mix)
# retired - GSM8K measurements found 0/40 real layers in those families;
# ids kept vacant so seeds never alias them.
_BAL_PAT_ID = {"dispersed": 5, "normal": 6}


def _skew_weights(ne, nle, sigma_e, pat_seed):
    """Group-common expert weight table for one skewed MoE layer, calibrated
    against the DSV4.1 GSM8K measurements (8.74M picks):
      - per-expert lognormal tail: normal sigma_e=0.90 lands the smooth-layer
        band, dispersed sigma_e=1.35 the heavy band of the measured per-layer
        top-10/ne picks share 22-64% (dispersed-class mean ~51%) and the
        normalized entropy 0.59-0.85;
      - rank-block bias sigma_b 0.10 (48-expert continuous blocks) lands the
        max/min EP-rank load spread at the measured ~1.35x.
    The whole table draws from one group-common seed: hot experts are a layer
    property shared by every source rank, not a per-rank one."""
    gc = torch.Generator().manual_seed(pat_seed)
    # device= is mandatory: the ambient default device here is NPU, and a CPU
    # generator with default-device tensors raises at kernel dispatch.
    blk = torch.randn(ne // nle, generator=gc, device="cpu", dtype=torch.float64) * 0.10
    noise = torch.randn(ne, generator=gc, device="cpu", dtype=torch.float64) * sigma_e
    return (blk.repeat_interleave(nle) + noise).exp_()


def _routing_stat_line(tag, rank, eid, ne):
    """rank-0 self-report of the achieved skew-routing metrics, so the
    calibration above is verifiable on-machine (targets: top10 share 0.22-0.64,
    normalized entropy 0.59-0.85). Each rank's picks are an iid sample of the
    shared weight table, so rank 0's numbers estimate the layer's."""
    if rank != 0:
        return
    cnt = torch.bincount(eid.flatten().to(torch.int64).cpu(), minlength=ne).double()
    p = cnt / cnt.sum()
    top10 = cnt.topk(min(10, ne)).values.sum().item()
    nz = p[p > 0]
    log_ne = float(torch.log(torch.tensor(float(ne))).item())
    entropy = float(-(nz * nz.log()).sum().item()) / log_ne
    print(f"ROUTESTAT {tag} rank=0 top10_share={top10:.3f} norm_entropy={entropy:.3f}",
          file=sys.stdout, flush=True)


def _balance_routing(pattern, rank, bs, topk, ne, nle, out_device="npu"):
    """Deterministic per-pattern routing (fixed seeds - python's hash() is
    per-process salted, so never seed from it). normal / dispersed are the two
    DSV4.1-measured layer classes kept as separate scenarios, with the skew
    calibrated to the real numbers."""
    g = torch.Generator().manual_seed(20261012 + 997 * _BAL_PAT_ID[pattern] + rank)
    n = bs * topk
    if pattern == "normal":
        # DSV4.1 smooth-layer class (30/40 of real layers): lognormal expert
        # tail sigma 0.90 on a group-common table.
        w = _skew_weights(ne, nle, 0.90, 20261012 + 997 * _BAL_PAT_ID[pattern] + 9973)
        flat = torch.multinomial(w, n, replacement=True, generator=g)
    else:  # dispersed: DSV4.1 heavy-layer class (10/40 of real layers):
        # lognormal expert tail sigma 1.35 on a group-common table.
        w = _skew_weights(ne, nle, 1.35, 20261012 + 997 * _BAL_PAT_ID[pattern] + 9973)
        flat = torch.multinomial(w, n, replacement=True, generator=g)
    return flat.reshape(bs, topk).to(torch.int32).to(out_device)


# ---------------------------------------------------------------------------
# Closed-form exact check (--check-exact): special tensors whose whole-chain
# output is hand-predictable, asserted at ZERO tolerance (the complement of
# --check-precision). Any mismatch is a real defect; the failing row decodes.
#
# Construction (per rank, identical weights on all ranks):
#   - x[t] one-hot at column p_t (amplitude AMP): MX quantization round-trips
#     exactly and GEMM1's A leg reads exactly one weight row p_t.
#   - w1 gate half (< ffn/2) constant GATE: silu of it is exact in fp32.
#   - w1 up half carries u=1 only at column g2 + (p*nle + gl) % g2: the output
#     position q encodes BOTH the A-leg row p and the owner's local expert gl,
#     so a wrong A row / expert / routing lands at a decodable position.
#   - w2 diagonal (DIAG), s1 = s2 = 1, esc = 0.25, uniform round-robin routing
#     (slot s of rank r -> expert (s + r*nle) % E):
#     out[t] = 0.25 * UNIT * (#pairs of token t whose q equals the column).
#
# Value table (every intermediate exact):
#   int8: AMP=1.0 GATE=20 DIAG=1  -> y=silu(20)=20 exact, requant {0,127}
#   fp8 : AMP=2.0 GATE=224 DIAG=56 (e4m3 and e5m2 identical)
# Every MX block amax is a power of two or 7*2^m (payload on the format max),
# so floor/round/ceil scale conventions agree and dequant is bit-exact. fp8
# chain: payloadA=256, y1_gate=448, silu(448)=448, y1_up=2, y2=896 (exact
# requant), gmC2=50176 (fp16-exact), out unit 12544 (bf16-exact up to 8
# hits/token); the SwiGLU product keeps one 7-factor (A payload is 2^k).
# ---------------------------------------------------------------------------

def _exact_params():
    if W1_FP8_FMT is None:
        return dict(gate=20.0, amp=1.0, diag=1.0, unit=20.0)
    return dict(gate=224.0, amp=2.0, diag=56.0, unit=50176.0)


def _exact_generate(rank, num_ranks, bs, h, ffn, ne, tk):
    """Special-tensor inputs and logical weights for the closed-form check."""
    nle, g2 = ne // num_ranks, ffn // 2
    par = _exact_params()
    cols = (1 + torch.arange(bs) * num_ranks + rank) % (h - 2)
    cols = cols.to(torch.int64).to("npu")
    eid = ((torch.arange(bs * tk) + rank * nle) % ne).reshape(bs, tk).to(torch.int32).to("npu")
    esc = torch.full((bs, tk), 0.25, dtype=torch.float32, device="npu")
    x = torch.zeros((bs, h), dtype=X_DTYPE, device="npu")
    x[torch.arange(bs, device="npu"), cols] = par["amp"]
    w1 = torch.zeros((nle, h, ffn), dtype=torch.float32, device="npu")
    w1[:, :, :g2] = par["gate"]
    pp = torch.arange(h, device="npu").unsqueeze(0).expand(nle, h)
    gg = torch.arange(nle, device="npu").view(nle, 1).expand(nle, h)
    w1[gg, pp, g2 + (pp * nle + gg) % g2] = 1.0
    w2 = torch.zeros((nle, g2, h), dtype=torch.float32, device="npu")
    d = torch.arange(g2, device="npu")
    w2[:, d, d] = par["diag"]
    return par, cols, eid, esc, x, w1, w2


def _exact_pack(w1, w2, nle, h, ffn):
    """Pack per op convention (int8 zN / fp8 ND+e8m0) and self-check that the
    value table survives the packer's quantization bit-exactly."""
    if W1_FP8_FMT is None:
        w1p = torch_npu.npu_format_cast(w1.to(torch.int8), 29)
        w2p = torch_npu.npu_format_cast(w2.to(torch.int8), 29)
        s1 = scale_from_float_to_int64(torch.ones((nle, ffn), device="npu")).contiguous()
        s2 = scale_from_float_to_int64(torch.ones((nle, h), device="npu")).contiguous()
        return w1p, s1, w2p, s2
    w1p, s1, deq1 = prepare_w1_fp8(w1, torch.ones((nle, ffn), device="npu"), W1_FP8_FMT, nd_payload=True)
    w2p, s2, deq2 = prepare_w1_fp8(w2, torch.ones((nle, h), device="npu"), W1_FP8_FMT, nd_payload=True)
    if not (torch.equal(deq1, w1) and torch.equal(deq2, w2)):
        raise AssertionError("exact fp8 value table is not quantization-invariant; construction bug")
    return w1p, s1, w2p, s2


def _exact_expected(par, eid, cols, bs, h, ffn, nle):
    """Closed-form expected output, from the construction formulas alone."""
    g2 = ffn // 2
    gl = eid.to(torch.int64) % nle
    qq = (cols.unsqueeze(1) * nle + gl) % g2
    exp = torch.zeros((bs, h), dtype=torch.float32, device="npu")
    flat = (torch.arange(bs, device="npu").unsqueeze(1) * h + qq).flatten()
    src = torch.full((flat.numel(),), 0.25 * par["unit"], dtype=torch.float32, device="npu")
    exp.view(-1).index_add_(0, flat, src)
    return exp.to(X_DTYPE)


def _exact_expected_counts(rank, bs, tk, ne, nle, num_ranks):
    """expert_token_nums for this rank's local experts from the routing
    formula across ALL ranks (deterministic - no communication needed)."""
    counts = torch.zeros(ne, dtype=torch.int64)
    for r in range(num_ranks):
        counts += torch.bincount((torch.arange(bs * tk) + r * nle) % ne, minlength=ne)
    return counts[rank * nle:(rank + 1) * nle]


def _exact_report_bad(rank, got, exp, cols, nle, g2, limit=4):
    """Per-token diff with position decode: a spike at a wrong column names
    the (local expert, p-class) the GEMM actually read.  The missing-column
    values separate an exact-zero loss (unwritten / zeroed source) from a
    wrong-but-live value (stale row from another launch)."""
    m = g2 // nle
    for t in ((got != exp).any(dim=1)).nonzero().flatten()[:limit].tolist():
        epos = exp[t].nonzero().flatten().tolist()
        gpos = got[t].nonzero().flatten().tolist()
        diff = [(q, float(got[t, q]), float(exp[t, q]))
                for q in (got[t] != exp[t]).nonzero().flatten().tolist()][:4]
        dec = [(gl, ((q - gl) // nle) % m) for q in gpos[:4] for gl in range(nle) if (q - gl) % nle == 0]
        print(f"EXACTBAD rank={rank} t={t} p={int(cols[t])} exp_pos={epos[:8]} got_pos={gpos[:8]} "
              f"diff={diff} got_max={float(got[t].abs().max())} got_decode={dec}", file=sys.stdout, flush=True)



def run_exact_check(rank, num_ranks, args, group):
    """--check-exact flow: build special tensors, run the op, compare against
    the closed-form expectation with zero tolerance.  Fails with a nonzero
    exit code (unlike --check-precision, which only prints PASS/FAIL)."""
    bs, h, ffn, ne, tk = args.num_tokens, args.hidden, args.ffn_dim, args.num_experts, args.num_topk
    nle, g2 = ne // num_ranks, ffn // 2
    assert g2 % nle == 0 and bs * tk % ne == 0, "exact check needs g2%nle==0 and bs*topk%E==0"
    par, cols, eid, esc, x, w1, w2 = _exact_generate(rank, num_ranks, bs, h, ffn, ne, tk)
    if W1_FP8_FMT is not None and not torch.equal(mx_quant_along(x, W1_FP8_FMT, axis=1)[2], x):
        raise AssertionError("exact x value table is not MX-quantization-invariant; construction bug")
    w1p, s1, w2p, s2 = _exact_pack(w1, w2, nle, h, ffn)
    # The fp32 reference weights are dead once packed.  At t=16384 the
    # maxOutputSize workspace (~53 GiB) shares the exchange slice with the
    # test tensors, so the 4.2 GiB they hold decides whether the launch fits.
    del w1, w2
    torch.npu.empty_cache()
    # Worst case is bs*tk*EP rows (~53 GiB at t=16384, unallocatable in the
    # exchange slice); the exact check's uniform routing only fills bs*tk, so
    # ZBAL_EXACT_MAXOUT can shrink the reservation for memory-bound rows.
    maxout = int(os.environ.get("ZBAL_EXACT_MAXOUT", str(bs * tk * num_ranks)))
    from zbal import Buffer
    buf = Buffer(group, num_nvl_bytes=0, num_rdma_bytes=0, low_latency_mode=False)

    def fn():
        dist.barrier()
        return buf.dispatch_ffn_combine(x=x, topk_idx=eid, weight1=w1p, scale1=s1, weight2=w2p, scale2=s2,
                                        topk_weights=esc, max_output_size=maxout, num_experts=ne,
                                        quant_mode=1, mode=MODE)

    fn()  # warmup call discarded (first-call workspace state is a known bug class)
    torch.npu.synchronize()
    # The maxOutputSize-sized workspace (~53 GiB at t=16384) lives in the same
    # exchange slice: drop the warmup's cached block so the measured call takes
    # one contiguous block instead of OOMing beside it.
    torch.npu.empty_cache()
    _reserved = getattr(torch.npu, "memory_reserved", None)
    _reserved_gib = _reserved() / 2**30 if _reserved is not None else -1.0
    print(f"EXACTMEM rank={rank} allocated_gib={torch.npu.memory_allocated() / 2**30:.2f} "
          f"reserved_gib={_reserved_gib:.2f}", file=sys.stdout, flush=True)
    out = fn()
    torch.npu.synchronize()
    got, tok_nums = out[0].contiguous(), out[1].to(torch.int64)
    exp = _exact_expected(par, eid, cols, bs, h, ffn, nle)
    bad = int((got != exp).sum())
    exp_counts = _exact_expected_counts(rank, bs, tk, ne, nle, num_ranks)
    counts_bad = int((tok_nums != exp_counts.to(tok_nums.device)).sum())
    flavor = ((W1_FP8_FMT if W1_FP8_FMT is not None else "int8")
              + (f"+bal{BALANCE_TK}s{BALANCE_SLOTS}" if BALANCE_TK > 0 else ""))
    xdtype = "fp16" if X_DTYPE == torch.float16 else "bf16"
    verdict = "PASS" if bad == 0 and counts_bad == 0 else "FAIL"
    print(f"EXACT backend=zbal-dfc mode={MODE} flavor={flavor} x={xdtype} rank={rank} {verdict} bad={bad}/{exp.numel()} "
          f"nonfinite={int((~torch.isfinite(got.float())).sum())} counts_bad={counts_bad}/{nle} "
          f"unit={par['unit'] * 0.25:g} counts_got={tok_nums.tolist()} counts_exp={exp_counts.tolist()}",
          file=sys.stdout, flush=True)
    if bad:
        _exact_report_bad(rank, got, exp, cols, nle, g2)
    dist.barrier()
    if bad or counts_bad:
        raise SystemExit(f"rank {rank}: exact check failed (bad={bad} counts_bad={counts_bad})")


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
    global W1_FP8_FMT, X_DTYPE, MODE
    W1_FP8_FMT = args.w1_fp8
    X_DTYPE = torch.float16 if args.x_fp16 else torch.bfloat16
    MODE = args.mode
    if W1_FP8_FMT is not None and backend_name != "zbal-dfc":
        raise SystemExit(f"--w1-fp8 only supports zbal-dfc, got {backend_name}")
    if args.x_fp16 and backend_name != "zbal-dfc":
        raise SystemExit(f"--x-fp16 only supports zbal-dfc, got {backend_name}")
    if args.mode == "decode" and backend_name != "zbal-dfc":
        raise SystemExit(f"--mode decode only supports zbal-dfc, got {backend_name}")
    install_hang_watchdog()
    _, _, group = init_dist(rank, num_ranks, "zbal")
    if args.check_exact:
        if backend_name != "zbal-dfc":
            raise SystemExit(f"--check-exact only supports zbal-dfc, got {backend_name}")
        return run_exact_check(rank, num_ranks, args, group)
    bs, h, ffn, ne, tk = args.num_tokens, args.hidden, args.ffn_dim, args.num_experts, args.num_topk
    max_out = bs * tk * num_ranks
    tag = f"h{h}_f{ffn}_ep{num_ranks}_bs{bs}_e{ne}_k{tk}"
    logging.info(f"[rank {rank}] Config: {tag}  backend: {backend_name}")

    x, eid, esc, w1_nz, s1, _, w2_nz, s2, _, _ = generate_data(rank, bs, h, ffn, ne, tk, num_ranks)
    if args.perf_routing is not None:
        # Same generators (and seeds) across runs: the on/off arms of a
        # balance comparison see byte-identical routing.
        eid = _balance_routing(args.perf_routing, rank, bs, tk, ne, ne // num_ranks)
        logging.info(f"[rank {rank}] perf-routing override: {args.perf_routing}")
        logging.info(f"[rank {rank}] ROUTEHASH ctx=perf pat={args.perf_routing} rank={rank} "
                     f"bytesum={hash_tensor(eid)} elemsum={int(eid.to(torch.int64).sum().item())}")
        _routing_stat_line(f"perf-{args.perf_routing}", rank, eid, ne)
    if CMP_DEBUG:
        logging.info(f"[rank {rank}] generate_data done")
    from zbal import Buffer

    if backend_name == "zbal-dfc":
        buf = Buffer(group, num_nvl_bytes=0, num_rdma_bytes=0, low_latency_mode=False)
        if BALANCE_TK > 0:
            logging.info(f"[rank {rank}] expert balance ON tk={BALANCE_TK} slots={BALANCE_SLOTS}")
        n_calls = 0
        def fn():
            nonlocal n_calls
            dist.barrier()
            if CMP_DEBUG and n_calls < 2:
                logging.info(f"[rank {rank}] {backend_name} call {n_calls}: barrier ok")
            out = buf.dispatch_ffn_combine(
                x=x, topk_idx=eid, weight1=w1_nz, scale1=s1, weight2=w2_nz, scale2=s2,
                topk_weights=esc, max_output_size=max_out, num_experts=ne, quant_mode=1, mode=MODE)
            if CMP_DEBUG and n_calls < 2:
                logging.info(f"[rank {rank}] {backend_name} call {n_calls}: host call returned")
                torch.npu.synchronize()
                logging.info(f"[rank {rank}] {backend_name} call {n_calls}: device synced")
            n_calls += 1
            return out
        kernel_name = "dispatch_ffn_combine"
    else:
        raise SystemExit(f"unknown zbal backend: {backend_name}")

    if CMP_DEBUG:
        logging.info(f"[rank {rank}] Buffer created, entering kineto_stats")

    if args.check_hash:
        output_hash_probe(rank, backend_name, fn)
        dist.barrier()
        return

    if args.check_precision:
        # Steady-state measurement (warmup discarded, matching perf methodology):
        # call-1-only failures are a known bug class (kernel reading its own
        # uninitialized workspace); ZBAL_CMP_FIRST_CALL=1 captures the first call.
        if os.environ.get("ZBAL_CMP_FIRST_CALL", "") != "1":
            fn()
            torch.npu.synchronize()
        out = fn()
        torch.npu.synchronize()
        out_t = out[0] if isinstance(out, tuple) else out
        # The packed weights (~2 GiB at h7168) are dead once the output is synced;
        # drop them (and the closure holding them) before the reference builds its
        # own banks - 8x ~17 GiB banks plus transients exceed the ~20 GiB quota.
        del fn
        del w1_nz, s1, w2_nz, s2
        torch.npu.empty_cache()
        bank = {q: regenerate_weights(q, bs, args.hidden, ffn, ne, tk, num_ranks)
                for q in range(num_ranks)}
        fp8_w1_bank = None
        fp8_w2_bank = None
        x_mx = None
        if W1_FP8_FMT is not None:
            # Reference consumes the same MX-quantize-dequant operands as the
            # kernel so the residual is rounding parity; weight dequant stays
            # lazy (a full fp32 bank for all ranks OOMs).
            fp8_w1_bank = {q: (bank[q][0], bank[q][1]) for q in range(num_ranks)}
            fp8_w2_bank = {q: (bank[q][2], bank[q][3]) for q in range(num_ranks)}
            x_mx = mx_quant_along(x, W1_FP8_FMT, axis=1)[2]
        want_pairs = W1_FP8_FMT is not None
        ref = reference_dispatch_ffn(x, eid, esc, bank, num_ranks, ne // num_ranks,
                                     fp8_fmt=W1_FP8_FMT, fp8_w1_bank=fp8_w1_bank, x_mx=x_mx,
                                     fp8_w2_bank=fp8_w2_bank, return_pairs=want_pairs, rank=rank)
        if want_pairs:
            ref, contribs = ref
        precision_report(rank, out_t, ref, args.precision_rtol)
        if want_pairs:
            dead_pair_attribution(rank, out_t, ref, contribs, eid, args.precision_rtol)
        if isinstance(out, tuple):
            precision_counts_check(rank, out[1], eid, ne, num_ranks)
        dist.barrier()
        return

    logging.info(f"[rank {rank}] Benchmarking {backend_name}...")
    result = kineto_stats(fn, kernel_name, args.num_warmups, args.num_iters, num_ranks)

    if args.single_backend:
        if rank == 0:
            out_backend = backend_name if W1_FP8_FMT is None else f"{backend_name}-fp8{W1_FP8_FMT}"
            routing = args.perf_routing or "rand"
            bal = f"on(tk={BALANCE_TK})" if BALANCE_TK > 0 else "off"
            print(f"RESULT backend={out_backend} avg_us={result['avg']:.1f} min_us={result['min']:.1f} "
                  f"max_us={result['max']:.1f} p95_us={result['p95']:.1f} routing={routing} balance={bal}",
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
    order = ["deep-ep", "zbal-dfc"]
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
    # Success path only: run_cmp_zbal raising (incl. the SystemExit arg guards)
    # takes the normal exception path so mp.spawn fails loudly.
    run_cmp_zbal(rank, num_ranks, args, "zbal-dfc")
    # a3 teardown: one child intermittently dies AFTER all verdicts are printed
    # (SIGSEGV / glibc heap corruption in native destructors). Verdicts are
    # flushed, so skip the corrupt teardown via os._exit; the native heap bug
    # is a separate follow-up.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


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
    parser.add_argument("--backend", choices=["deep-ep", "zbal-dfc"],
                        default="", help="run single backend only")
    parser.add_argument("--check-hash", action="store_true",
                        help="skip perf run; print per-rank output hashes for base-vs-variant comparison")
    parser.add_argument("--w1-fp8", choices=["e4m3", "e5m2"], default=None,
                        help="fp8 weights (zbal-dfc MXFP8): w1 and w2 are quantized to the chosen "
                             "flavor (e4m3/e5m2) with per-32-block e8m0 scales; GMM1 and GMM2 both "
                             "run the native fp8 path")
    parser.add_argument("--x-fp16", action="store_true",
                        help="run the whole chain with fp16 x (zbal-dfc): dispatch quant "
                             "reads fp16, combine output is fp16 — the contract's other input dtype besides bf16")
    parser.add_argument("--mode", choices=["prefill", "decode"], default="prefill",
                        help="scenario mode (zbal-dfc only): picks the ScenarioPolicy TU at launch; "
                             "fp8 decode rides the FKL decode TUs (mx dispatch keeps the prefill MX stage)")
    parser.add_argument("--check-precision", action="store_true",
                        help="skip perf run; element-wise compare one op output against a pure-torch fp32 reference")
    parser.add_argument("--check-exact", action="store_true",
                        help="skip perf run; special-tensor closed-form check at ZERO tolerance (complements "
                             "--check-precision: hand-predictable outputs, mismatch decodes to (expert, A-row); "
                             "fails with a nonzero exit code, so it can gate CI/RC directly)")
    parser.add_argument("--perf-routing", choices=["normal", "dispersed"],
                        default=None,
                        help="override the perf-mode routing table; normal/dispersed are the two DSV4.1-"
                             "measured layer classes kept as separate scenarios with the skew calibrated to "
                             "the GSM8K numbers (top-10/384 share 22-64%, normalized entropy 0.59-0.85, "
                             "rank spread ~1.35x); reuses the deterministic balance pattern "
                             "generators so the skew shape is identical across balance on/off arms")
    parser.add_argument("--precision-rtol", type=float, default=5e-2,
                        help="row-relative error threshold for --check-precision (default 5e-2: INT8 chain "
                             "noise reaches ~4e-2 at the extreme tail of 200K+ elements; real damage is O(1))")
    parser.add_argument("--uniform-routing", action="store_true",

                        help="round-robin expert ids so every expert gets exactly bs*topk/num_experts rows; "
                             "pins per-expert M on the 16-row fractal boundary for tail-bug hunting")
    args = parser.parse_args()
    if args.check_exact and args.check_precision:
        parser.error("--check-exact and --check-precision are separate modes; pick one")
    if BALANCE_TK > 0 and args.mode != "prefill":
        parser.error("expert balance (ZBAL_DFC_BALANCE_TOKEN > 0) only supports --mode prefill")
    if BALANCE_TK > 0 and BALANCE_SLOTS < 1:
        parser.error("expert balance requires ZBAL_DFC_BALANCE_SLOTS >= 1")
    if args.perf_routing and args.uniform_routing:
        parser.error("--perf-routing and --uniform-routing are exclusive routing overrides")
    args.single_backend = bool(args.backend)
    if args.uniform_routing:
        # Env var, not a module global: spawn'ed workers re-import this module
        # without executing __main__ (see comment at the top of the file).
        os.environ["ZBAL_UNIFORM_ROUTING"] = "1"

    bs, h, ffn, ep, ne, tk = args.num_tokens, args.hidden, args.ffn_dim, args.num_processes, args.num_experts, args.num_topk
    tag = f"h{h}_f{ffn}_ep{ep}_bs{bs}_e{ne}_k{tk}"

    os.environ["HCCL_BUFFSIZE"] = os.environ.get("ZBAL_CMP_HCCL_BUFFSIZE", "800")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    # Respect an externally injected port (RC tasks pass a fresh port per run):
    # children skipping teardown via os._exit leave sockets half-closed, so
    # back-to-back runs sharing one MASTER_PORT can race into a stale store.
    os.environ.setdefault("MASTER_PORT", "29505")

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
    else:
        # Original multi-backend comparison path
        import time

        if deep_ep_ok:
            logging.info("=== Step 1/2: deep_ep (HCCL) ===")
            torch.multiprocessing.spawn(run_deep_ep_entry, args=(args.num_processes, args),
                                        nprocs=args.num_processes, join=True)
            torch.npu.synchronize()
            torch.npu.empty_cache()
            time.sleep(2)

        logging.info("=== Step 2/2: zbal-dfc ===")
        torch.multiprocessing.spawn(run_zbal_dfc_entry, args=(args.num_processes, args),
                                    nprocs=args.num_processes, join=True)

        aggregate_and_report(args, tag)
