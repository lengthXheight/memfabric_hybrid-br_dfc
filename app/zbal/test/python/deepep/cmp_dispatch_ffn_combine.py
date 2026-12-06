#!/usr/bin/env python3
"""
Cross-backend performance comparison for dispatch_ffn_combine.

Compares backends under identical configs & data:
  1. deep_ep    — deep_ep fused_deep_moe with DISPATCH_FFN_COMBINE (INT8, original HCCL)
  2. zbal-dfc   — zbal dispatch_ffn_combine (INT8, our migration)

Opt-in single backend (--backend deep-ep-staged): staged DeepEP normal baseline
(dispatch normal + fused GMM1/SwiGLU + GMM2 + combine normal, per-stage device
time, perf-only).

deep_ep runs first via init_dist("hccl") in a separate spawn; the zbal backend
runs second via init_dist("zbal").  Results merged into a single report.

Usage:
  python cmp_dispatch_ffn_combine.py                                # DSv3-style
  python cmp_dispatch_ffn_combine.py -p 4 -t 32 --hidden 2048 --ffn-dim 1536 -e 64 -k 8
  ZBAL_DFC_BALANCE=0 python cmp_dispatch_ffn_combine.py ...       # turn prefill balance off
                                                                   # (unset -> on)
  python cmp_dispatch_ffn_combine.py --backend zbal-dfc --perf-compare-shared -t 32   # serial vs fused
  bash run_shared_compare.sh 0,1,2,3,4,5,6,7                        # shared-expert sweep driver
"""

import argparse
import inspect
import json
import logging
import math
import os
import sys
import tempfile
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch_npu

from utils import bench_kineto, calc_diff, hash_tensor, init_dist
from fp4_reference import fp4_roundtrip, prepare_w1_fp4, self_check_fp4

torch_npu.npu.config.allow_internal_format = True

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ZBAL_CMP_DEBUG=1: per-stage trace logs (off by default, zero perf effect).
# ZBAL_CMP_HANG_TIMEOUT=<s>: faulthandler watchdog that dumps stacks and exits on a stuck rank.
CMP_DEBUG = os.environ.get("ZBAL_CMP_DEBUG", "") not in ("", "0")


# Mirrors EnvHelper::DfcBalanceEnabled: ZBAL_DFC_BALANCE is read once at Initialize, any non-zero
# value is on, and spawned ranks agree on the arm a run actually used.
def _env_balance_enabled() -> bool:
    """Expert-balance switch; unset or unparsable falls back to the operator's default (on)."""
    raw = os.environ.get("ZBAL_DFC_BALANCE")
    if raw is None or raw == "":
        return True
    try:
        return int(raw) != 0
    except ValueError:
        logging.warning(f"ZBAL_DFC_BALANCE={raw!r} is not an integer; using the default (on)")
        return True


BALANCE_ON = _env_balance_enabled()

# Pool-only init (the harness's only mode): the window is eager-committed at bootstrap, so it
# is sized from an exact ledger of what stays resident (windows + packed ABI tensors + slack);
# ZBAL_POOL_BYTES overrides the total, ZBAL_POOL_EXTRA_MB the slack.
POOL_SLACK_MIN = 32 << 20


def _state_check_max_shape(args):
    """Largest shape run_state_check feeds one Buffer (its resize=1 variant), else the base one."""
    if not args.check_state:
        return args.num_tokens, args.hidden, args.ffn_dim
    step = args.num_experts // math.gcd(args.num_experts, args.num_topk)
    return args.num_tokens + step, args.hidden + 64, args.ffn_dim + 128


def _mx_scale_pad(k_dim):
    """e8m0/e2m1 scale columns per row: K/32 blocks rounded up to the 8-byte k-tile granule."""
    return ((k_dim + 31) // 32 + 7) // 8 * 8


def _run_weight_layout(args):
    """ABI the run itself packs (the state sweep is accounted for separately)."""
    if args.w4a8:
        return "w4a8"
    return "fp8" if args.w1_fp8 is not None else "int8"


def _pool_weight_layouts(args):
    """ABIs whose packed tensors can sit in the pool at different times in this run."""
    return ("int8", "fp8", "w4a8") if args.check_state else (_run_weight_layout(args),)


def _packed_weight_bytes(layout, nle, h, ffn):
    """Exact bytes one packed weight set occupies in the pool.

    A set = w1 [nle, h, ffn] + w2 [nle, ffn/2, h] in one ABI: payload plus scale, raw
    element bytes (the pool slices themselves only add 512 B rounding). Sources, fp32
    weights and packing transients are native by design and never enter this budget.
    """
    g2 = ffn // 2
    if layout == "int8":
        return nle * h * ffn + nle * ffn * 8 + nle * g2 * h + nle * h * 8
    if layout == "fp8":
        return nle * h * ffn + nle * ffn * _mx_scale_pad(h) + nle * g2 * h + nle * h * _mx_scale_pad(g2)
    if layout == "w4a8":
        return nle * ffn * (h // 2) + nle * ffn * _mx_scale_pad(h) + nle * h * (g2 // 2) + nle * h * _mx_scale_pad(g2)
    raise ValueError(f"packed-weight bytes: unknown layout {layout!r}")


def _pool_slack(needed_bytes):
    """Slack over the ledger: covers 512 B slice rounding and the 2 MiB budget granule."""
    override = os.environ.get("ZBAL_POOL_EXTRA_MB")
    if override:
        return int(override) * 1024**2
    return max(POOL_SLACK_MIN, needed_bytes // 100)


def _pool_slice_bytes(tensor):
    """Bytes one pool slice occupies: the static heap rounds every request up to 512 B."""
    size = tensor.numel() * tensor.element_size()
    return (size + 511) // 512 * 512


def _pool_resident_bytes(ws_bytes, *tensors):
    """Exact ledger of what should be live in the pool: resident workspace + slices."""
    return ws_bytes + sum(_pool_slice_bytes(t) for t in tensors)


def report_pool_stats(rank, tag, expected_bytes):
    """Check the resident set against the exact ledger and print the pool's waste.

    The ledger is exact by construction, so a material drift means something else
    allocated inside the pool scope (the packing transients are native by design).
    Waste is only printed: its floor is the fixed slack, not a fraction of the pool.
    """
    import zbal

    used, total = zbal.static_pool_stats()
    drift = used - expected_bytes
    waste = total - used
    print(
        f"POOLSTATS rank={rank} tag={tag} used={used} expected={expected_bytes} drift={drift} "
        f"total={total} waste={waste} waste_ratio={(waste / total if total else 0.0):.2%}",
        file=sys.stdout,
        flush=True,
    )
    if abs(drift) > max(64 << 20, expected_bytes // 20):
        raise AssertionError(f"pool ledger drift {drift} B at {tag} (used={used}, expected={expected_bytes})")
    if abs(drift) > max(4 << 20, expected_bytes // 100):
        print(
            f"POOLWARN rank={rank} tag={tag} drift={drift} B exceeds 1% of expected={expected_bytes}",
            file=sys.stdout,
            flush=True,
        )


def _dfc_pool_ctx(local_rank, args, bs, h, ffn, ne, tk, num_ranks, maxout, w2_offload=False):
    """Size the pool-only symmetric window for one zbal-dfc run.

    Exact ledger: the resident dfc workspace (16 MiB-aligned query, maxout-aware) plus the
    packed ABI tensors alive at the same time plus slack. The state sweep re-packs all ABIs
    while the run's own (base-shape) set is still alive, so both are counted there.
    """
    torch.npu.set_device(local_rank)
    from zbal import Buffer

    nle = ne // num_ranks
    # int8/fp8 (8-bit payloads) size the slot slabs larger than W4A8 (4-bit), so the
    # state-check sweep that also runs W4A8 is still covered by the 8-bit query; the same
    # sweep runs decode (balance off, rows = maxOutputSize per rank) next to prefill
    # (rows = 1.5x the per-rank mean of the group row budget), so both scenarios are
    # queried and the larger wins.
    quant_mode = 6 if (args.w4a8 and not args.check_state) else 1
    modes = ("prefill", "decode") if args.check_state else (args.mode,)
    ws_bytes = max(
        Buffer.get_dfc_workspace_size(
            bs, h, ffn, nle, num_ranks, tk, max_output_size=maxout, mode=m, quant_mode=quant_mode, w2_offload=w2_offload
        )
        for m in modes
    )
    weights_bytes = max(_packed_weight_bytes(layout, nle, h, ffn) for layout in _pool_weight_layouts(args))
    if args.check_state:
        weights_bytes += _packed_weight_bytes(_run_weight_layout(args), nle, args.hidden, args.ffn_dim)
    slack = _pool_slack(ws_bytes + weights_bytes)
    pool_bytes = ws_bytes + weights_bytes + slack
    pool_bytes = int(os.environ.get("ZBAL_POOL_BYTES", str(pool_bytes)))
    return {"ws_bytes": ws_bytes, "weights_bytes": weights_bytes, "slack": slack, "pool_bytes": pool_bytes}


def _pool_weight_scope():
    """Context steering scoped allocations into the zbal symmetric pool."""
    import zbal

    return torch.npu.use_mem_pool(zbal.get_static_pool())


def _disarm_balance_for_decode(args):
    """Mirror EnvHelper::DfcBalanceEnabled: balance is prefill-only. Workers
    re-import this module, so the disarm must run in the entry points, not the parent."""
    global BALANCE_ON
    if args.mode != "prefill" and BALANCE_ON:
        BALANCE_ON = False


_PHASE_ON = os.environ.get("ZBAL_CMP_PHASE", "") not in ("", "0")


def _phase(rank, name, t0):
    """ZBAL_CMP_PHASE=1: per-phase wall time per rank, so a slow precision run is
    attributed without a device profiler (init / gendata / op / bank / ref / report)."""
    if _PHASE_ON:
        print(f"PHASE rank={rank} {name}={time.time() - t0:.2f}s", file=sys.stdout, flush=True)


def install_hang_watchdog():
    try:
        timeout = int(os.environ.get("ZBAL_CMP_HANG_TIMEOUT", "0"))
    except ValueError:
        timeout = 0
    if timeout > 0:
        import faulthandler

        faulthandler.dump_traceback_later(timeout, exit=True)
        logging.info(f"hang watchdog armed: {timeout}s")


def disarm_hang_watchdog():
    """Cancel the faulthandler timer so a finished run never dumps a stack at exit."""
    try:
        import faulthandler

        faulthandler.cancel_dump_traceback_later()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
# Env-driven, not a module global: spawn workers re-import this module without
# running __main__, so a global assigned there never reaches them. Round-robins
# expert ids so every expert gets exactly bs*num_topk/num_experts rows, pinning
# per-expert M on the 16-row fractal boundary (mRound 16 vs 32).


def scale_from_float_to_int64(scale):
    return torch.from_numpy(np.frombuffer(scale.cpu().float().numpy().tobytes(), dtype=np.int32).astype(np.int64)).to(
        scale.device
    )


# ---------------------------------------------------------------------------
# MXFP8 (weight1) support: module global set from --w1-fp8 before data gen.
# Per-32-block e8m0 = floor(log2(amax)) - emax, biased byte = e + 127 (OCP),
# payload = clamp(x/scale, ±fp8_max) rounded to fp8 (catlass ex53 semantics).
# ---------------------------------------------------------------------------
W1_FP8_FMT = None  # None = int8 W8A8; "e4m3"/"e5m2" = MXFP8 weight1 (zbal-dfc only)
W4A8 = False
SWIGLU_LIMIT = 0.0
# --perf-routing skew knobs (see _skew_weights). Env, not only CLI: spawn'ed workers
# re-import this module without running __main__, so main() mirrors the CLI values into
# the environment as well. Defaults sit inside the spec bands (hottest rank 1.5x the
# average rank total, 1.3-1.8; largest expert 10-15x the all-expert average, ramped
# 10 -> 15 from the coldest to the hottest rank).
SKEW_RANK_RATIO = float(os.environ.get("ZBAL_SKEW_RANK_RATIO") or 1.5)
SKEW_EXPERT_MIN = float(os.environ.get("ZBAL_SKEW_EXPERT_MIN") or 10.0)
SKEW_EXPERT_MAX = float(os.environ.get("ZBAL_SKEW_EXPERT_MAX") or 15.0)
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
    e = torch.where(
        amax > 0, (amax.clamp_min(1e-30).log2().floor() - p["emax"]).clamp(-127, 127), torch.zeros_like(amax)
    )
    scale = torch.exp2(e)
    scaled = (blocks / scale.unsqueeze(-1)).clamp(-p["max_value"], p["max_value"])
    payload = scaled.to(p["dtype"])
    deq = payload.float() * scale.unsqueeze(-1)
    deq = deq.view(*m.shape)[..., :n].movedim(-1, axis).contiguous()
    payload = payload.view(*m.shape)[..., :n].movedim(-1, axis).contiguous()
    return payload, e, deq


def _zn_swizzle_into(dst_flat, src2d):
    """Write src's catlass zN / CANN NZ bytes into an equally sized destination.

    Physical order per catlass zN GetOffset: n-fractal OUTER (stride K*32), k-fractal
    inner (stride 512), fractal itself 16k x 32n row-major — matches the green int8
    chain's npu_format_cast(, 29) bytes and the kernel's CopyGmToL1<zN> block reads.
    Copying into a preallocated destination keeps the swizzle temporary at zero bytes,
    so the pool only holds the final payload. Requires K%16==0 and N%32==0 (all test
    configs satisfy this)."""
    k, n = src2d.shape
    assert k % 16 == 0 and n % 32 == 0, f"zN swizzle needs K%16==0/N%32==0, got K={k} N={n}"
    dst_flat.view(n // 32, k // 16, 16, 32).copy_(src2d.view(k // 16, 16, n // 32, 32).permute(2, 0, 1, 3))


def _zn_unswizzle(payload2d):
    """Inverse of _zn_swizzle_into: rebuild one expert's logical [K, N] weights from its zN bytes.

    The kernel ABI payload is zN-swizzled, so its bytes are not indexable as [K, N]; aclnn
    grouped matmul (the standalone shared-expert arm) needs the logical matrix back.
    """
    k, n = payload2d.shape
    assert k % 16 == 0 and n % 32 == 0, f"zN unswizzle needs K%16==0/N%32==0, got K={k} N={n}"
    return payload2d.reshape(n // 32, k // 16, 16, 32).permute(1, 2, 0, 3).reshape(k, n).contiguous()


def _zn_payload_into(dst, src):
    """Fill a preallocated [nle, K, N] payload with each expert's zN bytes, one at a time."""
    for l in range(src.shape[0]):
        expert = src[l] if src[l].dtype is dst.dtype else src[l].to(dst.dtype)
        _zn_swizzle_into(dst[l].reshape(-1), expert)
    return dst


def prepare_w1_fp8(w, s_f, fmt, nd_payload=False, check_exact=False, weight_scope=_pool_weight_scope):
    """Pack logical [nle, K, N] weights into the MXFP8 ABI one expert at a time.

    Returns (payload [nle, N, K], e8m0 scale [nle, N*kb_pad]). The ABI tensors are
    allocated inside weight_scope (the symmetric pool) so peers can prefetch them by
    GVA; the per-channel fold, the quantize temporaries and the dequant check stay
    native and are O(one expert), so the pool peak is exactly the ABI size. The
    per-channel scale is folded into the fp8 values BEFORE quantization (e8m0 absorbs
    any magnitude) so the fp8 chain computes the same math as the int8 one; without it
    y1/y2 run ~1e5x larger and the fp16 gmC2 overflows."""
    p = _FP8_PARAMS[fmt]
    nle, k_dim, n_dim = w.shape
    kb = _mx_scale_pad(k_dim)
    assert n_dim % 2 == 0 and k_dim % 64 == 0, "MX weight1 needs even N and K%64==0"
    with weight_scope():
        payload = torch.empty((nle, n_dim, k_dim), dtype=p["dtype"], device=w.device)
        mx_scale = torch.empty((nle, n_dim * kb), dtype=torch.uint8, device=w.device)
    for l in range(nle):
        w_scaled = w[l].float() * s_f[l].unsqueeze(0)  # fold per-channel scale
        payload_l, e, deq = mx_quant_along(w_scaled, fmt, axis=0)  # blocks along K
        if check_exact and not torch.equal(deq, w[l].float()):
            raise AssertionError(f"exact fp8 value table is not quantization-invariant, expert {l}")
        if nd_payload:
            # Official LayoutTagB=ColumnMajor ND storage: [n, k] linear bytes.
            payload[l].copy_(payload_l.t())
        else:
            _zn_swizzle_into(payload[l].reshape(-1), payload_l)
        # B scale e8m0 in the official ColumnMajor-isB GM layout [N, kbRow] with kb
        # padded to k-tile capacity; staged via the Dn2Nz MxScaleB-ColumnMajor
        # specialization, no repack.
        sb = (e + 127).clamp(0, 254).to(torch.uint8)  # [N, kb] biased e8m0 bytes
        if kb > sb.shape[-1]:
            sb = torch.nn.functional.pad(sb, (0, kb - sb.shape[-1]))
        mx_scale[l].copy_(sb.reshape(-1))
    return payload, mx_scale


def prepare_w1_int8(w, s_f, weight_scope=_pool_weight_scope):
    """int8 ABI: zN payload [nle, K, N] + per-channel int64 scale, both pool-resident."""
    nle, k_dim, n_dim = w.shape
    with weight_scope():
        payload = torch.empty((nle, k_dim, n_dim), dtype=torch.int8, device=w.device)
        scale = scale_from_float_to_int64(s_f).contiguous()
    _zn_payload_into(payload, w)
    return payload, scale


def prepare_w1_fp4_pooled(w, s_f, check_exact=False, weight_scope=_pool_weight_scope, *, w13_nz=False):
    """FP4 ABI: payload/scales allocated in the pool, packing stays chunked and native."""
    nle, k_dim, n_dim = w.shape
    with weight_scope():
        payload = torch.empty((nle, n_dim, k_dim // 2), dtype=torch.uint8, device=w.device)
        scales = torch.empty((nle, n_dim * _mx_scale_pad(k_dim)), dtype=torch.uint8, device=w.device)
    return prepare_w1_fp4(w, s_f, check_exact=check_exact, payload=payload, scales=scales, w13_nz=w13_nz)


def generate_data(rank, bs, hidden, ffn_dim, num_experts, num_topk, num_ranks, *, w13_nz=False):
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
        eid = ((torch.arange(bs * num_topk, device="npu") + off) % num_experts).reshape(bs, num_topk).to(torch.int32)
        print(
            f"[uniform-routing] rank={rank} active: per-expert rows/rank="
            f"{bs * num_topk // num_experts} (+1 for first {bs * num_topk % num_experts} of own block)",
            file=sys.stdout,
            flush=True,
        )
    esc = torch.rand((bs, num_topk), dtype=torch.float32, device="npu")
    routing_file = os.environ.get("ZBAL_ROUTING_FILE", "")
    if routing_file:
        # Matched-routing A/B: load the same per-rank expert ids and route weights on both backends.
        route = torch.load(routing_file, map_location="cpu", weights_only=True)[rank]
        eid = route["eid"].to(device="npu", dtype=torch.int32).contiguous()
        esc = route["esc"].to(device="npu", dtype=torch.float32).contiguous()
        print(
            f"[routing-file] rank={rank} eid_sum={int(eid.sum())} esc_sum={float(esc.sum()):.2f}",
            file=sys.stdout,
            flush=True,
        )
    # x/eid/esc and the weight sources stay native (local-only); each packer allocates
    # only its final ABI tensors inside the pool scope and keeps every transient O(one expert).
    g2_dim = ffn_dim // 2
    w1 = torch.randint(-16, 16, (nle, hidden, ffn_dim), dtype=torch.int8, device="npu")
    s1_f = torch.rand((nle, ffn_dim), dtype=torch.float32, device="npu") * 0.003 + 0.0015
    if os.environ.get("ZBAL_W1_EYE", "") not in ("", "0"):
        # B-leg oracle: B[k, n] = delta(k, n - shift), so with the ONEHOT x gmC row t must
        # be 4.0 at column t+shift. Only gmC probes matter under this override.
        v_shift = os.environ.get("ZBAL_W1_EYE", "1")
        eye_shift = int(v_shift) if v_shift.isdigit() else 0
        w1 = torch.zeros((nle, hidden, ffn_dim), dtype=torch.int8, device="npu")
        d = min(hidden, ffn_dim - eye_shift)
        idx = torch.arange(d, device="npu")
        w1[:, idx, idx + eye_shift] = 1
        s1_f = torch.ones((nle, ffn_dim), dtype=torch.float32, device="npu")
    w2 = torch.randint(-16, 16, (nle, g2_dim, hidden), dtype=torch.int8, device="npu")
    s2_f = torch.rand((nle, hidden), dtype=torch.float32, device="npu") * 0.003 + 0.0015
    if W4A8:
        w1_nz, s1 = prepare_w1_fp4_pooled(w1, s1_f, w13_nz=w13_nz)
        w2_nz, s2 = prepare_w1_fp4_pooled(w2, s2_f)
    elif W1_FP8_FMT is not None:
        # LayoutTagB=ColumnMajor wants ND [n, k]; ZBAL_FP8_ND_B=0 falls back to zN packing.
        nd_b = os.environ.get("ZBAL_FP8_ND_B", "1") not in ("", "0")
        w1_nz, s1 = prepare_w1_fp8(w1, s1_f, W1_FP8_FMT, nd_payload=nd_b)
        w2_nz, s2 = prepare_w1_fp8(w2, s2_f, W1_FP8_FMT, nd_payload=nd_b)
        # e8m0=255 census: 255 -> 2^128 -> fp16 inf on hardware (correlates with gmC tile inf).
        s1u = s1.view(torch.uint8)
        n255 = int((s1u == 255).sum())
        pos = (s1u == 255).nonzero().flatten()[:8].tolist()
        print(f"FP8P s1mx255: n={n255}/{s1u.numel()} first={pos}", file=sys.stdout, flush=True)
    else:
        w1_nz, s1 = prepare_w1_int8(w1, s1_f)
        w2_nz, s2 = prepare_w1_int8(w2, s2_f)
    return x, eid, esc, w1_nz, s1, s1_f, w2_nz, s2, s2_f, nle


def aggregate_cross_rank(all_raw, num_iters):
    """Aggregate per-rank chronological per-iteration durations (us) into stats.

    The headline figure is the global maximum over every rank and iteration: the slowest launch of the
    slowest rank is what the step actually costs. avg is the mean over the same samples, so a change that
    only trims the straggler reads as max down / avg flat.
    """
    counts = [len(samples) for samples in all_raw]
    if not counts or num_iters < 1 or any(count != num_iters for count in counts):
        raise ValueError(f"Expected {num_iters} kernel samples per rank, got {counts}")
    per_rank = {rank: {"max": max(samples)} for rank, samples in enumerate(all_raw)}
    merged = sorted(sum(all_raw, []))
    n = len(merged)
    return {
        "min": min(merged),
        "max": max(merged),
        "avg": sum(merged) / n if n else 0.0,
        "p95": merged[int(n * 0.95)],
        "per_rank": per_rank,
        "step_p50": float(np.median([max(step) for step in zip(*all_raw)])),
    }


def _bench_chunked(fn, kernel_name, num_iters, chunk):
    """Measure num_iters launches as independent profiler sessions of <= chunk each.

    One session carrying many launches SIGSEGVs on A5 after ~8-10 recorded
    launches while short sessions are stable, so -i 100 becomes 20 sessions of 5.
    Per-round averages are printed so drift across rounds stays visible.
    Returns the raw per-launch durations (seconds) in chronological order.
    """
    if chunk <= 0 or num_iters <= chunk:
        _, raw_s = bench_kineto(
            fn,
            kernel_names=kernel_name,
            num_tests=num_iters,
            suppress_kineto_output=True,
            barrier_comm_profiling=True,
            trace_path=None,
            return_raw=True,
        )
        return raw_s
    raw_s = []
    rounds = (num_iters + chunk - 1) // chunk
    for r in range(rounds):
        n = min(chunk, num_iters - r * chunk)
        _, part = bench_kineto(
            fn,
            kernel_names=kernel_name,
            num_tests=n,
            suppress_kineto_output=True,
            barrier_comm_profiling=True,
            trace_path=None,
            return_raw=True,
        )
        part_us = [d * 1e6 for d in part]
        raw_s.extend(part)
        print(
            f"PROF_ROUND {kernel_name} round={r + 1}/{rounds} n={n} "
            f"max_us={max(part_us):.1f} avg_us={sum(part_us) / len(part_us):.1f}",
            file=sys.stdout,
            flush=True,
        )
    return raw_s


_STATS_GLOO = None


def _stats_gloo_group():
    """CPU gloo subgroup for exchanging host-side stats.

    zbal PG device collectives were built for the takeover mode where every
    torch tensor lives in the symmetric window; in pool-only mode the helper
    tensors all_gather_object allocates are native HBM and the gathered bytes
    come back garbage (EOFError, absurd alloc sizes). gloo moves pure-CPU
    pickle bytes and is unaffected. new_group is collective: every rank calls
    kineto_stats the same number of times, so creation order matches."""
    global _STATS_GLOO
    if _STATS_GLOO is None:
        _STATS_GLOO = dist.new_group(backend="gloo")
    return _STATS_GLOO


def kineto_stats(fn, kernel_name, num_warmups, num_iters, num_ranks, rank):
    """Warmup + profiler-measured bench → aggregated max/min/p95 across all ranks.

    ZBAL_CMP_PROF_CHUNK caps the recorded launches per profiler session (default
    5); set it to 0 to keep one session for the whole -i (a single long session is
    what dies on A5, so 0 is for reproducing that, not for measuring).
    """
    for i in range(num_warmups):
        fn()
        torch.npu.synchronize()
        if CMP_DEBUG:
            logging.info(f"[trace] {kernel_name}: warmup {i + 1}/{num_warmups} synced")
    dist.barrier()
    chunk = int(os.environ.get("ZBAL_CMP_PROF_CHUNK", "5") or 0)
    if CMP_DEBUG:
        logging.info(f"[trace] {kernel_name}: pre-bench barrier ok, chunk={chunk}")
    raw_s = _bench_chunked(fn, kernel_name, num_iters, chunk)
    raw_us = [d * 1e6 for d in raw_s]
    all_raw = [None] * num_ranks
    dist.all_gather_object(all_raw, raw_us, group=_stats_gloo_group())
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
    print(f"HASH backend={backend_name} rank={rank} sigs={';'.join(sigs)}", file=sys.stdout, flush=True)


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


def _ref_stage_bank(bank, q, use_cpu):
    """Owner rank q's bank, staged to host first when the reference runs there
    (one rank's banks at a time — see reference_dispatch_ffn)."""
    if bank is None:
        return None
    v = bank[q]
    return tuple(t.cpu() for t in v) if use_cpu else v


def _ref_weight_batch(ls, bank_q, fp8_fmt, fp8_w1_q, fp8_w2_q):
    """Dequantized (and, in MXFP8 mode, MX round-tripped) weights for the local
    experts `ls` of one owner rank (bank_q = that rank's staged bank), stacked
    [g,h,ffn]/[g,ffn//2,h] for one batched GEMM (axis=1 batching preserves the
    per-expert 32-blocks)."""
    ls_t = torch.tensor(ls, device=bank_q[0].device)
    if fp8_fmt is None:
        w1_e = bank_q[0][ls_t].to(torch.float32) * bank_q[1][ls_t].unsqueeze(1)
        w2_e = bank_q[2][ls_t].to(torch.float32) * bank_q[3][ls_t].unsqueeze(1)
        return w1_e, w2_e
    w1_raw, s1_q = fp8_w1_q
    w1s = w1_raw[ls_t].float() * s1_q[ls_t].unsqueeze(1)
    w1_e = fp4_roundtrip(w1s, axis=1) if W4A8 else mx_quant_along(w1s, fp8_fmt, axis=1)[2]
    w2_raw, s2_q = fp8_w2_q
    w2s = w2_raw[ls_t].float() * s2_q[ls_t].unsqueeze(1)
    w2_e = fp4_roundtrip(w2s, axis=1) if W4A8 else mx_quant_along(w2s, fp8_fmt, axis=1)[2]
    return w1_e, w2_e


def reference_on_cpu():
    """Run the fp32 reference on the host instead of the NPU.

    A3 (910_9382) faults (507057) in the device-side reference chain after the
    DFC op although the op itself is exact, so the host is the reference there;
    A5 keeps the device path. ZBAL_REF_DEVICE=1 forces the device path, which is
    the way to re-probe that fault after a CANN/op change.
    """
    if os.environ.get("ZBAL_REF_DEVICE", "") not in ("", "0"):
        return False
    try:
        name = torch.npu.get_device_name()
    except Exception:
        return False
    return "950" not in name


def reference_cast_check(rank, device):
    """Installed cast parity; this does not inspect DFC's internal vector instructions."""
    values = torch.tensor(
        [0.0, 2.0**-25, 3 * 2.0**-25, 0.2506, 1.00048828125, 1.00146484375, 1.00390625, 1.01171875, 65504.0],
        dtype=torch.float32,
        device="cpu",
    )
    values = torch.cat((values, -values))
    for dtype in (torch.float16, torch.bfloat16):
        expected = values.to(dtype).view(torch.int16)
        actual = values.to(device).to(dtype).cpu().view(torch.int16)
        bad = int((actual != expected).sum())
        print(f"REF_CAST rank={rank} dtype={dtype} bad={bad}/{values.numel()} scope=installed_cast_bits", flush=True)
        if bad:
            raise AssertionError("NPU cast differs from CPU RNE")
    probes = torch.tensor(
        [
            0.0,
            -0.0,
            0.001953125,
            0.0029296875,
            0.0146484375,
            0.5,
            1.0,
            1.0625,
            1.1875,
            224.0,
            448.0,
            -448.0,
            4.0,
            -4.0,
            2.0,
            -2.0,
        ]
        * 4,
        dtype=torch.float32,
        device="cpu",
    ).view(2, 32)
    cpu_payload, cpu_exp, _ = mx_quant_along(probes, "e4m3", 1)
    dev_payload, dev_exp, _ = mx_quant_along(probes.to(device), "e4m3", 1)
    bad_payload = int((cpu_payload.view(torch.uint8) != dev_payload.cpu().view(torch.uint8)).sum())
    bad_scale = int((cpu_exp != dev_exp.cpu()).sum())
    print(
        f"REF_CAST rank={rank} dtype=e4m3 payload_bad={bad_payload} scale_bad={bad_scale} scope=installed_mx_cast_bits",
        flush=True,
    )
    if bad_payload or bad_scale:
        raise AssertionError("NPU E4M3 payload/E8M0 exponent differs from CPU probes")


def dtype_reference_report(rank, out, baseline, aligned):
    for label, lhs, rhs in (("kernel_vs_aligned", out, aligned), ("aligned_vs_math", aligned, baseline)):
        error = (lhs.float() - rhs.float()).abs()
        amplitude = rhs.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-3)
        nonfinite = int((~torch.isfinite(lhs)).sum() + (~torch.isfinite(rhs)).sum())
        print(
            f"DTYPE_REF rank={rank} mode={MODE} x={X_DTYPE} comparison={label} diagnostic_only=1 "
            f"max_row_rel={float((error / amplitude).max()):.6f} nonfinite={nonfinite}",
            flush=True,
        )
        if nonfinite:
            raise AssertionError("W4A8 dtype reference contains nonfinite values")


def reference_swiglu(y):
    gate, up = y.chunk(2, dim=-1)
    if W4A8 and SWIGLU_LIMIT > 0:
        gate = gate.clamp(max=SWIGLU_LIMIT)
        up = up.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    return torch.nn.functional.silu(gate) * up


def reference_dispatch_ffn(
    x,
    eid,
    esc,
    bank,
    num_ranks,
    nle,
    fp8_fmt=None,
    fp8_w1_bank=None,
    x_mx=None,
    fp8_w2_bank=None,
    return_pairs=False,
    rank=None,
    dtype_aligned=False,
    shared_bank=None,
):
    """Pure-torch fp32 reference of the dispatch_ffn_combine math chain.

    bank: rank_q -> (w1 int8 [nle,h,ffn], s1_f [nle,ffn], w2 [nle,ffn//2,h],
    s2_f [nle,h]).  Computes x @ W1 -> SwiGLU -> @ W2 -> topK weighted
    combine in fp32, skipping the kernel's INT8 quantization (the tolerance
    absorbs that error, ~1e-2 relative).

    MXFP8 mode: pass fp8_fmt + fp8_w1_bank / fp8_w2_bank (rank_q -> the raw
    int8 w1/w2) and x_mx (MX-quantize-dequant emulated x). The GMM2 leg
    mirrors the kernel's full fp8 chain: the SwiGLU output is MX-emulated
    before @ dequant-w2.  Experts run one owner and one expert at a time, keeping weight transforms
    lazy to bound the transient fp32 working set.

    shared_bank: (w1 [h,ffn], s1 [ffn], w2 [ffn//2,h], s2 [h]) of the fused shared expert, applied once
    per token without routing weight (int8 on A3 and A5, MX fp8 on A5)."""
    # A3's device-side fp32 reference faults (507057) after the exact DFC op - run on host there.
    use_cpu = reference_on_cpu()
    out_dev = x.device
    if use_cpu:
        # Weight banks stage per owner rank at first use (see the q loop), not
        # upfront: staging all eight ranks' banks costs ~11 GiB host residency
        # per spawned process plus one long contiguous PCIe stall.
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
    aligned_pairs = torch.zeros((bs * tk, h), dtype=torch.float32, device=x.device) if dtype_aligned else None
    # One owner at a time, one expert at a time, straight off the bank views. Grouping
    # experts into a batched GEMM cost three full passes over each weight (gather, fp32
    # cast, scale multiply = ~300 GiB per process at t2048xh7168) and made the reference
    # bandwidth-bound; a per-expert view plus folding the per-column scale onto the GEMM
    # output - exact, (x@W)*s == x@(W*s) - leaves a single cast into a reused buffer.
    # Sorted pair indices keep each expert's rows contiguous, all on-device (no H2D).
    order = torch.argsort(eid_flat, stable=True)
    counts = torch.bincount(eid_flat)
    starts = torch.cumsum(counts, 0) - counts
    counts_l, starts_l = counts.tolist(), starts.tolist()
    # Reused cast targets: a fresh ~117 MiB host allocation per expert would re-fault
    # its pages every time (256 experts x 8 owners) and dominated the measured 118 s.
    w1_buf = torch.empty((h, ffn), dtype=torch.float32, device=dev) if fp8_fmt is None else None
    w2_buf = torch.empty((g2, h), dtype=torch.float32, device=dev) if fp8_fmt is None else None
    # Consume one owner rank's banks at a time and drop them after: all 8 int8
    # banks (~17 GiB) plus a ~0.9 GiB transient exceed the ~20 GiB per-process
    # device quota. Post-run probes only need this rank's OWN bank.
    for q in sorted({e // nle for e, c in enumerate(counts_l) if c}):
        bank_q = _ref_stage_bank(bank, q, use_cpu)
        fp8w1_q = _ref_stage_bank(fp8_w1_bank, q, use_cpu)
        fp8w2_q = _ref_stage_bank(fp8_w2_bank, q, use_cpu)
        for e in range(q * nle, min((q + 1) * nle, len(counts_l))):
            c = counts_l[e]
            if c == 0:
                continue
            le = e - q * nle
            flat_t = order[starts_l[e] : starts_l[e] + c]
            tok_sel = tok_all.index_select(0, flat_t)
            rows = src.index_select(0, tok_sel)
            if fp8_fmt is None:
                w1_buf.copy_(bank_q[0][le])
                w2_buf.copy_(bank_q[2][le])
                y1 = (rows @ w1_buf) * bank_q[1][le]
                hid = reference_swiglu(y1)
                y2 = (hid @ w2_buf) * bank_q[3][le]
            else:
                # MXFP8: the weight round-trip is part of the chain, so it cannot be
                # folded onto the output; keep the dequant+quant path per expert.
                w1_e, w2_e = _ref_weight_batch([le], bank_q, fp8_fmt, fp8w1_q, fp8w2_q)
                y1 = rows @ w1_e[0]
                if dtype_aligned:
                    stored_y1 = y1.half().float()
                    stored_hid = (reference_swiglu(stored_y1)).half().float()
                    if not torch.isfinite(stored_y1).all() or not torch.isfinite(stored_hid).all():
                        raise AssertionError("W4A8 FP16 GMM1/SwiGLU reference overflow")
                    aligned_hid = mx_quant_along(stored_hid, "e4m3", axis=1)[2]
                    stored_y2 = (aligned_hid @ w2_e[0]).half().to(X_DTYPE).float()
                    if not torch.isfinite(stored_y2).all():
                        raise AssertionError("W4A8 FP16 GMM2 reference overflow")
                    aligned_yw = stored_y2 * wts_all.index_select(0, flat_t).unsqueeze(1)
                    aligned_pairs.index_copy_(0, flat_t, aligned_yw)
                hid = reference_swiglu(y1)
                hid = mx_quant_along(hid, fp8_fmt, axis=1)[2]
                y2 = hid @ w2_e[0]
            yw = y2 * wts_all.index_select(0, flat_t).unsqueeze(1)
            out.index_add_(0, tok_sel, yw)
            if return_pairs:
                contribs.index_copy_(0, flat_t, yw)
            if os.environ.get("ZBAL_REF_SYNC", "") == "1":
                # Force this bucket to complete so a fault is attributed to it.
                torch.npu.synchronize()
                print(
                    f"REFSYNC rank={getattr(reference_dispatch_ffn, '_rank', -1)} q={q} "
                    f"pairs={flat_t.numel()} c={c} ok",
                    file=sys.stdout,
                    flush=True,
                )
        del bank_q, fp8w1_q, fp8w2_q
        if rank is None or q != rank:
            bank.pop(q, None)
            if fp8_w1_bank is not None:
                fp8_w1_bank.pop(q, None)
            if fp8_w2_bank is not None:
                fp8_w2_bank.pop(q, None)
            torch.npu.empty_cache()
    if shared_bank is not None:
        # Shared expert: every token takes this rank's expert-0 weights once, without routing weight.
        if fp8_fmt is None:
            w1_s, s1_s, w2_s, s2_s = (t.to(device=dev, dtype=torch.float32) for t in shared_bank)
            y1_s = (src @ w1_s) * s1_s
            hid_s = reference_swiglu(y1_s)
            out += (hid_s @ w2_s) * s2_s
        else:
            # A5 MXFP8: weights, A and the SwiGLU output all carry a per-32 e8m0 round-trip,
            # so mirror the routed leg's dequant-quant chain instead of folding scales.
            w1s = shared_bank[0].to(device=dev, dtype=torch.float32) * shared_bank[1].to(
                device=dev, dtype=torch.float32
            ).unsqueeze(0)
            w2s = shared_bank[2].to(device=dev, dtype=torch.float32) * shared_bank[3].to(
                device=dev, dtype=torch.float32
            ).unsqueeze(0)
            w1_s = mx_quant_along(w1s, fp8_fmt, axis=0)[2]
            w2_s = mx_quant_along(w2s, fp8_fmt, axis=0)[2]
            hid_s = mx_quant_along(reference_swiglu(src @ w1_s), fp8_fmt, axis=1)[2]
            out += hid_s @ w2_s
    if use_cpu:
        out = out.to(out_dev)
        if contribs is not None:
            contribs = contribs.to(out_dev)
    if dtype_aligned:
        aligned = aligned_pairs.view(bs, tk, h)[:, 0].clone()
        for slot in range(1, tk):
            aligned += aligned_pairs.view(bs, tk, h)[:, slot]
        return out, contribs, aligned.to(X_DTYPE).to(out_dev)
    if return_pairs:
        return out, contribs
    return out


def precision_report(rank, out, ref, rtol, eid=None, nle=0):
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
    if W4A8:
        bad_nonfinite += int((~torch.isfinite(ref)).sum().item())
    out_f = torch.where(nan_mask, torch.zeros_like(out_f), out_f)
    abs_err = (out_f - ref).abs()
    row_amp = ref.abs().amax(dim=1, keepdim=True).clamp_min(1e-3)
    row_rel = abs_err / row_amp
    max_row_rel = row_rel.max().item()
    # torch.quantile rejects inputs above 2^24 elements (fp8 t8192 prefill is
    # 58M), so stride-subsample for the p95 estimate only - the PASS/FAIL
    # verdict above uses the full tensor.
    flat_rel = row_rel.flatten()
    if flat_rel.numel() > (1 << 24):
        flat_rel = flat_rel[:: (flat_rel.numel() + (1 << 24) - 1) // (1 << 24)]
    p95_row_rel = torch.quantile(flat_rel, 0.95).item()
    bad = int((row_rel > rtol).sum().item())
    worst_tok = int(row_rel.max(dim=1).values.argmax().item())
    verdict = "PASS" if bad == 0 and bad_nonfinite == 0 else "FAIL"
    xdtype = "fp16" if X_DTYPE == torch.float16 else "bf16"
    print(
        f"PRECISION backend=zbal-dfc mode={MODE} x={xdtype} rank={rank} {verdict} max_row_rel={max_row_rel:.4f} "
        f"p95_row_rel={p95_row_rel:.4f} bad={bad}/{row_rel.numel()} nonfinite={bad_nonfinite} "
        f"worst_token={worst_tok} "
        f"max_abs={abs_err.max().item():.4f} out_l1={out_f.abs().sum().item():.3e} "
        f"ref_l1={ref.abs().sum().item():.3e}",
        file=sys.stdout,
        flush=True,
    )
    if os.environ.get("ZBAL_CMP_ROWDUMP"):
        # Row-level forensics: which tokens failed and how much of each row is bad
        # (a whole-row blowup points at the combine mapping, a single column band
        # at one GEMM tile).
        bad_mask = row_rel.max(dim=1).values > rtol
        bad_rows = torch.nonzero(bad_mask).flatten()
        head = bad_rows[:16].tolist()
        cols = int((row_rel[bad_mask] > rtol).sum().item()) if bad_mask.any() else 0
        print(
            f"ROWDUMP rank={rank} nbad_rows={int(bad_rows.numel())} first16={head} bad_elems={cols}",
            file=sys.stdout,
            flush=True,
        )
        # Expert/owner attribution: a corrupt expert contribution marks exactly the
        # tokens routed to that expert, so the bad-row set should match one expert's
        # (or one owner rank's) token set with high precision AND recall. Scattered
        # rows matching nothing point at the row mapping instead.
        nbad = int(bad_mask.sum().item())
        if eid is not None and nbad > 0 and nbad < bad_mask.numel():
            eid_l = eid.long()
            hits = []
            for e in range(int(eid_l.max().item()) + 1):
                m = (eid_l == e).any(dim=1)
                tp = int((m & bad_mask).sum().item())
                if tp:
                    hits.append((tp, e, int(m.sum().item())))
            hits.sort(reverse=True)
            for tp, e, cnt in hits[:3]:
                print(
                    f"BADEXP rank={rank} e={e} owner={e // max(nle, 1)} tp={tp} nbad={nbad} "
                    f"ntokens={cnt} prec={tp / max(cnt, 1):.3f} rec={tp / max(nbad, 1):.3f}",
                    file=sys.stdout,
                    flush=True,
                )
            rank_hits = []
            for q in range(int(eid_l.max().item()) // max(nle, 1) + 1):
                m = (eid_l // max(nle, 1) == q).any(dim=1)
                tp = int((m & bad_mask).sum().item())
                if tp:
                    rank_hits.append((tp, q, int(m.sum().item())))
            rank_hits.sort(reverse=True)
            for tp, q, cnt in rank_hits[:2]:
                print(
                    f"BADOWNER rank={rank} owner={q} tp={tp} nbad={nbad} ntokens={cnt} "
                    f"prec={tp / max(cnt, 1):.3f} rec={tp / max(nbad, 1):.3f}",
                    file=sys.stdout,
                    flush=True,
                )
            # Is the damage load-correlated? Print the local per-expert pick count
            # and the bad rate for the most-picked experts (the group-common skew
            # table makes the local ranking track the global one).
            cnt_all = torch.bincount(eid_l.flatten(), minlength=int(eid_l.max().item()) + 1).float()
            top = cnt_all.topk(min(6, int(cnt_all.numel())))
            parts = []
            for e in top.indices.tolist():
                m = (eid_l == e).any(dim=1)
                ntok = int(m.sum().item())
                br = float((m & bad_mask).sum().item()) / max(ntok, 1)
                parts.append(f"e{e}:cnt{int(cnt_all[e].item())}:tok{ntok}:bad{br:.2f}")
            print(f"EXPLOAD rank={rank} bad={nbad} " + " ".join(parts), file=sys.stdout, flush=True)
    return bad == 0 and bad_nonfinite == 0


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

    # One bulk host copy, then a vectorized subset search: the previous
    # per-token loop issued a device round-trip per candidate subset
    # (bs * C(tk,<=3) syncs - minutes at t8192); host ops over [bs, h] blocks do
    # the same math, in the same fp32 add order, in seconds.
    out_f = out_t.to(torch.float32).cpu()
    ref_c = ref.cpu()
    eid_c = eid.cpu()
    bs, h = out_f.shape
    tk = eid.shape[1]
    pair_mat = contribs.cpu().view(bs, tk, h)
    row_amp = ref_c.abs().amax(dim=1).clamp_min(1e-3)
    bad_full = int((((out_f - ref_c).abs() / row_amp.unsqueeze(1)) > rtol).sum())
    combos = [()]
    for size in range(1, min(3, tk) + 1):
        combos.extend(itertools.combinations(range(tk), size))
    best_err = (out_f - ref_c).abs().amax(dim=1).clone()
    # Host-side buffers: torch defaults to the NPU here, and a mask on the wrong
    # device breaks the CPU-side pair_mat indexing below.
    best_c = torch.zeros(bs, dtype=torch.long, device=best_err.device)
    for ci in range(1, len(combos)):
        pm = pair_mat[:, combos[ci][0]]
        for k in combos[ci][1:]:
            pm = pm + pair_mat[:, k]
        err = (out_f - (ref_c - pm)).abs().amax(dim=1)
        upd = err < best_err
        best_err[upd] = err[upd]
        best_c[upd] = ci
    # Row error under each token's winning subset - only a handful of distinct
    # winners, so batch each once instead of reading per token.
    rel = torch.empty((bs, h), dtype=torch.float32, device=out_f.device)
    for ci in torch.unique(best_c).tolist():
        m = best_c == ci
        if ci == 0:  # empty drop set wins whenever no subset improves the row
            rel[m] = (out_f[m] - ref_c[m]).abs() / row_amp[m].unsqueeze(1)
            continue
        rows = pair_mat[m]
        pm = rows[:, combos[ci][0]]
        for k in combos[ci][1:]:
            pm = pm + rows[:, k]
        rel[m] = (out_f[m] - (ref_c[m] - pm)).abs() / row_amp[m].unsqueeze(1)
    row_max = rel.amax(dim=1)
    bad_adj = int((rel > rtol).sum())
    p95_adj = float(row_max.sort().values[int(bs * 0.95)])
    best_list = best_c.tolist()
    drops = [len(combos[c]) for c in best_list]
    dead_pairs = [(t, int(eid_c[t, k])) for t, c in enumerate(best_list) for k in combos[c]]
    hist = Counter(drops)
    unexp = (row_max > rtol).nonzero().flatten().tolist()
    print(
        f"FP8ATTR rank={rank} drop_hist={dict(sorted(hist.items()))} dead_pairs={len(dead_pairs)} "
        f"bad_full={bad_full}/{bs * h} bad_adj={bad_adj}/{bs * h} p95_adj={p95_adj:.4f} "
        f"unexplained_tok={len(unexp)}/{bs} {unexp[:12]} "
        f"unexp_maxrel={[(t, round(float(row_max[t]), 3)) for t in unexp[:8]]} "
        f"dead_first={[(t, e) for t, e in dead_pairs[:12]]}",
        file=sys.stdout,
        flush=True,
    )


def precision_counts_check(rank, got, eid, ne, num_ranks):
    """Ground-truth check of expert_token_nums: bincount of ALL ranks' eid.

    Routing counts are exactly computable — each (token, k) pair contributes
    one row to its expert, so a mismatch here indicts routing/dispatch; a
    match moves suspicion to the GEMM/combine/unpermute stages (or weights).
    Supports both a global [ne] count vector and a local [nle] slice.
    """
    eids = [torch.empty_like(eid, dtype=torch.int64) for _ in range(num_ranks)]
    dist.all_gather(eids, eid.to(torch.int64))
    expected_all = torch.bincount(torch.cat([e.flatten() for e in eids]), minlength=ne)
    expected = expected_all
    got = got.to(torch.int64).flatten()
    nle = ne // num_ranks
    if got.numel() == ne:
        pass
    elif got.numel() == nle:
        expected = expected_all[rank * nle : (rank + 1) * nle]
    else:
        verdict = "FAIL" if W4A8 else "SKIP"
        print(f"COUNTS rank={rank} {verdict} unexpected_shape={tuple(got.shape)}", file=sys.stdout, flush=True)
        return False
    diff = (got - expected).abs()
    bad = int((diff != 0).sum().item())
    detail = ""
    if bad:
        idx = diff.nonzero().flatten()[:8].tolist()
        detail = " first_bad=" + str([(i, int(got[i]), int(expected[i])) for i in idx])
    print(
        f"COUNTS rank={rank} {'OK' if bad == 0 else 'MISMATCH'} bad={bad}/{expected.numel()}{detail}",
        file=sys.stdout,
        flush=True,
    )
    if os.environ.get("ZBAL_CMP_PLANDUMP") is not None:
        # Ground truth this rank must compute = its own expert block's total; the
        # balance plan's row total has to match it (and fit maxOutputSize).
        blk = expected_all[rank * nle : (rank + 1) * nle]
        print(
            f"COUNTSGT rank={rank} block_sum={int(blk.sum().item())} block_max={int(blk.max().item())} "
            f"got_sum={int(got.sum().item())} gt_all={int(expected_all.sum().item())}",
            file=sys.stdout,
            flush=True,
        )
    return bad == 0


# Perf routing modes: `random` is iid uniform routing (the default workload) and `skew` is the
# synthetic hot-expert worst case (hottest EP rank = --skew-rank-ratio x the average rank total,
# one expert per rank block at --skew-expert-min..max x the all-expert average). Seeds are fixed
# per pattern+rank so every arm of a comparison sees identical routing. Retired ids (1 uniform,
# 3 singlehot, 4 zipf, 5 dispersed, 6 normal, 7 onesink) stay vacant so seeds never alias them;
# 2 and 8 keep random/skew stable across that retirement.
_BAL_PAT_ID = {"random": 2, "skew": 8}


def _skew_weights(ne, nle, rank_ratio, hot_lo, hot_hi):
    """Explicit hot-expert table for the synthetic worst case (pattern `skew`).

    Two independent, directly checkable properties (mean rank total == 1):
      - EP-rank load: per-rank owned total ramps linearly with mean 1 and max
        `rank_ratio`, so max/average == rank_ratio exactly;
      - expert tail: the block's first expert carries hot_r/nle weight, i.e.
        hot_r x the all-expert average (all-expert mean weight == 1/nle because
        the per-rank totals sum to R). hot_r ramps with rank temperature from
        `hot_lo` (coldest rank) to `hot_hi` (hottest rank), so every rank has a
        hot expert as close to the [hot_lo, hot_hi] band as its own total
        allows: a rank of total T cannot spend more than 85% of T on it, which
        only binds for very cold ranks at a high rank_ratio (reported as capped).

    Requires ne % nle == 0, at least two ranks, and rank_ratio < 2 so the coldest
    rank keeps a positive total."""
    nr = ne // nle
    if ne % nle != 0 or nr < 2:
        raise ValueError(f"skew needs ne % nle == 0 and ne//nle >= 2, got ne={ne} nle={nle}")
    if not 1.0 <= rank_ratio < 2.0:
        raise ValueError(f"skew rank_ratio must be in [1, 2), got {rank_ratio}")
    if not 0.0 < hot_lo <= hot_hi:
        raise ValueError(f"skew needs 0 < hot_lo <= hot_hi, got {hot_lo}/{hot_hi}")
    # device= is mandatory: the ambient default device in a worker is NPU, and a CPU
    # generator with a default-device tensor raises at multinomial dispatch.
    u = torch.linspace(-1.0, 1.0, nr, dtype=torch.float64, device="cpu")
    tot = 1.0 + (rank_ratio - 1.0) * u
    hot = hot_lo + (hot_hi - hot_lo) * (tot - tot.min()) / (tot.max() - tot.min())
    hot = torch.minimum(hot, 0.85 * tot * nle)  # leave 15% of the block to the cold experts
    w = ((tot - hot / nle) / (nle - 1)).repeat_interleave(nle)
    w.view(nr, nle)[:, 0] = hot / nle
    return w


def _routing_stat_line(tag, rank, eid, ne):
    """rank-0 self-report of the achieved routing concentration (top-10 share and
    normalized entropy), so the generated workload is verifiable on-machine."""
    if rank != 0:
        return
    cnt = torch.bincount(eid.flatten().to(torch.int64).cpu(), minlength=ne).double()
    p = cnt / cnt.sum()
    top10 = cnt.topk(min(10, ne)).values.sum().item()
    nz = p[p > 0]
    log_ne = float(torch.log(torch.tensor(float(ne))).item())
    entropy = float(-(nz * nz.log()).sum().item()) / log_ne
    print(f"ROUTESTAT {tag} rank=0 top10_share={top10:.3f} norm_entropy={entropy:.3f}", file=sys.stdout, flush=True)


def _balance_routing(pattern, rank, bs, topk, ne, nle, out_device="npu"):
    """Deterministic per-pattern routing (fixed seeds - python's hash() is
    per-process salted, so never seed from it)."""
    g = torch.Generator().manual_seed(20261012 + 997 * _BAL_PAT_ID[pattern] + rank)
    n = bs * topk
    if pattern == "random":
        # iid uniform expert ids: the default workload.
        flat = torch.randint(0, ne, (n,), generator=g, device="cpu")
    else:  # skew: hot-expert worst case, verified on-machine by --skew-stats / SKEWSTAT.
        w = _skew_weights(ne, nle, SKEW_RANK_RATIO, SKEW_EXPERT_MIN, SKEW_EXPERT_MAX)
        flat = torch.multinomial(w, n, replacement=True, generator=g)
    return flat.reshape(bs, topk).to(torch.int32).to(out_device)


def _skew_stat(rank, bs, topk, ne, nle):
    """rank-0 verification that the `skew` routing lands in the requested bands:
    the hottest EP rank carries 1.3-1.8x the average rank total, and the largest
    expert is 10-15x the all-expert average. Per rank it also prints how many
    times the global average that rank's own hot expert reaches (the ramp from
    hot_lo on the coldest rank to hot_hi on the hottest one, capped when a very
    cold rank cannot afford it). Every rank's picks are regenerated here
    (rank-seeded CPU generator, no cross-rank traffic), so the printed numbers
    are exactly what dispatch will consume."""
    if rank != 0:
        return
    nr = ne // nle
    # device="cpu" is load-bearing, exactly as in the generator: the worker runs
    # under an ambient NPU device and a default factory would land the
    # accumulator there while the routing stays on CPU.
    cnt = torch.zeros((nr, ne), dtype=torch.int64, device="cpu")
    for src in range(nr):
        eid = _balance_routing("skew", src, bs, topk, ne, nle, out_device="cpu").to(torch.int64)
        cnt[src] = torch.bincount(eid.reshape(-1), minlength=ne)
    per_src_owner = cnt.view(nr, nr, nle)          # [source rank, owner rank, local expert]
    owned = per_src_owner.sum(dim=0).sum(dim=1)    # tokens owned (dispatched) by each rank
    all_cnt = cnt.sum(dim=0).double()              # tokens per expert over every rank
    hot_cnt = per_src_owner.sum(dim=0)[:, 0].double()  # local expert 0 is the planted hot one
    mean_expert = all_cnt.mean().item()
    rank_ratio = owned.max().item() / owned.double().mean().item()
    expert_ratio = all_cnt.max().item() / mean_expert
    hot_ratio = hot_cnt / mean_expert              # per-rank hot expert / all-expert mean
    # Tolerances absorb multinomial noise: the rank band needs +-0.01 absolute, and the
    # expert band needs 3 sigma of the hottest expert's own count (h * n/E picks), which
    # is what a knob parked exactly on a band edge must not flip to FAIL on.
    n = max(bs * topk, 1)
    expert_tol = max(0.3, 3.0 * math.sqrt(SKEW_EXPERT_MAX * ne / n))
    rank_ok = 1.3 - 0.01 <= rank_ratio <= 1.8 + 0.01
    expert_ok = SKEW_EXPERT_MIN - expert_tol <= expert_ratio <= SKEW_EXPERT_MAX + expert_tol
    capped = int((hot_ratio < SKEW_EXPERT_MIN - expert_tol).sum().item())
    ok = rank_ok and expert_ok
    print(f"SKEWSTAT pat=skew bs={bs} k={topk} e={ne} nle={nle} "
          f"rank_ratio_target={SKEW_RANK_RATIO:.2f} "
          f"expert_ratio_target={SKEW_EXPERT_MIN:.0f}-{SKEW_EXPERT_MAX:.0f} "
          f"expert_tol={expert_tol:.2f} "
          f"rank_ratio={rank_ratio:.3f} rank_min_ratio={owned.min().item() / owned.double().mean():.3f} "
          f"expert_max_over_mean={expert_ratio:.2f} "
          f"hot_over_mean_min={hot_ratio.min().item():.2f} hot_over_mean_max={hot_ratio.max().item():.2f} "
          f"hot_capped_ranks={capped} verdict={'PASS' if ok else 'FAIL'}", file=sys.stdout, flush=True)
    print(f"SKEWRANKS owned={[int(v) for v in owned.tolist()]} hot={[int(v) for v in hot_cnt.tolist()]}",
          file=sys.stdout, flush=True)


# ---------------------------------------------------------------------------
# Closed-form exact check (--check-exact): special tensors whose whole-chain
# output is hand-predictable, asserted at ZERO tolerance (the complement of
# --check-precision). Any mismatch is a real defect; the failing row decodes.
#
# Construction (per rank, identical weights on all ranks):
#   - x[t] one-hot at column p_t (amplitude AMP): MX quantization round-trips
#     exactly and GEMM1's A leg reads exactly one weight row p_t.
#   - w1 gate half (< ffn/2) constant GATE: silu of it is exact in fp32.
#   - w1 up half carries u=1 only at column g2 + (p % m)*nle + gl, m = g2//nle:
#     the output position q encodes p mod m and the owner's local expert gl, so
#     a wrong A row / expert / routing lands at a decodable position.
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
#
# Extensions (--exact-family, each stays on the proven lattice):
#   mixed - per-token amp {AMP, 0} (t%3: zero rows probe the dispatch-quant
#     zero-amax path), per-slot esc {0.25, 0.5, 1.0} (combine weight indexing
#     with varying magnitudes), w2 diagonal +/-DIAG by column parity (negative
#     w2 payload / fp16 gmC2 / bf16 combine sums; silu itself must stay on the
#     saturated positive branch - it is not odd, a negative x breaks the table).
#   sat (fp8 only) - second one-hot at AMP/2 in the same MX block as the
#     primary (primary moved to slot 1, secondary at the block's slot 0), so
#     dispatch quant picks the block amax from one element while the other
#     lands strictly below format max. The secondary columns are gate-dead in
#     w1 (else y1_gate=(A+A/2)*GATE leaves the lattice); the 2:1 power ratio
#     keeps every requant exact under both per-block and per-token scale
#     conventions. int8 rejects sat: its per-token 127 scale makes a
#     half-amplitude payload inexact.
# Routing: --perf-routing feeds the same deterministic skew generators as the
# perf arms (CPU-generated, seeded by pattern+rank, so any rank can regenerate
# every rank's picks bit-identically for the counts expectation and the tight
# maxOutputSize); default stays the certified round-robin. Expert counts are
# bincount-derived, so no bs*topk%E divisibility is needed (g2%nle is geometry
# of the position encoding and stays).
# ---------------------------------------------------------------------------


def _exact_params():
    if W4A8:
        # L=10: gate=32/up=16 -> silu(10)*10 -> FP16 100 -> MXFP8 96 -> W2*2=192.
        # Both gate and up exceed the bound, so missing either clamp fails exactly.
        if SWIGLU_LIMIT == 10.0:
            return dict(gate=32.0, amp=1.0, diag=2.0, unit=192.0, up=16.0)
        return dict(gate=32.0, amp=1.0, diag=2.0, unit=64.0)
    if W1_FP8_FMT is None:
        return dict(gate=20.0, amp=1.0, diag=1.0, unit=20.0)
    return dict(gate=224.0, amp=2.0, diag=56.0, unit=50176.0)


def _exact_generate(rank, num_ranks, bs, h, ffn, ne, tk, family="base"):
    """Special-tensor inputs and logical weights for the closed-form check.
    Returns (par, cols, eid, esc, x, w1, w2, amp) where amp[t] scales token t's
    contribution (1 everywhere outside the mixed family). Everything here is native:
    the fp32 weight material is a load-time source, and _exact_pack streams it into
    pool-resident ABI tensors one expert at a time."""
    nle, g2 = ne // num_ranks, ffn // 2
    par = _exact_params()
    cols = (1 + torch.arange(bs) * num_ranks + rank) % (h - 2)
    cols = cols.to(torch.int64)
    if family == "sat":
        # Primary at slot 1 of block t%nblk, secondary at the same block's
        # slot 0: same MX block, two magnitudes (see the family notes above).
        cols = (32 * (torch.arange(bs) % (h // 32)) + 1).to(torch.int64)
    eid = ((torch.arange(bs * tk) + rank * nle) % ne).reshape(bs, tk).to(torch.int32).to("npu")
    esc = torch.full((bs, tk), 0.25, dtype=torch.float32, device="npu")
    amp = torch.ones(bs, dtype=torch.float32)
    if family == "mixed":
        # Same bf16 default dtype hazard as esc below: amp feeds unit-weight terms that land in fp32 accumulators.
        amp = torch.where(torch.arange(bs) % 3 == 2, torch.zeros(bs), torch.ones(bs)).to(torch.float32)
        # The bf16 default dtype makes the scalar-promoted powers bf16; the op's ABI requires fp32 weights.
        esc = (0.25 * 2.0 ** (torch.arange(tk, device="npu") % 3)).repeat(bs, 1).to(torch.float32)
    # The hot-column write must be dtype-uniform: aclnnIndexPutImpl rejects a
    # tensor value whose dtype differs from self on both SoCs' op-plugin builds
    # (A5 EZ1001, A3 ERR01002), so cast to X_DTYPE before the write. Under the
    # ambient npu device context every factory here lands on the device; without
    # it the same code builds on CPU and the trailing .to("npu") moves it once.
    # Values {AMP, AMP/2, 0} are exact in bf16/fp16, so base stays bit-identical.
    x = torch.zeros((bs, h), dtype=X_DTYPE)
    rows = torch.arange(bs)
    x[rows, cols] = (par["amp"] * amp).to(X_DTYPE)
    if family == "sat":
        # utils.py sets the default dtype to bf16 for the workers, so a python scalar becomes a bf16
        # tensor here; aclnn's index_put rejects a tensor value whose dtype differs from self, while
        # plain scalar assignment is exempt. Cast every non-scalar write to the destination dtype.
        x[rows, cols - 1] = torch.as_tensor(par["amp"] / 2, dtype=x.dtype, device=x.device)
    x = x.to("npu")
    cols = cols.to("npu")
    amp = amp.to("npu")
    w1 = torch.zeros((nle, h, ffn), dtype=torch.float32, device="npu")
    w1[:, :, :g2] = par["gate"]
    if family == "sat":
        w1[:, torch.arange(0, h, 32, device="npu"), :g2] = 0.0
    pp = torch.arange(h, device="npu").unsqueeze(0).expand(nle, h)
    gg = torch.arange(nle, device="npu").view(nle, 1).expand(nle, h)
    up = par.get("up", 1.0)
    if W4A8 and SWIGLU_LIMIT == 10.0:
        # bf16 default dtype again: keep the value in w1's dtype so the index_put passes aclnn.
        up = torch.where(gg % 2 == 0, up, -up).to(w1.dtype)
    w1[gg, pp, g2 + (pp % (g2 // nle)) * nle + gg] = up
    w2 = torch.zeros((nle, g2, h), dtype=torch.float32, device="npu")
    d = torch.arange(g2, device="npu")
    w2[:, d, d] = par["diag"]
    if family == "mixed":
        # Elementwise: a tensor-valued diagonal write routes through aclnnIndexPutImpl.
        signs = torch.where(torch.arange(h, device="npu") % 2 == 0, 1.0, -1.0)
        w2 = w2 * signs
    return par, cols, eid, esc, x, w1, w2, amp


def _exact_pack(w1, w2, nle, h, ffn, *, w13_nz=False):
    """Pack per op convention (int8 zN / fp8 ND+e8m0) and self-check that the
    value table survives the packer's quantization bit-exactly. The ABI tensors are
    the only pool residents; the fp32 sources and every packing transient stay native."""
    ones1 = torch.ones((nle, ffn), device=w1.device)
    ones2 = torch.ones((nle, h), device=w2.device)
    if W4A8:
        w1p, s1 = prepare_w1_fp4_pooled(w1, ones1, check_exact=True, w13_nz=w13_nz)
        w2p, s2 = prepare_w1_fp4_pooled(w2, ones2, check_exact=True)
        return w1p, s1, w2p, s2
    if W1_FP8_FMT is None:
        w1p, s1 = prepare_w1_int8(w1, ones1)
        w2p, s2 = prepare_w1_int8(w2, ones2)
        return w1p, s1, w2p, s2
    w1p, s1 = prepare_w1_fp8(w1, ones1, W1_FP8_FMT, nd_payload=True, check_exact=True)
    w2p, s2 = prepare_w1_fp8(w2, ones2, W1_FP8_FMT, nd_payload=True, check_exact=True)
    return w1p, s1, w2p, s2


def _exact_expected(par, eid, cols, esc, amp, bs, h, ffn, nle, col_sign=False, cols2=None, shared=False):
    """Closed-form expected output, from the construction formulas alone.
    Per pick (t, s) the contribution is esc[t,s] * amp[t] * unit, at column
    enc(p_t, gl) (sign-flipped by column parity when col_sign); cols2 adds the
    sat family's secondary hot at AMP/2. Base-family values stay bit-identical
    to the constant-weight form (esc=0.25 and amp=1 multiply by exact ones).
    shared adds the shared expert's one-per-token unit-weight term."""
    g2 = ffn // 2
    m = g2 // nle
    gl = eid.to(torch.int64) % nle
    wt = (0.25 * par["unit"]) * (esc / 0.25) * amp.unsqueeze(1)
    qq = (cols.unsqueeze(1) % m) * nle + gl
    if col_sign:
        wt = wt * torch.where(qq % 2 == 0, 1.0, -1.0)
    pairs = [(qq, wt)]
    if cols2 is not None:
        qq2 = (cols2.unsqueeze(1) % m) * nle + gl
        wt2 = (0.25 * par["unit"] * 0.5) * (esc / 0.25) * amp.unsqueeze(1)
        if col_sign:
            wt2 = wt2 * torch.where(qq2 % 2 == 0, 1.0, -1.0)
        pairs.append((qq2, wt2))
    exp = torch.zeros((bs, h), dtype=torch.float32, device="npu")
    for q_, w_ in pairs:
        if W4A8 and SWIGLU_LIMIT == 10.0:
            w_ = w_ * torch.where(gl % 2 == 0, 1.0, -1.0)
        flat = (torch.arange(bs, device="npu").unsqueeze(1) * h + q_).flatten()
        exp.view(-1).index_add_(0, flat, w_.flatten())
    if shared:
        # Shared expert == local expert 0 taken once per token with weight unit*amp (same column and parity flip).
        q0 = (cols.to(torch.int64) % m) * nle
        w0 = par["unit"] * amp
        if col_sign:
            w0 = w0 * torch.where(q0 % 2 == 0, 1.0, -1.0)
        exp.view(-1).index_add_(0, torch.arange(bs, device="npu") * h + q0, w0)
    return exp.to(X_DTYPE)


def _exact_routing(pattern, rank, bs, tk, ne, nle, out_device="npu"):
    """Deterministic routing for the exact check. None = the certified
    round-robin; otherwise the named skew generator shared with the perf arms
    (fixed pattern+rank seeds, generated on CPU regardless of out_device, so
    the counts expectation and the tight maxOutputSize regenerated on any
    device are bit-identical to what the run dispatched)."""
    if pattern is None:
        flat = (torch.arange(bs * tk) + rank * nle) % ne
        return flat.reshape(bs, tk).to(torch.int32).to(out_device)
    return _balance_routing(pattern, rank, bs, tk, ne, nle, out_device=out_device)


def _exact_expected_counts(bs, tk, ne, nle, num_ranks, pattern=None):
    """Per-expert pick counts across ALL ranks (deterministic - no
    communication needed). Full [ne] vector; callers slice their local block
    and derive the tight per-rank receive budget from the block sums."""
    # device="cpu" is load-bearing: the rank body runs under an ambient npu
    # device context that forces no-device factories onto NPU, and the routing
    # input below is CPU - the += would raise a device mismatch (ERR01002).
    counts = torch.zeros(ne, dtype=torch.int64, device="cpu")
    for r in range(num_ranks):
        counts += torch.bincount(
            _exact_routing(pattern, r, bs, tk, ne, nle, out_device="cpu").flatten().to(torch.int64), minlength=ne
        )
    return counts


def _exact_report_bad(rank, got, exp, cols, nle, g2, limit=4):
    """Per-token diff with position decode: a spike at a wrong column names
    the (local expert, p-class) the GEMM actually read.  The missing-column
    values separate an exact-zero loss (unwritten / zeroed source) from a
    wrong-but-live value (stale row from another launch)."""
    m = g2 // nle
    for t in ((got != exp).any(dim=1)).nonzero().flatten()[:limit].tolist():
        epos = exp[t].nonzero().flatten().tolist()
        gpos = got[t].nonzero().flatten().tolist()
        diff = [(q, float(got[t, q]), float(exp[t, q])) for q in (got[t] != exp[t]).nonzero().flatten().tolist()][:4]
        dec = [(gl, ((q - gl) // nle) % m) for q in gpos[:4] for gl in range(nle) if (q - gl) % nle == 0]
        print(
            f"EXACTBAD rank={rank} t={t} p={int(cols[t])} exp_pos={epos[:8]} got_pos={gpos[:8]} "
            f"diff={diff} got_max={float(got[t].abs().max())} got_decode={dec}",
            file=sys.stdout,
            flush=True,
        )


def run_state_check(buf, rank, num_ranks, args, pool_ctx):
    """Reuse one communicator across formats, dtypes, scenarios, shapes, and a rejected call."""
    global W4A8, W1_FP8_FMT, X_DTYPE, MODE, SWIGLU_LIMIT
    original = W4A8, W1_FP8_FMT, X_DTYPE, MODE, SWIGLU_LIMIT
    ne, tk = args.num_experts, args.num_topk
    step = ne // math.gcd(ne, tk)
    variants = [
        (True, "e4m3", torch.bfloat16, "prefill", 0),
        (False, "e4m3", torch.bfloat16, "prefill", 0),
        (True, "e4m3", torch.bfloat16, "decode", 0),
        (True, "e4m3", torch.float16, "prefill", 0),
        (True, "e4m3", torch.float16, "decode", 0),
        (True, "e4m3", torch.float16, "prefill", 1),
        (True, "e4m3", torch.bfloat16, "prefill", 0),
    ]
    variants = [(*v, 0.0) for v in variants]
    variants.extend([(True, "e4m3", torch.bfloat16, "prefill", 0, limit) for limit in (10.0, 0.0, 10.0)])
    try:
        for index, (W4A8, W1_FP8_FMT, X_DTYPE, MODE, resize, SWIGLU_LIMIT) in enumerate(variants):
            bs = args.num_tokens + resize * step
            h, ffn = args.hidden + resize * 64, args.ffn_dim + resize * 128
            nle = ne // num_ranks
            par, cols, eid, esc, x, w1, w2, amp = _exact_generate(rank, num_ranks, bs, h, ffn, ne, tk)
            w1p, s1, w2p, s2 = _exact_pack(w1, w2, nle, h, ffn)
            del w1, w2  # fp32 sources are dead once packed; keep one ABI set in the pool at a time
            expected = _exact_expected(par, eid, cols, esc, amp, bs, h, ffn, nle)
            counts = _exact_expected_counts(bs, tk, ne, nle, num_ranks)
            counts = counts[rank * nle : (rank + 1) * nle].to(x.device)
            call = dict(
                x=x,
                topk_idx=eid,
                weight1=w1p,
                scale1=s1,
                weight2=w2p,
                scale2=s2,
                topk_weights=esc,
                max_output_size=bs * tk * num_ranks,
                num_experts=ne,
                quant_mode=6 if W4A8 else 1,
                mode=MODE,
                swiglu_limit=SWIGLU_LIMIT,
            )
            if index == 0:
                try:
                    buf.dispatch_ffn_combine(**dict(call, scale2=s2[..., :-1].contiguous()))
                except (ValueError, RuntimeError):
                    print(f"STATE rank={rank} rejected_bad_scale=1", flush=True)
                else:
                    raise AssertionError("W4A8 accepted a short S2 buffer")
            for capacity in (bs * tk * num_ranks, bs * tk * num_ranks + 128):
                call["max_output_size"] = capacity
                for repeat in range(3):
                    dist.barrier()
                    got = buf.dispatch_ffn_combine(**call)
                    torch.npu.synchronize()
                    if not torch.equal(got[0], expected) or not torch.equal(got[1].long(), counts):
                        raise AssertionError(f"state check failed: variant={index} repeat={repeat} capacity={capacity}")
            print(
                f"STATE rank={rank} variant={index} w4a8={W4A8} fp8={W1_FP8_FMT} x={X_DTYPE} "
                f"mode={MODE} M={bs} K={h} N={ffn} swiglu_limit={SWIGLU_LIMIT} PASS",
                flush=True,
            )
            # Release this variant's pool set before the next variant allocates its own,
            # so the pool only ever holds one ABI set during the sweep.
            del w1p, s1, w2p, s2, call, expected, counts, got
            torch.npu.empty_cache()
    finally:
        W4A8, W1_FP8_FMT, X_DTYPE, MODE, SWIGLU_LIMIT = original


def _finish_dfc_run(buf, offload):
    if offload:
        torch.npu.synchronize()
    dist.barrier()
    if offload:
        buf.uninit_host_w2()


def run_exact_check(rank, num_ranks, args, buf, pool_ctx, offload=False):
    """--check-exact flow: build special tensors, run the op, compare against
    the closed-form expectation with zero tolerance.  Fails with a nonzero
    exit code. W4A8 --check-precision also enforces its verdict."""
    bs, h, ffn, ne, tk = args.num_tokens, args.hidden, args.ffn_dim, args.num_experts, args.num_topk
    nle, g2 = ne // num_ranks, ffn // 2
    assert g2 >= nle, "exact check needs g2>=nle (position encoding)"
    pattern = args.perf_routing
    par, cols, eid, esc, x, w1, w2, amp = _exact_generate(rank, num_ranks, bs, h, ffn, ne, tk, args.exact_family)
    if pattern is not None:
        # Same generators (and seeds) as the perf arms, so exact and precision
        # arms of one config see byte-identical routing.
        eid = _exact_routing(pattern, rank, bs, tk, ne, nle)
        print(
            f"ROUTEHASH ctx=exact pat={pattern} rank={rank} bytesum={hash_tensor(eid)} "
            f"elemsum={int(eid.to(torch.int64).sum().item())}",
            file=sys.stdout,
            flush=True,
        )
        _routing_stat_line(f"exact-{pattern}", rank, eid, ne)
    if W1_FP8_FMT is not None and not torch.equal(mx_quant_along(x, W1_FP8_FMT, axis=1)[2], x):
        raise AssertionError("exact x value table is not MX-quantization-invariant; construction bug")
    pack_base = torch.npu.memory_allocated()
    reset_peak = getattr(torch.npu, "reset_peak_memory_stats", None)
    if reset_peak is not None:
        reset_peak()
    w1p, s1, w2p, s2 = _exact_pack(w1, w2, nle, h, ffn, w13_nz=args.w13_fp4_nz)
    # The packer streams one expert at a time, so the native peak must stay a few
    # expert-sized temporaries above the source weights (an aggregated stack of any
    # kind - the old pays/deqs path - would show up here as an nle-sized jump).
    max_alloc = getattr(torch.npu, "max_memory_allocated", None)
    if max_alloc is not None:
        transient = max_alloc() - pack_base
        one_expert = h * ffn * 4
        print(
            f"EXACTPACK rank={rank} pack_transient_mib={transient / 2**20:.0f} one_expert_mib={one_expert / 2**20:.0f}",
            file=sys.stdout,
            flush=True,
        )
    # The fp32 reference weights are dead once packed. The prefill workspace (1.5x the
    # per-rank mean of the group row budget) shares the exchange slice with the test
    # tensors, so the GiB they hold decides whether the launch fits.
    del w1, w2
    torch.npu.empty_cache()
    full_counts = _exact_expected_counts(bs, tk, ne, nle, num_ranks, pattern)
    # maxout is the group-wide row budget; the launch reserves ceil(1.5*maxout/EP) rows
    # per rank and the forced-migration phase keeps every rank under that ceiling. The
    # default bs*tk*EP is the exact group total for equal batches; ZBAL_EXACT_MAXOUT can
    # shrink it for memory-bound runs, but ceil(1.5*maxout/EP) must still cover bs*tk and
    # the routing's post-balance peak (`tight` is the no-balance per-rank peak, printed
    # for reference).
    tight = int(full_counts.view(num_ranks, nle).sum(dim=1).max().item())
    maxout = int(os.environ.get("ZBAL_EXACT_MAXOUT", str(bs * tk * num_ranks)))
    print(
        f"EXACTMAXOUT rank={rank} default={bs * tk * num_ranks} tight={tight} using={maxout}",
        file=sys.stdout,
        flush=True,
    )
    buf.malloc_dfc_workspace(pool_ctx["ws_bytes"])
    print(f"POOLWS rank={rank} allocated={buf.dfc_workspace_bytes}", file=sys.stdout, flush=True)
    report_pool_stats(rank, "exact-weights", _pool_resident_bytes(buf.dfc_workspace_bytes, w1p, s1, w2p, s2))
    if args.check_state:
        run_state_check(buf, rank, num_ranks, args, pool_ctx)

    if offload:
        buf.prepare_host_w2(w2p, s2)
    # Shared expert: local expert 0 doubles as the shared slab.
    shared_kwargs = {}
    if args.shared_expert:
        shared_kwargs = dict(shared_weight1=w1p[0], shared_scale1=s1[:ffn], shared_weight2=w2p[0], shared_scale2=s2[:h])

    def fn(synchronize_ranks=True):
        if synchronize_ranks:
            dist.barrier()
        return buf.dispatch_ffn_combine(
            x=x,
            topk_idx=eid,
            weight1=w1p,
            scale1=s1,
            weight2=w2p,
            scale2=s2,
            topk_weights=esc,
            max_output_size=maxout,
            num_experts=ne,
            quant_mode=6 if W4A8 else 1,
            mode=MODE,
            swiglu_limit=SWIGLU_LIMIT,
            **shared_kwargs,
        )

    fn()  # warmup call discarded (first-call workspace state is a known bug class)
    torch.npu.synchronize()
    # The maxOutputSize-sized workspace (~53 GiB at t=16384) lives in the same
    # exchange slice: drop the warmup's cached block so the measured call takes
    # one contiguous block instead of OOMing beside it.
    torch.npu.empty_cache()
    _reserved = getattr(torch.npu, "memory_reserved", None)
    _reserved_gib = _reserved() / 2**30 if _reserved is not None else -1.0
    print(
        f"EXACTMEM rank={rank} allocated_gib={torch.npu.memory_allocated() / 2**30:.2f} "
        f"reserved_gib={_reserved_gib:.2f}",
        file=sys.stdout,
        flush=True,
    )
    out = fn()
    torch.npu.synchronize()
    got, tok_nums = out[0].contiguous(), out[1].to(torch.int64)
    exp = _exact_expected(
        par,
        eid,
        cols,
        esc,
        amp,
        bs,
        h,
        ffn,
        nle,
        col_sign=(args.exact_family == "mixed"),
        cols2=(cols - 1 if args.exact_family == "sat" else None),
        shared=args.shared_expert,
    )
    bad = int((got != exp).sum())
    exp_counts = full_counts[rank * nle : (rank + 1) * nle]
    counts_bad = int((tok_nums != exp_counts.to(tok_nums.device)).sum())
    if args.check_graph:
        capture_stream = torch.npu.Stream()
        capture_stream.wait_stream(torch.npu.current_stream())
        graph = torch.npu.NPUGraph()
        dist.barrier()
        with torch.npu.graph(graph, stream=capture_stream):
            captured = fn(False)
        for replay in range(5):
            dist.barrier()
            graph.replay()
            torch.npu.synchronize()
            if not torch.equal(captured[0], exp) or not torch.equal(captured[1].long(), exp_counts.to(x.device)):
                raise AssertionError(f"graph replay {replay} failed exact/counts checks")
        print(f"GRAPH rank={rank} PASS replays=5 mode={MODE} x={X_DTYPE}", flush=True)
    flavor = (
        ("w4a8" if W4A8 else W1_FP8_FMT if W1_FP8_FMT is not None else "int8")
        + ("+bal" if BALANCE_ON else "")
        + (f"+{args.exact_family}" if args.exact_family != "base" else "")
        + ("+shared" if args.shared_expert else "")
        + (f"+{pattern}" if pattern is not None else "")
    )
    xdtype = "fp16" if X_DTYPE == torch.float16 else "bf16"
    verdict = "PASS" if bad == 0 and counts_bad == 0 else "FAIL"
    print(
        f"EXACT backend=zbal-dfc mode={MODE} flavor={flavor} x={xdtype} rank={rank} {verdict} bad={bad}/{exp.numel()} "
        f"nonfinite={int((~torch.isfinite(got.float())).sum())} counts_bad={counts_bad}/{nle} "
        f"w2_offload={int(offload)} unit={par['unit'] * 0.25:g} "
        f"counts_got={tok_nums.tolist()} counts_exp={exp_counts.tolist()}",
        file=sys.stdout,
        flush=True,
    )
    if bad:
        _exact_report_bad(rank, got, exp, cols, nle, g2)
    _finish_dfc_run(buf, offload)
    if bad or counts_bad:
        raise SystemExit(f"rank {rank}: exact check failed (bad={bad} counts_bad={counts_bad})")


DEEP_EP_OUT = os.environ.get("DEEP_EP_OUT", os.path.join(tempfile.gettempdir(), "deep_ep_cmp.json"))


def _dist_ids(local_rank, num_local_ranks):
    """(global_rank, world_size) from the launcher env; single node by default.

    The RC/launcher sets WORLD_SIZE=<nodes> and RANK=<node_rank>; spawn still
    passes only the per-node local rank, so EP geometry comes from here."""
    num_nodes = int(os.environ.get("WORLD_SIZE", "1"))
    node_rank = int(os.environ.get("RANK", "0"))
    return node_rank * num_local_ranks + local_rank, num_nodes * num_local_ranks


def run_deep_ep(local_rank, num_local_ranks, args):
    import deep_ep
    from deep_ep.buffer import FuseMode

    rank, num_ranks = _dist_ids(local_rank, num_local_ranks)
    _, _, group = init_dist(local_rank, num_local_ranks, "hccl")
    bs, h, ffn, ne, tk = args.num_tokens, args.hidden, args.ffn_dim, args.num_experts, args.num_topk
    nle = ne // num_ranks
    x, eid, esc, w1, s1, _, w2, s2, _, _ = generate_data(rank, bs, h, ffn, ne, tk, num_ranks)
    max_out = bs * tk * num_ranks

    num_rdma = deep_ep.Buffer.get_low_latency_rdma_size_hint(bs, h, num_ranks, ne)
    buf = deep_ep.Buffer(group, num_nvl_bytes=0, num_rdma_bytes=num_rdma, low_latency_mode=True, num_qps_per_rank=nle)

    def fn():
        dist.barrier()
        return buf.fused_deep_moe(
            x=x,
            topk_idx=eid,
            topk_weights=esc,
            gmm1_permuted_weight=w1,
            gmm1_permuted_weight_scale=s1,
            gmm2_weight=w2,
            gmm2_weight_scale=s2,
            num_max_dispatch_tokens_per_rank=max_out,
            num_experts=ne,
            quant_mode=1,
            fuse_mode=FuseMode.DISPATCH_FFN_COMBINE,
        )

    stats = kineto_stats(fn, "DispatchFFNCombine", args.num_warmups, args.num_iters, num_ranks, rank)
    if args.single_backend:
        if rank == 0:
            print(f"RESULT backend=deep-ep max_us={stats['max']:.1f} avg_us={stats['avg']:.1f}", file=sys.stdout)
    else:
        if rank == 0:
            with open(DEEP_EP_OUT, "w") as f:
                json.dump(stats, f)
            logging.info(f"[deep-ep] stats saved to {DEEP_EP_OUT}: {stats}")
    dist.barrier()


# ---------------------------------------------------------------------------
# deep-ep-staged: staged DeepEP normal baseline (perf-only, opt-in backend).
# dispatch normal + aclnnGroupedMatmulSwigluQuantV2 (GMM1 + SwiGLU + requant
# fused) + GMM2 + combine normal. One event pair per stage per iteration and a
# single sync after the loop, so the intervals are in-stream device time.
# ---------------------------------------------------------------------------
STAGED_STAGES = ("dispatch", "gmm1_swiglu", "gmm2", "combine")


def _staged_inputs(rank, args, bs, h, ne, tk, num_ranks):
    """x/eid/esc in generate_data's RNG order, so the staged arms see the same
    tokens as the zbal arms without materializing zbal weight formats."""
    seed = hash((bs, h, args.ffn_dim, ne, tk, num_ranks)) & 0x7FFFFFFF
    torch.manual_seed(seed + rank)
    x = (torch.rand((bs, h), device="npu") * 10 - 5).to(X_DTYPE)
    # Normal-mode dispatch layout rejects int32 topk_idx (its OpDef is int64).
    eid = torch.randint(0, ne, (bs, tk), dtype=torch.int64, device="npu")
    esc = torch.rand((bs, tk), dtype=torch.float32, device="npu")
    if args.perf_routing is not None:
        eid = _balance_routing(args.perf_routing, rank, bs, tk, ne, ne // num_ranks).to(torch.int64)
    return x, eid, esc


def _staged_weights(rank, args, bs, h, ne, tk, num_ranks):
    """Weights in the pertoken contract of GroupedMatmulSwigluQuantV2.

    fp8: the int8 bank is dequantized, then per-N-axis (per-channel) scaled to
    e4m3, matching the op's pertoken scenario (x and w both e4m3). The MX
    scenario of the v2 wrapper rejects dequant_dtype on this torch_npu build.
    """
    w1, s1, w2, s2 = regenerate_weights(rank, bs, h, args.ffn_dim, ne, tk, num_ranks)
    if args.w1_fp8 is None:
        return w1, s1, w2, s2

    def to_fp8(w, s):
        wf = w.float() * s.unsqueeze(1)
        scale = (wf.abs().amax(dim=1).clamp_min(1e-12) / 448.0).contiguous()
        q = (wf / scale.unsqueeze(1)).to(torch.float8_e4m3fn)
        return q, scale

    w1q, w1s = to_fp8(w1, s1)
    w2q, w2s = to_fp8(w2, s2)
    return w1q, w1s, w2q, w2s


def _run_staged_pipeline(steps, num_iters):
    """One event pair per stage per iteration, one sync after the loop."""
    n = len(steps)
    evs = [[torch.npu.Event(enable_timing=True) for _ in range(n + 1)] for _ in range(num_iters)]
    for it in range(num_iters):
        e = evs[it]
        e[0].record()
        for i, step in enumerate(steps):
            step()
            e[i + 1].record()
    torch.npu.synchronize()
    per_stage = [[] for _ in range(n)]
    totals = []
    for e in evs:
        for i in range(n):
            per_stage[i].append(e[i].elapsed_time(e[i + 1]) * 1e3)
        totals.append(e[0].elapsed_time(e[n]) * 1e3)
    return [max(v) for v in per_stage], totals


def _staged_dispatch_kwargs(buf, quant):
    """deep_ep spells the fp8 normal-dispatch switch three ways across builds.

    Old builds take ``use_fp8=True``; the current normal API replaced it with
    ``quant_mode`` (``int8`` / ``pertoken_fp8_e4m3`` / ``mx_fp8_e4m3`` / ...);
    some builds ship none of them. Pick by signature so one harness covers all
    of them; int8 arms select int8 through DEEP_NORMAL_MODE_USE_INT8_QUANT and
    need no kwarg here.
    """
    if quant != "fp8":
        return {}
    try:
        params = inspect.signature(buf.dispatch).parameters
    except (TypeError, ValueError):
        params = {}
    if "quant_mode" in params:
        return {"quant_mode": "pertoken_fp8_e4m3"}
    if "use_fp8" in params:
        return {"use_fp8": True}
    raise SystemExit("staged fp8 needs a deep_ep normal-dispatch quant switch (quant_mode/use_fp8)")


def run_deep_ep_staged(local_rank, num_local_ranks, args):
    import deep_ep

    global X_DTYPE
    rank, num_ranks = _dist_ids(local_rank, num_local_ranks)
    X_DTYPE = torch.float16 if args.x_fp16 else torch.bfloat16
    quant = "fp8" if args.w1_fp8 is not None else "int8"
    if args.w1_fp8 == "e5m2":
        raise SystemExit("deep-ep-staged supports e4m3 only: dispatch pertoken fp8 is e4m3")
    if quant == "int8":
        # Deprecated but still the only int8 switch on the public dispatch API.
        os.environ["DEEP_NORMAL_MODE_USE_INT8_QUANT"] = "1"
    else:
        os.environ.pop("DEEP_NORMAL_MODE_USE_INT8_QUANT", None)

    bs, h, ffn, ne, tk = args.num_tokens, args.hidden, args.ffn_dim, args.num_experts, args.num_topk
    install_hang_watchdog()
    # init_dist's first two args are the LOCAL rank/count: it sets the device from
    # the first and derives the global rank from WORLD_SIZE/RANK, so passing the
    # global rank here would call set_device(global) and fail on node 1 of a
    # multi-node job (8 devices per node -> 107001 for ranks >= 8).
    _, _, group = init_dist(local_rank, num_local_ranks, "hccl")
    x, eid, esc = _staged_inputs(rank, args, bs, h, ne, tk, num_ranks)
    w1q, w1s, w2q, w2s = _staged_weights(rank, args, bs, h, ne, tk, num_ranks)
    if CMP_DEBUG:
        logging.info(f"[staged] prep inputs+weights done rank={rank}")
    # Normal-mode buffers live in the dispatch/combine ops and HCCL; the
    # constructor's nvl/rdma sizes are only consumed by low-latency mode.
    buf = deep_ep.Buffer(group, num_nvl_bytes=0, num_rdma_bytes=0, low_latency_mode=False)
    if CMP_DEBUG:
        logging.info(f"[staged] buffer ready rank={rank}")
    dispatch_kw = _staged_dispatch_kwargs(buf, quant)
    dist.barrier()

    st = {}
    # One-shot receipt of what dispatch actually handed back (dtype/shape drive
    # the fused GMM1 parameter contract, so record it once at INFO).
    dispatch_logged = {"done": False}
    # First-call stage checkpoints (ZBAL_CMP_DEBUG=1 only): a native abort in
    # one of the ops otherwise leaves no python frame naming the caller.
    dbg_first = {"pending": bool(CMP_DEBUG)}

    def dbg(tag):
        if dbg_first["pending"]:
            logging.info(f"[staged] first-call stage={tag}")

    def step_dispatch():
        layout = buf.get_dispatch_layout(eid, ne)
        out = buf.dispatch(
            x,
            num_tokens_per_rank=layout[0],
            is_token_in_rank=layout[3],
            num_tokens_per_expert=layout[2],
            topk_idx=eid,
            topk_weights=esc,
            **dispatch_kw,
        )
        st["recv"], st["counts"], st["handle"] = out[0], out[3], out[4]
        if not dispatch_logged["done"]:
            dispatch_logged["done"] = True
            recv_x, recv_s = st["recv"]
            logging.info(
                f"[staged] dispatch out: x={tuple(recv_x.shape)} {recv_x.dtype} "
                f"scale={tuple(recv_s.shape)} {recv_s.dtype}"
            )
        dbg("dispatch")

    # GMM1+SwiGLU+requant keeps the fused aclnn op on both SoCs. The A8W8 form
    # only accepts FRACTAL_NZ int8 weights - an ND weight is rejected with
    # "EZ1001 ... when A8W8, the format of weight is not supported, got [NCL]"
    # (sgl's A3 baseline casts to format 29 for the same reason). The dequant /
    # quant kwargs also differ per SoC. ZBAL_STAGED_GMM1=a5|a3|split pins a
    # form; the default walks a5 -> a3 -> split once, on the first warmup call.
    gmm1_impl = {"mode": ""}
    weights = {"w1": w1q, "w2": w2q}
    gmm2_scale = w2s
    gmm1_kwargs = {
        "a5": dict(
            dequant_mode=0,
            dequant_dtype=torch.float32,
            quant_mode=0,
            quant_dtype=torch.int8 if quant == "int8" else torch.float8_e4m3fn,
        ),
        "a3": dict(dequant_mode=0),
    }

    def to_nz(t):
        """int8 grouped matmul needs FRACTAL_NZ weights on A3 (A8W8 ND -> EZ1001)."""
        return torch_npu.npu_format_cast(t.contiguous(), 29)

    def gmm1_fused(data, xscale, form):
        return torch_npu.npu_grouped_matmul_swiglu_quant_v2(
            data, [weights["w1"]], [w1s], xscale, st["gl"], group_list_type=1, **gmm1_kwargs[form]
        )

    def gmm1_split(data, xscale):
        h = torch_npu.npu_grouped_matmul(
            x=[data],
            weight=[weights["w1"]],
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=st["gl"],
            output_dtype=torch.int32,
        )[0]
        return torch_npu.npu_dequant_swiglu_quant(
            x=h,
            weight_scale=w1s.to(torch.float32),
            activation_scale=xscale,
            bias=None,
            quant_scale=None,
            quant_offset=None,
            group_index=st["gl"],
            activate_left=True,
            quant_mode=1,
        )

    def apply_int8_layout():
        """A8W8 layout: NZ weights, and GMM2's per-channel scale rides the output dtype.

        Both are aclnn parameter requirements of the WeightNz grouped-matmul path
        (ND weight -> "format ... got [NCL]", float32 scale with a bf16 output ->
        "data types of [scale, y] ..."), not perf knobs.
        """
        nonlocal gmm2_scale
        for name in ("w1", "w2"):
            weights[name] = to_nz(weights[name])
        gmm2_scale = w2s.to(X_DTYPE)

    def select_gmm1_impl(data, xscale):
        """Resolve the GMM1 form on the first warmup call; never in the timed loop."""
        if quant == "int8":
            apply_int8_layout()
        forced = os.environ.get("ZBAL_STAGED_GMM1", "auto").strip().lower() or "auto"
        if forced == "split" and quant != "int8":
            raise SystemExit("ZBAL_STAGED_GMM1=split is the int8 recipe; fp8 arms need the fused op")
        forms = {"a5": ["a5"], "a3": ["a3"], "split": ["split"]}.get(forced, ["a5", "a3", "split"])
        rejected = None
        for form in forms:
            if form == "split":
                break
            try:
                gmm1_fused(data, xscale, form)
                torch.npu.synchronize()
                gmm1_impl["mode"] = form
                logging.info(f"[staged] gmm1 impl=fused({form})")
                return
            except (RuntimeError, TypeError) as exc:
                if forced != "auto":
                    raise
                rejected = exc
                logging.warning(f"[staged] fused GMM1+SwiGLU form '{form}' rejected: {_one_line(exc, limit=600)}")
        if quant != "int8":
            raise rejected if rejected is not None else RuntimeError("no fused GMM1 form available")
        gmm1_impl["mode"] = "split"
        logging.info("[staged] gmm1 impl=split (int8 GMM1 in NZ + npu_dequant_swiglu_quant)")

    def step_gmm1_swiglu():
        data, xscale = st["recv"]
        st["gl"] = torch.tensor(st["counts"], dtype=torch.int64, device="npu")
        if not gmm1_impl["mode"]:
            select_gmm1_impl(data, xscale)
        if gmm1_impl["mode"] == "split":
            st["a2"], st["a2s"] = gmm1_split(data, xscale)
        else:
            st["a2"], st["a2s"] = gmm1_fused(data, xscale, gmm1_impl["mode"])
        dbg("gmm1_swiglu")

    def step_gmm2():
        st["y2"] = torch_npu.npu_grouped_matmul(
            x=[st["a2"]],
            weight=[weights["w2"]],
            scale=[gmm2_scale],
            per_token_scale=[st["a2s"]],
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=st["gl"],
            output_dtype=X_DTYPE,
        )[0]
        dbg("gmm2")

    def step_combine():
        st["out"] = buf.combine(x=st["y2"], handle=st["handle"])[0]
        for k in ("y2", "a2", "a2s"):
            st.pop(k, None)
        dbg("combine")
        dbg_first["pending"] = False

    steps = [step_dispatch, step_gmm1_swiglu, step_gmm2, step_combine]

    # Warmup builds the op tiling caches; the workspace baseline is taken after
    # dropping its intermediates so only one call's footprint is counted.
    for _ in range(args.num_warmups):
        for step in steps:
            step()
    torch.npu.synchronize()
    st.clear()
    torch.npu.empty_cache()
    base_alloc = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()

    avg_stage, totals = _run_staged_pipeline(steps, args.num_iters)
    torch.npu.synchronize()
    ws_peak = torch.npu.max_memory_allocated() - base_alloc

    recv_data, recv_scale = st["recv"]
    rows = recv_data.shape[0]
    # Widest explicit chain footprint: the fused GMM1+SwiGLU output (quantized)
    # and the combined output can be live together with the dispatch output.
    ws_chain = (
        recv_data.numel() * recv_data.element_size()
        + recv_scale.numel() * recv_scale.element_size()
        + rows * (ffn // 2)
        + rows * 4
        + st["out"].numel() * st["out"].element_size()
    )
    finite = int(torch.isfinite(st["out"].float()).all().item())

    stats = {
        "rank": rank,
        "rows": int(rows),
        "stage_us": avg_stage,
        "iters_us": totals,
        "ws_peak": int(ws_peak),
        "ws_chain": int(ws_chain),
    }
    gathered = [None] * num_ranks
    dist.all_gather_object(gathered, stats)
    if rank == 0:
        stage_max = [max(p["stage_us"][i] for p in gathered) for i in range(len(STAGED_STAGES))]
        summary = " ".join(f"{name}_max_us={v:.1f}" for name, v in zip(STAGED_STAGES, stage_max))
        print(
            f"STAGED backend=deep-ep-staged quant={quant} routing={args.perf_routing or 'rand'} "
            f"tb={bs} rows_max={max(p['rows'] for p in gathered)} {summary} "
            f"sum_us={sum(stage_max):.1f} ws_peak_gib={max(p['ws_peak'] for p in gathered) / 2**30:.2f} "
            f"ws_chain_gib={max(p['ws_chain'] for p in gathered) / 2**30:.2f} finite={finite}",
            file=sys.stdout,
            flush=True,
        )
        result = aggregate_cross_rank([p["iters_us"] for p in gathered], args.num_iters)
        print(
            f"RESULT backend=deep-ep-staged-{quant} max_us={result['max']:.1f} avg_us={result['avg']:.1f} "
            f"routing={args.perf_routing or 'rand'}",
            file=sys.stdout,
            flush=True,
        )
    dist.barrier()


# ---------------------------------------------------------------------------
# SGLang ascend_ops baseline: AllGather + local grouped matmul + ReduceScatter
# Mirrors sglang/srt/layers/moe/token_dispatcher/ascend_ops.py (_dispatch_allgather,
# _pre_permute_allgather, _combine_allgather) plus moe_runner/ascend.py: activations are
# quantized BEFORE the gather, the gather carries the fp8 payload and its per-token scale,
# routing permutes that payload for the local expert range, gmm1/gmm2 run the local
# experts, unpermute applies the top-k weights, and combine reduce-scatters back to the
# shard. One build-forced deviation: MoeInitRoutingV3 only permutes a 3-D (mx block)
# scale, so the 1-D per-token scale is re-gathered by row_idx instead of riding the op.
# ---------------------------------------------------------------------------
AG_STAGES = ["dispatch", "pre_permute", "gmm1_swiglu", "gmm2", "unpermute", "reduce_scatter"]

# ATen ScalarType of torch.float8_e4m3fn; npu_moe_init_routing_v2 takes an int x_dtype.
ATEN_FP8_E4M3 = 24


def _pertoken_fp8(x):
    """Per-token e4m3 quant with the per-token fp32 scale the grouped matmul consumes."""
    amax = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = (amax / 448.0).to(torch.float32)
    return (x.float() / scale).to(torch.float8_e4m3fn), scale.squeeze(1)


def _allgather_row_sizes(local_rows, group, device):
    """sglang _resolve_allgather_row_sizes: the dispatcher exchanges per-rank row counts."""
    local = torch.tensor([local_rows], dtype=torch.int64, device=device)
    gathered = torch.empty((dist.get_world_size(group),), dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(gathered, local, group=group)
    return [int(v) for v in gathered.tolist()]


def _gather_rows(t, rows, group, pad_shape):
    """sglang _dispatch_allgather's pad-to-max_rows + all_gather_into_tensor + cat-back."""
    max_rows = max(rows)
    equal = min(rows) == max_rows
    if equal:
        padded = t.contiguous()
    else:
        padded = t.new_zeros((max_rows, *pad_shape))
        padded[: t.shape[0]].copy_(t)
    out = t.new_empty((len(rows) * max_rows, *pad_shape))
    dist.all_gather_into_tensor(out, padded, group=group)
    if equal:
        return out
    return torch.cat([out[r * max_rows : r * max_rows + n] for r, n in enumerate(rows)], dim=0)


def run_sglang_ag_rs(local_rank, num_local_ranks, args):
    """Mirror sglang's ascend_ops allgather arm: gather the quantized global batch, run the
    local experts of every token, unpermute the weighted sum, then reduce-scatter the partial
    contributions back to the owning rank's shard."""
    global X_DTYPE
    rank, num_ranks = _dist_ids(local_rank, num_local_ranks)
    X_DTYPE = torch.float16 if args.x_fp16 else torch.bfloat16
    if args.w1_fp8 != "e4m3":
        raise SystemExit("sglang-ag-rs mirrors the pertoken fp8 arm; pass --w1-fp8 e4m3")
    if args.mode != "prefill":
        raise SystemExit("sglang-ag-rs is the prefill communication pattern")
    bs, h, ffn, ne, tk = args.num_tokens, args.hidden, args.ffn_dim, args.num_experts, args.num_topk
    ne_local = ne // num_ranks
    first_expert = rank * ne_local
    last_expert = first_expert + ne_local
    install_hang_watchdog()
    _, _, group = init_dist(local_rank, num_local_ranks, "hccl")
    x, eid, esc = _staged_inputs(rank, args, bs, h, ne, tk, num_ranks)
    w1q, w1s, w2q, w2s = _staged_weights(rank, args, bs, h, ne, tk, num_ranks)
    dist.barrier()

    st = {}

    def step_dispatch():
        # sglang quantizes before the gather so the wire carries fp8, not bf16.
        xq, xs = _pertoken_fp8(x)
        rows = _allgather_row_sizes(bs, group, xq.device)
        st["rows"] = rows
        st["xg"] = _gather_rows(xq, rows, group, (h,))
        st["xsg"] = _gather_rows(xs, rows, group, ())
        st["eg"] = _gather_rows(eid.to(torch.int32), rows, group, (tk,))
        st["sg"] = _gather_rows(esc, rows, group, (tk,))

    def step_pre_permute():
        is_local = (st["eg"] >= first_expert) & (st["eg"] < last_expert)
        st["w_local"] = st["sg"].masked_fill(~is_local, 0)
        # MoeInitRoutingV3 refuses a 1-D per-token scale (it wants the 3-D mx block
        # form), so the payload is permuted alone and the scale is gathered by the
        # same source-token index afterwards.
        st["xp"], st["row_idx"], counts, _ = torch.ops.npu.npu_moe_init_routing_v2(
            st["xg"],
            st["eg"],
            expert_num=ne,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            row_idx_type=0,
            active_expert_range=[first_expert, last_expert],
            quant_mode=-1,
            x_dtype=ATEN_FP8_E4M3,
        )
        st["xps"] = st["xsg"][st["row_idx"].to(torch.int64)]
        # The permuted payload keeps capacity for every route; only the counted local
        # rows are computed. Some builds report counts over the global expert axis.
        counts = counts.to(torch.int64)
        if counts.numel() == ne:
            counts = counts[first_expert:last_expert].contiguous()
        st["gc"] = counts
        # sglang's fused-gmm1 wrapper hands this op a cumulative list (group_list_type 0).
        st["gl"] = counts.cumsum(0)

    def step_gmm1_swiglu():
        st["a2"], st["a2s"] = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
            st["xp"],
            [w1q],
            [w1s],
            st["xps"],
            st["gl"],
            dequant_mode=0,
            dequant_dtype=torch.float32,
            quant_mode=0,
            quant_dtype=torch.float8_e4m3fn,
        )

    def step_gmm2():
        st["y2"] = torch_npu.npu_grouped_matmul(
            x=[st["a2"]],
            weight=[w2q],
            scale=[w2s],
            per_token_scale=[st["a2s"]],
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=st["gc"],
            output_dtype=X_DTYPE,
        )[0]

    def step_unpermute():
        st["contrib"] = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=st["y2"], sorted_indices=st["row_idx"], probs=st["w_local"]
        )

    def step_reduce_scatter():
        rows = st["rows"]
        max_rows = max(rows)
        contrib = st["contrib"]
        if min(rows) == max_rows:
            padded = contrib
        else:
            padded = contrib.new_zeros((len(rows) * max_rows, h))
            offset = 0
            for r, n in enumerate(rows):
                padded[r * max_rows : r * max_rows + n].copy_(contrib[offset : offset + n])
                offset += n
        out = contrib.new_empty((max_rows, h))
        dist.reduce_scatter_tensor(out, padded.contiguous(), group=group)
        st["out"] = out[: rows[rank]]

    steps = [step_dispatch, step_pre_permute, step_gmm1_swiglu, step_gmm2, step_unpermute, step_reduce_scatter]
    for _ in range(args.num_warmups):
        for step in steps:
            step()
    torch.npu.synchronize()
    st.clear()
    torch.npu.empty_cache()
    base_alloc = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    avg_stage, totals = _run_staged_pipeline(steps, args.num_iters)
    torch.npu.synchronize()
    ws_peak = torch.npu.max_memory_allocated() - base_alloc
    stats = {
        "rank": rank,
        "rows": int(st["xp"].shape[0]),
        "stage_us": avg_stage,
        "iters_us": totals,
        "ws_peak": int(ws_peak),
    }
    gathered = [None] * num_ranks
    dist.all_gather_object(gathered, stats)
    if rank == 0:
        stage_max = [max(p["stage_us"][i] for p in gathered) for i in range(len(AG_STAGES))]
        summary = " ".join(f"{name}_max_us={v:.1f}" for name, v in zip(AG_STAGES, stage_max))
        print(
            f"AGRS backend=sglang-ag-rs quant=fp8 routing={args.perf_routing or 'rand'} "
            f"tb={bs} rows_max={max(p['rows'] for p in gathered)} {summary} "
            f"sum_us={sum(stage_max):.1f} "
            f"ws_peak_gib={max(p['ws_peak'] for p in gathered) / 2**30:.2f}",
            file=sys.stdout,
            flush=True,
        )
        result = aggregate_cross_rank([p["iters_us"] for p in gathered], args.num_iters)
        print(
            f"RESULT backend=sglang-ag-rs-fp8 max_us={result['max']:.1f} "
            f"avg_us={result['avg']:.1f} "
            f"routing={args.perf_routing or 'rand'}",
            file=sys.stdout,
            flush=True,
        )
    dist.barrier()


# ---------------------------------------------------------------------------
# Step 2: zbal backends
# ---------------------------------------------------------------------------
# v2's optional kwargs and compiled binaries differ per SoC/build. Facts learned the hard way:
#   * dequant_dtype must always be passed (its default is a Byte sentinel that fails validation);
#   * weight must be 3-D [groups, K, N], and weight_scale a 2-D [groups, N] block;
#   * the fused int8 kernel is not built for every layout ("Cannot find binary for op
#     GroupedMatmulSwigluQuantV2"), while the ND variant at least clears parameter checks.
# So walk form x weight-layout once, ending in the split recipe run_deep_ep_staged falls back to.
_SHARED_GMM1_FORMS = (
    ("kw_dequant", dict(dequant_mode=0, dequant_dtype=torch.float32)),
    ("kw_a5", dict(dequant_mode=0, dequant_dtype=torch.float32, quant_mode=0, quant_dtype=torch.int8)),
    ("kw_a3", dict(dequant_mode=0)),
)
_shared_gmm1_pick = {"idx": 0, "done": False, "impls": None}


def _shared_gmm1_attempts(forced):
    if forced == "split":
        return [("split", None, True)]
    attempts = []
    for name, form in _SHARED_GMM1_FORMS:
        # nz pins the fused op to the zN payload the DFC kernel itself consumes, so the
        # operator never has to turn ND into NZ on every call; auto probes ND first.
        if forced != "nz":
            attempts.append((f"{name}/nd", form, False))
        attempts.append((f"{name}/nz", form, True))
    if forced != "fused":
        attempts.append(("split", None, True))
    return attempts


def _shared_gmm1_run(x_i8, layout, x_scale, group_list, form, use_nz):
    if form is not None:
        return torch_npu.npu_grouped_matmul_swiglu_quant_v2(
            x=x_i8,
            weight=[layout["w1_nz"] if use_nz else layout["w1_nd"]],
            weight_scale=[layout["s1"].reshape(1, -1)],
            x_scale=x_scale,
            group_list_type=1,
            group_list=group_list,
            **form,
        )
    # split: int8 GMM1 (NZ weights) + npu_dequant_swiglu_quant, same as the staged fallback.
    h = torch_npu.npu_grouped_matmul(
        x=[x_i8],
        weight=[layout["w1_nz"]],
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=group_list,
        output_dtype=torch.int32,
    )[0]
    # Same per-group 2-D scale layout staged uses; group_index is rejected with a 1-D scale.
    return torch_npu.npu_dequant_swiglu_quant(
        x=h,
        weight_scale=layout["s1"].reshape(1, -1),
        activation_scale=x_scale,
        bias=None,
        quant_scale=None,
        quant_offset=None,
        group_index=group_list,
        activate_left=True,
        quant_mode=1,
    )


def _shared_gmm1_swiglu(x_i8, layout, x_scale, group_list):
    """GMM1 + SwiGLU + per-token INT8 quant; resolves the working impl on the first call."""
    pick = _shared_gmm1_pick
    if pick["done"]:
        _, form, use_nz = pick["impls"][pick["idx"]]
        return _shared_gmm1_run(x_i8, layout, x_scale, group_list, form, use_nz)
    if pick["impls"] is None:
        # ZBAL_SHARED_GMM1=split|fused|nz|auto (split/fused/nz pin one recipe; auto probes).
        forced = os.environ.get("ZBAL_SHARED_GMM1", "auto").strip().lower() or "auto"
        pick["impls"] = _shared_gmm1_attempts(forced)
    # One-shot snapshot: aclnn parameter errors (EZ00xx/161002) always name one of these.
    logging.info(
        f"[shared] gmm1 probe x={x_i8.dtype}{tuple(x_i8.shape)} "
        f"x_scale={x_scale.dtype}{tuple(x_scale.shape)} "
        f"w1_nz={layout['w1_nz'].dtype}{tuple(layout['w1_nz'].shape)} "
        f"s1={layout['s1'].dtype}{tuple(layout['s1'].shape)} "
        f"group_list={group_list.dtype}{tuple(group_list.shape)}"
    )
    last = None
    while pick["idx"] < len(pick["impls"]):
        name, form, use_nz = pick["impls"][pick["idx"]]
        try:
            out = _shared_gmm1_run(x_i8, layout, x_scale, group_list, form, use_nz)
        except (RuntimeError, TypeError) as exc:
            # Keep the aclnn tail: it names the offending parameter or the missing kernel.
            logging.warning(f"[shared] gmm1 impl '{name}' rejected: {' '.join(str(exc).split())[:1000]}")
            last = exc
            pick["idx"] += 1
            continue
        logging.info(f"[shared] gmm1 impl={name}")
        pick["done"] = True
        return out
    raise last


def _unpack_int64_scale(packed):
    """zbal/DFC ABI carries each float32 scale as an int64 bit-cast; ops want float32 back."""
    return packed.to(torch.int32).view(torch.float32).contiguous()


_SHARED_LAYOUT_CACHE = {}


def _shared_layout(w1, s1, w2, s2, out_dtype):
    """Per-call ABI conversion, cached by tensor identity so the timed loop stays clean.

    Both are aclnn parameter rules rather than perf knobs: weights must be 3-D [1, K, N]
    (a plain 2-D ND weight trips EZ1001 "weight[0] dim num should be 3"), and the packed
    int64 scales must be real float32. NZ variants are built too, since which weight
    layout the fused kernel has a binary for depends on the SoC.
    """
    key = (w1.data_ptr(), s1.data_ptr(), w2.data_ptr(), s2.data_ptr(), out_dtype)
    hit = _SHARED_LAYOUT_CACHE.get(key)
    if hit is None:
        w1_3d = w1.unsqueeze(0).contiguous()
        w2_3d = w2.unsqueeze(0).contiguous()
        hit = {
            "w1_nd": w1_3d,
            "w1_nz": torch_npu.npu_format_cast(w1_3d, 29),
            "s1": _unpack_int64_scale(s1),
            "w2_nd": w2_3d,
            "w2_nz": torch_npu.npu_format_cast(w2_3d, 29),
            "s2": _unpack_int64_scale(s2).to(out_dtype),
        }
        _SHARED_LAYOUT_CACHE.clear()
        _SHARED_LAYOUT_CACHE[key] = hit
    return hit


def standalone_shared_expert(x, w1, s1, w2, s2):
    """sglang-style standalone shared expert: dense MLP over all local tokens.

    Mirrors the model-layer path the DFC kernel replaces: per-token INT8 quant
    (the same 127/amax recipe as the dispatch stage), one-group GMM1 + SwiGLU +
    INT8 quant, then GMM2 + per-token dequant. w1/w2 are local expert 0's plain
    ND weights, s1/s2 its int64-packed per-channel scales.
    """
    layout = _shared_layout(w1, s1, w2, s2, x.dtype)
    # dst_type must be explicit: some builds default npu_dynamic_quant to uint8.
    x_i8, x_scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
    if x_i8.dtype != torch.int8:
        # Same 8-bit payload, reinterpret in place: A8W8 grouped matmul only takes qint8.
        x_i8 = x_i8.view(torch.int8)
    x_scale = x_scale.reshape(-1).to(torch.float32)
    group_list = torch.tensor([x.shape[0]], dtype=torch.int64, device=x.device)
    hidden, hidden_scale = _shared_gmm1_swiglu(x_i8, layout, x_scale, group_list)
    # WeightNz grouped matmul wants a 2-D [groups, N] per-channel scale in the output dtype
    # (float32 scale with a bf16/fp16 output is rejected), same layout staged applies for int8.
    return torch.ops.npu.npu_grouped_matmul(
        x=[hidden],
        weight=[layout["w2_nz"]],
        scale=[layout["s2"].reshape(1, -1)],
        per_token_scale=[hidden_scale],
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=group_list,
        output_dtype=x.dtype,
    )[0]


def _shared_float_ref(x, w1, s1, w2, s2):
    """Float32 oracle for the shared MLP: INT8 quantization error excluded, layout errors exposed.

    Same math the fused epilogue states: y1 = (x @ W1) * s1, SwiGLU on the two halves of y1,
    y2 = (SwiGLU @ W2) * s2. Only used on the parity-failure path, never on the timed arms.
    """
    g2 = w1.shape[1] // 2
    y1 = (x.float() @ w1.float()) * s1
    hidden = torch.nn.functional.silu(y1[:, :g2]) * y1[:, g2:]
    return (hidden @ w2.float()) * s2


def shared_gmm1_name():
    """Resolved standalone GMM1 recipe ('kw_dequant/nz', 'split', ...); '-' before the probe."""
    pick = _shared_gmm1_pick
    if pick["done"] and pick["impls"]:
        return pick["impls"][pick["idx"]][0]
    return "-"


def _arm_us(fn, num_iters):
    """Mean device-timeline interval (µs) of one fn() call, barrier excluded.

    The per-iteration dist.barrier() sits outside the measured event pair, so it never
    enters the number while the ranks still start every iteration together. This is the
    same accounting deep-ep-staged uses per stage, and unlike a profiler pass it costs one
    forward sweep and cannot pick up msprof housekeeping (Computing / DAVID_EVENT_*).
    """
    evs = [[torch.npu.Event(enable_timing=True) for _ in range(2)] for _ in range(num_iters)]
    for ev in evs:
        dist.barrier()
        ev[0].record()
        fn()
        ev[1].record()
    torch.npu.synchronize()
    return sum(ev[0].elapsed_time(ev[1]) for ev in evs) * 1e3 / num_iters


def run_shared_compare(rank, num_ranks, args, buf, x, eid, esc, w1_nz, s1, w2_nz, s2, max_out, ne):
    """Time serial (shared MLP + DFC + add) against the fused shared-expert DFC.

    Both arms consume byte-identical x/routing/weights (local expert 0 doubles as
    the shared slab in each) and carry one dist.barrier() per iteration, recorded
    outside the timed event pair, so the delta is the fusion gain rather than a
    launch/topology difference.
    """
    h, ffn = args.hidden, args.ffn_dim
    # The op ABI stores zN-swizzled weight bytes, so the standalone arm must un-swizzle expert 0
    # back to the logical [K, N] matrix before handing it to aclnn grouped matmul; the fused arm
    # keeps the raw slab (the kernel reads zN directly).
    shared_w1 = _zn_unswizzle(w1_nz[0])
    shared_w2 = _zn_unswizzle(w2_nz[0])
    shared_kw = dict(shared_weight1=w1_nz[0], shared_scale1=s1[:ffn], shared_weight2=w2_nz[0], shared_scale2=s2[:h])

    def _dfc(extra):
        out = buf.dispatch_ffn_combine(
            x=x,
            topk_idx=eid,
            weight1=w1_nz,
            scale1=s1,
            weight2=w2_nz,
            scale2=s2,
            topk_weights=esc,
            max_output_size=max_out,
            num_experts=ne,
            quant_mode=6 if W4A8 else 1,
            mode=MODE,
            swiglu_limit=SWIGLU_LIMIT,
            **extra,
        )
        return out[0] if isinstance(out, tuple) else out

    def dfc_fn():
        return _dfc({})

    def shared_fn():
        return standalone_shared_expert(x, shared_w1, s1[:ffn], shared_w2, s2[:h])

    def serial_fn():
        shared_out = standalone_shared_expert(x, shared_w1, s1[:ffn], shared_w2, s2[:h])
        routed = _dfc({})
        routed.add_(shared_out)  # model-layer y = routed + shared, inside the timed step
        return routed

    def fused_fn():
        return _dfc(shared_kw)

    # Parity gate: a perf delta is meaningless if the two arms compute different math.
    # Clone every ref: dispatch_ffn_combine returns views into its resident workspace, so the
    # next arm would otherwise overwrite what the previous one handed back.
    dist.barrier()
    fused_cold = fused_fn().clone()
    serial_cold = serial_fn().clone()
    # Call-1 effect: a known failure class is the kernel's first launch reading a cold workspace, so
    # re-sample both arms warm and gate the verdict on the second pair; the cold pair stays as evidence.
    fused_ref = fused_fn().clone()
    serial_ref = serial_fn().clone()
    dfc_ref = dfc_fn().clone()
    torch.npu.synchronize()
    diff = calc_diff(fused_ref, serial_ref)
    diff_cold = calc_diff(fused_cold, serial_cold)
    print(f"SHAREDCMP_DIFF rank={rank} diff={diff:.3e} diff_cold={diff_cold:.3e}", file=sys.stdout, flush=True)
    # Known call-1 effect, tracked on every run: the first shared-enabled launch reads a cold shared
    # workspace, so it differs from the steady state; a plain launch (serial's own DFC) does not.
    print(
        f"SHAREDCMP_COLD rank={rank} "
        f"diff_fused_cold_vs_warm={calc_diff(fused_cold, fused_ref):.3e} "
        f"diff_serial_cold_vs_warm={calc_diff(serial_cold, serial_ref):.3e}",
        file=sys.stdout,
        flush=True,
    )
    if diff > 1e-2:
        # Isolate the divergence: the shared term of each arm (out - routed) against each other,
        # so a wrong shared slab is distinguishable from a routed arm that is not reproducible.
        share_f = fused_ref - dfc_ref
        share_s = serial_ref - dfc_ref
        print(
            f"SHAREDCMP_BREAKDOWN rank={rank} "
            f"diff_fused_vs_dfc={calc_diff(fused_ref, dfc_ref):.3e} "
            f"diff_serial_vs_dfc={calc_diff(serial_ref, dfc_ref):.3e} "
            f"diff_shared_term={calc_diff(share_f, share_s):.3e} "
            f"norm_shared_fused={share_f.float().norm():.2f} "
            f"norm_shared_serial={share_s.float().norm():.2f} "
            f"norm_dfc={dfc_ref.float().norm():.2f}",
            file=sys.stdout,
            flush=True,
        )
        # Which shared slab is the wrong one: the serial (aclnn) one or the fused (kernel) one.
        ref = _shared_float_ref(x, shared_w1, _unpack_int64_scale(s1)[:ffn], shared_w2, _unpack_int64_scale(s2)[:h])
        print(
            f"SHAREDCMP_TORCHREF rank={rank} "
            f"diff_shared_serial_vs_ref={calc_diff(share_s.float(), ref):.3e} "
            f"diff_shared_fused_vs_ref={calc_diff(share_f.float(), ref):.3e} "
            f"norm_ref={ref.norm():.2f}",
            file=sys.stdout,
            flush=True,
        )
        # Missing-vs-wrong: a zero row means the fused add never covered it, a garbage row means the
        # routed baseline differs between the two DFC calls (then out - routed is not the shared term).
        ref_row = ref.abs().sum(dim=1)
        got_row = share_f.float().abs().sum(dim=1)
        zero_rows = got_row < 0.05 * ref_row
        garbage_rows = (share_f.float() - ref).abs().sum(dim=1) > 0.5 * ref_row
        ref_col = ref.abs().sum(dim=0)
        zero_cols = share_f.float().abs().sum(dim=0) < 0.05 * ref_col
        zi, gi, ci = (m.nonzero().flatten() for m in (zero_rows, garbage_rows, zero_cols))
        print(
            f"SHAREDCMP_ROWGAP rank={rank} zero_rows={int(zero_rows.sum())}/{ref_row.numel()} "
            f"garbage_rows={int(garbage_rows.sum())} "
            f"zero_head={zi[:6].tolist()} zero_tail={zi[-6:].tolist()} "
            f"garbage_head={gi[:6].tolist()} zero_cols={int(zero_cols.sum())}/{ref_col.numel()} "
            f"col_head={ci[:6].tolist()} col_tail={ci[-6:].tolist()}",
            file=sys.stdout,
            flush=True,
        )
        # Determinism: identical inputs must give identical output. A nonzero repeat diff means the
        # fused shared path races (then out - routed is meaningless and the perf numbers are too).
        repeat_f = calc_diff(fused_ref, fused_fn().clone())
        repeat_d = calc_diff(dfc_ref, dfc_fn().clone())
        print(
            f"SHAREDCMP_REPEAT rank={rank} diff_fused_repeat={repeat_f:.3e} diff_dfc_repeat={repeat_d:.3e}",
            file=sys.stdout,
            flush=True,
        )

    arms = [("dfc", dfc_fn), ("serial", serial_fn), ("fused", fused_fn), ("shared", shared_fn)]
    stats = {}
    for name, fn in arms:
        for _ in range(args.num_warmups):
            fn()
        torch.npu.synchronize()
        # One event pair per iteration with the barrier outside it: the ranks still start
        # together, but the barrier never lands inside the measured interval.
        avg_us = _arm_us(fn, args.num_iters)
        gathered = [None] * num_ranks
        dist.all_gather_object(gathered, avg_us, group=_stats_gloo_group())
        stats[name] = max(gathered)
        print(
            f"SHAREDCMP_ARM rank={rank} arm={name} avg_us={stats[name]:.1f} metric=event_us",
            file=sys.stdout,
            flush=True,
        )

    dfc_avg = stats["dfc"]
    shared_avg = stats["shared"]
    fused_avg = stats["fused"]
    serial_avg = stats["serial"]
    gain_avg = 100.0 * (1.0 - fused_avg / serial_avg) if serial_avg > 0 else 0.0
    if rank == 0:
        print(
            f"RESULT_SHAREDCMP tokens={args.num_tokens} mode={args.mode} ep={num_ranks} "
            f"dfc_avg_us={dfc_avg:.1f} shared_avg_us={shared_avg:.1f} fused_avg_us={fused_avg:.1f} "
            f"serial_avg_us={serial_avg:.1f} gain_avg_pct={gain_avg:.2f} diff={diff:.3e} "
            f"metric=event_us shared_gmm1={shared_gmm1_name()}",
            file=sys.stdout,
            flush=True,
        )
    dist.barrier()


def run_cmp_zbal(local_rank, num_local_ranks, args):
    """Benchmark a single zbal backend in its own spawn process."""
    global W1_FP8_FMT, X_DTYPE, MODE, W4A8, SWIGLU_LIMIT
    rank, num_ranks = _dist_ids(local_rank, num_local_ranks)
    W4A8 = args.w4a8
    SWIGLU_LIMIT = args.swiglu_limit
    offload = args.w2_offload
    print(f"DFC_CONFIG rank={rank} w4a8={W4A8} swiglu_limit={SWIGLU_LIMIT} w2_offload={int(offload)}", flush=True)
    W1_FP8_FMT = "e4m3" if W4A8 else args.w1_fp8
    X_DTYPE = torch.float16 if args.x_fp16 else torch.bfloat16
    MODE = args.mode
    install_hang_watchdog()
    _t0 = time.time()
    ne, tk = args.num_experts, args.num_topk
    # The state-check sweep feeds one Buffer several shapes and the workspace is fixed at the
    # first allocation, so both the pool and the reserve are sized for the largest variant.
    ws_bs, ws_h, ws_ffn = _state_check_max_shape(args)
    # Pool sizing must precede init_dist (the window is eager-committed at bootstrap);
    # maxout is read from env so the reserved workspace and the pool agree on geometry.
    maxout_env = "ZBAL_EXACT_MAXOUT" if args.check_exact else "ZBAL_CMP_MAXOUT"
    maxout = int(os.environ.get(maxout_env, str(ws_bs * tk * num_ranks)))
    pool_ctx = _dfc_pool_ctx(local_rank, args, ws_bs, ws_h, ws_ffn, ne, tk, num_ranks, maxout, offload)
    print(
        f"POOLCFG rank={rank} ws={pool_ctx['ws_bytes']} weights={pool_ctx['weights_bytes']} "
        f"slack={pool_ctx['slack']} pool_bytes={pool_ctx['pool_bytes']}",
        file=sys.stdout,
        flush=True,
    )
    _, _, group = init_dist(local_rank, num_local_ranks, "zbal", pool_bytes=pool_ctx["pool_bytes"])
    from zbal import Buffer

    # Finish communicator initialization before per-rank CPU packing can delay bootstrap peers.
    buf = Buffer(group, num_nvl_bytes=0, num_rdma_bytes=0, low_latency_mode=False)
    dist.barrier()
    torch.npu.synchronize()
    _phase(rank, "init", _t0)
    if args.check_exact:
        return run_exact_check(rank, num_ranks, args, buf, pool_ctx, offload)
    return run_dfc_benchmark(rank, num_ranks, args, buf, pool_ctx, maxout, offload)


def run_dfc_benchmark(rank, num_ranks, args, buf, pool_ctx, maxout, offload):
    backend_name = "zbal-dfc"
    bs, h, ffn, ne, tk = args.num_tokens, args.hidden, args.ffn_dim, args.num_experts, args.num_topk
    # ZBAL_CMP_MAXOUT pins maxOutputSize so the balance-off arm runs on the same geometry.
    max_out = maxout
    tag = f"h{h}_f{ffn}_ep{num_ranks}_bs{bs}_e{ne}_k{tk}"
    logging.info(f"[rank {rank}] Config: {tag}  backend: {backend_name}")

    _t0 = time.time()
    x, eid, esc, w1_nz, s1, _, w2_nz, s2, _, _ = generate_data(
        rank, bs, h, ffn, ne, tk, num_ranks, w13_nz=args.w13_fp4_nz
    )
    if args.tail_expert:
        eid.fill_(ne - 1)
    if args.zero_input:
        x.zero_()
    _phase(rank, "gendata", _t0)
    if args.perf_routing is not None:
        # Same generators (and seeds) across runs: the on/off arms of a
        # balance comparison see byte-identical routing.
        eid = _balance_routing(args.perf_routing, rank, bs, tk, ne, ne // num_ranks)
        logging.info(f"[rank {rank}] perf-routing override: {args.perf_routing}")
        logging.info(
            f"[rank {rank}] ROUTEHASH ctx=perf pat={args.perf_routing} rank={rank} "
            f"bytesum={hash_tensor(eid)} elemsum={int(eid.to(torch.int64).sum().item())}"
        )
        _routing_stat_line(f"perf-{args.perf_routing}", rank, eid, ne)
        if args.perf_routing == "skew" and bs * tk >= 4096:
            # Confirm the constructed topk lands in the requested skew bands before the launch
            # (skipped for tiny smoke shapes, where the sampled ratios are pure noise).
            _skew_stat(rank, bs, tk, ne, ne // num_ranks)
    if CMP_DEBUG:
        logging.info(f"[rank {rank}] generate_data done")
    if backend_name == "zbal-dfc":
        # Allocate the resident workspace up front: the pool was sized for it, so a bad
        # estimate fails fast here instead of at the first launch.
        buf.malloc_dfc_workspace(pool_ctx["ws_bytes"])
        logging.info(
            f"[rank {rank}] dfc resident workspace allocated "
            f"{pool_ctx['ws_bytes']} bytes, capacity={buf.dfc_workspace_bytes}"
        )
        report_pool_stats(rank, "perf-weights", _pool_resident_bytes(buf.dfc_workspace_bytes, w1_nz, s1, w2_nz, s2))
        if BALANCE_ON:
            logging.info(f"[rank {rank}] expert balance ON")
        if offload:
            buf.prepare_host_w2(w2_nz, s2)
        n_calls = 0

        def fn():
            nonlocal n_calls
            dist.barrier()
            if CMP_DEBUG and n_calls < 2:
                logging.info(f"[rank {rank}] {backend_name} call {n_calls}: barrier ok")
            # Shared expert: local expert 0 doubles as the shared slab.
            shared_kw = (
                dict(shared_weight1=w1_nz[0], shared_scale1=s1[:ffn], shared_weight2=w2_nz[0], shared_scale2=s2[:h])
                if args.shared_expert
                else {}
            )
            out = buf.dispatch_ffn_combine(
                x=x,
                topk_idx=eid,
                weight1=w1_nz,
                scale1=s1,
                weight2=w2_nz,
                scale2=s2,
                topk_weights=esc,
                max_output_size=max_out,
                num_experts=ne,
                quant_mode=6 if W4A8 else 1,
                mode=MODE,
                swiglu_limit=SWIGLU_LIMIT,
                **shared_kw,
            )
            if CMP_DEBUG and n_calls < 2:
                logging.info(f"[rank {rank}] {backend_name} call {n_calls}: host call returned")
                torch.npu.synchronize()
                logging.info(f"[rank {rank}] {backend_name} call {n_calls}: device synced")
            n_calls += 1
            return out

        # Kernel entries are Dfc<Quant><Dtype><Prefill|Decode> since the entry rename; match by the common
        # prefix (override with ZBAL_CMP_KERNEL_PREFIX if a future rename changes it).
        kernel_name = os.environ.get("ZBAL_CMP_KERNEL_PREFIX", "Dfc")
    else:
        raise SystemExit(f"unknown zbal backend: {backend_name}")

    if args.perf_compare_shared:
        run_shared_compare(rank, num_ranks, args, buf, x, eid, esc, w1_nz, s1, w2_nz, s2, max_out, ne)
        return

    if CMP_DEBUG:
        logging.info(f"[rank {rank}] Buffer created, entering kineto_stats")

    if args.check_hash:
        output_hash_probe(rank, backend_name, fn)
        _finish_dfc_run(buf, offload)
        return

    if args.check_precision:
        if args.check_device_reference:
            reference_cast_check(rank, x.device)
        # All num_ranks spawned processes run the reference at once; the A3 host
        # reference under torch's default all-core intraop team oversubscribes
        # the host ~num_ranks-fold and the ranks serialize each other. Split
        # the cores evenly instead.
        torch.set_num_threads(max(1, (os.cpu_count() or 8) // num_ranks))
        # Steady-state measurement (warmup discarded, matching perf methodology):
        # call-1-only failures are a known bug class (kernel reading its own
        # uninitialized workspace); ZBAL_CMP_FIRST_CALL=1 captures the first call.
        # The counts ground truth must come from the routing the op consumed: the DeepEP/zbal pool reuses
        # device buffers around the call, so reading topk_idx back afterwards can observe zeroed/stale storage.
        eid_truth = eid.clone()
        torch.npu.synchronize()
        if os.environ.get("ZBAL_CMP_FIRST_CALL", "") != "1":
            fn()
            torch.npu.synchronize()
        _t0 = time.time()
        out = fn()
        torch.npu.synchronize()
        _phase(rank, "op", _t0)
        out_t = out[0] if isinstance(out, tuple) else out
        # The packed weights (~2 GiB at h7168) are dead once the output is synced;
        # drop them (and the closure holding them) before the reference builds its
        # own banks - 8x ~17 GiB banks plus transients exceed the ~20 GiB quota.
        del fn
        del w1_nz, s1, w2_nz, s2
        torch.npu.empty_cache()
        _t0 = time.time()
        # Stage each owner's regenerated weights straight to the host when the reference
        # runs there: holding all ranks' banks on the device costs 8x ~1.4 GiB per process
        # and the reference would pay that copy again through _ref_stage_bank.
        ref_cpu = reference_on_cpu()
        bank = {}
        for q in range(num_ranks):
            w = regenerate_weights(q, bs, args.hidden, ffn, ne, tk, num_ranks)
            bank[q] = tuple(t.cpu() for t in w) if ref_cpu else w
        _phase(rank, "bank", _t0)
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
        # Legacy FP8 attribution needs every pair; W4A8 only consumes them for an explicit pair dump.
        want_pairs = (W1_FP8_FMT is not None and not W4A8) or os.environ.get("ZBAL_CMP_PAIRS") is not None
        _t0 = time.time()
        # Shared expert reference weights: the op consumes expert 0 of this rank, i.e. the same values
        # bank[rank][*][0] carries (quantization error is inside the rtol budget). fp8 folds the
        # per-channel scale here and lets the reference apply the MX round-trip.
        shared_bank = None
        if args.shared_expert:
            if W4A8:
                raise SystemExit("--shared-expert has no W4A8 leg; drop --w4a8")
            wb = bank[rank]
            shared_bank = (wb[0][0], wb[1][0], wb[2][0], wb[3][0])
        ref = reference_dispatch_ffn(
            x,
            eid,
            esc,
            bank,
            num_ranks,
            ne // num_ranks,
            fp8_fmt=W1_FP8_FMT,
            fp8_w1_bank=fp8_w1_bank,
            x_mx=x_mx,
            fp8_w2_bank=fp8_w2_bank,
            return_pairs=want_pairs,
            rank=rank,
            dtype_aligned=args.check_device_reference,
            shared_bank=shared_bank,
        )
        _phase(rank, "ref", _t0)
        if args.check_device_reference:
            ref, contribs, aligned = ref
            dtype_reference_report(rank, out_t, ref, aligned)
        elif want_pairs:
            ref, contribs = ref
        _t0 = time.time()
        precision_ok = precision_report(rank, out_t, ref, args.precision_rtol, eid=eid, nle=ne // num_ranks)
        _phase(rank, "report", _t0)
        if os.environ.get("ZBAL_CMP_PAIRS") is not None and contribs is not None:
            # Split the reference into "own-expert contributions only" vs the rest.
            # If a failing rank matches the own-only sum, the remote ranks' combine
            # writes never reached its buffer (a cross-rank write/visibility fault,
            # not a compute fault).
            nle_ = max(ne // num_ranks, 1)
            eid_flat = eid.long().view(-1)
            own = (eid_flat // nle_) == rank
            tok_all = torch.arange(out_t.shape[0], device=contribs.device).repeat_interleave(eid.shape[1])
            ref_local = torch.zeros_like(ref)
            ref_local.index_add_(0, tok_all[own], contribs[own].to(ref.dtype))
            out_f = out_t.to(torch.float32)
            row_amp = ref.abs().amax(dim=1, keepdim=True).clamp_min(1e-3)
            # NaN/inf must not poison the metric: zero them (they then read as a
            # full-row error), exactly like precision_report.
            out_c = torch.where(torch.isfinite(out_f), out_f, torch.zeros_like(out_f))
            bad_local = int((((out_c - ref_local).abs() / row_amp) > args.precision_rtol).sum().item())
            bad_full = int((((out_c - ref).abs() / row_amp) > args.precision_rtol).sum().item())
            nrow = int(row_amp.numel())
            print(
                f"LOCALONLY rank={rank} bad_localonly={bad_local} bad_full={bad_full} of={out_f.numel()} "
                f"own_pairs={int(own.sum().item())}/{int(own.numel())} rows={nrow}",
                file=sys.stdout,
                flush=True,
            )
        if W4A8:
            counts_ok = precision_counts_check(rank, out[1], eid_truth, ne, num_ranks)
            if not precision_ok or not counts_ok:
                raise AssertionError(f"W4A8 precision/counts failed on rank {rank}")
        else:
            try:
                if W1_FP8_FMT is not None:
                    dead_pair_attribution(rank, out_t, ref, contribs, eid, args.precision_rtol)
                precision_counts_check(rank, out[1], eid_truth, ne, num_ranks)
            except Exception as exc:  # diagnostics must never crash an already-printed verdict
                print(f"POSTDIAG_SKIP rank={rank} {type(exc).__name__}: {_one_line(exc)}", file=sys.stdout, flush=True)
        _finish_dfc_run(buf, offload)
        return

    logging.info(f"[rank {rank}] Benchmarking {backend_name}...")
    result = kineto_stats(fn, kernel_name, args.num_warmups, args.num_iters, num_ranks, rank)

    if args.single_backend:
        if rank == 0:
            out_backend = (
                f"{backend_name}-w4a8"
                if W4A8
                else backend_name
                if W1_FP8_FMT is None
                else f"{backend_name}-fp8{W1_FP8_FMT}"
            )
            routing = args.perf_routing or "rand"
            bal = "on" if BALANCE_ON else "off"
            print(
                f"RESULT backend={out_backend} max_us={result['max']:.1f} avg_us={result['avg']:.1f} "
                f"routing={routing} balance={bal} w2_offload={int(offload)} step_p50_us={result['step_p50']:.1f}",
                file=sys.stdout,
            )
    else:
        out_path = os.environ.get(
            "ZBAL_" + backend_name.upper().replace("-", "_") + "_OUT",
            os.path.join(tempfile.gettempdir(), f"zbal_{backend_name}.json"),
        )
        if rank == 0:
            with open(out_path, "w") as f:
                json.dump({backend_name: result}, f)
            logging.info(f"[{backend_name}] stats saved to {out_path}")
    _finish_dfc_run(buf, offload)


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
    hdr = f"{'backend':12s} | {'max(us)':>10s} | {'avg(us)':>10s}"
    sep = "-" * len(hdr)
    print(f"\n=== {tag} ===\n{sep}\n{hdr}\n{sep}")
    for name in order:
        r = valid.get(name)
        if r:
            print(f"{name:12s} | {r['max']:10.1f} | {r['avg']:10.1f}")
    print(sep)

    if valid:
        base_key = "deep-ep" if "deep-ep" in valid else next(iter(valid))
        base = valid[base_key]["max"]
        print(f"\nRelative to {base_key} (kernel max):")
        for name in order:
            if name in valid:
                print(f"  {name:12s}: {valid[name]['max'] / base:.2f}x" if base > 0 else f"  {name:12s}: inf")

    # Per-rank breakdown
    base_pr = valid.get("deep-ep", {}).get("per_rank", {}) if "deep-ep" in valid else {}
    for name in order:
        r = valid.get(name)
        if r and "per_rank" in r:
            pr = r["per_rank"]
            maxs_desc = sorted([pr[rk]["max"] for rk in pr], reverse=True)
            maxs_s = ",".join(f"{v:.0f}" for v in maxs_desc)
            print(f"\n  {name} per-rank  max(us): [{maxs_s}]")
            if base_pr and name != "deep-ep":
                base_worst = max(base_pr[rk]["max"] for rk in base_pr)
                our_worst = max(pr[rk]["max"] for rk in pr)
                print(f"  {name} per-rank max/ deep-ep: {our_worst / base_worst:.2f}x")
    print()


# ---------------------------------------------------------------------------
# Entry point: each backend in its own spawn (fresh process per backend)
# ---------------------------------------------------------------------------
def _one_line(exc, limit=400):
    text = " ".join(str(exc).split())
    return text if len(text) <= limit else text[:limit] + "..."


def _report_rank_failure(rank, exc):
    """One-line failure report; the full stack is opt-in via ZBAL_CMP_DEBUG."""
    print(f"RANK_FAILED rank={rank} {type(exc).__name__}: {_one_line(exc)}", file=sys.stderr, flush=True)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    if os.environ.get("ZBAL_CMP_DEBUG", "") not in ("", "0"):
        traceback.print_exc()


def _guarded_body(rank, body):
    """Run one spawn worker; failures exit with one line instead of a traceback.

    Every verdict is printed before the post-verdict diagnostics, so an
    exception there used to end an already-decided run with a spawn stack.
    ZBAL_CMP_DEBUG=1 restores the full stack for kernel failures."""
    try:
        body()
    except SystemExit as exc:
        if exc.code in (None, 0):
            raise
        _report_rank_failure(rank, exc)
        os._exit(1)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # noqa: BLE001 - deliberate one-line exit report
        _report_rank_failure(rank, exc)
        os._exit(1)
    disarm_hang_watchdog()


def _spawn_workers(entry, args):
    """Spawn all ranks; a rank failure reports one line, not the spawn chain."""
    try:
        torch.multiprocessing.spawn(entry, args=(args.num_processes, args), nprocs=args.num_processes, join=True)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # noqa: BLE001 - deliberate compact exit report
        print(f"RUN_FAILED {type(exc).__name__}: {_one_line(exc)}", file=sys.stderr, flush=True)
        if os.environ.get("ZBAL_CMP_DEBUG", "") not in ("", "0"):
            traceback.print_exc()
        sys.exit(1)


def run_deep_ep_entry(local_rank, num_local_ranks, args):
    _disarm_balance_for_decode(args)
    _guarded_body(_dist_ids(local_rank, num_local_ranks)[0], lambda: run_deep_ep(local_rank, num_local_ranks, args))


def run_deep_ep_staged_entry(local_rank, num_local_ranks, args):
    _disarm_balance_for_decode(args)
    _guarded_body(
        _dist_ids(local_rank, num_local_ranks)[0], lambda: run_deep_ep_staged(local_rank, num_local_ranks, args)
    )


def run_sglang_ag_rs_entry(local_rank, num_local_ranks, args):
    _guarded_body(
        _dist_ids(local_rank, num_local_ranks)[0], lambda: run_sglang_ag_rs(local_rank, num_local_ranks, args)
    )


def run_zbal_dfc_entry(local_rank, num_local_ranks, args):
    _disarm_balance_for_decode(args)
    _guarded_body(_dist_ids(local_rank, num_local_ranks)[0], lambda: run_cmp_zbal(local_rank, num_local_ranks, args))
    # a3 teardown: one child intermittently dies AFTER all verdicts are printed
    # (SIGSEGV / glibc heap corruption in native destructors). Verdicts are
    # flushed, so skip the corrupt teardown via os._exit; the native heap bug
    # is a separate follow-up. ZBAL_CMP_SKIP_TEARDOWN=1 keeps the normal return
    # so communicator destroy runs (needed for ZBAL_PROF trace dumps).
    if os.environ.get("ZBAL_CMP_SKIP_TEARDOWN", "") in ("", "0"):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-backend dispatch_ffn_combine perf comparison")
    parser.add_argument(
        "-p", "--num-processes", type=int, default=4, help="ranks spawned per node; EP = num_nodes * num_processes"
    )
    parser.add_argument(
        "--num-nodes",
        type=int,
        default=1,
        help="machines in the job; node 0 hosts the bootstrap store and every "
        "node needs WORLD_SIZE=<nodes>, RANK=<node_rank>, MASTER_ADDR=<node0 ip>",
    )
    parser.add_argument("-t", "--num-tokens", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--ffn-dim", type=int, default=4096)
    parser.add_argument("-e", "--num-experts", type=int, default=256)
    parser.add_argument("-k", "--num-topk", type=int, default=8)
    parser.add_argument("-w", "--num-warmups", type=int, default=10)
    parser.add_argument("-i", "--num-iters", type=int, default=100)
    parser.add_argument(
        "--backend",
        choices=["deep-ep", "deep-ep-staged", "zbal-dfc", "sglang-ag-rs"],
        default="",
        help="run single backend only; deep-ep-staged is the staged "
        "DeepEP normal baseline (dispatch + fused GMM1/SwiGLU + "
        "GMM2 + combine, perf-only); sglang-ag-rs is the SGLang "
        "ascend_ops AllGather + local grouped matmul + "
        "ReduceScatter baseline (fp8 prefill only)",
    )
    parser.add_argument("--w2-offload", action="store_true", help="use the W2 host pool with zbal-dfc prefill")
    parser.add_argument(
        "--check-hash",
        action="store_true",
        help="skip perf run; print per-rank output hashes for base-vs-variant comparison",
    )
    parser.add_argument(
        "--w1-fp8",
        choices=["e4m3", "e5m2"],
        default=None,
        help="fp8 weights (zbal-dfc MXFP8): w1 and w2 are quantized to the chosen "
        "flavor (e4m3/e5m2) with per-32-block e8m0 scales; GMM1 and GMM2 both "
        "run the native fp8 path",
    )
    parser.add_argument("--w4a8", action="store_true", help="native E2M1 W1/W2 with E4M3 activations (A5 only)")
    parser.add_argument("--w13-fp4-nz", action="store_true", help="pack W13 for the experimental nZ prefill kernel")
    parser.add_argument(
        "--swiglu-limit", type=float, default=0.0, help="W4A8 gate upper/up symmetric clamp; 0 disables"
    )
    parser.add_argument("--self-check-fp4", action="store_true", help="run the CPU FP4 format checks and exit")
    parser.add_argument(
        "--check-device-reference",
        action="store_true",
        help="W4A8 precision diagnostics: installed cast bits and FP16 intermediate reference",
    )
    parser.add_argument(
        "--check-state",
        action="store_true",
        help="with --w4a8 --check-exact: same Buffer format/dtype/mode/shape/capacity switching",
    )
    parser.add_argument("--check-graph", action="store_true", help="capture and replay the W4A8 exact case five times")
    parser.add_argument("--tail-expert", action="store_true", help="precision case with only the last expert active")
    parser.add_argument("--zero-input", action="store_true", help="precision case with zero activation blocks")
    parser.add_argument(
        "--x-fp16",
        action="store_true",
        help="run the whole chain with fp16 x (zbal-dfc): dispatch quant "
        "reads fp16, combine output is fp16 — the contract's other input dtype besides bf16",
    )
    parser.add_argument(
        "--mode",
        choices=["prefill", "decode"],
        default="prefill",
        help="scenario mode (zbal-dfc only): picks the ScenarioPolicy TU at launch; "
        "fp8 decode rides the FKL decode TUs (mx dispatch keeps the prefill MX stage)",
    )
    parser.add_argument(
        "--check-precision",
        action="store_true",
        help="skip perf run; element-wise compare one op output against a pure-torch fp32 reference",
    )
    parser.add_argument(
        "--check-exact",
        action="store_true",
        help="skip perf run; special-tensor closed-form check at ZERO tolerance (complements "
        "--check-precision: hand-predictable outputs, mismatch decodes to (expert, A-row); "
        "fails with a nonzero exit code, so it can gate CI/RC directly). Honors --perf-routing "
        "(deterministic skew routing; counts/maxOutputSize derive from the same generators) "
        "and --exact-family",
    )
    parser.add_argument(
        "--shared-expert",
        action="store_true",
        help="enable the fused shared expert (--check-exact/--check-precision): feeds the four "
        "shared tensors from local expert 0 and adds its one-per-token term to the reference; "
        "works on prefill and decode (int8 on A3 and A5, MX fp8 with --w1-fp8 on A5)",
    )
    parser.add_argument(
        "--perf-compare-shared",
        action="store_true",
        help="perf-only (zbal-dfc INT8): time standalone shared-expert MLP + DFC + add (serial) "
        "against the fused shared-expert DFC on identical inputs; prints SHAREDCMP_* lines and "
        "a RESULT_SHAREDCMP summary with the fusion gain. Timings are device-timeline "
        "event intervals with the per-step barrier outside the measured pair",
    )
    parser.add_argument(
        "--exact-family",
        choices=["base", "mixed", "sat"],
        default="base",
        help="--check-exact value-table family: base = the certified round-robin table; "
        "mixed = zero rows (dispatch-quant zero-amax path) + alternating-sign w2 diagonal "
        "(negative gmC2/combine half-axis) + per-slot {0.25,0.5,1} topk weights; "
        "sat = fp8-only second one-hot at amp/2 in the same MX block (block amax picked "
        "from a neighbor, payload strictly below format max)",
    )
    parser.add_argument(
        "--perf-routing",
        choices=["random", "skew"],
        default=None,
        help="override the perf-mode routing table: random = iid uniform experts; skew = "
        "hot-expert worst case (hottest rank = --skew-rank-ratio x the average rank total, "
        "one hot expert per rank block at --skew-expert-min..max x the all-expert average)",
    )
    parser.add_argument(
        "--skew-rank-ratio",
        type=float,
        default=None,
        help="skew: target max/average of the per-rank owned token totals "
        "(spec band 1.3-1.8, default 1.5); also settable via ZBAL_SKEW_RANK_RATIO",
    )
    parser.add_argument(
        "--skew-expert-min",
        type=float,
        default=None,
        help="skew: multiple of the all-expert average given to the coldest rank's "
        "hot expert (default 10; spec band 10-15); the hottest rank gets --skew-expert-max",
    )
    parser.add_argument(
        "--skew-expert-max",
        type=float,
        default=None,
        help="skew: multiple of the all-expert average given to the hottest rank's "
        "hot expert (default 15); also settable via ZBAL_SKEW_EXPERT_MAX",
    )
    parser.add_argument(
        "--skew-stats",
        action="store_true",
        help="build the skew routing on CPU for every rank, print SKEWSTAT (rank ratio, "
        "largest-expert ratio, per-rank hot ratios) and the PASS/FAIL verdict against the "
        "spec bands, then exit - no device needed",
    )
    parser.add_argument(
        "--precision-rtol",
        type=float,
        default=5e-2,
        help="row-relative error threshold for --check-precision (default 5e-2: INT8 chain "
        "noise reaches ~4e-2 at the extreme tail of 200K+ elements; real damage is O(1))",
    )
    parser.add_argument(
        "--uniform-routing",
        action="store_true",
        help="round-robin expert ids so every expert gets exactly bs*topk/num_experts rows; "
        "pins per-expert M on the 16-row fractal boundary for tail-bug hunting",
    )
    args = parser.parse_args()
    # skew knobs: env is the spawn-safe carrier (workers re-import this module), and the
    # module globals are refreshed here so --skew-stats and in-process generation see the
    # CLI values too.
    if args.skew_rank_ratio is not None:
        os.environ["ZBAL_SKEW_RANK_RATIO"] = str(args.skew_rank_ratio)
    if args.skew_expert_min is not None:
        os.environ["ZBAL_SKEW_EXPERT_MIN"] = str(args.skew_expert_min)
    if args.skew_expert_max is not None:
        os.environ["ZBAL_SKEW_EXPERT_MAX"] = str(args.skew_expert_max)
    SKEW_RANK_RATIO = float(os.environ.get("ZBAL_SKEW_RANK_RATIO") or 1.5)
    SKEW_EXPERT_MIN = float(os.environ.get("ZBAL_SKEW_EXPERT_MIN") or 10.0)
    SKEW_EXPERT_MAX = float(os.environ.get("ZBAL_SKEW_EXPERT_MAX") or 15.0)
    if not 1.0 <= SKEW_RANK_RATIO < 2.0:
        parser.error(f"--skew-rank-ratio must be in [1.0, 2.0), got {SKEW_RANK_RATIO}")
    if not 0.0 < SKEW_EXPERT_MIN <= SKEW_EXPERT_MAX:
        parser.error(f"need 0 < --skew-expert-min <= --skew-expert-max, got "
                     f"{SKEW_EXPERT_MIN}/{SKEW_EXPERT_MAX}")
    if args.skew_stats:
        nle = args.num_experts // (args.num_processes * args.num_nodes)
        try:
            _skew_stat(0, args.num_tokens, args.num_topk, args.num_experts, nle)
        except ValueError as err:
            parser.error(f"--skew-stats: {err}")
        sys.exit(0)
    if args.w2_offload and (args.backend != "zbal-dfc" or args.mode != "prefill" or args.w4a8 or not BALANCE_ON):
        parser.error("--w2-offload requires --backend zbal-dfc, balanced prefill, and INT8 or MX FP8")
    if args.w13_fp4_nz and (not args.w4a8 or args.mode != "prefill" or args.check_state):
        parser.error("--w13-fp4-nz requires W4A8 prefill and excludes --check-state")
    if args.self_check_fp4:
        self_check_fp4()
        sys.exit(0)
    if not math.isfinite(args.swiglu_limit) or args.swiglu_limit < 0 or (args.swiglu_limit != 0 and not args.w4a8):
        parser.error("--swiglu-limit must be finite, nonnegative, and requires --w4a8 when positive")
    if args.check_exact and args.swiglu_limit not in (0.0, 10.0):
        parser.error("--check-exact supports --swiglu-limit 0 or 10; use precision checks for other limits")
    if args.w4a8 and (args.backend != "zbal-dfc" or args.w1_fp8 is not None):
        parser.error("--w4a8 requires --backend zbal-dfc and excludes --w1-fp8")
    if args.check_device_reference and (not args.w4a8 or not args.check_precision or args.check_hash):
        parser.error("--check-device-reference requires --w4a8 --check-precision and excludes --check-hash")
    if args.check_state and (not args.w4a8 or not args.check_exact or BALANCE_ON):
        parser.error("--check-state requires --w4a8 --check-exact with balance disabled")
    if args.check_graph and (not args.w4a8 or not args.check_exact):
        parser.error("--check-graph requires --w4a8 --check-exact")
    if (args.tail_expert or args.zero_input) and (not args.w4a8 or not args.check_precision):
        parser.error("--tail-expert/--zero-input require --w4a8 --check-precision")
    if args.tail_expert and (args.perf_routing or args.uniform_routing):
        parser.error("--tail-expert excludes the other routing overrides")
    if args.check_exact and args.check_precision:
        parser.error("--check-exact and --check-precision are separate modes; pick one")
    if args.exact_family != "base" and not args.check_exact:
        parser.error("--exact-family applies to --check-exact only")
    if args.shared_expert and args.exact_family == "sat":
        # The shared slab keeps up=1 on the block's slot-0 row (sat only zeroes its gate), so the
        # half-amplitude secondary also lands in a shared up column and breaks the closed form.
        parser.error("--exact-family sat is incompatible with --shared-expert")
    if args.shared_expert and args.w4a8:
        parser.error("--shared-expert has no W4A8 leg: use the int8 route or --w1-fp8 (MX fp8) on A5")
    if args.perf_compare_shared and (
        args.backend != "zbal-dfc" or args.check_hash or args.check_precision or args.check_exact
    ):
        parser.error("--perf-compare-shared requires --backend zbal-dfc and excludes --check-* modes")
    if args.perf_compare_shared and (args.w4a8 or args.w1_fp8 is not None):
        parser.error("--perf-compare-shared covers the INT8 route only (no --w4a8/--w1-fp8)")
    if args.exact_family == "sat" and args.w1_fp8 is None and not args.w4a8:
        # W4A8 activations are MX e4m3, so a half-amplitude payload stays exact there; only the
        # int8 per-token 127 scale cannot represent it.
        parser.error(
            "--exact-family sat needs --w1-fp8 or --w4a8: the int8 per-token 127 scale makes a "
            "half-amplitude payload inexact"
        )
    if args.exact_family == "sat" and args.swiglu_limit > 0:
        # The family's expected value halves the final contribution (0.25*unit*0.5). With the SwiGLU
        # clamp the chain is no longer linear in the amplitude: at amp/2 both gate and up stay above the
        # clamp (32*0.5=16 > 10, 16*0.5=8), so the true output is silu(10)*8*2*esc = 40, not 24.
        parser.error(
            "--exact-family sat needs --swiglu-limit 0: the clamp breaks the linear amplitude "
            "scaling that the half-amplitude expectation relies on"
        )
    if BALANCE_ON and args.mode != "prefill":
        # Balance is prefill-only: the runtime ignores it on decode, so the harness
        # mirrors that instead of refusing to start.
        logging.warning(f"expert balance is prefill-only; --mode {args.mode} runs the identity geometry")
    if args.perf_routing and args.uniform_routing:
        parser.error("--perf-routing and --uniform-routing are exclusive routing overrides")
    bs, h, ffn = args.num_tokens, args.hidden, args.ffn_dim
    ep, ne, tk = args.num_processes * args.num_nodes, args.num_experts, args.num_topk
    if args.backend == "deep-ep-staged":
        if args.w1_fp8 == "e5m2":
            parser.error("deep-ep-staged supports e4m3 only: dispatch pertoken fp8 is e4m3")
        if args.mode != "prefill":
            parser.error("deep-ep-staged is normal-mode (prefill-equivalent) only")
        if args.check_precision or args.check_exact or args.check_hash:
            parser.error("deep-ep-staged is a perf baseline; no --check-precision/--check-exact/--check-hash")
    args.single_backend = bool(args.backend)
    if args.uniform_routing:
        # Env var, not a module global: spawn'ed workers re-import this module
        # without executing __main__ (see comment at the top of the file).
        os.environ["ZBAL_UNIFORM_ROUTING"] = "1"

    tag = f"h{h}_f{ffn}_ep{ep}_bs{bs}_e{ne}_k{tk}"

    # Multi-node: each node spawns -p local ranks; WORLD_SIZE=<nodes> and
    # RANK=<node_rank> come from the launcher, EP = nodes * num_processes.
    os.environ["WORLD_SIZE"] = str(args.num_nodes)
    os.environ.setdefault("RANK", "0")
    if args.num_nodes > 1 and os.environ.get("MASTER_ADDR", "127.0.0.1") in ("", "127.0.0.1"):
        parser.error("--num-nodes > 1 needs a routable MASTER_ADDR (bootstrap store + rendezvous)")
    os.environ["HCCL_BUFFSIZE"] = os.environ.get(
        "ZBAL_CMP_HCCL_BUFFSIZE", "8000" if args.backend == "deep-ep-staged" else "800"
    )
    # Keep an externally injected MASTER_ADDR: zbal's bootstrap store binds it and
    # multi-node ranks must rendezvous on the node-0 address.
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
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
            _spawn_workers(run_deep_ep_entry, args)
        elif args.backend == "deep-ep-staged":
            if not deep_ep_ok:
                logging.error("deep_ep not installed")
                sys.exit(1)
            _spawn_workers(run_deep_ep_staged_entry, args)
        elif args.backend == "zbal-dfc":
            _spawn_workers(run_zbal_dfc_entry, args)
        elif args.backend == "sglang-ag-rs":
            _spawn_workers(run_sglang_ag_rs_entry, args)
    else:
        # Original multi-backend comparison path
        import time

        if deep_ep_ok:
            logging.info("=== Step 1/2: deep_ep (HCCL) ===")
            _spawn_workers(run_deep_ep_entry, args)
            torch.npu.synchronize()
            torch.npu.empty_cache()
            time.sleep(2)

        logging.info("=== Step 2/2: zbal-dfc ===")
        _spawn_workers(run_zbal_dfc_entry, args)

        aggregate_and_report(args, tag)
