#!/usr/bin/env python3
"""Probe npu_grouped_matmul_swiglu_quant_v2's parameter contract on this SoC.

Background: the deep-ep-staged baseline arm fuses GMM1 + SwiGLU + requant into
that single op. The 950 aclnn takes dequantDtype/quantMode/quantDtype, while
the A3/A2 form of aclnnGroupedMatmulSwigluQuantV2 rejects dequantDtype and
quantMode outright (EZ1001 AclNN_Parameter_Error), so the harness needs one
kwarg set per SoC. This script walks the candidate sets on a single device and
reports which ones the installed binary accepts, so the harness can pin the
form from evidence instead of guessing.

Every attempt prints before it runs (flush), so a hung variant still leaves the
offender in the log. Usage:

    python3 staged_gmm1_probe.py [--rows 512] [--hidden 5120] [--ffn 2304] [--experts 8]
"""

import argparse
import sys

import torch
import torch_npu

# Internal formats (NZ) only survive npu_format_cast when this is on; the sgl
# A3 baseline sets it at module import for the same reason.
torch_npu.npu.config.allow_internal_format = True

NZ_FORMAT = 29  # FRACTAL_NZ; sgl's A3 int8 grouped-matmul path casts weights to it.

VARIANTS = {
    # A3/A2 form: dequantDtype/quantMode are reported unsupported there.
    "a3_min": dict(dequant_mode=0),
    "a3_qdt": dict(dequant_mode=0, quant_dtype=torch.int8),
    "a3_bare": dict(),
    # Weight layout dimension: the A3 A8W8 path only takes NZ int8 weights.
    "a3_nz": dict(dequant_mode=0),
    "a3_nz_bare": dict(),
    # 950 form: the staged arm's original call, expected to be rejected on A3.
    "a5_full": dict(dequant_mode=0, dequant_dtype=torch.float32, quant_mode=0,
                    quant_dtype=torch.int8),
}
NZ_VARIANTS = {"a3_nz", "a3_nz_bare"}

# fp8 (pertoken: A per-token, W per-channel) walks a different corner of the
# parameter space; the A5 flavours need one of these.
FP8_VARIANTS = {
    "fp8_full": dict(dequant_mode=0, dequant_dtype=torch.float32, quant_mode=0),
    "fp8_dequant_bf16": dict(dequant_mode=0, dequant_dtype=torch.bfloat16, quant_mode=0),
    "fp8_dequant_f16": dict(dequant_mode=0, dequant_dtype=torch.float16, quant_mode=0),
    "fp8_no_dequant_dtype": dict(dequant_mode=0, quant_mode=0),
    "fp8_mode_min": dict(dequant_mode=0),
    "fp8_bare": dict(),
    "fp8_mx": dict(dequant_mode=2, dequant_dtype=torch.float32, quant_mode=2),
}


def build_fp8_inputs(rows, hidden, ffn, experts, dtype):
    """Pertoken fp8 operands: x and weight in the requested fp8 dtype, one fp32
    scale per token and one per output channel, matching the staged arm."""
    torch.manual_seed(0)
    x = (torch.rand((rows, hidden), dtype=torch.float32, device="npu") - 0.5).to(dtype)
    x_scale = torch.rand((rows,), dtype=torch.float32, device="npu") * 0.01 + 0.001
    weight = (torch.rand((experts, hidden, ffn), dtype=torch.float32, device="npu") - 0.5).to(dtype)
    w_scale = torch.rand((experts, ffn), dtype=torch.float32, device="npu") * 0.003 + 0.0015
    group_list = torch.full((experts,), rows // experts, dtype=torch.int64, device="npu")
    return x, weight, w_scale, x_scale, group_list


def build_inputs(rows, hidden, ffn, experts):
    """int8 A8W8 operands in the fused op's ND contract: x [M,K] + per-token
    scale, weight [E,K,N] + per-channel 2-D scale, count-style group list."""
    torch.manual_seed(0)
    x = torch.randint(-128, 127, (rows, hidden), dtype=torch.int8, device="npu")
    x_scale = torch.rand((rows,), dtype=torch.float32, device="npu") * 0.01 + 0.001
    weight = torch.randint(-16, 16, (experts, hidden, ffn), dtype=torch.int8, device="npu")
    w_scale = torch.rand((experts, ffn), dtype=torch.float32, device="npu") * 0.003 + 0.0015
    group_list = torch.full((experts,), rows // experts, dtype=torch.int64, device="npu")
    return x, weight, w_scale, x_scale, group_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--ffn", type=int, default=2304)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--fp8", choices=["e4m3", "e5m2"], default=None,
                        help="probe the pertoken-fp8 corner instead of int8")
    args = parser.parse_args()

    try:
        print(f"device_name={torch_npu.npu.get_device_name(0)}", flush=True)
    except Exception as exc:  # SoC name is diagnostic only
        print(f"device_name=<unavailable: {type(exc).__name__}>", flush=True)

    if args.fp8 is None:
        variants, nz_variants = VARIANTS, NZ_VARIANTS
        x, weight_nd, w_scale, x_scale, gl = build_inputs(args.rows, args.hidden, args.ffn, args.experts)
    else:
        variants = dict(FP8_VARIANTS)
        nz_variants = set()
        fp8_dtype = torch.float8_e4m3fn if args.fp8 == "e4m3" else torch.float8_e5m2
        for name in variants:
            variants[name] = dict(variants[name], quant_dtype=fp8_dtype)
        x, weight_nd, w_scale, x_scale, gl = build_fp8_inputs(
            args.rows, args.hidden, args.ffn, args.experts, fp8_dtype)
    print(f"x={tuple(x.shape)} {x.dtype} weight={tuple(weight_nd.shape)} {weight_nd.dtype} "
          f"w_scale={tuple(w_scale.shape)} x_scale={tuple(x_scale.shape)} gl={tuple(gl.shape)}", flush=True)

    accepted = []
    weight_nz = None
    for name, kwargs in variants.items():
        weight = weight_nd
        if name in nz_variants:
            if weight_nz is None:
                weight_nz = torch_npu.npu_format_cast(weight_nd.contiguous(), NZ_FORMAT)
            weight = weight_nz
        print(f"TRY {name} kwargs={sorted(kwargs)} weight_format={torch_npu.get_npu_format(weight)}",
              flush=True)
        try:
            y, y_scale = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
                x, [weight], [w_scale], x_scale, gl, group_list_type=1, **kwargs)
            torch.npu.synchronize()
            print(f"OK {name} y={tuple(y.shape)} {y.dtype} y_scale={tuple(y_scale.shape)} {y_scale.dtype}",
                  flush=True)
            accepted.append(name)
        except Exception as exc:
            # Full text: the aclnn parameter error names the offending operand.
            print(f"FAIL {name} {type(exc).__name__}: {exc}", flush=True)
        torch.npu.empty_cache()

    print(f"ACCEPTED={accepted}", flush=True)
    return 0 if accepted else 1


if __name__ == "__main__":
    sys.exit(main())
