/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * ZBAL is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

// A5 FKL only: AIV expands packed E2M1 B into E4M3 L1; AIC consumes it with MX scales.
#include <acl/acl_rt.h>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#ifdef CATLASS_ARCH
#undef CATLASS_ARCH
#endif
#define CATLASS_ARCH 3510
#ifdef DT_FLOAT
#undef DT_FLOAT
#undef DT_FLOAT16
#undef DT_BF16
#endif
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_mmad_mx_tla.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "tla/layout.hpp"
#include "zbal_kernel_dispatch_ffn_combine.h"
#endif

extern "C" __global__ __aicore__ void dispatch_ffn_combine_fp4e2m1_w4a8_fp16_decode(
    GM_ADDR x, GM_ADDR weight1, GM_ADDR weight2, GM_ADDR expertId, GM_ADDR scale1, GM_ADDR scale2,
    GM_ADDR probs, GM_ADDR output, GM_ADDR counts, GM_ADDR workspace, GM_ADDR tiling, GM_ADDR epMeta,
    uint32_t execFlag, uint32_t srcDataType)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    (void)srcDataType;
    ZbalCam::DispatchFFNCombine<fp8_e4m3fn_t, float4_e2m1x2_t, half, true, false,
                                QUANT_MXFP4_W4A8, ZbalCam::DecodePolicy<true>> op;
    op.Init(x, weight1, weight2, expertId, scale1, scale2, probs, output, counts, workspace, tiling, epMeta, execFlag);
    op.Process();
#endif
}

extern "C" int32_t ZbalDfcFklLaunchFp4E2m1W4A8Fp16Decode(
    uint8_t *x, uint8_t *weight1, uint8_t *weight2, uint8_t *expertId, uint8_t *scale1, uint8_t *scale2,
    uint8_t *probs, uint8_t *output, uint8_t *counts, uint8_t *workspace, uint8_t *tiling, uint8_t *epMeta,
    uint32_t execFlag, uint32_t srcDataType, uint32_t aicNum, aclrtStream stream)
{
    dispatch_ffn_combine_fp4e2m1_w4a8_fp16_decode<<<aicNum, nullptr, stream>>>(
        x, weight1, weight2, expertId, scale1, scale2, probs, output, counts, workspace, tiling, epMeta,
        execFlag, srcDataType);
    return 0;
}
