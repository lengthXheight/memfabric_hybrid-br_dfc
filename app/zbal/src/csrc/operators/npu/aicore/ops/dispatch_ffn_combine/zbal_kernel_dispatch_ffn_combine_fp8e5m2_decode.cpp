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

/* MXFP8 (e5m2 weights) kernel TU — plan route A, full fp8 GMM chain: GMM1 and
 * GMM2 both run the native MX Mmad (fp8 payload + e8m0 merged at LoadData);
 * SwiGLU requantizes to MX fp8, combine consumes the dequantized fp16 gmC2. */

/* Decode TU: the dfc pipeline instantiated under ZbalCam::DecodePolicy. */
#include <acl/acl_rt.h>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
// 3510 official MX components compile for the CUBE half only; the vector half
// must keep the 2201 regime (a 3510 AIV build silently breaks the moe quant
// payload writes).
#if defined(__DAV_CUBE__) && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#define CATLASS_ARCH 3510
// The official epilogue headers below use AscendC::DT_FLOAT/16/BF16 as enum
// members, but this CANN install defines them as macros — the macro expansion
// breaks both the official syntax and any local shim. Undef and provide the
// plain enum constants (CANN dtype numbering) for this TU.
#undef DT_FLOAT
#undef DT_FLOAT16
#undef DT_BF16
// ZBAL_DTYPE_ENUM_NATIVE (FKL flow): real enumerators exist, a shim would collide.
#ifndef ZBAL_DTYPE_ENUM_NATIVE
namespace AscendC {
enum ZbalDtypeShim : uint32_t { DT_FLOAT = 0, DT_FLOAT16 = 1, DT_BF16 = 27 };
}  // namespace AscendC
#endif
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_mmad_mx_tla.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "tla/layout.hpp"
#else
// Vector half stays 2201; default the arch here (the fwk build passes no
// build-level define).
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif
#endif  // 3510 cube regime
#include "zbal_kernel_dispatch_ffn_combine_tiling.h"
#include "zbal_kernel_dispatch_ffn_combine.h"

using namespace AscendC;
using namespace ZbalCam;

// 1 AIC + 2 AIV (subblockdim=2), same as the bf16/fp16 TUs. Gated out of the
// single-source flows (fwk/FKL): they auto-infer the task type and do not
// know the legacy builtin behind the macro.
#ifndef ZBAL_ASC_BUILD
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif

extern "C" __global__ __aicore__ void dispatch_ffn_combine_fp8e5m2_decode(GM_ADDR x, GM_ADDR weight1, GM_ADDR weight2,
                                                                    GM_ADDR expertId, GM_ADDR scale1, GM_ADDR scale2,
                                                                    GM_ADDR probs, GM_ADDR c, GM_ADDR expertTokenNums,
                                                                    GM_ADDR workspaceGM, GM_ADDR tilingGM,
                                                                    GM_ADDR epMetaGM, uint32_t execFlag,
                                                                    uint32_t srcDataType)
{
    /* FKL single-source form (see the e4m3 TU note): real kernel parameters,
     * no io-slot/ctrl-block indirection. No icache_preload: it faulted on the
     * fwk dav-3510-vec pass (removed from every 3510 FKL TU after it took down
     * the e5m2 t16384-k16 exact run with a device 507015). */

    __gm__ const DispatchFFNCombineTilingData *tiling_data =
        reinterpret_cast<__gm__ DispatchFFNCombineTilingData *>(tilingGM);
    (void)tiling_data;
    (void)srcDataType;  // dtype selection lives on the host-side launcher

    {
        DispatchFFNCombine<fp8_e5m2_t, fp8_e5m2_t, bfloat16_t, false, true,
                           QUANT_BF16_2_FP8_E5M2, ZbalCam::DecodePolicy<true>> op;
        op.Init(x, weight1, weight2, expertId, scale1, scale2, probs, c, expertTokenNums, workspaceGM, tilingGM,
                epMetaGM, execFlag);
        op.Process();
    }
}

// FKL launch glue, resolved by the wheel host through dlopen/dlsym (extern "C"
// keeps the symbol stable). Same 16-arg shape as the merged-image launch TUs.
extern "C" int32_t ZbalDfcFklLaunchFp8E5M2Decode(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr,
                                           uint8_t *expertIdAddr, uint8_t *scale1Addr, uint8_t *scale2Addr,
                                           uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
                                           uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr,
                                           uint32_t execFlag, uint32_t srcDataType, uint32_t aicNum,
                                           aclrtStream stream)
{
    dispatch_ffn_combine_fp8e5m2_decode<<<aicNum, nullptr, stream>>>(
        xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr, scale2Addr, probsAddr, outputAddr,
        expertTokenNumsAddr, workspaceAddr, tilingDevAddr, epMetaAddr, execFlag, srcDataType);
    return 0;
}
