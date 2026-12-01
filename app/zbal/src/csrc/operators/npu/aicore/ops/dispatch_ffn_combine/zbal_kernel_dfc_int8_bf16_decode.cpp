/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * ZBAL is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A SPECIFIC PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/* Decode TU: the dfc pipeline instantiated under ZbalCam::DecodePolicy. */
#include <acl/acl_rt.h>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "zbal_kernel_dfc_launch.h"
// FKL build (A5): both passes take the 3510 component set; only the A3 merged image stays 2201.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#define CATLASS_ARCH 3510
#ifdef DT_FLOAT
#undef DT_FLOAT
#undef DT_FLOAT16
#undef DT_BF16
// ZBAL_DTYPE_ENUM_NATIVE (FKL flow): real enumerators exist, a shim would collide.
#ifndef ZBAL_DTYPE_ENUM_NATIVE
namespace AscendC {
enum ZbalDtypeShim : uint32_t { DT_FLOAT = 0, DT_FLOAT16 = 1, DT_BF16 = 27 };
}  // namespace AscendC
#endif
#endif
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "tla/layout.hpp"
#else
// A3 merged image only: no __NPU_ARCH__ == 3510, so the arch falls back to 2201.
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif
#endif  // FKL 3510 regime
#include "zbal_kernel_dispatch_ffn_combine_tiling.h"
#include "zbal_kernel_dfc.h"

using namespace AscendC;
using namespace ZbalCam;

// 1 AIC + 2 AIV; without it SyncAll<true> waits for half the AIV cores and deadlocks.
#ifndef ZBAL_ASC_BUILD
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif

// One dtype per TU so the heavy pipelines compile in parallel; the launcher picks the entry by srcDataType.
extern "C" __global__ __aicore__ void DfcInt8Bf16Decode(GM_ADDR x, GM_ADDR weight1, GM_ADDR weight2,
                                                                GM_ADDR expertId, GM_ADDR scale1, GM_ADDR scale2,
                                                                GM_ADDR probs, GM_ADDR c, GM_ADDR expertTokenNums,
                                                                GM_ADDR workspaceGM, GM_ADDR tilingGM,
                                                                GM_ADDR epMetaGM, uint32_t execFlag,
                                                                uint32_t srcDataType)
{
    // First in fused_deep_moe; it may initialise state SyncAll needs.
    icache_preload(8);

    __gm__ const DispatchFFNCombineTilingData *tiling_data =
        reinterpret_cast<__gm__ DispatchFFNCombineTilingData *>(tilingGM);
    (void)tiling_data;
    (void)srcDataType; // dtype selection moved to the host-side launcher dispatch

    {
        DispatchFFNCombine<int8_t, int8_t, bfloat16_t, false, true, QUANT_BF16_2_INT8, ZbalCam::DecodePolicy<false>> op;
        op.Init(x, weight1, weight2, expertId, scale1, scale2, probs, c, expertTokenNums, workspaceGM, tilingGM,
                epMetaGM, execFlag);
        op.Process();
    }
}

int32_t ZBALOpDfcLaunchInt8Bf16Decode(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr,
                                           uint8_t *expertIdAddr, uint8_t *scale1Addr, uint8_t *scale2Addr,
                                           uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
                                           uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr,
                                           uint32_t execFlag, uint32_t srcDataType, uint32_t aicNum,
                                           aclrtStream stream)
{
    DfcInt8Bf16Decode<<<aicNum, nullptr, stream>>>(
        xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr, scale2Addr, probsAddr, outputAddr,
        expertTokenNumsAddr, workspaceAddr, tilingDevAddr, epMetaAddr, execFlag, srcDataType);
    return 0;
}

extern "C" int32_t ZbalDfcFklLaunchInt8Bf16Decode(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr,
                                              uint8_t *expertIdAddr, uint8_t *scale1Addr, uint8_t *scale2Addr,
                                              uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
                                              uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr,
                                              uint32_t execFlag, uint32_t srcDataType, uint32_t aicNum,
                                              aclrtStream stream)
{
    DfcInt8Bf16Decode<<<aicNum, nullptr, stream>>>(
        xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr, scale2Addr, probsAddr, outputAddr,
        expertTokenNumsAddr, workspaceAddr, tilingDevAddr, epMetaAddr, execFlag, srcDataType);
    return 0;
}
