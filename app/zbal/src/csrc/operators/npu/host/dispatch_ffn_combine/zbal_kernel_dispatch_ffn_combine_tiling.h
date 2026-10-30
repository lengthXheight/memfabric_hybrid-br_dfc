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
/* Adapted from sgl-kernel-npu/csrc/deepep/ops/op_kernel/dispatch_ffn_combine_tiling.h */

#ifndef ZBAL_KERNEL_DISPATCH_FFN_COMBINE_TILING_H
#define ZBAL_KERNEL_DISPATCH_FFN_COMBINE_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"
#include "moe_init_routing_quant_v2_tiling_data.h"

namespace ZbalCam {

struct DispatchFFNCombineInfo {
    uint32_t M;
    uint32_t K;
    uint32_t N;
    uint32_t expertPerRank;
    uint32_t maxOutputSize;
    uint32_t isTransposeB;
    uint32_t isWeightNz;
    uint32_t aivNum;
    uint32_t totalUbSize;
    uint32_t topK;
    uint32_t worldSize;
    uint32_t epRankId;
    uint32_t listLen;
    uint32_t balanceToken;
    uint32_t balanceSlots;
    // offset to moe scratch within workspace - uint64: the coc region alone
    // crosses 4 GiB at large token counts (t=8192/k8/8ranks -> ~8.9 GiB)
    uint64_t moeWorkspaceOffset;
    uintptr_t profBufAddr;       // device GVA of ZBAL_PROF ring buffer (0 = profiling disabled)
    uint64_t tracePointPerCore;  // ZBAL_PROF ring capacity per core, mirrors CommGroupInfo
};

struct CoCTiling {
    int32_t m0 = 128;     // unused; epilogue uses a local m0=16 instead
    int32_t k0 = 256;     // unused; K tile is compile-time GMM_L1K
    int32_t n0 = 256;     // unused; N tile is compile-time GMM_L1N
    int32_t swizzleDirect = 1;  // unused
    int32_t swizzleOffset = 7;  // unused
    int32_t ubMoveNum = 16 * 1024;  // elements per ping-pong chunk of GM<->UB dispatch/combine copies
    int32_t pValue = 1;    // unused
    int32_t commNpuSplit = 1;  // unused
    int32_t commDataSplit = 1; // unused
    int32_t lenPerLoop = 128 * 256 / 2;  // unused
    uint64_t initRoutingQuantTilingKey = 0;  // tiling key selecting the moe_init_routing_quant_v2 specialization
    optiling::MoeInitRoutingQuantV2TilingData moeInitRoutingQuantV2TilingData;  // routing+quant stage tiling blob
};

struct DispatchFFNCombineTilingData {
    Mc2InitTiling mc2InitTiling;
    Mc2CcTiling mc2CcTiling;
    DispatchFFNCombineInfo dispatchFFNCombineInfo;
    CoCTiling cocTiling;
};

// Tile shapes for GMM1/GMM2
constexpr uint32_t GMM_L1M = 128;
constexpr uint32_t GMM_L1N = 256;
constexpr uint32_t GMM_L1K = 512;
constexpr uint32_t GMM_L0K = 128;
constexpr uint32_t GMM_SWIZZLE_OFFSET = 7;
constexpr uint32_t GMM_SWIZZLE_DIRECTION = 1;

// Dispatch/combine data window layout (within zbal data window)
constexpr uint64_t DFC_DATA_WINDOW_ALIGN = 512;
constexpr uint64_t DFC_SCALE_WINDOW_SIZE = 1024 * 1024; // 1 MB reserved for per-token scales

// State window layout (within zbal state window)
constexpr uint64_t DFC_STATE_FLAGSTRIDE = 16;
constexpr uint64_t DFC_STATE_TOKEN_COUNTS_OFFSET = 0;                         // EP*EP*expertPerRank int32
constexpr uint64_t DFC_STATE_PUB_FLAG_OFFSET = 128 * 1024;                    // PubFlag (512B, before GVA slots)
constexpr uint64_t DFC_STATE_DISPATCH_GVA_OFFSET = 128 * 1024 + 512;          // EP slots of GVA
constexpr uint64_t DFC_STATE_COMBINE_GVA_OFFSET = 256 * 1024 + 512;           // EP slots of combine GVA
constexpr uint64_t DFC_STATE_SOFT_SYNC_OFFSET = 900 * 1024 + 512;             // AIC/AIV soft sync flags
constexpr uint64_t DFC_STATE_COMBINE_GVA_SLOTS_OFFSET = 256 * 1024 + 512;     // EP * 32B combine GVA slots
constexpr uint64_t DFC_STATE_COMBINE_DONE_OFFSET = 256 * 1024 + 512 + 16 * 32; // combine done flags (after slots)
// Counts-done flags: one 32B slot per source rank - DataCopy moves whole 32B
// blocks, so 4B-granular slots would let one publisher's block zero the next
// sources' flags. State-window padding after the counts rows, below
// DFC_STATE_COMBINE_GVA_OFFSET.
constexpr uint64_t DFC_STATE_CNT_DONE_OFFSET = 192 * 1024;
constexpr uint32_t DFC_STATE_CNT_DONE_STRIDE = 32;  // bytes per source slot (one whole DataCopy block)

// EXEC flags for runtime specialization
constexpr uint32_t EXEC_FLAG_TRANS_B = (1U << 0);
constexpr uint32_t EXEC_FLAG_WEIGHT_NZ = (1U << 1);
constexpr uint32_t EXEC_FLAG_QUANT_MODE_1 = (1U << 2); // dynamic quant full load

} // namespace ZbalCam

#endif // ZBAL_KERNEL_DISPATCH_FFN_COMBINE_TILING_H
