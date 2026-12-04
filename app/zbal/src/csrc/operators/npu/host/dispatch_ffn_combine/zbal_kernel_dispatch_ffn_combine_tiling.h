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

#ifndef ZBAL_KERNEL_DISPATCH_FFN_COMBINE_TILING_H
#define ZBAL_KERNEL_DISPATCH_FFN_COMBINE_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/shared/moe_init_routing_quant_tiling_struct.h"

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
    uint32_t topK;
    uint32_t worldSize;
    uint32_t epRankId;
    uint32_t listLen;
    uint32_t balance;        // ZBAL_DFC_BALANCE: 0 = identity plan, 1 = expert migration on (prefill only)
    uint32_t balanceSlots;   // foreign-expert prefetch slots (forced-migration worst case), plan table + slabs
    uint32_t balanceExperts; // group-wide migrated-expert budget per launch (ZBAL_DFC_BALANCE_EXPERTS)
    float swigluLimit;       // W4A8 only; 0 preserves standard SwiGLU
    // offset to moe scratch within workspace - uint64: the coc region alone
    // crosses 4 GiB at large token counts (t=8192/k8/8ranks -> ~8.9 GiB)
    uint64_t moeWorkspaceOffset;
    uintptr_t profBufAddr;      // device GVA of ZBAL_PROF ring buffer (0 = profiling disabled)
    uint64_t tracePointPerCore; // ZBAL_PROF ring capacity per core, mirrors CommGroupInfo
    uint32_t dataOpType;        // combine data path (zbal_data_op_type_t)
    uint32_t shmemId;           // smem shm id the symmetric window was created with (UDMA queue table key)
    uint32_t weightUdma;
    uint32_t combineRelayEnabled;
    // dfc w2 host offload: GMM2 weights stream
    // from the acc_offload SHARED host pool instead of resident HBM. w1/scale1
    // stay resident; only the GMM2 pair is offloaded.
    uint32_t w2Offload;      // 1 = w2/scale2 stream from the host pool
    uint32_t w2OffloadRatio; // 0..100: trailing groups served from the pool
    uint64_t w2PoolGva;      // this rank's host-pool w2 region base
    uint64_t w2PoolS2Gva;    // this rank's host-pool scale2 region base
    // Shared-expert fusion (approach B): 1 = enabled, 0 = routed only. int8 on A3/A5, MX fp8 on A5.
    uint32_t sharedExpert;
    // Shared weights reuse the routed weight layout of the active route: int8 [K, N] / [k2, n2], A5 fp8 [N, K] /
    // [n2, k2]. A5 scales are e8m0 rows padded to Align8(ceil(K, 32)) / Align8(ceil(k2, 32)).
    uintptr_t sharedW1Gva; // shared expert w1 device GVA
    uintptr_t sharedS1Gva; // shared expert w1 scales
    uintptr_t sharedW2Gva; // shared expert w2 device GVA
    uintptr_t sharedS2Gva; // shared expert w2 scales
};

struct CoCTiling {
    int32_t m0 = 128;                       // unused; epilogue uses a local m0=16 instead
    int32_t k0 = 256;                       // unused; K tile is compile-time GMM_L1K
    int32_t n0 = 256;                       // unused; N tile is compile-time GMM_L1N
    int32_t swizzleDirect = 1;              // unused
    int32_t swizzleOffset = 7;              // unused
    int32_t ubMoveNum = 16 * 1024;          // elements per ping-pong chunk of GM<->UB dispatch/combine copies
    int32_t pValue = 1;                     // unused
    int32_t commNpuSplit = 1;               // unused
    int32_t commDataSplit = 1;              // unused
    int32_t lenPerLoop = 128 * 256 / 2;     // unused
    uint64_t initRoutingQuantTilingKey = 0; // tiling key selecting the moe_init_routing_quant specialization
    optiling::MoeInitRoutingQuantTilingData moeInitRoutingQuantTilingData; // routing+quant stage tiling blob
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
constexpr uint64_t DFC_STATE_TOKEN_COUNTS_OFFSET = 0;                // own counts row: EP*expertPerRank int32
constexpr uint64_t DFC_STATE_PUB_FLAG_OFFSET = 128 * 1024;           // PubFlag (512B, before GVA slots)
constexpr uint64_t DFC_STATE_DISPATCH_GVA_OFFSET = 128 * 1024 + 512; // EP x 64B GVA metadata slots
constexpr uint64_t DFC_STATE_COMBINE_DONE_OFFSET = 256 * 1024 + 512; // (rank, subblock) done flags
constexpr uint32_t DFC_STATE_COMBINE_DONE_STRIDE = 32;               // bytes per (rank, subblock) flag
constexpr uint64_t DFC_STATE_SOFT_SYNC_OFFSET = 900 * 1024 + 512;    // AIC/AIV soft sync flags
constexpr uint64_t DFC_STATE_CNT_DONE_OFFSET = 192 * 1024;           // counts-done flags: one 32B slot per source rank
constexpr uint32_t DFC_STATE_CNT_DONE_STRIDE = 32;                   // bytes per source slot (one whole DataCopy block)
constexpr uint64_t DFC_STATE_CNT_GEN_OFFSET = 64 * 1024; // counts generation stamp: this launch's pub-flag value
constexpr uint64_t DFC_STATE_META_SLOT_SIZE = 64;
// GVA lo/hi pairs for expanded X, weights, scales and combine output.
constexpr uint32_t DFC_META_SLOT_GVA_COUNT = 6;
constexpr uint32_t DFC_META_SLOT_MAX_OUTPUT_WORD = 2 * DFC_META_SLOT_GVA_COUNT;
constexpr uint32_t DFC_META_SLOT_RELAY_CONFIG_WORD = DFC_META_SLOT_MAX_OUTPUT_WORD + 1;
constexpr uint32_t DFC_META_SLOT_ROW_TOTAL_WORD = DFC_META_SLOT_RELAY_CONFIG_WORD + 1;
constexpr uint32_t DFC_META_SLOT_FLAG_WORD = DFC_META_SLOT_ROW_TOTAL_WORD + 1;
static_assert((DFC_META_SLOT_FLAG_WORD + 1) * sizeof(uint32_t) <= DFC_STATE_META_SLOT_SIZE);

constexpr uint32_t DFC_MAX_EP = 128;
constexpr uint32_t DFC_STATE_RELAY_READY_STRIDE = 64;
constexpr uint64_t DFC_STATE_RELAY_READY_OFFSET = DFC_STATE_DISPATCH_GVA_OFFSET + DFC_MAX_EP * DFC_STATE_META_SLOT_SIZE;
constexpr uint32_t DFC_STATE_RELAY_ACK_STRIDE = 32;
static_assert(DFC_STATE_RELAY_READY_OFFSET + DFC_MAX_EP * (DFC_STATE_RELAY_READY_STRIDE + DFC_STATE_RELAY_ACK_STRIDE) <=
              DFC_STATE_CNT_DONE_OFFSET);

// No flag-id group ceiling: the Dispatch->GMM1 and GMM2->Combine boundaries each reuse one id pair with a reverse ack.

// get the max bytes needed for the state window
constexpr uint64_t DfcStateWindowNeed(uint64_t ep, uint32_t experts)
{
    const uint64_t countsEnd = static_cast<uint64_t>(experts) * sizeof(int32_t);
    const uint64_t slotsEnd = DFC_STATE_COMBINE_DONE_OFFSET + ep * 2 * DFC_STATE_COMBINE_DONE_STRIDE;
    return countsEnd > slotsEnd ? countsEnd : slotsEnd;
}

// EXEC flags for runtime specialization
constexpr uint32_t EXEC_FLAG_TRANS_B = (1U << 0);
constexpr uint32_t EXEC_FLAG_WEIGHT_NZ = (1U << 1);
constexpr uint32_t EXEC_FLAG_QUANT_MODE_1 = (1U << 2); // dynamic quant full load

} // namespace ZbalCam

#endif // ZBAL_KERNEL_DISPATCH_FFN_COMBINE_TILING_H
