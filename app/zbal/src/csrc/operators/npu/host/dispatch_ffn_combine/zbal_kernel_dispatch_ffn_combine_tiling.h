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
    uint32_t balanceExperts; // resolved group-wide migrated-expert budget: the env value, or EP*epr when it is auto
    uint32_t balanceCopyRows;   // Phase-1 slice rows (ZBAL_DFC_BALANCE_COPY_ROWS, 256-row aligned)
    uint32_t balanceLocalMin;   // rows a shed expert keeps at home (ZBAL_DFC_BALANCE_LOCAL_MIN)
    uint32_t balanceMultiSlice; // 1 = one receiver may accumulate several slices of the same expert
    uint32_t balanceConcentrate; // 1 = prefer a receiver that already holds the expert (fewer weight slabs)
    uint32_t balanceCapPermille; // Phase-1 receiver load ceiling permille of the mean (1000 = the mean, 1500 = W)
    uint32_t balanceGatePermille; // Phase-1 hotness gate permille of the mean (default 1100)
    // A5 mode-4 notification lanes: rounds below laneCount*DFC_LANE_DEPTH use hardware flags, the rest fall back
    // to the GM channels. 0 = whole boundary on GM. Ignored on 2201 (no mode 4).
    uint32_t laneCountDispatch;
    uint32_t laneCountCombine;
    uint32_t laneGmMask; // low-count boundaries routed to GM (DFC_LANE_GM_* bits)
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

// ===== A5 mode-4 stage-notification lanes =====
// One flag id is a 15-deep credit counter, so a boundary with R rounds fits in ceil(R/15) ids without any
// reverse ack. Lanes are per AIV subblock and per direction; the two directions use independent counters, so
// the same numeric id may serve an AIV->AIC and an AIC->AIV boundary at the same time.
constexpr uint32_t DFC_LANE_DEPTH = 15;
constexpr uint32_t DFC_LANE_ID_COUNT = 12;
constexpr uint32_t DFC_LANE_BASE_DISPATCH = 9; // dispatch -> GMM1 lanes before any low-count boundary is freed
constexpr uint32_t DFC_LANE_BASE_COMBINE = 9;  // GMM2 -> combine lanes before any low-count boundary is freed

// Freeing a low-count boundary to GM hands its id(s) to the routed boundary of the same direction.
constexpr uint32_t DFC_LANE_GM_SWIGLU_GMM2 = 1U << 0U; // frees 1 dispatch lane, costs 4 GM waits
constexpr uint32_t DFC_LANE_GM_SHARED_A = 1U << 1U;    // frees 2 dispatch lanes, costs 2 GM waits
constexpr uint32_t DFC_LANE_GM_GMM1_SWIGLU = 1U << 2U; // frees 1 combine lane, costs 4 GM waits
constexpr uint32_t DFC_LANE_GM_SHARED_C = 1U << 3U;    // frees 1 combine lane, costs 1 GM wait

struct DfcLaneConfig {
    uint32_t dispatchLanes;
    uint32_t combineLanes;
    uint32_t gmMask;
};

constexpr uint32_t DfcDispatchLanes(uint32_t mask)
{
    return DFC_LANE_BASE_DISPATCH + ((mask & DFC_LANE_GM_SWIGLU_GMM2) != 0U ? 1U : 0U) +
           2U * ((mask & DFC_LANE_GM_SHARED_A) != 0U ? 1U : 0U);
}

constexpr uint32_t DfcCombineLanes(uint32_t mask)
{
    return DFC_LANE_BASE_COMBINE + ((mask & DFC_LANE_GM_GMM1_SWIGLU) != 0U ? 1U : 0U) +
           ((mask & DFC_LANE_GM_SHARED_C) != 0U ? 1U : 0U);
}

constexpr uint32_t DfcLaneGmCost(uint32_t mask)
{
    return 2U * ((mask & DFC_LANE_GM_SHARED_A) != 0U ? 1U : 0U) +
           4U * ((mask & DFC_LANE_GM_SWIGLU_GMM2) != 0U ? 1U : 0U) +
           1U * ((mask & DFC_LANE_GM_SHARED_C) != 0U ? 1U : 0U) +
           4U * ((mask & DFC_LANE_GM_GMM1_SWIGLU) != 0U ? 1U : 0U);
}

// rounds = worst-case plan groups of one launch (epr + balanceSlots when balance is on). Picks the cheapest mask
// that covers every round. When even the fully freed layout is short, returns that layout and lets the device send
// the tail (round >= lanes*DFC_LANE_DEPTH) to GM, so the operator still completes. perCoreCombine=false means the
// combine side runs on the GM progress slots (AIV-tile / W2 offload), so its lanes are not constrained.
inline DfcLaneConfig DfcChooseLaneConfig(uint32_t rounds, bool shared, bool perCoreCombine)
{
    const uint32_t sharedBits = DFC_LANE_GM_SHARED_A | DFC_LANE_GM_SHARED_C;
    DfcLaneConfig best{DFC_LANE_BASE_DISPATCH, DFC_LANE_BASE_COMBINE, 0};
    uint32_t bestCost = 0xFFFFFFFFU;
    bool found = false;
    for (uint32_t mask = 0; mask < 16U; ++mask) {
        if (!shared && (mask & sharedBits) != 0U) {
            continue;
        }
        const uint32_t dispatchLanes = DfcDispatchLanes(mask);
        const uint32_t combineLanes = DfcCombineLanes(mask);
        if (dispatchLanes > DFC_LANE_ID_COUNT || combineLanes > DFC_LANE_ID_COUNT) {
            continue;
        }
        if (rounds > dispatchLanes * DFC_LANE_DEPTH ||
            (perCoreCombine && rounds > combineLanes * DFC_LANE_DEPTH)) {
            continue;
        }
        const uint32_t cost = DfcLaneGmCost(mask);
        if (!found || cost < bestCost) {
            found = true;
            bestCost = cost;
            best = DfcLaneConfig{dispatchLanes, combineLanes, mask};
        }
    }
    if (found) {
        return best;
    }
    uint32_t allFree = DFC_LANE_GM_SWIGLU_GMM2 | (shared ? DFC_LANE_GM_SHARED_A : 0U);
    if (perCoreCombine) {
        allFree |= DFC_LANE_GM_GMM1_SWIGLU | (shared ? DFC_LANE_GM_SHARED_C : 0U);
    }
    return DfcLaneConfig{DfcDispatchLanes(allFree), DfcCombineLanes(allFree), allFree};
}

// EXEC flags for runtime specialization
constexpr uint32_t EXEC_FLAG_TRANS_B = (1U << 0);
constexpr uint32_t EXEC_FLAG_WEIGHT_NZ = (1U << 1);
constexpr uint32_t EXEC_FLAG_QUANT_MODE_1 = (1U << 2); // dynamic quant full load

} // namespace ZbalCam

#endif // ZBAL_KERNEL_DISPATCH_FFN_COMBINE_TILING_H
