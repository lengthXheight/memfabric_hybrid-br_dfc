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

#ifndef ZBAL_DFC_LAYOUT_H
#define ZBAL_DFC_LAYOUT_H

#include <cstddef>
#include <cstdint>

// Workspace byte arithmetic shared by adaptor, host tiling and device walk: change PayloadBytes for a new bit width.

// Device TUs need the __aicore__ qualifier; constexpr keeps them usable in static tile-size
// initializers and static_asserts (constant evaluation emits no device call).
#if defined(CATLASS_DEVICE)
#define ZBAL_DFC_LAYOUT_FN CATLASS_DEVICE constexpr
#else
#define ZBAL_DFC_LAYOUT_FN constexpr
#endif

namespace zbal {
namespace dfc {

constexpr uint32_t kW2CopyAivs = 8U;
constexpr int32_t kW2CopyChunkBytes = 8 * 1024;

// Round up to a multiple of alignment; alignment is a power of two in every call site.
ZBAL_DFC_LAYOUT_FN uint64_t AlignUpTo(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

// Workspace regions start on 512-byte boundaries.
ZBAL_DFC_LAYOUT_FN uint64_t Align512(uint64_t bytes)
{
    return AlignUpTo(bytes, 512);
}

// Row/M-tile granularity of the dispatch and UB scratch buffers.
ZBAL_DFC_LAYOUT_FN uint64_t Align256(uint64_t bytes)
{
    return AlignUpTo(bytes, 256);
}

// tokenPerExpert is split per core in 128-entry chunks.
ZBAL_DFC_LAYOUT_FN uint64_t Align128(uint64_t bytes)
{
    return AlignUpTo(bytes, 128);
}

// 4-bit weights keep a 32B-padded e8m0 scale row.
ZBAL_DFC_LAYOUT_FN uint64_t Align32(uint64_t bytes)
{
    return AlignUpTo(bytes, 32);
}

// 16-row groups of the MX e8m0 scale fractals and their 16B-padded kb rows.
ZBAL_DFC_LAYOUT_FN uint64_t Align16(uint64_t bytes)
{
    return AlignUpTo(bytes, 16);
}

// 4-bit scales pack 8 entries per group.
ZBAL_DFC_LAYOUT_FN uint64_t Align8(uint64_t bytes)
{
    return AlignUpTo(bytes, 8);
}

// 8-bit scales pack 2 entries per group.
ZBAL_DFC_LAYOUT_FN uint64_t Align2(uint64_t bytes)
{
    return AlignUpTo(bytes, 2);
}

// MX contract: one e8m0 scale per 32 elements along the contraction axis.
ZBAL_DFC_LAYOUT_FN uint64_t MxScaleBytes(uint64_t elems)
{
    return (elems + 31) / 32;
}

// Per-row e8m0 scale tensor as laid out by python: padded up to 32 bytes.
ZBAL_DFC_LAYOUT_FN uint64_t MxScaleTensorRowBytes(uint64_t scaleBytes)
{
    return Align32(scaleBytes);
}

// Per-row e8m0 scale slab inside a prefetch slot: packed in 8-byte groups.
ZBAL_DFC_LAYOUT_FN uint64_t MxScaleSlotRowBytes(uint64_t scaleBytes)
{
    return Align8(scaleBytes);
}

ZBAL_DFC_LAYOUT_FN uint64_t MxScaleTensorRow(uint64_t elems)
{
    return MxScaleTensorRowBytes(MxScaleBytes(elems));
}

ZBAL_DFC_LAYOUT_FN uint64_t MxScaleSlotRow(uint64_t elems)
{
    return MxScaleSlotRowBytes(MxScaleBytes(elems));
}

// Payload bytes for a per-element bit width: 8 for int8/fp8, 4 for weights packed two per byte.
ZBAL_DFC_LAYOUT_FN uint64_t PayloadBytes(uint64_t elems, uint32_t payloadBits)
{
    return elems * payloadBits / 8;
}

// Per-expert slab bytes: GMM1 contracts over k and produces n, GMM2 contracts over n/2.
ZBAL_DFC_LAYOUT_FN uint64_t W1SlabBytes(uint64_t k, uint64_t n, uint32_t bPayloadBits)
{
    return PayloadBytes(k, bPayloadBits) * n;
}

// SwiGLU -> GMM2 chunk progress counters: one 32B slot per chunk (device chunk count lives in const_args.hpp).
constexpr uint32_t DFC_SWIGLU_DONE_CHUNKS = 4;
constexpr uint64_t DFC_SWIGLU_DONE_BYTES = static_cast<uint64_t>(DFC_SWIGLU_DONE_CHUNKS) * 8 * sizeof(uint32_t);
// GMM2 -> Combine progress: one cache-line-isolated slot per launched AIC core holding the rounds that core retired.
// Per-core slots are what make the release safe: a shared counter has a single publisher, and no AIC-side barrier
// orders the other cores' C2 stores behind that publish (SyncAll<true> is isAIVOnly).
constexpr uint32_t DFC_GMM2_PROGRESS_STRIDE = 64;
ZBAL_DFC_LAYOUT_FN uint64_t DfcGmm2ProgressBytes(uint32_t aicNum)
{
    return static_cast<uint64_t>(aicNum) * DFC_GMM2_PROGRESS_STRIDE;
}
static_assert(DFC_GMM2_PROGRESS_STRIDE % 64 == 0, "each AIC core needs its own cache line");
constexpr uint32_t kW2Gmm1ReadyStride = 512;
// Workspace byte stride between per-copy-AIV W2 arrival counters.
constexpr uint32_t kW2ArriveStride = 512;

// Dispatch -> GMM1 row-chunk handshake: GMM1 can start on a 1024-row chunk before the rest of the group lands.
// A chunk must never split a GMM1 M-tile, so it stays a multiple of the 128/256-row official GEMM tile.
constexpr uint32_t DFC_DISPATCH_CHUNK_ROWS = 1024U;
// One 32B ready block per (plan group, row chunk), group-major; mirrors DFC_READY_FLAG_INTS in the kernel.
constexpr uint64_t DFC_DISPATCH_CHUNK_FLAG_BYTES = 32;

ZBAL_DFC_LAYOUT_FN uint64_t DfcDispatchChunkCount(uint64_t maxOutputSize)
{
    return (maxOutputSize + DFC_DISPATCH_CHUNK_ROWS - 1) / DFC_DISPATCH_CHUNK_ROWS;
}

ZBAL_DFC_LAYOUT_FN uint64_t DfcDispatchChunkBytes(uint64_t maxOutputSize, uint64_t listCap)
{
    return DfcDispatchChunkCount(maxOutputSize) * listCap * DFC_DISPATCH_CHUNK_FLAG_BYTES;
}

// Plan-entry row cap: an expert whose row span exceeds this is emitted as several plan entries (slices), so
// GMM1 retires - and SwiGLU releases - one bounded slice at a time instead of a whole hot expert. The slice
// entries of one expert share its weight slab and its prefetch slot. 0 keeps one entry per expert (the w2
// offload path keys one private w2 slot per plan group, so it keeps the unsliced layout).
constexpr uint32_t DFC_PLAN_SPLIT_ROWS = 4096U;

// Extra plan entries the slice rule can add: one per DFC_PLAN_SPLIT_ROWS rows of the whole plan. Every entry
// contributes ceil(rows / slice) - 1 extra entries and the sum of those stays within ceil(total / slice).
ZBAL_DFC_LAYOUT_FN uint32_t DfcPlanSplitAllowance(uint64_t maxOutputRows, uint32_t splitRows)
{
    return splitRows == 0 ? 0U : static_cast<uint32_t>((maxOutputRows + splitRows - 1) / splitRows);
}

// Plan-table capacity: home experts + prefetch slots + the slice allowance.
ZBAL_DFC_LAYOUT_FN uint64_t DfcPlanListCap(uint64_t expertPerRank, uint64_t slots, uint64_t maxOutputRows,
                                           uint32_t splitRows)
{
    return expertPerRank + slots + DfcPlanSplitAllowance(maxOutputRows, splitRows);
}

constexpr uint32_t DFC_RELAY_MAX_RANKS = 128;
constexpr uint32_t DFC_RELAY_MAX_TASKS = 64;
constexpr uint32_t DFC_RELAY_ROWS = 16;
constexpr uint32_t DFC_RELAY_COLS = 256;
constexpr uint32_t DFC_RELAY_PLAN_FLAG_BYTES = 64;
constexpr uint32_t DFC_RELAY_UB_OFFSET = 128 * 1024;
constexpr uint32_t DFC_RELAY_TILE_BYTES = DFC_RELAY_ROWS * DFC_RELAY_COLS * sizeof(uint16_t);
constexpr uint32_t DFC_RELAY_SIGNAL_UB_OFFSET = 192 * 1024 - 64;
static_assert(DFC_RELAY_UB_OFFSET + 2 * DFC_RELAY_TILE_BYTES <= DFC_RELAY_SIGNAL_UB_OFFSET);

struct DfcRelayTask {
    uint64_t srcOffset; // Bytes from the source rank's gmC2.
    uint64_t dstOffset; // Bytes from the destination rank's combine output.
    uint16_t group;     // GMM2 group index on the source rank.
    uint16_t expertId;  // Global expert id, including for migrated groups.
    uint32_t groupRow;
    uint32_t rows;
    uint16_t peerRank; // Helper in an outgoing task, source in an incoming task.
    uint16_t dstRank;
};
static_assert(sizeof(DfcRelayTask) == 32);

struct DfcRelayGroupProgress {
    uint32_t outgoingEnd;
    uint32_t incomingEnd;
    uint32_t ready;
};

struct alignas(64) DfcRelayPlanHeader {
    uint32_t outgoingCount;
    uint32_t incomingCount;
};
static_assert(sizeof(DfcRelayPlanHeader) == 64);

struct DfcRelayPlan {
    DfcRelayPlanHeader header;
    DfcRelayTask outgoing[DFC_RELAY_MAX_TASKS];
    DfcRelayTask incoming[DFC_RELAY_MAX_TASKS];
};
static_assert(offsetof(DfcRelayPlan, outgoing) % 64 == 0 && offsetof(DfcRelayPlan, incoming) % 64 == 0);

struct DfcRelayTransfer {
    uint32_t rows;
    uint32_t groupRow;
    uint8_t source;
    uint8_t helper;
    uint8_t destination;
};
static_assert(DFC_RELAY_MAX_RANKS <= UINT8_MAX + 1U);
static_assert(DFC_RELAY_MAX_TASKS * sizeof(DfcRelayTransfer) % 64 == 0);

struct alignas(64) DfcRelayAdaptiveDraft {
    uint32_t peakCount;
    uint32_t transferCount;
    DfcRelayGroupProgress progress;
};
static_assert(sizeof(DfcRelayAdaptiveDraft) == sizeof(DfcRelayPlanHeader));

struct DfcRelayGroup {
    uint32_t rowBase;
    uint32_t expertId;
};

struct DfcRelayRange {
    uint32_t begin; // First row within the expert group.
    uint32_t rows;
    uint32_t dstRow;
};

struct alignas(64) DfcRelaySignal {
    uint32_t c2Lo;
    uint32_t c2Hi;
    uint32_t addressPadding[6];
    uint32_t generation;
    uint32_t completedGroups;
};
constexpr uint32_t DFC_RELAY_READY_SIGNAL_OFFSET = offsetof(DfcRelaySignal, generation);
static_assert(DFC_RELAY_READY_SIGNAL_OFFSET == 32);

// Each group owns cache-line-aligned storage for its adaptive candidates.
struct DfcRelayLayout {
    ZBAL_DFC_LAYOUT_FN explicit DfcRelayLayout(uint32_t ranks) : ranks_(ranks) {}

    ZBAL_DFC_LAYOUT_FN uint64_t AdaptiveTransfers(uint32_t groupCapacity) const
    {
        return sizeof(DfcRelayPlan) + static_cast<uint64_t>(groupCapacity) * sizeof(DfcRelayAdaptiveDraft);
    }
    ZBAL_DFC_LAYOUT_FN uint32_t AdaptiveTransferStride() const
    {
        return ranks_ * DFC_RELAY_MAX_TASKS * sizeof(DfcRelayTransfer);
    }
    ZBAL_DFC_LAYOUT_FN uint64_t GroupCounts(uint32_t groupCapacity) const
    {
        return AdaptiveTransfers(groupCapacity) + static_cast<uint64_t>(groupCapacity) * AdaptiveTransferStride();
    }
    ZBAL_DFC_LAYOUT_FN uint64_t Groups(uint32_t groupCapacity) const
    {
        // One count per source rank, followed by the maximum group count.
        return GroupCounts(groupCapacity) + AlignUpTo((ranks_ + 1) * sizeof(uint32_t), 64);
    }
    ZBAL_DFC_LAYOUT_FN uint64_t Ranges(uint32_t groupCapacity) const
    {
        return Groups(groupCapacity) +
               AlignUpTo(ranks_ * static_cast<uint64_t>(groupCapacity) * sizeof(DfcRelayGroup), 64);
    }
    ZBAL_DFC_LAYOUT_FN uint64_t PlanningFlags(uint32_t groupCapacity) const
    {
        const uint64_t range_bytes = static_cast<uint64_t>(ranks_) * ranks_ * groupCapacity * sizeof(DfcRelayRange);
        return AlignUpTo(Ranges(groupCapacity) + range_bytes, DFC_RELAY_PLAN_FLAG_BYTES);
    }
    ZBAL_DFC_LAYOUT_FN uint64_t Bytes(uint32_t groupCapacity) const
    {
        // W2 copy lanes publish one input-ready slot and one slot per group.
        return Align512(PlanningFlags(groupCapacity) + (groupCapacity + 1) * DFC_RELAY_PLAN_FLAG_BYTES);
    }

private:
    uint32_t ranks_;
};

ZBAL_DFC_LAYOUT_FN uint64_t W2SlabBytes(uint64_t k, uint64_t n, uint32_t bPayloadBits)
{
    return PayloadBytes(n / 2, bPayloadBits) * k;
}

ZBAL_DFC_LAYOUT_FN uint64_t S1SlabBytes(uint64_t k, uint64_t n)
{
    return n * MxScaleSlotRow(k);
}

ZBAL_DFC_LAYOUT_FN uint64_t S2SlabBytes(uint64_t k, uint64_t n)
{
    return k * MxScaleSlotRow(n / 2);
}

} // namespace dfc
} // namespace zbal

#endif // ZBAL_DFC_LAYOUT_H
