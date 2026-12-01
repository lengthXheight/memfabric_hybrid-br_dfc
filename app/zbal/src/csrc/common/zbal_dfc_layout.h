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

// Single-writer control records occupy separate cache lines across AIC/AIV.
struct ReadySignal {
    uint32_t value;
    uint32_t padding[15];
};

struct ReadyGroup {
    uint64_t cost;
    uint64_t remaining;  // coordinator-owned count of unacknowledged tasks
    uint32_t rowBase;
    uint32_t rows;
    uint32_t expert;
    int32_t slot;
    uint32_t order;      // group ID at this priority position
    uint32_t hot;
    uint32_t padding[6];
};

struct ReadySegment {
    uint32_t srcRow;
    uint32_t dstRow;
    uint32_t rows;
};

struct ReadyTask {
    uint64_t byteOffset;
    uint32_t sequence;
    uint32_t group;
    uint32_t kind;       // 0 = token rows, 1..4 = W1/S1/W2/S2, 5 = stop
    uint32_t source;
    uint32_t srcRow;
    uint32_t dstRow;
    uint32_t length;     // rows for tokens, bytes for weights
    uint32_t padding[7];
};

static_assert(sizeof(ReadyGroup) == 64 && sizeof(ReadyTask) == 64 && sizeof(ReadySignal) == 64);

struct ReadyLayout {
    uint64_t groups;
    uint64_t segments;
    uint64_t mail;
    uint64_t ack;
    uint64_t pulled;
    uint64_t done;
    uint64_t rounds;
    uint64_t retired;
    uint64_t bytes;
};

ZBAL_DFC_LAYOUT_FN ReadyLayout MakeReadyLayout(uint64_t groups, uint32_t ranks, uint32_t aivs)
{
    ReadyLayout l{};
    l.groups = sizeof(ReadySignal);  // first word holds the number of non-empty groups
    l.segments = l.groups + groups * sizeof(ReadyGroup);
    l.mail = Align512(l.segments + groups * ranks * sizeof(ReadySegment));
    l.ack = l.mail + aivs * sizeof(ReadyTask);
    l.pulled = l.ack + aivs * sizeof(ReadySignal);
    l.done = l.pulled + groups * sizeof(ReadySignal);
    l.rounds = l.done + groups * sizeof(ReadySignal);
    l.retired = l.rounds + groups * sizeof(ReadySignal);
    l.bytes = Align512(l.retired + (aivs / 2) * sizeof(ReadySignal));
    return l;
}

ZBAL_DFC_LAYOUT_FN uint64_t ReadyScheduleBytes(uint64_t groups, uint32_t ranks, uint32_t aivs)
{
    return MakeReadyLayout(groups, ranks, aivs).bytes;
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

// Balance plan table entry {expertId, rowBase, rows, slot}: slot -1 marks a home expert.
constexpr uint32_t DFC_PLAN_ENTRY_WORDS = 4;
constexpr uint32_t DFC_PLAN_ENTRY_SLOT = 3;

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
