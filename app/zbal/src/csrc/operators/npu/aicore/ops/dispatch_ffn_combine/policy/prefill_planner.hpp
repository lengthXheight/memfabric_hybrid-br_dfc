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

/* Prefill expert-balance planner: the AIV decision kernel that turns the
 * aggregated global count matrix into this rank's compute list, and the readers
 * the shared orchestration uses to walk that list.
 *
 * Two-level greedy plus a slot budget, run by every rank independently on the same
 * integer counts, so no communication:
 *   L1 rank water-filling: move the excess of each rank above CAP = M*topK to
 *      the idlest ranks. A receiver may be topped up by several home ranks,
 *      never beyond its own CAP deficit.
 *   Slot budget: each receiver's S prefetch slabs are shared over its senders (one
 *      each, then by quota), so no routing shape can outgrow the slab region.
 *   L2 expert slicing: per hot rank, pair the largest remaining quota with its
 *      largest expert, declining slices below TK rows and pairings that would
 *      spend more than that owner's slot budget (a dropped quota strands rows).
 *   meta[2] flags a plan that still overruns W(TK) for the host-side fail-fast
 *      gate; the slot dimension is no longer one of its causes.
 *
 * UB residency: E <= 2048 tops out near 76KB.
 *
 * Plan tables (workspace tail, written by core 0 of the AIV half):
 *   expertList[listCap][4]   {expertId, rowBase, rows, slot} per compute group,
 *                            slot -1 = home slab, >=0 = prefetch slot index
 *   listCumsum[listCap]      rowBase of each group
 *   entrySrcCnt[listCap][EP] pulled rows per source rank
 *   entrySrcOff[listCap][EP] absolute source-side row offset per source rank
 *   keepRows[epr]            rows kept at home per local expert
 *   planMeta[3]              [0]=magic [1]=listLen [2]=overflow flag
 *   listCap = epr + S.
 */

#ifndef ZBAL_DFC_POLICY_PREFILL_PLANNER_H
#define ZBAL_DFC_POLICY_PREFILL_PLANNER_H

#include "kernel_operator.h"

namespace ZbalCam {

constexpr uint32_t BALANCE_MIN_GAIN_ROWS = 256;
constexpr uint32_t BALANCE_PLAN_MAGIC = 0x5A42414Cu;
constexpr uint32_t BALANCE_ENTRY_WORDS = 4;
constexpr uint32_t BALANCE_ENTRY_WORD_EXPERT = 0;
constexpr uint32_t BALANCE_ENTRY_WORD_ROW_BASE = 1;
constexpr uint32_t BALANCE_ENTRY_WORD_ROWS = 2;
constexpr uint32_t BALANCE_ENTRY_WORD_SLOT = 3;
#if defined(ZBAL_ASCEND_NPU_A5)
constexpr uint64_t BALANCE_UB_LIMIT = 248 * 1024;
#else
constexpr uint64_t BALANCE_UB_LIMIT = 192 * 1024;
#endif
// Prefetch slot budget S: epr drains a deficit, R-1 keeps senders alive; uncapped on purpose.
CATLASS_DEVICE uint32_t BalanceSlotCnt(uint32_t R, uint32_t epr)
{
    uint32_t slots = epr;
    if (R > 1 && slots < R - 1) {
        slots = R - 1;
    }
    return slots;
}

// GM scratch carved by the device WorkspaceInfo whenever balance runs. Row and
// block strides are 32B-padded (BalanceWindowInts) so every DataCopyPad source
// address stays aligned; the padding between rows is dead space.
struct BalancePlanScratch {
    GM_ADDR srcPrefix;  // R rows of E+1 int32, row stride BalanceWindowInts(E+1)
    GM_ADDR alloc;      // R owner blocks of epr*R int32, block stride BalanceWindowInts(E)
    GM_ADDR allocMe;    // E int32: alloc column me, compacted
};

// Every window length is rounded up to 32B by BalanceWindowInts, so all offsets
// stay on the boundary the UB<->GM copy unit requires.
struct BalancePlanLayout {
    uint32_t meta;        // 8 words: [0]=magic [1]=listLen [2]=overflow, 3..7 pad (32B GM copy)
    uint32_t homeLoad;    // R
    uint32_t balance;     // R
    uint32_t quotas;      // R
    uint32_t finalLoad;   // R
    uint32_t loadAcc;     // R    stats pass: rows landing on dst d
    uint32_t foreignAcc;  // R    stats pass: foreign experts landing on dst d
    uint32_t migMatrix;   // R*R
    uint32_t slotQuota;   // R*R
    uint32_t expertCnt;   // E    column sums accumulate across streamed rank rows
    uint32_t remaining;   // epr
    uint32_t keepRows;    // epr
    uint32_t expertList;  // listCap*4
    uint32_t listCumsum;  // listCap
    uint32_t g0List;      // listCap   global row-span start per emitted entry
    uint32_t entryCum;    // listCap   rank-major emit running count per entry
    uint32_t allocWin;    // epr*R     one owner block of alloc (== E ints, R-independent)
    uint32_t winCnt;      // E         one rank row of tokenPerExpert, later allocMe
    uint32_t winSrc;      // E+1       one srcPrefix row
    uint32_t stagingSrc;  // listCap*R entry src counts, block-copied out at the end
    uint32_t stagingOff;  // listCap*R entry src offsets, same
    uint32_t totalInts;
};

// Window length rounded up to 32B: every DataCopyPad source must start on that
// boundary, and padding each length keeps every following window aligned too.
CATLASS_DEVICE uint32_t BalanceWindowInts(uint32_t ints)
{
    return (ints + 7u) & ~7u;
}

CATLASS_DEVICE GM_ADDR BalanceSrcPrefixRow(const BalancePlanScratch &scratch, uint32_t r, uint32_t E)
{
    return scratch.srcPrefix + static_cast<int64_t>(r) * BalanceWindowInts(E + 1) * sizeof(int32_t);
}

CATLASS_DEVICE GM_ADDR BalanceAllocBlock(const BalancePlanScratch &scratch, uint32_t h, uint32_t epr, uint32_t R)
{
    return scratch.alloc + static_cast<int64_t>(h) * BalanceWindowInts(epr * R) * sizeof(int32_t);
}

CATLASS_DEVICE BalancePlanLayout BalanceMakePlanLayout(uint32_t R, uint32_t epr, uint32_t slots)
{
    const uint32_t E = R * epr;
    const uint32_t listCap = epr + slots;
    BalancePlanLayout L;
    L.meta = 0;
    L.homeLoad = L.meta + 8;
    L.balance = L.homeLoad + BalanceWindowInts(R);
    L.quotas = L.balance + BalanceWindowInts(R);
    L.finalLoad = L.quotas + BalanceWindowInts(R);
    L.loadAcc = L.finalLoad + BalanceWindowInts(R);
    L.foreignAcc = L.loadAcc + BalanceWindowInts(R);
    L.migMatrix = L.foreignAcc + BalanceWindowInts(R);
    L.slotQuota = L.migMatrix + BalanceWindowInts(R * R);
    L.expertCnt = L.slotQuota + BalanceWindowInts(R * R);
    L.remaining = L.expertCnt + BalanceWindowInts(E);
    L.keepRows = L.remaining + BalanceWindowInts(epr);
    L.expertList = L.keepRows + BalanceWindowInts(epr);
    L.listCumsum = L.expertList + BalanceWindowInts(listCap * 4);
    L.g0List = L.listCumsum + BalanceWindowInts(listCap);
    L.entryCum = L.g0List + BalanceWindowInts(listCap);
    L.allocWin = L.entryCum + BalanceWindowInts(listCap);
    L.winCnt = L.allocWin + BalanceWindowInts(epr * R);
    L.winSrc = L.winCnt + BalanceWindowInts(E);
    L.stagingSrc = L.winSrc + BalanceWindowInts(E + 1);
    L.stagingOff = L.stagingSrc + BalanceWindowInts(listCap * R);
    L.totalInts = L.stagingOff + BalanceWindowInts(listCap * R);
    return L;
}

CATLASS_DEVICE void BalanceScratchLoadRow(AscendC::LocalTensor<int32_t> &ub, uint32_t ubOff, GM_ADDR gm,
                                          uint32_t ints)
{
    AscendC::GlobalTensor<int32_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(gm));
    AscendC::DataCopyExtParams cp{1, ints * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pp{false, 0U, 0U, 0U};
    AscendC::DataCopyPad(ub[ubOff], g, cp, pp);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
}

CATLASS_DEVICE void BalanceScratchStoreRow(GM_ADDR gm, AscendC::LocalTensor<int32_t> &ub, uint32_t ubOff,
                                            uint32_t ints)
{
    AscendC::GlobalTensor<int32_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(gm));
    AscendC::DataCopyParams wp{1, static_cast<uint16_t>(ints * sizeof(int32_t)), 0, 0};
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::DataCopyPad(g, ub[ubOff], wp);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
}

// L1 water-filling: migMatrix[h*R+u] += rows hot rank h migrates to receiver u.
CATLASS_DEVICE void BalanceL1WaterFilling(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L,
                                          uint32_t R, int64_t cap)
{
    // first, original load - CAP
    for (uint32_t r = 0; r < R; r++) {
        ub.SetValue(L.balance + r, ub(L.homeLoad + r) - static_cast<int32_t>(cap));
    }

    // Livelock guard: impossible for sum(balance)==0 input - each round zeroes
    for (uint32_t guardRounds = 0; guardRounds < R; guardRounds++) {
        uint32_t hotRank = 0;
        uint32_t idleRank = 0;
        for (uint32_t r = 1; r < R; r++) {
            if (ub(L.balance + r) > ub(L.balance + hotRank)) {
                hotRank = r;  // argmax
            }
            if (ub(L.balance + r) < ub(L.balance + idleRank)) {
                idleRank = r;  // argmin
            }
        }

        // hot rank already dispatched all exceed tokens
        if (ub(L.balance + hotRank) <= 0) {
            break;
        }
        // No rank below CAP left to absorb: a negative move would invert the transfer.
        if (ub(L.balance + idleRank) >= 0) {
            break;
        }

        // Cap the move at the hot rank's excess: an uncapped quota claims rows it never had.
        int32_t move = -ub(L.balance + idleRank);
        if (move > ub(L.balance + hotRank)) {
            move = ub(L.balance + hotRank);
        }
        ub.SetValue(L.migMatrix + hotRank * R + idleRank, ub(L.migMatrix + hotRank * R + idleRank) + move);
        ub.SetValue(L.balance + hotRank, ub(L.balance + hotRank) - move);
        // Keep the receiver's residual deficit: zeroing it strands capacity later hot ranks need to drain.
        ub.SetValue(L.balance + idleRank, ub(L.balance + idleRank) + move);
    }
}

// Share each receiver's slabs over its senders (one each, then largest quota-per-slab)
// so the split follows the quota, sums to S, and needs no cross-rank agreement.
CATLASS_DEVICE void BalancePlanSlotQuota(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L,
                                         uint32_t R, uint32_t slots, int64_t tk)
{
    const int32_t tkRows = static_cast<int32_t>(tk);
    for (uint32_t d = 0; d < R; d++) {
        uint32_t senders = 0;
        // Seed one slab per sender whose quota reaches a full tk slice; a sub-tk leftover
        // never pairs (L2 declines slices below TK), so it cannot bill a prefetch slab.
        for (uint32_t h = 0; h < R; h++) {
            const bool sends = ub(L.migMatrix + h * R + d) >= tkRows;
            ub.SetValue(L.slotQuota + d * R + h, sends ? 1 : 0);
            senders += sends ? 1 : 0;
        }
        if (senders == 0) {
            continue;
        }

        if (senders > slots) {
            // Ceiling-clamped grid: only the largest quotas keep a slab, the rest strand.
            for (uint32_t h = 0; h < R; h++) {
                if (ub(L.slotQuota + d * R + h) == 0) {
                    continue;
                }
                const int32_t mine = ub(L.migMatrix + h * R + d);
                uint32_t rank = 0;
                for (uint32_t o = 0; o < R; o++) {
                    const int32_t other = ub(L.migMatrix + o * R + d);
                    if (o == h || other < tkRows) {
                        continue;
                    }
                    // Ties resolve by sender index, so the ranks stay distinct.
                    if (other > mine || (other == mine && o < h)) {
                        rank++;
                    }
                }
                if (rank >= slots) {
                    ub.SetValue(L.slotQuota + d * R + h, 0);
                }
            }
            continue;
        }

        for (uint32_t step = senders; step < slots; step++) {
            uint32_t best = R;
            // Find the sender with the best quota-per-slab ratio and give it the leftover slab.
            for (uint32_t h = 0; h < R; h++) {
                const uint32_t mine = static_cast<uint32_t>(ub(L.slotQuota + d * R + h));
                if (mine == 0) {
                    continue;
                }
                if (best == R) {
                    best = h;
                    continue;
                }
                const uint32_t bestSlots = static_cast<uint32_t>(ub(L.slotQuota + d * R + best));
                // quota/(slots+1) by cross-multiplication: integer-only, so ranks agree.
                if (static_cast<int64_t>(ub(L.migMatrix + h * R + d)) * (bestSlots + 1) >
                    static_cast<int64_t>(ub(L.migMatrix + best * R + d)) * (mine + 1)) {
                    best = h;
                }
            }
            ub.SetValue(L.slotQuota + d * R + best, ub(L.slotQuota + d * R + best) + 1);
        }
    }
}

// Stream the per-rank count rows once: accumulate expertCnt in UB, write each
// rank's exclusive-prefix row to GM, then total homeLoad from expertCnt.
CATLASS_DEVICE void BalanceLoadCounts(AscendC::GlobalTensor<int32_t> &tokenPerExpert,
                                      const BalancePlanScratch &scratch, AscendC::LocalTensor<int32_t> &ub,
                                      const BalancePlanLayout &L, uint32_t R, uint32_t epr)
{
    const uint32_t E = R * epr;
    const uint32_t numPerCoreWs = ((E + 127) / 128) * 128;
    AscendC::DataCopyExtParams copyParams{1, E * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0U};
    for (uint32_t e = 0; e < E; e++) {
        ub.SetValue(L.expertCnt + e, 0);
    }
    for (uint32_t r = 0; r < R; r++) {
        AscendC::DataCopyPad(ub[L.winCnt], tokenPerExpert[r * numPerCoreWs], copyParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        ub.SetValue(L.winSrc, 0);
        for (uint32_t e = 0; e < E; e++) {
            const int32_t c = ub(L.winCnt + e);
            ub.SetValue(L.winSrc + e + 1, ub(L.winSrc + e) + c);
            ub.SetValue(L.expertCnt + e, ub(L.expertCnt + e) + c);
        }
        BalanceScratchStoreRow(BalanceSrcPrefixRow(scratch, r, E), ub, L.winSrc, E + 1);
    }
    for (uint32_t h = 0; h < R; h++) {
        int32_t load = 0;
        for (uint32_t le = 0; le < epr; le++) {
            load += ub(L.expertCnt + h * epr + le);
        }
        ub.SetValue(L.homeLoad + h, load);
    }
}

// Zero each owner block and seed its diagonal with expertCnt (the identity
// allocation every later phase mutates from), storing block by block.
CATLASS_DEVICE void BalanceSeedAlloc(const BalancePlanScratch &scratch, AscendC::LocalTensor<int32_t> &ub,
                                     const BalancePlanLayout &L, uint32_t R, uint32_t epr)
{
    const uint32_t blockInts = epr * R;
    for (uint32_t h = 0; h < R; h++) {
        for (uint32_t i = 0; i < blockInts; i++) {
            ub.SetValue(L.allocWin + i, 0);
        }
        for (uint32_t le = 0; le < epr; le++) {
            ub.SetValue(L.allocWin + le * R + h, ub(L.expertCnt + h * epr + le));
        }
        BalanceScratchStoreRow(BalanceAllocBlock(scratch, h, epr, R), ub, L.allocWin, blockInts);
    }
}

// Foreign experts this owner already holds at d; the budget caps them, so no overrun.
CATLASS_DEVICE bool BalancePairSlotsUsed(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L, uint32_t R,
                                         uint32_t epr, uint32_t d, int32_t budget)
{
    int32_t used = 0;
    for (uint32_t le = 0; le < epr; le++) {
        if (ub(L.allocWin + le * R + d) > 0) {
            used++;
            if (used >= budget) {
                return true;
            }
        }
    }
    return false;
}

// L2 quota slicing for one hot rank h over its own epr*R alloc block window.
CATLASS_DEVICE void BalanceL2Assign(const BalancePlanScratch &scratch, AscendC::LocalTensor<int32_t> &ub,
                                    const BalancePlanLayout &L, uint32_t R, uint32_t epr, uint32_t h, int64_t tk)
{
    const uint32_t blockInts = epr * R;
    BalanceScratchLoadRow(ub, L.allocWin, BalanceAllocBlock(scratch, h, epr, R), blockInts);
    for (uint32_t le = 0; le < epr; le++) {
        ub.SetValue(L.remaining + le, ub(L.expertCnt + h * epr + le));
    }
    for (uint32_t d = 0; d < R; d++) {
        ub.SetValue(L.quotas + d, ub(L.migMatrix + h * R + d));
    }
    for (uint32_t guardRounds = 0; guardRounds < R + epr; guardRounds++) {
        uint32_t d = 0;
        for (uint32_t i = 1; i < R; i++) {
            if (ub(L.quotas + i) > ub(L.quotas + d)) {
                d = i;
            }
        }

        // all receive quota <= tk, no need to slice
        if (ub(L.quotas + d) < static_cast<int32_t>(tk)) {
            break;
        }

        // Budget spent for this pair: drop the quota (reassigning breaks maxOutputSize);
        // the stranded rows surface as the overflow flag.
        if (BalancePairSlotsUsed(ub, L, R, epr, d, ub(L.slotQuota + d * R + h))) {
            ub.SetValue(L.quotas + d, 0);
            continue;
        }

        // find the hotest expert
        uint32_t le = 0;
        for (uint32_t i = 1; i < epr; i++) {
            if (ub(L.remaining + i) > ub(L.remaining + le)) {
                le = i;
            }
        }

        // hotest expert remaining < tk, no need to slice
        if (ub(L.remaining + le) < static_cast<int32_t>(tk)) {
            break;
        }

        const int32_t rem = ub(L.remaining + le);
        const int32_t quota = ub(L.quotas + d);
        const int32_t take = rem < quota ? rem : quota;
        ub.SetValue(L.allocWin + le * R + d, ub(L.allocWin + le * R + d) + take);
        ub.SetValue(L.allocWin + le * R + h, ub(L.allocWin + le * R + h) - take);
        ub.SetValue(L.remaining + le, rem - take);
        ub.SetValue(L.quotas + d, quota - take);
    }
    BalanceScratchStoreRow(BalanceAllocBlock(scratch, h, epr, R), ub, L.allocWin, blockInts);
}

// One streaming pass over the alloc blocks: finalLoad[d] and the per-dst
// foreign expert count. Owner cells may hold negatives, so loadAcc adds every
// cell unconditionally while foreign counts only positive cells.
CATLASS_DEVICE void BalanceAllocStats(const BalancePlanScratch &scratch, AscendC::LocalTensor<int32_t> &ub,
                                      const BalancePlanLayout &L, uint32_t R, uint32_t epr)
{
    const uint32_t blockInts = epr * R;
    for (uint32_t d = 0; d < R; d++) {
        ub.SetValue(L.loadAcc + d, 0);
        ub.SetValue(L.foreignAcc + d, 0);
    }
    for (uint32_t h = 0; h < R; h++) {
        BalanceScratchLoadRow(ub, L.allocWin, BalanceAllocBlock(scratch, h, epr, R), blockInts);
        for (uint32_t le = 0; le < epr; le++) {
            for (uint32_t d = 0; d < R; d++) {
                const int32_t got = ub(L.allocWin + le * R + d);
                ub.SetValue(L.loadAcc + d, ub(L.loadAcc + d) + got);
                if (got > 0 && d != h) {
                    ub.SetValue(L.foreignAcc + d, ub(L.foreignAcc + d) + 1);
                }
            }
        }
    }
}

// Keep the plan only when the billed receiver beats the busiest owner
// (BALANCE_MIN_GAIN_ROWS per foreign expert). The loadAcc values equal what a
// full alloc scan would produce, so finalLoad holds them in every path.
CATLASS_DEVICE bool BalanceMigrationPaysOff(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L,
                                            uint32_t R, int64_t maxOut)
{
    for (uint32_t d = 0; d < R; d++) {
        ub.SetValue(L.finalLoad + d, ub(L.loadAcc + d));
    }
    int32_t homeMax = 0;
    for (uint32_t r = 0; r < R; r++) {
        if (ub(L.homeLoad + r) > homeMax) {
            homeMax = ub(L.homeLoad + r);
        }
    }
    if (static_cast<int64_t>(homeMax) > maxOut) {
        // The identity plan does not fit the geometry, so migrating is not a cost decision.
        return true;
    }
    int32_t billedMax = 0;
    for (uint32_t d = 0; d < R; d++) {
        const int64_t billed = ub(L.loadAcc + d) +
                               static_cast<int64_t>(ub(L.foreignAcc + d)) * BALANCE_MIN_GAIN_ROWS;
        if (billed > billedMax) {
            billedMax = static_cast<int32_t>(billed);
        }
    }
    return billedMax < static_cast<int64_t>(homeMax);
}

// Identity fallback: alloc back to owner-diagonal blocks, finalLoad to homeLoad.
CATLASS_DEVICE void BalanceResetIdentity(const BalancePlanScratch &scratch, AscendC::LocalTensor<int32_t> &ub,
                                         const BalancePlanLayout &L, uint32_t R, uint32_t epr)
{
    BalanceSeedAlloc(scratch, ub, L, R, epr);
    for (uint32_t r = 0; r < R; r++) {
        ub.SetValue(L.finalLoad + r, ub(L.homeLoad + r));
    }
}

// Column view of alloc for me: walk the owner blocks once, gather the me
// column into the winCnt window indexed by absolute expert id, then store the
// whole compact array with one block copy.
CATLASS_DEVICE void BalanceBuildAllocMe(const BalancePlanScratch &scratch, AscendC::LocalTensor<int32_t> &ub,
                                        const BalancePlanLayout &L, uint32_t R, uint32_t epr, uint32_t me)
{
    const uint32_t E = R * epr;
    const uint32_t blockInts = epr * R;
    for (uint32_t h = 0; h < R; h++) {
        BalanceScratchLoadRow(ub, L.allocWin, BalanceAllocBlock(scratch, h, epr, R), blockInts);
        for (uint32_t le = 0; le < epr; le++) {
            ub.SetValue(L.winCnt + h * epr + le, ub(L.allocWin + le * R + me));
        }
    }
    BalanceScratchStoreRow(scratch.allocMe, ub, L.winCnt, E);
}

// build local/foreign experts token/weights/scales details, return listLen
CATLASS_DEVICE uint32_t BalanceBuildMyTables(AscendC::GlobalTensor<int32_t> &tokenPerExpert,
                                             const BalancePlanScratch &scratch,
                                             AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L,
                                             uint32_t R, uint32_t epr, uint32_t me, uint32_t slots)
{
    const uint32_t E = R * epr;
    const uint32_t homeBase = me * epr;
    const uint32_t listCap = epr + slots;
    const uint32_t blockInts = epr * R;
    const uint32_t numPerCoreWs = ((E + 127) / 128) * 128;
    for (uint32_t i = 0; i < listCap * 4; i++) {
        ub.SetValue(L.expertList + i, 0);
    }
    for (uint32_t i = 0; i < listCap; i++) {
        ub.SetValue(L.listCumsum + i, 0);
        ub.SetValue(L.g0List + i, 0);
        ub.SetValue(L.entryCum + i, 0);
    }
    for (uint32_t i = 0; i < listCap * R; i++) {
        ub.SetValue(L.stagingSrc + i, 0);
        ub.SetValue(L.stagingOff + i, 0);
    }
    for (uint32_t i = 0; i < epr; i++) {
        ub.SetValue(L.keepRows + i, 0);
    }

    // build the kept experts token/weights/scales details: me's own alloc block loads once
    uint32_t listLen = 0;
    int32_t rowBase = 0;
    BalanceScratchLoadRow(ub, L.allocWin, BalanceAllocBlock(scratch, me, epr, R), blockInts);
    for (uint32_t le = 0; le < epr; le++) {
        const int32_t kept = ub(L.allocWin + le * R + me);
        // The home slice starts after the receivers ranked below us: they own
        // the head of the expert's global row sequence.
        int32_t g0Local = 0;
        for (uint32_t d = 0; d < me; d++) {
            g0Local += ub(L.allocWin + le * R + d);
        }
        const uint32_t ent = L.expertList + listLen * 4;
        ub.SetValue(ent, static_cast<int32_t>(homeBase + le));
        ub.SetValue(ent + 1, rowBase);
        ub.SetValue(ent + 2, kept);
        ub.SetValue(ent + 3, -1);  // local weight slab marker
        ub.SetValue(L.listCumsum + listLen, rowBase);
        ub.SetValue(L.g0List + listLen, g0Local);
        ub.SetValue(L.keepRows + le, kept);
        rowBase += kept;
        listLen++;
    }

    // Foreign experts: scan the column view; g0 read from the owner block window, no single-row GM access.
    BalanceScratchLoadRow(ub, L.winCnt, scratch.allocMe, E);
    uint32_t foreignCnt = 0;
    uint32_t usedSlots = 0;
    for (uint32_t e = 0; e < E; e++) {
        const int32_t got = ub(L.winCnt + e);
        const bool isForeign = got > 0 && (e / epr) != me;
        if (!isForeign) {
            continue;
        }
        if (foreignCnt >= slots) {
            break;  // unreachable while the slot budget sums to slots; bound guard
        }
        BalanceScratchLoadRow(ub, L.allocWin, BalanceAllocBlock(scratch, e / epr, epr, R), blockInts);
        const uint32_t rowOff = (e % epr) * R;
        int32_t g0 = 0;
        for (uint32_t d = 0; d < me; d++) {
            g0 += ub(L.allocWin + rowOff + d);
        }

        // build foreign expert entry: {expertId, rowBase, rows, slot} per compute group
        const uint32_t ent = L.expertList + listLen * 4;
        ub.SetValue(ent, static_cast<int32_t>(e));
        ub.SetValue(ent + 1, rowBase);
        ub.SetValue(ent + 2, got);
        // Slot ids follow emission order; the budget bounds foreignCnt by slots.
        ub.SetValue(ent + 3, static_cast<int32_t>(usedSlots++));
        ub.SetValue(L.listCumsum + listLen, rowBase);
        ub.SetValue(L.g0List + listLen, g0);
        rowBase += got;
        foreignCnt++;
        listLen++;
    }

    // Load cnt+prefix rows once, fill each entry's staging from the cross-rank cumsum ∩ [g0,g1); staging pre-zeroed.
    AscendC::DataCopyExtParams copyParams{1, E * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0U};
    for (uint32_t r = 0; r < R; r++) {
        AscendC::DataCopyPad(ub[L.winCnt], tokenPerExpert[r * numPerCoreWs], copyParams, padParams);
        BalanceScratchLoadRow(ub, L.winSrc, BalanceSrcPrefixRow(scratch, r, E), E + 1);
        for (uint32_t idx = 0; idx < listLen; idx++) {
            const int32_t e = ub(L.expertList + idx * 4);
            const int32_t g0 = ub(L.g0List + idx);
            const int32_t g1 = g0 + ub(L.expertList + idx * 4 + 2);
            const int32_t c = ub(L.winCnt + e);
            const int32_t cum = ub(L.entryCum + idx);
            const int32_t segStart = g0 > cum ? g0 : cum;
            const int32_t segEnd = g1 < cum + c ? g1 : cum + c;
            if (segEnd > segStart) {
                ub.SetValue(L.stagingSrc + idx * R + r, segEnd - segStart);
                // Absolute source-side row of this segment; the pull and the
                // combine write-back both key off it.
                ub.SetValue(L.stagingOff + idx * R + r, ub(L.winSrc + e) + (segStart - cum));
            }
            ub.SetValue(L.entryCum + idx, cum + c);
        }
    }
    return listLen;
}

CATLASS_DEVICE void BalanceCopyTableOut(GM_ADDR tableGm, AscendC::LocalTensor<int32_t> &ub, uint32_t ubOff,
                                        uint32_t bytes)
{
    AscendC::GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tableGm));
    AscendC::DataCopyParams wParams{1, static_cast<uint16_t>(bytes), 0, 0};
    AscendC::DataCopyPad(gm, ub[ubOff], wParams);
}

// planMeta fill + UB -> GM write-out of the tables.
CATLASS_DEVICE void BalanceWritePlanTables(GM_ADDR planExpertList, GM_ADDR planListCumsum,
                                           GM_ADDR planEntrySrcCnt, GM_ADDR planEntrySrcOff,
                                           GM_ADDR planKeepRows, GM_ADDR planMeta, uint32_t R,
                                           uint32_t epr, uint32_t slots, AscendC::LocalTensor<int32_t> &ub,
                                           const BalancePlanLayout &L, uint32_t listLen)
{
    const uint32_t listCap = epr + slots;
    ub.SetValue(L.meta + 0, static_cast<int32_t>(BALANCE_PLAN_MAGIC));
    ub.SetValue(L.meta + 1, static_cast<int32_t>(listLen));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    BalanceCopyTableOut(planExpertList, ub, L.expertList, listCap * 16);
    BalanceCopyTableOut(planListCumsum, ub, L.listCumsum, listCap * 4);
    // DataCopyParams carries a 16-bit block length: listCap*R*4 must stay under 64KB.
    BalanceCopyTableOut(planEntrySrcCnt, ub, L.stagingSrc, listCap * R * 4);
    BalanceCopyTableOut(planEntrySrcOff, ub, L.stagingOff, listCap * R * 4);
    BalanceCopyTableOut(planKeepRows, ub, L.keepRows, epr * 4);
    // 8-word copy: GM DataCopy blocks must stay >= 32B; words 3..7 are padding.
    BalanceCopyTableOut(planMeta, ub, L.meta, 8 * 4);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
}

CATLASS_DEVICE void BalanceDecideAndWritePlan(AscendC::GlobalTensor<int32_t> &tokenPerExpert,
                                              AscendC::LocalTensor<int32_t> &ub, GM_ADDR planExpertList,
                                              GM_ADDR planListCumsum, GM_ADDR planEntrySrcCnt,
                                              GM_ADDR planEntrySrcOff, GM_ADDR planKeepRows,
                                              GM_ADDR planMeta, const BalancePlanScratch &scratch,
                                              uint32_t R, uint32_t epr, uint32_t me, uint32_t m,
                                              uint32_t topK, uint32_t balanceToken, uint32_t maxOut)
{
    const uint32_t slots = BalanceSlotCnt(R, epr);
    const int64_t cap = static_cast<int64_t>(m) * topK;
    const int64_t tk = balanceToken;
    const BalancePlanLayout L = BalanceMakePlanLayout(R, epr, slots);
    if (static_cast<uint64_t>(L.totalInts) * sizeof(int32_t) > BALANCE_UB_LIMIT) {
        // No plan is written - there is no fallback once balanceToken != 0.
        // The host-side UB gate rejects these launches first; defensive only.
        return;
    }

    // prepare original expert token details
    BalanceLoadCounts(tokenPerExpert, scratch, ub, L, R, epr);

    // L1 + slot budget + L2 greedy; the budget is what bounds distinct(me) by slots.
    for (uint32_t i = 0; i < R * R; i++) {
        ub.SetValue(L.migMatrix + i, 0);
    }

    BalanceL1WaterFilling(ub, L, R, cap);
    BalancePlanSlotQuota(ub, L, R, slots, tk);
    BalanceSeedAlloc(scratch, ub, L, R, epr);

    for (uint32_t h = 0; h < R; h++) {
        int32_t quotaSum = 0;
        for (uint32_t d = 0; d < R; d++) {
            quotaSum += ub(L.migMatrix + h * R + d);
        }

        // gt 0 means hot rank has some exceed tokens to send out
        if (quotaSum > 0) {
            BalanceL2Assign(scratch, ub, L, R, epr, h, tk);
        }
    }

    // Drop a migration set whose prefetch bill exceeds the critical-path saving.
    BalanceAllocStats(scratch, ub, L, R, epr);
    if (!BalanceMigrationPaysOff(ub, L, R, maxOut)) {
        BalanceResetIdentity(scratch, ub, L, R, epr);
    }

    // confirm again: post-balance per-rank load must < budget W(TK).
    bool planOverflows = false;
    for (uint32_t d = 0; d < R; d++) {
        if (ub(L.finalLoad + d) > static_cast<int32_t>(maxOut)) {
            planOverflows = true;
        }
    }
    ub.SetValue(L.meta + 2, planOverflows ? 1 : 0);

    // build the local/foreign experts token/weights/scales details and write out to GM
    BalanceBuildAllocMe(scratch, ub, L, R, epr, me);
    const uint32_t listLen = BalanceBuildMyTables(tokenPerExpert, scratch, ub, L, R, epr, me, slots);
    BalanceWritePlanTables(planExpertList, planListCumsum, planEntrySrcCnt, planEntrySrcOff,
                           planKeepRows, planMeta, R, epr, slots, ub, L, listLen);
}

CATLASS_DEVICE uint32_t BalancePlanLen(__gm__ int32_t *meta, uint32_t epr, uint32_t slots)
{
    if (static_cast<uint32_t>(meta[0]) != BALANCE_PLAN_MAGIC) {
        return epr;
    }
    const int32_t len = meta[1];
    if (len < 1 || len > static_cast<int32_t>(epr + slots)) {
        return epr;
    }
    return static_cast<uint32_t>(len);
}

CATLASS_DEVICE uint32_t BalanceEntryRows(__gm__ int32_t *ent, uint32_t g)
{
    const int32_t rows = ent[g * BALANCE_ENTRY_WORDS + BALANCE_ENTRY_WORD_ROWS];
    return rows > 0 ? static_cast<uint32_t>(rows) : 0;
}

CATLASS_DEVICE uint32_t BalanceEntryExpert(__gm__ int32_t *ent, uint32_t g)
{
    const int32_t eid = ent[g * BALANCE_ENTRY_WORDS + BALANCE_ENTRY_WORD_EXPERT];
    return eid >= 0 ? static_cast<uint32_t>(eid) : 0;
}

CATLASS_DEVICE int32_t BalanceEntrySlot(__gm__ int32_t *ent, uint32_t g)
{
    return ent[g * BALANCE_ENTRY_WORDS + BALANCE_ENTRY_WORD_SLOT];
}

CATLASS_DEVICE int64_t BalanceSlabIdx(uint32_t eid, int32_t slot, uint32_t epr)
{
    return slot >= 0 ? static_cast<int64_t>(slot) : static_cast<int64_t>(eid % epr);
}

}  // namespace ZbalCam

#endif  // ZBAL_DFC_POLICY_PREFILL_PLANNER_H
