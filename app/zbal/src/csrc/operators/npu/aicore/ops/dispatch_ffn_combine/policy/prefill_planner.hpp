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

// Plan tables (workspace tail): expertList[listCap][4] {eid,rowBase,rows,slot}, slot -1 = home, listCap = epr + S.

#ifndef ZBAL_DFC_POLICY_PREFILL_PLANNER_H
#define ZBAL_DFC_POLICY_PREFILL_PLANNER_H

#include "kernel_operator.h"

namespace ZbalCam {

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
// Prefetch slot budget S = how many foreign experts this rank may hold at once. The launch carries the provable
// forced-migration worst case (EnvHelper::DfcBalanceSlotCnt), and plan tables plus prefetch slabs size from it.

// Every window offset is rounded up to 32B by BalanceWindowInts; the whole plan working set lives in UB.
struct BalancePlanLayout {
    uint32_t meta;               // 8 words: [0]=magic [1]=listLen [2]=overflow, 3..7 pad (32B GM copy)
    uint32_t listCap;            // epr + slots + slice allowance: emitted entries never exceed it
    uint32_t homeLoad;           // R
    uint32_t balance;            // R
    uint32_t maxLoadBeforeSlice; // R    largest load that leaves room for one incoming slice
    uint32_t finalLoad;          // R
    uint32_t loadAcc;            // R    stats pass: rows landing on dst d
    uint32_t migMatrix;          // R*R
    uint32_t slotQuota;          // R*R
    uint32_t expertCnt;          // E    column sums accumulate across streamed rank rows
    uint32_t remaining;          // epr
    uint32_t keepRows;           // epr
    uint32_t expertList;         // listCap*4
    uint32_t listCumsum;         // listCap
    uint32_t g0List;             // listCap   global row-span start per emitted entry
    uint32_t allocAll;           // R*E       the whole alloc matrix, one owner block per rank back to back
    uint32_t prefixAll;          // R*(E+1)   every rank's exclusive prefix row, back to back
    uint32_t allocMe;            // E         alloc column me, compacted
    uint32_t acc32;              // 32        vector accumulator for the column sums
    uint32_t stagingSrc;         // listCap*R entry src counts, block-copied out at the end
    uint32_t stagingOff;         // listCap*R entry src offsets, same
    uint32_t entryScratch;       // listCap*4 candidates {eid, rows, g0, slot} before the ready sort
    uint32_t entryReady;         // listCap   largest source contribution per candidate
    uint32_t entryOrder;         // listCap   sorted candidate indices
    uint32_t entryUsed;          // listCap   selection-sort taken flags
    uint32_t totalInts;
};

// Rounds window length to 32B: keeps every window offset on the UB copy boundary.
CATLASS_DEVICE uint32_t BalanceWindowInts(uint32_t ints)
{
    return (ints + 7u) & ~7u;
}

CATLASS_DEVICE BalancePlanLayout BalanceMakePlanLayout(uint32_t R, uint32_t epr, uint32_t slots, uint32_t listCap)
{
    const uint32_t E = R * epr;
    BalancePlanLayout L;
    L.meta = 0;
    L.listCap = listCap;
    L.homeLoad = L.meta + 8;
    L.balance = L.homeLoad + BalanceWindowInts(R);
    L.maxLoadBeforeSlice = L.balance + BalanceWindowInts(R);
    L.finalLoad = L.maxLoadBeforeSlice + BalanceWindowInts(R);
    L.loadAcc = L.finalLoad + BalanceWindowInts(R);
    L.migMatrix = L.loadAcc + BalanceWindowInts(R);
    L.slotQuota = L.migMatrix + BalanceWindowInts(R * R);
    L.expertCnt = L.slotQuota + BalanceWindowInts(R * R);
    L.remaining = L.expertCnt + BalanceWindowInts(E);
    L.keepRows = L.remaining + BalanceWindowInts(epr);
    L.expertList = L.keepRows + BalanceWindowInts(epr);
    L.listCumsum = L.expertList + BalanceWindowInts(listCap * 4);
    L.g0List = L.listCumsum + BalanceWindowInts(listCap);
    L.allocAll = L.g0List + BalanceWindowInts(listCap);
    L.prefixAll = L.allocAll + BalanceWindowInts(R * E);
    L.allocMe = L.prefixAll + BalanceWindowInts(static_cast<uint32_t>(R * (E + 1)));
    L.acc32 = L.allocMe + BalanceWindowInts(E);
    L.stagingSrc = L.acc32 + BalanceWindowInts(32);
    L.stagingOff = L.stagingSrc + BalanceWindowInts(listCap * R);
    L.entryScratch = L.stagingOff + BalanceWindowInts(listCap * R);
    L.entryReady = L.entryScratch + BalanceWindowInts(listCap * 4);
    L.entryOrder = L.entryReady + BalanceWindowInts(listCap);
    L.entryUsed = L.entryOrder + BalanceWindowInts(listCap);
    L.totalInts = L.entryUsed + BalanceWindowInts(listCap);
    return L;
}

// Load every rank's count row in one bulk copy, then build expertCnt and each rank's exclusive prefix in UB.
CATLASS_DEVICE void BalanceLoadCounts(AscendC::GlobalTensor<int32_t> &tokenPerExpert, AscendC::LocalTensor<int32_t> &ub,
                                      const BalancePlanLayout &L, uint32_t R, uint32_t epr)
{
    const uint32_t E = R * epr;
    const uint32_t numPerCoreWs = ((E + 127) / 128) * 128;
    AscendC::DataCopyExtParams copyParams{1, E * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0U};
    // E is a multiple of 128 in every shipped config, so the rank rows are adjacent: one copy covers them all.
    // The rows land in allocAll, which SeedAlloc zeroes right after this pass consumes them.
    if (numPerCoreWs == E) {
        AscendC::DataCopyExtParams allParams{1, R * E * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(ub[L.allocAll], tokenPerExpert[0], allParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    } else {
        for (uint32_t r = 0; r < R; r++) {
            AscendC::DataCopyPad(ub[L.allocAll + r * E], tokenPerExpert[r * numPerCoreWs], copyParams, padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        }
    }
    // Column sums with one vector add per rank.
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Duplicate(ub[L.expertCnt], 0, static_cast<int32_t>(E));
    for (uint32_t r = 0; r < R; ++r) {
        AscendC::Add(ub[L.expertCnt], ub[L.expertCnt], ub[L.allocAll + r * E], static_cast<int32_t>(E));
        AscendC::PipeBarrier<PIPE_V>();
    }
    // Exclusive prefix per rank; the running sum stays in a register, so the loop is read + add + store.
    for (uint32_t r = 0; r < R; ++r) {
        int32_t run = 0;
        ub.SetValue(L.prefixAll + r * (E + 1), 0);
        for (uint32_t e = 0; e < E; ++e) {
            run += ub(L.allocAll + r * E + e);
            ub.SetValue(L.prefixAll + r * (E + 1) + e + 1, run);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (uint32_t h = 0; h < R; h++) {
        int32_t load = 0;
        for (uint32_t le = 0; le < epr; le++) {
            load += ub(L.expertCnt + h * epr + le);
        }
        ub.SetValue(L.homeLoad + h, load);
    }
}

// Zero the whole alloc matrix and seed each owner diagonal with expertCnt: the identity allocation later phases mutate.
CATLASS_DEVICE void BalanceSeedAlloc(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L, uint32_t R,
                                     uint32_t epr)
{
    const uint32_t blockInts = epr * R;
    // The matrix still holds the count rows (and any L2 pass writes): drain the scalar pipe, then clear with one vector op.
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::Duplicate(ub[L.allocAll], 0, static_cast<int32_t>(R * blockInts));
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (uint32_t h = 0; h < R; h++) {
        for (uint32_t le = 0; le < epr; le++) {
            ub.SetValue(L.allocAll + h * blockInts + le * R + h, ub(L.expertCnt + h * epr + le));
        }
    }
}

// Two-phase placement. Phase 1 is the iterative hottest-first heuristic, bounded only by the expert's own ceiling
// (every (rank, expert) pair sheds at most once, so R * epr expert migrations is the natural stop):
//   * each round re-picks the hottest rank by CURRENT load; the loop ends once no rank carries at least the
//     hotness gate (ZBAL_DFC_BALANCE_GATE_PERMILLE, default 110% of the group average), so a shedder that cooled
//     down hands the turn to the next hot rank (or keeps it and sheds its next-hot expert);
//   * a mover sheds from its hottest not-yet-migrated expert that can spare at least one row; every expert
//     migrates at most once, so the loop terminates after at most R * epr successful migrations;
//   * cap = integer average of the no-migration home load; a receiver never exceeds its own maxOutputSize. The mean
//     keeps the plan from building a new straggler, which is what a higher ceiling was measured to do;
//   * the expert keeps kLocalMin rows at home and hands the rest out as kCopyRows-row slices, the last slice clipped
//     to the receiver's remaining room and the expert's remaining movable rows;
//   * a receiver may take a partial last slice as long as it stays within its Phase-1 ceiling and its own
//     maxOutputSize, including slices from earlier rounds. It needs a free prefetch slot (a receiver that already
//     holds the expert needs none) and may accumulate several slices of the same expert into one plan entry. The
//     least loaded eligible rank goes first (ties by rank index). When none is eligible, the rows stay home.
// Phase 2 then enforces the per-rank workspace ceiling maxOutputSize, which is hard and budget-agnostic: while
// some rank still exceeds it, its hottest expert keeps being sliced to the least loaded receiver with room, one
// batch-scaled copyRows = average/epr slice per step. A receiver already holding the expert needs no new prefetch
// slot; a new one must stay inside the slot budget. A mover always keeps one row of an expert, so every compute
// group stays non-empty. Rows are moved, never truncated: if the ceiling cannot be met the overflow flag is raised.
CATLASS_DEVICE void BalanceCopyPlacement(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L, uint32_t R,
                                         uint32_t epr, uint32_t slots, uint32_t sliceRows, uint32_t localMin,
                                         uint32_t gatePermille, const uint32_t *rankMaxOutputRows, bool &overflow)
{
    // Slice width and the home floor come from the launcher (ZBAL_DFC_BALANCE_COPY_ROWS / _LOCAL_MIN); a narrower
    // slice spreads one hot expert over more receivers and quantises the residual load less coarsely. The outlier
    // gate comes from ZBAL_DFC_BALANCE_GATE_PERMILLE (default 110% of the group mean).
    const int32_t kLocalMin = static_cast<int32_t>(localMin);
    const int32_t kCopyRows = static_cast<int32_t>(sliceRows == 0 ? 2048U : sliceRows);
    // Migration gate in permille of the group average (ZBAL_DFC_BALANCE_GATE_PERMILLE): 1100 = a mover must carry
    // >= 110% of the mean. A stricter gate stops spending weight slabs once the remaining skew is small.
    const int64_t kHotGatePermille = gatePermille == 0 ? 1100 : static_cast<int64_t>(gatePermille);
    const uint32_t E = R * epr;
    const uint32_t blockInts = epr * R;

    // Running load per rank, seeded with the no-migration load; the group total also feeds the outlier gate.
    int64_t loadSum = 0;
    for (uint32_t r = 0; r < R; r++) {
        ub.SetValue(L.loadAcc + r, ub(L.homeLoad + r));
        loadSum += ub(L.homeLoad + r);
    }
    const uint32_t average = static_cast<uint32_t>(loadSum / R);

    // Placement scratch reuses idle plan windows: tried[E] in allocMe (BalanceBuildAllocMe refills it after this
    // pass), foreignCnt[R] in the first R words of slotQuota (BalanceBuildMyTables parks its scratch there later).
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::Duplicate(ub[L.allocMe], 0, static_cast<int32_t>(E));
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (uint32_t d = 0; d < R; d++) {
        // Phase-1 receiver ceiling: the group mean, never past this rank's own workspace ceiling. Staying at the
        // mean is what keeps a receiver from becoming the next straggler.
        const uint32_t capRows = rankMaxOutputRows[d] < average ? rankMaxOutputRows[d] : average;
        // The ceiling itself: any remaining room admits a partial last slice, so no capacity is wasted.
        ub.SetValue(L.maxLoadBeforeSlice + d, static_cast<int32_t>(capRows));
        ub.SetValue(L.slotQuota + d, 0);
    }

    // Every (mover, expert) pair sheds at most once, so R * epr is the planner's own migration ceiling; the hotness
    // gate below is what actually stops it earlier.
    const uint32_t expertCeiling = R * epr;
    uint32_t migrated = 0;
    while (migrated < expertCeiling && slots > 0 && loadSum > 0) {
        // Stop if no rank has load room for at least one row; a layer of slices of an expert a rank already holds
        // needs no extra prefetch slot, so only the load room matters here.
        bool anyReceiver = false;
        for (uint32_t d = 0; d < R; d++) {
            if (ub(L.loadAcc + d) < ub(L.maxLoadBeforeSlice + d)) {
                anyReceiver = true;
                break;
            }
        }
        if (!anyReceiver) {
            break;
        }
        // Hottest rank by current load that passes the outlier gate and owns an untouched expert able to shed at
        // least one row; ties keep the lower rank/expert index so every rank derives the same plan.
        uint32_t mover = R;
        uint32_t hotExpert = 0;
        for (uint32_t m = 0; m < R; m++) {
            if (static_cast<int64_t>(ub(L.loadAcc + m)) * static_cast<int64_t>(R) * 1000 < loadSum * kHotGatePermille) {
                continue;
            }
            uint32_t le = epr;
            int32_t hotRows = kLocalMin;
            for (uint32_t e = 0; e < epr; e++) {
                const uint32_t eid = m * epr + e;
                const int32_t n = ub(L.expertCnt + eid);
                if (ub(L.allocMe + eid) == 0 && n > hotRows) {
                    hotRows = n;
                    le = e;
                }
            }
            if (le < epr && (mover == R || ub(L.loadAcc + m) > ub(L.loadAcc + mover))) {
                mover = m;
                hotExpert = le;
            }
        }
        if (mover == R) {
            break;
        }
        // Mark tried even when no slice lands: every expert is attempted at most once, which bounds the loop.
        // A failed expert is not retried even if later rounds free up receiver capacity (heuristic, keeps the
        // plan deterministic and the selection spin-free).
        ub.SetValue(L.allocMe + mover * epr + hotExpert, 1);
        const uint32_t win = L.allocAll + mover * blockInts;
        int32_t left = ub(L.expertCnt + mover * epr + hotExpert) - kLocalMin;
        bool moved = false;
        while (left > 0) {
            // Least loaded receiver that stays within cap and still owns a free prefetch slot or already holds a
            // slice of this expert; ties by index. A receiver may accumulate several slices of the same expert into
            // one plan entry (one prefetch slot), which is how forced migration already moves.
            // A receiver that already holds the expert wins even when a colder rank exists: one prefetched slab then
            // serves every row that expert sends here.
            uint32_t best = R;
            uint32_t bestHeld = R;
            for (uint32_t d = 0; d < R; d++) {
                const bool holds = ub(win + hotExpert * R + d) != 0;
                const bool slotOk = holds || ub(L.slotQuota + d) < static_cast<int32_t>(slots);
                if (d == mover || !slotOk || ub(L.loadAcc + d) >= ub(L.maxLoadBeforeSlice + d)) {
                    continue;
                }
                if (holds) {
                    if (bestHeld == R || ub(L.loadAcc + d) < ub(L.loadAcc + bestHeld)) {
                        bestHeld = d;
                    }
                } else if (best == R || ub(L.loadAcc + d) < ub(L.loadAcc + best)) {
                    best = d;
                }
            }
            const uint32_t pick = bestHeld != R ? bestHeld : best;
            if (pick == R) {
                break; // no receiver left that may take rows: stop shedding this expert
            }
            // Full slice unless the receiver's remaining room or the expert's movable rows are smaller: the last
            // slice may be partial, so a receiver's capacity is not left unused.
            int32_t take = kCopyRows;
            const int32_t room = ub(L.maxLoadBeforeSlice + pick) - ub(L.loadAcc + pick);
            take = take < room ? take : room;
            take = take < left ? take : left;
            const bool fresh = ub(win + hotExpert * R + pick) == 0;
            ub.SetValue(win + hotExpert * R + pick, ub(win + hotExpert * R + pick) + take);
            // The home keep cell starts at the full row count (SeedAlloc) and shrinks slice by slice.
            ub.SetValue(win + hotExpert * R + mover, ub(win + hotExpert * R + mover) - take);
            if (fresh) {
                ub.SetValue(L.slotQuota + pick, ub(L.slotQuota + pick) + 1);
            }
            ub.SetValue(L.loadAcc + pick, ub(L.loadAcc + pick) + take);
            ub.SetValue(L.loadAcc + mover, ub(L.loadAcc + mover) - take);
            left -= take;
            moved = true;
        }
        if (moved) {
            migrated++;
        }
    }

    // Phase 2 (forced): the per-rank maxOutputSize is a hard ceiling, not a hint. While some rank still holds
    // more rows than its ceiling, its hottest expert is sliced into the least loaded receiver with room, one
    // batch-scaled slice per step, so the rows spread over the low-load ranks instead of piling onto one of them.
    // A receiver that already holds the expert costs no new prefetch slot; a new one has to fit the slot budget
    // (slotQuota already counts the distinct foreign experts phase 1 placed). Rows are only moved, never dropped;
    // every choice is group-wide data with an index tie-break, so all ranks derive the same plan.
    int32_t copyRows = static_cast<int32_t>(average / epr);
    if (copyRows <= 0) {
        copyRows = 1; // fewer picks than experts: keep the slice well-defined
    }
    // A slice is copyRows rows, so total rows / copyRows (= R * epr at the mean) bounds the steps; the extra
    // headroom covers the steps a full receiver or a drained expert cuts short.
    const uint32_t forcedIters = 2U * R * epr;
    for (uint32_t iter = 0; iter < forcedIters; ++iter) {
        uint32_t m = R;
        for (uint32_t d = 0; d < R; d++) {
            const int64_t load = ub(L.loadAcc + d);
            if (load > static_cast<int64_t>(rankMaxOutputRows[d]) &&
                (m == R || load > static_cast<int64_t>(ub(L.loadAcc + m)))) {
                m = d;
            }
        }
        if (m == R) {
            break; // every rank fits its ceiling
        }
        const uint32_t mWin = L.allocAll + m * blockInts;
        uint32_t hotExpert = 0;
        int32_t hotRows = -1;
        for (uint32_t le = 0; le < epr; le++) {
            const int32_t n = ub(mWin + le * R + m);
            if (n > hotRows) {
                hotRows = n;
                hotExpert = le;
            }
        }
        // A move leaves one row at home, so the expert still forms a non-empty compute group.
        if (hotRows <= 1) {
            break;
        }
        const int64_t need = static_cast<int64_t>(ub(L.loadAcc + m)) - static_cast<int64_t>(rankMaxOutputRows[m]);
        // Least loaded receiver that has room; ties go to one already holding this expert (no new slot), then to
        // the lower index.
        uint32_t best = R;
        for (uint32_t d = 0; d < R; d++) {
            if (d == m || static_cast<int64_t>(rankMaxOutputRows[d]) - ub(L.loadAcc + d) <= 0) {
                continue;
            }
            const bool holds = ub(mWin + hotExpert * R + d) > 0;
            if (!holds && ub(L.slotQuota + d) >= static_cast<int32_t>(slots)) {
                continue; // out of prefetch slots for a new foreign expert
            }
            if (best != R) {
                const bool better =
                    ub(L.loadAcc + d) < ub(L.loadAcc + best) ||
                    (ub(L.loadAcc + d) == ub(L.loadAcc + best) && holds && ub(mWin + hotExpert * R + best) == 0);
                if (!better) {
                    continue;
                }
            }
            best = d;
        }
        if (best == R) {
            break; // nothing left to move: the ceiling scan below flags the launch
        }
        // One batch-scaled slice per step, capped by what the mover still needs to shed, the receiver's room and
        // the rows the expert keeps at home.
        int64_t take = copyRows;
        const int64_t room = static_cast<int64_t>(rankMaxOutputRows[best]) - ub(L.loadAcc + best);
        take = take < need ? take : need;
        take = take < room ? take : room;
        if (take > static_cast<int64_t>(hotRows) - 1) {
            take = static_cast<int64_t>(hotRows) - 1;
        }
        const bool fresh = ub(mWin + hotExpert * R + best) == 0;
        ub.SetValue(mWin + hotExpert * R + best, ub(mWin + hotExpert * R + best) + static_cast<int32_t>(take));
        ub.SetValue(mWin + hotExpert * R + m, hotRows - static_cast<int32_t>(take));
        ub.SetValue(L.loadAcc + best, ub(L.loadAcc + best) + static_cast<int32_t>(take));
        ub.SetValue(L.loadAcc + m, ub(L.loadAcc + m) - static_cast<int32_t>(take));
        if (fresh) {
            ub.SetValue(L.slotQuota + best, ub(L.slotQuota + best) + 1);
        }
    }

    overflow = false;
    for (uint32_t d = 0; d < R; d++) {
        if (static_cast<uint32_t>(ub(L.loadAcc + d)) > rankMaxOutputRows[d]) {
            overflow = true;
        }
    }
}

// Column view of alloc for me: gather the me column of every owner block into allocMe, indexed by absolute expert id.
CATLASS_DEVICE void BalanceBuildAllocMe(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L, uint32_t R,
                                        uint32_t epr, uint32_t me)
{
    const uint32_t blockInts = epr * R;
    for (uint32_t h = 0; h < R; h++) {
        const uint32_t win = L.allocAll + h * blockInts;
        for (uint32_t le = 0; le < epr; le++) {
            ub.SetValue(L.allocMe + h * epr + le, ub(win + le * R + me));
        }
    }
}

// The dispatch order uses each candidate's largest source contribution, computed once from [g0, g1).
CATLASS_DEVICE int32_t BalanceEntryReadyRows(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L, uint32_t e,
                                             int32_t g0, int32_t rows, uint32_t R, uint32_t E)
{
    const int32_t g1 = g0 + rows;
    int32_t cum = 0;
    int32_t ready = 0;
    for (uint32_t r = 0; r < R; r++) {
        const uint32_t prefixRow = L.prefixAll + r * (E + 1);
        const int32_t c = ub(prefixRow + e + 1) - ub(prefixRow + e);
        const int32_t segStart = g0 > cum ? g0 : cum;
        const int32_t segEnd = g1 < cum + c ? g1 : cum + c;
        if (segEnd - segStart > ready) {
            ready = segEnd - segStart;
        }
        cum += c;
    }
    return ready;
}

// Selection sort over [lo,hi): emit the candidate whose largest per-source row count is smallest, i.e. the group
// whose slowest source needs to deliver the fewest rows on its own. No cross-entry accumulation, so the key is the
// static per-group max. Big groups land behind the light ones and their pull overlaps their GMM1. Ties keep the
// lower candidate index, so the plan stays deterministic.
CATLASS_DEVICE void BalanceSortEntries(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L, uint32_t lo,
                                       uint32_t hi)
{
    for (uint32_t p = lo; p < hi; p++) {
        uint32_t best = hi;
        int32_t bestReady = 0;
        for (uint32_t c = lo; c < hi; c++) {
            if (ub(L.entryUsed + c) != 0) {
                continue;
            }
            const int32_t ready = ub(L.entryReady + c);
            if (best == hi || ready < bestReady) {
                bestReady = ready;
                best = c;
            }
        }
        ub.SetValue(L.entryUsed + best, 1);
        ub.SetValue(L.entryOrder + p, static_cast<int32_t>(best));
    }
}

// build local/foreign experts token/weights/scales details, return listLen
CATLASS_DEVICE uint32_t BalanceBuildMyTables(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L, uint32_t R,
                                             uint32_t epr, uint32_t me, uint32_t slots, uint32_t splitRows)
{
    const uint32_t E = R * epr;
    const uint32_t homeBase = me * epr;
    const uint32_t listCap = L.listCap;
    const uint32_t blockInts = epr * R;
    // One vector clear per table; stale UB contents from earlier stages must not leak into the emitted plan.
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::Duplicate(ub[L.expertList], 0, static_cast<int32_t>(BalanceWindowInts(listCap * 4)));
    AscendC::Duplicate(ub[L.listCumsum], 0, static_cast<int32_t>(BalanceWindowInts(listCap)));
    AscendC::Duplicate(ub[L.g0List], 0, static_cast<int32_t>(BalanceWindowInts(listCap)));
    AscendC::Duplicate(ub[L.stagingSrc], 0, static_cast<int32_t>(BalanceWindowInts(listCap * R)));
    AscendC::Duplicate(ub[L.stagingOff], 0, static_cast<int32_t>(BalanceWindowInts(listCap * R)));
    AscendC::Duplicate(ub[L.keepRows], 0, static_cast<int32_t>(BalanceWindowInts(epr)));
    AscendC::Duplicate(ub[L.entryScratch], 0, static_cast<int32_t>(BalanceWindowInts(listCap * 4)));
    AscendC::Duplicate(ub[L.entryOrder], 0, static_cast<int32_t>(BalanceWindowInts(listCap)));
    AscendC::Duplicate(ub[L.entryUsed], 0, static_cast<int32_t>(BalanceWindowInts(listCap)));
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    // Foreign experts: scan the column view first and park {eid, rows} in the now-idle migMatrix/slotQuota
    // scratch. They are emitted after every local entry, so a receiver runs its own experts' GMM1/GMM2 first and
    // the migrated expert's GMM1/GMM2 last.
    uint32_t foreignCnt = 0;
    for (uint32_t e = 0; e < E; e++) {
        const int32_t got = ub(L.allocMe + e);
        const bool isForeign = got > 0 && (e / epr) != me;
        if (!isForeign) {
            continue;
        }
        if (foreignCnt >= slots) {
            break; // unreachable while the slot budget sums to slots; bound guard
        }
        ub.SetValue(L.migMatrix + foreignCnt, static_cast<int32_t>(e));
        ub.SetValue(L.slotQuota + foreignCnt, got);
        foreignCnt++;
    }

    // Park every candidate in entryScratch {eid, rows, g0, slot}: locals first (slot -1), then foreign experts in
    // scan order. keepRows stays indexed by the local expert id, so it is independent of the emission order.
    const uint32_t myWin = L.allocAll + me * blockInts;
    uint32_t candCnt = 0;
    for (uint32_t le = 0; le < epr; le++) {
        const int32_t kept = ub(myWin + le * R + me);
        // Home slice starts after receivers ranked below us: they own the head of the expert's global row sequence.
        int32_t g0Local = 0;
        for (uint32_t d = 0; d < me; d++) {
            g0Local += ub(myWin + le * R + d);
        }
        ub.SetValue(L.entryScratch + candCnt * 4 + 0, static_cast<int32_t>(homeBase + le));
        ub.SetValue(L.entryScratch + candCnt * 4 + 1, kept);
        ub.SetValue(L.entryScratch + candCnt * 4 + 2, g0Local);
        ub.SetValue(L.entryScratch + candCnt * 4 + 3, -1); // local weight slab marker
        ub.SetValue(L.keepRows + le, kept);
        ub.SetValue(L.entryReady + candCnt, BalanceEntryReadyRows(ub, L, homeBase + le, g0Local, kept, R, E));
        candCnt++;
    }
    for (uint32_t f = 0; f < foreignCnt; f++) {
        const uint32_t e = static_cast<uint32_t>(ub(L.migMatrix + f));
        const int32_t got = ub(L.slotQuota + f);
        const uint32_t ownerWin = L.allocAll + (e / epr) * blockInts;
        const uint32_t rowOff = (e % epr) * R;
        int32_t g0 = 0;
        for (uint32_t d = 0; d < me; d++) {
            g0 += ub(ownerWin + rowOff + d);
        }
        ub.SetValue(L.entryScratch + candCnt * 4 + 0, static_cast<int32_t>(e));
        ub.SetValue(L.entryScratch + candCnt * 4 + 1, got);
        ub.SetValue(L.entryScratch + candCnt * 4 + 2, g0);
        ub.SetValue(L.entryScratch + candCnt * 4 + 3, static_cast<int32_t>(f)); // slot id: foreign scan order
        ub.SetValue(L.entryReady + candCnt, BalanceEntryReadyRows(ub, L, e, g0, got, R, E));
        candCnt++;
    }

    // Emit locals first and foreign experts last, so a receiver runs its own experts' GMM1/GMM2 first and the
    // migrated expert's last. Inside each run the order is ready-ascending: light groups start while a big group
    // is still being pulled, so its latency hides behind their GEMM.
    BalanceSortEntries(ub, L, 0, epr);
    BalanceSortEntries(ub, L, epr, candCnt);
    // Light tail: ready-ascending keeps the heavy pulls behind the first light groups, but it also leaves the
    // heaviest entry as the plan's last group - exactly the group whose GMM1 tail gates SwiGLU's last chunk and
    // whose rows then gate the GMM2/Combine tail. Rotate the lightest local to the very end: the head keeps a
    // (now second-lightest) local, and the tail becomes a small local entry with no weight-slab copy. The plan
    // tables below all key off entryOrder, so the permutation stays consistent.
    if (epr > 1 && candCnt > 1) {
        const int32_t lightestLocal = ub(L.entryOrder);
        for (uint32_t pos = 0; pos + 1 < candCnt; ++pos) {
            ub.SetValue(L.entryOrder + pos, ub(L.entryOrder + pos + 1));
        }
        ub.SetValue(L.entryOrder + candCnt - 1, lightestLocal);
    }

    uint32_t listLen = 0;
    int32_t rowBase = 0;
    for (uint32_t pos = 0; pos < candCnt; pos++) {
        const uint32_t c = static_cast<uint32_t>(ub(L.entryOrder + pos));
        const int32_t e = ub(L.entryScratch + c * 4 + 0);
        const int32_t rows = ub(L.entryScratch + c * 4 + 1);
        const int32_t g0 = ub(L.entryScratch + c * 4 + 2);
        const int32_t slot = ub(L.entryScratch + c * 4 + 3);
        if (listLen >= listCap) {
            break; // unreachable while DfcPlanListCap's allowance covers the split
        }
        // Slice an oversized expert into contiguous row ranges: same expert and slot, g0 advanced by the rows
        // already emitted, so GMM1 retires (and SwiGLU releases) one bounded slice at a time. splitRows == 0
        // keeps one entry per expert.
        uint32_t slice = splitRows;
        if (slice == 0 || rows <= static_cast<int32_t>(slice)) {
            slice = static_cast<uint32_t>(rows > 0 ? rows : 1);
        }
        // Never overrun the table: enlarge the slice when the remaining entry budget is tight (dead while the
        // allowance holds; kept so a bad geometry cannot corrupt the plan).
        const uint32_t room = listCap - listLen;
        if ((static_cast<uint32_t>(rows) + slice - 1) / slice > room) {
            slice = (static_cast<uint32_t>(rows) + room - 1) / room;
            if (slice == 0) {
                slice = 1;
            }
        }
        int32_t emitted = 0;
        do {
            int32_t take = rows - emitted;
            if (take > static_cast<int32_t>(slice)) {
                take = static_cast<int32_t>(slice);
            }
            const uint32_t ent = L.expertList + listLen * 4;
            ub.SetValue(ent, e);
            ub.SetValue(ent + 1, rowBase);
            ub.SetValue(ent + 2, take);
            ub.SetValue(ent + 3, slot);
            ub.SetValue(L.listCumsum + listLen, rowBase);
            ub.SetValue(L.g0List + listLen, g0 + emitted);
            rowBase += take;
            emitted += take;
            listLen++;
        } while (emitted < rows && listLen < listCap);
        if (emitted < rows) {
            return listLen; // defensive: cannot happen while the allowance holds
        }
    }

    // Per entry, walk the ranks and fill its staging from the cross-rank cumsum ∩ [g0,g1); staging pre-zeroed.
    // Entry-major keeps e/g0/g1 in registers; the rank-major cumulative count only needs a local run variable.
    for (uint32_t idx = 0; idx < listLen; idx++) {
        const int32_t e = ub(L.expertList + idx * 4);
        const int32_t g0 = ub(L.g0List + idx);
        const int32_t g1 = g0 + ub(L.expertList + idx * 4 + 2);
        int32_t cum = 0;
        for (uint32_t r = 0; r < R; r++) {
            const uint32_t prefixRow = L.prefixAll + r * (E + 1);
            // The row keeps the exclusive prefix only; this rank's count is the prefix step at e.
            const int32_t c = ub(prefixRow + e + 1) - ub(prefixRow + e);
            const int32_t segStart = g0 > cum ? g0 : cum;
            const int32_t segEnd = g1 < cum + c ? g1 : cum + c;
            if (segEnd > segStart) {
                ub.SetValue(L.stagingSrc + idx * R + r, segEnd - segStart);
                // Absolute source-side row of this segment; the pull and the combine write-back both key off it.
                ub.SetValue(L.stagingOff + idx * R + r, ub(prefixRow + e) + (segStart - cum));
            }
            cum += c;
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
CATLASS_DEVICE void BalanceWritePlanTables(GM_ADDR planExpertList, GM_ADDR planListCumsum, GM_ADDR planEntrySrcCnt,
                                           GM_ADDR planEntrySrcOff, GM_ADDR planKeepRows, GM_ADDR planMeta, uint32_t R,
                                           uint32_t epr, AscendC::LocalTensor<int32_t> &ub,
                                           const BalancePlanLayout &L, uint32_t listLen)
{
    const uint32_t listCap = L.listCap;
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

// phaseCycles, when non-null (PROF on), receives 11 cycle stamps: 10 sub-stage deltas for the caller to dump.
CATLASS_DEVICE void BalanceDecideAndWritePlan(AscendC::GlobalTensor<int32_t> &tokenPerExpert,
                                              AscendC::LocalTensor<int32_t> &ub, GM_ADDR planExpertList,
                                              GM_ADDR planListCumsum, GM_ADDR planEntrySrcCnt, GM_ADDR planEntrySrcOff,
                                              GM_ADDR planKeepRows, GM_ADDR planMeta, uint32_t R, uint32_t epr,
                                              uint32_t me, uint32_t slots, uint32_t listCap, uint32_t splitRows,
                                              uint32_t sliceRows, uint32_t localMin,
                                              uint32_t gatePermille, uint32_t balance,
                                              const uint32_t *rankMaxOutputRows, uint64_t *phaseCycles)
{
    (void)balance; // budget rule: fixed-width slices, the old tk slicing is gone
    const BalancePlanLayout L = BalanceMakePlanLayout(R, epr, slots, listCap);
    if (static_cast<uint64_t>(L.totalInts) * sizeof(int32_t) > BALANCE_UB_LIMIT) {
        // No plan written: no fallback once balance != 0; host UB gate rejects these launches, defensive only.
        return;
    }
#define BALANCE_PHASE(i)                                \
    do {                                                \
        if (phaseCycles != nullptr) {                   \
            phaseCycles[i] = AscendC::GetSystemCycle(); \
        }                                               \
    } while (0)

    // prepare original expert token details
    BALANCE_PHASE(0);
    BalanceLoadCounts(tokenPerExpert, ub, L, R, epr);

    // Seed the identity alloc (zero + diagonal = expertCnt); the placement below slices the hottest experts of
    // the hottest ranks and hands the slices to receivers that stay below the average.
    BALANCE_PHASE(1);
    BalanceSeedAlloc(ub, L, R, epr);

    // Phase 1: iterative hottest-first migration, each (mover, expert) pair shed once in sliceRows-row slices to
    // receivers that stay within the mean; a rank below the hotness gate never sheds.
    // Phase 2: forced migration enforces the per-rank workspace ceiling regardless of Phase 1; rows are
    // moved, never dropped, and the overflow flag reports a ceiling that could not be met.
    BALANCE_PHASE(2);
    bool planOverflows = false;
    BalanceCopyPlacement(ub, L, R, epr, slots, sliceRows, localMin, gatePermille, rankMaxOutputRows, planOverflows);
    ub.SetValue(L.meta + 2, planOverflows ? 1 : 0);

    BALANCE_PHASE(3);
    BalanceBuildAllocMe(ub, L, R, epr, me);

    BALANCE_PHASE(4);
    const uint32_t listLen = BalanceBuildMyTables(ub, L, R, epr, me, slots, splitRows);

    BALANCE_PHASE(5);
    BalanceWritePlanTables(planExpertList, planListCumsum, planEntrySrcCnt, planEntrySrcOff, planKeepRows, planMeta, R,
                           epr, ub, L, listLen);
    // Keep the 11-stamp contract the caller's tag 6/7 dump expects; the tail stages are now no-ops.
    BALANCE_PHASE(6);
    BALANCE_PHASE(7);
    BALANCE_PHASE(8);
    BALANCE_PHASE(9);
    BALANCE_PHASE(10);
#undef BALANCE_PHASE
}

CATLASS_DEVICE uint32_t BalancePlanLen(__gm__ int32_t *meta, uint32_t epr, uint32_t planListCap)
{
    if (static_cast<uint32_t>(meta[0]) != BALANCE_PLAN_MAGIC) {
        return epr;
    }
    const int32_t len = meta[1];
    if (len < 1 || len > static_cast<int32_t>(planListCap)) {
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

} // namespace ZbalCam

#endif // ZBAL_DFC_POLICY_PREFILL_PLANNER_H
