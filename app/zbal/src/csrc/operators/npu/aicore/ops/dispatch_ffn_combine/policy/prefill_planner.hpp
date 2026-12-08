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
// Prefetch slot budget S = how many foreign experts this rank may hold at once. The launch carries it through the
// tiling, and plan tables plus prefetch slabs size from it.

// Every window offset is rounded up to 32B by BalanceWindowInts; the whole plan working set lives in UB.
struct BalancePlanLayout {
    uint32_t meta;        // 8 words: [0]=magic [1]=listLen [2]=overflow, 3..7 pad (32B GM copy)
    uint32_t homeLoad;    // R
    uint32_t balance;     // R
    uint32_t usedSlots;   // R    foreign experts each receiver already holds (against the slot budget)
    uint32_t finalLoad;   // R
    uint32_t loadAcc;     // R    stats pass: rows landing on dst d
    uint32_t migMatrix;   // R*R
    uint32_t slotQuota;   // R*R
    uint32_t expertCnt;   // E    column sums accumulate across streamed rank rows
    uint32_t remaining;   // epr
    uint32_t keepRows;    // epr
    uint32_t expertList;  // listCap*4
    uint32_t listCumsum;  // listCap
    uint32_t g0List;      // listCap   global row-span start per emitted entry
    uint32_t allocAll;    // R*E       the whole alloc matrix, one owner block per rank back to back
    uint32_t prefixAll;   // R*(E+1)   every rank's exclusive prefix row, back to back
    uint32_t allocMe;     // E         alloc column me, compacted
    uint32_t acc32;       // 32        vector accumulator for the column sums
    uint32_t stagingSrc;  // listCap*R entry src counts, block-copied out at the end
    uint32_t stagingOff;  // listCap*R entry src offsets, same
    uint32_t entryScratch; // listCap*4 candidates {eid, rows, g0, slot} before the ready sort
    uint32_t entrySrcRows; // listCap*R per-candidate per-source rows, the sort key
    uint32_t entryOrder;   // listCap   sorted candidate indices
    uint32_t entryUsed;    // listCap   selection-sort taken flags
    uint32_t totalInts;
};

// Rounds window length to 32B: keeps every window offset on the UB copy boundary.
CATLASS_DEVICE uint32_t BalanceWindowInts(uint32_t ints)
{
    return (ints + 7u) & ~7u;
}

CATLASS_DEVICE BalancePlanLayout BalanceMakePlanLayout(uint32_t R, uint32_t epr, uint32_t slots)
{
    const uint32_t E = R * epr;
    const uint32_t listCap = epr + slots;
    BalancePlanLayout L;
    L.meta = 0;
    L.homeLoad = L.meta + 8;
    L.balance = L.homeLoad + BalanceWindowInts(R);
    L.usedSlots = L.balance + BalanceWindowInts(R);
    L.finalLoad = L.usedSlots + BalanceWindowInts(R);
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
    L.entrySrcRows = L.entryScratch + BalanceWindowInts(listCap * 4);
    L.entryOrder = L.entrySrcRows + BalanceWindowInts(listCap * R);
    L.entryUsed = L.entryOrder + BalanceWindowInts(listCap);
    L.totalInts = L.entryUsed + BalanceWindowInts(listCap);
    return L;
}


// Load every rank's count row in one bulk copy, then build expertCnt and each rank's exclusive prefix in UB.
CATLASS_DEVICE void BalanceLoadCounts(AscendC::GlobalTensor<int32_t> &tokenPerExpert,
                                      AscendC::LocalTensor<int32_t> &ub,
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
CATLASS_DEVICE void BalanceSeedAlloc(AscendC::LocalTensor<int32_t> &ub,
                                     const BalancePlanLayout &L, uint32_t R, uint32_t epr)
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

// Find a receiver without spending a new weight slot when it already holds the expert.
CATLASS_DEVICE uint32_t BalanceFindReceiver(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L,
                                           uint32_t R, uint32_t epr, uint32_t slots, uint32_t mover,
                                           uint32_t expert, int64_t maxOut)
{
    const uint32_t win = L.allocAll + mover * epr * R;
    uint32_t best = R;
    for (uint32_t d = 0; d < R; d++) {
        if (d == mover || static_cast<int64_t>(ub(L.loadAcc + d)) >= maxOut) {
            continue;
        }
        const bool holds = ub(win + expert * R + d) > 0;
        if (!holds && ub(L.usedSlots + d) >= static_cast<int32_t>(slots)) {
            continue;
        }
        if (best == R || ub(L.loadAcc + d) < ub(L.loadAcc + best) ||
            (ub(L.loadAcc + d) == ub(L.loadAcc + best) && holds && ub(win + expert * R + best) == 0)) {
            best = d;
        }
    }
    return best;
}

// Two-mover migration: the hottest and the second hottest rank shed rows, each from exactly one expert, in
// batch-scaled slices.
//   * a mover is left alone (identity plan) unless it carries at least 110% of the group average;
//   * cap = integer average of the no-migration home load. The hottest rank is placed first and the second
//     hottest next; ties resolve to the lower rank index, so every rank derives the same plan;
//   * a mover sheds from its single hottest expert only; every other expert of every rank stays complete;
//   * one slice is copyRows = cap / epr rows, i.e. one average expert's worth, so the granularity follows the
//     batch (2048 at 8192 tokens/rank, topk 8, EP 8) instead of a fixed 2K; cap is group-wide, so every rank
//     agrees. That expert keeps 2048 + (N - 2048) % copyRows rows and hands the rest out as copyRows-row slices;
//   * a slice goes to a rank whose load stays at or below cap once the slice lands, counting the slices it
//     already took from earlier movers: a receiver that would cross the average refuses. It also needs a free
//     prefetch slot and may take one slice per expert. The least loaded such receiver goes first (ties by rank
//     index). Once no receiver is left, migration stops and the remaining rows stay at home, so no token is
//     dropped and no rank rises above the average;
//   * phase 2 then enforces the workspace ceiling maxOut, which is hard: while some rank still exceeds it, its
//     hottest expert keeps being sliced to the least loaded receiver, one copyRows slice per step, so the rows
//     spread over the low-load ranks instead of piling onto one. A receiver that already holds that expert needs
//     no new prefetch slot; a new one must stay inside the slot budget. A mover always keeps one row of an expert,
//     so every compute group stays non-empty. Rows are moved, never truncated: if the ceiling cannot be met the
//     overflow flag is raised and the host rejects the launch.
CATLASS_DEVICE void BalanceCopyPlacement(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L,
                                         uint32_t R, uint32_t epr, uint32_t slots, int64_t maxOut,
                                         bool &overflow)
{
    // Absolute floor the mover keeps of its hottest expert: a GEMM-efficiency minimum, not a batch-scaled value.
    constexpr int32_t kLocalMin = 2048;
    // Migration gate in permille of the group average: 1100 = a mover must carry >= 110% of the mean.
    constexpr int64_t kHotGatePermille = 1100;
    const uint32_t blockInts = epr * R;

    // Running load per rank, seeded with the no-migration load; the group total also feeds the outlier gate.
    int64_t loadSum = 0;
    for (uint32_t r = 0; r < R; r++) {
        ub.SetValue(L.loadAcc + r, ub(L.homeLoad + r));
        loadSum += ub(L.homeLoad + r);
    }
    const int32_t cap = static_cast<int32_t>(loadSum / static_cast<int32_t>(R));
    // Migration slice = one average expert's row count (cap / epr): 2048 at 8192 tokens/rank, topk 8, EP 8, and
    // it scales with the batch elsewhere. cap is group-wide, so every rank agrees on the slice size.
    int32_t copyRows = cap / static_cast<int32_t>(epr);
    if (copyRows <= 0) {
        copyRows = 1;  // fewer picks than experts: keep the slice well-defined
    }

    // Mover order: the hottest rank first, then the second hottest; ties keep the lower index.
    uint32_t hot = 0;
    uint32_t second = R;
    for (uint32_t r = 1; r < R; r++) {
        if (ub(L.homeLoad + r) > ub(L.homeLoad + hot)) {
            second = hot;
            hot = r;
        } else if (second == R || ub(L.homeLoad + r) > ub(L.homeLoad + second)) {
            second = r;
        }
    }

    // Each mover hands its slices out on its own: same gate, same hottest-expert rule, same receivers.
    uint32_t mover = hot;
    uint32_t prevWin = 0;
    uint32_t prevExpert = 0;
    bool prevMoved = false;
    for (uint32_t mi = 0; mi < 2 && mover < R; ++mi, mover = second) {
        const int32_t moverLoad = ub(L.homeLoad + mover);
        // Balance pays off only for a real outlier: moving one slice costs a full expert slab copy served by
        // the mover, so below 110% of the mean the mover keeps its identity plan.
        const bool outlier = loadSum > 0 &&
                             static_cast<int64_t>(moverLoad) * static_cast<int64_t>(R) * 1000 >=
                                 loadSum * kHotGatePermille;
        if (slots == 0 || !outlier) {
            prevMoved = false;
            continue;
        }

        // The mover sheds from one expert only: the one with the most rows.
        uint32_t hotExpert = 0;
        int32_t hotRows = -1;
        for (uint32_t le = 0; le < epr; le++) {
            const int32_t n = ub(L.expertCnt + mover * epr + le);
            if (n > hotRows) {
                hotRows = n;
                hotExpert = le;
            }
        }
        if (hotRows <= kLocalMin) {
            prevMoved = false;
            continue;
        }

        const uint32_t win = L.allocAll + mover * blockInts;
        const int32_t slices = (hotRows - kLocalMin) / copyRows;
        bool moved = false;
        for (int32_t c = 0; c < slices; c++) {
            // Least loaded receiver that stays within cap once it has taken the slice, has not taken a slice of
            // this expert yet and still owns a free prefetch slot; ties by index.
            uint32_t best = R;
            for (uint32_t d = 0; d < R; d++) {
                // A receiver already holding the previous mover's expert has no slot left when just one is set.
                const bool holdsPrev = prevMoved && ub(prevWin + prevExpert * R + d) != 0;
                if (d == mover || ub(win + hotExpert * R + d) != 0 || (holdsPrev && slots < 2) ||
                    ub(L.loadAcc + d) + copyRows > cap) {
                    continue;
                }
                if (best == R || ub(L.loadAcc + d) < ub(L.loadAcc + best)) {
                    best = d;
                }
            }
            if (best == R) {
                break;  // no receiver left that may take a slice: stop migrating
            }
            ub.SetValue(win + hotExpert * R + best, copyRows);
            // The home keep cell starts at the full row count (SeedAlloc) and shrinks one slice at a time.
            ub.SetValue(win + hotExpert * R + mover, ub(win + hotExpert * R + mover) - copyRows);
            ub.SetValue(L.loadAcc + best, ub(L.loadAcc + best) + copyRows);
            ub.SetValue(L.loadAcc + mover, ub(L.loadAcc + mover) - copyRows);
            moved = true;
        }
        prevWin = win;
        prevExpert = hotExpert;
        prevMoved = moved;
    }

    // Phase 2 (forced): maxOut is a hard ceiling, not a hint. While some rank still holds more rows than it, its
    // hottest expert is sliced into the least loaded receiver, one copyRows slice per step, so the rows spread over
    // the low-load ranks instead of piling onto one of them. A receiver that already holds the expert costs no new
    // prefetch slot; a new one has to fit the slot budget. Rows are only moved, never dropped, so the plan either
    // fits or the scan below reports it; every choice is group-wide data with an index tie-break, so all ranks
    // derive the same plan.
    for (uint32_t d = 0; d < R; d++) {
        int32_t used = 0;
        for (uint32_t h = 0; h < R; h++) {
            if (h == d) {
                continue;
            }
            const uint32_t win = L.allocAll + h * blockInts;
            for (uint32_t le = 0; le < epr; le++) {
                used += ub(win + le * R + d) > 0 ? 1 : 0;
            }
        }
        ub.SetValue(L.usedSlots + d, used);
    }
    // A slice is copyRows rows, so total rows / copyRows (= 1.5 * R * epr) bounds the steps; the extra headroom
    // covers the steps a full receiver or a drained expert cuts short.
    const uint32_t forcedIters = 2U * R * epr;
    for (uint32_t iter = 0; iter < forcedIters; ++iter) {
        uint32_t m = R;
        for (uint32_t d = 0; d < R; d++) {
            const int64_t load = ub(L.loadAcc + d);
            if (load > maxOut && (m == R || load > static_cast<int64_t>(ub(L.loadAcc + m)))) {
                m = d;
            }
        }
        if (m == R) {
            break;  // every rank fits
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
        const int64_t need = static_cast<int64_t>(ub(L.loadAcc + m)) - maxOut;
        uint32_t best = BalanceFindReceiver(ub, L, R, epr, slots, m, hotExpert, maxOut);
        if (best == R) {
            // A full slot budget may block the hottest expert while an already migrated expert can still shed rows.
            // Search only on that blocked path; the usual hottest-expert placement keeps its original cost and order.
            int32_t movableRows = 1;
            for (uint32_t le = 0; le < epr; le++) {
                const int32_t rows = ub(mWin + le * R + m);
                if (rows <= movableRows) {
                    continue;
                }
                const uint32_t receiver = BalanceFindReceiver(ub, L, R, epr, slots, m, le, maxOut);
                if (receiver != R) {
                    hotExpert = le;
                    movableRows = rows;
                    best = receiver;
                }
            }
            hotRows = movableRows;
        }
        if (best == R) {
            break;  // no expert has a receiver with room and a usable slot
        }
        // One batch-scaled slice per step, capped by what the mover still needs to shed, the receiver's room and
        // the rows the expert keeps at home.
        int64_t take = copyRows;
        const int64_t room = maxOut - static_cast<int64_t>(ub(L.loadAcc + best));
        take = take < need ? take : need;
        take = take < room ? take : room;
        if (take > static_cast<int64_t>(hotRows) - 1) {
            take = static_cast<int64_t>(hotRows) - 1;
        }
        const bool fresh = ub(mWin + hotExpert * R + best) == 0;
        ub.SetValue(mWin + hotExpert * R + best,
                    ub(mWin + hotExpert * R + best) + static_cast<int32_t>(take));
        ub.SetValue(mWin + hotExpert * R + m, hotRows - static_cast<int32_t>(take));
        ub.SetValue(L.loadAcc + best, ub(L.loadAcc + best) + static_cast<int32_t>(take));
        ub.SetValue(L.loadAcc + m, ub(L.loadAcc + m) - static_cast<int32_t>(take));
        if (fresh) {
            ub.SetValue(L.usedSlots + best, ub(L.usedSlots + best) + 1);
        }
    }

    overflow = false;
    for (uint32_t d = 0; d < R; d++) {
        if (static_cast<int64_t>(ub(L.loadAcc + d)) > maxOut) {
            overflow = true;
        }
    }
}

// Column view of alloc for me: gather the me column of every owner block into allocMe, indexed by absolute expert id.
CATLASS_DEVICE void BalanceBuildAllocMe(AscendC::LocalTensor<int32_t> &ub,
                                        const BalancePlanLayout &L, uint32_t R, uint32_t epr, uint32_t me)
{
    const uint32_t blockInts = epr * R;
    for (uint32_t h = 0; h < R; h++) {
        const uint32_t win = L.allocAll + h * blockInts;
        for (uint32_t le = 0; le < epr; le++) {
            ub.SetValue(L.allocMe + h * epr + le, ub(win + le * R + me));
        }
    }
}

// Per-source row split of one candidate, from the cross-rank cumsum ∩ [g0,g1). The staging pass below repeats the
// same slicing after the sort; this pass only exists so the sorter can look at a candidate before emitting it.
CATLASS_DEVICE void BalanceFillEntrySrc(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L,
                                       uint32_t cand, uint32_t e, int32_t g0, int32_t rows,
                                       uint32_t R, uint32_t E)
{
    const int32_t g1 = g0 + rows;
    int32_t cum = 0;
    for (uint32_t r = 0; r < R; r++) {
        const uint32_t prefixRow = L.prefixAll + r * (E + 1);
        const int32_t c = ub(prefixRow + e + 1) - ub(prefixRow + e);
        const int32_t segStart = g0 > cum ? g0 : cum;
        const int32_t segEnd = g1 < cum + c ? g1 : cum + c;
        ub.SetValue(L.entrySrcRows + cand * R + r, segEnd > segStart ? segEnd - segStart : 0);
        cum += c;
    }
}

// Selection sort over [lo,hi): emit the candidate whose largest per-source row count is smallest, i.e. the group
// whose slowest source needs to deliver the fewest rows on its own. No cross-entry accumulation, so the key is the
// static per-group max. Big groups land behind the light ones and their pull overlaps their GMM1. Ties keep the
// lower candidate index, so the plan stays deterministic.
CATLASS_DEVICE void BalanceSortEntries(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L,
                                      uint32_t lo, uint32_t hi, uint32_t R)
{
    for (uint32_t p = lo; p < hi; p++) {
        uint32_t best = lo;
        int32_t bestReady = 0x7fffffff;
        for (uint32_t c = lo; c < hi; c++) {
            if (ub(L.entryUsed + c) != 0) {
                continue;
            }
            int32_t ready = 0;
            for (uint32_t r = 0; r < R; r++) {
                const int32_t rows = ub(L.entrySrcRows + c * R + r);
                if (rows > ready) {
                    ready = rows;
                }
            }
            if (ready < bestReady) {
                bestReady = ready;
                best = c;
            }
        }
        ub.SetValue(L.entryUsed + best, 1);
        ub.SetValue(L.entryOrder + p, static_cast<int32_t>(best));
    }
}

// build local/foreign experts token/weights/scales details, return listLen
CATLASS_DEVICE uint32_t BalanceBuildMyTables(AscendC::LocalTensor<int32_t> &ub, const BalancePlanLayout &L,
                                             uint32_t R, uint32_t epr, uint32_t me, uint32_t slots)
{
    const uint32_t E = R * epr;
    const uint32_t homeBase = me * epr;
    const uint32_t listCap = epr + slots;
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
    AscendC::Duplicate(ub[L.entrySrcRows], 0, static_cast<int32_t>(BalanceWindowInts(listCap * R)));
    AscendC::Duplicate(ub[L.entryOrder], 0, static_cast<int32_t>(BalanceWindowInts(listCap)));
    AscendC::Duplicate(ub[L.entryUsed], 0, static_cast<int32_t>(BalanceWindowInts(listCap)));
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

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
        ub.SetValue(L.entryScratch + candCnt * 4 + 3, -1);  // local weight slab marker
        ub.SetValue(L.keepRows + le, kept);
        BalanceFillEntrySrc(ub, L, candCnt, homeBase + le, g0Local, kept, R, E);
        candCnt++;
    }
    // Emit foreign candidates directly: their count can exceed the R*R migration scratch capacity.
    uint32_t foreignCnt = 0;
    for (uint32_t e = 0; e < E; e++) {
        const int32_t got = ub(L.allocMe + e);
        if (got <= 0 || (e / epr) == me) {
            continue;
        }
        if (foreignCnt >= slots) {
            break;  // unreachable while the slot budget sums to slots; bound guard
        }
        const uint32_t ownerWin = L.allocAll + (e / epr) * blockInts;
        const uint32_t rowOff = (e % epr) * R;
        int32_t g0 = 0;
        for (uint32_t d = 0; d < me; d++) {
            g0 += ub(ownerWin + rowOff + d);
        }
        ub.SetValue(L.entryScratch + candCnt * 4 + 0, static_cast<int32_t>(e));
        ub.SetValue(L.entryScratch + candCnt * 4 + 1, got);
        ub.SetValue(L.entryScratch + candCnt * 4 + 2, g0);
        ub.SetValue(L.entryScratch + candCnt * 4 + 3, static_cast<int32_t>(foreignCnt));
        BalanceFillEntrySrc(ub, L, candCnt, e, g0, got, R, E);
        candCnt++;
        foreignCnt++;
    }

    // Emit locals first and foreign experts last, so a receiver runs its own experts' GMM1/GMM2 first and the
    // migrated expert's last. Inside each run the order is ready-ascending: light groups start while a big group
    // is still being pulled, so its latency hides behind their GEMM.
    BalanceSortEntries(ub, L, 0, epr, R);
    BalanceSortEntries(ub, L, epr, candCnt, R);

    uint32_t listLen = 0;
    int32_t rowBase = 0;
    for (uint32_t pos = 0; pos < candCnt; pos++) {
        const uint32_t c = static_cast<uint32_t>(ub(L.entryOrder + pos));
        const uint32_t ent = L.expertList + listLen * 4;
        ub.SetValue(ent, ub(L.entryScratch + c * 4 + 0));
        ub.SetValue(ent + 1, rowBase);
        ub.SetValue(ent + 2, ub(L.entryScratch + c * 4 + 1));
        ub.SetValue(ent + 3, ub(L.entryScratch + c * 4 + 3));
        ub.SetValue(L.listCumsum + listLen, rowBase);
        ub.SetValue(L.g0List + listLen, ub(L.entryScratch + c * 4 + 2));
        rowBase += ub(L.entryScratch + c * 4 + 1);
        listLen++;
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

// phaseCycles, when non-null (PROF on), receives 11 cycle stamps: 10 sub-stage deltas for the caller to dump.
CATLASS_DEVICE void BalanceDecideAndWritePlan(AscendC::GlobalTensor<int32_t> &tokenPerExpert,
                                              AscendC::LocalTensor<int32_t> &ub, GM_ADDR planExpertList,
                                              GM_ADDR planListCumsum, GM_ADDR planEntrySrcCnt,
                                              GM_ADDR planEntrySrcOff, GM_ADDR planKeepRows,
                                              GM_ADDR planMeta,
                                              uint32_t R, uint32_t epr, uint32_t me, uint32_t slots,
                                              uint32_t maxOut, uint64_t *phaseCycles)
{
    const BalancePlanLayout L = BalanceMakePlanLayout(R, epr, slots);
    if (static_cast<uint64_t>(L.totalInts) * sizeof(int32_t) > BALANCE_UB_LIMIT) {
        // No plan written: no fallback once balance is on; host UB gate rejects these launches, defensive only.
        return;
    }
#define BALANCE_PHASE(i)                                    \
    do {                                                    \
        if (phaseCycles != nullptr) {                       \
            phaseCycles[i] = AscendC::GetSystemCycle();      \
        }                                                   \
    } while (0)

    // prepare original expert token details
    BALANCE_PHASE(0);
    BalanceLoadCounts(tokenPerExpert, ub, L, R, epr);

    // Seed the identity alloc (zero + diagonal = expertCnt); the placement below slices only the hottest
    // expert of the two hottest ranks and hands its slices to receivers that stay below the average.
    BALANCE_PHASE(1);
    BalanceSeedAlloc(ub, L, R, epr);

    // Two movers at most: the hottest and the second hottest rank, each its hottest expert, batch-scaled slices
    // to receivers that stay within cap, one slice each; a mover stays identity below 110% of the group average.
    BALANCE_PHASE(2);
    bool planOverflows = false;
    BalanceCopyPlacement(ub, L, R, epr, slots, maxOut, planOverflows);
    ub.SetValue(L.meta + 2, planOverflows ? 1 : 0);

    BALANCE_PHASE(3);
    BalanceBuildAllocMe(ub, L, R, epr, me);

    BALANCE_PHASE(4);
    const uint32_t listLen = BalanceBuildMyTables(ub, L, R, epr, me, slots);

    BALANCE_PHASE(5);
    BalanceWritePlanTables(planExpertList, planListCumsum, planEntrySrcCnt, planEntrySrcOff,
                           planKeepRows, planMeta, R, epr, slots, ub, L, listLen);
    // Keep the 11-stamp contract the caller's tag 6/7 dump expects; the tail stages are now no-ops.
    BALANCE_PHASE(6);
    BALANCE_PHASE(7);
    BALANCE_PHASE(8);
    BALANCE_PHASE(9);
    BALANCE_PHASE(10);
#undef BALANCE_PHASE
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
