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
 * Two-level greedy, run by every rank independently on the same integer counts,
 * so no communication:
 *   L1 rank water-filling: move the excess of each rank above CAP = M*topK to
 *      the idlest ranks. A receiver may be topped up by several home ranks,
 *      never beyond its own CAP deficit.
 *   L2 expert slicing: per hot rank, pair the largest remaining quota with its
 *      largest expert, declining slices below TK rows and pairings that would
 *      exceed the receiver's epr distinct foreign experts (the slot region
 *      bound; a dropped quota strands rows on the hot rank).
 *   meta[2] flags a plan that still overruns W(TK) for the host-side fail-fast
 *      gate.
 *
 * Plan tables (workspace tail, written by core 0 of the AIV half):
 *   expertList[listCap][4]   {expertId, rowBase, rows, slot} per compute group,
 *                            slot -1 = home slab, >=0 = prefetch slot index
 *   listCumsum[listCap]      rowBase of each group
 *   entrySrcCnt[listCap][EP] pulled rows per source rank
 *   entrySrcOff[listCap][EP] absolute source-side row offset per source rank
 *   keepRows[epr]            rows kept at home per local expert
 *   planMeta[3]              [0]=magic [1]=listLen [2]=overflow flag
 *   listCap = 2*epr.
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

struct BalanceUbLayout {
    uint32_t meta;        // 8 words: [0]=magic [1]=listLen, 2..7 pad so the GM copy stays one >=32B DataCopy block
    uint32_t cnt;         // R*E   all ranks' original token per experts counts[rank][e]
    uint32_t srcPrefix;   // R*(E+1) all ranks' token counts cumsum
    uint32_t expertCnt;   // E     per-expert global row totals
    uint32_t homeLoad;    // R     sum of local experts
    uint32_t balance;     // R     L1 water-level scratch = homeLoad-CAP
    uint32_t migMatrix;   // R*R   L1 output [h][u]: rows hot rank h migrates to receiver u; L2 seeds quotas from row h
    uint32_t alloc;       // E*R   final dispatch array, tokens of expert i dispatch to rank d
    uint32_t remaining;   // epr   L2: original tokens per experts
    uint32_t quotas;      // R     L2: the quota token rank can receive
    uint32_t finalLoad;   // R     rank total tokens after balance
    uint32_t hotSentRows; // R     rank send out tokens
    uint32_t expertList;  // listCap*4 {expertId,rowBase,rows,slot}; slot -1=home slab, >=0=prefetch slot
    uint32_t listCumsum;  // listCap   per-entry rowBase (redundant with expertList word 1, kept for readers)
    uint32_t entrySrc;    // listCap*R the token counts pull from src r
    uint32_t entryOff;    // listCap*R the token offset pull from src r
    uint32_t migSeg;      // migCap*4 outer tokens details, {srcRank,expertId,srcRow,rows}
    uint32_t keepRows;    // epr   local expert kept tokens
    uint32_t totalInts;   // total length of self layout
};

CATLASS_DEVICE BalanceUbLayout BalanceMakeLayout(uint32_t R, uint32_t epr)
{
    const uint32_t E = R * epr;
    const uint32_t listCap = 2 * epr;
    const uint32_t migCap = epr * R;
    BalanceUbLayout L;
    L.meta = 0;
    L.cnt = L.meta + 8;
    L.srcPrefix = L.cnt + R * E;
    L.expertCnt = L.srcPrefix + R * (E + 1);
    L.homeLoad = L.expertCnt + E;
    L.balance = L.homeLoad + R;
    L.migMatrix = L.balance + R;
    L.alloc = L.migMatrix + R * R;
    L.remaining = L.alloc + E * R;
    L.quotas = L.remaining + epr;
    L.finalLoad = L.quotas + R;
    L.hotSentRows = L.finalLoad + R;
    L.expertList = L.hotSentRows + R;
    L.listCumsum = L.expertList + listCap * 4;
    L.entrySrc = L.listCumsum + listCap;
    L.entryOff = L.entrySrc + listCap * R;
    L.migSeg = L.entryOff + listCap * R;
    L.keepRows = L.migSeg + migCap * 4;
    L.totalInts = L.keepRows + epr;
    return L;
}

// L1 water-filling: migMatrix[h*R+u] += rows hot rank h migrates to receiver u.
CATLASS_DEVICE void BalanceL1WaterFilling(AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L,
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

// The slot cap counts every foreign expert the receiver hosts, so slot ids stay inside the epr-slab array.
CATLASS_DEVICE bool BalanceReceiverSlotsFull(AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L,
                                             uint32_t R, uint32_t epr, uint32_t E, uint32_t d,
                                             int32_t slots)
{
    int32_t distinct = 0;
    for (uint32_t e = 0; e < E; e++) {
        if (e / epr == d) {
            continue;
        }
        if (ub(L.alloc + e * R + d) > 0) {
            distinct++;
            if (distinct >= slots) {
                return true;
            }
        }
    }
    return false;
}


// L2 quota slicing for one hot rank expert tokens to other ranks; returns migrated rows.
CATLASS_DEVICE int64_t BalanceL2Assign(AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L, uint32_t R,
                                       uint32_t epr, uint32_t E, uint32_t h, int64_t tk, int32_t slots)
{
    const uint32_t homeBase = h * epr;
    int64_t sent = 0;

    // hot rank local experts remaining tokens
    for (uint32_t le = 0; le < epr; le++) {
        ub.SetValue(L.remaining + le, ub(L.expertCnt + homeBase + le));
    }

    // all rank receive quota tokens
    for (uint32_t d = 0; d < R; d++) {
        ub.SetValue(L.quotas + d, ub(L.migMatrix + h * R + d));
    }

    // R+epr rounds bound the loop which never reaches
    for (uint32_t guardRounds = 0; guardRounds < R + epr; guardRounds++) {
        // find the largest receive quota rank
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

        // Slot-full: drop the quota (reassigning breaks maxOutputSize); stranded rows surface as the overflow flag.
        if (BalanceReceiverSlotsFull(ub, L, R, epr, E, d, slots)) {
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

        const uint32_t e = homeBase + le;
        const int32_t rem = ub(L.remaining + le);
        const int32_t quota = ub(L.quotas + d);
        const int32_t take = rem < quota ? rem : quota;
        ub.SetValue(L.alloc + e * R + d, ub(L.alloc + e * R + d) + take);
        ub.SetValue(L.alloc + e * R + h, ub(L.alloc + e * R + h) - take);
        ub.SetValue(L.remaining + le, rem - take);
        ub.SetValue(L.quotas + d, quota - take);
        sent += take;
    }
    return sent;
}

// Zero + seed alloc from expertCnt, run L1 then per-hot-rank L2 at tk.
CATLASS_DEVICE void BalanceRunGreedy(AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L, uint32_t R,
                                     uint32_t epr, int64_t tk, int64_t cap, int32_t slots)
{
    // prepare and init arrays
    const uint32_t E = R * epr;
    for (uint32_t i = 0; i < R * R; i++) {
        ub.SetValue(L.migMatrix + i, 0);
    }
    for (uint32_t h = 0; h < R; h++) {
        ub.SetValue(L.hotSentRows + h, 0);
    }
    for (uint32_t e = 0; e < E; e++) {
        for (uint32_t d = 0; d < R; d++) {
            ub.SetValue(L.alloc + e * R + d, 0);
        }
        ub.SetValue(L.alloc + e * R + e / epr, ub(L.expertCnt + e));
    }

    // L1 water filling: move hot ranks' exceed tokens to idle ranks
    BalanceL1WaterFilling(ub, L, R, cap);

    for (uint32_t h = 0; h < R; h++) {
        int32_t quotaSum = 0;
        for (uint32_t d = 0; d < R; d++) {
            quotaSum += ub(L.migMatrix + h * R + d);
        }

        // gt 0 means hot rank has some exceed tokens to send out
        if (quotaSum > 0) {
            ub.SetValue(L.hotSentRows + h, static_cast<int32_t>(BalanceL2Assign(ub, L, R, epr, E, h, tk, slots)));
        }
    }
}

// confirm again: post-balance per-rank load must < budget W(TK).
CATLASS_DEVICE bool BalanceLoadExceedsBudget(AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L,
                                             uint32_t R, uint32_t E, int64_t budget)
{
    for (uint32_t d = 0; d < R; d++) {
        int64_t load = 0;
        for (uint32_t e = 0; e < E; e++) {
            load += ub(L.alloc + e * R + d);
        }
        ub.SetValue(L.finalLoad + d, static_cast<int32_t>(load));
        if (load > budget) {
            return true;
        }
    }
    return false;
}

// Keep the plan only when the billed receiver beats the busiest owner (BALANCE_MIN_GAIN_ROWS per foreign expert).
CATLASS_DEVICE bool BalanceMigrationPaysOff(AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L, uint32_t R,
                                            uint32_t E, uint32_t epr, int64_t maxOut)
{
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
        int64_t load = 0;
        int64_t foreign = 0;
        for (uint32_t e = 0; e < E; e++) {
            const int32_t got = ub(L.alloc + e * R + d);
            load += got;
            if (got > 0 && e / epr != d) {
                foreign++;
            }
        }
        ub.SetValue(L.finalLoad + d, static_cast<int32_t>(load));
        const int64_t billed = load + foreign * BALANCE_MIN_GAIN_ROWS;
        if (billed > billedMax) {
            billedMax = static_cast<int32_t>(billed);
        }
    }
    return billedMax < static_cast<int64_t>(homeMax);
}

// Identity fallback: every expert keeps all its rows on its owner, no slot is used.
CATLASS_DEVICE void BalanceResetIdentity(AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L, uint32_t R,
                                         uint32_t epr)
{
    const uint32_t E = R * epr;
    for (uint32_t e = 0; e < E; e++) {
        for (uint32_t d = 0; d < R; d++) {
            ub.SetValue(L.alloc + e * R + d, 0);
        }
        ub.SetValue(L.alloc + e * R + e / epr, ub(L.expertCnt + e));
    }
    for (uint32_t r = 0; r < R; r++) {
        ub.SetValue(L.finalLoad + r, ub(L.homeLoad + r));
    }
}

// build local/foreign experts token/weights/scales details
CATLASS_DEVICE uint32_t BalanceEmitEntrySegments(AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L,
                                                 uint32_t R, uint32_t E, uint32_t e, int32_t g0, int32_t g1,
                                                 uint32_t entryRowOff, uint32_t entryOffRowOff, bool foreign,
                                                 uint32_t migCnt, uint32_t migCap)
{
    int32_t cum = 0;
    for (uint32_t r = 0; r < R; r++) {
        const int32_t c = ub(L.cnt + r * E + e);
        const int32_t segStart = g0 > cum ? g0 : cum;
        const int32_t segEnd = g1 < cum + c ? g1 : cum + c;
        if (segEnd > segStart) {
            ub.SetValue(entryRowOff + r, segEnd - segStart);
            // Absolute source-side row of this segment; the pull and the
            // combine write-back both key off it.
            ub.SetValue(entryOffRowOff + r, ub(L.srcPrefix + r * (E + 1) + e) + (segStart - cum));
            if (foreign) {
                if (migCnt < migCap) {
                    const uint32_t seg = L.migSeg + migCnt * 4;
                    ub.SetValue(seg, static_cast<int32_t>(r));
                    ub.SetValue(seg + 1, static_cast<int32_t>(e));
                    ub.SetValue(seg + 2, ub(L.srcPrefix + r * (E + 1) + e) + (segStart - cum));
                    ub.SetValue(seg + 3, segEnd - segStart);
                    migCnt++;
                }
            }
        }
        cum += c;
    }
    return migCnt;
}

CATLASS_DEVICE void BalanceLoadCounts(AscendC::GlobalTensor<int32_t> &tokenPerExpert,
                                      AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L, uint32_t R,
                                      uint32_t epr)
{
    const uint32_t E = R * epr;
    const uint32_t numPerCoreWs = ((R * epr + 127) / 128) * 128;

    // init token per experts to 2-dim array
    AscendC::DataCopyExtParams copyParams{1, E * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0U};
    for (uint32_t r = 0; r < R; r++) {
        AscendC::DataCopyPad(ub[L.cnt + r * E], tokenPerExpert[r * numPerCoreWs], copyParams, padParams);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

    // stat expert token counts and cumsum offset
    for (uint32_t e = 0; e < E; e++) {
        ub.SetValue(L.expertCnt + e, 0);
    }
    for (uint32_t r = 0; r < R; r++) {
        ub.SetValue(L.srcPrefix + r * (E + 1), 0);
        for (uint32_t e = 0; e < E; e++) {
            const int32_t c = ub(L.cnt + r * E + e);
            ub.SetValue(L.expertCnt + e, ub(L.expertCnt + e) + c);
            ub.SetValue(L.srcPrefix + r * (E + 1) + e + 1, ub(L.srcPrefix + r * (E + 1) + e) + c);
        }
    }

    // stat every rank original total tokens
    for (uint32_t h = 0; h < R; h++) {
        int32_t load = 0;
        for (uint32_t le = 0; le < epr; le++) {
            load += ub(L.expertCnt + h * epr + le);
        }
        ub.SetValue(L.homeLoad + h, load);
    }
}

// build foreign experts token/weights/scales details
CATLASS_DEVICE void BalanceAppendForeignEntries(uint32_t R, uint32_t epr, uint32_t me,
                                                AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L,
                                                uint32_t &listLen, uint32_t &migCnt,
                                                int32_t &rowBase)
{
    const uint32_t E = R * epr;
    const uint32_t migCap = epr * R;
    uint32_t foreignCnt = 0;
    int32_t usedSlots = 0;
    for (uint32_t e = 0; e < E; e++) {
        const int32_t got = ub(L.alloc + e * R + me);
        const bool isForeign = got > 0 && (e / epr) != me;
        if (!isForeign) {
            continue;
        }
        if (foreignCnt >= epr) {
            break;  // unreachable under L1 single-filler; bound guard
        }
        int32_t g0 = 0;
        for (uint32_t d = 0; d < me; d++) {
            g0 += ub(L.alloc + e * R + d);
        }

        // build foreign expert entry: {expertId, rowBase, rows, slot} per compute group
        const uint32_t ent = L.expertList + listLen * 4;
        ub.SetValue(ent, static_cast<int32_t>(e));
        ub.SetValue(ent + 1, rowBase);
        ub.SetValue(ent + 2, got);

        // Every foreign entry carries a prefetch slot id in emission order; the
        // greedy's slot cap (= epr, the region bound) bounds foreignCnt.
        ub.SetValue(ent + 3, usedSlots++);
        ub.SetValue(L.listCumsum + listLen, rowBase);
        migCnt = BalanceEmitEntrySegments(ub, L, R, E, e, g0, g0 + got, L.entrySrc + listLen * R,
                                          L.entryOff + listLen * R, true, migCnt, migCap);
        rowBase += got;
        foreignCnt++;
        listLen++;
    }
}

// build local/foreign experts token/weights/scales details, return listLen
CATLASS_DEVICE uint32_t BalanceBuildMyTables(uint32_t R, uint32_t epr, uint32_t me,
                                             AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L)
{
    const uint32_t E = R * epr;
    const uint32_t homeBase = me * epr;
    const uint32_t listCap = 2 * epr;
    const uint32_t migCap = epr * R;

    // firstly init to 0
    for (uint32_t i = 0; i < listCap * 4; i++) {
        ub.SetValue(L.expertList + i, 0);
    }
    for (uint32_t i = 0; i < listCap; i++) {
        ub.SetValue(L.listCumsum + i, 0);
    }
    for (uint32_t i = 0; i < listCap * R; i++) {
        ub.SetValue(L.entrySrc + i, 0);
        ub.SetValue(L.entryOff + i, 0);
    }
    for (uint32_t i = 0; i < migCap * 4; i++) {
        ub.SetValue(L.migSeg + i, 0);
    }
    for (uint32_t i = 0; i < epr; i++) {
        ub.SetValue(L.keepRows + i, 0);
    }

    // build the kept experts token/weights/scales details
    uint32_t listLen = 0;
    uint32_t migCnt = 0;
    int32_t rowBase = 0;
    for (uint32_t le = 0; le < epr; le++) {
        const int32_t kept = ub(L.alloc + (homeBase + le) * R + me);
        // The home slice starts after the receivers ranked below us: they own
        // the head of the expert's global row sequence.
        int32_t g0Local = 0;
        for (uint32_t d = 0; d < me; d++) {
            g0Local += ub(L.alloc + (homeBase + le) * R + d);
        }
        const uint32_t ent = L.expertList + listLen * 4;
        ub.SetValue(ent, static_cast<int32_t>(homeBase + le));
        ub.SetValue(ent + 1, rowBase);
        ub.SetValue(ent + 2, kept);
        ub.SetValue(ent + 3, -1);  // local weight slab marker
        ub.SetValue(L.listCumsum + listLen, rowBase);
        migCnt = BalanceEmitEntrySegments(ub, L, R, E, homeBase + le, g0Local, g0Local + kept,
                                          L.entrySrc + listLen * R, L.entryOff + listLen * R, false, migCnt,
                                          migCap);
        ub.SetValue(L.keepRows + le, kept);
        rowBase += kept;
        listLen++;
    }

    // then build foreign experts token/weights/scales details
    BalanceAppendForeignEntries(R, epr, me, ub, L, listLen, migCnt, rowBase);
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
                                           GM_ADDR planKeepRows, GM_ADDR planMeta,
                                           uint32_t R, uint32_t epr,
                                           AscendC::LocalTensor<int32_t> &ub, const BalanceUbLayout &L,
                                           uint32_t listLen)
{
    const uint32_t listCap = 2 * epr;
    ub.SetValue(L.meta + 0, static_cast<int32_t>(BALANCE_PLAN_MAGIC));
    ub.SetValue(L.meta + 1, static_cast<int32_t>(listLen));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    BalanceCopyTableOut(planExpertList, ub, L.expertList, listCap * 16);
    BalanceCopyTableOut(planListCumsum, ub, L.listCumsum, listCap * 4);
    BalanceCopyTableOut(planEntrySrcCnt, ub, L.entrySrc, listCap * R * 4);
    BalanceCopyTableOut(planEntrySrcOff, ub, L.entryOff, listCap * R * 4);
    BalanceCopyTableOut(planKeepRows, ub, L.keepRows, epr * 4);
    // 8-word copy: GM DataCopy blocks must stay >= 32B; words 2..7 are padding.
    BalanceCopyTableOut(planMeta, ub, L.meta, 8 * 4);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
}

CATLASS_DEVICE void BalanceDecideAndWritePlan(AscendC::GlobalTensor<int32_t> &tokenPerExpert,
                                              AscendC::LocalTensor<int32_t> &ub, GM_ADDR planExpertList,
                                              GM_ADDR planListCumsum, GM_ADDR planEntrySrcCnt,
                                              GM_ADDR planEntrySrcOff, GM_ADDR planKeepRows,
                                              GM_ADDR planMeta, uint32_t R,
                                              uint32_t epr, uint32_t me, uint32_t m, uint32_t topK,
                                              uint32_t balanceToken, uint32_t maxOut)
{
    const uint32_t E = R * epr;
    const int64_t cap = static_cast<int64_t>(m) * topK;
    const int64_t tk = balanceToken;
    const BalanceUbLayout L = BalanceMakeLayout(R, epr);
    if (static_cast<uint64_t>(L.totalInts) * sizeof(int32_t) > BALANCE_UB_LIMIT) {
        // No plan is written - there is no fallback once balanceToken != 0.
        // The host-side UB gate rejects these launches first; defensive only.
        return;
    }

    // prepare original expert token details
    BalanceLoadCounts(tokenPerExpert, ub, L, R, epr);

    // L1 + L2 greedy; the slot bound is epr, the prefetch region size.
    BalanceRunGreedy(ub, L, R, epr, tk, cap, static_cast<int32_t>(epr));

    // Drop a migration set whose prefetch bill exceeds the critical-path saving.
    if (!BalanceMigrationPaysOff(ub, L, R, E, epr, maxOut)) {
        BalanceResetIdentity(ub, L, R, epr);
    }

    // confirm again
    const bool planOverflows = BalanceLoadExceedsBudget(ub, L, R, E, maxOut);
    ub.SetValue(L.meta + 2, planOverflows ? 1 : 0);

    // build the local/foreign experts token/weights/scales details and write out to GM
    const uint32_t listLen = BalanceBuildMyTables(R, epr, me, ub, L);
    BalanceWritePlanTables(planExpertList, planListCumsum, planEntrySrcCnt, planEntrySrcOff,
                           planKeepRows, planMeta, R, epr, ub, L, listLen);
}

CATLASS_DEVICE uint32_t BalancePlanLen(__gm__ int32_t *meta, uint32_t epr)
{
    if (static_cast<uint32_t>(meta[0]) != BALANCE_PLAN_MAGIC) {
        return epr;
    }
    const int32_t len = meta[1];
    if (len < 1 || len > 2 * static_cast<int32_t>(epr)) {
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
