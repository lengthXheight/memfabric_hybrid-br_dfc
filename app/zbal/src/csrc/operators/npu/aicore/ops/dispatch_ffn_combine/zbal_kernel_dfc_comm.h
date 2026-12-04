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
/* Adapted from fused_deep_moe/zbal_kernel_fused_deep_moe_comm.h */

#ifndef ZBAL_KERNEL_DISPATCH_FFN_COMBINE_COMM_H
#define ZBAL_KERNEL_DISPATCH_FFN_COMBINE_COMM_H

#include "zbal_kernel_utils.h"
#include "zbal_comm_host_device_struct.h"
#include "zbal_dfc_layout.h"

namespace ZbalCam {

struct ZbalCommContext {
    __gm__ CommGroupInfo *comm;
    __gm__ uint8_t *dataWindowBase;
    __gm__ uint8_t *stateWindowBase;
    uint64_t dataWindowSize;
    uint64_t stateWindowSize;
    uint32_t myRankId;
    uint32_t worldSize;
    uint64_t localDeviceMemSize;
    // Pre-computed adjusted bases (base - myWorldRank * localDeviceMemSize), saving a GM read per access.
    uint64_t adjustedDataBase;
    uint64_t adjustedStateBase;
};

// Call once after the context fields are set, before any GetZbalDataAddr/GetZbalStateAddr.
__aicore__ inline void ZbalContextCommitAddrs(ZbalCommContext *ctx)
{
    int32_t myWorldRank = static_cast<int32_t>(ctx->comm->peerGroupRank2WorldRank[ctx->myRankId]);
    uint64_t myWorldRankU64 = static_cast<uint64_t>(myWorldRank);
    uint64_t offsetAMyRank = myWorldRankU64 * ctx->localDeviceMemSize;
    ctx->adjustedDataBase = reinterpret_cast<uint64_t>(ctx->dataWindowBase) - offsetAMyRank;
    ctx->adjustedStateBase = reinterpret_cast<uint64_t>(ctx->stateWindowBase) - offsetAMyRank;
}

// Data window address of a rank (adjustedDataBase: one less GM read).
__aicore__ inline GM_ADDR GetZbalDataAddr(ZbalCommContext *ctx, int32_t rankId, uint64_t offset)
{
    if (ctx->myRankId == static_cast<uint32_t>(rankId)) {
        return (GM_ADDR)(ctx->dataWindowBase + offset);
    }
    uint64_t worldDstPe = static_cast<uint64_t>(ctx->comm->peerGroupRank2WorldRank[rankId]);
    uint64_t dstPtr = ctx->adjustedDataBase + worldDstPe * ctx->localDeviceMemSize;
    return (GM_ADDR)(dstPtr + offset);
}

// State window address of a rank (adjustedStateBase: one less GM read).
__aicore__ inline GM_ADDR GetZbalStateAddr(ZbalCommContext *ctx, int32_t rankId, uint64_t offset)
{
    if (ctx->myRankId == static_cast<uint32_t>(rankId)) {
        return (GM_ADDR)(ctx->stateWindowBase + offset);
    }
    uint64_t worldDstPe = static_cast<uint64_t>(ctx->comm->peerGroupRank2WorldRank[rankId]);
    uint64_t dstPtr = ctx->adjustedStateBase + worldDstPe * ctx->localDeviceMemSize;
    return (GM_ADDR)(dstPtr + offset);
}

// Cache-coherent cross-rank flag helpers: clean after writes, invalidate before reads (never staged through UB).
__aicore__ inline void ZbalStateFlagSet(__gm__ uint32_t *addr, uint32_t value)
{
    AscendC::GlobalTensor<uint32_t> flag;
    flag.SetGlobalBuffer(addr);
    flag.SetValue(0, value);
    zbal::dcciCacheline(reinterpret_cast<__gm__ uint8_t *>(addr));
}

__aicore__ inline uint32_t ZbalStateFlagGet(__gm__ uint32_t *addr)
{
    zbal::dcciCacheline(reinterpret_cast<__gm__ uint8_t *>(addr));
    AscendC::GlobalTensor<uint32_t> flag;
    flag.SetGlobalBuffer(addr);
    return flag.GetValue(0);
}

#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
using zbal::dfc::DFC_RELAY_MAX_TASKS;
using zbal::dfc::DFC_RELAY_ROWS;
using zbal::dfc::DfcRelayAdaptiveDraft;
using zbal::dfc::DfcRelayGroup;
using zbal::dfc::DfcRelayRange;
using zbal::dfc::DfcRelayTask;
using zbal::dfc::DfcRelayTransfer;

__aicore__ inline uint32_t RelayAlignedRows(uint32_t begin, uint32_t rows)
{
    const uint32_t first = begin / DFC_RELAY_ROWS + (begin % DFC_RELAY_ROWS != 0);
    const uint32_t end = (begin + rows) / DFC_RELAY_ROWS;
    return first < end ? (end - first) * DFC_RELAY_ROWS : 0;
}

class DfcRelayBalancePlanner {
    static constexpr uint32_t kRankCapacity = zbal::dfc::DFC_RELAY_MAX_RANKS;
    static constexpr uint32_t kMaxPeakTrials = 8;
    static constexpr uint32_t kMaxColumnMoves = 64;
    static constexpr uint32_t kMaxColumnAmountTrials = 8;

public:
    static constexpr uint32_t kLinkBytes = kRankCapacity * kRankCapacity * sizeof(uint32_t);
    static_assert(2 * kLinkBytes <= zbal::dfc::DFC_RELAY_UB_OFFSET);

    __aicore__ inline DfcRelayBalancePlanner(__gm__ const DfcRelayRange *ranges,
                                            __gm__ DfcRelayTransfer *transfers, uint32_t ranks,
                                            AscendC::LocalTensor<uint32_t> links,
                                            AscendC::LocalTensor<uint32_t> direct)
        : ranges_(ranges), transfers_(transfers), links_(links), direct_(direct), ranks_(ranks)
    {}

    __aicore__ inline void Build(uint32_t group, const uint32_t *group_counts,
                                 __gm__ DfcRelayAdaptiveDraft *draft)
    {
        BalanceRound(InitRound(group, group_counts));
        draft->peakCount = transferCount_;
        RefineGroupColumns();
        AssignTransferRows();
        draft->transferCount = transferCount_;
    }

private:
    struct PeakBounds {
        uint32_t lower;
        uint32_t original;
    };

    struct TaskRows {
        uint16_t helper;
        uint16_t dst;
        uint32_t rows;
    };

    struct ColumnRange {
        uint32_t least;
        uint32_t most;
        uint32_t leastCount;
    };

    struct ColumnMove {
        uint32_t source;
        TaskRows transfer;
        ColumnRange worst;
        ColumnRange target;
    };

    __aicore__ static inline uint32_t Min(uint32_t a, uint32_t b)
    {
        return a < b ? a : b;
    }

    __aicore__ static inline uint32_t Max(uint32_t a, uint32_t b)
    {
        return a > b ? a : b;
    }

    __aicore__ inline uint32_t LinkIndex(uint32_t src, uint32_t dst) const
    {
        return dst * ranks_ + src;
    }

    __aicore__ inline __gm__ const DfcRelayRange *Range(uint32_t src, uint32_t dst) const
    {
        return ranges_ + src * ranks_ + dst;
    }

    __aicore__ inline PeakBounds InitRound(uint32_t group, const uint32_t *group_counts)
    {
        PeakBounds bounds{0, 0};
        uint32_t destinationPeaks[kRankCapacity];
        for (uint32_t dst = 0; dst < ranks_; ++dst) {
            uint32_t peak = 0;
            uint64_t total = 0;
            for (uint32_t src = 0; src < ranks_; ++src) {
                if (src == dst) {
                    continue;
                }
                uint32_t rows = 0;
                uint32_t movable = 0;
                // A rank without this group contributes zero direct rows and can still relay for other ranks.
                if (group < group_counts[src]) {
                    const auto *range = Range(src, dst);
                    rows = range->rows;
                    movable = RelayAlignedRows(range->begin, rows);
                }
                links_.SetValue(LinkIndex(src, dst), rows);
                direct_.SetValue(LinkIndex(src, dst), movable);
                peak = Max(peak, rows);
                total += rows;
                bounds.lower = Max(bounds.lower, rows - movable);
            }
            // At least one of the remote links must carry this destination's average final write load.
            const uint32_t average = static_cast<uint32_t>((total + ranks_ - 2) / (ranks_ - 1));
            bounds.lower = Max(bounds.lower, average);
            bounds.original = Max(bounds.original, peak);
            destinationPeaks[dst] = peak;
            uint32_t i = dst;
            while (i > 0 && destinationPeaks[destinations_[i - 1]] < peak) {
                destinations_[i] = destinations_[i - 1];
                --i;
            }
            destinations_[i] = static_cast<uint16_t>(dst);
        }
        return bounds;
    }

    __aicore__ inline TaskRows ChooseTransfer(uint32_t src, uint32_t dst, uint32_t peak, uint32_t limit)
    {
        TaskRows best{0, static_cast<uint16_t>(dst), 0};
        uint32_t bestHopPeak = peak;
        for (uint32_t helper = 0; helper < ranks_; ++helper) {
            if (helper == src || helper == dst || incoming_[helper] == DFC_RELAY_MAX_TASKS) {
                continue;
            }
            const uint32_t first = links_.GetValue(LinkIndex(src, helper));
            const uint32_t second = links_.GetValue(LinkIndex(helper, dst));
            const uint32_t hopPeak = Max(first, second);
            if (hopPeak >= peak) {
                continue;
            }
            const uint32_t rows = Min(limit, peak - hopPeak) / DFC_RELAY_ROWS * DFC_RELAY_ROWS;
            if (rows > best.rows || (rows != 0 && rows == best.rows && hopPeak + rows < bestHopPeak)) {
                best.helper = static_cast<uint16_t>(helper);
                best.rows = rows;
                bestHopPeak = hopPeak + rows;
            }
        }
        return best;
    }

    __aicore__ static inline uint32_t ShiftRows(uint32_t rows, int64_t delta)
    {
        return static_cast<uint32_t>(static_cast<int64_t>(rows) + delta);
    }

    __aicore__ inline void ShiftTransferLoads(uint32_t src, const TaskRows &transfer, int64_t delta)
    {
        const uint32_t original = LinkIndex(src, transfer.dst);
        const uint32_t first = LinkIndex(src, transfer.helper);
        const uint32_t second = LinkIndex(transfer.helper, transfer.dst);
        links_.SetValue(original, ShiftRows(links_.GetValue(original), -delta));
        links_.SetValue(first, ShiftRows(links_.GetValue(first), delta));
        links_.SetValue(second, ShiftRows(links_.GetValue(second), delta));
        direct_.SetValue(original, ShiftRows(direct_.GetValue(original), -delta));
    }

    __aicore__ inline void AddTransfer(uint32_t src, const TaskRows &transfer)
    {
        ShiftTransferLoads(src, transfer, transfer.rows);
        auto *draft = transfers_ + transferCount_++;
        draft->source = static_cast<uint8_t>(src);
        draft->helper = static_cast<uint8_t>(transfer.helper);
        draft->destination = static_cast<uint8_t>(transfer.dst);
        draft->rows = transfer.rows;
        ++outgoing_[src];
        ++incoming_[transfer.helper];
    }

    __aicore__ inline bool FitLink(uint32_t src, uint32_t dst, uint32_t peak)
    {
        const uint32_t index = LinkIndex(src, dst);
        while (links_.GetValue(index) > peak) {
            if (outgoing_[src] == DFC_RELAY_MAX_TASKS) {
                return false;
            }
            const uint32_t excess = links_.GetValue(index) - peak;
            const uint64_t needed = (static_cast<uint64_t>(excess) + DFC_RELAY_ROWS - 1) /
                                    DFC_RELAY_ROWS * DFC_RELAY_ROWS;
            const uint32_t available = direct_.GetValue(index);
            const uint32_t limit = needed < available ? static_cast<uint32_t>(needed) : available;
            const TaskRows transfer = ChooseTransfer(src, dst, peak, limit);
            if (transfer.rows == 0) {
                return false;
            }
            // Only move the excess, rounded up to a full slice. Both new hops fit the same peak.
            AddTransfer(src, transfer);
        }
        return true;
    }

    __aicore__ inline bool TryPeak(uint32_t peak)
    {
        for (uint32_t rank = 0; rank < ranks_; ++rank) {
            const uint32_t dst = destinations_[rank];
            for (uint32_t src = 0; src < ranks_; ++src) {
                if (src != dst && !FitLink(src, dst, peak)) {
                    return false;
                }
            }
        }
        return true;
    }

    __aicore__ inline void ResetTrial()
    {
        // Undo the draft in reverse order to restore link loads and task counts.
        while (transferCount_ != 0) {
            const auto *draft = transfers_ + --transferCount_;
            const uint32_t src = draft->source;
            const TaskRows transfer{draft->helper, draft->destination, draft->rows};
            ShiftTransferLoads(src, transfer, -static_cast<int64_t>(transfer.rows));
            --outgoing_[src];
            --incoming_[transfer.helper];
        }
    }

    __aicore__ inline void BalanceRound(const PeakBounds &bounds)
    {
        // Keep only plans that fit a peak below the original direct-only maximum.
        if (bounds.lower == bounds.original || TryPeak(bounds.lower)) {
            return;
        }
        ResetTrial();
        uint32_t lower = bounds.lower + 1;
        uint32_t best = bounds.original;
        for (uint32_t trial = 0; trial < kMaxPeakTrials && lower < best; ++trial) {
            const uint32_t peak = lower + (best - lower) / 2;
            if (TryPeak(peak)) {
                best = peak;
                if (lower == best) {
                    return;
                }
            } else {
                lower = peak + 1;
            }
            ResetTrial();
        }
        if (best == bounds.original && lower < best) {
            // The search budget may run out before reaching a small improvement near the original peak.
            --best;
        }
        if (best < bounds.original && !TryPeak(best)) {
            ResetTrial();
        }
    }

    __aicore__ static inline ColumnRange AddColumnRows(ColumnRange range, uint32_t rows)
    {
        if (rows < range.least) {
            range.least = rows;
            range.leastCount = 0;
        }
        range.leastCount += rows == range.least;
        range.most = Max(range.most, rows);
        return range;
    }

    __aicore__ inline ColumnRange ReadColumnRange(uint32_t dst, uint32_t skip_first = kRankCapacity,
                                                 uint32_t skip_second = kRankCapacity) const
    {
        ColumnRange range{UINT32_MAX, 0, 0};
        for (uint32_t src = 0; src < ranks_; ++src) {
            if (src != dst && src != skip_first && src != skip_second) {
                range = AddColumnRows(range, links_.GetValue(LinkIndex(src, dst)));
            }
        }
        return range;
    }

    __aicore__ static inline int32_t CompareColumnSkew(const ColumnRange &left, const ColumnRange &right)
    {
        const uint32_t left_gap = left.most - left.least;
        const uint32_t right_gap = right.most - right.least;
        const uint64_t left_score = static_cast<uint64_t>(left_gap) * Max(1, right.most);
        const uint64_t right_score = static_cast<uint64_t>(right_gap) * Max(1, left.most);
        if (left_score != right_score) {
            return left_score > right_score ? 1 : -1;
        }
        if (left_gap != right_gap) {
            return left_gap > right_gap ? 1 : -1;
        }
        // Favor filling one of several equally light links, even before the minimum changes.
        return (left.leastCount > right.leastCount) - (left.leastCount < right.leastCount);
    }

    __aicore__ static inline ColumnRange WorseColumn(const ColumnRange &left, const ColumnRange &right)
    {
        return CompareColumnSkew(left, right) > 0 ? left : right;
    }

    __aicore__ static inline bool PreferColumnMove(const ColumnMove &candidate, const ColumnMove &best)
    {
        if (best.transfer.rows == 0) {
            return true;
        }
        const int32_t worst = CompareColumnSkew(candidate.worst, best.worst);
        if (worst != 0) {
            return worst < 0;
        }
        const int32_t target = CompareColumnSkew(candidate.target, best.target);
        if (target != 0) {
            return target < 0;
        }
        if (candidate.transfer.rows != best.transfer.rows) {
            return candidate.transfer.rows < best.transfer.rows;
        }
        if (candidate.source != best.source) {
            return candidate.source < best.source;
        }
        if (candidate.transfer.dst != best.transfer.dst) {
            return candidate.transfer.dst < best.transfer.dst;
        }
        return candidate.transfer.helper < best.transfer.helper;
    }

    __aicore__ inline void TryColumnMove(uint32_t src, uint32_t helper, uint32_t dst, uint32_t target,
                                         uint32_t peak, ColumnMove &best)
    {
        if (outgoing_[src] == DFC_RELAY_MAX_TASKS || incoming_[helper] == DFC_RELAY_MAX_TASKS) {
            return;
        }
        const uint32_t first = links_.GetValue(LinkIndex(src, helper));
        const uint32_t second = links_.GetValue(LinkIndex(helper, dst));
        const uint32_t hop_peak = Max(first, second);
        if (hop_peak >= peak) {
            return;
        }
        const uint32_t available = direct_.GetValue(LinkIndex(src, dst));
        const uint32_t blocks = Min(available, peak - hop_peak) / DFC_RELAY_ROWS;
        if (blocks == 0) {
            return;
        }

        const uint32_t source_rows = links_.GetValue(LinkIndex(src, dst));
        const ColumnRange helper_rest = ReadColumnRange(helper, src);
        const ColumnRange dest_rest = ReadColumnRange(dst, src, helper);
        const ColumnRange old_worst = WorseColumn(columnRanges_[helper], columnRanges_[dst]);
        const uint32_t trials = Min(blocks, kMaxColumnAmountTrials);
        // Test a single tile and up to eight amounts across the available range.
        for (uint32_t trial = blocks <= trials ? 1 : 0; trial <= trials; ++trial) {
            const uint32_t amount = trial == 0 ? 1 : (trial * blocks + trials - 1) / trials;
            const uint32_t rows = amount * DFC_RELAY_ROWS;
            const ColumnRange after_helper = AddColumnRows(helper_rest, first + rows);
            ColumnRange after_dest = AddColumnRows(dest_rest, source_rows - rows);
            after_dest = AddColumnRows(after_dest, second + rows);
            const ColumnRange after_target = target == helper ? after_helper : after_dest;
            const ColumnRange worst = WorseColumn(after_helper, after_dest);
            if (CompareColumnSkew(after_target, columnRanges_[target]) >= 0 ||
                CompareColumnSkew(worst, old_worst) >= 0) {
                continue;
            }
            const TaskRows transfer{static_cast<uint16_t>(helper), static_cast<uint16_t>(dst), rows};
            const ColumnMove candidate{src, transfer, worst, after_target};
            if (PreferColumnMove(candidate, best)) {
                best = candidate;
            }
        }
    }

    __aicore__ inline ColumnMove ChooseColumnMove(uint32_t target, uint32_t peak)
    {
        ColumnMove best{};
        const uint32_t lightest = columnRanges_[target].least;
        for (uint32_t weak = 0; weak < ranks_; ++weak) {
            if (weak == target || links_.GetValue(LinkIndex(weak, target)) != lightest) {
                continue;
            }
            for (uint32_t peer = 0; peer < ranks_; ++peer) {
                if (peer != weak && peer != target) {
                    // Fill the light link as either a pull into the target or a push from a helper.
                    TryColumnMove(weak, target, peer, target, peak, best);
                    TryColumnMove(peer, weak, target, target, peak, best);
                }
            }
        }
        return best;
    }

    __aicore__ inline void SortColumnsBySkew()
    {
        for (uint32_t dst = 0; dst < ranks_; ++dst) {
            uint32_t pos = dst;
            while (pos > 0 && CompareColumnSkew(columnRanges_[dst], columnRanges_[destinations_[pos - 1]]) > 0) {
                destinations_[pos] = destinations_[pos - 1];
                --pos;
            }
            destinations_[pos] = static_cast<uint16_t>(dst);
        }
    }

    __aicore__ inline void RefineGroupColumns()
    {
        uint32_t peak = 0;
        for (uint32_t dst = 0; dst < ranks_; ++dst) {
            columnRanges_[dst] = ReadColumnRange(dst);
            peak = Max(peak, columnRanges_[dst].most);
        }
        for (uint32_t move = 0; move < kMaxColumnMoves && HasRefinementCapacity(); ++move) {
            SortColumnsBySkew();
            ColumnMove best{};
            for (uint32_t rank = 0; rank < ranks_; ++rank) {
                const uint32_t dst = destinations_[rank];
                if (columnRanges_[dst].most == columnRanges_[dst].least) {
                    break;
                }
                best = ChooseColumnMove(dst, peak);
                if (best.transfer.rows != 0) {
                    break;
                }
            }
            if (best.transfer.rows == 0) {
                break;
            }
            AddTransfer(best.source, best.transfer);
            const uint32_t helper = best.transfer.helper;
            const uint32_t dst = best.transfer.dst;
            columnRanges_[helper] = ReadColumnRange(helper);
            columnRanges_[dst] = ReadColumnRange(dst);
        }
    }

    __aicore__ inline bool HasRefinementCapacity() const
    {
        bool has_source = false;
        bool has_helper = false;
        for (uint32_t rank = 0; rank < ranks_; ++rank) {
            has_source = has_source || outgoing_[rank] < DFC_RELAY_MAX_TASKS;
            has_helper = has_helper || incoming_[rank] < DFC_RELAY_MAX_TASKS;
        }
        return has_source && has_helper;
    }

    __aicore__ inline void AssignTransferRows()
    {
        // The link ledger is no longer needed. Reuse it for each flow's aligned end.
        for (uint32_t i = 0; i < transferCount_; ++i) {
            const auto *transfer = transfers_ + i;
            const uint32_t src = transfer->source;
            const uint32_t dst = transfer->destination;
            const auto *range = Range(src, dst);
            const uint32_t end = (range->begin + range->rows) / DFC_RELAY_ROWS * DFC_RELAY_ROWS;
            links_.SetValue(LinkIndex(src, dst), end);
        }
        for (uint32_t i = transferCount_; i != 0; --i) {
            auto *transfer = transfers_ + i - 1;
            const uint32_t link = LinkIndex(transfer->source, transfer->destination);
            const uint32_t first = links_.GetValue(link) - transfer->rows;
            links_.SetValue(link, first);
            transfer->groupRow = first;
        }
    }

    __gm__ const DfcRelayRange *ranges_;
    __gm__ DfcRelayTransfer *transfers_;
    AscendC::LocalTensor<uint32_t> links_;
    AscendC::LocalTensor<uint32_t> direct_;
    uint32_t ranks_;
    uint16_t destinations_[kRankCapacity];
    uint32_t outgoing_[kRankCapacity] = {};
    uint32_t incoming_[kRankCapacity] = {};
    uint32_t transferCount_ = 0;
    ColumnRange columnRanges_[kRankCapacity];
};
#endif

} // namespace ZbalCam

#endif // ZBAL_KERNEL_DISPATCH_FFN_COMBINE_COMM_H
