/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Included after DispatchFFNCombineKernel so W2 stages share its pipeline state.

namespace Catlass::Gemm::Kernel {

template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE bool
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2OffloadOn(Params const &params)
{
    return params.w2.On() && params.balance != 0U;
}

template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE uint32_t
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::LaunchedAicNum()
{
    // Every AIC keeps computing: the copy lanes are AIV-only, so the AIC
    // loops, their SyncAll and the per-block GMM1 stage slots stay full.
    return get_block_num();
}

template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE uint32_t
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2WorkAivNum(Params const &params)
{
    return params.w2.WorkAivNum(params.aivNum);
}

// Compute blocks that join the combine tile schedule: the copy blocks sit at
// the tail, so every scheduled block keeps both subblocks for combine work.
template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE uint32_t
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2WorkBlockNum(Params const &params)
{
    return params.w2.WorkBlockNum(params.aivNum);
}

template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE uint32_t
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2CopyAivNum(Params const &params)
{
    // Whole-block count, so an odd stored lane request can never make the
    // AIC wait for a counter no copy lane owns.
    return params.w2.CopyAivNum(params.aivNum);
}

// Dedicated copy blocks sit at the TAIL of the block index and skip the
// compute sections; both subblocks of a copy block report as copy lanes.
template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE bool
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2IsCopyLane(Params const &params) const
{
    return W2OffloadOn(params) && params.w2.IsCopyLane(params.aivNum, coreIdx);
}

// Dense compute-lane id in [0, workAivNum) used by the pull and SwiGLU
// stripes, so the copy blocks do not create holes in the work partition.
template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE uint32_t
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2WorkLaneIdx(Params const &params) const
{
    return W2OffloadOn(params) ? params.w2.WorkLaneIdx(params.aivNum, coreIdx) : coreIdx;
}

template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE auto
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::ResolveGmm2Weights(Params const &params, uint32_t groupIdx,
                                                                          uint32_t groups) const -> Gmm2Weights
{
    const uint32_t expert = PlanExpert(params, groupIdx);
    const int32_t slot = PlanSlot(params, groupIdx);
    if (!W2OffloadOn(params)) {
        return {PlanWeightBase(params, slot, 2), PlanWeightBase(params, slot, 3), PlanSlabIdx(params, expert, slot)};
    }
    if (params.w2.UseSlot(groupIdx, slot, groups)) {
        return {reinterpret_cast<uint64_t>(workspaceInfo.ptrSlotW2),
                reinterpret_cast<uint64_t>(workspaceInfo.ptrSlotS2), static_cast<int64_t>(groupIdx)};
    }
    return {reinterpret_cast<uint64_t>(params.ptrB2), reinterpret_cast<uint64_t>(params.ptrScale2),
            PlanSlabIdx(params, expert, slot)};
}

template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE void
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2WaitAivReady(GM_ADDR counterAddr, uint32_t expected)
{
    AscendC::GlobalTensor<int32_t> ready;
    ready.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(counterAddr));
    const int32_t target = static_cast<int32_t>(expected);
    while (true) {
        __asm__ __volatile__("");
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(ready[0]);
        __asm__ __volatile__("");
        // At-least, not equal: a duplicate notify must not park the waiter forever.
        if (ready.GetValue(0) >= target) {
            return;
        }
        SPIN_WAIT_CYCLES();
    }
}

// AIC side: publish "this core finished GMM1 stage" (one 512B slot per core/stage).
template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE void
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2NotifyGmm1SwigluReady(uint32_t stageIdx)
{
    const uint64_t slotIdx = static_cast<uint64_t>(get_block_idx()) * DFC_SWIGLU_CHUNKS + stageIdx;
    __gm__ int32_t *slot =
        reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrGmm1SwigluReady + slotIdx * zbal::dfc::kW2Gmm1ReadyStride);
    AscendC::SetFlag<AscendC::HardEvent::FIX_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE3>(EVENT_ID0);
    AscendC::PipeBarrier<PIPE_ALL>();
    slot[0] = 1;
    zbal::dcciCacheline(reinterpret_cast<__gm__ uint8_t *>(slot));
}

// AIV side: wait every live AIC's stage flag before reading its C rows.
template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE void
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2SwigluWaitGmm1(Params const &params, uint32_t stageIdx)
{
    const uint32_t liveAicNum = LaunchedAicNum();
    zbal::ZBAL_PROF_START_LANE(params.profBuf, params.profTracePerCore, ProfLane(), ZBAL_PROF_DFC_SWIGLU_WAIT);
    for (uint32_t aicIdx = 0; aicIdx < liveAicNum; ++aicIdx) {
        const uint64_t slotIdx = static_cast<uint64_t>(aicIdx) * DFC_SWIGLU_CHUNKS + stageIdx;
        W2WaitAivReady(workspaceInfo.ptrGmm1SwigluReady + slotIdx * zbal::dfc::kW2Gmm1ReadyStride, 1);
    }
    zbal::ZBAL_PROF_STOP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), ZBAL_PROF_DFC_SWIGLU_WAIT);
}

template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE void
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2NotifyArrive(Params const &params, uint32_t groupIdx)
{
    const uint32_t copyAivIdx = params.w2.CopyLaneIdx(params.aivNum, coreIdx);
    __gm__ int32_t *slot = reinterpret_cast<__gm__ int32_t *>(
        workspaceInfo.ptrW2Arrive + static_cast<int64_t>(copyAivIdx) * zbal::dfc::kW2ArriveStride);
    AscendC::PipeBarrier<PIPE_ALL>();
    slot[0] = static_cast<int32_t>(groupIdx + 1);
    zbal::dcciCacheline(reinterpret_cast<__gm__ uint8_t *>(slot));
}

template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE void
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2WaitArrive(Params const &params, uint32_t groupIdx)
{
    const int32_t target = static_cast<int32_t>(groupIdx + 1);
    const uint32_t copyAivNum = W2CopyAivNum(params);
    zbal::ZBAL_PROF_START_LANE(params.profBuf, params.profTracePerCore, ProfLane(), ZBAL_PROF_DFC_AIC_GMM2_WAIT);
    for (uint32_t aivIdx = 0; aivIdx < copyAivNum; ++aivIdx) {
        __gm__ int32_t *slot = reinterpret_cast<__gm__ int32_t *>(
            workspaceInfo.ptrW2Arrive + static_cast<int64_t>(aivIdx) * zbal::dfc::kW2ArriveStride);
        while (true) {
            zbal::dcciCacheline(reinterpret_cast<__gm__ uint8_t *>(slot));
            if (slot[0] >= target) {
                break;
            }
            SPIN_WAIT_CYCLES();
        }
    }
    zbal::ZBAL_PROF_STOP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), ZBAL_PROF_DFC_AIC_GMM2_WAIT);
}

// Zero a per-launch sync region from the shared 4K-word zero buffer. The
// counters compare against exact targets, so a stale value from the
// previous launch would release a waiter early.
template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE void
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2ZeroSyncRegion(GM_ADDR region, int64_t bytes,
                                                                        AscendC::LocalTensor<int32_t> const &zeroUb)
    const
{
    constexpr int64_t kZeroWords = 4096;
    const int64_t words = bytes / static_cast<int64_t>(sizeof(int32_t));
    for (int64_t done = 0; done < words; done += kZeroWords) {
        const int64_t chunk = (words - done) < kZeroWords ? (words - done) : kZeroWords;
        AscendC::GlobalTensor<int32_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(region) + done);
        AscendC::DataCopy(gm, zeroUb, static_cast<uint32_t>(chunk));
    }
}

template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE void
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::ClearW2SyncRegions(Params const &params,
                                                                          AscendC::LocalTensor<int32_t> const &zeroUb)
    const
{
    const int64_t gmm1Bytes =
        static_cast<int64_t>(LaunchedAicNum()) * DFC_SWIGLU_CHUNKS * zbal::dfc::kW2Gmm1ReadyStride;
    const int64_t arriveBytes = static_cast<int64_t>(W2CopyAivNum(params)) * zbal::dfc::kW2ArriveStride;
    W2ZeroSyncRegion(workspaceInfo.ptrGmm1SwigluReady, gmm1Bytes, zeroUb);
    W2ZeroSyncRegion(workspaceInfo.ptrW2Arrive, arriveBytes, zeroUb);
}

// One group's w2/scale2 slabs from the home rank's pool region into the
// private slot `groupIdx`, striped across the copy AIV lanes.
template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE void
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2CopyGroup(Params const &params, uint32_t groupIdx)
{
    if (!W2IsCopyLane(params)) {
        return;
    }
    __gm__ int32_t *ent = reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrPlanExpertList);
    const uint32_t groups = PlanGroupCount(params);
    const int32_t slot = BalanceEntrySlot(ent, groupIdx);
    if (!params.w2.UseSlot(groupIdx, slot, groups)) {
        return;
    }
    zbal::ZBAL_PROF_START_LANE(params.profBuf, params.profTracePerCore, ProfLane(), ZBAL_PROF_DFC_W2LOAD);
    const uint32_t e = BalanceEntryExpert(ent, groupIdx);
    const uint32_t epr = static_cast<uint32_t>(params.expertPerRank);
    const uint32_t home = e / epr;
    const int64_t localIdx = static_cast<int64_t>(e % epr);
    int64_t per[4];
    BalanceSlotStrides(params, per);
    const uint64_t srcGva[2] = {remoteW2Gva_[home], remoteS2Gva_[home]};
    GM_ADDR dstBase[2] = {workspaceInfo.ptrSlotW2, workspaceInfo.ptrSlotS2};
    const uint32_t copyAivIdx = params.w2.CopyLaneIdx(params.aivNum, coreIdx);
    const uint32_t copyAivNum = W2CopyAivNum(params);
    for (uint32_t kind = 0; kind < 2; kind++) {
        const int64_t bytes = per[kind + 2];
        const int64_t seg = (bytes + copyAivNum - 1) / copyAivNum;
        const int64_t off = static_cast<int64_t>(copyAivIdx) * seg;
        if (off >= bytes) {
            continue;
        }
        const int64_t n = off + seg > bytes ? bytes - off : seg;
        AscendC::GlobalTensor<int8_t> gmSrc;
        gmSrc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(srcGva[kind]) + localIdx * bytes + off);
        gmSrc.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int8_t> gmDst;
        gmDst.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(dstBase[kind]) +
                              static_cast<int64_t>(groupIdx) * bytes + off);
        CopyGMToGM(gmDst, gmSrc, static_cast<int32_t>(n), zbal::dfc::kW2CopyChunkBytes);
    }
    zbal::ZBAL_PROF_STOP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), ZBAL_PROF_DFC_W2LOAD);
}

template<class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_, class BlockEpilogue2_,
         class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
CATLASS_DEVICE void
DispatchFFNCombineKernel<BlockMmad_, BlockScheduler_, ElementGroupList_, BlockEpilogue1_, BlockEpilogue2_, BlockMmad2_,
                         ScenarioPolicy_, QuantMode_>::W2CopyAllGroups(Params const &params)
{
    const uint32_t groups = PlanGroupCount(params);
    for (uint32_t groupIdx = 0; groupIdx < groups; ++groupIdx) {
        W2CopyGroup(params, groupIdx);
        W2NotifyArrive(params, groupIdx);
        // A copy block's AIC still runs GMM1, so its two copy lanes must also relay the dispatch bank: both subblocks
        // of that block set once per group, exactly like a work block. Copy lanes never bump DispatchReady, so the
        // global count the relay waits on comes from the work lanes alone.
        RelayDispatchNotify(params, groupIdx);
    }
    RelayDispatchDrain(params, groups);
}

} // namespace Catlass::Gemm::Kernel
