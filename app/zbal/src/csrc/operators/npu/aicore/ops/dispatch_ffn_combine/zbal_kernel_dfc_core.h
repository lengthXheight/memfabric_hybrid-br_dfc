/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DISPATCH_FFN_COMBINE_KERNEL_HPP
#define DISPATCH_FFN_COMBINE_KERNEL_HPP

#include "kernel_operator.h"
#include "zbal_def.h"

#include "zbal_catlass_compat.h"
#include "catlass/catlass.hpp"
// After catlass: zbal_dfc_layout.h marks its helpers __aicore__ when CATLASS_DEVICE is available.
#include "zbal_dfc_layout.h"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/detail/callback.hpp"
#include "catlass/gemm_coord.hpp"
#include "dispatch_ffn_combine_kernel/utils/gemm/gemm_configs.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "dispatch_ffn_combine_kernel/utils/catlass_ext/dispatch_policy_custom.hpp"
#if !defined(CATLASS_ARCH) || CATLASS_ARCH != 3510
#include "dispatch_ffn_combine_kernel/utils/gemm/block_mmad_preload_async_fixpipe_quant.hpp"
#endif
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
// Official dav-3510 GEMM legs (W4A8 prologue, int8 GMM1/GMM2); the W4A8 half is gated on A5 like its call sites below.
#include "dispatch_ffn_combine_kernel/utils/gemm/gemm_official_legs.hpp"
#endif
#include "dispatch_ffn_combine_kernel/utils/catlass_ext/copy_gm_to_l1_custom.hpp"
#include "dispatch_ffn_combine_kernel/utils/epilogue/block_epilogue_pertoken_int8_dequant.hpp"
#include "dispatch_ffn_combine_kernel/utils/epilogue/block_epilogue_pertoken_swiglu_int8_quant.hpp"
#include "zbal_kernel_dfc_comm.h"
#include "zbal_kernel_trace.h"
#include "zbal_kernel_udma_data_op.h"
#include "dispatch_ffn_combine_kernel/utils/common/const_args.hpp"
#include "dispatch_ffn_combine_kernel/utils/common/swiglu_chunks.hpp"
#include "dispatch_ffn_combine_kernel/utils/common/layout3d.hpp"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/shared/moe_init_routing_quant_tiling_struct.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/shared/moe_init_routing_quant.cpp"
// Scenario policies must follow the moe pipeline include (PrefillDispatchStage::Run resolves it by name lookup).
#include "policy/scenario_policy.hpp"
#include "policy/prefill_policy.hpp"
#include "policy/decode_policy.hpp"
#include "policy/prefill_planner.hpp"
#include "policy/dfc_w2_offload_policy.hpp"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/fullload/moe_fullload_dynamic_int8_quant.h"
#include "dispatch_ffn_combine_kernel/unpermute/moe_token_unpermute.h"


using namespace AscendC;

namespace Catlass::Gemm::Kernel {

using namespace ZbalCam;

using zbal::dfc::Align2;
using zbal::dfc::Align8;
using zbal::dfc::Align32;
using zbal::dfc::Align128;
using zbal::dfc::Align256;
using zbal::dfc::Align512;
using zbal::dfc::DFC_PLAN_ENTRY_SLOT;
using zbal::dfc::DFC_PLAN_ENTRY_WORDS;
using zbal::dfc::DFC_DISPATCH_CHUNK_ROWS;
using zbal::dfc::DFC_SWIGLU_DONE_BYTES;
using zbal::dfc::DFC_SWIGLU_DONE_CHUNKS;
using zbal::dfc::MxScaleSlotRow;
using zbal::dfc::MxScaleTensorRow;
using zbal::dfc::S1SlabBytes;
using zbal::dfc::S2SlabBytes;
using zbal::dfc::W1SlabBytes;
using zbal::dfc::W2SlabBytes;

// Device byte arithmetic runs in int64; the shared helpers work on uint64.
__aicore__ inline int64_t DfcAlign512(int64_t bytes)
{
    return static_cast<int64_t>(Align512(static_cast<uint64_t>(bytes)));
}

// Upper bound on the m extent of a single Mmad call; 128 is the shipped cadence after the GMM2->Combine race fixes.
constexpr uint32_t MMAD_SAFE_M = 128;

// One 32B flag block per dispatch-ready counter: the AIV atomic add is only proven on a whole 32B block
// (see dispatch_combine_low_latency), and the extra words give every counter its own aligned slot.
constexpr int32_t DFC_READY_FLAG_INTS = 8;

// GMM2 -> Combine release, two channels over the same boundary:
//   - per-AIC progress slots (below) for balanced MX prefill and the w2-offload path, where the AIC must be able to
//     run groups ahead of Combine: the consumer requires every slot, so no cross-core barrier and no flag credit is
//     involved (SyncAll<true> is isAIVOnly and orders no AIC store).
//   - the hardware reverse flag for the lockstep paths (decode, int8, w4a8): its wait sleeps on the flag instead of
//     polling GM, which is the cheaper wait when the lead stays short.
constexpr uint64_t DFC_GMM2_PROGRESS_OFFSET = Align512(DFC_SWIGLU_DONE_BYTES);
constexpr int64_t DFC_GMM2_PROGRESS_WORDS =
    static_cast<int64_t>(zbal::dfc::DFC_GMM2_PROGRESS_STRIDE / sizeof(uint32_t));

// N2: number of leading groups whose GMM1 B1 weights are prefetched into L2

#ifndef DFC_B_PREFETCH_GROUPS
#define DFC_B_PREFETCH_GROUPS 2
#endif
constexpr int32_t DFC_B_PREFETCH_GROUP_CNT = DFC_B_PREFETCH_GROUPS;

__aicore__ inline void SPIN_WAIT_CYCLES()
{
    constexpr int64_t SLEEP_CYCLE = 25;
    int64_t st = AscendC::GetSystemCycle();
    while (AscendC::GetSystemCycle() - st < SLEEP_CYCLE) { ; }
}

template <class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_,
          class BlockEpilogue2_, class BlockMmad2_, class ScenarioPolicy_, zbal_quant_mode_t QuantMode_>
class DispatchFFNCombineKernel
{
public:
    static constexpr bool kIsW4A8 = QuantMode_ == QUANT_MXFP4_W4A8;
    static constexpr uint32_t kBWeightBits = kIsW4A8 ? 4u : 8u;
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
    // 3510: legacy BlockMmad is not instantiable; fp8 TUs pass the official OffBlock wrapper (no 2201 tile-copy tree).
    using BlockMmad = BlockMmad_;
    using ArchTag = Arch::AtlasA2;
    using L1TileShape = typename BlockMmad::L1TileShape;
    // 3510: the alias is a no-op (both GEMMs share OffBlockTraits' tile).
    using L1TileShape2 = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad_::ElementA::Element;
    using LayoutA = Catlass::layout::RowMajor;
    using ElementB = typename BlockMmad_::ElementB::Element;
    using LayoutB = std::conditional_t<kIsW4A8, Catlass::layout::ColumnMajor, Catlass::layout::zN>;
    using ElementC = typename BlockMmad_::ElementC::Element;
    using LayoutC = Catlass::layout::RowMajor;
    using ElementAccumulator = float;
#else
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    // GMM2's own tile.
    using L1TileShape2 = typename BlockMmad2_::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
#endif
    using ElementScale = uint64_t;
    using LayoutScale = typename layout::VectorLayout;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = typename layout::VectorLayout;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue1 = BlockEpilogue1_;
    using BlockEpilogue2 = BlockEpilogue2_;
    // GMM2 always runs the int8 requantized path; the fp8 TU passes a second int8 BlockMmad type here.
    using BlockMmad2 = BlockMmad2_;
    using ElementD1 = typename BlockEpilogue1::ElementD;
    using LayoutD1 = typename BlockEpilogue1::LayoutD;
    using ElementD2 = typename BlockEpilogue2::ElementD;
    // C2's element type: the combine epilogue's own C, i.e. the output encoding for the MX legs (fp16 for int8/W4A8).
    using ElementC2 = typename BlockEpilogue2::ElementC;
    using LayoutD2 = typename BlockEpilogue2::LayoutD;
    // Scenario traits (policy/scenario_policy.hpp): compile-time stage, count protocol and weight source.
    using ScenarioPolicy = ScenarioPolicy_;

    /// Parameters structure
    struct Params {
        // Data members
        GemmCoord problemShape;
        __gm__ ElementA *ptrA;
        LayoutA layoutA;
        LayoutA layoutA2;
        __gm__ ElementB *ptrB1;
        LayoutB layoutB1;
        __gm__ ElementB *ptrB2;
        LayoutB layoutB2;
        __gm__ ElementScale *ptrScale1;
        LayoutScale layoutScale1;
        __gm__ ElementScale *ptrScale2;
        LayoutScale layoutScale2;
        __gm__ ElementD2 *ptrOutput;
        LayoutD1 layoutD1;
        LayoutD2 layoutD2;
        GM_ADDR ptrWorkspace;
        GM_ADDR ptrExpertTokenNums;
        int32_t EP;
        int32_t listLen;
        int32_t expertPerRank;
        uint32_t maxOutputSize;
        uint32_t rank;
        uint32_t rankSize;
        int32_t ubMoveNum;
        uint64_t moeWorkspaceOffset = 0; // moe scratch offset from ptrWorkspace
        uint32_t balance = 0;
        uint32_t balanceSlots = 0;  // foreign-expert prefetch slots (balance slot budget) via tiling
        float swigluLimit = 0.0f;
        GM_ADDR epMetaGM;  // raw pointer, dereferenced only by AIV cores
        __gm__ uint64_t *profBuf = nullptr;  // ZBAL_PROF ring base (AIC-safe, injected via tiling)
        uint64_t profTracePerCore = 0;       // ring capacity per core
        uint32_t dataOpType = 0;             // combine data path (zbal_data_op_type_t)
        uint32_t smemId = 0;                 // smem shm id backing the AIV-UDMA queue table
        bool weightUdma = false;
        uint32_t aivNum = 0;
        DfcW2OffloadPolicy w2;
        // Shared-expert fusion (approach B): prefill and decode, int8 on A3/A5 or MX fp8 on A5; independent of
        // the balance plan.
        uint32_t sharedExpert = 0;
        GM_ADDR sharedW1 = nullptr;  // shared expert w1
        GM_ADDR sharedS1 = nullptr;  // shared expert w1 scales
        GM_ADDR sharedW2 = nullptr;  // shared expert w2
        GM_ADDR sharedS2 = nullptr;  // shared expert w2 scales
        //--------------
        GM_ADDR expertIdx;
        GM_ADDR moeInitRoutingQuantScale;
        GM_ADDR expandedX;
        GM_ADDR expandedRowIdx;
        GM_ADDR expertTokensCountOrCumsum;
        GM_ADDR expertTokensBeforeCapacity;
        GM_ADDR dynamicQuantScale;
        GM_ADDR probs;
        int64_t topK;
        uint64_t initRoutingQuantTilingKey;
        uint32_t epilogueCoreNum;
        optiling::MoeInitRoutingQuantTilingData moeInitRoutingQuantTilingData;
        //--------------

        // Methods
        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(GemmCoord problemShape_, uint32_t EP_, uint32_t listLen_, uint32_t expertPerRank_,
               uint32_t maxOutputSize_, uint32_t rank_, uint32_t rankSize_, int64_t topK_,
               uint64_t initRoutingQuantTilingKey_, uint32_t epilogueCoreNum_,
               GM_ADDR ptrA_, LayoutA layoutA_, LayoutA layoutA2_, GM_ADDR ptrB1_, LayoutB layoutB1_, GM_ADDR ptrB2_,
               LayoutB layoutB2_, GM_ADDR ptrScale1_, LayoutScale layoutScale1_, GM_ADDR ptrScale2_,
               LayoutScale layoutScale2_, GM_ADDR ptrOutput_, LayoutD2 layoutD1_, LayoutD2 layoutD2_,
               GM_ADDR expertIdx_, GM_ADDR moeInitRoutingQuantScale_, GM_ADDR expertTokensBeforeCapacity_,
               GM_ADDR probs_, GM_ADDR ptrWorkspace_, GM_ADDR gmExpertTokenNums_,
               int32_t ubMoveNum_, GM_ADDR epMetaGM_,
               optiling::MoeInitRoutingQuantTilingData moeInitRoutingQuantTilingData_)
            : problemShape(problemShape_),
              EP(EP_),
              listLen(listLen_),
              expertPerRank(expertPerRank_),
              maxOutputSize(maxOutputSize_),
              rank(rank_),
              rankSize(rankSize_),
              topK(topK_),
              initRoutingQuantTilingKey(initRoutingQuantTilingKey_),
              epilogueCoreNum(epilogueCoreNum_),
              ptrA(reinterpret_cast<__gm__ ElementA *>(ptrA_)),
              layoutA(layoutA_),
              layoutA2(layoutA2_),
              ptrB1(reinterpret_cast<__gm__ ElementB *>(ptrB1_)),
              layoutB1(layoutB1_),
              ptrB2(reinterpret_cast<__gm__ ElementB *>(ptrB2_)),
              layoutB2(layoutB2_),
              ptrScale1(reinterpret_cast<__gm__ ElementScale *>(ptrScale1_)),
              layoutScale1(layoutScale1_),
              ptrScale2(reinterpret_cast<__gm__ ElementScale *>(ptrScale2_)),
              layoutScale2(layoutScale2_),
              ptrOutput(reinterpret_cast<__gm__ ElementD2 *>(ptrOutput_)),
              layoutD1(layoutD1_),
              layoutD2(layoutD2_),
              expertIdx(expertIdx_),
              moeInitRoutingQuantScale(moeInitRoutingQuantScale_),
              expertTokensBeforeCapacity(expertTokensBeforeCapacity_),
              probs(probs_),
              ptrWorkspace(ptrWorkspace_),
              ptrExpertTokenNums(gmExpertTokenNums_),
              ubMoveNum(ubMoveNum_),
              epMetaGM(epMetaGM_),
              moeInitRoutingQuantTilingData(moeInitRoutingQuantTilingData_)
        {}
    };

    // Methods
    CATLASS_DEVICE
    DispatchFFNCombineKernel(Params const &params)
    {
        if ASCEND_IS_AIC {
            coreIdx = AscendC::GetBlockIdx();
            coreNum = AscendC::GetBlockNum();
        }

        if ASCEND_IS_AIV {
            coreIdx = get_block_idx() + get_subblockid() * get_block_num();
            // Use GetSubBlockNum(), not get_subblockdim(): the latter returns 1 here while the former may return 2.
            coreNum = get_block_num() * AscendC::GetSubBlockNum();
        }

        initBuffer(params);
    }

    CATLASS_DEVICE
    ~DispatchFFNCombineKernel() {}

    // AIC compiles only GMM1/GMM2, AIV only DispatchAndCombine: avoids icache pollution and extra register pressure.
    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params)
    {
        ProfStart(params, ZBAL_PROF_DFC_KERNEL_ALL);
        ProfStart(params, ZBAL_PROF_DFC_GMM1_RUN);
        GMM1(params);
        // Pair GMM1_RUN's start: an unclosed slice makes the viewer swallow KERNEL_ALL's end and
        // report every launch as "Did Not Finish".
        ProfStop(params, ZBAL_PROF_DFC_GMM1_RUN);
        // Each 0x2 channel owns its own id now, so SyncAll<true> orders only the AIVs. The GMM1 -> GMM2 turn across
        // AIC cores needs the barrier below only for the aliased C2-over-C window: C2 rows are hidden-wide while C rows
        // are ffn-wide, so only when hidden > ffn does a group's C2 store reach forward into C rows another core may
        // still be writing. All cores see the same shape, so this branch is uniform across the grid.
        AscendC::SyncAll<true>();
        if (params.problemShape.k() > params.problemShape.n()) {
            Arch::CrossCoreBarrier<0x0, PIPE_FIX>();
        }
        // GMM2 start gate: the AIC parks here until SwiGLU retires its first half.
        ProfStart(params, ZBAL_PROF_DFC_GMM2_WAIT);
        if (W2OffloadOn(params)) {
            const uint32_t chunks = SwiGLUChunkCount(PlanGroupCount(params));
            WaitSwigluDone(params, chunks < 2 ? 0 : chunks / 2 - 1);
        } else {
            AscendC::CrossCoreWaitFlag<0x2>(DFC_SWIGLU_GMM2_FLAG_ID);
        }
        ProfStop(params, ZBAL_PROF_DFC_GMM2_WAIT);
        ProfStart(params, ZBAL_PROF_DFC_GMM2_RUN);
        GMM2(params);
        ProfStop(params, ZBAL_PROF_DFC_GMM2_RUN);
        ProfStop(params, ZBAL_PROF_DFC_KERNEL_ALL);
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params)
    {
        ProfStart(params, ZBAL_PROF_DFC_KERNEL_ALL);
        DispatchAndCombine(params);
        ProfStop(params, ZBAL_PROF_DFC_KERNEL_ALL);
    }

private:
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
    // Official 3510 legs drive this instance's resource, workspace, core identity and plan/wait helpers, so befriended.
    template <class> friend struct official::Legs;
    using OfficialLegs = official::Legs<DispatchFFNCombineKernel>;
#endif

    CATLASS_DEVICE void initBuffer(Params const &params)
    {
        // Every bank stripe owns its reverse-ack counter, so each stripe starts at count 0 every launch. Both core
        // types construct the arrays (the objects are per-core), but only the producer and consumer sides touch them.
        for (uint32_t s = 0; s < DFC_COMBINE_BANK_PAIRS; ++s) {
            uint16_t dataId = 0;
            uint16_t ackId = 0;
            DfcBankPair(DFC_COMBINE_BANK_IDS, s, dataId, ackId);
            combineFlags_[s] = ReverseFlag(dataId, ackId);
        }
        // sharedExpert selects the dispatch pool: 7 pairs (19 kept spare) or the contiguous 9-pair window.
        for (uint32_t s = 0; s < DispatchBankPairs(params); ++s) {
            uint16_t dataId = 0;
            uint16_t ackId = 0;
            if (params.sharedExpert != 0) {
                DfcBankPair(DFC_DISPATCH_BANK_IDS_ON, s, dataId, ackId);
            } else {
                DfcBankPair(DFC_DISPATCH_BANK_IDS_OFF, s, dataId, ackId);
            }
            dispatchFlags_[s] = ReverseFlag(dataId, ackId);
        }
        workspaceInfo = WorkspaceInfo(params);
        cumsumMM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrcumsumMM));
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(workspaceInfo.ptrA));
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrC));
        gmPermutedToken.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD1 *>(workspaceInfo.ptrPermutedToken));
        gmC2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC2 *>(workspaceInfo.ptrC2));
        gmPerTokenScale1.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementPerTokenScale *>(workspaceInfo.ptrPerTokenScale));
        gmXScale8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrMoeXScale8));
        gmPerTokenScale2.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementPerTokenScale *>(workspaceInfo.ptrPerTokenScale2));
        gmXScale2.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrXScale2));
        eprCumsum.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrEprCumsum));
        // Shared-expert workspace regions (always reserved).
        gmAShared.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrAShared));
        gmASharedScale.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementPerTokenScale *>(workspaceInfo.ptrASharedScale));
        gmCShared.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrCShared));
        gmPermutedShared.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD1 *>(workspaceInfo.ptrPermutedShared));
        gmScale2Shared.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementPerTokenScale *>(workspaceInfo.ptrScale2Shared));
        gmC2Shared.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrC2Shared));
        gmSharedOut.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD2 *>(workspaceInfo.ptrSharedOut));
    }

    // Row base of gmPermutedToken: MX fp8 rows are 512B-padded (k2 rounded up), int8 rows keep the plain k2 stride.
    CATLASS_DEVICE int64_t PermutedTokenRowOffset(Params const &params, uint32_t row) const
    {
        constexpr bool kMxRequant = Gemm::Tile::IsMxFp8Payload<ElementD1>::value;
        const uint32_t k2 = static_cast<uint32_t>(params.problemShape.n()) / 2;
        if constexpr (kMxRequant) {
            return static_cast<int64_t>(row) * DfcAlign512(k2);
        } else {
            return static_cast<int64_t>(row) * k2;
        }
    }

    template <typename T>
    CATLASS_DEVICE void CopyGMToGM(AscendC::GlobalTensor<T> dst, AscendC::GlobalTensor<T> src,
                                   int32_t elemNum, int32_t ubMoveNum)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

        using TType = Gemm::GemmType<T, layout::RowMajor>;
        using CopyGmToUb = Epilogue::Tile::CopyGm2Ub<ArchTag, TType>;
        using CopyUbToGm = Epilogue::Tile::CopyUb2Gm<ArchTag, TType>;
        CopyGmToUb copyGmToUb;
        CopyUbToGm copyUbToGm;
        constexpr int32_t BufferNum = 2;
        int tmpBufferSize = ubMoveNum;  // elements per chunk, sized by the caller
        AscendC::LocalTensor<T> tmpBuffer1 = resource.ubBuf.template GetBufferByByte<T>(0);
        tmpBuffer1.SetSize(tmpBufferSize);
        int tmpBufferOffset = ubMoveNum * sizeof(T);  // second buffer sits right behind the first
        AscendC::LocalTensor<T> tmpBuffer2 = resource.ubBuf.template GetBufferByByte<T>(tmpBufferOffset);
        tmpBuffer2.SetSize(tmpBufferSize);

        // [ReduceScatter] 2. Pre Interface Sync
        int pingpongId = 0;
        auto processCount = CeilDiv(elemNum, ubMoveNum);
        for (uint32_t processIndex = 0; processIndex < processCount; ++processIndex) {
            uint32_t curProcessNum =
                (processIndex == processCount - 1) ? elemNum - ubMoveNum * (processCount - 1) : ubMoveNum;
            AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
            AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
            auto processOffset = processIndex * ubMoveNum;

            auto inputOffset = processOffset;
            auto outputOffset = processOffset;
            // [ReduceScatter] 2. Pre Interface Sync
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
            // [ReduceScatter] 3. Start shmem_mte_get_mem_nbi
            copyGmToUb(buf, src[inputOffset], layout::RowMajor{1, curProcessNum}, layout::RowMajor{1, curProcessNum});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
            copyUbToGm(dst[outputOffset], buf, layout::RowMajor{1, curProcessNum}, layout::RowMajor{1, curProcessNum});

            // [ReduceScatter] 4. Post Interface Sync
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
            pingpongId = (pingpongId + 1) % BufferNum;
        }
        // [ReduceScatter] 4. Post Interface Sync

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

    // Copy each token row plus trailing 4B scale together, then write them apart; self/remote ranks share this path.
    template <typename T>
    CATLASS_DEVICE void CopyGMToGMPerToken(AscendC::GlobalTensor<T> dst, AscendC::GlobalTensor<float> dstScale,
                                           AscendC::GlobalTensor<T> src, int32_t rows, int32_t hiddenSize)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

        constexpr int32_t BufferNum = 2;
        AscendC::LocalTensor<T> tmpBuffer1 = resource.ubBuf.template GetBufferByByte<T>(0);
        constexpr int tmpBufferOffset = 96 * 1024;  // half of UB
        AscendC::LocalTensor<T> tmpBuffer2 = resource.ubBuf.template GetBufferByByte<T>(tmpBufferOffset);
        uint32_t copyInNum = hiddenSize + ALIGN_512;
        // [ReduceScatter] 2. Pre Interface Sync
        int pingpongId = 0;
        for (uint32_t processIndex = 0; processIndex < rows; ++processIndex) {
            AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
            AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
            AscendC::LocalTensor<float> bufScale = buf[hiddenSize].template ReinterpretCast<float>();
            auto inputOffset = processIndex * copyInNum;
            auto outputOffset = processIndex * hiddenSize;
            // [ReduceScatter] 2. Pre Interface Sync
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
            // [ReduceScatter] 3. Start shmem_mte_get_mem_nbi
            AscendC::DataCopy(buf, src[inputOffset], copyInNum);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
            AscendC::DataCopy(dst[outputOffset], buf, hiddenSize);
            AscendC::DataCopyPad(dstScale[processIndex], bufScale, {1, 4, 0, 0, 0});

            // [ReduceScatter] 4. Post Interface Sync
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
            pingpongId = (pingpongId + 1) % BufferNum;
        }
        // [ReduceScatter] 4. Post Interface Sync

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

    // MXFP8 variant: moe rows keep (e8m0 at Ceil(h,256)*256, stride h+512); payload dense in gmA, e8m0 in gmXScale8.
    template <typename T>
    CATLASS_DEVICE void CopyGMToGMPerTokenMx(AscendC::GlobalTensor<T> dst,
                                             AscendC::GlobalTensor<int8_t> dstScale8,
                                             AscendC::GlobalTensor<T> src, int32_t rows, int32_t hiddenSize)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

        constexpr int32_t BufferNum = 2;
        AscendC::LocalTensor<T> tmpBuffer1 = resource.ubBuf.template GetBufferByByte<T>(0);
        constexpr int tmpBufferOffset = 96 * 1024;  // half of UB
        AscendC::LocalTensor<T> tmpBuffer2 = resource.ubBuf.template GetBufferByByte<T>(tmpBufferOffset);
        uint32_t copyInNum = hiddenSize + ALIGN_512;
        uint32_t scaleSrcOffset = (static_cast<uint32_t>(hiddenSize) + 255U) / 256U * 256U;
        uint32_t scaleBytes = (static_cast<uint32_t>(hiddenSize) + 31U) / 32U;  // one e8m0 per 32 elements
        uint32_t scaleBytesAlign = (scaleBytes + 31U) / 32U * 32U;
        int pingpongId = 0;
        for (uint32_t processIndex = 0; processIndex < static_cast<uint32_t>(rows); ++processIndex) {
            AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
            AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
            AscendC::LocalTensor<int8_t> bufScale = buf[scaleSrcOffset].template ReinterpretCast<int8_t>();
            auto inputOffset = processIndex * copyInNum;
            auto outputOffset = processIndex * static_cast<uint32_t>(hiddenSize);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
            AscendC::DataCopy(buf, src[inputOffset], copyInNum);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
            AscendC::DataCopy(dst[outputOffset], buf, hiddenSize);
            AscendC::DataCopyPad(dstScale8[processIndex * scaleBytesAlign], bufScale, {1, scaleBytes, 0, 0, 0});

            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
            pingpongId = (pingpongId + 1) % BufferNum;
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

    CATLASS_DEVICE
    void GetCumsumForMMAIV(AscendC::GlobalTensor<int32_t> &tokenPerExpert, AscendC::GlobalTensor<int32_t> &result,
                           uint32_t expertPerRank, uint32_t rankId, uint32_t EP, const Params &params)
    {
        // tokenPerExpert counts indexed [srcEpIdx][rankId][expertGroup]; prefix-summed across ranks into cumsumMM rows.
        uint32_t numPerCoreAligned = AlignUp(EP * expertPerRank, 128u);
        (void)numPerCoreAligned;

        // Staging must not alias offset 0 (the acceptance buffer): a lagging row load republishes stale counts.
        constexpr uint32_t kCumsumUbOff = 96 * 1024;
        AscendC::LocalTensor<int32_t> tmpBuffer1 = resource.ubBuf.template GetBufferByByte<int32_t>(kCumsumUbOff);

        // Rows may not be 32B-aligned, so stage each at 32B-aligned UB offsets and use DataCopyPad for unaligned GM.
        uint32_t rowInts = AlignUp(expertPerRank * static_cast<uint32_t>(sizeof(int32_t)), 32u) /
                           static_cast<uint32_t>(sizeof(int32_t));
        AscendC::DataCopyExtParams copyParams{1, expertPerRank * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0U};

        // Read each source rank's counts into a contiguous UB buffer: [srcEpIdx][rankId][expertGroup] by rankId.
        for (uint32_t dstEpIdx = 0; dstEpIdx < EP; ++dstEpIdx) {
            AscendC::DataCopyPad(tmpBuffer1[dstEpIdx * rowInts],
                                 tokenPerExpert[tokenPerExpertLayout(dstEpIdx, rankId, 0)], copyParams, padParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        // Prefix sum across ranks: row i = row i + row (i-1).
        for (uint32_t i = 1; i < EP; ++i) {
            AscendC::Add(tmpBuffer1[i * rowInts], tmpBuffer1[i * rowInts], tmpBuffer1[(i - 1) * rowInts],
                         expertPerRank);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Write the prefix-sum table contiguously to cumsumMM via the byte-length DataCopyParams DataCopyPad overload.
        AscendC::DataCopyParams writeParams{1, static_cast<uint16_t>(expertPerRank * sizeof(int32_t)), 0, 0};
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t dstEpIdx = 0; dstEpIdx < EP; ++dstEpIdx) {
            AscendC::DataCopyPad(result[dstEpIdx * expertPerRank], tmpBuffer1[dstEpIdx * rowInts], writeParams);
        }
        AscendC::PipeBarrier<PIPE_MTE3>();

        (void)rankId;
    }

    // Prof ring lane: 3*block+0 AIC, +1/+2 its AIV subblocks; derived from core indices only, never from aivNum.
    CATLASS_DEVICE uint32_t ProfLane() const
    {
        if ASCEND_IS_AIC {
            return 3 * coreIdx;
        }
        return 3 * get_block_idx() + 1 + get_subblockid();
    }

    // Lane boundary markers: the ring and lane arguments live here so every call site stays one line.
    CATLASS_DEVICE void ProfStart(Params const &params, zbal_profiling_name_t lane)
    {
        zbal::ZBAL_PROF_START_LANE(params.profBuf, params.profTracePerCore, ProfLane(), lane);
    }

    CATLASS_DEVICE void ProfStop(Params const &params, zbal_profiling_name_t lane)
    {
        zbal::ZBAL_PROF_STOP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), lane);
    }

    // Dispatch -> GMM1 readiness lives in workspace: one counter per plan group. Every AIV lane bumps its group
    // counter once that lane's own MTE3 copies are queued (drain first), so a lane never idles at a grid barrier
    // waiting for the slowest peer's slice, and the AIC waits for aivNum bumps instead of a broadcast flag.
    using ReverseFlag = Arch::CrossCoreFlagWithReverse<DFC_FLAG_REVERSE_DEPTH>;

    CATLASS_DEVICE __gm__ int32_t *DispatchReadyAddr() const
    {
        return reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrDispatchReady);
    }

    // AIC: this core's GMM2 progress slot (rounds retired); one cache line per launched AIC core.
    CATLASS_DEVICE __gm__ uint32_t *Gmm2ProgressAddr() const
    {
        return reinterpret_cast<__gm__ uint32_t *>(workspaceInfo.ptrSwigluDone + DFC_GMM2_PROGRESS_OFFSET) +
               static_cast<int64_t>(coreIdx) * DFC_GMM2_PROGRESS_WORDS;
    }

    // Invalidate before reading flags published by another core.
    CATLASS_DEVICE static uint32_t ReadWorkspaceFlag(__gm__ uint32_t *addr)
    {
        zbal::dcciCacheline(reinterpret_cast<__gm__ uint8_t *>(addr));
        return *reinterpret_cast<__gm__ volatile uint32_t *>(addr);
    }

    // AIV: release GMM1 once per launch; core 1 zeroed the counters before the grid barrier that precedes this set.
    CATLASS_DEVICE void ReleaseDispatchToGmm1()
    {
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(DFC_DISPATCH_START_FLAG_ID);
    }

    // AIV: atomic-add one 32B block whose word 0 carries value. The whole block must be written because the atomic add
    // is only proven on a 32B granularity (see dispatch_combine_low_latency).
    CATLASS_DEVICE void AddReadyBlock(__gm__ int32_t *addr, int32_t value)
    {
        AscendC::LocalTensor<int32_t> oneUb = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        for (int32_t i = 0; i < DFC_READY_FLAG_INTS; i++) {
            oneUb.SetValue(i, i == 0 ? value : 0);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<int32_t> cnt;
        cnt.SetGlobalBuffer(addr, DFC_READY_FLAG_INTS);
        AscendC::SetAtomicAdd<int32_t>();
        AscendC::DataCopy(cnt, oneUb, DFC_READY_FLAG_INTS);
        // Retire the add while atomic mode is still armed: SetAtomicNone is a pipe setting, not a queued op, so
        // disabling it first would turn a late add into a plain store and the counter would never reach its bound.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetAtomicNone();
    }

    // AIV: this lane's slice of the group is queued; the add rides the same MTE3 queue behind those copies, so the
    // counter reaching aivNum proves every lane's data landed without an explicit cross-core barrier.
    CATLASS_DEVICE void AddDispatchReady(uint32_t group)
    {
        AddReadyBlock(DispatchReadyAddr() + static_cast<int64_t>(group) * DFC_READY_FLAG_INTS, 1);
    }

    // (group, chunk) readiness counter. chunk = row / DFC_DISPATCH_CHUNK_ROWS inside the group.
    CATLASS_DEVICE __gm__ int32_t *DispatchChunkAddr(Params const &params, uint32_t group, uint32_t chunk) const
    {
        const uint64_t chunks = zbal::dfc::DfcDispatchChunkCount(static_cast<uint64_t>(params.maxOutputSize));
        return reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrDispatchChunks) +
               (static_cast<int64_t>(group) * static_cast<int64_t>(chunks) + static_cast<int64_t>(chunk)) *
                   DFC_READY_FLAG_INTS;
    }

    // AIC: a GMM1 M-tile's rows are in GM; the counter sums every lane's published slice of this chunk.
    CATLASS_DEVICE void WaitDispatchChunk(Params const &params, uint32_t group, uint32_t chunk, uint32_t rows)
    {
        __gm__ uint32_t *cnt = reinterpret_cast<__gm__ uint32_t *>(DispatchChunkAddr(params, group, chunk));
        ProfStop(params, ZBAL_PROF_DFC_GMM1_WORK);
        ProfStart(params, ZBAL_PROF_DFC_GMM1_WAIT);
        while (ReadWorkspaceFlag(cnt) < rows) {
            SPIN_WAIT_CYCLES();
        }
        ProfStop(params, ZBAL_PROF_DFC_GMM1_WAIT);
        ProfStart(params, ZBAL_PROF_DFC_GMM1_WORK);
    }

    // Chunk-level dispatch release: only the official MXFP8 GMM1 (non-W4A8) consumes per-chunk readiness, and only for
    // home groups, whose weights are local so no weight prefetch has to land before the first tile.
    CATLASS_DEVICE bool UsesDispatchChunks(Params const &params, int32_t slot) const
    {
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
        if constexpr (Gemm::Tile::IsMxFp8Payload<ElementA>::value && !kIsW4A8) {
            return BalanceEnabled(params) && slot < 0;
        }
#endif
        return false;
    }

    // AIV: same predicate the AIC applies before it skips the group handshake. BalanceEnabled is checked before
    // PlanSlot so the identity path, which has no plan table, never reads it.
    CATLASS_DEVICE bool ChunkReleasedGroup(Params const &params, uint32_t group) const
    {
        return BalanceEnabled(params) && UsesDispatchChunks(params, PlanSlot(params, group));
    }

    // AIV: publish one SwiGLU chunk. The MTE3 drain retires this lane's permuted copies, then the add makes the
    // counter reach epilogueCoreNum only after every lane landed, mirroring AddDispatchReady's handshake.
    CATLASS_DEVICE void AddSwigluChunkDone(uint32_t chunk)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::LocalTensor<int32_t> oneUb = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        for (int32_t i = 0; i < DFC_READY_FLAG_INTS; i++) {
            oneUb.SetValue(i, i == 0 ? 1 : 0);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<int32_t> cnt;
        cnt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrSwigluDone) +
                                static_cast<int64_t>(chunk) * DFC_READY_FLAG_INTS, DFC_READY_FLAG_INTS);
        AscendC::SetAtomicAdd<int32_t>();
        AscendC::DataCopy(cnt, oneUb, DFC_READY_FLAG_INTS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetAtomicNone();
    }

    // AIC: consume the start release; the counters are zeroed and visible by then.
    CATLASS_DEVICE void WaitDispatchStart()
    {
        AscendC::CrossCoreWaitFlag<0x2>(DFC_DISPATCH_START_FLAG_ID);
    }

    CATLASS_DEVICE void WaitDispatchReady(Params const &params, uint32_t group) const
    {
        __gm__ uint32_t *cnt = reinterpret_cast<__gm__ uint32_t *>(DispatchReadyAddr()) +
                               static_cast<int64_t>(group) * DFC_READY_FLAG_INTS;
        // epilogueCoreNum carries the AIV lane count, so it is the exact number of bumps this group needs.
        const uint32_t want = params.epilogueCoreNum;
        while (ReadWorkspaceFlag(cnt) != want) {
            SPIN_WAIT_CYCLES();
        }
    }

    // Dispatch bank: sharedExpert picks 7 or 9 pairs, and both the relay (producer) and Gmm1WaitGroups (consumer)
    // resolve a stripe through these helpers so the mapping cannot drift between the two ends.
    CATLASS_DEVICE static uint32_t DispatchBankPairs(Params const &params)
    {
        return params.sharedExpert != 0 ? DFC_DISPATCH_BANK_PAIRS_ON : DFC_DISPATCH_BANK_PAIRS_OFF;
    }

    CATLASS_DEVICE ReverseFlag &DispatchBankFlag(Params const &params, uint32_t stripe)
    {
        return dispatchFlags_[stripe % DispatchBankPairs(params)];
    }

    // Consumes dispatch flags up to targetGroup inclusive; no-op when already synced.
    CATLASS_DEVICE void Gmm1WaitGroups(Params const &params, uint32_t targetGroup, uint32_t &syncGroupIdx)
    {
        if (syncGroupIdx > targetGroup) {
            return;
        }
        // AIC starvation window: the wait returns only after this group's AIV pull (tokens + weight prefetch) landed.
        ProfStart(params, ZBAL_PROF_DFC_GMM1_WAIT);
        for (; syncGroupIdx <= targetGroup; syncGroupIdx++) {
            // R1: hardware sleep on the bank stripe; the relay sets it only after the global counter reached aivNum.
            Arch::CrossCoreWaitFlagWithReverse<0x2, PIPE_FIX>(DispatchBankFlag(params, syncGroupIdx));
        }
        ProfStop(params, ZBAL_PROF_DFC_GMM1_WAIT);
    }

    // AIV: notify the stripe of group (doneGroup - L). This lane has already added its own bump for every group up to
    // doneGroup, so the lagging group's global count is normally satisfied and the wait below does not spin.
    CATLASS_DEVICE void RelayDispatchNotify(Params const &params, uint32_t doneGroup)
    {
        if (doneGroup < DFC_DISPATCH_RELAY_LOOKAHEAD) {
            return;
        }
        const uint32_t group = doneGroup - DFC_DISPATCH_RELAY_LOOKAHEAD;
        WaitDispatchReady(params, group);
        // Chunk-released groups are woken by the (group, chunk) counters, so the AIC never waits on this stripe.
        // Skipping the set keeps both ends at zero and the bank mapping 1:1.
        if (ChunkReleasedGroup(params, group)) {
            return;
        }
        Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_MTE3>(DispatchBankFlag(params, group));
    }

    // AIV: drain the lagging tail groups so every non-chunk group gets exactly one set per lane, including empty
    // groups. Chunk-released groups are skipped here as well to stay 1:1 with the AIC's skipped waits.
    CATLASS_DEVICE void RelayDispatchDrain(Params const &params, uint32_t groups)
    {
        const uint32_t lag = groups < DFC_DISPATCH_RELAY_LOOKAHEAD ? groups : DFC_DISPATCH_RELAY_LOOKAHEAD;
        for (uint32_t group = groups - lag; group < groups; ++group) {
            WaitDispatchReady(params, group);
            if (ChunkReleasedGroup(params, group)) {
                continue;
            }
            Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_MTE3>(DispatchBankFlag(params, group));
        }
    }

    CATLASS_DEVICE void WaitSwigluDone(Params const &params, uint32_t chunk) const
    {
        auto *cnt = reinterpret_cast<__gm__ uint32_t *>(workspaceInfo.ptrSwigluDone) +
                    static_cast<int64_t>(chunk) * DFC_READY_FLAG_INTS;
        while (ReadWorkspaceFlag(cnt) != params.epilogueCoreNum) {
            SPIN_WAIT_CYCLES();
        }
    }

    CATLASS_DEVICE void ReleaseSwiglu(Params const &params, uint32_t chunk)
    {
        if (W2OffloadOn(params)) {
            W2NotifyGmm1SwigluReady(chunk);
        } else {
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(DFC_GMM1_SWIGLU_FLAG_ID);
        }
    }

    // AIC: drain the fixpipe behind this core's C2 stores, then publish the round count it retired in its own slot.
    // The store rides behind the drain, so a consumer that sees the count sees this core's rows as well.
    CATLASS_DEVICE void PublishGmm2Retired(uint32_t retiredRounds)
    {
        AscendC::PipeBarrier<PIPE_FIX>();
        ZbalStateFlagSet(Gmm2ProgressAddr(), retiredRounds);
    }

    // Only the w2-offload path still publishes in the slots; every other GMM2 round walks the bank stripes.
    CATLASS_DEVICE static bool UseGmm2ProgressSlots(Params const &params)
    {
        return W2OffloadOn(params);
    }

    // AIC: one GMM2 round retired. No AIC-side barrier can order a single-core publish (SyncAll<true> is isAIVOnly),
    // so the slot channel has every core publish its own progress; the flag channel counts the sets per core.
    CATLASS_DEVICE void ReleaseGmm2Group(Params const &params, uint32_t group)
    {
        if (UseGmm2ProgressSlots(params)) {
            PublishGmm2Retired(group + 1);
        } else {
            AscendC::PipeBarrier<PIPE_FIX>();
            Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_FIX>(combineFlags_[group % DFC_COMBINE_BANK_PAIRS]);
        }
    }

    // AIC: block until SwiGLU has published the chunk covering needRow rows. A group may neither read a permuted row
    // SwiGLU has not written (permutedToken aliases A) nor rewrite a C row SwiGLU has not retired (C2 row is wider).
    CATLASS_DEVICE void WaitSwigluChunk(Params const &params, uint32_t needRow, const uint32_t *chunkRow,
                                        uint32_t nChunks, uint32_t &nextChunk)
    {
        ProfStart(params, ZBAL_PROF_DFC_GMM2_HALF_WAIT);
        while (nextChunk < nChunks && chunkRow[nextChunk] < needRow) {
            WaitSwigluDone(params, nextChunk);
            ++nextChunk;
        }
        ProfStop(params, ZBAL_PROF_DFC_GMM2_HALF_WAIT);
    }

    // Rows of group g as the GMM2 loops see them: PlanGroupM truncated at maxOutputSize.
    CATLASS_DEVICE uint32_t Gmm2GroupRows(Params const &params, uint32_t g, int64_t done) const
    {
        if (done >= static_cast<int64_t>(params.maxOutputSize)) {
            return 0;
        }
        const int64_t rows = static_cast<int64_t>(PlanGroupM(params, g));
        if (done + rows > static_cast<int64_t>(params.maxOutputSize)) {
            return static_cast<uint32_t>(static_cast<int64_t>(params.maxOutputSize) - done);
        }
        return static_cast<uint32_t>(rows);
    }

    // Group boundary whose cumulative rows are closest to idx/total of the plan rows. Balance makes per-group rows
    // very uneven, so a fixed group index would put almost every row in the first chunk. Returns 0 when there is
    // nothing to split.
    CATLASS_DEVICE uint32_t EpilogueSplitGroup(Params const &params, uint32_t groups, uint32_t total = 2,
                                               uint32_t idx = 1) const
    {
        if (groups < 2) {
            return 0;
        }
        int64_t rows = 0;
        int64_t done = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t inGroup = Gmm2GroupRows(params, g, done);
            done += inGroup;
            rows += inGroup;
        }
        const int64_t want = rows * static_cast<int64_t>(idx);
        int64_t best = rows * static_cast<int64_t>(total);
        uint32_t split = groups - 1;
        int64_t acc = 0;
        done = 0;
        for (uint32_t g = 0; g + 1 < groups; ++g) {
            const uint32_t inGroup = Gmm2GroupRows(params, g, done);
            done += inGroup;
            acc += inGroup;
            const int64_t diff = acc * static_cast<int64_t>(total) - want;
            const int64_t mag = diff < 0 ? -diff : diff;
            if (mag < best) {
                best = mag;
                split = g + 1;
            }
        }
        return split;
    }

    // Row start of every SwiGLU chunk plus the end at index n (all clamped at maxOutputSize).
    CATLASS_DEVICE void SwiGLUChunkRows(Params const &params, uint32_t groups, uint32_t n,
                                        uint32_t (&rows)[DFC_SWIGLU_CHUNKS + 1]) const
    {
        int64_t done = 0;
        uint32_t g = 0;
        rows[0] = 0;
        for (uint32_t c = 1; c <= n; ++c) {
            const uint32_t bound = (c == n) ? groups : EpilogueSplitGroup(params, groups, n, c);
            for (; g < bound; ++g) {
                done += static_cast<int64_t>(Gmm2GroupRows(params, g, done));
            }
            rows[c] = static_cast<uint32_t>(done);
        }
    }

    // Group boundaries at which GMM1 releases the next SwiGLU chunk (chunk n-1 is the final release after the loop).
    CATLASS_DEVICE void SwiGLUBounds(Params const &params, uint32_t groups, uint32_t n,
                                     uint32_t (&bounds)[DFC_SWIGLU_CHUNKS]) const
    {
        for (uint32_t c = 1; c < n; ++c) {
            bounds[c - 1] = EpilogueSplitGroup(params, groups, n, c);
        }
    }

    // Consumer: every AIC core's slot must reach wantRounds, because each core retires rounds in order and publishes
    // only after its fixpipe drained. The GM scan is the expensive part of this channel, so remember the smallest
    // value a completed scan ever saw: slots are monotone, so that floor covers every later group until the consumer
    // catches up with the producer, and a scan then costs nothing again.
    CATLASS_DEVICE void WaitGmm2Retired(Params const &params, uint32_t wantRounds)
    {
        auto *base = reinterpret_cast<__gm__ uint32_t *>(workspaceInfo.ptrSwigluDone + DFC_GMM2_PROGRESS_OFFSET);
        const uint32_t aicNum = params.aivNum / 2U;
        while (gmm2SlotFloor_ < wantRounds) {
            uint32_t floor = 0xFFFFFFFFU;
            for (uint32_t c = 0; c < aicNum; ++c) {
                const uint32_t retired = ReadWorkspaceFlag(base + static_cast<int64_t>(c) * DFC_GMM2_PROGRESS_WORDS);
                if (retired < floor) {
                    floor = retired;
                }
            }
            if (floor >= wantRounds) {
                gmm2SlotFloor_ = floor;
            } else {
                SPIN_WAIT_CYCLES();
            }
        }
    }

    // One wait per group, on whichever channel this TU uses: the slots need every AIC core past the round, while the
    // bank flag consumes one round per core set. syncLoopIdx is the group cursor (consumption is strictly in order),
    // so the stripe is exactly group % pairs and stays monotone across calls.
    CATLASS_DEVICE void CombineWaitGmm2Group(Params const &params, uint32_t targetGroup, int32_t &syncLoopIdx)
    {
        if (syncLoopIdx > static_cast<int32_t>(targetGroup)) {
            return;
        }
        if (UseGmm2ProgressSlots(params)) {
            WaitGmm2Retired(params, targetGroup + 1U);
        } else {
            while (syncLoopIdx <= static_cast<int32_t>(targetGroup)) {
                const uint32_t stripe = static_cast<uint32_t>(syncLoopIdx) % DFC_COMBINE_BANK_PAIRS;
                Arch::CrossCoreWaitFlagWithReverse<0x2, PIPE_MTE3>(combineFlags_[stripe]);
                ++syncLoopIdx;
            }
        }
        syncLoopIdx = static_cast<int32_t>(targetGroup) + 1;
    }

    CATLASS_DEVICE void SwigluWaitGmm1(Params const &params)
    {
        // AIV idle here until GMM1 retires the rows of the next SwiGLU chunk.
        ProfStart(params, ZBAL_PROF_DFC_SWIGLU_WAIT);
        AscendC::CrossCoreWaitFlag<0x2>(DFC_GMM1_SWIGLU_FLAG_ID);
        ProfStop(params, ZBAL_PROF_DFC_SWIGLU_WAIT);
    }

#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
    // Official MX fp8 GEMM1: BlockMmadTla handles load/Mmad/fixpipe; only the group loop and handshakes stay ours.
    CATLASS_DEVICE
    void Gmm1OfficialMx(Params const &params, uint32_t coreIdx, uint32_t coreNum, uint32_t &syncGroupIdx)
    {
        using OffArch = Arch::Ascend950;
        // Decode tracks the TU element type: GetL0Element maps e4m3/e5m2 to matching mx_fp8 types; never hardcode.
        using OffElem = std::conditional_t<kIsW4A8, W4A8Gemm::A, ElementA>;
        using OffScale = float8_e8m0_t;
        using OffC = half;  // gmC region is fp16: the AIV epilogues decode it via the kernel-level CType
                            // (hardcoded float16_t), NOT the TU's CType_ - bf16 bytes read as fp16 = garbage
        using TagB = Catlass::layout::ColumnMajor;
        using TagC = Catlass::layout::RowMajor;
        const uint32_t nTotal = params.problemShape.n();
        const uint32_t kTotal = params.problemShape.k();
        const uint32_t kb = (kTotal + 31) / 32;
        // python pads each scale row to 32B.
        const uint32_t kbRow = static_cast<uint32_t>(Align32(kb));
        const uint32_t kbGroupRow = static_cast<uint32_t>(Align8(kb));
        auto layoutScaleA = tla::MakeLayout(
            tla::MakeShape(static_cast<uint32_t>(1), tla::MakeShape(Int<2>{}, (kb + 1) / 2)),
            tla::MakeStride(kbRow, tla::MakeStride(Int<1>{}, Int<2>{})),
            tla::MakeShape(static_cast<uint32_t>(1), kb));
        auto layoutScaleB = tla::MakeLayout(
            tla::MakeShape(tla::MakeShape(Int<2>{}, (kb + 1) / 2), nTotal),
            tla::MakeStride(tla::MakeStride(Int<1>{}, Int<2>{}), kbGroupRow),
            tla::MakeShape(kb, nTotal));
        using ScaleLA = decltype(layoutScaleA);
        using ScaleLB = decltype(layoutScaleB);
        using OffMxBlock = typename MxOfficialGemm<OffArch, OffElem, OffC, ScaleLA, ScaleLB>::Block;
        using OffW4Block = W4A8Gemm::Block<ScaleLA, ScaleLB>;
        using OffBlock = std::conditional_t<kIsW4A8, OffW4Block, OffMxBlock>;

        // Prove tiles fit OffArch's buffers (950: L0C 256K); AtlasA2's 128K L0C would false-fail the 256x256 fp32 tile.
        static_assert(OffBlock::L0C_TILE_SIZE <= OffArch::L0C_SIZE, "DFC L0C tile exceeds L0C");
        static_assert(OffBlock::L1_USED_SIZE <= OffArch::L1_SIZE, "DFC L1 usage exceeds L1");
        static_assert(OffBlock::L0A_TILE_SIZE * OffBlock::L0A_STAGES <= OffArch::L0A_SIZE, "DFC L0A tile exceeds L0A");
        static_assert(OffBlock::L0B_TILE_SIZE * OffBlock::L0B_STAGES <= OffArch::L0B_SIZE, "DFC L0B tile exceeds L0B");
        Arch::Resource<OffArch> &offResource = reinterpret_cast<Arch::Resource<OffArch> &>(resource);
        OffBlock offBlock(offResource);
        if constexpr (kIsW4A8) {
            AscendC::CrossCoreSetFlag<0x4, PIPE_MTE1>(8);
            AscendC::CrossCoreSetFlag<0x4, PIPE_MTE1>(24);
        }
        const uint32_t b1PrefetchDepth = B1PrefetchDepth(params);
        if constexpr (!kIsW4A8 && DFC_B_PREFETCH_GROUP_CNT > 0) {
            static_assert(OffBlock::L1_USED_SIZE + 512 <= DFC_B_PREFETCH_L1_OFFSET,
                          "DFC B1 prefetch scratch overlaps block staging");
            static_assert(DFC_B_PREFETCH_L1_OFFSET + 2 * DFC_B_PREFETCH_CHUNK_BYTES <= OffArch::L1_SIZE,
                          "DFC B1 prefetch scratch exceeds L1");
        }
        if (b1PrefetchDepth > 0) {
            PrefetchB1WeightsOfficial(params, b1PrefetchDepth);
        }

        int64_t gmGroupOffsetC = 0;
        int64_t preCurrentmSum = 0;
        // 256 rows per tile: L1/L0 traffic per output is (M_tile + N_tile) / (M_tile * N_tile), so a 128-row tile
        // re-reads every B tile once more per M row and moves 1.5x what the 256-row tile does. Measured -1.5 ms
        // of wall clock at the real shape. W4A8 keeps its 128-row tile, which its block and prologue are built on.
        constexpr uint32_t kG1TileM = kIsW4A8 ? 128U : 256U;
        constexpr uint32_t kG1TileN = 256U;
        static_assert(DFC_DISPATCH_CHUNK_ROWS % kG1TileM == 0, "chunk release must not split a GMM1 M-tile");
        BlockScheduler blockScheduler1;
        uint32_t startCoreIdx1 = 0;
        const uint32_t groups1 = PlanGroupCount(params);
        const uint32_t nChunks = SwiGLUChunkCount(groups1);
        uint32_t chunkBounds[DFC_SWIGLU_CHUNKS] = {};
        uint32_t chunkCursor = 0;
        SwiGLUBounds(params, groups1, nChunks, chunkBounds);
        for (uint32_t groupIdx = 0; groupIdx < groups1; ++groupIdx) {
            uint32_t currentM = PlanGroupM(params, groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM >= params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }

            // wait current group dispatch done; chunk-released groups skip this rendezvous and wait per GMM1 tile.
            const int32_t slot1 = PlanSlot(params, groupIdx);
            const bool chunkRelease = UsesDispatchChunks(params, slot1);
            if (chunkRelease) {
                syncGroupIdx = groupIdx + 1;
            } else {
                Gmm1WaitGroups(params, groupIdx, syncGroupIdx);
            }
            const bool groupPrefetched = groupIdx < b1PrefetchDepth;
            ProfStart(params, ZBAL_PROF_DFC_GMM1_WORK);

            // local slab for home experts, prefetch slot for foreign experts
            uint32_t kbRowB = static_cast<uint32_t>(MxScaleSlotRow(kTotal));
            int64_t perExpertScaleB = static_cast<int64_t>(nTotal) * kbRowB;
            const uint32_t eid1 = PlanExpert(params, groupIdx);
            const uint64_t s1Base1 = PlanWeightBase(params, slot1, 1);
            const int64_t slab1 = PlanSlabIdx(params, eid1, slot1);
            AscendC::GlobalTensor<OffElem> ogmB;
            if constexpr (!kIsW4A8) {
                int64_t perExpertB = static_cast<int64_t>(kTotal) * nTotal;
                const uint64_t w1Base1 = PlanWeightBase(params, slot1, 0);
                ogmB.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(w1Base1) + slab1 * perExpertB);
                if (currentM <= L1TileShape::M && !groupPrefetched) {
                    ogmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                }
            }
            AscendC::GlobalTensor<OffScale> ogmScaleB;
            ogmScaleB.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(s1Base1) + slab1 * perExpertScaleB);
            if (kIsW4A8 || currentM <= L1TileShape::M) {
                ogmScaleB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            auto tScaleB = tla::MakeTensor(
                ogmScaleB,
                tla::MakeLayout(tla::MakeShape(tla::MakeShape(Int<2>{}, (kbRowB + 1) / 2), nTotal),
                                tla::MakeStride(tla::MakeStride(Int<1>{}, Int<2>{}), kbRowB),
                                tla::MakeShape(kb, nTotal)),
                Arch::PositionGM{});

            AscendC::GlobalTensor<OffElem> ogmA;
            ogmA.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(workspaceInfo.ptrA) +
                                 static_cast<int64_t>(preCurrentmSum) * kTotal);
            AscendC::GlobalTensor<OffScale> ogmScaleA;
            ogmScaleA.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(workspaceInfo.ptrMoeXScale8) +
                                      static_cast<int64_t>(preCurrentmSum) * kbRow);
            AscendC::GlobalTensor<OffC> ogmC;
            ogmC.SetGlobalBuffer(reinterpret_cast<__gm__ OffC *>(workspaceInfo.ptrC) + gmGroupOffsetC);
            // Dense-K row stride mirrors the pull's dense gmA write; K is 512-divisible in supported shapes.
            auto layA = tla::MakeLayout(tla::MakeShape(currentM, kTotal),
                                        tla::MakeStride(kTotal, Int<1>{}));
            auto layScaleA = tla::MakeLayout(
                tla::MakeShape(currentM, tla::MakeShape(Int<2>{}, (kb + 1) / 2)),
                tla::MakeStride(kbRow, tla::MakeStride(Int<1>{}, Int<2>{})),
                tla::MakeShape(currentM, kb));
            auto layC = tla::MakeLayout<OffC, TagC>(currentM, nTotal);
            auto tA = tla::MakeTensor(ogmA, layA, Arch::PositionGM{});
            auto tScaleA = tla::MakeTensor(ogmScaleA, layScaleA, Arch::PositionGM{});
            auto tC = tla::MakeTensor(ogmC, layC, Arch::PositionGM{});

            // Official block takes one tile per call: partition currentM with the same BlockScheduler as GMM2/legacy.
            blockScheduler1.Update(GemmCoord{currentM, nTotal, kTotal}, MakeCoord(kG1TileM, kG1TileN));
            uint32_t coreLoops = blockScheduler1.GetCoreLoops();
            uint32_t startLoopIdx = ((coreIdx < startCoreIdx1) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx1;
            uint32_t readyChunk = 0xFFFFFFFFU;
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = blockScheduler1.GetBlockCoord(loopIdx);
                GemmCoord blockShape = blockScheduler1.GetActualBlockShape(blockCoord);
                uint32_t mOff = blockCoord.m() * kG1TileM;
                const uint32_t chunkId = mOff / DFC_DISPATCH_CHUNK_ROWS;
                if (chunkRelease && chunkId != readyChunk) {
                    const uint32_t chunkRows = currentM - chunkId * DFC_DISPATCH_CHUNK_ROWS;
                    WaitDispatchChunk(params, groupIdx, chunkId,
                                      chunkRows < DFC_DISPATCH_CHUNK_ROWS ? chunkRows : DFC_DISPATCH_CHUNK_ROWS);
                    readyChunk = chunkId;
                }
                uint32_t nOff = blockCoord.n() * kG1TileN;
                auto tbA = tla::GetTile(tA, tla::MakeCoord(mOff, 0), tla::MakeShape(blockShape.m(), kTotal));
                auto tbScA = tla::GetTile(tScaleA, tla::MakeCoord(mOff, 0), tla::MakeShape(blockShape.m(), kb));
                auto tbScB = tla::GetTile(tScaleB, tla::MakeCoord(0, nOff), tla::MakeShape(kb, blockShape.n()));
                auto tbC = tla::GetTile(tC, tla::MakeCoord(mOff, nOff), tla::MakeShape(blockShape.m(), blockShape.n()));
                if constexpr (kIsW4A8) {
                    offBlock(tbA, tbC, GemmCoord{blockShape.m(), blockShape.n(), kTotal}, tbScA, tbScB);
                } else {
                    auto tB = tla::MakeTensor(ogmB, tla::MakeLayout<OffElem, TagB>(kTotal, nTotal), Arch::PositionGM{});
                    auto tbB = tla::GetTile(tB, tla::MakeCoord(0, nOff), tla::MakeShape(kTotal, blockShape.n()));
                    offBlock(tbA, tbB, tbC, GemmCoord{blockShape.m(), blockShape.n(), kTotal}, tbScA, tbScB);
                }
            }
            ProfStop(params, ZBAL_PROF_DFC_GMM1_WORK);
            // Token count of this GMM1 part (one plan group = one expert): tag 8, group index, M rows, the running
            // token offset in gmC, expert id, and slot+1 (0 = local slab, >0 = foreign prefetch slot).
            zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 8, groupIdx,
                                      currentM, static_cast<uint64_t>(preCurrentmSum), eid1,
                                      static_cast<uint64_t>(slot1 + 1));
            startCoreIdx1 = (startCoreIdx1 + coreLoops) % coreNum;
            AscendC::PipeBarrier<PIPE_ALL>();

            while (SwiGLURelease(chunkBounds, nChunks, groupIdx + 1, chunkCursor)) {
                // notify swiglu that this chunk's C rows are retired
                ReleaseSwiglu(params, chunkCursor - 1);
            }
            preCurrentmSum += currentM;
            gmGroupOffsetC += static_cast<int64_t>(currentM) * nTotal;
        }

        // already waited the last group, confirm again here
        Gmm1WaitGroups(params, groups1 - 1, syncGroupIdx);
        ReleaseSwiglu(params, nChunks - 1);
    }

    // Official GEMM2: SwiGLU fp8 rows in gmPermutedToken + e8m0 scales; one GMM2->Combine round per group.
    CATLASS_DEVICE
    void Gmm2OfficialMx(Params const &params)
    {
        using OffArch = Arch::Ascend950;
        // Same TU-tracking element as GMM1: SwiGLU requant encodes gmPermutedToken by the TU fmt, so e5m2 stays e5m2.
        using OffElem = std::conditional_t<kIsW4A8, W4A8Gemm::A, ElementA>;
        using OffScale = float8_e8m0_t;
        using OffC = ElementC2;  // the combine epilogue reads gmC2 as ElementC2, so the fixpipe must emit that encoding
        using TagB = Catlass::layout::ColumnMajor;
        using TagC = Catlass::layout::RowMajor;
        const uint32_t nTotal = params.problemShape.k();      // GEMM2 N = hidden
        const uint32_t kTotal = params.problemShape.n() / 2;  // GEMM2 K = ffn/2
        const uint32_t kb = (kTotal + 31) / 32;
        const uint32_t permStride = static_cast<uint32_t>(Align512(kTotal));  // gmPermutedToken row stride
        const uint32_t kbRowA = static_cast<uint32_t>(Align32(kb));   // gmXScale2 row stride
        const uint32_t pairsB = static_cast<uint32_t>(Align8(kb));    // python pads B pairs to 4-pair tiles
        struct MkScaleA {
            uint32_t kb;
            uint32_t kbRow;
            CATLASS_DEVICE auto operator()(uint32_t rows) const
            {
                return tla::MakeLayout(
                    tla::MakeShape(rows, tla::MakeShape(Int<2>{}, (kb + 1) / 2)),
                    tla::MakeStride(kbRow, tla::MakeStride(Int<1>{}, Int<2>{})),
                    tla::MakeShape(rows, kb));
            }
        };
        struct MkScaleB {
            uint32_t kb;
            uint32_t pairsB;
            uint32_t nTotal;
            CATLASS_DEVICE auto operator()() const
            {
                return tla::MakeLayout(
                    tla::MakeShape(tla::MakeShape(Int<2>{}, (pairsB + 1) / 2), nTotal),
                    tla::MakeStride(tla::MakeStride(Int<1>{}, Int<2>{}), pairsB),
                    tla::MakeShape(kb, nTotal));
            }
        };
        MkScaleA mkScaleA{kb, kbRowA};
        MkScaleB mkScaleB{kb, pairsB, nTotal};
        auto layoutScaleA = mkScaleA(1);
        auto layoutScaleB = mkScaleB();
        using ScaleLA = decltype(layoutScaleA);
        using ScaleLB = decltype(layoutScaleB);
        using OffMxBlock = typename MxOfficialGemm<OffArch, OffElem, OffC, ScaleLA, ScaleLB>::Block;
        using OffW4Block = W4A8Gemm::Block<ScaleLA, ScaleLB>;
        using OffBlock = std::conditional_t<kIsW4A8, OffW4Block, OffMxBlock>;

        // Prove tiles fit OffArch's buffers (950: L0C 256K); AtlasA2's 128K L0C would false-fail the 256x256 fp32 tile.
        static_assert(OffBlock::L0C_TILE_SIZE <= OffArch::L0C_SIZE, "DFC L0C tile exceeds L0C");
        static_assert(OffBlock::L1_USED_SIZE <= OffArch::L1_SIZE, "DFC L1 usage exceeds L1");
        static_assert(OffBlock::L0A_TILE_SIZE * OffBlock::L0A_STAGES <= OffArch::L0A_SIZE, "DFC L0A tile exceeds L0A");
        static_assert(OffBlock::L0B_TILE_SIZE * OffBlock::L0B_STAGES <= OffArch::L0B_SIZE, "DFC L0B tile exceeds L0B");
        Arch::Resource<OffArch> &offResource = reinterpret_cast<Arch::Resource<OffArch> &>(resource);
        OffBlock offBlock(offResource);
        if constexpr (kIsW4A8) {
            AscendC::CrossCoreSetFlag<0x4, PIPE_MTE1>(8);
            AscendC::CrossCoreSetFlag<0x4, PIPE_MTE1>(24);
        }

        // Per-expert w2 payload slab [k2,n2] + scale rows [n2,pairsB].
        int64_t perExpertScaleB = static_cast<int64_t>(nTotal) * pairsB;

        const uint32_t groups2 = PlanGroupCount(params);
        // SwiGLU chunk bounds; each group waits for the chunk its A rows and its C2-over-C write reach.
        const uint32_t nChunks2 = SwiGLUChunkCount(groups2);
        uint32_t chunkRow2[DFC_SWIGLU_CHUNKS + 1];
        SwiGLUChunkRows(params, groups2, nChunks2, chunkRow2);
        uint32_t swigluChunk2 = 0;
        BlockScheduler blockScheduler;
        uint32_t startCoreIdx = 0;
        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetC = 0;
        int64_t preCurrentmSum = 0;
        for (uint32_t groupIdx = 0; groupIdx < groups2; ++groupIdx) {
            uint32_t currentM = PlanGroupM(params, groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM > params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }

            // Rows SwiGLU must have retired first: this group's A rows, raised by the C2-over-C widening, then capped
            // at the plan's rows because a C2 write past them lands outside the live C data.
            int64_t needRow = static_cast<int64_t>(preCurrentmSum) + currentM;
            const int64_t nIn = params.problemShape.n();
            if (params.problemShape.k() > nIn) {
                needRow = (needRow * static_cast<int64_t>(params.problemShape.k()) + nIn - 1) / nIn;
            }
            if (needRow > static_cast<int64_t>(chunkRow2[nChunks2])) {
                needRow = chunkRow2[nChunks2];
            }
            WaitSwigluChunk(params, static_cast<uint32_t>(needRow), chunkRow2, nChunks2, swigluChunk2);
            ProfStart(params, ZBAL_PROF_DFC_GMM2_WORK);

            AscendC::GlobalTensor<OffElem> ogmA;
            ogmA.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(workspaceInfo.ptrPermutedToken) + gmGroupOffsetA);
            AscendC::GlobalTensor<OffScale> ogmScaleA;
            ogmScaleA.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(workspaceInfo.ptrXScale2) +
                                      (gmGroupOffsetA / permStride) * kbRowA);
            const uint32_t eid2 = PlanExpert(params, groupIdx);
            const int32_t slot2 = PlanSlot(params, groupIdx);
            if (W2OffloadOn(params) && params.w2.UseSlot(groupIdx, slot2, groups2)) {
                W2WaitArrive(params, groupIdx);
            }
            const bool singleMTile = currentM <= L1TileShape::M;
            const auto weights = ResolveGmm2Weights(params, groupIdx, groups2);
            AscendC::GlobalTensor<OffElem> ogmB;
            if constexpr (!kIsW4A8) {
                int64_t perExpertB = static_cast<int64_t>(kTotal) * nTotal;
                ogmB.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(weights.w2) + weights.slab * perExpertB);
                if (singleMTile) {
                    ogmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                }
            }
            AscendC::GlobalTensor<OffScale> ogmScaleB;
            ogmScaleB.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(weights.s2) + weights.slab * perExpertScaleB);
            if (kIsW4A8 || singleMTile) {
                ogmScaleB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            AscendC::GlobalTensor<OffC> ogmC;
            ogmC.SetGlobalBuffer(reinterpret_cast<__gm__ OffC *>(workspaceInfo.ptrC2) + gmGroupOffsetC);
            // C must reach GM: another block's AIV reads it, and the GMM2->Combine flag can outrun an L2 write.
            ogmC.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            auto layA = tla::MakeLayout(tla::MakeShape(currentM, kTotal),
                                        tla::MakeStride(permStride, Int<1>{}));
            auto tA = tla::MakeTensor(ogmA, layA, Arch::PositionGM{});
            auto tScaleA = tla::MakeTensor(ogmScaleA, mkScaleA(currentM), Arch::PositionGM{});
            auto tScaleB = tla::MakeTensor(ogmScaleB, mkScaleB(), Arch::PositionGM{});
            auto tC = tla::MakeTensor(ogmC, tla::MakeLayout<OffC, TagC>(currentM, nTotal), Arch::PositionGM{});

            blockScheduler.Update(GemmCoord{currentM, nTotal, kTotal}, MakeCoord(L1TileShape::M, L1TileShape::N));
            // Interleaved swizzle spreads the M tiles evenly over the lanes; an N-major walk measured +140us at
            // K = 2048 (the real GLM expert width), so only this walk is kept.
            uint32_t coreLoops = blockScheduler.GetCoreLoops();
            uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord blockShape = blockScheduler.GetActualBlockShape(blockCoord);
                uint32_t mOff = blockCoord.m() * L1TileShape::M;
                uint32_t nOff = blockCoord.n() * L1TileShape::N;
                auto tbA = tla::GetTile(tA, tla::MakeCoord(mOff, 0), tla::MakeShape(blockShape.m(), kTotal));
                auto tbScA = tla::GetTile(tScaleA, tla::MakeCoord(mOff, 0), tla::MakeShape(blockShape.m(), kb));
                auto tbScB = tla::GetTile(tScaleB, tla::MakeCoord(0, nOff), tla::MakeShape(kb, blockShape.n()));
                auto tbC = tla::GetTile(tC, tla::MakeCoord(mOff, nOff), tla::MakeShape(blockShape.m(), blockShape.n()));
                if constexpr (kIsW4A8) {
                    offBlock(tbA, tbC, GemmCoord{blockShape.m(), blockShape.n(), kTotal}, tbScA, tbScB);
                } else {
                    auto tB = tla::MakeTensor(ogmB, tla::MakeLayout<OffElem, TagB>(kTotal, nTotal), Arch::PositionGM{});
                    auto tbB = tla::GetTile(tB, tla::MakeCoord(0, nOff), tla::MakeShape(kTotal, blockShape.n()));
                    offBlock(tbA, tbB, tbC, GemmCoord{blockShape.m(), blockShape.n(), kTotal}, tbScA, tbScB);
                }
            }
            ProfStop(params, ZBAL_PROF_DFC_GMM2_WORK);
            // Token count of this GMM2 part (one plan group = one expert): tag 9, group index, M rows, the running
            // token offset in gmC2, expert id, and slot+1 (0 = local slab, >0 = foreign prefetch slot).
            zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 9, groupIdx,
                                      currentM, static_cast<uint64_t>(preCurrentmSum), eid2,
                                      static_cast<uint64_t>(slot2 + 1));
            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
            // Drain the fixpipe, then retire this round on this TU's GMM2->Combine channel.
            ReleaseGmm2Group(params, groupIdx);
            preCurrentmSum += currentM;
            gmGroupOffsetA += static_cast<int64_t>(currentM) * permStride;
            gmGroupOffsetC += static_cast<int64_t>(currentM) * nTotal;
        }
    }

    static constexpr int32_t DFC_B_PREFETCH_L2_BUDGET_MB = 32;
    static constexpr int64_t DFC_B_PREFETCH_L2_BUDGET_BYTES =
        static_cast<int64_t>(DFC_B_PREFETCH_L2_BUDGET_MB) * 1024 * 1024;
    // Scratch L1 window for the GM->L1 stream that warms L2. Two chunks below the 512 KB L1 ceiling.
    static constexpr uint32_t DFC_B_PREFETCH_L1_OFFSET = 400 * 1024;
    static constexpr uint32_t DFC_B_PREFETCH_CHUNK_BYTES = 32 * 1024;

    // Leading-group depth for the official prefetch: 0 for W4A8 (no packed B1 slab), for non-shared or balanced
    // weights, and for empty slabs; otherwise min(expertPerRank, DFC_B_PREFETCH_GROUP_CNT) clamped by
    // DFC_B_PREFETCH_L2_BUDGET_BYTES / W1 slab bytes, always keeping the single leading group.
    CATLASS_DEVICE uint32_t B1PrefetchDepth(Params const &params) const
    {
        if constexpr (kIsW4A8) {
            return 0;
        }
        const uint32_t perRank = static_cast<uint32_t>(params.expertPerRank);
        if (params.listLen != 1 || BalanceEnabled(params) || perRank == 0) {
            return 0;
        }
        const int64_t slabBytes = static_cast<int64_t>(
            W1SlabBytes(params.problemShape.k(), params.problemShape.n(), kBWeightBits));
        if (slabBytes <= 0) {
            return 0;
        }
        const uint32_t groupCap = static_cast<uint32_t>(DFC_B_PREFETCH_GROUP_CNT);
        const uint32_t cap = perRank < groupCap ? perRank : groupCap;
        const uint32_t byBudget = static_cast<uint32_t>(DFC_B_PREFETCH_L2_BUDGET_BYTES / slabBytes);
        const uint32_t depth = byBudget < cap ? byBudget : cap;
        return depth > 0 ? depth : 1;
    }

    CATLASS_DEVICE void PrefetchB1WeightsOfficial(Params const &params, uint32_t groups)
    {
        AscendC::LocalTensor<int8_t> scratch =
            resource.l1Buf.template GetBufferByByte<int8_t>(DFC_B_PREFETCH_L1_OFFSET);
        const int64_t slabBytes = static_cast<int64_t>(params.problemShape.k()) *
                                  static_cast<int64_t>(params.problemShape.n());
        const int64_t sliceBytes = DfcAlign512((slabBytes + coreNum - 1) / coreNum);
        const int64_t begin = static_cast<int64_t>(coreIdx) * sliceBytes;
        if (begin >= slabBytes) {
            return;
        }
        const int64_t end = (begin + sliceBytes > slabBytes) ? slabBytes : begin + sliceBytes;

        uint32_t launched = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t eid = PlanExpert(params, g);
            const int32_t slot = PlanSlot(params, g);
            const uint64_t slabIdx = static_cast<uint64_t>(PlanSlabIdx(params, eid, slot));
            const uint64_t slabBase = PlanWeightBase(params, slot, 0) + slabIdx * static_cast<uint64_t>(slabBytes);
            AscendC::GlobalTensor<int8_t> gmSrc;
            gmSrc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(slabBase) + begin);
            for (int64_t pos = 0; pos < end - begin; pos += DFC_B_PREFETCH_CHUNK_BYTES) {
                const int64_t left = (end - begin) - pos;
                const uint32_t chunk = static_cast<uint32_t>(
                    left > static_cast<int64_t>(DFC_B_PREFETCH_CHUNK_BYTES) ? DFC_B_PREFETCH_CHUNK_BYTES : left);
                // Two chunks ping-pong through the scratch: a new MTE2 read starts while the previous one lands.
                const uint32_t stage = launched % 2;
                if (launched >= 2) {
                    // Reuse of this scratch chunk: wait until the previous MTE2 read into it landed.
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(stage);
                }
                AscendC::DataCopy(scratch[stage * DFC_B_PREFETCH_CHUNK_BYTES], gmSrc[static_cast<uint32_t>(pos)],
                                  chunk);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(stage);
                ++launched;
            }
        }
        const uint32_t usedStages = (launched < 2) ? launched : 2;
        for (uint32_t stage = 0; stage < usedStages; ++stage) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(stage);
        }
    }

    // Shared-expert GEMM1 (A5 MX fp8): one full {m, N, K} GEMM over the MX-quantized shared-A mirror.
    // Shared weights are plain slabs: w1 [N, K] fp8 + e8m0 rows [N, Align8(K/32)].
    CATLASS_DEVICE
    void Gmm1SharedMx(Params const &params)
    {
        static_assert(!kIsW4A8, "DFC A5 shared expert covers the fp8 and int8 routes only");
        // Wait for the early-release flag set by the routed quant after it mirrored shared-A.
        Arch::CrossCoreWaitFlagWithReverse<0x2, PIPE_FIX>(sharedQuantFlag_);
        AscendC::PipeBarrier<PIPE_ALL>();

        using OffArch = Arch::Ascend950;
        using OffElem = ElementA;
        using OffScale = float8_e8m0_t;
        using OffC = half;  // gmCShared is fp16: the AIV SwiGLU decodes it via the kernel-level CType
        using TagB = Catlass::layout::ColumnMajor;
        using TagC = Catlass::layout::RowMajor;
        const uint32_t nTotal = params.problemShape.n();
        const uint32_t kTotal = params.problemShape.k();
        const uint32_t m = params.problemShape.m();
        const uint32_t kb = (kTotal + 31) / 32;
        // Mirror rows are dense K; e8m0 rows are 32B-padded like the routed A-scale rows.
        const uint32_t kbRow = static_cast<uint32_t>(Align32(kb));
        const uint32_t kbGroupRow = static_cast<uint32_t>(Align8(kb));
        auto layoutScaleB = tla::MakeLayout(
            tla::MakeShape(tla::MakeShape(Int<2>{}, (kb + 1) / 2), nTotal),
            tla::MakeStride(tla::MakeStride(Int<1>{}, Int<2>{}), kbGroupRow),
            tla::MakeShape(kb, nTotal));
        auto layoutScaleA = tla::MakeLayout(
            tla::MakeShape(static_cast<uint32_t>(1), tla::MakeShape(Int<2>{}, (kb + 1) / 2)),
            tla::MakeStride(kbRow, tla::MakeStride(Int<1>{}, Int<2>{})),
            tla::MakeShape(static_cast<uint32_t>(1), kb));
        using ScaleLA = decltype(layoutScaleA);
        using ScaleLB = decltype(layoutScaleB);
        using OffBlock = typename MxOfficialGemm<OffArch, OffElem, OffC, ScaleLA, ScaleLB>::Block;
        static_assert(OffBlock::L0C_TILE_SIZE <= OffArch::L0C_SIZE, "DFC shared L0C tile exceeds L0C");
        static_assert(OffBlock::L1_USED_SIZE <= OffArch::L1_SIZE, "DFC shared L1 usage exceeds L1");
        static_assert(OffBlock::L0A_TILE_SIZE * OffBlock::L0A_STAGES <= OffArch::L0A_SIZE,
                      "DFC shared L0A tile exceeds L0A");
        static_assert(OffBlock::L0B_TILE_SIZE * OffBlock::L0B_STAGES <= OffArch::L0B_SIZE,
                      "DFC shared L0B tile exceeds L0B");
        Arch::Resource<OffArch> &offResource = reinterpret_cast<Arch::Resource<OffArch> &>(resource);
        OffBlock offBlock(offResource);

        AscendC::GlobalTensor<OffElem> ogmA;
        ogmA.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(workspaceInfo.ptrAShared));
        // Shared-A was just MTE3-written by the AIV quant; bypass L2 so no stale line is read back.
        ogmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<OffScale> ogmScaleA;
        ogmScaleA.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(workspaceInfo.ptrASharedScale));
        ogmScaleA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<OffElem> ogmB;
        // Shared weights stay local and reused by every block: keep the L2 hint default.
        ogmB.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(params.sharedW1));
        AscendC::GlobalTensor<OffScale> ogmScaleB;
        ogmScaleB.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(params.sharedS1));
        AscendC::GlobalTensor<OffC> ogmC;
        ogmC.SetGlobalBuffer(reinterpret_cast<__gm__ OffC *>(workspaceInfo.ptrCShared));
        ogmC.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        auto layA = tla::MakeLayout(tla::MakeShape(m, kTotal), tla::MakeStride(kTotal, Int<1>{}));
        auto layScaleA = tla::MakeLayout(
            tla::MakeShape(m, tla::MakeShape(Int<2>{}, (kb + 1) / 2)),
            tla::MakeStride(kbRow, tla::MakeStride(Int<1>{}, Int<2>{})),
            tla::MakeShape(m, kb));
        auto tA = tla::MakeTensor(ogmA, layA, Arch::PositionGM{});
        auto tScaleA = tla::MakeTensor(ogmScaleA, layScaleA, Arch::PositionGM{});
        auto tScaleB = tla::MakeTensor(ogmScaleB, layoutScaleB, Arch::PositionGM{});
        auto tB = tla::MakeTensor(ogmB, tla::MakeLayout<OffElem, TagB>(kTotal, nTotal), Arch::PositionGM{});
        auto tC = tla::MakeTensor(ogmC, tla::MakeLayout<OffC, TagC>(m, nTotal), Arch::PositionGM{});

        BlockScheduler blockScheduler;
        blockScheduler.Update(GemmCoord{m, nTotal, kTotal}, MakeCoord(L1TileShape::M, L1TileShape::N));
        const uint32_t coreLoops = blockScheduler.GetCoreLoops();
        for (uint32_t loopIdx = coreIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord blockShape = blockScheduler.GetActualBlockShape(blockCoord);
            const uint32_t mOff = blockCoord.m() * L1TileShape::M;
            const uint32_t nOff = blockCoord.n() * L1TileShape::N;
            auto tbA = tla::GetTile(tA, tla::MakeCoord(mOff, 0), tla::MakeShape(blockShape.m(), kTotal));
            auto tbScA = tla::GetTile(tScaleA, tla::MakeCoord(mOff, 0), tla::MakeShape(blockShape.m(), kb));
            auto tbScB = tla::GetTile(tScaleB, tla::MakeCoord(0, nOff), tla::MakeShape(kb, blockShape.n()));
            auto tbB = tla::GetTile(tB, tla::MakeCoord(0, nOff), tla::MakeShape(kTotal, blockShape.n()));
            auto tbC = tla::GetTile(tC, tla::MakeCoord(mOff, nOff), tla::MakeShape(blockShape.m(), blockShape.n()));
            offBlock(tbA, tbB, tbC, GemmCoord{blockShape.m(), blockShape.n(), kTotal}, tbScA, tbScB);
        }
        // AIC-grid barrier first, then release the shared SwiGLU.
        AscendC::PipeBarrier<PIPE_FIX>();
        AscendC::SyncAll<true>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(DFC_SHARED_GMM1_SWIGLU_FLAG_ID);
    }

    // Shared-expert GEMM2 (A5 MX fp8): {m, hidden, ffn/2} over the shared SwiGLU fp8 rows + e8m0 scales.
    // Shared w2 is a plain slab: [hidden, ffn/2] fp8 + e8m0 rows [hidden, Align8((ffn/2)/32)].
    CATLASS_DEVICE
    void Gmm2SharedMx(Params const &params)
    {
        static_assert(!kIsW4A8, "DFC A5 shared expert covers the fp8 and int8 routes only");
        // Only the shared SwiGLU produces this input; routed rounds are waited by the combine epilogue.
        AscendC::CrossCoreWaitFlag<0x2>(DFC_SHARED_SWIGLU_GMM2_FLAG_ID);
        AscendC::PipeBarrier<PIPE_ALL>();

        using OffArch = Arch::Ascend950;
        using OffElem = ElementA;
        using OffScale = float8_e8m0_t;
        using OffC = half;  // same fp16 gmC2 contract as the routed GMM2
        using TagB = Catlass::layout::ColumnMajor;
        using TagC = Catlass::layout::RowMajor;
        const uint32_t nTotal = params.problemShape.k();      // GEMM2 N = hidden
        const uint32_t kTotal = params.problemShape.n() / 2;  // GEMM2 K = ffn/2
        const uint32_t m = params.problemShape.m();
        const uint32_t kb = (kTotal + 31) / 32;
        const uint32_t permStride = static_cast<uint32_t>(Align512(kTotal));  // shared SwiGLU row stride
        const uint32_t kbRowA = static_cast<uint32_t>(Align32(kb));            // shared e8m0 row stride
        const uint32_t pairsB = static_cast<uint32_t>(Align8(kb));             // python pads B pairs
        struct MkScaleA {
            uint32_t kb;
            uint32_t kbRow;
            CATLASS_DEVICE auto operator()(uint32_t rows) const
            {
                return tla::MakeLayout(
                    tla::MakeShape(rows, tla::MakeShape(Int<2>{}, (kb + 1) / 2)),
                    tla::MakeStride(kbRow, tla::MakeStride(Int<1>{}, Int<2>{})),
                    tla::MakeShape(rows, kb));
            }
        };
        struct MkScaleB {
            uint32_t kb;
            uint32_t pairsB;
            uint32_t nTotal;
            CATLASS_DEVICE auto operator()() const
            {
                return tla::MakeLayout(
                    tla::MakeShape(tla::MakeShape(Int<2>{}, (pairsB + 1) / 2), nTotal),
                    tla::MakeStride(tla::MakeStride(Int<1>{}, Int<2>{}), pairsB),
                    tla::MakeShape(kb, nTotal));
            }
        };
        MkScaleA mkScaleA{kb, kbRowA};
        MkScaleB mkScaleB{kb, pairsB, nTotal};
        auto layoutScaleA = mkScaleA(1);
        auto layoutScaleB = mkScaleB();
        using ScaleLA = decltype(layoutScaleA);
        using ScaleLB = decltype(layoutScaleB);
        using OffBlock = typename MxOfficialGemm<OffArch, OffElem, OffC, ScaleLA, ScaleLB>::Block;
        static_assert(OffBlock::L0C_TILE_SIZE <= OffArch::L0C_SIZE, "DFC shared L0C tile exceeds L0C");
        static_assert(OffBlock::L1_USED_SIZE <= OffArch::L1_SIZE, "DFC shared L1 usage exceeds L1");
        static_assert(OffBlock::L0A_TILE_SIZE * OffBlock::L0A_STAGES <= OffArch::L0A_SIZE,
                      "DFC shared L0A tile exceeds L0A");
        static_assert(OffBlock::L0B_TILE_SIZE * OffBlock::L0B_STAGES <= OffArch::L0B_SIZE,
                      "DFC shared L0B tile exceeds L0B");
        Arch::Resource<OffArch> &offResource = reinterpret_cast<Arch::Resource<OffArch> &>(resource);
        OffBlock offBlock(offResource);

        AscendC::GlobalTensor<OffElem> ogmA;
        ogmA.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(workspaceInfo.ptrPermutedShared));
        // Rows were just MTE3-written by the AIV SwiGLU; bypass L2 to avoid stale reads.
        ogmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<OffScale> ogmScaleA;
        ogmScaleA.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(workspaceInfo.ptrScale2Shared));
        ogmScaleA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<OffElem> ogmB;
        ogmB.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(params.sharedW2));
        AscendC::GlobalTensor<OffScale> ogmScaleB;
        ogmScaleB.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(params.sharedS2));
        AscendC::GlobalTensor<OffC> ogmC;
        ogmC.SetGlobalBuffer(reinterpret_cast<__gm__ OffC *>(workspaceInfo.ptrC2Shared));
        ogmC.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        auto layA = tla::MakeLayout(tla::MakeShape(m, kTotal), tla::MakeStride(permStride, Int<1>{}));
        auto tA = tla::MakeTensor(ogmA, layA, Arch::PositionGM{});
        auto tScaleA = tla::MakeTensor(ogmScaleA, mkScaleA(m), Arch::PositionGM{});
        auto tScaleB = tla::MakeTensor(ogmScaleB, mkScaleB(), Arch::PositionGM{});
        auto tB = tla::MakeTensor(ogmB, tla::MakeLayout<OffElem, TagB>(kTotal, nTotal), Arch::PositionGM{});
        auto tC = tla::MakeTensor(ogmC, tla::MakeLayout<OffC, TagC>(m, nTotal), Arch::PositionGM{});

        BlockScheduler blockScheduler;
        blockScheduler.Update(GemmCoord{m, nTotal, kTotal}, MakeCoord(L1TileShape::M, L1TileShape::N));
        const uint32_t coreLoops = blockScheduler.GetCoreLoops();
        for (uint32_t loopIdx = coreIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord blockShape = blockScheduler.GetActualBlockShape(blockCoord);
            const uint32_t mOff = blockCoord.m() * L1TileShape::M;
            const uint32_t nOff = blockCoord.n() * L1TileShape::N;
            auto tbA = tla::GetTile(tA, tla::MakeCoord(mOff, 0), tla::MakeShape(blockShape.m(), kTotal));
            auto tbScA = tla::GetTile(tScaleA, tla::MakeCoord(mOff, 0), tla::MakeShape(blockShape.m(), kb));
            auto tbScB = tla::GetTile(tScaleB, tla::MakeCoord(0, nOff), tla::MakeShape(kb, blockShape.n()));
            auto tbB = tla::GetTile(tB, tla::MakeCoord(0, nOff), tla::MakeShape(kTotal, blockShape.n()));
            auto tbC = tla::GetTile(tC, tla::MakeCoord(mOff, nOff), tla::MakeShape(blockShape.m(), blockShape.n()));
            offBlock(tbA, tbB, tbC, GemmCoord{blockShape.m(), blockShape.n(), kTotal}, tbScA, tbScB);
        }
        // One extra GMM2->Combine round so SharedDequantOut sees the shared C2, on this TU's release channel.
        ReleaseGmm2Group(params, PlanGroupCount(params));
    }

    // Shared-expert GEMM1 (A5 int8): one full {m, N, K} GEMM over the per-token int8 shared-A mirror.
    // Shared weights are plain slabs: w1 zN int8 [N, K] + one packed dequant scale per column.
    CATLASS_DEVICE
    void Gmm1SharedInt8(Params const &params)
    {
        // Wait for the early-release flag set by the routed quant after it mirrored shared-A.
        Arch::CrossCoreWaitFlagWithReverse<0x2, PIPE_FIX>(sharedQuantFlag_);
        AscendC::PipeBarrier<PIPE_ALL>();

        using OffArch = Arch::Ascend950;
        using OffBlock = typename OfficialLegs::OffI8Block;
        Arch::Resource<OffArch> &offResource = reinterpret_cast<Arch::Resource<OffArch> &>(resource);
        OffBlock offBlock(offResource);

        const uint32_t m = params.problemShape.m();
        const uint32_t nTotal = params.problemShape.n();
        const uint32_t kTotal = params.problemShape.k();
        // Shared weights stay local and reused by every block: keep the default L2 hint on B/Q.
        uint32_t startCoreIdx = 0;
        OfficialLegs::Int8TileLoop(offBlock, GemmCoord{m, nTotal, kTotal},
                                   reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrAShared),
                                   reinterpret_cast<__gm__ int8_t *>(params.sharedW1),
                                   reinterpret_cast<__gm__ uint64_t *>(params.sharedS1),
                                   reinterpret_cast<__gm__ half *>(workspaceInfo.ptrCShared),
                                   /*bypassL2=*/false, coreIdx, coreNum, startCoreIdx, /*isGmm2=*/false,
                                   OfficialLegs::OFFICIAL_INT8_TILE_M, OfficialLegs::OFFICIAL_INT8_TILE_N,
                                   /*expertPerRank=*/0, /*bypassA=*/true);
        // AIC-grid barrier first, then release the shared SwiGLU.
        AscendC::PipeBarrier<PIPE_FIX>();
        AscendC::SyncAll<true>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(DFC_SHARED_GMM1_SWIGLU_FLAG_ID);
    }

    // Shared-expert GEMM2 (A5 int8): {m, hidden, ffn/2} over the shared SwiGLU int8 rows (dense k2 stride).
    // Shared w2 is a plain slab: zN int8 [hidden, ffn/2] + one packed dequant scale per column.
    CATLASS_DEVICE
    void Gmm2SharedInt8(Params const &params)
    {
        // Only the shared SwiGLU produces this input; routed rounds are waited by the combine epilogue.
        AscendC::CrossCoreWaitFlag<0x2>(DFC_SHARED_SWIGLU_GMM2_FLAG_ID);
        AscendC::PipeBarrier<PIPE_ALL>();

        using OffArch = Arch::Ascend950;
        using OffBlock = typename OfficialLegs::OffI8Gmm2Block;
        Arch::Resource<OffArch> &offResource = reinterpret_cast<Arch::Resource<OffArch> &>(resource);
        OffBlock offBlock(offResource);

        const uint32_t m = params.problemShape.m();
        const uint32_t nTotal = params.problemShape.k();      // GEMM2 N = hidden
        const uint32_t kTotal = params.problemShape.n() / 2;  // GEMM2 K = ffn/2
        uint32_t startCoreIdx = 0;
        OfficialLegs::Int8TileLoop(offBlock, GemmCoord{m, nTotal, kTotal},
                                   reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrPermutedShared),
                                   reinterpret_cast<__gm__ int8_t *>(params.sharedW2),
                                   reinterpret_cast<__gm__ uint64_t *>(params.sharedS2),
                                   reinterpret_cast<__gm__ half *>(workspaceInfo.ptrC2Shared),
                                   /*bypassL2=*/false, coreIdx, coreNum, startCoreIdx, /*isGmm2=*/true,
                                   L1TileShape::M, L1TileShape::N, /*expertPerRank=*/0, /*bypassA=*/true);
        // One extra GMM2->Combine round so SharedDequantOut sees the shared C2, on this TU's release channel.
        ReleaseGmm2Group(params, PlanGroupCount(params));
    }
#endif  // CATLASS_ARCH 3510

    // Prefetch the leading groups' B1 weights into the shared L2.
    CATLASS_DEVICE
    void PrefetchB1Weights(Params const &params, BlockMmad &blockMmad)
    {
        AscendC::GlobalTensor<ElementB> gmB1;
        gmB1.SetGlobalBuffer(params.ptrB1);
        // B1 tile grid per group: [kTiles x nTiles]; m is irrelevant for B.
        GemmCoord groupShape{0, params.problemShape.n(), params.problemShape.k()};
        int64_t groupStride = static_cast<int64_t>(params.problemShape.k()) * params.problemShape.n();
        uint32_t groups = (static_cast<uint32_t>(params.expertPerRank) < DFC_B_PREFETCH_GROUP_CNT)
                              ? static_cast<uint32_t>(params.expertPerRank)
                              : static_cast<uint32_t>(DFC_B_PREFETCH_GROUP_CNT);
        for (uint32_t g = 0; g < groups; ++g) {
            blockMmad.PrefetchB(gmB1[static_cast<int64_t>(g) * groupStride], params.layoutB1, coreIdx, coreNum,
                                groupShape);
        }
    }

    // Shared-expert GMM1 (legacy int8 path, prefill and decode): full {m, N, K} GEMM over quantized shared x.
#if !defined(CATLASS_ARCH) || CATLASS_ARCH != 3510
    CATLASS_DEVICE
    void Gmm1Shared(Params const &params)
    {
        // Wait for the early-release flag set by the routed quant.
        Arch::CrossCoreWaitFlagWithReverse<0x2, PIPE_FIX>(sharedQuantFlag_);
        AscendC::PipeBarrier<PIPE_ALL>();

        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);
        AscendC::GlobalTensor<ElementB> gmB1;
        AscendC::GlobalTensor<ElementScale> gmS;
        // Shared weights are local tensors; L2 stays enabled.
        gmB1.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.sharedW1));
        gmS.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(params.sharedS1));
        GemmCoord problemShape{params.problemShape.m(), params.problemShape.n(), params.problemShape.k()};
        LayoutA layoutA = params.layoutA.GetTileLayout(problemShape.GetCoordMK());
        LayoutB layoutB1 = params.layoutB1;
        LayoutScale layoutScale = params.layoutScale1;
        LayoutC layoutC = LayoutC(problemShape.m(), problemShape.n());
        blockScheduler.Update(problemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
        const uint32_t coreLoops = blockScheduler.GetCoreLoops();
        for (uint32_t loopIdx = coreIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord blockShape = blockScheduler.GetActualBlockShape(blockCoord);
            MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
            MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
            MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
            int64_t gmOffsetA = layoutA.GetOffset(offsetA);
            int64_t gmOffsetB = layoutB1.GetOffset(offsetB);
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);
            int64_t gmOffsetS = blockCoord.n() * L1TileShape::N;
            for (uint32_t mBase = 0; mBase < blockShape.m(); mBase += MMAD_SAFE_M) {
                uint32_t mRows = (blockShape.m() - mBase < MMAD_SAFE_M) ? blockShape.m() - mBase : MMAD_SAFE_M;
                // int8 route: MX scale tensors stay empty.
                AscendC::GlobalTensor<uint8_t> gmMxScaleA;
                AscendC::GlobalTensor<uint8_t> gmMxScaleB;
                LayoutA layoutAChunk = params.layoutA.GetTileLayout(MakeCoord(mRows, params.problemShape.k()));
                LayoutC layoutCChunk = LayoutC(mRows, problemShape.n());
                auto *a1Ptr = reinterpret_cast<__gm__ ElementA *>(workspaceInfo.ptrAShared);
                a1Ptr += gmOffsetA + (int64_t)mBase * params.problemShape.k();
                AscendC::GlobalTensor<ElementA> gmChunkA;
                gmChunkA.SetGlobalBuffer(a1Ptr);
                gmChunkA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                auto *c1Ptr = reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrCShared);
                c1Ptr += gmOffsetC + (int64_t)mBase * problemShape.n();
                AscendC::GlobalTensor<ElementC> gmChunkC;
                gmChunkC.SetGlobalBuffer(c1Ptr);
                gmChunkC.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                blockMmad(gmChunkA, layoutAChunk, gmB1[gmOffsetB], layoutB1, gmChunkC, layoutCChunk, gmS[gmOffsetS],
                          layoutScale, GemmCoord{mRows, blockShape.n(), blockShape.k()}, -1, 0, gmMxScaleA,
                          gmMxScaleB, 0, 0);
            }
        }
        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }
        // AIC-grid barrier, then signal the shared SwiGLU.
        AscendC::PipeBarrier<PIPE_FIX>();
        AscendC::SyncAll<true>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(DFC_SHARED_GMM1_SWIGLU_FLAG_ID);
    }
#endif

    CATLASS_DEVICE
    void GMM1(Params const &params)
    {
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
        // 3510 components (fp8: MX chain; int8: per-channel dequant); legacy BlockMmad is 2201-only, not compiled here.
        {
            uint32_t syncGroupIdx = 0;
            // Consumes the dispatch-start release; the per-group workspace waits follow in Gmm1WaitGroups.
            WaitDispatchStart();
            AscendC::PipeBarrier<PIPE_ALL>();
            if constexpr (Gemm::Tile::IsMxFp8Payload<ElementA>::value) {
                // Shared expert runs first so its C1 feeds the shared SwiGLU early (MX fp8 only, not W4A8).
                if constexpr (!kIsW4A8) {
                    if (params.sharedExpert != 0) {
                        Gmm1SharedMx(params);
                    }
                }
                Gmm1OfficialMx(params, coreIdx, coreNum, syncGroupIdx);
            } else {
                // Shared expert runs first so its C1 feeds the shared SwiGLU early (int8 route).
                if (params.sharedExpert != 0) {
                    Gmm1SharedInt8(params);
                }
                OfficialLegs::Gmm1OfficialInt8(*this, params, coreIdx, coreNum, syncGroupIdx);
            }
        }
#else
        // Shared-expert branch: run the shared GMM1 before the routed pipeline.
        if (params.sharedExpert != 0) {
            Gmm1Shared(params);
        }

        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);

        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetC = 0;
        uint32_t startCoreIdx = 0;
        uint32_t syncGroupIdx = 0;
        int64_t preCurrentmSum = 0;
        int32_t syncLoopIdx = -1;
        // Warm L2 with the leading groups' B1 weights; shared weights (listLen == 1) and no expert balance only.
        const bool b1PrefetchOn = (params.listLen == 1) && !BalanceEnabled(params);
        if constexpr (DFC_B_PREFETCH_GROUP_CNT > 0) {
            if (b1PrefetchOn) {
                PrefetchB1Weights(params, blockMmad);
            }
        }
        // Wait for AIV to finish cumsum for matmul; this is the dispatch-start release.
        WaitDispatchStart();
        AscendC::PipeBarrier<PIPE_ALL>();

        // First plan read on this core: drop any stale line first.
        if constexpr (ScenarioPolicy::kExpertBalance) {
            if (params.balance != 0U) {
                DcciPlanTables(params);
            }
        }
        const uint32_t groupsG1 = PlanGroupCount(params);
        const uint32_t nChunks = SwiGLUChunkCount(groupsG1);
        uint32_t chunkBounds[DFC_SWIGLU_CHUNKS] = {};
        uint32_t chunkCursor = 0;
        SwiGLUBounds(params, groupsG1, nChunks, chunkBounds);
        for (uint32_t groupIdx = 0; groupIdx < groupsG1; ++groupIdx) {
            uint32_t currentM = PlanGroupM(params, groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM >= params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }
            AscendC::GlobalTensor<ElementB> gmB1;
            AscendC::GlobalTensor<ElementScale> gmS;
            const uint32_t eidG1 = PlanExpert(params, groupIdx);
            const int32_t slotG1 = PlanSlot(params, groupIdx);
            const uint64_t w1BaseG1 = PlanWeightBase(params, slotG1, 0);
            const uint64_t s1BaseG1 = PlanWeightBase(params, slotG1, 1);
            const int64_t bSlabG1 = PlanSlabIdx(params, eidG1, slotG1);
            gmB1.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(w1BaseG1) +
                                 bSlabG1 * params.problemShape.k() * params.problemShape.n());
            gmS.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(s1BaseG1) + bSlabG1 * params.problemShape.n());
            // Slot B tensors are AIV-written just before the rendezvous, so bypass L2: a cached line may be stale.
            if (slotG1 >= 0) {
                gmB1.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                gmS.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            // Keep L2 on prefetched groups so their warmed B lines hit; unprefetched groups bypass it.
            bool groupPrefetched = b1PrefetchOn && (groupIdx < static_cast<uint32_t>(DFC_B_PREFETCH_GROUP_CNT));
            if (currentM <= L1TileShape::M) {
                if (!groupPrefetched) {
                    gmB1.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                }
                if constexpr (Gemm::Tile::IsMxFp8Payload<ElementA>::value) {
                    // AIV dispatch rewrites gmA just before GEMM1 stages it; bypass L2 to avoid a stale line.
                    gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                }
            }
            GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
            LayoutA layoutA = params.layoutA.GetTileLayout(inGroupProblemShape.GetCoordMK());
            LayoutB layoutB1 = params.layoutB1;
            LayoutScale layoutScale = params.layoutScale1;
            LayoutC layoutC = LayoutC(inGroupProblemShape.m(), inGroupProblemShape.n());
            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();
            // Determine the starting loopIdx of the current core under the current groupIdx
            uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
            // fp8 caps per-group concurrency at 4; extra cores skip, participating ones stride all blocks so none drop.
            uint32_t loopStride = coreNum;
            if constexpr (Gemm::Tile::IsMxFp8Payload<ElementA>::value) {
                uint32_t nActive = 4;
                if (startLoopIdx >= nActive) {
                    startLoopIdx = coreLoops;
                } else {
                    loopStride = nActive;
                }
            }
            // Loop through the matmul of each groupIdx

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += loopStride) {
                Gmm1WaitGroups(params, groupIdx, syncGroupIdx);

                // Compute block location
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord blockShape = blockScheduler.GetActualBlockShape(blockCoord);
                // Compute initial location in logical coordinates
                MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
                MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
                MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
                int64_t gmOffsetA = layoutA.GetOffset(offsetA);
                int64_t gmOffsetB = layoutB1.GetOffset(offsetB);
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);
                int64_t gmOffsetS =
                    blockCoord.n() * L1TileShape::N;  // scale slab offset lives in the base
                if (currentM > 0) {
                    for (uint32_t mBase = 0; mBase < blockShape.m(); mBase += MMAD_SAFE_M) {
                        uint32_t mRows = (blockShape.m() - mBase < MMAD_SAFE_M) ? blockShape.m() - mBase : MMAD_SAFE_M;
                        // MX fp8: A scales mirror gmA rows (gmXScale8); B scales are w1 e8m0 packed k-tile outer.
                        AscendC::GlobalTensor<uint8_t> gmMxScaleA;
                        AscendC::GlobalTensor<uint8_t> gmMxScaleB;
                        uint32_t bScaleKTilteStride = 0;
                        uint32_t bScaleKBRowTotal = 0;
                        if constexpr (Gemm::Tile::IsMxFp8Payload<ElementA>::value) {
                            uint32_t fullKb = (params.problemShape.k() + 31) / 32;
                            uint32_t scaleRowBytes = static_cast<uint32_t>(Align32(fullKb));
                            int64_t rowAbs =
                                (gmGroupOffsetA + gmOffsetA) / params.problemShape.k() + static_cast<int64_t>(mBase);
                            gmMxScaleA.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(workspaceInfo.ptrMoeXScale8) +
                                                       rowAbs * scaleRowBytes);
                            gmMxScaleA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                            // B scale per expert is [N,kbRow] row-major; k-tiles step tileKb bytes inside each row.
                            uint32_t kTilesTotal =
                                (params.problemShape.k() + BlockMmad::L1TileShape::K - 1) / BlockMmad::L1TileShape::K;
                            uint32_t tileKb = BlockMmad::L1TileShape::K / 32;
                            uint32_t kbRowTotal = kTilesTotal * tileKb;
                            int64_t perExpert = static_cast<int64_t>(params.problemShape.n()) * kbRowTotal;
                            int64_t nTileOff = static_cast<int64_t>(blockCoord.n()) * L1TileShape::N * kbRowTotal;
                            gmMxScaleB.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(s1BaseG1) +
                                                       bSlabG1 * perExpert + nTileOff);
                            bScaleKTilteStride = tileKb;
                            bScaleKBRowTotal = kbRowTotal;
                        }
                        LayoutA layoutAChunk = params.layoutA.GetTileLayout(MakeCoord(mRows, params.problemShape.k()));
                        LayoutC layoutCChunk = LayoutC(mRows, inGroupProblemShape.n());

                        // A rows are written by the AIV dispatch without invalidating this core's L2: bypass it.
                        auto *a1Ptr = reinterpret_cast<__gm__ ElementA *>(workspaceInfo.ptrA);
                        a1Ptr += gmGroupOffsetA + gmOffsetA + (int64_t)mBase * params.problemShape.k();
                        AscendC::GlobalTensor<ElementA> gmChunkA;
                        gmChunkA.SetGlobalBuffer(a1Ptr);
                        gmChunkA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

                        // Bypass L2 on C too: the SwiGLU reader is another block's AIV and can read a stale line.
                        auto *c1Ptr = reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrC);
                        c1Ptr += gmGroupOffsetC + gmOffsetC + (int64_t)mBase * inGroupProblemShape.n();
                        AscendC::GlobalTensor<ElementC> gmChunkC;
                        gmChunkC.SetGlobalBuffer(c1Ptr);
                        gmChunkC.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                        blockMmad(gmChunkA, layoutAChunk, gmB1[gmOffsetB], layoutB1, gmChunkC, layoutCChunk,
                                  gmS[gmOffsetS], layoutScale,
                                  GemmCoord{mRows, blockShape.n(), blockShape.k()}, -1, 0, gmMxScaleA,
                                  gmMxScaleB, bScaleKTilteStride, bScaleKBRowTotal);
                    }
                }
            }

            while (SwiGLURelease(chunkBounds, nChunks, groupIdx + 1, chunkCursor)) {
                syncLoopIdx++;
                if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                    blockMmad.SynchronizeBlock();
                }
                if (W2OffloadOn(params)) {
                    W2NotifyGmm1SwigluReady(chunkCursor - 1);
                } else {
                    blockMmad.Finalize(syncLoopIdx, DFC_GMM1_SWIGLU_FLAG_ID);
                }
            }

            preCurrentmSum += currentM;
            gmGroupOffsetA += inGroupProblemShape.m() * inGroupProblemShape.k();
            gmGroupOffsetC += inGroupProblemShape.m() * inGroupProblemShape.n();
            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }

        Gmm1WaitGroups(params, groupsG1 - 1, syncGroupIdx);

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }
        // Release the final SwiGLU chunk after all GMM1 rows retire.
        if (W2OffloadOn(params)) {
            W2NotifyGmm1SwigluReady(nChunks - 1);
        } else {
            blockMmad.Finalize(syncLoopIdx + 1, DFC_GMM1_SWIGLU_FLAG_ID);
        }

#endif
    }

    CATLASS_DEVICE
    void GMM2(Params const &params)
    {
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
        // 3510: fp8 uses Gmm2OfficialMx, int8 Gmm2OfficialInt8; legacy BlockMmad2 is not compiled under this arch.
        if constexpr (Gemm::Tile::IsMxFp8Payload<ElementA>::value) {
            Gmm2OfficialMx(params);
            // The shared GEMM2 appends one extra GMM2->Combine round after all routed groups (MX fp8 only).
            if constexpr (!kIsW4A8) {
                if (params.sharedExpert != 0) {
                    Gmm2SharedMx(params);
                }
            }
        } else {
            OfficialLegs::Gmm2OfficialInt8(*this, params);
            // The shared GEMM2 appends one extra GMM2->Combine round after all routed groups (int8 route).
            if (params.sharedExpert != 0) {
                Gmm2SharedInt8(params);
            }
        }
#else
        // Total span is opened in operator()<AIC> before the SwiGLU->GMM2 wait; work here is recorded per expert group.
        BlockScheduler blockScheduler;
        BlockMmad2 blockMmad(resource);

        uint32_t n2 = params.problemShape.k();
        uint32_t k2 = params.problemShape.n() / 2;

        // MX fp8: SwiGLU emits fp8 rows + per-32 e8m0 rows; B = w2 fp8 zN with e8m0 scales packed like w1.
        constexpr bool kGmm2Mx = Gemm::Tile::IsMxFp8Payload<typename BlockMmad2::ElementA>::value;

        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetC = 0;

        uint32_t startCoreIdx = 0;
        AscendC::PipeBarrier<PIPE_ALL>();

        int64_t preCurrentmSum = 0;
        const uint32_t groupsG2 = PlanGroupCount(params);
        // SwiGLU chunk bounds; each group waits for the chunk its A rows and its C2-over-C write reach.
        const uint32_t nChunksG2 = SwiGLUChunkCount(groupsG2);
        uint32_t chunkRowG2[DFC_SWIGLU_CHUNKS + 1];
        SwiGLUChunkRows(params, groupsG2, nChunksG2, chunkRowG2);
        uint32_t swigluChunkG2 = 0;

        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t groupIdx = 0; groupIdx < groupsG2; ++groupIdx) {
            uint32_t currentM = PlanGroupM(params, groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM > params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }
            // Per-group GMM2 span covers the whole expert; int8 keeps BlockMmad2, fp8 swaps in the MX variant.
            AscendC::GlobalTensor<typename BlockMmad2::ElementB> gmB2;
            AscendC::GlobalTensor<ElementScale> gmS2;
            // dfc w2 offload: this group's slab must have landed in its
            // private slot before any B read.
            if (W2OffloadOn(params) && params.w2.UseSlot(groupIdx, PlanSlot(params, groupIdx), groupsG2)) {
                W2WaitArrive(params, groupIdx);
            }
            const bool singleMTile = currentM <= L1TileShape2::M;
            const auto weights = ResolveGmm2Weights(params, groupIdx, groupsG2);
            gmB2.SetGlobalBuffer(reinterpret_cast<__gm__ typename BlockMmad2::ElementB *>(weights.w2) +
                                 weights.slab * k2 * n2);
            gmS2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(weights.s2) + weights.slab * n2);
            if (singleMTile) {
                gmB2.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                gmS2.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            GemmCoord inGroupProblemShape{currentM, n2, k2};  // M N K

            LayoutA layoutA = params.layoutA2.GetTileLayout(inGroupProblemShape.GetCoordMK());
            LayoutB layoutB2 = params.layoutB2;
            LayoutScale layoutScale = params.layoutScale2;
            LayoutC layoutC = LayoutC(inGroupProblemShape.m(), inGroupProblemShape.n());

            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape2::M, L1TileShape2::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();

            // Determine the starting loopIdx of the current core under the current groupIdx
            uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
            // Loop through the matmul of each groupIdx
            // Rows SwiGLU must have retired first: this group's A rows, raised by the C2-over-C widening, then capped
            // at the plan's rows because a C2 write past them lands outside the live C data.
            int64_t needRow = static_cast<int64_t>(preCurrentmSum) + currentM;
            const int64_t nIn = params.problemShape.n();
            if (params.problemShape.k() > nIn) {
                needRow = (needRow * static_cast<int64_t>(params.problemShape.k()) + nIn - 1) / nIn;
            }
            if (needRow > static_cast<int64_t>(chunkRowG2[nChunksG2])) {
                needRow = chunkRowG2[nChunksG2];
            }
            WaitSwigluChunk(params, static_cast<uint32_t>(needRow), chunkRowG2, nChunksG2, swigluChunkG2);

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {

                // Compute block location
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord blockShape = blockScheduler.GetActualBlockShape(blockCoord);

                // Compute initial location in logical coordinates
                MatrixCoord offsetA{blockCoord.m() * L1TileShape2::M, blockCoord.k() * L1TileShape2::K};
                MatrixCoord offsetB{blockCoord.k() * L1TileShape2::K, blockCoord.n() * L1TileShape2::N};
                MatrixCoord offsetC{blockCoord.m() * L1TileShape2::M, blockCoord.n() * L1TileShape2::N};

                int64_t gmOffsetA = layoutA.GetOffset(offsetA);
                int64_t gmOffsetB = layoutB2.GetOffset(offsetB);
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);
                int64_t gmOffsetS = blockCoord.n() * L1TileShape2::N;  // scale slab offset lives in the base
                if (currentM > 0) {
                    for (uint32_t mBase = 0; mBase < blockShape.m(); mBase += MMAD_SAFE_M) {
                        uint32_t mRows = (blockShape.m() - mBase < MMAD_SAFE_M) ? blockShape.m() - mBase : MMAD_SAFE_M;
                        LayoutA layoutAChunk = params.layoutA2.GetTileLayout(MakeCoord(mRows, inGroupProblemShape.k()));
                        LayoutC layoutCChunk = LayoutC(mRows, inGroupProblemShape.n());
                        // MX fp8 GMM2: A scales follow token rows (gmXScale2); B scales are w2 e8m0 k-tile outer.
                        AscendC::GlobalTensor<uint8_t> gmMxScaleA2;
                        AscendC::GlobalTensor<uint8_t> gmMxScaleB2;
                        uint32_t bScaleKTilteStride2 = 0;
                        uint32_t bScaleKBRowTotal2 = 0;
                        if constexpr (kGmm2Mx) {
                            uint32_t fullKb2 = (k2 + 31) / 32;
                            uint32_t scaleRowBytes2 = static_cast<uint32_t>(Align32(fullKb2));
                            int64_t rowAbs = (gmGroupOffsetA + gmOffsetA) / inGroupProblemShape.k() +
                                             static_cast<int64_t>(mBase);
                            gmMxScaleA2.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(workspaceInfo.ptrXScale2) +
                                                        rowAbs * scaleRowBytes2);
                            // Same official ColumnMajor-isB [N, kbRow] layout as GEMM1.
                            uint32_t kTiles2 = (k2 + BlockMmad2::L1TileShape::K - 1) / BlockMmad2::L1TileShape::K;
                            uint32_t tileKb2 = BlockMmad2::L1TileShape::K / 32;
                            uint32_t kbRowTotal2 = kTiles2 * tileKb2;
                            int64_t perExpert2 = static_cast<int64_t>(n2) * kbRowTotal2;
                            int64_t nTileOff2 = static_cast<int64_t>(blockCoord.n()) * L1TileShape::N * kbRowTotal2;
                            gmMxScaleB2.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(weights.s2) +
                                                        weights.slab * perExpert2 + nTileOff2);
                            bScaleKTilteStride2 = tileKb2;
                            bScaleKBRowTotal2 = kbRowTotal2;
                        }

                        // Bypass L2: another block's AIV reads C2, so an L2-resident write can be read stale.
                        auto *c2Ptr = reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrC2);
                        c2Ptr += gmGroupOffsetC + gmOffsetC + (int64_t)mBase * inGroupProblemShape.n();
                        AscendC::GlobalTensor<ElementC> gmChunkC2;
                        gmChunkC2.SetGlobalBuffer(c2Ptr);
                        gmChunkC2.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

                        // Same on the A side: AIV SwiGLU requant stores leave this core's L2 stale, so bypass it too.
                        auto *a2Ptr = reinterpret_cast<__gm__ ElementD1 *>(workspaceInfo.ptrPermutedToken);
                        a2Ptr += gmGroupOffsetA + gmOffsetA + (int64_t)mBase * inGroupProblemShape.k();
                        AscendC::GlobalTensor<ElementD1> gmChunkA2;
                        gmChunkA2.SetGlobalBuffer(a2Ptr);
                        gmChunkA2.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                        blockMmad(gmChunkA2, layoutAChunk, gmB2[gmOffsetB], layoutB2, gmChunkC2, layoutCChunk,
                                  gmS2[gmOffsetS], layoutScale,
                                  GemmCoord{mRows, blockShape.n(), blockShape.k()}, -1, 0, gmMxScaleA2,
                                  gmMxScaleB2, bScaleKTilteStride2, bScaleKBRowTotal2);
                    }
                }
            }

            blockMmad.SynchronizeBlock();
            ReleaseGmm2Group(params, groupIdx);
            preCurrentmSum += currentM;
            gmGroupOffsetA += inGroupProblemShape.m() * inGroupProblemShape.k();
            gmGroupOffsetC += inGroupProblemShape.m() * inGroupProblemShape.n();

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
        // Append the shared GMM2 at the GMM2 queue tail.
        if (params.sharedExpert != 0) {
            Gmm2Shared(params, blockMmad);
        }
        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }
#endif
    }

    // Shared-expert GMM2 (legacy int8 path, prefill and decode): {m, n2, k2} over the shared SwiGLU rows at the
    // queue tail.
#if !defined(CATLASS_ARCH) || CATLASS_ARCH != 3510
    CATLASS_DEVICE
    void Gmm2Shared(Params const &params, BlockMmad2 &blockMmad)
    {
        const uint32_t k2 = params.problemShape.n() / 2;
        const uint32_t n2 = params.problemShape.k();
        // Wait on the shared SwiGLU flag only.
        AscendC::CrossCoreWaitFlag<0x2>(DFC_SHARED_SWIGLU_GMM2_FLAG_ID);
        AscendC::PipeBarrier<PIPE_ALL>();

        BlockScheduler blockScheduler;
        AscendC::GlobalTensor<typename BlockMmad2::ElementB> gmB2;
        AscendC::GlobalTensor<ElementScale> gmS2;
        // Shared weights are local tensors; L2 stays enabled.
        gmB2.SetGlobalBuffer(reinterpret_cast<__gm__ typename BlockMmad2::ElementB *>(params.sharedW2));
        gmS2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale *>(params.sharedS2));
        GemmCoord problemShape{params.problemShape.m(), n2, k2};
        LayoutA layoutA = params.layoutA2.GetTileLayout(problemShape.GetCoordMK());
        LayoutB layoutB2 = params.layoutB2;
        LayoutScale layoutScale = params.layoutScale2;
        LayoutC layoutC = LayoutC(problemShape.m(), problemShape.n());
        blockScheduler.Update(problemShape, MakeCoord(L1TileShape2::M, L1TileShape2::N));
        const uint32_t coreLoops = blockScheduler.GetCoreLoops();
        for (uint32_t loopIdx = coreIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord blockShape = blockScheduler.GetActualBlockShape(blockCoord);
            MatrixCoord offsetA{blockCoord.m() * L1TileShape2::M, blockCoord.k() * L1TileShape2::K};
            MatrixCoord offsetB{blockCoord.k() * L1TileShape2::K, blockCoord.n() * L1TileShape2::N};
            MatrixCoord offsetC{blockCoord.m() * L1TileShape2::M, blockCoord.n() * L1TileShape2::N};
            int64_t gmOffsetA = layoutA.GetOffset(offsetA);
            int64_t gmOffsetB = layoutB2.GetOffset(offsetB);
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);
            int64_t gmOffsetS = blockCoord.n() * L1TileShape2::N;
            for (uint32_t mBase = 0; mBase < blockShape.m(); mBase += MMAD_SAFE_M) {
                uint32_t mRows = (blockShape.m() - mBase < MMAD_SAFE_M) ? blockShape.m() - mBase : MMAD_SAFE_M;
                LayoutA layoutAChunk = params.layoutA2.GetTileLayout(MakeCoord(mRows, problemShape.k()));
                LayoutC layoutCChunk = LayoutC(mRows, problemShape.n());
                // int8 route: MX scale tensors stay empty.
                AscendC::GlobalTensor<uint8_t> gmMxScaleA2;
                AscendC::GlobalTensor<uint8_t> gmMxScaleB2;
                auto *a2Ptr = reinterpret_cast<__gm__ ElementD1 *>(workspaceInfo.ptrPermutedShared);
                a2Ptr += gmOffsetA + (int64_t)mBase * problemShape.k();
                AscendC::GlobalTensor<ElementD1> gmChunkA2;
                gmChunkA2.SetGlobalBuffer(a2Ptr);
                gmChunkA2.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                auto *c2Ptr = reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrC2Shared);
                c2Ptr += gmOffsetC + (int64_t)mBase * problemShape.n();
                AscendC::GlobalTensor<ElementC> gmChunkC2;
                gmChunkC2.SetGlobalBuffer(c2Ptr);
                gmChunkC2.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                blockMmad(gmChunkA2, layoutAChunk, gmB2[gmOffsetB], layoutB2, gmChunkC2, layoutCChunk,
                          gmS2[gmOffsetS], layoutScale, GemmCoord{mRows, blockShape.n(), blockShape.k()}, -1, 0,
                          gmMxScaleA2, gmMxScaleB2, 0, 0);
            }
        }
        // One extra GMM2->Combine round for the shared dequant, on this TU's release channel.
        blockMmad.SynchronizeBlock();
        ReleaseGmm2Group(params, PlanGroupCount(params));
    }
#endif

    CATLASS_DEVICE
    void InitArithProgress(Params const &params)
    {
        AscendC::LocalTensor<float> tmpBuffer1 = resource.ubBuf.template GetBufferByByte<float>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::Duplicate(tmpBuffer1, 0.0f, (params.EP + 1) * FLAGSTRIDE);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        AscendC::GlobalTensor<float> flagGlobalBase;
        flagGlobalBase.SetGlobalBuffer(workspaceInfo.ptrSoftFlagBase);
        AscendC::DataCopy(flagGlobalBase, tmpBuffer1, (params.EP + 1) * FLAGSTRIDE);
    }

    // Cross-rank sync: read the GVA slots pushed by each rank's PublishMetaSlice and pull each source's own counts row
    CATLASS_DEVICE
    void CrossRankSyncAndlocalTokenPerExpertAllGatherAndGetSumPreRank(Params const &params)
    {
        uint32_t numPerCore = AlignUp(params.EP * params.expertPerRank, 128);
        uint32_t totalExperts = params.EP * params.expertPerRank;
        uint32_t slotDwords = metaSlotSize_ / sizeof(uint32_t);

        AscendC::LocalTensor<int32_t> tmpBuffer = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::LocalTensor<int32_t> prevSumBuf = tmpBuffer[numPerCore];
        // Metadata UB buffer after tmpBuffer + prevSumBuf (no overlap).
        int32_t metaUbByteOff = AlignUp(
            (numPerCore + params.expertPerRank) * static_cast<int32_t>(sizeof(int32_t)), 32);
        AscendC::LocalTensor<int32_t> metaUb = resource.ubBuf.template GetBufferByByte<int32_t>(metaUbByteOff);

        for (int32_t dstEpIdx = coreIdx; dstEpIdx < params.EP; dstEpIdx += coreNum) {
            uint32_t peerRowTotal = 0;
            if (dstEpIdx != params.rank) {
                // VECIN poll of the full 64B GVA slot (five GVAs + row total + flag); bypasses L2, no DCCI.
                constexpr uint32_t kUbTop = 192 * 1024;
                constexpr uint32_t vBuf = kUbTop - 64;  // 64B VECIN buffer at top
                GM_ADDR slotBase = GetZbalStateAddr(&epZbalContext_, params.rank,
                    DFC_STATE_DISPATCH_GVA_OFFSET + dstEpIdx * metaSlotSize_);
                AscendC::GlobalTensor<int32_t> slotGm;
                slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slotBase));
                do {
                    AscendC::LocalTensor<int32_t> vecUb(AscendC::TPosition::VECIN, vBuf, slotDwords);
                    AscendC::DataCopy(vecUb, slotGm, slotDwords);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                    if (static_cast<uint32_t>(vecUb(DFC_META_SLOT_FLAG_WORD)) == crossRankFlagValue_) {
                        uint32_t lo = static_cast<uint32_t>(vecUb(0));
                        uint32_t hi = static_cast<uint32_t>(vecUb(1));
                        remoteMoeGva_[dstEpIdx] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                        // Ranks may carry different token counts, so the source's own total is the only valid bound.
                        peerRowTotal = static_cast<uint32_t>(vecUb(DFC_META_SLOT_ROW_TOTAL_WORD));
                        break;
                    }
                    SPIN_WAIT_CYCLES();
                } while (true);
            } else {
                peerRowTotal = static_cast<uint32_t>(params.problemShape.m()) * static_cast<uint32_t>(params.topK);
            }

            // Pull the source's own counts row instead of the pushed copy: its published row total rejects torn/stale
            // reads, and ranks may carry different token counts.
            WaitCountsDone(params, dstEpIdx);
            {
                GM_ADDR cntAddr = GetZbalStateAddr(&epZbalContext_, dstEpIdx, DFC_STATE_TOKEN_COUNTS_OFFSET);
                AscendC::GlobalTensor<int32_t> cntGm;
                cntGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cntAddr), totalExperts);
                int32_t rowSum = 0;
                for (uint32_t attempt = 0; attempt < (1u << 20); ++attempt) {
                    // One whole-tensor DCCI replaces the per-line walk: same lines, same clean+invalidate order.
                    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                                      AscendC::DcciDst::CACHELINE_OUT>(cntGm);
                    AscendC::DataCopy(tmpBuffer, cntGm, totalExperts);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                    rowSum = 0;
                    for (uint32_t e = 0; e < totalExperts; e++) {
                        rowSum += tmpBuffer(e);
                    }
                    if (static_cast<uint32_t>(rowSum) == peerRowTotal) {
                        // Generation gate: the row sum repeats every launch, so only the stamp proves a fresh row.
                        AscendC::GlobalTensor<int32_t> genGm;
                        genGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                            GetZbalStateAddr(&epZbalContext_, dstEpIdx, DFC_STATE_CNT_GEN_OFFSET)));
                        AscendC::LocalTensor<int32_t> genUb(AscendC::TPosition::VECIN, 192 * 1024 - 96, 8);
                        AscendC::DataCopy(genUb, genGm, 8);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                        if (static_cast<uint32_t>(genUb(0)) == crossRankFlagValue_) {
                            break;
                        }
                    }
                    SPIN_WAIT_CYCLES();
                }
                // MTE2->MTE3 fence: else the workspace write can race ahead and emit the stale MTE2 buffer.
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            }

            // Write counts → tokenPerExpert workspace
            AscendC::DataCopy(tokenPerExpert[tokenPerExpertLayout(dstEpIdx, 0, 0)], tmpBuffer, numPerCore);

            // Compute prefix sum before current rank for each expert
            int32_t prevSum = 0;
            int32_t j = 0;
            for (int32_t i = 0; i < (params.rank + 1) * params.expertPerRank; i++) {
                if (i >= params.rank * params.expertPerRank) {
                    prevSumBuf(j) = prevSum;
                    j++;
                }
                prevSum += tmpBuffer(i);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(
                eprCumsum[dstEpIdx * params.expertPerRank], prevSumBuf,
                AscendC::DataCopyParams{1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0});
        }

        AscendC::SyncAll<true>();

        // Batch-read all EP contiguous GVA slots in one MTE2 burst: one DCCI pass plus one DataCopy.
        {
            uint32_t totalSlotsBytes = params.EP * metaSlotSize_;
            uint32_t totalSlotsDwords = totalSlotsBytes / sizeof(int32_t);

            GM_ADDR slotsBase = GetZbalStateAddr(&epZbalContext_, params.rank, DFC_STATE_DISPATCH_GVA_OFFSET);
            AscendC::GlobalTensor<int32_t> slotsGm;
            slotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slotsBase));

            {
                uint32_t nLines = (totalSlotsBytes + 63) / 64;
                for (uint32_t i = 0; i < nLines; i++) {
                    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                                      AscendC::DcciDst::CACHELINE_OUT>(slotsGm[i * 16]);
                }
            }
            AscendC::DataCopy(metaUb, slotsGm, totalSlotsDwords);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

            for (int32_t r = 0; r < params.EP; r++) {
                if (r == params.rank) {
                    remoteMoeGva_[r] = reinterpret_cast<uint64_t>(workspaceInfo.ptrMoeExpandedX);
                    remoteW1Gva_[r] = reinterpret_cast<uint64_t>(params.ptrB1);
                    remoteW2Gva_[r] = W2OffloadOn(params) ? params.w2.poolW2Gva
                                                          : reinterpret_cast<uint64_t>(params.ptrB2);
                    remoteS1Gva_[r] = reinterpret_cast<uint64_t>(params.ptrScale1);
                    remoteS2Gva_[r] = W2OffloadOn(params) ? params.w2.poolS2Gva
                                                          : reinterpret_cast<uint64_t>(params.ptrScale2);
                } else {
                    uint64_t *dst[5] = {&remoteMoeGva_[r], &remoteW1Gva_[r], &remoteW2Gva_[r], &remoteS1Gva_[r],
                                        &remoteS2Gva_[r]};
                    for (uint32_t w = 0; w < 5; w++) {
                        uint32_t lo = static_cast<uint32_t>(metaUb(r * slotDwords + w * 2));
                        uint32_t hi = static_cast<uint32_t>(metaUb(r * slotDwords + w * 2 + 1));
                        *dst[w] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                    }
                }
            }
        }
    }

    // Counts-done reader: wait on the source's done flag before its counts row; VECIN poll is the only proven pattern.
    CATLASS_DEVICE
    void WaitCountsDone(const Params &params, int32_t srcRank)
    {
        constexpr uint32_t kUbTop = 192 * 1024;
        constexpr uint32_t vBuf = kUbTop - 32;  // 32B VECIN buffer at top
        constexpr uint32_t kSlotDwords = DFC_STATE_CNT_DONE_STRIDE / sizeof(int32_t);
        AscendC::GlobalTensor<int32_t> doneGm;
        doneGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
            GetZbalStateAddr(&epZbalContext_, params.rank,
                DFC_STATE_CNT_DONE_OFFSET + static_cast<uint64_t>(srcRank) * DFC_STATE_CNT_DONE_STRIDE)));
        // Core 0 times its own peer wait for the front-stage split (LINE_NO tag 4).
        const int64_t waitStart = (params.profBuf != nullptr && coreIdx == 0) ? AscendC::GetSystemCycle() : 0;
        do {
            AscendC::LocalTensor<int32_t> vecUb(AscendC::TPosition::VECIN, vBuf, kSlotDwords);
            AscendC::DataCopy(vecUb, doneGm, kSlotDwords);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            if (static_cast<uint32_t>(vecUb(0)) == crossRankFlagValue_) {
                if (waitStart != 0) {
                    frontPeerWaitCycles_ = static_cast<uint64_t>(AscendC::GetSystemCycle() - waitStart);
                }
                break;
            }
            SPIN_WAIT_CYCLES();
        } while (true);
    }

    // Counts-done publisher: one 32B DataCopy per source after counts drain; MTE3 order is not visibility.
    CATLASS_DEVICE
    void PublishCountsDone(const Params &params, uint32_t startRank, uint32_t endRank)
    {
        constexpr uint32_t kSlotDwords = DFC_STATE_CNT_DONE_STRIDE / sizeof(int32_t);
        // MTE3_S, not MTE3_V: the scalar pipe never observes a vector wait, so the done flag would race the counts.
        // This drain also waits for every earlier MTE3 write of this lane, gather included: time it (tag 4).
        const bool accountDrain = params.profBuf != nullptr && coreIdx == 0;
        const int64_t drainStart = accountDrain ? AscendC::GetSystemCycle() : 0;
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        if (accountDrain) {
            frontDrainCycles_ = static_cast<uint64_t>(AscendC::GetSystemCycle() - drainStart);
        }
        constexpr uint32_t kDoneUbOff = 192 * 1024 - 2 * 32;
        AscendC::LocalTensor<int32_t> doneUb = resource.ubBuf.template GetBufferByByte<int32_t>(kDoneUbOff);
        for (uint32_t i = 0; i < kSlotDwords; i++) {
            doneUb.SetValue(static_cast<int32_t>(i), 0);
        }
        doneUb.SetValue(0, static_cast<int32_t>(crossRankFlagValue_));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        // Own counts generation stamp, written before the done flags: the accept gate rejects a stale counts row by it.
        if (startRank <= static_cast<uint32_t>(params.rank) &&
            static_cast<uint32_t>(params.rank) < endRank) {
            AscendC::GlobalTensor<int32_t> genGm;
            genGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                GetZbalStateAddr(&epZbalContext_, params.rank, DFC_STATE_CNT_GEN_OFFSET)));
            AscendC::DataCopy(genGm, doneUb, kSlotDwords);
        }
        for (uint32_t r = startRank; r < endRank; r++) {
            AscendC::GlobalTensor<int32_t> dstGm;
            dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                GetZbalStateAddr(&epZbalContext_, r,
                    DFC_STATE_CNT_DONE_OFFSET + params.rank * DFC_STATE_CNT_DONE_STRIDE)));
            AscendC::DataCopy(dstGm, doneUb, kSlotDwords);
        }
    }

    // Publish the local GVA+flag slot to all ranks' state windows.
    CATLASS_DEVICE
    void PublishMetaSlice(const Params &params)
    {
        uint32_t metaDwords = metaSlotSize_ / sizeof(uint32_t);

        // Partition remote ranks across AIV cores.
        uint32_t ranksPerCore = params.EP / coreNum;
        uint32_t rem = params.EP % coreNum;
        uint32_t startRank = ranksPerCore * coreIdx;
        if (coreIdx < rem) {
            ranksPerCore += 1;
            startRank += coreIdx;
        } else {
            startRank += rem;
        }
        uint32_t endRank = startRank + ranksPerCore;
        if (startRank >= params.EP) {
            return;
        }

        constexpr uint32_t kUbSize = 192 * 1024;

        // --- Build meta slot (five GVAs + publisher row total + flag word) ---
        AscendC::LocalTensor<int32_t> slotUb =
            resource.ubBuf.template GetBufferByByte<int32_t>(kUbSize - metaSlotSize_);
        {
            // dfc w2 offload: peers read this rank's w2/scale2 from its host-pool
            // regions, so the published pair carries the pool GVAs instead.
            const uint64_t w2Gva = W2OffloadOn(params) ? params.w2.poolW2Gva
                                                       : reinterpret_cast<uint64_t>(params.ptrB2);
            const uint64_t s2Gva = W2OffloadOn(params) ? params.w2.poolS2Gva
                                                       : reinterpret_cast<uint64_t>(params.ptrScale2);
            const uint64_t gvas[5] = {reinterpret_cast<uint64_t>(workspaceInfo.ptrMoeExpandedX),
                                      reinterpret_cast<uint64_t>(params.ptrB1),
                                      w2Gva,
                                      reinterpret_cast<uint64_t>(params.ptrScale1),
                                      s2Gva};
            for (uint32_t g = 0; g < 5; g++) {
                slotUb.SetValue(g * 2, static_cast<int32_t>(gvas[g] & 0xFFFFFFFFULL));
                slotUb.SetValue(g * 2 + 1, static_cast<int32_t>((gvas[g] >> 32) & 0xFFFFFFFFULL));
            }
            // Row total rides before the flag word, so the flag-gated read of the same 64B copy covers it too.
            const uint32_t rowTotal =
                static_cast<uint32_t>(params.problemShape.m()) * static_cast<uint32_t>(params.topK);
            slotUb.SetValue(DFC_META_SLOT_ROW_TOTAL_WORD, static_cast<int32_t>(rowTotal));
            slotUb.SetValue(DFC_META_SLOT_FLAG_WORD, static_cast<int32_t>(crossRankFlagValue_));
            for (uint32_t i = DFC_META_SLOT_FLAG_WORD + 1; i < metaDwords; i++) {
                slotUb.SetValue(static_cast<int32_t>(i), 0);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

        // --- Push the GVA slot to all remote state windows ---
        uint64_t gvaSlotBase = DFC_STATE_DISPATCH_GVA_OFFSET;
        for (uint32_t r = startRank; r < endRank; r++) {
            GM_ADDR dst = GetZbalStateAddr(&epZbalContext_, r, gvaSlotBase + params.rank * metaSlotSize_);
            AscendC::GlobalTensor<int32_t> dstGm;
            dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(dst));
            AscendC::DataCopy(dstGm, slotUb, metaDwords);
        }

        PublishCountsDone(params, startRank, endRank);
    }

    CATLASS_DEVICE
    void ResetTokenPerExpert(int32_t num)
    {
        if (coreIdx != coreNum - 1) {
            return;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::LocalTensor<int32_t> tmp = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::Duplicate(tmp, 0, num);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(tokenPerExpert, tmp, num);
    }

    CATLASS_DEVICE
    void UpdateAicFlags(const Params &params)
    {
        float flagBase = 1.0f * params.expertPerRank;
        __gm__ float *aicFinishPtr = workspaceInfo.ptrSoftFlagBase + params.EP * FLAGSTRIDE;
        float flag = 0.0f;
        float lastflag = -1.0f;
        AscendC::LocalTensor<float> tmpBuffer1 = resource.ubBuf.template GetBufferByByte<float>(0);
        __gm__ float *flagPtr = workspaceInfo.ptrSoftFlagBase;
        AscendC::GlobalTensor<float> flagGM;
        flagGM.SetGlobalBuffer(flagPtr);
        int32_t flagBufferSize = max(4, params.EP) * FLAGSTRIDE;
        AscendC::LocalTensor<float> dstValueBuffer = resource.ubBuf.template GetBufferByByte<float>(flagBufferSize);
        AscendC::LocalTensor<float> sharedTmpBuffer =
            resource.ubBuf.template GetBufferByByte<float>((flagBufferSize + 64));
        uint64_t mask[1] = {0};
        uint32_t repeatNum = (flagBufferSize / (4 * FLAGSTRIDE));
        for (int32_t i = 0; i < 4; i++) {
            if (i < params.EP) {
                mask[0] |= 1ull * (1ull << (i * 16));
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        while (flag < flagBase) {
            SPIN_WAIT_CYCLES();
            flag = flagBase;
            AscendC::DataCopy(tmpBuffer1, flagGM, params.EP * FLAGSTRIDE);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::ReduceMin<float>(dstValueBuffer, tmpBuffer1, sharedTmpBuffer, mask, repeatNum, 8, false);

            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            flag = min(flag, dstValueBuffer.GetValue(0));

            if (flag > lastflag) {
                *aicFinishPtr = flag;
                zbal::dcciCacheline((__gm__ uint8_t *)aicFinishPtr);
                lastflag = flag;
            }
        }
    }

    CATLASS_DEVICE
    void CombineSetFlag()
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    }

    // ================= Prefill expert balance: plan-driven execution =================
    CATLASS_DEVICE bool BalanceEnabled(Params const &params) const
    {
        if constexpr (!ScenarioPolicy::kExpertBalance) {
            return false;
        }
        return params.balance != 0U;
    }

    CATLASS_DEVICE __gm__ int32_t *PlanEntries() const
    {
        return reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrPlanExpertList);
    }

    // Invalidate this core's copy of a plan table before its first read: core 0's MTE3 stores do not do it for us.
    CATLASS_DEVICE void DcciPlanTable(GM_ADDR base, uint32_t bytes) const
    {
        if (base == nullptr || bytes == 0) {
            return;
        }
        AscendC::GlobalTensor<int32_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(base));
        const uint32_t lines = (bytes + 63) / 64;
        for (uint32_t i = 0; i < lines; i++) {
            AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(gm[i * 16]);
        }
    }

    // All plan tables; sizes mirror the WorkspaceInfo walk.
    CATLASS_DEVICE void DcciPlanTables(Params const &params) const
    {
        const uint32_t ep = static_cast<uint32_t>(params.EP);
        const uint32_t epr = static_cast<uint32_t>(params.expertPerRank);
        const uint32_t listCap = epr + static_cast<uint32_t>(params.balanceSlots);
        DcciPlanTable(workspaceInfo.ptrPlanMeta, 8 * static_cast<uint32_t>(sizeof(int32_t)));
        DcciPlanTable(workspaceInfo.ptrPlanExpertList, listCap * 4 * static_cast<uint32_t>(sizeof(int32_t)));
        DcciPlanTable(workspaceInfo.ptrPlanListCumsum, listCap * static_cast<uint32_t>(sizeof(int32_t)));
        DcciPlanTable(workspaceInfo.ptrPlanEntrySrcCnt, listCap * ep * static_cast<uint32_t>(sizeof(int32_t)));
        DcciPlanTable(workspaceInfo.ptrPlanEntrySrcOff, listCap * ep * static_cast<uint32_t>(sizeof(int32_t)));
        DcciPlanTable(workspaceInfo.ptrPlanKeepRows, epr * static_cast<uint32_t>(sizeof(int32_t)));
    }

    // Compute-list group count: plan listLen, or epr.
    CATLASS_DEVICE uint32_t PlanGroupCount(Params const &params) const
    {
        if constexpr (!ScenarioPolicy::kExpertBalance) {
            return static_cast<uint32_t>(params.expertPerRank);
        }
        if (params.balance == 0U) {
            return static_cast<uint32_t>(params.expertPerRank);
        }
        const uint32_t epr = static_cast<uint32_t>(params.expertPerRank);
        return BalancePlanLen(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrPlanMeta), epr,
                              static_cast<uint32_t>(params.balanceSlots));
    }

    // Rows of compute-list group g (cumsumMM expert total in the identity path).
    CATLASS_DEVICE uint32_t PlanGroupM(Params const &params, uint32_t g) const
    {
        if constexpr (!ScenarioPolicy::kExpertBalance) {
            return cumsumMM((params.EP - 1) * params.expertPerRank + g);
        }
        if (params.balance == 0U) {
            return cumsumMM((params.EP - 1) * params.expertPerRank + g);
        }
        return BalanceEntryRows(PlanEntries(), g);
    }

    // Global expert id of compute-list
    CATLASS_DEVICE uint32_t PlanExpert(Params const &params, uint32_t g) const
    {
        if constexpr (!ScenarioPolicy::kExpertBalance) {
            return static_cast<uint32_t>(params.rank) * static_cast<uint32_t>(params.expertPerRank) + g;
        }
        if (params.balance == 0U) {
            return static_cast<uint32_t>(params.rank) * static_cast<uint32_t>(params.expertPerRank) + g;
        }
        return BalanceEntryExpert(PlanEntries(), g);
    }

    // Prefetch slot marker of plan entry g (-1 local slab, >= 0 slot index).
    CATLASS_DEVICE int32_t PlanSlot(Params const &params, uint32_t g) const
    {
        if constexpr (!ScenarioPolicy::kExpertBalance) {
            return -1;
        }
        if (params.balance == 0U) {
            return -1;
        }
        return BalanceEntrySlot(PlanEntries(), g);
    }

    // slot index for slotted, foreign entries, home local expert index otherwise.
    CATLASS_DEVICE int64_t PlanSlabIdx(Params const &params, uint32_t eid, int32_t slot) const
    {
        return BalanceSlabIdx(eid, slot, static_cast<uint32_t>(params.expertPerRank));
    }

    // B-operand base: local slab home, prefetch slot foreign; which selects 0=w1 1=scale1 2=w2 3=scale2.
    CATLASS_DEVICE uint64_t PlanWeightBase(Params const &params, int32_t slot, uint32_t which) const
    {
        if (slot >= 0) {
            GM_ADDR slotBase[4] = {workspaceInfo.ptrSlotW1, workspaceInfo.ptrSlotS1, workspaceInfo.ptrSlotW2,
                                   workspaceInfo.ptrSlotS2};
            return reinterpret_cast<uint64_t>(slotBase[which]);
        }
        const uint64_t mine[4] = {reinterpret_cast<uint64_t>(params.ptrB1),
                                  reinterpret_cast<uint64_t>(params.ptrScale1),
                                  reinterpret_cast<uint64_t>(params.ptrB2),
                                  reinterpret_cast<uint64_t>(params.ptrScale2)};
        return mine[which];
    }

    // W2 offload stages are implemented in zbal_kernel_dfc_w2_pipeline.hpp.

    struct Gmm2Weights {
        uint64_t w2;
        uint64_t s2;
        int64_t slab;
    };

    CATLASS_DEVICE static bool W2OffloadOn(Params const &params);
    CATLASS_DEVICE static uint32_t LaunchedAicNum();
    CATLASS_DEVICE static uint32_t W2WorkAivNum(Params const &params);
    CATLASS_DEVICE static uint32_t W2WorkBlockNum(Params const &params);
    CATLASS_DEVICE static uint32_t W2CopyAivNum(Params const &params);
    CATLASS_DEVICE bool W2IsCopyLane(Params const &params) const;
    CATLASS_DEVICE uint32_t W2WorkLaneIdx(Params const &params) const;
    CATLASS_DEVICE Gmm2Weights ResolveGmm2Weights(Params const &params, uint32_t groupIdx, uint32_t groups) const;
    CATLASS_DEVICE static void W2WaitAivReady(GM_ADDR counterAddr, uint32_t expected);
    CATLASS_DEVICE void W2NotifyGmm1SwigluReady(uint32_t stageIdx);
    CATLASS_DEVICE void W2SwigluWaitGmm1(Params const &params, uint32_t stageIdx);
    CATLASS_DEVICE void W2NotifyArrive(Params const &params, uint32_t groupIdx);
    CATLASS_DEVICE void W2WaitArrive(Params const &params, uint32_t groupIdx);
    CATLASS_DEVICE void W2ZeroSyncRegion(GM_ADDR region, int64_t bytes,
        AscendC::LocalTensor<int32_t> const &zeroUb) const;
    CATLASS_DEVICE void ClearW2SyncRegions(Params const &params,
        AscendC::LocalTensor<int32_t> const &zeroUb) const;
    CATLASS_DEVICE void W2CopyGroup(Params const &params, uint32_t groupIdx);
    CATLASS_DEVICE void W2CopyAllGroups(Params const &params);

    // Per-expert slab byte strides {w1, scale1, w2, scale2}, mirroring the active flavor's GMM B-operand addressing.
    CATLASS_DEVICE void BalanceSlotStrides(Params const &params, int64_t (&per)[4]) const
    {
        const int64_t kBytes = params.problemShape.k();
        const int64_t nBytes = params.problemShape.n();
        per[0] = static_cast<int64_t>(W1SlabBytes(kBytes, nBytes, kBWeightBits));
        per[2] = static_cast<int64_t>(W2SlabBytes(kBytes, nBytes, kBWeightBits));
        if constexpr (std::is_same_v<ElementA, fp8_e4m3fn_t> || std::is_same_v<ElementA, fp8_e5m2_t>) {
            per[1] = static_cast<int64_t>(S1SlabBytes(kBytes, nBytes));
            per[3] = static_cast<int64_t>(S2SlabBytes(kBytes, nBytes));
        } else {
            per[1] = nBytes * static_cast<int64_t>(sizeof(ElementScale));
            per[3] = kBytes * static_cast<int64_t>(sizeof(ElementScale));
        }
    }

#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510
    CATLASS_DEVICE void LoadBalanceWeightUdma(Params const &params, __gm__ SmemShmAivUdmaInfo *info, uint32_t peer,
                                              const uint64_t (&homeGva)[4], GM_ADDR (&slotBase)[4],
                                              const int64_t (&per)[4], int64_t localIdx, int32_t slot)
    {
        constexpr uint64_t kReadChunkBytes = 2U * 1024U * 1024U;
        uint32_t pending = 0;
        const uint32_t kindEnd = W2OffloadOn(params) ? 2u : 4u;
        for (uint32_t kind = 0; kind < kindEnd; ++kind) {
            auto *src = reinterpret_cast<__gm__ uint8_t *>(homeGva[kind]) + localIdx * per[kind];
            auto *dst = slotBase[kind] + static_cast<int64_t>(slot) * per[kind];
            zbal::udma::PostSerial<SmemShmUdmaOpcode::UDMA_OP_READ>(
                params.smemId, info, peer, dst, src, static_cast<uint64_t>(per[kind]), kReadChunkBytes, pending);
        }
        zbal::udma::DrainSerial(params.smemId, info, peer);
    }
#endif

    // Prefetch a foreign expert's slabs before publishing the dispatch-ready counter.
    CATLASS_DEVICE bool BalanceLoadSlotForEntry(Params const &params, __gm__ int32_t *ent, uint32_t listIdx,
                                                [[maybe_unused]] __gm__ SmemShmAivUdmaInfo *udmaInfo)
    {
        const int32_t slot = ent[listIdx * DFC_PLAN_ENTRY_WORDS + DFC_PLAN_ENTRY_SLOT];
        if (slot < 0) {
            return false;
        }
        const uint32_t e = static_cast<uint32_t>(ent[listIdx * DFC_PLAN_ENTRY_WORDS]);
        const uint32_t home = e / static_cast<uint32_t>(params.expertPerRank);
        const int64_t localIdx = static_cast<int64_t>(e % static_cast<uint32_t>(params.expertPerRank));
        int64_t per[4];
        BalanceSlotStrides(params, per);
        uint64_t homeGva[4] = {remoteW1Gva_[home], remoteS1Gva_[home], remoteW2Gva_[home], remoteS2Gva_[home]};
        GM_ADDR slotBase[4] = {workspaceInfo.ptrSlotW1, workspaceInfo.ptrSlotS1, workspaceInfo.ptrSlotW2,
                               workspaceInfo.ptrSlotS2};
#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510
        if (udmaInfo != nullptr) {
            const uint32_t peer = epZbalContext_.comm->peerGroupRank2WorldRank[home];
            if (zbal::udma::SerialPeerReady(params.smemId, udmaInfo, peer)) {
                if (coreIdx == 0) {
                    LoadBalanceWeightUdma(params, udmaInfo, peer, homeGva, slotBase, per, localIdx, slot);
                }
                return true;
            }
        }
#endif
        // Two buffers of this size must stay below the 192KB UB floor that the dispatch metadata slot sits on.
        constexpr int32_t kSlotCopyChunkBytes = 88 * 1024;
        // Cached MTE3 store is safe: the group rendezvous orders write-back ahead of L2-bypassing slot reads.
        const uint32_t kindEnd = W2OffloadOn(params) ? 2u : 4u;
        const uint32_t laneNum = params.epilogueCoreNum;
        const uint32_t laneIdx = W2WorkLaneIdx(params);
        for (uint32_t kind = 0; kind < kindEnd; kind++) {
            const int64_t bytes = per[kind];
            const int64_t seg = (bytes + laneNum - 1) / laneNum;
            const int64_t off = static_cast<int64_t>(laneIdx) * seg;
            if (off >= bytes) {
                continue;
            }
            const int64_t n = off + seg > bytes ? bytes - off : seg;
            AscendC::GlobalTensor<int8_t> gmSrc;
            gmSrc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(homeGva[kind]) + localIdx * bytes + off);
            AscendC::GlobalTensor<int8_t> gmDst;
            gmDst.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(slotBase[kind]) +
                                  static_cast<int64_t>(slot) * bytes + off);
            CopyGMToGM(gmDst, gmSrc, static_cast<int32_t>(n), kSlotCopyChunkBytes);
        }
        return false;
    }

    // Fold one foreign token-pull into the launch counters (caller gates on profiling + lane 0).
    CATLASS_DEVICE void AccountTokenCopy(int32_t rows, int32_t bytesPerRow, int64_t startCycles, uint32_t &cnt,
                                         uint64_t &cycles, uint64_t &worstCycles, uint32_t &bytes) const
    {
        const uint64_t elapsed = static_cast<uint64_t>(AscendC::GetSystemCycle() - startCycles);
        cycles += elapsed;
        worstCycles = elapsed > worstCycles ? elapsed : worstCycles;
        bytes += static_cast<uint32_t>(rows) * static_cast<uint32_t>(bytesPerRow);
        cnt++;
    }

    // One plan segment's pull: gather tokens from source rank r's moe region
    CATLASS_DEVICE void BalancePullOneSrc(Params const &params, uint32_t rowStart, int32_t cnt, uint32_t r,
                                          int32_t srcRowOff, int64_t scaleRow)
    {
        if (rowStart >= params.maxOutputSize) {
            return;
        }
        uint32_t rows = static_cast<uint32_t>(cnt);
        if (rowStart + rows > params.maxOutputSize) {
            rows = params.maxOutputSize - rowStart;
        }
        MatrixCoord offsetA{rowStart, 0};
        const int64_t gmOffsetA = params.layoutA.GetOffset(offsetA);
        const int64_t gmOffsetPeer = static_cast<int64_t>(srcRowOff) * (params.problemShape.k() + ALIGN_512);
        AscendC::GlobalTensor<ElementA> gmRemoteA;
        gmRemoteA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(remoteMoeGva_[r]));
        if constexpr (std::is_same_v<ElementA, fp8_e4m3fn_t> || std::is_same_v<ElementA, fp8_e5m2_t>) {
            CopyGMToGMPerTokenMx(gmA[gmOffsetA], gmXScale8[rowStart * scaleRow], gmRemoteA[gmOffsetPeer],
                                 static_cast<int32_t>(rows), params.problemShape.k());
        } else {
            CopyGMToGMPerToken(gmA[gmOffsetA], gmPerTokenScale1[rowStart], gmRemoteA[gmOffsetPeer],
                               static_cast<int32_t>(rows), params.problemShape.k());
        }
    }

    // AIV: pull one (group, source) segment in <=CHUNK-row pieces and publish each piece. A segment can cross chunk
    // boundaries because the split follows destination rows; the MTE3 drain retires those copies before the add, so a
    // chunk counter reaching its row count proves the data is in GM.
    CATLASS_DEVICE void PullDispatchChunks(Params const &params, uint32_t rowStart, uint32_t rowInGroup,
                                           int32_t srcRowOff, uint32_t srcRank, uint32_t rows, uint32_t group,
                                           int64_t scaleRow)
    {
        if (rowStart >= params.maxOutputSize) {
            return;
        }
        if (rowStart + rows > params.maxOutputSize) {
            rows = params.maxOutputSize - rowStart;
        }
        for (uint32_t done = 0; done < rows;) {
            const uint32_t pos = rowInGroup + done;
            const uint32_t chunk = pos / DFC_DISPATCH_CHUNK_ROWS;
            const uint32_t chunkRoom = DFC_DISPATCH_CHUNK_ROWS - pos % DFC_DISPATCH_CHUNK_ROWS;
            const uint32_t count = rows - done < chunkRoom ? rows - done : chunkRoom;
            BalancePullOneSrc(params, rowStart + done, static_cast<int32_t>(count), srcRank,
                              srcRowOff + static_cast<int32_t>(done), scaleRow);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AddReadyBlock(DispatchChunkAddr(params, group, chunk), static_cast<int32_t>(count));
            done += count;
        }
    }

    // aiv cores for pulling tokens per rank
    CATLASS_DEVICE uint32_t ResolvePullSlices(Params const &params) const
    {
        if constexpr (!ScenarioPolicy::kMultiCorePull) {
            return 1;
        }
        const uint32_t laneNum = W2OffloadOn(params) ? W2WorkAivNum(params) : coreNum;
        const uint32_t maxQ = laneNum / static_cast<uint32_t>(params.EP);
        return maxQ < 1 ? 1 : maxQ;
    }

    // single aiv core pull tokens task
    CATLASS_DEVICE void PullIdentitySegment(Params const &params, uint32_t rowStart, uint32_t rowSrc,
                                            uint32_t srcRank, uint32_t rows)
    {
        AscendC::GlobalTensor<ElementA> gmRemoteA;
        gmRemoteA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(remoteMoeGva_[srcRank]));
        MatrixCoord offsetA{rowStart, 0};
        int64_t gmOffsetA = params.layoutA.GetOffset(offsetA);
        int64_t gmOffsetPeer = static_cast<int64_t>(rowSrc) * (params.problemShape.k() + ALIGN_512);
        if constexpr (std::is_same_v<ElementA, fp8_e4m3fn_t> || std::is_same_v<ElementA, fp8_e5m2_t>) {
            // MXFP8: payload bytes stay dense in gmA; e8m0 row tail goes to gmXScale8.
            int64_t scaleBytes = (static_cast<int64_t>(params.problemShape.k()) + 31) / 32;
            int64_t scaleRow = static_cast<int64_t>(Align32(scaleBytes));
            CopyGMToGMPerTokenMx(gmA[gmOffsetA], gmXScale8[rowStart * scaleRow], gmRemoteA[gmOffsetPeer],
                                 static_cast<int32_t>(rows), params.problemShape.k());
        } else {
            CopyGMToGMPerToken(gmA[gmOffsetA], gmPerTokenScale1[rowStart], gmRemoteA[gmOffsetPeer],
                               static_cast<int32_t>(rows), params.problemShape.k());
        }
    }

    // Plan-driven pull: gather rows into gmA/gmXScale8 by the plan tables.
    CATLASS_DEVICE void DispatchPullBalanced(Params const &params)
    {
        const uint32_t R = static_cast<uint32_t>(params.EP);
        const uint32_t groups = PlanGroupCount(params);
        const uint32_t localGroupCount = static_cast<uint32_t>(params.expertPerRank);
        __gm__ int32_t *ent = PlanEntries();
        __gm__ int32_t *srcCnt = reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrPlanEntrySrcCnt);
        __gm__ int32_t *srcOff = reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrPlanEntrySrcOff);
        int64_t scaleRow = 0;
        if constexpr (std::is_same_v<ElementA, fp8_e4m3fn_t> || std::is_same_v<ElementA, fp8_e5m2_t>) {
            scaleRow = static_cast<int64_t>(MxScaleTensorRow(params.problemShape.k()));
        }

        // Same pull partition as the identity path: lane c serves source c % R at slice c / R of pullQ.
        // The w2 offload keeps the tail blocks for the weight copy, so the burst
        // is striped over a dense compute-lane id; every compute lane carries
        // the same share regardless of where the copy blocks sit.
        const uint32_t laneIdx = W2WorkLaneIdx(params);
        const uint32_t laneNum = params.epilogueCoreNum;
        const uint32_t pullSrc = laneIdx % R;
        const uint32_t pullSlice = laneIdx / R;
        const uint32_t pullQ = ResolvePullSlices(params);
        const bool pullSliced = ScenarioPolicy::kMultiCorePull && laneNum >= R && pullQ > 1;

#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510
        [[maybe_unused]] uint32_t prologueStartCore = 0;
#endif
        // Foreign-slab copy accounting for the launch, kept on lane 0 only: {count, sum cycles, worst cycles, bytes}
        // go out on the LINE_NO channel (tag 2) right after the loop, so the per-expert cost and the total are both
        // readable without dividing by the lane count. Zero cost when profiling is off.
        const bool accountCopies = params.profBuf != nullptr && coreIdx == 0;
        uint32_t weightCnt = 0;
        uint32_t weightBytes = 0;
        uint64_t weightCycles = 0;
        uint64_t weightWorstCycles = 0;
        uint32_t pullCnt = 0;
        uint32_t pullBytes = 0;
        uint64_t pullCycles = 0;
        uint64_t pullWorstCycles = 0;
        int64_t slabBytes[4] = {0, 0, 0, 0};
        // Row bytes a foreign pull touches: dense payload plus the 512B-aligned e8m0 tail that rides each row.
        const int32_t pullRowBytes = static_cast<int32_t>(params.problemShape.k() + ALIGN_512);
        if (accountCopies) {
            BalanceSlotStrides(params, slabBytes);
        }
        __gm__ SmemShmAivUdmaInfo *udmaInfo = nullptr;
#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510
        if (params.weightUdma && groups > localGroupCount) {
            udmaInfo = zbal::udma::GetSerialInfo(params.smemId);
        }
#endif
        // Local entries come first and the migrated ones follow, so the foreign weight prologue starts at the
        // first foreign entry (the scan also tolerates a plan that interleaves them).
        uint32_t firstForeignIdx = groups;
        for (uint32_t g = 0; g < groups; ++g) {
            if (ent[g * DFC_PLAN_ENTRY_WORDS + DFC_PLAN_ENTRY_SLOT] >= 0) {
                firstForeignIdx = g;
                break;
            }
        }
        for (uint32_t listIdx = 0; listIdx < groups; listIdx++) {
            // Finish the local head before AIV 0 starts using the serial weight queues.
            if (udmaInfo != nullptr && listIdx == firstForeignIdx) {
                if (!W2OffloadOn(params)) {
                    AscendC::SyncAll<true>();
                } else if (listIdx > 0 && laneIdx == 0) {
                    WaitDispatchReady(params, listIdx - 1);
                }
            }
            ProfStart(params, ZBAL_PROF_DFC_DISPATCH_WORK);
            const uint32_t currentM = PlanGroupM(params, listIdx);
            const uint32_t rowBase = static_cast<uint32_t>(ent[listIdx * DFC_PLAN_ENTRY_WORDS + 1]);
            const bool chunkRelease = UsesDispatchChunks(
                params, static_cast<int32_t>(ent[listIdx * DFC_PLAN_ENTRY_WORDS + DFC_PLAN_ENTRY_SLOT]));
            [[maybe_unused]] bool usedWeightUdma = false;
            if (BalanceEnabled(params)) {
                // One LOAD_REMOTE_WEIGHT marker per foreign expert, raised on lane 0 only: its sample count is then the
                // foreign-expert count and each sample is that expert's slab-copy time on this lane. The per-launch
                // aggregate rides the LINE_NO channel below, so neither number is confounded by the lane count.
                const bool foreignWeight = ent[listIdx * DFC_PLAN_ENTRY_WORDS + DFC_PLAN_ENTRY_SLOT] >= 0;
                if (foreignWeight && accountCopies) {
                    ProfStart(params, ZBAL_PROF_DFC_LOAD_REMOTE_WEIGHT);
                }
                const int64_t copyStart = (foreignWeight && accountCopies) ? AscendC::GetSystemCycle() : 0;
                usedWeightUdma = BalanceLoadSlotForEntry(params, ent, listIdx, udmaInfo);
                if (foreignWeight && accountCopies) {
                    ProfStop(params, ZBAL_PROF_DFC_LOAD_REMOTE_WEIGHT);
                    const uint64_t copyCycles = static_cast<uint64_t>(AscendC::GetSystemCycle() - copyStart);
                    weightCycles += copyCycles;
                    weightWorstCycles = copyCycles > weightWorstCycles ? copyCycles : weightWorstCycles;
                    const int64_t gmm2Bytes = W2OffloadOn(params) ? 0 : slabBytes[2] + slabBytes[3];
                    weightBytes += static_cast<uint32_t>(slabBytes[0] + slabBytes[1] + gmm2Bytes);
                    weightCnt++;
                }
            }

            if (pullSliced) {
                if (pullSlice < pullQ) {
                    const int32_t cnt = srcCnt[listIdx * R + pullSrc];
                    if (cnt > 0) {
                        uint32_t intra = 0;
                        for (uint32_t q = 0; q < pullSrc; q++) {
                            intra += srcCnt[listIdx * R + q] > 0 ? static_cast<uint32_t>(srcCnt[listIdx * R + q]) : 0;
                        }
                        const uint32_t per = static_cast<uint32_t>(cnt) / pullQ;
                        const uint32_t rem = static_cast<uint32_t>(cnt) % pullQ;
                        const uint32_t begin = pullSlice * per + (pullSlice < rem ? pullSlice : rem);
                        const uint32_t sliceCnt = per + (pullSlice < rem ? 1U : 0U);
                        if (sliceCnt > 0) {
                            const bool foreignToken = pullSrc != static_cast<uint32_t>(params.rank);
                            if (foreignToken && accountCopies) {
                                ProfStart(params, ZBAL_PROF_DFC_PULL_REMOTE_TOKEN);
                            }
                            const int64_t pullStart = (foreignToken && accountCopies) ? AscendC::GetSystemCycle() : 0;
                            if (chunkRelease) {
                                PullDispatchChunks(params, rowBase + intra + begin, intra + begin,
                                                   srcOff[listIdx * R + pullSrc] + static_cast<int32_t>(begin),
                                                   pullSrc, sliceCnt, listIdx, scaleRow);
                            } else {
                                BalancePullOneSrc(params, rowBase + intra + begin, static_cast<int32_t>(sliceCnt),
                                                  pullSrc, srcOff[listIdx * R + pullSrc] + static_cast<int32_t>(begin),
                                                  scaleRow);
                            }
                            if (foreignToken && accountCopies) {
                                ProfStop(params, ZBAL_PROF_DFC_PULL_REMOTE_TOKEN);
                                AccountTokenCopy(static_cast<int32_t>(sliceCnt), pullRowBytes, pullStart, pullCnt,
                                                 pullCycles, pullWorstCycles, pullBytes);
                            }
                        }
                    }
                }
            } else {
                for (uint32_t r = laneIdx; r < R; r += laneNum) {
                    const int32_t cnt = srcCnt[listIdx * R + r];
                    if (cnt <= 0) {
                        continue;
                    }
                    uint32_t intra = 0;
                    for (uint32_t q = 0; q < r; q++) {
                        intra += srcCnt[listIdx * R + q] > 0 ? static_cast<uint32_t>(srcCnt[listIdx * R + q]) : 0;
                    }
                    const bool foreignToken = r != static_cast<uint32_t>(params.rank);
                    if (foreignToken && accountCopies) {
                        ProfStart(params, ZBAL_PROF_DFC_PULL_REMOTE_TOKEN);
                    }
                    const int64_t pullStart = (foreignToken && accountCopies) ? AscendC::GetSystemCycle() : 0;
                    if (chunkRelease) {
                        PullDispatchChunks(params, rowBase + intra, intra, srcOff[listIdx * R + r], r,
                                           static_cast<uint32_t>(cnt), listIdx, scaleRow);
                    } else {
                        BalancePullOneSrc(params, rowBase + intra, cnt, r, srcOff[listIdx * R + r], scaleRow);
                    }
                    if (foreignToken && accountCopies) {
                        ProfStop(params, ZBAL_PROF_DFC_PULL_REMOTE_TOKEN);
                        AccountTokenCopy(cnt, pullRowBytes, pullStart, pullCnt, pullCycles, pullWorstCycles, pullBytes);
                    }
                }
            }
            ProfStop(params, ZBAL_PROF_DFC_DISPATCH_WORK);
            // Settle this lane's MTE3 pulls, then bump the group counter; no grid barrier, so fast lanes move on.
            ProfStart(params, ZBAL_PROF_DFC_DISPATCH_SYNC);
            ProfStart(params, ZBAL_PROF_DFC_DISPATCH_DRAIN);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            ProfStop(params, ZBAL_PROF_DFC_DISPATCH_DRAIN);
            ProfStart(params, ZBAL_PROF_DFC_DISPATCH_ACK);
            AddDispatchReady(listIdx);
            ProfStop(params, ZBAL_PROF_DFC_DISPATCH_ACK);
            ProfStop(params, ZBAL_PROF_DFC_DISPATCH_SYNC);
            // Every work lane doubles as a relay: notify group listIdx - L on its bank stripe.
            RelayDispatchNotify(params, listIdx);

#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510
            if constexpr (kIsW4A8) {
                if (usedWeightUdma) {
                    WaitDispatchReady(params, listIdx);
                }
                OfficialLegs::ProduceW4A8Weight(*this, params, listIdx, false, rowBase, prologueStartCore);
            }
#endif
        }
        // Flush the tail groups the lookahead skipped, so each group gets exactly one relay set per lane.
        RelayDispatchDrain(params, groups);
        // Tag 2: foreign weight copies this launch = weightCnt, their total/worst cycles on lane 0 and their bytes.
        if (accountCopies) {
            zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 2, weightCnt,
                                      weightCycles, weightWorstCycles, weightBytes);
            // Tag 3: same for the foreign token pulls (segments, cycles, worst, bytes): one row per rank in --values.
            zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 3, pullCnt,
                                      pullCycles, pullWorstCycles, pullBytes);
        }
    }
    CATLASS_DEVICE
    void CountSourcePreamble(Params const &params)
    {
        const uint32_t selfRank = epZbalContext_.myRankId;
        // Compute lane 0 flips PubFlag; compute lane 1 zeroes counts. The dense
        // compute-lane id keeps both roles on compute blocks when the tail
        // blocks are dedicated to the w2 copy.
        const bool copyLane = W2IsCopyLane(params);
        const uint32_t laneIdx = W2WorkLaneIdx(params);
        if (!copyLane && laneIdx == 0) {
            GM_ADDR pubFlagAddr = GetZbalStateAddr(&epZbalContext_, selfRank, DFC_STATE_PUB_FLAG_OFFSET);
            __gm__ uint32_t *pf = reinterpret_cast<__gm__ uint32_t *>(pubFlagAddr);
            uint32_t cur = ZbalStateFlagGet(pf);
            // Per-call unique flag, never 0: a 1<->2 toggle would repeat every two calls and release a stale waiter.
            crossRankFlagValue_ = (cur >= 0xFFFFFFFEu) ? 1u : cur + 1u;
            ZbalStateFlagSet(pf, crossRankFlagValue_);
        } else if (!copyLane && laneIdx == 1) {
            // create a zero buffer in UB
            constexpr uint32_t kZeroChunk = 4096;
            AscendC::LocalTensor<int32_t> zeroUb = resource.ubBuf.template GetBufferByByte<int32_t>(0);
            AscendC::Duplicate(zeroUb, (int32_t)0, kZeroChunk);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // init set cntGM to zero
            uint32_t totalExperts = params.EP * params.expertPerRank;
            GM_ADDR cntAddr = GetZbalStateAddr(&epZbalContext_, selfRank, DFC_STATE_TOKEN_COUNTS_OFFSET);
            AscendC::GlobalTensor<int32_t> cntGm;
            cntGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cntAddr));
            for (uint32_t off = 0; off < totalExperts; off += kZeroChunk) {
                const uint32_t remain = totalExperts - off;
                AscendC::DataCopy(cntGm[off], zeroUb, remain > kZeroChunk ? kZeroChunk : remain);
            }

            // init set doneGM to zero
            GM_ADDR doneAddr = GetZbalStateAddr(&epZbalContext_, selfRank, DFC_STATE_COMBINE_DONE_OFFSET);
            AscendC::GlobalTensor<int32_t> doneGm;
            doneGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(doneAddr));
            AscendC::DataCopy(doneGm, zeroUb, params.EP * 16);

            // init set genZeroGm to zero
            GM_ADDR genAddr = GetZbalStateAddr(&epZbalContext_, selfRank, DFC_STATE_CNT_GEN_OFFSET);
            AscendC::GlobalTensor<int32_t> genZeroGm;
            genZeroGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(genAddr));
            AscendC::DataCopy(genZeroGm, zeroUb, 8);

            if (W2OffloadOn(params)) {
                ClearW2SyncRegions(params, zeroUb);
            }
            // Dispatch-ready counters: zero every launch so the AIC can wait for a plain aivNum bound.
            const uint32_t readyInts = (static_cast<uint32_t>(params.expertPerRank) +
                                        static_cast<uint32_t>(params.balanceSlots)) *
                                        static_cast<uint32_t>(DFC_READY_FLAG_INTS);
            AscendC::GlobalTensor<int32_t> readyGm;
            readyGm.SetGlobalBuffer(DispatchReadyAddr());
            for (uint32_t off = 0; off < readyInts; off += kZeroChunk) {
                const uint32_t remain = readyInts - off;
                AscendC::DataCopy(readyGm[off], zeroUb, remain > kZeroChunk ? kZeroChunk : remain);
            }
            // Chunk-ready counters: same one-shot zeroing as the group counters, so the AIC's first chunk wait has a
            // zero floor. The region only exists when the balance planner runs.
            if (params.balance != 0U) {
                const uint32_t chunkListCap = static_cast<uint32_t>(params.expertPerRank) +
                                              static_cast<uint32_t>(params.balanceSlots);
                const uint32_t chunkInts = static_cast<uint32_t>(
                    zbal::dfc::DfcDispatchChunkBytes(params.maxOutputSize, chunkListCap) / sizeof(int32_t));
                AscendC::GlobalTensor<int32_t> chunkGm;
                chunkGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrDispatchChunks));
                for (uint32_t off = 0; off < chunkInts; off += kZeroChunk) {
                    const uint32_t remain = chunkInts - off;
                    AscendC::DataCopy(chunkGm[off], zeroUb, remain > kZeroChunk ? kZeroChunk : remain);
                }
            }

            // Reset the SwiGLU chunk counters and the per-AIC GMM2 progress slots here: every core's first
            // publication this launch then starts from zero and the combine's wait has a valid floor.
            const uint64_t progressBytes = DfcAlign512(static_cast<int64_t>(DFC_SWIGLU_DONE_BYTES)) +
                                           DfcAlign512(static_cast<int64_t>(
                                               zbal::dfc::DfcGmm2ProgressBytes(params.aivNum / 2U)));
            const uint32_t progressInts = static_cast<uint32_t>(progressBytes / sizeof(int32_t));
            AscendC::GlobalTensor<int32_t> progressGm;
            progressGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrSwigluDone));
            for (uint32_t off = 0; off < progressInts; off += kZeroChunk) {
                const uint32_t remain = progressInts - off;
                AscendC::DataCopy(progressGm[off], zeroUb, remain > kZeroChunk ? kZeroChunk : remain);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    // Prefill AcquireTokenCounts: SyncAll, read pub flag, publish moe GVA, aggregate counts, derive combine GVAs.
    CATLASS_DEVICE
    void AcquireTokenCounts(Params const &params)
    {
        // MTE3 is already drained by moe's TPipe::Destroy(); SyncAll alone suffices, as in the shmem version.
        const bool accountFront = params.profBuf != nullptr && coreIdx == 0;
        const int64_t barrierStart = accountFront ? AscendC::GetSystemCycle() : 0;
        AscendC::SyncAll<true>();
        if (accountFront) {
            frontBarrierCycles_ = static_cast<uint64_t>(AscendC::GetSystemCycle() - barrierStart);
        }

        // Read crossRankFlagValue_ here; moe's SyncAll already makes core 0's flag write globally visible.
        {
            __gm__ uint32_t *pf = reinterpret_cast<__gm__ uint32_t *>(
                GetZbalStateAddr(&epZbalContext_, epZbalContext_.myRankId, DFC_STATE_PUB_FLAG_OFFSET));
            crossRankFlagValue_ = ZbalStateFlagGet(pf);
        }

        // Front-stage split on the LINE_NO channel (tag 4): how much of the cross-rank sync is the publish itself
        // (queue drain behind this lane's gather writes) versus the peer wait that follows it.
        int64_t publishStart = accountFront ? AscendC::GetSystemCycle() : 0;

        // Publish local moe GVA: one 32B DataCopy carries GVA+flag, so remote CrossRankSync never sees the flag first.
        ProfStart(params, ZBAL_PROF_DFC_PUBLISH_META);
        PublishMetaSlice(params);
        ProfStop(params, ZBAL_PROF_DFC_PUBLISH_META);
        const int64_t publishCycles = accountFront ? AscendC::GetSystemCycle() - publishStart : 0;

        // Read all ranks' metadata from own state window; no SyncAll, CrossRankSync's per-rank flag spin orders it.
        CrossRankSyncAndlocalTokenPerExpertAllGatherAndGetSumPreRank(params);
        if (accountFront) {
            const uint64_t syncCycles = static_cast<uint64_t>(AscendC::GetSystemCycle() - publishStart - publishCycles);
            zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 4,
                                      static_cast<uint64_t>(publishCycles), syncCycles, frontDrainCycles_,
                                      frontPeerWaitCycles_);
        }

        // Combine GVA = cached moe GVA + aligned offsets; this fourth coc-layout copy must stay in lockstep.
        {
            uint64_t alignedMoe = Align512(static_cast<uint64_t>(params.maxOutputSize) *
                                           (static_cast<uint64_t>(params.problemShape.k()) + ALIGN_512));
            uint64_t mxScaleRow = MxScaleTensorRow(params.problemShape.k());
            uint64_t alignedXScale8 = Align512(static_cast<uint64_t>(params.maxOutputSize) * mxScaleRow);
            uint64_t alignedScale = Align512(static_cast<uint64_t>(params.maxOutputSize) * sizeof(float));
            uint64_t combOff = alignedMoe + alignedXScale8 + alignedScale;
            for (int32_t r = 0; r < params.EP; r++) {
                remoteCombineGva_[r] = remoteMoeGva_[r] + combOff;
            }
        }
    }


    CATLASS_DEVICE
    void DispatchAndCombine(Params const &params)
    {
        initZbalContext(params.epMetaGM, params);
        // W2 copy lanes skip Dispatch, SwiGLU and Combine. All AIVs still join the launch-wide barriers.

        // Scenario seams: count-source preamble, dispatch stage, count acquisition; these are the prefill protocol.
        CountSourcePreamble(params);

        // WAW barrier: core 1 zeroes counts while MOE writes them; SyncAll<true> drains all pipes first.
        AscendC::SyncAll<true>();

        // MOE adds counts into each rank's exchange window; host puts MOE scratch after coc so regions never overlap.
        GM_ADDR localTokenPerExpert = GetZbalStateAddr(&epZbalContext_, params.rank, DFC_STATE_TOKEN_COUNTS_OFFSET);
        uint64_t moeWsOff = params.moeWorkspaceOffset;

        //---initRouting------
        ProfStart(params, ZBAL_PROF_DFC_INIT_ROUTING);
        ScenarioPolicy::DispatchStage::template Run<ElementD2>(params, workspaceInfo, localTokenPerExpert, moeWsOff);
        ProfStop(params, ZBAL_PROF_DFC_INIT_ROUTING);

        // Set the early-release flag after the routed quant mirrors x into shared-A.
        if (params.sharedExpert != 0) {
            AscendC::SyncAll<true>();
            Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_MTE3>(sharedQuantFlag_);
        }

        ProfStart(params, ZBAL_PROF_DFC_CROSS_RANK_SYNC);
        AcquireTokenCounts(params);

        const bool accountFrontTail = params.profBuf != nullptr && coreIdx == 0;
        int64_t frontTailStart = accountFrontTail ? AscendC::GetSystemCycle() : 0;
        if (coreIdx == 0) {
            // Counts rows arrive via other cores' MTE3 stores, which leave this core's lines stale: drop them first.
            {
                const uint32_t countInts = params.EP * AlignUp(params.EP * params.expertPerRank, 128u);
                DcciPlanTable(reinterpret_cast<GM_ADDR>(workspaceInfo.ptrTokenPerExpert),
                              countInts * static_cast<uint32_t>(sizeof(int32_t)));
            }
            GetCumsumForMMAIV(tokenPerExpert, cumsumMM, params.expertPerRank, params.rank, params.EP, params);
        }
        const uint64_t cumsumCycles =
            accountFrontTail ? static_cast<uint64_t>(AscendC::GetSystemCycle() - frontTailStart) : 0;
        if (accountFrontTail) {
            frontTailStart = AscendC::GetSystemCycle();
        }

        // Prefill expert-balance plan on core 0
        if constexpr (ScenarioPolicy::kExpertBalance) {
            if (params.balance != 0U && coreIdx == 0) {
                AscendC::LocalTensor<int32_t> planUb = resource.ubBuf.template GetBufferByByte<int32_t>(0);
                uint64_t planPhase[11] = {0};
                BalanceDecideAndWritePlan(
                    tokenPerExpert, planUb,
                    workspaceInfo.ptrPlanExpertList, workspaceInfo.ptrPlanListCumsum,
                    workspaceInfo.ptrPlanEntrySrcCnt, workspaceInfo.ptrPlanEntrySrcOff,
                    workspaceInfo.ptrPlanKeepRows, workspaceInfo.ptrPlanMeta,
                    static_cast<uint32_t>(params.EP), static_cast<uint32_t>(params.expertPerRank),
                    params.rank, static_cast<uint32_t>(params.balanceSlots),
                    params.maxOutputSize, params.profBuf != nullptr ? planPhase : nullptr);

                // Plan shape on the LINE_NO value channel (JSON args): tag 1 then listLen and how many entries are
                // foreign (slot >= 0), i.e. how many experts the planner actually migrated in, not the slot budget.
                if (params.profBuf != nullptr) {
                    const uint32_t listLen = PlanGroupCount(params);
                    uint32_t foreign = 0;
                    for (uint32_t g = 0; g < listLen; ++g) {
                        foreign += PlanSlot(params, g) >= 0 ? 1U : 0U;
                    }
                    zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 1,
                                              listLen, foreign, params.maxOutputSize);
                    // Tags 6/7: planner sub-stage cycles (counts / L1 / quota / seed / L2 / stats / gate / allocMe /
                    // tables / write-out), so a change can be attributed without another probe build.
                    uint64_t pc[10];
                    for (uint32_t i = 0; i < 10; ++i) {
                        pc[i] = planPhase[i + 1] - planPhase[i];
                    }
                    zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 6,
                                              pc[0], pc[1], pc[2], pc[3], pc[4]);
                    zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 7,
                                              pc[5], pc[6], pc[7], pc[8], pc[9]);
                }
            }
        }
        // Tag 5: the core-0 serial tail of the front stage, in raw cycles: init barrier wait, cumsum + plan dcci,
        // then the balance plan itself. Only core 0 runs the latter two, so this is what the AIC release waits on.
        if (accountFrontTail) {
            const uint64_t planCycles = static_cast<uint64_t>(AscendC::GetSystemCycle() - frontTailStart);
            zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 5,
                                      frontBarrierCycles_, cumsumCycles, planCycles);
        }
        ProfStop(params, ZBAL_PROF_DFC_CROSS_RANK_SYNC);

        // Pull partition: lane c serves source c % EP, slice c / EP of pullQ lanes, avoiding per-row serialization.
        // The dense compute-lane id keeps the partition gap-free when the tail
        // blocks are dedicated to the w2 copy.
        const uint32_t R = static_cast<uint32_t>(params.EP);
        const uint32_t pullLaneIdx = W2WorkLaneIdx(params);
        const uint32_t pullSrc = pullLaneIdx % R;
        const uint32_t pullSlice = pullLaneIdx / R;
        const uint32_t pullLaneNum = W2OffloadOn(params) ? W2WorkAivNum(params) : coreNum;
        const uint32_t pullQ = ResolvePullSlices(params);
        const bool pullSliced = ScenarioPolicy::kMultiCorePull && pullLaneNum >= R && pullQ > 1;

        // Per-rank source-offset accumulator: each lane tracks one rank's cumulative offset, avoiding GM table lookups.
        int32_t prevSum = 0;
        if (pullLaneIdx < params.EP) {
            prevSum = eprCumsum(pullLaneIdx * params.expertPerRank);
        } else if (pullSliced) {
            prevSum = eprCumsum(static_cast<int32_t>(pullSrc) * params.expertPerRank);
        }

        // The per-group grid barrier became per-lane ready counters; this is the one dispatch barrier left: every
        // lane's cumsum and plan tables must be in GM before any lane pulls.
        ProfStart(params, ZBAL_PROF_DFC_DISPATCH_BARRIER);
        AscendC::SyncAll<true>();
        ProfStop(params, ZBAL_PROF_DFC_DISPATCH_BARRIER);

        // Drop the stale L2 line before this core's first plan read, or the pull gathers another group's rows.
        if constexpr (ScenarioPolicy::kExpertBalance) {
            if (params.balance != 0U) {
                DcciPlanTables(params);
            }
        }
        // Dispatch-start release: publish the launch stamp, then one 0x2 set per lane; both AIV subblocks must set it.
        ReleaseDispatchToGmm1();

        uint32_t prevGroupSum1 = 0;
#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510
        [[maybe_unused]] uint32_t prologueStartCore = 0;
#endif

        ProfStart(params, ZBAL_PROF_DFC_DISPATCH);
        if (W2IsCopyLane(params)) {
            W2CopyAllGroups(params);
        } else if (BalanceEnabled(params)) {
            DispatchPullBalanced(params);
        } else {
            for (int32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
                uint32_t currentM = cumsumMM((params.EP - 1) * params.expertPerRank + groupIdx);
                if (pullSliced) {
                    // Rows split evenly, remainder over the low slices
                    if (pullSlice < pullQ) {
                        const int32_t srcBaseRow = static_cast<int32_t>(pullSrc - 1) * params.expertPerRank + groupIdx;
                        uint32_t rowStart = prevGroupSum1 + (pullSrc == 0 ? 0 : cumsumMM(srcBaseRow));
                        if (rowStart < params.maxOutputSize) {
                            uint32_t rows = tokenPerExpert(tokenPerExpertLayout(pullSrc, params.rank, groupIdx));
                            if (rowStart + rows > params.maxOutputSize) {
                                rows = params.maxOutputSize - rowStart;
                            }
                            uint32_t rowSrc = prevSum;
                            prevSum += rows;
                            const uint32_t per = rows / pullQ;
                            const uint32_t rem = rows % pullQ;
                            const uint32_t begin = pullSlice * per + (pullSlice < rem ? pullSlice : rem);
                            const uint32_t cnt = per + (pullSlice < rem ? 1U : 0U);
                            if (cnt > 0) {
                                PullIdentitySegment(params, rowStart + begin, rowSrc + begin, pullSrc, cnt);
                            }
                        }
                    }
                } else {
                    const uint32_t pullStride = W2OffloadOn(params) ? W2WorkAivNum(params) : coreNum;
                    for (int32_t dstEpIdx = static_cast<int32_t>(pullLaneIdx); dstEpIdx < params.EP;
                         dstEpIdx += static_cast<int32_t>(pullStride)) {
                        // A lane serving several ranks (EP > coreNum) restarts the row accumulator per rank.
                        prevSum = eprCumsum(dstEpIdx * params.expertPerRank);

                        const int32_t srcBaseRow = (dstEpIdx - 1) * params.expertPerRank + groupIdx;
                        uint32_t rowStart = prevGroupSum1 + (dstEpIdx == 0 ? 0 : cumsumMM(srcBaseRow));
                        if (rowStart < params.maxOutputSize) {
                            uint32_t rows = tokenPerExpert(tokenPerExpertLayout(dstEpIdx, params.rank, groupIdx));
                            if (rowStart + rows > params.maxOutputSize) {
                                rows = params.maxOutputSize - rowStart;
                            }
                            uint32_t rowSrc = prevSum;
                            prevSum += rows;
                            PullIdentitySegment(params, rowStart, rowSrc, static_cast<uint32_t>(dstEpIdx), rows);
                        }
                    }
                }
                // Same settle-then-bump as the balanced pull: the drain retires this lane's copies, then the counter.
                ProfStart(params, ZBAL_PROF_DFC_DISPATCH_DRAIN);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                ProfStop(params, ZBAL_PROF_DFC_DISPATCH_DRAIN);
                AddDispatchReady(groupIdx);
                RelayDispatchNotify(params, groupIdx);

#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510
                if constexpr (kIsW4A8) {
                    OfficialLegs::ProduceW4A8Weight(*this, params, groupIdx, false, prevGroupSum1, prologueStartCore);
                }
#endif
                prevGroupSum1 += currentM;
            }
            RelayDispatchDrain(params, static_cast<uint32_t>(params.expertPerRank));
        }  // identity pull (else of the balanced pull)
        ProfStop(params, ZBAL_PROF_DFC_DISPATCH);
#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510

        if constexpr (kIsW4A8) {
            // Retire GMM1's last returned credit before GMM2 initializes the same id.
            AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE3>(8);
        }
#endif

        // Copy expert token counts to output on core 0 only, after the release so AIC GMM1 start is not delayed.
        {
            AscendC::GlobalTensor<int32_t> ExpertTokenNums;
            ExpertTokenNums.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrExpertTokenNums));
            if (coreIdx == 0) {
                // Late copy source: the published out[1] row must come from GM after the MTE3 writes drained.
                const uint32_t tail = (params.EP - 1) * params.expertPerRank;
                CopyGMToGM(ExpertTokenNums, cumsumMM[tail], params.expertPerRank, params.ubMoveNum);
            }
        }

        uint32_t n2 = params.problemShape.k();

        // MX fp8: SwiGLU requant writes per-32 e8m0 rows to gmXScale2 instead of the fp32 perTokenScale2 row.
        constexpr bool kMxRequant = Gemm::Tile::IsMxFp8Payload<ElementD1>::value;
        uint32_t xScale2Row = 0;
        if constexpr (kMxRequant) {
            uint32_t fullKb2 = (static_cast<uint32_t>(params.problemShape.n()) / 2 + 31) / 32;
            xScale2Row = static_cast<uint32_t>(Align32(fullKb2));
        }

        typename BlockEpilogue2::Params epilogueParams{
            static_cast<int32_t>(params.EP),
            static_cast<int32_t>(params.expertPerRank),
            static_cast<int32_t>(params.rank),
            reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrTokenPerExpert),
            params.layoutD2,
            static_cast<int32_t>(n2),
            static_cast<int32_t>(L1TileShape::N),
            remoteCombineGva_,
            BalanceEnabled(params) ? reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrPlanEntrySrcCnt) : nullptr,
            BalanceEnabled(params) ? reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrPlanEntrySrcOff) : nullptr,
            BalanceEnabled(params) ? static_cast<int32_t>(PlanGroupCount(params)) : 0};

        uint32_t n = params.problemShape.n();
        BlockEpilogue2 blockEpilogue2(resource, epilogueParams);
        BlockEpilogue1 blockEpilogue1(resource, n);
#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510
        if constexpr (kIsW4A8) {
            blockEpilogue1.UpdateParams(typename BlockEpilogue1::Params{params.swigluLimit});
        }
#endif

        // SwiGLU walks DFC_SWIGLU_CHUNKS row chunks, each released by one GMM1 signal, so only the tail chunk can be
        // exposed to GMM1's own tail. GMM2 takes one coarse release plus the per-chunk counters added below.
        const bool w2CopyLane = W2IsCopyLane(params);
        // Dense compute-lane id for the row stripes; copy lanes never reach any epilogue work, so this is only
        // consumed on compute lanes.
        const uint32_t swigluLaneIdx = W2WorkLaneIdx(params);
        // Shared-expert SwiGLU runs before the routed GMM1 wait. Every AIV lane joins the cross-core handshake so
        // the 0x2 set/ack pairing stays intact; the w2 copy lanes skip only the epilogue work itself.
        if (params.sharedExpert != 0) {
            AscendC::CrossCoreWaitFlag<0x2>(DFC_SHARED_GMM1_SWIGLU_FLAG_ID);
            AscendC::SyncAll<true>();
            if (!w2CopyLane && params.problemShape.m() > 0) {
                if constexpr (!kMxRequant) {
                    MatrixCoord offsetC{0U, 0U};
                    MatrixCoord shapeC{params.problemShape.m(), params.problemShape.n()};
                    LayoutC layoutC{params.problemShape.m(), params.problemShape.n()};
                    int64_t gmOffsetC = layoutC.GetOffset(offsetC);
                    int64_t gmOffsetD = 0;
                    blockEpilogue1(gmCShared[gmOffsetC], shapeC, gmASharedScale[0], gmPermutedShared[gmOffsetD],
                                   gmScale2Shared[0], params.epilogueCoreNum, swigluLaneIdx);
                } else {
                    // MX fp8: per-32 e8m0 rows land at xScale2Row stride; rows stay 512B-padded like
                    // gmPermutedToken.
                    MatrixCoord shapeC{params.problemShape.m(), params.problemShape.n()};
                    AscendC::GlobalTensor<int8_t> gmScale2SharedMx;
                    gmScale2SharedMx.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrScale2Shared));
                    blockEpilogue1(gmCShared[0], shapeC, gmASharedScale[0], gmPermutedShared[0], gmScale2SharedMx[0],
                                   params.epilogueCoreNum, swigluLaneIdx);
                }
            }
            AscendC::SyncAll<true>();
            // Signal the shared GMM2.
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(DFC_SHARED_SWIGLU_GMM2_FLAG_ID);
        }
        const uint32_t balGroups = BalanceEnabled(params) ? PlanGroupCount(params)
                                                          : static_cast<uint32_t>(params.expertPerRank);
        const uint32_t nChunks = SwiGLUChunkCount(balGroups);
        const uint32_t half = nChunks / 2;
        uint32_t chunkRow[DFC_SWIGLU_CHUNKS + 1];
        SwiGLUChunkRows(params, balGroups, nChunks, chunkRow);
        ProfStart(params, ZBAL_PROF_DFC_SWIGLU);
        for (uint32_t c = 0; !w2CopyLane && c < nChunks; ++c) {
            const uint32_t rowStart = chunkRow[c];
            const uint32_t dequantLen = chunkRow[c + 1] - rowStart;
            // Synchronous wait: SwiGLU waits for GMM1 to retire this chunk's C rows.
            if (W2OffloadOn(params)) {
                W2SwigluWaitGmm1(params, c);
            } else {
                SwigluWaitGmm1(params);
                AscendC::SyncAll<true>();
            }
            ProfStart(params, ZBAL_PROF_DFC_SWIGLU_WORK);
            if (dequantLen > 0) {
                MatrixCoord offsetC{rowStart, 0};
                MatrixCoord shapeC{dequantLen, params.problemShape.n()};
                LayoutC layoutC{dequantLen, params.problemShape.n()};
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);
                int64_t gmOffsetD = PermutedTokenRowOffset(params, rowStart);
                const uint32_t epiCores = params.epilogueCoreNum;
                if constexpr (kMxRequant) {
                    blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStart],
                                   gmPermutedToken[gmOffsetD], gmXScale2[rowStart * xScale2Row], epiCores,
                                   swigluLaneIdx);
                } else {
                    blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStart], gmPermutedToken[gmOffsetD],
                                   gmPerTokenScale2[rowStart], epiCores, swigluLaneIdx);
                }
            }
            ProfStop(params, ZBAL_PROF_DFC_SWIGLU_WORK);
            if (!W2OffloadOn(params) && (c + 1 == half || nChunks < 2)) {
                AscendC::SyncAll<true>();
                // Coarse release: GMM2's start gate parks on it; the per-chunk counters carry the real handshake.
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(DFC_SWIGLU_GMM2_FLAG_ID);
            }
            // Publish this chunk: GMM2 must not read these permuted rows or rewrite these C rows before it lands.
            AddSwigluChunkDone(c);
        }

        blockEpilogue1.Finalize();
        ProfStop(params, ZBAL_PROF_DFC_SWIGLU);

        // W4A8 consumes each GMM2 round inside its slab prologue.
        int32_t gmm2SyncIdx = 0;
#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510

        if constexpr (kIsW4A8) {
            const uint32_t groupsW2 = PlanGroupCount(params);
            uint32_t startCore = 0;
            uint32_t rowBase = 0;
            for (uint32_t group = 0; group < groupsW2; ++group) {
                OfficialLegs::ProduceW4A8Weight(*this, params, group, true, rowBase, startCore);
                rowBase += PlanGroupM(params, group);
                CombineWaitGmm2Group(params, group, gmm2SyncIdx);
            }
            AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE3>(8);
        }
#endif

        // combineGVA_[] was already derived from remoteMoeGva_[] + fixed offset; no publish/load round-trip needed.
        if (!w2CopyLane) {
            CombineSetFlag();
            ProfStart(params, ZBAL_PROF_DFC_COMBINE);
            Combine(params, blockEpilogue2, gmm2SyncIdx);
            ProfStop(params, ZBAL_PROF_DFC_COMBINE);
        }

        // Dequantize the shared C2 rows into ptrSharedOut.
        if (params.sharedExpert != 0) {
            SharedDequantOut(params, gmm2SyncIdx);
        }

        // Drain all pipes before the done flag: SyncAll does not fence async MTE3, per-(rank, subblock) flags do.
        ProfStart(params, ZBAL_PROF_DFC_COMBINE_DONE_BARRIER);
        AscendC::PipeBarrier<PIPE_ALL>();
        // SyncAll: every local core/subblock must issue its combine writes before any subblock publishes done.
        AscendC::SyncAll<true>();
        ProfStop(params, ZBAL_PROF_DFC_COMBINE_DONE_BARRIER);

        // Before publishing the flag, one core per subblock reads one line back from every receiver.
        if (get_block_idx() == 0) {
            ProfStart(params, ZBAL_PROF_DFC_COMBINE_DONE_PROBE);
            constexpr uint32_t kProbeSlot = 192 * 1024 - 32;
            AscendC::LocalTensor<int32_t> probeUb(AscendC::TPosition::VECIN, kProbeSlot, 8);
            for (int32_t r = 0; r < params.EP; ++r) {
                AscendC::GlobalTensor<int32_t> peerGm;
                peerGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(remoteCombineGva_[r]));
                AscendC::DataCopy(probeUb, peerGm, 8);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            ProfStop(params, ZBAL_PROF_DFC_COMBINE_DONE_PROBE);
        }

        constexpr uint64_t combineDoneFlagOffset = DFC_STATE_COMBINE_DONE_OFFSET;

        // Writer (one core/subblock): publish done per (rank, subblock); Combine splits m-tiles across AIV subblocks.
        if (get_block_idx() == 0) {
            ProfStart(params, ZBAL_PROF_DFC_COMBINE_DONE_PUBLISH);
            constexpr uint32_t kFlagSlot = 192 * 1024 - 32;
            AscendC::LocalTensor<int32_t> flagUb = resource.ubBuf.template GetBufferByByte<int32_t>(kFlagSlot);
            flagUb.SetValue(0, static_cast<int32_t>(crossRankFlagValue_));
            for (int32_t i = 1; i < 8; i++) {
                flagUb.SetValue(i, 0);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            uint64_t flagOffset = combineDoneFlagOffset +
                                  (params.rank * 2 + get_subblockid()) * DFC_STATE_COMBINE_DONE_STRIDE;
            for (int32_t r = 0; r < params.EP; r++) {
                __gm__ int32_t *slotAddr = reinterpret_cast<__gm__ int32_t *>(
                    GetZbalStateAddr(&epZbalContext_, r, flagOffset));
                AscendC::GlobalTensor<int32_t> flagGm;
                flagGm.SetGlobalBuffer(slotAddr);
                AscendC::DataCopy(flagGm, flagUb, 8);
            }
            // Drain the flag copies out of MTE3 before this subblock ends.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            ProfStop(params, ZBAL_PROF_DFC_COMBINE_DONE_PUBLISH);
        }

        // Reader (every lane): wait for all (source rank, source subblock) slots, then unpermute on both subblocks.
        ProfStart(params, ZBAL_PROF_DFC_COMBINE_DONE_WAIT);
        WaitCombineDoneSlots(params, combineDoneFlagOffset, params.EP * 2);

        // Drain all pipes before reading combine data.
        AscendC::PipeBarrier<PIPE_ALL>();
        ProfStop(params, ZBAL_PROF_DFC_COMBINE_DONE_WAIT);

        ProfStart(params, ZBAL_PROF_DFC_COMBINE_DONE_UNPERMUTE);
        MoeTokenUnpermuteTilingData tilingData;
        MoeTokenUnpermuteTiling(params.problemShape.m() * params.topK, n2, params.topK, tilingData, coreNum);

        KernelMoeTokenUnpermute<ElementD2, int32_t, float, true> kernelMoeTokenUnpermuteOp;
        // laneIdx/laneNum span both AIV subblocks: get_block_idx() repeats 0..23 per subblock, so the two subblocks
        // would otherwise walk the same 24-way split and copy the output twice.
        kernelMoeTokenUnpermuteOp.Init(workspaceInfo.ptrCombineOutput, workspaceInfo.expandedRowIdx, params.probs,
                                       reinterpret_cast<GM_ADDR>(params.ptrOutput), &tilingData,
                                       static_cast<int32_t>(coreIdx), static_cast<int32_t>(coreNum));
        kernelMoeTokenUnpermuteOp.Process();

        // Shared-expert output add: out[t] += sharedOut[t] over this lane's unpermute rows.
        if (params.sharedExpert != 0) {
            SharedAccumulateOutput(params, tilingData);
        }
        ProfStop(params, ZBAL_PROF_DFC_COMBINE_DONE_UNPERMUTE);
    }

    // Shared-expert dequant (AIV): dequantize shared C2 rows into ptrSharedOut, one row stripe per lane.
    CATLASS_DEVICE
    void SharedDequantOut(Params const &params, int32_t &gmm2SyncIdx)
    {
        const uint32_t groups = PlanGroupCount(params);
        CombineWaitGmm2Group(params, groups, gmm2SyncIdx);
        AscendC::PipeBarrier<PIPE_ALL>();
        const uint32_t m = params.problemShape.m();
        const uint32_t n2 = params.problemShape.k();
        if (m == 0 || n2 == 0) {
            return;
        }
        constexpr uint32_t kDequantChunk = 16384;
        // UB staging: fp16 accum 32KB | float 64KB | D2 32KB | scale.
        AscendC::LocalTensor<ElementC> ubC2 = resource.ubBuf.template GetBufferByByte<ElementC>(0);
        AscendC::LocalTensor<float> ubF = resource.ubBuf.template GetBufferByByte<float>(32 * 1024);
        AscendC::LocalTensor<ElementD2> ubD2 = resource.ubBuf.template GetBufferByByte<ElementD2>(96 * 1024);
        const AscendC::DataCopyPadExtParams<ElementC> padC2{false, 0, 0, 0};
        // MX fp8: gmC2Shared is already dequantized fp16 by the GMM2 fixpipe (block e8m0 scales folded in),
        // so no per-row scale is applied here; the int8 route keeps the fp32 per-token scale.
        constexpr bool kMxRequant = Gemm::Tile::IsMxFp8Payload<ElementD1>::value;
        for (uint32_t row = coreIdx; row < m; row += coreNum) {
            const int64_t rowOff = static_cast<int64_t>(row) * n2;
            float scale2 = 1.0f;
            if constexpr (!kMxRequant) {
                AscendC::LocalTensor<float> ubScale = resource.ubBuf.template GetBufferByByte<float>(128 * 1024);
                const AscendC::DataCopyExtParams scaleParams{1U, sizeof(float), 0U, 0U, 0U};
                const AscendC::DataCopyPadExtParams<float> padScale{false, 0, 0, 0};
                AscendC::DataCopyPad(ubScale, gmScale2Shared[row], scaleParams, padScale);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                scale2 = ubScale.GetValue(0);
            }
            for (uint32_t base = 0; base < n2; base += kDequantChunk) {
                const uint32_t cnt = (n2 - base < kDequantChunk) ? (n2 - base) : kDequantChunk;
                const uint32_t copyBytes = static_cast<uint32_t>(cnt * sizeof(ElementC));
                const AscendC::DataCopyExtParams copyParams{1U, copyBytes, 0U, 0U, 0U};
                AscendC::DataCopyPad(ubC2, gmC2Shared[rowOff + base], copyParams, padC2);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(ubF, ubC2, AscendC::RoundMode::CAST_NONE, cnt);
                if constexpr (!kMxRequant) {
                    AscendC::Muls(ubF, ubF, scale2, cnt);
                }
                AscendC::Cast(ubD2, ubF, AscendC::RoundMode::CAST_TRUNC, cnt);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                const uint32_t storeBytes = static_cast<uint32_t>(cnt * sizeof(ElementD2));
                const AscendC::DataCopyExtParams storeParams{1U, storeBytes, 0U, 0U, 0U};
                AscendC::DataCopyPad(gmSharedOut[rowOff + base], ubD2, storeParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }

    // Shared-expert output add (AIV lanes): out[t] += sharedOut[t] right after the routed unpermute. The row range
    // mirrors KernelMoeTokenUnpermute::Init so a lane only touches rows it wrote itself.
    CATLASS_DEVICE
    void SharedAccumulateOutput(Params const &params, MoeTokenUnpermuteTilingData const &unpermuteTiling)
    {
        const uint32_t n2 = params.problemShape.k();
        // Same per-lane token split as KernelMoeTokenUnpermute::Init.
        const int64_t baseLen = unpermuteTiling.tokens_core_length;
        const int64_t remain = unpermuteTiling.tokens_core_remain;
        const int64_t lane = static_cast<int64_t>(coreIdx);
        const int64_t rows = baseLen + ((lane < remain) ? 1 : 0);
        const int64_t rowStart = (lane < remain) ? (baseLen + 1) * lane
                                                 : (baseLen + 1) * remain + baseLen * (lane - remain);
        if (rows <= 0 || n2 == 0) {
            return;
        }
        // Drain in-flight MTE3 stores before reusing UB.
        AscendC::PipeBarrier<PIPE_ALL>();

        constexpr uint32_t kAccChunk = 8192;
        // UB reuse: out 16KB | shared 16KB | two float rows 32KB each.
        AscendC::LocalTensor<ElementD2> ubOut = resource.ubBuf.template GetBufferByByte<ElementD2>(0);
        AscendC::LocalTensor<ElementD2> ubShared = resource.ubBuf.template GetBufferByByte<ElementD2>(16 * 1024);
        AscendC::LocalTensor<float> ubF0 = resource.ubBuf.template GetBufferByByte<float>(32 * 1024);
        AscendC::LocalTensor<float> ubF1 = resource.ubBuf.template GetBufferByByte<float>(64 * 1024);
        AscendC::GlobalTensor<ElementD2> gmOut;
        gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD2 *>(params.ptrOutput));
        const AscendC::DataCopyPadExtParams<ElementD2> padParams{false, 0, 0, 0};
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t rowOff = (rowStart + r) * static_cast<int64_t>(n2);
            for (uint32_t base = 0; base < n2; base += kAccChunk) {
                const uint32_t cnt = (n2 - base < kAccChunk) ? (n2 - base) : kAccChunk;
                const uint32_t copyBytes = static_cast<uint32_t>(cnt * sizeof(ElementD2));
                const AscendC::DataCopyExtParams copyParams{1U, copyBytes, 0U, 0U, 0U};
                AscendC::DataCopyPad(ubOut, gmOut[rowOff + base], copyParams, padParams);
                AscendC::DataCopyPad(ubShared, gmSharedOut[rowOff + base], copyParams, padParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(ubF0, ubOut, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(cnt));
                AscendC::Cast(ubF1, ubShared, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(cnt));
                AscendC::Add(ubF0, ubF0, ubF1, static_cast<int32_t>(cnt));
                AscendC::Cast(ubOut, ubF0, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(cnt));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopyPad(gmOut[rowOff + base], ubOut, copyParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }

    // Poll the own state window until all slotCount contiguous 32B slots at baseOffset carry this launch's flag.
    CATLASS_DEVICE
    void WaitCombineDoneSlots(Params const &params, uint64_t baseOffset, int32_t slotCount)
    {
        constexpr uint32_t kUbTop = 192 * 1024;
        const uint32_t vBuf = kUbTop - 32 - static_cast<uint32_t>(slotCount) * 32;
        __gm__ int32_t *doneBase = reinterpret_cast<__gm__ int32_t *>(
            GetZbalStateAddr(&epZbalContext_, params.rank, baseOffset));
        do {
            AscendC::LocalTensor<int32_t> vecUb(AscendC::TPosition::VECIN, vBuf, slotCount * 8);
            AscendC::GlobalTensor<int32_t> flagGm;
            flagGm.SetGlobalBuffer(doneBase);
            AscendC::DataCopy(vecUb, flagGm, slotCount * 8);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            bool allDone = true;
            for (int32_t slot = 0; slot < slotCount; ++slot) {
                if (static_cast<uint32_t>(vecUb(slot * 8)) != crossRankFlagValue_) {
                    allDone = false;
                    break;
                }
            }
            if (allDone) {
                return;
            }
            SPIN_WAIT_CYCLES();
        } while (true);
    }

    // `syncLoopIdx` is the launch-wide GMM2->Combine round cursor: w4a8 advances it inside its slab prologue (see
    // DispatchAndCombine) while GMM2 is still retiring rounds, so the waits below are no-ops for that TU.
    CATLASS_DEVICE
    void Combine(Params const &params, BlockEpilogue2 &blockEpilogue, int32_t &syncLoopIdx)
    {
        BlockScheduler blockScheduler;
        uint32_t startCoreIdx = 0;
        // Only the compute blocks join the tile schedule. The w2 copy blocks sit
        // at the tail and spend the whole combine window copying weights, so
        // counting them here would leave tiles with no AIV owner.
        const uint32_t blockNum = coreNum / 2;
        const uint32_t aicCoreNum = W2OffloadOn(params) ? W2WorkBlockNum(params) : blockNum;
        uint32_t aicCoreIdx = get_block_idx();
        uint32_t aivSubCoreIdx = get_subblockid();
        uint32_t preSrcExpertSum = 0;
        uint32_t n2 = params.problemShape.k();
        uint32_t k2 = params.problemShape.n() / 2;
        const uint32_t groups = PlanGroupCount(params);
        for (uint32_t groupIdx = 0; groupIdx < groups; ++groupIdx) {
            uint32_t currentExpertM = PlanGroupM(params, groupIdx);
            if (preSrcExpertSum >= params.maxOutputSize) {
                currentExpertM = 0;
            } else if (preSrcExpertSum + currentExpertM > params.maxOutputSize) {
                currentExpertM = params.maxOutputSize - preSrcExpertSum;
            }
            GemmCoord inGroupProblemShape{currentExpertM, n2, k2};  // M N K
            // Wait this group's GMM2 round before touching C2. Every AIC core retires every group, so one wait here
            // (even when this block owns no tile) covers all C2 writers.
            ProfStart(params, ZBAL_PROF_DFC_COMBINE_WAIT);
            CombineWaitGmm2Group(params, groupIdx, syncLoopIdx);
            ProfStop(params, ZBAL_PROF_DFC_COMBINE_WAIT);
            ProfStart(params, ZBAL_PROF_DFC_COMBINE_WORK);
            // Same tile grid as GMM2: the per-lane split below assumes the AIC's L1TileShape2 tiling of this group.
            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape2::M, L1TileShape2::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();
            uint32_t startLoopIdx =
                ((aicCoreIdx < startCoreIdx) ? (aicCoreIdx + aicCoreNum) : aicCoreIdx) - startCoreIdx;

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aicCoreNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
                int32_t m0 = 16;
                //  Block count, the shape of each block is (m0, actualBlockShape.n())
                int32_t m_rows = (actualBlockShape.m() + m0 - 1) / m0;
                // Both subblocks of a compute block split every tile: subblock-0
                // takes the first half of the rows, subblock-1 the second half
                // (plus the odd row), so combine stays balanced across all
                // compute AIV lanes.
                int32_t start_row = 0;
                int32_t aiv_m_rows = m_rows / 2;
                if (aivSubCoreIdx == 1) {
                    start_row = m_rows / 2;
                    if (start_row * 2 < m_rows) {
                        aiv_m_rows += 1;
                    }
                }
                uint32_t m_offset = blockCoord.m() * L1TileShape2::M + static_cast<uint32_t>(start_row) * m0;

                for (int32_t cur_row = 0; cur_row < aiv_m_rows; ++cur_row) {
                    GemmCoord realTileCoord{m_offset, blockCoord.n() * L1TileShape2::N, 1};
                    int32_t rowOff = (start_row + cur_row) * m0;
                    int32_t remainRows = static_cast<int32_t>(actualBlockShape.m()) - rowOff;
                    uint32_t actualm = (remainRows > m0) ? static_cast<uint32_t>(m0)
                                                         : static_cast<uint32_t>(remainRows);
                    GemmCoord realTileShape{actualm, actualBlockShape.n(), 1};
                    blockEpilogue(gmC2, gmPerTokenScale2, realTileCoord, realTileShape, groupIdx, preSrcExpertSum,
                                  eprCumsum);
                    m_offset += m0;
                }
            }
            ProfStop(params, ZBAL_PROF_DFC_COMBINE_WORK);
            preSrcExpertSum += currentExpertM;
            startCoreIdx = (startCoreIdx + coreLoops) % aicCoreNum;
        }
        ProfStart(params, ZBAL_PROF_DFC_COMBINE_DRAIN);
        blockEpilogue.Finalize();
        ProfStop(params, ZBAL_PROF_DFC_COMBINE_DRAIN);
    }

private:
    struct WorkspaceInfo {
        GM_ADDR ptrA;
        GM_ADDR ptrPerTokenScale;
        GM_ADDR ptrcumsumMM;
        GM_ADDR ptrC;
        GM_ADDR ptrC2;
        GM_ADDR ptrPermutedToken;
        GM_ADDR ptrXScale2;
        GM_ADDR ptrPerTokenScale2;
        GM_ADDR expandedRowIdx;
        GM_ADDR ptrTokenPerExpert;
        GM_ADDR ptrEprCumsum;
        GM_ADDR ptrMoeExpandedX;
        GM_ADDR ptrMoeXScale8;
        GM_ADDR ptrMoePerTokenScale;
        GM_ADDR ptrCombineOutput;
        __gm__ float *ptrSoftFlagBase;

        // Prefill expert-balance plan tables (policy/prefill_planner.hpp).
        GM_ADDR ptrPlanExpertList;
        GM_ADDR ptrPlanListCumsum;
        GM_ADDR ptrPlanEntrySrcCnt;
        GM_ADDR ptrPlanEntrySrcOff;
        GM_ADDR ptrPlanKeepRows;
        GM_ADDR ptrPlanMeta;

        // Weight prefetch slots (one array per weight kind).
        GM_ADDR ptrSlotW1;
        GM_ADDR ptrSlotS1;
        GM_ADDR ptrSlotW2;
        GM_ADDR ptrSlotS2;

        GM_ADDR ptrGmm1SwigluReady;
        GM_ADDR ptrW2Arrive;

        // GM planner scratch: reserved for the workspace layout; the planner itself now runs entirely in UB.
        GM_ADDR ptrPlanGmSrcPrefix;
        GM_ADDR ptrPlanGmAlloc;
        GM_ADDR ptrPlanGmAllocMe;

        // Dispatch-ready handshake (AIV -> AIC): one counter per plan group.
        GM_ADDR ptrDispatchReady;

        // Chunk-level dispatch handshake (AIV -> AIC): one counter per (plan group, DFC_DISPATCH_CHUNK_ROWS rows).
        GM_ADDR ptrDispatchChunks;

        // SwiGLU-chunk handshake (AIV -> AIC): one counter per SwiGLU chunk.
        GM_ADDR ptrSwigluDone;

        // Shared-expert workspace regions, appended after the routed regions.
        GM_ADDR ptrAShared;       // [m, K] quantized x
        GM_ADDR ptrASharedScale;  // [m] per-token scales, or [m, MxScaleTensorRow(K)] e8m0 on MX fp8
        GM_ADDR ptrCShared;       // [m, N] GMM1 accumulators
        GM_ADDR ptrPermutedShared;  // [m, Align512(k2)] SwiGLU output
        GM_ADDR ptrScale2Shared;    // [m] SwiGLU requant scales, or [m, MxScaleTensorRow(k2)] e8m0 on MX fp8
        GM_ADDR ptrC2Shared;        // [m, n2] GMM2 accumulators
        GM_ADDR ptrSharedOut;       // [m, n2] shared output

        CATLASS_DEVICE
        WorkspaceInfo() {}

        CATLASS_DEVICE
        WorkspaceInfo(const Params &params)
        {
            uint32_t k2 = params.problemShape.n() / 2;
            uint32_t n2 = params.problemShape.k();
            int64_t workspaceOffset = 0;
            expandedRowIdx = params.ptrWorkspace;

            {
                int64_t sz = static_cast<int64_t>(Align256(params.problemShape.m())) * params.topK
                           * static_cast<int64_t>(sizeof(int32_t));
                workspaceOffset += DfcAlign512(sz);
            }
            ptrcumsumMM = params.ptrWorkspace + workspaceOffset;

            {
                int64_t sz = static_cast<int64_t>(params.EP * params.EP * params.expertPerRank) * sizeof(int32_t);
                workspaceOffset += DfcAlign512(sz);
            }

            // tokenPerExpert must precede perTokenScale to match host CalcDispatchFFNCombineWorkspaceSize's layout.
            ptrTokenPerExpert = params.ptrWorkspace + workspaceOffset;
            {
                uint32_t numPerCoreWs = static_cast<uint32_t>(Align128(params.EP * params.expertPerRank));
                int64_t sz = static_cast<int64_t>(params.EP * numPerCoreWs) * sizeof(int32_t);
                workspaceOffset += DfcAlign512(sz);
            }

            ptrPerTokenScale = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * sizeof(ElementPerTokenScale);
                workspaceOffset += DfcAlign512(sz);
            }
            ptrPerTokenScale2 = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * sizeof(ElementPerTokenScale);
                workspaceOffset += DfcAlign512(sz);
            }

            // C2 aliases C: only the base is shared, each buffer keeps its own group walk (C strides by N, C2 by K);
            // WaitSwigluChunk holds back the groups whose C2 writes would reach the C rows SwiGLU still reads.
            ptrC = params.ptrWorkspace + workspaceOffset;
            ptrC2 = ptrC;
            {
                int64_t cBytes = static_cast<int64_t>(params.maxOutputSize) * params.problemShape.n() * sizeof(ElementC);
                int64_t c2Bytes = static_cast<int64_t>(params.maxOutputSize) * n2 * sizeof(ElementC);
                int64_t cRegion = cBytes > c2Bytes ? cBytes : c2Bytes;
                workspaceOffset += DfcAlign512(cRegion);
            }
            // Permuted rows alias A only when Align512(N/2) <= K; host and adaptor apply the same test.
            ptrA = params.ptrWorkspace + workspaceOffset;
            {
                int64_t aBytes = static_cast<int64_t>(params.maxOutputSize) * params.problemShape.k() * sizeof(ElementA);
                int64_t permutedStride = DfcAlign512(k2);
                int64_t permutedBytes = static_cast<int64_t>(params.maxOutputSize) * permutedStride;
                // Alias A only when Align512(ffn) <= hidden (ffn = n()/2, hidden = k()); else keep two regions.
                const bool aliasA = permutedStride <= static_cast<int64_t>(params.problemShape.k());
                if (aliasA) {
                    ptrPermutedToken = ptrA;
                    workspaceOffset += DfcAlign512(aBytes > permutedBytes ? aBytes : permutedBytes);
                } else {
                    ptrPermutedToken = params.ptrWorkspace + workspaceOffset + DfcAlign512(aBytes);
                    workspaceOffset += DfcAlign512(aBytes) + DfcAlign512(permutedBytes);
                }
            }

            // MXFP8 GMM2 e8m0 rows must mirror the host workspace calc right after the A region; unused by int8.
            ptrXScale2 = params.ptrWorkspace + workspaceOffset;
            {
                int64_t scaleBytes = (static_cast<int64_t>(k2) + 31) / 32;
                int64_t scaleRow = static_cast<int64_t>(Align32(scaleBytes));
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * scaleRow;
                workspaceOffset += DfcAlign512(sz);
            }
            ptrEprCumsum = params.ptrWorkspace + workspaceOffset;

            {
                // Must mirror host CalcDispatchFFNCombineWorkspaceSize: EP rows of expertPerRank prefix sums.
                int64_t sz = static_cast<int64_t>(params.EP) * params.expertPerRank *
                             static_cast<int32_t>(sizeof(int32_t));
                int64_t aligned = DfcAlign512(sz);
                workspaceOffset += aligned;
            }

            // softFlagBase after eprCumsum must match the host workspace layout, else remote GVA offsets break.
            ptrSoftFlagBase = reinterpret_cast<__gm__ float *>(params.ptrWorkspace + workspaceOffset);
            {
                int64_t sz = static_cast<int64_t>(params.EP + 1) * sizeof(int32_t) * FLAGSTRIDE;
                int64_t aligned = DfcAlign512(sz);
                workspaceOffset += aligned;
            }

            // Moe workspace rows = max(maxOutputSize, M*topK); gather writes each pair at its global sorted slot.
            int64_t moeSrcRows = static_cast<int64_t>(params.problemShape.m()) * params.topK;
            if (moeSrcRows < static_cast<int64_t>(params.maxOutputSize)) {
                moeSrcRows = static_cast<int64_t>(params.maxOutputSize);
            }
            ptrMoeExpandedX = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = moeSrcRows * (params.problemShape.k() + ALIGN_512);
                workspaceOffset += DfcAlign512(sz);
            }

            // MXFP8 block-scale pull buffer [moeSrcRows, Align32(Ceil(K/32))]; must follow host layout.
            ptrMoeXScale8 = params.ptrWorkspace + workspaceOffset;
            {
                int64_t scaleBytes = (static_cast<int64_t>(params.problemShape.k()) + 31) / 32;
                int64_t scaleRow = static_cast<int64_t>(Align32(scaleBytes));
                int64_t sz = moeSrcRows * scaleRow;
                workspaceOffset += DfcAlign512(sz);
            }

            ptrMoePerTokenScale = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = moeSrcRows * sizeof(float);
                workspaceOffset += DfcAlign512(sz);
            }

            // Combine local workspace: dequantized output (replaces offsetD in exchange window).
            ptrCombineOutput = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * n2 * static_cast<int64_t>(sizeof(ElementD2));
                workspaceOffset += DfcAlign512(sz);
            }

            // Plan tables use listCap = epr + S, slotCnt = S; the walk must mirror host Calc/adaptor Compute.
            const uint32_t slots = static_cast<uint32_t>(params.balanceSlots);
            uint32_t listCap = static_cast<uint32_t>(params.expertPerRank) + slots;
            ptrPlanExpertList = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(listCap) * 4 * sizeof(int32_t);
                workspaceOffset += DfcAlign512(sz);
            }
            ptrPlanListCumsum = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(listCap) * sizeof(int32_t);
                workspaceOffset += DfcAlign512(sz);
            }
            ptrPlanEntrySrcCnt = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(listCap) * params.EP * sizeof(int32_t);
                workspaceOffset += DfcAlign512(sz);
            }
            ptrPlanEntrySrcOff = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(listCap) * params.EP * sizeof(int32_t);
                workspaceOffset += DfcAlign512(sz);
            }
            ptrPlanKeepRows = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.expertPerRank) * sizeof(int32_t);
                workspaceOffset += DfcAlign512(sz);
            }
            ptrPlanMeta = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = 8 * sizeof(int32_t);
                workspaceOffset += DfcAlign512(sz);
            }

            const int64_t slotCnt = params.balance != 0U ? static_cast<int64_t>(slots) : 0;
            const bool w2OffloadOn = W2OffloadOn(params);
            const int64_t w2SlotCnt = w2OffloadOn ? static_cast<int64_t>(listCap) : slotCnt;
            ptrSlotW1 = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = slotCnt * static_cast<int64_t>(W1SlabBytes(params.problemShape.k(),
                                                                       params.problemShape.n(), kBWeightBits));
                workspaceOffset += DfcAlign512(sz);
            }
            ptrSlotS1 = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz =
                    slotCnt * static_cast<int64_t>(S1SlabBytes(params.problemShape.k(), params.problemShape.n()));
                workspaceOffset += DfcAlign512(sz);
            }
            ptrSlotW2 = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = w2SlotCnt * static_cast<int64_t>(W2SlabBytes(params.problemShape.k(),
                                                                       params.problemShape.n(), kBWeightBits));
                workspaceOffset += DfcAlign512(sz);
            }
            ptrSlotS2 = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz =
                    w2SlotCnt * static_cast<int64_t>(S2SlabBytes(params.problemShape.k(), params.problemShape.n()));
                workspaceOffset += DfcAlign512(sz);
            }

            // W2 copy lanes do not take part in the SwiGLU cross-core barriers.
            const int64_t launchedAic = w2OffloadOn ? static_cast<int64_t>(LaunchedAicNum()) : 0;
            const int64_t copyAivNum = w2OffloadOn ? static_cast<int64_t>(zbal::dfc::kW2CopyAivs) : 0;
            ptrGmm1SwigluReady = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = launchedAic * DFC_SWIGLU_CHUNKS * zbal::dfc::kW2Gmm1ReadyStride;
                workspaceOffset += DfcAlign512(sz);
            }
            ptrW2Arrive = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = w2OffloadOn ? copyAivNum * zbal::dfc::kW2ArriveStride : 0;
                workspaceOffset += DfcAlign512(sz);
            }

            // GM planner scratch: reserved (padded to 32B) even though the UB-resident planner no longer touches it.
            {
                const int64_t epr = params.expertPerRank;
                const int64_t ep = static_cast<int64_t>(params.EP);
                const int64_t e = ep * epr;
                const bool balance = params.balance != 0U;
                ptrPlanGmSrcPrefix = params.ptrWorkspace + workspaceOffset;
                if (balance) {
                    int64_t sz = ep * BalanceWindowInts(static_cast<uint32_t>(e) + 1) * sizeof(int32_t);
                    workspaceOffset += DfcAlign512(sz);
                }
                ptrPlanGmAlloc = params.ptrWorkspace + workspaceOffset;
                if (balance) {
                    int64_t sz = ep * BalanceWindowInts(static_cast<uint32_t>(e)) * sizeof(int32_t);
                    workspaceOffset += DfcAlign512(sz);
                }
                ptrPlanGmAllocMe = params.ptrWorkspace + workspaceOffset;
                if (balance) {
                    int64_t sz = e * sizeof(int32_t);
                    workspaceOffset += DfcAlign512(sz);
                }
            }

            // Dispatch-ready counters last: one counter per plan group. Must mirror the host
            // CalcDispatchFFNCombineWorkspaceSize tail and the adaptor size walk.
            ptrDispatchReady = params.ptrWorkspace + workspaceOffset;
            {
                const int64_t listCap = static_cast<int64_t>(params.expertPerRank) +
                                        static_cast<int64_t>(params.balanceSlots);
                workspaceOffset += DfcAlign512(listCap * DFC_READY_FLAG_INTS * static_cast<int64_t>(sizeof(uint32_t)));
            }

            // Chunk-level dispatch-ready counters: one 32B block per (group, chunk). Same host/adaptor tail order.
            ptrDispatchChunks = params.ptrWorkspace + workspaceOffset;
            if (params.balance != 0U) {
                const uint64_t listCap = static_cast<uint64_t>(params.expertPerRank) +
                                         static_cast<uint64_t>(params.balanceSlots);
                workspaceOffset += DfcAlign512(static_cast<int64_t>(
                    zbal::dfc::DfcDispatchChunkBytes(static_cast<uint64_t>(params.maxOutputSize), listCap)));
            }

            // SwiGLU-chunk counters, then the per-AIC GMM2 progress slots; same host/adaptor tail order.
            ptrSwigluDone = params.ptrWorkspace + workspaceOffset;
            workspaceOffset += DfcAlign512(static_cast<int64_t>(DFC_SWIGLU_DONE_BYTES)) +
                               DfcAlign512(static_cast<int64_t>(
                                   zbal::dfc::DfcGmm2ProgressBytes(params.aivNum / 2U)));

            // Shared-expert regions, appended after the routed regions.
            {
                const int64_t m64 = static_cast<int64_t>(params.problemShape.m());
                // MX fp8 mirrors per-32 e8m0 rows; the int8 route keeps one float scale per token row.
                constexpr bool kSharedMx = Gemm::Tile::IsMxFp8Payload<ElementA>::value;
                const int64_t aScaleRow = kSharedMx
                                              ? static_cast<int64_t>(MxScaleTensorRow(params.problemShape.k()))
                                              : static_cast<int64_t>(sizeof(ElementPerTokenScale));
                const int64_t s2ScaleRow = kSharedMx ? static_cast<int64_t>(MxScaleTensorRow(k2))
                                                     : static_cast<int64_t>(sizeof(ElementPerTokenScale));
                ptrAShared = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += DfcAlign512(m64 * params.problemShape.k() * sizeof(ElementA));
                ptrASharedScale = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += DfcAlign512(m64 * aScaleRow);
                ptrCShared = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += DfcAlign512(m64 * params.problemShape.n() * sizeof(ElementC));
                ptrPermutedShared = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += DfcAlign512(m64 * DfcAlign512(k2));
                ptrScale2Shared = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += DfcAlign512(m64 * s2ScaleRow);
                ptrC2Shared = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += DfcAlign512(m64 * n2 * sizeof(ElementC));
                ptrSharedOut = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += DfcAlign512(m64 * n2 * sizeof(ElementD2));
            }
        }
    };

    struct PeermemInfo {
        // offsetPeerTokenPerExpert: token counts in state window (written by moe)
        int64_t offsetPeerTokenPerExpert;

        CATLASS_DEVICE
        PeermemInfo() {}

        CATLASS_DEVICE
        PeermemInfo(const Params &params, const ZbalCommContext &ctx)
        {
            (void)params;
            (void)ctx;
            // Token counts at state window offset 16 (written by moe_init_routing_quant).
            offsetPeerTokenPerExpert = DFC_STATE_TOKEN_COUNTS_OFFSET + DFC_STATE_FLAGSTRIDE;
        }
    };

    // Init zbal context from EP group metadata; call only on AIV cores, since epMetaGM may MTE-OOB on AIC cores.
    CATLASS_DEVICE void initZbalContext(GM_ADDR epMetaGM, const Params &params)
    {
        auto epComm = reinterpret_cast<__gm__ CommGroupInfo *>(epMetaGM);
        epZbalContext_.comm = epComm;
        epZbalContext_.dataWindowBase = reinterpret_cast<__gm__ uint8_t *>(epComm->myAddressExchangeGva);
        epZbalContext_.myRankId = epComm->myGroupRank;
        epZbalContext_.worldSize = epComm->groupSize;
        epZbalContext_.localDeviceMemSize = epComm->localDeviceMemSize;

        uint64_t totalMetaSize = epComm->sizeForExchangeAddress;
        // Follow fused_deep_moe EXEC_FLAG_DEEP_FUSE: no data window; the whole exchange space is the state window.
        epZbalContext_.dataWindowSize = 0;
        epZbalContext_.stateWindowBase = epZbalContext_.dataWindowBase;
        epZbalContext_.stateWindowSize = totalMetaSize;

        // Pre-compute adjusted bases so address helpers skip the peerGroupRank2WorldRank[curPe] GM read.
        ZbalContextCommitAddrs(&epZbalContext_);

        // Set up peermem layout now that we know the window size.
        peermemInfo = PeermemInfo(params, epZbalContext_);
        // tokenPerExpert uses workspace buffer for combined cross-rank layout.
        tokenPerExpert.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrTokenPerExpert));
        tokenPerExpertLayout = Layout3D(AlignUp(params.EP * params.expertPerRank, ALIGN_128), params.expertPerRank);

        metaSlotSize_ = static_cast<uint32_t>(DFC_STATE_META_SLOT_SIZE);
    }

    Arch::Resource<ArchTag> resource;

    uint32_t coreIdx;
    uint32_t coreNum;
    uint32_t crossRankFlagValue_{1};

    // Front-stage split (LINE_NO tag 4/5): publish queue drain vs peer wait, and the core-0 serial tail.
    uint64_t frontDrainCycles_{0};
    uint64_t frontPeerWaitCycles_{0};
    uint64_t frontBarrierCycles_{0};

    // GMM2->Combine: one reverse pair per bank stripe, so the AIC can retire any group without running a stripe past
    // the reverse-ack depth. The slot channel (w2 offload) tracks the smallest progress a full scan has proven.
    ReverseFlag combineFlags_[DFC_COMBINE_BANK_PAIRS];
    uint32_t gmm2SlotFloor_{0};
    // Dispatch->GMM1: one reverse pair per bank stripe, released by the pull-lane relay and consumed by GMM1. Sized for
    // the larger 9-pair table; the 7-pair shared-expert table fills the leading entries only.
    ReverseFlag dispatchFlags_[DFC_DISPATCH_BANK_PAIRS_OFF];
    // The only other reverse-ack pair: the shared-expert quant release runs ahead of its AIC consumer.
    ReverseFlag sharedQuantFlag_{DFC_SHARED_QUANT_FLAG_ID, DFC_SHARED_QUANT_RV_FLAG_ID};

    WorkspaceInfo workspaceInfo;
    PeermemInfo peermemInfo;

    AscendC::GlobalTensor<ElementA> gmA;
    AscendC::GlobalTensor<int8_t> gmXScale8; // MXFP8 e8m0 rows for the fp8 A operand (int8 path unused)
    AscendC::GlobalTensor<int8_t> gmXScale2; // MXFP8 e8m0 rows for the fp8 GMM2 A operand (int8 path unused)
    AscendC::GlobalTensor<ElementC> gmC;

    AscendC::GlobalTensor<ElementD1> gmPermutedToken;
    AscendC::GlobalTensor<ElementC2> gmC2;

    AscendC::GlobalTensor<ElementPerTokenScale> gmPerTokenScale1;
    AscendC::GlobalTensor<ElementPerTokenScale> gmPerTokenScale2;

    // Shared-expert tensors (prefill int8).
    AscendC::GlobalTensor<int8_t> gmAShared; // shared A is always int8
    AscendC::GlobalTensor<ElementPerTokenScale> gmASharedScale;
    AscendC::GlobalTensor<ElementC> gmCShared;
    AscendC::GlobalTensor<ElementD1> gmPermutedShared;
    AscendC::GlobalTensor<ElementPerTokenScale> gmScale2Shared;
    AscendC::GlobalTensor<ElementC> gmC2Shared;
    AscendC::GlobalTensor<ElementD2> gmSharedOut;

    AscendC::GlobalTensor<int32_t> tokenPerExpert;
    AscendC::GlobalTensor<int32_t> cumsumMM;
    AscendC::GlobalTensor<int32_t> eprCumsum;
    Layout3D tokenPerExpertLayout;
    ZbalCommContext epZbalContext_;
    uint64_t remoteMoeGva_[DFC_MAX_EP];
    uint64_t remoteCombineGva_[DFC_MAX_EP];
    uint64_t remoteW1Gva_[DFC_MAX_EP];
    uint64_t remoteW2Gva_[DFC_MAX_EP];
    uint64_t remoteS1Gva_[DFC_MAX_EP];
    uint64_t remoteS2Gva_[DFC_MAX_EP];
    uint32_t metaSlotSize_{0};              // Per-rank metadata slot size (bytes)
};

}  // namespace Catlass::Gemm::Kernel

#include "zbal_kernel_dfc_w2_pipeline.hpp"

#endif  // DISPATCH_FFN_COMBINE_KERNEL_HPP
