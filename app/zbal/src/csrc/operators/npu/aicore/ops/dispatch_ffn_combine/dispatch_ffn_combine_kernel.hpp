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

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/detail/callback.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "dispatch_ffn_combine_kernel/utils/block_mmad_preload_async_fixpipe_quant.hpp"
#include "dispatch_ffn_combine_kernel/utils/copy_gm_to_l1_custom.hpp"
#include "dispatch_ffn_combine_kernel/utils/copy_l0c_to_gm_custom.hpp"
#include "dispatch_ffn_combine_kernel/utils/block_epilogue_pertoken_row.hpp"
#include "dispatch_ffn_combine_kernel/utils/block_epilogue_pertoken_v2.hpp"
#include "dispatch_ffn_combine_kernel/utils/block_epilogue_pertoken_swiglu.hpp"
#include "zbal_kernel_dispatch_ffn_combine_comm.h"
#include "zbal_kernel_trace.h"
#include "dispatch_ffn_combine_kernel/utils/const_args.hpp"
#include "dispatch_ffn_combine_kernel/utils/layout3d.hpp"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant_v2/moe_init_routing_quant_v2_tiling_data.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant_v2/moe_init_routing_quant_v2.cpp"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant_v2/moe_v2_fullload_dynamic_quant.h"
#include "dispatch_ffn_combine_kernel/unpermute/moe_token_unpermute.h"
#include "dispatch_ffn_combine_kernel/utils/get_tensor_addr.hpp"

using namespace AscendC;

namespace Catlass::Gemm::Kernel {

using namespace ZbalCam;

constexpr uint16_t SYNCFLAGC2V = 9;
constexpr uint16_t SYNCFLAGV2C = 10;

__aicore__ inline void SPIN_WAIT_CYCLES()
{
    constexpr int64_t SLEEP_CYCLE = 25;
    int64_t st = AscendC::GetSystemCycle();
    while (AscendC::GetSystemCycle() - st < SLEEP_CYCLE) { ; }
}

template <class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_,
          class BlockEpilogue2_>
class DispatchFFNCombineKernel
{
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
    using ElementScale = uint64_t;
    using LayoutScale = typename layout::VectorLayout;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = typename layout::VectorLayout;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue1 = BlockEpilogue1_;
    using BlockEpilogue2 = BlockEpilogue2_;
    using ElementD1 = typename BlockEpilogue1::ElementD;
    using LayoutD1 = typename BlockEpilogue1::LayoutD;
    using ElementD2 = typename BlockEpilogue2::ElementD;
    using LayoutD2 = typename BlockEpilogue2::LayoutD;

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
        GM_ADDR epMetaGM;  // raw pointer, dereferenced only by AIV cores
        //--------------
        GM_ADDR expertIdx;
        GM_ADDR moeInitRoutingQuantV2Scale;
        GM_ADDR moeInitRoutingQuantV2Offset;
        GM_ADDR expandedX;
        GM_ADDR expandedRowIdx;
        GM_ADDR expertTokensCountOrCumsum;
        GM_ADDR expertTokensBeforeCapacity;
        GM_ADDR dynamicQuantScale;
        GM_ADDR probs;
        int64_t topK;
        uint64_t initRoutingQuantTilingKey;
        uint32_t epilogueCoreNum;
        uint32_t epilogueGranularity;
        optiling::MoeInitRoutingQuantV2TilingData moeInitRoutingQuantV2TilingData;
        //--------------

        // Methods
        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(GemmCoord problemShape_, uint32_t EP_, uint32_t listLen_, uint32_t expertPerRank_,
               uint32_t maxOutputSize_, uint32_t rank_, uint32_t rankSize_, int64_t topK_,
               uint64_t initRoutingQuantTilingKey_, uint32_t epilogueCoreNum_, uint32_t epilogueGranularity_,
               GM_ADDR ptrA_, LayoutA layoutA_, LayoutA layoutA2_, GM_ADDR ptrB1_, LayoutB layoutB1_, GM_ADDR ptrB2_,
               LayoutB layoutB2_, GM_ADDR ptrScale1_, LayoutScale layoutScale1_, GM_ADDR ptrScale2_,
               LayoutScale layoutScale2_, GM_ADDR ptrOutput_, LayoutD2 layoutD1_, LayoutD2 layoutD2_,
               GM_ADDR expertIdx_, GM_ADDR moeInitRoutingQuantV2Scale_, GM_ADDR moeInitRoutingQuantV2Offset_,
               GM_ADDR expertTokensBeforeCapacity_, GM_ADDR probs_, GM_ADDR ptrWorkspace_, GM_ADDR gmExpertTokenNums_,
               int32_t ubMoveNum_, GM_ADDR epMetaGM_,
               optiling::MoeInitRoutingQuantV2TilingData moeInitRoutingQuantV2TilingData_)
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
              epilogueGranularity(epilogueGranularity_),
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
              moeInitRoutingQuantV2Scale(moeInitRoutingQuantV2Scale_),
              moeInitRoutingQuantV2Offset(moeInitRoutingQuantV2Offset_),
              expertTokensBeforeCapacity(expertTokensBeforeCapacity_),
              probs(probs_),
              ptrWorkspace(ptrWorkspace_),
              ptrExpertTokenNums(gmExpertTokenNums_),
              ubMoveNum(ubMoveNum_),
              epMetaGM(epMetaGM_),
              moeInitRoutingQuantV2TilingData(moeInitRoutingQuantV2TilingData_)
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
            // Use AscendC::GetSubBlockNum() instead of get_subblockdim().
            // fused_deep_moe uses GetSubBlockNum() in its GMM kernel
            // (grouped_matmul_...workspace.h:185).  get_subblockdim()
            // returns 1 on this kernel but GetSubBlockNum() may return 2.
            coreNum = get_block_num() * AscendC::GetSubBlockNum();
        }

        initBuffer(params);
    }

    CATLASS_DEVICE
    ~DispatchFFNCombineKernel() {}

    // Template-specialized operator() matching shmem dispatch_ffn_combine_kernel.
    // AIC cores only compile GMM1/GMM2, AIV cores only compile DispatchAndCombine,
    // avoiding icache pollution and conservative register allocation from if-else.
    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params)
    {
        GMM1(params);
        AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C);
        GMM2(params);
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params)
    {
        DispatchAndCombine(params);
    }

private:
    CATLASS_DEVICE void initBuffer(Params const &params)
    {
        // Diagnostic: return early to check if kernel init / initBuffer succeeds.
        // Delete this line once init is confirmed stable.
        // return;

        workspaceInfo = WorkspaceInfo(params);
        cumsumMM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrcumsumMM));
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(workspaceInfo.ptrA));
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrC));
        gmPermutedToken.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD1 *>(workspaceInfo.ptrPermutedToken));
        gmC2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrC2));
        gmPerTokenScale1.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementPerTokenScale *>(workspaceInfo.ptrPerTokenScale));
        gmPerTokenScale2.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementPerTokenScale *>(workspaceInfo.ptrPerTokenScale2));
        preSumBeforeRank.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrSumBeforeRank));
    }

    template <typename T>
    CATLASS_DEVICE void CopyGMToGM(AscendC::GlobalTensor<T> dst, AscendC::GlobalTensor<T> src, int32_t elemNum,
                                   int32_t ubMoveNum)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

        using TType = Gemm::GemmType<T, layout::RowMajor>;
        using CopyGmToUb = Epilogue::Tile::CopyGm2Ub<ArchTag, TType>;
        using CopyUbToGm = Epilogue::Tile::CopyUb2Gm<ArchTag, TType>;
        CopyGmToUb copyGmToUb;
        CopyUbToGm copyUbToGm;
        constexpr int32_t BufferNum = 2;
        int tmpBufferSize = 32 * 1024 / sizeof(T);  // 32 KB
        AscendC::LocalTensor<T> tmpBuffer1 = resource.ubBuf.template GetBufferByByte<T>(0);
        tmpBuffer1.SetSize(tmpBufferSize);
        int tmpBufferOffset = 96 * 1024;  // half of UB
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

    // Move tokens and scales together, then write them to different positions respectively.
    // Original deep-ep dispatch pattern: one plain MTE2 DataCopy per token covering the
    // whole row (hiddenSize token bytes + trailing 4B scale), ping-pong double buffered
    // through VECCALC UB, then MTE3 writes the token and DataCopyPad writes the scale.
    // Used for both self and remote ranks — the published GVA is a plain GM address.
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

    CATLASS_DEVICE
    void GetCumsumForMMAIV(AscendC::GlobalTensor<int32_t> &tokenPerExpert, AscendC::GlobalTensor<int32_t> &result,
                           uint32_t expertPerRank, uint32_t rankId, uint32_t EP, const Params &params)
    {
        // tokenPerExpert workspace was populated by CrossRankSyncAndlocalTokenPerExpertAllGatherAndGetSumPreRankV2.
        // Layout: row dstEpIdx starts at dstEpIdx * numPerCoreAligned, and the first expertPerRank entries are
        // the per-expert token counts for that source rank.  Compute the prefix sum across ranks for each local
        // expert group and store it contiguously in cumsumMM.  GMM1 dispatch uses:
        //   currentM = cumsumMM[(EP-1)*expertPerRank + groupIdx]                 (total tokens for this expert)
        //   rowStart = cumsumMM[(dstEpIdx-1)*expertPerRank + groupIdx] + prev    (offset into gmA for this source rank)
        uint32_t numPerCoreAligned = AlignUp(EP * expertPerRank, 128u);
        (void)numPerCoreAligned;
        AscendC::LocalTensor<int32_t> tmpBuffer1 = resource.ubBuf.template GetBufferByByte<int32_t>(0);

        // expertPerRank * 4 bytes is not always a 32B multiple (e.g. expertPerRank=4
        // at EP=16 gives 16B), and the GM row start (rankId * expertPerRank * 4B) is
        // not always 32B-aligned either.  Plain DataCopy requires both, so stage each
        // row at 32B-aligned UB offsets and use DataCopyPad, which tolerates
        // unaligned GM addresses and byte-granular lengths.
        uint32_t rowInts = AlignUp(expertPerRank * static_cast<uint32_t>(sizeof(int32_t)), 32u) /
                           static_cast<uint32_t>(sizeof(int32_t));
        AscendC::DataCopyExtParams copyParams{1, expertPerRank * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0U};

        // Read each source rank's per-expert counts into a contiguous UB buffer.
        // tokenPerExpert is indexed as [srcEpIdx][rankId][expertGroup].  Use
        // rankId to read the correct expert range (experts rankId*expertPerRank
        // through (rankId+1)*expertPerRank-1).  Previously hardwired to 0,
        // which only works for rank 0 and caused rank 1 to compute cumsum for
        // the wrong expert range.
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

        // Write the prefix-sum table contiguously to cumsumMM.  The UB->GM
        // DataCopyPad overload takes DataCopyParams (blockLen in bytes) and has
        // no pad-params argument, matching the preSumBeforeRank write in
        // CrossRankSyncAndlocalTokenPerExpertAllGatherAndGetSumPreRankV2.
        AscendC::DataCopyParams writeParams{1, static_cast<uint16_t>(expertPerRank * sizeof(int32_t)), 0, 0};
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t dstEpIdx = 0; dstEpIdx < EP; ++dstEpIdx) {
            AscendC::DataCopyPad(result[dstEpIdx * expertPerRank], tmpBuffer1[dstEpIdx * rowInts], writeParams);
        }
        AscendC::PipeBarrier<PIPE_MTE3>();

        (void)rankId;
    }

    CATLASS_DEVICE
    void GMM1(Params const &params)
    {
        icache_preload(8);
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);
        float aivFinishGroups = 0.0f;
        __gm__ float *aivFinishPtr = workspaceInfo.ptrSoftFlagBase + params.EP * FLAGSTRIDE;

        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = 0;
        uint32_t startCoreIdx = 0;
        uint32_t syncGroupIdx = 0;
        int64_t preCurrentmSum = 0;
        int32_t syncLoopIdx = -1;

        uint16_t syncgmmIdx = 0;
        AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx /
                                        CROSS_CORE_FLAG_MAX_SET_COUNT);  // Wait for AIV to finish cumsum for matmul
        syncgmmIdx++;
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentM = cumsumMM((params.EP - 1) * params.expertPerRank + groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM >= params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }
            AscendC::GlobalTensor<ElementB> gmB1;
            AscendC::GlobalTensor<ElementScale> gmS;
            int32_t arrayGroupIdx = params.listLen == 1 ? 0 : groupIdx;
            gmB1.SetGlobalBuffer(params.ptrB1);
            gmS.SetGlobalBuffer(params.ptrScale1);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (currentM <= L1TileShape::M) {
                gmB1.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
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
            // Loop through the matmul of each groupIdx

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                for (; syncGroupIdx <= groupIdx; syncGroupIdx++) {
                    AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
                    syncgmmIdx++;
                }

                // Compute block location
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
                // Compute initial location in logical coordinates
                MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
                MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
                MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
                int64_t gmOffsetA = layoutA.GetOffset(offsetA);
                int64_t gmOffsetB = layoutB1.GetOffset(offsetB);
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);
                int64_t gmOffsetS =
                    groupIdx * params.problemShape.n() + blockCoord.n() * L1TileShape::N;  // One scale group per expert
                if (currentM > 0) {
                    blockMmad(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmB1[gmGroupOffsetB + gmOffsetB], layoutB1,
                              gmC[gmGroupOffsetC + gmOffsetC], layoutC, gmS[gmOffsetS], layoutScale, actualBlockShape);
                }
            }

            if ((groupIdx + 1) == params.epilogueGranularity && (groupIdx < params.expertPerRank - 1)) {
                syncLoopIdx++;
                if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                    blockMmad.SynchronizeBlock();
                }
                // Synchronization signal: GMM1 notifies SwiGLU [1]
                blockMmad.Finalize(syncLoopIdx, SYNCFLAGC2V);
            }

            preCurrentmSum += currentM;
            gmGroupOffsetA += inGroupProblemShape.m() * inGroupProblemShape.k();
            if (params.listLen == 1) {
                gmGroupOffsetB += inGroupProblemShape.k() * inGroupProblemShape.n();
            }
            gmGroupOffsetC += inGroupProblemShape.m() * inGroupProblemShape.n();
            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }

        for (; syncGroupIdx < params.expertPerRank; syncGroupIdx++) {
            AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
            syncgmmIdx++;
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }
        // Synchronization signal: GMM1 notifies SwiGLU [2]
        blockMmad.Finalize(syncLoopIdx + 1, SYNCFLAGC2V);
    }

    CATLASS_DEVICE
    void GMM2(Params const &params)
    {
        icache_preload(8);
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);

        uint32_t n2 = params.problemShape.k();
        uint32_t k2 = params.problemShape.n() / 2;

        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = 0;

        uint32_t startCoreIdx = 0;

        AscendC::PipeBarrier<PIPE_ALL>();

        int64_t preCurrentmSum = 0;
        int32_t syncLoopIdx = -1;
        uint32_t lastDequantExpertNum = params.expertPerRank;

        if (params.epilogueGranularity < params.expertPerRank) {
            lastDequantExpertNum = params.expertPerRank - params.epilogueGranularity;
        }

        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentM = cumsumMM((params.EP - 1) * params.expertPerRank + groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM > params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }
            AscendC::GlobalTensor<ElementB> gmB2;
            AscendC::GlobalTensor<ElementScale> gmS2;
            int32_t arrayGroupIdx = params.listLen == 1 ? 0 : groupIdx;
            gmB2.SetGlobalBuffer(params.ptrB2);
            gmS2.SetGlobalBuffer(params.ptrScale2);
            if (currentM <= L1TileShape::M) {
                gmB2.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            GemmCoord inGroupProblemShape{currentM, n2, k2};  // M N K

            LayoutA layoutA = params.layoutA2.GetTileLayout(inGroupProblemShape.GetCoordMK());
            LayoutB layoutB2 = params.layoutB2;
            LayoutScale layoutScale = params.layoutScale2;
            LayoutC layoutC = LayoutC(inGroupProblemShape.m(), inGroupProblemShape.n());

            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();

            // Determine the starting loopIdx of the current core under the current groupIdx
            uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
            // Loop through the matmul of each groupIdx
            if (params.expertPerRank > lastDequantExpertNum &&
                groupIdx + 1 == params.expertPerRank - lastDequantExpertNum) {
                AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C);
            }

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                if (loopIdx + coreNum >= coreLoops) {
                    syncLoopIdx = groupIdx;
                }

                // Compute block location
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                // Compute initial location in logical coordinates
                MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
                MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
                MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};

                int64_t gmOffsetA = layoutA.GetOffset(offsetA);
                int64_t gmOffsetB = layoutB2.GetOffset(offsetB);
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);
                int64_t gmOffsetS = blockCoord.n() * L1TileShape::N +
                                    (params.listLen == 1 ? groupIdx * n2 : 0);  // One scale group per expert
                if (currentM > 0) {
                    blockMmad(gmPermutedToken[gmGroupOffsetA + gmOffsetA], layoutA, gmB2[gmGroupOffsetB + gmOffsetB],
                              layoutB2, gmC2[gmGroupOffsetC + gmOffsetC], layoutC, gmS2[gmOffsetS], layoutScale,
                              actualBlockShape, syncLoopIdx, 0);
                }
            }
            preCurrentmSum += currentM;
            gmGroupOffsetA += inGroupProblemShape.m() * inGroupProblemShape.k();
            if (params.listLen == 1) {
                gmGroupOffsetB += inGroupProblemShape.k() * inGroupProblemShape.n();
            }
            gmGroupOffsetC += inGroupProblemShape.m() * inGroupProblemShape.n();

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }
    }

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

    // Cross-rank sync: read token counts + GVA from local state window
    // (pushed here by each rank's PublishMetaSlice).  Zero HCCS reads.
    CATLASS_DEVICE
    void CrossRankSyncAndlocalTokenPerExpertAllGatherAndGetSumPreRankV2(Params const &params)
    {
        uint32_t numPerCore = AlignUp(params.EP * params.expertPerRank, 128);
        uint32_t totalExperts = params.EP * params.expertPerRank;
        uint32_t slotDwords = metaSlotSize_ / sizeof(uint32_t);
        uint32_t cntBytes = totalExperts * static_cast<uint32_t>(sizeof(int32_t));
        uint64_t cntsBase = DFC_STATE_DISPATCH_GVA_OFFSET + params.EP * metaSlotSize_;

        AscendC::LocalTensor<int32_t> tmpBuffer = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::LocalTensor<int32_t> prevSumBuf = tmpBuffer[numPerCore];
        // Metadata UB buffer after tmpBuffer + prevSumBuf (no overlap).
        int32_t metaUbByteOff = AlignUp(
            (numPerCore + params.expertPerRank) * static_cast<int32_t>(sizeof(int32_t)), 32);
        AscendC::LocalTensor<int32_t> metaUb = resource.ubBuf.template GetBufferByByte<int32_t>(metaUbByteOff);

        for (int32_t dstEpIdx = coreIdx; dstEpIdx < params.EP; dstEpIdx += coreNum) {
            if (dstEpIdx != params.rank) {
                // P0-1: VECIN poll of full 32B GVA slot — bypasses L2, no DCCI.
                constexpr uint32_t kUbTop = 192 * 1024;
                constexpr uint32_t vBuf = kUbTop - 32;  // 32B VECIN buffer at top
                GM_ADDR slotBase = GetZbalStateAddr(&epZbalContext_, params.rank,
                    DFC_STATE_DISPATCH_GVA_OFFSET + dstEpIdx * metaSlotSize_);
                AscendC::GlobalTensor<int32_t> slotGm;
                slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slotBase));
                do {
                    AscendC::LocalTensor<int32_t> vecUb(
                        AscendC::TPosition::VECIN, vBuf, slotDwords);
                    AscendC::DataCopy(vecUb, slotGm, slotDwords);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                    if (static_cast<uint32_t>(vecUb(2)) == crossRankFlagValue_) {
                        uint32_t lo = static_cast<uint32_t>(vecUb(0));
                        uint32_t hi = static_cast<uint32_t>(vecUb(1));
                        remoteMoeGva_[dstEpIdx] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                        break;
                    }
                    SPIN_WAIT_CYCLES();
                } while (true);
            }

            // --- Read token counts from LOCAL state window (pushed by remote) ---
            // DCCI before read because remote rank's MTE3 writes go through L2.
            {
                GM_ADDR cntAddr = GetZbalStateAddr(&epZbalContext_, params.rank,
                    cntsBase + dstEpIdx * totalExperts * static_cast<uint64_t>(sizeof(int32_t)));
                AscendC::GlobalTensor<int32_t> cntGm;
                cntGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cntAddr));
                uint32_t nLines = (cntBytes + 63) / 64 + 1;
                for (uint32_t i = 0; i < nLines; i++) {
                    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                                      AscendC::DcciDst::CACHELINE_OUT>(cntGm[i * 16]);
                }
                AscendC::DataCopy(tmpBuffer, cntGm, totalExperts);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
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
                preSumBeforeRank[dstEpIdx * params.expertPerRank], prevSumBuf,
                AscendC::DataCopyParams{1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0});
        }

        AscendC::SyncAll<true>();

        // Batch read all EP GVA slots from own state window in one MTE2 burst.
        // All slots are contiguous (EP * metaSlotSize_ bytes); one DCCI pass
        // + one DataCopy replaces N per-slot reads from the stride + fill loops.
        {
            uint32_t totalSlotsBytes = params.EP * metaSlotSize_;
            uint32_t totalSlotsDwords = totalSlotsBytes / sizeof(int32_t);

            GM_ADDR slotsBase = GetZbalStateAddr(&epZbalContext_, params.rank,
                DFC_STATE_DISPATCH_GVA_OFFSET);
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
                } else {
                    uint32_t lo = static_cast<uint32_t>(metaUb(r * slotDwords));
                    uint32_t hi = static_cast<uint32_t>(metaUb(r * slotDwords + 1));
                    remoteMoeGva_[r] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                }
            }
        }
    }

    // Publish GVA+flag AND token counts to all ranks' state windows.
    // GVA+flag at DFC_STATE_DISPATCH_GVA_OFFSET (32B slot per rank).
    // Counts at DFC_STATE_DISPATCH_GVA_OFFSET + EP*32B (compact, per rank).
    // CrossRankSync reads everything from local state window — zero HCCS.
    CATLASS_DEVICE
    void PublishMetaSlice(const Params &params)
    {
        uint32_t metaDwords = metaSlotSize_ / sizeof(uint32_t);
        uint32_t totalExperts = params.EP * params.expertPerRank;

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

        // --- Build GVA+flag slot (32B) ---
        AscendC::LocalTensor<int32_t> slotUb =
            resource.ubBuf.template GetBufferByByte<int32_t>(kUbSize - metaSlotSize_);
        {
            uint64_t moeGva = reinterpret_cast<uint64_t>(workspaceInfo.ptrMoeExpandedX);
            slotUb.SetValue(0, static_cast<int32_t>(moeGva & 0xFFFFFFFFULL));
            slotUb.SetValue(1, static_cast<int32_t>((moeGva >> 32) & 0xFFFFFFFFULL));
            slotUb.SetValue(2, static_cast<int32_t>(crossRankFlagValue_));
            for (uint32_t i = 3; i < metaDwords; i++) {
                slotUb.SetValue(static_cast<int32_t>(i), 0);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

        // --- Read local token counts from exchange window ---
        AscendC::LocalTensor<int32_t> cntUb =
            resource.ubBuf.template GetBufferByByte<int32_t>(0);
        {
            AscendC::GlobalTensor<int32_t> cntGm;
            cntGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                GetZbalStateAddr(&epZbalContext_, params.rank, DFC_STATE_TOKEN_COUNTS_OFFSET)));
            uint32_t cntBytes = totalExperts * sizeof(int32_t);
            uint32_t nLines = (cntBytes + 63) / 64 + 1;
            for (uint32_t i = 0; i < nLines; i++) {
                AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                                  AscendC::DcciDst::CACHELINE_OUT>(cntGm[i * 16]);
            }
            AscendC::DataCopy(cntUb, cntGm, totalExperts);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        }

        // --- Push GVA slot + counts to all remote state windows ---
        uint64_t gvaSlotBase = DFC_STATE_DISPATCH_GVA_OFFSET;
        uint64_t cntsBase = DFC_STATE_DISPATCH_GVA_OFFSET + params.EP * metaSlotSize_;
        for (uint32_t r = startRank; r < endRank; r++) {
            // GVA+flag slot: 32B at gvaSlotBase + rank * 32B
            {
                GM_ADDR dst = GetZbalStateAddr(&epZbalContext_, r,
                    gvaSlotBase + params.rank * metaSlotSize_);
                AscendC::GlobalTensor<int32_t> dstGm;
                dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(dst));
                AscendC::DataCopy(dstGm, slotUb, metaDwords);
            }
            // Token counts: compact at cntsBase + rank * totalExperts * 4B
            {
                GM_ADDR dst = GetZbalStateAddr(&epZbalContext_, r,
                    cntsBase + params.rank * totalExperts * static_cast<uint64_t>(sizeof(int32_t)));
                AscendC::GlobalTensor<int32_t> dstGm;
                dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(dst));
                AscendC::DataCopy(dstGm, cntUb, totalExperts);
            }
        }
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

    CATLASS_DEVICE
    void DispatchAndCombine(Params const &params)
    {
        icache_preload(8);

        initZbalContext(params.epMetaGM, params);

        zbal::ZBAL_PROF_START(epZbalContext_.comm, ZBAL_PROF_DFC_KERNEL_ALL);

        // Core 0: flip PubFlag.  Core 1: zero token counts.
        // No SyncAll here — most cores don't need crossRankFlagValue_ until
        // PublishMetaSlice (after moe).  moe's own SyncAll below guarantees
        // core 0's flag write is visible before the flag read there.
        {
            if (coreIdx == 0) {
                __gm__ uint32_t *pf = reinterpret_cast<__gm__ uint32_t *>(
                    GetZbalStateAddr(&epZbalContext_, epZbalContext_.myRankId, DFC_STATE_PUB_FLAG_OFFSET));
                uint32_t cur = ZbalStateFlagGet(pf);
                crossRankFlagValue_ = (cur == 2u) ? 1u : 2u;
                ZbalStateFlagSet(pf, crossRankFlagValue_);
            } else if (coreIdx == 1) {
                // Zero token counts in own exchange window before moe AtomicAdd.
                // Wait MTE3 to guarantee zeroes reach DDR before moe starts.
                AscendC::LocalTensor<int32_t> zeroUb = resource.ubBuf.template GetBufferByByte<int32_t>(0);
                AscendC::Duplicate(zeroUb, (int32_t)0, 4096);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                uint32_t totalExperts = params.EP * params.expertPerRank;
                AscendC::GlobalTensor<int32_t> cntGm;
                cntGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                    GetZbalStateAddr(&epZbalContext_, epZbalContext_.myRankId, DFC_STATE_TOKEN_COUNTS_OFFSET)));
                AscendC::DataCopy(cntGm, zeroUb, totalExperts);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
        }

        // MOE writes token counts directly to the zbal exchange window at
        // offset 0 (equivalent to original HCCL shmem).  Each rank's MOE
        // atomically adds to its own exchange window region.  CrossRankSync
        // reads all ranks' counts via VECIN and aggregates them.
        GM_ADDR localTokenPerExpert = GetZbalStateAddr(&epZbalContext_, params.rank, DFC_STATE_TOKEN_COUNTS_OFFSET);
        // Host places the MOE scratch region at a dedicated offset after the
        // coc workspace so it does not overlap with ptrMoeExpandedX / ptrCombineOutput.
        uint64_t moeWsOff = params.moeWorkspaceOffset;

        //---initRouting------
        // Moe output goes to local workspace (follows fused_deep_moe EXEC_FLAG_DEEP_FUSE).
        zbal::ZBAL_PROF_START(epZbalContext_.comm, ZBAL_PROF_DFC_INIT_ROUTING);
        moe_init_routing_quant_v2<ElementD2>(
            reinterpret_cast<GM_ADDR>(params.ptrA), params.expertIdx, params.moeInitRoutingQuantV2Scale,
            params.moeInitRoutingQuantV2Offset,
            workspaceInfo.ptrMoeExpandedX, workspaceInfo.expandedRowIdx,
            localTokenPerExpert, params.expertTokensBeforeCapacity,
            workspaceInfo.ptrMoePerTokenScale,
            reinterpret_cast<GM_ADDR>(reinterpret_cast<__gm__ uint8_t *>(params.ptrWorkspace) + moeWsOff),
            &params.moeInitRoutingQuantV2TilingData,
            params.initRoutingQuantTilingKey, nullptr);

        // MTE3 is already drained by moe's TPipe::Destroy().  SyncAll
        // alone is sufficient — shmem version only uses SyncAll here.
        AscendC::SyncAll<true>();
        zbal::ZBAL_PROF_STOP(epZbalContext_.comm, ZBAL_PROF_DFC_INIT_ROUTING);

        // Read crossRankFlagValue_ here instead of before moe — most cores
        // don't need it until PublishMetaSlice.  moe's SyncAll guarantees
        // core 0's flag write is globally visible by this point.
        {
            __gm__ uint32_t *pf = reinterpret_cast<__gm__ uint32_t *>(
                GetZbalStateAddr(&epZbalContext_, epZbalContext_.myRankId, DFC_STATE_PUB_FLAG_OFFSET));
            crossRankFlagValue_ = ZbalStateFlagGet(pf);
        }

        // Publish local moe workspace GVA to all ranks' state windows.
        // GVA+flag written atomically in one 32B DataCopy — HCCS delivers
        // them together, guaranteeing remote CrossRankSync never sees the
        // flag before the GVA.
        zbal::ZBAL_PROF_START(epZbalContext_.comm, ZBAL_PROF_DFC_PUBLISH_META);
        PublishMetaSlice(params);
        zbal::ZBAL_PROF_STOP(epZbalContext_.comm, ZBAL_PROF_DFC_PUBLISH_META);

        // Read all ranks' metadata from own state window (published by remote ranks).
        // No SyncAll here: per-rank flag spin-wait in CrossRankSync handles
        // cross-NPU ordering; PipeBarrier at end of PublishMetaSlice ensures
        // local MTE3 writes are dispatched.  Removing saves ~1-2us.
        zbal::ZBAL_PROF_START(epZbalContext_.comm, ZBAL_PROF_DFC_CROSS_RANK_SYNC);
        CrossRankSyncAndlocalTokenPerExpertAllGatherAndGetSumPreRankV2(params);

        // Compute remote combine workspace GVAs from cached moe GVAs.
        // remoteMoeGva_[] is fully populated for all ranks by CrossRankSync
        // (see the GVA fill loop near its SyncAll).  No need to re-read
        // state-window slots.
        // ptrCombineOutput = ptrMoeExpandedX + aligned(moeExpandedX) + aligned(moePerTokenScale)
        {
            uint64_t alignedMoe = ((static_cast<uint64_t>(params.maxOutputSize) *
                (static_cast<uint64_t>(params.problemShape.k()) + ALIGN_512) + 511) & ~511ULL);
            uint64_t alignedScale = ((static_cast<uint64_t>(params.maxOutputSize) *
                sizeof(float) + 511) & ~511ULL);
            uint64_t combOff = alignedMoe + alignedScale;
            for (int32_t r = 0; r < params.EP; r++) {
                remoteCombineGva_[r] = remoteMoeGva_[r] + combOff;
            }
        }

        if (coreIdx == 0) {
            GetCumsumForMMAIV(tokenPerExpert, cumsumMM, params.expertPerRank, params.rank, params.EP, params);
        }

        // Per-rank source-offset accumulator, follows sgl-kernel (original)
        // linear accumulation pattern.  Each core handles one dstEpIdx;
        // prevSum tracks the cumulative offset across expert groups for that
        // single rank, avoiding both UB preload and per-group GM table lookups.
        int32_t prevSum = 0;
        if (coreIdx < params.EP) {
            prevSum = preSumBeforeRank(coreIdx * params.expertPerRank);
        }

        AscendC::SyncAll<true>();
        zbal::ZBAL_PROF_STOP(epZbalContext_.comm, ZBAL_PROF_DFC_CROSS_RANK_SYNC);

        uint16_t syncgmm1Idx = 0;
        zbal::ZBAL_PROF_START(epZbalContext_.comm, ZBAL_PROF_DFC_DISPATCH);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(syncgmm1Idx / CROSS_CORE_FLAG_MAX_SET_COUNT);
        syncgmm1Idx++;

        uint32_t prevGroupSum1 = 0, dequantSum1 = 0, dequantSum2 = 0;
        uint32_t dequantSum = 0;
        // dbgRemoteGmOffsetA/Peer removed — disabled WBverify

        icache_preload(8);
        for (int32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentM = cumsumMM((params.EP - 1) * params.expertPerRank + groupIdx);
            for (int32_t dstEpIdx = coreIdx; dstEpIdx < params.EP; dstEpIdx += coreNum) {
                uint32_t rowStart =
                    (dstEpIdx == 0 ? 0 : cumsumMM((dstEpIdx - 1) * params.expertPerRank + groupIdx)) + prevGroupSum1;
                if (rowStart < params.maxOutputSize) {
                    uint32_t rows = tokenPerExpert(tokenPerExpertLayout(dstEpIdx, params.rank, groupIdx));
                    if (rowStart + rows > params.maxOutputSize) {
                        rows = params.maxOutputSize - rowStart;
                    }
                    // Linear accumulation of source offset per rank (original
                    // sgl-kernel pattern).  Each core handles one dstEpIdx;
                    // rowSrc advances by rows each group, no table lookup needed.
                    uint32_t rowSrc = prevSum;
                    prevSum += rows;
                    // Read from the source rank's moe workspace via published GVA
                    // (for dstEpIdx == rank this is the local ptrMoeExpandedX),
                    // using the original deep-ep per-token MTE2 read path.
                    uint64_t otherGva = remoteMoeGva_[dstEpIdx];
                    AscendC::GlobalTensor<ElementA> gmRemoteA;
                    gmRemoteA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(otherGva));
                    MatrixCoord offsetA{rowStart, 0};
                    int64_t gmOffsetA = params.layoutA.GetOffset(offsetA);
                    int64_t gmOffsetPeer =
                        static_cast<int64_t>(rowSrc) * (params.problemShape.k() + ALIGN_512);
                    CopyGMToGMPerToken(gmA[gmOffsetA], gmPerTokenScale1[rowStart], gmRemoteA[gmOffsetPeer], rows,
                                       params.problemShape.k());
                }
            }
            AscendC::SyncAll<true>();
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(syncgmm1Idx / CROSS_CORE_FLAG_MAX_SET_COUNT);
            syncgmm1Idx++;

            prevGroupSum1 += currentM;

            // Token count and truncation logic for the first SwiGLU operation
            if (groupIdx + 1 <= params.epilogueGranularity) {
                if (dequantSum1 + currentM <= params.maxOutputSize) {
                    dequantSum1 += currentM;
                } else if (dequantSum1 < params.maxOutputSize) {
                    dequantSum1 = params.maxOutputSize;
                }
            }

            // Token count and truncation logic for the second SwiGLU operation
            if (groupIdx + 1 > params.epilogueGranularity && dequantSum1 < params.maxOutputSize) {
                if (dequantSum1 + dequantSum2 + currentM <= params.maxOutputSize) {
                    dequantSum2 += currentM;
                } else if (dequantSum1 + dequantSum2 < params.maxOutputSize) {
                    dequantSum2 += params.maxOutputSize - dequantSum1 - dequantSum2;
                }
            }
        }

        // Copy expert token counts to output (core 0 only).  Moved here from
        // before CrossCoreSetFlag to avoid delaying AIC GMM1 start.
        {
            AscendC::GlobalTensor<int32_t> ExpertTokenNums;
            ExpertTokenNums.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrExpertTokenNums));
            if (coreIdx == 0) {
                CopyGMToGM(ExpertTokenNums, cumsumMM[(params.EP - 1) * params.expertPerRank], params.expertPerRank,
                           params.ubMoveNum);
            }
        }
        zbal::ZBAL_PROF_STOP(epZbalContext_.comm, ZBAL_PROF_DFC_DISPATCH);

        uint32_t n2 = params.problemShape.k();

        typename BlockEpilogue2::Params epilogueParams{
            static_cast<int32_t>(params.EP),
            static_cast<int32_t>(params.expertPerRank),
            static_cast<int32_t>(params.rank),
            reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrTokenPerExpert),
            params.layoutD2,
            static_cast<int32_t>(n2),
            static_cast<int32_t>(L1TileShape::N),
            // Remote combine workspace GVAs (per-core local cache, no GM)
            remoteCombineGva_};

        uint32_t n = params.problemShape.n();
        BlockEpilogue2 blockEpilogue2(resource, epilogueParams);
        BlockEpilogue1 blockEpilogue1(resource, n);

        // Synchronous wait: SwiGLU waits for GMM1 [1]
        zbal::ZBAL_PROF_START(epZbalContext_.comm, ZBAL_PROF_DFC_SWIGLU);
        AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGC2V);
        AscendC::SyncAll<true>();
        if (dequantSum1 > 0) {
            uint32_t rowStartThisCore = 0;
            MatrixCoord offsetC{0U, 0};
            MatrixCoord shapeC{dequantSum1, params.problemShape.n()};
            LayoutC layoutC{dequantSum1, params.problemShape.n()};
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);
            int64_t gmOffsetD = params.layoutD1.GetOffset(offsetC);
            blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStartThisCore], gmPermutedToken[gmOffsetD],
                           gmPerTokenScale2[rowStartThisCore], params.epilogueCoreNum);
        }
        AscendC::SyncAll<true>();
        // Synchronization signal: SwiGLU notifies GMM2 [1]
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C);

        if ((params.epilogueGranularity < params.expertPerRank && params.epilogueGranularity > 0)) {
            // Synchronous wait: SwiGLU waits for GMM1 [2]
            AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGC2V);
            AscendC::SyncAll<true>();
            if (dequantSum2 > 0) {
                uint32_t rowStartThisCore = dequantSum1;
                MatrixCoord offsetC{rowStartThisCore, 0};
                uint32_t dequantLen = dequantSum2;
                MatrixCoord shapeC{dequantLen, params.problemShape.n()};
                LayoutC layoutC{dequantLen, params.problemShape.n()};
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);
                int64_t gmOffsetD = params.layoutD1.GetOffset(offsetC);
                blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStartThisCore], gmPermutedToken[gmOffsetD],
                               gmPerTokenScale2[rowStartThisCore], coreNum);
            }
            AscendC::SyncAll<true>();
            // Synchronization signal: SwiGLU notifies GMM2 [2]
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C);
        }

        blockEpilogue1.Finalize();
        zbal::ZBAL_PROF_STOP(epZbalContext_.comm, ZBAL_PROF_DFC_SWIGLU);

        zbal::ZBAL_PROF_START(epZbalContext_.comm, ZBAL_PROF_DFC_COMBINE);
        CombineSetFlag();

        // combineGVA_[] was already computed from remoteMoeGva_[] + fixed offset
        // after CrossRankSync.  No publish/load round-trip needed.
        CombineV2(params, blockEpilogue2);

        // SyncAll: ensure all local cores finished CombineV2 before core 0
        // publishes done flag.  No PipeBarrier — CombineV2 Finalize drains MTE3.
        AscendC::SyncAll<true>();
        zbal::ZBAL_PROF_STOP(epZbalContext_.comm, ZBAL_PROF_DFC_COMBINE);

        constexpr uint64_t combineDoneFlagOffset = DFC_STATE_COMBINE_DONE_OFFSET;
        zbal::ZBAL_PROF_START(epZbalContext_.comm, ZBAL_PROF_DFC_COMBINE_DONE);

        // Writer (subblock 0, 24 cores): all write our flag to local state window.
        if (get_subblockid() == 0) {
            __gm__ uint32_t *doneFlagAddr = reinterpret_cast<__gm__ uint32_t *>(
                GetZbalStateAddr(&epZbalContext_, params.rank, combineDoneFlagOffset));
            ZbalStateFlagSet(doneFlagAddr, crossRankFlagValue_);
        }

        // Reader (subblock 1): VECIN poll remote state windows.
        if (get_subblockid() != 0) {
            constexpr uint32_t kUbTop = 192 * 1024;
            constexpr uint32_t vBuf = kUbTop - 32;
            for (int32_t dstEpIdx = 0; dstEpIdx < params.EP; ++dstEpIdx) {
                if (dstEpIdx == params.rank) continue;
                __gm__ int32_t *remoteDoneAddr = reinterpret_cast<__gm__ int32_t *>(
                    GetZbalStateAddr(&epZbalContext_, dstEpIdx, combineDoneFlagOffset));
                do {
                    AscendC::LocalTensor<int32_t> vecUb(
                        AscendC::TPosition::VECIN, vBuf, 8);
                    AscendC::GlobalTensor<int32_t> flagGm;
                    flagGm.SetGlobalBuffer(remoteDoneAddr);
                    AscendC::DataCopy(vecUb, flagGm, 8);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
                    if (static_cast<uint32_t>(vecUb(0)) == crossRankFlagValue_) break;
                    SPIN_WAIT_CYCLES();
                } while (true);
            }
            // Drain all pipelines before reading combine data via unpermute.
            AscendC::PipeBarrier<PIPE_ALL>();

            MoeTokenUnpermuteTilingData tilingData;
            MoeTokenUnpermuteTiling(params.problemShape.m() * params.topK, n2, params.topK, tilingData, coreNum / 2);
            KernelMoeTokenUnpermute<ElementD2, int32_t, float, true> kernelMoeTokenUnpermuteOp;
            kernelMoeTokenUnpermuteOp.Init(
                workspaceInfo.ptrCombineOutput,
                workspaceInfo.expandedRowIdx, params.probs, reinterpret_cast<GM_ADDR>(params.ptrOutput), &tilingData);
            kernelMoeTokenUnpermuteOp.Process();
        }

        zbal::ZBAL_PROF_STOP(epZbalContext_.comm, ZBAL_PROF_DFC_COMBINE_DONE);
        zbal::ZBAL_PROF_STOP(epZbalContext_.comm, ZBAL_PROF_DFC_KERNEL_ALL);

    }

    CATLASS_DEVICE
    void CombineV2(Params const &params, BlockEpilogue2 &blockEpilogue)
    {
        BlockScheduler blockScheduler;
        int32_t syncLoopIdx = 0;
        uint32_t startCoreIdx = 0;
        uint32_t aicCoreNum = coreNum / 2;
        uint32_t aicCoreIdx = get_block_idx();
        uint32_t aivSubCoreIdx = get_subblockid();
        uint32_t preSrcExpertSum = 0;
        uint32_t n2 = params.problemShape.k();
        uint32_t k2 = params.problemShape.n() / 2;
        icache_preload(8);
        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentExpertM = cumsumMM((params.EP - 1) * params.expertPerRank + groupIdx);
            if (preSrcExpertSum >= params.maxOutputSize) {
                currentExpertM = 0;
            } else if (preSrcExpertSum + currentExpertM > params.maxOutputSize) {
                currentExpertM = params.maxOutputSize - preSrcExpertSum;
            }
            GemmCoord inGroupProblemShape{currentExpertM, n2, k2};  // M N K
            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();
            uint32_t startLoopIdx =
                ((aicCoreIdx < startCoreIdx) ? (aicCoreIdx + aicCoreNum) : aicCoreIdx) - startCoreIdx;

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aicCoreNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
                int32_t m0 = 16;
                //  Block count, the shape of each block is (m0, actualBlockShape.n())
                int32_t m_rows = (actualBlockShape.m() + m0 - 1) / m0;
                int32_t aiv_m_rows = m_rows / 2;
                if (aivSubCoreIdx == 1 && aiv_m_rows * 2 < m_rows) {
                    aiv_m_rows += 1;
                }
                uint32_t m_offset = blockCoord.m() * L1TileShape::M;  // blockOffset
                if (aivSubCoreIdx == 1) {
                    m_offset += (m_rows / 2) * m0;
                }

                for (; syncLoopIdx <= groupIdx; syncLoopIdx++) {
                    int32_t flag_id = syncLoopIdx / CROSS_CORE_FLAG_MAX_SET_COUNT;
                    AscendC::CrossCoreWaitFlag<0x2>(flag_id);
                }

                for (int32_t cur_row = 0; cur_row < aiv_m_rows; cur_row++) {
                    GemmCoord realTileCoord{m_offset, blockCoord.n() * L1TileShape::N, 1};
                    uint32_t actualm = m0;
                    if (aivSubCoreIdx == 1 && cur_row == aiv_m_rows - 1) {
                        actualm = actualBlockShape.m() - (m_rows / 2) * m0 - cur_row * m0;
                    }
                    GemmCoord realTileShape{actualm, actualBlockShape.n(), 1};
                    blockEpilogue(gmC2, gmPerTokenScale2, realTileCoord, realTileShape, groupIdx, preSrcExpertSum,
                                  preSumBeforeRank);
                    m_offset += m0;
                }
            }
            preSrcExpertSum += currentExpertM;
            startCoreIdx = (startCoreIdx + coreLoops) % aicCoreNum;
        }
        blockEpilogue.Finalize();
    }

private:
    struct WorkspaceInfo {
        GM_ADDR ptrA;
        GM_ADDR ptrPerTokenScale;
        GM_ADDR ptrcumsumMM;
        GM_ADDR ptrC;
        GM_ADDR ptrC2;
        GM_ADDR ptrPermutedToken;
        GM_ADDR ptrPerTokenScale2;
        GM_ADDR expandedRowIdx;
        GM_ADDR ptrTokenPerExpert;
        GM_ADDR ptrSumBeforeRank;
        GM_ADDR ptrMoeExpandedX;
        GM_ADDR ptrMoePerTokenScale;
        GM_ADDR ptrCombineOutput;
        __gm__ float *ptrSoftFlagBase;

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
                int64_t sz = AlignUp(params.problemShape.m(), 256) * params.topK
                           * static_cast<int64_t>(sizeof(int32_t));
                workspaceOffset += (sz + 511) & ~511;
            }
            ptrcumsumMM = params.ptrWorkspace + workspaceOffset;

            {
                int64_t sz = static_cast<int64_t>(params.EP * params.EP * params.expertPerRank) * sizeof(int32_t);
                workspaceOffset += (sz + 511) & ~511;
            }

            // tokenPerExpert must come before perTokenScale to match the host
            // CalcDispatchFFNCombineWorkspaceSize layout (cumsumMM2→tokenPerExpert→perTokenScale1).
            ptrTokenPerExpert = params.ptrWorkspace + workspaceOffset;
            {
                uint32_t numPerCoreWs = AlignUp(params.EP * params.expertPerRank, 128);
                int64_t sz = static_cast<int64_t>(params.EP * numPerCoreWs) * sizeof(int32_t);
                workspaceOffset += (sz + 511) & ~511;
            }

            ptrPerTokenScale = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * sizeof(ElementPerTokenScale);
                workspaceOffset += (sz + 511) & ~511;
            }
            ptrPerTokenScale2 = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * sizeof(ElementPerTokenScale);
                workspaceOffset += (sz + 511) & ~511;
            }

            ptrC = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * params.problemShape.n() * sizeof(ElementC);
                workspaceOffset += (sz + 511) & ~511;
            }
            ptrC2 = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * n2 * sizeof(ElementC);
                workspaceOffset += (sz + 511) & ~511;
            }
            ptrA = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * params.problemShape.k() * sizeof(ElementA);
                workspaceOffset += (sz + 511) & ~511;
            }
            ptrPermutedToken = params.ptrWorkspace + workspaceOffset;
            {
                int64_t permutedStride = (static_cast<int64_t>(k2) + 511) & ~511LL;
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * permutedStride;
                workspaceOffset += (sz + 511) & ~511;
            }
            ptrSumBeforeRank = params.ptrWorkspace + workspaceOffset;

            {
                int64_t sz = static_cast<int64_t>(params.EP) * sizeof(int32_t) * FLAGSTRIDE;
                int64_t aligned = (sz + 511) & ~511;
                workspaceOffset += aligned;
            }

            // softFlagBase: buffer between sumBeforeRank and ptrMoeExpandedX.
            // Must match host CalcDispatchFFNCombineWorkspaceSize layout,
            // otherwise host dump reads (and any GMM push-sync logic) will use
            // incorrect offsets.  softFlagBase is placed contiguously after the
            // sumBeforeRank aligned region.
            ptrSoftFlagBase = reinterpret_cast<__gm__ float *>(params.ptrWorkspace + workspaceOffset);
            {
                int64_t sz = static_cast<int64_t>(params.EP + 1) * sizeof(int32_t) * FLAGSTRIDE;
                int64_t aligned = (sz + 511) & ~511;
                workspaceOffset += aligned;
            }

            // Moe local workspace: quantized tokens + per-token dynamic quant scales.
            // Replaces the old exchange-window based offsets (offsetA / offsetPeerPerTokenScale).
            ptrMoeExpandedX = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * (params.problemShape.k() + ALIGN_512);
                workspaceOffset += (sz + 511) & ~511;
            }

            ptrMoePerTokenScale = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * sizeof(float);
                workspaceOffset += (sz + 511) & ~511;
            }

            // Combine local workspace: dequantized output (replaces offsetD in exchange window).
            ptrCombineOutput = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * n2 * static_cast<int64_t>(sizeof(ElementD2));
                workspaceOffset += (sz + 511) & ~511;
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
            // Token counts at state window offset 16 (written by moe_init_routing_quant_v2).
            offsetPeerTokenPerExpert = DFC_STATE_TOKEN_COUNTS_OFFSET + DFC_STATE_FLAGSTRIDE;
        }
    };

    // Initialize the zbal communication context from the EP group metadata.
    // Must only be called on AIV cores — the zbal metadata at epMetaGM is
    // mapped for AIV cores and may cause MTE OOB faults on AIC cores.
    CATLASS_DEVICE void initZbalContext(GM_ADDR epMetaGM, const Params &params)
    {
        auto epComm = reinterpret_cast<__gm__ CommGroupInfo *>(epMetaGM);
        epZbalContext_.comm = epComm;
        epZbalContext_.dataWindowBase = reinterpret_cast<__gm__ uint8_t *>(epComm->myAddressExchangeGva);
        epZbalContext_.myRankId = epComm->myGroupRank;
        epZbalContext_.worldSize = epComm->groupSize;
        epZbalContext_.localDeviceMemSize = epComm->localDeviceMemSize;

        uint64_t totalMetaSize = epComm->sizeForExchangeAddress;
        // Follow fused_deep_moe EXEC_FLAG_DEEP_FUSE: no data window, entire exchange
        // space is state window (used only for metadata exchange).
        epZbalContext_.dataWindowSize = 0;
        epZbalContext_.stateWindowBase = epZbalContext_.dataWindowBase;
        epZbalContext_.stateWindowSize = totalMetaSize;

        // Pre-compute adjusted bases so GetZbalDataAddr/GetZbalStateAddr
        // skip the redundant peerGroupRank2WorldRank[curPe] GM read.
        ZbalContextCommitAddrs(&epZbalContext_);

        // Set up peermem layout now that we know the window size.
        peermemInfo = PeermemInfo(params, epZbalContext_);
        // tokenPerExpert uses workspace buffer for combined cross-rank layout.
        tokenPerExpert.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrTokenPerExpert));
        tokenPerExpertLayout = Layout3D(AlignUp(params.EP * params.expertPerRank, ALIGN_128), params.expertPerRank);

        // Per-rank metadata slot size for GVA publish/read.
        // Layout: [totalExperts counts][flag][GVA_lo][GVA_hi][pad to 32B]
        uint32_t totalExperts = params.EP * params.expertPerRank;
        // Slot layout: [GVA_lo][GVA_hi][flag][padding].  Token counts are
        // exchanged directly via the zbal exchange window, not via the slot.
        metaSlotSize_ = AlignUp(3 * sizeof(uint32_t), 32);

    }

    Arch::Resource<ArchTag> resource;

    uint32_t coreIdx;
    uint32_t coreNum;
    uint32_t crossRankFlagValue_{1};

    WorkspaceInfo workspaceInfo;
    PeermemInfo peermemInfo;

    AscendC::GlobalTensor<ElementA> gmA;
    AscendC::GlobalTensor<ElementC> gmC;

    AscendC::GlobalTensor<ElementD1> gmPermutedToken;
    AscendC::GlobalTensor<ElementC> gmC2;

    AscendC::GlobalTensor<ElementPerTokenScale> gmPerTokenScale1;
    AscendC::GlobalTensor<ElementPerTokenScale> gmPerTokenScale2;

    AscendC::GlobalTensor<int32_t> tokenPerExpert;
    AscendC::GlobalTensor<int32_t> cumsumMM;
    AscendC::GlobalTensor<int32_t> preSumBeforeRank;
    Layout3D tokenPerExpertLayout;
    ZbalCommContext epZbalContext_;
    uint64_t remoteMoeGva_[16];       // Remote rank moe workspace GVAs (EP <= 16)
    uint64_t remoteCombineGva_[16];  // Per-core cache of remote combine workspace GVAs
    uint32_t metaSlotSize_{0};   // Per-rank metadata slot size (bytes)
};

}  // namespace Catlass::Gemm::Kernel

#endif  // DISPATCH_FFN_COMBINE_KERNEL_HPP
