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

#include "zbal_catlass_compat.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/detail/callback.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "dispatch_ffn_combine_kernel/utils/dispatch_policy_custom.hpp"
#if !defined(CATLASS_ARCH) || CATLASS_ARCH != 3510
#include "dispatch_ffn_combine_kernel/utils/block_mmad_preload_async_fixpipe_quant.hpp"
#endif
#include "dispatch_ffn_combine_kernel/utils/copy_gm_to_l1_custom.hpp"
#include "dispatch_ffn_combine_kernel/utils/block_epilogue_pertoken_row.hpp"
#include "dispatch_ffn_combine_kernel/utils/block_epilogue_pertoken_v2.hpp"
#include "dispatch_ffn_combine_kernel/utils/block_epilogue_pertoken_swiglu.hpp"
#include "zbal_kernel_dispatch_ffn_combine_comm.h"
#include "zbal_kernel_trace.h"
#include "dispatch_ffn_combine_kernel/utils/const_args.hpp"
#include "dispatch_ffn_combine_kernel/utils/layout3d.hpp"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant_v2/moe_init_routing_quant_v2_tiling_data.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant_v2/moe_init_routing_quant_v2.cpp"
// Scenario policies must come after the moe pipeline include above:
// PrefillDispatchStage::Run calls moe_init_routing_quant_v2 through
// definition-context name lookup, so the declaration has to precede it.
#include "policy/scenario_policy.hpp"
#include "policy/prefill_policy.hpp"
#include "policy/decode_policy.hpp"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant_v2/moe_v2_fullload_dynamic_quant.h"
#include "dispatch_ffn_combine_kernel/unpermute/moe_token_unpermute.h"
#include "dispatch_ffn_combine_kernel/utils/get_tensor_addr.hpp"


using namespace AscendC;

namespace Catlass::Gemm::Kernel {

using namespace ZbalCam;

constexpr uint16_t SYNCFLAGC2V = 9;
constexpr uint16_t SYNCFLAGV2C = 10;

// Upper bound on the m extent of a single Mmad call.  In the
// MmadAtlasA2PreloadAsyncFixpipe path the whole output tile corrupts once m
// crosses one L0A/L0C m-fractal (16 rows on AtlasA2): uniform-routing
// precision runs showed m=16 per expert fully clean and m=17 corrupting every
// 16-row fractal including the first.  Splitting each expert's GEMM into
// <=16-row chunks keeps every Mmad on the verified single-fractal path.
constexpr uint32_t MMAD_SAFE_M = 16;

__aicore__ inline void SPIN_WAIT_CYCLES()
{
    constexpr int64_t SLEEP_CYCLE = 25;
    int64_t st = AscendC::GetSystemCycle();
    while (AscendC::GetSystemCycle() - st < SLEEP_CYCLE) { ; }
}

template <class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_,
          class BlockEpilogue2_, class BlockMmad2_ = BlockMmad_,
          class ScenarioPolicy_ = ZbalCam::PrefillPolicy>
class DispatchFFNCombineKernel
{
public:
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
    // Under 3510 the legacy BlockMmad template is not instantiable; the fp8
    // TUs pass the official OffBlock wrapper as BlockMmad_ and derive the
    // A/C layout types directly (they never touch the 2201 tile-copy tree).
    using BlockMmad = BlockMmad_;
    using ArchTag = Arch::AtlasA2;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad_::ElementA::Element;
    using LayoutA = Catlass::layout::RowMajor;
    using ElementB = typename BlockMmad_::ElementB::Element;
    using LayoutB = Catlass::layout::zN;  // fp8 TUs pass zN (Nz_ template param)
    using ElementC = typename BlockMmad_::ElementC::Element;
    using LayoutC = Catlass::layout::RowMajor;
    using ElementAccumulator = float;
#else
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
#endif
    using ElementScale = uint64_t;
    using LayoutScale = typename layout::VectorLayout;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = typename layout::VectorLayout;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue1 = BlockEpilogue1_;
    using BlockEpilogue2 = BlockEpilogue2_;
    // GMM2 always runs the int8 requantized path (SwiGLU output stays int8 even
    // when GMM1 is MX fp8); the fp8 TU passes a second int8 BlockMmad type here.
    using BlockMmad2 = BlockMmad2_;
    using ElementD1 = typename BlockEpilogue1::ElementD;
    using LayoutD1 = typename BlockEpilogue1::LayoutD;
    using ElementD2 = typename BlockEpilogue2::ElementD;
    using LayoutD2 = typename BlockEpilogue2::LayoutD;
    // Scenario traits (policy/scenario_policy.hpp): compile-time selection of
    // dispatch stage / count protocol / weight source. No runtime mode flag.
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
        GM_ADDR epMetaGM;  // raw pointer, dereferenced only by AIV cores
        __gm__ uint64_t *profBuf = nullptr;  // ZBAL_PROF ring base (AIC-safe, injected via tiling)
        uint64_t profTracePerCore = 0;       // ring capacity per core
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
        // Phase fence between the two CrossCore flag channels sharing the 0x2
        // tag/id space (GMM1 dispatch flags vs GMM2 catch-up): without it a fast
        // core.s catch-up set releases a straggler.s Gmm1WaitGroups wait early
        // (stale-A rows) or starves the combine wait. A5 (3510) only: on 910B the
        // rendezvous itself full-spins, and A3 never showed this collision.
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
        AscendC::SyncAll<true>();
#endif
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
        workspaceInfo = WorkspaceInfo(params);
        cumsumMM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrcumsumMM));
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(workspaceInfo.ptrA));
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrC));
        gmPermutedToken.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD1 *>(workspaceInfo.ptrPermutedToken));
        gmC2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(workspaceInfo.ptrC2));
        gmPerTokenScale1.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementPerTokenScale *>(workspaceInfo.ptrPerTokenScale));
        gmXScale8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrMoeXScale8));
        gmPerTokenScale2.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementPerTokenScale *>(workspaceInfo.ptrPerTokenScale2));
        gmXScale2.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrXScale2));
        preSumBeforeRank.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrSumBeforeRank));
    }

    // Row base (elements) of a gmPermutedToken row.  MX fp8 rows are 512B-padded:
    // Gmm2OfficialMx reads its A rows at (k2+511)&~511 stride and the host ws
    // layout reserves that much per row.  The int8 requant keeps the plain k2
    // stride of layoutD1 (RowMajor GetOffset of coord (row, 0) = row * k2).
    CATLASS_DEVICE int64_t PermutedTokenRowOffset(Params const &params, uint32_t row) const
    {
        constexpr bool kMxRequant = Gemm::Tile::IsMxFp8Payload<ElementD1>::value;
        const uint32_t k2 = static_cast<uint32_t>(params.problemShape.n()) / 2;
        if constexpr (kMxRequant) {
            return static_cast<int64_t>(row) * ((k2 + 511u) & ~511u);
        } else {
            return static_cast<int64_t>(row) * k2;
        }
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

    // MXFP8 variant of CopyGMToGMPerToken (plan §3.4): source rows keep the moe layout
    // (h fp8 bytes + e8m0 at Ceil(h,256)*256, stride h+512 — identical to the int8 rows);
    // payload lands densely in gmA (h bytes per row, 1B/elem, GEMM A operand), the e8m0
    // row tail lands in gmXScale8 [maxOutputSize, h/32]. Not yet wired at the dispatch call
    // site — staged increment; the int8 path above stays untouched.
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

    // Prof ring lane of this core under the block-major triple layout:
    //   lane 3b+0 = AIC b, 3b+1 = AIV block b subblock 0, 3b+2 = subblock 1.
    // Each AIC sits next to its two AIVs, and every core owns an exclusive ring
    // (no subblock sharing, no AIC/AIV overlap).  Derived from core indices only,
    // never from aivNum, so host/device core-count mismatches cannot alias lanes.
    CATLASS_DEVICE uint32_t ProfLane() const
    {
        if ASCEND_IS_AIC {
            return 3 * coreIdx;
        }
        return 3 * get_block_idx() + 1 + get_subblockid();
    }

    // Consumes flags up to targetGroup inclusive; no-op when already synced.
    CATLASS_DEVICE void Gmm1WaitGroups(Params const &params, uint32_t targetGroup, uint16_t &syncgmmIdx,
                                       uint32_t &syncGroupIdx)
    {
        if (syncGroupIdx > targetGroup) {
            return;
        }
        for (; syncGroupIdx <= targetGroup; syncGroupIdx++) {
            AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
            syncgmmIdx++;
        }
    }

    CATLASS_DEVICE void Gmm2WaitSwiglu(Params const &params)
    {
        AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C);
    }

    // No-op when the group's flags are already consumed.
    CATLASS_DEVICE void Combine2WaitGroup(Params const &params, uint32_t targetGroup, int32_t &syncLoopIdx)
    {
        if (syncLoopIdx > static_cast<int32_t>(targetGroup)) {
            return;
        }
        for (; syncLoopIdx <= static_cast<int32_t>(targetGroup); syncLoopIdx++) {
            int32_t flag_id = static_cast<int32_t>(ZBAL_CATCHUP_ID_BASE(params.expertPerRank)) +
                              syncLoopIdx / CROSS_CORE_FLAG_MAX_SET_COUNT;
            AscendC::CrossCoreWaitFlag<0x2>(flag_id);
        }
    }

    CATLASS_DEVICE void SwigluWaitGmm1(Params const &params)
    {
        AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGC2V);
    }

#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
    // Official-path GEMM1 for the MX fp8 TUs: the whole staging -> fused load
    // -> Mmad -> fixpipe chain is delegated to the catlass BlockMmadTla
    // components that example53 verified on this hardware (and on our own
    // dumped inputs). Only the expert-group loop, AIV handshake and C2V
    // notification protocol stay ours. The legacy path below serves the int8
    // TUs unchanged.
    CATLASS_DEVICE
    void Gmm1OfficialMx(Params const &params, uint32_t coreIdx, uint32_t coreNum, uint16_t &syncgmmIdx,
                        uint32_t &syncGroupIdx)
    {
        using OffArch = Arch::Ascend950;
        // The mad_mx payload decode format tracks the TU element type:
        // GetL0Element<OffElem, true> routes fp8_e4m3fn_t/fp8_e5m2_t to
        // mx_fp8_e4m3/e5m2_t, which selects the hardware decode. Hardcoding
        // e4m3 made the e5m2 TU decode e5m2-encoded A/B bytes as e4m3 -
        // near-zero garbage gmC with fully live inputs (python quantizes both
        // the moe A and the w1/w2 B payloads by the TU's fmt).
        using OffElem = ElementA;
        using OffScale = float8_e8m0_t;
        using OffC = half;  // gmC region is fp16: the AIV epilogues decode it via the kernel-level CType
                            // (hardcoded float16_t), NOT the TU's CType_ - bf16 bytes read as fp16 = garbage
        using TagA = Catlass::layout::RowMajor;
        using TagB = Catlass::layout::ColumnMajor;
        using TagC = Catlass::layout::RowMajor;
        const uint32_t nTotal = params.problemShape.n();
        const uint32_t kTotal = params.problemShape.k();
        const uint32_t kb = (kTotal + 31) / 32;
        const uint32_t kbRow = (kb + 31) & ~31u;  // python pads each scale row to 32B
        // Hand-rolled equivalents of MakeMxScaleLayout (its 3510 section is
        // unreachable here: tla/layout.hpp latched its include guard while
        // CATLASS_ARCH was still the native 2201). Formulas copied verbatim
        // from the official RowMajor-!isB / ColumnMajor-isB branches:
        //   A: shape (rows, (2, kb/2)), stride (RoundUp(kb,2), (1, 2))
        //   B: shape ((2, kb/2), cols), stride ((1, 2), RoundUp(kb,2))
        auto layoutScaleA = tla::MakeLayout(
            tla::MakeShape(static_cast<uint32_t>(1), tla::MakeShape(Int<2>{}, (kb + 1) / 2)),
            tla::MakeStride((kb + 1) / 2 * 2, tla::MakeStride(Int<1>{}, Int<2>{})),
            tla::MakeShape(static_cast<uint32_t>(1), kb));
        auto layoutScaleB = tla::MakeLayout(
            tla::MakeShape(tla::MakeShape(Int<2>{}, (kb + 1) / 2), nTotal),
            tla::MakeStride(tla::MakeStride(Int<1>{}, Int<2>{}), (kb + 1) / 2 * 2),
            tla::MakeShape(kb, nTotal));
        using TileCopyT = Gemm::Tile::PackedMxTileCopyTla<
            OffArch, OffElem, TagA, OffElem, TagB, OffScale, decltype(layoutScaleA), OffScale,
            decltype(layoutScaleB), OffC, TagC, uint8_t>;
        using OffDispatch = Gemm::MmadMx<OffArch, true, 16>;
        using OffL1 = tla::Shape<Int<256>, Int<256>, Int<256>>;
        using OffL0 = tla::Shape<Int<256>, Int<256>, Int<128>>;
        using OffBlock =
            Catlass::Gemm::Block::BlockMmadTla<OffDispatch, OffL1, OffL0, OffElem, OffElem, OffC, uint8_t, TileCopyT>;

        // Every Arch::Resource carves A1/A2/B2/CO1 buffers off the same
        // per-core global TPipe, so per-function constructions would multiply
        // the queue allocations. Reuse the kernel-entry member: the AtlasA2 and
        // Ascend950 resource layouts are identical and its reservations cover
        // the official block.s needs.
        Arch::Resource<OffArch> &offResource = reinterpret_cast<Arch::Resource<OffArch> &>(resource);
        OffBlock offBlock(offResource);

        int64_t gmGroupOffsetC = 0;
        int64_t preCurrentmSum = 0;
        BlockScheduler blockScheduler1;
        uint32_t startCoreIdx1 = 0;
        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentM = cumsumMM((params.EP - 1) * params.expertPerRank + groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM >= params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }
            Gmm1WaitGroups(params, groupIdx, syncgmmIdx, syncGroupIdx);

            // Per-expert w1 payload ([k,n] ND slab, listLen==1 packing) and
            // e8m0 scale ([n,kbRowB] rows; the python packer pads kb to the
            // L1 k-tile capacity 8B per 256 k, so the column stride is
            // kbRowB, not the RoundUp(kb,2) MakeMxScaleLayout assumes).
            int64_t perExpertB = static_cast<int64_t>(kTotal) * nTotal;
            uint32_t kbRowB = ((kTotal + 255) / 256) * 8;
            int64_t perExpertScaleB = static_cast<int64_t>(nTotal) * kbRowB;
            AscendC::GlobalTensor<OffElem> ogmB;
            ogmB.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(params.ptrB1) +
                                 static_cast<int64_t>(groupIdx) * perExpertB);
            AscendC::GlobalTensor<OffScale> ogmScaleB;
            ogmScaleB.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(params.ptrScale1) +
                                      static_cast<int64_t>(groupIdx) * perExpertScaleB);
            if (currentM <= L1TileShape::M) {
                ogmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                ogmScaleB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            auto tB =
                tla::MakeTensor(ogmB, tla::MakeLayout<OffElem, TagB>(kTotal, nTotal), Arch::PositionGM{});
            auto tScaleB = tla::MakeTensor(
                ogmScaleB,
                tla::MakeLayout(tla::MakeShape(tla::MakeShape(Int<2>{}, (kbRowB + 1) / 2), nTotal),
                                tla::MakeStride(tla::MakeStride(Int<1>{}, Int<2>{}), kbRowB),
                                tla::MakeShape(kb, nTotal)),
                Arch::PositionGM{});

            AscendC::GlobalTensor<OffElem> ogmA;
            // The A payload is the pull-written GATHERED A in the ptrA ws
            // region: CopyGMToGMPerTokenMx stores each row densely at
            // layoutA RowMajor(m,k) offset rowStart*K (payload split from the
            // e8m0 tail, which the pull writes into gmXScale8 at the same
            // gathered row).  NOT params.ptrA (that param carries xGM_ = the
            // raw bf16 input, whose bit31-set low word sign-wraps in the tile
            // path) and NOT ptrMoeExpandedX (that region holds only this
            // rank's OWN M*topK pairs in expert-major order; reading it at
            // gathered offsets scrambles every row and leaves rows >= M*topK
            // zero - the FP8CA misassignment signature: content bad 192/192
            // with eri/place/unperm all perfect and dead gmC rows exactly
            // [M*topK, m_total)).
            ogmA.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(workspaceInfo.ptrA) +
                                 static_cast<int64_t>(preCurrentmSum) * kTotal);
            AscendC::GlobalTensor<OffScale> ogmScaleA;
            ogmScaleA.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(workspaceInfo.ptrMoeXScale8) +
                                      static_cast<int64_t>(preCurrentmSum) * kbRow);
            AscendC::GlobalTensor<OffC> ogmC;
            ogmC.SetGlobalBuffer(reinterpret_cast<__gm__ OffC *>(workspaceInfo.ptrC) + gmGroupOffsetC);
            // Dense-K row stride mirrors the pull's dense gmA write (K is
            // 512-divisible in the supported shapes; the pull already relies
            // on that for its per-row copies).
            auto layA = tla::MakeLayout(tla::MakeShape(currentM, kTotal),
                                        tla::MakeStride(kTotal, Int<1>{}));
            auto layScaleA = tla::MakeLayout(
                tla::MakeShape(currentM, tla::MakeShape(Int<2>{}, (kb + 1) / 2)),
                tla::MakeStride((kb + 1) / 2 * 2, tla::MakeStride(Int<1>{}, Int<2>{})),
                tla::MakeShape(currentM, kb));
            auto layC = tla::MakeLayout<OffC, TagC>(currentM, nTotal);
            auto tA = tla::MakeTensor(ogmA, layA, Arch::PositionGM{});
            auto tScaleA = tla::MakeTensor(ogmScaleA, layScaleA, Arch::PositionGM{});
            auto tC = tla::MakeTensor(ogmC, layC, Arch::PositionGM{});

            // M/N tile scheduling: large token counts drive currentM far past
            // the L1 tile M (e.g. t=4096/k8 uniform -> ~512 rows/expert), and
            // the official block only takes one L1 tile per call - hand it the
            // same BlockScheduler partitioning Gmm2OfficialMx/legacy use. The
            // old N-only split handed currentM rows in one GetTile and faulted
            // with device error 507015/507035 above the single-tile range.
            blockScheduler1.Update(GemmCoord{currentM, nTotal, kTotal},
                                   MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler1.GetCoreLoops();
            uint32_t startLoopIdx =
                ((coreIdx < startCoreIdx1) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx1;
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = blockScheduler1.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler1.GetActualBlockShape(blockCoord);
                uint32_t mOff = blockCoord.m() * L1TileShape::M;
                uint32_t nOff = blockCoord.n() * L1TileShape::N;
                auto tbA = tla::GetTile(tA, tla::MakeCoord(mOff, 0), tla::MakeShape(actualBlockShape.m(), kTotal));
                auto tbB = tla::GetTile(tB, tla::MakeCoord(0, nOff), tla::MakeShape(kTotal, actualBlockShape.n()));
                auto tbScA = tla::GetTile(tScaleA, tla::MakeCoord(mOff, 0), tla::MakeShape(actualBlockShape.m(), kb));
                auto tbScB = tla::GetTile(tScaleB, tla::MakeCoord(0, nOff), tla::MakeShape(kb, actualBlockShape.n()));
                auto tbC = tla::GetTile(tC, tla::MakeCoord(mOff, nOff), tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));
                offBlock(tbA, tbB, tbC, GemmCoord{actualBlockShape.m(), actualBlockShape.n(), kTotal}, tbScA, tbScB);
            }
            startCoreIdx1 = (startCoreIdx1 + coreLoops) % coreNum;
            AscendC::PipeBarrier<PIPE_ALL>();

            if ((groupIdx + 1) == params.epilogueGranularity && (groupIdx < params.expertPerRank - 1)) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(SYNCFLAGC2V);
            }
            preCurrentmSum += currentM;
            gmGroupOffsetC += static_cast<int64_t>(currentM) * nTotal;
        }

        Gmm1WaitGroups(params, static_cast<uint32_t>(params.expertPerRank - 1), syncgmmIdx, syncGroupIdx);

        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(SYNCFLAGC2V);
    }

    // Official-path GEMM2: same components as Gmm1OfficialMx. A rows are the
    // SwiGLU requantized fp8 payload in gmPermutedToken (512B-aligned row
    // stride via a strided RowMajor layout) with gmXScale2 e8m0 rows
    // (32B-aligned stride); B is the per-expert ND [n2, k2] w2 slab with its
    // [n2, kbRow] scale. The C2V handshake replicates the legacy int8
    // schedule exactly: per group, each core that owns L1 tiles fires the
    // BlockMmad2::Finalize catch-up set (flag base 0, ids g/15) from its last
    // tile — Combine2WaitGroup consumes one round per group off the same
    // BlockScheduler partitioning.
    CATLASS_DEVICE
    void Gmm2OfficialMx(Params const &params)
    {
        using OffArch = Arch::Ascend950;
        // Same TU-tracking element as Gmm1OfficialMx: the SwiGLU requant
        // encodes gmPermutedToken by the TU's fmt, so the e5m2 TU must decode
        // it as e5m2 here too (w2 B payloads likewise).
        using OffElem = ElementA;
        using OffScale = float8_e8m0_t;
        using OffC = half;  // same fp16 gmC2 contract: the combine epilogue reads gmC2 via the fp16 CType
        using TagA = Catlass::layout::RowMajor;
        using TagB = Catlass::layout::ColumnMajor;
        using TagC = Catlass::layout::RowMajor;
        const uint32_t nTotal = params.problemShape.k();      // GEMM2 N = hidden
        const uint32_t kTotal = params.problemShape.n() / 2;  // GEMM2 K = ffn/2
        const uint32_t kb = (kTotal + 31) / 32;
        const uint32_t permStride = (kTotal + 511) & ~511u;   // gmPermutedToken row stride
        const uint32_t kbRowA = (kb + 31) & ~31u;             // gmXScale2 row stride
        const uint32_t pairsB = (kb + 7) / 8 * 8;             // python pads B pairs to 4-pair tiles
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
        using TileCopyT = Gemm::Tile::PackedMxTileCopyTla<
            OffArch, OffElem, TagA, OffElem, TagB, OffScale, decltype(layoutScaleA), OffScale,
            decltype(layoutScaleB), OffC, TagC, uint8_t>;
        using OffDispatch = Gemm::MmadMx<OffArch, true, 16>;
        using OffL1 = tla::Shape<Int<256>, Int<256>, Int<256>>;
        using OffL0 = tla::Shape<Int<256>, Int<256>, Int<128>>;
        using OffBlock =
            Catlass::Gemm::Block::BlockMmadTla<OffDispatch, OffL1, OffL0, OffElem, OffElem, OffC, uint8_t, TileCopyT>;

        // Same resource reuse as Gmm1OfficialMx: no second/third allocation off
        // the per-core global TPipe - the kernel-entry legacy member is the
        // single resource for the whole AIC half (see Gmm1OfficialMx).
        Arch::Resource<OffArch> &offResource = reinterpret_cast<Arch::Resource<OffArch> &>(resource);
        OffBlock offBlock(offResource);

        // Per-expert w2 payload slab [k2,n2] + scale rows [n2,pairsB].
        int64_t perExpertB = static_cast<int64_t>(kTotal) * nTotal;
        int64_t perExpertScaleB = static_cast<int64_t>(nTotal) * pairsB;

        uint32_t lastDequantExpertNum = params.expertPerRank;
        if (params.epilogueGranularity < params.expertPerRank) {
            lastDequantExpertNum = params.expertPerRank - params.epilogueGranularity;
        }
        BlockScheduler blockScheduler;
        uint32_t startCoreIdx = 0;
        // Legacy BlockMmad2::Finalize catch-up counter (flag base 0).  Combine
        // waits one round per group on ids g/15; the participation rule is
        // "core owns >=1 L1 tile and this is its last tile", which matches
        // CombineV2's identical BlockScheduler partitioning.
        int32_t syncGroupIdx2 = 0;
        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetC = 0;
        int64_t preCurrentmSum = 0;
        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentM = cumsumMM((params.EP - 1) * params.expertPerRank + groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM > params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }
            if (params.expertPerRank > lastDequantExpertNum &&
                groupIdx + 1 == params.expertPerRank - lastDequantExpertNum) {
                Gmm2WaitSwiglu(params);
            }

            AscendC::GlobalTensor<OffElem> ogmA;
            ogmA.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(workspaceInfo.ptrPermutedToken) +
                                 gmGroupOffsetA);
            AscendC::GlobalTensor<OffScale> ogmScaleA;
            ogmScaleA.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(workspaceInfo.ptrXScale2) +
                                      (gmGroupOffsetA / permStride) * kbRowA);
            AscendC::GlobalTensor<OffElem> ogmB;
            ogmB.SetGlobalBuffer(reinterpret_cast<__gm__ OffElem *>(params.ptrB2) +
                                 static_cast<int64_t>(groupIdx) * perExpertB);
            AscendC::GlobalTensor<OffScale> ogmScaleB;
            ogmScaleB.SetGlobalBuffer(reinterpret_cast<__gm__ OffScale *>(params.ptrScale2) +
                                      static_cast<int64_t>(groupIdx) * perExpertScaleB);
            if (currentM <= L1TileShape::M) {
                ogmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                ogmScaleB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            AscendC::GlobalTensor<OffC> ogmC;
            ogmC.SetGlobalBuffer(reinterpret_cast<__gm__ OffC *>(workspaceInfo.ptrC2) + gmGroupOffsetC);
            // C must land in GM, not linger in this AIC's L2: the combine
            // reader is an AIV of a DIFFERENT block (cross-block reads go
            // through GM only), and the catch-up flag can arrive before an
            // L2-resident write reaches the coherence point - combine then
            // reads zero rows and the token silently loses this expert's
            // contribution.
            ogmC.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            auto layA = tla::MakeLayout(tla::MakeShape(currentM, kTotal),
                                        tla::MakeStride(permStride, Int<1>{}));
            auto tA = tla::MakeTensor(ogmA, layA, Arch::PositionGM{});
            auto tScaleA = tla::MakeTensor(ogmScaleA, mkScaleA(currentM), Arch::PositionGM{});
            auto tB =
                tla::MakeTensor(ogmB, tla::MakeLayout<OffElem, TagB>(kTotal, nTotal), Arch::PositionGM{});
            auto tScaleB = tla::MakeTensor(ogmScaleB, mkScaleB(), Arch::PositionGM{});
            auto tC = tla::MakeTensor(ogmC, tla::MakeLayout<OffC, TagC>(currentM, nTotal), Arch::PositionGM{});

            blockScheduler.Update(GemmCoord{currentM, nTotal, kTotal}, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();
            uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
            bool participated = startLoopIdx < coreLoops;
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
                uint32_t mOff = blockCoord.m() * L1TileShape::M;
                uint32_t nOff = blockCoord.n() * L1TileShape::N;
                auto tbA =
                    tla::GetTile(tA, tla::MakeCoord(mOff, 0), tla::MakeShape(actualBlockShape.m(), kTotal));
                auto tbB =
                    tla::GetTile(tB, tla::MakeCoord(0, nOff), tla::MakeShape(kTotal, actualBlockShape.n()));
                auto tbScA =
                    tla::GetTile(tScaleA, tla::MakeCoord(mOff, 0), tla::MakeShape(actualBlockShape.m(), kb));
                auto tbScB =
                    tla::GetTile(tScaleB, tla::MakeCoord(0, nOff), tla::MakeShape(kb, actualBlockShape.n()));
                auto tbC = tla::GetTile(tC, tla::MakeCoord(mOff, nOff),
                                        tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));
                offBlock(tbA, tbB, tbC,
                         GemmCoord{actualBlockShape.m(), actualBlockShape.n(), kTotal}, tbScA, tbScB);
            }
            // Catch-up release must be round-ordered: one flag id carries
            // CROSS_CORE_FLAG_MAX_SET_COUNT rounds, so a fast core's set for a
            // LATER round can satisfy Combine2WaitGroup's wait for round g and
            // release combine before a straggler core's group-g fixpipe lands
            // (combine then reads zero C2 rows - the tail-group single-expert
            // contribution loss).  Retiring this core's FIX pipe and rendezvousing
            // all AIC cores per group restores strict round order: every set for
            // g is issued before any core starts group g+1's tiles.  The group
            // loop runs on every AIC core, so the SyncAll cannot deadlock.
            AscendC::PipeBarrier<PIPE_FIX>();
            AscendC::SyncAll<true>();
            if (participated) {
                for (; syncGroupIdx2 <= static_cast<int32_t>(groupIdx); syncGroupIdx2++) {
                    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(
                        ZBAL_CATCHUP_ID_BASE(params.expertPerRank) +
                        syncGroupIdx2 / CROSS_CORE_FLAG_MAX_SET_COUNT);
                }
            }
            preCurrentmSum += currentM;
            gmGroupOffsetA += static_cast<int64_t>(currentM) * permStride;
            gmGroupOffsetC += static_cast<int64_t>(currentM) * nTotal;
            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
    }
#endif  // CATLASS_ARCH 3510

#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
// A5 int8 official dav-3510 GEMM route - fully decoupled from the A3/2201
// world (see the fragment header). Only the int8 TUs instantiate these
// members, via the if-constexpr flavor dispatch in GMM1/GMM2 below.
#include "dispatch_ffn_combine_kernel/utils/gemm_official_int8.hpp"
#endif

    CATLASS_DEVICE
    void GMM1(Params const &params)
    {
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
        // Official 3510 components (fp8 TU: the whole MX chain; int8 TU: the
        // per-channel-fixpipe-dequant block); the legacy BlockMmad is not
        // compiled under this arch (its tile-copy stage lives in 2201-guarded
        // sections).
        {
            uint16_t syncgmmIdx = 0;
            uint32_t syncGroupIdx = 0;
            AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
            syncgmmIdx++;
            AscendC::PipeBarrier<PIPE_ALL>();
            if constexpr (Gemm::Tile::IsMxFp8Payload<ElementA>::value) {
                Gmm1OfficialMx(params, coreIdx, coreNum, syncgmmIdx, syncGroupIdx);
            } else {
                Gmm1OfficialInt8(params, coreIdx, coreNum, syncgmmIdx, syncGroupIdx);
            }
        }
#else
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);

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
                if constexpr (Gemm::Tile::IsMxFp8Payload<ElementA>::value) {
                    // AIV dispatch MTE3 rewrites gmA right before GEMM1 stages it;
                    // without this the AIC MTE1 read can hit a stale L2 line (e.g.
                    // the zeroed line left by workspace init) and compute zeros for
                    // the first staged rows. The A-scale tensor gets the same hint
                    // at its per-mBase construction site.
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
            // Block-loop stride: fp8 caps the per-group concurrency (8-way
            // concurrent MX scale staging produced garbage scales / inf rows).
            // Participating cores stride over ALL blocks so none are dropped;
            // cores beyond the cap simply skip the group.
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
                Gmm1WaitGroups(params, groupIdx, syncgmmIdx, syncGroupIdx);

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
                    for (uint32_t mBase = 0; mBase < actualBlockShape.m(); mBase += MMAD_SAFE_M) {
                        uint32_t mRows = (actualBlockShape.m() - mBase < MMAD_SAFE_M)
                                             ? actualBlockShape.m() - mBase
                                             : MMAD_SAFE_M;
                        // MX fp8: A scale rows mirror gmA rows (gmXScale8, row stride
                        // Align32(Ceil(K/32))); B scale = w1 e8m0 scale packed k-tile
                        // outer per expert ([kTile][nGroup][pair][16n][2], one k-tile
                        // step spans every n-group of the full N — see the BlockMmad
                        // mxScaleBKTilteStride comment).
                        AscendC::GlobalTensor<uint8_t> gmMxScaleA;
                        AscendC::GlobalTensor<uint8_t> gmMxScaleB;
                        uint32_t bScaleKTilteStride = 0;
                        uint32_t bScaleKBRowTotal = 0;
                        if constexpr (Gemm::Tile::IsMxFp8Payload<ElementA>::value) {
                            uint32_t fullKb = (params.problemShape.k() + 31) / 32;
                            uint32_t scaleRowBytes = (fullKb + 31) & ~31u;
                            int64_t rowAbs =
                                (gmGroupOffsetA + gmOffsetA) / params.problemShape.k() + static_cast<int64_t>(mBase);
                            gmMxScaleA.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(workspaceInfo.ptrMoeXScale8) +
                                                       rowAbs * scaleRowBytes);
                            gmMxScaleA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                            // B scale GM per expert is the official
                            // ColumnMajor-isB layout, physically [N, kbRow]
                            // row-major (kb padded to the tile capacity): the
                            // n-tile offsets whole rows, a k-tile steps tileKb
                            // bytes inside each row.
                            uint32_t kTilesTotal =
                                (params.problemShape.k() + BlockMmad::L1TileShape::K - 1) / BlockMmad::L1TileShape::K;
                            uint32_t tileKb = BlockMmad::L1TileShape::K / 32;
                            uint32_t kbRowTotal = kTilesTotal * tileKb;
                            int64_t perExpert = static_cast<int64_t>(params.problemShape.n()) * kbRowTotal;
                            int64_t nTileOff =
                                static_cast<int64_t>(blockCoord.n()) * L1TileShape::N * kbRowTotal;
                            gmMxScaleB.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(params.ptrScale1) +
                                                       static_cast<int64_t>(groupIdx) * perExpert + nTileOff);
                            bScaleKTilteStride = tileKb;
                            bScaleKBRowTotal = kbRowTotal;
                        }
                        LayoutA layoutAChunk =
                            params.layoutA.GetTileLayout(MakeCoord(mRows, params.problemShape.k()));
                        LayoutC layoutCChunk = LayoutC(mRows, inGroupProblemShape.n());
                        blockMmad(gmA[gmGroupOffsetA + gmOffsetA + (int64_t)mBase * params.problemShape.k()],
                                  layoutAChunk, gmB1[gmGroupOffsetB + gmOffsetB], layoutB1,
                                  gmC[gmGroupOffsetC + gmOffsetC + (int64_t)mBase * inGroupProblemShape.n()],
                                  layoutCChunk, gmS[gmOffsetS], layoutScale,
                                  GemmCoord{mRows, actualBlockShape.n(), actualBlockShape.k()}, -1, 0, gmMxScaleA,
                                  gmMxScaleB, bScaleKTilteStride, bScaleKBRowTotal);
                    }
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

        Gmm1WaitGroups(params, static_cast<uint32_t>(params.expertPerRank - 1), syncgmmIdx, syncGroupIdx);

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }
        // Synchronization signal: GMM1 notifies SwiGLU [2]
        blockMmad.Finalize(syncLoopIdx + 1, SYNCFLAGC2V);

#endif
    }

    CATLASS_DEVICE
    void GMM2(Params const &params)
    {
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
        // Official 3510 components (fp8 TU: Gmm2OfficialMx; int8 TU:
        // Gmm2OfficialInt8); the legacy BlockMmad2 below is not compiled
        // under this arch.
        if constexpr (Gemm::Tile::IsMxFp8Payload<ElementA>::value) {
            Gmm2OfficialMx(params);
        } else {
            Gmm2OfficialInt8(params);
        }
#else
        // Total span was opened in operator()<AIC> before the entry V2C wait;
        // inside, work is recorded per expert group (GMM2_GRP spans).
        BlockScheduler blockScheduler;
        BlockMmad2 blockMmad(resource);

        uint32_t n2 = params.problemShape.k();
        uint32_t k2 = params.problemShape.n() / 2;
        // MX fp8: the SwiGLU requant emits fp8 payload rows (gmPermutedToken) +
        // per-32-block e8m0 rows (gmXScale2); B = w2 fp8 zN + e8m0 scale packed
        // k-tile outer per expert (same packing as the GEMM1 w1 scale).
        constexpr bool kGmm2Mx = Gemm::Tile::IsMxFp8Payload<typename BlockMmad2::ElementA>::value;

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
            // Per-group GMM2 span: this core's whole handling of the expert, with
            // the granularity-split SwiGLU wait nested (compute = GRP minus WAIT).
            // int8 TUs keep the int8 BlockMmad2; fp8 TUs swap it for the MX variant.
            AscendC::GlobalTensor<typename BlockMmad2::ElementB> gmB2;
            AscendC::GlobalTensor<ElementScale> gmS2;
            int32_t arrayGroupIdx = params.listLen == 1 ? 0 : groupIdx;
            gmB2.SetGlobalBuffer(reinterpret_cast<__gm__ typename BlockMmad2::ElementB *>(params.ptrB2));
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
                Gmm2WaitSwiglu(params);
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
                    for (uint32_t mBase = 0; mBase < actualBlockShape.m(); mBase += MMAD_SAFE_M) {
                        uint32_t mRows = (actualBlockShape.m() - mBase < MMAD_SAFE_M)
                                             ? actualBlockShape.m() - mBase
                                             : MMAD_SAFE_M;
                        LayoutA layoutAChunk = params.layoutA2.GetTileLayout(
                            MakeCoord(mRows, inGroupProblemShape.k()));
                        LayoutC layoutCChunk = LayoutC(mRows, inGroupProblemShape.n());
                        // Only the last m-chunk may carry the per-group sync index: every
                        // k-loop-last L1TileMmad ends with Finalize(syncLoopIdx), which sets
                        // the cross-core flag CombineV2 waits on.  A mid-group chunk setting
                        // it releases CombineV2 while the later chunks' C2 fixpipe writes
                        // are still in flight, and the extra set stays behind as a stale
                        // flag that can falsely release a later group (NaN combine rows at
                        // bs mod 16 != 0).  -1 makes Finalize a no-op without advancing
                        // the catch-up counter, matching the pre-chunking flag sequence.
                        int32_t chunkSyncIdx = (mBase + MMAD_SAFE_M < actualBlockShape.m()) ? -1 : syncLoopIdx;
                        // MX fp8 GMM2: A scale rows mirror the permuted-token rows
                        // (gmXScale2, row stride Align32(Ceil(k2/32))); B scale = w2 e8m0
                        // packed k-tile outer per expert (GEMM1 w1 packing, k2 as K / n2 as N).
                        AscendC::GlobalTensor<uint8_t> gmMxScaleA2;
                        AscendC::GlobalTensor<uint8_t> gmMxScaleB2;
                        uint32_t bScaleKTilteStride2 = 0;
                        uint32_t bScaleKBRowTotal2 = 0;
                        if constexpr (kGmm2Mx) {
                            uint32_t fullKb2 = (k2 + 31) / 32;
                            uint32_t scaleRowBytes2 = (fullKb2 + 31) & ~31u;
                            int64_t rowAbs = (gmGroupOffsetA + gmOffsetA) / inGroupProblemShape.k() +
                                             static_cast<int64_t>(mBase);
                            gmMxScaleA2.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(workspaceInfo.ptrXScale2) +
                                                        rowAbs * scaleRowBytes2);
                            // Same official ColumnMajor-isB [N, kbRow] layout as GEMM1.
                            uint32_t kTiles2 =
                                (k2 + BlockMmad2::L1TileShape::K - 1) / BlockMmad2::L1TileShape::K;
                            uint32_t tileKb2 = BlockMmad2::L1TileShape::K / 32;
                            uint32_t kbRowTotal2 = kTiles2 * tileKb2;
                            int64_t perExpert2 = static_cast<int64_t>(n2) * kbRowTotal2;
                            int64_t nTileOff2 =
                                static_cast<int64_t>(blockCoord.n()) * L1TileShape::N * kbRowTotal2;
                            gmMxScaleB2.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(params.ptrScale2) +
                                                        static_cast<int64_t>(groupIdx) * perExpert2 + nTileOff2);
                            bScaleKTilteStride2 = tileKb2;
                            bScaleKBRowTotal2 = kbRowTotal2;
                        }
                        blockMmad(
                            gmPermutedToken[gmGroupOffsetA + gmOffsetA + (int64_t)mBase * inGroupProblemShape.k()],
                            layoutAChunk, gmB2[gmGroupOffsetB + gmOffsetB], layoutB2,
                            gmC2[gmGroupOffsetC + gmOffsetC + (int64_t)mBase * inGroupProblemShape.n()], layoutCChunk,
                            gmS2[gmOffsetS], layoutScale,
                            GemmCoord{mRows, actualBlockShape.n(), actualBlockShape.k()}, chunkSyncIdx, 0,
                            gmMxScaleA2, gmMxScaleB2, bScaleKTilteStride2, bScaleKBRowTotal2);
                    }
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
#endif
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
            WaitCountsDone(params, dstEpIdx);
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
                // The workspace write below is an MTE3 read of the MTE2-written
                // buffer; without this fence the copy can race ahead and emit the
                // stale buffer contents instead.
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

    // Reader half of the counts-done handshake: counts publishing has no
    // cross-rank ordering against the aggregation, nor intra-rank core
    // ordering (the own row comes from another AIV core), so wait for the
    // source's done flag before reading its counts row. VECIN poll, not
    // dcci+scalar: only this pattern is proven observable here.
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
        do {
            AscendC::LocalTensor<int32_t> vecUb(AscendC::TPosition::VECIN, vBuf, kSlotDwords);
            AscendC::DataCopy(vecUb, doneGm, kSlotDwords);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            if (static_cast<uint32_t>(vecUb(0)) == crossRankFlagValue_) {
                break;
            }
            SPIN_WAIT_CYCLES();
        } while (true);
    }

    // Publisher half of the counts-done handshake: flag via 32B DataCopy (the
    // write path the reader's VECIN poll is proven to observe) only after the
    // counts copies are drained - MTE3 issue order does not imply the data
    // reached the coherence point. One 32B slot per source: a whole-block
    // DataCopy over 4B-packed flags would clear the next sources'.
    CATLASS_DEVICE
    void PublishCountsDone(const Params &params, uint32_t startRank, uint32_t endRank)
    {
        constexpr uint32_t kSlotDwords = DFC_STATE_CNT_DONE_STRIDE / sizeof(int32_t);
        // MTE3_S, not MTE3_V: this runs on the scalar pipe, which never
        // observes a vector wait, so the done flag would race the counts.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        constexpr uint32_t kDoneUbOff = 192 * 1024 - 2 * 32;
        AscendC::LocalTensor<int32_t> doneUb = resource.ubBuf.template GetBufferByByte<int32_t>(kDoneUbOff);
        for (uint32_t i = 0; i < kSlotDwords; i++) {
            doneUb.SetValue(static_cast<int32_t>(i), 0);
        }
        doneUb.SetValue(0, static_cast<int32_t>(crossRankFlagValue_));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        for (uint32_t r = startRank; r < endRank; r++) {
            AscendC::GlobalTensor<int32_t> dstGm;
            dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                GetZbalStateAddr(&epZbalContext_, r,
                    DFC_STATE_CNT_DONE_OFFSET + params.rank * DFC_STATE_CNT_DONE_STRIDE)));
            AscendC::DataCopy(dstGm, doneUb, kSlotDwords);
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
            // The remote publish below is an MTE3 read of the MTE2-written
            // buffer; without this fence the copy can race ahead and emit the
            // stale buffer contents instead.
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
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

    // Prefill CountSource preamble (plan §4.3, AcquireTokenCounts seam): zero
    // the exchange-window counts and combine-done slots, flip the pub flag.
    // Decode (P1) replaces this with fixed-slot initialization.
    CATLASS_DEVICE
    void CountSourcePreamble(Params const &params)
    {
        // Core 0: flip PubFlag.  Core 1: zero token counts.
        // No SyncAll here — most cores don't need crossRankFlagValue_ until
        // PublishMetaSlice (after moe).  moe's own SyncAll below guarantees
        // core 0's flag write is visible before the flag read there.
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
            // Zero own combine-done flag slots ((srcRank, srcSubblock) x EP)
            // so an uninitialized state window can never carry this launch's
            // flag value before the real writers publish it.
            AscendC::GlobalTensor<int32_t> doneGm;
            doneGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                GetZbalStateAddr(&epZbalContext_, epZbalContext_.myRankId,
                                 DFC_STATE_COMBINE_DONE_OFFSET)));
            AscendC::DataCopy(doneGm, zeroUb, params.EP * 16);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    // Prefill AcquireTokenCounts: settle the cross-rank discovery
    // after the dispatch stage — SyncAll, read the pub flag, publish the local
    // moe workspace GVA, aggregate all ranks' counts, then derive the remote
    // combine GVAs. Also fixes the earliest point AIC work may start.
    // Decode (P1) replaces this with a fixed-slot count table read; the
    // remoteMoeGva_ derivation below is the cross-rank assumption that must
    // not leak into the decode path.
    CATLASS_DEVICE
    void AcquireTokenCounts(Params const &params)
    {
        // MTE3 is already drained by moe's TPipe::Destroy().  SyncAll
        // alone is sufficient — shmem version only uses SyncAll here.
        AscendC::SyncAll<true>();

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
        PublishMetaSlice(params);

        // Read all ranks' metadata from own state window (published by remote ranks).
        // No SyncAll here: per-rank flag spin-wait in CrossRankSync handles
        // cross-NPU ordering; PipeBarrier at end of PublishMetaSlice ensures
        // local MTE3 writes are dispatched.  Removing saves ~1-2us.
        CrossRankSyncAndlocalTokenPerExpertAllGatherAndGetSumPreRankV2(params);

        // Compute remote combine workspace GVAs from cached moe GVAs.
        // remoteMoeGva_[] is fully populated for all ranks by CrossRankSync
        // (see the GVA fill loop near its SyncAll).  No need to re-read
        // state-window slots.
        // ptrCombineOutput = ptrMoeExpandedX + aligned(moeExpandedX) + aligned(moeXScale8)
        //                    + aligned(moePerTokenScale)
        // Fourth copy of the coc layout (host Calc / adaptor Compute / device
        // WorkspaceInfo): remote GVAs cannot come from WorkspaceInfo, so the
        // offset is derived from the published moe GVA. All copies must stay in
        // lockstep.
        {
            uint64_t alignedMoe = ((static_cast<uint64_t>(params.maxOutputSize) *
                (static_cast<uint64_t>(params.problemShape.k()) + ALIGN_512) + 511) & ~511ULL);
            uint64_t mxScaleRow = ((static_cast<uint64_t>(params.problemShape.k()) + 31) / 32 + 31) & ~31ULL;
            uint64_t alignedXScale8 =
                ((static_cast<uint64_t>(params.maxOutputSize) * mxScaleRow + 511) & ~511ULL);
            uint64_t alignedScale = ((static_cast<uint64_t>(params.maxOutputSize) *
                sizeof(float) + 511) & ~511ULL);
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

        // Scenario seams (plan §4.3): count-source preamble, dispatch stage,
        // count acquisition. The implementations are the prefill protocol;
        // decode fixed-slot variants arrive with P1.
        CountSourcePreamble(params);

        // WAW barrier: core 1 zeroes the exchange-window counts while the MOE
        // stage writes them (AtomicAdd or overwrite) with no ordering between
        // the two. SyncAll<true> drains all pipes before the barrier, so the
        // zeroes finish before any core enters the MOE stage.
        AscendC::SyncAll<true>();

        // MOE writes token counts directly to the zbal exchange window at
        // offset 0 (equivalent to original HCCL shmem).  Each rank's MOE
        // atomically adds to its own exchange window region.  CrossRankSync
        // reads all ranks' counts via VECIN and aggregates them.
        // Host places the MOE scratch region at a dedicated offset after the
        // coc workspace so it does not overlap with ptrMoeExpandedX / ptrCombineOutput.
        GM_ADDR localTokenPerExpert = GetZbalStateAddr(&epZbalContext_, params.rank, DFC_STATE_TOKEN_COUNTS_OFFSET);
        uint64_t moeWsOff = params.moeWorkspaceOffset;

        //---initRouting------
        ScenarioPolicy::DispatchStage::template Run<ElementD2>(params, workspaceInfo, localTokenPerExpert, moeWsOff);

        AcquireTokenCounts(params);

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

        uint16_t syncgmm1Idx = 0;
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(syncgmm1Idx / CROSS_CORE_FLAG_MAX_SET_COUNT);
        syncgmm1Idx++;

        uint32_t prevGroupSum1 = 0, dequantSum1 = 0, dequantSum2 = 0;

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
                    if constexpr (std::is_same_v<ElementA, fp8_e4m3fn_t> ||
                                  std::is_same_v<ElementA, fp8_e5m2_t>) {
                        // MXFP8: payload bytes stay dense in gmA; e8m0 row tail goes to gmXScale8.
                        int64_t scaleBytes = (static_cast<int64_t>(params.problemShape.k()) + 31) / 32;
                        int64_t scaleRow = (scaleBytes + 31) & ~31;
                        CopyGMToGMPerTokenMx(gmA[gmOffsetA], gmXScale8[rowStart * scaleRow],
                                             gmRemoteA[gmOffsetPeer], rows, params.problemShape.k());
                    } else {
                        CopyGMToGMPerToken(gmA[gmOffsetA], gmPerTokenScale1[rowStart], gmRemoteA[gmOffsetPeer], rows,
                                           params.problemShape.k());
                    }
                }
            }
            AscendC::SyncAll<true>();
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(syncgmm1Idx / CROSS_CORE_FLAG_MAX_SET_COUNT);
            syncgmm1Idx++;

            // Per-group ready instant for pipeline-overlap analysis: core 0 records
            // attr lineNo=groupIdx, attr1=currentM right after the release flag, so
            // the trace viewer can align AIC GMM1 compute against AIV group-ready.
            if (coreIdx == 0) {
                zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(),
                                          static_cast<int>(groupIdx), static_cast<uint64_t>(currentM));
            }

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

        uint32_t n2 = params.problemShape.k();

        // MX fp8: the SwiGLU requant writes per-32-block e8m0 rows into gmXScale2
        // (row stride Align32(Ceil(k2/32))) instead of the fp32 perTokenScale2.
        constexpr bool kMxRequant = Gemm::Tile::IsMxFp8Payload<ElementD1>::value;
        uint32_t xScale2Row = 0;
        if constexpr (kMxRequant) {
            uint32_t fullKb2 = (static_cast<uint32_t>(params.problemShape.n()) / 2 + 31) / 32;
            xScale2Row = (fullKb2 + 31) & ~31u;
        }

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

        // Synchronous wait: SwiGLU waits for GMM1 [1].
        AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGC2V);
        AscendC::SyncAll<true>();
        if (dequantSum1 > 0) {
            uint32_t rowStartThisCore = 0;
            MatrixCoord offsetC{0U, 0};
            MatrixCoord shapeC{dequantSum1, params.problemShape.n()};
            LayoutC layoutC{dequantSum1, params.problemShape.n()};
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);
            int64_t gmOffsetD = PermutedTokenRowOffset(params, rowStartThisCore);
            if constexpr (kMxRequant) {
                blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStartThisCore],
                               gmPermutedToken[gmOffsetD], gmXScale2[rowStartThisCore * xScale2Row],
                               params.epilogueCoreNum);
            } else {
                blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStartThisCore], gmPermutedToken[gmOffsetD],
                               gmPerTokenScale2[rowStartThisCore], params.epilogueCoreNum);
            }
        }
        AscendC::SyncAll<true>();
        // Synchronization signal: SwiGLU notifies GMM2 [1]
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C);

        if ((params.epilogueGranularity < params.expertPerRank && params.epilogueGranularity > 0)) {
            // Synchronous wait: SwiGLU waits for GMM1 [2]
            SwigluWaitGmm1(params);
            AscendC::SyncAll<true>();
            if (dequantSum2 > 0) {
                uint32_t rowStartThisCore = dequantSum1;
                MatrixCoord offsetC{rowStartThisCore, 0};
                uint32_t dequantLen = dequantSum2;
                MatrixCoord shapeC{dequantLen, params.problemShape.n()};
                LayoutC layoutC{dequantLen, params.problemShape.n()};
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);
                int64_t gmOffsetD = PermutedTokenRowOffset(params, rowStartThisCore);
                if constexpr (kMxRequant) {
                    blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStartThisCore],
                                   gmPermutedToken[gmOffsetD], gmXScale2[rowStartThisCore * xScale2Row], coreNum);
                } else {
                    blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStartThisCore],
                                   gmPermutedToken[gmOffsetD], gmPerTokenScale2[rowStartThisCore], coreNum);
                }
            }
            AscendC::SyncAll<true>();
            // Synchronization signal: SwiGLU notifies GMM2 [2]
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C);
        }

        blockEpilogue1.Finalize();

        CombineSetFlag();

        // combineGVA_[] was already computed from remoteMoeGva_[] + fixed offset
        // after CrossRankSync.  No publish/load round-trip needed.
        CombineV2(params, blockEpilogue2);

        // Drain every pipe, including the MTE3 queue that may still hold remote
        // combine GVA writes, before the done flag is published.  Finalize()
        // only waits MTE3_V on the V pipe; SyncAll alone does not fence async
        // MTE3 queues.  This only guarantees the flag copies are ISSUED after
        // the combine copies kernel-wide; landing-order visibility is fenced
        // by the per-(rank, subblock) MTE3 done flags below, because MTE3
        // instruction completion does not imply the data reached the
        // coherence point (bs mod 16 != 0 exposes this as garbage rows).
        AscendC::PipeBarrier<PIPE_ALL>();
        // SyncAll: ensure all local cores/subblocks issued their combine
        // writes before any subblock publishes its done flag.
        AscendC::SyncAll<true>();

        constexpr uint64_t combineDoneFlagOffset = DFC_STATE_COMBINE_DONE_OFFSET;

        // Writer (BOTH subblocks, all cores): deliver this subblock's done flag
        // to every receiver's state window slot via MTE3, enqueued after this
        // subblock's combine GVA writes in the same MTE3 queue so the flag
        // lands behind the data on the same push path.  One slot per
        // (rank, subblock) is required: CombineV2 splits every m-tile across
        // the two AIV subblocks, so a flag written by subblock 0 alone does
        // not fence subblock 1's rows.  A local scalar flag cannot order this
        // either: receivers would poll it via GVA reads on a different path
        // than the data pushes.  Protocol mirrors fused_deep_moe SyncAll ->
        // SetStatus -> WaitDispatch.
        {
            constexpr uint32_t kFlagSlot = 192 * 1024 - 32;
            AscendC::LocalTensor<int32_t> flagUb =
                resource.ubBuf.template GetBufferByByte<int32_t>(kFlagSlot);
            flagUb.SetValue(0, static_cast<int32_t>(crossRankFlagValue_));
            for (int32_t i = 1; i < 8; i++) {
                flagUb.SetValue(i, 0);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            uint64_t flagOffset =
                combineDoneFlagOffset + (params.rank * 2 + get_subblockid()) * 32;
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
        }

        // Reader (subblock 1): VECIN poll own state window slots, one per
        // (source rank, source subblock) writer.  The self rank is included:
        // its two slots are written by this rank's own subblocks after their
        // local combine writes, which is the only fence for the rows the
        // unpermute below reads from ptrCombineOutput.
        if (get_subblockid() != 0) {
            for (int32_t srcEpIdx = 0; srcEpIdx < params.EP; ++srcEpIdx) {
                for (int32_t srcSb = 0; srcSb < 2; ++srcSb) {
                    WaitCombineDoneSlot(params, combineDoneFlagOffset + (srcEpIdx * 2 + srcSb) * 32);
                }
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
    }

    // VECIN-poll one combine-done flag slot in own state window until it
    // carries this launch's flag value (VECIN bypasses L2, no DCCI needed).
    // offset must be combineDoneFlagOffset + (srcRank * 2 + srcSubblock) * 32.
    CATLASS_DEVICE
    void WaitCombineDoneSlot(Params const &params, uint64_t offset)
    {
        constexpr uint32_t kUbTop = 192 * 1024;
        constexpr uint32_t vBuf = kUbTop - 32;
        __gm__ int32_t *doneSlotAddr = reinterpret_cast<__gm__ int32_t *>(
            GetZbalStateAddr(&epZbalContext_, params.rank, offset));
        do {
            AscendC::LocalTensor<int32_t> vecUb(AscendC::TPosition::VECIN, vBuf, 8);
            AscendC::GlobalTensor<int32_t> flagGm;
            flagGm.SetGlobalBuffer(doneSlotAddr);
            AscendC::DataCopy(vecUb, flagGm, 8);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            if (static_cast<uint32_t>(vecUb(0)) == crossRankFlagValue_) {
                return;
            }
            SPIN_WAIT_CYCLES();
        } while (true);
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
        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentExpertM = cumsumMM((params.EP - 1) * params.expertPerRank + groupIdx);
            if (preSrcExpertSum >= params.maxOutputSize) {
                currentExpertM = 0;
            } else if (preSrcExpertSum + currentExpertM > params.maxOutputSize) {
                currentExpertM = params.maxOutputSize - preSrcExpertSum;
            }
            GemmCoord inGroupProblemShape{currentExpertM, n2, k2};  // M N K
            // Both GMM2 paths partition with L1TileShape, and the catch-up
            // rounds consumed below are owned per AIC block off that same
            // partition.  A producer on a coarser grid leaves blocks that own
            // an AIV tile here without an AIC counterpart, so their round is
            // never set (full-spin hang at M > 256).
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

                Combine2WaitGroup(params, groupIdx, syncLoopIdx);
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
        GM_ADDR ptrXScale2;
        GM_ADDR ptrPerTokenScale2;
        GM_ADDR expandedRowIdx;
        GM_ADDR ptrTokenPerExpert;
        GM_ADDR ptrSumBeforeRank;
        GM_ADDR ptrMoeExpandedX;
        GM_ADDR ptrMoeXScale8;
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

            // MXFP8 GMM2 block-scale rows: [maxOutputSize, Align32(Ceil(k2/32))] e8m0,
            // written by the SwiGLU MX requant and read by the GMM2 MX Mmad (the fp8
            // permuted-token rows carry payload only, no per-token fp32 scale).
            // Must mirror host CalcDispatchFFNCombineWorkspaceSize (placed right after
            // ptrPermutedToken). Unused by the int8 path.
            ptrXScale2 = params.ptrWorkspace + workspaceOffset;
            {
                int64_t scaleBytes = (static_cast<int64_t>(k2) + 31) / 32;
                int64_t scaleRow = (scaleBytes + 31) & ~31LL;
                int64_t sz = static_cast<int64_t>(params.maxOutputSize) * scaleRow;
                workspaceOffset += (sz + 511) & ~511;
            }
            ptrSumBeforeRank = params.ptrWorkspace + workspaceOffset;

            {
                // Must mirror the host CalcDispatchFFNCombineWorkspaceSize slot:
                // EP rows of expertPerRank prefix sums.  FLAGSTRIDE-sized reserve
                // spills the tail rows into softFlag/moeExpandedX row 0.
                int64_t sz = static_cast<int64_t>(params.EP) * params.expertPerRank *
                             static_cast<int32_t>(sizeof(int32_t));
                int64_t aligned = (sz + 511) & ~511;
                workspaceOffset += aligned;
            }

            // softFlagBase: buffer between sumBeforeRank and ptrMoeExpandedX.
            // Must match host CalcDispatchFFNCombineWorkspaceSize layout,
            // otherwise remote GVA derivation and any GMM push-sync logic will
            // use incorrect offsets.  softFlagBase is placed contiguously after
            // the sumBeforeRank aligned region.
            ptrSoftFlagBase = reinterpret_cast<__gm__ float *>(params.ptrWorkspace + workspaceOffset);
            {
                int64_t sz = static_cast<int64_t>(params.EP + 1) * sizeof(int32_t) * FLAGSTRIDE;
                int64_t aligned = (sz + 511) & ~511;
                workspaceOffset += aligned;
            }

            // Moe local workspace: quantized tokens + per-token quant scales.
            // Rows = max(maxOutputSize, M*topK) - the gather writes every M*topK
            // pair at its global sorted slot (mirror of
            // CalcDispatchFFNCombineWorkspaceSize).
            int64_t moeSrcRows = static_cast<int64_t>(params.problemShape.m()) * params.topK;
            if (moeSrcRows < static_cast<int64_t>(params.maxOutputSize)) {
                moeSrcRows = static_cast<int64_t>(params.maxOutputSize);
            }
            ptrMoeExpandedX = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = moeSrcRows * (params.problemShape.k() + ALIGN_512);
                workspaceOffset += (sz + 511) & ~511;
            }

            // MXFP8 block-scale pull buffer: [moeSrcRows, Align32(Ceil(K/32))] int8 rows.
            // Layout must match host CalcDispatchFFNCombineWorkspaceSize (after moeExpandedX,
            // before moePerTokenScaleW). Unused by the int8 path.
            ptrMoeXScale8 = params.ptrWorkspace + workspaceOffset;
            {
                int64_t scaleBytes = (static_cast<int64_t>(params.problemShape.k()) + 31) / 32;
                int64_t scaleRow = (scaleBytes + 31) & ~31;
                int64_t sz = moeSrcRows * scaleRow;
                workspaceOffset += (sz + 511) & ~511;
            }

            ptrMoePerTokenScale = params.ptrWorkspace + workspaceOffset;
            {
                int64_t sz = moeSrcRows * sizeof(float);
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
    AscendC::GlobalTensor<int8_t> gmXScale8; // MXFP8 e8m0 rows for the fp8 A operand (int8 path unused)
    AscendC::GlobalTensor<int8_t> gmXScale2; // MXFP8 e8m0 rows for the fp8 GMM2 A operand (int8 path unused)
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
