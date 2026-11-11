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
/* Adapted from sgl-kernel-npu/csrc/deepep/ops/op_kernel/dispatch_ffn_combine.h */

#ifndef ZBAL_KERNEL_DISPATCH_FFN_COMBINE_H
#define ZBAL_KERNEL_DISPATCH_FFN_COMBINE_H

using namespace AscendC;

#include "kernel_operator.h"
#include "zbal_def.h"

#include "zbal_catlass_compat.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/epilogue/tile/tile_elemwise_add.hpp"
#include "catlass/epilogue/tile/tile_elemwise_muls.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/kernel/matmul_epilogue.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include "zbal_kernel_dispatch_ffn_combine_tiling.h"
#include "zbal_kernel_dispatch_ffn_combine_comm.h"

#include "dispatch_ffn_combine_kernel/utils/select_helper.hpp"
#include "dispatch_ffn_combine_kernel/utils/const_args.hpp"
#include "dispatch_ffn_combine_kernel/utils/mx_gemm_copies.hpp"
#include "dispatch_ffn_combine_kernel/utils/block_epilogue_pertoken_swiglu_mx.hpp"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant_v2/moe_init_routing_quant_v2_tiling_data.h"
#include "dispatch_ffn_combine_kernel.hpp"

using namespace Catlass;

namespace ZbalCam {
// QuantMode_ is explicit in every TU; ScenarioPolicy_ selects prefill/decode scheduling.
// The default lives ONLY in this class declaration — the TemplateMMA2AClass macro
// is reused by the member definitions below, where a repeated default is illegal.
#define TemplateMMA2AClass \
    typename AType_, typename BType_, typename CType_, bool TB_, bool Nz_, \
    zbal_quant_mode_t QuantMode_, typename ScenarioPolicy_
#define TemplateMMA2ACFunc AType_, BType_, CType_, TB_, Nz_, QuantMode_, ScenarioPolicy_

using namespace AscendC;

__aicore__ inline void CopyGatherOutTilingDataGMToLocal(
    const __gm__ optiling::InnerMoeV2GatherOutComputeTilingData *src,
    optiling::InnerMoeV2GatherOutComputeTilingData *dst)
{
    dst->needCoreNum = src->needCoreNum;
    dst->activateRows = src->activateRows;
    dst->perCoreRows = src->perCoreRows;
    dst->perCorePerLoopRows = src->perCorePerLoopRows;
    dst->perCoreLastLoopRows = src->perCoreLastLoopRows;
    dst->lastCoreRows = src->lastCoreRows;
    dst->lastCorePerLoopRows = src->lastCorePerLoopRows;
    dst->lastCoreLastLoopRows = src->lastCoreLastLoopRows;
    dst->perCoreLoops = src->perCoreLoops;
    dst->lastCoreLoops = src->lastCoreLoops;
    dst->perLoopCols = src->perLoopCols;
    dst->lastLoopCols = src->lastLoopCols;
    dst->colLoops = src->colLoops;
}

__aicore__ inline void CopyMoeInitRoutingQuantV2TilingDataGMToLocal(
    const __gm__ optiling::MoeInitRoutingQuantV2TilingData *src,
    optiling::MoeInitRoutingQuantV2TilingData *dst)
{
    dst->coreNum = src->coreNum;
    dst->n = src->n;
    dst->cols = src->cols;
    dst->k = src->k;
    dst->expertCapacity = src->expertCapacity;
    dst->expertNum = src->expertNum;
    dst->dropPadMode = src->dropPadMode;
    dst->expertTokensCountOrCumsumFlag = src->expertTokensCountOrCumsumFlag;
    dst->expertTokensBeforeCapacityFlag = src->expertTokensBeforeCapacityFlag;
    dst->smoothType = src->smoothType;

    dst->vbsComputeParamsOp.needCoreNum = src->vbsComputeParamsOp.needCoreNum;
    dst->vbsComputeParamsOp.perCoreElements = src->vbsComputeParamsOp.perCoreElements;
    dst->vbsComputeParamsOp.perCoreLoops = src->vbsComputeParamsOp.perCoreLoops;
    dst->vbsComputeParamsOp.perCorePerLoopElements = src->vbsComputeParamsOp.perCorePerLoopElements;
    dst->vbsComputeParamsOp.perCoreLastLoopElements = src->vbsComputeParamsOp.perCoreLastLoopElements;
    dst->vbsComputeParamsOp.lastCoreElements = src->vbsComputeParamsOp.lastCoreElements;
    dst->vbsComputeParamsOp.lastCoreLoops = src->vbsComputeParamsOp.lastCoreLoops;
    dst->vbsComputeParamsOp.lastCorePerLoopElements = src->vbsComputeParamsOp.lastCorePerLoopElements;
    dst->vbsComputeParamsOp.lastCoreLastLoopElements = src->vbsComputeParamsOp.lastCoreLastLoopElements;
    dst->vbsComputeParamsOp.oneLoopMaxElements = src->vbsComputeParamsOp.oneLoopMaxElements;

    dst->vmsMiddleComputeParamsOp.needCoreNum = src->vmsMiddleComputeParamsOp.needCoreNum;
    dst->sortOutComputeParamsOp.oneLoopMaxElements = src->sortOutComputeParamsOp.oneLoopMaxElements;

    CopyGatherOutTilingDataGMToLocal(&src->srcToDstComputeParamsOp, &dst->srcToDstComputeParamsOp);
    CopyGatherOutTilingDataGMToLocal(&src->srcToDstCapacityComputeParamsOp, &dst->srcToDstCapacityComputeParamsOp);
    CopyGatherOutTilingDataGMToLocal(&src->gatherOutComputeParamsOp, &dst->gatherOutComputeParamsOp);
}

template <typename AType_, typename BType_, typename CType_, bool TB_, bool Nz_, zbal_quant_mode_t QuantMode_,
          typename ScenarioPolicy_ = ZbalCam::PrefillPolicy>
class DispatchFFNCombine
{
public:
    __aicore__ inline DispatchFFNCombine(){};
    __aicore__ inline void Init(GM_ADDR xGM, GM_ADDR weight1GM, GM_ADDR weight2GM, GM_ADDR expertIdGM, GM_ADDR scale1GM,
                                GM_ADDR scale2GM, GM_ADDR probs, GM_ADDR outGM, GM_ADDR expertTokenNums,
                                GM_ADDR workspaceGM, GM_ADDR tilingGM, GM_ADDR epMetaGM,
                                uint32_t execFlag);
    __aicore__ inline void Process();

private:
    GM_ADDR xGM_;
    GM_ADDR weight1GM_;
    GM_ADDR weight2GM_;
    GM_ADDR expertIdGM_;
    GM_ADDR scale1GM_;
    GM_ADDR scale2GM_;
    GM_ADDR probs_;
    GM_ADDR outGM_;
    GM_ADDR gmExpertTokenNums_;
    GM_ADDR workspaceGM_;

    GM_ADDR moeInitRoutingQuantV2Scale = nullptr;
    GM_ADDR moeInitRoutingQuantV2Offset = nullptr;
    GM_ADDR expertTokensBeforeCapacity = nullptr;
    GM_ADDR epMetaGM_ = nullptr;  // defer dereference to AIV-only path

    TBuf<AscendC::TPosition::VECCALC> uBuf_;

    int32_t rank;
    int32_t rankSize;
    int32_t aivNum;

    int32_t m0;
    int32_t k0;
    int32_t n0;
    int32_t swizzlOffset;
    int32_t swizzlDirect;
    int32_t ubMoveNum;
    int32_t pValue;

    int32_t commNpuSplit;
    int32_t commDataSplit;
    int32_t lenPerLoop;

    int32_t m;
    int32_t k;
    int32_t n;
    int32_t topK;
    int32_t expertPerRank;
    int32_t maxOutputSize;
    int32_t EP;
    int32_t listLen;

    optiling::MoeInitRoutingQuantV2TilingData moeInitRoutingQuantV2TilingData;
    uint64_t initRoutingQuantTilingKey;
    uint32_t execFlag_;
    uint64_t moeWorkspaceOffset_ = 0;
    uint32_t balanceToken_ = 0;
    float swigluLimit_ = 0.0f;
    __gm__ uint64_t *profBuf_ = nullptr;  // ZBAL_PROF ring base (AIC-safe, injected via tiling)
    uint64_t profTracePerCore_ = 0;       // ZBAL_PROF ring capacity per core
};

template <TemplateMMA2AClass>
__aicore__ inline void DispatchFFNCombine<TemplateMMA2ACFunc>::Init(GM_ADDR xGM, GM_ADDR weight1GM, GM_ADDR weight2GM,
                                                                    GM_ADDR expertIdGM, GM_ADDR scale1GM,
                                                                    GM_ADDR scale2GM, GM_ADDR probs, GM_ADDR outGM,
                                                                    GM_ADDR expertTokenNums, GM_ADDR workspaceGM,
                                                                    GM_ADDR tilingGM, GM_ADDR epMetaGM,
                                                                    uint32_t execFlag)
{
    execFlag_ = execFlag;
    auto tiling = (__gm__ DispatchFFNCombineTilingData *)tilingGM;

    xGM_ = xGM;
    weight1GM_ = weight1GM;
    weight2GM_ = weight2GM;
    expertIdGM_ = expertIdGM;
    scale1GM_ = scale1GM;
    scale2GM_ = scale2GM;
    probs_ = probs;

    outGM_ = outGM;
    gmExpertTokenNums_ = expertTokenNums;

    workspaceGM_ = workspaceGM;

    aivNum = tiling->dispatchFFNCombineInfo.aivNum;

    m = tiling->dispatchFFNCombineInfo.M;
    k = tiling->dispatchFFNCombineInfo.K;
    n = tiling->dispatchFFNCombineInfo.N;
    EP = tiling->dispatchFFNCombineInfo.worldSize;
    topK = tiling->dispatchFFNCombineInfo.topK;
    expertPerRank = tiling->dispatchFFNCombineInfo.expertPerRank;
    maxOutputSize = tiling->dispatchFFNCombineInfo.maxOutputSize;
    listLen = tiling->dispatchFFNCombineInfo.listLen;

    m0 = tiling->cocTiling.m0;
    k0 = tiling->cocTiling.k0;
    n0 = tiling->cocTiling.n0;
    swizzlDirect = tiling->cocTiling.swizzleDirect;
    swizzlOffset = tiling->cocTiling.swizzleOffset;
    ubMoveNum = tiling->cocTiling.ubMoveNum;
    pValue = tiling->cocTiling.pValue;
    commNpuSplit = tiling->cocTiling.commNpuSplit;
    commDataSplit = tiling->cocTiling.commDataSplit;
    lenPerLoop = tiling->cocTiling.lenPerLoop;
    CopyMoeInitRoutingQuantV2TilingDataGMToLocal(
        &tiling->cocTiling.moeInitRoutingQuantV2TilingData, &moeInitRoutingQuantV2TilingData);
    initRoutingQuantTilingKey = tiling->cocTiling.initRoutingQuantTilingKey;
    moeWorkspaceOffset_ = tiling->dispatchFFNCombineInfo.moeWorkspaceOffset;
    balanceToken_ = tiling->dispatchFFNCombineInfo.balanceToken;
    swigluLimit_ = tiling->dispatchFFNCombineInfo.swigluLimit;
    profBuf_ = reinterpret_cast<__gm__ uint64_t *>(tiling->dispatchFFNCombineInfo.profBufAddr);
    profTracePerCore_ = tiling->dispatchFFNCombineInfo.tracePointPerCore;

    // Defer epMetaGM dereference to the AIV-only code path.
    // Reading CommGroupInfo on AIC cores can trigger MTE OOB faults
    // because the zbal metadata region is only mapped for AIV cores.
    epMetaGM_ = epMetaGM;

    // rank and rankSize come from the host tiling data, not from epMetaGM.
    rank = static_cast<int32_t>(tiling->dispatchFFNCombineInfo.epRankId);
    rankSize = static_cast<int32_t>(tiling->dispatchFFNCombineInfo.worldSize);
}

template <TemplateMMA2AClass>
__aicore__ inline void DispatchFFNCombine<TemplateMMA2ACFunc>::Process()
{
    // Define ArchTag
    using ArchTag = Arch::AtlasA2;
    constexpr bool enableUnitFlag = false;
    constexpr bool enableShuffleK = true;

    uint32_t k2 = n / 2;
    uint32_t n2 = k;

    int64_t activeNum = 0;
    int64_t expertCapacity = 0;
    int64_t expertNum = expertPerRank * EP;
    int64_t dropPadMode = 0;
    int64_t expertTokensCountOrCumsumFlag = 2;
    bool expertTokensBeforeCapacityFlag = false;

    using LayoutA = layout::RowMajor;
    using LayoutB =
        typename std::conditional<Nz_, layout::zN,
                                  typename std::conditional<TB_, layout::ColumnMajor, layout::RowMajor>::type>::type;

    LayoutB layoutB1 = LayoutBInitializer<LayoutB, BType_>::create(k, n);
    LayoutB layoutB2 = LayoutBInitializer<LayoutB, BType_>::create(k2, n2);
    using LayoutC = layout::RowMajor;

    // A-side payload only (weights are covered by kIsW4A8); stays fp8-specific so D1Type and the
    // MX epilogue's fp8 static_assert keep meaning what they say.
    constexpr bool kIsAPayloadMxFp8 = Gemm::Tile::IsMxFp8Payload<AType_>::value;
    using AType = Gemm::GemmType<AType_, layout::RowMajor>;
    using BType = Gemm::GemmType<BType_, LayoutB>;
    using CType = Gemm::GemmType<float16_t, layout::RowMajor>;
    using D1Type = typename std::conditional<kIsAPayloadMxFp8, Gemm::GemmType<AType_, layout::RowMajor>,
                                             Gemm::GemmType<int8_t, layout::RowMajor>>::type;

    using D2Type =
        typename std::conditional<std::is_same_v<CType_, bfloat16_t>, Gemm::GemmType<bfloat16_t, layout::RowMajor>,
                                  Gemm::GemmType<CType_, layout::RowMajor>>::type;

    constexpr uint32_t workspaceStages = 2;
    constexpr uint32_t preloadStages = 1;
    constexpr uint32_t l1Stages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    constexpr uint32_t l0CStages = 1;

#if !defined(CATLASS_ARCH) || CATLASS_ARCH != 3510
    using L1TileShape = GemmShape<128, 256, 512>; // M, N, K

    using DispatchPolicy = Gemm::MmadAtlasA2PreloadAsyncFixpipe<preloadStages, l1Stages, l0AStages, l0BStages,
                                                                l0CStages, enableUnitFlag, enableShuffleK>;

    using L0TileShape = GemmShape<128, 256, 128>;
    // MX fp8 route A: AType_/BType_ now flow into GMM1's BlockMmad (int8 TUs pass
    // int8_t and stay byte-identical). GMM2 consumes the SwiGLU requant rows:
    // int8 rows in the int8 TUs, MX fp8 payload + e8m0 rows in the fp8 TUs.

    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
#endif
    constexpr uint32_t ubStages = 2;

    using EpilogueDispatchPolicy1 = typename std::
        conditional<kIsAPayloadMxFp8, Epilogue::EpilogueAtlasA2SwigluQuantMx<ubStages, QuantMode_ == QUANT_MXFP4_W4A8>,
                    Epilogue::EpilogueAtlasA2PerTokenDequantSwigluQuant<ubStages>>::type;

    // MX fp8: swap GMM1's TileMmad for the direct-Mmad wrapper on the L0 mx
    // tensor types (catlass TileMmad's class-scope accumulator selector is not
    // guaranteed to know the CANN fp8 typedefs, and its tensor params would be
    // typed by the payload type, not the mx L0 type).
#if !defined(CATLASS_ARCH) || CATLASS_ARCH != 3510
    using MxTileMmadT = Gemm::Tile::MxTileMmad<typename Gemm::Tile::MxL0Element<AType_>::type,
                                               typename Gemm::Tile::MxL0Element<BType_>::type>;
    using TileMmadT =
        typename std::conditional<kIsAPayloadMxFp8, MxTileMmadT,
                                  Gemm::Tile::TileMmad<ArchTag, AType, BType, void>>::type;
    // MX: the e8m0 scale companion area consumes L0B space alongside the payload;
    // 2 ping-pong stages of 32KB payload + scale overflow the 64KB L0B (device
    // error 507015, bisect 2026-09-30) — single-buffer L0B for the fp8 GEMM1.
    using DispatchPolicyMx = Gemm::MmadAtlasA2PreloadAsyncFixpipe<preloadStages, l1Stages, l0AStages, 1, l0CStages,
                                                                 enableUnitFlag, enableShuffleK>;
    // MX scale capacities: official MX examples only exercise L1 K <= 256
    // (<= 8 kb capacity, scale RC strides <= 4). K = 512 (stride 8) leaves the
    // l0scale companion merge silently ineffective on this hardware, so the
    // fp8 GEMM1 gets a dedicated L1TileShape with K = 256 (example53 range).
    using MxL1TileShape = GemmShape<128, 256, 256>;
    using BlockMmadMx = Gemm::Block::BlockMmad<DispatchPolicyMx, MxL1TileShape, L0TileShape, AType, BType, CType, void,
                                               Gemm::Tile::TileCopy<ArchTag, AType, BType, CType, void>, TileMmadT>;
    using BlockMmadGmm1 = typename std::conditional<kIsAPayloadMxFp8, BlockMmadMx, BlockMmad>::type;

    // GMM2: int8 requant rows (int8 TUs) vs the MX fp8 pair — same MX machinery
    // as the fp8 GEMM1 (fused LoadData + direct Mmad, single-buffer L0B, K=256
    // L1 tile). A = fp8 permuted-token rows, B = w2 fp8 zN.
    // GMM2 trades the M-headroom for a third B stage (M=64 tile, 3 L1 stages).
    using Gmm2DispatchPolicy =
        Gemm::MmadAtlasA2PreloadAsyncFixpipe<preloadStages, 3, l0AStages, l0BStages, l0CStages,
                                             enableUnitFlag, enableShuffleK>;
    using Gmm2L1TileShape = GemmShape<64, 256, 512>;
    using Gmm2L0TileShape = GemmShape<64, 256, 128>;
    using BlockMmad2Int8 = Gemm::Block::BlockMmad<Gmm2DispatchPolicy, Gmm2L1TileShape, Gmm2L0TileShape,
                                                  Gemm::GemmType<int8_t, layout::RowMajor>,
                                                  Gemm::GemmType<int8_t, LayoutB>, CType>;
    using BlockMmad2Mx = BlockMmadMx;
    using BlockMmad2 = typename std::conditional<kIsAPayloadMxFp8, BlockMmad2Mx, BlockMmad2Int8>::type;
#else
    // 3510: the legacy BlockMmad templates are not instantiable (their
    // tile-copy stages live in 2201-only sections). The fp8 TUs run the
    // official BlockMmadTla components (Gmm1/Gmm2OfficialMx); the kernel
    // class only needs these element/tile traits from the aliases.
    struct OffBlockTraits {
        using ArchTag = Arch::AtlasA2;
        using L1TileShape = GemmShape<128, 256, 256>;
        using ElementA = AType;
        using ElementB = BType;
        using ElementC = CType;
        using ElementAccumulator = float;
    };
    using BlockMmad = OffBlockTraits;
    using BlockMmadMx = OffBlockTraits;
    using BlockMmadGmm1 = OffBlockTraits;
    using BlockMmad2Int8 = OffBlockTraits;
    using BlockMmad2Mx = OffBlockTraits;
    using BlockMmad2 = OffBlockTraits;
#endif
    using ScaleType = Gemm::GemmType<uint64_t, layout::VectorLayout>;
    using PerTokenScaleType = Gemm::GemmType<float, layout::VectorLayout>;
    using ElementMulType = Gemm::GemmType<float, layout::RowMajor>;
    using TileElemWiseMuls = Epilogue::Tile::TileElemWiseMuls<ArchTag, ElementMulType, 0>;

    // TileCopy1's CopyUb2GmD is only exercised by the int8 requant epilogue;
    // the MX epilogue stores via explicit DataCopyPad, so alias the fp8 D
    // element through int8 (same width) to keep the tile-copy traits known.
    using D1CopyType =
        typename std::conditional<kIsAPayloadMxFp8, Gemm::GemmType<int8_t, layout::RowMajor>, D1Type>::type;
    using TileCopy1 = Epilogue::Tile::TileCopy<ArchTag, CType, ScaleType, PerTokenScaleType, D1CopyType>;
    using BlockEpilogue1 = Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy1, CType, PerTokenScaleType, D1Type,
                                                          TileElemWiseMuls, TileCopy1>;

    // MX fp8: gmC2 is already dequantized fp16 (GMM2 MX Mmad merged every
    // scale) — the combine epilogue only splits and pushes, no per-token scale.
    using EpilogueDispatchPolicy2 = typename std::
        conditional<kIsAPayloadMxFp8, Epilogue::EpilogueAtlasA2CopyV2<ubStages>,
                    Epilogue::EpilogueAtlasA2PerTokenDequantV2<ubStages>>::type;
    using TileCopy2 = Epilogue::Tile::TileCopy<ArchTag, CType, ScaleType, PerTokenScaleType, D2Type>;
    using BlockEpilogue2 =
        Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy2, CType, PerTokenScaleType, D2Type, TileCopy2>;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<9, 1>;
    using ElementGroupList = int64_t;
    using MatmulKernel =
        Gemm::Kernel::DispatchFFNCombineKernel<BlockMmadGmm1, BlockScheduler, ElementGroupList, BlockEpilogue1,
                                               BlockEpilogue2, BlockMmad2, ScenarioPolicy_, QuantMode_>;

    LayoutA layoutA1{static_cast<uint32_t>(m), static_cast<uint32_t>(k)};
    LayoutA layoutA2{static_cast<uint32_t>(m), static_cast<uint32_t>(k2)};
    layout::VectorLayout layoutScale1{static_cast<uint32_t>(n)};
    layout::VectorLayout layoutScale2{static_cast<uint32_t>(n2)};
    layout::RowMajor layoutD1{static_cast<uint32_t>(maxOutputSize), static_cast<uint32_t>(k2)};
    layout::RowMajor layoutD2{static_cast<uint32_t>(m * topK), static_cast<uint32_t>(n2)};

    GemmCoord problemShape{static_cast<uint32_t>(m), static_cast<uint32_t>(n), static_cast<uint32_t>(k)};

    // A5 autotune winner (combo_c34_ru256_epi): all AIV cores run the combine epilogue.
    uint32_t epilogueCoreNum = aivNum;
    uint32_t epilogueGranularity = expertPerRank - 1;

    typename MatmulKernel::Params params{problemShape,
                                         static_cast<uint32_t>(EP),
                                         static_cast<uint32_t>(listLen),
                                         static_cast<uint32_t>(expertPerRank),
                                         static_cast<uint32_t>(maxOutputSize),
                                         static_cast<uint32_t>(rank),
                                         static_cast<uint32_t>(rankSize),
                                         static_cast<uint32_t>(topK),
                                         initRoutingQuantTilingKey,
                                         epilogueCoreNum,
                                         epilogueGranularity,
                                         xGM_,
                                         layoutA1,
                                         layoutA2,
                                         weight1GM_,
                                         layoutB1,
                                         weight2GM_,
                                         layoutB2,
                                         scale1GM_,
                                         layoutScale1,
                                         scale2GM_,
                                         layoutScale2,
                                         outGM_,
                                         layoutD1,
                                         layoutD2,
                                         expertIdGM_,
                                         moeInitRoutingQuantV2Scale,
                                         moeInitRoutingQuantV2Offset,
                                         expertTokensBeforeCapacity,
                                         probs_,
                                         workspaceGM_,
                                         gmExpertTokenNums_,
                                         ubMoveNum,
                                         epMetaGM_,
                                         moeInitRoutingQuantV2TilingData};
    params.moeWorkspaceOffset = moeWorkspaceOffset_;
    params.balanceToken = balanceToken_;
    params.swigluLimit = swigluLimit_;
    // Prof ring base reaches both core types via tiling (AIC cannot deref epMetaGM).
    // Lane layout is derived on device (ProfLane: block-major triple per block).
    params.profBuf = profBuf_;
    params.profTracePerCore = profTracePerCore_;
    // (MX note: SetMMLayoutTransform for the official MX blocks now lives in
    // the block constructor itself - Gmm1OfficialMx's MmadMx dispatch policy
    // enables the unit flag; the former ZBAL_AIC_STAGE-guarded toggles here
    // died with that fwk-era two-stage injection, nothing defines it anymore.)
    MatmulKernel kernel(params);
    kernel(params);
}

} // namespace ZbalCam
#endif // ZBAL_KERNEL_DISPATCH_FFN_COMBINE_H
