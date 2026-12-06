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
#include "zbal_kernel_dfc_comm.h"

#include "dispatch_ffn_combine_kernel/utils/catlass_ext/select_helper.hpp"
#include "dispatch_ffn_combine_kernel/utils/common/const_args.hpp"
#include "dispatch_ffn_combine_kernel/utils/mx/mx_gemm_copies.hpp"
#include "dispatch_ffn_combine_kernel/utils/epilogue/block_epilogue_pertoken_swiglu_mx_quant.hpp"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/shared/moe_init_routing_quant_tiling_struct.h"
#include "zbal_kernel_dfc_core.h"

using namespace Catlass;

namespace ZbalCam {
// QuantMode_ is explicit in every TU; ScenarioPolicy_ picks prefill/decode. The default lives only here.
#define TemplateMMA2AClass                                                                               \
    typename AType_, typename BType_, typename CType_, bool TB_, bool Nz_, zbal_quant_mode_t QuantMode_, \
        typename ScenarioPolicy_
#define TemplateMMA2ACFunc AType_, BType_, CType_, TB_, Nz_, QuantMode_, ScenarioPolicy_

using namespace AscendC;

__aicore__ inline void CopyGatherOutTilingDataGMToLocal(const __gm__ optiling::InnerMoeGatherOutComputeTilingData *src,
                                                        optiling::InnerMoeGatherOutComputeTilingData *dst)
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

__aicore__ inline void
CopyMoeInitRoutingQuantTilingDataGMToLocal(const __gm__ optiling::MoeInitRoutingQuantTilingData *src,
                                           optiling::MoeInitRoutingQuantTilingData *dst)
{
    dst->coreNum = src->coreNum;
    dst->n = src->n;
    dst->cols = src->cols;
    dst->k = src->k;
    dst->expertNum = src->expertNum;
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
    CopyGatherOutTilingDataGMToLocal(&src->gatherOutComputeParamsOp, &dst->gatherOutComputeParamsOp);
}

template<typename AType_, typename BType_, typename CType_, bool TB_, bool Nz_, zbal_quant_mode_t QuantMode_,
         typename ScenarioPolicy_ = ZbalCam::PrefillPolicy>
class DispatchFFNCombine {
public:
    __aicore__ inline DispatchFFNCombine(){};
    __aicore__ inline void Init(GM_ADDR xGM, GM_ADDR weight1GM, GM_ADDR weight2GM, GM_ADDR expertIdGM, GM_ADDR scale1GM,
                                GM_ADDR scale2GM, GM_ADDR probs, GM_ADDR outGM, GM_ADDR expertTokenNums,
                                GM_ADDR workspaceGM, GM_ADDR tilingGM, GM_ADDR epMetaGM, uint32_t execFlag);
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

    GM_ADDR moeInitRoutingQuantScale = nullptr;
    GM_ADDR expertTokensBeforeCapacity = nullptr;
    GM_ADDR epMetaGM_ = nullptr; // defer dereference to AIV-only path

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

    optiling::MoeInitRoutingQuantTilingData moeInitRoutingQuantTilingData;
    uint64_t initRoutingQuantTilingKey;
    uint32_t execFlag_;
    uint64_t moeWorkspaceOffset_ = 0;
    uint32_t balance_ = 0;        // ZBAL_DFC_BALANCE via tiling: 0 = identity plan, 1 = migration on
    uint32_t balanceSlots_ = 0;   // foreign-expert prefetch slots, forced-migration worst case via tiling
    uint32_t balanceExperts_ = 1; // group migrated-expert budget, from ZBAL_DFC_BALANCE_EXPERTS via tiling
    uint32_t balanceCopyRows_ = 2048; // Phase-1 slice rows (ZBAL_DFC_BALANCE_COPY_ROWS via tiling)
    uint32_t balanceLocalMin_ = 2048; // rows a shed expert keeps at home (ZBAL_DFC_BALANCE_LOCAL_MIN via tiling)
    uint32_t balanceMultiSlice_ = 0;  // 1 = accumulate several slices of one expert on one receiver
    uint32_t balanceConcentrate_ = 0; // 1 = prefer receivers that already hold the expert
    uint32_t balanceCapPermille_ = 1000; // Phase-1 receiver ceiling, permille of the mean (W by default caps it)
    uint32_t balanceGatePermille_ = 1100; // Phase-1 hotness gate, permille of the mean
    float swigluLimit_ = 0.0f;
    __gm__ uint64_t *profBuf_ = nullptr; // ZBAL_PROF ring base (AIC-safe, injected via tiling)
    uint64_t profTracePerCore_ = 0;      // ZBAL_PROF ring capacity per core
    uint32_t dataOpType_ = 0;            // combine data path (zbal_data_op_type_t)
    uint32_t shmemId_ = 0;               // smem shm id backing the AIV-UDMA queue table
    bool weightUdma_ = false;
    bool combineRelayEnabled_ = false;
    // A5 mode-4 notification lanes (ignored on 2201): rounds inside laneCount*15 use hardware flags, the rest GM.
    uint32_t laneCountDispatch_ = 0;
    uint32_t laneCountCombine_ = 0;
    uint32_t laneGmMask_ = 0;
    // dfc w2 host offload, copied from tiling in Init.
    DfcW2OffloadPolicy w2Offload_;
    uint32_t sharedExpert_ = 0;    // shared-expert fusion flag (approach B, int8 on A3/A5 / MX fp8 on A5)
    GM_ADDR sharedW1GM_ = nullptr; // shared expert w1
    GM_ADDR sharedS1GM_ = nullptr; // shared expert w1 scales
    GM_ADDR sharedW2GM_ = nullptr; // shared expert w2
    GM_ADDR sharedS2GM_ = nullptr; // shared expert w2 scales
};

template<TemplateMMA2AClass>
__aicore__ inline void
DispatchFFNCombine<TemplateMMA2ACFunc>::Init(GM_ADDR xGM, GM_ADDR weight1GM, GM_ADDR weight2GM, GM_ADDR expertIdGM,
                                             GM_ADDR scale1GM, GM_ADDR scale2GM, GM_ADDR probs, GM_ADDR outGM,
                                             GM_ADDR expertTokenNums, GM_ADDR workspaceGM, GM_ADDR tilingGM,
                                             GM_ADDR epMetaGM, uint32_t execFlag)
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
    CopyMoeInitRoutingQuantTilingDataGMToLocal(&tiling->cocTiling.moeInitRoutingQuantTilingData,
                                               &moeInitRoutingQuantTilingData);
    initRoutingQuantTilingKey = tiling->cocTiling.initRoutingQuantTilingKey;
    moeWorkspaceOffset_ = tiling->dispatchFFNCombineInfo.moeWorkspaceOffset;
    balance_ = tiling->dispatchFFNCombineInfo.balance;
    balanceSlots_ = tiling->dispatchFFNCombineInfo.balanceSlots;
    balanceExperts_ = tiling->dispatchFFNCombineInfo.balanceExperts;
    balanceCopyRows_ = tiling->dispatchFFNCombineInfo.balanceCopyRows;
    balanceLocalMin_ = tiling->dispatchFFNCombineInfo.balanceLocalMin;
    balanceMultiSlice_ = tiling->dispatchFFNCombineInfo.balanceMultiSlice;
    balanceConcentrate_ = tiling->dispatchFFNCombineInfo.balanceConcentrate;
    balanceCapPermille_ = tiling->dispatchFFNCombineInfo.balanceCapPermille;
    balanceGatePermille_ = tiling->dispatchFFNCombineInfo.balanceGatePermille;
    laneCountDispatch_ = tiling->dispatchFFNCombineInfo.laneCountDispatch;
    laneCountCombine_ = tiling->dispatchFFNCombineInfo.laneCountCombine;
    laneGmMask_ = tiling->dispatchFFNCombineInfo.laneGmMask;
    swigluLimit_ = tiling->dispatchFFNCombineInfo.swigluLimit;
    profBuf_ = reinterpret_cast<__gm__ uint64_t *>(tiling->dispatchFFNCombineInfo.profBufAddr);
    profTracePerCore_ = tiling->dispatchFFNCombineInfo.tracePointPerCore;
    dataOpType_ = tiling->dispatchFFNCombineInfo.dataOpType;
    shmemId_ = tiling->dispatchFFNCombineInfo.shmemId;
    weightUdma_ = tiling->dispatchFFNCombineInfo.weightUdma != 0U;
    combineRelayEnabled_ = tiling->dispatchFFNCombineInfo.combineRelayEnabled != 0;
    // dfc w2 host offload: the tiling carries the pool bases and the copy-core split.
    w2Offload_.enabled = tiling->dispatchFFNCombineInfo.w2Offload;
    w2Offload_.ratio = tiling->dispatchFFNCombineInfo.w2OffloadRatio;
    w2Offload_.poolW2Gva = tiling->dispatchFFNCombineInfo.w2PoolGva;
    w2Offload_.poolS2Gva = tiling->dispatchFFNCombineInfo.w2PoolS2Gva;
    sharedExpert_ = tiling->dispatchFFNCombineInfo.sharedExpert;
    sharedW1GM_ = reinterpret_cast<GM_ADDR>(tiling->dispatchFFNCombineInfo.sharedW1Gva);
    sharedS1GM_ = reinterpret_cast<GM_ADDR>(tiling->dispatchFFNCombineInfo.sharedS1Gva);
    sharedW2GM_ = reinterpret_cast<GM_ADDR>(tiling->dispatchFFNCombineInfo.sharedW2Gva);
    sharedS2GM_ = reinterpret_cast<GM_ADDR>(tiling->dispatchFFNCombineInfo.sharedS2Gva);

    // epMetaGM is only dereferenced on AIV: the zbal metadata region is not mapped for AIC.
    epMetaGM_ = epMetaGM;

    // rank and rankSize come from the host tiling data, not from epMetaGM.
    rank = static_cast<int32_t>(tiling->dispatchFFNCombineInfo.epRankId);
    rankSize = static_cast<int32_t>(tiling->dispatchFFNCombineInfo.worldSize);
}

template<TemplateMMA2AClass>
__aicore__ inline void DispatchFFNCombine<TemplateMMA2ACFunc>::Process()
{
    // Define ArchTag
    using ArchTag = Arch::AtlasA2;
    constexpr bool enableUnitFlag = false;
    constexpr bool enableShuffleK = true;

    uint32_t k2 = n / 2;
    uint32_t n2 = k;

    using LayoutA = layout::RowMajor;
    using LayoutB =
        typename std::conditional<Nz_, layout::zN,
                                  typename std::conditional<TB_, layout::ColumnMajor, layout::RowMajor>::type>::type;

    LayoutB layoutB1 = LayoutBInitializer<LayoutB, BType_>::create(k, n);
    LayoutB layoutB2 = LayoutBInitializer<LayoutB, BType_>::create(k2, n2);
    using LayoutC = layout::RowMajor;

    // A-side payload only (weights are covered by kIsW4A8); fp8-specific so D1Type stays meaningful.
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
    // MX route A: AType_/BType_ flow into GMM1 BlockMmad; GMM2 consumes the SwiGLU requant rows.

    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
#endif
    constexpr uint32_t ubStages = 2;

    using EpilogueDispatchPolicy1 =
        typename std::conditional<kIsAPayloadMxFp8,
                                  Epilogue::EpilogueAtlasA2SwigluQuantMx<ubStages, QuantMode_ == QUANT_MXFP4_W4A8>,
                                  Epilogue::EpilogueAtlasA2PerTokenDequantSwigluQuant<ubStages>>::type;

// MX: GMM1's TileMmad uses the direct-Mmad wrapper on the L0 mx types (catlass cannot type the CANN fp8 typedefs).
#if !defined(CATLASS_ARCH) || CATLASS_ARCH != 3510
    using MxTileMmadT = Gemm::Tile::MxTileMmad<typename Gemm::Tile::MxL0Element<AType_>::type,
                                               typename Gemm::Tile::MxL0Element<BType_>::type>;
    using TileMmadT = typename std::conditional<kIsAPayloadMxFp8, MxTileMmadT,
                                                Gemm::Tile::TileMmad<ArchTag, AType, BType, void>>::type;
    // MX: e8m0 scales share L0B, so the fp8 GEMM1 runs single-buffered L0B (2 stages overflow 64KB, device 507015).
    using DispatchPolicyMx = Gemm::MmadAtlasA2PreloadAsyncFixpipe<preloadStages, l1Stages, l0AStages, 1, l0CStages,
                                                                  enableUnitFlag, enableShuffleK>;
    // MX: L1 K must stay <= 256 (K=512 leaves the l0scale merge ineffective), so the fp8 GEMM1 has its own L1 tile.
    using MxL1TileShape = GemmShape<128, 256, 256>;
    using BlockMmadMx = Gemm::Block::BlockMmad<DispatchPolicyMx, MxL1TileShape, L0TileShape, AType, BType, CType, void,
                                               Gemm::Tile::TileCopy<ArchTag, AType, BType, CType, void>, TileMmadT>;
    using BlockMmadGmm1 = typename std::conditional<kIsAPayloadMxFp8, BlockMmadMx, BlockMmad>::type;

    // GMM2: int8 requant rows or the MX fp8 pair; M=64 tile with a third B stage.
    using Gmm2DispatchPolicy = Gemm::MmadAtlasA2PreloadAsyncFixpipe<preloadStages, 3, l0AStages, l0BStages, l0CStages,
                                                                    enableUnitFlag, enableShuffleK>;
    using Gmm2L1TileShape = GemmShape<64, 256, 512>;
    using Gmm2L0TileShape = GemmShape<64, 256, 128>;
    using BlockMmad2Int8 =
        Gemm::Block::BlockMmad<Gmm2DispatchPolicy, Gmm2L1TileShape, Gmm2L0TileShape,
                               Gemm::GemmType<int8_t, layout::RowMajor>, Gemm::GemmType<int8_t, LayoutB>, CType>;
    using BlockMmad2Mx = BlockMmadMx;
    using BlockMmad2 = typename std::conditional<kIsAPayloadMxFp8, BlockMmad2Mx, BlockMmad2Int8>::type;
#else
    // 3510: the legacy BlockMmad is not instantiable; the kernel only needs these element/tile traits from the aliases.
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

    // CopyUb2GmD is int8-epilogue only; the MX epilogue uses DataCopyPad, so alias the fp8 D element through int8.
    using D1CopyType =
        typename std::conditional<kIsAPayloadMxFp8, Gemm::GemmType<int8_t, layout::RowMajor>, D1Type>::type;
    using TileCopy1 = Epilogue::Tile::TileCopy<ArchTag, CType, ScaleType, PerTokenScaleType, D1CopyType>;
    using BlockEpilogue1 = Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy1, CType, PerTokenScaleType, D1Type,
                                                          TileElemWiseMuls, TileCopy1>;

    // MX: gmC2 is already dequantized fp16, so the combine epilogue only splits and pushes.
    using EpilogueDispatchPolicy2 =
        typename std::conditional<kIsAPayloadMxFp8, Epilogue::EpilogueAtlasA2Copy<ubStages>,
                                  Epilogue::EpilogueAtlasA2PerTokenDequantV2<ubStages>>::type;
    // The prefill MX leg pushes C2 out unchanged, so C2 carries the output encoding and a bucket copy can stay a
    // plain byte move; the int8/W4A8 legs dequantize and decode keeps its cast, so both stay on the fp16 C2.
    using CType2 =
        typename std::conditional<kIsAPayloadMxFp8 && QuantMode_ != QUANT_MXFP4_W4A8 && ScenarioPolicy_::kPrefill,
                                  D2Type, CType>::type;
    using TileCopy2 = Epilogue::Tile::TileCopy<ArchTag, CType2, ScaleType, PerTokenScaleType, D2Type>;
    using BlockEpilogue2 =
        Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy2, CType2, PerTokenScaleType, D2Type, TileCopy2>;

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

    // W2 offload reserves the AIVs of the tail blocks for copying. All AICs still run the matmuls.
    uint32_t epilogueCoreNum = w2Offload_.WorkAivNum(static_cast<uint32_t>(aivNum));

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
                                         moeInitRoutingQuantScale,
                                         expertTokensBeforeCapacity,
                                         probs_,
                                         workspaceGM_,
                                         gmExpertTokenNums_,
                                         ubMoveNum,
                                         epMetaGM_,
                                         moeInitRoutingQuantTilingData};
    params.moeWorkspaceOffset = moeWorkspaceOffset_;
    params.balance = balance_;
    params.balanceSlots = balanceSlots_;
    params.balanceExperts = balanceExperts_;
    params.balanceCopyRows = balanceCopyRows_;
    params.balanceLocalMin = balanceLocalMin_;
    params.balanceMultiSlice = balanceMultiSlice_;
    params.balanceConcentrate = balanceConcentrate_;
    params.balanceCapPermille = balanceCapPermille_;
    params.balanceGatePermille = balanceGatePermille_;
    params.laneCountDispatch = laneCountDispatch_;
    params.laneCountCombine = laneCountCombine_;
    params.laneGmMask = laneGmMask_;
    params.swigluLimit = swigluLimit_;
    params.w2 = w2Offload_;
    params.aivNum = static_cast<uint32_t>(aivNum);
    // Prof ring base arrives via tiling (AIC cannot deref epMetaGM); lanes are derived on device.
    params.profBuf = profBuf_;
    params.profTracePerCore = profTracePerCore_;
    params.dataOpType = dataOpType_;
    params.shmemId = shmemId_;
    params.weightUdma = weightUdma_;
    params.combineRelayEnabled = combineRelayEnabled_;
    // Shared-expert fusion (approach B): int8 on A3, MX fp8 on A5; 0/nullptr disables it.
    params.sharedExpert = sharedExpert_;
    params.sharedW1 = sharedW1GM_;
    params.sharedS1 = sharedS1GM_;
    params.sharedW2 = sharedW2GM_;
    params.sharedS2 = sharedS2GM_;
    // MX: SetMMLayoutTransform now lives in the official block constructor.
    MatmulKernel kernel(params);
    kernel(params);
}

} // namespace ZbalCam
#endif // ZBAL_KERNEL_DISPATCH_FFN_COMBINE_H
