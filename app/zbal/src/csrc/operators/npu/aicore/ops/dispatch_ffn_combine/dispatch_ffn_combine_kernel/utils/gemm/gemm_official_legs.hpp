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

#ifndef DISPATCH_FFN_COMBINE_GEMM_OFFICIAL_LEGS_HPP
#define DISPATCH_FFN_COMBINE_GEMM_OFFICIAL_LEGS_HPP

// GEMM legs over catlass' official dav-3510 components: the W4A8 AIV weight prologue and the official int8 GMM1/GMM2.
#include "dispatch_ffn_combine_kernel/utils/common/const_args.hpp"
// The W4A8 prologue prices each produced L1B tile, so the trace macros must be declared before this header's users.
#include "zbal_kernel_trace.h"
#include "gemm_configs.hpp"
#if defined(ZBAL_ASCEND_NPU_A5)
// A5-only: the two-stage prologue carries the 3510 micro-API FP4 cast, so the A3 build must not see it.
#include "w4a8_l1b_prologue.hpp"
#endif
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "dispatch_ffn_combine_kernel/utils/common/swiglu_chunks.hpp"

namespace Catlass::Gemm::Kernel {
namespace official {

// Keeps the element types (half, float8_e4m3_t, ...) independent of the includer's using-directives.
using namespace AscendC;

template <class Kernel>
struct Legs {
    using Params = typename Kernel::Params;
    using L1Shape = typename Kernel::L1TileShape;
    using Scheduler = typename Kernel::BlockScheduler;

    // Official int8 bundle (example-48 shapes; 256x256x256 L1 = 256KB A + 256KB B (+2KB quant) in 512KB L1).
    using OffI8Arch = Arch::Ascend950;
    using OffI8TileCopy = Gemm::Tile::PackedTileCopyTla<OffI8Arch, int8_t, layout::RowMajor, int8_t, layout::zN,
                                                        half, layout::RowMajor, void, false,
                                                        Gemm::Tile::ScaleGranularity::PER_CHANNEL>;
    using OffI8Dispatch = Gemm::MmadDequant<OffI8Arch, true, false>;
    using OffI8L1 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<256>>;
    using OffI8L0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<64>>;
    using OffI8Block =
        Gemm::Block::BlockMmadTla<OffI8Dispatch, OffI8L1, OffI8L0, int8_t, int8_t, half, void, OffI8TileCopy>;
    static constexpr uint32_t OFFICIAL_INT8_TILE_M = 256;
    static constexpr uint32_t OFFICIAL_INT8_TILE_N = 256;
    // GMM2 tile M128 x N256 x K512 (L0 K=128): keeps the 128x256 grid the AIV combine mirrors, halves L1->L0 steps.
    using OffI8Gmm2L1 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<512>>;
    using OffI8Gmm2L0 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<128>>;
    using OffI8Gmm2Block =
        Gemm::Block::BlockMmadTla<OffI8Dispatch, OffI8Gmm2L1, OffI8Gmm2L0, int8_t, int8_t, half, void,
                                  OffI8TileCopy>;

#if defined(ZBAL_ASCEND_NPU_A5)
    // A5 MMAD cannot read packed FP4 weights, so the AIV expands each slab into E4M3 payload + e8m0 scales.
    // Prefill ships the payload in CATLASS K32 x N16 fractals (Weight4BitnZ, mega-moe parity): the prologue then
    // only does the lane-wise FP4->E4M3 cast, skipping the ND per-N interleave, and runs two L1B stages so that
    // cast overlaps the AIC MMAD of the previous chunk. Decode keeps the ND ABI and catlass' one-stage prologue.
    template <class PackedLayout>
    static CATLASS_DEVICE uint32_t PrologueMxFp4Weight(Kernel &kernel, Params const &kParams, uint16_t profPhase,
                                                       uint32_t &stageCursor, GM_ADDR ptrB, uint32_t rows,
                                                       uint32_t k, uint32_t n, uint32_t startCore)
    {
        if (rows == 0) {
            return 0;
        }
        static_assert(!std::is_same_v<PackedLayout, layout::Weight4BitnZ> ||
                          (L1Shape::N % 16 == 0 && L1Shape::K % 64 == 0),
                      "Weight4BitnZ requires N%16==0 and K%64==0");
        using Config = W4A8Gemm;
        using L1 = Config::L1<L1Shape>;
        using Scale = float8_e8m0_t;
        auto scaleA = tla::MakeMxScaleLayout<Scale, layout::RowMajor, false>(L1Shape::M, 8U);
        auto scaleB = tla::MakeMxScaleLayout<Scale, layout::ColumnMajor, true>(8U, 256U);
        using Copy = Config::Copy<decltype(scaleA), decltype(scaleB), PackedLayout>;
        auto &offResource = reinterpret_cast<Arch::Resource<Config::Arch> &>(kernel.resource);
        auto layoutB = tla::MakeLayout<Config::B, PackedLayout>(k, n);
        AscendC::GlobalTensor<Config::B> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ Config::B *>(ptrB));
        // Foreign slots were just written through MTE3; do not read stale L2 lines.
        gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        auto tensorB = tla::MakeTensor(gmB, layoutB, Arch::PositionGM{});
        Scheduler scheduler;
        scheduler.Update(GemmCoord{rows, n, k}, MakeCoord(L1Shape::M, L1Shape::N));
        const uint32_t block = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        const uint32_t blocks = AscendC::GetBlockNum();
        const uint32_t loops = scheduler.GetCoreLoops();
        const uint32_t first = ((block < startCore) ? block + blocks : block) - startCore;
        if constexpr (std::is_same_v<PackedLayout, layout::Weight4BitnZ>) {
            static_assert(Kernel::kW4L1BStages == 2, "the nZ payload is produced with two L1B stages");
            using Prologue = Gemm::Block::W4A8NzTwoStagePrologue<
                Config::Arch, Kernel::kW4L1BStages, Gemm::GemmType<Config::B, PackedLayout>,
                Gemm::GemmType<Config::A, layout::nZ>, L1, Copy>;
            typename Prologue::Params prologueParams{L1{}, layoutB, false, offResource};
            Prologue prologue(prologueParams);
            // The AIC's buffer index keeps rolling across tiles, so each tile starts where the previous one ended.
            const uint32_t chunksPerTile = Prologue::ChunksPerTile(k);
            uint32_t stage = stageCursor;
            // Repeated M tiles consume repeated B tiles too; both subblocks produce each tile.
            for (uint32_t i = first; i < loops; i += blocks) {
                const auto coord = scheduler.GetBlockCoord(i);
                const auto shape = scheduler.GetActualBlockShape(coord);
                auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0, coord.n() * L1Shape::N),
                                          tla::MakeShape(k, shape.n()));
                zbal::ZBAL_PROF_START_LANE(kParams.profBuf, kParams.profTracePerCore, kernel.ProfLane(), profPhase);
                prologue(tileB, shape, prologueParams, stage);
                zbal::ZBAL_PROF_STOP_LANE(kParams.profBuf, kParams.profTracePerCore, kernel.ProfLane(), profPhase);
                stage = (stage + chunksPerTile) % Kernel::kW4L1BStages;
            }
            stageCursor = stage;
        } else {
            using Prologue = Gemm::Block::BlockPrologue<
                Gemm::MxA8W4Prologue<Config::Arch, Kernel::kW4L1BStages>, Gemm::GemmType<Config::B, PackedLayout>,
                Gemm::GemmType<Config::A, layout::nZ>, L1, Copy>;
            static_assert(Kernel::kW4L1BStages == 1, "the ND payload keeps the vendor single-stage UB layout");
            typename Prologue::Params prologueParams{L1{}, layoutB, false, offResource};
            Prologue prologue(prologueParams);
            for (uint32_t i = first; i < loops; i += blocks) {
                const auto coord = scheduler.GetBlockCoord(i);
                const auto shape = scheduler.GetActualBlockShape(coord);
                auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0, coord.n() * L1Shape::N),
                                          tla::MakeShape(k, shape.n()));
                zbal::ZBAL_PROF_START_LANE(kParams.profBuf, kParams.profTracePerCore, kernel.ProfLane(), profPhase);
                prologue(tileB, shape, prologueParams);
                zbal::ZBAL_PROF_STOP_LANE(kParams.profBuf, kParams.profTracePerCore, kernel.ProfLane(), profPhase);
            }
        }
        return loops;
    }

    // Group/row ranges come from the balance planner: PlanWeightBase / PlanSlabIdx pick local slabs or prefetch slots.
    static CATLASS_DEVICE void ProduceW4A8Weight(Kernel &kernel, Params const &params, uint32_t group,
                                                 bool secondGemm, uint32_t rowBase, uint32_t &startCore)
    {
        uint32_t rows = kernel.PlanGroupM(params, group);
        rows = rowBase >= params.maxOutputSize ? 0 : min(rows, params.maxOutputSize - rowBase);
        const uint32_t eid = kernel.PlanExpert(params, group);
        const int32_t slot = kernel.PlanSlot(params, group);
        const uint32_t k = secondGemm ? params.problemShape.n() / 2 : params.problemShape.k();
        const uint32_t n = secondGemm ? params.problemShape.k() : params.problemShape.n();
        auto base = reinterpret_cast<__gm__ uint8_t *>(kernel.PlanWeightBase(params, slot, secondGemm ? 2 : 0));
        base += static_cast<uint64_t>(kernel.PlanSlabIdx(params, eid, slot)) * n * (k / 2);
        // W13 and W2 follow the same ABI per scenario: prefill nZ fractals, decode ND.
        using W4Layout = std::conditional_t<Kernel::ScenarioPolicy::kPrefill, layout::Weight4BitnZ,
                                            layout::ColumnMajor>;
        // One producer span per L1B tile so the trace can price the FP4 unpack against the AIC's GMM work.
        const uint16_t profPhase = secondGemm ? ZBAL_PROF_DFC_W4A8_L1B_W2 : ZBAL_PROF_DFC_W4A8_L1B_W1;
        // The AIC block's L1B buffer index rolls across a whole GMM, so the producer continues the same index
        // across groups; W13 and W2 own one cursor each because each GMM owns its own block.
        uint32_t &stageCursor = kernel.w4a8L1bStage_[secondGemm ? 1 : 0];
        const uint32_t loops =
            PrologueMxFp4Weight<W4Layout>(kernel, params, profPhase, stageCursor, base, rows, k, n, startCore);
        startCore = (startCore + loops) % AscendC::GetBlockNum();
    }
#endif // ZBAL_ASCEND_NPU_A5

    // Per-group tile loop (GMM1/GMM2 int8); `isGmm2` marks the GMM2 pass whose combine reads C2 from another block.
    template <class OffBlockT>
    static CATLASS_DEVICE void Int8TileLoop(OffBlockT &offBlock, GemmCoord problemShape, __gm__ int8_t *aRows,
                                            __gm__ int8_t *bSlab, __gm__ uint64_t *qScale, __gm__ half *cSlab,
                                            bool bypassL2, uint32_t coreIdx, uint32_t coreNum,
                                            uint32_t &startCoreIdx, bool isGmm2,
                                            uint32_t tileM, uint32_t tileN, int32_t expertPerRank = 0,
                                            bool bypassA = false)
    {
        const uint32_t mTotal = problemShape.m();
        const uint32_t nTotal = problemShape.n();
        const uint32_t kTotal = problemShape.k();
        AscendC::GlobalTensor<int8_t> ogmB;
        ogmB.SetGlobalBuffer(bSlab);
        AscendC::GlobalTensor<uint64_t> ogmQ;
        ogmQ.SetGlobalBuffer(qScale);
        if (bypassL2) {
            // Bypass L2 when requested by the caller.
            ogmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            ogmQ.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        AscendC::GlobalTensor<int8_t> ogmA;
        ogmA.SetGlobalBuffer(aRows);
        if (bypassA) {
            // Shared A was just MTE3-written by the AIV quant/SwiGLU; bypass L2 so no stale line is read back.
            ogmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        AscendC::GlobalTensor<half> ogmC;
        ogmC.SetGlobalBuffer(cSlab);
        // Combine reader sits on another block and sees only GM, so the fixpipe write bypasses this AIC's L2.
        if (isGmm2) {
            ogmC.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        auto layoutA = tla::MakeLayout(tla::MakeShape(mTotal, kTotal), tla::MakeStride(kTotal, tla::Int<1>{}));
        auto tA = tla::MakeTensor(ogmA, layoutA, Arch::PositionGM{});
        auto tB =
            tla::MakeTensor(ogmB, tla::MakeLayout<int8_t, layout::zN>(kTotal, nTotal), Arch::PositionGM{});
        auto tQ = tla::MakeTensor(ogmQ, tla::MakeLayout(nTotal), Arch::PositionGM{});
        auto tC = tla::MakeTensor(ogmC, tla::MakeLayout<half, layout::RowMajor>(mTotal, nTotal), Arch::PositionGM{});

        Scheduler blockScheduler;
        blockScheduler.Update(problemShape, MakeCoord(tileM, tileN));
        const uint32_t coreLoops = blockScheduler.GetCoreLoops();
        const uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
        for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actual = blockScheduler.GetActualBlockShape(blockCoord);
            const uint32_t mOff = blockCoord.m() * tileM;
            const uint32_t nOff = blockCoord.n() * tileN;
            auto tbA = tla::GetTile(tA, tla::MakeCoord(mOff, 0), tla::MakeShape(actual.m(), kTotal));
            auto tbB = tla::GetTile(tB, tla::MakeCoord(0, nOff), tla::MakeShape(kTotal, actual.n()));
            auto tbQ = tla::GetTile(tQ, tla::MakeCoord(nOff), tla::MakeShape(actual.n()));
            auto tbC = tla::GetTile(tC, tla::MakeCoord(mOff, nOff), tla::MakeShape(actual.m(), actual.n()));
            offBlock(tbA, tbB, tbC, GemmCoord{actual.m(), actual.n(), kTotal}, {}, tbQ, 1.0f);
        }
        startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
    }

    // Official-path GEMM1 for int8 TUs: per-expert group loop, AIV pull wait, GMM1->SwiGLU granularity/final notify.
    static CATLASS_DEVICE void Gmm1OfficialInt8(Kernel &kernel, Params const &params, uint32_t coreIdx,
                                                uint32_t coreNum, uint32_t &syncGroupIdx)
    {
        static_assert(std::is_same_v<typename Kernel::ElementA, int8_t> &&
                          std::is_same_v<typename Kernel::ElementB, int8_t>,
                      "Gmm1OfficialInt8 is the int8-TU-only official path");
        // Reuses kernel-entry Arch::Resource: one per AIC half, reservations cover this block's L1/L0 needs.
        Arch::Resource<OffI8Arch> &offResource = reinterpret_cast<Arch::Resource<OffI8Arch> &>(kernel.resource);
        OffI8Block offBlock(offResource);

        const uint32_t nTotal = params.problemShape.n();
        const uint32_t kTotal = params.problemShape.k();
        int64_t gmGroupOffsetC = 0;
        int64_t preCurrentmSum = 0;
        uint32_t startCoreIdx1 = 0;
        const uint32_t groups1 = kernel.PlanGroupCount(params);
        const uint32_t nChunks = SwiGLUChunkCount(groups1);
        uint32_t chunkBounds[DFC_SWIGLU_CHUNKS] = {};
        uint32_t chunkCursor = 0;
        kernel.SwiGLUBounds(params, groups1, nChunks, chunkBounds);
        for (uint32_t groupIdx = 0; groupIdx < groups1; ++groupIdx) {
            uint32_t currentM = kernel.PlanGroupM(params, groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM >= params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }
            // wait current group dispatch done
            kernel.Gmm1WaitGroups(params, groupIdx, syncGroupIdx);
            // A = pull-gathered dense-K rows; B = zN int8 slab + per-column u64 scale; C fp16 feeds the AIV SwiGLU.
            const uint32_t eid1 = kernel.PlanExpert(params, groupIdx);
            const int32_t slot1 = kernel.PlanSlot(params, groupIdx);
            const uint64_t w1Base1 = kernel.PlanWeightBase(params, slot1, 0);
            const uint64_t s1Base1 = kernel.PlanWeightBase(params, slot1, 1);
            const int64_t slab1 = kernel.PlanSlabIdx(params, eid1, slot1);
            Int8TileLoop(offBlock, GemmCoord{currentM, nTotal, kTotal},
                         reinterpret_cast<__gm__ int8_t *>(kernel.workspaceInfo.ptrA) + preCurrentmSum * kTotal,
                         reinterpret_cast<__gm__ int8_t *>(w1Base1) + slab1 * kTotal * nTotal,
                         reinterpret_cast<__gm__ uint64_t *>(s1Base1) + slab1 * nTotal,
                         reinterpret_cast<__gm__ half *>(kernel.workspaceInfo.ptrC) + gmGroupOffsetC,
                         slot1 >= 0 || currentM <= OFFICIAL_INT8_TILE_M, coreIdx, coreNum, startCoreIdx1, false,
                         OFFICIAL_INT8_TILE_M, OFFICIAL_INT8_TILE_N);
            AscendC::PipeBarrier<PIPE_ALL>();
            while (SwiGLURelease(chunkBounds, nChunks, groupIdx + 1, chunkCursor)) {
                // notify swiglu that this chunk's output is retired
                kernel.ReleaseSwiglu(params, chunkCursor - 1);
            }
            preCurrentmSum += currentM;
            gmGroupOffsetC += static_cast<int64_t>(currentM) * nTotal;
        }

        // already waited in preview for-loop, confirm again here
        kernel.Gmm1WaitGroups(params, groups1 - 1, syncGroupIdx);
        kernel.ReleaseSwiglu(params, nChunks - 1);
    }

    // Official-path GEMM2 (int8 TUs): A rows are SwiGLU-requantized int8 (DENSE k2 stride); catches up the combine.
    static CATLASS_DEVICE void Gmm2OfficialInt8(Kernel &kernel, Params const &params)
    {
        static_assert(std::is_same_v<typename Kernel::ElementA, int8_t> &&
                          std::is_same_v<typename Kernel::ElementB, int8_t>,
                      "Gmm2OfficialInt8 is the int8-TU-only official path");
        Arch::Resource<OffI8Arch> &offResource = reinterpret_cast<Arch::Resource<OffI8Arch> &>(kernel.resource);
        OffI8Gmm2Block offBlock(offResource);

        const uint32_t nTotal = params.problemShape.k();     // GEMM2 N = hidden
        const uint32_t kTotal = params.problemShape.n() / 2; // GEMM2 K = ffn/2
        const uint32_t groups2 = kernel.PlanGroupCount(params);
        // SwiGLU chunk bounds; each group waits for the chunk its A rows and its C2-over-C write reach.
        const uint32_t nChunks2 = SwiGLUChunkCount(groups2);
        uint32_t chunkRow2[DFC_SWIGLU_CHUNKS + 1];
        kernel.SwiGLUChunkRows(params, groups2, nChunks2, chunkRow2);
        uint32_t swigluChunk2 = 0;
        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetC = 0;
        int64_t preCurrentmSum = 0;
        uint32_t startCoreIdx = 0;
        for (uint32_t groupIdx = 0; groupIdx < groups2; ++groupIdx) {
            uint32_t currentM = kernel.PlanGroupM(params, groupIdx);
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
            kernel.WaitSwigluChunk(params, static_cast<uint32_t>(needRow), chunkRow2, nChunks2, swigluChunk2);
            const int32_t slot2 = kernel.PlanSlot(params, groupIdx);
            if (Kernel::W2OffloadOn(params) && params.w2.UseSlot(groupIdx, slot2, groups2)) {
                kernel.W2WaitArrive(params, groupIdx);
            }
            const bool singleMTile = currentM <= L1Shape::M;
            const auto weights = kernel.ResolveGmm2Weights(params, groupIdx, groups2);
            Int8TileLoop(offBlock, GemmCoord{currentM, nTotal, kTotal},
                         reinterpret_cast<__gm__ int8_t *>(kernel.workspaceInfo.ptrPermutedToken) + gmGroupOffsetA,
                         reinterpret_cast<__gm__ int8_t *>(weights.w2) + weights.slab * kTotal * nTotal,
                         reinterpret_cast<__gm__ uint64_t *>(weights.s2) + weights.slab * nTotal,
                         reinterpret_cast<__gm__ half *>(kernel.workspaceInfo.ptrC2) + gmGroupOffsetC,
                         singleMTile, kernel.coreIdx, kernel.coreNum, startCoreIdx, true,
                         L1Shape::M, L1Shape::N, params.expertPerRank);
            kernel.ReleaseGmm2Group(params, groupIdx, currentM != 0);
            preCurrentmSum += currentM;
            gmGroupOffsetA += static_cast<int64_t>(currentM) * kTotal;
            gmGroupOffsetC += static_cast<int64_t>(currentM) * nTotal;
        }
    }
};

} // namespace official
} // namespace Catlass::Gemm::Kernel

#endif // DISPATCH_FFN_COMBINE_GEMM_OFFICIAL_LEGS_HPP
