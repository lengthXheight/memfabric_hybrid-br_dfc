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

// GEMM legs built on catlass' official dav-3510 components (BlockMmadTla / MmadDequant / BlockPrologue)
// instead of the legacy zbal BlockMmad:
//   - the W4A8 AIV weight prologue (packed FP4 -> E4M3 payload + e8m0 scales into the prefetch slot);
//   - the official int8 GMM1/GMM2 (example-48 wiring, per-channel fixpipe dequant).
// The split axis is the component set, not the chip: int8 quantizes on A3 too, but A3 runs the legacy
// 2201 BlockMmad chain inside the kernel class - only the dav-3510 pass takes these legs.
// Both drive the kernel instance's private state (resource, workspace views, core identity, the plan
// and wait helpers), so they take the owner as `Kernel &` and the kernel befriends this template.
// The merged-image/A3 build never includes this file; the dav-3510 TUs reach it like any component.
#include "const_args.hpp"
#include "gemm_configs.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Kernel {
namespace official {

// Keeps the element types (half, float8_e4m3_t, ...) independent of the includer's using-directives.
using namespace AscendC;

template <class Kernel>
struct Legs {
    using Params = typename Kernel::Params;
    using L1Shape = typename Kernel::L1TileShape;
    using Scheduler = typename Kernel::BlockScheduler;

    // Official int8 bundle (example-48 exact shapes; L1 256x256x256 int8 = 256KB A + 256KB B
    // (+2KB quant) within the 512KB Ascend950 L1).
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
    // GMM2 tile: M128 x N256 x K512 (L0 K=128). Keeps the 128x256 scheduler grid so the AIV catch-up
    // partition is unchanged, while K=512 halves the L1->L0 steps. k2 not divisible by 512 just ends on
    // a short K step.
    using OffI8Gmm2L1 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<512>>;
    using OffI8Gmm2L0 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<128>>;
    using OffI8Gmm2Block =
        Gemm::Block::BlockMmadTla<OffI8Dispatch, OffI8Gmm2L1, OffI8Gmm2L0, int8_t, int8_t, half, void,
                                  OffI8TileCopy>;

#if defined(ZBAL_ASCEND_NPU_A5)
    // The A5 MMAD has no path to read packed FP4 weights, so the AIV half unpacks the group's weight
    // slab into the shared prefetch slot as E4M3 payload + e8m0 scales before the AIC consumes it.
    // Configuration (W4A8Gemm) lives in utils/gemm_configs.hpp.
    static CATLASS_DEVICE uint32_t PrologueMxFp4Weight(Kernel &kernel, GM_ADDR ptrB, uint32_t rows, uint32_t k,
                                                       uint32_t n, uint32_t startCore)
    {
        if (rows == 0) {
            return 0;
        }
        using Config = W4A8Gemm;
        using Scale = float8_e8m0_t;
        auto scaleA = tla::MakeMxScaleLayout<Scale, layout::RowMajor, false>(128U, 8U);
        auto scaleB = tla::MakeMxScaleLayout<Scale, layout::ColumnMajor, true>(8U, 256U);
        using Copy = Config::Copy<decltype(scaleA), decltype(scaleB)>;
        using Prologue = Gemm::Block::BlockPrologue<
            Gemm::MxA8W4Prologue<Config::Arch, 1>, Gemm::GemmType<Config::B, layout::ColumnMajor>,
            Gemm::GemmType<Config::A, layout::nZ>, Config::L1, Copy>;
        auto &offResource = reinterpret_cast<Arch::Resource<Config::Arch> &>(kernel.resource);
        auto layoutB = tla::MakeLayout<Config::B, layout::ColumnMajor>(k, n);
        typename Prologue::Params prologueParams{Config::L1{}, layoutB, false, offResource};
        Prologue prologue(prologueParams);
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
        // Repeated M tiles consume repeated B tiles too; both subblocks produce each tile.
        for (uint32_t i = first; i < loops; i += blocks) {
            const auto coord = scheduler.GetBlockCoord(i);
            const auto shape = scheduler.GetActualBlockShape(coord);
            auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0, coord.n() * L1Shape::N),
                                     tla::MakeShape(k, shape.n()));
            prologue(tileB, shape, prologueParams);
        }
        return loops;
    }

    // Group/row ranges come from the balance planner: PlanWeightBase / PlanSlabIdx pick local slabs for
    // home experts and prefetch slots for foreign ones.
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
        const uint32_t loops = PrologueMxFp4Weight(kernel, base, rows, k, n, startCore);
        startCore = (startCore + loops) % AscendC::GetBlockNum();
    }
#endif // ZBAL_ASCEND_NPU_A5

    // Per-group tile loop shared by Gmm1OfficialInt8 / Gmm2OfficialInt8: builds the A (RowMajor dense-K
    // rows) / B (zN slab) / C (fp16) / quant (u64 per-column) GM tensors and walks the BlockScheduler
    // partition. catchUpIdx non-null adds the GMM2 combine catch-up (flag base 0, one round per group)
    // from each core's last tile - see Gmm2OfficialMx. The scheduler tile is explicit: GMM2 must hand
    // the same partition the AIV CombineV2 waits on (L1Shape), while GMM1 has no such consumer and
    // keeps the 256-row shape.
    template <class OffBlockT>
    static CATLASS_DEVICE void Int8TileLoop(OffBlockT &offBlock, GemmCoord problemShape, __gm__ int8_t *aRows,
                                            __gm__ int8_t *bSlab, __gm__ uint64_t *qScale, __gm__ half *cSlab,
                                            bool bypassL2, uint32_t coreIdx, uint32_t coreNum,
                                            uint32_t &startCoreIdx, int32_t *catchUpIdx, uint32_t catchUpGroup,
                                            uint32_t tileM, uint32_t tileN, int32_t expertPerRank = 0)
    {
        const uint32_t mTotal = problemShape.m();
        const uint32_t nTotal = problemShape.n();
        const uint32_t kTotal = problemShape.k();
        AscendC::GlobalTensor<int8_t> ogmB;
        ogmB.SetGlobalBuffer(bSlab);
        AscendC::GlobalTensor<uint64_t> ogmQ;
        ogmQ.SetGlobalBuffer(qScale);
        if (bypassL2) {
            // Slot tensors are freshly MTE3-written by the AIV loader - bypass L2
            // on the AIC read (same stale-line hazard the legacy path covers with
            // its SetL2CacheHint calls).
            ogmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            ogmQ.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        AscendC::GlobalTensor<int8_t> ogmA;
        ogmA.SetGlobalBuffer(aRows);
        AscendC::GlobalTensor<half> ogmC;
        ogmC.SetGlobalBuffer(cSlab);
        // Same cross-block visibility contract as Gmm2OfficialMx's C: the combine
        // reader sits on another block and only sees GM, so the fixpipe write must
        // bypass this AIC's L2.
        if (catchUpIdx != nullptr) {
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
        if (catchUpIdx != nullptr && startLoopIdx < coreLoops) {
            // Round-ordered catch-up: retire the FIX pipe and rendezvous all AIC
            // cores before releasing the round - one flag id carries 15 rounds, so
            // a fast core's later-round set could otherwise satisfy the combine
            // wait for this round before a straggler's fixpipe lands (zero C2
            // rows read).  Mirrors Gmm2OfficialMx; the group loop runs on every
            // AIC core, so the SyncAll cannot deadlock.
            AscendC::PipeBarrier<PIPE_FIX>();
            AscendC::SyncAll<true>();
            for (; *catchUpIdx <= static_cast<int32_t>(catchUpGroup); (*catchUpIdx)++) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(ZBAL_CATCHUP_ID_BASE +
                                                         (*catchUpIdx) / CROSS_CORE_FLAG_MAX_SET_COUNT);
            }
        }
        startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
    }

    // Official-path GEMM1 for the int8 TUs (mirror of Gmm1OfficialMx): per-expert group loop, AIV pull
    // wait and the C2V granularity / final notifications; only the GEMM call swaps to the int8 block.
    static CATLASS_DEVICE void Gmm1OfficialInt8(Kernel &kernel, Params const &params, uint32_t coreIdx,
                                                uint32_t coreNum, uint16_t &syncgmmIdx, uint32_t &syncGroupIdx)
    {
        static_assert(std::is_same_v<typename Kernel::ElementA, int8_t> &&
                          std::is_same_v<typename Kernel::ElementB, int8_t>,
                      "Gmm1OfficialInt8 is the int8-TU-only official path");
        // Same resource reuse as Gmm1OfficialMx: the kernel-entry member is the
        // single Arch::Resource for the whole AIC half (identical member layout,
        // reservations cover this block's L1/L0A/L0B/L0C needs).
        Arch::Resource<OffI8Arch> &offResource = reinterpret_cast<Arch::Resource<OffI8Arch> &>(kernel.resource);
        OffI8Block offBlock(offResource);

        const uint32_t nTotal = params.problemShape.n();
        const uint32_t kTotal = params.problemShape.k();
        int64_t gmGroupOffsetC = 0;
        int64_t preCurrentmSum = 0;
        uint32_t startCoreIdx1 = 0;
        const uint32_t groups1 = kernel.PlanGroupCount(params);
        const uint32_t gran1 = groups1 - 1;
        for (uint32_t groupIdx = 0; groupIdx < groups1; ++groupIdx) {
            uint32_t currentM = kernel.PlanGroupM(params, groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM >= params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }
            // wait current group dispatch done
            kernel.Gmm1WaitGroups(params, groupIdx, syncgmmIdx, syncGroupIdx);
            // A = pull-gathered rows at the ptrA ws region (dense K stride);
            // B = this expert's zN-packed int8 slab, quant = the per-column u64
            // scale; C fp16 raw-per-channel-dequantized, consumed by the AIV SwiGLU.
            // B base follows the plan entry: local slab for home experts, prefetch
            // slot for foreign entries (identity path reproduces groupIdx exactly).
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
                         slot1 >= 0 || currentM <= OFFICIAL_INT8_TILE_M, coreIdx, coreNum, startCoreIdx1, nullptr,
                         0, OFFICIAL_INT8_TILE_M, OFFICIAL_INT8_TILE_N);
            AscendC::PipeBarrier<PIPE_ALL>();
            if ((groupIdx + 1) == gran1 && (groupIdx + 1 < groups1)) {
                // notify swiglu to process first gran1 groups output
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(SYNCFLAGC2V);
            }
            preCurrentmSum += currentM;
            gmGroupOffsetC += static_cast<int64_t>(currentM) * nTotal;
        }

        // already waited in preview for-loop, confirm again here
        kernel.Gmm1WaitGroups(params, groups1 - 1, syncgmmIdx, syncGroupIdx);
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(SYNCFLAGC2V);
    }

    // Official-path GEMM2 for the int8 TUs (mirror of Gmm2OfficialMx): A rows are the
    // SwiGLU-requantized int8 rows in gmPermutedToken (DENSE k2 row stride - the int8 epilogue writes
    // them densely, unlike the fp8 512B-padded stride); per-group combine catch-up rides flag base 0
    // exactly like the legacy/MX schedule the AIV CombineV2 wait consumes.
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
        const uint32_t gran2 = groups2 - 1;
        uint32_t lastDequantExpertNum = groups2;
        if (gran2 < groups2) {
            lastDequantExpertNum = groups2 - gran2;
        }
        int32_t syncGroupIdx2 = 0;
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
            // wait second swiglu done in last-2 gmm2 group
            if (groups2 > lastDequantExpertNum && groupIdx + 1 == groups2 - lastDequantExpertNum) {
                kernel.Gmm2WaitSwiglu(params);
            }
            const uint32_t eid2 = kernel.PlanExpert(params, groupIdx);
            const int32_t slot2 = kernel.PlanSlot(params, groupIdx);
            const uint64_t w2Base2 = kernel.PlanWeightBase(params, slot2, 2);
            const uint64_t s2Base2 = kernel.PlanWeightBase(params, slot2, 3);
            const int64_t slab2 = kernel.PlanSlabIdx(params, eid2, slot2);
            Int8TileLoop(offBlock, GemmCoord{currentM, nTotal, kTotal},
                         reinterpret_cast<__gm__ int8_t *>(kernel.workspaceInfo.ptrPermutedToken) + gmGroupOffsetA,
                         reinterpret_cast<__gm__ int8_t *>(w2Base2) + slab2 * kTotal * nTotal,
                         reinterpret_cast<__gm__ uint64_t *>(s2Base2) + slab2 * nTotal,
                         reinterpret_cast<__gm__ half *>(kernel.workspaceInfo.ptrC2) + gmGroupOffsetC,
                         slot2 >= 0 || currentM <= L1Shape::M, kernel.coreIdx, kernel.coreNum, startCoreIdx,
                         &syncGroupIdx2, groupIdx, L1Shape::M, L1Shape::N, params.expertPerRank);
            preCurrentmSum += currentM;
            gmGroupOffsetA += static_cast<int64_t>(currentM) * kTotal;
            gmGroupOffsetC += static_cast<int64_t>(currentM) * nTotal;
        }
    }
};

} // namespace official
} // namespace Catlass::Gemm::Kernel

#endif // DISPATCH_FFN_COMBINE_GEMM_OFFICIAL_LEGS_HPP
