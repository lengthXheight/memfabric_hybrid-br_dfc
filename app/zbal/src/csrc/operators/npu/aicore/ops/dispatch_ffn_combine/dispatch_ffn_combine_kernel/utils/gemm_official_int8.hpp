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

/* A5 int8 official dav-3510 GEMM - CLASS-BODY FRAGMENT of
 * DispatchFFNCombineKernel (included inside the class, only under
 * CATLASS_ARCH == 3510; the merged-image/A3 build never parses this file).
 *
 * Decoupling contract: the legacy GMM1/GMM2 below and the whole 2201 regime
 * stay byte-identical for A3; the int8 dav-3510 route lives exclusively in
 * this fragment + the FKL leg (app/zbal/fkl, host gate ZBAL_DFC_INT8_FKL).
 *
 * GEMM wiring copies catlass example
 * 48_ascend950_grouped_matmul_slice_m_per_tensor_per_channel_dequant:
 * plain int8 Mmad (MmadDequant) over the EXISTING zN-packed int8 weights
 * (zN->zN GM->L1 copy), with the per-channel u64 scale applied by the
 * fixpipe L0C->GM write (VDEQF16) - the same gmC contract the legacy
 * BlockMmad produced, so the AIV epilogues are unchanged. Group loop /
 * AIV handshake / C2V protocol mirror Gmm1OfficialMx / Gmm2OfficialMx.
 */

// Component bundle (example-48 exact shapes; L1 256x256x256 int8 = 256KB
// A + 256KB B (+2KB quant) within the 512KB Ascend950 L1).
using OffI8Arch = Arch::Ascend950;
using OffI8TileCopy =
    Gemm::Tile::PackedTileCopyTla<OffI8Arch, int8_t, Catlass::layout::RowMajor, int8_t, Catlass::layout::zN, half,
                                  Catlass::layout::RowMajor, void, false, Gemm::Tile::ScaleGranularity::PER_CHANNEL>;
using OffI8Dispatch = Gemm::MmadDequant<OffI8Arch, true, false>;
using OffI8L1 = tla::Shape<Int<256>, Int<256>, Int<256>>;
using OffI8L0 = tla::Shape<Int<256>, Int<256>, Int<64>>;
using OffI8Block =
    Catlass::Gemm::Block::BlockMmadTla<OffI8Dispatch, OffI8L1, OffI8L0, int8_t, int8_t, half, void, OffI8TileCopy>;
static constexpr uint32_t OFFICIAL_INT8_TILE_M = 256;
static constexpr uint32_t OFFICIAL_INT8_TILE_N = 256;

// GMM2 tile: M128 x N256 x K512 (L0 K=128). Keeps the 128x256 scheduler grid
// so the AIV catch-up partition is unchanged, while K=512 halves the L1->L0
// steps. k2 not divisible by 512 just ends on a short K step.
using OffI8Gmm2L1 = tla::Shape<Int<128>, Int<256>, Int<512>>;
using OffI8Gmm2L0 = tla::Shape<Int<128>, Int<256>, Int<128>>;
using OffI8Gmm2Block =
    Catlass::Gemm::Block::BlockMmadTla<OffI8Dispatch, OffI8Gmm2L1, OffI8Gmm2L0, int8_t, int8_t, half, void,
                                       OffI8TileCopy>;

// Per-group tile loop shared by Gmm1OfficialInt8 / Gmm2OfficialInt8: builds the
// A (RowMajor dense-K rows) / B (zN slab) / C (fp16) / quant (u64 per-column)
// GM tensors and walks the BlockScheduler partition. catchUpIdx non-null adds
// the GMM2 combine catch-up (flag base 0, one round per group) from each core's
// last tile - see Gmm2OfficialMx.  The scheduler tile is explicit: GMM2 must
// hand the same partition the AIV CombineV2 waits on (L1TileShape), while GMM1
// has no such consumer and keeps the 256-row shape.
template <class OffBlockT>
CATLASS_DEVICE void OfficialInt8TileLoop(OffBlockT &offBlock, GemmCoord problemShape, __gm__ int8_t *aRows,
                                         __gm__ int8_t *bSlab, __gm__ uint64_t *qScale, __gm__ half *cSlab,
                                         bool bypassL2, uint32_t coreIdx, uint32_t coreNum, uint32_t &startCoreIdx,
                                         int32_t *catchUpIdx, uint32_t catchUpGroup, uint32_t tileM, uint32_t tileN,
                                         int32_t expertPerRank = 0)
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
    auto tA = tla::MakeTensor(ogmA, tla::MakeLayout(tla::MakeShape(mTotal, kTotal), tla::MakeStride(kTotal, Int<1>{})),
                              Arch::PositionGM{});
    auto tB = tla::MakeTensor(ogmB, tla::MakeLayout<int8_t, Catlass::layout::zN>(kTotal, nTotal), Arch::PositionGM{});
    auto tQ = tla::MakeTensor(ogmQ, tla::MakeLayout(nTotal), Arch::PositionGM{});
    auto tC =
        tla::MakeTensor(ogmC, tla::MakeLayout<half, Catlass::layout::RowMajor>(mTotal, nTotal), Arch::PositionGM{});

    BlockScheduler blockScheduler;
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
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(
                ZBAL_CATCHUP_ID_BASE + (*catchUpIdx) / CROSS_CORE_FLAG_MAX_SET_COUNT);
        }
    }
    startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
}

// Official-path GEMM1 for the int8 TUs (mirror of Gmm1OfficialMx): per-expert
// group loop, AIV pull wait and the C2V granularity / final notifications; only
// the GEMM call swaps to the int8 official block.
CATLASS_DEVICE
void Gmm1OfficialInt8(Params const &params, uint32_t coreIdx, uint32_t coreNum, uint16_t &syncgmmIdx,
                      uint32_t &syncGroupIdx)
{
    static_assert(std::is_same_v<ElementA, int8_t> && std::is_same_v<ElementB, int8_t>,
                  "Gmm1OfficialInt8 is the int8-TU-only official path");
    // Same resource reuse as Gmm1OfficialMx: the kernel-entry member is the
    // single Arch::Resource for the whole AIC half (identical member layout,
    // reservations cover this block's L1/L0A/L0B/L0C needs).
    Arch::Resource<OffI8Arch> &offResource = reinterpret_cast<Arch::Resource<OffI8Arch> &>(resource);
    OffI8Block offBlock(offResource);

    const uint32_t nTotal = params.problemShape.n();
    const uint32_t kTotal = params.problemShape.k();
    int64_t gmGroupOffsetC = 0;
    int64_t preCurrentmSum = 0;
    uint32_t startCoreIdx1 = 0;
    const uint32_t groups1 = PlanGroupCount(params);
    const uint32_t gran1 = groups1 - 1;
    for (uint32_t groupIdx = 0; groupIdx < groups1; ++groupIdx) {
        uint32_t currentM = PlanGroupM(params, groupIdx);
        if (preCurrentmSum >= params.maxOutputSize) {
            currentM = 0;
        } else if (preCurrentmSum + currentM >= params.maxOutputSize) {
            currentM = params.maxOutputSize - preCurrentmSum;
        }
        // wait current group dispatch done
        Gmm1WaitGroups(params, groupIdx, syncgmmIdx, syncGroupIdx);
        // A = pull-gathered rows at the ptrA ws region (dense K stride);
        // B = this expert's zN-packed int8 slab, quant = the per-column u64
        // scale; C fp16 raw-per-channel-dequantized, consumed by the AIV SwiGLU.
        // B base follows the plan entry: local slab for home experts, prefetch
        // slot for foreign entries (identity path reproduces groupIdx exactly).
        const uint32_t eid1 = PlanExpert(params, groupIdx);
        const int32_t slot1 = PlanSlot(params, groupIdx);
        const uint64_t w1Base1 = PlanWeightBase(params, slot1, 0);
        const uint64_t s1Base1 = PlanWeightBase(params, slot1, 1);
        const int64_t slab1 = PlanSlabIdx(params, eid1, slot1);
        OfficialInt8TileLoop(offBlock, GemmCoord{currentM, nTotal, kTotal},
                             reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrA) + preCurrentmSum * kTotal,
                             reinterpret_cast<__gm__ int8_t *>(w1Base1) + slab1 * kTotal * nTotal,
                             reinterpret_cast<__gm__ uint64_t *>(s1Base1) + slab1 * nTotal,
                             reinterpret_cast<__gm__ half *>(workspaceInfo.ptrC) + gmGroupOffsetC,
                             slot1 >= 0 || currentM <= OFFICIAL_INT8_TILE_M, coreIdx, coreNum, startCoreIdx1,
                             nullptr, 0, OFFICIAL_INT8_TILE_M, OFFICIAL_INT8_TILE_N);
        AscendC::PipeBarrier<PIPE_ALL>();
        if ((groupIdx + 1) == gran1 && (groupIdx + 1 < groups1)) {
            // notify swiglu to process first gran1 groups output
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(SYNCFLAGC2V);
        }
        preCurrentmSum += currentM;
        gmGroupOffsetC += static_cast<int64_t>(currentM) * nTotal;
    }

    // already waited in preview for-loop, confirm again here
    Gmm1WaitGroups(params, groups1 - 1, syncgmmIdx, syncGroupIdx);
    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(SYNCFLAGC2V);
}

// Official-path GEMM2 for the int8 TUs (mirror of Gmm2OfficialMx): A rows are
// the SwiGLU-requantized int8 rows in gmPermutedToken (DENSE k2 row stride -
// the int8 epilogue writes them densely, unlike the fp8 512B-padded stride);
// per-group combine catch-up rides flag base 0 exactly like the legacy/MX
// schedule the AIV CombineV2 wait consumes.
CATLASS_DEVICE
void Gmm2OfficialInt8(Params const &params)
{
    static_assert(std::is_same_v<ElementA, int8_t> && std::is_same_v<ElementB, int8_t>,
                  "Gmm2OfficialInt8 is the int8-TU-only official path");
    Arch::Resource<OffI8Arch> &offResource = reinterpret_cast<Arch::Resource<OffI8Arch> &>(resource);
    OffI8Gmm2Block offBlock(offResource);
    const uint32_t nTotal = params.problemShape.k();     // GEMM2 N = hidden
    const uint32_t kTotal = params.problemShape.n() / 2; // GEMM2 K = ffn/2
    const uint32_t groups2 = PlanGroupCount(params);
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
        uint32_t currentM = PlanGroupM(params, groupIdx);
        if (preCurrentmSum >= params.maxOutputSize) {
            currentM = 0;
        } else if (preCurrentmSum + currentM > params.maxOutputSize) {
            currentM = params.maxOutputSize - preCurrentmSum;
        }
        // wait second swiglu done in last-2 gmm2 group
        if (groups2 > lastDequantExpertNum && groupIdx + 1 == groups2 - lastDequantExpertNum) {
            Gmm2WaitSwiglu(params);
        }
        const uint32_t eid2 = PlanExpert(params, groupIdx);
        const int32_t slot2 = PlanSlot(params, groupIdx);
        const uint64_t w2Base2 = PlanWeightBase(params, slot2, 2);
        const uint64_t s2Base2 = PlanWeightBase(params, slot2, 3);
        const int64_t slab2 = PlanSlabIdx(params, eid2, slot2);
        OfficialInt8TileLoop(offBlock, GemmCoord{currentM, nTotal, kTotal},
                             reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrPermutedToken) + gmGroupOffsetA,
                             reinterpret_cast<__gm__ int8_t *>(w2Base2) + slab2 * kTotal * nTotal,
                             reinterpret_cast<__gm__ uint64_t *>(s2Base2) + slab2 * nTotal,
                             reinterpret_cast<__gm__ half *>(workspaceInfo.ptrC2) + gmGroupOffsetC,
                             slot2 >= 0 || currentM <= L1TileShape::M, coreIdx, coreNum, startCoreIdx,
                             &syncGroupIdx2, groupIdx, L1TileShape::M, L1TileShape::N, params.expertPerRank);
        preCurrentmSum += currentM;
        gmGroupOffsetA += static_cast<int64_t>(currentM) * kTotal;
        gmGroupOffsetC += static_cast<int64_t>(currentM) * nTotal;
    }
}
