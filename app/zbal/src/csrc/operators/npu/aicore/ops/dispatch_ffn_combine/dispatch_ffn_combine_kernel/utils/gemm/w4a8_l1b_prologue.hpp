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

#ifndef DISPATCH_FFN_COMBINE_W4A8_L1B_PROLOGUE_HPP
#define DISPATCH_FFN_COMBINE_W4A8_L1B_PROLOGUE_HPP

// Two-stage W4A8 AIV weight prologue for the prefill nZ payload.
//
// catlass v1.6.3 (block_mx_a8w4_prologue.hpp) ties UB_STAGES to L1B_STAGES and advances the UB stage slot by a
// fixed 32KB, while one 256x256 nZ payload needs (N + 1) * K = 64.25KB of cast output: instantiating <Arch, 2>
// would overlap in[1] with out[0] in UB. This copy keeps two 32KB packed inputs and a single output buffer,
// which is all the second L1B stage needs: chunk i+1's cast only waits for chunk i's UB->L1 copy, and with two
// L1B buffers that copy no longer waits for the AIC MMAD, so the FP4->E4M3 expansion overlaps the MMAD of the
// previous chunk instead of strictly alternating with it.
//
// Only the nZ input layout is implemented; decode keeps catlass' one-stage ND prologue (ABI: prefill nZ,
// decode ND). The AIC side consumes this through BlockMmadA8W4Mx with the same L1B stage count.

#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/numeric_size.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Block {

template <class ArchTag, uint32_t L1B_STAGES_, class InType_, class OutType_, class TileShapeL1_, class TileCopy_>
struct W4A8NzTwoStagePrologue {
public:
    using ElementIn = typename InType_::Element;
    using ElementOut = typename OutType_::Element;
    using LayoutIn = typename InType_::Layout;
    using LayoutOut = typename OutType_::Layout;
    using TileShapeL1 = TileShapeL1_;
    using TileCopy = TileCopy_;
    using LayoutPrologueB = typename TileCopy::LayoutPrologueB;

    static constexpr uint64_t K_ALIGN_SIZE = 64;
    static constexpr int32_t C0_SIZE_B8 = 32;
    static constexpr uint64_t INT4_DTYPE_PARAM = 1;

    static constexpr uint32_t E2M1_SHIFT_RIGHT_SIZE = 0x2;
    static constexpr uint32_t E2M1_AND_MASK = 0x9C;
    static constexpr uint32_t SHIFT_LEFT_SIZE = 0x4;

    static constexpr int32_t SYNC_MODE = 4;
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = 6;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;
    // Single cast-output buffer: one event id covers it, separate from the per-input ids (different event types).
    static constexpr uint32_t OUT_EVENT_ID = 0;

    static constexpr uint32_t L1B_STAGES = L1B_STAGES_;
    static_assert(L1B_STAGES == 2, "W4A8NzTwoStagePrologue implements exactly two L1B stages");
    static_assert(std::is_same_v<LayoutIn, layout::Weight4BitnZ>, "nZ packed payload only");
    static_assert(std::is_same_v<LayoutOut, layout::nZ>, "the AIC L1B side is always fp8 nZ");

    // One L1B tile: K x N of E4M3. The nZ cast output adds one 16-row block for the 32B alignment catlass pads.
    static constexpr uint32_t L1_TILE_N = tla::get<1>(TileShapeL1{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(TileShapeL1{});
    static_assert(L1_TILE_N % AscendC::BLOCK_CUBE == 0 && L1_TILE_K % K_ALIGN_SIZE == 0,
                  "the nZ payload requires N % 16 == 0 and K % 64 == 0");
    static constexpr uint32_t IN_STAGE_BYTES = (L1_TILE_N * L1_TILE_K) >> INT4_DTYPE_PARAM;
    static constexpr uint32_t OUT_STAGE_BYTES = (L1_TILE_N + 1) * L1_TILE_K;
    // UB also carries the kernel's per-rank metadata and done/flag slots at its top; keep 8KB clear.
    static constexpr uint32_t UB_RESERVED_BYTES = 8 * 1024;
    static_assert(L1B_STAGES * IN_STAGE_BYTES + OUT_STAGE_BYTES + UB_RESERVED_BYTES <= 192 * 1024,
                  "two-stage FP4 staging exceeds the UB budget");

    struct Params {
        TileShapeL1 tileShapeL1;
        LayoutPrologueB layoutPrologueB;
        bool hasBias;
        Catlass::Arch::Resource<ArchTag>& resource;
    };

    struct VfParamsNz {
        uint32_t loopKNum;
        uint32_t innerLoopNum;
        uint32_t loopKDstStride;
        uint32_t innerDstStride;
        uint32_t nRealSizeAlign;
        __ubuf__ ElementIn* weightInUbAddr;
        __ubuf__ ElementOut* weightOutUbAddr;
    };

    CATLASS_DEVICE
    W4A8NzTwoStagePrologue(const Params& params)
    {
        // Packed FP4 inputs, one per L1B stage: the MTE2 fill of stage i+1 runs under the cast of stage i.
        uint32_t ubOffset = 0;
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            ubCastInTensor[i] = params.resource.ubBuf.template GetBufferByByte<ElementIn>(ubOffset);
            ubOffset += IN_STAGE_BYTES;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(i);
        }
        // Single cast output: chunk i+1 reuses it as soon as chunk i's UB->L1 copy retired.
        ubCastOutTensor = params.resource.ubBuf.template GetBufferByByte<ElementOut>(ubOffset);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(OUT_EVENT_ID);

        // Same L1 placement as BlockMmadA8W4Mx: L1B stage 0 starts at the given base, L1A follows L1B.
        uint32_t l1Offset = 0;
        static constexpr uint32_t L1B_TILE_SIZE = L1_TILE_N * L1_TILE_K;
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            l1BTensorList[i] = params.resource.l1Buf.template GetBufferByByte<ElementOut>(l1Offset);
            l1Offset += L1B_TILE_SIZE;
        }
    }

    CATLASS_DEVICE
    ~W4A8NzTwoStagePrologue()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(OUT_EVENT_ID);
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(i);
        }
    }

    // AIV publishes each produced L1B tile; startStage continues the AIC block's l1BListId across groups.
    template <class TensorBIn, class ActualBlockShape>
    CATLASS_DEVICE void operator()(const TensorBIn& bGlobal, const ActualBlockShape& actualBlockShape,
                                   const Params& params, uint32_t startStage)
    {
        uint32_t kSize = tla::get<0>(params.layoutPrologueB.originShape());
        const uint32_t kL1Size = tla::get<2>(params.tileShapeL1);
        uint32_t kGmLoop = CeilDiv(kSize, static_cast<uint64_t>(kL1Size));

        uint32_t kL1TileShape;
        uint32_t kL1TileCoord;
        uint32_t kL1Offset;
        for (uint64_t kLoopIdx = 0; kLoopIdx < kGmLoop; kLoopIdx++) {
            const uint32_t l1BStage = (startStage + static_cast<uint32_t>(kLoopIdx)) % L1B_STAGES;
            const uint32_t inStage = static_cast<uint32_t>(kLoopIdx) % L1B_STAGES;
            auto l1BLayout = tla::MakeLayout<ElementOut, LayoutOut>(kL1Size, tla::get<1>(params.tileShapeL1));
            auto tensorL1B = tla::MakeTensor(l1BTensorList[l1BStage], l1BLayout, Arch::PositionL1{});
            kL1TileCoord = kLoopIdx * kL1Size;

            bool disableSubVec = false;
            if (kLoopIdx == kGmLoop - 1) {
                // Tail: split the remaining K between the two subblocks, rounding the split up to 32 elements.
                kL1TileShape = kSize - kLoopIdx * kL1Size;
                kL1Offset = RoundUp(kL1TileShape / AscendC::GetSubBlockNum(), 32);

                // Since kL1Offset is rounded up, kL1TileShape - kL1Offset may be negative.
                if (kL1Offset > kL1TileShape && AscendC::GetSubBlockIdx() != 0) {
                    disableSubVec = true;
                }

                uint32_t klastLoopCoord = kL1TileCoord + kL1Offset * AscendC::GetSubBlockIdx();
                uint32_t klastLoopShape = AscendC::GetSubBlockIdx() == 0 ? kL1Offset : kL1TileShape - kL1Offset;

                auto tileTensorGmB = GetTile(
                    bGlobal, tla::MakeCoord(klastLoopCoord, 0), tla::MakeShape(klastLoopShape, actualBlockShape.n()));
                auto tileTensorL1B = GetTile(
                    tensorL1B, tla::MakeCoord(kL1Offset * AscendC::GetSubBlockIdx(), 0),
                    tla::MakeShape(klastLoopShape, actualBlockShape.n()));
                ProcessL1Nz(tileTensorL1B, tileTensorGmB, inStage, l1BStage, disableSubVec);
            } else {
                kL1TileShape = kL1Size / AscendC::GetSubBlockNum();
                kL1Offset = AscendC::GetSubBlockIdx() * kL1TileShape;

                auto tileTensorGmB = GetTile(
                    bGlobal, tla::MakeCoord(kL1TileCoord + kL1Offset, 0),
                    tla::MakeShape(kL1TileShape, actualBlockShape.n()));
                auto tileTensorL1B = GetTile(
                    tensorL1B, tla::MakeCoord(kL1Offset, 0), tla::MakeShape(kL1TileShape, actualBlockShape.n()));
                ProcessL1Nz(tileTensorL1B, tileTensorGmB, inStage, l1BStage);
            }
        }
    }

    // Elements of one L1B K-chunk, which is what the per-tile stage cursor advances by.
    CATLASS_DEVICE static uint32_t ChunksPerTile(uint32_t kSize)
    {
        return static_cast<uint32_t>(CeilDiv(kSize, static_cast<uint64_t>(L1_TILE_K)));
    }

    template <class TensorOut, class TensorIn>
    __aicore__ inline void ProcessL1Nz(const TensorOut& tensorOut, const TensorIn& tensorIn, uint32_t inStage,
                                       uint32_t l1BStage, bool disableSubVec = false)
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inStage);
        uint32_t shapeN;
        uint32_t shapeK;

        shapeN = tla::get<1, 0>(tensorIn.shape()) * tla::get<1, 1>(tensorIn.shape()); // nZ
        shapeK = tla::get<0, 0>(tensorIn.shape()) * tla::get<0, 1>(tensorIn.shape());

        auto layoutCastIn = tla::MakeLayout<ElementOut, layout::Weight4BitnZ>(shapeK, shapeN);
        auto layoutCastOut = tla::MakeLayout<ElementOut, layout::nZ>(shapeK, shapeN);

        auto tensorCastIn = tla::MakeTensor(ubCastInTensor[inStage], layoutCastIn, Catlass::Arch::PositionUB{});
        auto tensorCastOut = tla::MakeTensor(ubCastOutTensor, layoutCastOut, Catlass::Arch::PositionUB{});

        if (!disableSubVec) {
            CopyNzInWeightTensor(tensorCastIn, tensorIn);
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inStage);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inStage);

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(OUT_EVENT_ID);

        if (!disableSubVec) {
            AntiQuantComputeNz(tensorCastOut, tensorCastIn);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(OUT_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(OUT_EVENT_ID);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inStage);

        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + l1BStage);

        if (!disableSubVec) {
            CopyUb2L1(tensorOut, tensorCastOut);
        }

        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + l1BStage);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(OUT_EVENT_ID);
    }

    template <class TensorDst, class TensorSrc>
    __aicore__ inline void CopyNzInWeightTensor(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        uint32_t blockCount = tla::get<0, 1>(srcTensor.shape());
        uint32_t blockLen = tla::get<0, 1>(dstTensor.stride()) >> 1;
        AscendC::DataCopyExtParams repeatParams;

        repeatParams.blockCount = blockCount;
        repeatParams.blockLen = blockLen;
        repeatParams.srcStride = (tla::get<0, 1>(srcTensor.stride()) - tla::get<0, 1>(dstTensor.stride())) >> 1;
        repeatParams.dstStride = 0;

        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());
        AscendC::DataCopyPadExtParams<typename TensorDst::Element> padParams;
        AscendC::DataCopyPad(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], repeatParams, padParams);
    }

    template <class TensorCastOut, class TensorCastIn>
    __aicore__ inline void AntiQuantComputeNz(const TensorCastOut& tensorCastOut, const TensorCastIn& tensorCastIn)
    {
        VfParamsNz params;
        params.weightInUbAddr = (__ubuf__ ElementIn*)tensorCastIn.data().GetPhyAddr();
        params.weightOutUbAddr = (__ubuf__ ElementOut*)tensorCastOut.data().GetPhyAddr();

        params.loopKNum = tla::get<0, 1>(tensorCastIn.shape());
        params.nRealSizeAlign = tla::get<1, 1>(tensorCastIn.shape()) * AscendC::BLOCK_CUBE;
        params.innerDstStride = AscendC::GetVecLen();
        params.innerLoopNum = (params.nRealSizeAlign * tla::get<0, 0>(tensorCastIn.shape())) /
                              static_cast<uint64_t>(AscendC::GetVecLen());
        params.loopKDstStride = params.innerLoopNum * params.innerDstStride;

        RegComputeNz<TensorCastOut, TensorCastIn>(params);
    }

    template <class TensorCastOut, class TensorCastIn>
    __simd_vf__ static inline void RegComputeNz(VfParamsNz params)
    {
        AscendC::Reg::RegTensor<int8_t> wShrReg;
        AscendC::Reg::RegTensor<int8_t> wShlReg;
        AscendC::Reg::RegTensor<int8_t> wAndReg;
        AscendC::Reg::RegTensor<int8_t> wLoad;
        AscendC::Reg::RegTensor<int8_t> wShl;
        AscendC::Reg::RegTensor<int8_t> wShr0;
        AscendC::Reg::RegTensor<int8_t> wShr1;
        AscendC::Reg::RegTensor<int8_t> wSel;
        AscendC::Reg::RegTensor<int8_t> wAnd;

        AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg pregVsel = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();

        AscendC::Reg::Duplicate<int8_t, AscendC::Reg::MaskMergeMode::ZEROING>(wShrReg, E2M1_SHIFT_RIGHT_SIZE, preg);
        AscendC::Reg::Duplicate<int8_t, AscendC::Reg::MaskMergeMode::ZEROING>(wShlReg, SHIFT_LEFT_SIZE, preg);
        AscendC::Reg::Duplicate<int8_t, AscendC::Reg::MaskMergeMode::ZEROING>(wAndReg, E2M1_AND_MASK, preg);

        for (uint16_t loopKIdx = 0; loopKIdx < params.loopKNum; ++loopKIdx) {
            for (uint16_t innerLoopIdx = 0; innerLoopIdx < params.innerLoopNum; ++innerLoopIdx) {
                // DIST_US_B8 load mode expands each packed B4 byte into lane-aligned B8 slots.
                // Packed B4 address offset (bytes) = logical element index >> 1.
                AscendC::Reg::AddrReg aregWeightB8In = AscendC::Reg::CreateAddrReg<uint8_t>(
                    loopKIdx, (C0_SIZE_B8 * params.nRealSizeAlign) >> 1, innerLoopIdx, AscendC::GetVecLen() >> 1);
                AscendC::Reg::LoadAlign<uint8_t, AscendC::Reg::LoadDist::DIST_US_B8>(
                    (AscendC::Reg::RegTensor<uint8_t>&)wLoad, (__ubuf__ uint8_t*&)params.weightInUbAddr,
                    aregWeightB8In);

                AscendC::Reg::ShiftRight(wShr0, wLoad, wShrReg, preg);
                AscendC::Reg::ShiftLeft(wShl, wLoad, wShlReg, preg);
                AscendC::Reg::ShiftRight(wShr1, wShl, wShrReg, preg);
                AscendC::Reg::Select(wSel, wShr1, wShr0, pregVsel);
                AscendC::Reg::And(wAnd, wSel, wAndReg, preg);

                AscendC::Reg::AddrReg aregWeightB8Out = AscendC::Reg::CreateAddrReg<uint8_t>(
                    loopKIdx, params.loopKDstStride, innerLoopIdx, params.innerDstStride);
                AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(
                    (__ubuf__ uint8_t*&)params.weightOutUbAddr, (AscendC::Reg::RegTensor<uint8_t>&)wAnd,
                    aregWeightB8Out, preg);
            }
        }
    }

    template <class TensorDst, class TensorSrc>
    __aicore__ inline void CopyUb2L1(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        static constexpr uint32_t ELE_NUM_PER_C0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<ElementOut>::value;
        int64_t brustCount = tla::get<0, 1>(srcTensor.shape());
        int64_t burstLen = tla::get<1, 0>(srcTensor.shape()) * tla::get<1, 1>(srcTensor.shape());

        AscendC::DataCopyParams dataCopyParams(
            brustCount, burstLen, (tla::get<0, 1>(srcTensor.stride()) / ELE_NUM_PER_C0 - burstLen),
            (tla::get<0, 1>(dstTensor.stride()) / ELE_NUM_PER_C0 - burstLen));

        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());

        AscendC::DataCopy(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], dataCopyParams);
    }

    static constexpr uint64_t K_ALIGN_SIZE = 64;
    static constexpr int32_t C0_SIZE_B8 = 32;
    static constexpr uint64_t INT4_DTYPE_PARAM = 1;

    static constexpr uint32_t E2M1_SHIFT_RIGHT_SIZE = 0x2;
    static constexpr uint32_t E2M1_AND_MASK = 0x9C;
    static constexpr uint32_t SHIFT_LEFT_SIZE = 0x4;

    static constexpr int32_t SYNC_MODE = 4;
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = 6;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;
    // Single cast-output buffer: one event id covers it, separate from the per-input ids (different event types).
    static constexpr uint32_t OUT_EVENT_ID = 0;

    AscendC::LocalTensor<ElementIn> ubCastInTensor[L1B_STAGES];
    AscendC::LocalTensor<ElementOut> ubCastOutTensor;
    AscendC::LocalTensor<ElementOut> l1BTensorList[L1B_STAGES];
};

} // namespace Catlass::Gemm::Block

#endif // DISPATCH_FFN_COMBINE_W4A8_L1B_PROLOGUE_HPP
