/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * ZBAL is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_EPILOGUE_PER_TOKEN_SWIGLU_MX_HPP
#define CATLASS_EPILOGUE_BLOCK_EPILOGUE_PER_TOKEN_SWIGLU_MX_HPP

// MX fp8 variant of the SwiGLU+requant epilogue: the GMM1 fp32 accumulator
// already carries the per-32-block e8m0 scales (merged by the MX LoadData/Mmad),
// so the per-token scale1 multiply is dropped. The requant output feeds the MX
// fp8 GMM2: payload rows are fp8 e4m3/e5m2 (quant:: pipeline, same helpers the
// moe MX quantizer uses) and the per-32-block e8m0 tail lands in gmXScale2
// [rows, Align32(Ceil(cols/32))] — no fp32 perTokenScale2 is produced. The int8
// path keeps using EpilogueAtlasA2PerTokenDequantSwigluQuant untouched.

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/detail/callback.hpp"

#include "zbal_dfc_layout.h"
#include "quantize_functions.h"

namespace Catlass::Epilogue {

template <uint32_t UB_STAGES_, bool CLAMP_SWIGLU_>
struct EpilogueAtlasA2SwigluQuantMx {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    
    // The SwiGLU clamp is a deployment requirement, not a quant-mode property, so it is its own flag.
    static constexpr bool CLAMP_SWIGLU = CLAMP_SWIGLU_;
};

}  // namespace Catlass::Epilogue

// The specialization body calls the quant:: MicroAPI pipeline, which only
// exists where __DAV_C310__ is defined (A5 vector capability; on the A3
// toolchain quantize_functions.h compiles to an empty namespace and the fp8
// payload typedefs collapse). The dispatch-policy tag above stays declared
// everywhere - zbal_kernel_dispatch_ffn_combine.h names it in a conditional
// type alias that never selects it on non-MX builds.
#ifdef __DAV_C310__

namespace Catlass::Epilogue::Block {

template <uint32_t UB_STAGES_, bool CLAMP_SWIGLU_, class CType_, class LayoutPerTokenScale_, class DType_,
          class TileElemWiseMuls_, class TileCopy_>
class BlockEpilogue<EpilogueAtlasA2SwigluQuantMx<UB_STAGES_, CLAMP_SWIGLU_>, CType_,
                    Gemm::GemmType<float, LayoutPerTokenScale_>, DType_, TileElemWiseMuls_, TileCopy_>
{
public:
    using DispatchPolicy = EpilogueAtlasA2SwigluQuantMx<UB_STAGES_, CLAMP_SWIGLU_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr bool CLAMP_SWIGLU = CLAMP_SWIGLU_;

    // Data infos
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using LayoutPerTokenScale = LayoutPerTokenScale_;
    using ElementD = typename DType_::Element;
    using LayoutD = typename DType_::Layout;

    // Check data infos
    static_assert(std::is_same_v<ElementC, half> &&
                      (std::is_same_v<ElementD, fp8_e4m3fn_t> || std::is_same_v<ElementD, fp8_e5m2_t>),
                  "The element type template parameters of BlockEpilogue are wrong");
    static_assert(std::is_same_v<LayoutC, layout::RowMajor> &&
                      std::is_same_v<LayoutPerTokenScale, layout::VectorLayout> &&
                      std::is_same_v<LayoutD, layout::RowMajor>,
                  "The layout template parameters of BlockEpilogue are wrong");

    struct Params {
        float swigluLimit;

        CATLASS_DEVICE
        explicit Params(float swigluLimit_ = 0.0f) : swigluLimit(swigluLimit_) {}
    };

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> const &resource, int32_t n, Params const &params = Params{}) : params(params)
    {
        // Requant buffers sit at UB offset 0: the low-UB stale-read root causes
        // are fixed (PACK_B16 256B destination alignment + early e8m0 delivery).
        size_t ubOffset = 0;
        int32_t eventVMTE2 = 0;
        int32_t eventMTE2V = 0;
        int32_t eventMTE3V = 0;
        int32_t eventVMTE3 = 0;
        uint32_t blockN = n;
        uint32_t ChunkTileLen = blockN / 2;
        uint32_t mxScaleNum = (ChunkTileLen + 31) / 32;

        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            ubCList[i] = resource.ubBuf.template GetBufferByByte<ElementC>(ubOffset);
            ubOffset += blockN * sizeof(ElementC);
            ubCFp32List[i] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
            ubOffset += blockN * sizeof(float);
            ubSwChunkFp32List[i] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
            ubOffset += ChunkTileLen * sizeof(float);
            ubQuantSrcList[i] = resource.ubBuf.template GetBufferByByte<half>(ubOffset);
            ubOffset += ChunkTileLen * sizeof(half);
            ubDList[i] = resource.ubBuf.template GetBufferByByte<ElementD>(ubOffset);
            // Guard: the fp8 payload stores are free to round their last burst
            // up to the 256B destination phase, which would otherwise land in
            // the e8m0 row that follows and zero the blocks it covers.
            ubOffset += ChunkTileLen * sizeof(ElementD) + 512;
            // The PACK_B16 packed e8m0 store needs a 256B-aligned destination:
            // moe aligns its scale area the same way (scaleUBOffset_ = Ceil(cols,256)*256)
            // and its packed bytes are proven correct, while ours sat at a 128B phase
            // (44416 = 0xAD80) and delivered {0,128,127} instead of the e8m0 values.
            ubOffset = static_cast<uint32_t>(zbal::dfc::Align256(ubOffset));
            ubXScale2List[i] = resource.ubBuf.template GetBufferByByte<int8_t>(ubOffset);
            ubOffset += ((mxScaleNum + 15) / 16) * 32;  // uint16-writeable scale area (32B aligned)
            // The quant:: MicroAPI vector loads/stores on these scratch areas
            // need 32B-aligned UB addresses (the moe quantizer aligns its
            // halfScale buffer the same way) — round each region up to 32B.
            ubMaxExpList[i] = resource.ubBuf.template GetBufferByByte<uint16_t>(ubOffset);
            ubOffset += static_cast<uint32_t>(zbal::dfc::Align32(mxScaleNum * sizeof(uint16_t)));
            ubHalfScaleList[i] = resource.ubBuf.template GetBufferByByte<uint16_t>(ubOffset);
            ubOffset += static_cast<uint32_t>(zbal::dfc::Align32(mxScaleNum * sizeof(uint16_t)));

            eventUbCVMTE2List[i] = eventVMTE2++;
            eventUbCMTE2VList[i] = eventMTE2V++;
            eventUbDMTE3VList[i] = eventMTE3V++;
            eventUbDVMTE3List[i] = eventVMTE3++;

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[i]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[i]);
        }
    }
    CATLASS_DEVICE
    void Finalize()
    {
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[i]);
        }
    }
    CATLASS_DEVICE
    ~BlockEpilogue() {}

    CATLASS_DEVICE
    void UpdateParams(Params const &params_)
    {
        params = params_;
    }

    // Each tile is 1xN, each block covers all tokens for one expert = [group[i], N]
    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementC> const &gmC, MatrixCoord const &shapeC,
                    AscendC::GlobalTensor<float> const &gmPerTokenScale1,
                    AscendC::GlobalTensor<ElementD> const &gmD,
                    AscendC::GlobalTensor<int8_t> const &gmXScale2,

                    uint32_t epilogueCoreNum = 40, Callback &&callback = Callback{})
    {
        callback();
        uint32_t blockM = shapeC.row();
        uint32_t blockN = shapeC.column();
        // MX: gmPerTokenScale1 unused (block e8m0 scales live in the accumulator).
        (void)gmPerTokenScale1;

        uint32_t subblockIdx = get_block_idx() + get_subblockid() * get_block_num();

        uint32_t subblockNum = get_block_num() * 2;
        uint32_t moveDataCoreNum = subblockNum - epilogueCoreNum;

        if (subblockIdx < moveDataCoreNum) {
            return;
        }
        uint32_t epilogueCoreIdx = subblockIdx - moveDataCoreNum;

        uint32_t perCoreData = blockM / epilogueCoreNum;
        uint32_t remainderData = blockM % epilogueCoreNum;

        uint32_t tasksForIdx = epilogueCoreIdx < remainderData ? perCoreData + 1 : perCoreData;
        uint32_t loopStartIdx =
            epilogueCoreIdx * perCoreData + (epilogueCoreIdx < remainderData ? epilogueCoreIdx : remainderData);

        uint32_t ChunkTileLen = blockN / 2;
        uint32_t mxScaleNum = (ChunkTileLen + 31) / 32;
        uint32_t scaleRowBytes = static_cast<uint32_t>(zbal::dfc::MxScaleTensorRowBytes(mxScaleNum));

        // gmPermutedToken rows are 512B-padded: Gmm2OfficialMx reads its A rows
        // at (ChunkTileLen+511)&~511 stride and the host ws layout reserves that
        // much per row - a plain ChunkTileLen stride misplaces every row past 0.
        uint32_t permRowStride = static_cast<uint32_t>(zbal::dfc::Align512(ChunkTileLen));
        for (uint32_t loopIdx = loopStartIdx; loopIdx < loopStartIdx + tasksForIdx; ++loopIdx) {
            SwigluQuantRowMx(gmC[loopIdx * blockN], gmD[loopIdx * permRowStride],
                             gmXScale2[loopIdx * scaleRowBytes], ChunkTileLen, mxScaleNum);
        }
    }

private:
    // One token row: load gmC (half, already carries the GEMM1 MX scales), SwiGLU
    // in fp32, then the quant:: MX pipeline (per-32-block amax exponent -> e8m0 +
    // bf16 multipliers -> scaled saturating fp8 cast). Payload goes to gmD, the
    // e8m0 tail to the gmXScale2 row.
    CATLASS_DEVICE
    void SwigluQuantRowMx(AscendC::GlobalTensor<ElementC> const &gmRowC, AscendC::GlobalTensor<ElementD> const &gmRowD,
                          AscendC::GlobalTensor<int8_t> const &gmRowXScale2, uint32_t chunkLen, uint32_t mxScaleNum)
    {
        auto &ubC = ubCList[ubListId];
        auto &ubD = ubDList[ubListId];
        auto &ubCFp32 = ubCFp32List[ubListId];
        auto &ubSwChunkFp32 = ubSwChunkFp32List[ubListId];
        auto &ubQuantSrc = ubQuantSrcList[ubListId];
        auto &ubXScale2 = ubXScale2List[ubListId];
        auto &ubMaxExp = ubMaxExpList[ubListId];
        auto &ubHalfScale = ubHalfScaleList[ubListId];

        uint32_t scaleRowBytes = static_cast<uint32_t>(zbal::dfc::MxScaleTensorRowBytes(mxScaleNum));

        LayoutC layoutUbC{1, 2 * chunkLen};

        // Reuse fence: must run BEFORE the first write into this stage's MTE3-read
        // buffers (ubXScale2 via ComputeScale, ubD via ComputeFp8Data) - otherwise
        // the next row using this stage clobbers them while the previous row's GM
        // copies are still in the MTE3 queue, and the GM rows capture the NEXT
        // row's bytes.  The int8 epilogue places this wait right before its first
        // ubD write; ours needs it before the quant helpers.
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbDVMTE3List[ubListId]);

        // Move C from GM workspace to UB
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[ubListId]);
        copyGmToUbC(ubC, gmRowC, layoutUbC, layoutUbC);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[ubListId]);

        // Cast C to FP32 in UB (fp16 C already carries the MX scales)
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[ubListId]);
        AscendC::Cast(ubCFp32, ubC, AscendC::RoundMode::CAST_NONE, 2 * chunkLen);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[ubListId]);

        AscendC::PipeBarrier<PIPE_V>();

        if constexpr (CLAMP_SWIGLU) {
            if (params.swigluLimit > 0.0f) {
                AscendC::Mins(ubCFp32, ubCFp32, params.swigluLimit, 2 * chunkLen);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(ubCFp32[chunkLen], ubCFp32[chunkLen], -params.swigluLimit, chunkLen);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        // Swiglu computation process
        AscendC::Muls(ubSwChunkFp32, ubCFp32, -1.0f, chunkLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(ubSwChunkFp32, ubSwChunkFp32, chunkLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(ubSwChunkFp32, ubSwChunkFp32, 1.0f, chunkLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(ubSwChunkFp32, ubCFp32, ubSwChunkFp32, chunkLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(ubSwChunkFp32, ubSwChunkFp32, ubCFp32[chunkLen], chunkLen);
        AscendC::PipeBarrier<PIPE_V>();

        // The quant:: MX helpers' proven source form in this epilogue context is
        // a HALF row (fp32->bf16 casts no-op here even at 256-rounded counts:
        // the bf16 extraction zeroes out, the half one computes).
        AscendC::Cast(ubQuantSrc, ubSwChunkFp32, AscendC::RoundMode::CAST_RINT, chunkLen);
        AscendC::PipeBarrier<PIPE_V>();

        __ubuf__ half *srcAddr = (__ubuf__ half *)ubQuantSrc.GetPhyAddr();
        __ubuf__ uint16_t *maxExpAddr = (__ubuf__ uint16_t *)ubMaxExp.GetPhyAddr();
        __ubuf__ uint16_t *halfScaleAddr = (__ubuf__ uint16_t *)ubHalfScale.GetPhyAddr();
        __ubuf__ int8_t *outAddr = (__ubuf__ int8_t *)ubD.GetPhyAddr();
        __ubuf__ uint16_t *mxScaleAddr = (__ubuf__ uint16_t *)ubXScale2.GetPhyAddr();
        quant::ComputeMaxExp(srcAddr, maxExpAddr, chunkLen);
        quant::ComputeScale<ElementD>(maxExpAddr, mxScaleAddr, halfScaleAddr, mxScaleNum);
        // Drain all pipes before each MTE3 copy: V_MTE3 flags do not order the
        // copies behind the MicroAPI quant stores, so a copy can read the
        // pre-store UB (a stale e8m0 row next to a correct payload).
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gmRowXScale2, ubXScale2, scaleRowBytes);
        quant::ComputeFp8Data<half, ElementD, AscendC::RoundMode::CAST_TRUNC, AscendC::RoundMode::CAST_RINT>(
            srcAddr, halfScaleAddr, outAddr, chunkLen);

        AscendC::PipeBarrier<PIPE_ALL>();
        // Payload row (chunkLen is a 32B multiple); the e8m0 tail row was
        // already delivered above, right after ComputeScale.
        AscendC::DataCopy(gmRowD, ubD, chunkLen);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbDVMTE3List[ubListId]);
        ubListId = (ubListId + 1 < UB_STAGES) ? (ubListId + 1) : 0;
    }

    Params params;

    AscendC::LocalTensor<ElementC> ubCList[UB_STAGES];
    AscendC::LocalTensor<ElementD> ubDList[UB_STAGES];

    int32_t eventUbCVMTE2List[UB_STAGES];
    int32_t eventUbCMTE2VList[UB_STAGES];
    int32_t eventUbDMTE3VList[UB_STAGES];
    int32_t eventUbDVMTE3List[UB_STAGES];

    uint32_t ubListId{0};

    AscendC::LocalTensor<float> ubCFp32List[UB_STAGES];
    AscendC::LocalTensor<float> ubSwChunkFp32List[UB_STAGES];
    AscendC::LocalTensor<half> ubQuantSrcList[UB_STAGES];
    AscendC::LocalTensor<int8_t> ubXScale2List[UB_STAGES];
    AscendC::LocalTensor<uint16_t> ubMaxExpList[UB_STAGES];
    AscendC::LocalTensor<uint16_t> ubHalfScaleList[UB_STAGES];

    typename TileCopy_::CopyGmToUbC copyGmToUbC;
};

}  // namespace Catlass::Epilogue::Block

#endif  // __DAV_C310__

#endif  // CATLASS_EPILOGUE_BLOCK_EPILOGUE_PER_TOKEN_SWIGLU_MX_HPP
