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

/*!
 * \file block_epilogue_pertoken_swiglu_mx_quant.hpp
 * \brief GMM1 epilogue of the MX fp8 route (EpilogueAtlasA2SwigluQuantMx): the accumulator already carries the
 *        per-32-block e8m0 scales, so no per-token dequant is applied; each row gets SwiGLU (optionally clamped
 *        to +/-swigluLimit) and is then MX-quantized into an fp8 payload plus e8m0 block scales.
 * \note A5 only: the body is compiled under __DAV_C310__ because it calls the quant:: MicroAPI. CLAMP_SWIGLU is a
 *       deployment switch (enabled for QUANT_MXFP4_W4A8), not a quant-mode property.
 */
#ifndef CATLASS_EPILOGUE_BLOCK_EPILOGUE_PER_TOKEN_SWIGLU_MX_QUANT_HPP
#define CATLASS_EPILOGUE_BLOCK_EPILOGUE_PER_TOKEN_SWIGLU_MX_QUANT_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/detail/callback.hpp"

#include "zbal_dfc_layout.h"
#include "dispatch_ffn_combine_kernel/utils/mx/quantize_functions.h"

namespace Catlass::Epilogue {

template <uint32_t UB_STAGES_, bool CLAMP_SWIGLU_>
struct EpilogueAtlasA2SwigluQuantMx {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    
    // The SwiGLU clamp is a deployment requirement, not a quant-mode property, so it is its own flag.
    static constexpr bool CLAMP_SWIGLU = CLAMP_SWIGLU_;
};

}  // namespace Catlass::Epilogue

// Body calls the quant:: MicroAPI pipeline, which needs __DAV_C310__; the dispatch tag stays declared everywhere.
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
        // Requant buffers at UB offset 0; PACK_B16 256B dest alignment + early e8m0 fixed the stale low-UB reads.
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
            // Guard: fp8 payload stores can round their last burst to 256B and zero the e8m0 row after; pad 512B.
            ubOffset += ChunkTileLen * sizeof(ElementD) + 512;
            // PACK_B16 e8m0 store needs a 256B-aligned dest (moe uses Ceil(cols,256)*256 and is proven).
            ubOffset = static_cast<uint32_t>(zbal::dfc::Align256(ubOffset));
            ubXScale2List[i] = resource.ubBuf.template GetBufferByByte<int8_t>(ubOffset);
            ubOffset += ((mxScaleNum + 15) / 16) * 32;  // uint16-writeable scale area (32B aligned)
            // MicroAPI accesses need 32B-aligned UB addresses; round each scratch up (moe aligns halfScale likewise).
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

                    uint32_t epilogueCoreNum = 40, uint32_t epilogueLaneIdx = 0xFFFFFFFFu,
                    Callback &&callback = Callback{})
    {
        callback();
        uint32_t blockM = shapeC.row();
        uint32_t blockN = shapeC.column();
        // MX: gmPerTokenScale1 unused (block e8m0 scales live in the accumulator).
        (void)gmPerTokenScale1;

        // dfc w2 offload: the caller passes a dense compute-lane id so the tail
        // copy blocks leave no holes in the row stripe; without it the flat AIV
        // id is used.
        uint32_t subblockIdx = epilogueLaneIdx;
        if (subblockIdx == 0xFFFFFFFFu) {
            subblockIdx = get_block_idx() + get_subblockid() * get_block_num();
        }

        // Spare subcores beyond the compute-lane count fall out here.
        if (subblockIdx >= epilogueCoreNum) {
            return;
        }
        uint32_t epilogueCoreIdx = subblockIdx;

        uint32_t perCoreData = blockM / epilogueCoreNum;
        uint32_t remainderData = blockM % epilogueCoreNum;

        uint32_t tasksForIdx = epilogueCoreIdx < remainderData ? perCoreData + 1 : perCoreData;
        uint32_t loopStartIdx =
            epilogueCoreIdx * perCoreData + (epilogueCoreIdx < remainderData ? epilogueCoreIdx : remainderData);

        uint32_t ChunkTileLen = blockN / 2;
        uint32_t mxScaleNum = (ChunkTileLen + 31) / 32;
        uint32_t scaleRowBytes = static_cast<uint32_t>(zbal::dfc::MxScaleTensorRowBytes(mxScaleNum));

        // gmPermutedToken is 512B-padded: GMM2 reads A at Align512(ChunkTileLen) stride, plain stride misplaces rows.
        uint32_t permRowStride = static_cast<uint32_t>(zbal::dfc::Align512(ChunkTileLen));
        uint32_t loopEnd = loopStartIdx + tasksForIdx;
        if (loopStartIdx >= loopEnd) {
            return;
        }
        // Software pipeline: issue row i+1's GM->UB load before row i's compute. Issuing and waiting in one call
        // exposed a full GM read latency per token row (~10KB of payload each), which kept this stage at ~2us/row.
        IssueRowLoad(gmC[loopStartIdx * blockN], ChunkTileLen);
        for (uint32_t loopIdx = loopStartIdx; loopIdx < loopEnd; ++loopIdx) {
            if (loopIdx + 1 < loopEnd) {
                IssueRowLoad(gmC[(loopIdx + 1) * blockN], ChunkTileLen);
            }
            FinishRowMx(gmD[loopIdx * permRowStride], gmXScale2[loopIdx * scaleRowBytes], ChunkTileLen, mxScaleNum);
        }
    }

private:
    // Load half of a token row. Split out so the caller can start it a row early; each stage keeps its own cursor
    // because the load runs one row ahead of the compute.
    CATLASS_DEVICE
    void IssueRowLoad(AscendC::GlobalTensor<ElementC> const &gmRowC, uint32_t chunkLen)
    {
        LayoutC layoutUbC{1, 2 * chunkLen};
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[loadStage_]);
        copyGmToUbC(ubCList[loadStage_], gmRowC, layoutUbC, layoutUbC);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[loadStage_]);
        loadStage_ = (loadStage_ + 1 < UB_STAGES) ? (loadStage_ + 1) : 0;
    }

    // Compute + store half of a token row: SwiGLU fp32 -> per-32 amax -> e8m0 + bf16 scales -> fp8 cast.
    CATLASS_DEVICE
    void FinishRowMx(AscendC::GlobalTensor<ElementD> const &gmRowD,
                     AscendC::GlobalTensor<int8_t> const &gmRowXScale2, uint32_t chunkLen, uint32_t mxScaleNum)
    {
        auto &ubC = ubCList[finishStage_];
        auto &ubD = ubDList[finishStage_];
        auto &ubCFp32 = ubCFp32List[finishStage_];
        auto &ubSwChunkFp32 = ubSwChunkFp32List[finishStage_];
        auto &ubQuantSrc = ubQuantSrcList[finishStage_];
        auto &ubXScale2 = ubXScale2List[finishStage_];
        auto &ubMaxExp = ubMaxExpList[finishStage_];
        auto &ubHalfScale = ubHalfScaleList[finishStage_];

        uint32_t scaleRowBytes = static_cast<uint32_t>(zbal::dfc::MxScaleTensorRowBytes(mxScaleNum));

        // Fence before the first write into this stage's MTE3-read buffers, else GM rows capture the next row's bytes.
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbDVMTE3List[finishStage_]);

        // Cast C to FP32 in UB (fp16 C already carries the MX scales); the GM->UB load was issued a row ahead.
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[finishStage_]);
        AscendC::Cast(ubCFp32, ubC, AscendC::RoundMode::CAST_NONE, 2 * chunkLen);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[finishStage_]);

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

        // The quant:: MX helpers need a HALF source row (fp32->bf16 casts no-op here): half computes, bf16 zeroes out.
        AscendC::Cast(ubQuantSrc, ubSwChunkFp32, AscendC::RoundMode::CAST_RINT, chunkLen);
        AscendC::PipeBarrier<PIPE_V>();

        __ubuf__ half *srcAddr = (__ubuf__ half *)ubQuantSrc.GetPhyAddr();
        __ubuf__ uint16_t *maxExpAddr = (__ubuf__ uint16_t *)ubMaxExp.GetPhyAddr();
        __ubuf__ uint16_t *halfScaleAddr = (__ubuf__ uint16_t *)ubHalfScale.GetPhyAddr();
        __ubuf__ int8_t *outAddr = (__ubuf__ int8_t *)ubD.GetPhyAddr();
        __ubuf__ uint16_t *mxScaleAddr = (__ubuf__ uint16_t *)ubXScale2.GetPhyAddr();
        quant::ComputeMaxExp(srcAddr, maxExpAddr, chunkLen);
        quant::ComputeScale<ElementD>(maxExpAddr, mxScaleAddr, halfScaleAddr, mxScaleNum);
        // Drain all pipes before each MTE3 copy: V_MTE3 flags do not order them behind the MicroAPI quant stores.
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gmRowXScale2, ubXScale2, scaleRowBytes);
        quant::ComputeFp8Data<half, ElementD, AscendC::RoundMode::CAST_TRUNC, AscendC::RoundMode::CAST_RINT>(
            srcAddr, halfScaleAddr, outAddr, chunkLen);

        AscendC::PipeBarrier<PIPE_ALL>();
        // Payload row (chunkLen is a 32B multiple); the e8m0 tail row was already delivered right after ComputeScale.
        AscendC::DataCopy(gmRowD, ubD, chunkLen);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbDVMTE3List[finishStage_]);
        finishStage_ = (finishStage_ + 1 < UB_STAGES) ? (finishStage_ + 1) : 0;
    }

    Params params;

    AscendC::LocalTensor<ElementC> ubCList[UB_STAGES];
    AscendC::LocalTensor<ElementD> ubDList[UB_STAGES];

    int32_t eventUbCVMTE2List[UB_STAGES];
    int32_t eventUbCMTE2VList[UB_STAGES];
    int32_t eventUbDMTE3VList[UB_STAGES];
    int32_t eventUbDVMTE3List[UB_STAGES];

    uint32_t loadStage_{0};
    uint32_t finishStage_{0};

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

#endif  // CATLASS_EPILOGUE_BLOCK_EPILOGUE_PER_TOKEN_SWIGLU_MX_QUANT_HPP
