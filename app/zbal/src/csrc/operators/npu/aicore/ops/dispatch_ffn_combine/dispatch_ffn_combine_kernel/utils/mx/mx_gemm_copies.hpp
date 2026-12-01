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

#ifndef MX_GEMM_COPIES_HPP
#define MX_GEMM_COPIES_HPP

// Vendored catlass v1.6.3 Ascend950 MX; e8m0 is OCP biased (b->2^(b-127)); 16-kb L1 scale strides need K % 512 == 0.

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/helper.hpp"

namespace Catlass::Gemm::Tile {

using namespace AscendC;

constexpr uint32_t MX_ELE_PER_C0_1B = 32;  // 1-byte elements per 32B C0

// Fixed-cap zZ/nN pair stride for capKb e8m0 cols: RoundUp(capKb,2)/2; official MX exercises capKb <= 8 (L1 K <= 256).
__aicore__ inline uint32_t MxScaleCapPairStride(uint32_t capKb)
{
    return ((capKb + 1) & ~1u) / 2;
}

}  // namespace Catlass::Gemm::Tile

namespace Catlass::Gemm::helper {
// CANN fp8 types differ from catlass float8_e4m3_t: fp32 accumulators under __DAV_C310__; 3510 headers specialize them.
#if defined(__DAV_C310__) && (!defined(CATLASS_ARCH) || CATLASS_ARCH != 3510)
template <>
struct ElementAccumulatorSelector<fp8_e4m3fn_t, fp8_e4m3fn_t> {
    using ElementAccumulator = float;
};
template <>
struct ElementAccumulatorSelector<fp8_e5m2_t, fp8_e5m2_t> {
    using ElementAccumulator = float;
};
template <>
struct ElementAccumulatorSelector<fp8_e4m3fn_t, fp8_e5m2_t> {
    using ElementAccumulator = float;
};
template <>
struct ElementAccumulatorSelector<fp8_e5m2_t, fp8_e4m3fn_t> {
    using ElementAccumulator = float;
};
#endif  // !CATLASS_ARCH 3510
}  // namespace Catlass::Gemm::helper

namespace Catlass::Gemm::Tile {

using namespace AscendC;
template <class Element>
struct IsMxFp8Payload {
    static constexpr bool value = std::is_same_v<Element, fp8_e4m3fn_t> || std::is_same_v<Element, fp8_e5m2_t>;
};

// L0 "mx" type element carrying the merged-scale format; the primary passes non-fp8 elements through untouched.
template <class Element>
struct MxL0Element {
    using type = Element;
};
#if defined(__DAV_C310__)
template <>
struct MxL0Element<fp8_e4m3fn_t> {
    using type = mx_fp8_e4m3_t;
};
template <>
struct MxL0Element<fp8_e5m2_t> {
    using type = mx_fp8_e5m2_t;
};
#endif  // __DAV_C310__

// Accumulator trait bypassing the catlass selector for MX fp8 payloads; MX Mmad always accumulates in fp32.
template <class ElementA, class ElementB, bool IsMx = IsMxFp8Payload<ElementA>::value>
struct DfcAccumulator {
    using type = typename ::Catlass::Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
};
template <class ElementA, class ElementB>
struct DfcAccumulator<ElementA, ElementB, true> {
    using type = float;
};

// Direct-Mmad wrapper for the MX fp8 path over the L0 mx tensors the fused LoadData made; declared-only off A5.
#if defined(__DAV_C310__)
template <class MxL0A, class MxL0B>
struct MxTileMmad {
    CATLASS_DEVICE
    MxTileMmad() {}

    CATLASS_DEVICE
    void operator()(AscendC::LocalTensor<float> const &l0CTensor, AscendC::LocalTensor<MxL0A> const &l0ATensor,
                    AscendC::LocalTensor<MxL0B> const &l0BTensor, uint32_t m, uint32_t n, uint32_t k,
                    bool initC = true, uint8_t unitFlag = 0)
    {
        uint32_t kAlign = (k + 63u) & ~63u;  // MX requires k % 64 == 0
        if constexpr (std::is_same_v<MxL0A, AscendC::mx_fp8_e4m3_t> &&
                      std::is_same_v<MxL0B, AscendC::mx_fp8_e4m3_t>) {
            // Explicit-scale mad_mx: pass scale at payloadAddr/16, where the fused LoadData wrote the companion scale.
            uint64_t aScale = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(l0ATensor.GetPhyAddr())) / 16;
            uint64_t bScale = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(l0BTensor.GetPhyAddr())) / 16;
            mad_mx(reinterpret_cast<__cc__ float *>(l0CTensor.GetPhyAddr()),
                   reinterpret_cast<__ca__ float8_e4m3_t *>(l0ATensor.GetPhyAddr()), aScale,
                   reinterpret_cast<__cb__ float8_e4m3_t *>(l0BTensor.GetPhyAddr()), bScale,
                   static_cast<uint16_t>(m), static_cast<uint16_t>(kAlign), static_cast<uint16_t>(n), unitFlag, true,
                   false, initC);
        } else {
            AscendC::MmadParams params;
            params.m = m;
            params.n = n;
            params.k = kAlign;
            params.unitFlag = unitFlag;
            params.cmatrixInitVal = initC;
            params.disableGemv = true;
            AscendC::Mmad(l0CTensor, l0ATensor, l0BTensor, params);
        }
    }
};

// ---- GM -> L1 scale staging (issued on the MTE1 pipe with the A/B data copies) ----

// A scale: GM row-major e8m0 [rows, cols] -> L1 zZ (Dn2Nz); cols is live kb, L1 keeps the capKb capacity layout.
__aicore__ inline void MxScaleGmToL1A(AscendC::LocalTensor<uint8_t> &dstL1, AscendC::GlobalTensor<uint8_t> srcGm,
                                      uint32_t rows, uint32_t cols, uint32_t rowStrideBytes, uint32_t capKb)
{
    uint32_t nHalves = (cols + 1) / 2;  // kb pairs (MX_SCALE_COPY_GROUP_NUM = 2)

    AscendC::LocalTensor<half> dstHalf = dstL1.ReinterpretCast<half>();
    AscendC::GlobalTensor<half> srcHalf = srcGm.ReinterpretCast<half>();

    AscendC::Dn2NzParams params;
    params.dnNum = 1;
    params.nValue = nHalves;
    params.dValue = rows;
    params.srcDnMatrixStride = 0;
    params.srcDValue = (rowStrideBytes + 1) / 2;  // halves per GM scale row
    params.dstNzC0Stride = MxScaleCapPairStride(capKb);
    params.dstNzNStride = 1;
    params.dstNzMatrixStride = 0;
    AscendC::DataCopy(dstHalf, srcHalf, params);
}

// B scale: official ColumnMajor->nN Dn2Nz; GM is [N, kbRow], kb pairs interleaved as 2B, padded kbRow row stride.
__aicore__ inline void MxScaleGmToL1B(AscendC::LocalTensor<uint8_t> &dstL1, AscendC::GlobalTensor<uint8_t> srcGm,
                                      uint32_t kb, uint32_t nRows, uint32_t kbRowTotal, uint32_t capKb)
{
    uint32_t nHalves = (kb + 1) / 2;  // official: CeilDiv<MX_SCALE_COPY_GROUP_NUM>(rows=kb)

    AscendC::LocalTensor<half> dstHalf = dstL1.ReinterpretCast<half>();
    AscendC::GlobalTensor<half> srcHalf = srcGm.ReinterpretCast<half>();

    AscendC::Dn2NzParams params;
    params.dnNum = 1;
    params.nValue = nHalves;
    params.dValue = nRows;
    params.srcDnMatrixStride = 0;
    params.srcDValue = (kbRowTotal + 1) / 2;  // official: CeilDiv<2>(padded kb row stride), in halves
    params.dstNzC0Stride = MxScaleCapPairStride(capKb);
    params.dstNzNStride = 1;
    params.dstNzMatrixStride = 0;
    AscendC::DataCopy(dstHalf, srcHalf, params);
}

// ---- L1 -> L0 fused MX load: one LoadData ships payload + e8m0 companion; yStart = kbStart/2 on both sides. ----
__aicore__ inline void MxLoadParamsA(AscendC::LoadData2DParamsV2 &params, AscendC::LoadData2DMxParams &mxParams,
                                     uint32_t mActual, uint32_t kActual, uint32_t l1TileM, uint32_t capKb,
                                     uint32_t mStart16, uint32_t kbStart)
{
    uint32_t mStep = (mActual + 15) / 16;

    params.mStartPosition = mStart16;
    params.kStartPosition = kbStart;
    params.mStep = mStep;
    params.kStep = (kActual + 31) / 32;
    params.srcStride = (l1TileM + 15) / 16;
    params.dstStride = mStep;
    params.ifTranspose = false;

    mxParams.xStartPosition = mStart16;
    mxParams.yStartPosition = kbStart / 2;
    mxParams.xStep = mStep;
    mxParams.yStep = (kActual + 63) / 32 / 2;
    mxParams.srcStride = MxScaleCapPairStride(capKb);
    mxParams.dstStride = mxParams.yStep;
}

template <class MxL0A, class ElementA>
__aicore__ inline void MxLoadL1ToL0A(AscendC::LocalTensor<MxL0A> dstL0, AscendC::LocalTensor<ElementA> srcL1,
                                     AscendC::LocalTensor<uint8_t> scaleL1, uint32_t mActual, uint32_t kActual,
                                     uint32_t l1TileM, uint32_t mStart16, uint32_t kbStart, uint32_t capKb)
{
    // Whole-tensor form: srcL1 is the FULL L1 stage; the m/k window comes from start positions, dst is the L0A base.
    AscendC::LoadData2DParamsV2 params;
    AscendC::LoadData2DMxParams mxParams;
    MxLoadParamsA(params, mxParams, mActual, kActual, l1TileM, capKb, mStart16, kbStart);
    AscendC::LoadData(dstL0, srcL1, scaleL1.template ReinterpretCast<float8_e8m0_t>(), params, mxParams);
}

// B side (zN->nZ, transposing): mStep=ceil(K/16), kStep=ceil(N/32), xStep=ceil(N/16), yStep=ceil(kb/2), fixed strides.
__aicore__ inline void MxLoadParamsB(AscendC::LoadData2DParamsV2 &params, AscendC::LoadData2DMxParams &mxParams,
                                     uint32_t kActual, uint32_t nActual, uint32_t capKb, uint32_t kbStart = 0)
{
    uint32_t kAlign = (kActual + 63u) & ~63u;
    uint32_t kbPairs = ((kActual + 31) / 32 + 1) / 2;

    params.mStartPosition = 0;
    params.kStartPosition = 0;
    params.mStep = (kAlign + 15) / 16;
    params.kStep = nActual / MX_ELE_PER_C0_1B;
    params.srcStride = 1;
    params.dstStride = 1;
    params.ifTranspose = true;

    // Same yStartPosition = kb/2 rule as the A side: the second L0 k-part reads the scale's second pair range.
    mxParams.xStartPosition = 0;
    mxParams.yStartPosition = kbStart / 2;
    mxParams.xStep = (nActual + 15) / 16;
    mxParams.yStep = kbPairs;
    mxParams.srcStride = MxScaleCapPairStride(capKb);
    mxParams.dstStride = kbPairs;
}

template <class MxL0B, class ElementB>
__aicore__ inline void MxLoadL1ToL0B(AscendC::LocalTensor<MxL0B> dstL0, AscendC::LocalTensor<ElementB> srcL1,
                                     AscendC::LocalTensor<uint8_t> scaleL1, uint32_t kActual, uint32_t nActual,
                                     uint32_t kbStart, uint64_t l0BDataOffsetBytes, uint32_t capKb)
{
    (void)l0BDataOffsetBytes;
    AscendC::LoadData2DParamsV2 params;
    AscendC::LoadData2DMxParams mxParams;
    MxLoadParamsB(params, mxParams, kActual, nActual, capKb, kbStart);
    AscendC::LoadData(dstL0, srcL1, scaleL1.template ReinterpretCast<float8_e8m0_t>(), params, mxParams);
}

#else  // !__DAV_C310__

// Declared-only off A5: int8 TUs name these in discarded if constexpr branches, so names must exist but never link.
template <class MxL0A, class MxL0B>
struct MxTileMmad;
__aicore__ void MxScaleGmToL1A(AscendC::LocalTensor<uint8_t> &dstL1, AscendC::GlobalTensor<uint8_t> srcGm,
                               uint32_t rows, uint32_t cols, uint32_t rowStrideBytes, uint32_t capKb);
__aicore__ void MxScaleGmToL1B(AscendC::LocalTensor<uint8_t> &dstL1, AscendC::GlobalTensor<uint8_t> srcGm,
                               uint32_t kb, uint32_t nRows, uint32_t kbRowTotal, uint32_t capKb);
template <class MxL0A, class ElementA>
__aicore__ void MxLoadL1ToL0A(AscendC::LocalTensor<MxL0A> dstL0, AscendC::LocalTensor<ElementA> srcL1,
                              AscendC::LocalTensor<uint8_t> scaleL1, uint32_t mActual, uint32_t kActual,
                              uint32_t l1TileM, uint32_t mStart16, uint32_t kbStart, uint32_t capKb);
template <class MxL0B, class ElementB>
__aicore__ void MxLoadL1ToL0B(AscendC::LocalTensor<MxL0B> dstL0, AscendC::LocalTensor<ElementB> srcL1,
                              AscendC::LocalTensor<uint8_t> scaleL1, uint32_t kActual, uint32_t nActual,
                              uint32_t kbStart, uint64_t l0BDataOffsetBytes, uint32_t capKb);

#endif  // __DAV_C310__

}  // namespace Catlass::Gemm::Tile

#endif  // MX_GEMM_COPIES_HPP
