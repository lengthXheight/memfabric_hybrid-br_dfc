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

// Vendored MX (microscaling fp8) staging helpers for the dfc BlockMmad fp8 branch.
//
// All formulas below replicate the OFFICIAL catlass v1.6.3
// Ascend950 MX sources verbatim (no parameter guessing):
//   - GM->L1 scale staging: include/catlass/gemm/tile/ascend950/copy_gm_to_l1.hpp
//     (A RowMajor->zZ via Dn2Nz, B RowMajor->nN via Nd2Nz).
//   - L1->L0 fused loads (payload + e8m0 scale in one LoadData instruction):
//     include/catlass/gemm/tile/ascend950/copy_l1_to_l0a.hpp / copy_l1_to_l0b.hpp
//     (the "TensorMxScale" 3-tensor overloads of TileCopyTla).
//   - Mmad: generic AscendC::Mmad + MmadParams over mx_fp8_* L0 tensors (the
//     v1.6.3 TileMmadTla form; resolves to the MX instruction that consumes
//     the l0scale companion area).
//   - L1 scale layouts from tla::MakeMxScaleLayout (include/tla/layout.hpp):
//     zZ ((16,M/16),(2,kb/2)) stride ((2, RoundUp(kb,2)*16),(1,32));
//     nN ((2,kb/2),(16,N/16)) stride ((1,32),(2, RoundUp(kb,2)*16)).
//
// Conventions:
//   - A payload: gmA fp8 rows, dense K bytes per row; A scale: gmXScale8 row-major
//     [maxOutputSize, Align32(Ceil(K/32))] e8m0 (OCP biased-127).
//   - B payload: w1 fp8 in the same zN fractal layout as the int8 weights; B scale
//     GM per expert = official RowMajor-B layout [kbPair, N, 2] (kb-pair outer,
//     2 interleaved e8m0 bytes per N entry; tla MakeMxScaleLayout RowMajor isB).
//   - e8m0 scale bytes are OCP MX biased (byte b -> 2^(b-127)).
//   - L1 scale tiles keep the FIXED 16-kb capacity strides of the L1 k-tile
//     (512 elements), so staging/loads stay constant across k-tiles. The active
//     configs have K % 512 == 0 (no tail k-tile); a tail tile would need L1 zero
//     padding (PadMxKAL1Zero) before the fused load reads past the live kb count.

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/helper.hpp"

namespace Catlass::Gemm::Tile {

using namespace AscendC;

constexpr uint32_t MX_ELE_PER_C0_1B = 32;  // 1-byte elements per 32B C0

// Fixed-capacity scale stride in 32B units for an L1 k-tile of capKb e8m0
// columns: RoundUp(capKb,2)/2 (the zZ row-group stride and the nN n-group
// stride share the formula). Official MX examples only exercise capKb <= 8
// (L1 K <= 256); larger capacities have no hardware precedent, so the fp8
// GEMM1 keeps its L1 K at 256.
__aicore__ inline uint32_t MxScaleCapPairStride(uint32_t capKb)
{
    return ((capKb + 1) & ~1u) / 2;
}

}  // namespace Catlass::Gemm::Tile

namespace Catlass::Gemm::helper {
// The CANN fp8 payload typedefs (fp8_e4m3fn_t / fp8_e5m2_t, printed __fp8e4m3)
// are distinct types from catlass's float8_e4m3_t/float8_e5m2_t spelling, so
// the accumulator selector misses them (TileCopy/TileMmad class-scope aliases
// fail to compile in the fp8 TUs). Give them the fp32 accumulator the MX Mmad
// produces. Under CATLASS_ARCH=3510 the official headers provide these
// specializations themselves; ours would be redefinitions.
// __DAV_C310__ additionally gates on the A5 vector-capability macro: on the
// A3 toolchain the two fp8 typedefs collapse onto plain unsigned char (and
// float8_*/GlobalTensor::ReinterpretCast/disableGemv do not exist), so every
// MX construct below compiles out there - the int8 merged-image TUs never
// instantiate any of it.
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
    static constexpr bool value =
        std::is_same_v<Element, fp8_e4m3fn_t> || std::is_same_v<Element, fp8_e5m2_t>;
};

// L0 "mx" element type carrying the merged-scale format for LoadData/Mmad.
// Primary passes the element through so non-fp8 instantiations never name the
// CANN mx types (they may not exist in every toolchain).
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

// Accumulator trait that never instantiates the catlass selector for MX fp8
// payloads (the selector's specializations may spell the fp8 types differently
// than the CANN typedefs used here); MX Mmad always accumulates in fp32.
template <class ElementA, class ElementB, bool IsMx = IsMxFp8Payload<ElementA>::value>
struct DfcAccumulator {
    using type = typename ::Catlass::Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
};
template <class ElementA, class ElementB>
struct DfcAccumulator<ElementA, ElementB, true> {
    using type = float;
};

// Direct-Mmad wrapper for the MX fp8 path: takes the L0 mx-format tensors
// (element types mx_fp8_*) the fused LoadData produced. Everything from here
// down names A5-only API surface (mad_mx builtins, float8_* spellings,
// GlobalTensor::ReinterpretCast, LoadData2DMxParams) and lives behind
// __DAV_C310__; non-A5 builds get a declared-only MxTileMmad because
// zbal_kernel_dispatch_ffn_combine.h names it in type aliases that are never
// instantiated on the int8 path.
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
            // Raw-builtin explicit-scale form (bisheng __clang_cce_aicore_functions.h):
            // mad_mx(C, A, scaleAddrA, B, scaleAddrB, M, K, N, ...) packs each scale
            // address into the operand word's high 32 bits, instead of relying on
            // the derived companion address of the plain 10-arg form. The fused
            // LoadData wrote the companion scale at payloadAddr/16 (dav-3510
            // LoadData2DL12L0ACal), so pass exactly that: if the output moves vs
            // the plain form, the derived convention differs from /16.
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

// A scale: GM row-major e8m0 [rows, cols] (rowStrideBytes per GM row) -> L1 zZ.
// Official formula: copy_gm_to_l1.hpp "MxScaleA RowMajor in and zZ out" (Dn2Nz).
// cols is the live kb count of this k-tile; the L1 buffer keeps the fixed
// capKb capacity layout so RC strides stay constant across k-tiles.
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

// B scale: official "MxScaleB ColumnMajor in and nN out" Dn2Nz specialization
// (copy_gm_to_l1.hpp ascend950 — the one backed by the example53 self-check on
// A5). The GM layout of that specialization's tla tensor is physically
// [N, kbRow] row-major with kb pairs interleaved as 2B units; its Dn2Nz maps
// kb to the n dimension as kb/2 pairs and N to the d dimension, with the
// source row stride being the padded kbRow bytes.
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

// ---- L1 -> L0 fused MX loads (official v1.6.3 TileCopyTla formulas) ----
// One LoadData instruction delivers the payload AND the e8m0 scale companion
// area; the two-step alternative (plain load + standalone load_cbuf_to_*_mx)
// leaves the scale merge ineffective on this hardware even with matching
// parameters, so the fused overload below is the only sanctioned route.
// dav-3510 ground truth (kernel_operator_mm_load2d_impl.h LoadData2DL12L0ACal):
// the 5-arg call decomposes into the ORDINARY load_cbuf_to_ca (payload, same
// instruction as the int8 chain) plus load_cbuf_to_ca_mx(scaleDst = dstAddr/16).
//
// A-side params (adv_api Detail::MxLoadDataToL0, whole-tensor form): the m/k
// sub-tile window inside the L1 stage is selected by the start positions, NOT
// by pointer slicing; the e8m0 pair window by yStartPosition = kbStart/2.
//   data: mStart = mOffset/16, kStart = kOffset/32, mStep = ceil(M/16),
//         kStep = ceil(K/32), srcStride = ceil(L1 tile M/16), dstStride = mStep;
//   mx:   xStart = mOffset/16, yStart = kbStart/2, xStep = mStep,
//         yStep = ceil(K/64), srcStride = fixed-capacity pair stride, dstStride = yStep.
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
    // Official whole-tensor form: srcL1 is the FULL L1 stage tile; the sub-tile
    // m/k window is selected by mStartPosition/kStartPosition and the e8m0 pair
    // window by yStartPosition. dst is the L0A stage base (one L0 tile per stage).
    AscendC::LoadData2DParamsV2 params;
    AscendC::LoadData2DMxParams mxParams;
    MxLoadParamsA(params, mxParams, mActual, kActual, l1TileM, capKb, mStart16, kbStart);
    AscendC::LoadData(dstL0, srcL1, scaleL1.template ReinterpretCast<float8_e8m0_t>(), params, mxParams);
}

// B-side params (copy_l1_to_l0b.hpp, "zN in and nZ out" TensorMxScale overload,
// L0N % 32 == 0 branch): data mStep = ceil(K/16), kStep = ceil(N/32), transposing;
// mx xStep = ceil(N/16) (n groups), yStep = ceil(kb/2), srcStride = nN n-group
// stride / 32 (fixed capacity), dstStride = yStep.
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

    // Same official yStartPosition = kb/2 formula as the A side: the second
    // L0 k-part of an L1 k-tile must read the scale's second pair range.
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

// Declared-only: int8 TUs reference MxTileMmad and the MX staging helpers
// inside if constexpr (IS_MX_FP8) branches, and the compiler binds those
// qualified names at template-definition context even for the discarded
// int8 instantiation - so the names must exist. None of them is ever
// instantiated without __DAV_C310__ (IS_MX_FP8 is false for every element
// type an A3 build sees), so the declarations never link.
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
