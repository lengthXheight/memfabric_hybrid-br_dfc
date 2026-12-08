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

#ifndef DISPATCH_FFN_COMBINE_GEMM_CONFIGS_HPP
#define DISPATCH_FFN_COMBINE_GEMM_CONFIGS_HPP

// GEMM config bundles (tile shapes, Mmad policy, tile copy, block wrapper); the TU must fix CATLASS_ARCH first.
#include "kernel_operator.h"
#include "zbal_catlass_compat.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/layout/layout.hpp"
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#if defined(ZBAL_ASCEND_NPU_A5)
#include "catlass/gemm/block/block_mmad_mx_a8w4.hpp"
#include "catlass/gemm/block/block_mx_a8w4_prologue.hpp"
#endif // ZBAL_ASCEND_NPU_A5

namespace Catlass::Gemm::Kernel {

// Keeps the element types (half, float8_e4m3_t, ...) independent of the includer's using-directives.
using namespace AscendC;

// Official Catlass TLA MX stack for the fp8/W4A8 path; GMM1/GMM2 differ only in e8m0 scale layouts, ElementC is fp16.
template <class Arch, class Element, class ElementC, class ScaleLayoutA, class ScaleLayoutB>
struct MxOfficialGemm {
    using Scale = float8_e8m0_t;
    using Dispatch = Gemm::MmadMx<Arch, true, 16>;
    using L1 = tla::Shape<Int<256>, Int<256>, Int<256>>;
    using L0 = tla::Shape<Int<256>, Int<256>, Int<128>>;
    using Copy = Gemm::Tile::PackedMxTileCopyTla<Arch, Element, layout::RowMajor, Element, layout::ColumnMajor,
                                                 Scale, ScaleLayoutA, Scale, ScaleLayoutB, ElementC,
                                                 layout::RowMajor, uint8_t>;
    using Block = Gemm::Block::BlockMmadTla<Dispatch, L1, L0, Element, Element, ElementC, uint8_t, Copy>;
};

// zbal-only on top of the 3510 gate: the A8W4 block and its prologue are A5 sources, not catlass ones.
#if defined(ZBAL_ASCEND_NPU_A5)
// AIV unpacks FP4 weights into a shared AIC buffer; PER_TENSOR compensates for the 64x scaling of FP4 unpacking.
// PackedLayout is the prologue-side GM payload: prefill ships K32 x N16 Weight4BitnZ fractals, decode stays
// ColumnMajor. The AIC-side L1B type is always fp8 nZ, so only the AIV prologue reads the packed layout.
struct W4A8Gemm {
    using Arch = Catlass::Arch::Ascend950;
    using A = float8_e4m3_t;
    using B = float4_e2m1x2_t;
    template <class TileShape>
    using L1 = tla::Shape<Int<TileShape::M>, Int<TileShape::N>, Int<TileShape::K>>;
    template <class TileShape>
    using L0 = tla::Shape<Int<TileShape::M>, Int<TileShape::N>, Int<128>>;
    // Prefill keeps two L1B stages so the AIV FP4->E4M3 producer overlaps the AIC MMAD of the previous tile;
    // decode keeps one, matching the vendor prologue's single-stage UB layout (ND payload).
    template <uint32_t L1BStages>
    using Dispatch = Gemm::MmadA8W4Mx<Arch, true, false, 16, 1, 2, L1BStages, 2, 2>;

    template <class ScaleA, class ScaleB, class PackedLayout = layout::ColumnMajor>
    using Copy = Gemm::Tile::PackedMxA8W4TileCopyTla<
        Arch, A, layout::RowMajor, B, PackedLayout, A, layout::nZ, float8_e8m0_t, ScaleA,
        float8_e8m0_t, ScaleB, half, layout::RowMajor, void, false, Gemm::Tile::ScaleGranularity::PER_TENSOR>;

    template <class TileShape, class ScaleA, class ScaleB, uint32_t L1BStages = 1>
    using Block = Gemm::Block::BlockMmadA8W4Mx<Dispatch<L1BStages>, L1<TileShape>, L0<TileShape>, A, A, half, void,
                                               Copy<ScaleA, ScaleB>>;
};
#endif // ZBAL_ASCEND_NPU_A5

}  // namespace Catlass::Gemm::Kernel
#endif // CATLASS_ARCH == 3510

#endif  // DISPATCH_FFN_COMBINE_GEMM_CONFIGS_HPP
