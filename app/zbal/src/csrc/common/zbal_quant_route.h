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

#ifndef ZBAL_QUANT_ROUTE_H
#define ZBAL_QUANT_ROUTE_H

#include <cstdint>

#include "zbal_def.h"

namespace zbal {
namespace quant {

// Route facts replace the per-site quantMode predicates: ask for the fact, add one branch per mode.
enum class RouteId : uint32_t {
    Int8 = 0,  // int8 weights and activations
    Mx8 = 1,   // fp8 weights, e8m0 block scales
    Mx4A8 = 2, // e2m1 weights packed two per byte, e4m3 activations, i.e. QUANT_MXFP4_W4A8
    Mx4A4 = 3, // reserved: e2m1 activations, lands with its own validator, launch table and TUs
};

// Quant mode the moe init-routing tiler must be built for; it shapes the token gather, not the GEMM.
enum class MoeRoutingQuant : uint32_t {
    Passthrough = 0, // int8 weights: forward the caller's quantMode (the DFC host enforces QUANT_BF16_2_INT8)
    Fp8E4M3 = 1,
    Fp8E5M2 = 2,
};

// Weight payload flavor, mapped once at each module boundary (zbal / torch / template types).
enum class WeightKind : uint32_t {
    Int8 = 0,
    Fp8E4M3 = 1,
    Fp8E5M2 = 2,
    E2M1 = 3,
    Other = 4,
};

struct Route {
    RouteId id;
    uint32_t aPayloadBits; // activation payload bit width in GM
    uint32_t bPayloadBits; // weight payload bit width in GM
    bool bWeightsNInDim1;  // B is [nle, N, K] in GM, so N rides in dim 1 instead of dim 2
    bool launchTransposeB; // EXEC_FLAG_TRANS_B handed to the kernel
    bool launchWeightNz;   // EXEC_FLAG_WEIGHT_NZ handed to the kernel
    MoeRoutingQuant moeRoutingQuant;
    bool dedicatedTilingKey; // tiling key carries maxOutputSize/scenarioMode/swigluLimit
};

// The clamp is an Mx4A8 deployment requirement, so this answer needs no tensor (it precedes the deref).
constexpr bool AllowsSwigluClamp(int64_t quantMode)
{
    return quantMode == QUANT_MXFP4_W4A8;
}

constexpr WeightKind WeightKindOf(zbal_datatype_t dataType)
{
    switch (dataType) {
        case ZBAL_DATA_TYPE_FP8_E4M3:
            return WeightKind::Fp8E4M3;
        case ZBAL_DATA_TYPE_FP8_E5M2:
            return WeightKind::Fp8E5M2;
        case ZBAL_DATA_TYPE_INT8:
            return WeightKind::Int8;
        default:
            return WeightKind::Other;
    }
}

// Mx4A8 keys off the mode (e2m1 weights may surface as int8), fp8 off the dtype; unknown modes stay int8.
constexpr Route RouteOf(int64_t quantMode, WeightKind weightKind)
{
    if (AllowsSwigluClamp(quantMode)) {
        return Route{RouteId::Mx4A8, 8, 4, true, true, false, MoeRoutingQuant::Fp8E4M3, true};
    }
    if (weightKind == WeightKind::Fp8E4M3) {
        return Route{RouteId::Mx8, 8, 8, true, false, true, MoeRoutingQuant::Fp8E4M3, false};
    }
    if (weightKind == WeightKind::Fp8E5M2) {
        return Route{RouteId::Mx8, 8, 8, true, false, true, MoeRoutingQuant::Fp8E5M2, false};
    }
    return Route{RouteId::Int8, 8, 8, false, false, true, MoeRoutingQuant::Passthrough, false};
}

} // namespace quant
} // namespace zbal

#endif // ZBAL_QUANT_ROUTE_H
