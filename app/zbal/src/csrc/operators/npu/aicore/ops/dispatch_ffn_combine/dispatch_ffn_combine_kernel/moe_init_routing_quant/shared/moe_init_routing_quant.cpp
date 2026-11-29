/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_init_routing_quant.cpp
 * \brief MoE init-routing entry: dispatches the whole route on tilingKey. Full-load keys (21000 dynamic int8, plus
 *        23000/24000 MX fp8 on A5) run one fused kernel; the remaining routed keys run sort -> expert count ->
 *        src to dst -> gather as separate stages over the shared workspace.
 * \note Included into the DFC kernel TUs instead of being built as its own translation unit; returns early on AIC.
 *       Routing is dropless and dynamic-quant only, so routed keys are 10000 + quantMode*1000 + multiCoreSort*10 with
 *       quantMode 1 (dynamic per-token int8) or 3/4 (MX fp8); full-load keys are 20000-based.
 */
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/shared/moe_init_routing_quant_tiling_struct.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/sort/moe_sort_one_core.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/sort/moe_sort_multi_core.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/sort/moe_merge_extract.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/expand/moe_expert_token_count.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/expand/moe_expanded_row_idx.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/fullload/moe_fullload_dynamic_int8_quant.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/fullload/moe_fullload_dynamic_mx_quant.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/gather/moe_gather_dynamic_int8_quant.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/gather/moe_gather_dynamic_mx_quant.h"

using namespace AscendC;
using namespace MoeInitRoutingQuant;
using namespace optiling;

template <class DTYPE_X = bfloat16_t>
__aicore__ inline void moe_init_routing_quant(GM_ADDR x, GM_ADDR expertIdx, GM_ADDR scale, GM_ADDR expandedX,
                                              GM_ADDR expandedRowIdx, GM_ADDR expertTokensCountOrCumsum,
                                              GM_ADDR expertTokensBeforeCapacity, GM_ADDR dynamicQuantScale,
                                              GM_ADDR workspace, const MoeInitRoutingQuantTilingData *tilingData,
                                              uint64_t tilingKey, GM_ADDR sharedAGm = nullptr,
                                              GM_ADDR sharedScaleGm = nullptr, bool sharedExpert = false,
                                              __gm__ uint64_t *profBuf = nullptr, uint64_t profTracePerCore = 0)
{
    if (g_coreType == AIC) {
        return;
    }

    if (workspace == nullptr) {
        return;
    }
    // Same lane numbering as the enclosing DFC kernel, so the routing stages land on their own lanes' rows.
    const uint32_t profLane = 3 * get_block_idx() + 1 + get_subblockid();

#ifdef __DAV_C310__
    if (tilingKey == 23000 || tilingKey == 24000) {  // MX fp8 quant full load (e4m3/e5m2)
        TPipe sortPipe;
        if (tilingKey == 23000) {
            MoeFullLoadDynamicMxQuant<DTYPE_X, fp8_e4m3fn_t> op;
            op.Init(x, expertIdx, expandedX, expandedRowIdx, expertTokensCountOrCumsum, scale, dynamicQuantScale,
                    workspace, tilingData, &sortPipe, sharedAGm, sharedScaleGm, sharedExpert);
            op.Process();
        } else {
            MoeFullLoadDynamicMxQuant<DTYPE_X, fp8_e5m2_t> op;
            op.Init(x, expertIdx, expandedX, expandedRowIdx, expertTokensCountOrCumsum, scale, dynamicQuantScale,
                    workspace, tilingData, &sortPipe, sharedAGm, sharedScaleGm, sharedExpert);
            op.Process();
        }
        sortPipe.Destroy();
        return;
    }
#endif  // __DAV_C310__

    if (tilingKey == 21000) {  // dynamic int8 quant full load
        TPipe sortPipe;
        MoeFullLoadDynamicInt8Quant<DTYPE_X> op;
        op.Init(x, expertIdx, expandedX, expandedRowIdx, expertTokensCountOrCumsum, scale, dynamicQuantScale, workspace,
                tilingData, &sortPipe, sharedAGm, sharedScaleGm, sharedExpert);
        op.Process();
        sortPipe.Destroy();
        return;
    }

    // sort
    zbal::ZBAL_PROF_START_LANE(profBuf, profTracePerCore, profLane, ZBAL_PROF_DFC_INIT_SORT);
    if (tilingKey == 11000 || tilingKey == 13000 || tilingKey == 14000) {
        TPipe sortPipe;
        MoeSortOneCore op;
        op.Init<MoeInitRoutingQuantTilingData>(expertIdx, expertTokensCountOrCumsum, expertTokensBeforeCapacity,
                                               workspace, tilingData, &sortPipe);
        op.Process();
        sortPipe.Destroy();
    } else if (tilingKey == 11010 || tilingKey == 13010 || tilingKey == 14010) {
        TPipe sortPipe;
        MoeSortMultiCore op;
        op.Init<MoeInitRoutingQuantTilingData>(expertIdx, expertTokensCountOrCumsum, expertTokensBeforeCapacity,
                                               workspace, tilingData, &sortPipe);
        op.Process();
        sortPipe.Destroy();
    }
    zbal::ZBAL_PROF_STOP_LANE(profBuf, profTracePerCore, profLane, ZBAL_PROF_DFC_INIT_SORT);

    if (tilingKey == 11000 || tilingKey == 11010 || tilingKey == 13000 || tilingKey == 13010 ||
        tilingKey == 14000 || tilingKey == 14010) {  // count, expandedRowIdx
        if (tilingData->expertTokensCountOrCumsumFlag != EXERPT_TOKENS_NONE) {
            zbal::ZBAL_PROF_START_LANE(profBuf, profTracePerCore, profLane, ZBAL_PROF_DFC_INIT_COUNT);
            TPipe expertTokenOutPipe;
            MoeExpertTokenCount expertTokenCountOp;
            expertTokenCountOp.Init<MoeInitRoutingQuantTilingData>(expertTokensCountOrCumsum,
                                                                   expertTokensBeforeCapacity, workspace, tilingData,
                                                                   &expertTokenOutPipe);
            expertTokenCountOp.Process();
            expertTokenOutPipe.Destroy();
            zbal::ZBAL_PROF_STOP_LANE(profBuf, profTracePerCore, profLane, ZBAL_PROF_DFC_INIT_COUNT);
        }
        zbal::ZBAL_PROF_START_LANE(profBuf, profTracePerCore, profLane, ZBAL_PROF_DFC_INIT_EXPAND);
        TPipe expandedRowIdxPipe;
        MoeExpandedRowIdx expandedRowIdxOp;
        expandedRowIdxOp.Init<MoeInitRoutingQuantTilingData>(expandedRowIdx, workspace, tilingData,
                                                             &expandedRowIdxPipe);
        expandedRowIdxOp.Process();
        expandedRowIdxPipe.Destroy();
        zbal::ZBAL_PROF_STOP_LANE(profBuf, profTracePerCore, profLane, ZBAL_PROF_DFC_INIT_EXPAND);
    }

    if (tilingKey == 11000 || tilingKey == 11010) {
        zbal::ZBAL_PROF_START_LANE(profBuf, profTracePerCore, profLane, ZBAL_PROF_DFC_INIT_GATHER);
        TPipe gatherPipe;
        MoeGatherDynamicInt8Quant<DTYPE_X> gatherDynamicInt8QuantOp;
        gatherDynamicInt8QuantOp.Init(x, scale, expandedRowIdx, expandedX, dynamicQuantScale, workspace, tilingData,
                                      &gatherPipe, sharedAGm, sharedScaleGm, sharedExpert);
        gatherDynamicInt8QuantOp.Process();
        gatherPipe.Destroy();
        zbal::ZBAL_PROF_STOP_LANE(profBuf, profTracePerCore, profLane, ZBAL_PROF_DFC_INIT_GATHER);
    }
#ifdef __DAV_C310__
    else if (tilingKey == 13000 || tilingKey == 13010 || tilingKey == 14000 || tilingKey == 14010) {
        // MX fp8 gather quant: gather x rows for expandedRowIdx, MX-quantize into the [payload|e8m0] cols+512 layout.
        zbal::ZBAL_PROF_START_LANE(profBuf, profTracePerCore, profLane, ZBAL_PROF_DFC_INIT_GATHER);
        TPipe gatherPipe;
        if (tilingKey == 13000 || tilingKey == 13010) {
            MoeGatherDynamicMxQuant<DTYPE_X, fp8_e4m3fn_t> gatherDynamicMxQuantOp;
            gatherDynamicMxQuantOp.Init(x, scale, expandedRowIdx, expandedX, workspace, tilingData, &gatherPipe,
                                        sharedAGm, sharedScaleGm, sharedExpert);
            gatherDynamicMxQuantOp.Process();
        } else {
            MoeGatherDynamicMxQuant<DTYPE_X, fp8_e5m2_t> gatherDynamicMxQuantOp;
            gatherDynamicMxQuantOp.Init(x, scale, expandedRowIdx, expandedX, workspace, tilingData, &gatherPipe,
                                        sharedAGm, sharedScaleGm, sharedExpert);
            gatherDynamicMxQuantOp.Process();
        }
        gatherPipe.Destroy();
        zbal::ZBAL_PROF_STOP_LANE(profBuf, profTracePerCore, profLane, ZBAL_PROF_DFC_INIT_GATHER);
    }
#endif  // __DAV_C310__
}
