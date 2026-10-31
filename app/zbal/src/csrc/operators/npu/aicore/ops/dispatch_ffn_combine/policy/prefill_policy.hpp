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

/* Prefill scenario policy: cross-rank count discovery + resident weights. */

#ifndef ZBAL_DFC_POLICY_PREFILL_POLICY_H
#define ZBAL_DFC_POLICY_PREFILL_POLICY_H

#include "kernel_operator.h"

namespace ZbalCam {

// Prefill dispatch stage: the multi-core moe pipeline (mrgsort one/multi-core
// variants chosen by tilingKey). Counts go to the zbal exchange window for
// cross-rank aggregation.
struct PrefillDispatchStage {
    template <class ElementD2, class ParamsT, class WorkspaceInfoT>
    __aicore__ inline static void Run(ParamsT const &params, WorkspaceInfoT const &workspaceInfo,
                                      GM_ADDR localTokenPerExpert, uint64_t moeWsOff)
    {
        // Moe output goes to local workspace (follows fused_deep_moe EXEC_FLAG_DEEP_FUSE).
        moe_init_routing_quant_v2<ElementD2>(
            reinterpret_cast<GM_ADDR>(params.ptrA), params.expertIdx, params.moeInitRoutingQuantV2Scale,
            params.moeInitRoutingQuantV2Offset,
            workspaceInfo.ptrMoeExpandedX, workspaceInfo.expandedRowIdx,
            localTokenPerExpert, params.expertTokensBeforeCapacity,
            nullptr,  // dynamicQuantScale: MX consumes the block scale in-row
            reinterpret_cast<GM_ADDR>(reinterpret_cast<__gm__ uint8_t *>(params.ptrWorkspace) + moeWsOff),
            &params.moeInitRoutingQuantV2TilingData,
            params.initRoutingQuantTilingKey);
    }
};

struct PrefillPolicy {
    // CountSource = cross-rank discovery: per-expert row counts are discovered
    // each launch via PublishMetaSlice/CrossRankSync.
    static constexpr bool kFixedSlotCount = false;

    // WeightSource = Resident: weights stay in the caller's device buffers for
    // the whole run. The Streamed variant lives in prefill_streamed.hpp.
    static constexpr bool kStreamedWeights = false;

    // ExpertListSource = plan-driven compute list: the balance planner
    // (policy/prefill_planner.hpp) may replace the identity expert list and the
    // pull layout when the launch enables it (balanceToken > 0). The identity path
    // stays byte-identical to the un-balanced execution.
    static constexpr bool kExpertBalance = true;

    // Token pull slices every (expert group, source rank) segment over
    // coreNum/EP lanes per source on every build and chip (see
    // ResolvePullSlices).
    static constexpr bool kMultiCorePull = true;

    using DispatchStage = PrefillDispatchStage;
};

}  // namespace ZbalCam

#endif  // ZBAL_DFC_POLICY_PREFILL_POLICY_H
