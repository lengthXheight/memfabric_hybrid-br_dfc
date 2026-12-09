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

// Prefill dispatch stage: the multi-core moe pipeline (mrgsort variant by tilingKey); counts go to the exchange window.
struct PrefillDispatchStage {
    template<class ElementD2, class ParamsT, class WorkspaceInfoT>
    __aicore__ inline static void Run(ParamsT const &params, WorkspaceInfoT const &workspaceInfo,
                                      GM_ADDR localTokenPerExpert, uint64_t moeWsOff)
    {
        // Moe output goes to local workspace (follows fused_deep_moe EXEC_FLAG_DEEP_FUSE).
        // Shared expert (approach B): reuse the routed int8 quant of x.
        moe_init_routing_quant<ElementD2>(
            reinterpret_cast<GM_ADDR>(params.ptrA), params.expertIdx, params.moeInitRoutingQuantScale,
            workspaceInfo.ptrMoeExpandedX, workspaceInfo.ptrMoeExpandedScale, workspaceInfo.expandedRowIdx,
            localTokenPerExpert, params.expertTokensBeforeCapacity,
            nullptr, // dynamicQuantScale: MX consumes the block scale in-row
            reinterpret_cast<GM_ADDR>(reinterpret_cast<__gm__ uint8_t *>(params.ptrWorkspace) + moeWsOff),
            &params.moeInitRoutingQuantTilingData, params.initRoutingQuantTilingKey, workspaceInfo.ptrAShared,
            workspaceInfo.ptrASharedScale, params.sharedExpert != 0, params.profBuf, params.profTracePerCore);
    }
};

struct PrefillPolicy {
    // Scenario: only prefill runs the balance planner, so compile-time splits key off this.
    static constexpr bool kPrefill = true;

    // CountSource: per-expert counts are discovered per launch via PublishMetaSlice/CrossRankSync.
    static constexpr bool kFixedSlotCount = false;

    // WeightSource Resident: weights stay in the caller's buffers for the whole run.
    static constexpr bool kStreamedWeights = false;

    // ExpertListSource: the balance planner may replace the identity list and pull layout (balance != 0).
    static constexpr bool kExpertBalance = true;

    // Every (expert group, source rank) pull segment is sliced over coreNum/EP lanes (ResolvePullSlices).
    static constexpr bool kMultiCorePull = true;

    using DispatchStage = PrefillDispatchStage;
};

} // namespace ZbalCam

#endif // ZBAL_DFC_POLICY_PREFILL_POLICY_H
