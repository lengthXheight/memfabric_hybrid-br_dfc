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

/* Decode scenario policy: picks the dispatch stage for the decode TUs. int8 x
 * runs the single-core collector (DispatchOneCore) with the same output
 * contract as prefill; fp8 (MX weights) keeps the prefill dispatch stage until
 * the MX collector lands. Inherits everything else from PrefillPolicy.
 */

#ifndef ZBAL_DFC_POLICY_DECODE_POLICY_H
#define ZBAL_DFC_POLICY_DECODE_POLICY_H

#include "policy/prefill_policy.hpp"
#include "dispatch_ffn_combine_kernel/dispatch_onecore/dispatch_onecore.h"

namespace ZbalCam {

template <bool kMxWeights>
struct DecodeDispatchStage {
    static constexpr bool kOneCoreEnabled = true;
    template <class ElementD2, class ParamsT, class WorkspaceInfoT>
    __aicore__ inline static void Run(ParamsT const &params, WorkspaceInfoT const &workspaceInfo,
                                      GM_ADDR localTokenPerExpert, uint64_t moeWsOff)
    {
        if constexpr (kMxWeights || !kOneCoreEnabled) {
            PrefillDispatchStage::Run<ElementD2>(params, workspaceInfo, localTokenPerExpert, moeWsOff);
        } else {
            DispatchOneCore::Run<ElementD2>(params, workspaceInfo, localTokenPerExpert, moeWsOff);
        }
    }
};

template <bool kMxWeights = false>
struct DecodePolicy : public PrefillPolicy {
    using DispatchStage = DecodeDispatchStage<kMxWeights>;

    // Balance is a prefill-only feature: decode workloads are too small for the
    // planner, so the TU must not instantiate any planner code.
    static constexpr bool kExpertBalance = false;

    // Decode slices the token pull like prefill; empty slices cost nothing
    // beyond the static lane bookkeeping.
    static constexpr bool kMultiCorePull = true;
};

}  // namespace ZbalCam

#endif  // ZBAL_DFC_POLICY_DECODE_POLICY_H
