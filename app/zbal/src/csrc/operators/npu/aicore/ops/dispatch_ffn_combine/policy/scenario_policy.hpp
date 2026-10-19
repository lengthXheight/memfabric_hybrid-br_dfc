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

/* Scenario policy contract, shared by Prefill and Decode. A scenario policy is
 * a compile-time traits struct threaded into DispatchFFNCombineKernel as a
 * template parameter; the shared orchestration touches scenario variance only
 * through five seams - DispatchStage, AcquireTokenCounts, ResolveWeightSource,
 * ReleaseWeights, ExpertListSource - everything else (GEMM loops, SwiGLU,
 * combine, unpermute) is the shared math chain. Scenario differences never
 * become tilingKey branches or runtime ifs. Implemented by prefill_policy.hpp
 * and decode_policy.hpp; this header is the documentation anchor only.
 */

#ifndef ZBAL_DFC_POLICY_SCENARIO_POLICY_H
#define ZBAL_DFC_POLICY_SCENARIO_POLICY_H

// Deliberately no code: the contract above is implemented by prefill_policy.hpp
// and decode_policy.hpp; this header is the single documentation anchor.

#endif  // ZBAL_DFC_POLICY_SCENARIO_POLICY_H
