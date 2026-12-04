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
#ifndef ZBAL_ENV_HELPER_H
#define ZBAL_ENV_HELPER_H

#include <cstdlib>
#include <cstdint>
#include <string>

/* env variable for perf */
#define ENV_NAME_PROF_SWITCH              "ZBAL_PROF_ENABLE"
#define ENV_NAME_PROF_TRACING_COUNT       "ZBAL_PROF_MAX_TRACING_COUNT"
#define ENV_NAME_PROF_DIR                 "ZBAL_PROF_DIR"
#define ENV_NAME_HCCL_OP                  "ZBAL_HCCL_OP"
#define ENV_NAME_OP_DEFUALT_STREAM        "ZBAL_OP_DEFUALT_STREAM"
#define ENV_NAME_DFC_BALANCE              "ZBAL_DFC_BALANCE"
#define ENV_NAME_DFC_BALANCE_EXPERTS      "ZBAL_DFC_BALANCE_EXPERTS"
#define ENV_NAME_DFC_COMBINE_RELAY_ENABLE "ZBAL_DFC_COMBINE_RELAY_ENABLE"

namespace zbal {

struct DfcW2OffloadConfig {
    uint64_t poolW2Gva;
    uint64_t poolS2Gva;
    uint32_t ratio;
};

class EnvHelper {
public:
    static void Initialize() noexcept;
    static void DumpEnv() noexcept;
    /* ZBAL_DFC_BALANCE: prefill-only expert balance switch, on by default; decode never balances. */
    static bool DfcBalanceEnabled(int64_t scenarioMode);
    static bool DfcWeightUdmaEnabled();
    static bool DfcCombineRelayEnabled(int64_t scenarioMode, bool mx8, uint32_t ranks);
    /* Provable worst-case foreign-expert prefetch slots for one receiver under forced migration. */
    static uint32_t DfcBalanceSlotCnt(uint32_t epRankSize, uint32_t expertPerRank);
    /* ZBAL_DFC_BALANCE_EXPERTS: group-wide heuristic-phase migrated-expert budget per launch, read once per
     * process; the forced-migration phase ignores it and enforces the workspace ceiling regardless. */
    static uint32_t DfcBalanceExperts();
    /* Clamp the raw budget into [1, 8]; 0 maps to 1. Pure, so tests can cover every boundary. */
    static uint32_t ClampDfcBalanceExperts(uint32_t raw);
#if defined(ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED)
    static int64_t DfcW2Ratio();
#endif

public:
    static bool PROF_ENABLED;               /* if the perf enabled, any str is ok */
    static bool OP_DEFAULT_STREAM;          /* aiv comm with default stream */
    static uint32_t PROF_TRACING_MAX_COUNT; /* max tracing count of perf */
    static std::string PROF_DIR;            /* the dir of zbal perf */
    static bool DFC_BALANCE;                /* prefill expert balance, off in decode */
};
} // namespace zbal

#endif // ZBAL_ENV_HELPER_H
