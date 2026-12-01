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
#define ENV_NAME_PROF_SWITCH        "ZBAL_PROF_ENABLE"
#define ENV_NAME_PROF_TRACING_COUNT "ZBAL_PROF_MAX_TRACING_COUNT"
#define ENV_NAME_PROF_DIR           "ZBAL_PROF_DIR"
#define ENV_NAME_HCCL_OP            "ZBAL_HCCL_OP"
#define ENV_NAME_OP_DEFUALT_STREAM  "ZBAL_OP_DEFUALT_STREAM"
#define ENV_NAME_DFC_BALANCE        "ZBAL_DFC_BALANCE"
#define ENV_NAME_DFC_WEIGHT_UDMA    "ZBAL_DFC_WEIGHT_UDMA"
#define ENV_NAME_DFC_DYNAMIC_PULL   "ZBAL_DFC_DYNAMIC_PULL"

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
    static bool DfcBalanceEnabled(int64_t scenarioMode);
    static bool DfcWeightUdmaEnabled();
    static bool DfcDynamicPullEnabled();
#if defined(ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED)
    static int64_t DfcW2Ratio();
#endif

public:
    static bool PROF_ENABLED;               /* if the perf enabled, any str is ok */
    static bool OP_DEFAULT_STREAM;          /* aiv comm with default stream */
    static uint32_t PROF_TRACING_MAX_COUNT; /* max tracing count of perf */
    static std::string PROF_DIR;            /* the dir of zbal perf */
    static bool DFC_WEIGHT_UDMA;            /* balanced weight prefetch over AIV UDMA */
    static bool DFC_BALANCE;                /* prefill expert balance, off in decode */
    static bool DFC_DYNAMIC_PULL;           /* allocate token pull lanes per expert group */
};
} // namespace zbal

#endif // ZBAL_ENV_HELPER_H
