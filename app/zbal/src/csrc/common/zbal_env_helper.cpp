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
#include "zbal_env_helper.h"
#include "zbal_functions.h"
#include "zbal_logger.h"
#if defined(ZBAL_ASCEND_NPU_A5)
#include "zbal_sma_config.h"
#endif

namespace zbal {
bool EnvHelper::PROF_ENABLED = false;
bool EnvHelper::OP_DEFAULT_STREAM = false;
uint32_t EnvHelper::PROF_TRACING_MAX_COUNT = 0;
std::string EnvHelper::PROF_DIR = "/home/";
bool EnvHelper::DFC_WEIGHT_UDMA = true;
bool EnvHelper::DFC_BALANCE = true;
bool EnvHelper::DFC_DYNAMIC_PULL = false;

void EnvHelper::Initialize() noexcept
{
    PROF_ENABLED = (Func::GetEnv<uint32_t>(ENV_NAME_PROF_SWITCH, 0) == 1);
    PROF_TRACING_MAX_COUNT = Func::GetEnv(ENV_NAME_PROF_TRACING_COUNT, 0);
    PROF_DIR = Func::GetEnv<std::string>(ENV_NAME_PROF_DIR, "/home/");
    OP_DEFAULT_STREAM = (Func::GetEnv<uint32_t>(ENV_NAME_OP_DEFUALT_STREAM, 0) == 1);
    DFC_WEIGHT_UDMA = (Func::GetEnv<uint32_t>(ENV_NAME_DFC_WEIGHT_UDMA, 1U) == 1U);
    DFC_BALANCE = (Func::GetEnv<uint32_t>(ENV_NAME_DFC_BALANCE, 1U) != 0U);
    DFC_DYNAMIC_PULL = (Func::GetEnv<uint32_t>(ENV_NAME_DFC_DYNAMIC_PULL, 0U) == 1U);
}

void EnvHelper::DumpEnv() noexcept
{
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_SWITCH << " = " << PROF_ENABLED);
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_TRACING_COUNT << " = " << PROF_TRACING_MAX_COUNT);
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_DIR << " = " << PROF_DIR);
    ZBAL_LOG_DEBUG(ENV_NAME_OP_DEFUALT_STREAM << " = " << OP_DEFAULT_STREAM);
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_WEIGHT_UDMA << " = " << DFC_WEIGHT_UDMA);
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE << " = " << DFC_BALANCE);
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_DYNAMIC_PULL << " = " << DFC_DYNAMIC_PULL);
}

// Prefill-only switch, on by default; decode never balances. Like the other switches the value is read once in
// Initialize(); any non-zero setting (including the old ZBAL_DFC_BALANCE_TOKEN default of 256) counts as on.
bool EnvHelper::DfcBalanceEnabled(int64_t scenarioMode)
{
    return scenarioMode == 0 && DFC_BALANCE;
}

bool EnvHelper::DfcDynamicPullEnabled()
{
    return DFC_DYNAMIC_PULL;
}

bool EnvHelper::DfcWeightUdmaEnabled()
{
#if defined(ZBAL_ASCEND_NPU_A5)
    return DFC_WEIGHT_UDMA && !sma::SMAConfig::use_vmm_for_static_memory();
#else
    return false;
#endif
}
#if defined(ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED)
int64_t EnvHelper::DfcW2Ratio()
{
    constexpr char name[] = "ZBAL_OFF_W2_RATIO";
    constexpr uint32_t maxRatio = 100U;
    const auto ratio = Func::GetEnv<uint32_t>(name, maxRatio);
    if (ratio > maxRatio) {
        ZBAL_LOG_ERROR(name << "=" << ratio << " must be in [0, 100]");
        return -1;
    }
    return ratio;
}
#endif
} // namespace zbal
