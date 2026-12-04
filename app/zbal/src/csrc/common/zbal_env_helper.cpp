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
#include "zbal_dfc_layout.h"
#include "zbal_sma_config.h"
#include "zbal_init_state.h"
#endif

#include <atomic>

namespace zbal {
static constexpr uint32_t DFC_BALANCE_EXPERTS_DEFAULT = 4;
static constexpr uint32_t DFC_BALANCE_EXPERTS_MAX = 8;
bool EnvHelper::PROF_ENABLED = false;
bool EnvHelper::OP_DEFAULT_STREAM = false;
uint32_t EnvHelper::PROF_TRACING_MAX_COUNT = 0;
std::string EnvHelper::PROF_DIR = "/home/";
bool EnvHelper::DFC_BALANCE = true;

void EnvHelper::Initialize() noexcept
{
    PROF_ENABLED = (Func::GetEnv<uint32_t>(ENV_NAME_PROF_SWITCH, 0) == 1);
    PROF_TRACING_MAX_COUNT = Func::GetEnv(ENV_NAME_PROF_TRACING_COUNT, 0);
    PROF_DIR = Func::GetEnv<std::string>(ENV_NAME_PROF_DIR, "/home/");
    OP_DEFAULT_STREAM = (Func::GetEnv<uint32_t>(ENV_NAME_OP_DEFUALT_STREAM, 0) == 1);
    DFC_BALANCE = (Func::GetEnv<uint32_t>(ENV_NAME_DFC_BALANCE, 1U) != 0U);
    // Read at startup; the accessor caches on first use so an earlier workspace-size query sees the same value.
    (void)DfcBalanceExperts();
}

void EnvHelper::DumpEnv() noexcept
{
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_SWITCH << " = " << PROF_ENABLED);
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_TRACING_COUNT << " = " << PROF_TRACING_MAX_COUNT);
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_DIR << " = " << PROF_DIR);
    ZBAL_LOG_DEBUG(ENV_NAME_OP_DEFUALT_STREAM << " = " << OP_DEFAULT_STREAM);
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE << " = " << DFC_BALANCE);
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_EXPERTS << " = " << DfcBalanceExperts() << " (group budget per launch)");
}

// Prefill-only switch, on by default; decode never balances. Read once in Initialize(); any non-zero value is on.
bool EnvHelper::DfcBalanceEnabled(int64_t scenarioMode)
{
    return scenarioMode == 0 && DFC_BALANCE;
}

bool EnvHelper::DfcWeightUdmaEnabled()
{
#if defined(ZBAL_ASCEND_NPU_A5)
    static const bool enabled = Func::GetEnv<uint32_t>("ZBAL_DFC_WEIGHT_UDMA", 1U) == 1U;
    return enabled && !sma::SMAConfig::use_vmm_for_static_memory();
#else
    return false;
#endif
}

bool EnvHelper::DfcCombineRelayEnabled(int64_t scenarioMode, bool mx8, uint32_t ranks)
{
#if defined(ZBAL_ASCEND_NPU_A5)
    if (scenarioMode == 0 && mx8 && ranks >= 3 && ranks <= dfc::DFC_RELAY_MAX_RANKS) {
        static const bool enabled = Func::GetEnv<uint32_t>(ENV_NAME_DFC_COMBINE_RELAY_ENABLE, 0U) == 1U;
        return enabled;
    }
#else
    (void)scenarioMode;
    (void)mx8;
    (void)ranks;
#endif
    return false;
}

uint32_t EnvHelper::DfcBalanceSlotCnt(uint32_t epRankSize, uint32_t expertPerRank)
{
    // Provable worst case for one receiver under forced migration: with n movers each shedding an equal share of
    // a receiver's room and equal-sized experts, that receiver ends up holding n * ceil(epr / (n + 1)) foreign
    // experts; the maximum over n = 1..EP-1 is 30 at EP=8/epr=32. Lockstep with the host tiling and the adaptor
    // sizing copy, which also hand the value to the device.
    uint32_t best = 0;
    for (uint32_t n = 1; n < epRankSize; ++n) {
        const uint32_t need = n * ((expertPerRank + n) / (n + 1));
        best = need > best ? need : best;
    }
    return best > 0 ? best : 1U;
}

uint32_t EnvHelper::ClampDfcBalanceExperts(uint32_t raw)
{
    const uint32_t want = raw == 0 ? 1 : raw;
    if (want <= DFC_BALANCE_EXPERTS_MAX) {
        return want;
    }
    static std::atomic<bool> clampWarned{false};
    if (!clampWarned.exchange(true, std::memory_order_relaxed)) {
        ZBAL_LOG_WARN(ENV_NAME_DFC_BALANCE_EXPERTS << "=" << raw << " exceeds the per-launch budget cap, clamped to "
                                                   << DFC_BALANCE_EXPERTS_MAX);
    }
    return DFC_BALANCE_EXPERTS_MAX;
}

uint32_t EnvHelper::DfcBalanceExperts()
{
    // Once per process: every rank of the EP group derives the same plan from its tiling, so the budget must stay
    // fixed for the whole run.
    static const uint32_t experts =
        ClampDfcBalanceExperts(Func::GetEnv<uint32_t>(ENV_NAME_DFC_BALANCE_EXPERTS, DFC_BALANCE_EXPERTS_DEFAULT));
    return experts;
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
