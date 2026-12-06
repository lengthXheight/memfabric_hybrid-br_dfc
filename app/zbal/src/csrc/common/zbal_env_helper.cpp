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
// Auto by default: on the DT EP16 sweep the planner's own count matched the best fixed budget on every measured
// distribution and beat the old fixed 4 by 9.4% on the heavy tail. A fixed value still overrides it.
static constexpr uint32_t DFC_BALANCE_EXPERTS_DEFAULT = 0;
// The plan table is sized epr + slots foreign entries, so the budget only needs to cover the ranks that can
// actually shed; 64 keeps every EP this operator accepts uncovered (EP <= DFC_MAX_EP = 128).
static constexpr uint32_t DFC_BALANCE_EXPERTS_MAX = 64;
static constexpr uint32_t DFC_BALANCE_COPY_ROWS_DEFAULT = 2048;
static constexpr uint32_t DFC_BALANCE_COPY_ROWS_MIN = 256;
static constexpr uint32_t DFC_BALANCE_COPY_ROWS_MAX = 8192;
static constexpr uint32_t DFC_BALANCE_LOCAL_MIN_DEFAULT = 2048;
static constexpr uint32_t DFC_BALANCE_LOCAL_MIN_MAX = 8192;
static constexpr uint32_t DFC_BALANCE_SLICE_ALIGN = 256;
static constexpr int64_t DFC_BALANCE_ROWS_PM_DEFAULT = 1500;
static constexpr int64_t DFC_BALANCE_ROWS_PM_MIN = 1000;
static constexpr int64_t DFC_BALANCE_ROWS_PM_MAX = 3000;
static constexpr int64_t DFC_BALANCE_CAP_PM_DEFAULT = 1000;
static constexpr int64_t DFC_BALANCE_CAP_PM_MIN = 1000;
static constexpr int64_t DFC_BALANCE_CAP_PM_MAX = DFC_BALANCE_ROWS_PM_MAX;
static constexpr int64_t DFC_BALANCE_GATE_PM_DEFAULT = 1100;
static constexpr int64_t DFC_BALANCE_GATE_PM_MIN = 1050;
static constexpr int64_t DFC_BALANCE_GATE_PM_MAX = 2000;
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
    (void)DfcBalanceCopyRows();
    (void)DfcBalanceLocalMin();
    (void)DfcBalanceMultiSlice();
    (void)DfcBalanceConcentrate();
    (void)DfcBalanceRowsPermille();
    (void)DfcBalanceCapPermille();
    (void)DfcBalanceGatePermille();
}

void EnvHelper::DumpEnv() noexcept
{
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_SWITCH << " = " << PROF_ENABLED);
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_TRACING_COUNT << " = " << PROF_TRACING_MAX_COUNT);
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_DIR << " = " << PROF_DIR);
    ZBAL_LOG_DEBUG(ENV_NAME_OP_DEFUALT_STREAM << " = " << OP_DEFAULT_STREAM);
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE << " = " << DFC_BALANCE);
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_EXPERTS
                   << " = " << DfcBalanceExperts()
                   << (DfcBalanceExperts() == 0U ? " (auto: no group budget, the planner stops on its own)"
                                                 : " (group budget per launch)"));
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_COPY_ROWS << " = " << DfcBalanceCopyRows() << " (balance slice rows)");
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_LOCAL_MIN << " = " << DfcBalanceLocalMin() << " (home keep rows)");
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_MULTI_SLICE << " = " << (DfcBalanceMultiSlice() ? 1 : 0)
                                                        << " (multi-slice per receiver)");
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_CONCENTRATE << " = " << (DfcBalanceConcentrate() ? 1 : 0)
                                                         << " (prefer receivers that already hold the expert)");
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_ROWS_PM << " = " << DfcBalanceRowsPermille() << " (row capacity permille)");
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_CAP_PM << " = " << DfcBalanceCapPermille()
                                               << " (receiver load ceiling permille of the mean)");
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_GATE_PM << " = " << DfcBalanceGatePermille()
                                                << " (hotness gate permille of the mean)");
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
    if (raw == 0) {
        return 0; // auto: the host resolves the budget to the planner's own upper bound (EP * expertPerRank)
    }
    if (raw <= DFC_BALANCE_EXPERTS_MAX) {
        return raw;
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

uint32_t EnvHelper::ClampDfcBalanceCopyRows(uint32_t raw)
{
    // 256-row aligned: the slice must stay a whole number of GMM tiles and divide the row windows the pull uses.
    uint32_t rows = raw == 0 ? DFC_BALANCE_COPY_ROWS_DEFAULT : raw;
    rows = (rows / DFC_BALANCE_SLICE_ALIGN) * DFC_BALANCE_SLICE_ALIGN;
    if (rows < DFC_BALANCE_COPY_ROWS_MIN) {
        rows = DFC_BALANCE_COPY_ROWS_MIN;
    }
    if (rows > DFC_BALANCE_COPY_ROWS_MAX) {
        rows = DFC_BALANCE_COPY_ROWS_MAX;
    }
    return rows;
}

uint32_t EnvHelper::DfcBalanceCopyRows()
{
    static const uint32_t rows =
        ClampDfcBalanceCopyRows(Func::GetEnv<uint32_t>(ENV_NAME_DFC_BALANCE_COPY_ROWS, DFC_BALANCE_COPY_ROWS_DEFAULT));
    return rows;
}

uint32_t EnvHelper::ClampDfcBalanceLocalMin(uint32_t raw)
{
    uint32_t rows = raw == 0 ? DFC_BALANCE_LOCAL_MIN_DEFAULT : raw;
    rows = (rows / DFC_BALANCE_SLICE_ALIGN) * DFC_BALANCE_SLICE_ALIGN;
    if (rows > DFC_BALANCE_LOCAL_MIN_MAX) {
        rows = DFC_BALANCE_LOCAL_MIN_MAX;
    }
    return rows;
}

uint32_t EnvHelper::DfcBalanceLocalMin()
{
    static const uint32_t rows =
        ClampDfcBalanceLocalMin(Func::GetEnv<uint32_t>(ENV_NAME_DFC_BALANCE_LOCAL_MIN, DFC_BALANCE_LOCAL_MIN_DEFAULT));
    return rows;
}

bool EnvHelper::DfcBalanceMultiSlice()
{
    static const bool enabled = Func::GetEnv<uint32_t>(ENV_NAME_DFC_BALANCE_MULTI_SLICE, 0U) != 0U;
    return enabled;
}

bool EnvHelper::DfcBalanceConcentrate()
{
    static const bool enabled = Func::GetEnv<uint32_t>(ENV_NAME_DFC_BALANCE_CONCENTRATE, 0U) != 0U;
    return enabled;
}

int64_t EnvHelper::ClampDfcBalanceRowsPermille(int64_t raw)
{
    if (raw <= 0) {
        return DFC_BALANCE_ROWS_PM_DEFAULT;
    }
    if (raw < DFC_BALANCE_ROWS_PM_MIN) {
        return DFC_BALANCE_ROWS_PM_MIN;
    }
    if (raw > DFC_BALANCE_ROWS_PM_MAX) {
        return DFC_BALANCE_ROWS_PM_MAX;
    }
    return raw;
}

int64_t EnvHelper::DfcBalanceRowsPermille()
{
    static const int64_t permille =
        ClampDfcBalanceRowsPermille(Func::GetEnv<int64_t>(ENV_NAME_DFC_BALANCE_ROWS_PM, DFC_BALANCE_ROWS_PM_DEFAULT));
    return permille;
}

int64_t EnvHelper::ClampDfcBalanceCapPermille(int64_t raw)
{
    if (raw <= 0) {
        return DFC_BALANCE_CAP_PM_DEFAULT;
    }
    if (raw < DFC_BALANCE_CAP_PM_MIN) {
        return DFC_BALANCE_CAP_PM_MIN;
    }
    if (raw > DFC_BALANCE_CAP_PM_MAX) {
        return DFC_BALANCE_CAP_PM_MAX;
    }
    return raw;
}

int64_t EnvHelper::DfcBalanceCapPermille()
{
    static const int64_t permille =
        ClampDfcBalanceCapPermille(Func::GetEnv<int64_t>(ENV_NAME_DFC_BALANCE_CAP_PM, DFC_BALANCE_CAP_PM_DEFAULT));
    return permille;
}

int64_t EnvHelper::ClampDfcBalanceGatePermille(int64_t raw)
{
    if (raw <= 0) {
        return DFC_BALANCE_GATE_PM_DEFAULT;
    }
    if (raw < DFC_BALANCE_GATE_PM_MIN) {
        return DFC_BALANCE_GATE_PM_MIN;
    }
    if (raw > DFC_BALANCE_GATE_PM_MAX) {
        return DFC_BALANCE_GATE_PM_MAX;
    }
    return raw;
}

int64_t EnvHelper::DfcBalanceGatePermille()
{
    static const int64_t permille =
        ClampDfcBalanceGatePermille(Func::GetEnv<int64_t>(ENV_NAME_DFC_BALANCE_GATE_PM, DFC_BALANCE_GATE_PM_DEFAULT));
    return permille;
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
