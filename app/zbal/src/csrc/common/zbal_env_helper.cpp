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
#include <charconv>
#include <limits>
#include <string_view>

#include "zbal_env_helper.h"
#include "zbal_dfc_layout.h"
#include "zbal_functions.h"
#include "zbal_init_state.h"
#include "zbal_logger.h"
#if defined(ZBAL_ASCEND_NPU_A5)
#include "zbal_sma_config.h"
#endif

namespace zbal {
static constexpr uint32_t DFC_BALANCE_COPY_ROWS_DEFAULT = 2048;
static constexpr uint32_t DFC_BALANCE_COPY_ROWS_MIN = 256;
static constexpr uint32_t DFC_BALANCE_COPY_ROWS_MAX = 8192;
static constexpr uint32_t DFC_BALANCE_LOCAL_MIN_DEFAULT = 2048;
static constexpr uint32_t DFC_BALANCE_LOCAL_MIN_MAX = 8192;
static constexpr uint32_t DFC_BALANCE_SLICE_ALIGN = 256;
static constexpr int64_t DFC_BALANCE_GATE_PM_DEFAULT = 1100;
static constexpr int64_t DFC_BALANCE_GATE_PM_MIN = 1050;
static constexpr int64_t DFC_BALANCE_GATE_PM_MAX = 2000;
static constexpr uint32_t DFC_COMBINE_LANES_MIN = 2;
bool EnvHelper::PROF_ENABLED = false;
bool EnvHelper::OP_DEFAULT_STREAM = false;
uint32_t EnvHelper::PROF_TRACING_MAX_COUNT = 0;
std::string EnvHelper::PROF_DIR = "/home/";
bool EnvHelper::DFC_BALANCE = true;

static bool ReadDfcBalanceEnv()
{
    return Func::GetEnv<uint32_t>(ENV_NAME_DFC_BALANCE, 1U) != 0U;
}

void EnvHelper::Initialize() noexcept
{
    PROF_ENABLED = (Func::GetEnv<uint32_t>(ENV_NAME_PROF_SWITCH, 0) == 1);
    PROF_TRACING_MAX_COUNT = Func::GetEnv(ENV_NAME_PROF_TRACING_COUNT, 0);
    PROF_DIR = Func::GetEnv<std::string>(ENV_NAME_PROF_DIR, "/home/");
    OP_DEFAULT_STREAM = (Func::GetEnv<uint32_t>(ENV_NAME_OP_DEFUALT_STREAM, 0) == 1);
    DFC_BALANCE = ReadDfcBalanceEnv();
    // Read at startup; the accessor caches on first use so an earlier workspace-size query sees the same value.
    (void)DfcBalanceSlotsSetting(DFC_BALANCE);
    (void)DfcBalanceCopyRows();
    (void)DfcBalanceLocalMin();
    (void)DfcBalanceGatePermille();
}

void EnvHelper::DumpEnv() noexcept
{
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_SWITCH << " = " << PROF_ENABLED);
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_TRACING_COUNT << " = " << PROF_TRACING_MAX_COUNT);
    ZBAL_LOG_DEBUG(ENV_NAME_PROF_DIR << " = " << PROF_DIR);
    ZBAL_LOG_DEBUG(ENV_NAME_OP_DEFUALT_STREAM << " = " << OP_DEFAULT_STREAM);
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE << " = " << DFC_BALANCE);
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_COPY_ROWS << " = " << DfcBalanceCopyRows() << " (balance slice rows)");
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_LOCAL_MIN << " = " << DfcBalanceLocalMin() << " (home keep rows)");
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_BALANCE_GATE_PM << " = " << DfcBalanceGatePermille()
                                                << " (hotness gate permille of the mean)");
    ZBAL_LOG_DEBUG(ENV_NAME_DFC_COMBINE_LANES << " = " << DfcCombineLanes() << " (0 = auto by chip)");
}

// Prefill-only switch, on by default; decode never balances. Read once in Initialize(); any non-zero value is on.
bool EnvHelper::DfcBalanceEnabled(int64_t scenarioMode)
{
    return scenarioMode == 0 && DFC_BALANCE;
}

bool EnvHelper::DfcWorkspaceBalanceEnabled(int64_t scenarioMode)
{
    return scenarioMode == 0 && (ZBALInitState::Instance().Bootstrapped() ? DFC_BALANCE : ReadDfcBalanceEnv());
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

uint32_t EnvHelper::DfcBlockNum()
{
    static const uint32_t blockNum = Func::GetEnv<uint32_t>("ZBAL_DFC_BLOCK_NUM", 0U);
    return blockNum;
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

// Raw env value; 0 means "auto by chip" and is resolved against the device AIV count in ResolveDfcCombineLanes.
uint32_t EnvHelper::DfcCombineLanes()
{
    static const uint32_t lanes = Func::GetEnv<uint32_t>(ENV_NAME_DFC_COMBINE_LANES, 0U);
    return lanes;
}

uint32_t EnvHelper::ResolveDfcCombineLanes(uint32_t raw, uint32_t aivNum)
{
    if (aivNum == 0U) {
        return 0U; // no device fact: leave the caller's legacy full-lane behaviour
    }
    // 0 = every lane: the normal combine kernel's A5 core backoff does not transfer to this push path
    // (a50 EP8 measured: halving the lanes cost 1.5% on hotskew and 8.6% on random).
    uint32_t lanes = raw == 0U ? aivNum : raw;
    if (lanes > aivNum) {
        lanes = aivNum;
    }
    // The block tile walker takes whole blocks (two AIV lanes each), so an odd budget would strand one lane.
    lanes &= ~1U;
    if (lanes < DFC_COMBINE_LANES_MIN) {
        lanes = DFC_COMBINE_LANES_MIN < aivNum ? DFC_COMBINE_LANES_MIN : aivNum;
    }
    return lanes;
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

int64_t EnvHelper::ParseDfcBalanceSlots(const char *value) noexcept
{
    if (value == nullptr || std::string_view(value) == "auto") {
        return DFC_BALANCE_SLOTS_AUTO;
    }
    const std::string_view text(value);
    const char *end = text.data() + text.size();
    uint32_t slots = 0;
    const auto parsed = std::from_chars(text.data(), end, slots);
    if (parsed.ec != std::errc{} || parsed.ptr != end || slots == 0) {
        return DFC_BALANCE_SLOTS_INVALID;
    }
    return slots;
}

int64_t EnvHelper::DfcBalanceSlotsSetting(bool balanceEnabled) noexcept
{
    static const int64_t setting = ParseDfcBalanceSlots(std::getenv(ENV_NAME_DFC_BALANCE_SLOTS));
    return balanceEnabled ? setting : DFC_BALANCE_SLOTS_DISABLED;
}

// Mirrors the UB tables in BalanceMakePlanLayout.
static uint64_t DfcBalancePlanUbBytes(uint32_t ranks, uint32_t epr, uint32_t slots)
{
    const uint64_t experts = static_cast<uint64_t>(ranks) * epr;
    const uint64_t groups = static_cast<uint64_t>(epr) + slots;
    const auto bytes = [](uint64_t count) { return dfc::Align32(count * sizeof(int32_t)); };
    return bytes(8) + bytes(ranks) * 5 + bytes(ranks * ranks) * 2 + bytes(experts) * 3 + bytes(experts + 1) +
           bytes(epr) * 2 + bytes(groups * 4) * 2 + bytes(groups) * 6 + bytes(groups * ranks) * 2 + bytes(32);
}

bool EnvHelper::ResolveDfcBalanceSlots(uint32_t ranks, uint32_t epr, int64_t setting, uint32_t &slots) noexcept
{
    if (ranks == 0 || ranks > dfc::kMaxEpRanks || epr == 0) {
        ZBAL_LOG_ERROR("Invalid DFC slot geometry, epRankSize=" << ranks << ", expertsPerRank=" << epr);
        return false;
    }
    if (setting == DFC_BALANCE_SLOTS_DISABLED) {
        slots = DfcBalanceSlotCnt(ranks, epr);
        return true;
    }

    const uint64_t experts = static_cast<uint64_t>(ranks) * epr;
    if (experts > dfc::kBalanceMaxExperts) {
        ZBAL_LOG_ERROR("DFC balance expert count exceeds " << dfc::kBalanceMaxExperts << ", numExperts=" << experts
                                                          << ", epRankSize=" << ranks);
        return false;
    }
    const uint32_t maxSlots = (ranks - 1) * epr;
    if (setting < DFC_BALANCE_SLOTS_AUTO || setting > maxSlots) {
        ZBAL_LOG_ERROR(ENV_NAME_DFC_BALANCE_SLOTS " requires auto or a positive integer up to the foreign expert count"
                       << ", setting=" << setting << ", maxSlots=" << maxSlots << ", epRankSize=" << ranks
                       << ", expertsPerRank=" << epr);
        return false;
    }
    // The planner's two foreign-candidate scratch arrays each have this many int32 elements.
    const uint64_t scratchSlots = dfc::Align32(ranks * ranks * sizeof(int32_t)) / sizeof(int32_t);
    if (setting > static_cast<int64_t>(scratchSlots)) {
        ZBAL_LOG_ERROR(ENV_NAME_DFC_BALANCE_SLOTS " exceeds planner candidate capacity, balanceSlots="
                       << setting << ", scratchSlots=" << scratchSlots << ", epRankSize=" << ranks
                       << ", expertsPerRank=" << epr);
        return false;
    }
    slots = setting == DFC_BALANCE_SLOTS_AUTO ? DfcBalanceSlotCnt(ranks, epr) : static_cast<uint32_t>(setting);
    const uint64_t groups = static_cast<uint64_t>(epr) + slots;
    const uint64_t ubBytes = DfcBalancePlanUbBytes(ranks, epr, slots);
    constexpr uint64_t maxCopyBytes = std::numeric_limits<uint16_t>::max();
    if (ubBytes > dfc::kBalanceUbBytes || groups * ranks * sizeof(int32_t) > maxCopyBytes ||
        groups * 4 * sizeof(int32_t) > maxCopyBytes) {
        ZBAL_LOG_ERROR("DFC balance plan exceeds UB or table copy capacity, epRankSize=" << ranks
                       << ", expertsPerRank=" << epr << ", balanceSlots=" << slots << ", planUbBytes=" << ubBytes
                       << ", maxUbBytes=" << dfc::kBalanceUbBytes << ", maxCopyBytes=" << maxCopyBytes);
        return false;
    }
    return true;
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
