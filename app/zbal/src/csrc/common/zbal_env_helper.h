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
#define ENV_NAME_DFC_BALANCE_COPY_ROWS    "ZBAL_DFC_BALANCE_COPY_ROWS"
#define ENV_NAME_DFC_BALANCE_LOCAL_MIN    "ZBAL_DFC_BALANCE_LOCAL_MIN"
#define ENV_NAME_DFC_BALANCE_MULTI_SLICE  "ZBAL_DFC_BALANCE_MULTI_SLICE"
#define ENV_NAME_DFC_BALANCE_CONCENTRATE  "ZBAL_DFC_BALANCE_CONCENTRATE"
#define ENV_NAME_DFC_BALANCE_ROWS_PM      "ZBAL_DFC_BALANCE_ROWS_PERMILLE"
#define ENV_NAME_DFC_BALANCE_CAP_PM       "ZBAL_DFC_BALANCE_CAP_PERMILLE"
#define ENV_NAME_DFC_BALANCE_GATE_PM      "ZBAL_DFC_BALANCE_GATE_PERMILLE"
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
     * process; 0 = auto, i.e. the host hands the planner its own upper bound (EP * expertPerRank) and the 110%
     * hotness gate alone decides how many experts migrate. The forced-migration phase ignores it and enforces the
     * workspace ceiling regardless. */
    static uint32_t DfcBalanceExperts();
    /* Clamp the raw budget into {0} u [1, 64]: 0 keeps the auto sentinel, anything else is a fixed budget. */
    static uint32_t ClampDfcBalanceExperts(uint32_t raw);
    /* Phase-1 slice width in rows: smaller slices spread a hot expert over more receivers and quantise the
     * receivers' residual load less coarsely. 256-row aligned, [256, 8192], default 2048. */
    static uint32_t DfcBalanceCopyRows();
    static uint32_t ClampDfcBalanceCopyRows(uint32_t raw);
    /* Rows a shed expert keeps on its home rank; it bounds the movable part of an expert to expertCnt - this. */
    static uint32_t DfcBalanceLocalMin();
    static uint32_t ClampDfcBalanceLocalMin(uint32_t raw);
    /* 1 lets one receiver take several slices of the same expert (one plan entry, one prefetch slot); the rows
     * accumulate into the same (expert, receiver) cell, which is what forced migration already does. */
    static bool DfcBalanceMultiSlice();
    /* 1 makes the Phase-1 receiver choice prefer a rank that already holds the expert and still has room, so one
     * prefetched weight slab serves as many rows as possible instead of being copied per receiver. */
    static bool DfcBalanceConcentrate();
    /* Balance-path row capacity as a permille of the per-rank mean row budget (the plan's hard ceiling). */
    static int64_t DfcBalanceRowsPermille();
    static int64_t ClampDfcBalanceRowsPermille(int64_t raw);
    /* Phase-1 receiver ceiling as a permille of the per-rank mean load, default 1000 = no rank may grow past the
     * mean. Raising it to the row-capacity permille lets a few receivers absorb the whole overflow, so fewer
     * migrated experts (fewer weight slabs) reach the same balance; each receiver may then end as the slowest. */
    static int64_t DfcBalanceCapPermille();
    static int64_t ClampDfcBalanceCapPermille(int64_t raw);
    /* Phase-1 hotness gate in permille of the group mean: only a rank at or above it sheds an expert, and the loop
     * ends once no rank is. Default 1100; a stricter gate stops paying weight slabs for small residual skew. */
    static int64_t DfcBalanceGatePermille();
    static int64_t ClampDfcBalanceGatePermille(int64_t raw);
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
