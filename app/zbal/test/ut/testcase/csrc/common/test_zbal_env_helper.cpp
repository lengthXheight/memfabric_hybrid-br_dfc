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
#include <gtest/gtest.h>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "zbal_env_helper.h"
#include "zbal_init_state.h"

using namespace zbal;

namespace {
constexpr int64_t kPrefillScenario = 0;
constexpr int64_t kDecodeScenario = 1;
} // namespace

class TestZBALEnvHelper : public testing::Test {
public:
    void SetUp() override
    {
        unsetenv(ENV_NAME_PROF_SWITCH);
        unsetenv(ENV_NAME_PROF_TRACING_COUNT);
        unsetenv(ENV_NAME_PROF_DIR);
        unsetenv(ENV_NAME_OP_DEFUALT_STREAM);
        unsetenv(ENV_NAME_DFC_BALANCE);
        // DFC_BALANCE latches in Initialize; reset it so every test starts from the default (on).
        EnvHelper::Initialize();
    }

    void TearDown() override
    {
        unsetenv(ENV_NAME_PROF_SWITCH);
        unsetenv(ENV_NAME_PROF_TRACING_COUNT);
        unsetenv(ENV_NAME_PROF_DIR);
        unsetenv(ENV_NAME_OP_DEFUALT_STREAM);
        unsetenv(ENV_NAME_DFC_BALANCE);
    }
};

TEST_F(TestZBALEnvHelper, DefaultInitialValues)
{
    EXPECT_FALSE(EnvHelper::PROF_ENABLED);
    EXPECT_FALSE(EnvHelper::OP_DEFAULT_STREAM);
    EXPECT_EQ(EnvHelper::PROF_TRACING_MAX_COUNT, 0u);
    EXPECT_EQ(EnvHelper::PROF_DIR, "/home/");
}

TEST_F(TestZBALEnvHelper, InitializeWithDefaultEnv)
{
    EnvHelper::Initialize();

    EXPECT_FALSE(EnvHelper::PROF_ENABLED);
    EXPECT_FALSE(EnvHelper::OP_DEFAULT_STREAM);
    EXPECT_EQ(EnvHelper::PROF_TRACING_MAX_COUNT, 0u);
}

TEST_F(TestZBALEnvHelper, InitializeWithProfEnabled)
{
    setenv(ENV_NAME_PROF_SWITCH, "1", 1);

    EnvHelper::Initialize();

    EXPECT_TRUE(EnvHelper::PROF_ENABLED);
    EXPECT_FALSE(EnvHelper::OP_DEFAULT_STREAM);
    EXPECT_EQ(EnvHelper::PROF_TRACING_MAX_COUNT, 0u);
}

TEST_F(TestZBALEnvHelper, InitializeWithProfDisabled)
{
    setenv(ENV_NAME_PROF_SWITCH, "0", 1);

    EnvHelper::Initialize();

    EXPECT_FALSE(EnvHelper::PROF_ENABLED);
}

TEST_F(TestZBALEnvHelper, InitializeWithProfTracingCount)
{
    setenv(ENV_NAME_PROF_TRACING_COUNT, "100", 1);

    EnvHelper::Initialize();

    EXPECT_EQ(EnvHelper::PROF_TRACING_MAX_COUNT, 100u);
}

TEST_F(TestZBALEnvHelper, InitializeWithProfTracingCountZero)
{
    setenv(ENV_NAME_PROF_TRACING_COUNT, "0", 1);

    EnvHelper::Initialize();

    EXPECT_EQ(EnvHelper::PROF_TRACING_MAX_COUNT, 0u);
}

TEST_F(TestZBALEnvHelper, InitializeWithProfDir)
{
    setenv(ENV_NAME_PROF_DIR, "/tmp/test_prof", 1);

    EnvHelper::Initialize();

    EXPECT_EQ(EnvHelper::PROF_DIR, "/tmp/test_prof");
}

TEST_F(TestZBALEnvHelper, InitializeWithOpDefaultStreamEnabled)
{
    setenv(ENV_NAME_OP_DEFUALT_STREAM, "1", 1);

    EnvHelper::Initialize();

    EXPECT_TRUE(EnvHelper::OP_DEFAULT_STREAM);
}

TEST_F(TestZBALEnvHelper, InitializeWithOpDefaultStreamDisabled)
{
    setenv(ENV_NAME_OP_DEFUALT_STREAM, "0", 1);

    EnvHelper::Initialize();

    EXPECT_FALSE(EnvHelper::OP_DEFAULT_STREAM);
}

TEST_F(TestZBALEnvHelper, DfcBalanceZeroDisablesPrefillBalance)
{
    setenv(ENV_NAME_DFC_BALANCE, "0", 1);
    EnvHelper::Initialize();
    EXPECT_FALSE(EnvHelper::DfcBalanceEnabled(kPrefillScenario));
    EXPECT_FALSE(EnvHelper::DfcBalanceEnabled(kDecodeScenario));
}

TEST_F(TestZBALEnvHelper, DfcBalanceDefaultsOnInPrefillAndOffInDecode)
{
    EXPECT_TRUE(EnvHelper::DfcBalanceEnabled(kPrefillScenario));
    EXPECT_FALSE(EnvHelper::DfcBalanceEnabled(kDecodeScenario));
}

TEST_F(TestZBALEnvHelper, DfcWorkspaceBalanceBeforeAndAfterBootstrap)
{
    auto &state = ZBALInitState::Instance();
    const bool saved = state.Bootstrapped();
    state.Bootstrapped(false);
    setenv(ENV_NAME_DFC_BALANCE, "0", 1);
    EXPECT_FALSE(EnvHelper::DfcWorkspaceBalanceEnabled(kPrefillScenario));
    EnvHelper::Initialize();
    unsetenv(ENV_NAME_DFC_BALANCE);
    state.Bootstrapped(true);
    EXPECT_FALSE(EnvHelper::DfcWorkspaceBalanceEnabled(kPrefillScenario));
    state.Bootstrapped(false);
    EXPECT_TRUE(EnvHelper::DfcWorkspaceBalanceEnabled(kPrefillScenario));
    EXPECT_FALSE(EnvHelper::DfcWorkspaceBalanceEnabled(kDecodeScenario));
    state.Bootstrapped(saved);
    EnvHelper::Initialize();
}

TEST_F(TestZBALEnvHelper, DfcBalanceNonZeroEnablesPrefillOnly)
{
    setenv(ENV_NAME_DFC_BALANCE, "2", 1);
    EnvHelper::Initialize();
    EXPECT_TRUE(EnvHelper::DfcBalanceEnabled(kPrefillScenario));
    EXPECT_FALSE(EnvHelper::DfcBalanceEnabled(kDecodeScenario));
}

TEST_F(TestZBALEnvHelper, InitializeWithInvalidProfTracingCount)
{
    setenv(ENV_NAME_PROF_TRACING_COUNT, "invalid", 1);

    EnvHelper::Initialize();

    EXPECT_EQ(EnvHelper::PROF_TRACING_MAX_COUNT, 0u);
}

TEST_F(TestZBALEnvHelper, InitializeWithAllEnvSet)
{
    setenv(ENV_NAME_PROF_SWITCH, "1", 1);
    setenv(ENV_NAME_PROF_TRACING_COUNT, "500", 1);
    setenv(ENV_NAME_PROF_DIR, "/opt/zbal/prof", 1);
    setenv(ENV_NAME_OP_DEFUALT_STREAM, "1", 1);

    EnvHelper::Initialize();

    EXPECT_TRUE(EnvHelper::PROF_ENABLED);
    EXPECT_TRUE(EnvHelper::OP_DEFAULT_STREAM);
    EXPECT_EQ(EnvHelper::PROF_TRACING_MAX_COUNT, 500u);
    EXPECT_EQ(EnvHelper::PROF_DIR, "/opt/zbal/prof");
}

TEST_F(TestZBALEnvHelper, DumpEnvDoesNotCrash)
{
    EnvHelper::Initialize();

    EXPECT_NO_THROW(EnvHelper::DumpEnv());
}

TEST_F(TestZBALEnvHelper, InitializeMultipleTimes)
{
    setenv(ENV_NAME_PROF_SWITCH, "1", 1);
    EnvHelper::Initialize();
    EXPECT_TRUE(EnvHelper::PROF_ENABLED);

    unsetenv(ENV_NAME_PROF_SWITCH);
    EnvHelper::Initialize();
    EXPECT_FALSE(EnvHelper::PROF_ENABLED);
}

TEST_F(TestZBALEnvHelper, DfcBalanceSlotCntWorstCase)
{
    // Provable forced-migration worst case: max over n=1..EP-1 of n*ceil(epr/(n+1)).
    EXPECT_EQ(EnvHelper::DfcBalanceSlotCnt(8, 32), 30u);
    EXPECT_EQ(EnvHelper::DfcBalanceSlotCnt(16, 16), 28u);
    EXPECT_EQ(EnvHelper::DfcBalanceSlotCnt(4, 8), 6u);
    EXPECT_EQ(EnvHelper::DfcBalanceSlotCnt(8, 8), 12u);
    EXPECT_EQ(EnvHelper::DfcBalanceSlotCnt(3, 4), 4u);
    EXPECT_EQ(EnvHelper::DfcBalanceSlotCnt(8, 1), 7u);
}

TEST_F(TestZBALEnvHelper, DfcBalanceSlotCntDegenerateGroups)
{
    // Single rank: no mover, floor of one slot; two ranks with one expert each: one foreign expert.
    EXPECT_EQ(EnvHelper::DfcBalanceSlotCnt(1, 32), 1u);
    EXPECT_EQ(EnvHelper::DfcBalanceSlotCnt(2, 1), 1u);
}

TEST_F(TestZBALEnvHelper, ParseDfcBalanceSlots)
{
    EXPECT_EQ(EnvHelper::ParseDfcBalanceSlots(nullptr), DFC_BALANCE_SLOTS_AUTO);
    EXPECT_EQ(EnvHelper::ParseDfcBalanceSlots("auto"), DFC_BALANCE_SLOTS_AUTO);
    EXPECT_EQ(EnvHelper::ParseDfcBalanceSlots("8"), 8);
    for (const char *invalid : {"", "0", "-1", "8x", " 8", "4294967296"}) {
        EXPECT_EQ(EnvHelper::ParseDfcBalanceSlots(invalid), DFC_BALANCE_SLOTS_INVALID) << invalid;
    }
}

TEST_F(TestZBALEnvHelper, ResolveDfcBalanceSlots)
{
    uint32_t slots = 0;
    ASSERT_TRUE(EnvHelper::ResolveDfcBalanceSlots(8, 32, DFC_BALANCE_SLOTS_AUTO, slots));
    EXPECT_EQ(slots, 30u);
    ASSERT_TRUE(EnvHelper::ResolveDfcBalanceSlots(8, 32, DFC_BALANCE_SLOTS_DISABLED, slots));
    EXPECT_EQ(slots, 30u);
    ASSERT_TRUE(EnvHelper::ResolveDfcBalanceSlots(8, 32, 8, slots));
    EXPECT_EQ(slots, 8u);
    ASSERT_TRUE(EnvHelper::ResolveDfcBalanceSlots(8, 32, 32, slots));
    EXPECT_EQ(slots, 32u);
    EXPECT_FALSE(EnvHelper::ResolveDfcBalanceSlots(8, 32, DFC_BALANCE_SLOTS_INVALID, slots));
    EXPECT_FALSE(EnvHelper::ResolveDfcBalanceSlots(8, 32, 225, slots)); // 224 foreign experts
    EXPECT_FALSE(EnvHelper::ResolveDfcBalanceSlots(1, 32, 1, slots)); // No foreign experts
    EXPECT_FALSE(EnvHelper::ResolveDfcBalanceSlots(2, 32, 9, slots)); // Foreign-candidate scratch
    EXPECT_FALSE(EnvHelper::ResolveDfcBalanceSlots(128, 16, 100, slots)); // UB capacity
    EXPECT_FALSE(EnvHelper::ResolveDfcBalanceSlots(64, 32, 224, slots)); // Table copy length
}

TEST_F(TestZBALEnvHelper, ClampDfcBalanceCopyRowsBoundaries)
{
    // 0 keeps the 2048 default; the value is 256-row aligned and clamped into [256, 8192].
    EXPECT_EQ(EnvHelper::ClampDfcBalanceCopyRows(0), 2048u);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceCopyRows(100), 256u);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceCopyRows(256), 256u);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceCopyRows(1000), 768u);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceCopyRows(1024), 1024u);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceCopyRows(2048), 2048u);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceCopyRows(8192), 8192u);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceCopyRows(16384), 8192u);
}

TEST_F(TestZBALEnvHelper, ClampDfcBalanceLocalMinBoundaries)
{
    EXPECT_EQ(EnvHelper::ClampDfcBalanceLocalMin(0), 2048u);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceLocalMin(512), 512u);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceLocalMin(700), 512u);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceLocalMin(2048), 2048u);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceLocalMin(16384), 8192u);
}

TEST_F(TestZBALEnvHelper, ClampDfcBalanceGatePermilleBoundaries)
{
    EXPECT_EQ(EnvHelper::ClampDfcBalanceGatePermille(0), 1100);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceGatePermille(900), 1050);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceGatePermille(1100), 1100);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceGatePermille(1250), 1250);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceGatePermille(2000), 2000);
    EXPECT_EQ(EnvHelper::ClampDfcBalanceGatePermille(5000), 2000);
}

TEST_F(TestZBALEnvHelper, ResolveDfcCombineLanesAutoKeepsEveryLane)
{
    // 0 = every lane on every platform: the normal combine kernel's A5 core backoff does not transfer to the
    // DFC push path (a50 EP8 measured a 1.5%/8.6% regression on hotskew/random when halved).
    EXPECT_EQ(EnvHelper::ResolveDfcCombineLanes(0, 48), 48u);
    EXPECT_EQ(EnvHelper::ResolveDfcCombineLanes(0, 64), 64u);
    EXPECT_EQ(EnvHelper::ResolveDfcCombineLanes(0, 72), 72u);
    EXPECT_EQ(EnvHelper::ResolveDfcCombineLanes(0, 2), 2u);
    EXPECT_EQ(EnvHelper::ResolveDfcCombineLanes(0, 0), 0u);
}

TEST_F(TestZBALEnvHelper, ResolveDfcCombineLanesExplicitBoundaries)
{
    // Explicit budgets pass through, clamped to aivNum and rounded down to the even count the block walker takes.
    EXPECT_EQ(EnvHelper::ResolveDfcCombineLanes(40, 64), 40u);
    EXPECT_EQ(EnvHelper::ResolveDfcCombineLanes(64, 64), 64u);
    EXPECT_EQ(EnvHelper::ResolveDfcCombineLanes(65, 64), 64u);
    EXPECT_EQ(EnvHelper::ResolveDfcCombineLanes(3, 64), 2u);
    EXPECT_EQ(EnvHelper::ResolveDfcCombineLanes(1, 64), 2u);
}
