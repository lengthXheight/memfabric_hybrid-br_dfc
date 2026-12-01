/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * ZBAL is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT.
 * See the Mulan PSL v2 for more details.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "zbal_dfc_pull.h"

namespace zbal::dfc {
namespace {

void CheckPullCoverage(const std::vector<uint32_t> &sourceRows, uint32_t lanes, uint32_t rowBase, uint32_t capacity)
{
    constexpr uint32_t kSourceStride = 1000;
    const uint32_t rows = std::accumulate(sourceRows.begin(), sourceRows.end(), 0U);
    const uint32_t validRows = ValidPullRows(rowBase, rows, capacity);
    const uint32_t active = ActivePullLanes(validRows, lanes);
    std::vector<uint32_t> actual(validRows, 0);
    std::vector<uint32_t> expected;
    for (uint32_t src = 0; src < sourceRows.size(); ++src) {
        for (uint32_t row = 0; row < sourceRows[src]; ++row) {
            expected.push_back((src + 1) * kSourceStride + row);
        }
    }
    ASSERT_LE(validRows, expected.size());
    expected.resize(validRows);

    for (uint32_t lane = 0; lane < lanes; ++lane) {
        const auto slice = SplitPullRows(validRows, active, lane);
        EXPECT_EQ(slice.Size() != 0, lane < active);
        uint32_t srcBegin = 0;
        for (uint32_t src = 0; src < sourceRows.size(); ++src) {
            const uint32_t srcEnd = srcBegin + sourceRows[src];
            const auto overlap = IntersectPullRows(slice, {srcBegin, srcEnd});
            for (uint32_t row = overlap.begin; row < overlap.end; ++row) {
                ASSERT_LT(row, actual.size());
                EXPECT_EQ(actual[row], 0U) << "Destination row " << rowBase + row;
                actual[row] = (src + 1) * kSourceStride + row - srcBegin;
            }
            srcBegin = srcEnd;
        }
    }
    EXPECT_EQ(actual, expected);
}

TEST(ZbalDfcPull, AllLanesHelpSingleHotSource)
{
    constexpr uint32_t kLanes = 48;
    constexpr uint32_t kRows = 97;
    EXPECT_EQ(ActivePullLanes(kRows, kLanes), kLanes);
    EXPECT_EQ(SplitPullRows(kRows, kLanes, 0).Size(), 3U);
    EXPECT_EQ(SplitPullRows(kRows, kLanes, kLanes - 1).Size(), 2U);
    CheckPullCoverage({0, 0, kRows, 0, 0, 0, 0, 0}, kLanes, 0, kRows);
}

TEST(ZbalDfcPull, CoversMultipleSourcesEvenWhenLanesAreFewerThanRanks)
{
    CheckPullCoverage({4, 4, 4, 4}, 4, 0, 16);
    CheckPullCoverage({3, 1, 0, 8, 0, 2}, 2, 0, 14);
}

TEST(ZbalDfcPull, HandlesSmallEmptyAndClippedGroups)
{
    CheckPullCoverage({1, 0, 2}, 8, 0, 3);
    CheckPullCoverage({0, 0, 0}, 8, 0, 5);
    CheckPullCoverage({2, 4, 3}, 4, 4, 9);
    CheckPullCoverage({2, 4, 3}, 4, 10, 9);
    constexpr uint32_t kMax = std::numeric_limits<uint32_t>::max();
    EXPECT_EQ(ValidPullRows(kMax - 3, 20, kMax), 3U);
}

TEST(ZbalDfcPull, ReadyCounterAccountsForEveryTokenOrWeightLane)
{
    constexpr uint32_t kLanes = 8;
    for (bool foreignWeights : {false, true}) {
        for (uint32_t active = 0; active <= kLanes; ++active) {
            uint32_t total = 0;
            for (uint32_t lane = 0; lane < kLanes; ++lane) {
                const uint32_t increment = PullReadyIncrement(lane, active, kLanes, foreignWeights);
                const bool required = foreignWeights || lane < active || lane == 0;
                EXPECT_EQ(increment > 0, required);
                total += increment;
            }
            EXPECT_EQ(total, kLanes);
        }
    }
}

}  // namespace
}  // namespace zbal::dfc
