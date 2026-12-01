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
#include <array>
#include <vector>
#include "zbal_dfc_ready_schedule.h"

namespace {
using namespace zbal::dfc;

struct ReadyQueueTest : testing::Test {
    std::array<ReadyGroup, 4> groups{};
    std::array<ReadySegment, 8> segments{};
    ReadyQueues queues{groups.data(), segments.data(), 2, 2, 3, {kPullBytes + 32, 32, kPullBytes, 64}};

    void SetUp() override
    {
        for (auto &group : groups) {
            group.slot = -1;
        }
    }
};

TEST_F(ReadyQueueTest, ReadyOrderSkipsBlockedHotGroupsAndBreaksCostTiesById)
{
    constexpr uint32_t costs[] = {7, kHotBytes, 3, kHotBytes};
    for (uint32_t g = 0; g < groups.size(); ++g) {
        groups[g].cost = costs[g];
        groups[g].hot = costs[g] >= kHotBytes;
        queues.Insert(g, g);
    }
    std::array<bool, 4> ready{};
    const auto select = [&] { return queues.Select(4, [&](uint32_t g) { return ready[g]; }); };
    EXPECT_EQ(select(), UINT32_MAX);
    ready = {true, false, true, false};
    EXPECT_EQ(select(), 2U);
    ready[3] = true;
    EXPECT_EQ(select(), 3U);
    ready[1] = true;
    EXPECT_EQ(select(), 1U);
}

TEST_F(ReadyQueueTest, EmptyGroupListAndSingleFragment)
{
    PullCursor buckets[2]{};
    ReadyTask task{};
    uint32_t loans = 0;
    EXPECT_FALSE(queues.Assign(buckets, 1, 3, task, loans));
    EXPECT_EQ(task.kind, kStopTask);
    EXPECT_EQ(queues.Select(0, [](uint32_t) { return true; }), UINT32_MAX);
    buckets[0].end = 1;
    segments[1] = {9, 0, 1};
    EXPECT_TRUE(queues.Assign(buckets, 1, 3, task, loans));
    EXPECT_EQ(task.srcRow, 9U);
    EXPECT_EQ(task.source, 1U);
    EXPECT_EQ(task.length, 1U);
    EXPECT_FALSE(queues.Assign(buckets, 1, 3, task, loans));
}

TEST_F(ReadyQueueTest, WorkerRechecksItsQuotaAfterEachBorrowedFragment)
{
    groups[0].order = 0;
    groups[1].order = 1;
    segments[0].rows = 4;
    segments[2].rows = 4;
    ReadyTask task{};
    for (const uint32_t lane : {1U, 2U}) {
        const uint32_t home = lane == 1 ? 0 : 1;
        uint32_t loans = 0;
        PullCursor buckets[2] = {{0, 1, 0, 0}, {1, 2, 0, 0}};
        buckets[home].end = buckets[home].position;
        EXPECT_TRUE(queues.Assign(buckets, lane, 7, task, loans));
        EXPECT_EQ(task.group, 1 - home);
        EXPECT_EQ(loans, 1U);
        ++buckets[home].end;
        EXPECT_TRUE(queues.Assign(buckets, lane, 7, task, loans));
        EXPECT_EQ(task.group, home);
        EXPECT_EQ(loans, 1U);
    }
}

TEST_F(ReadyQueueTest, RemoteSlabAndSourceRowsAreCoveredExactlyOnce)
{
    groups[0].slot = 0;
    groups[0].expert = 3;
    segments[0] = {8, 0, 1};
    segments[1] = {3, 1, 7};
    for (uint32_t launch = 0; launch < 2; ++launch) {
        PullCursor cursor{0, 1, 0, 0};
        ReadyTask task{};
        std::array<uint32_t, 4> copied{};
        std::vector<uint32_t> rows(8);
        uint32_t tasks = 0;
        while (queues.Pop(cursor, task)) {
            ++tasks;
            if (task.kind == 0) {
                ASSERT_LE(task.dstRow + task.length, rows.size());
                const auto &src = segments[task.source];
                EXPECT_EQ(task.srcRow - src.srcRow, task.dstRow - src.dstRow);
                for (uint32_t r = task.dstRow; r < task.dstRow + task.length; ++r) {
                    ++rows[r];
                }
            } else {
                ASSERT_LE(task.kind, kWeightKinds);
                EXPECT_EQ(task.source, 1U);
                EXPECT_EQ(task.byteOffset, copied[task.kind - 1]);
                copied[task.kind - 1] += task.length;
            }
        }
        EXPECT_EQ(tasks, 9U);
        EXPECT_EQ(rows, std::vector<uint32_t>(8, 1));
        for (uint32_t k = 0; k < kWeightKinds; ++k) {
            EXPECT_EQ(copied[k], queues.slabBytes[k]);
        }
    }
}

TEST_F(ReadyQueueTest, SourceStrideAndWorkspaceBoundaries)
{
    EXPECT_EQ(PullRows(kPullBytes + 512), 1U);
    EXPECT_EQ(PullRows(8192), 32U);
    EXPECT_EQ(FragmentCount(0, 32), 0U);
    EXPECT_EQ(FragmentCount(33, 32), 2U);
    const auto l = MakeReadyLayout(17, 8, 48);
    EXPECT_EQ(l.mail % 512, 0U);
    EXPECT_EQ(l.rounds - l.done, 17 * sizeof(ReadySignal));
    EXPECT_EQ(l.ack - l.mail, 48 * sizeof(ReadyTask));
    EXPECT_GE(l.bytes - l.retired, 24 * sizeof(ReadySignal));
    EXPECT_EQ(l.bytes % 512, 0U);
}
}  // namespace
