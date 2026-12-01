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

#ifndef ZBAL_DFC_READY_SCHEDULE_H
#define ZBAL_DFC_READY_SCHEDULE_H

#include "zbal_dfc_layout.h"

#ifdef CATLASS_DEVICE
#define ZBAL_READY_FN CATLASS_DEVICE
#define ZBAL_READY_GM __gm__
#else
#define ZBAL_READY_FN inline
#define ZBAL_READY_GM
#endif

namespace zbal::dfc {

constexpr uint32_t kPullBytes = 256 * 1024;
constexpr uint32_t kHotBytes = 512 * 1024;
constexpr uint32_t kWeightKinds = 4;
constexpr uint32_t kStopTask = kWeightKinds + 1;

ZBAL_READY_FN uint32_t PullRows(uint32_t stride)
{
    return stride > kPullBytes ? 1 : kPullBytes / stride;
}

ZBAL_READY_FN uint64_t FragmentCount(uint64_t length, uint32_t step)
{
    return length / step + (length % step != 0);
}

struct PullCursor {
    uint32_t position;
    uint32_t end;
    uint32_t segment;
    uint64_t offset;
};

// Only the coordinator mutates the cursors, group order and remaining counts.
// The AIC coordinator reads the published order using the same selection policy.
struct ReadyQueues {
    ZBAL_READY_GM ReadyGroup *groups;
    ZBAL_READY_GM ReadySegment *segments;
    uint32_t ranks;
    uint32_t expertsPerRank;
    uint32_t rowsPerTask;
    int64_t slabBytes[kWeightKinds];

    ZBAL_READY_FN bool Before(uint32_t a, uint32_t b) const
    {
        if (groups[a].hot != groups[b].hot) {
            return groups[a].hot > groups[b].hot;
        }
        if (groups[a].cost == groups[b].cost) {
            return a < b;
        }
        return groups[a].hot ? groups[a].cost > groups[b].cost : groups[a].cost < groups[b].cost;
    }

    ZBAL_READY_FN void Insert(uint32_t group, uint32_t position)
    {
        while (position > 0 && Before(group, groups[position - 1].order)) {
            groups[position].order = groups[position - 1].order;
            --position;
        }
        groups[position].order = group;
    }

    // Segments 0..EP-1 contain token rows. The four following segments are weight slabs.
    ZBAL_READY_FN bool Pop(PullCursor &cursor, ZBAL_READY_GM ReadyTask &task) const
    {
        while (cursor.position < cursor.end) {
            const uint32_t id = groups[cursor.position].order;
            const bool token = cursor.segment < ranks;
            const uint32_t kind = token ? 0 : cursor.segment - ranks + 1;
            const auto &src = segments[static_cast<uint64_t>(id) * ranks + (token ? cursor.segment : 0)];
            const uint64_t length = token ? src.rows : static_cast<uint64_t>(slabBytes[kind - 1]);
            const uint32_t step = token ? rowsPerTask : kPullBytes;
            if (cursor.offset < length) {
                const uint64_t left = length - cursor.offset;
                task.group = id;
                task.kind = kind;
                task.source = token ? cursor.segment : groups[id].expert / expertsPerRank;
                task.byteOffset = token ? 0 : cursor.offset;
                task.srcRow = token ? src.srcRow + static_cast<uint32_t>(cursor.offset) : 0;
                task.dstRow = token ? src.dstRow + static_cast<uint32_t>(cursor.offset) : 0;
                task.length = left < step ? static_cast<uint32_t>(left) : step;
                cursor.offset += task.length;
                return true;
            }
            cursor.offset = 0;
            if (++cursor.segment == ranks + (groups[id].slot >= 0 ? kWeightKinds : 0)) {
                ++cursor.position;
                cursor.segment = 0;
            }
        }
        return false;
    }

    ZBAL_READY_FN bool Assign(PullCursor (&buckets)[2], uint32_t lane, uint32_t workers,
                              ZBAL_READY_GM ReadyTask &task, uint32_t &borrowed) const
    {
        const uint32_t coldQuota = workers < 4 ? 1 : workers / 4;
        const uint32_t preferred = lane <= coldQuota ? 0 : 1;
        if (Pop(buckets[preferred], task)) {
            return true;
        }
        if (Pop(buckets[1 - preferred], task)) {
            ++borrowed;
            return true;
        }
        task.kind = kStopTask;
        return false;
    }

    template <class IsReady>
    ZBAL_READY_FN uint32_t Select(uint32_t active, IsReady isReady) const
    {
        for (uint32_t i = 0; i < active; ++i) {
            const uint32_t id = groups[i].order;
            if (isReady(id)) {
                return id;
            }
        }
        return UINT32_MAX;
    }
};

}  // namespace zbal::dfc

#undef ZBAL_READY_GM
#undef ZBAL_READY_FN
#endif
