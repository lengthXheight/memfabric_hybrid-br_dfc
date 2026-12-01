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

#ifndef ZBAL_DFC_PULL_H
#define ZBAL_DFC_PULL_H

#include <cstdint>

#if defined(CATLASS_DEVICE)
#define ZBAL_DFC_PULL_FN CATLASS_DEVICE constexpr
#else
#define ZBAL_DFC_PULL_FN constexpr
#endif

namespace zbal::dfc {

struct PullRows {
    uint32_t begin;
    uint32_t end;

    ZBAL_DFC_PULL_FN uint32_t Size() const
    {
        return end - begin;
    }
};

ZBAL_DFC_PULL_FN uint32_t ValidPullRows(uint32_t rowBase, uint32_t rows, uint32_t capacity)
{
    const uint32_t available = rowBase < capacity ? capacity - rowBase : 0;
    return rows < available ? rows : available;
}

ZBAL_DFC_PULL_FN uint32_t ActivePullLanes(uint32_t rows, uint32_t lanes)
{
    return rows < lanes ? rows : lanes;
}

ZBAL_DFC_PULL_FN PullRows SplitPullRows(uint32_t rows, uint32_t activeLanes, uint32_t lane)
{
    if (lane >= activeLanes) {
        return {0, 0};
    }
    const uint32_t perLane = rows / activeLanes;
    const uint32_t extra = rows % activeLanes;
    const uint32_t begin = lane * perLane + (lane < extra ? lane : extra);
    return {begin, begin + perLane + (lane < extra ? 1U : 0U)};
}

ZBAL_DFC_PULL_FN PullRows IntersectPullRows(PullRows lane, PullRows source)
{
    const uint32_t begin = lane.begin > source.begin ? lane.begin : source.begin;
    const uint32_t end = lane.end < source.end ? lane.end : source.end;
    return {begin, end > begin ? end : begin};
}

// Lane 0 acknowledges the idle lanes only after finishing its own work.
ZBAL_DFC_PULL_FN uint32_t PullReadyIncrement(uint32_t lane, uint32_t activeLanes, uint32_t lanes,
                                            bool copiesForeignWeights)
{
    if (copiesForeignWeights) {
        return 1;
    }
    if (lane == 0) {
        return activeLanes == 0 ? lanes : lanes - activeLanes + 1;
    }
    return lane < activeLanes ? 1U : 0U;
}

}  // namespace zbal::dfc

#undef ZBAL_DFC_PULL_FN
#endif  // ZBAL_DFC_PULL_H
