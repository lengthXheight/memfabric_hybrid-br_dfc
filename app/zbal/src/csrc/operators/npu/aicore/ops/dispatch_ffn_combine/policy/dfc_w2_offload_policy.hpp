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

// dfc w2 host-offload policy: the decision layer of the GMM2 weight offload.
//
// The offload keeps GMM1's w1/scale1 resident in HBM and streams only the GMM2
// weight pair (w2/scale2) from the acc_offload SHARED host pool:
//   * one private HBM slot per planned group (slot id == group id, never reused),
//   * whole tail AIC blocks copy every group's w2/scale2 slabs while the
//     compute blocks pull tokens, and publish a per-group arrival counter that
//     the AIC waits on before its GMM2 B-read,
//   * ZBAL_OFF_W2_RATIO (0..100) selects how many of the TRAILING groups are
//     served from the pool; the remaining head groups read the resident HBM
//     tensor, so the caller must keep w2/scale2 alive for ratio < 100.
//
// The device uses this policy to interpret the host tiling fields.

#ifndef ZBAL_DFC_W2_OFFLOAD_POLICY_HPP
#define ZBAL_DFC_W2_OFFLOAD_POLICY_HPP

#include <cstdint>

#include "catlass/catlass.hpp"
#include "zbal_dfc_layout.h"

namespace ZbalCam {

struct DfcW2OffloadPolicy {
    uint32_t enabled = 0;   // 1 = w2/scale2 stream from the host pool
    uint32_t ratio = 100;   // percent of groups served from the pool
    uint64_t poolW2Gva = 0; // this rank's host-pool w2 region base
    uint64_t poolS2Gva = 0; // this rank's host-pool scale2 region base

    // These helpers run on AIC/AIV even with offload disabled. Keep device-qualified: a host-only call can make
    // the optimized kernel body unreachable in the CANN split-core build.
    CATLASS_HOST_DEVICE
    bool On() const
    {
        return enabled != 0;
    }

    // Copy lanes occupy the last four AIC blocks; both subblocks of those
    // blocks copy, so a copy block never runs compute work and a compute block
    // keeps both of its subblocks for the pull / SwiGLU / combine stripes.
    CATLASS_HOST_DEVICE
    uint32_t CopyBlockNum(uint32_t launchedAivNum) const
    {
        const uint32_t blockNum = launchedAivNum / 2u;
        constexpr uint32_t copyBlocks = zbal::dfc::kW2CopyAivs / 2U;
        return On() && copyBlocks < blockNum ? copyBlocks : 0U;
    }

    CATLASS_HOST_DEVICE
    uint32_t WorkBlockNum(uint32_t launchedAivNum) const
    {
        return launchedAivNum / 2u - CopyBlockNum(launchedAivNum);
    }

    CATLASS_HOST_DEVICE
    uint32_t CopyAivNum(uint32_t launchedAivNum) const
    {
        return 2u * CopyBlockNum(launchedAivNum);
    }

    // Compute AIV lanes = launched lanes - 2 * copy blocks.
    CATLASS_HOST_DEVICE
    uint32_t WorkAivNum(uint32_t launchedAivNum) const
    {
        return 2u * WorkBlockNum(launchedAivNum);
    }

    // True when laneIdx belongs to a tail copy block. The flat AIV id is
    // block + sub * blockNum, so both subblock planes of the tail blocks match.
    // Disabled offload never reports a copy lane.
    CATLASS_HOST_DEVICE
    bool IsCopyLane(uint32_t launchedAivNum, uint32_t laneIdx) const
    {
        if (CopyBlockNum(launchedAivNum) == 0U) {
            return false;
        }
        const uint32_t blockNum = launchedAivNum / 2u;
        const uint32_t block = laneIdx < blockNum ? laneIdx : laneIdx - blockNum;
        return block >= WorkBlockNum(launchedAivNum);
    }

    // Copy-lane index in [0, 2 * copyBlocks): (block - workBlockNum) * 2 + sub.
    // The arrival counter and the copy stripe both use this local id.
    CATLASS_HOST_DEVICE
    uint32_t CopyLaneIdx(uint32_t launchedAivNum, uint32_t laneIdx) const
    {
        const uint32_t blockNum = launchedAivNum / 2u;
        const uint32_t workBlockNum = WorkBlockNum(launchedAivNum);
        const uint32_t block = laneIdx < blockNum ? laneIdx : laneIdx - blockNum;
        const uint32_t sub = laneIdx < blockNum ? 0u : 1u;
        return (block - workBlockNum) * 2u + sub;
    }

    // Compact compute-lane index in [0, WorkAivNum): block + sub * workBlockNum.
    // The token pull and the SwiGLU epilogue stripe over this dense range, so
    // every compute lane carries the same share no matter where the copy blocks
    // sit. Only valid on compute lanes.
    CATLASS_HOST_DEVICE
    uint32_t WorkLaneIdx(uint32_t launchedAivNum, uint32_t laneIdx) const
    {
        if (!On() || launchedAivNum < 2u) {
            return laneIdx;
        }
        const uint32_t blockNum = launchedAivNum / 2u;
        const uint32_t workBlockNum = WorkBlockNum(launchedAivNum);
        const uint32_t block = laneIdx < blockNum ? laneIdx : laneIdx - blockNum;
        const uint32_t sub = laneIdx < blockNum ? 0u : 1u;
        return block + sub * workBlockNum;
    }

    // A group streams through its private slot when offload is on and either the
    // group is foreign (slot >= 0: its slab never resides locally) or it falls in
    // the trailing ceil(groups * ratio / 100) window. The trailing window lets
    // GMM2 start on the head groups straight from HBM while the copy lanes fill
    // the later slots, instead of blocking the first group on the pool copy.
    CATLASS_HOST_DEVICE
    bool UseSlot(uint32_t groupIdx, int32_t slot, uint32_t groups) const
    {
        if (!On()) {
            return false;
        }
        if (slot >= 0) {
            return true;
        }
        if (ratio >= 100 || groups == 0) {
            return true;
        }
        const uint64_t offGroups =
            (static_cast<uint64_t>(groups) * static_cast<uint64_t>(ratio) + 99) / 100;
        return static_cast<uint64_t>(groupIdx) + offGroups >= groups;
    }
};

} // namespace ZbalCam

#endif // ZBAL_DFC_W2_OFFLOAD_POLICY_HPP
