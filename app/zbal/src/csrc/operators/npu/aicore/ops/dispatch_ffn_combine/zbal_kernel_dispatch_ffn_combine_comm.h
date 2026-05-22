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
/* Adapted from fused_deep_moe/zbal_kernel_fused_deep_moe_comm.h */

#ifndef ZBAL_KERNEL_DISPATCH_FFN_COMBINE_COMM_H
#define ZBAL_KERNEL_DISPATCH_FFN_COMBINE_COMM_H

#include "zbal_kernel_utils.h"
#include "zbal_comm_host_device_struct.h"

namespace ZbalCam {

struct ZbalCommContext {
    __gm__ CommGroupInfo *comm;
    __gm__ uint8_t *dataWindowBase;
    __gm__ uint8_t *stateWindowBase;
    uint64_t dataWindowSize;
    uint64_t stateWindowSize;
    uint32_t myRankId;
    uint32_t worldSize;
    uint64_t localDeviceMemSize;
    // Pre-computed adjusted bases: (base - myWorldRank * localDeviceMemSize).
    // Eliminates the redundant peerGroupRank2WorldRank[curPe] GM read in
    // every GetZbalDataAddr / GetZbalStateAddr call (curPe never changes).
    uint64_t adjustedDataBase;
    uint64_t adjustedStateBase;
};

// Must be called once after ZbalCommContext fields (comm, dataWindowBase,
// stateWindowBase, myRankId, localDeviceMemSize) are set, before any
// GetZbalDataAddr / GetZbalStateAddr calls.
__aicore__ inline void ZbalContextCommitAddrs(ZbalCommContext *ctx)
{
    int32_t myWorldRank = static_cast<int32_t>(
        ctx->comm->peerGroupRank2WorldRank[ctx->myRankId]);
    uint64_t myWorldRankU64 = static_cast<uint64_t>(myWorldRank);
    uint64_t offsetAMyRank = myWorldRankU64 * ctx->localDeviceMemSize;
    ctx->adjustedDataBase =
        reinterpret_cast<uint64_t>(ctx->dataWindowBase) - offsetAMyRank;
    ctx->adjustedStateBase =
        reinterpret_cast<uint64_t>(ctx->stateWindowBase) - offsetAMyRank;
}

// Get data window address for a specific rank.
// Uses pre-computed adjustedDataBase to save 1 GM read per remote call.
__aicore__ inline GM_ADDR GetZbalDataAddr(ZbalCommContext *ctx, int32_t rankId, uint64_t offset)
{
    if (ctx->myRankId == static_cast<uint32_t>(rankId)) {
        return (GM_ADDR)(ctx->dataWindowBase + offset);
    }
    uint64_t worldDstPe = static_cast<uint64_t>(
        ctx->comm->peerGroupRank2WorldRank[rankId]);
    uint64_t dstPtr = ctx->adjustedDataBase +
                      worldDstPe * ctx->localDeviceMemSize;
    return (GM_ADDR)(dstPtr + offset);
}

// Get state window address for a specific rank.
// Uses pre-computed adjustedStateBase to save 1 GM read per remote call.
__aicore__ inline GM_ADDR GetZbalStateAddr(ZbalCommContext *ctx, int32_t rankId, uint64_t offset)
{
    if (ctx->myRankId == static_cast<uint32_t>(rankId)) {
        return (GM_ADDR)(ctx->stateWindowBase + offset);
    }
    uint64_t worldDstPe = static_cast<uint64_t>(
        ctx->comm->peerGroupRank2WorldRank[rankId]);
    uint64_t dstPtr = ctx->adjustedStateBase +
                      worldDstPe * ctx->localDeviceMemSize;
    return (GM_ADDR)(dstPtr + offset);
}

// Cache-coherent state-flag helpers.  Cross-rank readers must see the latest
// value in GM, so we clean/invalidate the cache line after writes and before
// reads.  These wrap GlobalTensor scalar access to avoid the UB overlap issue
// that occurs when scalar flags are staged through a shared UB buffer.
__aicore__ inline void ZbalStateFlagSet(__gm__ uint32_t *addr, uint32_t value)
{
    AscendC::GlobalTensor<uint32_t> flag;
    flag.SetGlobalBuffer(addr);
    flag.SetValue(0, value);
    zbal::dcciCacheline(reinterpret_cast<__gm__ uint8_t *>(addr));
}

__aicore__ inline uint32_t ZbalStateFlagGet(__gm__ uint32_t *addr)
{
    zbal::dcciCacheline(reinterpret_cast<__gm__ uint8_t *>(addr));
    AscendC::GlobalTensor<uint32_t> flag;
    flag.SetGlobalBuffer(addr);
    return flag.GetValue(0);
}

} // namespace ZbalCam

#endif // ZBAL_KERNEL_DISPATCH_FFN_COMBINE_COMM_H
