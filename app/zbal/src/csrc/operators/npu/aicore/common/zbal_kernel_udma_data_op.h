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
#ifndef ZBAL_KERNEL_UDMA_DATA_OP_H
#define ZBAL_KERNEL_UDMA_DATA_OP_H

#include "kernel_operator.h"
#include "smem_shm_aicore_base_udma.h"

namespace zbal {
namespace udma {

__aicore__ inline __gm__ SmemShmAivUdmaInfo *GetInfo(uint32_t shmemId)
{
    auto *info = smem_shm_udma_qp_info_fetch(shmemId);
    if (info == nullptr || info->pathCapacity == 0 || info->activeLanes == 0 || info->activeLanes > info->qpNum ||
        info->table.sqPtr == 0 || info->table.scqPtr == 0 || info->table.memPtr == 0 || info->laneLocks == 0) {
        return nullptr;
    }
    return info;
}

__aicore__ inline uint32_t WorkerCount(__gm__ SmemShmAivUdmaInfo *info, uint32_t cores)
{
    return cores < info->activeLanes ? cores : info->activeLanes;
}

__aicore__ inline uint32_t PathCount(uint32_t shmemId, __gm__ SmemShmAivUdmaInfo *info, uint32_t peer)
{
    if (peer >= smem_shm_get_global_rank_size(shmemId) || peer == smem_shm_get_global_rank(shmemId)) {
        return 0;
    }
    const uint32_t count = smem_shm_udma_get_mem_info(info, peer, 0U)->peerPathCount;
    return count <= info->pathCapacity ? count : 0U;
}

__aicore__ inline bool PeerReady(uint32_t shmemId, __gm__ SmemShmAivUdmaInfo *info, uint32_t peer, uint32_t lane)
{
    return lane < info->activeLanes && PathCount(shmemId, info, peer) != 0 &&
        smem_shm_udma_get_mem_info(info, peer, lane)->pathWeight != 0;
}

__aicore__ inline uint32_t RemotePathWeight(__gm__ SmemShmAivUdmaInfo *info, uint32_t peer, uint32_t lane,
                                            uint32_t path, uint64_t address, uint64_t bytes)
{
    const auto *mem = smem_shm_udma_get_mem_info(info, peer, lane, path);
    if (address < mem->addr || address - mem->addr > mem->len || bytes > mem->len - (address - mem->addr)) {
        return 0;
    }
    return mem->pathWeight;
}

__aicore__ inline void FlushQueues(__gm__ SmemShmAivUdmaInfo *info, uint32_t peer, uint32_t lane, uint32_t path = 0)
{
    auto *sq = smem_shm_udma_get_qp_ctx(info, peer, lane, path);
    auto *cq = smem_shm_udma_get_cq_ctx(info, peer, lane, path);
    dcci_cachelines(reinterpret_cast<__gm__ uint8_t *>(sq), sizeof(*sq));
    dcci_cachelines(reinterpret_cast<__gm__ uint8_t *>(cq), sizeof(*cq));
#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
}

// One AIV owns a lane's paths within a kernel. The lock also protects them across kernel launches.
__aicore__ inline void AcquireLane(__gm__ SmemShmAivUdmaInfo *info, uint32_t peer, uint32_t lane)
{
#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510
    auto *lock = reinterpret_cast<__gm__ uint32_t *>(info->laneLocks + lane * SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE);
    constexpr uint32_t kLockPolls = 1000000U;
    for (uint32_t poll = 0; poll < kLockPolls; ++poll) {
        if (AscendC::AtomicCas(lock, 0U, 1U) == 0U) {
            return;
        }
        AscendC::Nop<500>();
    }
    AscendC::printf("[ERROR] UDMA lane lock timeout, peer=%u lane=%u\n", peer, lane);
    trap();
#else
    (void)info;
    (void)peer;
    (void)lane;
#endif
}

__aicore__ inline void ReleaseLane(__gm__ SmemShmAivUdmaInfo *info, uint32_t lane)
{
#if defined(ZBAL_ASCEND_NPU_A5) && CATLASS_ARCH == 3510
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    auto *lock = reinterpret_cast<__gm__ uint32_t *>(info->laneLocks + lane * SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE);
    (void)AscendC::AtomicCas(lock, 1U, 0U);
#else
    (void)info;
    (void)lane;
#endif
}

__aicore__ inline void Acquire(__gm__ SmemShmAivUdmaInfo *info, uint32_t peer, uint32_t lane, uint32_t pathCount = 1)
{
    AcquireLane(info, peer, lane);
    for (uint32_t path = 0; path < pathCount; ++path) {
        FlushQueues(info, peer, lane, path);
    }
}

__aicore__ inline void Release(__gm__ SmemShmAivUdmaInfo *info, uint32_t peer, uint32_t lane, uint32_t pathCount = 1)
{
    for (uint32_t path = 0; path < pathCount; ++path) {
        FlushQueues(info, peer, lane, path);
    }
    ReleaseLane(info, lane);
}

__aicore__ inline void Drain(uint32_t shmemId, __gm__ SmemShmAivUdmaInfo *info, uint32_t peer, uint32_t lane,
                             uint32_t path = 0)
{
    const uint32_t status = smem_shm_udma_wait(info, peer, lane, path);
    if (status != 0U) {
        AscendC::printf("[ERROR] UDMA CQ failed, shmemId=%u peer=%u lane=%u path=%u status=%u\n",
                        shmemId, peer, lane, path, status);
        trap();
    }
}

// pending may be shared across paths of one lane: the threshold only forces an early drain of the current path,
// and each SQ reclaims its own CQ on overflow inside post_send.
template<SmemShmUdmaOpcode Op>
__aicore__ inline void Post(uint32_t shmemId, __gm__ SmemShmAivUdmaInfo *info, uint32_t peer, uint32_t lane,
                            __gm__ uint8_t *dst, __gm__ uint8_t *src, uint64_t bytes, uint32_t chunkBytes,
                            uint32_t &pending, uint32_t path = 0)
{
    constexpr uint32_t kBatchWqes = SMEM_SHM_UDMA_SQ_BASKBLK_CNT - SMEM_SHM_UDMA_POLL_CQ_THRESHOLD;
    static_assert(kBatchWqes < SMEM_SHM_UDMA_CQ_DEPTH_DEFAULT, "A UDMA batch must fit in the CQ");
    for (uint64_t off = 0; off < bytes; off += chunkBytes) {
        const uint64_t slice = bytes - off < chunkBytes ? bytes - off : chunkBytes;
        if constexpr (Op == SmemShmUdmaOpcode::UDMA_OP_READ) {
            smem_shm_udma_read<uint8_t>(shmemId, dst + off, src + off, peer, lane, slice, path);
        } else {
            smem_shm_udma_write<uint8_t>(shmemId, dst + off, src + off, peer, lane, slice, path);
        }
        if (++pending == kBatchWqes) {
            Drain(shmemId, info, peer, lane, path);
            pending = 0;
        }
    }
}

} // namespace udma
} // namespace zbal

#endif // ZBAL_KERNEL_UDMA_DATA_OP_H
