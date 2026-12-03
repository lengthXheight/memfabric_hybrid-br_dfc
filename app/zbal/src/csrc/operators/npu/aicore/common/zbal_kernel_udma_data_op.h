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

// The original SMEM UDMA transport exposes QP 0 for each peer.
constexpr uint32_t ZBAL_UDMA_QP_IDX = 0U;

// GM -> peer GM without touching UB: the SGE points straight at the local bytes and the queue carries one WQE,
// so the per-row staging (and its copy bandwidth) disappears. dst/src are symmetric-window GVA addresses.
__aicore__ inline void WriteRemote(uint32_t shmemId, __gm__ uint8_t *dst, __gm__ uint8_t *src, uint32_t pe,
                                   uint64_t bytes)
{
    smem_shm_udma_write<uint8_t>(shmemId, dst, src, pe, ZBAL_UDMA_QP_IDX, bytes);
}

__aicore__ inline __gm__ SmemShmAivUdmaInfo *GetSerialInfo(uint32_t shmemId)
{
    auto *info = smem_shm_udma_qp_info_fetch(shmemId);
    return info != nullptr && info->qpNum == 1U && info->table.sqPtr != 0 && info->table.scqPtr != 0 ? info : nullptr;
}

__aicore__ inline bool SerialPeerReady(uint32_t shmemId, __gm__ SmemShmAivUdmaInfo *info, uint32_t peer)
{
    if (peer >= smem_shm_get_global_rank_size(shmemId) || peer == smem_shm_get_global_rank(shmemId)) {
        return false;
    }
    auto *cq = reinterpret_cast<__gm__ SmemShmUdmaCqCtx *>(info->table.scqPtr) + peer;
    auto *sq = smem_shm_udma_get_qp_ctx(info, peer, ZBAL_UDMA_QP_IDX);
    return cq->bufAddr != 0 && cq->dbAddr != 0 && sq->bufAddr != 0 && sq->dbAddr != 0 &&
           smem_shm_udma_pending_limit(cq->depth, sq->depth) != 0;
}

// The caller owns all QP 0 contexts and finishes each peer's batch before posting to another peer.
__aicore__ inline void DrainSerial(uint32_t shmemId, __gm__ SmemShmAivUdmaInfo *info, uint32_t peer)
{
    auto *sq = smem_shm_udma_get_qp_ctx(info, peer, ZBAL_UDMA_QP_IDX);
    const uint32_t posted = sq->wqeCnt;
    if (posted == sq->tail) {
        return;
    }
    auto *cqs = reinterpret_cast<__gm__ SmemShmUdmaCqCtx *>(info->table.scqPtr);
    auto *cq = cqs + peer;
    auto *physicalCq = cq;
    // Peers that share a CQ ring advance the cursor in the first context for that ring.
    for (uint32_t other = 0; other < peer; ++other) {
        if (cqs[other].bufAddr == cq->bufAddr) {
            physicalCq = cqs + other;
            break;
        }
    }
    cq->tail = physicalCq->tail;
    const uint32_t target = cq->tail + (posted - sq->tail);
    const uint32_t status = smem_shm_udma_poll_cq(peer, ZBAL_UDMA_QP_IDX, target, info);
    if (status != 0U) {
        AscendC::printf("[ERROR] UDMA CQ failed, shmemId=%u peer=%u status=%u\n", shmemId, peer, status);
        trap();
    }
    physicalCq->tail = target;
    sq->tail = posted;
}

template <SmemShmUdmaOpcode Op>
__aicore__ inline void PostSerial(uint32_t shmemId, __gm__ SmemShmAivUdmaInfo *info, uint32_t peer,
                                  __gm__ uint8_t *dst, __gm__ uint8_t *src, uint64_t bytes,
                                  uint64_t chunkBytes, uint32_t &pending)
{
    const auto *cq = smem_shm_udma_get_cq_ctx(info, peer, ZBAL_UDMA_QP_IDX);
    const auto *sq = smem_shm_udma_get_qp_ctx(info, peer, ZBAL_UDMA_QP_IDX);
    const uint32_t batchWqes = smem_shm_udma_pending_limit(cq->depth, sq->depth);
    for (uint64_t off = 0; off < bytes; off += chunkBytes) {
        const uint64_t slice = bytes - off < chunkBytes ? bytes - off : chunkBytes;
        if constexpr (Op == SmemShmUdmaOpcode::UDMA_OP_READ) {
            smem_shm_udma_read<uint8_t>(shmemId, dst + off, src + off, peer, ZBAL_UDMA_QP_IDX, slice);
        } else {
            WriteRemote(shmemId, dst + off, src + off, peer, slice);
        }
        if (++pending == batchWqes) {
            DrainSerial(shmemId, info, peer);
            pending = 0;
        }
    }
}

} // namespace udma
} // namespace zbal

#endif // ZBAL_KERNEL_UDMA_DATA_OP_H
