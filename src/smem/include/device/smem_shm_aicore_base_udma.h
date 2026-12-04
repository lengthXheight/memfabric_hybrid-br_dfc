/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
*/
#ifndef __MEMFABRIC_SMEM_AI_CORE_BASE_UDMA_H__
#define __MEMFABRIC_SMEM_AI_CORE_BASE_UDMA_H__

#include "smem_shm_aicore_base_define.h"
#include "smem_shm_aicore_base_meta.h"

// UDMA queue depth constants (must match host-side UdmaTransportManager)
constexpr uint32_t SMEM_SHM_UDMA_CQ_DEPTH_DEFAULT = 32768U;
constexpr uint32_t SMEM_SHM_UDMA_SQ_DEPTH_DEFAULT = 8192U;
constexpr uint32_t SMEM_SHM_UDMA_MAX_SQE_BB_NUM = 4U;
constexpr uint32_t SMEM_SHM_UDMA_SQ_BASKBLK_CNT = SMEM_SHM_UDMA_SQ_DEPTH_DEFAULT * SMEM_SHM_UDMA_MAX_SQE_BB_NUM;
constexpr uint32_t SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE = 64U;
constexpr uint32_t SMEM_SHM_UDMA_NUM_CQE_PER_POLL_CQ = 100U;
constexpr uint32_t SMEM_SHM_UDMA_MAX_RETRY_TIMES = 1000000U;
constexpr uint32_t SMEM_SHM_UDMA_POLL_CQ_THRESHOLD = 10U;
constexpr uint32_t SMEM_SHM_UDMA_EID_RAW_SIZE = 16U;
constexpr uint32_t SMEM_SHM_UDMA_INFO_MAGIC = 0x55444D42U;

// WQE/CQE lines must be flushed to HBM before the doorbell is rung; the other device headers leave this helper to
// their includers, so the UDMA path carries its own copy (same shape as zbal's device data-op header).
#ifndef SMEM_SHM_UDMA_DCCI_DEFINED
#define SMEM_SHM_UDMA_DCCI_DEFINED
SMEM_SHM_INLINE_AICORE void dcci_cachelines(__gm__ uint8_t *addr, uint64_t length)
{
    __gm__ uint8_t *start =
        (__gm__ uint8_t *)((uint64_t)addr / SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE * SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE);
    __gm__ uint8_t *end = (__gm__ uint8_t *)(((uint64_t)addr + length + SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE - 1) /
                                            SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE * SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE);
    AscendC::GlobalTensor<uint8_t> global;
    global.SetGlobalBuffer(start);
    for (uint64_t i = 0; i < static_cast<uint64_t>(end - start); i += SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE) {
        __asm__ __volatile__("");
        AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(global[i]);
        __asm__ __volatile__("");
    }
}
#endif

// UDMA operation codes (reference shmem aclshmemi_udma_opcode_t)
enum class SmemShmUdmaOpcode : uint32_t {
    UDMA_OP_SEND = 0,
    UDMA_OP_SEND_WITH_IMM,
    UDMA_OP_SEND_WITH_INV,
    UDMA_OP_WRITE,
    UDMA_OP_WRITE_WITH_IMM,
    UDMA_OP_WRITE_WITH_NOTIFY,
    UDMA_OP_READ,
    UDMA_OP_CAS,
    UDMA_OP_ATOMIC_SWAP,
    UDMA_OP_ATOMIC_STORE,
    UDMA_OP_ATOMIC_LOAD,
    UDMA_OPCODE_FAA = 0xb,
    UDMA_OP_WRITE_WITH_REDUCE = 0x10,
    UDMA_OPCODE_NOP = 0x11
};

enum class SmemShmUdmaDbMode : int32_t { INVALID_DB = -1, HW_DB = 0, SW_DB };

// Remote memory info (token/jetty based, no lkey/rkey)
struct SmemShmUdmaUbmemInfo {
    bool tokenValueValid;        // token_en: whether token is enabled
    uint32_t rmtJettyType : 2;   // remote jetty type
    uint8_t targetHint;          // used in jettygrp scenario
    uint32_t tpn;                // tp_id: transport layer type
    uint32_t tid;                // rmt_jetty_or_seg_id
    uint32_t rmtTokenValue;      // rmt_token_value
    uint64_t len;
    uint64_t addr;               // remote address
    uint64_t eidAddr;            // pointer to remote EID (16 bytes)
    uint32_t pathWeight;
    uint32_t peerPathCount;
};

// Work Queue context
struct SmemShmUdmaWqCtx {
    uint32_t wqn;       // work queue number
    uint64_t bufAddr;   // start address of ring buffer
    uint32_t wqeSize;   // size in bytes of each WQE
    uint32_t depth;     // depth of ring buffer
    uint32_t head;      // work queue head (Producer Index)
    uint32_t tail;      // work queue tail (Consumer Index)
    SmemShmUdmaDbMode dbMode;
    uint64_t dbAddr;    // doorbell address
    uint32_t sl;        // service level
    uint32_t wqeCnt;    // wqe count
    uint64_t amoAddr;   // amo address to store fetch data
};

// Completion Queue context
struct SmemShmUdmaCqCtx {
    uint32_t cqn;       // completion queue number
    uint64_t bufAddr;   // start address of ring buffer
    uint32_t cqeSize;   // size in bytes of each CQE
    uint32_t depth;     // depth of ring buffer
    uint32_t head;      // completion queue head (Producer Index)
    uint32_t tail;      // completion queue tail (Consumer Index)
    SmemShmUdmaDbMode dbMode;
    uint64_t dbAddr;    // doorbell address
    uint32_t ownerSlot;
    uint32_t sharedByPeerPaths;
    uint32_t reserved[2];
};

// Queue and memory tables indexed by [peer][path][lane].
struct SmemShmUdmaQpTable {
    uint64_t sqPtr;
    uint64_t rqPtr;
    uint64_t scqPtr;
    uint64_t rcqPtr;
    uint64_t memPtr;
};

// Top-level UDMA info (placed at qpInfoAddress in device meta)
struct SmemShmAivUdmaInfo {
    uint32_t qpNum; // lanes per path
    uint32_t pathCapacity;
    SmemShmUdmaQpTable table;
    uint32_t activeLanes;
    uint32_t magic;
    uint64_t laneLocks;
};

static_assert(sizeof(SmemShmUdmaWqCtx) == SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE &&
              sizeof(SmemShmUdmaCqCtx) == SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE &&
              sizeof(SmemShmAivUdmaInfo) == SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE, "UDMA queue record layout mismatch");
static_assert(sizeof(SmemShmUdmaUbmemInfo) == 48U, "UDMA memory record layout mismatch");

// SQE context (Send Queue Element) - JFC format
struct SmemShmUdmaSqeCtx {
    /* byte 4 */
    uint32_t sqeBbIdx : 16;
    uint32_t flag : 8;
    uint32_t rsv0 : 3;
    uint32_t nf : 1;
    uint32_t tokenEn : 1;
    uint32_t rmtJettyType : 2;
    uint32_t owner : 1;
    /* byte 8 */
    uint32_t targetHint : 8;
    uint32_t opcode : 8;
    uint32_t rsv1 : 6;
    uint32_t inlineMsgLen : 10;
    /* byte 12 */
    uint32_t tpId : 24;
    uint32_t sgeNum : 8;
    /* byte 16 */
    uint32_t rmtJettyOrSegId : 20;
    uint32_t rsv2 : 12;
    /* byte 20 - 32 */
    uint64_t rmtEidL;
    uint64_t rmtEidH;
    /* byte 36 */
    uint32_t rmtTokenValue;
    /* byte 40 */
    uint32_t udfType : 8;
    uint32_t reduceDataType : 4;
    uint32_t reduceOpcode : 4;
    uint32_t rsv3 : 16;
    /* byte 44 - 48 */
    uint32_t rmtAddrLOrTokenId;
    uint32_t rmtAddrHOrTokenValue;
};

// SGE context (Scatter/Gather Element)
struct SmemShmUdmaSgeCtx {
    uint32_t len;
    uint32_t tokenId;
    uint64_t va;
};

// JFC CQE context (Completion Queue Element)
struct SmemShmUdmaJfcCqeCtx {
    /* DW0 */
    uint32_t sR : 1;
    uint32_t isJetty : 1;
    uint32_t owner : 1;
    uint32_t inlineEn : 1;
    uint32_t opcode : 3;
    uint32_t fd : 1;
    uint32_t rsv : 8;
    uint32_t substatus : 8;
    uint32_t status : 8;
    /* DW1 */
    uint32_t entryIdx : 16;
    uint32_t localNumL : 16;
    /* DW2 */
    uint32_t localNumH : 4;
    uint32_t rmtIdx : 20;
    uint32_t rsv1 : 8;
    /* DW3 */
    uint32_t tpn : 24;
    uint32_t rsv2 : 8;
    /* DW4 */
    uint32_t byteCnt;
    /* DW5 ~ DW6 */
    uint32_t userDataL;
    uint32_t userDataH;
    /* DW7 ~ DW10 */
    uint32_t rmtEid[4];
    /* DW11 ~ DW12 */
    uint32_t dataL;
    uint32_t dataH;
    /* DW13 ~ DW15 */
    uint32_t inlineData[3];
};

// ============================================================================
// Device-side inline functions (direct path only)
// ============================================================================

// Fetch the UDMA info pointer from device meta for the given shmemId.
SMEM_SHM_INLINE_AICORE __gm__ SmemShmAivUdmaInfo *smem_shm_udma_qp_info_fetch(uint32_t shmemId)
{
    auto *info = reinterpret_cast<__gm__ SmemShmAivUdmaInfo *>(smem_shm_get_qp_info_address(shmemId));
    return info != nullptr && info->magic == SMEM_SHM_UDMA_INFO_MAGIC ? info : nullptr;
}

SMEM_SHM_INLINE_AICORE uint64_t smem_shm_udma_slot(
    __gm__ const SmemShmAivUdmaInfo *info, uint32_t pe, uint32_t lane, uint32_t path)
{
    return (static_cast<uint64_t>(pe) * info->pathCapacity + path) * info->qpNum + lane;
}

SMEM_SHM_INLINE_AICORE __gm__ SmemShmUdmaWqCtx *smem_shm_udma_get_qp_ctx(
    __gm__ SmemShmAivUdmaInfo *info, uint32_t pe, uint32_t lane, uint32_t path = 0)
{
    const uint64_t slot = smem_shm_udma_slot(info, pe, lane, path);
    return reinterpret_cast<__gm__ SmemShmUdmaWqCtx *>(info->table.sqPtr) + slot;
}

SMEM_SHM_INLINE_AICORE __gm__ SmemShmUdmaCqCtx *smem_shm_udma_get_cq_ctx(
    __gm__ SmemShmAivUdmaInfo *info, uint32_t pe, uint32_t lane, uint32_t path = 0)
{
    const uint64_t slot = smem_shm_udma_slot(info, pe, lane, path);
    auto *cqs = reinterpret_cast<__gm__ SmemShmUdmaCqCtx *>(info->table.scqPtr);
    return cqs + cqs[slot].ownerSlot;
}

SMEM_SHM_INLINE_AICORE bool smem_shm_udma_has_shared_path_cq(
    __gm__ SmemShmAivUdmaInfo *info, uint32_t pe, uint32_t lane, uint32_t path)
{
    const uint64_t slot = smem_shm_udma_slot(info, pe, lane, path);
    return reinterpret_cast<__gm__ SmemShmUdmaCqCtx *>(info->table.scqPtr)[slot].sharedByPeerPaths != 0;
}

SMEM_SHM_INLINE_AICORE __gm__ SmemShmUdmaUbmemInfo *smem_shm_udma_get_mem_info(
    __gm__ SmemShmAivUdmaInfo *info, uint32_t pe, uint32_t lane, uint32_t path = 0)
{
    const uint64_t slot = smem_shm_udma_slot(info, pe, lane, path);
    return reinterpret_cast<__gm__ SmemShmUdmaUbmemInfo *>(info->table.memPtr) + slot;
}

// Get the SQE context pointer at the given head index.
SMEM_SHM_INLINE_AICORE __gm__ SmemShmUdmaSqeCtx *smem_shm_udma_get_sqe_ctx(
    __gm__ SmemShmUdmaWqCtx *qpCtxEntry, uint32_t curHead, uint32_t wqeSize)
{
    auto sqBaseAddr = qpCtxEntry->bufAddr;
    __gm__ uint8_t *wqeAddr = (__gm__ uint8_t *)(sqBaseAddr + wqeSize * (curHead % SMEM_SHM_UDMA_SQ_BASKBLK_CNT));
    return (__gm__ SmemShmUdmaSqeCtx *)wqeAddr;
}

// Ring the SQ doorbell and update head.
SMEM_SHM_INLINE_AICORE void smem_shm_udma_post_send_update_info(
    uint32_t curHead, __gm__ SmemShmUdmaWqCtx *qpCtxEntry)
{
    __gm__ uint32_t *doorBellAddr = (__gm__ uint32_t *)qpCtxEntry->dbAddr;
    st_dev(curHead, doorBellAddr, 0);
    qpCtxEntry->head = curHead;
}

// target is a per-SQ completion count. A physical CQ shared by SQs retains a separate cursor.
SMEM_SHM_INLINE_AICORE uint32_t smem_shm_udma_poll_cq(
    uint32_t pe, uint32_t qpIdx, uint32_t target, __gm__ SmemShmAivUdmaInfo *info, uint32_t path = 0)
{
    auto *sq = smem_shm_udma_get_qp_ctx(info, pe, qpIdx, path);
    auto *cq = smem_shm_udma_get_cq_ctx(info, pe, qpIdx, path);
    const uint32_t pending = target - sq->tail;
    const uint32_t start = cq->tail;
    uint32_t completed = 0;
    uint32_t status = 0;
    while (completed < pending) {
        const uint32_t tail = start + completed;
        auto *entry = reinterpret_cast<__gm__ SmemShmUdmaJfcCqeCtx *>(
            cq->bufAddr + cq->cqeSize * (tail & (SMEM_SHM_UDMA_CQ_DEPTH_DEFAULT - 1U)));
        const bool owner = (tail / SMEM_SHM_UDMA_CQ_DEPTH_DEFAULT) & 1U;
        uint32_t retries = 0;
        do {
            dcci_cachelines(reinterpret_cast<__gm__ uint8_t *>(entry), sizeof(*entry));
            if ((owner ^ entry->owner) != 0) {
                break;
            }
        } while (++retries < SMEM_SHM_UDMA_MAX_RETRY_TIMES);
        if (retries == SMEM_SHM_UDMA_MAX_RETRY_TIMES) {
            status = 0xFFU;
            break;
        }
        ++completed;
        status = (static_cast<uint32_t>(entry->status) << 8U) | entry->substatus;
        if (status != 0) {
            break;
        }
    }
    if (completed != 0) {
        cq->tail = start + completed;
        sq->tail += completed;
        auto *doorbell = reinterpret_cast<__gm__ uint32_t *>(cq->dbAddr);
        st_dev((start + completed) & 0xFFFFFFU, doorbell, 0);
    }
    return status;
}

SMEM_SHM_INLINE_AICORE void smem_shm_udma_poll_cq_when_sq_overflow(
    __gm__ SmemShmUdmaWqCtx *sq, uint32_t pe, uint32_t qpIdx, __gm__ SmemShmAivUdmaInfo *info, uint32_t path)
{
    if (sq->wqeCnt - sq->tail >= SMEM_SHM_UDMA_SQ_BASKBLK_CNT - SMEM_SHM_UDMA_POLL_CQ_THRESHOLD) {
        const auto status =
            smem_shm_udma_poll_cq(pe, qpIdx, sq->tail + SMEM_SHM_UDMA_NUM_CQE_PER_POLL_CQ, info, path);
        if (status != 0) {
            AscendC::printf("[ERROR] UDMA SQ reclaim failed, peer=%u lane=%u path=%u status=%u\n",
                            pe, qpIdx, path, status);
            trap();
        }
    }
}

// Fill the SQE context fields (PIPE_S direct-to-HBM path).
SMEM_SHM_INLINE_AICORE void smem_shm_udma_fill_sqe_ctx(
    __gm__ SmemShmUdmaSqeCtx *sqeCtx, __gm__ uint8_t *remoteAddr,
    __gm__ SmemShmUdmaUbmemInfo *remoteMemInfo, uint32_t curHead)
{
    sqeCtx->sqeBbIdx = curHead & 0xFFFFU;
    sqeCtx->opcode = static_cast<uint32_t>(SmemShmUdmaOpcode::UDMA_OP_WRITE);
    // Last 2 bits = 00 (NO, no ordering) for higher throughput.
    sqeCtx->flag = 0b00100000;
    sqeCtx->nf = 0;  // no fence: the consumer waits for the CQE of every posted WQE
    sqeCtx->tokenEn = remoteMemInfo->tokenValueValid;
    sqeCtx->rmtJettyType = remoteMemInfo->rmtJettyType;
    // Owner bit marks a SQ slot as valid and flips once per ring wrap. Comparing curHead's *low* bits against the
    // ring size marked every slot except the first as stale, so only the first WQE of each queue ever ran.
    sqeCtx->owner = (((curHead / SMEM_SHM_UDMA_SQ_BASKBLK_CNT) & 1U) == 0U) ? 1U : 0U;
    sqeCtx->targetHint = remoteMemInfo->targetHint;
    sqeCtx->inlineMsgLen = 0;
    sqeCtx->tpId = remoteMemInfo->tpn;
    sqeCtx->sgeNum = 1;
    sqeCtx->rmtJettyOrSegId = remoteMemInfo->tid;
    sqeCtx->rmtTokenValue = remoteMemInfo->rmtTokenValue;
    uint64_t remoteAddrValue = reinterpret_cast<uint64_t>(remoteAddr);
    sqeCtx->rmtAddrLOrTokenId = remoteAddrValue & 0xFFFFFFFF;
    sqeCtx->rmtAddrHOrTokenValue = (remoteAddrValue >> 32) & 0xFFFFFFFF;
    __gm__ uint64_t *rmtEid = (__gm__ uint64_t *)(remoteMemInfo->eidAddr);
    sqeCtx->rmtEidL = rmtEid[0];
    sqeCtx->rmtEidH = rmtEid[1];
}

// Fill the SGE context fields for WRITE/READ.
SMEM_SHM_INLINE_AICORE void smem_shm_udma_fill_sge_ctx(
    __gm__ SmemShmUdmaSgeCtx *sgeCtx, uint64_t messageLen, __gm__ uint8_t *localAddr)
{
    sgeCtx->len = static_cast<uint32_t>(messageLen);
    sgeCtx->tokenId = 0;  // local token stays disabled; the remote token rides in the SQE
    sgeCtx->va = reinterpret_cast<uint64_t>(localAddr);
}

// Core post_send: build WQE (SQE + SGE), flush cache, ring doorbell.
// Template on OP_CODE to support WRITE and READ via the same path.
template <SmemShmUdmaOpcode OP_CODE>
SMEM_SHM_INLINE_AICORE void smem_shm_udma_post_send(
    uint32_t shmemId, __gm__ uint8_t *remoteAddr, __gm__ uint8_t *localAddr, uint32_t pe, uint32_t qpIdx,
    uint64_t messageLen, uint32_t path)
{
    __gm__ SmemShmAivUdmaInfo *udmaInfo = smem_shm_udma_qp_info_fetch(shmemId);
    if (udmaInfo == nullptr || pe >= smem_shm_get_global_rank_size(shmemId) ||
        qpIdx >= udmaInfo->activeLanes || path >= udmaInfo->pathCapacity ||
        smem_shm_udma_get_mem_info(udmaInfo, pe, qpIdx, path)->pathWeight == 0) {
        AscendC::printf("[ERROR] UDMA queue unavailable, shmemId=%u peer=%u lane=%u path=%u\n",
                        shmemId, pe, qpIdx, path);
        trap();
        return;
    }
    __gm__ SmemShmUdmaWqCtx *qpCtxEntry = smem_shm_udma_get_qp_ctx(udmaInfo, pe, qpIdx, path);
    auto wqeSize = qpCtxEntry->wqeSize;
    uint32_t curHead = qpCtxEntry->head;
    uint32_t wqeCnt = qpCtxEntry->wqeCnt;
    smem_shm_udma_poll_cq_when_sq_overflow(qpCtxEntry, pe, qpIdx, udmaInfo, path);

    auto *remoteMemInfo = smem_shm_udma_get_mem_info(udmaInfo, pe, qpIdx, path);

    __gm__ SmemShmUdmaSqeCtx *sqeCtx = smem_shm_udma_get_sqe_ctx(qpCtxEntry, curHead, wqeSize);
    smem_shm_udma_fill_sqe_ctx(sqeCtx, remoteAddr, remoteMemInfo, curHead);
    if constexpr (OP_CODE == SmemShmUdmaOpcode::UDMA_OP_WRITE) {
        sqeCtx->opcode = static_cast<uint32_t>(SmemShmUdmaOpcode::UDMA_OP_WRITE);
    } else if constexpr (OP_CODE == SmemShmUdmaOpcode::UDMA_OP_READ) {
        sqeCtx->opcode = static_cast<uint32_t>(SmemShmUdmaOpcode::UDMA_OP_READ);
    }

    __gm__ SmemShmUdmaSgeCtx *sgeCtx = (__gm__ SmemShmUdmaSgeCtx *)((__gm__ uint8_t *)sqeCtx + sizeof(SmemShmUdmaSqeCtx));
    smem_shm_udma_fill_sge_ctx(sgeCtx, messageLen, localAddr);

    // WQE & SGE cache flush (1 BB for WRITE/READ)
    dcci_cachelines((__gm__ uint8_t *)sqeCtx, wqeSize);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
    curHead += 1; // UDMA_OP_WRITE/READ uses 1 BB
    smem_shm_udma_post_send_update_info(curHead, qpCtxEntry);
    qpCtxEntry->wqeCnt = wqeCnt + 1;
}

// Asynchronous UDMA Write (direct path).
template <typename T>
SMEM_SHM_INLINE_AICORE void smem_shm_udma_write(
    uint32_t shmemId, __gm__ T *destAddr, __gm__ T *srcAddr, uint32_t pe, uint32_t qpIdx, uint64_t messageLen,
    uint32_t path = 0)
{
    smem_shm_udma_post_send<SmemShmUdmaOpcode::UDMA_OP_WRITE>(
        shmemId, reinterpret_cast<__gm__ uint8_t *>(destAddr), reinterpret_cast<__gm__ uint8_t *>(srcAddr), pe, qpIdx,
        messageLen, path);
}

// Asynchronous UDMA Read (direct path).
// For READ: remoteAddr = src (remote), localAddr = dst (local).
template <typename T>
SMEM_SHM_INLINE_AICORE void smem_shm_udma_read(
    uint32_t shmemId, __gm__ T *destAddr, __gm__ T *srcAddr, uint32_t srcPe, uint32_t qpIdx, uint64_t messageLen,
    uint32_t path = 0)
{
    smem_shm_udma_post_send<SmemShmUdmaOpcode::UDMA_OP_READ>(
        shmemId, reinterpret_cast<__gm__ uint8_t *>(srcAddr), reinterpret_cast<__gm__ uint8_t *>(destAddr), srcPe, qpIdx,
        messageLen, path);
}

// Wait for completion on a single peer lane. The caller owns this lane and its physical CQ.
SMEM_SHM_INLINE_AICORE uint32_t smem_shm_udma_wait(
    __gm__ SmemShmAivUdmaInfo *info, uint32_t pe, uint32_t qpIdx, uint32_t path = 0)
{
    const auto *sq = smem_shm_udma_get_qp_ctx(info, pe, qpIdx, path);
    return smem_shm_udma_poll_cq(pe, qpIdx, sq->wqeCnt, info, path);
}

// Compatibility entry point for callers using QP 0.
SMEM_SHM_INLINE_AICORE void smem_shm_udma_quiet(uint32_t shmemId, int32_t pe)
{
    auto *info = smem_shm_udma_qp_info_fetch(shmemId);
    if (info == nullptr || pe < 0 || static_cast<uint32_t>(pe) >= smem_shm_get_global_rank_size(shmemId)) {
        AscendC::printf("[ERROR] UDMA quiet has no queue, shmemId=%u peer=%d\n", shmemId, pe);
        trap();
        return;
    }
    const auto status = smem_shm_udma_wait(info, static_cast<uint32_t>(pe), 0U);
    if (status != 0) {
        AscendC::printf("[ERROR] UDMA quiet failed, shmemId=%u peer=%d status=%u\n", shmemId, pe, status);
        trap();
    }
}

#endif // __MEMFABRIC_SMEM_AI_CORE_BASE_UDMA_H__
