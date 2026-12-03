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
constexpr uint32_t SMEM_SHM_UDMA_SQ_DEPTH_DEFAULT = 8192U;
constexpr uint32_t SMEM_SHM_UDMA_MAX_SQE_BB_NUM = 4U;
constexpr uint32_t SMEM_SHM_UDMA_SQ_BASKBLK_CNT = SMEM_SHM_UDMA_SQ_DEPTH_DEFAULT * SMEM_SHM_UDMA_MAX_SQE_BB_NUM;
constexpr uint32_t SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE = 64U;
constexpr uint32_t SMEM_SHM_UDMA_NUM_CQE_PER_POLL_CQ = 100U;
constexpr uint32_t SMEM_SHM_UDMA_MAX_RETRY_TIMES = 1000000U;
constexpr uint32_t SMEM_SHM_UDMA_POLL_CQ_THRESHOLD = 10U;
constexpr uint32_t SMEM_SHM_UDMA_EID_RAW_SIZE = 16U;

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
    for (uint64_t i = 0; i <= static_cast<uint64_t>(end - start); i += SMEM_SHM_UDMA_DATA_CACHE_LINE_SIZE) {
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
    uint32_t len;
    uint64_t addr;               // remote address
    uint64_t eidAddr;            // pointer to remote EID (16 bytes)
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
};

// Queue/memory-region base-address table (direct path: slot == pe)
struct SmemShmUdmaQpTable {
    uint64_t sqPtr;  // send queue context array,        [rankCount][qpNum]
    uint64_t rqPtr;  // receive queue context array,     [rankCount][qpNum]
    uint64_t scqPtr; // send completion queue ctx array, [rankCount][qpNum]
    uint64_t rcqPtr; // recv completion queue ctx array, [rankCount][qpNum]
    uint64_t memPtr; // memory region info array,        [rankCount]
};

// Top-level UDMA info (placed at qpInfoAddress in device meta)
struct SmemShmAivUdmaInfo {
    uint32_t qpNum; // number of QP per connection
    SmemShmUdmaQpTable table; // direct path table (slot == pe)
};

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
    return (__gm__ SmemShmAivUdmaInfo *)(smem_shm_get_qp_info_address(shmemId));
}

// Get the WQ context entry for a given (pe, qpIdx) slot.
SMEM_SHM_INLINE_AICORE __gm__ SmemShmUdmaWqCtx *smem_shm_udma_get_qp_ctx(
    __gm__ SmemShmAivUdmaInfo *udmaInfo, uint32_t pe, uint32_t qpIdx)
{
    uint32_t qpNum = udmaInfo->qpNum;
    return (__gm__ SmemShmUdmaWqCtx *)(udmaInfo->table.sqPtr +
                                       (pe * qpNum + qpIdx) * sizeof(SmemShmUdmaWqCtx));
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

SMEM_SHM_INLINE_AICORE __gm__ SmemShmUdmaCqCtx *smem_shm_udma_get_cq_ctx(
    __gm__ SmemShmAivUdmaInfo *udmaInfo, uint32_t pe, uint32_t qpIdx)
{
    return reinterpret_cast<__gm__ SmemShmUdmaCqCtx *>(udmaInfo->table.scqPtr) + pe * udmaInfo->qpNum + qpIdx;
}

SMEM_SHM_INLINE_AICORE uint32_t smem_shm_udma_pending_limit(uint32_t cqDepth, uint32_t sqDepth)
{
    if (cqDepth < 2U || sqDepth <= SMEM_SHM_UDMA_POLL_CQ_THRESHOLD) {
        return 0;
    }
    const uint32_t sqLimit = sqDepth - SMEM_SHM_UDMA_POLL_CQ_THRESHOLD;
    const uint32_t cqLimit = cqDepth - 1U;
    return sqLimit < cqLimit ? sqLimit : cqLimit;
}

// Poll CQ for completed WQEs up to the given index. Returns 0 on success, non-zero on error.
SMEM_SHM_INLINE_AICORE uint32_t smem_shm_udma_poll_cq(
    uint32_t pe, uint32_t qpIdx, uint32_t idx, __gm__ SmemShmAivUdmaInfo *udmaInfo)
{
    auto *cqCtxEntry = smem_shm_udma_get_cq_ctx(udmaInfo, pe, qpIdx);
    if (cqCtxEntry->tail == idx) {
        return 0;
    }
    auto cqBaseAddr = cqCtxEntry->bufAddr;
    auto cqeSize = cqCtxEntry->cqeSize;
    const uint32_t depth = cqCtxEntry->depth;
    if (depth < 2U) {
        return 0xFF;
    }
    uint32_t curTail = cqCtxEntry->tail;
    while (curTail != idx) {
        __gm__ SmemShmUdmaJfcCqeCtx *cqeAddr = (__gm__ SmemShmUdmaJfcCqeCtx *)(
            cqBaseAddr + static_cast<uint64_t>(cqeSize) * (curTail & (depth - 1U)));
        bool validOwner = (curTail / depth) & 1U;
        uint32_t times = 0;
        while ((validOwner ^ cqeAddr->owner) == 0 && times < SMEM_SHM_UDMA_MAX_RETRY_TIMES) {
            dcci_cachelines((__gm__ uint8_t *)cqeAddr, sizeof(SmemShmUdmaJfcCqeCtx));
            times++;
        }
        if (times >= SMEM_SHM_UDMA_MAX_RETRY_TIMES) {
            return 0xFF;
        }
        uint8_t status = cqeAddr->status & 0xFF;
        uint8_t subStatus = cqeAddr->substatus & 0xFF;
        constexpr uint8_t STATUS_SHIFT = 8;
        if (status != 0 || subStatus != 0) {
            return (status << STATUS_SHIFT) | subStatus;
        }
        curTail++;
    }
    cqCtxEntry->tail = curTail;
    // Ring CQ doorbell
    __gm__ uint32_t *dbAddr = (__gm__ uint32_t *)cqCtxEntry->dbAddr;
    st_dev((uint32_t)(curTail & 0xFFFFFF), dbAddr, 0);
    // Update WQ tail
    __gm__ SmemShmUdmaWqCtx *wqCtxEntry =
        smem_shm_udma_get_qp_ctx(udmaInfo, pe, qpIdx);
    wqCtxEntry->tail = curTail;
    return 0;
}

// Reclaim completions before either ring can fill.
SMEM_SHM_INLINE_AICORE void smem_shm_udma_reclaim_queue_space(
    __gm__ SmemShmUdmaWqCtx *qpCtxEntry, uint32_t wqeCnt, uint32_t pe, uint32_t qpIdx,
    __gm__ SmemShmAivUdmaInfo *udmaInfo)
{
    const uint32_t depth = smem_shm_udma_get_cq_ctx(udmaInfo, pe, qpIdx)->depth;
    const uint32_t tail = qpCtxEntry->tail;
    const uint32_t pending = wqeCnt - tail;
    const uint32_t limit = smem_shm_udma_pending_limit(depth, qpCtxEntry->depth);
    if (limit == 0U) {
        AscendC::printf("[ERROR] Invalid UDMA ring capacity, peer=%u qp=%u sqDepth=%u cqDepth=%u\n",
                        pe, qpIdx, qpCtxEntry->depth, depth);
        trap();
    }
    if (pending >= limit) {
        const uint32_t reclaim = pending < SMEM_SHM_UDMA_NUM_CQE_PER_POLL_CQ ?
                                 pending : SMEM_SHM_UDMA_NUM_CQE_PER_POLL_CQ;
        const uint32_t status = smem_shm_udma_poll_cq(pe, qpIdx, tail + reclaim, udmaInfo);
        if (status != 0U) {
            AscendC::printf("[ERROR] UDMA CQ reclaim failed, peer=%u qp=%u depth=%u status=%u\n",
                            pe, qpIdx, depth, status);
            trap();
        }
    }
}

// Fill the SQE context fields (PIPE_S direct-to-HBM path).
SMEM_SHM_INLINE_AICORE void smem_shm_udma_fill_sqe_ctx(
    __gm__ SmemShmUdmaSqeCtx *sqeCtx, __gm__ uint8_t *remoteAddr,
    __gm__ SmemShmUdmaUbmemInfo *remoteMemInfo, uint32_t curHead)
{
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
    uint64_t messageLen)
{
    __gm__ SmemShmAivUdmaInfo *udmaInfo = smem_shm_udma_qp_info_fetch(shmemId);
    __gm__ SmemShmUdmaWqCtx *qpCtxEntry = smem_shm_udma_get_qp_ctx(udmaInfo, pe, qpIdx);
    auto wqeSize = qpCtxEntry->wqeSize;
    uint32_t curHead = qpCtxEntry->head;
    uint32_t wqeCnt = qpCtxEntry->wqeCnt;
    smem_shm_udma_reclaim_queue_space(qpCtxEntry, wqeCnt, pe, qpIdx, udmaInfo);

    __gm__ SmemShmUdmaUbmemInfo *remoteMemInfo =
        (__gm__ SmemShmUdmaUbmemInfo *)(udmaInfo->table.memPtr + sizeof(SmemShmUdmaUbmemInfo) * pe);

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
    curHead += 1; // UDMA_OP_WRITE/READ uses 1 BB
    smem_shm_udma_post_send_update_info(curHead, qpCtxEntry);
    qpCtxEntry->wqeCnt = wqeCnt + 1;
}

// Asynchronous UDMA Write (direct path).
template <typename T>
SMEM_SHM_INLINE_AICORE void smem_shm_udma_write(
    uint32_t shmemId, __gm__ T *destAddr, __gm__ T *srcAddr, uint32_t pe, uint32_t qpIdx, uint64_t messageLen)
{
    smem_shm_udma_post_send<SmemShmUdmaOpcode::UDMA_OP_WRITE>(
        shmemId, reinterpret_cast<__gm__ uint8_t *>(destAddr), reinterpret_cast<__gm__ uint8_t *>(srcAddr), pe, qpIdx,
        messageLen);
}

// Asynchronous UDMA Read (direct path).
// For READ: remoteAddr = src (remote), localAddr = dst (local).
template <typename T>
SMEM_SHM_INLINE_AICORE void smem_shm_udma_read(
    uint32_t shmemId, __gm__ T *destAddr, __gm__ T *srcAddr, uint32_t srcPe, uint32_t qpIdx, uint64_t messageLen)
{
    smem_shm_udma_post_send<SmemShmUdmaOpcode::UDMA_OP_READ>(
        shmemId, reinterpret_cast<__gm__ uint8_t *>(srcAddr), reinterpret_cast<__gm__ uint8_t *>(destAddr), srcPe, qpIdx,
        messageLen);
}

// UDMA Quiet: drain all outstanding WQEs for the given pe by polling CQ.
SMEM_SHM_INLINE_AICORE void smem_shm_udma_quiet(uint32_t shmemId, int32_t pe)
{
    __gm__ SmemShmAivUdmaInfo *udmaInfo = smem_shm_udma_qp_info_fetch(shmemId);
    uint32_t actualPe = static_cast<uint32_t>(pe);
    __gm__ SmemShmUdmaWqCtx *qpCtxEntry = smem_shm_udma_get_qp_ctx(udmaInfo, actualPe, 0);
    uint32_t wqeCnt = qpCtxEntry->wqeCnt;
    (void)smem_shm_udma_poll_cq(actualPe, 0, wqeCnt, udmaInfo);
}

#endif // __MEMFABRIC_SMEM_AI_CORE_BASE_UDMA_H__
