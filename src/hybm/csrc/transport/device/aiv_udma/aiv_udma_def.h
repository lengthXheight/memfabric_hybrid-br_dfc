/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
*/

#ifndef MF_HYBRID_AIV_UDMA_DEF_H
#define MF_HYBRID_AIV_UDMA_DEF_H

#include <cstddef>
#include <cstdint>

namespace ock {
namespace mf {
namespace transport {
namespace device {

// ============================================================================
// Host-side UDMA definitions. These structures are filled by the host-side
// AivUdmaTransportManager and copied to device memory. The field order and
// types MUST stay byte-for-byte identical to the device-side definitions in
// src/smem/include/device/smem_shm_aicore_base_udma.h
// ============================================================================

// UDMA queue depth constants (must match device-side and HCOMM channel creation)
constexpr uint32_t UDMA_CQ_DEPTH_DEFAULT = 32768U;
constexpr uint32_t UDMA_SQ_DEPTH_DEFAULT = 8192U;
constexpr uint32_t UDMA_MAX_SQE_BB_NUM = 4U;
constexpr uint32_t UDMA_SQ_BASKBLK_CNT = UDMA_SQ_DEPTH_DEFAULT * UDMA_MAX_SQE_BB_NUM;
constexpr uint32_t URMA_EID_RAW_SIZE = 16U;
constexpr uint32_t UDMA_CACHE_LINE_BYTES = 64U;
constexpr uint32_t UDMA_INFO_MAGIC = 0x55444D42U;

// Doorbell mode (token/jetty based URMA uses SW_DB)
enum class UdmaDbMode : int32_t { INVALID_DB = -1, HW_DB = 0, SW_DB };

// Remote memory info (token/jetty based, no lkey/rkey).
// Filled from RegedBufferEntity read back from HCOMM channel.
struct UdmaUbmemInfo {
    bool tokenValueValid;        // token_en: whether token is enabled
    uint32_t rmtJettyType : 2;   // remote jetty type
    uint8_t targetHint;          // used in jettygrp scenario
    uint32_t tpn;                // tp_id: transport layer type
    uint32_t tid;                // rmt_jetty_or_seg_id
    uint32_t rmtTokenValue;      // rmt_token_value
    uint64_t len;
    uint64_t addr;               // remote address
    uint64_t eidAddr;            // pointer to remote EID (16 bytes) in device memory
    uint32_t pathWeight;
    uint32_t peerPathCount;
};

// Work Queue context for one peer, path and lane.
struct UdmaWqCtx {
    uint32_t wqn;       // work queue number (jfsID)
    uint64_t bufAddr;   // start address of ring buffer (sqVa)
    uint32_t wqeSize;   // size in bytes of each WQE
    uint32_t depth;     // depth of ring buffer
    uint32_t head;      // work queue head (Producer Index)
    uint32_t tail;      // work queue tail (Consumer Index)
    UdmaDbMode dbMode;
    uint64_t dbAddr;    // doorbell address (dbVa)
    uint32_t sl;        // service level
    uint32_t wqeCnt;    // wqe count
    uint64_t amoAddr;   // amo address to store fetch data
};

// Completion Queue context for one peer, path and lane.
struct UdmaCqCtx {
    uint32_t cqn;       // completion queue number (jfcID)
    uint64_t bufAddr;   // start address of ring buffer (scqVa)
    uint32_t cqeSize;   // size in bytes of each CQE
    uint32_t depth;     // depth of ring buffer
    uint32_t head;      // completion queue head (Producer Index)
    uint32_t tail;      // completion queue tail (Consumer Index)
    UdmaDbMode dbMode;
    uint64_t dbAddr;    // doorbell address (dbVa)
    uint32_t ownerSlot; // the cursor of a shared physical CQ lives in this slot
    uint32_t sharedByPeerPaths;
    uint32_t reserved[2];
};

// Queue and memory tables indexed by [peer][path][lane].
struct UdmaQpTable {
    uint64_t sqPtr;
    uint64_t rqPtr;
    uint64_t scqPtr;
    uint64_t rcqPtr;
    uint64_t memPtr;
};

// Top-level UDMA info (placed at qpInfoAddress in device meta).
struct AivUdmaInfo {
    uint32_t qpNum; // lanes per path
    uint32_t pathCapacity;
    UdmaQpTable table;
    uint32_t activeLanes;
    uint32_t magic;
    uint64_t laneLocks;
};

// Compile-time layout checks to catch drift between host and device. The offsets are spelled out because the natural
// padding (bool byte, the uint32_t bitfield packed into that same storage unit, then 8-byte members) is what both
// mirrors actually get; a hand-summed field-size total ignores it and can never match.
static_assert(sizeof(UdmaUbmemInfo) == 48U, "UdmaUbmemInfo size mismatch");
static_assert(offsetof(UdmaUbmemInfo, addr) == 24U && offsetof(UdmaUbmemInfo, eidAddr) == 32U,
              "UdmaUbmemInfo field offset mismatch");
static_assert(sizeof(UdmaWqCtx) == UDMA_CACHE_LINE_BYTES && sizeof(UdmaCqCtx) == UDMA_CACHE_LINE_BYTES &&
              sizeof(AivUdmaInfo) == UDMA_CACHE_LINE_BYTES, "UDMA queue records must occupy separate cache lines");

} // namespace device
} // namespace transport
} // namespace mf
} // namespace ock

#endif // MF_HYBRID_AIV_UDMA_DEF_H
