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
constexpr uint32_t UDMA_CQ_DOORBELL_BITS = 24U;
constexpr bool IsValidUdmaCqDepth(uint32_t depth)
{
    // The power-of-two ring keeps the software cursor and owner phase valid at uint32_t wrap.
    return depth >= 2U && depth <= (1U << UDMA_CQ_DOORBELL_BITS) && (depth & (depth - 1U)) == 0;
}
constexpr uint32_t UDMA_SQ_DEPTH_DEFAULT = 8192U;
constexpr uint32_t UDMA_MAX_SQE_BB_NUM = 4U;
constexpr uint32_t UDMA_SQ_BASKBLK_CNT = UDMA_SQ_DEPTH_DEFAULT * UDMA_MAX_SQE_BB_NUM;
constexpr uint32_t URMA_EID_RAW_SIZE = 16U;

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
    uint32_t len;
    uint64_t addr;               // remote address
    uint64_t eidAddr;            // pointer to remote EID (16 bytes) in device memory
};

// Work Queue context (one per peer per QP)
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

// Completion Queue context (one per peer per QP)
struct UdmaCqCtx {
    uint32_t cqn;       // completion queue number (jfcID)
    uint64_t bufAddr;   // start address of ring buffer (scqVa)
    uint32_t cqeSize;   // size in bytes of each CQE
    uint32_t depth;     // depth of ring buffer
    uint32_t head;      // completion queue head (Producer Index)
    uint32_t tail;      // completion queue tail (Consumer Index)
    UdmaDbMode dbMode;
    uint64_t dbAddr;    // doorbell address (dbVa)
};

// Queue / memory-region base-address table (direct path: slot == pe)
struct UdmaQpTable {
    uint64_t sqPtr;  // send queue context array,        [rankCount][qpNum]
    uint64_t rqPtr;  // receive queue context array,     [rankCount][qpNum]
    uint64_t scqPtr; // send completion queue ctx array, [rankCount][qpNum]
    uint64_t rcqPtr; // recv completion queue ctx array, [rankCount][qpNum]
    uint64_t memPtr; // memory region info array,        [rankCount]
};

// Top-level UDMA info (placed at qpInfoAddress in device meta).
// Direct path only: slot == pe, slot_count == rankCount.
struct AivUdmaInfo {
    uint32_t qpNum; // number of QP per connection
    UdmaQpTable table;
};

// Compile-time layout checks to catch drift between host and device. The offsets are spelled out because the natural
// padding (bool byte, the uint32_t bitfield packed into that same storage unit, then 8-byte members) is what both
// mirrors actually get; a hand-summed field-size total ignores it and can never match.
static_assert(sizeof(UdmaUbmemInfo) == 40U, "UdmaUbmemInfo size mismatch");
static_assert(offsetof(UdmaUbmemInfo, addr) == 24U && offsetof(UdmaUbmemInfo, eidAddr) == 32U,
              "UdmaUbmemInfo field offset mismatch");

} // namespace device
} // namespace transport
} // namespace mf
} // namespace ock

#endif // MF_HYBRID_AIV_UDMA_DEF_H
