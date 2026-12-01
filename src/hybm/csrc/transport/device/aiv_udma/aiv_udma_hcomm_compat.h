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

#ifndef MF_HYBRID_AIV_UDMA_HCOMM_COMPAT_H
#define MF_HYBRID_AIV_UDMA_HCOMM_COMPAT_H

#include <cstdint>
#include <cstring>

#include "dl_hcomm_api.h"

namespace ock {
namespace mf {
namespace transport {
namespace device {

// ============================================================================
// HCOMM channel context structures (read back from device memory after
// HcommChannelCreate). These mirror the layout produced by the HCOMM library
// and MUST stay byte-for-byte identical to the CANN HCOM resource definitions.
// Reference: shmem_7508/src/host/utils/under_api/dl_hcomm_def.h
// ============================================================================

enum ProtectionType {
    PROTECTION_TYPE_RESERVED = -1,
    PROTECTION_TYPE_ROCE = 0,
    PROTECTION_TYPE_UB = 1,
};

enum RegedBufferType {
    REGED_BUFFER_TYPE_RESERVED = -1,
    REGED_BUFFER_TYPE_IPC = 0,
    REGED_BUFFER_TYPE_RMA = 1,
};

enum RegedNotifyType {
    REGED_NOTIFY_TYPE_RESERVED = -1,
    REGED_NOTIFY_TYPE_IPC_RT = 0,
    REGED_NOTIFY_TYPE_IPC_MEM = 1,
    REGED_NOTIFY_TYPE_RMA_RT = 2,
    REGED_NOTIFY_TYPE_RMA_MEM = 3,
};

enum SqContextType {
    SQ_CONTEXT_TYPE_RESERVED = -1,
    SQ_CONTEXT_TYPE_UB_JFS = 0,
    SQ_CONTEXT_TYPE_ROCE = 1,
};

enum CqContextType {
    CQ_CONTEXT_TYPE_RESERVED = -1,
    CQ_CONTEXT_TYPE_UB_JFC = 0,
    CQ_CONTEXT_TYPE_ROCE = 1,
};

struct ProtectionInfo {
    ProtectionType type;
    union {
        struct {
            uint32_t lkey;
            uint32_t rkey;
        } roce;
        struct {
            uint32_t tokenId;
            uint32_t tokenValue;
        } ub;
        uint8_t raws[24];
    } memInfo;
};

struct RegedBufferEntity {
    RegedBufferType type;
    union {
        struct {
            uint64_t addr;
            uint64_t size;
        } ipc;
        struct {
            uint64_t addr;
            uint64_t size;
            ProtectionInfo protectionInfo;
        } rma;
        uint8_t raws[56];
    } bufferInfo;
};

struct RegedNotifyEntity {
    RegedNotifyType type;
    union {
        struct {
            uint64_t addr;
            uint32_t size;
            int32_t notifyId;
        } ipcRt;
        struct {
            uint64_t addr;
            uint32_t size;
        } ipcMem;
        struct {
            uint64_t addr;
            uint32_t size;
            int32_t notifyId;
            ProtectionInfo protectionInfo;
        } rmaRt;
        struct {
            uint64_t addr;
            uint32_t size;
            ProtectionInfo protectionInfo;
        } rmaMem;
        uint8_t raws[56];
    } notifyInfo;
};

struct SqContext {
    SqContextType type;
    union {
        struct {
            uint64_t sqVa;
            uint64_t headAddr;
            uint64_t tailAddr;
            uint64_t dbVa;
            uint32_t jfsID;
            uint32_t wqeSize;
            uint32_t sqDepth;
            uint32_t tpID;
            uint8_t remoteEID[16];
        } ubJfs;
        struct {
            uint64_t sqVa;
            uint64_t headAddr;
            uint64_t tailAddr;
            uint64_t dbHwVa;
            uint64_t dbSwVa;
            uint32_t qpn;
            uint32_t wqeSize;
            uint32_t depth;
            uint8_t sl;
            uint8_t mtuShift;
        } roceSq;
        uint8_t raws[120];
    } contextInfo;
};

struct CqContext {
    CqContextType type;
    union {
        struct {
            uint64_t scqVa;
            uint64_t headAddr;
            uint64_t tailAddr;
            uint64_t dbVa;
            uint32_t jfcID;
            uint32_t cqeSize;
            uint32_t cqDepth;
        } ubJfc;
        struct {
            uint64_t cqVa;
            uint64_t headAddr;
            uint64_t tailAddr;
            uint64_t dbHwVa;
            uint64_t dbSwVa;
            uint32_t cqn;
            uint32_t cqeSize;
            uint32_t cqDepth;
        } roceCq;
        uint8_t raws[120];
    } contextInfo;
};

// ChannelEntity is read back from device memory via AclrtMemcpy after
// HcommChannelCreate. Its field layout must match the HCOMM library's
// internal channel representation.
struct ChannelEntity {
    CommAbiHeader abiHeader;
    CommEngine engine;
    CommProtocol protocol;
    uint32_t localNotifyNum;
    uint32_t remoteNotifyNum;
    uint32_t localBufferNum;
    uint32_t remoteBufferNum;
    uint32_t sqNum;
    uint32_t cqNum;
    RegedNotifyEntity *localNotifyAddr;
    RegedNotifyEntity *remoteNotifyAddr;
    RegedBufferEntity *localBufferAddr;
    RegedBufferEntity *remoteBufferAddr;
    SqContext *sqContextAddr;
    CqContext *cqContextAddr;
    uint8_t reserve[160];
};

// HCOMM channel status constants (returned by HcommChannelGetStatus).
constexpr int32_t HCOMM_CHANNEL_STATUS_READY = 0;
constexpr int32_t HCOMM_CHANNEL_STATUS_CONNECTING = 1;
constexpr int32_t HCOMM_CHANNEL_STATUS_FAILED = 2;
constexpr int32_t HCOMM_CHANNEL_STATUS_TIMEOUT = 3;

} // namespace device
} // namespace transport
} // namespace mf
} // namespace ock

#endif // MF_HYBRID_AIV_UDMA_HCOMM_COMPAT_H
