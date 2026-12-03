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

#include "aiv_udma_transport_manager.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <thread>

#include "aiv_udma_sdk_channel.h"
#include "dl_acl_api.h"
#include "dl_rt_api.h"
#include "hybm_logger.h"
#include "urma_topo_helper.h"
#include "urma_topo_manager.h"

namespace ock {
namespace mf {
namespace transport {
namespace device {

namespace {

constexpr uint32_t CHANNEL_POLL_INTERVAL_MS = 10;
constexpr uint32_t CHANNEL_POLL_TIMEOUT_MS = 120000;
constexpr const char HCOMM_MEM_TAG[] = "aiv_udma";

std::string FormatEid(const uint8_t *eid, size_t len)
{
    constexpr char HEX[] = "0123456789abcdef";
    std::string s;
    s.reserve(len * 2U);
    for (size_t i = 0; i < len; ++i) {
        s.push_back(HEX[(eid[i] >> 4U) & 0x0FU]);
        s.push_back(HEX[eid[i] & 0x0FU]);
    }
    return s;
}

Result AllocAndClearDeviceBuf(void *&ptr, uint64_t size, const char *name)
{
    if (ptr != nullptr) {
        return BM_OK;
    }
    auto ret = DlAclApi::AclrtMalloc(&ptr, size, static_cast<uint32_t>(ACL_MEM_MALLOC_HUGE_FIRST));
    if (ret != 0 || ptr == nullptr) {
        BM_LOG_ERROR("AclrtMalloc " << name << " failed, ret: " << ret << ", size: " << size);
        ptr = nullptr;
        return BM_ERROR;
    }
    ret = DlAclApi::AclrtMemset(ptr, size, 0, size);
    if (ret != 0) {
        BM_LOG_ERROR("AclrtMemset " << name << " failed, ret: " << ret << ", size: " << size);
        (void)DlAclApi::AclrtFree(ptr);
        ptr = nullptr;
        return BM_ERROR;
    }
    return BM_OK;
}

// Convert AivUdmaEndpointDesc to HCOMM EndpointDesc for channel creation.
EndpointDesc ToHcommEndpointDesc(const AivUdmaEndpointDesc &desc)
{
    EndpointDesc hcommDesc{};
    (void)EndpointDescInit(&hcommDesc, 1);
    hcommDesc.protocol = COMM_PROTOCOL_UBC_CTP;
    hcommDesc.commAddr.type = COMM_ADDR_TYPE_EID;
    std::memcpy(hcommDesc.commAddr.eid, desc.eid, COMM_ADDR_EID_LEN);
    hcommDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    hcommDesc.loc.device.devPhyId = desc.devPhyId;
    hcommDesc.loc.device.superDevId = desc.superDevId;
    hcommDesc.loc.device.serverIdx = desc.serverIdx;
    hcommDesc.loc.device.superPodIdx = desc.superPodIdx;
    return hcommDesc;
}

} // namespace

AivUdmaTransportManager::~AivUdmaTransportManager()
{
    CloseDevice();
}

Result AivUdmaTransportManager::ResolvePhyDeviceId()
{
    int32_t userId = -1;
    auto ret = DlAclApi::AclrtGetDevice(&userId);
    BM_ASSERT_LOG_AND_RETURN(ret == 0 && userId >= 0,
                             "AclrtGetDevice() return=" << ret << ", deviceId=" << userId,
                             BM_DL_FUNCTION_FAILED);
    userDeviceId_ = static_cast<uint32_t>(userId);

    int32_t phyId = 0;
    ret = DlAclApi::AclrtGetPhyDevIdByLogicDevId(userId, &phyId);
    BM_ASSERT_LOG_AND_RETURN(ret == 0,
                             "AclrtGetPhyDevIdByLogicDevId() return=" << ret << ", userId=" << userId,
                             BM_DL_FUNCTION_FAILED);
    phyDeviceId_ = static_cast<uint32_t>(phyId);

    int64_t infoValue = 0;
    ret = DlAclApi::RtGetDeviceInfo(static_cast<uint32_t>(userId), 0, INFO_TYPE_SDID, &infoValue);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "RtGetDeviceInfo(INFO_TYPE_SDID) return=" << ret, BM_DL_FUNCTION_FAILED);
    sdid_ = static_cast<uint32_t>(infoValue);

    infoValue = 0;
    ret = DlAclApi::RtGetDeviceInfo(static_cast<uint32_t>(userId), 0, INFO_TYPE_SERVER_ID, &infoValue);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "RtGetDeviceInfo(INFO_TYPE_SERVER_ID) return=" << ret, BM_DL_FUNCTION_FAILED);
    serverId_ = static_cast<uint32_t>(infoValue);

    infoValue = 0;
    ret = DlAclApi::RtGetDeviceInfo(static_cast<uint32_t>(userId), 0, INFO_TYPE_SUPER_POD_ID, &infoValue);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "RtGetDeviceInfo(INFO_TYPE_SUPER_POD_ID) return=" << ret, BM_DL_FUNCTION_FAILED);
    superPodId_ = static_cast<uint32_t>(infoValue);

    BM_LOG_INFO("aiv_udma local device: userId=" << userId << ", phyId=" << phyDeviceId_ << ", sdid=" << sdid_
                                                  << ", serverId=" << serverId_ << ", superPodId=" << superPodId_);
    return BM_OK;
}

Result AivUdmaTransportManager::BuildLocalEndpointDesc(AivUdmaEndpointDesc &desc)
{
    desc = {};
    desc.devPhyId = phyDeviceId_;
    desc.superDevId = sdid_;
    desc.serverIdx = serverId_;
    desc.superPodIdx = superPodId_;

    std::array<uint8_t, COMM_ADDR_EID_LEN> eidData{};
    // Same local-EID lookup the device URMA transport uses. The topology only maps UBC_CTP/UB_RTP (see
    // PEER2NET_PROTOCOL_TABLE); UB_MEM is the *channel* protocol, not a topo one, so asking with it fails.
    auto ret = GetPeer2NetEid(COMM_PROTOCOL_UBC_CTP, eidData);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aiv_udma GetPeer2NetEid failed, phyDeviceId: " << phyDeviceId_ << ", rankId: " << rankId_
                                                                     << ", ret: " << ret);
        return ret;
    }
    std::memcpy(desc.eid, eidData.data(), COMM_ADDR_EID_LEN);
    BM_LOG_INFO("aiv_udma local EID: " << FormatEid(desc.eid, COMM_ADDR_EID_LEN));
    return BM_OK;
}

Result AivUdmaTransportManager::CreateLocalEndpoint(const AivUdmaEndpointDesc &desc)
{
    EndpointDesc hcommDesc = ToHcommEndpointDesc(desc);
    auto ret = DlHcommApi::HcommEndpointCreate(&hcommDesc, &localEndpoint_);
    if (ret != 0 || localEndpoint_ == nullptr) {
        BM_LOG_ERROR("aiv_udma HcommEndpointCreate failed, rankId: " << rankId_ << ", ret: " << ret);
        return BM_DL_FUNCTION_FAILED;
    }
    localEndpointDesc_ = desc;
    return BM_OK;
}

Result AivUdmaTransportManager::OpenDevice(const TransportOptions &options)
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (opened_) {
        return BM_OK;
    }
    if (options.rankCount == 0 || options.rankId >= options.rankCount) {
        BM_LOG_ERROR("aiv_udma OpenDevice invalid rankCount: " << options.rankCount << ", rankId: " << options.rankId);
        return BM_INVALID_PARAM;
    }

    rankId_ = options.rankId;
    rankCount_ = options.rankCount;
    entityId_ = options.entityId;

    auto ret = ResolvePhyDeviceId();
    if (ret != BM_OK) {
        return ret;
    }

    // The local EID comes from the device topology, exactly as the URMA transport does it: without this the
    // peer2net lookup has no topo loaded and every endpoint build fails with BM_NOT_SUPPORTED.
    ret = UrmaTopoManager::GetInstance().Initialize(userDeviceId_, rankId_);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aiv_udma initialize topo failed, deviceId=" << userDeviceId_ << " rankId=" << rankId_
                                                                  << " ret=" << ret);
        return ret;
    }

    AivUdmaEndpointDesc localDesc{};
    ret = BuildLocalEndpointDesc(localDesc);
    if (ret != BM_OK) {
        return ret;
    }

    ret = CreateLocalEndpoint(localDesc);
    if (ret != BM_OK) {
        return ret;
    }

    opened_ = true;
    BM_LOG_INFO("aiv_udma OpenDevice success, rankId: " << rankId_ << ", rankCount: " << rankCount_);
    return BM_OK;
}

Result AivUdmaTransportManager::CloseDevice()
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (!opened_) {
        return BM_OK;
    }
    CleanupResources();
    opened_ = false;
    BM_LOG_INFO("aiv_udma CloseDevice success, rankId: " << rankId_);
    return BM_OK;
}

Result AivUdmaTransportManager::RegisterMemoryRegion(const TransportMemoryRegion &mr)
{
    std::lock_guard<std::mutex> guard(mutex_);
    BM_ASSERT_LOG_AND_RETURN(opened_, "aiv_udma not opened", BM_NOT_INITIALIZED);
    BM_ASSERT_LOG_AND_RETURN(localEndpoint_ != nullptr, "aiv_udma localEndpoint_ is null", BM_NOT_INITIALIZED);

    if (localRegistrations_.find(mr.addr) != localRegistrations_.end()) {
        BM_LOG_INFO("aiv_udma MR already registered, addr: 0x" << std::hex << mr.addr);
        return BM_OK;
    }

    bool isHbm = (mr.flags & REG_MR_FLAG_HBM) != 0;
    bool isDram = (mr.flags & REG_MR_FLAG_DRAM) != 0;
    if (isHbm == isDram) {
        BM_LOG_ERROR("aiv_udma invalid MR flags: " << mr.flags << ", addr: 0x" << std::hex << mr.addr);
        return BM_INVALID_PARAM;
    }

    HcommCommMem mem{};
    mem.type = isHbm ? COMM_MEM_TYPE_DEVICE : COMM_MEM_TYPE_HOST;
    mem.addr = reinterpret_cast<void *>(mr.addr);
    mem.size = mr.size;

    HcommMemHandle handle = nullptr;
    auto ret = DlHcommApi::HcommMemReg(localEndpoint_, HCOMM_MEM_TAG, &mem, &handle);
    if (ret != 0 || handle == nullptr) {
        BM_LOG_ERROR("aiv_udma HcommMemReg failed, addr: 0x" << std::hex << mr.addr << ", size: " << mr.size
                                                             << ", ret: " << ret);
        return BM_ERROR;
    }

    LocalMr record{};
    record.addr = mr.addr;
    record.size = mr.size;
    record.handle = handle;
    localRegistrations_[mr.addr] = record;
    BM_LOG_INFO("aiv_udma RegisterMemoryRegion success, addr: 0x" << std::hex << mr.addr << ", size: " << mr.size);
    return BM_OK;
}

Result AivUdmaTransportManager::UnregisterMemoryRegion(uint64_t addr)
{
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = localRegistrations_.find(addr);
    if (it == localRegistrations_.end()) {
        BM_LOG_ERROR("aiv_udma UnregisterMemoryRegion addr not registered: 0x" << std::hex << addr);
        return BM_INVALID_PARAM;
    }

    if (!peers_.empty() || udmaInfoDev_ != nullptr) {
        DestroyChannels();
        FreeDeviceInfo();
        connected_ = false;
    }

    auto ret = DlHcommApi::HcommMemUnreg(localEndpoint_, it->second.handle);
    if (ret != 0) {
        BM_LOG_ERROR("aiv_udma HcommMemUnreg failed, addr: 0x" << std::hex << addr << ", ret: " << ret);
    }
    localRegistrations_.erase(it);
    return BM_OK;
}

bool AivUdmaTransportManager::QueryHasRegistered(uint64_t addr, uint64_t size)
{
    (void)size;
    std::lock_guard<std::mutex> guard(mutex_);
    return localRegistrations_.find(addr) != localRegistrations_.end();
}

Result AivUdmaTransportManager::QueryMemoryKey(uint64_t addr, TransportMemoryKey &key)
{
    (void)addr;
    (void)key;
    return BM_OK;
}

void AivUdmaTransportManager::UpdateMemoryKey(TransportMemoryKey &key, void *addr)
{
    (void)key;
    (void)addr;
}

void AivUdmaTransportManager::SerializePrivateData(const AivUdmaEndpointDesc &desc, TransportPrivateData &out) const
{
    AivUdmaPrivateDataDesc header{};
    header.payloadLen = static_cast<uint16_t>(sizeof(AivUdmaEndpointDesc));
    out.key.ResizeBytes(sizeof(AivUdmaPrivateDataDesc) + sizeof(AivUdmaEndpointDesc));
    uint8_t *raw = out.key.ByteData();
    std::memcpy(raw, &header, sizeof(AivUdmaPrivateDataDesc));
    std::memcpy(raw + sizeof(AivUdmaPrivateDataDesc), &desc, sizeof(AivUdmaEndpointDesc));
}

Result AivUdmaTransportManager::ParsePrivateData(const TransportPrivateData &pd, AivUdmaEndpointDesc &out) const
{
    if (pd.key.ByteSize() < sizeof(AivUdmaPrivateDataDesc) + sizeof(AivUdmaEndpointDesc)) {
        BM_LOG_ERROR("aiv_udma ParsePrivateData short payload: " << pd.key.ByteSize());
        return BM_INVALID_PARAM;
    }
    const auto *raw = reinterpret_cast<const uint8_t *>(pd.key.ByteData());
    AivUdmaPrivateDataDesc header{};
    std::memcpy(&header, raw, sizeof(AivUdmaPrivateDataDesc));
    if (header.magic != AIV_UDMA_PRIVATE_DATA_MAGIC) {
        BM_LOG_ERROR("aiv_udma ParsePrivateData invalid magic: 0x" << std::hex << header.magic);
        return BM_INVALID_PARAM;
    }
    if (header.version != AIV_UDMA_PRIVATE_DATA_VERSION) {
        BM_LOG_ERROR("aiv_udma ParsePrivateData unsupported version: " << header.version);
        return BM_INVALID_PARAM;
    }
    if (header.payloadLen != sizeof(AivUdmaEndpointDesc)) {
        BM_LOG_ERROR("aiv_udma ParsePrivateData payloadLen mismatch: " << header.payloadLen);
        return BM_INVALID_PARAM;
    }
    std::memcpy(&out, raw + sizeof(AivUdmaPrivateDataDesc), sizeof(AivUdmaEndpointDesc));
    return BM_OK;
}

Result AivUdmaTransportManager::CreateChannelForPeer(
    uint32_t peerRank, const AivUdmaEndpointDesc &peerDesc, PeerState &state)
{
    state.channelName = "mf_aiv_udma_" + std::to_string(entityId_) + "_" +
                        std::to_string(std::min(rankId_, peerRank)) + "_" + std::to_string(std::max(rankId_, peerRank));
    ChannelHandle channelHandle = 0;
    auto ret = CreateAivUdmaSdkChannel(localEndpoint_, peerDesc, rankId_ > peerRank,
                                      state.channelName.c_str(), channelHandle);
    if (ret != 0 || channelHandle == 0) {
        int32_t major = 0;
        int32_t minor = 0;
        int32_t patch = 0;
        auto versionRet = DlAclApi::AclrtGetVersion(&major, &minor, &patch);
        BM_LOG_ERROR("aiv_udma HcommChannelCreate failed, peerRank=" << peerRank << ", rankId=" << rankId_
                     << ", channelName=" << state.channelName << ", ret=" << ret << ", channel=" << channelHandle
                     << ", ACL version=" << major << "." << minor << "." << patch << ", versionRet=" << versionRet);
        return ret == BM_NOT_SUPPORTED ? BM_NOT_SUPPORTED : BM_DL_FUNCTION_FAILED;
    }

    state.channel = channelHandle;
    state.channelCreated = true;
    BM_LOG_INFO("aiv_udma channel created, peerRank: " << peerRank << ", channel: " << channelHandle);
    return BM_OK;
}

Result AivUdmaTransportManager::WaitForChannelReady(ChannelHandle channel, uint32_t peerRank) const
{
    int32_t status = HCOMM_CHANNEL_STATUS_CONNECTING;
    uint32_t elapsedMs = 0;
    while (elapsedMs <= CHANNEL_POLL_TIMEOUT_MS) {
        auto ret = DlHcommApi::HcommChannelGetStatus(&channel, 1, &status);
        if (ret != 0) {
            BM_LOG_ERROR("aiv_udma HcommChannelGetStatus failed, peerRank: " << peerRank << ", ret: " << ret);
            return BM_ERROR;
        }
        if (status == HCOMM_CHANNEL_STATUS_READY) {
            return BM_OK;
        }
        if (status != HCOMM_CHANNEL_STATUS_CONNECTING) {
            BM_LOG_ERROR("aiv_udma channel not ready, peerRank: " << peerRank << ", status: " << status);
            return BM_ERROR;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(CHANNEL_POLL_INTERVAL_MS));
        elapsedMs += CHANNEL_POLL_INTERVAL_MS;
    }
    BM_LOG_ERROR("aiv_udma channel ready timeout, peerRank: " << peerRank << ", elapsedMs: " << elapsedMs);
    return BM_TIMEOUT;
}

Result AivUdmaTransportManager::CopyFromDevice(
    void *dst, uint64_t size, uint64_t devAddr, const char *name, uint32_t peerRank) const
{
    if (dst == nullptr || size == 0 || devAddr == 0) {
        BM_LOG_ERROR("aiv_udma CopyFromDevice invalid input, name: " << name << ", peerRank: " << peerRank
                                                                     << ", size: " << size << ", devAddr: 0x" << std::hex
                                                                     << devAddr);
        return BM_INVALID_PARAM;
    }
    auto ret = DlAclApi::AclrtMemcpy(dst, size, reinterpret_cast<const void *>(static_cast<uintptr_t>(devAddr)), size,
                                     ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != 0) {
        BM_LOG_ERROR("aiv_udma AclrtMemcpy " << name << " failed, peerRank: " << peerRank << ", ret: " << ret);
        return BM_ERROR;
    }
    return BM_OK;
}

Result AivUdmaTransportManager::ReadChannelContexts(
    ChannelHandle channel, uint32_t peerRank, SqContext &sqCtx, CqContext &cqCtx,
    RegedBufferEntity &remoteBuf) const
{
    uint64_t channelAddr = static_cast<uint64_t>(channel);
    ChannelEntity entity{};
    auto ret = CopyFromDevice(&entity, sizeof(entity), channelAddr, "channel entity", peerRank);
    if (ret != BM_OK) {
        return ret;
    }
    if (entity.sqNum == 0 || entity.cqNum == 0 || entity.sqContextAddr == nullptr ||
        entity.cqContextAddr == nullptr || entity.remoteBufferAddr == nullptr) {
        BM_LOG_ERROR("aiv_udma invalid channel entity, peerRank: " << peerRank << ", sqNum: " << entity.sqNum
                                                                   << ", cqNum: " << entity.cqNum);
        return BM_ERROR;
    }

    uint64_t sqAddr = reinterpret_cast<uint64_t>(entity.sqContextAddr);
    uint64_t cqAddr = reinterpret_cast<uint64_t>(entity.cqContextAddr);
    uint64_t bufAddr = reinterpret_cast<uint64_t>(entity.remoteBufferAddr);

    ret = CopyFromDevice(&sqCtx, sizeof(sqCtx), sqAddr, "SQ context", peerRank);
    if (ret != BM_OK) {
        return ret;
    }
    if (sqCtx.contextInfo.ubJfs.sqDepth != UDMA_SQ_BASKBLK_CNT) {
        BM_LOG_ERROR("aiv_udma unexpected SQ depth, peerRank: " << peerRank << ", sqDepth: "
                                                                << sqCtx.contextInfo.ubJfs.sqDepth
                                                                << ", expected: " << UDMA_SQ_BASKBLK_CNT);
        return BM_ERROR;
    }

    ret = CopyFromDevice(&cqCtx, sizeof(cqCtx), cqAddr, "CQ context", peerRank);
    if (ret != BM_OK) {
        return ret;
    }
    const auto &cq = cqCtx.contextInfo.ubJfc;
    if (!IsValidUdmaCqDepth(cq.cqDepth) || cq.scqVa == 0 || cq.dbVa == 0 || cq.cqeSize == 0) {
        BM_LOG_ERROR("aiv_udma invalid CQ context, peerRank=" << peerRank << ", channel=" << channel
                     << ", cqDepth=" << cq.cqDepth << ", cqeSize=" << cq.cqeSize << " bytes"
                     << ", hasBuffer=" << (cq.scqVa != 0) << ", hasDoorbell=" << (cq.dbVa != 0));
        return BM_ERROR;
    }

    ret = CopyFromDevice(&remoteBuf, sizeof(remoteBuf), bufAddr, "remote buffer", peerRank);
    if (ret != BM_OK) {
        return ret;
    }
    return BM_OK;
}

void AivUdmaTransportManager::FillWqCtx(const SqContext &sqCtx, uint32_t dstPe, UdmaWqCtx &dst) const
{
    const auto &ub = sqCtx.contextInfo.ubJfs;
    dst.wqn = ub.jfsID;
    dst.bufAddr = ub.sqVa;
    dst.wqeSize = ub.wqeSize;
    dst.depth = UDMA_SQ_BASKBLK_CNT;
    dst.head = 0;
    dst.tail = 0;
    dst.dbMode = UdmaDbMode::SW_DB;
    dst.dbAddr = ub.dbVa;
    dst.sl = 0;
    dst.wqeCnt = 0;
    if (dstPe < amoBuffers_.size() && amoBuffers_[dstPe] != nullptr) {
        dst.amoAddr = reinterpret_cast<uint64_t>(amoBuffers_[dstPe]);
    } else {
        dst.amoAddr = 0;
    }
}

void AivUdmaTransportManager::FillCqCtx(const CqContext &cqCtx, UdmaCqCtx &dst) const
{
    const auto &ub = cqCtx.contextInfo.ubJfc;
    dst.cqn = ub.jfcID;
    dst.bufAddr = ub.scqVa;
    dst.cqeSize = ub.cqeSize;
    dst.depth = ub.cqDepth;
    dst.head = 0;
    dst.tail = 0;
    dst.dbMode = UdmaDbMode::SW_DB;
    dst.dbAddr = ub.dbVa;
}

void AivUdmaTransportManager::FillMemInfo(
    const SqContext &sqCtx, const RegedBufferEntity &remoteBuf, UdmaUbmemInfo &dst) const
{
    const auto &ub = remoteBuf.bufferInfo.rma.protectionInfo.memInfo.ub;
    dst.tokenValueValid = true;
    dst.rmtJettyType = 1; // jetty (peer-to-peer)
    dst.targetHint = 0;
    dst.tpn = sqCtx.contextInfo.ubJfs.tpID;
    dst.tid = ub.tokenId;
    dst.rmtTokenValue = ub.tokenValue;
    dst.len = static_cast<uint32_t>(remoteBuf.bufferInfo.rma.size);
    dst.addr = remoteBuf.bufferInfo.rma.addr;
    dst.eidAddr = 0; // filled by caller after device EID table is staged
}

void AivUdmaTransportManager::SetUdmaInfoSectionPtrs(
    AivUdmaInfo &info, void *base, uint64_t slotCount, uint32_t qpNum) const
{
    auto *start = static_cast<uint8_t *>(base) + sizeof(AivUdmaInfo);
    info.table.sqPtr = reinterpret_cast<uint64_t>(start);
    info.table.rqPtr = info.table.sqPtr + static_cast<uint64_t>(sizeof(UdmaWqCtx)) * slotCount * qpNum;
    info.table.scqPtr = info.table.rqPtr + static_cast<uint64_t>(sizeof(UdmaWqCtx)) * slotCount * qpNum;
    info.table.rcqPtr = info.table.scqPtr + static_cast<uint64_t>(sizeof(UdmaCqCtx)) * slotCount * qpNum;
    info.table.memPtr = info.table.rcqPtr + static_cast<uint64_t>(sizeof(UdmaCqCtx)) * slotCount * qpNum;
}

Result AivUdmaTransportManager::ReserveScratchBuffers()
{
    amoBuffers_.assign(rankCount_, nullptr);
    for (uint32_t peer = 0; peer < rankCount_; ++peer) {
        if (peer == rankId_) {
            continue;
        }
        auto ret = AllocAndClearDeviceBuf(amoBuffers_[peer], sizeof(uint64_t), "udma amo scratch");
        if (ret != BM_OK) {
            return ret;
        }
    }
    return BM_OK;
}

Result AivUdmaTransportManager::BuildUdmaInfoBlob()
{
    auto ret = ReserveScratchBuffers();
    if (ret != BM_OK) {
        FreeDeviceInfo();
        return ret;
    }

    // Allocate device-side remote EID table: uint8_t[rankCount][16]
    const uint64_t eidTableSize = static_cast<uint64_t>(rankCount_) * URMA_EID_RAW_SIZE;
    ret = AllocAndClearDeviceBuf(eidDev_, eidTableSize, "udma eid table");
    if (ret != BM_OK) {
        FreeDeviceInfo();
        return ret;
    }
    std::vector<uint8_t> eidTableHost(eidTableSize, 0);

    // Build UDMA info blob in host memory
    constexpr uint32_t qpNum = 1;
    const uint64_t slotCount = static_cast<uint64_t>(rankCount_);
    const uint64_t wqSize = sizeof(UdmaWqCtx) * qpNum;
    const uint64_t cqSize = sizeof(UdmaCqCtx) * qpNum;
    const uint64_t oneSlotSize = 2U * (wqSize + cqSize) + sizeof(UdmaUbmemInfo) * qpNum;
    udmaInfoSize_ = sizeof(AivUdmaInfo) + oneSlotSize * slotCount;

    std::vector<uint8_t> hostBlob(udmaInfoSize_, 0);
    auto *info = reinterpret_cast<AivUdmaInfo *>(hostBlob.data());
    info->qpNum = qpNum;
    SetUdmaInfoSectionPtrs(*info, info, slotCount, qpNum);

    auto *wqArr = reinterpret_cast<UdmaWqCtx *>(info->table.sqPtr);
    auto *rqArr = reinterpret_cast<UdmaWqCtx *>(info->table.rqPtr);
    auto *scqArr = reinterpret_cast<UdmaCqCtx *>(info->table.scqPtr);
    auto *rcqArr = reinterpret_cast<UdmaCqCtx *>(info->table.rcqPtr);
    auto *memArr = reinterpret_cast<UdmaUbmemInfo *>(info->table.memPtr);

    // Read each peer's channel contexts and fill the UDMA info
    for (uint32_t peer = 0; peer < rankCount_; ++peer) {
        if (peer == rankId_) {
            continue;
        }
        auto peerIt = peers_.find(peer);
        if (peerIt == peers_.end() || !peerIt->second.channelCreated) {
            BM_LOG_WARN("aiv_udma peer " << peer << " has no channel, slot left zero-initialized");
            continue;
        }

        SqContext sqCtx{};
        CqContext cqCtx{};
        RegedBufferEntity remoteBuf{};
        ret = ReadChannelContexts(peerIt->second.channel, peer, sqCtx, cqCtx, remoteBuf);
        if (ret != BM_OK) {
            FreeDeviceInfo();
            return ret;
        }

        FillWqCtx(sqCtx, peer, wqArr[peer]);
        rqArr[peer] = wqArr[peer];
        FillCqCtx(cqCtx, scqArr[peer]);
        rcqArr[peer] = scqArr[peer];
        FillMemInfo(sqCtx, remoteBuf, memArr[peer]);

        // Stage remote EID into the device EID table
        auto *eidSlot = eidTableHost.data() + static_cast<uint64_t>(peer) * URMA_EID_RAW_SIZE;
        std::memcpy(eidSlot, sqCtx.contextInfo.ubJfs.remoteEID, URMA_EID_RAW_SIZE);
        memArr[peer].eidAddr = reinterpret_cast<uint64_t>(
            static_cast<uint8_t *>(eidDev_) + static_cast<uint64_t>(peer) * URMA_EID_RAW_SIZE);
    }

    // Copy EID table to device
    auto eidRet = DlAclApi::AclrtMemcpy(eidDev_, eidTableSize, eidTableHost.data(), eidTableSize,
                                        ACL_MEMCPY_HOST_TO_DEVICE);
    if (eidRet != 0) {
        BM_LOG_ERROR("aiv_udma copy EID table to device failed, ret: " << eidRet);
        FreeDeviceInfo();
        return BM_ERROR;
    }

    // Allocate device blob and rebase section pointers to device addresses
    ret = AllocAndClearDeviceBuf(udmaInfoDev_, udmaInfoSize_, "udma info");
    if (ret != BM_OK) {
        FreeDeviceInfo();
        return ret;
    }
    SetUdmaInfoSectionPtrs(*info, udmaInfoDev_, slotCount, qpNum);

    auto infoRet = DlAclApi::AclrtMemcpy(udmaInfoDev_, udmaInfoSize_, hostBlob.data(), udmaInfoSize_,
                                         ACL_MEMCPY_HOST_TO_DEVICE);
    if (infoRet != 0) {
        BM_LOG_ERROR("aiv_udma copy info blob to device failed, ret: " << infoRet);
        FreeDeviceInfo();
        return BM_ERROR;
    }

    BM_LOG_INFO("aiv_udma BuildUdmaInfoBlob success, rankCount: " << rankCount_ << ", qpNum: " << qpNum);
    return BM_OK;
}

Result AivUdmaTransportManager::Prepare(const HybmTransPrepareOptions &options)
{
    std::lock_guard<std::mutex> guard(mutex_);
    BM_ASSERT_LOG_AND_RETURN(opened_, "aiv_udma not opened", BM_NOT_INITIALIZED);
    BM_ASSERT_LOG_AND_RETURN(localEndpoint_ != nullptr, "aiv_udma localEndpoint_ is null", BM_NOT_INITIALIZED);

    for (const auto &item : options.options) {
        const uint32_t peerRank = item.first;
        if (peerRank >= rankCount_) {
            BM_LOG_ERROR("aiv_udma Prepare invalid peerRank: " << peerRank << ", rankCount: " << rankCount_);
            return BM_INVALID_PARAM;
        }
        if (peerRank == rankId_) {
            continue;
        }

        AivUdmaEndpointDesc peerDesc{};
        auto ret = ParsePrivateData(item.second.privateData, peerDesc);
        if (ret != BM_OK) {
            BM_LOG_ERROR("aiv_udma Prepare ParsePrivateData failed, peerRank: " << peerRank);
            return ret;
        }

        auto &state = peers_[peerRank];
        if (state.channelCreated) {
            // Idempotency: skip if already created with same desc
            if (std::memcmp(&state.remoteDesc, &peerDesc, sizeof(AivUdmaEndpointDesc)) == 0) {
                BM_LOG_INFO("aiv_udma Prepare reusing existing channel, peerRank: " << peerRank);
                continue;
            }
            BM_LOG_ERROR("aiv_udma Prepare peer desc changed, peerRank: " << peerRank);
            return BM_INVALID_PARAM;
        }

        ret = CreateChannelForPeer(peerRank, peerDesc, state);
        if (ret != BM_OK) {
            peers_.erase(peerRank);
            return ret;
        }
        state.remoteDesc = peerDesc;
        state.hasRemoteDesc = true;

        ret = WaitForChannelReady(state.channel, peerRank);
        if (ret != BM_OK) {
            auto chan = state.channel;
            (void)DlHcommApi::HcommChannelDestroy(&chan, 1);
            state.channel = 0;
            state.channelCreated = false;
            peers_.erase(peerRank);
            return ret;
        }
    }

    // All channels created — build the UDMA info blob for the device data plane
    auto ret = BuildUdmaInfoBlob();
    if (ret != BM_OK) {
        BM_LOG_ERROR("aiv_udma Prepare BuildUdmaInfoBlob failed, rankId: " << rankId_ << ", ret: " << ret);
        return ret;
    }

    connected_ = true;
    BM_LOG_INFO("aiv_udma Prepare success, rankId: " << rankId_ << ", peerCount: " << peers_.size());
    return BM_OK;
}

Result AivUdmaTransportManager::RemoveRankLocked(uint32_t rankId)
{
    auto it = peers_.find(rankId);
    if (it == peers_.end()) {
        return BM_OK;
    }
    if (it->second.channelCreated && it->second.channel != 0) {
        auto chan = it->second.channel;
        (void)DlHcommApi::HcommChannelDestroy(&chan, 1);
    }
    peers_.erase(it);
    return BM_OK;
}

Result AivUdmaTransportManager::RemoveRanks(const std::vector<uint32_t> &removedRanks)
{
    std::lock_guard<std::mutex> guard(mutex_);
    for (auto rankId : removedRanks) {
        auto ret = RemoveRankLocked(rankId);
        if (ret != BM_OK) {
            return ret;
        }
    }
    // Rebuild UDMA info blob if any channels were removed
    if (!removedRanks.empty() && udmaInfoDev_ != nullptr) {
        FreeDeviceInfo();
        auto ret = BuildUdmaInfoBlob();
        if (ret != BM_OK) {
            BM_LOG_ERROR("aiv_udma RemoveRanks rebuild UDMA info failed, ret: " << ret);
            return ret;
        }
    }
    return BM_OK;
}

Result AivUdmaTransportManager::UpdateRankOptions(const HybmTransPrepareOptions &options)
{
    return Prepare(options);
}

const std::string &AivUdmaTransportManager::GetNic() const
{
    static const std::string emptyNic;
    return emptyNic;
}

const TransportPrivateData AivUdmaTransportManager::GetPrivateData() const
{
    std::lock_guard<std::mutex> guard(mutex_);
    TransportPrivateData data{};
    if (!opened_ || localEndpoint_ == nullptr) {
        return data;
    }
    SerializePrivateData(localEndpointDesc_, data);
    return data;
}

const void *AivUdmaTransportManager::GetQpInfo() const
{
    return udmaInfoDev_;
}

// Data transfer stubs — AIV cores drive UDMA directly via device-side inline functions
Result AivUdmaTransportManager::ReadRemote(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size)
{
    (void)rankId; (void)lAddr; (void)rAddr; (void)size;
    return BM_NOT_SUPPORTED;
}
Result AivUdmaTransportManager::WriteRemote(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size)
{
    (void)rankId; (void)lAddr; (void)rAddr; (void)size;
    return BM_NOT_SUPPORTED;
}
Result AivUdmaTransportManager::ReadRemoteAsync(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size)
{
    (void)rankId; (void)lAddr; (void)rAddr; (void)size;
    return BM_NOT_SUPPORTED;
}
Result AivUdmaTransportManager::WriteRemoteAsync(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size)
{
    (void)rankId; (void)lAddr; (void)rAddr; (void)size;
    return BM_NOT_SUPPORTED;
}
Result AivUdmaTransportManager::WriteRemoteBatchAsync(uint32_t rankId, const CopyDescriptor &descriptor)
{
    (void)rankId; (void)descriptor;
    return BM_NOT_SUPPORTED;
}
Result AivUdmaTransportManager::ReadRemoteBatchAsync(uint32_t rankId, const CopyDescriptor &descriptor)
{
    (void)rankId; (void)descriptor;
    return BM_NOT_SUPPORTED;
}

// No batch slice copy: the AIV cores post every UDMA request themselves.
Result AivUdmaTransportManager::TransferRemoteBatchAsync(const hybm_batch_copy_params &params,
                                                         hybm_data_copy_direction direction,
                                                         const RankGroupMap &groupMap,
                                                         std::vector<uint32_t> &localIndices,
                                                         RankGroupMap &unregisteredGroups,
                                                         std::set<uint32_t> &batchRanks)
{
    (void)params; (void)direction; (void)groupMap; (void)localIndices; (void)unregisteredGroups; (void)batchRanks;
    return BM_NOT_SUPPORTED;
}
Result AivUdmaTransportManager::Synchronize(uint32_t rankId)
{
    (void)rankId;
    return BM_NOT_SUPPORTED;
}

void AivUdmaTransportManager::DestroyChannels()
{
    for (auto &pair : peers_) {
        if (pair.second.channelCreated && pair.second.channel != 0) {
            auto chan = pair.second.channel;
            auto ret = DlHcommApi::HcommChannelDestroy(&chan, 1);
            if (ret != 0) {
                BM_LOG_WARN("aiv_udma HcommChannelDestroy failed, peerRank: " << pair.first << ", ret: " << ret);
            }
            pair.second.channel = 0;
            pair.second.channelCreated = false;
        }
    }
    peers_.clear();
}

void AivUdmaTransportManager::FreeDeviceInfo()
{
    if (udmaInfoDev_ != nullptr) {
        (void)DlAclApi::AclrtFree(udmaInfoDev_);
        udmaInfoDev_ = nullptr;
    }
    if (eidDev_ != nullptr) {
        (void)DlAclApi::AclrtFree(eidDev_);
        eidDev_ = nullptr;
    }
    for (auto &buf : amoBuffers_) {
        if (buf != nullptr) {
            (void)DlAclApi::AclrtFree(buf);
            buf = nullptr;
        }
    }
    amoBuffers_.clear();
    udmaInfoSize_ = 0;
}

void AivUdmaTransportManager::CleanupResources()
{
    DestroyChannels();
    FreeDeviceInfo();
    for (const auto &pair : localRegistrations_) {
        if (pair.second.handle != nullptr && localEndpoint_ != nullptr) {
            auto ret = DlHcommApi::HcommMemUnreg(localEndpoint_, pair.second.handle);
            if (ret != 0) {
                BM_LOG_WARN("aiv_udma HcommMemUnreg failed, addr: 0x" << std::hex << pair.second.addr
                                                                      << ", ret: " << ret);
            }
        }
    }
    localRegistrations_.clear();
    if (localEndpoint_ != nullptr) {
        auto ret = DlHcommApi::HcommEndpointDestroy(localEndpoint_);
        if (ret != 0) {
            BM_LOG_WARN("aiv_udma HcommEndpointDestroy failed, ret: " << ret);
        }
        localEndpoint_ = nullptr;
    }
    connected_ = false;
}

} // namespace device
} // namespace transport
} // namespace mf
} // namespace ock
