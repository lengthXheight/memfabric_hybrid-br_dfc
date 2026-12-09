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
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <thread>

#include "dl_acl_api.h"
#include "dl_rt_api.h"
#include "hybm_logger.h"
#include "mf_env_util.h"
#include "urma_topo_helper.h"
#include "urma_topo_manager.h"

namespace ock {
namespace mf {
namespace transport {
namespace device {

namespace {

constexpr uint32_t HCOMM_DEFAULT_QOS = 4;
constexpr uint32_t CHANNEL_POLL_INTERVAL_MS = 10;
constexpr uint32_t CHANNEL_POLL_TIMEOUT_MS = 120000;
constexpr const char HCOMM_MEM_TAG[] = "aiv_udma";
constexpr const char UDMA_LINK_POLICY_ENV[] = "MF_AIV_UDMA_LINK_POLICY";
constexpr const char UDMA_CHANNEL_COUNT_ENV[] = "MF_AIV_UDMA_CHANNEL_COUNT";
// DFC launch block override (zbal): launched AIV cores = 2 * this when set, so per-core lane provisioning matches.
constexpr const char DFC_BLOCK_NUM_ENV[] = "ZBAL_DFC_BLOCK_NUM";
constexpr size_t UDMA_ENDPOINT_BYTES = sizeof(AivUdmaPrivateDataDesc) + sizeof(AivUdmaEndpointDesc);
constexpr uint32_t UDMA_MAX_PATHS =
    (TRANS_KEY_MAX_WORDS * sizeof(uint64_t) - UDMA_ENDPOINT_BYTES - sizeof(AivUdmaPathData)) /
    sizeof(AivUrmaTopoPath);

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

Result AivUdmaTransportManager::ReadLinkPolicy()
{
    const char *value = std::getenv(UDMA_LINK_POLICY_ENV);
    if (value == nullptr || value[0] == 0 || std::strcmp(value, "all") == 0) {
        linkPolicy_ = AivUrmaLinkPolicy::ALL;
    } else if (std::strcmp(value, "fm") == 0) {
        linkPolicy_ = AivUrmaLinkPolicy::FM_PRIORITY;
    } else if (std::strcmp(value, "clos") == 0) {
        linkPolicy_ = AivUrmaLinkPolicy::CLOS_PRIORITY;
    } else {
        BM_LOG_ERROR("Invalid " << UDMA_LINK_POLICY_ENV << ", expected fm, clos or all, rank=" << rankId_);
        return BM_INVALID_PARAM;
    }
    return BM_OK;
}

Result AivUdmaTransportManager::ReadChannelCount()
{
    const char *value = std::getenv(UDMA_CHANNEL_COUNT_ENV);
    // When EP equals the launched AIV core count, dispatch pulls one source rank per core: provision a lane per core
    // so each AIV owns its channel/queue (lane = coreIdx). Other EP sizes keep the default lane count. The launched
    // AIV count is 2*ZBAL_DFC_BLOCK_NUM when set (DFC launch override), else the physical AIV count.
    uint32_t aivNum = 0;
    uint32_t cfgBlockNum = 0;
    const char *blockEnv = std::getenv(DFC_BLOCK_NUM_ENV);
    if (blockEnv != nullptr && MfEnvUtil::GetOptionalUint(blockEnv, cfgBlockNum) && cfgBlockNum > 0) {
        aivNum = 2 * cfgBlockNum;
    } else {
        (void)DlAclApi::AclrtGetAIVCountInCurrentThread(&aivNum);
    }
    const bool perCoreLane = rankCount_ <= AIV_UDMA_MAX_CHANNELS && aivNum != 0 && aivNum == rankCount_;
    channelCount_ = perCoreLane ? rankCount_ : AIV_UDMA_DEFAULT_CHANNELS;
    if (value != nullptr && value[0] != 0 &&
        (!MfEnvUtil::GetOptionalUint(value, channelCount_) || channelCount_ == 0 ||
         channelCount_ > AIV_UDMA_MAX_CHANNELS)) {
        BM_LOG_ERROR("Invalid " << UDMA_CHANNEL_COUNT_ENV << ", expected 1 through " << AIV_UDMA_MAX_CHANNELS
            << ", rankId=" << rankId_);
        return BM_INVALID_PARAM;
    }
    if (channelCount_ == 1) {
        return BM_OK;
    }

    std::string version;
    uint32_t major = 0;
    uint32_t minor = 0;
    if (!DlAclApi::AclsysGetVersionStr("runtime", version) ||
        std::sscanf(version.c_str(), "%u.%u", &major, &minor) != 2 ||
        major < 9 || (major == 9 && minor < 2)) {
        BM_LOG_WARN("aiv_udma using one lane because independent CQs require CANN 9.2 or later, rankId=" << rankId_
            << ", runtimeVersion=" << version);
        channelCount_ = 1;
    }
    return BM_OK;
}

Result AivUdmaTransportManager::CreateLocalEndpoint(const AivUdmaEndpointDesc &desc, EndpointHandle &endpoint)
{
    EndpointDesc hcommDesc = ToHcommEndpointDesc(desc);
    auto ret = DlHcommApi::HcommEndpointCreate(&hcommDesc, &endpoint);
    if (ret != 0 || endpoint == nullptr) {
        BM_LOG_ERROR("aiv_udma HcommEndpointCreate failed, rankId=" << rankId_ << ", ret=" << ret
            << ", eid=" << FormatEid(desc.eid, COMM_ADDR_EID_LEN));
        return BM_DL_FUNCTION_FAILED;
    }
    return BM_OK;
}

Result AivUdmaTransportManager::OpenLocalEndpoints()
{
    auto ret = UrmaTopoManager::GetInstance().GetAivUrmaLocalPaths(localPaths_);
    if (ret != BM_OK) {
        return ret;
    }
    if (localPaths_.size() > UDMA_MAX_PATHS) {
        BM_LOG_ERROR("aiv_udma too many local paths, rankId=" << rankId_ << ", paths=" << localPaths_.size());
        return BM_INVALID_PARAM;
    }

    pathCapacity_ = std::max(1U, static_cast<uint32_t>(localPaths_.size()));
    if (static_cast<uint64_t>(rankCount_) * pathCapacity_ * channelCount_ > std::numeric_limits<uint32_t>::max()) {
        BM_LOG_ERROR("aiv_udma queue table index overflow, rankId=" << rankId_ << ", ranks=" << rankCount_
            << ", pathCapacity=" << pathCapacity_ << ", lanes=" << channelCount_);
        return BM_INVALID_PARAM;
    }

    ret = BuildLocalEndpointDesc(localEndpointDesc_);
    if (ret == BM_OK) {
        ret = CreateLocalEndpoint(localEndpointDesc_, localEndpoint_);
        if (ret != BM_OK) {
            return ret;
        }
    } else if (localPaths_.empty()) {
        return ret;
    }

    for (const auto &path : localPaths_) {
        if (pathEndpoints_.count(path.localEid) != 0 ||
            (localEndpoint_ != nullptr && std::equal(path.localEid.begin(), path.localEid.end(),
                                                    localEndpointDesc_.eid))) {
            continue;
        }
        AivUdmaEndpointDesc desc = localEndpointDesc_;
        std::copy(path.localEid.begin(), path.localEid.end(), desc.eid);
        EndpointHandle endpoint = nullptr;
        ret = CreateLocalEndpoint(desc, endpoint);
        if (ret != BM_OK) {
            return ret;
        }
        pathEndpoints_.emplace(path.localEid, endpoint);
    }
    return BM_OK;
}

Result AivUdmaTransportManager::OpenDevice(const TransportOptions &options)
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (opened_) {
        return BM_OK;
    }
    if (options.rankCount == 0 || options.rankId >= options.rankCount ||
        options.rankCount > std::numeric_limits<uint32_t>::max() / AIV_UDMA_MAX_CHANNELS) {
        BM_LOG_ERROR("aiv_udma OpenDevice invalid rankCount: " << options.rankCount << ", rankId: " << options.rankId);
        return BM_INVALID_PARAM;
    }

    rankId_ = options.rankId;
    rankCount_ = options.rankCount;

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

    ret = ReadLinkPolicy();
    if (ret != BM_OK) {
        return ret;
    }
    ret = ReadChannelCount();
    if (ret != BM_OK) {
        return ret;
    }
    ret = OpenLocalEndpoints();
    if (ret != BM_OK) {
        CleanupResources();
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

    LocalMr record{};
    record.addr = mr.addr;
    record.size = mr.size;
    const auto registerAt = [&](EndpointHandle endpoint, HcommMemHandle &handle) {
        const auto ret = DlHcommApi::HcommMemReg(endpoint, HCOMM_MEM_TAG, &mem, &handle);
        if (ret != BM_OK || handle == nullptr) {
            BM_LOG_ERROR("aiv_udma HcommMemReg failed, rankId=" << rankId_ << ", endpoint=" << endpoint
                << ", addr=0x" << std::hex << mr.addr << ", sizeBytes=" << std::dec << mr.size << ", ret=" << ret);
            return BM_ERROR;
        }
        return BM_OK;
    };

    if (localEndpoint_ != nullptr && registerAt(localEndpoint_, record.handle) != BM_OK) {
        return BM_ERROR;
    }
    for (const auto &entry : pathEndpoints_) {
        HcommMemHandle handle = nullptr;
        const auto ret = registerAt(entry.second, handle);
        if (ret != BM_OK) {
            UnregisterLocalMr(mr.addr, record);
            return ret;
        }
        record.pathHandles.emplace_back(entry.second, handle);
    }
    localRegistrations_.emplace(mr.addr, std::move(record));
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

    UnregisterLocalMr(addr, it->second);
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
    const AivUdmaPathData paths{AIV_UDMA_PATH_DATA_VERSION, linkPolicy_,
                                static_cast<uint32_t>(localPaths_.size()), channelCount_};
    const auto pathBytes = localPaths_.size() * sizeof(AivUrmaTopoPath);
    out.key.ResizeBytes(UDMA_ENDPOINT_BYTES + sizeof(paths) + pathBytes);
    uint8_t *raw = out.key.ByteData();
    std::memcpy(raw, &header, sizeof(header));
    std::memcpy(raw + sizeof(header), &desc, sizeof(desc));
    std::memcpy(raw + UDMA_ENDPOINT_BYTES, &paths, sizeof(paths));
    if (pathBytes != 0) {
        std::memcpy(raw + UDMA_ENDPOINT_BYTES + sizeof(paths), localPaths_.data(), pathBytes);
    }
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

Result AivUdmaTransportManager::SelectPeerPaths(const TransportPrivateData &pd, uint32_t peerRank,
                                                  std::vector<PeerPath> &paths, uint32_t &channels) const
{
    AivUdmaEndpointDesc remote{};
    const auto ret = ParsePrivateData(pd, remote);
    if (ret != BM_OK) {
        return ret;
    }
    const auto fallback = [&]() {
        const bool remoteHasEid = std::any_of(std::begin(remote.eid), std::end(remote.eid),
                                              [](uint8_t byte) { return byte != 0; });
        if (localEndpoint_ == nullptr || !remoteHasEid) {
            BM_LOG_ERROR("aiv_udma could not match a path, rankId=" << rankId_ << ", peerRank=" << peerRank);
            return BM_NOT_SUPPORTED;
        }
        PeerPath path{};
        path.endpoint = localEndpoint_;
        std::copy_n(localEndpointDesc_.eid, COMM_ADDR_EID_LEN, path.localEid.begin());
        path.remote = remote;
        paths.push_back(std::move(path));
        BM_LOG_INFO("aiv_udma using default peer-to-network endpoint, rankId=" << rankId_ << ", peerRank=" << peerRank);
        return BM_OK;
    };
    if (pd.key.ByteSize() == UDMA_ENDPOINT_BYTES) {
        channels = 1;
        return fallback();
    }

    AivUdmaPathData header{};
    if (pd.key.ByteSize() < UDMA_ENDPOINT_BYTES + sizeof(header)) {
        BM_LOG_ERROR("aiv_udma short path header, peerRank=" << peerRank << ", sizeBytes=" << pd.key.ByteSize());
        return BM_INVALID_PARAM;
    }
    const auto *data = pd.key.ByteData() + UDMA_ENDPOINT_BYTES;
    std::memcpy(&header, data, sizeof(header));
    if (header.version != AIV_UDMA_PATH_DATA_VERSION || header.policy != linkPolicy_ ||
        header.pathCount > UDMA_MAX_PATHS || header.channelCount == 0 || header.channelCount > AIV_UDMA_MAX_CHANNELS ||
        header.pathCount * sizeof(AivUrmaTopoPath) > pd.key.ByteSize() - UDMA_ENDPOINT_BYTES - sizeof(header)) {
        BM_LOG_ERROR("aiv_udma invalid path metadata, peerRank=" << peerRank << ", version=" << header.version
            << ", localPolicy=" << static_cast<uint32_t>(linkPolicy_)
            << ", peerPolicy=" << static_cast<uint32_t>(header.policy) << ", paths=" << header.pathCount
            << ", peerLanes=" << header.channelCount);
        return BM_INVALID_PARAM;
    }

    channels = std::min(channelCount_, header.channelCount);
    const auto preferred = [this](AivUrmaPathType type) {
        return (linkPolicy_ == AivUrmaLinkPolicy::FM_PRIORITY && type == AivUrmaPathType::PORT) ||
            (linkPolicy_ == AivUrmaLinkPolicy::CLOS_PRIORITY && type == AivUrmaPathType::PG);
    };
    for (uint32_t i = 0; i < header.pathCount; ++i) {
        AivUrmaTopoPath candidate{};
        std::memcpy(&candidate, data + sizeof(header) + i * sizeof(candidate), sizeof(candidate));
        const auto local = std::find_if(localPaths_.begin(), localPaths_.end(), [&candidate](const auto &path) {
            return path.id == candidate.id && path.type == candidate.type && path.weight == candidate.weight;
        });
        const bool hasEid = std::any_of(candidate.localEid.begin(), candidate.localEid.end(),
                                       [](uint8_t byte) { return byte != 0; });
        const bool crossPodPort = candidate.type == AivUrmaPathType::PORT &&
            remote.superPodIdx != localEndpointDesc_.superPodIdx;
        if (local == localPaths_.end() || !hasEid || crossPodPort) {
            continue;
        }
        PeerPath path{};
        path.id = local->id;
        path.type = local->type;
        path.weight = local->weight;
        const auto endpoint = pathEndpoints_.find(local->localEid);
        path.endpoint = endpoint == pathEndpoints_.end() ? localEndpoint_ : endpoint->second;
        if (path.endpoint == nullptr) {
            BM_LOG_ERROR("aiv_udma local endpoint missing, rankId=" << rankId_ << ", peerRank=" << peerRank
                << ", pathId=" << path.id);
            return BM_NOT_INITIALIZED;
        }
        path.localEid = local->localEid;
        path.remote = remote;
        std::copy(candidate.localEid.begin(), candidate.localEid.end(), path.remote.eid);
        paths.push_back(std::move(path));
    }
    if (paths.empty()) {
        return fallback();
    }

    std::sort(paths.begin(), paths.end(), [&preferred](const PeerPath &a, const PeerPath &b) {
        if (preferred(a.type) != preferred(b.type)) {
            return preferred(a.type);
        }
        return a.weight != b.weight ? a.weight > b.weight : a.id < b.id;
    });
    if (std::adjacent_find(paths.begin(), paths.end(), [](const PeerPath &a, const PeerPath &b) {
        return a.id == b.id;
    }) != paths.end()) {
        BM_LOG_ERROR("aiv_udma duplicate path ID, rankId=" << rankId_ << ", peerRank=" << peerRank);
        return BM_INVALID_PARAM;
    }
    if (preferred(paths.front().type)) {
        paths.erase(std::remove_if(paths.begin(), paths.end(), [&preferred](const auto &path) {
            return !preferred(path.type);
        }), paths.end());
    }

    // Two catalog entries over the same EID pair share one route. Keep the first in common priority order.
    for (auto path = paths.begin(); path != paths.end(); ++path) {
        const auto first = std::next(path);
        paths.erase(std::remove_if(first, paths.end(), [&path](const auto &other) {
            return path->localEid == other.localEid &&
                std::memcmp(path->remote.eid, other.remote.eid, COMM_ADDR_EID_LEN) == 0;
        }), paths.end());
    }
    return BM_OK;
}

Result AivUdmaTransportManager::CreatePathChannels(uint32_t peerRank, bool named, uint32_t channels, PeerPath &path)
{
    HcommChannelDesc desc{};
    auto ret = HcommChannelDescInit(&desc, 1);
    BM_ASSERT_LOG_AND_RETURN(ret == BM_OK, "HcommChannelDescInit failed, peerRank=" << peerRank << ", ret=" << ret,
                             BM_DL_FUNCTION_FAILED);
    desc.remoteEndpoint = ToHcommEndpointDesc(path.remote);
    desc.exchangeAllMems = true;
    desc.role = rankId_ > peerRank ? HCOMM_SOCKET_ROLE_CLIENT : HCOMM_SOCKET_ROLE_SERVER;
    desc.qos = HCOMM_DEFAULT_QOS;
    path.channels.resize(channels);
    for (uint32_t lane = 0; lane < channels; ++lane) {
        auto &channel = path.channels[lane];
        if (named) {
            channel.name = "hybm_udma_" + std::to_string(std::min(rankId_, peerRank)) + "_" +
                std::to_string(std::max(rankId_, peerRank)) + "_path_" + std::to_string(path.id) +
                "_lane_" + std::to_string(lane);
        }
        desc.channelName = channel.name.empty() ? nullptr : channel.name.c_str();
        ret = DlHcommApi::HcommChannelCreate(path.endpoint, COMM_ENGINE_AIV, &desc, 1, &channel.handle);
        if (ret != BM_OK || channel.handle == 0) {
            BM_LOG_ERROR("aiv_udma HcommChannelCreate failed, rankId=" << rankId_ << ", peerRank=" << peerRank
                << ", pathId=" << path.id << ", lane=" << lane << ", ret=" << ret);
            return BM_DL_FUNCTION_FAILED;
        }
    }
    BM_LOG_INFO("aiv_udma created path, rankId=" << rankId_ << ", peerRank=" << peerRank
        << ", pathId=" << path.id << ", type=" << static_cast<uint32_t>(path.type) << ", weight=" << path.weight
        << ", lanes=" << channels);
    return BM_OK;
}

Result AivUdmaTransportManager::WaitForChannelsReady(const std::vector<uint32_t> &peers) const
{
    struct PendingChannel {
        ChannelHandle handle;
        uint32_t peer;
        uint32_t lane;
        uint64_t path;
        int32_t status;
    };

    std::vector<PendingChannel> channels;
    for (auto peer : peers) {
        for (const auto &path : peers_.at(peer).paths) {
            for (uint32_t lane = 0; lane < path.channels.size(); ++lane) {
                channels.push_back({path.channels[lane].handle, peer, lane, path.id, HCOMM_CHANNEL_STATUS_CONNECTING});
            }
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(CHANNEL_POLL_TIMEOUT_MS);
    const PendingChannel *pending = nullptr;
    do {
        pending = nullptr;
        for (auto &channel : channels) {
            if (channel.status == HCOMM_CHANNEL_STATUS_READY) {
                continue;
            }
            const auto ret = DlHcommApi::HcommChannelGetStatus(&channel.handle, 1, &channel.status);
            if (ret != BM_OK || (channel.status != HCOMM_CHANNEL_STATUS_CONNECTING &&
                                 channel.status != HCOMM_CHANNEL_STATUS_READY)) {
                BM_LOG_ERROR("aiv_udma HcommChannelGetStatus failed, rankId=" << rankId_
                    << ", peerRank=" << channel.peer << ", pathId=" << channel.path << ", lane=" << channel.lane
                    << ", channel=" << channel.handle << ", status=" << channel.status << ", ret=" << ret);
                return BM_ERROR;
            }
            if (channel.status == HCOMM_CHANNEL_STATUS_CONNECTING) {
                pending = &channel;
            }
        }
        if (pending == nullptr) {
            return BM_OK;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(CHANNEL_POLL_INTERVAL_MS));
    } while (std::chrono::steady_clock::now() < deadline);
    BM_LOG_ERROR("aiv_udma channel ready timeout, rankId=" << rankId_ << ", peerRank=" << pending->peer
        << ", pathId=" << pending->path << ", lane=" << pending->lane << ", timeoutMs=" << CHANNEL_POLL_TIMEOUT_MS);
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
    if (cqCtx.contextInfo.ubJfc.cqDepth != UDMA_CQ_DEPTH_DEFAULT) {
        BM_LOG_ERROR("aiv_udma unexpected CQ depth, peerRank: " << peerRank << ", cqDepth: "
                                                                << cqCtx.contextInfo.ubJfc.cqDepth
                                                                << ", expected: " << UDMA_CQ_DEPTH_DEFAULT);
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
    dst.depth = UDMA_CQ_DEPTH_DEFAULT;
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
    dst.len = remoteBuf.bufferInfo.rma.size;
    dst.addr = remoteBuf.bufferInfo.rma.addr;
    dst.eidAddr = 0; // filled by caller after device EID table is staged
}

void AivUdmaTransportManager::SetUdmaInfoSectionPtrs(AivUdmaInfo &info, const void *base, uint64_t slots) const
{
    auto *start = static_cast<const uint8_t *>(base) + sizeof(AivUdmaInfo);
    info.table.sqPtr = reinterpret_cast<uint64_t>(start);
    info.table.rqPtr = info.table.sqPtr + sizeof(UdmaWqCtx) * slots;
    info.table.scqPtr = info.table.rqPtr + sizeof(UdmaWqCtx) * slots;
    info.table.rcqPtr = info.table.scqPtr + sizeof(UdmaCqCtx) * slots;
    info.table.memPtr = info.table.rcqPtr + sizeof(UdmaCqCtx) * slots;
    const uint64_t memBytes = sizeof(UdmaUbmemInfo) * slots;
    info.laneLocks = info.table.memPtr + (memBytes + UDMA_CACHE_LINE_BYTES - 1) /
        UDMA_CACHE_LINE_BYTES * UDMA_CACHE_LINE_BYTES;
}

Result AivUdmaTransportManager::ReserveScratchBuffers()
{
    if (amoBuffers_.empty()) {
        amoBuffers_.resize(rankCount_, nullptr);
    }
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

Result AivUdmaTransportManager::PopulateQueueContexts(AivUdmaInfo &info, uint8_t *eids) const
{
    auto *sq = reinterpret_cast<UdmaWqCtx *>(info.table.sqPtr);
    auto *cq = reinterpret_cast<UdmaCqCtx *>(info.table.scqPtr);
    auto *mem = reinterpret_cast<UdmaUbmemInfo *>(info.table.memPtr);
    std::unordered_map<uint64_t, uint32_t> sqBuffers;
    std::unordered_map<uint64_t, uint32_t> sqDoorbells;
    std::unordered_map<uint64_t, uint32_t> cqBuffers;
    std::unordered_map<uint64_t, uint32_t> cqDoorbells;
    std::unordered_map<uint64_t, uint32_t> peerLaneCqs;
    info.activeLanes = peers_.empty() ? 1U : info.qpNum;
    uint32_t maxPaths = 0;
    for (const auto &entry : peers_) {
        const auto &paths = entry.second.paths;
        maxPaths = std::max(maxPaths, static_cast<uint32_t>(paths.size()));
        info.activeLanes = std::min(info.activeLanes, static_cast<uint32_t>(paths.front().channels.size()));
    }

    // Reserve queue ownership for path 0 on all lanes before considering additional paths.
    for (uint32_t pathIdx = 0; pathIdx < maxPaths; ++pathIdx) {
        for (uint32_t lane = 0; lane < info.qpNum; ++lane) {
            for (const auto &entry : peers_) {
                const auto &paths = entry.second.paths;
                if (pathIdx >= paths.size() || lane >= paths[pathIdx].channels.size()) {
                    continue;
                }
                const uint32_t peer = entry.first;
                const auto &path = paths[pathIdx];
                const uint32_t slot = (peer * info.pathCapacity + pathIdx) * info.qpNum + lane;
                SqContext sqCtx{};
                CqContext cqCtx{};
                RegedBufferEntity remoteBuf{};
                const auto ret = ReadChannelContexts(path.channels[lane].handle, peer, sqCtx, cqCtx, remoteBuf);
                if (ret != BM_OK) {
                    return ret;
                }
                FillWqCtx(sqCtx, peer, sq[slot]);
                FillCqCtx(cqCtx, cq[slot]);
                if (sq[slot].bufAddr == 0 || sq[slot].dbAddr == 0 || cq[slot].bufAddr == 0 || cq[slot].dbAddr == 0) {
                    BM_LOG_ERROR("aiv_udma missing queue address, peerRank=" << peer << ", pathId=" << path.id
                        << ", lane=" << lane);
                    return BM_INVALID_PARAM;
                }

                const bool newSqBuffer = sqBuffers.emplace(sq[slot].bufAddr, slot).second;
                const bool newSqDoorbell = sqDoorbells.emplace(sq[slot].dbAddr, slot).second;
                const auto cqBuffer = cqBuffers.emplace(cq[slot].bufAddr, slot).first->second;
                const auto cqDoorbell = cqDoorbells.emplace(cq[slot].dbAddr, slot).first->second;
                cq[slot].ownerSlot = cqBuffer;
                if (!newSqBuffer || !newSqDoorbell || cqBuffer != cqDoorbell || cqBuffer % info.qpNum != lane) {
                    if (pathIdx != 0) {
                        BM_LOG_WARN("aiv_udma path unavailable on lane because queues alias, rankId=" << rankId_
                            << ", peerRank=" << peer << ", pathId=" << path.id << ", lane=" << lane);
                        continue;
                    }
                    if (lane == 0) {
                        BM_LOG_ERROR("aiv_udma ambiguous primary queue resources, rankId=" << rankId_
                            << ", peerRank=" << peer << ", cqSlot=" << cqBuffer << ", doorbellSlot=" << cqDoorbell);
                        return BM_INVALID_PARAM;
                    }
                    if (lane < info.activeLanes) {
                        BM_LOG_WARN("aiv_udma disabling parallel lanes because primary queues alias, rankId=" << rankId_
                            << ", peerRank=" << peer << ", lane=" << lane);
                        info.activeLanes = 1;
                    }
                    continue;
                }

                FillMemInfo(sqCtx, remoteBuf, mem[slot]);
                mem[slot].pathWeight = path.weight;
                mem[slot].peerPathCount = static_cast<uint32_t>(paths.size());
                const uint64_t peerLane = static_cast<uint64_t>(peer) * info.qpNum + lane;
                const auto [first, unique] = peerLaneCqs.emplace((peerLane << 32U) | cqBuffer, slot);
                if (!unique) {
                    cq[first->second].sharedByPeerPaths = 1U;
                    cq[slot].sharedByPeerPaths = 1U;
                }
                const auto offset = static_cast<uint64_t>(slot) * URMA_EID_RAW_SIZE;
                std::memcpy(eids + offset, sqCtx.contextInfo.ubJfs.remoteEID, URMA_EID_RAW_SIZE);
                mem[slot].eidAddr = offset;
            }
        }
    }
    return BM_OK;
}

void AivUdmaTransportManager::RestoreQueueCursors(AivUdmaInfo &info, const AivUdmaInfo &previous) const
{
    auto old = previous;
    const uint64_t slots = static_cast<uint64_t>(rankCount_) * pathCapacity_ * channelCount_;
    SetUdmaInfoSectionPtrs(old, &previous, slots);
    auto *sq = reinterpret_cast<UdmaWqCtx *>(info.table.sqPtr);
    auto *cq = reinterpret_cast<UdmaCqCtx *>(info.table.scqPtr);
    const auto *oldSq = reinterpret_cast<const UdmaWqCtx *>(old.table.sqPtr);
    const auto *oldCq = reinterpret_cast<const UdmaCqCtx *>(old.table.scqPtr);
    std::unordered_map<uint64_t, uint32_t> cqTails;
    for (uint64_t i = 0; i < slots; ++i) {
        if (oldCq[i].bufAddr != 0 && oldCq[i].ownerSlot == i) {
            cqTails.emplace(oldCq[i].bufAddr, oldCq[i].tail);
        }
    }
    for (uint64_t i = 0; i < slots; ++i) {
        if (sq[i].bufAddr != 0 && sq[i].bufAddr == oldSq[i].bufAddr && sq[i].wqn == oldSq[i].wqn) {
            sq[i].head = oldSq[i].head;
            sq[i].tail = oldSq[i].tail;
            sq[i].wqeCnt = oldSq[i].wqeCnt;
        }
        const auto tail = cqTails.find(cq[i].bufAddr);
        if (cq[i].ownerSlot == i && tail != cqTails.end()) {
            cq[i].tail = tail->second;
        }
    }
}

Result AivUdmaTransportManager::BuildUdmaInfoBlob()
{
    auto ret = ReserveScratchBuffers();
    if (ret != BM_OK) {
        return ret;
    }
    const uint64_t slots = static_cast<uint64_t>(rankCount_) * pathCapacity_ * channelCount_;
    const uint64_t memBytes = sizeof(UdmaUbmemInfo) * slots;
    const uint64_t lockBytes = channelCount_ * UDMA_CACHE_LINE_BYTES;
    const uint64_t eidOffset = sizeof(AivUdmaInfo) + slots * 2U * (sizeof(UdmaWqCtx) + sizeof(UdmaCqCtx)) +
        (memBytes + UDMA_CACHE_LINE_BYTES - 1) / UDMA_CACHE_LINE_BYTES * UDMA_CACHE_LINE_BYTES + lockBytes;
    const uint64_t bytes = eidOffset + slots * URMA_EID_RAW_SIZE;
    std::vector<uint8_t> hostBlob(bytes, 0);
    auto *info = reinterpret_cast<AivUdmaInfo *>(hostBlob.data());
    info->qpNum = channelCount_;
    info->pathCapacity = pathCapacity_;
    info->magic = UDMA_INFO_MAGIC;
    SetUdmaInfoSectionPtrs(*info, info, slots);

    ret = PopulateQueueContexts(*info, hostBlob.data() + eidOffset);
    if (ret != BM_OK) {
        return ret;
    }
    // Rank changes occur with the data plane quiesced. Live hardware rings keep their cursors.
    std::vector<uint8_t> previous;
    if (udmaInfoSize_ != 0) {
        previous.resize(bytes);
        ret = CopyFromDevice(previous.data(), bytes, reinterpret_cast<uint64_t>(udmaInfoDev_),
                             "previous UDMA context", rankId_);
        if (ret != BM_OK) {
            return ret;
        }
        RestoreQueueCursors(*info, *reinterpret_cast<const AivUdmaInfo *>(previous.data()));
    }
    std::memcpy(reinterpret_cast<void *>(info->table.rqPtr), reinterpret_cast<void *>(info->table.sqPtr),
                sizeof(UdmaWqCtx) * slots);
    std::memcpy(reinterpret_cast<void *>(info->table.rcqPtr), reinterpret_cast<void *>(info->table.scqPtr),
                sizeof(UdmaCqCtx) * slots);

    ret = AllocAndClearDeviceBuf(udmaInfoDev_, bytes, "udma info");
    if (ret != BM_OK) {
        return ret;
    }
    auto *mem = reinterpret_cast<UdmaUbmemInfo *>(info->table.memPtr);
    const uint64_t eidBase = reinterpret_cast<uint64_t>(udmaInfoDev_) + eidOffset;
    for (uint64_t slot = 0; slot < slots; ++slot) {
        if (mem[slot].len != 0) {
            mem[slot].eidAddr += eidBase;
        }
    }
    SetUdmaInfoSectionPtrs(*info, udmaInfoDev_, slots);
    ret = DlAclApi::AclrtMemcpy(udmaInfoDev_, bytes, hostBlob.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aiv_udma context copy failed, rankId=" << rankId_ << ", ret=" << ret);
        if (!previous.empty()) {
            const auto restore = DlAclApi::AclrtMemcpy(udmaInfoDev_, bytes, previous.data(), bytes,
                                                       ACL_MEMCPY_HOST_TO_DEVICE);
            if (restore != BM_OK) {
                BM_LOG_ERROR("aiv_udma context restore failed, rankId=" << rankId_ << ", ret=" << restore);
            }
        }
        return ret;
    }
    udmaInfoSize_ = bytes;
    BM_LOG_INFO("aiv_udma queue table ready, rankId=" << rankId_ << ", qpNum=" << info->qpNum
        << ", activeLanes=" << info->activeLanes << ", pathCapacity=" << info->pathCapacity);
    return BM_OK;
}

Result AivUdmaTransportManager::Prepare(const HybmTransPrepareOptions &options)
{
    std::lock_guard<std::mutex> guard(mutex_);
    BM_ASSERT_LOG_AND_RETURN(opened_, "aiv_udma not opened", BM_NOT_INITIALIZED);
    std::vector<uint32_t> created;
    const auto rollback = [&](Result ret) {
        for (auto peer : created) {
            RemoveRankLocked(peer);
        }
        if (udmaInfoSize_ == 0) {
            FreeDeviceInfo();
        }
        return ret;
    };
    for (const auto &item : options.options) {
        const uint32_t peerRank = item.first;
        if (peerRank >= rankCount_) {
            BM_LOG_ERROR("aiv_udma Prepare invalid peerRank=" << peerRank << ", rankCount=" << rankCount_);
            return rollback(BM_INVALID_PARAM);
        }
        if (peerRank == rankId_) {
            continue;
        }
        std::vector<PeerPath> paths;
        uint32_t channels = 0;
        auto ret = SelectPeerPaths(item.second.privateData, peerRank, paths, channels);
        if (ret != BM_OK) {
            return rollback(ret);
        }
        auto [it, inserted] = peers_.try_emplace(peerRank);
        auto &state = it->second;
        if (!inserted) {
            const bool samePaths = std::equal(state.paths.begin(), state.paths.end(), paths.begin(), paths.end(),
                [channels](const PeerPath &a, const PeerPath &b) {
                    return a.id == b.id && a.localEid == b.localEid && a.weight == b.weight &&
                        a.channels.size() == channels && std::memcmp(&a.remote, &b.remote, sizeof(a.remote)) == 0;
                });
            if (samePaths) {
                continue;
            }
            BM_LOG_ERROR("aiv_udma peer paths or lane count changed, peerRank=" << peerRank
                << ", oldPaths=" << state.paths.size() << ", paths=" << paths.size() << ", lanes=" << channels);
            return rollback(BM_INVALID_PARAM);
        }
        created.push_back(peerRank);
        state.paths = std::move(paths);
        const bool named = channels > 1 || state.paths.size() > 1;
        for (auto &path : state.paths) {
            ret = CreatePathChannels(peerRank, named, channels, path);
            if (ret != BM_OK) {
                return rollback(ret);
            }
        }
    }
    // Drive every peer's handshake together, including peers visited in a different order on the other rank.
    const auto ready = WaitForChannelsReady(created);
    if (ready != BM_OK) {
        return rollback(ready);
    }
    if (udmaInfoSize_ == 0 || !created.empty()) {
        const auto ret = BuildUdmaInfoBlob();
        if (ret != BM_OK) {
            return rollback(ret);
        }
    }
    connected_ = true;
    return BM_OK;
}

Result AivUdmaTransportManager::RemoveRankLocked(uint32_t rankId)
{
    auto it = peers_.find(rankId);
    if (it == peers_.end()) {
        return BM_OK;
    }
    DestroyPeerChannels(rankId, it->second);
    peers_.erase(it);
    return BM_OK;
}

Result AivUdmaTransportManager::RemoveRanks(const std::vector<uint32_t> &removedRanks)
{
    std::lock_guard<std::mutex> guard(mutex_);
    std::vector<decltype(peers_)::node_type> removed;
    for (auto rankId : removedRanks) {
        auto peer = peers_.extract(rankId);
        if (!peer.empty()) {
            removed.push_back(std::move(peer));
        }
    }
    if (!removed.empty() && udmaInfoDev_ != nullptr) {
        const auto ret = BuildUdmaInfoBlob();
        if (ret != BM_OK) {
            for (auto &peer : removed) {
                peers_.insert(std::move(peer));
            }
            BM_LOG_ERROR("aiv_udma RemoveRanks context update failed, rankId=" << rankId_ << ", ret=" << ret);
            return ret;
        }
    }
    for (auto &peer : removed) {
        DestroyPeerChannels(peer.key(), peer.mapped());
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
    if (!opened_) {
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

void AivUdmaTransportManager::DestroyPeerChannels(uint32_t peer, PeerState &state)
{
    for (const auto &path : state.paths) {
        for (const auto &lane : path.channels) {
            if (lane.handle == 0) {
                continue;
            }
            const auto ret = DlHcommApi::HcommChannelDestroy(&lane.handle, 1);
            if (ret != BM_OK) {
                BM_LOG_ERROR("aiv_udma HcommChannelDestroy failed, peerRank=" << peer << ", pathId=" << path.id
                    << ", channel=" << lane.handle << ", ret=" << ret);
            }
        }
    }
}

void AivUdmaTransportManager::DestroyChannels()
{
    for (auto &entry : peers_) {
        DestroyPeerChannels(entry.first, entry.second);
    }
    peers_.clear();
}

void AivUdmaTransportManager::FreeDeviceInfo()
{
    if (udmaInfoDev_ != nullptr) {
        (void)DlAclApi::AclrtFree(udmaInfoDev_);
        udmaInfoDev_ = nullptr;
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

void AivUdmaTransportManager::UnregisterLocalMr(uint64_t addr, const LocalMr &mr) const
{
    const auto unregisterAt = [addr](EndpointHandle endpoint, HcommMemHandle handle) {
        auto ret = DlHcommApi::HcommMemUnreg(endpoint, handle);
        if (ret != BM_OK) {
            BM_LOG_ERROR("aiv_udma HcommMemUnreg failed, addr=0x" << std::hex << addr << ", ret=" << std::dec << ret);
        }
    };
    if (mr.handle != nullptr) {
        unregisterAt(localEndpoint_, mr.handle);
    }
    for (const auto &entry : mr.pathHandles) {
        unregisterAt(entry.first, entry.second);
    }
}

void AivUdmaTransportManager::CleanupResources()
{
    DestroyChannels();
    FreeDeviceInfo();
    for (const auto &entry : localRegistrations_) {
        UnregisterLocalMr(entry.first, entry.second);
    }
    localRegistrations_.clear();
    const auto destroy = [this](EndpointHandle endpoint) {
        auto ret = DlHcommApi::HcommEndpointDestroy(endpoint);
        if (ret != BM_OK) {
            BM_LOG_ERROR("aiv_udma HcommEndpointDestroy failed, rankId=" << rankId_ << ", ret=" << ret);
        }
    };
    if (localEndpoint_ != nullptr) {
        destroy(localEndpoint_);
        localEndpoint_ = nullptr;
    }
    for (const auto &entry : pathEndpoints_) {
        destroy(entry.second);
    }
    pathEndpoints_.clear();
    localPaths_.clear();
    connected_ = false;
}

} // namespace device
} // namespace transport
} // namespace mf
} // namespace ock
