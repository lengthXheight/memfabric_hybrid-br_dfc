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

#ifndef MF_HYBRID_AIV_UDMA_TRANSPORT_MANAGER_H
#define MF_HYBRID_AIV_UDMA_TRANSPORT_MANAGER_H

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "aiv_udma_def.h"
#include "aiv_udma_hcomm_compat.h"
#include "dl_hcomm_api.h"
#include "hybm_transport_manager.h"
#include "urma_topo_def.h"

namespace ock {
namespace mf {
namespace transport {
namespace device {

// Serialized endpoint descriptor header for TransportPrivateData exchange.
// Mirrors DeviceUrmaTransportManager's UrmaPrivateDataDesc so the same
// store-and-forward mechanism can be reused.
constexpr uint32_t AIV_UDMA_PRIVATE_DATA_MAGIC = 0xA5FAC00DU;
constexpr uint16_t AIV_UDMA_PRIVATE_DATA_VERSION = 1U;
constexpr uint32_t AIV_UDMA_PATH_DATA_VERSION = 2U;

struct AivUdmaPrivateDataDesc {
    uint32_t magic{AIV_UDMA_PRIVATE_DATA_MAGIC};
    uint16_t version{AIV_UDMA_PRIVATE_DATA_VERSION};
    uint16_t payloadLen{0};
};

// Local EID + location info, exchanged via TransportPrivateData.
struct AivUdmaEndpointDesc {
    uint32_t devPhyId{0};
    uint32_t superDevId{0};
    uint32_t serverIdx{0};
    uint32_t superPodIdx{0};
    uint8_t eid[COMM_ADDR_EID_LEN]{};
};

struct AivUdmaPathData {
    uint32_t version{AIV_UDMA_PATH_DATA_VERSION};
    AivUrmaLinkPolicy policy{AivUrmaLinkPolicy::ALL};
    uint32_t pathCount{0};
    uint32_t channelCount{1};
};

// Lane cap: the EP = AIV-core dispatch gives every core its own channel/queue (lane = coreIdx), up to EP 64.
// The default stays at 4 lanes per peer until larger counts are validated on hardware.
constexpr uint32_t AIV_UDMA_MAX_CHANNELS = 64U;
constexpr uint32_t AIV_UDMA_DEFAULT_CHANNELS = 4U;

class AivUdmaTransportManager final : public TransportManager {
public:
    AivUdmaTransportManager() = default;
    ~AivUdmaTransportManager() override;

    // Lifecycle
    Result OpenDevice(const TransportOptions &options) override;
    Result CloseDevice() override;

    // Memory registration
    Result RegisterMemoryRegion(const TransportMemoryRegion &mr) override;
    Result UnregisterMemoryRegion(uint64_t addr) override;
    bool QueryHasRegistered(uint64_t addr, uint64_t size) override;
    Result QueryMemoryKey(uint64_t addr, TransportMemoryKey &key) override;
    void UpdateMemoryKey(TransportMemoryKey &key, void *addr) override;

    // Prepare / connect
    Result Prepare(const HybmTransPrepareOptions &options) override;
    Result RemoveRanks(const std::vector<uint32_t> &removedRanks) override;
    Result UpdateRankOptions(const HybmTransPrepareOptions &options) override;

    // Info accessors
    const std::string &GetNic() const override;
    const TransportPrivateData GetPrivateData() const override;
    const void *GetQpInfo() const override;

    // Data transfer (not supported — AIV cores drive UDMA directly)
    Result ReadRemote(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size) override;
    Result WriteRemote(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size) override;
    Result ReadRemoteAsync(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size) override;
    Result WriteRemoteAsync(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size) override;
    Result WriteRemoteBatchAsync(uint32_t rankId, const CopyDescriptor &descriptor) override;
    Result ReadRemoteBatchAsync(uint32_t rankId, const CopyDescriptor &descriptor) override;
    Result TransferRemoteBatchAsync(const hybm_batch_copy_params &params, hybm_data_copy_direction direction,
                                    const RankGroupMap &groupMap, std::vector<uint32_t> &localIndices,
                                    RankGroupMap &unregisteredGroups, std::set<uint32_t> &batchRanks) override;
    Result Synchronize(uint32_t rankId) override;

private:
    struct LaneChannel {
        ChannelHandle handle{0};
        std::string name;
    };

    struct PeerPath {
        uint64_t id{0};
        AivUrmaPathType type{AivUrmaPathType::LEGACY};
        uint32_t weight{1};
        EndpointHandle endpoint{nullptr};
        std::array<uint8_t, COMM_ADDR_EID_LEN> localEid{};
        AivUdmaEndpointDesc remote{};
        std::vector<LaneChannel> channels;
    };

    struct PeerState {
        std::vector<PeerPath> paths;
    };

    // Local memory registration record
    struct LocalMr {
        uint64_t addr{0};
        uint64_t size{0};
        HcommMemHandle handle{nullptr};
        std::vector<std::pair<EndpointHandle, HcommMemHandle>> pathHandles;
    };

    // Build local EID endpoint descriptor and create HCOMM endpoint.
    Result BuildLocalEndpointDesc(AivUdmaEndpointDesc &desc);
    Result CreateLocalEndpoint(const AivUdmaEndpointDesc &desc, EndpointHandle &endpoint);
    Result OpenLocalEndpoints();
    Result ReadLinkPolicy();
    Result ReadChannelCount();
    Result ResolvePhyDeviceId();
    void UnregisterLocalMr(uint64_t addr, const LocalMr &mr) const;

    // Set once the entity has wired every rank; kept for the lifecycle assertions in OpenDevice/CloseDevice.
    bool connected_{false};

    // Serialize/parse endpoint desc to/from TransportPrivateData.
    void SerializePrivateData(const AivUdmaEndpointDesc &desc, TransportPrivateData &out) const;
    Result ParsePrivateData(const TransportPrivateData &pd, AivUdmaEndpointDesc &out) const;
    Result SelectPeerPaths(const TransportPrivateData &pd, uint32_t peerRank, std::vector<PeerPath> &paths,
                           uint32_t &channels) const;

    Result CreatePathChannels(uint32_t peerRank, bool named, uint32_t channels, PeerPath &path);
    Result WaitForChannelsReady(const std::vector<uint32_t> &peers) const;

    // Read HCOMM channel contexts from device memory.
    Result ReadChannelContexts(ChannelHandle channel, uint32_t peerRank, SqContext &sqCtx, CqContext &cqCtx,
                               RegedBufferEntity &remoteBuf) const;
    Result CopyFromDevice(void *dst, uint64_t size, uint64_t devAddr, const char *name, uint32_t peerRank) const;

    // Build the UDMA info blob from per-peer contexts and copy to device.
    Result BuildUdmaInfoBlob();
    void FillWqCtx(const SqContext &sqCtx, uint32_t dstPe, UdmaWqCtx &dst) const;
    void FillCqCtx(const CqContext &cqCtx, UdmaCqCtx &dst) const;
    void FillMemInfo(const SqContext &sqCtx, const RegedBufferEntity &remoteBuf, UdmaUbmemInfo &dst) const;
    void SetUdmaInfoSectionPtrs(AivUdmaInfo &info, const void *base, uint64_t slots) const;
    Result PopulateQueueContexts(AivUdmaInfo &info, uint8_t *eids) const;
    void RestoreQueueCursors(AivUdmaInfo &info, const AivUdmaInfo &previous) const;

    // Allocate per-peer AMO scratch buffers.
    Result ReserveScratchBuffers();

    // Resource cleanup.
    void DestroyChannels();
    void DestroyPeerChannels(uint32_t peer, PeerState &state);
    void FreeDeviceInfo();
    void CleanupResources();
    Result RemoveRankLocked(uint32_t rankId);

private:
    mutable std::mutex mutex_{};
    bool opened_{false};
    uint32_t rankId_{0};
    uint32_t rankCount_{0};
    uint32_t userDeviceId_{0};
    uint32_t phyDeviceId_{0};
    uint32_t sdid_{0};
    uint32_t serverId_{0};
    uint32_t superPodId_{0};

    EndpointHandle localEndpoint_{nullptr};
    AivUdmaEndpointDesc localEndpointDesc_{};
    AivUrmaLinkPolicy linkPolicy_{AivUrmaLinkPolicy::ALL};
    uint32_t channelCount_{1};
    uint32_t pathCapacity_{1};
    std::vector<AivUrmaTopoPath> localPaths_{};
    std::map<std::array<uint8_t, COMM_ADDR_EID_LEN>, EndpointHandle> pathEndpoints_{};

    // addr -> local memory registration
    std::map<uint64_t, LocalMr> localRegistrations_{};
    // peerRank -> peer state
    std::unordered_map<uint32_t, PeerState> peers_{};

    // Device-side UDMA info blob (AivUdmaInfo + per-slot WQ/CQ/Mem arrays)
    void *udmaInfoDev_{nullptr};
    uint64_t udmaInfoSize_{0};
    // Per-peer AMO scratch buffers
    std::vector<void *> amoBuffers_{};
};

} // namespace device
} // namespace transport
} // namespace mf
} // namespace ock

#endif // MF_HYBRID_AIV_UDMA_TRANSPORT_MANAGER_H
