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

#include "aiv_udma_sdk_channel.h"

#include <cstring>

#ifdef HYBM_AIV_UDMA_SDK_HEADER
#include HYBM_AIV_UDMA_SDK_HEADER
#endif

#include "aiv_udma_transport_manager.h"
#include "hybm_logger.h"

namespace ock::mf::transport::device {

int32_t CreateAivUdmaSdkChannel([[maybe_unused]] void *endpoint, [[maybe_unused]] const AivUdmaEndpointDesc &remote,
                               [[maybe_unused]] bool client, [[maybe_unused]] const char *channelName,
                               [[maybe_unused]] uint64_t &channel)
{
#ifdef HYBM_AIV_UDMA_SDK_HEADER
    const auto create = reinterpret_cast<decltype(&::HcommChannelCreate)>(DlHcommApi::GetChannelCreateSymbol());
    if (create == nullptr) {
        BM_LOG_ERROR("HcommChannelCreate is unavailable, channelName=" << channelName);
        return BM_UNDER_API_UNLOAD;
    }

    ::HcommChannelDesc desc{};
    auto ret = ::HcommChannelDescInit(&desc, 1U);
    if (ret != 0) {
        BM_LOG_ERROR("HcommChannelDescInit failed, channelName=" << channelName << ", ret=" << ret);
        return ret;
    }
    auto &remoteEndpoint = desc.remoteEndpoint;
    remoteEndpoint.protocol = ::COMM_PROTOCOL_UBC_CTP;
    remoteEndpoint.commAddr.type = ::COMM_ADDR_TYPE_EID;
    static_assert(sizeof(remoteEndpoint.commAddr.eid) == sizeof(remote.eid), "HCOMM EID size mismatch");
    std::memcpy(remoteEndpoint.commAddr.eid, remote.eid, sizeof(remote.eid));
    remoteEndpoint.loc.locType = ::ENDPOINT_LOC_TYPE_DEVICE;
    remoteEndpoint.loc.device.devPhyId = remote.devPhyId;
    remoteEndpoint.loc.device.superDevId = remote.superDevId;
    remoteEndpoint.loc.device.serverIdx = remote.serverIdx;
    remoteEndpoint.loc.device.superPodIdx = remote.superPodIdx;
    desc.notifyNum = 0;
    desc.exchangeAllMems = true;
    desc.role = client ? ::HCOMM_SOCKET_ROLE_CLIENT : ::HCOMM_SOCKET_ROLE_SERVER;
    constexpr uint32_t AIV_UDMA_QOS = 4U;
    desc.qos = AIV_UDMA_QOS;
    desc.channelName = channelName;
    BM_LOG_DEBUG("Creating HCOMM AIV channel, channelName=" << channelName << ", ABI=" << desc.header.version
                 << ", descriptorSize=" << desc.header.size << " bytes");
    return create(endpoint, ::COMM_ENGINE_AIV, &desc, 1U, &channel);
#else
    BM_LOG_ERROR("HcommChannelCreate requires a CANN SDK with named AIV channels, channelName=" << channelName);
    return BM_NOT_SUPPORTED;
#endif
}

} // namespace ock::mf::transport::device
