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

#include <cstring>
#include <unordered_set>
#include <vector>

#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>

#define private   public
#define protected public
#include "device/aiv_udma/aiv_udma_transport_manager.h"
#include "device/aiv_udma/aiv_udma_sdk_channel.h"
#include "device/urma/device_urma_eid_reader.h"
#include "dl_acl_api.h"
#include "dl_hcomm_api.h"
#include "dl_rt_api.h"
#include "hybm_transport_common.h"
#undef private
#undef protected

using namespace ock::mf;
using namespace ock::mf::transport;
using namespace ock::mf::transport::device;

namespace {
const EndpointHandle MOCK_ENDPOINT = reinterpret_cast<EndpointHandle>(0xA501UL);
const HcommMemHandle MOCK_MEM_HANDLE = reinterpret_cast<HcommMemHandle>(0xA502UL);
constexpr ChannelHandle MOCK_CHANNEL = 0xA503UL;
constexpr uint64_t MOCK_LOCAL_ADDR = 0x100000UL;
constexpr uint64_t MOCK_SIZE = 0x1000UL;
constexpr uint32_t MOCK_RANK_ID = 0U;
constexpr uint32_t MOCK_RANK_COUNT = 2U;
constexpr uint32_t MOCK_PEER_RANK = 1U;
constexpr uint32_t MOCK_PHY_DEVICE_ID = 2U;
constexpr uint32_t MOCK_SDID = 3U;
constexpr uint32_t MOCK_SERVER_ID = 4U;
constexpr uint32_t MOCK_SUPER_POD_ID = 5U;

// Tracks host-allocated buffers returned by MockAclrtMallocOk so that
// MockAclrtMemcpySafe can distinguish them from fake device addresses.
std::unordered_set<void *> &MockDevicePtrs()
{
    static std::unordered_set<void *> ptrs;
    return ptrs;
}

struct MockcppScope {
    ~MockcppScope()
    {
        GlobalMockObject::reset();
    }
};

struct DlHcommApiFnGuard {
    hcommEndpointCreateFunc oldEndpointCreate{DlHcommApi::gHcommEndpointCreate};
    hcommEndpointDestroyFunc oldEndpointDestroy{DlHcommApi::gHcommEndpointDestroy};
    hcommMemRegFunc oldMemReg{DlHcommApi::gHcommMemReg};
    hcommMemUnregFunc oldMemUnreg{DlHcommApi::gHcommMemUnreg};
    hcommChannelDestroyFunc oldChannelDestroy{DlHcommApi::gHcommChannelDestroy};
    hcommChannelGetStatusFunc oldChannelGetStatus{DlHcommApi::gHcommChannelGetStatus};

    ~DlHcommApiFnGuard()
    {
        DlHcommApi::gHcommEndpointCreate = oldEndpointCreate;
        DlHcommApi::gHcommEndpointDestroy = oldEndpointDestroy;
        DlHcommApi::gHcommMemReg = oldMemReg;
        DlHcommApi::gHcommMemUnreg = oldMemUnreg;
        DlHcommApi::gHcommChannelDestroy = oldChannelDestroy;
        DlHcommApi::gHcommChannelGetStatus = oldChannelGetStatus;
    }
};

struct DlAclApiFnGuard {
    aclrtGetDeviceFunc oldGetDevice{DlAclApi::pAclrtGetDevice};
    aclrtGetPhyDevIdByLogicDevIdFunc oldGetPhyDevId{DlAclApi::pAclrtGetPhyDevIdByLogicDevId};
    rtGetDeviceInfoFunc oldRtGetDeviceInfo{DlAclApi::pRtGetDeviceInfo};
    aclrtMallocFunc oldMalloc{DlAclApi::pAclrtMalloc};
    aclrtFreeFunc oldFree{DlAclApi::pAclrtFree};
    aclrtMemcpyFunc oldMemcpy{DlAclApi::pAclrtMemcpy};
    aclrtMemsetFunc oldMemset{DlAclApi::pAclrtMemset};

    ~DlAclApiFnGuard()
    {
        DlAclApi::pAclrtGetDevice = oldGetDevice;
        DlAclApi::pAclrtGetPhyDevIdByLogicDevId = oldGetPhyDevId;
        DlAclApi::pRtGetDeviceInfo = oldRtGetDeviceInfo;
        DlAclApi::pAclrtMalloc = oldMalloc;
        DlAclApi::pAclrtFree = oldFree;
        DlAclApi::pAclrtMemcpy = oldMemcpy;
        DlAclApi::pAclrtMemset = oldMemset;
        MockDevicePtrs().clear();
    }
};

ock::mf::Result MockGetDeviceUrmaEid(uint32_t phyDeviceId, uint32_t rankId,
                                     std::array<uint8_t, COMM_ADDR_EID_LEN> &eidData)
{
    EXPECT_EQ(phyDeviceId, MOCK_PHY_DEVICE_ID);
    EXPECT_EQ(rankId, MOCK_RANK_ID);
    for (uint32_t i = 0; i < COMM_ADDR_EID_LEN; ++i) {
        eidData[i] = static_cast<uint8_t>(0xE0U + i);
    }
    return BM_OK;
}

ock::mf::Result MockGetDeviceUrmaEidFail(uint32_t, uint32_t, std::array<uint8_t, COMM_ADDR_EID_LEN> &)
{
    return BM_ERROR;
}

int32_t MockAclrtGetDevice(int32_t *deviceId)
{
    EXPECT_NE(deviceId, nullptr);
    *deviceId = 0;
    return BM_OK;
}

int32_t MockAclrtGetDeviceFail(int32_t *)
{
    return BM_ERROR;
}

int32_t MockAclrtGetPhyDevId(const int32_t logicDevId, int32_t *const phyDevId)
{
    EXPECT_EQ(logicDevId, 0);
    *phyDevId = static_cast<int32_t>(MOCK_PHY_DEVICE_ID);
    return BM_OK;
}

int32_t MockAclrtGetPhyDevIdFail(const int32_t, int32_t *const)
{
    return BM_ERROR;
}

int32_t MockRtGetDeviceInfo(uint32_t deviceId, int32_t moduleType, int32_t infoType, int64_t *val)
{
    EXPECT_EQ(deviceId, 0U);
    EXPECT_EQ(moduleType, 0);
    if (infoType == INFO_TYPE_SDID) {
        *val = MOCK_SDID;
    } else if (infoType == INFO_TYPE_SERVER_ID) {
        *val = MOCK_SERVER_ID;
    } else if (infoType == INFO_TYPE_SUPER_POD_ID) {
        *val = MOCK_SUPER_POD_ID;
    } else {
        return BM_INVALID_PARAM;
    }
    return BM_OK;
}

int32_t MockRtGetDeviceInfoFail(uint32_t, int32_t, int32_t, int64_t *)
{
    return BM_ERROR;
}

int32_t MockHcommEndpointCreate(const EndpointDesc *endpoint, EndpointHandle *endpointHandle)
{
    EXPECT_EQ(endpoint->protocol, COMM_PROTOCOL_UBC_CTP);
    EXPECT_EQ(endpoint->commAddr.type, COMM_ADDR_TYPE_EID);
    EXPECT_EQ(endpoint->loc.locType, ENDPOINT_LOC_TYPE_DEVICE);
    EXPECT_EQ(endpoint->loc.device.devPhyId, MOCK_PHY_DEVICE_ID);
    *endpointHandle = MOCK_ENDPOINT;
    return BM_OK;
}

int32_t MockHcommEndpointCreateFail(const EndpointDesc *, EndpointHandle *)
{
    return BM_ERROR;
}

int32_t MockHcommEndpointDestroy(EndpointHandle endpoint)
{
    EXPECT_EQ(endpoint, MOCK_ENDPOINT);
    return BM_OK;
}

int32_t MockHcommMemReg(EndpointHandle endpoint, const char *, const HcommCommMem *mem, HcommMemHandle *memHandle)
{
    EXPECT_EQ(endpoint, MOCK_ENDPOINT);
    EXPECT_EQ(mem->addr, reinterpret_cast<void *>(MOCK_LOCAL_ADDR));
    EXPECT_EQ(mem->size, MOCK_SIZE);
    *memHandle = MOCK_MEM_HANDLE;
    return BM_OK;
}

int32_t MockHcommMemRegFail(EndpointHandle, const char *, const HcommCommMem *, HcommMemHandle *)
{
    return BM_ERROR;
}

int32_t MockHcommMemUnreg(EndpointHandle endpoint, HcommMemHandle memHandle)
{
    EXPECT_EQ(endpoint, MOCK_ENDPOINT);
    EXPECT_EQ(memHandle, MOCK_MEM_HANDLE);
    return BM_OK;
}

int32_t MockHcommChannelCreate(EndpointHandle endpoint, const AivUdmaEndpointDesc &, bool, const char *name,
                               uint64_t &channel)
{
    EXPECT_EQ(endpoint, MOCK_ENDPOINT);
    EXPECT_NE(name, nullptr);
    channel = MOCK_CHANNEL;
    return BM_OK;
}

int32_t MockHcommChannelCreateFail(EndpointHandle, const AivUdmaEndpointDesc &, bool, const char *, uint64_t &)
{
    return BM_ERROR;
}

int32_t MockHcommChannelGetStatusReady(const ChannelHandle *, uint32_t, int32_t *statusList)
{
    *statusList = HCOMM_CHANNEL_STATUS_READY;
    return BM_OK;
}

int32_t MockHcommChannelGetStatusFailed(const ChannelHandle *, uint32_t, int32_t *statusList)
{
    *statusList = HCOMM_CHANNEL_STATUS_FAILED;
    return BM_OK;
}

int32_t MockHcommChannelDestroy(const ChannelHandle *, uint32_t)
{
    return BM_OK;
}

int32_t MockAclrtMallocOk(void **ptr, size_t count, uint32_t)
{
    *ptr = std::malloc(count);
    if (*ptr != nullptr) {
        MockDevicePtrs().insert(*ptr);
    }
    return (*ptr == nullptr) ? BM_ERROR : BM_OK;
}

int32_t MockAclrtMallocFail(void **ptr, size_t, uint32_t)
{
    *ptr = nullptr;
    return BM_ERROR;
}

int32_t MockAclrtFreeOk(void *ptr)
{
    MockDevicePtrs().erase(ptr);
    std::free(ptr);
    return BM_OK;
}

// Safe memcpy mock: for DEVICE_TO_HOST, zero-fill dst when src is a fake device
// address (not registered via MockAclrtMallocOk). For HOST_TO_DEVICE, both dst
// and src are real host memory (dst from MockAclrtMallocOk), so memcpy is safe.
int32_t MockAclrtMemcpySafe(void *dst, size_t destMax, const void *src, size_t count, uint32_t kind)
{
    EXPECT_NE(dst, nullptr);
    EXPECT_LE(count, destMax);
    if (kind == ACL_MEMCPY_DEVICE_TO_HOST) {
        if (MockDevicePtrs().find(const_cast<void *>(src)) == MockDevicePtrs().end()) {
            std::memset(dst, 0, count);
            return BM_OK;
        }
    }
    std::memcpy(dst, src, count);
    return BM_OK;
}

int32_t MockAclrtMemcpyFail(void *, size_t, const void *, size_t, uint32_t)
{
    return BM_ERROR;
}

int32_t MockAclrtMemsetOk(void *dst, size_t, int32_t, size_t)
{
    EXPECT_NE(dst, nullptr);
    return BM_OK;
}

void InstallOpenDeviceMocks()
{
    DlHcommApi::gHcommEndpointCreate = MockHcommEndpointCreate;
    DlHcommApi::gHcommEndpointDestroy = MockHcommEndpointDestroy;
    DlHcommApi::gHcommMemReg = MockHcommMemReg;
    DlHcommApi::gHcommMemUnreg = MockHcommMemUnreg;
    DlAclApi::pAclrtGetDevice = MockAclrtGetDevice;
    DlAclApi::pAclrtGetPhyDevIdByLogicDevId = MockAclrtGetPhyDevId;
    DlAclApi::pRtGetDeviceInfo = MockRtGetDeviceInfo;
    DlAclApi::pAclrtMalloc = MockAclrtMallocOk;
    DlAclApi::pAclrtFree = MockAclrtFreeOk;
    DlAclApi::pAclrtMemcpy = MockAclrtMemcpySafe;
    DlAclApi::pAclrtMemset = MockAclrtMemsetOk;
}

TransportPrivateData MakePeerPrivateData(uint32_t peerPhyId)
{
    AivUdmaEndpointDesc desc{};
    desc.devPhyId = peerPhyId;
    desc.superDevId = MOCK_SDID;
    desc.serverIdx = MOCK_SERVER_ID;
    desc.superPodIdx = MOCK_SUPER_POD_ID;
    for (uint32_t i = 0; i < COMM_ADDR_EID_LEN; ++i) {
        desc.eid[i] = static_cast<uint8_t>(0xF0U + i);
    }
    TransportPrivateData data{};
    AivUdmaPrivateDataDesc header{};
    header.payloadLen = static_cast<uint16_t>(sizeof(AivUdmaEndpointDesc));
    auto *raw = reinterpret_cast<uint8_t *>(data.key.keys);
    std::memcpy(raw, &header, sizeof(AivUdmaPrivateDataDesc));
    std::memcpy(raw + sizeof(AivUdmaPrivateDataDesc), &desc, sizeof(AivUdmaEndpointDesc));
    return data;
}

TransportPrivateData MakeBadMagicPrivateData()
{
    TransportPrivateData data{};
    AivUdmaPrivateDataDesc header{};
    header.magic = 0xDEADDEADU;
    std::memcpy(data.key.keys, &header, sizeof(AivUdmaPrivateDataDesc));
    return data;
}

// Builds a HybmTransPrepareOptions with one peer (rank 1).
HybmTransPrepareOptions MakePrepareOptions()
{
    HybmTransPrepareOptions opts{};
    TransportRankPrepareInfo info{};
    info.privateData = MakePeerPrivateData(MOCK_PHY_DEVICE_ID);
    opts.options.emplace(MOCK_PEER_RANK, std::move(info));
    return opts;
}
} // namespace

// ============================================================================
// OpenDevice / CloseDevice
// ============================================================================

TEST(AivUdmaTransportManagerTest, OpenDeviceRejectsInvalidRankCount)
{
    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = 0;
    options.rankCount = 0;
    EXPECT_EQ(mgr.OpenDevice(options), BM_INVALID_PARAM);
    EXPECT_FALSE(mgr.opened_);
}

TEST(AivUdmaTransportManagerTest, OpenDeviceRejectsRankIdNotLessThanCount)
{
    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = 1;
    options.rankCount = 1;
    EXPECT_EQ(mgr.OpenDevice(options), BM_INVALID_PARAM);
    EXPECT_FALSE(mgr.opened_);
}

TEST(AivUdmaTransportManagerTest, OpenDeviceSucceedsAndIdempotent)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;

    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);
    EXPECT_TRUE(mgr.opened_);
    EXPECT_EQ(mgr.rankId_, MOCK_RANK_ID);
    EXPECT_EQ(mgr.rankCount_, MOCK_RANK_COUNT);
    EXPECT_EQ(mgr.phyDeviceId_, MOCK_PHY_DEVICE_ID);
    EXPECT_EQ(mgr.sdid_, MOCK_SDID);
    EXPECT_EQ(mgr.localEndpoint_, MOCK_ENDPOINT);

    EXPECT_EQ(mgr.OpenDevice(options), BM_OK);
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
    EXPECT_FALSE(mgr.opened_);
    EXPECT_EQ(mgr.localEndpoint_, nullptr);
}

TEST(AivUdmaTransportManagerTest, OpenDeviceFailsWhenGetDeviceFails)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    DlAclApi::pAclrtGetDevice = MockAclrtGetDeviceFail;

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    EXPECT_EQ(mgr.OpenDevice(options), BM_DL_FUNCTION_FAILED);
    EXPECT_FALSE(mgr.opened_);
}

TEST(AivUdmaTransportManagerTest, OpenDeviceFailsWhenGetPhyDevIdFails)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    DlAclApi::pAclrtGetPhyDevIdByLogicDevId = MockAclrtGetPhyDevIdFail;

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    EXPECT_EQ(mgr.OpenDevice(options), BM_DL_FUNCTION_FAILED);
    EXPECT_FALSE(mgr.opened_);
}

TEST(AivUdmaTransportManagerTest, OpenDeviceFailsWhenRtGetDeviceInfoFails)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    DlAclApi::pRtGetDeviceInfo = MockRtGetDeviceInfoFail;

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    EXPECT_EQ(mgr.OpenDevice(options), BM_DL_FUNCTION_FAILED);
    EXPECT_FALSE(mgr.opened_);
}

TEST(AivUdmaTransportManagerTest, OpenDeviceFailsWhenGetEidFails)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEidFail));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    EXPECT_EQ(mgr.OpenDevice(options), BM_ERROR);
    EXPECT_FALSE(mgr.opened_);
}

TEST(AivUdmaTransportManagerTest, OpenDeviceFailsWhenEndpointCreateFails)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    DlHcommApi::gHcommEndpointCreate = MockHcommEndpointCreateFail;
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    EXPECT_EQ(mgr.OpenDevice(options), BM_DL_FUNCTION_FAILED);
    EXPECT_FALSE(mgr.opened_);
    EXPECT_EQ(mgr.localEndpoint_, nullptr);
}

TEST(AivUdmaTransportManagerTest, CloseDeviceIsIdempotentWhenNotOpened)
{
    AivUdmaTransportManager mgr;
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
    EXPECT_FALSE(mgr.opened_);
}

// ============================================================================
// RegisterMemoryRegion / UnregisterMemoryRegion
// ============================================================================

TEST(AivUdmaTransportManagerTest, RegisterMemoryRegionRejectsWhenNotOpened)
{
    AivUdmaTransportManager mgr;
    TransportMemoryRegion mr{};
    mr.addr = MOCK_LOCAL_ADDR;
    mr.size = MOCK_SIZE;
    mr.flags = REG_MR_FLAG_HBM;
    EXPECT_EQ(mgr.RegisterMemoryRegion(mr), BM_NOT_INITIALIZED);
}

TEST(AivUdmaTransportManagerTest, RegisterMemoryRegionRejectsInvalidFlags)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);

    TransportMemoryRegion mr{};
    mr.addr = MOCK_LOCAL_ADDR;
    mr.size = MOCK_SIZE;
    mr.flags = 0;
    EXPECT_EQ(mgr.RegisterMemoryRegion(mr), BM_INVALID_PARAM);

    mr.flags = REG_MR_FLAG_HBM | REG_MR_FLAG_DRAM;
    EXPECT_EQ(mgr.RegisterMemoryRegion(mr), BM_INVALID_PARAM);
    EXPECT_TRUE(mgr.localRegistrations_.empty());
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
}

TEST(AivUdmaTransportManagerTest, RegisterMemoryRegionSucceedsAndIdempotent)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);

    TransportMemoryRegion mr{};
    mr.addr = MOCK_LOCAL_ADDR;
    mr.size = MOCK_SIZE;
    mr.flags = REG_MR_FLAG_HBM;
    EXPECT_EQ(mgr.RegisterMemoryRegion(mr), BM_OK);
    EXPECT_EQ(mgr.localRegistrations_.size(), 1U);
    EXPECT_EQ(mgr.localRegistrations_[MOCK_LOCAL_ADDR].handle, MOCK_MEM_HANDLE);

    EXPECT_EQ(mgr.RegisterMemoryRegion(mr), BM_OK);
    EXPECT_EQ(mgr.localRegistrations_.size(), 1U);
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
}

TEST(AivUdmaTransportManagerTest, RegisterMemoryRegionFailsWhenHcommMemRegFails)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    DlHcommApi::gHcommMemReg = MockHcommMemRegFail;
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);

    TransportMemoryRegion mr{};
    mr.addr = MOCK_LOCAL_ADDR;
    mr.size = MOCK_SIZE;
    mr.flags = REG_MR_FLAG_HBM;
    EXPECT_EQ(mgr.RegisterMemoryRegion(mr), BM_ERROR);
    EXPECT_TRUE(mgr.localRegistrations_.empty());
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
}

TEST(AivUdmaTransportManagerTest, UnregisterMemoryRegionRejectsUnknownAddr)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);
    EXPECT_EQ(mgr.UnregisterMemoryRegion(MOCK_LOCAL_ADDR), BM_INVALID_PARAM);
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
}

TEST(AivUdmaTransportManagerTest, UnregisterMemoryRegionSucceeds)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);

    TransportMemoryRegion mr{};
    mr.addr = MOCK_LOCAL_ADDR;
    mr.size = MOCK_SIZE;
    mr.flags = REG_MR_FLAG_DRAM;
    ASSERT_EQ(mgr.RegisterMemoryRegion(mr), BM_OK);
    EXPECT_EQ(mgr.UnregisterMemoryRegion(MOCK_LOCAL_ADDR), BM_OK);
    EXPECT_TRUE(mgr.localRegistrations_.empty());
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
}

// ============================================================================
// GetPrivateData / ParsePrivateData
// ============================================================================

TEST(AivUdmaTransportManagerTest, GetPrivateDataEmptyWhenNotOpened)
{
    AivUdmaTransportManager mgr;
    auto pd = mgr.GetPrivateData();
    AivUdmaPrivateDataDesc header{};
    std::memcpy(&header, pd.key.keys, sizeof(AivUdmaPrivateDataDesc));
    EXPECT_NE(header.magic, AIV_UDMA_PRIVATE_DATA_MAGIC);
}

TEST(AivUdmaTransportManagerTest, GetPrivateDataRoundTripsAfterOpen)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);

    auto pd = mgr.GetPrivateData();
    AivUdmaEndpointDesc parsed{};
    EXPECT_EQ(mgr.ParsePrivateData(pd, parsed), BM_OK);
    EXPECT_EQ(parsed.devPhyId, MOCK_PHY_DEVICE_ID);
    EXPECT_EQ(parsed.superDevId, MOCK_SDID);
    EXPECT_EQ(parsed.serverIdx, MOCK_SERVER_ID);
    EXPECT_EQ(parsed.superPodIdx, MOCK_SUPER_POD_ID);
    for (uint32_t i = 0; i < COMM_ADDR_EID_LEN; ++i) {
        EXPECT_EQ(parsed.eid[i], static_cast<uint8_t>(0xE0U + i));
    }
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
}

TEST(AivUdmaTransportManagerTest, ParsePrivateDataRejectsBadMagic)
{
    AivUdmaTransportManager mgr;
    auto pd = MakeBadMagicPrivateData();
    AivUdmaEndpointDesc parsed{};
    EXPECT_EQ(mgr.ParsePrivateData(pd, parsed), BM_INVALID_PARAM);
}

// ============================================================================
// Prepare (failure paths — channel creation and status)
// ============================================================================

TEST(AivUdmaTransportManagerTest, PrepareRejectsWhenNotOpened)
{
    AivUdmaTransportManager mgr;
    HybmTransPrepareOptions opts{};
    EXPECT_EQ(mgr.Prepare(opts), BM_NOT_INITIALIZED);
}

TEST(AivUdmaTransportManagerTest, PrepareRejectsInvalidPeerRank)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);

    HybmTransPrepareOptions opts{};
    TransportRankPrepareInfo info{};
    info.privateData = MakePeerPrivateData(MOCK_PHY_DEVICE_ID);
    opts.options.emplace(MOCK_RANK_COUNT + 10U, std::move(info));
    EXPECT_EQ(mgr.Prepare(opts), BM_INVALID_PARAM);
    EXPECT_TRUE(mgr.peers_.empty());
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
}

TEST(AivUdmaTransportManagerTest, PrepareRejectsBadPrivateData)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);

    HybmTransPrepareOptions opts{};
    TransportRankPrepareInfo info{};
    info.privateData = MakeBadMagicPrivateData();
    opts.options.emplace(MOCK_PEER_RANK, std::move(info));
    EXPECT_EQ(mgr.Prepare(opts), BM_INVALID_PARAM);
    EXPECT_TRUE(mgr.peers_.empty());
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
}

TEST(AivUdmaTransportManagerTest, PrepareFailsWhenChannelCreateFails)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&CreateAivUdmaSdkChannel).stubs().will(invoke(MockHcommChannelCreateFail));
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);

    EXPECT_EQ(mgr.Prepare(MakePrepareOptions()), BM_DL_FUNCTION_FAILED);
    EXPECT_TRUE(mgr.peers_.empty());
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
}

TEST(AivUdmaTransportManagerTest, PrepareFailsWhenChannelStatusFailed)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&CreateAivUdmaSdkChannel).stubs().will(invoke(MockHcommChannelCreate));
    DlHcommApi::gHcommChannelGetStatus = MockHcommChannelGetStatusFailed;
    DlHcommApi::gHcommChannelDestroy = MockHcommChannelDestroy;
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);

    EXPECT_EQ(mgr.Prepare(MakePrepareOptions()), BM_ERROR);
    EXPECT_TRUE(mgr.peers_.empty());
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
}

// When channel is created and ready, but BuildUdmaInfoBlob fails because the
// channel-entity read-back returns zeros (MockAclrtMemcpySafe zero-fills for
// fake device addresses), Prepare must roll back and report failure.
TEST(AivUdmaTransportManagerTest, PrepareFailsWhenChannelEntityInvalid)
{
    DlHcommApiFnGuard hguard;
    DlAclApiFnGuard aguard;
    MockcppScope mockcpp;
    InstallOpenDeviceMocks();
    MOCKER(&CreateAivUdmaSdkChannel).stubs().will(invoke(MockHcommChannelCreate));
    DlHcommApi::gHcommChannelGetStatus = MockHcommChannelGetStatusReady;
    DlHcommApi::gHcommChannelDestroy = MockHcommChannelDestroy;
    MOCKER(&ock::mf::transport::device::GetDeviceUrmaEid).stubs().will(invoke(MockGetDeviceUrmaEid));

    AivUdmaTransportManager mgr;
    TransportOptions options{};
    options.rankId = MOCK_RANK_ID;
    options.rankCount = MOCK_RANK_COUNT;
    ASSERT_EQ(mgr.OpenDevice(options), BM_OK);

    EXPECT_EQ(mgr.Prepare(MakePrepareOptions()), BM_ERROR);
    EXPECT_FALSE(mgr.connected_);
    EXPECT_EQ(mgr.udmaInfoDev_, nullptr);
    EXPECT_EQ(mgr.CloseDevice(), BM_OK);
}

// ============================================================================
TEST(AivUdmaTransportManagerTest, ChannelNameMatchesBothEndsAndSeparatesEntities)
{
    MockcppScope mockcpp;
    MOCKER(&CreateAivUdmaSdkChannel).stubs().will(invoke(MockHcommChannelCreate));
    AivUdmaTransportManager lower;
    lower.localEndpoint_ = MOCK_ENDPOINT;
    lower.rankId_ = 3;
    lower.entityId_ = 7;
    AivUdmaTransportManager upper;
    upper.localEndpoint_ = MOCK_ENDPOINT;
    upper.rankId_ = 8;
    upper.entityId_ = lower.entityId_;
    AivUdmaTransportManager::PeerState a{};
    AivUdmaTransportManager::PeerState b{};
    AivUdmaTransportManager::PeerState c{};
    ASSERT_EQ(lower.CreateChannelForPeer(upper.rankId_, {}, a), BM_OK);
    ASSERT_EQ(upper.CreateChannelForPeer(lower.rankId_, {}, b), BM_OK);
    EXPECT_EQ(a.channelName, b.channelName);
    ++upper.entityId_;
    ASSERT_EQ(upper.CreateChannelForPeer(lower.rankId_, {}, c), BM_OK);
    EXPECT_NE(a.channelName, c.channelName);
}

TEST(AivUdmaTransportManagerTest, UsesActualCqDepth)
{
    DlAclApiFnGuard aguard;
    DlAclApi::pAclrtMemcpy = MockAclrtMemcpySafe;
    AivUdmaTransportManager mgr;
    SqContext sq{};
    sq.contextInfo.ubJfs.sqDepth = UDMA_SQ_BASKBLK_CNT;
    CqContext cq{};
    cq.contextInfo.ubJfc.scqVa = MOCK_LOCAL_ADDR;
    cq.contextInfo.ubJfc.dbVa = MOCK_LOCAL_ADDR;
    cq.contextInfo.ubJfc.cqeSize = 64;
    RegedBufferEntity remote{};
    ChannelEntity entity{};
    entity.sqNum = 1;
    entity.cqNum = 1;
    entity.sqContextAddr = &sq;
    entity.cqContextAddr = &cq;
    entity.remoteBufferAddr = &remote;
    for (void *ptr : {static_cast<void *>(&entity), static_cast<void *>(&sq),
                      static_cast<void *>(&cq), static_cast<void *>(&remote)}) {
        MockDevicePtrs().insert(ptr);
    }
    const auto handle = reinterpret_cast<ChannelHandle>(&entity);
    SqContext sqOut{};
    CqContext cqOut{};
    RegedBufferEntity remoteOut{};
    for (uint32_t depth : {64U, 32768U}) {
        cq.contextInfo.ubJfc.cqDepth = depth;
        EXPECT_EQ(mgr.ReadChannelContexts(handle, MOCK_PEER_RANK, sqOut, cqOut, remoteOut), BM_OK);
        UdmaCqCtx device{};
        mgr.FillCqCtx(cqOut, device);
        EXPECT_EQ(device.depth, depth);
    }
    cq.contextInfo.ubJfc.cqDepth = 0;
    EXPECT_EQ(mgr.ReadChannelContexts(handle, MOCK_PEER_RANK, sqOut, cqOut, remoteOut), BM_ERROR);
    cq.contextInfo.ubJfc.cqDepth = 64;
    cq.contextInfo.ubJfc.scqVa = 0;
    EXPECT_EQ(mgr.ReadChannelContexts(handle, MOCK_PEER_RANK, sqOut, cqOut, remoteOut), BM_ERROR);
    for (void *ptr : {static_cast<void *>(&entity), static_cast<void *>(&sq),
                      static_cast<void *>(&cq), static_cast<void *>(&remote)}) {
        MockDevicePtrs().erase(ptr);
    }
}

// Data transfer stubs (must return BM_NOT_SUPPORTED)
// ============================================================================

TEST(AivUdmaTransportManagerTest, DataTransferMethodsReturnNotSupported)
{
    AivUdmaTransportManager mgr;
    CopyDescriptor desc{};
    EXPECT_EQ(mgr.ReadRemote(1U, 0, 0, 0), BM_NOT_SUPPORTED);
    EXPECT_EQ(mgr.WriteRemote(1U, 0, 0, 0), BM_NOT_SUPPORTED);
    EXPECT_EQ(mgr.ReadRemoteAsync(1U, 0, 0, 0), BM_NOT_SUPPORTED);
    EXPECT_EQ(mgr.WriteRemoteAsync(1U, 0, 0, 0), BM_NOT_SUPPORTED);
    EXPECT_EQ(mgr.WriteRemoteBatchAsync(1U, desc), BM_NOT_SUPPORTED);
    EXPECT_EQ(mgr.ReadRemoteBatchAsync(1U, desc), BM_NOT_SUPPORTED);
    EXPECT_EQ(mgr.Synchronize(1U), BM_NOT_SUPPORTED);
}

// ============================================================================
// Connect / WaitForConnected / GetNic
// ============================================================================

TEST(AivUdmaTransportManagerTest, ConnectAndAccessorsAreTrivial)
{
    AivUdmaTransportManager mgr;
    EXPECT_EQ(mgr.Connect(), BM_OK);
    EXPECT_EQ(mgr.AsyncConnect(), BM_OK);
    EXPECT_EQ(mgr.WaitForConnected(0), BM_OK);
    EXPECT_TRUE(mgr.GetNic().empty());
}
