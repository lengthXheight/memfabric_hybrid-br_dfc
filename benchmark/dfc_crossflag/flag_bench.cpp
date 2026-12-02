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

#include <algorithm>
#include <array>
#include <charconv>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <vector>

#include <acl/acl.h>

#include "kernel_operator.h"

namespace {

constexpr uint32_t AIV_LANES = 2;
constexpr uint32_t SLOT_BYTES = 128;
constexpr int64_t POLL_BACKOFF_CYCLES = 25;
constexpr uint8_t CROSS_CORE_MODE = 0x2;
constexpr uint16_t REQUEST_FLAG = 0;
constexpr uint16_t REPLY_FLAG = 1;

struct GmFlag {
    uint32_t value;
    uint8_t padding[SLOT_BYTES - sizeof(uint32_t)];
};
static_assert(sizeof(GmFlag) == SLOT_BYTES);

struct Workspace {
    GmFlag request;
    GmFlag reply[AIV_LANES];
    GmFlag status[AIV_LANES];
    uint64_t cycles;
};

enum class FlagMode : uint32_t {
    GM,
    CROSS_CORE,
};

// Match the DFC dcciCacheline helper while keeping this kernel independent of ZBAL/CATLASS.
template<typename T>
__aicore__ inline void CleanInvalidate(__gm__ T *addr)
{
    AscendC::GlobalTensor<uint8_t> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(addr));
    __asm__ __volatile__("");
    AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                   AscendC::DcciDst::CACHELINE_OUT>(global);
    __asm__ __volatile__("");
}

template<typename T>
__aicore__ inline void Publish(__gm__ T *addr, T value)
{
    *reinterpret_cast<__gm__ volatile T *>(addr) = value;
    CleanInvalidate(addr);
}

__aicore__ inline uint32_t ReadFlag(__gm__ uint32_t *addr)
{
    CleanInvalidate(addr);
    return *reinterpret_cast<__gm__ volatile uint32_t *>(addr);
}

__aicore__ inline void PollBackoff()
{
    const int64_t start = AscendC::GetSystemCycle();
    while (AscendC::GetSystemCycle() - start < POLL_BACKOFF_CYCLES) {
    }
}

__aicore__ inline void WaitForBoth(__gm__ GmFlag *flags, uint32_t round)
{
    for (;;) {
        const uint32_t first = ReadFlag(&flags[0].value);
        const uint32_t second = ReadFlag(&flags[1].value);
        if (first >= round && second >= round) {
            return;
        }
        PollBackoff();
    }
}

__aicore__ inline void GmRequests(__gm__ Workspace *work, uint32_t rounds)
{
    for (uint32_t round = 1; round <= rounds; ++round) {
        Publish(&work->request.value, round);
        WaitForBoth(work->reply, round);
    }
}

__aicore__ inline void GmReplies(__gm__ Workspace *work, uint32_t lane, uint32_t rounds)
{
    for (uint32_t round = 1; round <= rounds; ++round) {
        while (ReadFlag(&work->request.value) < round) {
            PollBackoff();
        }
        Publish(&work->reply[lane].value, round);
    }
}

__aicore__ inline void HardwareRequests(uint32_t rounds)
{
    for (uint32_t round = 0; round < rounds; ++round) {
        AscendC::CrossCoreSetFlag<CROSS_CORE_MODE, PIPE_FIX>(REQUEST_FLAG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_MODE>(REPLY_FLAG);
    }
}

__aicore__ inline void HardwareReplies(uint32_t rounds)
{
    for (uint32_t round = 0; round < rounds; ++round) {
        AscendC::CrossCoreWaitFlag<CROSS_CORE_MODE>(REQUEST_FLAG);
        AscendC::CrossCoreSetFlag<CROSS_CORE_MODE, PIPE_MTE3>(REPLY_FLAG);
    }
}

__aicore__ inline void RunAic(__gm__ Workspace *work, uint32_t rounds, FlagMode mode)
{
    WaitForBoth(work->status, 1U);
    AscendC::PipeBarrier<PIPE_ALL>();
    const int64_t start = AscendC::GetSystemCycle();
    if (mode == FlagMode::GM) {
        GmRequests(work, rounds);
    } else {
        HardwareRequests(rounds);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    const auto cycles = static_cast<uint64_t>(AscendC::GetSystemCycle() - start);
    Publish(&work->cycles, cycles);
}

__aicore__ inline void RunAiv(__gm__ Workspace *work, uint32_t rounds, FlagMode mode)
{
    const auto lane = static_cast<uint32_t>(get_subblockid());
    if (lane < AIV_LANES) {
        Publish(&work->status[lane].value, 1U);
        if (mode == FlagMode::GM) {
            GmReplies(work, lane, rounds);
        } else {
            HardwareReplies(rounds);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        Publish(&work->status[lane].value, rounds + 1U);
    }
}

} // namespace

// 1 AIC + 2 AIV; the core ratio marks the mixed-core task type for -xasc.
extern "C" __global__ __aicore__ __mix__(1, 2) void DfcCrossFlagBench(GM_ADDR workspace, uint32_t rounds,
                                                                      uint32_t mode)
{
    auto *work = reinterpret_cast<__gm__ Workspace *>(workspace);
    if ASCEND_IS_AIC {
        RunAic(work, rounds, static_cast<FlagMode>(mode));
    }
    if ASCEND_IS_AIV {
        RunAiv(work, rounds, static_cast<FlagMode>(mode));
    }
}

namespace {

bool CheckAcl(aclError ret, const char *api, int32_t device)
{
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "ERROR: %s failed, device=%d, ret=%d\n", api, device, ret);
    }
    return ret == ACL_SUCCESS;
}

class BenchDevice {
public:
    explicit BenchDevice(int32_t id) : id_(id) {}

    ~BenchDevice()
    {
        if (workspace_ != nullptr) {
            CheckAcl(aclrtFree(workspace_), "aclrtFree", id_);
        }
        if (stream_ != nullptr) {
            CheckAcl(aclrtDestroyStream(stream_), "aclrtDestroyStream", id_);
        }
        if (deviceSet_) {
            CheckAcl(aclrtResetDevice(id_), "aclrtResetDevice", id_);
        }
        if (aclInitialized_) {
            CheckAcl(aclFinalize(), "aclFinalize", id_);
        }
    }

    BenchDevice(const BenchDevice &) = delete;
    BenchDevice &operator=(const BenchDevice &) = delete;

    bool Init()
    {
        aclInitialized_ = CheckAcl(aclInit(nullptr), "aclInit", id_);
        if (!aclInitialized_) {
            return false;
        }
        deviceSet_ = CheckAcl(aclrtSetDevice(id_), "aclrtSetDevice", id_);
        return deviceSet_ && CheckAcl(aclrtCreateStream(&stream_), "aclrtCreateStream", id_) &&
               CheckAcl(aclrtMalloc(&workspace_, sizeof(Workspace), ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc", id_);
    }

    bool Measure(uint32_t rounds, FlagMode mode, Workspace &result) const
    {
        if (!CheckAcl(aclrtMemset(workspace_, sizeof(Workspace), 0, sizeof(Workspace)), "aclrtMemset", id_)) {
            return false;
        }
        DfcCrossFlagBench<<<1, nullptr, stream_>>>(static_cast<uint8_t *>(workspace_), rounds,
                                                 static_cast<uint32_t>(mode));
        return CheckAcl(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream", id_) &&
               CheckAcl(aclrtMemcpy(&result, sizeof(result), workspace_, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST),
                        "aclrtMemcpy(device to host)", id_);
    }

private:
    int32_t id_;
    bool aclInitialized_ = false;
    bool deviceSet_ = false;
    aclrtStream stream_ = nullptr;
    void *workspace_ = nullptr;
};

struct Options {
    uint32_t device;
    uint32_t rounds;
    uint32_t samples;
    uint32_t warmup;
};

bool ParseNumber(const char *arg, uint32_t min, uint32_t max, uint32_t &value)
{
    const char *end = arg + std::strlen(arg);
    const auto result = std::from_chars(arg, end, value);
    return result.ec == std::errc{} && result.ptr == end && value >= min && value <= max;
}

bool ValidResult(const Workspace &work, uint32_t rounds, FlagMode mode)
{
    const bool completed = work.cycles > 0 && work.status[0].value == rounds + 1 && work.status[1].value == rounds + 1;
    const bool gmFlagsMatch = work.request.value == rounds && work.reply[0].value == rounds &&
                              work.reply[1].value == rounds;
    return completed && (mode != FlagMode::GM || gmFlagsMatch);
}

double Percentile(const std::vector<double> &sorted, size_t percent)
{
    constexpr size_t percentBase = 100;
    const size_t rank = (sorted.size() * percent + percentBase - 1) / percentBase;
    return sorted[rank - 1];
}

bool Benchmark(const BenchDevice &device, const Options &options)
{
    constexpr std::array modes = {FlagMode::GM, FlagMode::CROSS_CORE};
    constexpr std::array names = {"gm", "crosscore"};
    std::array<std::vector<double>, modes.size()> samples;
    std::puts("sample,mode,rounds,cycles,cycles_per_round");
    for (uint32_t launch = 0; launch < options.warmup + options.samples; ++launch) {
        for (size_t offset = 0; offset < modes.size(); ++offset) {
            // Alternate which mode goes first to reduce launch-order bias.
            const size_t index = (launch + offset) % modes.size();
            Workspace result{};
            if (!device.Measure(options.rounds, modes[index], result) ||
                !ValidResult(result, options.rounds, modes[index])) {
                std::fprintf(stderr,
                             "ERROR: benchmark launch failed, device=%u, launch=%u, mode=%s, rounds=%u, "
                             "cycles=%" PRIu64 ", aiv_status=[%u,%u], gm_request=%u, gm_reply=[%u,%u]\n",
                             options.device, launch + 1, names[index], options.rounds, result.cycles,
                             result.status[0].value, result.status[1].value, result.request.value,
                             result.reply[0].value, result.reply[1].value);
                return false;
            }
            if (launch >= options.warmup) {
                const double cyclesPerRound = static_cast<double>(result.cycles) / options.rounds;
                samples[index].push_back(cyclesPerRound);
                std::printf("%u,%s,%u,%" PRIu64 ",%.3f\n", launch - options.warmup + 1, names[index],
                            options.rounds, result.cycles, cyclesPerRound);
            }
        }
    }
    for (size_t index = 0; index < modes.size(); ++index) {
        auto &values = samples[index];
        std::sort(values.begin(), values.end());
        std::fprintf(stderr, "%s cycles/round p50=%.3f p95=%.3f\n", names[index], Percentile(values, 50),
                     Percentile(values, 95));
    }
    std::fprintf(stderr, "gm/crosscore p50 ratio=%.3fx\n", Percentile(samples[0], 50) / Percentile(samples[1], 50));
    return true;
}

} // namespace

int main(int argc, char *argv[])
{
    Options options{};
    if (argc != 5 || !ParseNumber(argv[1], 0, INT32_MAX, options.device) ||
        !ParseNumber(argv[2], 1, 1'000'000, options.rounds) ||
        !ParseNumber(argv[3], 1, 1'000, options.samples) || !ParseNumber(argv[4], 0, 1'000, options.warmup)) {
        std::fprintf(stderr,
                     "ERROR: expected DEVICE (>=0), ROUNDS (1..1000000), SAMPLES (1..1000), WARMUP (0..1000)\n");
        return 1;
    }
    std::fprintf(stderr, "Device=%u, rounds=%u, samples/mode=%u, warmup/mode=%u\n", options.device, options.rounds,
                 options.samples, options.warmup);
    BenchDevice device(static_cast<int32_t>(options.device));
    return device.Init() && Benchmark(device, options) ? 0 : 1;
}
