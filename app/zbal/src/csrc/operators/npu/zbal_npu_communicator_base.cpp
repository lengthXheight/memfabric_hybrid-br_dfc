/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * ZBAL is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */
#include <array>
#include <cstring>
#include <ctime>
#include <map>
#include <tuple>
#include <vector>
#include <utility>
#include "zbal_npu_communicator_base.h"
#include "zbal_bootstrap_default.h"
#include "zbal_trace_viewer_dumper.h"
#include "zbal_npu_operators.h"
#if defined(ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED)
#include "zbal_kernel_dispatch_ffn_combine_tiling.h"
#include "zbal_quant_route.h"
#endif

#include "dl_cann_api.h"

namespace zbal {
namespace operators {

using namespace underapi;

#define TRACE_GET_FRAME_ID(record)  (((record) & ZBAL_PROFILING_FRAME_MASK) >> ZBAL_PROFILING_FRAME_SHIFT)
#define TRACE_GET_TIMESTAMP(record) (((record) & ~(0xFFULL << ZBAL_PROFILING_FRAME_SHIFT)) / ZBAL_CYCLE_UNIT)
#define TRACE_GET_BE(record)        (((record) & (1ULL << ZBAL_PROFILING_BE_SHIFT)) == 0)

uint64_t NpuCommunicatorBase::opRunTimes_ = 0;

NpuCommunicatorBase::NpuCommunicatorBase(const CommGroupOptions &options, bool isWorldGroup,
                                         const CommunicatorPtr &worldGroup)
    : Communicator(options, isWorldGroup, worldGroup)
{}

ZResult NpuCommunicatorBase::Initialize() noexcept
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (initialized_) {
        return Z_OK;
    }

    /* make sure ConstructCommGroupInfo is called before this */
    (void)DlCannApi::AclrtMemset(reinterpret_cast<void *>(groupInfo_.myAddressExchangeGva),
                                 groupInfo_.sizeForExchangeAddress, 0, groupInfo_.sizeForExchangeAddress);

    /* get ffts address (A3 only: RtGetC2cCtrlAddr not available on A5) */
#ifdef ZBAL_ASCEND_NPU_A3
    {
        uint32_t len = 0;
        auto result = DlCannApi::RtGetC2cCtrlAddr(&groupInfo_.fftsConfig, &len);
        if (result != Z_OK) {
            ZBAL_LOG_ERROR("get c2c ctrl addr failed, result: " << result);
            return Z_FFTS_INIT_FAILED;
        }
    }
#endif

    (void)DlCannApi::AclrtGetAIVCountInCurrentThread(&maxAivCores_);

    auto result = SetupProfMemory();
    if (result != Z_OK) {
        ZBAL_LOG_ERROR("Setup host memory for perf failed");
        return result;
    }

    /* do control path barrier to ensure all ranks finished the memset */
    auto bootstrap = bootstrap::Bootstrap::Get();
    ZBAL_ASSERT_RETURN(bootstrap != nullptr, Z_NOT_BOOTSTRAPPED);

    result = bootstrap->SubGroupBarrier(options_.name, options_.groupSize, options_.myGroupRank);
    if (result != Z_OK) {
        ZBAL_LOG_ERROR("Subgroup barrier failed at control path, result: " << result);
        return Z_FFTS_INIT_FAILED;
    }

    initialized_ = true;

    return Z_OK;
}

void NpuCommunicatorBase::UnInitialize() noexcept
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (!initialized_) {
        return;
    }

    DumpProfilingTrace();
    DestroyProfMemory();

    initialized_ = false;
}

void NpuCommunicatorBase::ConstructCommGroupInfo(const CommGroupOptions &options) noexcept
{
    groupInfo_.groupIndex = options.groupIndex;
    groupInfo_.groupSize = options.groupSize;
    groupInfo_.myGroupRank = options.myGroupRank;
    groupInfo_.myMetaGva = options.myMetaGva;
    groupInfo_.myParamDataGva = options.myParamDataGva;
    groupInfo_.myAddressExchangeGva = options.myAddressExchangeGva;
    groupInfo_.sizeForCommGroupInfo = options.sizeForCommGroupInfo;
    groupInfo_.sizeForParam = options.sizeForParam;
    groupInfo_.sizeForExchangeAddress = options.sizeForExchangeAddress;
    groupInfo_.fftsConfig = options.fftsConfig;
    groupInfo_.localDeviceMemSize = options.localDeviceMemSize;
    groupInfo_.dataOpType = options.dataOpType;

    uint64_t curGroupSymbolIndex = options.groupIndex + 1;
    ZBAL_ASSERT(curGroupSymbolIndex <= COMM_GROUP_COUNT_CAP_MAX);
    groupInfo_.waitSymbol = (curGroupSymbolIndex << COMM_GROUP_SYMBOL_SHIFT);
}

ZResult NpuCommunicatorBase::AssignGatherGroupId(AutoReleaseGroupId &id) noexcept
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (!initialized_) {
        ZBAL_LOG_ERROR("Assign group id failed, as communicator is not initialized");
        return Z_NOT_INITIALIZED;
    }

    uniqueGroupId_.MoveIdAndGatheredInfo(id);

    /* assign peer info from group id class */
    auto &gatheredGroupInfo = uniqueGroupId_.GatheredGroupInfo();
    ZBAL_ASSERT_RETURN(gatheredGroupInfo.size() == groupInfo_.groupSize, Z_ERROR);
    ZBAL_ASSERT_RETURN(gatheredGroupInfo.size() <= ZBAL_MAX_RANKS, Z_ERROR);

    for (uint64_t i = 0; i < gatheredGroupInfo.size(); ++i) {
        groupInfo_.peerGroupRank2WorldRank[i] = gatheredGroupInfo[i].myWorldRankId;
    }

    /* copy group info to meta area of communicator from host to device */
    ZBAL_ASSERT_RETURN(sizeof(CommGroupInfo) == groupInfo_.sizeForCommGroupInfo, Z_ERROR);
    auto result = DlCannApi::AclrtMemcpy(reinterpret_cast<void *>(groupInfo_.myMetaGva), sizeof(CommGroupInfo),
                                         &groupInfo_, sizeof(CommGroupInfo), ACL_MEMCPY_HOST_TO_DEVICE);
    if (result != Z_OK) {
        ZBAL_LOG_ERROR("CommGroupInfo h2d copy failed, result: " << result);
        return Z_COMM_GROUP_H2D_FAILED;
    }

    ZBAL_LOG_DEBUG("Dump groupId_ " << uniqueGroupId_ << ", groupInfo_: " << groupInfo_);
    return Z_OK;
}

ZResult NpuCommunicatorBase::SetupProfMemory()
{
    /* check if perf is enabled or not */
    if (!EnvHelper::PROF_ENABLED) {
        groupInfo_.devMemoryForProfiling = 0;
        groupInfo_.hostMemoryForProfiling = 0;
        ZBAL_LOG_DEBUG("Perf tracing is not enabled");
        return Z_OK;
    }

    /* check and set tracing max count */
    uint64_t traceCap = static_cast<uint64_t>(EnvHelper::PROF_TRACING_MAX_COUNT);
    constexpr uint64_t PROF_TRACING_COUNT_DEFAULT = 20480;
    constexpr uint64_t PROF_TRACING_COUNT_MAX = 500000;
    if (traceCap < PROF_TRACING_COUNT_DEFAULT) {
        traceCap = PROF_TRACING_COUNT_DEFAULT;
        EnvHelper::PROF_TRACING_MAX_COUNT = PROF_TRACING_COUNT_DEFAULT;
        ZBAL_LOG_INFO("Perf tracing max count " << EnvHelper::PROF_TRACING_MAX_COUNT << " is not valid, set to "
                                                << PROF_TRACING_COUNT_DEFAULT);
    } else if (traceCap > PROF_TRACING_COUNT_MAX) {
        ZBAL_LOG_INFO("Perf tracing max count " << traceCap << " exceeds the limit, set to " << PROF_TRACING_COUNT_MAX);
        traceCap = PROF_TRACING_COUNT_MAX;
        EnvHelper::PROF_TRACING_MAX_COUNT = PROF_TRACING_COUNT_MAX;
    }

    /* calculate memory size required: aiv lanes + one paired aic lane per block */
    uint64_t totalLanes = maxAivCores_ + maxAivCores_ / 2;
    uint64_t traceMemorySize = traceCap * totalLanes * sizeof(uint64_t);
    ZBAL_LOG_DEBUG("Perf tracing max count " << traceCap << ", memory consumption " << traceMemorySize << " bytes");

    /* Allocate the trace ring in device HBM: per-record kernel writes stay
       on-card instead of round-tripping to host DRAM through the registered
       window; the dump path copies the whole ring back with one D2H memcpy. */
    void *devMemory = nullptr;
    auto result = DlCannApi::AclrtMalloc(&devMemory, traceMemorySize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (result != Z_OK) {
        ZBAL_LOG_ERROR("Failed to allocate device memory for perf, size " << traceMemorySize
                                                                          << " bytes, ret=" << result);
        return result;
    }

    result = DlCannApi::AclrtMemset(devMemory, traceMemorySize, 0, traceMemorySize);
    if (result != Z_OK) {
        ZBAL_LOG_ERROR("Failed to reset perf memory to 0, ret=" << result);
        DlCannApi::AclrtFree(devMemory);
        return result;
    }

    ZBAL_LOG_DEBUG("Allocate perf device memory successfully, devPtr: " << std::hex << devMemory << ", size "
                                                                        << std::dec << traceMemorySize);
    perfDevMemory_ = devMemory;
    groupInfo_.hostMemoryForProfiling = reinterpret_cast<uintptr_t>(devMemory);
    groupInfo_.devMemoryForProfiling = reinterpret_cast<uintptr_t>(devMemory);
    groupInfo_.tracePointPerCore = traceCap;
    return Z_OK;
}

void NpuCommunicatorBase::DestroyProfMemory()
{
    if (perfDevMemory_ == nullptr) {
        return;
    }

    auto result = DlCannApi::AclrtFree(perfDevMemory_);
    if (result != Z_OK) {
        ZBAL_LOG_WARN("Free perf device memory failed, result: " << result);
    }

    perfDevMemory_ = nullptr;
}

void NpuCommunicatorBase::DumpProfilingTrace() noexcept
{
    const CommGroupInfo &meta = GetMetaInfo();
    if (meta.devMemoryForProfiling == 0) {
        return;
    }

    const uint32_t rank = meta.peerGroupRank2WorldRank[meta.myGroupRank];
    std::ostringstream oss;
    oss << "trace_view_" << rank << "_" << meta.groupIndex << "_" << Func::GetCurrentDateTime() << ".json";
    const std::string pid = "RANK_" + std::to_string(rank);
    TraceViewerFormatFileWriter writer(EnvHelper::PROF_DIR, oss.str(), pid);
    if (writer.Open() != Z_OK) {
        ZBAL_LOG_ERROR("rank " << rank << " print profiling, open dump file failed.");
        return;
    }

    // Mixed AIC/AIV kernels (dfc) record into a block-major triple layout:
    //   lane 3b+0 = AIC b, 3b+1 = AIV block b subblock 0, 3b+2 = subblock 1,
    // so each AIC sits next to its two AIVs.  Pure-AIV collective kernels still
    // use lane = GetBlockIdx() within [0, maxAivCores_); their records appear
    // under the triple naming — only relevant when both run in one dump window.
    const uint64_t totalLanes = maxAivCores_ + maxAivCores_ / 2;

    /* The ring lives in device HBM; copy it back once before parsing. */
    const uint64_t traceBytes = totalLanes * meta.tracePointPerCore * sizeof(uint64_t);
    void *hostCopy = nullptr;
    if (DlCannApi::AclrtMallocHost(&hostCopy, traceBytes) != Z_OK) {
        ZBAL_LOG_ERROR("rank " << rank << " alloc dump staging buffer failed, size " << traceBytes);
        return;
    }
    auto copyRet = DlCannApi::AclrtMemcpy(hostCopy, traceBytes, reinterpret_cast<void *>(meta.devMemoryForProfiling),
                                          traceBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (copyRet != Z_OK) {
        ZBAL_LOG_ERROR("rank " << rank << " copy perf buffer from device failed, ret=" << copyRet);
        DlCannApi::AclrtFreeHost(hostCopy);
        return;
    }
    uint64_t *hostPerf = reinterpret_cast<uint64_t *>(hostCopy);
    for (uint64_t i = 0; i < totalLanes; i++) {
        uint64_t *coreBlock = hostPerf + i * meta.tracePointPerCore;
        std::string tid = ((i % 3) == 0) ? ("aic " + std::to_string(i / 3))
                                         : ("aiv " + std::to_string(i / 3) + "." + std::to_string(i % 3 - 1));

        for (uint64_t j = ZBAL_PROFILING_DEVICE_TRACE_OFF; j < meta.tracePointPerCore; j++) {
            uint64_t record = coreBlock[j];
            bool begin = TRACE_GET_BE(record);
            uint64_t ts = TRACE_GET_TIMESTAMP(record);
            uint64_t frameId = TRACE_GET_FRAME_ID(record);
            if (frameId == 0) { // skip tailing empty trace
                break;
            }
            if (frameId >= g_profName.size()) {
                ZBAL_LOG_WARN("rank " << rank << " core " << i << " has unknown record:" << record);
                break;
            }

            std::string name = g_profName[frameId].first;
            if (frameId == ZBAL_PROF_DFC_COMBINE_RELAY_HELPER) {
                if (!begin || j + 2 >= meta.tracePointPerCore) {
                    continue;
                }
                const uint64_t identity = coreBlock[j + 1];
                const uint64_t end = coreBlock[j + 2];
                if (identity > UINT32_MAX || TRACE_GET_FRAME_ID(end) != frameId || TRACE_GET_BE(end)) {
                    continue;
                }
                j += 2;
                const uint64_t drained = TRACE_GET_TIMESTAMP(end);
                if (drained < ts) {
                    continue;
                }
                const auto expert = identity & UINT16_MAX;
                const auto source = identity >> ZBAL_DFC_RELAY_PROF_SOURCE_SHIFT;
                const std::string relayName =
                    name + " expert " + std::to_string(expert) + " src " + std::to_string(source);
                writer.AppendBegin(relayName.c_str(), tid.c_str(), ts);
                writer.AppendEnd(relayName.c_str(), tid.c_str(), drained);
                continue;
            }
            TraceElement trace(name.c_str(), pid.c_str(), tid.c_str(), begin ? TEP_BEGIN : TEP_END, ts);

            if (frameId == ZBAL_PROF_LINENO && begin) {
                while (j + 1 < meta.tracePointPerCore && TRACE_GET_FRAME_ID(coreBlock[j + 1]) != ZBAL_PROF_LINENO) {
                    trace.Append(coreBlock[++j]);
                }
                if (trace.attrs.size() == 4 && trace.attrs[1] == ZBAL_DFC_PROF_TAG_DISPATCH_TOKEN_COUNT) {
                    trace.arg_names = {"LineNo", "tag", "expert_id", "pulled_tokens"};
                } else if (trace.attrs.size() == 4 && trace.attrs[1] == ZBAL_DFC_PROF_TAG_DISPATCH_RECV_BY_RANK) {
                    trace.arg_names = {"LineNo", "tag", "src_rank", "recv_tokens"};
                } else if ((trace.attrs.size() == 5 || trace.attrs.size() == 6) &&
                           trace.attrs[1] == ZBAL_DFC_PROF_TAG_COMBINE_SEND_BY_EXPERT_RANK) {
                    trace.arg_names = {"LineNo", "tag", "expert_id", "dst_rank", "send_tokens"};
                    if (trace.attrs.size() == 6) {
                        trace.arg_names.emplace_back("original_send_tokens");
                    }
                } else if (trace.attrs.size() == 5 && trace.attrs[1] == ZBAL_DFC_PROF_TAG_COMBINE_EXPERT_SEND_TOTAL) {
                    trace.arg_names = {"LineNo", "tag", "expert_id", "send_tokens_total", "original_send_tokens_total"};
                } else if (trace.attrs.size() == 4 && trace.attrs[1] == ZBAL_DFC_PROF_TAG_DISPATCH_RECV_TOTAL) {
                    trace.arg_names = {"LineNo", "tag", "src_rank", "recv_tokens_total"};
                } else if ((trace.attrs.size() == 4 || trace.attrs.size() == 5) &&
                           trace.attrs[1] == ZBAL_DFC_PROF_TAG_COMBINE_SEND_TOTAL) {
                    trace.arg_names = {"LineNo", "tag", "dst_rank", "send_tokens_total"};
                    if (trace.attrs.size() == 5) {
                        trace.arg_names.emplace_back("original_send_tokens_total");
                    }
                } else if (trace.attrs.size() == 6 && trace.attrs[1] == ZBAL_DFC_PROF_TAG_COMBINE_RELAY_HELPER) {
                    trace.arg_names = {"LineNo", "tag", "relay_tiles", "expert_id", "src_rank", "dst_rank"};
                } else if (trace.attrs.size() == 9 && trace.attrs[1] == ZBAL_DFC_PROF_TAG_RELAY_EXPERT_TOKENS) {
                    trace.arg_names = {"LineNo",
                                       "tag",
                                       "generation",
                                       "expert_id",
                                       "dst_rank",
                                       "original_send_tokens",
                                       "relay_candidate_tokens",
                                       "planned_direct_tokens",
                                       "planned_relay_tokens"};
                } else if (trace.attrs.size() == 6 && trace.attrs[1] == ZBAL_DFC_PROF_TAG_WEIGHT_COPY) {
                    trace.arg_names = {"LineNo",
                                       "tag",
                                       "weight_copy_count",
                                       "weight_copy_total_cycles",
                                       "weight_copy_worst_cycles",
                                       "weight_copy_bytes"};
                } else if (trace.attrs.size() == 7 && trace.attrs[1] == ZBAL_DFC_PROF_TAG_GMM1_WORK) {
                    trace.arg_names = {"LineNo",       "tag",       "group_idx", "token_count",
                                       "token_offset", "expert_id", "slot"};
                } else if (trace.attrs.size() == 7 && trace.attrs[1] == ZBAL_DFC_PROF_TAG_GMM2_WORK) {
                    trace.arg_names = {"LineNo",       "tag",       "group_idx", "token_count",
                                       "token_offset", "expert_id", "slot"};
                }
            }

            writer.Append(trace);
        }
    }
    writer.Close();
    DlCannApi::AclrtFreeHost(hostCopy);
    ZBAL_LOG_WARN("dump trace " << meta.groupIndex << " on rank " << rank << " finished.");
}

void NpuCommunicatorBase::SignalDumpTrace() noexcept
{
    DumpProfilingTrace();
}

int32_t NpuCommunicatorBase::Gather(const void *sendBuff, void *recvBuff, uint64_t data_count, zbal_datatype_t dataType,
                                    uint16_t root, aclrtStream stream) noexcept
{
    return GatherImpl({sendBuff, recvBuff, data_count, dataType, root, stream});
}

int32_t NpuCommunicatorBase::GatherImpl(const GatherParams &params) noexcept
{
    return ZBALOpGather(params.sendBuff, params.recvBuff, params.dataCount, params.dataType, params.root, params.stream,
                        const_cast<CommGroupInfo &>(GetMetaInfo()));
}

int32_t NpuCommunicatorBase::Barrier(aclrtStream stream) noexcept
{
    return ZBALOpBarrier(stream, const_cast<CommGroupInfo &>(GetMetaInfo()));
}

int32_t NpuCommunicatorBase::DispatchNormalNotify(const zbal_tensor_info_t *sendTokensPerExpert, int64_t sendCount,
                                                  int64_t topKNum, const zbal_tensor_info_t *recvBuff,
                                                  const zbal_tensor_info_t *totalRecvTokens,
                                                  const zbal_tensor_info_t *recvTokensPerExpert,
                                                  const zbal_tensor_info_t *pushTargetOffset,
                                                  const zbal_tensor_info_t *balanceMatrix, aclrtStream stream,
                                                  int64_t flags) noexcept
{
    float factorHigh = Func::GetEnv("DEEPEP_BALANCE_FACTOR_HIGH", 1.2);
    float factorLow = Func::GetEnv("DEEPEP_BALANCE_FACTOR_LOW", 1.0);
    ZBAL_VALIDATE_RETURN(factorHigh > 1.1, "balance factor high need be large than 1.1", Z_INVALID_PARAM);
    ZBAL_VALIDATE_RETURN(factorLow > 0.9, "balance factor low need be large than 0.9", Z_INVALID_PARAM);
    return ZBALOpNotifyDispatch(sendTokensPerExpert, sendCount, topKNum, recvBuff, totalRecvTokens, recvTokensPerExpert,
                                pushTargetOffset, balanceMatrix, factorHigh, factorLow, stream, GetMetaInfo(), flags);
}

int32_t NpuCommunicatorBase::DispatchNormalLayout(const zbal_tensor_info_t *topkIndex, int64_t tokens,
                                                  int64_t expertNum, int64_t topkNum,
                                                  const zbal_tensor_info_t *tokensPerRank,
                                                  const zbal_tensor_info_t *tokensPerExpert,
                                                  const zbal_tensor_info_t *sendTokensIndex,
                                                  const zbal_tensor_info_t *notifySendData, aclrtStream stream,
                                                  int64_t flags) noexcept
{
    return ZBALOpDispatchLayout(topkIndex, tokens, expertNum, topkNum, tokensPerRank, tokensPerExpert, sendTokensIndex,
                                notifySendData, stream, GetMetaInfo(), flags);
}

int32_t NpuCommunicatorBase::DispatchNormal(const zbal_tensor_info_t *srcTokens, const zbal_tensor_info_t *topkIndex,
                                            const zbal_tensor_info_t *sendTokensIndex,
                                            const zbal_tensor_info_t *pushTargetOffset,
                                            const zbal_tensor_info_t *balanceMatrix, int64_t expertNum,
                                            zbal_quant_mode_t quantMode, const zbal_tensor_info_t *destTokens,
                                            const zbal_tensor_info_t *destScale, aclrtStream stream,
                                            int64_t flags) noexcept
{
    bool enableBalance = Func::GetEnv("DEEPEP_ENABLE_REBALANCE", 1) > 0;
    return ZBALOpDispatchNormal(srcTokens, topkIndex, sendTokensIndex, pushTargetOffset, balanceMatrix, expertNum,
                                quantMode, destTokens, destScale, enableBalance, stream, GetMetaInfo(), flags);
}

int32_t NpuCommunicatorBase::CombineNormal(const zbal_tensor_info_t *srcTokens, const zbal_tensor_info_t *putOffset,
                                           const zbal_tensor_info_t *topKWeight, const zbal_tensor_info_t *topkIndex,
                                           const zbal_tensor_info_t *sendTokensIndex,
                                           const zbal_tensor_info_t *balanceMatrix, uint16_t expertNum,
                                           const zbal_tensor_info_t *destTokens, aclrtStream stream,
                                           int64_t flags) noexcept
{
    bool enableBalance = Func::GetEnv("DEEPEP_ENABLE_REBALANCE", 1) > 0;
    return ZBALOpCombineNormal(srcTokens, putOffset, topKWeight, topkIndex, sendTokensIndex, balanceMatrix, expertNum,
                               destTokens, enableBalance, stream, GetMetaInfo(), flags);
}

int32_t NpuCommunicatorBase::DispatchLowLatency(
    const zbal_tensor_info_t *x, const zbal_tensor_info_t *expertIds, int64_t moeExpertNum, int64_t sharedExpertNum,
    int64_t sharedExpertRankNum, int64_t quantMode, int64_t globalBs, int64_t magicVal, int64_t expertTokenNumsType,
    const zbal_tensor_info_t *expandXOut, const zbal_tensor_info_t *dynamicScalesOut,
    const zbal_tensor_info_t *expandIdxOut, const zbal_tensor_info_t *expertTokenNumsOut,
    const zbal_tensor_info_t *epRecvCountsOut, const zbal_tensor_info_t *putOffset,
    const zbal_tensor_info_t *putOffsetStatus, aclrtStream stream, int64_t flags) noexcept
{
    return ZBALOpDispatchLowLatency(x, expertIds, moeExpertNum, sharedExpertNum, sharedExpertRankNum, quantMode,
                                    globalBs, magicVal, expertTokenNumsType, expandXOut, dynamicScalesOut, expandIdxOut,
                                    expertTokenNumsOut, epRecvCountsOut, putOffset, putOffsetStatus, stream,
                                    GetMetaInfo(), flags);
}

int32_t NpuCommunicatorBase::CombineLowLatency(const zbal_tensor_info_t *expandX, const zbal_tensor_info_t *expertIds,
                                               const zbal_tensor_info_t *expertIdx,
                                               const zbal_tensor_info_t *epSendCounts,
                                               const zbal_tensor_info_t *expertScales, const zbal_tensor_info_t *xOut,
                                               int64_t moeExpertNum, aclrtStream stream, int64_t flags) noexcept
{
    return ZBALOpCombineLowLatency(expandX, expertIds, expertIdx, epSendCounts, expertScales, xOut, moeExpertNum,
                                   stream, GetMetaInfo(), flags);
}

#if defined(ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED)
// ---------------------------------------------------------------------------
// Per-operator state for dispatch_ffn_combine.
// ---------------------------------------------------------------------------
struct DispatchFFNCombineTilingState : public OpTilingBase {
    // 8192 slots cover every token count a long serving run produces; past that the LRU recycles instead of failing.
    static constexpr uint32_t kMaxSlots = 8192;
    // One key for every route:
    // Route, token count, balance geometry, row capacity, scenario, SwiGLU limit, shared expert and W2 ratio;
    // the pair tail carries the offload pool addresses.
    using SlotKey = std::pair<std::array<int64_t, 10>, std::array<uint64_t, 2>>;

    // base of kMaxSlots × sizeof(TilingData) device buffer
    void *devBuf = nullptr;

    // all slots stores in this map
    std::map<SlotKey, uint32_t> keyToSlot;

    // slot -> cached key, needed to drop the victim's entry when the ring wraps
    std::vector<SlotKey> slotKey = std::vector<SlotKey>(kMaxSlots);

    // slot -> last use order, the LRU criterion once the ring is full
    std::vector<uint64_t> lastUse = std::vector<uint64_t>(kMaxSlots, 0);

    // next free slot index
    uint32_t nextSlot = 0;

    // monotonic use counter behind lastUse
    uint64_t useSeq = 0;

    ~DispatchFFNCombineTilingState() override
    {
        if (devBuf != nullptr) {
            DlCannApi::AclrtFree(devBuf);
            devBuf = nullptr;
        }
    }
};

// Fills the key with only the dimensions the route's tiling depends on. sharedExpert rides its own key slot so a
// shared-expert launch and a routed-only launch on the same shape never share a cached tiling.
static DispatchFFNCombineTilingState::SlotKey MakeDfcSlotKey(const zbal::quant::Route &route, int64_t tokenCount,
                                                           bool balance, uint32_t slots, uint32_t epr,
                                                           int64_t maxOutputSize, int64_t scenarioMode,
                                                           float swigluLimit, const DfcW2OffloadConfig *offload,
                                                           int64_t sharedExpert)
{
    const int64_t routeId = static_cast<int64_t>(route.id);
    uint32_t limitBits = 0;
    if (route.dedicatedTilingKey) {
        std::memcpy(&limitBits, &swigluLimit, sizeof(limitBits));
    }
    const int64_t ratio = offload ? offload->ratio : 0;
    const std::array<uint64_t, 2> pool{offload ? offload->poolW2Gva : 0, offload ? offload->poolS2Gva : 0};
    const int64_t tilingScenario = route.dedicatedTilingKey ? scenarioMode : 0;
    return {{routeId, tokenCount, balance, slots, epr, maxOutputSize, tilingScenario, limitBits, sharedExpert, ratio},
            pool};
}

// Every rank reconstructs the full plan, so all ranks must agree on its placement settings.
static bool CheckDfcBalanceGroup(const std::vector<CommGroupExchangeInfo> &peers, const CommGroupInfo &group,
                                 bool balance, uint32_t slots, uint32_t epr)
{
    const int64_t expected = balance ? static_cast<int64_t>(slots) : DFC_BALANCE_SLOTS_DISABLED;
    const int64_t defaultSlots = EnvHelper::DfcBalanceSlotCnt(group.groupSize, epr);
    const uint32_t copyRows = EnvHelper::DfcBalanceCopyRows();
    const uint32_t localMin = EnvHelper::DfcBalanceLocalMin();
    const uint32_t gate = static_cast<uint32_t>(EnvHelper::DfcBalanceGatePermille());
    for (const auto &peer : peers) {
        const int64_t peerSlots = peer.dfcBalanceSlots == DFC_BALANCE_SLOTS_AUTO ? defaultSlots : peer.dfcBalanceSlots;
        if (peerSlots != expected) {
            ZBAL_LOG_AND_SET_LAST_ERROR("DFC balance slot budget differs across EP ranks, rankId="
                << group.myGroupRank << ", peerRankId=" << peer.myGroupRankId << ", balanceSlots=" << expected
                << ", peerBalanceSlots=" << peerSlots << ", expertsPerRank=" << epr << ", epRankSize="
                << group.groupSize);
            return false;
        }
        if (balance && (peer.dfcBalanceCopyRows != copyRows || peer.dfcBalanceLocalMin != localMin ||
                        peer.dfcBalanceGatePermille != gate)) {
            ZBAL_LOG_AND_SET_LAST_ERROR("DFC balance placement settings differ across EP ranks, rankId="
                << group.myGroupRank << ", peerRankId=" << peer.myGroupRankId << ", copyRows=" << copyRows
                << ", peerCopyRows=" << peer.dfcBalanceCopyRows << ", localMinRows=" << localMin
                << ", peerLocalMinRows=" << peer.dfcBalanceLocalMin << ", gatePermille=" << gate
                << ", peerGatePermille=" << peer.dfcBalanceGatePermille);
            return false;
        }
    }
    return true;
}

static int32_t ResolveDfcTilingSlot(DispatchFFNCombineTilingState &tiling, const zbal::quant::Route &route,
                                    const zbal_tensor_info_t *x, bool balance, uint32_t slots, uint32_t epr,
                                    int64_t maxOut, int64_t scenarioMode, float swigluLimit,
                                    const DfcW2OffloadConfig *offload, int64_t sharedExpert, uint32_t &slotIdx,
                                    bool &needTilingCopy, DispatchFFNCombineTilingState::SlotKey &slotKey)
{
    using State = DispatchFFNCombineTilingState;
    slotIdx = 0;
    needTilingCopy = true;
    slotKey = MakeDfcSlotKey(route, x->shape[0], balance, slots, epr, maxOut, scenarioMode, swigluLimit, offload,
                           sharedExpert);

    auto it = tiling.keyToSlot.find(slotKey);
    if (it != tiling.keyToSlot.end()) {
        slotIdx = it->second;
        tiling.lastUse[slotIdx] = ++tiling.useSeq;
        needTilingCopy = false;
        return 0;
    }

    // Shared-expert launches always use the last tiling slot and re-upload it every call.
    if (sharedExpert != 0) {
        slotIdx = State::kMaxSlots - 1;
        return 0;
    }

    // kMaxSlots - 1 is reserved for the shared-expert re-upload slot above.
    if (tiling.nextSlot < State::kMaxSlots - 1) {
        slotIdx = tiling.nextSlot;
        return 0;
    }

    // Ring full: recycle the least recently used routed slot. The reuse distance is kMaxSlots launches, far beyond
    // the in-flight queue, so no enqueued kernel still reads the recycled slot.
    for (uint32_t s = 1; s < State::kMaxSlots - 1; s++) {
        if (tiling.lastUse[s] < tiling.lastUse[slotIdx]) {
            slotIdx = s;
        }
    }
    tiling.keyToSlot.erase(tiling.slotKey[slotIdx]);
    return 0;
}

int32_t NpuCommunicatorBase::LaunchDispatchFFNCombine(
    const zbal_tensor_info_t *x, const zbal_tensor_info_t *weight1, const zbal_tensor_info_t *weight2,
    const zbal_tensor_info_t *expertIds, const zbal_tensor_info_t *scale1, const zbal_tensor_info_t *scale2,
    const zbal_tensor_info_t *probs, const zbal_tensor_info_t *output, const zbal_tensor_info_t *expertTokenNums,
    const zbal_tensor_info_t *workspace, int64_t maxOutputSize, int64_t numExperts, int64_t quantMode,
    bool isTransposeB, bool isWeightNz, aclrtStream stream, int64_t flags, int64_t workspaceBytes, float swigluLimit,
    int64_t scenarioMode, const zbal_tensor_info_t *sharedWeight1, const zbal_tensor_info_t *sharedScale1,
    const zbal_tensor_info_t *sharedWeight2, const zbal_tensor_info_t *sharedScale2,
    const DfcW2OffloadConfig *offload) noexcept
{
    const auto &group = GetMetaInfo();
    const bool balance = EnvHelper::DfcBalanceEnabled(scenarioMode);
    const uint32_t epr = weight1->shape[0];
    uint32_t slots = 0;
    if (!EnvHelper::ResolveDfcBalanceSlots(group.groupSize, epr, EnvHelper::DfcBalanceSlotsSetting(balance), slots)) {
        return Z_INVALID_PARAM;
    }
    if (scenarioMode == 0 && !CheckDfcBalanceGroup(uniqueGroupId_.GatheredGroupInfo(), group, balance, slots, epr)) {
        return Z_INVALID_PARAM;
    }

    // dfc w2 offload carries a different tiling (pool bases, copy-lane split,
    // ratio), so it owns a separate tiling-cache state.
    auto &tiling = opTilings_.GetOrCreate<DispatchFFNCombineTilingState>(offload != nullptr ? "dispatch_ffn_combine_w2"
                                                                                            : "dispatch_ffn_combine");
    const size_t tilingSize = sizeof(ZbalCam::DispatchFFNCombineTilingData);

    // init tiling at first call
    if (tiling.devBuf == nullptr) {
        size_t totalSize = static_cast<size_t>(DispatchFFNCombineTilingState::kMaxSlots) * tilingSize;
        auto ret = DlCannApi::AclrtMalloc(&tiling.devBuf, totalSize, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (ret != 0 || tiling.devBuf == nullptr) {
            ZBAL_LOG_ERROR("DispatchFFNCombine: failed to allocate device tiling buffer ret=" << ret);
            return ret != 0 ? static_cast<int32_t>(ret) : -1;
        }
    }

    // assign a tiling slot for current op calling
    uint32_t slotIdx = 0;
    bool needTilingCopy = true;
    DispatchFFNCombineTilingState::SlotKey slotKey{};
    const zbal::quant::Route route = zbal::quant::RouteOf(quantMode, zbal::quant::WeightKindOf(weight1->dataType));
    const int64_t sharedExpert = (sharedWeight1 != nullptr) ? 1 : 0;
    int32_t ret = ResolveDfcTilingSlot(tiling, route, x, balance, slots, epr, maxOutputSize, scenarioMode, swigluLimit,
                                       offload, sharedExpert, slotIdx, needTilingCopy, slotKey);
    if (ret != 0) {
        return ret;
    }

    // call the kernel with the tiling slot address
    void *slotAddr = static_cast<uint8_t *>(tiling.devBuf) + static_cast<size_t>(slotIdx) * tilingSize;
    ret = ZBALOpDispatchFFNCombine(x, weight1, weight2, expertIds, scale1, scale2, probs, output, expertTokenNums,
                                   workspace, maxOutputSize, numExperts, quantMode, isTransposeB, isWeightNz, slotAddr,
                                    options_.name, stream, group, flags, workspaceBytes, slots, needTilingCopy,
                                   scenarioMode, swigluLimit, sharedWeight1, sharedScale1, sharedWeight2, sharedScale2,
                                   offload);

    // commit tiling if op succeeds; slotIdx == nextSlot marks a fresh slot, anything lower is an LRU recycle.
    // Shared-expert launches never commit: their tiling embeds the shared weight GVAs, and a committed key would
    // make the next same-shape call skip the reserved re-upload slot and read the first call's stale weights.
    if (ret == 0 && needTilingCopy && sharedExpert == 0) {
        tiling.keyToSlot[slotKey] = slotIdx;
        tiling.slotKey[slotIdx] = slotKey;
        tiling.lastUse[slotIdx] = ++tiling.useSeq;
        if (slotIdx == tiling.nextSlot) {
            ++tiling.nextSlot;
        }
    }
    return ret;
}
#endif // ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED

} // namespace operators
} // namespace zbal
