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

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>
#include <torch_npu/csrc/core/npu/NPUEvent.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/npu/Event.h>
#include "zbal_common_includes.h"
#include "zbal_dfc_layout.h"
#include "zbal_communicator.h"
#include "zbal_quant_route.h"
#include "zbal_operations.h"
#include "zbal_bootstrap.h"
#include "zbal_mem_allocator.h"
#include "zbal_sma_config.h"
#include "dl_cann_api.h"
#include "zbal_deepep.h"

namespace zbal {
namespace adaptor {
namespace deep_ep {

constexpr uint32_t kMxBlockSize = 32;
#if defined(ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED)
// Workspace size constant (must match the host-side kSystemNeedWorkspace)
static constexpr uint32_t kDfcSystemNeedWorkspace = 16 * 1024 * 1024;

// Reported granularity: callers budget HBM in whole 2 MiB slices.
static constexpr size_t kDfcWorkspaceAlignBytes = 2 * 1024 * 1024;
// Row capacity multiplier in permille of the per-rank mean: 1500 = 1.5x.
static constexpr int64_t kDfcBalanceRowsPermille = 1500;

// Balance-path row capacity: the plan's hard ceiling is 1.5x the per-rank mean of the caller's group-wide row
// budget (tokens x topk x EP); the device forced-migration phase keeps every rank under it, so rows are moved,
// never truncated. W = ceil(3 * rowBound / (2 * EP)).
static int64_t DfcBalanceMaxOutputSize(int64_t rowBound, int64_t epRankSize)
{
    const int64_t num = rowBound * kDfcBalanceRowsPermille;
    const int64_t den = 1000 * epRankSize;
    return (num + den - 1) / den;
}

static uint32_t ResolveDfcSlots(int64_t ranks, int64_t epr, bool balance)
{
    uint32_t slots = 0;
    if (!EnvHelper::ResolveDfcBalanceSlots(static_cast<uint32_t>(ranks), static_cast<uint32_t>(epr),
                                          EnvHelper::DfcBalanceSlotsSetting(balance), slots)) {
        throw std::invalid_argument("dispatch_ffn_combine: invalid " ENV_NAME_DFC_BALANCE_SLOTS " or plan geometry");
    }
    return slots;
}

// 32B window padding, lockstep with BalanceWindowInts in policy/prefill_planner.hpp.
static inline size_t DfcBalanceWindowInts(size_t ints)
{
    return (ints + 7) & ~static_cast<size_t>(7);
}

// Torch dtype -> route weight kind; the single torch-side mapping the route table needs.
static zbal::quant::WeightKind WeightKindOfTorch(at::ScalarType scalarType)
{
    switch (scalarType) {
        case at::kFloat8_e4m3fn:
            return zbal::quant::WeightKind::Fp8E4M3;
        case at::kFloat8_e5m2:
            return zbal::quant::WeightKind::Fp8E5M2;
        case at::ScalarType::Char:
            return zbal::quant::WeightKind::Int8;
        default:
            return zbal::quant::WeightKind::Other;
    }
}

static void CheckDfcW2Grid(uint32_t aicNum)
{
    if (aicNum <= zbal::dfc::kW2CopyAivs / 2U) {
        ZBAL_LOG_ERROR("DFC W2 offload needs a compute block in addition to copy blocks, aicNum="
                       << aicNum << ", copyAivs=" << zbal::dfc::kW2CopyAivs);
        throw std::runtime_error("DFC W2 offload requires at least five AIC blocks");
    }
}

static size_t ComputeDispatchFFNCombineWorkspaceSize(int64_t bs, int64_t h, int64_t ffnDim, int64_t numLocalExperts,
                                                     int64_t epRankSize, int64_t topK, int64_t maxOutputSize,
                                                     uint32_t aicNum, bool balance, uint32_t balanceSlots,
                                                     const zbal::quant::Route &route,
                                                     bool combineRelayEnabled, bool offload = false)
{
    using zbal::dfc::Align128;
    using zbal::dfc::Align256;
    using zbal::dfc::Align512;
    using zbal::dfc::PayloadBytes;

    uint32_t M = static_cast<uint32_t>(bs);
    uint32_t K = static_cast<uint32_t>(h);
    uint32_t N = static_cast<uint32_t>(ffnDim);
    uint32_t EP = static_cast<uint32_t>(epRankSize);
    uint32_t expertPerRank = static_cast<uint32_t>(numLocalExperts);
    size_t maxOutputSizeU = static_cast<size_t>(maxOutputSize);
    uint32_t topKU = static_cast<uint32_t>(topK);
    uint32_t n2 = K;
    uint32_t k2 = N / 2;

    size_t expandedRowIdxSize = Align512(static_cast<size_t>(Align256(M)) * topKU * sizeof(int32_t));
    size_t moeExpertTokenCountSize = Align512(static_cast<size_t>(EP) * expertPerRank * sizeof(int32_t));
    size_t cumsumMMSize = Align512(static_cast<size_t>(EP) * EP * expertPerRank * sizeof(int32_t));
    uint32_t numPerCore = static_cast<uint32_t>(Align128(EP * expertPerRank));
    size_t tokenPerExpertSize = Align512(static_cast<size_t>(EP) * numPerCore * sizeof(int32_t));
    size_t perTokenScale1Size = Align512(maxOutputSizeU * sizeof(float));
    size_t perTokenScale2Size = Align512(maxOutputSizeU * sizeof(float));
    size_t ptrCSize = Align512(maxOutputSizeU * N * sizeof(int16_t));
    size_t ptrC2Size = Align512(maxOutputSizeU * n2 * sizeof(int16_t));
    size_t ptrASize = Align512(PayloadBytes(maxOutputSizeU * K, route.aPayloadBits));
    size_t permutedStride = Align512(PayloadBytes(k2, route.aPayloadBits));
    size_t ptrPermutedTokenSize = Align512(maxOutputSizeU * permutedStride);

    // C2 aliases C: the device gates the aliased GMM2 groups behind SwiGLU, so one max region suffices.
    size_t cRegionSize = ptrCSize > ptrC2Size ? ptrCSize : ptrC2Size;
    // SwiGLU requant rows alias the dispatch-pulled A only while one permuted row (512B-padded stride) stays
    // within the A row stride; must match the host CalcDispatchFFNCombineWorkspaceSize test and the device walk.
    const bool permutedAliasesA = permutedStride <= static_cast<size_t>(PayloadBytes(K, route.aPayloadBits));
    size_t aMaxSize = ptrASize > ptrPermutedTokenSize ? ptrASize : ptrPermutedTokenSize;
    size_t aRegionSize = permutedAliasesA ? aMaxSize : ptrASize + ptrPermutedTokenSize;

    // MXFP8 GMM2 block-scale rows: [maxOutputSize, Align32(Ceil(k2/32))]
    size_t xScale2Row = zbal::dfc::MxScaleTensorRow(k2);
    size_t xScale2Size = Align512(maxOutputSizeU * xScale2Row);
    size_t eprCumsumSize = Align512(static_cast<size_t>(EP) * expertPerRank * sizeof(int32_t));
    size_t softFlagBaseSize = Align512(static_cast<size_t>(EP + 1) * sizeof(int32_t) * 16);

    size_t moeSrcRows = static_cast<size_t>(M) * topKU;
    if (moeSrcRows < maxOutputSizeU) {
        moeSrcRows = maxOutputSizeU;
    }
    size_t moeExpandedXSize = Align512(moeSrcRows * PayloadBytes(K, route.aPayloadBits));

    // MXFP8 e8m0 rows: [moeSrcRows, Align32(Ceil(K/32))] — row stride from the shared DFC layout header.
    size_t mxScaleRow = zbal::dfc::MxScaleTensorRow(K);
    // Scale source region (split layout): sized by the MX e8m0 row for every route; int8 uses a 4B stride within it.
    size_t moeExpandedScaleSize = Align512(moeSrcRows * mxScaleRow);
    size_t moeXScale8Size = Align512(moeSrcRows * mxScaleRow);
    size_t moePerTokenScaleSizeW = Align512(moeSrcRows * sizeof(float));
    size_t ptrCombineOutputSize = Align512(maxOutputSizeU * K * sizeof(int16_t));

    /* Prefill expert-balance plan tables + weight prefetch slots */
    // remain infos and migrate In infos of current rank experts
    size_t planListCap = static_cast<size_t>(expertPerRank) + balanceSlots;

    //// plan table size
    // 4-num tuple. (1)expertId (2)rowBase:expert gmm output write to local offset
    // (3)rows:expert calc token num in current rank (4)slot:expert weights slot id, -1=local
    size_t planExpertListSize = Align512(planListCap * 4 * sizeof(int32_t));
    // receive token cumsum offset, same with rowBase
    size_t planListCumsumSize = Align512(planListCap * sizeof(int32_t));
    // cnt[planListCap][EP], pull token size from other ranks
    size_t planEntrySrcCntSize = Align512(planListCap * EP * sizeof(int32_t));
    // off[planListCap][EP], pull token offset from other ranks
    size_t planEntrySrcOffSize = Align512(planListCap * EP * sizeof(int32_t));
    // every expert remain rows in current rank
    size_t planKeepRowsSize = Align512(static_cast<size_t>(expertPerRank) * sizeof(int32_t));
    // Plan metadata, including the device status, occupies one 32-byte block.
    size_t planMetaSize = Align512(8 * sizeof(int32_t));
    size_t slotsU = balance ? static_cast<size_t>(balanceSlots) : 0;
    // dfc w2 offload: one private w2/s2 slot per planned group; the legacy
    // balanceSlots array still serves w1/s1 and the non-offload path.
    const bool w2On = offload && balance;
    const size_t w2SlotsU = w2On ? static_cast<size_t>(planListCap) : slotsU;
    size_t slotW1Size = zbal::dfc::Align512(slotsU * zbal::dfc::W1SlabBytes(K, N, route.bPayloadBits));
    size_t slotS1Size = zbal::dfc::Align512(slotsU * zbal::dfc::S1SlabBytes(K, N)); // w1 scale slot size
    size_t slotW2Size = zbal::dfc::Align512(w2SlotsU * zbal::dfc::W2SlabBytes(K, N, route.bPayloadBits));
    size_t slotS2Size = zbal::dfc::Align512(w2SlotsU * zbal::dfc::S2SlabBytes(K, N)); // w2 scale slot size
    // dfc w2 offload sync tail (lockstep with the device WorkspaceInfo). Every
    // AIC keeps computing, so the GMM1 stage array spans the launched AIC count;
    // the arrival array spans only the dedicated copy lanes.
    const uint32_t launchedAic = aicNum;
    const size_t w2Gmm1StageSize = zbal::dfc::Align512(
        w2On ? static_cast<size_t>(launchedAic) * zbal::dfc::DFC_SWIGLU_DONE_CHUNKS * zbal::dfc::kW2Gmm1ReadyStride
             : 0);
    size_t w2ArriveSize = zbal::dfc::Align512(w2On ? zbal::dfc::kW2CopyAivs * zbal::dfc::kW2ArriveStride : 0);

    // GM planner scratch (cnt/srcPrefix row store + alloc + allocMe)
    size_t planGmScratchSize = 0;
    if (balance) {
        const size_t eU = static_cast<size_t>(EP) * expertPerRank;
        planGmScratchSize = Align512(static_cast<size_t>(EP) * DfcBalanceWindowInts(eU + 1) * sizeof(int32_t)) +
                            Align512(static_cast<size_t>(EP) * DfcBalanceWindowInts(eU) * sizeof(int32_t)) +
                            Align512(eU * sizeof(int32_t));
    }

    const size_t dispatchChunkSize =
        balance ? Align512(zbal::dfc::DfcDispatchChunkBytes(maxOutputSizeU, planListCap)) : 0;
    // Dispatch-ready handshake: one 32B flag block per plan group.
    size_t dispatchReadySize = Align512(planListCap * 8 * sizeof(uint32_t));
    size_t weightReadySize = Align512(planListCap * 8 * sizeof(uint32_t));
    // SwiGLU-chunk counters, then the per-AIC GMM2 progress slots.
    size_t swigluDoneSize = Align512(static_cast<size_t>(zbal::dfc::DFC_SWIGLU_DONE_BYTES)) +
                            Align512(static_cast<size_t>(zbal::dfc::DfcGmm2ProgressBytes(launchedAic)));
    // Shared-expert workspace regions (always reserved); must cover the device and host size calculations.
    // The fp8 route keeps per-32 e8m0 rows (MxScaleTensorRow) and int8 one float per token row. This sizing
    // path cannot see the weight dtype (int8 and fp8 carry the same 8-bit payload widths), so it reserves the
    // wider MX scale rows for both: the surplus is M*(MxScaleTensorRow()-4) bytes, and the host validates the
    // launch against its own route-aware requirement, so a conservative answer here is always safe.
    const size_t sharedAScaleRow = zbal::dfc::MxScaleTensorRow(K);
    const size_t sharedS2ScaleRow = zbal::dfc::MxScaleTensorRow(k2);
    const size_t sharedPermutedStride = Align512(PayloadBytes(k2, route.aPayloadBits));
    const size_t sharedRegionSize =
        Align512(static_cast<size_t>(M) * PayloadBytes(K, route.aPayloadBits)) +
        Align512(static_cast<size_t>(M) * sharedAScaleRow) + Align512(static_cast<size_t>(M) * N * sizeof(int16_t)) +
        Align512(static_cast<size_t>(M) * sharedPermutedStride) + Align512(static_cast<size_t>(M) * sharedS2ScaleRow) +
        Align512(static_cast<size_t>(M) * K * sizeof(int16_t)) + Align512(static_cast<size_t>(M) * K * sizeof(int16_t));

    size_t cocWorkspace = expandedRowIdxSize + moeExpertTokenCountSize + cumsumMMSize * 2 + tokenPerExpertSize +
                          perTokenScale1Size + perTokenScale2Size + cRegionSize + aRegionSize + xScale2Size +
                          eprCumsumSize + softFlagBaseSize + moeExpandedXSize + moeExpandedScaleSize + moeXScale8Size +
                          moePerTokenScaleSizeW +
                          ptrCombineOutputSize + planExpertListSize + planListCumsumSize + planEntrySrcCntSize +
                          planEntrySrcOffSize + planKeepRowsSize + planMetaSize + slotW1Size + slotS1Size + slotW2Size +
                          slotS2Size + w2Gmm1StageSize + w2ArriveSize + planGmScratchSize + dispatchReadySize +
                          weightReadySize + dispatchChunkSize + swigluDoneSize + sharedRegionSize;
    if (combineRelayEnabled) {
        cocWorkspace += zbal::dfc::DfcRelayLayout(EP).Bytes(expertPerRank + static_cast<uint32_t>(slotsU));
    }

    size_t initRoutingWorkspace = static_cast<size_t>(M) * topKU * sizeof(float) * 2 * 3 +
                                  static_cast<size_t>(M) * topKU * sizeof(int32_t) * 2 +
                                  static_cast<size_t>(aicNum * 2) * 2 * sizeof(int32_t) + 16 * 1024 * 1024;

    return kDfcSystemNeedWorkspace + cocWorkspace + initRoutingWorkspace;
}

// Every shape narrows to uint32 inside the size formula, so out-of-range values must fail here.
static void CheckDfcWorkspaceShape(int64_t bs, int64_t h, int64_t ffnDim, int64_t numLocalExperts, int64_t epRankSize,
                                   int64_t topk)
{
    constexpr int64_t u32Max = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    auto reject = [&](const char *what) {
        ZBAL_LOG_ERROR("dfc workspace shape: " << what << ", bs=" << bs << " h=" << h << " ffnDim=" << ffnDim
                                               << " numLocalExperts=" << numLocalExperts << " epRankSize=" << epRankSize
                                               << " topk=" << topk);
        throw std::invalid_argument(std::string("dispatch_ffn_combine workspace: ") + what);
    };
    if (bs <= 0 || bs > u32Max) {
        reject("bs must be in [1, UINT32_MAX]");
    }
    if (h <= 0 || h > u32Max) {
        reject("h must be in [1, UINT32_MAX]");
    }
    if (ffnDim <= 0 || ffnDim > u32Max) {
        reject("ffn_dim must be in [1, UINT32_MAX]");
    }
    if (numLocalExperts <= 0 || numLocalExperts > u32Max) {
        reject("num_local_experts must be in [1, UINT32_MAX]");
    }
    if (epRankSize <= 0 || epRankSize > u32Max) {
        reject("ep_rank_size must be in [1, UINT32_MAX]");
    }
    if (topk <= 0 || topk > u32Max) {
        reject("topk must be in [1, UINT32_MAX]");
    }
    if (bs > u32Max / topk) {
        reject("bs * topk must be in [1, UINT32_MAX]");
    }
}

// Row capacity the workspace is sized for. With balance on, maxOutputSize is the caller's group-wide row budget
// (tokens x topk x EP) and the launch reserves 1.5x its per-rank mean. The device clips excess rows.
static int64_t ResolveDfcWorkspaceRows(int64_t cap, int64_t maxOutputSize, bool balance, int64_t epRankSize)
{
    constexpr int64_t u32Max = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    int64_t rows = maxOutputSize < 0 ? cap : maxOutputSize;
    if (balance) {
        // A caller without a bound falls back to this rank's own picks scaled to the group; that is only
        // group-uniform when every rank sends the same token count.
        const int64_t rowBound = maxOutputSize > 0 ? maxOutputSize : cap * epRankSize;
        rows = DfcBalanceMaxOutputSize(rowBound, epRankSize);
        if (rows < cap) {
            ZBAL_LOG_ERROR("maxOutputSize=" << maxOutputSize << " is not the group row bound, rows=" << rows
                                            << " < bs*topk=" << cap << ", epRankSize=" << epRankSize);
            throw std::invalid_argument("dispatch_ffn_combine: max_output_size must be the group row bound");
        }
    }
    if (rows > u32Max) {
        ZBAL_LOG_ERROR("rows=" << rows << " exceed UINT32_MAX, cap=" << cap << " balance=" << balance
                               << ", epRankSize=" << epRankSize);
        throw std::invalid_argument("dispatch_ffn_combine workspace: max_output_size must be in [1, UINT32_MAX]");
    }
    return rows;
}

// The dl-op table loads on demand: a size-only caller (no Buffer yet) has not loaded it.
static uint32_t QueryDfcAicNum(int64_t bs, int64_t h, int64_t ffnDim)
{
    uint32_t aicNum = 0;
    auto ret = underapi::DlCannApi::AclrtGetAICCountInCurrentThread(&aicNum);
    if (ret == Z_DL_FUNCTION_UNLOAD) {
        const auto loadRet = zbal_load_library();
        if (loadRet != 0) {
            ZBAL_LOG_ERROR("zbal_load_library failed, ret=" << loadRet << ", check ASCEND_HOME_PATH, bs=" << bs
                                                            << " h=" << h << " ffnDim=" << ffnDim);
        }
        ret = underapi::DlCannApi::AclrtGetAICCountInCurrentThread(&aicNum);
    }
    if (ret != 0 || aicNum == 0) {
        ZBAL_LOG_ERROR("failed to get AIC core count, ret=" << ret << ", aicNum=" << aicNum << ", bs=" << bs
                                                            << " h=" << h << " ffnDim=" << ffnDim);
        throw std::runtime_error("dispatch_ffn_combine workspace: failed to get AIC core count, ret=" +
                                 std::to_string(ret) + ", need CANN initialized (ASCEND_HOME_PATH and a live device)");
    }
    return aicNum;
}

int64_t GetDfcWorkspaceSize(int64_t bs, int64_t h, int64_t ffnDim, int64_t numLocalExperts, int64_t epRankSize,
                            int64_t topk, int64_t maxOutputSize, int64_t scenarioMode, int64_t quantMode,
                            int64_t w2Offload)
{
    CheckDfcWorkspaceShape(bs, h, ffnDim, numLocalExperts, epRankSize, topk);
    const int64_t cap = bs * topk;
    const bool balance = EnvHelper::DfcWorkspaceBalanceEnabled(scenarioMode);
    const uint32_t slots = ResolveDfcSlots(epRankSize, numLocalExperts, balance);
    const int64_t rows = ResolveDfcWorkspaceRows(cap, maxOutputSize, balance, epRankSize);

    uint32_t aicNum = QueryDfcAicNum(bs, h, ffnDim);
    // Mirror the host launch override so the sized workspace matches the launched block count (AIV cores = 2x).
    const uint32_t cfgBlockNum = EnvHelper::DfcBlockNum();
    if (cfgBlockNum > 0 && cfgBlockNum <= aicNum) {
        aicNum = cfgBlockNum;
    }

    // Only the payload widths feed the size formula, so the weight dtype beyond that is irrelevant here.
    const zbal::quant::Route route = zbal::quant::RouteOf(quantMode, zbal::quant::WeightKind::Other);
    if (w2Offload != 0) {
        CheckDfcW2Grid(aicNum);
    }
    // The query has no weight tensor. Include relay space for prefill that may use MXFP8 weights.
    const bool relayEnabled = EnvHelper::DfcCombineRelayEnabled(scenarioMode, route.id != zbal::quant::RouteId::Mx4A8,
                                                                static_cast<uint32_t>(epRankSize));
    const size_t bytes = ComputeDispatchFFNCombineWorkspaceSize(bs, h, ffnDim, numLocalExperts, epRankSize, topk, rows,
                                                                 aicNum, balance, slots, route, relayEnabled,
                                                                 w2Offload != 0);
    return static_cast<int64_t>((bytes + kDfcWorkspaceAlignBytes - 1) / kDfcWorkspaceAlignBytes *
                                kDfcWorkspaceAlignBytes);
}
#endif // ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED

constexpr int PADDING_SIZE = 1;
constexpr size_t COMM_NAME_LEN = 128;
constexpr int A2_MAX_HCCS_PEERS = 8;
int g_magicVal = 0;

using namespace underapi;
using namespace zbal;

const zbal_tensor_info_t transfer_tensor_info(const torch::Tensor &ori_tensor, const int rank = 0,
                                              std::string name = "")
{
    (void)rank;
    (void)name;
    zbal_tensor_info_t result{};

    result.data = const_cast<void *>(ori_tensor.data_ptr());
    auto at_type = ori_tensor.scalar_type();
    switch (at_type) {
        case at::ScalarType::Char:
            result.dataType = ZBAL_DATA_TYPE_INT8;
            break;
        case at::ScalarType::Short:
            result.dataType = ZBAL_DATA_TYPE_INT16;
            break;
        case at::ScalarType::Int:
            result.dataType = ZBAL_DATA_TYPE_INT32;
            break;
        case at::ScalarType::Half:
            result.dataType = ZBAL_DATA_TYPE_FP16;
            break;
        case at::ScalarType::Long:
            result.dataType = ZBAL_DATA_TYPE_INT64;
            break;
        case at::ScalarType::Bool:
            result.dataType = ZBAL_DATA_TYPE_UINT8;
            break;
        case at::ScalarType::Float:
            result.dataType = ZBAL_DATA_TYPE_FP32;
            break;
        case at::ScalarType::Double:
            result.dataType = ZBAL_DATA_TYPE_FP64;
            break;
        case at::ScalarType::BFloat16:
            result.dataType = ZBAL_DATA_TYPE_BFP16;
            break;
        case at::ScalarType::Float8_e4m3fn:
            result.dataType = ZBAL_DATA_TYPE_FP8_E4M3;
            break;
        case at::ScalarType::Float8_e5m2:
            result.dataType = ZBAL_DATA_TYPE_FP8_E5M2;
            break;
#ifdef ZBAL_ASCEND_NPU_A5
        case at::ScalarType::Float4_e2m1fn_x2:
            result.dataType = ZBAL_DATA_TYPE_FP4_E2M1X2;
            break;
        case at::ScalarType::Float8_e8m0fnu:
            result.dataType = ZBAL_DATA_TYPE_E8M0;
            break;
#endif
        default:
            throw std::runtime_error("Unsupported torch scalar type.");
    }

    const auto &sizes = ori_tensor.sizes();
    result.dim = static_cast<uint16_t>(sizes.size());
    if (result.dim > ZBAL_MAX_TENSOR_DIM) {
        throw std::runtime_error("Tensor dimension exceeds maximum supported.");
    }
    for (size_t i = 0; i < sizes.size(); ++i) {
        result.shape[i] = static_cast<uint32_t>(sizes[i]);
    }
    return result;
}

Buffer::Buffer(int rank, int num_ranks, int64_t num_nvl_bytes, int64_t num_rdma_bytes, bool low_latency_mode,
               std::string moe_group_name)
    : rank(rank), num_ranks(num_ranks), num_nvl_bytes(num_nvl_bytes), num_rdma_bytes(num_rdma_bytes),
      low_latency_mode(low_latency_mode), moe_group_name(moe_group_name)
{
    ZBAL_ASSERT_S(0 <= rank and rank < num_ranks, "rank check failed:", Z_INVALID_VALUE);
    ZBAL_CHECK_S(DlCannApi::AclrtGetDevice(&device_id) == ACL_SUCCESS, "get device_id failed");
    ZBAL_CHECK_S(!moe_group_name.empty() and moe_group_name.size() < COMM_NAME_LEN, "moe_group_name check failed:");

    comm_ = zbal_comm_get_by_name(moe_group_name.c_str());
    std::cout << "[init] rank:" << rank << ", group_name: " << moe_group_name << std::endl;
    ZBAL_CHECK_S(comm_ != nullptr, "get zbal_comm failed");

    soc_version = op::GetCurrentPlatformInfo().GetSocVersion();
    num_rdma_ranks = 1;
    num_nvl_ranks = num_ranks;
    rdma_rank = rank;
    nvl_rank = rank;
    uint32_t aivCount = 0;
    (void)DlCannApi::AclrtGetAIVCountInCurrentThread(&aivCount);
    num_aiv_cores_ = static_cast<int>(aivCount);

    if (soc_version == op::SocVersion::ASCEND910B) {
        ZBAL_ASSERT_S(num_ranks < A2_MAX_HCCS_PEERS || num_ranks % A2_MAX_HCCS_PEERS == 0,
                      "num_ranks check failed:", Z_INVALID_VALUE);
        num_rdma_ranks = std::max(1, num_ranks / A2_MAX_HCCS_PEERS);
        num_nvl_ranks = std::min(num_ranks, A2_MAX_HCCS_PEERS);
        rdma_rank = rank / A2_MAX_HCCS_PEERS;
        nvl_rank = rank % A2_MAX_HCCS_PEERS;
        num_max_hccs_peers = A2_MAX_HCCS_PEERS;
    } else {
        ZBAL_ASSERT_S(num_ranks < static_cast<int>(ZBAL_MAX_RANK_SIZE) || num_ranks % ZBAL_MAX_RANK_SIZE == 0,
                      "num_ranks check failed:", Z_INVALID_VALUE);
        num_max_hccs_peers = ZBAL_MAX_RANK_SIZE;
    }
}

Buffer::~Buffer() noexcept(false) {}

bool Buffer::is_available() const
{
    return available;
}

bool Buffer::is_internode_available() const
{
    // Current version does not support internode
    return is_available() and num_ranks > num_max_hccs_peers;
}

int Buffer::get_num_rdma_ranks() const
{
    return num_rdma_ranks;
}

int Buffer::get_rdma_rank() const
{
    return rdma_rank;
}

void Buffer::clean_low_latency_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts)
{
    (void)num_max_dispatch_tokens_per_rank;
    (void)hidden;
    (void)num_experts;
    return;
}

at::Tensor Buffer::get_send_token_idx() const
{
    return send_token_idx;
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, std::optional<EventHandle>>
Buffer::get_dispatch_layout(const torch::Tensor &topk_idx, int num_experts, std::optional<EventHandle> &previous_event,
                            bool async, bool allocate_on_comm_stream)
{
    (void)async;
    (void)previous_event;
    (void)allocate_on_comm_stream;
    ZBAL_CHECK_S(topk_idx.dim() == 2, "Layout: check topk_idx dim failed");
    ZBAL_CHECK_S(topk_idx.is_contiguous(), "Layout: check topk_idx contiguous failed");
    ZBAL_CHECK_S(num_experts > 0, "Layout: check num_experts failed:", num_experts);

    int num_tokens = static_cast<int>(topk_idx.size(0));
    int num_topk = static_cast<int>(topk_idx.size(1));
    auto device = topk_idx.device();
    auto num_tokens_per_expert = at::empty({num_experts}, at::dtype(at::kInt).device(device));
    auto num_tokens_per_rank = at::empty({num_ranks}, at::dtype(at::kInt).device(device));
    auto is_token_in_rank = at::empty({num_tokens, num_ranks}, at::dtype(at::kInt).device(device));
    auto send_token_idx = at::empty({num_tokens, num_topk}, at::dtype(at::kInt).device(device));
    auto num_tokens_per_rdma_rank = std::optional<torch::Tensor>();
    if (is_internode_available()) {
        num_tokens_per_rdma_rank = at::empty({num_rdma_ranks}, dtype(at::kInt).device(device));
    }
    int blocks = num_aiv_cores_;
    auto block_expert_cumsum = at::empty({num_experts * blocks}, at::dtype(at::kInt).device(device));
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);
    int64_t flags = 0;

    // tensor to zbal_tensor_info_t
    auto topk_idx_info = transfer_tensor_info(topk_idx);
    auto num_tokens_per_rank_info = transfer_tensor_info(num_tokens_per_rank);
    auto num_tokens_per_expert_info = transfer_tensor_info(num_tokens_per_expert);
    auto send_token_idx_info = transfer_tensor_info(send_token_idx);
    auto block_expert_cumsum_info = transfer_tensor_info(block_expert_cumsum);

    std::function<int()> acl_call;
    acl_call = [this, topk_idx_info, num_tokens, num_experts, num_topk, num_tokens_per_rank_info,
                num_tokens_per_expert_info, send_token_idx_info, block_expert_cumsum_info, acl_stream, flags]() -> int {
        auto api_ret = zbal_dispatch_normal_layout(
            &topk_idx_info, num_tokens, num_experts, num_topk, &num_tokens_per_rank_info, &num_tokens_per_expert_info,
            &send_token_idx_info, &block_expert_cumsum_info, this->comm_, acl_stream, flags);
        return api_ret;
    };
    at_npu::native::OpCommand::RunOpApiV2("zbal_dispatch_normal_layout", acl_call);

    std::optional<EventHandle> event;
    this->send_token_idx = send_token_idx;

    return {num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event};
}

std::tuple<at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<at::Tensor>,
           std::vector<int>, at::Tensor, at::Tensor, std::optional<EventHandle>>
Buffer::intranode_dispatch(const at::Tensor &x, const std::optional<at::Tensor> &x_scales,
                           const std::optional<at::Tensor> &topk_idx, const std::optional<at::Tensor> &topk_weights,
                           const std::optional<at::Tensor> &num_tokens_per_rank, const at::Tensor &is_token_in_rank,
                           const std::optional<at::Tensor> &num_tokens_per_expert, int num_worst_tokens,
                           const Config &config, std::optional<EventHandle> &previous_event, bool async,
                           bool allocate_on_comm_stream, bool use_quant, const std::string &quant_type)
{
    (void)x_scales;
    (void)topk_weights;
    (void)is_token_in_rank;
    (void)num_worst_tokens;
    (void)config;
    (void)previous_event;
    (void)async;
    (void)allocate_on_comm_stream;
    auto device = x.device();

    auto recv_topk_idx = std::optional<at::Tensor>();
    auto recv_topk_weights = std::optional<at::Tensor>();
    // Wait streams
    std::optional<EventHandle> event;

    ZBAL_CHECK_S(num_tokens_per_rank.has_value(), "num_tokens_per_rank is empty");
    ZBAL_CHECK_S(num_tokens_per_expert.has_value(), "num_tokens_per_expert is empty");

    // Type checks
    ZBAL_CHECK_S(num_tokens_per_expert->scalar_type() == at::kInt, "num_tokens_per_expert scalar type is not kInt");
    ZBAL_CHECK_S(num_tokens_per_rank->scalar_type() == at::kInt, "num_tokens_per_rank scalar type is not kInt");

    // Shape and contiguous checks
    ZBAL_CHECK_S(x.dim() == 2 and x.is_contiguous(), "x dim not 2 or not comtiguous");
    ZBAL_CHECK_S(num_tokens_per_expert->dim() == 1 and num_tokens_per_expert->is_contiguous(),
                 "num_tokens_per_expert check failed");
    ZBAL_CHECK_S(num_tokens_per_expert->size(0) % num_ranks == 0, "num_tokens_per_expert check failed");
    ZBAL_CHECK_S(num_tokens_per_rank->dim() == 1 and num_tokens_per_rank->is_contiguous(),
                 "num_tokens_per_rank check failed");
    ZBAL_CHECK_S(num_tokens_per_rank->size(0) == num_ranks, "num_tokens_per_rank check failed");

    auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1));
    auto num_experts = static_cast<int>(num_tokens_per_expert->size(0));
    ZBAL_CHECK_S(num_experts > 0, "num_experts check failed");
    auto num_local_experts = static_cast<int>(num_experts / num_ranks);
    auto new_num_tokens_per_expert = num_tokens_per_expert.value();
    auto send_token_idx = this->send_token_idx;

    // Top-k checks
    int num_topk = 0;
    ZBAL_CHECK_S(topk_idx.has_value(), "topk_idx is empty");
    if (topk_idx.has_value()) {
        num_topk = static_cast<int>(topk_idx->size(1));
        (void)num_topk;
        ZBAL_CHECK_S(num_tokens == topk_idx->size(0), "topk_idx check failed");
        ZBAL_CHECK_S(topk_idx->dim() == 2 and topk_idx->is_contiguous(), "topk_idx check failed");
    }
    auto expert_ids = topk_idx.value().to(at::kInt);
    int topk_num = static_cast<int>(expert_ids.size(1));

    std::vector<int> num_recv_tokens_per_expert_list;
    // indicates the value type of the output num_recv_tokens_per_expert_list, with a range of [0, 1]
    // 0 means the prefix sum of the number of tokens received by each expert;
    // 1 means the number of tokens received by each expert (default)
    int expert_token_nums_type = get_value_from_env("MOE_EXPERT_TOKEN_NUMS_TYPE", 1);
    ZBAL_CHECK_S(expert_token_nums_type == 1 or expert_token_nums_type == 0, "expert_token_nums_type is invalid");

    int send_per_group = 1; // (send_to_expert_num,)
    int send_count = send_per_group * num_experts;
    auto recv_data = torch::empty({num_ranks, num_experts}, at::dtype(at::kInt).device(device));
    auto recv_tokens_per_expert = torch::empty({num_local_experts}, at::dtype(at::kLong).device(device));
    auto put_offset = torch::empty({num_ranks, num_experts}, at::dtype(at::kInt).device(device));
    auto balance_matrix = torch::empty({num_ranks, num_ranks * 2}, at::dtype(at::kInt).device(device));
    auto total_recv_token = torch::empty({1}, at::dtype(at::kInt).device(device));
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);
    int64_t flags = 0;

    // tensor to zbal_tensor_info_t
    auto num_tokens_per_expert_info = transfer_tensor_info(new_num_tokens_per_expert);
    auto recv_data_info = transfer_tensor_info(recv_data);
    auto recv_tokens_per_expert_info = transfer_tensor_info(recv_tokens_per_expert); // out
    auto put_offset_info = transfer_tensor_info(put_offset);                         // out
    auto balance_matrix_info = transfer_tensor_info(balance_matrix);                 // out
    auto total_recv_token_info = transfer_tensor_info(total_recv_token);             // out

    auto x_info = transfer_tensor_info(x);
    auto expert_ids_info = transfer_tensor_info(expert_ids);
    auto send_token_idx_info = transfer_tensor_info(send_token_idx);

    // call notify
    std::function<int()> acl_call_notify;
    acl_call_notify = [this, num_tokens_per_expert_info, send_count, topk_num, recv_data_info, total_recv_token_info,
                       recv_tokens_per_expert_info, put_offset_info, balance_matrix_info, acl_stream, flags]() -> int {
        auto api_ret = zbal_dispatch_normal_notify(
            &num_tokens_per_expert_info, send_count, topk_num, &recv_data_info, &total_recv_token_info,
            &recv_tokens_per_expert_info, &put_offset_info, &balance_matrix_info, this->comm_, acl_stream, flags);
        return api_ret;
    };
    at_npu::native::OpCommand::RunOpApiV2("zbal_dispatch_normal_notify", acl_call_notify);

    int total_recv_cnt = total_recv_token.item<int>();
    int num_recv_tokens = total_recv_cnt;
    int num_alloc_rows = (num_recv_tokens > 0) ? num_recv_tokens : num_tokens;
    zbal_quant_mode_t quant_mode = NO_QUANT;
    at::ScalarType expandx_dtype = x.scalar_type();
    at::ScalarType scales_dtype = at::kFloat;
    if (use_quant) {
        if (quant_type == "int8") {
            quant_mode = QUANT_BF16_2_INT8;
            expandx_dtype = at::kChar;
#ifdef ZBAL_ASCEND_NPU_A5
        } else if (quant_type == "mx_fp8_e4m3") {
            quant_mode = QUANT_BF16_2_FP8_E4M3;
            expandx_dtype = at::kFloat8_e4m3fn;
            scales_dtype = at::kFloat8_e8m0fnu;
        } else if (quant_type == "mx_fp8_e5m2") {
            quant_mode = QUANT_BF16_2_FP8_E5M2;
            expandx_dtype = at::kFloat8_e5m2;
            scales_dtype = at::kFloat8_e8m0fnu;
#endif
        } else {
            ZBAL_CHECK_S(false, "unsupported quant_type: ", quant_type);
        }
    }
    at::Tensor expandx_out = torch::empty({num_alloc_rows, hidden}, at::dtype(expandx_dtype).device(device));
    at::Tensor dynamic_scales_out =
        (quant_mode == QUANT_BF16_2_FP8_E4M3 || quant_mode == QUANT_BF16_2_FP8_E5M2)
            ? torch::empty({num_alloc_rows * hidden / static_cast<int>(kMxBlockSize)},
                           at::dtype(scales_dtype).device(device))
            : torch::empty({use_quant ? num_alloc_rows : 1}, at::dtype(scales_dtype).device(device));
    {
        // tensor to zbal_tensor_info_t
        auto expandx_out_info = transfer_tensor_info(expandx_out);
        auto dynamic_scales_out_info = transfer_tensor_info(dynamic_scales_out);

        // call dispatch
        std::function<int()> acl_call_dispatch;
        acl_call_dispatch = [this, x_info, expert_ids_info, send_token_idx_info, put_offset_info, balance_matrix_info,
                             num_experts, quant_mode, expandx_out_info, dynamic_scales_out_info, acl_stream,
                             flags]() -> int {
            auto api_ret = zbal_dispatch_normal(&x_info, &expert_ids_info, &send_token_idx_info, &put_offset_info,
                                                &balance_matrix_info, num_experts, quant_mode, &expandx_out_info,
                                                &dynamic_scales_out_info, this->comm_, acl_stream, flags);
            return api_ret;
        };
        at_npu::native::OpCommand::RunOpApiV2("zbal_dispatch_normal", acl_call_dispatch);
    }

    // Narrow to 0 rows when this rank received no tokens, so that GroupedMatmul sees recv_x.rows == 0
    // matching the all-zero group_list. The scales are narrowed as well, otherwise their length no
    // longer matches the 0-token hidden states.
    if (num_recv_tokens == 0) {
        expandx_out = expandx_out.narrow(0, 0, 0);
        if (use_quant) {
            dynamic_scales_out = dynamic_scales_out.narrow(0, 0, 0);
        }
    }

    auto recv_token_per_exp_cpu = recv_tokens_per_expert.to(at::kCPU);
    auto recv_token_per_exp_ptr = recv_token_per_exp_cpu.data_ptr<int64_t>();

    int token_cnt = 0;
    for (int local_e = 0; local_e < num_local_experts; ++local_e) {
        int current_tokens = static_cast<int>(recv_token_per_exp_ptr[local_e]);
        token_cnt = (expert_token_nums_type == 0) ? token_cnt + current_tokens : current_tokens;
        num_recv_tokens_per_expert_list.emplace_back(token_cnt);
    }
    // Return values
    return {expandx_out, dynamic_scales_out, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list,
            put_offset,  balance_matrix,     event};
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
Buffer::intranode_combine(const torch::Tensor &x, const torch::Tensor &topk_idx,
                          const std::optional<torch::Tensor> &topk_weights, const torch::Tensor &put_offset,
                          const torch::Tensor &balance_matrix, std::optional<EventHandle> &previous_event, bool async,
                          bool allocate_on_comm_stream)
{
    (void)previous_event;
    (void)async;
    (void)allocate_on_comm_stream;
    ZBAL_CHECK_S(x.dim() == 2 and x.is_contiguous(), "x dim not 2 or not comtiguous");
    ZBAL_CHECK_S(topk_idx.dim() == 2 and topk_idx.is_contiguous(), "topk_idx dim not 2 or not comtiguous");
    ZBAL_CHECK_S(balance_matrix.dim() == 2 and balance_matrix.is_contiguous(),
                 "balance_matrix dim not 2 or not comtiguous");
    auto recv_x = x;
    auto expert_ids = topk_idx.to(at::kInt);

    const int num_topk = static_cast<int>(expert_ids.size(1));
    const int hidden = static_cast<int>(recv_x.size(1));

    ZBAL_CHECK_S(topk_weights.has_value(), "topk_weights is empty");
    if (topk_weights.has_value()) {
        ZBAL_CHECK_S(topk_weights->dim() == 2 and topk_weights->is_contiguous(),
                     "topk_weights dim not 2 or not comtiguous");
        ZBAL_CHECK_S(num_topk == topk_weights->size(1), "topk_weights shape check failed");
        ZBAL_CHECK_S(topk_weights->scalar_type() == at::kFloat, "topk_weights scalar type check failed");
    }
    auto expert_scales = topk_weights.value();
    uint16_t moe_expert_number = static_cast<uint16_t>(put_offset.size(1));
    auto send_token_idx = this->send_token_idx;

    auto combined_x = torch::empty({expert_scales.size(0), hidden}, x.options());
    std::optional<torch::Tensor> recv_topk_weights;
    std::optional<EventHandle> event;
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);
    int64_t flags = 0;

    // Always launch the combine kernel, even when recv_x has 0 rows.
    // The combine kernel has cross-rank barriers (SetSyncFlag/WaitSyncFlag for
    // FLAG and STATE) identical to dispatch_normal. If any rank skips the
    // kernel, other ranks deadlock at WaitSyncFlag. When this rank has 0 tokens,
    // the kernel's internal loops skip empty ranges but still execute barriers,
    // keeping all ranks in sync.
    // tensor to zbal_tensor_info_t
    auto recv_x_info = transfer_tensor_info(recv_x);
    auto put_offset_info = transfer_tensor_info(put_offset);
    auto expert_scales_info = transfer_tensor_info(expert_scales);
    auto expert_ids_info = transfer_tensor_info(expert_ids);
    auto send_token_idx_info = transfer_tensor_info(send_token_idx);
    auto balance_matrix_info = transfer_tensor_info(balance_matrix);
    auto combined_x_info = transfer_tensor_info(combined_x);

    // call combine
    std::function<int()> acl_call;
    acl_call = [this, recv_x_info, put_offset_info, expert_scales_info, expert_ids_info, send_token_idx_info,
                balance_matrix_info, moe_expert_number, combined_x_info, acl_stream, flags]() -> int {
        auto api_ret = zbal_combine_normal(&recv_x_info, &put_offset_info, &expert_scales_info, &expert_ids_info,
                                           &send_token_idx_info, &balance_matrix_info, moe_expert_number,
                                           &combined_x_info, this->comm_, acl_stream, flags);
        return api_ret;
    };
    at_npu::native::OpCommand::RunOpApiV2("zbal_combine_normal", acl_call);

    return {combined_x, recv_topk_weights, event};
}

std::tuple<at::Tensor, std::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor, std::optional<EventHandle>,
           std::optional<std::function<void()>>>
Buffer::low_latency_dispatch(const at::Tensor &x, const at::Tensor &topk_idx,
                             const std::optional<at::Tensor> &cumulative_local_expert_recv_stats,
                             int64_t num_max_dispatch_tokens_per_rank, int64_t num_experts, bool async,
                             bool return_recv_hook, const std::string &quant_mode_name)
{
    (void)cumulative_local_expert_recv_stats;
    (void)async;
    (void)return_recv_hook;
    g_magicVal += 1;
    this->is_padding = false;
    at::Tensor new_x = x;
    this->new_topk_idx = topk_idx;
    if (topk_idx.size(0) < PADDING_SIZE) {
        this->is_padding = true;
        this->padding_cnt = PADDING_SIZE - topk_idx.size(0);
        std::vector<at::Tensor> x_blocks;
        std::vector<at::Tensor> topk_blocks;
        if (topk_idx.size(0) != 0) {
            x_blocks.emplace_back(x);
            topk_blocks.emplace_back(topk_idx);
        } else {
            this->ori_x = x.clone();
        }
        int topk = static_cast<int>(new_topk_idx.size(1));
        for (int i = 0; i < this->padding_cnt; i++) {
            at::Tensor tmp_x = torch::ones({1, x.size(1)}, x.options());
            at::Tensor tmp_topk = torch::arange(0, topk, topk_idx.options()).reshape({1, topk});
            x_blocks.emplace_back(tmp_x);
            topk_blocks.emplace_back(tmp_topk);
        }
        new_x = torch::cat(x_blocks, 0);
        this->new_topk_idx = torch::cat(topk_blocks, 0);
    }

    auto expert_ids = new_topk_idx;
    int shared_expert_rank_num = get_value_from_env("MOE_SHARED_EXPERT_RANK_NUM", 0);
    ZBAL_CHECK_S(shared_expert_rank_num < num_ranks, "MOE_SHARED_EXPERT_RANK_NUM is invalid");

    auto num_tokens = static_cast<int>(new_x.size(0)), hidden = static_cast<int>(new_x.size(1));
    auto num_topk = static_cast<int>(new_topk_idx.size(1));
    auto num_local_experts = num_experts / (num_ranks - shared_expert_rank_num);
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);

    int64_t global_bs = std::max(new_topk_idx.size(0), num_max_dispatch_tokens_per_rank) * num_ranks;
    auto num_max_tokens = 0;
    if (rank < shared_expert_rank_num) {
        num_max_tokens = global_bs / shared_expert_rank_num;
        num_local_experts = 1;
    } else { // moe expert
        num_max_tokens = global_bs * num_local_experts;
    }
    int localMagic = g_magicVal;
    auto max_size = std::max(num_tokens * num_topk, num_max_tokens * 128);
    // Quant selection: MXFP8 (block-wise e8m0 scales) is A5-only; int8 is supported on all devices.
    int64_t quant_mode = NO_QUANT;
    at::ScalarType expandx_dtype = at::kBFloat16;
    at::ScalarType scales_dtype = at::kFloat;
    if (quant_mode_name == "int8") {
        quant_mode = QUANT_BF16_2_INT8;
        expandx_dtype = at::kChar;
#ifdef ZBAL_ASCEND_NPU_A5
    } else if (quant_mode_name == "mx_fp8_e4m3") {
        quant_mode = QUANT_BF16_2_FP8_E4M3;
        expandx_dtype = at::kFloat8_e4m3fn;
        scales_dtype = at::kFloat8_e8m0fnu;
    } else if (quant_mode_name == "mx_fp8_e5m2") {
        quant_mode = QUANT_BF16_2_FP8_E5M2;
        expandx_dtype = at::kFloat8_e5m2;
        scales_dtype = at::kFloat8_e8m0fnu;
#endif
    } else {
        ZBAL_CHECK_S(quant_mode_name == "none", "unsupported quant_mode_name: ", quant_mode_name);
    }
    const bool is_mxfp8_quant = (quant_mode == QUANT_BF16_2_FP8_E4M3) || (quant_mode == QUANT_BF16_2_FP8_E5M2);
    // Allocate packed tensors
    auto device = x.device();
    auto packed_recv_x = at::empty({num_max_tokens, hidden}, at::dtype(expandx_dtype).device(device));
    // MXFP8: one e8m0 scale per 32-element block, otherwise one float scale per token
    auto packed_recv_x_scales = is_mxfp8_quant ? at::empty({num_max_tokens * hidden / static_cast<int>(kMxBlockSize)},
                                                           at::dtype(scales_dtype).device(device))
                                               : at::empty({num_max_tokens}, at::dtype(scales_dtype).device(device));
    auto expandIdx = at::empty({max_size}, at::dtype(at::kInt).device(device));

    at::Tensor ep_recv_count =
        at::empty({num_experts * num_ranks}, at::dtype(at::kInt).device(device)); // A2 non-layered / A3
    auto tp_recv_count = at::empty({1}, at::dtype(at::kInt).device(device));
    auto packed_recv_count = at::empty({num_local_experts}, at::dtype(at::kLong).device(device));

    int enable_neg_one = get_value_from_env("MOE_ENABLE_TOPK_NEG_ONE", 0);
    (void)enable_neg_one;
    int64_t shared_expert_num = 1;
    // indicates the value type of the output packed_recv_count, with a range of [0, 1]
    // 0 means the prefix sum of the number of tokens received by each expert;
    // 1 means the number of tokens received by each expert (default)
    int outType = get_value_from_env("MOE_EXPERT_TOKEN_NUMS_TYPE", 1);
    ZBAL_CHECK_S(outType == 1 or outType == 0, "MOE_EXPERT_TOKEN_NUMS_TYPE is invalid, value: ", outType);
    int64_t expert_token_nums_type = outType;
    int64_t flags = 0;

    // Wait streams
    std::optional<EventHandle> event;
    auto putOffset = at::empty({num_experts * num_ranks}, at::dtype(at::kInt).device(device));
    auto putOffsetStatus = at::empty({num_experts * num_ranks}, at::dtype(at::kFloat).device(device));
    // tensor to zbal_tensor_info_t
    auto new_x_info = transfer_tensor_info(new_x);
    auto expert_ids_info = transfer_tensor_info(expert_ids);
    auto expandx_out_info = transfer_tensor_info(packed_recv_x);
    auto expert_token_nums_out_info = transfer_tensor_info(packed_recv_count);
    auto ep_recv_count_out_info = transfer_tensor_info(ep_recv_count);
    auto expandIdx_out_info = transfer_tensor_info(expandIdx);
    auto dynamic_scales_out_info = transfer_tensor_info(packed_recv_x_scales);
    auto putOffset_info = transfer_tensor_info(putOffset);
    auto putOffsetStatus_info = transfer_tensor_info(putOffsetStatus);

    // call low_latency_dispatch
    std::function<int()> acl_call_low_latency_dispatch;
    acl_call_low_latency_dispatch = [this, new_x_info, expert_ids_info, num_experts, shared_expert_num,
                                     shared_expert_rank_num, quant_mode, global_bs, localMagic, expert_token_nums_type,
                                     expandx_out_info, dynamic_scales_out_info, expandIdx_out_info,
                                     expert_token_nums_out_info, ep_recv_count_out_info, putOffset_info,
                                     putOffsetStatus_info, acl_stream, flags]() -> int {
        auto api_ret = zbal_dispatch_low_latency(
            &new_x_info, &expert_ids_info, num_experts, shared_expert_num, shared_expert_rank_num, quant_mode,
            global_bs, localMagic, expert_token_nums_type, &expandx_out_info, &dynamic_scales_out_info,
            &expandIdx_out_info, &expert_token_nums_out_info, &ep_recv_count_out_info, &putOffset_info,
            &putOffsetStatus_info, this->comm_, acl_stream, flags);
        return api_ret;
    };
    at_npu::native::OpCommand::RunOpApiV2("zbal_dispatch_low_latency", acl_call_low_latency_dispatch);

    // Return values
    return {packed_recv_x, packed_recv_x_scales,        packed_recv_count, expandIdx, ep_recv_count,
            event,         std::function<void()>([] {})};
}

std::tuple<at::Tensor, std::optional<EventHandle>, std::optional<std::function<void()>>>
Buffer::low_latency_combine(const at::Tensor &x, const at::Tensor &topk_idx, const at::Tensor &topk_weights,
                            const at::Tensor &src_info, const at::Tensor &layout_range,
                            int64_t num_max_dispatch_tokens_per_rank, int64_t num_experts,
                            const at::Tensor &packed_recv_count, bool zero_copy, bool async, bool return_recv_hook,
                            const std::optional<at::Tensor> &out)
{
    (void)num_max_dispatch_tokens_per_rank;
    (void)packed_recv_count;
    (void)zero_copy;
    (void)async;
    (void)return_recv_hook;
    (void)out;
    at::Tensor new_idx = topk_idx;
    at::Tensor new_scales = topk_weights;
    if (this->is_padding) {
        std::vector<at::Tensor> scales_blocks;
        if (this->padding_cnt != PADDING_SIZE) {
            scales_blocks.emplace_back(topk_weights);
        }
        for (int i = 0; i < this->padding_cnt; i++) {
            at::Tensor tmp_scales = torch::zeros({1, topk_weights.size(1)}, topk_weights.options());
            scales_blocks.emplace_back(tmp_scales);
        }
        new_idx = this->new_topk_idx;
        this->new_scales = torch::cat(scales_blocks, 0);
        new_scales = this->new_scales;
    }

    // Tensor checks
    ZBAL_CHECK_S(x.dim() == 2 and x.is_contiguous() and x.scalar_type() == at::kBFloat16, "LL combine x check failed");

    auto device = x.device();
    at::Tensor expand_x = x;
    at::Tensor expert_ids = new_idx;
    at::Tensor expert_idx = src_info;
    at::Tensor ep_send_counts = layout_range;
    at::Tensor expert_scales = new_scales;
    at::Tensor tp_send_counts = at::empty({1}, at::dtype(at::kInt).device(device));
    at::Tensor activation_scale, weight_scale, group_list, expand_scales;
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);
    int64_t shared_expert_rank_num = get_value_from_env("MOE_SHARED_EXPERT_RANK_NUM", 0);
    (void)shared_expert_rank_num;
    int64_t flags = 0;

    auto num_combined_tokens = static_cast<int>(new_scales.size(0));
    auto hidden = static_cast<int>(x.size(1));
    at::Tensor shared_expert_x{nullptr};
    at::Tensor combined_x = at::empty({num_combined_tokens, hidden}, x.options());
    std::optional<EventHandle> event;

    // tensor to zbal_tensor_info_t
    auto expand_x_info = transfer_tensor_info(expand_x);
    auto expert_ids_info = transfer_tensor_info(expert_ids);
    auto expert_idx_info = transfer_tensor_info(expert_idx);
    auto ep_send_counts_info = transfer_tensor_info(ep_send_counts);
    auto expert_scales_info = transfer_tensor_info(expert_scales);
    auto combined_x_info = transfer_tensor_info(combined_x);

    // call low_latency_combine
    std::function<int()> acl_call_low_latency_combine;
    acl_call_low_latency_combine = [this, expand_x_info, expert_ids_info, expert_idx_info, ep_send_counts_info,
                                    expert_scales_info, combined_x_info, num_experts, acl_stream, flags]() -> int {
        auto api_ret = zbal_combine_low_latency(&expand_x_info, &expert_ids_info, &expert_idx_info,
                                                &ep_send_counts_info, &expert_scales_info, &combined_x_info,
                                                num_experts, this->comm_, acl_stream, flags);
        return api_ret;
    };
    at_npu::native::OpCommand::RunOpApiV2("zbal_combine_low_latency", acl_call_low_latency_combine);

    if (this->is_padding) {
        if (this->padding_cnt == PADDING_SIZE) {
            combined_x = this->ori_x;
        } else {
            combined_x = combined_x.slice(0, 0, PADDING_SIZE - this->padding_cnt);
        }
        is_padding = false;
    }

    if (this->is_padding) {
        if (this->padding_cnt == PADDING_SIZE) {
            combined_x = this->ori_x;
        } else {
            combined_x = combined_x.slice(0, 0, PADDING_SIZE - this->padding_cnt);
        }
        is_padding = false;
    }

    return {combined_x, event, std::function<void()>([] {})};
}

#if defined(ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED)
// Peers address pooled memory by published GVA, so a pointer outside this rank's symmetric window
// [mySMAGva, +smaSizeOfDevice) is a silent wrong-address bug rather than a visible failure.
static bool InSymmetricWindow(const void *ptr)
{
    const auto &ext = ZBALInitState::Instance().ext_;
    const auto base = reinterpret_cast<uintptr_t>(ext.mySMAGva);
    const auto p = reinterpret_cast<uintptr_t>(ptr);
    return base != 0 && ext.smaSizeOfDevice > 0 && p >= base && p < base + ext.smaSizeOfDevice;
}

static void CheckDfcW2(bool condition, int rank, const char *message, int64_t value)
{
    if (!condition) {
        ZBAL_LOG_ERROR(message << ", rankId=" << rank << ", value=" << value);
        throw std::runtime_error(message);
    }
}

uint32_t Buffer::RegisterDfcW2Pool(uint64_t w2Gva, uint64_t s2Gva)
{
    CheckDfcW2(!dfcW2Offload_, rank, "DFC W2 pool is already registered", 1);
    CheckDfcW2(w2Gva != 0 && s2Gva != 0, rank, "DFC W2 pool address is missing", 0);
    const int64_t ratio = EnvHelper::DfcW2Ratio();
    if (ratio < 0) {
        throw std::runtime_error("Invalid ZBAL_OFF_W2_RATIO");
    }
    const bool balance = EnvHelper::DfcBalanceEnabled(0);
    CheckDfcW2(balance, rank, "DFC W2 offload requires ZBAL_DFC_BALANCE", balance);

    uint32_t aicNum = 0;
    const auto ret = underapi::DlCannApi::AclrtGetAICCountInCurrentThread(&aicNum);
    CheckDfcW2(ret == 0 && aicNum > 0, rank, "AclrtGetAICCountInCurrentThread failed for DFC W2", ret);
    CheckDfcW2Grid(aicNum);
    dfcW2Offload_ = DfcW2OffloadConfig{w2Gva, s2Gva, static_cast<uint32_t>(ratio)};
    return dfcW2Offload_->ratio;
}

void Buffer::ClearDfcW2Pool() noexcept
{
    dfcW2Offload_.reset();
}

std::tuple<at::Tensor, at::Tensor> Buffer::dispatch_ffn_combine(
    const at::Tensor &x, const at::Tensor &expert_ids, const at::Tensor &weight1, const at::Tensor &scale1,
    const at::Tensor &weight2, const at::Tensor &scale2, const at::Tensor &expert_scales, int64_t max_output_size,
    int64_t num_experts, int64_t quant_mode, float swiglu_limit, int64_t scenario_mode,
    const std::optional<at::Tensor> &shared_weight1, const std::optional<at::Tensor> &shared_scale1,
    const std::optional<at::Tensor> &shared_weight2, const std::optional<at::Tensor> &shared_scale2) const
{
    const zbal::quant::Route route = zbal::quant::RouteOf(quant_mode, WeightKindOfTorch(weight1.scalar_type()));
    const bool balance = EnvHelper::DfcBalanceEnabled(scenario_mode);
    const auto offload = dfcW2Offload_;
    CheckDfcW2(!offload || balance, rank, "DFC W2 offload requires ZBAL_DFC_BALANCE", balance);
    const bool w2OffloadOn = offload.has_value();
    CheckDfcW2(!offload || scenario_mode == 0, rank, "DFC W2 offload requires prefill, got scenario", scenario_mode);
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);
    int64_t flags = 0;

    // Shared expert: all four tensors together (int8 on A3 and A5, fp8/MX on A5; the C host gates the arch).
    // Prefill and decode share the same fused chain; decode's one-core dispatch mirrors x's int8 quant into
    // shared-A.
    const bool shared_on = shared_weight1.has_value() || shared_scale1.has_value() || shared_weight2.has_value() ||
                           shared_scale2.has_value();
    if (shared_on) {
        TORCH_CHECK(shared_weight1.has_value() && shared_scale1.has_value() && shared_weight2.has_value() &&
                        shared_scale2.has_value(),
                    "dispatch_ffn_combine: shared expert needs all four tensors "
                    "(shared_weight1/shared_scale1/shared_weight2/shared_scale2)");
        TORCH_CHECK(
            route.id == zbal::quant::RouteId::Int8 || route.id == zbal::quant::RouteId::Mx8,
            "dispatch_ffn_combine: shared expert ships for the int8 and fp8 routes only, quant_mode=", quant_mode);
    }

    int64_t bs = x.size(0);
    int64_t h = x.size(1);
    int64_t ep_rank_size = static_cast<int64_t>(num_ranks);
    int64_t num_local_experts = weight1.size(0);
    int64_t topk = expert_ids.size(1);
    ZBAL_CHECK_S(ep_rank_size > 0 && num_experts > 0 && num_experts % ep_rank_size == 0 &&
                     num_experts / ep_rank_size == num_local_experts,
                 "DFC expert count does not match weight1, rankId=", rank, ", numExperts=", num_experts,
                 ", epRankSize=", ep_rank_size, ", expertsPerRank=", num_local_experts);
    const uint32_t slots = ResolveDfcSlots(ep_rank_size, num_local_experts, balance);

    if (balance) {
        // max_output_size is the group row budget (tokens x topk x EP); Resolve reserves 1.5x its per-rank mean
        // and rejects bounds that cannot cover bs*topk.
        const int64_t cap = bs * topk;
        max_output_size = ResolveDfcWorkspaceRows(cap, max_output_size, balance, ep_rank_size);
    }

    at::Tensor output = at::empty({bs, h}, x.options());
    at::Tensor expert_token_nums =
        at::empty({num_local_experts}, at::TensorOptions().dtype(torch::kInt32).device(x.device()));

    uint32_t aic_num = 0;
    auto aic_ret = underapi::DlCannApi::AclrtGetAICCountInCurrentThread(&aic_num);
    ZBAL_CHECK_S(aic_ret == 0 && aic_num > 0, "AclrtGetAICCountInCurrentThread failed, rank=", rank, ", ret=", aic_ret);

    // Transposed ND payload weights are [nle, N, K]; int8 zN weights stay [nle, K, N],
    // so N rides in dim 1 only on the ND routes.
    int64_t ffn_dim = route.bWeightsNInDim1 ? weight1.size(1) : weight1.size(2);
    const bool relayEnabled = EnvHelper::DfcCombineRelayEnabled(scenario_mode, route.id == zbal::quant::RouteId::Mx8,
                                                                static_cast<uint32_t>(ep_rank_size));
    // dfc w2 offload: dedicated tail AIV lanes carry the pool slabs; the
    // workspace and the host tiling must agree on this split.
    int64_t workspaceBytes = static_cast<int64_t>(
        ComputeDispatchFFNCombineWorkspaceSize(bs, h, ffn_dim, num_local_experts, ep_rank_size, topk, max_output_size,
                                                aic_num, balance, slots, route, relayEnabled, w2OffloadOn));
    // Resident workspace, sized once: a fresh >1GB symmetric map/unmap per launch is far too slow.
    at::Tensor &workspace = EnsureDfcWorkspace(workspaceBytes);
    workspaceBytes = dfcWorkspaceBytes_;

    // Workspace and (balance-on) weights are peer-prefetched via these GVAs; mix-alloc (vmm) is exempt.
    if (!zbal::sma::SMAConfig::use_vmm_for_static_memory()) {
        const auto &state = ZBALInitState::Instance();
        ZBAL_CHECK_S(InSymmetricWindow(workspace.data_ptr()),
                     "dispatch_ffn_combine: workspace ptr=", workspace.data_ptr(), " outside symmetric pool [",
                     state.ext_.mySMAGva, ", +", state.ext_.smaSizeOfDevice, " bytes)");
        if (balance) {
            // GMM1 weights are always peer-prefetched. The offloaded GMM2 pair
            // lives in the host pool instead, so its (dummy) tensors are exempt.
            const at::Tensor *weightTensors[4] = {&weight1, &scale1, &weight2, &scale2};
            const char *weightNames[4] = {"weight1", "scale1", "weight2", "scale2"};
            const size_t weightCnt = w2OffloadOn ? 2 : 4;
            for (size_t w = 0; w < weightCnt; w++) {
                ZBAL_CHECK_S(InSymmetricWindow(weightTensors[w]->data_ptr()), "dispatch_ffn_combine: ", weightNames[w],
                             " ptr=", weightTensors[w]->data_ptr(),
                             " outside symmetric pool; allocate MoE weights from the zbal pool (the "
                             "balanced prefill prefetches peers' weights through their GVAs)");
            }
        }
    }

    auto x_info = transfer_tensor_info(x);
    auto weight1_info = transfer_tensor_info(weight1);
    auto weight2_info = transfer_tensor_info(weight2);
    auto expert_ids_info = transfer_tensor_info(expert_ids);
    auto scale1_info = transfer_tensor_info(scale1);
    auto scale2_info = transfer_tensor_info(scale2);
    auto expert_scales_info = transfer_tensor_info(expert_scales);
    auto output_info = transfer_tensor_info(output);
    auto expert_token_nums_info = transfer_tensor_info(expert_token_nums);
    auto workspace_info = transfer_tensor_info(workspace);
    // Shared expert weights are read locally only (no peer GVA prefetch), so they need no symmetric-pool checks.
    // Empty when the shared branch is off, so the launch hands over nullptr; captured by value to survive the
    // queued handler outliving this frame.
    auto shared_weight1_info = shared_on ? std::make_optional(transfer_tensor_info(*shared_weight1)) : std::nullopt;
    auto shared_scale1_info = shared_on ? std::make_optional(transfer_tensor_info(*shared_scale1)) : std::nullopt;
    auto shared_weight2_info = shared_on ? std::make_optional(transfer_tensor_info(*shared_weight2)) : std::nullopt;
    auto shared_scale2_info = shared_on ? std::make_optional(transfer_tensor_info(*shared_scale2)) : std::nullopt;

    const bool is_weight_nz = route.launchWeightNz;
    const bool is_transpose_b = route.launchTransposeB;

    // The handler below may run on torch_npu's queue thread after this frame is gone, so it must not reference any
    // stack object: the launch result lives in a cell the handler owns. Capturing &ret here corrupted the dead frame
    // and surfaced as a host SIGSEGV in the op that ran next.
    auto launch_ret = std::make_shared<int32_t>(0);
    std::function<int()> acl_call_dispatch_ffn_combine;
    acl_call_dispatch_ffn_combine =
        [this, x_info, weight1_info, weight2_info, expert_ids_info, scale1_info, scale2_info, expert_scales_info,
         output_info, expert_token_nums_info, workspace_info, max_output_size, num_experts, quant_mode, is_transpose_b,
         is_weight_nz, acl_stream, flags, workspaceBytes, scenario_mode, swiglu_limit, shared_weight1_info,
         shared_scale1_info, shared_weight2_info, shared_scale2_info, offload, launch_ret]() mutable -> int {
        auto comm = reinterpret_cast<zbal::operators::Communicator *>(comm_);
        *launch_ret = comm->DispatchFFNCombine(
            &x_info, &weight1_info, &weight2_info, &expert_ids_info, &scale1_info, &scale2_info, &expert_scales_info,
            &output_info, &expert_token_nums_info, &workspace_info, max_output_size, num_experts, quant_mode,
            is_transpose_b, is_weight_nz, acl_stream, flags, workspaceBytes, swiglu_limit, scenario_mode,
            shared_weight1_info ? &*shared_weight1_info : nullptr, shared_scale1_info ? &*shared_scale1_info : nullptr,
            shared_weight2_info ? &*shared_weight2_info : nullptr, shared_scale2_info ? &*shared_scale2_info : nullptr,
            offload ? &*offload : nullptr);
        return *launch_ret;
    };

    // Two launch paths, picked by capture state. Eager: go through torch_npu's op command bound to the current task
    // stream, because a raw aclrtLaunchKernel bypasses the NPU task queue and can execute ahead of ops the host
    // enqueued earlier (that reordering is what produced aicore 507015). Capture: launch raw, because stream capture
    // records launches in submission order on this thread, while the queue's background thread records them later and
    // corrupts the graph.
    // MayInitCtx, not the inline currentStreamCaptureStatus(): the inline form calls IsContextInitialized, which
    // libtorch_npu does not export, so the extension would fail to load.
    const bool capturing = c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None;
    if (capturing) {
        (void)acl_call_dispatch_ffn_combine();
        ZBAL_CHECK_S(*launch_ret == 0, "DFC zbal_dispatch_ffn_combine failed, ret=", *launch_ret, ", bs=", bs);
    } else {
        c10_npu::NPUStream task_stream = c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV3("hccl_dispatch_ffn_combine", acl_call_dispatch_ffn_combine, false,
                                              &task_stream);
        // The queued handler runs after this point, so a launch failure surfaces as a stream/device error instead.
    }
    return {output, expert_token_nums};
}

at::Tensor &Buffer::EnsureDfcWorkspace(int64_t bytes) const
{
    ZBAL_CHECK_S(bytes > 0, "dfc workspace: bytes must be positive, got ", bytes, ", device=", device_id);
    // Size is fixed by the first allocation: the launch shapes of a Buffer are expected to be
    // known up front (prefill/decode buckets), so a later larger shape is a caller bug, not a
    // reason to remap a GB-scale symmetric window mid-run.
    if (dfcWorkspace_.defined()) {
        ZBAL_CHECK_S(dfcWorkspaceBytes_ >= bytes,
                     "dispatch_ffn_combine: resident workspace is fixed after the first allocation, capacity=",
                     dfcWorkspaceBytes_, " bytes, required=", bytes, " bytes, device=", device_id,
                     " (allocate the largest shape with Buffer.malloc_dfc_workspace() before the first launch)");
        return dfcWorkspace_;
    }

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *ptr = zbal_pluggable_malloc(static_cast<size_t>(bytes), device_id, stream);
    ZBAL_CHECK_S(ptr != nullptr, "dispatch_ffn_combine: resident workspace alloc failed, bytes=", bytes,
                 ", device=", device_id, " (symmetric pool exhausted? check static_pool_stats())");

    const int32_t dev = device_id;
    const size_t size = static_cast<size_t>(bytes);
    const aclrtStream freeStream = stream;
    dfcWorkspace_ = at::from_blob(
        ptr, {bytes}, [dev, size, freeStream](void *p) { zbal_pluggable_free(p, size, dev, freeStream); },
        at::TensorOptions().dtype(at::kChar).device(c10::Device(c10::DeviceType::PrivateUse1, dev)));
    dfcWorkspaceBytes_ = bytes;
    printf("[dispatch_ffn_combine] resident workspace %zu bytes, device=%d\n", size, device_id);
    fflush(stdout);
    return dfcWorkspace_;
}

int64_t Buffer::DfcWorkspaceBytes() const noexcept
{
    return dfcWorkspaceBytes_;
}
#endif // ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED
} // namespace deep_ep
} // namespace adaptor
} // namespace zbal
