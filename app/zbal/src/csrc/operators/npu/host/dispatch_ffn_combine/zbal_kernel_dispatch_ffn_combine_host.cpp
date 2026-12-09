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

#include <cerrno>
#include <cstring>
#include <cstdio>
#include <string>
#include <vector>
#include <fstream>
#include <unistd.h>
#include <sys/stat.h>
#include <acl/acl_rt.h>
#include "dl_cann_api.h"
#include "zbal_dfc_layout.h"
#include "zbal_env_helper.h"
#include "zbal_def.h"
#include "zbal_quant_route.h"
#include "zbal_logger.h"
#include "zbal_kernel_dispatch_ffn_combine_tiling.h"
#include "zbal_kernel_dfc_launch.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/tiling/moe_init_routing_quant_tiling.h"
#include "zbal_comm_host_device_struct.h"

// Per-dtype merged-image launch TUs, one dtype per TU so the heavy template instantiations compile in parallel.
int32_t ZBALOpDfcLaunchInt8Bf16Prefill(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr,
                                       uint8_t *expertIdAddr, uint8_t *scale1Addr, uint8_t *scale2Addr,
                                       uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
                                       uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr,
                                       uint32_t execFlag, uint32_t srcDataType, uint32_t aicNum, aclrtStream stream);
int32_t ZBALOpDfcLaunchInt8Fp16Prefill(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr,
                                       uint8_t *expertIdAddr, uint8_t *scale1Addr, uint8_t *scale2Addr,
                                       uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
                                       uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr,
                                       uint32_t execFlag, uint32_t srcDataType, uint32_t aicNum, aclrtStream stream);
// Decode scenario TUs (int8 merged image; fp8 decode rides the FKL .so below).
int32_t ZBALOpDfcLaunchInt8Bf16Decode(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr,
                                      uint8_t *scale1Addr, uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr,
                                      uint8_t *expertTokenNumsAddr, uint8_t *workspaceAddr, uint8_t *tilingDevAddr,
                                      uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType, uint32_t aicNum,
                                      aclrtStream stream);
int32_t ZBALOpDfcLaunchInt8Fp16Decode(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr,
                                      uint8_t *scale1Addr, uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr,
                                      uint8_t *expertTokenNumsAddr, uint8_t *workspaceAddr, uint8_t *tilingDevAddr,
                                      uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType, uint32_t aicNum,
                                      aclrtStream stream);
// All A5 quantization flavors (int8/fp8/W4A8) run only from libzbal_dfc_kernel.so; the merged image has no MX.

using namespace ZbalCam;
using namespace zbal;

namespace {
enum class DfcXType : uint32_t { Bf16 = 0, Fp16 = 1, Count = 2 };
enum class DfcPhase : uint32_t { Prefill = 0, Decode = 1, Count = 2 };
enum class DfcMxFlavor : uint32_t { E4M3 = 0, E5M2 = 1, Count = 2 };

constexpr uint32_t DFC_XTYPE_NUM = static_cast<uint32_t>(DfcXType::Count);
constexpr uint32_t DFC_PHASE_NUM = static_cast<uint32_t>(DfcPhase::Count);
constexpr uint32_t DFC_MX_FLAVOR_NUM = static_cast<uint32_t>(DfcMxFlavor::Count);

constexpr uint32_t DfcIdx(DfcXType value)
{
    return static_cast<uint32_t>(value);
}
constexpr uint32_t DfcIdx(DfcPhase value)
{
    return static_cast<uint32_t>(value);
}
constexpr uint32_t DfcIdx(DfcMxFlavor value)
{
    return static_cast<uint32_t>(value);
}

constexpr bool DfcXTypeOf(uint32_t srcDataType, DfcXType &out)
{
    if (srcDataType == ZBAL_DATA_TYPE_BFP16) {
        out = DfcXType::Bf16;
        return true;
    }
    if (srcDataType == ZBAL_DATA_TYPE_FP16) {
        out = DfcXType::Fp16;
        return true;
    }
    return false;
}

constexpr bool MxFlavorOf(zbal::quant::MoeRoutingQuant quant, DfcMxFlavor &out)
{
    if (quant == zbal::quant::MoeRoutingQuant::Fp8E4M3) {
        out = DfcMxFlavor::E4M3;
        return true;
    }
    if (quant == zbal::quant::MoeRoutingQuant::Fp8E5M2) {
        out = DfcMxFlavor::E5M2;
        return true;
    }
    return false;
}

#ifdef ZBAL_ASCEND_NPU_A5
constexpr ZbalDfcFklLaunchFn kInt8Launch[DFC_XTYPE_NUM][DFC_PHASE_NUM] = {
    {&ZbalDfcFklLaunchInt8Bf16Prefill, &ZbalDfcFklLaunchInt8Bf16Decode},
    {&ZbalDfcFklLaunchInt8Fp16Prefill, &ZbalDfcFklLaunchInt8Fp16Decode},
};

constexpr ZbalDfcFklLaunchFn kMx4A8Launch[DFC_XTYPE_NUM][DFC_PHASE_NUM] = {
    {&ZbalDfcFklLaunchFp4E2m1W4A8Bf16Prefill, &ZbalDfcFklLaunchFp4E2m1W4A8Bf16Decode},
    {&ZbalDfcFklLaunchFp4E2m1W4A8Fp16Prefill, &ZbalDfcFklLaunchFp4E2m1W4A8Fp16Decode},
};

constexpr ZbalDfcFklLaunchFn kMx8Launch[DFC_MX_FLAVOR_NUM][DFC_XTYPE_NUM][DFC_PHASE_NUM] = {
    {{&ZbalDfcFklLaunchFp8E4m3Bf16Prefill, &ZbalDfcFklLaunchFp8E4m3Bf16Decode},
     {&ZbalDfcFklLaunchFp8E4m3Fp16Prefill, &ZbalDfcFklLaunchFp8E4m3Fp16Decode}},
    {{&ZbalDfcFklLaunchFp8E5M2Bf16Prefill, &ZbalDfcFklLaunchFp8E5M2Bf16Decode},
     {&ZbalDfcFklLaunchFp8E5M2Fp16Prefill, &ZbalDfcFklLaunchFp8E5M2Fp16Decode}},
};
#else
constexpr ZbalDfcFklLaunchFn kInt8Launch[DFC_XTYPE_NUM][DFC_PHASE_NUM] = {
    {ZBALOpDfcLaunchInt8Bf16Prefill, ZBALOpDfcLaunchInt8Bf16Decode},
    {ZBALOpDfcLaunchInt8Fp16Prefill, ZBALOpDfcLaunchInt8Fp16Decode},
};
#endif

ZbalDfcFklLaunchFn ResolveMx4A8Launch(DfcXType xType, DfcPhase phase)
{
#ifdef ZBAL_ASCEND_NPU_A5
    return kMx4A8Launch[DfcIdx(xType)][DfcIdx(phase)];
#else
    // A3 never reaches this
    (void)xType;
    (void)phase;
    return nullptr;
#endif
}

ZbalDfcFklLaunchFn ResolveMx8Launch(DfcMxFlavor flavor, DfcXType xType, DfcPhase phase)
{
#ifdef ZBAL_ASCEND_NPU_A5
    return kMx8Launch[DfcIdx(flavor)][DfcIdx(xType)][DfcIdx(phase)];
#else
    // A3 never reaches this
    (void)flavor;
    (void)xType;
    (void)phase;
    return nullptr;
#endif
}
} // namespace

namespace {

constexpr uint32_t MB_SIZE = 1024 * 1024;
constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16 * MB_SIZE;
constexpr uint32_t TOKEN_DTYPE_BYTE_SIZE = 2;
constexpr uint32_t FLAGSTRIDE = 16;
// Usable UB budget: 248KB on A5 (256KB gross minus the 8KB VF stack), 192KB on A3.
#if defined(ZBAL_ASCEND_NPU_A5)
constexpr uint64_t UB_BUDGET_LIMIT = 248 * 1024;
#else
constexpr uint64_t UB_BUDGET_LIMIT = 192 * 1024;
#endif
// Prefetch slot budget; lockstep with the device policy and the adaptor copy: the provable worst case for one
// receiver under forced migration (30 at EP=8/epr=32), see EnvHelper::DfcBalanceSlotCnt.
static inline uint32_t BalanceSlotCnt(uint32_t R, uint32_t expertPerRank)
{
    return zbal::EnvHelper::DfcBalanceSlotCnt(R, expertPerRank);
}

// Mirrors BalanceWindowInts in policy/prefill_planner.hpp.
static inline uint64_t BalanceWindowInts(uint64_t ints)
{
    return (ints + 7) & ~static_cast<uint64_t>(7);
}

// Mirrors BalanceMakePlanLayout in policy/prefill_planner.hpp step for step
static inline uint64_t BalanceResidentPlanInts(uint64_t r, uint64_t epr)
{
    const uint64_t e = r * epr;
    const uint64_t listCap = epr + BalanceSlotCnt(static_cast<uint32_t>(r), static_cast<uint32_t>(epr));
    uint64_t offset = 8;                          // meta
    offset += BalanceWindowInts(r) * 5;           // homeLoad .. loadAcc
    offset += BalanceWindowInts(r * r) * 2;       // migMatrix, slotQuota
    offset += BalanceWindowInts(e);               // expertCnt
    offset += BalanceWindowInts(epr) * 2;         // remaining, keepRows
    offset += BalanceWindowInts(listCap * 4);     // expertList
    offset += BalanceWindowInts(listCap) * 2;     // listCumsum, g0List
    offset += BalanceWindowInts(e);               // allocBlk, one owner block staged from the GM alloc matrix
    offset += BalanceWindowInts(e + 1);           // prefixRow, one rank's prefix row staged from GM
    offset += BalanceWindowInts(e);               // allocMe
    offset += BalanceWindowInts(32);              // acc32
    offset += BalanceWindowInts(listCap * r) * 2; // stagingSrc, stagingOff
    offset += BalanceWindowInts(listCap * 4);     // entryScratch
    offset += BalanceWindowInts(listCap);         // entryReady
    offset += BalanceWindowInts(listCap) * 2;     // entryOrder, entryUsed
    offset += BalanceWindowInts(listCap);         // entryCum, rank-major source offset
    return offset;
}

// Call view shared by the validators: shape facts plus the balance token and exchange meta window.
struct DfcDims {
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t topK;
    uint32_t epr;    // experts of this rank, from weight1->shape[0]
    uint32_t ranks;  // EP group size
    int64_t experts; // global expert count
    bool balance;
    uint64_t metaWindowBytes;
};

DfcDims MakeDfcDims(const zbal::quant::Route &route, const zbal_tensor_info_t &x, const zbal_tensor_info_t &w1,
                    const zbal_tensor_info_t &expertIds, uint32_t ranks, int64_t experts)
{
    DfcDims dims{};
    dims.m = x.shape[0];
    dims.k = x.shape[1];
    // ND routes carry weights as [nle, N, K]; int8 zN stays [nle, K, N], so N rides in dim 1 only there.
    dims.n = route.bWeightsNInDim1 ? w1.shape[1] : w1.shape[2];
    dims.topK = expertIds.shape[1];
    dims.epr = w1.shape[0];
    dims.ranks = ranks;
    dims.experts = experts;
    return dims;
}

// Contracts every quant route shares; runs before tiling, so a bad descriptor never reaches workspace sizing.
int32_t ValidateCommon(const zbal_tensor_info_t &x, const zbal_tensor_info_t &w1, const zbal_tensor_info_t &ids,
                       const zbal_tensor_info_t &probs, const zbal_tensor_info_t &output,
                       const zbal_tensor_info_t &counts, const DfcDims &d)
{
    ZBAL_VALIDATE_RETURN(x.dim == 2 && d.m > 0 && d.k > 0,
                         "DFC invalid x, M=" << d.m << ", K=" << d.k << ", dim=" << x.dim, -1);
    ZBAL_VALIDATE_RETURN(x.dataType == ZBAL_DATA_TYPE_BFP16 || x.dataType == ZBAL_DATA_TYPE_FP16,
                         "DFC requires bf16/fp16 x, dtype=" << x.dataType, -1);
    ZBAL_VALIDATE_RETURN(w1.dim == 3 && d.epr > 0 && d.n > 0,
                         "DFC invalid weight1, epr=" << d.epr << ", N=" << d.n << ", dim=" << w1.dim, -1);
    ZBAL_VALIDATE_RETURN(ids.dim == 2 && d.topK > 0 && ids.shape[0] == d.m && ids.shape[1] == d.topK,
                         "DFC invalid expertIds, M=" << d.m << ", topK=" << d.topK << ", dim=" << ids.dim, -1);
    ZBAL_VALIDATE_RETURN(ids.dataType == ZBAL_DATA_TYPE_INT32 && probs.dataType == ZBAL_DATA_TYPE_FP32 &&
                             probs.dim == 2 && probs.shape[0] == d.m && probs.shape[1] == d.topK,
                         "DFC invalid routing metadata, ids dtype=" << ids.dataType
                                                                    << ", probs dtype=" << probs.dataType
                                                                    << ", M=" << d.m << ", topK=" << d.topK,
                         -1);
    ZBAL_VALIDATE_RETURN(
        output.dataType == x.dataType && output.dim == 2 && output.shape[0] == d.m && output.shape[1] == d.k,
        "DFC invalid output, dtype=" << output.dataType << ", x dtype=" << x.dataType << ", M=" << d.m << ", K=" << d.k,
        -1);
    ZBAL_VALIDATE_RETURN(counts.dataType == ZBAL_DATA_TYPE_INT32,
                         "DFC invalid expertTokenNums dtype=" << counts.dataType, -1);
    ZBAL_VALIDATE_RETURN(d.ranks > 0 && d.experts > 0 && d.experts % d.ranks == 0,
                         "DFC invalid experts/ranks, experts=" << d.experts << ", ranks=" << d.ranks, -1);
    // Capacity contracts: every plan / flag / state table must fit its budget before tiling sizes it.
    ZBAL_VALIDATE_RETURN(!d.balance || d.experts <= 2048,
                         "DFC numExperts=" << d.experts << " exceeds 2048, balance=" << d.balance, -1);
    if (d.balance) {
        // Mirrors BalanceMakePlanLayout in policy/prefill_planner.hpp
        const uint64_t balanceEpr = static_cast<uint64_t>(d.experts) / d.ranks;
        const uint64_t ints = BalanceResidentPlanInts(d.ranks, balanceEpr);
        ZBAL_VALIDATE_RETURN(ints * sizeof(int32_t) <= UB_BUDGET_LIMIT,
                             "DFC balance plan does not fit the decision kernel UB, ints="
                                 << ints << " bytes=" << ints * sizeof(int32_t) << " numExperts=" << d.experts
                                 << " epRankSize=" << d.ranks << ", set ZBAL_DFC_BALANCE=0 for identity",
                             -1);
    }
    const uint32_t totalExperts = d.epr * d.ranks;
    ZBAL_VALIDATE_RETURN(d.ranks <= DFC_MAX_EP && totalExperts * sizeof(int32_t) <= DFC_STATE_CNT_GEN_OFFSET,
                         "DFC EP/epr exceed, EP=" << d.ranks << ", epr=" << d.epr, -1);
    ZBAL_VALIDATE_RETURN(DfcStateWindowNeed(d.ranks, totalExperts) <= d.metaWindowBytes,
                         "DFC EP/E make meta exceed, EP=" << d.ranks << ", E=" << totalExperts, -1);
    // Every 0x2 channel now reuses a fixed id pair (reverse ack), so the group count is bounded by the plan-table UB
    // budget and the expert caps above, not by the flag-id table. No extra check is needed here.
    return 0;
}

#if defined(ZBAL_ASCEND_NPU_A5)
// A5 fp8 scale rows are (2, kb/2) chunks with kb = K/32, so kb must be even (K%64==0; GMM2 over N/2: N%128==0).
int32_t ValidateMx8(const zbal_tensor_info_t &w1, const zbal_tensor_info_t &w2, const DfcDims &d)
{
    ZBAL_VALIDATE_RETURN(
        d.k % 64 == 0 && d.n % 128 == 0,
        "DFC fp8 weights require K%64==0 and N%128==0, K=" << d.k << ", N=" << d.n << ", w1 dtype=" << w1.dataType, -1);
    ZBAL_VALIDATE_RETURN(w2.dataType == w1.dataType,
                         "DFC fp8 weight2 must match the weight1 flavor, w1=" << w1.dataType << ", w2=" << w2.dataType,
                         -1);
    return 0;
}

// Packed FP4: GMM1 weights [nle, K/2, N], GMM2 [nle, K, N/4]; both e8m0 scale tensors ride in as INT8 bytes.
// Prefill payloads must be packed in CATLASS K32 x N16 fractals (Weight4BitnZ); decode payloads stay ND.
int32_t ValidateMx4A8(const zbal_tensor_info_t &w1, const zbal_tensor_info_t &w2, const zbal_tensor_info_t &s1,
                      const zbal_tensor_info_t &s2, const DfcDims &d)
{
    ZBAL_VALIDATE_RETURN(w1.dataType == ZBAL_DATA_TYPE_FP4_E2M1X2 && w2.dataType == w1.dataType,
                         "DFC W4A8 requires FP4 W1/W2, W1=" << w1.dataType << ", W2=" << w2.dataType, -1);
    ZBAL_VALIDATE_RETURN(d.k % 64 == 0 && d.n % 128 == 0 && static_cast<uint64_t>(d.k) * d.n <= INT32_MAX &&
                             w1.shape[0] == d.epr && w1.shape[2] == d.k / 2 && w2.dim == 3 && w2.shape[0] == d.epr &&
                             w2.shape[1] == d.k && w2.shape[2] == d.n / 4,
                         "DFC W4A8 invalid packed dimensions, M=" << d.m << ", K=" << d.k << ", N=" << d.n
                                                                  << ", epr=" << d.epr << ", ranks=" << d.ranks,
                         -1);
    ZBAL_VALIDATE_RETURN(zbal::dfc::Align256(d.k) + zbal::dfc::Align32(d.k / 32) <= d.k + 512,
                         "DFC W4A8 routing scale tail exceeds the 512-byte reserve, K=" << d.k, -1);
    ZBAL_VALIDATE_RETURN(s1.dataType == ZBAL_DATA_TYPE_INT8 && s2.dataType == ZBAL_DATA_TYPE_INT8,
                         "DFC W4A8 invalid E8M0 scales, K=" << d.k << ", N=" << d.n << ", epr=" << d.epr
                                                            << ", S1 dtype=" << s1.dataType
                                                            << ", S2 dtype=" << s2.dataType,
                         -1);
    return 0;
}
#endif // ZBAL_ASCEND_NPU_A5

// Nothing else proves the fallback route's payload is int8: a bf16/fp16 weight would otherwise run the int8 kernel.
int32_t ValidateInt8(const zbal_tensor_info_t &w1, const zbal_tensor_info_t &w2)
{
    ZBAL_VALIDATE_RETURN(w1.dataType == ZBAL_DATA_TYPE_INT8 && w2.dataType == ZBAL_DATA_TYPE_INT8,
                         "DFC int8 route requires INT8 W1/W2, W1=" << w1.dataType << ", W2=" << w2.dataType, -1);
    return 0;
}

static size_t CalcDispatchFFNCombineWorkspaceSize(DispatchFFNCombineTilingData &tilingData,
                                                  const zbal::quant::Route &route, bool w2Offload)
{
    const auto &info = tilingData.dispatchFFNCombineInfo;
    uint32_t M = info.M;
    uint32_t K = info.K;
    uint32_t N = info.N;
    uint32_t EP = info.worldSize;
    uint32_t expertPerRank = info.expertPerRank;
    uint32_t maxOutputSize = info.maxOutputSize;
    uint32_t topK = info.topK;

    uint32_t n2 = K;
    uint32_t k2 = N / 2;

    size_t expandedRowIdxSize =
        zbal::dfc::Align512(static_cast<size_t>(zbal::dfc::Align256(M)) * topK * sizeof(int32_t));
    // Token counts live in the zbal exchange window, not in this workspace.
    size_t cumsumMMSize = zbal::dfc::Align512(static_cast<size_t>(EP) * EP * expertPerRank * sizeof(int32_t));
    uint32_t numPerCoreHost = static_cast<uint32_t>(zbal::dfc::Align128(EP * expertPerRank));
    size_t tokenPerExpertSize = zbal::dfc::Align512(static_cast<size_t>(EP) * numPerCoreHost * sizeof(int32_t));
    size_t perTokenScale1Size = zbal::dfc::Align512(static_cast<size_t>(maxOutputSize) * sizeof(float));
    size_t perTokenScale2Size = zbal::dfc::Align512(static_cast<size_t>(maxOutputSize) * sizeof(float));
    size_t ptrCSize = zbal::dfc::Align512(static_cast<size_t>(maxOutputSize) * N * TOKEN_DTYPE_BYTE_SIZE);
    size_t ptrC2Size = zbal::dfc::Align512(static_cast<size_t>(maxOutputSize) * n2 * TOKEN_DTYPE_BYTE_SIZE);
    size_t ptrASize = zbal::dfc::Align512(
        static_cast<size_t>(zbal::dfc::PayloadBytes(static_cast<uint64_t>(maxOutputSize) * K, route.aPayloadBits)));
    size_t permutedStride = zbal::dfc::Align512(static_cast<size_t>(zbal::dfc::PayloadBytes(k2, route.aPayloadBits)));
    size_t ptrPermutedTokenSize = zbal::dfc::Align512(static_cast<size_t>(maxOutputSize) * permutedStride);
    // MXFP8 GMM2 e8m0 rows; row stride comes from the shared DFC layout header. Unused by int8.
    size_t xScale2Row = zbal::dfc::MxScaleTensorRow(k2);
    size_t xScale2Size = zbal::dfc::Align512(static_cast<size_t>(maxOutputSize) * xScale2Row);
    // CrossRankSync writes EP rows of expertPerRank prefix sums: sizing this slot by FLAGSTRIDE caps it
    // at 512B and the tail rows corrupt the softFlag/moeExpandedX sections.
    size_t eprCumsumSize = zbal::dfc::Align512(static_cast<size_t>(EP) * expertPerRank * sizeof(int32_t));
    size_t softFlagBaseSize = zbal::dfc::Align512(static_cast<size_t>(EP + 1) * sizeof(int32_t) * FLAGSTRIDE);
    // Source rows = max(maxOutputSize, M*topK): the gather writes every pair at its sorted slot, while
    // maxOutputSize only caps the received rows (gmA/gmC).
    size_t moeSrcRows = static_cast<size_t>(M) * topK;
    if (moeSrcRows < static_cast<size_t>(maxOutputSize)) {
        moeSrcRows = static_cast<size_t>(maxOutputSize);
    }
    // Moe local workspace: dense quantized tokens + a separate scale source region (split layout, no packed tail).
    const uint64_t aRowBytes = zbal::dfc::PayloadBytes(K, route.aPayloadBits);
    size_t moeExpandedXSize = zbal::dfc::Align512(moeSrcRows * aRowBytes);
    // C2 aliases C: the device gates the aliased GMM2 groups behind SwiGLU, so one max region suffices.
    const size_t cRegionSize = ptrCSize > ptrC2Size ? ptrCSize : ptrC2Size;
    // SwiGLU requant rows alias the dispatch-pulled A only while one permuted row (512B-padded stride) stays
    // within the A row stride; otherwise a later group's live A rows would be clobbered.
    const bool permutedAliasesA = permutedStride <= static_cast<size_t>(aRowBytes);
    const size_t aMaxSize = ptrASize > ptrPermutedTokenSize ? ptrASize : ptrPermutedTokenSize;
    const size_t aRegionSize = permutedAliasesA ? aMaxSize : ptrASize + ptrPermutedTokenSize;
    // MXFP8 e8m0 rows; must mirror the device WorkspaceInfo slot. Unused by int8.
    size_t mxScaleRow = zbal::dfc::MxScaleTensorRow(K);
    // Scale source region (split layout): sized by the MX e8m0 row for every route; int8 uses a 4B stride within it.
    size_t moeExpandedScaleSize = zbal::dfc::Align512(moeSrcRows * mxScaleRow);
    size_t moeXScale8Size = zbal::dfc::Align512(moeSrcRows * mxScaleRow);
    size_t moePerTokenScaleSizeW = zbal::dfc::Align512(moeSrcRows * sizeof(float));
    // Combine local workspace: dequantized output.
    size_t ptrCombineOutputSize = zbal::dfc::Align512(static_cast<size_t>(maxOutputSize) * K * sizeof(int16_t));

    // Balance plan tables + prefetch slots; must mirror the device WorkspaceInfo and the adaptor Compute copy.
    const uint32_t balanceSlots = BalanceSlotCnt(EP, expertPerRank);
    uint32_t planListCap = expertPerRank + balanceSlots;
    size_t planExpertListSize = zbal::dfc::Align512(static_cast<size_t>(planListCap) * 4 * sizeof(int32_t));
    size_t planListCumsumSize = zbal::dfc::Align512(static_cast<size_t>(planListCap) * sizeof(int32_t));
    size_t planEntrySrcCntSize = zbal::dfc::Align512(static_cast<size_t>(planListCap) * EP * sizeof(int32_t));
    size_t planEntrySrcOffSize = zbal::dfc::Align512(static_cast<size_t>(planListCap) * EP * sizeof(int32_t));
    size_t planKeepRowsSize = zbal::dfc::Align512(static_cast<size_t>(expertPerRank) * sizeof(int32_t));
    size_t planMetaSize = zbal::dfc::Align512(8 * sizeof(int32_t));

    const uint32_t slotCnt = info.balance != 0 ? balanceSlots : 0;
    const size_t slotsU = slotCnt;
    // dfc w2 offload: one private w2/s2 slot per planned group; the legacy
    // balanceSlots array still serves w1/s1 and the non-offload path.
    const bool w2On = w2Offload && info.balance != 0U;
    const size_t w2SlotsU = w2On ? static_cast<size_t>(planListCap) : slotsU;
    size_t slotW1Size = zbal::dfc::Align512(slotsU * zbal::dfc::W1SlabBytes(K, N, route.bPayloadBits));
    size_t slotS1Size = zbal::dfc::Align512(slotsU * zbal::dfc::S1SlabBytes(K, N));
    size_t slotW2Size = zbal::dfc::Align512(w2SlotsU * zbal::dfc::W2SlabBytes(K, N, route.bPayloadBits));
    size_t slotS2Size = zbal::dfc::Align512(w2SlotsU * zbal::dfc::S2SlabBytes(K, N));
    // dfc w2 offload sync tail (lockstep with the device WorkspaceInfo).
    // Every AIC keeps computing, so the GMM1 stage array spans the launched AIC
    // count; the arrival array spans only the dedicated copy lanes.
    const uint32_t launchedAic = info.aivNum / 2;
    const uint32_t copyAivNum = w2On ? zbal::dfc::kW2CopyAivs : 0U;
    const size_t w2Gmm1StageSize = zbal::dfc::Align512(
        w2On ? static_cast<size_t>(launchedAic) * zbal::dfc::DFC_SWIGLU_DONE_CHUNKS * zbal::dfc::kW2Gmm1ReadyStride
             : 0);
    size_t w2ArriveSize = zbal::dfc::Align512(w2On ? static_cast<size_t>(copyAivNum) * zbal::dfc::kW2ArriveStride : 0);

    // GM planner scratch (srcPrefix rows + alloc + allocMe), rows/blocks padded to 32B
    size_t planGmScratchSize = 0;
    if (info.balance != 0) {
        const uint64_t eW = static_cast<uint64_t>(EP) * expertPerRank;
        const size_t epS = static_cast<size_t>(EP);
        const size_t srcPrefixSize = zbal::dfc::Align512(epS * BalanceWindowInts(eW + 1) * sizeof(int32_t));
        const size_t allocSize = zbal::dfc::Align512(epS * BalanceWindowInts(eW) * sizeof(int32_t));
        const size_t allocMeSize = zbal::dfc::Align512(static_cast<size_t>(eW) * sizeof(int32_t));
        planGmScratchSize = srcPrefixSize + allocSize + allocMeSize;
    }
    // Dispatch-ready handshake: one 32B flag block per plan group (device WorkspaceInfo tail).
    const size_t dispatchReadySize = zbal::dfc::Align512(static_cast<size_t>(planListCap) * 8 * sizeof(uint32_t));
    // Weight-ready counters (foreign-slab barrier), same shape as dispatch-ready; mirrors device/adaptor walk.
    const size_t weightReadySize = zbal::dfc::Align512(static_cast<size_t>(planListCap) * 8 * sizeof(uint32_t));
    // Row-chunk ready counters: one 32B block per (plan group, 1024-row chunk); allocated only when balancing.
    const size_t dispatchChunkSize =
        info.balance != 0 ? zbal::dfc::Align512(zbal::dfc::DfcDispatchChunkBytes(maxOutputSize, planListCap)) : 0;
    // SwiGLU-chunk counters, then the per-AIC GMM2 progress slots (device WorkspaceInfo tail, same order).
    const size_t swigluDoneSize =
        zbal::dfc::Align512(static_cast<size_t>(zbal::dfc::DFC_SWIGLU_DONE_BYTES)) +
        zbal::dfc::Align512(static_cast<size_t>(zbal::dfc::DfcGmm2ProgressBytes(launchedAic)));
    // Shared-expert workspace regions appended after the routed regions; must match WorkspaceInfo and adaptor copy.
    // The A5 fp8 mirror keeps per-32 e8m0 rows; the int8 route keeps one float scale per token row.
    const size_t sharedAScaleRow =
        route.id == zbal::quant::RouteId::Mx8 ? zbal::dfc::MxScaleTensorRow(K) : sizeof(float);
    const size_t sharedS2ScaleRow =
        route.id == zbal::quant::RouteId::Mx8 ? zbal::dfc::MxScaleTensorRow(k2) : sizeof(float);
    size_t sharedRegionSize = zbal::dfc::Align512(static_cast<size_t>(M) * aRowBytes) +
                              zbal::dfc::Align512(static_cast<size_t>(M) * sharedAScaleRow) +
                              zbal::dfc::Align512(static_cast<size_t>(M) * N * TOKEN_DTYPE_BYTE_SIZE) +
                              zbal::dfc::Align512(static_cast<size_t>(M) * permutedStride) +
                              zbal::dfc::Align512(static_cast<size_t>(M) * sharedS2ScaleRow) +
                              zbal::dfc::Align512(static_cast<size_t>(M) * n2 * TOKEN_DTYPE_BYTE_SIZE) +
                              zbal::dfc::Align512(static_cast<size_t>(M) * n2 * TOKEN_DTYPE_BYTE_SIZE);

    size_t cocWorkspace = expandedRowIdxSize + cumsumMMSize + tokenPerExpertSize + perTokenScale1Size +
                          perTokenScale2Size + cRegionSize + aRegionSize + xScale2Size + eprCumsumSize +
                          softFlagBaseSize + moeExpandedXSize + moeExpandedScaleSize + moeXScale8Size +
                          moePerTokenScaleSizeW +
                          ptrCombineOutputSize + planExpertListSize + planListCumsumSize + planEntrySrcCntSize +
                          planEntrySrcOffSize + planKeepRowsSize + planMetaSize + slotW1Size + slotS1Size + slotW2Size +
                          slotS2Size + w2Gmm1StageSize + w2ArriveSize + planGmScratchSize + dispatchReadySize +
                          weightReadySize + dispatchChunkSize + swigluDoneSize + sharedRegionSize;
    if (info.combineRelayEnabled != 0) {
        cocWorkspace += zbal::dfc::DfcRelayLayout(EP).Bytes(expertPerRank + slotCnt);
    }

    // initRouting workspace: sort + scatter + flags + reserved
    size_t initRoutingWorkspace = static_cast<size_t>(M) * topK * sizeof(float) * 2 * 3 +
                                  static_cast<size_t>(M) * topK * sizeof(int32_t) * 2 +
                                  info.aivNum * 2 * sizeof(int32_t) + 16 * MB_SIZE;

    // initRouting scratch follows the coc region; the moe output buffers live inside coc, so they must not overlap.
    size_t usrSize = cocWorkspace + initRoutingWorkspace;

    // MOE scratch starts at the end of the coc region (device reads this offset).
    tilingData.dispatchFFNCombineInfo.moeWorkspaceOffset = cocWorkspace;

    return SYSTEM_NEED_WORKSPACE + usrSize;
}

// EXEC_FLAG_* bits the kernel decodes: B transposed, NZ weights, dynamic quant mode 1.
static inline uint32_t BuildExecFlag(bool isTransposeB, bool isWeightNz, int64_t quantMode)
{
    uint32_t execFlag = 0;
    if (isTransposeB) {
        execFlag |= EXEC_FLAG_TRANS_B;
    }
    if (isWeightNz) {
        execFlag |= EXEC_FLAG_WEIGHT_NZ;
    }
    if (quantMode == 1) {
        execFlag |= EXEC_FLAG_QUANT_MODE_1;
    }
    return execFlag;
}

} // namespace

static bool ValidateDfcW2Offload(const DfcW2OffloadConfig &config, const zbal::quant::Route &route,
                                 int64_t scenarioMode, uint32_t aicNum, uint32_t aivNum, uint32_t rank)
{
    const bool supported = route.id == zbal::quant::RouteId::Int8 || route.id == zbal::quant::RouteId::Mx8;
    if (!supported || scenarioMode != 0 || !zbal::EnvHelper::DfcBalanceEnabled(scenarioMode)) {
        ZBAL_LOG_ERROR("DFC W2 offload requires balanced INT8/MX FP8 prefill, route="
                       << static_cast<int>(route.id) << ", scenarioMode=" << scenarioMode << ", rankId=" << rank);
        return false;
    }
    if (config.poolW2Gva == 0 || config.poolS2Gva == 0) {
        ZBAL_LOG_ERROR("DFC W2 offload pool addresses missing, rankId=" << rank);
        return false;
    }
    if (aivNum != 2 * aicNum || aivNum <= zbal::dfc::kW2CopyAivs) {
        ZBAL_LOG_ERROR("DFC W2 offload has an invalid core split, aicNum=" << aicNum << ", aivNum=" << aivNum
                                                                           << ", copyAivs=" << zbal::dfc::kW2CopyAivs
                                                                           << ", rankId=" << rank);
        return false;
    }
    return true;
}

int32_t ZBALOpDispatchFFNCombine(
    const zbal_tensor_info_t *x, const zbal_tensor_info_t *weight1, const zbal_tensor_info_t *weight2,
    const zbal_tensor_info_t *expertIds, const zbal_tensor_info_t *scale1, const zbal_tensor_info_t *scale2,
    const zbal_tensor_info_t *probs, const zbal_tensor_info_t *output, const zbal_tensor_info_t *expertTokenNums,
    const zbal_tensor_info_t *workspace, int64_t maxOutputSize, int64_t numExperts, int64_t quantMode,
    bool isTransposeB, bool isWeightNz, void *tilingDevBuf, const std::string &groupName, aclrtStream stream,
    const CommGroupInfo &epGroupInfo, int64_t flags, int64_t workspaceBytes, bool needTilingCopy, int64_t scenarioMode,
    float swigluLimit, const zbal_tensor_info_t *sharedWeight1, const zbal_tensor_info_t *sharedScale1,
    const zbal_tensor_info_t *sharedWeight2, const zbal_tensor_info_t *sharedScale2, const DfcW2OffloadConfig *offload)
{
    (void)groupName;
    (void)flags;

    // ===== 1. Validate: every bad-call path returns here, before anything is built =====
    const uint32_t ranks = epGroupInfo.groupSize;
    const uint32_t epRankId = static_cast<uint32_t>(epGroupInfo.myGroupRank);
    const zbal::quant::Route route = zbal::quant::RouteOf(quantMode, zbal::quant::WeightKindOf(weight1->dataType));
    ZBAL_VALIDATE_RETURN(scenarioMode == 0 || scenarioMode == 1, "DFC invalid scenarioMode=" << scenarioMode, -1);

    // Common contracts first, then the route's own rules, both before tiling. The balance token (env, the
    // adaptor reads the same pair) and the meta window (EP group) are resolved into the shared view here.
    DfcDims dims = MakeDfcDims(route, *x, *weight1, *expertIds, ranks, numExperts);
    dims.balance = zbal::EnvHelper::DfcBalanceEnabled(scenarioMode);
    dims.metaWindowBytes = epGroupInfo.sizeForExchangeAddress;
    int32_t validateRet = ValidateCommon(*x, *weight1, *expertIds, *probs, *output, *expertTokenNums, dims);
    if (validateRet != 0) {
        return validateRet;
    }
    switch (route.id) {
        case zbal::quant::RouteId::Mx4A8:
#ifdef ZBAL_ASCEND_NPU_A5
            validateRet = ValidateMx4A8(*weight1, *weight2, *scale1, *scale2, dims);
#else
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: W4A8 ships for A5 only, quantMode=" << quantMode);
            return -1;
#endif
            break;
        case zbal::quant::RouteId::Mx4A4:
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: Mx4A4 (e2m1 activations) reserved, quantMode=" << quantMode);
            return -1;
        case zbal::quant::RouteId::Mx8:
#ifdef ZBAL_ASCEND_NPU_A5
            validateRet = ValidateMx8(*weight1, *weight2, dims);
#else
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: fp8 weights ship for A5 only, w1DataType=" << weight1->dataType);
            return -1;
#endif
            break;
        case zbal::quant::RouteId::Int8:
            validateRet = ValidateInt8(*weight1, *weight2);
            if (validateRet != 0) {
                return validateRet;
            }
            // The moe routing stage implements the dynamic per-token int8 gather only; NO_QUANT has no path.
            ZBAL_VALIDATE_RETURN(quantMode == QUANT_BF16_2_INT8,
                                 "DFC int8 route requires quantMode="
                                     << QUANT_BF16_2_INT8 << " (dynamic per-token int8), got quantMode=" << quantMode,
                                 -1);
            break;
    }
    if (validateRet != 0) {
        return validateRet;
    }

    // Shared-expert fusion (approach B): prefill and decode. A3 serves the int8 route on the legacy (2201)
    // kernel; A5 serves int8 and MX fp8 on the 3510 official legs. Reject other routes.
    const bool sharedOn = (sharedWeight1 != nullptr) || (sharedScale1 != nullptr) || (sharedWeight2 != nullptr) ||
                          (sharedScale2 != nullptr);
    if (sharedOn) {
        ZBAL_VALIDATE_RETURN(sharedWeight1 != nullptr && sharedScale1 != nullptr && sharedWeight2 != nullptr &&
                                 sharedScale2 != nullptr,
                             "DFC shared expert needs all four tensors (sharedWeight1/sharedScale1/sharedWeight2/"
                             "sharedScale2)",
                             -1);
#ifdef ZBAL_ASCEND_NPU_A5
        ZBAL_VALIDATE_RETURN(route.id == zbal::quant::RouteId::Int8 || route.id == zbal::quant::RouteId::Mx8,
                             "DFC A5 shared expert supports the int8 and fp8 routes only, quantMode=" << quantMode, -1);
#else
        ZBAL_VALIDATE_RETURN(route.id == zbal::quant::RouteId::Int8,
                             "DFC shared expert ships for the int8 route only, quantMode=" << quantMode, -1);
#endif
        // Same dtypes as the routed pair; checked by element count only.
        ZBAL_VALIDATE_RETURN(sharedWeight1->dataType == weight1->dataType,
                             "DFC sharedWeight1 dtype mismatch, got " << sharedWeight1->dataType << ", expect "
                                                                      << weight1->dataType,
                             -1);
        ZBAL_VALIDATE_RETURN(sharedWeight2->dataType == weight2->dataType,
                             "DFC sharedWeight2 dtype mismatch, got " << sharedWeight2->dataType << ", expect "
                                                                      << weight2->dataType,
                             -1);
        ZBAL_VALIDATE_RETURN(
            sharedScale1->dataType == scale1->dataType,
            "DFC sharedScale1 dtype mismatch, got " << sharedScale1->dataType << ", expect " << scale1->dataType, -1);
        ZBAL_VALIDATE_RETURN(
            sharedScale2->dataType == scale2->dataType,
            "DFC sharedScale2 dtype mismatch, got " << sharedScale2->dataType << ", expect " << scale2->dataType, -1);
        const auto numel = [](const zbal_tensor_info_t *t) -> int64_t {
            int64_t count = 1;
            for (uint16_t d = 0; d < t->dim; ++d) {
                count *= static_cast<int64_t>(t->shape[d]);
            }
            return count;
        };
        const int64_t n2 = static_cast<int64_t>(dims.k);
        const int64_t k2 = static_cast<int64_t>(dims.n) / 2;
        const int64_t w1Expect = static_cast<int64_t>(dims.n) * static_cast<int64_t>(dims.k);
        const int64_t w2Expect = n2 * k2;
        ZBAL_VALIDATE_RETURN(
            numel(sharedWeight1) == w1Expect,
            "DFC sharedWeight1 numel mismatch, got " << numel(sharedWeight1) << ", expect " << w1Expect, -1);
        ZBAL_VALIDATE_RETURN(
            numel(sharedWeight2) == w2Expect,
            "DFC sharedWeight2 numel mismatch, got " << numel(sharedWeight2) << ", expect " << w2Expect, -1);
        if (route.id == zbal::quant::RouteId::Mx8) {
            // MX fp8 keeps one e8m0 byte per 32 elements, padded to the routed Align8 scale-row slot.
            const int64_t s1Expect =
                static_cast<int64_t>(dims.n) * static_cast<int64_t>(zbal::dfc::MxScaleSlotRow(dims.k));
            const int64_t s2Expect = n2 * static_cast<int64_t>(zbal::dfc::MxScaleSlotRow(k2));
            ZBAL_VALIDATE_RETURN(numel(sharedScale1) >= s1Expect,
                                 "DFC sharedScale1 numel too small for MX e8m0 rows, got " << numel(sharedScale1)
                                                                                           << ", need " << s1Expect,
                                 -1);
            ZBAL_VALIDATE_RETURN(numel(sharedScale2) >= s2Expect,
                                 "DFC sharedScale2 numel too small for MX e8m0 rows, got " << numel(sharedScale2)
                                                                                           << ", need " << s2Expect,
                                 -1);
        } else {
            ZBAL_VALIDATE_RETURN(numel(sharedScale1) >= static_cast<int64_t>(dims.n),
                                 "DFC sharedScale1 numel too small, got " << numel(sharedScale1) << ", need " << dims.n,
                                 -1);
            ZBAL_VALIDATE_RETURN(numel(sharedScale2) >= n2,
                                 "DFC sharedScale2 numel too small, got " << numel(sharedScale2) << ", need " << n2,
                                 -1);
        }
    }

    // ===== 2. Prepare: build the tiling data, prove the workspace fits, ship it to the device =====
    // Core counts are device facts that both the tiling and the launch consume, not descriptor checks.
    uint32_t aicNum = 0;
    auto ret = underapi::DlCannApi::AclrtGetAICCountInCurrentThread(&aicNum);
    if (ret != 0 || aicNum == 0) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: failed to get AIC core count, ret=" << ret << ", aicNum=" << aicNum);
        return -1;
    }
    uint32_t aivNum = 0;
    ret = underapi::DlCannApi::AclrtGetAIVCountInCurrentThread(&aivNum);
    if (ret != 0 || aivNum == 0) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: failed to get AIV core count, ret=" << ret << ", aivNum=" << aivNum);
        return -1;
    }

    // ZBAL_DFC_BLOCK_NUM overrides the launch block count (AIC blocks); AIV cores are 2 per block. Capped at the
    // physical AIC count: the kernel's cross-core barriers assume every launched core is resident.
    const uint32_t cfgBlockNum = zbal::EnvHelper::DfcBlockNum();
    if (cfgBlockNum > 0) {
        if (cfgBlockNum > aicNum) {
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: ZBAL_DFC_BLOCK_NUM="
                           << cfgBlockNum << " exceeds physical AIC count=" << aicNum << ", epRankId=" << epRankId);
            return -1;
        }
        aicNum = cfgBlockNum;
        aivNum = 2 * aicNum;
        ZBAL_LOG_DEBUG("DFC block num override: aicNum=" << aicNum << ", aivNum=" << aivNum
                                                         << ", epRankId=" << epRankId);
    }

    if (offload && !ValidateDfcW2Offload(*offload, route, scenarioMode, aicNum, aivNum, epRankId)) {
        return -1;
    }
    const bool w2OffloadOn = offload != nullptr;

    DispatchFFNCombineTilingData tilingData;
    (void)memset(&tilingData, 0, sizeof(tilingData));

    // Same view the validators saw, kept as plain locals for the tiling body below.
    const uint32_t M = dims.m;
    const uint32_t K = dims.k;
    const uint32_t N = dims.n;
    const uint32_t expertPerRank = dims.epr;
    const uint32_t topK = dims.topK;
    const uint32_t totalExperts = dims.epr * ranks;
    const uint32_t maxOutputSizeU = static_cast<uint32_t>(maxOutputSize);

    // --- tiling ---
    auto &info = tilingData.dispatchFFNCombineInfo;
    info.M = M;
    info.K = K;
    info.N = N;
    info.expertPerRank = expertPerRank;
    info.maxOutputSize = maxOutputSizeU;
    info.isTransposeB = isTransposeB ? 1U : 0U;
    info.isWeightNz = isWeightNz ? 1U : 0U;
    info.aivNum = aivNum;
    info.topK = topK;
    info.worldSize = ranks;
    info.epRankId = epRankId;
    info.listLen = 1;
    info.balance = dims.balance ? 1U : 0U;
    // Slot budget sizes the prefetch slabs, plan tables and ready counters on device; one value feeds all three.
    info.balanceSlots = BalanceSlotCnt(ranks, expertPerRank);
    // Phase-1 slice geometry; both values reach the device planner through tiling, so one build can be A/B'd from
    // the launcher without a rebuild.
    info.balanceCopyRows = zbal::EnvHelper::DfcBalanceCopyRows();
    info.balanceLocalMin = zbal::EnvHelper::DfcBalanceLocalMin();
    // Hotness gate: a rank sheds only at or above this permille of the group mean, so a stricter gate stops the
    // planner from paying more weight slabs for small residual skew.
    info.balanceGatePermille = static_cast<uint32_t>(zbal::EnvHelper::DfcBalanceGatePermille());
    info.swigluLimit = swigluLimit;
    // dfc w2 host offload: the tiling carries the pool bases, the copy-lane
    // split and the group ratio; all zero/disabled on the legacy entry.
    info.w2Offload = w2OffloadOn ? 1u : 0u;
    info.w2OffloadRatio = offload ? offload->ratio : 100u;
    info.w2PoolGva = offload ? offload->poolW2Gva : 0;
    info.w2PoolS2Gva = offload ? offload->poolS2Gva : 0;

    // Prof ring reaches AIC via tiling (AIC cannot dereference epMetaGM).
    info.profBufAddr = epGroupInfo.devMemoryForProfiling;
    info.tracePointPerCore = epGroupInfo.tracePointPerCore;
    // Combine's data path and dispatch's weight UDMA are selected independently.
    info.dataOpType = epGroupInfo.dataOpType;
    info.shmemId = 0; // zbal creates exactly one smem shm per process, so its id is always 0
    const bool udmaSupported = info.dataOpType == ZBAL_DATA_OP_MTE || info.dataOpType == ZBAL_DATA_OP_AIV_UDMA;
    info.weightUdma = udmaSupported && dims.balance && zbal::EnvHelper::DfcWeightUdmaEnabled();
    // Dispatch tokens of the W4A8 route ride AIV-UDMA when EP equals the AIV core count (one source rank per core,
    // lane = coreIdx), within the UDMA lane cap. No switch: the route plus the geometry select the path, and the
    // device falls back to the MTE pull per segment when a lane or peer has no UDMA path. Other routes keep the
    // striped MTE pull. w2 offload dedicates the tail lanes to the weight copy, so it keeps MTE.
    const bool w4a8Route = route.id == zbal::quant::RouteId::Mx4A8;
    info.dispatchUdma =
        (w4a8Route && ranks == aivNum && ranks <= zbal::dfc::DFC_DISPATCH_UDMA_MAX_EP && !w2OffloadOn) ? 1U : 0U;
    info.combineRelayEnabled =
        zbal::EnvHelper::DfcCombineRelayEnabled(scenarioMode, route.id == zbal::quant::RouteId::Mx8, ranks);

    // Combine fabric-write lane budget: 0 keeps every AIV lane, the measured default — the normal combine
    // kernel's A5 core backoff does not transfer to this push path (a50 EP8: halving the lanes cost 1.5% on
    // hotskew and 8.6% on random). A smaller budget stays available as an explicit experiment.
    // The budget only reaches the AIV-tile combine walk (MX fp8 prefill); the block walk is tile-aligned with its
    // own AIC, and relay keeps every lane because its helper tasks would otherwise need their own budget.
    const bool combineTileLanes = scenarioMode == 0 && route.id == zbal::quant::RouteId::Mx8;
    const bool applyCombineLanes = combineTileLanes && info.combineRelayEnabled == 0U;
    const uint32_t rawCombineLanes = zbal::EnvHelper::DfcCombineLanes();
    if (applyCombineLanes && rawCombineLanes > aivNum) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: invalid " << ENV_NAME_DFC_COMBINE_LANES << "=" << rawCombineLanes
                                                            << ", aivNum=" << aivNum << ", epRankId=" << epRankId);
        return -1;
    }
    info.combineLanes =
        applyCombineLanes ? zbal::EnvHelper::ResolveDfcCombineLanes(rawCombineLanes, aivNum) : aivNum;
    ZBAL_LOG_DEBUG("DFC combine lanes: " << info.combineLanes << " of aivNum=" << aivNum
                                         << ", aivTile=" << combineTileLanes
                                         << ", relay=" << info.combineRelayEnabled);

    // Shared expert (validated above): weights come via tiling.
    info.sharedExpert = sharedOn ? 1U : 0U;
    info.sharedW1Gva = sharedOn ? reinterpret_cast<uintptr_t>(sharedWeight1->data) : 0;
    info.sharedS1Gva = sharedOn ? reinterpret_cast<uintptr_t>(sharedScale1->data) : 0;
    info.sharedW2Gva = sharedOn ? reinterpret_cast<uintptr_t>(sharedWeight2->data) : 0;
    info.sharedS2Gva = sharedOn ? reinterpret_cast<uintptr_t>(sharedScale2->data) : 0;

    // A5 mode-4 lane budget: rounds inside laneCount*15 use hardware flags, the tail falls back to GM.
    // The choice is a launch-level constant; the device never reshapes the layout mid-launch.
    // Size by the forced-migration worst case (epr + balanceSlots): the planner may migrate up to its own ceiling,
    // so one rank can hold every slot its prefetch budget allows.
    const uint32_t planRounds = expertPerRank + (info.balance != 0U ? info.balanceSlots : 0U);
    // Any MX fp8 TU may distribute Combine output in AIV tiles; over-constraining the combine lanes there is safe.
    const bool perCoreCombine = !(route.id == zbal::quant::RouteId::Mx8 || info.w2Offload != 0U);
    const DfcLaneConfig laneConfig = DfcChooseLaneConfig(planRounds, info.sharedExpert != 0U, perCoreCombine);
    info.laneCountDispatch = laneConfig.dispatchLanes;
    info.laneCountCombine = laneConfig.combineLanes;
    info.laneGmMask = laneConfig.gmMask;
    ZBAL_LOG_DEBUG("DFC lane budget: rounds=" << planRounds << ", dispatchLanes=" << laneConfig.dispatchLanes
                                              << ", combineLanes=" << laneConfig.combineLanes
                                              << ", gmMask=" << laneConfig.gmMask);

    auto &coc = tilingData.cocTiling;
    coc.m0 = GMM_L1M;                          // unused on device; epilogue uses a local m0=16
    coc.k0 = GMM_L1K;                          // unused on device
    coc.n0 = GMM_L1N;                          // unused on device
    coc.swizzleDirect = GMM_SWIZZLE_DIRECTION; // unused on device
    coc.swizzleOffset = GMM_SWIZZLE_OFFSET;    // unused on device
    coc.ubMoveNum = 16 * 1024;                 // elements per ping-pong chunk of GM<->UB dispatch/combine copies
    coc.pValue = 1;                            // unused on device
    coc.commNpuSplit = ranks;                  // unused on device
    coc.commDataSplit = 1;                     // unused on device
    coc.lenPerLoop = GMM_L1M * GMM_L1N / 2;    // unused on device

    // Compute MoeInitRoutingQuant tiling
    optiling::MoeInitRoutingQuantTilingBase initRoutingTiler;
    int64_t scaleDim0 = 0; // no smooth-quant scale; the MX kernel relies on smoothType == SMOOTH_NONE
    // The routing tiler sizes its queues from the same platform UB budget.
    int64_t ubSize = static_cast<int64_t>(UB_BUDGET_LIMIT);
    int64_t expertNum = static_cast<int64_t>(totalExperts);
    int64_t activeNum = 0;
    int64_t expertTokensCountOrCumsumFlag = 2;
    bool expertTokensBeforeCapacityFlag = false;
    int64_t quantModeI64 = quantMode;
    // The route owns the moe routing quant mode; for int8 weights this stays QUANT_BF16_2_INT8 (enforced above).
    switch (route.moeRoutingQuant) {
        case zbal::quant::MoeRoutingQuant::Passthrough:
            break;
        case zbal::quant::MoeRoutingQuant::Fp8E4M3:
            quantModeI64 = QUANT_BF16_2_FP8_E4M3;
            break;
        case zbal::quant::MoeRoutingQuant::Fp8E5M2:
            quantModeI64 = QUANT_BF16_2_FP8_E5M2;
            break;
    }

    int64_t aivNumInitRouting = 2 * aicNum;
    initRoutingTiler.GetPlatformInfo(aivNumInitRouting, ubSize);
    initRoutingTiler.GetShapeAttrsInfo(M, K, topK, expertNum, activeNum, expertTokensCountOrCumsumFlag,
                                       expertTokensBeforeCapacityFlag, quantModeI64, scaleDim0);
    initRoutingTiler.DoOpTiling();
    initRoutingTiler.GetWorkspaceSize();
    initRoutingTiler.PostTiling();

    coc.moeInitRoutingQuantTilingData = initRoutingTiler.quantTilingData;
    coc.initRoutingQuantTilingKey = initRoutingTiler.GetTilingKey();

    // --- workspace + H2D: sizing also fills moeWorkspaceOffset ---
    size_t requiredWorkspaceSize = CalcDispatchFFNCombineWorkspaceSize(tilingData, route, w2OffloadOn);
    // The C API boundary already resolved the true byte count (shape[0] is uint32 and truncates >4GiB).
    const size_t actualWorkspaceSize = static_cast<size_t>(workspaceBytes);
    if (actualWorkspaceSize < requiredWorkspaceSize) {
        ZBAL_LOG_ERROR("[ZBAL] ERROR: Workspace size is too SMALL!");
        ZBAL_LOG_ERROR("  Required: " << requiredWorkspaceSize << " bytes");
        ZBAL_LOG_ERROR("  Actual: " << actualWorkspaceSize << " bytes");
        return -1;
    }

    if (needTilingCopy) {
        // Synchronous copy: a stream-ordered H2D is not guaranteed to land before the kernel reads the tiling.
        ret = underapi::DlCannApi::AclrtMemcpy(tilingDevBuf, sizeof(DispatchFFNCombineTilingData), &tilingData,
                                               sizeof(DispatchFFNCombineTilingData), ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != 0) {
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: H2D tiling memcpy failed, ret=" << ret << "\n");
            return ret;
        }
    }

    // ===== 3. Launch: marshal the arguments, then one dispatcher per route =====
    uint8_t *xAddr = reinterpret_cast<uint8_t *>(x->data);
    uint8_t *weight1Addr = reinterpret_cast<uint8_t *>(weight1->data);
    uint8_t *weight2Addr = reinterpret_cast<uint8_t *>(weight2->data);
    uint8_t *expertIdAddr = reinterpret_cast<uint8_t *>(expertIds->data);
    uint8_t *scale1Addr = reinterpret_cast<uint8_t *>(scale1->data);
    uint8_t *scale2Addr = reinterpret_cast<uint8_t *>(scale2->data);
    uint8_t *probsAddr = reinterpret_cast<uint8_t *>(probs->data);
    uint8_t *outputAddr = reinterpret_cast<uint8_t *>(output->data);
    uint8_t *expertTokenNumsAddr = reinterpret_cast<uint8_t *>(expertTokenNums->data);
    uint8_t *workspaceAddr = reinterpret_cast<uint8_t *>(workspace->data);
    uint8_t *tilingDevAddr = reinterpret_cast<uint8_t *>(tilingDevBuf);
    uint8_t *epMetaAddr = reinterpret_cast<uint8_t *>(epGroupInfo.myMetaGva);
    uint32_t srcDataType = static_cast<uint32_t>(x->dataType);

    DfcXType xType = DfcXType::Bf16;
    ZBAL_VALIDATE_RETURN(DfcXTypeOf(srcDataType, xType), "unsupported x dtype, xDataType=" << srcDataType, -1);
    const DfcPhase phase = scenarioMode == 1 ? DfcPhase::Decode : DfcPhase::Prefill;
    ZbalDfcFklLaunchFn launch = nullptr;

    switch (route.id) {
        case zbal::quant::RouteId::Mx4A8:
            launch = ResolveMx4A8Launch(xType, phase);
            break;
        case zbal::quant::RouteId::Mx4A4:
            ZBAL_LOG_ERROR("DFC Mx4A4 (e2m1 activations) has no launch table yet, quantMode=" << quantMode);
            return -1;
        case zbal::quant::RouteId::Mx8: {
            DfcMxFlavor flavor = DfcMxFlavor::E4M3;
            uint32_t w1DataType = static_cast<uint32_t>(weight1->dataType);
            ZBAL_VALIDATE_RETURN(MxFlavorOf(route.moeRoutingQuant, flavor), "unsupported fp8 type:" << w1DataType, -1);
            launch = ResolveMx8Launch(flavor, xType, phase);
            break;
        }
        case zbal::quant::RouteId::Int8:
            launch = kInt8Launch[DfcIdx(xType)][DfcIdx(phase)];
            break;
    }

    if (launch == nullptr) {
        ZBAL_LOG_ERROR("dfc launch 404, quant=" << quantMode << ", xType=" << srcDataType << ", P/D=" << scenarioMode);
        return -1;
    }

    const uint32_t execFlag = BuildExecFlag(isTransposeB, isWeightNz, quantMode);
    const bool combineUdmaRequested = info.dataOpType == ZBAL_DATA_OP_AIV_UDMA;
    if (needTilingCopy && (info.weightUdma || info.dispatchUdma || combineUdmaRequested)) {
        ZBAL_LOG_WARN("DFC Host UDMA configuration, epRank="
                      << epRankId << ", groupIndex=" << epGroupInfo.groupIndex << ", weightUdma=" << info.weightUdma
                      << ", dispatchUdma=" << info.dispatchUdma << ", combineUdmaRequested=" << combineUdmaRequested);
    }
    return launch(xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr, scale2Addr, probsAddr, outputAddr,
                  expertTokenNumsAddr, workspaceAddr, tilingDevAddr, epMetaAddr, execFlag, srcDataType, aicNum, stream);
}
