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
/* Adapted from sgl-kernel-npu/csrc/deepep/ops/op_host/dispatch_ffn_combine_tiling.cpp */

#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>
#include <fstream>
#include <unistd.h>
#include <sys/stat.h>
#include <dlfcn.h>
#include <acl/acl_rt.h>
#include "dl_cann_api.h"
#include "zbal_env_helper.h"
#include "zbal_def.h"
#include "zbal_functions.h"
#include "zbal_kernel_dispatch_ffn_combine_tiling.h"
#include "moe_init_routing_quant_v2_tiling.h"
#include "zbal_comm_host_device_struct.h"

// Per-dtype merged-image launch TUs (one dtype per TU so the heavy template
// instantiations compile in parallel).
int32_t ZBALOpDispatchFFNCombineLaunchBf16(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr,
                                           uint8_t *expertIdAddr, uint8_t *scale1Addr, uint8_t *scale2Addr,
                                           uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
                                           uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr,
                                           uint32_t execFlag, uint32_t srcDataType,
                                           uint32_t aicNum, aclrtStream stream);
int32_t ZBALOpDispatchFFNCombineLaunchFp16(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr,
                                           uint8_t *expertIdAddr, uint8_t *scale1Addr, uint8_t *scale2Addr,
                                           uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
                                           uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr,
                                           uint32_t execFlag, uint32_t srcDataType,
                                           uint32_t aicNum, aclrtStream stream);
// Decode scenario TUs (int8 merged image; fp8 decode rides the FKL .so below).
int32_t ZBALOpDispatchFFNCombineLaunchBf16Decode(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr,
                                                 uint8_t *expertIdAddr, uint8_t *scale1Addr, uint8_t *scale2Addr,
                                                 uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
                                                 uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr,
                                                 uint32_t execFlag, uint32_t srcDataType, uint32_t aicNum,
                                                 aclrtStream stream);
int32_t ZBALOpDispatchFFNCombineLaunchFp16Decode(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr,
                                                 uint8_t *expertIdAddr, uint8_t *scale1Addr, uint8_t *scale2Addr,
                                                 uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
                                                 uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr,
                                                 uint32_t execFlag, uint32_t srcDataType, uint32_t aicNum,
                                                 aclrtStream stream);
// fp8 TUs (fp8e4m3/e5m2[_fp16].cpp) run only from libzbal_dfc_fp8.so; the
// merged image has no valid MX codegen on A5.

using namespace ZbalCam;
using namespace zbal;

namespace {
// A5 FKL kernels: libzbal_dfc_fp8.so (bisheng -xasc side build, shipped in
// the wheel as zbal/kernels/) exports extern "C" launch wrappers; resolved
// here once per process via dlopen/dlsym. ZBAL_DFC_FKL_SO overrides the path.
using ZbalDfcFklLaunchFn = int32_t (*)(uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                       uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint32_t,
                                       uint32_t, uint32_t, aclrtStream);

struct FklLaunchers {
    // A5
    ZbalDfcFklLaunchFn e4m3bf16;
    ZbalDfcFklLaunchFn e5m2bf16;
    ZbalDfcFklLaunchFn e4m3fp16;
    ZbalDfcFklLaunchFn e5m2fp16;
    // A5 decode scenario TUs (mx decode keeps the prefill MX stage until the
    // block-quant collector lands; the TU/scenario wiring is already distinct).
    ZbalDfcFklLaunchFn e4m3bf16Decode;
    ZbalDfcFklLaunchFn e5m2bf16Decode;
    ZbalDfcFklLaunchFn e4m3fp16Decode;
    ZbalDfcFklLaunchFn e5m2fp16Decode;
    // A3
    ZbalDfcFklLaunchFn bf16;
    ZbalDfcFklLaunchFn fp16;
};

std::string GetZbalModuleDir()
{
    Dl_info info = {};
    if (dladdr(reinterpret_cast<void *>(&GetZbalModuleDir), &info) == 0 || info.dli_fname == nullptr ||
        info.dli_fname[0] == '\0') {
        ZBAL_LOG_ERROR("GetZbalModuleDir: dladdr failed to resolve the zbal module path");
        return "";
    }
    const char *slash = std::strrchr(info.dli_fname, '/');
    if (slash == nullptr) {
        ZBAL_LOG_ERROR("GetZbalModuleDir: module path has no directory, path=" << info.dli_fname);
        return "";
    }
    return std::string(info.dli_fname, static_cast<size_t>(slash - info.dli_fname));
}

// nullptr entries mark a resolution failure; call sites fail loudly on that.
const FklLaunchers *GetFklLaunchers()
{
    static const FklLaunchers launchers = []() {
        FklLaunchers resolved{};
        const char *envSo = std::getenv("ZBAL_DFC_FKL_SO");
        const std::string soPath = (envSo != nullptr && envSo[0] != '\0')
                                       ? std::string(envSo)
                                       : GetZbalModuleDir() + "/kernels/libzbal_dfc_fp8.so";
        void *handle = dlopen(soPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            ZBAL_LOG_ERROR("GetFklLaunchers: dlopen failed, soPath=" << soPath << ", dlerror=" << dlerror());
            return resolved;
        }
        // Symbol spellings must match the TU exports exactly (lowercase m in E4m3).
        resolved.e4m3bf16 = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp8E4m3"));
        resolved.e5m2bf16 = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp8E5M2"));
        if (resolved.e4m3bf16 == nullptr || resolved.e5m2bf16 == nullptr) {
            const char *dlsymErr = dlerror();  // consume once; a second call reads as empty
            ZBAL_LOG_ERROR("GetFklLaunchers: launch symbols missing, soPath=" << soPath << ", e4m3bf16="
                           << reinterpret_cast<void *>(resolved.e4m3bf16)
                           << ", e5m2bf16=" << reinterpret_cast<void *>(resolved.e5m2bf16) << ", dlerror="
                           << (dlsymErr != nullptr ? dlsymErr : "none"));
            return FklLaunchers{};
        }
        // fp16-x symbols: optional (older .so builds); the fp8+fp16 call site errors on null.
        resolved.e4m3fp16 = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp8E4m3Fp16"));
        resolved.e5m2fp16 = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp8E5M2Fp16"));
        // decode symbols: optional for the same reason; the fp8+decode call site errors on null.
        resolved.e4m3bf16Decode = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp8E4m3Decode"));
        resolved.e5m2bf16Decode = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp8E5M2Decode"));
        resolved.e4m3fp16Decode =
            reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp8E4m3Fp16Decode"));
        resolved.e5m2fp16Decode =
            reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp8E5M2Fp16Decode"));
        // int8 symbols: optional; the ZBAL_DFC_INT8_FKL call sites fall back to the merged image.
        resolved.bf16 = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchBf16"));
        resolved.fp16 = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp16"));
        return resolved;  // handle intentionally leaks: kernels live for the process
    }();
    return &launchers;
}

// ZBAL_DFC_INT8_FKL=1: int8 launches go through the FKL .so (dav-3510 official
// GEMM); default 0 keeps the merged-image path (A3 + A5 fallback).
ZbalDfcFklLaunchFn Int8FklLaunch(ZbalDfcFklLaunchFn candidate)
{
    static const bool gateOn = Func::GetEnv<uint32_t>("ZBAL_DFC_INT8_FKL", 0) != 0;
    if (!gateOn) {
        return nullptr;
    }
    if (candidate == nullptr) {
        static const bool warnedOnce = []() {
            ZBAL_LOG_ERROR("Int8FklLaunch: ZBAL_DFC_INT8_FKL=1 but libzbal_dfc_fp8.so has no int8 launch "
                           "symbols (old wheel?); falling back to the merged-image int8 path");
            return true;
        }();
        (void)warnedOnce;
    }
    return candidate;
}
}  // namespace

namespace {

constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16 * 1024 * 1024;
constexpr uint32_t GM_ALIGN_SIZE = 512;
constexpr uint32_t TOKEN_DTYPE_BYTE_SIZE = 2;
constexpr uint32_t FLAGSTRIDE = 16;
constexpr float MB_SIZE = 1024.0 * 1024.0;
// A5 (Ascend950) UB size; host TUs cannot include the device-side header
// (zbal_kernel_utils.h UB_MAX_SIZE, 192KB for A3).
constexpr uint32_t UB_MAX_SIZE = 256 * 1024;
// Balance decision-kernel UB budget: A5 256KB minus the 8KB VF stack, A3 192KB.
// Must stay in lockstep with BALANCE_UB_LIMIT in policy/prefill_planner.hpp.
#if defined(ZBAL_ASCEND_NPU_A5)
constexpr uint64_t BALANCE_UB_LIMIT = 248 * 1024;
#else
constexpr uint64_t BALANCE_UB_LIMIT = 192 * 1024;
#endif
// Prefetch slot budget; lockstep with BalanceSlotCnt (device policy + adaptor copy), uncapped on purpose.
static inline uint32_t BalanceSlotCnt(uint32_t R, uint32_t epr)
{
    uint32_t slots = epr;
    if (R > 1 && slots < R - 1) {
        slots = R - 1;
    }
    return slots;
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
    uint64_t offset = 8;                                  // meta
    offset += BalanceWindowInts(r) * 6;                   // homeLoad .. foreignAcc
    offset += BalanceWindowInts(r * r) * 2;               // migMatrix, slotQuota
    offset += BalanceWindowInts(e);                       // expertCnt
    offset += BalanceWindowInts(epr) * 2;                 // remaining, keepRows
    offset += BalanceWindowInts(listCap * 4);             // expertList
    offset += BalanceWindowInts(listCap) * 3;             // listCumsum, g0List, entryCum
    offset += BalanceWindowInts(e);                       // allocWin, one owner block
    offset += BalanceWindowInts(e);                       // winCnt
    offset += BalanceWindowInts(e + 1);                   // winSrc
    offset += BalanceWindowInts(listCap * r) * 2;         // stagingSrc, stagingOff
    return offset;
}

static inline uint32_t AlignUp(uint32_t x, uint32_t y)
{
    return (x + y - 1) / y * y;
}

static size_t CeilUpTiling(size_t x, size_t y)
{
    return (x + y - 1) / y * y;
}
static size_t CalcDispatchFFNCombineWorkspaceSize(DispatchFFNCombineTilingData &tilingData)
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
        CeilUpTiling(static_cast<size_t>(AlignUp(M, 256)) * topK * sizeof(int32_t), GM_ALIGN_SIZE);
    // Token counts live in the zbal exchange window, not in this workspace.
    size_t cumsumMMSize =
        CeilUpTiling(static_cast<size_t>(EP) * EP * expertPerRank * sizeof(int32_t), GM_ALIGN_SIZE);
    uint32_t numPerCoreHost = AlignUp(EP * expertPerRank, 128U);
    size_t tokenPerExpertSize =
        CeilUpTiling(static_cast<size_t>(EP) * numPerCoreHost * sizeof(int32_t), GM_ALIGN_SIZE);
    size_t perTokenScale1Size = CeilUpTiling(static_cast<size_t>(maxOutputSize) * sizeof(float), GM_ALIGN_SIZE);
    size_t perTokenScale2Size = CeilUpTiling(static_cast<size_t>(maxOutputSize) * sizeof(float), GM_ALIGN_SIZE);
    size_t ptrCSize = CeilUpTiling(static_cast<size_t>(maxOutputSize) * N * TOKEN_DTYPE_BYTE_SIZE, GM_ALIGN_SIZE);
    size_t ptrC2Size = CeilUpTiling(static_cast<size_t>(maxOutputSize) * n2 * TOKEN_DTYPE_BYTE_SIZE, GM_ALIGN_SIZE);
    size_t ptrASize = CeilUpTiling(static_cast<size_t>(maxOutputSize) * K * sizeof(int8_t), GM_ALIGN_SIZE);
    size_t permutedStride = AlignUp(static_cast<size_t>(k2) * sizeof(int8_t), GM_ALIGN_SIZE);
    size_t ptrPermutedTokenSize = CeilUpTiling(static_cast<size_t>(maxOutputSize) * permutedStride, GM_ALIGN_SIZE);
    // MXFP8 GMM2 e8m0 rows; must mirror the device WorkspaceInfo slot. Unused by int8.
    size_t xScale2Bytes = (static_cast<size_t>(k2) + 31) / 32;
    size_t xScale2Row = (xScale2Bytes + 31) & ~static_cast<size_t>(31);
    size_t xScale2Size = CeilUpTiling(static_cast<size_t>(maxOutputSize) * xScale2Row, GM_ALIGN_SIZE);
    // CrossRankSync writes EP rows of expertPerRank prefix sums (dst indexed by
    // dstEpIdx * expertPerRank), so this slot must hold EP*expertPerRank int32;
    // sizing it by FLAGSTRIDE caps it at 512B and the tail rows spill into the
    // softFlag/moeExpandedX sections (row-0 payload corruption on e512 shapes).
    size_t eprCumsumSize = CeilUpTiling(static_cast<size_t>(EP) * expertPerRank * sizeof(int32_t),
                                        GM_ALIGN_SIZE);
    size_t softFlagBaseSize = CeilUpTiling(static_cast<size_t>(EP + 1) * sizeof(int32_t) * FLAGSTRIDE, GM_ALIGN_SIZE);
    // Source-side rows = max(maxOutputSize, M*topK): the moe gather writes
    // every M*topK pair at its global sorted slot, while maxOutputSize only
    // caps the received rows (gmA/gmC).
    size_t moeSrcRows = static_cast<size_t>(M) * topK;
    if (moeSrcRows < static_cast<size_t>(maxOutputSize)) {
        moeSrcRows = static_cast<size_t>(maxOutputSize);
    }
    // Moe local workspace: quantized tokens + per-token quant scales.
    size_t moeExpandedXSize = CeilUpTiling(moeSrcRows * (K + 512), GM_ALIGN_SIZE);
    // MXFP8 e8m0 rows; must mirror the device WorkspaceInfo slot. Unused by int8.
    size_t mxScaleBytes = (static_cast<size_t>(K) + 31) / 32;
    size_t mxScaleRow = (mxScaleBytes + 31) & ~static_cast<size_t>(31);
    size_t moeXScale8Size = CeilUpTiling(moeSrcRows * mxScaleRow, GM_ALIGN_SIZE);
    size_t moePerTokenScaleSizeW = CeilUpTiling(moeSrcRows * sizeof(float), GM_ALIGN_SIZE);
    // Combine local workspace: dequantized output.
    size_t ptrCombineOutputSize = CeilUpTiling(static_cast<size_t>(maxOutputSize) * K * sizeof(int16_t), GM_ALIGN_SIZE);
    // Prefill expert-balance plan tables + weight prefetch slots. Must mirror the device WorkspaceInfo plan slots and
    // the adaptor Compute copy (zbal_deepep.cpp:ComputeDispatchFFNCombineWorkspaceSize).
    const uint32_t balanceSlots = BalanceSlotCnt(EP, expertPerRank);
    uint32_t planListCap = expertPerRank + balanceSlots;
    size_t planExpertListSize = CeilUpTiling(static_cast<size_t>(planListCap) * 4 * sizeof(int32_t), GM_ALIGN_SIZE);
    size_t planListCumsumSize = CeilUpTiling(static_cast<size_t>(planListCap) * sizeof(int32_t), GM_ALIGN_SIZE);
    size_t planEntrySrcCntSize = CeilUpTiling(static_cast<size_t>(planListCap) * EP * sizeof(int32_t), GM_ALIGN_SIZE);
    size_t planEntrySrcOffSize = CeilUpTiling(static_cast<size_t>(planListCap) * EP * sizeof(int32_t), GM_ALIGN_SIZE);
    size_t planKeepRowsSize = CeilUpTiling(static_cast<size_t>(expertPerRank) * sizeof(int32_t), GM_ALIGN_SIZE);
    size_t planMetaSize = CeilUpTiling(8 * sizeof(int32_t), GM_ALIGN_SIZE);

    const uint32_t slotCnt = info.balanceToken > 0 ? balanceSlots : 0;
    size_t slotW1Size = CeilUpTiling(static_cast<size_t>(slotCnt) * K * N, GM_ALIGN_SIZE);
    size_t slotS1Size =
        CeilUpTiling(static_cast<size_t>(slotCnt) * N * (((K + 255) / 256) * 8), GM_ALIGN_SIZE);
    size_t slotW2Size = CeilUpTiling(static_cast<size_t>(slotCnt) * (N / 2) * K, GM_ALIGN_SIZE);
    size_t slotS2KB = ((N / 2 + 31) / 32 + 7) / 8 * 8;
    size_t slotS2Size = CeilUpTiling(static_cast<size_t>(slotCnt) * K * slotS2KB, GM_ALIGN_SIZE);

    // GM planner scratch (srcPrefix rows + alloc + allocMe), rows/blocks padded to 32B
    size_t planGmScratchSize = 0;
    if (info.balanceToken > 0) {
        const uint64_t eW = static_cast<uint64_t>(EP) * expertPerRank;
        const size_t epS = static_cast<size_t>(EP);
        const size_t srcPrefixSize = CeilUpTiling(epS * BalanceWindowInts(eW + 1) * sizeof(int32_t), GM_ALIGN_SIZE);
        const size_t allocSize = CeilUpTiling(epS * BalanceWindowInts(eW) * sizeof(int32_t), GM_ALIGN_SIZE);
        const size_t allocMeSize = CeilUpTiling(static_cast<size_t>(eW) * sizeof(int32_t), GM_ALIGN_SIZE);
        planGmScratchSize = srcPrefixSize + allocSize + allocMeSize;
    }
    size_t cocWorkspace = expandedRowIdxSize + cumsumMMSize +
                          tokenPerExpertSize + perTokenScale1Size + perTokenScale2Size + ptrCSize + ptrC2Size +
                          ptrASize + ptrPermutedTokenSize + xScale2Size + eprCumsumSize + softFlagBaseSize +
                          moeExpandedXSize + moeXScale8Size + moePerTokenScaleSizeW + ptrCombineOutputSize +
                          planExpertListSize + planListCumsumSize + planEntrySrcCntSize + planEntrySrcOffSize +
                          planKeepRowsSize + planMetaSize + slotW1Size + slotS1Size + slotW2Size + slotS2Size +
                          planGmScratchSize;

    // initRouting workspace: sort + scatter + flags + reserved
    size_t initRoutingWorkspace =
        static_cast<size_t>(M) * topK * sizeof(float) * 2 * 3 + static_cast<size_t>(M) * topK * sizeof(int32_t) * 2 +
        info.aivNum * 2 * sizeof(int32_t) + 16 * 1024 * 1024;

    // initRouting scratch sits after the coc region: the moe output buffers
    // live inside coc, so the layouts must not overlap.
    size_t usrSize = cocWorkspace + initRoutingWorkspace;

    // MOE scratch starts at the end of the coc region (device reads this offset).
    tilingData.dispatchFFNCombineInfo.moeWorkspaceOffset = cocWorkspace;

    return SYSTEM_NEED_WORKSPACE + usrSize;
}


} // namespace

int32_t ZBALOpDispatchFFNCombine(const zbal_tensor_info_t *x, const zbal_tensor_info_t *weight1,
                                 const zbal_tensor_info_t *weight2, const zbal_tensor_info_t *expertIds,
                                 const zbal_tensor_info_t *scale1, const zbal_tensor_info_t *scale2,
                                 const zbal_tensor_info_t *probs, const zbal_tensor_info_t *output,
                                 const zbal_tensor_info_t *expertTokenNums, const zbal_tensor_info_t *workspace,
                                 int64_t maxOutputSize, int64_t numExperts, int64_t quantMode, bool isTransposeB,
                                 bool isWeightNz, void *tilingDevBuf, const std::string &groupName,
                                 aclrtStream stream, const CommGroupInfo &epGroupInfo, int64_t flags,
                                 int64_t workspaceBytes, bool needTilingCopy, int64_t scenarioMode)
{
    (void)groupName;
    (void)flags;

    // Balance knobs come from the environment (the adaptor reads the same pair
    // for workspace sizing earlier in this synchronous launch path).
    const int64_t balanceToken = zbal::EnvHelper::EffectiveDfcBalanceToken(scenarioMode);
    if (balanceToken < 0 || balanceToken > 0xFFFF) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: invalid balanceToken=" << balanceToken << " (0 or 1..65535)");
        return -1;
    }
    if (balanceToken > 0 && numExperts > 2048) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: numExperts=" << numExperts << " exceeds 2048, tk=" << balanceToken);
        return -1;
    }
    const int64_t deviceBalanceToken = balanceToken;
    if (balanceToken > 0) {
        const uint64_t r = static_cast<uint64_t>(epGroupInfo.groupSize);
        const uint64_t epr = static_cast<uint64_t>(numExperts) / r;
        // Mirrors BalanceMakePlanLayout in policy/prefill_planner.hpp
        const uint64_t ints = BalanceResidentPlanInts(r, epr);
        if (ints * sizeof(int32_t) > BALANCE_UB_LIMIT) {
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: balance plan does not fit the decision kernel UB, ints="
                           << ints << " bytes=" << ints * sizeof(int32_t) << " numExperts=" << numExperts
                           << " epRankSize=" << r << ", set ZBAL_DFC_BALANCE_TOKEN=0 for identity");
            return -1;
        }
    }
    uint32_t aicNum = 0;
    auto ret = underapi::DlCannApi::AclrtGetAICCountInCurrentThread(&aicNum);
    if (ret != 0 || aicNum == 0) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: failed to get AIC core count, ret=" << ret << ", aicNum=" << aicNum
                       << "\n");
        return -1;
    }
    uint32_t aivNum = 0;
    ret = underapi::DlCannApi::AclrtGetAIVCountInCurrentThread(&aivNum);
    if (ret != 0 || aivNum == 0) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: failed to get AIV core count, ret=" << ret << ", aivNum=" << aivNum
                       << "\n");
        return -1;
    }

#ifdef ZBAL_ASCEND_NPU_A5
    // The 3/4 core-count fold is a correctness constraint: the mixed AIC/AIV
    // SyncAll group and the moe routing tiler (2*aicNum platform AIV) are only
    // consistent at the folded count; full count cross-rank-spins on a range
    // of shapes.
    aicNum = aicNum * 3 / 4;
    aivNum = aivNum * 3 / 4;
#endif

    DispatchFFNCombineTilingData tilingData;
    (void)memset(&tilingData, 0, sizeof(tilingData));

    uint32_t epRankSize = static_cast<uint32_t>(epGroupInfo.groupSize);
    uint32_t epRankId = static_cast<uint32_t>(epGroupInfo.myGroupRank);
    uint32_t M = static_cast<uint32_t>(x->shape[0]);
    uint32_t K = static_cast<uint32_t>(x->shape[1]);
    // fp8 weights arrive as ND [nle, N, K]; int8 zN stays [nle, K, N] — N rides
    // in dim 1 for fp8, dim 2 otherwise.
    const bool w1Fp8Nd = weight1->dataType == ZBAL_DATA_TYPE_FP8_E4M3 ||
                         weight1->dataType == ZBAL_DATA_TYPE_FP8_E5M2;
    uint32_t N = w1Fp8Nd ? static_cast<uint32_t>(weight1->shape[1])
                         : static_cast<uint32_t>(weight1->shape[2]);
    uint32_t expertPerRank = static_cast<uint32_t>(weight1->shape[0]);
    uint32_t topK = static_cast<uint32_t>(expertIds->shape[1]);
    uint32_t maxOutputSizeU = static_cast<uint32_t>(maxOutputSize);

    const uint32_t totalExperts = expertPerRank * epRankSize;
    if (epRankSize > DFC_MAX_EP || totalExperts * sizeof(int32_t) > DFC_STATE_CNT_GEN_OFFSET) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: EP/epr exceed, EP=" << epRankSize << ", epr=" << expertPerRank);
        return -1;
    }

    const uint64_t stateNeed = DfcStateWindowNeed(epRankSize, totalExperts);
    if (stateNeed > epGroupInfo.sizeForExchangeAddress) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: EP/E make meta exceed, EP=" << epRankSize << ",E=" << totalExperts);
        return -1;
    }

    // ids 0..8 hold 135 dispatch sets (9/10 are the C2V/V2C handshake); overflow deadlocks the grid
    const uint32_t planGroups = expertPerRank + BalanceSlotCnt(epRankSize, expertPerRank);
    const uint32_t groups = balanceToken > 0 ? planGroups : expertPerRank;
    if (groups + 1U > DFC_MAX_DISPATCH_SETS) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: groups make flags exceed, groups=" << groups);
        return -1;
    }

    auto &info = tilingData.dispatchFFNCombineInfo;
    info.M = M;
    info.K = K;
    info.N = N;
    info.expertPerRank = expertPerRank;
    info.maxOutputSize = maxOutputSizeU;
    info.isTransposeB = isTransposeB ? 1U : 0U;
    info.isWeightNz = isWeightNz ? 1U : 0U;
    info.aivNum = aivNum;
    info.totalUbSize = UB_MAX_SIZE;
    info.topK = topK;
    info.worldSize = epRankSize;
    info.epRankId = epRankId;
    info.listLen = 1;
    info.balanceToken = deviceBalanceToken > 0 ? static_cast<uint32_t>(deviceBalanceToken) : 0;

    // Prof ring reaches AIC via tiling (AIC cannot dereference epMetaGM).
    info.profBufAddr = epGroupInfo.devMemoryForProfiling;
    info.tracePointPerCore = epGroupInfo.tracePointPerCore;

    auto &coc = tilingData.cocTiling;
    coc.m0 = GMM_L1M;                            // unused on device; epilogue uses a local m0=16
    coc.k0 = GMM_L1K;                            // unused on device
    coc.n0 = GMM_L1N;                            // unused on device
    coc.swizzleDirect = GMM_SWIZZLE_DIRECTION;   // unused on device
    coc.swizzleOffset = GMM_SWIZZLE_OFFSET;      // unused on device
    coc.ubMoveNum = 16 * 1024;  // elements per ping-pong chunk of GM<->UB dispatch/combine copies
    coc.pValue = 1;                              // unused on device
    coc.commNpuSplit = epRankSize;               // unused on device
    coc.commDataSplit = 1;                       // unused on device
    coc.lenPerLoop = GMM_L1M * GMM_L1N / 2;      // unused on device

    // Compute MoeInitRoutingQuantV2 tiling
    optiling::MoeInitRoutingQuantV2TilingBase initRoutingTiler;
    int64_t inputXDtypeSize = sizeof(int16_t); // bf16/fp16
    int64_t scaleDim0 = 0;
    // The routing tiler sizes its TPipe queues from ubSize and must be fed the
    // chip's usable figure: AscendC GetUBSizeInBytes() only exists for arch
    // 3003/3113/3510 (it returns 0 on 2201, so A3 keeps the platform's 192KB);
    // on 950PR (3510) GetRuntimeUBSize() = 256KB gross minus the 8KB VF-stack
    // reserve (kernel_operator_sys_var_intf.h: RESERVED_UB_SIZE = 8 * 1024) =
    // 248KB. Budgeting above it admits one-core-sort layouts that overrun the
    // reserve (deterministic 507015 at t1024 x topK=8 under the 256KB gross).
#ifdef ZBAL_ASCEND_NPU_A3
    int64_t ubSize = 192 * 1024;
#else
    int64_t ubSize = 248 * 1024;
#endif
    int64_t expertCapacity = 0;
    int64_t expertNum = static_cast<int64_t>(expertPerRank) * epRankSize;
    int64_t activeNum = 0;
    int64_t dropPadMode = 0;
    int64_t expertTokensCountOrCumsumFlag = 2;
    bool expertTokensBeforeCapacityFlag = false;
    int64_t quantModeI64 = quantMode;
    // fp8 weights: the moe quant mode is derived from weight1's dtype; the
    // caller-passed 0/1 keeps its meaning for int8 weights.
    uint32_t w1DataType = static_cast<uint32_t>(weight1->dataType);
    if (w1DataType == ZBAL_DATA_TYPE_FP8_E4M3) {
        quantModeI64 = QUANT_BF16_2_FP8_E4M3;
    } else if (w1DataType == ZBAL_DATA_TYPE_FP8_E5M2) {
        quantModeI64 = QUANT_BF16_2_FP8_E5M2;
    }
    int64_t aivNumInitRouting = 2 * aicNum;
    initRoutingTiler.GetPlatformInfo(aivNumInitRouting, ubSize);
    initRoutingTiler.GetShapeAttrsInfo(M, K, topK, expertCapacity, expertNum, activeNum, dropPadMode,
                                       expertTokensCountOrCumsumFlag, expertTokensBeforeCapacityFlag, inputXDtypeSize,
                                       quantModeI64, scaleDim0);
    initRoutingTiler.DoOpTiling();
    initRoutingTiler.GetWorkspaceSize();
    initRoutingTiler.PostTiling();

    coc.moeInitRoutingQuantV2TilingData = initRoutingTiler.quantTilingData;
    coc.initRoutingQuantTilingKey = initRoutingTiler.GetTilingKey();
    // One line per distinct (shape, key): names the moe variant a config
    // actually dispatches to when bisecting shape-gated failures.
    {
        static int64_t lastKey = -1;
        static uint32_t lastM = 0;
        static int64_t lastExperts = 0;
        if (coc.initRoutingQuantTilingKey != lastKey || M != lastM || expertNum != lastExperts) {
            printf("[ZBAL][DFC] moe tiling M=%u K=%u topK=%u expertNum=%lld aicNum=%u tilingKey=%lld\n", M, K, topK,
                   static_cast<long long>(expertNum), aicNum, static_cast<long long>(coc.initRoutingQuantTilingKey));
            fflush(stdout);
            lastKey = coc.initRoutingQuantTilingKey;
            lastM = M;
            lastExperts = expertNum;
        }
    }

    // Check workspace size.  This also fills moeWorkspaceOffset into tilingData.
    size_t requiredWorkspaceSize = CalcDispatchFFNCombineWorkspaceSize(tilingData);
    // zbal_tensor_info_t::shape is uint32 (64B-cacheline ABI) - a workspace larger
    // than 4 GiB truncates there, so the caller passes the true byte count
    // alongside (0 = legacy callers, fall back to the shape-derived value).
    size_t actualWorkspaceSize = workspaceBytes > 0 ? static_cast<size_t>(workspaceBytes)
                                                   : static_cast<size_t>(workspace->shape[0]);
    if (actualWorkspaceSize < requiredWorkspaceSize) {
        ZBAL_LOG_ERROR("[ZBAL] ERROR: Workspace size is too SMALL!\n");
        ZBAL_LOG_ERROR("  Required: " << requiredWorkspaceSize << " bytes (" << requiredWorkspaceSize / MB_SIZE
                                      << " MB)\n");
        ZBAL_LOG_ERROR("  Actual: " << actualWorkspaceSize << " bytes (" << actualWorkspaceSize / MB_SIZE << " MB)\n");
        return -1;
    }

    if (needTilingCopy) {
        // Synchronous copy: a stream-ordered H2D is not guaranteed to land
        // before the kernel consumes the tiling.
        ret = underapi::DlCannApi::AclrtMemcpy(tilingDevBuf, sizeof(DispatchFFNCombineTilingData), &tilingData,
                                               sizeof(DispatchFFNCombineTilingData), ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != 0) {
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: H2D tiling memcpy failed, ret=" << ret << "\n");
            return ret;
        }
    }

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

#ifdef ZBAL_ASCEND_NPU_A5
    if (w1DataType == ZBAL_DATA_TYPE_FP8_E4M3 || w1DataType == ZBAL_DATA_TYPE_FP8_E5M2) {
        // fp8 ships on A5 only. Scale layout is (rows, (2, kb/2)) with kb = K/32, two 32-element blocks per
        // k-fractal, so kb must be even -> K%64==0; GMM2 contracts over k2 = N/2, so kb2 = N/64 must be even
        // -> N%128==0. e8m0 rows are kb bytes padded to 32B (kbRow): kb != kbRow shifts the scale reads.
        if (K % 64 != 0 || N % 128 != 0) {
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: fp8 weights require K%64==0 and N%128==0 (K="
                           << K << ", N=" << N << ", w1DataType=" << w1DataType << ")");
            return -1;
        }

        // K%1024==0 <=> kb is a multiple of 32, so the 32B-padded row stride equals kb and reads stay aligned.
        if (K % 1024 != 0) {
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: A5 fp8 weights require K%1024==0 (K=" << K << ", N=" << N
                           << ", w1DataType=" << w1DataType << "), pick a hidden dim that is a multiple of 1024");
            return -1;
        }

        if (srcDataType != ZBAL_DATA_TYPE_BFP16 && srcDataType != ZBAL_DATA_TYPE_FP16) {
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: fp8 weights require bf16/fp16 x (x dataType="
                           << srcDataType << ", w1DataType=" << w1DataType << ")");
            return -1;
        }
        if (weight2->dataType != w1DataType) {
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: fp8 weight1 requires weight2 in the same fp8 format (w1="
                           << w1DataType << ", w2=" << weight2->dataType << ")");
            return -1;
        }

        const FklLaunchers *fkl = GetFklLaunchers();
        const bool xIsFp16 = srcDataType == ZBAL_DATA_TYPE_FP16;
        // The launch symbol encodes (weight flavor, x dtype, phase).
        ZbalDfcFklLaunchFn fklLaunch = nullptr;
        if (scenarioMode == 1) {
            if (w1DataType == ZBAL_DATA_TYPE_FP8_E4M3) {
                fklLaunch = xIsFp16 ? fkl->e4m3fp16Decode : fkl->e4m3bf16Decode;
            } else {
                fklLaunch = xIsFp16 ? fkl->e5m2fp16Decode : fkl->e5m2bf16Decode;
            }
        } else {
            if (w1DataType == ZBAL_DATA_TYPE_FP8_E4M3) {
                fklLaunch = xIsFp16 ? fkl->e4m3fp16 : fkl->e4m3bf16;
            } else {
                fklLaunch = xIsFp16 ? fkl->e5m2fp16 : fkl->e5m2bf16;
            }
        }
        if (fklLaunch == nullptr) {
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: no FKL fp8 kernel available for this x dtype/mode "
                           "(libzbal_dfc_fp8.so missing/broken or predates these TUs), w1DataType="
                           << w1DataType << ", xDataType=" << srcDataType << ", scenarioMode=" << scenarioMode);
            return -1;
        }
        return fklLaunch(xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr, scale2Addr, probsAddr, outputAddr,
                         expertTokenNumsAddr, workspaceAddr, tilingDevAddr, epMetaAddr, execFlag, srcDataType, aicNum,
                         stream);
    }
#else
    if (w1DataType == ZBAL_DATA_TYPE_FP8_E4M3 || w1DataType == ZBAL_DATA_TYPE_FP8_E5M2) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: fp8 weights ship for A5 only (w1DataType=" << w1DataType << ")");
        return -1;
    }
#endif
    // Scenario selection (framework plan §4.3): the mode picks a launch symbol,
    // i.e. a TU compiled against its ScenarioPolicy — never a runtime branch
    // inside the kernel. 0 = prefill, 1 = decode.
    if (srcDataType == ZBAL_DATA_TYPE_BFP16) {
        if (scenarioMode == 1) {
            return ZBALOpDispatchFFNCombineLaunchBf16Decode(xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr,
                                                            scale2Addr, probsAddr, outputAddr, expertTokenNumsAddr,
                                                            workspaceAddr, tilingDevAddr, epMetaAddr, execFlag,
                                                            srcDataType, aicNum, stream);
        }
        const ZbalDfcFklLaunchFn fkl = Int8FklLaunch(GetFklLaunchers()->bf16);
        if (fkl != nullptr) {
            return fkl(xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr, scale2Addr, probsAddr, outputAddr,
                       expertTokenNumsAddr, workspaceAddr, tilingDevAddr, epMetaAddr, execFlag, srcDataType, aicNum,
                       stream);
        }
        return ZBALOpDispatchFFNCombineLaunchBf16(xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr,
                                                  scale2Addr, probsAddr, outputAddr, expertTokenNumsAddr,
                                                  workspaceAddr, tilingDevAddr, epMetaAddr, execFlag, srcDataType,
                                                  aicNum, stream);
    }
    if (srcDataType == ZBAL_DATA_TYPE_FP16) {
        if (scenarioMode == 1) {
            return ZBALOpDispatchFFNCombineLaunchFp16Decode(xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr,
                                                            scale2Addr, probsAddr, outputAddr, expertTokenNumsAddr,
                                                            workspaceAddr, tilingDevAddr, epMetaAddr, execFlag,
                                                            srcDataType, aicNum, stream);
        }
        const ZbalDfcFklLaunchFn fkl = Int8FklLaunch(GetFklLaunchers()->fp16);
        if (fkl != nullptr) {
            return fkl(xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr, scale2Addr, probsAddr, outputAddr,
                       expertTokenNumsAddr, workspaceAddr, tilingDevAddr, epMetaAddr, execFlag, srcDataType, aicNum,
                       stream);
        }
        return ZBALOpDispatchFFNCombineLaunchFp16(xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr,
                                                  scale2Addr, probsAddr, outputAddr, expertTokenNumsAddr,
                                                  workspaceAddr, tilingDevAddr, epMetaAddr, execFlag, srcDataType,
                                                  aicNum, stream);
    }
    ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: unsupported x dataType " << srcDataType
                                                                       << " (w1DataType=" << w1DataType
                                                                       << "), only bfp16/fp16 x are supported");
    return -1;
}
