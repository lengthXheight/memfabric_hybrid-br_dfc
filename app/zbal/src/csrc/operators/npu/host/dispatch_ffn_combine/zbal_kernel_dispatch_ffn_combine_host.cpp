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
#include <cstdio>
#include <string>
#include <vector>
#include <fstream>
#include <unistd.h>
#include <sys/stat.h>
#include <dlfcn.h>
#include <acl/acl_rt.h>
#include "dl_cann_api.h"
#include "zbal_dfc_layout.h"
#include "zbal_env_helper.h"
#include "zbal_def.h"
#include "zbal_quant_route.h"
#include "zbal_functions.h"
#include "zbal_kernel_dispatch_ffn_combine_tiling.h"
#include "moe_init_routing_quant_v2_tiling.h"
#include "zbal_comm_host_device_struct.h"

// Per-dtype merged-image launch TUs, one dtype per TU so the heavy template instantiations compile in parallel.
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
// fp8 TUs run only from libzbal_dfc_fp8.so: the merged image has no valid MX codegen on A5.

using namespace ZbalCam;
using namespace zbal;

namespace {
// A5 FKL kernels: libzbal_dfc_fp8.so (bisheng -xasc side build, shipped as zbal/kernels/ next to this
// module) exports the launch wrappers, resolved here once per process via dlopen/dlsym.
using ZbalDfcFklLaunchFn = int32_t (*)(uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                       uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint32_t,
                                       uint32_t, uint32_t, aclrtStream);

struct FklLaunchers {
    // A5
    ZbalDfcFklLaunchFn e4m3bf16;
    ZbalDfcFklLaunchFn e5m2bf16;
    ZbalDfcFklLaunchFn e4m3fp16;
    ZbalDfcFklLaunchFn e5m2fp16;
    // A5 decode TUs; mx decode keeps the prefill MX stage until the block-quant collector lands.
    ZbalDfcFklLaunchFn e4m3bf16Decode;
    ZbalDfcFklLaunchFn e5m2bf16Decode;
    ZbalDfcFklLaunchFn e4m3fp16Decode;
    ZbalDfcFklLaunchFn e5m2fp16Decode;
    ZbalDfcFklLaunchFn w4a8bf16;
    ZbalDfcFklLaunchFn w4a8fp16;
    ZbalDfcFklLaunchFn w4a8bf16Decode;
    ZbalDfcFklLaunchFn w4a8fp16Decode;
    // int8 launch symbols, used only behind the ZBAL_DFC_INT8_FKL gate.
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
        const std::string coreDir = GetZbalModuleDir();
        if (coreDir.empty()) {
            // Never fall back to a relative path: "/kernels/..." at the FS root hides the real failure.
            ZBAL_LOG_ERROR("GetFklLaunchers: cannot resolve the zbal module dir, fp8/W4A8 routes unavailable");
            return resolved;
        }
        const std::string soPath = coreDir + "/kernels/libzbal_dfc_fp8.so";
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
        resolved.w4a8bf16 = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp4E2m1W4A8"));
        resolved.w4a8fp16 = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp4E2m1W4A8Fp16"));
        resolved.w4a8bf16Decode =
            reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp4E2m1W4A8Decode"));
        resolved.w4a8fp16Decode =
            reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp4E2m1W4A8Fp16Decode"));
        // int8 symbols: optional; the ZBAL_DFC_INT8_FKL call sites fall back to the merged image.
        resolved.bf16 = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchBf16"));
        resolved.fp16 = reinterpret_cast<ZbalDfcFklLaunchFn>(dlsym(handle, "ZbalDfcFklLaunchFp16"));
        return resolved;  // handle intentionally leaks: kernels live for the process
    }();
    return &launchers;
}

// ZBAL_DFC_INT8_FKL=1: int8 launches ride the FKL .so (dav-3510 official GEMM); default 0 keeps the merged image.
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

// int8 launch entry per (x dtype, scenario); only prefill may ride the FKL build, decode always runs the
// merged image. nullptr means the x dtype is unsupported.
ZbalDfcFklLaunchFn SelectInt8Launch(uint32_t srcDataType, uint32_t scenarioMode)
{
    if (srcDataType == ZBAL_DATA_TYPE_BFP16) {
        if (scenarioMode == 1) {
            return ZBALOpDispatchFFNCombineLaunchBf16Decode;
        }
        const ZbalDfcFklLaunchFn gated = Int8FklLaunch(GetFklLaunchers()->bf16);
        return gated != nullptr ? gated : ZBALOpDispatchFFNCombineLaunchBf16;
    }
    if (srcDataType == ZBAL_DATA_TYPE_FP16) {
        if (scenarioMode == 1) {
            return ZBALOpDispatchFFNCombineLaunchFp16Decode;
        }
        const ZbalDfcFklLaunchFn gated = Int8FklLaunch(GetFklLaunchers()->fp16);
        return gated != nullptr ? gated : ZBALOpDispatchFFNCombineLaunchFp16;
    }
    return nullptr;
}
}  // namespace

namespace {

constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16 * 1024 * 1024;
constexpr uint32_t TOKEN_DTYPE_BYTE_SIZE = 2;
constexpr uint32_t FLAGSTRIDE = 16;
constexpr float MB_SIZE = 1024.0 * 1024.0;
// A5 UB size; host TUs cannot include the device-side header (A3's UB_MAX_SIZE is 192KB).
constexpr uint32_t UB_MAX_SIZE = 256 * 1024;
// Decision-kernel UB budget: A5 248KB (256KB minus the 8KB VF stack), A3 192KB; lockstep with prefill_planner.hpp.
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

// Call view shared by the validators: shape facts plus the balance token and exchange meta window.
struct DfcDims {
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t topK;
    uint32_t epr;    // experts of this rank, from weight1->shape[0]
    uint32_t ranks;  // EP group size
    int64_t experts; // global expert count
    int64_t balanceToken;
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
                         "DFC invalid routing metadata, ids dtype=" << ids.dataType << ", probs dtype="
                             << probs.dataType << ", M=" << d.m << ", topK=" << d.topK, -1);
    ZBAL_VALIDATE_RETURN(output.dataType == x.dataType && output.dim == 2 && output.shape[0] == d.m &&
                             output.shape[1] == d.k,
                         "DFC invalid output, dtype=" << output.dataType << ", x dtype=" << x.dataType
                             << ", M=" << d.m << ", K=" << d.k, -1);
    ZBAL_VALIDATE_RETURN(counts.dataType == ZBAL_DATA_TYPE_INT32,
                         "DFC invalid expertTokenNums dtype=" << counts.dataType, -1);
    ZBAL_VALIDATE_RETURN(d.ranks > 0 && d.experts > 0 && d.experts % d.ranks == 0,
                         "DFC invalid experts/ranks, experts=" << d.experts << ", ranks=" << d.ranks, -1);
    // Capacity contracts: every plan / flag / state table must fit its budget before tiling sizes it.
    ZBAL_VALIDATE_RETURN(d.balanceToken >= 0 && d.balanceToken <= 0xFFFF,
                         "DFC invalid balanceToken=" << d.balanceToken << " (0 or 1..65535)", -1);
    ZBAL_VALIDATE_RETURN(d.balanceToken == 0 || d.experts <= 2048,
                         "DFC numExperts=" << d.experts << " exceeds 2048, tk=" << d.balanceToken, -1);
    if (d.balanceToken > 0) {
        // Mirrors BalanceMakePlanLayout in policy/prefill_planner.hpp
        const uint64_t balanceEpr = static_cast<uint64_t>(d.experts) / d.ranks;
        const uint64_t ints = BalanceResidentPlanInts(d.ranks, balanceEpr);
        ZBAL_VALIDATE_RETURN(ints * sizeof(int32_t) <= BALANCE_UB_LIMIT,
                             "DFC balance plan does not fit the decision kernel UB, ints="
                                 << ints << " bytes=" << ints * sizeof(int32_t) << " numExperts=" << d.experts
                                 << " epRankSize=" << d.ranks << ", set ZBAL_DFC_BALANCE_TOKEN=0 for identity", -1);
    }
    const uint32_t totalExperts = d.epr * d.ranks;
    ZBAL_VALIDATE_RETURN(d.ranks <= DFC_MAX_EP && totalExperts * sizeof(int32_t) <= DFC_STATE_CNT_GEN_OFFSET,
                         "DFC EP/epr exceed, EP=" << d.ranks << ", epr=" << d.epr, -1);
    ZBAL_VALIDATE_RETURN(DfcStateWindowNeed(d.ranks, totalExperts) <= d.metaWindowBytes,
                         "DFC EP/E make meta exceed, EP=" << d.ranks << ", E=" << totalExperts, -1);
    // ids 0..8 hold 135 dispatch sets (9/10 are the C2V/V2C handshake); overflow deadlocks the grid
    const uint32_t groups = d.balanceToken > 0 ? d.epr + BalanceSlotCnt(d.ranks, d.epr) : d.epr;
    ZBAL_VALIDATE_RETURN(groups + 1U <= DFC_MAX_DISPATCH_SETS, "DFC groups make flags exceed, groups=" << groups, -1);
    return 0;
}

#if defined(ZBAL_ASCEND_NPU_A5)
// A5 fp8 scale rows are (2, kb/2) chunks with kb = K/32, so kb must be even (K%64==0; GMM2 over N/2: N%128==0);
// K%1024 keeps the 32B-padded e8m0 row stride equal to kb.
int32_t ValidateMx(const zbal_tensor_info_t &w1, const zbal_tensor_info_t &w2, const DfcDims &d)
{
    ZBAL_VALIDATE_RETURN(d.k % 64 == 0 && d.n % 128 == 0,
                         "DFC fp8 weights require K%64==0 and N%128==0, K=" << d.k << ", N=" << d.n
                             << ", w1 dtype=" << w1.dataType, -1);
    ZBAL_VALIDATE_RETURN(d.k % 1024 == 0,
                         "DFC A5 fp8 weights require K%1024==0, K=" << d.k << ", N=" << d.n
                             << ", pick a hidden dim that is a multiple of 1024", -1);
    ZBAL_VALIDATE_RETURN(w2.dataType == w1.dataType,
                         "DFC fp8 weight2 must match the weight1 flavor, w1=" << w1.dataType
                             << ", w2=" << w2.dataType, -1);
    return 0;
}

// Packed FP4: GMM1 weights [nle, K/2, N], GMM2 [nle, K, N/4]; both e8m0 scale tensors ride in as INT8 bytes.
int32_t ValidateW4A8(const zbal_tensor_info_t &w1, const zbal_tensor_info_t &w2, const zbal_tensor_info_t &s1,
                     const zbal_tensor_info_t &s2, const DfcDims &d)
{
    ZBAL_VALIDATE_RETURN(w1.dataType == ZBAL_DATA_TYPE_FP4_E2M1X2 && w2.dataType == w1.dataType,
                         "DFC W4A8 requires FP4 W1/W2, W1=" << w1.dataType << ", W2=" << w2.dataType, -1);
    ZBAL_VALIDATE_RETURN(d.k % 64 == 0 && d.n % 128 == 0 && static_cast<uint64_t>(d.k) * d.n <= INT32_MAX &&
                             w1.shape[0] == d.epr && w1.shape[2] == d.k / 2 && w2.dim == 3 &&
                             w2.shape[0] == d.epr && w2.shape[1] == d.k && w2.shape[2] == d.n / 4,
                         "DFC W4A8 invalid packed dimensions, M=" << d.m << ", K=" << d.k << ", N=" << d.n
                             << ", epr=" << d.epr << ", ranks=" << d.ranks, -1);
    ZBAL_VALIDATE_RETURN(zbal::dfc::Align256(d.k) + zbal::dfc::Align32(d.k / 32) <= d.k + 512,
                         "DFC W4A8 routing scale tail exceeds the 512-byte reserve, K=" << d.k, -1);
    ZBAL_VALIDATE_RETURN(s1.dataType == ZBAL_DATA_TYPE_INT8 && s2.dataType == ZBAL_DATA_TYPE_INT8,
                         "DFC W4A8 invalid E8M0 scales, K=" << d.k << ", N=" << d.n << ", epr=" << d.epr
                             << ", S1 dtype=" << s1.dataType << ", S2 dtype=" << s2.dataType, -1);
    return 0;
}
#endif  // ZBAL_ASCEND_NPU_A5

// Nothing else proves the fallback route's payload is int8: a bf16/fp16 weight would otherwise run the int8 kernel.
int32_t ValidateInt8(const zbal_tensor_info_t &w1, const zbal_tensor_info_t &w2)
{
    ZBAL_VALIDATE_RETURN(w1.dataType == ZBAL_DATA_TYPE_INT8 && w2.dataType == ZBAL_DATA_TYPE_INT8,
                         "DFC int8 route requires INT8 W1/W2, W1=" << w1.dataType << ", W2=" << w2.dataType, -1);
    return 0;
}

static size_t CalcDispatchFFNCombineWorkspaceSize(DispatchFFNCombineTilingData &tilingData,
                                                  const zbal::quant::Route &route)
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
    // Moe local workspace: quantized tokens + per-token quant scales.
    const uint64_t aRowBytes = zbal::dfc::PayloadBytes(K, route.aPayloadBits);
    size_t moeExpandedXSize = zbal::dfc::Align512(moeSrcRows * (aRowBytes + 512));
    // MXFP8 e8m0 rows; must mirror the device WorkspaceInfo slot. Unused by int8.
    size_t mxScaleRow = zbal::dfc::MxScaleTensorRow(K);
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

    const uint32_t slotCnt = info.balanceToken > 0 ? balanceSlots : 0;
    const size_t slotsU = slotCnt;
    size_t slotW1Size = zbal::dfc::Align512(slotsU * zbal::dfc::W1SlabBytes(K, N, route.bPayloadBits));
    size_t slotS1Size = zbal::dfc::Align512(slotsU * zbal::dfc::S1SlabBytes(K, N));
    size_t slotW2Size = zbal::dfc::Align512(slotsU * zbal::dfc::W2SlabBytes(K, N, route.bPayloadBits));
    size_t slotS2Size = zbal::dfc::Align512(slotsU * zbal::dfc::S2SlabBytes(K, N));

    // GM planner scratch (srcPrefix rows + alloc + allocMe), rows/blocks padded to 32B
    size_t planGmScratchSize = 0;
    if (info.balanceToken > 0) {
        const uint64_t eW = static_cast<uint64_t>(EP) * expertPerRank;
        const size_t epS = static_cast<size_t>(EP);
        const size_t srcPrefixSize = zbal::dfc::Align512(epS * BalanceWindowInts(eW + 1) * sizeof(int32_t));
        const size_t allocSize = zbal::dfc::Align512(epS * BalanceWindowInts(eW) * sizeof(int32_t));
        const size_t allocMeSize = zbal::dfc::Align512(static_cast<size_t>(eW) * sizeof(int32_t));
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

    // initRouting scratch follows the coc region; the moe output buffers live inside coc, so they must not overlap.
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
                                 int64_t workspaceBytes, bool needTilingCopy, int64_t scenarioMode, float swigluLimit)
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
    dims.balanceToken = zbal::EnvHelper::EffectiveDfcBalanceToken(scenarioMode);
    dims.metaWindowBytes = epGroupInfo.sizeForExchangeAddress;
    int32_t validateRet = ValidateCommon(*x, *weight1, *expertIds, *probs, *output, *expertTokenNums, dims);
    if (validateRet != 0) {
        return validateRet;
    }
    switch (route.id) {
    case zbal::quant::RouteId::W4A8:
#ifdef ZBAL_ASCEND_NPU_A5
        validateRet = ValidateW4A8(*weight1, *weight2, *scale1, *scale2, dims);
#else
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: W4A8 ships for A5 only, quantMode=" << quantMode);
        return -1;
#endif
        break;
    case zbal::quant::RouteId::Mx:
#ifdef ZBAL_ASCEND_NPU_A5
        validateRet = ValidateMx(*weight1, *weight2, dims);
#else
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: fp8 weights ship for A5 only, w1DataType=" << weight1->dataType);
        return -1;
#endif
        break;
    case zbal::quant::RouteId::Int8:
        validateRet = ValidateInt8(*weight1, *weight2);
        break;
    }
    if (validateRet != 0) {
        return validateRet;
    }

    // ===== 2. Prepare: build the tiling data, prove the workspace fits, ship it to the device =====
    // Core counts are device facts that both the tiling and the launch consume, not descriptor checks.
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
    info.totalUbSize = UB_MAX_SIZE;
    info.topK = topK;
    info.worldSize = ranks;
    info.epRankId = epRankId;
    info.listLen = 1;
    info.balanceToken = dims.balanceToken > 0 ? static_cast<uint32_t>(dims.balanceToken) : 0;
    info.swigluLimit = swigluLimit;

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
    coc.commNpuSplit = ranks;                    // unused on device
    coc.commDataSplit = 1;                       // unused on device
    coc.lenPerLoop = GMM_L1M * GMM_L1N / 2;      // unused on device

    // Compute MoeInitRoutingQuantV2 tiling
    optiling::MoeInitRoutingQuantV2TilingBase initRoutingTiler;
    int64_t inputXDtypeSize = sizeof(int16_t); // bf16/fp16
    int64_t scaleDim0 = 0;
    // The routing tiler sizes its queues from ubSize: 3510 reports 256KB gross minus the 8KB VF stack (248KB;
    // above it one-core-sort layouts hit 507015), while arch 2201 keeps the platform's 192KB.
#ifdef ZBAL_ASCEND_NPU_A3
    int64_t ubSize = 192 * 1024;
#else
    int64_t ubSize = 248 * 1024;
#endif
    int64_t expertCapacity = 0;
    int64_t expertNum = static_cast<int64_t>(totalExperts);
    int64_t activeNum = 0;
    int64_t dropPadMode = 0;
    int64_t expertTokensCountOrCumsumFlag = 2;
    bool expertTokensBeforeCapacityFlag = false;
    int64_t quantModeI64 = quantMode;
    // The route owns the moe routing quant mode; the caller-passed 0/1 keeps its meaning for int8 weights.
    const uint32_t w1DataType = static_cast<uint32_t>(weight1->dataType);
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
    initRoutingTiler.GetShapeAttrsInfo(M, K, topK, expertCapacity, expertNum, activeNum, dropPadMode,
                                       expertTokensCountOrCumsumFlag, expertTokensBeforeCapacityFlag, inputXDtypeSize,
                                       quantModeI64, scaleDim0);
    initRoutingTiler.DoOpTiling();
    initRoutingTiler.GetWorkspaceSize();
    initRoutingTiler.PostTiling();

    coc.moeInitRoutingQuantV2TilingData = initRoutingTiler.quantTilingData;
    coc.initRoutingQuantTilingKey = initRoutingTiler.GetTilingKey();
    // One line per distinct (shape, key) to name the moe variant actually dispatched.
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

    // --- workspace + H2D: sizing also fills moeWorkspaceOffset ---
    size_t requiredWorkspaceSize = CalcDispatchFFNCombineWorkspaceSize(tilingData, route);
    // zbal_tensor_info_t::shape is uint32 (64B-cacheline ABI), so a >4GiB workspace truncates there: callers
    // pass the true byte count alongside (0 = legacy callers, derive it from the shape).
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
    // Synchronous copy: a stream-ordered H2D is not guaranteed to land before the kernel reads the tiling.
        ret = underapi::DlCannApi::AclrtMemcpy(tilingDevBuf, sizeof(DispatchFFNCombineTilingData), &tilingData,
                                               sizeof(DispatchFFNCombineTilingData), ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != 0) {
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: H2D tiling memcpy failed, ret=" << ret << "\n");
            return ret;
        }
    }

    // ===== 3. Launch: marshal the arguments, then one dispatcher per route =====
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

    // Every route resolves to one 16-argument launch entry (12 buffers + execFlag/srcDataType/aicNum/stream).
    ZbalDfcFklLaunchFn launch = nullptr;
    switch (route.id) {
    case zbal::quant::RouteId::W4A8: {
#ifdef ZBAL_ASCEND_NPU_A5
        const FklLaunchers *fkl = GetFklLaunchers();
        const bool fp16 = srcDataType == ZBAL_DATA_TYPE_FP16;
        launch = scenarioMode == 1 ? (fp16 ? fkl->w4a8fp16Decode : fkl->w4a8bf16Decode)
                                   : (fp16 ? fkl->w4a8fp16 : fkl->w4a8bf16);
        ZBAL_VALIDATE_RETURN(launch != nullptr,
                             "DFC W4A8 dlsym failed for ZbalDfcFklLaunchFp4E2m1W4A8 variant, xDtype="
                                 << srcDataType << ", scenarioMode=" << scenarioMode << ", rank=" << epRankId, -1);
#else
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: W4A8 ships for A5 only, quantMode=" << quantMode);
        return -1;
#endif
        break;
    }
    case zbal::quant::RouteId::Mx: {
#ifdef ZBAL_ASCEND_NPU_A5
        const FklLaunchers *fkl = GetFklLaunchers();
        const bool xIsFp16 = srcDataType == ZBAL_DATA_TYPE_FP16;
        // The launch symbol encodes (weight flavor, x dtype, phase).
        if (scenarioMode == 1) {
            if (w1DataType == ZBAL_DATA_TYPE_FP8_E4M3) {
                launch = xIsFp16 ? fkl->e4m3fp16Decode : fkl->e4m3bf16Decode;
            } else {
                launch = xIsFp16 ? fkl->e5m2fp16Decode : fkl->e5m2bf16Decode;
            }
        } else {
            if (w1DataType == ZBAL_DATA_TYPE_FP8_E4M3) {
                launch = xIsFp16 ? fkl->e4m3fp16 : fkl->e4m3bf16;
            } else {
                launch = xIsFp16 ? fkl->e5m2fp16 : fkl->e5m2bf16;
            }
        }
        if (launch == nullptr) {
            ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: no FKL fp8 kernel available for this x dtype/mode "
                           "(libzbal_dfc_fp8.so missing/broken or predates these TUs), w1DataType="
                           << w1DataType << ", xDataType=" << srcDataType << ", scenarioMode=" << scenarioMode);
            return -1;
        }
#else
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: fp8 weights ship for A5 only (w1DataType=" << w1DataType << ")");
        return -1;
#endif
        break;
    }
    case zbal::quant::RouteId::Int8:
        // The x dtype picks the TU, the scenario picks prefill vs decode - never a runtime branch in the kernel.
        launch = SelectInt8Launch(srcDataType, scenarioMode);
        ZBAL_VALIDATE_RETURN(launch != nullptr,
                             "ZBALOpDispatchFFNCombine: unsupported x dataType " << srcDataType
                                 << " (w1DataType=" << w1DataType << "), only bfp16/fp16 x are supported", -1);
        break;
    }
    if (launch == nullptr) {
        // Unreachable: every case above either returned or proved launch non-null.
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: no launch entry, quantMode=" << quantMode
                                                                              << ", xDataType=" << srcDataType);
        return -1;
    }
    return launch(xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr, scale2Addr, probsAddr, outputAddr,
                  expertTokenNumsAddr, workspaceAddr, tilingDevAddr, epMetaAddr, execFlag, srcDataType, aicNum, stream);
}
