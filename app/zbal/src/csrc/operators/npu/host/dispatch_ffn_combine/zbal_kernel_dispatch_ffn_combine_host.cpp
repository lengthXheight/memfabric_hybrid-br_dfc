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

#include <cstring>
#include <string>
#include <acl/acl_rt.h>
#include "dl_cann_api.h"
#include "zbal_def.h"
#include "zbal_kernel_dispatch_ffn_combine_tiling.h"
#include "../../aicore/ops/dispatch_ffn_combine/dispatch_ffn_combine_kernel/moe_init_routing_quant_v2/moe_init_routing_quant_v2_tiling.h"
#include "zbal_comm_host_device_struct.h"

// Forward declaration of the launch function compiled by tikcpp (in device/zbal_kernel_dispatch_ffn_combine.cpp)
int32_t ZBALOpDispatchFFNCombineLaunch(uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr,
                                       uint8_t *scale1Addr, uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr,
                                       uint8_t *expertTokenNumsAddr, uint8_t *workspaceAddr, uint8_t *tilingDevAddr,
                                       uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
                                       uint32_t aicNum, aclrtStream stream);

using namespace ZbalCam;
using namespace zbal;

namespace {

constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16 * 1024 * 1024;
constexpr uint32_t GM_ALIGN_SIZE = 512;
constexpr uint32_t TOKEN_DTYPE_BYTE_SIZE = 2;
constexpr uint32_t FLAGSTRIDE = 16;
constexpr float MB_SIZE = 1024.0 * 1024.0;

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

    size_t expandedRowIdxSize = CeilUpTiling(static_cast<size_t>(AlignUp(M, 256)) * topK * sizeof(int32_t), GM_ALIGN_SIZE);
    // Token counts go to the zbal exchange window (DFC_STATE_TOKEN_COUNTS_OFFSET),
    // not to the COC workspace.  Removed moeExpertTokenCountSize.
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
    size_t sumBeforeRankSize = CeilUpTiling(static_cast<size_t>(EP) * sizeof(int32_t) * FLAGSTRIDE, GM_ALIGN_SIZE);
    size_t softFlagBaseSize = CeilUpTiling(static_cast<size_t>(EP + 1) * sizeof(int32_t) * FLAGSTRIDE, GM_ALIGN_SIZE);
    // Moe local workspace: quantized tokens + per-token dynamic quant scales
    // (replaces old exchange-window offsets for dispatch side, follows fused_deep_moe EXEC_FLAG_DEEP_FUSE).
    size_t moeExpandedXSize = CeilUpTiling(static_cast<size_t>(maxOutputSize) * (K + 512), GM_ALIGN_SIZE);
    size_t moePerTokenScaleSizeW = CeilUpTiling(static_cast<size_t>(maxOutputSize) * sizeof(float), GM_ALIGN_SIZE);
    // Combine local workspace: dequantized output (replaces offsetD in exchange window).
    size_t ptrCombineOutputSize = CeilUpTiling(static_cast<size_t>(maxOutputSize) * K * sizeof(int16_t), GM_ALIGN_SIZE);
    size_t cocWorkspace = expandedRowIdxSize + cumsumMMSize +
                          tokenPerExpertSize + perTokenScale1Size + perTokenScale2Size + ptrCSize + ptrC2Size +
                          ptrASize + ptrPermutedTokenSize + sumBeforeRankSize + softFlagBaseSize +
                          moeExpandedXSize + moePerTokenScaleSizeW + ptrCombineOutputSize;

    // initRouting workspace: sort + scatter + flags + reserved
    size_t initRoutingWorkspace =
        static_cast<size_t>(M) * topK * sizeof(float) * 2 * 3 + static_cast<size_t>(M) * topK * sizeof(int32_t) * 2 +
        info.aivNum * 2 * sizeof(int32_t) + 16 * 1024 * 1024;

    // MOE scratch must NOT overlap with the coc region because the migrated zbal
    // version places moe output buffers (ptrMoeExpandedX / ptrMoePerTokenScale /
    // ptrCombineOutput) inside the coc workspace.  In the original HCCL version
    // these outputs lived in the HCCL exchange window, so max(coc, initRouting)
    // was safe.  Here we allocate initRouting scratch immediately after coc.
    size_t usrSize = cocWorkspace + initRoutingWorkspace;

    // MOE scratch is allocated at the end of the coc workspace so it does not
    // overwrite the moe output buffers held in the coc region.
    tilingData.dispatchFFNCombineInfo.moeWorkspaceOffset = static_cast<uint32_t>(cocWorkspace);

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
                                 bool needTilingCopy)
{
    (void)groupName;
    (void)flags;

    uint32_t aicNum = 0;
    auto ret = underapi::DlCannApi::AclrtGetAICCountInCurrentThread(&aicNum);
    if (ret != 0 || aicNum == 0) {
        ZBAL_LOG_ERROR("ZBALOpDispatchFFNCombine: failed to get AIC core count (ret=" << ret
                                                                                        << "), defaulting to 24\n");
        aicNum = 24;
    }
    uint32_t aivNum = 0;
    underapi::DlCannApi::AclrtGetAIVCountInCurrentThread(&aivNum);
    if (aivNum == 0) {
        aivNum = 48;
    }

    DispatchFFNCombineTilingData tilingData;
    (void)memset(&tilingData, 0, sizeof(tilingData));

    uint32_t epRankSize = static_cast<uint32_t>(epGroupInfo.groupSize);
    uint32_t epRankId = static_cast<uint32_t>(epGroupInfo.myGroupRank);
    uint32_t M = static_cast<uint32_t>(x->shape[0]);
    uint32_t K = static_cast<uint32_t>(x->shape[1]);
    uint32_t N = static_cast<uint32_t>(weight1->shape[2]);
    uint32_t expertPerRank = static_cast<uint32_t>(weight1->shape[0]);
    uint32_t topK = static_cast<uint32_t>(expertIds->shape[1]);
    uint32_t maxOutputSizeU = static_cast<uint32_t>(maxOutputSize);

    auto &info = tilingData.dispatchFFNCombineInfo;
    info.M = M;
    info.K = K;
    info.N = N;
    info.expertPerRank = expertPerRank;
    info.maxOutputSize = maxOutputSizeU;
    info.isTransposeB = isTransposeB ? 1U : 0U;
    info.isWeightNz = isWeightNz ? 1U : 0U;
    info.aivNum = aivNum;
    info.totalUbSize = 192 * 1024;  // A3 (910C) UB size
    info.topK = topK;
    info.worldSize = epRankSize;
    info.epRankId = epRankId;
    info.listLen = 1;

    auto &coc = tilingData.cocTiling;
    coc.m0 = GMM_L1M;
    coc.k0 = GMM_L1K;
    coc.n0 = GMM_L1N;
    coc.swizzleDirect = GMM_SWIZZLE_DIRECTION;
    coc.swizzleOffset = GMM_SWIZZLE_OFFSET;
    coc.ubMoveNum = 16 * 1024;
    coc.pValue = 1;
    coc.commNpuSplit = epRankSize;
    coc.commDataSplit = 1;
    coc.lenPerLoop = GMM_L1M * GMM_L1N / 2;

    // Compute MoeInitRoutingQuantV2 tiling
    optiling::MoeInitRoutingQuantV2TilingBase initRoutingTiler;
    int64_t inputXDtypeSize = sizeof(int16_t); // bf16/fp16
    int64_t scaleDim0 = 0;
    int64_t ubSize = 196352;
    int64_t expertCapacity = 0;
    int64_t expertNum = static_cast<int64_t>(expertPerRank) * epRankSize;
    int64_t activeNum = 0;
    int64_t dropPadMode = 0;
    int64_t expertTokensCountOrCumsumFlag = 2;
    bool expertTokensBeforeCapacityFlag = false;
    int64_t quantModeI64 = quantMode;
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

    // Check workspace size.  This also fills moeWorkspaceOffset into tilingData.
    size_t requiredWorkspaceSize = CalcDispatchFFNCombineWorkspaceSize(tilingData);
    size_t actualWorkspaceSize = static_cast<size_t>(workspace->shape[0]);
    if (actualWorkspaceSize < requiredWorkspaceSize) {
        ZBAL_LOG_ERROR("[ZBAL] ERROR: Workspace size is too SMALL!\n");
        ZBAL_LOG_ERROR("  Required: " << requiredWorkspaceSize << " bytes (" << requiredWorkspaceSize / MB_SIZE
                                      << " MB)\n");
        ZBAL_LOG_ERROR("  Actual: " << actualWorkspaceSize << " bytes (" << actualWorkspaceSize / MB_SIZE << " MB)\n");
        return -1;
    }

    if (needTilingCopy) {
        ret = underapi::DlCannApi::AclrtMemcpyAsync(tilingDevBuf, sizeof(DispatchFFNCombineTilingData), &tilingData,
                                                    sizeof(DispatchFFNCombineTilingData), ACL_MEMCPY_HOST_TO_DEVICE,
                                                    stream);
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

    return ZBALOpDispatchFFNCombineLaunch(xAddr, weight1Addr, weight2Addr, expertIdAddr, scale1Addr, scale2Addr,
                                          probsAddr, outputAddr, expertTokenNumsAddr, workspaceAddr, tilingDevAddr,
                                          epMetaAddr, execFlag, srcDataType, aicNum, stream);
}
