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
#ifndef ZBAL_NPU_COMMUNICATOR_BASE_H
#define ZBAL_NPU_COMMUNICATOR_BASE_H

#include "zbal_communicator.h"
#include "zbal_comm_op_tiling.h"

namespace zbal {
namespace operators {

class NpuCommunicatorBase : public Communicator {
public:
    NpuCommunicatorBase(const CommGroupOptions &options, bool isWorldGroup, const CommunicatorPtr &worldGroup);
    ~NpuCommunicatorBase() override
    {
        UnInitialize();
    }

    ZResult Initialize() noexcept override;

    void UnInitialize() noexcept override;

    void ConstructCommGroupInfo(const CommGroupOptions &opt) noexcept override;

    ZResult AssignGatherGroupId(AutoReleaseGroupId &id) noexcept override;

    void DumpProfilingTrace() noexcept override;

    void SignalDumpTrace() noexcept override;

    int32_t Gather(const void *sendBuff, void *recvBuff, uint64_t data_count, zbal_datatype_t dataType, uint16_t root,
                   aclrtStream stream) noexcept override;

    int32_t Barrier(aclrtStream stream) noexcept override;

    int32_t DispatchNormalNotify(const zbal_tensor_info_t *sendTokensPerExpert, int64_t sendCount, int64_t topKNum,
                                 const zbal_tensor_info_t *recvBuff, const zbal_tensor_info_t *totalRecvTokens,
                                 const zbal_tensor_info_t *recvTokensPerExpert,
                                 const zbal_tensor_info_t *pushTargetOffset, const zbal_tensor_info_t *balanceMatrix,
                                 aclrtStream stream, int64_t flags) noexcept override;

    int32_t DispatchNormalLayout(const zbal_tensor_info_t *topkIndex, int64_t tokens, int64_t expertNum,
                                 int64_t topkNum, const zbal_tensor_info_t *tokensPerRank,
                                 const zbal_tensor_info_t *tokensPerExpert, const zbal_tensor_info_t *sendTokensIndex,
                                 const zbal_tensor_info_t *notifySendData, aclrtStream stream,
                                 int64_t flags) noexcept override;

    int32_t DispatchNormal(const zbal_tensor_info_t *srcTokens, const zbal_tensor_info_t *topkIndex,
                           const zbal_tensor_info_t *sendTokensIndex, const zbal_tensor_info_t *pushTargetOffset,
                           const zbal_tensor_info_t *balanceMatrix, int64_t expertNum, zbal_quant_mode_t quantMode,
                           const zbal_tensor_info_t *destTokens, const zbal_tensor_info_t *destScale,
                           aclrtStream stream, int64_t flags) noexcept override;

    int32_t CombineNormal(const zbal_tensor_info_t *srcTokens, const zbal_tensor_info_t *putOffset,
                          const zbal_tensor_info_t *topKWeight, const zbal_tensor_info_t *topkIndex,
                          const zbal_tensor_info_t *sendTokensIndex, const zbal_tensor_info_t *balanceMatrix,
                          uint16_t expertNum, const zbal_tensor_info_t *destTokens, aclrtStream stream,
                          int64_t flags) noexcept override;

    int32_t DispatchLowLatency(const zbal_tensor_info_t *x, const zbal_tensor_info_t *expertIds, int64_t moeExpertNum,
                               int64_t sharedExpertNum, int64_t sharedExpertRankNum, int64_t quantMode,
                               int64_t globalBs, int64_t magicVal, int64_t expertTokenNumsType,
                               const zbal_tensor_info_t *expandXOut, const zbal_tensor_info_t *dynamicScalesOut,
                               const zbal_tensor_info_t *expandIdxOut, const zbal_tensor_info_t *expertTokenNumsOut,
                               const zbal_tensor_info_t *epRecvCountsOut, const zbal_tensor_info_t *putOffset,
                               const zbal_tensor_info_t *putOffsetStatus, aclrtStream stream,
                               int64_t flags) noexcept override;

    int32_t CombineLowLatency(const zbal_tensor_info_t *expandX, const zbal_tensor_info_t *expertIds,
                              const zbal_tensor_info_t *expertIdx, const zbal_tensor_info_t *epSendCounts,
                              const zbal_tensor_info_t *expertScales, const zbal_tensor_info_t *xOut,
                              int64_t moeExpertNum, aclrtStream stream, int64_t flags) noexcept override;

#if defined(ZBAL_ASCEND_NPU_A3) && defined(ZBAL_FUSED_DEEP_MOE_ENABLED)
    int32_t FusedDeepMoe(const zbal_tensor_info_t *x, const zbal_tensor_info_t *expertIds,
                         const zbal_tensor_info_t *gmm1Weight, const zbal_tensor_info_t *gmm1Scale,
                         const zbal_tensor_info_t *gmm2Weight, const zbal_tensor_info_t *gmm2Scale,
                         const zbal_tensor_info_t *expertScales, const zbal_tensor_info_t *expertSmoothScales,
                         const zbal_tensor_info_t *shareGmm1Weight, const zbal_tensor_info_t *shareGmm1Scale,
                         const zbal_tensor_info_t *shareGmm2Weight, const zbal_tensor_info_t *shareGmm2Scale,
                         const zbal_tensor_info_t *shareSmoothScales, const zbal_tensor_info_t *xActiveMask,
                         const zbal_tensor_info_t *output, const zbal_tensor_info_t *shareOutput,
                         const zbal_tensor_info_t *expertTokenNums, const zbal_tensor_info_t *workspace,
                         int64_t moeExpertNum, int64_t quantMode, int64_t globalBs, int64_t gmm1HLen,
                         int64_t shareGmm1HLen, bool isTensorList, aclrtStream stream, int64_t flags) noexcept;
#endif

#if defined(ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED)
    int32_t DispatchFFNCombine(const zbal_tensor_info_t *x, const zbal_tensor_info_t *weight1,
                               const zbal_tensor_info_t *weight2, const zbal_tensor_info_t *expertIds,
                               const zbal_tensor_info_t *scale1, const zbal_tensor_info_t *scale2,
                               const zbal_tensor_info_t *probs, const zbal_tensor_info_t *output,
                               const zbal_tensor_info_t *expertTokenNums, const zbal_tensor_info_t *workspace,
                               int64_t maxOutputSize, int64_t numExperts, int64_t quantMode, bool isTransposeB,
                               bool isWeightNz, aclrtStream stream, int64_t flags) noexcept;
#endif // ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED

protected:
    struct GatherParams {
        const void *sendBuff;
        void *recvBuff;
        uint64_t dataCount;
        zbal_datatype_t dataType;
        uint16_t root;
        aclrtStream stream;
    };

    virtual int32_t GatherImpl(const GatherParams &params) noexcept;

    ZResult SetupProfMemory();
    void DestroyProfMemory();

protected:
    void *kernelMetaH2DArea_ = nullptr;
    void *kernelMetaH2DAreaDevice_ = nullptr;
    void *perfHostMemory_ = nullptr;
    uint32_t maxAivCores_ = 0;
    static uint64_t opRunTimes_;

    /*
     * Generic store for per-operator device-side state (e.g. tiling buffers)
     * whose lifetime equals this Communicator.
     *
     * Each operator defines its own state struct inheriting OpStateBase,
     * and retrieves it via opTilings_.GetOrCreate<T>("key").
     * See zbal_comm_op_state.h for rationale and usage.
     */
    OpTilingStore opTilings_;
};

} // namespace operators
} // namespace zbal

#endif // ZBAL_NPU_COMMUNICATOR_BASE_H
