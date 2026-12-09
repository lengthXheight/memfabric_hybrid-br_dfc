/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * ZBAL is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/*!
 * \file moe_gather_dynamic_mx_quant.h
 * \brief Dynamic MXFP8 gather stage, tilingKeys 13000/13010 (e4m3) and 14000/14010 (e5m2): split inter-rank output,
 *        dense fp8 rows (stride cols) in expandedX and per-32-element e8m0 rows (stride Align32(ceil(cols/32))) in
 *        expandedScale; the UB row still packs payload + tail at Ceil(cols,256)*256.
 * \note A5 only: quant:: MicroAPI exists under __DAV_C310__, so the class compiles out on A3, which never routes
 *       13000/14000. smoothType must be SMOOTH_NONE (the kernel traps otherwise). Rows whose expandedRowIdx is -1
 *       or at/after activateRows are skipped.
 */
#ifndef MOE_GATHER_DYNAMIC_MX_QUANT_H
#define MOE_GATHER_DYNAMIC_MX_QUANT_H

#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/shared/moe_common.h"
#include "dispatch_ffn_combine_kernel/utils/mx/quantize_functions.h"

namespace MoeInitRoutingQuant {
// A5-only like MoeFullLoadDynamicMxQuant: quant:: MicroAPI only under __DAV_C310__; A3 sees an empty namespace.
#ifdef __DAV_C310__
using namespace AscendC;
using namespace optiling;

template <typename T, typename FP8T>
class MoeGatherDynamicMxQuant
{
public:
    __aicore__ inline MoeGatherDynamicMxQuant(){};
    __aicore__ inline void Init(GM_ADDR inputX, GM_ADDR quantSmooth, GM_ADDR expandedRowIdx, GM_ADDR expandedX,
                                GM_ADDR expandedScale, GM_ADDR workspace,
                                const MoeInitRoutingQuantTilingData *tilingData, TPipe *tPipe, GM_ADDR sharedA,
                                GM_ADDR sharedScale, bool sharedExpert);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInExpandedRowIdx(int64_t progress);
    __aicore__ inline void CopyOutXQuant1H(int64_t progress);
    __aicore__ inline void Compute();

private:
    TPipe *pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputXInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> expandRowIdxInQueue;
    TQue<QuePosition::VECOUT, 1> calcQueue;
    TQue<QuePosition::VECOUT, 1> inputXOutQueue;

    GlobalTensor<T> inputXGm;
    GlobalTensor<int8_t> expandedXGm;
    GlobalTensor<int8_t> expandedScaleGm_;
    GlobalTensor<int8_t> sharedAGm;
    GlobalTensor<int8_t> sharedScaleGm;
    GlobalTensor<int32_t> expandedRowIdxGm;
    bool mirrorShared = false;

    const InnerMoeGatherOutComputeTilingData *gatherOutTilingData;

    int64_t needCoreNum;
    int64_t blockIdx;
    int64_t cols;
    int64_t cols_scale_;
    int64_t k;
    int64_t smoothType;
    int64_t activateRows;
    int64_t currentLoopRows;
    int64_t coreRows;
    int64_t perLoopRows;
    int64_t lastLoopRows;
    int64_t rowLoops;
    int64_t perLoopColsAlign;
    uint32_t mxScaleNum_;         // cols/32 e8m0 scales per row
    uint32_t scaleUBOffset_;      // 256B-aligned byte offset of the e8m0 tail in the row buffer
    uint32_t halfScaleOffsetElems_; // float-element offset of halfScale inside calcQueue
};

template <typename T, typename FP8T>
__aicore__ inline void MoeGatherDynamicMxQuant<T, FP8T>::CopyInExpandedRowIdx(int64_t progress)
{
    int64_t indicesOffset = progress * this->perLoopRows;
    LocalTensor<int32_t> indicesLocal = expandRowIdxInQueue.AllocTensor<int32_t>();
    DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(this->currentLoopRows * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> dataCopyPadParams{false, 0, 0, 0};
    DataCopyPad(indicesLocal, expandedRowIdxGm[indicesOffset], dataCopyParams, dataCopyPadParams);
    expandRowIdxInQueue.EnQue<int32_t>(indicesLocal);
}

// Per-token MX quant: MaxExp -> Scale -> Fp8Data; raw row at [colsAlign]; smoothType must be 0 (dfc) or trap.
template <typename T, typename FP8T>
__aicore__ inline void MoeGatherDynamicMxQuant<T, FP8T>::Compute()
{
    LocalTensor<T> xRaw = inputXInQueue.DeQue<T>();
    LocalTensor<float> tempLocal = calcQueue.AllocTensor<float>();
    LocalTensor<int8_t> outLocal = inputXOutQueue.AllocTensor<int8_t>();

    LocalTensor<T> srcTensor = xRaw;
    if constexpr (!IsSameType<T, float>::value) {
        srcTensor = xRaw[perLoopColsAlign];
    }
    if (this->smoothType != 0) {
        trap();
    }

    __ubuf__ T *srcAddr = (__ubuf__ T *)srcTensor.GetPhyAddr();
    __ubuf__ uint16_t *maxExpAddr = (__ubuf__ uint16_t *)tempLocal.GetPhyAddr();
    __ubuf__ uint16_t *halfScaleLocalAddr = (__ubuf__ uint16_t *)tempLocal[halfScaleOffsetElems_].GetPhyAddr();
    __ubuf__ int8_t *outLocalAddr = (__ubuf__ int8_t *)outLocal.GetPhyAddr();
    __ubuf__ uint16_t *mxScaleLocalAddr = (__ubuf__ uint16_t *)outLocal[scaleUBOffset_].GetPhyAddr();

    quant::ComputeMaxExp(srcAddr, maxExpAddr, this->cols);
    quant::ComputeScale<FP8T>(maxExpAddr, mxScaleLocalAddr, halfScaleLocalAddr, this->mxScaleNum_);
    quant::ComputeFp8Data<T, FP8T, AscendC::RoundMode::CAST_TRUNC, AscendC::RoundMode::CAST_RINT>(
        srcAddr, halfScaleLocalAddr, outLocalAddr, this->cols);

    calcQueue.FreeTensor(tempLocal);
    inputXOutQueue.EnQue(outLocal);
}

template <typename T, typename FP8T>
__aicore__ inline void MoeGatherDynamicMxQuant<T, FP8T>::CopyOutXQuant1H(int64_t progress)
{
    LocalTensor<int32_t> indicesLocal = expandRowIdxInQueue.DeQue<int32_t>();

    int64_t initialRow = this->gatherOutTilingData->perCoreRows * this->blockIdx + this->perLoopRows * progress;
    int64_t curLoopRow = 0;
    int64_t currentLoopStartRow = initialRow / this->k;
    int64_t currentLoopLastRow = (initialRow + this->currentLoopRows - 1) / this->k;
    DataCopyExtParams copyInParams{1, static_cast<uint32_t>(this->cols * sizeof(T)), 0, 0, 0};
    // Inter-rank source is split: dense fp8 payload rows (stride cols) + e8m0 rows (stride scaleTailBytes).
    uint32_t scaleTailBytes = (this->mxScaleNum_ + 31U) / 32U * 32U;
    DataCopyExtParams payloadParams{1, static_cast<uint32_t>(this->cols), 0, 0, 0};
    DataCopyExtParams scaleParams{1, scaleTailBytes, 0, 0, 0};

    for (int64_t row = currentLoopStartRow; row <= currentLoopLastRow; row++) {
        LocalTensor<T> inLocal = inputXInQueue.AllocTensor<T>();
        DataCopyPad(inLocal[perLoopColsAlign], inputXGm[row * this->cols], copyInParams, {false, 0, 0, 0});
        inputXInQueue.EnQue<T>(inLocal);

        Compute();

        LocalTensor<int8_t> outLocal = inputXOutQueue.DeQue<int8_t>();

        // Reuse this token's routed MX quant: mirror the fp8 row and its e8m0 tail into shared-A.
        // A token row may be gathered by several lanes; the rewrites are identical bytes, which is benign.
        if (mirrorShared) {
            DataCopyExtParams mirrorParams{1, static_cast<uint32_t>(this->cols), 0, 0, 0};
            DataCopyPad(sharedAGm[row * this->cols], outLocal, mirrorParams);
            // Scale rows are packed at the same Align32 stride the shared GMM1 e8m0 rows use.
            DataCopyExtParams mirrorScaleParams{1, scaleTailBytes, 0, 0, 0};
            DataCopyPad(sharedScaleGm[row * scaleTailBytes], outLocal[this->scaleUBOffset_], mirrorScaleParams);
        }

        while (curLoopRow < this->currentLoopRows && initialRow / this->k == row) {
            int32_t outIndex = indicesLocal.GetValue(curLoopRow);
            curLoopRow++;
            initialRow++;
            if (outIndex == -1 || outIndex >= this->activateRows) {
                continue;
            }
            DataCopyPad(expandedXGm[outIndex * this->cols], outLocal, payloadParams);
            DataCopyPad(expandedScaleGm_[outIndex * scaleTailBytes], outLocal[this->scaleUBOffset_], scaleParams);
        }
        inputXInQueue.FreeTensor(inLocal);
        inputXOutQueue.FreeTensor(outLocal);
    }
    expandRowIdxInQueue.FreeTensor(indicesLocal);
}

template <typename T, typename FP8T>
__aicore__ inline void
MoeGatherDynamicMxQuant<T, FP8T>::Init(GM_ADDR inputX, GM_ADDR quantSmooth, GM_ADDR expandedRowIdx, GM_ADDR expandedX,
                                       GM_ADDR expandedScale, GM_ADDR workspace,
                                       const MoeInitRoutingQuantTilingData *tilingData, TPipe *tPipe, GM_ADDR sharedA,
                                       GM_ADDR sharedScale, bool sharedExpert)
{
    (void)workspace;
    this->pipe = tPipe;
    this->blockIdx = get_block_idx() + get_subblockid() * get_block_num();
    this->gatherOutTilingData = &(tilingData->gatherOutComputeParamsOp);

    this->needCoreNum = this->gatherOutTilingData->needCoreNum;
    this->activateRows = this->gatherOutTilingData->activateRows;
    this->cols = tilingData->cols;
    this->cols_scale_ = this->cols + ALIGN_512;
    this->k = tilingData->k;
    this->smoothType = tilingData->smoothType;

    if (this->blockIdx == this->gatherOutTilingData->needCoreNum - 1) {
        this->coreRows = this->gatherOutTilingData->lastCoreRows;
        this->perLoopRows = this->gatherOutTilingData->lastCorePerLoopRows;
        this->lastLoopRows = this->gatherOutTilingData->lastCoreLastLoopRows;
        this->rowLoops = this->gatherOutTilingData->lastCoreLoops;
    } else {
        this->coreRows = this->gatherOutTilingData->perCoreRows;
        this->perLoopRows = this->gatherOutTilingData->perCorePerLoopRows;
        this->lastLoopRows = this->gatherOutTilingData->perCoreLastLoopRows;
        this->rowLoops = this->gatherOutTilingData->perCoreLoops;
    }
    this->perLoopColsAlign = Align(this->cols, sizeof(T));

    this->mxScaleNum_ = (static_cast<uint32_t>(this->cols) + 31U) / 32U;
    this->scaleUBOffset_ = (static_cast<uint32_t>(this->cols) + 255U) / 256U * 256U;
    this->halfScaleOffsetElems_ = (this->mxScaleNum_ + 31U) / 32U * 32U;

    inputXGm.SetGlobalBuffer((__gm__ T *)inputX);
    expandedXGm.SetGlobalBuffer((__gm__ int8_t *)expandedX);
    expandedScaleGm_.SetGlobalBuffer((__gm__ int8_t *)expandedScale);
    expandedRowIdxGm.SetGlobalBuffer(
        (__gm__ int32_t *)expandedRowIdx + this->blockIdx * this->gatherOutTilingData->perCoreRows,
        Align(this->coreRows, sizeof(int32_t)));
    (void)quantSmooth;

    // Queues feeding the output buffer need 256B multiples: e8m0 tail is PACK_B16-written and must end 256B-aligned.
    auto align256 = [](int64_t x) { return (x + 255) / 256 * 256; };
    pipe->InitBuffer(expandRowIdxInQueue, BUFFER_NUM, align256(2 * AlignBytes(this->perLoopRows, sizeof(int32_t))));
    pipe->InitBuffer(inputXInQueue, BUFFER_NUM, align256(2 * AlignBytes(this->cols, sizeof(T))));
    // calc buffer carves maxExp (mxScaleNum uint16) + halfScale (cols uint16); cols*4B covers both.
    pipe->InitBuffer(calcQueue, 1, align256(AlignBytes(this->cols, sizeof(float))));
    // row out buffer: fp8 payload + 256B-aligned e8m0 tail packed in UB (GM writes split); sized cols+512.
    pipe->InitBuffer(inputXOutQueue, 1, AlignBytes(this->cols_scale_, sizeof(int8_t)));

    // Shared-expert mirror: the shared GMM1 consumes the same MX quantization, so rows land in dense slabs.
    this->mirrorShared = sharedExpert && sharedA != nullptr && sharedScale != nullptr;
    if (this->mirrorShared) {
        sharedAGm.SetGlobalBuffer((__gm__ int8_t *)sharedA);
        sharedScaleGm.SetGlobalBuffer((__gm__ int8_t *)sharedScale);
    }
}

template <typename T, typename FP8T>
__aicore__ inline void MoeGatherDynamicMxQuant<T, FP8T>::Process()
{
    if (this->blockIdx < this->needCoreNum) {
        if (this->gatherOutTilingData->colLoops > 1) { // one row must fit in UB
            trap();
        }
        for (int64_t loop = 0; loop < this->rowLoops - 1; loop++) {
            this->currentLoopRows = this->perLoopRows;
            CopyInExpandedRowIdx(loop);
            CopyOutXQuant1H(loop);
        }
        this->currentLoopRows = this->lastLoopRows;
        CopyInExpandedRowIdx(this->rowLoops - 1);
        CopyOutXQuant1H(this->rowLoops - 1);
    }
}
#endif  // __DAV_C310__
}  // namespace MoeInitRoutingQuant
#endif  // MOE_GATHER_DYNAMIC_MX_QUANT_H
