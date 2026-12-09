/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/*!
 * \file moe_fullload_dynamic_mx_quant.h
 * \brief MXFP8 full-load route, tilingKey 23000 (e4m3) / 24000 (e5m2): dense fp8 rows in expandedX (stride cols)
 *        plus separate e8m0 scale rows in expandedScale (stride Align32(Ceil(cols,32))); the UB row keeps its
 *        scale tail at Ceil(cols,256)*256.
 * \note A5 only: quant:: MicroAPI exists under __DAV_C310__, so the class compiles out on A3, which never routes
 *       23000/24000. Reached only when IsFullLoad() is true.
 */
#ifndef MOE_FULL_LOAD_DYNAMIC_MX_QUANT_H
#define MOE_FULL_LOAD_DYNAMIC_MX_QUANT_H

#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/shared/moe_common.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/sort/moe_sort_base.h"
#include "dispatch_ffn_combine_kernel/utils/mx/quantize_functions.h"

namespace MoeInitRoutingQuant {
// A5-only: quant:: MicroAPI only under __DAV_C310__; the class compiles out on A3, which never routes 23000/24000.
#ifdef __DAV_C310__
using namespace AscendC;
using namespace optiling;

template <typename T, typename FP8T>
class MoeFullLoadDynamicMxQuant : public MoeSortBase
{
public:
    __aicore__ inline MoeFullLoadDynamicMxQuant(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR expertIdx, GM_ADDR expandedX, GM_ADDR expandedScale,
                                GM_ADDR expandedRowIdx, GM_ADDR expertTokensCountOrCumsum, GM_ADDR quantSmooth,
                                GM_ADDR dynamicQuantScale, GM_ADDR workspace,
                                const MoeInitRoutingQuantTilingData *tilingData, TPipe *tPipe, GM_ADDR sharedA,
                                GM_ADDR sharedScale, bool sharedExpert);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn();
    __aicore__ inline void SortCompute();
    __aicore__ inline void CopyOutIdx();
    __aicore__ inline void CopyOutEmpty();
    __aicore__ inline void CopyOutXQuant1H();
    __aicore__ inline void ComputeExpertTokenCountOrCumsum();
    __aicore__ inline void Compute(LocalTensor<float> &smoothLocal);

private:
    int64_t sortNum_;
    const InnerMoeGatherOutComputeTilingData *gatherOutTilingData_;
    int64_t blockIdx_;
    int64_t needCoreNum_;
    int64_t coreRows_;
    int64_t perCoreRows_;
    int64_t k_;
    int64_t n_;
    int64_t cols_;
    int64_t cols_scale_;
    int64_t activateRows_;
    int64_t expertNum;
    int64_t smoothType;
    int64_t colsAlign;
    uint32_t mxScaleNum_;   // cols/32 e8m0 scales per row
    uint32_t scaleUBOffset_; // byte offset of the scale area inside the row buffer
    uint32_t halfScaleOffsetElems_; // float-element offset of halfScale inside calcQueue

    TQue<QuePosition::VECIN, 1> xCopyInQueue_;
    TQue<QuePosition::VECOUT, 1> expandedRowIdxCopyOutQueue_;
    TQue<QuePosition::VECOUT, 1> expandedExpertIdxCopyOutQueue_;
    TQue<QuePosition::VECOUT, 1> expandDstToSrcRowQueue_;
    TQue<QuePosition::VECOUT, 1> expertTokensCopyOutQueue_;
    TQue<QuePosition::VECIN, 1> smoothInQueue;
    TQue<QuePosition::VECOUT, 1> calcQueue;
    TQue<QuePosition::VECOUT, 1> inputXOutQueue;

    GlobalTensor<T> xGm_;
    GlobalTensor<int32_t> expertIdxGm_;
    GlobalTensor<float> quantSmoothGm;

    GlobalTensor<int8_t> expandedXGm_;
    GlobalTensor<int8_t> expandedScaleGm_;
    GlobalTensor<int8_t> sharedAGm_;
    GlobalTensor<int8_t> sharedScaleGm_;
    bool mirrorShared_ = false;
    GlobalTensor<int32_t> expandedRowIdxGm_;
    GlobalTensor<int32_t> expandedExpertIdxGm_;
    GlobalTensor<int32_t> expertTokensCountOrCumsumGm;

    int64_t expertTokensCountOrCumsumFlag = 0;

    LocalTensor<uint32_t> expandDstToSrcRowLocal;
    LocalTensor<int32_t> expandedExpertIdxLocal;
};

// Sort/expert-count stages match the int8 sibling; bodies are copied with the class name swapped, not inherited.

template <typename T, typename FP8T>
__aicore__ inline void MoeFullLoadDynamicMxQuant<T, FP8T>::CopyIn()
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue.AllocTensor<int32_t>();
    DataCopyExtParams dataCopyParams{static_cast<uint16_t>(1),
                                     static_cast<uint32_t>(this->totalLength * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> dataCopyPadParams{false, 0, 0, 0};
    DataCopyPad(inLocal[0], expertIdxGm_, dataCopyParams, dataCopyPadParams);
    ArithProgression<int32_t>(inLocal[this->sortNum_], 0, 1, this->totalLength);
    sortDataCopyInQueue.EnQue(inLocal);
}

template <typename T, typename FP8T>
__aicore__ inline void MoeFullLoadDynamicMxQuant<T, FP8T>::SortCompute()
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue.DeQue<int32_t>();
    LocalTensor<int32_t> expertIdxLocal = inLocal[0];
    LocalTensor<float> expertIdxLocalFp32 = expertIdxLocal.ReinterpretCast<float>();
    Cast(expertIdxLocalFp32, expertIdxLocal, RoundMode::CAST_ROUND, this->totalLength);
    PipeBarrier<PIPE_V>();
    Muls(expertIdxLocalFp32, expertIdxLocalFp32, (float)-1, this->totalLength);
    PipeBarrier<PIPE_V>();
    int64_t duplicateNum = this->totalLength % ONE_REPEAT_SORT_NUM;
    if (duplicateNum > 0) {
        int duplicateIndex = this->totalLength - duplicateNum;
        uint64_t mask0 = UINT64_MAX;
        mask0 = mask0 << duplicateNum;
        mask0 = mask0 & (UINT64_MAX >> ONE_REPEAT_SORT_NUM);
        uint64_t mask[2] = {mask0, 0};
        Duplicate(expertIdxLocalFp32[duplicateIndex], MIN_FP32, mask, 1, DST_BLK_STRIDE, DST_REP_STRIDE);
        PipeBarrier<PIPE_V>();
    }
    LocalTensor<float> concatLocal;
    LocalTensor<float> tempTensor = tempBuffer.Get<float>(GetSortLen<float>(this->sortNum_));
    Concat(concatLocal, expertIdxLocalFp32, tempTensor, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint32_t> rowIdxLocal = inLocal[this->sortNum_].template ReinterpretCast<uint32_t>();
    LocalTensor<float> sortedLocal = sortedBuffer.Get<float>(GetSortLen<float>(this->sortNum_));
    Sort<float, true>(sortedLocal, concatLocal, rowIdxLocal, tempTensor, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    LocalTensor<float> expandedExpertIdxLocal = expandedExpertIdxCopyOutQueue_.AllocTensor<float>();
    expandDstToSrcRowLocal = expandDstToSrcRowQueue_.AllocTensor<uint32_t>();
    LocalTensor<float> expandDstToSrcRowLocalFp32 = expandDstToSrcRowLocal.ReinterpretCast<float>();
    Extract(expandedExpertIdxLocal, expandDstToSrcRowLocal, sortedLocal, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    Cast(expandDstToSrcRowLocalFp32, expandDstToSrcRowLocal.ReinterpretCast<int32_t>(), RoundMode::CAST_ROUND,
         this->totalLength);
    PipeBarrier<PIPE_V>();
    Muls(expandedExpertIdxLocal, expandedExpertIdxLocal, (float)-1, this->totalLength);
    PipeBarrier<PIPE_V>();
    LocalTensor<int32_t> expandedExpertIdxLocalInt32;
    expandedExpertIdxLocalInt32 = expandedExpertIdxLocal.ReinterpretCast<int32_t>();
    Cast(expandedExpertIdxLocalInt32, expandedExpertIdxLocal, RoundMode::CAST_ROUND, this->totalLength);
    PipeBarrier<PIPE_V>();
    expandedExpertIdxCopyOutQueue_.EnQue<int32_t>(expandedExpertIdxLocalInt32);

    LocalTensor<uint32_t> expandedRowIdx = expandedRowIdxCopyOutQueue_.AllocTensor<uint32_t>();
    LocalTensor<uint32_t> expandedRowIdxU32 = expandedRowIdx.ReinterpretCast<uint32_t>();
    Muls(expandDstToSrcRowLocalFp32, expandDstToSrcRowLocalFp32, (float)-1, this->totalLength);
    PipeBarrier<PIPE_V>();
    ArithProgression<int32_t>(inLocal[this->sortNum_], 0, 1, this->totalLength);
    PipeBarrier<PIPE_V>();
    if (duplicateNum > 0) {
        int duplicateIndex = this->totalLength - duplicateNum;
        uint64_t mask0 = UINT64_MAX;
        mask0 = mask0 << duplicateNum;
        mask0 = mask0 & (UINT64_MAX >> ONE_REPEAT_SORT_NUM);
        uint64_t mask[2] = {mask0, 0};
        Duplicate(expandDstToSrcRowLocalFp32[duplicateIndex], MIN_FP32, mask, 1, DST_BLK_STRIDE, DST_REP_STRIDE);
        PipeBarrier<PIPE_V>();
    }
    Concat(concatLocal, expandDstToSrcRowLocalFp32, tempTensor, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    Sort<float, true>(sortedLocal, concatLocal, rowIdxLocal, tempTensor, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    Extract(tempTensor, expandedRowIdxU32, sortedLocal, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    expandedRowIdxCopyOutQueue_.EnQue<uint32_t>(expandedRowIdx);
    sortDataCopyInQueue.FreeTensor(inLocal);
}

template <typename T, typename FP8T>
__aicore__ inline void MoeFullLoadDynamicMxQuant<T, FP8T>::CopyOutIdx()
{
    LocalTensor<int32_t> expandedRowIdx = expandedRowIdxCopyOutQueue_.DeQue<int32_t>();
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.blockLen = this->totalLength * sizeof(int32_t);
    DataCopyPad(expandedRowIdxGm_, expandedRowIdx, intriParams);
    expandedRowIdxCopyOutQueue_.EnQue(expandedRowIdx);
}

template <typename T, typename FP8T>
__aicore__ inline void MoeFullLoadDynamicMxQuant<T, FP8T>::CopyOutEmpty()
{
    expandedExpertIdxLocal = expandedExpertIdxCopyOutQueue_.DeQue<int32_t>();
}

template <typename T, typename FP8T>
__aicore__ inline void MoeFullLoadDynamicMxQuant<T, FP8T>::ComputeExpertTokenCountOrCumsum()
{
    expandedExpertIdxLocal = expandedExpertIdxCopyOutQueue_.DeQue<int32_t>();
    LocalTensor<int32_t> expertTokensCount = expertTokensCopyOutQueue_.AllocTensor<int32_t>();

    int64_t expertNumAlign = Align(this->expertNum, sizeof(int32_t));
    Duplicate(expertTokensCount, 0, expertNumAlign);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);

    int32_t lastExpertId = expandedExpertIdxLocal.GetValue(0);
    int64_t tokenCount = 0;
    for (int64_t i = 0; i < this->totalLength; i++) {
        int32_t curExpertId = expandedExpertIdxLocal.GetValue(i);
        tokenCount++;
        while (lastExpertId < curExpertId) {
            expertTokensCount.SetValue(lastExpertId, tokenCount - 1);
            if (this->expertTokensCountOrCumsumFlag == EXERPT_TOKENS_COUNT) {
                tokenCount = 1;
            }
            lastExpertId++;
        }
    }
    expertTokensCount.SetValue(lastExpertId, tokenCount);
    if (this->expertTokensCountOrCumsumFlag == EXERPT_TOKENS_CUMSUM) {
        lastExpertId++;
        while (lastExpertId < this->expertNum) {
            expertTokensCount.SetValue(lastExpertId, tokenCount);
            lastExpertId++;
        }
    }
    DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(this->expertNum * sizeof(int32_t)), 0,
                                 0, 0};
    if (this->expertTokensCountOrCumsumFlag > 0) {
        DataCopyPad(expertTokensCountOrCumsumGm, expertTokensCount, copyParams);
    }
    expertTokensCopyOutQueue_.FreeTensor(expertTokensCount);
}

template <typename T, typename FP8T>
__aicore__ inline void MoeFullLoadDynamicMxQuant<T, FP8T>::Compute(LocalTensor<float> &smoothLocal)
{
    // MX pipeline: per-32-block amax -> e8m0 scale + bf16 multipliers -> saturating fp8 cast; e8m0 at outLocal tail.
    LocalTensor<T> xRaw = xCopyInQueue_.DeQue<T>();
    LocalTensor<float> tempLocal = calcQueue.AllocTensor<float>();
    LocalTensor<int8_t> outLocal = inputXOutQueue.AllocTensor<int8_t>();

    LocalTensor<T> srcTensor = xRaw;
    if constexpr (!IsSameType<T, float>::value) {
        srcTensor = xRaw[colsAlign];
    }
    if (smoothType != 0) {
        // dfc uses smoothType==0; kept for interface parity: fold smooth into the raw row.
        LocalTensor<float> f32View = xRaw.template ReinterpretCast<float>();
        if constexpr (!IsSameType<T, float>::value) {
            Cast(f32View, srcTensor, RoundMode::CAST_NONE, this->cols_);
            PipeBarrier<PIPE_V>();
        }
        Mul(f32View, f32View, smoothLocal, this->cols_);
        PipeBarrier<PIPE_V>();
        Cast(srcTensor, f32View, RoundMode::CAST_NONE, this->cols_);
        PipeBarrier<PIPE_V>();
    }

    __ubuf__ T *srcAddr = (__ubuf__ T *)srcTensor.GetPhyAddr();
    __ubuf__ uint16_t *maxExpAddr = (__ubuf__ uint16_t *)tempLocal.GetPhyAddr();
    __ubuf__ uint16_t *halfScaleLocalAddr = (__ubuf__ uint16_t *)tempLocal[halfScaleOffsetElems_].GetPhyAddr();
    __ubuf__ int8_t *outLocalAddr = (__ubuf__ int8_t *)outLocal.GetPhyAddr();
    __ubuf__ uint16_t *mxScaleLocalAddr = (__ubuf__ uint16_t *)outLocal[scaleUBOffset_].GetPhyAddr();

    quant::ComputeMaxExp(srcAddr, maxExpAddr, this->cols_);
    quant::ComputeScale<FP8T>(maxExpAddr, mxScaleLocalAddr, halfScaleLocalAddr, mxScaleNum_);
    quant::ComputeFp8Data<T, FP8T, AscendC::RoundMode::CAST_TRUNC, AscendC::RoundMode::CAST_RINT>(
        srcAddr, halfScaleLocalAddr, outLocalAddr, this->cols_);

    calcQueue.FreeTensor(tempLocal);
    inputXOutQueue.EnQue(outLocal);
}

template <typename T, typename FP8T>
__aicore__ inline void MoeFullLoadDynamicMxQuant<T, FP8T>::CopyOutXQuant1H()
{
    expandDstToSrcRowQueue_.FreeTensor(expandDstToSrcRowLocal);
    expandedExpertIdxCopyOutQueue_.FreeTensor(expandedExpertIdxLocal);

    LocalTensor<int32_t> expandedRowIdx = expandedRowIdxCopyOutQueue_.DeQue<int32_t>();
    // expandedRowIdx is vector-written (Extract); the scalar GetValue must wait V->S or the scatter dest goes stale.
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    int64_t curRowsStart = this->blockIdx_ * this->perCoreRows_;
    int64_t curRowsEnd = curRowsStart + this->coreRows_ - 1;
    int64_t startXRow = curRowsStart / this->k_;
    int64_t endXRow = curRowsEnd / this->k_;

    DataCopyExtParams dataXCopyParams{1, static_cast<uint32_t>(this->cols_ * sizeof(T)), 0, 0, 0};
    DataCopyExtParams smoothCopyParams{1, static_cast<uint32_t>(this->cols_ * sizeof(float)), 0, 0, 0};
    // Split GM source: dense fp8 payload rows (stride cols) + separate e8m0 scale rows (stride scaleTailBytes).
    uint32_t scaleTailBytes = (mxScaleNum_ + 31U) / 32U * 32U; // Align32, self-contained arithmetic
    DataCopyExtParams payloadParams{1, static_cast<uint32_t>(this->cols_), 0, 0, 0};
    DataCopyExtParams scaleParams{1, scaleTailBytes, 0, 0, 0};

    LocalTensor<float> smoothLocal;
    if (smoothType == 1) {
        smoothLocal = smoothInQueue.AllocTensor<float>();
        DataCopyPad(smoothLocal, quantSmoothGm, smoothCopyParams, {false, 0, 0, 0});
        smoothInQueue.EnQue(smoothLocal);
        smoothLocal = smoothInQueue.DeQue<float>();
    }
    for (int64_t row = startXRow; row <= endXRow; row++) {
        LocalTensor<T> xLocal = xCopyInQueue_.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            DataCopyPad(xLocal, xGm_[row * this->cols_], dataXCopyParams, {false, 0, 0, 0});
        } else {
            DataCopyPad(xLocal[colsAlign], xGm_[row * this->cols_], dataXCopyParams, {false, 0, 0, 0});
        }

        xCopyInQueue_.EnQue<T>(xLocal);
        Compute(smoothLocal);

        LocalTensor<int8_t> outLocal = inputXOutQueue.DeQue<int8_t>();

        // Reuse this token's routed MX quant: mirror the fp8 row and its e8m0 tail into shared-A.
        if (mirrorShared_) {
            DataCopyExtParams mirrorParams{1, static_cast<uint32_t>(this->cols_), 0, 0, 0};
            DataCopyPad(sharedAGm_[row * this->cols_], outLocal, mirrorParams);
            // Scale rows are packed at the same Align32 stride the shared GMM1 e8m0 rows use.
            DataCopyExtParams mirrorScaleParams{1, scaleTailBytes, 0, 0, 0};
            DataCopyPad(sharedScaleGm_[row * scaleTailBytes], outLocal[this->scaleUBOffset_], mirrorScaleParams);
        }

        while (curRowsStart <= curRowsEnd && curRowsStart / this->k_ == row) {
            int32_t outIndex = expandedRowIdx.GetValue(curRowsStart);
            curRowsStart++;
            if (outIndex == -1 || outIndex >= this->activateRows_) {
                continue;
            }
            DataCopyPad(expandedXGm_[outIndex * this->cols_], outLocal, payloadParams);
            DataCopyPad(expandedScaleGm_[outIndex * scaleTailBytes], outLocal[this->scaleUBOffset_], scaleParams);
        }

        xCopyInQueue_.FreeTensor(xLocal);
        inputXOutQueue.FreeTensor(outLocal);
    }
    expandedRowIdxCopyOutQueue_.FreeTensor(expandedRowIdx);
}

template <typename T, typename FP8T>
__aicore__ inline void
MoeFullLoadDynamicMxQuant<T, FP8T>::Init(GM_ADDR x, GM_ADDR expertIdx, GM_ADDR expandedX, GM_ADDR expandedScale,
                                         GM_ADDR expandedRowIdx, GM_ADDR expertTokensCountOrCumsum, GM_ADDR quantSmooth,
                                         GM_ADDR dynamicQuantScale, GM_ADDR workspace,
                                         const MoeInitRoutingQuantTilingData *tilingData, TPipe *tPipe, GM_ADDR sharedA,
                                         GM_ADDR sharedScale, bool sharedExpert)
{
    // MX consumes the block scale in-row; dynamicQuantScale is unused, kept for signature parity with int8 siblings.
    (void)dynamicQuantScale;
    this->gatherOutTilingData_ = &(tilingData->gatherOutComputeParamsOp);
    this->blockIdx_ = get_block_idx() + get_subblockid() * get_block_num();
    this->k_ = tilingData->k;
    this->n_ = tilingData->n;
    this->cols_ = tilingData->cols;
    this->cols_scale_ = this->cols_ + ALIGN_512;
    this->needCoreNum_ = this->gatherOutTilingData_->needCoreNum;
    this->perCoreRows_ = this->gatherOutTilingData_->perCoreRows;
    this->activateRows_ = this->gatherOutTilingData_->activateRows;
    if (this->blockIdx_ == this->gatherOutTilingData_->needCoreNum - 1) {
        this->coreRows_ = this->gatherOutTilingData_->lastCoreRows;
    } else {
        this->coreRows_ = this->gatherOutTilingData_->perCoreRows;
    }
    this->expertNum = tilingData->expertNum;
    this->expertTokensCountOrCumsumFlag = tilingData->expertTokensCountOrCumsumFlag;

    this->tileLength = Align(tilingData->vbsComputeParamsOp.lastCorePerLoopElements, sizeof(int32_t));
    this->sortNum_ = Ceil(this->tileLength, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
    this->totalLength = tilingData->n * tilingData->k;
    this->smoothType = tilingData->smoothType;
    this->colsAlign = Align(this->cols_, sizeof(T));
    this->mxScaleNum_ = (static_cast<uint32_t>(this->cols_) + 31U) / 32U; // one e8m0 per 32 elements
    this->scaleUBOffset_ = (static_cast<uint32_t>(this->cols_) + 255U) / 256U * 256U;
    this->halfScaleOffsetElems_ = (this->mxScaleNum_ + 31U) / 32U * 32U; // float-element offset
    this->pipe = tPipe;

    xGm_.SetGlobalBuffer((__gm__ T *)x);
    expertIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expertIdx, this->tileLength);

    expandedXGm_.SetGlobalBuffer((__gm__ int8_t *)expandedX);
    expandedScaleGm_.SetGlobalBuffer((__gm__ int8_t *)expandedScale);
    expandedRowIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expandedRowIdx, this->tileLength);
    if (this->expertTokensCountOrCumsumFlag > 0) {
        expertTokensCountOrCumsumGm.SetGlobalBuffer((__gm__ int32_t *)expertTokensCountOrCumsum,
                                                    Align(this->expertNum, sizeof(int32_t)));
    }
    quantSmoothGm.SetGlobalBuffer((__gm__ float *)quantSmooth);

    int64_t kvFactor = 2;
    int64_t buffSize = this->sortNum_ * sizeof(int32_t);

    pipe->InitBuffer(expandedRowIdxCopyOutQueue_, bufferNum, buffSize);
    pipe->InitBuffer(expandedExpertIdxCopyOutQueue_, bufferNum, buffSize);
    pipe->InitBuffer(expertTokensCopyOutQueue_, bufferNum, AlignBytes(this->expertNum, sizeof(int32_t)));
    pipe->InitBuffer(expandDstToSrcRowQueue_, bufferNum, buffSize);
    pipe->InitBuffer(sortDataCopyInQueue, bufferNum, buffSize * kvFactor);
    pipe->InitBuffer(tempBuffer, buffSize * kvFactor);
    pipe->InitBuffer(sortedBuffer, buffSize * kvFactor);

    if constexpr (IsSameType<T, float>::value) {
        pipe->InitBuffer(xCopyInQueue_, 1, AlignBytes(this->cols_, sizeof(float)));
    } else {
        pipe->InitBuffer(xCopyInQueue_, 1, 2 * AlignBytes(this->cols_, sizeof(T)));
    }
    pipe->InitBuffer(smoothInQueue, 1, AlignBytes(this->cols_, sizeof(float)));
    // calc buffer carves maxExp (mxScaleNum uint16) + halfScale (cols uint16); cols*4B covers both.
    pipe->InitBuffer(calcQueue, 1, AlignBytes(this->cols_, sizeof(float)));
    // row out buffer: fp8 payload + 256B-aligned e8m0 tail, stride cols+512 covers it (as int8 row).
    pipe->InitBuffer(inputXOutQueue, 1, AlignBytes(this->cols_scale_, sizeof(int8_t)));

    // Shared-expert mirror: the shared GMM1 consumes the same MX quantization, so rows land in dense slabs.
    this->mirrorShared_ = sharedExpert && sharedA != nullptr && sharedScale != nullptr;
    if (this->mirrorShared_) {
        sharedAGm_.SetGlobalBuffer((__gm__ int8_t *)sharedA);
        sharedScaleGm_.SetGlobalBuffer((__gm__ int8_t *)sharedScale);
    }
}

template <typename T, typename FP8T>
__aicore__ inline void MoeFullLoadDynamicMxQuant<T, FP8T>::Process()
{
    if (this->blockIdx_ < this->needCoreNum_) {
        CopyIn();
        SortCompute();
        if (this->blockIdx_ == 0) {
            CopyOutIdx();
        }
        if (this->blockIdx_ == this->needCoreNum_ - 1 && this->expertTokensCountOrCumsumFlag > EXERPT_TOKENS_NONE) {
            ComputeExpertTokenCountOrCumsum();
        } else {
            CopyOutEmpty();
        }
        CopyOutXQuant1H();
    }
}
#endif  // __DAV_C310__
}  // namespace MoeInitRoutingQuant
#endif  // MOE_FULL_LOAD_DYNAMIC_MX_QUANT_H
