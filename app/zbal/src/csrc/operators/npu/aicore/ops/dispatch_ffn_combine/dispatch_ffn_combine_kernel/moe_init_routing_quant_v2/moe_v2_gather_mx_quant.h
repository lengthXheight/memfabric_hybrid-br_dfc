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
 * \file moe_v2_gather_mx_quant.h
 * \brief MXFP8 variant of MoeV2GatherDynamicQuant: same gather skeleton (rows driven
 * by the GM expandedRowIdx written by the multi-core sort + srcToDst stages), the
 * per-token int8 Compute is replaced by the quant:: MX pipeline (per-32-block e8m0).
 * Serves the non-full-load tiling keys 13000/13010 (e4m3) and 14000/14010 (e5m2) -
 * the full-load MX TU caps M*topK at sortLoopMaxElement, this path lifts that cap.
 * Row layout in expandedX matches the full-load MX TU exactly: [0, cols) fp8 payload,
 * e8m0 scale bytes at offset Ceil(cols,256)*256, row stride cols + 512.
 */
#ifndef MOE_V2_GATHER_MX_QUANT_H
#define MOE_V2_GATHER_MX_QUANT_H

#include "moe_v2_common.h"
#include "dispatch_ffn_combine_kernel/utils/quantize_functions.h"

namespace MoeInitRoutingQuantV2 {
// MX fp8 gather quantizer, A5-only like MoeV2FullLoadDynamicMxQuant: the
// quant:: MicroAPI pipeline only exists under __DAV_C310__ (A3 compiles this
// header to an empty namespace; the 13000/14000 tiling keys never occur there
// because fp8 weights are an A5-only flavor).
#ifdef __DAV_C310__
using namespace AscendC;
using namespace optiling;

template <typename T, typename FP8T>
class MoeV2GatherMxQuant
{
public:
    __aicore__ inline MoeV2GatherMxQuant(){};
    __aicore__ inline void Init(GM_ADDR inputX, GM_ADDR quantSmooth, GM_ADDR expandedRowIdx, GM_ADDR expandedX,
                                GM_ADDR workspace, const MoeInitRoutingQuantV2TilingData *tilingData, TPipe *tPipe);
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
    GlobalTensor<int32_t> expandedRowIdxGm;

    const InnerMoeV2GatherOutComputeTilingData *gatherOutTilingData;

    int64_t needCoreNum;
    int64_t blockIdx;
    int64_t cols;
    int64_t cols_scale_;
    int64_t k;
    int64_t dropPadMode;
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
__aicore__ inline void MoeV2GatherMxQuant<T, FP8T>::CopyInExpandedRowIdx(int64_t progress)
{
    int64_t indicesOffset = progress * this->perLoopRows;
    LocalTensor<int32_t> indicesLocal = expandRowIdxInQueue.AllocTensor<int32_t>();
    DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(this->currentLoopRows * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> dataCopyPadParams{false, 0, 0, 0};
    DataCopyPad(indicesLocal, expandedRowIdxGm[indicesOffset], dataCopyParams, dataCopyPadParams);
    expandRowIdxInQueue.EnQue<int32_t>(indicesLocal);
}

// Per-token MX quantization: quant:: MaxExp -> Scale -> Fp8Data on one staged row.
// Mirrors MoeV2FullLoadDynamicMxQuant::Compute; the raw row lands at [colsAlign]
// inside the x buffer (head room is the f32 scratch the smooth fold would use -
// dfc runs smoothType==0, so a non-zero smooth traps here instead of misreading).
template <typename T, typename FP8T>
__aicore__ inline void MoeV2GatherMxQuant<T, FP8T>::Compute()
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
__aicore__ inline void MoeV2GatherMxQuant<T, FP8T>::CopyOutXQuant1H(int64_t progress)
{
    LocalTensor<int32_t> indicesLocal = expandRowIdxInQueue.DeQue<int32_t>();

    int64_t initialRow = this->gatherOutTilingData->perCoreRows * this->blockIdx + this->perLoopRows * progress;
    int64_t curLoopRow = 0;
    int64_t currentLoopStartRow = initialRow / this->k;
    int64_t currentLoopLastRow = (initialRow + this->currentLoopRows - 1) / this->k;
    DataCopyExtParams copyInParams{1, static_cast<uint32_t>(this->cols * sizeof(T)), 0, 0, 0};
    // payload + e8m0 tail in one copy; tail starts at the 256B-aligned scaleUBOffset_.
    uint32_t scaleTailBytes = (this->mxScaleNum_ + 31U) / 32U * 32U;
    uint32_t rowOutBytes = this->scaleUBOffset_ + scaleTailBytes;
    DataCopyExtParams copyOutParams{1, rowOutBytes, 0, 0, 0};

    for (int64_t row = currentLoopStartRow; row <= currentLoopLastRow; row++) {
        LocalTensor<T> inLocal = inputXInQueue.AllocTensor<T>();
        DataCopyPad(inLocal[perLoopColsAlign], inputXGm[row * this->cols], copyInParams, {false, 0, 0, 0});
        inputXInQueue.EnQue<T>(inLocal);

        Compute();

        LocalTensor<int8_t> outLocal = inputXOutQueue.DeQue<int8_t>();
        while (curLoopRow < this->currentLoopRows && initialRow / this->k == row) {
            int32_t outIndex = indicesLocal.GetValue(curLoopRow);
            curLoopRow++;
            initialRow++;
            if (outIndex == -1 || (this->dropPadMode == DROPLESS_MODE && outIndex >= this->activateRows)) {
                continue;
            }
            DataCopyPad(expandedXGm[outIndex * cols_scale_], outLocal, copyOutParams);
        }
        inputXInQueue.FreeTensor(inLocal);
        inputXOutQueue.FreeTensor(outLocal);
    }
    expandRowIdxInQueue.FreeTensor(indicesLocal);
}

template <typename T, typename FP8T>
__aicore__ inline void MoeV2GatherMxQuant<T, FP8T>::Init(GM_ADDR inputX, GM_ADDR quantSmooth, GM_ADDR expandedRowIdx,
                                                         GM_ADDR expandedX, GM_ADDR workspace,
                                                         const MoeInitRoutingQuantV2TilingData *tilingData,
                                                         TPipe *tPipe)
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
    this->dropPadMode = tilingData->dropPadMode;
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
    expandedRowIdxGm.SetGlobalBuffer(
        (__gm__ int32_t *)expandedRowIdx + this->blockIdx * this->gatherOutTilingData->perCoreRows,
        Align(this->coreRows, sizeof(int32_t)));
    (void)quantSmooth;

    // Buffer sizing: every queue ahead of inputXOutQueue must be a multiple of
    // 256B. The e8m0 tail lives at outLocal[scaleUBOffset_] and quant::ComputeScale
    // packs it with PACK_B16, whose destination must be 256B-aligned (v58 lesson);
    // the full-load MX TU gets that for free because its sort queues are 512B
    // multiples - here the tiling-driven perLoopRows sizes only guarantee 32B, so
    // round each allocation up (over-allocating a queue is harmless).
    auto align256 = [](int64_t x) { return (x + 255) / 256 * 256; };
    pipe->InitBuffer(expandRowIdxInQueue, BUFFER_NUM, align256(2 * AlignBytes(this->perLoopRows, sizeof(int32_t))));
    pipe->InitBuffer(inputXInQueue, BUFFER_NUM, align256(2 * AlignBytes(this->cols, sizeof(T))));
    // calc buffer carves maxExp (mxScaleNum uint16) + halfScale (cols uint16); cols*4B covers both.
    pipe->InitBuffer(calcQueue, 1, align256(AlignBytes(this->cols, sizeof(float))));
    // row out buffer: fp8 payload + 256B-aligned e8m0 tail, stride cols+512 covers it (as int8 row).
    pipe->InitBuffer(inputXOutQueue, 1, AlignBytes(this->cols_scale_, sizeof(int8_t)));
}

template <typename T, typename FP8T>
__aicore__ inline void MoeV2GatherMxQuant<T, FP8T>::Process()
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
}  // namespace MoeInitRoutingQuantV2
#endif  // MOE_V2_GATHER_MX_QUANT_H
