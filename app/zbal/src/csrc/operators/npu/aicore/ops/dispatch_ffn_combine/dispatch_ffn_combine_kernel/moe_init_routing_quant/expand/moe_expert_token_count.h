/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_expert_token_count.h
 * \brief Expert token count/cumsum stage of the routed (non-full-load) pipeline: writes expertTokensCountOrCumsum
 *        (and expertTokensBeforeCapacity when that flag is set); expandedRowIdx is left to the src-to-dst stage.
 * \note Runs only when expertTokensCountOrCumsumFlag != EXERPT_TOKENS_NONE; reached by every routed key
 *       (11000/11010 dynamic int8, 13000/13010 and 14000/14010 MX fp8).
 */
#ifndef INNER_MOE_EXPERT_TOKEN_COUNT_H
#define INNER_MOE_EXPERT_TOKEN_COUNT_H

#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/shared/moe_common.h"

namespace MoeInitRoutingQuant {
using namespace AscendC;
using namespace optiling;

class MoeExpertTokenCount
{
public:
    __aicore__ inline MoeExpertTokenCount(){};
    template <typename TilingData>
    __aicore__ inline void Init(GM_ADDR expertTokensCountOrCumsum, GM_ADDR expertTokensBeforeCapacity,
                                GM_ADDR workspace, const TilingData *tilingData, TPipe *tPipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress);
    __aicore__ inline void Compute(int64_t progress);
    __aicore__ inline void SyncAll();
    __aicore__ inline void InitLocal();
    __aicore__ inline void GetExpertTokenCount(int32_t curExpertId);
    __aicore__ inline void CopyOutTokenGm();
    __aicore__ inline void CopyOutExpertTokensCumsum(bool isTail);
    __aicore__ inline void CopyOutExpertTokensCount(bool isTail);
    __aicore__ inline void ReduceCountSlots();

private:
    TPipe *pipe;
    TQue<QuePosition::VECIN, 1> copyInQueue;
    TQue<QuePosition::VECIN, 1> expertTokenIdxCopyInQueue;
    TQue<QuePosition::VECOUT, 1> expertTokenIdxCopyOutQueue;

    GlobalTensor<int32_t> expertTokensCountOrCumsumGm;
    GlobalTensor<int32_t> expertTokensBeforeCapacityGm;
    GlobalTensor<int32_t> expandedExpertIdxGm;
    GlobalTensor<int32_t> countSlotsGm;

    LocalTensor<int32_t> expertTokenIdxOutLocal;

    const InnerMoeGatherOutComputeTilingData *srcToDstTilingData;

    int64_t coreNum;
    int64_t blockIdx;
    int64_t totalLength;
    int64_t currentLoopRows;
    int64_t coreRows;
    int64_t perLoopRows;
    int64_t lastLoopRows;
    int64_t expertNum;
    int64_t expertNumUbAlign;
    int64_t expertTokensCountOrCumsumFlag = 0;
    int64_t expertTokensBeforeCapacityFlag = 0;

    int64_t tokenCount = 0;
    int64_t expertIdx = 0;
    int32_t lastExpertId = -1;
    int32_t firstExpertId = -1;

    int32_t expertTokenValue = 0;

    // Slot mode replaces the count-window atomic add: its UB reads cannot be fenced, so TPipe reuse could race them.
    int64_t slotStride = 0;  // int32 words per core slot
    bool useCountSlots = false;
};

__aicore__ inline void MoeExpertTokenCount::InitLocal()
{
    if (this->useCountSlots) {
        // Zero the whole slot: the copies below only cover this core's ranges.
        LocalTensor<int32_t> zeroLocal = expertTokenIdxCopyInQueue.AllocTensor<int32_t>();
        Duplicate<int32_t>(zeroLocal, 0, this->expertNumUbAlign);
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        for (int64_t off = 0; off < this->slotStride; off += this->expertNumUbAlign) {
            int64_t len = Min(this->expertNumUbAlign, this->slotStride - off);
            DataCopyExtParams zeroParams{static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(int32_t)), 0, 0,
                                         0};
            DataCopyPad(countSlotsGm[this->blockIdx * this->slotStride + off], zeroLocal, zeroParams);
        }
        SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        expertTokenIdxCopyInQueue.FreeTensor(zeroLocal);
    }
    LocalTensor<int32_t> tokenIdxLocal = expertTokenIdxCopyOutQueue.AllocTensor<int32_t>();
    Duplicate<int32_t>(tokenIdxLocal, 0, this->expertNumUbAlign);
    expertTokenIdxCopyOutQueue.EnQue<int32_t>(tokenIdxLocal);
}

__aicore__ inline void MoeExpertTokenCount::CopyIn(int64_t progress)
{
    LocalTensor<int32_t> inLocal = copyInQueue.AllocTensor<int32_t>();
    DataCopy(inLocal, expandedExpertIdxGm[progress * perLoopRows], Align(currentLoopRows, sizeof(int32_t)));
    copyInQueue.EnQue<int32_t>(inLocal);
}

__aicore__ inline void MoeExpertTokenCount::GetExpertTokenCount(int32_t curExpertId)
{
    this->tokenCount++;
    if (this->lastExpertId < curExpertId) {
        this->expertTokenIdxOutLocal.SetValue(this->expertIdx, this->tokenCount - 1);
        this->tokenCount = 1;
        this->expertIdx += (curExpertId - this->lastExpertId);
        while (curExpertId - this->firstExpertId + 1 > this->expertNumUbAlign) {
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            CopyOutExpertTokensCumsum(false);
            CopyOutExpertTokensCount(false);
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
            Duplicate<int32_t>(this->expertTokenIdxOutLocal, 0, this->expertNumUbAlign);
            SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
            this->firstExpertId += this->expertNumUbAlign;
            this->expertIdx = curExpertId - this->firstExpertId;
        }
        this->lastExpertId = curExpertId;
    }
}

__aicore__ inline void MoeExpertTokenCount::Compute(int64_t progress)
{
    LocalTensor<int32_t> inLocal = copyInQueue.DeQue<int32_t>();
    SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
    if (this->lastExpertId == -1) {
        this->lastExpertId = inLocal.GetValue(0);
        this->firstExpertId = this->lastExpertId;
    }
    for (int64_t i = 0; i < currentLoopRows; i++) {
        int32_t expertId = inLocal.GetValue(i);
        GetExpertTokenCount(expertId);
    }
    this->expertTokenIdxOutLocal.SetValue(this->expertIdx, this->tokenCount);
    copyInQueue.FreeTensor(inLocal);
}

__aicore__ inline void MoeExpertTokenCount::CopyOutExpertTokensCumsum(bool isTail)
{
    if (expertTokensCountOrCumsumFlag != EXERPT_TOKENS_CUMSUM) {
        return;
    }
    int64_t copyLength = isTail ? this->lastExpertId - this->firstExpertId + 1 : this->expertNumUbAlign;
    int64_t end = this->expertNum - this->firstExpertId;
    for (int64_t i = 0; i < copyLength; i++) {
        this->expertTokenValue += this->expertTokenIdxOutLocal.GetValue(i);
        this->expertTokenIdxOutLocal.SetValue(i, this->expertTokenValue);
    }
    // If the remaining UB suffices, copy in place; else copy the data, then fill the rest with the last tokenValue.
    if (isTail && end <= this->expertNumUbAlign) {
        int64_t startAlign = Min(Align(copyLength, sizeof(int32_t)), end);
        for (int64_t i = copyLength; i < startAlign; i++) {
            this->expertTokenIdxOutLocal.SetValue(i, this->expertTokenValue);
        }
        if (startAlign < end) {
            Duplicate<int32_t>(this->expertTokenIdxOutLocal[startAlign], this->expertTokenValue, end - startAlign);
        }
        copyLength = end;
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    }
    DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(copyLength * sizeof(int32_t)), 0, 0,
                                 0};
    SetAtomicAdd<int32_t>();
    DataCopyPad(expertTokensCountOrCumsumGm[this->firstExpertId], this->expertTokenIdxOutLocal, copyParams);
    SetAtomicNone();
    // Drain before the caller resets this tensor, or the reset races the read.
    SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    if (isTail && end > this->expertNumUbAlign) {
        int64_t remainderLength = end - copyLength;
        SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        Duplicate<int32_t>(this->expertTokenIdxOutLocal, this->expertTokenValue, this->expertNumUbAlign);
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        int64_t loopTimes = remainderLength / this->expertNumUbAlign + 1;
        for (int64_t i = 0; i < loopTimes; i++) {
            copyLength = i == loopTimes - 1 ? remainderLength - this->expertNumUbAlign * i : this->expertNumUbAlign;
            DataCopyExtParams params{static_cast<uint16_t>(1), static_cast<uint32_t>(copyLength * sizeof(int32_t)), 0,
                                     0, 0};
            SetAtomicAdd<int32_t>();
            DataCopyPad(expertTokensCountOrCumsumGm[this->lastExpertId + 1 + this->expertNumUbAlign * i],
                        this->expertTokenIdxOutLocal, params);
            SetAtomicNone();
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
    }
}

__aicore__ inline void MoeExpertTokenCount::CopyOutExpertTokensCount(bool isTail)
{
    int64_t copyLength = isTail ? this->lastExpertId - this->firstExpertId + 1 : this->expertNumUbAlign;
    DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(copyLength * sizeof(int32_t)), 0, 0,
                                 0};
    if (this->useCountSlots) {
        // Plain copy to this core's own slot: unlike the atomic add it is fenced by MTE3_S, so no reset can race it.
        DataCopyPad(countSlotsGm[this->blockIdx * this->slotStride + this->firstExpertId],
                    this->expertTokenIdxOutLocal, copyParams);
        SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        return;
    }
    SetAtomicAdd<int32_t>();
    if (expertTokensBeforeCapacityFlag > EXERPT_TOKENS_NONE) {
        DataCopyPad(expertTokensBeforeCapacityGm[this->firstExpertId], this->expertTokenIdxOutLocal, copyParams);
    }
    if (expertTokensCountOrCumsumFlag == EXERPT_TOKENS_COUNT) {
        DataCopyPad(expertTokensCountOrCumsumGm[this->firstExpertId], this->expertTokenIdxOutLocal, copyParams);
    }
    SetAtomicNone();
    // The atomic copy reads UB asynchronously; without this drain TPipe reuse would leak stale data into the counts.
    SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
}

__aicore__ inline void MoeExpertTokenCount::CopyOutTokenGm()
{
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    CopyOutExpertTokensCumsum(true);
    CopyOutExpertTokensCount(true);
}

__aicore__ inline void MoeExpertTokenCount::SyncAll()
{
    if (coreNum == 1) {
        return;
    }
    AscendC::SyncAll();
}

__aicore__ inline void MoeExpertTokenCount::ReduceCountSlots()
{
    // One core, between two SyncAll barriers: slots finish after the first, and no UB reuse before the window write.
    LocalTensor<int32_t> accLocal = this->expertTokenIdxOutLocal;
    Duplicate<int32_t>(accLocal, 0, this->expertNumUbAlign);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    int64_t cores = this->srcToDstTilingData->needCoreNum;
    for (int64_t c = 0; c < cores; c++) {
        for (int64_t off = 0; off < this->slotStride; off += this->expertNumUbAlign) {
            int64_t len = Min(this->expertNumUbAlign, this->slotStride - off);
            LocalTensor<int32_t> slotLocal = expertTokenIdxCopyInQueue.AllocTensor<int32_t>();
            DataCopyExtParams inParams{static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(slotLocal, countSlotsGm[c * this->slotStride + off], inParams, {false, 0, 0, 0});
            expertTokenIdxCopyInQueue.EnQue<int32_t>(slotLocal);
            LocalTensor<int32_t> slotIn = expertTokenIdxCopyInQueue.DeQue<int32_t>();
            // DeQue alone does not make the copied words visible to scalar reads.
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            for (int64_t i = 0; i < len; i++) {
                accLocal.SetValue(off + i, accLocal.GetValue(off + i) + slotIn.GetValue(i));
            }
            expertTokenIdxCopyInQueue.FreeTensor(slotIn);
        }
    }
    DataCopyExtParams outParams{static_cast<uint16_t>(1), static_cast<uint32_t>(this->expertNum * sizeof(int32_t)), 0,
                                0, 0};
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    DataCopyPad(expertTokensCountOrCumsumGm, accLocal, outParams);
    SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
}

template <typename TilingData>
__aicore__ inline void MoeExpertTokenCount::Init(GM_ADDR expertTokensCountOrCumsum, GM_ADDR expertTokensBeforeCapacity,
                                                 GM_ADDR workspace, const TilingData *tilingData, TPipe *tPipe)
{
    int64_t blockNum = GetBlockNum();
    this->pipe = tPipe;
    // this->blockIdx = GetBlockIdx();
    this->blockIdx = get_block_idx() + get_subblockid() * get_block_num();
    this->coreNum = tilingData->coreNum;
    this->totalLength = tilingData->n * tilingData->k;
    this->srcToDstTilingData = &(tilingData->srcToDstComputeParamsOp);
    this->expertNum = tilingData->expertNum;
    this->expertTokensCountOrCumsumFlag = tilingData->expertTokensCountOrCumsumFlag;
    this->expertTokensBeforeCapacityFlag = tilingData->expertTokensBeforeCapacityFlag;

    if (this->blockIdx == this->srcToDstTilingData->needCoreNum - 1) {
        this->coreRows = this->srcToDstTilingData->lastCoreRows;
        this->perLoopRows = this->srcToDstTilingData->lastCorePerLoopRows;
        this->lastLoopRows = this->srcToDstTilingData->lastCoreLastLoopRows;
    } else {
        this->coreRows = this->srcToDstTilingData->perCoreRows;
        this->perLoopRows = this->srcToDstTilingData->perCorePerLoopRows;
        this->lastLoopRows = this->srcToDstTilingData->perCoreLastLoopRows;
    }

    if (this->expertTokensCountOrCumsumFlag > EXERPT_TOKENS_NONE) {
        expertTokensCountOrCumsumGm.SetGlobalBuffer((__gm__ int32_t *)expertTokensCountOrCumsum, this->expertNum);
    }
    if (this->expertTokensBeforeCapacityFlag == EXERPT_TOKENS_BEFORE_CAPACITY) {
        expertTokensBeforeCapacityGm.SetGlobalBuffer((__gm__ int32_t *)expertTokensBeforeCapacity, this->expertNum);
    }

    expandedExpertIdxGm.SetGlobalBuffer(
        (__gm__ int32_t *)workspace + this->blockIdx * this->srcToDstTilingData->perCoreRows,
        Align(this->coreRows, sizeof(int32_t)));

    this->expertNumUbAlign = Min(Align(this->expertNum, sizeof(int32_t)), MAX_EXPERT_NUM);
    // Slot mode sums the whole expert range in one accumulator, so it is off above MAX_EXPERT_NUM (capped out tensor).
    this->useCountSlots = (this->expertTokensCountOrCumsumFlag == EXERPT_TOKENS_COUNT &&
                           this->expertNum <= MAX_EXPERT_NUM);
    this->slotStride = Align(this->expertNum, 8);
    if (this->useCountSlots) {
        // Slots sit past the scatter scratch window (sort scratch released); the host workspace reserves room there.
        int64_t slotBase = Align(Align(this->totalLength, sizeof(int32_t)) * 2 + this->coreNum * 2, 8);
        countSlotsGm.SetGlobalBuffer((__gm__ int32_t *)workspace + slotBase,
                                     this->srcToDstTilingData->needCoreNum * this->slotStride);
    }
    pipe->InitBuffer(copyInQueue, 1, this->perLoopRows * BLOCK_BYTES);
    pipe->InitBuffer(expertTokenIdxCopyInQueue, 1, this->expertNumUbAlign * sizeof(int32_t));
    pipe->InitBuffer(expertTokenIdxCopyOutQueue, 1, this->expertNumUbAlign * sizeof(int32_t));
}

__aicore__ inline void MoeExpertTokenCount::Process()
{
    if (this->blockIdx < this->srcToDstTilingData->needCoreNum) {
        int64_t loops = (coreRows + perLoopRows - 1) / perLoopRows;
        currentLoopRows = perLoopRows;
        InitLocal();
        this->expertTokenIdxOutLocal = expertTokenIdxCopyOutQueue.DeQue<int32_t>();
        for (int64_t loop = 0; loop < loops - 1; loop++) {
            CopyIn(loop);
            Compute(loop);
        }
        currentLoopRows = lastLoopRows;
        CopyIn(loops - 1);
        Compute(loops - 1);
        CopyOutTokenGm();
    }
    this->SyncAll();
    if (this->useCountSlots) {
        // The out tensor is the accumulator, so it is freed only after the reduce.
        if (this->blockIdx == 0) {
            ReduceCountSlots();
        }
        this->SyncAll();
    }
    if (this->blockIdx < this->srcToDstTilingData->needCoreNum) {
        expertTokenIdxCopyOutQueue.FreeTensor(this->expertTokenIdxOutLocal);
    }
}

}  // namespace MoeInitRoutingQuant
#endif  // INNER_MOE_EXPERT_TOKEN_COUNT_H
