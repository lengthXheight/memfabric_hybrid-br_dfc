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

// Two-pass counting sort on one AIV core (no mrgsort); fullload contract: dense expandedX (stride cols) + separate
// float scale rows, count window.
// Shared expert: the prefill gather mirrors x's routed quant into shared-A; decode quantizes here instead, so this
// stage writes the same dense [m, K] int8 mirror plus the per-token scale once per token row.

#ifndef ZBAL_DFC_DISPATCH_ONECORE_H
#define ZBAL_DFC_DISPATCH_ONECORE_H

#include "kernel_operator.h"

namespace ZbalCam {

using namespace AscendC;

struct DispatchOneCore {
    template <class ElementD2, class ParamsT, class WorkspaceInfoT>
    __aicore__ inline static void Run(ParamsT const &params, WorkspaceInfoT const &workspaceInfo,
                                      GM_ADDR localTokenPerExpert, uint64_t moeWsOff)
    {
        (void)moeWsOff;  // counting pass needs no sort scratch
        if (g_coreType == AIC) {
            return;
        }
        uint32_t coreId = static_cast<uint32_t>(get_block_idx()) +
                          static_cast<uint32_t>(get_subblockid()) * static_cast<uint32_t>(get_block_num());
        if (coreId != 0) {
            return;  // other cores wait at the AcquireTokenCounts SyncAll
        }

        const uint32_t cols = params.problemShape.k();
        const uint32_t tokens = params.problemShape.m();
        const uint32_t topK = params.topK;
        const uint32_t expertNum = params.EP * params.expertPerRank;
        const uint32_t totalSlots = tokens * topK;

        __gm__ int32_t *expertIdxGm = reinterpret_cast<__gm__ int32_t *>(params.expertIdx);
        __gm__ ElementD2 *xGm = reinterpret_cast<__gm__ ElementD2 *>(params.ptrA);
        __gm__ int8_t *expandedXGm = reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrMoeExpandedX);
        __gm__ int32_t *expandedRowIdxGm = reinterpret_cast<__gm__ int32_t *>(workspaceInfo.expandedRowIdx);
        __gm__ int32_t *windowGm = reinterpret_cast<__gm__ int32_t *>(localTokenPerExpert);

        // DataCopyPad overloads need GlobalTensor handles (raw __gm__* do not match).
        GlobalTensor<int32_t> expertIdxTensor;
        expertIdxTensor.SetGlobalBuffer(expertIdxGm);
        GlobalTensor<ElementD2> xTensor;
        xTensor.SetGlobalBuffer(xGm);
        GlobalTensor<int8_t> expandedXTensor;
        expandedXTensor.SetGlobalBuffer(expandedXGm);
        GlobalTensor<float> expandedScaleTensor;
        expandedScaleTensor.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspaceInfo.ptrMoeExpandedScale));
        GlobalTensor<int32_t> expandedRowIdxTensor;
        expandedRowIdxTensor.SetGlobalBuffer(expandedRowIdxGm);
        GlobalTensor<int32_t> windowTensor;
        windowTensor.SetGlobalBuffer(windowGm);
        // Shared expert: prefill's gather mirrors x into shared-A while quantizing; decode has no gather, so the
        // one-core stage publishes the same dense [m, K] int8 rows and per-token scales the shared GMM1 consumes.
        const bool mirrorShared = params.sharedExpert != 0;
        GlobalTensor<int8_t> sharedATensor;
        GlobalTensor<float> sharedScaleTensor;
        if (mirrorShared) {
            sharedATensor.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(workspaceInfo.ptrAShared));
            sharedScaleTensor.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspaceInfo.ptrASharedScale));
        }

        TPipe pipe;
        TQue<QuePosition::VECIN, 1> idxInQueue;
        TBuf<TPosition::VECCALC> calcBuf;
        // UB layout (bytes): typed | fp32 | fp32 tmp | half | int8+scale | expertFirst | expertCount; cols<=8192 fits.
        uint32_t typedBytes = ((cols * 2u + 127u) & ~127u);
        uint32_t fp32Bytes = ((cols * 4u + 127u) & ~127u);
        uint32_t halfBytes = ((cols * 2u + 127u) & ~127u);
        uint32_t i8Bytes = ((cols + 64u + 127u) & ~127u);
        uint32_t expertsBytes = ((expertNum * 2u * 4u + 127u) & ~127u);
        uint32_t offF32 = typedBytes;
        uint32_t offTmp = offF32 + fp32Bytes;
        uint32_t offHalf = offTmp + fp32Bytes;
        uint32_t offI8 = offHalf + halfBytes;
        uint32_t offExperts = offI8 + i8Bytes;
        uint32_t idxChunkInts = 2048;
        // Chunk buffer holds the expert ids followed by the dest-mapping staging area.
        pipe.InitBuffer(idxInQueue, 1, 2 * idxChunkInts * sizeof(int32_t));
        pipe.InitBuffer(calcBuf, offExperts + expertsBytes);

        LocalTensor<uint8_t> ub = calcBuf.Get<uint8_t>();
        LocalTensor<ElementD2> rowT2 = ub[0].template ReinterpretCast<ElementD2>();
        LocalTensor<float> rowF32 = ub[offF32].template ReinterpretCast<float>();
        LocalTensor<float> tmpF32 = ub[offTmp].template ReinterpretCast<float>();
        LocalTensor<half> rowHalf = ub[offHalf].template ReinterpretCast<half>();
        LocalTensor<int8_t> rowI8 = ub[offI8].template ReinterpretCast<int8_t>();
        LocalTensor<int32_t> expertFirst = ub[offExperts].template ReinterpretCast<int32_t>();
        LocalTensor<int32_t> expertCount = ub[offExperts + expertNum * 4u].template ReinterpretCast<int32_t>();

        for (uint32_t e = 0; e < expertNum; e++) {
            expertCount.SetValue(e, 0);
        }

        // Pass 1: per-expert counts over all slots.
        {
            uint32_t done = 0;
            while (done < totalSlots) {
                uint32_t chunk = totalSlots - done;
                if (chunk > idxChunkInts) {
                    chunk = idxChunkInts;
                }
                LocalTensor<int32_t> idxLocal = idxInQueue.AllocTensor<int32_t>();
                DataCopyExtParams inParams{1, static_cast<uint32_t>(chunk * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(idxLocal, expertIdxTensor[done], inParams, {false, 0, 0, 0});
                idxInQueue.EnQue(idxLocal);
                idxLocal = idxInQueue.DeQue<int32_t>();
                for (uint32_t i = 0; i < chunk; i++) {
                    int32_t e = idxLocal.GetValue(i);
                    expertCount.SetValue(e, expertCount.GetValue(e) + 1);
                }
                idxInQueue.FreeTensor(idxLocal);
                done += chunk;
            }
        }
        // Destination range starts = exclusive prefix sum.
        {
            int32_t running = 0;
            for (uint32_t e = 0; e < expertNum; e++) {
                expertFirst.SetValue(e, running);
                running += expertCount.GetValue(e);
            }
        }

        // Pass 2: quantize each row once, scatter to topK slots; slot->dest uses DataCopyPad (MTE3) for remote reads.
        // Split source layout: dense int8 payload (stride cols) + a separate float scale row.
        DataCopyExtParams xOutParams{1, static_cast<uint32_t>(cols * sizeof(int8_t)), 0, 0, 0};
        DataCopyExtParams scaleOutParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        int64_t cachedRow = -1;
        {
            uint32_t done = 0;
            while (done < totalSlots) {
                uint32_t chunk = totalSlots - done;
                if (chunk > idxChunkInts) {
                    chunk = idxChunkInts;
                }
                LocalTensor<int32_t> idxLocal = idxInQueue.AllocTensor<int32_t>();
                DataCopyExtParams inParams{1, static_cast<uint32_t>(chunk * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(idxLocal, expertIdxTensor[done], inParams, {false, 0, 0, 0});
                idxInQueue.EnQue(idxLocal);
                idxLocal = idxInQueue.DeQue<int32_t>();
                // Reuse the chunk buffer's tail as the dest-mapping staging area.
                LocalTensor<int32_t> destLocal = idxLocal[idxChunkInts];
                for (uint32_t i = 0; i < chunk; i++) {
                    uint32_t slot = done + i;
                    int64_t srcRow = slot / topK;
                    int32_t e = idxLocal.GetValue(i);
                    int32_t dest = expertFirst.GetValue(e);
                    expertFirst.SetValue(e, dest + 1);
                    destLocal.SetValue(i, dest);
                    if (srcRow != cachedRow) {
                        // rowI8 is still read by the previous row's MTE3 copies: drain before QuantRow overwrites it.
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        QuantRow(srcRow, cols, rowT2, rowF32, tmpF32, rowHalf, rowI8, xTensor);
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        // One mirror per token row (rows repeat across slots): int8 payload at [row, K] and the
                        // float scale QuantRow parked at byte cols, same contract as the prefill int8 gather.
                        if (mirrorShared) {
                            LocalTensor<float> scaleLocal = rowI8[cols].template ReinterpretCast<float>();
                            DataCopyExtParams mirrorRowParams{1, static_cast<uint32_t>(cols), 0, 0, 0};
                            DataCopyPad(sharedATensor[srcRow * cols], rowI8, mirrorRowParams);
                            DataCopyExtParams mirrorScaleParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                            DataCopyPad(sharedScaleTensor[srcRow], scaleLocal, mirrorScaleParams);
                        }
                        cachedRow = srcRow;
                    }
                    DataCopyPad(expandedXTensor[static_cast<int64_t>(dest) * cols], rowI8, xOutParams);
                    LocalTensor<float> scaleLocal = rowI8[cols].template ReinterpretCast<float>();
                    DataCopyPad(expandedScaleTensor[dest], scaleLocal, scaleOutParams);
                }
                DataCopyExtParams destOutParams{1, static_cast<uint32_t>(chunk * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(expandedRowIdxTensor[done], destLocal, destOutParams);
                // Drain before recycle: next chunk's scalar writes to the staging tail would race this raw MTE3 read.
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                idxInQueue.FreeTensor(idxLocal);
                done += chunk;
            }
        }

        // Exchange window: per-expert counts; GetCumsumForMMAIV prefix-sums them, so cumsum would misplace GMM rows.
        {
            DataCopyExtParams winParams{1, static_cast<uint32_t>(expertNum * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(windowTensor, expertCount, winParams);
        }

        // AcquireTokenCounts' SyncAll does not flush MTE; raw-TBuf copies need a drain before the window is read.
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

        pipe.Destroy();
    }

private:
    // Bit-exact replica of the fullload dynamic-quant row math (int8 path).
    template <class ElementD2>
    __aicore__ inline static void QuantRow(int64_t srcRow, uint32_t cols, LocalTensor<ElementD2> &rowT2,
                                           LocalTensor<float> &rowF32, LocalTensor<float> &tmpF32,
                                           LocalTensor<half> &rowHalf, LocalTensor<int8_t> &rowI8,
                                           GlobalTensor<ElementD2> &xTensor)
    {
        DataCopyExtParams xParams{1, static_cast<uint32_t>(cols * sizeof(ElementD2)), 0, 0, 0};
        DataCopyPad(rowT2, xTensor[srcRow * cols], xParams, {false, 0, 0, 0});
        // Raw MTE2 fill -> vector consume: wait the copy before the first Cast.
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(rowF32, rowT2, RoundMode::CAST_NONE, cols);
        PipeBarrier<PIPE_V>();

        // tmpF32 = |x|, reduce-max, scale=max/127; reduce dst in int8 tail (>=64B past payload+scale), written last.
        Abs(tmpF32, rowF32, cols);
        PipeBarrier<PIPE_V>();
        LocalTensor<float> redDst = rowI8[cols + 8].template ReinterpretCast<float>();
        ReduceMax(redDst, tmpF32, tmpF32, cols);
        PipeBarrier<PIPE_V>();
        float maxValue = redDst.GetValue(0) / 127.0f;

        Duplicate<float>(tmpF32, maxValue, cols);
        PipeBarrier<PIPE_V>();
        // rowF32 is consumed as the Div destination (dst == srcA, elementwise).
        Div(rowF32, rowF32, tmpF32, cols);
        PipeBarrier<PIPE_V>();
        Cast(rowHalf, rowF32, RoundMode::CAST_TRUNC, cols);
        PipeBarrier<PIPE_V>();
        Cast(rowI8, rowHalf, RoundMode::CAST_ROUND, cols);
        PipeBarrier<PIPE_V>();
        // Per-token scale rides the row tail at byte cols; Duplicate (not a scalar store) so V->MTE3 handoff covers it.
        LocalTensor<float> tail = rowI8[cols].template ReinterpretCast<float>();
        Duplicate<float>(tail, maxValue, 8);
        PipeBarrier<PIPE_V>();
    }
};

}  // namespace ZbalCam

#endif  // ZBAL_DFC_DISPATCH_ONECORE_H
