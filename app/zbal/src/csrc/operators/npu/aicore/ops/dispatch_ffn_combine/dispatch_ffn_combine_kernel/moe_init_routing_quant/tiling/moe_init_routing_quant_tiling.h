/*!
 * \file moe_init_routing_quant_tiling.h
 * \brief Quantized-route tiling: tilingKey encoding, the full-load decision against the UB budget, the dynamic
 *        per-token int8/MX gather tiling, and the final copy of the base tiling into the device-side
 *        MoeInitRoutingQuantTilingData POD.
 * \note Host-only. Routed keys are 10000 + quantMode*1000 + multiCoreSort*10 (quantMode 1 dynamic int8, 3/4 MX
 *       fp8) and full-load keys are 20000 + quantMode*1000; both must stay in sync with the dispatch in
 *       shared/moe_init_routing_quant.cpp.
 */
#pragma once
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/shared/moe_init_routing_quant_tiling_struct.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/tiling/moe_init_routing_tiling.h"

namespace optiling {

const static int64_t TILING_KEY_BASE = 10000;
const static int64_t TILING_KEY_PERF_BASE = 20000;
const static int64_t TILING_KEY_QUANT_BASE = 1000;
const static int64_t TILING_KEY_SORT_BASE = 10;
const static int64_t MAX_COLS_ONE_LOOP_QUANT = 8192;
const static int64_t SMOOTH_NONE = 0;
const static int64_t SMOOTH_1H = 1;
const static int64_t SMOOTH_EH = 2;
const static int64_t MAX_COLS_DYNAMIC_QUANT = 6144;
const static int64_t DYNAMIC_QUANT_COLS_BUFFER = 21;
const static int64_t DYNAMIC_QUANT_FULLLOAD_COLS_BUFFER = 13;
const static int64_t DYNAMIC_QUANT_SCALE_SIZE_64 = 64;
const static int64_t FULLLOAD_H_LIMIT = 7168;

inline static int64_t AlignOneBlockByte(int64_t x)
{
    return (x + ONE_BLOCK_BYTE - 1) / ONE_BLOCK_BYTE * ONE_BLOCK_BYTE;
}

inline static int64_t AlignOneBlockByteCeil(int64_t x)
{
    return x / ONE_BLOCK_BYTE * ONE_BLOCK_BYTE;
}

class MoeInitRoutingQuantTilingBase : public InnerMoeInitRoutingTilingBase
{
public:
    bool GetShapeAttrsInfo(int64_t m, int64_t cols, int64_t topK, int64_t expertNum, int64_t activeNum,
                           int64_t expertTokensCountOrCumsumFlag, bool expertTokensBeforeCapacityFlag,
                           int64_t quantMode, int64_t scaleDim0) override;
    uint64_t GetTilingKey() const override;
    bool GetWorkspaceSize() override;
    bool PostTiling() override;

public:
    // bool CheckOutShape() override;
    bool IsFullLoadDynamicQuant(int64_t space);
    bool IsFullLoad() override;
    void SetGatherTilingDataCols(InnerMoeGatherOutComputeTilingData *tilingData, int64_t baseMaxCols, int64_t cols);
    void SetGatherTilingDataRows(InnerMoeGatherOutComputeTilingData *tilingData, int64_t perCoreRows,
                                 int64_t lastCoreRows, int64_t basePerLoopMaxRows);
    void Tiling4GatherDynamicQuant();
    void Tiling4GatherOutCompute() override;
    void CopyGatherOutTiling(InnerMoeGatherOutComputeTilingData &dst, InnerMoeGatherOutComputeTilingData &src);
    void CopyTilingData();

    int64_t quantMode;
    MoeInitRoutingQuantTilingData quantTilingData;
};

bool MoeInitRoutingQuantTilingBase::IsFullLoadDynamicQuant(int64_t space)
{
    int64_t quantSpace = AlignOneBlockByte(moeInitRoutingTilingData.cols) * DYNAMIC_QUANT_FULLLOAD_COLS_BUFFER;
    int64_t scaleOutSpace = 64;
    int64_t remainUbAfterSort = aicoreParams_.ubSize - space - scaleOutSpace - quantSpace;
    return remainUbAfterSort > 0;
}

bool MoeInitRoutingQuantTilingBase::IsFullLoad()
{
    if (totalLength > sortLoopMaxElement || moeInitRoutingTilingData.cols > MAX_COLS_ONE_LOOP_QUANT) {
        return false;
    }
    int64_t sortSpace = AlignOneBlockByte(this->totalLength) * sizeof(int32_t) * ONE_CORE_SORT_BUFFER;
    int64_t otherSpace = AlignOneBlockByte(this->totalLength) * sizeof(int32_t) * NUM_THREE;
    int64_t expertSpace = AlignOneBlockByte(this->expertNum * sizeof(int32_t));
    return IsFullLoadDynamicQuant(sortSpace + otherSpace + expertSpace);
}

bool MoeInitRoutingQuantTilingBase::GetShapeAttrsInfo(int64_t m, int64_t cols, int64_t topK, int64_t expertNum,
                                                      int64_t activeNum, int64_t expertTokensCountOrCumsumFlag,
                                                      bool expertTokensBeforeCapacityFlag, int64_t quantMode,
                                                      int64_t scaleDim0)
{
    InnerMoeInitRoutingTilingBase::GetShapeAttrsInfo(m, cols, topK, expertNum, activeNum, expertTokensCountOrCumsumFlag,
                                                     expertTokensBeforeCapacityFlag, quantMode, scaleDim0);
    this->quantMode = quantMode;
    if (scaleDim0 > 0) {
        quantTilingData.smoothType = ((scaleDim0 == 1) ? SMOOTH_1H : SMOOTH_EH);
    } else {
        quantTilingData.smoothType = SMOOTH_NONE;
    }
    return true;
}

uint64_t MoeInitRoutingQuantTilingBase::GetTilingKey() const
{
    if (isFullLoad) {
        return TILING_KEY_PERF_BASE + quantMode * TILING_KEY_QUANT_BASE;
    }
    return TILING_KEY_BASE + quantMode * TILING_KEY_QUANT_BASE +
           (totalLength > sortLoopMaxElement) * TILING_KEY_SORT_BASE;
}

bool MoeInitRoutingQuantTilingBase::PostTiling()
{
    CopyTilingData();
    return true;
}
void MoeInitRoutingQuantTilingBase::CopyGatherOutTiling(InnerMoeGatherOutComputeTilingData &dst,
                                                        InnerMoeGatherOutComputeTilingData &src)
{
    dst.needCoreNum = (src.needCoreNum);
    dst.activateRows = (src.activateRows);
    dst.perCoreRows = (src.perCoreRows);
    dst.perCorePerLoopRows = (src.perCorePerLoopRows);
    dst.perCoreLastLoopRows = (src.perCoreLastLoopRows);
    dst.lastCoreRows = (src.lastCoreRows);
    dst.lastCorePerLoopRows = (src.lastCorePerLoopRows);
    dst.lastCoreLastLoopRows = (src.lastCoreLastLoopRows);
    dst.perCoreLoops = (src.perCoreLoops);
    dst.lastCoreLoops = (src.lastCoreLoops);
    dst.perLoopCols = (src.perLoopCols);
    dst.lastLoopCols = (src.lastLoopCols);
    dst.colLoops = (src.colLoops);
}

void MoeInitRoutingQuantTilingBase::CopyTilingData()
{
    quantTilingData.coreNum = (InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.coreNum);
    quantTilingData.n = (InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.n);
    quantTilingData.cols = (InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.cols);
    quantTilingData.k = (InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.k);
    quantTilingData.expertNum = (InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.expertNum);
    quantTilingData.expertTokensCountOrCumsumFlag =
        (InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.expertTokensCountOrCumsumFlag);
    quantTilingData.expertTokensBeforeCapacityFlag =
        (InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.expertTokensBeforeCapacityFlag);

    auto vbsTilingData = &InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.vbsComputeParamsOp;
    quantTilingData.vbsComputeParamsOp.needCoreNum = (vbsTilingData->needCoreNum);
    quantTilingData.vbsComputeParamsOp.perCoreElements = (vbsTilingData->perCoreElements);
    quantTilingData.vbsComputeParamsOp.perCoreLoops = (vbsTilingData->perCoreLoops);
    quantTilingData.vbsComputeParamsOp.perCorePerLoopElements = (vbsTilingData->perCorePerLoopElements);
    quantTilingData.vbsComputeParamsOp.perCoreLastLoopElements = (vbsTilingData->perCoreLastLoopElements);
    quantTilingData.vbsComputeParamsOp.lastCoreElements = (vbsTilingData->lastCoreElements);
    quantTilingData.vbsComputeParamsOp.lastCoreLoops = (vbsTilingData->lastCoreLoops);
    quantTilingData.vbsComputeParamsOp.lastCorePerLoopElements = (vbsTilingData->lastCorePerLoopElements);
    quantTilingData.vbsComputeParamsOp.lastCoreLastLoopElements = (vbsTilingData->lastCoreLastLoopElements);
    quantTilingData.vbsComputeParamsOp.oneLoopMaxElements = (vbsTilingData->oneLoopMaxElements);

    quantTilingData.vmsMiddleComputeParamsOp.needCoreNum =
        (InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.vmsMiddleComputeParamsOp.needCoreNum);
    quantTilingData.sortOutComputeParamsOp.oneLoopMaxElements =
        (InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.sortOutComputeParamsOp.oneLoopMaxElements);

    CopyGatherOutTiling(quantTilingData.srcToDstComputeParamsOp,
                        InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.srcToDstComputeParamsOp);
}

bool MoeInitRoutingQuantTilingBase::GetWorkspaceSize()
{
    InnerMoeInitRoutingTilingBase::GetWorkspaceSize();
    bool useCols = quantTilingData.gatherOutComputeParamsOp.colLoops > 1;
    if (quantMode == 1 && useCols) {
        workspaceSize_ += aivNum * InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.cols * sizeof(float);
    }
    return true;
}

void MoeInitRoutingQuantTilingBase::SetGatherTilingDataCols(InnerMoeGatherOutComputeTilingData *tilingData,
                                                            int64_t baseMaxCols, int64_t cols)
{
    tilingData->perLoopCols = (Min(baseMaxCols, cols));
    tilingData->lastLoopCols = (GetPerOrLastValue(cols, baseMaxCols));
    tilingData->colLoops = (baseMaxCols == 0 ? 0 : (cols + baseMaxCols - 1) / baseMaxCols);
}

void MoeInitRoutingQuantTilingBase::SetGatherTilingDataRows(InnerMoeGatherOutComputeTilingData *tilingData,
                                                            int64_t perCoreRows, int64_t lastCoreRows,
                                                            int64_t basePerLoopMaxRows)
{
    tilingData->perCorePerLoopRows = (Min(perCoreRows, basePerLoopMaxRows));
    tilingData->perCoreLastLoopRows = (GetPerOrLastValue(perCoreRows, basePerLoopMaxRows));
    tilingData->perCoreLoops =
        (basePerLoopMaxRows == 0 ? 0 : (perCoreRows + basePerLoopMaxRows - 1) / basePerLoopMaxRows);
    tilingData->lastCorePerLoopRows = (Min(lastCoreRows, basePerLoopMaxRows));
    tilingData->lastCoreLastLoopRows = (GetPerOrLastValue(lastCoreRows, basePerLoopMaxRows));
    tilingData->lastCoreLoops =
        (basePerLoopMaxRows == 0 ? 0 : (lastCoreRows + basePerLoopMaxRows - 1) / basePerLoopMaxRows);
}

void SetGatherTilingDatawithloop(InnerMoeGatherOutComputeTilingData *tilingData, int64_t perCorePerLoopRows,
                                 int64_t lastCorePerLoopRows, int64_t cols, int64_t perCoreLastLoopRows = 1,
                                 int64_t lastCoreLastLoopRows = 1, int64_t perCoreLoops = 1, int64_t lastCoreLoops = 1)
{
    tilingData->perCorePerLoopRows = perCorePerLoopRows;
    tilingData->perCoreLastLoopRows = perCoreLastLoopRows;
    tilingData->lastCorePerLoopRows = lastCorePerLoopRows;
    tilingData->lastCoreLastLoopRows = lastCoreLastLoopRows;
    tilingData->perCoreLoops = perCoreLoops;
    tilingData->lastCoreLoops = lastCoreLoops;
    tilingData->perLoopCols = cols;
    tilingData->lastLoopCols = cols;
    tilingData->colLoops = 1;
}

void MoeInitRoutingQuantTilingBase::Tiling4GatherDynamicQuant()
{
    auto tilingData = &quantTilingData.gatherOutComputeParamsOp;
    tilingData->activateRows = totalLength;
    if (activateNum > 0) {
        tilingData->activateRows = (Min(activateNum, totalLength));
    }
    int64_t perCoreRows = CeilDiv(totalLength, aivNum);

    if (perCoreRows <= 0) {
        tilingData->needCoreNum = 0;
        return;
    }

    tilingData->needCoreNum = (CeilDiv(totalLength, perCoreRows));

    int64_t cols = InnerMoeInitRoutingTilingBase::moeInitRoutingTilingData.cols;

    tilingData->perCoreRows = perCoreRows;
    int64_t lastCoreRows = totalLength - perCoreRows * (tilingData->needCoreNum - 1);
    tilingData->lastCoreRows = lastCoreRows;

    int64_t rowSize = AlignOneBlockByte(perCoreRows * sizeof(int32_t)) * NUM_FOUR;
    int64_t colSize = AlignOneBlockByte(cols * sizeof(int8_t)) * DYNAMIC_QUANT_COLS_BUFFER;
    int64_t scaleSize = DYNAMIC_QUANT_SCALE_SIZE_64;
    int64_t onceRowSize =
        (static_cast<int64_t>(aicoreParams_.ubSize) - colSize - scaleSize - ONE_BLOCK_BYTE * NUM_FOUR * NUM_THREE) /
        (sizeof(int32_t) * NUM_FOUR);
    int64_t oneBlockNumInt = static_cast<int64_t>(ONE_BLOCK_BYTE) / static_cast<int64_t>(sizeof(int32_t));
    onceRowSize = onceRowSize / oneBlockNumInt * oneBlockNumInt;
    bool ifOneLoop =
        ((static_cast<int64_t>(aicoreParams_.ubSize) > colSize + scaleSize + ONE_BLOCK_BYTE * NUM_FOUR * NUM_FOUR) &&
         quantTilingData.smoothType == SMOOTH_NONE && cols == FULLLOAD_H_LIMIT);

    int64_t perCoreOnceRowSize = ifOneLoop ? Min(onceRowSize, perCoreRows) : perCoreRows;
    int64_t lastCoreOnceRowSize = ifOneLoop ? Min(onceRowSize, lastCoreRows) : lastCoreRows;
    int64_t perCoreLoops = ifOneLoop ? CeilDiv(perCoreRows, perCoreOnceRowSize) : 1;
    int64_t lastCoreLoops = ifOneLoop ? CeilDiv(lastCoreRows, lastCoreOnceRowSize) : 1;
    int64_t perCoreLastLoopRows = ifOneLoop ? GetPerOrLastValue(perCoreRows, perCoreOnceRowSize) : perCoreRows;
    int64_t lastCoreLastLoopRows = ifOneLoop ? GetPerOrLastValue(lastCoreRows, lastCoreOnceRowSize) : lastCoreRows;

    if (rowSize + colSize + scaleSize < static_cast<int64_t>(aicoreParams_.ubSize) || ifOneLoop) {
        SetGatherTilingDatawithloop(tilingData, perCoreOnceRowSize, lastCoreOnceRowSize, cols, perCoreLastLoopRows,
                                    lastCoreLastLoopRows, perCoreLoops, lastCoreLoops);
    } else {
        int64_t baseMaxCols = MAX_COLS_DYNAMIC_QUANT;
        int64_t totalColSize = AlignOneBlockByte(baseMaxCols * sizeof(int8_t)) * DYNAMIC_QUANT_COLS_BUFFER;
        int64_t ubSize = static_cast<int64_t>(aicoreParams_.ubSize);
        int64_t basePerLoopMaxRows =
            AlignOneBlockByteCeil((ubSize - totalColSize - scaleSize) / sizeof(int32_t)) / NUM_FOUR;
        if (cols < MAX_COLS_DYNAMIC_QUANT) {
            basePerLoopMaxRows = AlignOneBlockByteCeil((ubSize - colSize - scaleSize) / sizeof(int32_t)) / NUM_FOUR;
        } else if (perCoreRows < basePerLoopMaxRows) {
            baseMaxCols = AlignOneBlockByteCeil(ubSize - rowSize - scaleSize) / DYNAMIC_QUANT_COLS_BUFFER;
        }
        SetGatherTilingDataCols(tilingData, baseMaxCols, cols);
        SetGatherTilingDataRows(tilingData, perCoreRows, lastCoreRows, basePerLoopMaxRows);
    }
}

void MoeInitRoutingQuantTilingBase::Tiling4GatherOutCompute()
{
    Tiling4GatherDynamicQuant();
}

}  // namespace optiling
