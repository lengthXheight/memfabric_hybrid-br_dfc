/*!
 * \file moe_init_routing_tiling.h
 * \brief Base tiling of the routed MoE pipeline (sort -> expert count -> expandedRowIdx -> gather): platform/shape
 *        intake, the UB-budget one-core/multi-core sort threshold, per-core/per-loop splits for the VBS sort, VMS
 *        merge rounds, sort-out and src-to-dst stages, plus the workspace size.
 * \note Host-only; the quantized route derives from it (moe_init_routing_quant_tiling.h) to add the gather tiling
 *       and the tilingKey. Device TUs never include it.
 */
#pragma once

#include <cstdint>
#include <type_traits>
#include <limits>
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/tiling/moe_init_tiling_base.h"
#include "dispatch_ffn_combine_kernel/moe_init_routing_quant/shared/moe_init_routing_quant_tiling_struct.h"

namespace optiling {
const static int64_t NUM_TWO = 2;
const static int64_t NUM_THREE = 3;
const static int64_t NUM_FOUR = 4;
const static int64_t MRG_LIST_NUM = 4;
const static int64_t SORT32_ALIGN_ELEMENT = 32;
const static int64_t ONE_BLOCK_BYTE = 32;
const static int32_t SIZE_16 = 16;
const static int32_t LENGTH_1024 = 1024;
const static int64_t ASSIST_NUM = 256;
const static int64_t ONE_CORE_SORT_BUFFER = 6;

inline static int64_t CeilLog4(int64_t x)
{
    if (x <= 1) {
        return 0;
    }
    int64_t y = 0;
    int64_t p = 1;
    while (p < x) {
        p <<= 2; // p *= 4
        ++y;
    }
    return y;
}

inline static int64_t PowInt(int64_t base, int64_t exp)
{
    int64_t res = 1;
    for (int64_t i = 0; i < exp; ++i) {
        res *= base;
    }
    return res;
}

template <typename T>
inline static T Min(const T &a, const T &b)
{
    return a < b ? a : b;
}

inline static int64_t GetPerOrLastValue(int64_t x, int64_t y)
{
    if (y == 0) {
        return 0;
    }
    return x <= y ? x : x % y;
}

template <class T>
static T CeilDiv(const T dividend, const T divisor)
{
    static_assert(std::is_arithmetic<T>::value, "T must be an arithmetic type");
    if (divisor == 0 || dividend + divisor - 1 < dividend) {
        return std::numeric_limits<T>::max();
    }
    return (dividend + divisor - 1) / divisor;
}

struct InnerMoeInitRoutingTilingData {
    int64_t coreNum;
    int64_t n;
    int64_t cols;
    int64_t k;
    int64_t expertNum;
    int64_t expertTokensCountOrCumsumFlag;
    int64_t expertTokensBeforeCapacityFlag;
    InnerMoeVBSComputeTilingData vbsComputeParamsOp;
    InnerMoeVMSMiddleComputeTilingData vmsMiddleComputeParamsOp;
    InnerMoeSortOutComputeTilingData sortOutComputeParamsOp;
    InnerMoeGatherOutComputeTilingData srcToDstComputeParamsOp;
    InnerMoeGatherOutComputeTilingData gatherOutComputeParamsOp;
};

class InnerMoeInitRoutingTilingBase : public MoeTilingBase
{
public:
    bool GetPlatformInfo(int64_t aivCoreNum, int64_t ubSizePlatForm) override;
    bool GetShapeAttrsInfo(int64_t m, int64_t cols, int64_t topK, int64_t expertNum, int64_t activeNum,
                           int64_t expertTokensCountOrCumsumFlag, bool expertTokensBeforeCapacityFlag,
                           int64_t quantMode, int64_t scaleDim0) override;

    bool DoOpTiling() override;
    bool GetWorkspaceSize() override;

    int64_t GetWorkspaceSizeBytes() const { return workspaceSize_; }

protected:
    bool CheckTokenCount(int64_t num, const char *tag);

    virtual void Tiling4GatherOutCompute() = 0;
    void Tiling4SrcToDstCompute();
    void Tiling4SortOutCompute();
    void Tiling4VMSMiddleCompute();
    void Tiling4VBSCompute();
    void ShowTilingData();
    void Tiling4VBSMultiCoreCompute(InnerMoeVBSComputeTilingData *tilingData);
    void Tiling4VBSOneCoreCompute(InnerMoeVBSComputeTilingData *tilingData);
    virtual bool IsFullLoad() = 0;

    int64_t aivNum = 0;
    int64_t sortLoopMaxElement = 0;
    int64_t mrgSortListMaxElement = 2040;
    int64_t totalLength = 0;
    int64_t activateNum = 0;
    int64_t expertNum = 0;
    int64_t expertTokensCountOrCumsumFlag = 0;
    bool expertTokensBeforeCapacityFlag = false;
    bool isFullLoad = false;

    InnerMoeInitRoutingTilingData moeInitRoutingTilingData;
};

bool InnerMoeInitRoutingTilingBase::DoOpTiling()
{
    sortLoopMaxElement =
        (aicoreParams_.ubSize) / (sizeof(int32_t) * NUM_TWO * NUM_FOUR) / SORT32_ALIGN_ELEMENT * SORT32_ALIGN_ELEMENT;
    isFullLoad = IsFullLoad();
    Tiling4VBSCompute();
    Tiling4VMSMiddleCompute();
    Tiling4SortOutCompute();
    Tiling4SrcToDstCompute();
    Tiling4GatherOutCompute();
    return true;
};

bool InnerMoeInitRoutingTilingBase::GetShapeAttrsInfo(int64_t m, int64_t cols, int64_t topK, int64_t expertNum,
                                                      int64_t activateNum, int64_t expertTokensCountOrCumsumFlag,
                                                      bool expertTokensBeforeCapacityFlag, int64_t quantMode,
                                                      int64_t scaleDim0)
{
    this->activateNum = activateNum;
    this->expertNum = expertNum;
    this->expertTokensCountOrCumsumFlag = expertTokensCountOrCumsumFlag;
    this->expertTokensBeforeCapacityFlag = expertTokensBeforeCapacityFlag;
    moeInitRoutingTilingData.cols = cols;
    moeInitRoutingTilingData.n = m;
    moeInitRoutingTilingData.k = topK;
    moeInitRoutingTilingData.expertNum = expertNum;
    moeInitRoutingTilingData.expertTokensCountOrCumsumFlag = expertTokensCountOrCumsumFlag;
    moeInitRoutingTilingData.expertTokensBeforeCapacityFlag = expertTokensBeforeCapacityFlag;
    totalLength = moeInitRoutingTilingData.n * moeInitRoutingTilingData.k;
    return true;
}

bool InnerMoeInitRoutingTilingBase::GetPlatformInfo(int64_t aivCoreNum, int64_t ubSizePlatForm)
{
    aivNum = aivCoreNum;
    aicoreParams_.blockDim = aivCoreNum;
    aicoreParams_.ubSize = ubSizePlatForm;
    moeInitRoutingTilingData.coreNum = aivCoreNum;
    return true;
}

bool InnerMoeInitRoutingTilingBase::GetWorkspaceSize()
{
    // Calculate workspace size
    size_t sortWorkspaceSize = totalLength * sizeof(float) * NUM_TWO * NUM_THREE;  // Space needed for sorting
    size_t scatterWorkspaceSize = totalLength * sizeof(int32_t) * NUM_TWO;
    size_t expertTokenFlagSize = aivNum * 2 * sizeof(int32_t);
    workspaceSize_ =
        sortWorkspaceSize + scatterWorkspaceSize + expertTokenFlagSize + SIZE_16 * LENGTH_1024 * LENGTH_1024;
    return true;
}

void InnerMoeInitRoutingTilingBase::Tiling4VBSOneCoreCompute(InnerMoeVBSComputeTilingData *tilingData)
{
    tilingData->needCoreNum = 1;
    tilingData->perCoreElements = totalLength;
    tilingData->perCoreLoops = 1;
    tilingData->perCorePerLoopElements = tilingData->perCoreElements;
    tilingData->perCoreLastLoopElements = tilingData->perCoreElements;
    tilingData->lastCoreElements = tilingData->perCoreElements;
    tilingData->lastCoreLoops = 1;
    tilingData->lastCorePerLoopElements = tilingData->perCoreElements;
    tilingData->lastCoreLastLoopElements = tilingData->perCoreElements;
}

void InnerMoeInitRoutingTilingBase::Tiling4VBSMultiCoreCompute(InnerMoeVBSComputeTilingData *tilingData)
{
    // Tiling4VBSMultiCoreCompute
    int64_t needCoreNum = CeilDiv(totalLength, sortLoopMaxElement);  // Round up
    needCoreNum = PowInt(4, CeilLog4(needCoreNum));
    needCoreNum = Min(needCoreNum, aivNum);  // Cannot exceed physical core count
    if (needCoreNum > 0) {
        int64_t perCoreElements = totalLength / needCoreNum;  // Elements handled per core
        int64_t alineFloorPerCoreElements = perCoreElements - perCoreElements % SORT32_ALIGN_ELEMENT;
        int64_t lastCoreElement = totalLength - (needCoreNum - 1) * alineFloorPerCoreElements;
        int64_t alineCeilPerCoreElements =
            perCoreElements + SORT32_ALIGN_ELEMENT - perCoreElements % SORT32_ALIGN_ELEMENT;
        if (lastCoreElement > alineCeilPerCoreElements) {
            perCoreElements = alineCeilPerCoreElements;
            needCoreNum = CeilDiv(totalLength, perCoreElements);
        } else {
            perCoreElements = alineFloorPerCoreElements;
        }
        tilingData->needCoreNum = needCoreNum;
        do {
            tilingData->perCoreElements = perCoreElements;
            tilingData->perCoreLoops =
                CeilDiv(tilingData->perCoreElements, sortLoopMaxElement);  // Loops handled per core
            tilingData->perCorePerLoopElements = Min(tilingData->perCoreElements, sortLoopMaxElement);
            tilingData->perCoreLastLoopElements =
                tilingData->perCoreElements - (tilingData->perCoreLoops - 1) * tilingData->perCorePerLoopElements;
            tilingData->lastCoreElements = totalLength - (tilingData->needCoreNum - 1) * tilingData->perCoreElements;
            tilingData->lastCoreLoops = tilingData->perCoreLoops;
            int64_t tmp = CeilDiv(tilingData->lastCoreElements, tilingData->lastCoreLoops);
            int64_t lastCorePerLoopElements =
                CeilDiv(CeilDiv(tilingData->lastCoreElements, tilingData->lastCoreLoops), SORT32_ALIGN_ELEMENT) *
                SORT32_ALIGN_ELEMENT;
            tilingData->lastCorePerLoopElements = lastCorePerLoopElements;
            tilingData->lastCoreLastLoopElements =
                tilingData->lastCoreElements - (tilingData->lastCoreLoops - 1) * tilingData->lastCorePerLoopElements;
            perCoreElements -= SORT32_ALIGN_ELEMENT;
        } while (tilingData->lastCoreLastLoopElements <= 0 && perCoreElements > 0);
    }
}

void InnerMoeInitRoutingTilingBase::Tiling4VBSCompute()
{
    auto tilingData = &moeInitRoutingTilingData.vbsComputeParamsOp;
    tilingData->oneLoopMaxElements = sortLoopMaxElement;
    if (totalLength <= sortLoopMaxElement) {  // Only one core is used
        Tiling4VBSOneCoreCompute(tilingData);
        return;
    }
    Tiling4VBSMultiCoreCompute(tilingData);
}

void InnerMoeInitRoutingTilingBase::Tiling4VMSMiddleCompute()
{
    auto vbsComputeTilingData = &moeInitRoutingTilingData.vbsComputeParamsOp;
    auto tilingData = &moeInitRoutingTilingData.vmsMiddleComputeParamsOp;
    if (vbsComputeTilingData->needCoreNum <= MRG_LIST_NUM) {  // No intermediate merge if queue count fits one VMS
        tilingData->needCoreNum = 0;                          // Required core count
    } else {
        int64_t needCoreNum = CeilDiv(vbsComputeTilingData->needCoreNum, MRG_LIST_NUM);
        tilingData->needCoreNum = needCoreNum;  // Required core count
    }
}

void InnerMoeInitRoutingTilingBase::Tiling4SortOutCompute()
{
    auto tilingData = &moeInitRoutingTilingData.sortOutComputeParamsOp;
    tilingData->oneLoopMaxElements = mrgSortListMaxElement;
}

void InnerMoeInitRoutingTilingBase::Tiling4SrcToDstCompute()
{
    auto tilingData = &moeInitRoutingTilingData.srcToDstComputeParamsOp;

    int64_t perLoopMaxRows = (aicoreParams_.ubSize - ASSIST_NUM * sizeof(float) - aivNum * SORT32_ALIGN_ELEMENT) /
                             (SORT32_ALIGN_ELEMENT * NUM_TWO) / NUM_TWO;
    int64_t perCoreRows = CeilDiv(totalLength, aivNum);
    if (perCoreRows <= 0) {
        tilingData->needCoreNum = 0;
        return;
    }

    int64_t needCoreNum = CeilDiv(totalLength, perCoreRows);
    tilingData->needCoreNum = needCoreNum;
    int64_t lastCoreNum = totalLength - perCoreRows * (tilingData->needCoreNum - 1);
    tilingData->perCoreRows = perCoreRows;
    if (perLoopMaxRows >= tilingData->perCoreRows) {  // One loop completes
        tilingData->perCorePerLoopRows = tilingData->perCoreRows;
        tilingData->perCoreLastLoopRows = tilingData->perCoreRows;
    } else {
        tilingData->perCorePerLoopRows = perLoopMaxRows;
        tilingData->perCoreLastLoopRows =
            tilingData->perCoreRows - (CeilDiv(tilingData->perCoreRows, perLoopMaxRows) - 1) * perLoopMaxRows;
    }
    tilingData->lastCoreRows = lastCoreNum;
    if (perLoopMaxRows >= tilingData->lastCoreRows) {
        tilingData->lastCorePerLoopRows = tilingData->lastCoreRows;
        tilingData->lastCoreLastLoopRows = tilingData->lastCoreRows;
    } else {
        tilingData->lastCorePerLoopRows = perLoopMaxRows;
        tilingData->lastCoreLastLoopRows =
            tilingData->lastCoreRows - (CeilDiv(tilingData->lastCoreRows, perLoopMaxRows) - 1) * perLoopMaxRows;
    }
}

}  // namespace optiling
