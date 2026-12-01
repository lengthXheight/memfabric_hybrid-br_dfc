/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * ZBAL is licensed under Mulan PSL v2.
 */

#pragma once

#include <cstdint>

namespace optiling {

// Pure data shared by host tiling and device kernel; no algorithm logic or libm, so both compile paths can include it.

struct InnerMoeVBSComputeTilingData {
    int64_t needCoreNum = 0;
    int64_t perCoreElements = 0;
    int64_t perCoreLoops = 0;
    int64_t perCorePerLoopElements = 0;
    int64_t perCoreLastLoopElements = 0;
    int64_t lastCoreElements = 0;
    int64_t lastCoreLoops = 0;
    int64_t lastCorePerLoopElements = 0;
    int64_t lastCoreLastLoopElements = 0;
    int64_t oneLoopMaxElements = 0;
};

struct InnerMoeVMSMiddleComputeTilingData {
    int64_t needCoreNum = 0;
};

struct InnerMoeSortOutComputeTilingData {
    int64_t oneLoopMaxElements = 0;
};

struct InnerMoeGatherOutComputeTilingData {
    int64_t needCoreNum = 0;
    int64_t activateRows = 0;
    int64_t perCoreRows = 0;
    int64_t perCorePerLoopRows = 0;
    int64_t perCoreLastLoopRows = 0;
    int64_t lastCoreRows = 0;
    int64_t lastCorePerLoopRows = 0;
    int64_t lastCoreLastLoopRows = 0;
    int64_t perCoreLoops = 0;
    int64_t lastCoreLoops = 0;
    int64_t perLoopCols = 0;
    int64_t lastLoopCols = 0;
    int64_t colLoops = 0;
};

struct MoeInitRoutingQuantTilingData {
    int64_t coreNum;
    int64_t n;
    int64_t cols;
    int64_t k;
    int64_t expertNum;
    int64_t expertTokensCountOrCumsumFlag;
    int64_t expertTokensBeforeCapacityFlag;
    int64_t smoothType = 0; // 0 == SMOOTH_NONE; CopyTilingData does not copy it, so the int8 route keeps it
    InnerMoeVBSComputeTilingData vbsComputeParamsOp;
    InnerMoeVMSMiddleComputeTilingData vmsMiddleComputeParamsOp;
    InnerMoeSortOutComputeTilingData sortOutComputeParamsOp;
    InnerMoeGatherOutComputeTilingData srcToDstComputeParamsOp;
    InnerMoeGatherOutComputeTilingData gatherOutComputeParamsOp;
};

}  // namespace optiling
