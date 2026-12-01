/*!
 * \file moe_init_tiling_base.h
 * \brief Platform parameters (AiCoreParams) and the abstract tiling interface shared by the moe_init_routing
 *        tilers: GetPlatformInfo -> GetShapeAttrsInfo -> DoOpTiling -> GetWorkspaceSize -> PostTiling ->
 *        GetTilingKey.
 * \note Host-only; the only direct user is tiling/moe_init_routing_tiling.h.
 */
#pragma once
namespace optiling {
struct AiCoreParams {
    uint64_t ubSize;
    uint64_t blockDim;
    uint64_t aicNum;

    uint64_t l1Size;
    uint64_t l0aSize;
    uint64_t l0bSize;
    uint64_t l0cSize;
};

class MoeTilingBase
{
public:
    // protected:
    virtual bool GetPlatformInfo(int64_t aivCoreNum, int64_t ubSizePlatForm) = 0;
    virtual bool GetShapeAttrsInfo(int64_t m, int64_t cols, int64_t topK, int64_t expertNum, int64_t activeNum,
                                   int64_t expertTokensCountOrCumsumFlag, bool expertTokensBeforeCapacityFlag,
                                   int64_t quantMode, int64_t scaleDim0) = 0;

    virtual bool DoOpTiling() = 0;
    virtual bool GetWorkspaceSize() = 0;
    virtual bool PostTiling() = 0;
    virtual uint64_t GetTilingKey() const = 0;
    // protected:
    uint32_t blockDim_{0};
    uint64_t workspaceSize_{0};
    AiCoreParams aicoreParams_{0, 0, 0, 0, 0, 0, 0};
};

}  // namespace optiling
