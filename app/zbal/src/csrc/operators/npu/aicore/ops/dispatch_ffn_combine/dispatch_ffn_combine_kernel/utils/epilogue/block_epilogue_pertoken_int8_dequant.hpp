/*!
 * \file block_epilogue_pertoken_int8_dequant.hpp
 * \brief GMM2/combine epilogue of the int8 route: splits each expert group's output rows by destination rank and
 *        pushes them into that rank's combine workspace through the published GVA. Two specializations: per-token
 *        dequant then cast for the int8 route (EpilogueAtlasA2PerTokenDequantV2) and a pure split-and-push for MX
 *        fp8, whose gmC2 is already dequantized fp16 (EpilogueAtlasA2Copy, tag defined here).
 * \note The rank split comes from the balance plan when one is published, else from tokenPerExpert; both
 *       specializations run ping-pong UB buffers with per-row 1D DataCopy on the C2 load and the remote write.
 *       The guard deliberately avoids catlass' CATLASS_EPILOGUE_BLOCK_EPILOGUE_PER_TOKEN_DEQUANT_HPP, which belongs
 *       to catlass' own block_epilogue_per_token_dequant.hpp.
 */
#ifndef BLOCK_EPILOGUE_PERTOKEN_INT8_DEQUANT_HPP
#define BLOCK_EPILOGUE_PERTOKEN_INT8_DEQUANT_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/detail/callback.hpp"

#include "dispatch_ffn_combine_kernel/utils/common/layout3d.hpp"
#include "zbal_dfc_layout.h"

namespace Catlass::Epilogue {

// MX fp8 combine: gmC2 already holds dequantized fp16 (GMM2 MX Mmad merged every scale), no per-token scale multiply.
template <uint32_t UB_STAGES_>
struct EpilogueAtlasA2Copy {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};

}  // namespace Catlass::Epilogue

namespace Catlass::Epilogue::Block {

template <uint32_t UB_STAGES_, class CType_, class LayoutPerTokenScale_, class DType_, class TileCopy_>
class BlockEpilogue<EpilogueAtlasA2PerTokenDequantV2<UB_STAGES_>, CType_, Gemm::GemmType<float, LayoutPerTokenScale_>,
                    DType_, TileCopy_>
{
public:
    using DispatchPolicy = EpilogueAtlasA2PerTokenDequantV2<UB_STAGES_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;

    // Data infos
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = LayoutPerTokenScale_;
    using ElementD = typename DType_::Element;
    using LayoutD = typename DType_::Layout;

    using CopyScaleGmToUb = Epilogue::Tile::CopyGm2Ub<ArchTag, Gemm::GemmType<float, layout::VectorLayout>>;
    using CopyGmToUbC = typename TileCopy_::CopyGmToUbC;
    using CopyUbToGmD = typename TileCopy_::CopyUbToGmD;

    struct Params {
        __gm__ int32_t *ptrTokenPerExpert{nullptr};
        int32_t EP;
        int32_t expertPerRank;
        int32_t n2;
        LayoutC layoutC;
        int32_t n0;
        int32_t rank;
        uint64_t *remoteCombineGva;
        __gm__ int32_t *planEntrySrcCnt{nullptr};
        __gm__ int32_t *planEntrySrcOff{nullptr};
        int32_t planLen{0};
        // Optional per-destination rows for the current combine work (one expert): the caller clears it before
        // the group and dumps it after the group (nullptr disables the record).
        uint32_t *groupRowsByRank{nullptr};
        CATLASS_DEVICE
        Params() {};
        CATLASS_DEVICE
        Params(int32_t EP_, int32_t expertPerRank_, int32_t rank_, __gm__ int32_t *ptrTokenPerExpert_, LayoutC layoutC_,
               int32_t n2_, int32_t n0_, uint64_t *remoteCombineGva_, __gm__ int32_t *planEntrySrcCnt_,
               __gm__ int32_t *planEntrySrcOff_, int32_t planLen_)
            : ptrTokenPerExpert(ptrTokenPerExpert_),
              EP(EP_),
              expertPerRank(expertPerRank_),
              rank(rank_),
              layoutC(layoutC_),
              n2(n2_),
              n0(n0_),
              remoteCombineGva(remoteCombineGva_),
              planEntrySrcCnt(planEntrySrcCnt_),
              planEntrySrcOff(planEntrySrcOff_),
              planLen(planLen_)
        {}
    };

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> const &resource, Params const &params = Params{}) : params(params)
    {
        // ub:192KB
        n0 = params.n0;
        size_t ubOffset = 0;
        for (int32_t i = 0; i < 2; i++) {
            ubCList[i] = resource.ubBuf.template GetBufferByByte<ElementC>(ubOffset);
            ubOffset += max_len * sizeof(ElementC);
            ubDList[i] = resource.ubBuf.template GetBufferByByte<ElementD>(ubOffset);
            ubOffset += max_len * sizeof(ElementD);
            ubFp32List[i] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
            ubOffset += max_len * sizeof(float);
            scaleUbList[i] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
            ubOffset += (max_len / n0) * sizeof(float);
            source_scale_offset[i] = -1;
        }
        tokenPerExpert.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrTokenPerExpert));
        tokenPerExpertLayout = Layout3D(AlignUp(params.EP * params.expertPerRank, 128), params.expertPerRank);
        is_ping = true;
    }

    CATLASS_DEVICE
    void Finalize()
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    }
    CATLASS_DEVICE
    ~BlockEpilogue() {}
    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementC> const &gmC,
                    AscendC::GlobalTensor<ElementPerTokenScale> const &gmPerTokenScale, GemmCoord &blockCoord,
                    GemmCoord &actualBlockShape, int32_t groupIdx, int32_t preSrcExpertSum,
                    AscendC::GlobalTensor<int32_t> eprCumsum)
    {
        is_ping = !is_ping;
        auto event_id = is_ping ? EVENT_ID0 : EVENT_ID1;
        auto event_id_2 = is_ping ? EVENT_ID2 : EVENT_ID3;

        // set to L2 disable to avoid reading dirty data from pre steps
        AscendC::GlobalTensor<ElementC> gmCBypass = gmC;
        gmCBypass.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<ElementPerTokenScale> gmScaleBypass = gmPerTokenScale;
        gmScaleBypass.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        auto &ubC = ubCList[is_ping];
        auto &ubD = ubDList[is_ping];
        int32_t gmCOffset = preSrcExpertSum * params.n2 + blockCoord.m() * params.n2 + blockCoord.n();
        auto gmTileC = gmCBypass[gmCOffset];
        auto &ubCFp32 = ubFp32List[is_ping];
        auto &scaleUb = scaleUbList[is_ping];

        // Per-row 1D DataCopy for the C2 load: a 2D DataCopyPad stride copy loses row data at small group M.
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(event_id);
        for (int32_t rr = 0; rr < actualBlockShape.m(); ++rr) {
            DataCopy(ubC[rr * n0], gmTileC[rr * params.n2], actualBlockShape.n());
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(event_id);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(event_id);
        // Cast/Muls use explicit calcount only: fixed repeat/stride constants tuned for n0=512 under-cover n0=256.
        AscendC::Cast(ubCFp32, ubC, AscendC::RoundMode::CAST_NONE, actualBlockShape.m() * n0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(event_id);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(event_id_2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(event_id_2);

        int32_t gmScaleOffset = preSrcExpertSum + blockCoord.m();
        layout::VectorLayout scaleLauout{actualBlockShape.m()};
        if (source_scale_offset[event_id] != gmScaleOffset) {
            source_scale_offset[event_id] = gmScaleOffset;
            copyScaleGmToUb(scaleUb, gmScaleBypass[gmScaleOffset], scaleLauout, scaleLauout);
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(event_id_2);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(event_id_2);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(event_id_2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(
            event_id_2);  // Note that the value must be MTE2_S instead of MTE2_V.
                          // Otherwise, 0 will be read, causing garbled characters.
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t row = 0; row < actualBlockShape.m(); ++row) {
            float scale = scaleUb(row);
            AscendC::Muls(ubCFp32[n0 * row], ubCFp32[n0 * row], scale, actualBlockShape.n());
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(event_id);
        AscendC::Cast(ubD, ubCFp32, AscendC::RoundMode::CAST_RINT, actualBlockShape.m() * n0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(event_id_2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(event_id_2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(event_id);

        int32_t lenTile = actualBlockShape.m();
        int32_t stTile = blockCoord.m();
        int32_t edTile = stTile + lenTile;
        int32_t preSumRankInExpert = 0;
        int32_t tileOffset = 0;

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(event_id);
        for (int32_t dstEpIdx = 0; dstEpIdx < params.EP; dstEpIdx++) {
            int32_t lenRankInExpert = 0;
            int32_t dstExpertOffset = 0;
            if (params.planLen > 0) {
                lenRankInExpert = params.planEntrySrcCnt[groupIdx * params.EP + dstEpIdx];
                dstExpertOffset = params.planEntrySrcOff[groupIdx * params.EP + dstEpIdx];
            } else {
                lenRankInExpert = tokenPerExpert(tokenPerExpertLayout(dstEpIdx, params.rank, groupIdx));
                dstExpertOffset = eprCumsum(dstEpIdx * params.expertPerRank + groupIdx);
            }
            int32_t stRankInExpert = preSumRankInExpert;
            int32_t edRankInExpert = stRankInExpert + lenRankInExpert;
            preSumRankInExpert += lenRankInExpert;
            if (stRankInExpert >= edTile) {
                break;
            } else if (edRankInExpert <= stTile) {
                continue;
            }
            int32_t stData = max(stRankInExpert, stTile);
            int32_t edData = min(edRankInExpert, edTile);
            uint32_t lenData = edData - stData;
            if (lenData <= 0) {
                continue;
            }
            if (params.groupRowsByRank != nullptr) {
                params.groupRowsByRank[dstEpIdx] += lenData;
            }

            uint32_t dstOffsetInExpert = 0;
            if (stTile > stRankInExpert) {
                dstOffsetInExpert = stTile - stRankInExpert;
            }
            // Write to the remote rank's local combine workspace via published GVA (fused_deep_moe pattern).
            AscendC::GlobalTensor<ElementD> gmRemotePeer;
            __gm__ void *dstPeermemPtr = reinterpret_cast<__gm__ void *>(params.remoteCombineGva[dstEpIdx]);
            gmRemotePeer.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD *>(dstPeermemPtr));
            MatrixCoord dstOffset{dstOffsetInExpert + dstExpertOffset, blockCoord.n()};
            int64_t gmDstOffset = params.layoutC.GetOffset(dstOffset);
            auto gmTileD = gmRemotePeer[gmDstOffset];
            // Per-row 1D DataCopy for the combine write (as the C2 load): stride-descriptor GVA writes are unreliable.
            for (int32_t rr = 0; rr < lenData; ++rr) {
                DataCopy(gmTileD[rr * params.n2], ubD[(tileOffset + rr) * n0], actualBlockShape.n());
            }
            tileOffset += lenData;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(event_id);
    }

private:
    Params params;
    AscendC::LocalTensor<ElementC> ubCList[UB_STAGES];
    AscendC::LocalTensor<ElementD> ubDList[UB_STAGES];
    AscendC::LocalTensor<float> ubFp32List[UB_STAGES];
    AscendC::LocalTensor<float> scaleUbList[UB_STAGES];
    int32_t source_scale_offset[UB_STAGES];

    int32_t max_len = 8 * 32 / 4 * 128;
    int32_t n0;
    bool is_ping = false;

    CopyScaleGmToUb copyScaleGmToUb;
    AscendC::GlobalTensor<int32_t> tokenPerExpert;
    Layout3D tokenPerExpertLayout;
};

// MX fp8 combine epilogue: pure split-and-push of dequantized fp16 gmC2; same rank split and remote-GVA writes as
// the per-token dequant epilogue.
template <uint32_t UB_STAGES_, class CType_, class LayoutPerTokenScale_, class DType_, class TileCopy_>
class BlockEpilogue<EpilogueAtlasA2Copy<UB_STAGES_>, CType_, Gemm::GemmType<float, LayoutPerTokenScale_>, DType_,
                    TileCopy_>
{
public:
    using DispatchPolicy = EpilogueAtlasA2Copy<UB_STAGES_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;

    // Data infos
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = LayoutPerTokenScale_;
    using ElementD = typename DType_::Element;
    using LayoutD = typename DType_::Layout;

    using CopyGmToUbC = typename TileCopy_::CopyGmToUbC;

    struct Params {
        __gm__ int32_t *ptrTokenPerExpert{nullptr};
        int32_t EP;
        int32_t expertPerRank;
        int32_t n2;
        LayoutC layoutC;
        int32_t n0;
        int32_t rank;
        uint64_t *remoteCombineGva;
        __gm__ int32_t *planEntrySrcCnt{nullptr};
        __gm__ int32_t *planEntrySrcOff{nullptr};
        int32_t planLen{0};
        // Optional per-destination rows for the current combine work (one expert): the caller clears it before
        // the group and dumps it after the group (nullptr disables the record).
        uint32_t *groupRowsByRank{nullptr};
        CATLASS_DEVICE
        Params() {
        };
        CATLASS_DEVICE
        Params(int32_t EP_, int32_t expertPerRank_, int32_t rank_, __gm__ int32_t *ptrTokenPerExpert_, LayoutC layoutC_,
               int32_t n2_, int32_t n0_, uint64_t *remoteCombineGva_, __gm__ int32_t *planEntrySrcCnt_,
               __gm__ int32_t *planEntrySrcOff_, int32_t planLen_)
            : ptrTokenPerExpert(ptrTokenPerExpert_),
              EP(EP_),
              expertPerRank(expertPerRank_),
              rank(rank_),
              layoutC(layoutC_),
              n2(n2_),
              n0(n0_),
              remoteCombineGva(remoteCombineGva_),
              planEntrySrcCnt(planEntrySrcCnt_),
              planEntrySrcOff(planEntrySrcOff_),
              planLen(planLen_)
        {}
    };

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> const &resource, Params const &params = Params{}) : params(params)
    {
        n0 = params.n0;
        size_t ubOffset = 0;
        for (int32_t i = 0; i < 2; i++) {
            ubCList[i] = resource.ubBuf.template GetBufferByByte<ElementC>(ubOffset);
            ubOffset += max_len * sizeof(ElementC);
            ubDList[i] = resource.ubBuf.template GetBufferByByte<ElementD>(ubOffset);
            ubOffset += max_len * sizeof(ElementD);
            ubFp32List[i] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
            ubOffset += max_len * sizeof(float);
        }
        tokenPerExpert.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrTokenPerExpert));
        tokenPerExpertLayout = Layout3D(AlignUp(params.EP * params.expertPerRank, 128), params.expertPerRank);
        is_ping = true;
    }

    CATLASS_DEVICE
    void Finalize()
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    }
    CATLASS_DEVICE
    ~BlockEpilogue() {}

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementC> const &gmC,
                    AscendC::GlobalTensor<ElementPerTokenScale> const &gmPerTokenScale, GemmCoord &blockCoord,
                    GemmCoord &actualBlockShape, int32_t groupIdx, int32_t preSrcExpertSum,
                    AscendC::GlobalTensor<int32_t> eprCumsum)
    {
        // MX fp8: gmC2 rows are already dequantized; the perTokenScale2 tensor does not exist in this mode.
        (void)gmPerTokenScale;
        is_ping = !is_ping;
        auto event_id = is_ping ? EVENT_ID0 : EVENT_ID1;

        auto &ubC = ubCList[is_ping];
        auto &ubD = ubDList[is_ping];
        int32_t gmCOffset = preSrcExpertSum * params.n2 + blockCoord.m() * params.n2 + blockCoord.n();
        auto gmTileC = gmC[gmCOffset];
        auto &ubCFp32 = ubFp32List[is_ping];

        // C2 load: the tile's rows sit n2 apart in C2 and n0 apart in UB, so one 2D stride copy covers the whole tile
        // instead of one 512B DMA per row (that loop runs at ~79ns/instruction and was the bulk of COMBINE).
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(event_id);
        const int32_t rowElems = actualBlockShape.n();
        if (((rowElems * static_cast<int32_t>(sizeof(ElementC))) & 31) == 0) {
            const uint32_t rowBytes = static_cast<uint32_t>(rowElems) * sizeof(ElementC);
            const uint32_t srcGap = static_cast<uint32_t>((params.n2 - rowElems) * sizeof(ElementC));
            const uint32_t dstGap = static_cast<uint32_t>((n0 - rowElems) * sizeof(ElementC));
            AscendC::DataCopyParams tileParams{static_cast<uint16_t>(actualBlockShape.m()),
                                               static_cast<uint16_t>(rowBytes >> 5),
                                               static_cast<uint16_t>(srcGap >> 5),
                                               static_cast<uint16_t>(dstGap >> 5)};
            DataCopy(ubC, gmTileC, tileParams);
        } else {
            for (int32_t rr = 0; rr < actualBlockShape.m(); ++rr) {
                DataCopy(ubC[rr * n0], gmTileC[rr * params.n2], rowElems);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(event_id);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(event_id);
        AscendC::Cast(ubCFp32, ubC, AscendC::RoundMode::CAST_NONE, actualBlockShape.m() * n0);
        // Release ubC to the next round's MTE2 load; do NOT wait this V_MTE2 flag (single-consumer) or it starves.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(event_id);

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(event_id);
        AscendC::Cast(ubD, ubCFp32, AscendC::RoundMode::CAST_RINT, actualBlockShape.m() * n0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(event_id);

        int32_t lenTile = actualBlockShape.m();
        int32_t stTile = blockCoord.m();
        int32_t edTile = stTile + lenTile;
        int32_t preSumRankInExpert = 0;
        int32_t tileOffset = 0;

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(event_id);
        for (int32_t dstEpIdx = 0; dstEpIdx < params.EP; dstEpIdx++) {
            int32_t lenRankInExpert = 0;
            int32_t dstExpertOffset = 0;
            if (params.planLen > 0) {
                lenRankInExpert = params.planEntrySrcCnt[groupIdx * params.EP + dstEpIdx];
                dstExpertOffset = params.planEntrySrcOff[groupIdx * params.EP + dstEpIdx];
            } else {
                lenRankInExpert = tokenPerExpert(tokenPerExpertLayout(dstEpIdx, params.rank, groupIdx));
                dstExpertOffset = eprCumsum(dstEpIdx * params.expertPerRank + groupIdx);
            }
            int32_t stRankInExpert = preSumRankInExpert;
            int32_t edRankInExpert = stRankInExpert + lenRankInExpert;
            preSumRankInExpert += lenRankInExpert;
            if (stRankInExpert >= edTile) {
                break;
            } else if (edRankInExpert <= stTile) {
                continue;
            }
            int32_t stData = max(stRankInExpert, stTile);
            int32_t edData = min(edRankInExpert, edTile);
            uint32_t lenData = edData - stData;
            if (lenData <= 0) {
                continue;
            }
            if (params.groupRowsByRank != nullptr) {
                params.groupRowsByRank[dstEpIdx] += lenData;
            }

            uint32_t dstOffsetInExpert = 0;
            if (stTile > stRankInExpert) {
                dstOffsetInExpert = stTile - stRankInExpert;
            }
            // Write directly to remote rank's local combine workspace via published GVA.
            AscendC::GlobalTensor<ElementD> gmRemotePeer;
            __gm__ void *dstPeermemPtr = reinterpret_cast<__gm__ void *>(params.remoteCombineGva[dstEpIdx]);
            gmRemotePeer.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD *>(dstPeermemPtr));
            MatrixCoord dstOffset{dstOffsetInExpert + dstExpertOffset, blockCoord.n()};
            int64_t gmDstOffset = params.layoutC.GetOffset(dstOffset);
            auto gmTileD = gmRemotePeer[gmDstOffset];
            // One 2D stride copy per destination rank instead of a 512B DMA per row: the row loop issues up to
            // lenData instructions per tile (~79ns each) and dominated COMBINE across n2/N tiles per row.
            const int32_t dRowElems = actualBlockShape.n();
            if (((dRowElems * static_cast<int32_t>(sizeof(ElementD))) & 31) == 0) {
                const uint32_t dRowBytes = static_cast<uint32_t>(dRowElems) * sizeof(ElementD);
                const uint32_t dSrcGap = static_cast<uint32_t>((n0 - dRowElems) * sizeof(ElementD));
                const uint32_t dDstGap = static_cast<uint32_t>((params.n2 - dRowElems) * sizeof(ElementD));
                AscendC::DataCopyParams writeParams{static_cast<uint16_t>(lenData),
                                                    static_cast<uint16_t>(dRowBytes >> 5),
                                                    static_cast<uint16_t>(dSrcGap >> 5),
                                                    static_cast<uint16_t>(dDstGap >> 5)};
                DataCopy(gmTileD, ubD[tileOffset * n0], writeParams);
            } else {
                for (int32_t rr = 0; rr < lenData; ++rr) {
                    DataCopy(gmTileD[rr * params.n2], ubD[(tileOffset + rr) * n0], actualBlockShape.n());
                }
            }
            tileOffset += lenData;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(event_id);
    }

private:
    Params params;
    AscendC::LocalTensor<ElementC> ubCList[UB_STAGES];
    AscendC::LocalTensor<ElementD> ubDList[UB_STAGES];
    AscendC::LocalTensor<float> ubFp32List[UB_STAGES];

    static constexpr int32_t max_len = 8 * 32 / 4 * 128;
    static_assert(2 * max_len * (sizeof(ElementC) + sizeof(ElementD) + sizeof(float)) <=
                  zbal::dfc::DFC_RELAY_UB_OFFSET);
    int32_t n0;
    bool is_ping = false;

    AscendC::GlobalTensor<int32_t> tokenPerExpert;
    Layout3D tokenPerExpertLayout;
};
}  // namespace Catlass::Epilogue::Block
#endif  // BLOCK_EPILOGUE_PERTOKEN_INT8_DEQUANT_HPP
