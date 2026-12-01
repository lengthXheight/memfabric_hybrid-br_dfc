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

// Chunk geometry of the SwiGLU release gates: the AIC side that retires GMM1 chunks and the AIV epilogue that
// consumes them must agree on the count and on where one chunk ends. Include after catlass, so the layout helper
// below keeps its device qualifier.
#ifndef ZBAL_DFC_SWIGLU_CHUNKS_HPP
#define ZBAL_DFC_SWIGLU_CHUNKS_HPP

#include "zbal_dfc_layout.h"
#include "dispatch_ffn_combine_kernel/utils/common/const_args.hpp"

// The host sizes the SwiGLU-chunk counters from its own copy of the chunk count; keep them equal at compile time.
static_assert(DFC_SWIGLU_CHUNKS == zbal::dfc::DFC_SWIGLU_DONE_CHUNKS,
              "SwiGLU chunk count must match the host tiling copy");

// Even chunk count (rounded down, at least 1) so chunk count/2 ends exactly on the row median.
CATLASS_DEVICE inline uint32_t SwiGLUChunkCount(uint32_t groups)
{
    if (groups < 2) {
        return 1;
    }
    uint32_t n = groups < DFC_SWIGLU_CHUNKS ? groups : DFC_SWIGLU_CHUNKS;
    if (n > 2 && (n & 1u) != 0) {
        --n;
    }
    return n;
}

// True when the group just retired reaches the next unreleased chunk boundary; duplicates release the same group.
CATLASS_DEVICE inline bool SwiGLURelease(uint32_t (&bounds)[DFC_SWIGLU_CHUNKS], uint32_t n, uint32_t groupDone,
                                         uint32_t &cursor)
{
    if (cursor + 1 >= n || groupDone < bounds[cursor]) {
        return false;
    }
    ++cursor;
    return true;
}

#endif  // ZBAL_DFC_SWIGLU_CHUNKS_HPP
