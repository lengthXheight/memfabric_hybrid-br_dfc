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
#ifndef ZBAL_DFC_COMBINE_FLAG_BANK_HPP
#define ZBAL_DFC_COMBINE_FLAG_BANK_HPP

#include "kernel_operator.h"
#include "const_args.hpp"

namespace Catlass::Gemm::Kernel {

class DfcCombineFlagBank {
public:
    // AIC: wait for five credits only when the next set would exceed the window.
    __aicore__ inline void Set()
    {
        const uint32_t stripe = round_++ % DFC_COMBINE_BANK_PAIRS;
        if (pending_[stripe] == DFC_COMBINE_CREDITS) {
            AscendC::CrossCoreWaitFlag<0x2>(DFC_COMBINE_BANK_IDS[stripe][1]);
            pending_[stripe] -= DFC_COMBINE_ACK_INTERVAL;
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(DFC_COMBINE_BANK_IDS[stripe][0]);
        ++pending_[stripe];
    }

    // AIV: both subblocks consume the same stripe. Their paired sets return one ACK to the AIC.
    __aicore__ inline void Wait()
    {
        const uint32_t stripe = round_++ % DFC_COMBINE_BANK_PAIRS;
        AscendC::CrossCoreWaitFlag<0x2>(DFC_COMBINE_BANK_IDS[stripe][0]);
        if (++pending_[stripe] == DFC_COMBINE_ACK_INTERVAL) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(DFC_COMBINE_BANK_IDS[stripe][1]);
            pending_[stripe] = 0;
        }
    }

    // AIC: every complete interval produces an ACK, even if the credits were never needed.
    __aicore__ inline void DrainAcks()
    {
        for (uint32_t stripe = 0; stripe < DFC_COMBINE_BANK_PAIRS; ++stripe) {
            while (pending_[stripe] >= DFC_COMBINE_ACK_INTERVAL) {
                AscendC::CrossCoreWaitFlag<0x2>(DFC_COMBINE_BANK_IDS[stripe][1]);
                pending_[stripe] -= DFC_COMBINE_ACK_INTERVAL;
            }
        }
    }

private:
    uint32_t round_{0};
    // Per-core state: sets outstanding against the AIC credit window, waits since the last ACK on each AIV.
    uint32_t pending_[DFC_COMBINE_BANK_PAIRS]{};
};

} // namespace Catlass::Gemm::Kernel

#endif
