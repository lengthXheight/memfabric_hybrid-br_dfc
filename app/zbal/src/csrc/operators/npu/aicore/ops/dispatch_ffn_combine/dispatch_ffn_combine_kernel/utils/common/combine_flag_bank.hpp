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

#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
class DfcCombineFlagBank {
public:
    __aicore__ inline void Set()
    {
        if (pending_ == kWindow) {
            WaitAck();
        }
        const uint16_t id = NextDataId();
        AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(id);
        AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(id + kSubblockOffset));
        ++pending_;
    }

    __aicore__ inline void Wait()
    {
        AscendC::CrossCoreWaitFlag<0x4, PIPE_S>(NextDataId());
        if (++pending_ == DFC_COMBINE_ACK_INTERVAL) {
            AscendC::CrossCoreSetFlag<0x4, PIPE_S>(kAckId);
            pending_ = 0;
        }
    }

    __aicore__ inline void DrainAcks()
    {
        while (pending_ >= DFC_COMBINE_ACK_INTERVAL) {
            WaitAck();
        }
    }

private:
    // The first five mode-4 lanes are below the GMM1/Shared SwiGLU IDs in every tiling layout.
    static constexpr uint32_t kDataLanes = 5;
    // This keeps both the forward counters and each subblock's reverse counter below 15.
    static constexpr uint32_t kWindow = kDataLanes * DFC_COMBINE_CREDITS;
    static_assert(kWindow / DFC_COMBINE_ACK_INTERVAL <= DFC_COMBINE_CREDITS);
    static_assert(kWindow % DFC_COMBINE_ACK_INTERVAL == 0);
    // Dispatch and the other AIV-to-AIC boundaries only use the lane table (IDs 0–13).
    static constexpr uint16_t kAckId = 14;
    static constexpr uint16_t kSubblockOffset = 16;

    __aicore__ inline uint16_t NextDataId()
    {
        return DFC_MODE4_LANE_IDS[round_++ % kDataLanes];
    }

    __aicore__ inline void WaitAck()
    {
        AscendC::CrossCoreWaitFlag<0x4, PIPE_S>(kAckId);
        AscendC::CrossCoreWaitFlag<0x4, PIPE_S>(static_cast<uint16_t>(kAckId + kSubblockOffset));
        pending_ -= DFC_COMBINE_ACK_INTERVAL;
    }

    uint32_t round_{0};
    uint32_t pending_{0}; // AIC: credits in use. AIV: waits since the last ACK.
};
#endif

} // namespace Catlass::Gemm::Kernel

#endif
