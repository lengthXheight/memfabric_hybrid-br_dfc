/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
*/
#include "kernel_operator.h"
#include "smem_shm_aicore_base_api.h"
#include "smem_shm_aicore_base_udma.h"
#include "shm_udma_test_dev.h"

constexpr uint32_t MESSAGE_SIZE = 64;
constexpr uint32_t UDMA_QP_IDX = 0;
constexpr uint32_t SHMEM_ID = 0;

// AIV-UDMA write test: each rank writes its own data to every peer's buffer.
// Layout per rank: [myRank * heapSize + myRank * MESSAGE_SIZE] holds local data;
// peer i's receive slot is at [i * heapSize + myRank * MESSAGE_SIZE].
extern "C" __global__ __aicore__ void shm_udma_write_test(GM_ADDR gva, uint64_t heapSize)
{
    auto myRank = smem_shm_get_global_rank(SHMEM_ID);
    auto totalRank = smem_shm_get_global_rank_size(SHMEM_ID);
    auto *localAddr = reinterpret_cast<__gm__ uint8_t *>(
        reinterpret_cast<uint64_t>(gva) + myRank * heapSize + myRank * MESSAGE_SIZE);
    for (uint32_t peer = 0; peer < totalRank; peer++) {
        if (peer == myRank) {
            continue;
        }
        auto *peerAddr = reinterpret_cast<__gm__ uint8_t *>(
            reinterpret_cast<uint64_t>(gva) + peer * heapSize + myRank * MESSAGE_SIZE);
        smem_shm_udma_write(SHMEM_ID, peerAddr, localAddr, peer, UDMA_QP_IDX, MESSAGE_SIZE);
        smem_shm_udma_quiet(SHMEM_ID, static_cast<int32_t>(peer));
    }
}

void shm_udma_write_test_do(void *stream, uint8_t *gva, uint64_t heapSize)
{
    shm_udma_write_test<<<1, nullptr, stream>>>(gva, heapSize);
}

// AIV-UDMA read test: each rank reads data from every peer's buffer into its own.
// For READ: remoteAddr = src (peer's slot), localAddr = dst (my slot).
extern "C" __global__ __aicore__ void shm_udma_read_test(GM_ADDR gva, uint64_t heapSize)
{
    auto myRank = smem_shm_get_global_rank(SHMEM_ID);
    auto totalRank = smem_shm_get_global_rank_size(SHMEM_ID);
    auto *localAddr = reinterpret_cast<__gm__ uint8_t *>(
        reinterpret_cast<uint64_t>(gva) + myRank * heapSize + myRank * MESSAGE_SIZE);
    for (uint32_t peer = 0; peer < totalRank; peer++) {
        if (peer == myRank) {
            continue;
        }
        auto *peerAddr = reinterpret_cast<__gm__ uint8_t *>(
            reinterpret_cast<uint64_t>(gva) + peer * heapSize + peer * MESSAGE_SIZE);
        smem_shm_udma_read(SHMEM_ID, localAddr, peerAddr, peer, UDMA_QP_IDX, MESSAGE_SIZE);
        smem_shm_udma_quiet(SHMEM_ID, static_cast<int32_t>(peer));
    }
}

void shm_udma_read_test_do(void *stream, uint8_t *gva, uint64_t heapSize)
{
    shm_udma_read_test<<<1, nullptr, stream>>>(gva, heapSize);
}
