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
#include "zbal_sma.h"
#include "dl_cann_api.h"
#include "zbal_sma_device_info.h"

using namespace zbal::underapi;

namespace zbal {
namespace sma {

SecondaryMemoryAllocator::SecondaryMemoryAllocator() {}

void SecondaryMemoryAllocator::add_allocated_block(device::DeviceBlock *block)
{
    std::lock_guard<std::mutex> lock(mutex_);
    allocated_blocks_[block->ptr_] = block;
}

device::DeviceBlock *SecondaryMemoryAllocator::get_allocated_block(void *ptr, bool remove)
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = allocated_blocks_.find(ptr);
    if (it == allocated_blocks_.end()) {
        return nullptr;
    }
    device::DeviceBlock *block = it->second;
    if (remove) {
        allocated_blocks_.erase(it);
    }
    return block;
}

bool SecondaryMemoryAllocator::initialized()
{
    return !device_allocator_.empty();
}

void SecondaryMemoryAllocator::cleanEvent()
{
    int count = static_cast<int>(device_allocator_.size());
    for (int i = 0; i < count; i++) {
        device_allocator_[i]->releaseAndFreeEvents();
    }
}

bool SecondaryMemoryAllocator::checkBlockIsSafe(const c10::DataPtr &ptr)
{
    if (!ptr.get()) {
        return true;
    }

    device::DeviceBlock *block = get_allocated_block(ptr.get());
    ZBAL_ASSERT_S(block != nullptr, "No allocated block can be found", Z_INVALID_PTR);
    return block->is_safe_;
}

void SecondaryMemoryAllocator::markAllBlockUnsafe(int device)
{
    return device_allocator_[device]->markAllBlockUnsafe();
}

void SecondaryMemoryAllocator::updateBlockToSafe(const c10::DataPtr &ptr)
{
    if (!ptr.get()) {
        return;
    }

    device::DeviceBlock *block = get_allocated_block(ptr.get());
    ZBAL_ASSERT_S(block != nullptr, "No allocated block can be found", Z_INVALID_PTR);
    if (!block->is_safe_) {
        ZBAL_LOG_INFO("Triggers to refresh the data of the unsafe memory block and remove the unsafe flag");
    }
    block->is_safe_ = true;
}

void SecondaryMemoryAllocator::assertValidDevice(int device)
{
    const auto device_num = device_allocator_.size();
    ZBAL_CHECK_S(0 <= device && device < static_cast<int64_t>(device_num), "Invalid device argument ", device,
                 ": did you call init?");
}

ZResult SecondaryMemoryAllocator::Initialize(zbal_allocator_options_t *options, int32_t device_count) noexcept
{
    (void)options;
    int size = static_cast<int>(device_allocator_.size());
    if (size < device_count) {
        device_allocator_.resize(device_count);
        for (auto i = size; i < device_count; ++i) {
            device_allocator_[i] = std::make_unique<device::DeviceSMACachingAllocator>();
            // support outside callback later
            auto &observer = device::DeviceInfoObserver::getInstance();
            auto trace_cb = [&observer](device::TraceAction action, int64_t addr, size_t size, aclrtStream stream,
                                        int device) { observer.recordTrace(action, addr, size, stream, device); };

            auto snapshot_cb = [&observer](const std::vector<const device::DeviceBlock *> &blocks, int dev) {
                observer.takeSnapshot(blocks, dev);
            };

            device_allocator_[i]->attachSnapShotObserver(trace_cb, snapshot_cb);
        }
    }
    return Z_OK;
}

ZResult SecondaryMemoryAllocator::Allocate(void **devPtr, int device, size_t size, aclrtStream stream) noexcept
{
    assertValidDevice(device);
    device::DeviceBlock *block = device_allocator_[device]->malloc(device, size, stream);

    // malloc returns null once every attempt failed; dereferencing it here is the crash this API used to
    // produce. Report the request and let the caller (sma_malloc -> torch_npu) raise its own OOM.
    if (block == nullptr) {
        ZBAL_LOG_ERROR("SecondaryMemoryAllocator: allocate failed, device="
                        << device << ", size=" << size << " bytes, stream="
                        << reinterpret_cast<uintptr_t>(stream));
        return Z_ERROR_ALLOC;
    }

    add_allocated_block(block);
    *devPtr = static_cast<void *>(block->ptr_);

    return Z_OK;
}

ZResult SecondaryMemoryAllocator::Free(void *ptr) noexcept
{
    if (!ptr) {
        return Z_INVALID_PTR;
    }
    device::DeviceBlock *block = get_allocated_block(ptr, true);
    if (!block) {
        ZBAL_LOG_WARN("invalid device pointer: " << ptr);
        return Z_INVALID_PTR;
    }
    device_allocator_[block->deviceId_]->free(block);

    return Z_OK;
}

ZResult SecondaryMemoryAllocator::AllocateStatic(void **devPtr, int device, size_t size) noexcept
{
    assertValidDevice(device);
    void *ptr = device_allocator_[device]->heapAllocateStatic(size);
    if (ptr == nullptr) {
        // torch_npu reports such a failure as "device out of memory" with the device-wide free
        // count, so log the pool's own numbers: that is what actually ran out.
        size_t used = 0;
        size_t total = 0;
        if (device_allocator_[device]->isHeapInited()) {
            GetHeapState(used, total, device);
        }
        ZBAL_LOG_ERROR("pool heap allocation failed, device="
                       << device << ", size=" << size << " bytes, used=" << used << " bytes, capacity=" << total
                       << " bytes (heap not initialized or pool exhausted)");
        return Z_ERROR_ALLOC;
    }
    *devPtr = ptr;
    return Z_OK;
}

ZResult SecondaryMemoryAllocator::FreeStatic(void *ptr) noexcept
{
    if (ptr == nullptr) {
        return Z_INVALID_PTR;
    }
    // The pluggable free path carries no device and the heaps are per device, so probe them.
    for (auto &allocator : device_allocator_) {
        if (allocator != nullptr && allocator->heapReleaseStatic(ptr) == 0) {
            return Z_OK;
        }
    }
    ZBAL_LOG_ERROR("pointer " << ptr << " does not belong to any pool heap");
    return Z_INVALID_PTR;
}

ZResult SecondaryMemoryAllocator::EmptyCache(bool check_error)
{
    ZBAL_LOG_DEBUG("Begin empty cache with check_error = " << check_error);
    int32_t current_device = 0;
    if (check_error) {
        ZBAL_CHECK_S(c10_npu::GetDevice(&current_device) == ACL_SUCCESS, Z_RT_ERROR);
    } else {
        c10_npu::GetDevice(&current_device);
    }

    int device_count = static_cast<int>(device_allocator_.size());
    for (int device_idx = 0; device_idx < device_count; device_idx++) {
        // use getUsedDevice to tell which device is used, otherwise will cause one rank take all device use case?
        if (device_allocator_[device_idx]->isHeapInited()) {
            if (check_error) {
                ZBAL_CHECK_S(c10_npu::SetDevice(device_idx) == ACL_SUCCESS, Z_RT_ERROR);
            } else {
                c10_npu::SetDevice(device_idx);
            }
            device_allocator_[device_idx]->emptyCache(device_idx, check_error);
        }
    }
    if (check_error) {
        ZBAL_CHECK_S(c10_npu::MaybeSetDevice(current_device) == ACL_SUCCESS, Z_RT_ERROR);
    } else {
        c10_npu::MaybeSetDevice(current_device);
    }
    ZBAL_LOG_DEBUG("End empty cache with check_error = " << check_error);

    return Z_OK;
}

ZResult SecondaryMemoryAllocator::RecordStream(void *ptr, c10_npu::NPUStream stream)
{
    // Empty tensor's storage().data() might be a null ptr. As there is no
    // blocks associated with those tensors, it is fine to do nothing here.
    if (!ptr) {
        return Z_ERROR;
    }

    device::DeviceBlock *block = get_allocated_block(ptr);
    // block must not be null reaching here
    ZBAL_ASSERT_S(block != nullptr, "No allocated block can be found");
    device_allocator_[block->deviceId_]->recordStream(block, stream);

    return Z_OK;
}

ZResult SecondaryMemoryAllocator::EraseStream(void *ptr, c10_npu::NPUStream stream)
{
    if (!ptr) {
        return Z_ERROR;
    }

    device::DeviceBlock *block = get_allocated_block(ptr);
    if (!block) {
        ZBAL_LOG_ERROR("invalid device pointer: " << ptr);
        return Z_INVALID_PTR;
    }

    if (block->stream_ != c10_npu::getCurrentNPUStream(block->deviceId_).stream(false)) {
        // If the Stream applying for tensor block different from
        // the stream of submiting event wait task in HCCL synchronize()
        // method, the recordSteam can not be erased.
        // New tensor creation may use the block before HCCL op is complete.
        return Z_ERROR;
    }

    device_allocator_[block->deviceId_]->eraseStream(block, stream);

    return Z_OK;
}

ZResult SecondaryMemoryAllocator::BeginAllocateToPool(int device, c10_npu::MempoolId_t mempool_id,
                                                      std::function<bool(aclrtStream)> filter)
{
    assertValidDevice(device);
    device_allocator_[device]->beginAllocateToPool(mempool_id, filter);
    return Z_OK;
}

ZResult SecondaryMemoryAllocator::EndAllocateToPool(int device, c10_npu::MempoolId_t mempool_id)
{
    assertValidDevice(device);
    device_allocator_[device]->endAllocateToPool(mempool_id);
    return Z_OK;
}

ZResult SecondaryMemoryAllocator::ReleasePool(int device, c10_npu::MempoolId_t mempool_id)
{
    assertValidDevice(device);
    device_allocator_[device]->releasePool(mempool_id);
    return Z_OK;
}

DeviceStats SecondaryMemoryAllocator::GetDeviceStats(int device)
{
    assertValidDevice(device);
    return device_allocator_[device]->getStats();
}

ZResult SecondaryMemoryAllocator::ResetAccumulatedStats(int device)
{
    assertValidDevice(device);
    device_allocator_[device]->resetAccumulatedStats();
    return Z_OK;
}

ZResult SecondaryMemoryAllocator::ResetPeakStats(int device)
{
    assertValidDevice(device);
    device_allocator_[device]->resetPeakStats();
    return Z_OK;
}

ZResult SecondaryMemoryAllocator::GetHeapState(size_t &in_used_size, size_t &total_size, int device)
{
    assertValidDevice(device);
    in_used_size = zbal::sma::SecondaryMemoryAllocator::GetInstance()->device_allocator_[device]->getHeapInUsedSize();
    total_size = zbal::sma::SecondaryMemoryAllocator::GetInstance()->device_allocator_[device]->getHeapTotalSize();
    return Z_OK;
}

ZResult SecondaryMemoryAllocator::SnapShot(zbal::sma::device::SnapshotDeviceInfo &device_info, int device)
{
    assertValidDevice(device);

    // take snapshot
    device_allocator_[device]->snapshot(device);
    // export snapshot + history
    auto record_info = zbal::sma::device::DeviceInfoObserver::getInstance().dumpSnapshot(device);

    device_info.seg_infos_.insert(device_info.seg_infos_.end(), record_info.seg_infos_.begin(),
                                  record_info.seg_infos_.end());
    device_info.trace_infos_.insert(device_info.trace_infos_.end(), record_info.trace_infos_.begin(),
                                    record_info.trace_infos_.end());

    return Z_OK;
}

} // namespace sma
} // namespace zbal

extern "C" {
ZBAL_API void *sma_malloc(size_t size, int device, aclrtStream stream)
{
    void *ptr = nullptr;
    if (size == 0) {
        return ptr;
    }
    if (zbal::sma::SMAConfig::static_pool_mode()) {
        // Pool-only mode: each pool tensor is allocated once and freed at load end or teardown, so there is
        // no reuse to cache; hand out one aligned heap slice and skip the size-class padding.
        if (zbal::sma::SecondaryMemoryAllocator::GetInstance()->AllocateStatic(&ptr, device, size) != zbal::Z_OK) {
            return nullptr;
        }
        return ptr;
    }
    // torch_npu reads a null return as its own out-of-memory condition, so a failed pool allocation must stay
    // null here instead of being reported as a successful (null) pointer.
    zbal::ZResult result = zbal::sma::SecondaryMemoryAllocator::GetInstance()->Allocate(&ptr, device, size, stream);
    if (result != zbal::Z_OK) {
        ZBAL_LOG_ERROR("sma_malloc: allocation failed, device="
                        << device << ", size=" << size << " bytes, result=" << result);
        return nullptr;
    }
    return ptr;
}

ZBAL_API void sma_free(void *ptr, size_t size, int device, aclrtStream stream)
{
    (void)size;
    (void)device;
    (void)stream;
    if (zbal::sma::SMAConfig::static_pool_mode()) {
        (void)zbal::sma::SecondaryMemoryAllocator::GetInstance()->FreeStatic(ptr);
        return;
    }
    zbal::sma::SecondaryMemoryAllocator::GetInstance()->Free(ptr);
}

ZBAL_API void sma_init(int device_count)
{
    zbal::sma::SecondaryMemoryAllocator::GetInstance()->Initialize(nullptr, device_count);
}

ZBAL_API void sma_empty_cache(bool check_error)
{
    if (zbal::sma::SMAConfig::static_pool_mode()) {
        return; // nothing is cached in pool-only mode
    }
    zbal::sma::SecondaryMemoryAllocator::GetInstance()->EmptyCache(check_error);
}

ZBAL_API void sma_record_stream(void *ptr, c10_npu::NPUStream stream)
{
    if (zbal::sma::SMAConfig::static_pool_mode()) {
        return; // pool slices are never recycled, so a cross-stream use needs no dependency record
    }
    zbal::sma::SecondaryMemoryAllocator::GetInstance()->RecordStream(ptr, stream);
}

ZBAL_API void sma_erase_stream(void *ptr, c10_npu::NPUStream stream)
{
    if (zbal::sma::SMAConfig::static_pool_mode()) {
        return; // mirrors sma_record_stream: no records exist to erase
    }
    zbal::sma::SecondaryMemoryAllocator::GetInstance()->EraseStream(ptr, stream);
}

ZBAL_API void sma_begin_allocate_to_pool(int device, c10_npu::MempoolId_t mempool_id,
                                         std::function<bool(aclrtStream)> filter)
{
    zbal::sma::SecondaryMemoryAllocator::GetInstance()->BeginAllocateToPool(device, mempool_id, filter);
}

ZBAL_API void sma_end_allocate_to_pool(int device, c10_npu::MempoolId_t mempool_id)
{
    zbal::sma::SecondaryMemoryAllocator::GetInstance()->EndAllocateToPool(device, mempool_id);
}

ZBAL_API void sma_release_pool(int device, c10_npu::MempoolId_t mempool_id)
{
    zbal::sma::SecondaryMemoryAllocator::GetInstance()->ReleasePool(device, mempool_id);
}

ZBAL_API DeviceStats sma_get_device_stats(int device)
{
    return zbal::sma::SecondaryMemoryAllocator::GetInstance()->GetDeviceStats(device);
}

ZBAL_API void *sma_get_base_addr(int device)
{
    int device_i = 0;
    if (device < 0)
        c10_npu::GetDevice(&device_i);
    else
        device_i = device;
    return zbal::sma::SecondaryMemoryAllocator::GetInstance()->device_allocator_[device_i]->getHeapBase();
}

ZBAL_API void sma_init_heap(void *base_ptr, uint64_t local_mem_size)
{
    int device = 0;
    c10_npu::GetDevice(&device);

    if (static_cast<size_t>(device) >= zbal::sma::SecondaryMemoryAllocator::GetInstance()->device_allocator_.size()) {
        ZBAL_LOG_ERROR("try to init mem heap but allocator is not inited, switch allocator first!");
        return;
    }

    if (!zbal::sma::SecondaryMemoryAllocator::GetInstance()->device_allocator_[device]->isHeapInited()) {
        void *symm_base_addr_ = base_ptr;
        zbal::sma::SecondaryMemoryAllocator::GetInstance()->device_allocator_[device]->setMemHeapPool(symm_base_addr_,
                                                                                                      local_mem_size);
    } else {
        ZBAL_LOG_WARN("re-entrance into sma init, skip this time init");
    }
}

ZBAL_API void sma_get_heap_stats(size_t &in_used_size, size_t &total_size, int device)
{
    int device_i = 0;
    if (device < 0)
        c10_npu::GetDevice(&device_i);
    else
        device_i = device;

    if (static_cast<size_t>(device_i) < zbal::sma::SecondaryMemoryAllocator::GetInstance()->device_allocator_.size() &&
        zbal::sma::SecondaryMemoryAllocator::GetInstance()->device_allocator_[device_i]->isHeapInited()) {
        zbal::sma::SecondaryMemoryAllocator::GetInstance()->GetHeapState(in_used_size, total_size, device_i);
    } else {
        ZBAL_LOG_ERROR("heap on target device is not inited, no stats now");
    }
}

ZBAL_API void sma_get_heap_peak(size_t &in_peak_size, int device)
{
    int device_i = 0;
    if (device < 0)
        c10_npu::GetDevice(&device_i);
    else
        device_i = device;

    if (static_cast<size_t>(device_i) < zbal::sma::SecondaryMemoryAllocator::GetInstance()->device_allocator_.size() &&
        zbal::sma::SecondaryMemoryAllocator::GetInstance()->device_allocator_[device_i]->isHeapInited()) {
        in_peak_size =
            zbal::sma::SecondaryMemoryAllocator::GetInstance()->device_allocator_[device_i]->getHeapPeakUsedSize();
    } else {
        ZBAL_LOG_ERROR("heap on target device is not inited, no peak stats now");
    }
}
} // extern C

void sma_record_memory_history(std::optional<std::string> enabled, int64_t max_entries)
{
    if (enabled) {
        if (!(enabled == "state" || enabled == "all")) {
            ZBAL_ASSERT_S(false, "sma snapshot expected enabled to be 'state' or 'all'");
        }
    }
    max_entries = (enabled && *enabled == "all") ? -1 : max_entries;
    zbal::sma::device::DeviceInfoObserver::getInstance().recordHistory(enabled.has_value(), max_entries);
}
