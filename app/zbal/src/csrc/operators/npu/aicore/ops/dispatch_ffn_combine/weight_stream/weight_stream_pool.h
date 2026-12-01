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

/* Placeholder (empty): host-side weight pool for the prefill offload streamed
 * weights - slab allocation with HBM budget check, ready/release state machine
 * and batch-ahead prefetch scheduling. Prefill only; nothing includes this
 * header yet.
 */

#ifndef ZBAL_DFC_WEIGHT_STREAM_POOL_H
#define ZBAL_DFC_WEIGHT_STREAM_POOL_H

namespace ZbalCam {

struct WeightStreamPool {};  // intentionally empty

}  // namespace ZbalCam

#endif  // ZBAL_DFC_WEIGHT_STREAM_POOL_H
