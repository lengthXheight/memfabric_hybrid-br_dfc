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

#ifndef ZBAL_KERNEL_DFC_LAUNCH_H
#define ZBAL_KERNEL_DFC_LAUNCH_H

#include <cstdint>
#include <acl/acl_rt.h>

// A5 launch ABI of the FKL side build (libzbal_dfc_kernel.so): the kernel TUs define these entries,
// the host launcher references them and the A5 extension links the .so. Both sides include this
// header, so a signature drift is a compile error rather than a wrong-typed call at runtime.
extern "C" {
int32_t ZbalDfcFklLaunchFp8E4m3Bf16Prefill(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchFp8E5M2Bf16Prefill(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchFp8E4m3Fp16Prefill(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchFp8E5M2Fp16Prefill(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchFp8E4m3Bf16Decode(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchFp8E5M2Bf16Decode(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchFp8E4m3Fp16Decode(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchFp8E5M2Fp16Decode(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchFp4E2m1W4A8Bf16Prefill(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchFp4E2m1W4A8Fp16Prefill(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchFp4E2m1W4A8Bf16Decode(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchFp4E2m1W4A8Fp16Decode(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchInt8Bf16Prefill(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchInt8Fp16Prefill(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchInt8Bf16Decode(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
int32_t ZbalDfcFklLaunchInt8Fp16Decode(
    uint8_t *xAddr, uint8_t *weight1Addr, uint8_t *weight2Addr, uint8_t *expertIdAddr, uint8_t *scale1Addr,
    uint8_t *scale2Addr, uint8_t *probsAddr, uint8_t *outputAddr, uint8_t *expertTokenNumsAddr,
    uint8_t *workspaceAddr, uint8_t *tilingDevAddr, uint8_t *epMetaAddr, uint32_t execFlag, uint32_t srcDataType,
    uint32_t aicNum, aclrtStream stream);
}  // extern "C"

// One ABI for all entries: 12 buffers + execFlag/srcDataType/aicNum/stream.
using ZbalDfcFklLaunchFn = decltype(&ZbalDfcFklLaunchFp8E4m3Bf16Prefill);

#endif  // ZBAL_KERNEL_DFC_LAUNCH_H
