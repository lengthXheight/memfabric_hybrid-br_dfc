/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#ifndef ZBAL_CATLASS_COMPAT_H
#define ZBAL_CATLASS_COMPAT_H

// catlass >= v1.6 gates its per-arch tile implementations (gemm/tile/atlasa2, gemm/tile/ascend950,
// ...) on the CATLASS_ARCH macro: with the macro undefined those umbrella headers include nothing
// and every catlass-consuming TU fails with "no template named 'CopyGmToL1'". The default here
// mirrors catlass.hpp, which already treats "undefined" as 2201 for its constants, so the existing
// AtlasA2 tile layer stays selected on every chip (A5 = Ascend950 runs the A2-arch kernels in
// compatibility mode). Must be included BEFORE the first catlass header of the TU. An explicit
// CATLASS_ARCH from the build system (e.g. 3510 for the native MX route) still wins via the
// #if !defined guard; keep in sync with the CATLASS_ARCH compile definition in
// operators/npu/CMakeLists.txt.
#if !defined(CATLASS_ARCH)
#define CATLASS_ARCH 2201
#endif

#endif  // ZBAL_CATLASS_COMPAT_H
