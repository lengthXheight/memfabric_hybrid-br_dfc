# FKL single-source build of the dispatch_ffn_combine fp8/int8/W4A8 kernels: each
# TU is compiled by bisheng with -xasc so the kernel entry and its <<<>>>
# host glue live in one source, linking into a plain shared library. The wheel
# ships this .so; the dfc host TU resolves the exported ZbalDfcFklLaunch*
# wrappers through dlopen/dlsym.
#
# Requires ASCEND_HOME_PATH (source the CANN set_env.sh first). Driven by
# setup.py on A5; standalone:
#   cmake -S app/zbal/fkl -B <build_dir> && cmake --build <build_dir>
cmake_minimum_required(VERSION 3.18)
project(zbal_dfc_fp8 CXX)

set(ASCEND_HOME "$ENV{ASCEND_HOME_PATH}")
if(NOT ASCEND_HOME OR NOT EXISTS "${ASCEND_HOME}/include")
    message(FATAL_ERROR "ASCEND_HOME_PATH must point at the CANN installation (got '${ASCEND_HOME}')")
endif()
# All compiler/linker roles must be bisheng: single-source ASC mode drives C, CXX and link through it.
set(SYSTEM_PREFIX "${CMAKE_SYSTEM_PROCESSOR}-linux")
set(BISHENG "${ASCEND_HOME}/${SYSTEM_PREFIX}/ccec_compiler/bin/bisheng")
if(NOT EXISTS "${BISHENG}")
    message(FATAL_ERROR "bisheng compiler not found at ${BISHENG}")
endif()
set(CMAKE_C_COMPILER ${BISHENG})
set(CMAKE_CXX_COMPILER ${BISHENG})
set(CMAKE_LINKER ${BISHENG})
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(ZBAL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(CATLASS_DIR "${ZBAL_ROOT}/third_party/catlass")
if(NOT EXISTS "${CATLASS_DIR}/include/catlass/catlass.hpp")
    message(FATAL_ERROR "catlass headers missing under ${CATLASS_DIR} (run script/build.sh prepare_catlass)")
endif()
set(dfc_dir ${ZBAL_ROOT}/src/csrc/operators/npu/aicore/ops/dispatch_ffn_combine)
# fp8 TUs: e4m3/e5m2 (bf16 x) plus the fp16-x variants — the x/output dtype is
# the TU's CType_ template arg, so each fp8 flavor needs one TU per input dtype.
# The *_decode variants carry the DecodePolicy (mx decode keeps the prefill MX
# stage until the block-quant collector lands; the TU wiring is distinct).
set(fp8_tus
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp8e4m3.cpp
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp8e5m2.cpp
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp8e4m3_fp16.cpp
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp8e5m2_fp16.cpp
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp8e4m3_decode.cpp
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp8e5m2_decode.cpp
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp8e4m3_fp16_decode.cpp
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp8e5m2_fp16_decode.cpp)
# int8 TUs (host gate ZBAL_DFC_INT8_FKL): same single-source form - the cube
# pass takes the 3510 official int8 GEMM, the vec pass stays 2201. Merged-image
# int8 entries stay 2201: the 3510 branch only triggers inside the -xasc
# passes, so A3/fallback is unaffected.
set(int8_tus
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_bf16.cpp
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp16.cpp)

set(w4a8_tus
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp4e2m1_w4a8.cpp
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp4e2m1_w4a8_fp16.cpp
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp4e2m1_w4a8_decode.cpp
    ${dfc_dir}/zbal_kernel_dispatch_ffn_combine_fp4e2m1_w4a8_fp16_decode.cpp)

# -xasc = single-source ASC mode; --npu-arch=dav-3510 = native MX codegen. The
# FP8/INT8 TUs select 3510 on cube and 2201 on vector via __DAV_CUBE__/__DAV_VEC__;
# W4A8 keeps both passes at 3510 for its weight prologue. -Wno-macro-redefined covers the TU's own
# CATLASS_ARCH redefines.
set_source_files_properties(${fp8_tus} ${int8_tus} ${w4a8_tus} PROPERTIES
    LANGUAGE CXX
    COMPILE_FLAGS "--npu-arch=dav-3510 -xasc -Wno-macro-redefined -Wno-ignored-attributes -Wno-unused-value")

add_library(zbal_dfc_fp8 SHARED ${fp8_tus} ${int8_tus} ${w4a8_tus})

# Includes: catlass, dfc kernel/tiling/host headers, and the CANN runtime
# headers the -xasc single-source TUs compile against.
target_include_directories(zbal_dfc_fp8 PRIVATE
    ${CATLASS_DIR}/include
    ${ZBAL_ROOT}/src/include
    ${ZBAL_ROOT}/src/csrc
    ${ZBAL_ROOT}/src/csrc/common
    ${ZBAL_ROOT}/src/csrc/operators
    ${ZBAL_ROOT}/src/csrc/operators/npu
    ${ZBAL_ROOT}/src/csrc/operators/npu/aicore/common
    ${ZBAL_ROOT}/src/csrc/operators/npu/aicore/ops/dispatch_ffn_combine
    ${dfc_dir}/dispatch_ffn_combine_kernel/moe_init_routing_quant_v2
    ${ZBAL_ROOT}/src/csrc/operators/npu/host/dispatch_ffn_combine
    ${ZBAL_ROOT}/src/csrc/under_api/cann
    ${ASCEND_HOME}/include
    ${ASCEND_HOME}/include/aclnn
    ${ASCEND_HOME}/include/aclnn/opdev
    ${ASCEND_HOME}/${SYSTEM_PREFIX}/asc/include)

# ZBAL_ASC_BUILD=1: -xasc mode auto-infers the kernel task type; the legacy
# KERNEL_TASK_TYPE_DEFAULT builtin is not recognized there (the TUs gate that
# builtin on this macro). ZBAL_OPC_BUILD must stay undefined so the in-TU FKL
# launch glue is exported. ZBAL_DTYPE_ENUM_NATIVE=1: AscendC DT_* enumerators
# exist natively under -xasc, so the TUs' legacy dtype shim enum must be
# suppressed to avoid a collision.
target_compile_definitions(zbal_dfc_fp8 PRIVATE
    ASCENDC_DUMP=0 ZBAL_ASCEND_NPU_A5 ZBAL_ASC_BUILD=1 ZBAL_DTYPE_ENUM_NATIVE=1)

# Target form on purpose: link_directories() only applies to targets created after it, and the
# library is already defined above - the directory form here was silently a no-op, so the CANN
# libs resolved only through the linker's default paths.
target_link_directories(zbal_dfc_fp8 PRIVATE ${ASCEND_HOME}/lib64 ${ASCEND_HOME}/${SYSTEM_PREFIX}/devlib)
target_link_libraries(zbal_dfc_fp8 PRIVATE
    ascendc_runtime runtime profapi mmpa ascend_dump c_sec error_manager ascendcl
    tiling_api nnopbase platform dl)

set_target_properties(zbal_dfc_fp8 PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
