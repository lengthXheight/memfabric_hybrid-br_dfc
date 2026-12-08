# A5 dfc kernel side build (bisheng -xasc; all A5 flavors: fp8 e4m3/e5m2, int8, W4A8), packed at zbal/kernels/.
# Standalone (needs ASCEND_HOME_PATH): cmake -S app/zbal/fkl -B <build_dir> && cmake --build <build_dir>
cmake_minimum_required(VERSION 3.18)
project(zbal_dfc_kernel CXX)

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

set(fp8_tus
    ${dfc_dir}/zbal_kernel_dfc_fp8e4m3_bf16_prefill.cpp
    ${dfc_dir}/zbal_kernel_dfc_fp8e5m2_bf16_prefill.cpp
    ${dfc_dir}/zbal_kernel_dfc_fp8e4m3_fp16_prefill.cpp
    ${dfc_dir}/zbal_kernel_dfc_fp8e5m2_fp16_prefill.cpp
    ${dfc_dir}/zbal_kernel_dfc_fp8e4m3_bf16_decode.cpp
    ${dfc_dir}/zbal_kernel_dfc_fp8e5m2_bf16_decode.cpp
    ${dfc_dir}/zbal_kernel_dfc_fp8e4m3_fp16_decode.cpp
    ${dfc_dir}/zbal_kernel_dfc_fp8e5m2_fp16_decode.cpp)

set(int8_tus
    ${dfc_dir}/zbal_kernel_dfc_int8_bf16_prefill.cpp
    ${dfc_dir}/zbal_kernel_dfc_int8_fp16_prefill.cpp
    ${dfc_dir}/zbal_kernel_dfc_int8_bf16_decode.cpp
    ${dfc_dir}/zbal_kernel_dfc_int8_fp16_decode.cpp)

set(w4a8_tus
    ${dfc_dir}/zbal_kernel_dfc_fp4e2m1_w4a8_bf16_prefill.cpp
    ${dfc_dir}/zbal_kernel_dfc_fp4e2m1_w4a8_fp16_prefill.cpp
    ${dfc_dir}/zbal_kernel_dfc_fp4e2m1_w4a8_bf16_decode.cpp
    ${dfc_dir}/zbal_kernel_dfc_fp4e2m1_w4a8_fp16_decode.cpp)

# -xasc single-source mode + --npu-arch=dav-3510 (both passes); one TU per (quant, x dtype, scenario) so
# the pipelines compile in parallel, -Wno-macro-redefined for the TU's own CATLASS_ARCH redefine.
set_source_files_properties(${fp8_tus} ${int8_tus} ${w4a8_tus} PROPERTIES
    LANGUAGE CXX
    COMPILE_FLAGS "--npu-arch=dav-3510 -xasc -Wno-macro-redefined -Wno-ignored-attributes -Wno-unused-value")

# The host dependency scan misses these W4 headers behind the __NPU_ARCH__ guard.
set(w4_gemm_dir "${dfc_dir}/dispatch_ffn_combine_kernel/utils/gemm")
set_property(SOURCE ${w4a8_tus} APPEND PROPERTY OBJECT_DEPENDS
    "${w4_gemm_dir}/gemm_configs.hpp" "${w4_gemm_dir}/gemm_official_legs.hpp"
    "${w4_gemm_dir}/w4a8_l1b_prologue.hpp")

add_library(zbal_dfc_kernel SHARED ${fp8_tus} ${int8_tus} ${w4a8_tus})

# NEEDED then records the bare file name; the wheel loads the .so from zbal/kernels/ via $ORIGIN.
target_link_options(zbal_dfc_kernel PRIVATE "-Wl,-soname,libzbal_dfc_kernel.so")

# Includes: catlass, dfc kernel/tiling/host headers, and the CANN runtime headers for -xasc.
target_include_directories(zbal_dfc_kernel PRIVATE
    ${CATLASS_DIR}/include
    ${ZBAL_ROOT}/src/include
    ${ZBAL_ROOT}/src/csrc
    ${ZBAL_ROOT}/src/csrc/common
    ${ZBAL_ROOT}/src/csrc/operators
    ${ZBAL_ROOT}/src/csrc/operators/npu
    ${ZBAL_ROOT}/src/csrc/operators/npu/aicore/common
    ${ZBAL_ROOT}/src/csrc/operators/npu/aicore/ops/dispatch_ffn_combine
    ${ZBAL_ROOT}/src/csrc/operators/npu/host/dispatch_ffn_combine
    ${ZBAL_ROOT}/src/csrc/under_api/cann
    ${ZBAL_ROOT}/../../src/smem/include/device
    ${ASCEND_HOME}/include
    ${ASCEND_HOME}/include/aclnn
    ${ASCEND_HOME}/include/aclnn/opdev
    ${ASCEND_HOME}/${SYSTEM_PREFIX}/asc/include)

# ZBAL_ASC_BUILD=1: -xasc infers the task type (TUs gate out KERNEL_TASK_TYPE_DEFAULT); ZBAL_OPC_BUILD stays
# undefined to export the in-TU launch glue; ZBAL_DTYPE_ENUM_NATIVE suppresses the TUs' legacy DT_* shim.
target_compile_definitions(zbal_dfc_kernel PRIVATE
    ASCENDC_DUMP=0 ZBAL_ASCEND_NPU_A5 ZBAL_ASC_BUILD=1 ZBAL_DTYPE_ENUM_NATIVE=1)

# Target form on purpose: link_directories() only applies to targets created after it.
target_link_directories(zbal_dfc_kernel PRIVATE ${ASCEND_HOME}/lib64 ${ASCEND_HOME}/${SYSTEM_PREFIX}/devlib)
target_link_libraries(zbal_dfc_kernel PRIVATE
    ascendc_runtime runtime profapi mmpa ascend_dump c_sec error_manager ascendcl
    tiling_api nnopbase platform dl)

set_target_properties(zbal_dfc_kernel PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
