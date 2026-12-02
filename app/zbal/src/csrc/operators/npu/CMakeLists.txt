set(RUN_MODE "npu" CACHE STRING "run mode: npu")

set(ZBAL_AICORE_DIR ${ZBAL_SRC_DIR}/csrc/operators/npu/aicore)

if(ZBAL_BUILD_OP_CLASSIC)
    file(GLOB ZBAL_KERNEL_CLASSIC_SRCS
        ${ZBAL_AICORE_DIR}/ops/classic/*.cpp
    )
    source_group(TREE ${ZBAL_AICORE_DIR} PREFIX "ops/classic" FILES ${ZBAL_KERNEL_CLASSIC_SRCS})
endif()

if(ZBAL_BUILD_OP_DISPATCH_COMBINE_NORMAL)
    file(GLOB ZBAL_KERNEL_DISPATCH_NORMAL_SRCS
        ${ZBAL_AICORE_DIR}/ops/dispatch_combine_normal/*.cpp
    )
    source_group(TREE ${ZBAL_AICORE_DIR} PREFIX "ops/dispatch_combine_normal" FILES ${ZBAL_KERNEL_DISPATCH_NORMAL_SRCS})
endif()

if(ZBAL_BUILD_OP_DISPATCH_COMBINE_LOW_LATENCY)
    file(GLOB ZBAL_KERNEL_DISPATCH_LOW_LATENCY_SRCS
        ${ZBAL_AICORE_DIR}/ops/dispatch_combine_low_latency/*.cpp
    )
    source_group(TREE ${ZBAL_AICORE_DIR} PREFIX "ops/dispatch_combine_low_latency" FILES ${ZBAL_KERNEL_DISPATCH_LOW_LATENCY_SRCS})
endif()

if(ZBAL_BUILD_OP_DISPATCH_FFN_COMBINE)
    file(GLOB ZBAL_KERNEL_DISPATCH_FFN_COMBINE_SRCS
            ${ZBAL_AICORE_DIR}/ops/dispatch_ffn_combine/*.cpp)
    # MX TUs compile only into the A5 FKL side build, including both faces of W4A8.
    list(FILTER ZBAL_KERNEL_DISPATCH_FFN_COMBINE_SRCS EXCLUDE REGEX "fp8e4m3|fp8e5m2|fp4e2m1_w4a8")
    # A5 int8 ships only the FKL dav-3510 kernels (prefill and decode), so the merged-image 2201
    # entries would be unreachable there. A3 keeps all four TUs.
    if(ZBAL_ASCEND_NPU_A5)
        list(FILTER ZBAL_KERNEL_DISPATCH_FFN_COMBINE_SRCS EXCLUDE
                REGEX "/zbal_kernel_dfc_(int8_bf16|int8_fp16)(_prefill|_decode)\\.cpp$")
    endif()
    source_group(TREE ${ZBAL_AICORE_DIR} PREFIX "ops/dispatch_ffn_combine" FILES ${ZBAL_KERNEL_DISPATCH_FFN_COMBINE_SRCS})
endif()

ascendc_library(zbal_kernel STATIC
        ${ZBAL_KERNEL_CLASSIC_SRCS}
        ${ZBAL_KERNEL_DISPATCH_NORMAL_SRCS}
        ${ZBAL_KERNEL_DISPATCH_LOW_LATENCY_SRCS}
        ${ZBAL_KERNEL_DISPATCH_FFN_COMBINE_SRCS}
)

ascendc_include_directories(zbal_kernel PRIVATE
        $ENV{SHMEM_HOME_PATH}/memfabric_hybrid/include/smem/device
        ${ASCEND_HOME_PATH}/include
        ${ASCEND_HOME_PATH}/include/aclnn
        ${ASCEND_HOME_PATH}/include/aclnn/opdev
        ${ASCEND_HOME_PATH}/asc/include
        ${ZBAL_BASE_DIR}/../../src/smem/include/device
        ${ZBAL_SRC_DIR}/include
        ${ZBAL_SRC_DIR}/csrc
        ${ZBAL_SRC_DIR}/csrc/common
        ${ZBAL_SRC_DIR}/csrc/operators
        ${ZBAL_SRC_DIR}/csrc/operators/npu
        ${ZBAL_SRC_DIR}/csrc/operators/npu/aicore/common
        ${ZBAL_SRC_DIR}/csrc/under_api/cann
)
if(ZBAL_BUILD_OP_DISPATCH_FFN_COMBINE)
    ascendc_include_directories(zbal_kernel PRIVATE
        ${catlass_SOURCE_DIR}/include
        ${ZBAL_SRC_DIR}/csrc/operators/npu/host/dispatch_ffn_combine
        ${ZBAL_SRC_DIR}/csrc/operators/npu/aicore/ops/dispatch_ffn_combine)
endif()

ascendc_compile_definitions(zbal_kernel PRIVATE
        ASCENDC_DUMP=0
)

# Merged image: catlass >= v1.6 needs CATLASS_ARCH defined (undefined leaves the umbrella headers empty);
# the tile layer is AtlasA2-based on every chip, so pin 2201. 3510 stays per-TU (TU gate / FKL -xasc).
if(ZBAL_BUILD_OP_DISPATCH_FFN_COMBINE)
    ascendc_compile_definitions(zbal_kernel PRIVATE CATLASS_ARCH=2201)
endif()

# Forward chip type macro to AscendC device kernel compiler
if(ZBAL_ASCEND_NPU_A3)
    ascendc_compile_definitions(zbal_kernel PRIVATE ZBAL_ASCEND_NPU_A3)
    if(ZBAL_DFC_AB_LEGACY AND ZBAL_BUILD_OP_DISPATCH_FFN_COMBINE)
        ascendc_compile_definitions(zbal_kernel PRIVATE ZBAL_DFC_AB_LEGACY)
    endif()
elseif(ZBAL_ASCEND_NPU_A5)
    ascendc_compile_definitions(zbal_kernel PRIVATE ZBAL_ASCEND_NPU_A5)
endif()

option(BUILD_ZBAL_AICPU_KERNEL "Build AICPU persistent dispatcher kernel" ON)

if (BUILD_ZBAL_AICPU_KERNEL)
    if (EXISTS ${ASCEND_HOME_PATH}/include)
        add_subdirectory(aicpu)
        message(STATUS "zbal: AICPU kernel subdirectory added")
    else()
        message(WARNING "zbal: ASCEND_HOME_PATH not found, cannot build AICPU kernel")
    endif()
else()
    message(STATUS "zbal: AICPU kernel build disabled (BUILD_ZBAL_AICPU_KERNEL=OFF)")
endif()
