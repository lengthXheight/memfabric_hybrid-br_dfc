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

if(ZBAL_ASCEND_NPU_A3 AND ZBAL_BUILD_OP_FUSED_DEEP_MOE)
    file(GLOB ZBAL_KERNEL_FUSED_DEEP_MOE_SRCS
            ${ZBAL_AICORE_DIR}/ops/fused_deep_moe/*.cpp)
    source_group(TREE ${ZBAL_AICORE_DIR} PREFIX "ops/fused_deep_moe" FILES ${ZBAL_KERNEL_FUSED_DEEP_MOE_SRCS})
endif()

if(ZBAL_BUILD_OP_DISPATCH_FFN_COMBINE)
    file(GLOB ZBAL_KERNEL_DISPATCH_FFN_COMBINE_SRCS
            ${ZBAL_AICORE_DIR}/ops/dispatch_ffn_combine/*.cpp)
    # The fp8 TUs compile ONLY into the FKL side build (app/zbal/fkl, bisheng
    # -xasc dav-3510): the merged image has no MX codegen on A5 and no launch
    # path for them, so they are pruned here as dead weight.
    list(FILTER ZBAL_KERNEL_DISPATCH_FFN_COMBINE_SRCS EXCLUDE REGEX "fp8e4m3|fp8e5m2")
    source_group(TREE ${ZBAL_AICORE_DIR} PREFIX "ops/dispatch_ffn_combine" FILES ${ZBAL_KERNEL_DISPATCH_FFN_COMBINE_SRCS})
endif()

ascendc_library(zbal_kernel STATIC
        ${ZBAL_KERNEL_CLASSIC_SRCS}
        ${ZBAL_KERNEL_DISPATCH_NORMAL_SRCS}
        ${ZBAL_KERNEL_DISPATCH_LOW_LATENCY_SRCS}
        ${ZBAL_KERNEL_FUSED_DEEP_MOE_SRCS}
        ${ZBAL_KERNEL_DISPATCH_FFN_COMBINE_SRCS}
)

ascendc_include_directories(zbal_kernel PRIVATE
        $ENV{SHMEM_HOME_PATH}/memfabric_hybrid/include/smem/device
        ${ASCEND_HOME_PATH}/include
        ${ASCEND_HOME_PATH}/include/aclnn
        ${ASCEND_HOME_PATH}/include/aclnn/opdev
        ${ASCEND_HOME_PATH}/asc/include
        ${ZBAL_SRC_DIR}/include
        ${ZBAL_SRC_DIR}/csrc
        ${ZBAL_SRC_DIR}/csrc/common
        ${ZBAL_SRC_DIR}/csrc/operators
        ${ZBAL_SRC_DIR}/csrc/operators/npu
        ${ZBAL_SRC_DIR}/csrc/operators/npu/aicore/common
        ${ZBAL_SRC_DIR}/csrc/under_api/cann
)
if(ZBAL_ASCEND_NPU_A3 AND ZBAL_BUILD_OP_FUSED_DEEP_MOE)
    ascendc_include_directories(zbal_kernel PRIVATE
        ${catlass_SOURCE_DIR}/include
        ${ZBAL_SRC_DIR}/csrc/operators/npu/host/fused_deep_moe)
endif()
if(ZBAL_BUILD_OP_DISPATCH_FFN_COMBINE)
    ascendc_include_directories(zbal_kernel PRIVATE
        ${catlass_SOURCE_DIR}/include
        ${ZBAL_SRC_DIR}/csrc/operators/npu/host/dispatch_ffn_combine)
endif()

ascendc_compile_definitions(zbal_kernel PRIVATE
        ASCENDC_DUMP=0
)

# catlass >= v1.6 gates its per-arch tile implementations (gemm/tile/atlasa2, ...) on CATLASS_ARCH;
# with the macro undefined those umbrella headers include nothing and the kernel TUs fail with
# missing TileCopy/CopyGmToL1 symbols. Existing kernels are written against the AtlasA2 arch
# regardless of chip (A5 = Ascend950 runs them in A2-compatible mode), and catlass.hpp treats
# "undefined" as 2201 for its constants, so pinning 2201 here keeps codegen identical to the old
# catlass-v1-stable pin while satisfying the new arch gating. Switching to 3510 (Ascend950 tile
# layer, native MX fp8) is deferred to the dedicated GEMM-route migration (the fp8 TUs do pin
# 3510 for their own -xasc passes in the FKL side build).
if(ZBAL_BUILD_OP_FUSED_DEEP_MOE OR ZBAL_BUILD_OP_DISPATCH_FFN_COMBINE)
    ascendc_compile_definitions(zbal_kernel PRIVATE CATLASS_ARCH=2201)
endif()

# Forward chip type macro to AscendC device kernel compiler
if(ZBAL_ASCEND_NPU_A3)
    ascendc_compile_definitions(zbal_kernel PRIVATE ZBAL_ASCEND_NPU_A3)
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
