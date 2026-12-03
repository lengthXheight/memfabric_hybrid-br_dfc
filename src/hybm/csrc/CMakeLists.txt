# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


include_directories(
        ${PROJECT_HYBM_SRC_BASE}/include
        ${PROJECT_HYBM_SRC_BASE}/csrc/common
        ${PROJECT_HYBM_SRC_BASE}/csrc/data_operation
        ${PROJECT_HYBM_SRC_BASE}/csrc/data_operation/host
        ${PROJECT_HYBM_SRC_BASE}/csrc/driver
        ${PROJECT_HYBM_SRC_BASE}/csrc/driver/userspace
        ${PROJECT_HYBM_SRC_BASE}/csrc/driver/version
        ${PROJECT_HYBM_SRC_BASE}/csrc/entity
        ${PROJECT_HYBM_SRC_BASE}/csrc/mm
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/common
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/device/aiv_udma
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/protocol
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/protocol/compose
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/protocol/device/rdma
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/protocol/device/sdma
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/protocol/device/urma
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/protocol/device/urma/topo
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/protocol/host
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/wrapper/hccp
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/wrapper/hcomm
        ${PROJECT_HYBM_SRC_BASE}/csrc/transport/wrapper/ubs_comm
        ${PROJECT_HYBM_SRC_BASE}/csrc/ts_engine
        ${PROJECT_HYBM_SRC_BASE}/csrc/under_api
        ${PROJECT_HYBM_SRC_BASE}/ops/hybm_kernel
        ${PROJECT_UTIL_SRC_BASE}/ptracer/include
)

set(HYBM_PUBLIC_INCLUDE_DIR "${PROJECT_HYBM_SRC_BASE}/include")

## add files into src variables
file(GLOB_RECURSE HYBMM_SRC_FILES CONFIGURE_DEPENDS
        ${PROJECT_HYBM_SRC_BASE}/csrc/*.cpp
        ${PROJECT_HYBM_SRC_BASE}/csrc/*.h
)
list(FILTER HYBMM_SRC_FILES EXCLUDE REGEX ${PROJECT_HYBM_SRC_BASE}/csrc/copy_extend/*)
list(FILTER HYBMM_SRC_FILES EXCLUDE REGEX "${PROJECT_HYBM_SRC_BASE}/csrc/driver/npu_direct_rdma/.*")
list(APPEND HYBMM_SRC_FILES ${PROJECT_UTIL_SRC_BASE}/mf_fault_injection_point.cpp)
list(APPEND HYBMM_SRC_FILES ${PROJECT_UTIL_SRC_BASE}/mf_fault_injection_point_registry.cpp)

## build the static and shared library
add_library(hybmm_objects OBJECT ${HYBMM_SRC_FILES})
target_compile_options(hybmm_objects PRIVATE -fPIC)
target_include_directories(hybmm_objects INTERFACE ${HYBM_PUBLIC_INCLUDE_DIR})

if(XPU_TYPE STREQUAL "NPU" AND DEFINED ENV{ASCEND_HOME_PATH})
    set(_hybm_cann_root "$ENV{ASCEND_HOME_PATH}")
    find_path(HYBM_HCOMM_INCLUDE_DIR NAMES hcomm_channel.h hcomm_res.h
              HINTS "${_hybm_cann_root}/include" "${_hybm_cann_root}/${CMAKE_SYSTEM_PROCESSOR}-linux/include"
              PATH_SUFFIXES hccl hcomm experiment/hccl experimental/hccl NO_DEFAULT_PATH)
    find_path(HYBM_CANN_SECUREC_INCLUDE_DIR NAMES securec.h
              HINTS "${_hybm_cann_root}/include" "${_hybm_cann_root}/${CMAKE_SYSTEM_PROCESSOR}-linux/include"
              PATH_SUFFIXES acl hccl hcomm NO_DEFAULT_PATH)
    find_library(HYBM_CANN_SECUREC_LIBRARY NAMES c_sec boundscheck securec
                 HINTS "${_hybm_cann_root}/lib64" "${_hybm_cann_root}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64"
                 NO_DEFAULT_PATH)
    if(HYBM_HCOMM_INCLUDE_DIR AND HYBM_CANN_SECUREC_INCLUDE_DIR AND HYBM_CANN_SECUREC_LIBRARY)
        if(EXISTS "${HYBM_HCOMM_INCLUDE_DIR}/hcomm_channel.h")
            set(_hybm_hcomm_header hcomm_channel.h)
        else()
            set(_hybm_hcomm_header hcomm_res.h)
        endif()
        include(CheckCXXSourceCompiles)
        include(CMakePushCheckState)
        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_INCLUDES "${HYBM_HCOMM_INCLUDE_DIR};${HYBM_CANN_SECUREC_INCLUDE_DIR}")
        set(CMAKE_REQUIRED_LIBRARIES "${HYBM_CANN_SECUREC_LIBRARY}")
        unset(HYBM_HAVE_AIV_HCOMM_SDK CACHE)
        check_cxx_source_compiles("
            #include <${_hybm_hcomm_header}>
            int main() {
                HcommChannelDesc desc{};
                desc.channelName = \"mf_aiv_udma\";
                desc.qos = 0;
                desc.remoteEndpoint.protocol = COMM_PROTOCOL_UBC_CTP;
                desc.remoteEndpoint.loc.device.superPodIdx = 0;
                using Create = decltype(&HcommChannelCreate);
                Create create = nullptr;
                return HcommChannelDescInit(&desc, 1) + (create != nullptr) + (COMM_ENGINE_AIV == 0);
            }" HYBM_HAVE_AIV_HCOMM_SDK)
        cmake_pop_check_state()
        if(HYBM_HAVE_AIV_HCOMM_SDK)
            set(_hybm_aiv_sdk_source "${CMAKE_CURRENT_SOURCE_DIR}/transport/device/aiv_udma/aiv_udma_sdk_channel.cpp")
            set_source_files_properties("${_hybm_aiv_sdk_source}" PROPERTIES
                INCLUDE_DIRECTORIES "${HYBM_HCOMM_INCLUDE_DIR};${HYBM_CANN_SECUREC_INCLUDE_DIR}"
                COMPILE_DEFINITIONS "HYBM_AIV_UDMA_SDK_HEADER=\"${_hybm_hcomm_header}\"")
            target_link_libraries(hybmm_objects PUBLIC "${HYBM_CANN_SECUREC_LIBRARY}")
        endif()
    endif()
    if(NOT HYBM_HAVE_AIV_HCOMM_SDK)
        message(STATUS "CANN SDK at ${_hybm_cann_root} does not provide the named AIV HCOMM channel interface")
    endif()
endif()

add_library(hybmm_static STATIC $<TARGET_OBJECTS:ptracer_object>)
set_target_properties(hybmm_static PROPERTIES OUTPUT_NAME "mf_hybm_core")
target_link_libraries(hybmm_static PRIVATE hybmm_objects PUBLIC pthread dl)
target_include_directories(hybmm_static INTERFACE ${HYBM_PUBLIC_INCLUDE_DIR})

add_library(hybmm_shared SHARED $<TARGET_OBJECTS:ptracer_object>)
set_target_properties(hybmm_shared PROPERTIES
    OUTPUT_NAME "mf_hybm_core"
)
target_link_libraries(hybmm_shared PRIVATE hybmm_objects PUBLIC pthread dl)
target_include_directories(hybmm_shared INTERFACE ${HYBM_PUBLIC_INCLUDE_DIR})

## install header files
file(GLOB HEADER_FILES ${PROJECT_HYBM_SRC_BASE}/include/*.h)
install(
        FILES ${HEADER_FILES}
        DESTINATION ${TARGET_INSTALL_DIR}/hybm/include
        PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)

## install library
install(
        TARGETS hybmm_static hybmm_shared
        DESTINATION ${TARGET_INSTALL_DIR}/hybm/lib64
        PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ
)
