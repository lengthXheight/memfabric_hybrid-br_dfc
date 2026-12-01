#!/bin/bash
set -e

DEBUG_MODE="OFF"
ENABLE_ZBAL_UT="OFF"
BUILD_FILTER=""
VALID_OPS="classic,dcn,dcll,dfc"
ZBAL_CHIP_TYPES="${ZBAL_CHIP_TYPES:-A3,A5}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --release)
            DEBUG_MODE="OFF"
            shift
            ;;
        --debug)
            DEBUG_MODE="ON"
            shift
            ;;
        --ut)
            ENABLE_ZBAL_UT="ON"
            shift
            ;;
        --build-filter)
            if [ -z "$2" ]; then
                echo "Error: --build-filter requires an argument" 1>&2
                echo "Valid values: ${VALID_OPS}" 1>&2
                exit 1
            fi
            BUILD_FILTER="${BUILD_FILTER},$2"
            shift 2
            ;;
        --chips)
            if [[ $# -lt 2 ]]; then
                echo "Error: --chips requires an argument (e.g. A3 or A3,A5)" 1>&2
                exit 1
            fi
            ZBAL_CHIP_TYPES="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --release                   Build RELEASE wheel (default when no mode flag is given)"
            echo "  --debug                     Enable debug mode"
            echo "  --ut                        Enable unit tests (skips wheel build)"
            echo "  --build-filter <ops>        [TEST ONLY] Compile only the given operator group(s),"
            echo "                              comma-separated. Valid values: ${VALID_OPS}"
            echo "                              Repeatable. Omit to compile all groups."
            echo "                              Formal release wheels must contain all operators:"
            echo "                              do NOT use this flag for official builds."
            echo "  --chips <list>              [TEST ONLY] Chip variants bundled into the wheel: A3, A5 or A3,A5"
            echo "                              (default: A3,A5). Make parallelism is auto-sized: CPU cores"
            echo "                              split evenly across chips."
            echo "                              Formal release wheels must bundle both variants:"
            echo "                              do NOT use this flag for official builds."
            echo "  -h, --help                  Show this help message"
            exit 1
            ;;
        *)
            echo "Error: unknown option: $1" 1>&2
            echo "Run '$0 -h' for more information." 1>&2
            exit 1
            ;;
    esac
done

if [ -n "${BUILD_FILTER}" ]; then
    echo "[build.sh] operator build filter: ${BUILD_FILTER}"
else
    echo "[build.sh] operator build filter: <all>"
fi

export DEBUG_MODE=$DEBUG_MODE
export ENABLE_ZBAL_UT=$ENABLE_ZBAL_UT
export ZBAL_OP_BUILD_FILTER="${BUILD_FILTER}"
export ZBAL_CHIP_TYPES=$ZBAL_CHIP_TYPES

if [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    _ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi

if [ -n "$ASCEND_INCLUDE_DIR" ]; then
    ASCEND_INCLUDE_DIR=$ASCEND_INCLUDE_DIR
else
    ASCEND_INCLUDE_DIR=${_ASCEND_INSTALL_PATH}/aarch64-linux/include
fi

export ASCEND_TOOLKIT_HOME=${_ASCEND_INSTALL_PATH}
export ASCEND_HOME_PATH=${_ASCEND_INSTALL_PATH}
echo "ascend path: ${ASCEND_HOME_PATH}"
source ${ASCEND_HOME_PATH}/set_env.sh

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")
OUTPUT_DIR=${PROJECT_ROOT}/output
rm -rf ${OUTPUT_DIR}
mkdir -p $OUTPUT_DIR
echo "outpath: ${OUTPUT_DIR}"

COMPILE_OPTIONS=""

# catlass is cloned here, not via CMake FetchContent: the build dir is wiped every build, and
# the three-header gate below lets repeated builds skip the clone. Tag ref, not raw SHA: a
# --depth 1 clone of a SHA needs uploadpack.allowAnySHA1InWant on the server. v1.6.3 is the
# first stable line with Ascend950/3510 MX support.
CATLASS_REPO="https://gitcode.com/cann/catlass"
CATLASS_TAG="v1.6.3"
CATLASS_DIR="${PROJECT_ROOT}/third_party/catlass"

function update_ut_submodules()
{
    local repo_root
    repo_root=$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel 2>/dev/null)
    if [ -z "${repo_root}" ]; then
        echo "[build.sh] not a git repo, skip submodule update" 1>&2
        return 0
    fi
    echo "[build.sh] --ut: syncing and updating submodules from .gitmodules"
    git -C "${repo_root}" submodule sync
    git -C "${repo_root}" submodule update --init --recursive \
        --jobs "$(nproc 2>/dev/null || echo 8)"

    local zbal_3rdparty="${PROJECT_ROOT}/test/3rdparty"
    local sm_path sm_name src
    while read -r _ sm_path; do
        sm_name=$(basename "${sm_path}")
        src="${repo_root}/${sm_path}"
        if [ ! -d "${src}" ]; then
            echo "[build.sh] warn: submodule missing: ${src}" 1>&2
            continue
        fi
        ln -sfn "${src}" "${zbal_3rdparty}/${sm_name}"
        echo "[build.sh] linked ${zbal_3rdparty}/${sm_name} -> ${src}"
    done < <(git -C "${repo_root}" config -f .gitmodules --get-regexp '\.path$')
}

function catlass_clone_complete()
{
    # The three headers the kernels include directly; CMake never re-checks the dir.
    local f
    for f in \
        "${CATLASS_DIR}/include/catlass/catlass.hpp" \
        "${CATLASS_DIR}/include/catlass/arch/arch.hpp" \
        "${CATLASS_DIR}/include/catlass/gemm/dispatch_policy.hpp"
    do
        [ -f "${f}" ] || return 1
    done
    return 0
}

function prepare_catlass()
{
    if catlass_clone_complete; then
        echo "[build.sh] catlass checkout complete at ${CATLASS_DIR}, skip clone"
        return 0
    fi
    if [ -e "${CATLASS_DIR}" ]; then
        echo "[build.sh] incomplete catlass checkout at ${CATLASS_DIR}, removing and re-cloning"
        rm -rf "${CATLASS_DIR}"
    fi
    echo "[build.sh] cloning catlass ${CATLASS_TAG} from ${CATLASS_REPO} into ${CATLASS_DIR}"
    if ! git clone --depth 1 --branch "${CATLASS_TAG}" "${CATLASS_REPO}" "${CATLASS_DIR}"; then
        echo "[build.sh] error: git clone failed, repo ${CATLASS_REPO}, tag ${CATLASS_TAG}, dst ${CATLASS_DIR}" 1>&2
        rm -rf "${CATLASS_DIR}"
        exit 1
    fi
    if ! catlass_clone_complete; then
        echo "[build.sh] error: catlass checkout incomplete after clone, dst ${CATLASS_DIR}, tag ${CATLASS_TAG}" 1>&2
        exit 1
    fi
}

function build_zbal()
{
    echo "[zbal] Building zbal via setup.py"
    cd ${PROJECT_ROOT}/src/python || exit
    rm -rf build output dist memfabric_zbal.*
    ENABLE_ZBAL_UT=OFF python3 setup.py bdist_wheel
    mv -v dist/memfabric_zbal*.whl "${OUTPUT_DIR}/"
    rm -rf dist
    cd -
}

function build_ut()
{
    local zbal_dir="${PROJECT_ROOT}"
    local build_dir="${zbal_dir}/test/build"
    local soc_version="Ascend910_9382"

    local chip_type="A3"
    case "${soc_version}" in
        [Aa]scend950*) chip_type="A5" ;;
    esac
    local chip_macro="ZBAL_ASCEND_NPU_${chip_type}"

    # Build GoogleTest if not already built
    local gtest_lib="${zbal_dir}/test/output/3rdparty/googletest/lib/libgtest.a"
    if [ ! -f "${gtest_lib}" ]; then
        echo "[build.sh] Building GoogleTest..."
        local gtest_src="${zbal_dir}/test/3rdparty/googletest"
        local gtest_build="${gtest_src}/build"
        local gtest_install="${zbal_dir}/test/output/3rdparty/googletest"
        mkdir -p "${gtest_build}" "${gtest_install}"
        cmake -S "${gtest_src}" -B "${gtest_build}" \
            -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
            -DCMAKE_BUILD_TYPE=DEBUG \
            -DCMAKE_INSTALL_PREFIX="${gtest_install}/"
        cmake --build "${gtest_build}" --target install -j8
        echo "[build.sh] GoogleTest built successfully."
    fi

    echo "[build.sh] Configuring UT build... (${chip_macro}, ZBAL_OP_BUILD_FILTER=${BUILD_FILTER})"
    rm -rf "${build_dir}"
    mkdir -p "${build_dir}"
    cmake -S "${zbal_dir}" -B "${build_dir}" \
        -DBUILD_ZBAL_MODULE_UT=ON \
        -DSOC_VERSION="${soc_version}" \
        -D${chip_macro}=1 \
        -DZBAL_OP_BUILD_FILTER="${BUILD_FILTER}" \
        -DCMAKE_BUILD_TYPE=DEBUG \
        -DDISABLE_ADAPTOR_COMPILE=ON \
        -DDISABLE_ALLOCATOR_COMPILE=ON \
        -DDISABLE_SHARE_COMPILE=ON \
        -DCMAKE_CXX_FLAGS="--coverage -fprofile-update=atomic" \
        -DCMAKE_C_FLAGS="--coverage -fprofile-update=atomic" \
        -DCMAKE_EXE_LINKER_FLAGS="--coverage" \
        -DCMAKE_SHARED_LINKER_FLAGS="--coverage"

    echo "[build.sh] Building UT targets..."
    cmake --build "${build_dir}" --target test_zbal acl_shared -j8
    echo "[build.sh] UT binary: ${build_dir}/test/ut/testcase/test_zbal"
}

function format_duration()
{
    local total=$1
    printf '%dh:%02dm:%02ds' $((total/3600)) $((total%3600/60)) $((total%60))
}

function main()
{
    local start_ts end_ts duration
    start_ts=$(date +%s)
    if pip3 show wheel;then
        echo "wheel has been installed"
    else
        pip3 install wheel==0.45.1
    fi
    # ninja missing makes torch BuildExtension fall back to the serial distutils backend.
    if command -v ninja >/dev/null 2>&1;then
        echo "ninja has been installed"
    else
        pip3 install ninja || echo "[build.sh] warn: ninja install failed, extension compile will be serial" 1>&2
    fi
    if [[ "${ENABLE_ZBAL_UT}" == "ON" ]]; then
        update_ut_submodules
        # --ut: skip wheel build, only build UT targets
        build_ut
    else
        prepare_catlass
        build_zbal
    fi
    end_ts=$(date +%s)
    duration=$((end_ts - start_ts))
    echo "[build.sh] total build time: ${duration}s ($(format_duration ${duration}))"
}

main
