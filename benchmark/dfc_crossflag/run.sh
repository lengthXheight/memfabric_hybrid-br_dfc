#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# See the LICENSE file for details.

set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf 'Usage: bash %s [device=0 [rounds=10000 [samples=20 [warmup=3]]]]\n' "$0"
    exit 0
fi
if (( $# > 4 )); then
    printf 'ERROR: expected at most four arguments (device, rounds, samples, warmup)\n' >&2
    exit 1
fi

device=${1:-0}
rounds=${2:-10000}
samples=${3:-20}
warmup=${4:-3}
timeout_seconds=${FLAG_BENCH_TIMEOUT_SECONDS:-120}

if [[ ! $timeout_seconds =~ ^[1-9][0-9]*$ ]]; then
    printf 'ERROR: FLAG_BENCH_TIMEOUT_SECONDS must be a positive integer, got %s\n' "$timeout_seconds" >&2
    exit 1
fi
if [[ -z ${ASCEND_HOME_PATH:-} ]]; then
    printf 'ERROR: source the CANN set_env.sh to set ASCEND_HOME_PATH\n' >&2
    exit 1
fi
if ! command -v timeout >/dev/null; then
    printf 'ERROR: GNU timeout is required\n' >&2
    exit 1
fi

system_dir="$ASCEND_HOME_PATH/$(uname -m)-linux"
bisheng="$system_dir/ccec_compiler/bin/bisheng"
if [[ ! -x $bisheng ]]; then
    printf 'ERROR: bisheng not found at %s\n' "$bisheng" >&2
    exit 1
fi

src_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if ! build_dir=$(mktemp -d); then
    printf 'ERROR: mktemp failed while creating the benchmark build directory\n' >&2
    exit 1
fi
trap 'rm -rf -- "$build_dir"' EXIT

# Follow the branch's A5 FKL build for the single-source compiler, includes and runtime libraries.
"$bisheng" -xasc --npu-arch=dav-3510 -std=c++17 -O2 -DASCENDC_DUMP=0 \
    -I"$ASCEND_HOME_PATH/include" -I"$system_dir/asc/include" \
    "$src_dir/flag_bench.cpp" -L"$ASCEND_HOME_PATH/lib64" -L"$system_dir/devlib" \
    -lascendc_runtime -lruntime -lprofapi -lmmpa -lascend_dump -lc_sec -lerror_manager -lascendcl \
    -ltiling_api -lnnopbase -lplatform -ldl -o "$build_dir/flag_bench" >&2 || {
    ret=$?
    printf 'ERROR: bisheng failed, arch=dav-3510, ret=%d\n' "$ret" >&2
    exit "$ret"
}

timeout --kill-after=5s "${timeout_seconds}s" "$build_dir/flag_bench" "$device" "$rounds" "$samples" "$warmup" || {
    ret=$?
    printf 'ERROR: benchmark failed, device=%s, rounds=%s, samples=%s, warmup=%s, timeout=%ss, ret=%d\n' \
        "$device" "$rounds" "$samples" "$warmup" "$timeout_seconds" "$ret" >&2
    exit "$ret"
}
