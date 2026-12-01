#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# ZBAL is licensed under Mulan PSL v2.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash run_dfc_ready_profile.sh OUT [benchmark options]
Use a new output directory and install the ZBAL wheel built from this branch.

Defaults: four devices (0,1,2,3), BF16, 2048 tokens, single-source routing,
balance off, 2 warmups and 3 measured launches per arm.
Environment overrides:
  ASCEND_RT_VISIBLE_DEVICES  comma-separated NPU IDs
  DFC_PROFILE_ROUTING        uniform, normal, dispersed, onesink or single-source
  ZBAL_DFC_BALANCE           0 or 1
  ZBAL_DFC_WEIGHT_UDMA       legacy weight UDMA on A5, defaults to 0 for an MTE A/B
  MASTER_PORT                first rendezvous port, defaults to 29503
  PYTHON                     Python executable, defaults to python3
Benchmark options can override the default shape or add --x-fp16.
Each arm writes raw JSON traces, run.log and a phase summary in raw device ticks.
EOF
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if [[ $# -eq 0 || $1 == -* ]]; then
    usage >&2
    exit 2
fi

out=$1
shift
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="${PYTHON:-python3}"
port="${MASTER_PORT:-29503}"
export MASTER_ADDR=127.0.0.1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
export ZBAL_DFC_BALANCE="${ZBAL_DFC_BALANCE:-0}"
export ZBAL_DFC_WEIGHT_UDMA="${ZBAL_DFC_WEIGHT_UDMA:-0}"
export ZBAL_PROF_ENABLE=1

if [[ ! $ASCEND_RT_VISIBLE_DEVICES =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "ASCEND_RT_VISIBLE_DEVICES must be a comma-separated list of NPU IDs." >&2
    exit 2
fi
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port >= 65535 )); then
    echo "MASTER_PORT must be between 1 and 65534." >&2
    exit 2
fi
IFS=, read -r -a devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
ranks=${#devices[@]}

pattern="${DFC_PROFILE_ROUTING:-single-source}"
case "$pattern" in
    uniform) routing=(--uniform-routing) ;;
    normal|dispersed|onesink|single-source) routing=(--perf-routing "$pattern") ;;
    *)
        echo "Unknown DFC_PROFILE_ROUTING: $pattern" >&2
        exit 2
        ;;
esac
if [[ $pattern == single-source ]] && (( ranks < 2 )); then
    echo "single-source routing needs at least two devices." >&2
    exit 2
fi

mkdir -- "$out"
out="$(cd -- "$out" && pwd)"

run_arm() {
    local arm=$1 enabled=$2 trace="$out/$1/trace"
    shift 2
    mkdir -p -- "$trace"
    printf 'Collecting %s profile in %s\n' "$arm" "$trace"
    (
        export ZBAL_DFC_READY_SCHED="$enabled" ZBAL_PROF_DIR="$trace" MASTER_PORT="$port"
        "$python" "$script_dir/cmp_dispatch_ffn_combine.py" "$@" --backend zbal-dfc --mode prefill
    ) 2>&1 | tee "$out/$arm/run.log"

    "$python" "$script_dir/parse_trace.py" --skew --values "$trace" > "$out/$arm/phases.txt"
    if ! grep -qE '^[[:space:]]*DFC_KERNEL_ALL[[:space:]].*n=[1-9][0-9]*$' "$out/$arm/phases.txt" ||
        ! grep -qE '^[[:space:]]*DFC_GMM1_WAIT[[:space:]].*n=[1-9][0-9]*$' "$out/$arm/phases.txt"; then
        echo "Incomplete ZBAL profile for $arm. See $out/$arm/run.log and phases.txt." >&2
        return 1
    fi
    if [[ $enabled == 1 ]] && ! grep -qE '^[[:space:]]*tag=11 rows=' "$out/$arm/phases.txt"; then
        echo "Ready GMM1 launch markers are missing. Check the installed wheel and dispatch configuration." >&2
        return 1
    fi
}

benchmark=(-p "$ranks" -t 2048 -e 64 -k 8 --hidden 7168 --ffn-dim 4096 -w 2 -i 3 "${routing[@]}" "$@")
run_arm legacy 0 "${benchmark[@]}"
port=$((port + 1))
run_arm ready 1 "${benchmark[@]}"
printf 'Profiles saved to %s/{legacy,ready}\n' "$out"
