#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# ZBAL is licensed under Mulan PSL v2.

set -euo pipefail

usage() {
    echo "Usage: bash $0 --chip A3|A5 [--devices 0,1,2,3] [--out NEW_DIRECTORY]"
    echo "Source CANN and install the zbal wheel built from this branch before running."
    echo "Optional environment: PYTHON (python3), MASTER_PORT (29503)."
}

chip=""
devices="0,1,2,3"
out=""
while (( $# > 0 )); do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --chip|--devices|--out)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                echo "Missing value for $1" >&2
                exit 2
            fi
            case "$1" in
                --chip) chip="$2" ;;
                --devices) devices="$2" ;;
                --out) out="$2" ;;
            esac
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "$chip" != A3 && "$chip" != A5 ]]; then
    echo "Select the Ascend chip with --chip A3 or --chip A5." >&2
    exit 2
fi
if [[ ! "$devices" =~ ^[0-9]+(,[0-9]+)+$ ]]; then
    echo "--devices must contain at least two comma-separated NPU IDs." >&2
    exit 2
fi
IFS=, read -ra device_ids <<< "$devices"
ep=${#device_ids[@]}
experts=64
if (( experts % ep != 0 )); then
    echo "The number of devices must divide $experts experts." >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="${PYTHON:-python3}"
port="${MASTER_PORT:-29503}"
if [[ -z "$out" ]]; then
    out="$(mktemp -d "${TMPDIR:-/tmp}/dfc-dynamic-pull.XXXXXX")"
else
    mkdir -- "$out"
fi
out="$(cd -- "$out" && pwd)"
printf 'Results: %s\n' "$out"

run_dfc() {
    local name="$1" dynamic="$2" balance="$3" profiling="$4"
    shift 4
    local trace_dir="$out/$name.trace"
    mkdir -- "$trace_dir"
    printf 'Running %s\n' "$name"
    ASCEND_RT_VISIBLE_DEVICES="$devices" HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-800}" \
        MASTER_ADDR=127.0.0.1 MASTER_PORT="$port" \
        ZBAL_DFC_DYNAMIC_PULL="$dynamic" ZBAL_DFC_BALANCE="$balance" \
        ZBAL_PROF_ENABLE="$profiling" ZBAL_PROF_DIR="$trace_dir" \
        "$python" "$script_dir/cmp_dispatch_ffn_combine.py" --backend zbal-dfc \
        -p "$ep" -e "$experts" -k 8 --hidden 7168 --ffn-dim 4096 "$@" 2>&1 | tee "$out/$name.log"
    port=$((port + 1))
}

check_exact_ranks() {
    awk -v ep="$ep" '
        /^EXACT / {
            rank = ""
            passed = 0
            for (i = 1; i <= NF; ++i) {
                if ($i ~ /^rank=[0-9]+$/) rank = substr($i, 6)
                if ($i == "PASS") passed = 1
            }
            if (rank == "" || rank + 0 >= ep || !passed || seen[rank]++) bad = 1
        }
        END { exit (bad || length(seen) != ep) }
    ' "$1"
}

run_exact_pair() {
    local name="$1" balance="$2"
    shift 2
    local dynamic
    for dynamic in 0 1; do
        run_dfc "exact-$name-$dynamic" "$dynamic" "$balance" 0 --check-exact "$@"
        if ! check_exact_ranks "$out/exact-$name-$dynamic.log"; then
            echo "Missing or failed rank verdict in $out/exact-$name-$dynamic.log" >&2
            exit 1
        fi
    done
}

run_exact_pair int8-prefill 0 --mode prefill -t 512 --perf-routing single-source
run_exact_pair int8-prefill-balanced 1 --mode prefill -t 512 --perf-routing onesink
run_exact_pair int8-decode 0 --mode decode -t 32
if [[ "$chip" == A5 ]]; then
    run_exact_pair mx-e4m3-prefill 1 --mode prefill -t 512 --w1-fp8 e4m3 --perf-routing dispersed
    run_exact_pair mx-e5m2-prefill 0 --mode prefill -t 512 --w1-fp8 e5m2 --perf-routing single-source
    run_exact_pair w4a8-prefill 1 --mode prefill -t 512 --w4a8 --perf-routing dispersed
    run_exact_pair w4a8-decode 0 --mode decode -t 32 --w4a8
    run_exact_pair int8-w2-offload 1 --mode prefill -t 512 --w2-offload --perf-routing onesink
fi

max_latency() {
    awk '
        /^RESULT / {
            for (i = 1; i <= NF; ++i) {
                if ($i ~ /^max_us=[0-9]+([.][0-9]+)?$/) {
                    print substr($i, 8)
                    found = 1
                }
            }
        }
        END { exit !found }
    ' "$1"
}

trace_ticks() {
    awk -v phase="$2" '
        $1 == phase {
            for (i = 1; i <= NF; ++i) {
                if ($i ~ /^raw=[0-9]+$/) {
                    print substr($i, 5)
                    found = 1
                }
            }
        }
        END { exit !found }
    ' "$1"
}

run_perf_pair() {
    local pattern="$1" balance="$2" name="perf-$1-balance-$2"
    local dynamic arm max_us dispatch_ticks wait_ticks
    for dynamic in 0 1; do
        arm="$name-$dynamic"
        run_dfc "$arm" "$dynamic" "$balance" 0 --mode prefill -t 512 --perf-routing "$pattern" -w 5 -i 20
        run_dfc "$arm-profiled" "$dynamic" "$balance" 1 --mode prefill -t 512 --perf-routing "$pattern" -w 2 -i 3
        "$python" "$script_dir/parse_trace.py" "$out/$arm-profiled.trace" > "$out/$arm.phases.txt"
        if ! max_us="$(max_latency "$out/$arm.log")" ||
            ! dispatch_ticks="$(trace_ticks "$out/$arm.phases.txt" DFC_DISPATCH)" ||
            ! wait_ticks="$(trace_ticks "$out/$arm.phases.txt" DFC_GMM1_WAIT)"; then
            echo "Missing latency or phase samples for $arm; see $out" >&2
            exit 1
        fi
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$pattern" "$balance" "$dynamic" \
            "$max_us" "$dispatch_ticks" "$wait_ticks" >> "$out/performance.tsv"
    done
}

printf 'routing\tbalance\tdynamic_pull\tmax_us\tdispatch_avg_ticks\tgmm1_wait_avg_ticks\n' > "$out/performance.tsv"
for pattern in normal dispersed onesink single-source; do
    run_perf_pair "$pattern" 0
done
run_perf_pair onesink 1

printf 'All exact checks passed. Performance A/B results: %s/performance.tsv\n' "$out"
