#!/bin/bash
# Cross-backend kernel-duration comparison via independent script runs.
# Runs each backend for each config, logs to files, then extracts and compares.
#
# Usage:
#   bash run_cmp.sh [devices] [-w warmups] [-i iters]
#   bash run_cmp.sh 0,1,2,3

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
DEVICES="${1:-0,1,2,3}"
shift
WARMUPS=10
ITERS=100
while [[ $# -gt 0 ]]; do
    case $1 in
        -w) WARMUPS="$2"; shift 2 ;;
        -i) ITERS="$2"; shift 2 ;;
        *)  shift ;;
    esac
done

export MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 HCCL_BUFFSIZE=800
unset ASCEND_LAUNCH_BLOCKING

CONFIGS=(
    "7168 4096 4 32  64 8"
    "7168 4096 8 32  64 8"
    "7168 4096 4 128 64 8"
    "2048 1536 4 32  64 8"
    "2048 1536 4 128 64 8"
    "2048 1536 8 32  64 8"
)

BACKENDS=("deep-ep" "zbal-dfc" "zbal-fmoe")

TMPDIR=$(mktemp -d "${SCRIPT_DIR}/.run_cmp_XXXXXX")
echo "Logs: ${TMPDIR}"

for cfg in "${CONFIGS[@]}"; do
    read -r HIDDEN FFN EP BS NE TK <<< "$cfg"
    TAG="h${HIDDEN}_f${FFN}_ep${EP}_bs${BS}_e${NE}_k${TK}"
    echo ""
    echo "=============================================="
    echo "  Config: ${TAG}"
    echo "  devices: ${DEVICES}  warmups: ${WARMUPS}  iters: ${ITERS}"
    echo "=============================================="

    declare -A RESULTS

    for backend in "${BACKENDS[@]}"; do
        log="${TMPDIR}/${TAG// /_}_${backend}.log"
        echo "--- ${backend} ---"
        cmd="ASCEND_RT_VISIBLE_DEVICES=${DEVICES} python3 ${SCRIPT_DIR}/cmp_dispatch_ffn_combine.py --backend ${backend} --hidden ${HIDDEN} --ffn-dim ${FFN} -p ${EP} -t ${BS} -e ${NE} -k ${TK} -w ${WARMUPS} -i ${ITERS}"
        echo "  CMD: ${cmd}"
        eval "${cmd}" > "$log" 2>&1
        line=$(grep '^RESULT ' "$log" | tail -1)
        if [[ -n $line ]]; then
            RESULTS["$backend"]="$line"
            echo "  => $(echo "$line" | sed -n 's/.*avg_us=\([^ ]*\).*min_us=\([^ ]*\).*max_us=\([^ ]*\).*p95_us=\(.*\)/avg=\1us min=\2us max=\3us p95=\4us/p')"
        else
            echo "  => FAILED (full log: ${log})"
        fi
    done

    echo ""
    HDR="backend      |    avg(us) |    min(us) |    max(us) |    p95(us)"
    SEP="----------------------------------------------------------------"
    echo "$HDR"
    echo "$SEP"

    for backend in "${BACKENDS[@]}"; do
        line="${RESULTS[$backend]}"
        [ -z "$line" ] && continue
        parsed=$(echo "$line" | sed -n 's/.*backend=\([^ ]*\) avg_us=\([^ ]*\) min_us=\([^ ]*\) max_us=\([^ ]*\) p95_us=\(.*\)/\1 \2 \3 \4 \5/p')
        [ -z "$parsed" ] && continue
        read -r name avg min max p95 <<< "$parsed"
        printf "%-12s | %10s | %10s | %10s | %10s\n" "$name" "$avg" "$min" "$max" "$p95"
    done
    echo "$SEP"

    deep_line="${RESULTS[deep-ep]}"
    if [ -n "$deep_line" ]; then
        deep_parsed=$(echo "$deep_line" | sed -n 's/.*avg_us=\([^ ]*\).*/\1/p')
        if [ -n "$deep_parsed" ] && [ "$deep_parsed" != "0" ]; then
            echo "Relative to deep_ep (kernel avg):"
            for backend in "${BACKENDS[@]}"; do
                line="${RESULTS[$backend]}"
                [ -z "$line" ] && continue
                avg=$(echo "$line" | sed -n 's/.*avg_us=\([^ ]*\).*/\1/p')
                ratio=$(awk "BEGIN { printf \"%.2f\", ${avg}/${deep_parsed} }")
                echo "  ${backend}: ${ratio}x"
            done
        fi
    fi
done

echo ""
echo "=== All configs done (logs: ${TMPDIR}) ==="
