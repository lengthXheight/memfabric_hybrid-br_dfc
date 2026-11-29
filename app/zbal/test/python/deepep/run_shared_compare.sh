#!/bin/bash
# Serial-vs-fused shared-expert perf driver for dispatch_ffn_combine.
#
# Both arms run on the same x/routing/weights and carry one dist.barrier() per iteration:
#   serial : standalone shared-expert MLP (npu_dynamic_quant + GMM1/SwiGLU + GMM2)
#            -> dispatch_ffn_combine (int8, no shared_* kwargs) -> routed + shared add
#   fused  : dispatch_ffn_combine with shared_weight1/scale1/weight2/scale2
# The printed gain is 1 - fused/serial, so a positive number means fusion wins.
#
# All *_us numbers are device-timeline event intervals with the per-iteration dist.barrier()
# recorded outside the measured pair, so the barrier never enters the number while the ranks
# still start every iteration together (same accounting as the deep-ep-staged stage timings).
# Host launch gaps are included; the profiler-based kernel-sum variant was dropped because
# msprof housekeeping kernels (Computing / DAVID_EVENT_*) polluted it and made runs 10x slower.
#
# Usage:
#   bash run_shared_compare.sh [devices] [-w warmups] [-i iters]
#   bash run_shared_compare.sh 0,1,2,3,4,5,6,7 -w 10 -i 100
#   TOKENS="1 5 32 512 2048" MODES="decode" bash run_shared_compare.sh
#
# Env overrides:
#   HIDDEN/FFN/EXPERTS/TOPK/EP   shape (default 5120/2304/144/6/8)
#   TOKENS                       token counts to sweep (default "1 5 32 512 2048")
#   MODES                        scenario modes (default "prefill decode")
#   ROUTING                      --perf-routing value (default normal; empty -> random routing)
#   DIFF_WARN                    calc_diff warning threshold (default 1e-2)
#   ZBAL_SHARED_GMM1             standalone GMM1 recipe (default nz: fused op on NZ weights,
#                                no in-op ND->NZ; split|fused|auto also accepted)
#   OUT                          log directory (default ${SCRIPT_DIR}/.shared_compare_XXXXXX)
#   MASTER_ADDR / MASTER_PORT    HCCL rendezvous base (default 127.0.0.1:29505); each run takes the
#                                next port so a stale bootstrap store cannot poison the next run
#
# Prerequisite: the zbal wheel is built and pip-installed on every device and CANN is sourced.

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}"
PY="cmp_dispatch_ffn_combine.py"

if [[ "${1:-}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    DEVICES="$1"
    shift
else
    DEVICES="${DEVICES:-0,1,2,3,4,5,6,7}"
fi

WARMUPS=${WARMUPS:-10}
ITERS=${ITERS:-100}
while [[ $# -gt 0 ]]; do
    case $1 in
        -w) WARMUPS="$2"; shift 2 ;;
        -i) ITERS="$2"; shift 2 ;;
        *)  shift ;;
    esac
done

HIDDEN=${HIDDEN:-5120}
FFN=${FFN:-2304}
EXPERTS=${EXPERTS:-384}
TOPK=${TOPK:-6}
EP=${EP:-8}
TOKENS=${TOKENS:-"2048"}
MODES=${MODES:-"prefill"}
ROUTING=${ROUTING-normal}
DIFF_WARN=${DIFF_WARN:-1e-2}
# Default to the NZ recipe: the DFC kernel consumes the zN payload directly, so the standalone
# arm should not make the operator convert ND->NZ on every call.
export ZBAL_SHARED_GMM1=${ZBAL_SHARED_GMM1:-nz}

MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
PORT_BASE=${MASTER_PORT:-29505}
OUT=${OUT:-$(mktemp -d "${SCRIPT_DIR}/.shared_compare_XXXXXX")}
echo "Logs: ${OUT}"
echo "shared_gmm1: ${ZBAL_SHARED_GMM1}    metric: device event us (barrier excluded)"

VISIBLE_DEVICES=$(echo "${DEVICES}" | awk -F',' -v n="$EP" '{for (i = 1; i <= n; i++) printf (i > 1 ? "," : "") $i}')
if [ "$(echo "${DEVICES}" | awk -F',' '{print NF}')" -lt "$EP" ]; then
    echo "WARNING: ep${EP} needs ${EP} cards but pool has fewer (${DEVICES})" >&2
fi

routing_args=""
[ -n "${ROUTING}" ] && routing_args="--perf-routing ${ROUTING}"

# Pull one key out of a "RESULT_SHAREDCMP k1=v1 k2=v2 ..." line.
parse() { echo "$1" | tr ' ' '\n' | awk -F= -v k="$2" '$1 == k {print $2}'; }

printf "%-7s | %-7s | %9s | %9s | %9s | %9s | %10s | %9s\n" \
    tokens mode dfc_us shared_us serial_us fused_us gain_avg% diff

idx=0
FAILED=0
for mode in ${MODES}; do
    for t in ${TOKENS}; do
        port=$((PORT_BASE + idx))
        idx=$((idx + 1))
        tag="h${HIDDEN}_f${FFN}_ep${EP}_bs${t}_e${EXPERTS}_k${TOPK}_${mode}"
        log="${OUT}/${tag}.log"
        cmd="ASCEND_RT_VISIBLE_DEVICES=${VISIBLE_DEVICES} MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${port} \
HCCL_BUFFSIZE=800 python3 ${SCRIPT_DIR}/${PY} --backend zbal-dfc --perf-compare-shared \
--hidden ${HIDDEN} --ffn-dim ${FFN} -p ${EP} -t ${t} -e ${EXPERTS} -k ${TOPK} \
-w ${WARMUPS} -i ${ITERS} ${routing_args} --mode ${mode}"
        eval "${cmd}" >"${log}" 2>&1
        line=$(grep '^RESULT_SHAREDCMP ' "${log}" | tail -1)
        if [ -z "${line}" ]; then
            FAILED=$((FAILED + 1))
            printf "%-7s | %-7s | FAILED (log: %s)\n" "${t}" "${mode}" "${log}"
            tail -n 20 "${log}" | sed 's/^/    /'
            continue
        fi
        dfc=$(parse "${line}" dfc_avg_us)
        shared=$(parse "${line}" shared_avg_us)
        serial=$(parse "${line}" serial_avg_us)
        fused=$(parse "${line}" fused_avg_us)
        gain_avg=$(parse "${line}" gain_avg_pct)
        diff=$(parse "${line}" diff)
        printf "%-7s | %-7s | %9s | %9s | %9s | %9s | %10s | %9s\n" \
            "${t}" "${mode}" "${dfc}" "${shared}" "${serial}" "${fused}" \
            "${gain_avg}" "${diff}"
        if awk -v d="${diff}" -v lim="${DIFF_WARN}" 'BEGIN { exit !(d + 0 > lim + 0) }'; then
            echo "    WARN: diff=${diff} > ${DIFF_WARN}: serial and fused math diverge, perf delta is not trustworthy"
            grep -E '^SHAREDCMP_(COLD|BREAKDOWN|TORCHREF|ROWGAP|REPEAT) rank=0 ' "${log}" | sed 's/^/    /'
        fi
    done
done

echo ""
echo "=== Done (logs: ${OUT}) ==="
if [ "${FAILED}" -gt 0 ]; then
    echo "${FAILED} run(s) failed"
    exit 1
fi
