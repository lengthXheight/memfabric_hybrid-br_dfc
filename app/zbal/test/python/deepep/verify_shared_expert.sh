#!/bin/bash
# Verification driver for the fused shared expert of dispatch_ffn_combine.
#   int8 on A3 and A5 (quant_mode=1 + int8 weights)
#   MX fp8 on A5 (quant_mode=1 + --w1-fp8 weights)
#   Both scenarios: MODE=prefill (default) and MODE=decode.
#
# Two tiers:
#   exact      closed-form check of shared math and routed-output cleanliness.
#   precision  random weights vs cmp's fp32 reference, matching run_precision.sh.
#
# Every check runs twice by default (VERIFY_CONTROL=1): once without --shared-expert (the
# fused-off control) and once with it. A shared run that fails while its control passes pins
# the defect on the shared path; a shared run that fails together with its control is a
# common-path defect that reproduces with fusion disabled.
#
# Usage:
#   bash verify_shared_expert.sh exact          [devices]   # int8 (A3/A5)
#   bash verify_shared_expert.sh precision      [devices]   # int8 (A3/A5)
#   bash verify_shared_expert.sh int8           [devices]   # both int8 tiers (A3/A5)
#   bash verify_shared_expert.sh fp8-exact      [devices]   # MX fp8 (A5)
#   bash verify_shared_expert.sh fp8-precision  [devices]   # MX fp8 (A5)
#   bash verify_shared_expert.sh fp8            [devices]   # both fp8 tiers (A5)
#   bash verify_shared_expert.sh all            [devices]   # arch tiers: int8 on A3; int8 + fp8 on A5
#   TOKENS=8192 bash verify_shared_expert.sh fp8 [devices]   # single-point scale run
#   MODE=decode bash verify_shared_expert.sh fp8 [devices]   # decode scenario with the shared expert
#   MODE=decode bash verify_shared_expert.sh int8 [devices]  # decode, int8 shared route (A3/A5)
#   VERIFY_CONTROL=0 bash verify_shared_expert.sh fp8        # shared runs only (half the runtime)
#
# `devices` is the card pool string (default 0,1,...,7); only the first EP cards of the pool are used.
#
# Env overrides:
#   HIDDEN/FFN/EXPERTS/TOPK/EP   shape (default 5120/2304/144/6/8; fp8 arms need HIDDEN%64==0, FFN%128==0)
#   FP8_FMT                      MX format for the fp8 arms: e4m3 (default) or e5m2
#   MODE                         prefill (default) or decode; both run the shared-expert route
#   VERIFY_ARCH                  a3|a5; overrides the SoC probe used to pick the `all` tiers
#   TOKENS                       run each tier's sweep at this single token count instead of its
#                                built-in list (exact 8/25/70, precision 25/32/70)
#   ZBAL_EXACT_MAXOUT            exact tier's workspace rows (default tokens*topk*EP, the worst case);
#                                at TOKENS>=1024 set it to tokens*topk (printed as `tight`) to fit
#   PREC_RTOL                    precision threshold (default 5e-2)
#   VERIFY_CONTROL               1 (default): pair every check with a fused-off control run
#   VERIFY_RETRY                 1 (default): retry once on a fresh port when the bootstrap store is
#                                unavailable ('ret=-15', left behind by a killed child)
#   VERIFY_OUT                   log directory (default ${SCRIPT_DIR}/.verify_shared_XXXXXX, like run_cmp.sh)
#   MASTER_ADDR / MASTER_PORT    HCCL rendezvous base (default 127.0.0.1:29505, as in run_cmp.sh); each
#                                run takes the next port so a stale store cannot poison the next run
#
# Prerequisite: the zbal wheel is built and pip-installed on every device and CANN is sourced.

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}"
PY="cmp_dispatch_ffn_combine.py"

ACTION=${1:-all}
if [ $# -gt 0 ]; then shift; fi
if [[ "${1:-}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    DEVICES="$1"
else
    DEVICES="0,1,2,3,4,5,6,7"
    # DEVICES="8,9,10,11,12,13,14,15"
fi

HIDDEN=${HIDDEN:-5120}
FFN=${FFN:-2304}
EXPERTS=${EXPERTS:-144}
TOPK=${TOPK:-6}
EP=${EP:-8}
RTOL=${PREC_RTOL:-5e-2}
FP8_FMT=${FP8_FMT:-e4m3}
# Single-point mode: TOKENS replaces both sweeps (the fixed t=32 family/dtype arms stay at 32).
EXACT_TS=${TOKENS:-8 25 70}
PREC_TS=${TOKENS:-25 32 70}
MODE=${MODE:-prefill}
case "${MODE}" in
    prefill|decode) SHARED_FLAG="--shared-expert" ;;
    *)
        echo "MODE must be prefill or decode (got '${MODE}')" >&2
        exit 2
        ;;
esac
CONTROL=${VERIFY_CONTROL:-1}
RETRY=${VERIFY_RETRY:-1}
OUT=${VERIFY_OUT:-$(mktemp -d "${SCRIPT_DIR}/.verify_shared_XXXXXX")}
mkdir -p "${OUT}"

export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
# Same rendezvous convention as run_cmp.sh (default 127.0.0.1:29505), but every run consumes the
# next port: a killed child skips teardown and leaves a half-closed bootstrap store behind, and
# reusing its port turns the next run into a false "zbal world comm create failed: ret=-15".
PORT_BASE=${MASTER_PORT:-29505}
if [ "${PORT_BASE}" -gt 65000 ]; then
    echo "WARNING: MASTER_PORT ${PORT_BASE} leaves no room for the per-run port stride" >&2
fi
PORT_SEQ=0
next_port() {
    local p=$((PORT_BASE + PORT_SEQ))
    PORT_SEQ=$((PORT_SEQ + 1))
    if [ "${p}" -gt 65535 ]; then
        PORT_SEQ=1
        p=$((PORT_BASE + 1))
    fi
    echo "${p}"
}
export HCCL_BUFFSIZE=800
# Set VERIFY_LAUNCH_BLOCKING=1 to turn a cross-core flag deadlock into a visible hang report;
# off by default because it serializes every kernel and makes the sweep much slower.
if [ "${VERIFY_LAUNCH_BLOCKING:-0}" = "1" ]; then
    export ASCEND_LAUNCH_BLOCKING=1
else
    unset ASCEND_LAUNCH_BLOCKING
fi

POOL_SIZE=$(echo "${DEVICES}" | awk -F',' '{print NF}')
if [ "${POOL_SIZE}" -lt "${EP}" ]; then
    echo "WARNING: ep${EP} needs ${EP} cards, pool has ${POOL_SIZE} (${DEVICES})" >&2
fi
VISIBLE=$(echo "${DEVICES}" | awk -F',' -v n="${EP}" '{for (i = 1; i <= n; i++) printf (i > 1 ? "," : "") $i}')

# The shared branch follows the arch: int8 legs on A3 and A5, plus the MX fp8 legs on A5. Probe the SoC the same
# way cmp does (device name contains 950), VERIFY_ARCH overrides the probe.
detect_arch() {
    case "${VERIFY_ARCH:-}" in
        a3|a5) echo "${VERIFY_ARCH}"; return ;;
    esac
    local name
    name=$(python3 -c 'import torch, torch_npu; print(torch.npu.get_device_name(0))' 2>/dev/null)
    case "${name}" in
        *950*) echo a5 ;;
        *)     echo a3 ;;
    esac
}
ARCH=$(detect_arch)

echo "Logs: ${OUT}"
echo "arch: ${ARCH} (fp8_fmt=${FP8_FMT}, mode=${MODE}, control=${CONTROL})"
echo "shape: hidden=${HIDDEN} ffn=${FFN} experts=${EXPERTS} topk=${TOPK} ep=${EP} devices=${VISIBLE}"
echo "tokens: exact=[${EXACT_TS}] precision=[${PREC_TS}] maxout=${ZBAL_EXACT_MAXOUT:-<worst case tokens*topk*ep>}"
if [[ "${TOKENS:-}" =~ ^[0-9]+$ ]] && [ "${TOKENS}" -ge 1024 ]; then
    echo "NOTE: large TOKENS reserves tokens*topk*ep workspace rows by default; if the launch does not"
    echo "      fit, rerun with ZBAL_EXACT_MAXOUT=\$((TOKENS * TOPK)) (uniform routing fills exactly that)."
fi
LEFTOVERS=$(pgrep -f "${PY}" 2>/dev/null | head -8 | tr '\n' ' ')
if [ -n "${LEFTOVERS}" ]; then
    echo "WARNING: leftover ${PY} processes (pids: ${LEFTOVERS}) hold the bootstrap store and cause" >&2
    echo "         'ret=-15'; kill them by pid before trusting this sweep's failures." >&2
fi

FAILS=0
SUMMARY=()

# verdict <tier> <rc> <log> -> PASS/FAIL
# The precision tiers print their verdict instead of raising, so a clean exit still needs the
# per-rank PASS lines and no FAIL/MISMATCH line.
verdict() {
    local tier=$1 rc=$2 log=$3
    if [ "${rc}" -ne 0 ]; then echo FAIL; return; fi
    if [ "${tier}" = "precision" ]; then
        if grep -q '^PRECISION .*PASS' "${log}" \
            && ! grep -q '^PRECISION .*FAIL' "${log}" \
            && ! grep -q '^COUNTS .*MISMATCH' "${log}"; then
            echo PASS
        else
            echo FAIL
        fi
        return
    fi
    echo PASS
}

# run_cmp <label> <log> [cmp args...] -> returns cmp's exit code
# Each attempt takes a fresh port; a stale bootstrap store ('ret=-15') is retried once because it is
# a harness-leftover artifact, never an operator result.
run_cmp() {
    local label=$1 log=$2 attempt port rc
    shift 2
    : > "${log}"
    for attempt in 1 2; do
        port=$(next_port)
        echo "" >> "${log}"
        echo "=== attempt ${attempt} port ${port} ===" >> "${log}"
        echo ""
        echo "--- ${label} (attempt ${attempt}, port ${port}) ---"
        ASCEND_RT_VISIBLE_DEVICES="${VISIBLE}" MASTER_PORT="${port}" \
            python3 "${SCRIPT_DIR}/${PY}" \
                --backend zbal-dfc -p "${EP}" \
                --hidden "${HIDDEN}" --ffn-dim "${FFN}" -e "${EXPERTS}" -k "${TOPK}" \
                "$@" >> "${log}" 2>&1
        rc=$?
        [ "${rc}" -eq 0 ] && return 0
        if [ "${RETRY}" = "1" ] && [ "${attempt}" -lt 2 ] \
            && grep -q 'world comm create failed: ret=-15' "${log}"; then
            echo "  bootstrap store was unavailable on port ${port}; retrying on a fresh port"
            continue
        fi
        return "${rc}"
    done
}

record() {  # record <label> <status> <log> [note]
    local note=${4:-}
    SUMMARY+=("$(printf '%-36s %-5s %s%s' "$1" "$2" "$3" "${note:+  [${note}]}")")
    if [ "$2" != "PASS" ]; then
        FAILS=$((FAILS + 1))
        echo "  $2; first failures:"
        local pat='^(EXACT .*FAIL|PRECISION .*FAIL|COUNTS .*MISMATCH|COUNTS .*SKIP'
        pat="${pat}|RANK_FAILED|RUN_FAILED|Traceback)"
        grep -E "${pat}" "$3" | head -8 | sed 's/^/    /'
    fi
}

# check_pair <tier> <label> <logstem> [cmp args...]
# Runs the fused-off control first (VERIFY_CONTROL=1) and the shared run second; both rows land in
# the summary so a failure is attributable without reading logs.
check_pair() {
    local tier=$1 label=$2 stem=$3
    local ctl=PASS ctl_log="${stem}_fused-off.log" sh_log="${stem}_shared.log" rc s
    shift 3
    if [ "${CONTROL}" = "1" ]; then
        run_cmp "${label} (fused off)" "${ctl_log}" "$@"
        ctl=$(verdict "${tier}" $? "${ctl_log}")
        record "${label} (fused off)" "${ctl}" "${ctl_log}"
    fi
    run_cmp "${label}" "${sh_log}" "$@" ${SHARED_FLAG}
    rc=$?
    s=$(verdict "${tier}" "${rc}" "${sh_log}")
    if [ "${s}" = "FAIL" ] && [ "${CONTROL}" = "1" ]; then
        if [ "${ctl}" = "PASS" ]; then
            record "${label}" "${s}" "${sh_log}" "control PASS -> shared path"
        else
            record "${label}" "${s}" "${sh_log}" "control FAIL -> common path (fails without fusion)"
        fi
        return
    fi
    record "${label}" "${s}" "${sh_log}"
}

# --- tier 1: exact (zero tolerance) -------------------------------------------------------------
verify_exact() {
    local t
    # bs < AIC count, remainder split (tokens_core_remain), and an even split.
    for t in ${EXACT_TS}; do
        check_pair exact "exact t=${t}" "${OUT}/exact_t${t}" --check-exact --mode "${MODE}" -t "${t}"
    done
    # mixed family: zero-amax rows (dispatch quant zero path) + alternating-sign w2 diagonal.
    check_pair exact "exact mixed t=32" "${OUT}/exact_mixed" \
        --check-exact --exact-family mixed --mode "${MODE}" -t 32
    # fp16 instantiation (separate TU from the bf16 one).
    check_pair exact "exact fp16 t=32" "${OUT}/exact_fp16" \
        --check-exact --x-fp16 --mode "${MODE}" -t 32
}

# --- tier 2: precision (real random weights, fp32 reference) -------------------------------------
verify_precision() {
    local t
    for t in ${PREC_TS}; do
        check_pair precision "precision t=${t}" "${OUT}/prec_t${t}" --check-precision --mode "${MODE}" \
            -t "${t}" --precision-rtol "${RTOL}"
    done
    check_pair precision "precision fp16 t=32" "${OUT}/prec_fp16" --check-precision --x-fp16 \
        --mode "${MODE}" -t 32 --precision-rtol "${RTOL}"
}

# --- tier 1 (A5): exact MX fp8 (zero tolerance) ---------------------------------------------------
verify_exact_fp8() {
    local t
    # No --x-fp16 arm here: the fp8 unit (50176) pushes the exact payload past fp16's 65504 range.
    for t in ${EXACT_TS}; do
        check_pair exact "fp8 exact t=${t}" "${OUT}/fp8_exact_t${t}" --w1-fp8 "${FP8_FMT}" \
            --check-exact --mode "${MODE}" -t "${t}"
    done
    # mixed family: zero-amax rows (dispatch quant zero path) + alternating-sign w2 diagonal.
    check_pair exact "fp8 exact mixed t=32" "${OUT}/fp8_exact_mixed" --w1-fp8 "${FP8_FMT}" \
        --check-exact --exact-family mixed --mode "${MODE}" -t 32
    # The exact value table is format-independent (e4m3 and e5m2 identical), so one e5m2 arm covers the
    # second payload dtype without doubling the sweep.
    if [ "${FP8_FMT}" != "e5m2" ]; then
        check_pair exact "fp8 exact e5m2 t=32" "${OUT}/fp8_exact_e5m2" --w1-fp8 e5m2 \
            --check-exact --mode "${MODE}" -t 32
    fi
}

# --- tier 2 (A5): precision on the MX fp8 route ---------------------------------------------------
verify_precision_fp8() {
    local t
    for t in ${PREC_TS}; do
        check_pair precision "fp8 precision t=${t}" "${OUT}/fp8_prec_t${t}" --w1-fp8 "${FP8_FMT}" \
            --check-precision --mode "${MODE}" -t "${t}" --precision-rtol "${RTOL}"
    done
    # fp16 activation instantiation (separate TU from the bf16 one).
    check_pair precision "fp8 precision fp16 t=32" "${OUT}/fp8_prec_fp16" --w1-fp8 "${FP8_FMT}" \
        --check-precision --x-fp16 --mode "${MODE}" -t 32 --precision-rtol "${RTOL}"
}

case "${ACTION}" in
    exact)          verify_exact ;;
    precision)      verify_precision ;;
    int8)           verify_exact; verify_precision ;;
    fp8-exact)      verify_exact_fp8 ;;
    fp8-precision)  verify_precision_fp8 ;;
    fp8)            verify_exact_fp8; verify_precision_fp8 ;;
    all)            if [ "${ARCH}" = "a5" ]; then
                        verify_exact
                        verify_precision
                        verify_exact_fp8
                        verify_precision_fp8
                    else
                        verify_exact
                        verify_precision
                    fi ;;
    *)
        echo "usage: bash $0 {exact|precision|int8|fp8-exact|fp8-precision|fp8|all} [devices]" >&2
        exit 2
        ;;
esac

echo ""
echo "=== Summary (arch=${ARCH}, mode=${MODE}, fp8_fmt=${FP8_FMT}, rtol=${RTOL},"
echo "    shape h${HIDDEN}/f${FFN}/e${EXPERTS}/k${TOPK}/p${EP}, control=${CONTROL}) ==="
for row in ${SUMMARY[@]+"${SUMMARY[@]}"}; do
    echo "${row}"
done
if [ "${FAILS}" -gt 0 ]; then
    echo "RESULT: ${FAILS} check(s) not PASS (logs: ${OUT})"
    exit 1
fi
echo "RESULT: ALL PASS (logs: ${OUT})"
