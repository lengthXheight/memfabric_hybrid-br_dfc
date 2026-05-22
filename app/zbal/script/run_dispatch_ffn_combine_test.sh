#!/bin/bash
# Build, install, and run dispatch_ffn_combine precision + perf + cmp tests.
# Usage: bash run_dispatch_ffn_combine_test.sh [--skip-build]

set -e

PROJECT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "${PROJECT_ROOT}"

SKIP_BUILD=0
PRECISION_ITERS=100

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-build) SKIP_BUILD=1; shift ;;
        *) echo "Usage: bash run_dispatch_ffn_combine_test.sh [--skip-build]" >&2; exit 1 ;;
    esac
done

if [[ ${SKIP_BUILD} -eq 0 ]]; then
    CURRENT_BRANCH=$(git branch --show-current)
    if [[ -z "${CURRENT_BRANCH}" ]]; then
        echo "Error: detached HEAD, cannot determine current branch for git pull" >&2
        exit 1
    fi
    CURRENT_REMOTE=$(git config --get "branch.${CURRENT_BRANCH}.remote" || true)
    if [[ -z "${CURRENT_REMOTE}" ]]; then
        CURRENT_REMOTE=$(git remote | head -n 1)
        if [[ -z "${CURRENT_REMOTE}" ]]; then
            echo "Error: no git remote configured, cannot git pull" >&2
            exit 1
        fi
    fi
    echo "==> [1/5] git pull ${CURRENT_REMOTE} ${CURRENT_BRANCH}"
    git pull "${CURRENT_REMOTE}" "${CURRENT_BRANCH}"
    echo "==> [2/5] build zbal wheel"
    (cd "${PROJECT_ROOT}/script" && bash build.sh)
    echo "==> [3/5] install built wheel"
    WHEEL=$(ls -t "${PROJECT_ROOT}/output"/memfabric_zbal-*.whl | head -n 1)
    pip3 install --force-reinstall "${WHEEL}"
fi

export HCCL_BUFFSIZE=800
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29503
export ZBAL_LOCAL_MEM_SIZE_MB="${ZBAL_LOCAL_MEM_SIZE_MB:-10240}"
export ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-1}"

TEST_DIR="${PROJECT_ROOT}/test/python/deepep"
cd "${TEST_DIR}"
DEVICES="${DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
NUM_PROCS=$(echo "${DEVICES}" | awk -F',' '{print NF}')

# ── Configs ─────────────────────────────────────────────────────────
PRECISION_CONFIGS=(
    "dsv3     7168 4096 2 32  32 8"
    "dsv3     7168 4096 4 32  64 8"
    "dsv3     7168 4096 8 8   128 8"
    "qwen3-30b-a3b 2048 1536 2 64  64 8"
    "qwen3-30b-a3b 2048 1536 4 64  64 8"
    "qwen3-30b-a3b 2048 1536 8 128 64 8"
)

echo "=============================================="
echo " dispatch_ffn_combine test suite"
echo " devices: ${DEVICES}  procs: ${NUM_PROCS}"
echo "=============================================="

# ── Precision ───────────────────────────────────────────────────────
echo "==> [4/5] precision test on NPU [${DEVICES}]"
PASS_COUNT=0
FAIL_COUNT=0
for cfg in "${PRECISION_CONFIGS[@]}"; do
    read -r MNAME HIDDEN FFN_DIM NPROC NTOK NEXP NTOPK <<< "$cfg"
    [[ ${NPROC} -gt ${NUM_PROCS} ]] && continue
    echo "=== ${MNAME} h${HIDDEN} ep${NPROC} bs${NTOK} ---"
    if ASCEND_RT_VISIBLE_DEVICES="${DEVICES}" python3 test_dispatch_ffn_combine.py \
        --num-processes "${NPROC}" --num-tokens "${NTOK}" \
        --hidden "${HIDDEN}" --ffn-dim "${FFN_DIM}" \
        --num-experts "${NEXP}" --num-topk "${NTOPK}" \
        --num-iters "${PRECISION_ITERS}"; then
        echo "=== ${MNAME} h${HIDDEN} ep${NPROC} bs${NTOK}: PASSED ==="
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "=== ${MNAME} h${HIDDEN} ep${NPROC} bs${NTOK}: FAILED ==="
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
done
echo "==> Precision: ${PASS_COUNT} passed, ${FAIL_COUNT} failed"

# ── Standalone zbal-dfc perf ─────────────────────────────────────────
# ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 cmp_dispatch_ffn_combine.py \
#     --backend zbal-dfc --hidden 7168 --ffn-dim 4096 -p 4 -t 32 -e 64 -k 8 -w 10 -i 100

# ── Cross-backend comparison ────────────────────────────────────────
echo "==> [5/5] cmp on NPU [${DEVICES}]"
bash run_cmp.sh "${DEVICES}" -w 10 -i 100

echo "==> All done"
