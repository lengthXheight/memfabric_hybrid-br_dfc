#!/bin/bash
set -e
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}"
DEVICES="${1:-0,1,2,3}"
NUM_PROCS=$(echo "${DEVICES}" | awk -F',' '{print NF}')
export HCCL_BUFFSIZE=800 MASTER_ADDR=127.0.0.1 MASTER_PORT=29503
export ZBAL_PROF_ENABLE=1 ZBAL_PROF_DIR=./prof_traces

# hidden ffn_dim num_tokens num_experts num_topk
CONFIGS=(
    "7168 4096 32  64 8"
    "7168 4096 128 64 8"
    "2048 1536 128 64 8"
)
declare -a TAG_LIST=()
REF_TIMES=()
echo "=== dispatch_ffn_combine ZBAL_PROF run: devices=${DEVICES} procs=${NUM_PROCS} ==="
for cfg in "${CONFIGS[@]}"; do
    read -r HIDDEN FFN_DIM NTOK NEXP NTOPK <<< "$cfg"
    TAG="h${HIDDEN}_f${FFN_DIM}_bs${NTOK}"
    TAG_LIST+=("${TAG}")
    echo ""; echo "=== Config: ${TAG} ==="
    rm -rf ./prof_traces && mkdir -p ./prof_traces
    LOG=$(ASCEND_RT_VISIBLE_DEVICES="${DEVICES}" \
        python3 cmp_dispatch_ffn_combine.py --backend zbal-dfc \
            --hidden "${HIDDEN}" --ffn-dim "${FFN_DIM}" \
            -p "${NUM_PROCS}" -t "${NTOK}" \
            -e "${NEXP}" -k "${NTOPK}" -w 5 -i 100 2>&1)
    KERNEL_TIMES=$(echo "${LOG}" | grep -oP 'dispatch_ffn_combine kernel:\s+avg_t=\K[0-9.]+')
    if [ -z "${KERNEL_TIMES}" ]; then echo "ERROR: no kernel times" >&2; echo "${LOG}" >&2; exit 1; fi
    SUM=0; COUNT=0
    for t in ${KERNEL_TIMES}; do
        SUM=$(awk "BEGIN { printf \"%.1f\", ${SUM} + ${t} }"); COUNT=$((COUNT+1))
        echo "  rank $((COUNT-1)) kernel avg_t=${t} us"
    done
    AVG=$(awk "BEGIN { printf \"%.1f\", ${SUM} / ${COUNT} }")
    echo "  => avg across ${COUNT} ranks: ${AVG} us"
    REF_TIMES+=("${AVG}")
    mv prof_traces "prof_traces_${TAG}"
done
echo ""; echo "=== Running parse_trace.py ==="
REF_ARGS=""
for t in "${REF_TIMES[@]}"; do REF_ARGS="${REF_ARGS} --ref-time ${t}"; done
python3 parse_trace.py ${REF_ARGS} "${TAG_LIST[@]/#/prof_traces_}"
echo ""; echo "=== Done ==="
