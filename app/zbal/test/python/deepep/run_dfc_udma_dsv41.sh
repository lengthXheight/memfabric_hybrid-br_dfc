#!/usr/bin/env bash
# Verify the EP==AIV-core-count UDMA dispatch feature on the DeepSeek-v4.1 Flash shape:
#   precision (--check-exact, zero tolerance) + perf (random & skew routing) + ZBAL_PROF trace.
#
# Feature gate (A5): EP == aivNum == 2*ZBAL_DFC_BLOCK_NUM, EP <= 64, balance prefill, non-w2.
# Standard A5 has 56/72 AIV cores, so to make aivNum==EP we launch BLOCK_NUM=EP/2 AIC blocks.
# This reduces GMM cores too (inherent to triggering the feature on this chip); set BLOCK_NUM=0
# to use the physical full core count (feature then only fires if EP happens to equal aivNum).
#
# Usage:
#   bash run_dfc_udma_dsv41.sh                      # EP8 single node, e4m3, prefill, feature on
#   EP=16 NODES=2 TOKENS=8192 bash run_dfc_udma_dsv41.sh
#   EP=64 NODES=8 MASTER_ADDR=<node0-ip> bash run_dfc_udma_dsv41.sh   # multi-node: run on each node with RANK=<idx>
#   QUANT=int8 bash run_dfc_udma_dsv41.sh           # int8 route
#   FEATURE=0 bash run_dfc_udma_dsv41.sh            # MTE baseline (feature off) for comparison
#   SKIP_PRECISION=1 bash run_dfc_udma_dsv41.sh     # perf + prof only
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CMP="$HERE/cmp_dispatch_ffn_combine.py"

# ---- DeepSeek v4.1 Flash shape ----
HIDDEN="${HIDDEN:-5120}"
FFN="${FFN:-2304}"
EXPERTS="${EXPERTS:-384}"
TOPK="${TOPK:-6}"

# ---- run config (override via env) ----
EP="${EP:-8}"                       # total ranks = NODES * PPN; must divide EXPERTS, even, <= 64
NODES="${NODES:-1}"
TOKENS="${TOKENS:-8192}"
QUANT="${QUANT:-e4m3}"              # int8 | e4m3 | e5m2 | w4a8
MODE="${MODE:-prefill}"             # prefill | decode
FEATURE="${FEATURE:-1}"             # 1 = UDMA dispatch feature on, 0 = MTE baseline
BLOCK_NUM="${BLOCK_NUM:-$((EP / 2))}"   # aivNum = 2*BLOCK_NUM; ==EP triggers the feature; 0 = physical full
WARMUPS="${WARMUPS:-5}"
ITERS="${ITERS:-20}"
SKIP_PRECISION="${SKIP_PRECISION:-0}"
OUT="${OUT:-$HERE/dfc_udma_dsv41_out}"
PROF_DIR="${PROF_DIR:-$OUT/prof}"
MEM_MB="${MEM_MB:-61440}"           # per-rank symmetric pool (ZBAL_LOCAL_MEM_SIZE_MB)

# ---- validate ----
if (( EP % 2 != 0 || EP > 64 )); then echo "EP must be even and <= 64 (lane cap), got $EP" >&2; exit 1; fi
if (( EXPERTS % EP != 0 )); then echo "EXPERTS=$EXPERTS not divisible by EP=$EP" >&2; exit 1; fi
if (( EP % NODES != 0 )); then echo "EP=$EP not divisible by NODES=$NODES" >&2; exit 1; fi
PPN=$((EP / NODES))
case "$QUANT" in
    int8) QUANT_FLAG="" ;;
    e4m3) QUANT_FLAG="--w1-fp8 e4m3" ;;
    e5m2) QUANT_FLAG="--w1-fp8 e5m2" ;;
    w4a8) QUANT_FLAG="--w4a8" ;;
    *) echo "QUANT must be int8|e4m3|e5m2|w4a8, got $QUANT" >&2; exit 1 ;;
esac

mkdir -p "$OUT" "$PROF_DIR"

# ---- feature + prof + runtime env ----
export ZBAL_DFC_DISPATCH_UDMA="$FEATURE"
export ZBAL_DFC_BLOCK_NUM="$BLOCK_NUM"
export ZBAL_DFC_BALANCE="${ZBAL_DFC_BALANCE:-1}"
export ZBAL_PROF_ENABLE="${ZBAL_PROF_ENABLE:-1}"
export ZBAL_PROF_DIR="$PROF_DIR"
export ZBAL_PROF_MAX_TRACING_COUNT="${ZBAL_PROF_MAX_TRACING_COUNT:-20480}"
export ZBAL_CMP_PROF_CHUNK="${ZBAL_CMP_PROF_CHUNK:-5}"
export ZBAL_LOCAL_MEM_SIZE_MB="$MEM_MB"
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
# Multi-node rendezvous: launcher injects RANK / MASTER_ADDR; single node defaults to loopback.
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29505}"

COMMON=(--backend zbal-dfc --hidden "$HIDDEN" --ffn-dim "$FFN" -e "$EXPERTS" -k "$TOPK"
        -p "$PPN" --num-nodes "$NODES" --mode "$MODE" $QUANT_FLAG)

echo "=== DFC UDMA feature verify | dsv4.1 h$HIDDEN f$FFN e$EXPERTS k$TOPK ==="
echo "EP=$EP NODES=$NODES PPN=$PPN TOKENS=$TOKENS QUANT=$QUANT MODE=$MODE FEATURE=$FEATURE BLOCK_NUM=$BLOCK_NUM"
echo "aivNum=$((2 * BLOCK_NUM)) (feature fires when == EP=$EP and <=64); OUT=$OUT PROF_DIR=$PROF_DIR"
echo "env: ZBAL_DFC_DISPATCH_UDMA=$ZBAL_DFC_DISPATCH_UDMA ZBAL_DFC_BLOCK_NUM=$ZBAL_DFC_BLOCK_NUM ZBAL_PROF_ENABLE=$ZBAL_PROF_ENABLE"

cd "$HERE"

# ---- 1. precision gate: zero-tolerance closed-form check ----
if [[ "$SKIP_PRECISION" != "1" ]]; then
    echo "=== [1/3] precision --check-exact (random routing) ==="
    python "$CMP" "${COMMON[@]}" -t "$TOKENS" --check-exact --perf-routing random \
        2>&1 | tee "$OUT/precision_exact.log"
    echo "=== [1b] precision --check-exact (skew routing) ==="
    python "$CMP" "${COMMON[@]}" -t "$TOKENS" --check-exact --perf-routing skew \
        2>&1 | tee "$OUT/precision_exact_skew.log"
fi

# ---- 2. perf: random routing ----
echo "=== [2/3] perf random (w$WARMUPS i$ITERS) ==="
python "$CMP" "${COMMON[@]}" -t "$TOKENS" -w "$WARMUPS" -i "$ITERS" --perf-routing random \
    2>&1 | tee "$OUT/perf_random.log"

# ---- 3. perf: skew routing ----
echo "=== [3/3] perf skew (w$WARMUPS i$ITERS) ==="
python "$CMP" "${COMMON[@]}" -t "$TOKENS" -w "$WARMUPS" -i "$ITERS" --perf-routing skew \
    2>&1 | tee "$OUT/perf_skew.log"

echo "=== done | logs: $OUT/*.log | prof trace: $PROF_DIR ==="
echo "RESULT lines:"
grep -hE 'RESULT|PASS|FAIL|EXACT' "$OUT"/perf_*.log "$OUT"/precision_*.log 2>/dev/null | tail -40 || true
