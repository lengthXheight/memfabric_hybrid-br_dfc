#!/usr/bin/env bash
# Alternating prof-off/on reproduction rounds for the dfc count bug
# (expert_token_nums corruption). Odd rounds run with the ZBAL_PROF ring off
# (live reproduction rate on this binary+machine), even rounds with it on
# (probe data + suppression measurement). Trace dumps only land when the live
# processes receive SIGUSR1 (signal_handler -> Communicator::DumpAllComm);
# normal exit does NOT dump, so the runner signals the ranks once the
# precision verdicts are printed, before the process tree goes away.
# Usage: bash probe_rounds.sh [rounds] [mode]   (default 6 alt)
#   mode=alt - odd rounds prof off, even rounds on
#   mode=on  - every round prof on (all rounds dump)
set -u
cd "$(dirname "$0")"
source /usr/local/Ascend/ascend-toolkit/set_env.sh

ROUNDS=${1:-6}
MODE=${2:-alt}
cleanup_shm() {
    find /dev/shm -maxdepth 1 \( -name 'shm_state-*' -o -name 'sem.mp-*' -o -name '7D2CF664*' \) -delete
}
cleanup_shm

for R in $(seq 1 "$ROUNDS"); do
    D=/home/w00802660/pz$R
    mkdir -p "$D"
    PORT=$((38700 + R))
    MPORT=$((39700 + R))
    if [ "$MODE" = "on" ] || [ $((R % 2)) -eq 0 ]; then
        # SKIP_TEARDOWN keeps the normal return path so communicator destroy
        # runs and the ZBAL_PROF rings land as trace_view_*.json (the default
        # os._exit path skips teardown; SIGUSR1 is useless here - the spawn
        # parent's default disposition is terminate, RC=138).
        PROFENV="ZBAL_PROF_ENABLE=1 ZBAL_PROF_DIR=$D ZBAL_CMP_SKIP_TEARDOWN=1"
        ONOFF=1
    else
        PROFENV="ZBAL_DUMMY=1"
        ONOFF=0
    fi

    env $PROFENV ASCEND_MF_STORE_URL=tcp://127.0.0.1:$PORT ZBAL_STORE_PORT=$PORT MASTER_PORT=$MPORT \
        MF_LOG_LEVEL=3 ZBAL_LOCAL_MEM_SIZE_MB=40960 ZBAL_CMP_HANG_TIMEOUT=900 \
        ZBAL_DFC_BALANCE_TOKEN=256 \
        ZBAL_CMP_PLANDUMP=1 \
        timeout -k 30 1000 python3 cmp_dispatch_ffn_combine.py --backend zbal-dfc -p 8 -t 1024 \
        --hidden 7168 --ffn-dim 4096 -e 256 -k 6 --mode prefill --perf-routing normal \
        --check-precision --precision-rtol 6e-2 -w 3 -i 5 > /home/w00802660/.pz$R.log 2>&1 &
    PYPID=$!

    # A healthy round needs ~200s (prefill t1024-k6 with the reference pass) and
    # the profiling rounds add the trace dump on top; a tighter watchdog turns
    # normal slowness into phantom kernel hangs.
    C=0
    for i in $(seq 1 240); do
        sleep 5
        C=$(grep -ac 'PRECISION backend=zbal-dfc' /home/w00802660/.pz$R.log)
        C=${C:-0}
        [ "$C" -ge 8 ] && break
        kill -0 $PYPID 2>/dev/null || break
    done

    wait $PYPID
    RC=$?
    pkill -9 -f '[c]mp_dispatch_ffn_combine' 2>/dev/null

    P=$(grep -ac PASS /home/w00802660/.pz$R.log)
    MIS=$(grep -ac 'COUNTS rank=.* MISMATCH' /home/w00802660/.pz$R.log)
    AIC=$(grep -ac EZ9999 /home/w00802660/.pz$R.log)
    J=$(ls "$D" | wc -l)
    echo "PZ_R${R}=${RC} ON=${ONOFF} P=${P:-0} MIS=${MIS:-0} AIC=${AIC:-0} J=${J}"

    if [ "$ONOFF" -eq 1 ]; then
        python3 flagprobe_decode.py "$D" > /home/w00802660/.pzdec$R.txt 2>&1
        EV=$(grep -ac 'ts=' /home/w00802660/.pzdec$R.txt)
        UBNE=$(grep -ac 'UB!=GM' /home/w00802660/.pzdec$R.txt)
        echo "PZ_DEC${R} EV=${EV:-0} UBNE=${UBNE:-0}"
    fi
    cleanup_shm
    sleep 12
done
echo PZ_ALLDONE
