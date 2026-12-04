#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under Mulan PSL v2. See LICENSE for details.
# Run on one A5 EP4 node. --resume-nd finishes the base/ND comparisons from w4a8_port_vzijgW3o.
set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }
[[ $# -le 1 ]] || die "Usage: bash $0 [previous-run/sites | --resume-nd]"
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
base=3a9859f56b0c40bc30c059eb897a9898e81751b1
head=$(git -C "$repo" rev-parse HEAD)
catlass=0c1b33a001cfaacefd1de2a1a94bfe540747c538
resume_nd=0
site_arms=(base nd)
if [[ ${1:-} == --resume-nd ]]; then
    resume_nd=1
    reuse="$here/dfc_logs/w4a8_port_vzijgW3o/sites"
    head=10d4816438e701709946afa05d0c885048920cd4
    [[ -d $reuse ]] || die "Missing saved builds: $reuse"
    git -C "$here" diff --quiet "$head" -- cmp_dispatch_ffn_combine.py fp4_reference.py utils.py ||
        die "Python benchmark inputs differ from the original run at $head"
else
    reuse=${1:+$(realpath "$1")}
    site_arms+=(nz)
    git -C "$repo" diff --quiet HEAD -- app/zbal/src app/zbal/script app/zbal/fkl app/zbal/test/python/deepep ||
        die "Commit changes to the wheel or harness first. A/B builds use commit $head."
fi
git -C "$repo" merge-base --is-ancestor "$base" "$head" || die "HEAD must contain the port baseline $base"
git -C "$here" ls-files --error-unmatch run_w4a8_port_ab.sh w13_fp4_nz.patch >/dev/null ||
    die "Commit the port and its harness before running"

mkdir -p "$here/dfc_logs"
out=$(mktemp -d "$here/dfc_logs/w4a8_port_XXXXXXXX")
sites=${reuse:-$out/sites}
summary=$out/summary.txt
echo "Logs: $out   Sites: $sites"
echo "base=$base candidate=$head CATLASS=$catlass" | tee "$summary"
if (( resume_nd )); then
    echo "resume_nd sites=$sites  previous mixed passes=5  pending=12 mixed, 18 p50" | tee -a "$summary"
fi
export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}

build_sites() {
    local scratch arm rev src cache
    scratch=$(mktemp -d "$out/build_XXXXXXXX")
    mkdir "$sites"
    cache="$repo/app/zbal/third_party/catlass"
    if [[ -e "$cache/.git" ]] && git -C "$cache" cat-file -e "$catlass^{commit}" 2>/dev/null; then
        git clone --quiet --shared --no-checkout "$cache" "$scratch/catlass"
        git -C "$scratch/catlass" checkout --quiet --detach "$catlass"
    else
        git clone --quiet --depth 1 --branch v1.6.3 https://gitcode.com/cann/catlass "$scratch/catlass"
    fi
    [[ $(git -C "$scratch/catlass" rev-parse HEAD) == "$catlass" ]] || die "Unexpected CATLASS revision"
    for arm in base nd; do
        rev=$base
        [[ $arm != nd ]] || rev=$head
        src=$scratch/$arm
        git clone --quiet --shared --no-checkout "$repo" "$src"
        git -C "$src" checkout --quiet --detach "$rev"
        if [[ $arm == base ]]; then
            # new1 changed the shared UDMA metadata. All wheels need the matching SMEM and HYBM libraries.
            bash "$src/script/build_and_pack_run.sh" --build_python OFF
            mkdir "$sites/mf"
            cp "$src/output/smem/lib64/libmf_smem.so" "$src/output/hybm/lib64/libmf_hybm_core.so" "$sites/mf/"
        fi
        mkdir -p "$src/app/zbal/third_party"
        ln -s "$scratch/catlass" "$src/app/zbal/third_party/catlass"
        bash "$src/app/zbal/script/build.sh" --chips A5
        python3 -m pip install --no-index --no-deps --target "$sites/$arm" "$src"/app/zbal/output/memfabric_zbal*.whl
    done
    src=$scratch/nd
    git -C "$src" apply "$here/w13_fp4_nz.patch"
    cmake -S "$src/app/zbal/fkl" -B "$src/app/zbal/build/fkl"
    cmake --build "$src/app/zbal/build/fkl" --parallel 16
    cp -a "$sites/nd" "$sites/nz"
    cp "$src/app/zbal/build/fkl/libzbal_dfc_kernel.so" "$sites/nz/zbal/kernels/"
    (cd "$sites" && sha256sum mf/*.so {base,nd,nz}/zbal/kernels/libzbal_dfc_kernel.so > kernels.sha256)
    echo "$base $head $catlass" > "$sites/revisions"
    rm -rf -- "$scratch"
}

if [[ -z $reuse ]]; then
    (set -e; build_sites) 2>&1 | tee "$out/build.log"
fi
[[ $(cat "$sites/revisions") == "$base $head $catlass" ]] || die "Build revisions differ from this run"
artifacts=(mf/libmf_smem.so mf/libmf_hybm_core.so)
for arm in "${site_arms[@]}"; do artifacts+=("$arm/zbal/kernels/libzbal_dfc_kernel.so"); done
(cd "$sites" && for file in "${artifacts[@]}"; do
    awk -v path="$file" '$2 == path || $2 == "*" path' kernels.sha256 |
        sha256sum -c - || die "Missing or invalid checksum for $file"
done) || die "Kernel integrity check failed in $sites"
if (( ! resume_nd )) &&
    cmp -s "$sites/nd/zbal/kernels/libzbal_dfc_kernel.so" "$sites/nz/zbal/kernels/libzbal_dfc_kernel.so"; then
    die "ND and nZ kernels are identical"
fi
export MEMFABRIC_HYBRID_LIBRARY_PATH="$sites/mf"
export LD_LIBRARY_PATH="$sites/mf${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}
for arm in "${site_arms[@]}"; do
    rev=$head
    [[ $arm != base ]] || rev=$base
    grep -Fxq "commit id: $rev" "$sites/$arm/zbal/VERSION" || die "Wrong wheel in $sites/$arm"
    PYTHONPATH="$sites/$arm${PYTHONPATH:+:$PYTHONPATH}" \
    LD_LIBRARY_PATH="$sites/$arm/zbal/kernels${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python3 - "$sites/$arm" <<'PY'
from pathlib import Path
import sys
import torch
import zbal

package = Path(sys.argv[1], "zbal").resolve()
if torch.npu.device_count() != 4:
    sys.exit(f"ERROR: EP4 needs exactly four visible NPUs, found {torch.npu.device_count()}")
kernel = package / "kernels/libzbal_dfc_kernel.so"
mapped = {line.split(maxsplit=5)[-1].strip() for line in Path("/proc/self/maps").read_text().splitlines()}
if Path(zbal.__file__).resolve().parent != package or zbal.chip_type != "A5" or str(kernel) not in mapped:
    sys.exit(f"ERROR: Expected A5 package {package} and its kernel {kernel}, imported {zbal.__file__}")
PY
done

unset MF_CONFIG_STORE_URL
export MASTER_ADDR=127.0.0.1 RANK=0 WORLD_SIZE=1 ZBAL_DFC_WEIGHT_UDMA=1 ZBAL_OFF_W2_RATIO=50
export ZBAL_FP8_ND_B=1 ZBAL_CMP_PROF_CHUNK=5 ZBAL_PROF_ENABLE=0 ZBAL_CMP_SKIP_TEARDOWN=0
export ZBAL_CMP_HANG_TIMEOUT=${ZBAL_CMP_HANG_TIMEOUT:-900}
store_port=${ZBAL_STORE_PORT:-38350}
master_port=${MASTER_PORT:-37505}
echo "EP4 devices=$ASCEND_RT_VISIBLE_DEVICES topk=8 experts=128 BF16 bench=7168x4096 warmup=5 iters=15 offload=50%" \
    | tee -a "$summary"

case_index=0
failures=0
record_failure() {
    echo "FAIL $*" | tee -a "$summary" >&2
    (( resume_nd )) || exit 1
    failures=$((failures + 1))
}
run_case() {
    local kind=$1 mode=$2 tokens=$3 routing=$4 quant=$5 arm kernel label dir p50 ranks status
    local hidden=7168 ffn=4096 balance=${6:-1} maxout=$((tokens * 8 * 4)) relay=0
    local -a args=() arms=(base nd)
    local -A times=()
    [[ $mode != decode ]] || balance=0
    if [[ $kind == exact ]]; then
        args+=(--check-exact --exact-family mixed)
        hidden=3072
        ffn=2048
        if [[ $quant == w4 && $tokens == 576 ]]; then
            hidden=3136
            ffn=2176
        fi
    fi
    case $quant in
        w4) args+=(--w4a8); kernel=DfcFp4E2m1W4A8 ;;
        w8|relay) args+=(--w1-fp8 e4m3); kernel=DfcFp8E4m3
            if [[ $quant == relay ]]; then relay=1; fi ;;
        shared) args+=(--shared-expert); kernel=DfcInt8 ;;
        offload) args+=(--w1-fp8 e4m3 --w2-offload); kernel=DfcFp8E4m3 ;;
    esac
    if [[ $routing == uniform ]]; then
        args+=(--uniform-routing)
    else
        args+=(--perf-routing "$routing")
    fi
    if (( case_index % 2 )); then arms=(nd base); fi
    if [[ $mode == prefill && $balance == 0 ]]; then
        # Uniform routing receives exactly tokens * topk rows per rank before any balancing.
        # This exercises the candidate's pre-bootstrap workspace query with that local capacity.
        arms=(nd)
        maxout=$((tokens * 8))
    elif (( ! resume_nd )) && [[ $quant == w4 && $mode == prefill ]]; then
        arms+=(nz)
    fi
    case_index=$((case_index + 1))
    label=$kind-$quant-$mode-$tokens-$routing-bal$balance
    for arm in "${arms[@]}"; do
        dir=$out/$label-$arm
        mkdir "$dir"
        echo "Running $label $arm  $dir/run.log"
        local -a layout=()
        if [[ $arm == nz ]]; then layout+=(--w13-fp4-nz); fi
        status=0
        (cd "$dir" && PYTHONPATH="$sites/$arm${PYTHONPATH:+:$PYTHONPATH}" \
            LD_LIBRARY_PATH="$sites/$arm/zbal/kernels${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            MASTER_PORT=$master_port ZBAL_STORE_PORT=$store_port ASCEND_MF_STORE_URL="tcp://127.0.0.1:$store_port" \
            ZBAL_CMP_KERNEL_PREFIX="$kernel"Bf16"${mode^}" ZBAL_DFC_BALANCE=$balance \
            ZBAL_DFC_COMBINE_RELAY_ENABLE=$relay ZBAL_EXACT_MAXOUT=$maxout ZBAL_CMP_MAXOUT=$maxout \
            python3 -u "$here/cmp_dispatch_ffn_combine.py" --backend zbal-dfc -p 4 -e 128 -k 8 \
                --mode "$mode" -t "$tokens" --hidden "$hidden" --ffn-dim "$ffn" -w 5 -i 15 \
                "${args[@]}" "${layout[@]}") 2>&1 | tee "$dir/run.log" || status=$?
        store_port=$((store_port + 1))
        master_port=$((master_port + 1))
        if (( status )); then
            record_failure "$label $arm exit=$status log=$dir/run.log"
            continue
        fi
        if [[ $kind == exact ]]; then
            ranks=$(grep -oE 'rank=[0-3] PASS bad=0/' "$dir/run.log" | sort -u | wc -l) || true
            if [[ $ranks -ne 4 ]]; then
                record_failure "$label $arm expected 4 exact PASS ranks, found $ranks in $dir/run.log"
                continue
            fi
            echo "$label $arm mixed ${hidden}x${ffn} maxout=$maxout PASS 4/4" | tee -a "$summary"
        else
            p50=$(awk '/^RESULT / { rows++; for (i=2;i<=NF;i++) if ($i ~ /^step_p50_us=[0-9]+([.][0-9]+)?$/)
                           { split($i,f,"="); value=f[2] } } END { if (rows!=1 || value+0<=0) exit 1; print value }' \
                      "$dir/run.log") || {
                record_failure "$label $arm expected one positive step_p50_us in $dir/run.log"
                continue
            }
            times[$arm]=$p50
            echo "$label $arm p50_us=$p50" | tee -a "$summary"
        fi
    done
    if [[ $kind == bench && -n ${times[base]:-} && -n ${times[nd]:-} ]]; then
        awk -v tag="$label" -v b="${times[base]}" -v n="${times[nd]}" -v z="${times[nz]:-}" \
            'BEGIN {printf "%s ND gain vs base=%+.2f%%",tag,100*(1-n/b);
                    if (z!="") printf "  nZ gain vs ND=%+.2f%%",100*(1-z/n); print ""}' | tee -a "$summary"
    fi
}

if (( ! resume_nd )); then
    run_case exact decode 32 uniform w4
    run_case exact prefill 448 uniform w4 0
    run_case exact prefill 448 normal w4
fi
run_case exact prefill 576 hotrank w4
# At EP4 each of eight experts receives 4096 rows, enough to keep 2048 and migrate a full 2048-row slice.
run_case exact prefill 1024 hotrank w4
for kind in exact bench; do
    run_case "$kind" prefill 448 normal shared
    run_case "$kind" prefill 576 hotrank offload
    run_case "$kind" prefill 576 hotrank relay
done
run_case exact prefill 448 normal w8
for spec in 'decode 32 uniform' 'prefill 448 normal' 'prefill 576 normal' 'prefill 576 hotrank'; do
    read -r mode tokens routing <<< "$spec"
    if (( resume_nd )) && [[ $mode == decode ]]; then continue; fi
    for quant in w4 w8; do run_case bench "$mode" "$tokens" "$routing" "$quant"; done
done
if (( resume_nd )); then
    exact_pass=$(grep -c '^exact-.* PASS 4/4$' "$summary" || true)
    bench_done=$(grep -c '^bench-.* p50_us=' "$summary" || true)
    echo "COVERAGE mixed=$exact_pass/12 p50=$bench_done/18" | tee -a "$summary"
    if (( ! failures && (exact_pass != 12 || bench_done != 18) )); then
        record_failure "Missing results from the base/ND matrix"
    fi
fi
if (( failures )); then
    echo "INCOMPLETE failed=$failures  $summary" | tee -a "$summary"
    exit 1
fi
echo "COMPLETE  $summary" | tee -a "$summary"
