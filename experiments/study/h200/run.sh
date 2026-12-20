#!/bin/bash
# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
# H200 re-measure of the phase-2a KernelBench winners (#147). No LLM calls.
#   run.sh <ssh-target> "<gpu indices>" <deadline, e.g. 2026-12-20T11:20:00Z> [problem ...]
# One worker per GPU index takes problems from the queue in the preregistered order. A worker
# starts a problem only before START_BY (deadline - 30 min); everything is killed at the deadline.
set -u
H=$1; GPUS=($2); DEADLINE=$3; shift 3
KIT=$(cd "$(dirname "$0")" && pwd); S=~/.xtmp/study; SNAP=$S/snap20; K=$SNAP/examples/kernelbench; D=${H200_DIR:-$S/h200}; OUT=$D/out
IMG=pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel
source ~/src/openevolve-bedrock/.venv/bin/activate
export PYTHONPATH=$SNAP/src KB_HOST=$H KB_HOME=$S/snap3/examples/kernelbench/.cache OE_BEDROCK_FITNESS_INTEGRITY=1
ORDER=(level2_78_ConvTranspose3d_Max_Max_Sum level2_50_ConvTranspose3d_Scaling_AvgPool_BiasAdd_Scaling
       level2_95_Matmul_Add_Swish_Tanh_GELU_Hardtanh level2_30_Gemm_GroupNorm_Hardtanh
       level2_22_Matmul_Scale_ResidualAdd_Clamp_LogSumExp_Mish level1_100_HingeLoss
       level1_52_Argmin_over_a_dimension level1_70_conv_transposed_3D__asymmetric_input__square_kernel
       level2_49_ConvTranspose3d_Softmax_Sigmoid level2_47_Conv3d_Mish_Tanh
       level1_54_conv_standard_3D__square_input__square_kernel level2_12_Gemm_Multiply_LeakyReLU
       level2_93_ConvTranspose2d_Add_Min_GELU_Multiply level1_12_Matmul_with_diagonal_matrices_)
[ $# -gt 0 ] && ORDER=("$@")
end_s=$(date -j -u -f %Y-%m-%dT%H:%M:%SZ "$DEADLINE" +%s); start_by=$((end_s - 1800))
mkdir -p $OUT/queue; rm -rf $OUT/queue/*
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUT/run.log; }
ssh_() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$H" "$@"; }
docker_() {  # gpu, then the command run in the container, in ~/oeb-kernelbench
  echo "cd ~/oeb-kernelbench && docker run --rm --gpus device=$1 --ipc=host --network none -u \$(id -u):\$(id -g) \
-e HOME=/tmp -e USER=oeb -e LOGNAME=oeb -v \$PWD:\$PWD -w \$PWD $IMG $2"; }
prob_env() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['spec']['env']['KB_PROBLEM'])" $D/$1/results.json; }

ssh-add ~/.ssh/oeb-h200 2>/dev/null || true
NOISE_PROBLEM=level2_78_ConvTranspose3d_Max_Max_Sum
log "setup on $H, GPUs ${GPUS[*]}, deadline $DEADLINE"
KB_GPUS=device=${GPUS[0]} python3 $K/prepare.py >> $OUT/run.log 2>&1 || { log "prepare failed"; exit 1; }
ssh_ "docker image inspect $IMG >/dev/null" || { log "image missing on host: stopping"; exit 3; }
scp -q -o BatchMode=yes $K/bar.py $K/roofline.py $KIT/noise_kb.py "$H":oeb-kernelbench/ || { log "scp failed"; exit 1; }
ssh_ "nvidia-smi --query-gpu=index,name,clocks.max.sm,power.limit --format=csv; nproc; uptime" >> $OUT/run.log 2>&1

# timing-noise check (#147): the reference re-timed 5 times in one container, on the first GPU
ssh_ "$(docker_ ${GPUS[0]} "python noise_kb.py problems/$NOISE_PROBLEM.py 5")" 2>> $OUT/run.log | grep '^{' | tail -1 > $OUT/noise.json
log "noise: $(cat $OUT/noise.json)"
if [ -n "${NOISE_MAX_CV:-}" ] && ! python3 -c "import json,sys;sys.exit(json.load(open('$OUT/noise.json'))['cv']>float('$NOISE_MAX_CV'))"; then
  log "noise above $NOISE_MAX_CV: stopping before any re-measure"; exit 2
fi

worker() {
  local g=$1 p kbp
  for p in "${ORDER[@]}"; do
    mkdir $OUT/queue/$p 2>/dev/null || continue          # claimed by another worker
    if [ "$(date +%s)" -ge $start_by ]; then log "gpu $g: past start-by, not starting $p"; return; fi
    log "gpu $g: $p start"
    if ! grep -q bar_ms $OUT/bar_$p.jsonl 2>/dev/null || ! grep -q bound_ms $OUT/roofline_$p.jsonl 2>/dev/null; then
    ssh_ "mkdir -p ~/oeb-kernelbench/p_$p && cp ~/oeb-kernelbench/problems/$p.py ~/oeb-kernelbench/p_$p/"
    ssh_ "$(docker_ $g "python bar.py problems out/bar_$p.jsonl $p")" >> $OUT/run.log 2>&1
    ssh_ "$(docker_ $g "python roofline.py p_$p out/roofline_$p.jsonl")" >> $OUT/run.log 2>&1
    ssh_ "cat ~/oeb-kernelbench/out/bar_$p.jsonl" > $OUT/bar_$p.jsonl
    ssh_ "cat ~/oeb-kernelbench/out/roofline_$p.jsonl" > $OUT/roofline_$p.jsonl
    fi
    kbp=$(prob_env $p)
    KB_PROBLEM=$kbp KB_GPUS=device=$g oe-bedrock remeasure $D/$p --seeds ${SEEDS:-0,1,2,3} \
      --evaluator $K/evaluator.py > $OUT/remeasure_$p.log 2>&1
    log "gpu $g: $p remeasure exit $?"
  done
}
pids=()
for g in "${GPUS[@]}"; do worker $g & pids+=($!); done
( while [ "$(date +%s)" -lt $end_s ]; do sleep 30; done
  log "deadline: killing workers"; for p in "${pids[@]}"; do pkill -P $p; kill $p; done ) 2>/dev/null &
killer=$!
wait "${pids[@]}" 2>/dev/null; kill $killer 2>/dev/null
log "done: $(ls $D/*/remeasure.json 2>/dev/null | wc -l | tr -d ' ') problems re-measured"
