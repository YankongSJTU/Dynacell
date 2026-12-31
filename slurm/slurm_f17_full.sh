#!/bin/bash
#SBATCH --job-name=f17_full
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:3
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_f17_full_%j.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_f17_full_%j.err
#
# Tier-1 / Tier-2 on the FULL-CYCLE F0 frames of the Nantes cohort (step_f17b_full_tier12.py), one
# shard per GPU inside one node (the account keeps <= 4 jobs per GPU node).  Shards are passed with
#   SHARDS="0,1,2" sbatch --export=ALL slurm_f17_full.sh       (comma list is truncated by --export, hence the env)
# Default: 3 GPUs, shards 0-2 of a 10-shard split of the 704 embryos.  The cache job must have finished
# (submit with --dependency=afterok:<cache job>).
set -u
cd ${HOME}/projects/4dcell || exit 1
mkdir -p logs work/f17/tier12 results
export F1D_PROJ=$HOME/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
PY=python
SHARDS=${SHARDS:-0,1,2}
IFS=',' read -r -a SH <<< "$SHARDS"
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
echo "[slurm] node $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} shards=$SHARDS  $(date)"
pids=()
for k in "${!SH[@]}"; do
  s=${SH[$k]}
  g=${GPUS[$k]:-$k}
  CUDA_VISIBLE_DEVICES=$g $PY -I scripts/step_f17b_full_tier12.py --shard $s/10 > logs/f17_tier12_s${s}_${SLURM_JOB_ID:-0}.out 2>&1 &
  pids+=($!)
  echo "[slurm] shard $s/10 -> GPU $g pid ${pids[-1]}"
done
fail=0
for p in "${pids[@]}"; do
  wait "$p" || fail=$((fail+1))
done
echo "[slurm] all shards finished, failures=$fail  $(date)"
grep -h "F17-TIER12-SHARD-DONE" logs/f17_tier12_s*_${SLURM_JOB_ID:-0}.out | wc -l
exit $fail
