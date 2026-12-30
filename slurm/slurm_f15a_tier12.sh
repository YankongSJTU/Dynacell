#!/bin/bash
#SBATCH --job-name=f15a_tier12
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/f15a_tier12_%j.out
set -uo pipefail
cd ~/projects/4dcell
mkdir -p logs work/f15a/tier12
export F1D_PROJ=$HOME/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
PY=python
NS=${NS:-4}
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
echo "[slurm] node $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} shards=$NS  $(date)"
pids=()
for ((s=0; s<NS; s++)); do
  g=${GPUS[$s]:-$s}
  CUDA_VISIBLE_DEVICES=$g $PY -I scripts/step_f15a_tier12_nantes.py --shard $s/$NS > logs/f15a_tier12_s${s}_${SLURM_JOB_ID:-0}.out 2>&1 &
  pids+=($!)
  echo "[slurm] shard $s/$NS -> GPU $g pid ${pids[-1]}"
done
fail=0
for p in "${pids[@]}"; do
  wait "$p" || fail=$((fail+1))
done
echo "[slurm] all shards finished, failures=$fail  $(date)"
grep -h "F15A-TIER12-SHARD-DONE" logs/f15a_tier12_s*_${SLURM_JOB_ID:-0}.out | wc -l
exit $fail
