#!/bin/bash
#SBATCH --job-name=f16_targets
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=logs/f16_targets_%j.out
# E1 (2026-12-28 review): Tier-1 / Tier-2 targets on the x128 grid for all 704 embryos, 4 GPU shards in parallel
# (~10 s / embryo -> ~30 min), then the merge (memmaps + train_emb standardisation + QC summary)
set -uo pipefail
cd ~/projects/4dcell
mkdir -p logs work/f16/targets
export F1D_PROJ=$HOME/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
PY=python
NS=4
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
echo "[f16] node $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} shards=$NS  $(date)"
pids=()
for ((s=0; s<NS; s++)); do
  g=${GPUS[$s]:-$s}
  CUDA_VISIBLE_DEVICES=$g $PY -I scripts/step_f16b_distill_targets.py --shard $s/$NS > logs/f16_targets_s${s}_${SLURM_JOB_ID}.out 2>&1 &
  pids+=($!)
  echo "[f16] shard $s/$NS -> GPU $g pid ${pids[-1]}"
done
fail=0
for p in "${pids[@]}"; do
  wait "$p" || fail=$((fail+1))
done
echo "[f16] all shards finished, failures=$fail  $(date)"
grep -h "F16B-TARGETS-SHARD-DONE" logs/f16_targets_s*_${SLURM_JOB_ID}.out | wc -l
grep -h "FAILED" logs/f16_targets_s*_${SLURM_JOB_ID}.out | head -20
[ $fail -eq 0 ] || exit 1
echo "[f16] merge  $(date)"
$PY -I scripts/step_f16c_merge.py
echo F16-TARGETS-ALL-DONE
