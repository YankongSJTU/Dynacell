#!/bin/bash
#SBATCH --job-name=f17_cache
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_f17_cache_%j.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_f17_cache_%j.err
#
# full-cycle raw F0 cache of the Nantes cohort (step_f17a_full_cache.py): every F0 frame <= 200 h,
# 256 x 256 crops wider than the <= 48 h cache (blastocyst expansion).  GPU partition (CPU nodes are
# not to be occupied), the GPU itself is unused.
set -u
cd ${HOME}/projects/4dcell || exit 1
export F1D_PROJ=$HOME/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
PY=python
mkdir -p logs work/f17
echo "[slurm] node $(hostname)  $(date)"
$PY -I scripts/step_f17a_full_cache.py --procs 32 || { echo "cache FAILED"; exit 1; }
ls -la work/f17
echo F17-CACHE-OK
