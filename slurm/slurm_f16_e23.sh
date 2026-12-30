#!/bin/bash
#SBATCH --job-name=f16_e23
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=logs/f16_e23_%j.out
# E2 (robust Stokes penalty, synthetic) + E3 RAFT part (RAFT-Small on the same A800) on one GPU; E3 CPU part on 1/4/8 threads
set -uo pipefail
cd ~/projects/4dcell
export F1D_PROJ=$HOME/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
PY=python
echo "[e23] node $(hostname) GPU $CUDA_VISIBLE_DEVICES  $(date)"
echo "[e23] === E2 solver robust penalty ==="
$PY -I scripts/step_f16d_solver_robust.py
echo "[e23] === E3 RAFT-Small on GPU ==="
TORCH_HOME=$HOME/projects/4dcell/work/torch_home $PY -I scripts/step_f16e_fair_timing.py --part raft
echo "[e23] === E3 solver on CPU (1/4/8 threads) ==="
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 $PY -I scripts/step_f16e_fair_timing.py --part cpu
echo F16-E23-DONE
