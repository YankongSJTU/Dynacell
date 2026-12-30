#!/bin/bash
#SBATCH --job-name=f12d_heldout
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:30:00
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_f12d_heldout_%j.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_f12d_heldout_%j.err
#
# step-F12d: transductive-overlap audit on the 141 embryos frozen during pretraining (vs the 563 pretraining embryos).
set -u
cd ${HOME}/projects/4dcell || exit 1
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
export F15_THREADS=8
PY=python
mkdir -p logs
echo "[f12d-vs] node $(hostname), GPU=$CUDA_VISIBLE_DEVICES  $(date +%T)"
$PY -I scripts/step_f12d_heldout141.py
echo "exit=$?"
