#!/bin/bash
#SBATCH --job-name=f12e_cut_eval
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_f12e_cut_eval_%j.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_f12e_cut_eval_%j.err
#
# step-F12e: causal-pretraining mechanism experiment evaluation (arms cut48 / nestedcut48 vs transductive 60k / nested 60k).
# Real run:  sbatch --dependency=afterok:<slurm_f12d_cut job>:<slurm_f12d_nestedcut array> scripts/slurm_f12e_cut_eval.sh
# Plumbing:  sbatch --export=ALL,EVAL_ARGS=--selftest scripts/slurm_f12e_cut_eval.sh   (existing models only, ~15 min)
set -u
cd ${HOME}/projects/4dcell || exit 1
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
export F15_THREADS=8
PY=python
mkdir -p logs
echo "[f12e-eval] node $(hostname), GPU=$CUDA_VISIBLE_DEVICES  args='${EVAL_ARGS:-}'  $(date +%T)"
$PY -I scripts/step_f12e_cut_eval.py ${EVAL_ARGS:-}
echo "exit=$?"
