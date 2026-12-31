#!/bin/bash
#SBATCH --job-name=f17_panels
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_f17_panels_%j.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_f17_panels_%j.err
#
# 2026-12-31: sub-panels of the three full-cycle figures (Figure 8 timeline, Figure 9 pace/arrest, Figure S8 expansion)
# through export_panels.py (DPI 450), like slurm_f16_panels.sh does for the other figures.
set -u
cd ~/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
PY=python
export PANEL_DPI=450 PANEL_OUT=$PWD/paper_A/panels OMP_NUM_THREADS=8
echo "[panels] node $(hostname)  $(date +%T)"
echo "--- Fig 8, 9, S8"; PAPER_DIR=$PWD/paper_A $PY -I scripts/export_panels.py scripts/step_f17_figs.py
echo "--- inventory"; find paper_A/panels -name "panel_*.png" | wc -l
echo F17-PANELS-DONE
