#!/bin/bash
#SBATCH --job-name=f15c_dec
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=logs/f15c_decoder_%j.out
set -euo pipefail
cd ~/projects/4dcell
mkdir -p logs work/f15
export F1D_PROJ=$HOME/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
python -I scripts/step_f15c_xspecies_decoder.py
