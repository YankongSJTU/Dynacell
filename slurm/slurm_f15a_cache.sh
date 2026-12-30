#!/bin/bash
#SBATCH --job-name=f15a_cache
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=logs/f15a_cache_%j.out
set -euo pipefail
cd ~/projects/4dcell
mkdir -p logs work/f15a
export F1D_PROJ=$HOME/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
python -I scripts/step_f15a_fine_cache.py --procs 16
