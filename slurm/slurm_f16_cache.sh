#!/bin/bash
#SBATCH --job-name=f16_cache
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=logs/f16_cache_%j.out
# E1 (2026-12-28 review): the 15-min capture pair behind every x128 tubelet (CPU, single tarball stream, ~15 min)
set -euo pipefail
cd ~/projects/4dcell
mkdir -p logs work/f16
export F1D_PROJ=$HOME/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
python -I scripts/step_f16a_pair_cache.py --procs 16
