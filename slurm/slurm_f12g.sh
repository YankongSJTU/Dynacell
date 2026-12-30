#!/bin/bash
#SBATCH --job-name=f12g
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_f12g_%x_%j.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_f12g_%x_%j.err
#
# step-F12g "digital twin" experiments (paper A): MODE=twin  -> does the neural twin reproduce the NEBD surge (step_f12g_twin_nebd.py)
#                                            MODE=flow  -> unconstrained optical flow on identical inputs + cost (step_f12g_flow_baselines.py, ~2.7 h)
#                                            MODE=fig   -> redraw fig_flow_baselines.png from the saved JSON + encoder timing (step_f12g_flow_fig.py, ~1 min)
# sbatch --export=ALL,MODE=twin scripts/slurm_f12g.sh ; sbatch --job-name=f12g_flow --export=ALL,MODE=flow scripts/slurm_f12g.sh
# sbatch --job-name=f12g_fig --cpus-per-task=4 --time=00:20:00 --export=ALL,MODE=fig scripts/slurm_f12g.sh
set -u
cd ${HOME}/projects/4dcell || exit 1
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
export F1D_MOV=$F1D_BASE/oocytor_movies
export PAPER_DIR=$HOME/projects/4dcell/paper_v4
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python
mkdir -p logs results/f12g "$PAPER_DIR"
echo "[f12g] node $(hostname), GPU=$CUDA_VISIBLE_DEVICES  mode=${MODE:-twin}  $(date +%T)"
if [ "${MODE:-twin}" = "flow" ]; then
  $PY -I scripts/step_f12g_flow_baselines.py --procs 12
elif [ "${MODE:-twin}" = "fig" ]; then
  $PY -I scripts/step_f12g_flow_fig.py
else
  $PY -I scripts/step_f12g_twin_nebd.py
fi
echo "exit=$?  $(date +%T)"
echo F12G-DONE
