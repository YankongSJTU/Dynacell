#!/bin/bash
#SBATCH --job-name=f16_eval
#SBATCH --partition=gpu
# gpu6 joined the gpu partition (12-28): usable; gpu5/7/8/9 belong to other partitions and are excluded for safety
#SBATCH --exclude=gpu5,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --output=logs/f16_eval_%j.out
# post-training read-outs of the F16 arms (2026-12-28 review): strict features + Oocytor zero-shot r (GPU), NEBD twin
# read-out and the human-cohort Tier-1/2 read-out (CPU).   usage: sbatch --export=ALL,ARMS="a,b,c" scripts/slurm_f16_eval.sh
set -uo pipefail
cd ~/projects/4dcell
export F1D_PROJ=$HOME/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
PY=python
echo "[f16-eval] node $(hostname) GPU $CUDA_VISIBLE_DEVICES arms: ${ARMS}  $(date)"
$PY -I scripts/step_f16g_eval_arms.py --arms "$ARMS"
rc=$?
echo "[f16-eval] ooc read-out exit $rc  $(date)"
[ $rc -eq 0 ] || exit 1
echo "[f16-eval] === NEBD twin read-out ==="
REFS20="f12c_phys_dyn_20k,f12d_phys_dyn_20k_s1_20k,f12d_phys_dyn_20k_s2_20k"     # the published head at 20k, three seeds (same protocol as the F16 arms)
F12G_EXTRA="$ARMS,$REFS20" F12G_NOFIG=1 F12G_TAG=_f16 OMP_NUM_THREADS=8 $PY -I scripts/step_f12g_twin_nebd.py
echo "[f16-eval] === human-cohort Tier-1/2 read-out ==="
F15_THREADS=8 OMP_NUM_THREADS=8 $PY -I scripts/step_f16f_expA60k.py --extra "$ARMS,f12d_phys_dyn_20k_s1_20k,f12d_phys_dyn_20k_s2_20k"
echo F16-EVAL-DONE
