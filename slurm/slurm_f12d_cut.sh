#!/bin/bash
#SBATCH --job-name=f12d_cut
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=28
#SBATCH --mem=200G
#SBATCH --time=16:00:00
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_f12d_cut_%j.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_f12d_cut_%j.err
#
# step-F12e causal-pretraining mechanism experiment, arm A (TRANSDUCTIVE + cut): the 60k phys+dyn model trained on the
# SAME 507/56 embryos as work/f12d_phys_dyn_60k_s0 but with --cut-hours 48 -- i.e. it never sees any frame later than
# 48 h (the downstream evaluation horizon) for ANY embryo, so no >48 h future appearance can be memorised.
# Compared with f12d_phys_dyn_60k_s0 (same split, all 48 frames) this isolates the effect of the future frames.
# STEPS / SEED / CUT overridable with --export=ALL,STEPS=60000,SEED=0,CUT=48.
set -u
cd ${HOME}/projects/4dcell || exit 1
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
export F1D_MOV=$F1D_BASE/oocytor_movies
PY=python
N=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
SEED=${SEED:-0}
STEPS=${STEPS:-60000}
CUT=${CUT:-48}
EXTRA="--seed ${SEED} --lam-dt 1.0 --lam-dz 0.5 --lam-gxy 0.5 --lam-aux 0.25"
TAG=$([ "$STEPS" = "60000" ] && echo "" || echo "_${STEPS}")
PORT=$((29500 + (SLURM_JOB_ID % 200) * 4))
NAME=f12d_cut${CUT}_60k_s${SEED}${TAG}
ODIR=work/${NAME}
mkdir -p logs "$ODIR"

echo "[f12d-cut] node $(hostname), GPUs=$CUDA_VISIBLE_DEVICES ($N), seed=$SEED steps=$STEPS cut_hours=$CUT  $(date +%T)"

if ! grep -qE "^${STEPS} " "${ODIR}/val_log.txt" 2>/dev/null; then
  FRESH="--fresh"
  [ -f "${ODIR}/mae_last.pt" ] && FRESH=""
  echo "[f12d-cut] === ARM ${NAME} (transductive split, cut ${CUT} h, ${STEPS} steps, fresh='${FRESH}')  $(date +%T) ==="
  F12_OUT="$ODIR" OMP_NUM_THREADS=4 torchrun --nproc_per_node="$N" --master_addr=localhost --master_port="$PORT" \
    scripts/step_f12b_phys_mae.py --train $FRESH --steps "$STEPS" --bs 8 --val-every 2000 --cut-hours "$CUT" \
    --strong-aug $EXTRA > "logs/${NAME}_train.log" 2>&1
  rc=$?
  echo "[f12d-cut] ${NAME} train exit $rc  $(date +%T)"
  grep -E "^\[f12b\] split|^\[f12b-val\]" "logs/${NAME}_train.log" | tail -6
  [ $rc -eq 0 ] || { tail -25 "logs/${NAME}_train.log"; exit 1; }
else
  echo "[f12d-cut] ${NAME} already trained to ${STEPS}, skipping training"
fi
echo F12D-CUT-DONE
