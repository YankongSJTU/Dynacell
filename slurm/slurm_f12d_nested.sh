#!/bin/bash
#SBATCH --job-name=f12d_nested
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=28
#SBATCH --mem=200G
#SBATCH --time=16:00:00
#SBATCH --array=0-4
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_f12d_nested_%A_%a.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_f12d_nested_%A_%a.err
#
# step-F12d nested pretraining: for downstream evaluation fold K (step_f15_unified_eval.kfold, seed 0) train the 60k phys+dyn
# model on the OTHER 563 embryos (507/56 train/val), so that no evaluation embryo was seen by the encoder that encodes it.
# One fold per array task (~5 h on 4x A800).  STEPS / SEED overridable with --export=ALL,STEPS=20000,SEED=1.
set -u
cd ${HOME}/projects/4dcell || exit 1
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
export F1D_MOV=$F1D_BASE/oocytor_movies
PY=python
N=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
K=${SLURM_ARRAY_TASK_ID:-0}
SEED=${SEED:-0}
STEPS=${STEPS:-60000}
CFG=${CFG:-physdyn}
if [ "$CFG" = "reg" ]; then EXTRA="--seed ${SEED} --lam-dt 0.0 --lam-dz 0.0 --lam-gxy 0.0 --lam-aux 0.0"; SUF="_reg"; else EXTRA="--seed ${SEED} --lam-dt 1.0 --lam-dz 0.5 --lam-gxy 0.5 --lam-aux 0.25"; SUF=""; fi
TAG=$([ "$STEPS" = "60000" ] && echo "" || echo "_${STEPS}")${SUF}
PORT=$((29800 + (SLURM_ARRAY_JOB_ID % 200) * 4 + K))
NAME=f12d_nested_f${K}_s${SEED}${TAG}
ODIR=work/${NAME}
mkdir -p logs "$ODIR"

echo "[f12d-nested] node $(hostname), GPUs=$CUDA_VISIBLE_DEVICES ($N), fold=$K seed=$SEED steps=$STEPS  $(date +%T)"

if ! grep -qE "^${STEPS} " "${ODIR}/val_log.txt" 2>/dev/null; then
  FRESH="--fresh"
  [ -f "${ODIR}/mae_last.pt" ] && FRESH=""
  echo "[f12d-nested] === ARM ${NAME} (holdout fold $K, ${STEPS} steps, fresh='${FRESH}')  $(date +%T) ==="
  F12_OUT="$ODIR" OMP_NUM_THREADS=4 torchrun --nproc_per_node="$N" --master_addr=localhost --master_port="$PORT" \
    scripts/step_f12b_phys_mae.py --train $FRESH --steps "$STEPS" --bs 8 --val-every 2000 --holdout-fold "$K" \
    --strong-aug $EXTRA > "logs/${NAME}_train.log" 2>&1
  rc=$?
  echo "[f12d-nested] ${NAME} train exit $rc  $(date +%T)"
  grep -E "^\[f12b\] split|^\[f12b-val\]" "logs/${NAME}_train.log" | tail -6
  [ $rc -eq 0 ] || { tail -25 "logs/${NAME}_train.log"; exit 1; }
else
  echo "[f12d-nested] ${NAME} already trained to ${STEPS}, skipping training"
fi
echo F12D-NESTED-FOLD${K}-DONE
