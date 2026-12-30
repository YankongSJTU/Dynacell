#!/bin/bash
#SBATCH --job-name=f12d60k
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=28
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_f12d_%A_%a.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_f12d_%A_%a.err
#
# step-F12d: pretraining-steps scaling (phys+dyn, 60,000 steps, 3 seeds via job array).
# Identical config to f12c_phys_dyn_20k except the step budget; snapshots at 20k / 40k so the
# step curve (20k vs 40k vs 60k) is within one run. ~4.5 h per seed on 4x A800, then holdout eval
# (tube / causal PSNR + strict <=48 h clinical read-outs) of every snapshot.
set -u
cd ${HOME}/projects/4dcell || exit 1
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
export F1D_MOV=$F1D_BASE/oocytor_movies
PY=python
N=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
SEED=${SLURM_ARRAY_TASK_ID:-0}
PORT=$((29400 + (SLURM_ARRAY_JOB_ID % 400) * 4 + SEED))
NAME=f12d_phys_dyn_60k_s${SEED}
ODIR=work/${NAME}
EXTRA="--seed ${SEED} --lam-dt 1.0 --lam-dz 0.5 --lam-gxy 0.5 --lam-aux 0.25"
mkdir -p logs "$ODIR"

echo "[f12d] node $(hostname), GPUs=$CUDA_VISIBLE_DEVICES ($N), seed=$SEED  $(date +%T)"

# 1) train (fresh; auto-resume from mae_last.pt if a previous attempt was killed)
if ! grep -qE "^60000 " "${ODIR}/val_log.txt" 2>/dev/null; then
  FRESH="--fresh"
  [ -f "${ODIR}/mae_last.pt" ] && FRESH=""
  echo "[f12d] === ARM ${NAME} (60000 steps, fresh='${FRESH}')  $(date +%T) ==="
  F12_OUT="$ODIR" OMP_NUM_THREADS=4 torchrun --nproc_per_node="$N" --master_addr=localhost --master_port="$PORT" \
    scripts/step_f12b_phys_mae.py --train $FRESH --steps 60000 --bs 8 --val-every 2000 --snapshot-steps 20000,40000 \
    --strong-aug $EXTRA > "logs/${NAME}_train.log" 2>&1
  rc=$?
  echo "[f12d] ${NAME} train exit $rc  $(date +%T)"
  grep -E "^\[f12b-val\]" "logs/${NAME}_train.log" | tail -32
  [ $rc -eq 0 ] || { tail -25 "logs/${NAME}_train.log"; exit 1; }
else
  echo "[f12d] ${NAME} already trained to 60000, skipping training"
fi

# 2) holdout eval of every snapshot (best -> eval.json, others -> mae_<tag>.json)
for CK in mae_best.pt mae_last.pt mae_20000.pt mae_40000.pt; do
  [ -f "${ODIR}/${CK}" ] || continue
  TAG=$(echo "$CK" | sed -E 's/^mae_//; s/\.pt$//')
  OUTJ=$([ "$TAG" = "best" ] && echo eval.json || echo "mae_${TAG}.json")
  if [ -f "${ODIR}/${OUTJ}" ]; then echo "[f12d] eval ${CK} already done"; continue; fi
  echo "[f12d] eval ${CK}  $(date +%T)"
  F12_OUT="$ODIR" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 $PY -I scripts/step_f12b_phys_mae.py \
    --eval --ckpt "$CK" $EXTRA > "logs/${NAME}_eval_${TAG}.log" 2>&1
  rc=$?
  grep -E "^\[f12b-eval\]" "logs/${NAME}_eval_${TAG}.log" | tail -3
  [ $rc -eq 0 ] || { tail -15 "logs/${NAME}_eval_${TAG}.log"; echo "[f12d] eval ${CK} FAILED rc=$rc"; }
done
echo F12D-SEED${SEED}-DONE
