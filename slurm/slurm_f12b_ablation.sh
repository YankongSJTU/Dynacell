#!/bin/bash
#SBATCH --job-name=f12b
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=28
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_f12b_%j.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_f12b_%j.err
#
# Controlled 3-arm ablation for step-F12b on 4x A800 (zero-leakage 507/56/141 split):
#   0) Backfill 4-D biophysical fidelity metrics on existing work/f12_holdout/mae.pt
#   1) f12b_reg      : 8.1M regularised ViT + strong dish-breaking aug + inner-val early stopping (pure MSE)
#   2) f12b_phys     : Arm 1 + 4-D biophysical derivative losses (lam_dt=1.0, lam_dz=0.5, lam_gxy=0.5)
#   3) f12b_phys_dyn : Arm 2 + self-supervised encoder physical head (motion activity + 7-plane Brenner focus, lam_aux=0.25)
#   4) Generate unified 4-arm ablation figure -> results/step_f12b_ablation.png
set -u
cd ${HOME}/projects/4dcell || exit 1
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
PY=python
N=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
STEPS=${STEPS:-8000}
VAL_EVERY=${VAL_EVERY:-1000}
PORT_BASE=$((29100 + SLURM_JOB_ID % 800))

echo "[f12b-chain] node $(hostname), GPUs=$CUDA_VISIBLE_DEVICES ($N), steps=$STEPS  $(date +%T)"

# 0. Sanity smoke + backfill f12_holdout biophysical baseline (skip if already done)
CUDA_VISIBLE_DEVICES=0 $PY -I scripts/step_f12b_phys_mae.py --smoke || exit 1
if [ ! -f work/f12_holdout/eval_phys.json ]; then
  echo "[f12b-chain] 0 backfill f12_holdout biophysical baseline  $(date +%T)"
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 $PY -I scripts/eval_f12_holdout_phys.py > logs/f12_holdout_phys.log 2>&1
  cat logs/f12_holdout_phys.log
fi

run_arm() {
  local NAME=$1
  local PORT=$2
  shift 2
  local EXTRA="$*"
  local ODIR="work/${NAME}"
  mkdir -p "$ODIR"
  echo "[f12b-chain] === ARM ${NAME} (extra: ${EXTRA})  $(date +%T) ==="
  F12_OUT="$ODIR" OMP_NUM_THREADS=4 torchrun --nproc_per_node="$N" --master_addr=localhost --master_port="$PORT" \
    scripts/step_f12b_phys_mae.py --train --fresh --steps "$STEPS" --bs 8 --val-every "$VAL_EVERY" \
    --strong-aug $EXTRA > "logs/${NAME}_train.log" 2>&1
  local rc=$?
  echo "[f12b-chain] ${NAME} train exit $rc  $(date +%T)"
  grep -E "^\[f12b(-val)?\]" "logs/${NAME}_train.log" | tail -10
  [ $rc -eq 0 ] || { tail -25 "logs/${NAME}_train.log"; return 1; }

  echo "[f12b-chain] ${NAME} eval best & last  $(date +%T)"
  F12_OUT="$ODIR" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 $PY -I scripts/step_f12b_phys_mae.py \
    --eval --ckpt mae_best.pt $EXTRA > "logs/${NAME}_eval.log" 2>&1
  cat "logs/${NAME}_eval.log"
  F12_OUT="$ODIR" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 $PY -I scripts/step_f12b_phys_mae.py \
    --eval --ckpt mae_last.pt $EXTRA > "logs/${NAME}_eval_last.log" 2>&1
  grep "^\[f12b-eval\]" "logs/${NAME}_eval_last.log" | head -6
}

run_arm f12b_reg      $((PORT_BASE + 1)) --lam-dt 0.0 --lam-dz 0.0 --lam-gxy 0.0 --lam-aux 0.0 || exit 1
run_arm f12b_phys     $((PORT_BASE + 2)) --lam-dt 1.0 --lam-dz 0.5 --lam-gxy 0.5 --lam-aux 0.0 || exit 1
run_arm f12b_phys_dyn $((PORT_BASE + 3)) --lam-dt 1.0 --lam-dz 0.5 --lam-gxy 0.5 --lam-aux 0.25 || exit 1

echo "[f12b-chain] 4 plotting unified 4-arm ablation figure  $(date +%T)"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY -I scripts/step_f12b_fig.py > logs/f12b_fig.log 2>&1
cat logs/f12b_fig.log
echo F12B-ALL-DONE
