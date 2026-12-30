#!/bin/bash
#SBATCH --job-name=f16_train
#SBATCH --partition=gpu
# gpu6 joined the gpu partition (12-28): usable; gpu5/7/8/9 belong to other partitions and are excluded for safety
#SBATCH --exclude=gpu5,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=28
#SBATCH --mem=200G
#SBATCH --time=16:00:00
#SBATCH --output=logs/f16_train_%j.out
# E1 / E4 (2026-12-28 review): F16 arms on 4x A800, DDP, exactly the F12c protocol (bs 8 / rank, 20k steps,
# strong aug, lam dt 1 / dz 0.5 / gxy 0.5 / aux 0.25) plus the arm's own flags.
#   usage: sbatch --export=ALL,ARMS="name:seed:flags;name:seed:flags" scripts/slurm_f16_train.sh
#   e.g.   ARMS="f16_distill_s0:0:--aux-mode distill;f16_distill_s1:1:--aux-mode distill"
#          ARMS="f16_axial_s0:0:--axial-attn;f16_jepa_s0:0:--jepa 1.0 --lam-pix 0.1"
set -u
cd ~/projects/4dcell || exit 1
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
PY=python
N=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
PORT_BASE=$((29400 + SLURM_JOB_ID % 500))
mkdir -p logs work
BASE="--lam-dt 1.0 --lam-dz 0.5 --lam-gxy 0.5 --lam-aux 0.25 --strong-aug"
STEPS=${STEPS:-20000}
VEVERY=${VEVERY:-2000}
BS=${BS:-8}                                           # per rank; 4 GPUs x 8 = 1 GPU x 32 (same total batch)
echo "[f16-train] node $(hostname), GPUs=$CUDA_VISIBLE_DEVICES ($N), steps=$STEPS  arms: ${ARMS}  $(date +%T)"

run_arm() {
  local NAME=$1 SEED=$2 FLAGS=$3
  local ODIR="work/${NAME}"
  mkdir -p "$ODIR"
  echo "[f16-train] === ARM ${NAME} seed ${SEED} (${FLAGS})  $(date +%T) ==="
  F12_OUT="$ODIR" OMP_NUM_THREADS=4 torchrun --nproc_per_node="$N" --master_addr=localhost \
    --master_port=$((PORT_BASE + RANDOM % 400)) \
    scripts/step_f16c_distill_mae.py --train --fresh --steps "$STEPS" --bs "$BS" --val-every "$VEVERY" --seed "$SEED" $BASE $FLAGS \
    > "logs/${NAME}_train.log" 2>&1
  local rc=$?
  echo "[f16-train] ${NAME} train exit $rc  $(date +%T)"
  grep -E "^\[f12b(-val)?\]|^\[f16\]" "logs/${NAME}_train.log" | tail -16
  [ $rc -eq 0 ] || { tail -40 "logs/${NAME}_train.log"; return 1; }
  for CK in mae_best mae_last; do
    F12_OUT="$ODIR" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 $PY -I scripts/step_f16c_distill_mae.py \
      --eval --ckpt $CK.pt $FLAGS > "logs/${NAME}_eval_${CK#mae_}.log" 2>&1
    echo "[f16-train] ${NAME} ${CK}:"
    grep "^\[f12b-eval\]" "logs/${NAME}_eval_${CK#mae_}.log" | head -8
  done
  ls -la "$ODIR"/*.pt | awk '{print "   ", $5, $9}'
}

IFS=';' read -r -a ARM_LIST <<< "$ARMS"
for arm in "${ARM_LIST[@]}"; do
  IFS=':' read -r NAME SEED FLAGS <<< "$arm"
  run_arm "$NAME" "$SEED" "$FLAGS" || exit 1
done
echo F16-TRAIN-DONE
