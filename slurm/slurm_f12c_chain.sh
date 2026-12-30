#!/bin/bash
#SBATCH --job-name=f12c
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=28
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_f12c_%j.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_f12c_%j.err
#
# step-F12c complete pipeline on 4x A800 (~2 hours total):
#   1) f12c_aux_only     : 8,000 steps (lam_dt=dz=gxy=0, lam_aux=0.25) -> completes 2x2 factorial dissection (~15 min)
#   2) f12c_phys_dyn_20k : 20,000 steps (lam_dt=1, dz=0.5, gxy=0.5, aux=0.25, val every 2000) -> scaling ceiling (~90 min)
#   3) Strict zero-future-frame audit across all 6 arms (work/f12c/strict_causal_audit_6arms.json)
#   4) Cross-species ZERO-SHOT transfer onto 466 Oocytor mouse oocyte maturation movies (cache + eval all 6 arms)
#   5) Generate publication figures: results/step_f12c_scaling_2x2.png & results/step_f12c_oocytor_zeroshot.png
set -u
cd ${HOME}/projects/4dcell || exit 1
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
export F1D_MOV=$F1D_BASE/oocytor_movies
PY=python
N=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
PORT_BASE=$((29200 + SLURM_JOB_ID % 700))
mkdir -p logs work/f12c

echo "[f12c-chain] node $(hostname), GPUs=$CUDA_VISIBLE_DEVICES ($N)  $(date +%T)"

run_arm() {
  local NAME=$1
  local STEPS=$2
  local VEVERY=$3
  local PORT=$4
  shift 4
  local EXTRA="$*"
  local ODIR="work/${NAME}"
  mkdir -p "$ODIR"
  echo "[f12c-chain] === ARM ${NAME} (${STEPS} steps, extra: ${EXTRA})  $(date +%T) ==="
  F12_OUT="$ODIR" OMP_NUM_THREADS=4 torchrun --nproc_per_node="$N" --master_addr=localhost --master_port="$PORT" \
    scripts/step_f12b_phys_mae.py --train --fresh --steps "$STEPS" --bs 8 --val-every "$VEVERY" \
    --strong-aug $EXTRA > "logs/${NAME}_train.log" 2>&1
  local rc=$?
  echo "[f12c-chain] ${NAME} train exit $rc  $(date +%T)"
  grep -E "^\[f12b(-val)?\]" "logs/${NAME}_train.log" | tail -12
  [ $rc -eq 0 ] || { tail -25 "logs/${NAME}_train.log"; return 1; }

  echo "[f12c-chain] ${NAME} eval best & last  $(date +%T)"
  F12_OUT="$ODIR" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 $PY -I scripts/step_f12b_phys_mae.py \
    --eval --ckpt mae_best.pt $EXTRA > "logs/${NAME}_eval.log" 2>&1
  cat "logs/${NAME}_eval.log"
  F12_OUT="$ODIR" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 $PY -I scripts/step_f12b_phys_mae.py \
    --eval --ckpt mae_last.pt $EXTRA > "logs/${NAME}_eval_last.log" 2>&1
  grep "^\[f12b-eval\]" "logs/${NAME}_eval_last.log" | head -6
}

# 1. 2x2 factorial arm: aux head ONLY (no derivative losses)
run_arm f12c_aux_only     8000  1000 $((PORT_BASE + 1)) --lam-dt 0.0 --lam-dz 0.0 --lam-gxy 0.0 --lam-aux 0.25 || exit 1

# 2. Scaling arm: phys+dyn full 20,000 steps (matching f12_holdout step budget)
run_arm f12c_phys_dyn_20k 20000 2000 $((PORT_BASE + 2)) --lam-dt 1.0 --lam-dz 0.5 --lam-gxy 0.5 --lam-aux 0.25 || exit 1

# 3. 6-arm strict zero-future-frame audit
echo "[f12c-chain] 3 strict zero-future-frame audit across all 6 arms  $(date +%T)"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 $PY -I scripts/audit_f12b_strict_causal.py > logs/f12c_audit.log 2>&1
cat logs/f12c_audit.log

# 4. Oocytor 466-movie cache (build once if missing) + cross-species zero-shot evaluation
if [ ! -f work/f12c/oocytor48.npz ]; then
  echo "[f12c-chain] 4a building Oocytor 466-movie cache  $(date +%T)"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 $PY -I scripts/step_f12c_oocytor_cache.py > logs/f12c_ooc_cache.log 2>&1
  cat logs/f12c_ooc_cache.log
fi
echo "[f12c-chain] 4b cross-species zero-shot evaluation on 466 mouse oocytes  $(date +%T)"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 $PY -I scripts/step_f12c_oocytor_zeroshot.py > logs/f12c_ooc_zs.log 2>&1
cat logs/f12c_ooc_zs.log

# 5. Figures
echo "[f12c-chain] 5 plotting step-F12c figures  $(date +%T)"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY -I scripts/step_f12c_fig.py > logs/f12c_fig.log 2>&1
cat logs/f12c_fig.log
echo F12C-ALL-DONE
