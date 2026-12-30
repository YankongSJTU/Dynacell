#!/bin/bash
#SBATCH --job-name=f16_figs
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --output=logs/f16_figs_%j.out
# 2026-12-28 review: re-render every figure whose in-image text or data changed
#  Fig 2 (in-image number removed), Fig 3 (CPU-core solver + RAFT-Small points; MODE=fig redraws from the JSON),
#  Fig 5 ("4-D twin" -> "neural twin"), Fig 6 (ours = 60k three seeds, no bars, real panel c), Fig 7 (Exp A at 60k),
#  Fig S3/S4/S5/S7 (in-image numbers removed).  One GPU is requested only because step_f12g_twin_nebd.py encodes nothing but
#  imports torch.cuda; everything here is CPU work (the venv has matplotlib).
set -uo pipefail
cd ~/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
PY=python         # base conda: torch + matplotlib (the scripts were rendered with it before)
PYV=$PY
echo "[f16-figs] node $(hostname)  $(date +%T)"
echo "--- Fig 2"; PAPER_DIR=$PWD/paper_v4 RES_DIR=$PWD/results $PYV -I scripts/make_paper_figs_2_to_5.py 2 || echo "fig2 FAILED"
echo "--- Fig 3"; PAPER_DIR=$PWD/paper_v4 MODE=fig $PYV -I scripts/step_f12g_flow_fig.py || echo "fig3 FAILED"
echo "--- Fig 5"; OMP_NUM_THREADS=8 $PYV -I scripts/step_f12g_twin_nebd.py 2>&1 | tail -3 || echo "fig5 FAILED"
echo "--- Fig 6"; PAPER_DIR=$PWD/paper_A OMP_NUM_THREADS=8 $PYV -I scripts/step_f16i_fig6.py || echo "fig6 FAILED"
echo "--- Fig 7"; F15_RES=$PWD/results/f15_v3 F12D_RES=$PWD/work/f12d F16_RES=$PWD/results/f16 PAPER_DIR=$PWD/paper_A $PYV -I scripts/step_f15_figs.py 7A || echo "fig7 FAILED"
echo "--- Fig S3 S4 S5 S7"; F15_RES=$PWD/results/f15_v3 F12D_RES=$PWD/work/f12d PAPER_DIR=$PWD/paper_v4 $PYV -I scripts/step_f15_figs.py 4 6 7 8 || echo "supp figs FAILED"
ls -la paper_v4/fig2_tier1_tier2.png paper_v4/fig_flow_baselines.png paper_v4/fig_twin_nebd.png paper_A/fig6_cross_species_oocytor.png paper_A/fig7_tier12_human.png \
       paper_v4/fig4_sota_zstack_seeds.png paper_v4/fig6_clinical_downstream.png paper_v4/fig7_dynamic_staging.png paper_v4/fig8_expAB.png
echo F16-FIGS-DONE
