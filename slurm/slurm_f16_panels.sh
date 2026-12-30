#!/bin/bash
#SBATCH --job-name=f16_panels
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --output=logs/f16_panels_%j.out
# 2026-12-29: every paper figure re-rendered through export_panels.py -> paper_A/panels/<stem>/{panel_NN.png, <stem>_full450.png, panels_index.txt}
set -u
cd ~/projects/4dcell
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
PY=python
export PANEL_DPI=450 PANEL_OUT=$PWD/paper_A/panels OMP_NUM_THREADS=8
X="$PY -I scripts/export_panels.py"
echo "[panels] node $(hostname)  $(date +%T)"
echo "--- Fig 2";            PAPER_DIR=$PWD/paper_v4 RES_DIR=$PWD/results $X scripts/make_paper_figs_2_to_5.py 2
echo "--- Fig 3";            PAPER_DIR=$PWD/paper_v4 MODE=fig $X scripts/step_f12g_flow_fig.py
echo "--- Fig 4, Fig 8";     PAPER_DIR=$PWD/paper_v4 $X scripts/step_paperA_figs.py --seed 0
echo "--- Fig 5";            $X scripts/step_f12g_twin_nebd.py 2>&1 | grep -E "panels|twin\] wrote"
echo "--- Fig 6";            PAPER_DIR=$PWD/paper_A $X scripts/step_f16i_fig6.py
echo "--- Fig 7";            F15_RES=$PWD/results/f15_v3 F12D_RES=$PWD/work/f12d F16_RES=$PWD/results/f16 PAPER_DIR=$PWD/paper_A $X scripts/step_f15_figs.py 7A
echo "--- Fig S3 S4 S5";     F15_RES=$PWD/results/f15_v3 F12D_RES=$PWD/work/f12d PAPER_DIR=$PWD/paper_v4 $X scripts/step_f15_figs.py 4 6 7
echo "--- Fig S2 S6 S7";     $X scripts/step_f12e_figs.py 2>&1 | grep -E "panels|figs\]"
echo "--- Fig S1";            $X scripts/step_f12d_steps_eval.py 2>&1 | grep -E "panels|steps-eval\] [A-Z]:|Error|Traceback" | tail -8
echo "--- Figure 1 (raster source, no axes)"; mkdir -p paper_A/panels/fig1_architecture && cp -f paper_A/fig1_architecture.jpg paper_A/panels/fig1_architecture/fig1_architecture_source_2688x1512.jpg && cp -f paper_A/fig1_architecture.png paper_A/panels/fig1_architecture/
echo "--- inventory"; find paper_A/panels -name "panel_*.png" | wc -l; du -sh paper_A/panels
echo F16-PANELS-DONE
