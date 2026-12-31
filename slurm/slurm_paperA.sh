#!/bin/bash
#SBATCH --job-name=paper_A
#SBATCH --partition=gpu
#SBATCH --exclude=gpu5,gpu6,gpu7,gpu8,gpu9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:30:00
#SBATCH --output=${HOME}/projects/4dcell/logs/slurm_paper_A_%j.out
#SBATCH --error=${HOME}/projects/4dcell/logs/slurm_paper_A_%j.err
#
# paper A ("A 4-D Digital Twin of the Living Oocyte and Embryo") assembly on XF: custom sentences -> paper-A template + tables + fig_specs
# from the v4 products (make_paperA_template.py) -> placeholder filling (fill_manuscript.py, now with f12g_derive) -> docx.
# Inputs are all on XF: paper_v4/{manuscript_v4_template.md, tables_v4.md, fig_specs.json, figures} and results/f12g/*.json.
# Dry-run of the text chain (steps 1-3) on the login node with the venv is the fast way to iterate (seconds per round).
set -u
cd ${HOME}/projects/4dcell || exit 1
export F1D_BASE=$HOME/data/4d_foundation
export F1D_PROJ=${HOME}/projects/4dcell
PY=$HOME/venvs/paper/bin/python
S=results/f15_v4
V=paper_v4
P=paper_A
mkdir -p logs $S $P
ln -sf $PWD/work/f15/unified_results.json $S/unified_results.json
ln -sf $PWD/work/f15a/tier12_qc.json $S/tier12_qc.json
ln -sf $PWD/results/table_f15c_xspecies_decoder.csv $S/table_f15c_xspecies_decoder.csv
# figure set of paper A (file name = figure number): v4 figures renamed, the two F12g figures added
cp -f $V/fig2_tier1_tier2.png $V/figS1_steps_scaling.png $V/figS2_heldout141.png $P/ 2>/dev/null || true
# Figure 1: the redrawn "digital twin" schematic (nanoBanana-Pro, uploaded as paper_A/fig1_architecture.jpg) if present, else the v4 one
if [ -f $P/fig1_architecture.jpg ]; then
  python -I -c "from PIL import Image; im = Image.open('$P/fig1_architecture.jpg').convert('RGB'); print('[A] fig1', im.size); im.save('$P/fig1_architecture.png')"
else
  cp -f $V/fig1_architecture.png $P/
fi
# Figure 4 = the recomposed neural-twin figure from slurm_paperA_figs.sh (2x2 interaction lines + bubble chart); fall back to the v4 fig3 if absent
if [ ! -f $P/fig4_neural_twin.png ]; then cp -f $V/fig3_ablation_2x2.png $P/fig4_neural_twin.png 2>/dev/null || true; fi
rm -f $P/fig4_ablation_2x2.png 2>/dev/null || true
cp -f $V/fig_flow_baselines.png $P/fig3_flow_baselines.png 2>/dev/null || true
cp -f $V/fig_twin_nebd.png $P/fig5_twin_nebd.png 2>/dev/null || true
# Figure 6 is drawn straight into paper_A/ by step_f16i_fig6.py (2026-12-28: ours = 60k three seeds); never overwrite it with the v1 bars
[ -f $P/fig6_cross_species_oocytor.png ] || cp -f $V/fig5_cross_species_oocytor.png $P/fig6_cross_species_oocytor.png 2>/dev/null || true
# Figure 7 = the recomposed human-cohort figure from slurm_paperA_figs.sh (fall back to the v4 fig8 if it has not been made yet)
if [ ! -f $P/fig7_tier12_human.png ] || [ "${FORCE_FIG7:-0}" = "1" ]; then cp -f $V/fig8_expAB.png $P/fig7_tier12_human.png 2>/dev/null || true; fi
# Figure 10 = the compact audit figure (slurm_paperA_figs.sh) when available, else the full v4 fig6  (12-31: the audit is Figure 10; 8/9 are the full-cycle figures)
if [ -f $V/fig8_causal_audit_compact.png ]; then cp -f $V/fig8_causal_audit_compact.png $P/fig10_causal_audit.png; else cp -f $V/fig6_causal_audit.png $P/fig10_causal_audit.png; fi
rm -f $P/fig8_causal_audit.png
cp -f $V/fig6_causal_audit.png $P/figS7_causal_audit_full.png 2>/dev/null || true
cp -f $V/fig4_sota_zstack_seeds.png $P/figS3_sota_standard.png 2>/dev/null || true
cp -f $V/figS3_clinical_transductive.png $P/figS4_clinical_transductive.png 2>/dev/null || true
cp -f $V/figS4_staging.png $P/figS5_staging.png 2>/dev/null || true
cp -f $V/fig7_honest_clinical.png $P/figS6_honest_clinical.png 2>/dev/null || true
export F15_RES=$PWD/$S F12D_RES=$PWD/work/f12d F12E_DIR=$PWD/work/f12d NESTED_CSV=$PWD/results/f12d/table_f12d_nested.csv
export UNIFIED=$PWD/$S/unified_results.json F15_DEC_CSV=$PWD/$S/table_f15c_xspecies_decoder.csv
# 2026-12-28: Exp C at 60k (three-seed mean table from step_f16h_merge_expc.py) replaces the 20k table for the {{dec.*}} numbers
[ -f results/f16/table_f15c_xspecies_decoder_60k.csv ] && export F15_DEC_CSV=$PWD/results/f16/table_f15c_xspecies_decoder_60k.csv
export CUSTOM_SENTENCES=$PWD/$P/custom_sentences.json PAPER_DIR=$PWD/$P
export F12G_DIR=$PWD/results/f12g
export F16_DIR=$PWD/results/f16                                                     # 2026-12-28 review (f16_derive)
export F17_DIR=$PWD/results/f17                                                     # 2026-12-31 full-cycle Nantes analysis (f17_derive)
export V4_TEMPLATE=$PWD/$V/manuscript_v4_template.md TABLES_V4=$PWD/$V/tables_v4.md V4_FIGSPECS=$PWD/$V/fig_specs.json
export A_TEMPLATE=$PWD/$P/manuscript_A_template.md TABLES_A=$PWD/$P/tables_A.md A_FIGSPECS=$PWD/$P/fig_specs.json
export A_SUPP_TEMPLATE=$PWD/$P/manuscript_A_supp_template.md                                              # 12-30: supplementary materials as a separate file
export F15_TABLES=$PWD/$P/tables_A.md F15_TEMPLATE=$PWD/$P/manuscript_A_template.md
export F15_OUT_MD=$PWD/$P/manuscript_A.md F15_OUT_DOCX=$PWD/$P/manuscript_A.docx
echo "[paper_A] node $(hostname)  $(date +%T)"
echo "--- 0/6 full-cycle figures (Figure 8, 9, S8 from results/f17)"; PAPER_DIR=$PWD/$P $PY -I scripts/step_f17_figs.py || { echo "f17 figures FAILED"; exit 1; }
echo "--- 1/6 custom sentences"; $PY -I scripts/f15_sentences.py || { echo "sentences FAILED"; exit 1; }
echo "--- 2/6 paper-A templates (main + supplementary), tables, fig_specs"; $PY -I scripts/make_paperA_template.py || { echo "template FAILED"; exit 1; }
echo "--- 3/6 fill placeholders"; $PY -I scripts/fill_manuscript.py || { echo "fill FAILED"; exit 1; }
echo "--- 4/6 docx";             $PY -I scripts/build_paper_docx.py || { echo "docx FAILED"; exit 1; }
echo "--- 5/6 supplementary: fill placeholders"; F15_TEMPLATE=$A_SUPP_TEMPLATE F15_OUT_MD=$PWD/$P/manuscript_A_supp.md $PY -I scripts/fill_manuscript.py || { echo "supp fill FAILED"; exit 1; }
echo "--- 6/6 supplementary docx";            F15_TEMPLATE=$A_SUPP_TEMPLATE F15_OUT_MD=$PWD/$P/manuscript_A_supp.md F15_OUT_DOCX=$PWD/$P/manuscript_A_supp.docx $PY -I scripts/build_paper_docx.py || { echo "supp docx FAILED"; exit 1; }
echo "--- unresolved placeholders in manuscript_A.md:"; grep -o "{{[^}]*}}\|\[PENDING[^]]*\]" $P/manuscript_A.md | sort | uniq -c | head -40
echo "--- unresolved placeholders in manuscript_A_supp.md:"; grep -o "{{[^}]*}}\|\[PENDING[^]]*\]" $P/manuscript_A_supp.md | sort | uniq -c | head -40
echo "--- MISSING keys reported by fill (see the .err log):"; grep -c "MISSING" logs/slurm_paper_A_${SLURM_JOB_ID:-0}.err 2>/dev/null || true
ls -la $P
echo PAPER-A-DONE
