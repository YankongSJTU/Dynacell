# Biophysics-constrained quantification and representation of cellular dynamics from unlabelled time-lapse microscopy

Code for the paper *Biophysics-Constrained Quantification and Representation of Cellular Dynamics from Unlabelled Time-Lapse Microscopy*.

A label-free time-lapse video of an oocyte or embryo is a 3-D + t movie (7 focal planes × 48 frames here). This repository measures what happens in it:

1. **Tier 1 — membrane.** A Helfrich-regularised Fourier contour with a per-ray motion step force and an outer-zona tangential gate (`step_f1d` → `step_f1g`).
2. **Tier 2 — flow.** A stream-function inversion of planar incompressible Stokes flow inside the membrane (`step_f11_oocytor_flow`); robust / adaptive penalty variants and the optical-flow controls (Farnebäck, TV-L1, ILLK, RAFT-Small) that show where the physics prior is necessary.
3. **Tier 3 — neural representation.** PhysTubeMAE, a compact 8.1M-parameter 7-plane masked autoencoder pretrained with spatiotemporal derivative losses and a motion-cue auxiliary head (`step_f12b_phys_mae.py`), whose frozen tokens read the solver's velocity back in 0.23 ms per tubelet and transfer zero-shot across species (human embryo → mouse oocyte).
4. **Audit.** A nested, horizon-truncated pretraining protocol that separates real signal from pretraining-level leakage in outcome prediction (`audit_f12b_strict_causal.py`, `step_f12d_*`, `step_f12e_*`).

The tool measures the dynamics that are occurring; it is **not** an outcome predictor — the paper shows why, with the audit.

## Layout

```
scripts/            all Python modules, flat (they import each other by file name from the same directory)
  Tier 1            step_f1c_*, step_f1d_*, step_f1e_*, step_f1f_*, step_f1g_*
  Tier 2            step_f11_oocytor_flow.py (+ _fig, _lag_test), step_f12g_flow_baselines.py, step_f12g_flow_fig.py,
                    step_f16d_solver_robust.py (Charbonnier / SNR-adaptive penalties), step_f16e_fair_timing.py
  Tier 3            step_f12_cache.py (x128 / x256 memmaps), step_f12_mae.py, step_f12b_phys_mae.py (the 2x2 ablation arms),
                    step_f16a_pair_cache.py / step_f16b_distill_targets.py / step_f16c_merge.py (Tier-1/2 targets on every
                    pretraining frame), make_f16c.py -> step_f16c_distill_mae.py (direct-distillation variant, background masking,
                    axial-attention and JEPA pilots)
  evaluation        step_f13_stats.py (Oocytor zero-shot read-out, strict features), step_f13_external_sota.py (86M baselines),
                    step_f15_unified_eval.py (one protocol: grouped CV, bootstrap CIs, paired tests), step_f14_downstream_suite.py,
                    step_f14b_dynamic_staging.py, step_f15a_* / step_f15b_* / step_f15c_* (Experiments A, B, C),
                    step_f12d_* (steps sweep, nested and horizon-truncated pretraining, held-out 141), step_f12e_* (mechanism experiment),
                    audit_f12b_strict_causal.py, step_f12g_twin_nebd.py (NEBD read-back), step_f16f_* / step_f16g_* / step_f16h_*
  paper             f12d_derive.py, f12e_derive.py, f12g_derive.py, f15_sentences.py, f16_derive.py (numbers -> sentences and
                    tables, no number typed by hand), step_f12e_tables.py, step_f15_tables.py, figure scripts
                    (step_f12e_figs.py, step_f15_figs.py, step_paperA_figs.py, step_f16i_fig6.py, make_paper_figs_2_to_5.py),
                    export_panels.py (every figure as individual 450-dpi panels)
slurm/              SLURM examples (one GPU node, 4x A800); replace ${HOME}/projects/4dcell with your project root
```

## Data

* **Nantes human embryo cohort** (7-plane time-lapse, 704 embryos): Gomez et al., *Data in Brief* 42, 108258 (2022); Zenodo [10.5281/zenodo.6390798](https://doi.org/10.5281/zenodo.6390798).
* **Oocytor mouse oocyte maturation movies** (466 movies with manual membrane masks): Zenodo [6502852](https://zenodo.org/record/6502852).

`step_f12_cache.py` builds the training memmaps (`x128.npy`, `x256.npy`, `meta.npz`) from the Nantes tarballs; `step_f12c_oocytor_cache.py` builds the Oocytor 48-frame cache.

## Environment

Python 3.12, PyTorch 2.4 (CUDA 12.1), torchvision 0.19 (RAFT-Small), numpy 2.1, scipy 1.15, scikit-learn 1.7, OpenCV 4.10, tifffile, matplotlib 3.10, statsmodels, lifelines — see `environment.yml`. One A800 (80 GB) per training run; everything else runs on a workstation.

## Reproducing the paper

Every number in the paper is produced by the scripts above under one configuration; `f*_derive.py` turn the result JSON/CSV files into the sentences and tables. The main entry points, in order:

| Paper section | Run |
| :--- | :--- |
| 4.1 Tier 1 / Tier 2 on 466 oocytes | `step_f1d_oocytor_movies.py` → `step_f1f_local.py` → `step_f1g_local.py` → `step_f11_oocytor_flow.py --all` → `step_f11_oocytor_flow_fig.py` |
| 4.2 Optical-flow control, robust penalties, fair cost | `slurm_f12g.sh` (→ `step_f12g_flow_baselines.py`, `step_f12g_flow_fig.py`), `step_f16d_solver_robust.py`, `step_f16e_fair_timing.py --part cpu/--part raft` |
| 4.3 Neural twin, 2×2 ablation, steps, Experiment H, pilots | `slurm_f12b_ablation.sh`, `slurm_f12c_chain.sh`, `slurm_f12d_steps60k.sh`, `slurm_f16_cache.sh` → `slurm_f16_targets.sh` → `slurm_f16_train.sh` → `slurm_f16_eval.sh` |
| 4.4 NEBD read-back | `step_f12g_twin_nebd.py` |
| 4.5 Cross-species zero-shot, decoder refit | `step_f12c_oocytor_zeroshot.py`, `step_f15c_xspecies_decoder.py --ckpt <60k encoder>` + `step_f16h_merge_expc.py` |
| 4.6 Human cohort (Experiment A) | `slurm_f15a_cache.sh` → `slurm_f15a_tier12.sh`; read-out: `step_f16f_expA60k.py` |
| 4.7 Label-free timeline of human pre-implantation development (Figure 8, Table S13) | `slurm_f17_cache.sh` (→ `step_f17a_full_cache.py`) → `slurm_f17_full.sh` (→ `step_f17b_full_tier12.py`) → `step_f17c_analysis.py` → `f17_derive.py`, `step_f17_figs.py` |
| 4.8 Do the dynamics forecast the next event? (Figure 9, Table 4) | `step_f17c_analysis.py` (Cox / per-transition tests) → `f17_derive.py`, `step_f17_figs.py` |
| 4.9 Audit | `slurm_f12d_nested.sh`, `slurm_f12d_cut.sh`, `slurm_f12e_cut_eval.sh`, `step_f12e_honest_downstream.py`, `audit_f12b_strict_causal.py` |

Set `F1D_PROJ` (project root), `F1D_BASE` (data root) and, where a script reads results, the `F15_RES` / `F12D_RES` / `F16_DIR` / `F17_DIR` environment variables described in the script headers.

## What is not included

Data (download from Zenodo), result files (they contain per-embryo / per-movie predictions), the manuscript templates, and the cluster-specific transfer scripts.

## License and citation

MIT License (see `LICENSE`). If you use this code, cite the paper (see `CITATION.cff`).
