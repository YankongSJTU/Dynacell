#!/usr/bin/env python
"""step_f15_tables.py -- render the manuscript (v3) markdown tables from work/f15/unified_results.json
(E:/4d/results/f15/, plus the f12d derived nodes from f12d_derive) and results/table_f15c_xspecies_decoder.csv,
so every number in the paper is the JSON number.  "Ours" = the 60k-step phys+dyn model in three seeds (mean ± SD)
with its three-seed ensemble as the reference for every paired test.  Output: E:/4d/paper/tables_v3.md"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f12d_derive  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RES15 = os.environ.get("F15_RES", r"E:\4d\results\f15")
R = f12d_derive.load(RES15, os.environ.get("F12D_RES", r"E:\4d\results\f12d"))
OUT = os.environ.get("F15_TABLES_OUT", r"E:\4d\paper\tables_v3.md")
A, P, FS, ST, X = R["arms"], R["paired"], R["fewshot"], R["staging"], R.get("expA", {})
HZ = [24, 36, 48, 60, 72]


def f(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def p(x):
    if x is None or not np.isfinite(x):
        return "—"
    return "< 10⁻⁴" if x <= 1e-4 else f"{x:.3f}"


def bold(s, yes):
    return f"**{s}**" if yes else s


out = []
OURS, ENS = "ours60k", "ens60k"
PV = P.get(OURS, {})          # ensemble (Ours) vs every arm / morphokinetics, by horizon
# ------------------------------------------------------------------ Table 1
rows1 = [("dinov2_base_f0", "DINOv2-base (2D, F0)"), ("dinov2_base_7max", "DINOv2-base (2D, 7-plane max)"), ("vit_mae_base_f0", "ViT-MAE-base (2D, F0)"),
         ("videomae_base_f0_tub", "VideoMAE-base (3D, F0 tubelet)"), ("videomae_base_7mean_tub", "VideoMAE-base (3D, 7-plane tubelet)"),
         ("f12_holdout", "F12 base 4D MAE (20M, 20k)"), ("f12b_reg", "`reg` pixel MSE (8.1M, 8k)"), ("f12b_phys", "`phys` +deriv (8.1M, 8k)"),
         ("f12c_aux_only", "`aux_only` +aux head (8.1M, 8k)"), ("f13_1plane_f0", "1-plane F0 `phys+dyn` (8.1M, 8k)"),
         ("f12b_phys_dyn", "7-plane `phys+dyn` (8.1M, 8k, seed 0)"), ("f12c_phys_dyn_20k", "7-plane `phys+dyn` (8.1M, 20k, seed 0; previous version)"),
         (OURS, "**Ours: 7-plane `phys+dyn` (8.1M, 60k) — mean ± SD over 3 seeds**"), (ENS, "**Ours: 60k three-seed ensemble [95% CI]**")]
out.append("Table 1. Comparison with 86M external foundation models under one evaluation protocol (5-fold embryo-grouped CV, nested hyper-parameter selection, 2,000× embryo-bootstrap 95% CIs). Strict ≤48 h = frames >48 h physically removed before encoding. tB MAE (n = 468, constant baseline 8.77 h); blastulation-by-112 h AUC (n = 516); appearance age on the frozen 141 test embryos (single-tubelet, zero temporal position); Oocytor zero-shot (frozen human encoder, 5-fold movie-grouped CV). Ours is reported as the mean ± SD of three independent pretraining seeds and as their out-of-fold ensemble; p: paired test of the ensemble vs. each model (cluster permutation for MAE/r, exact DeLong for AUC).\n")
out.append("| Model | Params | Strict ≤48 h `tB` MAE (h ↓) | p | ≤48 h Blast. AUC (↑) | p | App. age MAE (h ↓) | Oocytor Age r | Oocytor L3 Speed r | Oocytor L1 Radius r |")
out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
single = [k for k in A if k not in ("sampling", OURS, ENS) and "tb" in A[k]]
best_tb = min(A[k]["tb"]["48"]["mae"] for k in single)
best_auc = max(A[k]["auc"]["48"]["auc"] for k in single)
for k, lab in rows1:
    if k not in A:
        continue
    a = A[k]
    tb, au, ag, o = a["tb"]["48"], a["auc"]["48"], a.get("age"), a.get("ooc", {})
    par = {"dinov2_base_f0": "86.6M", "dinov2_base_7max": "86.6M", "vit_mae_base_f0": "85.8M", "videomae_base_f0_tub": "86.2M",
           "videomae_base_7mean_tub": "86.2M", "f12_holdout": "20.1M"}.get(k, "8.1M")
    if k == OURS:
        tb_s = f"**{f(tb['mae'])} ± {f(tb['sd'])}**"
        au_s = f"**{f(au['auc'])} ± {f(au['sd'])}**"
        ag_s = f"**{f(ag['mae'], 2)} ± {f(ag['sd'], 2)}**"
        out.append(f"| {lab} | {par} | {tb_s} | — | {au_s} | — | {ag_s} | {f(o.get('age_r'))} ± {f(o.get('age_r_sd'))} | "
                   f"{f(o.get('speed_r'))} ± {f(o.get('speed_r_sd'))} | {f(o.get('r_r'))} ± {f(o.get('r_r_sd'))} |")
        continue
    if k == ENS:
        tb_s = f"**{f(tb['mae'])}** [{f(tb['ci'][0])}, {f(tb['ci'][1])}]"
        au_s = f"**{f(au['auc'])}** [{f(au['ci'][0])}, {f(au['ci'][1])}]"
        out.append(f"| {lab} | {par} | {tb_s} | — | {au_s} | — | — | — | — | — |")
        continue
    pr = PV.get("48", {}).get(k, {})
    is_ours = k == "f12c_phys_dyn_20k"
    tb_s = f"{f(tb['mae'])} [{f(tb['ci'][0])}, {f(tb['ci'][1])}]"
    au_s = f"{f(au['auc'])} [{f(au['ci'][0])}, {f(au['ci'][1])}]"
    ag_s = f"{f(ag['mae'], 2)} [{f(ag['ci'][0], 1)}, {f(ag['ci'][1], 1)}]" if ag else "—"
    out.append(f"| {lab} | {par} | {bold(tb_s, is_ours or tb['mae'] == best_tb)} | {p(pr.get('tb_p'))} | "
               f"{bold(au_s, is_ours or au['auc'] == best_auc)} | {p(pr.get('auc_p'))} | {ag_s} | "
               f"{f(o.get('age_r'))} | {f(o.get('speed_r'))} | {f(o.get('r_r'))} |")
out.append("")
# ------------------------------------------------------------------ Table 2
rows2 = [("dinov2_base_f0", "DINOv2-base (86.6M, F0)"), ("vit_mae_base_f0", "ViT-MAE-base (85.8M, F0)"),
         ("videomae_base_f0_tub", "VideoMAE-base (86.2M, F0 tubelet)"), ("videomae_base_7mean_tub", "VideoMAE-base (86.2M, 7-plane tubelet)"),
         ("f12b_reg", "`reg` (8.1M, 8k)"), ("f12c_phys_dyn_20k", "7-plane `phys+dyn` (8.1M, 20k, seed 0)"),
         (OURS, "**Ours: 7-plane `phys+dyn` (8.1M, 60k), mean over 3 seeds (SD)**")]
out.append("Table 2. Clinical downstream utility under the same protocol: strict causal horizons H (frames >H physically removed before encoding), few-shot `tB` MAE (nested λ, 15 label subsamples; constant baseline 8.77 h), and 16-phase staging (14,447 labelled tubelets; P-A = static single-tubelet appearance with no timing cue for any encoder; P-B = causal context of K preceding tubelets, with (+t) the frame index and hours-post-ICSI appended to every encoder). Ours = mean over three pretraining seeds, with the seed SD in parentheses for the headline columns.\n")
out.append("| Model | AUC ≤24 h | AUC ≤36 h | AUC ≤48 h | AUC ≤60 h | AUC ≤72 h | `tB` ≤36 h | `tB` ≤48 h | `tB` 10% | `tB` 25% | `tB` 50% | Stage-16 P-A | P-B4 | P-B4+t | P-B8+t |")
out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
for k, lab in rows2:
    if k not in A:
        continue
    a, fs, st = A[k], FS.get(k, {}), ST.get(k, {})
    is_ours = k == OURS
    sd_ = lambda d, key: f" ({f(d[key])})" if is_ours and d and key in d else ""
    cells = []
    for H in HZ:
        cells.append(f(a["auc"].get(str(H), {}).get("auc")) + sd_(a["auc"].get(str(H), {}), "sd"))
    cells.append(f(a["tb"].get("36", {}).get("mae")) + sd_(a["tb"].get("36", {}), "sd"))
    cells.append(f(a["tb"]["48"]["mae"]) + sd_(a["tb"]["48"], "sd"))
    for fr in ("10", "25", "50"):
        cells.append(f(fs.get(fr, {}).get("mean")) + sd_(fs.get(fr, {}), "sd"))
    for pk in ("P-A", "P-B4", "P-B4+t", "P-B8+t"):
        cells.append(f(st.get(pk, {}).get("macro_f1")) + sd_(st.get(pk, {}), "sd"))
    out.append(f"| {lab} | " + " | ".join(bold(c, is_ours) for c in cells) + " |")
out.append("")
# ------------------------------------------------------------------ Table 3 (exp B)
out.append("Table 3. Experiment B: multi-plane feature pooling of the 86M baselines (every focal plane encoded independently; mean / max over the 7 planes; VideoMAE: 2-frame tubelet clips or a 16-frame clip resampled from frames ≤H, per plane). Same protocol and folds as Table 1; p vs. the model's own F0-plane variant.\n")
out.append("| Model | Input | `tB` ≤48 h MAE (h ↓) | p vs F0 | ≤48 h AUC | p vs F0 | AUC ≤36 h | App. age MAE (h ↓) |")
out.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
EB = P.get("expB", {})
for fam, lab in (("dinov2_base", "DINOv2-base"), ("vit_mae_base", "ViT-MAE-base"), ("videomae_base", "VideoMAE-base")):
    vs = [("f0", "F0 plane"), ("7mean", "7-plane mean"), ("7max", "7-plane max")] if fam != "videomae_base" else [("f0_tub", "F0 tubelet"), ("7mean_tub", "7-plane tubelet"), ("7mean_16f", "7-plane 16-frame")]
    for vk, vl in vs:
        k = f"{fam}_{vk}"
        if k not in A:
            continue
        a, e = A[k], EB.get(k, {}).get("48", {})
        out.append(f"| {lab} | {vl} | {f(a['tb']['48']['mae'])} | {'—' if vk.startswith('f0') else p(e.get('tb_p'))} | {f(a['auc']['48']['auc'])} | "
                   f"{'—' if vk.startswith('f0') else p(e.get('auc_p'))} | {f(a['auc'].get('36', {}).get('auc'))} | {f(a.get('age', {}).get('mae'), 2)} |")
    if f"{fam}_plane3" in A:
        pl = [A[f"{fam}_plane{j}"] for j in range(7)]
        out.append(f"| {lab} | single planes F−45…F+45: AUC range | " + f"{f(min(q['tb']['48']['mae'] for q in pl))}–{f(max(q['tb']['48']['mae'] for q in pl))} | | "
                   f"{f(min(q['auc']['48']['auc'] for q in pl))}–{f(max(q['auc']['48']['auc'] for q in pl))} | | | |")
out.append(f"| **Ours (7-plane tubelets, 8.1M, 60k; mean over 3 seeds)** | 7-plane tubelets | **{f(A[OURS]['tb']['48']['mae'])}** | | **{f(A[OURS]['auc']['48']['auc'])}** | | {f(A[OURS]['auc']['36']['auc'])} | {f(A[OURS]['age']['mae'], 2)} |")
out.append("")
# ------------------------------------------------------------------ Table 4 (exp A)
if X:
    out.append("Table 4. Experiment A (with the 20k-step encoder): Tier-1 (Helfrich–Fourier embryo contour with the F1f motion force and F1g outer gate) and Tier-2 (planar incompressible Stokes inversion, 2D+t) run label-free on the raw ~15-min F0 frames (≤48 h) of the Nantes cohort; 38 aggregated biophysical features (membrane radius / asymmetry / area rate, tissue-flow speed / radial component / enstrophy, forward–backward and temporal consistency; quantile-normalised within the training fold) fused with the frozen Tier-3 ≤48 h features and with ≤48 h morphokinetics (same nested protocol; embryos passing the Tier-1 quality control). Δ and p: paired test against the reference block named in the column.\n")
    out.append("| Feature block | Dim | `tB` ≤48 h MAE (h ↓) [95% CI] | reference | Δ vs ref | p | ≤48 h AUC [95% CI] | Δ vs ref | p |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for k, lab in (("tier12", "Tier-1/2 biophysical features only"), ("tier3", "Tier-3 frozen encoder only"), ("tier12+tier3", "Tier-1/2 + Tier-3"),
                   ("morpho", "≤48 h morphokinetics only"), ("morpho+tier12", "Morphokinetics + Tier-1/2"), ("morpho+tier3", "Morphokinetics + Tier-3"), ("tier12+tier3+morpho", "All three")):
        e = X.get(k)
        if not (isinstance(e, dict) and "auc" in e):
            continue
        vs = e.get("vs_ref", {})
        refn = {"tier3": "Tier-3", "morpho": "Morphokinetics"}.get(vs.get("ref"), "—")
        out.append(f"| {lab} | {e['dim']} | {f(e['tb'])} [{f(e['tb_ci'][0])}, {f(e['tb_ci'][1])}] | {refn} | {f(vs.get('tb_diff'))} | {p(vs.get('tb_p'))} | "
                   f"{f(e['auc'])} [{f(e['auc_ci'][0])}, {f(e['auc_ci'][1])}] | {f(vs.get('auc_diff'))} | {p(vs.get('auc_p'))} |")
    out.append("")
    ro = X.get("readout", {}).get("models", {})
    if ro:
        out.append("Table 4b. Tier-3 → Tier-1/2 read-out on the human cohort (20k-step encoder): Tier-2 planar-flow speed and Tier-1 embryo contour radius measured by the operators on the raw frames (±1.5 h around each Tier-3 tubelet) regressed on the frozen single-tubelet appearance tokens of each encoder (5-fold embryo-grouped nested ridge; movie/embryo-clustered bootstrap 95% CIs; p vs. Ours).\n")
        out.append("| Encoder (frozen) | Tier-2 flow speed r [95% CI] | p vs Ours | Tier-1 contour radius r [95% CI] | p vs Ours |")
        out.append("| :--- | :---: | :---: | :---: | :---: |")
        pv = X["readout"].get("paired_vs_ours", {})
        names = {"f12c_phys_dyn_20k": "**Ours, 20k-step encoder (7-plane phys+dyn, 8.1M)**", "dinov2_base_f0": "DINOv2-base (86.6M, F0)", "vit_mae_base_f0": "ViT-MAE-base (85.8M, F0)",
                 "videomae_base_f0_tub": "VideoMAE-base (86.2M, F0 tubelet)", "f12b_reg": "MAE reg (8.1M)", "f13_1plane_f0": "1-plane F0 phys+dyn (8.1M)", "timing_only": "Timing covariates only (tubelet index, hours)"}
        for k in ("f12c_phys_dyn_20k", "dinov2_base_f0", "vit_mae_base_f0", "videomae_base_f0_tub", "f12b_reg", "f13_1plane_f0", "timing_only"):
            d = ro.get(k, {})
            if not d:
                continue
            sp, rd = d.get("speed"), d.get("radius")
            pvs, pvr = pv.get(k, {}).get("speed", {}).get("p"), pv.get(k, {}).get("radius", {}).get("p")
            out.append(f"| {names.get(k, k)} | {f(sp['r'])} [{f(sp['ci'][0])}, {f(sp['ci'][1])}] | {'—' if k == 'f12c_phys_dyn_20k' else p(pvs)} | "
                       f"{f(rd['r'])} [{f(rd['ci'][0])}, {f(rd['ci'][1])}] | {'—' if k == 'f12c_phys_dyn_20k' else p(pvr)} |" if sp and rd else f"| {names.get(k, k)} | — | — | — | — |")
        out.append("")
    qc = json.load(open(os.path.join(RES15, "tier12_qc.json"), encoding="utf-8")) if os.path.exists(os.path.join(RES15, "tier12_qc.json")) else {}
    if qc:
        m, fr_ = qc["qc_medians"], qc["qc_fractions"]
        out.append(f"Tier-1/2 QC (n = {qc['n_embryos']} embryos with ≥4 frames ≤48 h): median forward–backward flow consistency {m['cons']:.2f} (>0 in {100*fr_['cons_gt_0']:.0f} % of embryos), median temporal coherence {m['tc']:.2f} (>0 in {100*fr_['tc_gt_0']:.0f} %), median embryo contour radius {m['r_embryo_um']:.1f} µm vs. zona-contour {m['r_zona_um']:.1f} µm, contour unstable (>15 % radius excursions) in {100*fr_['unstable_gt_0p2']:.0f} % of embryos.\n")
# ------------------------------------------------------------------ Table 5 (exp C)
c5 = os.path.join(RES15, "table_f15c_xspecies_decoder.csv")
if os.path.exists(c5):
    out.append("Table 5. Experiment C (with the 20k-step encoder): cross-species pixel decoding on 466 Oocytor mouse oocytes with the human-embryo encoder 100% frozen and only the 3-layer decoder re-trained (5-fold movie-grouped CV; identical mask realisation for every decoder and baseline; paired movie-bootstrap CI of the gain over the zero-shot decoder).\n")
    out.append("| Masking | Decoder | PSNR (dB) | Baseline PSNR (dB) | Gain vs zero-shot [95% CI] | Movies above baseline |")
    out.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for r in csv.DictReader(open(c5, encoding="utf-8")):
        base = "nearest-copy" if r["mask"] == "tube90" else "persistence"
        share = r.get("share_movies_above_baseline", "")
        share_s = "— (reference)" if share in ("", "nan") else f"{100 * float(share):.0f} %"
        gain = r["gain_vs_zeroshot_db"]
        ci = f" [{r['gain_ci_lo']}, {r['gain_ci_hi']}]" if r.get("gain_ci_lo") else ""
        out.append(f"| {'Tube 90 %' if r['mask'] == 'tube90' else 'Causal 12 frames'} | {r['decoder']} | {float(r['model_psnr_db']):.2f} | {base} {float(r['baseline_psnr_db']):.2f} | {gain}{ci} | {share_s} |")
    out.append("")
# ------------------------------------------------------------------ supplementary: seeds + 7-plane vs 1-plane
if R.get("seeds"):
    out.append("Table S1. Fold-assignment sensitivity of the headline endpoints (seed 0 = the pre-specified primary folds; seeds 1–4 = alternative 5-fold partitions).\n")
    out.append("| Model | `tB` ≤48 h (seed 0) | mean ± SD (seeds 0–4) | AUC ≤48 h (seed 0) | mean ± SD (seeds 0–4) |")
    out.append("| :--- | :---: | :---: | :---: | :---: |")
    for k, d in R["seeds"].items():
        if k == "ours60k":
            continue
        tbv = [A[k]["tb"]["48"]["mae"]] + [d[s]["tb"] for s in sorted(d) if s.isdigit()]
        auv = [A[k]["auc"]["48"]["auc"]] + [d[s]["auc"] for s in sorted(d) if s.isdigit()]
        lab = {"f12d_phys_dyn_60k_s0_60k": "**Ours 60k (seed 0)**", "f12c_phys_dyn_20k": "Ours 20k (seed 0; previous version)"}.get(k, A[k]["label"])
        out.append(f"| {lab} | {f(tbv[0])} | {f(np.mean(tbv))} ± {f(np.std(tbv, ddof=1))} | {f(auv[0])} | {f(np.mean(auv))} ± {f(np.std(auv, ddof=1))} |")
    out.append("")
# ------------------------------------------------------------------ supplementary: pretraining-steps scaling (Experiment D)
G = R.get("steps", {}).get("groups", {})
if G:
    out.append("Table S2. Experiment D: pretraining-steps scaling of the 7-plane `phys+dyn` model (8.1M) under the same protocol. Mean ± SD over three seeds (the 20k row = the previous version's seed-0 run plus two annealed control seeds); annealed = the cosine schedule ends at that step, snapshot = checkpoint taken mid-schedule of a longer run. tB ≤48 h (n = 468), blastulation-by-112 h AUC (n = 516), hold-out reconstruction PSNR on the 141 unseen embryos, appearance age on the same 141, Oocytor zero-shot speed r. Ensemble = mean of the three seeds' out-of-fold scores; p = paired test of the ensemble against the annealed 20k three-seed ensemble.\n")
    out.append("| Pretraining steps | tube-90% PSNR (dB) | causal-12 PSNR (dB) | `tB` ≤48 h MAE (h ↓) | AUC ≤48 h (↑) | Age MAE (h) | Oocytor speed r | Ensemble `tB` | Ensemble AUC | p (`tB`) | p (AUC) |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    order = ["8k", "20k annealed (3 seeds)", "20k snapshot in 60k run", "40k snapshot in 60k run", "60k annealed (3 seeds)", "20k snapshot in 100k run",
             "40k snapshot in 100k run", "60k snapshot in 100k run", "80k snapshot in 100k run", "100k annealed (3 seeds)"]
    for name in order:
        g = G.get(name)
        if not g or not g.get("tB48_mae_h_n"):
            continue
        ms_ = lambda c, nd=3: f"{f(g[c+'_mean'], nd)} ± {f(g[c+'_sd'], nd)}" if g[c+'_n'] > 1 else f"{f(g[c+'_mean'], nd)}"
        fin = name == "60k annealed (3 seeds)"
        out.append(f"| {name}{' **(Ours)**' if fin else ''} | {ms_('tube_psnr', 2)} | {ms_('c12_psnr', 2)} | {bold(ms_('tB48_mae_h'), fin)} | "
                   f"{bold(ms_('AUC48'), fin)} | {ms_('age_mae_h', 2)} | {ms_('ooc_speed_r')} | {f(g.get('ens_tb'))} | {f(g.get('ens_auc'))} | {p(g.get('ens_p_tb'))} | {p(g.get('ens_p_auc'))} |")
    out.append("")
v = P.get("7plane_vs_1plane", {}).get("48", {})
if v:
    out.append(f"7-plane vs. 1-plane F0 (8k `phys+dyn`, paired): Δ`tB` = {f(v['tb_diff'])} h (p = {p(v['tb_p'])}), ΔAUC = {f(v['auc_diff'])} (DeLong p = {p(v['auc_p'])}).\n")
open(OUT, "w", encoding="utf-8").write("\n".join(out))
print("wrote", OUT, len(out), "lines")
