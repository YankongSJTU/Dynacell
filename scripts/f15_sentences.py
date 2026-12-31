"""f15_sentences.py -- compose the data-dependent Exp-A sentences (paper/custom_sentences.json) from the unified JSON."""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
RES15 = os.environ.get("F15_RES", r"E:\4d\results\f15")
R = json.load(open(os.path.join(RES15, "unified_results.json"), encoding="utf-8"))
QC = json.load(open(os.path.join(RES15, "tier12_qc.json"), encoding="utf-8"))
X = R.get("expA", {})
out_path = os.environ.get("CUSTOM_SENTENCES", r"E:\4d\paper\custom_sentences.json")
S = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def pp(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "< 10⁻⁴" if p <= 1e-4 else (f"{p:.4f}" if p < 0.001 else f"{p:.3f}")


m = QC.get("qc_medians", {})
fr = QC.get("qc_fractions", {})
S["expA_qc_sentence"] = (
    f"Tier-1 localisation and the Stokes inversion passed label-free quality control in {QC.get('qc_pass')} of {QC.get('n_embryos')} embryos "
    f"({100 * QC.get('qc_pass') / max(QC.get('n_embryos'), 1):.0f} %; Section 3.2). Across the cohort the embryo contour sits inside the zona contour in "
    f"{100 * fr.get('embryo_radius_lt_zona', 0):.0f} % of embryos (median radii {m.get('r_embryo_um'):.1f} vs. {m.get('r_zona_um'):.1f} µm), contour radius excursions (> 15 %) occur in "
    f"{100 * fr.get('unstable_gt_0p2', 0):.1f} % of embryos, the planar flow has a median forward/backward consistency of {m.get('cons'):.2f} (> 0 in {100 * fr.get('cons_gt_0', 0):.0f} % of embryos) "
    f"and a median temporal coherence of {m.get('tc'):.2f} (> 0 in {100 * fr.get('tc_gt_0', 0):.0f} %), with a median speed of {m.get('speed_um_h'):.2f} µm/h -- a real, slowly varying "
    f"developmental motion rather than a noise-fitted field."
)
if X.get("readout"):
    ro = X["readout"]["models"]
    ours = ro.get("f12c_phys_dyn_20k", {})
    dino = ro.get("dinov2_base_f0", {})
    tim = ro.get("timing_only", {})
    pv = X["readout"].get("paired_vs_ours", {})

    def rr(d, t):
        v = d.get(t)
        return f"r = {f3(v['r'])} [{f3(v['ci'][0])}, {f3(v['ci'][1])}]" if v else "n/a"
    sp_ours, sp_dino, sp_tim = rr(ours, "speed"), rr(dino, "speed"), rr(tim, "speed")
    rd_ours, rd_dino = rr(ours, "radius"), rr(dino, "radius")
    p_sp = pp(pv.get("dinov2_base_f0", {}).get("speed", {}).get("p"))
    S["readout_sentence"] = (
        f"**The frozen Tier-3 representation reads the operators' measurements on the same human embryos.** Regressing the Tier-2 planar-flow speed and the Tier-1 embryo radius "
        f"measured on the raw frames (median over a ±1.5 h window around each of the {X['readout']['n_tubelets']:,} Tier-3 tubelets of the QC-pass embryos) on the single-tubelet "
        f"appearance tokens (5-fold embryo-grouped nested ridge) gives {sp_ours} for flow speed and {rd_ours} for contour radius with our 20k-step encoder, versus {sp_dino} and {rd_dino} for DINOv2-base "
        f"(paired Δr for speed {pv.get('dinov2_base_f0', {}).get('speed', {}).get('diff', 0):+.3f}, p {p_sp}), {rr(ro.get('f12b_reg', {}), 'speed')} for the pixel-only 4D MAE of the same architecture "
        f"and {sp_tim} / {rr(tim, 'radius')} for the timing covariates alone. "
        f"The human-embryo encoder therefore carries the same biophysical information that underpins its zero-shot transfer on mouse oocytes (Tier-2 speed r = 0.808 for this 20k-step encoder; 0.818 for the 60k-step model reported elsewhere), now measured within the pretraining cohort."
    )
t3, t12, both = X.get("tier3", {}), X.get("tier12", {}), X.get("tier12+tier3", {})
mo, mall = X.get("morpho", {}), X.get("tier12+tier3+morpho", {})
if t3 and t12 and both:
    v = both.get("vs_ref", {})
    vm = mall.get("vs_ref", {}) if mall else {}
    S["expA_results_paragraph"] = (
        f"**Fusion with the Tier-3 representation (Table S6; 20k-step encoder).** The 38 biophysical features alone carry little clinical signal (AUC {f3(t12.get('auc'))} [{f3(t12['auc_ci'][0])}, {f3(t12['auc_ci'][1])}], "
        f"`tB` MAE {f2(t12.get('tb'))} h; constant baseline 8.77 h). Concatenated with the frozen Tier-3 ≤48 h feature they {'raise' if v.get('auc_diff', 0) > 0 else 'do not raise'} the ≤48 h blastulation AUC from "
        f"{f3(t3.get('auc'))} to {f3(both.get('auc'))} (Δ {v.get('auc_diff', 0):+.3f}, DeLong p = {pp(v.get('auc_p'))}) while {'leaving' if abs(v.get('tb_diff', 0)) < 0.15 else 'worsening'} the `tB` MAE "
        f"({f3(t3.get('tb'))} → {f3(both.get('tb'))} h, Δ {v.get('tb_diff', 0):+.3f}, p = {pp(v.get('tb_p'))}). On this subset and with the 20k-step encoder, morphokinetics remain the strongest single block (AUC {f3(mo.get('auc'))}, `tB` {f2(mo.get('tb'))} h); "
        f"adding Tier-1/2 features to them does not help (AUC {f3(X.get('morpho+tier12', {}).get('auc'))}), and the three-way combination reaches AUC {f3(mall.get('auc'))} / `tB` {f2(mall.get('tb'))} h "
        f"(vs. the Tier-3 feature alone: Δ {vm.get('auc_diff', 0):+.3f}, p {pp(vm.get('auc_p'))}), still below morphokinetics here (standard protocol; the 60k-step model does not reach parity with them once evaluated leak-free, Section 4.9). The honest conclusion is that the Tier-1/2 operators run label-free on the human cohort with valid physics (QC above) and that their "
        f"measurements are readable from the Tier-3 latent space, but as *hand-engineered ≤48 h summaries* they add only a small, {'non-significant' if (v.get('auc_p', 1) > 0.05) else 'significant'} increment on top of the learned representation."
    )
    sp_r = X["readout"]["models"]["f12c_phys_dyn_20k"]["speed"]["r"] if X.get("readout") and "speed" in X["readout"]["models"].get("f12c_phys_dyn_20k", {}) else None
    S["expA_summary_short"] = (
        f"The Tier-1/2 operators run label-free on the human cohort ({100 * QC.get('qc_pass', 0) / max(QC.get('n_embryos', 1), 1):.0f} % passing quality control); their flow measurements are readable from the frozen Tier-3 latent space of the 20k-step encoder "
        f"(flow-speed r = {f3(sp_r)}, vs. {f3(X['readout']['models']['f12b_reg']['speed']['r'])} for the pixel-only MAE of the same architecture), and as hand-engineered summaries they add only a small, non-significant increment when fused with it"
        if sp_r is not None else f"add only a small, non-significant increment when fused with the Tier-3 representation (AUC {f3(t3.get('auc'))} → {f3(both.get('auc'))})"
    )
    S["expA_limitation_sentence"] = (
        f"Fused as 38 hand-engineered ≤48 h summaries (with the 20k-step encoder), the Tier-1/2 features {'improve the blastulation AUC over the Tier-3 feature only marginally' if v.get('auc_diff', 0) > 0 else 'do not improve the blastulation AUC'} "
        f"({f3(t3.get('auc'))} → {f3(both.get('auc'))}, p = {pp(v.get('auc_p'))}) and do not help `tB` timing; the closed loop is therefore established at the level of physical validity and latent readability, not yet as a clinical gain."
    )
json.dump(S, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("wrote", out_path)
for k in ("expA_summary_short", "expA_results_paragraph", "readout_sentence"):
    print(f"--- {k}:\n{S.get(k)}")
