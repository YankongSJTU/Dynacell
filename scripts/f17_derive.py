# -*- coding: utf-8 -*-
"""f17_derive.py -- sentences and tables of the full-cycle Nantes analysis (pilot A1 / A2, 2026-12-31) from
results/f17/pilot_f17.json (step_f17c_analysis.py): the label-free biophysical timeline of human
pre-implantation development (Section 4.7, Figure 8, Table S13, Figure S8) and the test of whether the
dynamics forecast the next event (Section 4.8, Figure 9, Table 4).  Used by fill_manuscript.py (R["f17"])."""
import json
import os

STAGES = ["t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9+", "tM", "tSB", "tB"]
NAMES = ["tPB2", "tPNa", "tPNf", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9+", "tM", "tSB", "tB", "tEB", "tHB"]
FEATURES = [("flow_speed", "Tier-2 flow speed (µm/h)"), ("flow_radial_abs", "radial speed (µm/h)"), ("flow_enstrophy", "enstrophy (µm/h)²"),
            ("g_r_eq", "envelope radius r$_{eq}$ (µm)"), ("g_asym", "asymmetry $\\sum k^2(a^2+b^2)$"), ("g_irr", "irregularity r$_{min}$ / r$_{mean}$")]


def load(d):
    p = os.path.join(d, "pilot_f17.json")
    D = json.load(open(p, encoding="utf-8"))
    tl, ex, pa = D["timeline"], D["expansion"]["summary"], D["pace"]
    pm = tl["phase_median"]
    cleave = ["t3", "t4", "t5", "t6", "t7", "t8", "t9+", "tM", "tSB", "tB", "tEB"]
    T = dict(n_qc=D["n_qc"], n_embryos=D["n_embryos"], v_pn=pm["tPNf:flow_speed"], v_lo=min(pm[f"{s}:flow_speed"] for s in cleave),
             v_hi=max(pm[f"{s}:flow_speed"] for s in cleave), r_z=pm["tPNf:g_r_eq"], r_m=pm["tM:g_r_eq"], r_e=pm["tEB:g_r_eq"],
             i_m=pm["t9+:g_irr"], i_e=pm["tEB:g_irr"], a_cl=max(pm[f"{s}:g_asym"] for s in ("t3", "t4", "t5", "t6", "t7", "t8")), a_e=pm["tEB:g_asym"],
             n_t2=tl["n"]["t2"], n_tM=tl["n"]["tM"], n_tB=tl["n"]["tB"], n_tEB=tl["n"]["tEB"])
    T["ratio"] = 0.5 * (T["v_lo"] + T["v_hi"]) / T["v_pn"]
    T["shrink_pct"] = 100 * (T["r_m"] / T["r_z"] - 1)
    T["expand_pct"] = 100 * (T["r_e"] / T["r_m"] - 1)
    T["shrink_abs"] = abs(T["shrink_pct"])
    E = dict(n=ex["n"], slope=ex["slope_um_per_h"]["median"], q25=ex["slope_um_per_h"]["q25"], q75=ex["slope_um_per_h"]["q75"],
             te_a=ex["by_TE"].get("A", {}).get("median"), te_a_n=ex["by_TE"].get("A", {}).get("n"), te_b=ex["by_TE"].get("B", {}).get("median"), te_b_n=ex["by_TE"].get("B", {}).get("n"),
             kw_p=ex["by_TE"].get("kruskal_p"), rho=ex["corr_with_tB"]["rho"], rho_p=ex["corr_with_tB"]["p"])
    E["te_bc"] = (ex["by_TE"]["B"]["median"] * ex["by_TE"]["B"]["n"] + ex["by_TE"].get("C", {}).get("median", 0) * ex["by_TE"].get("C", {}).get("n", 0)) / max(
        ex["by_TE"]["B"]["n"] + ex["by_TE"].get("C", {}).get("n", 0), 1)
    E["te_bc_n"] = ex["by_TE"]["B"]["n"] + ex["by_TE"].get("C", {}).get("n", 0)
    c = pa["cox"]; m0, m1 = c["models"]["morpho"], c["models"]["morpho+motion"]
    per = pa["per_stage"]
    aucs = [per[s]["arrest_vs_event_speed"]["auc"] for s in STAGES if s in per and "arrest_vs_event_speed" in per[s]]
    rhos = [per[s]["spearman_speed_vs_interval"]["rho"] for s in STAGES if s in per and "spearman_speed_vs_interval" in per[s]]
    P = dict(n=c["n"], n_fmt=f"{c['n']:,}", n_events=c["n_events"], n_embryos=c["n_embryos"], n_arrest=sum(per[s].get("n_arrest", 0) for s in per),
             c_morpho=m0["cv_cindex"], c_motion=m1["cv_cindex"], lrt_chi2=c["lrt"]["chi2"], lrt_df=c["lrt"]["df"], lrt_p=c["lrt"]["p"],
             auc_min=min(aucs), auc_max=max(aucs), rho_absmax=max(abs(r) for r in rhos),
             t8_rho=per.get("t8", {}).get("spearman_speed_vs_interval", {}).get("rho", 0.0),
             t8_lo=per.get("t8", {}).get("spearman_speed_vs_interval", {}).get("ci", [0, 0])[0],
             t8_hi=per.get("t8", {}).get("spearman_speed_vs_interval", {}).get("ci", [0, 0])[1],
             hr_prev=m1["hr"]["prev_int_z"], hr_prev_lo=m1["hr_lo"]["prev_int_z"], hr_prev_hi=m1["hr_hi"]["prev_int_z"],
             hr_r=m1["hr"]["g_r_eq_z"], hr_r_lo=m1["hr_lo"]["g_r_eq_z"], hr_r_hi=m1["hr_hi"]["g_r_eq_z"], p_r=m1["p"]["g_r_eq_z"],
             motion_hr_min=min(m1["hr"][k] for k in m1["hr"] if k.endswith("_z") and k not in ("age_z", "prev_int_z")),
             motion_hr_max=max(m1["hr"][k] for k in m1["hr"] if k.endswith("_z") and k not in ("age_z", "prev_int_z")),
             motion_ci_excl1=sum(1 for k in m1["hr"] if k.endswith("_z") and k not in ("age_z", "prev_int_z") and (m1["hr_lo"][k] > 1 or m1["hr_hi"][k] < 1)))
    A = D.get("associations", {})
    best = max(A.get("reaching_tB", {}).items(), key=lambda kv: abs(kv[1]["auc"] - 0.5)) if A.get("reaching_tB") else None
    kw = min(A.get("by_grade", {}).items(), key=lambda kv: kv[1]["kw_p"]) if A.get("by_grade") else None
    AS = dict(n=A.get("n"), n_tests=A.get("n_tests"), auc_max=A.get("auc_max"), kw_min=A.get("kw_min"),
              best_key=best[0] if best else None, best_auc=best[1]["auc"] if best else None, best_p=best[1]["p"] if best else None,
              best_n_fail=best[1]["n_b"] if best else None, bonf=min(1.0, best[1]["p"] * A.get("n_tests", 1)) if best else None,
              kw_key=kw[0] if kw else None, bonf_kw=min(1.0, kw[1]["kw_p"] * A.get("n_tests", 1)) if kw else None)
    return dict(timeline=T, expansion=E, pace=P, assoc=AS, _raw=D)


def fmt_p(p):
    return "< 10⁻⁴" if p < 1e-4 else (f"{p:.3f}" if p >= 0.001 else f"{p:.4f}")


def sentences(F):
    T, E, P = F["timeline"], F["expansion"], F["pace"]
    S = {}
    S["timeline_qc_sentence"] = (f"{T['n_qc']} of {T['n_embryos']} embryos pass quality control (ring balance ≥ 0.6, edge contrast ≥ 1.0, forward/backward and "
                                f"temporal consistency > 0, the tracked ring within 1.3× its day-1 radius and the contour on it in ≥ 60 % of frames).")
    S["timeline_paragraph"] = (
        f"Planar-flow speed was {T['v_pn']:.2f} µm/h during the pronuclear stages and rose at the first cleavage to a plateau of "
        f"{T['v_lo']:.1f}–{T['v_hi']:.1f} µm/h (phase medians from the 4-cell stage to the expanded blastocyst), a ×{T['ratio']:.1f} step that is the clearest "
        f"feature of the whole timeline (Figure 8a, d). The envelope shrank continuously from {T['r_z']:.1f} µm in the zygote to {T['r_m']:.1f} µm in the "
        f"compacted morula ({T['shrink_pct']:+.0f} %) and expanded again to {T['r_e']:.1f} µm at the expanded-blastocyst stage ({T['expand_pct']:+.0f} % relative to the "
        f"morula), while the contour became rounder (r$_{{min}}$/r$_{{mean}}$ {T['i_m']:.2f} in cleavage, {T['i_e']:.2f} at tEB; Figure 8c) and less asymmetric "
        f"(Figure 8d). Compaction and blastocyst expansion therefore appear in the label-free measurements as a shrinkage and re-expansion of the envelope, "
        f"not as a change of motion: the flow speed after the first cleavage is flat across compaction and cavitation (Figure 8a).")
    S["expansion_sentence"] = (
        f"The expansion rate between tB and tEB had a population median of {E['slope']:.2f} µm/h (IQR {E['q25']:.2f}–{E['q75']:.2f}; n = {E['n']}); it was "
        f"faster in TE grade-A blastocysts than in grade B/C ({E['te_a']:.2f} vs. {E['te_bc']:.2f} µm/h) but not significantly so with {E['te_a_n']} and "
        f"{E['te_bc_n']} graded embryos (Kruskal–Wallis p = {E['kw_p']:.2f}), and only weakly related to the time of blastocyst formation "
        f"(Spearman ρ = {E['rho']:+.2f}, p = {E['rho_p']:.2f}; Figure S8, Table S13).")
    S["pace_setup_sentence"] = (
        f"Every observed transition from t2→t3 to tB→tEB was used ({P['n']:,} transitions in {P['n_embryos']} embryos; {P['n_events']:,} with the next event "
        f"observed, {P['n'] - P['n_events']:,} without it and censored at the end of recording or at arrest).")
    S["pace_cox_sentence"] = (
        f"with morphokinetic covariates alone (age at the event and the previous interval) the embryo-grouped C-index was {P['c_morpho']:.3f}, with the eight "
        f"motion features added {P['c_motion']:.3f}; the likelihood-ratio test for the motion block gave χ² = {P['lrt_chi2']:.1f} on {P['lrt_df']} degrees of "
        f"freedom (p = {P['lrt_p']:.2f}); no hazard ratio of the seven motion quantities excluded 1 (Figure 9c–d).")
    S["pace_paragraph"] = (
        f"If the measured dynamics carried information about what happens next, the motion right after a division should predict when the next division "
        f"occurs. We tested this with the motion measured 1–6 h after each event, a window that is closed before any next event is observed. " + S["pace_setup_sentence"] + " "
        f"Motion added nothing: " + S["pace_cox_sentence"] + " Per stage, the Spearman correlation between the post-event speed and the next interval lay within "
        f"±{P['rho_absmax']:.2f} of zero with every 95 % bootstrap interval straddling zero except at the 8-cell stage (ρ = {P['t8_rho']:+.2f}, interval "
        f"[{P['t8_lo']:+.2f}, {P['t8_hi']:+.2f}]; Figure 9a; Table 4), and embryos that never reached the next event (≥ 24 h of follow-up) had the same post-event speed as those that did "
        f"(AUC {P['auc_min']:.2f}–{P['auc_max']:.2f} across stages; Figure 9b). The only covariates with any signal were morphokinetic—a longer previous interval "
        f"predicts a longer next one (HR {P['hr_prev']:.2f} per SD, 95 % CI {P['hr_prev_lo']:.2f}–{P['hr_prev_hi']:.2f})—and, among the eight features of the "
        f"motion block, only the envelope radius (HR {P['hr_r']:.2f}, CI {P['hr_r_lo']:.2f}–{P['hr_r_hi']:.2f}): a size effect rather than a motion effect. At the "
        f"~15-min frame rate of clinical incubators, "
        f"the dynamics that the instrument measures faithfully are not a leading indicator of the next morphokinetic event.")
    A_ = F["assoc"]
    lab = {"v_tSB": "flow speed during the cavitation phase (tSB)", "v_t4": "flow speed at the 4-cell stage", "v_t9p": "flow speed at the 9+-cell stage"}.get(A_["best_key"], A_["best_key"])
    S["assoc_sentence"] = (
        f"Across {A_['n_tests']} phase-level tests (motion, radius and shape in each phase against reaching the blastocyst stage, and against TE and ICM grade; "
        f"{A_['n']} embryos) the strongest association with reaching tB was {lab} (AUC {A_['best_auc']:.2f} against the {A_['best_n_fail']} embryos that started "
        f"cavitation but never formed a blastocyst; Mann–Whitney p = {A_['best_p']:.3f}), and the strongest association with a grade reached p = {A_['kw_min']:.3f}; "
        f"neither survives correction for the number of tests (Bonferroni p = {A_['bonf']:.2f} and {A_['bonf_kw']:.2f}), and the first is confounded with the "
        f"duration of the failing phase, which runs to the end of recording with little motion. We therefore read the phase-level measurements as carrying no "
        f"outcome information beyond chance.")
    S["timeline_abstract_sentence"] = (
        f"Run on every frame of the pre-implantation period, the operators yield a label-free biophysical timeline of human development: flow speed "
        f"steps up ×{T['ratio']:.1f} at the first cleavage and then stays flat, the envelope shrinks {abs(T['shrink_pct']):.0f} % to the compacted morula and "
        f"re-expands {abs(T['expand_pct']):.0f} % at the blastocyst stage, and the contour rounds up.")
    S["pace_abstract_sentence"] = (
        f"the dynamics do not forecast the next event: across {P['n']:,} cleavage-to-blastocyst transitions, motion 1–6 h after an event does not predict the "
        f"time to the next division or arrest (C-index {P['c_morpho']:.2f} with morphokinetics alone, {P['c_motion']:.2f} with motion added; p = {P['lrt_p']:.2f}).")
    return S


def pace_table(F):
    per = F["_raw"]["pace"]["per_stage"]
    rows = ["| Transition from | Transitions | Next event observed | Never (≥ 24 h follow-up) | Spearman ρ, post-event speed vs. next interval [95 % CI] | AUC, event vs. never |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |"]
    for s in STAGES:
        d = per.get(s, {})
        sp = d.get("spearman_speed_vs_interval"); ar = d.get("arrest_vs_event_speed")
        sp_s = f"{sp['rho']:+.2f} [{sp['ci'][0]:+.2f}, {sp['ci'][1]:+.2f}]" if sp else "—"
        auc_s = f"{ar['auc']:.2f}" if ar else "—"
        rows.append(f"| {s} | {d.get('n', '')} | {d.get('n_event', '')} | {d.get('n_arrest', '')} | {sp_s} | {auc_s} |")
    P = F["pace"]
    head = (f"Table 4. The dynamics after an event do not forecast the next event. For every observed transition (t2→t3 … tB→tEB) the Tier-2 flow speed "
            f"measured 1–6 h after the event is correlated (Spearman ρ, 1,000× bootstrap CI) with the time to the next event among embryos in which the next event "
            f"was observed (interval > 6 h), and compared between embryos that reached the next event and embryos that never did with ≥ 24 h of recording "
            f"(AUC = probability that a random embryo with the event has the higher speed; 0.5 = no difference). Transitions whose window was not fully "
            f"observed before the next event are not usable and omitted. Stage-stratified Cox model on the same rows (Figure 9c–d): morphokinetic covariates alone, "
            f"embryo-grouped 5-fold C-index {P['c_morpho']:.3f}; with eight motion features added {P['c_motion']:.3f}; likelihood-ratio χ² = {P['lrt_chi2']:.1f} on "
            f"{P['lrt_df']} df, p = {P['lrt_p']:.2f}.")
    return head + "\n\n" + "\n".join(rows)


def timeline_table(F):
    tl = F["_raw"]["timeline"]; pm = tl["phase_median"]
    names = [n for n in NAMES if n != "tHB"]
    head = ("Table S13. A label-free biophysical timeline of human pre-implantation development: population median (over embryos) of each embryo's median "
            "operator measurement within its own annotated phase (Nantes cohort; QC-pass embryos; the hatching phase, n = 2, is omitted). Flow speed, radial "
            "speed and enstrophy from the Tier-2 planar incompressible Stokes inversion; envelope radius, asymmetry and irregularity from the Tier-1 Helfrich–"
            "Fourier contour. Figure 8a–c shows the same quantities against hours post-ICSI.")
    cols = ["Quantity"] + [f"{n} ({tl['n'][n]})" for n in names]
    rows = ["| " + " | ".join(cols) + " |", "|" + " :--- |" * len(cols)]
    for key, lab in FEATURES:
        vals = []
        for n in names:
            v = pm.get(f"{n}:{key}")
            vals.append("—" if v is None else (f"{v:.3f}" if key in ("flow_enstrophy", "g_asym") else f"{v:.2f}"))
        rows.append("| " + " | ".join([lab] + vals) + " |")
    return head + "\n\n" + "\n".join(rows)


def _minus(s):
    import re
    return re.sub(r"(?<![\w])-(?=\d)", "−", s)        # a hyphen before a digit is a minus sign


def all_outputs(F):
    S = sentences(F)
    S["pace_table"] = pace_table(F)
    S["TABLE_S13"] = timeline_table(F)
    return {k: _minus(v) for k, v in S.items()}
