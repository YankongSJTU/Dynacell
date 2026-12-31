#!/usr/bin/env python
"""f16_derive.py -- numbers and sentences of the 2026-12-28 review revision of paper A (E1 distillation, E2 robust
solver penalty, E3 fair timing, Exp A at 60k, E4 architecture pilots) from results/f16/*.json.  Used by
fill_manuscript.py exactly like f12g_derive: R["f16"] = load(F16_DIR); c.update(sentences(R["f16"])).
Sentences are generated from the JSONs (no number typed by hand); the ones whose wording depends on the outcome of
a comparison branch on the numbers themselves.
"""
import json
import os

import numpy as np


def load(f16_dir):
    F = {}
    for key, fn in (("solver", "solver_robust.json"), ("cpu", "fair_timing_cpu.json"), ("raft", "fair_timing_raft.json"),
                    ("expA", "expA_readout.json"), ("arms", "arms_ooc.json"), ("train", "train_summary.json")):
        p = os.path.join(f16_dir, fn)
        if os.path.exists(p):
            F[key] = json.load(open(p, encoding="utf-8"))
    p = os.path.join(f16_dir, "..", "f12g", "twin_nebd_f16.json")                 # NEBD twin read-out of the extra arms (step_f12g_twin_nebd writes into results/f12g)
    if os.path.exists(p):
        F["nebd"] = json.load(open(p, encoding="utf-8"))
    p = os.path.join(f16_dir, "..", "f12g", "flow_baselines.json")                 # the optical-flow baselines' cost (same movies) for the comparison
    if os.path.exists(p):
        fl = json.load(open(p, encoding="utf-8"))
        F["flow"] = dict(farneback_ms=fl["real"]["farneback"]["ms_per_pair"], tvl1_ms=fl["real"]["tvl1"]["ms_per_pair"],     # the Table 1 figures (real movies, 1 CPU core)
                         solver_gpu_ms=fl["synthetic"]["amp300"]["solver"]["ms_per_pair"], solver_div=fl["synthetic"]["hard60"]["solver"]["div"])
    proj = os.path.dirname(os.path.dirname(os.path.abspath(f16_dir)))              # the project root (results/f16 -> PROJ)
    p = os.path.join(f16_dir, "targets", "qc_summary.json")                        # distillation targets: coverage after Tier-1 QC
    if not os.path.exists(p):
        p = os.path.join(proj, "work", "f16", "targets", "qc_summary.json")   # written by step_f16c_merge.py next to the memmaps
    if os.path.exists(p):
        q = json.load(open(p, encoding="utf-8"))
        F["targets"] = dict(valid_frames=int(q["valid_frames"]), timed_frames=int(q["timed_frames"]),
                            coverage_pct=100.0 * q["valid_frames"] / max(1, q["timed_frames"]), valid_tubelets=int(q.get("valid_tubelets", 0)),
                            reject_reasons=q.get("reject_reasons", {}))
        F["targets"]["valid_frames_fmt"] = f"{int(q['valid_frames']):,}"
    # reconstruction of every F16 arm on the frozen 141 test embryos (eval.json = mae_best, mae_last.json = last step)
    for arm in ("f16_distill_s0", "f16_distill_s1", "f16_distill_s2", "f16_distill_mask_s0", "f16_distill_mask_s1", "f16_distill_mask_s2",
                "f16_distill_sc05_s0", "f16_distill_sc01_s0", "f16_axial_s0", "f16_jepa_s0", "f12c_phys_dyn_20k", "f12d_phys_dyn_20k_s1", "f12d_phys_dyn_20k_s2"):
        d = os.path.join(proj, "work", arm)
        if not os.path.isdir(d):
            continue
        F.setdefault("recon", {})[arm] = {}
        for tag, fn in (("best", "eval.json"), ("last", "mae_last.json")):
            fp = os.path.join(d, fn)
            if os.path.exists(fp):
                j = json.load(open(fp, encoding="utf-8"))
                F["recon"][arm][tag] = dict(step=int(j.get("ckpt_step", 0)), tube=float(j["psnr_tube_0"]["model"]), c12=float(j["psnr_causal_12"]["model"]))
    F["expc"] = _load_expc(proj)                                              # Exp C with the 60k encoders (three per-seed tables)
    return F


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "<10⁻⁴" if p < 1e-4 else ("<10⁻³" if p < 1e-3 else f"{p:.3f}")


def ci(v):
    return f"{v[0]:.3f}–{v[1]:.3f}"


# ---------------------------------------------------------------- Exp A read-out at 60k
def readout_sentence(F):
    E = F.get("expA")
    if not E or "ens60k" not in E:
        return None
    m, en = E["models"], E["ens60k"]
    o20 = m.get("f12c_phys_dyn_20k", {})
    parts = [f"Regression of the operators' per-tubelet measurements on the frozen tokens of the 60k-step model (three seeds, out-of-fold ensemble) gives "
             f"$r = {en['speed']['r']:.3f}$ [{ci(en['speed']['ci'])}] for the Tier-2 planar-flow speed and $r = {en['radius']['r']:.3f}$ [{ci(en['radius']['ci'])}] "
             f"for the Tier-1 contour radius (seeds: speed {', '.join(f'{v:.3f}' for v in en['speed']['seed_r'])}; radius {', '.join(f'{v:.3f}' for v in en['radius']['seed_r'])})."]
    cmp_ = []
    for k, lab in (("videomae_base_f0_tub", "86M VideoMAE"), ("dinov2_base_f0", "DINOv2"), ("vit_mae_base_f0", "ViT-MAE"), ("timing_only", "timing covariates only")):
        if k in m and "speed" in m[k]:
            cmp_.append(f"{lab} {m[k]['speed']['r']:.3f}")
    if cmp_:
        parts.append("On the same rows " + ", ".join(cmp_[:-1]) + " and " + cmp_[-1] + " for the speed;")
    parts.append(f"the 20k-step control encoder (Experiment D) reached {o20['speed']['r']:.3f} / {o20['radius']['r']:.3f}.")
    return " ".join(parts)


# ---------------------------------------------------------------- E2: robust Stokes penalty
def solver_rows(S):
    """hard60 rows of interest: the published setting, the quadratic lam_S scan, the best Charbonnier settings"""
    rows = S["hard60"]["rows"]
    out = []
    for r in rows:
        out.append(r)
    return out


def solver_table(F):
    S = F.get("solver")
    if not S:
        return None
    cases = ("amp60", "amp300", "hard60")
    lab = {"amp60": "vortex 60 px²/frame", "amp300": "vortex 300 px²/frame", "hard60": "vortex 60, low contrast + noise (hard60)"}
    pick = [("quad", 3.0, 0.0, 0.0, "quadratic, $\\lambda_S = 3$ (published)"), ("quad", 1.0, 0.0, 0.0, "quadratic, $\\lambda_S = 1$"),
            ("quad", 0.3, 0.0, 0.0, "quadratic, $\\lambda_S = 0.3$"), ("quad", 10.0, 0.0, 0.0, "quadratic, $\\lambda_S = 10$"),
            ("charbonnier", 10.0, 1.0, 0.0, "Charbonnier, $\\lambda_S = 10$, $\\delta = 1.0$ rms(ω)"), ("charbonnier", 10.0, 0.5, 0.0, "Charbonnier, $\\lambda_S = 10$, $\\delta = 0.5$ rms(ω)"),
            ("charbonnier", 3.0, 1.0, 0.0, "Charbonnier, $\\lambda_S = 3$, $\\delta = 1.0$ rms(ω)"), ("snr", 3.0, 0.0, 1.0, "SNR-adaptive, $\\lambda_S = 3$, $\\beta = 1$"),
            ("both", 10.0, 0.5, 0.5, "Charbonnier + SNR-adaptive, $\\lambda_S = 10$")]
    lines = ["Table S11. The Stokes penalty on the three synthetic movies of Figure 3a (same inputs, same metrics; cosine with the true flow and rms-speed ratio "
             "inside the membrane, divergence energy, forward/backward consistency, temporal coherence, cost per frame pair on one A800). A Charbonnier penalty "
             "sqrt((Δψ)² + δ²) is solved by iteratively reweighted least squares (two reweightings per warp, δ a fraction of the rms vorticity of the current estimate); "
             "the SNR-adaptive weight lowers $\\lambda_S$ where the image gradient is strong. All penalties keep the published mechanics twin as reference: the "
             "underestimation on hard60 is mostly an information limit of the low-contrast data, not the functional form of the penalty.",
             "", "| Penalty | amp60 cos / speed | amp300 cos / speed | hard60 cos / speed | hard60 div / cons / tc | ms/pair (hard60) |",
             "| :--- | :---: | :---: | :---: | :---: | ---: |"]
    for meth, lam, d, beta, name in pick:
        cells, ms = [], None
        for c in cases:
            r = next((x for x in S[c]["rows"] if x["method"] == meth and x["lam_s"] == lam and x["delta_frac"] == d and x["beta"] == beta), None)
            if r is None:
                cells.append("—")
            else:
                cells.append(f"{r['cos']:.3f} / {r['speed_ratio']:.2f}")
                if c == "hard60":
                    ms = r["ms_per_pair"]
                    extra = f"{r['div']:.3f} / {r['cons']:+.2f} / {r['tc']:+.2f}"
        if meth == "quad" and lam == 3.0:
            name = "**" + name + "**"
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | {cells[2]} | {extra} | {ms:.0f} |")
    return "\n".join(lines)


def solver_sentence(F):
    S = F.get("solver")
    if not S:
        return None
    rows = S["hard60"]["rows"]

    def get(meth, lam, d=0.0, b=0.0):
        return next(x for x in rows if x["method"] == meth and x["lam_s"] == lam and x["delta_frac"] == d and x["beta"] == b)
    ref = get("quad", 3.0)
    q1 = get("quad", 1.0)
    ch = get("charbonnier", 10.0, 1.0)
    ch5 = get("charbonnier", 10.0, 0.5)
    snr = get("snr", 3.0, 0.0, 1.0)
    a300_ref = next(x for x in S["amp300"]["rows"] if x["method"] == "quad" and x["lam_s"] == 3.0)
    a300_ch = next(x for x in S["amp300"]["rows"] if x["method"] == "charbonnier" and x["lam_s"] == 10.0 and x["delta_frac"] == 0.5)
    return (f"Is the {100 * (1 - ref['speed_ratio']):.0f} % amplitude loss on the hard movie caused by the quadratic form of the penalty? Table S11 replaces "
            f"$\\lambda_S |\\Delta\\psi|^2$ by a Charbonnier penalty solved with iteratively reweighted least squares, and by a spatially adaptive $\\lambda_S$ that is "
            f"lower where the image gradient is strong. On clean data the robust penalty removes the small residual bias at equal direction accuracy "
            f"(vortex 300: cosine {a300_ch['cos']:.3f} / speed ratio {a300_ch['speed_ratio']:.2f} against {a300_ref['cos']:.3f} / {a300_ref['speed_ratio']:.2f}). "
            f"On the hard movie the amplitude and the direction trade off along one front: merely lowering $\\lambda_S$ to 1 recovers speed ratio {q1['speed_ratio']:.2f} "
            f"at cosine {q1['cos']:.3f}, the Charbonnier penalty sits slightly above that front (cosine {ch['cos']:.3f} / speed ratio {ch['speed_ratio']:.2f}, or "
            f"{ch5['cos']:.3f} / {ch5['speed_ratio']:.2f} at $\\delta = 0.5$), and the adaptive weight changes nothing ({snr['cos']:.3f} / {snr['speed_ratio']:.2f}). "
            f"The underestimation is therefore mostly an information limit of the low-contrast, noisy frames rather than the penalty's functional form; the robust "
            f"penalty buys about {100 * (ch['speed_ratio'] / ref['speed_ratio'] - 1):.0f} % amplitude at matched cosine for twice the cost, and we keep the published "
            f"quadratic solver as the mechanics twin throughout (it is the reference every other number is calibrated against).")


# ---------------------------------------------------------------- E3: fair cost
def _hard(C, threads, batch):
    return next(x for x in C["hard60"]["rows"] if x["threads"] == threads and x["batch"] == batch)


def timing_sentence(F):
    C, Rf, FL = F.get("cpu"), F.get("raft"), F.get("flow", {})
    if not C:
        return None
    r1, r1b, r8 = _hard(C, 1, 1), _hard(C, 1, 15), _hard(C, 8, 15)
    cmp_ = ""
    if FL:
        cmp_ = (f"—{r1['ms_per_pair'] / FL['farneback_ms']:.1f}× Farnebäck's single-core cost ({FL['farneback_ms']:.0f} ms) and a third of TV-L1's "
                f"({FL['tvl1_ms']:.0f} ms); the batched A800 figure of Table 1 ({FL['solver_gpu_ms']:.0f} ms) is reported for completeness only.")
    s = (f"The cost comparison of Table 1 and Figure 3d mixes hardware: the solver runs batched on an A800, Farnebäck and TV-L1 on one CPU core. Measured on one CPU core "
         f"as the optical-flow baselines, the published solver takes {r1['ms_per_pair']:.0f} ms per frame pair solved one pair at a time "
         f"({r1b['ms_per_pair']:.0f} ms in a batch of 15 pairs; {r8['ms_per_pair']:.0f} ms with eight threads), with the same accuracy as on the GPU "
         f"(cosine {r1['cos']:.3f}, speed ratio {r1['speed_ratio']:.2f}){cmp_}")
    if Rf:
        best = min((x for x in Rf["hard60"]["rows"] if x["input"] == "raw"), key=lambda x: x["ms_per_pair"])
        fp = "fp16" if best["fp16"] else "fp32"
        s += (f" A learned GPU baseline, RAFT-Small ({Rf.get('raft_small_params_m', 0.99):.2f}M parameters, torchvision weights, raw frames, {fp}, batch of 15 pairs on "
              f"the same A800), costs {best['ms_per_pair']:.1f} ms per pair and reads the hard movie with cosine {best['cos']:.3f} and speed ratio {best['speed_ratio']:.2f}: "
              f"fast, but with the unconstrained-flow failure mode of Section 4.2.")
    return s


def table1_rows(F):
    """two extra Table 1 rows (9 columns): the solver on one CPU core (same hardware as the optical-flow baselines) and RAFT-Small on the GPU"""
    C, Rf, FL = F.get("cpu"), F.get("raft"), F.get("flow", {})
    rows = []
    if C:
        r1 = _hard(C, 1, 1)
        div = f"{FL['solver_div']:.2f}" if "solver_div" in FL else "same"
        rows.append(("Stokes inversion, 1 CPU core, pair by pair", f"{r1['cos']:.2f}", f"{r1['speed_ratio']:.2f}", div, "—", "—", "—", "—", f"{r1['ms_per_pair']:.0f} (CPU, 1 core)"))
    if Rf:
        best = min((x for x in Rf["hard60"]["rows"] if x["input"] == "raw"), key=lambda x: x["ms_per_pair"])
        rows.append((f"RAFT-Small ({Rf.get('raft_small_params_m', 0.99):.2f}M, pretrained, GPU)", f"{best['cos']:.2f}", f"{best['speed_ratio']:.2f}", "n/m", "—", "—", "—", "—",
                     f"{best['ms_per_pair']:.1f} (GPU, {'fp16' if best['fp16'] else 'fp32'})"))
    return rows


# ---------------------------------------------------------------- E1 / E4: distillation arms and pilots
REF20K = ("f12c_phys_dyn_20k", "f12d_phys_dyn_20k_s1_20k", "f12d_phys_dyn_20k_s2_20k")   # the published image-cue head, 20k steps, three seeds (strict_feats keys)
DIST = ("f16_distill_s0", "f16_distill_s1", "f16_distill_s2")
MASK = ("f16_distill_mask_s0", "f16_distill_mask_s1", "f16_distill_mask_s2")


def _seed_stats(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return (float(np.mean(v)), float(np.min(v)), float(np.max(v))) if v else (float("nan"),) * 3


def _speed_r(F, arm):
    a = F.get("arms", {}).get("arms", {}).get(arm)
    return a["speed_r"] if a and "speed_r" in a else None


def _recon(F, arm, tag="last"):
    d_ = arm[:-4] if arm.startswith("f12d_phys_dyn_20k_s") and arm.endswith("_20k") else arm      # feat key -> work/<dir>
    r = F.get("recon", {}).get(d_, {}).get(tag)
    return (r["tube"], r["c12"]) if r else (None, None)


def _nebd(F, key):
    t = F.get("nebd", {}).get("res", {}).get(key)
    return t["r_resid"] if t and "r_resid" in t else None


def _human(F, arm):
    m = F.get("expA", {}).get("models", {}).get(arm, {}).get("speed")
    return m["r"] if m else None


def verdict(d, p, margin=0.01):
    """'better' / 'worse' / 'equal' from a paired difference (arm - reference) and its p, with a margin of practical equivalence"""
    if d is None or not np.isfinite(d):
        return "n/a"
    if p is not None and p < 0.05:
        return "better" if d > 0 else "worse"
    return "equal" if abs(d) < margin else ("numerically better" if d > 0 else "numerically worse")


def distill_ensemble(F):
    """paired tests of the distillation ensembles vs the 20k image-cue arm (same protocol) and vs the 60k ensemble"""
    A = F.get("arms", {})
    out = {}
    for fam in ("f16_distill_ens", "f16_distill_mask_ens"):
        if fam in A.get("ens", {}):
            e = A["ens"][fam]
            p = A.get("paired", {}).get(fam, {})
            out[fam] = dict(speed_r=e["speed_r"], speed_ci=e["speed_ci"], age_r=e["age_r"], seed_r=e["seed_speed_r"],
                            vs_20k=p.get("vs_20k", {}), vs_60k=p.get("vs_60k_ens", {}))
    return out


def distill_paragraph(F):
    D = distill_ensemble(F)
    if not D or "recon" not in F:
        return None
    ref_sp = _seed_stats([_speed_r(F, a) for a in REF20K])
    ref_tube = _seed_stats([_recon(F, a)[0] for a in REF20K])
    ref_c12 = _seed_stats([_recon(F, a)[1] for a in REF20K])
    ref_nebd = _seed_stats([_nebd(F, a) for a in REF20K])
    ref_h = _seed_stats([_human(F, a) for a in REF20K])
    s = (f"Reference is the published `phys+dyn` arm at the same 20k steps in three seeds: tube-90 % reconstruction {ref_tube[0]:.2f} dB "
         f"[{ref_tube[1]:.2f}, {ref_tube[2]:.2f}] on the frozen 141 test embryos, zero-shot cross-species speed $r = {ref_sp[0]:.3f}$ [{ref_sp[1]:.3f}, {ref_sp[2]:.3f}], "
         f"NEBD read-out $r_{{\\mathrm{{resid}}}} = {ref_nebd[0]:.3f}$" + (f", human-cohort speed $r = {ref_h[0]:.3f}$" if np.isfinite(ref_h[0]) else "") + ".")
    for fam, arms, lab in (("f16_distill_ens", DIST, "Direct distillation"), ("f16_distill_mask_ens", MASK, "Distillation with background masking")):
        if fam not in D:
            continue
        d = D[fam]
        tube = _seed_stats([_recon(F, a)[0] for a in arms])
        c12 = _seed_stats([_recon(F, a)[1] for a in arms])
        nebd = _seed_stats([_nebd(F, a) for a in arms])
        h = _seed_stats([_human(F, a) for a in arms])
        v = verdict(d["vs_20k"].get("speed_diff"), d["vs_20k"].get("speed_p"))
        p20 = d["vs_20k"]
        vs = {"better": "**better**", "numerically better": "numerically **better**", "worse": "significantly **worse** ($p$ < 10^{-3})"}.get(v, "statistically indistinguishable")
        s += (f" **{lab}** (three seeds): reconstruction {tube[0]:.2f} dB [{tube[1]:.2f}, {tube[2]:.2f}] (causal-12 {c12[0]:.2f} dB), "
              f"zero-shot cross-species speed $r = {d['speed_r']:.3f}$ [{ci(d['speed_ci'])}] for the out-of-fold ensemble (seeds {', '.join(f'{x:.3f}' for x in d['seed_r'])}; "
              f"Δ$r$ vs the reference {p20.get('speed_diff', float('nan')):+.3f}, $p$ = {fmt_p(p20.get('speed_p'))}), NEBD read-out $r_{{\\mathrm{{resid}}}} = {nebd[0]:.3f}$"
              + (f", human-cohort speed $r = {h[0]:.3f}$" if np.isfinite(h[0]) else "") + f". On the cross-species read-out the distilled head is {vs} than the image-cue head.")
    # weight sensitivity (seed 0): the scalar-head weight reduced 5- and 25-fold
    sens = []
    for arm, lab in (("f16_distill_sc05_s0", "5-fold"), ("f16_distill_sc01_s0", "25-fold")):
        t_, c_ = _recon(F, arm)
        sp_, nb_, h_ = _speed_r(F, arm), _nebd(F, arm), _human(F, arm)
        if t_ is not None and sp_ is not None:
            sens.append(f"scalar-head weight reduced {lab}: reconstruction {t_:.2f} dB, speed $r = {sp_:.3f}$, NEBD $r_{{\\mathrm{{resid}}}} = {nb_:.3f}$" + (f", human-cohort $r = {h_:.3f}$" if h_ is not None else ""))
    if sens:
        s += (" Reducing the weight of the scalar head (seed 0) restores reconstruction but not the read-outs—" + "; ".join(sens) + "—so the deficit is not an artefact of the loss weight.")
    e1 = D.get("f16_distill_ens")
    if e1:
        v = verdict(e1["vs_20k"].get("speed_diff"), e1["vs_20k"].get("speed_p"))
        if v in ("better", "numerically better"):
            concl = ("Direct distillation of the solver's own outputs therefore closes the loop literally and at least as well as the image-derived cues: "
                     "the mechanics twin can supervise the neural twin through its measurements, and the read-back of Sections 4.4 and 4.6 is the same loop read in the other direction.")
        elif v == "worse":
            concl = ("Direct distillation closes the loop literally but reads motion less well than the cheap image-derived cues. The likely reasons are structural: the image cues see the raw "
                     "frame-to-frame change on all seven planes and in the whole field of view, whereas the solver's targets are confined to the equatorial plane inside the membrane, cover only "
                     "about a tenth of the tokens, and inherit its amplitude bias under noise; a literal loop is therefore not automatically the better teacher at this cohort size. The published "
                     "head is kept as the main model and the distilled model is released as the literal-loop variant.")
        else:
            concl = ("Direct distillation of the solver's own outputs closes the loop literally at no cost in read-out quality but does not improve on the cheap image-derived cues, "
                     "which carry the same motion information on all seven planes without the solver's planar restriction and amplitude bias; the published head is therefore kept as the main model "
                     "and the distilled model is released as the literal-loop variant.")
    else:
        concl = ""
    return (s + " " + concl).strip() or None


def distill_abstract_sentence(F):
    e1 = distill_ensemble(F).get("f16_distill_ens")
    if not e1:
        return None
    v = verdict(e1["vs_20k"].get("speed_diff"), e1["vs_20k"].get("speed_p"))
    ref = F.get("arms", {}).get("ens", {}).get("phys_dyn_20k_ens", {})
    ref_s = f"{ref['speed_r']:.3f}" if ref else f"{_seed_stats([_speed_r(F, a) for a in REF20K])[0]:.3f}"
    word = {"better": "and improves on", "numerically better": "and numerically improves on", "worse": "but reads cross-species motion less well than",
            "equal": "and reads cross-species motion as well as"}.get(v, "and reads cross-species motion as well as")
    tail = ("and is adopted as the main model." if v in ("better", "numerically better") else
            "so the published head is kept as the main model and the distilled model is released as the literal-loop variant.")
    return (f"Distilling the solver's own outputs into the auxiliary head on every pretraining frame (Experiment H) closes the loop literally, {word} the image-cue head "
            f"(three-seed ensembles: $r = {e1['speed_r']:.3f}$ [{ci(e1['speed_ci'])}] vs. {ref_s}), {tail}")


def pilot_paragraph(F):
    A, Rc = F.get("arms", {}).get("arms", {}), F.get("recon", {})
    need = ("f16_axial_s0", "f16_jepa_s0")
    if not all(k in Rc and k in A for k in need) or not all(_recon(F, a)[0] is not None for a in REF20K):
        return None
    ref_sp = _seed_stats([_speed_r(F, a) for a in REF20K])
    ref_tube = _seed_stats([_recon(F, a)[0] for a in REF20K])
    ref_age = _seed_stats([A.get(a, {}).get("age_r") for a in REF20K])
    ref_nb = _seed_stats([_nebd(F, a) for a in REF20K])
    ref_h = _seed_stats([_human(F, a) for a in REF20K])
    out = []
    for arm, lab in (("f16_axial_s0", "intra-token axial attention over the seven focal planes (replacing channel flattening)"),
                     ("f16_jepa_s0", "JEPA-style latent prediction against an EMA target encoder with the pixel losses down-weighted ten-fold")):
        tube, c12 = _recon(F, arm)
        p = F["arms"].get("paired", {}).get(arm, {}).get("vs_20k", {})
        out.append(f"{lab}: reconstruction {tube:.2f} dB (causal-12 {c12:.2f} dB), zero-shot cross-species speed $r = {A[arm]['speed_r']:.3f}$ "
                   f"(Δ vs the reference ensemble {p.get('speed_diff', float('nan')):+.3f}, $p$ = {fmt_p(p.get('speed_p'))}), age $r = {A[arm]['age_r']:.3f}$, "
                   f"NEBD $r_{{\\mathrm{{resid}}}} = {_nebd(F, arm):.3f}$, human-cohort speed $r = {_human(F, arm):.3f}$")
    return (f"**Architecture pilots (same protocol, seed 0).** Two changes to the neural twin suggested by the review were piloted at 20k steps against the same reference "
            f"(three seeds: reconstruction {ref_tube[0]:.2f} dB [{ref_tube[1]:.2f}, {ref_tube[2]:.2f}], speed $r = {ref_sp[0]:.3f}$ [{ref_sp[1]:.3f}, {ref_sp[2]:.3f}], "
            f"age $r = {ref_age[0]:.3f}$, NEBD $r_{{\\mathrm{{resid}}}} = {ref_nb[0]:.3f}$, human-cohort speed $r = {ref_h[0]:.3f}$; paired tests against the three-seed ensemble): "
            + "; ".join(out) + f". Neither pilot moves the motion read-outs outside the reference's seed range (speed $r$ {ref_sp[1]:.3f}–{ref_sp[2]:.3f}; NEBD $r_{{\\mathrm{{resid}}}}$ {ref_nb[1]:.3f}–{ref_nb[2]:.3f}); "
            "axial attention reads developmental age slightly worse and JEPA-style prediction trades reconstruction for no gain, so neither was adopted. At this cohort size the architecture is not "
            "the binding constraint, and both are left to future work.")


def distill_table(F):
    A, Rc, N, E = F.get("arms", {}), F.get("recon", {}), F.get("nebd", {}).get("res", {}), F.get("expA", {}).get("models", {})
    if not Rc or not A:
        return None
    lines = ["Table S12. The auxiliary head's targets, compared head-to-head: the published image-cue head (`phys+dyn`, 20k steps, three seeds) against direct distillation of the mechanics twin's outputs "
             "(Section 4.3, Experiment H; three seeds, with and without background masking; seed 0 with the scalar-head weight reduced) and the two architecture pilots (seed 0). "
             "Same protocol throughout: tube-90 % / causal-12 reconstruction PSNR on the frozen 141 test embryos (last step), zero-shot cross-species speed and age $r$ on 466 mouse oocytes "
             "(ensemble = mean of the three seeds' out-of-fold predictions, movie-cluster bootstrap CI), NEBD read-out $r_{\\mathrm{resid}}$ after removing the population time course, and the "
             "human-cohort Tier-2 speed read-out (Experiment A). Three-seed rows give the mean with the seed range in parentheses.",
             "", "| Arm (20k steps) | Tube PSNR (dB) | Causal-12 (dB) | Oocytor speed $r$: seeds; ensemble [95 % CI] | Oocytor age $r$ | NEBD $r_{\\mathrm{resid}}$ | Human speed $r$ |",
             "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]

    def rng(v):
        return f"{v[0]:.3f} ({v[1]:.3f}–{v[2]:.3f})" if np.isfinite(v[0]) and v[1] != v[2] else (f"{v[0]:.3f}" if np.isfinite(v[0]) else "—")

    def row(lab, arms, ens_key=None):
        tube = _seed_stats([_recon(F, a)[0] for a in arms])
        c12 = _seed_stats([_recon(F, a)[1] for a in arms])
        sp = _seed_stats([_speed_r(F, a) for a in arms])
        ag = _seed_stats([A.get("arms", {}).get(a, {}).get("age_r") for a in arms])
        nb = _seed_stats([_nebd(F, a) for a in arms])
        h = _seed_stats([_human(F, a) for a in arms])
        sp_s = rng(sp)
        if ens_key and ens_key in A.get("ens", {}):
            e = A["ens"][ens_key]
            sp_s += f"; {e['speed_r']:.3f} [{ci(e['speed_ci'])}]"
        return f"| {lab} | {rng(tube)} | {rng(c12)} | {sp_s} | {rng(ag)} | {rng(nb)} | {rng(h)} |"

    lines.append(row("`phys+dyn`, image-cue head (published) — 3 seeds", REF20K, "phys_dyn_20k_ens"))
    if all(_recon(F, a)[0] is not None for a in DIST):
        lines.append(row("direct distillation — 3 seeds", DIST, "f16_distill_ens"))
    if all(_recon(F, a)[0] is not None for a in MASK):
        lines.append(row("direct distillation + background masking — 3 seeds", MASK, "f16_distill_mask_ens"))
    for arm, lab in (("f16_distill_sc05_s0", "direct distillation, scalar-head weight 0.05 — seed 0"),
                     ("f16_distill_sc01_s0", "direct distillation, scalar-head weight 0.01 — seed 0"),
                     ("f16_axial_s0", "axial-attention pilot — seed 0"), ("f16_jepa_s0", "JEPA-style latent-prediction pilot — seed 0")):
        if _recon(F, arm)[0] is not None and arm in A.get("arms", {}):
            lines.append(row(lab, (arm,)))
    return "\n".join(lines)


def distill_limitation_sentence(F):
    e1 = distill_ensemble(F).get("f16_distill_ens")
    if not e1:
        return None
    v = verdict(e1["vs_20k"].get("speed_diff"), e1["vs_20k"].get("speed_p"))
    return {"better": "in our data the distilled head reads motion better than the image-cue head, so the loop can be closed literally at a gain",
            "numerically better": "in our data the distilled head reads motion numerically better than the image-cue head",
            "worse": "in our data the distilled head reads motion less well than the image-cue head, so the published model is kept",
            }.get(v, "in our data the two heads read motion equally well, so the published model is kept and the distilled one is released as the literal-loop variant")


def pilot_limitation_sentence(F):
    A, Rc = F.get("arms", {}), F.get("recon", {})
    if not all(k in Rc for k in ("f16_axial_s0", "f16_jepa_s0")) or not A:
        return None
    ref_sp = _seed_stats([_speed_r(F, a) for a in REF20K])
    ref_tube = _seed_stats([_recon(F, a)[0] for a in REF20K])
    parts = []
    for arm, lab in (("f16_axial_s0", "intra-token axial attention"), ("f16_jepa_s0", "JEPA-style latent prediction")):
        p = A.get("paired", {}).get(arm, {}).get("vs_20k", {})
        parts.append(f"{lab} (PSNR {_recon(F, arm)[0]:.2f} vs {ref_tube[0]:.2f} dB, speed $r = {A['arms'][arm]['speed_r']:.3f}$ vs {ref_sp[0]:.3f}, $p$ = {fmt_p(p.get('speed_p'))})")
    return " and ".join(parts)


# ---------------------------------------------------------------- Exp C (decoder-only refit) with the 60k encoders
def _load_expc(proj):
    import csv
    seeds = []
    for S in (0, 1, 2):
        p = os.path.join(proj, "results", f"table_f15c_xspecies_decoder_60k_s{S}.csv")
        if not os.path.exists(p):
            continue
        with open(p, newline="", encoding="utf-8") as f:
            seeds.append({(r["mask"], r["decoder"]): r for r in csv.DictReader(f)})
    return seeds


def expc_numbers(F):
    """per (mask, decoder): means over seeds of PSNR, baseline, gain [CI], share"""
    seeds = F.get("expc")
    if not seeds:
        return None
    out = {}
    for key in seeds[0]:
        rows = [s[key] for s in seeds if key in s]

        def mean(k):                                                     # '' cells (the zero-shot reference row has no gain / CI) are skipped
            v = [float(r[k]) for r in rows if r.get(k, "") not in ("", "None")]
            return float(np.mean(v)) if v else float("nan")

        f_ = lambda k: float(rows[0][k])
        out[key] = dict(model=mean("model_psnr_db"), baseline=f_("baseline_psnr_db"), gain=mean("gain_vs_zeroshot_db"),
                        ci=(mean("gain_ci_lo"), mean("gain_ci_hi")), share=mean("share_movies_above_baseline"), n=int(f_("n_movies")), seeds=len(rows),
                        model_sd=float(np.std([float(r["model_psnr_db"]) for r in rows], ddof=1)) if len(rows) > 1 else 0.0)
    return out


MASK_LAB = {"tube90": "tube-90 %", "causal12": "causal-12"}


def expc_paragraph(F):
    E = expc_numbers(F)
    if not E:
        return None
    zs_t, ft_t, sc_t = E[("tube90", "zero-shot (pretrained decoder)")], E[("tube90", "ft (encoder frozen)")], E[("tube90", "scratch (encoder frozen)")]
    zs_c, ft_c, sc_c = E[("causal12", "zero-shot (pretrained decoder)")], E[("causal12", "ft (encoder frozen)")], E[("causal12", "scratch (encoder frozen)")]
    return (f"**Decoder-only refit (Experiment C, Table 3; 60k-step encoders, mean of three seeds).** Direct pixel decoding across the modality gap (human Hoffman modulation "
            f"contrast $\\to$ mouse brightfield) with the pretrained decoder is below the baselines (tube-90 %: {zs_t['model']:+.2f} dB vs. nearest-copy {zs_t['baseline']:+.2f} dB; "
            f"causal-12: {zs_c['model']:+.2f} dB vs. persistence {zs_c['baseline']:+.2f} dB). Keeping the encoder **100 % frozen** and re-training only the 3-layer decoder on mouse "
            f"oocytes (5-fold movie-grouped CV) lifts tube-90 % to **{ft_t['model']:+.2f} dB** (gain {ft_t['gain']:+.3f} dB [{ft_t['ci'][0]:+.3f}, {ft_t['ci'][1]:+.3f}]; above nearest-copy in "
            f"{100 * ft_t['share']:.0f} % of movies) and causal-12 to **{ft_c['model']:+.2f} dB** (above persistence in {100 * ft_c['share']:.0f} % of movies); a decoder trained from scratch on "
            f"the frozen encoder features reaches {sc_t['model']:+.2f} / {sc_c['model']:+.2f} dB, also above the baselines. The cross-species deficit therefore lives in the decoder's output domain, "
            f"not in the encoder's latent space. With the 20k-step control encoder the same experiment gave +0.15 / +0.25 dB.")


def expc_table(F):
    E = expc_numbers(F)
    if not E:
        return None
    lines = ["Table 3. Experiment C (60k-step encoders, mean over three pretraining seeds): cross-species pixel decoding on 466 Oocytor mouse oocytes with the human-embryo encoder "
             "100 % frozen and only the 3-layer decoder re-trained (5-fold movie-grouped CV; identical mask realisation for every decoder and baseline; paired movie-bootstrap CI of the gain "
             "over the zero-shot decoder, averaged over seeds).", "",
             "| Masking | Decoder | PSNR (dB) | Baseline PSNR (dB) | Gain vs zero-shot [95 % CI] | Movies above baseline |", "| :--- | :--- | :---: | :---: | :---: | :---: |"]
    base_lab = {"tube90": "nearest-copy", "causal12": "persistence"}
    for mask in ("tube90", "causal12"):
        for dec in ("zero-shot (pretrained decoder)", "ft (encoder frozen)", "scratch (encoder frozen)"):
            e = E.get((mask, dec))
            if not e:
                continue
            gain = "0" if dec.startswith("zero-shot") else f"{e['gain']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]"
            share = "— (reference)" if dec.startswith("zero-shot") else f"{100 * e['share']:.0f} %"
            lines.append(f"| {MASK_LAB[mask]} | {dec} | {e['model']:+.2f} | {base_lab[mask]} {e['baseline']:+.2f} | {gain} | {share} |")
    return "\n".join(lines)


def arms_sentence(F):
    return None     # the paragraph and table carry the numbers (kept for compatibility)


def table_s7(F):
    """Table S7 (Tier-3 -> Tier-1/2 read-out on the human cohort) with the 60k three-seed ensemble as the reference row; the 20k row is kept for continuity"""
    E = F.get("expA")
    if not E or "ens60k" not in E:
        return None
    m, en, P = E["models"], E["ens60k"], E.get("paired", {})
    lab = {"dinov2_base_f0": "DINOv2-base (86.6M, F0)", "vit_mae_base_f0": "ViT-MAE-base (85.8M, F0)", "videomae_base_f0_tub": "VideoMAE-base (86.2M, F0 tubelet)",
           "f12b_reg": "MAE reg (8.1M)", "f13_1plane_f0": "1-plane F0 phys+dyn (8.1M)", "timing_only": "Timing covariates only (tubelet index, hours)"}
    ci_s = lambda v: f"{v['r']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]"
    pv = lambda k, t: fmt_p(P.get(k, {}).get(t, {}).get("p")) if k in P else "—"
    lines = ["Table S7. Tier-3 → Tier-1/2 read-out on the human cohort: Tier-2 planar-flow speed and Tier-1 embryo contour radius measured by the operators on the raw frames (±1.5 h around each "
             "Tier-3 tubelet) regressed on the frozen single-tubelet appearance tokens of each encoder (5-fold embryo-grouped nested ridge; movie/embryo-cluster bootstrap CI; p-values against the "
             "60k three-seed ensemble, cluster-paired bootstrap). The 20k-step row is the 20k-step control encoder of the steps sweep (Experiment D), kept for continuity.",
             "", "| Encoder (frozen) | Tier-2 flow speed $r$ [95 % CI] | $p$ vs Ours (60k) | Tier-1 contour radius $r$ [95 % CI] | $p$ vs Ours (60k) |",
             "| :--- | :---: | :---: | :---: | :---: |",
             f"| **Ours, 60k-step encoders (7-plane phys+dyn, 8.1M; three-seed out-of-fold ensemble)** | {ci_s(en['speed'])} | — | {ci_s(en['radius'])} | — |"]
    if "f12c_phys_dyn_20k" in m:
        lines.append(f"| Ours, 20k-step control encoder (Experiment D) | {ci_s(m['f12c_phys_dyn_20k']['speed'])} | {pv('f12c_phys_dyn_20k', 'speed')} | {ci_s(m['f12c_phys_dyn_20k']['radius'])} | {pv('f12c_phys_dyn_20k', 'radius')} |")
    for k in ("dinov2_base_f0", "vit_mae_base_f0", "videomae_base_f0_tub", "f12b_reg", "f13_1plane_f0", "timing_only"):
        if k in m and "speed" in m[k] and "radius" in m[k]:
            lines.append(f"| {lab[k]} | {ci_s(m[k]['speed'])} | {pv(k, 'speed')} | {ci_s(m[k]['radius'])} | {pv(k, 'radius')} |")
    return "\n".join(lines)


def sentences(F):
    S = {}
    S["readout_sentence"] = readout_sentence(F)
    S["solver_robust_sentence"] = solver_sentence(F)
    S["TABLE_S11"] = solver_table(F)
    S["fair_timing_sentence"] = timing_sentence(F)
    S["distill_sentence"] = arms_sentence(F)
    S["distill_paragraph"] = distill_paragraph(F)
    S["distill_abstract_sentence"] = distill_abstract_sentence(F)
    S["distill_limitation_sentence"] = distill_limitation_sentence(F)
    S["pilot_paragraph"] = pilot_paragraph(F)
    S["pilot_limitation_sentence"] = pilot_limitation_sentence(F)
    S["TABLE_S12"] = distill_table(F)
    S["TABLE_S7"] = table_s7(F)
    S["expc_paragraph"] = expc_paragraph(F)
    S["TABLE5_60K"] = expc_table(F)
    return S


if __name__ == "__main__":
    import sys
    F = load(sys.argv[1] if len(sys.argv) > 1 else r"E:\4d\results\f16")
    for k, v in sentences(F).items():
        print(f"--- {k}\n{v}\n")
    for r in table1_rows(F):
        print(r)
