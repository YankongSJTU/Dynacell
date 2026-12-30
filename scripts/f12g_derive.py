#!/usr/bin/env python
"""f12g_derive.py -- paper A numbers from the two F12g "digital twin" experiments (2026-12-24).

load(f12g_dir) reads results/f12g/twin_nebd.json (step_f12g_twin_nebd.py: per-tubelet read-out of the Tier-2 speed on the
Oocytor oocytes from frozen appearance tokens) and results/f12g/flow_baselines.json (step_f12g_flow_baselines.py:
optical flow on the solver's exact inputs + cost) and returns a nested dict merged into R["f12g"] by fill_manuscript.py
-> {{f3:f12g.twin.ours.r_resid_mean}} etc.  sentences(G) returns the data-dependent sentences and the two markdown
tables of paper A ({{twin_motion_sentence}}, {{flow_table}}, {{twin_table}}, ...).  Every number in the text comes from here.
"""
import json
import os

TWIN_METRICS = ("r_all", "r_resid", "r_between", "surge_ratio_pred", "peak_h_pred", "frac_max_first_1p5h_pred", "r_window_0_2h", "r_traj")
ARMS = (("ours_s0", "ours_s0"), ("ours_s1", "ours_s1"), ("ours_s2", "ours_s2"), ("ours_ens", "ours_ens"),
        ("videomae_base", "videomae"), ("dinov2_base", "dinov2"), ("vit_mae_base", "vitmae"), ("pixels", "pixels"), ("clock", "clock"))
REAL_KEYS = ("surge", "coh", "int_ext", "r_with_solver", "mean_speed", "ms_per_pair")
METHODS = (("solver", "solver"), ("farneback", "farneback"), ("tvl1", "tvl1"), ("farneback_raw", "farneback_raw"), ("illk", "illk"))


def _f(v):
    return float(v) if v is not None else None


def load(f12g_dir):
    G = {"twin": {}, "flow": {}}
    p = os.path.join(f12g_dir, "twin_nebd.json")
    if os.path.exists(p):
        T = json.load(open(p, encoding="utf-8"))
        for k, name in ARMS:
            if k in T.get("res", {}):
                G["twin"][name] = {m: _f(T["res"][k].get(m)) for m in TWIN_METRICS if m in T["res"][k]}
        seeds = [G["twin"][f"ours_s{s}"] for s in (0, 1, 2) if f"ours_s{s}" in G["twin"]]

        def agg(m):
            v = [s_[m] for s_ in seeds if m in s_]
            return dict(mean=sum(v) / len(v), min=min(v), max=max(v)) if v else {}
        G["twin"]["ours"] = {f"{m}_{k}": agg(m)[k] for m in ("r_all", "r_resid", "r_between", "surge_ratio_pred", "frac_max_first_1p5h_pred") for k in ("mean", "min", "max")}
        G["twin"]["n_seeds"] = len(seeds)
        tr = T.get("truth", {})
        G["twin"]["truth"] = {k: _f(tr.get(k)) for k in ("surge_ratio", "peak_h", "frac_max_first_1p5h", "M")}
        G["twin"]["n_movies"] = int(T.get("n_movies", 0))
    p = os.path.join(f12g_dir, "flow_baselines.json")
    if os.path.exists(p):
        F = json.load(open(p, encoding="utf-8"))
        G["flow"]["synthetic"] = {case: {m: {k: _f(v) for k, v in d.items()} for m, d in c.items() if isinstance(d, dict)} for case, c in F["synthetic"].items()}
        G["flow"]["real"] = {name: {k: _f(F["real"][m].get(k)) for k in REAL_KEYS} for m, name in METHODS if m in F["real"]}
        G["flow"]["encoder_ms"] = _f(F.get("encoder_ms_per_tubelet"))
        G["flow"]["n_movies"] = int(F.get("n_movies", 0))
        G["flow"]["stride"] = int(F.get("stride", 1))
        G["flow"]["solver_ms"] = _f(F.get("synthetic", {}).get("amp300", {}).get("solver", {}).get("ms_per_pair"))   # the solver's timed batch (23 pairs, GPU)
        R, S = G["flow"]["real"], G["flow"]["real"]["solver"]
        for m in ("farneback", "tvl1", "farneback_raw"):
            if m in R and S.get("mean_speed"):
                R[m]["speed_inflation"] = R[m]["mean_speed"] / S["mean_speed"]
        if G["flow"]["encoder_ms"] and G["flow"]["solver_ms"]:
            G["flow"]["solver_over_encoder"] = G["flow"]["solver_ms"] / G["flow"]["encoder_ms"]
            G["flow"]["tvl1_over_encoder"] = R["tvl1"]["ms_per_pair"] / G["flow"]["encoder_ms"]
            G["flow"]["tvl1_over_solver"] = R["tvl1"]["ms_per_pair"] / G["flow"]["solver_ms"]
    return G


def fmt(v, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f}"


def sgn(v, nd=2):
    return "n/a" if v is None else f"{v:+.{nd}f}"


def sentences(G, extra_rows=None):
    S = {}
    t, fl = G.get("twin", {}), G.get("flow", {})
    if t.get("ours"):
        o, tr, c, px = t["ours"], t["truth"], t.get("clock", {}), t.get("pixels", {})
        v, d, m = t.get("videomae", {}), t.get("dinov2", {}), t.get("vitmae", {})
        S["twin_motion_sentence"] = (
            f"A movie-grouped ridge read-out of the Tier-2 speed from frozen single-tubelet appearance tokens alone predicts the cytoplasmic speed of each of the "
            f"{int(tr.get('M') or 0)} oocytes with a confident solver flow at $r = {fmt(o['r_all_mean'])}$ for our 60k-step model (three seeds; range {fmt(o['r_all_min'])}–{fmt(o['r_all_max'])}), "
            f"and still at $r = {fmt(o['r_resid_mean'])}$ (range {fmt(o['r_resid_min'])}–{fmt(o['r_resid_max'])}) after the population time course is removed at every tubelet—i.e. the "
            f"read-out tracks each oocyte's own motion rather than a clock. A timing-only control (tubelet index and hours) reaches $r = {fmt(c.get('r_all'))}$ before but "
            f"$r = {sgn(c.get('r_resid'))}$ after the same removal, and pooled raw pixels {fmt(px.get('r_all'))} / {fmt(px.get('r_resid'))}; the between-oocyte component of the speed is "
            f"read at $r = {fmt(o['r_between_mean'])}$. Of the 86M external models, the video model VideoMAE reads the same quantity at {fmt(v.get('r_all'))} / {fmt(v.get('r_resid'))}, "
            f"whereas the 2D backbones DINOv2 and ViT-MAE reach {fmt(d.get('r_all'))} / {fmt(d.get('r_resid'))} and {fmt(m.get('r_all'))} / {fmt(m.get('r_resid'))} (Figure 5b; Table 3)."
        )
        S["twin_surge_sentence"] = (
            f"The population trajectory decoded from the tokens reproduces the solver's (trajectory $r = {fmt(t.get('ours_ens', {}).get('r_traj'))}$): speed ratio between 0–1 h "
            f"and 2–4 h of {fmt(o['surge_ratio_pred_mean'])} (range {fmt(o['surge_ratio_pred_min'])}–{fmt(o['surge_ratio_pred_max'])}) against {fmt(tr.get('surge_ratio'))} for the solver, "
            f"the minimum near 5.5 h, and the second peak near 9 h that coincides with polar-body extrusion (Figure 5a), which DINOv2 misses (ratio {fmt(d.get('surge_ratio_pred'))}; "
            f"VideoMAE {fmt(v.get('surge_ratio_pred'))}, ViT-MAE {fmt(m.get('surge_ratio_pred'))}, raw pixels {fmt(px.get('surge_ratio_pred'))}, clock {fmt(c.get('surge_ratio_pred'))}). "
            f"The predicted per-oocyte maximum falls in the first 1.5 h in {100 * o['frac_max_first_1p5h_pred_mean']:.0f} % of oocytes (solver: {100 * tr.get('frac_max_first_1p5h', float('nan')):.0f} %)."
        )
        S["twin_parity_sentence"] = (
            f"We state the comparison with VideoMAE plainly: on this read-out the 8.1M model and the 86M video model are indistinguishable "
            f"($r_{{\\mathrm{{resid}}}}$ {fmt(o['r_resid_mean'])} vs. {fmt(v.get('r_resid'))}); what the biophysical twin adds is the 10-fold smaller encoder, the 7-plane optical input, "
            f"and a latent space that was trained against the mechanics solver's own derivative constraints (Section 3.4), not a higher correlation on this particular endpoint."
        )
        rows = [("Ours, 60k steps (3-seed mean [range])", "8.1M", f"{fmt(o['r_all_mean'])} [{fmt(o['r_all_min'])}, {fmt(o['r_all_max'])}]", f"{fmt(o['r_resid_mean'])} [{fmt(o['r_resid_min'])}, {fmt(o['r_resid_max'])}]",
                 fmt(o["r_between_mean"]), f"{fmt(o['surge_ratio_pred_mean'])} [{fmt(o['surge_ratio_pred_min'])}, {fmt(o['surge_ratio_pred_max'])}]", f"{100 * o['frac_max_first_1p5h_pred_mean']:.0f} %")]
        ens = t.get("ours_ens", {})
        rows.append(("Ours, three-seed ensemble", "8.1M ×3", fmt(ens.get("r_all")), fmt(ens.get("r_resid")), fmt(ens.get("r_between")), fmt(ens.get("surge_ratio_pred")), f"{100 * ens.get('frac_max_first_1p5h_pred', float('nan')):.0f} %"))
        for name, lab in (("videomae", "VideoMAE (86M)"), ("dinov2", "DINOv2 (86M)"), ("vitmae", "ViT-MAE (86M)"), ("pixels", "Raw pixels, 8×8 (no encoder)"), ("clock", "Clock only (tubelet index, hours)")):
            a = t.get(name, {})
            rows.append((lab, "—" if name in ("pixels", "clock") else "86M", fmt(a.get("r_all")), fmt(a.get("r_resid")), fmt(a.get("r_between")), fmt(a.get("surge_ratio_pred")), f"{100 * a.get('frac_max_first_1p5h_pred', float('nan')):.0f} %"))
        rows.append(("*Mechanics twin (Stokes solver)*", "—", "1", "—", "—", fmt(tr.get("surge_ratio")), f"{100 * tr.get('frac_max_first_1p5h', float('nan')):.0f} %"))
        S["twin_table"] = ("Table 2. Does the neural twin read the mechanics twin? Per-tubelet Tier-2 cytoplasmic speed on the Oocytor oocytes regressed on frozen single-tubelet appearance tokens "
                           f"(5-fold movie-grouped ridge, nested $\\lambda$; $n = {int(tr.get('M') or 0)}$ oocytes with a confident solver flow, 24 tubelets each). $r_{{\\mathrm{{all}}}}$: correlation over all tubelets; "
                           "$r_{\\mathrm{resid}}$: after removing the population mean time course at every tubelet (movie-specific motion, not a clock); $r_{\\mathrm{between}}$: correlation of the per-oocyte means; "
                           "surge: population speed 0–1 h over 2–4 h; peak: share of oocytes whose predicted maximum falls in the first 1.5 h after NEBD.\n\n"
                           "| Read-out from | Params | $r_{\\mathrm{all}}$ | $r_{\\mathrm{resid}}$ | $r_{\\mathrm{between}}$ | Surge ratio | Peak in first 1.5 h |\n"
                           "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n" +
                           "\n".join("| " + " | ".join(r) + " |" for r in rows))
    if fl.get("synthetic") and fl.get("real"):
        sy, R = fl["synthetic"], fl["real"]
        h = sy.get("hard60", {})
        clean_min = min(sy[c][m]["cos"] for c in ("amp60", "amp300") if c in sy for m in ("solver", "farneback", "tvl1", "illk") if m in sy[c])
        of_sr = [sy[c][m]["speed_ratio"] for c in ("amp60", "amp300") if c in sy for m in ("farneback", "tvl1", "illk") if m in sy[c]]
        S["flow_hard_sentence"] = (
            f"On the synthetic movie with oocyte-like low contrast and photon noise (`hard60`; Figure 3a), the Stokes-regularised inversion recovers the direction of the known "
            f"divergence-free flow with cosine {fmt(h.get('solver', {}).get('cos'))}, a speed ratio of {fmt(h.get('solver', {}).get('speed_ratio'))} and divergence energy {fmt(h.get('solver', {}).get('div'), 3)}, "
            f"whereas TV-L1 reaches a cosine of {fmt(h.get('tvl1', {}).get('cos'))}, ILLK {fmt(h.get('illk', {}).get('cos'))} and Farnebäck {fmt(h.get('farneback', {}).get('cos'))}, with speed ratios of "
            f"{fmt(h.get('tvl1', {}).get('speed_ratio'))} / {fmt(h.get('illk', {}).get('speed_ratio'))} / {fmt(h.get('farneback', {}).get('speed_ratio'))} and divergence energies near one. "
            f"On the clean movies all four are close in direction (cosine ≥ {fmt(clean_min)}) and differ in speed bias ({fmt(min(of_sr))}–{fmt(max(of_sr))}× the true speed) and in the "
            f"divergence their fields carry; the prior therefore matters exactly where real time-lapse data live."
        )
        S["flow_solver_bias_sentence"] = (
            f"The solver is not unbiased either: on `hard60` it recovers only {fmt(h.get('solver', {}).get('speed_ratio'))} of the true speed, so on real oocytes the true speeds lie between its "
            f"estimates and the optical-flow ones; the decisive differences are the direction error, the divergence and the temporal incoherence of the unconstrained fields."
        )
        S_, fb, tv = R.get("solver", {}), R.get("farneback", {}), R.get("tvl1", {})
        S["flow_real_sentence"] = (
            f"On the {fl['n_movies']} Oocytor movies with a confident solver flow, given exactly the solver's frames, high-pass filtering and membrane interior (Figure 3b–d; Table 1), every "
            f"optical-flow method reproduces the *shape* of the population trajectory—$r = {fmt(tv.get('r_with_solver'))}$ with the solver for TV-L1 and {fmt(fb.get('r_with_solver'))} for Farnebäck—and "
            f"its NEBD surge, but inflates the absolute speed by {fmt(fb.get('speed_inflation'), 1)}× (Farnebäck) and {fmt(tv.get('speed_inflation'), 1)}× (TV-L1) and the surge ratio to "
            f"{fmt(fb.get('surge'))} / {fmt(tv.get('surge'))} against {fmt(S_.get('surge'))} for the solver. Consecutive fields are uncorrelated from one frame pair to the next "
            f"(coherence {sgn(fb.get('coh'))} / {sgn(tv.get('coh'))} versus {sgn(S_.get('coh'))} for the solver), and in the 12-pixel ring outside the membrane—where no cell moves—the optical-flow "
            f"speed is still {100 / fb.get('int_ext', float('nan')):.0f} % / {100 / tv.get('int_ext', float('nan')):.0f} % of its interior value (interior/exterior ratio {fmt(fb.get('int_ext'))} / "
            f"{fmt(tv.get('int_ext'))}; 1 = pure drift). Farnebäck on the raw frames behaves like Farnebäck on the high-pass frames ({fmt(R.get('farneback_raw', {}).get('speed_inflation'), 1)}×, "
            f"coherence {sgn(R.get('farneback_raw', {}).get('coh'))}), so the difference is the constraint, not the preprocessing."
        )
        if fl.get("encoder_ms"):
            S["surrogate_sentence"] = (
                f"The frozen encoder prices one 256-token tubelet at {fmt(fl['encoder_ms'], 2)} ms on the same GPU (batch of 128): the batched Stokes solver costs {fl['solver_over_encoder']:,.0f}× more per frame pair "
                f"({fmt(fl.get('solver_ms'), 1)} ms) and TV-L1 {fl['tvl1_over_encoder']:,.0f}× more ({fmt(tv.get('ms_per_pair'), 0)} ms on one CPU core; Figure 3d). "
                f"On the quantities it reads—cytoplasmic speed and its time course—the neural twin is thus also a fast surrogate for the physical solver."
            )
        rows = [("Stokes inversion (ours)", fmt(h.get("solver", {}).get("cos")), fmt(h.get("solver", {}).get("speed_ratio")), fmt(h.get("solver", {}).get("div"), 2),
                 fmt(S_.get("surge")), sgn(S_.get("coh")), "n/a (confined)", "—", fmt(fl.get("solver_ms"), 1) + " (GPU, batch)")]
        for m, lab in (("farneback", "Farnebäck"), ("tvl1", "TV-L1"), ("illk", "ILLK")):
            a, r = h.get(m, {}), R.get(m, {})
            rows.append((lab, fmt(a.get("cos")), fmt(a.get("speed_ratio")), fmt(a.get("div"), 2), fmt(r.get("surge")) if r else "—", sgn(r.get("coh")) if r else "—",
                         fmt(r.get("int_ext")) if r else "—", fmt(r.get("r_with_solver")) if r else "—", fmt(r.get("ms_per_pair"), 1) + " (CPU, 1 core)" if r else "—"))
        rows.append(("Farnebäck, raw frames", "—", "—", "—", fmt(R.get("farneback_raw", {}).get("surge")), sgn(R.get("farneback_raw", {}).get("coh")),
                     fmt(R.get("farneback_raw", {}).get("int_ext")), fmt(R.get("farneback_raw", {}).get("r_with_solver")), fmt(R.get("farneback_raw", {}).get("ms_per_pair"), 1) + " (CPU, 1 core)"))
        if fl.get("encoder_ms"):
            rows.append(("Frozen encoder (neural twin)", "—", "—", "—", "—", "—", "—", "—", fmt(fl["encoder_ms"], 2) + " (GPU, per tubelet)"))
        for r in extra_rows or []:                                              # 2026-12-28 review (E3): solver on one CPU core, RAFT-Small on the GPU -- same hardware as the baseline it is compared with
            rows.append(tuple(r))
        S["flow_table"] = ("Table 1. Unconstrained optical flow on the solver's exact inputs versus the incompressible-Stokes inversion (Figure 3). Synthetic: cosine with the known divergence-free "
                           "flow, speed ratio to the truth and divergence energy on `hard60` (low contrast + photon noise; amp 60). Real: the Oocytor oocytes with a confident solver flow "
                           f"($n = {fl['n_movies']}$; Farnebäck stride {fl['stride']}, TV-L1 stride 4): surge ratio (population speed 0–1 h over 2–4 h, 0.25 h bins), median temporal coherence of "
                           "consecutive fields, interior/exterior speed ratio (1 = pure drift), correlation of the per-movie mean speed with the solver's, and cost per frame pair.\n\n"
                           "| Method | Cosine (true) | Speed ratio | Divergence energy | Surge ratio | Coherence | Int./ext. speed | $r$ with solver | ms per frame pair |\n"
                           "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n" +
                           "\n".join("| " + " | ".join(r) + " |" for r in rows))
    return S
