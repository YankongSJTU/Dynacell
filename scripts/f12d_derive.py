#!/usr/bin/env python
"""f12d_derive.py -- v3 derived nodes for the manuscript pipeline (fill_manuscript / step_f15_tables / step_f15_figs).

The paper's "Ours" is the 60k-step phys+dyn model in three seeds (f12d_phys_dyn_60k_s{0,1,2}_60k).  This module injects
into the unified_results.json dictionary (loaded from RES15) the nodes the v3 templates/tables/figures use, so that
every number is still the JSON number and nothing is typed by hand:
  arms.ours60k      per-horizon tB MAE / AUC and age / Oocytor read-outs: mean ± sd over the three seeds (ci = envelope)
  arms.ens60k       three-seed ensemble (mean of the out-of-fold scores): tb / auc with bootstrap CIs (vs_baselines.json)
  paired.ours60k    ensemble vs every external baseline / morphokinetics / the paper-v2 20k model at 36 and 48 h
                    (tb_diff = ours60k - baseline, auc_diff = ours60k - baseline; negative tb_diff / positive auc_diff = ours better)
  fewshot.ours60k, staging.ours60k, seeds.ours60k (seed 0), km_dca60, steps (pretraining-steps scaling read-out)
Usage:  import f12d_derive; R = f12d_derive.load(RES15)      (RES15 also holds vs_baselines.json / steps_eval.json)
"""
import json
import os

import numpy as np

SEEDS60 = ["f12d_phys_dyn_60k_s0_60k", "f12d_phys_dyn_60k_s1_60k", "f12d_phys_dyn_60k_s2_60k"]
PAPER20K = "f12c_phys_dyn_20k"
HORIZONS = [24, 36, 48, 60, 72]


def _ms(vals):
    v = [float(x) for x in vals if x is not None and np.isfinite(x)]
    return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"), float("nan"))


def derive(R, VS=None, STEPS=None):
    A, P, FS, ST = R["arms"], R["paired"], R["fewshot"], R["staging"]
    ks = [k for k in SEEDS60 if k in A]
    if len(ks) < 2:
        return R
    o = {"label": "Ours: 7-plane phys+dyn (8.1M, 60k, 3 seeds)", "kind": "int", "seeds": ks, "tb": {}, "auc": {}}
    for H in HORIZONS:
        h = str(H)
        m, s = _ms([A[k]["tb"][h]["mae"] for k in ks])
        o["tb"][h] = dict(mae=m, sd=s, ci=[min(A[k]["tb"][h]["ci"][0] for k in ks), max(A[k]["tb"][h]["ci"][1] for k in ks)])
        m, s = _ms([A[k]["auc"][h]["auc"] for k in ks])
        o["auc"][h] = dict(auc=m, sd=s, ci=[min(A[k]["auc"][h]["ci"][0] for k in ks), max(A[k]["auc"][h]["ci"][1] for k in ks)])
    m, s = _ms([A[k]["age"]["mae"] for k in ks if A[k].get("age")])
    o["age"] = dict(mae=m, sd=s, ci=[min(A[k]["age"]["ci"][0] for k in ks), max(A[k]["age"]["ci"][1] for k in ks)])
    o["ooc"] = {}
    for f in ("speed_r", "age_r", "r_r", "dr_r"):
        m, s = _ms([A[k]["ooc"].get(f) for k in ks if A[k].get("ooc")])
        o["ooc"][f] = m
        o["ooc"][f + "_sd"] = s
    for f in ("speed_r_ci", "age_r_ci", "r_r_ci"):
        if all(A[k].get("ooc") and f in A[k]["ooc"] for k in ks):
            o["ooc"][f] = [min(A[k]["ooc"][f][0] for k in ks), max(A[k]["ooc"][f][1] for k in ks)]
    for f in ("age_mae",):
        o["ooc"][f] = _ms([A[k]["ooc"].get(f) for k in ks if A[k].get("ooc")])[0]
    for f in ("te", "icm"):
        m, s = _ms([A[k].get(f) for k in ks])
        o[f] = m
        o[f + "_sd"] = s
    A["ours60k"] = o
    # ensemble + paired tests: diff = ours60k - reference (negative tb_diff / positive auc_diff = ours better)
    pt = {}
    if VS and "res" in VS:
        e = VS["res"].get("ens60k")
        if e:
            A["ens60k"] = {"label": "Ours 60k three-seed ensemble", "kind": "int", "tb": {}, "auc": {}}
            for H in HORIZONS:
                h = str(H)
                if h in e:
                    A["ens60k"]["tb"][h] = dict(mae=float(e[h]["tb"]), ci=[float(e[h]["tb_ci"][0]), float(e[h]["tb_ci"][1])])
                    A["ens60k"]["auc"][h] = dict(auc=float(e[h]["auc"]), ci=[float(e[h]["auc_ci"][0]), float(e[h]["auc_ci"][1])])
        for t in VS.get("tests", []):          # vs_baselines.json (dtB / dAUC = candidate - reference)
            if t["cand"] != "ens60k":
                continue
            pt.setdefault(str(t["H"]), {})[t["ref"]] = dict(tb_diff=float(t["dtB"]), tb_p=float(t["p_tb"]), auc_diff=float(t["dAUC"]), auc_p=float(t["p_auc"]),
                                                           auc_ci=[float(t["dAUC_ci_lo"]), float(t["dAUC_ci_hi"])])
    for k, per in P.get("vs60k", {}).items():    # unified eval: every arm vs the ensemble (tb_diff = ens - arm), incl. ooc / age tests
        for h, d in per.items():
            if h in ("ooc", "age"):
                pt.setdefault(h, {})[k] = d
            else:
                pt.setdefault(h, {})[k] = dict(tb_diff=d["tb_diff"], tb_p=d["tb_p"], auc_diff=d["auc_diff"], auc_p=d["auc_p"], auc_ci=d.get("auc_ci"))
    for h, d in R.get("ens60k", {}).items():       # point estimates recomputed inside the unified eval (same construction); CIs from vs_baselines.json
        A.setdefault("ens60k", {"label": "Ours 60k three-seed ensemble", "kind": "int", "tb": {}, "auc": {}})
        old = A["ens60k"]["tb"].get(h, {})
        A["ens60k"]["tb"][h] = dict(mae=float(d["tb"]), ci=old.get("ci", [float("nan"), float("nan")]))
        old = A["ens60k"]["auc"].get(h, {})
        A["ens60k"]["auc"][h] = dict(auc=float(d["auc"]), ci=old.get("ci", [float("nan"), float("nan")]))
    if pt:
        P["ours60k"] = pt
    # few-shot / staging / fold-seed / KM-DCA aliases
    if all(k in FS for k in ks):
        FS["ours60k"] = {}
        for fr in ("10", "25", "50"):
            m, s = _ms([FS[k][fr]["mean"] for k in ks])
            FS["ours60k"][fr] = dict(mean=m, sd=s, std=float(np.mean([FS[k][fr]["std"] for k in ks])))
    if all(k in ST for k in ks):
        ST["ours60k"] = {}
        for pk in ("P-A", "P-B4", "P-B4+t", "P-B8+t"):
            m, s = _ms([ST[k].get(pk, {}).get("macro_f1") for k in ks])
            ST["ours60k"][pk] = dict(macro_f1=m, sd=s)
    if SEEDS60[0] in R.get("seeds", {}):
        R["seeds"]["ours60k"] = dict(R["seeds"][SEEDS60[0]])
    if "km_dca_60k" in R:
        R["km_dca60"] = R["km_dca_60k"]
    if STEPS:
        G = {g["arm"]: g for g in STEPS.get("groups", [])}
        E = STEPS.get("ensemble", {})
        slug = {"8k": "s8k", "20k annealed (3 seeds)": "a20k", "20k snapshot in 60k run": "p20k_60", "40k snapshot in 60k run": "p40k_60",
                "60k annealed (3 seeds)": "a60k", "20k snapshot in 100k run": "p20k_100", "40k snapshot in 100k run": "p40k_100",
                "60k snapshot in 100k run": "p60k_100", "80k snapshot in 100k run": "p80k_100", "100k annealed (3 seeds)": "a100k"}
        eslug = {"annealed 20k (3 seeds)": "e20k", "60k run, 60k annealed": "e60k", "100k run, 100k annealed": "e100k", "60k run, 20k snapshot": "e20k_60",
                 "60k run, 40k snapshot": "e40k_60", "100k run, 20k snapshot": "e20k_100", "100k run, 40k snapshot": "e40k_100",
                 "100k run, 60k snapshot": "e60k_100", "100k run, 80k snapshot": "e80k_100"}
        clean = lambda d: {k: v for k, v in d.items() if k not in ("keys",)}
        R["steps"] = {"groups": G, "g": {slug[k]: v for k, v in G.items() if k in slug},
                      "e": {eslug[k]: clean(v) for k, v in E.items() if k in eslug},
                      "val": {k: {kk: vv for kk, vv in v.items() if kk not in ("step", "tube", "c12")} for k, v in STEPS.get("val_curves", {}).items()},
                      "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("tb_ci", "auc_ci", "ooc_speed_ci")} for k, v in STEPS.get("arms", {}).items()}}
        # within-seed effect of pretraining length: annealed 20k -> annealed 60k (same initialisation and data order)
        AR = R["steps"]["arms"]
        ss = {}
        for S in (0, 1, 2):
            k20, k60 = f"f12d_phys_dyn_20k_s{S}_20k" if S else PAPER20K, f"f12d_phys_dyn_60k_s{S}_60k"
            if k20 in AR and k60 in AR:
                ss[f"s{S}"] = dict(dtB=float(AR[k20]["tb"] - AR[k60]["tb"]), dAUC=float(AR[k60]["auc"] - AR[k20]["auc"]), tb20=AR[k20]["tb"], tb60=AR[k60]["tb"],
                                   auc20=AR[k20]["auc"], auc60=AR[k60]["auc"])
        if ss:
            per = [ss[f"s{S}"] for S in (0, 1, 2) if f"s{S}" in ss]
            ss["min_dtB"], ss["max_dtB"] = min(v["dtB"] for v in per), max(v["dtB"] for v in per)
            ss["min_dAUC"], ss["max_dAUC"] = min(v["dAUC"] for v in per), max(v["dAUC"] for v in per)
        R["steps"]["same_seed"] = ss
    # fold-seed ranges (seed 0 + seeds 1-4) for every arm with a sensitivity analysis
    for k, d in R.get("seeds", {}).items():
        if k in A and "tb" in A[k]:
            tbv = [A[k]["tb"]["48"]["mae"]] + [d[s]["tb"] for s in sorted(d) if s.isdigit()]
            auv = [A[k]["auc"]["48"]["auc"]] + [d[s]["auc"] for s in sorted(d) if s.isdigit()]
            d.update(min_tb=min(tbv), max_tb=max(tbv), min_auc=min(auv), max_auc=max(auv))
    return R


def load(res15, f12d_dir=None):
    R = json.load(open(os.path.join(res15, "unified_results.json"), encoding="utf-8"))
    f12d_dir = f12d_dir or os.path.join(os.path.dirname(res15.rstrip("\\/")), "f12d")
    VS = STEPS = None
    p_vs = os.path.join(f12d_dir, "vs_baselines.json")
    p_st = os.path.join(f12d_dir, "steps_eval.json")
    if os.path.exists(p_vs):
        VS = json.load(open(p_vs, encoding="utf-8"))
    if os.path.exists(p_st):
        STEPS = json.load(open(p_st, encoding="utf-8"))
    return derive(R, VS, STEPS)
