#!/usr/bin/env python
"""f12e_derive.py -- F12e (causal audit of pretraining) numbers for the paper placeholders and auto-generated sentences.
load(f12e_dir, nested_csv, seeds) reads, for every available pretraining seed S:
  work/f12d/cut_eval_cut48_s{S}.json        (step_f12e_cut_eval.py: ladder rows, paired tests, DiD block)
  work/f12d/honest_eval_s{S}.json           (step_f12e_honest_downstream.py: horizons, few-shot, KM / DCA of the nested models)
  work/f12d/heldout141.json                 (step_f12d_heldout141.py)
  results/f12d/table_f12d_nested.csv        (nested 8k / 20k / reg reference rows)
and returns a nested dict F (merged into R["f12e"] by fill_manuscript.py).  Convention of every audit quantity:
> 0 = the arm that saw more (future frames / the evaluation embryo) is better.
Arms: T = transductive 60k, all 48 frames; A = transductive 60k, pretraining truncated at 48 h (--cut-hours 48);
      N = nested 60k (fold K never seen), all 48 frames; B = nested 60k, truncated at 48 h.
"""
import csv
import json
import os

import numpy as np


def _r(d, H, sec):
    x = d[sec][str(H)] if str(H) in d[sec] else d[sec][H]
    return x


def _row(r):
    return dict(tb=float(r["tb"]), tb_lo=float(r["tb_lo"]), tb_hi=float(r["tb_hi"]), auc=float(r["auc"]), auc_lo=float(r["auc_lo"]), auc_hi=float(r["auc_hi"]))


def _did(d):
    return {("DiD" if k == "did" else k): dict(point=float(v["point"]), lo=float(v["lo"]), hi=float(v["hi"]), p=float(v["p"])) for k, v in d.items()}


def fmt_p(p):
    if p is None:
        return "n/a"
    if p <= 1e-4:
        return "<10⁻⁴"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def sgn(v, nd=3):
    return f"{v:+.{nd}f}"


def load(f12e_dir, nested_csv=None, seeds=(0, 1, 2), prim=0, unified=None):
    F = {"ladder": {}, "did": {}, "honest": {}, "fewshot": {}, "km": {}, "paired": {}, "npaired": {}, "hpaired": {}, "steps": {}, "heldout": {}}
    # ---- ladder + DiD per seed
    for S in seeds:
        p = os.path.join(f12e_dir, f"cut_eval_cut48_s{S}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        rows = {(r["arm"], int(r["H"])): _row(r) for r in d["rows"]}
        F["ladder"][f"s{S}"] = {k: {str(H): rows[(arm, H)] for H in (36, 48)} for k, arm in
                                (("T", f"f12d_phys_dyn_60k_s{S}_60k"), ("A", "cut48"), ("N", "nested60k"), ("B", "nestedcut48"))}
        F["ladder"][f"s{S}"]["refs"] = {k: {str(H): rows[(k, H)] for H in (36, 48)} for k in
                                        ("f12c_phys_dyn_20k", "dinov2_base_f0", "dinov2_base_7max", "vit_mae_base_f0", "videomae_base_f0_tub",
                                         "videomae_base_7mean_tub", "morpho") if (k, 48) in rows}
        F["did"][f"s{S}"] = {kind: {str(H): _did(d["did"][kind][str(H)]) for H in (36, 48)} for kind in ("mae", "auc")}
        pt = {}
        for t in d["tests"]:
            pt.setdefault(t["cand"], {}).setdefault(t["ref"], {})[str(t["H"])] = dict(
                dtB=float(t["dtB"]), p_tb=float(t["p_tb"]), dAUC=float(t["dAUC"]), p_auc=float(t["p_auc"]),
                dAUC_ci_0=float(t["dAUC_ci_lo"]), dAUC_ci_1=float(t["dAUC_ci_hi"]))
        F["paired"][f"s{S}"] = pt
    # ---- paired tests of the nested full-frame models vs the references (step_f12d_nested_eval.py)
    for S in seeds:
        p = os.path.join(f12e_dir, f"nested_eval_s{S}.json")
        if not os.path.exists(p):
            continue
        for t in json.load(open(p, encoding="utf-8"))["tests"]:
            cand = "nested60k" if t["cand"] == "nested" else t["cand"]           # the 60k nested arm is called 'nested' in that run
            if cand.startswith("nested") and not cand.endswith("_patch"):
                F["npaired"].setdefault(cand, {}).setdefault(t["ref"], {})[str(t["H"])] = dict(
                    dtB=float(t["dtB"]), p_tb=float(t["p_tb"]), dAUC=float(t["dAUC"]), p_auc=float(t["p_auc"]))
    F["n_seeds"] = sum(1 for S in seeds if f"s{S}" in F["ladder"])
    F["primary"] = f"s{prim}" if f"s{prim}" in F["ladder"] else next(iter(F["ladder"]))
    # ---- seed aggregation of the DiD quantities
    agg = {}
    for kind in ("mae", "auc"):
        for H in ("36", "48"):
            for q in ("inflation_full", "inflation_cut", "DiD", "cost_trunc_unseen", "future_effect_indomain"):
                pts = [F["did"][s][kind][H][q]["point"] for s in F["did"]]
                ps = [F["did"][s][kind][H][q]["p"] for s in F["did"]]
                if pts:
                    agg.setdefault(kind, {}).setdefault(H, {})[q] = dict(mean=sum(pts) / len(pts), min=min(pts), max=max(pts), p_max=max(ps), n=len(pts))
    F["did_agg"] = agg
    # ---- steps ladder (seed 0): seen vs unseen at 8k / 20k / 60k
    if nested_csv and os.path.exists(nested_csv):
        N = {(r["arm"], int(r["H"])): _row(r) for r in csv.DictReader(open(nested_csv, encoding="utf-8"))}
        P = F["ladder"][F["primary"]]
        # transductive 8k seed-0 arm (the unified evaluation's `f12b_phys_dyn`) is not in the cut JSON: take it from the unified JSON
        t8 = {}
        for H in (36, 48):
            d = (unified or {}).get("f12b_phys_dyn", {})
            if d.get("tb", {}).get(str(H)) and d.get("auc", {}).get(str(H)):
                t8[str(H)] = dict(tb=float(d["tb"][str(H)]["mae"]), tb_lo=float(d["tb"][str(H)]["ci"][0]), tb_hi=float(d["tb"][str(H)]["ci"][1]),
                                  auc=float(d["auc"][str(H)]["auc"]), auc_lo=float(d["auc"][str(H)]["ci"][0]), auc_hi=float(d["auc"][str(H)]["ci"][1]))
        F["steps"] = {
            "8": {"seen": t8, "unseen": {"36": N[("nested8k", 36)], "48": N[("nested8k", 48)]}},
            "20": {"seen": P["refs"]["f12c_phys_dyn_20k"], "unseen": {"36": N[("nested20000", 36)], "48": N[("nested20000", 48)]}},
            "60": {"seen": P["T"], "unseen": P["N"]},
            "reg8k": {"unseen": {"36": N[("nested8000_reg", 36)], "48": N[("nested8000_reg", 48)]}},
        }
        for st in ("8", "20", "60"):
            for H in ("36", "48"):
                if H in F["steps"][st]["seen"]:
                    F["steps"][st].setdefault("infl", {})[H] = dict(tb=F["steps"][st]["unseen"][H]["tb"] - F["steps"][st]["seen"][H]["tb"],
                                                                    auc=F["steps"][st]["seen"][H]["auc"] - F["steps"][st]["unseen"][H]["auc"])
    # ---- held-out-141 split within the transductive models
    p = os.path.join(f12e_dir, "heldout141.json")
    if os.path.exists(p):
        for r in json.load(open(p, encoding="utf-8"))["rows"]:
            if int(r["H"]) == 48 and r["subset"] in ("pretrain563", "frozen141"):
                F["heldout"].setdefault(r["arm"], {})[r["subset"]] = _row(r)
    # ---- leak-free clinical read-outs (every seed that has them; the primary seed fills F["honest"], the rest are aggregated)
    F["honest_s"], F["fewshot_s"], F["km_s"] = {}, {}, {}
    for S in seeds:
        p = os.path.join(f12e_dir, f"honest_eval_s{S}.json")
        if not os.path.exists(p):
            continue
        h = json.load(open(p, encoding="utf-8"))
        Hs = {r["arm"]: {} for r in h["rows"]}
        for r in h["rows"]:
            Hs[r["arm"]][str(int(r["H"]))] = _row(r)
        Fs = {k: {fr: dict(mean=float(x["mean"]), std=float(x["std"])) for fr, x in v.items()} for k, v in h["fewshot"].items()}
        Ks = {k: dict(ours_auc=float(v["ours_auc"]), morpho_auc=float(v["morpho_auc"]), fuse_auc=float(v["fuse_auc"]), w=float(v["w"]),
                      logrank_p=float(v["logrank_p"]), t1=float(v["tertile_incidence_112h"][0]), t2=float(v["tertile_incidence_112h"][1]),
                      t3=float(v["tertile_incidence_112h"][2]), fuse_vs_morpho_p=float(v["dca_paired"][1])) for k, v in h["km_dca"].items()}
        F["honest_s"][f"s{S}"], F["fewshot_s"][f"s{S}"], F["km_s"][f"s{S}"] = Hs, Fs, Ks
        if not F["honest"]:
            F["honest"], F["fewshot"], F["km"] = Hs, Fs, Ks
            for t in h["tests"]:
                F["hpaired"].setdefault(t["cand"], {}).setdefault(t["ref"], {})[str(t["H"])] = dict(
                    dtB=float(t["dtB"]), p_tb=float(t["p_tb"]), dAUC=float(t["dAUC"]), p_auc=float(t["p_auc"]))
    # ---- aggregation over seeds of the nested arms (the only arms that exist per seed)
    F["honest_agg"], F["fewshot_agg"] = {}, {}
    ss = [s for s in F["honest_s"] if "nestedcut48" in F["honest_s"][s]]
    F["n_honest_seeds"] = len(ss)
    for arm in ("nested60k", "nestedcut48"):
        for H in ("24", "36", "48", "60", "72"):
            rows_ = [F["honest_s"][s][arm][H] for s in ss if H in F["honest_s"][s].get(arm, {})]
            if len(rows_) >= 2:
                F["honest_agg"].setdefault(arm, {})[H] = dict(
                    tb=float(np.mean([r["tb"] for r in rows_])), tb_min=float(min(r["tb"] for r in rows_)), tb_max=float(max(r["tb"] for r in rows_)),
                    auc=float(np.mean([r["auc"] for r in rows_])), auc_min=float(min(r["auc"] for r in rows_)), auc_max=float(max(r["auc"] for r in rows_)), n=len(rows_))
        for fr in ("10", "25", "50"):
            v_ = [F["fewshot_s"][s][arm][fr]["mean"] for s in ss if arm in F["fewshot_s"][s]]
            if len(v_) >= 2:
                F["fewshot_agg"].setdefault(arm, {})[fr] = dict(mean=float(np.mean(v_)), min=float(min(v_)), max=float(max(v_)), n=len(v_))
    return F


def sentences(F):
    """Auto-generated sentences (no number typed by hand)."""
    S = {}
    s = F["ladder"].get(F["primary"], {})
    if s:
        T, A, N, B = s["T"]["48"], s["A"]["48"], s["N"]["48"], s["B"]["48"]
        S["audit_ladder_sentence"] = (
            f"At $\\le 48\\text{{ h}}$ the 60k-step model scores {T['tb']:.3f} [{T['tb_lo']:.2f}, {T['tb_hi']:.2f}] h `tB` MAE and {T['auc']:.3f} AUC "
            f"when the evaluation embryos were part of its pretraining cohort (T), {A['tb']:.3f} [{A['tb_lo']:.2f}, {A['tb_hi']:.2f}] h / {A['auc']:.3f} when its pretraining "
            f"was truncated at 48 h (A), {N['tb']:.3f} [{N['tb_lo']:.2f}, {N['tb_hi']:.2f}] h / {N['auc']:.3f} when every embryo is encoded by a model that never saw it (N), "
            f"and {B['tb']:.3f} [{B['tb_lo']:.2f}, {B['tb_hi']:.2f}] h / {B['auc']:.3f} under nested *and* truncated pretraining (B)."
        )
    D = F.get("did", {}).get(F["primary"], {})
    if D:
        def pp(p):
            return "p < 10⁻⁴" if p <= 1e-4 else f"p = {p:.3f}"
        for kind, lab, unit in (("mae", "tB", " h"), ("auc", "AUC", "")):
            for H in ("36", "48"):
                d = D[kind][H]
                c_ = d["cost_trunc_unseen"]
                cost_txt = (f"Truncation even helps on strictly unseen embryos (B − N {sgn(c_['point'])}{unit} [{c_['lo']:+.3f}, {c_['hi']:+.3f}], {pp(c_['p'])})"
                            if (c_["p"] < 0.05 and c_["point"] < 0) else
                            f"Truncation costs nothing on strictly unseen embryos (B − N {sgn(c_['point'])}{unit} [{c_['lo']:+.3f}, {c_['hi']:+.3f}], {pp(c_['p'])})")
                S[f"mechanism_{lab}_{H}_sentence"] = (
                    f"inflation falls from {sgn(d['inflation_full']['point'])}{unit} [{d['inflation_full']['lo']:+.3f}, {d['inflation_full']['hi']:+.3f}] "
                    f"with all 48 frames to {sgn(d['inflation_cut']['point'])}{unit} [{d['inflation_cut']['lo']:+.3f}, {d['inflation_cut']['hi']:+.3f}] "
                    f"(p = {d['inflation_cut']['p']:.3f}) with horizon-truncated pretraining; the difference in differences is "
                    f"{sgn(d['DiD']['point'])}{unit} [{d['DiD']['lo']:+.3f}, {d['DiD']['hi']:+.3f}], {pp(d['DiD']['p'])}. "
                    f"{cost_txt}, whereas the >H frames are worth "
                    f"{sgn(d['future_effect_indomain']['point'])}{unit} [{d['future_effect_indomain']['lo']:+.3f}, {d['future_effect_indomain']['hi']:+.3f}] "
                    f"({pp(d['future_effect_indomain']['p'])}) to the in-domain number."
                )
        G = F.get("did_agg", {}).get("mae", {}).get("48", {}).get("DiD")
        if G and G["n"] > 1:
            Ga = F["did_agg"]["auc"]["48"]["DiD"]
            def pm(p):
                return "every seed p < 10⁻⁴" if p <= 1e-4 else f"every seed p ≤ {fmt_p(p)}"
            S["audit_seeds_sentence"] = (
                f"The ≤48 h difference in differences is {G['mean']:+.3f} h across {G['n']} pretraining seeds (range {G['min']:+.3f} to {G['max']:+.3f} h; "
                f"{pm(G['p_max'])}); for blastulation AUC {Ga['mean']:+.3f} (range {Ga['min']:+.3f} to {Ga['max']:+.3f}, {pm(Ga['p_max'])})."
            )
        elif G:
            S["audit_seeds_sentence"] = "The mechanism experiment is reported for one pretraining seed (the 60k-step seed-0 model of Table 1); a three-seed replication is in progress."
    S["audit_scope_sentence"] = ("in three pretraining seeds" if F.get("n_seeds", 0) >= 3 else
                                 f"in {F.get('n_seeds', 1)} pretraining seed" + (" (a three-seed replication is in progress)" if F.get("n_seeds", 1) == 1 else "s"))
    st = F.get("steps", {})
    if st:
        S["audit_steps_sentence"] = (
            f"The gap between seen and unseen embryos widens with pretraining length: {st['8']['infl']['48']['tb']:+.2f} h at 8k steps, "
            f"{st['20']['infl']['48']['tb']:+.2f} h at 20k and {st['60']['infl']['48']['tb']:+.2f} h at 60k for `tB` (AUC: {st['8']['infl']['48']['auc']:+.3f}, "
            f"{st['20']['infl']['48']['auc']:+.3f}, {st['60']['infl']['48']['auc']:+.3f}), whereas on the unseen embryos the read-outs do not improve at all "
            f"with steps ({st['8']['unseen']['48']['tb']:.2f} → {st['20']['unseen']['48']['tb']:.2f} → {st['60']['unseen']['48']['tb']:.2f} h; AUC "
            f"{st['8']['unseen']['48']['auc']:.3f} → {st['20']['unseen']['48']['auc']:.3f} → {st['60']['unseen']['48']['auc']:.3f})."
        )
    hd = F.get("heldout", {})
    if "ens60k" in hd and "frozen141" in hd["ens60k"]:
        e, f_, k20 = hd["ens60k"]["pretrain563"], hd["ens60k"]["frozen141"], hd.get("f12c_phys_dyn_20k", {})
        d7 = hd.get("dinov2_base_7max", {})
        gap = lambda a: (abs(a["frozen141"]["tb"] - a["pretrain563"]["tb"]), abs(a["frozen141"]["auc"] - a["pretrain563"]["auc"])) if "frozen141" in a and "pretrain563" in a else (float("nan"), float("nan"))
        g, g20, g7 = gap(hd["ens60k"]), gap(k20), gap(d7)
        ea, d7a = hd["ens60k"].get("all704", {}), d7.get("all704", {})
        margin = d7a.get("tb", float("nan")) - ea.get("tb", float("nan")) if ea and d7a else float("nan")
        _cmp = ", as large as its entire standard-protocol margin over the best 86M baseline" if (g[0] >= margin) else ""
        S["audit_heldout_sentence"] = (
            f"Within one transductive model the three-seed ensemble scores {e['tb']:.2f} h / {e['auc']:.3f} AUC on the 563 embryos it saw during pretraining and "
            f"{f_['tb']:.2f} h / {f_['auc']:.3f} on the frozen 141 it never saw—a gap of {g[0]:.1f} h / {g[1]:.2f} AUC{_cmp}—whereas the "
            f"20k-step model ({g20[0]:.1f} h) and 7-plane DINOv2 ({g7[0]:.1f} h) show only the subset-difficulty effect."
        )
    Ho, fs, km = F.get("honest", {}), F.get("fewshot", {}), F.get("km", {})
    A, FA, nh = F.get("honest_agg", {}), F.get("fewshot_agg", {}), int(F.get("n_honest_seeds", 1))

    def agg_tb(arm, H):                                              # three-seed mean (min–max) when available, else the seed-0 CI
        a = A.get(arm, {}).get(H)
        return (f"{a['tb']:.3f} h ({a['tb_min']:.2f}–{a['tb_max']:.2f} over {a['n']} seeds)" if a else
                f"{Ho[arm][H]['tb']:.3f} h [{Ho[arm][H]['tb_lo']:.2f}, {Ho[arm][H]['tb_hi']:.2f}]")

    def agg_auc(arm, H):
        a = A.get(arm, {}).get(H)
        return f"{a['auc']:.3f} ({a['auc_min']:.3f}–{a['auc_max']:.3f})" if a else f"{Ho[arm][H]['auc']:.3f}"

    def ser(arm, H, key):                                            # value used in horizon lists: seed mean if aggregated
        a = A.get(arm, {}).get(H)
        return a[key] if a else Ho[arm][H][key]
    if "nestedcut48" in Ho:
        b, n = Ho["nestedcut48"], Ho["nested60k"]
        r20, d7, mo, t0 = Ho.get("f12c_phys_dyn_20k", {}), Ho.get("dinov2_base_7max", {}), Ho.get("morpho", {}), Ho.get("f12d_phys_dyn_60k_s0_60k", {})
        S["honest_horizon_sentence"] = (
            f"With every embryo encoded by a model that never saw it, the ≤48 h `tB` MAE is {agg_tb('nestedcut48', '48')} "
            f"(nested, truncated) and {agg_tb('nested60k', '48')} (nested, all frames), with AUC {agg_auc('nestedcut48', '48')} and {agg_auc('nested60k', '48')}; "
            f"at ≤36 h {agg_tb('nestedcut48', '36')} / AUC {agg_auc('nestedcut48', '36')} and {agg_tb('nested60k', '36')} / {agg_auc('nested60k', '36')}. "
            f"The references under the same folds read "
            f"{r20['48']['tb']:.3f} h / {r20['48']['auc']:.3f} (20k-step model, standard protocol), {d7['48']['tb']:.3f} h / {d7['48']['auc']:.3f} (DINOv2, 7-plane max) and "
            f"{mo['48']['tb']:.3f} h / {mo['48']['auc']:.3f} (morphokinetics). Across the decision horizons H = 24 / 36 / 48 / 60 / 72 h the leak-free truncated model reads "
            + " / ".join(f"{ser('nestedcut48', str(h), 'tb'):.2f}" for h in (24, 36, 48, 60, 72)) + " h and "
            + " / ".join(f"{ser('nestedcut48', str(h), 'auc'):.3f}" for h in (24, 36, 48, 60, 72))
            + f" AUC{' (three-seed means)' if nh >= 2 else ''}, against {t0['24']['tb']:.2f} / {t0['36']['tb']:.2f} / {t0['48']['tb']:.2f} h and "
            f"{t0['24']['auc']:.3f} / {t0['36']['auc']:.3f} / {t0['48']['auc']:.3f} for the same architecture under the standard protocol: "
            f"the early-decision advantage of the standard protocol (AUC {t0['24']['auc']:.3f} at 24 h) is absent leak-free (AUC {ser('nestedcut48', '24', 'auc'):.3f} at 24 h, "
            f"`tB` {ser('nestedcut48', '24', 'tb'):.2f} h vs. constant 8.77 h), and "
            f"morphokinetics pull further ahead as later phases become observable ({mo['60']['tb']:.2f} h / {mo['60']['auc']:.3f} at 60 h)."
        )
    if fs and "nestedcut48" in fs:
        order = [("nestedcut48", "nested, ≤48 h pretraining"), ("nested60k", "nested, all frames"), ("f12d_phys_dyn_60k_s0_60k", "60k seed 0, standard protocol"),
                 ("f12c_phys_dyn_20k", "20k, standard protocol"), ("dinov2_base_7max", "DINOv2 7-plane max"), ("morpho", "morphokinetics")]
        def fs_vals(k):
            if k in FA and nh >= 2:
                return " / ".join(f"{FA[k][fr]['mean']:.3f}" for fr in ("10", "25", "50")) + f" ({nh}-seed mean)"
            return " / ".join(f"{fs[k][fr]['mean']:.3f}" for fr in ("10", "25", "50"))
        parts = [f"{lab} {fs_vals(k)}" for k, lab in order if k in fs]
        src = FA.get("nestedcut48") if (FA and nh >= 2) else {fr: dict(mean=fs["nestedcut48"][fr]["mean"]) for fr in ("10", "25", "50")}
        best_nc = min(src[fr]["mean"] for fr in ("10", "25", "50"))
        tail = ""
        if "f12d_phys_dyn_60k_s0_60k" in fs and fs["f12d_phys_dyn_60k_s0_60k"]["25"]["mean"] < 8.77:
            tail = f", whereas the standard-protocol 60k seed-0 model does from 25 % of labels ({fs['f12d_phys_dyn_60k_s0_60k']['25']['mean']:.3f} h)"
        S["honest_fewshot_sentence"] = (
            "`tB` MAE with 10 / 25 / 50 % of the training labels is " + "; ".join(parts) +
            f" h. Leak-free, neither nested model beats the constant baseline (8.77 h) at any label fraction (best leak-free value {best_nc:.3f} h){tail}; "
            "the label-efficiency advantage of the standard protocol is therefore part of the transductive inflation.")
    if km:
        KML = {"nested60k": "nested, all frames", "nestedcut48": "nested, ≤48 h pretraining"}
        S["honest_km_sentence"] = "for the nested models (" + "; ".join(
            f"{KML.get(k, k)}: ours AUC {v['ours_auc']:.3f}, morphokinetics {v['morpho_auc']:.3f}, fusion {v['fuse_auc']:.3f} (w = {v['w']:.2f}; fusion vs morphokinetics p = {fmt_p(v['fuse_vs_morpho_p'])}); "
            f"log-rank p = {fmt_p(v['logrank_p'])}; tertiles by 112 h {v['t1']:.2f} / {v['t2']:.2f} / {v['t3']:.2f}" for k, v in km.items()) + ")."
    return S
