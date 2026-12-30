#!/usr/bin/env python
"""step_f12e_tables.py -- paper (v4) Tables 6-8 (pretraining audit, mechanism, leak-free clinical read-outs) as markdown from the
F12e result JSONs (via f12e_derive), and the assembled tables_v4.md = v3 tables (captions relabelled as standard-protocol) + new tables.
Run (XF): F12E_DIR=work/f12d F12D_RES=results/f12d UNIFIED=work/f15/unified_results.json TABLES_V3=paper_v4/tables_v3.md \
           TABLES_OUT=paper_v4/tables_v4.md python -I scripts/step_f12e_tables.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f12e_derive  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
F12E = os.environ.get("F12E_DIR", os.path.join(PROJ, "work", "f12d"))
F = f12e_derive.load(F12E, os.environ.get("NESTED_CSV", os.path.join(PROJ, "results", "f12d", "table_f12d_nested.csv")),
                     unified=json.load(open(os.environ.get("UNIFIED", os.path.join(PROJ, "work", "f15", "unified_results.json")), encoding="utf-8"))["arms"]
                     if os.path.exists(os.environ.get("UNIFIED", os.path.join(PROJ, "work", "f15", "unified_results.json"))) else None)
P = F["ladder"][F["primary"]]


def ci(r, k, nd=3):
    return f"{r[k]:.{nd}f} [{r[k + '_lo']:.2f}, {r[k + '_hi']:.2f}]"


def dcell(d, nd=3):
    p = f" p < 10⁻⁴" if d["p"] <= 1e-4 else f" p = {d['p']:.3f}"
    return f"{d['point']:+.{nd}f} [{d['lo']:+.{nd}f}, {d['hi']:+.{nd}f}],{p}"


out = []

# ---------------------------------------------------------------- Table 6
out.append("Table 6. Pretraining-level audit of the 8.1M 7-plane `phys+dyn` model (seed 0): the standard (transductive) protocol, in which "
           "80 % of the evaluation embryos belong to the pretraining cohort, versus nested pretraining, in which the fold-K model never saw fold-K "
           "embryos (probe trained on the other four folds' features of the same model). Strict ≤48 h `tB` MAE (h ↓; n = 468) and "
           "blastulation-by-112 h AUC (n = 516) with 95 % embryo-bootstrap CIs. Inflation = unseen − seen for `tB` and seen − unseen for AUC "
           f"(> 0 = transductive advantage; 5,000× embryo bootstrap at 60k). Constant baseline {8.77:.2f} h.\n")
hdr = ["Pretraining steps (seed 0)", "Seen, `tB` ≤48 h (h ↓)", "Unseen, `tB` ≤48 h (h ↓)", "Inflation `tB` (h)", "Seen, AUC ≤48 h", "Unseen, AUC ≤48 h", "Inflation AUC"]
rows = ["| " + " | ".join(hdr) + " |", "| " + " | ".join([":---"] + [":---:"] * (len(hdr) - 1)) + " |"]
st = F["steps"]
for s_, lab in (("8", "8k"), ("20", "20k"), ("60", "60k")):
    d = st.get(s_, {})
    if "48" not in d.get("seen", {}):
        continue
    infl = d.get("infl", {}).get("48", {})
    if s_ == "60":
        D = F["did"][F["primary"]]
        it, ia = dcell(D["mae"]["48"]["inflation_full"]), dcell(D["auc"]["48"]["inflation_full"])
    else:
        it, ia = f"{infl.get('tb', float('nan')):+.3f}", f"{infl.get('auc', float('nan')):+.3f}"
    rows.append(f"| {lab} | {ci(d['seen']['48'], 'tb')} | {ci(d['unseen']['48'], 'tb')} | {it} | {ci(d['seen']['48'], 'auc')} | {ci(d['unseen']['48'], 'auc')} | {ia} |")
G = F.get("did_agg", {}).get("mae", {}).get("48", {}).get("inflation_full")
if G and G["n"] > 1:
    Ga = F["did_agg"]["auc"]["48"]["inflation_full"]
    rows.append(f"| 60k, mean over {G['n']} seeds | — | — | {G['mean']:+.3f} [{G['min']:+.3f}, {G['max']:+.3f}] | — | — | {Ga['mean']:+.3f} [{Ga['min']:+.3f}, {Ga['max']:+.3f}] |")
r8 = st.get("reg8k", {}).get("unseen", {}).get("48")
if r8:
    rows.append(f"| 8k pixel-MSE `reg`, unseen | — | {ci(r8, 'tb')} | — | — | {ci(r8, 'auc')} | — |")
R = P["refs"]
rows.append(f"| References (no pretraining on this cohort): DINOv2 F0 / 7-plane max / morphokinetics | {R['dinov2_base_f0']['48']['tb']:.3f} / "
            f"{R['dinov2_base_7max']['48']['tb']:.3f} / {R['morpho']['48']['tb']:.3f} | — | — | {R['dinov2_base_f0']['48']['auc']:.3f} / "
            f"{R['dinov2_base_7max']['48']['auc']:.3f} / {R['morpho']['48']['auc']:.3f} | — | — |")
out.append("\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table 7
out.append("Table 7. Mechanism of the inflation: horizon-truncated pretraining (seed 0; all arms 60k steps). T = transductive split, all 48 frames; "
           "A = transductive split, pretraining truncated at 48 h (`--cut-hours 48`: no frame later than the evaluation horizon is ever shown); "
           "N = nested (fold K never seen), all 48 frames; B = nested, truncated at 48 h. Top: strict `tB` MAE / AUC with 95 % CIs. Bottom: "
           "5,000× embryo-bootstrap contrasts on an error scale, every quantity > 0 = the arm that saw more (future frames / the evaluation embryo) is better.\n")
hdr = ["Arm", "`tB` ≤36 h (h ↓)", "`tB` ≤48 h (h ↓)", "AUC ≤36 h", "AUC ≤48 h"]
rows = ["| " + " | ".join(hdr) + " |", "| " + " | ".join([":---"] + [":---:"] * 4) + " |"]
for k, lab in (("T", "T: seen embryos, all 48 frames"), ("A", "A: seen embryos, ≤48 h frames"), ("N", "N: unseen embryos, all 48 frames"), ("B", "B: unseen embryos, ≤48 h frames")):
    r = P[k]
    rows.append(f"| {lab} | {ci(r['36'], 'tb')} | {ci(r['48'], 'tb')} | {ci(r['36'], 'auc')} | {ci(r['48'], 'auc')} |")
D = F["did"][F["primary"]]
for q, lab in (("inflation_full", "inflation, all 48 frames (N − T; T − N for AUC)"), ("inflation_cut", "inflation, ≤48 h pretraining (B − A; A − B for AUC)"),
               ("DiD", "difference in differences (full − cut)"), ("cost_trunc_unseen", "truncation cost on unseen embryos (B − N; N − B for AUC)"),
               ("future_effect_indomain", "future-frame effect in-domain (A − T; T − A for AUC)")):
    rows.append(f"| {lab} | {dcell(D['mae']['36'][q])} | {dcell(D['mae']['48'][q])} | {dcell(D['auc']['36'][q])} | {dcell(D['auc']['48'][q])} |")
out.append("\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table 8
H = F.get("honest", {})
if "nestedcut48" in H:
    out.append("Table 8. Leak-free clinical read-outs (nested pretraining; seed 0, with the mean (min–max) over the pretraining seeds for the nested arms): every embryo is encoded by a model that never saw it. Strict horizons "
               "≤24–72 h (`tB` MAE in h ↓ / blastulation-by-112 h AUC); few-shot `tB` at ≤48 h with 10 / 25 / 50 % of the training labels (mean over 15 "
               "subsamples); Kaplan–Meier tertiles of the ≤48 h blastulation score (cumulative incidence by 112 h, low / intermediate / high; log-rank p); "
               "decision-curve AUCs of ours / morphokinetics / their inner-fold late fusion. References use the same folds and do not pretrain on this cohort, "
               "so their numbers do not depend on the protocol; the 20k-step and transductive-60k rows are shown under the standard protocol for contrast. "
               "Constant baseline 8.77 h.\n")
    hdr = ["Model", "`tB` ≤24", "≤36", "≤48", "≤60", "≤72", "AUC ≤24", "≤36", "≤48", "≤60", "≤72", "FS 10 %", "25 %", "50 %", "KM @112 h low / int / high", "log-rank p", "AUC ours / morpho / fusion"]
    rows = ["| " + " | ".join(hdr) + " |", "| " + " | ".join([":---"] + [":---:"] * (len(hdr) - 1)) + " |"]
    fs, km = F["fewshot"], F["km"]
    for k, lab in (("nested60k", "**Ours 60k, nested, all 48 frames**"), ("nestedcut48", "**Ours 60k, nested, ≤48 h pretraining**"),
                   (f"f12d_phys_dyn_60k_s0_60k", "Ours 60k seed 0, standard protocol"), ("f12c_phys_dyn_20k", "Ours 20k, standard protocol"),
                   ("cut48", "Ours 60k seed 0, ≤48 h pretraining, standard protocol"), ("dinov2_base_f0", "DINOv2-base, F0"), ("dinov2_base_7max", "DINOv2-base, 7-plane max"),
                   ("videomae_base_7mean_tub", "VideoMAE-base, 7-plane tubelet"), ("morpho", "≤H morphokinetics")):
        if k not in H:
            continue
        r = H[k]
        tb = " | ".join(f"{r[str(h)]['tb']:.3f}" for h in (24, 36, 48, 60, 72))
        au = " | ".join(f"{r[str(h)]['auc']:.3f}" for h in (24, 36, 48, 60, 72))
        f_ = fs.get(k)
        fsc = " | ".join(f"{f_[fr]['mean']:.3f}" for fr in ("10", "25", "50")) if f_ else " — | — | —"
        m = km.get(k)
        kmc = (f"{m['t1']:.2f} / {m['t2']:.2f} / {m['t3']:.2f}", " < 10⁻⁴" if m['logrank_p'] <= 1e-4 else f" {m['logrank_p']:.4f}", f"{m['ours_auc']:.3f} / {m['morpho_auc']:.3f} / {m['fuse_auc']:.3f}") if m else (" —", " —", " —")
        rows.append(f"| {lab} | {tb} | {au} | {fsc} | {kmc[0]} |{kmc[1]} | {kmc[2]} |")
    rows.append("| Constant baseline | 8.77 | 8.77 | 8.77 | 8.77 | 8.77 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 8.77 | 8.77 | 8.77 | — | — | — |")
    A_ = F.get("honest_agg", {})
    if "nestedcut48" in A_ and A_["nestedcut48"]["48"]["n"] >= 2:
        n_ = A_["nestedcut48"]["48"]["n"]
        for arm, lab in (("nested60k", f"**Ours 60k, nested, all 48 frames — {n_}-seed mean (range)**"),
                         ("nestedcut48", f"**Ours 60k, nested, ≤48 h pretraining — {n_}-seed mean (range)**")):
            r = A_[arm]
            tb = " | ".join(f"{r[str(h)]['tb']:.3f} ({r[str(h)]['tb_min']:.2f}–{r[str(h)]['tb_max']:.2f})" for h in (24, 36, 48, 60, 72))
            au = " | ".join(f"{r[str(h)]['auc']:.3f} ({r[str(h)]['auc_min']:.3f}–{r[str(h)]['auc_max']:.3f})" for h in (24, 36, 48, 60, 72))
            f_ = F.get("fewshot_agg", {}).get(arm)
            fsc = " | ".join(f"{f_[fr]['mean']:.3f}" for fr in ("10", "25", "50")) if f_ else " — | — | —"
            rows.append(f"| {lab} | {tb} | {au} | {fsc} | seed 0 | seed 0 | seed 0 |")
    out.append("\n".join(rows) + "\n")

new_tables = "\n".join(out)
p_v3 = os.environ.get("TABLES_V3", os.path.join(PROJ, "paper_v4", "tables_v3.md"))
p_out = os.environ.get("TABLES_OUT", os.path.join(PROJ, "paper_v4", "tables_v4.md"))
txt = open(p_v3, encoding="utf-8").read() if os.path.exists(p_v3) else ""
repl = [("Table 1. Comparison with 86M external foundation models under one evaluation protocol",
         "Table 1. Comparison with 86M external foundation models under one evaluation protocol (standard transductive setting: the evaluation embryos belong to the pretraining cohort; Section 4.7 audits it)"),
        ("Table 2. Clinical downstream utility under the same protocol:", "Table 2. Clinical downstream utility under the same (standard, transductive) protocol — Table 8 gives the leak-free counterpart:"),
        ("Table S2. Experiment D: pretraining-steps scaling of the 7-plane `phys+dyn` model (8.1M) under the same protocol.",
         "Table S2. Experiment D: pretraining-steps scaling of the 7-plane `phys+dyn` model (8.1M) under the same (standard, transductive) protocol; the leak-free curves are in Fig. 6c–d.")]
for a, b in repl:
    if a in txt:
        txt = txt.replace(a, b)
    else:
        print(f"[tables] caption anchor not found: {a[:60]}", flush=True)
open(p_out, "w", encoding="utf-8", newline="\n").write(txt.rstrip("\n") + "\n\n" + new_tables)
open(os.path.join(os.path.dirname(p_out), "tables_v4_new.md"), "w", encoding="utf-8", newline="\n").write(new_tables)
print(f"[tables] wrote {p_out} ({len(txt)} chars v3 + {len(new_tables)} chars new); Table 8 {'included' if 'nestedcut48' in H else 'NOT available (honest_eval missing)'}", flush=True)
print(new_tables, flush=True)
print("F12E-TABLES-DONE", flush=True)
