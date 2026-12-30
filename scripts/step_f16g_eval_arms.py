#!/usr/bin/env python
"""step_f16g_eval_arms.py -- the F16 arms (E1 distillation / E4 pilots of the 2026-12-28 review) under the paper's read-outs.
  1. strict features (nantes_tok / ooc_tok, the F13 protocol: single-tubelet appearance tokens) for every arm with a
     checkpoint in work/<arm>/ (mae_best_compat.pt for the distillation arms = the f12b-compatible export; the full
     mae_best.pt for the architecture pilots, loaded through the F16 module) -> work/f13/strict_feats/<arm>.npz
  2. Oocytor zero-shot read-out (F13 protocol: 5-fold movie-grouped ridge with nested lambda; speed / age / radius r
     with movie-cluster bootstrap CIs) for the arms and the reference arms; paired tests of every arm against the 20k
     phys+dyn arm (same step budget, same seeds) and against the 60k three-seed ensemble.
  -> results/f16/arms_ooc.json
Downstream (CPU, login node): F12G_EXTRA=<arms> F12G_NOFIG=1 F12G_TAG=_f16 python -I scripts/step_f12g_twin_nebd.py
                              python -I scripts/step_f16f_expA60k.py --extra <arms>
Run (GPU, ~3 min per arm): python -I scripts/step_f16g_eval_arms.py --arms f16_distill_s0,f16_distill_s1,f16_distill_s2
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
RES = os.environ.get("F16_RES") or os.path.join(PROJ, "results", "f16")
FEATS = os.path.join(PROJ, "work", "f13", "strict_feats")
os.makedirs(RES, exist_ok=True)
os.makedirs(FEATS, exist_ok=True)
NT, TP = 24, 2


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


st = load("f13", os.path.join(PROJ, "scripts", "step_f13_stats.py"))
ue = load("ue", os.path.join(PROJ, "scripts", "step_f15_unified_eval.py"))
f16 = load("f16", os.path.join(PROJ, "scripts", "step_f16c_distill_mae.py"))
REFS = ["f12c_phys_dyn_20k", "f12d_phys_dyn_20k_s1_20k", "f12d_phys_dyn_20k_s2_20k",       # the published image-cue head at 20k, three seeds
        "f12b_reg", "f12b_phys", "f12b_phys_dyn", "f12c_aux_only",
        "f12d_phys_dyn_60k_s0_60k", "f12d_phys_dyn_60k_s1_60k", "f12d_phys_dyn_60k_s2_60k"]
EXT = {"dinov2_base_f0": "dinov2_base", "vit_mae_base_f0": "vit_mae_base", "videomae_base_f0_tub": "videomae_base"}   # label -> work/f13/ext_feats/<name>.npz
K20, K60 = REFS[0:3], REFS[7:10]


def extract(arm, dev):
    """strict features of one F16 arm: the compat export (backbone-only) or the full checkpoint through the F16 module"""
    out = os.path.join(FEATS, f"{arm}.npz")
    if os.path.exists(out):
        return True
    vid = st.f12b.Videos()
    hours = torch.as_tensor(vid.meta["hours"], dtype=torch.float32)
    Z_ooc = np.load(os.path.join(PROJ, "work", "f12c", "oocytor48.npz"))
    f12b_orig = st.f12b
    for cand in ("mae_best_compat.pt", "mae_best.pt"):
        rel = f"work/{arm}/{cand}"
        if not os.path.exists(os.path.join(PROJ, rel)):
            continue
        ck = torch.load(os.path.join(PROJ, rel), map_location="cpu")
        if any(k in ck["cfg"] for k in ("aux_mode", "axial_attn", "jepa")):
            st.f12b = f16                                           # the F16 class accepts both cfg styles
        t0 = time.time()
        d0 = st.extract_internal_strict(rel, False, vid, hours, Z_ooc["x"], dev)
        st.f12b = f12b_orig
        if d0 is None:
            return False
        d0["ckpt"] = rel
        np.savez_compressed(out, **d0)
        print(f"  extracted {arm} <- {rel} ({time.time() - t0:.0f}s, {d0['n_params_m']}M params, step {d0['ckpt_step']})", flush=True)
        return True
    print(f"  [skip] {arm}: no checkpoint", flush=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help="comma-separated work/<arm> directories")
    ap.add_argument("--no-extract", action="store_true")
    a = ap.parse_args()
    arms = [s for s in a.arms.split(",") if s]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    if not a.no_extract:
        for arm in arms:
            extract(arm, dev)
    # ---- Oocytor zero-shot read-out (F13 / F15 protocol) ------------------------------------------
    Z_ooc = np.load(os.path.join(PROJ, "work", "f12c", "oocytor48.npz"))
    N_o = Z_ooc["x"].shape[0]
    y_t = torch.as_tensor(Z_ooc["t_h"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
    y_r = torch.as_tensor(Z_ooc["r_um"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
    y_dr = y_r - y_r[:, 0:1]
    y_sp = torch.as_tensor(Z_ooc["speed"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
    det_mask = torch.as_tensor(Z_ooc["cons_med"] > 0.3)[:, None].expand(N_o, NT)
    m_all = torch.arange(N_o)[:, None].expand(N_o, NT).reshape(-1).numpy()
    ok_sp = (det_mask.reshape(-1) & torch.isfinite(y_sp.reshape(-1))).numpy()
    m_sp = m_all[ok_sp]
    keys = arms + [k for k in REFS if os.path.exists(os.path.join(FEATS, f"{k}.npz"))]
    toks = {}
    for k in keys:
        p = os.path.join(FEATS, f"{k}.npz")
        if os.path.exists(p):
            toks[k] = np.load(p)["ooc_tok"].astype(np.float32)
    for lab, name in EXT.items():
        toks[lab] = np.load(os.path.join(PROJ, "work", "f13", "ext_feats", f"{name}.npz"))["ooc_tok"].astype(np.float32)
    R = dict(n_movies=int(N_o), n_speed_rows=int(ok_sp.sum()), arms={}, ens={}, paired={})
    preds = {}
    for k, tok in toks.items():
        tt = time.time()
        p = st.eval_ooc_preds(torch.as_tensor(tok, dtype=torch.float32), y_t, y_sp, y_r, y_dr, det_mask, N_o)
        preds[k] = p
        sp_r, sp_ci = ue.cluster_bootstrap_ci(y_sp.reshape(-1).numpy()[ok_sp], p["speed"], m_sp, "r")
        ag_r, ag_ci = ue.cluster_bootstrap_ci(y_t.reshape(-1).numpy(), p["age"], m_all, "r")
        r_r, r_ci = ue.cluster_bootstrap_ci(y_r.reshape(-1).numpy(), p["r_um"], m_all, "r")
        dr_r, _ = ue.cluster_bootstrap_ci(y_dr.reshape(-1).numpy(), p["dr_um"], m_all, "r")
        R["arms"][k] = dict(speed_r=float(sp_r), speed_ci=[float(sp_ci[0]), float(sp_ci[1])], age_r=float(ag_r), age_ci=[float(ag_ci[0]), float(ag_ci[1])],
                            radius_r=float(r_r), radius_ci=[float(r_ci[0]), float(r_ci[1])], dr_r=float(dr_r))
        print(f"  {k:26s} speed r {sp_r:.3f} [{sp_ci[0]:.3f}, {sp_ci[1]:.3f}]  age r {ag_r:.3f}  radius r {r_r:.3f}  dr r {dr_r:.3f}  ({time.time() - tt:.0f}s)", flush=True)
    # ensembles: the 60k seeds (reference) and every F16 family (arm name without the _s<seed> suffix)
    fam = {}
    for k in arms:
        if k in preds:
            fam.setdefault(k.rsplit("_s", 1)[0] if k[-3:-1] == "_s" and k[-1].isdigit() else k, []).append(k)
    ens_of = {"phys_dyn_20k_ens": K20, "ours_60k_ens": K60}
    for f, ks in fam.items():
        if len(ks) >= 2:
            ens_of[f + "_ens"] = ks
    for name, ks in ens_of.items():
        if not all(k in preds for k in ks):
            continue
        p = {f: np.mean([preds[k][f] for k in ks], 0) for f in ("speed", "age", "r_um", "dr_um")}
        preds[name] = p
        sp_r, sp_ci = ue.cluster_bootstrap_ci(y_sp.reshape(-1).numpy()[ok_sp], p["speed"], m_sp, "r")
        ag_r, _ = ue.cluster_bootstrap_ci(y_t.reshape(-1).numpy(), p["age"], m_all, "r")
        r_r, _ = ue.cluster_bootstrap_ci(y_r.reshape(-1).numpy(), p["r_um"], m_all, "r")
        R["ens"][name] = dict(members=ks, speed_r=float(sp_r), speed_ci=[float(sp_ci[0]), float(sp_ci[1])], age_r=float(ag_r), radius_r=float(r_r),
                              seed_speed_r=[R["arms"][k]["speed_r"] for k in ks])
        print(f"  {name:26s} speed r {sp_r:.3f} [{sp_ci[0]:.3f}, {sp_ci[1]:.3f}]  age r {ag_r:.3f}  radius r {r_r:.3f}   seeds {np.round(R['ens'][name]['seed_speed_r'], 3).tolist()}", flush=True)
    # paired tests: every F16 arm / ensemble vs the 20k arm (same step budget) and vs the 60k ensemble
    ysp = y_sp.reshape(-1).numpy()[ok_sp]
    yag = y_t.reshape(-1).numpy()
    for k in arms + [e for e in R["ens"] if e.startswith("f16")]:
        if k not in preds:
            continue
        R["paired"][k] = {}
        for ref, lab in (("phys_dyn_20k_ens", "vs_20k"), ("ours_60k_ens", "vs_60k_ens")):
            if ref not in preds or k == ref:
                continue
            d_sp, p_sp, _ = ue.cluster_paired_test(ysp, preds[ref]["speed"], preds[k]["speed"], m_sp, "r")
            d_ag, p_ag, _ = ue.cluster_paired_test(yag, preds[ref]["age"], preds[k]["age"], m_all, "r")
            # cluster_paired_test(y, pred_ref, pred_arm) returns metric(ref) - metric(arm): store arm - reference so that a positive
            # difference always means "the F16 arm reads better"
            R["paired"][k][lab] = dict(speed_diff=float(-d_sp), speed_p=float(p_sp), age_diff=float(-d_ag), age_p=float(p_ag))
            print(f"  {k:26s} {lab:11s}: speed dr {d_sp:+.3f} (p {p_sp:.3f})  age dr {d_ag:+.3f} (p {p_ag:.3f})", flush=True)
    json.dump(R, open(os.path.join(RES, "arms_ooc.json"), "w"), indent=1, default=float)
    print(f"[f16g] wrote {RES}/arms_ooc.json ({time.time() - t0:.0f}s)", flush=True)
    print("F16G-EVAL-DONE", flush=True)


if __name__ == "__main__":
    main()
