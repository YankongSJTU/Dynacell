#!/usr/bin/env python
"""step_f16f_expA60k.py -- Exp A (ii) of the 2026-12-28 review, minor issue 3: the Tier-3 -> Tier-1/2 read-out on the
human cohort was reported for the 20k-step encoder while the main model is the 60k three-seed one.  Same read-out
as step_f15_unified_eval.run_expA (ii) -- per tubelet, Tier-2 speed / Tier-1 radius of the F15a operators within
+-1.5 h of the tubelet's frame, embryo-grouped 5-fold nested ridge, cluster-bootstrap CI -- for the 20k encoder
(reproduces the paper), the three 60k seeds, their out-of-fold ensemble, the 8k regularised baseline, the 1-plane
control and the three 86M baselines.  Any extra arm = a work/f13/strict_feats/<key>.npz with nantes_tok.
Run (CPU, login node, ~3 min): python -I scripts/step_f16f_expA60k.py [--extra key1,key2]  -> results/f16/expA_readout.json
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
RES = os.environ.get("F16_RES") or os.path.join(PROJ, "results", "f16")
os.makedirs(RES, exist_ok=True)
spec = importlib.util.spec_from_file_location("ue", os.path.join(PROJ, "scripts", "step_f15_unified_eval.py"))
ue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ue)
NT, TP = ue.NT, ue.TP

BASE_KEYS = ["f12c_phys_dyn_20k", "f12b_reg", "f13_1plane_f0", "f12d_phys_dyn_60k_s0_60k", "f12d_phys_dyn_60k_s1_60k",
             "f12d_phys_dyn_60k_s2_60k"]
EXT = {"dinov2_base_f0": "dinov2_base", "vit_mae_base_f0": "vit_mae_base", "videomae_base_f0_tub": "videomae_base"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default="", help="comma-separated extra strict_feats keys (e.g. the F16 distillation arms' compat checkpoints)")
    a = ap.parse_args()
    meta = dict(np.load(os.path.join(PROJ, "work", "f12", "meta.npz")))
    hours = np.asarray(meta["hours"], np.float32)
    z = np.load(os.path.join(PROJ, "work", "f15a", "tier12_feats.npz"), allow_pickle=True)
    qc_ok = np.asarray(z["qc_ok"], bool) if "qc_ok" in z.files else np.isfinite(z["X"]).all(1)
    files = sorted(glob.glob(os.path.join(PROJ, "work", "f15a", "tier12", "s*", "*.npz")))
    rows_i, rows_k, y_speed, y_radius = [], [], [], []
    for f in files:
        i = int(os.path.basename(f)[:-4])
        if not qc_ok[i]:
            continue
        zz = np.load(f)
        h = np.asarray(zz["hours"], np.float64)
        r_um = np.asarray(zz["g_r_eq"], np.float64) * float(zz["px_crop"])
        sp = np.asarray(zz["flow_speed"], np.float64)
        sp_t = 0.5 * (h[:-1] + h[1:]) if len(h) > 1 else np.zeros(0)
        for k in range(NT):
            hk = hours[i, k * TP]
            if not np.isfinite(hk):
                continue
            m_r = np.isfinite(r_um) & (np.abs(h - hk) <= 1.5)
            m_s = np.isfinite(sp) & (np.abs(sp_t - hk) <= 1.5)
            rows_i.append(i)
            rows_k.append(k)
            y_speed.append(float(np.median(sp[m_s])) if m_s.any() else np.nan)
            y_radius.append(float(np.mean(r_um[m_r])) if m_r.any() else np.nan)
    rows_i, rows_k = np.array(rows_i), np.array(rows_k)
    y_speed, y_radius = np.array(y_speed), np.array(y_radius)
    pos = {int(e): j for j, e in enumerate(sorted(set(rows_i.tolist())))}
    row_emb = np.array([pos[int(e)] for e in rows_i])
    folds_all = ue.kfold(len(meta["vids"]), 5, ue.FOLD_SEED)
    f_rows = [(np.where(np.isin(row_emb, tr))[0], np.where(np.isin(row_emb, te))[0]) for tr, te in folds_all]
    toks, missing = {}, []
    for key in BASE_KEYS + [k for k in a.extra.split(",") if k]:
        pth = os.path.join(PROJ, "work", "f13", "strict_feats", f"{key}.npz")
        if os.path.exists(pth):
            toks[key] = np.load(pth)["nantes_tok"].astype(np.float32)
        else:
            missing.append(key)
    for key, name in EXT.items():
        toks[key] = np.load(os.path.join(PROJ, "work", "f13", "ext_feats", f"{name}.npz"))["nantes_tok"].astype(np.float32)
    toks["timing_only"] = None
    print(f"[f16f] read-out rows: {len(rows_i)} tubelets from {len(pos)} embryos (QC-pass); speed targets {int(np.isfinite(y_speed).sum())}, "
          f"radius targets {int(np.isfinite(y_radius).sum())}; arms {len(toks)}; missing strict_feats: {missing}", flush=True)
    preds, R = {}, dict(n_tubelets=int(len(rows_i)), n_embryos=int(len(pos)), n_speed=int(np.isfinite(y_speed).sum()),
                        n_radius=int(np.isfinite(y_radius).sum()), models={})
    t0 = time.time()
    for key, tok in toks.items():
        X = np.stack([np.arange(NT, dtype=np.float32)[rows_k], np.nan_to_num(hours[rows_i, rows_k * TP])], 1) if tok is None else tok[rows_i, rows_k]
        preds[key] = {}
        R["models"][key] = {}
        for tname, y in (("speed", y_speed), ("radius", y_radius)):
            ok = np.isfinite(y)
            if ok.sum() < 50:
                continue
            Xo, yo = X[ok], y[ok]
            fo = [(np.intersect1d(tr, np.where(ok)[0]), np.intersect1d(te, np.where(ok)[0])) for tr, te in f_rows]
            fo = [(np.searchsorted(np.where(ok)[0], tr_), np.searchsorted(np.where(ok)[0], te_)) for tr_, te_ in fo]
            oof, _ = ue.nested_ridge(Xo, yo, fo)
            r_, ci = ue.cluster_bootstrap_ci(yo, oof, row_emb[ok], "r")
            preds[key][tname] = dict(pred=oof, y=yo, emb=row_emb[ok])
            R["models"][key][tname] = dict(r=float(r_), ci=[float(ci[0]), float(ci[1])], n=int(ok.sum()))
            print(f"  {key:28s} {tname:7s}: r = {r_:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] (n = {int(ok.sum())})", flush=True)
    # 60k three-seed out-of-fold ensemble + seed spread
    k60 = [k for k in BASE_KEYS if "60k_s" in k and k in preds]
    R["ens60k"] = {}
    for tname in ("speed", "radius"):
        if all(tname in preds[k] for k in k60):
            rs = [R["models"][k][tname]["r"] for k in k60]
            y = preds[k60[0]][tname]["y"]
            assert all(np.allclose(preds[k][tname]["y"], y) for k in k60)
            ens = np.mean([preds[k][tname]["pred"] for k in k60], 0)
            r_, ci = ue.cluster_bootstrap_ci(y, ens, preds[k60[0]][tname]["emb"], "r")
            R["ens60k"][tname] = dict(r=float(r_), ci=[float(ci[0]), float(ci[1])], seed_r=rs, r_mean=float(np.mean(rs)), r_min=float(np.min(rs)), r_max=float(np.max(rs)))
            print(f"  {'ours 60k ensemble':28s} {tname:7s}: r = {r_:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  seeds {np.round(rs, 3).tolist()}", flush=True)
    # paired tests: every arm vs the 60k ensemble (and vs 20k for continuity with the paper)
    R["paired"] = {}
    for key in preds:
        R["paired"][key] = {}
        for tname in ("speed", "radius"):
            if tname not in preds[key] or tname not in R["ens60k"] or key in k60:
                continue
            y = preds[key][tname]["y"]
            emb = preds[key][tname]["emb"]
            ens = np.mean([preds[k][tname]["pred"] for k in k60], 0)
            d_, p_, _ = ue.cluster_paired_test(y, ens, preds[key][tname]["pred"], emb, "r")
            R["paired"][key][tname] = dict(diff_ens_minus_arm=float(d_), p=float(p_))
    for key in preds:
        if key in k60 or "speed" not in preds[key] or "speed" not in preds.get("f12c_phys_dyn_20k", {}):
            continue
        a_ = preds["f12c_phys_dyn_20k"]["speed"]
        if key == "f12c_phys_dyn_20k" or len(a_["y"]) != len(preds[key]["speed"]["y"]):
            continue
        d_, p_, _ = ue.cluster_paired_test(a_["y"], a_["pred"], preds[key]["speed"]["pred"], a_["emb"], "r")
        R["paired"].setdefault(key, {})["speed_vs_20k"] = dict(diff_20k_minus_arm=float(d_), p=float(p_))
    json.dump(R, open(os.path.join(RES, "expA_readout.json"), "w"), indent=1, default=float)
    print(f"[f16f] wrote {RES}/expA_readout.json ({time.time() - t0:.0f}s)", flush=True)
    print("F16F-EXPA-DONE", flush=True)


if __name__ == "__main__":
    main()
