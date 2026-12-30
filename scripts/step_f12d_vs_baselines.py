#!/usr/bin/env python
"""step_f12d_vs_baselines.py -- position the 60k-step models (f12d, 3 seeds) against the paper's external 86M baselines,
morphokinetics and the paper's 20k model under ONE protocol, along the causal horizons 24-72 h.
Horizon features for the 60k checkpoints are encoded with step_f14_downstream_suite.encode_strict_H (strict causal,
zero future frames) and cached in work/f14/feats_f12d_60k_s{S}.npz (same format as feats_ours_20k.npz).
Run (GPU): python -I scripts/step_f12d_vs_baselines.py
  -> results/f12d/table_f12d_vs_baselines.csv, table_f12d_paired.csv, work/f12d/vs_baselines.json
"""
import csv
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(int(os.environ.get("F15_THREADS", "8")))
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
SCRIPTS = os.path.join(PROJ, "scripts")


def load_mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


t0 = time.time()
e = load_mod("e", "step_f15_unified_eval.py")            # one protocol: folds, probes, paired tests
f14 = load_mod("f14", "step_f14_downstream_suite.py")    # load_arm + encode_strict_H
OUTD = os.path.join(PROJ, "results", "f12d")
os.makedirs(OUTD, exist_ok=True)
SEEDS = (0, 1, 2)
FAMS = [("60k", 60000, (0, 1, 2)), ("100k", 100000, (0, 1, 2)), ("20k", 20000, (1, 2))]      # annealed finals; 20k seed 0 = the paper's run
OURS = {f"f12d_phys_dyn_{fam}_s{S}_{fam}": f"work/f12d_phys_dyn_{fam}_s{S}/mae_last.pt" for fam, _, seeds in FAMS for S in seeds}
PAPER = "f12c_phys_dyn_20k"
EXT = ["dinov2_base_f0", "dinov2_base_7max", "vit_mae_base_f0", "vit_mae_base_7mean", "videomae_base_f0_tub", "videomae_base_7mean_tub"]
HS = [24.0, 36.0, 48.0, 60.0, 72.0]

# ---- data / folds: identical to the one protocol
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vid = f14.f12b.Videos()
meta = dict(np.load(os.path.join(PROJ, "work", "f12", "meta.npz")))
N = len(meta["vids"])
hours = np.asarray(meta["hours"], np.float32)
pnames = [str(p) for p in meta["phase_names"]]
tb_h = np.asarray(meta["phase_start_h"], np.float64)[:, pnames.index("tB")]
t_last = np.asarray(meta["t_last"], np.float64)
idx_tb, idx_b112 = np.where(np.isfinite(tb_h))[0], np.where(t_last >= 112.0)[0]
y_b112 = (np.isfinite(tb_h[idx_b112]) & (tb_h[idx_b112] <= 112.0)).astype(int)
folds_all = e.kfold(N, 5, e.FOLD_SEED)
folds_tb, folds_b112 = e.sub_folds(folds_all, idx_tb), e.sub_folds(folds_all, idx_b112)
y_tb_np, y_b_np = tb_h[idx_tb], y_b112.astype(bool)
print(f"[f12d-vs] n_tb={len(idx_tb)} n_b112={len(idx_b112)}  ({time.time()-t0:.0f}s)", flush=True)

# ---- per-horizon features
clin = {}
for key, rel in OURS.items():
    fam, S = key.split("_")[3], int(key.split("_s")[-1][:1])
    cp = os.path.join(PROJ, "work", "f14", f"feats_f12d_{fam}_s{S}.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        clin[key] = {H: z[f"h{int(H)}"].astype(np.float32) for H in HS}
        continue
    model = f14.load_arm(os.path.join(PROJ, OURS[key]), dev)
    clin[key] = {}
    for H in HS:
        clin[key][H] = f14.encode_strict_H(model, vid, hours, H, dev).astype(np.float32)
        print(f"  {key}: strict <= {H:.0f} h features ({time.time()-t0:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    np.savez_compressed(cp, **{f"h{int(H)}": clin[key][H] for H in HS})
z = np.load(os.path.join(PROJ, "work", "f14", "feats_ours_20k.npz"))
clin[PAPER] = {H: z[f"h{int(H)}"].astype(np.float32) for H in HS}
ext_arms = {}
for name in e.EXT_NAMES:
    ext_arms.update(e.load_external(name, hours))
for k in EXT:
    if k in ext_arms and all(H in ext_arms[k].clin for H in HS):
        clin[k] = {H: ext_arms[k].clin[H] for H in HS}
morpho = {H: e.build_morpho(meta, H).astype(np.float64) for H in HS}
print(f"[f12d-vs] arms: {list(clin)} + morpho  ({time.time()-t0:.0f}s)", flush=True)

# ---- one protocol along horizons
oof, res = {}, {}


def metrics(H, p_tb, p_b):
    mae, mae_ci = e.cluster_bootstrap_ci(y_tb_np, p_tb, np.arange(len(idx_tb)), "mae")
    auc, auc_ci = e.cluster_bootstrap_ci(y_b_np, p_b, np.arange(len(idx_b112)), "auc")
    return dict(tb=float(mae), tb_ci=mae_ci, auc=float(auc), auc_ci=auc_ci)


def run(key, X_H):
    res[key], oof[key] = {}, {}
    for H in HS:
        X = np.nan_to_num(X_H[H].astype(np.float64))
        p_tb, _ = e.nested_ridge(X[idx_tb], y_tb_np, folds_tb)
        p_b, _ = e.nested_logreg(X[idx_b112], y_b112, folds_b112)
        oof[key][H] = (p_tb, p_b)
        res[key][str(int(H))] = metrics(H, p_tb, p_b)
    print(f"  {key:28s} | tB36 {res[key]['36']['tb']:.3f} AUC36 {res[key]['36']['auc']:.3f} | tB48 {res[key]['48']['tb']:.3f} "
          f"AUC48 {res[key]['48']['auc']:.3f}  ({time.time()-t0:.0f}s)", flush=True)


for key, XH in clin.items():
    run(key, XH)
run("morpho", morpho)
ENS = {}
for label, ks in (("ens20k", [PAPER] + [f"f12d_phys_dyn_20k_s{S}_20k" for S in (1, 2)]), ("ens60k", [k for k in OURS if "_60k_" in k]),
                  ("ens100k", [k for k in OURS if "_100k_" in k])):
    ks = [k for k in ks if k in oof]
    if len(ks) < 2:
        continue
    ENS[label] = ks
    oof[label] = {H: (np.mean([oof[k][H][0] for k in ks], 0), np.mean([oof[k][H][1] for k in ks], 0)) for H in HS}
    res[label] = {str(int(H)): metrics(H, *oof[label][H]) for H in HS}
    print(f"  {label:28s} | tB36 {res[label]['36']['tb']:.3f} AUC36 {res[label]['36']['auc']:.3f} | tB48 {res[label]['48']['tb']:.3f} AUC48 {res[label]['48']['auc']:.3f}", flush=True)

# ---- paired tests at the two headline horizons (d = candidate - reference; dtB > 0 = worse, dAUC > 0 = better)
REFS = [PAPER] + [k for k in EXT if k in oof] + ["morpho", "ens60k"]
tests = []
for cand in list(OURS) + list(ENS):
    for ref in REFS:
        if cand == ref:
            continue
        for H in (36.0, 48.0):
            d_tb, p_tb, _ = e.cluster_paired_test(y_tb_np, oof[cand][H][0], oof[ref][H][0], np.arange(len(idx_tb)), "mae")
            d_auc, p_auc, ci = e.delong_paired_p(y_b_np, oof[cand][H][1], oof[ref][H][1])
            tests.append(dict(cand=cand, ref=ref, H=int(H), dtB=float(d_tb), p_tb=float(p_tb), dAUC=float(d_auc), p_auc=float(p_auc),
                              dAUC_ci_lo=float(ci[0]), dAUC_ci_hi=float(ci[1])))
    print(f"  paired {cand} done ({time.time()-t0:.0f}s)", flush=True)

# ---- tables
with open(os.path.join(OUTD, "table_f12d_vs_baselines.csv"), "w", newline="") as f:
    cols = ["arm"] + [f"tB{int(H)}" for H in HS] + [f"AUC{int(H)}" for H in HS]
    w = csv.writer(f)
    w.writerow(cols)
    for key in [PAPER] + [k for k in EXT if k in res] + list(OURS) + list(ENS) + ["morpho"]:
        w.writerow([key] + [f"{res[key][str(int(H))]['tb']:.3f}" for H in HS] + [f"{res[key][str(int(H))]['auc']:.3f}" for H in HS])
with open(os.path.join(OUTD, "table_f12d_paired.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(tests[0].keys()))
    w.writeheader()
    w.writerows(tests)
json.dump(dict(res=res, tests=tests, n=dict(tb=len(idx_tb), b112=len(idx_b112))), open(os.path.join(PROJ, "work", "f12d", "vs_baselines.json"), "w"),
          indent=1, default=float)
print(f"[f12d-vs] wrote {OUTD}  ({time.time()-t0:.0f}s)", flush=True)
print("F12D-VS-DONE", flush=True)
