#!/usr/bin/env python
"""step_f12d_nested_eval.py -- evaluate the NESTED-pretraining models (work/f12d_nested_f{K}_s{SEED}: fold-K model never saw
the fold-K embryos) under the one protocol: for each downstream fold K the probe is trained on the other four folds' features
from model K and applied to fold K, giving out-of-fold predictions over all 468 / 516 embryos with no transductive exposure.
Compared (paired) with the 86M baselines, morphokinetics, the 20k model and the transductive 60k models, at <=36 h and <=48 h.
Run (GPU): python -I scripts/step_f12d_nested_eval.py [--seed 0]
  -> results/f12d/table_f12d_nested.csv, work/f12d/nested_eval.json
"""
import argparse
import csv
import importlib.util
import json
import re
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(int(os.environ.get("F15_THREADS", "8")))
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
SCRIPTS = os.path.join(PROJ, "scripts")


def load_mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=60000)
ap.add_argument("--cfg", default="physdyn", help="physdyn | reg (nested 2x2 ablation)")
ap.add_argument("--ref-nested", default="", help="comma-separated TAGs of other nested feature sets to add as paired references (e.g. _8000_reg,_20000)")
a = ap.parse_args()
t0 = time.time()
e = load_mod("e", "step_f15_unified_eval.py")
f14 = load_mod("f14", "step_f14_downstream_suite.py")
OUTD = os.path.join(PROJ, "results", "f12d")
os.makedirs(OUTD, exist_ok=True)
TAG = ("" if a.steps == 60000 else f"_{a.steps}") + ("_reg" if a.cfg == "reg" else "")
ARM = ("nested" + ("" if a.steps == 60000 else f"{a.steps//1000}k")) + ("_reg" if a.cfg == "reg" else "")
HS = [36.0, 48.0]

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vid = f14.f12b.Videos()
hours = vid.meta["hours"]
meta = dict(np.load(os.path.join(PROJ, "work", "f12", "meta.npz")))
N = len(meta["vids"])
pnames = [str(p) for p in meta["phase_names"]]
tb_h = np.asarray(meta["phase_start_h"], np.float64)[:, pnames.index("tB")]
t_last = np.asarray(meta["t_last"], np.float64)
idx_tb, idx_b112 = np.where(np.isfinite(tb_h))[0], np.where(t_last >= 112.0)[0]
y_b112 = (np.isfinite(tb_h[idx_b112]) & (tb_h[idx_b112] <= 112.0)).astype(int)
folds_all = e.kfold(N, 5, e.FOLD_SEED)
folds_tb, folds_b112 = e.sub_folds(folds_all, idx_tb), e.sub_folds(folds_all, idx_b112)
y_tb_np, y_b_np = tb_h[idx_tb], y_b112.astype(bool)

# ---- nested features: model K encodes all embryos at <=36 h and <=48 h (strict causal, f14.encode_strict_H)
feats = {}
for K in range(5):
    rel = f"work/f12d_nested_f{K}_s{a.seed}{TAG}/mae_last.pt"
    cp = os.path.join(PROJ, "work", "f14", f"feats_nested_f{K}_s{a.seed}{TAG}.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        feats[K] = {H: z[f"h{int(H)}"].astype(np.float32) for H in HS}
        continue
    if not os.path.exists(os.path.join(PROJ, rel)):
        print(f"  [missing] {rel}", flush=True)
        continue
    m = f14.load_arm(os.path.join(PROJ, rel), dev)
    feats[K] = {H: f14.encode_strict_H(m, vid, hours, H, dev).astype(np.float32) for H in HS}
    del m
    torch.cuda.empty_cache()
    np.savez_compressed(cp, **{f"h{int(H)}": feats[K][H] for H in HS})
    print(f"  nested fold {K}: features {feats[K][48.0].shape} ({time.time()-t0:.0f}s)", flush=True)
assert len(feats) == 5, "nested models missing"


def nested_ridge_X(X_by_fold, y, folds, lams=e.LAMS):
    oof, chosen = np.zeros(len(y)), []
    for K, (tr, te) in enumerate(folds):
        X = np.nan_to_num(X_by_fold[K])
        A, B = e.standard(X[tr], X[te])
        best, best_l = -1e18, lams[0]
        idx = np.arange(len(tr))
        for lam in lams:
            p_in = np.zeros(len(tr))
            for k in range(4):
                va = idx % 4 == k
                p_in[va] = e.ridge_fit(A[~va], y[tr][~va], lam).predict(A[va])
            sc_ = -np.mean(np.abs(p_in - y[tr]))
            if sc_ > best:
                best, best_l = sc_, lam
        oof[te] = e.ridge_fit(A, y[tr], best_l).predict(B)
        chosen.append(float(best_l))
    return oof, chosen


def nested_logreg_X(X_by_fold, y, folds, Cs=e.CS):
    oof, chosen = np.zeros(len(y)), []
    for K, (tr, te) in enumerate(folds):
        X = np.nan_to_num(X_by_fold[K])
        A, B = e.standard(X[tr], X[te])
        best, best_c = -1e18, Cs[0]
        idx = np.arange(len(tr))
        for c in Cs:
            p_in = np.zeros(len(tr))
            for k in range(4):
                va = idx % 4 == k
                p_in[va] = LogisticRegression(C=c, max_iter=3000).fit(A[~va], y[tr][~va]).predict_proba(A[va])[:, 1]
            sc_ = e.roc_auc_score(y[tr], p_in)
            if sc_ > best:
                best, best_c = sc_, c
        oof[te] = LogisticRegression(C=best_c, max_iter=3000).fit(A, y[tr]).predict_proba(B)[:, 1]
        chosen.append(float(best_c))
    return oof, chosen


oof = {ARM: {}}
for H in HS:
    oof[ARM][H] = (nested_ridge_X([feats[K][H][idx_tb] for K in range(5)], y_tb_np, folds_tb)[0],
                           nested_logreg_X([feats[K][H][idx_b112] for K in range(5)], y_b112, folds_b112)[0])
print(f"[nested] OOF ready ({time.time()-t0:.0f}s)", flush=True)

# 'patchwork' control: EVERY embryo is encoded by the model that held it out (row i <- model k(i)), so the probe is trained on
# memorisation-free features as well.  If nested60k were hurt mainly by the seen->unseen feature shift of the training rows,
# the patchwork would recover; if the unseen-embryo features simply carry little signal, it does not.
hold_model = np.zeros(N, int)
for K, (_, te) in enumerate(folds_all):
    hold_model[te] = K
oof[ARM + "_patch"] = {}
for H in HS:
    Xp = np.stack([feats[int(hold_model[i])][H][i] for i in range(N)]).astype(np.float64)
    p_tb, _ = e.nested_ridge(Xp[idx_tb], y_tb_np, folds_tb)
    p_b, _ = e.nested_logreg(Xp[idx_b112], y_b112, folds_b112)
    oof[ARM + "_patch"][H] = (p_tb, p_b)
print("[nested] patchwork OOF ready", flush=True)
REF_NESTED = []
for rt in [x for x in re.split("[,+]", a.ref_nested) if x]:
    fp = [os.path.join(PROJ, "work", "f14", f"feats_nested_f{K}_s{a.seed}{rt}.npz") for K in range(5)]
    if not all(os.path.exists(p) for p in fp):
        print(f"  [skip] ref-nested {rt}: features missing", flush=True)
        continue
    zf = [np.load(p) for p in fp]
    name = "nested" + ("" if rt in ("", "_reg") else rt.lstrip("_").replace("_reg", "")) + ("_reg" if rt.endswith("_reg") else "")
    name = "nested" + ("" if rt.replace("_reg", "") in ("",) else rt.replace("_reg", "").lstrip("_")) + ("_reg" if rt.endswith("_reg") else "")
    oof[name] = {H: (nested_ridge_X([np.nan_to_num(zf[K][f"h{int(H)}"].astype(np.float64)[idx_tb]) for K in range(5)], y_tb_np, folds_tb)[0],
                     nested_logreg_X([np.nan_to_num(zf[K][f"h{int(H)}"].astype(np.float64)[idx_b112]) for K in range(5)], y_b112, folds_b112)[0]) for H in HS}
    REF_NESTED.append(name)
    r = [(float(np.mean(np.abs(oof[name][H][0] - y_tb_np))), float(e.roc_auc_score(y_b_np, oof[name][H][1]))) for H in HS]
    print(f"  ref-nested {name:16s} 36h tB {r[0][0]:.3f} AUC {r[0][1]:.3f} | 48h tB {r[1][0]:.3f} AUC {r[1][1]:.3f}", flush=True)

# ---- reference arms (standard one-protocol OOFs)
hours_np = np.asarray(meta["hours"], np.float32)
clin = {}
SEEDS60 = [f"f12d_phys_dyn_60k_s{S}_60k" for S in (0, 1, 2)]
for k in SEEDS60 + ["f12c_phys_dyn_20k"]:
    arm = e.load_internal(k, k)
    clin[k] = {H: np.nan_to_num(arm.clin[H].astype(np.float64)) for H in HS}
ext = {}
for name in e.EXT_NAMES:
    ext.update(e.load_external(name, hours_np))
REFS = ["dinov2_base_f0", "dinov2_base_7max", "vit_mae_base_f0", "videomae_base_f0_tub", "videomae_base_7mean_tub"]
for k in REFS:
    if k in ext:
        clin[k] = {H: np.nan_to_num(ext[k].clin[H].astype(np.float64)) for H in HS}
clin["morpho"] = {H: e.build_morpho(meta, H).astype(np.float64) for H in HS}
for k, XH in clin.items():
    oof[k] = {}
    for H in HS:
        p_tb, _ = e.nested_ridge(XH[H][idx_tb], y_tb_np, folds_tb)
        p_b, _ = e.nested_logreg(XH[H][idx_b112], y_b112, folds_b112)
        oof[k][H] = (p_tb, p_b)
oof["ens60k"] = {H: (np.mean([oof[k][H][0] for k in SEEDS60], 0), np.mean([oof[k][H][1] for k in SEEDS60], 0)) for H in HS}
print(f"[nested] reference OOFs ready ({time.time()-t0:.0f}s)", flush=True)


def met(y, p, kind):
    pt, ci = e.cluster_bootstrap_ci(y, p, np.arange(len(y)), kind)
    return float(pt), [float(ci[0]), float(ci[1])]


rows, tests = [], []
ARMS = [ARM, ARM + "_patch"] + REF_NESTED + ["ens60k"] + SEEDS60 + ["f12c_phys_dyn_20k"] + REFS + ["morpho"]
print("\n=== one protocol, full n (tB 468 / by-112h 516) ===")
for k in ARMS:
    for H in HS:
        mae, mae_ci = met(y_tb_np, oof[k][H][0], "mae")
        auc, auc_ci = met(y_b_np, oof[k][H][1], "auc")
        rows.append(dict(arm=k, H=int(H), tb=mae, tb_lo=mae_ci[0], tb_hi=mae_ci[1], auc=auc, auc_lo=auc_ci[0], auc_hi=auc_ci[1]))
    r = [x for x in rows if x["arm"] == k]
    print(f"  {k:28s} 36h tB {r[0]['tb']:.3f} [{r[0]['tb_lo']:.2f},{r[0]['tb_hi']:.2f}] AUC {r[0]['auc']:.3f} [{r[0]['auc_lo']:.3f},{r[0]['auc_hi']:.3f}] | "
          f"48h tB {r[1]['tb']:.3f} [{r[1]['tb_lo']:.2f},{r[1]['tb_hi']:.2f}] AUC {r[1]['auc']:.3f} [{r[1]['auc_lo']:.3f},{r[1]['auc_hi']:.3f}]", flush=True)
for cand in (ARM, ARM + "_patch"):
    for ref in [r for r in ARMS if r != cand and (r in REF_NESTED or not r.startswith("nested"))]:
        for H in HS:
            d_tb, p_tb, _ = e.cluster_paired_test(y_tb_np, oof[cand][H][0], oof[ref][H][0], np.arange(len(idx_tb)), "mae")
            d_auc, p_auc, ci = e.delong_paired_p(y_b_np, oof[cand][H][1], oof[ref][H][1])
            tests.append(dict(cand=cand, ref=ref, H=int(H), dtB=float(d_tb), p_tb=float(p_tb), dAUC=float(d_auc), p_auc=float(p_auc), dAUC_ci_lo=float(ci[0]), dAUC_ci_hi=float(ci[1])))
            print(f"    {cand} vs {ref:24s} H<={int(H)}: dtB {d_tb:+.3f} (p={p_tb:.3f}) | dAUC {d_auc:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] (p={p_auc:.3f})", flush=True)
for H in HS:   # constant baseline for reference
    print(f"    constant baseline: tB MAE {np.mean(np.abs(y_tb_np - y_tb_np.mean())):.3f} h", flush=True)
    break

# ---- per-fold consistency of the nested model
print(f"\n=== {ARM} per downstream fold ===")
perfold = []
for K, (tr, te) in enumerate(folds_tb):
    m = float(np.mean(np.abs(oof[ARM][48.0][0][te] - y_tb_np[te])))
    perfold.append(dict(fold=K, n_tb=int(len(te)), tb=m))
    print(f"  fold {K}: tB48 MAE {m:.3f} (n={len(te)})", flush=True)

with open(os.path.join(OUTD, "table_f12d_nested.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
json.dump(dict(rows=rows, tests=tests, perfold=perfold, seed=a.seed, steps=a.steps), open(os.path.join(PROJ, "work", "f12d", f"nested_eval{TAG}_s{a.seed}.json"), "w"), indent=1, default=float)
print(f"[nested] wrote {OUTD}  ({time.time()-t0:.0f}s)", flush=True)
print("NESTED-EVAL-DONE", flush=True)
