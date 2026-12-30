#!/usr/bin/env python
"""step_f12e_cut_eval.py -- causal-pretraining mechanism experiment (step-F12e, 2026-12-22).

Does the transductive inflation of the 60k phys+dyn model come from the >48 h FUTURE frames it saw during pretraining
(the downstream embryos' blastocyst appearance), or from having seen the embryos' own <=48 h frames?
Arms (60k steps, seed 0, phys+dyn, one protocol, full n, OOF over the downstream folds):
  T  f12d_phys_dyn_60k_s0 : transductive split (507/56), all 48 frames             [in-domain number of v3]
  N  nested60k             : fold-K model never saw fold-K embryos, all 48 frames  [strictly unseen]
  A  cut48                 : transductive split, --cut-hours 48: NO frame > 48 h for ANY embryo
  B  nestedcut48           : fold-K model never saw fold-K embryos AND --cut-hours 48
Read-outs (tB MAE / by-112h AUC, <=36 h and <=48 h; embryo bootstrap CI + paired tests for every pair):
  inflation_full = T - N        inflation_cut = A - B        DiD = inflation_full - inflation_cut
  cost of truncation on unseen embryos = B - N        future-frame effect in-domain = A - T
Run (GPU): python -I scripts/step_f12e_cut_eval.py [--seed 0] [--cut 48]
  -> results/f12d/table_f12e_cut[_selftest]_s{seed}.csv, work/f12d/cut_eval{TAG}_s{seed}.json   (seed 0 was first written as table_f12e_cut.csv)
  (+ caches work/f14/feats_nestedcut{CUT}_f{K}_s{seed}.npz, work/f14/feats_f12d_cut{CUT}_60k_s{seed}.npz,
   work/f13/strict_feats/f12d_cut{CUT}_60k_s{seed}_60k.npz  so arm A drops into step_f15_unified_eval.load_internal)
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import rankdata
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
ap.add_argument("--cut", type=int, default=48, help="must match the CUT used for training (slurm_f12d_cut*.sh)")
ap.add_argument("--boot", type=int, default=5000, help="bootstrap resamples for the difference-in-differences")
ap.add_argument("--selftest", action="store_true", help="plumbing check on EXISTING models: A:=transductive 60k s0, B:=nested 60k "
                                                     "(so inflation_cut == inflation_full and DiD == 0 exactly); writes *_selftest.*")
a = ap.parse_args()
t0 = time.time()
e = load_mod("e", "step_f15_unified_eval.py")
f14 = load_mod("f14", "step_f14_downstream_suite.py")
st = load_mod("st", "step_f13_stats.py")
OUTD = os.path.join(PROJ, "results", "f12d")
os.makedirs(OUTD, exist_ok=True)
S, CUT = a.seed, a.cut
TAG = f"_cut{CUT}_s{S}" + ("_selftest" if a.selftest else "")
SUF = "_selftest" if a.selftest else ""
HS = [36.0, 48.0]
T_KEY = f"f12d_phys_dyn_60k_s{S}_60k"
A_KEY = f"f12d_cut{CUT}_60k_s{S}_60k"
A_DIR, A_TAG = f"f12d_cut{CUT}_60k_s{S}", f"f12d_cut{CUT}_60k_s{S}"
B_DIR = f"f12d_nestedcut{CUT}_f{{K}}_s{S}"
B_FE = f"feats_nestedcut{CUT}_f{{K}}_s{S}.npz"
N_DIR, N_TAG = f"f12d_nested_f{{K}}_s{S}", f"feats_nested_f{{K}}_s{S}"
if a.selftest:
    A_DIR, A_TAG, A_KEY = f"f12d_phys_dyn_60k_s{S}", f"f12d_60k_s{S}", T_KEY
    B_DIR, B_FE = N_DIR, N_TAG + ".npz"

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


# ---- features ---------------------------------------------------------------------------------------
def cache_nested(dirpat, featpat, horizons):
    """Per-fold model features (strict causal, f14.encode_strict_H); computes and caches what is missing."""
    feats = {}
    for K in range(5):
        rel = os.path.join(PROJ, "work", dirpat.format(K=K), "mae_last.pt")
        cp = os.path.join(PROJ, "work", "f14", featpat.format(K=K))
        if os.path.exists(cp):
            z = np.load(cp)
            if all(f"h{int(H)}" in z.files for H in horizons):
                feats[K] = {H: z[f"h{int(H)}"].astype(np.float32) for H in horizons}
                continue
        if not os.path.exists(rel):
            print(f"  [missing] {rel}", flush=True)
            continue
        m = f14.load_arm(rel, dev)
        feats[K] = {H: f14.encode_strict_H(m, vid, hours, H, dev).astype(np.float32) for H in horizons}
        del m
        torch.cuda.empty_cache()
        np.savez_compressed(cp, **{f"h{int(H)}": feats[K][H] for H in horizons})
        print(f"  {featpat.format(K=K)}: {feats[K][48.0].shape} ({time.time()-t0:.0f}s)", flush=True)
    return feats


feats_N = cache_nested(N_DIR, N_TAG + ".npz", HS)
assert len(feats_N) == 5, f"nested (all 48 frames) models missing: {N_DIR}"
feats_B = cache_nested(B_DIR, B_FE, HS)
assert len(feats_B) == 5, f"nested+cut models missing: {B_DIR}"

cp_A = os.path.join(PROJ, "work", "f14", f"feats_{A_TAG}.npz")
ck_A = os.path.join(PROJ, "work", A_DIR, "mae_last.pt")
assert os.path.exists(ck_A), f"cut model missing: {ck_A}"
if os.path.exists(cp_A):
    z = np.load(cp_A)
    feats_A = {H: z[f"h{int(H)}"].astype(np.float32) for H in HS}
else:
    m = f14.load_arm(ck_A, dev)
    hz = {f"h{int(H)}": f14.encode_strict_H(m, vid, hours, H, dev).astype(np.float32) for H in f14.HORIZONS}
    del m
    torch.cuda.empty_cache()
    np.savez_compressed(cp_A, **hz)
    feats_A = {H: hz[f"h{int(H)}"] for H in HS}
    print(f"  {A_TAG}: strict horizon features {sorted(hz)} ({time.time()-t0:.0f}s)", flush=True)
cp_sA = os.path.join(PROJ, "work", "f13", "strict_feats", f"{A_KEY}.npz")
if not os.path.exists(cp_sA):                                             # unified-eval cache (s48 + appearance + oocytor tokens)
    d0 = st.extract_internal_strict(os.path.join("work", A_DIR, "mae_last.pt"), False, vid,
                                    torch.as_tensor(hours, dtype=torch.float32), np.load(os.path.join(PROJ, "work", "f12c", "oocytor48.npz"))["x"], dev)
    if d0 is not None:
        np.savez_compressed(cp_sA, **d0)
        print(f"  strict_feats/{A_KEY}.npz: {sorted(d0)} ({time.time()-t0:.0f}s)", flush=True)
print(f"[f12e] features ready ({time.time()-t0:.0f}s)", flush=True)


# ---- one protocol ------------------------------------------------------------------------------------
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


def oof_nested(feats):
    return {H: (nested_ridge_X([feats[K][H][idx_tb] for K in range(5)], y_tb_np, folds_tb)[0],
                nested_logreg_X([feats[K][H][idx_b112] for K in range(5)], y_b112, folds_b112)[0]) for H in HS}


def oof_single(XH):
    oof = {}
    for H in HS:
        X = np.nan_to_num(np.asarray(XH[H], np.float64))
        p_tb, _ = e.nested_ridge(X[idx_tb], y_tb_np, folds_tb)
        p_b, _ = e.nested_logreg(X[idx_b112], y_b112, folds_b112)
        oof[H] = (p_tb, p_b)
    return oof


oof = {"nestedcut48": oof_nested(feats_B), "nested60k": oof_nested(feats_N), "cut48": oof_single(feats_A)}
# 'patchwork' control for the nested+cut models: every embryo encoded by the model that held it out
hold_model = np.zeros(N, int)
for K, (_, te) in enumerate(folds_all):
    hold_model[te] = K
oof["nestedcut48_patch"] = {}
for H in HS:
    Xp = np.stack([feats_B[int(hold_model[i])][H][i] for i in range(N)]).astype(np.float64)
    oof["nestedcut48_patch"][H] = (e.nested_ridge(Xp[idx_tb], y_tb_np, folds_tb)[0], e.nested_logreg(Xp[idx_b112], y_b112, folds_b112)[0])
print(f"[f12e] cut-arm OOFs ready ({time.time()-t0:.0f}s)", flush=True)

clin = {}
for k in [T_KEY] + [f"f12d_phys_dyn_60k_s{s}_60k" for s in (0, 1, 2) if s != S] + ["f12c_phys_dyn_20k"]:
    arm = e.load_internal(k, k)
    clin[k] = {H: np.nan_to_num(arm.clin[H].astype(np.float64)) for H in HS}
ext = {}
for name in e.EXT_NAMES:
    ext.update(e.load_external(name, np.asarray(hours, np.float32)))
REFS = ["dinov2_base_f0", "dinov2_base_7max", "vit_mae_base_f0", "videomae_base_f0_tub", "videomae_base_7mean_tub"]
for k in REFS:
    if k in ext:
        clin[k] = {H: np.nan_to_num(ext[k].clin[H].astype(np.float64)) for H in HS}
clin["morpho"] = {H: e.build_morpho(meta, H).astype(np.float64) for H in HS}
for k, XH in clin.items():
    oof[k] = oof_single(XH)
SEEDS60 = [f"f12d_phys_dyn_60k_s{s}_60k" for s in (0, 1, 2)]
oof["ens60k"] = {H: (np.mean([oof[k][H][0] for k in SEEDS60], 0), np.mean([oof[k][H][1] for k in SEEDS60], 0)) for H in HS}
print(f"[f12e] reference OOFs ready ({time.time()-t0:.0f}s)", flush=True)


# ---- metrics, paired tests ------------------------------------------------------------------------
def mae(p):
    return float(np.mean(np.abs(p - y_tb_np)))


def auc(p):
    return float(e.roc_auc_score(y_b_np, p))


rows, tests = [], []
ARMS = ["cut48", "nestedcut48", "nestedcut48_patch", T_KEY, "nested60k", "ens60k"] + [k for k in SEEDS60 if k != T_KEY] + \
        ["f12c_phys_dyn_20k"] + REFS + ["morpho"]
print("\n=== one protocol, full n (tB 468 / by-112h 516) ===")
for k in ARMS:
    for H in HS:
        mt, ci_t = e.cluster_bootstrap_ci(y_tb_np, oof[k][H][0], np.arange(len(y_tb_np)), "mae")
        ma, ci_a = e.cluster_bootstrap_ci(y_b_np, oof[k][H][1], np.arange(len(y_b_np)), "auc")
        rows.append(dict(arm=k, H=int(H), tb=mt, tb_lo=ci_t[0], tb_hi=ci_t[1], auc=ma, auc_lo=ci_a[0], auc_hi=ci_a[1]))
    r = [x for x in rows if x["arm"] == k]
    print(f"  {k:26s} 36h tB {r[0]['tb']:.3f} [{r[0]['tb_lo']:.2f},{r[0]['tb_hi']:.2f}] AUC {r[0]['auc']:.3f} [{r[0]['auc_lo']:.3f},{r[0]['auc_hi']:.3f}] | "
          f"48h tB {r[1]['tb']:.3f} [{r[1]['tb_lo']:.2f},{r[1]['tb_hi']:.2f}] AUC {r[1]['auc']:.3f} [{r[1]['auc_lo']:.3f},{r[1]['auc_hi']:.3f}]", flush=True)
print(f"    constant baseline: tB MAE {np.mean(np.abs(y_tb_np - y_tb_np.mean())):.3f} h")
print("\n=== paired (cand - ref): dtB negative / dAUC positive = cand better ===")
for cand in ("cut48", "nestedcut48", "nestedcut48_patch"):
    for ref in ARMS:
        if ref == cand:
            continue
        for H in HS:
            d_tb, p_tb, _ = e.cluster_paired_test(y_tb_np, oof[cand][H][0], oof[ref][H][0], np.arange(len(idx_tb)), "mae")
            d_auc, p_auc, ci = e.delong_paired_p(y_b_np, oof[cand][H][1], oof[ref][H][1])
            tests.append(dict(cand=cand, ref=ref, H=int(H), dtB=float(d_tb), p_tb=float(p_tb), dAUC=float(d_auc), p_auc=float(p_auc),
                              dAUC_ci_lo=float(ci[0]), dAUC_ci_hi=float(ci[1])))
            print(f"    {cand:18s} vs {ref:26s} H<={int(H)}: dtB {d_tb:+.3f} (p={p_tb:.3f}) | dAUC {d_auc:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] (p={p_auc:.3f})", flush=True)


# ---- the mechanism: inflation with and without future frames (embryo bootstrap over the same resamples) --------
def auc_rank(yb, p):
    r = rankdata(p)
    n1 = yb.sum()
    return (r[yb].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yb) - n1))


def did_block(kind, H):
    """All quantities are computed on an error-like scale (MAE, or -AUC) so every block reads the same way:
      inflation_full = N - T            > 0 : transductive (seen embryos) is better               [= T - N in AUC units]
      inflation_cut  = B - A            > 0 : seen embryos still better under truncation            [= A - B in AUC units]
      did            = inflation_full - inflation_cut   > 0 : truncation removed part of the inflation
      cost_trunc_unseen = B - N         > 0 : truncation hurts strictly unseen embryos              [= N - B in AUC units]
      future_effect_indomain = A - T    > 0 : the >H future frames helped the in-domain number      [= T - A in AUC units]
    Embryo bootstrap over the same resamples for all four arms."""
    keys = (T_KEY, "nested60k", "cut48", "nestedcut48")
    if kind == "mae":
        yb = y_tb_np
        P = [np.abs(oof[k][H][0] - yb) for k in keys]
        stat = lambda m, i: m[i].mean(1)
    else:
        yb = y_b_np.astype(bool)
        P = [oof[k][H][1] for k in keys]
        stat = lambda m, i: -np.array([auc_rank(yb[j], m[j]) for j in i])   # resample labels AND predictions together
    n = len(yb)
    rng = np.random.default_rng(7)
    draws = rng.integers(0, n, size=(a.boot, n))
    v = [stat(m, draws) for m in P]                                        # each (boot,)
    vf = [float(stat(m, np.arange(n)[None, :])[0]) for m in P]            # point estimates on the full sample
    combos = {
        "inflation_full": (v[1] - v[0], vf[1] - vf[0]),
        "inflation_cut": (v[3] - v[2], vf[3] - vf[2]),
        "did": ((v[1] - v[0]) - (v[3] - v[2]), (vf[1] - vf[0]) - (vf[3] - vf[2])),
        "cost_trunc_unseen": (v[3] - v[1], vf[3] - vf[1]),
        "future_effect_indomain": (v[2] - v[0], vf[2] - vf[0]),
    }
    # e = -AUC, and e_N - e_T = AUC_T - AUC_N: the AUC block already comes out in AUC units with the same "> 0" reading
    out = {}
    for name, (d, pt) in combos.items():
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[name] = dict(point=float(pt), lo=float(lo), hi=float(hi),
                         p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    return out


did = {kind: {str(int(H)): did_block(kind, H) for H in HS} for kind in ("mae", "auc")}
print(f"\n=== mechanism (embryo bootstrap, B={a.boot}; every quantity > 0 = the arm that saw more is better) ===")
for kind, lab in (("mae", "tB MAE (h)"), ("auc", "by-112h AUC")):
    for H in HS:
        d = did[kind][str(int(H))]

        def s(k_):
            return f"{d[k_]['point']:+.3f} [{d[k_]['lo']:+.3f},{d[k_]['hi']:+.3f}] p={d[k_]['p']:.3f}"
        print(f"  {lab:12s} H<={int(H)}: inflation_full {s('inflation_full')} | inflation_cut {s('inflation_cut')} | "
              f"DiD(full - cut) {s('did')}")
        print(f"  {'':12s}        truncation cost on unseen embryos {s('cost_trunc_unseen')} | future-frame effect in-domain {s('future_effect_indomain')}")
print("  (inflation_cut ~ 0, DiD ~ inflation_full: truncation removes the inflation -> it was the >H FUTURE frames;\n"
      "   inflation_cut ~ inflation_full, DiD ~ 0: truncation does not help -> seeing the embryo's own <=H frames suffices)", flush=True)

# ---- per downstream fold
print("\n=== per downstream fold, tB48 ===")
perfold = []
for K, (tr, te) in enumerate(folds_tb):
    r = dict(fold=K, n_tb=int(len(te)))
    for k in ("cut48", T_KEY, "nested60k", "nestedcut48"):
        r[k] = float(np.mean(np.abs(oof[k][48.0][0][te] - y_tb_np[te])))
    perfold.append(r)
    print(f"  fold {K}: " + "  ".join(f"{k} {r[k]:.3f}" for k in ("cut48", T_KEY, "nested60k", "nestedcut48")), flush=True)

with open(os.path.join(OUTD, f"table_f12e_cut{SUF}_s{S}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
json.dump(dict(rows=rows, tests=tests, did=did, perfold=perfold, seed=S, cut=CUT, boot=a.boot, selftest=bool(a.selftest)),
          open(os.path.join(PROJ, "work", "f12d", f"cut_eval{TAG}.json"), "w"), indent=1, default=float)
print(f"[f12e] wrote {OUTD}/table_f12e_cut{SUF}_s{S}.csv  ({time.time()-t0:.0f}s)", flush=True)
print("F12E-CUT-EVAL-DONE", flush=True)
