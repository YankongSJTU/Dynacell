#!/usr/bin/env python
"""step_f12e_honest_downstream.py -- clinical read-outs of the NESTED-pretraining models under the leak-free protocol
(step-F12e; fold-K model encodes fold K, the probe is trained on the other folds' features of the same model, so every
embryo is encoded by a model that never saw it):
  nested60k   : fold held out, all 48 frames          (work/f12d_nested_f{K}_s{S})
  nestedcut48 : fold held out AND --cut-hours 48      (work/f12d_nestedcut48_f{K}_s{S})
Endpoints: strict horizons 24/36/48/60/72 h -> tB MAE and blastulation-by-112 h AUC (embryo-bootstrap CIs; paired vs the
86M baselines, morphokinetics, the 20k model, the transductive 60k model and the transductive cut model); few-shot tB
(10/25/50 % of the training labels, 15 subsamples, nested lambda) under the same nested protocol; KM tertiles + log-rank
and decision curves (ours / morphokinetics / inner-fold late fusion) at 48 h from the nested OOF scores.
Run (GPU): python -I scripts/step_f12e_honest_downstream.py [--seed 0]
  -> results/f12d/table_f12e_honest[_s{S}].csv, work/f12d/honest_eval_s{S}.json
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
ap.add_argument("--cut", type=int, default=48)
a = ap.parse_args()
t0 = time.time()
e = load_mod("e", "step_f15_unified_eval.py")
f14 = load_mod("f14", "step_f14_downstream_suite.py")
OUTD = os.path.join(PROJ, "results", "f12d")
os.makedirs(OUTD, exist_ok=True)
S, CUT = a.seed, a.cut
HS = [24.0, 36.0, 48.0, 60.0, 72.0]
NESTED = {"nested60k": (f"f12d_nested_f{{K}}_s{S}", f"feats_nested_f{{K}}_s{S}.npz"),
          "nestedcut48": (f"f12d_nestedcut{CUT}_f{{K}}_s{S}", f"feats_nestedcut{CUT}_f{{K}}_s{S}.npz")}
T_KEY, A_KEY = f"f12d_phys_dyn_60k_s{S}_60k", f"f12d_cut{CUT}_60k_s{S}"
REF_KEYS = [T_KEY, "f12c_phys_dyn_20k", "dinov2_base_f0", "dinov2_base_7max", "vit_mae_base_f0",
            "videomae_base_f0_tub", "videomae_base_7mean_tub", "morpho", "cut48"]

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


# ---- nested features at every horizon (cache extended in place) ---------------------------------------
def ensure_nested_feats(dirpat, featpat):
    feats = {}
    for K in range(5):
        rel = os.path.join(PROJ, "work", dirpat.format(K=K), "mae_last.pt")
        cp = os.path.join(PROJ, "work", "f14", featpat.format(K=K))
        assert os.path.exists(rel), f"missing {rel}"
        hz = {}
        if os.path.exists(cp):
            z = np.load(cp)
            hz = {k: z[k] for k in z.files}
        if not all(f"h{int(H)}" in hz for H in HS):
            m = f14.load_arm(rel, dev)
            for H in HS:
                if f"h{int(H)}" not in hz:
                    hz[f"h{int(H)}"] = f14.encode_strict_H(m, vid, hours, H, dev).astype(np.float32)
            del m
            torch.cuda.empty_cache()
            np.savez_compressed(cp, **hz)
            print(f"  {featpat.format(K=K)}: horizons {sorted(int(k[1:]) for k in hz)} ({time.time()-t0:.0f}s)", flush=True)
        feats[K] = {H: hz[f"h{int(H)}"].astype(np.float32) for H in HS}
    return feats


FEATS = {k: ensure_nested_feats(*v) for k, v in NESTED.items()}
print(f"[honest] nested features ready ({time.time()-t0:.0f}s)", flush=True)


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


def few_shot_nested(X_by_fold, y, folds, fracs=(0.10, 0.25, 0.50), reps=15):
    """step_f15_unified_eval.few_shot with the fold-K model's features (leak-free at the pretraining level)."""
    out = {}
    for fr in fracs:
        maes = []
        for rep in range(reps):
            rg = np.random.RandomState(100 + rep)                                   # same subsamples as the unified protocol
            oof = np.zeros(len(y))
            for K, (tr, te) in enumerate(folds):
                X = np.nan_to_num(X_by_fold[K])
                sub = rg.choice(tr, size=max(15, int(round(len(tr) * fr))), replace=False)
                A, B = e.standard(X[sub], X[te])
                idx = np.arange(len(sub))
                best, best_l = -1e18, e.LAMS[0]
                for lam in e.LAMS:
                    p_in = np.zeros(len(sub))
                    for k in range(4):
                        va = idx % 4 == k
                        if va.all() or (~va).all():
                            continue
                        p_in[va] = e.ridge_fit(A[~va], y[sub][~va], lam).predict(A[va])
                    sc_ = -np.mean(np.abs(p_in - y[sub]))
                    if sc_ > best:
                        best, best_l = sc_, lam
                oof[te] = e.ridge_fit(A, y[sub], best_l).predict(B)
            maes.append(float(np.mean(np.abs(oof - y))))
        out[str(int(fr * 100))] = dict(mean=float(np.mean(maes)), std=float(np.std(maes)), all=maes)
    return out


def oof_single(XH):
    oof = {}
    for H in HS:
        X = np.nan_to_num(np.asarray(XH[H], np.float64))
        oof[H] = (e.nested_ridge(X[idx_tb], y_tb_np, folds_tb)[0], e.nested_logreg(X[idx_b112], y_b112, folds_b112)[0])
    return oof


oof = {}
for k, F in FEATS.items():
    oof[k] = {H: (nested_ridge_X([F[K][H][idx_tb] for K in range(5)], y_tb_np, folds_tb)[0],
                  nested_logreg_X([F[K][H][idx_b112] for K in range(5)], y_b112, folds_b112)[0]) for H in HS}
    print(f"[honest] {k}: OOF ready ({time.time()-t0:.0f}s)", flush=True)
clin = {}
for k in [T_KEY, "f12c_phys_dyn_20k"]:
    arm = e.load_internal(k, k)
    clin[k] = {H: np.nan_to_num(arm.clin[H].astype(np.float64)) for H in HS}
ext = {}
for name in e.EXT_NAMES:
    ext.update(e.load_external(name, np.asarray(hours, np.float32)))
for k in ["dinov2_base_f0", "dinov2_base_7max", "vit_mae_base_f0", "videomae_base_f0_tub", "videomae_base_7mean_tub"]:
    if k in ext:
        clin[k] = {H: np.nan_to_num(ext[k].clin[H].astype(np.float64)) for H in HS}
clin["morpho"] = {H: e.build_morpho(meta, H).astype(np.float64) for H in HS}
za = np.load(os.path.join(PROJ, "work", "f14", f"feats_f12d_cut{CUT}_60k_s{S}.npz"))
clin["cut48"] = {H: np.nan_to_num(za[f"h{int(H)}"].astype(np.float64)) for H in HS}
for k, XH in clin.items():
    oof[k] = oof_single(XH)
print(f"[honest] reference OOFs ready ({time.time()-t0:.0f}s)", flush=True)


# ---- metrics + paired tests ------------------------------------------------------------------------
rows, tests = [], []
print("\n=== leak-free protocol (nested pretraining), full n (tB 468 / by-112h 516) ===")
for k in list(NESTED) + REF_KEYS:
    for H in HS:
        mt, ci_t = e.cluster_bootstrap_ci(y_tb_np, oof[k][H][0], np.arange(len(y_tb_np)), "mae")
        ma, ci_a = e.cluster_bootstrap_ci(y_b_np, oof[k][H][1], np.arange(len(y_b_np)), "auc")
        rows.append(dict(arm=k, H=int(H), tb=mt, tb_lo=ci_t[0], tb_hi=ci_t[1], auc=ma, auc_lo=ci_a[0], auc_hi=ci_a[1]))
    r = {x["H"]: x for x in rows if x["arm"] == k}
    print(f"  {k:26s} " + " | ".join(f"{int(H)}h {r[int(H)]['tb']:.3f}/{r[int(H)]['auc']:.3f}" for H in HS), flush=True)
print(f"    constant baseline: tB MAE {np.mean(np.abs(y_tb_np - y_tb_np.mean())):.3f} h")
print("\n=== paired (nested arm - ref): dtB negative / dAUC positive = nested arm better ===")
for cand in NESTED:
    for ref in REF_KEYS:
        for H in HS:
            d_tb, p_tb, _ = e.cluster_paired_test(y_tb_np, oof[cand][H][0], oof[ref][H][0], np.arange(len(idx_tb)), "mae")
            d_auc, p_auc, ci = e.delong_paired_p(y_b_np, oof[cand][H][1], oof[ref][H][1])
            tests.append(dict(cand=cand, ref=ref, H=int(H), dtB=float(d_tb), p_tb=float(p_tb), dAUC=float(d_auc), p_auc=float(p_auc),
                              dAUC_ci_lo=float(ci[0]), dAUC_ci_hi=float(ci[1])))
            print(f"    {cand:12s} vs {ref:26s} H<={int(H)}: dtB {d_tb:+.3f} (p={p_tb:.3f}) | dAUC {d_auc:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] (p={p_auc:.3f})", flush=True)

# ---- few-shot under the same protocols ---------------------------------------------------------------
fewshot = {k: few_shot_nested([FEATS[k][Kd][48.0][idx_tb] for Kd in range(5)], y_tb_np, folds_tb) for k in NESTED}
for k in ["cut48", T_KEY, "f12c_phys_dyn_20k", "dinov2_base_f0", "dinov2_base_7max", "morpho"]:
    fewshot[k] = e.few_shot(np.nan_to_num(clin[k][48.0])[idx_tb], y_tb_np, folds_tb)      # same call as the unified protocol
print("\n=== few-shot tB<=48h (mean over 15 subsamples; constant 8.77) ===")
for k, v in fewshot.items():
    print(f"  {k:26s} " + "  ".join(f"{fr}%: {v[fr]['mean']:.3f}±{v[fr]['std']:.3f}" for fr in ("10", "25", "50")), flush=True)

# ---- KM / DCA at 48 h from the nested OOF scores (same block as the unified evaluation) ---------------
Xm = e.build_morpho(meta, 48.0).astype(np.float64)
p_m, _ = e.nested_logreg(Xm[idx_b112], y_b112, folds_b112)
ths = np.linspace(0.30, 0.85, 23)
km_time = np.where(y_b112 == 1, tb_h[idx_b112], np.minimum(t_last[idx_b112], 120.0))


def km_dca_block(p_o):
    p_fuse, ws = np.zeros(len(y_b112)), []
    for tr, te in folds_b112:
        idx = np.arange(len(tr))
        best, bw, pm_in = -1, 0.5, np.zeros(len(tr))
        for k in range(4):
            va = idx % 4 == k
            A, B = e.standard(Xm[idx_b112][tr][~va], Xm[idx_b112][tr][va])
            pm_in[va] = LogisticRegression(C=0.01, max_iter=3000).fit(A, y_b112[tr][~va]).predict_proba(B)[:, 1]
        for w in np.linspace(0, 1, 21):
            sc = e.roc_auc_score(y_b112[tr], w * p_o[tr] + (1 - w) * pm_in)
            if sc > best:
                best, bw = sc, w
        A, B = e.standard(Xm[idx_b112][tr], Xm[idx_b112][te])
        pm_te = LogisticRegression(C=0.01, max_iter=3000).fit(A, y_b112[tr]).predict_proba(B)[:, 1]
        p_fuse[te] = bw * p_o[te] + (1 - bw) * pm_te
        ws.append(bw)
    q1, q2 = np.quantile(p_o, [1 / 3, 2 / 3])
    km_curves, lr_stat, lr_p = e.km_and_logrank(km_time, y_b112, np.digitize(p_o, [q1, q2]))
    return dict(morpho_auc=float(e.roc_auc_score(y_b112, p_m)), ours_auc=float(e.roc_auc_score(y_b112, p_o)),
                fuse_auc=float(e.roc_auc_score(y_b112, p_fuse)), w=float(np.mean(ws)), logrank_stat=float(lr_stat), logrank_p=float(lr_p),
                thresholds=[float(t) for t in ths],
                km_curves={str(k): [list(map(float, v[0])), list(map(float, v[1]))] for k, v in km_curves.items()},
                tertile_incidence_112h=[float(np.interp(112.0, v[0], v[1])) for _, v in sorted(km_curves.items())],
                dca_morpho=e.decision_curve(y_b112, p_m, ths), dca_ours=e.decision_curve(y_b112, p_o, ths),
                dca_fuse=e.decision_curve(y_b112, p_fuse, ths),
                dca_all=[float(y_b112.mean() - (1 - y_b112.mean()) * (pt / (1 - pt))) for pt in ths],
                dca_paired=e.delong_paired_p(y_b112, p_fuse, p_m))


km_dca = {k: km_dca_block(oof[k][48.0][1]) for k in NESTED}
print("\n=== KM / DCA at 48 h (nested OOF) ===")
for k, v in km_dca.items():
    print(f"  {k:12s} ours AUC {v['ours_auc']:.3f} | morpho {v['morpho_auc']:.3f} | fuse {v['fuse_auc']:.3f} (w={v['w']:.2f}, "
          f"fuse vs morpho p={v['dca_paired'][1]:.4f}) | log-rank p={v['logrank_p']:.4f} | tertiles@112h "
          f"{[round(x, 2) for x in v['tertile_incidence_112h']]}", flush=True)

with open(os.path.join(OUTD, f"table_f12e_honest_s{S}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
json.dump(dict(rows=rows, tests=tests, fewshot=fewshot, km_dca=km_dca, seed=S, horizons=HS),
          open(os.path.join(PROJ, "work", "f12d", f"honest_eval_s{S}.json"), "w"), indent=1, default=float)
print(f"[honest] wrote {OUTD}/table_f12e_honest_s{S}.csv  ({time.time()-t0:.0f}s)", flush=True)
print("F12E-HONEST-DONE", flush=True)
