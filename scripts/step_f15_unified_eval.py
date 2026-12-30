#!/usr/bin/env python
"""step_f15_unified_eval.py -- ONE evaluation protocol for every number in the paper (fixes the
Table-1 / Table-2 / Section-4.6 inconsistencies flagged by the expert review).

Why: the draft mixed three evaluation scripts. F13 (Table 1) used kfold(seed=2) + nested ridge->logit
read-outs and fed VideoMAE a 16-frame clip spanning <=48 h; F14 (Table 2) used RandomState(0) folds +
sklearn logistic/ridge with another inner-CV grid, fed VideoMAE the mean of 2-frame tubelet clips and a
fixed ridge alpha for the 100 %-label point; F14b (Sec. 4.6) labelled our model's causal-prefix tokens
(temporal pos embedding ON, attention over tubelets 0..t) 'static single-tubelet appearance' while the
86M baselines' static tokens carry no timing cue. Here every arm x endpoint x horizon goes through ONE
fold assignment, ONE nested hyper-parameter search, ONE feature construction per protocol; all numbers
are written to one JSON -> one set of tables.

Protocols (zero-future-frame everywhere):
  clin[H]  : embryo feature from frames <= H only. internal MAEs: strict prefix encoding (encode_strict_H,
             mean over visible tokens). 2D external: per-frame per-plane features -> plane pooling ->
             2-frame tubelet mean -> masked mean over tubelets <= H (causal by construction).
             VideoMAE: 'tub' = 2-frame tubelet clips [f0]*8+[f1]*8 (plane pooling) -> masked mean <= H;
                       '16f' = 16-frame clip resampled from frames <= H (per plane, pooled).
  app      : appearance-only per-tubelet tokens (temporal pos fixed to slot 0 for internal MAEs).
  causal   : internal MAEs: tubelet t encoded from the prefix 0..t with its own pos (F14b); external: app.
Endpoints: tB MAE (Ridge, n=468), blastulation-by-112 h AUC (logistic, n=516), TE/ICM MAE, appearance age
           on the frozen 141 test embryos, Oocytor zero-shot (F13 protocol verbatim), 16-phase staging
           (P-A appearance-only; P-B causal context K=4/8, with and without timing covariates for every
           encoder), few-shot tB (10/25/50 %, 15 subsamples, nested), horizons 24..72 h, KM/DCA.
Statistics: 2,000x embryo bootstrap 95 % CIs, exact DeLong for AUC pairs, paired sign-flip permutation
            for MAE, paired bootstrap for r. Fold-seed sensitivity (seeds 1..4) for the headline endpoints.
Experiment B (7-plane pooling of the 86M models) and experiment A (Tier-1/2 biophysical features fused
with Tier-3 / morphokinetics) run when their feature files exist.

Outputs: work/f15/unified_results.json, results/table_f15_*.csv
Run (CPU node): python -I scripts/step_f15_unified_eval.py [--skip-seeds] [--skip-fewshot] [--quick]
"""
import argparse
import csv
import glob
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import chi2

sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(int(os.environ.get("F15_THREADS", "16")))
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
RES = os.path.join(PROJ, "results")
OUTD = os.path.join(PROJ, "work", "f15")
os.makedirs(OUTD, exist_ok=True)
os.makedirs(RES, exist_ok=True)
NT, TP, HORIZONS = 24, 2, [24.0, 36.0, 48.0, 60.0, 72.0]
LAMS = (1.0, 10.0, 100.0, 1000.0, 1e4)
CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
FOLD_SEED = 0


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f13 = load("f13", os.path.join(PROJ, "scripts", "step_f13_stats.py"))     # statistics + Oocytor read-out, verbatim
delong_paired_p, cluster_bootstrap_ci, cluster_paired_test = f13.delong_paired_p, f13.cluster_bootstrap_ci, f13.cluster_paired_test


# ============================== probes =================================================================================
def standard(Xtr, Xte):
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def ridge_fit(X, y, lam):
    return Ridge(alpha=lam, solver="lsqr", fit_intercept=True, max_iter=5000, tol=1e-5).fit(X, y)


def nested_ridge(X, y, folds, lams=LAMS):
    oof, chosen = np.zeros(len(y)), []
    for tr, te in folds:
        A, B = standard(X[tr], X[te])
        best, best_l = -1e18, lams[0]
        idx = np.arange(len(tr))
        for lam in lams:
            p_in = np.zeros(len(tr))
            for k in range(4):
                va = idx % 4 == k
                p_in[va] = ridge_fit(A[~va], y[tr][~va], lam).predict(A[va])
            sc_ = -np.mean(np.abs(p_in - y[tr]))
            if sc_ > best:
                best, best_l = sc_, lam
        oof[te] = ridge_fit(A, y[tr], best_l).predict(B)
        chosen.append(float(best_l))
    return oof, chosen


def nested_logreg(X, y, folds, Cs=CS):
    oof, chosen = np.zeros(len(y)), []
    for tr, te in folds:
        A, B = standard(X[tr], X[te])
        best, best_c = -1e18, Cs[0]
        idx = np.arange(len(tr))
        for c in Cs:
            p_in = np.zeros(len(tr))
            for k in range(4):
                va = idx % 4 == k
                p_in[va] = LogisticRegression(C=c, max_iter=3000).fit(A[~va], y[tr][~va]).predict_proba(A[va])[:, 1]
            sc_ = roc_auc_score(y[tr], p_in)
            if sc_ > best:
                best, best_c = sc_, c
        oof[te] = LogisticRegression(C=best_c, max_iter=3000).fit(A, y[tr]).predict_proba(B)[:, 1]
        chosen.append(float(best_c))
    return oof, chosen


def few_shot(X, y, folds, fracs=(0.10, 0.25, 0.50), reps=15):
    out = {}
    for fr in fracs:
        maes, lams_all = [], []
        for rep in range(reps):
            rg = np.random.RandomState(100 + rep)
            oof, lam_rep = np.zeros(len(y)), []
            for tr, te in folds:
                sub = rg.choice(tr, size=max(15, int(round(len(tr) * fr))), replace=False)
                A, B = standard(X[sub], X[te])
                idx = np.arange(len(sub))
                best, best_l = -1e18, LAMS[0]
                for lam in LAMS:
                    p_in = np.zeros(len(sub))
                    for k in range(4):
                        va = idx % 4 == k
                        if va.all() or (~va).all():
                            continue
                        p_in[va] = ridge_fit(A[~va], y[sub][~va], lam).predict(A[va])
                    sc_ = -np.mean(np.abs(p_in - y[sub]))
                    if sc_ > best:
                        best, best_l = sc_, lam
                oof[te] = ridge_fit(A, y[sub], best_l).predict(B)
                lam_rep.append(best_l)
            maes.append(float(np.mean(np.abs(oof - y))))
            lams_all.append(lam_rep)
        out[str(int(fr * 100))] = dict(mean=float(np.mean(maes)), std=float(np.std(maes)), all=maes)
    return out


# ============================== data ===================================================================================
def kfold(n, k, seed):
    perm = np.random.RandomState(seed).permutation(n)
    return [(np.concatenate([perm[j::k] for j in range(k) if j != i]), perm[i::k]) for i in range(k)]


def sub_folds(folds_all, sub_idx):
    pos = {int(e): i for i, e in enumerate(sub_idx)}
    return [(np.array([pos[int(e)] for e in tr if int(e) in pos], dtype=int),
             np.array([pos[int(e)] for e in te if int(e) in pos], dtype=int)) for tr, te in folds_all]


def three_way(n):
    perm = np.random.RandomState(0).permutation(n)
    parts = [perm[i::5] for i in range(5)]
    test = np.sort(parts[0])
    tr_all = np.concatenate([parts[j] for j in range(1, 5)])
    g = np.random.default_rng(42).permutation(len(tr_all))
    n_val = max(1, int(round(len(tr_all) * 0.10)))
    return np.sort(tr_all[g[n_val:]]), np.sort(tr_all[g[:n_val]]), test


def build_phase_labels(meta):
    hours = meta["hours"]
    ps, pe = meta["phase_start_h"], meta["phase_end_h"]
    h_tok = hours[:, np.arange(NT) * TP]
    y = np.full(h_tok.shape, -1, dtype=np.int64)
    for i in range(h_tok.shape[0]):
        for ti in range(NT):
            h = h_tok[i, ti]
            if not np.isfinite(h):
                continue
            for p in range(ps.shape[1]):
                if np.isfinite(ps[i, p]) and np.isfinite(pe[i, p]) and ps[i, p] <= h <= pe[i, p]:
                    y[i, ti] = p
                    break
    return y


def build_morpho(meta, H=48.0):
    ps = meta["phase_start_h"]
    occ = (np.isfinite(ps) & (ps <= H)).astype(np.float32)
    t_val = np.where(occ > 0, ps, H) / H
    return np.concatenate([occ, t_val], axis=1)


def km_and_logrank(times, events, groups):
    uniq_t = np.sort(np.unique(times[events == 1]))
    G = np.unique(groups)
    curves = {}
    for g in G:
        tg, eg = times[groups == g], events[groups == g]
        S, xs, ys = 1.0, [0.0], [0.0]
        for t in uniq_t:
            n_risk = np.sum(tg >= t)
            d = np.sum((tg == t) & (eg == 1))
            if n_risk > 0 and d > 0:
                S *= 1.0 - d / n_risk
            xs.append(float(t))
            ys.append(float(1.0 - S))
        curves[int(g)] = (xs, ys)
    O, E = np.zeros(len(G)), np.zeros(len(G))
    V = np.zeros((len(G), len(G)))
    for t in uniq_t:
        n_g = np.array([np.sum(times[groups == g] >= t) for g in G], dtype=np.float64)
        d_g = np.array([np.sum((times[groups == g] == t) & (events[groups == g] == 1)) for g in G], dtype=np.float64)
        n_tot, d_tot = n_g.sum(), d_g.sum()
        if n_tot <= 1 or d_tot == 0:
            continue
        O += d_g
        E += n_g * (d_tot / n_tot)
        f = d_tot * (n_tot - d_tot) / (n_tot * n_tot * (n_tot - 1.0))
        V += f * (np.diag(n_g) * n_tot - np.outer(n_g, n_g))
    diff = (O - E)[:-1]
    stat = float(diff @ np.linalg.pinv(V[:-1, :-1]) @ diff)
    return curves, stat, float(chi2.sf(stat, df=len(G) - 1))


def decision_curve(y_true, y_prob, thresholds):
    N = len(y_true)
    out = []
    for pt in thresholds:
        pred = y_prob >= pt
        tp = np.sum(pred & (y_true == 1))
        fp = np.sum(pred & (y_true == 0))
        out.append(float(tp / N - (fp / N) * (pt / (1.0 - pt))))
    return out


# ============================== feature constructions ===================================================================
def masked_mean(tok, hours, H):
    t_tok = np.arange(NT) * TP
    m = np.isfinite(hours[:, t_tok]) & (hours[:, t_tok] <= H)
    m[:, 0] = True
    w = m.astype(np.float32)
    return (tok * w[:, :, None]).sum(1) / w.sum(1, keepdims=True)


def frames_to_tubelet(fr):
    N, P, T, D = fr.shape
    return fr.reshape(N, P, NT, TP, D).mean(3)


def pool_planes(tok_p, how):
    if how == "mean":
        return tok_p.mean(1)
    if how == "max":
        return tok_p.max(1)
    if how == "concat":
        return np.concatenate([tok_p[:, p] for p in range(tok_p.shape[1])], axis=-1)
    if how.startswith("k:"):
        return tok_p[:, int(how[2:])]
    raise ValueError(how)


class Arm:
    def __init__(self, key, label, kind):
        self.key, self.label, self.kind = key, label, kind
        self.clin, self.app, self.causal, self.ooc = {}, None, None, None


INT_SPECS = [  # key = work/f13/strict_feats/<key>.npz
    ("f12d_phys_dyn_60k_s0_60k", "Ours: 7-plane phys+dyn (60k, s0)"),
    ("f12d_phys_dyn_60k_s1_60k", "Ours: 7-plane phys+dyn (60k, s1)"),
    ("f12d_phys_dyn_60k_s2_60k", "Ours: 7-plane phys+dyn (60k, s2)"),
    ("f12c_phys_dyn_20k", "Ours (paper v2): 7-plane phys+dyn (20k, s0)"),
    ("f12b_phys_dyn", "7-plane phys+dyn (8k, s0)"),
    ("f12c_aux_only", "aux_only (+aux head, 8k)"),
    ("f12b_phys", "phys (+deriv losses, 8k)"),
    ("f12b_reg", "reg (pixel MSE, 8k, s0)"),
    ("f13_1plane_f0", "1-plane F0 phys+dyn (8k)"),
    ("f12_holdout", "F12 base 4D MAE (20M, 20k)"),
    ("f13_phys_dyn_s1", "7-plane phys+dyn (8k, s1)"),
    ("f13_phys_dyn_s2", "7-plane phys+dyn (8k, s2)"),
    ("f13_reg_s1", "reg (8k, s1)"),
    ("f13_reg_s2", "reg (8k, s2)"),
]
EXT_NAMES = ["dinov2_base", "vit_mae_base", "videomae_base"]
EXT_LABEL = {"dinov2_base": "DINOv2-base (86.6M)", "vit_mae_base": "ViT-MAE-base (85.8M)", "videomae_base": "VideoMAE-base (86.2M)"}
CAUSAL_TAG = {"ours_20k": "ours", "reg_8k": "reg"}   # legacy causal-token file names (work/f14b/<tag>_causal_tok.npz); newer tags use their own name
OURS60K = tuple(f"f12d_phys_dyn_60k_s{S}_60k" for S in (0, 1, 2))


def load_internal(key, label):
    a = Arm(key, label, "int")
    z = np.load(os.path.join(PROJ, "work", "f13", "strict_feats", f"{key}.npz"))
    a.clin[48.0] = z["nantes_s48"].astype(np.float32)
    a.app = z["nantes_tok"].astype(np.float32)
    a.ooc = z["ooc_tok"].astype(np.float32)
    tag = {"f12c_phys_dyn_20k": "ours_20k", "f12b_reg": "reg_8k",
           "f12d_phys_dyn_60k_s0_60k": "f12d_60k_s0", "f12d_phys_dyn_60k_s1_60k": "f12d_60k_s1", "f12d_phys_dyn_60k_s2_60k": "f12d_60k_s2"}.get(key)
    hp = os.path.join(PROJ, "work", "f14", f"feats_{tag}.npz") if tag else ""
    if tag and os.path.exists(hp):
        d = np.load(hp)
        for H in HORIZONS:
            a.clin[H] = d[f"h{int(H)}"].astype(np.float32)
    cp = os.path.join(PROJ, "work", "f14b", f"{CAUSAL_TAG.get(tag, tag)}_causal_tok.npz") if tag else ""
    if tag and os.path.exists(cp):
        a.causal = np.load(cp)["tok"].astype(np.float32)
    return a


def load_external(name, hours):
    arms = {}
    f13z = np.load(os.path.join(PROJ, "work", "f13", "ext_feats", f"{name}.npz"))
    tok_f0 = f13z["nantes_tok"].astype(np.float32)
    ooc = f13z["ooc_tok"].astype(np.float32)
    p7 = os.path.join(PROJ, "work", "f15", "ext7", f"{name}_planes.npz")
    lab = EXT_LABEL[name]
    if name == "videomae_base":
        a = Arm(f"{name}_f0_16f", f"{lab}, F0, 16-frame clip", "ext")
        a.clin[48.0] = f13z["nantes_s48"].astype(np.float32)
        a.app, a.ooc, a.causal = tok_f0, ooc, tok_f0
        arms[a.key] = a
        if os.path.exists(p7):
            z = np.load(p7)
            tub7 = z["tubelet"].astype(np.float32)
            sH = z["sH"]
            Hs = [float(v) for v in z["horizons"]]
            for pk, how, pl in (("f0", "k:3", "F0"), ("7mean", "mean", "7-plane mean")):
                tok = pool_planes(tub7, how)
                a = Arm(f"{name}_{pk}_tub", f"{lab}, {pl}, tubelet-mean", "ext")
                a.app, a.ooc, a.causal = tok, ooc, tok
                for H in HORIZONS:
                    a.clin[H] = masked_mean(tok, hours, H)
                arms[a.key] = a
                a = Arm(f"{name}_{pk}_16f", f"{lab}, {pl}, 16-frame clip", "ext")
                a.app, a.ooc, a.causal = tok, ooc, tok
                for hi, H in enumerate(Hs):
                    v = sH[:, :, hi]
                    a.clin[H] = (v.mean(1) if how == "mean" else v[:, 3]).astype(np.float32)
                arms[a.key] = a
            # keep the F13-named F0 16-frame variant only at 48 h (same construction as F13's nantes_s48)
            arms.pop(f"{name}_f0_16f", None)
    else:
        fr7 = np.load(p7)["frames"].astype(np.float32) if os.path.exists(p7) else None
        pools = [("f0", "k:3", "F0")] + ([("7mean", "mean", "7-plane mean"), ("7max", "max", "7-plane max")] if fr7 is not None else [])
        for pk, how, pl in pools:
            a = Arm(f"{name}_{pk}", f"{lab}, {pl}", "ext")
            if fr7 is None:
                tok = tok_f0
                a.clin[48.0] = f13z["nantes_s48"].astype(np.float32)
            else:
                tok = pool_planes(frames_to_tubelet(fr7), how)
                for H in HORIZONS:
                    a.clin[H] = masked_mean(tok, hours, H)
            a.app, a.ooc, a.causal = tok, ooc, tok
            arms[a.key] = a
        if fr7 is not None:
            for k in range(7):
                a = Arm(f"{name}_plane{k}", f"{lab}, plane {k} only", "ext")
                tok = frames_to_tubelet(fr7)[:, k]
                a.app, a.ooc, a.causal = tok, ooc, tok
                for H in HORIZONS:
                    a.clin[H] = masked_mean(tok, hours, H)
                arms[a.key] = a
    return arms


def trivial_arms(hours):
    t_tok = np.arange(NT) * TP
    dt = np.nanmedian(np.diff(hours, axis=1), axis=1)
    n48 = (np.isfinite(hours[:, t_tok]) & (hours[:, t_tok] <= 48.0)).sum(1)
    X = np.stack([np.nan_to_num(hours[:, 0]), np.nan_to_num(dt), n48.astype(np.float32)], 1)
    a = Arm("sampling", "sampling covariates only", "triv")
    for H in HORIZONS:
        a.clin[H] = X
    return {a.key: a}


def concat_arms(a_feat, b_feat, H=48.0):
    """late-concat fusion of two clin[48] feature blocks (standardised separately -> equal weight)"""
    Xa, Xb = a_feat.clin[H], b_feat.clin[H]
    Xa = (Xa - np.nanmean(Xa, 0)) / (np.nanstd(Xa, 0) + 1e-6)
    Xb = (Xb - np.nanmean(Xb, 0)) / (np.nanstd(Xb, 0) + 1e-6)
    return np.nan_to_num(np.concatenate([Xa, Xb], 1)).astype(np.float32)


# ============================== staging ================================================================================
def mlr_fit_predict(A_tr, y_tr, A_te, C):
    """L2-regularised multinomial logistic regression fitted to convergence:  min_W 0.5||W||^2 + C * sum_i CE_i
    (the sklearn objective); solved with full-batch L-BFGS on the GPU -- the K = 8 context has 6,144 features
    and sklearn's lbfgs needed hours.  Intercepts are unpenalised.  F15_SKLEARN_STAGING=1 -> sklearn instead."""
    if os.environ.get("F15_SKLEARN_STAGING"):
        clf = LogisticRegression(C=C, max_iter=1500).fit(A_tr, y_tr)
        return clf.predict(A_te)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    At = torch.as_tensor(A_tr, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(y_tr, dtype=torch.long, device=dev)
    n, d = At.shape
    K = int(yt.max().item()) + 1
    torch.manual_seed(0)
    W = torch.zeros(d, K, device=dev, requires_grad=True)
    b = torch.zeros(K, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=300, history_size=100, line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(At @ W + b, yt, reduction="sum") + 0.5 * (W ** 2).sum() / C
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return (torch.as_tensor(A_te, dtype=torch.float32, device=dev) @ W + b).argmax(1).cpu().numpy()


def staging_cv(X_list, y_phase, folds, present, C_reg):
    y_true, y_pred = [], []
    for tr, te in folds:
        Xtr = np.concatenate([X_list[i] for i in tr], axis=0)
        ytr = np.concatenate([y_phase[i] for i in tr], axis=0)
        m_tr = ytr >= 0
        Xte = np.concatenate([X_list[i] for i in te], axis=0)
        yte = np.concatenate([y_phase[i] for i in te], axis=0)
        m_te = yte >= 0
        A, B = standard(Xtr[m_tr], Xte[m_te])
        y_true.append(yte[m_te])
        y_pred.append(mlr_fit_predict(A, ytr[m_tr], B, C_reg))
    yt, yp = np.concatenate(y_true), np.concatenate(y_pred)
    emb = np.concatenate([np.full(int((y_phase[i] >= 0).sum()), i) for _, te in folds for i in te])
    return dict(acc=float(accuracy_score(yt, yp)), adj1_acc=float(np.mean(np.abs(yt - yp) <= 1)),
                bal_acc=float(balanced_accuracy_score(yt, yp)),
                macro_f1=float(f1_score(yt, yp, average="macro", labels=present, zero_division=0)),
                n=int(len(yt)), emb=emb, yt=yt, yp=yp)


def ctx(tok, t, K):
    return tok[[max(0, t - K + 1 + j) for j in range(K)]].reshape(-1)


def staging_protocols(tok_causal, tok_static, hours, y_phase, folds, present, dyn=None):
    """P-A: static appearance -- token of tubelet t only, NO timing cue for any encoder (internal MAEs: tokens
            encoded independently with the temporal position fixed to slot 0 = tok_static; external: per-tubelet token).
       P-B(K): causal context t-K+1..t from tok_causal (internal MAEs: prefix encoding 0..t with their own position
            embedding, i.e. the frame-index cue is inherent; external: the same per-tubelet tokens), WITHOUT and WITH the
            same explicit timing covariates [t, hours(t)] appended to every encoder (+t)."""
    N = tok_causal.shape[0]
    h_tok = hours[:, np.arange(NT) * TP]
    out = {}
    X_A = [np.stack([tok_static[i, t] for t in range(NT)], 0) for i in range(N)]
    out["P-A"] = staging_cv(X_A, y_phase, folds, present, 0.05)
    for K, c in ((4, 0.02), (8, 0.01)):
        X_B = [np.stack([ctx(tok_causal[i], t, K) for t in range(NT)], 0) for i in range(N)]
        out[f"P-B{K}"] = staging_cv(X_B, y_phase, folds, present, c)
        X_BT = [np.concatenate([X_B[i], np.stack([np.arange(NT, dtype=np.float32), np.nan_to_num(h_tok[i], nan=200.0)], 1)], 1) for i in range(N)]
        out[f"P-B{K}+t"] = staging_cv(X_BT, y_phase, folds, present, c)
        if dyn is not None and K == 4:
            X_BD = [np.concatenate([X_B[i], dyn[i] * 3.0], 1) for i in range(N)]
            out[f"P-B{K}+dyn"] = staging_cv(X_BD, y_phase, folds, present, c)
    return out


# ============================== main ===================================================================================
def write_tables(R):
    def fmt(x, nd=3):
        return "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"

    main_rows = []
    for key in ("dinov2_base_f0", "vit_mae_base_f0", "videomae_base_f0_tub", "videomae_base_f0_16f", "f12_holdout", "f12b_reg", "f12b_phys", "f12c_aux_only",
                "f13_1plane_f0", "f12b_phys_dyn", "f12c_phys_dyn_20k", *OURS60K, "sampling"):
        if key not in R["arms"]:
            continue
        r, pr = R["arms"][key], R["paired"].get(key, {}).get("48", {})
        tb, au, o = r["tb"]["48"], r["auc"]["48"], r.get("ooc", {})
        main_rows.append([key, r["label"], fmt(tb["mae"]), fmt(tb["ci"][0]), fmt(tb["ci"][1]), fmt(au["auc"]), fmt(au["ci"][0]), fmt(au["ci"][1]),
                          fmt(pr.get("tb_p"), 4), fmt(pr.get("auc_p"), 4), fmt(r.get("age", {}).get("mae"), 2), fmt(o.get("age_r")), fmt(o.get("speed_r")), fmt(o.get("r_r")),
                          fmt(r.get("te")), fmt(r.get("icm"))])
    with open(os.path.join(RES, "table_f15_main.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "label", "tb48_mae_h", "tb48_lo", "tb48_hi", "auc48", "auc48_lo", "auc48_hi", "p_tb_vs_ours", "p_auc_vs_ours",
                    "app_age_mae_h_141", "ooc_age_r", "ooc_speed_r", "ooc_radius_r", "te_mae", "icm_mae"])
        w.writerows(main_rows)
    with open(os.path.join(RES, "table_f15_ext7.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "label"] + [f"auc_{int(H)}h" for H in HORIZONS] + [f"tb_{int(H)}h" for H in HORIZONS] + ["app_age_mae_h_141", "auc48_lo", "auc48_hi", "p_auc_vs_ours_48", "p_tb_vs_ours_48"])
        for key, r in R["arms"].items():
            if r["kind"] != "ext":
                continue
            pr = R["paired"].get(key, {}).get("48", {})
            w.writerow([key, r["label"]] + [fmt(r["auc"].get(str(int(H)), {}).get("auc")) for H in HORIZONS] + [fmt(r["tb"].get(str(int(H)), {}).get("mae")) for H in HORIZONS]
                       + [fmt(r.get("age", {}).get("mae"), 2), fmt(r["auc"]["48"]["ci"][0]), fmt(r["auc"]["48"]["ci"][1]), fmt(pr.get("auc_p"), 4), fmt(pr.get("tb_p"), 4)])
    clin_rows = []
    for key in ("dinov2_base_f0", "vit_mae_base_f0", "videomae_base_f0_tub", "videomae_base_f0_16f", "dinov2_base_7mean", "vit_mae_base_7mean", "videomae_base_7mean_tub",
                "videomae_base_7mean_16f", "f12b_reg", "f12c_phys_dyn_20k", *OURS60K, "sampling"):
        if key not in R["arms"]:
            continue
        r, fs, st = R["arms"][key], R["fewshot"].get(key, {}), R["staging"].get(key, {})
        clin_rows.append([key, r["label"]] + [fmt(r["auc"].get(str(int(H)), {}).get("auc")) for H in HORIZONS] + [fmt(r["tb"].get(str(int(H)), {}).get("mae")) for H in HORIZONS]
                         + [fmt(fs.get(fr, {}).get("mean")) for fr in ("10", "25", "50")] + [fmt(fs.get("10", {}).get("std"))]
                         + [fmt(st.get("P-A", {}).get("macro_f1")), fmt(st.get("P-B4", {}).get("macro_f1")), fmt(st.get("P-B4+t", {}).get("macro_f1")), fmt(st.get("P-B8+t", {}).get("macro_f1"))])
    with open(os.path.join(RES, "table_f15_clinical.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "label"] + [f"auc_{int(H)}h" for H in HORIZONS] + [f"tb_{int(H)}h" for H in HORIZONS] + ["tb_10pct", "tb_25pct", "tb_50pct", "tb_10pct_std",
                    "stage16_PA_macroF1", "stage16_PB4_macroF1", "stage16_PB4_timing_macroF1", "stage16_PB8_timing_macroF1"])
        w.writerows(clin_rows)
    if R["seeds"]:
        with open(os.path.join(RES, "table_f15_seeds.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["model", "tb48_seed0", "tb48_mean_seeds0-4", "tb48_sd", "auc48_seed0", "auc48_mean_seeds0-4", "auc48_sd"])
            for key, d in R["seeds"].items():
                tbv = [R["arms"][key]["tb"]["48"]["mae"]] + [d[s]["tb"] for s in sorted(d)]
                auv = [R["arms"][key]["auc"]["48"]["auc"]] + [d[s]["auc"] for s in sorted(d)]
                w.writerow([key, fmt(tbv[0]), fmt(np.mean(tbv)), fmt(np.std(tbv, ddof=1)), fmt(auv[0]), fmt(np.mean(auv)), fmt(np.std(auv, ddof=1))])
    if R["expA"]:
        with open(os.path.join(RES, "table_f15a_fusion.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["features", "dim", "tb48_mae_h", "tb48_lo", "tb48_hi", "auc48", "auc48_lo", "auc48_hi", "ref_for_p", "tb_diff_vs_ref", "p_tb", "auc_diff_vs_ref", "p_auc"])
            for k in ("tier12", "tier3", "tier12+tier3", "morpho", "morpho+tier12", "morpho+tier3", "tier12+tier3+morpho"):
                if k in R["expA"] and isinstance(R["expA"][k], dict) and "auc" in R["expA"][k]:
                    e, vs = R["expA"][k], R["expA"][k].get("vs_ref", {})
                    w.writerow([k, e["dim"], fmt(e["tb"]), fmt(e["tb_ci"][0]), fmt(e["tb_ci"][1]), fmt(e["auc"]), fmt(e["auc_ci"][0]), fmt(e["auc_ci"][1]),
                                "morpho" if k == "tier3" else "tier3", fmt(vs.get("tb_diff")), fmt(vs.get("tb_p"), 4), fmt(vs.get("auc_diff")), fmt(vs.get("auc_p"), 4)])
    print("[f15] tables written:", ", ".join(f"table_f15{ s }.csv" for s in ("_main", "_ext7", "_clinical", ("_seeds" if R["seeds"] else ""), ("a_fusion" if R["expA"] else "")) ), flush=True)
    print("F15-EVAL-DONE", flush=True)


def only_staging():
    p_json = os.path.join(OUTD, "unified_results.json")
    R = json.load(open(p_json, encoding="utf-8"))
    meta = dict(np.load(os.path.join(PROJ, "work", "f12", "meta.npz")))
    N = len(meta["vids"])
    hours = np.asarray(meta["hours"], np.float32)
    folds_all = kfold(N, 5, FOLD_SEED)
    y_phase = build_phase_labels(meta)
    present = np.unique(y_phase[y_phase >= 0])
    dyn_path = os.path.join(PROJ, "work", "f14b", "dyn_feats.npy")
    dyn = np.load(dyn_path) if os.path.exists(dyn_path) else None
    tok_s, tok_c = {}, {}
    for name in EXT_NAMES:
        tok = np.load(os.path.join(PROJ, "work", "f13", "ext_feats", f"{name}.npz"))["nantes_tok"].astype(np.float32)
        tok_s[f"{name}_f0"] = tok_c[f"{name}_f0"] = tok
        tok_s[f"{name}_f0_tub"] = tok_c[f"{name}_f0_tub"] = tok
    for tag, key in [("ours_20k", "f12c_phys_dyn_20k"), ("reg_8k", "f12b_reg")] + [(f"f12d_60k_s{S}", f"f12d_phys_dyn_60k_s{S}_60k") for S in (0, 1, 2)]:
        fp = os.path.join(PROJ, "work", "f14", f"feats_{tag}.npz")
        if not os.path.exists(fp):
            continue
        tok_s[key] = np.load(fp)["tok"].astype(np.float32)                                                          # nopos appearance tokens
        cp = os.path.join(PROJ, "work", "f14b", f"{CAUSAL_TAG.get(tag, tag)}_causal_tok.npz")
        if os.path.exists(cp):
            tok_c[key] = np.load(cp)["tok"].astype(np.float32)                                                      # causal prefix tokens (pos on)
    R["staging"] = {}
    t0 = time.time()
    for key in ("dinov2_base_f0", "vit_mae_base_f0", "videomae_base_f0_tub", "f12b_reg", "f12c_phys_dyn_20k", *OURS60K):
        if key not in tok_c:
            continue
        res = staging_protocols(tok_c[key], tok_s[key], hours, y_phase, folds_all, present, dyn=dyn if key == "f12c_phys_dyn_20k" else None)
        R["staging"][key] = {k: {kk: vv for kk, vv in v.items() if kk not in ("emb", "yt", "yp")} for k, v in res.items()}
        print(f"  staging {key:22s} ({time.time() - t0:.0f}s): " + " | ".join(f"{k} {v['macro_f1']:.3f}" for k, v in res.items()), flush=True)
    if dyn is not None:
        res = staging_cv([dyn[i] for i in range(N)], y_phase, folds_all, present, 0.5)
        R["staging"]["dyn_only"] = {kk: vv for kk, vv in res.items() if kk not in ("emb", "yt", "yp")}
    with open(p_json, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1)
    write_tables(R)


def run_expA(R, meta, hours, tb_h, t_last, idx_tb, idx_b112, y_b112, folds_all, sub_folds):
    """experiment A: (i) 38 zero-label Tier-1/2 biophysical features (quantile-normal transformed within the training
    fold: the raw features are heavy-tailed and destroyed the ridge fits when merely standardised) fused with the frozen
    Tier-3 <=48 h feature / morphokinetics; (ii) does the frozen Tier-3 representation READ the Tier-1 radius and the
    Tier-2 flow speed measured by the operators on the same human embryos (tubelet-level read-out, embryo-grouped CV)?"""
    t12 = os.path.join(PROJ, "work", "f15a", "tier12_feats.npz")
    if not os.path.exists(t12):
        return
    R.setdefault("expA", {})
    z = np.load(t12, allow_pickle=True)
    X12, names12 = z["X"].astype(np.float64), [str(v) for v in z["names"]]
    qc_ok = np.asarray(z["qc_ok"], bool) if "qc_ok" in z.files else np.isfinite(X12).all(1)
    R["expA"].update(feature_names=names12, qc_pass=int(qc_ok.sum()), qc_rule=str(z["qc_rule"]) if "qc_rule" in z.files else "")
    # ---- (ii) Tier-3 -> Tier-1/2 read-out (per tubelet, window +-1.5 h around the tubelet's frame time) ----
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
            rows_i.append(i); rows_k.append(k)
            y_speed.append(float(np.median(sp[m_s])) if m_s.any() else np.nan)
            y_radius.append(float(np.mean(r_um[m_r])) if m_r.any() else np.nan)
    rows_i, rows_k = np.array(rows_i), np.array(rows_k)
    y_speed, y_radius = np.array(y_speed), np.array(y_radius)
    pos = {int(e): j for j, e in enumerate(sorted(set(rows_i.tolist())))}
    row_emb = np.array([pos[int(e)] for e in rows_i])
    f_rows = [(np.where(np.isin(row_emb, tr))[0], np.where(np.isin(row_emb, te))[0]) for tr, te in folds_all]
    R["expA"]["readout"] = dict(n_tubelets=int(len(rows_i)), n_embryos=int(len(pos)), n_speed=int(np.isfinite(y_speed).sum()), n_radius=int(np.isfinite(y_radius).sum()))
    print(f"  readout rows: {len(rows_i)} tubelets from {len(pos)} embryos; speed targets {int(np.isfinite(y_speed).sum())}, radius targets {int(np.isfinite(y_radius).sum())}", flush=True)
    toks = {}
    for key in ("f12c_phys_dyn_20k", "f12b_reg", "f13_1plane_f0"):
        pth = os.path.join(PROJ, "work", "f13", "strict_feats", f"{key}.npz")
        if os.path.exists(pth):
            toks[key] = np.load(pth)["nantes_tok"].astype(np.float32)
    for name in EXT_NAMES:
        toks[f"{name}_f0" if name != "videomae_base" else "videomae_base_f0_tub"] = np.load(os.path.join(PROJ, "work", "f13", "ext_feats", f"{name}.npz"))["nantes_tok"].astype(np.float32)
    toks["timing_only"] = None
    preds = {}
    for key, tok in toks.items():
        X = np.stack([np.arange(NT, dtype=np.float32)[rows_k], np.nan_to_num(hours[rows_i, rows_k * TP])], 1) if tok is None else tok[rows_i, rows_k]
        preds[key] = {}
        for tname, y in (("speed", y_speed), ("radius", y_radius)):
            ok = np.isfinite(y)
            if ok.sum() < 50:
                continue
            Xo, yo = X[ok], y[ok]
            fo = [(np.intersect1d(tr, np.where(ok)[0]), np.intersect1d(te, np.where(ok)[0])) for tr, te in f_rows]
            fo = [(np.searchsorted(np.where(ok)[0], a), np.searchsorted(np.where(ok)[0], b)) for a, b in fo]
            oof, _ = nested_ridge(Xo, yo, fo)
            r_, ci = cluster_bootstrap_ci(yo, oof, row_emb[ok], "r")
            preds[key][tname] = dict(r=float(r_), ci=[float(ci[0]), float(ci[1])], n=int(ok.sum()), pred=oof, y=yo, emb=row_emb[ok])
            print(f"  readout {key:24s} {tname:7s}: r = {r_:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] (n = {int(ok.sum())})", flush=True)
    R["expA"]["readout"]["models"] = {k: {t: {kk: vv for kk, vv in v.items() if kk not in ("pred", "y", "emb")} for t, v in d.items()} for k, d in preds.items()}
    R["expA"]["readout"]["paired_vs_ours"] = {}
    for key in preds:
        if key == "f12c_phys_dyn_20k":
            continue
        R["expA"]["readout"]["paired_vs_ours"][key] = {}
        for tname in ("speed", "radius"):
            if tname in preds[key] and tname in preds["f12c_phys_dyn_20k"]:
                a, b = preds["f12c_phys_dyn_20k"][tname], preds[key][tname]
                d_, p_, _ = cluster_paired_test(a["y"], a["pred"], b["pred"], a["emb"], "r")
                R["expA"]["readout"]["paired_vs_ours"][key][tname] = dict(diff=float(d_), p=float(p_))
    # ---- (i) fusion on the QC-pass subset ----
    mu = np.nanmean(X12, 0)
    X12 = np.where(np.isfinite(X12), X12, mu)
    idx_tb_q, idx_b112_q = idx_tb[qc_ok[idx_tb]], idx_b112[qc_ok[idx_b112]]
    y_b112_q = y_b112[qc_ok[idx_b112]]
    f_tb_q, f_b_q = sub_folds(folds_all, idx_tb_q), sub_folds(folds_all, idx_b112_q)
    R["expA"]["n"] = dict(tb=len(idx_tb_q), b112=len(idx_b112_q))
    h48 = np.load(os.path.join(PROJ, "work", "f14", "feats_ours_20k.npz"))["h48"].astype(np.float64)
    Xm = build_morpho(meta, 48.0).astype(np.float64)
    blocks = {"tier12": X12, "tier3": h48, "morpho": Xm}

    def qnorm_fit(Xtr):
        from sklearn.preprocessing import QuantileTransformer
        qt = QuantileTransformer(n_quantiles=min(200, len(Xtr)), output_distribution="normal", random_state=0).fit(Xtr)
        return qt

    def eval_block(feats_fn):
        p_tb = np.zeros(len(idx_tb_q)); p_b = np.zeros(len(idx_b112_q))
        for (tr, te) in f_tb_q:
            Xtr, Xte = feats_fn(tr, te, idx_tb_q)
            A, B = standard(Xtr, Xte)
            best, best_l = -1e18, LAMS[0]
            idx = np.arange(len(tr))
            for lam in LAMS:
                p_in = np.zeros(len(tr))
                for k in range(4):
                    va = idx % 4 == k
                    p_in[va] = ridge_fit(A[~va], tb_h[idx_tb_q][tr][~va], lam).predict(A[va])
                sc_ = -np.mean(np.abs(p_in - tb_h[idx_tb_q][tr]))
                if sc_ > best:
                    best, best_l = sc_, lam
            p_tb[te] = ridge_fit(A, tb_h[idx_tb_q][tr], best_l).predict(B)
        for (tr, te) in f_b_q:
            Xtr, Xte = feats_fn(tr, te, idx_b112_q)
            A, B = standard(Xtr, Xte)
            best, best_c = -1e18, CS[0]
            idx = np.arange(len(tr))
            for c in CS:
                p_in = np.zeros(len(tr))
                for k in range(4):
                    va = idx % 4 == k
                    p_in[va] = LogisticRegression(C=c, max_iter=3000).fit(A[~va], y_b112_q[tr][~va]).predict_proba(A[va])[:, 1]
                sc_ = roc_auc_score(y_b112_q[tr], p_in)
                if sc_ > best:
                    best, best_c = sc_, c
            p_b[te] = LogisticRegression(C=best_c, max_iter=3000).fit(A, y_b112_q[tr]).predict_proba(B)[:, 1]
        return p_tb, p_b

    def make_fn(use_t12, use_t3, use_m):
        def feats_fn(tr, te, sub):
            tr_cols, te_cols = [], []
            if use_t12:
                qt = qnorm_fit(X12[sub[tr]])
                tr_cols.append(qt.transform(X12[sub[tr]])); te_cols.append(qt.transform(X12[sub[te]]))
            if use_t3:
                m_, s_ = h48[sub[tr]].mean(0), h48[sub[tr]].std(0) + 1e-6
                tr_cols.append((h48[sub[tr]] - m_) / s_); te_cols.append((h48[sub[te]] - m_) / s_)
            if use_m:
                m_, s_ = Xm[sub[tr]].mean(0), Xm[sub[tr]].std(0) + 1e-6
                tr_cols.append((Xm[sub[tr]] - m_) / s_); te_cols.append((Xm[sub[te]] - m_) / s_)
            return np.concatenate(tr_cols, 1), np.concatenate(te_cols, 1)
        return feats_fn

    oofA = {}
    for name, (a, b, c) in (("tier12", (1, 0, 0)), ("tier3", (0, 1, 0)), ("tier12+tier3", (1, 1, 0)), ("morpho", (0, 0, 1)),
                            ("morpho+tier12", (0, 0, 1) if False else (1, 0, 1)), ("morpho+tier3", (0, 1, 1)), ("tier12+tier3+morpho", (1, 1, 1))):
        p_tb, p_b = eval_block(make_fn(a, b, c))
        oofA[name] = dict(tb=p_tb, b=p_b)
        R["expA"][name] = dict(tb=float(np.mean(np.abs(p_tb - tb_h[idx_tb_q]))), tb_ci=cluster_bootstrap_ci(tb_h[idx_tb_q], p_tb, np.arange(len(idx_tb_q)), "mae")[1],
                               auc=float(roc_auc_score(y_b112_q, p_b)), auc_ci=cluster_bootstrap_ci(y_b112_q, p_b, np.arange(len(idx_b112_q)), "auc")[1],
                               dim=int(sum(v * d for v, d in zip((a, b, c), (X12.shape[1], h48.shape[1], Xm.shape[1])))))
    refs = {"tier12": "tier3", "tier12+tier3": "tier3", "morpho+tier12": "morpho", "morpho+tier3": "morpho",
            "tier12+tier3+morpho": "morpho", "tier3": "morpho"}
    for k, refk in refs.items():
        if k in oofA and refk in oofA:
            d_tb, p_tb, _ = cluster_paired_test(tb_h[idx_tb_q], oofA[k]["tb"], oofA[refk]["tb"], np.arange(len(idx_tb_q)), "mae")
            d_auc, p_auc, ci = delong_paired_p(y_b112_q, oofA[k]["b"], oofA[refk]["b"])
            R["expA"][k]["vs_ref"] = dict(ref=refk, tb_diff=float(d_tb), tb_p=float(p_tb), auc_diff=float(d_auc), auc_p=float(p_auc), auc_ci=ci)
    ths = np.linspace(0.30, 0.85, 23)
    R["expA"]["dca"] = {k: decision_curve(y_b112_q, oofA[k]["b"], ths) for k in oofA}
    R["expA"]["thresholds"] = [float(t) for t in ths]
    for k in oofA:
        print(f"  expA {k:22s}: tB {R['expA'][k]['tb']:.3f} ({R['expA'][k]['tb_ci'][0]:.2f}-{R['expA'][k]['tb_ci'][1]:.2f}) | AUC {R['expA'][k]['auc']:.3f} "
              f"({R['expA'][k]['auc_ci'][0]:.3f}-{R['expA'][k]['auc_ci'][1]:.3f}) | dim {R['expA'][k]['dim']}", flush=True)


def only_expA():
    p_json = os.path.join(OUTD, "unified_results.json")
    R = json.load(open(p_json, encoding="utf-8"))
    meta = dict(np.load(os.path.join(PROJ, "work", "f12", "meta.npz")))
    N = len(meta["vids"])
    hours = np.asarray(meta["hours"], np.float32)
    pnames = [str(p) for p in meta["phase_names"]]
    tb_h = np.asarray(meta["phase_start_h"], np.float64)[:, pnames.index("tB")]
    t_last = np.asarray(meta["t_last"], np.float64)
    idx_tb = np.where(np.isfinite(tb_h))[0]
    idx_b112 = np.where(t_last >= 112.0)[0]
    y_b112 = (np.isfinite(tb_h[idx_b112]) & (tb_h[idx_b112] <= 112.0)).astype(int)
    folds_all = kfold(N, 5, FOLD_SEED)
    run_expA(R, meta, hours, tb_h, t_last, idx_tb, idx_b112, y_b112, folds_all, sub_folds)
    with open(p_json, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1)
    write_tables(R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="no fold-seed sensitivity, no few-shot (smoke)")
    ap.add_argument("--skip-seeds", action="store_true")
    ap.add_argument("--skip-fewshot", action="store_true")
    ap.add_argument("--skip-staging", action="store_true")
    ap.add_argument("--only-staging", action="store_true", help="load unified_results.json, (re)compute staging on the GPU, merge, rewrite tables")
    ap.add_argument("--only-expA", action="store_true", help="load unified_results.json, recompute experiment A, merge, rewrite tables")
    a = ap.parse_args()
    if a.only_expA:
        only_expA()
        return
    if a.only_staging:
        only_staging()
        return
    t_start = time.time()
    meta = dict(np.load(os.path.join(PROJ, "work", "f12", "meta.npz")))
    N = len(meta["vids"])
    hours = np.asarray(meta["hours"], np.float32)
    pnames = [str(p) for p in meta["phase_names"]]
    tb_h = np.asarray(meta["phase_start_h"], np.float64)[:, pnames.index("tB")]
    t_last = np.asarray(meta["t_last"], np.float64)
    TE = np.array([{"A": 3, "B": 2, "C": 1}.get(str(v).strip(), np.nan) for v in meta["TE"]], np.float64)
    ICM = np.array([{"A": 3, "B": 2, "C": 1}.get(str(v).strip(), np.nan) for v in meta["ICM"]], np.float64)
    idx_tb = np.where(np.isfinite(tb_h))[0]
    idx_b112 = np.where(t_last >= 112.0)[0]
    y_b112 = (np.isfinite(tb_h[idx_b112]) & (tb_h[idx_b112] <= 112.0)).astype(int)
    idx_te, idx_icm = np.where(np.isfinite(TE))[0], np.where(np.isfinite(ICM))[0]
    const_tb = float(np.mean(tb_h[idx_tb]))
    print(f"[f15] cohorts: tB n={len(idx_tb)} (constant {const_tb:.3f} h), by-112h n={len(idx_b112)} (prevalence {y_b112.mean():.3f}), "
          f"TE n={len(idx_te)}, ICM n={len(idx_icm)}", flush=True)
    folds_all = kfold(N, 5, FOLD_SEED)
    folds_tb, folds_b112 = sub_folds(folds_all, idx_tb), sub_folds(folds_all, idx_b112)
    folds_te, folds_icm = sub_folds(folds_all, idx_te), sub_folds(folds_all, idx_icm)
    tr_e, va_e, te_e = three_way(N)
    tr563 = np.concatenate([tr_e, va_e])

    arms = {}
    for key, label in INT_SPECS:
        if os.path.exists(os.path.join(PROJ, "work", "f13", "strict_feats", f"{key}.npz")):
            arms[key] = load_internal(key, label)
    for name in EXT_NAMES:
        arms.update(load_external(name, hours))
    arms.update(trivial_arms(hours))
    print(f"[f15] {len(arms)} arms: {list(arms)}", flush=True)

    # Oocytor zero-shot targets (F13 protocol)
    Z_ooc = np.load(os.path.join(PROJ, "work", "f12c", "oocytor48.npz"))
    N_o = Z_ooc["x"].shape[0]
    y_ooc_t = torch.as_tensor(Z_ooc["t_h"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
    y_ooc_r = torch.as_tensor(Z_ooc["r_um"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
    y_ooc_dr = y_ooc_r - y_ooc_r[:, 0:1]
    y_ooc_sp = torch.as_tensor(Z_ooc["speed"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
    det_mask = torch.as_tensor(Z_ooc["cons_med"] > 0.3)[:, None].expand(N_o, NT)
    m_ooc_all = torch.arange(N_o)[:, None].expand(N_o, NT).reshape(-1).numpy()
    ok_ooc_sp = (det_mask.reshape(-1) & torch.isfinite(y_ooc_sp.reshape(-1))).numpy()
    m_ooc_sp = m_ooc_all[ok_ooc_sp]
    y_age = hours[:, np.arange(NT) * TP]
    ok_age = np.isfinite(y_age)
    emb_age = np.where(ok_age)[0]
    tr_a, te_a = np.isin(emb_age, tr563), np.isin(emb_age, te_e)

    R = {"arms": {}, "paired": {}, "seeds": {}, "fewshot": {}, "staging": {}, "expA": {}, "km_dca": {},
         "const_tb": const_tb, "prevalence": float(y_b112.mean()), "n": dict(tb=len(idx_tb), b112=len(idx_b112), te=len(idx_te), icm=len(idx_icm)),
         "fold_seed": FOLD_SEED}
    oof_store = {}
    dyn_path = os.path.join(PROJ, "work", "f14b", "dyn_feats.npy")

    def eval_clin(key, arm):
        r = {"label": arm.label, "kind": arm.kind, "tb": {}, "auc": {}, "te": None, "icm": None}
        oof_store[key] = {}
        for H, X in sorted(arm.clin.items()):
            X = np.nan_to_num(X.astype(np.float64), nan=0.0)
            p_tb, lam_tb = nested_ridge(X[idx_tb], tb_h[idx_tb], folds_tb)
            p_b, c_b = nested_logreg(X[idx_b112], y_b112, folds_b112)
            mae, mae_ci = cluster_bootstrap_ci(tb_h[idx_tb], p_tb, np.arange(len(idx_tb)), "mae")
            auc_pt, auc_ci = cluster_bootstrap_ci(y_b112, p_b, np.arange(len(idx_b112)), "auc")
            r["tb"][str(int(H))] = dict(mae=mae, ci=mae_ci, lam=lam_tb)
            r["auc"][str(int(H))] = dict(auc=auc_pt, ci=auc_ci, C=c_b)
            oof_store[key][H] = dict(tb=p_tb, b=p_b)
            if H == 48.0:
                p_te, _ = nested_ridge(X[idx_te], TE[idx_te], folds_te)
                p_icm, _ = nested_ridge(X[idx_icm], ICM[idx_icm], folds_icm)
                r["te"] = float(np.mean(np.abs(p_te - TE[idx_te])))
                r["icm"] = float(np.mean(np.abs(p_icm - ICM[idx_icm])))
        return r

    def eval_age_and_ooc(arm):
        out = {}
        if arm.app is not None:
            f_age = np.nan_to_num(arm.app[ok_age].astype(np.float64))
            A_tr, y_tr, A_te = f_age[tr_a], y_age[ok_age][tr_a], f_age[te_a]
            An_tr, An_te = standard(A_tr, A_te)
            in_tr, in_va = kfold(len(tr563), 5, seed=9)[0]
            m_itr, m_iva = np.isin(emb_age[tr_a], tr563[in_tr]), np.isin(emb_age[tr_a], tr563[in_va])
            best, best_l = 1e18, 100.0
            for l in LAMS:
                mv = np.mean(np.abs(ridge_fit(An_tr[m_itr], y_tr[m_itr], l).predict(An_tr[m_iva]) - y_tr[m_iva]))
                if mv < best:
                    best, best_l = mv, l
            p_age = ridge_fit(An_tr, y_tr, best_l).predict(An_te)
            pt, ci = cluster_bootstrap_ci(y_age[ok_age][te_a], p_age, emb_age[te_a], "mae")
            out["age"] = dict(mae=pt, ci=ci, lam=best_l, pred=p_age)
        if arm.ooc is not None:
            o_tok = torch.as_tensor(arm.ooc, dtype=torch.float32)
            ooc_p = f13.eval_ooc_preds(o_tok, y_ooc_t, y_ooc_sp, y_ooc_r, y_ooc_dr, det_mask, N_o)
            o_age_m, _ = cluster_bootstrap_ci(y_ooc_t.reshape(-1).numpy(), ooc_p["age"], m_ooc_all, "mae")
            o_age_r, o_age_r_ci = cluster_bootstrap_ci(y_ooc_t.reshape(-1).numpy(), ooc_p["age"], m_ooc_all, "r")
            o_sp_r, o_sp_r_ci = cluster_bootstrap_ci(y_ooc_sp.reshape(-1).numpy()[ok_ooc_sp], ooc_p["speed"], m_ooc_sp, "r")
            o_r_r, o_r_r_ci = cluster_bootstrap_ci(y_ooc_r.reshape(-1).numpy(), ooc_p["r_um"], m_ooc_all, "r")
            o_dr_r, _ = cluster_bootstrap_ci(y_ooc_dr.reshape(-1).numpy(), ooc_p["dr_um"], m_ooc_all, "r")
            out["ooc"] = dict(age_mae=o_age_m, age_r=o_age_r, age_r_ci=o_age_r_ci, speed_r=o_sp_r, speed_r_ci=o_sp_r_ci,
                              r_r=o_r_r, r_r_ci=o_r_r_ci, dr_r=o_dr_r, pred=ooc_p)
        return out

    for key, arm in arms.items():
        t0 = time.time()
        r = eval_clin(key, arm)
        if arm.kind != "triv":
            r.update(eval_age_and_ooc(arm))
        R["arms"][key] = r
        s48 = r["tb"].get("48", {})
        a48 = r["auc"].get("48", {})
        print(f"  {key:22s} | tB48 {s48.get('mae', float('nan')):.3f} | AUC48 {a48.get('auc', float('nan')):.3f} | "
              f"age {r.get('age', {}).get('mae', float('nan')):.2f} | ooc age r {r.get('ooc', {}).get('age_r', float('nan')):.3f} "
              f"speed r {r.get('ooc', {}).get('speed_r', float('nan')):.3f} | {time.time() - t0:.0f}s", flush=True)

    # ---- paired tests vs ours at 48 h and along horizons ----
    ref = "f12c_phys_dyn_20k"
    y_tb_np, y_b_np = tb_h[idx_tb], y_b112.astype(bool)
    for key in arms:
        if key == ref or key not in oof_store:
            continue
        R["paired"][key] = {}
        for H in sorted(set(oof_store[ref]) & set(oof_store[key])):
            d_tb, p_tb, _ = cluster_paired_test(y_tb_np, oof_store[ref][H]["tb"], oof_store[key][H]["tb"], np.arange(len(idx_tb)), "mae")
            d_auc, p_auc, ci_auc = delong_paired_p(y_b_np, oof_store[ref][H]["b"], oof_store[key][H]["b"])
            R["paired"][key][str(int(H))] = dict(tb_diff=float(d_tb), tb_p=float(p_tb), auc_diff=float(d_auc), auc_p=float(p_auc), auc_ci=ci_auc)
        # cross-species paired r tests (speed, age)
        if "ooc" in R["arms"][key] and "ooc" in R["arms"][ref]:
            po, pk = R["arms"][ref]["ooc"]["pred"], R["arms"][key]["ooc"]["pred"]
            d_sp, p_sp, _ = cluster_paired_test(y_ooc_sp.reshape(-1).numpy()[ok_ooc_sp], po["speed"], pk["speed"], m_ooc_sp, "r")
            d_ag, p_ag, _ = cluster_paired_test(y_ooc_t.reshape(-1).numpy(), po["age"], pk["age"], m_ooc_all, "r")
            R["paired"][key]["ooc"] = dict(speed_diff=float(d_sp), speed_p=float(p_sp), age_diff=float(d_ag), age_p=float(p_ag))
        if "age" in R["arms"][key] and "age" in R["arms"][ref]:
            d_ag, p_ag, _ = cluster_paired_test(y_age[ok_age][te_a], R["arms"][ref]["age"]["pred"], R["arms"][key]["age"]["pred"], emb_age[te_a], "mae")
            R["paired"][key]["age"] = dict(diff=float(d_ag), p=float(p_ag))
    # 1-plane vs 7-plane (8k) paired
    if "f13_1plane_f0" in oof_store:
        R["paired"]["7plane_vs_1plane"] = {}
        for H in sorted(set(oof_store["f12b_phys_dyn"]) & set(oof_store["f13_1plane_f0"])):
            d_tb, p_tb, _ = cluster_paired_test(y_tb_np, oof_store["f12b_phys_dyn"][H]["tb"], oof_store["f13_1plane_f0"][H]["tb"], np.arange(len(idx_tb)), "mae")
            d_auc, p_auc, ci_auc = delong_paired_p(y_b_np, oof_store["f12b_phys_dyn"][H]["b"], oof_store["f13_1plane_f0"][H]["b"])
            R["paired"]["7plane_vs_1plane"][str(int(H))] = dict(tb_diff=float(d_tb), tb_p=float(p_tb), auc_diff=float(d_auc), auc_p=float(p_auc), auc_ci=ci_auc)
    # v3: every arm vs the 60k three-seed ensemble (mean of OOF scores); same convention as above (diff = ours60k - arm)
    k60 = [k for k in OURS60K if k in oof_store]
    if len(k60) == len(OURS60K):
        ens = {H: {"tb": np.mean([oof_store[k][H]["tb"] for k in k60], 0), "b": np.mean([oof_store[k][H]["b"] for k in k60], 0)} for H in oof_store[k60[0]]}
        R["ens60k"] = {str(int(H)): dict(tb=float(np.mean(np.abs(ens[H]["tb"] - y_tb_np))), auc=float(roc_auc_score(y_b_np, ens[H]["b"]))) for H in ens}
        R["paired"]["vs60k"] = {}
        for key in arms:
            if key in k60 or key not in oof_store:
                continue
            R["paired"]["vs60k"][key] = {}
            for H in sorted(set(ens) & set(oof_store[key])):
                d_tb, p_tb, _ = cluster_paired_test(y_tb_np, ens[H]["tb"], oof_store[key][H]["tb"], np.arange(len(idx_tb)), "mae")
                d_auc, p_auc, ci_auc = delong_paired_p(y_b_np, ens[H]["b"], oof_store[key][H]["b"])
                R["paired"]["vs60k"][key][str(int(H))] = dict(tb_diff=float(d_tb), tb_p=float(p_tb), auc_diff=float(d_auc), auc_p=float(p_auc), auc_ci=ci_auc)
            if "ooc" in R["arms"][key]:
                pe = {f: np.mean([R["arms"][k]["ooc"]["pred"][f] for k in k60], 0) for f in ("speed", "age")}
                d_sp, p_sp, _ = cluster_paired_test(y_ooc_sp.reshape(-1).numpy()[ok_ooc_sp], pe["speed"], R["arms"][key]["ooc"]["pred"]["speed"], m_ooc_sp, "r")
                d_ag, p_ag, _ = cluster_paired_test(y_ooc_t.reshape(-1).numpy(), pe["age"], R["arms"][key]["ooc"]["pred"]["age"], m_ooc_all, "r")
                R["paired"]["vs60k"][key]["ooc"] = dict(speed_diff=float(d_sp), speed_p=float(p_sp), age_diff=float(d_ag), age_p=float(p_ag))
            if "age" in R["arms"][key]:
                pa = np.mean([R["arms"][k]["age"]["pred"] for k in k60], 0)
                d_ag, p_ag, _ = cluster_paired_test(y_age[ok_age][te_a], pa, R["arms"][key]["age"]["pred"], emb_age[te_a], "mae")
                R["paired"]["vs60k"][key]["age"] = dict(diff=float(d_ag), p=float(p_ag))
        print(f"  paired vs 60k ensemble: {len(R['paired']['vs60k'])} arms; ensemble tB48 {R['ens60k']['48']['tb']:.3f} AUC48 {R['ens60k']['48']['auc']:.3f}", flush=True)
    # experiment B paired: 7-plane mean vs F0 per external model (and VideoMAE tub vs 16f)
    R["paired"]["expB"] = {}
    for key in arms:
        if key.endswith("_7mean") or key.endswith("_7mean_tub") or key.endswith("_7mean_16f"):
            base = {"_7mean_tub": "_f0_tub", "_7mean_16f": "_f0_16f"}.get(key[key.rfind("_"):], "_f0")
            bk = key[:key.rfind("_")] + base
            if bk in oof_store:
                R["paired"]["expB"][key] = {}
                for H in sorted(set(oof_store[key]) & set(oof_store[bk])):
                    d_tb, p_tb, _ = cluster_paired_test(y_tb_np, oof_store[bk][H]["tb"], oof_store[key][H]["tb"], np.arange(len(idx_tb)), "mae")
                    d_auc, p_auc, ci_auc = delong_paired_p(y_b_np, oof_store[bk][H]["b"], oof_store[key][H]["b"])
                    R["paired"]["expB"][key][str(int(H))] = dict(tb_diff=float(d_tb), tb_p=float(p_tb), auc_diff=float(d_auc), auc_p=float(p_auc), auc_ci=ci_auc)

    # ---- few-shot at 48 h ----
    if not a.quick and not a.skip_fewshot:
        for key, arm in arms.items():
            if arm.kind == "triv" or "_plane" in key or key.endswith("_7max"):
                continue
            X = np.nan_to_num(arm.clin[48.0].astype(np.float64))
            R["fewshot"][key] = few_shot(X[idx_tb], tb_h[idx_tb], folds_tb)
            fs = R["fewshot"][key]
            print(f"  fewshot {key:22s}: 10% {fs['10']['mean']:.3f}±{fs['10']['std']:.3f}  25% {fs['25']['mean']:.3f}  50% {fs['50']['mean']:.3f}", flush=True)

    # ---- fold-seed sensitivity of the headline endpoints at 48 h ----
    if not a.quick and not a.skip_seeds:
        head = [k for k in ("f12c_phys_dyn_20k", "f12d_phys_dyn_60k_s0_60k", "dinov2_base_f0", "vit_mae_base_f0", "videomae_base_f0_tub", "videomae_base_f0_16f",
                            "dinov2_base_7mean", "vit_mae_base_7mean", "videomae_base_7mean_tub", "videomae_base_7mean_16f", "f12b_reg") if k in arms]
        for seed in (1, 2, 3, 4):
            fa = kfold(N, 5, seed)
            f_tb, f_b = sub_folds(fa, idx_tb), sub_folds(fa, idx_b112)
            for key in head:
                X = np.nan_to_num(arms[key].clin[48.0].astype(np.float64))
                p_tb, _ = nested_ridge(X[idx_tb], tb_h[idx_tb], f_tb)
                p_b, _ = nested_logreg(X[idx_b112], y_b112, f_b)
                R["seeds"].setdefault(key, {})[str(seed)] = dict(tb=float(np.mean(np.abs(p_tb - tb_h[idx_tb]))), auc=float(roc_auc_score(y_b112, p_b)))
            print(f"  seed {seed}: " + " | ".join(f"{k} tb {R['seeds'][k][str(seed)]['tb']:.3f} auc {R['seeds'][k][str(seed)]['auc']:.3f}" for k in head), flush=True)

    # ---- 16-phase staging ----
    if not a.quick and not a.skip_staging and not a.only_staging:
        y_phase = build_phase_labels(meta)
        present = np.unique(y_phase[y_phase >= 0])
        dyn = np.load(dyn_path) if os.path.exists(dyn_path) else None
        for key in ("dinov2_base_f0", "vit_mae_base_f0", "videomae_base_f0_tub", "dinov2_base_7mean", "vit_mae_base_7mean", "videomae_base_7mean_tub",
                    "f12b_reg", "f12c_phys_dyn_20k", *OURS60K):
            if key not in arms:
                continue
            arm = arms[key]
            if arm.causal is None:
                continue
            res = staging_protocols(arm.causal, arm.app, hours, y_phase, folds_all, present, dyn=dyn if key == "f12c_phys_dyn_20k" else None)
            R["staging"][key] = {k: {kk: vv for kk, vv in v.items() if kk not in ("emb", "yt", "yp")} for k, v in res.items()}
            print(f"  staging {key:22s}: " + " | ".join(f"{k} {v['macro_f1']:.3f}" for k, v in res.items()), flush=True)
        if dyn is not None:
            res = staging_cv([dyn[i] for i in range(N)], y_phase, folds_all, present, 0.5)
            R["staging"]["dyn_only"] = {kk: vv for kk, vv in res.items() if kk not in ("emb", "yt", "yp")}

    # ---- KM / DCA at 48 h: ours, morphokinetics, late fusion (inner-fold convex weights) ----
    if ref in oof_store:
        Xm = build_morpho(meta, 48.0).astype(np.float64)
        p_m, _ = nested_logreg(Xm[idx_b112], y_b112, folds_b112)
        ths = np.linspace(0.30, 0.85, 23)
        km_time = np.where(y_b112 == 1, tb_h[idx_b112], np.minimum(t_last[idx_b112], 120.0))

        def km_dca_block(p_o):
            p_fuse = np.zeros(len(y_b112))
            ws = []
            # leak-free: inner 4-fold on the training fold to pick the convex weight, then refit morpho on the full training fold
            for tr, te in folds_b112:
                idx = np.arange(len(tr))
                best, bw = -1, 0.5
                pm_in = np.zeros(len(tr))
                for k in range(4):
                    va = idx % 4 == k
                    A, B = standard(Xm[idx_b112][tr][~va], Xm[idx_b112][tr][va])
                    pm_in[va] = LogisticRegression(C=0.01, max_iter=3000).fit(A, y_b112[tr][~va]).predict_proba(B)[:, 1]
                for w in np.linspace(0, 1, 21):
                    sc = roc_auc_score(y_b112[tr], w * p_o[tr] + (1 - w) * pm_in)
                    if sc > best:
                        best, bw = sc, w
                A, B = standard(Xm[idx_b112][tr], Xm[idx_b112][te])
                pm_te = LogisticRegression(C=0.01, max_iter=3000).fit(A, y_b112[tr]).predict_proba(B)[:, 1]
                p_fuse[te] = bw * p_o[te] + (1 - bw) * pm_te
                ws.append(bw)
            q1, q2 = np.quantile(p_o, [1 / 3, 2 / 3])
            km_curves, lr_stat, lr_p = km_and_logrank(km_time, y_b112, np.digitize(p_o, [q1, q2]))
            return dict(morpho_auc=float(roc_auc_score(y_b112, p_m)), ours_auc=float(roc_auc_score(y_b112, p_o)), fuse_auc=float(roc_auc_score(y_b112, p_fuse)),
                        w=float(np.mean(ws)), logrank_stat=lr_stat, logrank_p=lr_p, thresholds=[float(t) for t in ths],
                        km_curves={str(k): [list(map(float, v[0])), list(map(float, v[1]))] for k, v in km_curves.items()},
                        tertile_incidence_112h=[float(np.interp(112.0, v[0], v[1])) for _, v in sorted(km_curves.items())],
                        dca_morpho=decision_curve(y_b112, p_m, ths), dca_ours=decision_curve(y_b112, p_o, ths), dca_fuse=decision_curve(y_b112, p_fuse, ths),
                        dca_all=[float(y_b112.mean() - (1 - y_b112.mean()) * (pt / (1 - pt))) for pt in ths],
                        dca_paired=delong_paired_p(y_b112, p_fuse, p_m))

        R["km_dca"] = km_dca_block(oof_store[ref][48.0]["b"])
        # v3: the same block for the 60k three-seed ensemble (mean of the OOF scores)
        k60 = [k for k in OURS60K if k in oof_store]
        if len(k60) == len(OURS60K):
            R["km_dca_60k"] = dict(seeds=list(k60), **km_dca_block(np.mean([oof_store[k][48.0]["b"] for k in k60], 0)))
            print(f"  KM/DCA 60k-ensemble: ours AUC {R['km_dca_60k']['ours_auc']:.3f}, fuse {R['km_dca_60k']['fuse_auc']:.3f} (w={R['km_dca_60k']['w']:.2f}), "
                  f"log-rank p={R['km_dca_60k']['logrank_p']:.4f}", flush=True)

    run_expA(R, meta, hours, tb_h, t_last, idx_tb, idx_b112, y_b112, folds_all, sub_folds)

    # ---- strip non-serialisable / bulky fields and save ----
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k not in ("pred", "_boot", "all")}
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, tuple):
            return list(clean(v) for v in o)
        return o
    R["elapsed_s"] = time.time() - t_start
    with open(os.path.join(OUTD, "unified_results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(R), f, indent=1)
    print(f"[f15] wrote unified_results.json ({time.time() - t_start:.0f}s)", flush=True)

    write_tables(R)
if __name__ == "__main__":
    main()
