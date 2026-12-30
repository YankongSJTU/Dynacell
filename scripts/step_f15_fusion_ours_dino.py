#!/usr/bin/env python
"""step_f15_fusion_ours_dino.py -- cheap 'room for improvement' probe: does concatenating our frozen features with
the strongest external static-appearance encoder (DINOv2) give the best of both worlds?  Same unified protocol
(folds, nested probes, paired tests) as step_f15_unified_eval.py; features standardised separately, concatenated.
Run (CPU node): python -I scripts/step_f15_fusion_ours_dino.py  -> work/f15/fusion_results.json"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(int(os.environ.get("F15_THREADS", "16")))
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
spec = importlib.util.spec_from_file_location("e", os.path.join(PROJ, "scripts", "step_f15_unified_eval.py"))
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)

t0 = time.time()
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
arms = {}
arms["f12c_phys_dyn_20k"] = e.load_internal("f12c_phys_dyn_20k", "ours")
for name in e.EXT_NAMES:
    arms.update(e.load_external(name, hours))


def zs(X):
    X = np.nan_to_num(X.astype(np.float64))
    return (X - X.mean(0)) / (X.std(0) + 1e-6)


def cat(keys, H):
    return np.concatenate([zs(arms[k].clin[H]) for k in keys], 1)


def eval_X(X, H):
    X = np.nan_to_num(X)
    p_tb, _ = e.nested_ridge(X[idx_tb], tb_h[idx_tb], folds_tb)
    p_b, _ = e.nested_logreg(X[idx_b112], y_b112, folds_b112)
    return dict(tb=float(np.mean(np.abs(p_tb - tb_h[idx_tb]))), auc=float(e.roc_auc_score(y_b112, p_b)), oof_tb=p_tb, oof_b=p_b)


def eval_app(keys):
    """appearance-age on the frozen test-141 from concatenated per-tubelet appearance tokens"""
    y_age = hours[:, np.arange(e.NT) * e.TP]
    ok = np.isfinite(y_age)
    emb_age = np.where(ok)[0]
    tr_e, va_e, te_e = e.three_way(N)
    tr563 = np.concatenate([tr_e, va_e])
    tr_a, te_a = np.isin(emb_age, tr563), np.isin(emb_age, te_e)
    X = np.concatenate([zs(arms[k].app[ok]) for k in keys], 1)
    A_tr, y_tr, A_te = X[tr_a], y_age[ok][tr_a], X[te_a]
    An_tr, An_te = e.standard(A_tr, A_te)
    in_tr, in_va = e.kfold(len(tr563), 5, seed=9)[0]
    m_itr, m_iva = np.isin(emb_age[tr_a], tr563[in_tr]), np.isin(emb_age[tr_a], tr563[in_va])
    best, best_l = 1e18, 100.0
    for l in e.LAMS:
        mv = np.mean(np.abs(e.ridge_fit(An_tr[m_itr], y_tr[m_itr], l).predict(An_tr[m_iva]) - y_tr[m_iva]))
        if mv < best:
            best, best_l = mv, l
    p_age = e.ridge_fit(An_tr, y_tr, best_l).predict(An_te)
    return float(np.mean(np.abs(p_age - y_age[ok][te_a])))


Xm = e.build_morpho(meta, 48.0).astype(np.float64)
combos = {
    "ours": ["f12c_phys_dyn_20k"],
    "dino_f0": ["dinov2_base_f0"],
    "dino_7max": ["dinov2_base_7max"],
    "ours+dino_f0": ["f12c_phys_dyn_20k", "dinov2_base_f0"],
    "ours+dino_7max": ["f12c_phys_dyn_20k", "dinov2_base_7max"],
    "ours+dino_7max+videomae_7mean_tub": ["f12c_phys_dyn_20k", "dinov2_base_7max", "videomae_base_7mean_tub"],
    "morpho+ours+dino_7max (concat)": ["morpho", "f12c_phys_dyn_20k", "dinov2_base_7max"],
}
arms["morpho"] = e.Arm("morpho", "morpho", "mor")
arms["morpho"].clin[36.0] = e.build_morpho(meta, 36.0).astype(np.float64)
arms["morpho"].clin[48.0] = Xm
res, oofs = {}, {}
for name, keys in combos.items():
    res[name] = {}
    for H in (36.0, 48.0):
        if not all(H in arms[k].clin for k in keys):
            continue
        r = eval_X(cat(keys, H), H)
        oofs[(name, H)] = (r.pop("oof_tb"), r.pop("oof_b"))
        res[name][str(int(H))] = r
        print(f"  {name:38s} H<={int(H)}: tB {r['tb']:.3f} | AUC {r['auc']:.3f}   ({time.time() - t0:.0f}s)", flush=True)
    if all(arms[k].app is not None for k in keys):
        res[name]["age"] = eval_app(keys)
        print(f"  {name:38s} age MAE {res[name]['age']:.2f}", flush=True)
# paired tests vs ours and vs the best single external
y_tb_np, y_b_np = tb_h[idx_tb], y_b112.astype(bool)
for name in combos:
    if name == "ours":
        continue
    res[name]["vs_ours"] = {}
    for H in (36, 48):
        if (name, H) in oofs and ("ours", H) in oofs:
            d_tb, p_tb, _ = e.cluster_paired_test(y_tb_np, oofs[(name, H)][0], oofs[("ours", H)][0], np.arange(len(idx_tb)), "mae")
            d_auc, p_auc, ci = e.delong_paired_p(y_b_np, oofs[(name, H)][1], oofs[("ours", H)][1])
            res[name]["vs_ours"][str(H)] = dict(tb_diff=float(d_tb), tb_p=float(p_tb), auc_diff=float(d_auc), auc_p=float(p_auc), auc_ci=ci)
            print(f"  {name:38s} H<={H} vs ours: dtB {d_tb:+.3f} (p={p_tb:.3f}) | dAUC {d_auc:+.3f} (p={p_auc:.3f})", flush=True)
os.makedirs(os.path.join(PROJ, "work", "f15"), exist_ok=True)
json.dump(res, open(os.path.join(PROJ, "work", "f15", "fusion_results.json"), "w"), indent=1)
print("FUSION-DONE", flush=True)
