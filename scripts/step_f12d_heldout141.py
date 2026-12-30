#!/usr/bin/env python
"""step_f12d_heldout141.py -- transductive-overlap audit: do the clinical advantages of the 60k model survive on the 141 embryos
that were FROZEN during pretraining (never seen, not even unlabelled), compared with the 563 pretraining embryos?
The out-of-fold predictions of the 5-fold protocol are valid on both subsets (the fold model never saw the label), so every arm's
OOF vector is simply split by the pretraining split (f12b.split_three_way, seed 0) and re-scored.  One protocol, paired tests
of the 60k three-seed ensemble against every baseline within each subset.
Run (GPU): python -I scripts/step_f12d_heldout141.py -> results/f12d/table_f12d_heldout141.csv, work/f12d/heldout141.json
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
e = load_mod("e", "step_f15_unified_eval.py")
st = load_mod("st", "step_f13_stats.py")
OUTD = os.path.join(PROJ, "results", "f12d")
os.makedirs(OUTD, exist_ok=True)
SEEDS60 = [f"f12d_phys_dyn_60k_s{S}_60k" for S in (0, 1, 2)]
REFS = ["f12c_phys_dyn_20k", "dinov2_base_f0", "dinov2_base_7max", "vit_mae_base_f0", "videomae_base_f0_tub", "videomae_base_7mean_tub"]
HS = [36.0, 48.0]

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

# the pretraining split of every internal arm (identical for all runs): 507 train / 56 val / 141 frozen test
tr_e, va_e, te_e = st.f12b.split_three_way(N, seed=0, val_frac=0.10)
tr563 = torch.cat([tr_e, va_e]).sort().values.numpy()
te141 = te_e.numpy()
print(f"[heldout141] split: train {len(tr_e)} / val {len(va_e)} / frozen test {len(te_e)}   ({time.time()-t0:.0f}s)", flush=True)
SUBSETS = {"frozen141": te141, "pretrain563": tr563, "all704": np.arange(N)}

# ---- OOF predictions per arm (one protocol)
clin = {}
for k in SEEDS60 + ["f12c_phys_dyn_20k"]:
    a = e.load_internal(k, k)
    clin[k] = {H: np.nan_to_num(a.clin[H].astype(np.float64)) for H in HS}
ext = {}
for name in e.EXT_NAMES:
    ext.update(e.load_external(name, hours))
for k in REFS:
    if k in ext:
        clin[k] = {H: np.nan_to_num(ext[k].clin[H].astype(np.float64)) for H in HS}
clin["morpho"] = {H: e.build_morpho(meta, H).astype(np.float64) for H in HS}
oof = {}
for k, XH in clin.items():
    oof[k] = {}
    for H in HS:
        p_tb, _ = e.nested_ridge(XH[H][idx_tb], y_tb_np, folds_tb)
        p_b, _ = e.nested_logreg(XH[H][idx_b112], y_b112, folds_b112)
        oof[k][H] = (p_tb, p_b)
    print(f"  oof {k:28s} ({time.time()-t0:.0f}s)", flush=True)
oof["ens60k"] = {H: (np.mean([oof[k][H][0] for k in SEEDS60], 0), np.mean([oof[k][H][1] for k in SEEDS60], 0)) for H in HS}


def score(y, p, clusters, kind):
    pt, ci = e.cluster_bootstrap_ci(y, p, clusters, kind)
    return float(pt), ci


rows, tests = [], []
ARMS = ["ens60k"] + SEEDS60 + REFS + ["morpho"]
for sname, emb in SUBSETS.items():
    m_tb, m_b = np.isin(idx_tb, emb), np.isin(idx_b112, emb)
    c_tb, c_b = np.arange(m_tb.sum()), np.arange(m_b.sum())
    print(f"\n=== {sname}: tB n={m_tb.sum()}, by-112h n={m_b.sum()} (prevalence {y_b_np[m_b].mean():.2f}) ===", flush=True)
    for k in ARMS:
        for H in HS:
            mae, mae_ci = score(y_tb_np[m_tb], oof[k][H][0][m_tb], c_tb, "mae")
            auc, auc_ci = score(y_b_np[m_b], oof[k][H][1][m_b], c_b, "auc")
            rows.append(dict(subset=sname, arm=k, H=int(H), n_tb=int(m_tb.sum()), n_b112=int(m_b.sum()), tb=mae, tb_lo=mae_ci[0], tb_hi=mae_ci[1],
                             auc=auc, auc_lo=auc_ci[0], auc_hi=auc_ci[1]))
        r = [x for x in rows if x["subset"] == sname and x["arm"] == k]
        print(f"  {k:28s} 36h tB {r[0]['tb']:.3f} [{r[0]['tb_lo']:.2f},{r[0]['tb_hi']:.2f}] AUC {r[0]['auc']:.3f} [{r[0]['auc_lo']:.3f},{r[0]['auc_hi']:.3f}] | "
              f"48h tB {r[1]['tb']:.3f} [{r[1]['tb_lo']:.2f},{r[1]['tb_hi']:.2f}] AUC {r[1]['auc']:.3f} [{r[1]['auc_lo']:.3f},{r[1]['auc_hi']:.3f}]", flush=True)
    for ref in REFS + ["morpho", "f12c_phys_dyn_20k"]:
        if ref == "f12c_phys_dyn_20k":
            continue
        for H in HS:
            d_tb, p_tb, _ = e.cluster_paired_test(y_tb_np[m_tb], oof["ens60k"][H][0][m_tb], oof[ref][H][0][m_tb], c_tb, "mae")
            d_auc, p_auc, ci = e.delong_paired_p(y_b_np[m_b], oof["ens60k"][H][1][m_b], oof[ref][H][1][m_b])
            tests.append(dict(subset=sname, cand="ens60k", ref=ref, H=int(H), dtB=float(d_tb), p_tb=float(p_tb), dAUC=float(d_auc), p_auc=float(p_auc),
                              dAUC_ci_lo=float(ci[0]), dAUC_ci_hi=float(ci[1])))
            print(f"    ens60k vs {ref:24s} H<={int(H)}: dtB {d_tb:+.3f} (p={p_tb:.3f}) | dAUC {d_auc:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] (p={p_auc:.3f})", flush=True)

# seen-minus-frozen gap of each arm (does OURS benefit more from having seen the embryo?)
print("\n=== pretrain563 minus frozen141 (negative tB / positive AUC = better on seen embryos) ===", flush=True)
gaps = []
for k in ARMS:
    for H in HS:
        a = [x for x in rows if x["subset"] == "pretrain563" and x["arm"] == k and x["H"] == int(H)][0]
        b = [x for x in rows if x["subset"] == "frozen141" and x["arm"] == k and x["H"] == int(H)][0]
        gaps.append(dict(arm=k, H=int(H), d_tb=a["tb"] - b["tb"], d_auc=a["auc"] - b["auc"]))
        print(f"  {k:28s} H<={int(H)}: dtB {a['tb']-b['tb']:+.3f}  dAUC {a['auc']-b['auc']:+.3f}", flush=True)

with open(os.path.join(OUTD, "table_f12d_heldout141.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
json.dump(dict(rows=rows, tests=tests, gaps=gaps, split=dict(train=len(tr_e), val=len(va_e), test=len(te_e))),
          open(os.path.join(PROJ, "work", "f12d", "heldout141.json"), "w"), indent=1, default=float)
print(f"[heldout141] wrote {OUTD}  ({time.time()-t0:.0f}s)", flush=True)
print("HELDOUT141-DONE", flush=True)
