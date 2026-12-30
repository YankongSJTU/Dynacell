#!/usr/bin/env python
"""step_f12d_steps_eval.py -- pretraining-steps scaling read-out for the f12d runs (phys+dyn):
   60k family (f12d_phys_dyn_60k_s*), 100k family (f12d_phys_dyn_100k_s*), annealed 20k controls (f12d_phys_dyn_20k_s{1,2};
   the paper's 20k run is seed 0).

A. Holdout PSNR and inner-validation curve for every run / snapshot (eval JSONs + val_log.txt).
B. ONE protocol (step_f15_unified_eval.py: RandomState(0) folds, nested ridge / logistic probes, DeLong, clustered bootstrap)
   at <=48 h for every snapshot: tB MAE, by-112 h AUC, appearance age, Oocytor zero-shot speed r, paired against the paper's
   f12c_phys_dyn_20k.  Strict features are extracted with step_f13_stats.extract_internal_strict and cached in
   work/f13/strict_feats/<key>.npz (so the arms can be added to the main unified eval unchanged).
Run (GPU):  python -I scripts/step_f12d_steps_eval.py
  -> work/f12d/steps_eval.json, results/f12d/table_f12d_steps.csv, results/f12d/step_f12d_steps_scaling.png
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
e = load_mod("e", "step_f15_unified_eval.py")      # one-protocol helpers (folds, probes, paired tests)
st = load_mod("st", "step_f13_stats.py")           # extract_internal_strict + Oocytor read-out
OUTD = os.path.join(PROJ, "results", "f12d")
os.makedirs(OUTD, exist_ok=True)
os.makedirs(os.path.join(PROJ, "work", "f12d"), exist_ok=True)

SEEDS = (0, 1, 2)
FAMS = [("60k", 60000, (0, 1, 2)), ("100k", 100000, (0, 1, 2)), ("20k", 20000, (1, 2))]   # (family, steps, seeds)
SNAP_STEPS = {"20k": 20000, "40k": 40000, "60k": 60000, "80k": 80000}
REFS = [("8k_s0", 8000, "f12b_phys_dyn"), ("8k_s1", 8000, "f13_phys_dyn_s1"), ("8k_s2", 8000, "f13_phys_dyn_s2"),
        ("20k_s0", 20000, "f12c_phys_dyn_20k")]    # paper arms: strict features already cached in work/f13/strict_feats
PAPER20K = "f12c_phys_dyn_20k"


def snaps_for(fam, steps):
    """(tag, ckpt, eval json) for every snapshot of a family; the annealed final carries the family tag"""
    out = [(t, f"mae_{s}.pt", f"mae_{s}.json") for t, s in SNAP_STEPS.items() if s < steps]
    out.append((fam, "mae_last.pt", "mae_last.json"))
    out.append(("best", "mae_best.pt", "eval.json"))
    return out


def key_of(fam, S, tag):
    return f"f12d_phys_dyn_{fam}_s{S}_{tag}"


# ------------------------------------------------------------------ A. holdout PSNR + val curves
def read_val_log(p):
    return np.loadtxt(p, ndmin=2) if os.path.exists(p) else None     # step, loss, tube, c12, dz, gxy


holdout, val_curves = {}, {}
for tag, steps, key in REFS:
    p = os.path.join(PROJ, "work", key, "eval.json")
    if os.path.exists(p):
        j = json.load(open(p))
        holdout[key] = dict(fam=tag[:-3], seed=tag[-2:], snap=tag[:-3], steps=int(j["ckpt_step"]),
                            tube=float(j["psnr_tube_0"]["model"]), c12=float(j["psnr_causal_12"]["model"]))
for fam, steps, seeds in FAMS:
    for S in seeds:
        od = os.path.join(PROJ, "work", f"f12d_phys_dyn_{fam}_s{S}")
        vl = read_val_log(os.path.join(od, "val_log.txt"))
        if vl is not None and len(vl):
            vs = vl[:, 3] + 0.5 * vl[:, 2]
            k = min(5, len(vl))
            val_curves[f"{fam}_s{S}"] = dict(fam=fam, seed=S, step=vl[:, 0].tolist(), tube=vl[:, 2].tolist(), c12=vl[:, 3].tolist(),
                                             best_step=int(vl[int(np.argmax(vs)), 0]), last=float(vs[-1]), best=float(vs.max()),
                                             last5_slope_per10k=float(np.polyfit(vl[-k:, 0], vs[-k:], 1)[0] * 1e4) if k >= 3 else float("nan"),
                                             last5_gain=float(vs[-1] - vs[-k]))
        for tag, ck, js in snaps_for(fam, steps):
            p = os.path.join(od, js)
            if not os.path.exists(p):
                continue
            j = json.load(open(p))
            holdout[key_of(fam, S, tag)] = dict(fam=fam, seed=f"s{S}", snap=tag, steps=int(j["ckpt_step"]),
                                                tube=float(j["psnr_tube_0"]["model"]), c12=float(j["psnr_causal_12"]["model"]))
print(f"[f12d-eval] A: {len(holdout)} snapshot evals, {len(val_curves)} val curves  ({time.time()-t0:.0f}s)", flush=True)
for k, v in val_curves.items():
    print(f"  {k:8s}: val last {v['last']:.2f} (best {v['best']:.2f} @ {v['best_step']}), "
          f"last-5 slope {v['last5_slope_per10k']:+.2f} dB / 10k steps", flush=True)

# ------------------------------------------------------------------ B. strict features + ONE protocol at <=48 h
vid = st.f12b.Videos()
hours_t = torch.as_tensor(vid.meta["hours"], dtype=torch.float32)
Z_ooc = np.load(os.path.join(PROJ, "work", "f12c", "oocytor48.npz"))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
feat_dir = os.path.join(PROJ, "work", "f13", "strict_feats")


def ensure_feats(key, rel_ck):
    cp = os.path.join(feat_dir, f"{key}.npz")
    if os.path.exists(cp):
        return True
    d0 = st.extract_internal_strict(rel_ck, False, vid, hours_t, Z_ooc["x"], dev)
    if d0 is None:
        print(f"  [skip] {key}: no checkpoint {rel_ck}", flush=True)
        return False
    np.savez_compressed(cp, **d0)
    print(f"  extracted {key}  ({time.time()-t0:.0f}s)", flush=True)
    return True


arms = {}
for tag, steps, key in REFS:
    if os.path.exists(os.path.join(feat_dir, f"{key}.npz")):
        arms[key] = steps
for fam, steps, seeds in FAMS:
    for S in seeds:
        for tag, ck, js in snaps_for(fam, steps):
            key = key_of(fam, S, tag)
            if tag == "best" and holdout.get(key, {}).get("steps") == steps:
                continue                                                   # identical to the annealed final
            if ensure_feats(key, f"work/f12d_phys_dyn_{fam}_s{S}/{ck}"):
                arms[key] = holdout.get(key, {}).get("steps", SNAP_STEPS.get(tag, steps if tag == fam else 0))
print(f"[f12d-eval] B: {len(arms)} arms under the one protocol  ({time.time()-t0:.0f}s)", flush=True)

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

N_o = Z_ooc["x"].shape[0]
y_ooc_t = torch.as_tensor(Z_ooc["t_h"], dtype=torch.float32).view(N_o, e.NT, e.TP).mean(2)
y_ooc_r = torch.as_tensor(Z_ooc["r_um"], dtype=torch.float32).view(N_o, e.NT, e.TP).mean(2)
y_ooc_dr = y_ooc_r - y_ooc_r[:, 0:1]
y_ooc_sp = torch.as_tensor(Z_ooc["speed"], dtype=torch.float32).view(N_o, e.NT, e.TP).mean(2)
det_mask = torch.as_tensor(Z_ooc["cons_med"] > 0.3)[:, None].expand(N_o, e.NT)
m_ooc_all = torch.arange(N_o)[:, None].expand(N_o, e.NT).reshape(-1).numpy()
ok_ooc_sp = (det_mask.reshape(-1) & torch.isfinite(y_ooc_sp.reshape(-1))).numpy()
m_ooc_sp = m_ooc_all[ok_ooc_sp]
y_age = hours[:, np.arange(e.NT) * e.TP]
ok_age = np.isfinite(y_age)
emb_age = np.where(ok_age)[0]
tr_e, va_e, te_e = e.three_way(N)
tr563 = np.concatenate([tr_e, va_e])
tr_a, te_a = np.isin(emb_age, tr563), np.isin(emb_age, te_e)
in_tr, in_va = e.kfold(len(tr563), 5, seed=9)[0]
m_itr, m_iva = np.isin(emb_age[tr_a], tr563[in_tr]), np.isin(emb_age[tr_a], tr563[in_va])


def eval_age(app):
    X = np.nan_to_num(app[ok_age].astype(np.float64))
    A_tr, y_tr, A_te = X[tr_a], y_age[ok_age][tr_a], X[te_a]
    An_tr, An_te = e.standard(A_tr, A_te)
    best, best_l = 1e18, 100.0
    for l in e.LAMS:
        mv = np.mean(np.abs(e.ridge_fit(An_tr[m_itr], y_tr[m_itr], l).predict(An_tr[m_iva]) - y_tr[m_iva]))
        if mv < best:
            best, best_l = mv, l
    p_age = e.ridge_fit(An_tr, y_tr, best_l).predict(An_te)
    return float(np.mean(np.abs(p_age - y_age[ok_age][te_a])))


def eval_ooc(ooc):
    p = e.f13.eval_ooc_preds(torch.as_tensor(ooc, dtype=torch.float32), y_ooc_t, y_ooc_sp, y_ooc_r, y_ooc_dr, det_mask, N_o)
    sp_r, sp_ci = e.cluster_bootstrap_ci(y_ooc_sp.reshape(-1).numpy()[ok_ooc_sp], p["speed"], m_ooc_sp, "r")
    ag_r, _ = e.cluster_bootstrap_ci(y_ooc_t.reshape(-1).numpy(), p["age"], m_ooc_all, "r")
    return float(sp_r), sp_ci, float(ag_r)


res, oofs = {}, {}
for key, steps in arms.items():
    a = e.load_internal(key, key)
    X = np.nan_to_num(a.clin[48.0].astype(np.float64))
    p_tb, _ = e.nested_ridge(X[idx_tb], tb_h[idx_tb], folds_tb)
    p_b, _ = e.nested_logreg(X[idx_b112], y_b112, folds_b112)
    mae, mae_ci = e.cluster_bootstrap_ci(tb_h[idx_tb], p_tb, np.arange(len(idx_tb)), "mae")
    auc, auc_ci = e.cluster_bootstrap_ci(y_b112, p_b, np.arange(len(idx_b112)), "auc")
    sp_r, sp_ci, ag_r = eval_ooc(a.ooc)
    oofs[key] = (p_tb, p_b)
    res[key] = dict(steps=int(steps), tb=float(mae), tb_ci=mae_ci, auc=float(auc), auc_ci=auc_ci,
                    age=eval_age(a.app), ooc_speed_r=sp_r, ooc_speed_ci=sp_ci, ooc_age_r=ag_r,
                    tube=holdout.get(key, {}).get("tube"), c12=holdout.get(key, {}).get("c12"))
    print(f"  {key:32s} step {steps:6d} | tB48 {mae:.3f} [{mae_ci[0]:.2f},{mae_ci[1]:.2f}] | AUC48 {auc:.3f} [{auc_ci[0]:.3f},{auc_ci[1]:.3f}] "
          f"| age {res[key]['age']:.2f} | ooc speed r {sp_r:.3f}  ({time.time()-t0:.0f}s)", flush=True)

# paired tests vs the paper's 20k run (d = arm - paper; dtB > 0 = worse, dAUC > 0 = better)
y_tb_np, y_b_np = tb_h[idx_tb], y_b112.astype(bool)


def paired(ptb, pb, ref_key):
    d_tb, p_tb_, _ = e.cluster_paired_test(y_tb_np, ptb, oofs[ref_key][0], np.arange(len(idx_tb)), "mae")
    d_auc, p_auc, ci = e.delong_paired_p(y_b_np, pb, oofs[ref_key][1])
    return dict(dtB=float(d_tb), p_tb=float(p_tb_), dAUC=float(d_auc), p_auc=float(p_auc), dAUC_ci=ci)


for key in res:
    if key != PAPER20K:
        res[key].update(paired(*oofs[key], PAPER20K))

# seed ensembles (mean of OOF predictions): annealed checkpoints and the mid-schedule snapshots of each run
ENS_SPECS = [("annealed 20k (3 seeds)", 20000, [PAPER20K] + [key_of("20k", S, "20k") for S in (1, 2)])]
for fam, steps, seeds in FAMS:
    if fam == "20k":
        continue
    ENS_SPECS.append((f"{fam} run, {fam} annealed", steps, [key_of(fam, S, fam) for S in seeds]))
    for tag, s in SNAP_STEPS.items():
        if s < steps:
            ENS_SPECS.append((f"{fam} run, {tag} snapshot", s, [key_of(fam, S, tag) for S in seeds]))
ens = {}
e60 = [k for k in (key_of("60k", S, "60k") for S in SEEDS) if k in oofs]      # the annealed 60k ensemble = second reference
for label, steps, ks in ENS_SPECS:
    ks = [k for k in ks if k in oofs]
    if len(ks) < 2:
        continue
    ptb, pb = np.mean([oofs[k][0] for k in ks], 0), np.mean([oofs[k][1] for k in ks], 0)
    ens[label] = dict(steps=steps, n=len(ks), keys=ks, tb=float(np.mean(np.abs(ptb - y_tb_np))), auc=float(e.roc_auc_score(y_b_np, pb)), **paired(ptb, pb, PAPER20K))
    if len(e60) == 3 and set(ks) != set(e60):
        d_tb, p_tb_, _ = e.cluster_paired_test(y_tb_np, ptb, np.mean([oofs[k][0] for k in e60], 0), np.arange(len(idx_tb)), "mae")
        d_auc, p_auc, ci = e.delong_paired_p(y_b_np, pb, np.mean([oofs[k][1] for k in e60], 0))
        ens[label]["vs_60k"] = dict(dtB=float(d_tb), p_tb=float(p_tb_), dAUC=float(d_auc), p_auc=float(p_auc), dAUC_ci=ci)
    print(f"  ensemble {label:30s} (n={len(ks)}): tB {ens[label]['tb']:.3f} AUC {ens[label]['auc']:.3f} | vs paper20k dtB {ens[label]['dtB']:+.3f} "
          f"(p={ens[label]['p_tb']:.3f}) dAUC {ens[label]['dAUC']:+.3f} (p={ens[label]['p_auc']:.3f})"
          + (f" | vs 60k dtB {ens[label]['vs_60k']['dtB']:+.3f} (p={ens[label]['vs_60k']['p_tb']:.3f}) dAUC {ens[label]['vs_60k']['dAUC']:+.3f} (p={ens[label]['vs_60k']['p_auc']:.3f})" if ens[label].get("vs_60k") else ""),
          flush=True)

# ------------------------------------------------------------------ aggregate table
S3 = list(SEEDS)
GROUPS = [("8k", 8000, ["f12b_phys_dyn", "f13_phys_dyn_s1", "f13_phys_dyn_s2"]),
          ("20k annealed (3 seeds)", 20000, [PAPER20K] + [key_of("20k", S, "20k") for S in (1, 2)])]
for fam, steps, seeds in (("60k", 60000, S3), ("100k", 100000, S3)):
    for tag, s in SNAP_STEPS.items():
        if s < steps:
            GROUPS.append((f"{tag} snapshot in {fam} run", s, [key_of(fam, S, tag) for S in seeds]))
    GROUPS.append((f"{fam} annealed (3 seeds)", steps, [key_of(fam, S, fam) for S in seeds]))


def ms(keys, f):
    v = [f(res[k]) for k in keys if k in res and f(res[k]) is not None and np.isfinite(f(res[k]))]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (float("nan"), float("nan"), 0)


rows = []
for name, steps, keys in GROUPS:
    r = dict(arm=name, steps=steps)
    for col, f in (("tube_psnr", lambda d: d["tube"]), ("c12_psnr", lambda d: d["c12"]), ("tB48_mae_h", lambda d: d["tb"]),
                   ("AUC48", lambda d: d["auc"]), ("age_mae_h", lambda d: d["age"]), ("ooc_speed_r", lambda d: d["ooc_speed_r"])):
        m, s, n = ms(keys, f)
        r[f"{col}_mean"], r[f"{col}_sd"], r[f"{col}_n"] = m, s, n
    en = next((v for lab, v in ens.items() if v["steps"] == steps and len(v["keys"]) == 3 and all(k in keys for k in v["keys"]) and len(keys) == 3), None)
    r.update(ens_tb=en and en["tb"], ens_auc=en and en["auc"], ens_p_tb=en and en["p_tb"], ens_p_auc=en and en["p_auc"])
    rows.append(r)
    print(f"  {name:30s} n={r['tB48_mae_h_n']} | tube {r['tube_psnr_mean']:.2f}±{r['tube_psnr_sd']:.2f} c12 {r['c12_psnr_mean']:.2f}±{r['c12_psnr_sd']:.2f} | "
          f"tB48 {r['tB48_mae_h_mean']:.3f}±{r['tB48_mae_h_sd']:.3f} AUC48 {r['AUC48_mean']:.3f}±{r['AUC48_sd']:.3f} | "
          f"age {r['age_mae_h_mean']:.2f} speed r {r['ooc_speed_r_mean']:.3f}", flush=True)
with open(os.path.join(OUTD, "table_f12d_steps.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
json.dump(dict(arms=res, ensemble=ens, holdout=holdout, val_curves=val_curves, groups=rows, n=dict(tb=len(idx_tb), b112=len(idx_b112))),
          open(os.path.join(PROJ, "work", "f12d", "steps_eval.json"), "w"), indent=1, default=float)

# ------------------------------------------------------------------ figure (paper chrome; seeds = validated categorical slots 1-3)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "figure.dpi": 300, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9,
                     "axes.edgecolor": "#c3c2b7", "xtick.color": "#898781", "ytick.color": "#898781", "axes.labelcolor": "#52514e",
                     "text.color": "#0b0b0b"})
INK, INK2, MUTED, GRID_C = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SEED_C = {0: "#2a78d6", 1: "#eb6834", 2: "#1baf7a"}      # validated slots 1-3 (all-pairs CVD dE 9.2, normal 24.0)
FAM_LS = {"60k": "-", "100k": "--", "20k": ":"}
C_OURS, C_60K = "#b91c1c", "#52514e"
try:
    U = json.load(open(os.path.join(PROJ, "work", "f15", "unified_results.json")))
    dino_tb = float(U["arms"]["dinov2_base_7max"]["tb"]["48"]["mae"])
    dino_auc = float(U["arms"]["dinov2_base_7max"]["auc"]["48"]["auc"])
except Exception:
    dino_tb, dino_auc = 8.636, 0.596
const_tb = 8.77        # constant-baseline tB MAE (paper); NB unified_results.json["const_tb"] is the constant *prediction* (~111 h), not its MAE
XLIM, GUT = (0, 135), 112  # right-hand gutter (x > 110) carries direct labels / legends, no data
K = 1e3

fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), facecolor="white")
fig.suptitle("Pretraining-steps scaling: phys+dyn 8.1M, 60k and 100k steps x 3 seeds (one evaluation protocol)",
             fontsize=11.6, fontweight="bold", color=INK, y=0.975)


def panel(ax, letter, title, sub=""):
    nl = sub.count("\n") + 1 if sub else 0
    ax.text(-0.012, 1.0 + 0.045 * nl, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=INK, va="bottom", ha="right")
    ax.set_title(title, fontsize=9.2, color=INK, loc="left", pad=8 + 11 * nl)
    if sub:
        ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=7.4, color=MUTED, va="bottom", linespacing=1.35)
    ax.grid(axis="y", color=GRID_C, ls="--", lw=0.7)
    ax.set_axisbelow(True)


def grp(name):
    return next((r for r in rows if r["arm"] == name), None)


# A. inner-validation score vs step (one line per run; solid = 60k run, dashed = 100k run)
ax = axes[0, 0]
for k, v in val_curves.items():
    xs, ys = np.array(v["step"]) / K, np.array(v["c12"]) + 0.5 * np.array(v["tube"])
    c, ls = SEED_C[v["seed"]], FAM_LS.get(v["fam"], "-")
    ax.plot(xs, ys, lw=1.3, color=c, ls=ls, label=f"{v['fam']} run, seed {v['seed']}")
    ax.plot(xs[-1], ys[-1], "o", ms=5.5, color=c, mec="white", mew=1.0)
    if v["fam"] == "100k":      # the three seeds end within ~0.1 dB of each other -> stagger the labels vertically
        ax.annotate(f"{v['fam']} s{v['seed']} {ys[-1]:.2f}", (xs[-1], ys[-1]), xytext=(5, {0: 7, 1: 0, 2: -7}[v["seed"]]), textcoords="offset points",
                    va="center", fontsize=7.0, color=INK2)
for s in (20, 40, 60, 80):
    ax.axvline(s, color=GRID_C, lw=0.9)
ax.set_xlabel("pretraining steps (thousands)")
ax.set_ylabel("val-56 score  c12 + 0.5·tube  (dB)")
ax.set_xlim(*XLIM)
panel(ax, "A", "Inner-validation score vs pretraining steps", "thin lines = one run; solid = 60k run, dashed = 100k run; hairlines = snapshot steps")
ax.legend(loc="lower right", frameon=False, fontsize=7.2, ncol=2)

# B. frozen-141 reconstruction PSNR vs steps (mean +/- sd over seeds), one line per family
ax = axes[0, 1]
lo_, hi_ = np.inf, -np.inf
for fam, c in (("60k", C_60K), ("100k", C_OURS)):
    g = sorted([r for r in rows if (f"in {fam} run" in r["arm"]) or r["arm"] == f"{fam} annealed (3 seeds)"], key=lambda r: r["steps"])
    for col, mk in (("tube_psnr", "o"), ("c12_psnr", "s")):
        xs = [r["steps"] / K for r in g if r[f"{col}_n"] >= 1]
        ys = [r[f"{col}_mean"] for r in g if r[f"{col}_n"] >= 1]
        ye = [r[f"{col}_sd"] if r[f"{col}_n"] > 1 else 0 for r in g if r[f"{col}_n"] >= 1]
        if not xs:
            continue
        ax.errorbar(xs, ys, yerr=ye, marker=mk, ms=5.0, capsize=2.5, lw=1.6 if fam == "100k" else 1.2, color=c, mec="white", mew=0.8,
                    ls=FAM_LS[fam], label=f"{fam} run: {'tube 90% mask' if col == 'tube_psnr' else 'causal, 12 future frames'}")
        if fam == "100k":
            ax.annotate(f"{fam} {'tube' if col == 'tube_psnr' else 'c12'}: {ys[-1]:.2f} dB", (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=7.0, color=INK2)
        else:
            ax.annotate(f"{fam} {'tube' if col == 'tube_psnr' else 'c12'} {ys[-1]:.2f}", (xs[-1], ys[-1]), xytext=(0, 9 if col == "tube_psnr" else -9),
                        textcoords="offset points", ha="center", va="bottom" if col == "tube_psnr" else "top", fontsize=7.0, color=INK2)
        lo_, hi_ = min(lo_, min(ys)), max(hi_, max(ys))
p20 = grp("20k annealed (3 seeds)")
if p20:
    for col, mk in (("tube_psnr", "o"), ("c12_psnr", "s")):
        ax.plot([20], [p20[f"{col}_mean"]], marker=mk, ms=8, mfc="none", mec=INK, mew=1.4, ls="none", label="20k annealed (3 seeds)" if col == "tube_psnr" else None)
        lo_, hi_ = min(lo_, p20[f"{col}_mean"]), max(hi_, p20[f"{col}_mean"])
ax.set_xlabel("pretraining steps (thousands)")
ax.set_ylabel("reconstruction PSNR (dB), unseen 141")
ax.set_xlim(*XLIM)
ax.set_ylim(lo_ - 0.6, hi_ + 0.45)
panel(ax, "B", "Frozen-141 reconstruction PSNR vs steps", "mean ± sd over seeds; ○ □ = annealed 20k (3 seeds); lower pair = causal, 12 future frames")
ax.legend(loc="center right", frameon=False, fontsize=6.8)

# C / D. one-protocol <=48 h read-outs vs steps
ax = axes[1, 0]
for fam, c in (("60k", C_60K), ("100k", C_OURS)):
    g = sorted([r for r in rows if (f"in {fam} run" in r["arm"]) or r["arm"] == f"{fam} annealed (3 seeds)"], key=lambda r: r["steps"])
    g = [r for r in g if r["tB48_mae_h_n"] >= 1]
    xs = [r["steps"] / K for r in g]
    ys = [r["tB48_mae_h_mean"] for r in g]
    ye = [r["tB48_mae_h_sd"] if r["tB48_mae_h_n"] > 1 else 0 for r in g]
    ax.errorbar(xs, ys, yerr=ye, marker="o", ms=5.0, capsize=2.5, lw=1.6 if fam == "100k" else 1.2, color=c, mec="white", mew=0.8,
                ls=FAM_LS[fam], label=f"{fam} run, mean ± sd")
    if fam == "100k":
        ax.annotate(f"{fam} annealed {ys[-1]:.3f} h", (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=7.0, color=INK2)
    else:
        ax.annotate(f"{fam} annealed {ys[-1]:.3f} h", (xs[-1], ys[-1]), xytext=(-7, -7), textcoords="offset points", ha="right", va="top", fontsize=7.0, color=INK2)
    g_last = g[-1]
    ax.plot([g_last["steps"] / K], [g_last["tB48_mae_h_mean"]], "D", ms=7, mfc=c, mec="white", mew=0.8, ls="none")
ys_all = [r["tB48_mae_h_mean"] for r in rows if r["tB48_mae_h_n"] >= 1]
if p20:
    ax.plot([20], [p20["tB48_mae_h_mean"]], "D", ms=8, mfc="none", mec=INK, mew=1.4, ls="none")
    ys_all.append(p20["tB48_mae_h_mean"])
ax.axhline(const_tb, color=MUTED, ls="--", lw=0.9)
ax.axhline(dino_tb, color=MUTED, ls=":", lw=1.0)
ax.set_xlabel("pretraining steps (thousands)")
ax.set_ylabel("tB MAE (h), strict ≤48 h frames")
ax.set_xlim(*XLIM)
ax.set_ylim(min(min(ys_all), dino_tb, const_tb) - 0.12, max(max(ys_all), dino_tb, const_tb) + 0.12)
panel(ax, "C", "Blastulation time tB, strict ≤48 h input (n=468)",
      f"ours (phys+dyn), mean ± sd over seeds; ◆ = annealed end of run, ◇ = annealed 20k (3 seeds); lower is better\n"
      f"dashed = constant baseline {const_tb:.2f} h; dotted = DINOv2-base 7-plane max {dino_tb:.3f} h; nested ridge")
ax.legend(loc="upper right", frameon=False, fontsize=7.2)

ax = axes[1, 1]
for fam, c in (("60k", C_60K), ("100k", C_OURS)):
    g = sorted([r for r in rows if (f"in {fam} run" in r["arm"]) or r["arm"] == f"{fam} annealed (3 seeds)"], key=lambda r: r["steps"])
    g = [r for r in g if r["AUC48_n"] >= 1]
    xs = [r["steps"] / K for r in g]
    ys = [r["AUC48_mean"] for r in g]
    ye = [r["AUC48_sd"] if r["AUC48_n"] > 1 else 0 for r in g]
    ax.errorbar(xs, ys, yerr=ye, marker="o", ms=5.0, capsize=2.5, lw=1.6 if fam == "100k" else 1.2, color=c, mec="white", mew=0.8,
                ls=FAM_LS[fam], label=f"{fam} run, mean ± sd")
    if fam == "100k":
        ax.annotate(f"{fam} annealed {ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=7.0, color=INK2)
    else:
        ax.annotate(f"{fam} annealed {ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(-7, 7), textcoords="offset points", ha="right", va="bottom", fontsize=7.0, color=INK2)
    ax.plot([g[-1]["steps"] / K], [g[-1]["AUC48_mean"]], "D", ms=7, mfc=c, mec="white", mew=0.8, ls="none")
ys_all = [r["AUC48_mean"] for r in rows if r["AUC48_n"] >= 1]
if p20:
    ax.plot([20], [p20["AUC48_mean"]], "D", ms=8, mfc="none", mec=INK, mew=1.4, ls="none")
    ys_all.append(p20["AUC48_mean"])
ax.axhline(0.5, color=MUTED, ls="--", lw=0.9)
ax.axhline(dino_auc, color=MUTED, ls=":", lw=1.0)
ax.set_xlabel("pretraining steps (thousands)")
ax.set_ylabel("AUC, blastulation by 112 h (n=516)")
ax.set_xlim(*XLIM)
ax.set_ylim(min(min(ys_all), 0.5) - 0.015, max(max(ys_all), dino_auc) + 0.02)
panel(ax, "D", "Blastulation by 112 h, strict ≤48 h input",
      f"ours (phys+dyn), mean ± sd over seeds; ◆ = annealed end of run, ◇ = annealed 20k (3 seeds); higher is better\n"
      f"dashed = chance; dotted = DINOv2-base 7-plane max {dino_auc:.3f}; nested logistic probe")
ax.legend(loc="lower left", frameon=False, fontsize=7.2)

fig.tight_layout(rect=(0, 0, 1, 0.955))
fig.savefig(os.path.join(OUTD, "step_f12d_steps_scaling.png"), facecolor="white")
print(f"[f12d-eval] wrote {OUTD}  ({time.time()-t0:.0f}s)", flush=True)
print("F12D-EVAL-DONE", flush=True)
