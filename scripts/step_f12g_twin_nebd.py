#!/usr/bin/env python
"""step_f12g_twin_nebd.py -- does the neural 4-D twin reproduce the biophysics its mechanics twin measures? (2026-12-23)

Per-tubelet read-out of the Tier-2 (planar incompressible Stokes) cytoplasmic speed on the 466 Oocytor mouse-oocyte movies
from frozen single-tubelet appearance tokens -- ours (60k, seeds 0/1/2), DINOv2 / ViT-MAE / VideoMAE, raw pixels and a
timing-only "clock" (tubelet index + hours) -- by 5-fold movie-grouped ridge with nested lambda on the movies whose flow
passed the solver's controls (cons_med > 0.3).  Beyond the paper's overall r (0.818 for ours):
  r_resid   correlation after removing the population mean time course at every tubelet  -> movie-specific motion, not a clock
  r_between correlation of the per-movie means
  population trajectories vs time (NEBD landmark 0.5 h, Letort 2022): surge ratio mean(0-1 h) / mean(2-4 h), peak time, r
  per-movie fraction whose predicted maximum falls in the first 1.5 h (true fraction alongside)
Run (GPU): python -I scripts/step_f12g_twin_nebd.py  -> results/f12g/twin_nebd.json, paper_v4/fig_twin_nebd.png
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
OUTD = os.path.join(PROJ, "results", "f12g")
PAPER = os.environ.get("PAPER_DIR", os.path.join(PROJ, "paper_v4"))
os.makedirs(OUTD, exist_ok=True)
os.makedirs(PAPER, exist_ok=True)
LAMS = (1.0, 10.0, 100.0, 1000.0, 1e4, 1e5)
NEBD_H = 0.5
t0 = time.time()

Z = np.load(os.path.join(PROJ, "work", "f12c", "oocytor48.npz"))
x = Z["x"]
N = x.shape[0]
speed = Z["speed"].astype(np.float64).reshape(N, 24, 2).mean(2)          # (N, 24) um/min, per tubelet
t_h = Z["t_h"].astype(np.float64).reshape(N, 24, 2).mean(2)
det = (Z["cons_med"] > 0.3) & np.isfinite(speed).all(1)
print(f"[twin] {N} movies, {int(det.sum())} with a confident flow; hours per tubelet {t_h[det].mean(0)[:3].round(2)} ...", flush=True)

feats = {}
for S in (0, 1, 2):
    p = os.path.join(PROJ, "work", "f13", "strict_feats", f"f12d_phys_dyn_60k_s{S}_60k.npz")
    if os.path.exists(p):
        feats[f"ours_s{S}"] = np.load(p)["ooc_tok"].astype(np.float32)
for k in ("dinov2_base", "vit_mae_base", "videomae_base"):
    p = os.path.join(PROJ, "work", "f13", "ext_feats", f"{k}.npz")
    if os.path.exists(p):
        feats[k] = np.load(p)["ooc_tok"].astype(np.float32)
# extra arms (review 2026-12-28: the F16 distillation / pilot arms): F12G_EXTRA=key1,key2 -> work/f13/strict_feats/<key>.npz
for k in [s for s in os.environ.get("F12G_EXTRA", "").split(",") if s]:
    p = os.path.join(PROJ, "work", "f13", "strict_feats", f"{k}.npz")
    if os.path.exists(p):
        feats[k] = np.load(p)["ooc_tok"].astype(np.float32)
    else:
        print(f"[twin] extra arm {k}: no strict_feats, skipped", flush=True)
# raw-pixel control: the two frames of every tubelet pooled to 8x8 (same information, no encoder)
xp = torch.from_numpy(x.astype(np.float32) / 255.0).view(N, 24, 2, 128, 128).mean(2)          # (N, 24, 128, 128)
feats["pixels"] = F.adaptive_avg_pool2d(xp, (8, 8)).reshape(N, 24, -1).numpy()
feats["clock"] = np.stack([np.broadcast_to(np.arange(24) / 23.0, (N, 24)), t_h / 16.0, (t_h / 16.0) ** 2], -1).astype(np.float32)


def ridge_fit(X, y, lam):
    Xm, ym = X.mean(0), y.mean()
    Xc, yc = X - Xm, y - ym
    return np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), yc @ Xc), Xm, ym


def ridge_pred(m, X):
    w, xm, ym = m
    return (X - xm) @ w + ym


def oof_ridge(X, y, groups, folds_outer, folds_inner_fn):
    """nested-lambda ridge with MOVIE-grouped folds: folds_outer / folds_inner_fn give movie indices (0..M-1),
    groups (n,) is the movie index of every row -> a fold's rows are the 24 tubelets of its movies."""
    oof = np.zeros(len(y))
    for tr_m, te_m in folds_outer:
        tr = np.isin(groups, tr_m)
        te = np.isin(groups, te_m)
        A, mu, sd = X[tr], X[tr].mean(0), X[tr].std(0) + 1e-6
        A = (A - mu) / sd
        ytr = y[tr]
        best, best_l = -1e18, LAMS[0]
        for lam in LAMS:
            p_in = np.zeros(len(ytr))
            for va_m in folds_inner_fn(tr_m):
                va = np.isin(groups[tr], va_m)
                m = ridge_fit(A[~va], ytr[~va], lam)
                p_in[va] = ridge_pred(m, A[va])
            sc = np.corrcoef(p_in, ytr)[0, 1]
            if sc > best:
                best, best_l = sc, lam
        m = ridge_fit(A, ytr, best_l)
        oof[te] = ridge_pred(m, (X[te] - mu) / sd)
    return oof


idx = np.where(det)[0]
M = len(idx)
perm = np.random.RandomState(0).permutation(M)
outer = [(np.setdiff1d(perm, perm[k::5]), perm[k::5]) for k in range(5)]
inner = lambda tr_m: [np.intersect1d(tr_m, perm[k::4]) for k in range(4)]


def r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


res = {}
pop_true = speed[idx].mean(0)                                               # population time course (24 tubelets)
y_all = speed[idx].reshape(-1)
tok_all = np.tile(np.arange(24), M)
for name, Fm in feats.items():
    X = Fm[idx].reshape(M * 24, -1)
    t1 = time.time()
    p = oof_ridge(X, y_all, np.repeat(np.arange(M), 24), outer, inner)
    P = p.reshape(M, 24)
    Y = speed[idx]
    pop_pred = P.mean(0)
    hrs = t_h[idx].mean(0)
    early = hrs <= 1.0
    late = (hrs >= 2.0) & (hrs <= 4.0)
    res[name] = dict(
        r_all=r(p, y_all),
        r_resid=r((P - pop_pred[None]).ravel(), (Y - pop_true[None]).ravel()),
        r_between=r(P.mean(1), Y.mean(1)),
        r_traj=r(pop_pred, pop_true),
        surge_ratio_pred=float(pop_pred[early].mean() / pop_pred[late].mean()),
        peak_h_pred=float(hrs[int(np.argmax(pop_pred))]),
        frac_max_first_1p5h_pred=float((P.argmax(1) == P[:, hrs <= 1.5].argmax(1)).mean()),   # overall max inside the first 1.5 h
        r_window_0_2h=r(P[:, hrs <= 2.0].ravel(), Y[:, hrs <= 2.0].ravel()),
        secs=time.time() - t1,
    )
    print(f"[twin] {name:12s} r_all {res[name]['r_all']:.3f}  r_resid {res[name]['r_resid']:.3f}  r_between {res[name]['r_between']:.3f}  "
          f"surge {res[name]['surge_ratio_pred']:.2f}  peak {res[name]['peak_h_pred']:.1f} h  ({res[name]['secs']:.0f}s)", flush=True)
hrs = t_h[idx].mean(0)
early, late = hrs <= 1.0, (hrs >= 2.0) & (hrs <= 4.0)
truth = dict(surge_ratio=float(pop_true[early].mean() / pop_true[late].mean()), peak_h=float(hrs[int(np.argmax(pop_true))]),
             frac_max_first_1p5h=float((speed[idx][:, hrs <= 1.5].argmax(1) == speed[idx].argmax(1)).mean()),
             pop=pop_true.tolist(), hrs=hrs.tolist(), sem=(speed[idx].std(0) / np.sqrt(M)).tolist(), M=int(M))
print(f"[twin] solver truth: surge ratio {truth['surge_ratio']:.2f}, peak {truth['peak_h']:.1f} h, max in first 1.5 h: {truth['frac_max_first_1p5h']:.2f}", flush=True)
# ensemble of our three seeds (mean of OOF predictions)
ours = [k for k in res if k.startswith("ours_s")]
if len(ours) == 3:
    Xs = [feats[k][idx].reshape(M * 24, -1) for k in ours]
    p = np.mean([oof_ridge(X, y_all, np.repeat(np.arange(M), 24), outer, inner) for X in Xs], 0)
    P = p.reshape(M, 24)
    pop_pred = P.mean(0)
    res["ours_ens"] = dict(r_all=r(p, y_all), r_resid=r((P - pop_pred[None]).ravel(), (speed[idx] - pop_true[None]).ravel()),
                           r_between=r(P.mean(1), speed[idx].mean(1)), r_traj=r(pop_pred, pop_true),
                           surge_ratio_pred=float(pop_pred[early].mean() / pop_pred[late].mean()), peak_h_pred=float(hrs[int(np.argmax(pop_pred))]),
                           frac_max_first_1p5h_pred=float((P[:, hrs <= 1.5].argmax(1) == P.argmax(1)).mean()),
                           r_window_0_2h=r(P[:, hrs <= 2.0].ravel(), speed[idx][:, hrs <= 2.0].ravel()), secs=0.0)
    print(f"[twin] ours_ens     r_all {res['ours_ens']['r_all']:.3f}  r_resid {res['ours_ens']['r_resid']:.3f}  surge {res['ours_ens']['surge_ratio_pred']:.2f}", flush=True)
_tag = os.environ.get("F12G_TAG", "")
if _tag:                                                                     # extra-arm run: results only, no figure
    json.dump(dict(res=res, truth=truth, det=int(M), n_movies=int(N)), open(os.path.join(OUTD, f"twin_nebd{_tag}.json"), "w"), indent=1, default=float)
    print(f"[twin] wrote {OUTD}/twin_nebd{_tag}.json ({time.time()-t0:.0f}s)", flush=True)
if os.environ.get("F12G_NOFIG"):
    print("F12G-TWIN-DONE", flush=True)
    sys.exit(0)

# ---- figure ------------------------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 300, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.9, "axes.labelsize": 9.0, "axes.titlesize": 10.0, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "legend.fontsize": 8.0})
INK, MUTED, GRID = "#18202c", "#475569", "#e2e8f0"
# dataviz-validated (12-24): the former violet/indigo pair for VideoMAE/ViT-MAE was indistinguishable from DINOv2 blue (dE 0.3 deutan, 5.5 normal);
# the two controls stay neutral on purpose (clock dotted, pixels solid) -- palette check printed by step_f12g_flow_fig.palette_report
C = {"ours_ens": "#991b1b", "ours_s0": "#e07575", "dinov2_base": "#1d4ed8", "videomae_base": "#ea580c", "vit_mae_base": "#a21caf", "pixels": "#8b95a3", "clock": "#475569"}
_spec = importlib.util.spec_from_file_location("f12gfig", os.path.join(PROJ, "scripts", "step_f12g_flow_fig.py"))
_f12gfig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_f12gfig)
_f12gfig.palette_report({"ours": C["ours_ens"], "dinov2": C["dinov2_base"], "videomae": C["videomae_base"], "vitmae": C["vit_mae_base"], "pixels": C["pixels"], "clock": C["clock"]})
LBL = {"ours_ens": "Ours\n60k (3 seeds)", "ours_s0": "Ours\nseed 0", "dinov2_base": "DINOv2", "videomae_base": "VideoMAE", "vit_mae_base": "ViT-MAE",
       "pixels": "raw\npixels", "clock": "clock\nonly"}
fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), facecolor="white")
plt.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.09, wspace=0.25, hspace=0.38)
for ax in axes.ravel():
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
# (a) population trajectories: need OOF per encoder -> recompute cheap ones (pixels/clock) and reuse ours/dino via a second pass
ax = axes[0, 0]
ax.axvspan(7.5, 10.0, color=GRID, alpha=0.5, lw=0, zorder=0)
ax.fill_between(hrs, pop_true - np.array(truth["sem"]), pop_true + np.array(truth["sem"]), color=INK, alpha=0.12, lw=0)
ax.plot(hrs, pop_true, color=INK, lw=2.6, label="mechanics twin (Tier-2 Stokes solver)")
X_cache = {}
for name in ("ours_ens", "dinov2_base", "videomae_base", "clock", "pixels"):
    if name not in res:
        continue
    if name == "ours_ens":
        Ps = [oof_ridge(feats[k][idx].reshape(M * 24, -1), y_all, np.repeat(np.arange(M), 24), outer, inner).reshape(M, 24) for k in ours]
        P = np.mean(Ps, 0)
    else:
        P = oof_ridge(feats[name][idx].reshape(M * 24, -1), y_all, np.repeat(np.arange(M), 24), outer, inner).reshape(M, 24)
    X_cache[name] = P
    ax.plot(hrs, P.mean(0), color=C[name], lw=2.0, ls=":" if name == "clock" else "-", label=f"neural read-out: {LBL[name]}")
ax.axvline(NEBD_H, color=MUTED, ls="--", lw=0.9)
ax.text(NEBD_H + 0.1, ax.get_ylim()[0] + 0.02 * np.ptp(ax.get_ylim()), "NEBD (0.5 h)", fontsize=7, color=MUTED, rotation=90, va="bottom")
ax.text(7.8, ax.get_ylim()[0] + 0.03 * np.ptp(ax.get_ylim()), "polar-body extrusion", fontsize=6.4, color=MUTED, ha="left", va="bottom")
ax.set_xlabel("hours after recording start")
ax.set_ylabel("cytoplasmic rms speed (µm/min)")
ax.set_title("population mean speed read from frozen tokens vs the solver", loc="left", fontsize=9.5)
ax.legend(frameon=False, fontsize=6.8)
# (b) r_all vs r_resid: dumbbell -- filled dot = overall r, open dot = r after removing the population time course
ax = axes[0, 1]
names = [k for k in ("ours_ens", "dinov2_base", "videomae_base", "vit_mae_base", "pixels", "clock") if k in res]
yy = np.arange(len(names))[::-1]
for yi, k in zip(yy, names):
    ra, rr = res[k]["r_all"], res[k]["r_resid"]
    ax.plot([rr, ra], [yi, yi], color=C.get(k, MUTED), lw=2.4, alpha=0.45, zorder=2)
    ax.scatter(ra, yi, s=62, color=C.get(k, MUTED), edgecolor="white", linewidth=1.0, zorder=3)
    ax.scatter(rr, yi, s=62, facecolor="white", edgecolor=C.get(k, MUTED), linewidth=1.8, zorder=3)
    ax.text(ra + 0.025, yi, f"{ra:.2f}", va="center", ha="left", fontsize=6.8, color=INK)
    ax.text(rr - 0.025, yi, f"{rr:.2f}", va="center", ha="right", fontsize=6.8, color=INK)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(yy)
ax.set_yticklabels([LBL[k] for k in names], fontsize=6.6)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Pearson r with the solver speed")
ax.set_xlim(-0.12, 1.02)
ax.set_ylim(-0.6, len(names) - 0.4)
ax.set_title("motion, not a clock", loc="left", fontsize=9.5)
ax.legend(handles=[Line2D([0], [0], marker="o", color=MUTED, lw=2, alpha=0.5, ms=7, mfc=MUTED, mec="white", label="overall r (all tubelets)"),
                   Line2D([0], [0], marker="o", color=MUTED, lw=2, alpha=0.5, ms=7, mfc="white", mec=MUTED, label="after removing the population time course")],
          frameon=False, fontsize=6.8, loc="lower right")
# (c) surge ratio: lollipop from 1 (= no surge) against the solver's value
ax = axes[1, 0]
ax.axvline(1.0, color=GRID, lw=1.0)
ax.axvline(truth["surge_ratio"], color=INK, ls="--", lw=1.0)
ax.text(truth["surge_ratio"] + 0.02, len(names) - 0.45, f"solver {truth['surge_ratio']:.2f}", ha="left", va="center", fontsize=7, color=INK)
ax.text(1.0, len(names) - 0.45, "no surge", ha="center", va="center", fontsize=6.4, color=MUTED)
for yi, k in zip(yy, names):
    v = res[k]["surge_ratio_pred"]
    ax.plot([1.0, v], [yi, yi], color=C.get(k, MUTED), lw=1.8, alpha=0.55, zorder=2)
    ax.scatter(v, yi, s=62, color=C.get(k, MUTED), edgecolor="white", linewidth=1.0, zorder=3)
    ax.text(v + 0.03, yi, f"{v:.2f}", va="center", ha="left", fontsize=6.8, color=INK)
ax.set_yticks(yy)
ax.set_yticklabels([LBL[k] for k in names], fontsize=6.6)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("speed ratio  0–1 h / 2–4 h")
ax.set_xlim(0.85, 1.95)
ax.set_ylim(-0.6, len(names) - 0.1)
ax.set_title("NEBD surge reproduced from tokens", loc="left", fontsize=9.5)
# (d) two example movies with the strongest solver surge
for ax_ in (axes[0, 1], axes[1, 0]):                                       # horizontal dot plots: vertical guide lines instead
    ax_.grid(False)
    ax_.grid(axis="x", color=GRID, lw=0.7)
    ax_.set_axisbelow(True)
ax = axes[1, 1]
ratio_true = speed[idx][:, hrs <= 1.0].mean(1) / speed[idx][:, late].mean(1)
for m in np.argsort(ratio_true)[-2:][::-1]:
    ax.plot(hrs, speed[idx][m], color=INK, lw=1.6, label="solver" if m == np.argsort(ratio_true)[-1] else None)
    ax.plot(hrs, X_cache["ours_ens"][m], color=C["ours_ens"], lw=1.6, ls="--", label="neural read-out (ours)" if m == np.argsort(ratio_true)[-1] else None)
ax.axvline(NEBD_H, color=MUTED, ls="--", lw=0.9)
ax.set_xlabel("hours after recording start")
ax.set_ylabel("cytoplasmic rms speed (µm/min)")
ax.set_title("two oocytes with the strongest solver surge", loc="left", fontsize=9.5)
ax.legend(frameon=False, fontsize=7.0)
fig.suptitle("The neural twin reproduces the mechanics twin's NEBD velocity surge from frozen appearance tokens alone", fontsize=10.5, y=0.985)
fig.savefig(os.path.join(PAPER, "fig_twin_nebd.png"), facecolor="white")
json.dump(dict(res=res, truth=truth, det=int(M), n_movies=int(N), per_movie_pred_ours=X_cache.get("ours_ens").tolist() if "ours_ens" in X_cache else None,
               per_movie_true=speed[idx].tolist(), hrs=hrs.tolist()),
          open(os.path.join(OUTD, "twin_nebd.json"), "w"), indent=1, default=float)
print(f"[twin] wrote {OUTD}/twin_nebd.json and {PAPER}/fig_twin_nebd.png ({time.time()-t0:.0f}s)", flush=True)
print("F12G-TWIN-DONE", flush=True)
