#!/usr/bin/env python
"""step_f16i_fig6.py -- paper A, Figure 6 (cross-species zero-shot transfer), redrawn for the 2026-12-28 review:
ours = the 60k three-seed model (the previous figure showed the 20k arm), no bars, and panel (c) is a real panel instead of an
embedded thumbnail of the F12c report.
  (a) Oocytor Tier-2 cytoplasmic-speed r with movie-cluster 95 % CI per frozen encoder; ours: three seeds (small dots) and
      their out-of-fold ensemble; the 2-frame pixel-difference baseline (0.793) as a dashed line.
  (b) maturation-age r (filled) and Tier-1 oolemma-radius r (open) as dumbbells.
  (c) density of the ensemble's out-of-fold predicted speed against the solver's speed on the confident movies (n = 311,
      24 tubelets each) with the overall r, and r per 4-h window.
Inputs: work/f15/unified_results.json (the F15 unified protocol), work/f13/strict_feats/*60k*.npz (Oocytor tokens),
        work/f12c/oocytor48.npz (solver targets).  Run (CPU, ~2 min): PAPER_DIR=paper_A python -I scripts/step_f16i_fig6.py
"""
import importlib.util
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
OUT_DIR = os.environ.get("PAPER_DIR", os.path.join(PROJ, "paper_A"))
os.makedirs(OUT_DIR, exist_ok=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


st = load("f13", os.path.join(PROJ, "scripts", "step_f13_stats.py"))
ue = load("ue", os.path.join(PROJ, "scripts", "step_f15_unified_eval.py"))
NT, TP = 24, 2
R = json.load(open(os.path.join(PROJ, "work", "f15", "unified_results.json"), encoding="utf-8"))["arms"]
SEEDS = ("f12d_phys_dyn_60k_s0_60k", "f12d_phys_dyn_60k_s1_60k", "f12d_phys_dyn_60k_s2_60k")

# ---- the ensemble's out-of-fold predictions on Oocytor (same protocol as the unified eval: F13 movie-grouped ridge, nested lambda)
Z = np.load(os.path.join(PROJ, "work", "f12c", "oocytor48.npz"))
N_o = Z["x"].shape[0]
y_t = torch.as_tensor(Z["t_h"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
y_r = torch.as_tensor(Z["r_um"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
y_dr = y_r - y_r[:, 0:1]
y_sp = torch.as_tensor(Z["speed"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
det_mask = torch.as_tensor(Z["cons_med"] > 0.3)[:, None].expand(N_o, NT)
m_all = torch.arange(N_o)[:, None].expand(N_o, NT).reshape(-1).numpy()
ok_sp = (det_mask.reshape(-1) & torch.isfinite(y_sp.reshape(-1))).numpy()
m_sp = m_all[ok_sp]
preds = {}
for k in SEEDS:
    p = os.path.join(PROJ, "work", "f13", "strict_feats", f"{k}.npz")
    if os.path.exists(p):
        preds[k] = st.eval_ooc_preds(torch.as_tensor(np.load(p)["ooc_tok"].astype(np.float32)), y_t, y_sp, y_r, y_dr, det_mask, N_o)
P = {f: np.mean([preds[k][f] for k in preds], 0) for f in ("speed", "age", "r_um", "dr_um")} if preds else None
ens = {}
if P:
    ens["speed_r"], ens["speed_ci"] = ue.cluster_bootstrap_ci(y_sp.reshape(-1).numpy()[ok_sp], P["speed"], m_sp, "r")
    ens["age_r"], _ = ue.cluster_bootstrap_ci(y_t.reshape(-1).numpy(), P["age"], m_all, "r")
    ens["r_r"], _ = ue.cluster_bootstrap_ci(y_r.reshape(-1).numpy(), P["r_um"], m_all, "r")
print("[fig6] ensemble:", {k: ([round(float(x), 3) for x in v] if isinstance(v, (tuple, list)) else round(float(v), 3)) for k, v in ens.items()}, flush=True)

# ---- palette (dataviz-validated in Fig. 5: VideoMAE orange, ViT-MAE magenta) + marker shape as secondary encoding
INK, MUTED, GRID_C = "#18202c", "#475569", "#e2e8f0"
OURS, OURS_SEED = "#991b1b", "#e07575"
ENC = [("f12b_reg", "pixel-MSE MAE\n(8.1M)", "#64748b", "s"), ("f12c_aux_only", "aux head only\n(8.1M)", "#b45309", "D"),
       ("f13_1plane_f0", "1-plane phys+dyn\n(8.1M)", "#047857", "^"), ("dinov2_base_f0", "DINOv2\n(86M)", "#1d4ed8", "v"),
       ("vit_mae_base_f0", "ViT-MAE\n(86M)", "#a21caf", "P"), ("videomae_base_f0_tub", "VideoMAE\n(86M)", "#ea580c", "X")]
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "figure.dpi": 300, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9, "axes.labelsize": 9.0,
                     "axes.titlesize": 9.6, "xtick.labelsize": 8.2, "ytick.labelsize": 7.8, "legend.fontsize": 7.6})
fig = plt.figure(figsize=(13.6, 8.6), facecolor="white")
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.42, wspace=0.26, left=0.075, right=0.975, top=0.90, bottom=0.07)

names = ["ours"] + [e[0] for e in ENC]
lbl = {"ours": "Ours 60k\n(8.1M, 3 seeds)"} | {e[0]: e[1] for e in ENC}
col = {"ours": OURS} | {e[0]: e[2] for e in ENC}
mk = {"ours": "o"} | {e[0]: e[3] for e in ENC}
y = np.arange(len(names))[::-1]

# ---- (a) speed r, horizontal dot + CI
ax = fig.add_subplot(gs[0, 0])
for yi, k in zip(y, names):
    if k == "ours":
        if not ens:
            continue
        ax.plot([ens["speed_ci"][0], ens["speed_ci"][1]], [yi, yi], color=OURS, lw=2.2, alpha=0.45, zorder=2)
        ax.scatter(ens["speed_r"], yi, s=95, color=OURS, edgecolor="white", linewidth=1.2, zorder=4)
        ax.text(ens["speed_r"] + 0.012, yi + 0.22, f"{ens['speed_r']:.3f}", va="center", ha="left", fontsize=8.0, color=INK, fontweight="bold")
        sr = [R[s]["ooc"]["speed_r"] for s in SEEDS if s in R and "ooc" in R[s]]
        ax.scatter(sr, [yi - 0.0] * len(sr), s=26, color=OURS_SEED, edgecolor="white", linewidth=0.7, zorder=3)
    else:
        o = R[k]["ooc"]
        ax.plot([o["speed_r_ci"][0], o["speed_r_ci"][1]], [yi, yi], color=col[k], lw=2.2, alpha=0.45, zorder=2)
        ax.scatter(o["speed_r"], yi, s=70, marker=mk[k], color=col[k], edgecolor="white", linewidth=1.0, zorder=3)
        ax.text(o["speed_r"] + 0.012, yi + 0.22, f"{o['speed_r']:.3f}", va="center", ha="left", fontsize=7.8, color=INK)
ax.axvline(0.793, color=MUTED, ls="--", lw=1.0)
ax.text(0.793, -0.45, "2-frame pixel-difference baseline 0.793", ha="center", va="bottom", fontsize=7.0, color=MUTED)
ax.set_yticks(y)
ax.set_yticklabels([lbl[k] for k in names], fontsize=7.8)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.38, 0.92)
ax.set_ylim(-0.6, y[0] + 1.45)
ax.set_xlabel("Pearson $r$ with the Tier-2 solver speed (311 confident movies, 24 tubelets each)")
ax.grid(axis="x", color=GRID_C, ls="--", lw=0.7)
ax.set_axisbelow(True)
ax.set_title("a  Cross-species zero-shot: cytoplasmic speed", loc="left", fontweight="bold")
ax.legend(handles=[Line2D([0], [0], marker="o", color="none", mfc=OURS, mec=OURS, ms=7, label="ensemble of three seeds (OOF mean)"),
                   Line2D([0], [0], marker="o", color="none", mfc=OURS_SEED, mec=OURS_SEED, ms=4.5, label="individual seeds"),
                   Line2D([0], [0], color=MUTED, lw=2, alpha=0.5, label="95 % movie-cluster CI")], frameon=False, loc="upper right", fontsize=6.8)

# ---- (b) age r (filled) and radius r (open): dumbbells
ax = fig.add_subplot(gs[0, 1])
for yi, k in zip(y, names):
    if k == "ours":
        if not ens:
            continue
        a_, r_ = ens["age_r"], ens["r_r"]
        c = OURS
    else:
        o = R[k]["ooc"]
        a_, r_, c = o["age_r"], o["r_r"], col[k]
    ax.plot([min(a_, r_), max(a_, r_)], [yi, yi], color=c, lw=2.0, alpha=0.4, zorder=2)
    ax.scatter(a_, yi, s=70, marker=mk[k], color=c, edgecolor="white", linewidth=1.0, zorder=3)
    ax.scatter(r_, yi, s=70, marker=mk[k], facecolor="white", edgecolor=c, linewidth=1.8, zorder=3)
    ax.text(max(a_, r_) + 0.015, yi, f"{a_:.2f} / {r_:.2f}", va="center", ha="left", fontsize=7.2, color=INK)
ax.set_yticks(y)
ax.set_yticklabels([lbl[k] for k in names], fontsize=7.8)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.25, 0.90)
ax.set_ylim(-0.6, y[0] + 0.5)
ax.set_xlabel("Pearson $r$ on all 466 movies: maturation age (0–16 h) / Tier-1 oolemma radius")
ax.grid(axis="x", color=GRID_C, ls="--", lw=0.7)
ax.set_axisbelow(True)
ax.set_title("b  Maturation age $r$ (filled) and Tier-1 oolemma-radius $r$ (open)", loc="left", fontweight="bold")

# ---- (c) predicted vs solver speed (ensemble OOF) + r per 4-h window
ax = fig.add_subplot(gs[1, 0])
if P:
    yt = y_sp.reshape(-1).numpy()[ok_sp]
    yp = P["speed"]
    hb = ax.hexbin(yt, yp, gridsize=38, bins="log", cmap="Greys", mincnt=1, linewidths=0.2, edgecolors="#dddddd")
    lo, hi = float(np.percentile(yt, 99.5)), float(np.percentile(yp, 99.5))
    ax.plot([0, lo], [0, lo], color=OURS, lw=1.0, ls="--", zorder=3)
    ax.set_xlim(0, lo)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Tier-2 solver speed per tubelet (µm/min)")
    ax.set_ylabel("decoded from frozen tokens (µm/min)")
    ax.set_title(f"c  Ensemble read-out of the solver's speed (r = {ens['speed_r']:.3f}; {int(det_mask.sum()) // NT} movies, {int(ok_sp.sum()):,} tubelets)", loc="left", fontweight="bold")
else:
    ax.text(0.5, 0.5, "ensemble predictions unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("c  Ensemble read-out of the solver's speed", loc="left", fontweight="bold")

# ---- (d) r per 4-h window: the read-out holds along maturation, not only at the NEBD surge
ax = fig.add_subplot(gs[1, 1])
if P:
    hrs = torch.as_tensor(Z["t_h"], dtype=torch.float32).view(N_o, NT, TP).mean(2).numpy()
    yt_all = y_sp.reshape(-1).numpy()
    yp_all = np.full(N_o * NT, np.nan)
    yp_all[ok_sp] = P["speed"]                                     # rows are movie-major: flat index = i * 24 + j
    edges = [(0, 2), (2, 4), (4, 8), (8, 12), (12, 16.5)]
    centers, rs, ns = [], [], []
    for lo_, hi_ in edges:
        valid = det_mask.numpy().reshape(-1) & (hrs.reshape(-1) >= lo_) & (hrs.reshape(-1) < hi_) & np.isfinite(yp_all)
        if valid.sum() > 30 * NT:
            centers.append(0.5 * (lo_ + hi_))
            rs.append(float(np.corrcoef(yt_all[valid], yp_all[valid])[0, 1]))
            ns.append(int(valid.sum() // NT))
    ax.plot(centers, rs, color=OURS, lw=2.0, marker="o", ms=6, zorder=3)
    for c_, r_, n_ in zip(centers, rs, ns):
        ax.text(c_, r_ + 0.02, f"{r_:.2f}\n(n={n_})", ha="center", va="bottom", fontsize=7.0, color=INK)
    ax.set_ylim(0.4, 1.0)
    ax.set_xlim(0, 17)
    ax.set_xlabel("hours after recording start (tubelet window)")
    ax.set_ylabel("Pearson $r$ with the solver speed")
    ax.grid(axis="y", color=GRID_C, ls="--", lw=0.7)
    ax.set_axisbelow(True)
    ax.axvspan(7.5, 10.0, color=GRID_C, alpha=0.6, lw=0, zorder=0)
    ax.text(8.75, 0.42, "polar-body\nextrusion", ha="center", va="bottom", fontsize=6.4, color=MUTED)
ax.set_title("d  Read-out by window: motion throughout maturation", loc="left", fontweight="bold")

fig.suptitle("Zero-shot cross-species transfer: the human-embryo encoder (60k, three seeds) reads the mouse-oocyte mechanics twin",
             fontsize=10.6, fontweight="bold", color=INK, y=0.975)
p = os.path.join(OUT_DIR, "fig6_cross_species_oocytor.png")
fig.savefig(p, dpi=300, facecolor="white")
plt.close(fig)
json.dump(dict(ensemble=dict(speed_r=float(ens.get("speed_r", float("nan"))), speed_ci=[float(v) for v in ens.get("speed_ci", [float("nan")] * 2)],
                             age_r=float(ens.get("age_r", float("nan"))), radius_r=float(ens.get("r_r", float("nan")))),
               window_r=[float(v) for v in rs] if P else None, window_centers=centers if P else None),
          open(os.path.join(PROJ, "results", "f16", "fig6_data.json"), "w"), indent=1)
print("saved", p, flush=True)
print("F16I-FIG6-DONE", flush=True)
