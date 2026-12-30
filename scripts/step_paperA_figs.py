#!/usr/bin/env python
"""step_paperA_figs.py -- compact audit figure for paper A (2026-12-24), drawn from the same F12e / nested-pretraining
inputs as step_f12e_figs.py (whose full fig6 / fig7 go to the supplement of paper A):
  fig8_causal_audit_compact.png : (a,b) leakage ladder at <=48 h (tB / AUC), (c,d) mechanism forest plot (tB / AUC),
                                 (e,f) leak-free horizon trajectories 24-72 h (tB / AUC) against the standard protocol.
Run (GPU partition, base conda): PAPER_DIR=~/projects/4dcell/paper_v4 python -I scripts/step_paperA_figs.py [--seed 0]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
S = a.seed
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
OUT_DIR = os.environ.get("PAPER_DIR", os.path.join(PROJ, "paper_v4"))
os.makedirs(OUT_DIR, exist_ok=True)
W = os.path.join(PROJ, "work", "f12d")
R = os.path.join(PROJ, "results", "f12d")
cut = json.load(open(os.path.join(W, f"cut_eval_cut48_s{S}.json")))
hon = json.load(open(os.path.join(W, f"honest_eval_s{S}.json")))
HON_ALL = {S: hon}
for _S2 in (1, 2):
    _p = os.path.join(W, f"honest_eval_s{_S2}.json")
    if os.path.exists(_p):
        HON_ALL[_S2] = json.load(open(_p))
nest = {(r["arm"], int(r["H"])): r for r in csv.DictReader(open(os.path.join(R, "table_f12d_nested.csv")))}
rows_cut = {(r["arm"], int(r["H"])): r for r in cut["rows"]}
U = json.load(open(os.path.join(PROJ, "work", "f15", "unified_results.json")))["arms"]

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "figure.dpi": 300, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9,
                     "axes.labelsize": 9.0, "axes.titlesize": 10.0, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "legend.fontsize": 8.0})
C_SEEN, C_UNSEEN = "#991b1b", "#f1c3c3"
C_MORPHO, C_DINO, C_20K = "#047857", "#1d4ed8", "#7b8595"
INK, MUTED, GRID_C, SURF = "#18202c", "#475569", "#e2e8f0", "#ffffff"
T_KEY, A_KEY, N_KEY, B_KEY = f"f12d_phys_dyn_60k_s{S}_60k", "cut48", "nested60k", "nestedcut48"
CONST_TB, CONST_AUC = 8.77, 0.5


def agg_rows(arm, key, H):
    vals = [float(r[key]) for h in HON_ALL.values() for r in h["rows"] if r["arm"] == arm and int(r["H"]) == H]
    return (float(np.mean(vals)), float(min(vals)), float(max(vals)), len(vals)) if len(vals) >= 2 else None


def tb(r):
    return float(r["tb"]), float(r["tb_lo"]), float(r["tb_hi"])


def au(r):
    return float(r["auc"]), float(r["auc_lo"]), float(r["auc_hi"])


def u_arm(key, sec, H="48"):
    d = U.get(key, {}).get(sec, {}).get(H)
    return None if not d else (float(d["mae" if sec == "tb" else "auc"]), float(d["ci"][0]), float(d["ci"][1]))


def lab(ax, s, x=-0.10, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11, fontweight="bold", color=INK, va="bottom", ha="left")


def grid(ax):
    ax.grid(axis="y", color=GRID_C, ls="-", lw=0.7)
    ax.set_axisbelow(True)


def bar(ax, x, v, lo, hi, color, hatch=None, txt=None, w=0.72, fmt="{:.3f}", dy=None):
    ec = (MUTED if color == C_UNSEEN else SURF) if hatch else SURF
    ax.bar(x, v, w, color=color, hatch=hatch, edgecolor=ec, linewidth=0.8)
    ax.errorbar([x], [v], yerr=[[max(0, v - lo)], [max(0, hi - v)]], fmt="none", ecolor=MUTED, elinewidth=0.9, capsize=2)
    if txt:
        y = v + max(0, hi - v) + (dy if dy is not None else 0.012 * ax.get_ylim()[1])
        ax.text(x, y, fmt.format(v), ha="center", va="bottom", fontsize=6.9, color=INK, fontweight="bold")


fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.8), facecolor="white")
plt.subplots_adjust(left=0.13, right=0.985, top=0.91, bottom=0.17, wspace=0.50, hspace=0.50)   # left: room for the forest plots' y labels
for ax in axes.ravel():
    grid(ax)

# (a,b) leakage ladder as a dot-and-whisker plot (one row per arm; point = estimate, bar = 95 % CI; square = ≤48 h pretraining)
specs = [(T_KEY, C_SEEN, False, "T  seen, all 48 frames"), (A_KEY, C_SEEN, True, "A  seen, ≤48 h frames"),
         (N_KEY, "#e39a9a", False, "N  unseen, all 48 frames"), (B_KEY, "#e39a9a", True, "B  unseen, ≤48 h frames"),
         ("dinov2_base_7max", C_20K, False, "DINOv2, 7-plane max"), ("morpho", C_20K, False, "morphokinetics")]     # 12-29: the 20k-step control is kept in the steps ablation only (S1, S2, S7c-d, Table S11)
for ax, sec, con, xlab in ((axes[0, 0], "tb", CONST_TB, "tB MAE at ≤48 h (h; lower is better)"),
                           (axes[0, 1], "auc", CONST_AUC, "blastulation-by-112 h AUC at ≤48 h (higher is better)")):
    get = tb if sec == "tb" else au
    ax.grid(False)
    ax.grid(axis="x", color=GRID_C, ls="-", lw=0.7)
    ax.set_axisbelow(True)
    ys = np.arange(len(specs))[::-1]
    ax.axhspan(ys[2] - 0.5, ys[3] + 0.5, color="#f8fafc", zorder=0)         # nested block
    ax.axhspan(ys[0] - 0.5, ys[1] + 0.5, color="#fdf2f2", zorder=0)         # standard-protocol block
    for yi, (k, c, sq, nm) in zip(ys, specs):
        src = rows_cut.get((k, 48)) or nest.get((k, 48)) or rows_cut.get((k, 48))
        v, lo, hi = get(src)
        ax.plot([lo, hi], [yi, yi], color=c, lw=2.2, solid_capstyle="round", zorder=2)
        ax.scatter(v, yi, s=70, color=c, marker="s" if sq else "o", edgecolor=SURF, linewidth=1.0, zorder=3)
        ax.text(hi + 0.012 * (ax.get_xlim()[1] - ax.get_xlim()[0]), yi, f"{v:.3f}", va="center", ha="left", fontsize=6.9, color=INK, fontweight="bold")
    ax.axvline(con, color=MUTED, ls="--", lw=0.9)
    ax.text(con, ys[-1] - 0.6, "constant", ha="center", va="top", fontsize=6.4, color=MUTED)
    ax.set_yticks(ys)
    ax.set_yticklabels([s[3] for s in specs], fontsize=7.0)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(specs) - 0.3 + 0.4)
    ax.set_xlabel(xlab, fontsize=8.4)
    lo_, hi_ = ax.get_xlim()
    ax.set_xlim(lo_, lo_ + 1.28 * (hi_ - lo_))                                  # room for the value labels on the right
lab(axes[0, 0], "a", x=-0.42, y=1.08)
lab(axes[0, 1], "b", x=-0.42, y=1.08)

# (c,d) mechanism forest plot (seed 0; embryo bootstrap, B = 5000) -- same code as fig6 e,f
names = [("inflation_full", "inflation, all 48 frames (N − T)"), ("inflation_cut", "inflation, ≤48 h pretr. (B − A)"),
         ("did", "difference in differences (DiD)"), ("cost_trunc_unseen", "truncation cost on unseen (B − N)"),
         ("future_effect_indomain", "future-frame effect (A − T)")]
for ax, kind, ylab in ((axes[1, 0], "mae", "tB MAE difference (h)   > 0 = the arm that saw more is better"),
                       (axes[1, 1], "auc", "AUC difference   > 0 = the arm that saw more is better")):
    y = np.arange(len(names))[::-1]
    texts = []
    for yi, (k, nm) in zip(y, names):
        for H, off, mfc in ((36, 0.17, INK), (48, -0.17, SURF)):
            d = cut["did"][kind][str(H)][k]
            ax.plot([d["lo"], d["hi"]], [yi + off, yi + off], color=INK if H == 36 else MUTED, lw=1.6, solid_capstyle="round")
            ax.plot(d["point"], yi + off, marker="o", ms=7, mfc=mfc, mec=INK if H == 36 else MUTED, mew=1.6, zorder=3)
            star = "p<0.001" if d["p"] < 0.001 else f"p={d['p']:.3f}"
            texts.append((yi + off, f"{d['point']:+.3f} [{d['lo']:+.2f}, {d['hi']:+.2f}]  {star}", H))
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([nm for _, nm in names], fontsize=6.6)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(names) - 0.3)
    lo_, hi_ = ax.get_xlim()
    ax.set_xlim(lo_, lo_ + 2.0 * (hi_ - lo_))
    for yi, s, H in texts:
        ax.text(hi_ + 0.03 * (hi_ - lo_), yi, s, va="center", ha="left", fontsize=6.3, color=INK if H == 36 else MUTED)
    step = 0.5 if kind == "mae" else 0.05
    ticks = np.arange(np.floor(lo_ / step) * step, hi_ + 1e-9, step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.2f}".rstrip("0").rstrip(".") if kind == "auc" else f"{t:.1f}" for t in ticks])
    ax.set_xlabel(ylab, fontsize=8.0)
    ax.plot([], [], marker="o", ms=7, mfc=INK, mec=INK, color=INK, label="≤36 h (filled)")
    ax.plot([], [], marker="o", ms=7, mfc=SURF, mec=MUTED, color=MUTED, label="≤48 h (open)")
    ax.legend(loc="upper left", frameon=False, fontsize=7.0)
lab(axes[1, 0], "c", x=-0.08, y=1.08)
lab(axes[1, 1], "d", x=-0.08, y=1.08)

# (e,f) leak-free horizon trajectories against the standard protocol -- the fig7 a,b of step_f12e_figs.py, with one shared legend
Hn = {int(r["H"]): r for r in hon["rows"] if r["arm"] == "nested60k"}
Hc = {int(r["H"]): r for r in hon["rows"] if r["arm"] == "nestedcut48"}


def by_arm(k):
    return {int(r["H"]): r for r in hon["rows"] if r["arm"] == k}


refs = [("dinov2_base_7max", C_DINO, "DINOv2, 7-plane max", "-", "^"),
        ("morpho", C_MORPHO, "morphokinetics", "-", "D"), (T_KEY, C_SEEN, "60k seed 0 (standard protocol)", ":", "o")]
xs = [24, 36, 48, 60, 72]
handles = []
for ax, sec, ylab in ((axes[0, 2], "tb", "tB MAE (h, lower is better)"), (axes[1, 2], "auc", "blastulation-by-112 h AUC (higher is better)")):
    key = "tb" if sec == "tb" else "auc"
    lo_k, hi_k = ("tb_lo", "tb_hi") if sec == "tb" else ("auc_lo", "auc_hi")
    for k, c, nm, ls, mk in refs:
        d = by_arm(k)
        if d:
            ax.plot(xs, [d[h][key] for h in xs], ls, color=c, lw=1.6, marker=mk, ms=4.5, label=nm, alpha=0.9)
    for k, c, nm, mk in (("nested60k", C_UNSEEN, "ours 60k, nested, all 48 frames", "s"), ("nestedcut48", C_SEEN, "ours 60k, nested, ≤48 h pretraining", "o")):
        ag = [agg_rows(k, key, h) for h in xs]
        if all(a is not None for a in ag):
            m = np.array([a_[0] for a_ in ag])
            ax.fill_between(xs, [a_[1] for a_ in ag], [a_[2] for a_ in ag], color=c, alpha=0.18, lw=0, zorder=2)
            ax.plot(xs, m, color=c, lw=2.2, marker=mk, ms=7, mfc=SURF, mec=c, mew=2, label=f"{nm} ({ag[0][3]}-seed mean, band = range)", zorder=3)
        else:
            d = Hn if k == "nested60k" else Hc
            v = np.array([d[h][key] for h in xs])
            ax.errorbar(xs, v, yerr=[v - np.array([d[h][lo_k] for h in xs]), np.array([d[h][hi_k] for h in xs]) - v], color=c, lw=2.2, marker=mk, ms=7,
                        mfc=SURF, mec=c, mew=2, capsize=3, ecolor=MUTED, elinewidth=0.9, label=nm, zorder=3)
    con = CONST_TB if sec == "tb" else CONST_AUC
    ax.axhline(con, color=MUTED, ls="--", lw=0.9, label="constant baseline")
    ax.text(74.5, con, "constant", va="bottom", ha="right", fontsize=6.6, color=MUTED, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"≤{h}" for h in xs])
    ax.set_xlabel("decision horizon H (hours)")
    ax.set_ylabel(ylab, fontsize=8.4)
    ax.set_xlim(21, 75)
    handles, labels = ax.get_legend_handles_labels()
lab(axes[0, 2], "e", x=-0.11, y=1.08)
lab(axes[1, 2], "f", x=-0.11, y=1.08)
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.4, bbox_to_anchor=(0.5, 0.005))
fig.suptitle("What the twin does not do: the clinical margin of the standard protocol is a pretraining-level leak (a–d), and vanishes leak-free (e–f)",
             fontsize=10.5, y=0.985)
fig.savefig(os.path.join(OUT_DIR, "fig8_causal_audit_compact.png"), facecolor="white")
plt.close(fig)
print("[paperA-figs] wrote", os.path.join(OUT_DIR, "fig8_causal_audit_compact.png"), flush=True)

# =====================================================================================================
# Figure 4 of paper A: the neural dynamics twin -- no bars: 2x2 interaction lines (a, b) and a bubble chart (c)
#   PSNR from work/<arm>/eval.json (psnr_tube_0.model / psnr_causal_12.model), cross-species speed r from unified_results.json
# =====================================================================================================
def ev(arm, key):
    p = os.path.join(PROJ, "work", arm, "eval.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    node = d
    for k in key.split("."):
        node = node.get(k, {}) if isinstance(node, dict) else {}
    return float(node) if isinstance(node, (int, float)) else float("nan")


def speed_r(arm):
    for k in (arm, arm + "_60k"):
        if k in U and "ooc" in U[k]:
            return float(U[k]["ooc"]["speed_r"])
    return float("nan")


A_REG, A_PHYS, A_AUX, A_PD = "f12b_reg", "f12b_phys", "f12c_aux_only", "f12b_phys_dyn"
C_HEAD_OFF, C_HEAD_ON, C_1PLANE, C_7PLANE = "#7b8595", "#ea580c", "#9aa3af", "#991b1b"
OUT_A = os.path.join(PROJ, "paper_A")
os.makedirs(OUT_A, exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), facecolor="white")
plt.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.15, wspace=0.30)
# (a,b) the 2x2 as interaction lines: x = derivative losses off/on, one line per auxiliary-head state
for ax, ttl, ylab, getter, fmt in ((axes[0], "a  Reconstruction: tube-90 % PSNR (frozen 141 embryos)", "PSNR (dB, higher is better)",
                                    lambda arm: ev(arm, "psnr_tube_0.model"), "{:.2f}"),
                                   (axes[1], "b  Zero-shot cross-species cytoplasmic speed r (466 mouse oocytes)", "Pearson r with the Tier-2 speed",
                                    lambda arm: speed_r(arm), "{:.3f}")):
    xs = [0, 1]
    for lab, arms, c, mk, ls in (("auxiliary head off", (A_REG, A_PHYS), C_HEAD_OFF, "o", "-"), ("auxiliary head on", (A_AUX, A_PD), C_HEAD_ON, "s", "--")):
        ys = [getter(a_) for a_ in arms]
        ax.plot(xs, ys, ls=ls, color=c, lw=2.0, marker=mk, ms=9, mec="white", mew=1.2, label=lab, zorder=3)
        for xi, yi in zip(xs, ys):
            ax.annotate(fmt.format(yi), (xi, yi), xytext=(0, -16 if c == C_HEAD_OFF else 10), textcoords="offset points", ha="center", fontsize=7.2, color=INK)
    # the interaction: the vertical gap between the two lines grows (or not) from x = 0 to x = 1
    g0 = getter(A_AUX) - getter(A_REG)
    g1 = getter(A_PD) - getter(A_PHYS)
    for xi, g in zip(xs, (g0, g1)):
        ax.annotate("", xy=(xi, getter((A_AUX, A_PD)[xi])), xytext=(xi, getter((A_REG, A_PHYS)[xi])),
                    arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.9, shrinkA=2, shrinkB=2), zorder=2)
        ax.text(xi + (0.06 if xi == 0 else -0.06), (getter((A_AUX, A_PD)[xi]) + getter((A_REG, A_PHYS)[xi])) / 2, (f"+{g:.3f}" if fmt == "{:.3f}" else f"+{g:.2f} dB"),
                ha="left" if xi == 0 else "right", va="center", fontsize=7.0, color=MUTED)
    if fmt == "{:.2f}":
        pers = ev(A_PD, "psnr_causal_12.pers")
        if np.isfinite(pers):
            ax.axhline(pers, color=MUTED, ls=":", lw=1.0)
            ax.text(1.0, pers, "persistence baseline ", ha="right", va="bottom", fontsize=6.6, color=MUTED)
    ax.set_xticks(xs)
    ax.set_xticklabels(["derivative losses off", "derivative losses on"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.35, 1.35)
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_ - 0.08 * (hi_ - lo_), hi_ + 0.12 * (hi_ - lo_))
    ax.set_ylabel(ylab, fontsize=8.6)
    ax.set_title(ttl, loc="left", fontweight="bold", fontsize=9.2)
    if fmt == "{:.2f}":
        ax.legend(frameon=False, loc="upper left", fontsize=7.4)              # one legend for both interaction plots
    ax.grid(axis="y", color=GRID_C, ls="--", lw=0.7)
    ax.set_axisbelow(True)
# (c) seven planes and pretraining length: bubble area ~ pretraining steps
ax = axes[2]
pts = [("f13_1plane_f0", "1 plane, 8k", C_1PLANE, 8, (10, 9), "left"),
       ("f12b_phys_dyn", "7 planes, 8k", C_7PLANE, 8, (-11, -11), "right"),
       ("f12c_phys_dyn_20k", "7 planes, 20k", C_7PLANE, 20, (-12, 9), "right"),
       ("f12d_phys_dyn_60k_s0", "60k, seed 0", C_7PLANE, 60, (13, -1), "left"),
       ("f12d_phys_dyn_60k_s1", "60k, seed 1", C_7PLANE, 60, (13, -1), "left"),
       ("f12d_phys_dyn_60k_s2", "60k, seed 2", C_7PLANE, 60, (13, -1), "left")]
for arm, lab, c, ksteps, off, ha in pts:
    x_, y_ = ev(arm, "psnr_tube_0.model"), speed_r(arm)
    if not (np.isfinite(x_) and np.isfinite(y_)):
        continue
    ax.scatter(x_, y_, s=40 + 3.2 * ksteps, color=c, edgecolor="white", linewidth=1.2, alpha=0.9, zorder=3)
    ax.annotate(lab, (x_, y_), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=7.0, color=INK, zorder=4)
ax.annotate("", xy=(ev("f12b_phys_dyn", "psnr_tube_0.model"), speed_r("f12b_phys_dyn")), xytext=(ev("f13_1plane_f0", "psnr_tube_0.model"), speed_r("f13_1plane_f0")),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0), zorder=2)
ax.text((ev("f13_1plane_f0", "psnr_tube_0.model") + ev("f12b_phys_dyn", "psnr_tube_0.model")) / 2, speed_r("f12b_phys_dyn") + 0.012,
        "+7 planes: +1.19 dB", ha="center", va="bottom", fontsize=7.0, color=MUTED)
for ksteps, lab in ((8, "8k steps"), (20, "20k"), (60, "60k")):
    ax.scatter([], [], s=40 + 3.2 * ksteps, color=MUTED, edgecolor="white", alpha=0.6, label=lab)
ax.legend(loc="lower right", frameon=False, fontsize=6.8, labelspacing=1.3, handletextpad=1.3, scatterpoints=1, title="bubble area ∝ pretraining steps", title_fontsize=6.6)
ax.set_xlabel("tube-90 % reconstruction PSNR (dB)", fontsize=8.6)
ax.set_ylabel("cross-species speed r", fontsize=8.6)
ax.set_xlim(6.5, 13.6)
ax.set_ylim(0.79, 0.836)
ax.set_title("c  More planes / steps add reconstruction only", loc="left", fontweight="bold", fontsize=9.2)
ax.grid(color=GRID_C, ls="--", lw=0.7)
ax.set_axisbelow(True)
fig.text(0.055, 0.955, "The neural dynamics twin: the zero-label auxiliary head makes the latent space motion-readable; seven planes and more steps improve reconstruction",
         fontsize=10.8, fontweight="bold", color=INK)
p4 = os.path.join(OUT_A, "fig4_neural_twin.png")
fig.savefig(p4, dpi=300)
plt.close(fig)
print("[paperA-figs] wrote", p4, flush=True)
print("PAPERA-FIGS-DONE", flush=True)
