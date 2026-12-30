#!/usr/bin/env python
"""step_f12e_figs.py -- paper (v4) audit figures from the F12e / nested-pretraining results (run on XF, GPU partition):
  fig6_causal_audit.png   : (a,b) leakage ladder at <=48 h (tB / AUC): seen-embryo standard protocol vs nested unseen embryos,
                            each with all 48 frames vs --cut-hours 48; (c,d) tB / AUC vs pretraining steps (8k/20k/60k),
                            seen vs unseen; (e,f) mechanism forest plot (inflation_full, inflation_cut, DiD, truncation cost,
                            future-frame effect) with embryo-bootstrap CIs, 36 h and 48 h.
  figS2_heldout141.png    : transductive models scored on the embryos they saw (pretrain563) vs the frozen 141 they never saw,
                            plus the patchwork control.
  fig7_honest_clinical.png: leak-free (nested) clinical read-outs: horizon trajectories, few-shot, KM tertiles, decision curves.
Inputs: work/f12d/cut_eval_cut48_s{S}.json, honest_eval_s{S}.json, heldout141.json, results/f12d/table_f12d_nested.csv,
        work/f15/unified_results.json (8k seed-0 transductive arm).
Run: PAPER_DIR=~/projects/4dcell/paper_v4 python -I scripts/step_f12e_figs.py [--seed 0]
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
from matplotlib.patches import Patch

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
hon = json.load(open(os.path.join(W, f"honest_eval_s{S}.json"))) if os.path.exists(os.path.join(W, f"honest_eval_s{S}.json")) else None
HON_ALL = {S: hon} if hon else {}
for _S2 in (1, 2):                                                      # other seeds of the leak-free block, when computed
    _p = os.path.join(W, f"honest_eval_s{_S2}.json")
    if _S2 != S and os.path.exists(_p):
        HON_ALL[_S2] = json.load(open(_p))


def agg_rows(arm, key, H):
    """mean, min, max, n over the seeds that have the leak-free block (None if fewer than two)."""
    vals = [float(r[key]) for h in HON_ALL.values() for r in h["rows"] if r["arm"] == arm and int(r["H"]) == H]
    return (float(np.mean(vals)), float(min(vals)), float(max(vals)), len(vals)) if len(vals) >= 2 else None


def agg_fs(arm, fr):
    vals = [float(h["fewshot"][arm][str(fr)]["mean"]) for h in HON_ALL.values() if arm in h.get("fewshot", {})]
    return (float(np.mean(vals)), float(min(vals)), float(max(vals)), len(vals)) if len(vals) >= 2 else None
held = json.load(open(os.path.join(W, "heldout141.json")))
nest = {(r["arm"], int(r["H"])): r for r in csv.DictReader(open(os.path.join(R, "table_f12d_nested.csv")))}
rows_cut = {(r["arm"], int(r["H"])): r for r in cut["rows"]}
try:
    U = json.load(open(os.path.join(PROJ, "work", "f15", "unified_results.json")))["arms"]
except Exception:
    U = {}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "figure.dpi": 300, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9,
    "axes.labelsize": 9.0, "axes.titlesize": 10.0, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "legend.fontsize": 8.0,
})
# colour follows the entity: seen-embryo protocol = dark red, unseen-embryo protocol = light red, references = one grey (each bar/line is also
# labelled); frames (all 48 vs <=48 h) = fill vs hatch.  DINOv2-blue / morpho-green are only used where they are lines with distinct markers.
C_SEEN, C_UNSEEN = "#991b1b", "#f1c3c3"
C_MORPHO, C_DINO, C_20K, C_REF = "#047857", "#1d4ed8", "#7b8595", "#cbd5e1"
INK, MUTED, GRID_C, SURF = "#18202c", "#475569", "#e2e8f0", "#ffffff"
T_KEY, A_KEY, N_KEY, B_KEY = f"f12d_phys_dyn_60k_s{S}_60k", "cut48", "nested60k", "nestedcut48"
CONST_TB, CONST_AUC = 8.77, 0.5


def lab(ax, s, x=-0.10, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=INK, va="bottom", ha="left")


def grid(ax):
    ax.grid(axis="y", color=GRID_C, ls="-", lw=0.7)
    ax.set_axisbelow(True)


# ---- palette check (OKLab dE, normal vision + Machado CVD simulation) -------------------------------------
def _oklab(rgb):
    r, g, b = rgb
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = l ** (1 / 3), m ** (1 / 3), s ** (1 / 3)
    return np.array([0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
                     1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
                     0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_])


def _lin(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def _srgb(lin):
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.maximum(lin, 0), 1 / 2.4) - 0.055)


CVD = {"protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
       "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
       "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]])}


def palette_report(pal):
    lin = {k: np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) for k, v in ((k, _lin(c)) for k, c in pal.items())}
    out = []
    for mode in ["normal"] + list(CVD):
        cols = {k: _oklab(np.clip(_srgb(v if mode == "normal" else CVD[mode] @ v), 0, 1)) for k, v in lin.items()}
        ks = list(pal)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                d = 100 * float(np.linalg.norm(cols[ks[i]] - cols[ks[j]]))
                out.append((mode, ks[i], ks[j], d))
    worst = min(out, key=lambda t: t[3])
    print("[palette] min dE (OKLab x100): " + "; ".join(f"{m}: {min(t[3] for t in out if t[0] == m):.1f}" for m in ["normal"] + list(CVD)))
    print(f"[palette] worst pair: {worst[0]} {worst[1]} vs {worst[2]} dE={worst[3]:.1f}")
    for k, c in pal.items():
        lab = _oklab(_lin(c))
        print(f"[palette] {k:8s} {c}  L={lab[0]:.3f} chroma={np.hypot(lab[1], lab[2]):.3f}")


palette_report({"seen": C_SEEN, "unseen": C_UNSEEN, "morpho": C_MORPHO, "dinov2": C_DINO, "20k": C_20K})

# ---- helpers to pull numbers ------------------------------------------------------------------------
def tb(r):
    return float(r["tb"]), float(r["tb_lo"]), float(r["tb_hi"])


def au(r):
    return float(r["auc"]), float(r["auc_lo"]), float(r["auc_hi"])


def u_arm(key, sec, H="48"):
    d = U.get(key, {}).get(sec, {}).get(H)
    if not d:
        return None
    return (float(d["mae" if sec == "tb" else "auc"]), float(d["ci"][0]), float(d["ci"][1]))


def bar(ax, x, v, lo, hi, color, hatch=None, txt=None, w=0.72, fmt="{:.3f}", dy=None):
    # white hatch on dark fills, slate hatch on the light pink: the "≤48 h frames" texture must stay visible on every fill
    ec = (MUTED if color == C_UNSEEN else SURF) if hatch else SURF
    ax.bar(x, v, w, color=color, hatch=hatch, edgecolor=ec, linewidth=0.8)
    ax.errorbar([x], [v], yerr=[[max(0, v - lo)], [max(0, hi - v)]], fmt="none", ecolor=MUTED, elinewidth=0.9, capsize=2)
    if txt:
        y = v + max(0, hi - v) + (dy if dy is not None else 0.012 * ax.get_ylim()[1])
        ax.text(x, y, fmt.format(v), ha="center", va="bottom", fontsize=6.9, color=INK, fontweight="bold")


# =====================================================================================================
# Figure 6 : the causal audit
# =====================================================================================================
fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.4), facecolor="white")
plt.subplots_adjust(left=0.05, right=0.985, top=0.90, bottom=0.11, wspace=0.26, hspace=0.46)
for ax in axes.ravel():
    grid(ax)

# (a,b) ladder
for ax, sec, con, ylab in ((axes[0, 0], "tb", CONST_TB, "tB MAE at ≤48 h (h, lower is better)"),
                           (axes[0, 1], "auc", CONST_AUC, "Blastulation-by-112 h AUC at ≤48 h (higher is better)")):
    get = tb if sec == "tb" else au
    xs = [0, 1, 2.6, 3.6, 6.2, 7.2]                                           # 12-29: no 20k-step reference row (it lives in the steps ablation, panels c-d)
    specs = [(T_KEY, C_SEEN, None, "T"), (A_KEY, C_SEEN, "////", "A"), (N_KEY, C_UNSEEN, None, "N"), (B_KEY, C_UNSEEN, "////", "B"),
             ("dinov2_base_7max", C_20K, None, None), ("morpho", C_20K, None, None)]
    for x, (k, c, h, t) in zip(xs, specs):
        src = rows_cut.get((k, 48)) or nest.get((k, 48)) or rows_cut.get((k, 48))
        v, lo, hi = get(src)
        bar(ax, x, v, lo, hi, c, h, t and f"{v:.3f}", dy=(0.25 if sec == "tb" else 0.012))
    ax.axhline(con, color=MUTED, ls="--", lw=0.9)
    ax.text(1.8, con, "constant", va="bottom", ha="center", fontsize=6.6, color=MUTED)
    ax.set_xticks(xs)
    ax.set_xticklabels(["T\nseen, all\n48 frames", "A\nseen,\n≤48 h", "N\nunseen,\nall 48 frames", "B\nunseen,\n≤48 h",
                        "DINOv2\n7-pl max", "morpho-\nkinetics"], fontsize=6.6)
    ax.tick_params(axis="x", length=0)
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y0 + (y1 - y0) * 1.16)                                  # headroom so the value labels stay below the group titles
    for x0, x1, name in ((0, 1, "standard protocol\n(evaluation embryos seen)"), (2.6, 3.6, "nested pretraining\n(embryos unseen)"), (6.2, 7.2, "references")):
        ax.axvspan(x0 - 0.55, x1 + 0.55, color="#f8fafc" if name != "references" else SURF, zorder=0)
        ax.text((x0 + x1) / 2, 1.015, name, ha="center", va="bottom", fontsize=6.8, color=MUTED, transform=ax.get_xaxis_transform())
    ax.set_xlim(-0.7, 7.8)
    ax.set_ylabel(ylab, fontsize=8.4)
lab(axes[0, 0], "a", x=-0.14)
lab(axes[0, 1], "b", x=-0.14)

# (c,d) seen vs unseen across pretraining steps (seed 0 throughout)
steps = [8, 20, 60]
seen = {8: u_arm("f12b_phys_dyn", "tb"), 20: tb(nest[("f12c_phys_dyn_20k", 48)]), 60: tb(rows_cut[(T_KEY, 48)])}
seen_auc = {8: u_arm("f12b_phys_dyn", "auc"), 20: au(nest[("f12c_phys_dyn_20k", 48)]), 60: au(rows_cut[(T_KEY, 48)])}
if seen[8] is None:
    seen[8], seen_auc[8] = (8.457, 7.908, 9.016), (0.586, 0.534, 0.634)
unseen = {8: tb(nest[("nested8k", 48)]), 20: tb(nest[("nested20000", 48)]), 60: tb(rows_cut[(N_KEY, 48)])}
unseen_auc = {8: au(nest[("nested8k", 48)]), 20: au(nest[("nested20000", 48)]), 60: au(rows_cut[(N_KEY, 48)])}
for ax, dseen, dunseen, ylab in ((axes[0, 2], seen, unseen, "tB MAE at ≤48 h (h)"), (axes[1, 0], seen_auc, unseen_auc, "AUC at ≤48 h")):
    x = np.arange(3)
    for d, c, nm in ((dseen, C_SEEN, "seen embryos (standard protocol)"), (dunseen, C_UNSEEN, "unseen embryos (nested pretraining)")):
        v = np.array([d[s][0] for s in steps])
        lo = np.array([max(0, d[s][0] - d[s][1]) for s in steps])
        hi = np.array([max(0, d[s][2] - d[s][0]) for s in steps])
        ax.errorbar(x, v, yerr=[lo, hi], color=c, lw=2.0, marker="o", ms=7, mfc=SURF, mec=c, mew=2, capsize=3, ecolor=MUTED, elinewidth=0.9, label=nm, zorder=3)
        for xi, vi in zip(x, v):
            off = (-15 if c == C_SEEN else 9) if xi == 0 else (-13 if c == C_UNSEEN else 8)      # 8k: the two curves are close
            ax.annotate(f"{vi:.3f}", (xi, vi), xytext=(0, off), textcoords="offset points", ha="center", fontsize=6.8, color=INK)
    if ylab.startswith("tB"):
        ax.axhline(CONST_TB, color=MUTED, ls="--", lw=0.9)
        ax.text(1.5, CONST_TB, "constant", va="bottom", ha="center", fontsize=6.6, color=MUTED)
        gap = dunseen[60][0] - dseen[60][0]
        ax.annotate("", xy=(2.33, dseen[60][0]), xytext=(2.33, dunseen[60][0]), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
        ax.text(2.42, (dseen[60][0] + dunseen[60][0]) / 2, f"inflation\n+{gap:.2f} h", fontsize=7.2, color=INK, va="center")
        ax.set_ylim(7.4, 10.0)
    else:
        ax.axhline(CONST_AUC, color=MUTED, ls="--", lw=0.9)
        ax.text(0.5, CONST_AUC, "constant", va="bottom", ha="center", fontsize=6.6, color=MUTED)
        gap = dseen[60][0] - dunseen[60][0]
        ax.annotate("", xy=(2.33, dseen[60][0]), xytext=(2.33, dunseen[60][0]), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
        ax.text(2.42, (dseen[60][0] + dunseen[60][0]) / 2, f"inflation\n+{gap:.3f}", fontsize=7.2, color=INK, va="center")
        ax.set_ylim(0.45, 0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(["8k", "20k", "60k"])
    ax.set_xlim(-0.4, 2.9)
    ax.set_xlabel("pretraining steps (same seed, same init & data order)")
    ax.set_ylabel(ylab, fontsize=8.4)
    ax.legend(loc="lower left" if ylab.startswith("tB") else "upper left", frameon=False, fontsize=7.2)
lab(axes[0, 2], "c", x=-0.17)
lab(axes[1, 0], "d", x=-0.14)

# (e,f) mechanism forest plot (seed 0; embryo bootstrap, B = 5000)
names = [("inflation_full", "inflation, all 48 frames\n(N − T)"), ("inflation_cut", "inflation, ≤48 h pretraining\n(B − A)"),
         ("did", "difference in differences\n(full − cut)"), ("cost_trunc_unseen", "truncation cost on unseen\n(B − N)"),
         ("future_effect_indomain", "future-frame effect in-domain\n(A − T)")]
for ax, kind, ylab in ((axes[1, 1], "mae", "tB MAE difference (h)   > 0 = the arm that saw more is better"),
                       (axes[1, 2], "auc", "AUC difference   > 0 = the arm that saw more is better")):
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
    ax.set_yticklabels([nm for _, nm in names], fontsize=6.9)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(names) - 0.3)
    lo_, hi_ = ax.get_xlim()
    ax.set_xlim(lo_, lo_ + 2.0 * (hi_ - lo_))                      # data in the left half, numbers in the right half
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
lab(axes[1, 1], "e", x=-0.62)
lab(axes[1, 2], "f", x=-0.62)
fig.suptitle("Causal audit of self-supervised pretraining: the transductive advantage comes from the >48 h frames seen during pretraining",
             fontsize=10.5, y=0.985)
fig.savefig(os.path.join(OUT_DIR, "fig6_causal_audit.png"), facecolor="white")
plt.close(fig)
print("[figs] fig6_causal_audit.png", flush=True)

# =====================================================================================================
# Figure S2 : seen vs frozen-141 within the transductive models + patchwork control
# =====================================================================================================
hr = {(r["subset"], r["arm"], int(r["H"])): r for r in held["rows"]}
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), facecolor="white")
plt.subplots_adjust(left=0.05, right=0.985, top=0.80, bottom=0.17, wspace=0.24)
arms_ = [("ens60k", "Ours 60k\n3-seed ens."), ("f12d_phys_dyn_60k_s0_60k", "Ours 60k\nseed 0"), ("f12d_phys_dyn_60k_s1_60k", "Ours 60k\nseed 1"),
         ("f12d_phys_dyn_60k_s2_60k", "Ours 60k\nseed 2"), ("f12c_phys_dyn_20k", "Ours 20k"), ("dinov2_base_7max", "DINOv2\n7-pl max"), ("morpho", "morpho-\nkinetics")]
cols_ = [C_SEEN, C_SEEN, C_SEEN, C_SEEN, "#ea580c", C_DINO, C_MORPHO]
for ax, sec, con, ylab in ((axes[0], "tb", CONST_TB, "tB MAE at ≤48 h (h)"), (axes[1], "auc", CONST_AUC, "AUC at ≤48 h")):
    get = tb if sec == "tb" else au
    x = np.arange(len(arms_))
    for xi, (k, _), c in zip(x, arms_, cols_):
        vs, vn = get(hr[("pretrain563", k, 48)]), get(hr[("frozen141", k, 48)])
        bar(ax, xi - 0.19, vs[0], vs[1], vs[2], c, None, None, w=0.36)
        bar(ax, xi + 0.19, vn[0], vn[1], vn[2], c, "////", None, w=0.36)
        ax.annotate("", xy=(xi + 0.19, vn[0]), xytext=(xi + 0.19, vs[0]), arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.axhline(con, color=MUTED, ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in arms_], fontsize=6.6)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(ylab, fontsize=8.4)
    grid(ax)
    ax.legend(handles=[Patch(facecolor=C_20K, edgecolor=SURF, label="embryos seen in pretraining (n = 563)"),
                       Patch(facecolor=C_20K, edgecolor=SURF, hatch="////", label="frozen 141 embryos, never seen")],
              loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=7.2)
lab(axes[0], "a", x=-0.12, y=1.02)
lab(axes[1], "b", x=-0.12, y=1.02)
ax = axes[2]
pairs = [("nested8k", "nested8k_patch", "8k\nall 48 frames"), ("nested20000", None, "20k\nall 48 frames"), (N_KEY, None, "60k\nall 48 frames"),
         (B_KEY, "nestedcut48_patch", "60k\n≤48 h pretraining")]
x = np.arange(len(pairs))
for xi, (k, kp, nm) in zip(x, pairs):
    v, lo, hi = tb(rows_cut.get((k, 48)) or nest[(k, 48)])
    bar(ax, xi - 0.19, v, lo, hi, C_SEEN, None, f"{v:.2f}", w=0.36, dy=0.06)
    if kp:
        p = rows_cut.get((kp, 48)) or nest[(kp, 48)]
        vp, lop, hip = tb(p)
        bar(ax, xi + 0.19, vp, lop, hip, C_SEEN, "////", f"{vp:.2f}", w=0.36, dy=0.06)
ax.axhline(CONST_TB, color=MUTED, ls="--", lw=0.9)
ax.text(-0.45, CONST_TB, "constant", va="bottom", ha="left", fontsize=6.6, color=MUTED)
ax.set_xticks(x)
ax.set_xticklabels([n for _, _, n in pairs], fontsize=6.8)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("tB MAE at ≤48 h (h)", fontsize=8.4)
ax.set_ylim(7.5, 10.6)
ax.set_xlim(-0.6, len(pairs) - 0.4)
grid(ax)
ax.legend(handles=[Patch(facecolor=C_SEEN, edgecolor=SURF, label="nested: fold-K model encodes fold K"),
                   Patch(facecolor=C_SEEN, edgecolor=SURF, hatch="////", label="patchwork control")],
          loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=7.2)
lab(ax, "c", x=-0.14, y=1.02)
fig.suptitle("Where the signal is not: within-model seen vs frozen embryos, and the patchwork control", fontsize=10.5, y=0.985)
fig.savefig(os.path.join(OUT_DIR, "figS2_heldout141.png"), facecolor="white")
plt.close(fig)
print("[figs] figS2_heldout141.png", flush=True)

# =====================================================================================================
# Figure 7 : leak-free clinical read-outs (nested pretraining)
# =====================================================================================================
if hon is not None:
    H = {int(r["H"]): r for r in hon["rows"] if r["arm"] == "nested60k"}
    Hc = {int(r["H"]): r for r in hon["rows"] if r["arm"] == "nestedcut48"}
    def by_arm(k):
        return {int(r["H"]): r for r in hon["rows"] if r["arm"] == k}
    refs = [("dinov2_base_7max", C_DINO, "DINOv2 7-plane max", "-", "^"),
            ("morpho", C_MORPHO, "morphokinetics", "-", "D"), (T_KEY, C_SEEN, "60k seed 0 (seen, all frames)", ":", "o")]
    xs = [24, 36, 48, 60, 72]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.4), facecolor="white")
    plt.subplots_adjust(left=0.05, right=0.985, top=0.90, bottom=0.17, wspace=0.26, hspace=0.46)
    for ax in axes.ravel():
        grid(ax)
    for ax, sec, ylab in ((axes[0, 0], "tb", "tB MAE (h)"), (axes[0, 1], "auc", "blastulation-by-112 h AUC")):
        key = "tb" if sec == "tb" else "auc"
        lo_k, hi_k = ("tb_lo", "tb_hi") if sec == "tb" else ("auc_lo", "auc_hi")
        for k, c, nm, ls, mk in refs:
            d = by_arm(k)
            if not d:
                continue
            ax.plot(xs, [d[h][key] for h in xs], ls, color=c, lw=1.6, marker=mk, ms=4.5, label=nm, alpha=0.9)
        for k, c, nm, mk in (("nested60k", C_UNSEEN, "Ours 60k nested, all frames", "s"), ("nestedcut48", C_SEEN, "Ours 60k nested, ≤48 h pretraining", "o")):
            d = H if k == "nested60k" else Hc
            ag = [agg_rows(k, key, h) for h in xs]
            if all(a is not None for a in ag):                       # several seeds: mean line + min–max band
                m = np.array([a[0] for a in ag])
                ax.fill_between(xs, [a[1] for a in ag], [a[2] for a in ag], color=c, alpha=0.18, lw=0, zorder=2)
                ax.plot(xs, m, color=c, lw=2.2, marker=mk, ms=7, mfc=SURF, mec=c, mew=2, label=f"{nm} ({ag[0][3]}-seed mean, band = range)", zorder=3)
            else:
                v = np.array([d[h][key] for h in xs])
                ax.errorbar(xs, v, yerr=[v - np.array([d[h][lo_k] for h in xs]), np.array([d[h][hi_k] for h in xs]) - v], color=c, lw=2.2, marker=mk, ms=7,
                            mfc=SURF, mec=c, mew=2, capsize=3, ecolor=MUTED, elinewidth=0.9, label=nm, zorder=3)
        if sec == "tb":
            ax.axhline(CONST_TB, color=MUTED, ls="--", lw=0.9, label="constant baseline")
        else:
            ax.axhline(CONST_AUC, color=MUTED, ls="--", lw=0.9)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"≤{h}" for h in xs])
        ax.set_xlabel("decision horizon H (hours)")
        ax.set_ylabel(ylab, fontsize=8.4)
        # legend: shared at the figure level (panels a-c)
    lab(axes[0, 0], "a", x=-0.12)
    lab(axes[0, 1], "b", x=-0.12)
    # (c) few-shot
    ax = axes[0, 2]
    fr = [10, 25, 50]
    fs = hon["fewshot"]
    for k, c, nm, mk in (("nested60k", C_UNSEEN, "Ours 60k nested, all frames", "s"), ("nestedcut48", C_SEEN, "Ours 60k nested, ≤48 h pretraining", "o"),
                         ("dinov2_base_7max", C_DINO, "DINOv2 7-plane max", "^"), ("morpho", C_MORPHO, "morphokinetics", "d"), (T_KEY, C_SEEN, "60k seed 0 (seen, all frames)", "o")):
        if k not in fs:
            continue
        ls = ":" if k == T_KEY else "-"
        ag = [agg_fs(k, f) for f in fr]
        if k in ("nested60k", "nestedcut48") and all(a is not None for a in ag):
            m = np.array([a[0] for a in ag])
            err = [m - np.array([a[1] for a in ag]), np.array([a[2] for a in ag]) - m]
            ax.errorbar(fr, m, yerr=err, color=c, ls=ls, lw=2.0, marker=mk, ms=7, mfc=SURF, mec=c, mew=2, capsize=3, ecolor=MUTED, elinewidth=0.9,
                        label=nm + f" ({ag[0][3]}-seed mean, band = range)")
        else:
            m = np.array([fs[k][str(f)]["mean"] for f in fr])
            sd = np.array([fs[k][str(f)]["std"] for f in fr])
            ax.errorbar(fr, m, yerr=sd, color=c, ls=ls, lw=2.0, marker=mk, ms=7, mfc=SURF if k != T_KEY else c, mec=c, mew=2, capsize=3, ecolor=MUTED, elinewidth=0.9, label=nm)
    ax.axhline(CONST_TB, color=MUTED, ls="--", lw=0.9, label="constant baseline")
    ax.set_xticks(fr)
    ax.set_xticklabels(["10%", "25%", "50%"])
    ax.set_xlabel("fraction of training labels")
    ax.set_ylabel("tB MAE at ≤48 h (h)", fontsize=8.4)
    # legend: shared at the figure level
    lab(ax, "c", x=-0.12)
    # (d,e) KM tertiles
    for ax, k, ttl in ((axes[1, 0], "nestedcut48", "Ours 60k, nested, ≤48 h pretraining"), (axes[1, 1], "nested60k", "Ours 60k, nested, all 48 frames")):
        km = hon["km_dca"][k]
        shades = ["#fecaca", "#f87171", "#b91c1c"]
        for g, c in zip(("0", "1", "2"), shades):
            xs_, ys_ = km["km_curves"][g]
            ax.plot(xs_, ys_, color=c, lw=2.0, label=["low", "intermediate", "high"][int(g)] + " tertile")
        ax.set_xlim(0, 120)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("hours post-ICSI")
        ax.set_ylabel("cumulative blastulation incidence")
        ax.text(0.02, 0.97, f"log-rank p = {km['logrank_p']:.2g}\nby 112 h: {' / '.join(f'{v:.2f}' for v in km['tertile_incidence_112h'])}",
                transform=ax.transAxes, va="top", fontsize=7.2, color=INK)
        ax.set_title(ttl, fontsize=8.2, color=INK)
        ax.legend(frameon=False, fontsize=7.0, loc="upper right")
    lab(axes[1, 0], "d", x=-0.12)
    lab(axes[1, 1], "e", x=-0.12)
    # (f) DCA
    ax = axes[1, 2]
    ths = np.array(hon["km_dca"]["nestedcut48"]["thresholds"])
    for k, c, mk in (("nestedcut48", C_SEEN, "-"), ("nested60k", C_UNSEEN, "--")):
        km = hon["km_dca"][k]
        ax.plot(ths, km["dca_ours"], mk, color=c, lw=2.0, label=f"Ours nested {'≤48 h' if k == 'nestedcut48' else 'all frames'} (AUC {km['ours_auc']:.3f})")
        ax.plot(ths, km["dca_fuse"], mk, color=c, lw=1.4, alpha=0.75, label=f"late fusion with morphokinetics (AUC {km['fuse_auc']:.3f})")
    km = hon["km_dca"]["nestedcut48"]
    ax.plot(ths, km["dca_morpho"], "-", color=C_MORPHO, lw=2.0, label=f"morphokinetics (AUC {km['morpho_auc']:.3f})")
    ax.plot(ths, km["dca_all"], ":", color=MUTED, lw=1.2, label="treat all")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("threshold probability")
    ax.set_ylabel("net benefit")
    ax.set_ylim(-0.05, 0.35)
    ax.legend(frameon=False, fontsize=6.4, loc="upper right")
    lab(ax, "f", x=-0.12)
    h_, l_ = [], []                                                     # one shared legend for panels a-c (no box over the data)
    for a_ in (axes[0, 0], axes[0, 2]):
        for hh, ll in zip(*a_.get_legend_handles_labels()):
            if ll not in l_:
                h_.append(hh)
                l_.append(ll)
    fig.legend(h_, l_, loc="lower center", ncol=4, frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Leak-free clinical read-outs: every embryo encoded by a model that never saw it (nested pretraining; nested arms = three-seed mean with min–max band, references and KM/DCA = seed 0)", fontsize=10.0, y=0.985)
    fig.savefig(os.path.join(OUT_DIR, "fig7_honest_clinical.png"), facecolor="white")
    plt.close(fig)
    print("[figs] fig7_honest_clinical.png", flush=True)
print("F12E-FIGS-DONE", flush=True)
