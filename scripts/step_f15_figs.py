#!/usr/bin/env python
"""step_f15_figs.py -- paper (v3) figures 4, 6, 7, 8 from the SINGLE unified evaluation JSON
(work/f15/unified_results.json -> results/f15/) plus the f12d derived nodes (f12d_derive: "Ours" = 60k steps, 3 seeds)
and the Tier-1/2 QC montages.  Figure 1-3 and 5 are unchanged from v1 (fig5 Oocytor panels are reproduced in fig4 D-F);
Figure S1 (pretraining-steps scaling) is produced by step_f12d_steps_eval.py."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f12d_derive  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RES15 = os.environ.get("F15_RES", r"E:\4d\results\f15")
RES16 = os.environ.get("F16_RES", r"E:\4d\results\f16")   # review 2026-12-28: Exp A read-out with the 60k seeds (step_f16f_expA60k.py)
OUT_DIR = os.environ.get("PAPER_DIR", r"E:\4d\paper")
os.makedirs(OUT_DIR, exist_ok=True)
R = f12d_derive.load(RES15, os.environ.get("F12D_RES", r"E:\4d\results\f12d"))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "figure.dpi": 300, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9,
    "axes.labelsize": 9.0, "axes.titlesize": 10.0, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "legend.fontsize": 8.0,
})
C_OURS, C_OURS20K, C_OURS8K, C_1P, C_BASE, C_S1, C_S2, C_S3 = "#b91c1c", "#f87171", "#ea580c", "#047857", "#64748b", "#1d4ed8", "#4f46e5", "#6d28d9"
C_S1B, C_S3B = "#60a5fa", "#a78bfa"
INK, MUTED, GRID_C = "#18202c", "#475569", "#e2e8f0"
COL = {"ours60k": C_OURS, "f12c_phys_dyn_20k": C_OURS20K, "f12b_phys_dyn": C_OURS8K, "f13_1plane_f0": C_1P, "f12b_reg": C_BASE, "f12_holdout": "#94a3b8",
       "dinov2_base_f0": C_S1, "dinov2_base_7mean": C_S1B, "dinov2_base_7max": "#93c5fd", "vit_mae_base_f0": C_S2,
       "videomae_base_f0_tub": C_S3, "videomae_base_7mean_tub": C_S3B, "videomae_base_f0_16f": "#c4b5fd", "videomae_base_7mean_16f": "#ddd6fe",
       "sampling": "#334155"}
LBL = {"ours60k": "Ours 60k\n8.1M\n3 seeds", "f12c_phys_dyn_20k": "phys+dyn\n20k (prev.)", "f12b_phys_dyn": "phys+dyn\n8k",
       "dinov2_base_f0": "DINOv2\nF0", "vit_mae_base_f0": "ViT-MAE\nF0", "videomae_base_f0_tub": "VideoMAE\nF0 tub.",
       "f12_holdout": "F12 base\n20M/20k", "f12b_reg": "reg\n8k", "f13_1plane_f0": "phys+dyn\n1-plane",
       "dinov2_base_7mean": "DINOv2\n7-pl mean", "dinov2_base_7max": "DINOv2\n7-pl max",
       "videomae_base_f0_16f": "VideoMAE\nF0 16-fr", "videomae_base_7mean_tub": "VideoMAE\n7-pl tub.",
       "videomae_base_7mean_16f": "VideoMAE\n7-pl 16-fr", "sampling": "sampling\ncovariates"}
HORIZONS = [24, 36, 48, 60, 72]


def lab(ax, s, x=-0.11, y=1.05):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=INK, va="bottom", ha="left")


def bars(ax, keys, vals, los, his, ref=None, ref_lab=None, fmt="{:.3f}", star=None):
    x = np.arange(len(keys))
    v = np.array([np.nan if vals[k] is None else vals[k] for k in keys], float)
    lo = np.array([np.nan if (los[k] is None or vals[k] is None) else max(0.0, vals[k] - los[k]) for k in keys], float)
    hi = np.array([np.nan if (his[k] is None or vals[k] is None) else max(0.0, his[k] - vals[k]) for k in keys], float)
    ax.bar(x, v, 0.66, color=[COL[k] for k in keys], edgecolor="white", yerr=[np.nan_to_num(lo), np.nan_to_num(hi)], error_kw={"lw": 0.9, "ecolor": MUTED, "capsize": 2})
    for i, k in enumerate(keys):
        if np.isfinite(v[i]):
            ax.text(i, v[i] + (hi[i] if np.isfinite(hi[i]) else 0) + 0.012 * np.nanmax(v), fmt.format(v[i]), ha="center", va="bottom", fontsize=6.8,
                    fontweight="bold" if k == "ours60k" else "normal", color=INK)
    if ref is not None:
        ax.axhline(ref, color=MUTED, ls="--", lw=0.9)
        ax.text(len(keys) - 0.4, ref, " " + ref_lab, va="bottom", ha="left", fontsize=6.4, color=MUTED)
    ax.set_xlim(-0.6, len(keys) - 0.4 + (1.6 if ref is not None else 0.1))
    ax.set_xticks(x)
    ax.set_xticklabels([LBL.get(k, k) for k in keys], fontsize=5.8)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID_C, ls="--", lw=0.7)
    ax.set_axisbelow(True)
    return v


def arm(k, sec, H="48"):
    a = R["arms"].get(k)
    if a is None:
        return None, None, None
    d = a[sec].get(H)
    if d is None:
        return None, None, None
    pt = d["mae"] if sec == "tb" else d["auc"]
    if "sd" in d and np.isfinite(d["sd"]):          # derived three-seed arm: mean ± SD over seeds
        return pt, pt - d["sd"], pt + d["sd"]
    return pt, d["ci"][0], d["ci"][1]


def make_fig4():
    keys = ["dinov2_base_f0", "vit_mae_base_f0", "videomae_base_f0_tub", "f12_holdout", "f12b_reg", "f13_1plane_f0", "f12b_phys_dyn", "f12c_phys_dyn_20k", "ours60k"]
    keys = [k for k in keys if k in R["arms"]]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), facecolor="white")
    plt.subplots_adjust(left=0.055, right=0.985, top=0.885, bottom=0.13, wspace=0.25, hspace=0.42)
    fig.text(0.055, 0.965, "Comparison with 86M external foundation models under one evaluation protocol",
             fontsize=11.6, fontweight="bold", color=INK)
    fig.text(0.055, 0.942, "5-fold embryo-grouped CV, nested hyper-parameter selection, 95% embryo-bootstrap CIs (Ours: mean ± SD over three pretraining seeds); 86M baselines on the central F0 plane (7-plane variants: Fig. 8, Table 3).",
             fontsize=8.0, color=MUTED)
    fig.text(0.055, 0.922, "Strict zero-future-frame ≤48 h forecasting (Nantes: tB n = 468, blastulation n = 516) · appearance-only age on the frozen 141 test embryos · cross-species zero-shot on 466 Oocytor mouse oocytes (5-fold movie-grouped CV).",
             fontsize=8.0, color=MUTED)

    def get(sec, sub=None):
        vals, los, his = {}, {}, {}
        for k in keys:
            a = R["arms"][k]
            if sec == "tb":
                d = a["tb"]["48"]
                vals[k] = d["mae"]
                los[k], his[k] = (d["mae"] - d["sd"], d["mae"] + d["sd"]) if "sd" in d else (d["ci"][0], d["ci"][1])
            elif sec == "auc":
                d = a["auc"]["48"]
                vals[k] = d["auc"]
                los[k], his[k] = (d["auc"] - d["sd"], d["auc"] + d["sd"]) if "sd" in d else (d["ci"][0], d["ci"][1])
            elif sec == "age":
                d = a.get("age")
                if d:
                    vals[k] = d["mae"]
                    los[k], his[k] = (d["mae"] - d["sd"], d["mae"] + d["sd"]) if "sd" in d else (d["ci"][0], d["ci"][1])
                else:
                    vals[k] = los[k] = his[k] = None
            else:
                d = a.get("ooc")
                if d:
                    vals[k] = d[sub]
                    if sub + "_sd" in d:
                        los[k], his[k] = d[sub] - d[sub + "_sd"], d[sub] + d[sub + "_sd"]
                    else:
                        los[k] = d.get(sub + "_ci", [np.nan, np.nan])[0] if sub + "_ci" in d else np.nan
                        his[k] = d[sub + "_ci"][1] if sub + "_ci" in d else np.nan
                else:
                    vals[k] = los[k] = his[k] = None
        return vals, los, his

    ax = axes[0, 0]
    v, lo, hi = get("tb")
    bars(ax, keys, v, lo, hi, ref=R["const_tb"] * 0 + 8.77, ref_lab="constant 8.77 h", fmt="{:.3f}")
    ax.set_ylim(7.4, 9.5)
    ax.set_ylabel("Strict ≤48 h $t_B$ MAE (h, ↓)", fontweight="bold")
    ax.set_title("A  Early blastocyst-time forecasting", loc="left", fontweight="bold")
    ax = axes[0, 1]
    v, lo, hi = get("auc")
    bars(ax, keys, v, lo, hi, ref=0.5, ref_lab="chance", fmt="{:.3f}")
    ax.set_ylim(0.3, 0.82)
    ax.set_ylabel("Blastulation by 112 h AUC (↑)", fontweight="bold")
    ax.set_title("B  ≤48 h blastulation prediction", loc="left", fontweight="bold")
    ax = axes[0, 2]
    v, lo, hi = get("age")
    bars(ax, keys, v, lo, hi, fmt="{:.2f}")
    ax.set_ylabel("Appearance-age MAE (h, ↓)", fontweight="bold")
    ax.set_title("C  Appearance-only developmental age (test-141)", loc="left", fontweight="bold")
    specs = [("ooc", "age_r", "D  Cross-species maturation age (r, ↑)", "Pearson r (n = 466 movies)", "d"),
             ("ooc", "speed_r", "E  Cross-species Tier-2 cytoplasmic speed (r, ↑)", "Pearson r (n = 311)", "e"),
             ("ooc", "r_r", "F  Cross-species Tier-1 membrane radius (r, ↑)", "Pearson r (n = 466)", "f")]
    for ax, (sec, sub, title, ylab, l) in zip(axes[1], specs):
        v, lo, hi = get(sec, sub)
        bars(ax, keys, v, lo, hi, fmt="{:.3f}")
        ax.set_ylim(0.2, 0.95)
        ax.set_ylabel(ylab, fontweight="bold")
        ax.set_title(title, loc="left", fontweight="bold")
    p = os.path.join(OUT_DIR, "fig4_sota_zstack_seeds.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    print("saved", p)


def make_fig6():
    A = R["arms"]
    order = [("ours60k", "Ours 60k steps (8.1M; mean of 3 seeds)", C_OURS, "o", 2.4, "-"),
             ("f12c_phys_dyn_20k", "Ours 20k steps (previous version)", C_OURS20K, "o", 1.2, ":"),
             ("dinov2_base_f0", "DINOv2-base F0 (86.6M)", C_S1, "s", 1.4, "-"),
             ("dinov2_base_7max", "DINOv2-base 7-plane max", C_S1B, "s", 1.4, "-"),
             ("vit_mae_base_f0", "ViT-MAE-base F0 (85.8M)", C_S2, "s", 1.4, "-"),
             ("videomae_base_7mean_tub", "VideoMAE-base 7-plane tubelet", C_S3B, "s", 1.4, "-"),
             ("videomae_base_7mean_16f", "VideoMAE-base 7-plane 16-frame", "#c4b5fd", "^", 1.2, "-"),
             ("f12b_reg", "MAE reg 8.1M", C_BASE, "s", 1.2, "-")]
    order = [o for o in order if o[0] in A]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), facecolor="white")
    plt.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.09, wspace=0.25, hspace=0.36)
    fig.suptitle("Clinical downstream utility under ONE protocol (zero future frames)", fontsize=11.6, fontweight="bold", color=INK, y=0.965)
    ax = axes[0, 0]
    for k, l, c, m, lw, ls in order:
        ys = [A[k]["auc"].get(str(H), {}).get("auc", np.nan) for H in HORIZONS]
        ax.plot(HORIZONS, ys, marker=m, ms=4.5, lw=lw, ls=ls, color=c, label=l)
    ax.axhline(0.5, color="#94a3b8", ls="--", lw=1.0)
    ax.set_xticks(HORIZONS); ax.set_xticklabels([f"≤{H} h" for H in HORIZONS])
    ax.set_ylabel("Blastulation by 112 h AUC (↑)", fontweight="bold")
    ax.set_title("a  Strict causal horizon trajectories", loc="left", fontweight="bold")
    ax.grid(axis="y", color=GRID_C, ls="--", lw=0.7); ax.set_axisbelow(True); ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=6.8)
    ax = axes[0, 1]
    for k, l, c, m, lw, ls in order:
        fs = R["fewshot"].get(k)
        if not fs:
            continue
        xs = [10, 25, 50]
        ax.errorbar(xs, [fs[str(p)]["mean"] for p in xs], yerr=[fs[str(p)]["std"] for p in xs], marker=m, ms=4, capsize=2.5, lw=lw, ls=ls, color=c, label=l)
    ax.axhline(8.77, color="#94a3b8", ls="--", lw=1.0, label="Constant baseline (8.77 h)")
    ax.set_xticks([10, 25, 50]); ax.set_xticklabels(["10%", "25%", "50%"])
    ax.set_xlabel("Fraction of clinical training labels", fontweight="bold")
    ax.set_ylabel("Strict ≤48 h $t_B$ MAE (h, ↓)", fontweight="bold")
    ax.set_title("b  Few-shot label efficiency (nested, 15 subsamples)", loc="left", fontweight="bold")
    ax.grid(axis="y", color=GRID_C, ls="--", lw=0.7); ax.set_axisbelow(True); ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=6.6)
    km = R.get("km_dca60", R["km_dca"])
    km20 = R.get("km_dca", {})
    ax = axes[1, 0]
    cols = {"0": "#64748b", "1": "#d97706", "2": "#b91c1c"}
    names = {"0": "Low tertile", "1": "Intermediate tertile", "2": "High tertile"}
    inc = km.get("tertile_incidence_112h", [np.nan] * 3)
    for g, ic in zip(["2", "1", "0"], inc[::-1]):
        xs, ys = km["km_curves"][g]
        ax.step(xs, ys, where="post", lw=2.1, color=cols[g], label=f"{names[g]} ({ic:.2f} by 112 h)")
    ax.set_xlim(60, 118); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Hours post-ICSI", fontweight="bold")
    ax.set_ylabel("Cumulative blastulation incidence", fontweight="bold")
    lrp = "p < 10⁻⁴" if km["logrank_p"] < 1e-4 else f"p = {km['logrank_p']:.4f}"
    ax.set_title(f"c  Kaplan–Meier by ≤48 h score tertile of the 3-seed ensemble (log-rank {lrp})", loc="left", fontweight="bold")
    ax.grid(color=GRID_C, ls="--", lw=0.7); ax.set_axisbelow(True); ax.legend(loc="upper left", frameon=True, facecolor="white")
    ax = axes[1, 1]
    ths = km["thresholds"]
    ax.plot(ths, km["dca_fuse"], lw=2.3, color=C_OURS, label=f"Morphokinetics + Ours 60k (AUC {km['fuse_auc']:.3f})")
    ax.plot(ths, km["dca_morpho"], lw=1.7, color=C_S1, ls="-.", label=f"Morphokinetics only (AUC {km['morpho_auc']:.3f})")
    ax.plot(ths, km["dca_ours"], lw=1.8, color=C_OURS8K, ls=":", label=f"Ours 60k alone, ensemble (AUC {km['ours_auc']:.3f})")
    if km20:
        ax.plot(ths, km20["dca_ours"], lw=1.1, color=C_OURS20K, ls="--", label=f"Ours 20k alone, previous (AUC {km20['ours_auc']:.3f})")
    ax.plot(ths, km["dca_all"], lw=1.1, color=C_BASE, ls="--", label="Treat all")
    ax.axhline(0.0, color=INK, lw=0.9, label="Treat none")
    ax.set_xlim(0.30, 0.85); ax.set_ylim(-0.1, 0.5)
    ax.set_xlabel("Decision threshold probability", fontweight="bold")
    ax.set_ylabel("Clinical net benefit", fontweight="bold")
    ax.set_title("d  Decision curve analysis (blastulation by 112 h)", loc="left", fontweight="bold")
    ax.grid(color=GRID_C, ls="--", lw=0.7); ax.set_axisbelow(True); ax.legend(loc="upper right", frameon=True, facecolor="white")
    p = os.path.join(OUT_DIR, "fig6_clinical_downstream.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    print("saved", p)


def make_fig7():
    S = R["staging"]
    encs = [("dinov2_base_f0", "DINOv2-base\n(86.6M)", C_S1), ("vit_mae_base_f0", "ViT-MAE-base\n(85.8M)", C_S2),
            ("videomae_base_f0_tub", "VideoMAE-base\n(86.2M)", C_S3), ("f12b_reg", "MAE reg\n(8.1M)", C_BASE),
            ("f12c_phys_dyn_20k", "Ours 20k\n(prev., 8.1M)", C_OURS20K), ("ours60k", "Ours 60k\n3 seeds\n(8.1M)", C_OURS)]
    encs = [e for e in encs if e[0] in S]
    prots = [("P-A", "Static appearance\n(no timing cue)"), ("P-B4", "Causal K = 4\n(no timing)"), ("P-B4+t", "Causal K = 4\n+ timing covariates"), ("P-B8+t", "Causal K = 8\n+ timing covariates")]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), facecolor="white")
    plt.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.22, wspace=0.24)
    ax = axes[0]
    x = np.arange(len(encs))
    w = 0.2
    shades = [0.38, 0.62, 0.85, 1.0]
    for j, (pk, pl) in enumerate(prots):
        vals = [S[e[0]].get(pk, {}).get("macro_f1", np.nan) for e in encs]
        bars_ = ax.bar(x + (j - 1.5) * w, vals, w, color=[e[2] for e in encs], alpha=shades[j], edgecolor="white", label=pl)
        for b, v in zip(bars_, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels([e[1] for e in encs])
    ax.set_ylabel("16-phase macro-F1 (↑)", fontweight="bold")
    ax.set_title("a  Static appearance vs. causal context (K = 4 / 8)", loc="left", fontweight="bold")
    ax.set_ylim(0, 0.64)                      # head-room so the legend never covers the value labels of the first encoder group
    ax.grid(axis="y", color=GRID_C, ls="--", lw=0.7); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.2, ncol=2)
    ax = axes[1]
    rows = [(e[0], e[1].replace("\n", " "), e[2]) for e in encs]
    y = np.arange(len(rows))[::-1].astype(float)
    h = 0.26
    prots_b = [("P-A", 0.38, "Static appearance"), ("P-B4", 0.66, "Causal K = 4"), ("P-B4+t", 1.0, "Causal K = 4 + timing")]
    for j, (pk, alpha, pl) in enumerate(prots_b):
        vals = [S[r[0]].get(pk, {}).get("macro_f1", np.nan) for r in rows]
        cols = [r[2] for r in rows]
        bars_ = ax.barh(y + (1 - j) * h, vals, h, color=cols, alpha=alpha, edgecolor="white", label=pl)
        for b_, v in zip(bars_, vals):
            if np.isfinite(v):
                ax.text(v + 0.004, b_.get_y() + b_.get_height() / 2, f"{v:.3f}", va="center", fontsize=6.4, color=INK if j == 2 else MUTED)
    if "dyn_only" in S:
        ax.axvline(S["dyn_only"]["macro_f1"], color="#0f766e", ls=":", lw=1.3)
        ax.text(S["dyn_only"]["macro_f1"] + 0.004, y[0] + 0.55, f"pixel dynamics only ({S['dyn_only']['macro_f1']:.3f})", fontsize=6.8, color="#0f766e", va="bottom")
    if "P-B4+dyn" in S.get("f12c_phys_dyn_20k", {}):
        v = S["f12c_phys_dyn_20k"]["P-B4+dyn"]["macro_f1"]
        ax.plot([v], [y[[r[0] for r in rows].index("f12c_phys_dyn_20k")]], marker="D", ms=5, color="#b45309", ls="none", label="Ours 20k + pixel dynamics")
    ax.set_yticks(y); ax.set_yticklabels([r[1] for r in rows], fontsize=7.8)
    ax.set_xlabel("16-phase macro-F1 (↑)", fontweight="bold")
    ax.set_title("b  Same protocols, horizontal view (pixel-dynamics reference line)", loc="left", fontweight="bold")
    ax.grid(axis="x", color=GRID_C, ls="--", lw=0.7); ax.set_axisbelow(True)
    ax.set_xlim(0, 0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, fontsize=7.4)
    fig.suptitle("16-phase morphokinetic staging under the same protocols for every encoder: static appearance vs. causal context, with and without timing covariates", fontsize=10.2, fontweight="bold", color=INK, y=0.97)
    p = os.path.join(OUT_DIR, "fig7_dynamic_staging.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    print("saved", p)


def make_fig8():
    A, E, X = R["arms"], R["paired"].get("expB", {}), R.get("expA", {})
    fig = plt.figure(figsize=(15.0, 9.4), facecolor="white")
    gs = GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.26, left=0.06, right=0.98, top=0.90, bottom=0.09)
    fig.text(0.06, 0.965, "Closing the two gaps: multi-plane pooling of the 86M baselines (a–c) and Tier-1/Tier-2 operators on the human cohort (d–f)",
             fontsize=10.8, fontweight="bold", color=INK)
    fams = [("dinov2_base", "DINOv2-base", C_S1), ("vit_mae_base", "ViT-MAE-base", C_S2), ("videomae_base", "VideoMAE-base", C_S3)]
    variants = [("f0", "F0 plane", 0.38), ("7mean", "7-plane mean", 0.66), ("7max", "7-plane max", 1.0)]
    if "videomae_base" in [f[0] for f in fams]:
        variants_vm = [("f0_tub", "F0 tubelet", 0.38), ("7mean_tub", "7-plane tubelet", 0.66), ("7mean_16f", "7-plane 16-frame", 1.0)]
    for col, (sec, title, ylab, better) in enumerate([("tb", "a  ≤48 h tB MAE with 7-plane pooling", "tB MAE (h, ↓)", "low"),
                                                      ("auc", "b  ≤48 h AUC with 7-plane pooling", "AUC (↑)", "high"),
                                                      ("age", "c  Appearance-age MAE with 7-plane pooling", "MAE (h, ↓)", "low")]):
        ax = fig.add_subplot(gs[0, col])
        x = np.arange(len(fams))
        for j in range(3):
            vals, errs = [], []
            for fi, (fam, fl, fc) in enumerate(fams):
                vs = variants_vm if fam == "videomae_base" else variants
                k = f"{fam}_{vs[j][0]}"
                d = A.get(k, {}).get(sec)
                if d is None:
                    vals.append(np.nan); errs.append(0); continue
                if sec == "tb":
                    d = d["48"]
                if sec == "auc":
                    d = d["48"]
                vals.append(d["mae"] if sec == "tb" else d["auc"] if sec == "auc" else d["mae"])
                ci = d.get("ci")
                errs.append(0 if ci is None else (ci[1] - ci[0]) / 2)
            ax.bar(x + (j - 1) * 0.26, vals, 0.26, color=[f[2] for f in fams], alpha=vs[j][2], edgecolor="white",
                   yerr=errs, error_kw={"lw": 0.8, "ecolor": MUTED, "capsize": 2}, label=vs[j][1] if fams else None)
            for xi, v in zip(x, vals):
                if np.isfinite(v):
                    ax.text(xi + (j - 1) * 0.26, v + 0.004, f"{v:.3f}" if sec != "age" else f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, color=MUTED)
        o = A["ours60k"]
        ov = o["tb"]["48"]["mae"] if sec == "tb" else o["auc"]["48"]["auc"] if sec == "auc" else o["age"]["mae"]
        ax.axhline(ov, color=C_OURS, ls="--", lw=1.2)
        ax.text(-0.45, ov, " Ours (7-plane, 8.1M, 60k; mean of 3 seeds) ", color=C_OURS, fontsize=7.0, va="bottom", ha="left", fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        if sec == "tb":
            ax.set_ylim(7.4, 9.4)
        if sec == "auc":
            ax.set_ylim(0.3, 0.75)
        ax.set_xticks(x); ax.set_xticklabels([f[1] for f in fams])
        ax.set_ylabel(ylab, fontweight="bold")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", color=GRID_C, ls="--", lw=0.7); ax.set_axisbelow(True)
        from matplotlib.patches import Patch
        if col == 0:
            ax.legend(handles=[Patch(facecolor=MUTED, alpha=0.38, label="F0 plane"), Patch(facecolor=MUTED, alpha=0.66, label="7-plane mean (VideoMAE: tubelet)"),
                               Patch(facecolor=MUTED, alpha=1.0, label="7-plane max (VideoMAE: 16-frame)")],
                      loc="upper right", frameon=True, facecolor="white", fontsize=6.8)
    # (d) Tier-1/2 QC montage
    ax = fig.add_subplot(gs[1, 0])
    qcs = sorted([f for f in os.listdir(RES15) if f.startswith("f15a_tier12_qc_s") and f.endswith(".png")])
    qc_panel = os.path.join(RES15, "f15a_qc_panel.png")
    if os.path.exists(qc_panel):
        ax.imshow(mpimg.imread(qc_panel))
    elif qcs:
        img = mpimg.imread(os.path.join(RES15, qcs[0]))
        h = img.shape[0]
        ax.imshow(img[int(0.09 * h):int(0.09 * h) + int(0.255 * h)])            # the first three embryo rows of the shard montage
    ax.axis("off")
    ax.set_title("d  Tier-1 contours on human embryos (Helfrich; + force & gate; ring prior)", loc="left", fontweight="bold", fontsize=8.2)
    # (e) fusion bars
    ax = fig.add_subplot(gs[1, 1])
    rows = [("tier12", "Tier-1/2\nfeatures"), ("tier3", "Tier-3\nfrozen"), ("tier12+tier3", "Tier-1/2\n+ Tier-3"),
            ("morpho", "Morpho-\nkinetics"), ("morpho+tier12", "Morpho-\nkinetics\n+ Tier-1/2"), ("tier12+tier3+morpho", "All")]
    rows = [(k, l) for k, l in rows if k in X and isinstance(X[k], dict) and "auc" in X[k]]
    if rows:
        x = np.arange(len(rows))
        cols = ["#0f766e", C_OURS, "#b45309", C_S1, "#1e40af", INK]
        v = [X[k]["tb"] for k, _ in rows]
        e = [[X[k]["tb"] - X[k]["tb_ci"][0] for k, _ in rows], [X[k]["tb_ci"][1] - X[k]["tb"] for k, _ in rows]]
        ax.bar(x, v, 0.62, color=cols[:len(rows)], edgecolor="white", yerr=e, error_kw={"lw": 0.9, "ecolor": MUTED, "capsize": 2})
        for xi, vv in zip(x, v):
            ax.text(xi, vv + 0.02, f"{vv:.3f}", ha="center", va="bottom", fontsize=7.0, color=INK)
        ax.axhline(8.77, color=MUTED, ls="--", lw=0.9)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in rows], fontsize=6.4)
        lo = min(X[k]["tb_ci"][0] for k, _ in rows) - 0.15
        ax.set_ylim(lo, 8.95)
        ax.set_ylabel("Strict ≤48 h tB MAE (h, ↓)", fontweight="bold")
    ax.set_title("e  Tier-1/2 biophysical features fused with Tier-3\n(zero-label, same protocol, QC-pass embryos)", loc="left", fontweight="bold", fontsize=8.6)
    ax.grid(axis="y", color=GRID_C, ls="--", lw=0.7); ax.set_axisbelow(True)
    # (f) DCA
    ax = fig.add_subplot(gs[1, 2])
    if X.get("dca"):
        ths = X["thresholds"]
        sty = {"tier12": ("#0f766e", ":", 1.6), "tier3": (C_OURS, "-", 1.6), "tier12+tier3": ("#b45309", "-", 2.2), "morpho": (C_S1, "-.", 1.6),
               "morpho+tier12": ("#1e40af", "--", 1.4), "tier12+tier3+morpho": (INK, "-", 2.0)}
        names = {"tier12": "Tier-1/2 only", "tier3": "Tier-3 only", "tier12+tier3": "Tier-1/2 + Tier-3", "morpho": "Morphokinetics",
                 "morpho+tier12": "Morphokinetics + Tier-1/2", "tier12+tier3+morpho": "All"}
        for k, nb in sty.items():
            if k in X["dca"] and k in X and isinstance(X[k], dict) and "auc" in X[k]:
                ax.plot(ths, X["dca"][k], color=nb[0], ls=nb[1], lw=nb[2], label=f"{names[k]} (AUC {X[k]['auc']:.3f})")
        ax.axhline(0.0, color="#94a3b8", lw=0.9)
        ax.set_xlim(0.30, 0.85); ax.set_ylim(-0.1, 0.5)
        ax.set_xlabel("Decision threshold probability", fontweight="bold")
        ax.set_ylabel("Clinical net benefit", fontweight="bold")
        ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=6.8)
        ax.grid(color=GRID_C, ls="--", lw=0.7); ax.set_axisbelow(True)
    ax.set_title("f  Decision curves: biophysical features\nvs. morphokinetics", loc="left", fontweight="bold", fontsize=8.6)
    p = os.path.join(OUT_DIR, "fig8_expAB.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    print("saved", p)


def make_fig7A():
    """paper A, Figure 7 (2026-12-24): the mechanics twin on the human cohort -- (a) Tier-1 contours (label-free QC montage of the
    v4 fig8d) and (b) the loop read back on the pretraining cohort: the frozen Tier-3 tokens regress the operators' per-tubelet
    measurements (Experiment A read-out; ours = the 60k three-seed ensemble, review 2026-12-28 minor 3).  Run: python -I scripts/step_f15_figs.py 7A  (RES15 needs f15a_qc_panel.png)."""
    X = R.get("expA", {})
    ro = (X.get("readout") or {})
    models = ro.get("models", {})
    fig = plt.figure(figsize=(11.0, 5.2), facecolor="white")
    gs = GridSpec(1, 2, figure=fig, wspace=0.24, left=0.03, right=0.98, top=0.84, bottom=0.14, width_ratios=[1.45, 1.0])
    fig.text(0.03, 0.955, "The mechanics twin on the human cohort, and the loop read back on its own pretraining embryos",
             fontsize=10.8, fontweight="bold", color=INK)
    # (a) Tier-1 QC montage (same montage as the v4 fig8d)
    ax = fig.add_subplot(gs[0, 0])
    qc_panel = os.path.join(RES15, "f15a_qc_panel.png")
    qcs = sorted([f for f in os.listdir(RES15) if f.startswith("f15a_tier12_qc_s") and f.endswith(".png")]) if os.path.isdir(RES15) else []
    if os.path.exists(qc_panel):
        ax.imshow(mpimg.imread(qc_panel))
    elif qcs:
        img = mpimg.imread(os.path.join(RES15, qcs[0]))
        h = img.shape[0]
        ax.imshow(img[int(0.09 * h):int(0.09 * h) + int(0.255 * h)])
    ax.axis("off")
    ax.set_title("a  Tier-1 contours on Nantes human embryos\n(Helfrich; + motion step force and outer gate; dashed: ring prior)",
                 loc="left", fontweight="bold", fontsize=8.4)
    # (b) read-back as a bubble chart: x = r with the Tier-2 flow speed, y = r with the Tier-1 contour radius, bubble area ~ parameters
    ax = fig.add_subplot(gs[0, 1])
    f16p = os.path.join(RES16, "expA_readout.json")
    F16 = json.load(open(f16p, encoding="utf-8")) if os.path.exists(f16p) else {}
    m16, ens = F16.get("models", {}), F16.get("ens60k", {})
    encs = [("ours60k", "Ours (60k-step, 3 seeds, 8.1M)", "#991b1b", 8.1, (-12, 10), "right"),
            ("videomae_base_f0_tub", "VideoMAE (86M)", "#ea580c", 86, (14, 0), "left"),
            ("dinov2_base_f0", "DINOv2 (86M)", "#1d4ed8", 86, (0, 16), "center"),
            ("vit_mae_base_f0", "ViT-MAE (86M)", "#a21caf", 86, (0, -17), "center"),
            ("f12b_reg", "pixel-MSE MAE (8.1M)", "#9aa3af", 8.1, (0, 14), "center"),
            ("timing_only", "timing covariates only", "#475569", 0, (14, 0), "left")]
    for k, lab_, c, par, off, ha in encs:
        if k == "ours60k" and ens:
            sp, rd = ens.get("speed"), ens.get("radius")                                       # 60k ensemble (OOF mean of three seeds)
        else:
            sp = m16.get(k, {}).get("speed") or models.get(k, {}).get("speed")
            rd = m16.get(k, {}).get("radius") or models.get(k, {}).get("radius")
        if not sp or not rd or "r" not in sp:
            continue
        if k == "ours60k" and ens:                                                               # the three seeds as small points
            for ks in ("f12d_phys_dyn_60k_s0_60k", "f12d_phys_dyn_60k_s1_60k", "f12d_phys_dyn_60k_s2_60k"):
                if ks in m16 and "speed" in m16[ks] and "radius" in m16[ks]:
                    ax.scatter(m16[ks]["speed"]["r"], m16[ks]["radius"]["r"], s=22, color=c, edgecolor="white", linewidth=0.8, zorder=3, alpha=0.55)
        s = 50 + 2.4 * par                                                     # bubble area grows with the parameter count
        ax.errorbar(sp["r"], rd["r"], xerr=[[sp["r"] - sp["ci"][0]], [sp["ci"][1] - sp["r"]]],
                    yerr=[[rd["r"] - rd["ci"][0]], [rd["ci"][1] - rd["r"]]], fmt="none", ecolor=MUTED, elinewidth=0.8, capsize=2, zorder=2)
        ax.scatter(sp["r"], rd["r"], s=s, color=c, edgecolor="white", linewidth=1.2, zorder=3, alpha=0.9 if par else 0.6)
        ax.annotate(lab_, (sp["r"], rd["r"]), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=7.0, color=INK, zorder=4)
    ax.set_xlabel("r, Tier-2 planar-flow speed (per tubelet)", fontsize=8.4)
    ax.set_ylabel("r, Tier-1 embryo contour radius", fontsize=8.4)
    ax.set_xlim(0.36, 0.82)
    ax.set_ylim(0.04, 0.36)
    ax.set_title(f"b  Frozen tokens read the operators' measurements back\n({F16.get('n_tubelets', ro.get('n_tubelets', 0)) or 0:,} tubelets; bubble area ∝ parameters; small dots: the three 60k seeds)",
                 loc="left", fontweight="bold", fontsize=8.4)
    ax.grid(color=GRID_C, ls="--", lw=0.7)
    ax.set_axisbelow(True)
    # size key
    for par, lab_ in ((8.1, "8.1M"), (86, "86M")):
        ax.scatter([], [], s=50 + 2.4 * par, color=MUTED, edgecolor="white", alpha=0.6, label=f"{lab_} parameters")
    ax.legend(loc="upper left", frameon=False, fontsize=6.8, labelspacing=1.4, handletextpad=1.4, scatterpoints=1)
    p = os.path.join(OUT_DIR, "fig7_tier12_human.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    which = sys.argv[1:] or ["4", "6", "7", "8"]
    if "4" in which:
        make_fig4()
    if "6" in which:
        make_fig6()
    if "7" in which:
        make_fig7()
    if "7A" in which:
        make_fig7A()
    if "8" in which:
        make_fig8()
