#!/usr/bin/env python
"""step_f17_figs.py -- paper-A figures of the full-cycle Nantes analysis (pilot A1/A2, 2026-12-31), drawn from
results/f17/pilot_f17.json (step_f17c_analysis.py):

  fig8_development_timeline.png  (a) Tier-2 planar-flow speed, (b) Tier-1 envelope radius, (c) contour
                                 irregularity against hours post-ICSI (population median, 2-h bins, IQR band;
                                 transition bands = interquartile range of the annotated phase onsets) and
                                 (d) every operator measurement by developmental phase (z-scored heatmap)
  fig9_pace_arrest.png           (a) per-stage Spearman correlation of the motion 1-6 h after an event with the
                                 time to the next event, (b) embryos that never reach the next event vs those
                                 that do, (c) stage-stratified Cox hazard ratios, (d) grouped-CV C-index
  figS8_expansion.png            blastocyst expansion rate by TE grade and against tB

Palette = the paper's validated set (step_f12g_flow_fig.py; dataviz validator: all checks pass).
Run on the login node:  ~/venvs/paper/bin/python -I scripts/step_f17_figs.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
SRC = os.path.join(PROJ, "results", "f17", "pilot_f17.json")
OUT = os.environ.get("PAPER_DIR") or os.path.join(PROJ, "paper_A")
os.makedirs(OUT, exist_ok=True)
D = json.load(open(SRC))
BLUE, ORANGE, RED, GREEN = "#1d4ed8", "#ea580c", "#991b1b", "#047857"
INK, MUTED, GRID, BAND = "#18202c", "#475569", "#e2e8f0", "#cbd5e1"
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 300, "savefig.dpi": 300, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.9, "axes.labelsize": 8.6, "axes.titlesize": 9.0,
                     "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "legend.fontsize": 7.0})
N_MIN = 30            # 2-h bins with fewer embryos are not drawn
HMAX = 150.0


def panel(ax, letter, title):
    ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", color=INK, va="bottom")
    ax.set_title(title, fontsize=8.4, color=INK, loc="left", pad=4)


def transitions(ax, ps, which, ymax_frac=0.97):
    for nm, lab in which:
        p = ps.get(nm)
        if not p or p.get("median") is None:
            continue
        ax.axvspan(p["q25"], p["q75"], color=BAND, alpha=0.45, lw=0, zorder=0)
        ax.axvline(p["median"], color=MUTED, lw=0.6, ls=":", zorder=1)
        ax.text(p["median"], ymax_frac, lab, transform=ax.get_xaxis_transform(), fontsize=6.4, color=MUTED,
                ha="center", va="top", rotation=90)


def curve(ax, c, color, lab_fmt=None, nmin=N_MIN):
    lo = np.array(c["bin_lo"]); n = np.array(c["n"])
    m = np.array(c["median"], float); q1 = np.array(c["q25"], float); q3 = np.array(c["q75"], float)
    ok = (n >= nmin) & (lo < HMAX)
    x = lo[ok] + 1.0
    ax.fill_between(x, q1[ok], q3[ok], color=color, alpha=0.16, lw=0)
    ax.plot(x, m[ok], color=color, lw=1.6)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_xlim(0, HMAX)
    return x, m[ok]


# ------------------------------------------------------------------------------------------------
def fig_timeline():
    tl = D["timeline"]; cv = tl["curves"]; ps = cv["phase_start"]; names = tl["phases"]
    # three transition bands: first cleavage, compaction, blastocyst (tB onset -> tEB onset)
    bands = [("t2", None, "t2"), ("tM", None, "tM"), ("tB", "tEB", "tB–tEB")]
    fig = plt.figure(figsize=(7.2, 6.3))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 0.78], hspace=0.42, wspace=0.42, left=0.07, right=0.985, top=0.93, bottom=0.08)
    axs = [fig.add_subplot(gs[0, k]) for k in range(3)]
    for ax in axs:
        for a, b, lab in bands:
            x0, x1 = ps[a]["q25"], (ps[b]["q75"] if b else ps[a]["q75"])
            ax.axvspan(x0, x1, color=BAND, alpha=0.45, lw=0, zorder=0)
            ax.text(0.5 * (x0 + x1), 0.985 if lab != "tB–tEB" else 0.915, lab, transform=ax.get_xaxis_transform(), fontsize=6.4, color=MUTED, ha="center", va="top")
    pm = tl["phase_median"]
    v_pn, v_cl = pm["tPNf:flow_speed"], float(np.nanmedian([pm[f"{s}:flow_speed"] for s in ("t4", "t5", "t6", "t7", "t8")]))
    r_z, r_m, r_e = pm["tPNf:g_r_eq"], pm["tM:g_r_eq"], pm["tEB:g_r_eq"]
    i_m, i_e = pm["t9+:g_irr"], pm["tEB:g_irr"]
    lead = dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=2)
    # (a) flow speed
    ax = axs[0]; curve(ax, cv["flow_speed"], BLUE)
    ax.annotate(f"×{v_cl / v_pn:.1f} at the first cleavage", xy=(ps["t2"]["median"] + 2, 1.25), xytext=(46, 2.05), fontsize=6.6, color=INK, arrowprops=lead)
    v_lo = min(pm[f"{s_}:flow_speed"] for s_ in ("t3", "t4", "t5", "t6", "t7", "t8", "t9+", "tM", "tSB", "tB", "tEB"))
    v_hi = max(pm[f"{s_}:flow_speed"] for s_ in ("t3", "t4", "t5", "t6", "t7", "t8", "t9+", "tM", "tSB", "tB", "tEB"))
    ax.set_ylabel("planar-flow speed (µm/h)"); ax.set_ylim(0.2, 2.4)
    panel(ax, "a", "Tier-2 flow speed")
    # (b) envelope radius
    ax = axs[1]; curve(ax, cv["g_r_eq"], BLUE)
    ax.set_ylabel("envelope radius $r_{eq}$ (µm)"); ax.set_ylim(39.8, 53.4)
    panel(ax, "b", "Tier-1 envelope radius")
    # (c) irregularity
    ax = axs[2]; curve(ax, cv["g_irr"], BLUE)
    ax.annotate(f"cleavage stages {i_m:.2f}", xy=(62, i_m), xytext=(36, 0.858), fontsize=6.6, color=INK, arrowprops=lead)
    ax.annotate(f"blastocyst {i_e:.2f}", xy=(ps["tEB"]["median"] + 1, i_e), xytext=(104, 0.892), fontsize=6.6, color=INK, arrowprops=lead)
    ax.set_ylabel("irregularity r$_{min}$ / r$_{mean}$"); ax.set_ylim(0.84, 0.985)
    panel(ax, "c", "Envelope roundness")
    for ax in axs:
        ax.set_xlabel("hours post-ICSI")
    # (d) heatmap by phase (tHB, n = 2, is not shown)
    names_h = [nm for nm in names if nm != "tHB"]
    ax = fig.add_subplot(gs[1, :])
    feats = [("flow_speed", "flow speed"), ("flow_radial_abs", "radial speed"), ("flow_enstrophy", "enstrophy"),
             ("g_r_eq", "envelope radius"), ("g_asym", "asymmetry"), ("g_irr", "irregularity")]
    Z = np.full((len(feats), len(names_h)), np.nan)
    for a, (f, _) in enumerate(feats):
        v = np.array([pm.get(f"{nm}:{f}") if pm.get(f"{nm}:{f}") is not None else np.nan for nm in names_h], float)
        Z[a] = (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
    cmap = LinearSegmentedColormap.from_list("bw", [RED, "#f8fafc", BLUE])
    im = ax.imshow(Z, aspect="auto", cmap=cmap, vmin=-2.2, vmax=2.2)
    ax.set_xticks(range(len(names_h))); ax.set_xticklabels([nm + "\n" + str(tl["n"][nm]) for nm in names_h], fontsize=6.4)
    ax.set_yticks(range(len(feats))); ax.set_yticklabels([lab for _, lab in feats], fontsize=7.2)
    for a in range(len(feats)):
        for b in range(len(names_h)):
            if np.isfinite(Z[a, b]):
                ax.text(b, a, f"{Z[a, b]:+.1f}", ha="center", va="center", fontsize=5.6, color=INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("phase median, z-scored across phases", fontsize=7.0); cb.ax.tick_params(labelsize=6.6)
    ax.set_xlabel("developmental phase (embryos)", fontsize=7.6)
    panel(ax, "d", "Every operator measurement by developmental phase")
    fig.savefig(os.path.join(OUT, "fig8_development_timeline.png"), bbox_inches="tight")
    plt.close(fig)
    return dict(v_pn=v_pn, v_cl=v_cl, r_z=r_z, r_m=r_m, r_e=r_e, i_m=i_m, i_e=i_e)


# ------------------------------------------------------------------------------------------------
def fig_pace():
    P = D["pace"]; per = P["per_stage"]; cox = P["cox"]; m = cox["models"]["morpho+motion"]; m0 = cox["models"]["morpho"]
    stages = ["t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9+", "tM", "tSB", "tB"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    gridspec = dict(left=0.09, right=0.98, top=0.93, bottom=0.09, wspace=0.34, hspace=0.40)
    fig.subplots_adjust(**gridspec)
    # (a) per-stage Spearman
    ax = axs[0, 0]
    xs = [k for k, s in enumerate(stages) if per.get(s, {}).get("spearman_speed_vs_interval")]
    for k in xs:
        sp = per[stages[k]]["spearman_speed_vs_interval"]
        ax.errorbar(k, sp["rho"], yerr=[[sp["rho"] - sp["ci"][0]], [sp["ci"][1] - sp["rho"]]], fmt="o", color=BLUE, ecolor=BLUE,
                    elinewidth=0.9, capsize=2.2, ms=4.2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(stages))); ax.set_xticklabels([f"{s}→" for s in stages], fontsize=6.8)
    ax.set_ylabel("Spearman ρ (95 % bootstrap CI)"); ax.set_ylim(-0.55, 0.35)
    ax.grid(axis="y", color=GRID, lw=0.6)
    panel(ax, "a", "Motion 1–6 h after an event vs the next interval")
    ax.text(0.02, 0.04, "events only; n = 39–416 per stage", transform=ax.transAxes, fontsize=6.2, color=MUTED)
    # (b) arrest vs event
    ax = axs[0, 1]
    xs = [k for k, s in enumerate(stages) if per.get(s, {}).get("arrest_vs_event_speed")]
    w = 0.36
    for k in xs:
        ar = per[stages[k]]["arrest_vs_event_speed"]
        ax.bar(k - w / 2 - 0.01, ar["event_median"], width=w, color=BLUE, lw=0)
        ax.bar(k + w / 2 + 0.01, ar["arrest_median"], width=w, color=ORANGE, lw=0)
        ax.text(k, max(ar["event_median"], ar["arrest_median"]) + 0.06, f"{ar['auc']:.2f}", ha="center", fontsize=6.2, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels([stages[k] for k in xs], fontsize=6.8)
    ax.set_ylabel("median flow speed in the window (µm/h)"); ax.set_ylim(0, 2.1)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=6, label="next event reached"), Line2D([], [], color=ORANGE, lw=6, label="never reached (≥ 24 h follow-up)")],
              frameon=False, loc="upper left", fontsize=6.4)
    ax.text(0.98, 0.96, "AUC above each pair", transform=ax.transAxes, fontsize=6.2, color=MUTED, ha="right")
    panel(ax, "b", "Never reaching the next event vs. reaching it")
    # (c) Cox hazard ratios
    ax = axs[1, 0]
    labels = [("age_z", "age at event (morphokinetic)"), ("prev_int_z", "previous interval (morphokinetic)"),
              ("flow_speed_z", "flow speed"), ("flow_radial_abs_z", "radial speed"), ("flow_enstrophy_z", "enstrophy"),
              ("g_r_eq_z", "envelope radius"), ("g_asym_z", "asymmetry"), ("g_irr_z", "irregularity"),
              ("flow_speed_slope_z", "speed trend in window"), ("flow_speed_late_early_z", "late / early speed")]
    y = np.arange(len(labels))[::-1]
    for yi, (k, lab) in zip(y, labels):
        col = INK if "morphokinetic" in lab else BLUE
        sig = m["p"][k] < 0.05
        ax.plot([m["hr_lo"][k], m["hr_hi"][k]], [yi, yi], color=col, lw=0.9)
        ax.plot(m["hr"][k], yi, "o", color=col, ms=4.2, mfc=col if sig else "white")
        ax.text(1.30, yi, f"{m['hr'][k]:.2f} [{m['hr_lo'][k]:.2f}, {m['hr_hi'][k]:.2f}]", va="center", fontsize=6.0, color=INK)
    ax.axvline(1, color=MUTED, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([lab for _, lab in labels], fontsize=6.8)
    ax.set_xlim(0.78, 1.62); ax.set_xticks([0.8, 0.9, 1.0, 1.1, 1.2])
    ax.set_xlabel("hazard ratio per SD (95 % CI)")
    ax.set_title(f"stage-stratified Cox, n = {cox['n']:,} transitions / {cox['n_embryos']} embryos", fontsize=7.0, color=MUTED, loc="left")
    panel(ax, "c", "Stage-stratified Cox: time to the next event")
    # (d) C-index folds
    ax = axs[1, 1]
    f0, f1 = m0["cindex_folds"], m["cindex_folds"]
    for a, b in zip(f0, f1):
        ax.plot([0, 1], [a, b], color=BAND, lw=0.9, zorder=1)
        ax.plot(0, a, "o", color=INK, ms=3.6); ax.plot(1, b, "o", color=BLUE, ms=3.6)
    ax.plot(0, np.mean(f0), "o", color=INK, ms=7, mfc="white", mew=1.4, zorder=3); ax.plot(1, np.mean(f1), "o", color=BLUE, ms=7, mfc="white", mew=1.4, zorder=3)
    ax.text(0, np.mean(f0) - 0.045, f"{np.mean(f0):.3f}", ha="center", fontsize=7.2, color=INK)
    ax.text(1, np.mean(f1) + 0.03, f"{np.mean(f1):.3f}", ha="center", fontsize=7.2, color=BLUE)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.text(1.42, 0.5, "chance", fontsize=6.2, color=MUTED, va="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["morphokinetics\nonly", "+ motion\n(8 features)"], fontsize=6.8)
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(0.42, 0.60)
    ax.set_ylabel("C-index (embryo-grouped 5-fold CV)")
    ax.set_title(f"LRT χ² = {cox['lrt']['chi2']:.1f}, df = {cox['lrt']['df']}, p = {cox['lrt']['p']:.2f}", fontsize=7.0, color=MUTED, loc="left")
    panel(ax, "d", "Forecast skill (small dots: folds)")
    fig.savefig(os.path.join(OUT, "fig9_pace_arrest.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------
def fig_expansion():
    E = D["expansion"]; rows = E["rows"]; S = E["summary"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.17, wspace=0.32)
    ax = axs[0]
    grades = [g for g in "ABC" if g in S["by_TE"]]
    rng = np.random.default_rng(0)
    for k, g in enumerate(grades):
        v = np.array([r["slope"] for r in rows if r["TE"] == g])
        ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=BLUE, alpha=0.55, lw=0)
        ax.plot([k - 0.28, k + 0.28], [np.median(v)] * 2, color=INK, lw=1.4)
        ax.text(k + 0.30, np.median(v), f"{np.median(v):.2f}", fontsize=6.8, color=INK, va="center")
    ax.set_xticks(range(len(grades))); ax.set_xticklabels([f"TE {g}\n(n = {S['by_TE'][g]['n']})" for g in grades], fontsize=7.0)
    ax.set_ylabel("expansion rate (µm/h), tB → tEB"); ax.set_ylim(0, None)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title(f"Kruskal–Wallis p = {S['by_TE'].get('kruskal_p', float('nan')):.2f}", fontsize=7.0, color=MUTED, loc="left")
    panel(ax, "a", "Blastocyst expansion by TE grade")
    ax = axs[1]
    tb = np.array([r["tB"] for r in rows]); sl = np.array([r["slope"] for r in rows])
    ax.scatter(tb, sl, s=9, color=BLUE, alpha=0.55, lw=0)
    b = np.polyfit(tb, sl, 1); xs = np.linspace(tb.min(), tb.max(), 10)
    ax.plot(xs, np.polyval(b, xs), color=INK, lw=0.9, ls="--")
    c = S["corr_with_tB"]
    ax.set_xlabel("tB (hours post-ICSI)"); ax.set_ylabel("expansion rate (µm/h)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title(f"Spearman ρ = {c['rho']:+.2f}, p = {c['p']:.2f}, n = {c['n']}", fontsize=7.0, color=MUTED, loc="left")
    panel(ax, "b", "Expansion rate against the time of blastocyst formation")
    fig.savefig(os.path.join(OUT, "figS8_expansion.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    nums = fig_timeline(); fig_pace(); fig_expansion()
    print("[f17-figs]", json.dumps({k: round(v, 3) for k, v in nums.items()}))
    for fn in ("fig8_development_timeline.png", "fig9_pace_arrest.png", "figS8_expansion.png"):
        p = os.path.join(OUT, fn); print("  ", p, os.path.getsize(p) // 1024, "kB")
    print("F17-FIGS-DONE")
