#!/usr/bin/env python
"""step_f11e_compare.py -- the Stokes flow inversion (step-F11) on the membranes of a later membrane
step (F1e or F1f) against the same inversion on the F1d membranes: the movies in which the later
step's term acted (work/f11<e|f>/*.npz vs work/f11/*.npz), and the whole population with those
movies replaced.

  A  per movie: the forward/backward consistency (the decisive control of step-F11) with the F1d
     membrane (x) against the new membrane (y); threshold 0.3 = motion detected
  B  per movie: membrane rms speed in the first hour
  C  speed over time, median over the re-inverted movies, both membranes
  D  the population: how many movies detect motion under each membrane

Run (CPU):  python -I scripts/step_f11e_compare.py --step f1f     -> results/step_f11<e|f>_compare.png
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.path.expanduser("~/projects/4dcell")
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("f1a", os.path.join(HERE, "step_f1d_oocytor_analysis.py"))
f1a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f1a)
RES = os.path.join(PROJ, "results")
DET = 0.3                                      # consistency above this = motion detected (step-F11)
SURF, INK, INK2, MUTED, GRID, AXIS = f1a.SURF, f1a.INK, f1a.INK2, f1a.MUTED, f1a.GRID, f1a.AXIS
C_F1D, C_NEW, GREY = f1a.C_TEMP, "#2a78d6", f1a.GREY
TB = np.arange(0.25, 12.01, 0.5)               # h: speed–time grid (bin centres)


def curve(t_h, speed):
    """median speed in the TB bins -> array aligned with TB (nan where no data)"""
    out = np.full(len(TB), np.nan)
    for i, t in enumerate(TB):
        m = (t_h >= t - 0.25) & (t_h < t + 0.25)
        if m.sum() >= 5:
            out[i] = np.median(speed[m])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="f1e", choices=("f1e", "f1f"), help="whose membranes replace F1d's")
    args = ap.parse_args()
    S = args.step.upper()                      # "F1e" / "F1f"
    NEWD = os.path.join(PROJ, "work", "f11" + S[-1].lower())
    MEMD = os.path.join(PROJ, "work", S.lower())
    f1a.style()
    rows, curves = [], {"f1d": [], "new": []}
    det_all = {"f1d": [0, 0], "new": [0, 0]}   # [detected, total] over the population
    for f in sorted(glob.glob(os.path.join(PROJ, "work", "f11", "movo_*.npz"))):
        mid = int(os.path.basename(f)[5:-4])
        a = np.load(f)
        fe = os.path.join(NEWD, f"movo_{mid}.npz")
        z_e = np.load(fe) if os.path.exists(fe) else None
        b = z_e if z_e is not None else a
        ca = float(np.median(a["cons"])) if a["cons"].size else np.nan
        cb = float(np.median(b["cons"])) if b["cons"].size else np.nan
        det_all["f1d"][0] += int(ca > DET)
        det_all["f1d"][1] += 1
        det_all["new"][0] += int(cb > DET)
        det_all["new"][1] += 1
        if z_e is None:
            continue
        zm = np.load(os.path.join(MEMD, f"movo_{mid}.npz"))
        if "latch" in zm.files:                                   # F1e: the latch
            acted = float(np.mean(np.asarray(zm["latch"]) > 0))
        else:                                                     # F1f: frames with a flagged ray
            key = "l" + f"{float(zm['lam_l'][0]):g}"
            acted = float(np.mean((zm[key + "_w_in"] > 0) | (zm[key + "_w_out"] > 0)))
        rec = dict(movie=mid, cons_f1d=ca, cons_new=cb, tc_f1d=float(np.median(a["tc"])) if a["tc"].size else np.nan,
                   tc_new=float(np.median(b["tc"])) if b["tc"].size else np.nan,
                   sp1_f1d=float(np.nanmean(a["speed"][:20])), sp1_new=float(np.nanmean(b["speed"][:20])),
                   sp_f1d=float(np.nanmedian(a["speed"])), sp_new=float(np.nanmedian(b["speed"])), acted=acted)
        rows.append(rec)
        curves["f1d"].append(curve(a["t_h"], a["speed"]))
        curves["new"].append(curve(b["t_h"], b["speed"]))
    d = pd.DataFrame(rows)
    tag = S.lower()
    d.to_csv(os.path.join(RES, f"f11{tag}_summary_movies.csv"), index=False)
    n = len(d)
    det_a, det_b = int((d.cons_f1d > DET).sum()), int((d.cons_new > DET).sum())
    print(f"[f11{tag}] {n} movies re-inverted on the {S} membranes: motion detected (consistency > {DET}) "
          f"{det_a} -> {det_b} of {n}; population {det_all['f1d'][0]}/{det_all['f1d'][1]} -> {det_all['new'][0]}/"
          f"{det_all['new'][1]}")
    print(f"[f11{tag}] these movies: median consistency {d.cons_f1d.median():+.3f} -> {d.cons_new.median():+.3f}; first-hour "
          f"speed {d.sp1_f1d.median():.3f} -> {d.sp1_new.median():.3f} um/min (median of the per-movie ratio "
          f"{(d.sp1_new / d.sp1_f1d).median():.2f}); temporal coherence {d.tc_f1d.median():+.2f} -> {d.tc_new.median():+.2f}")
    better = int(((d.cons_new - d.cons_f1d) > 0.05).sum())
    worse = int(((d.cons_f1d - d.cons_new) > 0.05).sum())
    print(f"[f11{tag}] consistency better / worse by > 0.05: {better} / {worse}")

    fig = plt.figure(figsize=(17, 7.6))
    gs = fig.add_gridspec(1, 3, left=0.055, right=0.985, top=0.80, bottom=0.11, wspace=0.28, width_ratios=(1, 1, 0.9))
    fig.text(0.055, 0.975, f"step-F11 on the {S} membranes  the same flow inversion, bounded by the membrane that knows "
             "where the oolemma is", fontsize=13, color=INK, va="top")
    fig.text(0.055, 0.935, f"{n} movies in which the {S} term acted (the contour moved); everywhere else {S} is F1d  ·  "
             f"forward/backward consistency > {DET} = motion detected", fontsize=9, color=INK2, va="top")
    a = fig.add_subplot(gs[0, 0])
    lo, hi = min(-0.4, float(d[["cons_f1d", "cons_new"]].min().min())), float(d[["cons_f1d", "cons_new"]].max().max()) + 0.05
    a.plot([lo, hi], [lo, hi], color=AXIS, lw=0.9)
    a.axvline(DET, color=MUTED, lw=0.8)
    a.axhline(DET, color=MUTED, lw=0.8)
    a.scatter(d.cons_f1d, d.cons_new, s=18, facecolors=C_NEW, edgecolors="none", alpha=0.8)
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_xlabel("consistency with the F1d membrane")
    a.set_ylabel(f"consistency with the {S} membrane")
    a.set_title(f"A  The decisive control, per movie:  {det_a} → {det_b} of {n} detect motion", loc="left", pad=10)
    a.text(0.03, 0.96, f"better / worse by > 0.05:  {better} / {worse}", transform=a.transAxes, va="top", fontsize=8,
           color=INK2)
    a.grid(axis="both")
    b = fig.add_subplot(gs[0, 1])
    hi = float(max(d.sp1_f1d.max(), d.sp1_new.max())) * 1.05
    b.plot([0, hi], [0, hi], color=AXIS, lw=0.9)
    b.scatter(d.sp1_f1d, d.sp1_new, s=18, facecolors=C_NEW, edgecolors="none", alpha=0.8)
    b.set_xlim(0, hi)
    b.set_ylim(0, hi)
    b.set_xlabel("rms speed in the first hour, F1d membrane (µm/min)")
    b.set_ylabel(f"rms speed in the first hour, {S} membrane (µm/min)")
    b.set_title("B  The speed read with each membrane", loc="left", pad=10)
    b.text(0.03, 0.96, f"median ratio {S} / F1d: {(d.sp1_new / d.sp1_f1d).median():.2f}", transform=b.transAxes,
           va="top", fontsize=8, color=INK2)
    b.grid(axis="both")
    c = fig.add_subplot(gs[0, 2])
    for k, col, lab in (("f1d", C_F1D, "F1d membrane"), ("new", C_NEW, f"{S} membrane")):
        M = np.stack(curves[k])
        ok = np.sum(np.isfinite(M), 0) >= max(3, int(0.05 * n))
        c.plot(TB[ok], np.nanmedian(M[:, ok], 0), color=col, lw=2.0, label=lab)
        c.fill_between(TB[ok], np.nanpercentile(M[:, ok], 25, 0), np.nanpercentile(M[:, ok], 75, 0), color=col,
                       alpha=0.12, lw=0)
    c.set_xlabel("time in culture (h)")
    c.set_ylabel("membrane rms speed (µm/min)")
    c.set_title("C  Speed over time, median (IQR band) over these movies", loc="left", pad=10)
    c.legend(fontsize=8, loc="upper right")
    c.grid(axis="y")
    c.text(0.03, 0.05, f"D  Population of {det_all['new'][1]} movies with motion detected:\n"
            f"     F1d membranes {det_all['f1d'][0]}   →   {S} membranes {det_all['new'][0]}",
            transform=c.transAxes, fontsize=8.2, color=INK, va="bottom")
    out = os.path.join(RES, f"step_f11{tag}_compare.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    json.dump(dict(n=n, det_f1d=det_a, det_new=det_b, pop_total=det_all["new"][1],
                   pop_det_f1d=det_all["f1d"][0], pop_det_new=det_all["new"][0],
                   cons_med_f1d=float(d.cons_f1d.median()), cons_med_new=float(d.cons_new.median()),
                   sp1_med_f1d=float(d.sp1_f1d.median()), sp1_med_new=float(d.sp1_new.median()),
                   ratio_med=float((d.sp1_new / d.sp1_f1d).median()), better=better, worse=worse),
              open(os.path.join(NEWD, "compare.json"), "w"), indent=1)
    print(f"[f11{tag}] wrote", out)


if __name__ == "__main__":
    main()
