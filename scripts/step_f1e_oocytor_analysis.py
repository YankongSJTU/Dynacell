#!/usr/bin/env python
"""step_f1e_oocytor_analysis.py -- aggregate + figure for step-F1e (F1d's 4-D membrane + the motion
term that tells the oolemma from the zona).

Reads work/f1e/dev/*.npz (the lambda_R grid on the movies with train-split masks), work/f1e/*.npz
(final) and the F1d outputs they are compared with (work/f1d/*.npz).  Writes
results/step_f1e_oocytor_movies.png and results/f1e_summary_{movies,gt}.csv.

  A  lambda_R grid: mean IoU on the train-split masks  |  A' the label-free contour-vs-ring
     disagreement (share of frames with |r_contour - r_ring| > 2 um; movies with a run > 1 h)
  B  IoU against the manual oolemma, F1d vs F1e: train movies and held-out movies
  C  all movies, label-free: the share of frames on which the contour disagrees with its ring
  D  transients of the radius trace (dip >= 0.3 um): when they happen, F1d vs F1e -- the early
     cluster (3-5.5 h) is where the zona excursions were, the polar-body window (7.5-10 h) is real
  E  the movies whose F1d contour left the membrane: F1d (aqua) vs F1e (blue)
  F  radius traces of one of them
  G  temporal noise, F1d vs F1e (paired; printed and written to the summary table)

Run (CPU):  python -I scripts/step_f1e_oocytor_analysis.py
"""
import glob
import importlib.util
import math
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f1a = _load("step_f1d_oocytor_analysis")        # series, jitter, pbe, draw_contour, style, colours
f1d = f1a.f1d
WORKE = os.path.join(f1d.PROJ, "work", "f1e")
RES = os.path.join(f1d.PROJ, "results")
MOV, SEG = f1a.MOV, f1a.SEG
FAIL_IOU, PBE_MIN, GAP_RING = f1a.FAIL_IOU, f1a.PBE_MIN, f1a.GAP_RING
RUN_FR = int(round(60 / f1d.DT_MIN))            # frames: a disagreement with the ring longer than one hour

SURF, INK, INK2, MUTED, GRID, AXIS, BAND = f1a.SURF, f1a.INK, f1a.INK2, f1a.MUTED, f1a.GRID, f1a.AXIS, f1a.BAND
C_F1D, C_F1E, C_RING = f1a.C_TEMP, "#2a78d6", f1a.C_CIRC        # F1d keeps its aqua of the F1d figure
C_OFF = "#eb6834"
METHODS = [("f1d", "F1d: 4-D contour (edge + time)", C_F1D, "s"),
           ("f1e", "F1e: + motion term (which ring)", C_F1E, "D")]
# the movies whose F1d contour left the membrane (f1d_dip_qc.py) and the frames that show it
EXC = [(287, [2.5, 3.4, 4.25, 5.2, 9.0, 17.5]), (236, [3.0, 3.45, 3.75, 4.25, 6.0, 9.0]),
       (389, [8.45, 8.75, 9.05, 9.2, 9.65, 10.3])]


def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def train_mask(z):
    return np.asarray(z["gt_split"]).astype("U8") == "exp2"


def chosen():
    """lambda_T of F1d; lambda_R of the FINAL F1e fits = the weight they were produced with (which
    may differ from the pre-registered choice in chosen.txt when --all ran with --lam-r)"""
    p = os.path.join(f1d.WORK, "chosen.txt")
    lam_t = float(open(p).read().split()[0]) if os.path.exists(p) else 0.0
    finals = sorted(glob.glob(os.path.join(WORKE, "movo_*.npz")))
    if finals:
        lam_r = float(np.load(finals[0])["lam_r"][0])
    else:
        p = os.path.join(WORKE, "chosen.txt")
        lam_r = float(open(p).read().split()[0]) if os.path.exists(p) else float("nan")
    return lam_t, lam_r


def lam_table(lam_t):
    """one row per (lambda_R, movie) of the dev phase: IoU on the train-split masks, the share of
    frames on which the contour disagrees with its ring, the longest such run"""
    out = []
    for f in sorted(glob.glob(os.path.join(WORKE, "dev", "movo_*.npz"))):
        z = np.load(f)
        mid = int(z["mid"])
        b = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
        tr = train_mask(z)
        ring = np.asarray(b["track"][:, 2], np.float32) * float(z["px_um"])
        for si, lam in enumerate(z["lam_r"]):
            g = np.abs(f1a.series(z, f"r{lam:g}")["r_um"] - ring) > GAP_RING
            out.append(dict(lam=float(lam), movie=mid, iou=float(np.nanmean(z["gt_iou"][si][tr])) if tr.any() else np.nan,
                            gap=float(g.mean()), run=longest_run(g), iou_all=float(np.nanmean(z["gt_iou"][si]))
                            if len(z["gt_frame"]) else np.nan, latch=float(np.mean(z["latch"] > 0))))
    g0 = np.abs(f1a.series(b, f"t{lam_t:g}")["r_um"] - ring) > GAP_RING       # F1d, for the same movies
    out.append(dict(lam=-1.0, movie=mid, iou=np.nan, gap=float(g0.mean()), run=longest_run(g0), iou_all=np.nan,
                    latch=float(np.mean(z["latch"] > 0))))
    return pd.DataFrame(out)


def load(lam_t, lam_r):
    """per-movie statistics of the final F1e fits and of the F1d fits they are compared with, and
    the IoU of both against every manual mask"""
    rows, gt = [], []
    keyd, keye = f"t{lam_t:g}", f"r{lam_r:g}"
    for f in sorted(glob.glob(os.path.join(WORKE, "movo_*.npz"))):
        z = np.load(f)
        mid = int(z["mid"])
        b = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
        S = {"f1d": f1a.series(b, keyd), "f1e": f1a.series(z, keye), "ring": f1a.series(z, "track")}
        rec = dict(movie=mid, T=int(z["T"]), hours=float(z["t_h"][-1]), gt_n=len(z["gt_frame"]),
                   lam_r=float(z["lam_r"][0]), motion=float(np.median(z[keye + "_motion"])),
                   latch=float(np.mean(z["latch"] > 0)))
        for k, s in S.items():
            rec[f"r_{k}"] = float(np.median(s["r_um"])) if "r_um" in s else np.nan
            rec[f"jit1_{k}"] = f1a.jitter(s["r_um"])
            rec[f"jitc_{k}"] = f1a.jitter(np.hypot(s["cx_um"], s["cy_um"]))
        for k in ("f1d", "f1e"):
            g = np.abs(S[k]["r_um"] - S["ring"]["r_um"]) > GAP_RING
            rec[f"gap_{k}"] = float(g.mean())
            rec[f"run_{k}"] = longest_run(g)
            pb = f1a.pbe(S[k]["r_um"], z["t_h"])
            rec[f"dip_t_{k}"], rec[f"dip_{k}"] = pb["dip_t"], pb["dip"]
            rec[f"deform_{k}"] = float(np.median(S[k]["deform"]))
        rows.append(rec)
        if len(z["gt_frame"]):
            li_d = sorted(float(k[1:].split("_")[0]) for k in b.files
                          if k.startswith("t") and k.endswith("_lr0")).index(lam_t)
            li_e = list(np.asarray(z["lam_r"], float)).index(lam_r)
            for i in range(len(z["gt_frame"])):
                gt.append(dict(movie=mid, split=str(z["gt_split"][i]), frame=int(z["gt_frame"][i]),
                               r_manual=float(z["gt_r_um"][i]), iou_f1d=float(b["gt_iou_t"][li_d, i]),
                               iou_f1e=float(z["gt_iou"][li_e, i])))
    return pd.DataFrame(rows), pd.DataFrame(gt)


def dot_iou(ax, gt, groups, title):
    for gi, (gname, gmask) in enumerate(groups):
        for mi, (key, lab, c, mk) in enumerate(METHODS):
            v = gt.loc[gmask, f"iou_{key}"].dropna().to_numpy()
            if not len(v):
                continue
            x = gi + (mi - 0.5) * 0.26
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([x, x], [q1, q3], color=c, lw=1.2, alpha=0.6, solid_capstyle="round", zorder=2)
            ax.plot(x, med, marker=mk, ms=8, mfc=c, mec=SURF, mew=1.2, ls="none", zorder=3)
            ax.annotate(f"{med:.3f}", (x, q3), xytext=(0, 5), textcoords="offset points", ha="center",
                        fontsize=7.5, color=INK2)
            fr = float((v < FAIL_IOU).mean() * 100)
            ax.annotate(f"fail {fr:.2f} %", (x, 0.0), xytext=(0, 4 + 11 * mi), textcoords="offset points",
                        ha="center", fontsize=6.8, color=INK2)
    ax.set_xticks(range(len(groups)), [g for g, _ in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("IoU with the manual oolemma")
    ax.set_title(title, loc="left", pad=10)
    ax.grid(axis="y")
    handles = [Line2D([], [], marker=mk, ms=8, mfc=c, mec=SURF, mew=1.1, ls="none", label=lab)
               for _, lab, c, mk in METHODS]
    ax.legend(handles=handles, loc="center left", fontsize=8, handletextpad=0.3)


def excursion_panel(ax, mid, hours, lam_t, lam_r):
    z = np.load(os.path.join(WORKE, f"movo_{mid}.npz"))
    b = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
    H, W = (int(v) for v in z["hw"])
    frames = f1d.read_movie(os.path.join(MOV, f"movo_{mid}.tif"))
    pd_ = {k: np.asarray(b[f"t{lam_t:g}_{k}"]) for k in ("cx", "cy", "lr0", "a", "b")}
    pe = {k: np.asarray(z[f"r{lam_r:g}_{k}"]) for k in ("cx", "cy", "lr0", "a", "b")}
    rd = f1a.series(b, f"t{lam_t:g}")["r_um"]
    re_ = f1a.series(z, f"r{lam_r:g}")["r_um"]
    ring = np.asarray(z["track"], np.float64)
    for a, h in zip(ax, hours):
        t = min(int(round(h * 60 / f1d.DT_MIN)), len(frames) - 1)
        fr = frames[t]
        a.imshow(fr, cmap="gray", vmin=np.percentile(fr, 0.5), vmax=np.percentile(fr, 99.5))
        f1a.draw_contour(a, f1d.contour_masks({k: v[t:t + 1] for k, v in pd_.items()}, [0], H, W)[0], C_F1D, 1.2)
        f1a.draw_contour(a, f1d.contour_masks({k: v[t:t + 1] for k, v in pe.items()}, [0], H, W)[0], C_F1E, 1.2)
        a.add_patch(plt.Circle((ring[t, 1], ring[t, 0]), ring[t, 2], fill=False, color=C_RING, lw=0.8))
        a.set_axis_off()
        a.set_title(f"{z['t_h'][t]:.2f} h    r  F1d {rd[t]:.1f}   F1e {re_[t]:.1f}   ring {ring[t, 2] * f1d.PX_WORK:.1f} µm",
                    loc="left", fontsize=7.2, color=INK2)
    return z, b, rd, re_, ring


def fig(lam, movies, gt, lam_t, lam_r):
    f1a.style()
    fig_ = plt.figure(figsize=(17, 17.2))
    gs = fig_.add_gridspec(5, 6, hspace=0.50, wspace=0.60, height_ratios=[1, 1, 1, 1, 1],
                           left=0.055, right=0.985, top=0.905, bottom=0.04)
    fig_.text(0.055, 0.988, "step-F1e  which ring is the oolemma?  F1d's 4-D membrane + a motion term, zero-shot on the "
             "Oocytor maturation movies", ha="left", va="top", fontsize=13, color=INK)
    fig_.text(0.055, 0.968, f"F1e = F1d + $\\lambda_R$ · band contrast of the cytoplasm's motion variance about the "
             f"equivalent circle  ·  $\\lambda_R$ = {lam_r:g} (chosen on the train movies), $\\lambda_T$ = {lam_t:g}  ·  "
             f"{len(movies)} movies with an F1e fit  ·  {int(len(gt)):,} manual masks", ha="left", va="top",
             fontsize=9, color=INK2)

    # A / A': the lambda_R grid
    dev = lam[lam.lam >= 0].groupby("lam").agg(iou=("iou", "mean"), gap=("gap", "mean"),
                                             run=("run", lambda v: int((v > RUN_FR).sum())), latch=("latch", "mean"))
    a1 = fig_.add_subplot(gs[0, 0:2])
    x = np.array([max(v, 0.3) for v in dev.index])
    a1.plot(x, dev.iou, marker="o", ms=7, mfc=C_F1E, mec=SURF, color=C_F1E, lw=1.6)
    for xi, yi, li in zip(x, dev.iou, dev.index):
        a1.annotate("F1d" if li == 0 else f"{li:g}", (xi, yi), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK2)
        if li == lam_r:
            a1.plot(xi, yi, marker="D", ms=12, mfc="none", mec=INK, mew=1.2, ls="none")
    a1.set_xscale("log")
    a1.set_xticks([0.3, 1, 3, 10, 30, 100], ["0", "1", "3", "10", "30", "100"])
    a1.set_xlim(0.25, 200)
    lo, hi = float(dev.iou.min()), float(dev.iou.max())
    a1.set_ylim(lo - 0.0015, hi + 0.004)
    a1.set_xlabel("weight of the motion term  $\\lambda_R$   (0 = F1d)")
    a1.set_ylabel("mean IoU, train-split masks")
    a1.set_title("A  The weight: accuracy where there are masks", loc="left", pad=10)
    a1.grid(axis="y")
    a2 = fig_.add_subplot(gs[0, 2])
    a2.plot(x, dev.gap * 100, marker="o", ms=7, mfc=C_F1E, mec=SURF, color=C_F1E, lw=1.6)
    for xi, yi, nrun, lt in zip(x, dev.gap * 100, dev.run, dev.latch):
        a2.annotate(f"{yi:.1f} %\n{nrun} movies\n{lt * 100:.0f} % latched", (xi, yi), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=7.2, color=INK2)
    if lam_r in dev.index:
        a2.plot(max(lam_r, 0.3), float(dev.loc[lam_r, "gap"]) * 100, marker="D", ms=12, mfc="none", mec=INK, mew=1.2,
                ls="none")
    a2.set_xscale("log")
    a2.set_xticks([0.3, 1, 3, 10, 30, 100], ["0", "1", "3", "10", "30", "100"])
    a2.set_xlim(0.25, 200)
    a2.margins(y=0.35)
    a2.set_xlabel("$\\lambda_R$")
    a2.set_ylabel("frames off the ring (%)")
    a2.set_title("A'  Where there are none: contour vs ring", loc="left", pad=10)
    a2.grid(axis="y")

    # B: IoU by group
    held = sorted(set(gt.movie) - set(gt[gt.split == "exp2"].movie)) if len(gt) else []
    groups = [("train movies\n(masks used to choose $\\lambda_R$)", gt.split == "exp2"),
              (f"held-out movies\n(n = {len(held)})", gt.movie.isin(held))]
    a3 = fig_.add_subplot(gs[0, 3:6])
    dot_iou(a3, gt, groups, "B  Against the manual oolemma, frame by frame")
    if len(gt):
        nfr = [int(g.sum()) for _, g in groups]
        a3.text(0.5, 0.055, f"{nfr[0]:,} masked frames on {gt[gt.split == 'exp2'].movie.nunique()} train movies   ·   "
                f"{nfr[1]:,} masked frames on {len(held)} held-out movies   ·   fail = IoU < {FAIL_IOU}",
                transform=a3.transAxes, ha="center", fontsize=7.8, color=MUTED)
        for key, lab, _, _ in METHODS:
            fr = [float((gt.loc[g, f"iou_{key}"] < FAIL_IOU).mean() * 100) for _, g in groups]
            md = [float(gt.loc[g, f"iou_{key}"].median()) for _, g in groups]
            print(f"[gt] {lab:36s} median IoU train {md[0]:.4f} / held-out {md[1]:.4f};  fail rate train "
                  f"{fr[0]:.2f}% / held-out {fr[1]:.2f}%")
        d = gt.pivot_table(index=["movie", "frame"], values=["iou_f1d", "iou_f1e"]).dropna()
        for gname, gmask in (("train", gt.split == "exp2"), ("held-out", gt.movie.isin(held))):
            sub = gt[gmask]
            dd = (sub.iou_f1e - sub.iou_f1d)
            print(f"[gt] F1e - F1d IoU, {gname}: mean {dd.mean():+.4f} (sd {dd.std():.4f}, n = {len(dd)}); "
                  f"frames worse by > 0.02: {int((dd < -0.02).sum())}, better by > 0.02: {int((dd > 0.02).sum())}")

    # C: label-free disagreement with the ring, paired
    a4 = fig_.add_subplot(gs[1, 0:2])
    a4.plot([0, 100], [0, 100], color=AXIS, lw=0.9)
    a4.scatter(movies.gap_f1d * 100, movies.gap_f1e * 100, s=16, facecolors=C_F1E, edgecolors="none", alpha=0.75)
    hi_ = max(float(movies.gap_f1d.max()), float(movies.gap_f1e.max())) * 100 * 1.08 + 1
    a4.set_xlim(0, hi_)
    a4.set_ylim(0, hi_)
    a4.set_xlabel("F1d: frames with |r_contour − r_ring| > 2 µm (%)")
    a4.set_ylabel("F1e: the same (%)")
    n1 = int((movies.run_f1d > RUN_FR).sum())
    n2 = int((movies.run_f1e > RUN_FR).sum())
    a4.set_title(f"C  Label-free, {len(movies)} movies: disagreement with the matched-filter ring", loc="left", pad=10)
    a4.text(0.98, 0.05, f"median {movies.gap_f1d.median() * 100:.1f} % → {movies.gap_f1e.median() * 100:.1f} % of the frames\n"
            f"movies with a disagreement > 1 h: {n1} → {n2}\n"
            f"movies better / worse by > 2 %: {int(((movies.gap_f1d - movies.gap_f1e) > 0.02).sum())} / "
            f"{int(((movies.gap_f1e - movies.gap_f1d) > 0.02).sum())}\n"
            f"latched: {int((movies.latch > 0).sum())} movies, {movies.latch.mean() * 100:.1f} % of all frames",
            transform=a4.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
    a4.grid(axis="both")
    print(f"[ring] frames with |r - r_ring| > {GAP_RING} um: median over movies {movies.gap_f1d.median() * 100:.1f} % "
          f"(F1d) -> {movies.gap_f1e.median() * 100:.1f} % (F1e); movies with a run > 1 h: {n1} -> {n2}; "
          f"mean gap {movies.gap_f1d.mean() * 100:.1f} -> {movies.gap_f1e.mean() * 100:.1f} %")
    print(f"[jit] radius jitter: {np.median(movies.jit1_f1d):.0f} -> {np.median(movies.jit1_f1e):.0f} nm/frame; "
          f"centre: {np.median(movies.jitc_f1d):.0f} -> {np.median(movies.jitc_f1e):.0f} nm/frame; deformation "
          f"{np.median(movies.deform_f1d):.3f} -> {np.median(movies.deform_f1e):.3f}")

    # D: when the transients happen
    a5 = fig_.add_subplot(gs[1, 2:4])
    bins = np.arange(0, 20.5, 1.0)
    for key, (k, lab, c, mk) in zip(("f1d", "f1e"), METHODS):
        v = movies.loc[movies[f"dip_{key}"] >= PBE_MIN, f"dip_t_{key}"].dropna()
        a5.hist(v, bins=bins, histtype="step", color=c, lw=2.0,
                label=f"{lab.split(':')[0]}  (dip ≥ {PBE_MIN} µm in {len(v)} movies)")
    a5.axvspan(7.5, 10.0, color=BAND, lw=0)
    a5.set_xlabel("time of the largest transient dip of the radius (h)")
    a5.set_ylabel("movies")
    a5.set_title("D  Transients of the radius trace: early cluster vs polar-body window", loc="left", pad=10)
    a5.grid(axis="y")
    a5.legend(fontsize=7.6, loc="upper left")
    txt = []
    for key, (k, lab, c, mk) in zip(("f1d", "f1e"), METHODS):
        det = movies[movies[f"dip_{key}"] >= PBE_MIN]
        t = det[f"dip_t_{key}"].dropna()
        txt.append(f"{lab.split(':')[0]}: {len(t)} movies, median {t.median():.1f} h (IQR {t.quantile(.25):.1f}-{t.quantile(.75):.1f}); "
                   f"before 5.5 h {int((t < 5.5).sum())}, 3-5.5 h {int(t.between(3, 5.5).sum())}, 7.5-10 h {int(t.between(7.5, 10).sum())}")
    a5.text(0.98, 0.72, "\n".join(txt), transform=a5.transAxes, ha="right", va="top", fontsize=7.6, color=INK2)
    for t_ in txt:
        print("[pbe]", t_)

    # F: a radius trace
    a6 = fig_.add_subplot(gs[1, 4:6])
    mid = EXC[0][0]
    zp = np.load(os.path.join(WORKE, f"movo_{mid}.npz"))
    bp = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
    a6.plot(zp["t_h"], f1a.series(zp, "track")["r_um"], color=C_RING, lw=0.9, alpha=0.9, label="matched-filter ring")
    a6.plot(zp["t_h"], f1a.series(bp, f"t{lam_t:g}")["r_um"], color=C_F1D, lw=2.2, label=METHODS[0][1])
    a6.plot(zp["t_h"], f1a.series(zp, f"r{lam_r:g}")["r_um"], color=C_F1E, lw=2.2, label=METHODS[1][1])
    a6.set_xlabel("time in culture (h)")
    a6.set_ylabel("oolemma equivalent radius (µm)")
    a6.set_title(f"F  movo_{mid}: radius over time", loc="left", pad=10)
    a6.grid(axis="y")
    a6.legend(fontsize=7.4, loc="lower left")

    # E: the movies whose F1d contour left the membrane
    for r, (mid, hours) in enumerate(EXC):
        ax = [fig_.add_subplot(gs[2 + r, j]) for j in range(6)]
        try:
            excursion_panel(ax, mid, hours, lam_t, lam_r)
        except Exception as e:                           # a movie without an F1e fit (partial run)
            for a in ax:
                a.set_axis_off()
            ax[0].set_title(f"movo_{mid}: {e!r}", loc="left", fontsize=8, color=INK2)
    fig_.text(0.055, 0.548, "E   The movies whose F1d contour left the oolemma (f1d_dip_qc):   F1d contour (aqua)    "
              "F1e contour (blue)    matched-filter ring (grey)", fontsize=10, color=INK, va="bottom")
    out = os.path.join(RES, "step_f1e_oocytor_movies.png")
    os.makedirs(RES, exist_ok=True)
    fig_.savefig(out, bbox_inches="tight")
    plt.close(fig_)
    return out


def fig_dev(lam, lam_r_show=30.0):
    """the dev phase on its own (no final fits): what the motion term did, movie by movie"""
    f1a.style()
    dev = lam[lam.lam >= 0]
    grid = dev.groupby("lam").agg(iou=("iou", "mean"), gap=("gap", "mean"), run=("run", lambda v: int((v > RUN_FR).sum())))
    piv = dev.pivot_table(index="movie", columns="lam", values="iou")
    lat = dev.groupby("movie").latch.first()
    nm = dev.groupby("movie").size()
    masks = {}
    for f in glob.glob(os.path.join(WORKE, "dev", "movo_*.npz")):
        z = np.load(f)
        masks[int(z["mid"])] = int(np.sum(np.asarray(z["gt_split"]).astype("U8") == "exp2"))
    fig_ = plt.figure(figsize=(17, 5.6))
    gs = fig_.add_gridspec(1, 4, left=0.05, right=0.99, top=0.78, bottom=0.14, wspace=0.30, width_ratios=(1.25, 1, 1.15, 1.1))
    fig_.text(0.05, 0.975, "step-F1e on the train movies: what the latched motion term did, weight by weight and movie by movie",
              fontsize=13, color=INK, va="top")
    fig_.text(0.05, 0.915, f"{piv.shape[0]} movies with train-split masks ({sum(masks.values()):,} frames); the fits start from F1d; "
             f"thin lines = one movie, thick = the mean over movies", fontsize=9, color=INK2, va="top")
    x = np.array([max(v, 0.3) for v in grid.index])
    tk = [0.3, 1, 3, 10, 30, 100]
    tl = ["0", "1", "3", "10", "30", "100"]
    # A: IoU against the weight, each movie relative to its own F1d value
    a = fig_.add_subplot(gs[0, 0])
    for mid, row in piv.iterrows():
        a.plot(x, row.to_numpy() - row.get(0.0, np.nan), color=C_F1E, lw=0.6, alpha=0.35)
    a.plot(x, grid.iou - grid.iou.loc[0.0], color=INK, lw=2.2, label="mean over movies")
    a.axhline(0, color=AXIS, lw=0.9)
    a.set_xscale("log")
    a.set_xticks(tk, tl)
    a.set_xlim(0.25, 200)
    a.set_xlabel("weight of the motion term  $\\lambda_R$   (0 = F1d)")
    a.set_ylabel("mean IoU on the masks − its value at $\\lambda_R$ = 0")
    a.set_title("A  Accuracy: nothing to gain on the masked frames", loc="left", pad=10)
    a.grid(axis="y")
    a.legend(fontsize=8, loc="lower left")
    a.annotate(f"mean over movies: {grid.iou.loc[0.0]:.4f} → {grid.iou.loc[30.0]:.4f} at $\\lambda_R$ = 30",
               (30, grid.iou.loc[30.0] - grid.iou.loc[0.0]), xytext=(8, -22), textcoords="offset points", fontsize=7.8,
               color=INK2)
    # B: label-free disagreement
    b = fig_.add_subplot(gs[0, 1])
    b.plot(x, (grid.gap - grid.gap.loc[0.0]) * 100, marker="o", ms=7, mfc=C_F1E, mec=SURF, color=C_F1E, lw=1.6)
    b.axhline(0, color=AXIS, lw=0.9)
    b.set_xscale("log")
    b.set_xticks(tk, tl)
    b.set_xlim(0.25, 200)
    b.set_xlabel("$\\lambda_R$")
    b.set_ylabel("frames off the ring (%) − value at 0")
    b.set_title("B'  More disagreement with the ring, not less", loc="left", pad=10)
    b.grid(axis="y")
    b.set_ylim(min(-1.5, float((grid.gap - grid.gap.loc[0.0]).min()) * 100 - 1.5),
               float((grid.gap - grid.gap.loc[0.0]).max()) * 100 + 5.5)
    for xi, g0, n0 in zip(x, grid.gap, grid.run):
        b.annotate(f"{g0 * 100:.1f} %\n{n0} movies", (xi, (g0 - grid.gap.loc[0.0]) * 100), xytext=(0, 8),
                   textcoords="offset points", ha="center", fontsize=7.2, color=INK2)
    # C: per movie, IoU change against the share of latched frames
    c = fig_.add_subplot(gs[0, 2])
    order = [int(m) for m in piv.index]
    d30v = ((piv[30.0] - piv[0.0]) if 30.0 in piv.columns else pd.Series(0.0, index=piv.index)).to_numpy()
    latv = np.array([float(lat.get(m, 0.0)) for m in order])
    sizes = np.array([12 + 60 * masks.get(m, 0) / max(max(masks.values()), 1) for m in order])
    goodv = (piv[0.0] >= 0.9).to_numpy()
    c.axhline(0, color=AXIS, lw=0.9)
    c.scatter(latv[goodv] * 100, d30v[goodv], s=sizes[goodv], facecolors=C_F1E, edgecolors="none", alpha=0.8,
              label=f"F1d already right (IoU ≥ 0.9): n = {int(goodv.sum())}")
    c.scatter(latv[~goodv] * 100, d30v[~goodv], s=sizes[~goodv], facecolors=C_F1D, edgecolors="none", alpha=0.8,
              label=f"F1d wronger (IoU < 0.9): n = {int((~goodv).sum())}")
    for mid in (128, 70, 12, 8):
        if mid in order:
            k = order.index(mid)
            c.annotate(f"movo_{mid}", (latv[k] * 100, d30v[k]), xytext=(5, 4), textcoords="offset points", fontsize=7.5,
                       color=INK2)
    c.set_xlabel("share of the movie's frames on which the latch was open (%)")
    c.set_ylabel("mean IoU at $\\lambda_R$ = 30 − at 0")
    c.set_title("C  Movie by movie: gains and losses cancel", loc="left", pad=10)
    c.grid(axis="both")
    c.legend(fontsize=7.6, loc="lower left")
    # D: why the latch is not specific: a low contrast at a CORRECT circle
    d = fig_.add_subplot(gs[0, 3])
    cal = os.path.join(WORKE, "latch_calib2.npz")
    if os.path.exists(cal):
        Z = np.load(cal)
        cn, iou, la = Z["cn_med"], Z["iou"], Z["latch_abs"]
        ok = np.isfinite(iou)
        sc = d.scatter(cn[ok], iou[ok], s=18 + 60 * la[ok], c=la[ok] * 100, cmap=LinearSegmentedColormap.from_list("b", ["#cde2fb", "#0d366b"]),
                       vmin=0, vmax=100, edgecolors="none", alpha=0.9)
        d.axvline(0.21, color=C_OFF, lw=1.0)
        d.text(0.215, 0.985, "narrow-band threshold 0.21: everything to its left is flagged", transform=d.get_yaxis_transform(),
               fontsize=7.5, color=C_OFF, va="top", ha="left")
        d.set_xlabel("the movie's median narrow-band contrast at the F1d circle")
        d.set_ylabel("F1d's mean IoU on the movie's masks")
        d.set_title("D  Low contrast ≠ wrong contour", loc="left", pad=10)
        d.grid(axis="both")
        cb = fig_.colorbar(sc, ax=d, fraction=0.05, pad=0.02)
        cb.set_label("frames flagged by the latch (%)", fontsize=7.5, color=INK2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7)
    out = os.path.join(RES, "step_f1e_dev.png")
    fig_.savefig(out, bbox_inches="tight")
    plt.close(fig_)
    return out


def main():
    lam_t, lam_r = chosen()
    lam = lam_table(lam_t)
    print(f"[dev] lambda_R grid on {lam[lam.lam >= 0].movie.nunique()} train movies:")
    for _, r in lam[lam.lam >= 0].groupby("lam").agg(iou=("iou", "mean"), gap=("gap", "mean")).reset_index().iterrows():
        print(f"[dev]   lambda_R {r.lam:<6g} mean IoU {r.iou:.4f}   frames off the ring {r.gap * 100:.1f} %")
    print("[dev] wrote", fig_dev(lam))
    movies, gt = load(lam_t, lam_r)
    movies.to_csv(os.path.join(RES, "f1e_summary_movies.csv"), index=False)
    gt.to_csv(os.path.join(RES, "f1e_summary_gt.csv"), index=False)
    print(f"[agg] {len(movies)} movies with an F1e fit; {len(gt)} masked frames; lambda_R = {lam_r:g}")
    if len(movies):
        print(fig(lam, movies, gt, lam_t, lam_r))


if __name__ == "__main__":
    main()
