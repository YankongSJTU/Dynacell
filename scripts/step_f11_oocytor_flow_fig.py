#!/usr/bin/env python
"""step_f11_oocytor_flow_fig.py -- aggregate + figure for the Stokes-regularised cytoplasmic flow
inversion (reads work/f11/movo_*.npz written by step_f11_oocytor_flow.py, and work/f11/lag_*.npz
written by step_f11_lag_test.py when present).

results/step_f11_oocytor_flow.png
  A   rms speed vs time: median and IQR over the movies whose inverted pair gives the opposite flow
  B   the two controls against each other: temporal coherence, forward / backward consistency
  C   displacement against the frame lag (1, 2, 4 frames = 3, 6, 12 min) -- is the motion real
  D   radial (in/out) against tangential component vs time
  A'  every such movie's speed trace
  E   three movies with the highest consistency: the speed field on the frame, first frame and mid-movie
  F   early (t < 1.5 h) against late (t > 6 h) speed, one point per movie
  H   model-free check: the correlation of two consecutive frames inside the membrane vs time
  G   share of movies still above half / a quarter of their first-hour speed, vs time
writes work/f11/summary_movies.csv
Run: CUDA-free.  python -I scripts/step_f11_oocytor_flow_fig.py [--movies 1 2 3]

Controls.  The rule fixed before the movies were run: temporal coherence >= TC_OK AND forward /
backward consistency > CONS_OK.  On the movies the two turn out to be anti-correlated: a flow
fitted to uncorrelated texture is coherent in time (consecutive pairs share a frame) but is the
SAME in the inverted pair, whereas real cytoplasmic motion is consistent but decorrelates within
minutes.  The consistency is therefore the decisive control ('motion detected'); the coherence
says whether the field persists (streaming) or not (agitation).  Both counts are reported.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ", os.path.expanduser("~/projects/4dcell"))    # (env: local test)
WORK = os.path.join(PROJ, "work", "f11")
RES = os.environ.get("F11_RES", os.path.join(PROJ, "results"))
MOV = os.path.join(os.environ.get("F1D_BASE", "/data1/TumorGroup/DATA/4d_foundation"), "oocytor_movies")
DT_MIN = 3.0
PX_UM = 0.227
TC_OK, CONS_OK = 0.5, 0.3                    # pre-registered thresholds (fixed on synthetic flows)
NEBD_H, PBE = 0.5, (7.5, 10.0)               # published landmarks (Letort 2022): NEBD ~30 min after
                                             # the start of recording; NEBD -> first polar body 7.5-10 h

SURF, INK, INK2, MUTED, GRID, AXIS, BAND = ("#fcfcfb", "#0b0b0b", "#52514e", "#898781",
                                            "#e1e0d9", "#c3c2b7", "#f0efec")
C1, C2, C3, GREY, DGREY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a19a", "#6f6d68"


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "grid.linestyle": "-", "figure.facecolor": SURF,
        "axes.facecolor": SURF, "savefig.facecolor": SURF, "figure.dpi": 130,
        "legend.frameon": False, "axes.titlesize": 10, "axes.titlecolor": INK,
    })


def landmarks(ax, y=0.97):
    ax.axvline(NEBD_H, color=AXIS, lw=1.0)
    ax.text(NEBD_H + 0.15, y, "nuclear envelope\nbreakdown ~0.5 h", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=7.5, color=MUTED)
    ax.axvspan(PBE[0], PBE[1], color=BAND, lw=0, zorder=0)
    ax.text(PBE[0] + 0.15, y, "first polar body\n7.5-10 h", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=7.5, color=MUTED)


def band(ax, tb, Y, color):
    """median and IQR across movies at every time bin; Y (n, len(tb)) with NaN where undefined"""
    n_ok = np.sum(~np.isnan(Y), 0)
    ok = n_ok >= max(3, int(0.05 * len(Y)))
    ax.fill_between(tb[ok], np.nanpercentile(Y[:, ok], 25, 0), np.nanpercentile(Y[:, ok], 75, 0),
                    color=color, alpha=0.18, lw=0, label="total motion, every frame pair (median, IQR)")
    ax.plot(tb[ok], np.nanmedian(Y[:, ok], 0), color=color, lw=2.2, label="_nolegend_")
    return ok


def empty(ax, text="no movie in this group"):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=MUTED)


def load():
    rows, series = [], []
    for f in sorted(glob.glob(os.path.join(WORK, "movo_*.npz"))):
        z = np.load(f)
        tc = z["tc"] if z["tc"].size else np.array([np.nan])
        cons = z["cons"] if z["cons"].size else np.array([np.nan])
        t = z["t_h"]
        early = float(np.nanmean(z["speed"][t < 1.5])) if (t < 1.5).any() else np.nan
        late = float(np.nanmean(z["speed"][t > 6.0])) if (t > 6.0).any() else np.nan
        tc_m, cons_m = float(np.nanmedian(tc)), float(np.nanmedian(cons))
        rows.append(dict(movie=int(z["mid"]), T=int(z["T"]), hours=float(t[-1]), speed_med=float(np.nanmedian(z["speed"])),
                         early=early, late=late, tc=tc_m, cons=cons_m,
                         rot=float(np.nanmedian(z["rot"])), radial=float(np.nanmedian(z["radial"])),
                         motion=bool(cons_m > CONS_OK),                 # decisive control only
                         reliable=bool(tc_m >= TC_OK and cons_m > CONS_OK)))   # the pre-registered rule
        series.append(dict(movie=int(z["mid"]), t=t, speed=z["speed"], rot=z["rot"], radial=z["radial"],
                           coh=z["coh"], snap_t=z["snap_t"], snap=z["snap"], cy=z["cy"], cx=z["cx"], lr0=z["lr0"],
                           tc=tc, cons=cons))
    return pd.DataFrame(rows), series


def load_lag():
    """per movie: mean displacement (px per interval) at lags 1/2/4 on the same sampled frames
    (index), and the same per sampled frame (long)"""
    out, long = [], []
    for f in sorted(glob.glob(os.path.join(WORK, "lag_*.npz"))):
        z = np.load(f)
        if list(z["lags"]) != [1, 2, 4]:
            continue
        s = z["speed"].astype(float)                        # (n_lags, n_t)
        s = np.where(s > 0, s, np.nan)
        m = np.nanmean(s, 1)
        out.append(dict(movie=int(z["mid"]), lags=z["lags"].tolist(), means=m.tolist(),
                        r2=float(m[1] / m[0]) if m[0] > 0 else np.nan,
                        r4=float(m[2] / m[0]) if m[0] > 0 else np.nan, lag1=float(m[0])))
        for i, t in enumerate(z["t_h"]):
            long.append(dict(movie=int(z["mid"]), t_h=float(t), m1=s[0, i], m2=s[1, i], m4=s[2, i]))
    index = pd.DataFrame([dict(movie=o["movie"], r2=o["r2"], r4=o["r4"], lag1=o["lag1"],
                               **{f"m{l}": v for l, v in zip(o["lags"], o["means"])}) for o in out])
    return index, pd.DataFrame(long)


def fig(summary, series, lag, lag_long, movies):
    style()
    tb = np.arange(0, 20 + 1e-9, 0.25)
    good = [s for s, m in zip(series, summary.motion) if m]
    n_pre, n_mot = int(summary.reliable.sum()), len(good)
    rho_tc_cons = summary[["tc", "cons"]].corr(method="spearman").iloc[0, 1]

    def stack(key, src, norm=False):
        Y = np.full((len(src), len(tb)), np.nan)
        for i, s in enumerate(src):
            v = s[key]
            if norm:                                      # relative to the first hour of the same movie
                ref = np.nanmean(v[s["t"] < 1.0]) if (s["t"] < 1.0).any() else np.nan
                v = v / ref if ref and ref > 0 else v * np.nan
            Y[i] = np.interp(tb, s["t"], v, right=np.nan)
        return Y

    # the snapshots (12 per movie): the flow minus its spatial mean inside the membrane is the
    # inner agitation; the mean is the whole-cell wobble, which is half of the motion early on
    snap = pd.DataFrame(columns=["movie", "t", "tot", "inner", "share"])
    if good:
        rows_ = []
        for s in good:
            for j, f in enumerate(s["snap_t"]):
                u = s["snap"][j]
                if not u.size:
                    continue
                ny, nx = u.shape[1:]
                Yg, Xg = np.mgrid[0:ny, 0:nx]
                ins = np.hypot(4 * Yg - s["cy"][f], 4 * Xg - s["cx"][f]) < max(8.0, float(np.exp(s["lr0"][f])) - 8)
                if ins.sum() < 50:
                    continue
                ux, uy = u[0][ins], u[1][ins]
                e_tot, e_tr = float((ux ** 2 + uy ** 2).mean()), float(ux.mean() ** 2 + uy.mean() ** 2)
                rows_.append(dict(movie=s["movie"], t=(f + 0.5) * DT_MIN / 60.0,
                                  tot=np.sqrt(e_tot) * PX_UM / DT_MIN, inner=np.sqrt(max(e_tot - e_tr, 0.0)) * PX_UM / DT_MIN,
                                  share=e_tr / max(e_tot, 1e-12)))
        snap = pd.DataFrame(rows_)
        edges = np.arange(0, 21.0, 1.5)
        snap["bin"] = np.clip(np.digitize(snap.t, edges) - 1, 0, len(edges) - 2)
        print("[inner] snapshots of the motion-detected movies, by 1.5-h bin: t | n | total | inner agitation "
              "| whole-cell wobble share (medians)")
        for b_, g_ in snap.groupby("bin"):
            if len(g_) >= 5:
                print(f"[inner]   {g_.t.median():5.2f} h | {len(g_):4d} | {g_.tot.median():.3f} | {g_.inner.median():.3f} | "
                      f"{g_.share.median():.2f}")

    fig_ = plt.figure(figsize=(17, 13.2))
    gs = fig_.add_gridspec(4, 6, hspace=0.62, wspace=0.5, height_ratios=[1, 1, 1.55, 1],
                           left=0.06, right=0.985, top=0.905, bottom=0.075)
    # A: speed vs time
    a = fig_.add_subplot(gs[0, 0:3])
    if good:
        band(a, tb, stack("speed", good), C1)
        if len(snap):
            g_ = snap.groupby("bin")
            tc_, md, q1, q3, nn = g_.t.median(), g_.inner.median(), g_.inner.quantile(.25), g_.inner.quantile(.75), g_.size()
            ok = nn >= max(3, int(0.05 * n_mot))
            a.errorbar(tc_[ok], md[ok], yerr=[(md - q1)[ok], (q3 - md)[ok]], color=C2, marker="o", ms=4.5, lw=1.4,
                       ls="--", capsize=2, label="flow minus its spatial mean (snapshots, median, IQR)")
            w_ = g_.share.median()
            print(f"[inner] share of the flow energy in its spatial mean (a smooth low-order field has a "
                  f"large one by chance; phase correlation finds no coherent translation): first snapshot "
                  f"{w_.iloc[0]:.2f}, later median {w_.iloc[1:].median():.2f}")
    else:
        empty(a)
    landmarks(a)
    a.set_xlabel("time in culture (h)")
    a.set_ylabel("rms speed inside the oolemma (µm / min)")
    a.set_title(f"A  Cytoplasmic motion: {n_mot} movies with motion detected (consistency > {CONS_OK})",
                loc="left", pad=10)
    a.grid(axis="y")
    a.legend(fontsize=7.8, loc="upper right", bbox_to_anchor=(1.0, 0.84))
    a.set_xlim(0, 17)
    # B: the two controls against each other
    b = fig_.add_subplot(gs[0, 3:5])
    for flag, col, lab in ((False, GREY, f"not detected  (n = {int((~summary.motion).sum())})"),
                           (True, C3, f"motion detected  (n = {n_mot})")):
        sel = summary[summary.motion == flag]
        if len(sel):
            b.scatter(sel.tc.clip(-1, 1), sel.cons.clip(-1, 1), s=28, facecolors=col, edgecolors="none",
                      alpha=0.8, label=lab)
    b.axvline(TC_OK, color=INK2, lw=1.0, ls=(0, (4, 3)))
    b.axhline(CONS_OK, color=INK2, lw=1.0)
    b.set_xlim(-1.02, 1.02)
    b.set_ylim(-1.02, 1.02)
    b.set_xlabel("temporal coherence of consecutive flow fields (cosine)")
    b.set_ylabel("forward / backward consistency (cosine)")
    b.set_title(f"B  Two controls, anti-correlated (Spearman {rho_tc_cons:+.2f})", loc="left", pad=10)
    b.grid(axis="both")
    b.legend(fontsize=7.8, loc="lower left")
    b.text(0.02, 0.97, f"pre-registered rule: both above the lines\npasses in {n_pre} of {len(summary)} movies",
           transform=b.transAxes, ha="left", va="top", fontsize=7.6, color=INK2)
    b.text(0.98, 0.03, "a flow fitted to uncorrelated texture:\ncoherent in time, the SAME in the\ninverted pair",
           transform=b.transAxes, ha="right", va="bottom", fontsize=7.6, color=INK2)
    # C: the lag test
    c = fig_.add_subplot(gs[0, 5])
    lags = np.array([1.0, 2.0, 4.0])
    c.plot(lags, lags, color=INK2, lw=0.9, ls=(0, (4, 3)))
    c.plot(lags, np.sqrt(lags), color=INK2, lw=0.9, ls=(0, (2, 2)))
    c.axhline(1.0, color=AXIS, lw=0.9)
    if len(lag):
        lg = lag.merge(summary[["movie", "motion"]], on="movie", how="left")
        for flag, col, lab in ((False, GREY, "not detected"), (True, C3, "motion detected")):
            sel = lg[lg.motion == flag]
            if len(sel) >= 3:
                M = sel[["m1", "m2", "m4"]].to_numpy() / sel[["m1"]].to_numpy()
                med = np.nanmedian(M, 0)
                c.plot(lags, med, color=col, lw=2.0, marker="o", ms=6, label=f"{lab} (n = {len(sel)})")
                print(f"[lag] {lab:15s} n = {len(sel):3d}  displacement ratio to lag 1: lag 2 x{med[1]:.2f}  "
                      f"lag 4 x{med[2]:.2f}   (IQR lag 4 {np.nanpercentile(M[:, 2], 25):.2f}-{np.nanpercentile(M[:, 2], 75):.2f}); "
                      f"share with x > 1.2 at lag 4: {(M[:, 2] > 1.2).mean() * 100:.0f} %")
        if len(lag_long):
            ll = lag_long.merge(summary[["movie", "motion"]], on="movie", how="left")
            for lo, hi, lab in ((0, 1.5, "before 1.5 h"), (6, 99, "after 6 h")):
                s_ = ll[ll.motion & ll.t_h.ge(lo) & ll.t_h.lt(hi) & (ll.m1 > 0)]
                r2 = (s_.m2 / s_.m1).median()
                r4 = (s_.m4 / s_.m1).median()
                print(f"[lag] motion detected, sampled frames {lab}: n = {len(s_)}  median ratio lag 2 x{r2:.2f}  lag 4 x{r4:.2f}")
    else:
        empty(c, "lag test not run")
    c.set_xscale("log", base=2)
    c.set_xticks(lags, ["1", "2", "4"])
    c.set_xlim(0.85, 4.7)
    c.set_ylim(0.7, 2.7)
    c.set_yticks([0.8, 1.0, 1.5, 2.0, 2.5])
    c.minorticks_off()
    c.text(1.62, 1.80, "steady\nstreaming", fontsize=6.6, color=INK2, ha="right", va="top")
    c.text(4.15, 2.03, "agitation", fontsize=6.6, color=INK2, ha="right", va="bottom")
    c.text(4.15, 0.985, "fitted noise", fontsize=6.6, color=INK2, ha="right", va="top")
    c.set_xlabel("frames between the pair (3 min each)")
    c.set_ylabel("displacement / displacement at lag 1")
    c.set_title("C  Is it real?  lag test", loc="left", pad=10)
    c.grid(axis="y")
    if len(lag):
        c.legend(fontsize=6.8, loc="upper left")
    # D
    d = fig_.add_subplot(gs[1, 0:3])
    if good:
        Yr, Ys = stack("radial", good), stack("speed", good)
        d.fill_between(tb, np.nanmedian(Ys, 0) - np.nanmedian(Yr, 0), np.nanmedian(Ys, 0),
                       color=C2, alpha=0.25, lw=0, label="tangential share (median)")
        d.plot(tb, np.nanmedian(Yr, 0), color=C1, lw=2.0, label="radial component (median)")
        d.plot(tb, np.nanmedian(Ys, 0), color=INK2, lw=1.0, ls=(0, (4, 3)), label="total rms speed (median)")
    else:
        empty(d)
    landmarks(d)
    d.set_xlabel("time in culture (h)")
    d.set_ylabel("µm / min")
    d.set_title("D  Radial (in/out) against tangential (around the centre) motion", loc="left", pad=10)
    d.grid(axis="y")
    d.legend(fontsize=8, loc="upper right")
    d.set_xlim(0, 17)
    # A': every movie with motion's speed trace
    hm = fig_.add_subplot(gs[1, 3:6])
    if good:
        Ys = stack("speed", good)
        order = np.argsort(np.nanmean(Ys[:, tb < 1.5], axis=1))
        vmax = float(np.nanpercentile(Ys, 95))
        im = hm.imshow(Ys[order], aspect="auto", extent=[tb[0], tb[-1], len(good), 0], cmap="Blues",
                       vmin=0, vmax=vmax, interpolation="nearest")
        hm.set_ylabel("movies, sorted by first-hour speed")
        hm.set_xlabel("time in culture (h)")
        cb = fig_.colorbar(im, ax=hm, fraction=0.03, pad=0.02)
        cb.set_label("rms speed (µm / min)", fontsize=8)
        hm.set_title(f"A'  Every movie's speed trace   (95th percentile = {vmax:.2f} µm/min)", loc="left", pad=10)
    else:
        empty(hm)
        hm.set_xticks([])
        hm.set_yticks([])
        hm.set_title("A'  Every movie's speed trace", loc="left", pad=10)
    # E: examples -- three movies with the highest consistency, first frame and mid-movie; the
    # colour is |u| inside the membrane only (outside it the regulariser alone sets the flow)
    ex = [s for s in series if s["movie"] in movies][:3]
    panels = []
    for k, s in enumerate(ex):
        for q, j in enumerate((0, len(s["snap_t"]) // 2)):
            fr = None
            try:
                import tifffile
                with tifffile.TiffFile(os.path.join(MOV, f"movo_{s['movie']}.tif")) as tf:
                    n = tf.series[0].shape[0]                        # (populates the page list)
                    fr = tf.pages[min(int(s["snap_t"][j]), n - 1)].asarray()
            except Exception as e:                      # the figure must not die without the movies
                print(f"[fig] movie {s['movie']}, page {int(s['snap_t'][j])}: {e!r}"[:200], flush=True)
            item = dict(k=k, q=q, s=s, j=j, fr=fr)
            fj = int(s["snap_t"][j])                               # the frame of this snapshot
            if fr is not None and s["snap"][j].size and fr.shape[0] > 16:
                u = s["snap"][j]
                ny, nx = u.shape[1:]
                Y, X = np.mgrid[0:ny, 0:nx]
                item["ins"] = np.hypot(4 * Y - s["cy"][fj], 4 * X - s["cx"][fj]) < max(8.0, float(np.exp(s["lr0"][fj])) - 8)
                item["sp"] = np.hypot(u[0], u[1])                   # px / frame on a 4-px grid
            panels.append(item)
    vmax = max([float(np.percentile(p["sp"][p["ins"]], 99)) for p in panels
                if "sp" in p and p["ins"].any()] or [0.3])
    for p in panels:
        ax = fig_.add_subplot(gs[2, 2 * p["k"] + p["q"]])
        if p["fr"] is None:
            ax.set_axis_off()
            continue
        fr, s, j = p["fr"], p["s"], p["j"]
        ax.imshow(fr, cmap="gray", vmin=np.percentile(fr, 0.5), vmax=np.percentile(fr, 99.5))
        sub = ""
        if "sp" in p:
            sp, ins = p["sp"], p["ins"]
            ny, nx = sp.shape
            ax.imshow(np.where(ins, sp, np.nan), cmap="magma", vmin=0, vmax=max(0.3, vmax), alpha=0.45,
                      extent=[-0.5, 4 * nx - 3.5, 4 * ny - 3.5, -0.5], interpolation="bilinear")
            Y, X = np.mgrid[0:ny, 0:nx]
            sel = ins[::3, ::3]
            u = s["snap"][j]
            ax.quiver((4 * X)[::3, ::3][sel], (4 * Y)[::3, ::3][sel], u[0][::3, ::3][sel], u[1][::3, ::3][sel],
                      color="#ffffff", scale=12 * max(0.3, vmax), width=0.002, alpha=0.9)
            v = float(np.sqrt((sp[ins] ** 2).mean()) * PX_UM / DT_MIN)
            sub = f"\n{v:.3f} µm/min inside"
        ax.set_axis_off()
        t_show = (int(s["snap_t"][j]) + 0.5) * DT_MIN / 60.0
        ax.set_title(f"E{'123'[p['k']]}{'' if p['q'] == 0 else chr(39)}  movo_{s['movie']}, t = {t_show:.1f} h" + sub,
                     loc="left", fontsize=8.2, pad=6)
    # F: early vs late
    f = fig_.add_subplot(gs[3, 0:2])
    ok = summary.dropna(subset=["early", "late"])
    for flag, col, lab in ((True, C3, f"motion detected (n = {int(ok.motion.sum())})"),
                           (False, GREY, f"not detected (n = {int((~ok.motion).sum())})")):
        sel = ok[ok.motion == flag]
        if len(sel):
            f.scatter(sel.early.clip(1e-3), sel.late.clip(1e-3), s=26, facecolors=col, edgecolors="none",
                      alpha=0.75, label=lab)
    lim = [1e-3, max(3.0, float(ok[["early", "late"]].max().max()) * 1.3)]
    f.plot(lim, lim, color=AXIS, lw=1.0)
    f.set_xscale("log")
    f.set_yscale("log")
    f.set_xlim(*lim)
    f.set_ylim(*lim)
    f.set_xlabel("mean rms speed, first 1.5 h (µm / min)")
    f.set_ylabel("mean rms speed, after 6 h (µm / min)")
    f.set_title("F  Before and after nuclear envelope breakdown (total motion)", loc="left", pad=10)
    f.grid(axis="both")
    f.legend(fontsize=8, loc="upper left")
    txt = ""
    if len(ok):
        from scipy.stats import spearmanr, wilcoxon
        rho, p = spearmanr(ok.early, ok.late)
        txt = f"Spearman rho = {rho:+.2f} (p = {p:.0e}), n = {len(ok)}"
        det = ok[ok.motion]
        if len(det) >= 10:
            ratio = (det.early / det.late).replace([np.inf, -np.inf], np.nan).dropna()
            try:
                w_p = wilcoxon(det.early, det.late).pvalue
            except Exception:
                w_p = np.nan
            txt += (f"\ntotal: before / after {ratio.median():.2f} ({ratio.quantile(.25):.2f}-{ratio.quantile(.75):.2f}), "
                    f"faster before in {(det.early > det.late).mean() * 100:.0f} % (p = {w_p:.0e})")
            print(f"[early/late] motion detected: n = {len(det)}  early median {det.early.median():.3f}  late "
                  f"{det.late.median():.3f} um/min  per-movie ratio median {ratio.median():.2f} "
                  f"(IQR {ratio.quantile(.25):.2f}-{ratio.quantile(.75):.2f})  early > late in "
                  f"{(det.early > det.late).mean() * 100:.0f} %  Wilcoxon p = {w_p:.1e}")
    if len(snap):
        e_ = snap[snap.t < 1.5].groupby("movie").inner.median()
        l_ = snap[snap.t > 6].groupby("movie").inner.median()
        both = pd.concat([e_, l_], axis=1, keys=["e", "l"]).dropna()
        if len(both) >= 10:
            try:
                from scipy.stats import wilcoxon
                wp_ = wilcoxon(both.e, both.l).pvalue
            except Exception:
                wp_ = np.nan
            rr = both.e / both.l
            txt += (f"\nmean removed: {rr.median():.2f} ({rr.quantile(.25):.2f}-{rr.quantile(.75):.2f}), "
                    f"faster before in {(both.e > both.l).mean() * 100:.0f} % (p = {wp_:.0e})")
            print(f"[early/late] inner agitation (translation removed, snapshots): n = {len(both)}  before "
                  f"{both.e.median():.3f}  after {both.l.median():.3f} um/min  per-movie ratio median {rr.median():.2f} "
                  f"(IQR {rr.quantile(.25):.2f}-{rr.quantile(.75):.2f})  before > after in "
                  f"{(both.e > both.l).mean() * 100:.0f} %  Wilcoxon p = {wp_:.1e}")
    if txt:
        f.text(0.98, 0.04, txt, transform=f.transAxes, ha="right", va="bottom", fontsize=7.4, color=INK2)
    # H: model-free check -- the correlation of two consecutive frames inside the membrane (no
    # flow model): moving granules decorrelate the texture, so r rises as the agitation slows
    h = fig_.add_subplot(gs[3, 2:4])
    ncc_path = os.path.join(WORK, "ncc_pairs.csv")
    if os.path.exists(ncc_path):
        import warnings
        N = pd.read_csv(ncc_path)
        cols = [c for c in N.columns if c.startswith("ncc")]
        tt = np.array([int(c[3:]) for c in cols], float) * DT_MIN / 60.0
        for flag, col, lab in ((True, C3, "motion detected"), (False, GREY, "not detected")):
            sel = N[(N.cons > CONS_OK) == flag]
            if len(sel):
                M = sel[cols].to_numpy(float)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    med = np.nanmedian(M, 0)
                okn = np.sum(~np.isnan(M), 0) >= 5
                h.plot(tt[okn], med[okn], color=col, lw=2.0, marker="o", ms=3.5, label=f"{lab} (n = {len(sel)})")
                print(f"[ncc] {lab}: " + "  ".join(f"{t:.1f}h {v:.2f}" for t, v in zip(tt[okn], med[okn])))
        h.legend(fontsize=8, loc="lower right")
        nl_path = os.path.join(WORK, "ncc_lag.csv")            # f11_ncc_lag.py: r against the lag
        if os.path.exists(nl_path):
            NL = pd.read_csv(nl_path)
            NL = NL[NL.group.str.startswith("motion")]
            parts = []
            for t, lab in ((0.025, "t≈0"), (5.025, "5 h")):
                s_ = NL[np.isclose(NL.t, t)]
                if len(s_) >= 5:
                    parts.append(f"{lab}: " + "/".join(f"{s_[f'ncc{l}'].median():.2f}" for l in (1, 2, 4, 8)))
            if len(parts) == 2:
                h.text(0.11, 0.03, "r at lags 1/2/4/8 frames\n" + "\n".join(parts), transform=h.transAxes,
                       ha="left", va="bottom", fontsize=6.8, color=INK2)
                print("[ncc-lag] motion detected, r at lags 1/2/4/8:   " + "   ".join(parts))
    else:
        empty(h, "frame-correlation check not run")
    landmarks(h, y=0.99)
    h.set_ylim(0.2, 1.24)
    h.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    h.set_xlabel("time in culture (h)")
    h.set_ylabel("correlation of consecutive frames (r)")
    h.set_title("H  Model-free check:  texture decorrelation", loc="left", pad=10)
    h.grid(axis="y")
    h.set_xlim(0, 17)
    # G: share still moving
    g = fig_.add_subplot(gs[3, 4:6])
    if good:
        Yn = stack("speed", good, norm=True)
        for frac, col, lab in ((0.5, C1, "above half its first-hour speed"), (0.25, C3, "above a quarter")):
            g.plot(tb, np.nanmean(Yn >= frac, 0) * 100, color=col, lw=2.0, label=lab)
        g.legend(fontsize=8, loc="lower left")
    else:
        empty(g)
    landmarks(g, y=0.99)
    g.set_xlabel("time in culture (h)")
    g.set_ylabel("% of movies")
    g.set_ylim(0, 130)
    g.set_yticks([0, 20, 40, 60, 80, 100])
    g.set_xlim(0, 17)
    g.set_title(f"G  How many movies keep moving (n = {n_mot})", loc="left", pad=10)
    g.grid(axis="y")
    fig_.text(0.06, 0.988, "step-F11  Stokes-regularised inversion of cytoplasmic flow, zero-shot on the "
              "Oocytor maturation movies", ha="left", va="top", fontsize=13, color=INK)
    fig_.text(0.06, 0.958, "u = curl psi (divergence-free by construction), biharmonic penalty on psi, soft "
              "no-penetration at the step-F1d membrane, coarse to fine; lambda_S fixed on synthetic flows "
              "(cosine 0.97-0.99); nothing trained on the movies", ha="left", va="top", fontsize=9, color=INK2)
    os.makedirs(RES, exist_ok=True)
    out = os.path.join(RES, "step_f11_oocytor_flow.png")
    fig_.savefig(out, bbox_inches="tight")
    plt.close(fig_)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--movies", type=int, nargs="*", default=[])
    args = ap.parse_args()
    summary, series = load()
    summary.to_csv(os.path.join(WORK, "summary_movies.csv"), index=False)
    lag, lag_long = load_lag()
    n, n_mot, n_pre = len(summary), int(summary.motion.sum()), int(summary.reliable.sum())
    print(f"[agg] {n} movies; pre-registered rule (coherence >= {TC_OK} and consistency > {CONS_OK}): "
          f"{n_pre}; consistency alone > {CONS_OK}: {n_mot} ({n_mot / max(n, 1) * 100:.0f} %); "
          f"> 0.5: {int((summary.cons > 0.5).sum())}; < 0: {int((summary.cons < 0).sum())}")
    print(f"[agg] median coherence {summary.tc.median():+.2f} (IQR {summary.tc.quantile(.25):+.2f}-"
          f"{summary.tc.quantile(.75):+.2f}); median consistency {summary.cons.median():+.2f} (IQR "
          f"{summary.cons.quantile(.25):+.2f}-{summary.cons.quantile(.75):+.2f}); Spearman {summary[['tc', 'cons']].corr(method='spearman').iloc[0, 1]:+.2f}")
    for flag, lab in ((True, "motion detected"), (False, "not detected  ")):
        s_ = summary[summary.motion == flag]
        if len(s_):
            print(f"[agg] {lab}: n = {len(s_):3d}  speed um/min median {s_.speed_med.median():.3f}  first 1.5 h "
                  f"{s_.early.median():.3f}  after 6 h {s_.late.median():.3f}  coherence {s_.tc.median():+.2f}  "
                  f"rotation {s_.rot.median():+.4f} rad/min  radial/total {float((s_.radial / s_.speed_med).median()):.2f}")
    if n_mot:
        good = [s for s, m in zip(series, summary.motion) if m]
        tb = np.arange(0, 20 + 1e-9, 0.25)
        Y = np.full((len(good), len(tb)), np.nan)
        for i, s in enumerate(good):
            Y[i] = np.interp(tb, s["t"], s["speed"], right=np.nan)
        md = np.nanmedian(Y, 0)
        parts = "  ".join(f"{lo:g}-{hi:g} h {np.interp(0.5 * (lo + hi), tb, md):.3f}" for lo, hi in
                          ((0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 6), (6, 9), (9, 12), (12, 15)))
        print(f"[agg] median speed over the motion-detected movies: {parts}")
    if len(lag):
        print(f"[lag] {len(lag)} movies with the lag test")
    movies = args.movies or summary.sort_values("cons", ascending=False).movie.tolist()[:3]
    print(fig(summary, series, lag, lag_long, movies))


if __name__ == "__main__":
    main()
