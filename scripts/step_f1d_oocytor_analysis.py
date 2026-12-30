#!/usr/bin/env python
"""step_f1d_oocytor_analysis.py -- aggregate + figure for step-F1d (4-D membrane tracking on the
466 Oocytor mouse-oocyte maturation movies).  Reads work/f1d/dev/*.npz (the lambda_T grid) and
work/f1d/*.npz (final), writes results/step_f1d_oocytor_movies.png and two summary tables.

  A  lambda_T grid: mean IoU on the train-split masks, and the jitter it removes
  B  IoU against the manual masks: circle / independent / temporal, train movies vs held-out movies
  C  jitter of the equivalent radius and of the centre, all movies, paired (log scale)
  D  example movie: six frames with the three contours and the manual mask
  E  example movie: equivalent radius over time, three methods + the manual values
  F  population: median equivalent radius over time (all movies), IQR band
  G  polar-body extrusion read off the radius trace: when the step happens and how large it is

Run: CUDA-free.  python -I scripts/step_f1d_oocytor_analysis.py [--movie N]
"""
import argparse
import glob
import importlib.util
import math
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ", os.path.expanduser("~/projects/4dcell"))   # (env: local test)
WORK = os.path.join(PROJ, "work", "f1d")
RES = os.path.join(PROJ, "results")
MOV = os.environ.get("F1D_MOV", "/data1/TumorGroup/DATA/4d_foundation/oocytor_movies")
SEG = os.environ.get("F1D_SEG", "/data1/TumorGroup/DATA/4d_foundation/oocytor/SegmentationCortex/mouse")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("f1d", os.path.join(HERE, "step_f1d_oocytor_movies.py"))
f1d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f1d)
f1d.DEV = "cpu"                # only contour_masks is used here; the GPU may be held by another
                               # process (these nodes are in Exclusive_Process mode)

NTHQ = 720
FAIL_IOU = 0.5
PBE_W = 15                       # frames (45 min): window of the step detector
PBE_MIN, PBE_T0 = 0.3, 3.0       # um, hours: a transient must be at least this large and this late
GAP_RING = 2.0                   # um: contour vs matched-filter ring at the transient -> 'excursion'

SURF, INK, INK2, MUTED, GRID, AXIS, BAND = ("#fcfcfb", "#0b0b0b", "#52514e", "#898781",
                                            "#e1e0d9", "#c3c2b7", "#f0efec")
C_CIRC, C_TRK, C_IND, C_TEMP, GREY = "#898781", "#86b6ef", "#eb6834", "#1baf7a", "#a3a19a"
METHODS = [("circle", "ring matched filter, global (circle)", C_CIRC, "o"),
           ("track", "ring matched filter, tracked", C_TRK, "^"),
           ("ind", "independent frames (the F1c model)", C_IND, "s"),
           ("temp", "repair + temporal coupling (4-D)", C_TEMP, "D")]
SHORT = {"circle": "circle", "ind": "independent", "temp": "4-D (temporal)"}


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


def lam_keys(z):
    return sorted(float(k[1:].split("_")[0]) for k in z.files if k.startswith("t") and k.endswith("_lr0"))


def series(z, key):
    """equivalent radius (um), relative RMS deformation, centre (um) for one method"""
    px = float(z["px_um"])
    if key in ("circle", "track"):                       # detection-only circles (T,3): y, x, r
        c = z[key]
        return dict(r_um=c[:, 2] * px, deform=np.full(len(c), np.nan), cx_um=c[:, 1] * px, cy_um=c[:, 0] * px)
    lr0, a, b = z[key + "_lr0"], z[key + "_a"], z[key + "_b"]
    th = np.arange(NTHQ) * 2 * math.pi / NTHQ
    g = sum(a[:, k:k + 1] * np.cos((k + 1) * th)[None] + b[:, k:k + 1] * np.sin((k + 1) * th)[None]
            for k in range(a.shape[1]))
    r = np.exp(lr0)[:, None] * np.exp(0.7 * np.tanh(g))
    dth = 2 * math.pi / NTHQ
    area = 0.5 * (r ** 2).sum(1) * dth
    # the centre of MASS of the contour: the Fourier origin is not fixed (a k=1 harmonic is a
    # translation, so origin and a1 trade off frame to frame); the centroid is
    x_c = z[key + "_cx"] + (r ** 3 * np.cos(th)[None]).sum(1) * dth / (3 * area)
    y_c = z[key + "_cy"] + (r ** 3 * np.sin(th)[None]).sum(1) * dth / (3 * area)
    return dict(r_um=np.sqrt(area / math.pi) * px, deform=np.sqrt(0.5 * (a ** 2 + b ** 2).sum(1)),
                cx_um=x_c * px, cy_um=y_c * px)


def jitter(x):
    """median absolute frame-to-frame change, nm (um per frame x 1000)"""
    return float(np.median(np.abs(np.diff(x))) * 1000.0) if len(x) > 2 else np.nan


def pbe(r, t_h):
    """two read-outs of the radius trace after PBE_T0:
    step  the largest SUSTAINED downward step: the change in level across t minus what the slopes
          on either side predict (a steady shrink scores zero)            -> t, um, persists
    dip   the largest TRANSIENT dip: the smoothed radius below the running median of its
          neighbourhoods (25 frames either side, 6 excluded next to it) -- the oolemma loses its
          circular outline for ~30-60 min while the polar body is extruded   -> t, um"""
    T = len(r)
    W = PBE_W
    nan = dict(t=np.nan, step=np.nan, persists=False, dip_t=np.nan, dip=np.nan)
    if T < 8 * W:
        return nan
    med = np.array([np.median(r[i:i + W]) for i in range(T - W + 1)])     # running window medians
    cand = np.arange(int(PBE_T0 * 60 / f1d.DT_MIN), T - 4 * W)
    left = med[cand - W] - med[cand]                  # level change across the step ...
    trend = 0.5 * ((med[cand - 2 * W] - med[cand - W]) + (med[cand + W] - med[cand + 2 * W]))
    step = left - trend                               # ... minus the local trend
    j = int(np.argmax(step))
    t = cand[j]
    after = med[t + W:min(len(med), t + 4 * W)]
    persists = bool(len(after) and np.median(after) < med[t - W] - 0.5 * step[j])
    out = dict(t=float(t_h[t]), step=float(step[j]), persists=persists, dip_t=np.nan, dip=np.nan)
    k = int(PBE_T0 * 60 / f1d.DT_MIN)
    if T - k > 60:
        from scipy.ndimage import median_filter
        rs = median_filter(r, size=5)
        best = (0.0, None)
        for i in range(k, T - 25):
            base = np.median(np.concatenate([rs[max(0, i - 25):i - 6], rs[i + 7:i + 26]]))
            d = base - rs[i]
            if d > best[0]:
                best = (float(d), i)
        if best[1] is not None:
            out["dip"], out["dip_t"] = best[0], float(t_h[best[1]])
    return out


def load_final(lam_star):
    rows, gt = [], []
    key = "temp" if lam_star == 0 else f"t{lam_star:g}"
    for f in sorted(glob.glob(os.path.join(WORK, "movo_*.npz"))):
        z = np.load(f)
        mid = int(z["mid"])
        S = {"circle": series(z, "circle"), "ind": series(z, "ind"), "temp": series(z, key)}
        S["track"] = series(z, "track") if "track" in z.files else None
        S["indt"] = series(z, "indt") if "indt_cx" in z.files else None
        rec = dict(movie=mid, T=int(z["T"]), hours=float(z["t_h"][-1]), score=float(np.median(z["score"])),
                   scale=float(z["scale"]), gt_n=len(z["gt_frame"]))
        for k, s in S.items():
            if s is None:
                continue
            rec[f"r_{k}"] = float(np.median(s["r_um"]))
            rec[f"jit1_{k}"] = jitter(s["r_um"])
            rec[f"jitc_{k}"] = jitter(np.hypot(s["cx_um"], s["cy_um"]))
        rec["deform_ind"] = float(np.median(S["ind"]["deform"]))
        rec["deform_temp"] = float(np.median(S["temp"]["deform"]))
        r_t = S["temp"]["r_um"]
        # the matched-filter ring is a second, cruder estimate of the same radius (a circle, kept
        # within +-10 % of its anchor): where the contour and the ring disagree the contour has
        # usually left the oolemma for the zona or the cell interior (f1d_dip_qc.py)
        rec["gap_med"] = float(np.median(np.abs(r_t - S["track"]["r_um"]))) if S["track"] else np.nan
        pb = pbe(r_t, z["t_h"])
        k = int(round(pb["dip_t"] * 60.0 / f1d.DT_MIN)) if np.isfinite(pb["dip_t"]) else -1
        if k >= 0 and S["track"]:
            rec["dip_gap"] = float(abs(r_t[k] - S["track"]["r_um"][k]))
        if k >= 12 and k + 11 <= len(r_t):                # level change across the transient
            rec["pbe_level"] = float(np.median(r_t[k - 10:k - 2]) - np.median(r_t[k + 3:k + 11]))
        rec.update(pbe_t=pb["t"], pbe_drop=pb["step"], pbe_persists=pb["persists"],
                   pbe_dip_t=pb["dip_t"], pbe_dip=pb["dip"],
                   n_other=int(z["n_other"]) if "n_other" in z.files else 0)
        rows.append(rec)
        li = lam_keys(z).index(lam_star) if lam_star != 0 else 0
        for i in range(len(z["gt_frame"])):
            gt.append(dict(movie=mid, split=str(z["gt_split"][i]), frame=int(z["gt_frame"][i]),
                           ncc=float(z["gt_ncc"][i]), scale=float(z["gt_scale"][i]),
                           r_manual=float(z["gt_r_um"][i]), iou_circle=float(z["gt_iou_circle"][i]),
                           iou_track=float(z["gt_iou_track"][i]) if "gt_iou_track" in z.files else np.nan,
                           iou_ind=float(z["gt_iou_ind"][i]), iou_temp=float(z["gt_iou_t"][li, i]),
                           mad_ind=float(z["gt_mad_ind"][i]) * float(z["px_um"]),
                           mad_temp=float(z["gt_mad_t"][li, i]) * float(z["px_um"])))
    return pd.DataFrame(rows), pd.DataFrame(gt)


def lam_table():
    out = []
    for f in sorted(glob.glob(os.path.join(WORK, "dev", "movo_*.npz"))):
        z = np.load(f)
        lams = lam_keys(z)
        if z["gt_iou_t"].size == 0:
            continue
        tr = z["gt_split"] == "exp2"
        for li, lam in enumerate(lams):
            v = z["gt_iou_t"][li][tr]
            out.append(dict(lam=lam, movie=int(z["mid"]), iou=float(np.nanmean(v)),
                            jit=jitter(series(z, f"t{lam:g}")["r_um"])))
    if not out:
        return pd.DataFrame(columns=["lam", "iou", "jit", "iou_sd", "jit_sd", "n"])
    d = pd.DataFrame(out)
    g = d.groupby("lam")
    t = pd.DataFrame(dict(iou=g.iou.mean(), iou_sd=g.iou.std(), jit=g.jit.median(), n=g.iou.size()))
    return t.reset_index()


def dot_iou(ax, gt, groups, title):
    for gi, (gname, gmask) in enumerate(groups):
        for mi, (key, lab, c, mk) in enumerate(METHODS):
            if f"iou_{key}" not in gt.columns:
                continue
            v = gt.loc[gmask, f"iou_{key}"].dropna().to_numpy()
            if not len(v):
                continue
            x = gi + (mi - (len(METHODS) - 1) / 2) * 0.24
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([x, x], [q1, q3], color=c, lw=1.2, alpha=0.6, solid_capstyle="round", zorder=2)
            ax.plot(x, med, marker=mk, ms=8, mfc=c, mec=SURF, mew=1.2, ls="none", zorder=3)
            ax.annotate(f"{med:.3f}", (x, q3), xytext=(0, 5), textcoords="offset points", ha="center",
                        fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(groups)), [g for g, _ in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("IoU with the manual oolemma")
    ax.set_title(title, loc="left", pad=10)
    ax.grid(axis="y")
    handles = [Line2D([], [], marker=mk, ms=8, mfc=c, mec=SURF, mew=1.1, ls="none", label=lab)
               for _, lab, c, mk in METHODS]
    ax.legend(handles=handles, loc="center left", fontsize=8, handletextpad=0.3, ncol=1)


def draw_contour(ax, mask, color, lw=1.4):
    ax.contour(mask.astype(float), levels=[0.5], colors=[SURF], linewidths=lw + 1.8)
    ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw)


def example_panel(ax, z, lam_star, movie, n=6):
    """n frames that carry a manual mask: frame + the three contours + the manual mask"""
    key = f"t{lam_star:g}" if lam_star else "ind"
    par_i = {k: z["ind_" + k] for k in ("cx", "cy", "lr0", "a", "b")}
    par_t = {k: z[key + "_" + k] for k in ("cx", "cy", "lr0", "a", "b")}
    H, W = (int(v) for v in z["hw"])
    sc = float(z["scale"])
    order = np.argsort(z["gt_frame"])                       # time order, whatever the storage order
    idx = order[np.linspace(0, len(order) - 1, n).astype(int)]
    frames = f1d.read_movie(os.path.join(MOV, f"movo_{movie}.tif"))
    mi = {k: v[idx] for k, v in par_i.items()}
    mt = {k: v[idx] for k, v in par_t.items()}
    gi = [int(v) for v in z["gt_frame"][idx]]
    masks_i = f1d.contour_masks(mi, list(range(n)), H, W)
    masks_t = f1d.contour_masks(mt, list(range(n)), H, W)
    for j in range(n):
        a = ax[j] if hasattr(ax, "__len__") else ax
        fr = Image.fromarray(frames[gi[j]]).resize((W, H), Image.BILINEAR)
        a.imshow(fr, cmap="gray", vmin=np.percentile(frames[gi[j]], 0.5), vmax=np.percentile(frames[gi[j]], 99.5))
        # the manual mask, mapped into the frame with the stored crop -> frame transform
        stem = str(z["gt_stem"][idx[j]])
        split = str(z["gt_split"][idx[j]])
        gt = np.asarray(Image.open(os.path.join(SEG, split, "mask", stem))) > 127
        oy, ox = (float(v) for v in z["gt_off"][idx[j]])
        s = float(z["gt_scale"][idx[j]])
        gm = f1d.gt_in_frame(gt, s, oy, ox, H, W)
        draw_contour(a, gm, INK, 1.1)
        draw_contour(a, masks_i[j], C_IND, 1.3)
        draw_contour(a, masks_t[j], C_TEMP, 1.3)
        a.set_axis_off()
        a.set_title(f"t = {z['t_h'][gi[j]]:.1f} h    IoU {z['gt_iou_ind'][idx[j]]:.3f} / "
                    f"{z['gt_iou_t'][lam_keys(z).index(lam_star) if lam_star else 0, idx[j]]:.3f}"
                    f"    ncc {z['gt_ncc'][idx[j]]:.2f}", loc="left", fontsize=7.2, color=INK2)
    if hasattr(ax, "__len__"):
        for a in ax[n:]:
            a.set_axis_off()


def fig(movies, gt, lam, movie_pick, lam_star):
    style()
    fig_ = plt.figure(figsize=(17, 15.2))
    gs = fig_.add_gridspec(4, 6, hspace=0.55, wspace=0.55, height_ratios=[1, 1, 1.75, 0.95],
                           left=0.06, right=0.985, top=0.905, bottom=0.06)
    # A: lambda_T grid
    a1 = fig_.add_subplot(gs[0, 0:2])
    if len(lam):
        x = np.array([max(v, 1.0) for v in lam.lam])
        a1.plot(x, lam.iou, marker="o", ms=7, mfc=C_TEMP, mec=SURF, color=C_TEMP, lw=1.6)
        a1.fill_between(x, lam.iou - lam.iou_sd, lam.iou + lam.iou_sd, color=C_TEMP, alpha=0.12, lw=0)
        a1.set_xscale("log")
        a1.set_xticks([1, 1000, 10000], ["0", "1k", "10k"])
        for xi, yi, li in zip(x, lam.iou, lam.lam):
            if li == lam_star:
                a1.annotate(f"chosen  $\\lambda_T$ = {lam_star:g}", (xi, yi), xytext=(-6, -22),
                            textcoords="offset points", fontsize=8, color=INK2, ha="right")
                a1.plot(xi, yi, marker="D", ms=10, mfc=SURF, mec=C_TEMP, mew=1.8, ls="none")
    a1.set_xlabel("temporal coupling weight  $\\lambda_T$   (0 = independent frames)")
    a1.set_ylabel("mean IoU, train-split masks")
    a1.set_ylim(lam.iou.min() - 0.004, lam.iou.max() + 0.004 if len(lam) else 1)
    a1.set_title("A  Coupling weight: accuracy is flat, smoothing is not", loc="left", pad=10)
    a1.grid(axis="y")
    a2 = fig_.add_subplot(gs[0, 2])
    if len(lam):
        a2.plot(x, lam.jit, marker="o", ms=7, mfc=C_IND, mec=SURF, color=C_IND, lw=1.6)
        a2.set_xscale("log")
        a2.set_xticks([1, 1000, 10000], ["0", "1k", "10k"])
    a2.set_xlabel("$\\lambda_T$")
    a2.set_ylabel("radius jitter  nm / frame")
    a2.set_title("A'  Jitter removed by the coupling", loc="left", pad=10)
    a2.margins(y=0.25)
    a2.grid(axis="y")
    # B: IoU by group
    held = sorted(set(gt.movie) - set(gt[gt.split == "exp2"].movie))
    groups = [("train movies\n(masks used to choose $\\lambda_T$)", gt.split == "exp2"),
              (f"held-out movies\n(n = {len(held)})", gt.movie.isin(held))]
    a3 = fig_.add_subplot(gs[0, 3:6])
    dot_iou(a3, gt, groups, "B  Against the manual oolemma, frame by frame")
    nfr = [int(g.sum()) for _, g in groups]
    a3.text(0.5, 0.055, f"{nfr[0]:,} masked frames on {gt[gt.split == 'exp2'].movie.nunique()} train movies   ·   "
            f"{nfr[1]:,} masked frames on {len(held)} held-out movies   ·   fail = IoU < {FAIL_IOU}",
            transform=a3.transAxes, ha="center", fontsize=7.8, color=MUTED)
    for key in ("circle", "ind", "temp"):
        fr = [float((gt.loc[g, f"iou_{key}"] < FAIL_IOU).mean() * 100) for _, g in groups]
        print(f"[gt] {key:6s} fail rate train {fr[0]:.2f}%  held-out {fr[1]:.2f}%")
    # C: jitter paired (the tracked circle moves on a 2 % radius grid, so its frame-to-frame change
    # is not a comparable statistic; it is judged by IoU only)
    a4 = fig_.add_subplot(gs[1, 0:2])
    JM = [m for m in METHODS if m[0] != "track"]
    data = [movies[f"jit1_{k}"].dropna().to_numpy() for k, _, _, _ in JM]
    pos = np.arange(len(data))
    for i, (v, (_, lab, c, mk)) in enumerate(zip(data, JM)):
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        a4.plot([i, i], [q1, q3], color=c, lw=9, alpha=0.22, solid_capstyle="round", zorder=2)
        a4.plot(i, med, marker=mk, ms=10, mfc=c, mec=SURF, mew=1.2, ls="none", zorder=3)
        a4.annotate(f"{med:.0f} nm", (i, q3), xytext=(0, 6), textcoords="offset points", ha="center",
                    fontsize=8.5, color=INK2)
    a4.set_yscale("log")
    a4.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a4.set_xticks(pos, ["ring matched filter\n(global)", "independent frames\n(the F1c model)",
                         "4-D\n(repair + coupling)"], fontsize=8.2)
    a4.set_xlim(-0.6, len(data) - 0.4)
    a4.set_ylabel("frame-to-frame change of the equivalent radius (median per movie)")
    a4.set_title(f"C  Temporal noise, {len(movies)} movies   (dot = median over movies, bar = IQR)",
                 loc="left", pad=10)
    a4.margins(y=0.7)
    a4.grid(axis="y")
    jci = float(np.median(movies["jitc_ind"]))
    jct = float(np.median(movies["jitc_temp"]))
    a4.text(0.02, 0.04, f"centre of mass: {jci:.0f} -> {jct:.0f}    radius: "
            f"{np.median(movies['jit1_ind']):.0f} -> {np.median(movies['jit1_temp']):.0f} nm per frame",
            transform=a4.transAxes, fontsize=7.8, color=INK2)
    # E: example radius trace
    zp = np.load(os.path.join(WORK, f"movo_{movie_pick}.npz"))
    key = f"t{lam_star:g}" if lam_star else "ind"
    a5 = fig_.add_subplot(gs[1, 2:4])
    S = {k: series(zp, k) for k in ("circle", "ind", key)}
    a5.plot(zp["t_h"], S["circle"]["r_um"], color=C_CIRC, lw=0.7, alpha=0.7)
    a5.plot(zp["t_h"], S["ind"]["r_um"], color=C_IND, lw=1.0, alpha=0.8)
    a5.plot(zp["t_h"], S[key]["r_um"], color=C_TEMP, lw=2.0)
    a5.plot(zp["t_h"][zp["gt_frame"]], zp["gt_r_um"], marker="o", ms=4.5, mfc=SURF, mec=INK, mew=1.1,
            ls="none", label="manual")
    a5.set_xlabel("time in culture (h)")
    a5.set_ylabel("oolemma equivalent radius (µm)")
    a5.set_title(f"E  movo_{movie_pick}:  radius over time", loc="left", pad=10)
    a5.grid(axis="y")
    handles = [Line2D([], [], color=c, lw=2 if k != "circle" else 1, label=lab) for k, lab, c, _ in METHODS
               if k != "track"] + [Line2D([], [], marker="o", ms=5, mfc=SURF, mec=INK, ls="none",
                                          label="manual mask")]
    a5.legend(handles=handles, fontsize=7.2, loc="upper right", ncol=1, columnspacing=1.0)
    # F: population
    a6 = fig_.add_subplot(gs[1, 4:6])
    tb = np.arange(0, 20 + 1e-9, 0.25)
    R = np.full((len(movies), len(tb)), np.nan)
    for i, f in enumerate(sorted(glob.glob(os.path.join(WORK, "movo_*.npz")))):
        z = np.load(f)
        R[i] = np.interp(tb, z["t_h"], series(z, key)["r_um"], right=np.nan)
    ok = np.sum(~np.isnan(R), 0) >= max(3, int(0.02 * len(movies)))
    a6.fill_between(tb[ok], np.nanpercentile(R[:, ok], 25, 0), np.nanpercentile(R[:, ok], 75, 0),
                    color=C_TEMP, alpha=0.18, lw=0, label="IQR across movies")
    a6.plot(tb[ok], np.nanmedian(R[:, ok], 0), color=C_TEMP, lw=2.2, label="median")
    a6.set_xlabel("time in culture (h)")
    a6.set_ylabel("equivalent radius (µm)")
    a6.set_title(f"F  Population, {len(movies)} movies (4-D contour)", loc="left", pad=10)
    a6.grid(axis="y")
    t_ok, med_r = tb[ok], np.nanmedian(R[:, ok], 0)
    print(f"[pop] median radius {med_r[0]:.2f} um at {t_ok[0]:.1f} h -> {np.interp(2.5, t_ok, med_r):.2f} at 2.5 h -> "
          f"{np.interp(7.5, t_ok, med_r):.2f} at 7.5 h -> {med_r[-1]:.2f} at {t_ok[-1]:.1f} h "
          f"(IQR at the end {np.nanpercentile(R[:, ok][:, -1], 25):.2f}-{np.nanpercentile(R[:, ok][:, -1], 75):.2f})")
    a6.legend(fontsize=8, loc="lower left")
    a6.text(0.98, 0.95, "traces end at different times\n(culture stops at metaphase II)",
            transform=a6.transAxes, ha="right", va="top", fontsize=7.5, color=MUTED)
    # D: example frames
    axd = [fig_.add_subplot(gs[2, j]) for j in range(6)]
    example_panel(axd, zp, lam_star, movie_pick, n=6)
    fig_.text(0.055, 0.505, f"D  movo_{movie_pick}:  manual oolemma (black)   independent fit (orange)   "
              f"4-D fit (aqua)", fontsize=10, color=INK, va="bottom")
    # G: the transients of the radius trace -- an event detector, not a measurement of the shape:
    # at the first polar body the oolemma folds around a small body that a K = 6 contour cannot
    # follow, and whenever the oocyte changes its apposition to the zona the two rings compete
    # (f1d_dip_qc.py: on inspection the contour is off the membrane during the large dips)
    a7 = fig_.add_subplot(gs[3, 0:3])
    has = movies.pbe_dip_t.notna()
    det = movies[has & (movies.pbe_dip >= PBE_MIN)].copy()
    det["exc"] = det.dip_gap > GAP_RING
    cons_, exc_ = det[~det.exc], det[det.exc]
    a7.scatter(cons_.pbe_dip_t, cons_.pbe_dip, s=16, facecolors=C_TEMP, edgecolors="none", alpha=0.9,
               label=f"ring-consistent  (n = {len(cons_)})")
    a7.scatter(exc_.pbe_dip_t, exc_.pbe_dip, s=24, facecolors="none", edgecolors=C_TEMP, lw=1.1,
               label=f"contour excursion  (n = {len(exc_)})")
    a7.axvspan(7.5, 10.0, color=BAND, lw=0)
    a7.set_ylim(-0.25, 7.4)
    a7.set_xlabel("time of the largest transient dip of the radius (h)")
    a7.set_ylabel("dip depth (µm)")
    a7.set_title("G  Transients of the membrane trace   ·   shaded: published window for the first "
                 "polar body (NEBD + 7.5-10 h)", loc="left")
    a7.grid(axis="y")
    a7.legend(fontsize=8, loc="upper left")
    a8 = fig_.add_subplot(gs[3, 3:6])
    ax_ = a8
    bins = np.arange(0, 20.5, 1.0)
    ax_.hist(movies.pbe_dip_t.dropna(), bins=bins, color=GREY, alpha=0.35, lw=0,
             label=f"all movies with a dip read-out  (n = {int(has.sum())})")
    ax_.hist([cons_.pbe_dip_t.dropna(), exc_.pbe_dip_t.dropna()], bins=bins, stacked=True,
             color=[C_TEMP, "#9fdcbe"], lw=0, label=["ring-consistent", "contour excursion"])
    ax_.axvspan(7.5, 10.0, color=BAND, lw=0)
    if len(det):
        q1, md, q3 = np.percentile(det.pbe_dip_t.dropna(), [25, 50, 75])
        c1, cm, c3 = np.percentile(cons_.pbe_dip_t.dropna(), [25, 50, 75])
        lv = cons_.pbe_level.dropna()
        ax_.text(0.98, 0.95, f"dip $\\geq$ {PBE_MIN} µm in {len(det)} of {len(movies)} movies "
                 f"({len(det) / len(movies) * 100:.0f} %)\ntime: median {md:.1f} h  (IQR {q1:.1f}-{q3:.1f})"
                 f"   ·   before 5.5 h: {int((det.pbe_dip_t < 5.5).sum())}\n"
                 f"ring-consistent ones: median {cm:.1f} h  (IQR {c1:.1f}-{c3:.1f}), "
                 f"{(cons_.pbe_dip_t.between(7.5, 10)).mean() * 100:.0f} % inside the shaded window\n"
                 + (f"radius before minus after the transient: median {lv.median():+.2f} µm" if len(lv) else ""),
                 transform=ax_.transAxes, ha="right", va="top", fontsize=8, color=INK2)
        print(f"[pbe] dip >= {PBE_MIN} um in {len(det)} of {len(movies)} movies; time median {md:.1f} h "
              f"(IQR {q1:.1f}-{q3:.1f}); before 5.5 h: {int((det.pbe_dip_t < 5.5).sum())}; in 7.5-10 h: "
              f"{int(det.pbe_dip_t.between(7.5, 10).sum())} ({det.pbe_dip_t.between(7.5, 10).mean() * 100:.0f} %)")
        print(f"[pbe] ring-consistent {len(cons_)} (time median {cm:.1f} h, IQR {c1:.1f}-{c3:.1f})  "
              f"excursions {len(exc_)} (time median {exc_.pbe_dip_t.median():.1f} h); level change across "
              f"the transient, consistent ones: median {lv.median():+.2f} um (IQR "
              f"{np.percentile(lv, 25):+.2f} .. {np.percentile(lv, 75):+.2f})")
        mc = cons_[cons_.pbe_dip_t.between(7.5, 10.5) & cons_.pbe_level.notna()]
        print(f"[pbe] ring-consistent transients inside the window: n = {len(mc)}, level change median "
              f"{mc.pbe_level.median():+.2f} um (IQR {mc.pbe_level.quantile(.25):+.2f} .. "
              f"{mc.pbe_level.quantile(.75):+.2f}); a polar body of r_pb um takes 100 (r_pb / 34.5)^2 % "
              f"of the oocyte area: r_pb 4 -> {100 * (4 / 34.5) ** 2:.1f} %, 5 -> {100 * (5 / 34.5) ** 2:.1f} % "
              f"of the radius")
    ax_.set_xlabel("time (h)")
    ax_.set_ylabel("movies")
    ax_.set_title("G'  When they happen", loc="left")
    ax_.grid(axis="y")
    ax_.legend(fontsize=8, loc="upper left")
    fig_.text(0.055, 0.988, "step-F1d  4-D membrane tracking, zero-shot, on the Oocytor maturation movies",
              ha="left", va="top", fontsize=13, color=INK)
    fig_.text(0.055, 0.963, f"{len(movies)} movies  ·  F1c Helfrich-Fourier membrane on every frame, "
              f"coupled in time with $\\lambda_T$ = {lam_star:g}  ·  ground truth: manual oolemma masks "
              f"mapped into {int(len(gt)):,} frames", ha="left", va="top", fontsize=9, color=INK2)
    out = os.path.join(RES, "step_f1d_oocytor_movies.png")
    os.makedirs(RES, exist_ok=True)
    fig_.savefig(out, bbox_inches="tight")
    plt.close(fig_)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--movie", type=int, default=0, help="example movie (default: a typical one)")
    args = ap.parse_args()
    cp = os.path.join(WORK, "chosen.txt")
    lam_star = float(open(cp).read().split()[0]) if os.path.exists(cp) else 0.0
    movies, gt = load_final(lam_star)
    movies.to_csv(os.path.join(WORK, "summary_movies.csv"), index=False)
    gt.to_csv(os.path.join(WORK, "summary_gt.csv"), index=False)
    lam = lam_table()
    print(f"[agg] {len(movies)} movies; {len(gt)} masked frames on {gt.movie.nunique()} movies; "
          f"lambda_T = {lam_star:g}")
    for key, lab, _, _ in METHODS:
        v = gt[f"iou_{key}"]
        print(f"[agg] IoU {lab:36s} median {v.median():.4f}  mean {v.mean():.4f}  "
              f"fail {(v < FAIL_IOU).mean() * 100:.2f}%")
    for key, lab, _, _ in METHODS:
        print(f"[agg] jitter {lab:36s} radius {movies[f'jit1_{key}'].median():.0f} nm/frame   "
              f"centre {movies[f'jitc_{key}'].median():.0f} nm/frame")
    if args.movie:
        pick = args.movie
    else:                              # a TYPICAL movie, not the one with most masks (that one is
        g = gt.groupby("movie").agg(n=("iou_temp", "size"), med=("iou_temp", "median"))   # a mess)
        cand = g[g.n >= 50]
        pick = int((cand.med - gt.iou_temp.median()).abs().idxmin())
        print(f"[agg] example movie movo_{pick}: {int(g.loc[pick, 'n'])} masked frames, 4-D IoU median "
              f"{g.loc[pick, 'med']:.3f} (population median {gt.iou_temp.median():.3f}); most masks: movo_"
              f"{int(g.n.idxmax())} ({int(g.n.max())} frames, 4-D IoU median {g.med.min():.3f})")
    print(fig(movies, gt, lam, pick, lam_star))


if __name__ == "__main__":
    main()
