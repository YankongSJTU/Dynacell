#!/usr/bin/env python
"""step_f1c_oocytor_seg.py -- Tier-1 EXTERNAL validation: oolemma segmentation against the
Oocytor manual masks (Letort 2022; mouse / human / sea urchin; single-plane transmitted light).

Why this is the L1 test: the Nantes pipeline's first stage is the 2-D silhouette (embryo_mask);
SFF / SDF / tension all live inside it. Oocytor gives 8.5k out-of-domain crops with manual
oolemma contours and real distractors (zona pellucida, corona cells, holding pipette, debris).

Imaging physics used: the oolemma is a refractive-index step -> a closed GRADIENT RING in
brightfield / DIC / Hoffman (probe_f1c_cues.png).  Cytoplasmic texture is NOT a reliable cue.

L1-2D model = Helfrich-regularised Fourier membrane on the edge field
    detection : ring matched filter (soft Hough): mean edge strength along the ring x a unimodal
                log-radius prior -- the crop is centred on the oocyte, so much smaller rings are
                debris / polar bodies and much larger ones the holding-pipette wall -> (c, r0)
    contour   : r(theta) = r0 * exp(0.7 tanh( sum_k a_k cos kθ + b_k sin kθ ))   closed, star-shaped
    data      : ridge energy sampled along the contour, coarse-to-fine:
                mean_theta [ Es(p) - 0.5 (Es(p_outward) + Es(p_inward)) ],  Es = G_sigma * |grad I|
    bending   : lam_b * sum_k (k^2 - 1)^2 (a_k^2 + b_k^2) / sum_k (k^2 - 1)^2
                = second-order Helfrich bending energy of a near-circular membrane
                  (translation k=1 and inflation k=0 are rigid / zero-energy modes)
Ablations: circle   = ring-matched-filter disk, no refinement (classic "Hough circle")
           free     = K harmonics, lam_b = 0 (no bending rigidity)
           helfrich = K harmonics, lam_b > 0
Baselines: v0   = Nantes-pipeline embryo_mask, verbatim (texture > p55 + largest CC)
           Otsu = Otsu on smoothed intensity + fill holes + largest CC
Protocol : the benchmark's own split.  DEV  = Oocytor train splits (human/clin1, human/clin2,
           mouse/exp1, mouse/exp2, sea_urchin/train; n = 7,250) -> detector size prior, K, lam_b.
           TEST = the five *_test splits (n = 1,152), never touched during tuning.
           (An earlier protocol with dev = mouse/exp1 only passed human/clin1 and sea urchin
           zero-shot but failed human/clin2 88 % of the time: the monotone large-ring preference
           locks onto the holding-pipette wall.  A dev split must contain every distractor.)

Outputs: results/step_f1c_oocytor_{metrics,qualitative}.png, work/f1c/*.csv|npz

Run: CUDA_VISIBLE_DEVICES=2 bash -ic "python -I scripts/step_f1c_oocytor_seg.py [--fig-only] [--remetrics] [--limit N]
"""
import argparse
import csv
import glob
import math
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import (binary_erosion, binary_fill_holes, distance_transform_edt,
                           gaussian_filter, label, uniform_filter)
from scipy.signal import fftconvolve
from scipy.stats import wilcoxon
from skimage.filters import threshold_otsu
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = "/data1/TumorGroup/DATA/4d_foundation/oocytor/SegmentationCortex"
PROJ = os.path.expanduser("~/projects/4dcell")
WORK = os.path.join(PROJ, "work", "f1c")
CACHE = "/dev/shm/f1c_cache"                     # tmpfs cache (rebuilt if missing)
RES = os.path.join(PROJ, "results")
CSV_PATH = os.path.join(WORK, "oocytor_seg_metrics.csv")

DEV_SPLITS = [("human", "clin1"), ("human", "clin2"), ("mouse", "exp1"), ("mouse", "exp2"),
              ("sea_urchin", "train")]
SPLITS = [("human", "clin1"), ("human", "clin1_test"), ("human", "clin2"), ("human", "clin2_test"),
          ("mouse", "exp1"), ("mouse", "exp1_test"), ("mouse", "exp2"), ("mouse", "exp2_test"),
          ("sea_urchin", "train"), ("sea_urchin", "test")]
SPECIES = [("human", "human oocyte"), ("mouse", "mouse oocyte"), ("sea_urchin", "sea urchin egg")]

V0_WIN = 15                    # v0 incumbent window, verbatim
# ring matched filter size prior, chosen on the DEV splits (probe_f1c_detect_dev.py, n = 7,250):
#   unimodal in log-radius  exp(-0.5 (ln(r / (RHO m)) / SIG_R)^2),  m = min(h, w)
#   (the crop is centred on the oocyte: much smaller rings are debris / polar bodies, much larger
#   ones are the holding-pipette wall).  Mean IoU | failure:  uni 0.31/0.5  0.871 | 1.6 %
#   vs monotone large-ring preference beta=1  0.818 | 9.0 % (87 % failures on human/clin2)
#   vs no prior 0.829 | 9.9 %.  rmin = 0.17 ~ 0.7 x dev 1st percentile of the oolemma radius.
R_FRAC = (0.17, 0.46)          # radius range as a fraction of min(h, w)
RHO, SIG_R = 0.31, 0.5
N_RADII = 12
EDGE_SIG = 2.0
NTH = 180
STAGES = [(10.0, 100, 0.5, 0.010), (5.0, 100, 0.3, 0.006), (2.5, 100, 0.15, 0.003)]  # sigma, iters, lr_c, lr_s
DEV_K = [0, 2, 4, 6, 8, 12]
DEV_LAM = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
DEV_N = 240                     # dev-grid images, stratified over the five train splits
FAIL_IOU = 0.5

# ---- palette (dataviz skill: slots 1-3 validated all-pairs; baselines de-emphasised greys)
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BAND = "#f0efec"
C_CIRC, C_FREE, C_HELF = "#2a78d6", "#eb6834", "#1baf7a"
METHODS = [  # key, label, colour, marker, dodge
    ("v0", "v0 heuristic (Nantes pipeline)", INK2, "v", -2),
    ("otsu", "Otsu intensity + largest CC", "#a3a19a", "^", -1),
    ("circle", "ring matched filter (circle)", C_CIRC, "o", 0),
    ("free", "Fourier membrane, no bending", C_FREE, "s", 1),
    ("helfrich", "Fourier membrane + Helfrich", C_HELF, "D", 2),
]
MCOL = {k: c for k, _, c, _, _ in METHODS}
SHORT = {"v0": "v0 heuristic", "otsu": "Otsu + CC", "circle": "circle",
         "free": "no bending", "helfrich": "+ Helfrich"}


# ============================== enumeration + CPU stage ==============================
def enumerate_pairs():
    recs = []
    for sp, split in SPLITS:
        ip, mp = os.path.join(ROOT, sp, split, "input"), os.path.join(ROOT, sp, split, "mask")
        masks = {os.path.basename(p) for p in glob.glob(os.path.join(mp, "*.png"))}
        for p in sorted(glob.glob(os.path.join(ip, "*.png"))):
            if os.path.basename(p) in masks:
                recs.append((sp, split, p, os.path.join(mp, os.path.basename(p))))
    return recs


def pack(m):
    return np.packbits(m.ravel())


def unpack(b, n):
    """packed bits -> first n pixels as bool"""
    return np.unpackbits(b)[:n].astype(bool)


def largest_cc(m):
    lab, n = label(m)
    if n > 1:
        s = np.bincount(lab.ravel())
        s[0] = 0
        m = lab == s.argmax()
    return m


def edge_field(im):
    g = gaussian_filter(im, EDGE_SIG)
    e = np.hypot(gaussian_filter(g, 1.0, order=(1, 0)), gaussian_filter(g, 1.0, order=(0, 1)))
    e /= max(np.percentile(e, 99.5), 1e-6)
    return np.clip(e, 0, 1)


def ring_matched_filter(E):
    """soft Hough: (cy, cx, r) of the strongest full gradient ring at cell-scale radii.
    score = mean edge strength along the ring x unimodal log-radius prior (see RHO / SIG_R)"""
    h, w = E.shape
    rmin, rmax = R_FRAC[0] * min(h, w), R_FRAC[1] * min(h, w)
    Es = gaussian_filter(E, 1.5)
    R = int(math.ceil(rmax)) + 3
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(yy, xx)
    radii = np.geomspace(rmin, rmax, N_RADII)
    S, IY, IX = [], [], []
    for r in radii:
        K = np.exp(-0.5 * ((rr - r) / 1.2) ** 2)
        K /= K.sum()
        C = fftconvolve(Es, K, mode="same")
        iy, ix = np.unravel_index(int(np.argmax(C)), C.shape)
        S.append(C[iy, ix])
        IY.append(iy)
        IX.append(ix)
    S, IY, IX = np.array(S), np.array(IY), np.array(IX)
    prior = np.exp(-0.5 * (np.log(radii / (RHO * min(h, w))) / SIG_R) ** 2)
    j = int(np.argmax(S * prior))
    r = radii[j]
    if 0 < j < len(radii) - 1:                       # parabolic radius interpolation
        s0, s1, s2 = np.log(S[j - 1] + 1e-9), np.log(S[j] + 1e-9), np.log(S[j + 1] + 1e-9)
        den = s0 - 2 * s1 + s2
        if den < -1e-12:
            off = float(np.clip(0.5 * (s0 - s2) / den, -1, 1))
            r = r * math.exp(off * math.log(radii[1] / radii[0]))
    return float(IY[j]), float(IX[j]), float(r)


def disk(shape, cy, cx, r):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.hypot(yy - cy, xx - cx) <= r


def prep_one(rec):
    sp, split, ip, mp = rec
    out = os.path.join(CACHE, f"{sp}__{split}__{os.path.basename(ip)}.npz")
    if os.path.exists(out):
        return out
    im = np.asarray(Image.open(ip))
    if im.ndim == 3:
        im = im[..., :3].astype(np.float32).mean(-1)
    im = im.astype(np.float32) / 255.0
    gt = np.asarray(Image.open(mp)) > 127
    if gt.shape != im.shape[:2]:                       # archive has a few mis-paired crops
        gt = np.zeros(im.shape[:2], bool)
    # v0 incumbent, verbatim from step_f1_sdf.embryo_mask
    tex = uniform_filter(im ** 2, V0_WIN) - uniform_filter(im, V0_WIN) ** 2
    v0 = binary_fill_holes(tex > np.percentile(tex, 55))
    v0 = binary_fill_holes(largest_cc(v0))
    # Otsu on smoothed intensity: keep whichever connected class is nearer the image centre
    sm = gaussian_filter(im, 3.0)
    fg = sm > threshold_otsu(sm)
    if fg.mean() > 0.5:
        fg = ~fg
    ot = binary_fill_holes(largest_cc(binary_fill_holes(fg)))
    # edge field + ring matched filter
    E = edge_field(im)
    cy, cx, r = ring_matched_filter(E)
    np.savez_compressed(out, E=(E * 255).astype(np.uint8), gt=pack(gt), v0=pack(v0), ot=pack(ot),
                        circ=pack(disk(gt.shape, cy, cx, r)), init=np.array([cy, cx, r], np.float32))
    return out


def metrics_one(job):
    """pred, gt: 2-D bool arrays (EDT must see the 2-D lattice)"""
    pred, gt, diag = job
    uni = np.logical_or(pred, gt).sum()
    iou = float(np.logical_and(pred, gt).sum() / uni) if uni else 0.0
    if pred.sum() == 0 or pred.all():
        return iou, diag, diag
    bp = pred ^ binary_erosion(pred)
    bg = gt ^ binary_erosion(gt)
    d2g = distance_transform_edt(~bg)
    d2p = distance_transform_edt(~bp)
    mad = 0.5 * (float(d2g[bp].mean()) + float(d2p[bg].mean()))
    hd = max(float(np.percentile(d2g[bp], 95)), float(np.percentile(d2p[bg], 95)))
    return iou, mad, hd


# ============================== GPU stage ============================================
def gblur(x, sigma):
    """separable Gaussian blur, x (B,1,H,W)"""
    k = int(6 * sigma + 1)
    t = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    g = torch.exp(-0.5 * (t / sigma) ** 2)
    g = (g / g.sum())
    C = x.shape[1]
    x = F.conv2d(x, g.view(1, 1, 1, k).expand(C, 1, 1, k), padding=(0, k // 2), groups=C)
    return F.conv2d(x, g.view(1, 1, k, 1).expand(C, 1, k, 1), padding=(k // 2, 0), groups=C)


def trig_bank(K, nth, dev):
    th = torch.arange(nth, device=dev, dtype=torch.float32) * (2 * math.pi / nth)
    c1, s1 = torch.cos(th), torch.sin(th)
    ck = torch.empty(K, nth, device=dev)
    sk = torch.empty(K, nth, device=dev)
    c, s = c1, s1
    for k in range(K):
        ck[k], sk[k] = c, s
        c, s = c * c1 - s * s1, c * s1 + s * c1
    return c1, s1, ck, sk


def refine(E, hw, c0, r0, K, lam_b):
    """E (B,1,H,W) cuda, zero-padded; hw (B,2) true (h,w); c0 (B,2) init (y,x); r0 (B,).
    Helfrich Fourier membrane on the ridge energy. -> list of packed preds"""
    B = E.shape[0]
    dev = E.device
    c1, s1, ck, sk = trig_bank(K, NTH, dev)
    kk = torch.arange(1, K + 1, device=dev, dtype=torch.float32)
    w = (kk ** 2 - 1.0) ** 2
    cx = c0[:, 1].clone().requires_grad_(True)
    cy = c0[:, 0].clone().requires_grad_(True)
    lr0 = torch.log(r0).clone().requires_grad_(True)
    a = torch.zeros(B, K, device=dev, requires_grad=True)
    b = torch.zeros(B, K, device=dev, requires_grad=True)
    wt = torch.tensor(w.tolist(), device=dev)

    def curve(dr=0.0):
        g = (a[:, :, None] * ck[None] + b[:, :, None] * sk[None]).sum(1)       # (B,nth)
        r = torch.exp(lr0)[:, None] * torch.exp(0.7 * torch.tanh(g)) + dr
        return cx[:, None] + r * c1[None], cy[:, None] + r * s1[None]

    def sample(Es, x, y):
        # grid_sample coordinates are relative to the PADDED canvas (B,1,H,W)
        Hc, Wc = Es.shape[2], Es.shape[3]
        gx = 2 * x / (Wc - 1) - 1
        gy = 2 * y / (Hc - 1) - 1
        grid = torch.stack([gx, gy], -1).unsqueeze(1)                          # (B,nth,1,2)
        return F.grid_sample(Es, grid, mode="bilinear", padding_mode="zeros",
                             align_corners=True).reshape(B, NTH)

    Es = E
    for sigma, iters, lr_c, lr_s in STAGES:
        Es = gblur(E, sigma)
        d = 1.5 * sigma
        opt = torch.optim.Adam([{"params": [cx, cy], "lr": lr_c},
                                {"params": [lr0, a, b], "lr": lr_s}])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda it: 0.1 + 0.45 * (1 + math.cos(math.pi * it / iters)))
        for _ in range(iters):
            opt.zero_grad()
            x, y = curve()
            xp, yp = curve(d)
            xm, ym = curve(-d)
            ridge = sample(Es, x, y) - 0.5 * (sample(Es, xp, yp) + sample(Es, xm, ym))
            loss = -ridge.mean()
            if lam_b > 0:
                loss = loss + lam_b * ((wt[None] * (a * a + b * b)).sum(1) / wt.sum()).mean()
            loss.backward()
            opt.step()
            sched.step()
    # ---- rasterise the final contour on the pixel grid -------------------------
    with torch.no_grad():
        preds = []
        for i in range(B):
            h, w_ = int(hw[i, 0]), int(hw[i, 1])
            yy = torch.arange(h, device=dev, dtype=torch.float32)[:, None] - cy[i]
            xx = torch.arange(w_, device=dev, dtype=torch.float32)[None, :] - cx[i]
            rho = torch.sqrt(yy * yy + xx * xx)
            if K > 0:
                th = torch.atan2(yy, xx)
                cc, ss = torch.cos(th), torch.sin(th)
                gg = torch.zeros_like(rho)
                c, s = cc, ss
                for k in range(K):
                    gg = gg + a[i, k] * c + b[i, k] * s
                    c, s = c * cc - s * ss, c * ss + s * cc
                r = torch.exp(lr0[i]) * torch.exp(0.7 * torch.tanh(gg))
            else:
                r = torch.exp(lr0[i]) * torch.ones_like(rho)
            preds.append(pack((rho < r).cpu().numpy()))
    return preds


def load_batch(items):
    """items: list of (sp, split, stem, cache_path) -> cuda tensors + raw arrays"""
    arrs = [np.load(p) for _, _, _, p in items]
    H = max(x["E"].shape[0] for x in arrs)
    W = max(x["E"].shape[1] for x in arrs)
    B = len(arrs)
    E = np.zeros((B, H, W), np.float32)
    valid = np.zeros((B, H, W), bool)
    hw = np.zeros((B, 2), np.int64)
    c0 = np.zeros((B, 2), np.float32)
    r0 = np.zeros(B, np.float32)
    for i, x in enumerate(arrs):
        h, w = x["E"].shape
        E[i, :h, :w] = x["E"].astype(np.float32) / 255.0
        valid[i, :h, :w] = True
        hw[i] = (h, w)
        c0[i] = x["init"][:2]
        r0[i] = x["init"][2]
    return (torch.from_numpy(E).cuda().unsqueeze(1), torch.from_numpy(valid).cuda(),
            torch.from_numpy(hw).cuda(), torch.from_numpy(c0).cuda(),
            torch.from_numpy(r0).cuda(), arrs)


# ============================== figures =============================================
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


def skey(sp, split):
    return f"{sp}/{split}"


def dotplot(ax, df, col, splits, title, ylab, log=False, stat="median", label_vals=False):
    dev_i = [i for i, s in enumerate(splits) if s in DEV_SPLITS]
    for i in dev_i:
        ax.axvspan(i - 0.5, i + 0.5, color=BAND, zorder=0, lw=0)
    for i in range(1, len(splits)):
        if splits[i][0] != splits[i - 1][0]:
            ax.axvline(i - 0.5, color=AXIS, lw=0.8, zorder=1)
    for i, (sp, split) in enumerate(splits):
        base = df.key == skey(sp, split)
        for key, _, c, mk, dg in METHODS:
            v = df.loc[base & (df.method == key), col].values
            if len(v) == 0:
                continue
            x = i + dg * 0.17
            if stat == "median":
                med, q1, q3 = np.median(v), np.percentile(v, 25), np.percentile(v, 75)
                ax.plot([x, x], [q1, q3], color=c, lw=1.0, alpha=0.6,
                        solid_capstyle="round", zorder=2)
            else:
                med = float(np.mean(v))
            ax.plot(x, med, marker=mk, ms=6.5, mfc=c, mec=SURF, mew=1.1, ls="none", zorder=3)
            if label_vals and key == "helfrich":
                ax.annotate(f"{med:.3f}" if col == "iou" else f"{med:.1f}", (x, med),
                            xytext=(0, 8), textcoords="offset points", ha="center",
                            fontsize=6.5, color=INK2)
    if log:
        ax.set_yscale("log")
    ax.set_xticks(range(len(splits)), [s for _, s in splits], rotation=40, ha="right", fontsize=7.5)
    ax.set_xlim(-0.6, len(splits) - 0.4)
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", pad=20)
    ax.grid(axis="y")
    for sp, lab in SPECIES:
        idx = [i for i, (s, _) in enumerate(splits) if s == sp]
        ax.text(np.mean(idx), 1.045, lab, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8.5, color=INK2)
    for i in dev_i:
        ax.text(i, 0.985, "dev", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color=MUTED, style="italic")


def dumbbell(ax, df, splits):
    rows = [s for s in splits if s not in DEV_SPLITS]
    for i, (sp, split) in enumerate(rows[::-1]):
        base = df.key == skey(sp, split)
        m0 = float(df.loc[base & (df.method == "free"), "iou"].median())
        m1 = float(df.loc[base & (df.method == "helfrich"), "iou"].median())
        ax.plot([m0, m1], [i, i], color=AXIS, lw=1.2, zorder=1, solid_capstyle="round")
        ax.plot(m0, i, marker="s", ms=6.5, mfc=C_FREE, mec=SURF, mew=1.1, ls="none", zorder=3)
        ax.plot(m1, i, marker="D", ms=6.5, mfc=C_HELF, mec=SURF, mew=1.1, ls="none", zorder=3)
        ax.annotate(f"{m1 - m0:+.3f}", (max(m0, m1), i), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(rows)), [s for _, s in rows], fontsize=7.5)
    ax.set_xlim(0.5, 1.0)
    ax.grid(axis="x")
    ax.set_xlabel("median IoU")
    ax.set_title("Adding bending rigidity:  no-bending → Helfrich", loc="left", fontsize=9.5)


def heatmap(ax, grid, chosen):
    Ks, Ls = DEV_K, DEV_LAM
    M = np.full((len(Ks), len(Ls)), np.nan)
    for (k, l), v in grid.items():
        M[Ks.index(k), Ls.index(l)] = v
    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
    cmap.set_bad(SURF)
    body = M[1:][~np.isnan(M[1:])]                    # K=0 row is a reference, not part of the scale
    lo, hi = float(body.min()) - 0.0015, float(body.max()) + 0.0005
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, aspect="auto", vmin=lo, vmax=hi)
    for i, k in enumerate(Ks):
        for j, l in enumerate(Ls):
            if np.isnan(M[i, j]):
                continue
            dark = (M[i, j] - lo) / max(hi - lo, 1e-9) > 0.55
            ax.text(j, i, f"{M[i, j]:.4f}", ha="center", va="center", fontsize=7,
                    color=SURF if dark else INK)
    i, j = Ks.index(chosen[0]), Ls.index(chosen[1])
    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.8))
    ax.set_xticks(range(len(Ls)), ["0" if l == 0 else f"{l:g}" for l in Ls])
    ax.set_xlabel("bending weight  $\\lambda_B$")
    ax.set_yticks(range(len(Ks)), [str(k) for k in Ks])
    ax.set_ylabel("harmonics K")
    ax.set_title("Dev grid (Oocytor train splits, n=%d): mean IoU" % DEV_N, loc="left", fontsize=9.5)
    ax.set_xticks(np.arange(-0.5, len(Ls), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(Ks), 1), minor=True)
    ax.grid(which="minor", color=SURF, lw=1.5)
    ax.tick_params(which="minor", length=0)


def summary_table(ax, df, stats):
    test = ~df.key.isin([skey(*s) for s in DEV_SPLITS])
    cols = ["human", "mouse", "sea_urchin"]
    labs = ["human oocyte", "mouse oocyte", "sea urchin egg"]
    n = {c: int((test & (df.sp == c) & (df.method == "helfrich")).sum()) for c in cols}
    cell_txt = []
    for key, lab, c, _, _ in METHODS:
        row = [lab]
        for cc in cols:
            v = df.loc[test & (df.sp == cc) & (df.method == key), "iou"].values
            row.append(f"{np.median(v):.3f}  [{np.percentile(v, 25):.2f}, {np.percentile(v, 75):.2f}]")
        for cc in cols:
            v = df.loc[test & (df.sp == cc) & (df.method == key), "iou"].values
            row.append(f"{(v < FAIL_IOU).mean() * 100:.1f}")
        for cc in cols:
            v = df.loc[test & (df.sp == cc) & (df.method == key), "mad_px"].values
            row.append(f"{np.median(v):.1f}")
        cell_txt.append(row)
    col_lab = ["method"] + [f"IoU [IQR]\n{labs[i].split()[0]}" for i, c in enumerate(cols)] \
        + [f"fail %\n{labs[i].split()[0]}" for i, c in enumerate(cols)] \
        + [f"MAD px\n{labs[i].split()[0]}" for i, c in enumerate(cols)]
    t = ax.table(cellText=cell_txt, colLabels=col_lab, cellLoc="center", loc="upper center",
                 bbox=(0.0, 0.33, 1.0, 0.60),
                 colWidths=[0.21, 0.115, 0.115, 0.105, 0.08, 0.08, 0.08, 0.07, 0.07, 0.07])
    t.auto_set_font_size(False)
    t.set_fontsize(7.0)
    for (r, cc), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(BAND)
            cell.set_text_props(color=INK2, fontsize=6.8)
        if r > 0 and cc == 0:
            cell.set_text_props(ha="left", color=INK2)
    ax.text(0.0, 0.99, "Held-out test splits (Oocytor *_test)   median over images   ·   "
            f"human n={n['human']}   mouse n={n['mouse']}   sea urchin n={n['sea_urchin']}   ·   "
            f"MAD = symmetric mean boundary distance   ·   fail = IoU < {FAIL_IOU}",
            transform=ax.transAxes, fontsize=9.0, color=INK, va="top")
    h = df[df.method == "helfrich"]
    hv = df[df.method == "v0"]
    ax.text(0.0, 0.255,
            "All {:,} images (train + test):  Helfrich median IoU {}   fail {:.1f}%   MAD {:.1f} px        "
            "v0 median IoU {}   fail {:.1f}%   MAD {:.1f} px".format(
                len(h), f"{h.iou.median():.3f}", (h.iou < FAIL_IOU).mean() * 100, h.mad_px.median(),
                f"{hv.iou.median():.3f}", (hv.iou < FAIL_IOU).mean() * 100, hv.mad_px.median()),
            transform=ax.transAxes, fontsize=7.8, color=INK2, va="top")
    s0 = stats[0]
    ax.text(0.0, 0.185,
            f"Paired per image, test (n = {s0['n']:,}):   "
            + "      ".join(f"{s['name']}:  median ΔIoU {s['dmed']:+.4f}" for s in stats),
            transform=ax.transAxes, fontsize=7.8, color=INK2, va="top")
    ax.text(0.0, 0.115,
            f"Bending rigidity is a tail effect:  vs no bending, IoU is higher by > 0.01 in "
            f"{s0['win'] * 100:.1f}% of test images and lower by > 0.01 in {s0['lose'] * 100:.1f}%  "
            f"(Wilcoxon p = {s0['p']:.1e}).",
            transform=ax.transAxes, fontsize=7.8, color=INK2, va="top")
    ax.text(0.0, 0.045, "A pixel is 0.227 µm on the mouse crops if they are at the native movie scale "
            "(no resolution tag in the files); human crops are at an unknown, coarser scale.",
            transform=ax.transAxes, fontsize=7.2, color=MUTED, va="top", style="italic")


def paired_stats(df):
    test = ~df.key.isin([skey(*s) for s in DEV_SPLITS])
    piv = df[test].pivot_table(index=["sp", "split", "stem"], columns="method", values="iou")
    out = []
    for a in ("free", "circle", "otsu", "v0"):
        d = (piv["helfrich"] - piv[a]).dropna()
        p = float(wilcoxon(d, zero_method="wilcox").pvalue) if (d != 0).any() else 1.0
        out.append(dict(name=f"Helfrich − {SHORT[a]}", dmed=float(np.median(d)), p=p, n=int(len(d)),
                        win=float((d > 0.01).mean()), lose=float((d < -0.01).mean())))
    return out


def fig_metrics(df, dev_grid, chosen, stats):
    style()
    splits = SPLITS
    test = ~df.key.isin([skey(*s) for s in DEV_SPLITS])
    fig = plt.figure(figsize=(17, 11.8))
    gs = fig.add_gridspec(3, 3, hspace=0.70, wspace=0.27, height_ratios=[1, 1, 1.05],
                          left=0.055, right=0.985, top=0.875, bottom=0.075)
    a1 = fig.add_subplot(gs[0, 0:2])
    dotplot(a1, df, "iou", splits, "Oolemma IoU   (dot = median over images, bar = IQR)",
            "IoU", label_vals=True)
    a1.set_ylim(0, 1.0)
    a2 = fig.add_subplot(gs[0, 2])
    dotplot(a2, df, "mad_px", splits, "Boundary distance", "MAD (px, log scale)", log=True)
    fail = df.assign(fail=(df.iou < FAIL_IOU).astype(float))
    a3 = fig.add_subplot(gs[1, 0:2])
    dotplot(a3, fail, "fail", splits, f"Failure rate   (IoU < {FAIL_IOU}; dot = share of images)",
            "share of images", stat="mean")
    a3.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a4 = fig.add_subplot(gs[1, 2])
    dumbbell(a4, df, splits)
    a5 = fig.add_subplot(gs[2, 0])
    heatmap(a5, dev_grid, chosen)
    a6 = fig.add_subplot(gs[2, 1:3])
    a6.axis("off")
    summary_table(a6, df, stats)
    handles = [Line2D([], [], marker=mk, ms=7, mfc=c, mec=SURF, mew=1.1, ls="none", label=lab)
               for _, lab, c, mk, _ in METHODS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.940), ncol=5,
               columnspacing=1.8, handletextpad=0.3, fontsize=9)
    n_test = int(test.sum() / len(METHODS))
    fig.text(0.055, 0.988, f"step-F1c  Tier-1 external validation on Oocytor manual oolemma masks",
             ha="left", va="top", fontsize=13, color=INK)
    fig.text(0.055, 0.962, f"held-out test n = {n_test:,} images (the benchmark's *_test splits)   ·   "
             f"hyper-parameters tuned on the train splits only (grey bands)   ·   out of domain: "
             f"no Nantes image used", ha="left", va="top", fontsize=9, color=INK2)
    out = os.path.join(RES, "step_f1c_oocytor_metrics.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_qualitative(df):
    style()
    test = ~df.key.isin([skey(*s) for s in DEV_SPLITS])
    h = df[test & (df.method == "helfrich")]
    picks = []
    for sp, _ in SPECIES:
        v = h[h.sp == sp].sort_values("iou")
        picks.append(v.iloc[int((v.iou - v.iou.median()).abs().argmin())])
    rows = picks + [r for _, r in h.sort_values("iou").head(3).iterrows()]
    fig, axes = plt.subplots(len(rows), 6, figsize=(19, 3.15 * len(rows)))
    cols = [("v0", "v0"), ("otsu", "otsu"), ("circle", "circle"), ("free", "free"),
            ("helfrich", "helfrich")]
    for r, row in enumerate(rows):
        sp, split, stem = row.sp, row.split, row.stem
        ip = os.path.join(ROOT, sp, split, "input", stem)
        pz = np.load(os.path.join(WORK, f"pred_{sp}_{split}.npz"))
        im = np.asarray(Image.open(ip))
        if im.ndim == 3:
            im = im[..., :3].astype(np.float32).mean(-1)
        shape = im.shape[:2]
        gt = unpack(pz["gt__" + stem], shape[0] * shape[1]).reshape(shape)
        sub = df[(df.sp == sp) & (df.split == split) & (df.stem == stem)].set_index("method")
        tag = "median" if r < 3 else "worst"
        for c in range(len(cols) + 1):
            ax = axes[r, c]
            ax.imshow(im, cmap="gray", vmin=np.percentile(im, 0.5), vmax=np.percentile(im, 99.5))
            ax.set_axis_off()
            if c == 0:
                m, col, lw, lab = gt, INK, 1.1, "manual oolemma"
            else:
                key = cols[c - 1][0]
                m = unpack(pz[key + "__" + stem], shape[0] * shape[1]).reshape(shape)
                col, lw = MCOL[key], 1.5
                lab = f"{SHORT[key]}   IoU {sub.loc[key, 'iou']:.3f}"
            ax.contour(m.astype(float), levels=[0.5], colors=[SURF], linewidths=lw + 2.0)
            ax.contour(m.astype(float), levels=[0.5], colors=[col], linewidths=lw)
            ax.set_title(lab, loc="left", fontsize=8.5, color=INK2)
        axes[r, 0].text(0.0, -0.09, f"{tag}:  {sp}/{split}  {stem}", transform=axes[r, 0].transAxes,
                        fontsize=8, color=INK, va="top")
    fig.suptitle("step-F1c  qualitative  —  manual oolemma (black)  |  v0 / Otsu (grey)  |  "
                 "ring matched filter (blue)  |  Fourier membrane without (orange) and with (aqua) bending rigidity",
                 x=0.012, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=0.4)
    out = os.path.join(RES, "step_f1c_oocytor_qualitative.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def rebuild_rows(pool):
    """recompute IoU / boundary distances from the saved prediction archives (no GPU)"""
    jobs, meta = [], []
    for sp, split in SPLITS:
        pz = np.load(os.path.join(WORK, f"pred_{sp}_{split}.npz"))
        stems = sorted(k.split("__", 1)[1] for k in pz.files if k.startswith("gt__"))
        for stem in stems:
            with Image.open(os.path.join(ROOT, sp, split, "input", stem)) as im:
                shape = im.size[::-1]
            n_px = shape[0] * shape[1]
            gt = unpack(pz["gt__" + stem], n_px).reshape(shape)
            diag = math.hypot(*shape)
            for k, _, _, _, _ in METHODS:
                m = unpack(pz[k + "__" + stem], n_px).reshape(shape)
                jobs.append((m, gt, diag))
                meta.append((sp, split, stem, k, float(gt.mean()), float(m.mean())))
    res = pool.map(metrics_one, jobs, chunksize=16)
    return [mt + r for mt, r in zip(meta, res)]


def write_csv(rows):
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sp", "split", "stem", "method", "gt_area", "pred_area", "iou", "mad_px", "hd95_px"])
        w.writerows(rows)
    print(f"[csv] wrote {CSV_PATH}  ({len(rows)} rows)", flush=True)


def finish(grid, chosen):
    df = pd.read_csv(CSV_PATH)
    df["key"] = df["sp"] + "/" + df["split"]
    stats = paired_stats(df)
    for s in stats:
        print(f"[stats] {s['name']}: median dIoU {s['dmed']:+.4f}  p={s['p']:.2e}  n={s['n']}", flush=True)
    print(fig_metrics(df, grid, chosen, stats))
    print(fig_qualitative(df))


# ============================== main =================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig-only", action="store_true")
    ap.add_argument("--remetrics", action="store_true", help="re-score saved predictions (CPU)")
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: images per split")
    ap.add_argument("--skip-dev", action="store_true", help="reuse chosen.txt / dev_grid.txt")
    args = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    gp, cp = os.path.join(WORK, "dev_grid.txt"), os.path.join(WORK, "chosen.txt")
    grid = eval(open(gp).read()) if os.path.exists(gp) else {}
    chosen = eval(open(cp).read()) if os.path.exists(cp) else (8, 30.0)
    if args.fig_only:
        finish(grid, chosen)
        return
    if args.remetrics:
        pool = Pool(min(32, os.cpu_count() or 8))
        rows = rebuild_rows(pool)
        pool.close()
        pool.join()
        write_csv(rows)
        finish(grid, chosen)
        return

    t0 = time.time()
    recs = enumerate_pairs()
    print(f"[pairs] {len(recs)} paired input/mask crops", flush=True)
    pool = Pool(min(32, os.cpu_count() or 8))        # forked before any CUDA use
    paths = pool.map(prep_one, recs, chunksize=8)
    items = [(sp, split, os.path.basename(ip), p) for (sp, split, ip, _), p in zip(recs, paths)]
    print(f"[prep] done in {time.time() - t0:.0f}s", flush=True)
    keep = []
    for it in items:                                   # drop crops with an empty manual mask, or a
        x = np.load(it[3])                             # mask whose size differs from the input PNG
        n_px = x["E"].size
        if not (n_px <= x["gt"].size * 8 <= n_px + 7):
            print(f"[skip] mask/input size mismatch: {it[0]}/{it[1]}/{it[2]}", flush=True)
        elif x["gt"].any():
            keep.append(it)
        else:
            print(f"[skip] empty manual mask: {it[0]}/{it[1]}/{it[2]}", flush=True)
    items = keep
    if args.limit:
        by = {}
        for it in items:
            by.setdefault((it[0], it[1]), []).append(it)
        items = [it for v in by.values()
                 for it in sorted(v, key=lambda t: t[2])[::max(1, len(v) // args.limit)]]
        print(f"[smoke] limited to {len(items)} images", flush=True)

    # ---- dev grid on mouse/exp1 only -----------------------------------
    rng = np.random.default_rng(0)
    dev_sub = []
    for ds in DEV_SPLITS:                              # stratified: DEV_N // 5 per train split
        pool_i = [it for it in items if (it[0], it[1]) == ds]
        k = min(DEV_N // len(DEV_SPLITS), len(pool_i))
        dev_sub += [pool_i[i] for i in sorted(rng.choice(len(pool_i), k, replace=False))]
    dev_sub.sort(key=lambda it: os.path.getsize(it[3]))
    dev_batches = [dev_sub[i:i + args.bs] for i in range(0, len(dev_sub), args.bs)]
    dev_cfgs = [(K, lam) for K in DEV_K for lam in (DEV_LAM if K > 0 else [0.0])]
    grid = {kl: float("nan") for kl in dev_cfgs} if args.limit else {}
    reuse = args.skip_dev and os.path.exists(os.path.join(WORK, "chosen.txt"))
    for K, lam in ([(6, 30.0)] if args.limit else ([] if reuse else dev_cfgs)):
        ious = []
        for b in dev_batches:
            E, valid, hw, c0, r0, arrs = load_batch(b)
            preds = [x["circ"] for x in arrs] if K == 0 else refine(E, hw, c0, r0, K, lam)
            for p, x in zip(preds, arrs):
                gt = unpack(x["gt"], x["gt"].size * 8)
                pr = unpack(p, gt.size)
                ious.append(float(np.logical_and(pr, gt).sum()
                                  / max(np.logical_or(pr, gt).sum(), 1)))
        grid[(K, lam)] = float(np.mean(ious))
        print(f"[dev] K={K:2d} lam={lam:<6g} mean IoU {grid[(K, lam)]:.4f}", flush=True)
    if reuse:
        grid = eval(open(os.path.join(WORK, "dev_grid.txt")).read())
        chosen = eval(open(os.path.join(WORK, "chosen.txt")).read())
    else:
        chosen = (6, 30.0) if args.limit else \
            max((v, k, l) for (k, l), v in grid.items() if k > 0)[1:]
    open(os.path.join(WORK, "dev_grid.txt"), "w").write(repr(grid))
    open(os.path.join(WORK, "chosen.txt"), "w").write(repr(chosen))
    print(f"[dev] chosen K={chosen[0]} lam={chosen[1]}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- full run --------------------------------------------------------
    configs = [("circle", 0, 0.0), ("free", chosen[0], 0.0), ("helfrich", chosen[0], chosen[1])]
    items_sorted = sorted(items, key=lambda it: os.path.getsize(it[3]))
    batches = [items_sorted[i:i + args.bs] for i in range(0, len(items_sorted), args.bs)]
    rows, pred_store = [], {}
    for bi, b in enumerate(batches):
        E, valid, hw, c0, r0, arrs = load_batch(b)
        preds = {name: ([x["circ"] for x in arrs] if K == 0 else refine(E, hw, c0, r0, K, lam))
                 for name, K, lam in configs}
        del E, valid
        jobs, meta = [], []
        for i, ((sp, split, stem, _), x) in enumerate(zip(b, arrs)):
            shape = (int(hw[i, 0]), int(hw[i, 1]))
            n_px = shape[0] * shape[1]
            gt = unpack(x["gt"], n_px).reshape(shape)
            diag = math.hypot(*shape)
            ms = {"v0": unpack(x["v0"], n_px).reshape(shape),
                  "otsu": unpack(x["ot"], n_px).reshape(shape)}
            ms.update({k: unpack(v[i], n_px).reshape(shape) for k, v in preds.items()})
            store = pred_store.setdefault((sp, split), {})
            store["gt__" + stem] = pack(gt)
            for k, m in ms.items():
                jobs.append((m, gt, diag))
                meta.append((sp, split, stem, k, float(gt.mean()), float(m.mean())))
                store[k + "__" + stem] = pack(m)
        res = pool.map(metrics_one, jobs, chunksize=8)
        for (sp, split, stem, k, ga, pa), (iou, mad, hd) in zip(meta, res):
            rows.append((sp, split, stem, k, ga, pa, iou, mad, hd))
        if bi % 20 == 0 or bi == len(batches) - 1:
            print(f"[full] batch {bi + 1}/{len(batches)}  t={time.time() - t0:.0f}s", flush=True)
    for (sp, split), store in pred_store.items():
        np.savez_compressed(os.path.join(WORK, f"pred_{sp}_{split}.npz"), **store)
    pool.close()
    pool.join()
    write_csv(rows)
    finish(grid, chosen)


if __name__ == "__main__":
    main()
