#!/usr/bin/env python
"""step_f1d_oocytor_movies.py -- 4-D membrane tracking, zero-shot, on the 466 Oocytor mouse-oocyte
maturation movies (transmitted light, 3 min / frame, 0.227 um / px; Letort et al. 2022).

Why: Tier-1 (step-F1c) was validated on static crops, one image at a time.  The third layer of the
architecture is a 4-D world model and its entry point is a membrane that is continuous in time.
The 466 movies are the target domain named in the design document ("zero-shot 迁移卵母细胞成熟
视频"); 78 of them carry manual oolemma masks in SegmentationCortex (crops named movo_NN_tK.png,
K = movie frame), i.e. sparse ground truth along the time axis (3,635 frames, every 3-18 frames).

Model = the F1c Helfrich-Fourier membrane on every frame, plus one new term -- membrane continuity
in time (second difference of the contour parameters along t, weighted by the same (k^2 - 1)^2
bending weights, so stiff modes are allowed to fluctuate less):
    circle       ring matched filter only (detection without refinement)       per-frame baseline
    independent  every frame fitted on its own  (= the F1c model, K and lambda_B as chosen there)
    temporal     the ring search of frame t confined to a window around the circle of frame t-1
                 (the global detector locks onto the polar body once it is extruded), failed frames
                 refitted from their neighbours' trend, then all frames of a movie fitted jointly,
                 + lambda_T * |d^2 param / dt^2|^2   (lambda_T = 0: repair only)
Nothing is retrained on the movies except lambda_T, which is chosen on the movies whose masks are
in the Oocytor TRAIN split (mouse/exp2).  Held out: the *_test movies that are not in train.
The crops are native movie pixels (content search, 2026-12-10: crop scale 1.000, same orientation,
t1 = frame 0), so the movies are used at their own pixel size and every pixel-scale constant of
F1c carries over unchanged.

The crop names do NOT match the Zenodo file numbers (crop movo_01 is Zenodo movo_2, movo_04 is
movo_6, movo_22 is movo_24): work/f1d/crop_movie_map.json, written by f1d_crop_movie_map.py, is
applied when it exists.  Ground truth then comes to the movie frame by template matching (the crop
offset once per crop, NCC) and the manual mask is resampled into frame coords.

Outputs: work/f1d/dev/movo_NN.npz (dev phase), work/f1d/movo_NN.npz (final), work/f1d/chosen.txt

Run: CUDA_VISIBLE_DEVICES=<free> bash -ic "python -I scripts/step_f1d_oocytor_movies.py --dev"
     CUDA_VISIBLE_DEVICES=<free> bash -ic "python -I scripts/step_f1d_oocytor_movies.py --all"
"""
import argparse
import glob
import math
import os
import re
import sys
import time
import traceback

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.signal import fftconvolve
import torch
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"   # the whole step also runs on the CPU nodes
                                                      # (faceba-cpu2..5), just slower

# (the three environment overrides exist for the synthetic end-to-end test, tmp/test_f1d_e2e.py)
BASE = os.environ.get("F1D_BASE", "/data1/TumorGroup/DATA/4d_foundation")
MOV = os.path.join(BASE, "oocytor_movies")
SEG = os.path.join(BASE, "oocytor/SegmentationCortex/mouse")
PROJ = os.environ.get("F1D_PROJ", os.path.expanduser("~/projects/4dcell"))
WORK = os.path.join(PROJ, "work", "f1d")
PX_MOVIE = 0.227                                  # um / px of the movies (Zenodo 6502852)
DT_MIN = 3.0                                      # min / frame
QSUB = 41                                         # pixel subsample for the percentiles

# ---- F1c constants, verbatim (detector prior, edge field, optimiser schedule) ----------------
R_FRAC = (0.17, 0.46)
RHO, SIG_R = 0.31, 0.5
N_RADII = 12
EDGE_SIG = 2.0
NTH = 180
STAGES = [(10.0, 100, 0.5, 0.010), (5.0, 100, 0.3, 0.006), (2.5, 100, 0.15, 0.003)]
F1C_CHOSEN = os.path.join(PROJ, "work", "f1c", "chosen.txt")
if os.path.exists(F1C_CHOSEN):                     # (K, lambda_B) chosen on the Oocytor train split
    K_HARM, LAM_B = eval(open(F1C_CHOSEN).read())
else:
    K_HARM, LAM_B = 6, 300.0

DEV_LAM_T = [0.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0]
REPAIR_UM, REPAIR_WIN = 0.5, 13        # a frame this far from the running median of its neighbours
                                       # is refitted from the neighbours' trend (fine scales only)
IOU_TOL = 0.002                                    # lambda_T rule: largest within tol of the best
MIN_NCC = 0.6
R_PRIOR_UM = (35.15, 1.68)                         # oolemma equivalent radius, manual masks of the
                                                  # Oocytor train split (n=3,381; p5-p95 32.6-37.9 um)
GT_SCALE = 1.0                                    # crop px per movie px: native (content search);
                                                  # None = estimate per movie by NCC
PX_WORK = PX_MOVIE                                 # working pixel size (um); set by --px-um
MAP_DS = 2                                         # crop -> frame matching at this downsample
GT_WORKERS = int(os.environ.get("F1D_GT_WORKERS", "8"))    # forked CPU workers for the per-crop NCCs (Linux)


# ============================== I/O ====================================================
def list_movies():
    out = []
    for p in sorted(glob.glob(os.path.join(MOV, "movo_*.tif"))):
        try:
            out.append((int(os.path.basename(p)[5:-4]), p))
        except ValueError:
            pass
    return sorted(out)


def read_movie(path):
    import tifffile
    with tifffile.TiffFile(path) as tf:
        arr = tf.series[0].asarray()
    if arr.ndim == 4:
        arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[:, 0]
    return np.ascontiguousarray(arr)


def build_crop_index():
    """{movie id: [(frame, split, stem, input, mask), ...]} from two directory listings"""
    idx = {}
    pat = re.compile(r"movo_(\d+)_t(\d+)\.png$")
    for split in ("exp2", "exp2_test"):
        masks = set(os.listdir(os.path.join(SEG, split, "mask")))
        for stem in sorted(os.listdir(os.path.join(SEG, split, "input"))):
            m = pat.match(stem)
            if m and stem in masks:
                mid, t = int(m.group(1)), int(m.group(2))
                idx.setdefault(mid, []).append(
                    (t, split, stem, os.path.join(SEG, split, "input", stem),
                     os.path.join(SEG, split, "mask", stem)))
    cmap_path = os.path.join(WORK, "crop_movie_map.json")
    if os.path.exists(cmap_path):                    # crop movie id -> Zenodo movie id
        import json
        cmap = json.load(open(cmap_path))
        out, dropped = {}, []
        for k, v in idx.items():
            z = cmap.get(str(k))
            if z and z[0] is not None and z[1] >= 0.5:
                # z[2] = movie frame of the FIRST crop (t_first): the frame offset of the crop
                # numbering is dt = z[2] - (t_first - 1) (0 for most movies, not for all)
                dt = int(z[2] if len(z) > 2 and z[2] is not None else 0) - (min(v)[0] - 1)
                out.setdefault(int(z[0]), []).extend([c + (dt,) for c in v])
            else:
                dropped.append(k)
        print(f"[crops] {len(idx)} crop movies -> {len(out)} Zenodo movies; no match for {len(dropped)}: "
              f"{dropped[:12]}", flush=True)
        return out
    return idx


def gray(path):
    im = np.asarray(Image.open(path))
    if im.ndim == 3:
        im = im[..., :3].astype(np.float32).mean(-1)
    return im.astype(np.float32)


# ============================== image stage (GPU) ======================================
def gblur(x, sigma):
    """separable Gaussian blur, x (B,1,H,W)"""
    k = int(6 * sigma + 1)
    t = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    g = torch.exp(-0.5 * (t / sigma) ** 2)
    g = g / g.sum()
    x = F.conv2d(x, g.view(1, 1, 1, k), padding=(0, k // 2))
    return F.conv2d(x, g.view(1, 1, k, 1), padding=(k // 2, 0))


def pct(x, q):
    """per-frame percentile of a (T,H,W) tensor, on a pixel subsample (torch.quantile <= 2^24)"""
    flat = x.reshape(x.shape[0], -1)[:, ::QSUB]
    return torch.quantile(flat, q, dim=1)


def edge_field_gpu(x):
    """x (T,H,W) float in [0,1] -> E (T,1,H,W) in [0,1]; the F1c edge_field on the GPU"""
    x = x.unsqueeze(1)
    g = gblur(x, EDGE_SIG)
    k = 7
    t = (torch.arange(k, device=x.device) - k // 2).float()
    d = -t * torch.exp(-0.5 * t ** 2)
    e = torch.hypot(F.conv2d(g, d.view(1, 1, k, 1), padding=(k // 2, 0)),
                    F.conv2d(g, d.view(1, 1, 1, k), padding=(0, k // 2)))
    p = pct(e, 0.995).clamp(min=1e-6)
    return (e / p[:, None, None, None]).clamp(0, 1)


def fast_len(n):
    while True:
        m = n
        for q in (2, 3, 5, 7):
            while m % q == 0:
                m //= q
        if m == 1:
            return n
        n += 1


def ring_detect_gpu(E, chunk=160):
    """E (T,1,H,W).  The F1c ring matched filter batched over frames with FFT convolution, but
    with an ABSOLUTE size prior: the movies have a known pixel size (0.227 um), and the manual
    masks of the Oocytor train split put the oolemma at 35.15 +- 1.68 um (p5-p95 32.6-37.9).
    F1c's relative prior (a fraction of the frame's short side) was tuned on crops cut around the
    oocyte and is meaningless on these arbitrary frames; without a prior the detector locks onto
    the germinal vesicle (smaller, sharper) or the zona (larger).
    -> cy, cx, r, score (T,) float32 on the device (score = edge on the ring)"""
    _, _, H, W = E.shape
    dev = E.device
    mu, sd = R_PRIOR_UM[0] / PX_WORK, R_PRIOR_UM[1] / PX_WORK
    radii = np.linspace(mu - 2.2 * sd, mu + 2.2 * sd, N_RADII)
    R = int(math.ceil(radii[-1])) + 3
    Kk = 2 * R + 1
    fh, fw = fast_len(H + Kk - 1), fast_len(W + Kk - 1)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    rr = torch.from_numpy(np.hypot(yy, xx)).to(dev)
    Fk = []                                                   # ring kernels in Fourier space
    for r in radii:
        kern = torch.exp(-0.5 * ((rr - r) / 1.2) ** 2)
        pad = torch.zeros(fh, fw, device=dev)
        pad[:Kk, :Kk] = kern / kern.sum()
        Fk.append(torch.fft.rfft2(pad))
    Fk = torch.stack(Fk)                                      # (n_r,fh,fw//2+1)
    prior = torch.tensor(np.exp(-0.5 * ((radii - mu) / sd) ** 2), device=dev, dtype=torch.float32)
    outs = []
    for s in range(0, E.shape[0], chunk):
        Fimg = torch.fft.rfft2(gblur(E[s:s + chunk], 1.5), s=(fh, fw))       # (n,1,fh,fw//2+1)
        S, IY, IX = [], [], []
        for Fk_r in Fk:
            C = torch.fft.irfft2(Fimg * Fk_r[None, None], s=(fh, fw))
            C = C[:, 0, R:R + H, R:R + W].reshape(Fimg.shape[0], -1)
            v, idx = C.max(1)
            S.append(v)
            IY.append(torch.div(idx, W, rounding_mode="floor").float())
            IX.append((idx % W).float())
            del C
        S, IY, IX = torch.stack(S, 1), torch.stack(IY, 1), torch.stack(IX, 1)   # (n,n_r)
        j = (S * prior[None]).argmax(1)
        ar = torch.arange(Fimg.shape[0], device=dev)
        r = torch.tensor(radii, device=dev)[j]
        s0 = torch.log(S[ar, (j - 1).clamp(min=0)] + 1e-9)
        s1 = torch.log(S[ar, j] + 1e-9)
        s2 = torch.log(S[ar, (j + 1).clamp(max=len(radii) - 1)] + 1e-9)
        den = s0 - 2 * s1 + s2                                # parabolic radius interpolation
        ok = (j > 0) & (j < len(radii) - 1) & (den < -1e-12)
        off = torch.where(ok, torch.clamp(0.5 * (s0 - s2) / torch.where(ok, den, torch.ones_like(den)),
                                           -1, 1), torch.zeros_like(den))
        r = r * torch.exp(off * math.log(radii[1] / radii[0]))
        outs.append(torch.stack([IY[ar, j], IX[ar, j], r, S[ar, j]], 1))
        del Fimg
    return torch.cat(outs).T                                  # (4,T): cy, cx, r, score


TRACK_WIN, TRACK_DR, TRACK_BAND = 10.0, 0.015, (0.90, 1.10)   # px centre window, radius step,
                                                          # radius band around the movie anchor


def track_circles(E, circ, win_c=TRACK_WIN, dr=TRACK_DR, band=TRACK_BAND, n_r=7, step=2.0, n_start=10,
                start=None):
    """sequential ring matched filter with an ANCHORED radius.  The anchor is the median over the
    whole movie of the global detections (which carry the absolute size prior).  For frame t the
    centre is searched within +- win_c px of frame t-1's centre and the radius within +- dr of
    frame t-1's radius, clipped to the band; the ring score is multiplied by a soft prior around
    the anchor (sd 5 %).  Without the anchor the tracker walks onto the germinal vesicle (smaller,
    sharper ring) or the zona (larger) at a steady 1 % per frame -- seen on movo_6 and movo_3.
    -> circles (T,3) (y, x, r), scores (T,)"""
    T, _, H, W = E.shape
    dev = E.device
    Es = gblur(E, 1.5)[:, 0]
    if start is None:                              # automatic: anchor = median of the global circles
        anchor = float(np.median(circ[:, 2]))
        start = np.median(circ[:n_start], 0)
    else:                                          # 'click on the first annotated frame'
        anchor = float(start[2])
    r_lo, r_hi = anchor * band[0], anchor * band[1]
    cy, cx, r = float(start[0]), float(start[1]), float(np.clip(start[2], r_lo, r_hi))
    offs = torch.arange(-win_c, win_c + 1e-6, step, device=dev)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    oy, ox = oy.reshape(-1), ox.reshape(-1)
    facs = torch.linspace(-dr, dr, n_r, device=dev)
    out = np.zeros((T, 4), np.float32)
    run = []
    with torch.no_grad():
        for t in range(T):
            e = Es[t]
            best = (-1.0, cy, cx, r)
            for f in facs:
                rr = float(min(max(r * (1 + float(f)), r_lo), r_hi))
                soft = math.exp(-0.5 * ((rr - anchor) / (0.05 * anchor)) ** 2)
                th = torch.arange(0, 2 * math.pi, 1.5 / rr, device=dev)
                yy = cy + oy[:, None] + rr * torch.sin(th)[None, :]
                xx = cx + ox[:, None] + rr * torch.cos(th)[None, :]
                inside = (yy >= 0) & (yy <= H - 1) & (xx >= 0) & (xx <= W - 1)
                v = (e[yy.floor().long().clamp(0, H - 1), xx.floor().long().clamp(0, W - 1)]
                     * inside).sum(1) / inside.sum(1).clamp(min=1)
                v = v * inside.float().mean(1) * soft
                score, j = v.max(0)
                if float(score) > best[0]:
                    best = (float(score), float(cy + oy[j]), float(cx + ox[j]), rr)
            lost = len(run) >= 5 and best[0] < 0.25 * float(np.median(run[-20:]))
            if not lost:
                _, cy, cx, r = best
                run.append(best[0])
            out[t] = (best[0], cy, cx, r)
    return out[:, 1:], out[:, 0]


# ============================== membrane model (GPU) ===================================
def trig_bank(K, nth, dev):
    th = torch.arange(nth, device=dev, dtype=torch.float32) * (2 * math.pi / nth)
    c1, s1 = torch.cos(th), torch.sin(th)
    ck, sk = torch.empty(K, nth, device=dev), torch.empty(K, nth, device=dev)
    c, s = c1, s1
    for k in range(K):
        ck[k], sk[k] = c, s
        c, s = c * c1 - s * s1, c * s1 + s * c1
    return c1, s1, ck, sk


def eq_radius(par):
    """equivalent radius sqrt(area / pi) of the Fourier contour, in px -> (T,)"""
    th = np.arange(360) * (2 * math.pi / 360)
    g = sum(par["a"][:, k:k + 1] * np.cos((k + 1) * th)[None] + par["b"][:, k:k + 1] * np.sin((k + 1) * th)[None]
            for k in range(par["a"].shape[1]))
    r = np.exp(par["lr0"])[:, None] * np.exp(0.7 * np.tanh(g))
    return np.sqrt((r ** 2).sum(1) / 360)                  # (1/2) sum r^2 dtheta = pi req^2


def repair(E, c0, r0, ind):
    """the per-frame fit fails on isolated frames (the coarse stage drifts onto a weaker ridge and
    the fine stages cannot walk back): refit every frame whose radius is more than REPAIR_UM from
    the running median of its neighbours, starting from the neighbours' trend, fine scales only.
    -> (parameters, number of refitted frames)"""
    T = E.shape[0]
    out = {k: v.copy() for k, v in ind.items()}
    if T < REPAIR_WIN + 2:
        return out, 0
    from scipy.ndimage import median_filter
    r = eq_radius(ind)
    ref = median_filter(r, size=REPAIR_WIN, mode="nearest")
    bad = np.abs(r - ref) * PX_WORK > REPAIR_UM
    if not bad.any() or bad.all():
        return out, 0
    good = np.flatnonzero(~bad)
    for name in ("lr0", "cx", "cy"):
        out[name][bad] = np.interp(np.flatnonzero(bad), good, ind[name][good])
    for name in ("a", "b"):
        out[name][bad] = 0.0
    idx = torch.from_numpy(np.flatnonzero(bad)).to(E.device)
    fix = fit_membrane(E[idx], c0[idx], r0[idx], init={k: v[bad] for k, v in out.items()},
                       stages=STAGES[1:])
    for k, v in fix.items():
        out[k][bad] = v
    return out, int(bad.sum())


def fit_membrane(E, c0, r0, init=None, lam_t=0.0, stages=STAGES):
    """E (T,1,H,W) cuda; c0 (T,2) (y,x); r0 (T,).  The F1c refine, batched over the frames of one
    movie; lam_t > 0 couples the frames through a second-difference penalty on the parameters."""
    T = E.shape[0]
    dev = E.device
    K = K_HARM
    c1, s1, ck, sk = trig_bank(K, NTH, dev)
    kk = torch.arange(1, K + 1, device=dev, dtype=torch.float32)
    wt = (kk ** 2 - 1.0) ** 2
    if init is None:
        cx = c0[:, 1].clone().requires_grad_(True)
        cy = c0[:, 0].clone().requires_grad_(True)
        lr0 = torch.log(r0).clone().requires_grad_(True)
        a = torch.zeros(T, K, device=dev, requires_grad=True)
        b = torch.zeros(T, K, device=dev, requires_grad=True)
    else:
        cx = torch.as_tensor(init["cx"], device=dev).clone().requires_grad_(True)
        cy = torch.as_tensor(init["cy"], device=dev).clone().requires_grad_(True)
        lr0 = torch.as_tensor(init["lr0"], device=dev).clone().requires_grad_(True)
        a = torch.as_tensor(init["a"], device=dev).clone().requires_grad_(True)
        b = torch.as_tensor(init["b"], device=dev).clone().requires_grad_(True)
    rref = float(r0.median().clamp(min=1.0))

    def curve(dr=0.0):
        g = (a[:, :, None] * ck[None] + b[:, :, None] * sk[None]).sum(1)          # (T,nth)
        r = torch.exp(lr0)[:, None] * torch.exp(0.7 * torch.tanh(g)) + dr
        return cx[:, None] + r * c1[None], cy[:, None] + r * s1[None]

    def sample(Es, x, y):
        Hc, Wc = Es.shape[2], Es.shape[3]           # grid_sample coordinates: the whole canvas
        grid = torch.stack([2 * x / (Wc - 1) - 1, 2 * y / (Hc - 1) - 1], -1).unsqueeze(1)
        return F.grid_sample(Es, grid, mode="bilinear", padding_mode="zeros",
                             align_corners=True).reshape(Es.shape[0], NTH)

    def d2(x):
        return x[2:] - 2 * x[1:-1] + x[:-2]

    def coupling():
        return ((d2(lr0) ** 2).mean()
                + (((d2(a) ** 2 + d2(b) ** 2) * wt[None]).sum(1) / wt.sum()).mean()
                + ((d2(cx) ** 2 + d2(cy) ** 2) / rref ** 2).mean())

    def ridge_at(Es, d):
        x, y = curve()
        xp, yp = curve(d)
        xm, ym = curve(-d)
        return sample(Es, x, y) - 0.5 * (sample(Es, xp, yp) + sample(Es, xm, ym))

    Es, d = E, 1.5 * EDGE_SIG
    for sigma, iters, lr_c, lr_s in stages:
        Es, d = gblur(E, sigma), 1.5 * sigma
        opt = torch.optim.Adam([{"params": [cx, cy], "lr": lr_c},
                                {"params": [lr0, a, b], "lr": lr_s}])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda it: 0.1 + 0.45 * (1 + math.cos(math.pi * it / iters)))
        for _ in range(iters):
            opt.zero_grad()
            ridge = ridge_at(Es, d)
            per = -ridge.mean(1) + LAM_B * ((wt[None] * (a * a + b * b)).sum(1) / wt.sum())
            loss = per.mean()
            if lam_t > 0:
                loss = loss + lam_t * coupling()
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        out = {k: v.detach().float().cpu().numpy() for k, v in
               dict(cx=cx, cy=cy, lr0=lr0, a=a, b=b).items()}
        out["ridge"] = ridge_at(Es, d).mean(1).cpu().numpy()
    return out


def contour_masks(par, idx, H, W, chunk=16):
    """rasterise the Fourier contour of frames idx -> bool (len(idx), H, W)"""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cx = torch.as_tensor(par["cx"], device=dev)[idx]
    cy = torch.as_tensor(par["cy"], device=dev)[idx]
    lr0 = torch.as_tensor(par["lr0"], device=dev)[idx]
    a = torch.as_tensor(par["a"], device=dev, dtype=torch.float32)[idx]
    b = torch.as_tensor(par["b"], device=dev, dtype=torch.float32)[idx]
    n = len(idx)
    out = np.zeros((n, H, W), bool)
    yy = torch.arange(H, device=dev, dtype=torch.float32)[None, :, None]
    xx = torch.arange(W, device=dev, dtype=torch.float32)[None, None, :]
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        dy = yy - cy[s:e][:, None, None]                                       # (n,H,1)
        dx = xx - cx[s:e][:, None, None]                                       # (n,1,W)
        rho, th = torch.sqrt(dy * dy + dx * dx), torch.atan2(dy, dx)           # (n,H,W)
        cc, ss = torch.cos(th), torch.sin(th)
        gg = torch.zeros_like(rho)
        c, sn = cc, ss
        for k in range(K_HARM):
            gg = gg + a[s:e, k][:, None, None] * c + b[s:e, k][:, None, None] * sn
            c, sn = c * cc - sn * ss, c * ss + sn * cc
        r = torch.exp(lr0[s:e])[:, None, None] * torch.exp(0.7 * torch.tanh(gg))
        out[s:e] = (rho < r).cpu().numpy()
    return out


def disk_masks(circle, idx, H, W):
    out = np.zeros((len(idx), H, W), bool)
    yy, xx = np.mgrid[0:H, 0:W]
    for i, j in enumerate(idx):
        out[i] = np.hypot(yy - circle[j, 0], xx - circle[j, 1]) <= circle[j, 2]
    return out


# ============================== ground-truth mapping ===================================
def ncc_map(img, tpl):
    """normalised cross-correlation of tpl inside img (valid region)"""
    img, tpl = img.astype(np.float32), tpl.astype(np.float32)
    tpl = tpl - tpl.mean()
    tn = math.sqrt(float((tpl ** 2).sum())) + 1e-6
    th, tw = tpl.shape
    if th > img.shape[0] or tw > img.shape[1]:
        return None
    num = fftconvolve(img, tpl[::-1, ::-1], mode="valid")
    ones = np.ones(tpl.shape, np.float32)
    s1 = fftconvolve(img, ones, mode="valid")
    s2 = fftconvolve(img ** 2, ones, mode="valid")
    var = np.maximum(s2 - s1 ** 2 / tpl.size, 1e-6)
    return num / (np.sqrt(var) * tn)


def resize(im, w, h):
    return np.asarray(Image.fromarray(im).resize((w, h), Image.BILINEAR), dtype=np.float32)


def place_crop(frame, crop, s):
    """offset (oy, ox, ncc) such that  frame_coord = crop_coord / s + offset; None if impossible"""
    H, W = frame.shape
    th, tw = int(round(crop.shape[0] / s)), int(round(crop.shape[1] / s))
    if th < 8 or tw < 8:
        return None
    if th <= H and tw <= W:                       # the crop fits inside the frame
        C = ncc_map(frame, resize(crop, tw, th))
        if C is None:
            return None
        iy, ix = np.unravel_index(int(np.argmax(C)), C.shape)
        return float(iy), float(ix), float(C.max())
    C = ncc_map(resize(crop, tw, th), frame)      # the frame sits inside the (enlarged) crop
    if C is None:
        return None
    iy, ix = np.unravel_index(int(np.argmax(C)), C.shape)
    return float(-iy), float(-ix), float(C.max())


def place_crop_near(frame, crop, s, oy, ox, m=12):
    """the same, but only inside a +-m window around a known offset (full resolution, cheap)"""
    H, W = frame.shape
    th, tw = int(round(crop.shape[0] / s)), int(round(crop.shape[1] / s))
    if th > H or tw > W:
        return place_crop(frame, crop, s)
    tpl = resize(crop, tw, th)
    y0, x0 = int(round(oy)) - m, int(round(ox)) - m       # first candidate top-left corner
    cy0, cx0 = max(0, -y0), max(0, -x0)           # template rows / cols cut by the frame
    cy1, cx1 = min(th, H - y0 - 2 * m), min(tw, W - x0 - 2 * m)
    if cy1 - cy0 < 16 or cx1 - cx0 < 16:
        return None
    fy0, fx0 = max(0, y0), max(0, x0)             # window = template + the 2m + 1 positions
    win = frame[fy0:min(H, y0 + 2 * m + th), fx0:min(W, x0 + 2 * m + tw)]
    C = ncc_map(win, tpl[cy0:cy1, cx0:cx1])
    if C is None:
        return None
    iy, ix = np.unravel_index(int(np.argmax(C)), C.shape)
    return float(fy0 + iy - cy0), float(fx0 + ix - cx0), float(C.max())


def half_res(f):
    """2x2 block mean of a (uint8 or float) frame -> float32"""
    f = f[:f.shape[0] // 2 * 2, :f.shape[1] // 2 * 2].astype(np.float32)
    return f.reshape(f.shape[0] // 2, 2, f.shape[1] // 2, 2).mean((1, 3))


def gt_in_frame(gt, s, oy, ox, H, W):
    yy, xx = np.mgrid[0:H, 0:W]
    yc = np.rint((yy - oy) * s).astype(np.int64)
    xc = np.rint((xx - ox) * s).astype(np.int64)
    ok = (yc >= 0) & (yc < gt.shape[0]) & (xc >= 0) & (xc < gt.shape[1])
    out = np.zeros((H, W), bool)
    out[ok] = gt[yc[ok], xc[ok]]
    return out


_GT_CTX = {}                       # frames and mapping parameters for the forked per-crop workers


def _map_one_ctx(job, half, full, s, dt, H, W, T):
    """place one manual crop in its movie frame; -> dict or None (crop unusable / NCC too low)"""
    t, split, stem, p, mp = job
    ti = min(max(t - 1 + dt, 0), T - 1)
    if ti not in full:
        return None
    with Image.open(p) as im:
        gshape = im.size[::-1]
    gt = np.asarray(Image.open(mp)) > 127
    if gt.shape != gshape:
        return None
    cg = gray(p)
    coarse = place_crop(half[ti], cg, s * MAP_DS)
    if coarse is None:
        return None
    res = place_crop_near(full[ti], cg, s, coarse[0] * MAP_DS, coarse[1] * MAP_DS, m=12)
    if res is None or res[2] < MIN_NCC:
        return None
    # the crop window is where the manual mask is defined: a contour may leave it
    return dict(frame=ti, split=split, stem=stem, ncc=res[2], s=s, off=(res[0], res[1]),
                gt=gt_in_frame(gt, s, res[0], res[1], H, W),
                valid=gt_in_frame(np.ones_like(gt), s, res[0], res[1], H, W))


def _map_one(job):
    c = _GT_CTX
    return _map_one_ctx(job, c["half"], c["full"], c["s"], c["dt"], c["H"], c["W"], c["T"])


def map_ground_truth(full, crops, T, H, W, s_fixed=None, dt_fixed=0):
    """full: {frame index: frame on the working grid}; crops from build_crop_index.
    1. coarse: crop scale (log grid) and the frame-index convention (t1 = frame 0 or frame 1),
       both from the first crop at 1/MAP_DS resolution;
    2. the scale again at full resolution, +-2.5 % in 0.5 % steps, on up to 6 crops
       (the coarse NCC is flat near its peak: +-2 % of scale is +-4 px on the oolemma);
    3. every crop placed at full resolution inside a small window.
    -> list of dict(frame, split, stem, gt (H,W) bool in frame coords, ncc)"""
    if not crops:
        return []
    half = {t: half_res(f) for t, f in full.items()}
    t0 = crops[0][0]
    c0 = gray(crops[0][3])

    def at(ti, s):
        return place_crop(half[ti], c0, s * MAP_DS) if ti in half else None

    if s_fixed is None:
        best = None
        for s in np.geomspace(0.5, 2.5, 21):
            res = at(min(max(t0 - 1, 0), T - 1), s)
            if res is not None and (best is None or res[2] > best[2]):
                best = (float(s), 0, res[2])
        if best is None:
            return []
        for dt in (-1, 1):
            res = at(min(max(t0 - 1 + dt, 0), T - 1), best[0])
            if res is not None and res[2] > best[2]:
                best = (best[0], dt, best[2])
        s = best[0]
        for s_ in np.geomspace(s / 1.06, s * 1.06, 9):
            res = at(min(max(t0 - 1 + best[1], 0), T - 1), s_)
            if res is not None and res[2] > best[2]:
                best = (float(s_), best[1], res[2])
        s, dt = best[0], best[1]
    else:
        s, dt = float(s_fixed), int(dt_fixed)
    use = [c for c in crops[::max(1, len(crops) // 6)][:6] if min(max(c[0] - 1 + dt, 0), T - 1) in full]
    if s_fixed is None and len(use) >= 3:
        grid = s * np.geomspace(0.975, 1.025, 11)
        score = np.zeros(len(grid))
        for c in use:
            ti = min(max(c[0] - 1 + dt, 0), T - 1)
            coarse = place_crop(half[ti], gray(c[3]), s * MAP_DS)
            if coarse is None:
                continue
            for gi, s_ in enumerate(grid):
                res = place_crop_near(full[ti], gray(c[3]), s_, coarse[0] * MAP_DS, coarse[1] * MAP_DS,
                                      m=16)
                if res is not None:
                    score[gi] += res[2]
        s = float(grid[int(np.argmax(score))])
    out = []
    jobs = [c[:5] for c in crops]
    if len(jobs) >= 8 and GT_WORKERS > 1 and sys.platform.startswith("linux"):
        # the per-crop NCCs are pure numpy on the CPU: fork a pool (the frames ride along as
        # copy-on-write memory); a movie with 200 masks otherwise spends ~40 s here
        _GT_CTX.update(half=half, full=full, s=s, dt=dt, H=H, W=W, T=T)
        from multiprocessing import Pool
        with Pool(GT_WORKERS) as pool:
            out = [r for r in pool.map(_map_one, jobs, chunksize=4) if r is not None]
    else:
        for job in jobs:
            r = _map_one_ctx(job, half, full, s, dt, H, W, T)
            if r is not None:
                out.append(r)
    return out


def seg_metrics(pred, gt, diag):
    """IoU and symmetric boundary distances (EDT on the 2-D lattice)"""
    uni = np.logical_or(pred, gt).sum()
    iou = float(np.logical_and(pred, gt).sum() / uni) if uni else 0.0
    if pred.sum() == 0 or pred.all():
        return iou, diag, diag
    bp = pred ^ binary_erosion(pred)
    bg = gt ^ binary_erosion(gt)
    d2g, d2p = distance_transform_edt(~bg), distance_transform_edt(~bp)
    return (iou, 0.5 * (float(d2g[bp].mean()) + float(d2p[bg].mean())),
            max(float(np.percentile(d2g[bp], 95)), float(np.percentile(d2p[bg], 95))))


# ============================== per-movie job ==========================================
def load_frames(arr, scale):
    """(T,H,W) integer -> (T,H',W') float32 on DEV in [0,1]: per-frame percentile stretch, then
    bilinear resampling to the working pixel size"""
    x = torch.from_numpy(arr).to(DEV).float()
    lo, hi = pct(x, 0.005), pct(x, 0.995)
    x = ((x - lo[:, None, None]) / (hi - lo).clamp(min=1e-6)[:, None, None]).clamp(0, 1)
    if abs(scale - 1.0) > 1e-3:
        x = F.interpolate(x.unsqueeze(1), scale_factor=scale, mode="bilinear",
                          align_corners=False).squeeze(1)
    return x


def process(mid, path, lams_t, crops):
    t0 = time.time()
    arr = read_movie(path)                                   # (T,H,W)
    T0 = arr.shape[0]
    scale = PX_MOVIE / PX_WORK
    x = load_frames(arr, scale)
    del arr
    T, H, W = x.shape
    full = {}
    if crops:                                                # frames carrying a manual mask
        dt0 = crops[0][5] if len(crops[0]) > 5 else 0      # frame offset of the crop numbering
        need = {min(max(t - 1 + dt0 + d, 0), T - 1) for t, *_ in crops[:1] for d in (-1, 0, 1)}
        need |= {min(max(t - 1 + dt0 + d, 0), T - 1) for t, *_ in crops for d in (-1, 0, 1)}
        for t in sorted(need):                            # uint8 is plenty for NCC (8 x less RAM)
            full[t] = (x[t].cpu().numpy() * 255.0).round().astype(np.uint8)
    E = edge_field_gpu(x)
    del x
    gt = map_ground_truth(full, crops, T, H, W, s_fixed=GT_SCALE,
                          dt_fixed=crops[0][5] if len(crops[0]) > 5 else 0) if full else []
    gt.sort(key=lambda g: g["frame"])                           # time order
    del full
    start = None
    if gt:                                  # the tracker starts on the annotated oocyte (a field may
        ys, xs = np.nonzero(gt[0]["gt"])    # hold two oocytes, each with its own crop 'movie')
        start = (float(ys.mean()), float(xs.mean()), math.sqrt(gt[0]["gt"].sum() / math.pi))
    cy, cx, r, score = [v.cpu().numpy() for v in ring_detect_gpu(E)]      # global, absolute prior
    circle = np.stack([cy, cx, r], 1).astype(np.float32)
    del cy, cx, r
    c0 = torch.tensor(circle[:, :2], device=E.device)
    r0 = torch.tensor(circle[:, 2], device=E.device)
    ind = fit_membrane(E, c0, r0)                     # per-frame, the F1c chain as it is
    track, score_t = track_circles(E, circle, start=start)   # sequential, anchored radius
    ct = torch.tensor(track[:, :2], device=E.device)
    rt = torch.tensor(track[:, 2], device=E.device)
    indt = fit_membrane(E, ct, rt)                    # per-frame fits, tracked initialisation
    rep, n_bad = repair(E, ct, rt, indt)              # + what the neighbours say about failed frames
    temp = {lam: (rep if lam == 0.0 else fit_membrane(E, ct, rt, init=rep, lam_t=lam))
            for lam in lams_t}
    del E
    if DEV == "cuda":
        torch.cuda.empty_cache()
    n_other = 0
    if gt:                                       # masks of ANOTHER oocyte in the same field are not
        keep = []                                # evidence about the tracked membrane
        for g in gt:
            ys, xs = np.nonzero(g["gt"])
            t = g["frame"]
            if math.hypot(ys.mean() - track[t, 0], xs.mean() - track[t, 1]) > 0.35 * track[t, 2]:
                n_other += 1
            else:
                keep.append(g)
        gt = keep

    out = dict(mid=np.array(mid), T=np.array(T), T0=np.array(T0), hw=np.array([H, W]),
               px_um=np.array(PX_WORK), scale=np.array(scale), circle=circle, score=score,
               track=track, score_t=score_t, n_bad=np.array(n_bad), n_other=np.array(n_other),
               t_h=np.arange(T, dtype=np.float32) * DT_MIN / 60.0)
    for name in ("cx", "cy", "lr0", "a", "b", "ridge"):
        out["ind_" + name] = ind[name]
        out["indt_" + name] = indt[name]
    for lam in lams_t:
        for name in ("cx", "cy", "lr0", "a", "b", "ridge"):
            out[f"t{lam:g}_{name}"] = temp[lam][name]
    m, n_l = len(gt), len(lams_t)
    gi = [g["frame"] for g in gt]
    out["gt_frame"] = np.array(gi, np.int64)
    out["gt_split"] = np.array([g["split"] for g in gt])
    out["gt_ncc"] = np.array([g["ncc"] for g in gt], np.float32)
    out["gt_scale"] = np.array([g["s"] for g in gt], np.float32)
    out["gt_off"] = np.array([g["off"] for g in gt], np.float32).reshape(-1, 2)
    out["gt_stem"] = np.array([g["stem"] for g in gt])
    out["gt_r_um"] = np.array([math.sqrt(g["gt"].sum() / math.pi) * PX_WORK for g in gt], np.float32)
    iou_c, iou_tr = np.full(m, np.nan), np.full(m, np.nan)
    iou_i, mad_i, hd_i = (np.full(m, np.nan) for _ in range(3))
    iou_t = np.full((n_l, m), np.nan)
    mad_t = np.full((n_l, m), np.nan)
    if m:
        G = np.stack([g["gt"] for g in gt])
        V = np.stack([g["valid"] for g in gt])            # where the manual mask is defined
        diag = math.hypot(H, W)

        def score(pr, i):                                # a contour may leave the crop window
            return seg_metrics(pr & V[i], G[i], diag)
        for i, pr in enumerate(disk_masks(circle, gi, H, W)):
            iou_c[i] = score(pr, i)[0]
        for i, pr in enumerate(disk_masks(track, gi, H, W)):
            iou_tr[i] = score(pr, i)[0]
        for i, pr in enumerate(contour_masks(ind, gi, H, W)):
            iou_i[i], mad_i[i], hd_i[i] = score(pr, i)
        for li, lam in enumerate(lams_t):
            for i, pr in enumerate(contour_masks(temp[lam], gi, H, W)):
                iou_t[li, i], mad_t[li, i], _ = score(pr, i)
    out.update(gt_iou_circle=iou_c, gt_iou_track=iou_tr, gt_iou_ind=iou_i, gt_mad_ind=mad_i,
               gt_hd_ind=hd_i, gt_iou_t=iou_t, gt_mad_t=mad_t)
    return out, time.time() - t0


def choose_lambda(outd):
    """lambda_T rule (pre-registered): the largest value whose mean IoU on train-split masks stays
    within IOU_TOL of the best.  Writes work/f1d/chosen.txt."""
    files = sorted(glob.glob(os.path.join(outd, "movo_*.npz")))
    if not files:
        raise SystemExit(f"no dev outputs in {outd}")
    z = np.load(files[0])
    lams = sorted(float(k[1:].split("_")[0]) for k in z.files
                  if k.startswith("t") and k.endswith("_lr0"))
    agg = {lam: [] for lam in lams}
    jit = {lam: [] for lam in lams}
    for f in files:
        z = np.load(f)
        if z["gt_iou_t"].size == 0:
            continue
        tr = z["gt_split"] == "exp2"
        for li, lam in enumerate(lams):
            agg[lam].append(z["gt_iou_t"][li][tr])
            r = np.exp(z[f"t{lam:g}_lr0"]) * PX_WORK
            jit[lam].append(np.median(np.abs(np.diff(r))) * 1000.0)
    res = []
    for lam in lams:
        v = np.concatenate(agg[lam]) if agg[lam] else np.array([np.nan])
        res.append((lam, float(np.nanmean(v)), float(np.median(jit[lam])), int(v.size)))
    best = max(r[1] for r in res)
    chosen = max(r for r in res if r[1] >= best - IOU_TOL)[0]
    print("[dev] lambda_T grid (train-split masks):")
    for lam, miou, jit_med, n in res:
        print(f"[dev]   lambda_T={lam:<8g} mean IoU {miou:.4f}   jitter |d r_eq| {jit_med:.0f} nm/frame"
              f"   n={n}{'   <- chosen' if lam == chosen else ''}", flush=True)
    open(os.path.join(WORK, "chosen.txt"), "w").write(f"{chosen:g}\n")
    print(f"[dev] chosen lambda_T = {chosen:g}   (best mean IoU {best:.4f}, tolerance {IOU_TOL})",
          flush=True)


def main():
    global PX_WORK, GT_SCALE
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="phase 1: train-split movies, lambda_T grid")
    ap.add_argument("--all", action="store_true", help="phase 2: all movies with chosen lambda_T")
    ap.add_argument("--choose", action="store_true", help="phase 1 only: lambda_T from dev outputs")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--px-um", type=float, default=PX_MOVIE)
    ap.add_argument("--gt-scale", type=float, default=1.0,
                    help="crop px per movie px (default 1.0 = native; 0 = estimate per movie by NCC)")
    args = ap.parse_args()
    PX_WORK = args.px_um
    GT_SCALE = args.gt_scale if args.gt_scale > 0 else None
    os.makedirs(WORK, exist_ok=True)
    movies = list_movies()
    sh, n = (int(v) for v in args.shard.split("/"))
    movies = [m for i, m in enumerate(movies) if i % n == sh]
    crops_all = build_crop_index()
    chosen_p = os.path.join(WORK, "chosen.txt")

    if args.dev:
        outd = os.path.join(WORK, "dev")
        os.makedirs(outd, exist_ok=True)
        todo = [(mid, p) for mid, p in movies
                if any(c[1] == "exp2" for c in crops_all.get(mid, []))]
        if args.limit:
            todo = todo[:args.limit]
        print(f"[dev] {len(todo)} movies with train-split masks; K={K_HARM} lambda_B={LAM_B:g} "
              f"px={PX_WORK} um", flush=True)
        t0 = time.time()
        for i, (mid, path) in enumerate(todo):
            outp = os.path.join(outd, f"movo_{mid}.npz")
            if os.path.exists(outp):
                continue
            try:
                out, dt = process(mid, path, DEV_LAM_T, crops_all.get(mid, []))
                np.savez_compressed(outp, **out)
                mi = np.nanmean(out["gt_iou_ind"]) if len(out["gt_frame"]) else float("nan")
                print(f"[dev] {i + 1}/{len(todo)} movo_{mid}  T={int(out['T'])}  "
                      f"gt={len(out['gt_frame'])} (other dropped {int(out['n_other'])})  IoU_ind={mi:.3f}  {dt:.1f}s  "
                      f"(total {time.time() - t0:.0f}s)", flush=True)
            except Exception as e:               # report and keep the batch alive
                print(f"[dev] movo_{mid} FAILED: {e!r}", flush=True)
                traceback.print_exc()
        choose_lambda(outd)
        return

    if args.choose:
        choose_lambda(os.path.join(WORK, "dev"))
        return

    if args.all:
        if not os.path.exists(chosen_p):
            raise SystemExit("run --dev first (no chosen.txt)")
        lam_t = float(open(chosen_p).read().split()[0])
        lams = sorted({0.0, lam_t})
        todo = movies[:args.limit] if args.limit else movies
        print(f"[all] {len(todo)} movies (shard {args.shard}); lambda_T={lam_t:g}; "
              f"K={K_HARM} lambda_B={LAM_B:g} px={PX_WORK} um", flush=True)
        t0 = time.time()
        ndone = 0
        for i, (mid, path) in enumerate(todo):
            outp = os.path.join(WORK, f"movo_{mid}.npz")
            if os.path.exists(outp):
                continue
            ndone += 1
            try:
                out, dt = process(mid, path, lams, crops_all.get(mid, []))
                np.savez_compressed(outp, **out)
                r_um = np.exp(out["ind_lr0"]) * PX_WORK
                print(f"[all] movo_{mid}  T={int(out['T'])}  gt={len(out['gt_frame'])} (other-oocyte masks dropped {int(out['n_other'])})  "
                      f"r~{np.median(r_um):.1f}um  score~{np.median(out['score']):.3f}  {dt:.1f}s  "
                      f"(total {time.time() - t0:.0f}s)", flush=True)
            except Exception as e:
                print(f"[all] movo_{mid} FAILED: {e!r}", flush=True)
                traceback.print_exc()
        print(f"[all] shard done: {ndone} processed in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
