#!/usr/bin/env python
"""step_f1e_oocytor_movies.py -- step-F1d's 4-D membrane with a second cue: WHICH ring is the oolemma?

Why: on the real movies the K = 6 Helfrich contour leaves the oolemma in about a third of them
(f1d_dip_qc.py, 2026-12-10):
  * at the first polar body the oolemma folds around a small body that a star-shaped contour cannot
    follow -> the contour jumps to the zona pellucida (a clean convex ring 3-4 um further out) or
    collapses into the cytoplasm (movo_287: 35 -> 29.4 um within an hour), and often stays there;
  * before that (3-5.5 h) the oocyte changes its apposition to the zona and the two rings compete.
The edge ridge -- the only data term of F1c / F1d -- cannot tell the two rings apart: both are
closed gradient rings.  The first F1e cue (static texture, 2026-12-11 morning) was WRONG: the rim
lines are high-pass texture themselves and, measured on the manual masks (probe_f1e_cues.py), the
static local RMS is as high 1.5-6 um outside the oolemma as in the cytoplasm, its band contrast
peaking with the contour 3.5 um out of the membrane, i.e. ON the zona.  What is specific to the
cytoplasm is that its texture MOVES (step-F11), while the zona, the perivitelline space and the
medium are static.  F1e therefore adds ONE LATCHED region term to the joint 4-D fit; per frame
      - lambda_R * L * (Cn + Cw) / 2,
with L = the latch: 1 on the frames of a sustained excursion -- a frame is flagged when the narrow
or the wide contrast of F1d's 4-D contour is below its threshold (C0n = 0.21, C0w = 0.30), at
least 3 flagged frames within +- 5 frames make a latch, which is dilated by 5 frames on either
side and tapered over the same span at its edges -- and 0 elsewhere.  On the latched frames the
force is the ungated one (it must carry the circle home: the contrast profile is flat within 2 um
of the oolemma, so any gate that closes below the peak stops there, work/f1e/dev_gate037);
everywhere else F1e IS F1d.  Cn / Cw = the band contrast of the
motion cue about the
EQUIVALENT CIRCLE of the contour (a band of P just inside the circle minus a band just outside it;
trimmed mean over the angles) for the narrow / the wide band pair, P = local RMS of the
high-passed deviation of each frame from the mean of its 2 K_WIN + 1 frames (the motion variance),
divided by the cytoplasm level of the frame
(median in the annulus 0.5-0.85 of the tracked ring).  Five things were learned the hard way on
2026-12-11 (tmp/test_f1e_synth.py, tmp/dbg_f1e_grad.py, tmp/dbg_f1e_gate.py, scripts/f1e_bands.py,
work/f1e/dev_ungated, scripts/f1e_gate_calib.py):
  * the term acts on the equivalent circle (area centroid, equivalent radius -- invariant to the
    k = 1 origin/translation trade-off), not on the contour: on the contour a motion force 40 x
    the edge force bought itself an egg-shaped k = 1 / k = 2 deformation at zero bending cost
    instead of moving the mean radius home;
  * the bands: one band OUTSIDE the circle (2.9-7.9 um, i.e. beyond the zona) against two bands
    inside it, narrow (0.5-2.5 um: the submembranous cytoplasm) and wide (2.3-7.9 um: a circle
    that collapsed into the cytoplasm).  Measured on the manual masks (2,547 frames of 50 movies),
    the narrow pair reads +0.47 with the circle on the oolemma and +0.15 with it on the zona 3.5 um
    out (C(0) > C(3.5) in 99 % of the frames) and peaks within 0.5 um of the rim; symmetric bands
    peaked 1.5 um outside it;
  * the term is a GATE, not a data term: ungated, even lambda_R = 1 lowered the IoU of the movies
    on which F1d is already right (movo_10 0.965 -> 0.960, movo_11 0.971 -> 0.968) although the
    radius bias stayed below 0.1 um -- for a cell that is not a circle the circle of maximum band
    contrast is not the circle of maximum IoU, and the edge ridge of these movies is weak (0.1-0.3).
    So the force is exactly zero wherever both contrasts are at or above their thresholds;
  * the thresholds, per pair, from the fit's own functional on the manual masks' circles (2,547
    frames): the narrow contrast is 0.40 (IQR 0.30-0.50) on the oolemma and 0.15 (0.10-0.22) on the
    zona; the wide one 0.49 on the oolemma, the same on the zona (it is blind to it), 0.33 / 0.30
    with the circle 4 / 5 um inside.  C0n = 0.21 opens the gate for 6 % of the frames on which
    F1d's IoU >= 0.9 and for 63 % of those on which it is < 0.8 (72 % of the circles on the zona);
    C0w = 0.30 for 8 % of the home circles, 36 % of the circles 4 um inside and 48 % of those
    5 um inside.  A side shift of 2 um is invisible to the trimmed mean (the tangent angles keep
    the home contrast);
  * the gate decides WHETHER to pull, the mean of the two contrasts decides WHERE: with the narrow
    pair alone as the force the gradient is flat and noise-dominated on and beyond the zona (the
    inside band then reads the perivitelline space, the outside band the medium: same level) and a
    contour starting on the zona random-walked outward for every weight; the wide pair's gradient
    is smooth and points home there.

Everything else is F1d verbatim: the fits start from F1d's repaired tracked fits (work/f1d/*.npz,
keys t0_*), the temporal coupling weight is F1d's chosen lambda_T, K / lambda_B / the optimiser
schedule are untouched, and the manual masks are placed with the crop -> frame transforms that F1d
stored.  Nothing is trained.  lambda_R is chosen on the movies with train-split masks
(choose_lambda) by a rule fixed here before the run: among ALL weights (0 = F1d included) whose
pooled mean IoU on the train-split masks is within IOU_TOL of the best, the one with the smallest
label-free disagreement between contour and ring (mean over dev movies of the fraction of frames
with |r_contour - r_ring| > GAP_UM); ties go to the smaller weight.

Outputs: work/f1e/dev/movo_NN.npz (grid; keys r<lamR>_*), work/f1e/movo_NN.npz (final),
work/f1e/chosen.txt

Run: CUDA_VISIBLE_DEVICES=<free> bash scripts/run_f1e_gpu.sh dev <gpu> [i/n]   (then: choose, all)
"""
import argparse
import glob
import importlib.util
import math
import os
import sys
import time
import traceback

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("f1d", os.path.join(HERE, "step_f1d_oocytor_movies.py"))
f1d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f1d)

WORKE = os.path.join(f1d.PROJ, "work", "f1e")
LAM_R_GRID = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0]   # weight of the motion term, dev phase (synthetic: 30)
K_WIN = 2                                         # frames on either side of the motion window (15 min)
TEX_HP, TEX_LOC = 8.0, 2.5                        # px: high-pass sigma (0 = none), local-RMS window sigma
TEX_OUT = np.arange(13.0, 35.01, 3.0)             # px outside the circle: 2.9-7.9 um, i.e. beyond the zona
TEX_PAIRS = ((np.arange(2.0, 11.01, 3.0), TEX_OUT),   # narrow: 0.5-2.5 um inside -- a circle on the zona
             (np.arange(10.0, 35.01, 3.0), TEX_OUT))  # wide: 2.3-7.9 um inside -- a circle that collapsed inward
# (a third, "rim" pair 0.9-1.6 um inside was tried for the last 2 um of the way home: it only added
#  noise to the force, and as a latch it bought little -- f1e_gate_calib.py, 2026-12-11)
TEX_TRIM = 0.25                                   # share of the angles dropped at each end of a band contrast
TEX_IN_UM, TEX_OUT_UM = 0.5, 0.85                  # normalisation annulus, units of the tracked ring radius
GATE_C = (float(os.environ.get("F1E_GATE_CN", "0.21")),   # the latch opens where the NARROW or the WIDE contrast is
          float(os.environ.get("F1E_GATE_CW", "0.30")))   # below its threshold (calibrated on the manual masks' circles:
                                                  # 6 % false alarms on the frames where F1d is right, 63 % of the
                                                  # frames where it is wrong; env overrides: the synthetic test)
LATCH_MIN = 3                                      # a latch needs this many flagged frames within +- LATCH_WIN
LATCH_WIN = 5                                      # frames on either side: an excursion is a period, not a frame
TEX_CLIP = 2.5
IOU_TOL = 0.002                                   # lambda_R rule: within tol of the best mean IoU ...
GAP_UM = 2.0                                      # ... then the smallest contour-vs-ring disagreement
RUN_FR = int(round(60 / f1d.DT_MIN))               # frames: a disagreement longer than one hour
CHUNK = 24                                        # frames at a time for the motion cue


def key_of(lam_r):
    return f"r{lam_r:g}"


# ============================== the motion cue =========================================
def motion_gpu(x, k=K_WIN, hp=TEX_HP, loc=TEX_LOC, chunk=CHUNK):
    """x (T,H,W) float in [0,1] on the GPU -> P (T,H,W): local RMS (sigma loc) of the high-passed
    (sigma hp) deviation of each frame from the mean of its 2k+1 frame window.  High where the
    texture moves (cytoplasm), at the noise level where it is static (zona, medium)."""
    T, H, W = x.shape
    off = torch.arange(-k, k + 1, device=x.device)
    out = torch.empty((T, H, W), device=x.device)
    for s in range(0, T, chunk):
        idx = (torch.arange(s, min(T, s + chunk), device=x.device)[:, None] + off[None, :]).clamp(0, T - 1)
        n = idx.shape[0]
        xs = x[idx]                                                 # (n,2k+1,H,W)
        d = (xs - xs.mean(1, keepdim=True)).reshape(-1, 1, H, W)
        hpd = d - f1e_gblur_odd(d, hp) if hp > 0 else d
        out[s:s + n] = torch.sqrt(f1e_gblur_odd(hpd * hpd, loc).reshape(n, 2 * k + 1, H, W).mean(1) + 1e-8)
    return out


def f1e_gblur_odd(x, sigma):
    """f1d.gblur with the kernel forced to an odd length (an even kernel returns a canvas one
    pixel larger; harmless where F1d samples the blurred field itself, not for a second channel
    that has to match the edge field)"""
    k = int(math.ceil(6 * sigma)) | 1
    t = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    g = torch.exp(-0.5 * (t / sigma) ** 2)
    g = g / g.sum()
    x = F.conv2d(x, g.view(1, 1, 1, k), padding=(0, k // 2))
    return F.conv2d(x, g.view(1, 1, k, 1), padding=(k // 2, 0))


def motion_level(P, track):
    """P (T,H,W) motion cue; track (T,3) = the matched-filter rings (y, x, r) in px.
    -> (T,1,H,W): P / the cytoplasm level of the frame (median over the annulus 0.5-0.85 of the
    ring), clipped"""
    T, H, W = P.shape
    c = torch.as_tensor(np.asarray(track, np.float32), device=P.device)
    nth, nr = 48, 9
    th = torch.arange(nth, device=P.device, dtype=torch.float32) * (2 * math.pi / nth)
    fr = torch.linspace(TEX_IN_UM, TEX_OUT_UM, nr, device=P.device)
    yy = c[:, 0, None, None] + c[:, 2, None, None] * fr[None, :, None] * torch.sin(th)[None, None, :]
    xx = c[:, 1, None, None] + c[:, 2, None, None] * fr[None, :, None] * torch.cos(th)[None, None, :]
    grid = torch.stack([2 * xx / (W - 1) - 1, 2 * yy / (H - 1) - 1], -1).reshape(T, 1, nr * nth, 2)
    ref = F.grid_sample(P.unsqueeze(1), grid, mode="bilinear", padding_mode="border",
                        align_corners=True).reshape(T, -1).median(1).values.clamp(min=1e-6)     # (T,)
    return (P / ref[:, None, None]).clamp(0, TEX_CLIP).unsqueeze(1)


def band_contrast(P, x, y, c1, s1, pairs=TEX_PAIRS):
    """P (T,1,H,W) normalised cue; x, y (T,NTH) points of a star-shaped curve about its origin;
    c1, s1 (NTH,) = cos / sin of the sample angles (the radial unit vector).
    -> (T,NTH): for each band pair, the mean of P in the band inside the curve minus the same just
    outside it; averaged over the pairs"""
    Hc, Wc = P.shape[2], P.shape[3]

    def band(dd, sign):
        dd = torch.as_tensor(np.asarray(dd, np.float32), device=P.device)
        xx = x[:, :, None] + sign * dd[None, None] * c1[None, :, None]
        yy = y[:, :, None] + sign * dd[None, None] * s1[None, :, None]
        g = torch.stack([2 * xx / (Wc - 1) - 1, 2 * yy / (Hc - 1) - 1], -1).unsqueeze(1)
        g = g.reshape(P.shape[0], 1, x.shape[1] * len(dd), 2)
        v = F.grid_sample(P, g, mode="bilinear", padding_mode="zeros", align_corners=True)
        return v.reshape(P.shape[0], x.shape[1], len(dd)).mean(2)

    out = 0.0
    for d_in, d_out in pairs:
        out = out + band(d_in, -1.0) - band(d_out, 1.0)
    return out / len(pairs)


def trim_mean(v, trim=TEX_TRIM):
    """mean over the angles (dim 1) after dropping the given share at each end: one neighbour that
    moves, or one sector of the circle that is off, must not decide the contrast"""
    v = v.sort(1).values
    k = int(math.floor(trim * v.shape[1]))
    return v[:, k:v.shape[1] - k].mean(1)


def eq_circle(r, cx, cy, c1, s1):
    """equivalent circle of a contour r (T,nth) about its Fourier origin -> centre x, y (T,) and
    radius (T,), px: area centroid and sqrt(area / pi), invariant to the k = 1 origin trade-off"""
    area = math.pi * (r * r).mean(1)
    k = 2 * math.pi / (3 * area)
    return (cx + k * (r ** 3 * c1).mean(1), cy + k * (r ** 3 * s1).mean(1), torch.sqrt(area / math.pi))


def pairs_contrast(P, xq, yq, rq, c1, s1):
    """the band contrasts of a circle per frame -> one (T,) tensor per band pair (rim, narrow, wide)"""
    return tuple(trim_mean(band_contrast(P, xq[:, None] + rq[:, None] * c1[None], yq[:, None] + rq[:, None] * s1[None],
                                         c1, s1, pairs=(pair,))) for pair in TEX_PAIRS)


def latch_of(cn, cw, win=LATCH_WIN):
    """the LATCH (T,): 1 on the frames of a sustained excursion -- a frame is flagged when the narrow
    or the wide contrast of F1d's contour is below its threshold; at least LATCH_MIN flagged frames
    within +- win frames make a latch, which is then dilated by `win` frames on either side and
    tapered over the same span at its edges; 0 elsewhere.  The motion term acts on the latched
    frames only, with its full force."""
    flagged = ((GATE_C[0] - torch.as_tensor(cn) > 0) | (GATE_C[1] - torch.as_tensor(cw) > 0)).float()
    T = flagged.shape[0]
    if T <= 2 * win:
        return flagged
    count = F.conv1d(flagged.view(1, 1, -1), torch.ones(1, 1, 2 * win + 1, device=flagged.device), padding=win)
    core = (count >= LATCH_MIN).float()                  # (1,1,T): frames that belong to a sustained excursion
    L = F.max_pool1d(core, 2 * win + 1, 1, win)
    h = torch.hann_window(2 * win + 1, periodic=False, device=flagged.device)
    return F.conv1d(L, (h / h.max()).view(1, 1, -1), padding=win).view(-1).clamp(0.0, 1.0)


def circle_contrast(P, xq, yq, rq, c1, s1):
    """the motion cue P (n,1,H,W) about one circle per frame -- centre (xq, yq) and radius rq, px,
    (n,) -> the band contrast per frame (n,): trimmed mean over the angles of the band pairs"""
    return trim_mean(band_contrast(P, xq[:, None] + rq[:, None] * c1[None], yq[:, None] + rq[:, None] * s1[None],
                                   c1, s1))


# ============================== the fit ================================================
def fit_membrane(E, P, r0, init, lam_t=0.0, lam_r=0.0, stages=f1d.STAGES, trace=None, hook=None, latch=None):
    """F1d's fit_membrane (the F1c refine batched over the frames of one movie, the frames coupled
    through a second-difference penalty on the parameters) plus the region motion term.
    E (T,1,H,W) edge field and P (T,1,H,W) normalised cue on the GPU; init = F1d's repaired tracked
    parameters; r0 (T,) px only sets the scale of the centre coupling; latch (T,) = the frames the
    motion term acts on (None: from the init itself).  trace: a list that receives the mean contour
    radius (px) after every stage; hook(si, it, loss, par): called after every backward pass (tests)."""
    dev = E.device
    K = f1d.K_HARM
    c1, s1, ck, sk = f1d.trig_bank(K, f1d.NTH, dev)
    kk = torch.arange(1, K + 1, device=dev, dtype=torch.float32)
    wt = (kk ** 2 - 1.0) ** 2
    par = {k: torch.as_tensor(init[k], device=dev, dtype=torch.float32).clone().requires_grad_(True)
           for k in ("cx", "cy", "lr0", "a", "b")}
    cx, cy, lr0, a, b = (par[k] for k in ("cx", "cy", "lr0", "a", "b"))
    rref = float(torch.as_tensor(r0).median().clamp(min=1.0))

    def radius(dr=0.0):
        g = (a[:, :, None] * ck[None] + b[:, :, None] * sk[None]).sum(1)          # (T,nth)
        return torch.exp(lr0)[:, None] * torch.exp(0.7 * torch.tanh(g)) + dr

    def points(r):
        return cx[:, None] + r * c1[None], cy[:, None] + r * s1[None]

    def sample(Es, x, y):
        Hc, Wc = Es.shape[2], Es.shape[3]           # grid_sample coordinates: the whole canvas
        grid = torch.stack([2 * x / (Wc - 1) - 1, 2 * y / (Hc - 1) - 1], -1).unsqueeze(1)
        return F.grid_sample(Es, grid, mode="bilinear", padding_mode="zeros",
                             align_corners=True).reshape(Es.shape[0], f1d.NTH)

    def ridge_at(Es, r, d):
        x, y = points(r)
        xp, yp = points(r + d)
        xm, ym = points(r - d)
        return sample(Es, x, y) - 0.5 * (sample(Es, xp, yp) + sample(Es, xm, ym))

    def d2(x):
        return x[2:] - 2 * x[1:-1] + x[:-2]

    def coupling():
        return ((d2(lr0) ** 2).mean()
                + (((d2(a) ** 2 + d2(b) ** 2) * wt[None]).sum(1) / wt.sum()).mean()
                + ((d2(cx) ** 2 + d2(cy) ** 2) / rref ** 2).mean())

    def bend():
        return (wt[None] * (a * a + b * b)).sum(1) / wt.sum()

    def motion(r):
        """the motion contrast of ONE frame's contour, per frame, for each band pair separately:
        the band contrast of the motion cue about the equivalent circle of the contour"""
        return pairs_contrast(P, *eq_circle(r, cx, cy, c1, s1), c1, s1)

    Es, d = E, 1.5 * f1d.EDGE_SIG
    L = torch.zeros(E.shape[0], device=E.device)             # the latch: the frames the motion term acts on
    if lam_r > 0:
        with torch.no_grad():                               # by default: where the fit STARTS off the oolemma
            if latch is None:
                latch = latch_of(*motion(radius()))         # the narrow and the wide contrast
            L = torch.as_tensor(latch, device=E.device, dtype=torch.float32)
    for si, (sigma, iters, lr_c, lr_s) in enumerate(stages):
        Es, d = f1d.gblur(E, sigma), 1.5 * sigma
        opt = torch.optim.Adam([{"params": [cx, cy], "lr": lr_c},
                                {"params": [lr0, a, b], "lr": lr_s}])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda it: 0.1 + 0.45 * (1 + math.cos(math.pi * it / iters)))
        for it in range(iters):
            opt.zero_grad()
            r = radius()
            per = -ridge_at(Es, r, d).mean(1) + f1d.LAM_B * bend()
            if lam_r > 0:
                # the LATCH decides WHETHER to pull (latched frames only); WHERE is left to the mean of
                # the two contrasts -- the wide pair's gradient is smooth where the narrow one is flat
                per = per - lam_r * L * torch.stack(motion(r)).mean(0)
            loss = per.mean()
            if lam_t > 0:
                loss = loss + lam_t * coupling()
            loss.backward()
            if hook is not None:
                hook(si, it, float(loss), par)
            opt.step()
            sched.step()
        if trace is not None:
            trace.append(float(torch.exp(lr0).mean()))
    with torch.no_grad():
        out = {k: v.detach().float().cpu().numpy() for k, v in par.items()}
        r = radius()
        out["ridge"] = ridge_at(Es, r, d).mean(1).cpu().numpy()
        out["motion"], out["motion_w"] = (v.cpu().numpy() for v in motion(r))
        out["latch"] = L.cpu().numpy()
    return out


def gated(fit):
    """share of the frames on which the gate of the motion term was latched open"""
    return float(np.mean(np.asarray(fit["latch"]) > 0))


# ============================== scoring ================================================
def gt_masks(z, H, W):
    """the manual oolemma of every masked frame in frame coords, from the crop -> frame transform
    F1d stored -> G, V (m,H,W) bool: mask, and the window in which the manual mask is defined"""
    m = len(z["gt_frame"])
    G = np.zeros((m, H, W), bool)
    V = np.zeros((m, H, W), bool)
    for i in range(m):
        gt = np.asarray(Image.open(os.path.join(f1d.SEG, str(z["gt_split"][i]), "mask",
                                                str(z["gt_stem"][i])))) > 127
        oy, ox = (float(v) for v in z["gt_off"][i])
        s = float(z["gt_scale"][i])
        G[i] = f1d.gt_in_frame(gt, s, oy, ox, H, W)
        V[i] = f1d.gt_in_frame(np.ones_like(gt), s, oy, ox, H, W)
    return G, V


def eq_radius(par, key):
    """equivalent radius (um) of the contour stored under key"""
    return f1d.eq_radius({"a": par[key + "_a"], "b": par[key + "_b"], "lr0": par[key + "_lr0"]}) \
        * float(par["px_um"])


def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def train_mask(z):
    """bool over the masked frames of a movie: True where the manual mask is from the Oocytor train
    split (a movie without masks stores an empty float array: compare as text)"""
    return np.asarray(z["gt_split"]).astype("U8") == "exp2"


# ============================== per-movie job ==========================================
def process(mid, path, lams_r, lam_t):
    t0 = time.time()
    base = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
    arr = f1d.read_movie(path)                                   # (T,H,W)
    x = f1d.load_frames(arr, f1d.PX_MOVIE / f1d.PX_WORK)
    del arr
    T, H, W = x.shape
    track = np.asarray(base["track"], np.float32)
    E = f1d.edge_field_gpu(x)
    P = motion_level(motion_gpu(x), track)
    del x
    rt = torch.tensor(track[:, 2], device=E.device)
    init = {k: np.asarray(base[f"t0_{k}"], np.float32) for k in ("cx", "cy", "lr0", "a", "b")}
    # the latch: the frames on which F1d's 4-D contour is off the oolemma (the contour the gate was
    # calibrated on), dilated and tapered; the same for every lambda_R of the grid
    key4 = f"t{lam_t:g}" if f"t{lam_t:g}_lr0" in base.files else "t0"
    with torch.no_grad():
        c1, s1, ck, sk = f1d.trig_bank(f1d.K_HARM, f1d.NTH, E.device)
        p4 = {k: torch.as_tensor(np.asarray(base[f"{key4}_{k}"], np.float32), device=E.device)
              for k in ("cx", "cy", "lr0", "a", "b")}
        g = (p4["a"][:, :, None] * ck[None] + p4["b"][:, :, None] * sk[None]).sum(1)
        r4 = torch.exp(p4["lr0"])[:, None] * torch.exp(0.7 * torch.tanh(g))
        c4 = pairs_contrast(P, *eq_circle(r4, p4["cx"], p4["cy"], c1, s1), c1, s1)
        latch = latch_of(*c4)                         # the narrow and the wide contrast
    out = dict(mid=np.array(mid), T=np.array(T), hw=np.array([H, W]), px_um=np.array(f1d.PX_WORK),
               track=track, t_h=np.arange(T, dtype=np.float32) * f1d.DT_MIN / 60.0,
               lam_r=np.array(lams_r, np.float32), latch=latch.cpu().numpy(),
               **{k: v.cpu().numpy() for k, v in zip(("f1d_motion", "f1d_motion_w"), c4)})
    for k in ("gt_frame", "gt_split", "gt_stem", "gt_ncc", "gt_scale", "gt_off", "gt_r_um"):
        out[k] = base[k]
    m = len(base["gt_frame"])
    iou = np.full((len(lams_r), m), np.nan)
    mad = np.full((len(lams_r), m), np.nan)
    G, V = gt_masks(base, H, W) if m else (None, None)
    gi = [int(v) for v in base["gt_frame"]]
    for si, lam_r in enumerate(lams_r):
        key = key_of(lam_r)
        fit = fit_membrane(E, P, rt, init=init, lam_t=lam_t, lam_r=lam_r, latch=latch)
        for k, v in fit.items():
            out[f"{key}_{k}"] = v
        out[f"{key}_gated"] = np.array(gated(fit))
        if m:
            for i, pr in enumerate(f1d.contour_masks(fit, gi, H, W)):
                iou[si, i], mad[si, i], _ = f1d.seg_metrics(pr & V[i], G[i], math.hypot(H, W))
        # the lambda_R = 0 fit must reproduce F1d's 4-D contour (same init, same schedule)
        if lam_r == 0 and f"t{lam_t:g}_lr0" in base.files:
            d_r = np.abs(np.exp(fit["lr0"]) - np.exp(base[f"t{lam_t:g}_lr0"])) * f1d.PX_WORK * 1000
            out["recheck_nm"] = np.array([np.median(d_r), d_r.max()])
    del E, P
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    out["gt_iou"], out["gt_mad"] = iou, mad
    return out, time.time() - t0


# ============================== the rule ===============================================
def choose_lambda(outd):
    """lambda_R rule (fixed in the docstring): the smallest contour-ring disagreement among ALL the
    weights (0 = F1d) whose pooled mean IoU on train-split masks is within IOU_TOL of the best.
    Writes work/f1e/chosen.txt."""
    files = sorted(glob.glob(os.path.join(outd, "movo_*.npz")))
    if not files:
        raise SystemExit(f"no dev outputs in {outd}")
    lam_t = float(open(os.path.join(f1d.WORK, "chosen.txt")).read().split()[0])
    z = np.load(files[0])
    lams = [float(v) for v in z["lam_r"]]
    iou = {s: [] for s in lams}                 # train-split masked frames
    iou_bad = {s: [] for s in lams}             # all masked frames of the movies where F1d
    div = {s: [] for s in lams}                 # disagrees with its ring for more than an hour
    run = {s: [] for s in lams}                 # per movie: fraction of frames with gap > GAP_UM, longest run
    n_tr, n_bad = 0, 0
    for f in files:
        z = np.load(f)
        mid = int(z["mid"])
        b = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
        ring = np.asarray(b["track"][:, 2], np.float32) * float(z["px_um"])
        g0 = np.abs(eq_radius(b, f"t{lam_t:g}") - ring) > GAP_UM
        is_bad = longest_run(g0) > RUN_FR
        n_bad += int(is_bad)
        tr = train_mask(z)
        for si, s in enumerate(z["lam_r"]):
            if tr.any():
                iou[s].append(z["gt_iou"][si][tr])
                n_tr += int(tr.sum()) if si == 0 else 0
            if is_bad and len(z["gt_frame"]):
                iou_bad[s].append(z["gt_iou"][si])
            g = np.abs(eq_radius(z, key_of(s)) - ring) > GAP_UM
            div[s].append(g.mean())
            run[s].append(longest_run(g))

    def pooled(v):
        return float(np.nanmean(np.concatenate(v))) if v else float("nan")

    rk = [float(v) for v in z["recheck_nm"]] if "recheck_nm" in z.files else [float("nan")] * 2
    print(f"[dev] lambda_R grid: {len(files)} movies ({n_tr} train-split masks; {n_bad} movies where the "
          f"F1d contour disagrees with its ring for more than 1 h); lambda_T={lam_t:g}; last recheck of the "
          f"lambda_R = 0 fit against F1d: {rk[0]:.1f} / {rk[1]:.1f} nm (median / max)", flush=True)
    res = [(s, pooled(iou[s]), float(np.mean(div[s])), int(sum(r > RUN_FR for r in run[s])),
            pooled(iou_bad[s])) for s in lams]
    for s, miou, dv, nrun, mb in res:
        print(f"[dev]   lambda_R {s:<6g} mean IoU {miou:.4f}   frames with |r_contour - r_ring| > {GAP_UM} um: "
              f"{dv * 100:5.1f} %   movies with a run > 1 h: {nrun:3d}"
              + (f"   IoU on those movies: {mb:.4f}" if np.isfinite(mb) else "")
              + ("   (= F1d recomputed)" if s == 0 else ""), flush=True)
    best = max(r[1] for r in res)
    elig = [r for r in res if r[1] >= best - IOU_TOL]
    chosen = sorted(elig, key=lambda r: (round(r[2], 6), r[0]))[0][0]
    open(os.path.join(WORKE, "chosen.txt"), "w").write(f"{chosen:g}\n")
    print(f"[dev] chosen lambda_R = {chosen:g}   (best mean IoU {best:.4f}, tolerance {IOU_TOL}; smallest gap "
          f"among the eligible weights, ties to the smaller weight)", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="movies with train-split masks, lambda_R grid")
    ap.add_argument("--all", action="store_true", help="all movies with the chosen lambda_R")
    ap.add_argument("--choose", action="store_true", help="apply the rule to the dev outputs")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--movies", default="", help="--all: only these movies (comma separated ids)")
    ap.add_argument("--lam-r", type=float, default=None,
                    help="--all: this weight instead of chosen.txt (outputs carry their weight, so a later "
                         "--all reuses them only if it runs the same weight)")
    args = ap.parse_args()
    os.makedirs(WORKE, exist_ok=True)
    lam_p = os.path.join(f1d.WORK, "chosen.txt")
    lam_t = float(open(lam_p).read().split()[0]) if os.path.exists(lam_p) else 0.0
    movies = f1d.list_movies()
    sh, n = (int(v) for v in args.shard.split("/"))
    movies = [m for i, m in enumerate(movies) if i % n == sh]

    if args.dev or args.choose:
        outd = os.path.join(WORKE, "dev")
        os.makedirs(outd, exist_ok=True)
        if not args.choose:
            ids = {int(os.path.basename(p)[5:-4])
                   for p in glob.glob(os.path.join(f1d.WORK, "dev", "movo_*.npz"))}
            todo = [(mid, p) for mid, p in movies if mid in ids
                    and os.path.exists(os.path.join(f1d.WORK, f"movo_{mid}.npz"))]
            if args.limit:
                todo = todo[:args.limit]
            print(f"[dev] {len(todo)} movies with train-split masks; lambda_T={lam_t:g}; K={f1d.K_HARM} "
                  f"lambda_B={f1d.LAM_B:g}; lambda_R grid {LAM_R_GRID}; motion window +-{K_WIN} frames, "
                  f"high-pass {TEX_HP:g} px, local RMS {TEX_LOC:g} px, bands (px) {TEX_PAIRS}", flush=True)
            t0 = time.time()
            for i, (mid, path) in enumerate(todo):
                outp = os.path.join(outd, f"movo_{mid}.npz")
                if os.path.exists(outp):
                    continue
                try:
                    out, dt = process(mid, path, LAM_R_GRID, lam_t)
                    np.savez_compressed(outp, **out)
                    mi = [float(np.nanmean(v)) if len(v) else float("nan") for v in out["gt_iou"]]
                    rk = out.get("recheck_nm", np.array([np.nan, np.nan]))
                    print(f"[dev] {i + 1}/{len(todo)} movo_{mid}  T={int(out['T'])}  gt={len(out['gt_frame'])}  "
                          f"IoU by lambda_R {[round(v, 3) for v in mi]}  gate open "
                          f"{[round(float(out[key_of(l) + '_gated']), 2) for l in LAM_R_GRID]}  recheck nm med/max "
                          f"{rk[0]:.1f}/{rk[1]:.1f}  {dt:.1f}s  (total {time.time() - t0:.0f}s)", flush=True)
                except Exception as e:
                    print(f"[dev] movo_{mid} FAILED: {e!r}", flush=True)
                    traceback.print_exc()
        if n == 1:
            choose_lambda(outd)
        else:                                   # a shard sees only its own outputs: no rule here
            print(f"[dev] shard {args.shard} finished; run --choose once every shard is done",
                  flush=True)
        return

    if args.all:
        cp = os.path.join(WORKE, "chosen.txt")
        if args.lam_r is None:
            if not os.path.exists(cp):
                raise SystemExit("run --dev first (no chosen.txt)")
            lam_r = float(open(cp).read().split()[0])
        else:
            lam_r = args.lam_r
        todo = movies[:args.limit] if args.limit else movies
        if args.movies:
            want = {int(v) for v in args.movies.split(",")}
            todo = [(mid, p) for mid, p in todo if mid in want]
        print(f"[all] {len(todo)} movies (shard {args.shard}); lambda_T={lam_t:g} lambda_R={lam_r:g}",
              flush=True)
        t0 = time.time()
        ndone = 0
        for i, (mid, path) in enumerate(todo):
            outp = os.path.join(WORKE, f"movo_{mid}.npz")
            if not os.path.exists(os.path.join(f1d.WORK, f"movo_{mid}.npz")):
                continue
            if os.path.exists(outp):                  # done before -- but only with the same weight
                try:
                    if abs(float(np.load(outp)["lam_r"][0]) - lam_r) < 1e-9:
                        continue
                except Exception:
                    pass
            ndone += 1
            try:
                out, dt = process(mid, path, [lam_r], lam_t)
                np.savez_compressed(outp, **out)
                mv = out[key_of(lam_r) + "_motion"]
                print(f"[all] {i + 1}/{len(todo)} movo_{mid}  T={int(out['T'])}  gt={len(out['gt_frame'])}  "
                      f"IoU {[float(np.nanmean(v)) if len(v) else float('nan') for v in out['gt_iou']]}  "
                      f"motion contrast {float(np.median(mv)):+.3f}, gate open in "
                      f"{float(out[key_of(lam_r) + '_gated']) * 100:.0f} % of the frames  "
                      f"{dt:.1f}s  (total {time.time() - t0:.0f}s)", flush=True)
            except Exception as e:
                print(f"[all] movo_{mid} FAILED: {e!r}", flush=True)
                traceback.print_exc()
        print(f"[all] done: {ndone} processed in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
