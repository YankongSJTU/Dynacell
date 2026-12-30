#!/usr/bin/env python
"""step_f15a_tier12_nantes.py -- experiment A of the expert review: run the Tier-1 (Helfrich-Fourier
membrane, F1d/F1f/F1g operators verbatim) and Tier-2 (stream-function incompressible Stokes inversion,
F11 operator verbatim) on the Nantes HUMAN EMBRYO cohort that Tier 3 is pretrained on, to produce
zero-label biophysical phenotype features (membrane radius / asymmetry / area rate, planar tissue flow
speed / radial component / enstrophy, forward-backward consistency, drift) and to close the three-tier loop.

Input: work/f15a/fine_f0.npy + fine_meta.npz (step_f15a_fine_cache.py): raw ~15-min F0 frames <= 48 h,
crop around the embryo, 256 x 256.  Only frames <= 48 h are ever read.

Per embryo:
  * motion cue  P = motion_level(motion_gpu(x), track)     (F1e, +/-2-frame local RMS, normalised by the
    level in the 0.5-0.85 r annulus); edge field E = edge_field_gpu(x) (F1d); track from the texture mask
  * Tier-1 'f1d' : fit_local_f1g(..., lam_l=0)              (Helfrich + tension + temporal coupling, no force)
  * Tier-1 'f1g' : fit_local_f1g(..., lam_l=30, tau_out=0.78) (per-ray motion-variance step force + outer-zona gate,
                   the published dynamic-gate operator of the 0.943-IoU Oocytor result)
    both started from the texture track * 1.08 (i.e. on/near the zona): 'f1d' tends to stay on the zona,
    'f1g' is pulled back onto the embryo (blastomere-cluster) boundary -- the excursion scenario of F1f/F1g
  * Tier-2: invert_flow on consecutive pairs inside the 'f1g' contour (eroded), flow_stats, in um/h;
    controls: backward-pair cosine (cons), consecutive-flow cosine (tc), phase-correlation drift
Outputs: work/f15a/tier12/s<shard>/<i>.npz, results/f15a_tier12_qc_s<shard>.png
Run: CUDA_VISIBLE_DEVICES=<g> python -I scripts/step_f15a_tier12_nantes.py --shard i/n
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
HERE = os.path.join(PROJ, "scripts")
OUTA = os.environ.get("F15A_OUT") or os.path.join(PROJ, "work", "f15a")     # F15A_OUT: smoke-test cache directory
RES = os.environ.get("F15_RES") or os.path.join(PROJ, "results")      # F15_RES: smoke-test output directory
os.makedirs(RES, exist_ok=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f11 = load("f11", os.path.join(HERE, "step_f11_oocytor_flow.py"))
f1g = load("f1g", os.path.join(HERE, "step_f1g_local.py"))
f1f = f1g.f1f
f1e = f1f.f1e
f1d = f1f.f1d
NTH, K = f1d.NTH, f1d.K_HARM
DEV = "cuda" if torch.cuda.is_available() else "cpu"
PX256 = 1.05                      # nominal um / px of the 256-res Nantes frames (zona ~110 px ~ 115 um)
R_ZONA256 = 56.0                  # population prior: zona-pellucida radius in px at 256-res (cohort median of the texture mask)
LAM_L_F1G, TAU_OUT_F1G = 30.0, 0.78
CHUNK = 32


def lam_t_default():
    p = os.path.join(PROJ, "work", "f1d", "chosen.txt")
    if os.path.exists(p):
        try:
            return float(open(p).read().strip().split()[0])
        except Exception:
            pass
    return 3000.0


def otsu(v):
    h, e = np.histogram(v, bins=256)
    p = h.astype(np.float64) / max(h.sum(), 1)
    w0 = np.cumsum(p)
    m = np.cumsum(p * np.arange(256))
    mt = m[-1]
    sb = (mt * w0 - m) ** 2 / np.maximum(w0 * (1 - w0), 1e-12)
    return e[int(np.argmax(sb)) + 1]


def pct(x, q):
    return torch.quantile(x.reshape(x.shape[0], -1)[:, ::37], q, dim=1)


def load_fine(i, fm, x):
    o0, o1 = int(fm["offsets"][i]), int(fm["offsets"][i + 1])
    L = o1 - o0
    hours = np.asarray(fm["hours"][i], np.float32)
    if L == 0:
        return None
    fr = np.ascontiguousarray(x[o0:o1]).copy()
    valid = np.asarray(fm["valid"][i])[:L].copy()
    if not valid.all():                                   # an unreadable frame takes the previous readable one
        for t in range(L):
            if not valid[t]:
                fr[t] = fr[t - 1] if t > 0 else fr[t + 1]
    t = torch.from_numpy(fr).to(DEV).float()
    lo, hi = pct(t, 0.005), pct(t, 0.995)
    xx = ((t - lo[:, None, None]) / (hi - lo).clamp(min=1e-6)[:, None, None]).clamp(0, 1)
    half = float(fm["half256"][i])
    px_crop = PX256 * (2.0 * half) / float(fm["out_s"])
    return dict(x=xx, hours=hours[:L], valid=valid, L=L, px_crop=px_crop, r_eq256=float(fm["r_eq256"][i]),
                half256=half, center256=fm["center256"][i], located=bool(fm["located_ok"][i]))


def track_from_texture(Pm, r_fallback):
    """Pm (T,H,W) raw motion cue -> per-frame (cy, cx, r) of the moving-texture region (largest component),
    median-filtered over time; falls back to the crop centre with r_fallback."""
    T, H, W = Pm.shape
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.sqrt((yy - H / 2) ** 2 + (xx - W / 2) ** 2)
    Pn = Pm.cpu().numpy()
    tr = np.zeros((T, 3), np.float32)
    for t in range(T):
        p = Pn[t]
        inner = p[rr < 0.45 * W]
        thr = 0.5 * np.percentile(inner, 98)
        m = (p > thr) & (rr < 0.45 * W)
        lab, n = ndi.label(m)
        if n == 0:
            tr[t] = (H / 2, W / 2, r_fallback)
            continue
        sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        comp = lab == k
        cy, cx = ndi.center_of_mass(comp)
        r_eq = math.sqrt(float(sizes[k - 1]) / math.pi)
        if not (0.03 * W <= r_eq <= 0.35 * W) or math.hypot(cy - H / 2, cx - W / 2) > 0.3 * W:
            tr[t] = (H / 2, W / 2, r_fallback)
        else:
            tr[t] = (cy, cx, r_eq)
    tr[:, 0] = ndi.median_filter(tr[:, 0], size=7, mode="nearest")
    tr[:, 1] = ndi.median_filter(tr[:, 1], size=7, mode="nearest")
    tr[:, 2] = ndi.median_filter(tr[:, 2], size=7, mode="nearest")
    for c in range(3):
        tr[:, c] = ndi.gaussian_filter1d(tr[:, c], 2.0, mode="nearest")
    return tr


def phase_corr_shift(a, b):
    """integer pixel shift of frame b relative to a (phase correlation), (dy, dx)"""
    A = np.fft.fft2(a - a.mean())
    B = np.fft.fft2(b - b.mean())
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-9
    c = np.fft.ifft2(R).real
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    dy = iy if iy <= a.shape[0] // 2 else iy - a.shape[0]
    dx = ix if ix <= a.shape[1] // 2 else ix - a.shape[1]
    return dy, dx


def contour_radius_stats(par, dev):
    """per-frame equivalent radius (um), area (um^2), asymmetry (sum k^2 (a^2+b^2)), bending proxy"""
    c1, s1, ck, sk = f1d.trig_bank(K, 360, dev)
    a = torch.as_tensor(par["a"], device=dev)
    b = torch.as_tensor(par["b"], device=dev)
    g = (a[:, :, None] * ck[None] + b[:, :, None] * sk[None]).sum(1)
    r = torch.exp(torch.as_tensor(par["lr0"], device=dev))[:, None] * torch.exp(0.7 * torch.tanh(g))      # (T,360)
    area = 0.5 * (r ** 2).sum(1) * (2 * math.pi / 360)
    kk = torch.arange(1, K + 1, device=dev, dtype=torch.float32)
    asym = ((a ** 2 + b ** 2) * kk[None] ** 2).sum(1)
    return dict(r_eq=torch.sqrt(area / math.pi).cpu().numpy(), area=area.cpu().numpy(), asym=asym.cpu().numpy(),
                r_mean=r.mean(1).cpu().numpy(), r_min=r.min(1).values.cpu().numpy(), r_max=r.max(1).values.cpu().numpy())


def fit_embryo(E, P, X, r0, init, lam_t, lam_l, tau_out, track, lam_c=10.0, lam_r=5.0, stages=f1d.STAGES):
    """The F1d/F1f/F1g 4-D membrane fit (fit_local_f1g, dynamic gate) with two soft priors that make it
    applicable to embryos sitting next to the micro-well wall: the contour centre is tied to the
    moving-texture track (lam_c) and the mean radius to the track radius (lam_r).  Helfrich bending
    (LAM_B), temporal coupling (lam_t), the per-ray motion-variance step force (lam_l) and the outer-zona
    tangential gate (tau_out) are the published operators, unchanged."""
    dev = E.device
    c1, s1, ck, sk = f1d.trig_bank(K, NTH, dev)
    kk = torch.arange(1, K + 1, device=dev, dtype=torch.float32)
    wt = (kk ** 2 - 1.0) ** 2
    par = {k: torch.as_tensor(init[k], device=dev, dtype=torch.float32).clone().requires_grad_(True)
           for k in ("cx", "cy", "lr0", "a", "b")}
    cx, cy, lr0, a, b = (par[k] for k in ("cx", "cy", "lr0", "a", "b"))
    cx_tr = torch.as_tensor(track[:, 1], device=dev, dtype=torch.float32)
    cy_tr = torch.as_tensor(track[:, 0], device=dev, dtype=torch.float32)
    lr_tr = torch.log(torch.as_tensor(track[:, 2] * 1.08, device=dev, dtype=torch.float32).clamp(min=2.0))
    rref = float(torch.as_tensor(r0).median().clamp(min=1.0))

    def radius():
        g = (a[:, :, None] * ck[None] + b[:, :, None] * sk[None]).sum(1)
        return torch.exp(lr0)[:, None] * torch.exp(0.7 * torch.tanh(g))

    def points(r):
        return cx[:, None] + r * c1[None], cy[:, None] + r * s1[None]

    def sample(Es, x, y):
        Hc, Wc = Es.shape[2], Es.shape[3]
        grid = torch.stack([2 * x / (Wc - 1) - 1, 2 * y / (Hc - 1) - 1], -1).unsqueeze(1)
        return F.grid_sample(Es, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(Es.shape[0], NTH)

    def ridge_at(Es, r, d):
        x, y = points(r)
        xp, yp = points(r + d)
        xm, ym = points(r - d)
        return sample(Es, x, y) - 0.5 * (sample(Es, xp, yp) + sample(Es, xm, ym))

    def d2(v):
        return v[2:] - 2 * v[1:-1] + v[:-2]

    def coupling():
        return ((d2(lr0) ** 2).mean()
                + (((d2(a) ** 2 + d2(b) ** 2) * wt[None]).sum(1) / wt.sum()).mean()
                + ((d2(cx) ** 2 + d2(cy) ** 2) / rref ** 2).mean())

    def bend():
        return (wt[None] * (a * a + b * b)).sum(1) / wt.sum()

    use_gate = tau_out < 100.0 and X is not None
    Es, d = E, 1.5 * f1d.EDGE_SIG
    for sigma, iters, lr_c, lr_s in stages:
        Es, d = f1d.gblur(E, sigma), 1.5 * sigma
        opt = torch.optim.Adam([{"params": [cx, cy], "lr": lr_c}, {"params": [lr0, a, b], "lr": lr_s}])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: 0.1 + 0.45 * (1 + math.cos(math.pi * it / iters)))
        for it in range(iters):
            opt.zero_grad()
            r = radius()
            per = -ridge_at(Es, r, d).mean(1) + f1d.LAM_B * bend()
            if lam_l > 0:
                w, _, _ = f1g.ray_state_f1g(P, X, cx, cy, r, c1, s1, tau_out=tau_out)
                per = per + lam_l * (w * r).mean(1)
            loss = per.mean() + lam_t * coupling() \
                + lam_c * (((cx - cx_tr) ** 2 + (cy - cy_tr) ** 2) / rref ** 2).mean() + lam_r * ((lr0 - lr_tr) ** 2).mean()
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        out = {k: v.detach().float().cpu().numpy() for k, v in par.items()}
        r = radius()
        out["ridge"] = ridge_at(Es, r, d).mean(1).cpu().numpy()
        if use_gate or lam_l > 0:
            w, s_star, out_r = f1g.ray_state_f1g(P, X, cx, cy, r, c1, s1, tau_out=tau_out)
            out["w_in"] = (w > 0).float().mean(1).cpu().numpy()
            out["outer_ratio"] = out_r.median(1).values.cpu().numpy()
            out["s_star"] = torch.nan_to_num(s_star, nan=0.0).median(1).values.cpu().numpy()
        else:
            out["w_in"] = np.zeros(L_of(out))
            out["outer_ratio"] = np.zeros(L_of(out))
            out["s_star"] = np.zeros(L_of(out))
        out["center_offset_px"] = np.hypot(out["cx"] - track[:, 1], out["cy"] - track[:, 0])
        out["radius_ratio"] = np.exp(out["lr0"]) / np.maximum(track[:, 2], 1e-6)
    return out


def L_of(out):
    return len(out["cx"])


@torch.no_grad()
def ring_scores(prof):
    """prof (..., nth) edge samples on a ring -> score (...,): mean edge x quadrant balance.  The zona
    pellucida is a COMPLETE ring (edge support in all four quadrants); the micro-well wall is a strong
    partial arc (its lower quadrants are empty) -> balance -> 0."""
    q = prof.reshape(*prof.shape[:-1], 4, prof.shape[-1] // 4).mean(-1)
    bal = q.min(-1).values / q.max(-1).values.clamp(min=1e-6)
    return prof.mean(-1) * bal


@torch.no_grad()
def detect_ring(E_avg, r_prior, c_step=4.0, c_range=16.0, nth=96, r_lo=0.8, r_hi=1.2, r_step=2.0, sigma=1.0):
    """ring matched filter with an ABSOLUTE size prior on the time-averaged edge field E_avg (1,1,H,W).
    Centres on a +-c_range grid around the crop centre (the cache centres the embryo), radii in
    [r_lo, r_hi] x r_prior.  -> (score, r, cy, cx, balance, mean_edge)."""
    _, _, H, W = E_avg.shape
    E = f11.gblur(E_avg, sigma)
    th = torch.arange(nth, device=E.device) * (2 * math.pi / nth)
    ct, st = torch.cos(th), torch.sin(th)
    rs = torch.arange(r_lo * r_prior, r_hi * r_prior + 1e-6, r_step, device=E.device)
    off = torch.arange(-c_range, c_range + 1e-6, c_step, device=E.device)
    best = (-1.0, float(r_prior), H / 2.0, W / 2.0, 0.0, 0.0)
    for r in rs:
        for oy in off:
            for ox in off:
                yy = H / 2.0 + oy + r * st
                xx = W / 2.0 + ox + r * ct
                g = torch.stack([2 * xx / (W - 1) - 1, 2 * yy / (H - 1) - 1], -1).reshape(1, 1, -1, 2)
                prof = F.grid_sample(E, g, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)
                q = prof.reshape(4, nth // 4).mean(-1)
                bal = float(q.min() / q.max().clamp(min=1e-6))
                sc = float(prof.mean()) * bal
                if sc > best[0]:
                    best = (sc, float(r), float(H / 2.0 + oy), float(W / 2.0 + ox), bal, float(prof.mean()))
    return best


@torch.no_grad()
def ring_radius_series(E, cy, cx, r_prior, nth=96, r_lo=0.8, r_hi=1.2, r_step=1.0, sigma=1.0):
    """per-frame ring radius at a fixed centre (same score), E (T,1,H,W) -> (T,) radius, (T, n_r) scores"""
    T = E.shape[0]
    Es = f11.gblur(E, sigma)
    th = torch.arange(nth, device=E.device) * (2 * math.pi / nth)
    rs = torch.arange(r_lo * r_prior, r_hi * r_prior + 1e-6, r_step, device=E.device)
    yy = cy + rs[:, None] * torch.sin(th)[None]
    xx = cx + rs[:, None] * torch.cos(th)[None]
    Hc, Wc = E.shape[2], E.shape[3]
    g = torch.stack([2 * xx / (Wc - 1) - 1, 2 * yy / (Hc - 1) - 1], -1).reshape(1, 1, -1, 2).expand(T, 1, -1, 2)
    prof = F.grid_sample(Es, g, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(T, len(rs), nth)
    score = ring_scores(prof)
    return rs[score.argmax(1)].cpu().numpy(), score.cpu().numpy()


def run_embryo(i, d, lam_t, qc):
    dev = DEV
    x, hours, L = d["x"], d["hours"], d["L"]
    H, W = x.shape[1], x.shape[2]
    px = d["px_crop"]
    r_prior = float(R_ZONA256 * (W / (2.0 * d["half256"])))                           # population prior: zona radius in crop px
    E = f1d.edge_field_gpu(x)                                                 # (T,1,H,W)
    score, r_ring, cy0, cx0, ring_bal, ring_mean = detect_ring(E.mean((0, 1), keepdims=True), r_prior)
    contrast = float(ring_mean / max(float(E.mean((0, 1)).mean()), 1e-6))
    r_ser, _ = ring_radius_series(E, float(cy0), float(cx0), r_prior)             # diagnostic only
    track = np.stack([np.full(L, cy0, np.float32), np.full(L, cx0, np.float32), np.full(L, r_ring, np.float32)], 1)   # (T,3) cy, cx, r
    Pm = f1e.motion_gpu(x)
    P = f1e.motion_level(Pm, track)                                           # (T,1,H,W)
    del Pm
    X = x[:, None].contiguous()
    f1g.PX = px                                                               # um -> px for the ray bands (module global)
    init = dict(cx=track[:, 1].copy(), cy=track[:, 0].copy(), lr0=np.log(track[:, 2]).astype(np.float32),
                a=np.zeros((L, K), np.float32), b=np.zeros((L, K), np.float32))
    r0 = track[:, 2].astype(np.float32)
    t0 = time.time()
    out_d = fit_embryo(E, P, X, r0, init, lam_t=lam_t, lam_l=0.0, tau_out=999.0, track=track)
    out_g = fit_embryo(E, P, X, r0, init, lam_t=lam_t, lam_l=LAM_L_F1G, tau_out=TAU_OUT_F1G, track=track)
    t_fit = time.time() - t0
    st_d = contour_radius_stats(out_d, dev)
    st_g = contour_radius_stats(out_g, dev)
    del E, P
    torch.cuda.empty_cache()

    # ---- Tier-2 on the 'f1g' contour: planar incompressible Stokes flow per consecutive pair ----
    par = {"cx": out_g["cx"], "cy": out_g["cy"], "lr0": out_g["lr0"], "a": out_g["a"], "b": out_g["b"]}
    par_d = {"cx": out_d["cx"], "cy": out_d["cy"], "lr0": out_d["lr0"], "a": out_d["a"], "b": out_d["b"]}
    masks = torch.from_numpy(f11.contour_masks(par, H, W)).to(dev).float().unsqueeze(1)
    masks_d = torch.from_numpy(f11.contour_masks(par_d, H, W)).to(dev).float().unsqueeze(1)
    erode_k = int(max(2, round(2.0 / px)))
    f11.BAND = int(max(3, round(3.0 / px)))
    interior = f11.erode(masks, erode_k)
    interior_d = f11.erode(masks_d, erode_k)
    bn_x, bn_y, band = f11.boundary(masks)
    hp = f11.highpass(X)                                                     # (T,1,H,W): f11 operators expect a channel axis
    cy = torch.as_tensor(par["cy"], device=dev, dtype=torch.float32)
    cx = torch.as_tensor(par["cx"], device=dev, dtype=torch.float32)
    cy_d = torch.as_tensor(par_d["cy"], device=dev, dtype=torch.float32)
    cx_d = torch.as_tensor(par_d["cx"], device=dev, dtype=torch.float32)
    dt_h = np.diff(hours)
    pairs = np.where(np.isfinite(dt_h) & (dt_h > 0) & (dt_h < 1.0))[0]      # consecutive captures only
    keys = ("speed", "radial", "enstrophy", "rot", "coh")
    fl = {k: np.full(L - 1, np.nan, np.float32) for k in keys}
    fl_d = {k: np.full(L - 1, np.nan, np.float32) for k in keys}
    cons = np.full(L - 1, np.nan, np.float32)
    tc = np.full(L - 1, np.nan, np.float32)
    drift = np.zeros((L - 1, 2), np.float32)
    area_px = float(masks[0].sum().item())
    t0 = time.time()
    xn = x.cpu().numpy()
    for t in pairs:
        drift[t] = phase_corr_shift(xn[t], xn[t + 1])
    prev, prev_last = None, -2
    for s in range(0, len(pairs), CHUNK):
        pp = pairs[s:s + CHUNK]
        e = pp + 1
        k = px / torch.as_tensor(dt_h[pp], device=dev, dtype=torch.float32)              # px/frame -> um/h
        Ux, Uy = f11.invert_flow(hp[pp], hp[e], interior[pp], bn_x[pp], bn_y[pp], band[pp])
        st = f11.flow_stats(Ux, Uy, interior[pp], cy[pp], cx[pp])
        for q in keys:
            v = st[q]
            if q in ("speed", "radial"):
                v = v * k
            elif q == "enstrophy":
                v = v * k * k
            elif q == "rot":
                v = v / torch.as_tensor(dt_h[pp], device=dev, dtype=torch.float32)
            fl[q][pp] = v.cpu().numpy()
        m2 = (interior[pp] > 0.5)
        if prev is not None and pp[0] == prev_last + 1:        # temporal coherence with the previous chunk's last flow
            tc[pp[0] - 1] = float(f11.cosine(prev[0][None], prev[1][None], Ux[:1], Uy[:1], interior[pp[0]:pp[0] + 1])[0])
        if len(pp) > 1:
            adj = np.where(np.diff(pp) == 1)[0]
            if len(adj):
                tc[pp[adj]] = f11.cosine(Ux[adj], Uy[adj], Ux[adj + 1], Uy[adj + 1], m2[adj] & m2[adj + 1])
        prev, prev_last = (Ux[-1], Uy[-1]), int(pp[-1])
        # forward-backward consistency on every 6th pair of the chunk
        ct = np.arange(0, len(pp), 6)
        bx, by = f11.invert_flow(hp[e[ct]], hp[pp[ct]], interior[e[ct]], bn_x[e[ct]], bn_y[e[ct]], band[e[ct]])
        cons[pp[ct]] = f11.cosine(Ux[ct], Uy[ct], -bx, -by, interior[pp[ct]])
        # control: same flow inside the 'f1d' (zona-ish) contour for every 4th pair
        cd = np.arange(0, len(pp), 4)
        Uxd, Uyd = f11.invert_flow(hp[pp[cd]], hp[e[cd]], interior_d[pp[cd]], *f11.boundary(masks_d[pp[cd]]))
        std = f11.flow_stats(Uxd, Uyd, interior_d[pp[cd]], cy_d[pp[cd]], cx_d[pp[cd]])
        fl_d["speed"][pp[cd]] = (std["speed"] * k[cd]).cpu().numpy()
        fl_d["radial"][pp[cd]] = (std["radial"] * k[cd]).cpu().numpy()
        del Ux, Uy, bx, by, Uxd, Uyd
    t_flow = time.time() - t0
    res = dict(i=i, L=L, hours=hours, px_crop=px, lam_t=lam_t, track=track, valid=d["valid"],
               ring_score=score, ring_contrast=contrast, ring_r=r_ring, ring_center=np.array([cy0, cx0], np.float32), r_prior=r_prior, ring_bal=ring_bal, ring_mean=ring_mean,
               r_ser=r_ser.astype(np.float32),
               **{f"d_{k}": v for k, v in out_d.items()}, **{f"g_{k}": v for k, v in out_g.items()},
               **{f"d_{k}": v for k, v in st_d.items()}, **{f"g_{k}": v for k, v in st_g.items()},
               dt_h=dt_h, drift=drift, tc=tc, cons=cons, area_px0=area_px, erode_k=erode_k, band_k=f11.BAND,
               t_fit=t_fit, t_flow=t_flow, **{f"flow_{k}": v for k, v in fl.items()}, **{f"flowd_{k}": v for k, v in fl_d.items()})
    if qc is not None:
        out_d = dict(out_d, track=track)
        out_g = dict(out_g, track=track)
        qc.append((i, (xn * 255).astype(np.uint8), hours, out_d, out_g, fl, drift))
    return res


def qc_figure(qc, shard):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(11)
    pick = [q for q in qc if q[1].shape[0] >= 10]
    if len(pick) > 10:
        pick = [pick[j] for j in rng.choice(len(pick), 10, replace=False)]
    th = np.linspace(0, 2 * np.pi, 360)
    fig, axes = plt.subplots(len(pick), 6, figsize=(15, 2.5 * len(pick)))
    axes = np.atleast_2d(axes)
    for r, (i, xn, hours, od, og, fl, drift) in enumerate(pick):
        L = len(hours)
        ts = np.linspace(0, L - 1, 6).astype(int)
        for c, t in enumerate(ts):
            ax = axes[r, c]
            ax.imshow(xn[t], cmap="gray", vmin=0, vmax=255)
            tr = og.get("track")
            if tr is not None:
                ax.add_patch(plt.Circle((tr[t, 1], tr[t, 0]), tr[t, 2], fill=False, ls="--", lw=0.8, color="#1baf7a"))
            for out, col in ((od, "#2a78d6"), (og, "#eb6834")):
                g = sum(out["a"][t, k] * np.cos((k + 1) * th) + out["b"][t, k] * np.sin((k + 1) * th) for k in range(K))
                rr = np.exp(out["lr0"][t]) * np.exp(0.7 * np.tanh(g))
                ax.plot(out["cx"][t] + rr * np.cos(th), out["cy"][t] + rr * np.sin(th), color=col, lw=1.2)
            if t < L - 1 and np.isfinite(fl["speed"][t]):
                ax.set_title(f"t={t} ({hours[t]:.0f}h) v={fl['speed'][t]:.2f} um/h", fontsize=7)
            else:
                ax.set_title(f"t={t} ({hours[t]:.0f}h)", fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
        axes[r, 0].set_ylabel(f"#{i}", fontsize=7)
    fig.suptitle(f"F15a Tier-1 on Nantes embryos (shard {shard}): blue = Helfrich only (f1d), orange = + motion force & outer gate (f1g)")
    fig.tight_layout()
    p = os.path.join(RES, f"f15a_tier12_qc_s{shard}.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    si, sn = (int(v) for v in a.shard.split("/"))
    lam_t = float(os.environ.get("F15_LAM_T", lam_t_default()))
    fm = dict(np.load(os.path.join(OUTA, "fine_meta.npz")))
    N = len(fm["offsets"]) - 1
    total = int(fm["offsets"][-1])
    x = np.memmap(os.path.join(OUTA, "fine_f0.npy"), dtype=np.uint8, mode="r", shape=(total, int(fm["out_s"]), int(fm["out_s"])))
    outd = os.path.join(OUTA, "tier12", f"s{si}")
    os.makedirs(outd, exist_ok=True)
    mine = [i for i in range(N) if i % sn == si and int(fm["offsets"][i + 1] - fm["offsets"][i]) >= 3]
    if a.limit:
        mine = mine[:a.limit]
    print(f"[f15a-tier12] shard {si}/{sn}: {len(mine)} embryos, lam_t={lam_t:g}, lam_l(f1g)={LAM_L_F1G}, tau_out={TAU_OUT_F1G}", flush=True)
    qc, t0 = [], time.time()
    for n, i in enumerate(mine):
        p = os.path.join(outd, f"{i}.npz")
        if os.path.exists(p):
            continue
        d = load_fine(i, fm, x)
        if d is None:
            continue
        try:
            res = run_embryo(i, d, lam_t, qc if len(qc) < 20 else None)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[f15a-tier12] embryo {i} FAILED: {e!r}", flush=True)
            continue
        np.savez_compressed(p, **res)
        g_r = res["g_r_eq"]
        d_r = res["d_r_eq"]
        sp = res["flow_speed"]
        print(f"  [{n + 1}/{len(mine)}] embryo {i:3d} L={res['L']:3d} px={res['px_crop']:.2f} bal {res['ring_bal']:.2f} ring r {res['ring_r'] * res['px_crop']:5.1f} um "
              f"score {res['ring_score']:.3f} contrast {res['ring_contrast']:.1f} | "
              f"r_eq um: f1d {np.nanmedian(d_r):5.1f} f1g {np.nanmedian(g_r):5.1f} | centre off {np.nanmedian(res['g_center_offset_px']):4.1f}/{np.nanmedian(res['d_center_offset_px']):4.1f} px | "
              f"w_in {np.nanmean(res['g_w_in']):.2f} | flow speed med {np.nanmedian(sp) if np.isfinite(sp).any() else float('nan'):.2f} um/h "
              f"cons {np.nanmedian(res['cons']) if np.isfinite(res['cons']).any() else float('nan'):+.2f} tc {np.nanmedian(res['tc']) if np.isfinite(res['tc']).any() else float('nan'):+.2f} "
              f"| fit {res['t_fit']:.0f}s flow {res['t_flow']:.0f}s  ({time.time() - t0:.0f}s)", flush=True)
    if qc:
        print("[f15a-tier12] QC figure:", qc_figure(qc, si), flush=True)
    print("F15A-TIER12-SHARD-DONE", flush=True)


if __name__ == "__main__":
    main()
