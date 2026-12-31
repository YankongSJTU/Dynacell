#!/usr/bin/env python
"""step_f17b_full_tier12.py -- Tier-1 (Helfrich-Fourier membrane, F1d/F1f/F1g operators) and Tier-2
(stream-function incompressible Stokes inversion, F11) on the FULL-CYCLE raw F0 frames of every Nantes
embryo (pilot A1/A2 of 2026-12-31: developmental-arrest precursors; biophysical timeline of human
pre-implantation development).

Same operators and the same human-embryo adaptations as step_f15a_tier12_nantes.py (ring matched filter
with an absolute size prior, soft centre / radius priors), with ONE change required by the full cycle:
the radius prior is TIME-VARYING -- it follows the per-frame ring-filter radius (smoothed), so that a
blastocyst expanding against the zona, or a collapsing blastocyst, is not held at its day-1 size.
The centre prior stays the ring centre of the time-averaged edge field.

Input: work/f17/full_f0.npy + full_meta.npz (step_f17a_full_cache.py).
Output: work/f17/tier12/s<shard>/<i>.npz (+ results/f17_tier12_qc_s<shard>.png)
Run: CUDA_VISIBLE_DEVICES=<g> python -I scripts/step_f17b_full_tier12.py --shard i/n
"""
import argparse
import importlib.util
import math
import os
import sys
import time

import numpy as np
import torch
from scipy import ndimage as ndi

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
HERE = os.path.join(PROJ, "scripts")
OUT = os.environ.get("F17_OUT") or os.path.join(PROJ, "work", "f17")          # F17_OUT: smoke-test cache directory
META = os.environ.get("F17_META", "full_meta.npz")
RES = os.path.join(PROJ, "results")
os.makedirs(RES, exist_ok=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


tm = load("f15a_tier12", os.path.join(HERE, "step_f15a_tier12_nantes.py"))      # published human-cohort operators
f11, f1g, f1d = tm.f11, tm.f1g, tm.f1d
K, NTH, DEV, CHUNK = tm.K, tm.NTH, tm.DEV, tm.CHUNK
PX256, R_ZONA256 = tm.PX256, tm.R_ZONA256
R_LO, R_HI = 0.6, 1.5            # per-frame ring-radius search range (x r_prior): expansion / collapse
SMOOTH_SIG = 20.0                 # frames (~4 h): the windowed radius is already piecewise smooth
CLAMP = (0.75, 1.8)               # allowed range of the tracked ring radius relative to the day-1 ring radius
LAM_R = 2.0                       # softer radius prior than the <= 48 h run (5.0): a blastocyst grows ~1.5x
LAM_C = 25.0                      # stronger centre prior than the <= 48 h run (10.0): the tracked ring centre is reliable over 5 days
LAM_RAY = 60.0                    # per-ray radius prior towards the tracked ring: forbids lobes onto the micro-well slope
WIN_H = 12.0                      # hours: ring detection on window-averaged edge fields


def smooth_radius(r_ser, r_ring):
    """heavily smoothed per-frame ring radius, clamped around the time-averaged ring radius (zona of day 1)"""
    r = np.where(np.isfinite(r_ser), r_ser, r_ring).astype(np.float32)
    r = ndi.gaussian_filter1d(r, SMOOTH_SIG, mode="nearest")
    return np.clip(r, CLAMP[0] * r_ring, CLAMP[1] * r_ring).astype(np.float32)


def fit_embryo_full(E, P, X, r0, init, lam_t, lam_l, tau_out, track, lam_c=LAM_C, lam_r=LAM_R, lam_ray=LAM_RAY, stages=f1d.STAGES):
    """tm.fit_embryo (the published F1d/F1f/F1g operators + the human-embryo centre / radius priors) with one
    extra term for the full cycle: a per-ray quadratic prior of r(theta, t) towards the tracked ring radius
    (track r x 1.08), which keeps the Fourier contour on the zona when the micro-well slope is the stronger
    edge of the frame."""
    import torch.nn.functional as F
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
    r_tr = torch.exp(lr_tr)[:, None]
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
            per = -ridge_at(Es, r, d).mean(1) + f1d.LAM_B * bend() + lam_ray * ((r - r_tr) ** 2).mean(1) / rref ** 2
            if lam_l > 0:
                w, _, _ = f1g.ray_state_f1g(P, X, cx, cy, r, c1, s1, tau_out=tau_out)
                per = per + lam_l * (w * r).mean(1)
            loss = per.mean() + lam_t * coupling()                 + lam_c * (((cx - cx_tr) ** 2 + (cy - cy_tr) ** 2) / rref ** 2).mean() + lam_r * ((lr0 - lr_tr) ** 2).mean()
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
            out["w_in"] = np.zeros(len(out["cx"]))
            out["outer_ratio"] = np.zeros(len(out["cx"]))
            out["s_star"] = np.zeros(len(out["cx"]))
        out["center_offset_px"] = np.hypot(out["cx"] - track[:, 1], out["cy"] - track[:, 0])
        out["radius_ratio"] = np.exp(out["lr0"]) / np.maximum(track[:, 2], 1e-6)
        out["ray_dev_px"] = (r - r_tr).abs().mean(1).cpu().numpy()
    return out


@torch.no_grad()
def ring_track_series(E, cy0, cx0, r_prior, nth=96, r_lo=0.6, r_hi=1.5, r_step=1.0, off=12.0, off_step=4.0,
                      sigma=1.0, anchor=0.15, chunk=48):
    """Per-frame ring matched filter (mean edge x quadrant balance, the detect_ring score) with a small
    centre search around the time-averaged ring centre: an embryo drifts inside its micro-well over five
    days, so both the centre and the radius of the prior must follow it.  Offsets are penalised by their
    distance from the time-averaged centre (anchor), radii lie in [r_lo, r_hi] x r_prior.
    E (T,1,H,W) -> cy (T,), cx (T,), r (T,), score (T,), balance (T,)"""
    T = E.shape[0]
    Hc, Wc = E.shape[2], E.shape[3]
    Es = f11.gblur(E, sigma)
    th = torch.arange(nth, device=E.device) * (2 * math.pi / nth)
    ct, st = torch.cos(th), torch.sin(th)
    rs = torch.arange(r_lo * r_prior, r_hi * r_prior + 1e-6, r_step, device=E.device)          # (R,)
    offs = torch.arange(-off, off + 1e-6, off_step, device=E.device)                            # (O,)
    R, O = len(rs), len(offs)
    pen = torch.sqrt(offs[:, None] ** 2 + offs[None, :] ** 2) / max(off, 1e-6)                   # (O,O)
    out = [torch.zeros(T, device=E.device) for _ in range(5)]
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        n = e - s
        yy = cy0 + offs[None, :, None, None, None] + rs[None, None, None, :, None] * st[None, None, None, None, :]
        xx = cx0 + offs[None, None, :, None, None] + rs[None, None, None, :, None] * ct[None, None, None, None, :]
        yy, xx = yy.expand(n, O, O, R, nth), xx.expand(n, O, O, R, nth)
        g = torch.stack([2 * xx / (Wc - 1) - 1, 2 * yy / (Hc - 1) - 1], -1).reshape(n, 1, -1, 2)
        prof = torch.nn.functional.grid_sample(Es[s:e], g, mode="bilinear", padding_mode="zeros",
                                               align_corners=True).reshape(n, O, O, R, nth)
        q = prof.reshape(n, O, O, R, 4, nth // 4).mean(-1)
        bal = q.min(-1).values / q.max(-1).values.clamp(min=1e-6)
        sc = prof.mean(-1) * bal * (1.0 - anchor * pen[None, :, :, None])
        k = sc.reshape(n, -1).argmax(1)
        iy, ix, ir = k // (O * R), (k // R) % O, k % R
        t = torch.arange(n, device=E.device)
        out[0][s:e] = cy0 + offs[iy]
        out[1][s:e] = cx0 + offs[ix]
        out[2][s:e] = rs[ir]
        out[3][s:e] = sc[t, iy, ix, ir]
        out[4][s:e] = bal[t, iy, ix, ir]
    return [o.cpu().numpy() for o in out]


@torch.no_grad()
def ring_window_track(E, hours, cy0, cx0, r_ring, r_prior, win_h=WIN_H, r_lo=0.7, r_hi=1.8, r_step=1.0, nth=96,
                      c_off=8.0, c_step=4.0, band=(0.8, 1.25), jump_margin=1.3, max_step=0.2):
    """Sequential ring matched filter on 12-h WINDOW-AVERAGED edge fields, initialised at the
    time-averaged detection (cy0, cx0, r_ring).  Per window: ring scores (mean edge x quadrant balance)
    over centre offsets (+-8 px) and radii; the radius is searched in a band around the current track
    and only leaves it for a ring that scores jump_margin x better (hysteresis), moving at most
    max_step per window.  This follows blastocyst expansion (slow, sustained) and refuses the bright
    micro-well ring (an abrupt, persistent but initially weaker alternative).
    -> per-frame arrays cy, cx, r (linear interpolation between windows), score."""
    import torch.nn.functional as F
    Hc, Wc = E.shape[2], E.shape[3]
    th = torch.arange(nth, device=E.device) * (2 * math.pi / nth)
    ct, st = torch.cos(th), torch.sin(th)
    rs = torch.arange(r_lo * r_prior, r_hi * r_prior + 1e-6, r_step, device=E.device)          # (R,)
    offs = torch.arange(-c_off, c_off + 1e-6, c_step, device=E.device)                            # (O,)
    R, O = len(rs), len(offs)
    h = np.asarray(hours, np.float64)
    edges = np.arange(h[0] - 1e-6, h[-1] + win_h, win_h)
    cy_c, cx_c, r_c = float(cy0), float(cx0), float(r_ring)
    wc, rows = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (h >= a) & (h < b)
        if m.sum() < 3:
            continue
        Eavg = E[torch.from_numpy(np.where(m)[0]).to(E.device)].mean(0, keepdims=True)
        Eavg = f11.gblur(Eavg, 1.0)
        yy = cy_c + offs[:, None, None, None] + rs[None, None, :, None] * st[None, None, None, :]
        xx = cx_c + offs[None, :, None, None] + rs[None, None, :, None] * ct[None, None, None, :]
        yy, xx = yy.expand(O, O, R, nth), xx.expand(O, O, R, nth)
        g = torch.stack([2 * xx / (Wc - 1) - 1, 2 * yy / (Hc - 1) - 1], -1).reshape(1, 1, -1, 2)
        prof = F.grid_sample(Eavg, g, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(O, O, R, nth)
        sc = tm.ring_scores(prof).reshape(-1)                                                  # (O*O*R)
        inb = ((rs[None, None, :] >= band[0] * r_c) & (rs[None, None, :] <= band[1] * r_c)).expand(O, O, R).reshape(-1)
        k_band = int(torch.where(inb, sc, torch.full_like(sc, -1e9)).argmax())
        k_all = int(sc.argmax())
        k = k_all if (not inb[k_all]) and (sc[k_all] > jump_margin * max(float(sc[k_band]), 1e-9)) else k_band
        r_new = float(rs[k % R])
        r_c = float(np.clip(r_new, (1 - max_step) * r_c, (1 + max_step) * r_c))
        oy, ox = float(offs[(k // R) // O]), float(offs[(k // R) % O])
        cy_c, cx_c = cy_c + 0.5 * oy, cx_c + 0.5 * ox
        wc.append(float(h[m].mean())); rows.append((cy_c, cx_c, r_c, float(sc[k])))
    wc = np.array(wc); Rw = np.array(rows)
    cy_f = np.interp(h, wc, Rw[:, 0]); cx_f = np.interp(h, wc, Rw[:, 1]); r_f = np.interp(h, wc, Rw[:, 2]); sc_f = np.interp(h, wc, Rw[:, 3])
    return cy_f.astype(np.float32), cx_f.astype(np.float32), r_f.astype(np.float32), sc_f.astype(np.float32), np.ones_like(r_f, np.float32)


def run_embryo_full(i, d, lam_t, qc):
    dev = DEV
    x, hours, L = d["x"], d["hours"], d["L"]
    H, W = x.shape[1], x.shape[2]
    px = d["px_crop"]
    r_prior = float(R_ZONA256 * (W / (2.0 * d["half256"])))
    E = f1d.edge_field_gpu(x)                                                 # (T,1,H,W)
    score, r_ring, cy0, cx0, ring_bal, ring_mean = tm.detect_ring(E.mean((0, 1), keepdims=True), r_prior)
    contrast = float(ring_mean / max(float(E.mean((0, 1)).mean()), 1e-6))
    cy_t, cx_t, r_ser, sc_t, bal_t = ring_window_track(E, hours, float(cy0), float(cx0), float(r_ring), r_prior, win_h=WIN_H)
    cy_s = ndi.gaussian_filter1d(cy_t, 20.0, mode="nearest")
    cx_s = ndi.gaussian_filter1d(cx_t, 20.0, mode="nearest")
    r_tr = smooth_radius(r_ser, float(r_ring))
    track = np.stack([cy_s, cx_s, r_tr / 1.08], 1).astype(np.float32)
    Pm = tm.f1e.motion_gpu(x)
    P = tm.f1e.motion_level(Pm, track)
    del Pm
    X = x[:, None].contiguous()
    f1g.PX = px
    init = dict(cx=track[:, 1].copy(), cy=track[:, 0].copy(), lr0=np.log(track[:, 2]).astype(np.float32),
                a=np.zeros((L, K), np.float32), b=np.zeros((L, K), np.float32))
    r0 = track[:, 2].astype(np.float32)
    t0 = time.time()
    out_d = fit_embryo_full(E, P, X, r0, init, lam_t=lam_t, lam_l=0.0, tau_out=999.0, track=track)
    out_g = fit_embryo_full(E, P, X, r0, init, lam_t=lam_t, lam_l=tm.LAM_L_F1G, tau_out=tm.TAU_OUT_F1G, track=track)
    t_fit = time.time() - t0
    st_d = tm.contour_radius_stats(out_d, dev)
    st_g = tm.contour_radius_stats(out_g, dev)
    del E, P
    torch.cuda.empty_cache()

    par = {"cx": out_g["cx"], "cy": out_g["cy"], "lr0": out_g["lr0"], "a": out_g["a"], "b": out_g["b"]}
    par_d = {"cx": out_d["cx"], "cy": out_d["cy"], "lr0": out_d["lr0"], "a": out_d["a"], "b": out_d["b"]}
    # FULL CYCLE: the planar flow is inverted inside the f1d envelope (Helfrich + tracked-ring priors, no
    # inward force), which stays on the zona for the whole five days; the f1g (force + gate) contour of the
    # published <= 48 h run latches onto individual blastomere edges once the embryo cleaves, so it is kept
    # as the every-4th-pair control.
    masks_g = torch.from_numpy(f11.contour_masks(par, H, W)).to(dev).float().unsqueeze(1)
    masks_d = torch.from_numpy(f11.contour_masks(par_d, H, W)).to(dev).float().unsqueeze(1)
    erode_k = int(max(2, round(2.0 / px)))
    f11.BAND = int(max(3, round(3.0 / px)))
    interior = f11.erode(masks_d, erode_k)
    interior_d = f11.erode(masks_g, erode_k)
    bn_x, bn_y, band = f11.boundary(masks_d)
    hp = f11.highpass(X)
    cy = torch.as_tensor(par_d["cy"], device=dev, dtype=torch.float32)
    cx = torch.as_tensor(par_d["cx"], device=dev, dtype=torch.float32)
    cy_d = torch.as_tensor(par["cy"], device=dev, dtype=torch.float32)
    cx_d = torch.as_tensor(par["cx"], device=dev, dtype=torch.float32)
    dt_h = np.diff(hours)
    pairs = np.where(np.isfinite(dt_h) & (dt_h > 0) & (dt_h < 1.0))[0]
    keys = ("speed", "radial", "enstrophy", "rot", "coh")
    fl = {k: np.full(L - 1, np.nan, np.float32) for k in keys}
    fl_d = {k: np.full(L - 1, np.nan, np.float32) for k in keys}
    cons = np.full(L - 1, np.nan, np.float32)
    tc = np.full(L - 1, np.nan, np.float32)
    drift = np.zeros((L - 1, 2), np.float32)
    t0 = time.time()
    xn = x.cpu().numpy()
    for t in pairs:
        drift[t] = tm.phase_corr_shift(xn[t], xn[t + 1])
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
        if prev is not None and pp[0] == prev_last + 1:
            tc[pp[0] - 1] = float(f11.cosine(prev[0][None], prev[1][None], Ux[:1], Uy[:1], interior[pp[0]:pp[0] + 1])[0])
        if len(pp) > 1:
            adj = np.where(np.diff(pp) == 1)[0]
            if len(adj):
                tc[pp[adj]] = f11.cosine(Ux[adj], Uy[adj], Ux[adj + 1], Uy[adj + 1], m2[adj] & m2[adj + 1])
        prev, prev_last = (Ux[-1], Uy[-1]), int(pp[-1])
        ct = np.arange(0, len(pp), 6)
        bx, by = f11.invert_flow(hp[e[ct]], hp[pp[ct]], interior[e[ct]], bn_x[e[ct]], bn_y[e[ct]], band[e[ct]])
        cons[pp[ct]] = f11.cosine(Ux[ct], Uy[ct], -bx, -by, interior[pp[ct]])
        cd = np.arange(0, len(pp), 4)
        Uxd, Uyd = f11.invert_flow(hp[pp[cd]], hp[e[cd]], interior_d[pp[cd]], *f11.boundary(masks_g[pp[cd]]))
        std = f11.flow_stats(Uxd, Uyd, interior_d[pp[cd]], cy_d[pp[cd]], cx_d[pp[cd]])
        fl_d["speed"][pp[cd]] = (std["speed"] * k[cd]).cpu().numpy()
        fl_d["radial"][pp[cd]] = (std["radial"] * k[cd]).cpu().numpy()
        del Ux, Uy, bx, by, Uxd, Uyd
    t_flow = time.time() - t0
    res = dict(i=i, L=L, hours=hours, px_crop=px, lam_t=lam_t, track=track, valid=d["valid"],
               ring_score=score, ring_contrast=contrast, ring_r=r_ring, ring_center=np.array([cy0, cx0], np.float32),
               r_prior=r_prior, ring_bal=ring_bal, ring_mean=ring_mean, r_ser=r_ser.astype(np.float32),
               track_cy_raw=cy_t.astype(np.float32), track_cx_raw=cx_t.astype(np.float32),
               track_score=sc_t.astype(np.float32), track_bal=bal_t.astype(np.float32),
               **{f"d_{k2}": v for k2, v in out_d.items()}, **{f"g_{k2}": v for k2, v in out_g.items()},
               **{f"d_{k2}": v for k2, v in st_d.items()}, **{f"g_{k2}": v for k2, v in st_g.items()},
               dt_h=dt_h, drift=drift, tc=tc, cons=cons, erode_k=erode_k, band_k=f11.BAND,
               t_fit=t_fit, t_flow=t_flow, **{f"flow_{k2}": v for k2, v in fl.items()}, **{f"flowd_{k2}": v for k2, v in fl_d.items()})
    if qc is not None:
        qc.append((i, (xn * 255).astype(np.uint8), hours, dict(out_d, track=track), dict(out_g, track=track), fl, drift))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    si, sn = (int(v) for v in a.shard.split("/"))
    lam_t = float(os.environ.get("F15_LAM_T", tm.lam_t_default()))
    fm = dict(np.load(os.path.join(OUT, META)))
    N = len(fm["offsets"]) - 1
    total = int(fm["offsets"][-1])
    x = np.memmap(os.path.join(OUT, os.environ.get("F17_NPY", "full_f0.npy")), dtype=np.uint8, mode="r", shape=(total, int(fm["out_s"]), int(fm["out_s"])))
    outd = os.path.join(OUT, "tier12", f"s{si}")
    os.makedirs(outd, exist_ok=True)
    mine = [i for i in range(N) if i % sn == si and int(fm["offsets"][i + 1] - fm["offsets"][i]) >= 3]
    if a.limit:
        mine = mine[:a.limit]
    print(f"[f17-tier12] shard {si}/{sn}: {len(mine)} embryos, lam_t={lam_t:g}, lam_l(f1g)={tm.LAM_L_F1G}, tau_out={tm.TAU_OUT_F1G}, "
          f"ring range x[{R_LO},{R_HI}]", flush=True)
    qc, t0 = [], time.time()
    for n, i in enumerate(mine):
        p = os.path.join(outd, f"{i}.npz")
        if os.path.exists(p):
            continue
        d = tm.load_fine(i, fm, x)
        if d is None:
            continue
        try:
            res = run_embryo_full(i, d, lam_t, qc if len(qc) < 16 else None)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[f17-tier12] embryo {i} FAILED: {e!r}", flush=True)
            continue
        np.savez_compressed(p, **res)
        g_r, d_r, sp = res["g_r_eq"], res["d_r_eq"], res["flow_speed"]
        print(f"  [{n + 1}/{len(mine)}] embryo {i:3d} L={res['L']:4d} px={res['px_crop']:.2f} bal {res['ring_bal']:.2f} ring r {res['ring_r'] * res['px_crop']:5.1f} um "
              f"contrast {res['ring_contrast']:.1f} | r_eq um: f1d {np.nanmedian(d_r):5.1f} f1g {np.nanmedian(g_r):5.1f} "
              f"(first/last {g_r[:5].mean():.1f}/{g_r[-5:].mean():.1f}) | w_in {np.nanmean(res['g_w_in']):.2f} | "
              f"flow med {np.nanmedian(sp) if np.isfinite(sp).any() else float('nan'):.2f} um/h cons {np.nanmedian(res['cons']) if np.isfinite(res['cons']).any() else float('nan'):+.2f} "
              f"tc {np.nanmedian(res['tc']) if np.isfinite(res['tc']).any() else float('nan'):+.2f} | fit {res['t_fit']:.0f}s flow {res['t_flow']:.0f}s ({time.time() - t0:.0f}s)",
              flush=True)
    if qc:
        fig = tm.qc_figure(qc, si)
        os.replace(fig, os.path.join(RES, f"f17_tier12_qc_s{si}.png"))
        print("[f17-tier12] QC figure:", os.path.join(RES, f"f17_tier12_qc_s{si}.png"), flush=True)
    print("F17-TIER12-SHARD-DONE", flush=True)


if __name__ == "__main__":
    main()
