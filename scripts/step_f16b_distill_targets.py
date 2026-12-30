#!/usr/bin/env python
"""step_f16b_distill_targets.py -- Tier-1 / Tier-2 targets for every x128 tubelet of the Nantes cohort: the
mechanics twin's own outputs on the exact frames Tier 3 sees (E1 of the 2026-12-28 expert review).

Input: work/f16/pair_f0.npy (N,48,2,256,256) + pair_meta.npz (step_f16a_pair_cache.py): the x128 frame k and its
15-min successor, cropped / resampled like step_f15a_fine_cache.py (window of half-size `half` around the embryo
centre in the 256-res full field of view, resampled to 256 x 256).

Per embryo (operators verbatim from step_f15a_tier12_nantes.py, which loads F1d / F1f / F1g / F11):
  * Tier-1 membrane (Helfrich-Fourier): ring detection on the time-averaged edge field; 'f1d' (no force) and 'f1g'
    (per-ray step force + outer-zona gate) fits on the 48 x128 frames with temporal coupling.  The motion cue P
    is the local RMS of the 15-min PAIR difference (the x128 frames are 1.5-2 h apart: their difference would be
    development, not cytoplasmic motion).
  * Tier-2 flow: F11 stream-function Stokes inversion on every 15-min pair inside the eroded f1g contour (um/h),
    forward-backward consistency, flow_stats (speed, radial, enstrophy, |rot|, coherence).
  * Mapping onto the x128 grid: x128 pixel (a, b) is the 256-res full-field coordinate (2a+0.5, 2b+0.5), which the
    fine crop (centre cy,cx, half-size half) sampled at pixel  (2a+1-cy+half)*256/(2half)-0.5  ->  grid_sample.

Outputs per embryo (work/f16/targets/s<shard>/<i>.npz), L = valid pairs of the embryo, idx = their x128 frame indices:
  flow   (L,128,128,2) float16   um/h, (ux = columns, uy = rows), 0 outside the eroded contour
  m_in   (L,128,128) uint8 0/255 eroded f1g interior on the x128 grid (per-token target support)
  m_zona (L,128,128) uint8 0/255 filled f1g contour on the x128 grid (background-masking arm)
  t2     (L,5)  speed, radial, enstrophy, |rot|, coh          (um/h, um/h, 1/h, 1/h, -)
  t1     (L,7)  log r_eq (um), |A_1..6| harmonic amplitudes      (rotation / flip invariant)
  cons   (L,)   forward-backward cosine;  qc (L,6) centre offset px, radius ratio, w_in, ridge, interior px, speed
  idx, hours, dt, ring_score, ring_bal, ring_contrast, ring_r, ring_center, px_crop, half, contour params, timings
Run: CUDA_VISIBLE_DEVICES=<g> python -I scripts/step_f16b_distill_targets.py --shard i/n [--limit k]   (~10 s / embryo)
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

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
F16 = os.environ.get("F16_OUT") or os.path.join(PROJ, "work", "f16")
OUTD = os.path.join(F16, "targets")
CHUNK = 48
K_KEEP = 6                                           # harmonics kept as Tier-1 targets


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A = load("f15a", os.path.join(PROJ, "scripts", "step_f15a_tier12_nantes.py"))
DEV = A.DEV
KEYS = ("speed", "radial", "enstrophy", "rot", "coh")


def pair_motion(x0, x1):
    """local RMS (sigma TEX_LOC) of the high-passed (sigma TEX_HP) 15-min pair difference -> (L,H,W), the F1e
    motion cue computed on a pair instead of a +-k window"""
    d = (x1 - x0)[:, None]
    hpd = d - A.f1e.f1e_gblur_odd(d, A.f1e.TEX_HP) if A.f1e.TEX_HP > 0 else d
    return torch.sqrt(A.f1e.f1e_gblur_odd(hpd * hpd, A.f1e.TEX_LOC)[:, 0] + 1e-8)


def x128_grid(cy, cx, half, dev):
    """grid_sample grid (1,1,128,128,2) in (x, y) order, align_corners=True, mapping the x128 pixel centres onto the
    fine crop (see module docstring)"""
    a = torch.arange(128, device=dev).float()
    s = 256.0 / (2.0 * half)
    yf = (2 * a + 1.0 - cy + half) * s - 0.5
    xf = (2 * a + 1.0 - cx + half) * s - 0.5
    gy, gx = torch.meshgrid(yf, xf, indexing="ij")
    return torch.stack([2 * gx / 255.0 - 1.0, 2 * gy / 255.0 - 1.0], -1).view(1, 128, 128, 2)   # (1, Hout, Wout, 2) for grid_sample


def run_embryo(i, pm, x, lam_t):
    dev = DEV
    ok = pm["valid"][i].all(1)                                         # (48,) both frames decoded
    if ok.sum() < 3:
        return None
    idx = np.where(ok)[0]
    xi = np.asarray(x[i][ok], dtype=np.float32)                        # (L,2,256,256)
    L = xi.shape[0]
    half = float(pm["half256"][i])
    cy0, cx0 = float(pm["center256"][i][0]), float(pm["center256"][i][1])
    px = A.PX256 * (2.0 * half) / 256.0                                # um / px of the fine crop
    t = torch.from_numpy(xi.reshape(-1, 256, 256)).to(dev).float()
    lo, hi = A.pct(t, 0.005), A.pct(t, 0.995)
    xx = ((t - lo[:, None, None]) / (hi - lo).clamp(min=1e-6)[:, None, None]).clamp(0, 1).view(L, 2, 256, 256)
    x0, x1 = xx[:, 0].contiguous(), xx[:, 1].contiguous()
    hours = pm["hours"][i][idx, 0].astype(np.float32)
    dt = (pm["hours"][i][idx, 1] - pm["hours"][i][idx, 0]).astype(np.float32)
    H = W = 256
    r_prior = float(A.R_ZONA256 * (W / (2.0 * half)))

    # ---- Tier-1 on the 48 x128 frames -------------------------------------------------------
    E = A.f1d.edge_field_gpu(x0)                                      # (L,1,H,W)
    score, r_ring, cyr, cxr, ring_bal, ring_mean = A.detect_ring(E.mean((0, 1), keepdims=True), r_prior)
    contrast = float(ring_mean / max(float(E.mean((0, 1)).mean()), 1e-6))
    track = np.stack([np.full(L, cyr), np.full(L, cxr), np.full(L, r_ring)], 1).astype(np.float32)
    P = A.f1e.motion_level(pair_motion(x0, x1), track)               # (L,1,H,W)
    X = x0[:, None].contiguous()
    A.f1g.PX = px
    init = dict(cx=track[:, 1].copy(), cy=track[:, 0].copy(), lr0=np.log(track[:, 2]).astype(np.float32),
                a=np.zeros((L, A.K), np.float32), b=np.zeros((L, A.K), np.float32))
    r0 = track[:, 2].astype(np.float32)
    t0 = time.time()
    out_d = A.fit_embryo(E, P, X, r0, init, lam_t=lam_t, lam_l=0.0, tau_out=999.0, track=track)
    out_g = A.fit_embryo(E, P, X, r0, init, lam_t=lam_t, lam_l=A.LAM_L_F1G, tau_out=A.TAU_OUT_F1G, track=track)
    t_fit = time.time() - t0
    del E, P
    torch.cuda.empty_cache()

    # ---- Tier-2 inside the eroded f1g contour ------------------------------------------------
    par = {"cx": out_g["cx"], "cy": out_g["cy"], "lr0": out_g["lr0"], "a": out_g["a"], "b": out_g["b"]}
    masks = torch.from_numpy(A.f11.contour_masks(par, H, W)).to(dev).float().unsqueeze(1)   # (L,1,H,W)
    erode_k = int(max(2, round(2.0 / px)))
    A.f11.BAND = int(max(3, round(3.0 / px)))
    interior = A.f11.erode(masks, erode_k)
    bn_x, bn_y, band = A.f11.boundary(masks)
    hp0, hp1 = A.f11.highpass(x0[:, None]), A.f11.highpass(x1[:, None])
    cy = torch.as_tensor(par["cy"], device=dev, dtype=torch.float32)
    cx = torch.as_tensor(par["cx"], device=dev, dtype=torch.float32)
    Ux = torch.zeros(L, 1, H, W, device=dev)
    Uy = torch.zeros(L, 1, H, W, device=dev)
    st_all = {k: np.full(L, np.nan, np.float32) for k in KEYS}
    cons = np.full(L, np.nan, np.float32)
    t0 = time.time()
    for s in range(0, L, CHUNK):
        pp = np.arange(s, min(L, s + CHUNK))
        ppd = torch.as_tensor(pp, device=dev)
        ux, uy = A.f11.invert_flow(hp0[pp], hp1[pp], interior[pp], bn_x[pp], bn_y[pp], band[pp])
        k = px / torch.as_tensor(dt[pp], device=dev, dtype=torch.float32)             # px/frame -> um/h
        k2 = torch.as_tensor(dt[pp], device=dev, dtype=torch.float32)
        st = A.f11.flow_stats(ux, uy, interior[pp], cy[pp], cx[pp])
        for q in KEYS:
            v = st[q]
            if q in ("speed", "radial"):
                v = v * k
            elif q == "enstrophy":
                v = v * k * k
            elif q == "rot":
                v = v.abs() / k2
            st_all[q][pp] = v.float().cpu().numpy()
        Ux[ppd] = (ux * k[:, None, None, None]) * interior[pp]
        Uy[ppd] = (uy * k[:, None, None, None]) * interior[pp]
        bx, by = A.f11.invert_flow(hp1[pp], hp0[pp], interior[pp], bn_x[pp], bn_y[pp], band[pp])
        cons[pp] = A.f11.cosine(ux, uy, -bx, -by, interior[pp])           # f11.cosine returns numpy
        del ux, uy, bx, by
    t_flow = time.time() - t0

    # ---- onto the x128 grid (the frames Tier 3 sees) ------------------------------------------
    grid = x128_grid(cy0, cx0, half, dev).expand(L, -1, -1, -1)                          # (L,128,128,2)
    Ux128 = F.grid_sample(Ux, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
    Uy128 = F.grid_sample(Uy, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
    m_in = (F.grid_sample(interior, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0] > 0.5)
    m_zona = (F.grid_sample(masks, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0] > 0.5)

    # ---- Tier-1 scalars (rotation / flip invariant) --------------------------------------------
    with torch.no_grad():
        a_ = torch.as_tensor(out_g["a"], device=dev)
        b_ = torch.as_tensor(out_g["b"], device=dev)
        amp = torch.sqrt(a_ * a_ + b_ * b_)[:, :K_KEEP].cpu().numpy()
    t1 = np.concatenate([out_g["lr0"][:, None] + math.log(px), amp], 1).astype(np.float32)     # log r_eq (um), |A_k|
    t2 = np.stack([st_all[q] for q in KEYS], 1).astype(np.float32)
    qc = np.stack([out_g["center_offset_px"], out_g["radius_ratio"], out_g["w_in"], out_g["ridge"],
                   m_in.reshape(L, -1).sum(1).cpu().numpy().astype(np.float32), st_all["speed"]], 1).astype(np.float32)
    res = dict(idx=idx.astype(np.int32), hours=hours, dt=dt, px_crop=np.float32(px), half=np.int32(half),
               center256=np.array([cy0, cx0], np.float32), ring_score=np.float32(score), ring_bal=np.float32(ring_bal),
               ring_contrast=np.float32(contrast), ring_r=np.float32(r_ring), ring_center=np.array([cyr, cxr], np.float32),
               r_prior=np.float32(r_prior), lam_t=np.float32(lam_t),
               flow=torch.stack([Ux128, Uy128], -1).cpu().numpy().astype(np.float16),
               m_in=(m_in.cpu().numpy() * 255).astype(np.uint8), m_zona=(m_zona.cpu().numpy() * 255).astype(np.uint8),
               t1=t1, t2=t2, cons=cons, qc=qc,
               g_cx=out_g["cx"].astype(np.float32), g_cy=out_g["cy"].astype(np.float32), g_lr0=out_g["lr0"].astype(np.float32),
               g_a=out_g["a"].astype(np.float32), g_b=out_g["b"].astype(np.float32),
               d_r_eq=np.asarray(A.contour_radius_stats(out_d, dev)["r_eq"], np.float32),
               g_r_eq=np.asarray(A.contour_radius_stats(out_g, dev)["r_eq"], np.float32),
               t_fit=np.float32(t_fit), t_flow=np.float32(t_flow))
    del masks, interior, hp0, hp1, Ux, Uy
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    si, sn = (int(v) for v in a.shard.split("/"))
    lam_t = float(os.environ.get("F15_LAM_T", A.lam_t_default()))
    pm = dict(np.load(os.path.join(F16, "pair_meta.npz")))
    N = len(pm["vids"])
    x = np.memmap(os.path.join(F16, "pair_f0.npy"), dtype=np.uint8, mode="r", shape=(N, 48, 2, 256, 256))
    outd = os.path.join(OUTD, f"s{si}")
    os.makedirs(outd, exist_ok=True)
    mine = [i for i in range(N) if i % sn == si and pm["valid"][i].all(1).sum() >= 3]
    if a.limit:
        mine = mine[:a.limit]
    print(f"[f16b] shard {si}/{sn}: {len(mine)} embryos, lam_t={lam_t:g}, lam_l(f1g)={A.LAM_L_F1G}, tau_out={A.TAU_OUT_F1G}, "
          f"K={A.K} (keeping {K_KEEP} harmonics)", flush=True)
    t0, n_fail = time.time(), 0
    for n, i in enumerate(mine):
        p = os.path.join(outd, f"{i}.npz")
        if os.path.exists(p):
            continue
        try:
            res = run_embryo(i, pm, x, lam_t)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[f16b] embryo {i} FAILED: {e!r}", flush=True)
            n_fail += 1
            continue
        if res is None:
            continue
        np.savez_compressed(p, **res)
        sp = res["t2"][:, 0]
        print(f"  [{n + 1}/{len(mine)}] embryo {i:3d} L={len(res['idx']):2d} px={float(res['px_crop']):.2f} bal {float(res['ring_bal']):.2f} "
              f"ring r {float(res['ring_r']) * float(res['px_crop']):5.1f} um score {float(res['ring_score']):.3f} | "
              f"r_eq um: f1d {np.nanmedian(res['d_r_eq']):5.1f} f1g {np.nanmedian(res['g_r_eq']):5.1f} | "
              f"centre off {np.nanmedian(res['qc'][:, 0]):4.1f} px | interior {int(np.median(res['qc'][:, 4]))} px@128 | "
              f"speed med {np.nanmedian(sp) if np.isfinite(sp).any() else float('nan'):.2f} um/h "
              f"cons {np.nanmedian(res['cons']) if np.isfinite(res['cons']).any() else float('nan'):+.2f} "
              f"| fit {res['t_fit']:.0f}s flow {res['t_flow']:.0f}s  ({time.time() - t0:.0f}s)", flush=True)
    print(f"[f16b] shard {si} done: {len(mine)} embryos, {n_fail} failed  ({time.time() - t0:.0f}s)", flush=True)
    print("F16B-TARGETS-SHARD-DONE", flush=True)


if __name__ == "__main__":
    main()
