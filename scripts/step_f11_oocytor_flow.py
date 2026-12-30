#!/usr/bin/env python
"""step_f11_oocytor_flow.py -- Tier-3 pilot: Stokes-regularised inversion of cytoplasmic flow,
zero-shot on the Oocytor mouse-oocyte maturation movies (transmitted light, 3 min / frame).

Physical model.  Cytoplasm is (to a very good approximation) incompressible, so the projected
in-plane velocity is divergence-free and can be written with a stream function,
        u = (d psi / dy,  - d psi / dx),
which makes div u = 0 by construction.  A two-dimensional Stokes flow has a stream function that
obeys the biharmonic equation; the regulariser is therefore the dissipation-like penalty
        lambda_S * mean | lap psi |^2                      (= mean |grad u|^2 up to a boundary term)
rather than the first-order smoothness of optical flow.  The oolemma is a moving boundary: the
mask comes from the step-F1d Helfrich contour of every frame, the data term is evaluated inside
it, and a soft no-penetration term (u . n)^2 acts in a band along it.
        E(psi) = sum_W  rho( I_{t+1}(x - u) - I_t(x) )  +  lambda_S mean |lap psi|^2  +  lambda_N mean (u.n)^2
with W a confidence weight (mask x gradient magnitude), rho Charbonnier, coarse-to-fine warping.
Nothing is trained on the movies: lambda_S / lambda_N were fixed on synthetic flows with a known
answer.  Two controls separate a real flow from a noise-fitted one: (i) forward / backward
consistency (the inverted pair must give the opposite flow; every 8th pair), (ii) temporal
coherence (consecutive flow fields must agree; a noise-fitted flow changes from pair to pair).

Readouts per frame pair: rms speed (um/min), enstrophy, rigid-rotation rate (rad/min), rms radial
component -- the population trajectory of cytoplasmic streaming across meiotic maturation.

Modes:
    --test            synthetic divergence-free flow advecting granules (no data needed)
    --all [--shard]   all movies (needs work/f1d/movo_NN.npz from step-F1d)
    --fig             aggregate + results/step_f11_oocytor_flow.png

Run: CUDA_VISIBLE_DEVICES=<free> bash -ic "python -I scripts/step_f11_oocytor_flow.py --all"
"""
import argparse
import glob
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

# (environment overrides exist for the synthetic end-to-end test, tmp/test_f1d_e2e.py)
BASE = os.environ.get("F1D_BASE", "/data1/TumorGroup/DATA/4d_foundation")
MOV = os.path.join(BASE, "oocytor_movies")
PROJ = os.environ.get("F1D_PROJ", os.path.expanduser("~/projects/4dcell"))
WORK = os.path.join(PROJ, "work", "f11")
F1D = os.path.join(PROJ, "work", "f1d")
F1E = os.path.join(PROJ, "work", "f1e")         # --contour f1e: the membranes of step-F1e (outputs: work/f11e)
F1F = os.path.join(PROJ, "work", "f1f")         # --contour f1f: the membranes of step-F1f (outputs: work/f11f)
RES = os.environ.get("F11_RES", os.path.join(PROJ, "results"))
PX_UM, DT_MIN = 0.227, 3.0                     # um / px, min / frame
DEV0 = "cuda" if torch.cuda.is_available() else "cpu"   # the inversion also runs on the CPU nodes
HP_SIG = 8.0                                   # high-pass sigma (px): removes Hoffman shading
PRE_SIG = float(os.environ.get("F11_PRE", "1.0"))   # pre-blur sigma (px): white noise at the pixel
                                                   # scale is "explained" by any sub-pixel flow (bilinear
                                                   # warping averages neighbours) -- real granules are > 2 px
LEVELS = (4, 2, 1)                           # pyramid factors, coarse -> fine
WARPS, CG_ITERS = 3, 30                     # warp iterations per level, PCG iterations each
LAM_S, LAM_N = 3.0, 1.0                        # Stokes penalty, no-penetration penalty
ERODE, BAND = 8, 12                            # px: interior inset, no-penetration band width
EPS = 0.01
NTH, K_HARM = 180, 6

SURF, INK, INK2, MUTED, GRID, AXIS = ("#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")
C1, C2, C3, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a19a"


# ============================== operators ==============================================
def pool(x, k):
    return x if k == 1 else F.avg_pool2d(x, k)


def curl(psi):
    """u = (d psi / dy, -d psi / dx) with central differences; zero-padded -> (uy, ux).
    (This order makes div u = d2psi/dx dy - d2psi/dy x = 0 identically.)"""
    ux = 0.5 * F.pad(psi[:, :, 2:, :] - psi[:, :, :-2, :], (0, 0, 1, 1))      # d / dy
    uy = -0.5 * F.pad(psi[:, :, :, 2:] - psi[:, :, :, :-2], (1, 1, 0, 0))     # -d / dx
    return uy, ux


def lap(psi):
    p = F.pad(psi, (1, 1, 1, 1), mode="replicate")
    return p[:, :, 1:-1, :-2] + p[:, :, 1:-1, 2:] + p[:, :, :-2, 1:-1] + p[:, :, 2:, 1:-1] - 4 * psi


def vorticity(uy, ux):
    """d ux / dy - d uy / dx, one-sided differences"""
    dux_dy = F.pad(ux[:, :, 1:, :] - ux[:, :, :-1, :], (0, 0, 0, 1))
    duy_dx = F.pad(uy[:, :, :, 1:] - uy[:, :, :, :-1], (0, 1, 0, 0))
    return dux_dy - duy_dx


def warp(img, ux, uy):
    """backward warp  img(x - u);  ux, uy in px of img's grid"""
    _, _, H, W = img.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=img.device, dtype=torch.float32),
                            torch.arange(W, device=img.device, dtype=torch.float32), indexing="ij")
    gx = (xx[None] - ux[:, 0]) * (2.0 / (W - 1)) - 1
    gy = (yy[None] - uy[:, 0]) * (2.0 / (H - 1)) - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border",
                         align_corners=True)


def erode(mask, k):
    """binary erosion of a float mask (B,1,H,W) by a (2k+1) square (max pool of the complement)"""
    return 1.0 - F.max_pool2d(1.0 - mask, 2 * k + 1, stride=1, padding=k)


def gblur(x, sigma):
    k = int(6 * sigma + 1)
    t = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    g = torch.exp(-0.5 * (t / sigma) ** 2)
    g = g / g.sum()
    return F.conv2d(F.conv2d(x, g.view(1, 1, 1, k), padding=(0, k // 2)),
                    g.view(1, 1, k, 1), padding=(k // 2, 0))


def highpass(x):
    """band-pass frames for the inversion: [pre-blur, high-pass]"""
    return gblur(x, PRE_SIG) - gblur(x, HP_SIG) if PRE_SIG > 0 else x - gblur(x, HP_SIG)


def grad_mag(img):
    dy = F.pad(img[:, :, 1:, :] - img[:, :, :-1, :], (0, 0, 0, 1))
    dx = F.pad(img[:, :, :, 1:] - img[:, :, :, :-1], (0, 1, 0, 0))
    return torch.sqrt(dy * dy + dx * dx)


# ============================== inversion ==============================================
def curl_t(vx, vy):
    """C^T v, the exact adjoint of the zero-padded central-difference curl (through autograd)"""
    psi = torch.zeros(vx.shape[0], 1, vx.shape[2], vx.shape[3], device=vx.device, requires_grad=True)
    uy, ux = curl(psi)
    return torch.autograd.grad((ux * vx + uy * vy).sum(), psi)[0]


def invert_flow(I0, I1, interior, bn_x, bn_y, band, lam_s=LAM_S, lam_n=LAM_N, levels=LEVELS,
                warps=3, cg_iters=30):
    """I0, I1 (B,1,H,W): high-passed frames t and t+1; interior (B,1,H,W) float 0/1;
    (bn_x, bn_y) outward unit normal, band (B,1,H,W) no-penetration weight.
    -> ux, uy (B,1,H,W) in px / frame.

    Coarse to fine; at each scale, warps x (linearised problem solved by preconditioned conjugate
    gradients):
        min_psi  sum W ( I1_w + g . du - I0 )^2  +  lam_S sum (lap psi)^2  +  lam_N sum band (u.n)^2
        du = curl(psi),  g = grad I1_w,  W = interior x confidence / sqrt(res^2 + eps^2)
    i.e. a Stokes-like (biharmonic stream-function) regularised least-squares problem; the Fourier
    symbol of the biharmonic operator is the preconditioner."""
    B, _, H, W = I0.shape
    dev = I0.device
    Ux = torch.zeros(B, 1, H, W, device=dev)
    Uy = torch.zeros(B, 1, H, W, device=dev)

    def up(x, size):
        return F.interpolate(x, size=size, mode="bilinear", align_corners=True)

    for ds in levels:
        i0, i1 = pool(I0, ds), pool(I1, ds)
        m = pool(interior, ds)
        wb = pool(band, ds)
        h, w = i0.shape[2:]
        nx, ny = up(bn_x, (h, w)), up(bn_y, (h, w))
        ux0, uy0 = up(Ux, (h, w)) / ds, up(Uy, (h, w)) / ds          # px of this level
        g0 = grad_mag(i0)
        p98 = torch.quantile(g0.reshape(B, -1)[:, ::37], 0.98, dim=1).clamp(min=1e-6)
        conf = (0.2 + (g0 / p98[:, None, None, None]).clamp(0, 1))
        fy = torch.fft.fftfreq(h, device=dev)[:, None]                 # cycles / px
        fx = torch.fft.rfftfreq(w, device=dev)[None, :]
        sin2 = torch.sin(math.pi * fy) ** 2 + torch.sin(math.pi * fx) ** 2          # |curl|^2 symbol
        lap_hat = (2 * torch.cos(math.pi * fy) + 2 * torch.cos(math.pi * fx) - 4)   # 5-point Laplacian

        def pre(r, c):                                               # Fourier preconditioner
            K = lam_s * lap_hat[None, None] ** 2 + c * sin2[None, None] + 1e-8
            return torch.fft.irfft2(torch.fft.rfft2(r) / K, s=(h, w))

        state = {}

        def A(p):
            p = p.detach().requires_grad_(True)
            uy, ux = curl(p)
            loss = (state["W"] * (state["gx"] * ux + state["gy"] * uy) ** 2).sum() \
                + lam_s * (lap(p) ** 2).sum() + lam_n * (wb * (nx * ux + ny * uy) ** 2).sum()
            return torch.autograd.grad(loss, p)[0]

        for _ in range(warps):
            i1w = warp(i1, -ux0, -uy0)
            gy_ = F.pad(i1w[:, :, 1:, :] - i1w[:, :, :-1, :], (0, 0, 0, 1))
            gx_ = F.pad(i1w[:, :, :, 1:] - i1w[:, :, :, :-1], (0, 1, 0, 0))
            r = i0 - i1w
            n = m.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1)
            eps2 = ((r ** 2) * m).sum(dim=(1, 2, 3), keepdim=True) / n       # robust residual scale
            W_ = m * conf / torch.sqrt(r ** 2 + eps2 + 1e-8)
            state.update(W=W_, gx=gx_, gy=gy_)
            b = curl_t(W_ * gx_ * r, W_ * gy_ * r)
            c = (W_ * (gx_ ** 2 + gy_ ** 2)).sum(dim=(1, 2, 3), keepdim=True) / n
            # preconditioned conjugate gradients
            x = torch.zeros_like(b)
            res, z = b.clone(), pre(b, c)
            p, rz = z.clone(), (res * z).sum(dim=(1, 2, 3), keepdim=True)
            for _ in range(cg_iters):
                Ap = A(p)
                alpha = rz / (p * Ap).sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-12)
                x = x + alpha * p
                res = res - alpha * Ap
                z = pre(res, c)
                rz_new = (res * z).sum(dim=(1, 2, 3), keepdim=True)
                p = z + (rz_new / rz.clamp(min=1e-12)) * p
                rz = rz_new
            duy, dux = curl(x.detach())
            ux0, uy0 = ux0 + dux, uy0 + duy
        with torch.no_grad():
            Ux, Uy = up(ux0, (H, W)) * ds, up(uy0, (H, W)) * ds
    return Ux, Uy
def flow_stats(ux, uy, interior, cy, cx):
    """per pair: rms speed, enstrophy, rigid-rotation rate, rms radial component (frame units)"""
    m = interior > 0.5
    m3 = m[:, 0]                                   # (B,H,W): broadcasting m itself would pair every
    _, _, H, W = ux.shape                          # flow with every other mask in the batch
    xs = torch.arange(W, device=ux.device, dtype=torch.float32)[None, None, :]   # (1,1,W)
    ys = torch.arange(H, device=ux.device, dtype=torch.float32)[None, :, None]   # (1,H,1)
    dx = xs - cx[:, None, None]                  # (B,1,W)
    dy = ys - cy[:, None, None]                  # (B,H,1)
    r = torch.sqrt(dx * dx + dy * dy).clamp(min=1.0)
    ur = (ux[:, 0] * dx + uy[:, 0] * dy) / r
    ut = (ux[:, 0] * -dy + uy[:, 0] * dx) / r
    n = m.sum(dim=(1, 2, 3)).clamp(min=1).float()
    sp2 = ((ux ** 2 + uy ** 2) * m).sum(dim=(1, 2, 3)) / n
    om = vorticity(uy, ux)
    ens = ((om ** 2) * m).sum(dim=(1, 2, 3)) / n
    rot = ((ut * r) * m3).sum(dim=(1, 2)) / ((r * r) * m3).sum(dim=(1, 2)).clamp(min=1)
    rad = (((ur ** 2) * m3).sum(dim=(1, 2)) / n).sqrt()
    coh = (ut * m3).sum(dim=(1, 2)) / (r * m3).sum(dim=(1, 2)).clamp(min=1)
    return dict(speed=torch.sqrt(sp2), enstrophy=ens, rot=rot, radial=rad, coh=coh)


# ============================== movie stage ============================================
def contour_masks(par, H, W, chunk=64):
    """masks (T,H,W) bool from Fourier contour params (dict of numpy arrays), on the GPU"""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = len(par["cx"])
    out = np.zeros((T, H, W), bool)
    yy = torch.arange(H, device=dev, dtype=torch.float32)[None, :, None]
    xx = torch.arange(W, device=dev, dtype=torch.float32)[None, None, :]
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        cy = torch.as_tensor(par["cy"][s:e], device=dev, dtype=torch.float32)[:, None, None]
        cx = torch.as_tensor(par["cx"][s:e], device=dev, dtype=torch.float32)[:, None, None]
        lr0 = torch.as_tensor(par["lr0"][s:e], device=dev, dtype=torch.float32)[:, None, None]
        a = torch.as_tensor(par["a"][s:e], device=dev, dtype=torch.float32)[:, :, None, None]
        b = torch.as_tensor(par["b"][s:e], device=dev, dtype=torch.float32)[:, :, None, None]
        dy, dx = yy - cy, xx - cx
        rho, th = torch.sqrt(dy * dy + dx * dx), torch.atan2(dy, dx)
        cc, ss = torch.cos(th), torch.sin(th)
        g = torch.zeros_like(rho)
        c, sn = cc, ss
        for k in range(K_HARM):
            g = g + a[:, k] * c + b[:, k] * sn
            c, sn = c * cc - sn * ss, c * ss + sn * cc
        out[s:e] = (rho < torch.exp(lr0) * torch.exp(0.7 * torch.tanh(g))).cpu().numpy()
    return out


def boundary(mask):
    """outward unit normal (from the blurred mask) and the no-penetration band, (B,1,H,W)"""
    mb = gblur(mask, 2.0)
    gy = F.pad(mb[:, :, 1:, :] - mb[:, :, :-1, :], (0, 0, 0, 1))
    gx = F.pad(mb[:, :, :, 1:] - mb[:, :, :, :-1], (0, 1, 0, 0))
    nrm = torch.sqrt(gx * gx + gy * gy).clamp(min=1e-6)
    band = (mask - erode(mask, BAND)).clamp(min=0)        # a ring just inside the membrane
    return gx / nrm, gy / nrm, band


def to_gpu01(arr):
    x = torch.from_numpy(np.ascontiguousarray(arr)).to(DEV0).float()
    T = x.shape[0]
    flat = x.reshape(T, -1)[:, ::37]
    lo, hi = torch.quantile(flat, 0.005, dim=1), torch.quantile(flat, 0.995, dim=1)
    x = ((x - lo[:, None, None]) / (hi - lo).clamp(min=1e-6)[:, None, None]).clamp(0, 1)
    return x.unsqueeze(1)


def process(mid, path, lam_key, chunk=96, ctrl_every=8):
    z = np.load(os.path.join(F1D, f"movo_{mid}.npz"))
    if f"{lam_key}_cx" not in z.files:
        return None
    sc = float(z["scale"]) if "scale" in z.files else 1.0     # F1d works on an upsampled grid
    par = {"cx": z[f"{lam_key}_cx"] / sc, "cy": z[f"{lam_key}_cy"] / sc,
           "lr0": z[f"{lam_key}_lr0"] - math.log(sc), "a": z[f"{lam_key}_a"], "b": z[f"{lam_key}_b"]}
    import tifffile
    with tifffile.TiffFile(path) as tf:
        arr = tf.series[0].asarray()
    if arr.ndim == 4:
        arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[:, 0]
    x = to_gpu01(arr)
    del arr
    T, _, H, W = x.shape
    masks = torch.from_numpy(contour_masks(par, H, W)).to(DEV0).float().unsqueeze(1)
    hp = highpass(x)
    del x
    interior = erode(masks, ERODE)
    bn_x, bn_y, band = boundary(masks)
    cy = torch.as_tensor(par["cy"], device=DEV0, dtype=torch.float32)
    cx = torch.as_tensor(par["cx"], device=DEV0, dtype=torch.float32)
    st = {k: [] for k in ("speed", "enstrophy", "rot", "radial", "coh")}
    ctl = {k: [] for k in ("cons", "tc")}
    snap_at = sorted(set(np.linspace(0, T - 2, 12).astype(int).tolist()))
    snap = np.zeros((len(snap_at), 2, math.ceil(H / 4), math.ceil(W / 4)), np.float32)
    for s in range(0, T - 1, chunk):
        e = min(T - 1, s + chunk)
        Ux, Uy = invert_flow(hp[s:e], hp[s + 1:e + 1], interior[s:e], bn_x[s:e], bn_y[s:e], band[s:e])
        d = flow_stats(Ux, Uy, interior[s:e], cy[s:e], cx[s:e])
        for k in st:
            st[k].append(d[k].cpu().numpy())
        if e - s >= 2:                             # consecutive flow fields must agree (no extra
            m2 = interior[s:e - 1] > 0.5           # inversion needed): a noise-fitted flow does not
            ctl["tc"].append(cosine(Ux[:-1], Uy[:-1], Ux[1:], Uy[1:], m2))
        ct = np.arange(s, e, ctrl_every)
        ct = ct[ct + 1 < T]
        if len(ct):
            idx = torch.as_tensor(ct, device=DEV0)
            # control (i): the backward pair must give the opposite flow
            bx, by = invert_flow(hp[idx + 1], hp[idx], interior[idx + 1], bn_x[idx + 1],
                                 bn_y[idx + 1], band[idx + 1])
            f0, f1 = Ux[idx - s], Uy[idx - s]
            ctl["cons"].append(cosine(f0, f1, -bx, -by, interior[idx] > 0.5))
        for j, t in enumerate(snap_at):
            if s <= t < e:
                snap[j] = torch.stack([Ux[t - s, 0], Uy[t - s, 0]], 0)[:, ::4, ::4].cpu().numpy()
        del Ux, Uy
    k = PX_UM / DT_MIN                                     # px / frame -> um / min
    return dict(mid=np.array(mid), T=np.array(T),
                t_h=(np.arange(T - 1, dtype=np.float32) + 0.5) * DT_MIN / 60.0,
                speed=np.concatenate(st["speed"]) * k, radial=np.concatenate(st["radial"]) * k,
                rot=np.concatenate(st["rot"]) / DT_MIN, coh=np.concatenate(st["coh"]),
                enstrophy=np.concatenate(st["enstrophy"]) * (k ** 2),
                cons=np.concatenate(ctl["cons"]) if ctl["cons"] else np.zeros(0),
                tc=np.concatenate(ctl["tc"]) if ctl["tc"] else np.zeros(0),
                snap_t=np.array(snap_at, np.int64), snap=snap, cy=par["cy"], cx=par["cx"], lr0=par["lr0"])


# ============================== synthetic self-test ====================================
def synth_movie(T=16, H=256, W=256, amp=300.0):
    """granule texture carried as a passive tracer by a known divergence-free flow (a Gaussian
    vortex that fades in time + a stationary cellular strain, wavelength = the cell scale), seen
    through a brightfield rim and photon noise.  Every frame is one resampling of the SAME base
    texture through the composed flow map (RK2, 4 sub-steps per frame): resampling frame to frame
    instead would blur the texture a little at every step, and that non-advective change is
    exactly what a flow estimator must not be asked to explain."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    R = 100.0
    cy, cx = (H - 1) / 2, (W - 1) / 2
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    base = np.zeros((H, W), np.float32)
    for s, a in ((3.5, 1.0), (6.0, 0.6), (10.0, 0.3)):      # granules 0.8-2.3 um at 0.227 um/px
        base += a * gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), s)
    psi = np.zeros((T - 1, H, W), np.float32)
    for t in range(T - 1):
        a_t = amp * (1.0 - 0.7 * t / (T - 2))              # px^2 / frame: the vortex fades in time
        psi[t] = a_t * np.exp(-r2 / R ** 2) + 0.1 * a_t * np.sin(2 * np.pi * xx / 128.0) * np.cos(2 * np.pi * yy / 128.0)
    ux_ = 0.5 * np.pad(psi[:, 2:, :] - psi[:, :-2, :], ((0, 0), (1, 1), (0, 0)))      # d psi / dy
    uy_ = -0.5 * np.pad(psi[:, :, 2:] - psi[:, :, :-2], ((0, 0), (0, 0), (1, 1)))     # -d psi / dx
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gx = torch.arange(W, device=dev, dtype=torch.float32)[None, None, None, :]
    gy = torch.arange(H, device=dev, dtype=torch.float32)[None, None, :, None]
    base_t = torch.from_numpy(base / base.std()).to(dev)[None, None]
    ux_t, uy_t = (torch.from_numpy(ux_).to(dev)[:, None], torch.from_numpy(uy_).to(dev)[:, None])

    def carry(img, Xx, Xy):                                # img(X) : one bilinear resampling
        return warp(img, gx - Xx, gy - Xy)

    frames = np.zeros((T, H, W), np.float32)
    frames[0] = base_t[0, 0].cpu().numpy()
    Xx, Xy = gx.repeat(1, 1, H, 1), gy.repeat(1, 1, 1, W)
    for t in range(1, T):
        u0x, u0y = ux_t[t - 1:t], uy_t[t - 1:t]
        for _ in range(4):                                 # backward RK2, 4 sub-steps of 1/4 frame
            mx, my = Xx - 0.125 * carry(u0x, Xx, Xy), Xy - 0.125 * carry(u0y, Xx, Xy)
            Xx, Xy = Xx - 0.25 * carry(u0x, mx, my), Xy - 0.25 * carry(u0y, mx, my)
        frames[t] = carry(base_t, Xx, Xy)[0, 0].cpu().numpy()
    disk = r2 < (R + 20) ** 2
    frames = 0.5 + 0.12 * frames + 0.08 * np.exp(-((np.sqrt(r2) - R - 20) / 1.5) ** 2) - 0.06 * disk
    frames += 0.02 * rng.standard_normal(frames.shape).astype(np.float32)
    return frames.astype(np.float32), ux_, uy_, np.repeat(disk[None], T, 0), cy, cx


def cosine(Ux, Uy, px, py, m):
    """cosine between two flow fields inside the mask m (B,1,H,W) bool, per pair -> numpy"""
    num = ((Ux * px + Uy * py) * m).sum(dim=(1, 2, 3))
    den = torch.sqrt(((Ux ** 2 + Uy ** 2) * m).sum(dim=(1, 2, 3))) \
        * torch.sqrt(((px ** 2 + py ** 2) * m).sum(dim=(1, 2, 3)))
    return (num / den.clamp(min=1e-9)).cpu().numpy()


def self_test(amp=300.0, lams=(0.3, 1.0, 3.0, 10.0, 30.0)):
    """known divergence-free flow -> what can the inversion recover, and at which lambda_S"""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    frames, uxt, uyt, disk, cy, cx = synth_movie(amp=amp)
    x = torch.from_numpy(frames).to(dev).float().unsqueeze(1)
    hp = highpass(x)
    masks = torch.from_numpy(disk).to(dev).float().unsqueeze(1)
    interior = erode(masks, ERODE)
    bn_x, bn_y, band = boundary(masks)
    T = x.shape[0]
    cyt = torch.full((T - 1,), cy, device=dev)
    cxt = torch.full((T - 1,), cx, device=dev)
    px, py = torch.from_numpy(uxt).to(dev)[:, None], torch.from_numpy(uyt).to(dev)[:, None]
    m = interior[:-1] > 0.5
    d_true = {k: v.cpu().numpy() for k, v in flow_stats(px, py, interior[:-1], cyt, cxt).items()}
    tc_true = np.median(cosine(px[:-1], py[:-1], px[1:], py[1:], interior[:-2] > 0.5))
    print(f"[test] synthetic flow, vortex amplitude {amp:g} px^2/frame: true rms speed "
          f"{np.median(d_true['speed']):.2f} px/frame (max {float(np.hypot(uxt, uyt).max()):.2f}), "
          f"rotation {np.median(d_true['rot']):+.4f} rad/frame, temporal coherence {tc_true:+.3f}",
          flush=True)
    idx = torch.arange(0, T - 1, 3, device=dev)
    idx = idx[idx + 1 < T]
    i2 = idx[idx + 10 < T]
    best, rows = (None, -2.0, None, None), []
    for lam in lams:
        Ux, Uy = invert_flow(hp[:-1], hp[1:], interior[:-1], bn_x[:-1], bn_y[:-1], band[:-1], lam_s=lam)
        d = {k: v.cpu().numpy() for k, v in flow_stats(Ux, Uy, interior[:-1], cyt, cxt).items()}
        cos = cosine(Ux, Uy, px, py, m)
        bx, by = invert_flow(hp[idx + 1], hp[idx], interior[idx + 1], bn_x[idx + 1], bn_y[idx + 1],
                             band[idx + 1], lam_s=lam)
        cons = cosine(Ux[idx], Uy[idx], -bx, -by, m[idx])
        mm2 = interior[:-2] > 0.5
        tc = cosine(Ux[:-1], Uy[:-1], Ux[1:], Uy[1:], mm2)
        rows.append((lam, np.median(cos), np.median(d['speed'] / d_true['speed']), np.median(cons),
                     np.median(tc)))
        print(f"[test]   lambda_S {lam:<5g} cosine(true) {np.median(cos):+.3f}   speed ratio "
              f"{np.median(d['speed'] / d_true['speed']):.2f}   rotation {np.median(d['rot']):+.4f}   "
              f"fwd/bwd consistency {np.median(cons):+.3f}   temporal coherence {np.median(tc):+.3f}",
              flush=True)
        if np.median(cos) > best[1]:
            best = (lam, np.median(cos), Ux, Uy)
    lam, _, Ux, Uy = best
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
    st = 8
    Hh, Ww = frames.shape[1:]
    Y, X = np.mgrid[0:Hh:st, 0:Ww:st]
    t = 1
    Uxn, Uyn = Ux[t, 0].cpu().numpy(), Uy[t, 0].cpu().numpy()
    scale = 1.6 * float(np.hypot(uxt[t], uyt[t]).max())
    ax[0].imshow(frames[t], cmap="gray", vmin=0.3, vmax=0.7)
    ax[0].quiver(X, Y, uxt[t, ::st, ::st], uyt[t, ::st, ::st], color=C2, scale=scale, width=0.004)
    ax[1].imshow(frames[t], cmap="gray", vmin=0.3, vmax=0.7)
    ax[1].quiver(X, Y, Uxn[::st, ::st], Uyn[::st, ::st], color=C1, scale=scale, width=0.004)
    ax[2].imshow(hp[t, 0].cpu().numpy(), cmap="gray", vmin=-0.05, vmax=0.05)
    ax[2].quiver(X, Y, Uxn[::st, ::st], Uyn[::st, ::st], color=C3, scale=scale, width=0.004)
    for a, ttl in zip(ax, (f"true divergence-free flow  (t = {t})",
                           f"Stokes-regularised estimate  (lambda_S = {lam:g})",
                           "estimate on the high-pass frame")):
        a.set_title(ttl, loc="left")
        a.set_axis_off()
    os.makedirs(RES, exist_ok=True)
    out = os.path.join(RES, "step_f11_selftest.png")
    fig.savefig(out, bbox_inches="tight", dpi=100)
    print("[out]", out)


# ============================== main ===================================================
def main():
    global F1D, WORK
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lam", default=None, help="F1d temporal key, e.g. t3000 (default: chosen.txt)")
    ap.add_argument("--contour", default="f1d", choices=("f1d", "f1e", "f1f"),
                    help="whose membrane bounds the flow: F1d's (default), F1e's (work/f1e, key r<lambda_R>) or "
                         "F1f's (work/f1f, key l<lambda_L>); outputs go to work/f11e / work/f11f")
    ap.add_argument("--latched-only", action="store_true",
                    help="--contour f1e / f1f: only the movies in which the new term acted somewhere (elsewhere "
                         "the membrane is F1d's and work/f11 already holds the result)")
    args = ap.parse_args()
    if args.contour == "f1e":
        F1D, WORK = F1E, os.path.join(PROJ, "work", "f11e")
    elif args.contour == "f1f":
        F1D, WORK = F1F, os.path.join(PROJ, "work", "f11f")
    os.makedirs(WORK, exist_ok=True)
    if args.test:
        for amp in (float(v) for v in os.environ.get("F11_TEST_AMP", "60,300").split(",")):
            self_test(amp)
        return
    lam = args.lam
    if lam is None:
        cp = os.path.join(F1D, "chosen.txt")
        lam = {"f1d": "t", "f1e": "r", "f1f": "l"}[args.contour] + \
            (f"{float(open(cp).read().split()[0]):g}" if os.path.exists(cp) else "0")
    movies = sorted((int(os.path.basename(p)[5:-4]), p) for p in glob.glob(os.path.join(MOV, "movo_*.tif")))
    sh, n = (int(v) for v in args.shard.split("/"))
    movies = [m for i, m in enumerate(movies) if i % n == sh]
    todo = [(mid, p) for mid, p in movies if os.path.exists(os.path.join(F1D, f"movo_{mid}.npz"))]
    if args.latched_only:
        def acted(mid):
            z = np.load(os.path.join(F1D, f"movo_{mid}.npz"))
            if "latch" in z.files:
                return float(np.max(z["latch"])) > 0
            return max(float(np.max(z[lam + "_w_in"])), float(np.max(z[lam + "_w_out"]))) > 0
        todo = [(mid, p) for mid, p in todo if acted(mid)]
    if args.limit:
        todo = todo[:args.limit]
    print(f"[all] {len(todo)} movies with an {args.contour} contour (shard {args.shard}); contour key {lam}; "
          f"lambda_S {LAM_S} lambda_N {LAM_N}", flush=True)
    t0 = time.time()
    nd = 0
    for i, (mid, path) in enumerate(todo):
        outp = os.path.join(WORK, f"movo_{mid}.npz")
        if os.path.exists(outp):
            continue
        nd += 1
        try:
            out = process(mid, path, lam)
            if out is None:
                print(f"[all] movo_{mid}: no contour key {lam} in the F1d output", flush=True)
                continue
            np.savez_compressed(outp, **out)
            print(f"[all] {i + 1}/{len(todo)} movo_{mid}  T={int(out['T'])}  speed med "
                  f"{np.median(out['speed']):.2f} um/min  first hour {out['speed'][:20].mean():.2f}  "
                  f"cons {np.median(out['cons']) if out['cons'].size else float('nan'):+.2f}  "
                  f"coherence {np.median(out['tc']) if out['tc'].size else float('nan'):+.2f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            import traceback
            print(f"[all] movo_{mid} FAILED: {e!r}", flush=True)
            traceback.print_exc()
    print(f"[all] shard done: {nd} processed in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
