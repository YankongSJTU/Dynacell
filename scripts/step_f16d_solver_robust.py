#!/usr/bin/env python
"""step_f16d_solver_robust.py -- E2 of the 2026-12-28 expert review: the Stokes solver underestimates the speed by 28 %
on the low-contrast / high-noise synthetic movie (hard60).  The reviewer attributes this to the quadratic biharmonic
penalty lam_S |lap psi|^2 and asks for a Charbonnier / Huber penalty or a spatially adaptive lam_S.

F11.invert_flow with a spatially weighted Stokes penalty  lam_S * sum W(p) (lap psi)^2, W renormalised to mean 1
inside the domain (so lam_S keeps its scale):
  * robust = delta_frac : Charbonnier penalty sqrt((lap psi)^2 + delta^2) by iteratively reweighted least squares,
                          delta = delta_frac * rms(vorticity of the current estimate); IRLS weights 1/sqrt(om^2+delta^2)
  * snr    = beta       : W ~ conf^-beta with conf = 0.2 + |grad I| / p98 (less smoothing where the image gradient is strong)
Reference: the published quadratic penalty (lam_S = 3) and its lam_S scan -- at MATCHED cosine(true) the robust
penalty must give a higher speed ratio, otherwise a smaller lam_S would do the same job.
Same three synthetic movies as step_f12g_flow_baselines (amp60 / amp300 / hard60), same metrics.
Run (GPU, ~5 min): python -I scripts/step_f16d_solver_robust.py  -> results/f16/solver_robust.json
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
RES = os.environ.get("F16_RES") or os.path.join(PROJ, "results", "f16")
os.makedirs(RES, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f11 = load("f11", os.path.join(PROJ, "scripts", "step_f11_oocytor_flow.py"))
K_UM_MIN = f11.PX_UM * 60.0 / f11.DT_MIN                   # px/frame -> um/h


def harden(frames, disk, contrast=0.4, extra_noise=0.03, seed=1):
    """step_f12g_flow_baselines.harden: the F11 test movie with oocyte-like imaging (2.5x lower granule contrast,
    2.5x more photon noise; the deterministic brightfield rim and disk shading are re-added unchanged)"""
    H, W = frames.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot(yy - (H - 1) / 2, xx - (W - 1) / 2)
    rim = 0.08 * np.exp(-((r - 120.0) / 1.5) ** 2) - 0.06 * disk[0].astype(np.float32)
    tex = frames - (0.5 + rim[None])
    rng = np.random.default_rng(seed)
    return (0.5 + contrast * tex + extra_noise * rng.standard_normal(frames.shape).astype(np.float32) + rim[None]).astype(np.float32)


def div_energy(ux, uy, m):
    ddx = np.pad(ux[:, 1:] - ux[:, :-1], ((0, 0), (1, 0)))
    ddy = np.pad(uy[1:, :] - uy[:-1, :], ((1, 0), (0, 0)))
    gx = np.pad(ux[:, 1:] - ux[:, :-1], ((0, 0), (1, 0))) ** 2 + np.pad(uy[1:, :] - uy[:-1, :], ((1, 0), (0, 0))) ** 2
    return float(((ddx + ddy) ** 2 * m).sum() / max((gx * m).sum(), 1e-9))


def invert_flow_w(I0, I1, interior, bn_x, bn_y, band, lam_s=f11.LAM_S, lam_n=f11.LAM_N, levels=f11.LEVELS,
                  warps=f11.WARPS, cg_iters=f11.CG_ITERS, robust=0.0, snr=0.0, irls_iter=2):
    """F11.invert_flow verbatim except for the Stokes penalty lam_S * sum W(p) (lap psi)^2 -- see the module docstring"""
    B, _, H, W = I0.shape
    dev = I0.device
    Ux = torch.zeros(B, 1, H, W, device=dev)
    Uy = torch.zeros(B, 1, H, W, device=dev)

    def up(x, size):
        return F.interpolate(x, size=size, mode="bilinear", align_corners=True)

    for ds in levels:
        i0, i1 = f11.pool(I0, ds), f11.pool(I1, ds)
        m = f11.pool(interior, ds)
        wb = f11.pool(band, ds)
        h, w = i0.shape[2:]
        nx, ny = up(bn_x, (h, w)), up(bn_y, (h, w))
        ux0, uy0 = up(Ux, (h, w)) / ds, up(Uy, (h, w)) / ds
        g0 = f11.grad_mag(i0)
        p98 = torch.quantile(g0.reshape(B, -1)[:, ::37], 0.98, dim=1).clamp(min=1e-6)
        conf = (0.2 + (g0 / p98[:, None, None, None]).clamp(0, 1))
        W_base = conf ** (-snr) if snr > 0 else torch.ones_like(conf)   # SNR-adaptive part (constant within a level)
        fy = torch.fft.fftfreq(h, device=dev)[:, None]
        fx = torch.fft.rfftfreq(w, device=dev)[None, :]
        sin2 = torch.sin(math.pi * fy) ** 2 + torch.sin(math.pi * fx) ** 2
        lap_hat = (2 * torch.cos(math.pi * fy) + 2 * torch.cos(math.pi * fx) - 4)

        def pre(r, c):
            K = lam_s * lap_hat[None, None] ** 2 + c * sin2[None, None] + 1e-8
            return torch.fft.irfft2(torch.fft.rfft2(r) / K, s=(h, w))

        state = {}

        def A(p):
            p = p.detach().requires_grad_(True)
            uy, ux = f11.curl(p)
            loss = (state["W"] * (state["gx"] * ux + state["gy"] * uy) ** 2).sum() \
                + lam_s * (state["W_S"] * f11.lap(p) ** 2).sum() + lam_n * (wb * (nx * ux + ny * uy) ** 2).sum()
            return torch.autograd.grad(loss, p)[0]

        n_in = m.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1)
        for _ in range(warps):
            for _it in range(irls_iter if robust > 0 else 1):
                i1w = f11.warp(i1, -ux0, -uy0)
                gy_ = F.pad(i1w[:, :, 1:, :] - i1w[:, :, :-1, :], (0, 0, 0, 1))
                gx_ = F.pad(i1w[:, :, :, 1:] - i1w[:, :, :, :-1], (0, 1, 0, 0))
                r = i0 - i1w
                n = m.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1)
                eps2 = ((r ** 2) * m).sum(dim=(1, 2, 3), keepdim=True) / n
                W_ = m * conf / torch.sqrt(r ** 2 + eps2 + 1e-8)
                if robust > 0:
                    om = f11.vorticity(uy0, ux0)                                   # ~ lap psi of the current estimate
                    delta = robust * torch.sqrt(((om ** 2) * m).sum(dim=(1, 2, 3), keepdim=True) / n_in).clamp(min=1e-8)
                    W_S = W_base / torch.sqrt(om ** 2 + delta ** 2 + 1e-12)
                else:
                    W_S = W_base
                W_S = W_S * (n_in / (W_S * m).sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-12))   # mean 1 inside the domain
                state.update(W=W_, gx=gx_, gy=gy_, W_S=W_S)
                b = f11.curl_t(W_ * gx_ * r, W_ * gy_ * r)
                c = (W_ * (gx_ ** 2 + gy_ ** 2)).sum(dim=(1, 2, 3), keepdim=True) / n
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
                duy, dux = f11.curl(x.detach())
                ux0, uy0 = ux0 + dux, uy0 + duy
        with torch.no_grad():
            Ux, Uy = up(ux0, (H, W)) * ds, up(uy0, (H, W)) * ds
    return Ux, Uy


def evaluate(Ux, Uy, px, py, m_t, interior, cyt, cxt, hp, bn_x, bn_y, band, lam_s, robust, snr, sp_true, T):
    cos = f11.cosine(Ux, Uy, px, py, m_t)
    sp = f11.flow_stats(Ux, Uy, interior[:-1], cyt, cxt)["speed"].cpu().numpy() * K_UM_MIN
    ux_s, uy_s, mm = Ux[:, 0].cpu().numpy(), Uy[:, 0].cpu().numpy(), m_t[:, 0].cpu().numpy()
    idx = torch.arange(0, T - 1, 3, device=DEV)
    idx = idx[idx + 1 < T]
    bx, by = invert_flow_w(hp[idx + 1], hp[idx], interior[idx + 1], bn_x[idx + 1], bn_y[idx + 1], band[idx + 1],
                           lam_s=lam_s, robust=robust, snr=snr)
    cons = f11.cosine(Ux[idx], Uy[idx], -bx, -by, m_t[idx])
    mm2 = interior[:-2] > 0.5
    tc = f11.cosine(Ux[:-1], Uy[:-1], Ux[1:], Uy[1:], mm2)
    return dict(cos=float(np.median(cos)), speed_ratio=float(np.median(sp) / sp_true),
                div=float(np.mean([div_energy(ux_s[t], uy_s[t], mm[t]) for t in range(T - 1)])),
                cons=float(np.median(cons)), tc=float(np.median(tc)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reference + one robust setting only (smoke)")
    a = ap.parse_args()
    settings = [("quad", 3.0, 0.0, 0.0), ("quad", 1.0, 0.0, 0.0), ("quad", 0.3, 0.0, 0.0), ("quad", 10.0, 0.0, 0.0)]
    for d in (0.25, 0.5, 1.0):
        for lam in (1.0, 3.0, 10.0):
            settings.append(("charbonnier", lam, d, 0.0))
    for beta in (0.5, 1.0):
        for lam in (3.0, 10.0):
            settings.append(("snr", lam, 0.0, beta))
    settings += [("both", 3.0, 0.5, 0.5), ("both", 10.0, 0.5, 0.5)]
    if a.quick:
        settings = settings[:1] + [settings[5]]
    out = {}
    t_all = time.time()
    for case, amp, hard in (("amp60", 60.0, False), ("amp300", 300.0, False), ("hard60", 60.0, True)):
        frames, uxt, uyt, disk, cy, cx = f11.synth_movie(amp=amp)
        if hard:
            frames = harden(frames, disk)
        x = torch.from_numpy(frames).to(DEV).float().unsqueeze(1)
        hp = f11.highpass(x)
        masks = torch.from_numpy(disk).to(DEV).float().unsqueeze(1)
        interior = f11.erode(masks, f11.ERODE)
        bn_x, bn_y, band = f11.boundary(masks)
        T = x.shape[0]
        cyt, cxt = torch.full((T - 1,), cy, device=DEV), torch.full((T - 1,), cx, device=DEV)
        px, py = torch.from_numpy(uxt).to(DEV)[:, None], torch.from_numpy(uyt).to(DEV)[:, None]
        m_t = interior[:-1] > 0.5
        sp_true = float(np.median(f11.flow_stats(px, py, interior[:-1], cyt, cxt)["speed"].cpu().numpy())) * K_UM_MIN
        out[case] = dict(true_speed=sp_true, rows=[])
        print(f"[e2] {case}: true rms speed {sp_true:.2f} um/h", flush=True)
        for name, lam, d, beta in settings:
            tt = time.time()
            Ux, Uy = invert_flow_w(hp[:-1], hp[1:], interior[:-1], bn_x[:-1], bn_y[:-1], band[:-1],
                                   lam_s=lam, robust=d, snr=beta)
            if DEV.type == "cuda":
                torch.cuda.synchronize()
            ms = 1000 * (time.time() - tt) / (T - 1)
            r = evaluate(Ux, Uy, px, py, m_t, interior, cyt, cxt, hp, bn_x, bn_y, band, lam, d, beta, sp_true, T)
            r.update(method=name, lam_s=lam, delta_frac=d, beta=beta, ms_per_pair=ms)
            out[case]["rows"].append(r)
            print(f"   {name:11s} lam_S {lam:4g} delta {d:4.2f} beta {beta:4.2f} | cosine(true) {r['cos']:+.3f}  speed ratio {r['speed_ratio']:.2f}  "
                  f"div {r['div']:.3f}  cons {r['cons']:+.2f}  tc {r['tc']:+.2f}  {ms:6.1f} ms/pair", flush=True)
    json.dump(out, open(os.path.join(RES, "solver_robust.json"), "w"), indent=1, default=float)
    # matched-cosine summary for hard60
    rows = out["hard60"]["rows"]
    ref = rows[0]
    print(f"[e2] hard60 reference (quadratic, lam_S 3): cosine {ref['cos']:+.3f}, speed ratio {ref['speed_ratio']:.2f}")
    for r in rows:
        if r["method"] != "quad" and r["cos"] >= ref["cos"] - 0.005:
            print(f"[e2]   {r['method']} lam_S {r['lam_s']:g} delta {r['delta_frac']} beta {r['beta']}: cosine {r['cos']:+.3f} (>= ref)  speed ratio {r['speed_ratio']:.2f}  "
                  f"({(r['speed_ratio'] / ref['speed_ratio'] - 1) * 100:+.0f}%)")
    print(f"[e2] wrote {RES}/solver_robust.json ({time.time() - t_all:.0f}s)", flush=True)
    print("F16D-SOLVER-DONE", flush=True)


if __name__ == "__main__":
    main()
