#!/usr/bin/env python
"""step_f12g_flow_baselines.py -- is the physics prior necessary?  Unconstrained optical flow on exactly the solver's inputs (2026-12-23)

A. Synthetic ground truth (the F11 self-test movie: granules carried by a KNOWN divergence-free flow, brightfield rim + photon
   noise): Stokes-regularised stream-function inversion (lambda_S = 3, the published setting) vs Farneback, TV-L1 and ILLK
   optical flow -> cosine(true), rms-speed ratio, divergence energy.
B. The Oocytor movies with a confident solver flow (cons_med > 0.3): same frames, same high-pass, same F1d membrane interior;
   optical-flow speed per pair -> population trajectory (NEBD surge ratio), cross-movie agreement with the solver, temporal
   coherence of consecutive fields, interior/exterior speed ratio (drift).
C. Cost per frame pair: solver (GPU) vs Farneback / TV-L1 (CPU), and the frozen encoder per tubelet.
Run (GPU): python -I scripts/step_f12g_flow_baselines.py [--stride 2] [--limit 0]
  -> results/f12g/flow_baselines.json, paper_v4/fig_flow_baselines.png
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--stride", type=int, default=1, help="frame-pair stride for Farneback (TV-L1 uses max(2, 2*stride))")
ap.add_argument("--limit", type=int, default=0, help="only the first N movies (smoke)")
ap.add_argument("--procs", type=int, default=8)
a = ap.parse_args()
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
SCRIPTS = os.path.join(PROJ, "scripts")
OUTD = os.path.join(PROJ, "results", "f12g")
PAPER = os.environ.get("PAPER_DIR", os.path.join(PROJ, "paper_v4"))
os.makedirs(OUTD, exist_ok=True)
os.makedirs(PAPER, exist_ok=True)
t0 = time.time()


def load_mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f11 = load_mod("f11", "step_f11_oocytor_flow.py")
import cv2  # noqa: E402
from skimage.registration import optical_flow_tvl1, optical_flow_ilk  # noqa: E402
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K_UM_MIN = f11.PX_UM / f11.DT_MIN


# ---------------------------------------------------------------- optical flow on one pair (CPU)
def to_u8(img):
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)


def of_pair(i0, i1, method):
    """i0, i1 float (H, W): -> ux, uy (px/frame, x = columns)."""
    if method == "farneback":
        f0, f1 = to_u8(i0), to_u8(i1)
        flow = cv2.calcOpticalFlowFarneback(f0, f1, None, 0.5, 4, 25, 4, 7, 1.5, cv2.OPTFLOW_FARNEBACK_GAUSSIAN)
        return flow[..., 0].astype(np.float32), flow[..., 1].astype(np.float32)
    lo = min(i0.min(), i1.min())
    hi = max(i0.max(), i1.max())
    r0 = ((i0 - lo) / (hi - lo)).astype(np.float32)
    r1 = ((i1 - lo) / (hi - lo)).astype(np.float32)
    if method == "tvl1":
        v, u = optical_flow_tvl1(r0, r1, attachment=15, num_warp=5, num_iter=5, tol=1e-3, prefilter=True)
    else:
        v, u = optical_flow_ilk(r0, r1, radius=7, num_warp=10, prefilter=True)
    return u.astype(np.float32), v.astype(np.float32)


def rms_inside(ux, uy, m):
    return float(np.sqrt(((ux ** 2 + uy ** 2) * m).sum() / max(m.sum(), 1)))


def div_energy(ux, uy, m):
    ddx = np.pad(ux[:, 1:] - ux[:, :-1], ((0, 0), (1, 0)))
    ddy = np.pad(uy[1:, :] - uy[:-1, :], ((1, 0), (0, 0)))
    gx = np.pad(ux[:, 1:] - ux[:, :-1], ((0, 0), (1, 0))) ** 2 + np.pad(uy[1:, :] - uy[:-1, :], ((1, 0), (0, 0))) ** 2
    return float(((ddx + ddy) ** 2 * m).sum() / max((gx * m).sum(), 1e-9))


def cos_np(ux0, uy0, ux1, uy1, m):
    num = ((ux0 * ux1 + uy0 * uy1) * m).sum()
    den = math.sqrt(((ux0 ** 2 + uy0 ** 2) * m).sum() * ((ux1 ** 2 + uy1 ** 2) * m).sum()) + 1e-12
    return float(num / den)


def movie_job(args):
    """all pairs of one movie on the CPU: dict of per-pair arrays for each method"""
    hp_u8, hp_f16, interior, stride, t_h, raw_u8 = args
    T = hp_u8.shape[0]
    out = {}
    from scipy.ndimage import binary_dilation
    ext = (~interior) & binary_dilation(interior, structure=np.ones((1, 25, 25), bool))     # 12 px ring outside the membrane
    cv2.setNumThreads(1)
    for method, st in (("farneback", stride), ("tvl1", max(4, stride * 4)), ("farneback_raw", stride)):
        sp, sp_ext, coh, tms = [], [], [], []
        prev = None
        for t in range(0, T - 1, st):
            if method == "farneback_raw":
                i0, i1 = raw_u8[t].astype(np.float32) / 255.0, raw_u8[t + 1].astype(np.float32) / 255.0
            else:
                i0, i1 = hp_f16[t].astype(np.float32), hp_f16[t + 1].astype(np.float32)
            tt = time.time()
            ux, uy = of_pair(i0, i1, "farneback" if method.startswith("farneback") else "tvl1")
            tms.append(time.time() - tt)
            m = interior[t]
            sp.append(rms_inside(ux, uy, m) * K_UM_MIN)
            sp_ext.append(rms_inside(ux, uy, ext[t]) * K_UM_MIN)
            if prev is not None:                                        # consecutive computed fields (spacing st frames)
                coh.append(cos_np(ux, uy, prev[1], prev[2], m & interior[prev[0]]))
            prev = (t, ux, uy)
        out[method] = dict(t=t_h[np.minimum(np.arange(0, T - 1, st), len(t_h) - 1)], speed=np.array(sp), speed_ext=np.array(sp_ext),
                           coh=np.array(coh), ms_per_pair=1000 * float(np.mean(tms)) if tms else float("nan"))
    return out


def stage_movie(mid, lam):
    """load one movie, high-pass on the GPU, membrane interior from the F1d contour -> CPU arrays for the workers"""
    path = os.path.join(f11.MOV, f"movo_{mid}.tif")
    zp = os.path.join(f11.F1D, f"movo_{mid}.npz")
    if not (os.path.exists(path) and os.path.exists(zp)):
        return None
    z = np.load(zp)
    if f"{lam}_cx" not in z.files:
        return None
    sc = float(z["scale"]) if "scale" in z.files else 1.0
    par = {"cx": z[f"{lam}_cx"] / sc, "cy": z[f"{lam}_cy"] / sc, "lr0": z[f"{lam}_lr0"] - math.log(sc), "a": z[f"{lam}_a"], "b": z[f"{lam}_b"]}
    with tifffile.TiffFile(path) as tf:
        arr = tf.series[0].asarray()
    if arr.ndim == 4:
        arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[:, 0]
    xg = f11.to_gpu01(arr)
    del arr
    T, _, H, W = xg.shape
    hp = f11.highpass(xg)
    masks = torch.from_numpy(f11.contour_masks(par, H, W)).to(DEV).float().unsqueeze(1)
    interior = f11.erode(masks, f11.ERODE)[:, 0].cpu().numpy() > 0.5
    hp_f = hp[:, 0].cpu().numpy()
    raw_u8 = (xg[:, 0].cpu().numpy() * 255.0).round().astype(np.uint8)
    hp_u8 = np.stack([to_u8(hp_f[t]) for t in range(T)])
    t_h = (np.arange(T - 1, dtype=np.float32) + 0.5) * f11.DT_MIN / 60.0
    del xg, hp, masks
    return (hp_u8, hp_f.astype(np.float16), interior, t_h, raw_u8)


# ===================================================================================== A. synthetic ground truth
print("=== A. synthetic ground truth (known divergence-free flow) ===", flush=True)
synth = {}


def harden(frames, disk, contrast=0.4, extra_noise=0.03, seed=1):
    """the F11 test movie with oocyte-like imaging: 2.5x lower granule contrast and 2.5x more photon noise
    (the deterministic brightfield rim and disk shading are re-added unchanged)."""
    H, W = frames.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cy, cx = (H - 1) / 2, (W - 1) / 2
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rim = 0.08 * np.exp(-((r - 120.0) / 1.5) ** 2) - 0.06 * disk[0].astype(np.float32)
    tex = frames - (0.5 + rim[None])
    rng = np.random.default_rng(seed)
    return (0.5 + contrast * tex + extra_noise * rng.standard_normal(frames.shape).astype(np.float32) + rim[None]).astype(np.float32)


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
    tt = time.time()
    Ux, Uy = f11.invert_flow(hp[:-1], hp[1:], interior[:-1], bn_x[:-1], bn_y[:-1], band[:-1], lam_s=f11.LAM_S)
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    ms_solver = 1000 * (time.time() - tt) / (T - 1)
    cos_s = f11.cosine(Ux, Uy, px, py, m_t)
    sp_s = f11.flow_stats(Ux, Uy, interior[:-1], cyt, cxt)["speed"].cpu().numpy() * K_UM_MIN
    ux_s = Ux[:, 0].cpu().numpy()
    uy_s = Uy[:, 0].cpu().numpy()
    mm = m_t[:, 0].cpu().numpy()
    synth[case] = dict(true_speed=sp_true, solver=dict(cos=float(np.median(cos_s)), speed_ratio=float(np.median(sp_s) / sp_true),
                                                      div=float(np.mean([div_energy(ux_s[t], uy_s[t], mm[t]) for t in range(T - 1)])), ms_per_pair=ms_solver))
    hp_np = hp[:, 0].cpu().numpy()
    for method in ("farneback", "tvl1", "illk"):
        cs, sr, dv, tms = [], [], [], []
        for t in range(0, T - 1, 3):
            tt = time.time()
            ux, uy = of_pair(hp_np[t], hp_np[t + 1], method)
            tms.append(time.time() - tt)
            cs.append(cos_np(ux, uy, uxt[t], uyt[t], mm[t]))
            sr.append(rms_inside(ux, uy, mm[t]) * K_UM_MIN / sp_true)
            dv.append(div_energy(ux, uy, mm[t]))
        synth[case][method] = dict(cos=float(np.median(cs)), speed_ratio=float(np.median(sr)), div=float(np.mean(dv)), ms_per_pair=1000 * float(np.mean(tms)))
    for k in ("solver", "farneback", "tvl1", "illk"):
        v = synth[case][k]
        print(f"  {case:7s} {k:10s} cosine(true) {v['cos']:+.3f}  speed ratio {v['speed_ratio']:.2f}  div energy {v['div']:.3f}  {v['ms_per_pair']:.1f} ms/pair", flush=True)

# ===================================================================================== B. real movies
print("=== B. Oocytor movies with a confident solver flow ===", flush=True)
Z = np.load(os.path.join(PROJ, "work", "f12c", "oocytor48.npz"))
det = np.where(Z["cons_med"] > 0.3)[0]
if a.limit:
    det = det[:a.limit]
cp = os.path.join(f11.F1D, "chosen.txt")
lam = "t" + (f"{float(open(cp).read().split()[0]):g}" if os.path.exists(cp) else "0")
import tifffile  # noqa: E402

of_rows, solv, staged = [], [], []
CHUNK = 12
with Pool(a.procs) as pool:
    for c0 in range(0, len(det), CHUNK):
        jobs = []
        for mid in det[c0:c0 + CHUNK]:
            st = stage_movie(int(mid), lam)
            if st is None:
                continue
            z11 = np.load(os.path.join(f11.WORK, f"movo_{int(mid)}.npz"))
            solv.append(dict(t=z11["t_h"], speed=z11["speed"], tc=float(np.nanmedian(z11["tc"])) if len(z11["tc"]) else float("nan")))
            staged.append(int(mid))
            jobs.append((st[0], st[1], st[2], a.stride, st[3], st[4]))
        of_rows += pool.map(movie_job, jobs, chunksize=1)
        del jobs
        print(f"  {len(of_rows)}/{len(det)} movies done ({time.time() - t0:.0f}s)", flush=True)
print(f"  optical flow done: {len(of_rows)} movies, Farnebäck stride {a.stride}, TV-L1 stride {max(4, a.stride * 4)} ({time.time() - t0:.0f}s)", flush=True)


def population(rows, key="speed", tkey="t", bins=None):
    """mean over movies of speed(t) on a common 0.25 h grid"""
    grid = np.arange(0.0, 16.0, 0.25) if bins is None else bins
    acc = np.zeros(len(grid))
    cnt = np.zeros(len(grid))
    for r in rows:
        if r is None or len(r[tkey]) == 0:
            continue
        tt, sp = np.asarray(r[tkey]), np.asarray(r[key])
        sel = np.isfinite(sp) & (tt >= grid[0]) & (tt <= grid[-1] + 0.25)
        b = np.digitize(tt[sel], grid) - 1
        np.add.at(acc, b, sp[sel])
        np.add.at(cnt, b, 1)
    return grid, acc / np.maximum(cnt, 1), cnt


real = {}
g, s_mean, _ = population(solv)
early, late = (g >= 0) & (g <= 1.0), (g >= 2.0) & (g <= 4.0)
real["solver"] = dict(surge=float(s_mean[early].mean() / s_mean[late].mean()), traj=s_mean.tolist(),
                      coh=float(np.nanmedian([r["tc"] for r in solv])), speed_ratio_ext=None,
                      mean_speed=float(np.mean([np.nanmean(r["speed"]) for r in solv])))
for i, method in enumerate(("farneback", "tvl1", "farneback_raw")):
    rows = [r[method] for r in of_rows]
    g2, m2, _ = population(rows)
    mm = [np.nanmean(r["speed"]) for r in rows if len(r["speed"])]
    ms = [np.nanmean(solv[j]["speed"]) for j in range(len(rows)) if len(rows[j]["speed"])]
    real[method] = dict(surge=float(m2[(g2 >= 0) & (g2 <= 1.0)].mean() / m2[(g2 >= 2.0) & (g2 <= 4.0)].mean()), traj=m2.tolist(),
                        coh=float(np.nanmedian([np.nanmedian(r["coh"]) for r in rows if len(r["coh"])])) if any(len(r["coh"]) for r in rows) else float("nan"),
                        int_ext=float(np.mean([np.nanmean(r["speed"]) / max(np.nanmean(r["speed_ext"]), 1e-9) for r in rows if len(r["speed"])])),
                        r_with_solver=float(np.corrcoef(mm, ms)[0, 1]), mean_speed=float(np.mean(mm)),
                        ms_per_pair=float(np.nanmean([r["ms_per_pair"] for r in rows])))
    print(f"  {method:14s} surge {real[method]['surge']:.2f}  coherence {real[method]['coh']:+.3f}  int/ext {real[method]['int_ext']:.2f}  "
          f"r with solver (movie means) {real[method]['r_with_solver']:.3f}  mean speed {real[method]['mean_speed']:.2f} um/min  "
          f"{real[method]['ms_per_pair']:.0f} ms/pair", flush=True)
print(f"  solver         surge {real['solver']['surge']:.2f}  coherence {real['solver']['coh']:+.3f}  mean speed {real['solver']['mean_speed']:.2f} um/min  "
      f"{synth['amp300']['solver']['ms_per_pair']:.0f} ms/pair (GPU, batch)", flush=True)

# ===================================================================================== C. encoder cost + figure (step_f12g_flow_fig.py:
# one tubelet = 256 patch tokens through embed + position slot 0 + the 6 encoder blocks)
figm = load_mod("f12gfig", "step_f12g_flow_fig.py")
try:
    enc_ms = figm.encoder_ms_per_tubelet()
except Exception as e:                                                  # never silent: the figure drops the row and says so
    print(f"  encoder timing FAILED: {e!r}", flush=True)
    enc_ms = float("nan")
figm.make(synth, real, enc_ms, n_movies=int(len(solv)), out_png=os.path.join(PAPER, "fig_flow_baselines.png"))
json.dump(dict(synthetic=synth, real=real, stride=a.stride, n_movies=int(len(solv)), encoder_ms_per_tubelet=enc_ms),
          open(os.path.join(OUTD, "flow_baselines.json"), "w"), indent=1, default=float)
print(f"[flow] wrote {OUTD}/flow_baselines.json and {PAPER}/fig_flow_baselines.png ({time.time()-t0:.0f}s)", flush=True)
print("F12G-FLOW-DONE", flush=True)
