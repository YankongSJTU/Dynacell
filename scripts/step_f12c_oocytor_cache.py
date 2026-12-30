#!/usr/bin/env python
"""step_f12c_oocytor_cache.py -- Build a compact 48-frame x 128x128 uint8 cache of all 466 Oocytor mouse
oocyte maturation movies for cross-species zero-shot evaluation of the human-embryo 4-D MAE models.

Design (zero per-frame label leakage):
  - Fixed per-movie square crop centred on the movie's median F1g oocyte centre (cx_med, cy_med) with
    side = 3.2 * r_med (matching Nantes embryo occupancy in 128x128; constant across all 48 frames of a
    movie so crop motion cannot leak r(t) or displacement).
  - 48 evenly-spaced frames from 0 .. T-1; aligns F1g r_um(t), t_h(t), and F11 speed(t) + cons_med.
Output: work/f12c/oocytor48.npz (~350 MB, built in ~25 s on 16 CPU cores).
"""
import concurrent.futures
import glob
import os
import sys
import time

import numpy as np
from PIL import Image
import tifffile

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
BASE = os.environ.get("F1D_BASE") or os.path.expanduser("~/data/4d_foundation")
MOV = os.environ.get("F1D_MOV") or os.path.join(BASE, "oocytor_movies")
WORKG = os.path.join(PROJ, "work", "f1g")
WORK11 = os.path.join(PROJ, "work", "f11")
OUTD = os.path.join(PROJ, "work", "f12c")
T_OUT, S_OUT = 48, 128


def process_one(mid):
    tif_p = os.path.join(MOV, f"movo_{mid}.tif")
    fg_p = os.path.join(WORKG, f"movo_{mid}.npz")
    f11_p = os.path.join(WORK11, f"movo_{mid}.npz")
    if not (os.path.exists(tif_p) and os.path.exists(fg_p) and os.path.exists(f11_p)):
        return None
    zg = np.load(fg_p)
    z11 = np.load(f11_p)
    px_g = float(zg["px_um"])
    T_g = int(zg["T"])
    Hg, Wg = int(zg["hw"][0]), int(zg["hw"][1])
    # F1g coordinates are in working-grid pixels (hw); map to raw movie pixel coordinates
    with tifffile.TiffFile(tif_p) as tf:
        n_pages = len(tf.pages)
        idx = np.round(np.linspace(0, min(n_pages, T_g) - 1, T_OUT)).astype(int)
        H0, W0 = tf.pages[0].shape
        sx, sy = W0 / float(Wg), H0 / float(Hg)
        cx_med = float(np.median(zg["l30_cx"])) * sx
        cy_med = float(np.median(zg["l30_cy"])) * sy
        r_med = float(np.median(np.exp(zg["l30_lr0"]))) * 0.5 * (sx + sy)
        half = max(32, int(round(1.6 * r_med)))
        y0, y1 = int(round(cy_med)) - half, int(round(cy_med)) + half
        x0, x1 = int(round(cx_med)) - half, int(round(cx_med)) + half

        clip = np.empty((T_OUT, S_OUT, S_OUT), dtype=np.uint8)
        for j, fi in enumerate(idx):
            fr = tf.pages[int(fi)].asarray()
            if fr.ndim == 3:
                fr = fr[..., 0]
            # Border-padded fixed crop (zero-leakage constant window across time)
            pad_t = max(0, -y0)
            pad_b = max(0, y1 - H0)
            pad_l = max(0, -x0)
            pad_r = max(0, x1 - W0)
            sub = fr[max(0, y0):min(H0, y1), max(0, x0):min(W0, x1)]
            if pad_t or pad_b or pad_l or pad_r:
                sub = np.pad(sub, ((pad_t, pad_b), (pad_l, pad_r)), mode="edge")
            im = Image.fromarray(sub.astype(np.uint8), mode="L").resize((S_OUT, S_OUT), Image.BILINEAR)
            clip[j] = np.asarray(im, dtype=np.uint8)

    t_h = zg["t_h"][idx].astype(np.float32)
    r_um = (np.exp(zg["l30_lr0"][idx]) * px_g).astype(np.float32)
    sp = np.asarray(z11["speed"], np.float32)
    idx_sp = np.clip(idx, 0, len(sp) - 1)
    speed = sp[idx_sp].astype(np.float32)
    cons_med = float(np.nanmedian(z11["cons"])) if len(z11["cons"]) else float("nan")
    return mid, clip, t_h, r_um, speed, cons_med


def main():
    t0 = time.time()
    os.makedirs(OUTD, exist_ok=True)
    mids = sorted(int(os.path.basename(p)[5:-4]) for p in glob.glob(os.path.join(WORKG, "movo_*.npz")))
    procs = int(os.environ.get("OMP_NUM_THREADS", "16"))
    print(f"[ooc-cache] building 48x128x128 cache for {len(mids)} movies using {procs} workers...", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=procs) as ex:
        for res in ex.map(process_one, mids):
            if res is not None:
                results.append(res)
    results.sort(key=lambda r: r[0])
    N = len(results)
    out_mids = np.array([r[0] for r in results], np.int32)
    clips = np.stack([r[1] for r in results], axis=0)                 # (N, 48, 128, 128) uint8
    t_h = np.stack([r[2] for r in results], axis=0)                   # (N, 48)
    r_um = np.stack([r[3] for r in results], axis=0)                  # (N, 48)
    speed = np.stack([r[4] for r in results], axis=0)                 # (N, 48)
    cons_med = np.array([r[5] for r in results], np.float32)          # (N,)

    outp = os.path.join(OUTD, "oocytor48.npz")
    np.savez(outp, mids=out_mids, x=clips, t_h=t_h, r_um=r_um, speed=speed, cons_med=cons_med)
    print(f"[ooc-cache] wrote {outp}: N={N}, x={clips.shape}, det(cons>0.3)={int((cons_med > 0.3).sum())}, "
          f"time={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
