#!/usr/bin/env python
"""step_f11_lag_test.py -- does the measured speed depend on the frame lag?  (is the motion real?)

A displacement that is real grows with the time between the two frames.  Per frame interval:
    steady streaming (correlation time >> lag)   displacement ~ lag     -> the same speed at any lag
    agitation (correlation time < lag)           displacement ~ sqrt(lag) -> speed ~ 1 / sqrt(lag)
    a flow fitted to uncorrelated noise          the same amplitude whatever the lag
so the rms speed inside the oolemma is compared on the SAME frames for the pairs (t, t+1),
(t, t+2), (t, t+4) (3, 6, 12 min), one frame out of 24, with the inversion of step-F11
unchanged (its capture range is a few px per interval, so the ratio saturates at about x2 for a
steady flow -- the test tells real motion from a fitted flow, it does not measure the exponent).
Writes work/f11/lag_<mid>.npz for every movie that has an F1d contour.
Run: CUDA_VISIBLE_DEVICES=<free> python -I scripts/step_f11_lag_test.py [--shard i/n] [--every 24]
"""
import argparse
import glob
import importlib.util
import math
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("f11", os.path.join(HERE, "step_f11_oocytor_flow.py"))
f11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f11)
import torch                                                          # noqa: E402  (after f11: DEV0)

LAGS = (1, 2, 4)


def lag_one(mid, path, lam_key, every):
    z = np.load(os.path.join(f11.F1D, f"movo_{mid}.npz"))
    if f"{lam_key}_cx" not in z.files:
        return None
    sc = float(z["scale"]) if "scale" in z.files else 1.0
    par = {"cx": z[f"{lam_key}_cx"] / sc, "cy": z[f"{lam_key}_cy"] / sc,
           "lr0": z[f"{lam_key}_lr0"] - math.log(sc), "a": z[f"{lam_key}_a"], "b": z[f"{lam_key}_b"]}
    import tifffile
    with tifffile.TiffFile(path) as tf:
        arr = tf.series[0].asarray()
    if arr.ndim == 4:
        arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[:, 0]
    x = f11.to_gpu01(arr)
    del arr
    T, _, H, W = x.shape
    masks = torch.from_numpy(f11.contour_masks(par, H, W)).to(f11.DEV0).float().unsqueeze(1)
    hp = f11.highpass(x)
    del x
    interior = f11.erode(masks, f11.ERODE)
    bn_x, bn_y, band = f11.boundary(masks)
    cy = torch.as_tensor(par["cy"], device=f11.DEV0, dtype=torch.float32)
    cx = torch.as_tensor(par["cx"], device=f11.DEV0, dtype=torch.float32)
    ts = np.arange(0, T - max(LAGS), every)
    idx = torch.as_tensor(ts, device=f11.DEV0)
    out = dict(mid=np.array(mid), T=np.array(T), lags=np.array(LAGS), t_h=ts * f11.DT_MIN / 60.0,
               speed=np.zeros((len(LAGS), len(ts)), np.float32),      # px of displacement per interval
               radial=np.zeros((len(LAGS), len(ts)), np.float32))
    for li, lag in enumerate(LAGS):
        Ux, Uy = f11.invert_flow(hp[idx], hp[idx + lag], interior[idx], bn_x[idx], bn_y[idx], band[idx])
        d = f11.flow_stats(Ux, Uy, interior[idx], cy[idx], cx[idx])
        out["speed"][li] = d["speed"].cpu().numpy()
        out["radial"][li] = d["radial"].cpu().numpy()
        del Ux, Uy
        if f11.DEV0 == "cuda":
            torch.cuda.empty_cache()
    return out


def synth_check():
    """the same inversion on the synthetic movie of step-F11: a persistent flow must give a
    displacement that grows with the lag, a static texture + photon noise must not"""
    for amp in (300.0, 0.0):
        frames, uxt, uyt, disk, cy, cx = f11.synth_movie(amp=amp)
        x = torch.from_numpy(frames).to(f11.DEV0).float().unsqueeze(1)
        hp = f11.highpass(x)
        masks = torch.from_numpy(disk).to(f11.DEV0).float().unsqueeze(1)
        interior = f11.erode(masks, f11.ERODE)
        bn_x, bn_y, band = f11.boundary(masks)
        ts = np.array([2, 6, 10])
        idx = torch.as_tensor(ts, device=f11.DEV0)
        cyt = torch.full((len(ts),), cy, device=f11.DEV0)
        cxt = torch.full((len(ts),), cx, device=f11.DEV0)
        res = []
        for lag in LAGS:
            Ux, Uy = f11.invert_flow(hp[idx], hp[idx + lag], interior[idx], bn_x[idx], bn_y[idx], band[idx])
            d = f11.flow_stats(Ux, Uy, interior[idx], cyt, cxt)
            res.append(float(np.median(d["speed"].cpu().numpy())))
        true = [float(np.median(np.hypot(uxt[t:t + lag].sum(0), uyt[t:t + lag].sum(0))[disk[0]]))
                for t in ts[:1].tolist() for lag in LAGS]
        print(f"[synth] vortex amplitude {amp:g} px^2/frame: displacement per interval at lag "
              + "/".join(str(v) for v in LAGS) + " = " + " / ".join(f"{v:.2f}" for v in res) + " px   (true "
              + " / ".join(f"{v:.2f}" for v in true) + ";  ratios "
              + ", ".join(f"x{res[l] / max(res[0], 1e-9):.2f}" for l in range(1, len(LAGS))) + ")", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--every", type=int, default=24)
    ap.add_argument("--lam", default=None)
    ap.add_argument("--synth", action="store_true", help="synthetic check only (no data needed)")
    args = ap.parse_args()
    if args.synth:
        synth_check()
        return
    lam = args.lam
    if lam is None:
        cp = os.path.join(f11.F1D, "chosen.txt")
        lam = f"t{float(open(cp).read().split()[0]):g}" if os.path.exists(cp) else "t0"
    movies = sorted((int(os.path.basename(p)[5:-4]), p) for p in glob.glob(os.path.join(f11.MOV, "movo_*.tif")))
    sh, n = (int(v) for v in args.shard.split("/"))
    todo = [(mid, p) for i, (mid, p) in enumerate(movies) if i % n == sh
            and os.path.exists(os.path.join(f11.F1D, f"movo_{mid}.npz"))]
    t0 = time.time()
    nd = 0
    for i, (mid, path) in enumerate(todo):
        outp = os.path.join(f11.WORK, f"lag_{mid}.npz")
        if os.path.exists(outp):
            continue
        nd += 1
        try:
            out = lag_one(mid, path, lam, args.every)
            if out is None:
                print(f"[lag] movo_{mid}: no contour key {lam}", flush=True)
                continue
            np.savez_compressed(outp, **out)
            s = out["speed"]
            print(f"[lag] {i + 1}/{len(todo)} movo_{mid}  displacement per interval at lag "
                  + "/".join(str(v) for v in LAGS) + ": " + " / ".join(f"{np.median(v):.2f}" for v in s)
                  + " px  (ratios "
                  + ", ".join(f"x{s[l].sum() / max(s[0].sum(), 1e-9):.2f}" for l in range(1, len(LAGS))) + ")  "
                  + f"({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"[lag] movo_{mid} FAILED: {e!r}", flush=True)
            import traceback
            traceback.print_exc()
    print(f"[lag] shard done: {nd} processed in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
