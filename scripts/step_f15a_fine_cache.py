#!/usr/bin/env python
"""step_f15a_fine_cache.py -- fine-sampled (raw ~15 min) F0-plane cache of every Nantes embryo for the
Tier-1 (Helfrich-Fourier membrane) and Tier-2 (incompressible Stokes) operators (experiment A of the
expert review: close the three-tier loop on the SAME cohort Tier 3 is pretrained on).

For each of the 704 embryos (same order as work/f12/meta.npz) every raw F0 frame with hours <= 48 h is
decoded from embryo_dataset.tar.gz (single stream, JPEG decode in a process pool), cropped around the
embryo (centre / equivalent radius from the temporal-texture mask of the 48-frame x256 cache) and
resampled to 256 x 256 -> flat uint8 memmap work/f15a/fine_f0.npy with per-embryo offsets.

Only frames <= 48 h are ever decoded (zero future-frame access by construction).

Outputs (work/f15a/): fine_f0.npy, fine_meta.npz
  offsets (N+1,), hours (N, Lmax) nan-padded, runs (N, Lmax) int32 -1-padded, valid (N, Lmax) bool,
  center256 (N, 2) [cy, cx], r_eq256 (N,), half256 (N,) crop half-size at 256-res, raw_wh (2,),
  px256_um nominal um/px at 256 (1.05: zona ~110 px ~ 115 um), n_frames
Run: python -I scripts/step_f15a_fine_cache.py [--limit N] [--procs 16]
"""
import argparse
import io
import json
import os
import re
import sys
import tarfile
import time

import numpy as np
from PIL import Image, ImageFile
from scipy import ndimage as ndi

ImageFile.LOAD_TRUNCATED_IMAGES = True
sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
BASE = os.environ.get("F1D_BASE") or os.path.expanduser("~/data/4d_foundation")
ROOT = os.path.join(BASE, "nantes_embryo")
WORK12 = os.path.join(PROJ, "work", "f12")
OUT = os.path.join(PROJ, "work", "f15a")
TAR_F0 = os.path.join(ROOT, "embryo_dataset.tar.gz")
PLANES = ["F-45", "F-30", "F-15", "F0", "F15", "F30", "F45"]
RUN_RE = re.compile(r"_RUN(\d+)\.jpe?g$", re.IGNORECASE)
H_MAX = 48.0
OUT_S = 256
PX256_NOMINAL = 1.05                       # um / px at 256-res (human zona ~110 px ~ 115 um)
MP = None


def otsu(v):
    h, e = np.histogram(v, bins=256)
    p = h.astype(np.float64) / max(h.sum(), 1)
    w0 = np.cumsum(p)
    m = np.cumsum(p * np.arange(256))
    mt = m[-1]
    sb = (mt * w0 - m) ** 2 / np.maximum(w0 * (1 - w0), 1e-12)
    return e[int(np.argmax(sb)) + 1]


def locate_embryo(frames_u8):
    """frames (T,H,W) uint8 F0 frames <= 48 h -> (cy, cx, r_eq, ok): temporal-texture mask, largest
    component inside the well (within 100 px of the image centre), its centroid and equivalent radius."""
    x = frames_u8.astype(np.float32)
    if len(x) >= 3:
        x = x - ndi.gaussian_filter(x.mean(0), 0)[None]            # remove nothing else; keep it simple
    tv = x.std(0) if len(x) >= 2 else ndi.gaussian_filter(x[0], 3)
    tv = ndi.gaussian_filter(tv, 3.0)
    H, W = tv.shape
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.sqrt((yy - H / 2) ** 2 + (xx - W / 2) ** 2)
    thr = otsu(tv[rr < 0.42 * W])
    m = (tv > thr) & (rr < 0.42 * W)
    lab, n = ndi.label(m)
    if n == 0:
        return float(H / 2), float(W / 2), float(0.12 * W), False
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    comp = lab == k
    if sizes[k - 1] < 40:
        return float(H / 2), float(W / 2), float(0.12 * W), False
    cy, cx = ndi.center_of_mass(comp)
    r_eq = float(np.sqrt(sizes[k - 1] / np.pi))
    ok = bool(0.04 * W <= r_eq <= 0.30 * W)
    if not ok:                                                     # implausible: fall back, keep the centre
        r_eq = float(np.clip(r_eq, 0.06 * W, 0.25 * W))
    return float(cy), float(cx), r_eq, ok


def read_csv_rows(path):
    import csv
    return [r for r in csv.reader(open(path)) if r and r[0].strip()]


def plan(meta):
    """per embryo: sorted raw RUNs with hours <= 48, their hours, crop geometry"""
    N = len(meta["vids"])
    index = {k: json.load(open(os.path.join(WORK12, f"index_{p}.json"))) for k, p in enumerate(PLANES)}
    x256 = np.memmap(os.path.join(WORK12, "x256.npy"), dtype=np.uint8, mode="r", shape=(N, 7, 48, 256, 256))
    h48 = np.asarray(meta["hours"], np.float32)
    plans = []
    for i in range(N):
        v = str(meta["vids"][i])
        te = os.path.join(ROOT, "embryo_dataset_time_elapsed", f"{v}_timeElapsed.csv")
        r0 = index[3].get(v, [])
        if not os.path.exists(te) or not r0:
            plans.append(dict(vid=v, runs=[], hours=[], cy=128.0, cx=128.0, r_eq=30.0, half=100, ok=False))
            continue
        ft = {int(r[0]): float(r[1]) for r in read_csv_rows(te) if r[0].strip().isdigit() and len(r) >= 2}
        if not ft:
            plans.append(dict(vid=v, runs=[], hours=[], cy=128.0, cx=128.0, r_eq=30.0, half=100, ok=False))
            continue
        base = min(ft)
        first = min((index[k][v][0] for k in range(7) if index.get(k, {}).get(v)), default=base)
        runs = np.asarray(r0, np.int64)
        hrs = np.array([ft.get(int(r) + base - first, np.nan) for r in runs], np.float32)
        sel = np.isfinite(hrs) & (hrs >= 0.0) & (hrs <= H_MAX)
        runs_s, hrs_s = runs[sel], hrs[sel]
        # embryo location from the 48-frame cache (F0 frames <= 48 h; else all frames)
        fr = x256[i, 3][np.isfinite(h48[i]) & (h48[i] <= H_MAX)]
        if len(fr) < 2:
            fr = x256[i, 3][np.isfinite(h48[i])]
        cy, cx, r_eq, ok = locate_embryo(np.asarray(fr))
        half = int(np.clip(np.ceil(1.65 * r_eq + 12), 70, 128))
        plans.append(dict(vid=v, runs=runs_s.tolist(), hours=hrs_s.tolist(), cy=cy, cx=cx, r_eq=r_eq, half=half, ok=ok))
    return plans


_CTX = {}


def _init(path, shape, sel, geo):
    _CTX["x"] = np.memmap(path, dtype=np.uint8, mode="r+", shape=shape)
    _CTX["sel"] = sel                       # {(vid, run): flat index}
    _CTX["geo"] = geo                       # vid -> (cy256, cx256, half)
    _CTX["valid"] = np.memmap(path + ".valid.npy", dtype=bool, mode="r+", shape=(shape[0],))


def _decode(batch):
    """batch: list of (vid, run, bytes) -> (n_ok, [bad ...], raw_wh or None)"""
    n_ok, bad, raw_wh = 0, [], None
    for vid, run, data in batch:
        key = (vid, run)
        j = _CTX["sel"].get(key)
        if j is None:
            continue
        try:
            im = Image.open(io.BytesIO(data)).convert("L")
            W, H = im.size
            raw_wh = (W, H)
            cy, cx, half = _CTX["geo"][vid]
            # 256-res geometry -> raw coords (the cache resized W x H -> 256 x 256 independently per axis)
            hy, hx = half * H / 256.0, half * W / 256.0
            y0, y1 = int(round(cy * H / 256.0 - hy)), int(round(cy * H / 256.0 + hy))
            x0, x1 = int(round(cx * W / 256.0 - hx)), int(round(cx * W / 256.0 + hx))
            y0c, x0c = max(0, y0), max(0, x0)
            y1c, x1c = min(H, y1), min(W, x1)
            crop = im.crop((x0c, y0c, x1c, y1c))
            canvas = Image.new("L", (x1 - x0, y1 - y0), int(np.median(np.asarray(im)[::8, ::8])))
            canvas.paste(crop, (x0c - x0, y0c - y0))
            fr = np.asarray(canvas.resize((OUT_S, OUT_S), Image.LANCZOS), dtype=np.uint8)
            _CTX["x"][j] = fr
            _CTX["valid"][j] = True
            n_ok += 1
        except Exception as e:
            bad.append(f"{vid} RUN{run}: {e!r}")
    return n_ok, bad, raw_wh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--batch", type=int, default=48)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    meta = dict(np.load(os.path.join(WORK12, "meta.npz")))
    if a.limit:
        meta = {k: np.asarray(v)[:a.limit] for k, v in meta.items()}
    N = len(meta["vids"])
    t0 = time.time()
    plans = plan(meta)
    L = np.array([len(p["runs"]) for p in plans], np.int64)
    offsets = np.concatenate([[0], np.cumsum(L)]).astype(np.int64)
    Lmax = int(L.max()) if N else 0
    hours = np.full((N, Lmax), np.nan, np.float32)
    runs = np.full((N, Lmax), -1, np.int32)
    valid = np.zeros((N, Lmax), bool)
    sel = {}
    for i, p in enumerate(plans):
        hours[i, :len(p["hours"])] = p["hours"]
        runs[i, :len(p["runs"])] = p["runs"]
        for k, r in enumerate(p["runs"]):
            sel[(p["vid"], int(r))] = int(offsets[i] + k)
    geo = {p["vid"]: (p["cy"], p["cx"], p["half"]) for p in plans}
    print(f"[f15a-cache] {N} embryos, {int(L.sum()):,} raw F0 frames <= {H_MAX:.0f} h "
          f"(per embryo {int(L.min())}..{int(L.max())}, median {int(np.median(L))}); located ok in "
          f"{sum(p['ok'] for p in plans)} embryos; r_eq256 median {np.median([p['r_eq'] for p in plans]):.1f} px; "
          f"half median {np.median([p['half'] for p in plans]):.0f} px  ({time.time() - t0:.0f}s)", flush=True)

    path = os.path.join(OUT, "fine_f0.npy")
    total = int(offsets[-1])
    if not os.path.exists(path) or os.path.getsize(path) != total * OUT_S * OUT_S:
        x = np.memmap(path, dtype=np.uint8, mode="w+", shape=(total, OUT_S, OUT_S))
        x[:] = 0
        x.flush()
        del x
        vp = path + ".valid.npy"
        v = np.memmap(vp, dtype=np.uint8, mode="w+", shape=(total,))
        v[:] = 0
        v.flush()
        del v
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    raw_wh = None
    n_done, bad_all = 0, []
    with ctx.Pool(a.procs, initializer=_init, initargs=(path, (total, OUT_S, OUT_S), sel, geo)) as pool:
        pend, futures = [], []
        with tarfile.open(TAR_F0, "r|gz") as tf:
            for m in tf:
                if not m.isfile() or not m.name.lower().endswith((".jpeg", ".jpg")):
                    continue
                mm = RUN_RE.search(m.name)
                if not mm or (m.name.split("/")[-2], int(mm.group(1))) not in sel:
                    continue
                pend.append((m.name.split("/")[-2], int(mm.group(1)), tf.extractfile(m).read()))
                if len(pend) >= a.batch:
                    futures.append(pool.apply_async(_decode, (pend,)))
                    pend = []
                    while len(futures) >= 4 * a.procs:             # bounded queue
                        n_ok, bad, wh = futures.pop(0).get()
                        n_done += n_ok
                        bad_all += bad
                        raw_wh = raw_wh or wh
                if n_done and n_done % 20000 < a.batch and futures:
                    n_ok, bad, wh = futures.pop(0).get()
                    n_done += n_ok
                    bad_all += bad
                    raw_wh = raw_wh or wh
                    print(f"[f15a-cache] {n_done:,} frames decoded  {time.time() - t0:.0f}s", flush=True)
        if pend:
            futures.append(pool.apply_async(_decode, (pend,)))
        for f in futures:
            n_ok, bad, wh = f.get()
            n_done += n_ok
            bad_all += bad
            raw_wh = raw_wh or wh
    # valid flags back to (N, Lmax)
    vflat = np.memmap(path + ".valid.npy", dtype=np.uint8, mode="r", shape=(total,))
    for i in range(N):
        if L[i]:
            valid[i, :L[i]] = vflat[offsets[i]:offsets[i] + L[i]] > 0
    np.savez_compressed(os.path.join(OUT, "fine_meta.npz"), offsets=offsets, hours=hours, runs=runs, valid=valid,
                        center256=np.array([[p["cy"], p["cx"]] for p in plans], np.float32),
                        r_eq256=np.array([p["r_eq"] for p in plans], np.float32),
                        half256=np.array([p["half"] for p in plans], np.int32),
                        located_ok=np.array([p["ok"] for p in plans], bool),
                        raw_wh=np.array(raw_wh if raw_wh else (0, 0), np.int32),
                        px256_um=np.array(PX256_NOMINAL, np.float32), out_s=np.array(OUT_S), h_max=np.array(H_MAX),
                        vids=meta["vids"])
    print(f"[f15a-cache] done: {n_done:,} frames decoded, {len(bad_all)} unreadable, raw image {raw_wh}, "
          f"valid {int(valid.sum()):,} of {int(L.sum()):,}  ({time.time() - t0:.0f}s)", flush=True)
    for b in bad_all[:8]:
        print("   ", b)
    print("F15A-CACHE-DONE", flush=True)


if __name__ == "__main__":
    main()
