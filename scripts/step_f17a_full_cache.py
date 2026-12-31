#!/usr/bin/env python
"""step_f17a_full_cache.py -- FULL-CYCLE raw F0 cache of every Nantes embryo for the Tier-1 / Tier-2
operators (pilot A1/A2 of 2026-12-31: developmental-arrest precursors and a biophysical timeline of
human pre-implantation development).

Same decoding / cropping as step_f15a_fine_cache.py, but every raw F0 frame with hours <= H_MAX is kept
(not only <= 48 h) and the crop is wider so that a blastocyst expanding against the zona stays inside.

For each of the 704 embryos (order of work/f12/meta.npz) the raw F0 frames are decoded from
embryo_dataset.tar.gz (single stream, JPEG decode in a process pool), cropped around the embryo
(centre / equivalent radius from the temporal-texture mask of the <= 48 h frames of the x256 cache)
and resampled to 256 x 256 -> flat uint8 memmap work/f17/full_f0.npy with per-embryo offsets.

Outputs (work/f17/): full_f0.npy, full_meta.npz
  offsets (N+1,), hours (N, Lmax) nan-padded, runs (N, Lmax) int32 -1-padded, valid (N, Lmax) bool,
  center256 (N, 2) [cy, cx], r_eq256 (N,), half256 (N,), raw_wh (2,), n_frames (N,), vids (N,)
Run: python -I scripts/step_f17a_full_cache.py [--limit N] [--procs 32]
"""
import argparse
import importlib.util
import io
import json
import os
import re
import sys
import tarfile
import time

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
BASE = os.environ.get("F1D_BASE") or os.path.expanduser("~/data/4d_foundation")
ROOT = os.path.join(BASE, "nantes_embryo")
WORK12 = os.path.join(PROJ, "work", "f12")
OUT = os.path.join(PROJ, "work", "f17")
TAR_F0 = os.path.join(ROOT, "embryo_dataset.tar.gz")
H_MAX = 200.0            # hours; the annotations end at ~738 frames (~150 h at 12-15 min / frame)
L_CAP = 1100             # hard cap on frames per embryo (one index has 100k runs)
OUT_S = 256
MP = None


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fc = load("f15a_fine_cache", os.path.join(PROJ, "scripts", "step_f15a_fine_cache.py"))
otsu, locate_embryo, read_csv_rows = fc.otsu, fc.locate_embryo, fc.read_csv_rows
RUN_RE = fc.RUN_RE


def plan(meta):
    """per embryo: raw RUNs with hours <= H_MAX (first L_CAP of them), their hours, crop geometry"""
    N = len(meta["vids"])
    index = json.load(open(os.path.join(WORK12, "index_F0.json")))
    idx7 = [json.load(open(os.path.join(WORK12, f"index_{p}.json"))) for p in fc.PLANES]
    x256 = np.memmap(os.path.join(WORK12, "x256.npy"), dtype=np.uint8, mode="r", shape=(N, 7, 48, 256, 256))
    h48 = np.asarray(meta["hours"], np.float32)
    plans = []
    for i in range(N):
        v = str(meta["vids"][i])
        te = os.path.join(ROOT, "embryo_dataset_time_elapsed", f"{v}_timeElapsed.csv")
        r0 = index.get(v, [])
        if not os.path.exists(te) or not r0:
            plans.append(dict(vid=v, runs=[], hours=[], cy=128.0, cx=128.0, r_eq=30.0, half=100, ok=False))
            continue
        ft = {int(r[0]): float(r[1]) for r in read_csv_rows(te) if r[0].strip().isdigit() and len(r) >= 2}
        if not ft:
            plans.append(dict(vid=v, runs=[], hours=[], cy=128.0, cx=128.0, r_eq=30.0, half=100, ok=False))
            continue
        base = min(ft)
        first = min((ix[v][0] for ix in idx7 if ix.get(v)), default=base)
        runs = np.asarray(r0, np.int64)[:L_CAP]
        hrs = np.array([ft.get(int(r) + base - first, np.nan) for r in runs], np.float32)
        sel = np.isfinite(hrs) & (hrs >= 0.0) & (hrs <= H_MAX)
        runs_s, hrs_s = runs[sel], hrs[sel]
        fr = x256[i, 3][np.isfinite(h48[i]) & (h48[i] <= 48.0)]
        if len(fr) < 2:
            fr = x256[i, 3][np.isfinite(h48[i])]
        cy, cx, r_eq, ok = locate_embryo(np.asarray(fr))
        half = int(os.environ.get("F17_HALF", 128))                     # full frame (256 x 256 = 269 um): an expanded blastocyst must fit
        plans.append(dict(vid=v, runs=runs_s.tolist(), hours=hrs_s.tolist(), cy=cy, cx=cx, r_eq=r_eq, half=half, ok=ok))
    return plans


_CTX = {}


def _init(path, shape, sel, geo):
    _CTX["x"] = np.memmap(path, dtype=np.uint8, mode="r+", shape=shape)
    _CTX["sel"] = sel
    _CTX["geo"] = geo
    _CTX["valid"] = np.memmap(path + ".valid.npy", dtype=np.uint8, mode="r+", shape=(shape[0],))


def _decode(batch):
    n_ok, bad, raw_wh = 0, [], None
    for vid, run, data in batch:
        j = _CTX["sel"].get((vid, run))
        if j is None:
            continue
        try:
            im = Image.open(io.BytesIO(data)).convert("L")
            W, H = im.size
            raw_wh = (W, H)
            cy, cx, half = _CTX["geo"][vid]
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
            _CTX["valid"][j] = 1
            n_ok += 1
        except Exception as e:
            bad.append(f"{vid} RUN{run}: {e!r}")
    return n_ok, bad, raw_wh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=32)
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
    print(f"[f17-cache] {N} embryos, {int(L.sum()):,} raw F0 frames <= {H_MAX:.0f} h (per embryo {int(L.min())}..{int(L.max())}, "
          f"median {int(np.median(L))}); located ok in {sum(p['ok'] for p in plans)}; r_eq256 median "
          f"{np.median([p['r_eq'] for p in plans]):.1f} px; half median {np.median([p['half'] for p in plans]):.0f} px  ({time.time() - t0:.0f}s)",
          flush=True)

    path = os.path.join(OUT, "full_f0.npy")
    total = int(offsets[-1])
    if not os.path.exists(path) or os.path.getsize(path) != total * OUT_S * OUT_S:
        x = np.memmap(path, dtype=np.uint8, mode="w+", shape=(total, OUT_S, OUT_S))
        x[:] = 0
        x.flush()
        del x
        v = np.memmap(path + ".valid.npy", dtype=np.uint8, mode="w+", shape=(total,))
        v[:] = 0
        v.flush()
        del v
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    raw_wh, n_done, bad_all = None, 0, []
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
                    while len(futures) >= 4 * a.procs:
                        n_ok, bad, wh = futures.pop(0).get()
                        n_done += n_ok
                        bad_all += bad
                        raw_wh = raw_wh or wh
                # drain finished batches (non-blocking) so that a --limit smoke test can stop early
                keep = []
                for f in futures:
                    if f.ready():
                        n_ok, bad, wh = f.get()
                        n_done += n_ok
                        bad_all += bad
                        raw_wh = raw_wh or wh
                    else:
                        keep.append(f)
                futures = keep
                if n_done >= total:
                    print(f"[f17-cache] all {total:,} selected frames decoded, stopping the tar stream", flush=True)
                    break
                if n_done and n_done % 50000 < a.batch and futures:
                    n_ok, bad, wh = futures.pop(0).get()
                    n_done += n_ok
                    bad_all += bad
                    raw_wh = raw_wh or wh
                    print(f"[f17-cache] {n_done:,} frames decoded  {time.time() - t0:.0f}s", flush=True)
        if pend:
            futures.append(pool.apply_async(_decode, (pend,)))
        for f in futures:
            n_ok, bad, wh = f.get()
            n_done += n_ok
            bad_all += bad
            raw_wh = raw_wh or wh
    vflat = np.memmap(path + ".valid.npy", dtype=np.uint8, mode="r", shape=(total,))
    for i in range(N):
        if L[i]:
            valid[i, :L[i]] = vflat[offsets[i]:offsets[i] + L[i]] > 0
    np.savez_compressed(os.path.join(OUT, "full_meta.npz"), offsets=offsets, hours=hours, runs=runs, valid=valid,
                        center256=np.array([[p["cy"], p["cx"]] for p in plans], np.float32),
                        r_eq256=np.array([p["r_eq"] for p in plans], np.float32),
                        half256=np.array([p["half"] for p in plans], np.int32),
                        located_ok=np.array([p["ok"] for p in plans], bool),
                        raw_wh=np.array(raw_wh if raw_wh else (0, 0), np.int32),
                        px256_um=np.array(fc.PX256_NOMINAL, np.float32), out_s=np.array(OUT_S), h_max=np.array(H_MAX),
                        n_frames=L, vids=meta["vids"])
    print(f"[f17-cache] done: {n_done:,} frames decoded, {len(bad_all)} unreadable, raw image {raw_wh}, "
          f"valid {int(valid.sum()):,} of {int(L.sum()):,}  ({time.time() - t0:.0f}s)", flush=True)
    for b in bad_all[:8]:
        print("   ", b)
    print("F17-CACHE-DONE", flush=True)


if __name__ == "__main__":
    main()
