#!/usr/bin/env python
"""step_f16a_pair_cache.py -- the 15-min capture pair behind every x128 tubelet of the Nantes cohort (E1 of the
2026-12-28 expert review: the mechanics twin teaches the neural twin through its own outputs).

Tier 3 (PhysTubeMAE) is pretrained on 48 frames per embryo spaced ~1.5-2 h apart (work/f12/x128.npy).  The Tier-2
mechanics twin (F11 Stokes inversion) needs consecutive captures (~15 min): for every x128 frame k this cache decodes
that frame and its successor capture on the F0 plane (the next available RUN of the embryo, 0 < dt < 1 h) from
embryo_dataset.tar.gz with the crop geometry of step_f15a_fine_cache.py (embryo centre / equivalent radius from the
temporal-texture mask of the x256 cache; half-size ceil(1.65 r_eq + 12) in [70, 128] at 256-res; resampled to 256x256).

Outputs (work/f16/): pair_f0.npy (N, 48, 2, 256, 256) uint8  [embryo, x128 frame, 0 = the frame | 1 = successor];
                     pair_meta.npz: runs / hours / valid (N, 48, 2), center256 (N, 2), r_eq256, half256, raw_wh, vids
Run (CPU partition, 16 procs, ~15 min): python -I scripts/step_f16a_pair_cache.py [--limit N] [--procs 16]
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
OUT = os.environ.get("F16_OUT") or os.path.join(PROJ, "work", "f16")
TAR_F0 = os.path.join(ROOT, "embryo_dataset.tar.gz")
PLANES = ["F-45", "F-30", "F-15", "F0", "F15", "F30", "F45"]
REF = 3                                             # F0 is channel 3 of the 7-plane cache
RUN_RE = re.compile(r"_RUN(\d+)\.jpe?g$", re.IGNORECASE)
T = 48
OUT_S = 256
PX256_NOMINAL = 1.05                                # um / px of the 256-res full field of view (zona ~110 px ~ 115 um)
DT_MAX = 1.0                                        # h: a "pair" is two consecutive captures
_CTX = {}


def otsu(v):
    h, e = np.histogram(v, bins=256)
    p = h.astype(np.float64) / max(h.sum(), 1)
    w0 = np.cumsum(p)
    m = np.cumsum(p * np.arange(256))
    mt = m[-1]
    sb = (mt * w0 - m) ** 2 / np.maximum(w0 * (1 - w0), 1e-12)
    return e[int(np.argmax(sb)) + 1]


def locate_embryo(frames_u8):
    """frames (T,H,W) uint8 F0 frames -> (cy, cx, r_eq, ok) in 256-res px: temporal-texture mask (step_f15a_fine_cache)"""
    x = frames_u8.astype(np.float32)
    if len(x) >= 3:
        x = x - ndi.gaussian_filter(x.mean(0), 0)[None]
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
    if not ok:
        r_eq = float(np.clip(r_eq, 0.06 * W, 0.25 * W))
    return float(cy), float(cx), r_eq, ok


def read_csv_rows(path):
    import csv
    return [r for r in csv.reader(open(path)) if r and r[0].strip()]


def plan_pairs(meta):
    """per embryo: for every x128 frame its raw F0 RUN and the successor capture (the 15-min pair), with hours by the
    step_f12_cache row rule; crop geometry from the x256 cache."""
    N = len(meta["vids"])
    index = {k: json.load(open(os.path.join(WORK12, f"index_{PLANES[k]}.json"))) for k in range(7)}
    x256 = np.memmap(os.path.join(WORK12, "x256.npy"), dtype=np.uint8, mode="r", shape=(N, 7, T, 256, 256))
    runs_x = np.asarray(meta["runs"])[:, REF]
    hours_x = np.asarray(meta["hours"], np.float32)
    plans = []
    for i in range(N):
        v = str(meta["vids"][i])
        p = dict(vid=v, runs0=np.full(T, -1, np.int64), runs1=np.full(T, -1, np.int64),
                 hours0=np.full(T, np.nan, np.float32), hours1=np.full(T, np.nan, np.float32),
                 cy=128.0, cx=128.0, r_eq=30.0, half=100, ok=False)
        fr = x256[i, REF][np.isfinite(hours_x[i])]
        if len(fr) >= 2:
            p["cy"], p["cx"], p["r_eq"], p["ok"] = locate_embryo(np.asarray(fr))
            p["half"] = int(np.clip(np.ceil(1.65 * p["r_eq"] + 12), 70, 128))
        te = os.path.join(ROOT, "embryo_dataset_time_elapsed", f"{v}_timeElapsed.csv")
        r_all = index[REF].get(v, [])
        if not os.path.exists(te) or not r_all:
            plans.append(p)
            continue
        ft = {int(r[0]): float(r[1]) for r in read_csv_rows(te) if r[0].strip().isdigit() and len(r) >= 2}
        if not ft:
            plans.append(p)
            continue
        base = min(ft)
        first = min((index[k][v][0] for k in range(7) if index.get(k, {}).get(v)), default=base)
        pos = {int(r): j for j, r in enumerate(r_all)}
        for k in range(T):
            r = int(runs_x[i, k])
            if r < 0 or r not in pos or pos[r] + 1 >= len(r_all):
                continue
            r1 = int(r_all[pos[r] + 1])
            h0 = ft.get(r + base - first, np.nan)
            h1 = ft.get(r1 + base - first, np.nan)
            if not (np.isfinite(h0) and np.isfinite(h1)) or not (0.0 < h1 - h0 < DT_MAX):
                continue
            p["runs0"][k], p["runs1"][k] = r, r1
            p["hours0"][k], p["hours1"][k] = h0, h1
        plans.append(p)
    return plans


def _init(path, shape, sel, geo):
    _CTX["x"] = np.memmap(path, dtype=np.uint8, mode="r+", shape=shape)
    _CTX["sel"] = sel                       # {(vid, run): [flat indices]}
    _CTX["geo"] = geo                       # vid -> (cy256, cx256, half)
    _CTX["valid"] = np.memmap(path + ".valid.npy", dtype=np.uint8, mode="r+", shape=(shape[0],))


def _decode(batch):
    """batch: list of (vid, run, bytes) -> (n_ok, [bad ...], raw_wh or None)   (step_f15a_fine_cache._decode, list-valued sel)"""
    n_ok, bad, raw_wh = 0, [], None
    for vid, run, data in batch:
        keys = _CTX["sel"].get((vid, run))
        if not keys:
            continue
        try:
            im = Image.open(io.BytesIO(data)).convert("L")
            W, H = im.size
            raw_wh = (W, H)
            cy, cx, half = _CTX["geo"][vid]
            hy, hx = half * H / 256.0, half * W / 256.0                   # 256-res geometry -> raw coords
            y0, y1 = int(round(cy * H / 256.0 - hy)), int(round(cy * H / 256.0 + hy))
            x0, x1 = int(round(cx * W / 256.0 - hx)), int(round(cx * W / 256.0 + hx))
            y0c, x0c = max(0, y0), max(0, x0)
            y1c, x1c = min(H, y1), min(W, x1)
            crop = im.crop((x0c, y0c, x1c, y1c))
            canvas = Image.new("L", (x1 - x0, y1 - y0), int(np.median(np.asarray(im)[::8, ::8])))
            canvas.paste(crop, (x0c - x0, y0c - y0))
            fr = np.asarray(canvas.resize((OUT_S, OUT_S), Image.LANCZOS), dtype=np.uint8)
            for j in keys:
                _CTX["x"][j] = fr
                _CTX["valid"][j] = 1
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
        meta = {k: np.asarray(v)[:a.limit] for k, v in meta.items() if np.asarray(v).ndim}
    N = len(meta["vids"])
    t0 = time.time()
    plans = plan_pairs(meta)
    runs = np.stack([np.stack([p["runs0"], p["runs1"]], 1) for p in plans])            # (N, T, 2)
    hours = np.stack([np.stack([p["hours0"], p["hours1"]], 1) for p in plans])
    valid = runs >= 0
    sel = {}
    for i, p in enumerate(plans):
        for k in range(T):
            for j in range(2):
                if runs[i, k, j] >= 0:
                    sel.setdefault((p["vid"], int(runs[i, k, j])), []).append((i * T + k) * 2 + j)
    geo = {p["vid"]: (p["cy"], p["cx"], p["half"]) for p in plans}
    n_pair = int(valid.all(2).sum())
    print(f"[f16a-cache] {N} embryos, {n_pair:,} frame pairs with a {DT_MAX:g}-h successor (per embryo "
          f"{int(valid.all(2).sum(1).min())}..{int(valid.all(2).sum(1).max())}, median {int(np.median(valid.all(2).sum(1)))}); "
          f"{len(sel):,} distinct raw frames; located ok in {sum(p['ok'] for p in plans)} embryos; "
          f"r_eq256 median {np.median([p['r_eq'] for p in plans]):.1f} px; half median {np.median([p['half'] for p in plans]):.0f} px  "
          f"({time.time() - t0:.0f}s)", flush=True)

    path = os.path.join(OUT, "pair_f0.npy")
    total = N * T * 2
    if not os.path.exists(path) or os.path.getsize(path) != total * OUT_S * OUT_S:
        x = np.memmap(path, dtype=np.uint8, mode="w+", shape=(total, OUT_S, OUT_S))
        x[:] = 0
        x.flush()
        del x
        v = np.memmap(path + ".valid.npy", dtype=np.uint8, mode="w+", shape=(total,))
        v[:] = 0
        v.flush()
        del v
    elif os.path.exists(path + ".valid.npy"):
        # resume: frames already decoded keep their pixels; everything selected is re-read anyway (single stream)
        pass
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
                    while len(futures) >= 4 * a.procs:
                        n_ok, bad, wh = futures.pop(0).get()
                        n_done += n_ok
                        bad_all += bad
                        raw_wh = raw_wh or wh
                if n_done and n_done % 20000 < a.batch and futures:
                    n_ok, bad, wh = futures.pop(0).get()
                    n_done += n_ok
                    bad_all += bad
                    raw_wh = raw_wh or wh
                    print(f"[f16a-cache] {n_done:,} frames decoded  {time.time() - t0:.0f}s", flush=True)
        if pend:
            futures.append(pool.apply_async(_decode, (pend,)))
        for f in futures:
            n_ok, bad, wh = f.get()
            n_done += n_ok
            bad_all += bad
            raw_wh = raw_wh or wh
    vflat = np.memmap(path + ".valid.npy", dtype=np.uint8, mode="r", shape=(total,))
    valid = valid & (vflat.reshape(N, T, 2) > 0)
    np.savez_compressed(os.path.join(OUT, "pair_meta.npz"), runs=runs, hours=hours, valid=valid,
                        center256=np.array([[p["cy"], p["cx"]] for p in plans], np.float32),
                        r_eq256=np.array([p["r_eq"] for p in plans], np.float32),
                        half256=np.array([p["half"] for p in plans], np.int32),
                        located_ok=np.array([p["ok"] for p in plans], bool),
                        raw_wh=np.array(raw_wh if raw_wh else (0, 0), np.int32),
                        px256_um=np.array(PX256_NOMINAL, np.float32), out_s=np.array(OUT_S), dt_max=np.array(DT_MAX),
                        vids=np.asarray(meta["vids"]))
    print(f"[f16a-cache] done: {n_done:,} frames decoded, {len(bad_all)} unreadable, raw image {raw_wh}, "
          f"valid pairs {int(valid.all(2).sum()):,} of {N * T:,}  ({time.time() - t0:.0f}s)", flush=True)
    for b in bad_all[:8]:
        print("   ", b)
    print("F16A-CACHE-DONE", flush=True)


if __name__ == "__main__":
    main()
