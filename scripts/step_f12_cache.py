#!/usr/bin/env python
"""step_f12_cache.py -- a compact tensor cache of the Nantes 7-focal-plane embryo time-lapse for
the third-layer pilot (step-F12: a 4-D masked autoencoder "world model").

For every one of the 704 embryos: 48 frames equally spaced over its recorded span (RUN numbers of
the F0 plane), all 7 focal planes, at 128 and 256 px -> two uint8 memmaps (N, 7, 48, S, S); plus
the time of every frame (hours since ICSI, from <vid>_timeElapsed.csv), the 16 phase annotations
(<vid>_phases.csv: start / end frame -> hours; nan when a phase is not reached) and the grades
(embryo_dataset_grades.csv).  The 7 tarballs are never unpacked: two streaming passes, an index of
their member names and then the decoding of only the selected frames -- one process per tarball.

Outputs (work/f12/): x128.npy, x256.npy (memmaps), valid.npy (N,7,48) bool, meta.npz
Run on a compute node:  python -I scripts/step_f12_cache.py [--T 48] [--planes 0-6] [--procs 7]
      python -I scripts/step_f12_cache.py --meta-only     (the pixels are cached: rebuild only meta.npz; seconds)
"""
import argparse
import csv
import io
import json
import multiprocessing as mp
import os
import re
import sys
import tarfile
import time

import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True                 # some Nantes JPEGs miss their last bytes (first run, 2026-12-11)

sys.stdout.reconfigure(encoding="utf-8")
BASE = os.environ.get("F1D_BASE") or "/data1/TumorGroup/DATA/4d_foundation"
ROOT = os.path.join(BASE, "nantes_embryo")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
WORK = os.environ.get("F12_WORK") or os.path.join(PROJ, "work", "f12")     # F12_WORK: the --work of a smoke test
MP = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")   # fork keeps the globals; spawn (a Windows test) re-reads them
PLANES = ["F-45", "F-30", "F-15", "F0", "F15", "F30", "F45"]        # axial order, bottom -> top (15 um apart)
TAR_OF = {"F0": "embryo_dataset.tar.gz", "F-15": "embryo_dataset_F-15.tar.gz", "F15": "embryo_dataset_F15.tar.gz",
          "F-30": "embryo_dataset_F-30.tar.gz", "F30": "embryo_dataset_F30.tar.gz",
          "F-45": "embryo_dataset_F-45.tar.gz", "F45": "embryo_dataset_F45.tar.gz"}
PHASES = ["tPB2", "tPNa", "tPNf", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9+", "tM", "tSB", "tB", "tEB", "tHB"]
REF = PLANES.index("F0")
RUN_RE = re.compile(r"_RUN(\d+)\.jpe?g$", re.IGNORECASE)
SIZES = (128, 256)


def tar_path(k):
    return os.path.join(ROOT, TAR_OF[PLANES[k]])


# ---------------------------------------------------------------- index -----------------------------------------------
def index_plane(k):
    """{vid: [RUN, ...]} of one tarball, streamed once and cached as json"""
    os.makedirs(WORK, exist_ok=True)
    out = os.path.join(WORK, f"index_{PLANES[k]}.json")
    if os.path.exists(out):
        return out
    t0 = time.time()
    runs = {}
    with tarfile.open(tar_path(k), "r|gz") as tf:
        for m in tf:
            if m.isdir() or not m.name.lower().endswith((".jpeg", ".jpg")):
                continue
            mm = RUN_RE.search(m.name)
            if not mm:
                continue
            vid = m.name.split("/")[-2]
            runs.setdefault(vid, []).append(int(mm.group(1)))
    runs = {v: sorted(s) for v, s in runs.items()}
    json.dump(runs, open(out, "w"))
    print(f"[cache] index {PLANES[k]}: {len(runs)} embryos, {sum(len(s) for s in runs.values())} frames  "
          f"{time.time() - t0:.0f}s", flush=True)
    return out


# ---------------------------------------------------------------- decode ----------------------------------------------
_CTX = {}


def _init(k, sel, shapes, valid_shape):
    _CTX["k"] = k
    _CTX["sel"] = sel                                  # {vid: {run: [t, ...]}}
    _CTX["pos"] = {v: i for i, v in enumerate(sel)}   # vid -> row of the memmaps
    _CTX["x"] = [np.memmap(os.path.join(WORK, f"x{s}.npy"), dtype=np.uint8, mode="r+", shape=sh)
                 for s, sh in zip(SIZES, shapes)]
    _CTX["valid"] = np.memmap(os.path.join(WORK, "valid.npy"), dtype=bool, mode="r+", shape=valid_shape)


def decode_plane(k):
    """stream the tarball of plane k and store the selected frames -> (frames decoded, [unreadable frames])"""
    sel, pos = _CTX["sel"], _CTX["pos"]
    t0, n, bad = time.time(), 0, []
    with tarfile.open(tar_path(k), "r|gz") as tf:
        for m in tf:
            if m.isdir() or not m.name.lower().endswith((".jpeg", ".jpg")):
                continue
            vid = m.name.split("/")[-2]
            d = sel.get(vid)
            if d is None:
                continue
            i = pos[vid]
            mm = RUN_RE.search(m.name)
            if not mm or int(mm.group(1)) not in d:
                continue
            try:
                im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("L")
                small = [np.asarray(im.resize((s, s), Image.BOX), dtype=np.uint8) for s in SIZES]
            except Exception as e:                          # an unreadable frame stays invalid (zeros); the plane goes on
                bad.append(f"{vid} RUN {mm.group(1)}: {e!r}")
                continue
            for t in d[int(mm.group(1))]:
                for x, fr in zip(_CTX["x"], small):
                    x[i, k, t] = fr
                _CTX["valid"][i, k, t] = True
            n += 1
            if n % 2000 == 0:
                for x in _CTX["x"]:
                    x.flush()
                print(f"[cache] {PLANES[k]}: {n} frames  {time.time() - t0:.0f}s", flush=True)
    for x in _CTX["x"]:
        x.flush()
    _CTX["valid"].flush()
    return n, bad


def _worker(k):
    try:
        n, bad = decode_plane(k)
        return k, n, None, bad
    except Exception as e:                              # report, do not hang the pool
        import traceback
        return k, 0, traceback.format_exc(), []


def num(s):
    try:
        return float(s)
    except ValueError:                                   # NA or empty: the phase was not reached
        return float("nan")


def read_csv_rows(path):
    return [r for r in csv.reader(open(path)) if r and r[0].strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=48)
    ap.add_argument("--planes", default="0-6", help="e.g. 0-6 or 3")
    ap.add_argument("--procs", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0, help="smoke tests: only the first N embryos")
    ap.add_argument("--work", default="", help="output directory (default work/f12); smoke tests use another one")
    ap.add_argument("--meta-only", action="store_true", help="the pixels are cached: rebuild only meta.npz (the frames, "
                    "their times and the annotations) from the member indexes and the tables")
    args = ap.parse_args()
    global WORK
    if args.work:
        WORK = os.path.abspath(args.work)
        os.environ["F12_WORK"] = WORK
    os.makedirs(WORK, exist_ok=True)
    a, b = ((int(v) for v in args.planes.split("-")) if "-" in args.planes else (int(args.planes), int(args.planes)))
    planes = list(range(a, b + 1))
    T = args.T

    # ---- which embryos, which frames ------------------------------------------------------
    vids = sorted(f[:-len("_phases.csv")] for f in os.listdir(os.path.join(ROOT, "embryo_dataset_annotations"))
                  if f.endswith("_phases.csv"))[:args.limit or None]
    N = len(vids)
    pos = {v: i for i, v in enumerate(vids)}
    need = sorted(set(planes) | {REF})
    with MP.Pool(min(args.procs, len(need))) as pool:
        list(pool.map(index_plane, need))                             # one stream per tarball, in parallel
    index = {k: json.load(open(os.path.join(WORK, f"index_{PLANES[k]}.json"))) for k in need}
    runs = np.full((N, 7, T), -1, np.int32)
    for i, v in enumerate(vids):
        r0 = index[REF].get(v, [])
        if not r0:
            continue
        tgt = np.linspace(r0[0], r0[-1], T)
        for k in range(7):
            rk = np.asarray(index.get(k, {}).get(v, []), np.int64)
            if not len(rk):
                continue
            j = np.clip(np.searchsorted(rk, tgt), 0, len(rk) - 1)
            jl = np.clip(j - 1, 0, len(rk) - 1)                        # nearest available RUN
            pick = np.where(np.abs(rk[j] - tgt) <= np.abs(rk[jl] - tgt), j, jl)
            runs[i, k] = rk[pick]
    # the time of every frame, and the phases in hours
    hours = np.full((N, T), np.nan, np.float32)
    ph_s = np.full((N, len(PHASES)), np.nan, np.float32)
    ph_e = np.full((N, len(PHASES)), np.nan, np.float32)
    n_t = np.zeros(N, np.int32)
    n_all = np.zeros(N, np.int32)
    t_last = np.full(N, np.nan, np.float32)             # hours: the last row of the time table = the end of the culture record
    # the time table is indexed by frame_index, the position of the capture (1 = the first, 0 in 84 embryos); its
    # first row is the embryo's first capture, the last RUNs of some embryos have no row (57 tables are shorter
    # than the image sequence, most have one row more).  A RUN number is that position: all 7 planes of one
    # capture share it, so row = RUN + first row - first RUN
    for i, v in enumerate(vids):
        te = os.path.join(ROOT, "embryo_dataset_time_elapsed", f"{v}_timeElapsed.csv")
        if os.path.exists(te):
            ft = {int(r[0]): float(r[1]) for r in read_csv_rows(te) if r[0].strip().isdigit() and len(r) >= 2}
            n_t[i] = len(ft)
            n_all[i] = len(index.get(REF, {}).get(v, []))
            base = min(ft)                                # the first row's frame_index: 1 (620 embryos) or 0 (84)
            first = min((index[k][v][0] for k in range(7) if index.get(k, {}).get(v)), default=base)     # first RUN
            hours[i] = [ft.get(int(r) + base - first, np.nan) for r in runs[i, REF]]   # the first row = the first capture
            t_last[i] = max(ft.values())
        ph = read_csv_rows(os.path.join(ROOT, "embryo_dataset_annotations", f"{v}_phases.csv"))
        for r in ph:
            if r[0].strip() in PHASES and len(r) >= 3:
                q = PHASES.index(r[0].strip())
                ph_s[i, q], ph_e[i, q] = num(r[1]), num(r[2])
    ph_sf, ph_ef = ph_s.copy(), ph_e.copy()              # the phases as annotated: frame indices, nan = not reached
    # phases are annotated in frame indices of the time-elapsed table (1 = the first frame): hours.  A phase
    # whose row the (shorter) table does not hold stays nan HERE but is finite in ph_sf: reached, time unknown
    n_lost = 0
    for i, v in enumerate(vids):
        te = os.path.join(ROOT, "embryo_dataset_time_elapsed", f"{v}_timeElapsed.csv")
        if not os.path.exists(te):
            continue
        ft = {int(r[0]): float(r[1]) for r in read_csv_rows(te) if r[0].strip().isdigit() and len(r) >= 2}
        for arr in (ph_s, ph_e):
            for q in range(len(PHASES)):
                if np.isfinite(arr[i, q]):
                    arr[i, q] = ft.get(int(arr[i, q]), np.nan)
                    n_lost += int(not np.isfinite(arr[i, q]))
    print(f"[cache] phase boundaries: {int(np.isfinite(ph_sf).sum()):,} annotated, {n_lost:,} of them outside the "
          f"time table (reached, time unknown)", flush=True)
    TE = np.full(N, "", dtype="U8")
    ICM = np.full(N, "", dtype="U8")
    gp = os.path.join(ROOT, "embryo_dataset_grades.csv")
    if os.path.exists(gp):
        for r in csv.DictReader(open(gp)):
            if r["video_name"] in pos:
                TE[pos[r["video_name"]]], ICM[pos[r["video_name"]]] = str(r.get("TE", "")), str(r.get("ICM", ""))
    print(f"[cache] {N} embryos; F0 frames per embryo {int(np.min([len(index[REF].get(v, [])) for v in vids]))}.."
          f"{int(np.max([len(index[REF].get(v, [])) for v in vids]))}; graded (TE and ICM): "
          f"{int(np.sum([(t not in ('', 'NA')) and (c not in ('', 'NA')) for t, c in zip(TE, ICM)]))}; "
          f"tPB2 annotated {int(np.isfinite(ph_s[:, 0]).sum())}, tB {int(np.isfinite(ph_s[:, PHASES.index('tB')]).sum())}, "
          f"tHB {int(np.isfinite(ph_s[:, PHASES.index('tHB')]).sum())} (in hours: "
          f"{int(np.isfinite(ph_s[np.isfinite(ph_s[:, 0]), 0]).sum())})", flush=True)
    if len(need) == 7:
        d_ = n_t - n_all
        print(f"[cache] time tables: rows - F0 RUNs = +1 in {int(np.sum(d_ == 1))}, 0 in {int(np.sum(d_ == 0))}, < 0 in "
              f"{int(np.sum(d_ < 0))} (shortest by {int(d_.min())}), > 1 in {int(np.sum(d_ > 1))} embryos; hours known for "
              f"{int(np.isfinite(hours).sum()):,} of {hours.size:,} selected frames", flush=True)

    if args.meta_only:
        save_meta(vids, runs, hours, n_t, ph_s, ph_e, TE, ICM, N, T, ph_sf, ph_ef, t_last)
        return

    # ---- the memmaps and the decoding -------------------------------------------------------
    shapes = [(N, 7, T, s, s) for s in SIZES]
    for s, sh in zip(SIZES, shapes):
        p = os.path.join(WORK, f"x{s}.npy")
        if not os.path.exists(p) or os.path.getsize(p) != int(np.prod(sh)):     # a memmap does not see the file size
            x = np.memmap(p, dtype=np.uint8, mode="w+", shape=sh)
            x[:] = 0
            x.flush()
            del x
    vp = os.path.join(WORK, "valid.npy")
    if not os.path.exists(vp):
        x = np.memmap(vp, dtype=bool, mode="w+", shape=(N, 7, T))
        x[:] = False
        x.flush()
        del x
    sel = {k: {vids[i]: {} for i in range(N)} for k in planes}       # {vid: {run: [t, ...]}: two targets can share
    for k in planes:                                                  # one RUN of a plane that has fewer frames
        for i in range(N):
            for t in range(T):
                if runs[i, k, t] >= 0:
                    sel[k][vids[i]].setdefault(int(runs[i, k, t]), []).append(t)
    t0 = time.time()
    with MP.Pool(min(args.procs, len(planes))) as pool:
        pool.map(_task_wrapper, [(k, sel[k], shapes, (N, 7, T)) for k in planes])
    print(f"[cache] decoding done in {time.time() - t0:.0f}s", flush=True)
    save_meta(vids, runs, hours, n_t, ph_s, ph_e, TE, ICM, N, T, ph_sf, ph_ef, t_last)


def save_meta(vids, runs, hours, n_t, ph_s, ph_e, TE, ICM, N, T, ph_sf=None, ph_ef=None, t_last=None):
    """meta.npz: the selected frames, their times, the phases (in hours; and as annotated, in frame indices:
    a phase is REACHED when its frame indices are finite, even if the time table is too short to date it)"""
    np.savez_compressed(os.path.join(WORK, "meta.npz"), vids=np.array(vids), runs=runs, hours=hours, n_time=n_t,
                        phase_names=np.array(PHASES), phase_start_h=ph_s, phase_end_h=ph_e, TE=TE, ICM=ICM,
                        planes=np.array(PLANES), T=np.array(T), phase_start_f=ph_sf, phase_end_f=ph_ef, t_last=t_last)
    vp = os.path.join(WORK, "valid.npy")
    if os.path.exists(vp) and os.path.getsize(vp) == N * 7 * T:
        valid = np.memmap(vp, dtype=bool, mode="r", shape=(N, 7, T))
        print(f"[cache] valid frames: {valid.sum():,} of {valid.size:,} ({valid.mean() * 100:.1f} %);  "
              f"embryos with all 7 planes complete: {int(np.all(valid.all(2), axis=1).sum())}", flush=True)
    print(f"[cache] meta.npz -> {WORK}", flush=True)


def _task_wrapper(arg):
    """pool task: one tarball (globals set in the child are private to it)"""
    k, sel, shapes, vshape = arg
    _init(k, sel, shapes, vshape)
    k, n, err, bad = _worker(k)
    if err:
        print(f"[cache] plane {PLANES[k]} FAILED:\n{err}", flush=True)
    else:
        msg = f"[cache] plane {PLANES[k]}: {n} frames decoded, {len(bad)} unreadable"
        print(msg + ("".join("\n  " + b for b in bad[:8]) + ("\n  ..." if len(bad) > 8 else "") if bad else ""), flush=True)
    return n


if __name__ == "__main__":
    main()
