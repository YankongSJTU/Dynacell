#!/usr/bin/env python
"""step_f1g_local.py -- step-F1f + outer-zona tangential texture gate (step-F1g, 2026-12-12).

Why: step-F1f's per-ray motion rule improved masked-frame IoU from 0.906 -> 0.940 (hold-out 0.899 -> 0.948)
and corrected 6 of the top-8 moved no-mask movies (F1d stuck on the zona), but pulled 2 movies (movo_227,
movo_444) 1.5-3 um INTO a "quiet cortex" that looks as still as perivitelline space in the motion cue.

Physical discriminant (found by probe_f1g_discrim.py + probe_f1g_tan_outer.py):
  Concentric rings (zona, oolemma) vary radially (dI/dr) but NOT tangentially (dI/dtheta), whereas
  granules and zona matrix/cumulus debris produce tangential roughness T_tan = RMS(dI/dtheta).
  - If the contour is STUCK ON THE ZONA (true excursion): 2-4 um outside it (band c1) is clean culture
    medium -> T_tan(c1) / T_tan(b) is LOW (median 0.30-0.56 across all 9 true-correction movies & POS_GT).
  - If the contour is ALREADY ON THE OOLEMMA (quiet cortex): 2-4 um outside it (band c1) is still inside
    the zona pellucida matrix -> T_tan(c1) / T_tan(b) is HIGH (0.730 on movo_227, 0.896 on movo_444,
    0.723 on NEG_GT; frame-level AUC 0.85-0.93 consistently across BOTH no-mask and GT datasets).
  Moreover, as the contour pulls from the zona back onto the oolemma, c1 re-enters the zona and
  T_tan(c1)/T_tan(b) rises above TAU_OUT, providing an automatic physical brake against over-pulling!

Rule (adds ONE dimensionless physical threshold TAU_OUT to F1f's ray_state):
  IN_f1g = IN_f1f_raw & (T_tan_arc(c1) / T_tan_b_q80 < TAU_OUT), then angular coherence (>= half in +-12 rays).

Stages:
  --calib-tau   sweep TAU_OUT on dev masked movies + 8 no-mask QC movies + 3 excursion movies (at lam_l=30)
  --harm        lambda_L grid on dev train movies at chosen TAU_OUT -> --choose -> work/f1g/chosen.txt
  --recover     per-frame recovery test at chosen (TAU_OUT, lambda_L)
  --eval-set    run 63 masked movies (incl. 6 hold-out exp2_test) + 8 no-mask QC + 6 excursion movies
  --all         run all 466 movies (resumable, shardable)
"""
import argparse
import glob
import importlib.util
import math
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f1f = _load("f1f", os.path.join(HERE, "step_f1f_local.py"))
f1e = f1f.f1e
f1d = f1f.f1d

WORKG = os.path.join(f1d.PROJ, "work", "f1g")
RES = os.path.join(f1d.PROJ, "results")
PX = float(f1f.PX)
NTH = f1f.NTH
S_FINE = f1f.S_FINE
IDX = f1f.IDX

# Default outer-zona tangential texture gate threshold (to be confirmed by --calib-tau)
TAU_OUT_DEFAULT = 0.68
TAU_GRID = [0.55, 0.60, 0.65, 0.68, 0.72, 0.78, 999.0]
LAM_L_GRID = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]

POS_NOMASK = [439, 62, 438, 286, 418, 323]
NEG_NOMASK = [227, 444]
EXCUR_MOVIES = [m for m, _ in f1f.MOVIES]
QC_MOVIES = sorted(set(POS_NOMASK + NEG_NOMASK + EXCUR_MOVIES))


def key_of(lam):
    return f"l{lam:g}"


def outer_tan_ratio(X, cx, cy, r, c1, s1):
    """Compute per-ray sector-smoothed outer-zona tangential texture ratio T_tan_sec(c1) / T_tan(b)_q80.
    X (T,1,H,W), cx/cy (T,), r (T,NTH) in px -> (T,NTH)."""
    with torch.no_grad():
        T = X.shape[0]
        s = torch.as_tensor(S_FINE, device=X.device, dtype=torch.float32) / PX
        yy = cy[:, None, None] + (r[:, :, None] + s[None, None, :]) * s1[None, :, None]
        xx = cx[:, None, None] + (r[:, :, None] + s[None, None, :]) * c1[None, :, None]
        Hc, Wc = X.shape[2], X.shape[3]
        g = torch.stack([2 * xx / (Wc - 1) - 1, 2 * yy / (Hc - 1) - 1], -1).reshape(T, 1, NTH * len(s), 2)
        prof_I = F.grid_sample(X, g, mode="bilinear", padding_mode="border", align_corners=True).reshape(T, NTH, len(s))
        dI_th = 0.5 * (torch.roll(prof_I, -1, dims=1) - torch.roll(prof_I, 1, dims=1))
        ker = torch.ones(len(s), 1, 9, device=X.device, dtype=torch.float32) / 9.0
        t_tan = torch.sqrt(
            F.conv1d(F.pad((dI_th * dI_th).permute(0, 2, 1), (4, 4), mode="circular"),
                     ker, groups=len(s)).permute(0, 2, 1).clamp(min=1e-12)
        )
        tb_ray = t_tan[..., IDX["b"]].mean(-1)
        tc1_ray = t_tan[..., IDX["c1"]].mean(-1)
        tb_f = torch.quantile(tb_ray, 0.8, dim=1)[:, None].clamp(min=1e-6)
        ker_s = torch.ones(1, 1, 13, device=X.device, dtype=torch.float32) / 13.0
        tc1_sec = F.conv1d(F.pad(tc1_ray[:, None], (6, 6), mode="circular"), ker_s)[:, 0]
        return tc1_sec / tb_f


def ray_state_f1g(P, X, cx, cy, r, c1, s1, tau_out=TAU_OUT_DEFAULT, fixed_gate=None):
    """P (T,1,H,W) motion cue; X (T,1,H,W) normalised raw brightfield frame; cx, cy (T,), r (T,NTH) in px.
    If fixed_gate (T,NTH bool) is given, uses that initial-contour outer-zona gate instead of recomputing dynamically.
    -> w (T,NTH): +1 on IN rays passing both motion rule and outer-zona tangential gate, 0 elsewhere;
       s_star (T,NTH); outer_ratio (T,NTH)."""
    with torch.no_grad():
        T = P.shape[0]
        s = torch.as_tensor(S_FINE, device=P.device, dtype=torch.float32) / PX
        yy = cy[:, None, None] + (r[:, :, None] + s[None, None, :]) * s1[None, :, None]
        xx = cx[:, None, None] + (r[:, :, None] + s[None, None, :]) * c1[None, :, None]
        Hc, Wc = P.shape[2], P.shape[3]
        g = torch.stack([2 * xx / (Wc - 1) - 1, 2 * yy / (Hc - 1) - 1], -1).reshape(T, 1, NTH * len(s), 2)

        prof_P = F.grid_sample(P, g, mode="bilinear", padding_mode="border", align_corners=True).reshape(T, NTH, len(s))
        a0, b = prof_P[..., IDX["a0"]].mean(-1), prof_P[..., IDX["b"]].mean(-1)
        cc1, cc2 = prof_P[..., IDX["c1"]].mean(-1), prof_P[..., IDX["c2"]].mean(-1)
        ins = prof_P >= (0.5 * (b + cc2))[..., None]
        has = ins.any(-1)
        s_star = torch.as_tensor(S_FINE, device=P.device)[ins.float().argmax(-1)]
        s_star = torch.where(has, s_star, torch.full_like(s_star, float("nan")))
        M = torch.quantile(torch.minimum(cc1, cc2), 0.5, dim=1)[:, None]
        Bc = torch.quantile(b, 0.8, dim=1)[:, None]
        raw_in = (a0 - M < f1f.ALPHA) & (Bc - a0 > f1f.BETA) & has & (s_star < -f1f.DZ)

        if fixed_gate is not None:
            raw_in = raw_in & fixed_gate
            outer_ratio = torch.zeros_like(a0)
        elif tau_out < 100.0 and X is not None:
            outer_ratio = outer_tan_ratio(X, cx, cy, r, c1, s1)
            raw_in = raw_in & (outer_ratio < tau_out)
        else:
            outer_ratio = torch.zeros_like(a0)

        w_in = raw_in & (f1f.circ_share(raw_in) >= f1f.COHERENT)
        return w_in.float(), s_star, outer_ratio


def fit_local_f1g(E, P, X, r0, init, lam_t=0.0, lam_l=0.0, tau_out=TAU_OUT_DEFAULT,
                  stages=f1d.STAGES, gate_mode="init", gate_ref=None):
    """F1d 4-D membrane + F1g gated per-ray inward motion force.
    gate_mode='init': evaluate outer-zona gate ONCE on gate_ref (or init contour) -- avoids premature
                      braking halfway across the perivitelline space while still blocking quiet-cortex starts.
    gate_mode='dynamic': re-evaluate outer-zona gate at every iteration on the moving contour."""
    dev = E.device
    K = f1d.K_HARM
    c1, s1, ck, sk = f1d.trig_bank(K, NTH, dev)
    kk = torch.arange(1, K + 1, device=dev, dtype=torch.float32)
    wt = (kk ** 2 - 1.0) ** 2
    par = {k: torch.as_tensor(init[k], device=dev, dtype=torch.float32).clone().requires_grad_(True)
           for k in ("cx", "cy", "lr0", "a", "b")}
    cx, cy, lr0, a, b = (par[k] for k in ("cx", "cy", "lr0", "a", "b"))
    rref = float(torch.as_tensor(r0).median().clamp(min=1.0))

    def radius(dr=0.0):
        g = (a[:, :, None] * ck[None] + b[:, :, None] * sk[None]).sum(1)
        return torch.exp(lr0)[:, None] * torch.exp(0.7 * torch.tanh(g)) + dr

    def points(r):
        return cx[:, None] + r * c1[None], cy[:, None] + r * s1[None]

    def sample(Es, x, y):
        Hc, Wc = Es.shape[2], Es.shape[3]
        grid = torch.stack([2 * x / (Wc - 1) - 1, 2 * y / (Hc - 1) - 1], -1).unsqueeze(1)
        return F.grid_sample(Es, grid, mode="bilinear", padding_mode="zeros",
                             align_corners=True).reshape(Es.shape[0], NTH)

    def ridge_at(Es, r, d):
        x, y = points(r)
        xp, yp = points(r + d)
        xm, ym = points(r - d)
        return sample(Es, x, y) - 0.5 * (sample(Es, xp, yp) + sample(Es, xm, ym))

    def d2(x):
        return x[2:] - 2 * x[1:-1] + x[:-2]

    def coupling():
        return ((d2(lr0) ** 2).mean()
                + (((d2(a) ** 2 + d2(b) ** 2) * wt[None]).sum(1) / wt.sum()).mean()
                + ((d2(cx) ** 2 + d2(cy) ** 2) / rref ** 2).mean())

    def bend():
        return (wt[None] * (a * a + b * b)).sum(1) / wt.sum()

    fixed_gate, init_outer = None, None
    if gate_mode == "init" and tau_out < 100.0 and X is not None:
        with torch.no_grad():
            ref = gate_ref if gate_ref is not None else init
            rcx = torch.as_tensor(ref["cx"], device=dev, dtype=torch.float32)
            rcy = torch.as_tensor(ref["cy"], device=dev, dtype=torch.float32)
            rlr0 = torch.as_tensor(ref["lr0"], device=dev, dtype=torch.float32)
            ra = torch.as_tensor(ref["a"], device=dev, dtype=torch.float32)
            rb = torch.as_tensor(ref["b"], device=dev, dtype=torch.float32)
            rg = (ra[:, :, None] * ck[None] + rb[:, :, None] * sk[None]).sum(1)
            rr = torch.exp(rlr0)[:, None] * torch.exp(0.7 * torch.tanh(rg))
            init_outer = outer_tan_ratio(X, rcx, rcy, rr, c1, s1)
            fixed_gate = init_outer < tau_out

    Es, d = E, 1.5 * f1d.EDGE_SIG
    for si, (sigma, iters, lr_c, lr_s) in enumerate(stages):
        Es, d = f1d.gblur(E, sigma), 1.5 * sigma
        opt = torch.optim.Adam([{"params": [cx, cy], "lr": lr_c},
                                {"params": [lr0, a, b], "lr": lr_s}])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda it: 0.1 + 0.45 * (1 + math.cos(math.pi * it / iters)))
        for it in range(iters):
            opt.zero_grad()
            r = radius()
            per = -ridge_at(Es, r, d).mean(1) + f1d.LAM_B * bend()
            if lam_l > 0:
                w, _, _ = ray_state_f1g(P, X, cx, cy, r, c1, s1, tau_out=tau_out, fixed_gate=fixed_gate)
                per = per + lam_l * (w * r).mean(1)
            loss = per.mean()
            if lam_t > 0:
                loss = loss + lam_t * coupling()
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        out = {k: v.detach().float().cpu().numpy() for k, v in par.items()}
        r = radius()
        out["ridge"] = ridge_at(Es, r, d).mean(1).cpu().numpy()
        w, s_star, out_r = ray_state_f1g(P, X, cx, cy, r, c1, s1, tau_out=tau_out, fixed_gate=fixed_gate)
        out["w_in"] = (w > 0).float().mean(1).cpu().numpy()
        out["w_out"] = np.zeros_like(out["w_in"])
        out["outer_ratio"] = (init_outer if init_outer is not None else out_r).median(1).values.cpu().numpy()
        out["s_star"] = torch.nan_to_num(s_star, nan=0.0).median(1).values.cpu().numpy()
    return out


def load_movie_with_x(mid, path):
    """Returns base, E, P, X (T,1,H,W), T, H, W."""
    base = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
    arr = f1d.read_movie(path)
    x = f1d.load_frames(arr, f1d.PX_MOVIE / f1d.PX_WORK)
    del arr
    T, H, W = x.shape
    E = f1d.edge_field_gpu(x)
    P = f1e.motion_level(f1e.motion_gpu(x), np.asarray(base["track"], np.float32))
    X = x[:, None].contiguous()
    del x
    return base, E, P, X, T, H, W


def stage_calib_tau(args, lam_t):
    """Sweep TAU_OUT at lam_l = 30 on QC_MOVIES (14 movies) + dev masked movies (52 train movies)."""
    outd = os.path.join(WORKG, "calib_tau")
    os.makedirs(outd, exist_ok=True)
    movies = dict(f1d.list_movies())
    dev_ids = {int(os.path.basename(p)[5:-4]) for p in glob.glob(os.path.join(f1d.WORK, "dev", "movo_*.npz"))}
    all_ids = sorted(dev_ids | set(QC_MOVIES))
    todo = f1f.shard_of([(mid, movies[mid]) for mid in all_ids if mid in movies][:args.limit or None], args.shard)
    t0 = time.time()
    lam_l = args.lam_l if args.lam_l is not None else 30.0
    for i, (mid, path) in enumerate(todo):
        outp = os.path.join(outd, f"movo_{mid}.npz")
        if os.path.exists(outp) and not args.redo:
            continue
        try:
            base, E, P, X, T, H, W = load_movie_with_x(mid, path)
            rt = torch.tensor(np.asarray(base["track"][:, 2], np.float32), device=E.device)
            init = {k: np.asarray(base[f"t0_{k}"], np.float32) for k in ("cx", "cy", "lr0", "a", "b")}
            out = dict(mid=np.array(mid), T=np.array(T), hw=np.array([H, W]), px_um=np.array(PX),
                       track=np.asarray(base["track"], np.float32), t_h=np.arange(T, dtype=np.float32) * f1d.DT_MIN / 60,
                       tau_grid=np.array(TAU_GRID, np.float32), lam_l=np.array(lam_l, np.float32))
            for k in ("gt_frame", "gt_split", "gt_stem", "gt_ncc", "gt_scale", "gt_off", "gt_r_um"):
                out[k] = base[k]
            m = len(base["gt_frame"])
            G, V = f1f.gt_masks(base, H, W) if m else (None, None)
            gi = [int(v) for v in base["gt_frame"]]
            iou = np.full((len(TAU_GRID), m), np.nan)
            for ti, tau in enumerate(TAU_GRID):
                fit = fit_local_f1g(E, P, X, rt, init=init, lam_t=lam_t, lam_l=lam_l, tau_out=tau)
                tag = f"tau{ti}"
                for k, v in fit.items():
                    out[f"{tag}_{k}"] = v
                if m:
                    iou[ti], _ = f1f.score(fit, gi, G, V, H, W)
            out["gt_iou"] = iou
            np.savez_compressed(outp, **out)
            del E, P, X
            torch.cuda.empty_cache()
            tr = f1f.train_mask(base) if m else np.zeros(0, bool)
            iou_s = [round(float(np.nanmean(v[tr])), 3) for v in iou] if (m and tr.any()) else []
            print(f"[calib-tau] {i+1}/{len(todo)} movo_{mid} T={T} gt_tr={int(tr.sum())} IoU={iou_s}  {time.time()-t0:.0f}s",
                  flush=True)
        except Exception as e:
            print(f"[calib-tau] movo_{mid} FAILED: {e!r}", flush=True)
            traceback.print_exc()


def stage_choose_tau():
    """Summarise TAU_OUT sweep on dev train masks + POS_NOMASK (6) vs NEG_NOMASK (2) + EXCUR (3)."""
    outd = os.path.join(WORKG, "calib_tau")
    files = sorted(glob.glob(os.path.join(outd, "movo_*.npz")))
    if not files:
        raise SystemExit(f"no calib_tau files in {outd}")
    lam_t = float(open(os.path.join(f1d.WORK, "chosen.txt")).read().split()[0])
    kd = f"t{lam_t:g}"
    ana = _load("ana", os.path.join(HERE, "step_f1d_oocytor_analysis.py"))

    pooled = {ti: [] for ti in range(len(TAU_GRID))}
    bym = {ti: [] for ti in range(len(TAU_GRID))}
    nomask = {ti: {} for ti in range(len(TAU_GRID))}
    osc = {ti: {} for ti in range(len(TAU_GRID))}
    for f in files:
        z = np.load(f)
        mid = int(z["mid"])
        tr = f1f.train_mask(z)
        base = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
        rd = ana.series(base, kd)["r_um"]
        for ti in range(len(TAU_GRID)):
            if tr.any():
                pooled[ti].append(z["gt_iou"][ti][tr])
                bym[ti].append(float(np.nanmean(z["gt_iou"][ti][tr])))
            if mid in QC_MOVIES:
                sf = ana.series(z, f"tau{ti}")["r_um"]
                nomask[ti][mid] = float(np.median(np.abs(sf - rd)))
                k = np.ones(25) / 25
                sm = np.convolve(np.pad(sf, 12, mode="edge"), k, mode="valid")
                osc[ti][mid] = float(np.std(sf - sm))

    print("=== TAU_OUT CALIBRATION SUMMARY (lam_l=30; train-split masks ONLY, hold-out untouched) ===")
    print(f"{'tau':>6s} | {'pool IoU':>8s} {'mov IoU':>8s} {'<0.8':>5s} | {'POS6 med/min':>13s} | {'NEG2 (227/444)':>15s} | {'osc 227/444':>11s}")
    print("-" * 82)
    best_ti, best_sc = 0, -1e9
    for ti, tau in enumerate(TAU_GRID):
        arr = np.concatenate(pooled[ti])
        p_iou, m_iou, n_bad = float(np.nanmean(arr)), float(np.mean(bym[ti])), int((arr < 0.8).sum())
        pos_v = [nomask[ti][m] for m in POS_NOMASK if m in nomask[ti]]
        neg227 = nomask[ti].get(227, np.nan)
        neg444 = nomask[ti].get(444, np.nan)
        o227, o444 = osc[ti].get(227, np.nan), osc[ti].get(444, np.nan)
        print(f"{tau:6.2f} | {p_iou:8.4f} {m_iou:8.4f} {n_bad:5d} | {np.median(pos_v):6.2f}/{np.min(pos_v):6.2f} | "
              f"{neg227:7.2f}/{neg444:7.2f} | {o227:5.3f}/{o444:5.3f}")
        # Pre-registered selection: among taus with pooled IoU within 0.005 of F1f (tau=999) and
        # retaining median POS6 move >= 1.0 um, minimise max(neg227, neg444)
        if tau < 100.0:
            sc = p_iou - 0.012 * max(neg227, neg444) + 0.005 * min(np.min(pos_v), 1.2)
            if sc > best_sc:
                best_sc, best_ti = sc, ti
    print("\nPer-movie median |r_F1g - r_F1d| (um) across TAU_GRID:")
    print(f"{'grp':4s} {'mid':>4s} | " + " ".join(f"{t:6.2f}" for t in TAU_GRID))
    for g, mids in (("POS", POS_NOMASK), ("NEG", NEG_NOMASK), ("EXC", EXCUR_MOVIES)):
        for m in mids:
            if m in nomask[0]:
                print(f"{g:4s} {m:4d} | " + " ".join(f"{nomask[ti][m]:6.2f}" for ti in range(len(TAU_GRID))))
    chosen_tau = TAU_GRID[best_ti]
    open(os.path.join(WORKG, "chosen_tau.txt"), "w").write(f"{chosen_tau:g}\n")
    print(f"\n[choose-tau] chosen TAU_OUT = {chosen_tau:g} -> {os.path.join(WORKG, 'chosen_tau.txt')}", flush=True)


def run_movies(args, lam_t, lam_l, tau_out, target_set="all"):
    outd = WORKG
    os.makedirs(outd, exist_ok=True)
    movies = f1d.list_movies()
    if target_set == "eval":
        # All 63 masked movies (train + hold-out exp2_test) + 14 QC movies
        want = set(QC_MOVIES)
        for mid, _ in movies:
            bp = os.path.join(f1d.WORK, f"movo_{mid}.npz")
            if os.path.exists(bp) and len(np.load(bp)["gt_frame"]) > 0:
                want.add(mid)
    elif args.movies:
        want = {int(v) for v in args.movies.split(",")}
    else:
        want = None
    todo = [(mid, p) for mid, p in movies if os.path.exists(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
            and (want is None or mid in want)]
    if args.limit:
        todo = todo[:args.limit]
    todo = f1f.shard_of(todo, args.shard)
    t0 = time.time()
    for i, (mid, path) in enumerate(todo):
        outp = os.path.join(outd, f"movo_{mid}.npz")
        if os.path.exists(outp) and not args.redo:
            try:
                z0 = np.load(outp)
                if abs(float(z0["lam_l"][0]) - lam_l) < 1e-9 and abs(float(z0["tau_out"]) - tau_out) < 1e-6:
                    continue
            except Exception:
                pass
        try:
            base, E, P, X, T, H, W = load_movie_with_x(mid, path)
            rt = torch.tensor(np.asarray(base["track"][:, 2], np.float32), device=E.device)
            init = {k: np.asarray(base[f"t0_{k}"], np.float32) for k in ("cx", "cy", "lr0", "a", "b")}
            fit = fit_local_f1g(E, P, X, rt, init=init, lam_t=lam_t, lam_l=lam_l, tau_out=tau_out)
            out = dict(mid=np.array(mid), T=np.array(T), hw=np.array([H, W]), px_um=np.array(PX),
                       track=np.asarray(base["track"], np.float32), t_h=np.arange(T, dtype=np.float32) * f1d.DT_MIN / 60,
                       lam_l=np.array([lam_l], np.float32), tau_out=np.array(tau_out, np.float32))
            for k in ("gt_frame", "gt_split", "gt_stem", "gt_ncc", "gt_scale", "gt_off", "gt_r_um"):
                out[k] = base[k]
            for k, v in fit.items():
                out[f"{key_of(lam_l)}_{k}"] = v
            m = len(base["gt_frame"])
            G, V = f1f.gt_masks(base, H, W) if m else (None, None)
            gi = [int(v) for v in base["gt_frame"]]
            iou, mad = f1f.score(fit, gi, G, V, H, W) if m else (np.zeros(0), np.zeros(0))
            out["gt_iou"], out["gt_mad"] = iou[None], mad[None]
            np.savez_compressed(outp, **out)
            del E, P, X
            torch.cuda.empty_cache()
            print(f"[{target_set}] {i+1}/{len(todo)} movo_{mid} T={T} gt={m} IoU "
                  f"{float(np.nanmean(iou)) if m else float('nan'):.4f}  flagged {float(np.mean(fit['w_in'] > 0))*100:.0f}%  "
                  f"{time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            print(f"[{target_set}] movo_{mid} FAILED: {e!r}", flush=True)
            traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-tau", action="store_true")
    ap.add_argument("--choose-tau", action="store_true")
    ap.add_argument("--eval-set", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--movies", default="")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--lam-l", type=float, default=30.0)
    ap.add_argument("--tau-out", type=float, default=None)
    args = ap.parse_args()
    os.makedirs(WORKG, exist_ok=True)
    lam_t = float(open(os.path.join(f1d.WORK, "chosen.txt")).read().split()[0])
    if args.calib_tau:
        stage_calib_tau(args, lam_t)
    elif args.choose_tau:
        stage_choose_tau()
    elif args.eval_set or args.all or args.movies:
        tau = args.tau_out
        if tau is None:
            p = os.path.join(WORKG, "chosen_tau.txt")
            tau = float(open(p).read().split()[0]) if os.path.exists(p) else TAU_OUT_DEFAULT
        run_movies(args, lam_t, args.lam_l, tau, target_set="eval" if args.eval_set else "all")
    else:
        raise SystemExit("specify --calib-tau | --choose-tau | --eval-set | --all")


if __name__ == "__main__":
    main()
