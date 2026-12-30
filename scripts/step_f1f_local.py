#!/usr/bin/env python
"""step_f1f_local.py -- F1d's 4-D membrane + a LOCAL motion force: on every ray of the contour, is
there cytoplasm just inside it?  (step-F1f, 2026-12-11)

Why: step-F1e judged the contour as a whole (band contrast of its equivalent circle) and could not
tell a contour that is off the membrane from a cell whose cue is weak, nor see the dominant error
of step-F1d -- a contour on the zona while the oocyte is apposed to it on one side and free on the
other.  scripts/probe_f1f_local.py measured the cue ray by ray (2,547 masked frames).  The rule,
fixed from those measurements (tmp/f1f_rules.py, tmp/f1f_project2.py / _project3.py):
    a ray is flagged IN when the cue 0.5-1.5 um inside the contour is as low as this frame's
    medium (a0 - M < ALPHA) while 7-10 um inside it is cytoplasm (B - a0 > BETA), the outermost
    half-level crossing is at least DZ inside the contour, and at least half of the rays within
    +- W_ANG rays are flagged the same way (an excursion is a sector, a stray ray is noise);
    M = the frame's medium level (median over the rays of min(c1, c2)), B = its cytoplasm level
    (80th percentile over the rays of b).  Frame-level references, because static edge lines
    flicker in this cue (29 % of the rays of a correct contour read high 2-4 um outside: the
    zona's inner edge) and the medium between cells is not always still.
Without the angular coherence this flags 2.6 % of the rays but 1 % of the frames (>= 25 % of their
rays) on the MANUAL contour and 87-97 % of the frames of a circle 2.5-3.5 um too large whose centre
is off by the same amount (apposed on one side); with it, moving every flagged ray to its crossing
changes 0.7 % of the manual frames by more than 0.02 IoU and lifts that circle from 0.81 to 0.88.
The force is inward only, constant while a ray is flagged:
    per frame  lambda_L * mean_theta [ w(theta) * r(theta) ],   w = +1 on IN rays, 0 elsewhere
(where nothing is flagged F1f IS F1d; the flags are recomputed from the current contour at every
iteration and are not differentiated through).  The outward direction was measured and switched
off (USE_OUT): with a target that coarse it cost 0.006 IoU on the manual contour, and the edge
term alone recovers from a 3 um collapse (recovery test: 0.95-0.98).

Stages (all on one GPU: these nodes are Exclusive_Process):
  --harm     the train movies, from F1d's repaired fits, a grid of lambda_L (do-no-harm + gain on
             the masked frames); then the rule: the LARGEST weight whose mean IoU is within IOU_TOL
             of the best  -> work/f1f/chosen.txt
  --recover  per-frame fits started from displaced circles about the manual membrane (+3.5 um
             concentric; +2.5 um apposed on one side; -3 um) with lambda_L = 0 against the chosen
             weight: can it find the membrane the edge term cannot?   -> work/f1f/recover.npz
  --movies   the excursion movies of f1d_dip_qc.py with the chosen weight -> work/f1f/movo_N.npz
  --all      all movies with the chosen weight (resumable)
Run: CUDA_VISIBLE_DEVICES=<free> bash scripts/run_bg.sh <gpu> <log> scripts/step_f1f_local.py --harm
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
from PIL import Image
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("f1e", os.path.join(HERE, "step_f1e_oocytor_movies.py"))
f1e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f1e)
f1d = f1e.f1d

WORKF = os.path.join(f1d.PROJ, "work", "f1f")
RES = os.path.join(f1d.PROJ, "results")
PX = f1d.PX_WORK
NTH = f1d.NTH
# ---- the rule (probe_f1f_local.py, tmp/f1f_rules.py) --------------------------------------------------
S_FINE = np.round(np.arange(6.0, -10.01, -0.5), 1)        # um along the ray, + outside, from outside inwards
IDX = {k: [int(np.where(S_FINE == s)[0][0]) for s in v] for k, v in
       dict(a0=(-0.5, -1.0, -1.5), b=(-7.0, -8.0, -9.0, -10.0), c1=(2.0, 3.0, 4.0), c2=(5.0, 6.0)).items()}
ALPHA, BETA = 0.12, 0.25                                 # IN:  a0 - M < ALPHA and B - a0 > BETA
GAMMA, DELTA = 0.25, 0.20                                # OUT: c1 > B - GAMMA and c1 - max(M, c2) > DELTA
# M = this frame's medium level (median over the rays of min(c1, c2)), B = its cytoplasm level (80th
# percentile over the rays of b): frame-level references are robust to a neighbouring cell that moves
# on a few rays, and to static edge lines that flicker (tmp/f1f_rules.py: 1 % of the manual frames
# have >= 25 % of their rays flagged; 87-97 % of the frames of a circle 2.5-3.5 um too large whose
# centre is off by the same amount)
DZ = 1.25                                                # um: a force only when the crossing is this far off
W_ANG = 12                                               # rays (2 deg each): a flag must be shared by >= half of
COHERENT = 0.5                                           #       the +- W_ANG rays (an excursion is a sector)
USE_OUT = False                                          # the outward direction is off: its target is coarse, it cost
                                                         #       0.006 IoU on the manual contour for + 0.023 on a
                                                         #       collapsed one (tmp/f1f_project3.py), and the edge
                                                         #       term recovers from a collapse by itself
LAM_L_GRID = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]     # to 30 on the first run: the IoU was
IOU_TOL = 0.002                                                           # still rising at 30, so x3 onwards

GAP_UM = 2.0
MOVIES = [(287, [2.5, 3.4, 4.25, 5.2, 9.0, 12.0, 17.5]), (317, [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 7.0]),
          (236, [3.0, 3.45, 3.75, 4.25, 5.0, 6.0, 9.0]), (389, [8.45, 8.75, 9.05, 9.2, 9.65, 10.0, 10.3]),
          (193, [8.95, 9.25, 9.55, 9.8, 10.0, 10.3, 11.0]), (288, [7.25, 7.55, 7.8, 8.0, 8.5, 9.5, 10.5])]


def key_of(lam):
    return f"l{lam:g}"


# ============================== the per-ray rule ========================================
def ray_state(P, cx, cy, r, c1, s1):
    """P (T,1,H,W) motion cue; cx, cy (T,) and r (T,NTH) in px, the current contour.
    -> w (T,NTH): +1 on IN rays, -1 on OUT rays, 0 elsewhere; s_star (T,NTH): um of the outermost
    inward crossing of the half-level (b + c2) / 2 (nan: none).  Not differentiated."""
    with torch.no_grad():
        T = P.shape[0]
        s = torch.as_tensor(S_FINE, device=P.device, dtype=torch.float32) / PX
        yy = cy[:, None, None] + (r[:, :, None] + s[None, None, :]) * s1[None, :, None]
        xx = cx[:, None, None] + (r[:, :, None] + s[None, None, :]) * c1[None, :, None]
        Hc, Wc = P.shape[2], P.shape[3]
        g = torch.stack([2 * xx / (Wc - 1) - 1, 2 * yy / (Hc - 1) - 1], -1).reshape(T, 1, NTH * len(s), 2)
        prof = F.grid_sample(P, g, mode="bilinear", padding_mode="border", align_corners=True).reshape(T, NTH, len(s))
        a0, b = prof[..., IDX["a0"]].mean(-1), prof[..., IDX["b"]].mean(-1)
        cc1, cc2 = prof[..., IDX["c1"]].mean(-1), prof[..., IDX["c2"]].mean(-1)
        ins = prof >= (0.5 * (b + cc2))[..., None]
        has = ins.any(-1)
        s_star = torch.as_tensor(S_FINE, device=P.device)[ins.float().argmax(-1)]
        s_star = torch.where(has, s_star, torch.full_like(s_star, float("nan")))
        M = torch.quantile(torch.minimum(cc1, cc2), 0.5, dim=1)[:, None]       # the frame's medium level
        Bc = torch.quantile(b, 0.8, dim=1)[:, None]                             # the frame's cytoplasm level
        raw_in = (a0 - M < ALPHA) & (Bc - a0 > BETA) & has & (s_star < -DZ)
        w_in = raw_in & (circ_share(raw_in) >= COHERENT)                        # a sector, not a stray ray
        if USE_OUT:
            raw_out = (cc1 > Bc - GAMMA) & (cc1 - torch.maximum(M, cc2) > DELTA) & has & (s_star > DZ)
            w_out = raw_out & (circ_share(raw_out) >= COHERENT) & ~w_in
        else:
            w_out = torch.zeros_like(w_in)
        return w_in.float() - w_out.float(), s_star


def circ_share(flags):
    """share of flagged rays in the circular window of +- W_ANG rays, (T,NTH) -> (T,NTH)"""
    k = 2 * W_ANG + 1
    ker = torch.ones(1, 1, k, device=flags.device)
    return F.conv1d(F.pad(flags[:, None].float(), (W_ANG, W_ANG), mode="circular"), ker)[:, 0] / k


# ============================== the fit ================================================
def fit_local(E, P, r0, init, lam_t=0.0, lam_l=0.0, stages=f1d.STAGES, hook=None):
    """F1d's fit_membrane (the F1c refine batched over the frames, coupled through second
    differences) plus the local motion force.  E (T,1,H,W) edge field, P (T,1,H,W) motion cue,
    init = F1d's repaired tracked parameters (or any start), r0 (T,) px sets the centre scale."""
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
                w, _ = ray_state(P, cx, cy, r, c1, s1)          # (T,NTH), recomputed, not differentiated
                per = per + lam_l * (w * r).mean(1)
            loss = per.mean()
            if lam_t > 0:
                loss = loss + lam_t * coupling()
            loss.backward()
            if hook is not None:
                hook(si, it, float(loss), par)
            opt.step()
            sched.step()
    with torch.no_grad():
        out = {k: v.detach().float().cpu().numpy() for k, v in par.items()}
        r = radius()
        out["ridge"] = ridge_at(Es, r, d).mean(1).cpu().numpy()
        w, s_star = ray_state(P, cx, cy, r, c1, s1)
        out["w_in"] = (w > 0).float().mean(1).cpu().numpy()            # share of rays flagged, per frame
        out["w_out"] = (w < 0).float().mean(1).cpu().numpy()
        out["s_star"] = torch.nan_to_num(s_star, nan=0.0).median(1).values.cpu().numpy()
    return out


def flagged(fit):
    """share of the frames with any flagged ray"""
    return float(np.mean((fit["w_in"] > 0) | (fit["w_out"] > 0)))


def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


# ============================== shared pieces ===========================================
def gt_masks(z, H, W):
    m = len(z["gt_frame"])
    G = np.zeros((m, H, W), bool)
    V = np.zeros((m, H, W), bool)
    for i in range(m):
        gt = np.asarray(Image.open(os.path.join(f1d.SEG, str(z["gt_split"][i]), "mask", str(z["gt_stem"][i])))) > 127
        oy, ox = (float(v) for v in z["gt_off"][i])
        s = float(z["gt_scale"][i])
        G[i] = f1d.gt_in_frame(gt, s, oy, ox, H, W)
        V[i] = f1d.gt_in_frame(np.ones_like(gt), s, oy, ox, H, W)
    return G, V


def train_mask(z):
    return np.asarray(z["gt_split"]).astype("U8") == "exp2"


def shard_of(todo, spec):
    """every n-th movie, starting at sh: the shards of one stage are an even sample of the set"""
    sh, n = (int(v) for v in spec.split("/"))
    return [m for i, m in enumerate(todo) if i % n == sh]


def load_movie(mid, path):
    """-> x-free: E (edge field), P (motion cue), T, H, W and the F1d output of the movie"""
    base = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
    arr = f1d.read_movie(path)
    x = f1d.load_frames(arr, f1d.PX_MOVIE / f1d.PX_WORK)
    del arr
    T, H, W = x.shape
    E = f1d.edge_field_gpu(x)
    P = f1e.motion_level(f1e.motion_gpu(x), np.asarray(base["track"], np.float32))
    del x
    return base, E, P, T, H, W


def score(fit, gi, G, V, H, W):
    iou = np.full(len(gi), np.nan)
    mad = np.full(len(gi), np.nan)
    if gi:
        for i, pr in enumerate(f1d.contour_masks(fit, gi, H, W)):
            iou[i], mad[i], _ = f1d.seg_metrics(pr & V[i], G[i], math.hypot(H, W))
    return iou, mad


# ============================== stage: the lambda_L grid on the train movies ----------------
def stage_harm(args, lam_t):
    outd = os.path.join(WORKF, "dev")
    os.makedirs(outd, exist_ok=True)
    movies = f1d.list_movies()
    ids = {int(os.path.basename(p)[5:-4]) for p in glob.glob(os.path.join(f1d.WORK, "dev", "movo_*.npz"))}
    todo = shard_of([(mid, p) for mid, p in movies if mid in ids][:args.limit or None], args.shard)
    t0 = time.time()
    for i, (mid, path) in enumerate(todo):
        outp = os.path.join(outd, f"movo_{mid}.npz")
        if os.path.exists(outp) and not args.redo:
            continue
        try:
            base, E, P, T, H, W = load_movie(mid, path)
            rt = torch.tensor(np.asarray(base["track"][:, 2], np.float32), device=E.device)
            init = {k: np.asarray(base[f"t0_{k}"], np.float32) for k in ("cx", "cy", "lr0", "a", "b")}
            out = dict(mid=np.array(mid), T=np.array(T), hw=np.array([H, W]), px_um=np.array(PX),
                       track=np.asarray(base["track"], np.float32), t_h=np.arange(T, dtype=np.float32) * f1d.DT_MIN / 60,
                       lam_l=np.array(LAM_L_GRID, np.float32))
            for k in ("gt_frame", "gt_split", "gt_stem", "gt_ncc", "gt_scale", "gt_off", "gt_r_um"):
                out[k] = base[k]
            m = len(base["gt_frame"])
            G, V = gt_masks(base, H, W) if m else (None, None)
            gi = [int(v) for v in base["gt_frame"]]
            iou = np.full((len(LAM_L_GRID), m), np.nan)
            for si, lam in enumerate(LAM_L_GRID):
                fit = fit_local(E, P, rt, init=init, lam_t=lam_t, lam_l=lam)
                for k, v in fit.items():
                    out[f"{key_of(lam)}_{k}"] = v
                if m:
                    iou[si], _ = score(fit, gi, G, V, H, W)
                if lam == 0 and f"t{lam_t:g}_lr0" in base.files:
                    d_r = np.abs(np.exp(fit["lr0"]) - np.exp(base[f"t{lam_t:g}_lr0"])) * PX * 1000
                    out["recheck_nm"] = np.array([np.median(d_r), d_r.max()])
            out["gt_iou"] = iou
            np.savez_compressed(outp, **out)
            del E, P
            torch.cuda.empty_cache()
            print(f"[harm] {i + 1}/{len(todo)} movo_{mid}  T={T}  gt={m}  IoU by lambda_L "
                  f"{[round(float(np.nanmean(v)), 3) for v in iou]}  flagged frames "
                  f"{[round(float(np.mean((out[key_of(l) + '_w_in'] > 0) | (out[key_of(l) + '_w_out'] > 0))), 2) for l in LAM_L_GRID]}  "
                  f"{time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            print(f"[harm] movo_{mid} FAILED: {e!r}", flush=True)
            traceback.print_exc()
    if args.shard == "0/1":
        choose(outd, lam_t)
    else:
        print(f"[harm] shard {args.shard} finished; run --choose once every shard is done", flush=True)


def choose(outd, lam_t):
    """the rule: the LARGEST weight whose pooled mean IoU on the train-split masks is within IOU_TOL
    of the best (the masked frames measure the harm; the gain is on frames without masks)."""
    files = sorted(glob.glob(os.path.join(outd, "movo_*.npz")))
    if not files:
        raise SystemExit(f"no outputs in {outd}")
    pooled = {l: [] for l in LAM_L_GRID}
    bym = {l: [] for l in LAM_L_GRID}
    gap = {l: [] for l in LAM_L_GRID}
    nfr = 0
    for f in files:
        z = np.load(f)
        tr = train_mask(z)
        ring = np.asarray(z["track"][:, 2], np.float32) * float(z["px_um"])
        lams = [float(v) for v in z["lam_l"]]
        if len(lams) != len(LAM_L_GRID) or any(abs(a - b) > 1e-5 for a, b in zip(lams, LAM_L_GRID)):
            raise SystemExit(f"{f}: lambda_L grid {lams} differs from {LAM_L_GRID}")
        for si, l in enumerate(LAM_L_GRID):            # by index: float32 keys do not hash like the grid
            if tr.any():
                pooled[l].append(z["gt_iou"][si][tr])
                bym[l].append(float(np.nanmean(z["gt_iou"][si][tr])))
            r = np.exp(z[f"{key_of(l)}_lr0"]) * float(z["px_um"])
            gap[l].append(float((np.abs(r - ring) > GAP_UM).mean()))
        nfr = max(nfr, len(z["gt_frame"]))
    mean = {l: float(np.nanmean(np.concatenate(pooled[l]))) if pooled[l] else np.nan for l in LAM_L_GRID}
    best = max(mean.values())
    n_masks = sum(len(v) for v in pooled[LAM_L_GRID[0]])
    print(f"[choose] lambda_L grid on {len(files)} movies ({n_masks} train-split masks):")
    for l in LAM_L_GRID:
        print(f"[choose]   lambda_L {l:<6g} pooled IoU {mean[l]:.4f}   movie mean {np.mean(bym[l]):.4f}   "
              f"frames off the ring {np.mean(gap[l]) * 100:.1f} %", flush=True)
    elig = [l for l in LAM_L_GRID if mean[l] >= best - IOU_TOL]
    chosen_l = max(elig)
    open(os.path.join(WORKF, "chosen.txt"), "w").write(f"{chosen_l:g}\n")
    print(f"[choose] chosen lambda_L = {chosen_l:g}   (best pooled IoU {best:.4f}, tolerance {IOU_TOL}; the largest "
          f"eligible weight)", flush=True)


# ============================== stage: the recovery test --------------------------------
def stage_recover(args, lam_l):
    """per-frame fits started from displaced circles about the manual membrane, lambda_L = 0 against
    the chosen weight; IoU against the manual mask"""
    out_path = os.path.join(WORKF, "recover.npz") if args.shard == "0/1" else \
        os.path.join(WORKF, f"recover_{args.shard.replace('/', 'of')}.npz")     # shards are merged by the analysis
    movies = f1d.list_movies()
    ids = {int(os.path.basename(p)[5:-4]) for p in glob.glob(os.path.join(f1d.WORK, "dev", "movo_*.npz"))}
    todo = shard_of([(mid, p) for mid, p in movies if mid in ids][:args.limit or None], args.shard)
    starts = ("conc+3.5", "half+2.5", "half+3.5", "conc-3")
    lams = [0.0, lam_l]
    res = {s: {l: [] for l in lams} for s in starts}
    meta = dict(mid=[], frame=[], r0=[])
    t0 = time.time()
    for i, (mid, path) in enumerate(todo):
        try:
            base, E, P, T, H, W = load_movie(mid, path)
            tr = train_mask(base)
            if not tr.any():
                continue
            G, V = gt_masks({k: base[k][tr] for k in ("gt_frame", "gt_split", "gt_stem", "gt_scale", "gt_off")}, H, W)
            gi = [int(v) for v in base["gt_frame"][tr]]
            m = len(gi)
            ys = np.array([np.nonzero(g)[0].mean() for g in G])
            xs = np.array([np.nonzero(g)[1].mean() for g in G])
            r0 = np.sqrt(G.sum((1, 2)) / math.pi)                                   # px
            idx = torch.as_tensor(gi, device=E.device)
            Em, Pm = E[idx], P[idx]
            meta["mid"].append(np.full(m, mid))
            meta["frame"].append(np.array(gi))
            meta["r0"].append(r0)
            for sname in starts:
                if sname.startswith("conc+"):
                    g = float(sname[5:]) / PX
                    cy0, cx0, rr = ys, xs, r0 + g
                elif sname.startswith("half+"):
                    g = float(sname[5:]) / PX
                    cy0, cx0, rr = ys, xs + g, r0 + g
                else:
                    g = float(sname[5:]) / PX
                    cy0, cx0, rr = ys, xs, r0 - g
                init = dict(cx=torch.as_tensor(cx0, device=E.device, dtype=torch.float32),
                            cy=torch.as_tensor(cy0, device=E.device, dtype=torch.float32),
                            lr0=torch.log(torch.as_tensor(rr, device=E.device, dtype=torch.float32)),
                            a=torch.zeros(m, f1d.K_HARM, device=E.device), b=torch.zeros(m, f1d.K_HARM, device=E.device))
                rref = torch.as_tensor(r0, device=E.device, dtype=torch.float32)
                for l in lams:
                    fit = fit_local(Em, Pm, rref, init=init, lam_t=0.0, lam_l=l)
                    iou, _ = score(fit, list(range(m)), G, V, H, W)
                    res[sname][l].append(iou)
            del E, P
            torch.cuda.empty_cache()
            print(f"[recover] {i + 1}/{len(todo)} movo_{mid}: {m} frames  "
                  + "  ".join(f"{s} " + "/".join(f"{np.nanmean(np.concatenate(res[s][l])):.3f}" for l in lams) for s in starts)
                  + f"  {time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            print(f"[recover] movo_{mid} FAILED: {e!r}", flush=True)
            traceback.print_exc()
    save = dict(lams=np.array(lams), starts=np.array(starts), **{k + "_meta": np.concatenate(v) for k, v in meta.items()})
    for s in starts:
        for l in lams:
            save[f"{s}_{l:g}"] = np.concatenate(res[s][l])
    np.savez_compressed(out_path, **save)
    print(f"[recover] -> {out_path}", flush=True)


# ============================== stage: full movies --------------------------------------
def run_movies(args, lam_t, lam_l, only_movies=False):
    outd = WORKF
    movies = f1d.list_movies()
    want = {int(v) for v in args.movies.split(",")} if args.movies else None
    todo = [(mid, p) for mid, p in movies if os.path.exists(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
            and (want is None or mid in want)]
    if only_movies:
        todo = [(mid, p) for mid, p in todo if mid in {m for m, _ in MOVIES}]
    if args.limit:
        todo = todo[:args.limit]
    todo = shard_of(todo, args.shard)
    t0 = time.time()
    for i, (mid, path) in enumerate(todo):
        outp = os.path.join(outd, f"movo_{mid}.npz")
        if os.path.exists(outp) and not args.redo:            # done before -- but only with this weight
            try:
                if abs(float(np.load(outp)["lam_l"][0]) - lam_l) < 1e-9:
                    continue
            except Exception:
                pass
        try:
            base, E, P, T, H, W = load_movie(mid, path)
            rt = torch.tensor(np.asarray(base["track"][:, 2], np.float32), device=E.device)
            init = {k: np.asarray(base[f"t0_{k}"], np.float32) for k in ("cx", "cy", "lr0", "a", "b")}
            fit = fit_local(E, P, rt, init=init, lam_t=lam_t, lam_l=lam_l)
            out = dict(mid=np.array(mid), T=np.array(T), hw=np.array([H, W]), px_um=np.array(PX),
                       track=np.asarray(base["track"], np.float32), t_h=np.arange(T, dtype=np.float32) * f1d.DT_MIN / 60,
                       lam_l=np.array([lam_l], np.float32))
            for k in ("gt_frame", "gt_split", "gt_stem", "gt_ncc", "gt_scale", "gt_off", "gt_r_um"):
                out[k] = base[k]
            for k, v in fit.items():
                out[f"{key_of(lam_l)}_{k}"] = v
            m = len(base["gt_frame"])
            G, V = gt_masks(base, H, W) if m else (None, None)
            gi = [int(v) for v in base["gt_frame"]]
            iou, mad = score(fit, gi, G, V, H, W) if m else (np.zeros(0), np.zeros(0))
            out["gt_iou"], out["gt_mad"] = iou[None], mad[None]
            np.savez_compressed(outp, **out)
            del E, P
            torch.cuda.empty_cache()
            print(f"[{'movies' if only_movies else 'all'}] {i + 1}/{len(todo)} movo_{mid}  T={T}  gt={m}  IoU "
                  f"{float(np.nanmean(iou)) if m else float('nan'):.4f}  flagged rays in/out "
                  f"{float(np.mean(fit['w_in'])):.2f}/{float(np.mean(fit['w_out'])):.2f}  frames flagged "
                  f"{flagged(fit) * 100:.0f} %  {time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            print(f"[all] movo_{mid} FAILED: {e!r}", flush=True)
            traceback.print_exc()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--harm", action="store_true")
    ap.add_argument("--choose", action="store_true")
    ap.add_argument("--recover", action="store_true")
    ap.add_argument("--movies", default="", help="comma separated movie ids (also: --movies-only for the excursion set)")
    ap.add_argument("--movies-only", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th movie of the stage, starting at i")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--lam-l", type=float, default=None)
    args = ap.parse_args()
    os.makedirs(WORKF, exist_ok=True)
    lam_t = float(open(os.path.join(f1d.WORK, "chosen.txt")).read().split()[0])
    if args.harm:
        stage_harm(args, lam_t)
    elif args.choose:
        choose(os.path.join(WORKF, "dev"), lam_t)
    elif args.recover:
        lam_l = args.lam_l if args.lam_l is not None else float(open(os.path.join(WORKF, "chosen.txt")).read().split()[0])
        stage_recover(args, lam_l)
    elif args.movies_only or args.all:
        lam_l = args.lam_l if args.lam_l is not None else float(open(os.path.join(WORKF, "chosen.txt")).read().split()[0])
        run_movies(args, lam_t, lam_l, only_movies=args.movies_only)
    else:
        raise SystemExit("nothing to do: --harm | --choose | --recover | --movies-only | --all")


if __name__ == "__main__":
    main()
