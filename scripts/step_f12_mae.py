#!/usr/bin/env python
"""step_f12_mae.py -- the third-layer pilot: a 4-D masked autoencoder ("world model") pretrained on
the Nantes 7-focal-plane embryo time-lapse (step_f12_cache.py: 704 embryos x 7 planes x 48 frames),
then read out three ways.  Nothing is trained on labels except the linear read-outs.

Model.  A video is (7 planes, 48 frames, 128 x 128); the 7 focal planes are the channels.  Tokens
are tubelets of 2 frames x 8 x 8 px -> 24 x 16 x 16 = 6144 tokens; a ViT encoder sees the VISIBLE
tokens only, a small decoder reconstructs the pixels of the masked tubelets (MSE on per-video
standardised intensities).  Two kinds of mask, drawn per batch:
  tube    90 % of the spatial positions masked at every time (VideoMAE): appearance from context
  causal  the first K frames visible, the rest masked (K random per batch): the FUTURE from the PAST
Read-outs (frozen encoder):
  1  reconstruction: PSNR of the masked tubelets against baselines that use the same visible
     information (tube: copy the nearest visible patch of the same frame; causal: persistence and
     linear extrapolation of the last visible frames)
  2  developmental age: ridge regression from a tubelet's mean feature to its time (hours since
     ICSI), cross-validated over embryos, against the same probe on raw pixels
  3  clinic: ridge / logistic read-outs from the features of the first 48 h -- time of blastocyst
     (tB), blastocyst by 112 h (among the embryos whose record lasts that long: the clinic takes the
     others out of culture earlier), TE and ICM grade -- against the classical morphokinetic
     timings (tPB2, tPNa, tPNf, t2), and the two combined
Run:  torchrun --nproc_per_node=8 scripts/step_f12_mae.py --train --steps 20000
      python -I scripts/step_f12_mae.py --eval          (one process, GPU or CPU)
      python -I scripts/step_f12_mae.py --smoke         (random tensors: the machinery without the data)
      F12_OUT=work/f12_dry python -I scripts/step_f12_mae.py --dry    (the read-outs, untrained, on CPU: a rehearsal)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
WORK = os.path.join(PROJ, "work", "f12")                     # the cache of step_f12_cache.py and the outputs
OUT = os.environ.get("F12_OUT") or WORK                    # a dry run (F12_OUT) writes elsewhere
P, TP, C, T, S = 8, 2, 7, 48, 128                     # patch, tubelet length, channels (planes), frames, side
NT, NS, HG = T // TP, (S // P) ** 2, S // P          # 24 temporal x 256 spatial positions, 16 x 16 grid
PHASES = ["tPB2", "tPNa", "tPNf", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9+", "tM", "tSB", "tB", "tEB", "tHB"]


# ============================== tokens =================================================
def to_tokens(x):
    """(B, C, T, S, S) -> (B, NT*NS, C*TP*P*P); a token is the tubelet (c, 2 frames, 8 x 8);
    the token index is t * NS + sy * HG + sx"""
    B = x.shape[0]
    v = x.view(B, C, NT, TP, HG, P, HG, P).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return v.reshape(B, NT * NS, C * TP * P * P)


def from_tokens(v):
    """inverse of to_tokens"""
    B = v.shape[0]
    return v.view(B, NT, HG, HG, C, TP, P, P).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, C, T, S, S)


# ============================== model ===================================================
class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        h, _ = self.attn(self.n1(x), self.n1(x), self.n1(x), need_weights=False)
        return x + h + self.ff(self.n2(x + h))


class TubeMAE(nn.Module):
    def __init__(self, dim=384, depth=8, heads=6, ddim=192, ddepth=4):
        super().__init__()
        self.embed = nn.Linear(C * TP * P * P, dim)
        self.pos = nn.Parameter(torch.zeros(1, NT * NS, dim))
        self.enc = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.enc_n = nn.LayerNorm(dim)
        self.proj, self.mask_tok, self.dpos = nn.Linear(dim, ddim), nn.Parameter(torch.zeros(1, 1, dim)), \
            nn.Parameter(torch.zeros(1, NT * NS, ddim))        # the mask token lives in the encoder's space
        self.dec = nn.ModuleList([Block(ddim, ddim // 32) for _ in range(ddepth)])
        self.dec_n = nn.LayerNorm(ddim)
        self.head = nn.Linear(ddim, C * TP * P * P)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.dpos, std=0.02)
        nn.init.normal_(self.mask_tok, std=0.02)

    def encode(self, x, keep=None):
        """-> (B, n, dim): all tokens when keep is None, else only where keep (B, NT*NS) is True
        (the same count in every sample)"""
        t = self.embed(to_tokens(x)) + self.pos
        if keep is not None:
            t = t[keep].view(x.shape[0], -1, t.shape[-1])
        for b in self.enc:
            t = b(t)
        return self.enc_n(t)

    def forward(self, x, keep):
        z = self.encode(x, keep)                                        # (B, nv, dim), visible only
        B, nv, _ = z.shape
        order = torch.argsort((~keep).int(), dim=1, stable=True)        # visible tokens first, then masked
        full = torch.cat([z, self.mask_tok.expand(B, NT * NS - nv, -1).to(z.dtype)], 1)
        d = self.proj(full) + self.dpos[0][order]
        for b in self.dec:
            d = b(d)
        out = self.head(self.dec_n(d))                                  # (B, NT*NS, C*TP*P*P), permuted order
        back = torch.argsort(order, dim=1)
        return out.gather(1, back[:, :, None].expand(-1, -1, out.shape[-1]))


# ============================== data ====================================================
class Videos:
    """the cache of step_f12_cache.py as (C, T, S, S) float videos, standardised per video"""

    def __init__(self, limit=0):
        self.meta = dict(np.load(os.path.join(WORK, "meta.npz")))
        n = len(self.meta["vids"])
        self.x = np.memmap(os.path.join(WORK, "x128.npy"), dtype=np.uint8, mode="r", shape=(n, C, T, S, S))
        self.valid = np.memmap(os.path.join(WORK, "valid.npy"), dtype=bool, mode="r", shape=(n, C, T))
        if limit:                                          # a dry run: the first embryos only
            n = min(limit, n)
            self.x, self.valid = self.x[:n], self.valid[:n]
            self.meta = {k: np.asarray(v)[:n] if np.asarray(v).ndim else np.asarray(v) for k, v in self.meta.items()}

    def __len__(self):
        return len(self.meta["vids"])

    def get(self, i, aug=False):
        v = self.x[i].astype(np.float32) / 255.0
        lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
        v = (v - lo) / max(hi - lo, 1e-6)
        if aug:
            if np.random.rand() < 0.5:
                v = v[:, :, :, ::-1]
            k = np.random.randint(4)
            if k:
                v = np.rot90(v, k, axes=(2, 3))
        v = torch.from_numpy(np.ascontiguousarray(v))
        return (v - v.mean()) / v.std().clamp(min=1e-6)


def make_keep(B, kind, device, ratio=0.9, kmin=3, kmax=NT // 2):
    """(B, NT*NS) bool, True = visible; the same number of visible tokens in every sample"""
    keep = torch.zeros(B, NT, NS, dtype=torch.bool, device=device)
    if kind == "tube":
        ns_vis = max(1, int(round((1 - ratio) * NS)))
        idx = torch.rand(B, NS, device=device).argsort(1)[:, :ns_vis]
        keep.scatter_(2, idx[:, None, :].expand(-1, NT, -1), True)
    else:                                               # causal: the first kt tubelets, one draw per batch
        keep[:, :int(np.random.randint(kmin, kmax + 1))] = True
    return keep.view(B, NT * NS)


# ============================== training ===============================================
def split_embryos(n, seed=0):
    """deterministic 80/20 split of embryos (train, holdout)"""
    tr, te = kfold(torch.arange(n), 5, seed=seed)[0]
    assert len(set(tr.tolist()) & set(te.tolist())) == 0
    return tr, te


def train(args):
    rank, world, local = (int(os.environ.get(k, 0)) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    dist.init_process_group("nccl") if world > 1 else None
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    vid = Videos()
    N = len(vid)
    if args.holdout:
        tr_emb, te_emb = split_embryos(N, seed=0)
        pool = tr_emb.numpy()
    else:
        pool = np.arange(N)
    model = TubeMAE().to(dev)
    if world > 1:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local])
    raw = model.module if world > 1 else model
    ck = os.path.join(OUT, "mae.pt")
    step0 = 0
    if os.path.exists(ck) and not args.fresh:
        st = torch.load(ck, map_location=dev)
        raw.load_state_dict(st["model"])
        step0 = int(st["step"])
    opt = torch.optim.AdamW(raw.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    rows = pool[rank::world]                                  # an even sample of the training embryos per rank
    if rank == 0:
        print(f"[mae] training on {len(pool)}/{N} embryos (holdout={bool(args.holdout)}), "
              f"world={world}, bs={args.bs}, steps={args.steps} -> {OUT}", flush=True)
    rng = np.random.default_rng(1000 + rank)
    torch.manual_seed(1234 + rank)
    model.train()
    t0, run = time.time(), float("nan")
    for step in range(step0, args.steps):
        w = min(1.0, (step + 1) / args.warmup)
        lr = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / args.steps))) * w
        for g in opt.param_groups:
            g["lr"] = lr
        idx = rng.choice(rows, args.bs)
        x = torch.stack([vid.get(int(i), aug=True) for i in idx]).to(dev, non_blocking=True)
        keep = make_keep(args.bs, "tube" if rng.random() < 0.5 else "causal", dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, keep)
        target = to_tokens(x)
        loss = F.mse_loss(out[~keep].float(), target[~keep])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        opt.step()
        run = float(loss) if math.isnan(run) else 0.98 * run + 0.02 * float(loss)
        if rank == 0 and (step + 1) % args.log == 0:
            msg = f"[mae] step {step + 1}/{args.steps}  loss {run:.4f}  lr {lr:.2e}  " \
                  f"{(time.time() - t0) / (step + 1 - step0):.2f} s/step"
            print(msg, flush=True)
            with open(os.path.join(OUT, "train_log.txt"), "a") as f:
                f.write(f"{step + 1} {run:.6f} {lr:.6e}\n")
        if rank == 0 and ((step + 1) % args.save == 0 or step + 1 == args.steps):
            torch.save({"model": raw.state_dict(), "step": step + 1, "holdout": bool(args.holdout),
                        "train_n": int(len(pool))}, ck)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if rank == 0:
        print(f"[mae] done: {args.steps} steps, {sum(p.numel() for p in raw.parameters()) / 1e6:.1f} M parameters, "
              f"{time.time() - t0:.0f}s  -> {ck}", flush=True)


# ============================== read-outs ==============================================
def ridge(x, y, lam):
    """closed-form ridge with an intercept; x (n, d), y (n,)"""
    xm, ym = x.mean(0), y.mean()
    xc, yc = x - xm, y - ym
    return torch.linalg.solve(xc.T @ xc + lam * torch.eye(x.shape[1], dtype=x.dtype), yc @ xc), xm, ym


def ridge_predict(m, x):
    w, xm, ym = m
    return (x - xm) @ w + ym


def logit_fit(z, y):
    """1-D logistic regression p = sigmoid(a z + b), Newton's method on the log-likelihood; z, y (n,)"""
    a, b = torch.zeros((), dtype=torch.float64), torch.zeros((), dtype=torch.float64)
    z, y = z.double(), y.double()
    I2 = torch.eye(2, dtype=torch.float64)
    for _ in range(50):
        p = torch.sigmoid(a * z + b)
        W = p * (1 - p)
        g = torch.stack([((y - p) * z).sum(), (y - p).sum()])                   # the gradient
        H = torch.stack([torch.stack([(W * z * z).sum(), (W * z).sum()]),       # its Hessian, negative definite
                         torch.stack([(W * z).sum(), W.sum()])])
        step = torch.linalg.solve(-H - 1e-9 * I2, -g)                             # H^-1 g, kept positive definite
        if not torch.isfinite(step).all() or float(step.abs().max()) > 50:
            break
        a, b = a + step[0], b + step[1]
    return float(a), float(b)


def kfold(idx, k, seed=0):
    perm = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed))]
    parts = [perm[i::k] for i in range(k)]
    return [(torch.cat([parts[j] for j in range(k) if j != i]), parts[i]) for i in range(k)]


def _fit_pred_single(X_tr, y_tr, X_te, lam, logistic=False, pca_k=0):
    """standardise on X_tr, optional PCA on X_tr, ridge + optional logistic calibration"""
    mu = torch.nan_to_num(torch.nanmean(X_tr, dim=0))
    A = torch.where(torch.isnan(X_tr), mu[None, :], X_tr)
    B = torch.where(torch.isnan(X_te), mu[None, :], X_te)
    sd = A.std(0).clamp(min=1e-6)
    A, B = (A - mu) / sd, (B - mu) / sd
    if pca_k and pca_k < min(A.shape[0] - 1, A.shape[1]):
        Ac = A - A.mean(0, keepdim=True)
        _, _, Vh = torch.linalg.svd(Ac, full_matrices=False)
        V = Vh[:pca_k].T
        A, B = A @ V, B @ V
    m = ridge(A, y_tr, lam)
    z = ridge_predict(m, B)
    if logistic:
        a, b = logit_fit(ridge_predict(m, A), y_tr)
        z = torch.sigmoid(a * z + b)
    return z


def _select_lam_oof(X_tr, y_tr, logistic=False, lams=(1.0, 10.0, 100.0, 1000.0, 1e4), pca_k=0, seed=3):
    """inner CV on (X_tr, y_tr): returns (best_lam, oof_predictions_for_best_lam)"""
    n = len(y_tr)
    k_in = min(4, n)
    if k_in < 2:
        return 10.0, torch.full((n,), float(y_tr.mean()))
    folds = kfold(torch.arange(n), k_in, seed=seed)
    best_lam, best_score, best_oof = lams[0], -1e18, None
    for lam in lams:
        oof = torch.zeros(n)
        for itr, ite in folds:
            oof[ite] = _fit_pred_single(X_tr[itr], y_tr[itr], X_tr[ite], lam, logistic=logistic, pca_k=pca_k)
        sc = auc(y_tr, oof) if logistic else -float((oof - y_tr).abs().mean())
        if not math.isfinite(sc):
            sc = -1e18
        if sc > best_score:
            best_score, best_lam, best_oof = sc, lam, oof
    return best_lam, best_oof if best_oof is not None else torch.full((n,), float(y_tr.mean()))


def nested_cv_readout(X, y, k=5, logistic=False, lams=(1.0, 10.0, 100.0, 1000.0, 1e4), pca_k=0, seed=2):
    """outer k-fold CV with inner 4-fold selection of ridge lambda; returns (pred, chosen_lams)"""
    n = len(y)
    pred, chosen = torch.zeros(n), []
    for f_i, (tr, te) in enumerate(kfold(torch.arange(n), k, seed=seed)):
        lam, _ = _select_lam_oof(X[tr], y[tr], logistic=logistic, lams=lams, pca_k=pca_k, seed=seed + 10 + f_i)
        pred[te] = _fit_pred_single(X[tr], y[tr], X[te], lam, logistic=logistic, pca_k=pca_k)
        chosen.append(float(lam))
    return pred, chosen


def nested_cv_fusion(X_f, X_m, y, k=5, logistic=False, lams=(1.0, 10.0, 100.0, 1000.0, 1e4), seed=2):
    """late fusion: outer k-fold; inside each training fold, tune feature & morpho heads separately via inner CV,
    choose convex weight w in [0, 1] on inner OOF, then apply to outer test fold"""
    n = len(y)
    pred, ws = torch.zeros(n), []
    grid = [i / 20.0 for i in range(21)]
    for f_i, (tr, te) in enumerate(kfold(torch.arange(n), k, seed=seed)):
        lam_f, oof_f = _select_lam_oof(X_f[tr], y[tr], logistic=logistic, lams=lams, seed=seed + 20 + f_i)
        lam_m, oof_m = _select_lam_oof(X_m[tr], y[tr], logistic=logistic, lams=lams, seed=seed + 40 + f_i)
        best_w, best_sc = 0.5, -1e18
        for w in grid:
            comb = w * oof_f + (1.0 - w) * oof_m
            sc = auc(y[tr], comb) if logistic else -float((comb - y[tr]).abs().mean())
            if math.isfinite(sc) and sc > best_sc:
                best_sc, best_w = sc, w
        pf = _fit_pred_single(X_f[tr], y[tr], X_f[te], lam_f, logistic=logistic)
        pm = _fit_pred_single(X_m[tr], y[tr], X_m[te], lam_m, logistic=logistic)
        pred[te] = best_w * pf + (1.0 - best_w) * pm
        ws.append(best_w)
    return pred, float(np.mean(ws))


def cv_readout(X, y, idx, k=5, lam=10.0, logistic=False, seed=2):
    """cross-validated predictions for the rows idx.  X and y are already restricted to those rows: the
    folds are drawn over their positions 0..n-1; a missing timing (nan) takes the training fold's mean,
    standardisation is fitted per fold"""
    pred = torch.zeros(len(idx))
    for tr, te in kfold(torch.arange(len(idx)), k, seed):
        pred[te] = _fit_pred_single(X[tr], y[tr], X[te], lam, logistic=logistic)
    return pred


def auc(y, p):
    y, p = y.bool(), p.double()
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float("nan")
    r = p.argsort().argsort().double() + 1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def psnr(a, b):
    return float(-10 * torch.log10(F.mse_loss(a, b) + 1e-12))


def nearest_visible_copy(x, keep):
    """baseline for the tube mask: every masked token takes the pixels of the nearest VISIBLE spatial
    position of the same frame (the information the model has).  x (B,C,T,S,S), keep (B,NT*NS)"""
    B = x.shape[0]
    tok = to_tokens(x).view(B, NT, NS, -1)
    vis = keep.view(B, NT, NS)[:, 0]                                  # the tube mask is the same at every t
    g = torch.stack(torch.meshgrid(torch.arange(HG, device=x.device), torch.arange(HG, device=x.device),
                                   indexing="ij")).reshape(2, -1).T.float()
    dist = torch.cdist(g, g) + (~vis).float()[:, None, :] * 1e6       # (B, NS, NS)
    near = dist.argmin(2)                                             # (B, NS)
    copy = tok.gather(2, near[:, None, :, None].expand(-1, NT, -1, tok.shape[-1]))
    return copy.view(B, NT * NS, -1)


def extrapolate(x, k):
    """baselines for the causal mask with k frames visible: persistence and a clipped linear trend"""
    last, prev = x[:, :, k - 1], x[:, :, k - 2]
    pers, lin = x.clone(), x.clone()
    for t in range(k, T):
        pers[:, :, t] = last
        lin[:, :, t] = (last + (t - (k - 1)) * (last - prev).clamp(-1, 1)).clamp(-4, 4)
    return pers, lin


def evaluate(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vid = Videos(args.limit if args.dry else 0)
    meta = vid.meta
    N = len(vid)
    model = TubeMAE().to(dev)
    pretrain_holdout, pretrain_n = False, N
    if not args.dry:                                       # a dry run reads out an untrained model: a rehearsal
        ck = torch.load(os.path.join(OUT, "mae.pt"), map_location=dev)
        model.load_state_dict(ck["model"])
        pretrain_holdout = bool(ck.get("holdout", False))
        pretrain_n = int(ck.get("train_n", N))
    model.eval()
    print(f"[mae-eval] {N} embryos{', DRY RUN: untrained model' if args.dry else ''} on {dev} "
          f"(pretrain_holdout={pretrain_holdout}, pretrain_n={pretrain_n})", flush=True)
    hours = torch.as_tensor(meta["hours"], dtype=torch.float32)                 # (N, T)
    ph_s = torch.as_tensor(meta["phase_start_h"], dtype=torch.float32)          # (N, 16), nan = not reached or undated
    ph_f = torch.as_tensor(meta["phase_start_f"], dtype=torch.float32) if "phase_start_f" in meta else ph_s   # as annotated
    _, test = split_embryos(N, seed=0)                                          # 20 % of the embryos (unseen if holdout)
    summary = {"pretrain_holdout": pretrain_holdout, "pretrain_n": pretrain_n, "eval_recon_n": int(len(test))}

    # ---- 1 reconstruction against baselines ----------------------------------------------
    examples = {}
    for kind, k in (("tube", 0), ("causal", 6), ("causal", 12), ("causal", 24)):
        acc = {k_: [] for k_ in ("model", "copy", "pers", "lin")}
        for s in range(0, len(test), 8):
            idx = [int(i) for i in test[s:s + 8]]
            x = torch.stack([vid.get(i) for i in idx]).to(dev)
            B = x.shape[0]
            keep = torch.zeros(B, NT, NS, dtype=torch.bool, device=dev)
            if kind == "tube":
                nv = max(1, int(round(0.1 * NS)))
                keep.scatter_(2, torch.rand(B, NS, device=dev).argsort(1)[:, :nv][:, None, :].expand(-1, NT, -1), True)
            else:
                keep[:, :k // TP] = True
            keep = keep.view(B, NT * NS)
            target = to_tokens(x)
            with torch.no_grad():
                out = model(x, keep).float()
            acc["model"].append(psnr(out[~keep], target[~keep]))
            if kind == "tube":
                acc["copy"].append(psnr(nearest_visible_copy(x, keep)[~keep], target[~keep]))
            else:
                pers, lin = extrapolate(x, k)
                acc["pers"].append(psnr(to_tokens(pers)[~keep], target[~keep]))
                acc["lin"].append(psnr(to_tokens(lin)[~keep], target[~keep]))
                if k == 12 and s == 0:                           # keep a few forecast examples for the figure
                    rec = from_tokens(torch.where(keep[:, :, None], target, out))  # visible frames = input, future = model
                    fr = [0, 11, 17, 23, 35, 47]
                    examples = dict(gt=x[:3, 3, fr].cpu().half().numpy(),        # the F0 plane, 3 embryos, 6 times
                                    pers=pers[:3, 3, fr].cpu().half().numpy(), model=rec[:3, 3, fr].cpu().half().numpy(),
                                    frames=np.array(fr), vids=np.array([str(meta["vids"][i]) for i in idx[:3]]))
        r = {k_: float(np.mean(v)) if v else float("nan") for k_, v in acc.items()}
        name = "tube 90 %" if kind == "tube" else f"causal, first {k} of {T} frames visible"
        summary[f"psnr_{kind}_{k}"] = r
        print(f"[mae-eval] reconstruction, {name:38s} PSNR (standardised units)  model {r['model']:.2f} dB   "
              + (f"nearest visible patch {r['copy']:.2f} dB" if kind == "tube" else
                 f"persistence {r['pers']:.2f} dB   linear extrapolation {r['lin']:.2f} dB")
              + f"   (n = {len(test)} embryos)", flush=True)

    # ---- 2 the time of a frame from its representation -----------------------------------
    feats, raws = [], []
    for s in range(0, N, 8):
        idx = list(range(s, min(N, s + 8)))
        x = torch.stack([vid.get(i) for i in idx]).to(dev)
        with torch.no_grad():
            z = model.encode(x).view(len(idx), NT, NS, -1).mean(2)     # (B, NT, dim): the token features, mean over space
        r = F.adaptive_avg_pool3d(x, (NT, 4, 4)).permute(0, 2, 3, 4, 1).reshape(len(idx), NT, -1)
        feats.append(z.float().cpu())
        raws.append(r.cpu())
    feats, raws = torch.cat(feats), torch.cat(raws)                    # (N, NT, dim)
    t_of_tok = torch.arange(NT) * TP
    ok = torch.isfinite(hours[:, t_of_tok])                            # (N, NT)
    emb = torch.nonzero(ok)[:, 0]
    y = hours[:, t_of_tok][ok]
    f2, r2 = feats[ok], raws[ok]
    pred_f, pred_r = torch.zeros_like(y), torch.zeros_like(y)
    for tr_e, te_e in kfold(torch.unique(emb), 5, seed=1):
        tr, te = torch.isin(emb, tr_e), torch.isin(emb, te_e)
        pred_f[te] = ridge_predict(ridge(f2[tr], y[tr], 10.0), f2[te])
        pred_r[te] = ridge_predict(ridge(r2[tr], y[tr], 10.0), r2[te])
    summary.update(age_mae_feature=float((pred_f - y).abs().mean()), age_mae_pixel=float((pred_r - y).abs().mean()),
                   age_sd=float(y.std()), age_n=int(len(y)))
    print(f"[mae-eval] developmental age of a frame (hours since ICSI; cross-validated over embryos, n = {len(y):,} "
          f"frames): MAE from the feature {summary['age_mae_feature']:.2f} h, from raw pixels (7 planes x 4 x 4) "
          f"{summary['age_mae_pixel']:.2f} h, sd of the target {summary['age_sd']:.1f} h", flush=True)

    # ---- 3 clinic from the first 48 h -----------------------------------------------------
    early_tok = torch.isfinite(hours[:, t_of_tok]) & (hours[:, t_of_tok] <= 48.0)
    early_tok[:, 0] = True                                             # at least the first tubelet of every embryo
    w = early_tok.float()
    fe = (feats * w[:, :, None]).sum(1) / w.sum(1, keepdim=True)               # (N, dim): mean feature, first 48 h
    tb = ph_s[:, PHASES.index("tB")]                 # hours: nan when tB is not reached OR its row lies outside the table
    reach = torch.isfinite(ph_f[:, PHASES.index("tB")])       # reached = annotated, dated or not
    tb_known = reach & torch.isfinite(tb)
    # the clinic takes embryos out of culture when it transfers or freezes them: 98 embryos have no record beyond
    # 90 h and none of them "reaches" a blastocyst.  The 0/1 read-out is therefore "by 112 h" among the embryos
    # whose record lasts at least that long
    culture = torch.as_tensor(meta["t_last"], dtype=torch.float32) if "t_last" in meta else torch.full((N,), 200.0)
    by112 = reach & (ph_s[:, PHASES.index("tB")] <= 112.0)
    cultured = culture >= 112.0
    morph = torch.stack([ph_s[:, PHASES.index(k)] for k in ("tPB2", "tPNa", "tPNf", "t2")], 1)
    grade = {k: np.array([str(v).strip() for v in meta[k]]) for k in ("TE", "ICM")}
    gnum = {k: torch.as_tensor(np.array([{"A": 3, "B": 2, "C": 1}.get(v, np.nan) for v in grade[k]], np.float32))
            for k in grade}
    morph_x = torch.cat([morph, torch.isnan(morph).float()], 1)         # the timings + a flag for each one not reached
    morph_ok = torch.isfinite(morph).sum(1) >= 2
    print(f"[mae-eval] blastocyst reached {int(reach.sum())} of {N} embryos, its time known in {int(tb_known.sum())}; "
          f"tB (h) median {float(tb[tb_known].median()):.1f}, IQR {float(torch.quantile(tb[tb_known], 0.25)):.1f}-"
          f"{float(torch.quantile(tb[tb_known], 0.75)):.1f}; record >= 112 h in {int(cultured.sum())} embryos, of which "
          f"{int(by112[cultured].sum())} reach it by 112 h", flush=True)
    res_cl, res_tuned, res_72 = {}, {}, {}
    early_72 = torch.isfinite(hours[:, t_of_tok]) & (hours[:, t_of_tok] <= 72.0)
    early_72[:, 0] = True
    w72 = early_72.float()
    fe72 = (feats * w72[:, :, None]).sum(1) / w72.sum(1, keepdim=True)
    n_tb_le72 = int((tb_known & (tb <= 72.0)).sum())
    print(f"[mae-eval] 72 h sensitivity check: embryos with tB <= 72 h = {n_tb_le72}", flush=True)
    tasks = (
        ("tb", "time of blastocyst tB (h)", torch.where(tb_known, tb, torch.full_like(tb, 200.0)), tb_known, False),
        ("reach", "blastocyst by 112 h (1/0)", by112.float(), cultured, True),
        ("te", "TE grade (A3/B2/C1)", gnum["TE"], torch.isfinite(gnum["TE"]), False),
        ("icm", "ICM grade (A3/B2/C1)", gnum["ICM"], torch.isfinite(gnum["ICM"]), False),
    )
    metric = lambda yv, pv, logi: auc(yv, pv) if logi else float((pv - yv).abs().mean())
    for key, name, y_, sel, logi in tasks:
        out = {}
        for lab, X, extra in (("features, first 48 h", fe, torch.ones(N, dtype=torch.bool)),
                              ("morphokinetics (tPB2, tPNa, tPNf, t2)", morph_x, morph_ok),
                              ("both", torch.cat([fe, morph_x], 1), morph_ok)):
            s2 = torch.nonzero(sel & extra).squeeze(1)
            if len(s2) < args.min_n:
                continue
            pred = cv_readout(X[s2], y_[s2], s2, logistic=logi)
            out[lab] = metric(y_[s2], pred, logi)
        res_cl[key] = dict(name=name, n=int(sel.sum()), **out)
        print(f"[mae-eval] {name:42s} n = {int(sel.sum()):3d}: " + "   ".join(f"{k}: {v:.3f}" for k, v in out.items()),
              flush=True)

        # nested-CV tuned lambda + PCA(16) + late fusion (first 48 h)
        s_all = torch.nonzero(sel).squeeze(1)
        s_both = torch.nonzero(sel & morph_ok).squeeze(1)
        if len(s_all) >= args.min_n:
            pf, lf = nested_cv_readout(fe[s_all], y_[s_all], logistic=logi)
            pf_pca, _ = nested_cv_readout(fe[s_all], y_[s_all], logistic=logi, pca_k=16)
            td = dict(name=name, n=int(len(s_all)), feature=metric(y_[s_all], pf, logi),
                      feature_pca16=metric(y_[s_all], pf_pca, logi), lam_feat_med=float(np.median(lf)))
            if len(s_both) >= args.min_n:
                pm, lm = nested_cv_readout(morph_x[s_both], y_[s_both], logistic=logi)
                pfuse, wf = nested_cv_fusion(fe[s_both], morph_x[s_both], y_[s_both], logistic=logi)
                td.update(morpho=metric(y_[s_both], pm, logi), fusion=metric(y_[s_both], pfuse, logi),
                          lam_morph_med=float(np.median(lm)), fusion_w_feat=wf)
            res_tuned[key] = td
            print(f"[mae-eval]   nested-CV tuned (48h) {key:6s}: feat {td['feature']:.3f} (pca16 {td['feature_pca16']:.3f}, "
                  f"lam~{td['lam_feat_med']:.0f})  morph {td.get('morpho', float('nan')):.3f}  "
                  f"late-fusion {td.get('fusion', float('nan')):.3f} (w_feat={td.get('fusion_w_feat', float('nan')):.2f})",
                  flush=True)

        # 72 h sensitivity check (nested-CV tuned; exclude any embryo with tB <= 72 h on tb/reach)
        sel72 = sel & ~(tb_known & (tb <= 72.0)) if key in ("tb", "reach") else sel
        s72 = torch.nonzero(sel72).squeeze(1)
        s72b = torch.nonzero(sel72 & morph_ok).squeeze(1)
        if len(s72) >= args.min_n:
            p72, _ = nested_cv_readout(fe72[s72], y_[s72], logistic=logi)
            d72 = {"name": name, "n": int(len(s72)), "features, first 72 h": metric(y_[s72], p72, logi)}
            if len(s72b) >= args.min_n:
                p72f, w72f = nested_cv_fusion(fe72[s72b], morph_x[s72b], y_[s72b], logistic=logi)
                d72.update({"both": metric(y_[s72b], p72f, logi), "fusion_w_feat": w72f})
            res_72[key] = d72
            print(f"[mae-eval]   nested-CV tuned (72h) {key:6s}: feat {d72['features, first 72 h']:.3f}  "
                  f"late-fusion {d72.get('both', float('nan')):.3f} (w_feat={d72.get('fusion_w_feat', float('nan')):.2f})",
                  flush=True)

    summary["clinic"] = res_cl
    summary["clinic_tuned"] = res_tuned
    summary["clinic_72h"] = res_72
    summary["n_tb_le72"] = n_tb_le72
    if not args.dry:
        np.savez_compressed(os.path.join(OUT, "feats.npz"), feats=feats.half().numpy(), vids=meta["vids"])
    json.dump(summary, open(os.path.join(OUT, "eval.json"), "w"), indent=1, default=float)
    if examples:
        np.savez_compressed(os.path.join(OUT, "examples.npz"), **examples)
    print(f"[mae-eval] wrote {os.path.join(OUT, 'eval.json')}" + (" and examples.npz" if examples else ""), flush=True)
    return summary


def smoke():
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = TubeMAE().to(dev)
    n_par = sum(p.numel() for p in m.parameters())
    for kind in ("tube", "causal"):
        x = torch.randn(2, C, T, S, S, device=dev)
        keep = make_keep(2, kind, dev)
        out = m(x, keep)
        loss = F.mse_loss(out[~keep], to_tokens(x)[~keep])
        loss.backward()
        print(f"[smoke] {kind}: {int(keep.sum(1)[0])} visible tokens per sample, output {tuple(out.shape)}, loss "
              f"{float(loss):.4f}, gradients on every parameter: {all(p.grad is not None for p in m.parameters())}, "
              f"{n_par / 1e6:.2f} M parameters")
    xx = torch.randn(1, C, T, S, S)
    print("[smoke] token round trip exact:", torch.equal(from_tokens(to_tokens(xx)), xx))
    keep = torch.zeros(1, NT, NS, dtype=torch.bool, device=dev)
    keep.scatter_(2, torch.rand(1, NS, device=dev).argsort(1)[:, :26][:, None, :].expand(-1, NT, -1), True)
    c = nearest_visible_copy(xx.to(dev), keep.view(1, NT * NS))
    p, l = extrapolate(xx.to(dev), 12)
    print(f"[smoke] baselines: nearest-copy {tuple(c.shape)}, persistence / extrapolation {tuple(p.shape)} {tuple(l.shape)}")
    x = torch.randn(60, 16)
    y = (x[:, 0] + 0.3 * torch.randn(60) > 0).float()
    pr = cv_readout(x, y, torch.arange(60), logistic=True)
    print(f"[smoke] cv_readout (logistic): range [{float(pr.min()):.3f}, {float(pr.max()):.3f}], AUC {auc(y, pr):.2f}; "
          f"(linear) MAE {float((cv_readout(x, x[:, 1], torch.arange(60)) - x[:, 1]).abs().mean()):.3f} on noise")
    x = torch.randn(300, 4)
    x[torch.rand(300, 4) < 0.05] = float("nan")                    # a few missing entries, imputed per fold
    z = torch.nan_to_num(x[:, 1])
    y = (0.8 * z + 0.3 * torch.randn(300) > 0).float()
    a_ = auc(y, cv_readout(x, y, torch.arange(300), logistic=True))
    print(f"[smoke] cv_readout (logistic) on a known signal with 5 % missing: AUC {a_:.3f} (must be > 0.6); logit_fit on the "
          f"true score: a {logit_fit(z, y)[0]:.2f}, b {logit_fit(z, y)[1]:.2f} (expected 0.8, 0.0)")
    if a_ < 0.6:
        raise SystemExit("[smoke] FAILED: the logistic read-out does not recover a known signal")
    tr0, te0 = split_embryos(704, seed=0)
    assert len(tr0) + len(te0) == 704 and len(set(tr0.tolist()) & set(te0.tolist())) == 0
    x_hi = torch.cat([x, torch.randn(300, 380)], 1)                # 384-D with signal in col 1
    p_tun, lams = nested_cv_readout(x_hi, y, logistic=True)
    p_fus, wf = nested_cv_fusion(x_hi, x, y, logistic=True)
    a_tun, a_fus = auc(y, p_tun), auc(y, p_fus)
    print(f"[smoke] nested_cv (384-D): AUC {a_tun:.3f} (med lam {np.median(lams):.0f}); late-fusion AUC {a_fus:.3f} (w_feat {wf:.2f}); "
          f"split_embryos(704)={len(tr0)}/{len(te0)}")
    if a_fus < 0.6:
        raise SystemExit("[smoke] FAILED: nested_cv_fusion does not recover a known signal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=8, help="videos per GPU and step")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--log", type=int, default=100)
    ap.add_argument("--save", type=int, default=2000)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--holdout", action="store_true", help="pretrain on 80 %% of embryos only; the 20 %% recon test split is strictly unseen")
    ap.add_argument("--smoke", action="store_true", help="random tensors: the machinery without the data")
    ap.add_argument("--dry", action="store_true", help="--eval on an untrained model and the first --limit embryos (CPU, "
                    "before the GPU job); the outputs go to the directory of F12_OUT")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--min-n", type=int, default=40, help="a clinic read-out is skipped below this many embryos (tests lower it)")
    args = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    if args.smoke:
        smoke()
        return
    if args.train:
        train(args)
    if args.eval or args.dry:
        evaluate(args)


if __name__ == "__main__":
    main()
