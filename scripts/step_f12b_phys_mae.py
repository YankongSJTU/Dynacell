#!/usr/bin/env python
"""step_f12b_phys_mae.py -- Biophysical-constrained & anti-memorisation 4-D MAE (step-F12b, 2026-12-12).

Builds on step-F12's honest hold-out finding (20.1M ViT over 563 embryos for 20k steps had ~2.8 dB
in-domain memorisation and MSE-blurred predictions) with three controlled ablations on the EXACT SAME
strict 141-embryo held-out test split (split_embryos(704, seed=0)[1]):
  Split (zero-leakage 3-way):
    train_emb (507) : pretraining gradient updates
    val_emb   ( 56) : periodic inner validation every --val-every steps -> early stopping (mae_best.pt)
    test_emb  (141) : strictly frozen held-out test set (identical to f12_holdout), NEVER used for early stopping

Controlled ablation components:
  1) f12b_reg      : Compact regularised ViT (dim=256, depth=6, heads=4, ~6.9M params, drop_path=0.15,
                     wd=0.1) + strong dish-breaking spatiotemporal augmentations (shared affine shift/scale,
                     contrast/brightness/temporal-drift jitter, flips/rotations) + inner-val early stopping.
                     Pure pixel MSE (lam_dt=lam_dz=lam_gxy=lam_aux=0).
  2) f12b_phys     : Exact same backbone/aug/seeds + 4-D biophysical derivative reconstruction losses:
                       - lam_dt  * MSE(dI/dt)          : temporal dynamics (static dish cancels to 0)
                       - lam_dz  * MSE(dI/dz, d2I/dz2) : TIE axial defocus gradient across 7 focal planes
                       - lam_gxy * MSE(grad_xy I)      : spatial sharpness against MSE-blurry grey disks
  3) f12b_phys_dyn : Exact same as f12b_phys + self-supervised encoder physical auxiliary head predicting
                     per-tubelet central cytoplasmic motion activity + 7-plane Brenner focus profile (zero labels).

Evaluation (--eval):
  - Standard masked PSNR (tube 90 %, causal 6 / 12 / 24) on strictly unseen test_emb (n=141)
  - 4-D biophysical fidelity metrics on masked regions of test_emb (dI/dt PSNR & corr, TIE dI/dz PSNR,
    spatial gradient PSNR, Brenner peak focal-plane MAE) vs persistence baseline
  - Frame developmental age probe: BOTH 5-fold CV (comparable to F12) AND strict train563 -> test141
  - Clinical read-outs (tB, blastocyst by 112 h, TE, ICM) with nested-CV ridge + late fusion (48 h & 72 h)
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
WORK = os.path.join(PROJ, "work", "f12")                      # shared tensor cache (x128.npy, meta.npz)
OUT = os.environ.get("F12_OUT") or os.path.join(PROJ, "work", "f12b")
P, TP, C, T, S = 8, 2, 7, 48, 128
NT, NS, HG = T // TP, (S // P) ** 2, S // P
PHASES = ["tPB2", "tPNa", "tPNf", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9+", "tM", "tSB", "tB", "tEB", "tHB"]


# ============================== tokens =================================================
def to_tokens(x):
    B = x.shape[0]
    return x.view(B, C, NT, TP, HG, P, HG, P).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(B, NT * NS, C * TP * P * P)


def from_tokens(v):
    B = v.shape[0]
    return v.view(B, NT, HG, HG, C, TP, P, P).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, C, T, S, S)


# ============================== splits =================================================
def kfold(idx, k, seed=0):
    perm = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed))]
    parts = [perm[i::k] for i in range(k)]
    return [(torch.cat([parts[j] for j in range(k) if j != i]), parts[i]) for i in range(k)]


def split_three_way(n, seed=0, val_frac=0.10):
    """Exact same 20 % test split as step_f12_mae.py (seed=0), plus 90/10 split of the remaining 80 %
    into train_emb and val_emb (for leak-free early stopping)."""
    tr_all, test_emb = kfold(torch.arange(n), 5, seed=seed)[0]
    g = torch.Generator().manual_seed(seed + 42)
    perm = tr_all[torch.randperm(len(tr_all), generator=g)]
    n_val = max(1, int(round(len(tr_all) * val_frac)))
    val_emb = perm[:n_val].sort().values
    train_emb = perm[n_val:].sort().values
    s1, s2, s3 = set(train_emb.tolist()), set(val_emb.tolist()), set(test_emb.tolist())
    assert len(s1 & s2) == 0 and len(s1 & s3) == 0 and len(s2 & s3) == 0 and len(s1 | s2 | s3) == n
    return train_emb, val_emb, test_emb


def split_holdout_fold(n, fold, seed=0, val_frac=0.10):
    """Nested-pretraining split: the downstream evaluation's test fold `fold` (step_f15_unified_eval.kfold: numpy
    RandomState(seed) permutation, test = perm[fold::5]) becomes the pretraining hold-out, so that no evaluation embryo was
    seen (not even unlabelled) by the encoder that encodes it; the remaining 80 % are split 90/10 into train/val exactly like
    split_three_way.  -> work/f12d_nested_f{fold}_s{seed}"""
    perm = np.random.RandomState(seed).permutation(n)
    test_np = perm[fold::5]
    test_emb = torch.from_numpy(test_np.copy()).long()
    tr_all = torch.from_numpy(np.setdiff1d(perm, test_np)).long()
    g = torch.Generator().manual_seed(seed + 42)
    p2 = tr_all[torch.randperm(len(tr_all), generator=g)]
    n_val = max(1, int(round(len(tr_all) * val_frac)))
    val_emb = p2[:n_val].sort().values
    train_emb = p2[n_val:].sort().values
    return train_emb, val_emb, test_emb


def split_for(args, n):
    return split_holdout_fold(n, args.holdout_fold) if getattr(args, "holdout_fold", -1) >= 0 else split_three_way(n, seed=0, val_frac=0.10)


# ============================== model ==================================================
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = torch.empty((x.shape[0],) + (1,) * (x.ndim - 1), dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * mask.div(keep)


class Block(nn.Module):
    def __init__(self, dim, heads, drop=0.0, drop_path=0.0):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(drop),
            nn.Linear(4 * dim, dim), nn.Dropout(drop),
        )
        self.dp1 = DropPath(drop_path)
        self.dp2 = DropPath(drop_path)

    def forward(self, x, kpm=None):
        h, _ = self.attn(self.n1(x), self.n1(x), self.n1(x), need_weights=False, key_padding_mask=kpm)
        x = x + self.dp1(h)
        return x + self.dp2(self.ff(self.n2(x)))


class PhysTubeMAE(nn.Module):
    def __init__(self, dim=256, depth=6, heads=4, ddim=128, ddepth=3, drop=0.05, drop_path=0.15, aux_phys=False):
        super().__init__()
        self.dim, self.aux_phys = dim, aux_phys
        self.embed = nn.Linear(C * TP * P * P, dim)
        self.pos = nn.Parameter(torch.zeros(1, NT * NS, dim))
        dpr = [drop_path * i / max(1, depth - 1) for i in range(depth)]
        self.enc = nn.ModuleList([Block(dim, heads, drop=drop, drop_path=dpr[i]) for i in range(depth)])
        self.enc_n = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, ddim)
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, dim))
        self.dpos = nn.Parameter(torch.zeros(1, NT * NS, ddim))
        self.dec = nn.ModuleList([Block(ddim, max(2, ddim // 32), drop=drop, drop_path=0.0) for _ in range(ddepth)])
        self.dec_n = nn.LayerNorm(ddim)
        self.head = nn.Linear(ddim, C * TP * P * P)
        self.phys_head = nn.Linear(dim, 1 + C) if aux_phys else None     # 1 motion activity + 7 Brenner focus profile
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.dpos, std=0.02)
        nn.init.normal_(self.mask_tok, std=0.02)

    def encode(self, x, keep=None):
        """Visible-token encoder features: (B, nv, dim) when every sample shows the same number of tokens (the usual
        case and the only one the downstream readers use, B=1), else (sum_nv, dim) sample-major."""
        z, layout = self._encode(x, keep)
        return z[layout] if layout is not None else z

    def _encode(self, x, keep=None):
        """-> (features, layout): features (B, nv, dim), or (B, nv_max, dim) zero-padded when the samples show different
        numbers of tokens; layout (B, nv_max) then marks the real slots (None otherwise)."""
        B = x.shape[0]
        t = self.embed(to_tokens(x)) + self.pos
        layout = None
        if keep is not None:
            nv = keep.view(B, -1).sum(1)
            if bool((nv == nv[0]).all()):                                  # every sample shows the same number of tokens
                t = t[keep].view(B, -1, t.shape[-1])
            else:
                # unequal counts (--cut-hours: embryos keep different numbers of real tubelets): gather into a padded
                # (B, nv_max, dim) layout; padded slots are masked out of attention, so every real token attends to
                # exactly the keys it would attend to alone.  layout (B, nv_max) marks the real slots.
                layout = torch.arange(int(nv.max()), device=t.device)[None, :] < nv[:, None]
                tp = torch.zeros(B, layout.shape[1], t.shape[-1], device=t.device, dtype=t.dtype)
                tp[layout] = t[keep]                                       # sample-major, position order within a sample
                kpm = ~layout
                for b in self.enc:
                    tp = b(tp, kpm)
                return self.enc_n(tp), layout
        for b in self.enc:
            t = b(t)
        return self.enc_n(t), layout

    def forward(self, x, keep, return_aux=False):
        z, layout = self._encode(x, keep)                                  # (B, nv, dim) | (B, nv_max, dim) padded
        B = x.shape[0]
        nv = z.shape[1]
        z_flat = z.reshape(-1, self.dim) if layout is None else z[layout]  # (sum_nv, dim), sample-major
        aux_pred = None
        if return_aux and self.phys_head is not None:
            # Mean visible token features per temporal tubelet (only for tubelets with >= 1 visible token)
            keep_3d = keep.view(B, NT, NS)
            # Scatter visible z back to (B, NT*NS, dim)
            z_full = torch.zeros(B, NT * NS, self.dim, device=z.device, dtype=z.dtype)
            z_full[keep] = z_flat
            z_3d = z_full.view(B, NT, NS, self.dim)
            cnt = keep_3d.sum(2, keepdim=True).clamp(min=1).to(z.dtype)
            z_t = z_3d.sum(2) / cnt                                       # (B, NT, dim)
            aux_pred = self.phys_head(z_t)                                # (B, NT, 1+C)
        order = torch.argsort((~keep).int(), dim=1, stable=True)
        if layout is None:
            full = torch.cat([z, self.mask_tok.expand(B, NT * NS - nv, -1).to(z.dtype)], 1)
        else:
            # samples showing fewer tokens: their free slots must behave as mask tokens for the masked positions
            z2 = torch.where(layout[:, :, None], z, self.mask_tok.to(z.dtype))
            full = torch.cat([z2, self.mask_tok.expand(B, NT * NS - nv, -1).to(z.dtype)], 1)
        d = self.proj(full) + self.dpos[0][order]
        for b in self.dec:
            d = b(d)
        out = self.head(self.dec_n(d))
        back = torch.argsort(order, dim=1)
        out = out.gather(1, back[:, :, None].expand(-1, -1, out.shape[-1]))
        return (out, aux_pred) if return_aux else out


# ============================== biophysical self-supervised targets & losses ===========
def compute_phys_targets(x, valid=None):
    """Self-supervised per-tubelet physical targets computed directly from 7-plane brightfield video x (B,C,T,S,S):
      - col 0   : central 64x64 frame-to-frame motion activity (log-scaled, standardised per video)
      - col 1..7: central 64x64 Brenner focus sharpness distribution across the 7 focal planes (sums to 1)
    Zero labels required; directly encodes L1/L2 axial defocus + L3 cytoplasmic activity.
    valid (B, NT): real-frame tubelets (--cut-hours); the activity is standardised over them only."""
    with torch.no_grad():
        B = x.shape[0]
        q0, q1 = S // 4, 3 * S // 4
        xc = x[:, :, :, q0:q1, q0:q1].float()                             # (B, C, T, S/2, S/2)
        # 1) Motion activity per frame: RMS of temporal difference across frames
        dt = torch.zeros_like(xc)
        dt[:, :, 1:] = xc[:, :, 1:] - xc[:, :, :-1]
        dt[:, :, 0] = dt[:, :, 1]
        act_fr = torch.sqrt((dt * dt).mean(dim=(1, 3, 4)).clamp(min=1e-8))  # (B, T)
        act_tok = act_fr.view(B, NT, TP).mean(2)                          # (B, NT)
        if valid is None:
            act_tok = (act_tok - act_tok.mean(1, keepdim=True)) / act_tok.std(1, keepdim=True).clamp(min=1e-4)
        else:
            v = valid.float()
            cnt = v.sum(1, keepdim=True).clamp(min=1.0)
            mu_a = (act_tok * v).sum(1, keepdim=True) / cnt
            sd_a = (((act_tok - mu_a) ** 2) * v).sum(1, keepdim=True).div(cnt).clamp(min=1e-8).sqrt()
            act_tok = (act_tok - mu_a) / sd_a.clamp(min=1e-4)
        # 2) Brenner axial focus distribution across the 7 focal planes (per tubelet)
        bren = ((xc[..., 2:] - xc[..., :-2]) ** 2).mean(dim=(3, 4))       # (B, C, T)
        bren_tok = bren.view(B, C, NT, TP).mean(3).permute(0, 2, 1)       # (B, NT, C)
        bren_prob = bren_tok / bren_tok.sum(2, keepdim=True).clamp(min=1e-6)
        return torch.cat([act_tok.unsqueeze(-1), bren_prob], dim=-1)      # (B, NT, 1+C)


def biophysical_losses(out, target, x, keep, lam_dt=0.0, lam_dz=0.0, lam_gxy=0.0, valid_tok=None, fr_ok=None):
    """Compute pixel MSE + optional 4-D biophysical derivative losses on masked regions.
    Visible tokens are pasted from ground truth before taking finite differences so unsupervised
    visible decoder outputs never pollute boundary derivatives.
    valid_tok / fr_ok (--cut-hours): zero-padded tubelets / frames are left out of every term, and the temporal
    derivative never straddles the end of the real sequence."""
    out_f = out.float()
    sel = ~keep if valid_tok is None else (~keep) & valid_tok              # tokens in the loss
    loss_pix = F.mse_loss(out_f[sel], target[sel]) if sel.any() else torch.zeros((), device=x.device)
    comps = {"pix": float(loss_pix.detach())}
    total = loss_pix
    if lam_dt == 0.0 and lam_dz == 0.0 and lam_gxy == 0.0:
        return total, comps

    rec_tok = torch.where(keep[:, :, None], target, out_f)
    rec = from_tokens(rec_tok)                                            # (B, C, T, S, S)
    m_pix = from_tokens(sel.float().unsqueeze(-1).expand_as(target)) > 0.5

    if lam_dt > 0.0:
        dt_p = rec[:, :, 1:] - rec[:, :, :-1]
        dt_g = x[:, :, 1:] - x[:, :, :-1]
        m_dt = m_pix[:, :, 1:] | m_pix[:, :, :-1]
        if fr_ok is not None:
            m_dt = m_dt & (fr_ok[:, :, 1:] > 0) & (fr_ok[:, :, :-1] > 0)
        l_dt = ((dt_p - dt_g)[m_dt] ** 2).mean() if m_dt.any() else torch.zeros((), device=x.device)
        total = total + lam_dt * l_dt
        comps["dt"] = float(l_dt.detach())

    if lam_dz > 0.0:
        dz1_p, dz1_g = rec[:, 1:] - rec[:, :-1], x[:, 1:] - x[:, :-1]
        dz2_p = rec[:, 2:] - 2.0 * rec[:, 1:-1] + rec[:, :-2]
        dz2_g = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
        m_z1, m_z2 = m_pix[:, 1:], m_pix[:, 1:-1]
        l_dz1 = ((dz1_p - dz1_g)[m_z1] ** 2).mean() if m_z1.any() else torch.zeros((), device=x.device)
        l_dz2 = ((dz2_p - dz2_g)[m_z2] ** 2).mean() if m_z2.any() else torch.zeros((), device=x.device)
        l_dz = 0.5 * l_dz1 + 0.5 * l_dz2
        total = total + lam_dz * l_dz
        comps["dz"] = float(l_dz.detach())

    if lam_gxy > 0.0:
        gx_p, gx_g = rec[..., 1:] - rec[..., :-1], x[..., 1:] - x[..., :-1]
        gy_p, gy_g = rec[..., 1:, :] - rec[..., :-1, :], x[..., 1:, :] - x[..., :-1, :]
        m_gx = m_pix[..., 1:] | m_pix[..., :-1]
        m_gy = m_pix[..., 1:, :] | m_pix[..., :-1, :]
        l_gx = ((gx_p - gx_g)[m_gx] ** 2).mean() if m_gx.any() else torch.zeros((), device=x.device)
        l_gy = ((gy_p - gy_g)[m_gy] ** 2).mean() if m_gy.any() else torch.zeros((), device=x.device)
        l_gxy = 0.5 * l_gx + 0.5 * l_gy
        total = total + lam_gxy * l_gxy
        comps["gxy"] = float(l_gxy.detach())

    return total, comps


def phys_eval_metrics(rec, x, m_pix):
    """Evaluate 4-D biophysical fidelity on masked regions:
      - dt_psnr, dt_corr : temporal derivative fidelity (persistence has dt=0 -> corr=0)
      - dz_psnr          : 7-plane TIE axial defocus gradient fidelity
      - gxy_psnr         : spatial sharpness gradient fidelity
      - focus_mae        : Brenner peak focal-plane index MAE (in planes, 1 plane = 15 um)"""
    with torch.no_grad():
        dt_p, dt_g = rec[:, :, 1:] - rec[:, :, :-1], x[:, :, 1:] - x[:, :, :-1]
        m_dt = m_pix[:, :, 1:] | m_pix[:, :, :-1]
        a_dt, b_dt = dt_p[m_dt], dt_g[m_dt]
        dt_psnr = float(-10 * torch.log10(F.mse_loss(a_dt, b_dt) + 1e-12))
        ac, bc = a_dt - a_dt.mean(), b_dt - b_dt.mean()
        denom = (ac.norm() * bc.norm()).clamp(min=1e-8)
        dt_corr = float((ac * bc).sum() / denom) if float(a_dt.std()) > 1e-7 else 0.0

        dz_p, dz_g = rec[:, 1:] - rec[:, :-1], x[:, 1:] - x[:, :-1]
        m_z = m_pix[:, 1:]
        dz_psnr = float(-10 * torch.log10(F.mse_loss(dz_p[m_z], dz_g[m_z]) + 1e-12))

        gx_p, gx_g = rec[..., 1:] - rec[..., :-1], x[..., 1:] - x[..., :-1]
        gy_p, gy_g = rec[..., 1:, :] - rec[..., :-1, :], x[..., 1:, :] - x[..., :-1, :]
        m_gx = m_pix[..., 1:] | m_pix[..., :-1]
        m_gy = m_pix[..., 1:, :] | m_pix[..., :-1, :]
        gxy_mse = 0.5 * F.mse_loss(gx_p[m_gx], gx_g[m_gx]) + 0.5 * F.mse_loss(gy_p[m_gy], gy_g[m_gy])
        gxy_psnr = float(-10 * torch.log10(gxy_mse + 1e-12))

        # Brenner focus peak plane (on masked temporal frames, central 64x64)
        q0, q1 = S // 4, 3 * S // 4
        bp = ((rec[:, :, :, q0:q1, q0 + 2:q1] - rec[:, :, :, q0:q1, q0:q1 - 2]) ** 2).mean(dim=(3, 4))  # (B, C, T)
        bg = ((x[:, :, :, q0:q1, q0 + 2:q1] - x[:, :, :, q0:q1, q0:q1 - 2]) ** 2).mean(dim=(3, 4))
        z_grid = torch.arange(C, device=x.device, dtype=torch.float32)[None, :, None]
        zp = (bp * z_grid).sum(1) / bp.sum(1).clamp(min=1e-8)              # (B, T) soft focus centroid in planes
        zg = (bg * z_grid).sum(1) / bg.sum(1).clamp(min=1e-8)
        m_t = m_pix[:, 0].any(dim=(2, 3))                                 # (B, T) masked frames
        focus_mae = float((zp[m_t] - zg[m_t]).abs().mean()) if m_t.any() else float("nan")
        return dict(dt_psnr=dt_psnr, dt_corr=dt_corr, dz_psnr=dz_psnr, gxy_psnr=gxy_psnr, focus_mae=focus_mae)


# ============================== data + GPU dish-breaking augmentation ==================
def frame_ok(n_fr, B, dev):
    """(B, 1, T, 1, 1) float mask of REAL frames per sample (1 for frame index < n_fr[b], 0 for zero padding)."""
    m = torch.zeros(B, 1, T, 1, 1, device=dev)
    for b, nf in enumerate(n_fr):
        m[b, :, :int(nf)] = 1.0
    return m


def masked_stats(x, m):
    """Per-sample mean / std over the elements selected by m (population std); m broadcasts onto x, e.g. (B,1,T,1,1)."""
    w = m.expand_as(x).to(x.dtype)
    cnt = w.sum(dim=(1, 2, 3, 4), keepdim=True)
    mu = (x * w).sum(dim=(1, 2, 3, 4), keepdim=True) / cnt
    sd = (((x - mu) ** 2) * w).sum(dim=(1, 2, 3, 4), keepdim=True).div(cnt).clamp(min=1e-12).sqrt()
    return mu, sd


def cut_masks(hours, cut_hours):
    """Per-tubelet visibility for --cut-hours, the SAME rule as step_f14.encode_strict_H: tubelet nt is valid when
    hours[2*nt] is finite and <= cut_hours, tubelet 0 always is.  Returns valid (N, NT) bool and n_fr (N,) = frames
    up to the end of the last valid tubelet (everything beyond is zero padding)."""
    hours = np.asarray(hours, dtype=np.float64)
    t_tok = np.arange(NT) * TP
    vis = np.isfinite(hours[:, t_tok]) & (hours[:, t_tok] <= cut_hours)
    vis[:, 0] = True
    last = np.array([int(np.nonzero(v)[0][-1]) for v in vis])
    return torch.from_numpy(vis), (last + 1) * TP


class Videos:
    """Fast reader backed by step_f12_cache.py memmap. Precomputes/caches per-embryo (p0.5, p99.5)
    once in work/f12/p05_995.npz so training never blocks on 5.5M-element CPU np.percentile()."""

    def __init__(self, limit=0):
        self.meta = dict(np.load(os.path.join(WORK, "meta.npz")))
        n = len(self.meta["vids"])
        self.x = np.memmap(os.path.join(WORK, "x128.npy"), dtype=np.uint8, mode="r", shape=(n, C, T, S, S))
        self.valid = np.memmap(os.path.join(WORK, "valid.npy"), dtype=bool, mode="r", shape=(n, C, T))
        if limit:
            n = min(limit, n)
            self.x, self.valid = self.x[:n], self.valid[:n]
            self.meta = {k: np.asarray(v)[:n] if np.asarray(v).ndim else np.asarray(v) for k, v in self.meta.items()}
        self.lo, self.hi = self._load_or_build_pct(n, is_subset=bool(limit))

    def _load_or_build_pct(self, n, is_subset=False):
        cache_p = os.path.join(WORK, "p05_995.npz")
        if not is_subset and os.path.exists(cache_p):
            z = np.load(cache_p)
            if len(z["lo"]) == n:
                return z["lo"].astype(np.float32), z["hi"].astype(np.float32)
        lo = np.empty(n, np.float32)
        hi = np.empty(n, np.float32)
        for i in range(n):
            # Exact same 0.5 / 99.5 percentiles on uint8 histogram (100x faster than float32 sort!)
            h = np.bincount(self.x[i].ravel(), minlength=256).cumsum()
            tot = h[-1]
            lo[i] = np.searchsorted(h, 0.005 * tot) / 255.0
            hi[i] = np.searchsorted(h, 0.995 * tot) / 255.0
        if not is_subset:
            try:
                tmp_p = f"{cache_p}.{os.getpid()}.tmp.npz"
                np.savez(tmp_p, lo=lo, hi=hi)
                os.replace(tmp_p, cache_p)
            except Exception:
                pass
        return lo, hi

    def __len__(self):
        return len(self.meta["vids"])

    def get_batch_gpu(self, idx, dev, aug=False, strong_aug=True, single_plane=False, n_fr=None):
        """Load batch of uint8 videos, transfer to GPU (~5 ms), normalise + optional GPU strong_aug.
        If single_plane=True, replaces all 7 focal planes with the central F0 plane (channel 3) replicated 7x
        for controlled 1-plane vs 7-plane Z-stack ablation.
        If n_fr (frames kept per sample) is given, frames >= n_fr are zero-padded BEFORE any statistic and the
        augmentation normalisation / standardisation use the kept prefix only -- exactly the view of
        step_f14.encode_strict_H (--cut-hours pretraining)."""
        arr = np.stack([self.x[int(i)] for i in idx], axis=0)                  # (B, C, T, S, S) uint8
        if single_plane:
            arr = np.broadcast_to(arr[:, 3:4], arr.shape).copy()
        lo = torch.tensor([self.lo[int(i)] for i in idx], device=dev, dtype=torch.float32)[:, None, None, None, None]
        hi = torch.tensor([self.hi[int(i)] for i in idx], device=dev, dtype=torch.float32)[:, None, None, None, None]
        x = torch.from_numpy(arr).to(dev, non_blocking=True).float().div_(255.0)
        x = (x - lo) / (hi - lo).clamp(min=1e-6)
        fr_ok = None if n_fr is None else frame_ok(n_fr, x.shape[0], dev)
        if fr_ok is not None:
            x = x * fr_ok
        if aug:
            x = gpu_augment(x, strong_aug=strong_aug, fr_ok=fr_ok)
        if fr_ok is None:
            mu = x.mean(dim=(1, 2, 3, 4), keepdim=True)
            sd = x.std(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1e-6)
            return (x - mu) / sd
        x = x * fr_ok                                                              # drop noise/drift on padded frames
        mu, sd = masked_stats(x, fr_ok)
        return ((x - mu) / sd) * fr_ok                                             # padded frames == 0 == the kept-prefix mean

    def get(self, i, aug=False, strong_aug=True):
        return self.get_batch_gpu([i], torch.device("cpu"), aug=aug, strong_aug=strong_aug)[0]


def gpu_augment(x, strong_aug=True, fr_ok=None):
    """Vectorised per-sample spatiotemporal augmentation on GPU, x (B, C, T, S, S).
    fr_ok (B,1,T,1,1): real-frame mask; the radiometric normalisation then uses the real frames only."""
    B = x.shape[0]
    dev = x.device
    out = []
    for b in range(B):
        v = x[b]                                                               # (C, T, S, S)
        if np.random.rand() < 0.5:
            v = v.flip(-1)
        if strong_aug and np.random.rand() < 0.5:
            v = v.flip(-2)
        k = np.random.randint(4)
        if k:
            v = torch.rot90(v, k, dims=(-2, -1))
        out.append(v)
    x = torch.stack(out, dim=0)
    if strong_aug:
        # Per-sample shared affine (scale + translation) applied identically across all 7 planes x 48 frames
        sc = torch.empty(B, device=dev).uniform_(0.92, 1.08)
        tx = torch.empty(B, device=dev).uniform_(-6.0, 6.0) * (2.0 / S)
        ty = torch.empty(B, device=dev).uniform_(-6.0, 6.0) * (2.0 / S)
        z0 = torch.zeros(B, device=dev)
        theta = torch.stack([torch.stack([sc, z0, tx], -1), torch.stack([z0, sc, ty], -1)], 1)  # (B, 2, 3)
        grid = F.affine_grid(theta, (B, 1, S, S), align_corners=False)
        x = F.grid_sample(x.reshape(B, C * T, S, S), grid, mode="bilinear", padding_mode="border",
                          align_corners=False).view(B, C, T, S, S)
        # Radiometric + temporal-drift jitter + light readout noise
        if fr_ok is None:
            mu = x.mean(dim=(1, 2, 3, 4), keepdim=True)
            sd = x.std(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1e-6)
        else:
            mu, sd = masked_stats(x, fr_ok)
        x = (x - mu) / sd
        contrast = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(0.85, 1.15)
        bias = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(-0.15, 0.15)
        drift = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(-0.18, 0.18) * \
            torch.linspace(-1.0, 1.0, T, device=dev)[None, None, :, None, None]
        x = x * contrast + bias + drift + 0.03 * torch.randn_like(x)
    return x


def make_keep(B, kind, device, ratio=0.9, kmin=3, kmax=NT // 2, fixed_k=None, rng_torch=None, valid=None):
    """valid (B, NT) bool: tubelets holding real frames (--cut-hours).  Visible tokens are restricted to them; a
    causal prefix is capped at each sample's last valid tubelet so it never reveals zero padding."""
    keep = torch.zeros(B, NT, NS, dtype=torch.bool, device=device)
    if kind == "tube":
        ns_vis = max(1, int(round((1 - ratio) * NS)))
        r = torch.rand(B, NS, device=device, generator=rng_torch) if rng_torch is not None else torch.rand(B, NS, device=device)
        idx = r.argsort(1)[:, :ns_vis]
        keep.scatter_(2, idx[:, None, :].expand(-1, NT, -1), True)
    elif valid is None:
        kt = fixed_k if fixed_k is not None else int(np.random.randint(kmin, kmax + 1))
        keep[:, :kt] = True
    else:
        kt = fixed_k if fixed_k is not None else int(np.random.randint(kmin, kmax + 1))
        # always leave >= 1 real tubelet to predict (and >= 1 visible) when the sample has >= 2 real tubelets
        kt_b = torch.full((B,), kt, device=device, dtype=torch.long).minimum((valid.sum(1) - 1).clamp(min=1))
        pre = (torch.arange(NT, device=device)[None, :] < kt_b[:, None])[:, :, None].expand(-1, -1, NS)
        keep.copy_(pre)
    if valid is not None:
        keep &= valid[:, :, None]
    return keep.view(B, NT * NS)


def psnr(a, b):
    return float(-10 * torch.log10(F.mse_loss(a, b) + 1e-12))


def nearest_visible_copy(x, keep):
    B = x.shape[0]
    tok = to_tokens(x).view(B, NT, NS, -1)
    vis = keep.view(B, NT, NS)[:, 0]
    g = torch.stack(torch.meshgrid(torch.arange(HG, device=x.device), torch.arange(HG, device=x.device),
                                   indexing="ij")).reshape(2, -1).T.float()
    dist_m = torch.cdist(g, g) + (~vis).float()[:, None, :] * 1e6
    near = dist_m.argmin(2)
    return tok.gather(2, near[:, None, :, None].expand(-1, NT, -1, tok.shape[-1])).view(B, NT * NS, -1)


def extrapolate(x, k):
    last, prev = x[:, :, k - 1], x[:, :, k - 2]
    pers, lin = x.clone(), x.clone()
    for t in range(k, T):
        pers[:, :, t] = last
        lin[:, :, t] = (last + (t - (k - 1)) * (last - prev).clamp(-1, 1)).clamp(-4, 4)
    return pers, lin


# ============================== validation helper ======================================
def quick_val(raw_model, vid, val_idx, dev, single_plane=False, valid=None, n_fr=None):
    """Deterministic inner validation on val_emb (56 embryos) -> (psnr_tube, psnr_c12, dz_psnr, gxy_psnr).
    valid / n_fr (--cut-hours): zero-padded tubelets are neither visible nor scored."""
    was_train = raw_model.training
    raw_model.eval()
    g_rng = torch.Generator(device=dev).manual_seed(999)
    p_tube, p_c12, p_dz, p_gxy = [], [], [], []

    def sel_of(k, vb):
        return ~k if vb is None else (~k) & vb[:, :, None].expand(-1, -1, NS).reshape(B, -1)

    with torch.no_grad():
        for s in range(0, len(val_idx), 8):
            idx = [int(i) for i in val_idx[s:s + 8]]
            vb = None if valid is None else valid[idx].to(dev)
            x = vid.get_batch_gpu(idx, dev, aug=False, single_plane=single_plane,
                                  n_fr=None if n_fr is None else [int(n_fr[i]) for i in idx])
            B = x.shape[0]
            target = to_tokens(x)
            kt = make_keep(B, "tube", dev, rng_torch=g_rng, valid=vb)
            out_t = raw_model(x, kt).float()
            s_t = sel_of(kt, vb)
            p_tube.append(psnr(out_t[s_t], target[s_t]) if s_t.any() else float("nan"))

            kc = make_keep(B, "causal", dev, fixed_k=12 // TP, valid=vb)
            out_c = raw_model(x, kc).float()
            s_c = sel_of(kc, vb)
            p_c12.append(psnr(out_c[s_c], target[s_c]) if s_c.any() else float("nan"))
            rec_c = from_tokens(torch.where(kc[:, :, None], target, out_c))
            m_pix = from_tokens(s_c.float().unsqueeze(-1).expand_as(target)) > 0.5
            pm = phys_eval_metrics(rec_c, x, m_pix)
            p_dz.append(pm["dz_psnr"])
            p_gxy.append(pm["gxy_psnr"])
    if was_train:
        raw_model.train()
    return (float(np.nanmean(p_tube)), float(np.nanmean(p_c12)), float(np.nanmean(p_dz)), float(np.nanmean(p_gxy)))


# ============================== training ===============================================
def train(args):
    rank, world, local = (int(os.environ.get(k, 0)) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    dist.init_process_group("nccl") if world > 1 else None
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    vid = Videos()
    N = len(vid)
    train_emb, val_emb, test_emb = split_for(args, N)
    pool = train_emb.numpy()
    # --cut-hours: the encoder is never shown a frame later than cut_hours (per-embryo rule of f14.encode_strict_H)
    valid_all, n_fr_all = (None, None) if args.cut_hours <= 0 else cut_masks(vid.meta["hours"], args.cut_hours)

    cfg = dict(dim=args.dim, depth=args.depth, heads=args.heads, ddim=args.ddim, ddepth=args.ddepth,
               drop=args.drop, drop_path=args.drop_path, aux_phys=bool(args.lam_aux > 0))
    torch.manual_seed(1234 + args.seed * 100)                              # reproducible model init across seeds
    model = PhysTubeMAE(**cfg).to(dev)
    if world > 1:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local])
    raw = model.module if world > 1 else model

    ck_last = os.path.join(OUT, "mae_last.pt")
    ck_best = os.path.join(OUT, "mae_best.pt")
    snap = {s.strip() for s in args.snapshot_steps.split(",") if s.strip()}
    step0, best_score = 0, -1e9
    if os.path.exists(ck_last) and not args.fresh:
        st = torch.load(ck_last, map_location=dev)
        raw.load_state_dict(st["model"])
        step0 = int(st["step"])
        best_score = float(st.get("best_score", -1e9))

    opt = torch.optim.AdamW(raw.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    rows = pool[rank::world]
    if rank == 0:
        n_par = sum(p.numel() for p in raw.parameters()) / 1e6
        cut_s = ""
        if valid_all is not None:
            nv = valid_all[train_emb].sum(1).numpy()
            cut_s = (f" | cut_hours={args.cut_hours:g}: real tubelets per train embryo min/med/max "
                     f"{nv.min()}/{int(np.median(nv))}/{nv.max()} (of {NT})")
        print(f"[f12b] split train={len(train_emb)} val={len(val_emb)} test={len(test_emb)} | {n_par:.2f}M params | "
              f"seed={args.seed} single_plane={args.single_plane} | "
              f"lam(dt={args.lam_dt}, dz={args.lam_dz}, gxy={args.lam_gxy}, aux={args.lam_aux}) | "
              f"strong_aug={args.strong_aug} wd={args.wd} dp={args.drop_path}{cut_s} -> {OUT}", flush=True)
        if args.fresh:
            for fn in ("train_log.txt", "val_log.txt"):
                p = os.path.join(OUT, fn)
                if os.path.exists(p):
                    os.remove(p)

    rng = np.random.default_rng(1000 + args.seed * 100 + rank)
    np.random.seed(2000 + args.seed * 100 + rank)
    torch.manual_seed(1234 + args.seed * 100 + rank)
    model.train()
    t0, run = time.time(), float("nan")
    for step in range(step0, args.steps):
        w = min(1.0, (step + 1) / args.warmup)
        lr = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / args.steps))) * w
        for g in opt.param_groups:
            g["lr"] = lr
        idx = rng.choice(rows, args.bs)
        vb, vtok, fr_ok = None, None, None
        if valid_all is not None:
            idx_l = [int(i) for i in idx]
            vb = valid_all[idx_l].to(dev)
            nfr = [int(n_fr_all[i]) for i in idx_l]
            vtok = vb[:, :, None].expand(-1, -1, NS).reshape(args.bs, -1)
            fr_ok = frame_ok(nfr, args.bs, dev)
        else:
            nfr = None
        x = vid.get_batch_gpu(idx, dev, aug=True, strong_aug=args.strong_aug, single_plane=args.single_plane, n_fr=nfr)
        keep = make_keep(args.bs, "tube" if rng.random() < 0.5 else "causal", dev, valid=vb)
        target = to_tokens(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.lam_aux > 0:
                out, aux_pred = model(x, keep, return_aux=True)
            else:
                out = model(x, keep)
                aux_pred = None
        eff_dz = 0.0 if args.single_plane else args.lam_dz
        loss, comps = biophysical_losses(out, target, x, keep, lam_dt=args.lam_dt, lam_dz=eff_dz, lam_gxy=args.lam_gxy,
                                         valid_tok=vtok, fr_ok=fr_ok)
        if args.lam_aux > 0 and aux_pred is not None:
            ptgt = compute_phys_targets(x, valid=vb)                     # (B, NT, 1+C)
            vis_t = keep.view(args.bs, NT, NS).any(2)                     # (B, NT) tubelets with visible tokens
            l_act = F.mse_loss(aux_pred[..., 0].float()[vis_t], ptgt[..., 0][vis_t])
            if args.single_plane:
                # Keep focus head in DDP graph with tiny 0-weight regulariser to avoid unused-param error
                l_foc = 0.0 * F.kl_div(F.log_softmax(aux_pred[..., 1:].float()[vis_t], dim=-1),
                                       ptgt[..., 1:][vis_t], reduction="batchmean")
            else:
                l_foc = F.kl_div(F.log_softmax(aux_pred[..., 1:].float()[vis_t], dim=-1),
                                 ptgt[..., 1:][vis_t], reduction="batchmean")
            l_aux = l_act + l_foc
            loss = loss + args.lam_aux * l_aux
            comps["aux"] = float(l_aux.detach())

        real = loss.requires_grad
        if not real:
            # (--cut-hours) nothing left to predict in this batch; a zero backward through the DDP forward keeps ranks in sync
            loss = out.float().sum() * 0.0
            if aux_pred is not None:
                loss = loss + aux_pred.float().sum() * 0.0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if real:
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
            opt.step()
            run = float(loss) if math.isnan(run) else 0.98 * run + 0.02 * float(loss)

        if rank == 0 and (step + 1) % args.log == 0:
            cstr = " ".join(f"{k}={v:.3f}" for k, v in comps.items())
            print(f"[f12b] step {step+1}/{args.steps}  loss {run:.4f} ({cstr})  lr {lr:.2e}  "
                  f"{(time.time()-t0)/(step+1-step0):.2f} s/step", flush=True)
            with open(os.path.join(OUT, "train_log.txt"), "a") as f:
                f.write(f"{step+1} {run:.6f} {lr:.6e} {comps.get('pix',0):.6f}\n")

        if (step + 1) % args.val_every == 0 or (step + 1) == args.steps:
            if rank == 0:
                vt, vc12, vdz, vgxy = quick_val(raw, vid, val_emb, dev, single_plane=args.single_plane,
                                                valid=valid_all, n_fr=n_fr_all)
                vscore = vc12 + 0.5 * vt
                is_best = vscore > best_score
                if is_best:
                    best_score = vscore
                meta_ck = dict(model=raw.state_dict(), step=step + 1, cfg=cfg, holdout=True,
                               seed=args.seed, single_plane=bool(args.single_plane), cut_hours=float(args.cut_hours),
                               train_n=int(len(train_emb)), val_n=int(len(val_emb)), test_n=int(len(test_emb)),
                               best_score=best_score, val_tube=vt, val_c12=vc12,
                               lam=dict(dt=args.lam_dt, dz=eff_dz, gxy=args.lam_gxy, aux=args.lam_aux))
                torch.save(meta_ck, ck_last)
                if str(step + 1) in snap:
                    torch.save(meta_ck, os.path.join(OUT, f"mae_{step+1}.pt"))
                if is_best:
                    torch.save(meta_ck, ck_best)
                print(f"[f12b-val] step {step+1:5d} | val56 tube={vt:.2f} c12={vc12:.2f} dz={vdz:.2f} gxy={vgxy:.2f} dB"
                      f"{'  *BEST*' if is_best else ''}", flush=True)
                with open(os.path.join(OUT, "val_log.txt"), "a") as f:
                    f.write(f"{step+1} {run:.6f} {vt:.4f} {vc12:.4f} {vdz:.4f} {vgxy:.4f}\n")
            if world > 1:
                dist.barrier()

    if world > 1:
        dist.destroy_process_group()
    if rank == 0:
        print(f"[f12b] done: {args.steps} steps in {time.time()-t0:.0f}s | best_score={best_score:.3f} -> {ck_best}", flush=True)


# ============================== linear / nested-CV read-outs ===========================
def ridge(x, y, lam):
    xm, ym = x.mean(0), y.mean()
    xc, yc = x - xm, y - ym
    return torch.linalg.solve(xc.T @ xc + lam * torch.eye(x.shape[1], dtype=x.dtype), yc @ xc), xm, ym


def ridge_predict(m, x):
    w, xm, ym = m
    return (x - xm) @ w + ym


def logit_fit(z, y):
    a, b = torch.zeros((), dtype=torch.float64), torch.zeros((), dtype=torch.float64)
    z, y = z.double(), y.double()
    I2 = torch.eye(2, dtype=torch.float64)
    for _ in range(50):
        p = torch.sigmoid(a * z + b)
        W = p * (1 - p)
        g = torch.stack([((y - p) * z).sum(), (y - p).sum()])
        H = torch.stack([torch.stack([(W * z * z).sum(), (W * z).sum()]),
                         torch.stack([(W * z).sum(), W.sum()])])
        step = torch.linalg.solve(-H - 1e-9 * I2, -g)
        if not torch.isfinite(step).all() or float(step.abs().max()) > 50:
            break
        a, b = a + step[0], b + step[1]
    return float(a), float(b)


def auc(y, p):
    y, p = y.bool(), p.double()
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float("nan")
    r = p.argsort().argsort().double() + 1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _fit_pred_single(X_tr, y_tr, X_te, lam, logistic=False):
    mu = torch.nan_to_num(torch.nanmean(X_tr, dim=0))
    A = torch.where(torch.isnan(X_tr), mu[None, :], X_tr)
    B = torch.where(torch.isnan(X_te), mu[None, :], X_te)
    sd = A.std(0).clamp(min=1e-6)
    A, B = (A - mu) / sd, (B - mu) / sd
    m = ridge(A, y_tr, lam)
    z = ridge_predict(m, B)
    if logistic:
        a, b = logit_fit(ridge_predict(m, A), y_tr)
        z = torch.sigmoid(a * z + b)
    return z


def _select_lam_oof(X_tr, y_tr, logistic=False, lams=(1.0, 10.0, 100.0, 1000.0, 1e4), seed=3):
    n = len(y_tr)
    k_in = min(4, n)
    if k_in < 2:
        return 10.0, torch.full((n,), float(y_tr.mean()))
    folds = kfold(torch.arange(n), k_in, seed=seed)
    best_lam, best_score, best_oof = lams[0], -1e18, None
    for lam in lams:
        oof = torch.zeros(n)
        for itr, ite in folds:
            oof[ite] = _fit_pred_single(X_tr[itr], y_tr[itr], X_tr[ite], lam, logistic=logistic)
        sc = auc(y_tr, oof) if logistic else -float((oof - y_tr).abs().mean())
        if not math.isfinite(sc):
            sc = -1e18
        if sc > best_score:
            best_score, best_lam, best_oof = sc, lam, oof
    return best_lam, best_oof if best_oof is not None else torch.full((n,), float(y_tr.mean()))


def nested_cv_readout(X, y, k=5, logistic=False, seed=2):
    n = len(y)
    pred, chosen = torch.zeros(n), []
    for f_i, (tr, te) in enumerate(kfold(torch.arange(n), k, seed=seed)):
        lam, _ = _select_lam_oof(X[tr], y[tr], logistic=logistic, seed=seed + 10 + f_i)
        pred[te] = _fit_pred_single(X[tr], y[tr], X[te], lam, logistic=logistic)
        chosen.append(float(lam))
    return pred, chosen


def nested_cv_fusion(X_f, X_m, y, k=5, logistic=False, seed=2):
    n = len(y)
    pred, ws = torch.zeros(n), []
    grid = [i / 20.0 for i in range(21)]
    for f_i, (tr, te) in enumerate(kfold(torch.arange(n), k, seed=seed)):
        lam_f, oof_f = _select_lam_oof(X_f[tr], y[tr], logistic=logistic, seed=seed + 20 + f_i)
        lam_m, oof_m = _select_lam_oof(X_m[tr], y[tr], logistic=logistic, seed=seed + 40 + f_i)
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


# ============================== evaluation =============================================
def evaluate(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vid = Videos(args.limit if args.dry else 0)
    meta = vid.meta
    N = len(vid)
    if args.dry:
        cfg = dict(dim=args.dim, depth=args.depth, heads=args.heads, ddim=args.ddim, ddepth=args.ddepth,
                   drop=0.0, drop_path=0.0, aux_phys=bool(args.lam_aux > 0))
        model = PhysTubeMAE(**cfg).to(dev)
        ck_step, lam_info, single_plane = 0, {}, bool(args.single_plane)
    else:
        ck_path = os.path.join(OUT, args.ckpt)
        if not os.path.exists(ck_path):
            ck_path = os.path.join(OUT, "mae_last.pt")
        ck = torch.load(ck_path, map_location=dev)
        cfg = ck["cfg"]
        model = PhysTubeMAE(**cfg).to(dev)
        model.load_state_dict(ck["model"])
        ck_step = int(ck.get("step", 0))
        lam_info = ck.get("lam", {})
        single_plane = bool(ck.get("single_plane", args.single_plane))
    model.eval()
    train_emb, val_emb, test_emb = split_for(args, N)
    tr563 = torch.cat([train_emb, val_emb]).sort().values
    print(f"[f12b-eval] {N} embryos on {dev} | ckpt={args.ckpt} (step={ck_step}, single_plane={single_plane}) | "
          f"split={len(train_emb)}/{len(val_emb)}/{len(test_emb)} | lam={lam_info}", flush=True)

    summary = {
        "pretrain_holdout": True,
        "single_plane": single_plane,
        "pretrain_n": int(len(train_emb)),
        "val_n": int(len(val_emb)),
        "eval_recon_n": int(len(test_emb)),
        "ckpt": args.ckpt,
        "ckpt_step": ck_step,
        "n_params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "lam": lam_info,
    }

    # ---- 1. Reconstruction + 4-D Biophysical Fidelity on strictly unseen test_emb (n=141) ----
    examples = {}
    g_rng = torch.Generator(device=dev).manual_seed(2026)
    for kind, k in (("tube", 0), ("causal", 6), ("causal", 12), ("causal", 24)):
        acc = {k_: [] for k_ in ("model", "copy", "pers", "lin")}
        phys_m = {k_: [] for k_ in ("dt_psnr", "dt_corr", "dz_psnr", "gxy_psnr", "focus_mae")}
        phys_p = {k_: [] for k_ in ("dt_psnr", "dt_corr", "dz_psnr", "gxy_psnr", "focus_mae")}
        for s in range(0, len(test_emb), 8):
            idx = [int(i) for i in test_emb[s:s + 8]]
            x = vid.get_batch_gpu(idx, dev, aug=False, single_plane=single_plane)
            B = x.shape[0]
            keep = make_keep(B, kind, dev, fixed_k=(k // TP if kind == "causal" else None),
                             rng_torch=(g_rng if kind == "tube" else None))
            target = to_tokens(x)
            with torch.no_grad():
                out = model(x, keep).float()
            acc["model"].append(psnr(out[~keep], target[~keep]))
            rec = from_tokens(torch.where(keep[:, :, None], target, out))
            m_pix = from_tokens((~keep).float().unsqueeze(-1).expand_as(target)) > 0.5
            pm = phys_eval_metrics(rec, x, m_pix)
            for pk, pv in pm.items():
                phys_m[pk].append(pv)

            if kind == "tube":
                acc["copy"].append(psnr(nearest_visible_copy(x, keep)[~keep], target[~keep]))
            else:
                pers, lin = extrapolate(x, k)
                acc["pers"].append(psnr(to_tokens(pers)[~keep], target[~keep]))
                acc["lin"].append(psnr(to_tokens(lin)[~keep], target[~keep]))
                pp = phys_eval_metrics(pers, x, m_pix)
                for pk, pv in pp.items():
                    phys_p[pk].append(pv)
                if k == 12 and s == 0:
                    fr = [0, 11, 17, 23, 35, 47]
                    examples = dict(gt=x[:3, 3, fr].cpu().half().numpy(),
                                    pers=pers[:3, 3, fr].cpu().half().numpy(),
                                    model=rec[:3, 3, fr].cpu().half().numpy(),
                                    frames=np.array(fr), vids=np.array([str(meta["vids"][i]) for i in idx[:3]]))
        r = {k_: float(np.mean(v)) if v else float("nan") for k_, v in acc.items()}
        r["phys_model"] = {pk: float(np.nanmean(pv)) for pk, pv in phys_m.items()}
        if kind == "causal":
            r["phys_pers"] = {pk: float(np.nanmean(pv)) for pk, pv in phys_p.items()}
        summary[f"psnr_{kind}_{k}"] = r
        p_str = (f"dt={r['phys_model']['dt_psnr']:.2f}dB(r={r['phys_model']['dt_corr']:.2f}) "
                 f"dz={r['phys_model']['dz_psnr']:.2f}dB gxy={r['phys_model']['gxy_psnr']:.2f}dB "
                 f"foc={r['phys_model']['focus_mae']:.2f}pl")
        base_s = f"copy {r['copy']:.2f}" if kind == "tube" else f"pers {r['pers']:.2f} lin {r['lin']:.2f}"
        print(f"[f12b-eval] {kind:6s} k={k:2d} | PSNR {r['model']:.2f} dB ({base_s}) | {p_str}", flush=True)

    # ---- 2. Developmental age probe (5-fold CV AND strict unseen test141) ----
    hours = torch.as_tensor(meta["hours"], dtype=torch.float32)
    ph_s = torch.as_tensor(meta["phase_start_h"], dtype=torch.float32)
    ph_f = torch.as_tensor(meta["phase_start_f"], dtype=torch.float32) if "phase_start_f" in meta else ph_s
    feats, raws = [], []
    for s in range(0, N, 8):
        idx = list(range(s, min(N, s + 8)))
        x = vid.get_batch_gpu(idx, dev, aug=False, single_plane=single_plane)
        with torch.no_grad():
            z = model.encode(x).view(len(idx), NT, NS, -1).mean(2)
        r_p = F.adaptive_avg_pool3d(x, (NT, 4, 4)).permute(0, 2, 3, 4, 1).reshape(len(idx), NT, -1)
        feats.append(z.float().cpu())
        raws.append(r_p.cpu())
    feats, raws = torch.cat(feats), torch.cat(raws)
    t_tok = torch.arange(NT) * TP
    ok = torch.isfinite(hours[:, t_tok])
    emb = torch.nonzero(ok)[:, 0]
    y_age = hours[:, t_tok][ok]
    f2, r2 = feats[ok], raws[ok]
    pred_f, pred_r = torch.zeros_like(y_age), torch.zeros_like(y_age)
    for tr_e, te_e in kfold(torch.unique(emb), 5, seed=1):
        tr, te = torch.isin(emb, tr_e), torch.isin(emb, te_e)
        pred_f[te] = ridge_predict(ridge(f2[tr], y_age[tr], 10.0), f2[te])
        pred_r[te] = ridge_predict(ridge(r2[tr], y_age[tr], 10.0), r2[te])
    # Strict unseen test141 age probe (fit on tr563, test on test_emb)
    tr_m, te_m = torch.isin(emb, tr563), torch.isin(emb, test_emb)
    age_unseen_f = float((ridge_predict(ridge(f2[tr_m], y_age[tr_m], 10.0), f2[te_m]) - y_age[te_m]).abs().mean()) if te_m.any() else float("nan")
    age_unseen_r = float((ridge_predict(ridge(r2[tr_m], y_age[tr_m], 10.0), r2[te_m]) - y_age[te_m]).abs().mean()) if te_m.any() else float("nan")
    summary.update(
        age_mae_feature=float((pred_f - y_age).abs().mean()),
        age_mae_pixel=float((pred_r - y_age).abs().mean()),
        age_mae_unseen_feature=age_unseen_f,
        age_mae_unseen_pixel=age_unseen_r,
        age_sd=float(y_age.std()),
        age_n=int(len(y_age)),
    )
    print(f"[f12b-eval] age MAE 5-fold: feat {summary['age_mae_feature']:.2f} h vs pix {summary['age_mae_pixel']:.2f} h | "
          f"strict unseen141: feat {age_unseen_f:.2f} h vs pix {age_unseen_r:.2f} h", flush=True)

    # ---- 3. Clinical read-outs (nested-CV + late fusion, 48 h & 72 h) ----
    early48 = torch.isfinite(hours[:, t_tok]) & (hours[:, t_tok] <= 48.0); early48[:, 0] = True
    early72 = torch.isfinite(hours[:, t_tok]) & (hours[:, t_tok] <= 72.0); early72[:, 0] = True
    fe48 = (feats * early48.float()[:, :, None]).sum(1) / early48.float().sum(1, keepdim=True)
    fe72 = (feats * early72.float()[:, :, None]).sum(1) / early72.float().sum(1, keepdim=True)

    tb = ph_s[:, PHASES.index("tB")]
    reach = torch.isfinite(ph_f[:, PHASES.index("tB")])
    tb_known = reach & torch.isfinite(tb)
    culture = torch.as_tensor(meta["t_last"], dtype=torch.float32) if "t_last" in meta else torch.full((N,), 200.0)
    by112 = reach & (tb <= 112.0)
    cultured = culture >= 112.0
    morph = torch.stack([ph_s[:, PHASES.index(k)] for k in ("tPB2", "tPNa", "tPNf", "t2")], 1)
    morph_x = torch.cat([morph, torch.isnan(morph).float()], 1)
    morph_ok = torch.isfinite(morph).sum(1) >= 2
    gnum = {k: torch.as_tensor(np.array([{"A": 3, "B": 2, "C": 1}.get(str(v).strip(), np.nan) for v in meta[k]], np.float32))
            for k in ("TE", "ICM")}

    tasks = (
        ("tb", "time of blastocyst tB (h)", torch.where(tb_known, tb, torch.full_like(tb, 200.0)), tb_known, False),
        ("reach", "blastocyst by 112 h (1/0)", by112.float(), cultured, True),
        ("te", "TE grade (A3/B2/C1)", gnum["TE"], torch.isfinite(gnum["TE"]), False),
        ("icm", "ICM grade (A3/B2/C1)", gnum["ICM"], torch.isfinite(gnum["ICM"]), False),
    )
    metric = lambda yv, pv, logi: auc(yv, pv) if logi else float((pv - yv).abs().mean())
    res_tuned, res_72 = {}, {}
    for key, name, y_, sel, logi in tasks:
        s_all = torch.nonzero(sel).squeeze(1)
        s_both = torch.nonzero(sel & morph_ok).squeeze(1)
        if len(s_all) >= args.min_n:
            pf, lf = nested_cv_readout(fe48[s_all], y_[s_all], logistic=logi)
            td = dict(name=name, n=int(len(s_all)), feature=metric(y_[s_all], pf, logi), lam_feat_med=float(np.median(lf)))
            if len(s_both) >= args.min_n:
                pm, _ = nested_cv_readout(morph_x[s_both], y_[s_both], logistic=logi)
                pfuse, wf = nested_cv_fusion(fe48[s_both], morph_x[s_both], y_[s_both], logistic=logi)
                td.update(morpho=metric(y_[s_both], pm, logi), fusion=metric(y_[s_both], pfuse, logi), fusion_w_feat=wf)
            res_tuned[key] = td
            print(f"[f12b-eval] clinic 48h {key:5s} (n={len(s_all):3d}): feat {td['feature']:.3f}  "
                  f"morph {td.get('morpho', float('nan')):.3f}  fuse {td.get('fusion', float('nan')):.3f} "
                  f"(w={td.get('fusion_w_feat', float('nan')):.2f})", flush=True)
        sel72 = sel & ~(tb_known & (tb <= 72.0)) if key in ("tb", "reach") else sel
        s72 = torch.nonzero(sel72).squeeze(1)
        s72b = torch.nonzero(sel72 & morph_ok).squeeze(1)
        if len(s72) >= args.min_n:
            p72, _ = nested_cv_readout(fe72[s72], y_[s72], logistic=logi)
            d72 = {"name": name, "n": int(len(s72)), "feature": metric(y_[s72], p72, logi)}
            if len(s72b) >= args.min_n:
                p72f, w72f = nested_cv_fusion(fe72[s72b], morph_x[s72b], y_[s72b], logistic=logi)
                d72.update({"fusion": metric(y_[s72b], p72f, logi), "fusion_w_feat": w72f})
            res_72[key] = d72
    summary["clinic_tuned"] = res_tuned
    summary["clinic_72h"] = res_72

    tag = os.path.splitext(args.ckpt)[0] if args.ckpt != "mae_best.pt" else "eval"
    out_json = os.path.join(OUT, f"{tag}.json" if tag != "eval" else "eval.json")
    json.dump(summary, open(out_json, "w"), indent=1, default=float)
    if examples and tag == "eval":
        np.savez_compressed(os.path.join(OUT, "examples.npz"), **examples)
    if not args.dry and tag == "eval":
        np.savez_compressed(os.path.join(OUT, "feats.npz"), feats=feats.half().numpy(), vids=meta["vids"])
    print(f"[f12b-eval] wrote {out_json}", flush=True)
    return summary


def smoke():
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = PhysTubeMAE(dim=256, depth=6, heads=4, ddim=128, ddepth=3, drop=0.05, drop_path=0.15, aux_phys=True).to(dev)
    n_par = sum(p.numel() for p in m.parameters()) / 1e6
    for kind in ("tube", "causal"):
        x = torch.randn(2, C, T, S, S, device=dev)
        keep = make_keep(2, kind, dev)
        out, aux = m(x, keep, return_aux=True)
        loss, comps = biophysical_losses(out, to_tokens(x), x, keep, lam_dt=1.0, lam_dz=1.0, lam_gxy=0.5)
        ptgt = compute_phys_targets(x)
        vis_t = keep.view(2, NT, NS).any(2)
        l_aux = F.mse_loss(aux[..., 0][vis_t], ptgt[..., 0][vis_t]) + F.kl_div(
            F.log_softmax(aux[..., 1:][vis_t], dim=-1), ptgt[..., 1:][vis_t], reduction="batchmean")
        (loss + 0.2 * l_aux).backward()
        assert all(p.grad is not None for p in m.parameters()), f"missing grad on {kind}"
        rec = from_tokens(torch.where(keep[:, :, None], to_tokens(x), out.detach().float()))
        m_pix = from_tokens((~keep).float().unsqueeze(-1).expand_as(to_tokens(x))) > 0.5
        pm = phys_eval_metrics(rec, x, m_pix)
        print(f"[smoke] {kind:6s}: {n_par:.2f}M params | comps={comps} aux={float(l_aux):.3f} | pm={pm}")
    tr, va, te = split_three_way(704, seed=0)
    assert len(tr) == 507 and len(va) == 56 and len(te) == 141
    print(f"[smoke] PASS: 3-way split = {len(tr)}/{len(va)}/{len(te)} (zero overlap)")

    # --cut-hours path on the real cache: prefix-only statistics, padded frames never visible / scored, default path untouched
    if os.path.exists(os.path.join(WORK, "meta.npz")):
        vid = Videos()
        valid, n_fr = cut_masks(vid.meta["hours"], 48.0)
        nv = valid.sum(1)
        idx = [int(np.nonzero(nv == v)[0][0]) for v in (1, 2, 6, 8, 16, 24) if (nv == v).any()]
        nfr = [int(n_fr[i]) for i in idx]
        x = vid.get_batch_gpu(idx, dev, aug=True, strong_aug=True, n_fr=nfr)
        vb = valid[idx].to(dev)
        fr_ok = frame_ok(nfr, len(idx), dev)
        assert torch.isfinite(x).all() and torch.all(x[fr_ok.expand_as(x) == 0] == 0), "padded frames must be exactly 0"
        for b in range(len(idx)):                                          # real frames standardised on the prefix only
            r = x[b][fr_ok[b].expand_as(x[b]) > 0]
            assert abs(float(r.mean())) < 1e-3 and abs(float(r.std()) - 1) < 1e-3, f"real frames not standardised (sample {b})"
        vtok = vb[:, :, None].expand(-1, -1, NS).reshape(len(idx), -1)
        m.eval()                                                           # no dropout: batch path must equal per-sample encoding
        for kind, sd in [("tube", 0)] + [("causal", s) for s in range(6)]:      # several causal draws: kt > n_real cases
            np.random.seed(sd)
            keep = make_keep(len(idx), kind, dev, valid=vb)
            k3 = keep.view(len(idx), NT, NS)
            assert not k3[~vb].any(), "visible token on a padded tubelet"
            assert len(set(keep.view(len(idx), -1).sum(1).tolist())) > 1, "smoke batch must have unequal visible counts"
            if kind == "causal":
                vis_n = k3.any(2).sum(1)
                assert (vis_n <= nv[idx].to(dev)).all() and (vis_n >= 1).all()
            out, aux = m(x, keep, return_aux=True)
            with torch.no_grad():                                          # padded layout == every sample encoded alone (B=1)
                single = torch.cat([m(x[b:b + 1], keep[b:b + 1], return_aux=True)[0].float() for b in range(len(idx))])
                single_a = torch.cat([m(x[b:b + 1], keep[b:b + 1], return_aux=True)[1].float() for b in range(len(idx))])
            d_o, d_a = float((out.float() - single).abs().max()), float((aux.float() - single_a).abs().max())
            assert torch.allclose(out.float(), single, atol=2e-4, rtol=1e-3) and d_a < 2e-4, f"padded layout != per-sample ({kind}): {d_o:.2e} {d_a:.2e}"
            loss, comps = biophysical_losses(out, to_tokens(x), x, keep, lam_dt=1.0, lam_dz=1.0, lam_gxy=0.5,
                                             valid_tok=vtok, fr_ok=fr_ok)
            ptgt = compute_phys_targets(x, valid=vb)
            vis_t = keep.view(len(idx), NT, NS).any(2)
            assert not vis_t[~vb].any() and torch.isfinite(ptgt).all()
            l_aux = F.mse_loss(aux[..., 0][vis_t], ptgt[..., 0][vis_t]) + F.kl_div(
                F.log_softmax(aux[..., 1:][vis_t], dim=-1), ptgt[..., 1:][vis_t], reduction="batchmean")
            assert torch.isfinite(loss) and torch.isfinite(l_aux), f"non-finite loss on cut/{kind}"
            m.zero_grad()
            (loss + 0.2 * l_aux).backward()
            assert all(p.grad is not None for p in m.parameters()), f"missing grad on cut/{kind}"
            print(f"[smoke] cut48 {kind:6s} seed {sd}: batch-vs-single max|d| out {d_o:.1e} aux {d_a:.1e}")
            print(f"[smoke] cut48 {kind:6s}: comps={comps} aux={float(l_aux):.3f} | visible tubelets {k3.any(2).sum(1).tolist()} "
                  f"of real {nv[idx].tolist()}")
        # degenerate batch (every sample a single real tubelet): nothing to predict -> loss without grad (train loop keeps DDP in sync)
        one = [int(np.nonzero(nv == 1)[0][0])] * 2
        x1 = vid.get_batch_gpu(one, dev, aug=False, n_fr=[int(n_fr[i]) for i in one])
        vb1 = valid[one].to(dev)
        keep1 = make_keep(2, "causal", dev, valid=vb1)
        out1, _ = m(x1, keep1, return_aux=True)
        l1, _ = biophysical_losses(out1, to_tokens(x1), x1, keep1, lam_dt=1.0, lam_dz=1.0, lam_gxy=0.5,
                                   valid_tok=vb1[:, :, None].expand(-1, -1, NS).reshape(2, -1),
                                   fr_ok=frame_ok([int(n_fr[i]) for i in one], 2, dev))
        assert not l1.requires_grad and float(l1) == 0.0, "single-tubelet batch must yield a zero no-grad loss"
        # default path untouched: identical to the original closed form; masked statistics equal it on a full-length sample
        x0 = vid.get_batch_gpu(idx, dev, aug=False)
        arr = np.stack([vid.x[int(i)] for i in idx], 0)
        lo = torch.tensor([vid.lo[int(i)] for i in idx], device=dev)[:, None, None, None, None]
        hi = torch.tensor([vid.hi[int(i)] for i in idx], device=dev)[:, None, None, None, None]
        xr = (torch.from_numpy(arr).to(dev).float().div(255.0) - lo) / (hi - lo).clamp(min=1e-6)
        x_ref = (xr - xr.mean(dim=(1, 2, 3, 4), keepdim=True)) / xr.std(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1e-6)
        assert torch.equal(x0, x_ref), "default get_batch_gpu changed"
        if (nv == NT).any():
            full = [int(np.nonzero(nv == NT)[0][0])]
            d_full = float((vid.get_batch_gpu(full, dev, aug=False, n_fr=[T]) - vid.get_batch_gpu(full, dev, aug=False)).abs().max())
            assert d_full < 1e-4, d_full                                    # same statistics, different float32 reduction order
            print(f"[smoke] masked stats vs closed form on a full-length sample: max|d| {d_full:.1e}")
        print("[smoke] PASS: --cut-hours path (padding 0, never visible/scored; default path identical)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=0.10)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--log", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--snapshot-steps", default="", help="comma-separated step counts that also save mae_<step>.pt (must coincide with --val-every)")
    ap.add_argument("--holdout-fold", type=int, default=-1, help=">=0: nested pretraining, hold out the downstream evaluation's test fold K (split_holdout_fold)")
    ap.add_argument("--cut-hours", type=float, default=0.0, help=">0: pretraining sees ONLY frames with hours <= cut (per embryo, f14.encode_strict_H "
                                                                "tubelet rule); later frames are zero padding, never visible, never scored. 0 = all 48 frames")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ddim", type=int, default=128)
    ap.add_argument("--ddepth", type=int, default=3)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--drop-path", type=float, default=0.15)
    ap.add_argument("--strong-aug", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--single-plane", action="store_true", help="ablation: replicate central F0 plane to all 7 channels")
    ap.add_argument("--lam-dt", type=float, default=0.0)
    ap.add_argument("--lam-dz", type=float, default=0.0)
    ap.add_argument("--lam-gxy", type=float, default=0.0)
    ap.add_argument("--lam-aux", type=float, default=0.0)
    ap.add_argument("--ckpt", default="mae_best.pt")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--min-n", type=int, default=40)
    args = ap.parse_args()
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
