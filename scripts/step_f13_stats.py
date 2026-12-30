#!/usr/bin/env python
"""step_f13_stats.py -- Unified zero-leakage evaluation, external SOTA benchmarking, 1-plane vs 7-plane
ablation, 3-seed reproducibility, and publication-grade statistical testing (embryo/movie-clustered
bootstrap 95 % CIs, exact DeLong AUC test, paired permutation p-values).

Outputs:
  work/f13/paper_stats.json
  results/table_f13_paper_main.csv
  results/step_f13_sota_and_zstack.png
  results/step_f13_multiseed_stats.png
"""
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f12 = load_mod("f12", os.path.join(HERE, "step_f12_mae.py"))
f12b = load_mod("f12b", os.path.join(HERE, "step_f12b_phys_mae.py"))
ooc_zs = load_mod("ooc_zs", os.path.join(HERE, "step_f12c_oocytor_zeroshot.py"))

PROJ = f12b.PROJ
WORK13 = os.path.join(PROJ, "work", "f13")
EXTD = os.path.join(WORK13, "ext_feats")
RES = os.path.join(PROJ, "results")
C, T, S, TP, NT, NS = f12b.C, f12b.T, f12b.S, f12b.TP, f12b.NT, f12b.NS

SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.edgecolor": AXIS,
                     "axes.linewidth": 0.8, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "figure.dpi": 130, "legend.frameon": False, "axes.titlesize": 10, "axes.titlecolor": INK})


# ============================== statistical tests ======================================
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        a = i
        while a < n and z[a] == z[i]:
            a += 1
        t[i:a] = 0.5 * (i + a - 1) + 1.0
        i = a
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def delong_auc_and_cov(y_true, preds_list):
    """Exact fast DeLong (Sun & Xu 2014) for AUC vector & covariance matrix across M models."""
    y = np.asarray(y_true, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    M = len(preds_list)
    aucs = np.zeros(M, dtype=np.float64)
    V10 = np.zeros((M, n1), dtype=np.float64)
    V01 = np.zeros((M, n0), dtype=np.float64)
    for m, p in enumerate(preds_list):
        p = np.asarray(p, dtype=np.float64)
        pos, neg = p[y], p[~y]
        tz = _midrank(np.concatenate([pos, neg]))
        tx = _midrank(pos)
        ty = _midrank(neg)
        V10[m] = (tz[:n1] - tx) / n0
        V01[m] = 1.0 - (tz[n1:] - ty) / n1
        aucs[m] = V10[m].mean()
    S10 = np.cov(V10, ddof=1) if M > 1 else np.array([[np.var(V10[0], ddof=1)]])
    S01 = np.cov(V01, ddof=1) if M > 1 else np.array([[np.var(V01[0], ddof=1)]])
    cov = S10 / n1 + S01 / n0
    return aucs, cov


def delong_paired_p(y_true, p1, p2):
    aucs, cov = delong_auc_and_cov(y_true, [p1, p2])
    var_diff = max(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1], 1e-15)
    z = (aucs[0] - aucs[1]) / math.sqrt(var_diff)
    p = float(2.0 * sp_stats.norm.sf(abs(z)))
    ci_lo = float((aucs[0] - aucs[1]) - 1.96 * math.sqrt(var_diff))
    ci_hi = float((aucs[0] - aucs[1]) + 1.96 * math.sqrt(var_diff))
    return float(aucs[0] - aucs[1]), p, (ci_lo, ci_hi)


def cluster_bootstrap_ci(y, pred, cluster_ids, metric="mae", B=2000, seed=42):
    """Embryo/movie-clustered bootstrap 95% CI (never resamples correlated frames independently!)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    cids = np.asarray(cluster_ids)
    uniq = np.unique(cids)
    K = len(uniq)
    # Pre-group indices per cluster for fast vectorised resampling
    idx_map = [np.where(cids == u)[0] for u in uniq]
    # Fast sufficient stats per cluster!
    if metric == "mae":
        abs_err = np.abs(pred - y)
        c_sum = np.array([abs_err[ix].sum() for ix in idx_map])
        c_cnt = np.array([len(ix) for ix in idx_map], dtype=np.float64)
        point = float(c_sum.sum() / c_cnt.sum())
        draws = rng.integers(0, K, size=(B, K))
        vals = c_sum[draws].sum(axis=1) / c_cnt[draws].sum(axis=1)
    elif metric == "r":
        c_n = np.array([len(ix) for ix in idx_map], dtype=np.float64)
        c_sx = np.array([pred[ix].sum() for ix in idx_map])
        c_sy = np.array([y[ix].sum() for ix in idx_map])
        c_sxx = np.array([(pred[ix] ** 2).sum() for ix in idx_map])
        c_syy = np.array([(y[ix] ** 2).sum() for ix in idx_map])
        c_sxy = np.array([(pred[ix] * y[ix]).sum() for ix in idx_map])
        def _corr(n_, sx, sy, sxx, syy, sxy):
            num = sxy - sx * sy / n_
            den = np.sqrt(np.maximum((sxx - sx * sx / n_) * (syy - sy * sy / n_), 1e-18))
            return num / den
        point = float(_corr(c_n.sum(), c_sx.sum(), c_sy.sum(), c_sxx.sum(), c_syy.sum(), c_sxy.sum()))
        draws = rng.integers(0, K, size=(B, K))
        vals = _corr(c_n[draws].sum(1), c_sx[draws].sum(1), c_sy[draws].sum(1),
                     c_sxx[draws].sum(1), c_syy[draws].sum(1), c_sxy[draws].sum(1))
    elif metric == "auc":
        point = float(delong_auc_and_cov(y, [pred])[0][0])
        vals = np.empty(B, dtype=np.float64)
        for b in range(B):
            d = rng.integers(0, K, size=K)
            yb, pb = y[d], pred[d]
            if yb.sum() == 0 or (~yb.astype(bool)).sum() == 0:
                vals[b] = point
            else:
                vals[b] = delong_auc_and_cov(yb, [pb])[0][0]
    else:
        raise ValueError(metric)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, (float(lo), float(hi))


def cluster_paired_test(y, p1, p2, cluster_ids, metric="mae", B=5000, seed=123):
    """Cluster-paired bootstrap CI & two-sided p-value for (metric(p1) - metric(p2))."""
    rng = np.random.default_rng(seed)
    y, p1, p2 = np.asarray(y, np.float64), np.asarray(p1, np.float64), np.asarray(p2, np.float64)
    cids = np.asarray(cluster_ids)
    uniq = np.unique(cids)
    K = len(uniq)
    idx_map = [np.where(cids == u)[0] for u in uniq]
    if metric == "mae":
        e1, e2 = np.abs(p1 - y), np.abs(p2 - y)
        s1 = np.array([e1[ix].sum() for ix in idx_map])
        s2 = np.array([e2[ix].sum() for ix in idx_map])
        cnt = np.array([len(ix) for ix in idx_map], dtype=np.float64)
        diff_pt = float((s1.sum() - s2.sum()) / cnt.sum())
        draws = rng.integers(0, K, size=(B, K))
        diffs = (s1[draws].sum(1) - s2[draws].sum(1)) / cnt[draws].sum(1)
        # Exact paired sign-flip permutation p-value over clusters (per-cluster error diff)
        d_cl = s1 - s2
        signs = rng.choice([-1.0, 1.0], size=(10000, K))
        perm_d = (signs * d_cl[None, :]).sum(1) / cnt.sum()
        pval = float((np.abs(perm_d) >= abs(diff_pt)).mean())
    elif metric == "r":
        c_n = np.array([len(ix) for ix in idx_map], dtype=np.float64)
        def stats_of(p):
            return (np.array([p[ix].sum() for ix in idx_map]),
                    np.array([(p[ix] ** 2).sum() for ix in idx_map]),
                    np.array([(p[ix] * y[ix]).sum() for ix in idx_map]))
        c_sy = np.array([y[ix].sum() for ix in idx_map])
        c_syy = np.array([(y[ix] ** 2).sum() for ix in idx_map])
        sx1, sxx1, sxy1 = stats_of(p1)
        sx2, sxx2, sxy2 = stats_of(p2)
        def _c(n_, sx, sy, sxx, syy, sxy):
            return (sxy - sx * sy / n_) / np.sqrt(np.maximum((sxx - sx * sx / n_) * (syy - sy * sy / n_), 1e-18))
        r1 = float(_c(c_n.sum(), sx1.sum(), c_sy.sum(), sxx1.sum(), c_syy.sum(), sxy1.sum()))
        r2 = float(_c(c_n.sum(), sx2.sum(), c_sy.sum(), sxx2.sum(), c_syy.sum(), sxy2.sum()))
        diff_pt = r1 - r2
        draws = rng.integers(0, K, size=(B, K))
        n_b, sy_b, syy_b = c_n[draws].sum(1), c_sy[draws].sum(1), c_syy[draws].sum(1)
        diffs = (_c(n_b, sx1[draws].sum(1), sy_b, sxx1[draws].sum(1), syy_b, sxy1[draws].sum(1))
                 - _c(n_b, sx2[draws].sum(1), sy_b, sxx2[draws].sum(1), syy_b, sxy2[draws].sum(1)))
        # Two-sided bootstrap p-value (shifted to null H0: diff=0)
        centered = diffs - diffs.mean()
        pval = float((np.abs(centered) >= abs(diff_pt)).mean())
    else:
        raise ValueError(metric)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diff_pt, max(pval, 1.0 / 10000.0), (float(lo), float(hi))


# ============================== internal feature extraction (strict zero-leakage) ======
def extract_internal_strict(rel_ck, is_old, vid, hours, x_ooc, dev):
    """Extract & cache strictly zero-leakage features for an internal MAE checkpoint:
      - nantes_s48 : (704, D) physically masking out all frames > 48 h before encoding
      - nantes_app : (704, 24, D) single-tubelet appearance-only (temporal pos fixed to slot 0)
      - ooc_app    : (466, 24, D) single-tubelet appearance-only on Oocytor mouse oocytes"""
    ck_path = os.path.join(PROJ, rel_ck)
    if not os.path.exists(ck_path):
        return None
    ck = torch.load(ck_path, map_location=dev)
    single_plane = bool(ck.get("single_plane", False))
    model = f12.TubeMAE().to(dev) if is_old else f12b.PhysTubeMAE(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    n_par = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)

    N = len(vid)
    t_tok = torch.arange(NT) * TP
    early48 = torch.isfinite(hours[:, t_tok]) & (hours[:, t_tok] <= 48.0)
    early48[:, 0] = True
    pos = model.pos.view(1, NT, NS, -1)

    n_s48, n_app = [], []
    with torch.no_grad():
        for i in range(N):
            # 1) strict <=48h encoding
            vis_t = early48[i]
            last_t = int(torch.nonzero(vis_t)[-1])
            n_fr = min(T, (last_t + 1) * TP)
            raw = vid.x[i, :, :n_fr].astype(np.float32) / 255.0
            if single_plane:
                raw = np.broadcast_to(raw[3:4], raw.shape).copy()
            lo, hi = np.percentile(raw, 0.5), np.percentile(raw, 99.5)
            raw = (raw - lo) / max(hi - lo, 1e-6)
            raw = (raw - raw.mean()) / max(float(raw.std()), 1e-6)
            x_pad = torch.zeros(1, C, T, S, S, device=dev, dtype=torch.float32)
            x_pad[0, :, :n_fr] = torch.from_numpy(raw).to(dev)
            keep = torch.zeros(1, NT, NS, dtype=torch.bool, device=dev)
            keep[0, vis_t] = True
            z48 = model.encode(x_pad, keep.view(1, NT * NS))
            n_s48.append(z48.float().mean(1).cpu()[0])

            # 2) single-tubelet appearance-only (zero temporal pos cue)
            x = vid.get_batch_gpu([i], dev, aug=False, single_plane=single_plane)
            tok3 = model.embed(f12b.to_tokens(x)).view(1, NT, NS, -1)
            t_app = (tok3 + pos[:, 0:1]).view(NT, NS, -1)
            for b in model.enc:
                t_app = b(t_app)
            n_app.append(model.enc_n(t_app).mean(1).float().cpu())

        # 3) Oocytor appearance-only
        o_app = ooc_zs.extract_appear_only(model, x_ooc, dev)

    del model
    torch.cuda.empty_cache()
    return dict(
        nantes_s48=torch.stack(n_s48, 0).numpy().astype(np.float32),
        nantes_tok=torch.stack(n_app, 0).numpy().astype(np.float16),
        ooc_tok=o_app.numpy().astype(np.float16),
        n_params_m=n_par,
        single_plane=single_plane,
        ckpt_step=int(ck.get("step", 20000)),
    )


def eval_ooc_preds(X_3d, y_t, y_sp, y_r, y_dr, det_mask, N_o):
    """Return OOF prediction arrays on Oocytor for exact cluster bootstrap & paired tests."""
    mov_grid = torch.arange(N_o)[:, None].expand(N_o, NT)
    Xf = X_3d.reshape(-1, X_3d.shape[-1])
    m_all = mov_grid.reshape(-1)
    ok_sp = det_mask.reshape(-1) & torch.isfinite(y_sp.reshape(-1))

    def cv_pred(X, y, m_idx, lams=(1.0, 10.0, 100.0, 1000.0), k=5, seed=7):
        uniq = torch.unique(m_idx)
        pred = torch.zeros_like(y)
        for f_i, (tr_m, te_m) in enumerate(f12b.kfold(uniq, k, seed=seed)):
            tr, te = torch.isin(m_idx, tr_m), torch.isin(m_idx, te_m)
            Xtr, ytr, Xte = X[tr], y[tr], X[te]
            mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6)
            A, B = (Xtr - mu) / sd, (Xte - mu) / sd
            in_tr_m, in_va_m = f12b.kfold(tr_m, 5, seed=seed + 20 + f_i)[0]
            itr, iva = torch.isin(m_idx[tr], in_tr_m), torch.isin(m_idx[tr], in_va_m)
            best_l, best_mae = lams[1], 1e18
            for l in lams:
                m_ = f12b.ridge(A[itr], ytr[itr], l)
                mae_ = float((f12b.ridge_predict(m_, A[iva]) - ytr[iva]).abs().mean())
                if mae_ < best_mae:
                    best_mae, best_l = mae_, l
            pred[te] = f12b.ridge_predict(f12b.ridge(A, ytr, best_l), B)
        return pred.numpy()

    return dict(
        age=cv_pred(Xf, y_t.reshape(-1), m_all),
        speed=cv_pred(Xf[ok_sp], y_sp.reshape(-1)[ok_sp], m_all[ok_sp]),
        r_um=cv_pred(Xf, y_r.reshape(-1), m_all),
        dr_um=cv_pred(Xf, y_dr.reshape(-1), m_all),
    )


def main():
    t0 = time.time()
    os.makedirs(WORK13, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Nantes & Oocytor metadata
    vid = f12b.Videos()
    meta = vid.meta
    N_n = len(vid)
    train_emb, val_emb, test_emb = f12b.split_three_way(N_n, seed=0, val_frac=0.10)
    tr563 = torch.cat([train_emb, val_emb]).sort().values
    hours = torch.as_tensor(meta["hours"], dtype=torch.float32)
    ph_s = torch.as_tensor(meta["phase_start_h"], dtype=torch.float32)
    ph_f = torch.as_tensor(meta["phase_start_f"], dtype=torch.float32)
    culture = torch.as_tensor(meta["t_last"], dtype=torch.float32)
    t_tok = torch.arange(NT) * TP
    tb = ph_s[:, f12b.PHASES.index("tB")]
    reach = torch.isfinite(ph_f[:, f12b.PHASES.index("tB")])
    tb_known = reach & torch.isfinite(tb)
    by112 = reach & (tb <= 112.0)
    cultured = culture >= 112.0
    morph = torch.stack([ph_s[:, f12b.PHASES.index(k)] for k in ("tPB2", "tPNa", "tPNf", "t2")], 1)
    morph_x = torch.cat([morph, torch.isnan(morph).float()], 1)
    morph_ok = torch.isfinite(morph).sum(1) >= 2
    s_tb = torch.nonzero(tb_known).squeeze(1)
    s_tbb = torch.nonzero(tb_known & morph_ok).squeeze(1)
    s_r = torch.nonzero(cultured).squeeze(1)
    s_rb = torch.nonzero(cultured & morph_ok).squeeze(1)

    ok_age = torch.isfinite(hours[:, t_tok])
    emb_age = torch.nonzero(ok_age)[:, 0]
    y_age_all = hours[:, t_tok][ok_age]
    tr_a, te_a = torch.isin(emb_age, tr563), torch.isin(emb_age, test_emb)
    y_age_141 = y_age_all[te_a].numpy()
    emb_age_141 = emb_age[te_a].numpy()

    Z_ooc = np.load(os.path.join(PROJ, "work", "f12c", "oocytor48.npz"))
    x_ooc = Z_ooc["x"]
    N_o = x_ooc.shape[0]
    y_ooc_t = torch.as_tensor(Z_ooc["t_h"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
    y_ooc_r = torch.as_tensor(Z_ooc["r_um"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
    y_ooc_dr = y_ooc_r - y_ooc_r[:, 0:1]
    y_ooc_sp = torch.as_tensor(Z_ooc["speed"], dtype=torch.float32).view(N_o, NT, TP).mean(2)
    det_mask = torch.as_tensor(Z_ooc["cons_med"] > 0.3)[:, None].expand(N_o, NT)
    mov_grid = torch.arange(N_o)[:, None].expand(N_o, NT)
    m_ooc_all = mov_grid.reshape(-1).numpy()
    ok_ooc_sp = (det_mask.reshape(-1) & torch.isfinite(y_ooc_sp.reshape(-1))).numpy()
    m_ooc_sp = m_ooc_all[ok_ooc_sp]

    # Collect features for ALL models (cache internal strict features so reruns take 10 s!)
    feat_cache_dir = os.path.join(WORK13, "strict_feats")
    os.makedirs(feat_cache_dir, exist_ok=True)

    model_specs = [
        # (key, label, kind, path_or_rel_ck, is_old)
        ("dinov2_base", "DINOv2-base (86M)", "ext", os.path.join(EXTD, "dinov2_base.npz"), False),
        ("vit_mae_base", "ViT-MAE-base (86M)", "ext", os.path.join(EXTD, "vit_mae_base.npz"), False),
        ("videomae_base", "VideoMAE-base (86M)", "ext", os.path.join(EXTD, "videomae_base.npz"), False),
        ("f12_holdout", "F12 base (20M/20k)", "int", "work/f12_holdout/mae.pt", True),
        ("f12b_reg", "reg (8M/8k, s0)", "int", "work/f12b_reg/mae_best.pt", False),
        ("f13_reg_s1", "reg (8M/8k, s1)", "int", "work/f13_reg_s1/mae_best.pt", False),
        ("f13_reg_s2", "reg (8M/8k, s2)", "int", "work/f13_reg_s2/mae_best.pt", False),
        ("f12b_phys", "phys (+deriv/8k)", "int", "work/f12b_phys/mae_best.pt", False),
        ("f12c_aux_only", "aux_only (+aux/8k)", "int", "work/f12c_aux_only/mae_best.pt", False),
        ("f13_1plane_f0", "1-plane F0 (8M/8k)", "int", "work/f13_1plane_f0/mae_best.pt", False),
        ("f12b_phys_dyn", "7-plane phys+dyn (8k, s0)", "int", "work/f12b_phys_dyn/mae_best.pt", False),
        ("f13_phys_dyn_s1", "7-plane phys+dyn (8k, s1)", "int", "work/f13_phys_dyn_s1/mae_best.pt", False),
        ("f13_phys_dyn_s2", "7-plane phys+dyn (8k, s2)", "int", "work/f13_phys_dyn_s2/mae_best.pt", False),
        ("f12c_phys_dyn_20k", "7-plane phys+dyn (20k)", "int", "work/f12c_phys_dyn_20k/mae_best.pt", False),
    ]

    all_res, all_preds = {}, {}
    for key, label, kind, src_p, is_old in model_specs:
        if kind == "ext":
            if not os.path.exists(src_p):
                print(f"[skip] ext {key} missing ({src_p})")
                continue
            z = np.load(src_p)
            d = dict(nantes_s48=z["nantes_s48"].astype(np.float32),
                     nantes_tok=z["nantes_tok"].astype(np.float32),
                     ooc_tok=z["ooc_tok"].astype(np.float32),
                     n_params_m=float(z["n_params_m"]))
        else:
            cp = os.path.join(feat_cache_dir, f"{key}.npz")
            if os.path.exists(cp):
                z = np.load(cp)
                d = dict(nantes_s48=z["nantes_s48"].astype(np.float32),
                         nantes_tok=z["nantes_tok"].astype(np.float32),
                         ooc_tok=z["ooc_tok"].astype(np.float32),
                         n_params_m=float(z["n_params_m"]))
            else:
                d0 = extract_internal_strict(src_p, is_old, vid, hours, x_ooc, dev)
                if d0 is None:
                    print(f"[skip] int {key} missing ({src_p})")
                    continue
                np.savez_compressed(cp, **d0)
                d = dict(nantes_s48=d0["nantes_s48"].astype(np.float32),
                         nantes_tok=d0["nantes_tok"].astype(np.float32),
                         ooc_tok=d0["ooc_tok"].astype(np.float32),
                         n_params_m=float(d0["n_params_m"]))

        # --- Evaluate Nantes strict zero-future-frame ---
        fe_s48 = torch.as_tensor(d["nantes_s48"], dtype=torch.float32)
        fe_tok = torch.as_tensor(d["nantes_tok"], dtype=torch.float32)
        p_tb, _ = f12b.nested_cv_readout(fe_s48[s_tb], tb[s_tb], logistic=False)
        pf_tb, _ = f12b.nested_cv_fusion(fe_s48[s_tbb], morph_x[s_tbb], tb[s_tbb], logistic=False)
        p_r, _ = f12b.nested_cv_readout(fe_s48[s_r], by112[s_r].float(), logistic=True)
        pf_r, _ = f12b.nested_cv_fusion(fe_s48[s_rb], morph_x[s_rb], by112[s_rb].float(), logistic=True)

        # Appearance-only age on frozen test141 (nested lambda on tr563 to be fair to 768-D SOTA!)
        f_age = fe_tok[ok_age]
        A_tr, y_tr, A_te = f_age[tr_a], y_age_all[tr_a], f_age[te_a]
        mu_a, sd_a = A_tr.mean(0), A_tr.std(0).clamp(min=1e-6)
        An_tr, An_te = (A_tr - mu_a) / sd_a, (A_te - mu_a) / sd_a
        # Inner split on tr563 embryos to choose ridge lambda fairly across 256-D vs 384-D vs 768-D
        in_tr_e, in_va_e = f12b.kfold(tr563, 5, seed=9)[0]
        m_itr, m_iva = torch.isin(emb_age[tr_a], in_tr_e), torch.isin(emb_age[tr_a], in_va_e)
        best_l, best_m = 100.0, 1e18
        for l in (1.0, 10.0, 100.0, 1000.0, 1e4):
            pr_ = f12b.ridge_predict(f12b.ridge(An_tr[m_itr], y_tr[m_itr], l), An_tr[m_iva])
            mv = float((pr_ - y_tr[m_iva]).abs().mean())
            if mv < best_m:
                best_m, best_l = mv, l
        p_age_141 = f12b.ridge_predict(f12b.ridge(An_tr, y_tr, best_l), An_te).numpy()

        # --- Evaluate Oocytor 466 cross-species zero-shot ---
        o_tok = torch.as_tensor(d["ooc_tok"], dtype=torch.float32)
        ooc_p = eval_ooc_preds(o_tok, y_ooc_t, y_ooc_sp, y_ooc_r, y_ooc_dr, det_mask, N_o)

        # Compute cluster bootstrap 95% CIs
        age_pt, age_ci = cluster_bootstrap_ci(y_age_141, p_age_141, emb_age_141, "mae")
        tb_pt, tb_ci = cluster_bootstrap_ci(tb[s_tb].numpy(), p_tb.numpy(), np.arange(len(s_tb)), "mae")
        tbf_pt, tbf_ci = cluster_bootstrap_ci(tb[s_tbb].numpy(), pf_tb.numpy(), np.arange(len(s_tbb)), "mae")
        auc_pt, auc_ci = cluster_bootstrap_ci(by112[s_r].numpy(), p_r.numpy(), np.arange(len(s_r)), "auc")
        aucf_pt, aucf_ci = cluster_bootstrap_ci(by112[s_rb].numpy(), pf_r.numpy(), np.arange(len(s_rb)), "auc")

        o_age_m, o_age_m_ci = cluster_bootstrap_ci(y_ooc_t.reshape(-1).numpy(), ooc_p["age"], m_ooc_all, "mae")
        o_age_r, o_age_r_ci = cluster_bootstrap_ci(y_ooc_t.reshape(-1).numpy(), ooc_p["age"], m_ooc_all, "r")
        o_sp_r, o_sp_r_ci = cluster_bootstrap_ci(y_ooc_sp.reshape(-1).numpy()[ok_ooc_sp], ooc_p["speed"], m_ooc_sp, "r")
        o_r_r, o_r_r_ci = cluster_bootstrap_ci(y_ooc_r.reshape(-1).numpy(), ooc_p["r_um"], m_ooc_all, "r")
        o_dr_r, o_dr_r_ci = cluster_bootstrap_ci(y_ooc_dr.reshape(-1).numpy(), ooc_p["dr_um"], m_ooc_all, "r")

        # Also pull recon PSNRs if internal eval.json exists
        recon = {}
        if kind == "int":
            ej = os.path.join(PROJ, os.path.dirname(src_p), "eval_phys.json" if is_old else "eval.json")
            if os.path.exists(ej):
                ev = json.load(open(ej))
                recon = dict(tube=ev["psnr_tube_0"]["model"], c12=ev["psnr_causal_12"]["model"],
                             dz=ev["psnr_causal_12"]["phys_model"]["dz_psnr"],
                             gxy=ev["psnr_causal_12"]["phys_model"]["gxy_psnr"])

        all_res[key] = dict(
            label=label, kind=kind, n_params_m=d["n_params_m"], recon=recon,
            nantes_age=(age_pt, age_ci), nantes_tb=(tb_pt, tb_ci), nantes_tb_fuse=(tbf_pt, tbf_ci),
            nantes_auc=(auc_pt, auc_ci), nantes_auc_fuse=(aucf_pt, aucf_ci),
            ooc_age_mae=(o_age_m, o_age_m_ci), ooc_age_r=(o_age_r, o_age_r_ci),
            ooc_speed_r=(o_sp_r, o_sp_r_ci), ooc_r_r=(o_r_r, o_r_r_ci), ooc_dr_r=(o_dr_r, o_dr_r_ci),
        )
        all_preds[key] = dict(age141=p_age_141, tb=p_tb.numpy(), auc=p_r.numpy(), **ooc_p)
        print(f"[stats] {key:18s} ({d['n_params_m']:4.1f}M) | Nantes: AppAge {age_pt:5.2f} {age_ci[0]:.1f}-{age_ci[1]:.1f} | "
              f"s48_tB {tb_pt:.3f} (f {tbf_pt:.3f}) | s48_AUC {auc_pt:.3f} | "
              f"Ooc: age_r {o_age_r:.3f} | sp_r {o_sp_r:.3f} | r_r {o_r_r:.3f} dr_r {o_dr_r:.3f}", flush=True)

    # ---- Paired significance tests vs our flagship (f12c_phys_dyn_20k) & 8k 7-plane vs 1-plane ----
    ref_k = "f12c_phys_dyn_20k"
    paired_tests = {}
    y_tb_np = tb[s_tb].numpy()
    y_auc_np = by112[s_r].numpy()
    y_ooc_t_np = y_ooc_t.reshape(-1).numpy()
    y_ooc_sp_np = y_ooc_sp.reshape(-1).numpy()[ok_ooc_sp]
    y_ooc_r_np = y_ooc_r.reshape(-1).numpy()

    def run_pair(k1, k2):
        if k1 not in all_preds or k2 not in all_preds:
            return None
        p1, p2 = all_preds[k1], all_preds[k2]
        out = {}
        out["nantes_age"] = cluster_paired_test(y_age_141, p1["age141"], p2["age141"], emb_age_141, "mae")
        out["nantes_tb"] = cluster_paired_test(y_tb_np, p1["tb"], p2["tb"], np.arange(len(s_tb)), "mae")
        out["nantes_auc"] = delong_paired_p(y_auc_np, p1["auc"], p2["auc"])
        out["ooc_age_r"] = cluster_paired_test(y_ooc_t_np, p1["age"], p2["age"], m_ooc_all, "r")
        out["ooc_speed_r"] = cluster_paired_test(y_ooc_sp_np, p1["speed"], p2["speed"], m_ooc_sp, "r")
        out["ooc_r_r"] = cluster_paired_test(y_ooc_r_np, p1["r_um"], p2["r_um"], m_ooc_all, "r")
        return out

    print("\n=== PAIRED SIGNIFICANCE TESTS (flagship f12c_phys_dyn_20k vs baselines & SOTA; 7-plane vs 1-plane) ===")
    comparisons = [
        ("f12c_phys_dyn_20k", "dinov2_base"),
        ("f12c_phys_dyn_20k", "vit_mae_base"),
        ("f12c_phys_dyn_20k", "videomae_base"),
        ("f12c_phys_dyn_20k", "f12_holdout"),
        ("f12c_phys_dyn_20k", "f12b_reg"),
        ("f12c_phys_dyn_20k", "f13_1plane_f0"),
        ("f12b_phys_dyn", "f13_1plane_f0"),
    ]
    for k1, k2 in comparisons:
        pt = run_pair(k1, k2)
        if pt is None:
            continue
        paired_tests[f"{k1}__vs__{k2}"] = pt
        print(f"  {k1} vs {k2}:")
        for mname, (diff, pval, ci) in pt.items():
            sig = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
            print(f"    {mname:12s}: diff={diff:+.4f} [95% CI {ci[0]:+.4f}, {ci[1]:+.4f}]  p={pval:.4g} ({sig})")

    # ---- 3-seed summary (reg vs phys_dyn, 8k steps, seeds 0, 1, 2) ----
    seed_summary = {}
    for grp, ks in (("reg_8k", ["f12b_reg", "f13_reg_s1", "f13_reg_s2"]),
                    ("phys_dyn_8k", ["f12b_phys_dyn", "f13_phys_dyn_s1", "f13_phys_dyn_s2"])):
        avail = [k for k in ks if k in all_res]
        if not avail:
            continue
        seed_summary[grp] = {
            "keys": avail,
            "tube": [all_res[k]["recon"].get("tube", np.nan) for k in avail],
            "c12": [all_res[k]["recon"].get("c12", np.nan) for k in avail],
            "nantes_age": [all_res[k]["nantes_age"][0] for k in avail],
            "nantes_tb": [all_res[k]["nantes_tb"][0] for k in avail],
            "nantes_auc": [all_res[k]["nantes_auc"][0] for k in avail],
            "ooc_age_r": [all_res[k]["ooc_age_r"][0] for k in avail],
            "ooc_speed_r": [all_res[k]["ooc_speed_r"][0] for k in avail],
            "ooc_r_r": [all_res[k]["ooc_r_r"][0] for k in avail],
        }
    print("\n=== 3-SEED REPRODUCIBILITY (8k steps, seeds 0, 1, 2: mean +- SD) ===")
    for grp, sd in seed_summary.items():
        print(f"  {grp:12s} (n={len(sd['keys'])}): " + " | ".join(
            f"{m} {np.mean(sd[m]):.3f}±{np.std(sd[m], ddof=1) if len(sd[m])>1 else 0:.3f}"
            for m in ("tube", "c12", "nantes_age", "nantes_auc", "ooc_age_r", "ooc_speed_r", "ooc_r_r")
        ))

    # Save JSON + CSV table
    json.dump({"models": all_res, "paired_tests": paired_tests, "seeds": seed_summary},
              open(os.path.join(WORK13, "paper_stats.json"), "w"), indent=1, default=float)
    rows = []
    for k, r in all_res.items():
        rows.append(dict(
            model=k, label=r["label"], params_M=r["n_params_m"],
            tube_psnr=r["recon"].get("tube", np.nan), c12_psnr=r["recon"].get("c12", np.nan),
            nantes_app_age=r["nantes_age"][0], nantes_app_age_lo=r["nantes_age"][1][0], nantes_app_age_hi=r["nantes_age"][1][1],
            s48_tb=r["nantes_tb"][0], s48_tb_lo=r["nantes_tb"][1][0], s48_tb_hi=r["nantes_tb"][1][1],
            s48_tb_fuse=r["nantes_tb_fuse"][0],
            s48_auc=r["nantes_auc"][0], s48_auc_lo=r["nantes_auc"][1][0], s48_auc_hi=r["nantes_auc"][1][1],
            s48_auc_fuse=r["nantes_auc_fuse"][0],
            ooc_age_mae=r["ooc_age_mae"][0], ooc_age_r=r["ooc_age_r"][0], ooc_age_r_lo=r["ooc_age_r"][1][0], ooc_age_r_hi=r["ooc_age_r"][1][1],
            ooc_speed_r=r["ooc_speed_r"][0], ooc_speed_r_lo=r["ooc_speed_r"][1][0], ooc_speed_r_hi=r["ooc_speed_r"][1][1],
            ooc_r_r=r["ooc_r_r"][0], ooc_dr_r=r["ooc_dr_r"][0],
        ))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "table_f13_paper_main.csv"), index=False)

    # ============================== FIGURE 1: SOTA + Z-STACK ABLATION ======================
    plot_keys = [k for k in ("dinov2_base", "vit_mae_base", "videomae_base", "f12_holdout",
                             "f13_1plane_f0", "f12b_phys_dyn", "f12c_phys_dyn_20k") if k in all_res]
    col_map = {
        "dinov2_base": "#4d4d4d", "vit_mae_base": "#737373", "videomae_base": "#969696",
        "f12_holdout": "#6baed6", "f13_1plane_f0": "#1b9e77", "f12b_phys_dyn": "#d95f02",
        "f12c_phys_dyn_20k": "#b2182b",
    }
    short_l = {
        "dinov2_base": "DINOv2\n86M", "vit_mae_base": "ViT-MAE\n86M", "videomae_base": "VideoMAE\n86M",
        "f12_holdout": "F12 base\n20M", "f13_1plane_f0": "1-plane F0\n8.1M/8k",
        "f12b_phys_dyn": "7-plane\n8.1M/8k", "f12c_phys_dyn_20k": "7-plane\n8.1M/20k",
    }

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 10.6))
    fig.subplots_adjust(hspace=0.38, wspace=0.25, left=0.055, right=0.985, top=0.88, bottom=0.09)
    fig.text(0.055, 0.96, "step-F13  External SOTA Benchmarks (86M) & 1-Plane vs 7-Plane Z-Stack Ablation (with 95% Clustered Bootstrap CIs)",
             fontsize=13, color=INK)
    fig.text(0.055, 0.932, "Strict zero-future-frame <=48 h clinical protocol & appearance-only single-tubelet probes on frozen Nantes (n=141/516) and cross-species Oocytor (n=466/311)",
             fontsize=9.2, color=INK2)

    panel_specs = [
        (axes[0, 0], "nantes_age", "A  Nantes Appearance-Only Age MAE (h, ↓)", "MAE on test141 (h)", 26.74, "raw pixels (26.7 h)", False),
        (axes[0, 1], "nantes_tb", "B  Nantes Strict <=48 h tB MAE (h, ↓)", "MAE (h, n=468)", 8.770, "const mean (8.77 h)", False),
        (axes[0, 2], "nantes_auc", "C  Nantes Strict <=48 h Blastocyst AUC (↑)", "AUC (n=516)", 0.500, "random (0.50)", True),
        (axes[1, 0], "ooc_age_r", "D  Oocytor Zero-Shot Maturation Age (r, ↑)", "Pearson r (n=466)", 0.316, "raw pixels (0.316)", True),
        (axes[1, 1], "ooc_speed_r", "E  Oocytor Zero-Shot L3 F11 Speed (r, ↑)", "Pearson r (n=311)", 0.793, "raw + 2f-diff (0.793)", True),
        (axes[1, 2], "ooc_r_r", "F  Oocytor Zero-Shot L1 F1g Radius (r, ↑)", "Pearson r (n=466)", 0.311, "raw pixels (0.311)", True),
    ]
    xx = np.arange(len(plot_keys))
    for ax, mk, title, ylab, ref_v, ref_lab, higher_better in panel_specs:
        pts = [all_res[k][mk][0] for k in plot_keys]
        yerr_lo = [max(0.0, all_res[k][mk][0] - all_res[k][mk][1][0]) for k in plot_keys]
        yerr_hi = [max(0.0, all_res[k][mk][1][1] - all_res[k][mk][0]) for k in plot_keys]
        cols = [col_map[k] for k in plot_keys]
        ax.bar(xx, pts, yerr=[yerr_lo, yerr_hi], capsize=3, width=0.62, color=cols, alpha=0.92,
               error_kw={"lw": 1.1, "ecolor": INK2})
        ax.axhline(ref_v, color=MUTED, ls="--", lw=1.0, label=ref_lab)
        ax.axvline(2.5, color=AXIS, ls=":", lw=1.0)                       # separate external 86M SOTA vs ours
        ax.set_xticks(xx, [short_l[k] for k in plot_keys], fontsize=7.8)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", pad=8, fontsize=9.8)
        ax.grid(axis="y")
        ax.legend(fontsize=7.6, loc="upper left" if higher_better else "lower left")
        lo_p = min(pts[i] - yerr_lo[i] for i in range(len(pts)))
        hi_p = max(pts[i] + yerr_hi[i] for i in range(len(pts)))
        span = max(hi_p - lo_p, 0.05)
        y0 = min(lo_p, ref_v) - 0.15 * span if not higher_better or lo_p > 0.35 else 0.0
        y1 = max(hi_p, ref_v) + 0.25 * span
        ax.set_ylim(y0, y1)
        for i, v in enumerate(pts):
            ax.text(i, v + yerr_hi[i] + 0.025 * span, f"{v:.3f}" if hi_p <= 1.2 else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold" if plot_keys[i] == ref_k else "normal")
    fig.savefig(os.path.join(RES, "step_f13_sota_and_zstack.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"[stats] wrote {os.path.join(RES, 'step_f13_sota_and_zstack.png')}", flush=True)

    # ============================== FIGURE 2: 3-SEED REPRODUCIBILITY & PAIRED FOREST =======
    fig2 = plt.figure(figsize=(17.5, 9.2))
    gs2 = fig2.add_gridspec(1, 2, width_ratios=(1.15, 1.0), wspace=0.30, left=0.06, right=0.98, top=0.86, bottom=0.10)
    fig2.text(0.06, 0.95, "step-F13  3-Seed Reproducibility (reg vs phys+dyn) & Paired Statistical Significance Forest Plot",
              fontsize=13, color=INK)
    fig2.text(0.06, 0.915, "Left: 3 independent random seeds (s0, s1, s2; 8k steps, 8.1M params, mean +- SD + individual seed dots); "
              "Right: paired differences of 7-plane phys+dyn (20k) vs baselines with 95% CI & exact DeLong / permutation p-values",
              fontsize=9.0, color=INK2)

    # Left: 3-seed panel (6 normalised/raw subplots in 2x3)
    sub_l = gs2[0, 0].subgridspec(2, 3, hspace=0.45, wspace=0.36)
    seed_metrics = [
        ("tube", "Tube 90% PSNR (dB, ↑)"), ("c12", "Causal-12 PSNR (dB, ↑)"),
        ("nantes_age", "Nantes App-Age (h, ↓)"), ("nantes_auc", "Strict <=48h AUC (↑)"),
        ("ooc_age_r", "Oocytor Age (r, ↑)"), ("ooc_speed_r", "Oocytor F11 Speed (r, ↑)"),
    ]
    for idx_m, (mk, mtitle) in enumerate(seed_metrics):
        ax = fig2.add_subplot(sub_l[idx_m // 3, idx_m % 3])
        if "reg_8k" in seed_summary and "phys_dyn_8k" in seed_summary:
            v_reg = np.array(seed_summary["reg_8k"][mk], float)
            v_pd = np.array(seed_summary["phys_dyn_8k"][mk], float)
            means = [np.nanmean(v_reg), np.nanmean(v_pd)]
            sds = [np.nanstd(v_reg, ddof=1) if len(v_reg) > 1 else 0.0,
                   np.nanstd(v_pd, ddof=1) if len(v_pd) > 1 else 0.0]
            ax.bar([0, 1], means, yerr=sds, capsize=4, width=0.52, color=["#2a78d6", "#d95f02"], alpha=0.85)
            ax.scatter(np.full(len(v_reg), 0) + np.linspace(-0.1, 0.1, len(v_reg)), v_reg, color=INK, s=22, zorder=5)
            ax.scatter(np.full(len(v_pd), 1) + np.linspace(-0.1, 0.1, len(v_pd)), v_pd, color=INK, s=22, zorder=5)
            ax.set_xticks([0, 1], ["reg\n(3 seeds)", "phys+dyn\n(3 seeds)"], fontsize=8)
            ax.set_title(mtitle, loc="left", fontsize=8.8)
            ax.grid(axis="y")
            lo_s = min(np.nanmin(v_reg), np.nanmin(v_pd))
            hi_s = max(np.nanmax(v_reg), np.nanmax(v_pd))
            sp = max(hi_s - lo_s, 0.05)
            ax.set_ylim(lo_s - 0.35 * sp, hi_s + 0.38 * sp)
            ax.text(0, means[0] + sds[0] + 0.05 * sp, f"{means[0]:.2f}±{sds[0]:.2f}", ha="center", fontsize=7.0)
            ax.text(1, means[1] + sds[1] + 0.05 * sp, f"{means[1]:.2f}±{sds[1]:.2f}", ha="center", fontsize=7.0, fontweight="bold")

    # Right: Paired significance table/forest for flagship vs external SOTA & 1-plane
    axr = fig2.add_subplot(gs2[0, 1])
    axr.axis("off")
    axr.set_title("Paired statistical tests (95% cluster-bootstrap CI & exact DeLong / permutation p)", loc="left", pad=10, fontsize=9.8)
    y_pos = 0.94
    axr.text(0.0, y_pos, f"{'Comparison':28s} {'Metric':11s} {'Δ (95% CI)':24s} {'p-value':>10s}",
             fontsize=8.0, family="monospace", fontweight="bold", color=INK, transform=axr.transAxes)
    show_pairs = [
        ("f12c_phys_dyn_20k__vs__dinov2_base", "Ours 20k vs DINOv2 (86M)"),
        ("f12c_phys_dyn_20k__vs__vit_mae_base", "Ours 20k vs ViT-MAE (86M)"),
        ("f12c_phys_dyn_20k__vs__videomae_base", "Ours 20k vs VideoMAE (86M)"),
        ("f12c_phys_dyn_20k__vs__f12_holdout", "Ours 20k vs F12 base (20M)"),
        ("f12b_phys_dyn__vs__f13_1plane_f0", "7-plane vs 1-plane F0 (8k)"),
    ]
    for pkey, plab in show_pairs:
        if pkey not in paired_tests:
            continue
        pt = paired_tests[pkey]
        y_pos -= 0.042
        axr.text(0.0, y_pos, f"── {plab} ──", fontsize=8.0, fontweight="bold", color="#b2182b" if "20k" in pkey else "#1b9e77",
                 transform=axr.transAxes)
        for mn, mshort in (("nantes_age", "AppAge(h)"), ("nantes_auc", "s48_AUC"),
                           ("ooc_age_r", "OocAge(r)"), ("ooc_speed_r", "OocSpd(r)")):
            diff, pval, ci = pt[mn]
            sig = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
            p_str = f"<1e-4" if pval <= 1e-4 else f"{pval:.4f}"
            y_pos -= 0.036
            axr.text(0.02, y_pos, f"{'':26s} {mshort:11s} {diff:+7.3f} [{ci[0]:+6.3f},{ci[1]:+6.3f}]  {p_str:>7s} {sig}",
                     fontsize=7.6, family="monospace", color=INK2, transform=axr.transAxes)

    fig2.savefig(os.path.join(RES, "step_f13_multiseed_stats.png"), bbox_inches="tight")
    plt.close(fig2)
    print(f"[stats] wrote {os.path.join(RES, 'step_f13_multiseed_stats.png')} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
