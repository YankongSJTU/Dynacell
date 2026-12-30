#!/usr/bin/env python
"""step_f12c_oocytor_zeroshot.py -- Cross-species & cross-stage ZERO-SHOT transfer evaluation:
Human post-fertilisation embryo 4-D MAE models (pretrained on Nantes 7-plane data, 100 % FROZEN encoder)
evaluated directly on 466 Oocytor MOUSE pre-fertilisation oocyte maturation brightfield movies!

All 4 tasks strictly obey ZERO-FUTURE-LEAKAGE & ZERO-FINE-TUNING protocols:
  Task 1 (Causal Forecasting)    : first 12 of 48 frames visible -> forecast frames 12..47 PSNR vs persistence
                                   and linear extrapolation (single brightfield plane replicated to 7 planes,
                                   evaluated on F0 plane; saves forecast examples for 2 mouse oocytes).
  Task 2 (Maturation Age, 0-16h) : STRICT APPEARANCE-ONLY single-tubelet probe (temporal pos embedding fixed to
                                   tubelet 0 -> ZERO frame-index cue, ZERO full-video context!), 5-fold CV over
                                   all 466 mouse movies vs raw pixel baseline.
  Task 3 (L3 Cytoplasmic Speed)  : STRICT APPEARANCE-ONLY single-tubelet probe -> predict F11 Stokes RMS flow
                                   speed (um/min) on the 311 motion-detected movies (cons > 0.3), 5-fold CV over
                                   movies vs raw pixels & raw 2-frame pixel-diff RMS baseline!
  Task 4 (L1 Membrane Shrinkage) : STRICT APPEARANCE-ONLY single-tubelet probe -> predict F1g oolemma radius
                                   r_um(t) and shrinkage dr_um(t) = r_um(t) - r_um(0) across 466 movies, 5-fold CV.
Output: work/f12c/oocytor_zeroshot.json + work/f12c/oocytor_examples.npz
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f12 = load_mod("f12", os.path.join(HERE, "step_f12_mae.py"))
f12b = load_mod("f12b", os.path.join(HERE, "step_f12b_phys_mae.py"))

PROJ = f12b.PROJ
OUTD = os.path.join(PROJ, "work", "f12c")
C, T, S, TP, NT, NS = f12b.C, f12b.T, f12b.S, f12b.TP, f12b.NT, f12b.NS


def load_arm(rel_ck, is_old=False, dev="cuda"):
    p = os.path.join(PROJ, rel_ck)
    if not os.path.exists(p):
        return None
    ck = torch.load(p, map_location=dev)
    model = f12.TubeMAE().to(dev) if is_old else f12b.PhysTubeMAE(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def prep_oocytor_video(x_u8, dev):
    """(B, 48, 128, 128) uint8 -> (B, 7, 48, 128, 128) standardised float32 on GPU (single plane replicated to 7)."""
    v = torch.from_numpy(x_u8).to(dev).float().div_(255.0)
    B = v.shape[0]
    flat = v.view(B, -1)
    lo = torch.quantile(flat, 0.005, dim=1)[:, None, None, None]
    hi = torch.quantile(flat, 0.995, dim=1)[:, None, None, None]
    v = (v - lo) / (hi - lo).clamp(min=1e-6)
    mu = v.mean(dim=(1, 2, 3), keepdim=True)
    sd = v.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    v = (v - mu) / sd
    return v[:, None, :, :, :].expand(-1, C, -1, -1, -1).contiguous()


def pearson_r(a, b):
    ac, bc = a - a.mean(), b - b.mean()
    return float((ac * bc).sum() / (ac.norm() * bc.norm()).clamp(min=1e-8))


def cv_probe_over_movies(X, y, mov_idx, lams=(1.0, 10.0, 100.0, 1000.0), k=5, seed=7):
    """5-fold CV grouped strictly by movie (zero frames of test movie in training), selecting ridge lambda via
    inner fold on training movies. Returns (MAE, Pearson r)."""
    uniq = torch.unique(mov_idx)
    pred = torch.zeros_like(y)
    folds = f12b.kfold(uniq, k, seed=seed)
    for f_i, (tr_m, te_m) in enumerate(folds):
        tr = torch.isin(mov_idx, tr_m)
        te = torch.isin(mov_idx, te_m)
        Xtr, ytr, Xte = X[tr], y[tr], X[te]
        mu = Xtr.mean(0)
        sd = Xtr.std(0).clamp(min=1e-6)
        A, B = (Xtr - mu) / sd, (Xte - mu) / sd
        # Quick inner split (80/20 of training movies) to pick lambda without overfitting
        in_tr_m, in_va_m = f12b.kfold(tr_m, 5, seed=seed + 20 + f_i)[0]
        itr = torch.isin(mov_idx[tr], in_tr_m)
        iva = torch.isin(mov_idx[tr], in_va_m)
        best_l, best_mae = lams[1], 1e18
        for l in lams:
            m_ = f12b.ridge(A[itr], ytr[itr], l)
            mae_ = float((f12b.ridge_predict(m_, A[iva]) - ytr[iva]).abs().mean())
            if mae_ < best_mae:
                best_mae, best_l = mae_, l
        m_full = f12b.ridge(A, ytr, best_l)
        pred[te] = f12b.ridge_predict(m_full, B)
    return float((pred - y).abs().mean()), pearson_r(pred, y)


def extract_appear_only(model, x_all, dev):
    """Encode every 2-frame tubelet independently with temporal pos embedding fixed to slot 0
    (ZERO frame-index cue, ZERO full-video context) -> (N, NT, dim) CPU float32."""
    N = x_all.shape[0]
    pos = model.pos.view(1, NT, NS, -1)
    out_list = []
    with torch.no_grad():
        for i in range(N):
            x = prep_oocytor_video(x_all[i:i + 1], dev)                    # (1, 7, 48, 128, 128)
            tok3 = model.embed(f12b.to_tokens(x)).view(1, NT, NS, -1)
            t_app = (tok3 + pos[:, 0:1]).view(NT, NS, -1)                  # (24, 256, dim)
            for b in model.enc:
                t_app = b(t_app)
            z = model.enc_n(t_app).mean(1).float().cpu()                   # (24, dim)
            out_list.append(z)
    return torch.stack(out_list, dim=0)                                    # (N, 24, dim)


def eval_causal_zeroshot(model, x_all, mids, dev, n_eval=100):
    """Zero-shot causal-12 & tube-90% forecasting on first n_eval mouse oocytes."""
    sub_idx = np.linspace(0, x_all.shape[0] - 1, min(n_eval, x_all.shape[0])).astype(int)
    res = {}
    examples = None
    g_rng = torch.Generator(device=dev).manual_seed(2026)
    for kind, k in (("tube", 0), ("causal", 12)):
        pm_list, pb_list, pl_list = [], [], []
        for s in range(0, len(sub_idx), 8):
            ii = sub_idx[s:s + 8]
            x = prep_oocytor_video(x_all[ii], dev)
            B = x.shape[0]
            keep = f12b.make_keep(B, kind, dev, fixed_k=(k // TP if kind == "causal" else None),
                                  rng_torch=(g_rng if kind == "tube" else None))
            target = f12b.to_tokens(x)
            with torch.no_grad():
                out = model(x, keep).float()
            rec = f12b.from_tokens(torch.where(keep[:, :, None], target, out))
            # Evaluate on central F0 plane (channel 3) over masked pixels
            m_f0 = (f12b.from_tokens((~keep).float().unsqueeze(-1).expand_as(target)) > 0.5)[:, 3]
            pm_list.append(f12b.psnr(rec[:, 3][m_f0], x[:, 3][m_f0]))
            if kind == "tube":
                cp = f12b.from_tokens(f12b.nearest_visible_copy(x, keep))
                pb_list.append(f12b.psnr(cp[:, 3][m_f0], x[:, 3][m_f0]))
            else:
                pers, lin = f12b.extrapolate(x, k)
                pb_list.append(f12b.psnr(pers[:, 3][m_f0], x[:, 3][m_f0]))
                pl_list.append(f12b.psnr(lin[:, 3][m_f0], x[:, 3][m_f0]))
                if s == 0:
                    fr = [0, 11, 17, 23, 35, 47]
                    examples = dict(gt=x[:2, 3, fr].cpu().half().numpy(),
                                    pers=pers[:2, 3, fr].cpu().half().numpy(),
                                    model=rec[:2, 3, fr].cpu().half().numpy(),
                                    frames=np.array(fr), mids=mids[ii[:2]])
        res[f"{kind}_{k}"] = dict(model=float(np.mean(pm_list)),
                                  base=float(np.mean(pb_list)),
                                  lin=float(np.mean(pl_list)) if pl_list else float("nan"))
    return res, examples


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_p = os.path.join(OUTD, "oocytor48.npz")
    Z = np.load(cache_p)
    x_all = Z["x"]                                                         # (N, 48, 128, 128) uint8
    mids = Z["mids"]
    t_h = torch.as_tensor(Z["t_h"], dtype=torch.float32)                   # (N, 48)
    r_um = torch.as_tensor(Z["r_um"], dtype=torch.float32)                 # (N, 48)
    speed = torch.as_tensor(Z["speed"], dtype=torch.float32)               # (N, 48)
    cons_med = Z["cons_med"]
    N = x_all.shape[0]
    print(f"[ooc-zs] loaded {N} mouse oocyte movies on {dev}", flush=True)

    # Tubelet-level targets (mean over the 2 frames in each tubelet)
    y_t = t_h.view(N, NT, TP).mean(2)                                      # (N, 24)
    y_r = r_um.view(N, NT, TP).mean(2)
    y_dr = y_r - y_r[:, 0:1]                                               # shrinkage from start (um)
    y_sp = speed.view(N, NT, TP).mean(2)
    mov_grid = torch.arange(N)[:, None].expand(N, NT)
    det_mask = torch.as_tensor(cons_med > 0.3)[:, None].expand(N, NT)

    # Raw pixel baseline (8x8 pooled intensity + 2-frame temporal RMS diff, 65 dims)
    raw_f = []
    for i in range(N):
        v = torch.from_numpy(x_all[i]).float().div_(255.0)
        v = (v - v.mean()) / v.std().clamp(min=1e-6)
        v2 = v.view(NT, TP, S, S)
        p8 = F.adaptive_avg_pool2d(v2.mean(1)[:, None], (8, 8)).reshape(NT, 64)
        # 2-frame difference RMS in central 64x64 (gives raw baseline direct access to 2-frame motion!)
        q0, q1 = S // 4, 3 * S // 4
        drms = torch.sqrt(((v2[:, 1, q0:q1, q0:q1] - v2[:, 0, q0:q1, q0:q1]) ** 2).mean(dim=(1, 2), keepdim=False).clamp(min=1e-8))[:, None]
        raw_f.append(torch.cat([p8, drms], dim=1))
    X_raw = torch.stack(raw_f, dim=0)                                      # (N, 24, 65)

    def eval_probes(feats_3d, tag):
        Xf = feats_3d.reshape(-1, feats_3d.shape[-1])
        m_all = mov_grid.reshape(-1)
        yt_f = y_t.reshape(-1)
        yr_f = y_r.reshape(-1)
        ydr_f = y_dr.reshape(-1)
        ysp_f = y_sp.reshape(-1)
        ok_sp = det_mask.reshape(-1) & torch.isfinite(ysp_f)
        age_mae, age_r = cv_probe_over_movies(Xf, yt_f, m_all)
        sp_mae, sp_r = cv_probe_over_movies(Xf[ok_sp], ysp_f[ok_sp], m_all[ok_sp])
        r_mae, r_r = cv_probe_over_movies(Xf, yr_f, m_all)
        dr_mae, dr_r = cv_probe_over_movies(Xf, ydr_f, m_all)
        print(f"  {tag:18s} | age {age_mae:.2f}h (r={age_r:.3f}) | F11 speed {sp_mae:.4f} (r={sp_r:.3f}) | "
              f"F1g r_um {r_mae:.2f}um (r={r_r:.3f}) | dr_um {dr_mae:.2f}um (r={dr_r:.3f})", flush=True)
        return dict(age_mae=age_mae, age_r=age_r, speed_mae=sp_mae, speed_r=sp_r,
                    r_mae=r_mae, r_r=r_r, dr_mae=dr_mae, dr_r=dr_r)

    summary = {"n_movies": int(N), "n_speed_det": int((cons_med > 0.3).sum()), "arms": {}}
    print("\n=== CROSS-SPECIES ZERO-SHOT PROBES (STRICT APPEARANCE-ONLY, ZERO POS EMB, 5-FOLD OVER MOVIES) ===", flush=True)
    summary["arms"]["raw_pixels+2fdiff"] = {"probes": eval_probes(X_raw, "raw_pixels+2fdiff")}

    arm_specs = [
        ("f12_holdout", "work/f12_holdout/mae.pt", True),
        ("f12b_reg", "work/f12b_reg/mae_best.pt", False),
        ("f12b_phys", "work/f12b_phys/mae_best.pt", False),
        ("f12c_aux_only", "work/f12c_aux_only/mae_best.pt", False),
        ("f12b_phys_dyn", "work/f12b_phys_dyn/mae_best.pt", False),
        ("f12c_phys_dyn_20k", "work/f12c_phys_dyn_20k/mae_best.pt", False),
    ]
    all_ex = {}
    for name, rel_ck, is_old in arm_specs:
        model = load_arm(rel_ck, is_old=is_old, dev=dev)
        if model is None:
            print(f"  [skip] {name} not found ({rel_ck})")
            continue
        rc, ex = eval_causal_zeroshot(model, x_all, mids, dev, n_eval=100)
        feats = extract_appear_only(model, x_all, dev)
        pr = eval_probes(feats, name)
        summary["arms"][name] = {"recon": rc, "probes": pr}
        print(f"    -> zero-shot recon: tube90 {rc['tube_0']['model']:.2f} dB (copy {rc['tube_0']['base']:.2f}) | "
              f"causal12 {rc['causal_12']['model']:.2f} dB (pers {rc['causal_12']['base']:.2f}, lin {rc['causal_12']['lin']:.2f})", flush=True)
        if ex is not None:
            if "gt" not in all_ex:
                all_ex["gt"], all_ex["pers"], all_ex["frames"], all_ex["mids"] = ex["gt"], ex["pers"], ex["frames"], ex["mids"]
            all_ex[f"model_{name}"] = ex["model"]
        del model
        torch.cuda.empty_cache()

    out_j = os.path.join(OUTD, "oocytor_zeroshot.json")
    json.dump(summary, open(out_j, "w"), indent=1, default=float)
    if all_ex:
        np.savez_compressed(os.path.join(OUTD, "oocytor_examples.npz"), **all_ex)
    print(f"[ooc-zs] wrote {out_j} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
