#!/usr/bin/env python
"""audit_f12b_strict_causal.py -- Paranoid zero-future-leakage audit of ALL 4 arms:
  Arm 0: work/f12_holdout/mae.pt
  Arm 1: work/f12b_reg/mae_best.pt
  Arm 2: work/f12b_phys/mae_best.pt
  Arm 3: work/f12b_phys_dyn/mae_best.pt

Audits two potential future-frame leakage channels present when calling encode(x, keep=None):
  1) Clinical 48 h read-out: STRICTLY mask out all frames > 48 h BEFORE calling encode(x, keep=early48)
     AND standardise each video using ONLY its frames <= 48 h (zero access to any pixel or statistic > 48 h!).
     Also checks whether video length / frame count <= 48 h alone carries any signal (trivial baseline).
  2) Developmental age probe: compare full-video encode(x) vs STRICT causal-prefix encode (tubelet t only sees
     0..t, or single-tubelet encode where tubelet t sees ONLY itself + no pos? Note: pos embedding encodes
     relative frame index 0..23, so also check age MAE from raw frame index alone!).
"""
import importlib.util
import json
import os
import sys
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = "$HOME/projects/4dcell/scripts"


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f12 = load_mod("f12", os.path.join(HERE, "step_f12_mae.py"))
f12b = load_mod("f12b", os.path.join(HERE, "step_f12b_phys_mae.py"))
PROJ = f12b.PROJ
NT, NS, TP, C, T, S = f12b.NT, f12b.NS, f12b.TP, f12b.C, f12b.T, f12b.S


def load_arm(name, rel_ck, is_old=False, dev="cuda"):
    ck = torch.load(os.path.join(PROJ, rel_ck), map_location=dev)
    if is_old:
        m = f12.TubeMAE().to(dev)
    else:
        m = f12b.PhysTubeMAE(**ck["cfg"]).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def encode_strict_48h(model, vid, hours, dev):
    """For each embryo i:
      - Find tubelets with hours[i, t*2] <= 48.0 (at least tubelet 0).
      - Standardise video x[i] using ONLY frames 0 .. 2*k_48 (ZERO access to any frame > 48 h!).
      - Pass ONLY those visible tubelets (keep_i = True for t < k_48, False for t >= k_48) to model.encode(x, keep)!
      - Average encoder token outputs over those <= 48 h tokens.
    """
    N = len(vid)
    t_tok = torch.arange(NT) * TP
    early48 = torch.isfinite(hours[:, t_tok]) & (hours[:, t_tok] <= 48.0)
    early48[:, 0] = True
    feats = []
    with torch.no_grad():
        for i in range(N):
            # Contiguous prefix of tubelets <= 48 h
            vis_t = early48[i]                                            # (NT,) bool
            last_t = int(torch.nonzero(vis_t)[-1])
            n_fr = min(T, (last_t + 1) * TP)
            # Load raw uint8 ONLY up to n_fr, compute p0.5/p99.5 ONLY on 0..n_fr!
            raw = vid.x[i, :, :n_fr].astype(np.float32) / 255.0
            lo, hi = np.percentile(raw, 0.5), np.percentile(raw, 99.5)
            raw = (raw - lo) / max(hi - lo, 1e-6)
            raw = (raw - raw.mean()) / max(float(raw.std()), 1e-6)
            # Place into (1, C, T, S, S) with zeros after n_fr (never attended to because keep=False!)
            x_pad = torch.zeros(1, C, T, S, S, device=dev, dtype=torch.float32)
            x_pad[0, :, :n_fr] = torch.from_numpy(raw).to(dev)
            keep = torch.zeros(1, NT, NS, dtype=torch.bool, device=dev)
            keep[0, vis_t] = True
            z = model.encode(x_pad, keep.view(1, NT * NS))                # (1, n_vis*NS, dim)
            feats.append(z.float().mean(1).cpu()[0])
    return torch.stack(feats, dim=0)                                      # (N, dim)


def encode_single_tubelet_nopos_check(model, vid, hours, dev, emb_subset):
    """Also check frame age MAE when encoding EACH tubelet independently (only 1 tubelet visible -> zero access
    to future frames OR total video length, still keeps its own pos embedding; AND with pos_t zeroed -> pure
    visual appearance without frame index!)."""
    t_tok = torch.arange(NT) * TP
    f_single, f_appear, ys, embs = [], [], [], []
    with torch.no_grad():
        for i in emb_subset:
            i = int(i)
            x = vid.get_batch_gpu([i], dev, aug=False)                    # (1, C, T, S, S)
            tok = model.embed(f12b.to_tokens(x))                          # (1, NT*NS, dim)
            pos = model.pos.view(1, NT, NS, -1)
            tok3 = tok.view(1, NT, NS, -1)
            # Appearance-only: use temporal pos of tubelet 0 for EVERY tubelet (removes frame-index cue completely!)
            t_app = (tok3 + pos[:, 0:1]).view(NT, NS, -1)                 # batch = NT independent single-tubelet clips
            for b in model.enc:
                t_app = b(t_app)
            z_app = model.enc_n(t_app).mean(1).float().cpu()              # (NT, dim)
            # Single-tubelet with its own pos
            t_one = (tok3 + pos).view(NT, NS, -1)
            for b in model.enc:
                t_one = b(t_one)
            z_one = model.enc_n(t_one).mean(1).float().cpu()              # (NT, dim)

            ok = torch.isfinite(hours[i, t_tok])
            if ok.any():
                f_single.append(z_one[ok])
                f_appear.append(z_app[ok])
                ys.append(hours[i, t_tok][ok])
                embs.append(torch.full((int(ok.sum()),), i, dtype=torch.long))
    return torch.cat(f_single), torch.cat(f_appear), torch.cat(ys), torch.cat(embs)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vid = f12b.Videos()
    meta = vid.meta
    N = len(vid)
    train_emb, val_emb, test_emb = f12b.split_three_way(N, seed=0, val_frac=0.10)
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
    gnum = {k: torch.as_tensor(np.array([{"A": 3, "B": 2, "C": 1}.get(str(v).strip(), np.nan) for v in meta[k]], np.float32))
            for k in ("TE", "ICM")}

    # Trivial baseline: number of frames <= 48 h (tests if sampling rate / total culture duration leaks through count!)
    early48 = torch.isfinite(hours[:, t_tok]) & (hours[:, t_tok] <= 48.0); early48[:, 0] = True
    n_early = early48.float().sum(1, keepdim=True)
    print("=== TRIVIAL BASELINE: count of tubelets <= 48 h ONLY (checks sampling-rate / t_last confounding!) ===")
    s_tb = torch.nonzero(tb_known).squeeze(1)
    s_r = torch.nonzero(cultured).squeeze(1)
    p_tb_n, _ = f12b.nested_cv_readout(n_early[s_tb], tb[s_tb], logistic=False)
    p_r_n, _ = f12b.nested_cv_readout(n_early[s_r], by112[s_r].float(), logistic=True)
    print(f"  n_early_tubelets ONLY | tB MAE = {float((p_tb_n - tb[s_tb]).abs().mean()):.3f} h | by112 AUC = {f12b.auc(by112[s_r], p_r_n):.3f}")

    # Frame index ONLY baseline for age probe
    ok_all = torch.isfinite(hours[:, t_tok])
    emb_all = torch.nonzero(ok_all)[:, 0]
    tok_idx = torch.nonzero(ok_all)[:, 1:2].float()
    y_all = hours[:, t_tok][ok_all]
    tr_m, te_m = torch.isin(emb_all, tr563), torch.isin(emb_all, test_emb)
    age_idx_only = float((f12b.ridge_predict(f12b.ridge(tok_idx[tr_m], y_all[tr_m], 1.0), tok_idx[te_m]) - y_all[te_m]).abs().mean())
    print(f"  tubelet_index ONLY    | strict unseen-141 age MAE = {age_idx_only:.2f} h (raw pixels = 26.74 h)\n")

    arms = [
        ("f12_holdout", "work/f12_holdout/mae.pt", True),
        ("f12b_reg", "work/f12b_reg/mae_best.pt", False),
        ("f12b_phys", "work/f12b_phys/mae_best.pt", False),
        ("f12c_aux_only", "work/f12c_aux_only/mae_best.pt", False),
        ("f12b_phys_dyn", "work/f12b_phys_dyn/mae_best.pt", False),
        ("f12c_phys_dyn_20k", "work/f12c_phys_dyn_20k/mae_best.pt", False),
    ]
    audit_res = {}
    print("=== STRICT ZERO-FUTURE-FRAME AUDIT (encode ONLY frames <= 48 h, standardise ONLY <= 48 h!) ===")
    for name, rel_ck, is_old in arms:
        if not os.path.exists(os.path.join(PROJ, rel_ck)):
            continue
        model = load_arm(name, rel_ck, is_old=is_old, dev=dev)
        fe_strict = encode_strict_48h(model, vid, hours, dev)
        # Clinical read-outs on strict <= 48 h features
        s_tbb = torch.nonzero(tb_known & morph_ok).squeeze(1)
        s_rb = torch.nonzero(cultured & morph_ok).squeeze(1)
        s_te = torch.nonzero(torch.isfinite(gnum["TE"])).squeeze(1)
        s_icm = torch.nonzero(torch.isfinite(gnum["ICM"])).squeeze(1)
        p_tb, _ = f12b.nested_cv_readout(fe_strict[s_tb], tb[s_tb], logistic=False)
        pf_tb, w_tb = f12b.nested_cv_fusion(fe_strict[s_tbb], morph_x[s_tbb], tb[s_tbb], logistic=False)
        p_r, _ = f12b.nested_cv_readout(fe_strict[s_r], by112[s_r].float(), logistic=True)
        pf_r, w_r = f12b.nested_cv_fusion(fe_strict[s_rb], morph_x[s_rb], by112[s_rb].float(), logistic=True)
        p_te, _ = f12b.nested_cv_readout(fe_strict[s_te], gnum["TE"][s_te], logistic=False)
        p_icm, _ = f12b.nested_cv_readout(fe_strict[s_icm], gnum["ICM"][s_icm], logistic=False)

        # Appearance-only single-tubelet age probe (zero temporal position embedding, zero other frames!)
        f_one, f_app, ya, ea = encode_single_tubelet_nopos_check(model, vid, hours, dev, torch.arange(N))
        tr_a, te_a = torch.isin(ea, tr563), torch.isin(ea, test_emb)
        age_one_141 = float((f12b.ridge_predict(f12b.ridge(f_one[tr_a], ya[tr_a], 10.0), f_one[te_a]) - ya[te_a]).abs().mean())
        age_app_141 = float((f12b.ridge_predict(f12b.ridge(f_app[tr_a], ya[tr_a], 10.0), f_app[te_a]) - ya[te_a]).abs().mean())

        d = dict(
            tb_feat=float((p_tb - tb[s_tb]).abs().mean()),
            tb_fuse=float((pf_tb - tb[s_tbb]).abs().mean()),
            tb_w=w_tb,
            reach_feat=f12b.auc(by112[s_r], p_r),
            reach_fuse=f12b.auc(by112[s_rb], pf_r),
            reach_w=w_r,
            te_feat=float((p_te - gnum["TE"][s_te]).abs().mean()),
            icm_feat=float((p_icm - gnum["ICM"][s_icm]).abs().mean()),
            age_single_tok_141=age_one_141,
            age_appear_only_141=age_app_141,
        )
        audit_res[name] = d
        print(f"  {name:14s} | strict48 tB {d['tb_feat']:.3f} (fuse {d['tb_fuse']:.3f}, w={w_tb:.2f}) | "
              f"by112 {d['reach_feat']:.3f} (fuse {d['reach_fuse']:.3f}, w={w_r:.2f}) | "
              f"TE {d['te_feat']:.3f} ICM {d['icm_feat']:.3f} | "
              f"age_141(1tok={age_one_141:.2f}h, APPEAR_ONLY={age_app_141:.2f}h)", flush=True)
    outp = os.path.join(PROJ, "work", "f12c", "strict_causal_audit_6arms.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(audit_res, open(outp, "w"), indent=1)
    # Also keep backwards-compatible copy in work/f12b_phys_dyn/
    json.dump(audit_res, open(os.path.join(PROJ, "work", "f12b_phys_dyn", "strict_causal_audit.json"), "w"), indent=1)
    print(f"[audit] wrote {outp}")


if __name__ == "__main__":
    main()
