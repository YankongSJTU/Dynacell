#!/usr/bin/env python
"""step_f15c_xspecies_decoder.py -- experiment C of the expert review: is the cross-species pixel-decoding
deficit (frozen human-embryo encoder -> mouse oocyte brightfield, below persistence) a property of the
encoder's latent space or of the decoder's output domain?

Protocol: the PhysTubeMAE encoder (embed + pos + 6 blocks + final norm) of f12c_phys_dyn_20k is kept
100% frozen. Only the lightweight decoder (proj, mask token, decoder pos, 3 blocks, head) is trained on
the 466 Oocytor movies under strict 5-fold movie-grouped cross-validation (zero frames of a test movie in
training), with two initialisations: 'ft' (start from the pretrained decoder) and 'scratch' (a fresh
decoder). Same masking (tube 90% / causal mix), augmentations and biophysical losses (dt, gxy; dz is
identically zero on a replicated plane) as pretraining. Test PSNR on masked central-plane pixels, with
the SAME mask realisation for the zero-shot decoder, the fine-tuned decoders and the nearest-copy /
persistence baselines (paired per movie).

Outputs: work/f15/f15c_decoder.json, results/table_f15c_xspecies_decoder.csv
Run on a GPU node: python -I scripts/step_f15c_xspecies_decoder.py [--steps 300]
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
OUTD = os.path.join(PROJ, "work", "f15")
RES = os.path.join(PROJ, "results")
os.makedirs(OUTD, exist_ok=True)
os.makedirs(RES, exist_ok=True)
spec = importlib.util.spec_from_file_location("f12b", os.path.join(PROJ, "scripts", "step_f12b_phys_mae.py"))
f12b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f12b)
C, T, S, TP, NT, NS = f12b.C, f12b.T, f12b.S, f12b.TP, f12b.NT, f12b.NS
CKPT = os.path.join(PROJ, "work", "f12c_phys_dyn_20k", "mae_best.pt")


def prep_oocytor_video(x_u8, dev):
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


def decode(model, z, keep):
    """the decoder half of PhysTubeMAE.forward (z = detached encoder output)"""
    B, nv, _ = z.shape
    order = torch.argsort((~keep).int(), dim=1, stable=True)
    full = torch.cat([z, model.mask_tok.expand(B, NT * NS - nv, -1).to(z.dtype)], 1)
    d = model.proj(full) + model.dpos[0][order]
    for b in model.dec:
        d = b(d)
    out = model.head(model.dec_n(d))
    back = torch.argsort(order, dim=1)
    return out.gather(1, back[:, :, None].expand(-1, -1, out.shape[-1]))


def load_model(dev):
    ck = torch.load(CKPT, map_location=dev)
    m = f12b.PhysTubeMAE(**ck["cfg"]).to(dev)
    m.load_state_dict(ck["model"])
    return m, ck["cfg"]


def freeze_encoder(m):
    """everything that is not a decoder parameter (embed, pos, encoder blocks, enc_n, phys_head) is frozen"""
    for n, p in m.named_parameters():
        p.requires_grad_(any(n.startswith(k) for k in DEC_PREFIX))


DEC_PREFIX = ("proj.", "mask_tok", "dpos", "dec.", "dec_n", "head.")


def fresh_decoder(m, cfg, seed):
    """copy the decoder parameters of a freshly initialised model into m (encoder untouched)"""
    torch.manual_seed(seed)
    fr = f12b.PhysTubeMAE(**cfg)
    fr_sd = fr.state_dict()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if any(n.startswith(k) for k in DEC_PREFIX):
                p.copy_(fr_sd[n])
    return m


@torch.no_grad()
def eval_models(models, x_all, idx, dev, kind, k=12):
    """masked central-plane PSNR per movie for several decoders + baselines under ONE mask realisation"""
    g_rng = torch.Generator(device=dev).manual_seed(2026)
    out = {n: [] for n in models}
    base, lin = [], []
    for s in range(0, len(idx), 8):
        ii = idx[s:s + 8]
        x = prep_oocytor_video(x_all[ii], dev)
        B = x.shape[0]
        keep = f12b.make_keep(B, kind, dev, fixed_k=(k // TP if kind == "causal" else None),
                              rng_torch=(g_rng if kind == "tube" else None))
        target = f12b.to_tokens(x)
        z = models["zeroshot"].encode(x, keep).detach()
        m_f0 = (f12b.from_tokens((~keep).float().unsqueeze(-1).expand_as(target)) > 0.5)[:, 3]
        for n, m in models.items():
            rec = f12b.from_tokens(torch.where(keep[:, :, None], target, decode(m, z, keep).float()))
            out[n].extend(f12b.psnr(rec[b, 3][m_f0[b]], x[b, 3][m_f0[b]]) for b in range(B))     # per movie
        if kind == "tube":
            cp = f12b.from_tokens(f12b.nearest_visible_copy(x, keep))
            base.extend(f12b.psnr(cp[b, 3][m_f0[b]], x[b, 3][m_f0[b]]) for b in range(B))
        else:
            pers, ln = f12b.extrapolate(x, k)
            base.extend(f12b.psnr(pers[b, 3][m_f0[b]], x[b, 3][m_f0[b]]) for b in range(B))
            lin.extend(f12b.psnr(ln[b, 3][m_f0[b]], x[b, 3][m_f0[b]]) for b in range(B))
    res = {n: np.array(v, np.float64) for n, v in out.items()}
    res["base"] = np.array(base, np.float64)
    res["lin"] = np.array(lin, np.float64) if lin else np.full(len(idx), np.nan)
    return res


def train_decoder(m, x_all, tr_idx, va_idx, dev, steps, lr, seed, bs=4):
    rng = np.random.RandomState(seed)
    params = [p for p in m.parameters() if p.requires_grad]
    assert all(not p.requires_grad for n, p in m.named_parameters() if not any(n.startswith(k) for k in DEC_PREFIX))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    best, best_state, hist = -1e9, None, []
    zeroshot = {"zeroshot": m}
    for step in range(steps):
        lr_t = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * step / steps))) * min(1.0, (step + 1) / 20)
        for g in opt.param_groups:
            g["lr"] = lr_t
        idx = rng.choice(tr_idx, bs)
        x = prep_oocytor_video(x_all[idx], dev)
        x = f12b.gpu_augment(x, strong_aug=True)
        B = x.shape[0]
        keep = f12b.make_keep(B, "tube" if rng.random() < 0.5 else "causal", dev)
        target = f12b.to_tokens(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = decode(m, m.encode(x, keep).detach(), keep)
            loss, _ = f12b.biophysical_losses(out, target, x, keep, lam_dt=1.0, lam_dz=0.0, lam_gxy=0.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        hist.append(float(loss))
        if (step + 1) % 50 == 0 or step == steps - 1:
            m.eval()
            v = float(eval_models(zeroshot, x_all, va_idx, dev, "tube")["zeroshot"].mean())
            m.train()
            if v > best:
                best = v
                best_state = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    if best_state is not None:
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n in best_state:
                    p.copy_(best_state[n])
    return best, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--ckpt", default="", help="encoder checkpoint (default: the 20k paper arm); e.g. work/f12d_phys_dyn_60k_s0/mae_last.pt for the 60k model (review 2026-12-28, minor 3)")
    ap.add_argument("--tag", default="", help="output suffix: f15c_decoder_<tag>.json / table_f15c_xspecies_decoder_<tag>.csv")
    a = ap.parse_args()
    global CKPT
    if a.ckpt:
        CKPT = a.ckpt if os.path.isabs(a.ckpt) else os.path.join(PROJ, a.ckpt)
    sfx = f"_{a.tag}" if a.tag else ""
    dev = torch.device("cuda")
    Z = np.load(os.path.join(PROJ, "work", "f12c", "oocytor48.npz"))
    x_all = Z["x"]
    N = len(x_all)
    print(f"[f15c] {N} oocyte movies; decoder-only training, encoder 100% frozen (steps={a.steps}); encoder {CKPT}", flush=True)
    folds = f12b.kfold(torch.arange(N), 5, seed=7)[:a.folds]
    oof = {key: {n: np.full(N, np.nan) for n in ("zeroshot", "ft", "scratch", "base", "lin")}
           for key in ("tube90", "causal12")}
    log = {}
    t0 = time.time()
    for f_i, (tr, te) in enumerate(folds):
        tr_np, te_np = tr.numpy(), te.numpy()
        rng = np.random.RandomState(500 + f_i)
        perm = rng.permutation(len(tr_np))
        n_va = max(8, int(round(0.1 * len(tr_np))))
        va_np, tr_sub = tr_np[perm[:n_va]], tr_np[perm[n_va:]]
        models = {}
        m_zs, cfg = load_model(dev)
        m_zs.eval()
        models["zeroshot"] = m_zs
        for variant in ("ft", "scratch"):
            m, _ = load_model(dev)
            freeze_encoder(m)
            if variant == "scratch":
                m = fresh_decoder(m, cfg, 1000 + f_i)
            m.train()
            best, hist = train_decoder(m, x_all, tr_sub, va_np, dev, a.steps, 1e-4 if variant == "ft" else 3e-4, seed=77 + f_i)
            m.eval()
            models[variant] = m
            log[f"{variant}_fold{f_i}"] = dict(best_val=best, first=float(hist[0]), last=float(np.mean(hist[-10:])))
        for kind, key in (("tube", "tube90"), ("causal", "causal12")):
            r = eval_models(models, x_all, te_np, dev, kind)
            for n in r:
                oof[key][n][te_np] = r[n]
        print(f"  fold {f_i} (n_te={len(te_np)}): inner-val tube PSNR ft {log[f'ft_fold{f_i}']['best_val']:.2f} / scratch "
              f"{log[f'scratch_fold{f_i}']['best_val']:.2f} | test tube90 zero-shot {np.nanmean(oof['tube90']['zeroshot'][te_np]):.2f} "
              f"-> ft {np.nanmean(oof['tube90']['ft'][te_np]):.2f} / scratch {np.nanmean(oof['tube90']['scratch'][te_np]):.2f} "
              f"(nearest-copy {np.nanmean(oof['tube90']['base'][te_np]):.2f}) | causal-12 zero-shot "
              f"{np.nanmean(oof['causal12']['zeroshot'][te_np]):.2f} -> ft {np.nanmean(oof['causal12']['ft'][te_np]):.2f} / scratch "
              f"{np.nanmean(oof['causal12']['scratch'][te_np]):.2f} (persistence {np.nanmean(oof['causal12']['base'][te_np]):.2f})  "
              f"({time.time() - t0:.0f}s)", flush=True)
        del models, m, m_zs
        torch.cuda.empty_cache()
    # summaries with movie-bootstrap CIs of the paired gains
    summary, rg = {}, np.random.default_rng(0)
    for key in ("tube90", "causal12"):
        ok = np.isfinite(oof[key]["zeroshot"])
        summary[key] = {"n_movies": int(ok.sum()), "zeroshot": float(np.nanmean(oof[key]["zeroshot"])),
                        "base": float(np.nanmean(oof[key]["base"])), "linear": float(np.nanmean(oof[key]["lin"]))}
        for variant in ("ft", "scratch"):
            d = oof[key][variant][ok] - oof[key]["zeroshot"][ok]
            boots = np.array([d[rg.integers(0, len(d), len(d))].mean() for _ in range(2000)])
            db = oof[key][variant][ok] - oof[key]["base"][ok]
            summary[key][variant] = dict(model=float(np.nanmean(oof[key][variant])),
                                         gain_vs_zeroshot=float(d.mean()), gain_ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                         gain_vs_baseline=float(db.mean()),
                                         share_above_baseline=float(np.mean(oof[key][variant][ok] > oof[key]["base"][ok])))
    results = dict(summary=summary, log=log, oof={k: {n: v.tolist() for n, v in d.items()} for k, d in oof.items()},
                   steps=a.steps, n_folds=len(folds), ckpt=CKPT)
    with open(os.path.join(OUTD, f"f15c_decoder{sfx}.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(RES, f"table_f15c_xspecies_decoder{sfx}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mask", "decoder", "model_psnr_db", "baseline_psnr_db", "linear_psnr_db", "gain_vs_zeroshot_db",
                    "gain_ci_lo", "gain_ci_hi", "gain_vs_baseline_db", "share_movies_above_baseline", "n_movies"])
        for key in ("tube90", "causal12"):
            s = summary[key]
            w.writerow([key, "zero-shot (pretrained decoder)", f"{s['zeroshot']:.3f}", f"{s['base']:.3f}", f"{s['linear']:.3f}",
                        "0", "", "", f"{s['zeroshot'] - s['base']:+.3f}", "", s["n_movies"]])
            for variant in ("ft", "scratch"):
                r = s[variant]
                w.writerow([key, f"{variant} (encoder frozen)", f"{r['model']:.3f}", f"{s['base']:.3f}", f"{s['linear']:.3f}",
                            f"{r['gain_vs_zeroshot']:+.3f}", f"{r['gain_ci'][0]:+.3f}", f"{r['gain_ci'][1]:+.3f}",
                            f"{r['gain_vs_baseline']:+.3f}", f"{r['share_above_baseline']:.3f}", s["n_movies"]])
    print("\n=== F15c summary (masked central-plane PSNR, dB; 5-fold movie-grouped OOF, paired masks) ===")
    for key in ("tube90", "causal12"):
        s = summary[key]
        lab = "nearest-copy" if key == "tube90" else "persistence"
        print(f"  {key:9s}: zero-shot {s['zeroshot']:.2f} | decoder-ft {s['ft']['model']:.2f} (gain {s['ft']['gain_vs_zeroshot']:+.2f} "
              f"[{s['ft']['gain_ci'][0]:+.2f},{s['ft']['gain_ci'][1]:+.2f}]) | decoder-scratch {s['scratch']['model']:.2f} (gain "
              f"{s['scratch']['gain_vs_zeroshot']:+.2f} [{s['scratch']['gain_ci'][0]:+.2f},{s['scratch']['gain_ci'][1]:+.2f}]) | "
              f"{lab} {s['base']:.2f} | linear {s['linear']:.2f} | ft > {lab} in {100 * s['ft']['share_above_baseline']:.0f}% of movies")
    print("F15C-ALL-DONE", flush=True)


if __name__ == "__main__":
    main()
