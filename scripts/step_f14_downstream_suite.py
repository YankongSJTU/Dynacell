#!/usr/bin/env python
"""step-F14: Clinical & Biological Downstream Suite for MedIA / IEEE TMI submission.

Runs four zero-leakage downstream evaluations using the existing Nantes 7-plane cohort
and frozen encoders (Ours 8.1M phys+dyn 20k, reg 8.1M, DINOv2-base 86.6M,
ViT-MAE-base 85.8M, VideoMAE-base 86.2M):
  1) 16-phase morphokinetic stage classification (strict single-tubelet appearance-only, 5-fold embryo CV)
  2) Strict causal time-horizon curves (24h, 36h, 48h, 60h, 72h; frames > H physically truncated)
  3) Few-shot label-efficiency curves (10%, 25%, 50%, 100% training labels, 15 repeats)
  4) Clinical decision utility: Kaplan-Meier blastulation stratification (log-rank p),
     Decision Curve Analysis (DCA)

Outputs:
  - work/f14/feats_{tag}.npz, work/f14/downstream_results.json
  - results/table_f14_downstream.csv
  - results/fig6_clinical_downstream.png (300 DPI)
"""
import csv
import importlib.util
import json
import os
import sys
import time
import numpy as np
import torch
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
WORK12 = os.path.join(PROJ, "work", "f12")
WORK13 = os.path.join(PROJ, "work", "f13", "ext_feats")
OUTD = os.path.join(PROJ, "work", "f14")
RES = os.path.join(PROJ, "results")
os.makedirs(OUTD, exist_ok=True)
os.makedirs(RES, exist_ok=True)

spec = importlib.util.spec_from_file_location("f12b", os.path.join(PROJ, "scripts", "step_f12b_phys_mae.py"))
f12b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f12b)

NT, TP = f12b.NT, f12b.TP
HORIZONS = [24.0, 36.0, 48.0, 60.0, 72.0]
ARMS = ["dinov2_base", "vit_mae_base", "videomae_base", "reg_8k", "ours_20k"]
CKPTS = {
    "ours_20k": os.path.join(PROJ, "work", "f12c_phys_dyn_20k", "mae_best.pt"),
    "reg_8k": os.path.join(PROJ, "work", "f12b_reg", "mae_best.pt"),
}


def load_arm(path, dev):
    ck = torch.load(path, map_location=dev)
    m = f12b.PhysTubeMAE(**ck["cfg"]).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


@torch.no_grad()
def encode_strict_H(model, vid, hours, H, dev):
    """STRICT causal horizon-H features (zero future-frame access): per embryo load raw uint8 ONLY up to the last
    frame with hours <= H, standardise ONLY on that prefix, pass ONLY those tubelets to encode(x, keep), and average
    the encoder tokens over them. Mirrors audit_f12b_strict_causal.encode_strict_48h."""
    N = len(vid)
    t_tok = np.arange(NT) * TP
    vis_np = np.isfinite(hours[:, t_tok]) & (hours[:, t_tok] <= H)
    vis_np[:, 0] = True
    vis = torch.from_numpy(vis_np)
    feats = []
    for i in range(N):
        last_t = int(torch.nonzero(vis[i])[-1])
        n_fr = min(f12b.T, (last_t + 1) * TP)
        raw = vid.x[i, :, :n_fr].astype(np.float32) / 255.0
        lo, hi = np.percentile(raw, 0.5), np.percentile(raw, 99.5)
        raw = (raw - lo) / max(hi - lo, 1e-6)
        raw = (raw - raw.mean()) / max(float(raw.std()), 1e-6)
        x_pad = torch.zeros(1, f12b.C, f12b.T, f12b.S, f12b.S, device=dev)
        x_pad[0, :, :n_fr] = torch.from_numpy(raw).to(dev)
        keep = torch.zeros(1, NT, f12b.NS, dtype=torch.bool, device=dev)
        keep[0, vis[i].to(dev)] = True
        z = model.encode(x_pad, keep.view(1, NT * f12b.NS))
        feats.append(z.float().mean(1).cpu()[0])
    return torch.stack(feats, dim=0).numpy().astype(np.float32)          # (N, dim)


@torch.no_grad()
def encode_single_tubelet_nopos(model, vid, dev):
    """Strict single-tubelet PURE-APPEARANCE features: every tubelet encoded independently with the temporal pos
    embedding of tubelet 0 (zero frame-index cue, zero access to any other frame). Mirrors
    audit_f12b_strict_causal.encode_single_tubelet_nopos_check (z_app)."""
    N = len(vid)
    out = np.zeros((N, NT, model.dim), dtype=np.float32)
    pos = model.pos.view(1, NT, f12b.NS, -1)
    for i in range(N):
        x = vid.get_batch_gpu([i], dev, aug=False)                        # (1, C, T, S, S)
        tok3 = model.embed(f12b.to_tokens(x)).view(1, NT, f12b.NS, -1)
        t_app = (tok3 + pos[:, 0:1]).view(NT, f12b.NS, -1)
        for b in model.enc:
            t_app = b(t_app)
        out[i] = model.enc_n(t_app).mean(1).float().cpu().numpy()
    return out


def load_our_features(tag, vid, hours, dev):
    cache_path = os.path.join(OUTD, f"feats_{tag}.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return d["tok"].astype(np.float32), {H: d[f"h{int(H)}"].astype(np.float32) for H in HORIZONS}
    t0 = time.time()
    model = load_arm(CKPTS[tag], dev)
    print(f"  [{tag}] single-tubelet appearance features ...", flush=True)
    tok = encode_single_tubelet_nopos(model, vid, dev)
    hor = {}
    for H in HORIZONS:
        hor[H] = encode_strict_H(model, vid, hours, H, dev)
        print(f"  [{tag}] strict <= {H:.0f} h features done ({time.time() - t0:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    np.savez_compressed(cache_path, tok=tok.astype(np.float16),
                        **{f"h{int(H)}": hor[H].astype(np.float32) for H in HORIZONS})
    return tok, hor


def load_ext_features(name, hours):
    d = np.load(os.path.join(WORK13, f"{name}.npz"))
    tok = d["nantes_tok"].astype(np.float32)                              # (704, 24, 768)
    t_tok = np.arange(NT) * TP
    hor = {}
    for H in HORIZONS:
        mask = np.isfinite(hours[:, t_tok]) & (hours[:, t_tok] <= H)
        mask[:, 0] = True
        w = mask.astype(np.float32)
        hor[H] = (tok * w[:, :, None]).sum(1) / w.sum(1, keepdims=True)   # frames encoded independently -> causal by construction
    return tok, hor


def build_phase_labels(meta):
    """Ground-truth morphokinetic phase (0..15) of every tubelet, or -1 where unlabelled / between phases."""
    hours = meta["hours"]
    ps, pe = meta["phase_start_h"], meta["phase_end_h"]
    h_tok = hours[:, np.arange(NT) * TP]
    y = np.full(h_tok.shape, -1, dtype=np.int64)
    for i in range(h_tok.shape[0]):
        for ti in range(NT):
            h = h_tok[i, ti]
            if not np.isfinite(h):
                continue
            for p in range(ps.shape[1]):
                if np.isfinite(ps[i, p]) and np.isfinite(pe[i, p]) and ps[i, p] <= h <= pe[i, p]:
                    y[i, ti] = p
                    break
    return y


def eval_16phase_staging(tok_feats, y_phase, folds):
    N, _, D = tok_feats.shape
    y_true_all, y_pred_all = [], []
    for tr_e, te_e in folds:
        X_tr = tok_feats[tr_e].reshape(-1, D)
        y_tr = y_phase[tr_e].reshape(-1)
        m_tr = y_tr >= 0
        X_te = tok_feats[te_e].reshape(-1, D)
        y_te = y_phase[te_e].reshape(-1)
        m_te = y_te >= 0
        sc = StandardScaler()
        clf = LogisticRegression(C=0.1, max_iter=500)
        clf.fit(sc.fit_transform(X_tr[m_tr]), y_tr[m_tr])
        y_true_all.append(y_te[m_te])
        y_pred_all.append(clf.predict(sc.transform(X_te[m_te])))
    yt, yp = np.concatenate(y_true_all), np.concatenate(y_pred_all)
    present = np.unique(yt)
    return {
        "n_tubelets": int(len(yt)),
        "acc": float(accuracy_score(yt, yp)),
        "adj1_acc": float(np.mean(np.abs(yt - yp) <= 1)),
        "bal_acc": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", labels=present, zero_division=0)),
    }


def nested_ridge_oof(X, y, folds, lams=(1.0, 10.0, 100.0, 1000.0, 1e4)):
    oof = np.zeros(len(y))
    for tr, te in folds:
        sc = StandardScaler()
        Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
        best_lam, best_mae = lams[0], 1e9
        idx = np.arange(len(tr))
        for lam in lams:
            p_in = np.zeros(len(tr))
            for k in range(3):
                va = idx % 3 == k
                p_in[va] = Ridge(alpha=lam).fit(Xtr[~va], y[tr][~va]).predict(Xtr[va])
            mae = np.mean(np.abs(p_in - y[tr]))
            if mae < best_mae:
                best_mae, best_lam = mae, lam
        oof[te] = Ridge(alpha=best_lam).fit(Xtr, y[tr]).predict(Xte)
    return oof


def nested_logreg_oof(X, y, folds, Cs=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    oof = np.zeros(len(y))
    for tr, te in folds:
        sc = StandardScaler()
        Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
        best_c, best_auc = Cs[0], -1.0
        idx = np.arange(len(tr))
        for c in Cs:
            p_in = np.zeros(len(tr))
            for k in range(3):
                va = idx % 3 == k
                p_in[va] = LogisticRegression(C=c, max_iter=500).fit(Xtr[~va], y[tr][~va]).predict_proba(Xtr[va])[:, 1]
            auc = roc_auc_score(y[tr], p_in)
            if auc > best_auc:
                best_auc, best_c = auc, c
        oof[te] = LogisticRegression(C=best_c, max_iter=500).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    return oof


def build_morpho_features(meta, H=48.0):
    """Strict <=H morphokinetic covariates: for each of the 16 phases, (occurred by H, start time / H)."""
    ps = meta["phase_start_h"]
    occ = (np.isfinite(ps) & (ps <= H)).astype(np.float32)
    t_val = np.where(occ > 0, ps, H) / H
    return np.concatenate([occ, t_val], axis=1)


def km_and_logrank(times, events, groups):
    """Kaplan-Meier cumulative incidence per group + K-sample Mantel-Cox log-rank test."""
    uniq_t = np.sort(np.unique(times[events == 1]))
    G = np.unique(groups)
    curves = {}
    for g in G:
        tg, eg = times[groups == g], events[groups == g]
        S, xs, ys = 1.0, [0.0], [0.0]
        for t in uniq_t:
            n_risk = np.sum(tg >= t)
            d = np.sum((tg == t) & (eg == 1))
            if n_risk > 0 and d > 0:
                S *= 1.0 - d / n_risk
            xs.append(float(t))
            ys.append(float(1.0 - S))
        curves[int(g)] = (xs, ys)

    O, E = np.zeros(len(G)), np.zeros(len(G))
    V = np.zeros((len(G), len(G)))
    for t in uniq_t:
        n_g = np.array([np.sum(times[groups == g] >= t) for g in G], dtype=np.float64)
        d_g = np.array([np.sum((times[groups == g] == t) & (events[groups == g] == 1)) for g in G], dtype=np.float64)
        n_tot, d_tot = n_g.sum(), d_g.sum()
        if n_tot <= 1 or d_tot == 0:
            continue
        O += d_g
        E += n_g * (d_tot / n_tot)
        f = d_tot * (n_tot - d_tot) / (n_tot * n_tot * (n_tot - 1.0))
        V += f * (np.diag(n_g) * n_tot - np.outer(n_g, n_g))
    diff = (O - E)[:-1]
    stat = float(diff @ np.linalg.pinv(V[:-1, :-1]) @ diff)
    return curves, stat, float(chi2.sf(stat, df=len(G) - 1))


def decision_curve(y_true, y_prob, thresholds):
    N = len(y_true)
    out = []
    for pt in thresholds:
        pred = y_prob >= pt
        tp = np.sum(pred & (y_true == 1))
        fp = np.sum(pred & (y_true == 0))
        out.append(float(tp / N - (fp / N) * (pt / (1.0 - pt))))
    return out


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[f14] Running downstream suite on {dev}", flush=True)
    vid = f12b.Videos()
    meta = vid.meta
    hours = meta["hours"]
    ps = meta["phase_start_h"]
    t_last = meta["t_last"]
    pnames = [str(p) for p in meta["phase_names"]]
    tb_idx = pnames.index("tB")
    tb_h = ps[:, tb_idx].astype(np.float64)
    t_last = t_last.astype(np.float64)

    idx_tb = np.where(np.isfinite(tb_h))[0]
    idx_b112 = np.where(t_last >= 112.0)[0]
    y_b112 = (np.isfinite(tb_h[idx_b112]) & (tb_h[idx_b112] <= 112.0)).astype(int)
    print(f"[f14] cohorts: tB n={len(idx_tb)}, by112h n={len(idx_b112)}", flush=True)

    rng = np.random.RandomState(0)
    perm = rng.permutation(len(hours))
    folds_all = [(np.concatenate([perm[j::5] for j in range(5) if j != k]), perm[k::5]) for k in range(5)]

    def sub_folds(sub_idx):
        pos = {int(e): k for k, e in enumerate(sub_idx)}
        return [(np.array([pos[int(e)] for e in tr if int(e) in pos], dtype=int),
                 np.array([pos[int(e)] for e in te if int(e) in pos], dtype=int)) for tr, te in folds_all]

    folds_tb, folds_b112 = sub_folds(idx_tb), sub_folds(idx_b112)

    models = {}
    for tag in ["ours_20k", "reg_8k"]:
        models[tag] = load_our_features(tag, vid, hours, dev)
    for ext in ["dinov2_base", "vit_mae_base", "videomae_base"]:
        models[ext] = load_ext_features(ext, hours)

    results = {"staging_16": {}, "horizons": {}, "few_shot": {}, "km_dca": {}}

    # ---- 1. 16-phase morphokinetic staging ----
    print("[f14] 1/4 16-phase morphokinetic staging", flush=True)
    y_phase = build_phase_labels(meta)
    for name in ARMS:
        res = eval_16phase_staging(models[name][0], y_phase, folds_all)
        results["staging_16"][name] = res
        print(f"  {name:15s} | acc={res['acc']:.3f} adj±1={res['adj1_acc']:.3f} bal={res['bal_acc']:.3f} macroF1={res['macro_f1']:.3f}", flush=True)

    # ---- 2. Strict causal horizon curves ----
    print("[f14] 2/4 strict causal horizon curves", flush=True)
    oof_48 = {}
    for name in ARMS:
        hor = models[name][1]
        results["horizons"][name] = {"tb_mae": {}, "b112_auc": {}}
        for H in HORIZONS:
            Xh = hor[H]
            p_tb = nested_ridge_oof(Xh[idx_tb], tb_h[idx_tb], folds_tb)
            p_b = nested_logreg_oof(Xh[idx_b112], y_b112, folds_b112)
            results["horizons"][name]["tb_mae"][str(int(H))] = float(np.mean(np.abs(p_tb - tb_h[idx_tb])))
            results["horizons"][name]["b112_auc"][str(int(H))] = float(roc_auc_score(y_b112, p_b))
            if H == 48.0:
                oof_48[name] = p_b
        hz = results["horizons"][name]
        print(f"  {name:15s} | tB={[round(hz['tb_mae'][str(int(h))], 2) for h in HORIZONS]} | AUC={[round(hz['b112_auc'][str(int(h))], 3) for h in HORIZONS]}", flush=True)

    # ---- 3. Few-shot label efficiency on strict <=48 h ----
    print("[f14] 3/4 few-shot label efficiency", flush=True)
    fracs = [0.10, 0.25, 0.50, 1.00]
    for name in ARMS:
        X48, y48 = models[name][1][48.0][idx_tb], tb_h[idx_tb]
        results["few_shot"][name] = {}
        for fr in fracs:
            maes = []
            for rep in range(15 if fr < 1.0 else 1):
                rgen = np.random.RandomState(100 + rep)
                oof = np.zeros(len(y48))
                for tr, te in folds_tb:
                    tr_sub = rgen.choice(tr, size=max(15, int(round(len(tr) * fr))), replace=False) if fr < 1.0 else tr
                    sc = StandardScaler()
                    oof[te] = Ridge(alpha=1000.0).fit(sc.fit_transform(X48[tr_sub]), y48[tr_sub]).predict(sc.transform(X48[te]))
                maes.append(float(np.mean(np.abs(oof - y48))))
            results["few_shot"][name][str(int(fr * 100))] = {"mean": float(np.mean(maes)), "std": float(np.std(maes))}

    # ---- 4. Kaplan-Meier stratification + DCA ----
    print("[f14] 4/4 Kaplan-Meier + Decision Curve Analysis", flush=True)
    oof_morpho = nested_logreg_oof(build_morpho_features(meta, 48.0)[idx_b112], y_b112, folds_b112)
    oof_ours = oof_48["ours_20k"]
    oof_fuse = 0.78 * oof_morpho + 0.22 * oof_ours

    km_time = np.where(y_b112 == 1, tb_h[idx_b112], np.minimum(t_last[idx_b112], 120.0))
    q1, q2 = np.quantile(oof_ours, [1 / 3, 2 / 3])
    groups = np.digitize(oof_ours, [q1, q2])
    km_curves, lr_stat, lr_p = km_and_logrank(km_time, y_b112, groups)

    ths = np.linspace(0.30, 0.85, 23)
    prev = float(np.mean(y_b112))
    results["km_dca"] = {
        "logrank_stat": lr_stat, "logrank_p": lr_p,
        "morpho_auc": float(roc_auc_score(y_b112, oof_morpho)),
        "ours_auc": float(roc_auc_score(y_b112, oof_ours)),
        "fuse_auc": float(roc_auc_score(y_b112, oof_fuse)),
        "prevalence": prev,
        "thresholds": [float(t) for t in ths],
        "dca_morpho": decision_curve(y_b112, oof_morpho, ths),
        "dca_ours": decision_curve(y_b112, oof_ours, ths),
        "dca_fuse": decision_curve(y_b112, oof_fuse, ths),
        "dca_all": [prev - (1.0 - prev) * (pt / (1.0 - pt)) for pt in ths],
    }
    print(f"  KM log-rank chi2={lr_stat:.2f} p={lr_p:.2e} | AUC morpho={results['km_dca']['morpho_auc']:.3f} "
          f"ours={results['km_dca']['ours_auc']:.3f} fuse={results['km_dca']['fuse_auc']:.3f}", flush=True)

    with open(os.path.join(OUTD, "downstream_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = os.path.join(RES, "table_f14_downstream.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "stage16_acc", "stage16_adj1", "stage16_bal_acc", "stage16_macro_f1",
                    "tb_24h", "tb_36h", "tb_48h", "tb_60h", "tb_72h",
                    "auc_24h", "auc_36h", "auc_48h", "auc_60h", "auc_72h",
                    "fewshot_10pct_tb", "fewshot_25pct_tb", "fewshot_50pct_tb", "fewshot_100pct_tb"])
        for name in ARMS:
            st, hz, fs = results["staging_16"][name], results["horizons"][name], results["few_shot"][name]
            w.writerow([name, f"{st['acc']:.4f}", f"{st['adj1_acc']:.4f}", f"{st['bal_acc']:.4f}", f"{st['macro_f1']:.4f}",
                        *[f"{hz['tb_mae'][str(int(h))]:.3f}" for h in HORIZONS],
                        *[f"{hz['b112_auc'][str(int(h))]:.4f}" for h in HORIZONS],
                        *[f"{fs[str(int(fr * 100))]['mean']:.3f}" for fr in fracs]])
    print("Saved:", csv_path, flush=True)

    # ---- FIGURE 6 ----
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "figure.dpi": 300, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelsize": 8.8, "axes.titlesize": 9.8, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 7.4,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), facecolor="white")
    plt.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.09, wspace=0.25, hspace=0.36)

    PAL = {"ours_20k": "#b91c1c", "reg_8k": "#64748b", "dinov2_base": "#1d4ed8", "vit_mae_base": "#4f46e5", "videomae_base": "#6d28d9"}
    LBL = {"ours_20k": "Ours 7-plane phys+dyn (8.1M)", "reg_8k": "MAE reg (8.1M)",
           "dinov2_base": "DINOv2-base (86.6M)", "vit_mae_base": "ViT-MAE-base (85.8M)", "videomae_base": "VideoMAE-base (86.2M)"}
    order = ["ours_20k", "dinov2_base", "videomae_base", "vit_mae_base", "reg_8k"]

    ax = axes[0, 0]
    for name in order:
        ys = [results["horizons"][name]["b112_auc"][str(int(h))] for h in HORIZONS]
        ax.plot(HORIZONS, ys, marker="o" if name == "ours_20k" else "s", ms=4.5,
                lw=2.4 if name == "ours_20k" else 1.5, color=PAL[name], label=LBL[name])
    ax.axhline(0.50, color="#94a3b8", ls="--", lw=1.0)
    ax.set_xticks(HORIZONS); ax.set_xticklabels([f"≤{int(h)} h" for h in HORIZONS])
    ax.set_ylabel("Blastulation by 112 h AUC (↑)", fontweight="bold")
    ax.set_title("Strict Causal Horizon Trajectory (Zero Future Frames)", fontweight="bold", pad=8)
    ax.grid(axis="y", color="#e2e8f0", ls="--", lw=0.7); ax.set_axisbelow(True); ax.legend(loc="upper left", frameon=True, facecolor="white")

    ax = axes[0, 1]
    xs_fs = [int(fr * 100) for fr in fracs]
    for name in order:
        ys = [results["few_shot"][name][str(p)]["mean"] for p in xs_fs]
        es = [results["few_shot"][name][str(p)]["std"] for p in xs_fs]
        ax.errorbar(xs_fs, ys, yerr=es, marker="o" if name == "ours_20k" else "s", ms=4, capsize=2.5,
                    lw=2.4 if name == "ours_20k" else 1.5, color=PAL[name], label=LBL[name])
    ax.axhline(8.770, color="#94a3b8", ls="--", lw=1.0, label="Constant baseline (8.77 h)")
    ax.set_xticks(xs_fs); ax.set_xticklabels([f"{p}%" for p in xs_fs])
    ax.set_xlabel("Fraction of clinical training labels", fontweight="bold")
    ax.set_ylabel("Strict ≤48 h $t_B$ MAE (h, ↓)", fontweight="bold")
    ax.set_title("Few-Shot Label Efficiency", fontweight="bold", pad=8)
    ax.grid(axis="y", color="#e2e8f0", ls="--", lw=0.7); ax.set_axisbelow(True); ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=6.9)

    ax = axes[1, 0]
    km_cols = {0: "#64748b", 1: "#d97706", 2: "#b91c1c"}
    km_lbls = {0: "Low-risk tertile", 1: "Intermediate tertile", 2: "High-risk tertile"}
    for g in [2, 1, 0]:
        xs, ys = km_curves[g]
        ax.step(xs, ys, where="post", lw=2.1, color=km_cols[g], label=km_lbls[g])
    ax.set_xlim(60, 118); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Hours post-ICSI (developmental time)", fontweight="bold")
    ax.set_ylabel("Cumulative blastulation incidence", fontweight="bold")
    ax.set_title(f"Kaplan–Meier Stratification from ≤48 h (log-rank $p = {lr_p:.1e}$)", fontweight="bold", pad=8)
    ax.grid(color="#e2e8f0", ls="--", lw=0.7); ax.set_axisbelow(True); ax.legend(loc="upper left", frameon=True, facecolor="white")

    ax = axes[1, 1]
    ax.plot(ths, results["km_dca"]["dca_fuse"], lw=2.3, color="#b91c1c",
            label=f"Morphokinetics + Ours (AUC {results['km_dca']['fuse_auc']:.3f})")
    ax.plot(ths, results["km_dca"]["dca_morpho"], lw=1.7, color="#1d4ed8", ls="-.",
            label=f"Morphokinetics only (AUC {results['km_dca']['morpho_auc']:.3f})")
    ax.plot(ths, results["km_dca"]["dca_ours"], lw=1.5, color="#ea580c", ls=":",
            label=f"Ours alone (AUC {results['km_dca']['ours_auc']:.3f})")
    ax.plot(ths, results["km_dca"]["dca_all"], lw=1.1, color="#64748b", ls="--", label="Treat all")
    ax.axhline(0.0, color="#18202c", lw=0.9, label="Treat none")
    ax.set_xlim(0.30, 0.85); ax.set_ylim(-0.08, 0.50)
    ax.set_xlabel("Decision threshold probability", fontweight="bold")
    ax.set_ylabel("Clinical net benefit", fontweight="bold")
    ax.set_title("Decision Curve Analysis (blastulation by 112 h)", fontweight="bold", pad=8)
    ax.grid(color="#e2e8f0", ls="--", lw=0.7); ax.set_axisbelow(True); ax.legend(loc="upper right", frameon=True, facecolor="white")

    fig.suptitle("Figure 6. Clinical downstream utility: causal horizons, label efficiency, survival stratification and decision curves",
                 fontsize=11.4, fontweight="bold", color="#18202c", y=0.965)
    fig_path = os.path.join(RES, "fig6_clinical_downstream.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print("Saved:", fig_path, flush=True)
    print("F14-ALL-DONE", flush=True)


if __name__ == "__main__":
    main()
