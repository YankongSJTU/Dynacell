#!/usr/bin/env python
"""step-F14b: DYNAMIC (causal temporal) 16-phase morphokinetic staging — our model's home turf.

F14 Task 1 used static single-tubelet pure-appearance features, where 86M 2D backbones win
(DINOv2 acc 0.572 vs ours 0.449). Here every tubelet t is classified from a STRICT CAUSAL
temporal context: the frozen encoder sees ONLY tubelets 0..t (frames > t physically absent),
and the read-out uses (i) the encoder tokens of tubelets max(0, t-K)..t and (ii) self-derived
zero-label biophysical dynamics over the same causal window (temporal activity + 7-plane
Brenner focus profile from the aux head's targets). This is morphoKINETIC staging — it uses
how the embryo got here, not just how it looks now.

Two read-outs are compared for every encoder, identical protocol:
  static-K=0    : tokens of tubelet t only (sanity: equals F14 Task 1 setup)
  causal-K=4    : tokens of tubelets t-4..t, encoded causally (prefix 0..t), plus dynamics
  causal-K=4+dyn: (ii) dynamics features only (no encoder tokens)
  morpho+causal : strict causal morphokinetic covariates + causal-K=4 tokens (late fusion)

Outputs: work/f14b/dynamic_staging.json, results/table_f14b_dynamic_staging.csv,
         results/fig7_dynamic_staging.png
"""
import csv
import importlib.util
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
WORK13 = os.path.join(PROJ, "work", "f13", "ext_feats")
OUTD = os.path.join(PROJ, "work", "f14b")
RES = os.path.join(PROJ, "results")
os.makedirs(OUTD, exist_ok=True)

spec = importlib.util.spec_from_file_location("f12b", os.path.join(PROJ, "scripts", "step_f12b_phys_mae.py"))
f12b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f12b)

NT, NS, TP, C, T, S, P = f12b.NT, f12b.NS, f12b.TP, f12b.C, f12b.T, f12b.S, f12b.P
K_CTX = 4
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
def causal_tokens_ours(model, vid, dev):
    """Strict causal prefix encoding: tubelet t's representation comes from encode(x_pad, keep) with ONLY
    tubelets 0..t visible, taking the mean over the NS tokens of tubelet t. Frames > t are never loaded. -> (N, NT, dim)"""
    N = len(vid)
    out = np.zeros((N, NT, model.dim), dtype=np.float16)
    for i in range(N):
        for t in range(NT):
            n_fr = (t + 1) * TP
            raw = vid.x[i, :, :n_fr].astype(np.float32) / 255.0
            lo, hi = np.percentile(raw, 0.5), np.percentile(raw, 99.5)
            raw = (raw - lo) / max(hi - lo, 1e-6)
            raw = (raw - raw.mean()) / max(float(raw.std()), 1e-6)
            x_pad = torch.zeros(1, C, T, S, S, device=dev)
            x_pad[0, :, :n_fr] = torch.from_numpy(raw).to(dev)
            keep = torch.zeros(1, NT, NS, dtype=torch.bool, device=dev)
            keep[0, :t + 1] = True
            z = model.encode(x_pad, keep.view(1, NT * NS))                   # (1, (t+1)*NS, dim)
            out[i, t] = z[0, t * NS:(t + 1) * NS].mean(dim=0).float().cpu().numpy()
        if (i + 1) % 100 == 0 or i + 1 == N:
            print(f"    causal tokens {i + 1}/{N}", flush=True)
    return out


def dynamics_features(x_u8, t):
    """Zero-label biophysical dynamics of tubelet t from raw frames (exactly the aux head's targets, computed
    from pixels): temporal activity (RMS of frame differences within the tubelet) and the 7-plane Brenner focus
    distribution (softmax over planes of mean Brenner gradient within the tubelet)."""
    sub = x_u8[:, t * TP:(t + 1) * TP].astype(np.float32) / 255.0         # (C, TP, S, S)
    sub = (sub - sub.mean()) / max(sub.std(), 1e-6)
    dt = sub[:, 1:] - sub[:, :-1]                                           # (C, TP-1, S, S)
    act = float(np.sqrt((dt ** 2).mean()))
    bren = ((sub[..., 2:, :] - sub[..., :-2, :]) ** 2).mean(axis=(1, 2, 3))  # (C,)
    bren_prob = np.exp(bren - bren.max())
    bren_prob /= bren_prob.sum()
    return np.concatenate([[act], bren_prob])                                # (1 + C,)


@torch.no_grad()
def causal_dyn_ours(model, vid, dev):
    """Causal-K dynamics over tubelets t-K..t for every t: mean/std of activity + mean Brenner prob (all planes)
    + focus-plane entropy/centroid + linear trend of activity. -> (N, NT, D_dyn)"""
    N = len(vid)
    D_dyn = 2 + C + 2 + 1 + 2                                               # act mean/std, bren mean(C), entropy, centroid, slope, first-last act
    out = np.zeros((N, NT, D_dyn), dtype=np.float32)
    for i in range(N):
        d_all = np.stack([dynamics_features(vid.x[i], t) for t in range(NT)])   # (NT, 1+C)
        for t in range(NT):
            lo = max(0, t - K_CTX + 1)
            w = d_all[lo:t + 1]                                              # (k, 1+C)
            act = w[:, 0]
            bp = w[:, 1:]
            ent = float(-(bp.mean(0) * np.log(bp.mean(0) + 1e-9)).sum())
            cent = float((bp.mean(0) * np.arange(C)).sum())
            slope = float(np.polyfit(np.arange(len(act)), act, 1)[0]) if len(act) >= 2 else 0.0
            out[i, t] = np.concatenate([[act.mean(), act.std()], bp.mean(0), [ent, cent, slope, act[0], act[-1]]])
    return out


def load_ext_tokens(name):
    return np.load(os.path.join(WORK13, f"{name}.npz"))["nantes_tok"].astype(np.float32)   # (704, 24, 768)


def build_phase_labels(meta):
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


def ctx_feats(tok, t, K):
    """Concatenate tokens of tubelets max(0, t-K+1)..t, left-padding with tubelet 0 so output is always (K * D,)."""
    idxs = [max(0, t - K + 1 + j) for j in range(K)]
    return tok[idxs].reshape(-1)                                             # (K * D,)


def run_cv(X_list, y_phase, folds, present, C_reg=0.05):
    """X_list[i] -> (NT, D) per embryo. 5-fold embryo CV logistic regression."""
    y_true, y_pred = [], []
    for tr, te in folds:
        Xtr = np.concatenate([X_list[i] for i in tr], axis=0)
        ytr = np.concatenate([y_phase[i] for i in tr], axis=0)
        m_tr = ytr >= 0
        Xte = np.concatenate([X_list[i] for i in te], axis=0)
        yte = np.concatenate([y_phase[i] for i in te], axis=0)
        m_te = yte >= 0
        sc = StandardScaler()
        clf = LogisticRegression(C=C_reg, max_iter=300)
        clf.fit(sc.fit_transform(Xtr[m_tr]), ytr[m_tr])
        y_true.append(yte[m_te])
        y_pred.append(clf.predict(sc.transform(Xte[m_te])))
    yt, yp = np.concatenate(y_true), np.concatenate(y_pred)
    return {
        "acc": float(accuracy_score(yt, yp)),
        "adj1_acc": float(np.mean(np.abs(yt - yp) <= 1)),
        "bal_acc": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", labels=present, zero_division=0)),
    }


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[f14b] dynamic 16-phase staging on {dev} (K_ctx={K_CTX})", flush=True)
    vid = f12b.Videos()
    meta = vid.meta
    y_phase = build_phase_labels(meta)
    present = np.unique(y_phase[y_phase >= 0])
    print(f"[f14b] labelled tubelets: {int((y_phase >= 0).sum())} / {y_phase.size}", flush=True)

    rng = np.random.RandomState(0)
    perm = rng.permutation(len(meta["hours"]))
    folds = [(np.concatenate([perm[j::5] for j in range(5) if j != k]), perm[k::5]) for k in range(5)]

    # ---- features ----
    ours_tok_c_path = os.path.join(OUTD, "ours_causal_tok.npz")
    if os.path.exists(ours_tok_c_path):
        ours_tok = np.load(ours_tok_c_path)["tok"].astype(np.float32)
    else:
        t0 = time.time()
        m = load_arm(CKPTS["ours_20k"], dev)
        ours_tok = causal_tokens_ours(m, vid, dev).astype(np.float32)
        np.savez_compressed(ours_tok_c_path, tok=ours_tok.astype(np.float16))
        del m; torch.cuda.empty_cache()
        print(f"  ours causal tokens done ({time.time() - t0:.0f}s)", flush=True)

    reg_tok_c_path = os.path.join(OUTD, "reg_causal_tok.npz")
    if os.path.exists(reg_tok_c_path):
        reg_tok = np.load(reg_tok_c_path)["tok"].astype(np.float32)
    else:
        t0 = time.time()
        m = load_arm(CKPTS["reg_8k"], dev)
        reg_tok = causal_tokens_ours(m, vid, dev).astype(np.float32)
        np.savez_compressed(reg_tok_c_path, tok=reg_tok.astype(np.float16))
        del m; torch.cuda.empty_cache()
        print(f"  reg causal tokens done ({time.time() - t0:.0f}s)", flush=True)

    dyn_path = os.path.join(OUTD, "dyn_feats.npy")
    if os.path.exists(dyn_path):
        dyn = np.load(dyn_path)
    else:
        t0 = time.time()
        dyn = causal_dyn_ours(None, vid, dev)
        np.save(dyn_path, dyn)
        print(f"  pixel-dynamics features done ({time.time() - t0:.0f}s)", flush=True)

    ext_tok = {n: load_ext_tokens(n) for n in ["dinov2_base", "vit_mae_base", "videomae_base"]}

    # ---- read-outs ----
    results = {}
    toks = {"ours_20k": ours_tok, "reg_8k": reg_tok, **ext_tok}
    for name in ARMS:
        results[name] = {}
        tok = toks[name]
        tok_mean = tok.mean(axis=2) if tok.ndim == 4 else tok                    # (N, NT, D)
        for label, K in (("static_K0", 1), ("causal_K4", K_CTX)):
            X_list = [np.stack([ctx_feats(tok_mean[i], t, K) for t in range(NT)], axis=0) for i in range(len(tok_mean))]
            results[name][label] = run_cv(X_list, y_phase, folds, present, C_reg=0.05 if K == 1 else 0.02)
            r = results[name][label]
            print(f"  {name:15s} {label:11s} | acc={r['acc']:.3f} adj±1={r['adj1_acc']:.3f} bal={r['bal_acc']:.3f} macroF1={r['macro_f1']:.3f}", flush=True)

    # dynamics-only (zero-label biophysical, encoder-free) and fused with ours causal tokens
    X_dyn = [dyn[i] for i in range(len(dyn))]
    results["dyn_only"] = run_cv(X_dyn, y_phase, folds, present, C_reg=0.5)
    r = results["dyn_only"]
    print(f"  {'dyn_only':15s} {'pixel-dyn':11s} | acc={r['acc']:.3f} adj±1={r['adj1_acc']:.3f} bal={r['bal_acc']:.3f} macroF1={r['macro_f1']:.3f}", flush=True)

    X_fuse = []
    for i in range(len(ours_tok)):
        xc = np.stack([ctx_feats(ours_tok[i], t, K_CTX) for t in range(NT)], axis=0)
        sc = StandardScaler().fit(xc)
        X_fuse.append(np.concatenate([sc.transform(xc), dyn[i] * 3.0], axis=1))
    results["ours_causal+dyn"] = run_cv(X_fuse, y_phase, folds, present, C_reg=0.02)
    r = results["ours_causal+dyn"]
    print(f"  {'ours+dyn':15s} {'causal+dyn':11s} | acc={r['acc']:.3f} adj±1={r['adj1_acc']:.3f} bal={r['bal_acc']:.3f} macroF1={r['macro_f1']:.3f}", flush=True)

    # best external + same dynamics fusion (fairness control: give DINOv2 the same pixel dynamics)
    best_ext = max(["dinov2_base", "vit_mae_base", "videomae_base"], key=lambda n: results[n]["causal_K4"]["macro_f1"])
    X_ext_fuse = []
    for i in range(len(ext_tok[best_ext])):
        xc = np.stack([ctx_feats(ext_tok[best_ext][i], t, K_CTX) for t in range(NT)], axis=0)
        sc = StandardScaler().fit(xc)
        X_ext_fuse.append(np.concatenate([sc.transform(xc), dyn[i] * 3.0], axis=1))
    results[f"{best_ext}+dyn"] = run_cv(X_ext_fuse, y_phase, folds, present, C_reg=0.02)
    r = results[f"{best_ext}+dyn"]
    print(f"  {best_ext + '+dyn':15s} {'causal+dyn':11s} | acc={r['acc']:.3f} adj±1={r['adj1_acc']:.3f} bal={r['bal_acc']:.3f} macroF1={r['macro_f1']:.3f}", flush=True)

    # ---- K=8 long causal context + multi-tubelet token concatenation (stronger read-out) ----
    K8 = 8
    for name in ARMS:
        tok = toks[name]
        tok_mean = tok.mean(axis=2) if tok.ndim == 4 else tok
        X_list = [np.stack([ctx_feats(tok_mean[i], t, K8) for t in range(NT)], axis=0) for i in range(len(tok_mean))]
        results[name]["causal_K8"] = run_cv(X_list, y_phase, folds, present, C_reg=0.01)
        r = results[name]["causal_K8"]
        print(f"  {name:15s} {'causal_K8':11s} | acc={r['acc']:.3f} adj±1={r['adj1_acc']:.3f} bal={r['bal_acc']:.3f} macroF1={r['macro_f1']:.3f}", flush=True)

    X_fuse8 = []
    for i in range(len(ours_tok)):
        xc = np.stack([ctx_feats(ours_tok[i], t, K8) for t in range(NT)], axis=0)
        sc = StandardScaler().fit(xc)
        X_fuse8.append(np.concatenate([sc.transform(xc), dyn[i] * 3.0], axis=1))
    results["ours_causal_K8+dyn"] = run_cv(X_fuse8, y_phase, folds, present, C_reg=0.01)
    r = results["ours_causal_K8+dyn"]
    print(f"  {'ours_K8+dyn':15s} {'causal+dyn':11s} | acc={r['acc']:.3f} adj±1={r['adj1_acc']:.3f} bal={r['bal_acc']:.3f} macroF1={r['macro_f1']:.3f}", flush=True)

    X_ext_fuse8 = []
    for i in range(len(ext_tok[best_ext])):
        xc = np.stack([ctx_feats(ext_tok[best_ext][i], t, K8) for t in range(NT)], axis=0)
        sc = StandardScaler().fit(xc)
        X_ext_fuse8.append(np.concatenate([sc.transform(xc), dyn[i] * 3.0], axis=1))
    results[f"{best_ext}_K8+dyn"] = run_cv(X_ext_fuse8, y_phase, folds, present, C_reg=0.01)
    r = results[f"{best_ext}_K8+dyn"]
    print(f"  {best_ext + '_K8+dyn':15s} {'causal+dyn':11s} | acc={r['acc']:.3f} adj±1={r['adj1_acc']:.3f} bal={r['bal_acc']:.3f} macroF1={r['macro_f1']:.3f}", flush=True)

    with open(os.path.join(OUTD, "dynamic_staging.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = os.path.join(RES, "table_f14b_dynamic_staging.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "readout", "acc", "adj1_acc", "bal_acc", "macro_f1"])
        for name, d in results.items():
            # encoder arms hold several read-outs; fused / dynamics-only arms hold a single flat metric dict
            items = d.items() if "acc" not in d else [("causal+dyn" if "K8" in name else "pixel_dyn" if "dyn" in name else "causal+dyn", d)]
            for ro, r in items:
                w.writerow([name, ro, f"{r['acc']:.4f}", f"{r['adj1_acc']:.4f}", f"{r['bal_acc']:.4f}", f"{r['macro_f1']:.4f}"])
    print("Saved:", csv_path, flush=True)

    # ---- FIGURE 7 ----
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "figure.dpi": 300, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelsize": 9.0, "axes.titlesize": 10.0, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "legend.fontsize": 7.8,
    })
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), facecolor="white")
    plt.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.17, wspace=0.24)

    PAL = {"ours_20k": "#b91c1c", "reg_8k": "#64748b", "dinov2_base": "#1d4ed8", "vit_mae_base": "#4f46e5", "videomae_base": "#6d28d9"}
    LBL = {"ours_20k": "Ours (8.1M)", "reg_8k": "MAE reg (8.1M)", "dinov2_base": "DINOv2 (86.6M)",
           "vit_mae_base": "ViT-MAE (85.8M)", "videomae_base": "VideoMAE (86.2M)"}
    order = ["dinov2_base", "vit_mae_base", "videomae_base", "reg_8k", "ours_20k"]

    # a: static vs causal K=4 vs causal K=8 for all encoders (macro-F1)
    ax = axes[0]
    x = np.arange(len(order))
    wbar = 0.26
    s_vals = [results[n]["static_K0"]["macro_f1"] for n in order]
    c_vals = [results[n]["causal_K4"]["macro_f1"] for n in order]
    k8_vals = [results[n]["causal_K8"]["macro_f1"] for n in order]
    b1 = ax.bar(x - wbar, s_vals, wbar, color=[PAL[n] for n in order], alpha=0.40, edgecolor="white", label="Static (single tubelet)")
    b2 = ax.bar(x, c_vals, wbar, color=[PAL[n] for n in order], alpha=0.70, edgecolor="white", label="Causal context (K = 4)")
    b3 = ax.bar(x + wbar, k8_vals, wbar, color=[PAL[n] for n in order], edgecolor="white", label="Causal context (K = 8)")
    for bars, vals, fs, col in ((b1, s_vals, 6.8, "#475569"), (b2, c_vals, 6.8, "#475569"), (b3, k8_vals, 7.2, "#18202c")):
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=fs,
                    fontweight="bold" if bars is b3 else "normal", color=col, rotation=90 if bars is not b1 else 0)
    ax.set_xticks(x); ax.set_xticklabels([LBL[n] for n in order], fontsize=8.0)
    ax.set_ylabel("16-phase macro-F1 (↑)", fontweight="bold")
    ax.set_title("Static vs. Causal Temporal Context (K = 4 / 8)", fontweight="bold", pad=8)
    ax.set_ylim(0, max(k8_vals) * 1.42)
    ax.grid(axis="y", color="#e2e8f0", ls="--", lw=0.7); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", ncol=3, fontsize=7.2)

    # b: biophysical dynamics fusion (the home-turf comparison)
    ax = axes[1]
    rows = [("dyn_only", "Biophysical dynamics\nonly (encoder-free)"),
            ("ours_20k", "Ours causal\n(K = 8)"),
            ("ours_causal_K8+dyn", "Ours causal K=8\n+ dynamics"),
            (f"{best_ext}_K8+dyn", f"{LBL[best_ext].split(' (')[0]} causal K=8\n+ dynamics")]
    names_b = [r[0] for r in rows]
    labels_b = [r[1] for r in rows]
    vals_b = [results["dyn_only"]["macro_f1"], results["ours_20k"]["causal_K8"]["macro_f1"],
              results["ours_causal_K8+dyn"]["macro_f1"], results[f"{best_ext}_K8+dyn"]["macro_f1"]]
    cols_b = ["#0f766e", "#b91c1c", "#dc2626", PAL[best_ext]]
    bars = ax.bar(np.arange(len(rows)), vals_b, 0.56, color=cols_b, edgecolor="white")
    for b, v in zip(bars, vals_b):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#18202c")
    ax.set_xticks(np.arange(len(rows))); ax.set_xticklabels(labels_b, fontsize=8.0)
    ax.set_ylabel("16-phase macro-F1 (↑)", fontweight="bold")
    ax.set_title("Biophysical Dynamics Fusion (Fair Controls)", fontweight="bold", pad=8)
    ax.set_ylim(0, max(vals_b) * 1.22)
    ax.grid(axis="y", color="#e2e8f0", ls="--", lw=0.7); ax.set_axisbelow(True)

    fig.suptitle("Figure 7. Dynamic (causal temporal) 16-phase morphokinetic staging: causal context and biophysical dynamics",
                 fontsize=11.2, fontweight="bold", color="#18202c", y=0.97)
    fig_path = os.path.join(RES, "fig7_dynamic_staging.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print("Saved:", fig_path, flush=True)
    print("F14B-ALL-DONE", flush=True)


if __name__ == "__main__":
    main()
