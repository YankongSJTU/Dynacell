#!/usr/bin/env python
"""step_f12_fig.py -- the figure of the third-layer pilot (step-F12: a 4-D masked autoencoder
pretrained on the Nantes 7-focal-plane embryo time-lapse): the training curve, reconstruction
against baselines, forecast examples, the developmental-age probe and the clinic read-outs.
Reads work/f12/{train_log.txt, eval.json, examples.npz}.
Run (CPU):  python -I scripts/step_f12_fig.py   ->  results/step_f12_mae.png
            F12_OUT=work/f12_dry python -I scripts/step_f12_fig.py   ->  results/step_f12_mae_dry.png
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
WORK = os.environ.get("F12_OUT") or os.path.join(PROJ, "work", "f12")     # a dry run (F12_OUT) reads its own outputs
RES = os.path.join(PROJ, "results")
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_MODEL, C_BASE, C_GREY = "#2a78d6", "#eb6834", "#a3a19a"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.edgecolor": AXIS,
                     "axes.linewidth": 0.8, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "figure.dpi": 130, "legend.frameon": False, "axes.titlesize": 10, "axes.titlecolor": INK})


def main():
    ev = json.load(open(os.path.join(WORK, "eval.json")))
    os.makedirs(RES, exist_ok=True)
    fig = plt.figure(figsize=(17.5, 20.0))
    gs = fig.add_gridspec(3, 6, height_ratios=(2.4, 9.6, 1.9), hspace=0.28, wspace=0.95,
                          left=0.06, right=0.985, top=0.925, bottom=0.03)
    holdout = bool(ev.get("pretrain_holdout", False))
    split_tag = "80/20 embryo hold-out" if holdout else "full-cohort pretrain (704 embryos)"
    fig.text(0.06, 0.986, "step-F12  the third-layer pilot: a 4-D masked autoencoder pretrained on the Nantes "
             "7-focal-plane embryo time-lapse, read out without labels except linear probes", fontsize=13, color=INK,
             va="top")
    fig.text(0.06, 0.966, f"704 embryos x 7 focal planes x 48 frames (128 px); tubelets of 2 frames x 8 x 8 px; "
             f"tube (90 % masked) + causal masks per batch; 20 M parameters ({split_tag})",
             fontsize=9, color=INK2, va="top")
    short = ["feature", "morpho", "both"]
    cols = ["features, first 48 h", "morphokinetics (tPB2, tPNa, tPNf, t2)", "both"]

    # A: the training curve
    a = fig.add_subplot(gs[0, 0:2])
    tl = os.path.join(WORK, "train_log.txt")
    if os.path.exists(tl):
        L = np.loadtxt(tl, ndmin=2)
        a.plot(L[:, 0], L[:, 1], color=C_MODEL, lw=1.8)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("training step")
        a.set_ylabel("reconstruction loss (MSE, EMA)")
        a.set_title(f"A  Training: {int(L[-1, 0]):,} steps, final loss {L[-1, 1]:.4f}", loc="left", pad=10)
        a.grid(axis="both")
    else:
        a.axis("off")
        a.text(0.0, 0.9, "A  no training log (a dry run: an untrained model)", fontsize=10, color=MUTED, va="top",
               transform=a.transAxes)
    # B: reconstruction against baselines
    b = fig.add_subplot(gs[0, 2:4])
    masks = [("tube_0", "tube mask\n90 % masked", ("copy",)), ("causal_6", "first 6 of 48\nframes visible", ("pers", "lin")),
             ("causal_12", "first 12 of 48\nframes visible", ("pers", "lin")), ("causal_24", "first 24 of 48\nframes visible", ("pers", "lin"))]
    x = np.arange(len(masks))
    lab = {"model": "the model", "copy": "nearest visible patch", "pers": "persistence of the last visible frame",
           "lin": "linear extrapolation"}
    col = {"model": C_MODEL, "copy": C_GREY, "pers": C_GREY, "lin": C_BASE}
    series = [("model", -0.27, 0.26), ("copy", 0.0, 0.26), ("pers", 0.0, 0.24), ("lin", 0.27, 0.24)]
    for key, off, wdt in series:
        vals = [ev[f"psnr_{m}"].get(key, np.nan) for m, _, _ in masks]
        ok = np.isfinite(vals)
        if ok.any():
            b.bar(x[ok] + off, np.array(vals)[ok], width=wdt, color=col[key], label=lab[key])
            for xi, v in zip(x[ok], np.array(vals)[ok]):
                b.annotate(f"{v:.1f}", (xi + off, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5,
                           color=INK2)
    b.axhline(0, color=AXIS, lw=0.9)
    b.set_xticks(x, [n for _, n, _ in masks], fontsize=8.5)
    lo = min(ev[f"psnr_{m}"].get(k, 99) for m, _, ks in masks for k in ("model",) + ks)
    y1 = max(ev[f"psnr_{m}"].get(k, 0) for m, _, ks in masks for k in ("model",) + ks)
    y0 = min(lo - 3, 0)
    b.set_ylim(y0, y0 + (y1 - y0) * 1.42)                           # room for the legend above the bars
    b.set_ylabel("PSNR of the masked tubelets (dB)")
    b.set_title("B  Reconstruction against baselines with the same information", loc="left", pad=10)
    b.grid(axis="y")
    b.legend(fontsize=7.6, ncol=2, loc="upper left")
    # C (top right): the clinic read-outs as a table
    c = fig.add_subplot(gs[0, 4:6])
    c.axis("off")
    c.set_title("C  Clinic from the first 48 h: linear read-outs, cross-validated", loc="left", pad=10)
    rows = [ev["clinic"][k] for k in ("tb", "reach", "te", "icm") if k in ev["clinic"]]
    y = 0.88
    c.text(0.0, y, "read-out (n)".ljust(30) + "metric".ljust(10) + "".join(f"{s:>8s}" for s in short), fontsize=8, color=INK,
           family="monospace", transform=c.transAxes)
    for r in rows:
        y -= 0.155
        unit = "AUC ↑" if "1/0" in r["name"] else ("MAE h ↓" if "tB (h)" in r["name"] else "MAE ↓")
        name = {"time of blastocyst tB (h)": "time of blastocyst tB", "blastocyst by 112 h (1/0)": "blastocyst by 112 h",
                "blastocyst by the end of culture (1/0)": "blastocyst reached (0/1)", "TE grade (A3/B2/C1)": "TE grade",
                "ICM grade (A3/B2/C1)": "ICM grade"}[r["name"]]
        c.text(0.0, y, f"{name} (n={r['n']})".ljust(30) + unit.ljust(10) + "".join(f"{r.get(k, float('nan')):>8.3f}" for k in cols),
               fontsize=8, color=INK, family="monospace", transform=c.transAxes)
    reg_note = ev.get("clinic_reg_note", "fixed ridge lam=10")
    c.text(0.0, y - 0.25, "tB time: embryos that reach it;  by 112 h: record >= 112 h (clinic\n"
           "removes others earlier);  grades A3 / B2 / C1 (lower MAE is better);\n"
           f"5-fold CV over embryos ({reg_note});  morpho = tPB2, tPNa, tPNf, t2",
           fontsize=7.3, color=MUTED, transform=c.transAxes)

    # D: forecast examples
    ex = os.path.join(WORK, "examples.npz")
    ncol = 6
    if os.path.exists(ex):
        Z = np.load(ex, allow_pickle=True)
        fr, vids = Z["frames"], Z["vids"]
        ncol = min(6, len(fr))
    sub = GridSpecFromSubplotSpec(6, ncol, subplot_spec=gs[1, 0:4], hspace=0.08, wspace=0.05)
    bb = gs[1, 0:4].get_position(fig)
    emb_tag = "2 held-out embryos" if holdout else "2 embryos (in-domain pretrain)"
    fig.text(0.06, bb.y1 + 0.018, f"D  Forecasting with the first 12 of 48 frames visible (causal mask): F0 plane, "
             f"{emb_tag} x {ncol} times;  rows = ground truth / persistence / the model", fontsize=9.8, color=INK, va="bottom")
    if os.path.exists(ex):
        show = list(range(ncol))
        gt32 = Z["gt"].astype(np.float32)
        mod32 = Z["model"].astype(np.float32)
        pers32 = Z["pers"].astype(np.float32)
        arrs = {"gt": gt32, "pers": pers32, "model": mod32}
        allv = np.concatenate([gt32[[0, 1]].ravel(), mod32[[0, 1]].ravel()])
        allv = allv[np.isfinite(allv)]
        vmin, vmax = (float(np.percentile(allv, 1)), float(np.percentile(allv, 99))) if allv.size else (-2.0, 2.0)
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin, vmax = -2.0, 2.0
        for e_, emb in enumerate((0, 1)):
            for r_, key in enumerate(("gt", "pers", "model")):
                for j in range(ncol):
                    ax = fig.add_subplot(sub[3 * e_ + r_, j])
                    ax.imshow(arrs[key][emb, show[j]], cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
                    ax.set_xticks(())
                    ax.set_yticks(())
                    if r_ == 0 and e_ == 0:
                        fidx = int(fr[show[j]])
                        tag = "vis" if fidx < 12 else "pred"
                        ax.set_title(f"f{fidx} ({tag})", fontsize=8.5, color=C_MODEL if fidx >= 12 else INK2)
                    if j == 0:
                        ax.set_ylabel(f"{str(vids[emb])}\n" + ("ground truth", "persistence", "the model")[r_],
                                      fontsize=8.2, rotation=0, ha="right", va="center")
    # E: developmental age probe & clinic comparison (right of D)
    sub_e = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 4:6], height_ratios=(1.0, 1.35), hspace=0.35)
    e1 = fig.add_subplot(sub_e[0, 0])
    age_f = ev.get("age_mae_feature", float("nan"))
    age_p = ev.get("age_mae_pixel", float("nan"))
    age_sd = ev.get("age_sd", float("nan"))
    bars = [("MAE frozen\nfeature", age_f, C_MODEL), ("Raw pixels\n(7x4x4)", age_p, C_GREY), ("Target SD\n(const ref)", age_sd, AXIS)]
    yy = np.arange(len(bars))
    e1.barh(yy, [v for _, v, _ in bars], color=[c_ for _, _, c_ in bars], height=0.55)
    e1.set_yticks(yy, [lb for lb, _, _ in bars], fontsize=8.5)
    e1.invert_yaxis()
    xmax = max([v for _, v, _ in bars if np.isfinite(v)] + [1.0]) * 1.28
    e1.set_xlim(0, xmax)
    for yi, (_, v, _) in enumerate(bars):
        if np.isfinite(v):
            e1.text(v + xmax * 0.02, yi, f"{v:.2f} h", va="center", fontsize=8.5, color=INK)
    e1.set_xlabel("developmental age error (hours since ICSI, lower is better)")
    e1.set_title(f"E  Frame age probe (5-fold CV, n = {ev.get('age_n', 0):,} frames)", loc="left", pad=10)
    e1.grid(axis="x")

    e2 = fig.add_subplot(sub_e[1, 0])
    e2.axis("off")
    e2.set_title("Protocol & diagnostics", loc="left", pad=8)
    diag_lines = [
        f"Pretraining split: {split_tag}",
        f"Recon eval embryos: n = {ev.get('eval_recon_n', 141)}" + (" (strictly unseen)" if holdout else " (in-domain)"),
        f"Age probe gain vs pixels: {age_p - age_f:+.2f} h ({100 * (1 - age_f / max(age_p, 1e-6)):.1f} % error reduction)"
        if np.isfinite(age_f) and np.isfinite(age_p) else "Age probe: N/A",
    ]
    if "clinic_72h" in ev:
        diag_lines.append("")
        diag_lines.append("First 72 h window (sensitivity check):")
        for k, nm in (("tb", "tB MAE (h)"), ("reach", "by 112 h (AUC)"), ("te", "TE MAE"), ("icm", "ICM MAE")):
            if k in ev["clinic_72h"]:
                r72 = ev["clinic_72h"][k]
                diag_lines.append(f"  {nm:16s} feat {r72.get('features, first 72 h', float('nan')):.3f}  "
                                  f"both {r72.get('both', float('nan')):.3f}")
    if "clinic_tuned" in ev:
        diag_lines.append("")
        diag_lines.append("Nested-CV tuned ridge + late fusion (first 48 h):")
        for k, nm in (("tb", "tB MAE (h)"), ("reach", "by 112 h (AUC)"), ("te", "TE MAE"), ("icm", "ICM MAE")):
            if k in ev["clinic_tuned"]:
                rt = ev["clinic_tuned"][k]
                diag_lines.append(f"  {nm:16s} feat {rt.get('feature', float('nan')):.3f}  "
                                  f"morph {rt.get('morpho', float('nan')):.3f}  fuse {rt.get('fusion', float('nan')):.3f}")
    for i, ln in enumerate(diag_lines):
        e2.text(0.0, 0.94 - i * 0.085, ln, fontsize=8.0, color=INK2 if i >= 3 else INK,
                family="monospace" if ln.startswith("  ") else "sans-serif", transform=e2.transAxes, va="top")

    # F: how to read the pilot
    g = fig.add_subplot(gs[2, 0:6])
    g.axis("off")
    g.set_title("F  Reading the pilot", loc="left", pad=10)
    txt = []
    p_m = ev.get("psnr_causal_12", {})
    if p_m:
        txt.append(f"With 12 frames visible the model reconstructs the other 36 at PSNR {p_m['model']:.2f} dB against "
                   f"{p_m['pers']:.2f} dB for persistence and {p_m['lin']:.2f} dB for linear extrapolation: "
                   + ("it beats both baselines -- the encoder learned how embryo appearance develops over time."
                      if p_m["model"] > max(p_m["pers"], p_m["lin"]) else
                      "it does not beat the baselines -- at this scale the model has not learned more than 'the embryo stays similar to its last frame'."))
    p_t = ev.get("psnr_tube_0", {})
    if p_t:
        txt.append(f"Under the tube mask (90 % of the positions masked at all times) it reaches {p_t['model']:.2f} dB "
                   f"against {p_t['copy']:.2f} dB for copying the nearest visible patch.")
    scope_note = ("reconstruction is evaluated on strictly held-out embryos unseen during pretraining"
                  if holdout else "NOTE: reconstruction PSNR is in-domain (all 704 embryos seen during self-supervised pretraining)")
    txt.append(f"PSNR is computed on per-video standardised intensities ({scope_note}); age and clinic probes are 5-fold CV over embryos (encoder never saw a label).")
    for i, ln in enumerate(txt):
        g.text(0.0, 0.80 - i * 0.28, "• " + ln, fontsize=9.2, color=INK2, transform=g.transAxes, va="top", wrap=True)
    out = os.environ.get("F12_FIG") or os.path.join(RES, "step_f12_mae_dry.png" if os.environ.get("F12_OUT") else "step_f12_mae.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("[f12-fig] wrote", out)


if __name__ == "__main__":
    main()
