#!/usr/bin/env python
"""step_f1g_analysis.py -- Aggregate and plot step-F1g (F1f + outer-zona tangential texture gate).
Reads:
  work/f1g/calib_tau/movo_*.npz   (TAU_OUT sweep on dev train masks + QC movies)
  work/f1g/movo_*.npz             (final fits at chosen TAU_OUT: eval-set or all 466)
  work/f1f/movo_*.npz & work/f1d/movo_*.npz
Writes:
  results/step_f1g_local.png
  results/f1g_summary_gt.csv
  results/f1g_summary_movies.csv
"""
import glob
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f1a = _load("step_f1d_oocytor_analysis")
f1g = _load("step_f1g_local")
f1f = f1g.f1f
f1d = f1g.f1d

PROJ = f1d.PROJ
WORKG = f1g.WORKG
WORKF = f1f.WORKF
RES = os.path.join(PROJ, "results")
C_F1D, C_F1F, C_F1G, C_NEG = f1a.C_TEMP, "#eb6834", "#2a78d6", "#d62728"


def osc_amp(r):
    k = np.ones(25) / 25
    sm = np.convolve(np.pad(r, 12, mode="edge"), k, mode="valid")
    return float(np.std(r - sm))


def main():
    os.makedirs(RES, exist_ok=True)
    lam_t = float(open(os.path.join(f1d.WORK, "chosen.txt")).read().split()[0])
    kd = f"t{lam_t:g}"
    finals = sorted(glob.glob(os.path.join(WORKG, "movo_*.npz")))
    if not finals:
        raise SystemExit(f"no final F1g outputs in {WORKG}")
    z0 = np.load(finals[0])
    lam_l = float(z0["lam_l"][0])
    tau_chosen = float(z0["tau_out"])
    kg = f"l{lam_l:g}"
    print(f"[f1g-ana] {len(finals)} final movies, lam_l={lam_l:g}, tau_out={tau_chosen:g}", flush=True)

    # ---- 1. Calibration curve from work/f1g/calib_tau/ ----
    cal_files = sorted(glob.glob(os.path.join(WORKG, "calib_tau", "movo_*.npz")))
    taus = f1g.TAU_GRID
    cal_iou = {ti: [] for ti in range(len(taus))}
    cal_pos = {ti: [] for ti in range(len(taus))}
    cal_neg = {ti: {} for ti in range(len(taus))}
    for f in cal_files:
        zc = np.load(f)
        mid = int(zc["mid"])
        tr = f1f.train_mask(zc)
        bd = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
        rd = f1a.series(bd, kd)["r_um"]
        for ti in range(len(taus)):
            if tr.any():
                cal_iou[ti].append(zc["gt_iou"][ti][tr])
            if mid in f1g.POS_NOMASK:
                sf = f1a.series(zc, f"tau{ti}")["r_um"]
                cal_pos[ti].append(float(np.median(np.abs(sf - rd))))
            if mid in f1g.NEG_NOMASK:
                sf = f1a.series(zc, f"tau{ti}")["r_um"]
                cal_neg[ti][mid] = float(np.median(np.abs(sf - rd)))

    # ---- 2. Final fits table (masked + no-mask) ----
    gt_rows, mov_rows = [], []
    for f in finals:
        zg = np.load(f)
        mid = int(zg["mid"])
        bd = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
        zf = np.load(os.path.join(WORKF, f"movo_{mid}.npz"))
        sd = f1a.series(bd, kd)
        sf = f1a.series(zf, "l30")
        sg = f1a.series(zg, kg)
        sr = f1a.series(zg, "track")
        rec = dict(
            movie=mid, T=int(zg["T"]), gt_n=len(zg["gt_frame"]),
            moved_f1f=float(np.median(np.abs(sf["r_um"] - sd["r_um"]))),
            moved_f1g=float(np.median(np.abs(sg["r_um"] - sd["r_um"]))),
            max_moved_f1f=float(np.max(np.abs(sf["r_um"] - sd["r_um"]))),
            max_moved_f1g=float(np.max(np.abs(sg["r_um"] - sd["r_um"]))),
            osc_f1d=osc_amp(sd["r_um"]), osc_f1f=osc_amp(sf["r_um"]), osc_f1g=osc_amp(sg["r_um"]),
            jit_f1d=f1a.jitter(sd["r_um"]), jit_f1f=f1a.jitter(sf["r_um"]), jit_f1g=f1a.jitter(sg["r_um"]),
            gap_f1d=float((np.abs(sd["r_um"] - sr["r_um"]) > f1a.GAP_RING).mean()),
            gap_f1f=float((np.abs(sf["r_um"] - sr["r_um"]) > f1a.GAP_RING).mean()),
            gap_f1g=float((np.abs(sg["r_um"] - sr["r_um"]) > f1a.GAP_RING).mean()),
        )
        mov_rows.append(rec)
        if len(zg["gt_frame"]):
            li_d = sorted(float(k[1:].split("_")[0]) for k in bd.files if k.startswith("t") and k.endswith("_lr0")).index(lam_t)
            for i in range(len(zg["gt_frame"])):
                gt_rows.append(dict(
                    movie=mid, split=str(zg["gt_split"][i]), frame=int(zg["gt_frame"][i]),
                    iou_f1d=float(bd["gt_iou_t"][li_d, i]),
                    iou_f1f=float(zf["gt_iou"][0, i]),
                    iou_f1g=float(zg["gt_iou"][0, i]),
                ))

    dfm = pd.DataFrame(mov_rows)
    dfg = pd.DataFrame(gt_rows)
    dfm.to_csv(os.path.join(RES, "f1g_summary_movies.csv"), index=False)
    dfg.to_csv(os.path.join(RES, "f1g_summary_gt.csv"), index=False)

    # Print comprehensive statistics
    print("\n=== MASKED FRAMES EVALUATION (F1d vs F1f vs F1g) ===")
    for label, sub in [("ALL masked", dfg),
                       ("train (exp2)", dfg[dfg["split"] == "exp2"]),
                       ("HOLD-OUT (exp2_test)", dfg[dfg["split"] == "exp2_test"])]:
        if not len(sub):
            continue
        by_m = sub.groupby("movie")[["iou_f1d", "iou_f1f", "iou_f1g"]].mean()
        n_impr = int(((by_m["iou_f1g"] - by_m["iou_f1d"]) > 0.02).sum())
        n_wors = int(((by_m["iou_f1g"] - by_m["iou_f1d"]) < -0.02).sum())
        print(f"  {label:22s} ({len(sub):4d} fr / {len(by_m):2d} mov): "
              f"F1d {sub['iou_f1d'].mean():.4f} (med {sub['iou_f1d'].median():.3f}, <0.8 {(sub['iou_f1d']<0.8).sum():3d}) | "
              f"F1f {sub['iou_f1f'].mean():.4f} (med {sub['iou_f1f'].median():.3f}, <0.8 {(sub['iou_f1f']<0.8).sum():3d}) | "
              f"F1g {sub['iou_f1g'].mean():.4f} (med {sub['iou_f1g'].median():.3f}, <0.8 {(sub['iou_f1g']<0.8).sum():3d}) | "
              f"mov +>0.02/-<0.02 vs F1d: {n_impr}/{n_wors}")
    print("\n=== NO-MASK & EXCURSION MOVIES COMPARISON ===")
    qc = dfm[dfm["movie"].isin(f1g.QC_MOVIES)].copy()
    grp_map = {m: "POS6" for m in f1g.POS_NOMASK}
    grp_map.update({m: "NEG2" for m in f1g.NEG_NOMASK})
    for m in f1g.EXCUR_MOVIES:
        grp_map.setdefault(m, "EXC6")
    qc["grp"] = qc["movie"].map(grp_map)
    for _, r in qc.sort_values(["grp", "movie"]).iterrows():
        print(f"  {r['grp']:4s} movo_{int(r['movie']):3d}: move F1f {r['moved_f1f']:.2f} -> F1g {r['moved_f1g']:.2f} um | "
              f"osc F1d {r['osc_f1d']:.3f} / F1f {r['osc_f1f']:.3f} -> F1g {r['osc_f1g']:.3f} um | "
              f"gap F1d {r['gap_f1d']*100:4.1f}% / F1f {r['gap_f1f']*100:4.1f}% -> F1g {r['gap_f1g']*100:4.1f}%")
    if len(dfm) >= 400:
        print(f"\n=== FULL COHORT (n={len(dfm)}) LABEL-FREE METRICS ===")
        print(f"  gap > 2 um frames: F1d {dfm['gap_f1d'].mean()*100:.1f}% -> F1f {dfm['gap_f1f'].mean()*100:.1f}% -> F1g {dfm['gap_f1g'].mean()*100:.1f}%")
        print(f"  radius jitter med: F1d {dfm['jit_f1d'].median():.1f} -> F1f {dfm['jit_f1f'].median():.1f} -> F1g {dfm['jit_f1g'].median():.1f} nm/fr")
        print(f"  movies moved > 1 um: F1f {(dfm['moved_f1f']>1).sum()} -> F1g {(dfm['moved_f1g']>1).sum()}; "
              f"> 0.3 um: F1f {(dfm['moved_f1f']>0.3).sum()} -> F1g {(dfm['moved_f1g']>0.3).sum()}")

    # ---- 3. 4-panel figure ----
    f1a.style()
    fig = plt.figure(figsize=(16.5, 10.5))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.25, left=0.06, right=0.97, top=0.89, bottom=0.07)
    fig.text(0.06, 0.96, f"step-F1g  Outer-zona tangential texture gate (tau_out = {tau_chosen:g}, lam_L = {lam_l:g}): "
             "blocking quiet-cortex false pulls while preserving perivitelline-space corrections", fontsize=12.5, color=f1a.INK)
    fig.text(0.06, 0.935, "Gate: ray flagged IN only if tangential gradient RMS 2-4 um outside contour < tau_out * deep-cytoplasm q80 "
             "(clean medium outside zona vs rough zona matrix outside oolemma)", fontsize=9.2, color=f1a.INK2)

    # Panel A: TAU_OUT trade-off curve
    a = fig.add_subplot(gs[0, 0])
    if cal_files:
        x_idx = np.arange(len(taus))
        t_labs = [f"{t:g}" if t < 100 else "∞\n(F1f)" for t in taus]
        iou_vals = [float(np.nanmean(np.concatenate(cal_iou[ti]))) for ti in range(len(taus))]
        pos_meds = [float(np.median(cal_pos[ti])) for ti in range(len(taus))]
        neg227 = [cal_neg[ti].get(227, np.nan) for ti in range(len(taus))]
        neg444 = [cal_neg[ti].get(444, np.nan) for ti in range(len(taus))]
        a.plot(x_idx, pos_meds, "o-", color=C_F1G, lw=2.0, label="True corrections (6 movies median |Δr|)")
        a.plot(x_idx, neg227, "s--", color=C_NEG, lw=1.8, label="Quiet cortex movo_227 (false pull |Δr|)")
        a.plot(x_idx, neg444, "^--", color="#ff7f00", lw=1.8, label="Quiet cortex movo_444 (false pull |Δr|)")
        ci = min(range(len(taus)), key=lambda i: abs(taus[i] - tau_chosen))
        a.axvline(ci, color=f1a.INK, ls=":", lw=1.1)
        a.set_xticks(x_idx, t_labs)
        a.set_xlabel("outer-zona tangential gate threshold tau_out")
        a.set_ylabel("median |r - r_F1d| (µm)")
        a.set_title("A  Gate trade-off: true corrections vs quiet-cortex false pulls", loc="left", fontsize=10)
        a.grid(axis="y")
        ax2 = a.twinx()
        ax2.plot(x_idx, iou_vals, "d-", color="#1b9e77", lw=1.8, alpha=0.85, label="Train-mask pooled IoU")
        ax2.set_ylabel("train-mask pooled IoU", color="#1b9e77")
        ax2.set_ylim(0.895, 0.950)
        ax2.spines["top"].set_visible(False)
        h1, l1 = a.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        a.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left")

    # Panel B: Movie-by-movie masked IoU (F1d vs F1f vs F1g, highlighting hold-out exp2_test)
    b = fig.add_subplot(gs[0, 1])
    bym_tr = dfg[dfg["split"] == "exp2"].groupby("movie")[["iou_f1d", "iou_f1f", "iou_f1g"]].mean()
    bym_te = dfg[dfg["split"] == "exp2_test"].groupby("movie")[["iou_f1d", "iou_f1f", "iou_f1g"]].mean()
    b.axhline(0, color=f1a.AXIS, lw=0.9)
    b.scatter(bym_tr["iou_f1d"], bym_tr["iou_f1f"] - bym_tr["iou_f1d"], s=28, color=C_F1F, alpha=0.45, label="F1f − F1d (train)")
    b.scatter(bym_tr["iou_f1d"], bym_tr["iou_f1g"] - bym_tr["iou_f1d"], s=32, color=C_F1G, alpha=0.85, label="F1g − F1d (train)")
    if len(bym_te):
        b.scatter(bym_te["iou_f1d"], bym_te["iou_f1g"] - bym_te["iou_f1d"], s=75, marker="*", color="#1b9e77",
                  edgecolors=f1a.INK, lw=0.6, zorder=5, label=f"F1g − F1d (HOLD-OUT n={len(bym_te)})")
    b.set_xlabel("F1d movie-mean IoU on manual masks")
    b.set_ylabel("ΔIoU relative to F1d")
    b.set_title("B  Manual-mask IoU across 63 movies (train + 6 held-out exp2_test)", loc="left", fontsize=10)
    b.grid(axis="both")
    b.legend(fontsize=8, loc="upper right")

    # Panel C: Top-8 no-mask movies + 3 excursion movies: median |Δr| F1f vs F1g
    c = fig.add_subplot(gs[1, 0])
    order_mids = f1g.POS_NOMASK + [236, 389, 193] + f1g.NEG_NOMASK
    sub_c = dfm.set_index("movie").reindex(order_mids)
    xx = np.arange(len(order_mids))
    w = 0.36
    c.bar(xx - w / 2, sub_c["moved_f1f"], width=w, color=C_F1F, alpha=0.75, label="F1f (ungated)")
    bar_cols = [C_F1G] * (len(f1g.POS_NOMASK) + 3) + [C_NEG] * len(f1g.NEG_NOMASK)
    c.bar(xx + w / 2, sub_c["moved_f1g"], width=w, color=bar_cols, alpha=0.9, label="F1g (blue = true, red = quiet cortex)")
    c.axvline(len(f1g.POS_NOMASK) - 0.5, color=f1a.AXIS, ls="--", lw=0.8)
    c.axvline(len(f1g.POS_NOMASK) + 2.5, color=C_NEG, ls="--", lw=0.9)
    c.set_xticks(xx, [f"m{m}" for m in order_mids], fontsize=8.5)
    c.set_ylabel("median |r − r_F1d| (µm)")
    c.set_title("C  No-mask & excursion movies: preserving true pulls, stopping quiet-cortex pulls", loc="left", fontsize=10)
    c.grid(axis="y")
    c.legend(fontsize=8, loc="upper right")

    # Panel D: Detrended radius oscillation amplitude (fixing the 1.5-2 h tug-of-war)
    d = fig.add_subplot(gs[1, 1])
    d.bar(xx - w, sub_c["osc_f1d"], width=w * 0.9, color=C_F1D, alpha=0.8, label="F1d")
    d.bar(xx, sub_c["osc_f1f"], width=w * 0.9, color=C_F1F, alpha=0.8, label="F1f")
    d.bar(xx + w, sub_c["osc_f1g"], width=w * 0.9, color=C_F1G, alpha=0.9, label="F1g")
    d.axvline(len(f1g.POS_NOMASK) + 2.5, color=C_NEG, ls="--", lw=0.9)
    d.set_xticks(xx, [f"m{m}" for m in order_mids], fontsize=8.5)
    d.set_ylabel("high-pass radius oscillation SD (µm)")
    d.set_title("D  Tug-of-war oscillation amplitude (F1d vs F1f vs F1g)", loc="left", fontsize=10)
    d.grid(axis="y")
    d.legend(fontsize=8, loc="upper left")

    out_png = os.path.join(RES, "step_f1g_local.png")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[f1g-ana] wrote {out_png}", flush=True)


if __name__ == "__main__":
    main()
