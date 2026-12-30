#!/usr/bin/env python
"""step_f1f_analysis.py -- aggregate + figure for step-F1f (F1d's 4-D membrane + the local motion
force).

Reads work/f1f/dev/*.npz (the lambda_L grid on the train movies), work/f1f/recover.npz (the
recovery test), work/f1f/movo_*.npz (final fits, if any) and the F1d outputs they are compared
with.  Writes results/step_f1f_local.png and results/f1f_summary_{movies,gt}.csv.

  A  lambda_L grid: pooled IoU on the train-split masks against the weight; thin lines one movie
  B  the term's footprint: frames with a flagged ray, and frames off the ring, against the weight
  C  the recovery test: per-frame fits started from displaced circles about the manual membrane,
     the edge term alone against edge + local motion force
  D  movie by movie at the chosen weight: IoU change against F1d's IoU
  E  population (if the final fits exist), label-free: frames off the ring, F1d against F1f
  F  population: the transients of the radius trace (dip >= 0.3 um) and when they happen

Run (CPU):  python -I scripts/step_f1f_analysis.py
"""
import glob
import importlib.util
import math
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f1a = _load("step_f1d_oocytor_analysis")
f1d = f1a.f1d
f1f = _load("step_f1f_local")
PROJ = f1d.PROJ
WORKF = os.path.join(PROJ, "work", "f1f")
RES = os.path.join(PROJ, "results")
GAP_RING, PBE_MIN, FAIL_IOU = f1a.GAP_RING, f1a.PBE_MIN, f1a.FAIL_IOU
RUN_FR = int(round(60 / f1d.DT_MIN))
SURF, INK, INK2, MUTED, AXIS = f1a.SURF, f1a.INK, f1a.INK2, f1a.MUTED, f1a.AXIS
C_F1D, C_F1F, GREY = f1a.C_TEMP, "#2a78d6", f1a.GREY


def lam_t():
    return float(open(os.path.join(f1d.WORK, "chosen.txt")).read().split()[0])


def lam_l():
    p = os.path.join(WORKF, "chosen.txt")
    finals = sorted(glob.glob(os.path.join(WORKF, "movo_*.npz")))
    if finals:
        return float(np.load(finals[0])["lam_l"][0])
    return float(open(p).read().split()[0]) if os.path.exists(p) else 0.0


def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def grid_table():
    rows = []
    for f in sorted(glob.glob(os.path.join(WORKF, "dev", "movo_*.npz"))):
        z = np.load(f)
        mid = int(z["mid"])
        tr = np.asarray(z["gt_split"]).astype("U8") == "exp2"
        ring = np.asarray(z["track"][:, 2], np.float32) * float(z["px_um"])
        for si, l in enumerate(z["lam_l"]):
            key = f"l{l:g}"
            r = f1a.series(z, key)["r_um"]
            rows.append(dict(lam=float(l), movie=mid, iou=float(np.nanmean(z["gt_iou"][si][tr])) if tr.any() else np.nan,
                             n=int(tr.sum()), gap=float((np.abs(r - ring) > GAP_RING).mean()),
                             act=float(np.mean((z[key + "_w_in"] > 0) | (z[key + "_w_out"] > 0))),
                             rays=float(np.mean(z[key + "_w_in"]) + np.mean(z[key + "_w_out"]))))
    return pd.DataFrame(rows)


def finals_table(lt, ll):
    rows, gt = [], []
    keyd, keyf = f"t{lt:g}", f"l{ll:g}"
    for f in sorted(glob.glob(os.path.join(WORKF, "movo_*.npz"))):
        z = np.load(f)
        mid = int(z["mid"])
        b = np.load(os.path.join(f1d.WORK, f"movo_{mid}.npz"))
        S = {"f1d": f1a.series(b, keyd), "f1f": f1a.series(z, keyf), "ring": f1a.series(z, "track")}
        rec = dict(movie=mid, T=int(z["T"]), hours=float(z["t_h"][-1]), gt_n=len(z["gt_frame"]),
                   act=float(np.mean((z[keyf + "_w_in"] > 0) | (z[keyf + "_w_out"] > 0))))
        for k, s in S.items():
            rec[f"r_{k}"] = float(np.median(s["r_um"]))
            rec[f"jit1_{k}"] = f1a.jitter(s["r_um"])
            rec[f"jitc_{k}"] = f1a.jitter(np.hypot(s["cx_um"], s["cy_um"]))
            rec[f"deform_{k}"] = float(np.median(s["deform"]))
        for k in ("f1d", "f1f"):
            g = np.abs(S[k]["r_um"] - S["ring"]["r_um"]) > GAP_RING
            rec[f"gap_{k}"] = float(g.mean())
            rec[f"run_{k}"] = longest_run(g)
            pb = f1a.pbe(S[k]["r_um"], z["t_h"])
            rec[f"dip_t_{k}"], rec[f"dip_{k}"] = pb["dip_t"], pb["dip"]
        rec["moved"] = float(np.median(np.abs(S["f1f"]["r_um"] - S["f1d"]["r_um"])))
        rows.append(rec)
        if len(z["gt_frame"]):
            li_d = sorted(float(k[1:].split("_")[0]) for k in b.files if k.startswith("t") and k.endswith("_lr0")).index(lt)
            for i in range(len(z["gt_frame"])):
                gt.append(dict(movie=mid, split=str(z["gt_split"][i]), frame=int(z["gt_frame"][i]),
                               iou_f1d=float(b["gt_iou_t"][li_d, i]), iou_f1f=float(z["gt_iou"][0, i])))
    return pd.DataFrame(rows), pd.DataFrame(gt)


def load_recover():
    """the recovery test, all shards merged: work/f1f/recover*.npz -> dict or None"""
    parts = sorted(glob.glob(os.path.join(WORKF, "recover*.npz")))
    if not parts:
        return None
    Z = [np.load(p) for p in parts]
    starts = [str(s) for s in Z[0]["starts"]]
    lams = [float(v) for v in Z[0]["lams"]]
    out = {"starts": np.array(starts), "lams": np.array(lams)}
    for s in starts:
        for l in lams:
            out[f"{s}_{l:g}"] = np.concatenate([z[f"{s}_{l:g}"] for z in Z])
    return out


def fig(grid, rec, movies, gt, lt, ll):
    f1a.style()
    dev = grid.groupby("lam").agg(iou=("iou", "mean"), gap=("gap", "mean"), act=("act", "mean"))
    piv = grid.pivot_table(index="movie", columns="lam", values="iou")
    fig_ = plt.figure(figsize=(17, 11.4))
    gs = fig_.add_gridspec(2, 3, left=0.055, right=0.985, top=0.90, bottom=0.07, hspace=0.42, wspace=0.26)
    fig_.text(0.055, 0.985, "step-F1f  F1d's 4-D membrane + a local motion force: weight, recovery, and movie by movie",
              fontsize=13, color=INK, va="top")
    fig_.text(0.055, 0.958, f"{piv.shape[0]} train movies ({int(grid.groupby('movie').n.first().sum()):,} masked frames); "
             f"the fits start from F1d's repaired per-frame fits; where no ray is flagged F1f is F1d", fontsize=9,
             color=INK2, va="top")
    x = np.array([max(v, 0.1) for v in dev.index])                    # lambda = 0 sits left of the smallest weight
    tk = [0.1 if min(dev.index) == 0 else min(dev.index)] + [v for v in dev.index if v > 0]
    tl = ["0" if min(dev.index) == 0 else f"{min(dev.index):g}"] + [f"{v:g}" for v in dev.index if v > 0]
    a = fig_.add_subplot(gs[0, 0])
    for mid, row in piv.iterrows():
        a.plot(x, row.to_numpy() - row.to_numpy()[0], color=C_F1F, lw=0.6, alpha=0.35)
    a.plot(x, dev.iou - dev.iou.iloc[0], color=INK, lw=2.2, label="mean over movies")
    a.axhline(0, color=AXIS, lw=0.9)
    a.set_xscale("log")
    a.set_xticks(tk, tl, fontsize=8)
    a.set_xlim(min(x) / 1.6, max(x) * 1.25)
    a.set_xlabel("weight of the local motion force  $\\lambda_L$   (0 = F1d)")
    a.set_ylabel("mean IoU on the masks − its value at 0")
    a.set_title("A  Accuracy on the masked frames", loc="left", pad=10)
    a.grid(axis="y")
    a.legend(fontsize=8, loc="lower left")
    b = fig_.add_subplot(gs[0, 1])
    b.plot(x, dev.act * 100, marker="o", ms=7, mfc=C_F1F, mec=SURF, color=C_F1F, lw=1.6, label="frames with a flagged ray")
    b.plot(x, dev.gap * 100, marker="s", ms=6, mfc=GREY, mec=SURF, color=GREY, lw=1.4, label="frames with |r − ring| > 2 µm")
    b.axhline(dev.gap.iloc[0] * 100, color=AXIS, lw=0.8)
    b.set_xscale("log")
    b.set_xticks(tk, tl, fontsize=8)
    b.set_xlim(min(x) / 1.6, max(x) * 1.25)
    b.set_ylim(0, max(100, float((dev.gap * 100).max()) * 1.15))
    b.set_xlabel("$\\lambda_L$")
    b.set_ylabel("% of the frames")
    b.set_title("B  The term's footprint", loc="left", pad=10)
    b.grid(axis="y")
    b.legend(fontsize=8)
    c = fig_.add_subplot(gs[0, 2])
    Z = load_recover()
    if Z is not None:
        starts = [str(s) for s in Z["starts"]]
        lams = [float(v) for v in Z["lams"]]
        pos = np.arange(len(starts))
        for li, l in enumerate(lams):
            v = [float(np.nanmean(Z[f"{s}_{l:g}"])) for s in starts]
            share = [float(np.mean(Z[f"{s}_{l:g}"] >= 0.9)) * 100 for s in starts]
            c.plot(pos + (li - (len(lams) - 1) / 2) * 0.3, v, ls="none", marker="D" if l else "s", ms=9,
                   mfc=C_F1F if l else GREY, mec=SURF, mew=1.1, label=f"lambda_L = {l:g}" + ("" if l else " (edge alone)"))
            for px_, v_, sh_ in zip(pos, v, share):
                c.annotate(f"{v_:.3f}\n{sh_:.0f} % ≥ 0.9", (px_ + (li - (len(lams) - 1) / 2) * 0.3, v_), xytext=(0, 9),
                           textcoords="offset points", ha="center", fontsize=7.4, color=INK2)
        c.set_xticks(pos, [s.replace("+", " +").replace("-", " − ") + " um" for s in starts])
        c.set_ylim(0.78, 1.0)
        c.set_ylabel("mean IoU against the manual mask")
        c.set_title("C  Recovery: per-frame fits from displaced circles", loc="left", pad=10)
        c.grid(axis="y")
        c.legend(fontsize=7.6, loc="lower left")
    d = fig_.add_subplot(gs[1, 0])
    if len(movies) and len(gt):
        g = gt.pivot_table(index=["movie", "frame"], values=["iou_f1d", "iou_f1f"]).dropna().groupby("movie").mean()
        d.axhline(0, color=AXIS, lw=0.9)
        d.axvline(0.9, color=AXIS, lw=0.8)
        moved = movies.set_index("movie").moved.reindex(g.index).fillna(0.0)
        d.scatter(g.iou_f1d, g.iou_f1f - g.iou_f1d, s=14 + 80 * moved.to_numpy(), facecolors=C_F1F, edgecolors="none", alpha=0.75)
        d.set_xlabel("F1d's mean IoU on the movie's masks")
        d.set_ylabel("F1f − F1d, mean IoU")
        d.set_title(f"D  Movie by movie at $\\lambda_L$ = {ll:g} (dot area: how far the fit moved)",
                    loc="left", pad=10)
        d.grid(axis="both")
        dd = gt.iou_f1f - gt.iou_f1d
        dm = (g.iou_f1f - g.iou_f1d)
        d.text(0.98, 0.97, f"{len(gt):,} masked frames on {gt.movie.nunique()} movies\n"
               f"frames better / worse by > 0.02: {int((dd > 0.02).sum()):,} / {int((dd < -0.02).sum())}, mean {dd.mean():+.4f}\n"
               f"movies better / worse by > 0.02: {int((dm > 0.02).sum())} / {int((dm < -0.02).sum())}, mean {dm.mean():+.4f}",
               transform=d.transAxes, va="top", ha="right", fontsize=7.8, color=INK2)
    else:
        piv2 = piv.copy()
        col = [c_ for c_ in piv2.columns if c_ > 0]
        if col:
            dd = piv2[col[len(col) // 2]] - piv2[0.0]
            d.axhline(0, color=AXIS, lw=0.9)
            d.scatter(piv2[0.0], dd, s=26, facecolors=C_F1F, edgecolors="none", alpha=0.8)
            act = grid[grid.lam == col[len(col) // 2]].set_index("movie").act
            d.scatter(piv2[0.0], dd, s=14 + 300 * act.reindex(piv2.index).to_numpy(), facecolors="none",
                      edgecolors=INK, lw=0.5, alpha=0.6)
            d.set_xlabel("F1d's mean IoU on the movie's masks")
            d.set_ylabel(f"F1f − F1d at $\\lambda_L$ = {col[len(col) // 2]:g}")
            d.set_title("D  Movie by movie on the train movies (outline: share of frames with a flagged ray)", loc="left",
                        pad=10)
            d.grid(axis="both")
            d.text(0.03, 0.96, f"mean change {dd.mean():+.4f}; better by > 0.02: {int((dd > 0.02).sum())}, worse by > "
                   f"0.02: {int((dd < -0.02).sum())}", transform=d.transAxes, va="top", fontsize=8, color=INK2)
    e = fig_.add_subplot(gs[1, 1])
    f = fig_.add_subplot(gs[1, 2])
    if len(movies):
        hi_ = max(float(movies.gap_f1d.max()), float(movies.gap_f1f.max())) * 100 * 1.08 + 1
        e.plot([0, 100], [0, 100], color=AXIS, lw=0.9)
        e.scatter(movies.gap_f1d * 100, movies.gap_f1f * 100, s=16, facecolors=C_F1F, edgecolors="none", alpha=0.75)
        e.set_xlim(0, hi_)
        e.set_ylim(0, hi_)
        e.set_xlabel("F1d: frames with |r − ring| > 2 µm (%)")
        e.set_ylabel("F1f: the same (%)")
        n1, n2 = int((movies.run_f1d > RUN_FR).sum()), int((movies.run_f1f > RUN_FR).sum())
        e.set_title(f"E  Label-free, {len(movies)} movies: disagreement with the ring", loc="left", pad=10)
        e.text(0.98, 0.05, f"median {movies.gap_f1d.median() * 100:.1f} % → {movies.gap_f1f.median() * 100:.1f} %\n"
               f"movies with a run > 1 h: {n1} → {n2}\nmoved > 1 µm (median): {(movies.moved > 1).sum()} movies\n"
               f"jitter {np.median(movies.jit1_f1d):.0f} → {np.median(movies.jit1_f1f):.0f} nm/frame",
               transform=e.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
        e.grid(axis="both")
        bins = np.arange(0, 20.5, 1.0)
        for k, col, lab in (("f1d", C_F1D, "F1d"), ("f1f", C_F1F, "F1f")):
            v = movies.loc[movies[f"dip_{k}"] >= PBE_MIN, f"dip_t_{k}"].dropna()
            f.hist(v, bins=bins, histtype="step", color=col, lw=2.0, label=f"{lab}: dip ≥ {PBE_MIN} µm in {len(v)} movies")
            t = v
            print(f"[pbe] {lab}: {len(t)} movies with a dip >= {PBE_MIN} um, time median {t.median():.1f} h (IQR "
                  f"{t.quantile(.25):.1f}-{t.quantile(.75):.1f}); before 5.5 h {int((t < 5.5).sum())}, 3-5.5 h "
                  f"{int(t.between(3, 5.5).sum())}, 7.5-10 h {int(t.between(7.5, 10).sum())}")
        f.axvspan(7.5, 10.0, color=f1a.BAND, lw=0)
        f.set_xlabel("time of the largest transient dip of the radius (h)")
        f.set_ylabel("movies")
        f.set_title("F  Transients of the radius trace: early cluster vs polar-body window", loc="left", pad=10)
        f.grid(axis="y")
        f.legend(fontsize=7.8, loc="upper left")
        for k in ("f1d", "f1f"):
            print(f"[pop] {k}: frames off the ring {movies['gap_' + k].mean() * 100:.1f} % (median over movies "
                  f"{movies['gap_' + k].median() * 100:.1f} %); movies with a run > 1 h: {int((movies['run_' + k] > RUN_FR).sum())}; "
                  f"radius jitter {np.median(movies['jit1_' + k]):.0f} nm/frame; centre {np.median(movies['jitc_' + k]):.0f}")
    else:
        e.axis("off")
        f.axis("off")
        e.text(0.05, 0.5, "E / F  need the final fits (step_f1f_local.py --all)", transform=e.transAxes, fontsize=9, color=MUTED)
    out = os.path.join(RES, "step_f1f_local.png")
    fig_.savefig(out, bbox_inches="tight")
    plt.close(fig_)
    return out


def main():
    lt, ll = lam_t(), lam_l()
    grid = grid_table()
    print(f"[dev] lambda_L grid on {grid.movie.nunique()} train movies:")
    for l, r in grid.groupby("lam").agg(iou=("iou", "mean"), act=("act", "mean"), gap=("gap", "mean")).iterrows():
        print(f"[dev]   lambda_L {l:<6g} mean IoU {r.iou:.4f}   frames with a flagged ray {r.act * 100:.0f} %   "
              f"frames off the ring {r.gap * 100:.1f} %")
    rp = os.path.join(WORKF, "recover.npz")
    Z = load_recover()
    if Z is not None:
        for s in Z["starts"]:
            print("[recover] " + f"{str(s):10s} " + "  ".join(f"lambda_L {float(l):g}: IoU {np.nanmean(Z[f'{s}_{float(l):g}']):.4f}, "
                                                             f">= 0.9 in {np.mean(Z[f'{s}_{float(l):g}'] >= 0.9) * 100:.0f} %"
                                                             for l in Z["lams"]))
    movies, gt = finals_table(lt, ll) if glob.glob(os.path.join(WORKF, "movo_*.npz")) else (pd.DataFrame(), pd.DataFrame())
    movies.to_csv(os.path.join(RES, "f1f_summary_movies.csv"), index=False)
    gt.to_csv(os.path.join(RES, "f1f_summary_gt.csv"), index=False)
    print(f"[agg] {len(movies)} movies with an F1f fit; {len(gt)} masked frames; lambda_T = {lt:g}, lambda_L = {ll:g}")
    print(fig(grid, None, movies, gt, lt, ll))


if __name__ == "__main__":
    main()
