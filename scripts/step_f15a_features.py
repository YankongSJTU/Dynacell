#!/usr/bin/env python
"""step_f15a_features.py -- aggregate the per-embryo Tier-1 / Tier-2 time series of
step_f15a_tier12_nantes.py (work/f15a/tier12/s*/*.npz) into ONE zero-label biophysical phenotype matrix
work/f15a/tier12_feats.npz (X: 704 x F, names) for the unified evaluation, plus a QC summary.

Features (frames <= 48 h only; everything is derived from pixels, zero labels):
  Tier-1 (Helfrich-Fourier contour; 'g' = with the F1f motion step force + F1g outer gate = embryo boundary,
          'd' = Helfrich only = tends to stay on the zona):
     r_eq um: mean, std, slope (um/h), first, last, relative change; asymmetry (sum k^2 (a^2+b^2)): mean, max;
     r_min/r_mean (irregularity): mean; centroid drift speed (um/h) and net displacement (um);
     share of rays under inward force (g_w_in mean); r_g / r_d ratio (how far the gate pulled the contour)
  Tier-2 (planar incompressible Stokes flow inside the 'g' contour, consecutive ~15-min pairs, um/h):
     speed: mean, median, std, max, slope; radial component: mean, std; enstrophy mean; rotation mean, std;
     tangential coherence mean; forward-backward consistency (cons) mean; temporal coherence (tc) mean;
     phase-correlation drift (um/h) mean; control: speed inside the 'd' contour (flowd_speed) mean.
Outputs: work/f15a/tier12_feats.npz, work/f15a/tier12_qc.json
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
OUTA = os.environ.get("F15A_OUT") or os.path.join(PROJ, "work", "f15a")


def slope(t, v):
    ok = np.isfinite(t) & np.isfinite(v)
    if ok.sum() < 3 or np.ptp(t[ok]) == 0:
        return np.nan
    return float(np.polyfit(t[ok], v[ok], 1)[0])


def fmean(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if len(v) else np.nan


def fstd(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return float(np.std(v)) if len(v) > 1 else np.nan


def fmax(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return float(np.max(v)) if len(v) else np.nan


def fmed(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else np.nan


def embryo_features(z):
    h = np.asarray(z["hours"], np.float64)
    ok = np.isfinite(h) & (h <= 48.0)
    if ok.sum() < 4:
        return None, None
    h = h[ok]
    names, vals = [], []

    def add(n, v):
        names.append(n)
        vals.append(float(v) if np.isfinite(v) else np.nan)

    for tag, lab in (("g", "embryo"), ("d", "zona")):
        r = np.asarray(z[f"{tag}_r_eq"], np.float64)[ok] * float(z["px_crop"])
        a = np.asarray(z[f"{tag}_asym"], np.float64)[ok]
        rm = np.asarray(z[f"{tag}_r_mean"], np.float64)[ok]
        rmin = np.asarray(z[f"{tag}_r_min"], np.float64)[ok]
        cx, cy = np.asarray(z[f"{tag}_cx"], np.float64)[ok], np.asarray(z[f"{tag}_cy"], np.float64)[ok]
        add(f"t1_{lab}_r_eq_mean_um", fmean(r))
        add(f"t1_{lab}_r_eq_std_um", fstd(r))
        add(f"t1_{lab}_r_eq_slope_um_h", slope(h, r))
        add(f"t1_{lab}_r_eq_rel_change", (r[-1] - r[0]) / r[0] if r[0] > 0 else np.nan)
        add(f"t1_{lab}_asym_mean", fmean(a))
        add(f"t1_{lab}_asym_max", fmax(a))
        add(f"t1_{lab}_irregularity_mean", fmean(rmin / np.maximum(rm, 1e-6)))
        dt = np.diff(h)
        sp = np.hypot(np.diff(cx), np.diff(cy)) * float(z["px_crop"]) / np.maximum(dt, 1e-6)
        add(f"t1_{lab}_centroid_speed_um_h", fmean(sp))
        add(f"t1_{lab}_net_displacement_um", float(np.hypot(cx[-1] - cx[0], cy[-1] - cy[0]) * float(z["px_crop"])))
    add("t1_embryo_over_zona_radius", fmean(np.asarray(z["g_r_eq"], np.float64)[ok] / np.maximum(np.asarray(z["d_r_eq"], np.float64)[ok], 1e-6)))
    add("t1_inward_force_share", fmean(np.asarray(z["g_w_in"], np.float64)[ok]))
    # Tier-2 (pair index t -> frames t, t+1; keep pairs whose first frame is <= 48 h)
    okp = np.isfinite(h[:-1]) & (h[:-1] <= 48.0)
    tp_all = 0.5 * (h[:-1] + h[1:]) if len(h) > 1 else np.zeros(0)
    for k, lab in (("flow_speed", "speed"), ("flow_radial", "radial"), ("flow_enstrophy", "enstrophy"), ("flow_rot", "rot"), ("flow_coh", "coh")):
        raw = np.asarray(z[k], np.float64)
        m = okp & np.isfinite(raw)
        vv = raw[m]
        add(f"t2_{lab}_mean", fmean(vv))
        if k in ("flow_speed", "flow_radial", "flow_rot"):
            add(f"t2_{lab}_std", fstd(vv))
        if k == "flow_speed":
            add("t2_speed_median", fmed(vv))
            add("t2_speed_max", fmax(vv))
            add("t2_speed_slope_um_h2", slope(tp_all[m], vv))
    add("t2_fwd_bwd_consistency", fmean(np.asarray(z["cons"], np.float64)[okp & np.isfinite(np.asarray(z["cons"], np.float64))]))
    add("t2_temporal_coherence", fmean(np.asarray(z["tc"], np.float64)[okp & np.isfinite(np.asarray(z["tc"], np.float64))]))
    dr = np.linalg.norm(np.asarray(z["drift"], np.float64), axis=1) * float(z["px_crop"]) / np.maximum(np.diff(np.r_[h, h[-1] + 0.25]), 1e-6)[:len(okp)]
    add("t2_phasecorr_drift_um_h", fmean(dr[okp]))
    add("t2_control_speed_in_zona_contour", fmean(np.asarray(z["flowd_speed"], np.float64)[okp & np.isfinite(np.asarray(z["flowd_speed"], np.float64))]))
    add("meta_frames_le48h", ok.sum())
    add("meta_duration_h", h[-1] - h[0])
    add("meta_px_crop_um", float(z["px_crop"]))
    return np.array(vals, np.float64), names


def texture_ratio(i, z, fm, x):
    """label-free check that the f1g contour encloses the embryo: local texture (high-pass RMS, sigma 2) inside
    0.7 r of the contour centre versus the annulus 1.3-1.8 r outside (culture medium / empty well), on 6 frames."""
    o0, o1 = int(fm["offsets"][i]), int(fm["offsets"][i + 1])
    h = np.asarray(z["hours"], np.float64)
    ok = np.where(np.isfinite(h) & (h <= 48.0))[0]
    if len(ok) < 3 or o1 - o0 < 3:
        return np.nan, np.nan
    ts = ok[np.linspace(0, len(ok) - 1, 6).astype(int)]
    cy, cx = float(np.nanmedian(z["g_cy"])), float(np.nanmedian(z["g_cx"]))
    r = float(np.nanmedian(np.exp(z["g_lr0"].astype(np.float64))))
    H = W = int(fm["out_s"])
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    inside, outside = rr < 0.7 * r, (rr > 1.3 * r) & (rr < 1.8 * r)
    if inside.sum() < 50 or outside.sum() < 50:
        return np.nan, np.nan
    rat, dk = [], []
    for t in ts:
        fr = np.asarray(x[o0 + t], np.float32) / 255.0
        dk.append(float(np.mean(fr) < 0.02))               # a black frame = the recording ended
        hp = fr - ndi.gaussian_filter(fr, 2.0)
        rms = np.sqrt(ndi.gaussian_filter(hp ** 2, 3.0))
        rat.append(float(rms[inside].mean() / max(rms[outside].mean(), 1e-6)))
    return float(np.median(rat)), float(np.max(dk))


def main():
    files = sorted(glob.glob(os.path.join(OUTA, "tier12", "s*", "*.npz")))
    print(f"[f15a-feats] {len(files)} embryo files", flush=True)
    N = 704
    fm = dict(np.load(os.path.join(OUTA, "fine_meta.npz")))
    total = int(fm["offsets"][-1])
    x = np.memmap(os.path.join(OUTA, "fine_f0.npy"), dtype=np.uint8, mode="r", shape=(total, int(fm["out_s"]), int(fm["out_s"])))
    X, names, qc = None, None, {}
    rows = {}
    for f in files:
        i = int(os.path.basename(f)[:-4])
        z = np.load(f)
        v, n = embryo_features(z)
        if v is None:
            continue
        if names is None:
            names = n
        rows[i] = v
        h = np.asarray(z["hours"], np.float64)
        ok = np.isfinite(h) & (h <= 48.0)
        rg = np.asarray(z["g_r_eq"], np.float64)[ok]
        rd = np.asarray(z["d_r_eq"], np.float64)[ok]
        med = np.nanmedian(rg) if len(rg) else np.nan
        tex, dark = texture_ratio(i, z, fm, x)
        qc[i] = dict(L=int(z["L"]), n_le48=int(ok.sum()), r_g_med_um=float(med * float(z["px_crop"])) if np.isfinite(med) else None,
                     r_d_med_um=float(np.nanmedian(rd) * float(z["px_crop"])) if len(rd) else None,
                     unstable_frac=float(np.mean(np.abs(rg - med) > 0.15 * med)) if np.isfinite(med) and med > 0 else None,
                     g_gt_d_frac=float(np.mean(rg > rd)) if len(rg) else None,
                     cons_med=float(np.nanmedian(z["cons"])) if np.isfinite(z["cons"]).any() else None,
                     tc_med=float(np.nanmedian(z["tc"])) if np.isfinite(z["tc"]).any() else None,
                     speed_med_um_h=float(np.nanmedian(z["flow_speed"])) if np.isfinite(z["flow_speed"]).any() else None,
                     px_crop=float(z["px_crop"]), ring_bal=float(z["ring_bal"]), ring_contrast=float(z["ring_contrast"]),
                     texture_ratio=tex, dark_frac=dark)
    if names is None:
        print("[f15a-feats] nothing to aggregate", flush=True)
        return
    X = np.full((N, len(names)), np.nan, np.float64)
    for i, v in rows.items():
        X[i] = v
    qc_ok = np.zeros(N, bool)
    for i, q in qc.items():
        t = q["texture_ratio"]
        qc_ok[i] = bool(q["ring_bal"] >= 0.6 and q["ring_contrast"] >= 1.0 and np.isfinite(t) and t >= 1.5 and (q["dark_frac"] or 0) <= 0.2)
    np.savez_compressed(os.path.join(OUTA, "tier12_feats.npz"), X=X, names=np.array(names), n_features=np.array(len(names)),
                        has_features=np.isfinite(X).all(1), qc_ok=qc_ok)
    q = np.array([[v["unstable_frac"], v["g_gt_d_frac"], v["cons_med"], v["tc_med"], v["speed_med_um_h"], v["r_g_med_um"], v["r_d_med_um"],
                   v["texture_ratio"], v["ring_bal"]] for v in qc.values()], np.float64)
    summary = dict(n_embryos=len(rows), n_features=len(names), features_with_all_values=int(np.isfinite(X).all(1).sum()),
                   qc_pass=int(qc_ok.sum()), qc_rule="ring_bal>=0.6 & ring_contrast>=1.0 & texture_ratio>=1.5 & black_frame_frac<=0.2",
                   qc_medians=dict(unstable_frac=float(np.nanmedian(q[:, 0])), g_gt_d_frac=float(np.nanmedian(q[:, 1])), cons=float(np.nanmedian(q[:, 2])),
                                   tc=float(np.nanmedian(q[:, 3])), speed_um_h=float(np.nanmedian(q[:, 4])), r_embryo_um=float(np.nanmedian(q[:, 5])),
                                   r_zona_um=float(np.nanmedian(q[:, 6])), texture_ratio=float(np.nanmedian(q[:, 7])), ring_bal=float(np.nanmedian(q[:, 8]))),
                   qc_fractions=dict(unstable_gt_0p2=float(np.mean(q[:, 0] > 0.2)), cons_gt_0=float(np.mean(q[:, 2] > 0)), tc_gt_0=float(np.mean(q[:, 3] > 0)),
                                     embryo_radius_lt_zona=float(np.mean(q[:, 5] < q[:, 6])), texture_ratio_p5=float(np.nanpercentile(q[:, 7], 5)),
                                     texture_ratio_p25=float(np.nanpercentile(q[:, 7], 25))),
                   per_embryo=qc)
    print(f"[f15a-feats] texture ratio p5 {np.nanpercentile(q[:, 7], 5):.2f} p25 {np.nanpercentile(q[:, 7], 25):.2f} p50 {np.nanmedian(q[:, 7]):.2f} p95 {np.nanpercentile(q[:, 7], 95):.2f}; "
          f"QC pass {qc_ok.sum()} / {len(rows)}", flush=True)
    with open(os.path.join(OUTA, "tier12_qc.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"[f15a-feats] X {X.shape}; embryos with all features {summary['features_with_all_values']}; QC medians {summary['qc_medians']}; "
          f"fractions {summary['qc_fractions']}", flush=True)
    print("[f15a-feats] features:", ", ".join(names), flush=True)
    print("F15A-FEATS-DONE", flush=True)


if __name__ == "__main__":
    main()
