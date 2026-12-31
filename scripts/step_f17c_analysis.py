#!/usr/bin/env python
"""step_f17c_analysis.py -- pilot A1 / A2 on the FULL-CYCLE Tier-1 / Tier-2 outputs of the Nantes cohort
(step_f17b_full_tier12.py).

A2  biophysical timeline.  For every developmental phase of the Nantes annotation (tPB2 ... tHB) the
    population median / IQR of the operator measurements (Tier-2 planar-flow speed, radial component,
    enstrophy; Tier-1 contour radius, Fourier asymmetry, irregularity r_min / r_mean), sampled on each
    embryo's own phase interval; blastocyst expansion rate (d r_eq / dt over tB -> tEB) and its relation
    to TE / ICM grade and to the time of blastocyst formation.
A1  developmental pace and arrest.  For every observed transition k -> k+1 the motion is measured in a
    window after event k (1-6 h); the outcome is the time to the next event, censored when the embryo
    never reaches it (arrest) or the recording ends.  Cox models stratified by stage: morphokinetic
    covariates alone vs. + motion (likelihood-ratio test, embryo-grouped CV C-index); per-stage
    Spearman correlations with bootstrap CIs.
Inputs: work/f17/tier12/s*/<i>.npz, work/f12/meta.npz (phase boundaries, TE / ICM grades)
Outputs: results/f17/{timeline.json, pace.json, fig17_timeline.png, fig17_expansion.png, fig17_pace.png}
Run on the login node (CPU):  ~/venvs/paper/bin/python -I scripts/step_f17c_analysis.py
"""
import glob
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
SRC = os.environ.get("F17_SRC") or os.path.join(PROJ, "work", "f17", "tier12")
OUT = os.environ.get("F17_OUT") or os.path.join(PROJ, "results", "f17")
os.makedirs(OUT, exist_ok=True)
META = os.path.join(PROJ, "work", "f12", "meta.npz")
RNG = np.random.default_rng(0)

FRAME_FEATS = ["g_r_eq", "g_asym", "g_irr", "d_r_eq", "g_w_in", "g_center_offset_px", "track_bal"]
PAIR_FEATS = ["flow_speed", "flow_radial", "flow_enstrophy", "flow_rot", "flow_coh", "cons", "tc", "drift_mag"]
BASE_WIN = ["flow_speed", "flow_radial_abs", "flow_enstrophy", "g_r_eq", "g_asym", "g_irr"]
MOTION_WIN = BASE_WIN + ["flow_speed_slope", "flow_speed_late_early"]      # + within-window trend of the speed
WIN_LO, WIN_HI, WIN_MIN = 1.0, 6.0, 1.0       # window after the event [h]; minimum window length
FOLLOW_MIN = 24.0                             # an embryo without the next event counts as arrested only if recorded this long after it
RING_GROW_MAX = 1.30                           # frames whose tracked ring exceeds this x day-1 radius are the micro-well ring


def load_embryos():
    m = dict(np.load(META))
    names = [str(x) for x in m["phase_names"]]
    N = len(m["vids"])
    files = {}
    for p in glob.glob(os.path.join(SRC, "s*", "*.npz")):
        files[int(os.path.basename(p)[:-4])] = p
    embs = []
    for i in range(N):
        if i not in files:
            continue
        z = np.load(files[i])
        hours = np.asarray(z["hours"], np.float64)
        L = len(hours)
        if L < 10:
            continue
        e = dict(i=i, vid=str(m["vids"][i]), hours=hours, L=L, px=float(z["px_crop"]),
                 ring_bal=float(z["ring_bal"]), ring_contrast=float(z["ring_contrast"]),
                 r_prior=float(z["r_prior"]), ring_r=float(z["ring_r"]))
        for k in FRAME_FEATS:
            if k in z:
                e[k] = np.asarray(z[k], np.float64)
        e["g_irr"] = np.asarray(z["g_r_min"], np.float64) / np.maximum(np.asarray(z["g_r_mean"], np.float64), 1e-6)
        ph = 0.5 * (hours[:-1] + hours[1:])
        e["pair_hours"] = ph
        for k in PAIR_FEATS:
            if k in z:
                e[k] = np.asarray(z[k], np.float64)
        e["flow_radial_abs"] = np.abs(e.get("flow_radial", np.full(L - 1, np.nan)))
        d = np.asarray(z["drift"], np.float64)
        e["drift_mag"] = np.hypot(d[:, 0], d[:, 1]) if d.shape[0] == L - 1 else np.full(L - 1, np.nan)
        e["qc"] = bool(e["ring_bal"] >= 0.6 and e["ring_contrast"] >= 1.0
                       and np.nanmedian(e["cons"]) > 0 and np.nanmedian(e["tc"]) > 0)
        # per-frame validity: the Fourier contour must sit on the tracked ring (not on the well wall)
        # the zona of this cohort grows at most ~1.25x from day 1 to the expanded blastocyst; a tracked
        # ring beyond 1.3x the day-1 radius is the micro-well ring (10% of embryos lock onto it late)
        r_ser_um = np.asarray(z["r_ser"], np.float64) * e["px"]
        e["ring_um"] = float(z["ring_r"]) * e["px"]
        ok = ((np.asarray(z["g_center_offset_px"], np.float64) <= 10.0)
              & (np.asarray(z["g_radius_ratio"], np.float64) >= 0.7) & (np.asarray(z["g_radius_ratio"], np.float64) <= 1.35)
              & (np.asarray(z["track_bal"], np.float64) >= 0.5)
              & (r_ser_um <= RING_GROW_MAX * e["ring_um"]))
        e["frame_ok"] = ok
        e["frac_ok"] = float(ok.mean())
        if e["frac_ok"] < 0.6 or not (35.0 <= e["ring_um"] <= 65.0):
            e["qc"] = False
        for k in FRAME_FEATS + ["g_irr"]:
            if k in e:
                e[k] = np.where(ok, e[k], np.nan)
        for k in PAIR_FEATS + ["flow_radial_abs", "drift_mag"]:
            if k in e:
                e[k] = np.where(ok[:-1] & ok[1:], e[k], np.nan)
        e["se"] = np.asarray(m["phase_start_h"][i], np.float64)
        e["ee"] = np.asarray(m["phase_end_h"][i], np.float64)
        e["t_last"] = float(m["t_last"][i])
        e["TE"], e["ICM"] = str(m["TE"][i]), str(m["ICM"][i])
        embs.append(e)
    return names, embs


def sample(e, key, t):
    """feature value at time t (hours), linear interpolation, nan outside"""
    th = e["hours"] if key in e and len(e[key]) == e["L"] else e["pair_hours"]
    v = e.get(key)
    if v is None or not np.isfinite(t):
        return np.nan
    if th[0] <= t <= th[-1]:
        return float(np.interp(t, th, v))
    return np.nan


# ------------------------------------------------------------------------------------------------
# A2  timeline + expansion
# ------------------------------------------------------------------------------------------------
def timeline(names, embs, nb=6):
    us = (np.arange(nb) + 0.5) / nb
    feats = ["flow_speed", "flow_radial_abs", "flow_enstrophy", "cons", "tc", "g_r_eq", "g_asym", "g_irr", "g_w_in"]
    out = {"phases": names, "feats": feats, "nb": nb, "median": {}, "q25": {}, "q75": {}, "n": {}, "phase_median": {}, "phase_iqr": {}}
    for k, nm in enumerate(names):
        sel = [e for e in embs if e["qc"] and np.isfinite(e["se"][k]) and np.isfinite(e["ee"][k]) and e["ee"][k] - e["se"][k] >= 0.3]
        out["n"][nm] = len(sel)
        for f in feats:
            per_u, phase_mean = [], []
            for u in us:
                vals = np.array([sample(e, f, e["se"][k] + u * (e["ee"][k] - e["se"][k])) for e in sel])
                per_u.append(vals)
            M = np.array(per_u)                                   # (nb, n)
            out["median"][f"{nm}:{f}"] = [float(np.nanmedian(r)) if np.isfinite(r).any() else None for r in M]
            out["q25"][f"{nm}:{f}"] = [float(np.nanpercentile(r, 25)) if np.isfinite(r).any() else None for r in M]
            out["q75"][f"{nm}:{f}"] = [float(np.nanpercentile(r, 75)) if np.isfinite(r).any() else None for r in M]
            pm = np.nanmean(M, axis=0)
            out["phase_median"][f"{nm}:{f}"] = float(np.nanmedian(pm)) if np.isfinite(pm).any() else None
            q = np.nanpercentile(pm, [25, 75]) if np.isfinite(pm).any() else (np.nan, np.nan)
            out["phase_iqr"][f"{nm}:{f}"] = [float(q[0]), float(q[1])]
    # absolute-time population curves (2-h bins), embryos passing QC
    bins = np.arange(0, 168, 2.0)
    curves = {}
    for f in ["flow_speed", "g_r_eq", "g_asym", "g_irr"]:
        med, q25, q75, n = [], [], [], []
        for a, b in zip(bins[:-1], bins[1:]):
            vals = []
            for e in embs:
                if not e["qc"]:
                    continue
                th = e["hours"] if len(e[f]) == e["L"] else e["pair_hours"]
                v = e[f][(th >= a) & (th < b)]
                if len(v):
                    vals.append(np.nanmedian(v))
            vals = np.array(vals)
            med.append(float(np.nanmedian(vals)) if len(vals) else np.nan)
            q25.append(float(np.nanpercentile(vals, 25)) if len(vals) else np.nan)
            q75.append(float(np.nanpercentile(vals, 75)) if len(vals) else np.nan)
            n.append(int(len(vals)))
        curves[f] = dict(bin_lo=bins[:-1].tolist(), bin_hi=bins[1:].tolist(), median=med, q25=q25, q75=q75, n=n)
    # phase start times across QC embryos (transition bands for the figure)
    curves["phase_start"] = {}
    for k, nm in enumerate(names):
        v = np.array([e["se"][k] for e in embs if e["qc"] and np.isfinite(e["se"][k])])
        curves["phase_start"][nm] = (dict(median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)), n=int(len(v)))
                                     if len(v) else dict(median=None, q25=None, q75=None, n=0))
    out["curves"] = curves
    return out


def expansion(names, embs, idx):
    kB, kE, kS = idx["tB"], idx["tEB"], idx["tSB"]
    rows = []
    for e in embs:
        if not e["qc"] or not np.isfinite(e["se"][kB]):
            continue
        se, ee = e["se"], e["ee"]
        t0 = se[kB]
        t1 = se[kE] if np.isfinite(se[kE]) else min(ee[kB], e["t_last"])
        if t1 - t0 < 4.0:
            continue
        th, r = e["hours"], e["g_r_eq"]
        m = (th >= t0) & (th <= t1) & np.isfinite(r)
        if m.sum() < 4:
            continue
        slope = float(np.polyfit(th[m], r[m], 1)[0])                    # um / h during tB -> tEB
        m2 = (th >= t0) & (th <= e["t_last"]) & np.isfinite(r)
        slope_all = float(np.polyfit(th[m2], r[m2], 1)[0]) if m2.sum() >= 4 and e["t_last"] - t0 > 4 else np.nan
        # zona-side radius (f1d) slope as a check
        md = (th >= t0) & (th <= t1) & np.isfinite(e["d_r_eq"])
        slope_d = float(np.polyfit(th[md], e["d_r_eq"][md], 1)[0]) if md.sum() >= 4 else np.nan
        rows.append(dict(i=e["i"], tB=float(t0), tEB=float(se[kE]) if np.isfinite(se[kE]) else None, tSB=float(se[kS]) if np.isfinite(se[kS]) else None,
                         slope=slope, slope_all=slope_all, slope_d=slope_d, r_at_tB=float(r[m][0]),
                         r_max=float(np.nanmax(r[m2])) if np.isfinite(r[m2]).any() else np.nan, TE=e["TE"], ICM=e["ICM"],
                         reached_tEB=bool(np.isfinite(se[kE]))))
    R = {r["i"]: r for r in rows}
    summary = dict(n=len(rows), slope_um_per_h=dict(median=float(np.nanmedian([r["slope"] for r in rows])),
                                                   q25=float(np.nanpercentile([r["slope"] for r in rows], 25)),
                                                   q75=float(np.nanpercentile([r["slope"] for r in rows], 75))),
                   radius_um=dict(tB_median=float(np.nanmedian([r["r_at_tB"] for r in rows])), max_median=float(np.nanmedian([r["r_max"] for r in rows]))),
                   by_TE={}, by_ICM={}, corr_with_tB={})
    from scipy import stats
    for key, lab in (("TE", "by_TE"), ("ICM", "by_ICM")):
        groups = {}
        for g in ["A", "B", "C"]:
            v = np.array([r["slope"] for r in rows if r[key] == g])
            if len(v) >= 5:
                groups[g] = dict(n=len(v), median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)))
        summary[lab] = groups
        if len(groups) >= 2:
            arr = [np.array([r["slope"] for r in rows if r[key] == g]) for g in groups]
            summary[lab]["kruskal_p"] = float(stats.kruskal(*arr).pvalue)
            summary[lab]["A_vs_BC_p"] = float(stats.mannwhitneyu(arr[0], np.concatenate(arr[1:]), alternative="two-sided").pvalue)
    tb = np.array([r["tB"] for r in rows]); sl = np.array([r["slope"] for r in rows])
    rho, p = stats.spearmanr(tb, sl)
    summary["corr_with_tB"] = dict(rho=float(rho), p=float(p), n=len(rows))
    # reached expanded blastocyst vs not (among those recorded long enough)
    rec = np.array([(r["tEB"] is None) and (R[r["i"]]["tB"] is not None) for r in rows])
    return rows, summary


# ------------------------------------------------------------------------------------------------
# phase-level associations with outcome (reaching tB) and with TE / ICM grade
# ------------------------------------------------------------------------------------------------
def phase_level(e, se, ee, idx):
    """phase-level quantities of one embryo: motion and radius in the phases it passed through"""
    th, ph = e["hours"], e["pair_hours"]
    def med(key, a, b):
        arr, t = (e[key], th) if len(e[key]) == e["L"] else (e[key], ph)
        m = (t >= a) & (t < b) & np.isfinite(arr)
        return float(np.median(arr[m])) if m.sum() >= 3 else np.nan
    d = {}
    if np.isfinite(se[idx["tPNf"]]) and np.isfinite(se[idx["t2"]]):
        d["v_pronuclear"] = med("flow_speed", se[idx["tPNf"]], se[idx["t2"]])
    if np.isfinite(se[idx["t2"]]):
        d["r_t2"] = med("g_r_eq", se[idx["t2"]], ee[idx["t2"]]); d["v_t2"] = med("flow_speed", se[idx["t2"]], ee[idx["t2"]])
    for nm in ("t4", "t8", "t9+", "tM", "tSB", "tB"):
        if np.isfinite(se[idx[nm]]):
            d["r_" + nm.replace("+", "p")] = med("g_r_eq", se[idx[nm]], ee[idx[nm]]); d["v_" + nm.replace("+", "p")] = med("flow_speed", se[idx[nm]], ee[idx[nm]])
    if np.isfinite(se[idx["tEB"]]):
        d["r_tEB"] = med("g_r_eq", se[idx["tEB"]], min(ee[idx["tEB"]], se[idx["tEB"]] + 12))
    if "r_t9p" in d and "r_tM" in d and np.isfinite(d["r_t9p"]) and np.isfinite(d["r_tM"]):
        d["shrink"] = d["r_tM"] / d["r_t9p"]
    if "r_tB" in d and "r_tEB" in d and np.isfinite(d["r_tB"]) and np.isfinite(d["r_tEB"]):
        d["expand"] = d["r_tEB"] / d["r_tB"]
    return d


def associations(names, embs, idx):
    from scipy import stats
    rows = []
    for e in embs:
        if e["qc"]:
            rows.append(dict(phase_level(e, e["se"], e["ee"], idx), reached_tB=np.isfinite(e["se"][idx["tB"]]), TE=e["TE"], ICM=e["ICM"]))
    out = dict(n=len(rows), reaching_tB=dict(), by_grade=dict(), n_tests=0)
    keys = sorted({k for r in rows for k in r if k not in ("reached_tB", "TE", "ICM")})
    auc_max, kw_min = 0.0, 1.0
    for k in keys:
        a = np.array([r[k] for r in rows if k in r and r["reached_tB"] and np.isfinite(r[k])])
        b = np.array([r[k] for r in rows if k in r and not r["reached_tB"] and np.isfinite(r[k])])
        if len(a) >= 10 and len(b) >= 10:
            auc = float(np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b]))
            p = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
            out["reaching_tB"][k] = dict(auc=auc, p=p, n_a=len(a), n_b=len(b)); out["n_tests"] += 1
            auc_max = max(auc_max, auc)
        for g in ("TE", "ICM"):
            arr = [np.array([r[k] for r in rows if k in r and r[g] == gr and np.isfinite(r[k])]) for gr in "ABC"]
            arr = [v for v in arr if len(v) >= 5]
            if len(arr) >= 2:
                p = float(stats.kruskal(*arr).pvalue)
                out["by_grade"][f"{k}:{g}"] = dict(kw_p=p, groups=len(arr)); out["n_tests"] += 1
                kw_min = min(kw_min, p)
    out["auc_max"], out["kw_min"] = auc_max, kw_min
    return out


# ------------------------------------------------------------------------------------------------
# A1  pace / arrest
# ------------------------------------------------------------------------------------------------
TRANSITIONS = ["t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9+", "tM", "tSB", "tB"]


def window_features(e, t0, t1):
    if t1 - t0 < WIN_MIN:
        return None
    out = {}
    for f in BASE_WIN:
        th = e["hours"] if len(e[f]) == e["L"] else e["pair_hours"]
        v = e[f][(th >= t0) & (th <= t1)]
        out[f] = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
        if f == "flow_speed":
            out["flow_speed_q90"] = float(np.nanpercentile(v, 90)) if np.isfinite(v).any() else np.nan
            fin = np.isfinite(v)
            tt = th[(th >= t0) & (th <= t1)][fin]
            out["flow_speed_slope"] = float(np.polyfit(tt, v[fin], 1)[0]) if fin.sum() >= 5 and tt.max() - tt.min() > 2 else np.nan
            vf = e[f]
            early = vf[(th >= t0) & (th <= t0 + 2.0)]; late = vf[(th >= t1 - 2.0) & (th <= t1)]
            out["flow_speed_late_early"] = float(np.log(np.nanmedian(late) / max(np.nanmedian(early), 1e-6))) if np.isfinite(early).any() and np.isfinite(late).any() else np.nan
    return out


def build_pace(names, embs):
    idx = {n: k for k, n in enumerate(names)}
    rows = []
    for e in embs:
        if not e["qc"]:
            continue
        for nm in TRANSITIONS:
            k = idx[nm]
            if k + 1 >= len(names) or not np.isfinite(e["se"][k]):
                continue
            t0 = e["se"][k]
            dur = (e["ee"][k] - t0) if np.isfinite(e["ee"][k]) and np.isfinite(e["se"][k + 1]) else np.nan
            follow = e["t_last"] - t0
            # the window must be fully observed before the event; otherwise the row is not usable
            if np.isfinite(dur) and dur <= WIN_HI:
                continue
            if not np.isfinite(dur) and follow <= WIN_HI:
                continue
            wf = window_features(e, t0 + WIN_LO, t0 + WIN_HI)
            if wf is None or not np.isfinite(wf["flow_speed"]):
                continue
            prev = (e["ee"][k - 1] - e["se"][k - 1]) if k >= 1 and np.isfinite(e["se"][k - 1]) and np.isfinite(e["ee"][k - 1]) else np.nan
            rows.append(dict(i=e["i"], stage=nm, t0=t0, age=t0, prev_int=prev, dur=dur, follow=follow,
                             event=bool(np.isfinite(dur)), T=(dur - WIN_HI) if np.isfinite(dur) else (follow - WIN_HI),
                             **{f"m_{k2}": v for k2, v in wf.items()}))
    return rows


def cox_analysis(rows):
    try:
        from lifelines import CoxPHFitter
        from lifelines.utils import concordance_index
    except Exception as ex:      # pragma: no cover
        return dict(error=f"lifelines unavailable: {ex!r}")
    import pandas as pd
    df = pd.DataFrame(rows)
    if df.empty or "T" not in df:
        return dict(error="no pace rows")
    df = df[(df["T"] > 0)].copy()
    if df["event"].sum() < 10:
        return dict(error="too few events", n=int(len(df)), n_events=int(df["event"].sum()))
    for c in MOTION_WIN + ["flow_speed_q90"]:
        df[c] = df[f"m_{c}"]
    df["age_z"] = (df["age"] - df["age"].mean()) / df["age"].std()
    df["prev_int"] = df["prev_int"].fillna(df["prev_int"].median())
    df["prev_int_z"] = (df["prev_int"] - df["prev_int"].mean()) / df["prev_int"].std()
    motion = [c + "_z" for c in MOTION_WIN]
    for c in MOTION_WIN:
        df[c + "_z"] = (df[c] - df[c].mean()) / df[c].std()
    n_filled = int(df[motion].isna().sum().sum())
    df[motion] = df[motion].fillna(0.0)                      # an undefined trend = no trend
    base = ["age_z", "prev_int_z"]
    res = dict(n=int(len(df)), n_events=int(df["event"].sum()), n_embryos=int(df["i"].nunique()), n_trend_missing=n_filled,
               stages=df["stage"].value_counts().to_dict(), models={})
    fits = {}
    embs = df["i"].unique()
    RNG.shuffle(embs)
    folds = np.array_split(embs, 5)                                    # the same embryo-grouped folds for both models
    for name, cols in (("morpho", base), ("morpho+motion", base + motion)):
        cph = CoxPHFitter()
        cph.fit(df[["T", "event", "stage"] + cols], duration_col="T", event_col="event", strata=["stage"])
        fits[name] = cph
        ll = float(cph.log_likelihood_)
        # embryo-grouped 5-fold CV C-index
        cidx = []
        for f in folds:
            tr, te = df[~df["i"].isin(f)], df[df["i"].isin(f)]
            if te["event"].sum() < 3 or tr["event"].sum() < 10:
                continue
            c2 = CoxPHFitter().fit(tr[["T", "event", "stage"] + cols], duration_col="T", event_col="event", strata=["stage"])
            cidx.append(concordance_index(te["T"], -c2.predict_partial_hazard(te[["stage"] + cols]).values.ravel(), te["event"]))
        res["models"][name] = dict(loglik=ll, cv_cindex=float(np.mean(cidx)) if cidx else None, cv_folds=len(cidx), cindex_folds=[float(v) for v in cidx],
                                   hr={c: float(np.exp(cph.params_[c])) for c in cols},
                                   hr_lo={c: float(cph.summary.loc[c, "exp(coef) lower 95%"]) for c in cols},
                                   hr_hi={c: float(cph.summary.loc[c, "exp(coef) upper 95%"]) for c in cols},
                                   p={c: float(cph.summary.loc[c, "p"]) for c in cols})
    a, b = res["models"]["morpho"], res["models"]["morpho+motion"]
    lrt = 2 * (b["loglik"] - a["loglik"])
    from scipy import stats
    res["lrt"] = dict(chi2=float(lrt), df=len(motion), p=float(1 - stats.chi2.cdf(lrt, len(motion))),
                      delta_cindex=(b["cv_cindex"] - a["cv_cindex"]) if (a["cv_cindex"] is not None and b["cv_cindex"] is not None) else None)
    return res


def per_stage(rows, nboot=1000):
    from scipy import stats
    out = {}
    by = {}
    for r in rows:
        by.setdefault(r["stage"], []).append(r)
    for st, rr in by.items():
        ev = [r for r in rr if r["event"]]
        ar = [r for r in rr if not r["event"] and r["follow"] >= FOLLOW_MIN]
        d = dict(n=len(rr), n_event=len(ev), n_arrest=len(ar))
        if len(ev) >= 15:
            x = np.array([r["m_flow_speed"] for r in ev]); y = np.array([r["dur"] for r in ev])
            rho, p = stats.spearmanr(x, y)
            bs = []
            for _ in range(nboot):
                ii = RNG.integers(0, len(ev), len(ev))
                if len(np.unique(x[ii])) > 2:
                    bs.append(stats.spearmanr(x[ii], y[ii])[0])
            d["spearman_speed_vs_interval"] = dict(rho=float(rho), p=float(p), ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))])
            x2 = np.array([r["m_flow_speed_q90"] for r in ev])
            rho2, p2 = stats.spearmanr(x2, y)
            d["spearman_speedq90_vs_interval"] = dict(rho=float(rho2), p=float(p2))
        if len(ar) >= 5 and len(ev) >= 5:
            xa = np.array([r["m_flow_speed"] for r in ar]); xe = np.array([r["m_flow_speed"] for r in ev])
            d["arrest_vs_event_speed"] = dict(arrest_median=float(np.median(xa)), event_median=float(np.median(xe)),
                                               auc=float(stats.mannwhitneyu(xa, xe, alternative="two-sided").pvalue))
            # AUC (prob. a random event embryo has higher speed than a random arrested one)
            d["arrest_vs_event_speed"]["auc"] = float(np.mean([(a > b) + 0.5 * (a == b) for a in xe for b in xa]))
        out[st] = d
    return out


def figures(tl, exp_rows, exp_summary, pace_rows, per, names, idx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats
    # ---- timeline: population curves vs hours, phase boundaries
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    show = [("flow_speed", "Tier-2 planar-flow speed (µm/h)"), ("g_r_eq", "Tier-1 contour radius r_eq (µm)"),
            ("g_irr", "contour irregularity r_min / r_mean"), ("g_asym", "Fourier asymmetry Σ k²(a²+b²)")]
    bounds = np.nanmedian(np.array([e["se"] for e in embs_ref]), axis=0)
    for ax, (f, lab) in zip(axes.ravel(), show):
        c = tl["curves"][f]
        ax.plot(c["bin_lo"], c["median"], color="#2a78d6", lw=1.8)
        for k in range(3, len(names)):
            if np.isfinite(bounds[k]):
                ax.axvline(bounds[k], color="#999", lw=0.6, ls=":")
                ax.text(bounds[k], ax.get_ylim()[1] * 0.97, names[k], fontsize=7, rotation=90, va="top", ha="right", color="#555")
        ax.set_xlabel("hours post-ICSI"); ax.set_ylabel(lab); ax.set_xlim(0, 160)
    fig.suptitle("Biophysical timeline of human pre-implantation development (Nantes, label-free; population medians, 2-h bins)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig17_timeline.png"), dpi=150); plt.close(fig)
    # ---- phase heatmap
    feats = ["flow_speed", "flow_radial_abs", "flow_enstrophy", "cons", "g_r_eq", "g_asym", "g_irr", "g_w_in"]
    Z = np.full((len(feats), len(names)), np.nan)
    for a, f in enumerate(feats):
        v = np.array([tl["phase_median"].get(f"{nm}:{f}", np.nan) if tl["phase_median"].get(f"{nm}:{f}") is not None else np.nan for nm in names], float)
        if np.isfinite(v).any():
            Z[a] = (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
    fig, ax = plt.subplots(figsize=(12, 4.2))
    im = ax.imshow(Z, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([f"{nm}\n(n={tl['n'][nm]})" for nm in names], fontsize=8)
    ax.set_yticks(range(len(feats))); ax.set_yticklabels(feats, fontsize=8)
    for a in range(len(feats)):
        for b in range(len(names)):
            if np.isfinite(Z[a, b]):
                ax.text(b, a, f"{Z[a, b]:+.1f}", ha="center", va="center", fontsize=6)
    plt.colorbar(im, ax=ax, label="phase median, z-scored across phases")
    ax.set_title("Operator measurements by developmental phase (median per embryo over its own phase interval)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig17_phase_heatmap.png"), dpi=150); plt.close(fig)
    # ---- expansion
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    groups = exp_summary["by_TE"]
    ax = axes[0]
    for k, g in enumerate(["A", "B", "C"]):
        if g in groups:
            v = [r["slope"] for r in exp_rows if r["TE"] == g]
            ax.boxplot(v, positions=[k], widths=0.6, showfliers=False)
            ax.text(k, groups[g]["q75"], f"n={len(v)}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"TE {g}" for g in ["A", "B", "C"]])
    ax.set_ylabel("expansion rate d r_eq / dt (µm/h), tB → tEB")
    ax.set_title(f"blastocyst expansion vs TE grade (Kruskal p = {groups.get('kruskal_p', float('nan')):.3g})")
    ax = axes[1]
    tb = [r["tB"] for r in exp_rows]; sl = [r["slope"] for r in exp_rows]
    ax.scatter(tb, sl, s=8, alpha=0.5, color="#2a78d6")
    ax.set_xlabel("tB (hours post-ICSI)"); ax.set_ylabel("expansion rate (µm/h)")
    c = exp_summary["corr_with_tB"]
    ax.set_title(f"expansion rate vs time of blastocyst formation (Spearman ρ = {c['rho']:.2f}, p = {c['p']:.2g}, n = {c['n']})")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig17_expansion.png"), dpi=150); plt.close(fig)
    # ---- pace: per-stage correlations and arrest contrast
    stages = [s for s in TRANSITIONS if s in per]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    for k, st in enumerate(stages):
        d = per[st].get("spearman_speed_vs_interval")
        if d:
            ax.errorbar(k, d["rho"], yerr=[[d["rho"] - d["ci"][0]], [d["ci"][1] - d["rho"]]], fmt="o", color="#2a78d6", capsize=3)
            ax.text(k, ax.get_ylim()[0], f"n={per[st]['n_event']}", ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks(range(len(stages))); ax.set_xticklabels([f"{s}→" for s in stages], fontsize=8, rotation=45)
    ax.set_ylabel("Spearman ρ: motion 1–6 h after event vs time to next event")
    ax.set_title("Does motion after an event predict the next interval? (events only; 95% bootstrap CI)")
    ax = axes[1]
    xs, vals, labs = [], [], []
    for k, st in enumerate(stages):
        d = per[st].get("arrest_vs_event_speed")
        if d:
            xs += [k - 0.15, k + 0.15]; vals += [d["event_median"], d["arrest_median"]]; labs.append((k, d["auc"]))
    if xs:
        ax.bar(xs, vals, width=0.3, color=["#2a78d6", "#eb6834"] * len(labs))
        for k, auc in labs:
            ax.text(k, max(vals) * 1.01, f"AUC {auc:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(stages))); ax.set_xticklabels(stages, fontsize=8, rotation=45)
    ax.set_ylabel("median flow speed in window (µm/h)")
    ax.set_title("Embryos that never reach the next event (arrest ≥ 24 h follow-up) vs. those that do")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig17_pace.png"), dpi=150); plt.close(fig)


embs_ref = []


def main():
    t0 = time.time()
    names, embs = load_embryos()
    idx = {n: k for k, n in enumerate(names)}
    embs_ref.extend(embs)
    nqc = sum(e["qc"] for e in embs)
    n_pub = sum(1 for e in embs if e["ring_bal"] >= 0.6 and e["ring_contrast"] >= 1.0)
    n_ring = sum(1 for e in embs if 35.0 <= e["ring_um"] <= 65.0)
    print(f"[f17c] {len(embs)} embryos with Tier-1/2 outputs; published QC {n_pub}; day-1 ring 35-65 um {n_ring}; "
          f"final QC pass {nqc} ({time.time() - t0:.0f}s)", flush=True)
    if nqc < int(os.environ.get("F17_MINQC", "20")):
        print("[f17c] too few QC-passing embryos; nothing to analyse"); print("F17C-DONE"); return
    tl = timeline(names, embs)
    exp_rows, exp_summary = expansion(names, embs, idx)
    print(f"[f17c] expansion: n={exp_summary['n']}, median {exp_summary['slope_um_per_h']['median']:.3f} µm/h, "
          f"TE groups {exp_summary['by_TE']}, corr with tB {exp_summary['corr_with_tB']}", flush=True)
    pace_rows = build_pace(names, embs)
    print(f"[f17c] pace rows: {len(pace_rows)} (events {sum(r['event'] for r in pace_rows)}, embryos {len(set(r['i'] for r in pace_rows))})", flush=True)
    per = per_stage(pace_rows)
    cox = cox_analysis(pace_rows)
    assoc = associations(names, embs, idx)
    print(f"[f17c] phase-level associations: {assoc['n']} embryos, {assoc['n_tests']} tests, max AUC for reaching tB {assoc['auc_max']:.2f}, min KW p {assoc['kw_min']:.2f}", flush=True)
    figures(tl, exp_rows, exp_summary, pace_rows, per, names, idx)
    json.dump(dict(n_embryos=len(embs), n_qc=nqc, timeline=tl, expansion=dict(rows=exp_rows, summary=exp_summary),
                   pace=dict(rows=pace_rows, per_stage=per, cox=cox), associations=assoc),
              open(os.path.join(OUT, "pilot_f17.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(cox={k: v for k, v in cox.items() if k != "models"}, cindex={k: v.get("cv_cindex") for k, v in cox.get("models", {}).items()},
                          per_stage={s: {k2: v2 for k2, v2 in d.items() if k2 in ("n", "n_event", "n_arrest", "spearman_speed_vs_interval", "arrest_vs_event_speed")} for s, d in per.items()}),
                     indent=1, default=float))
    print(f"[f17c] figures + pilot_f17.json written to {OUT}  ({time.time() - t0:.0f}s)")
    print("F17C-DONE")


if __name__ == "__main__":
    main()
