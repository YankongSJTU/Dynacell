#!/usr/bin/env python
"""step_f16c_merge.py -- concatenate the per-embryo Tier-1/2 targets (step_f16b_distill_targets.py) into training
memmaps, standardisation statistics (train_emb of the F12b three-way split only: the test embryos never enter the
statistics) and a QC summary.

Validity of an x128 frame as a distillation target (all must hold):
  pair decoded  &  ring balance >= BAL_MIN  &  Tier-1 centre offset <= OFF_MAX fine px
  & radius ratio (f1g / texture ring) in [RR_LO, RR_HI]  &  eroded interior >= IN_MIN px at 128 res  &  finite speed
Outputs (work/f16/targets/): flow.npy (N,48,128,128,2) f16 um/h; m_in.npy, m_zona.npy (N,48,128,128) uint8 0/255;
  t2.npy (N,48,5), t1.npy (N,48,7) float32 (nan where invalid); cons.npy (N,48); valid.npy (N,48) bool;
  stats.npz: flow_center/scale (2,), sc_center/scale (12,) robust (median, IQR/1.349) over train_emb valid frames;
  qc_summary.json
Run (login node, CPU, ~2 min): python -I scripts/step_f16c_merge.py
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
F16 = os.environ.get("F16_OUT") or os.path.join(PROJ, "work", "f16")
OUTD = os.path.join(F16, "targets")
T, S, N_SC = 48, 128, 12
BAL_MIN, OFF_MAX, RR_LO, RR_HI, IN_MIN = 0.40, 15.0, 0.60, 1.60, 300


def split_three_way(n):
    """the F12b three-way split, imported from step_f12b_phys_mae (torch randperm: a numpy re-implementation
    gives a DIFFERENT permutation)"""
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("f12b", os.path.join(PROJ, "scripts", "step_f12b_phys_mae.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    tr, va, te = m.split_three_way(n, seed=0, val_frac=0.10)
    return tr.numpy(), va.numpy(), te.numpy()


def robust(v):
    v = v[np.isfinite(v)]
    if len(v) < 10:
        return 0.0, 1.0
    c = float(np.median(v))
    q25, q75 = np.percentile(v, [25, 75])
    s = float((q75 - q25) / 1.349)
    if not np.isfinite(s) or s < 1e-6:
        s = float(v.std()) if float(v.std()) > 1e-6 else 1.0
    return c, s


def main():
    pm = dict(np.load(os.path.join(F16, "pair_meta.npz")))
    N = len(pm["vids"])
    train_emb, val_emb, test_emb = split_three_way(N)
    flow = np.zeros((N, T, S, S, 2), np.float16)
    m_in = np.zeros((N, T, S, S), np.uint8)
    m_zona = np.zeros((N, T, S, S), np.uint8)
    t2 = np.full((N, T, 5), np.nan, np.float32)
    t1 = np.full((N, T, 7), np.nan, np.float32)
    cons = np.full((N, T), np.nan, np.float32)
    valid = np.zeros((N, T), bool)
    hours = np.asarray(pm["hours"])[:, :, 0]
    qc_rows, n_missing, n_reject = [], [], 0
    reasons = dict(balance=0, centre=0, radius_ratio=0, interior=0, speed=0)
    files = sorted(glob.glob(os.path.join(OUTD, "s*", "*.npz")))
    print(f"[f16c] {len(files)} per-embryo files", flush=True)
    for p in files:
        i = int(os.path.basename(p)[:-4])
        z = np.load(p)
        idx = z["idx"]
        r_bal, off, rr, inpx, sp = float(z["ring_bal"]), z["qc"][:, 0], z["qc"][:, 1], z["qc"][:, 4], z["qc"][:, 5]
        good = np.ones(len(idx), bool)
        for name, cond in (("balance", np.full(len(idx), r_bal >= BAL_MIN)), ("centre", off <= OFF_MAX),
                           ("radius_ratio", (rr >= RR_LO) & (rr <= RR_HI)), ("interior", inpx >= IN_MIN),
                           ("speed", np.isfinite(sp) & (sp > 0))):
            reasons[name] += int((~cond & good).sum())
            good &= cond
        n_reject += int((~good).sum())
        sel = idx[good]
        flow[i, sel] = z["flow"][good]
        m_in[i, sel] = z["m_in"][good]
        m_zona[i, sel] = z["m_zona"][good]
        t2[i, sel] = z["t2"][good]
        t1[i, sel] = z["t1"][good]
        cons[i, idx] = z["cons"]
        valid[i, sel] = True
        qc_rows.append(dict(i=i, L=int(len(idx)), n_valid=int(good.sum()), ring_bal=r_bal, ring_score=float(z["ring_score"]),
                            centre_off_med=float(np.nanmedian(off)), radius_ratio_med=float(np.nanmedian(rr)),
                            interior_med=float(np.nanmedian(inpx)), speed_med=float(np.nanmedian(sp)) if np.isfinite(sp).any() else None,
                            cons_med=float(np.nanmedian(z["cons"])) if np.isfinite(z["cons"]).any() else None,
                            r_eq_um_med=float(np.nanmedian(z["g_r_eq"])), t_fit=float(z["t_fit"]), t_flow=float(z["t_flow"])))
    for i in range(N):
        if not os.path.exists(os.path.join(OUTD, f"s{i % 4}", f"{i}.npz")) and not any(r["i"] == i for r in qc_rows):
            n_missing.append(i)
    # tubelets with both frames valid
    vt = valid.reshape(N, T // 2, 2).all(-1)
    print(f"[f16c] valid frames {int(valid.sum()):,} / {int(np.isfinite(hours).sum()):,} timed frames "
          f"({valid.sum() / max(1, np.isfinite(hours).sum()) * 100:.1f}%); valid tubelets {int(vt.sum()):,} / {N * T // 2:,}; "
          f"rejected {n_reject:,} frames by {reasons}; embryos without a file: {len(n_missing)}", flush=True)
    print(f"[f16c] valid frames <= 48 h: {int((valid & np.isfinite(hours) & (hours <= 48)).sum()):,}; "
          f"> 48 h: {int((valid & np.isfinite(hours) & (hours > 48)).sum()):,}", flush=True)

    # ---- standardisation on train_emb only ------------------------------------------------------
    tr = np.zeros(N, bool)
    tr[train_emb] = True
    sel = valid & tr[:, None]
    fl = flow[sel].astype(np.float32)                               # (n, S, S, 2)
    mi = m_in[sel] > 127
    u = fl[mi]                                                     # interior velocity samples
    fc, fs = zip(*[robust(u[:, c]) for c in range(2)])
    sc = np.concatenate([t2[sel], t1[sel]], -1)                    # (n, 12)
    scc, scs = zip(*[robust(sc[:, c]) for c in range(N_SC)])
    stats = dict(flow_center=np.array(fc, np.float32), flow_scale=np.array(fs, np.float32),
                 sc_center=np.array(scc, np.float32), sc_scale=np.array(scs, np.float32),
                 train_emb=train_emb, val_emb=val_emb, test_emb=test_emb,
                 flow_median_abs_um_h=float(np.median(np.sqrt(u[:, 0] ** 2 + u[:, 1] ** 2))) if len(u) else None,
                 sc_median=np.nanmedian(sc, 0) if len(sc) else None)
    print(f"[f16c] standardisation (train_emb, n={int(sel.sum())} frames): flow centre {np.round(fc, 3)} scale {np.round(fs, 3)} um/h "
          f"(median |u| {stats['flow_median_abs_um_h']:.3f} um/h); scalars centre {np.round(scc, 3)} scale {np.round(scs, 3)}", flush=True)

    for name, arr, dt in (("flow", flow, np.float16), ("m_in", m_in, np.uint8), ("m_zona", m_zona, np.uint8)):
        mm = np.lib.format.open_memmap(os.path.join(OUTD, f"{name}.npy"), mode="w+", dtype=dt, shape=arr.shape)
        mm[:] = arr
        mm.flush()
        del mm
    np.save(os.path.join(OUTD, "t2.npy"), t2)
    np.save(os.path.join(OUTD, "t1.npy"), t1)
    np.save(os.path.join(OUTD, "cons.npy"), cons)
    np.save(os.path.join(OUTD, "valid.npy"), valid)
    np.savez(os.path.join(OUTD, "stats.npz"), **stats)
    summary = dict(n_files=len(files), n_missing=n_missing, valid_frames=int(valid.sum()), timed_frames=int(np.isfinite(hours).sum()),
                   valid_tubelets=int(vt.sum()), rejected=n_reject, reject_reasons=reasons,
                   thresholds=dict(BAL_MIN=BAL_MIN, OFF_MAX=OFF_MAX, RR_LO=RR_LO, RR_HI=RR_HI, IN_MIN=IN_MIN),
                   per_embryo=qc_rows, stats={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in stats.items()})
    json.dump(summary, open(os.path.join(OUTD, "qc_summary.json"), "w"), indent=1)
    print("[f16c] wrote flow/m_in/m_zona/t2/t1/cons/valid/stats ->", OUTD, flush=True)
    print("F16C-MERGE-DONE", flush=True)


if __name__ == "__main__":
    main()
