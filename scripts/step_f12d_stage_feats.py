#!/usr/bin/env python
"""step_f12d_stage_feats.py -- staging inputs for f12d checkpoints (needed by step_f15_unified_eval.py --only-staging):
  * work/f14/feats_<tag>.npz           : nopos single-tubelet appearance tokens ("tok", step_f14_downstream_suite.encode_single_tubelet_nopos)
                                         merged with the cached strict horizon features h24..h72 if that file already exists
  * work/f14b/<tag>_causal_tok.npz     : strict causal prefix tokens ("tok", step_f14b_dynamic_staging.causal_tokens_ours)
Both extractors are the paper's (F14 / F14b), used verbatim. tag = f12d_<steps>_s<seed>, ckpt = work/f12d_phys_dyn_<steps>_s<seed>/mae_last.pt
Run (GPU): python -I scripts/step_f12d_stage_feats.py [--steps 60k] [--seeds 0,1,2]
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
SCRIPTS = os.path.join(PROJ, "scripts")


def load_mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


t0 = time.time()
f14 = load_mod("f14", "step_f14_downstream_suite.py")
f14b = load_mod("f14b", "step_f14b_dynamic_staging.py")
ap = argparse.ArgumentParser()
ap.add_argument("--steps", default="60k")
ap.add_argument("--seeds", default="0,1,2")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vid = f14.f12b.Videos()
hours = vid.meta["hours"]
os.makedirs(os.path.join(PROJ, "work", "f14"), exist_ok=True)
os.makedirs(os.path.join(PROJ, "work", "f14b"), exist_ok=True)
print(f"[f12d-stage] dev={dev}  steps={a.steps} seeds={a.seeds}", flush=True)

for S in [int(s) for s in a.seeds.split(",")]:
    tag = f"f12d_{a.steps}_s{S}"
    ck = os.path.join(PROJ, "work", f"f12d_phys_dyn_{a.steps}_s{S}", "mae_last.pt")
    fp = os.path.join(PROJ, "work", "f14", f"feats_{tag}.npz")
    cp = os.path.join(PROJ, "work", "f14b", f"{tag}_causal_tok.npz")
    if not os.path.exists(ck):
        print(f"  [skip] {tag}: no {ck}", flush=True)
        continue
    if os.path.exists(fp) and os.path.exists(cp):
        print(f"  {tag}: both cached", flush=True)
        continue
    m = f14b.load_arm(ck, dev)
    if not os.path.exists(cp):
        tok_c = f14b.causal_tokens_ours(m, vid, dev).astype(np.float32)
        np.savez_compressed(cp, tok=tok_c.astype(np.float16))
        print(f"  {tag}: causal prefix tokens {tok_c.shape} ({time.time()-t0:.0f}s)", flush=True)
    if not os.path.exists(fp) or "tok" not in np.load(fp).files:
        tok = np.asarray(f14.encode_single_tubelet_nopos(m, vid, dev)).astype(np.float32)
        hz = {}
        if os.path.exists(fp):
            z = np.load(fp)
            hz = {k: z[k] for k in z.files}
        else:
            for H in f14.HORIZONS:
                hz[f"h{int(H)}"] = f14.encode_strict_H(m, vid, hours, H, dev).astype(np.float32)
        np.savez_compressed(fp, tok=tok.astype(np.float16), **hz)
        print(f"  {tag}: nopos appearance tokens {tok.shape} + horizons {sorted(hz)} ({time.time()-t0:.0f}s)", flush=True)
    del m
    torch.cuda.empty_cache()
print("F12D-STAGE-DONE", flush=True)
