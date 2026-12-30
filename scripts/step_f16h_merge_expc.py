#!/usr/bin/env python
"""step_f16h_merge_expc.py -- Exp C (decoder-only refit, cross-species) with the 60k three-seed encoders: average the three
per-seed tables of step_f15c_xspecies_decoder.py (--tag 60k_s{0,1,2}) into one table in the same format, so that the
manuscript's {{f2:dec.*}} placeholders read the 60k model (review 2026-12-28, minor 3).
Run: python -I scripts/step_f16h_merge_expc.py   -> results/f16/table_f15c_xspecies_decoder_60k.csv, work/f15/f15c_decoder_60k_ens.json
"""
import csv
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
RES, W15, OUT = os.path.join(PROJ, "results"), os.path.join(PROJ, "work", "f15"), os.path.join(PROJ, "results", "f16")
os.makedirs(OUT, exist_ok=True)
NUM = ("model_psnr_db", "baseline_psnr_db", "linear_psnr_db", "gain_vs_zeroshot_db", "gain_ci_lo", "gain_ci_hi", "gain_vs_baseline_db", "share_movies_above_baseline")
rows_by_key, js = {}, []
for S in (0, 1, 2):
    p_csv, p_js = os.path.join(RES, f"table_f15c_xspecies_decoder_60k_s{S}.csv"), os.path.join(W15, f"f15c_decoder_60k_s{S}.json")
    if not (os.path.exists(p_csv) and os.path.exists(p_js)):
        print(f"[expc] seed {S} missing (skipped)", flush=True)
        continue
    js.append(json.load(open(p_js, encoding="utf-8")))
    with open(p_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows_by_key.setdefault((r["mask"], r["decoder"]), []).append(r)
assert len(js) >= 2, "need at least two seeds"
out_rows = []
for (mask, dec), rows in rows_by_key.items():
    o = dict(mask=mask, decoder=dec)
    for k in NUM:
        v = [float(r[k]) for r in rows if r[k] not in ("", "None")]
        o[k] = f"{np.mean(v):+.3f}" if k.startswith("gain") else (f"{np.mean(v):.3f}" if v else "")
        if k in ("gain_ci_lo", "gain_ci_hi") and v:
            o[k] = f"{np.mean(v):+.3f}"
    o["n_movies"] = rows[0]["n_movies"]
    out_rows.append(o)
p_out = os.path.join(OUT, "table_f15c_xspecies_decoder_60k.csv")
with open(p_out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["mask", "decoder", *NUM, "n_movies"])
    w.writeheader()
    w.writerows(out_rows)
# seed spread for the text
summ = {}
for key in ("tube90", "causal12"):
    zs = [j["summary"][key]["zeroshot"] for j in js]
    ft = [j["summary"][key]["ft"]["model"] for j in js]
    sc = [j["summary"][key]["scratch"]["model"] for j in js]
    summ[key] = dict(zeroshot=[float(x) for x in zs], ft=[float(x) for x in ft], scratch=[float(x) for x in sc],
                     zeroshot_mean=float(np.mean(zs)), ft_mean=float(np.mean(ft)), scratch_mean=float(np.mean(sc)),
                     ft_gain_mean=float(np.mean([j["summary"][key]["ft"]["gain_vs_zeroshot"] for j in js])),
                     ft_gain_ci=[float(np.mean([j["summary"][key]["ft"]["gain_ci"][0] for j in js])), float(np.mean([j["summary"][key]["ft"]["gain_ci"][1] for j in js]))],
                     base=float(js[0]["summary"][key]["base"]), n_movies=js[0]["summary"][key]["n_movies"], n_seeds=len(js))
json.dump(summ, open(os.path.join(W15, "f15c_decoder_60k_ens.json"), "w"), indent=1)
print("[expc] 60k three-seed mean:", json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk in ("zeroshot_mean", "ft_mean", "scratch_mean", "ft_gain_mean", "ft_gain_ci", "base", "n_seeds")} for k, v in summ.items()}))
print(f"[expc] wrote {p_out} and work/f15/f15c_decoder_60k_ens.json")
print("F16H-EXPC-DONE", flush=True)
