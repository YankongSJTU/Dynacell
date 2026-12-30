#!/usr/bin/env python
"""step_f16e_fair_timing.py -- E3 of the 2026-12-28 expert review: the cost comparison of Table 1 / Fig. 3d is
cross-hardware (Stokes solver on a batched A800 vs Farneback / TV-L1 on one CPU core).  Two fair additions on the
SAME synthetic movies (amp60 / amp300 / hard60 of step_f12g_flow_baselines):
  --part cpu : the published F11 solver on the CPU with 1 / 4 / 8 threads (the Farneback / TV-L1 numbers are 1 thread)
  --part raft: RAFT-Small (torchvision, pretrained) on the same A800 as the solver, batched, raw and high-passed inputs,
               with its accuracy (cosine(true), speed ratio) -- a learned optical-flow GPU baseline
Run: CUDA_VISIBLE_DEVICES="" python -I scripts/step_f16e_fair_timing.py --part cpu     (SLURM cpu partition)
     CUDA_VISIBLE_DEVICES=<g> python -I scripts/step_f16e_fair_timing.py --part raft   (SLURM gpu partition)
  -> results/f16/fair_timing_{cpu,raft}.json
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
RES = os.environ.get("F16_RES") or os.path.join(PROJ, "results", "f16")
os.makedirs(RES, exist_ok=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


f11 = load("f11", os.path.join(PROJ, "scripts", "step_f11_oocytor_flow.py"))
K_UM_MIN = f11.PX_UM * 60.0 / f11.DT_MIN


def harden(frames, disk, contrast=0.4, extra_noise=0.03, seed=1):
    H, W = frames.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot(yy - (H - 1) / 2, xx - (W - 1) / 2)
    rim = 0.08 * np.exp(-((r - 120.0) / 1.5) ** 2) - 0.06 * disk[0].astype(np.float32)
    tex = frames - (0.5 + rim[None])
    rng = np.random.default_rng(seed)
    return (0.5 + contrast * tex + extra_noise * rng.standard_normal(frames.shape).astype(np.float32) + rim[None]).astype(np.float32)


def cases():
    for case, amp, hard in (("amp60", 60.0, False), ("amp300", 300.0, False), ("hard60", 60.0, True)):
        frames, uxt, uyt, disk, cy, cx = f11.synth_movie(amp=amp)
        if hard:
            frames = harden(frames, disk)
        x = torch.from_numpy(frames).float().unsqueeze(1)
        hp = f11.highpass(x)
        masks = torch.from_numpy(disk).float().unsqueeze(1)
        interior = f11.erode(masks, f11.ERODE)
        bn_x, bn_y, band = f11.boundary(masks)
        yield case, dict(x=x, hp=hp, interior=interior, bn_x=bn_x, bn_y=bn_y, band=band, uxt=uxt, uyt=uyt, cy=cy, cx=cx)


def cos_np(ux0, uy0, ux1, uy1, m):
    num = ((ux0 * ux1 + uy0 * uy1) * m).sum()
    den = math.sqrt(((ux0 ** 2 + uy0 ** 2) * m).sum() * ((ux1 ** 2 + uy1 ** 2) * m).sum()) + 1e-12
    return float(num / den)


def rms_inside(ux, uy, m):
    return float(np.sqrt(((ux ** 2 + uy ** 2) * m).sum() / max(m.sum(), 1)))


def part_cpu(a):
    dev = torch.device("cpu")
    out = {}
    for case, c in cases():
        T = c["x"].shape[0]
        cyt, cxt = torch.full((T - 1,), c["cy"]), torch.full((T - 1,), c["cx"])
        px, py = torch.from_numpy(c["uxt"])[:, None], torch.from_numpy(c["uyt"])[:, None]
        m_t = c["interior"][:-1] > 0.5
        sp_true = float(np.median(f11.flow_stats(px, py, c["interior"][:-1], cyt, cxt)["speed"].numpy())) * K_UM_MIN
        out[case] = dict(true_speed=sp_true, rows=[])
        # batch of 1 (one pair at a time, as a CPU user would) and batch of all pairs, per thread count
        for nth in (1, 4, 8):
            torch.set_num_threads(nth)
            for bs in (1, T - 1):
                tt = time.time()
                if bs == 1:
                    Us = [f11.invert_flow(c["hp"][t:t + 1], c["hp"][t + 1:t + 2], c["interior"][t:t + 1], c["bn_x"][t:t + 1], c["bn_y"][t:t + 1], c["band"][t:t + 1])
                          for t in range(T - 1)]
                    Ux, Uy = torch.cat([u for u, _ in Us], 0), torch.cat([v for _, v in Us], 0)      # all pairs, in order
                else:
                    Ux, Uy = f11.invert_flow(c["hp"][:-1], c["hp"][1:], c["interior"][:-1], c["bn_x"][:-1], c["bn_y"][:-1], c["band"][:-1])
                ms = 1000 * (time.time() - tt) / (T - 1)
                sp = f11.flow_stats(Ux, Uy, c["interior"][:-1], cyt, cxt)["speed"].numpy() * K_UM_MIN
                cos = f11.cosine(Ux, Uy, px, py, m_t)
                r = dict(threads=nth, batch=bs, ms_per_pair=float(ms), cos=float(np.median(cos)), speed_ratio=float(np.median(sp) / sp_true))
                out[case]["rows"].append(r)
                print(f"[e3-cpu] {case:7s} threads {nth} batch {bs:2d}: {ms:8.1f} ms/pair  cosine {r['cos']:+.3f}  speed ratio {r['speed_ratio']:.2f}", flush=True)
    json.dump(out, open(os.path.join(RES, "fair_timing_cpu.json"), "w"), indent=1, default=float)
    print("F16E-CPU-DONE", flush=True)


def part_raft(a):
    from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
    dev = torch.device("cuda")
    m = raft_small(weights=Raft_Small_Weights.DEFAULT).to(dev).eval()
    out = {}
    for case, c in cases():
        x, hp = c["x"].to(dev), c["hp"].to(dev)
        T = x.shape[0]
        px, py = torch.from_numpy(c["uxt"]).to(dev)[:, None], torch.from_numpy(c["uyt"]).to(dev)[:, None]
        m_t = c["interior"][:-1] > 0.5
        sp_true = float(np.median(f11.flow_stats(px, py, c["interior"][:-1].to(dev), torch.full((T - 1,), c["cy"], device=dev), torch.full((T - 1,), c["cx"], device=dev))["speed"].cpu().numpy())) * K_UM_MIN
        out[case] = dict(true_speed=sp_true, rows=[])
        hp_n = (hp - hp.min()) / (hp.max() - hp.min()).clamp(min=1e-6)
        for inp_name, inp in (("raw", x), ("highpass", hp_n)):
            for amp16 in (False, True):
                tt = time.time()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp16):
                    fl = m(inp[:-1].expand(-1, 3, -1, -1).contiguous(), inp[1:].expand(-1, 3, -1, -1).contiguous())[0]
                torch.cuda.synchronize()
                ms = 1000 * (time.time() - tt) / (T - 1)
                fl = fl.float()
                ux, uy = fl[:, 0:1], fl[:, 1:2]                                  # (dx, dy) in px
                sp = f11.flow_stats(ux, uy, c["interior"][:-1].to(dev), torch.full((T - 1,), c["cy"], device=dev), torch.full((T - 1,), c["cx"], device=dev))["speed"].cpu().numpy() * K_UM_MIN
                cos = f11.cosine(ux, uy, px, py, m_t.to(dev))
                mm = m_t[:, 0].numpy()
                ux_s, uy_s = ux[:, 0].cpu().numpy(), uy[:, 0].cpu().numpy()
                r = dict(input=inp_name, fp16=amp16, ms_per_pair=float(ms), cos=float(np.median(cos)), speed_ratio=float(np.median(sp) / sp_true),
                         cos_median_per_pair=[float(cos_np(ux_s[t], uy_s[t], c["uxt"][t], c["uyt"][t], mm[t])) for t in range(T - 1)][:3])
                out[case]["rows"].append(r)
                print(f"[e3-raft] {case:7s} {inp_name:8s} {'fp16' if amp16 else 'fp32'}: {ms:7.2f} ms/pair  cosine(true) {r['cos']:+.3f}  speed ratio {r['speed_ratio']:.2f}", flush=True)
    n_par = sum(p.numel() for p in m.parameters()) / 1e6
    out["raft_small_params_M"] = n_par
    json.dump(out, open(os.path.join(RES, "fair_timing_raft.json"), "w"), indent=1, default=float)
    print(f"F16E-RAFT-DONE  RAFT-Small {n_par:.2f}M params", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["cpu", "raft"], required=True)
    a = ap.parse_args()
    part_cpu(a) if a.part == "cpu" else part_raft(a)


if __name__ == "__main__":
    main()
