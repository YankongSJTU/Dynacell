#!/usr/bin/env python
"""step_f12g_flow_fig.py -- encoder cost + figure of the optical-flow control (2026-12-23, split out of step_f12g_flow_baselines.py)

Redraws paper_v4/fig_flow_baselines.png from results/f12g/flow_baselines.json without the 2.7 h real-movie segment:
  python -I scripts/step_f12g_flow_fig.py        (GPU, ~1 min: encoder timing + figure; rewrites the JSON's encoder_ms_per_tubelet)
The baseline script imports encoder_ms_per_tubelet() / make() from here for its own final figure.
12-24: no bars any more -- (a) condition-response lines, (c) lollipop dot plots, (d) log-scale dot plot.
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
SCRIPTS = os.path.join(PROJ, "scripts")
OUTD = os.path.join(PROJ, "results", "f12g")
PAPER = os.environ.get("PAPER_DIR", os.path.join(PROJ, "paper_v4"))


def load_mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- encoder cost: the real read-out path for one tubelet
# (256 patch tokens through embed + position slot 0 + the 6 encoder blocks + final LayerNorm; B=128 on the GPU)
def encoder_ms_per_tubelet(ckpt="work/f12d_phys_dyn_60k_s0/mae_last.pt", B=128, reps=10):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f14 = load_mod("f14", "step_f14_downstream_suite.py")
    m = f14.load_arm(os.path.join(PROJ, ckpt), dev)
    f12b = f14.f12b
    NT, NS = f12b.NT, f12b.NS
    with torch.no_grad():
        patch = torch.randn(B, NS, f12b.C * f12b.TP * f12b.P * f12b.P, device=dev)
        pos0 = m.pos.view(1, NT, NS, -1)[0, 0]                              # position embedding of tubelet 0 -> (NS, dim)

        def forward():
            t = m.embed(patch) + pos0
            for b in m.enc:
                t = b(t)
            return m.enc_n(t).mean(1)
        for _ in range(3):
            forward()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tt = time.time()
        for _ in range(reps):
            forward()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tt) / (reps * B)
    print(f"[fig] frozen encoder: {ms:.4f} ms per tubelet ({NS} tokens, batch {B}, {dev})", flush=True)
    return float(ms)


# ---------------------------------------------------------------- palette check (OKLab dE, normal vision + Machado CVD simulation; no node on XF)
def _lin(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def _oklab(rgb):
    r, g, b = rgb
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_ = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, mm, s_ = l ** (1 / 3), m_ ** (1 / 3), s ** (1 / 3)
    return np.array([0.2104542553 * l_ + 0.7936177850 * mm - 0.0040720468 * s_,
                     1.9779984951 * l_ - 2.4285922050 * mm + 0.4505937099 * s_,
                     0.0259040371 * l_ + 0.7827717662 * mm - 0.8086757660 * s_])


CVD = {"protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
       "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
       "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]])}


def palette_report(pal):
    """pal: name -> '#rrggbb'. Prints the minimum pairwise dE per vision mode (OKLab x 100; >= 8 is the CVD target)."""
    lin = {k: np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) for k, v in ((k, _lin(c)) for k, c in pal.items())}
    ks = list(pal)
    for mode in ["normal"] + list(CVD):
        cols = {k: _oklab(np.clip(lin[k] if mode == "normal" else CVD[mode] @ lin[k], 0, 1)) for k in ks}
        pairs = [(ks[i], ks[j], 100 * float(np.linalg.norm(cols[ks[i]] - cols[ks[j]]))) for i in range(len(ks)) for j in range(i + 1, len(ks))]
        w = min(pairs, key=lambda t: t[2])
        print(f"[palette] {mode:6s} min dE {w[2]:5.1f}  ({w[0]} vs {w[1]})", flush=True)


# validated with the dataviz validator (all pairs, light surface): only green/orange is in the 6-8 CVD band -> every
# green or orange mark also carries a direct label; ILLK (fuchsia, 7.4 vs blue under protan) gets its own marker shape
C_SOLVER, C_FARNEBACK, C_TVL1, C_ILLK, C_ENCODER = "#991b1b", "#1d4ed8", "#ea580c", "#a21caf", "#047857"
INK, MUTED, GRID, SURF = "#18202c", "#475569", "#e2e8f0", "#ffffff"
M_SOLVER, M_FARNEBACK, M_TVL1, M_ILLK = "o", "s", "^", "D"


def make(synth, real, enc_ms, n_movies, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 300, "savefig.dpi": 300, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.9, "axes.labelsize": 8.6, "axes.titlesize": 9.3,
                         "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "legend.fontsize": 6.8})
    palette_report({"solver": C_SOLVER, "farneback": C_FARNEBACK, "tvl1": C_TVL1, "illk": C_ILLK, "encoder": C_ENCODER})

    fig = plt.figure(figsize=(11.0, 8.2), facecolor=SURF)
    gs = fig.add_gridspec(2, 2, left=0.075, right=0.975, top=0.905, bottom=0.085, wspace=0.32, hspace=0.50)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    sub = gs[1, 0].subgridspec(1, 2, wspace=0.75)
    ax_c1, ax_c2, ax_d = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1]), fig.add_subplot(gs[1, 1])

    # ---- a. synthetic ground truth: direction of a known divergence-free flow -- one line per method across the three movies
    cases = [("amp60", "vortex\n60 px²/frame"), ("amp300", "4-vortex\n300 px²/frame"), ("hard60", "low contrast + noise\n(amp 60)")]
    meths = [("solver", "Stokes inversion (ours)", C_SOLVER, M_SOLVER, "-"), ("farneback", "Farnebäck", C_FARNEBACK, M_FARNEBACK, "--"),
             ("tvl1", "TV-L1", C_TVL1, M_TVL1, "--"), ("illk", "ILLK", C_ILLK, M_ILLK, ":")]
    x = np.arange(3)
    ax_a.axvspan(1.5, 2.5, color=GRID, alpha=0.45, lw=0, zorder=0)
    for k, lab, c, mk, ls in meths:
        ys = [float(synth[case][k]["cos"]) for case, _ in cases]
        ax_a.plot(x, ys, ls=ls, color=c, lw=1.6, marker=mk, ms=7, mec=SURF, mew=1.0, label=lab, zorder=3)
        ax_a.annotate(f"{ys[2]:.2f}", (x[2], ys[2]), xytext=(9, 0), textcoords="offset points", va="center", fontsize=6.8, color=INK)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([c[1] for c in cases])
    ax_a.tick_params(axis="x", length=0)
    ax_a.set_xlim(-0.45, 2.6)
    ax_a.set_ylim(0.40, 1.06)
    ax_a.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_a.grid(axis="y", color=GRID, lw=0.7)
    ax_a.set_axisbelow(True)
    ax_a.set_ylabel("cosine with the true flow")
    ax_a.set_title("synthetic ground truth: direction of a known divergence-free flow", loc="left", pad=20)
    ax_a.legend(handles=[Line2D([0], [0], color=c, ls=ls, marker=mk, ms=6, mec=SURF, lw=1.4, label=lab) for _, lab, c, mk, ls in meths],
                frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.005), handlelength=1.6, columnspacing=1.1)

    # ---- b. population speed on the real oocytes, each to its own 2-4 h mean
    g = np.arange(0.0, 16.0, 0.25)                                          # the 0.25 h grid of population()
    late = (g >= 2) & (g <= 4)
    ax_b.axvspan(7.5, 10.0, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax_b.axvline(0.5, color=MUTED, ls="--", lw=0.9, zorder=1)
    ax_b.text(0.6, 2.92, "NEBD ≈ 0.5 h", fontsize=6.4, color=MUTED, va="top")
    ax_b.text(8.75, 1.95, "polar-body extrusion", fontsize=6.4, color=MUTED, va="top", ha="center")
    for key, c, lw, ls, alpha, lab in (("solver", C_SOLVER, 2.4, "-", 1.0, "Stokes solver (mechanics twin)"),
                                       ("farneback", C_FARNEBACK, 1.6, "-", 1.0, "Farnebäck, same frames"),
                                       ("tvl1", C_TVL1, 1.6, "--", 1.0, "TV-L1, same frames"),
                                       ("farneback_raw", C_FARNEBACK, 1.2, ":", 0.55, "Farnebäck on raw frames")):
        tr = np.array(real[key]["traj"], dtype=float)
        ax_b.plot(g, tr / tr[late].mean(), color=c, lw=lw, ls=ls, alpha=alpha, zorder=3, label=f"{lab}  ·  surge {real[key]['surge']:.2f}")
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0.85, 2.95)
    ax_b.set_xlabel("hours after recording start")
    ax_b.set_ylabel("population rms speed (× its 2–4 h mean)")
    ax_b.set_title(f"Oocytor oocytes (n = {n_movies}): every method sees the NEBD surge", loc="left")
    ax_b.legend(frameon=False, loc="upper right", title="surge = mean(0–1 h) / mean(2–4 h)", title_fontsize=6.6, labelspacing=0.35)
    ax_b.grid(axis="y", color=GRID, lw=0.7)
    ax_b.set_axisbelow(True)

    # ---- c1. temporal coherence of consecutive fields (lollipop from 0)
    coh = [("Stokes solver", real["solver"]["coh"], C_SOLVER, M_SOLVER), ("Farnebäck", real["farneback"]["coh"], C_FARNEBACK, M_FARNEBACK),
           ("TV-L1", real["tvl1"]["coh"], C_TVL1, M_TVL1)]
    y = np.arange(len(coh))[::-1]
    ax_c1.axvline(0, color=INK, lw=0.8, zorder=2)
    for yi, (lab, v, c, mk) in zip(y, coh):
        ax_c1.plot([0, v], [yi, yi], color=c, lw=1.4, alpha=0.55, zorder=2)
        ax_c1.scatter(v, yi, s=58, color=c, marker=mk, edgecolor=SURF, linewidth=1.0, zorder=3)
        ax_c1.text(v + (0.04 if v >= 0 else -0.04), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.0, color=INK)
    ax_c1.text(0.98, 0.97, "1 = consecutive fields identical\n0 = uncorrelated from pair to pair", transform=ax_c1.transAxes, ha="right", va="top",
               fontsize=5.9, color=MUTED)
    ax_c1.set_yticks(y)
    ax_c1.set_yticklabels([q[0] for q in coh], fontsize=7.2)
    ax_c1.tick_params(axis="y", length=0)
    ax_c1.set_ylim(-0.6, len(coh) - 0.4)
    ax_c1.set_xlim(-0.4, 1.1)
    ax_c1.set_xticks([-0.25, 0.25, 0.5, 0.75, 1.0])
    ax_c1.grid(axis="x", color=GRID, lw=0.7)
    ax_c1.set_axisbelow(True)
    ax_c1.set_xlabel("cosine(u$_t$, u$_{t+1}$), median")
    ax_c1.set_title("consecutive fields persist?", loc="left")

    # ---- c2. membrane interior vs the 12 px ring outside (lollipop from ratio 1 = pure drift)
    ratio = [("Farnebäck", real["farneback"]["int_ext"], C_FARNEBACK, M_FARNEBACK), ("TV-L1", real["tvl1"]["int_ext"], C_TVL1, M_TVL1)]
    y = np.arange(len(ratio) + 1)[::-1]
    ax_c2.axvline(1.0, color=MUTED, ls="--", lw=0.9, zorder=2)
    ax_c2.text(1.0, -0.5, "ratio 1 = pure drift", fontsize=5.9, color=MUTED, ha="center", va="top")
    for yi, (lab, v, c, mk) in zip(y[1:], ratio):
        ax_c2.plot([1.0, v], [yi, yi], color=c, lw=1.4, alpha=0.55, zorder=2)
        ax_c2.scatter(v, yi, s=58, color=c, marker=mk, edgecolor=SURF, linewidth=1.0, zorder=3)
        ax_c2.text(v + 0.04, yi, f"{v:.2f}", va="center", ha="left", fontsize=7.0, color=INK)
    ax_c2.text(2.12, y[0], "confined to the membrane", fontsize=5.9, color=MUTED, ha="right", va="center")
    ax_c2.set_yticks(y)
    ax_c2.set_yticklabels(["Stokes solver\n(n/a)", "Farnebäck", "TV-L1"], fontsize=7.2)
    ax_c2.tick_params(axis="y", length=0)
    ax_c2.set_ylim(-0.8, len(ratio) + 0.4)
    ax_c2.set_xlim(0.8, 2.15)
    ax_c2.set_xticks([1.0, 1.25, 1.5, 1.75, 2.0])
    ax_c2.grid(axis="x", color=GRID, lw=0.7)
    ax_c2.set_axisbelow(True)
    ax_c2.set_xlabel("rms speed inside / outside")
    ax_c2.set_title("confined to the cell?", loc="left")

    # ---- d. cost per frame pair (log-scale dot plot: no zero baseline on a log axis)
    rows = [("Stokes solver (GPU, batch)", float(synth["amp300"]["solver"]["ms_per_pair"]), C_SOLVER, M_SOLVER),
            ("Farnebäck (CPU, 1 core)", float(real["farneback"]["ms_per_pair"]), C_FARNEBACK, M_FARNEBACK),
            ("TV-L1 (CPU, 1 core)", float(real["tvl1"]["ms_per_pair"]), C_TVL1, M_TVL1)]
    if enc_ms is not None and np.isfinite(enc_ms):
        rows.append(("encoder (GPU, 1 tubelet)", float(enc_ms), C_ENCODER, "o"))
    # 2026-12-28 review (E3): the solver on one CPU core -- the hardware of the optical-flow baselines -- and a learned GPU flow
    f16d = os.path.join(PROJ, "results", "f16")
    try:
        C_ = json.load(open(os.path.join(f16d, "fair_timing_cpu.json")))
        r1 = next(x for x in C_["hard60"]["rows"] if x["threads"] == 1 and x["batch"] == 1)
        rows.insert(1, ("Stokes solver (CPU, 1 core)", float(r1["ms_per_pair"]), C_SOLVER, "s"))
    except Exception:
        pass
    try:
        Rf = json.load(open(os.path.join(f16d, "fair_timing_raft.json")))
        best = min((x for x in Rf["hard60"]["rows"] if x["input"] == "raw"), key=lambda x: x["ms_per_pair"])
        rows.insert(2, ("RAFT-Small, pretrained (GPU)", float(best["ms_per_pair"]), "#a21caf", "D"))
    except Exception:
        pass
    else:
        print("[fig] WARNING encoder timing unavailable -> encoder row omitted", flush=True)
    vals = [r[1] for r in rows]
    for i, (_, v, c, mk) in enumerate(rows):
        ax_d.scatter(v, i, s=58, color=c, marker=mk, edgecolor=SURF, linewidth=1.2, zorder=3)
        ax_d.text(v * 1.3, i, f"{v:.0f} ms" if v >= 100 else (f"{v:.1f} ms" if v >= 1 else f"{v:.2f} ms"), va="center", ha="left", fontsize=7.0, color=INK)
    ax_d.set_yticks(range(len(rows)))
    ax_d.set_yticklabels([r[0] for r in rows], fontsize=7.0)
    ax_d.set_xscale("log")
    ax_d.set_xlim(min(vals) / 4, max(vals) * 4)
    ax_d.set_ylim(-0.6, len(rows) - 0.4)
    ax_d.grid(axis="x", color=GRID, lw=0.7)
    ax_d.set_axisbelow(True)
    ax_d.tick_params(axis="y", length=0)
    ax_d.set_xlabel("ms per frame pair (log scale; one tubelet = one pair)")
    ax_d.set_title("cost per frame pair", loc="left")

    fig.suptitle("Unconstrained optical flow on the solver's exact inputs vs the incompressible-Stokes inversion: "
                 "direction (synthetic truth), population surge, controls, cost", fontsize=10.0, y=0.985)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, facecolor=SURF)
    plt.close(fig)
    print(f"[fig] wrote {out_png}", flush=True)


if __name__ == "__main__":
    p_json = os.path.join(OUTD, "flow_baselines.json")
    R = json.load(open(p_json))
    os.makedirs(OUTD, exist_ok=True)
    if os.environ.get("MODE") == "fig":                                     # redraw from the JSON only (CPU): keep the stored encoder timing
        enc_ms = float(R.get("encoder_ms_per_tubelet", float("nan")))
    else:
        try:
            enc_ms = encoder_ms_per_tubelet()
        except Exception as e:                                              # never silent: the figure drops the row and says so
            print(f"[fig] encoder timing FAILED: {e!r}", flush=True)
            enc_ms = float("nan")
    R["encoder_ms_per_tubelet"] = enc_ms
    make(R["synthetic"], R["real"], enc_ms, n_movies=int(R["n_movies"]), out_png=os.path.join(PAPER, "fig_flow_baselines.png"))
    json.dump(R, open(p_json, "w"), indent=1, default=float)
    print("F12G-FIG-DONE", flush=True)
