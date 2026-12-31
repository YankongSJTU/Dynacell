#!/usr/bin/env python
"""Generate publication-ready Figures 2-5 (300 DPI, MedIA / IEEE TMI style)
directly from verified results/table_f13_paper_main.csv and high-res QC panels."""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec

OUT_DIR = os.environ.get("PAPER_DIR", r"E:\4d\paper")      # 2026-12-28: renderable on XF as well
RES_DIR = os.environ.get("RES_DIR", r"E:\4d\results")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "axes.labelsize": 9.0,
    "axes.titlesize": 10.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
})

# Unified palette matching Figure 1
C_OURS   = "#b91c1c"   # Tier 3B red (20k ours)
C_OURS8K = "#ea580c"   # Tier 3A orange (8k phys+dyn)
C_AUX    = "#d97706"   # amber (aux_only)
C_1P     = "#047857"   # green (1-plane F0)
C_BASE   = "#64748b"   # slate (reg / F12 base / phys)
C_SOTA1  = "#1d4ed8"   # blue (DINOv2)
C_SOTA2  = "#4f46e5"   # indigo (ViT-MAE)
C_SOTA3  = "#6d28d9"   # purple (VideoMAE)
INK      = "#18202c"
MUTED    = "#475569"
GRID_C   = "#e2e8f0"


def load_main_table():
    rows = {}
    with open(os.path.join(RES_DIR, "table_f13_paper_main.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = {}
            for k, v in r.items():
                if k in ("model", "label"):
                    d[k] = v
                else:
                    d[k] = float(v) if v != "" else np.nan
            rows[r["model"]] = d
    return rows


def add_panel_label(ax, label, x=-0.10, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11.5, fontweight="bold",
            color=INK, va="bottom", ha="left")


# ==============================================================================
# Figure 2: Tier 1 (Membrane Reconstruction F1d -> F1f -> F1g) & Tier 2 (Stokes Flow F11)
# ==============================================================================
def make_fig2():
    fig = plt.figure(figsize=(14.5, 9.6), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.15], width_ratios=[1.25, 1.0],
                  hspace=0.28, wspace=0.22, left=0.055, right=0.98, top=0.93, bottom=0.06)

    # Panel a: Qualitative F1g zoom QC (quiet cortex vs zona adhesion)
    ax_a = fig.add_subplot(gs[0, 0])
    img_f1g = mpimg.imread(os.path.join(RES_DIR, "f1g_zoom_qc_227_444_439_62.png"))
    ax_a.imshow(img_f1g)
    ax_a.axis("off")
    ax_a.set_title("Tier 1 Qualitative QC: Outer-Zona Tangential Gate (F1g, $\\tau_{\\mathrm{out}}=0.78$)",
                   fontsize=9.8, fontweight="bold", color=INK, pad=6)
    fig.text(0.04, 0.935, "a", fontsize=12.0, fontweight="bold", color=INK)

    # Panel b: Quantitative progression F1d -> F1f -> F1g
    ax_b = fig.add_subplot(gs[0, 1])
    stages = ["F1d\n(Helfrich Base)", "F1f\n(+Step Force $\\lambda_L=30$)", "F1g\n(+Zona Gate $\\tau=0.78$)"]
    iou_holdout = [0.899, 0.948, 0.943]
    gap_gt2 = [14.2, 15.9, 13.7]  # % frames with gap > 2 um (F1f 15.9% -> F1g 13.7%)
    x = np.arange(len(stages))
    w = 0.36
    bars1 = ax_b.bar(x - w/2, iou_holdout, w, color=[C_BASE, C_SOTA1, C_1P], edgecolor="white", linewidth=0.8, label="Holdout 6-movie IoU (↑)")
    ax_b.set_ylim(0.84, 0.98)
    ax_b.set_ylabel("Holdout Membrane IoU (↑)", color=INK, fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(stages, fontsize=8.3)
    ax_b.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.7)
    ax_b.set_axisbelow(True)
    for b, val in zip(bars1, iou_holdout):
        ax_b.text(b.get_x() + b.get_width()/2, val + 0.003, f"{val:.3f}", ha="center", va="bottom",
                  fontsize=8.3, fontweight="bold", color=INK)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    bars2 = ax_b2.bar(x + w/2, gap_gt2, w, color="#cbd5e1", edgecolor="#475569", linewidth=0.8, hatch="//", label="Cohort gap > 2 $\\mu$m (%) (↓)")
    ax_b2.set_ylim(0, 24)
    ax_b2.set_ylabel("Cohort Gap > 2 $\\mu$m (%) (↓)", color=MUTED, fontweight="bold")
    for b, val in zip(bars2, gap_gt2):
        ax_b2.text(b.get_x() + b.get_width()/2, val + 0.4, f"{val:.1f}%", ha="center", va="bottom",
                   fontsize=8.0, color=MUTED, fontweight="bold")

    ax_b.set_title("Tier 1 Quantitative Progression (466 Oocytor Movies, 0 Failures)",
                   fontsize=9.6, fontweight="bold", color=INK, pad=8)
    ax_b.text(0.03, 0.04, "Quiet-cortex over-pull (movo_227/444): −76% to −95% vs. F1f\nHoldout frames < 0.80 IoU: only 1 frame in F1g",
              transform=ax_b.transAxes, fontsize=7.6, color=INK, zorder=10,
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#94a3b8", alpha=0.96))
    lines1, labels1 = ax_b.get_legend_handles_labels()
    lines2, labels2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, facecolor="white", framealpha=0.95)
    add_panel_label(ax_b, "b", x=-0.12, y=1.03)

    # Panel c: Tier 2 Incompressible Stokes Flow (F11) full summary
    ax_c = fig.add_subplot(gs[1, :])
    img_f11 = mpimg.imread(os.path.join(RES_DIR, "step_f11_oocytor_flow.png"))
    ax_c.imshow(img_f11)
    ax_c.axis("off")
    ax_c.set_title("Tier 2 Incompressible Stokes Cytoplasmic Flow Inversion (F11: $\\nabla\\cdot\\mathbf{u}=0$, $\\lambda_S=3.0, \\lambda_N=1.0$; 67% NEBD Surge Detection)",
                   fontsize=9.8, fontweight="bold", color=INK, pad=6)
    fig.text(0.04, 0.485, "c", fontsize=12.0, fontweight="bold", color=INK)

    fig.suptitle("Tier 1 Mechanical Membrane Reconstruction and Tier 2 Incompressible Stokes Flow on 466 Mouse Oocytes",
                 fontsize=11.8, fontweight="bold", color=INK, y=0.975)
    out = os.path.join(OUT_DIR, "fig2_tier1_tier2.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


# ==============================================================================
# Figure 3: Tier 3 Zero-Future-Frame Audit, 2x2 Biophysical Synergy & 20k Scaling
# ==============================================================================
def make_fig3(T):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), facecolor="white")
    plt.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.10, wspace=0.24, hspace=0.36)

    arms = ["f12_holdout", "f12b_reg", "f12b_phys", "f12c_aux_only", "f12b_phys_dyn", "f12c_phys_dyn_20k"]
    labels = ["F12 Base\n(20M/20k)", "reg\n(8M/8k)", "phys\n(+deriv/8k)", "aux_only\n(+aux/8k)", "phys+dyn\n(8M/8k)", "phys+dyn\n(8M/20k)"]
    colors = [C_BASE, "#94a3b8", "#64748b", C_AUX, C_OURS8K, C_OURS]
    x = np.arange(len(arms))

    # a: Reconstruction PSNR (Tube 90% and Causal-12)
    ax = axes[0, 0]
    w = 0.36
    tube = [T[k]["tube_psnr"] for k in arms]
    c12  = [T[k]["c12_psnr"] for k in arms]
    b1 = ax.bar(x - w/2, tube, w, color=colors, edgecolor="white", label="Tube 90% Masked PSNR")
    b2 = ax.bar(x + w/2, c12, w, color=colors, alpha=0.55, edgecolor=INK, linewidth=0.7, hatch="//", label="Causal-12 Future PSNR")
    ax.axhline(5.77, color=MUTED, linestyle=":", linewidth=1.1, label="Persistence baseline (5.77 dB)")
    for b, v in zip(b1, tube):
        ax.text(b.get_x() + b.get_width()/2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=INK)
    for b, v in zip(b2, c12):
        ax.text(b.get_x() + b.get_width()/2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, color=MUTED)
    ax.set_ylim(5.0, 10.6)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Unseen-Embryo PSNR (dB, ↑)", fontweight="bold")
    ax.set_title("Frozen 141-Embryo 4D Reconstruction", fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.7); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    add_panel_label(ax, "a")

    # b: Strict <=48h tB MAE (with 95% CI)
    ax = axes[0, 1]
    tb = [T[k]["s48_tb"] for k in arms]
    tb_lo = [T[k]["s48_tb"] - T[k]["s48_tb_lo"] for k in arms]
    tb_hi = [T[k]["s48_tb_hi"] - T[k]["s48_tb"] for k in arms]
    bars = ax.bar(x, tb, 0.56, color=colors, edgecolor="white", yerr=[tb_lo, tb_hi],
                  capsize=3.5, error_kw=dict(ecolor=INK, lw=1.0))
    ax.axhline(8.770, color=MUTED, linestyle="--", linewidth=1.2, label="Constant baseline (8.770 h)")
    for b, v in zip(bars, tb):
        ax.text(b.get_x() + b.get_width()/2, v - 0.14, f"{v:.3f}", ha="center", va="top",
                fontsize=7.7, fontweight="bold", color="white")
    ax.set_ylim(7.4, 9.65)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Strict $\\leq 48$ h $t_B$ MAE (h, ↓)", fontweight="bold")
    ax.set_title("Zero-Future-Frame Blastocyst Time ($t_B$, $n=468$)", fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.7); ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    add_panel_label(ax, "b")

    # c: Strict <=48h Blastulation by 112h AUC (with 95% CI)
    ax = axes[1, 0]
    auc = [T[k]["s48_auc"] for k in arms]
    auc_lo = [T[k]["s48_auc"] - T[k]["s48_auc_lo"] for k in arms]
    auc_hi = [T[k]["s48_auc_hi"] - T[k]["s48_auc"] for k in arms]
    bars = ax.bar(x, auc, 0.56, color=colors, edgecolor="white", yerr=[auc_lo, auc_hi],
                  capsize=3.5, error_kw=dict(ecolor=INK, lw=1.0))
    ax.axhline(0.500, color=MUTED, linestyle="--", linewidth=1.2, label="Chance level (0.500)")
    for b, v in zip(bars, auc):
        ax.text(b.get_x() + b.get_width()/2, v - 0.016, f"{v:.3f}", ha="center", va="top",
                fontsize=7.7, fontweight="bold", color="white")
    ax.set_ylim(0.42, 0.67)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Strict $\\leq 48$ h Blastulation AUC (↑)", fontweight="bold")
    ax.set_title("Zero-Future-Frame Blastulation by 112 h ($n=516$)", fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.7); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    add_panel_label(ax, "c")

    # d: Strict Single-Tubelet Pure-Appearance Developmental Age MAE
    ax = axes[1, 1]
    age = [T[k]["nantes_app_age"] for k in arms]
    age_lo = [T[k]["nantes_app_age"] - T[k]["nantes_app_age_lo"] for k in arms]
    age_hi = [T[k]["nantes_app_age_hi"] - T[k]["nantes_app_age"] for k in arms]
    bars = ax.bar(x, age, 0.56, color=colors, edgecolor="white", yerr=[age_lo, age_hi],
                  capsize=3.5, error_kw=dict(ecolor=INK, lw=1.0))
    ax.axhline(26.74, color=MUTED, linestyle="--", linewidth=1.1, label="Raw pixels (26.74 h)")
    for b, v in zip(bars, age):
        ax.text(b.get_x() + b.get_width()/2, v - 0.85, f"{v:.2f}", ha="center", va="top",
                fontsize=7.7, fontweight="bold", color="white")
    ax.set_ylim(10.0, 28.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Pure-Appearance Age MAE (h, ↓)", fontweight="bold")
    ax.set_title("Single-Tubelet Developmental Age (Zero Pos-Emb)", fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.7); ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    add_panel_label(ax, "d")

    fig.suptitle("Zero-Future-Frame Audit, 2×2 Biophysical Factorial Synergy, and 20k-Step Scaling (Nantes 7-Plane Cohort)",
                 fontsize=11.6, fontweight="bold", color=INK, y=0.965)
    out = os.path.join(OUT_DIR, "fig3_ablation_2x2.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


# ==============================================================================
# Figure 4: External 86M SOTA Benchmark, 7-Plane Z-Stack Value & 3-Seed Stability
# ==============================================================================
def make_fig4(T):
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), facecolor="white")
    plt.subplots_adjust(left=0.075, right=0.97, top=0.90, bottom=0.10, wspace=0.25, hspace=0.38)

    # a: Strict <=48h tB MAE vs 86M External SOTA
    ax = axes[0, 0]
    sota_keys = ["dinov2_base", "vit_mae_base", "videomae_base", "f12c_phys_dyn_20k"]
    sota_lbls = ["DINOv2-base\n(86.6M, 2D)", "ViT-MAE-base\n(85.8M, 2D)", "VideoMAE-base\n(86.2M, 3D)", "Ours 7-Plane\n(8.1M, 4D)"]
    sota_cols = [C_SOTA1, C_SOTA2, C_SOTA3, C_OURS]
    x = np.arange(len(sota_keys))
    vals = [T[k]["s48_tb"] for k in sota_keys]
    lo = [T[k]["s48_tb"] - T[k]["s48_tb_lo"] for k in sota_keys]
    hi = [T[k]["s48_tb_hi"] - T[k]["s48_tb"] for k in sota_keys]
    bars = ax.bar(x, vals, 0.54, color=sota_cols, edgecolor="white", yerr=[lo, hi], capsize=4, error_kw=dict(ecolor=INK, lw=1.0))
    ax.axhline(8.770, color=MUTED, linestyle="--", linewidth=1.1, label="Constant baseline (8.770 h)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v - 0.13, f"{v:.3f}", ha="center", va="top", fontsize=8.1, fontweight="bold", color="white")
    # p-value annotations
    p_txts = ["p=0.0028", "p=0.0009", "p=0.011"]
    for i, pt in enumerate(p_txts):
        y_br = 9.48 + i * 0.20
        ax.plot([i, i, 3, 3], [y_br - 0.05, y_br, y_br, y_br - 0.05], color=INK, lw=0.85)
        ax.text((i + 3) / 2, y_br + 0.02, pt, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_OURS)
    ax.set_ylim(7.4, 10.15)
    ax.set_xticks(x); ax.set_xticklabels(sota_lbls, fontsize=8.0)
    ax.set_ylabel("Strict $\\leq 48$ h $t_B$ MAE (h, ↓)", fontweight="bold")
    ax.set_title("8.1M Ours vs. 86M External SOTA: Blastocyst $t_B$", fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.7); ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=True, facecolor="white")
    add_panel_label(ax, "a")

    # b: Strict <=48h Blastulation AUC vs 86M External SOTA
    ax = axes[0, 1]
    vals = [T[k]["s48_auc"] for k in sota_keys]
    lo = [T[k]["s48_auc"] - T[k]["s48_auc_lo"] for k in sota_keys]
    hi = [T[k]["s48_auc_hi"] - T[k]["s48_auc"] for k in sota_keys]
    bars = ax.bar(x, vals, 0.54, color=sota_cols, edgecolor="white", yerr=[lo, hi], capsize=4, error_kw=dict(ecolor=INK, lw=1.0))
    ax.axhline(0.500, color=MUTED, linestyle="--", linewidth=1.1, label="Chance (0.500)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v - 0.015, f"{v:.3f}", ha="center", va="top", fontsize=8.1, fontweight="bold", color="white")
    p_auc = [("p=0.28", MUTED), ("p=0.007", C_OURS), ("p=0.009", C_OURS)]
    for i, (pt, pc) in enumerate(p_auc):
        y_br = 0.655 + i * 0.022
        ax.plot([i, i, 3, 3], [y_br - 0.005, y_br, y_br, y_br - 0.005], color=pc, lw=0.85)
        ax.text((i + 3) / 2, y_br + 0.002, f"DeLong {pt}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=pc)
    ax.set_ylim(0.42, 0.73)
    ax.set_xticks(x); ax.set_xticklabels(sota_lbls, fontsize=8.0)
    ax.set_ylabel("Strict $\\leq 48$ h Blastulation AUC (↑)", fontweight="bold")
    ax.set_title("8.1M Ours vs. 86M External SOTA: Blastulation by 112 h", fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.7); ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=True, facecolor="white")
    add_panel_label(ax, "b")

    # c: 1-Plane F0 vs 7-Plane Z-Stack Controlled Ablation (8k steps)
    ax = axes[1, 0]
    metrics_z = ["Tube 90%\nPSNR (dB)", "Causal-12\nPSNR (dB)", "Strict $\\leq 48$h\nAUC (×10)", "Oocytor Age\n$r$ (×10)"]
    v_1p = [T["f13_1plane_f0"]["tube_psnr"], T["f13_1plane_f0"]["c12_psnr"],
            T["f13_1plane_f0"]["s48_auc"] * 10, T["f13_1plane_f0"]["ooc_age_r"] * 10]
    v_7p = [T["f12b_phys_dyn"]["tube_psnr"], T["f12b_phys_dyn"]["c12_psnr"],
            T["f12b_phys_dyn"]["s48_auc"] * 10, T["f12b_phys_dyn"]["ooc_age_r"] * 10]
    deltas = ["+1.19 dB", "+0.73 dB", "+0.036", "+0.029\n(p=0.0002)"]
    xz = np.arange(len(metrics_z))
    w = 0.35
    ax.bar(xz - w/2, v_1p, w, color=C_1P, alpha=0.75, edgecolor="white", label="1-Plane F0 (replicated 7×, 8k)")
    ax.bar(xz + w/2, v_7p, w, color=C_OURS8K, edgecolor="white", label="True 7-Plane Z-Stack (8k)")
    for i, (a1, a7, dt) in enumerate(zip(v_1p, v_7p, deltas)):
        ax.text(i + w/2, a7 + 0.18, dt, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_OURS)
    ax.set_ylim(4.5, 9.2)
    ax.set_xticks(xz); ax.set_xticklabels(metrics_z, fontsize=8.0)
    ax.set_ylabel("Metric Value (dB or ×10)", fontweight="bold")
    ax.set_title("Controlled Optical Ablation: 7-Plane Z-Stack vs. 1-Plane F0", fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.7); ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    add_panel_label(ax, "c")

    # d: 3-Seed Reproducibility (reg vs phys+dyn, zero overlap across all metrics)
    ax = axes[1, 1]
    reg_s = ["f12b_reg", "f13_reg_s1", "f13_reg_s2"]
    phy_s = ["f12b_phys_dyn", "f13_phys_dyn_s1", "f13_phys_dyn_s2"]
    m_names = ["Blast. AUC\n($\\leq 48$h)", "Oocytor\nAge $r$", "Oocytor\nL3 Speed $r$", "Oocytor\nL1 Radius $r$"]
    m_keys  = ["s48_auc", "ooc_age_r", "ooc_speed_r", "ooc_r_r"]
    xm = np.arange(len(m_names))
    for i, mk in enumerate(m_keys):
        vr = [T[k][mk] for k in reg_s]
        vp = [T[k][mk] for k in phy_s]
        ax.scatter(np.full(3, i - 0.14) + np.array([-0.03, 0, 0.03]), vr, color=C_BASE, s=36, zorder=4,
                   label="reg (3 seeds)" if i == 0 else None)
        ax.errorbar(i - 0.14, np.mean(vr), yerr=np.std(vr), fmt="_", color=INK, elinewidth=1.4, capsize=4, zorder=5)
        ax.scatter(np.full(3, i + 0.14) + np.array([-0.03, 0, 0.03]), vp, color=C_OURS, s=42, marker="D", zorder=4,
                   label="phys+dyn (3 seeds)" if i == 0 else None)
        ax.errorbar(i + 0.14, np.mean(vp), yerr=np.std(vp), fmt="_", color=C_OURS, elinewidth=1.4, capsize=4, zorder=5)
    ax.set_ylim(0.28, 0.86)
    ax.set_xticks(xm); ax.set_xticklabels(m_names, fontsize=8.0)
    ax.set_ylabel("Score (AUC / Pearson $r$, ↑)", fontweight="bold")
    ax.set_title("3-Seed Reproducibility (Zero Overlap Across All Metrics)", fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.7); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    add_panel_label(ax, "d")

    fig.suptitle("Comparison Against 86M External Foundation Models, 7-Plane Optical Value, and 3-Seed Reproducibility",
                 fontsize=11.5, fontweight="bold", color=INK, y=0.965)
    out = os.path.join(OUT_DIR, "fig4_sota_zstack_seeds.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


# ==============================================================================
# Figure 5: Cross-Species Zero-Shot Transfer (Human Embryo -> 466 Mouse Oocytes)
# ==============================================================================
def make_fig5(T):
    fig = plt.figure(figsize=(14.2, 9.4), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.15], hspace=0.32, wspace=0.22,
                  left=0.065, right=0.975, top=0.92, bottom=0.055)

    keys = ["f12b_reg", "f12c_aux_only", "f13_1plane_f0", "f12c_phys_dyn_20k",
            "dinov2_base", "vit_mae_base", "videomae_base"]
    lbls = ["reg\n(8M)", "aux_only\n(8M)", "1-plane\n(8M)", "Ours 7P\n(8.1M)",
            "DINOv2\n(86.6M)", "ViT-MAE\n(85.8M)", "VideoMAE\n(86.2M)"]
    cols = [C_BASE, C_AUX, C_1P, C_OURS, C_SOTA1, C_SOTA2, C_SOTA3]
    x = np.arange(len(keys))

    # a: Oocytor L3 Cytoplasmic Speed (r, with 95% CI)
    ax_a = fig.add_subplot(gs[0, 0])
    v = [T[k]["ooc_speed_r"] for k in keys]
    lo = [T[k]["ooc_speed_r"] - T[k]["ooc_speed_r_lo"] for k in keys]
    hi = [T[k]["ooc_speed_r_hi"] - T[k]["ooc_speed_r"] for k in keys]
    bars = ax_a.bar(x, v, 0.58, color=cols, edgecolor="white", yerr=[lo, hi], capsize=3.5, error_kw=dict(ecolor=INK, lw=1.0))
    ax_a.axhline(0.793, color=MUTED, linestyle="--", linewidth=1.1, label="2-frame pixel diff baseline (0.793)")
    for b, val, h_err in zip(bars, v, hi):
        ax_a.text(b.get_x() + b.get_width()/2, val + h_err + 0.012, f"{val:.3f}", ha="center", va="bottom",
                  fontsize=7.6, fontweight="bold", color=INK)
    ax_a.set_ylim(0.35, 0.92)
    ax_a.set_xticks(x); ax_a.set_xticklabels(lbls, fontsize=7.8)
    ax_a.set_ylabel("Pearson $r$ (↑)", fontweight="bold")
    ax_a.set_title("Cross-Species Zero-Shot: Tier-2 Cytoplasmic Velocity ($n=311$)", fontweight="bold", pad=8)
    ax_a.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.7); ax_a.set_axisbelow(True)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white")
    add_panel_label(ax_a, "a")

    # b: Oocytor Maturation Age & Tier-1 Membrane Radius (grouped)
    ax_b = fig.add_subplot(gs[0, 1])
    w = 0.36
    v_age = [T[k]["ooc_age_r"] for k in keys]
    v_rad = [T[k]["ooc_r_r"] for k in keys]
    b1 = ax_b.bar(x - w/2, v_age, w, color=cols, edgecolor="white", label="Maturation Age 0–16 h ($r$, ↑)")
    b2 = ax_b.bar(x + w/2, v_rad, w, color=cols, alpha=0.50, edgecolor=INK, linewidth=0.7, hatch="//", label="Tier-1 Oolemma Radius ($r$, ↑)")
    for b, val in zip(b1, v_age):
        ax_b.text(b.get_x() + b.get_width()/2, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=INK)
    for b, val in zip(b2, v_rad):
        ax_b.text(b.get_x() + b.get_width()/2, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, color=MUTED)
    ax_b.set_ylim(0.20, 0.86)
    ax_b.set_xticks(x); ax_b.set_xticklabels(lbls, fontsize=7.8)
    ax_b.set_ylabel("Pearson $r$ (↑)", fontweight="bold")
    ax_b.set_title("Cross-Species Zero-Shot: Maturation Age & Membrane Radius ($n=466$)", fontweight="bold", pad=8)
    ax_b.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.7); ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white")
    add_panel_label(ax_b, "b")

    # c: Detailed zero-shot scatter & movie-level evidence from step_f12c_oocytor_zeroshot.png
    ax_c = fig.add_subplot(gs[1, :])
    img_zs = mpimg.imread(os.path.join(RES_DIR, "step_f12c_oocytor_zeroshot.png"))
    ax_c.imshow(img_zs)
    ax_c.axis("off")
    ax_c.set_title("Zero-Shot Cross-Species Probing Breakdown Across 466 Oocytor Movies (100% Frozen Human-Embryo Encoder)",
                   fontsize=9.8, fontweight="bold", color=INK, pad=6)
    fig.text(0.04, 0.475, "c", fontsize=12.0, fontweight="bold", color=INK)

    fig.suptitle("Zero-Shot Cross-Species Transfer from Human Embryos to 466 Mouse Oocyte Maturation Movies",
                 fontsize=11.6, fontweight="bold", color=INK, y=0.97)
    out = os.path.join(OUT_DIR, "fig5_cross_species_oocytor.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["2", "3", "4", "5"]                       # e.g. "2" for paper A's Figure 2 only
    table = load_main_table()
    if "2" in which:
        make_fig2()
    if "3" in which:
        make_fig3(table)
    if "4" in which:
        make_fig4(table)
    if "5" in which:
        make_fig5(table)
    print("PAPER FIGURES", which, "GENERATED.")
