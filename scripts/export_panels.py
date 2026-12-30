#!/usr/bin/env python
"""export_panels.py -- run a figure script and, every time it saves a paper figure (fig*.png / step_f12d_steps_scaling.png),
also export (i) the whole figure at PANEL_DPI and (ii) every axes as its own PNG at PANEL_DPI (title, axis labels and in-axes
legend included; figure-level suptitles and fig.text panel letters are NOT included -- the panels are meant for manual
re-composition), plus a panels_index.txt (panel number -> title / labels, row-major from the top-left).
Usage: python -I scripts/export_panels.py <figure_script.py> [script args...]
Env:   PANEL_DPI (450)  PANEL_OUT (paper_A/panels)
2026-12-29: the user re-composes the figures by hand (Fig. 2c was too dense).
"""
import os
import runpy
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

DPI = int(os.environ.get("PANEL_DPI", "450"))
OUT_ROOT = os.path.abspath(os.environ.get("PANEL_OUT", "paper_A/panels"))
os.makedirs(OUT_ROOT, exist_ok=True)
_orig_savefig = Figure.savefig


def _export(fig, path):
    stem = os.path.splitext(os.path.basename(path))[0]
    d = os.path.join(OUT_ROOT, stem)
    os.makedirs(d, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig.savefig(os.path.join(d, f"{stem}_full{DPI}.png"), dpi=DPI, facecolor=fig.get_facecolor())
    axes = [a for a in fig.get_axes() if a.get_visible()]
    axes.sort(key=lambda a: (round(1 - a.get_position().y0, 1), a.get_position().x0))       # row-major, top-left first
    figbox = Bbox([[0, 0], [fig.get_figwidth(), fig.get_figheight()]])
    lines = [f"# {stem}: {len(axes)} panels, row-major from the top-left, dpi {DPI}; colourbars are separate panels"]
    for i, ax in enumerate(axes, 1):
        bbox = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).expanded(1.03, 1.06)
        bbox = Bbox.intersection(bbox, figbox) or bbox
        if fig._suptitle is not None:                                          # never let the figure-level title bleed into a panel
            st = fig._suptitle.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
            if bbox.y1 > st.y0 - 0.03 and st.y0 > bbox.y0:
                bbox = Bbox([[bbox.x0, bbox.y0], [bbox.x1, st.y0 - 0.03]])
        fn = os.path.join(d, f"panel_{i:02d}.png")
        fig.savefig(fn, dpi=DPI, bbox_inches=bbox, facecolor="white")
        title = (ax.get_title(loc="left") or ax.get_title()).replace("\n", " ")
        lines.append(f"panel_{i:02d}: title='{title}' | xlabel='{ax.get_xlabel()}' | ylabel='{ax.get_ylabel()}' | legend={'yes' if ax.get_legend() else 'no'}")
    with open(os.path.join(d, "panels_index.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[panels] {stem}: {len(axes)} panels -> {d}", flush=True)


def _savefig(self, fname, *a, **k):
    r = _orig_savefig(self, fname, *a, **k)
    try:
        s = os.path.abspath(str(fname)) if isinstance(fname, (str, os.PathLike)) else None
        if s and s.lower().endswith(".png") and not s.startswith(OUT_ROOT):
            base = os.path.basename(s)
            if base.startswith(("fig", "step_f11", "step_f12d_steps")) and "_bak" not in base and "qc" not in base:
                _export(self, s)
    except Exception as e:                                       # never break the figure script
        print("[panels] export failed:", fname, repr(e), flush=True)
    return r


Figure.savefig = _savefig

if __name__ == "__main__":
    script, args = sys.argv[1], sys.argv[2:]
    sys.argv = [script] + args
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")
