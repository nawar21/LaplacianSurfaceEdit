"""
demo_2d_bend.py
===============

The cleanest way to *see* what the paper is about.

We take a flat bar whose surface carries a ridged corrugation -- that
corrugation is the "geometric detail" -- and bend it by grabbing the right end
(the handle) and rotating it.  Two reconstructions run side by side:

    naive : Laplacian coordinates are treated as fixed world-space arrows, so
            they cannot rotate.  Where the bar bends hardest the ridges melt
            into a smooth membrane.  Detail is lost.

    RSI   : the rotation/scale-invariant solve of Sorkine et al.  Each vertex's
            detail is implicitly rotated to follow the local bend, so the
            ridges ride around the curve intact.

Running this writes ``images/demo_2d_bend.png``.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lse import corrugated_bar, deform
from lse.viz import draw_mesh_2d, savefig
from lse.transforms import rot2, rotate_about

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "images")


def main(out_path: str | None = None) -> str:
    bar = corrugated_bar(length=46, height=3, ridges=8, amplitude=0.5)
    V = bar.vertices
    xmin, xmax = V[:, 0].min(), V[:, 0].max()

    # Pin the left-most column; grab the right-most column as the handle.
    anchors = np.where(V[:, 0] <= xmin + 1.0 + 1e-9)[0]
    handle = np.where(V[:, 0] >= xmax - 1.0 - 1e-9)[0]

    # Bend: rotate the handle 120 degrees about a pivot just left of it.
    pivot = np.array([V[handle, 0].min(), V[:, 1].mean()])
    target = rotate_about(V[handle], rot2(120), pivot)

    naive = deform(bar, anchors, handle, target, method="naive")
    rsi = deform(bar, anchors, handle, target, method="rsi")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    draw_mesh_2d(axes[0], bar, anchors=anchors, handle=handle,
                 title="(a) original — a wavy bar")
    draw_mesh_2d(axes[1], bar.copy_with(naive),
                 title="(b) naive — ridges flatten at the bend")
    draw_mesh_2d(axes[2], bar.copy_with(rsi),
                 title="(c) RSI — ridges follow the bend")
    fig.suptitle("Bending a textured bar: naive vs. rotation/scale-invariant",
                 fontsize=13)

    out_path = out_path or os.path.join(OUT, "demo_2d_bend.png")
    savefig(fig, out_path)
    return out_path


if __name__ == "__main__":
    print("wrote", main())
