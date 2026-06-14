"""
demo_3d_fold.py
===============

The 3-D headline figure.

A flat sheet carries a handful of Gaussian humps that point straight up.  We
pin the left half flat and fold the right half down by 90 degrees.  The only
interesting question is what happens to the humps on the folded flap:

    naive : their detail vectors keep pointing along world +Z.  On the now
            near-vertical flap that direction lies *in* the surface, so the
            humps are ironed flat -- the flap comes out glassy smooth.

    RSI   : each hump's detail is rotated with the flap, so the humps stand off
            the flap exactly as they stood off the original sheet.

Two camera angles are written so the effect is unmistakable:
``images/demo_3d_fold.png`` (three-quarter) and
``images/demo_3d_fold_side.png`` (near edge-on).
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lse import bumpy_sheet, deform
from lse.viz import draw_mesh_3d, savefig
from lse.transforms import rot3, rotate_about

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "images")


def _panel(sheet, naive, rsi, view, path):
    fig = plt.figure(figsize=(14, 5.5))
    a1 = fig.add_subplot(131, projection="3d")
    a2 = fig.add_subplot(132, projection="3d")
    a3 = fig.add_subplot(133, projection="3d")
    draw_mesh_3d(a1, sheet, title="original (flat, humps up)", view=view)
    draw_mesh_3d(a2, sheet.copy_with(naive),
                 title="naive (humps flattened on flap)", view=view)
    draw_mesh_3d(a3, sheet.copy_with(rsi),
                 title="RSI (humps survive the fold)", view=view)
    fig.subplots_adjust(wspace=0.02, left=0.01, right=0.99, top=0.92)
    savefig(fig, path)


def main(out_dir: str | None = None) -> list[str]:
    out_dir = out_dir or OUT
    sheet = bumpy_sheet(nx=40, ny=20, n_bumps=6, bump_height=1.3,
                        bump_radius=1.6, seed=11)
    V = sheet.vertices
    xmax = V[:, 0].max()
    hinge = xmax * 0.5

    anchors = np.where(V[:, 0] <= hinge + 1e-9)[0]   # whole left half stays flat
    handle = np.where(V[:, 0] >= xmax - 1e-9)[0]      # right edge is the handle

    pivot = np.array([hinge, 0.0, 0.0])
    target = rotate_about(V[handle], rot3("y", 95), pivot)

    naive = deform(sheet, anchors, handle, target, method="naive")
    rsi = deform(sheet, anchors, handle, target, method="rsi")

    p1 = os.path.join(out_dir, "demo_3d_fold.png")
    p2 = os.path.join(out_dir, "demo_3d_fold_side.png")
    _panel(sheet, naive, rsi, (14, -78), p1)
    _panel(sheet, naive, rsi, (6, -90), p2)
    return [p1, p2]


if __name__ == "__main__":
    for p in main():
        print("wrote", p)
