"""
demo_cylinder.py
================

A bonus 3-D edit on a closed-around tube to show the method copes with more
than open sheets.  We grab the top rim of a dimpled cylinder and both bend and
twist it.  The RSI reconstruction keeps the surface dimples intact while the
tube curls; the naive one lets them smear in the high-curvature elbow.

Writes ``images/demo_cylinder.png``.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lse import bumpy_cylinder, deform
from lse.viz import draw_mesh_3d, savefig
from lse.transforms import rot3, rotate_about

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "images")


def main(out_path: str | None = None) -> str:
    cyl = bumpy_cylinder(n_around=30, n_along=44, radius=1.0, length=7.0,
                         bump_amp=0.22, bumps_around=5, bumps_along=5)
    V = cyl.vertices
    zmin, zmax = V[:, 2].min(), V[:, 2].max()
    anchors = np.where(V[:, 2] <= zmin + 0.7)[0]
    handle = np.where(V[:, 2] >= zmax - 0.7)[0]

    pivot = np.array([0.0, 0.0, zmax - 0.7])
    # bend about x by 100 deg, then twist about z by 40 deg
    R = rot3("z", 40) @ rot3("x", 100)
    target = rotate_about(V[handle], R, pivot)

    naive = deform(cyl, anchors, handle, target, method="naive")
    rsi = deform(cyl, anchors, handle, target, method="rsi")

    vw = (12, 8)
    fig = plt.figure(figsize=(13, 7))
    a1 = fig.add_subplot(131, projection="3d")
    a2 = fig.add_subplot(132, projection="3d")
    a3 = fig.add_subplot(133, projection="3d")
    draw_mesh_3d(a1, cyl, title="original", view=vw)
    draw_mesh_3d(a2, cyl.copy_with(naive), title="naive", view=vw)
    draw_mesh_3d(a3, cyl.copy_with(rsi), title="RSI", view=vw)
    fig.subplots_adjust(wspace=0.02, left=0.01, right=0.99, top=0.93)
    fig.suptitle("Bend + twist of a dimpled tube", fontsize=13)

    out_path = out_path or os.path.join(OUT, "demo_cylinder.png")
    savefig(fig, out_path)
    return out_path


if __name__ == "__main__":
    print("wrote", main())
