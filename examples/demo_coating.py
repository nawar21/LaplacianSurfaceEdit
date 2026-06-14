"""
demo_coating.py
===============

Coating transfer (Section 5).

We peel the high-frequency "skin" off a flat bumpy sheet and drape it over a
smooth, strongly curved half-pipe that shares the same mesh connectivity.  The
detail is rotated from the source's local frames into the target's, so the
humps wrap over the curve and stand off its surface instead of sticking
rigidly along the old up-direction.

Writes ``images/demo_coating.png``.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lse import bumpy_sheet, coating_transfer
from lse.mesh import Mesh
from lse.viz import draw_mesh_3d, savefig

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "images")


def _half_pipe(flat_vertices: np.ndarray) -> np.ndarray:
    """Bend a flat grid's (x, y) footprint into a half-cylinder in (x, z)."""
    x, y = flat_vertices[:, 0], flat_vertices[:, 1]
    width = x.max() - x.min()
    radius = width / np.pi
    ang = (x - x.min()) / radius                       # sweep 0..pi
    return np.column_stack([radius * np.sin(ang), y,
                            radius * (1 - np.cos(ang))])


def main(out_path: str | None = None) -> str:
    nx, ny = 44, 26
    source = bumpy_sheet(nx=nx, ny=ny, n_bumps=8, bump_height=0.9,
                         bump_radius=1.3, seed=4)
    flat = bumpy_sheet(nx=nx, ny=ny, n_bumps=0, bump_height=0,
                       bump_radius=1).vertices
    target = Mesh(_half_pipe(flat), faces=source.faces.copy())

    coated = coating_transfer(source, target, smooth_iters=16, lam=0.5,
                              scale=1.3)

    fig = plt.figure(figsize=(16, 5.5))
    a1 = fig.add_subplot(131, projection="3d")
    a2 = fig.add_subplot(132, projection="3d")
    a3 = fig.add_subplot(133, projection="3d")
    draw_mesh_3d(a1, source, title="source  (flat sheet + bumps)", view=(34, -70))
    draw_mesh_3d(a2, target, title="target  (smooth half-pipe)", view=(16, -70))
    draw_mesh_3d(a3, coated, title="result  (half-pipe wears the coating)",
                 view=(16, -70))
    fig.subplots_adjust(wspace=0.02, left=0.01, right=0.99, top=0.92)
    fig.suptitle("Coating transfer: detail peeled from one surface, draped on another",
                 fontsize=13)

    out_path = out_path or os.path.join(OUT, "demo_coating.png")
    savefig(fig, out_path)
    return out_path


if __name__ == "__main__":
    print("wrote", main())
