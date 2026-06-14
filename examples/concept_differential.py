"""
concept_differential.py
=======================

A teaching figure -- not an edit, just a picture of the *idea*.

For a small wavy 2-D curve we draw, at every vertex, the Laplacian coordinate
``delta_i = v_i - average(neighbours)`` as a little red arrow.  The arrow points
from where the neighbours "expect" the vertex to be (the dashed centroid) to
where it actually sits.  Its length is how much the curve bulges there and its
direction is essentially the local normal.  *That* arrow is the geometric
detail the whole paper is built on preserving.

Writes ``images/concept_differential.png``.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lse.mesh import Mesh
from lse.viz import savefig

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "images")


def main(out_path: str | None = None) -> str:
    # A single open chain of vertices forming a wavy curve.
    n = 22
    t = np.linspace(0, 1, n)
    x = t * 10
    y = 1.4 * np.sin(2 * np.pi * 1.5 * t) + 0.35 * np.sin(2 * np.pi * 5 * t)
    V = np.column_stack([x, y])
    edges = np.array([[i, i + 1] for i in range(n - 1)])
    mesh = Mesh(V, edges=edges)

    delta = mesh.differential_coordinates()
    # centroid of neighbours = v - delta
    centroids = V - delta

    fig, ax = plt.subplots(figsize=(12, 4))
    # the curve
    ax.plot(V[:, 0], V[:, 1], "-", color="#5b7aa8", lw=2, zorder=2)
    ax.scatter(V[:, 0], V[:, 1], s=26, color="#2f3b4e", zorder=4)
    # neighbour centroids (where the curve "expects" each vertex)
    ax.scatter(centroids[1:-1, 0], centroids[1:-1, 1], s=14,
               facecolors="none", edgecolors="#888", zorder=3)
    # the delta arrows
    for i in range(1, n - 1):
        ax.annotate("", xy=(V[i, 0], V[i, 1]),
                    xytext=(centroids[i, 0], centroids[i, 1]),
                    arrowprops=dict(arrowstyle="->", color="#c0504d", lw=1.6))
    ax.text(0.015, 0.96,
            r"$\delta_i = v_i - \frac{1}{d_i}\sum_{j\in N_i} v_j$",
            transform=ax.transAxes, fontsize=15, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.9))
    ax.text(0.015, 0.70,
            "red arrows = Laplacian coordinates (the local detail)\n"
            "hollow dots = centroid of each vertex's neighbours",
            transform=ax.transAxes, fontsize=10, va="top", color="#444",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.9))
    ax.set_aspect("equal")
    ax.margins(y=0.18)
    ax.axis("off")
    ax.set_title("What a Laplacian coordinate is", fontsize=13)

    out_path = out_path or os.path.join(OUT, "concept_differential.png")
    savefig(fig, out_path)
    return out_path


if __name__ == "__main__":
    print("wrote", main())
