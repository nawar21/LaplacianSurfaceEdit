"""
viz.py
======

Thin matplotlib helpers so the demos stay about the geometry, not about
plotting boilerplate.  Two public entry points:

    * ``draw_mesh_2d``  -- fill + wireframe of a 2-D triangle mesh, with
      optional highlighting of anchor / handle vertices.
    * ``draw_mesh_3d``  -- a shaded 3-D triangle mesh via Poly3DCollection,
      lit with a cheap Lambert term so the bumps read as bumps.

Both are intentionally plain; the colour palette is muted on purpose so the
detail (not the colour) is what catches the eye.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .mesh import Mesh

# A calm, slightly desaturated palette.
_BASE = "#5b7aa8"
_EDGE = "#2f3b4e"
_ANCHOR = "#c0504d"
_HANDLE = "#e8a33d"


def draw_mesh_2d(ax, mesh: Mesh, *,
                 anchors: np.ndarray | None = None,
                 handle: np.ndarray | None = None,
                 face_color: str = _BASE,
                 edge_color: str = _EDGE,
                 alpha: float = 0.85,
                 title: str | None = None) -> None:
    """Render a 2-D triangle mesh into ``ax``."""
    V = mesh.vertices
    if mesh.faces is not None:
        tris = V[mesh.faces]
        from matplotlib.collections import PolyCollection
        pc = PolyCollection(tris, facecolors=face_color, edgecolors="none",
                            alpha=alpha)
        ax.add_collection(pc)

    # wireframe from edges
    segs = V[mesh.edges]
    lc = LineCollection(segs, colors=edge_color, linewidths=0.5, alpha=0.6)
    ax.add_collection(lc)

    if anchors is not None and len(anchors):
        ax.scatter(V[anchors, 0], V[anchors, 1], s=14, c=_ANCHOR, zorder=5,
                   label="anchors")
    if handle is not None and len(handle):
        ax.scatter(V[handle, 0], V[handle, 1], s=14, c=_HANDLE, zorder=5,
                   label="handle")

    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11)


def _face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    a = V[F[:, 1]] - V[F[:, 0]]
    b = V[F[:, 2]] - V[F[:, 0]]
    n = np.cross(a, b)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return n / norm


def draw_mesh_3d(ax, mesh: Mesh, *,
                 base_color=(0.42, 0.56, 0.78),
                 light_dir=(0.4, 0.5, 0.85),
                 fill_dir=(-0.5, -0.3, 0.2),
                 title: str | None = None,
                 view=(20, -65)) -> None:
    """Render a 3-D triangle mesh with a cheap two-light Lambert shading."""
    V, F = mesh.vertices, mesh.faces
    tris = V[F]
    nrm = _face_normals(V, F)

    def lit(direction, strength):
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        return np.clip(nrm @ d, 0, 1) * strength

    key = lit(light_dir, 0.75)
    fill = lit(fill_dir, 0.25)
    shade = np.clip(0.32 + key + fill, 0, 1)            # ambient floor + lights
    base = np.asarray(base_color)
    colors = np.clip(shade[:, None] * base[None, :], 0, 1)
    colors = np.column_stack([colors, np.ones(len(colors))])

    coll = Poly3DCollection(tris, facecolors=colors, edgecolors=(0, 0, 0, 0.06),
                            linewidths=0.15)
    ax.add_collection3d(coll)

    mins, maxs = V.min(axis=0), V.max(axis=0)
    center = (mins + maxs) / 2
    span = (maxs - mins).max() / 2 * 1.02
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    try:
        ax.set_box_aspect((1, 1, 1))  # undistorted; equal unit lengths
    except Exception:
        pass
    ax.view_init(elev=view[0], azim=view[1])
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=11)


def savefig(fig, path: str, dpi: int = 140) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
