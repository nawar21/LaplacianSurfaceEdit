"""
shapes.py
=========

Procedural test geometry so the demos do not need any external mesh files.

The recurring motif in the paper's figures is *detail on a simple base*: a
smooth blobby shape carrying high-frequency bumps that editing should respect.
We reproduce that idea cheaply:

    * ``corrugated_bar``  -- a 2-D strip with a wavy, ridged profile.  Bend it
      and the question becomes "do the ridges follow the bend?".
    * ``bumpy_cylinder``  -- a 3-D tube whose surface is embossed with a
      sinusoidal bump pattern.  The 3-D analogue of the bar.
"""

from __future__ import annotations

import numpy as np

from .mesh import Mesh


def corrugated_bar(length: int = 40,
                   height: int = 4,
                   spacing: float = 1.0,
                   ridges: float = 6.0,
                   amplitude: float = 0.45) -> Mesh:
    """A horizontal 2-D bar whose top and bottom carry a ridged corrugation.

    The corrugation is the "geometric detail".  The base shape is just a
    rectangle, so anything wavy you see in the output is detail that a good
    editing method must preserve and a naive one will flatten or mis-orient.
    """
    xs = np.arange(length) * spacing
    ys = np.arange(height) * spacing
    gx, gy = np.meshgrid(xs, ys, indexing="ij")

    # Ridges modulated across the width so the bar looks embossed, not sheared.
    phase = 2 * np.pi * ridges * gx / (xs[-1] + 1e-9)
    across = np.sin(np.pi * gy / (ys[-1] + 1e-9))      # 0 at edges -> 1 mid
    gy = gy + amplitude * np.sin(phase) * (0.4 + 0.6 * across)

    verts = np.column_stack([gx.ravel(), gy.ravel()])

    def vid(ix: int, iy: int) -> int:
        return ix * height + iy

    faces = []
    for ix in range(length - 1):
        for iy in range(height - 1):
            a, b = vid(ix, iy), vid(ix + 1, iy)
            c, d = vid(ix + 1, iy + 1), vid(ix, iy + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
    return Mesh(verts, faces=np.array(faces, dtype=int))


def bumpy_cylinder(n_around: int = 36,
                   n_along: int = 60,
                   radius: float = 1.0,
                   length: float = 8.0,
                   bump_amp: float = 0.12,
                   bumps_around: int = 6,
                   bumps_along: int = 10) -> Mesh:
    """A capless tube embossed with a grid of sinusoidal bumps.

    Returns a closed-around (but open-ended) cylindrical triangle mesh.  The
    bumps ride on the radial direction so the surface looks dimpled like a
    golf-ball wrapped into a tube -- lots of normal-direction detail to test
    rotation invariance when the tube is bent.
    """
    thetas = np.linspace(0, 2 * np.pi, n_around, endpoint=False)
    zs = np.linspace(0, length, n_along)

    verts = []
    for iz, z in enumerate(zs):
        for it, th in enumerate(thetas):
            bump = bump_amp * np.sin(bumps_around * th) * np.sin(
                bumps_along * np.pi * z / length)
            r = radius + bump
            verts.append([r * np.cos(th), r * np.sin(th), z])
    verts = np.array(verts)

    def vid(iz: int, it: int) -> int:
        return iz * n_around + (it % n_around)

    faces = []
    for iz in range(n_along - 1):
        for it in range(n_around):
            a = vid(iz, it)
            b = vid(iz, it + 1)
            c = vid(iz + 1, it + 1)
            d = vid(iz + 1, it)
            faces.append([a, b, c])
            faces.append([a, c, d])
    return Mesh(verts, faces=np.array(faces, dtype=int))


def bumpy_sheet(nx: int = 34,
                ny: int = 22,
                spacing: float = 1.0,
                n_bumps: int = 5,
                bump_height: float = 1.6,
                bump_radius: float = 2.0,
                seed: int = 3) -> Mesh:
    """A flat rectangular sheet in the XY-plane carrying a few Gaussian humps.

    This is the canvas for the folding demo.  The humps point along +Z.  When
    one edge is folded up by 90 degrees, a faithful method must swing the humps
    on the folded flap so they stick *out* of the flap, while the naive method
    leaves them squashed flat into it -- a very legible failure.
    """
    rng = np.random.default_rng(seed)
    xs = np.arange(nx) * spacing
    ys = np.arange(ny) * spacing
    gx, gy = np.meshgrid(xs, ys, indexing="ij")

    z = np.zeros_like(gx)
    # scatter bump centres across the interior
    cx = rng.uniform(xs[2], xs[-3], size=n_bumps)
    cy = rng.uniform(ys[2], ys[-3], size=n_bumps)
    for bx, by in zip(cx, cy):
        z += bump_height * np.exp(-((gx - bx) ** 2 + (gy - by) ** 2)
                                  / (2 * bump_radius ** 2))

    verts = np.column_stack([gx.ravel(), gy.ravel(), z.ravel()])

    def vid(ix: int, iy: int) -> int:
        return ix * ny + iy

    faces = []
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            a, b = vid(ix, iy), vid(ix + 1, iy)
            c, d = vid(ix + 1, iy + 1), vid(ix, iy + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
    return Mesh(verts, faces=np.array(faces, dtype=int))
