"""
coating.py
==========

Coating transfer -- Section 5 of the paper.

The idea is delightfully simple once Laplacian coordinates are on the table.
The "coating" of a surface is its high-frequency skin: whatever is left after
you subtract a smoothed version of the surface from the original,

    xi_i = delta_i - delta~_i          (Eq. 13)

where ``delta`` is the Laplacian of the detailed surface ``S`` and ``delta~``
is the Laplacian of a smoothed copy ``S~``.  ``xi`` is a per-vertex vector that
encodes "the bump that lives here".

To graft that skin onto a different target surface ``U`` we cannot just add the
``xi`` vectors blindly: they were authored in the local frames of ``S~`` and
``U`` curves differently, so each bump must first be **rotated** from its
source frame into the matching target frame (Eq. 15-16).  Then we reconstruct:

    U' = L^{-1}( delta_U + R . xi )    (Eq. 16)

and ``U'`` wears ``S``'s texture, draped correctly over its own shape.

This module implements the same-connectivity case (Section 5.1), which is the
honest core of the method; the arbitrary-mesh case (5.2) layers a
cross-parameterisation on top, which we leave as a documented extension.
"""

from __future__ import annotations

import numpy as np

from .mesh import Mesh
from .editing import reconstruct_naive, Constraints


# ----------------------------------------------------------------------------
# Smoothing -- how we obtain the low-frequency band S~
# ----------------------------------------------------------------------------

def smooth(mesh: Mesh, iterations: int = 12, lam: float = 0.5) -> Mesh:
    """Plain Laplacian smoothing: ``v <- v - lam * L v`` repeated.

    Each step slides every vertex a fraction ``lam`` of the way toward its
    neighbours' centroid, melting away high-frequency wrinkles while keeping
    the gross shape.  Good enough to define the "bare" surface whose detail we
    want to peel.
    """
    V = mesh.vertices.copy()
    L = mesh.laplacian()
    for _ in range(iterations):
        V = V - lam * (L @ V)
    return mesh.copy_with(V)


# ----------------------------------------------------------------------------
# Local frames -- so detail can be rotated from source to target
# ----------------------------------------------------------------------------

def vertex_normals(mesh: Mesh) -> np.ndarray:
    """Area-weighted vertex normals, ``(n, 3)`` and unit length."""
    V, F = mesh.vertices, mesh.faces
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])  # area*2 * n
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    lens[lens == 0] = 1.0
    return vn / lens


def vertex_frames(mesh: Mesh) -> np.ndarray:
    """A right-handed local frame at every vertex, returned as ``(n, 3, 3)``.

    Columns are ``[t1, t2, n]``: the normal plus a tangent obtained by
    projecting the first outgoing edge into the tangent plane (exactly the
    recipe in Section 5.1), and a second tangent from their cross product.
    These frames are what we rotate detail vectors between.
    """
    V = mesh.vertices
    n = vertex_normals(mesh)
    frames = np.zeros((mesh.n, 3, 3))
    for i in range(mesh.n):
        ni = n[i]
        nbrs = mesh.neighbors[i]
        if not nbrs:
            frames[i] = np.eye(3)
            continue
        e = V[nbrs[0]] - V[i]
        t1 = e - np.dot(e, ni) * ni            # project edge into tangent plane
        nrm = np.linalg.norm(t1)
        if nrm < 1e-12:                         # degenerate: pick any tangent
            t1 = np.cross(ni, [1.0, 0.0, 0.0])
            if np.linalg.norm(t1) < 1e-9:
                t1 = np.cross(ni, [0.0, 1.0, 0.0])
            nrm = np.linalg.norm(t1)
        t1 = t1 / nrm
        t2 = np.cross(ni, t1)
        frames[i] = np.column_stack([t1, t2, ni])
    return frames


# ----------------------------------------------------------------------------
# The transfer itself
# ----------------------------------------------------------------------------

def extract_coating(source: Mesh, smooth_iters: int = 12,
                    lam: float = 0.5) -> tuple[np.ndarray, Mesh]:
    """Return the coating vectors ``xi`` and the smoothed source ``S~``."""
    s_smooth = smooth(source, smooth_iters, lam)
    xi = source.differential_coordinates() - s_smooth.differential_coordinates()
    return xi, s_smooth


def coating_transfer(source: Mesh,
                     target: Mesh,
                     smooth_iters: int = 12,
                     lam: float = 0.5,
                     anchor_boundary: bool = True,
                     scale: float = 1.0) -> Mesh:
    """Peel the coating off ``source`` and drape it over ``target``.

    ``source`` and ``target`` must share connectivity (Section 5.1).  We rotate
    each source detail vector from the smoothed-source frame into the target
    frame before adding it to the target's Laplacian, then reconstruct.

    ``scale`` lets you exaggerate or mute the transferred relief; ``1.0`` keeps
    it as authored.  ``anchor_boundary`` pins the target boundary so the coated
    result stays registered to the target's footprint.
    """
    if source.n != target.n:
        raise ValueError("coating_transfer (same-connectivity) needs matching "
                         "vertex counts; use a cross-parameterisation for "
                         "arbitrary meshes.")

    xi, s_smooth = extract_coating(source, smooth_iters, lam)

    Fs = vertex_frames(s_smooth)     # source frames (on the smooth band)
    Fu = vertex_frames(target)       # target frames

    # Rotate detail: xi'_i = Fu_i (Fs_i)^T xi_i  -- carry the bump into U's frame
    xi_local = np.einsum("nij,nj->ni", np.transpose(Fs, (0, 2, 1)), xi)
    xi_rot = np.einsum("nij,nj->ni", Fu, xi_local) * scale

    new_delta = target.differential_coordinates() + xi_rot

    # Anchor something so the linear system is full rank and U' stays put.
    if anchor_boundary:
        idx = _boundary_vertices(target)
        if idx.size == 0:                       # closed mesh: pin one vertex
            idx = np.array([0])
    else:
        idx = np.array([0])
    cons = Constraints(idx, target.vertices[idx], weight=1.0)

    coated = reconstruct_naive(target, new_delta, cons)
    return target.copy_with(coated)


def _boundary_vertices(mesh: Mesh) -> np.ndarray:
    """Vertices lying on the mesh boundary (edges used by a single triangle)."""
    if mesh.faces is None:
        return np.array([], dtype=int)
    from collections import Counter
    cnt: Counter = Counter()
    for tri in mesh.faces:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            cnt[(min(a, b), max(a, b))] += 1
    bset: set[int] = set()
    for (a, b), c in cnt.items():
        if c == 1:
            bset.add(a)
            bset.add(b)
    return np.array(sorted(bset), dtype=int)
