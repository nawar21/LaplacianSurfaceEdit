"""
editing.py
==========

Reconstructing a mesh from Laplacian coordinates, two ways.

Both reconstructions answer the same question -- *"given a target set of
differential coordinates and a handful of pinned vertices, where should every
vertex go?"* -- by minimising an energy and solving the resulting sparse
least-squares system.  They differ in one crucial respect:

``reconstruct_naive``
    Treats the stored Laplacian coordinates as fixed little arrows.  Because
    those arrows live in world space, rotating the handle does *not* rotate
    them, and the surface detail ends up pointing the wrong way.  This is the
    straw man the paper sets up in Section 3 (the membrane / non-invariant
    behaviour).

``reconstruct_rsi``
    The actual contribution of Sorkine et al.  For every vertex it solves for
    an implicit similarity transform ``T_i`` (rotation + isotropic scale +
    translation) that best explains how that vertex's neighbourhood moved, and
    applies ``T_i`` to the stored Laplacian coordinate *inside the same linear
    system*.  Because the transform's coefficients are themselves a linear
    function of the unknown vertex positions (Eq. 12), the whole thing stays a
    single quadratic energy -> one sparse solve.  The detail now rotates and
    scales along with the shape.

The energy in both cases is

    E(V') = sum_i || (stuff)_i - L(v'_i) ||^2  +  w^2 sum_{c in C} || v'_c - u_c ||^2

where ``C`` are the constrained vertices (anchors that stay put + handle
vertices the user drags) and ``w`` is how hard we insist on those constraints.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .mesh import Mesh


@dataclass
class Constraints:
    """Positional constraints fed to a reconstruction.

    ``indices`` are vertex ids; ``positions`` are where we want them to land
    (``(len(indices), dim)``).  In the paper's language these are the red
    anchors and the yellow handle lumped together -- the solver does not care
    which is which, only that they should sit at given spots.
    """

    indices: np.ndarray
    positions: np.ndarray
    weight: float = 1.0

    def __post_init__(self) -> None:
        self.indices = np.asarray(self.indices, dtype=int)
        self.positions = np.asarray(self.positions, dtype=float)
        if self.positions.shape[0] != self.indices.shape[0]:
            raise ValueError("indices and positions length mismatch")


# ----------------------------------------------------------------------------
# Naive reconstruction (translation-invariant only)
# ----------------------------------------------------------------------------

def reconstruct_naive(mesh: Mesh,
                      delta: np.ndarray,
                      constraints: Constraints) -> np.ndarray:
    """Solve ``min ||L V' - delta||^2 + w^2 ||C V' - U||^2`` per coordinate.

    Each spatial coordinate is independent here, so we build one sparse matrix
    and reuse its factorisation across the columns.  Fast, simple, and exactly
    the thing that mangles rotated detail.
    """
    L = mesh.laplacian()
    n, dim = mesh.n, mesh.dim
    w = constraints.weight

    # Constraint selector C: one row per constrained vertex.
    c_rows = np.arange(constraints.indices.size)
    C = sp.csr_matrix(
        (np.full(constraints.indices.size, w),
         (c_rows, constraints.indices)),
        shape=(constraints.indices.size, n),
    )

    A = sp.vstack([L, C]).tocsr()
    # Normal equations: (A^T A) X = A^T b.  A^T A is SPD and small-bandwidth.
    AtA = (A.T @ A).tocsc()
    solve = spla.factorized(AtA)

    out = np.zeros((n, dim))
    for d in range(dim):
        b = np.concatenate([delta[:, d], w * constraints.positions[:, d]])
        out[:, d] = solve(A.T @ b)
    return out


# ----------------------------------------------------------------------------
# Rotation- and scale-invariant reconstruction (the paper's method)
# ----------------------------------------------------------------------------

def _local_fit_matrix(ring_positions: np.ndarray, dim: int) -> np.ndarray:
    """Build ``A_i`` from the *original* positions of a vertex's 1-ring.

    The rows encode the linearised similarity transform acting on each ring
    vertex (Eq. 10 in 3-D; the 2-D analogue is in footnote 2).  ``A_i`` has
    ``dim`` rows per ring vertex and ``n_params`` columns, where ``n_params``
    is 4 in 2-D ``(a, b, tx, ty)`` and 7 in 3-D ``(s, h1, h2, h3, tx,ty,tz)``.
    """
    k = ring_positions.shape[0]
    if dim == 2:
        A = np.zeros((2 * k, 4))
        for m, (x, y) in enumerate(ring_positions):
            # [ a   b  tx ty ]
            A[2 * m] = [x, -y, 1.0, 0.0]   # -> x'
            A[2 * m + 1] = [y, x, 0.0, 1.0]   # -> y'
        return A
    elif dim == 3:
        A = np.zeros((3 * k, 7))
        for m, (x, y, z) in enumerate(ring_positions):
            #        s    h1   h2   h3  tx ty tz
            A[3 * m] = [x, 0.0, z, -y, 1.0, 0.0, 0.0]   # -> x'
            A[3 * m + 1] = [y, -z, 0.0, x, 0.0, 1.0, 0.0]   # -> y'
            A[3 * m + 2] = [z, y, -x, 0.0, 0.0, 0.0, 1.0]   # -> z'
        return A
    raise ValueError("dim must be 2 or 3")


def _delta_transform_coeffs(delta_i: np.ndarray,
                            pinv: np.ndarray,
                            dim: int) -> np.ndarray:
    """Coefficients expressing ``T_i delta_i`` as a linear map of ``b_i``.

    ``pinv`` is the pseudo-inverse ``(A_i^T A_i)^{-1} A_i^T`` so that the
    transform parameters are ``params = pinv @ b_i``.  We only need the linear
    (rotation+scale) part of ``T_i`` because ``delta_i`` is a difference vector
    and translation cancels.  Returns a ``(dim, len(b_i))`` array whose rows
    give the x / y / z component of ``T_i delta_i`` in terms of ``b_i``.
    """
    if dim == 2:
        a_row, b_row = pinv[0], pinv[1]
        dx, dy = delta_i
        cx = dx * a_row - dy * b_row          # (T delta)_x
        cy = dx * b_row + dy * a_row          # (T delta)_y
        return np.vstack([cx, cy])
    else:
        s_row, h1, h2, h3 = pinv[0], pinv[1], pinv[2], pinv[3]
        dx, dy, dz = delta_i
        cx = dx * s_row - dy * h3 + dz * h2   # (T delta)_x
        cy = dx * h3 + dy * s_row - dz * h1   # (T delta)_y
        cz = -dx * h2 + dy * h1 + dz * s_row  # (T delta)_z
        return np.vstack([cx, cy, cz])


def reconstruct_rsi(mesh: Mesh,
                    delta: np.ndarray,
                    constraints: Constraints) -> np.ndarray:
    """The rotation/scale-invariant reconstruction of Sorkine et al.

    Builds one big ``(dim*n + dim*|C|)`` x ``(dim*n)`` sparse system in which
    every vertex's Laplacian row already contains the implicit transform of
    its detail vector, then solves it in the least-squares sense.

    Unlike the naive version the coordinates are *coupled* (a rotation mixes
    x, y, z), so this is a single solve over all coordinates at once.
    """
    dim = mesh.dim
    n = mesh.n
    V = mesh.vertices

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    row = 0

    def add(r: int, c: int, v: float) -> None:
        rows.append(r)
        cols.append(c)
        vals.append(v)

    # --- Laplacian rows with the implicit per-vertex transform -------------
    for i in range(n):
        ring = mesh.ring(i)                       # [i] + neighbours
        ring_pos = V[ring]
        A_i = _local_fit_matrix(ring_pos, dim)
        # Moore-Penrose pseudo-inverse; ring is tiny so this is cheap.
        pinv = np.linalg.pinv(A_i)
        coeffs = _delta_transform_coeffs(delta[i], pinv, dim)  # (dim, dim*k)

        deg = len(mesh.neighbors[i])
        for d in range(dim):
            r = row + d
            # L(v'_i) part:  +1 on vertex i, -1/deg on each neighbour.
            add(r, dim * i + d, 1.0)
            for j in mesh.neighbors[i]:
                add(r, dim * j + d, -1.0 / deg)
            # minus T_i delta_i part, spread over the ring's unknowns.
            crow = coeffs[d]
            for m, k in enumerate(ring):
                for dd in range(dim):
                    val = crow[dim * m + dd]
                    if val != 0.0:
                        add(r, dim * k + dd, -val)
        row += dim

    n_lap_rows = row

    # --- positional constraint rows ---------------------------------------
    w = constraints.weight
    for idx, vid in enumerate(constraints.indices):
        for d in range(dim):
            add(row + d, dim * int(vid) + d, w)
        row += dim

    M = sp.csr_matrix((vals, (rows, cols)), shape=(row, dim * n))

    # RHS: zeros for the Laplacian rows, weighted targets for the constraints.
    rhs = np.zeros(row)
    for idx in range(constraints.indices.size):
        base = n_lap_rows + dim * idx
        rhs[base:base + dim] = w * constraints.positions[idx]

    MtM = (M.T @ M).tocsc()
    x = spla.spsolve(MtM, M.T @ rhs)
    return x.reshape(n, dim)


# ----------------------------------------------------------------------------
# A friendly front door
# ----------------------------------------------------------------------------

def deform(mesh: Mesh,
           anchors: np.ndarray,
           handle: np.ndarray,
           handle_target: np.ndarray,
           method: str = "rsi",
           weight: float = 1.0) -> np.ndarray:
    """Convenience wrapper: pin ``anchors`` in place, drag ``handle`` to
    ``handle_target``, and reconstruct.

    Parameters
    ----------
    anchors:
        Vertex ids that should not move (their current positions are reused).
    handle:
        Vertex ids the user grabs.
    handle_target:
        ``(len(handle), dim)`` new positions for the handle vertices.
    method:
        ``"rsi"`` (detail-preserving) or ``"naive"`` (the comparison baseline).
    """
    delta = mesh.differential_coordinates()
    idx = np.concatenate([anchors, handle]).astype(int)
    pos = np.vstack([mesh.vertices[anchors], handle_target])
    cons = Constraints(idx, pos, weight=weight)
    if method == "naive":
        return reconstruct_naive(mesh, delta, cons)
    if method == "rsi":
        return reconstruct_rsi(mesh, delta, cons)
    raise ValueError(f"unknown method {method!r}")
