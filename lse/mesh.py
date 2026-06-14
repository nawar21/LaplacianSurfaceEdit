"""
mesh.py
=======

A small, dependency-light triangle-mesh container plus the two building
blocks every operation in the Sorkine et al. paper leans on:

    * the combinatorial Laplacian  L = I - D^{-1} A   (uniform weights), and
    * the differential / Laplacian coordinates        delta = L @ V.

The mesh is deliberately dimension-agnostic.  A "mesh" here is just a set of
vertices in R^2 or R^3 together with a list of edges (we derive edges from
faces when faces are given).  That is all the Laplacian machinery actually
needs, and keeping it general lets the very same code drive the flat 2-D toy
in Figure 2 of the paper and the bumpy 3-D bar.

Nothing here is performance-tuned for million-vertex meshes; it is written to
be *read*.  Where the paper writes a matrix, we build that matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import scipy.sparse as sp


@dataclass
class Mesh:
    """A triangle (or edge) mesh living in ``dim`` dimensions.

    Parameters
    ----------
    vertices:
        ``(n, dim)`` float array of vertex positions.
    faces:
        Optional ``(m, 3)`` int array of triangles.  If given, the edge set is
        derived from the faces.  If omitted you must pass ``edges`` directly
        (handy for 1-D-ish strips and hand-built 2-D graphs).
    edges:
        Optional ``(k, 2)`` int array of undirected edges.  Ignored if
        ``faces`` is supplied.
    """

    vertices: np.ndarray
    faces: np.ndarray | None = None
    edges: np.ndarray | None = None

    # Filled in __post_init__:
    neighbors: list[list[int]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=float)
        if self.vertices.ndim != 2:
            raise ValueError("vertices must be an (n, dim) array")

        if self.faces is not None:
            self.faces = np.asarray(self.faces, dtype=int)
            self.edges = self._edges_from_faces(self.faces)
        elif self.edges is not None:
            self.edges = np.asarray(self.edges, dtype=int)
        else:
            raise ValueError("provide either `faces` or `edges`")

        self.neighbors = self._build_adjacency()

    # -- basic dimensions ---------------------------------------------------

    @property
    def n(self) -> int:
        """Number of vertices."""
        return self.vertices.shape[0]

    @property
    def dim(self) -> int:
        """Spatial dimension (2 or 3)."""
        return self.vertices.shape[1]

    # -- topology helpers ---------------------------------------------------

    @staticmethod
    def _edges_from_faces(faces: np.ndarray) -> np.ndarray:
        e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        e = np.sort(e, axis=1)
        e = np.unique(e, axis=0)
        return e

    def _build_adjacency(self) -> list[list[int]]:
        nbr: list[set[int]] = [set() for _ in range(self.n)]
        for a, b in self.edges:
            nbr[a].add(int(b))
            nbr[b].add(int(a))
        return [sorted(s) for s in nbr]

    def ring(self, i: int) -> list[int]:
        """The 1-ring of vertex ``i`` *including* ``i`` itself.

        This is the index set ``{i} u N_i`` the paper uses when it fits a local
        transform (Eq. 6 / Eq. 10).
        """
        return [i] + self.neighbors[i]

    # -- the Laplacian ------------------------------------------------------

    def laplacian(self) -> sp.csr_matrix:
        """Uniform combinatorial Laplacian ``L = I - D^{-1} A``.

        Row ``i`` has ``+1`` on the diagonal and ``-1/deg(i)`` on every
        neighbour, exactly matching Eq. 2 of the paper.  Returned as a sparse
        ``(n, n)`` matrix that acts on a single coordinate column at a time.
        """
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for i in range(self.n):
            nbrs = self.neighbors[i]
            deg = len(nbrs)
            rows.append(i)
            cols.append(i)
            vals.append(1.0)
            if deg == 0:
                continue
            w = -1.0 / deg
            for j in nbrs:
                rows.append(i)
                cols.append(j)
                vals.append(w)
        return sp.csr_matrix((vals, (rows, cols)), shape=(self.n, self.n))

    def differential_coordinates(self) -> np.ndarray:
        """Laplacian coordinates ``delta = L V`` as an ``(n, dim)`` array.

        Each row ``delta_i = v_i - mean(neighbours of i)`` is the little arrow
        that points from the local average to the vertex.  Its *length* is how
        much the surface bulges there and its *direction* is roughly the
        surface normal -- which is precisely the geometric detail we want to
        carry around and preserve.
        """
        L = self.laplacian()
        return L @ self.vertices

    # -- convenience --------------------------------------------------------

    def copy_with(self, vertices: np.ndarray) -> "Mesh":
        """Return a new mesh with the same connectivity but new positions."""
        return Mesh(np.asarray(vertices, dtype=float),
                    faces=None if self.faces is None else self.faces.copy(),
                    edges=None if self.faces is not None else self.edges.copy())


def grid_strip(length: int, height: int, spacing: float = 1.0) -> Mesh:
    """A rectangular ``length x height`` lattice triangulated into a 2-D mesh.

    Used as the canvas for the 2-D editing demo.  Vertices are laid out on a
    regular grid; each little square is split into two triangles.
    """
    xs = np.arange(length) * spacing
    ys = np.arange(height) * spacing
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.column_stack([gx.ravel(), gy.ravel()])

    def vid(ix: int, iy: int) -> int:
        return ix * height + iy

    faces = []
    for ix in range(length - 1):
        for iy in range(height - 1):
            a = vid(ix, iy)
            b = vid(ix + 1, iy)
            c = vid(ix + 1, iy + 1)
            d = vid(ix, iy + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
    return Mesh(verts, faces=np.array(faces, dtype=int))
