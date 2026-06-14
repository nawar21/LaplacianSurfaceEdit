"""
Laplacian Surface Editing
==========================

A readable, from-scratch implementation of

    Sorkine, Cohen-Or, Lipman, Alexa, Rossl & Seidel,
    "Laplacian Surface Editing", SGP 2004.

The package is small on purpose.  Three ideas, three places to look:

    mesh.py      differential (Laplacian) coordinates -- the representation
    editing.py   detail-preserving deformation -- the rotation/scale-invariant solve
    coating.py   transferring surface detail from one shape to another

`shapes.py` makes throwaway test geometry and `viz.py` draws it.  The
`examples/` folder turns all of this into the figures in `images/`.
"""

from .mesh import Mesh, grid_strip
from .shapes import corrugated_bar, bumpy_cylinder, bumpy_sheet
from .editing import (
    Constraints,
    reconstruct_naive,
    reconstruct_rsi,
    deform,
)
from .coating import (
    smooth,
    vertex_normals,
    vertex_frames,
    extract_coating,
    coating_transfer,
)

__all__ = [
    "Mesh", "grid_strip",
    "corrugated_bar", "bumpy_cylinder", "bumpy_sheet",
    "Constraints", "reconstruct_naive", "reconstruct_rsi", "deform",
    "smooth", "vertex_normals", "vertex_frames",
    "extract_coating", "coating_transfer",
]

__version__ = "0.1.0"
