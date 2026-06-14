"""
test_basic.py
=============

Sanity and correctness checks for the core machinery.  Runnable either with

    pytest

or directly with

    python tests/test_basic.py

The interesting one is ``test_rsi_recovers_rotation_2d``: in 2-D the similarity
class is represented *exactly* by the linear transform, so a rigid rotation of
the bar is a zero-energy solution and the RSI solve should reproduce it almost
perfectly -- while the naive solve, which cannot rotate detail, should not.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lse import (
    corrugated_bar, bumpy_sheet, grid_strip, Mesh,
    Constraints, reconstruct_naive, reconstruct_rsi, deform,
    extract_coating, coating_transfer,
)
from lse.transforms import rot2, rotate_about


def test_laplacian_rows_sum_to_zero():
    """Uniform Laplacian rows are 1 on the diagonal and -1/deg elsewhere,
    so every row sums to zero."""
    m = grid_strip(6, 4)
    L = m.laplacian().toarray()
    assert np.allclose(L.sum(axis=1), 0.0, atol=1e-12)


def test_reconstruction_identity():
    """With every vertex anchored, both solvers return the original mesh."""
    m = corrugated_bar(length=16, height=3, ridges=3, amplitude=0.4)
    delta = m.differential_coordinates()
    cons = Constraints(np.arange(m.n), m.vertices, weight=1.0)
    for fn in (reconstruct_naive, reconstruct_rsi):
        V = fn(m, delta, cons)
        assert np.abs(V - m.vertices).max() < 1e-8, fn.__name__


def test_naive_is_translation_invariant():
    """Dragging the handle by a constant offset that equals translating the
    whole bar is a zero-energy move for the naive solver, so detail is kept."""
    m = corrugated_bar(length=24, height=3, ridges=4, amplitude=0.4)
    V = m.vertices
    xmin, xmax = V[:, 0].min(), V[:, 0].max()
    anchors = np.where(V[:, 0] <= xmin + 1e-9)[0]
    handle = np.where(V[:, 0] >= xmax - 1e-9)[0]
    shift = np.array([0.0, 2.0])
    # anchor the LEFT at +shift too, so the consistent solution is "translate all"
    idx = np.concatenate([anchors, handle])
    pos = np.vstack([V[anchors] + shift, V[handle] + shift])
    cons = Constraints(idx, pos, weight=1e3)
    out = reconstruct_naive(m, m.differential_coordinates(), cons)
    assert np.abs(out - (V + shift)).max() < 1e-6


def test_rsi_recovers_rotation_2d():
    """A rigid rotation is recovered (near-)exactly by RSI in 2-D, and much
    better than by the naive solver."""
    m = corrugated_bar(length=30, height=3, ridges=5, amplitude=0.45)
    V = m.vertices
    pivot = V.mean(axis=0)
    R = rot2(25.0)
    rotated = rotate_about(V, R, pivot)

    xmin, xmax = V[:, 0].min(), V[:, 0].max()
    left = np.where(V[:, 0] <= xmin + 1e-9)[0]
    right = np.where(V[:, 0] >= xmax - 1e-9)[0]
    idx = np.concatenate([left, right])
    pos = rotated[idx]                      # constrain both ends to rotated pose
    cons = Constraints(idx, pos, weight=1e3)

    delta = m.differential_coordinates()
    rsi = reconstruct_rsi(m, delta, cons)
    naive = reconstruct_naive(m, delta, cons)

    rsi_err = np.abs(rsi - rotated).max()
    naive_err = np.abs(naive - rotated).max()
    assert rsi_err < 1e-3, f"RSI should track the rotation, got {rsi_err}"
    assert naive_err > 5 * rsi_err, "naive should be clearly worse under rotation"


def test_deform_front_door_runs_3d():
    """The convenience wrapper works end-to-end on a 3-D mesh."""
    sheet = bumpy_sheet(nx=12, ny=8, n_bumps=3, bump_height=0.8)
    V = sheet.vertices
    xmax = V[:, 0].max()
    anchors = np.where(V[:, 0] <= xmax * 0.5)[0]
    handle = np.where(V[:, 0] >= xmax - 1e-9)[0]
    target = V[handle] + np.array([0.0, 0.0, 2.0])
    out = deform(sheet, anchors, handle, target, method="rsi")
    assert out.shape == V.shape
    assert np.isfinite(out).all()


def test_coating_roundtrip():
    """smoothed Laplacian + extracted coating == original Laplacian, so
    reconstructing it returns the source (Eq. 14)."""
    src = bumpy_sheet(nx=16, ny=10, n_bumps=4, bump_height=0.7, seed=1)
    xi, s_smooth = extract_coating(src, smooth_iters=10)
    recombined = s_smooth.differential_coordinates() + xi
    assert np.allclose(recombined, src.differential_coordinates(), atol=1e-10)


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
