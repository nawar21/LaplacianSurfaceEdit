"""
transforms.py
=============

Tiny rotation helpers.  Nothing here is specific to the paper; it just keeps
the demo scripts from drowning in ``np.cos``/``np.sin`` boilerplate when they
move a handle around.
"""

from __future__ import annotations

import numpy as np


def rot2(angle_deg: float) -> np.ndarray:
    """2x2 rotation matrix for ``angle_deg`` degrees."""
    t = np.deg2rad(angle_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def rot3(axis: str, angle_deg: float) -> np.ndarray:
    """3x3 rotation about the ``'x'``, ``'y'`` or ``'z'`` axis."""
    t = np.deg2rad(angle_deg)
    c, s = np.cos(t), np.sin(t)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    raise ValueError("axis must be 'x', 'y' or 'z'")


def rotate_about(points: np.ndarray, R: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """Rotate ``points`` by ``R`` about ``pivot`` (works in 2-D or 3-D)."""
    pivot = np.asarray(pivot, float)
    return (points - pivot) @ R.T + pivot
