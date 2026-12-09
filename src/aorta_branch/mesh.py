"""Triangle surfaces around voxel sets, in physical mm, packed small for web pages.

Used by the dashboard's scene (:mod:`aorta_branch.scene`) and the local branch pages
(:mod:`aorta_branch.viewer`). Surfaces come from scikit-image's marching cubes; points follow
SimpleITK's physical convention through :meth:`DetectInput.to_mm`.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Any

import numpy as np
from skimage.measure import marching_cubes

from aorta_branch.detect import DetectInput

#: Surfaces are made coarser as shapes grow past this many voxels, so that a page stays small
#: enough to open: the marching-cubes step grows with the cube root.
COARSE_VOXELS = 20_000


def surface(
    data: DetectInput,
    voxels: np.ndarray,
    min_step: int = 1,
    *,
    step: int | None = None,
    normals: bool = False,
) -> dict:
    """Triangle surface (mm) around a set of ``[z, y, x]`` voxels, packed for the page.

    Points (x, y, z in mm, float32) and triangles (three point numbers, uint32) are stored as
    base64 text, which is several times smaller than lists of numbers; :func:`unpack` reads
    them back. ``lo`` and ``hi`` are the corners of the box around the points.

    ``step`` fixes marching cubes' step size (by default it grows with the number of voxels,
    never below ``min_step``). With ``normals``, unit surface normals in mm space (float32,
    base64) are added as ``"n"``, for renderers that shade by them.
    """
    voxels = np.asarray(voxels).reshape(-1, 3)
    if len(voxels) == 0:
        packed = _pack(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint32))
        if normals:
            packed["n"] = _b64(np.zeros((0, 3), dtype=np.float32))
        return packed
    low = voxels.min(axis=0) - 2
    shape = np.zeros(voxels.max(axis=0) - low + 3, dtype=np.float32)
    shape[tuple((voxels - low).T)] = 1.0
    if step is None:
        step = max(min_step, int(np.ceil(np.cbrt(len(voxels) / COARSE_VOXELS))))
    verts, faces, index_normals, _ = marching_cubes(shape, 0.5, step_size=step)
    packed = _pack(data.to_mm(verts + low), faces)
    if normals:
        packed["n"] = _b64(_normals_to_mm(data, index_normals))
    return packed


def _normals_to_mm(data: DetectInput, normals_zyx: np.ndarray) -> np.ndarray:
    """Surface normals from ``[z, y, x]`` index space to unit vectors in mm space.

    A normal is a gradient, so it maps by the inverse transpose of the index-to-mm matrix
    ``direction @ diag(spacing)``, which is ``direction @ diag(1 / spacing)``.
    """
    reference = data.reference
    direction = np.asarray(reference.GetDirection(), dtype=float).reshape(3, 3)
    spacing = np.asarray(reference.GetSpacing(), dtype=float)
    out = (np.asarray(normals_zyx, dtype=float)[:, ::-1] / spacing) @ direction.T
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.where(length > 0, length, 1.0)).astype(np.float32)


def _b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def _pack(points_mm: np.ndarray, faces: np.ndarray) -> dict:
    points = np.asarray(points_mm, dtype=np.float32).reshape(-1, 3)
    box = [points.min(axis=0).tolist(), points.max(axis=0).tolist()] if len(points) else [[], []]
    return {
        "v": base64.b64encode(points.tobytes()).decode("ascii"),
        "f": base64.b64encode(np.asarray(faces, dtype=np.uint32).tobytes()).decode("ascii"),
        "lo": box[0],
        "hi": box[1],
    }


def unpack(mesh: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """``(points (n, 3) mm, triangles (m, 3))`` from :func:`surface`'s packed form."""
    points = np.frombuffer(base64.b64decode(mesh["v"]), dtype=np.float32).reshape(-1, 3)
    faces = np.frombuffer(base64.b64decode(mesh["f"]), dtype=np.uint32).reshape(-1, 3)
    return points, faces
