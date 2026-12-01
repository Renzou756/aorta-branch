"""The wall scan: stand on the aorta's surface, look outward, and follow what stays bright.

1. **Look.** From every point of the wall, shoot a fan of short rays. If one stays above
   this patient's cutoff all the way, the point is a hit.
2. **Group.** Neighbouring hits that look the same way are one branch.
3. **Follow, re-aiming.** Step forward, look around in a cone, aim where it is brightest,
   move back to the middle of the vessel, and repeat until it goes dark. There is no
   length limit. At a split it follows one side.

A step never compares anything brighter than blood, so bone is not more attractive than
a vessel; but bone is not avoided either.

Array order is ``[z, y, x]``; points in mm are ``(x, y, z)``, as in SimpleITK.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from aorta_branch.config import DetectConfig, WallScanConfig
from aorta_branch.detect import Candidate, DetectInput
from aorta_branch.ends import outward_normals

#: Distance between brightness samples along a ray, in voxels.
_SAMPLE = 0.5

#: Neighbouring hits whose far ends are within this distance (voxels) look the same way.
_SAME_WAY = 3.0

#: Directions tried in a cone when re-aiming.
_N_AIM = 91

#: Straight ahead wins unless another direction is clearly brighter.
_STRAIGHT = 0.1

#: Points along the ray part of a path, before the walk begins.
_RAY_POINTS = 12

#: Paths are compared from just past the ray, over this many steps, to spot one branch found
#: twice: closer than _SAME_PATH voxels is the same branch.
_SKIP = _RAY_POINTS
_EARLY_STEPS = 5
_SAME_PATH = 2.0

#: A walk always ends; this only guards against a bug.
_MAX_STEPS = 5000


def wall_scan(data: DetectInput, cfg: DetectConfig) -> list[Candidate]:
    """Candidates from the wall scan, the groups with most hits first."""
    w = cfg.wall_scan
    field = _Field(data)
    starts, ends = find_hits(data, field, w, cfg.fills.skin_mm)
    if len(starts) == 0:
        return []
    groups = group_hits(starts, ends)
    groups = merge_same(groups, [_path(field, starts, ends, g, w, data) for g in groups])
    depth = cast(np.ndarray, ndimage.distance_transform_edt(data.bright()))

    taken = np.zeros(data.aorta.shape, dtype=bool)
    out: list[Candidate] = []
    for members in groups:
        path = _path(field, starts, ends, members, w, data)
        voxels = _tube(path, depth, data.allowed, field.bright)
        voxels = voxels[~taken[tuple(voxels.T)]]
        if len(voxels) == 0:
            continue
        taken[tuple(voxels.T)] = True
        out.append(
            Candidate(start_mm=data.to_mm(path[0]), voxels=voxels, score=float(len(members)))
        )
    return out


def merge_same(groups: list[np.ndarray], paths: list[np.ndarray]) -> list[np.ndarray]:
    """Join groups whose paths run together from the start; the largest group first.

    A wide branch can give several strips of hits. Branches that only meet further out
    are left separate.
    """
    parent = list(range(len(groups)))

    def root(n: int) -> int:
        while parent[n] != n:
            n = parent[n]
        return n

    early = [p[_SKIP : _SKIP + _EARLY_STEPS] for p in paths]
    # Where each path begins to be its own, against the early part of every other.
    for i in range(len(groups)):
        for j in range(i):
            if len(early[i]) == 0 or len(early[j]) == 0:
                continue
            apart = min(
                np.linalg.norm(early[j] - early[i][0], axis=1).min(),
                np.linalg.norm(early[i] - early[j][0], axis=1).min(),
            )
            if apart <= _SAME_PATH:
                parent[root(i)] = root(j)
    joined: dict[int, list[np.ndarray]] = {}
    for n, members in enumerate(groups):
        joined.setdefault(root(n), []).append(members)
    return sorted((np.concatenate(m) for m in joined.values()), key=len, reverse=True)


def _path(
    field: _Field,
    starts: np.ndarray,
    ends: np.ndarray,
    members: np.ndarray,
    w: WallScanConfig,
    data: DetectInput,
) -> np.ndarray:
    """From the middle of a group's wall patch, through its mean ray, and on along the branch."""
    middle, tip = starts[members].mean(axis=0), ends[members].mean(axis=0)
    begin = starts[members][int(((starts[members] - middle) ** 2).sum(axis=1).argmin())]
    walked = follow(field, tip, tip - begin, w, data.spacing_mm)
    return np.vstack([_between(begin, tip, _RAY_POINTS), walked[1:]])


# --------------------------------------------------------------------------- the three steps


def find_hits(
    data: DetectInput, field: _Field, w: WallScanConfig, skin_mm: float
) -> tuple[np.ndarray, np.ndarray]:
    """Wall points that see something bright, and where their (average) bright ray ends."""
    wall = data.wall_voxels
    normals = outward_normals(data.aorta, w.surface_smoothing_mm / data.spacing_mm)
    facing = normals[tuple(wall.T)]
    good = np.linalg.norm(facing, axis=1) > 0.5
    wall, facing = wall[good].astype(float), facing[good]
    length = w.ray_mm / data.spacing_mm
    along = np.arange(_SAMPLE, length + 1e-6, _SAMPLE)

    total = np.zeros_like(wall)
    for direction in _fan(facing, w.tilts_deg):
        bright = np.ones(len(wall), dtype=bool)
        for t in along:
            # The first voxel is the mask's own edge, which may be partly tissue.
            at = wall + (1.0 + t) * direction
            bright[bright] &= field.is_bright(at[bright])
            if not bright.any():
                break
        tip = wall + (1.0 + length) * direction
        bright[bright] &= field.distance_mm(tip[bright]) > skin_mm
        total[bright] += direction[bright]
    size = np.linalg.norm(total, axis=1)
    hit = size > 0.5
    direction = total[hit] / size[hit, None]
    return wall[hit], wall[hit] + (1.0 + length) * direction


def group_hits(starts: np.ndarray, ends: np.ndarray) -> list[np.ndarray]:
    """Index arrays of hits that belong together, the largest group first."""
    pairs = KDTree(starts).query_pairs(np.sqrt(3) + 1e-6, output_type="ndarray")
    same = np.linalg.norm(ends[pairs[:, 0]] - ends[pairs[:, 1]], axis=1) <= _SAME_WAY
    a, b = pairs[same].T
    n = len(starts)
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    groups = [np.flatnonzero(labels == g) for g in range(labels.max() + 1)]
    return sorted(groups, key=len, reverse=True)


def follow(
    field: _Field, start: np.ndarray, direction: np.ndarray, w: WallScanConfig, spacing: float
) -> np.ndarray:
    """The path ``(n, 3)`` from a point inside a branch, re-aiming at every step."""
    step, look = w.step_mm / spacing, w.look_mm / spacing
    here, aim = start, direction / np.linalg.norm(direction)
    path = [here]
    for _ in range(_MAX_STEPS):
        options = _cone(aim, w.turn_deg)
        reach = np.arange(_SAMPLE, look + 1e-6, _SAMPLE)
        points = here + reach[:, None, None] * options[None]
        level = field.level(points.reshape(-1, 3)).reshape(len(reach), -1).mean(axis=0)
        aim = options[int(np.argmax(level + _STRAIGHT * (options @ aim)))]
        ahead = field.centre(here + step * aim, aim, look)
        moved = ahead - here
        distance = float(np.linalg.norm(moved))
        if distance < 0.25 * step or not field.is_bright(ahead[None])[0]:
            break
        older = np.array(path[: -max(int(np.ceil(look / step)) + 1, 1)])
        if len(older) and np.linalg.norm(older - ahead, axis=1).min() < step:
            break  # back where it has been
        aim = _unit(aim + moved / distance)
        here = ahead
        path.append(here)
    return np.array(path)


# --------------------------------------------------------------------------- reading the image


class _Field:
    """The image between voxels: brightness, as yes/no and as a level from 0 to 1 (blood)."""

    def __init__(self, data: DetectInput) -> None:
        lv = data.levels
        self.cutoff = lv.cutoff_hu
        # Outside where a branch may go, the image counts as tissue.
        self.hu = np.where(data.allowed, data.image_hu, lv.tissue_hu).astype(np.float32)
        self.bright = data.bright()
        scaled = (self.hu - lv.tissue_hu) / (lv.blood_hu - lv.tissue_hu)
        self._level = np.clip(scaled, 0.0, 1.0).astype(np.float32)
        self._distance = data.distance_mm
        self._shape = np.array(self.hu.shape)

    def _read(self, array: np.ndarray, points: np.ndarray, outside: float) -> np.ndarray:
        return ndimage.map_coordinates(array, points.T, order=1, mode="constant", cval=outside)

    def is_bright(self, points: np.ndarray) -> np.ndarray:
        return self._read(self.hu, points, -1000.0) >= self.cutoff

    def level(self, points: np.ndarray) -> np.ndarray:
        return self._read(self._level, points, 0.0)

    def distance_mm(self, points: np.ndarray) -> np.ndarray:
        return self._read(self._distance, points, 0.0)

    def centre(self, point: np.ndarray, aim: np.ndarray, radius: float) -> np.ndarray:
        """The middle of the bright patch around a point, in the plane facing ``aim``."""
        u, v = _across(aim)
        n = int(np.ceil(radius / _SAMPLE))
        steps = np.arange(-n, n + 1) * _SAMPLE
        a, b = np.meshgrid(steps, steps, indexing="ij")
        plane = point + a[..., None] * u + b[..., None] * v
        bright = self.is_bright(plane.reshape(-1, 3)).reshape(a.shape)
        bright &= np.hypot(a, b) <= radius
        labels, _ = cast(tuple[np.ndarray, int], ndimage.label(bright, np.ones((3, 3))))
        mine = labels[n, n]
        if mine == 0:
            return point
        patch = labels == mine
        return point + a[patch].mean() * u + b[patch].mean() * v


# --------------------------------------------------------------------------- geometry


def _fan(facing: np.ndarray, tilts_deg: tuple[float, ...]) -> list[np.ndarray]:
    """Ray directions for every wall point: straight out, and a ring of eight per tilt."""
    helper = np.where(np.abs(facing[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    u = np.cross(facing, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(facing, u)
    out = []
    for tilt in tilts_deg:
        t = np.radians(tilt)
        if tilt == 0:
            out.append(facing)
            continue
        for turn in np.arange(8) * np.pi / 4:
            sideways = np.cos(turn) * u + np.sin(turn) * v
            out.append(np.cos(t) * facing + np.sin(t) * sideways)
    return out


def _cone(aim: np.ndarray, half_angle_deg: float) -> np.ndarray:
    """Evenly spread unit vectors within an angle of ``aim``; the first is ``aim`` itself."""
    u, v = _across(aim)
    n = np.arange(_N_AIM)
    cos = 1 - n / (_N_AIM - 1) * (1 - np.cos(np.radians(half_angle_deg)))
    sin = np.sqrt(1 - cos**2)
    turn = n * np.pi * (3 - np.sqrt(5))  # golden angle
    return cos[:, None] * aim + sin[:, None] * (
        np.cos(turn)[:, None] * u + np.sin(turn)[:, None] * v
    )


def _across(aim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([1.0, 0, 0]) if abs(aim[0]) < 0.9 else np.array([0, 1.0, 0])
    u = _unit(np.cross(aim, helper))
    return u, np.cross(aim, u)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _between(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    return a + np.linspace(0, 1, n)[:, None] * (b - a)


def _tube(
    path: np.ndarray, depth: np.ndarray, allowed: np.ndarray, bright: np.ndarray
) -> np.ndarray:
    """Bright voxels within the widest ball that fits at each path point, ``(m, 3)`` ints."""
    shape = np.array(depth.shape)
    parts = []
    for point in path:
        middle = np.round(point).astype(int)
        if ((middle < 0) | (middle >= shape)).any():
            continue
        radius = float(depth[tuple(middle)])
        half = int(np.ceil(radius))
        low, high = np.maximum(middle - half, 0), np.minimum(middle + half + 1, shape)
        axes = [np.arange(a, b) for a, b in zip(low, high, strict=True)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        near = ((grid - middle) ** 2).sum(axis=1) <= radius**2
        parts.append(grid[near])
    if not parts:
        return np.empty((0, 3), dtype=int)
    voxels = np.unique(np.concatenate(parts), axis=0)
    return voxels[(bright & allowed)[tuple(voxels.T)]]
