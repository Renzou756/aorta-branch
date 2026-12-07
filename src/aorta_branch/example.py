"""The dashboard's synthetic example: a computer-drawn abdominal CT angiogram and its aorta mask.

Nothing here comes from a patient. Every structure is a simple shape (tubes, ellipsoids, boxes)
placed by hand at textbook positions, filled with textbook brightness values for an arterial-
phase CT, then blurred and given scanner-like noise. It is meant to look like a real scan, so a
visitor can try the app without one, and its branches are known, so the app can be checked
against them.

What is drawn (LPS millimetres: +x the patient's left, +y posterior, +z superior):

- the body: an oval torso with fat under the skin, air outside, and the scanner's round field
  of view (outside it, the usual fill value);
- the spine: vertebral bodies with a bright shell and a dimmer inside, discs between them, the
  canal and the arch with its spinous process;
- the aorta, gently curved and narrowing downwards, cut at the top and bottom of the scan;
- nine branches: a front trunk that splits in two, a front branch that turns down, two
  branches to the kidneys, a small low front branch, and two pairs of small back branches;
- a dimmer vein on the right with two side veins (one crossing in front of the aorta), the
  kidneys (bright rim, dimmer middle) in their fat, the liver, the spleen, a few bowel loops
  and pockets of gas.

The aorta mask covers the aorta only, as the challenge's masks do.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from aorta_branch.phantoms import KnownBranch

#: A point in mm: a tuple or a NumPy array.
Point = Sequence[float] | np.ndarray

#: Shown in the app as the case name.
NAME = "Synthetic example"
#: Voxel size (mm): x, y in-plane, z between slices, as in a typical thin-slice CT angiogram.
SPACING_MM = (0.75, 0.75, 1.0)
#: Scan extent (mm), centred on x and y, z from the bottom slice.
FIELD_MM = (300.0, 240.0, 180.0)
#: Physical z of the bottom slice: scanners count table position, so z is rarely near 0.
Z0_MM = 1200.0
#: Radius of the scanner's reconstruction circle (mm); outside it is fill.
FOV_RADIUS_MM = 172.0
FILL_HU = -2048
NOISE_SD_HU = 22.0
BLUR_MM = 0.7

AIR, FAT, TISSUE, MUSCLE = -1000.0, -95.0, 40.0, 55.0
BLOOD, VEIN, LIVER, SPLEEN = 380.0, 150.0, 95.0, 120.0
KIDNEY_RIM, KIDNEY_MIDDLE = 190.0, 85.0
BONE_SHELL, BONE_INSIDE, DISC, CANAL, GAS = 750.0, 230.0, 80.0, 15.0, -900.0


@dataclass(frozen=True)
class Example:
    """The drawn scan, its aorta mask and the branches drawn into it."""

    name: str
    image: sitk.Image  # int16 HU, like a real file
    mask: sitk.Image  # uint8, the aorta only
    branches: list[KnownBranch]  # ostium where each branch's axis leaves the aorta wall


class _Canvas:
    """A HU volume on an axis-aligned grid, painted shape by shape inside each shape's box."""

    def __init__(self) -> None:
        self.size = [int(round(f / s)) for f, s in zip(FIELD_MM, SPACING_MM, strict=True)]
        self.origin = np.array([-FIELD_MM[0] / 2, -FIELD_MM[1] / 2, Z0_MM])
        self.axes = [self.origin[k] + SPACING_MM[k] * np.arange(self.size[k]) for k in range(3)]
        self.hu = np.full(self.size[::-1], TISSUE, dtype=np.float32)  # [z, y, x]

    def box(self, lo: np.ndarray, hi: np.ndarray) -> tuple[tuple[slice, ...], np.ndarray] | None:
        """The ``[z, y, x]`` slices of the voxels between two corners (mm), and their points."""
        cut = []
        for k in range(3):
            a = int(np.searchsorted(self.axes[k], lo[k]))
            b = int(np.searchsorted(self.axes[k], hi[k], side="right"))
            if b <= a:
                return None
            cut.append(slice(a, b))
        x, y, z = np.meshgrid(*(self.axes[k][cut[k]] for k in range(3)), indexing="ij")
        points = np.stack([x, y, z], axis=-1).transpose(2, 1, 0, 3)  # [z, y, x, 3]
        return tuple(cut[::-1]), points

    def paint(self, where: tuple[slice, ...], cover: np.ndarray, value: float) -> None:
        """Blend ``value`` in by each voxel's share inside the shape (partial volume)."""
        region = self.hu[where]
        self.hu[where] = region + cover * (value - region)

    def tube(
        self,
        nodes: Sequence[Point],
        radii: float | Sequence[float],
        value: float,
        brighten_only: bool = True,
    ) -> None:
        """A tube through ``nodes`` (mm) with a radius per node. Vessels only brighten what is
        there (``brighten_only``), so overlapping segments join smoothly; set it to ``False`` to
        paint darker material (inside a bone, a disc)."""
        nodes_mm = np.asarray(nodes, dtype=float)
        r = np.broadcast_to(np.asarray(radii, dtype=float), (len(nodes_mm),))
        for (a, b), (ra, rb) in zip(
            zip(nodes_mm[:-1], nodes_mm[1:], strict=True),
            zip(r[:-1], r[1:], strict=True),
            strict=True,
        ):
            pad = max(ra, rb) + 2
            found = self.box(np.minimum(a, b) - pad, np.maximum(a, b) + pad)
            if found is None:
                continue
            where, points = found
            ab = b - a
            t = np.clip((points - a) @ ab / (ab @ ab), 0, 1)
            distance = np.linalg.norm(points - a - t[..., None] * ab, axis=-1) - (
                ra + t * (rb - ra)
            )
            cover = np.clip(0.5 - distance / SPACING_MM[0], 0, 1)
            if brighten_only:
                region = self.hu[where]
                self.hu[where] = np.maximum(region, region + cover * (value - region))
            else:
                self.paint(where, cover, value)

    def ellipsoid(self, centre: Point, axes: Point, value: float) -> None:
        c, a = np.asarray(centre, dtype=float), np.asarray(axes, dtype=float)
        found = self.box(c - a - 2, c + a + 2)
        if found is None:
            return
        where, points = found
        scaled = np.linalg.norm((points - c) / a, axis=-1)
        distance = (scaled - 1) * a.min()  # approximate mm outside the surface
        self.paint(where, np.clip(0.5 - distance / SPACING_MM[0], 0, 1), value)

    def block(self, lo: Point, hi: Point, value: float) -> None:
        found = self.box(np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
        if found is not None:
            self.paint(found[0], np.ones(self.hu[found[0]].shape, dtype=np.float32), value)


def _z(z: float) -> float:
    """Scan height (mm above the bottom slice) to physical z."""
    return Z0_MM + z


def aorta_centre(z: float) -> np.ndarray:
    """The aorta's axis at scan height ``z`` (mm above the bottom slice): gently curved."""
    return np.array([12.0 + 5.0 * np.sin(np.pi * z / 180.0), 2.0 - 0.03 * z, _z(z)])


def aorta_radius(z: float) -> float:
    """Narrowing from about 11.5 mm at the top to 9 mm at the bottom."""
    return 9.0 + 2.5 * z / FIELD_MM[2]


def _branch(c: _Canvas, z: float, path: Sequence[Point], radius: float) -> KnownBranch:
    """Draw a branch from the aorta's axis at height ``z`` along offsets ``path`` (mm, from the
    axis); return where its axis leaves the aorta wall and its first direction."""
    start = aorta_centre(z)
    nodes = [start, *(start + np.asarray(p, dtype=float) for p in path)]
    c.tube(nodes, radius, BLOOD)
    direction = nodes[1] - nodes[0]
    direction /= np.linalg.norm(direction)
    return KnownBranch(start + aorta_radius(z) * direction, direction, radius)


def build_example(seed: int = 0) -> Example:
    """Draw the synthetic example. The same ``seed`` always gives the same scan, voxel for voxel."""
    c = _Canvas()
    zs = np.arange(-10.0, FIELD_MM[2] + 11.0, 5.0)

    rng = np.random.default_rng(seed)

    # Body: an oval torso, fat under the skin, a layer of muscle, air around it, and the table.
    x, y = np.meshgrid(c.axes[0], c.axes[1], indexing="xy")
    oval = np.hypot(x / 150.0, (y - 5.0) / 112.0)
    under_skin = np.hypot(x / 136.0, (y - 5.0) / 99.0)
    wall = np.hypot(x / 127.0, (y - 5.0) / 90.0)
    slice_hu = np.select([oval > 1, under_skin > 1, wall > 1], [AIR, FAT, MUSCLE], FAT * 0.9)
    table = (np.abs(y - 122.0) < 1.5) & (np.abs(x) < 140)
    c.hu[:] = np.where(table, 160.0, slice_hu).astype(np.float32)[None]
    # The muscles of the back.
    for side in (-1, 1):
        c.ellipsoid((side * 42, 92, _z(90)), (30, 20, 200), MUSCLE)

    # Organs, each a few overlapping shapes so none is a perfect ball.
    c.ellipsoid((-72, -5, _z(160)), (78, 68, 72), LIVER)
    c.ellipsoid((-25, -42, _z(168)), (48, 30, 38), LIVER)
    c.ellipsoid((-95, 20, _z(120)), (40, 45, 40), LIVER)
    c.ellipsoid((85, 45, _z(152)), (28, 38, 42), SPLEEN)
    c.ellipsoid((95, 30, _z(165)), (20, 30, 25), SPLEEN)
    for side in (-1, 1):
        kidney = np.array([side * 72.0, 52.0, _z(100)])
        c.ellipsoid(kidney, (40, 34, 68), FAT)  # the fat around the kidney
        c.ellipsoid(kidney, (26, 22, 52), KIDNEY_RIM)
        c.ellipsoid(kidney, (18, 14, 40), KIDNEY_MIDDLE)
        c.ellipsoid(kidney + (-side * 14, -4, 0), (9, 8, 18), FAT)  # fat where the vessels enter
        c.ellipsoid((side * 38, 42, _z(45)), (14, 15, 75), MUSCLE)  # the muscles beside the spine

    # Bowel: loops of soft tissue in the front of the abdomen, some with gas or fluid in them.
    for _ in range(70):
        centre = np.array([rng.uniform(-95, 95), rng.uniform(-88, -25), _z(rng.uniform(0, 125))])
        if abs(centre[0] - 15) < 22 and centre[1] > -45:
            continue  # keep the space in front of the aorta clear, as fat
        path = [centre]
        for _ in range(4):
            step = rng.normal(0, 1, 3) * (14, 10, 10)
            path.append(path[-1] + step)
        radius = rng.uniform(7, 12)
        c.tube(path, radius, TISSUE + 15, brighten_only=False)
        inside = rng.choice([GAS, 20.0, TISSUE + 15], p=(0.3, 0.3, 0.4))
        c.tube(path[1:3], radius - 2.5, float(inside), brighten_only=False)

    # The stomach (gas on top of its fluid), the pancreas across the middle and the gallbladder.
    c.ellipsoid((60, -40, _z(165)), (40, 30, 30), TISSUE + 20)
    c.ellipsoid((60, -40, _z(165)), (32, 22, 24), 15.0)
    c.block((30, -65, _z(155)), (90, -50, _z(185)), GAS)
    c.tube(
        [(-45, -25, _z(132)), (-5, -30, _z(135)), (40, -20, _z(140)), (75, 5, _z(145))],
        11.0,
        105.0,
        brighten_only=False,
    )
    c.ellipsoid((-55, -45, _z(135)), (14, 12, 22), 10.0)

    # Ribs in the upper part of the scan, curving round from the back and sloping down to the front.
    for level in (128.0, 150.0, 172.0, 194.0):
        for side in (-1, 1):
            angles = np.radians(np.linspace(80, -60, 10))
            nodes = [
                (
                    side * 0.93 * 127 * np.cos(a),
                    5 + 0.93 * 90 * np.sin(a),
                    _z(level - 25 * (1 - np.sin(a)) / 2),
                )
                for a in angles
            ]
            c.tube(nodes, 4.0, 600.0)
            c.tube(nodes, 2.5, 260.0, brighten_only=False)

    # Spine: vertebral bodies (bright shell, dimmer inside) with discs, the canal and the arch.
    for bottom in np.arange(-20.0, FIELD_MM[2] + 20, 33.0):
        top, middle = bottom + 25.0, bottom + 12.5
        c.tube([(0, 45, _z(bottom)), (0, 45, _z(top))], 21.0, BONE_SHELL, brighten_only=False)
        c.tube(
            [(0, 45, _z(bottom + 2)), (0, 45, _z(top - 2))], 19.0, BONE_INSIDE, brighten_only=False
        )
        c.tube([(0, 45, _z(top)), (0, 45, _z(top + 8))], 20.0, DISC, brighten_only=False)
        c.tube([(0, 79, _z(bottom + 4)), (0, 79, _z(top - 4))], 15.0, BONE_SHELL * 0.8)  # the arch
        c.tube(
            [(0, 92, _z(middle)), (0, 118, _z(middle - 8))], 4.5, BONE_SHELL * 0.8
        )  # spinous process
        for side in (-1, 1):  # side processes
            c.tube(
                [(side * 12, 72, _z(middle + 3)), (side * 40, 80, _z(middle + 3))],
                3.5,
                BONE_SHELL * 0.75,
            )
    c.tube([(0, 79, _z(-20)), (0, 79, _z(200))], 8.0, CANAL, brighten_only=False)

    # Soft tissue is never perfectly even: a faint, slowly varying texture (bone and air excepted).
    texture = rng.normal(0, 1, [max(n // 8, 2) for n in c.hu.shape]).astype(np.float32)
    texture = cast(
        np.ndarray,
        ndimage.zoom(
            ndimage.gaussian_filter(texture, 1.0),
            [a / b for a, b in zip(c.hu.shape, texture.shape, strict=True)],
            order=1,
        ),
    )
    texture = texture[: c.hu.shape[0], : c.hu.shape[1], : c.hu.shape[2]]
    soft = (c.hu > -200) & (c.hu < 300)
    c.hu += np.where(soft, texture * (8.0 / max(float(texture.std()), 1e-6)), 0).astype(np.float32)

    # Veins (dimmer than arterial blood in this phase).
    c.tube([(-24, 8, _z(-10)), (-26, 6, _z(130)), (-30, 0, _z(190))], 11.0, VEIN)
    c.tube([(-26, 6, _z(110)), (-50, 25, _z(104)), (-62, 45, _z(100))], 4.5, VEIN)
    c.tube([(-26, 6, _z(112)), (0, -20, _z(112)), (30, -14, _z(110)), (58, 30, _z(102))], 4.0, VEIN)

    # The aorta, then its branches (drawn after, so they join it smoothly).
    c.tube([aorta_centre(z) for z in zs], [aorta_radius(z) for z in zs], BLOOD)
    trunk = aorta_centre(152)
    split = trunk + (0, -24, 1)
    c.tube([split, (40, -30, _z(158)), (70, 5, _z(157)), (80, 30, _z(154))], 2.8, BLOOD)
    branches = [
        # A front trunk that splits: this branch goes on to the right, the other to the left.
        _branch(c, 152, [(0, -24, 1), (-20, -40, 6), (-70, -45, 15)], 3.4),
        # A front branch that runs forwards, then turns down.
        _branch(c, 140, [(0, -22, -2), (2, -40, -15), (5, -55, -70)], 3.3),
        # Branches to the kidneys (the right one passes behind the vein).
        _branch(c, 118, [(-28, 12, -4), (-60, 34, -14), (-78, 46, -20)], 3.0),
        _branch(c, 121, [(26, 14, -4), (48, 34, -14), (58, 46, -20)], 3.0),
        # A small, low front branch.
        _branch(c, 55, [(6, -20, -3), (18, -42, -25)], 1.8),
    ]
    # Pairs of small branches leaving the back and running round the vertebral body.
    around = {
        -1: [(5, 14), (-17, 22), (-26, 40), (-26, 58)],
        1: [(26, 10), (26, 28), (24, 45), (25, 60)],
    }
    for z in (92.0, 40.0):
        for xy in around.values():
            start = aorta_centre(z)
            path = [(px - start[0], py - start[1], 0.5 * n) for n, (px, py) in enumerate(xy)]
            branches.append(_branch(c, z, path, 1.6))

    # Aorta mask, before blur and noise: the aorta's own tube only.
    mask_canvas = _Canvas()
    mask_canvas.hu[:] = 0
    mask_canvas.tube([aorta_centre(z) for z in zs], [aorta_radius(z) for z in zs], 1.0)
    mask = (mask_canvas.hu >= 0.5).astype(np.uint8)

    drawn = sitk.GetImageFromArray(c.hu)
    _set_grid(drawn, c)
    drawn = sitk.SmoothingRecursiveGaussian(drawn, [BLUR_MM] * 3)
    hu = sitk.GetArrayFromImage(drawn)
    noise = sitk.GetImageFromArray(rng.normal(0, 1, hu.shape).astype(np.float32))
    _set_grid(noise, c)
    grain = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(noise, [0.5] * 3))
    hu = hu + grain * (NOISE_SD_HU / max(float(grain.std()), 1e-6))
    x3, y3 = np.meshgrid(c.axes[0], c.axes[1], indexing="xy")
    outside = np.hypot(x3, y3) > FOV_RADIUS_MM
    hu = np.where(outside[None], FILL_HU, np.clip(np.round(hu), -1024, 3071)).astype(np.int16)

    image = sitk.GetImageFromArray(hu)
    _set_grid(image, c)
    mask_image = sitk.GetImageFromArray(mask)
    _set_grid(mask_image, c)
    branches.sort(key=lambda b: -float(b.ostium_mm[2]))
    return Example(NAME, image, mask_image, branches)


def _set_grid(image: sitk.Image, c: _Canvas) -> None:
    image.SetSpacing(SPACING_MM)
    image.SetOrigin(tuple(float(v) for v in c.origin))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
