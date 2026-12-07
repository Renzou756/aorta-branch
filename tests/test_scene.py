"""Tests for the dashboard's scene data (``scene.py``) on synthetic aortas with known branches.

Every number the 3D view and the slice panels use must be in physical mm, in the same place as
the known anatomy, on straight and tilted grids alike.
"""

from __future__ import annotations

import base64
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
import SimpleITK as sitk

import phantoms
from aorta_branch import config, pipeline, preprocess, scene, viewer

PRE = config.load_config()
CFG = config.load_detect_config()
TILTS = [0.0, 10.0]
#: Tolerance for "on the surface": marching cubes, partial volume and the 0.75 mm grid.
SURFACE_MM = 1.5


@cache
def case(name: str = "straight", tilt_deg: float = 0.0):
    phantom = phantoms.aorta_phantom(name, spacing_mm=0.8, noise_sd_hu=20.0, tilt_deg=tilt_deg)
    prepared = preprocess.prepare(phantom.image, phantom.mask, PRE, name)
    return phantom, pipeline.find_branches(prepared, CFG)


@cache
def built(name: str = "straight", tilt_deg: float = 0.0):
    phantom, result = case(name, tilt_deg)
    return scene.build_scene(result), scene.build_atlases(phantom.image, phantom.mask, result)


def known_for(phantom, ostium):
    return min(phantom.branches, key=lambda k: np.linalg.norm(k.ostium_mm - np.asarray(ostium)))


def distance_to_ray(points, start, direction):
    """Distance (mm) from points to the half-line from ``start`` along ``direction``."""
    d = points - start
    t = np.clip(d @ direction, 0, None)
    return np.linalg.norm(d - t[:, None] * direction, axis=1)


def normals(mesh):
    return np.frombuffer(base64.b64decode(mesh["n"]), dtype=np.float32).reshape(-1, 3)


# --------------------------------------------------------------------------- branches


@pytest.mark.parametrize("tilt", TILTS)
def test_branch_numbers_are_the_challenge_json_numbers(tilt):
    _, result = case(tilt_deg=tilt)
    s, _ = built(tilt_deg=tilt)
    daughters = pipeline.to_json(result)["daughters"]
    assert len(s["branches"]) == len(daughters) > 0
    for b, d in zip(s["branches"], daughters, strict=True):
        assert b["name"] == d["instance_id"]
        assert b["ostium"] == d["ostium_xyz_mm"]
        assert b["seed"] == d["seed_xyz_mm"]
        assert b["direction"] == d["direction_xyz"]
        assert b["radius_mm"] == d["radius_mm"]
        assert b["diameter_mm"] == pytest.approx(2 * d["radius_mm"])


@pytest.mark.parametrize("tilt", TILTS)
def test_ostia_and_seeds_are_where_the_known_branches_are(tilt):
    phantom, _ = case(tilt_deg=tilt)
    s, _ = built(tilt_deg=tilt)
    assert len(s["branches"]) == len(phantom.branches)
    for b in s["branches"]:
        known = known_for(phantom, b["ostium"])
        assert np.linalg.norm(np.asarray(b["ostium"]) - known.ostium_mm) < SURFACE_MM
        seed_off_axis = distance_to_ray(np.array([b["seed"]]), known.ostium_mm, known.direction)
        assert seed_off_axis[0] < known.radius_mm


@pytest.mark.parametrize("tilt", TILTS)
def test_arrows_point_along_the_branch_for_18_mm(tilt):
    s, _ = built(tilt_deg=tilt)
    for b in s["branches"]:
        tip, ostium, direction = (np.asarray(b[k]) for k in ("tip", "ostium", "direction"))
        assert np.linalg.norm(tip - ostium) == pytest.approx(scene.ARROW_MM, abs=0.02)
        assert np.allclose((tip - ostium) / scene.ARROW_MM, direction, atol=1e-3)


@pytest.mark.parametrize("tilt", TILTS)
def test_branches_are_numbered_head_to_foot(tilt):
    s, _ = built(tilt_deg=tilt)
    z = [b["ostium"][2] for b in s["branches"]]
    assert z == sorted(z, reverse=True)
    assert [b["id"] for b in s["branches"]] == list(range(1, len(z) + 1))
    assert [b["name"] for b in s["branches"]] == [f"branch_{n:03d}" for n in range(1, len(z) + 1)]
    assert [b["colour"] for b in s["branches"]] == [
        (n - 1) % scene.N_COLOURS for n in range(1, len(z) + 1)
    ]


@pytest.mark.parametrize("tilt", TILTS)
def test_origin_walls_match_the_drawn_angles(tilt):
    """The straight scene's branches leave at known angles (LPS: +x left, +y posterior)."""
    phantom, _ = case(tilt_deg=tilt)
    s, _ = built(tilt_deg=tilt)
    expected = {}
    for known in phantom.branches:
        angle = np.degrees(np.arctan2(known.direction[0], -known.direction[1])) % 360
        expected[round(float(known.ostium_mm[2]))] = scene.WALLS[int(np.round(angle / 45)) % 8]
    got = {round(b["ostium"][2]): b["origin_wall"] for b in s["branches"]}
    assert set(got.values()) == {"left lateral", "right lateral", "anterior", "left posterolateral"}
    for z, wall in got.items():
        nearest = min(expected, key=lambda k: abs(k - z))
        assert wall == expected[nearest]


def test_the_wall_uses_the_piece_of_aorta_nearest_the_ostium():
    """A slice that cuts the aorta twice (as through the arch) takes the nearer piece's centre."""
    _, result = case()
    data = result.data
    twice = data.aorta.copy()
    shift = int(round(30 / data.spacing_mm))
    twice[:, :, shift:] |= data.aorta[:, :, :-shift]  # a second aorta 30 mm to the left (+x)
    doubled = replace(data, aorta=twice)
    for b in result.branches:
        one = scene.origin_wall(data, b.ostium_mm)
        two = scene.origin_wall(doubled, b.ostium_mm)
        assert two.name == one.name
        assert np.linalg.norm(two.centre_mm[:2] - one.centre_mm[:2]) < 1.0


# --------------------------------------------------------------------------- meshes


@pytest.mark.parametrize("tilt", TILTS)
def test_aorta_mesh_is_on_the_drawn_tube_in_mm(tilt):
    s, _ = built(tilt_deg=tilt)
    points, _ = viewer.unpack(s["aorta"])
    r = np.hypot(points[:, 0], points[:, 1])
    assert len(points) > 0
    assert r.max() < phantoms.AORTA_RADIUS_MM + SURFACE_MM
    side = (points[:, 2] > 10) & (points[:, 2] < 80)
    assert np.all(np.abs(r[side] - phantoms.AORTA_RADIUS_MM) < SURFACE_MM)


@pytest.mark.parametrize("tilt", TILTS)
def test_branch_meshes_lie_along_their_known_branch(tilt):
    phantom, _ = case(tilt_deg=tilt)
    s, _ = built(tilt_deg=tilt)
    for b in s["branches"]:
        known = known_for(phantom, b["ostium"])
        start = known.ostium_mm - phantoms.AORTA_RADIUS_MM * known.direction  # the aorta's axis
        for part in ("measured", "rest"):
            if b[part] is None:
                continue
            points, _ = viewer.unpack(b[part])
            off = distance_to_ray(points.astype(float), start, known.direction)
            assert off.max() < known.radius_mm + SURFACE_MM, (b["name"], part)


@pytest.mark.parametrize("tilt", TILTS)
def test_normals_are_unit_and_point_out_of_the_aorta(tilt):
    s, _ = built(tilt_deg=tilt)
    points, _ = viewer.unpack(s["aorta"])
    n = normals(s["aorta"])
    assert n.shape == points.shape
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-4)
    r = np.hypot(points[:, 0], points[:, 1])
    side = (r > 8) & (points[:, 2] > 10) & (points[:, 2] < 80)
    radial = np.c_[points[side, :2] / r[side, None], np.zeros(side.sum())]
    assert np.median((n[side] * radial).sum(axis=1)) > 0.9


def test_the_scene_counts_its_vertices():
    s, _ = built()
    meshes = [
        s["aorta"],
        *(b["measured"] for b in s["branches"]),
        *(b["rest"] for b in s["branches"]),
    ]
    assert s["vertices"] == sum(scene.vertex_count(m) for m in meshes)
    assert s["steps"] == {"aorta": 1, "measured": 1, "rest": 1}


def test_over_budget_the_aorta_is_coarsened_first_and_measured_parts_never():
    _, result = case()
    full = scene.build_scene(result)
    aorta_full = scene.vertex_count(full["aorta"])
    budget = full["vertices"] - aorta_full // 2  # forces a coarser aorta, not a coarser rest
    small = scene.build_scene(result, budget=budget)
    assert small["vertices"] <= budget
    assert small["steps"]["aorta"] > 1 and small["steps"]["rest"] == 1
    for a, b in zip(full["branches"], small["branches"], strict=True):
        assert a["measured"] == b["measured"]


def test_far_over_budget_the_rest_is_coarsened_next():
    _, result = case()
    full = scene.build_scene(result)
    measured = sum(scene.vertex_count(b["measured"]) for b in full["branches"])
    budget = measured + 1500
    small = scene.build_scene(result, budget=budget)
    assert small["steps"]["aorta"] == scene.MAX_STEP
    assert small["steps"]["rest"] > 1
    assert small["vertices"] < full["vertices"]


# --------------------------------------------------------------------------- cut ends


@pytest.mark.parametrize("tilt", TILTS)
def test_cut_end_rings_lie_on_the_masks_cut_faces(tilt):
    """The straight scene's aorta is cut by the top and bottom of the scan (z 0 and 90 mm)."""
    _, result = case(tilt_deg=tilt)
    s, _ = built(tilt_deg=tilt)
    data = result.data
    face_mm = data.to_mm(np.argwhere(data.ends.face))
    assert len(s["cut_ends"]) == 2
    assert s["cut_ends"][0]["centre"][2] > s["cut_ends"][1]["centre"][2]  # superior first
    for end in s["cut_ends"]:
        ring = np.asarray(end["ring"])
        centre, axis = np.asarray(end["centre"]), np.asarray(end["direction"])
        assert ring.shape == (scene.RING_POINTS, 3)
        assert np.all(np.abs((ring - centre) @ axis) < SURFACE_MM)  # flat, square to the end
        radius = np.linalg.norm(ring - centre, axis=1)
        assert np.all(np.abs(radius - phantoms.AORTA_RADIUS_MM) < 2.0)
        nearest_face = np.min(np.linalg.norm(ring[:, None] - face_mm[None], axis=2), axis=1)
        assert nearest_face.max() < SURFACE_MM


# --------------------------------------------------------------------------- atlases


def expected_crop(image: sitk.Image, mask: sitk.Image):
    """The crop the atlases should hold, computed independently: every slice, the mask's x and
    y range plus 45 mm."""
    m = sitk.GetArrayFromImage(mask) > 0
    zs, ys, xs = np.nonzero(m)
    sx, sy, _ = image.GetSpacing()
    mx, my = int(np.ceil(45 / sx)), int(np.ceil(45 / sy))
    nz, ny, nx = m.shape
    y0, y1 = max(ys.min() - my, 0), min(ys.max() + 1 + my, ny)
    x0, x1 = max(xs.min() - mx, 0), min(xs.max() + 1 + mx, nx)
    return (slice(0, nz), slice(y0, y1), slice(x0, x1)), (x0, y0, 0)


@pytest.mark.parametrize("tilt", TILTS)
def test_scan_and_mask_atlases_decode_to_the_cropped_volumes_exactly(tilt):
    phantom, _ = case(tilt_deg=tilt)
    _, atlases = built(tilt_deg=tilt)
    crop, _ = expected_crop(phantom.image, phantom.mask)
    hu = sitk.GetArrayFromImage(phantom.image)[crop].astype(np.float32)
    ct = np.round(np.clip((hu + 150) / 700, 0, 1) * 255).astype(np.uint8)
    mask = (sitk.GetArrayFromImage(phantom.mask)[crop] > 0).astype(np.uint8) * 255
    assert np.array_equal(scene.read_atlas(atlases["ct"]), ct)
    assert np.array_equal(scene.read_atlas(atlases["mask"]), mask)


@pytest.mark.parametrize("tilt", TILTS)
def test_atlas_geometry_maps_indices_to_the_images_own_mm(tilt):
    phantom, _ = case(tilt_deg=tilt)
    _, atlases = built(tilt_deg=tilt)
    _, start = expected_crop(phantom.image, phantom.mask)
    for name in ("ct", "mask"):
        a = atlases[name]
        forward, inverse = np.asarray(a.index_to_mm), np.asarray(a.mm_to_index)
        for ijk in [(0, 0, 0), (5, 7, 11), (a.size[0] - 1, a.size[1] - 1, a.size[2] - 1)]:
            full = tuple(int(v + s) for v, s in zip(ijk, start, strict=True))
            want = np.asarray(phantom.image.TransformIndexToPhysicalPoint(full))
            got = forward[:, :3] @ ijk + forward[:, 3]
            assert np.allclose(got, want, atol=1e-6)
            assert np.allclose(inverse[:, :3] @ want + inverse[:, 3], ijk, atol=1e-6)


@pytest.mark.parametrize("tilt", TILTS)
def test_label_atlas_holds_each_branch_at_its_mm_position(tilt):
    _, result = case(tilt_deg=tilt)
    s, atlases = built(tilt_deg=tilt)
    a = atlases["labels"]
    labels = scene.read_atlas(a)
    inverse = np.asarray(a.mm_to_index)
    for b in s["branches"]:
        ijk = np.round(inverse[:, :3] @ np.asarray(b["seed"]) + inverse[:, 3]).astype(int)
        window = labels[
            max(ijk[2] - 1, 0) : ijk[2] + 2,
            max(ijk[1] - 1, 0) : ijk[1] + 2,
            max(ijk[0] - 1, 0) : ijk[0] + 2,
        ]
        assert 2 * b["id"] - 1 in window, b["name"]  # the seed is in the measured stretch
    values = set(np.unique(labels).tolist())
    allowed = {0} | {v for n in range(1, len(s["branches"]) + 1) for v in (2 * n - 1, 2 * n)}
    assert values <= allowed and len(values) > 1


def test_label_atlas_counts_every_branch_voxel_once():
    _, result = case()
    _, atlases = built()
    labels = scene.read_atlas(atlases["labels"])
    for n, b in enumerate(result.branches, start=1):
        assert (labels == 2 * n - 1).sum() == len(b.measured)
        assert (labels == 2 * n).sum() == len(b.rest)


def test_atlases_split_into_pages_and_still_decode_exactly():
    phantom, result = case()
    one = scene.build_atlases(phantom.image, phantom.mask, result)
    paged = scene.build_atlases(phantom.image, phantom.mask, result, max_page_px=300)
    for name in one:
        assert len(paged[name].pages) > 1
        assert np.array_equal(scene.read_atlas(paged[name]), scene.read_atlas(one[name]))
        assert paged[name].index_to_mm == one[name].index_to_mm


def test_atlases_refuse_mismatched_grids_and_empty_masks():
    phantom, result = case()
    shifted = sitk.Image(phantom.mask)
    shifted.SetOrigin(tuple(o + 1.0 for o in phantom.mask.GetOrigin()))
    with pytest.raises(ValueError, match="same grid"):
        scene.build_atlases(phantom.image, shifted, result)
    empty = sitk.Image(phantom.mask) * 0
    with pytest.raises(ValueError, match="empty"):
        scene.build_atlases(phantom.image, empty, result)


def test_written_scene_round_trips(tmp_path):
    s, atlases = built()
    folder = scene.write_scene(tmp_path / "scene", s, atlases)
    assert (folder / "scene.json").exists() and (folder / "atlases.json").exists()
    assert (folder / "atlas_ct_0.png").read_bytes() == atlases["ct"].pages[0]
