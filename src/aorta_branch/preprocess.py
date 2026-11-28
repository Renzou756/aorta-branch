"""Phase 2: turn any CT and aorta mask into a clean, standard input for Phase 3.

Every scan goes through the same eight steps, with no case-specific code. The
only things that adapt to a patient are values measured from that patient's own
scan. Spec and reasons: ``docs/phase2_plan.md``.

1. **Load** (:func:`aorta_branch.io.load_image`), including the small rotation
   fix for files whose direction was stored with rounding.
2. **Clean junk values** (:func:`clean_intensities`): placeholder values with no
   measurement (at or below -1500 HU, such as the -2048 fill outside the scanner's
   field of view) become air (-1000), every value is clipped to
   [-1024, 3071] HU, and a valid-data mask marks the voxels that held real data.
3. **Clean the mask** (:func:`keep_largest_component`): keep only the largest
   connected piece. Done before the crop, so a stray piece can't enlarge it.
4. **Crop** (:func:`crop_around_mask`): the cleaned mask's bounding box plus a
   margin in mm, on the original grid.
5. **Measure** (:func:`aorta_branch.intensity.measure_levels`): blood level,
   tissue level, noise, CNR and the cutoff, on the cropped original grid and
   before denoising. The cutoff is only recorded; Phase 3 applies it.
6. **Denoise** (:func:`denoise`): a registry of methods. Only ``none`` exists
   until Phase 2 PR 2.
7. **Resample** (:func:`resample_isotropic`) to an axis-aligned grid with
   0.75 mm cubic voxels covering the cropped region's physical extent. This also
   removes any tilt (subject 24's 4.4 degrees).
8. **Save** (:func:`save_prepared`) to a disposable cache,
   ``data/processed/<case_id>/<config_hash>/``.

Physical coordinates are SimpleITK's throughout: a point in the output grid is
at the same physical location as in the input. Cropping keeps the original
grid; resampling only ever samples the input at physical points.

Entry points: :func:`prepare` (in memory), :func:`prepare_case` (from files,
using the cache) and :func:`load_prepared` (from the cache).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from aorta_branch import intensity, io
from aorta_branch import mask as mask_ops
from aorta_branch.config import PreprocessConfig, config_hash

#: Default cache folder: ``<repo>/data/processed`` (gitignored, disposable).
DEFAULT_CACHE_DIR = io.DEFAULT_DATA_DIR / "processed"

#: File names inside each cache folder.
IMAGE_FILE = "image.nii.gz"
AORTA_MASK_FILE = "aorta_mask.nii.gz"
VALID_MASK_FILE = "valid_mask.nii.gz"
REPORT_FILE = "report.json"

_IDENTITY_3D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


# --------------------------------------------------------------------------- report


@dataclass
class SourceFiles:
    image_path: str
    image_sha256: str
    mask_path: str
    mask_sha256: str


@dataclass
class GridInfo:
    size: list[int]
    spacing: list[float]
    origin: list[float]
    direction: list[float]


@dataclass
class CropInfo:
    """The crop box on the original grid: voxel indices and physical extent."""

    index_start: list[int]  # (x, y, z), inclusive
    index_size: list[int]  # (x, y, z)
    physical_min_mm: list[float]  # axis-aligned bounds of the box's outer voxel faces
    physical_max_mm: list[float]


@dataclass
class IntensityStats:
    fill_voxels: int  # whole image
    fill_voxels_in_crop: int
    fill_fraction_in_crop: float
    clipped_low_voxels: int  # whole image, below the clip range (fill excluded)
    clipped_high_voxels: int  # whole image, above the clip range


@dataclass
class MaskStats:
    pieces_before: int
    removed_fraction: float  # of the original mask, by the clean-up before the crop
    removed_fraction_after_resample: float  # of the resampled mask, by the second clean-up
    voxels_after: int  # in the output grid


@dataclass
class Levels:
    blood_hu: float
    tissue_hu: float
    noise_sd_hu: float
    cnr: float
    cutoff_hu: float
    lumen_n_voxels: int
    tissue_n_voxels: int


@dataclass
class DenoiseInfo:
    method: str
    params: dict[str, Any]  # as resolved for this scan (e.g. scaled to its noise level)


@dataclass
class PreprocessReport:
    """Everything that happened to one case, written to ``report.json``."""

    case_id: str
    source: SourceFiles | None  # None when prepared from in-memory images
    config_hash: str
    config: dict
    original_grid: GridInfo
    direction_correction_mm: float  # how far io.load_image moved voxels; 0 if untouched
    crop: CropInfo
    output_grid: GridInfo
    intensity: IntensityStats
    mask: MaskStats
    levels: Levels
    denoise: DenoiseInfo
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreprocessReport:
        source = data["source"]
        return cls(
            case_id=data["case_id"],
            source=SourceFiles(**source) if source is not None else None,
            config_hash=data["config_hash"],
            config=dict(data["config"]),
            original_grid=GridInfo(**data["original_grid"]),
            direction_correction_mm=data["direction_correction_mm"],
            crop=CropInfo(**data["crop"]),
            output_grid=GridInfo(**data["output_grid"]),
            intensity=IntensityStats(**data["intensity"]),
            mask=MaskStats(**data["mask"]),
            levels=Levels(**data["levels"]),
            denoise=DenoiseInfo(**data["denoise"]),
            warnings=list(data["warnings"]),
        )


@dataclass
class PreparedCase:
    """A preprocessed case: HU image (float32), aorta mask and valid-data mask (uint8)."""

    case_id: str
    image: sitk.Image
    aorta_mask: sitk.Image
    valid_mask: sitk.Image
    report: PreprocessReport


def grid_info(image: sitk.Image) -> GridInfo:
    return GridInfo(
        size=[int(n) for n in image.GetSize()],
        spacing=[float(s) for s in image.GetSpacing()],
        origin=[float(o) for o in image.GetOrigin()],
        direction=[float(d) for d in image.GetDirection()],
    )


# --------------------------------------------------------------------------- helpers


def _array(image: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(image)


def _image_like(array: np.ndarray, reference: sitk.Image) -> sitk.Image:
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(reference)
    return out


def _structure(connectivity: int) -> np.ndarray:
    """3D neighbourhood for 6-, 18- or 26-connectivity."""
    rank = {6: 1, 18: 2, 26: 3}[connectivity]
    return ndimage.generate_binary_structure(3, rank)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- steps 2-4


def clean_intensities(
    image: sitk.Image,
    fill_at_or_below: float,
    fill_replacement: float,
    clip_hu: tuple[float, float],
) -> tuple[sitk.Image, sitk.Image, dict]:
    """Replace fill values, clip to a HU range, and mark the voxels with real data.

    A fill value is a placeholder a scanner or earlier software writes where there
    is no measurement, such as outside the scanner's circular field of view. Every
    value at or below ``fill_at_or_below`` counts as fill: this catches -2048, the
    -2047/-2046 ring at its edge, and other padding values such as -8192.

    Returns:
        ``(image, valid, counts)``: the cleaned image as float32 on the same grid;
        a uint8 valid-data mask (1 = real data, 0 = replaced fill); and the
        numbers of fill, clipped-low and clipped-high voxels. Fill voxels are not
        counted as clipped.
    """
    values = _array(image).astype(np.float32)
    fill = values <= fill_at_or_below
    lo, hi = clip_hu
    low = (values < lo) & ~fill
    high = values > hi
    values[fill] = fill_replacement
    np.clip(values, lo, hi, out=values)
    counts = {
        "fill_voxels": int(fill.sum()),
        "clipped_low_voxels": int(low.sum()),
        "clipped_high_voxels": int(high.sum()),
    }
    return _image_like(values, image), _image_like((~fill).astype(np.uint8), image), counts


def keep_largest_component(mask: sitk.Image, connectivity: int = 26) -> tuple[sitk.Image, dict]:
    """Keep only the largest connected piece of a mask (any non-zero voxel counts).

    Returns:
        ``(mask, stats)``: the cleaned uint8 (0/1) mask on the same grid, and
        ``pieces_before`` and ``removed_fraction`` (share of the mask's voxels removed).

    Raises:
        ValueError: the mask is empty.
    """
    binary = _array(mask) > 0
    labels, n = mask_ops._label(binary, _structure(connectivity))
    if n == 0:
        raise ValueError("Mask is empty")
    sizes = np.bincount(labels.ravel())[1:]
    keep = labels == (int(np.argmax(sizes)) + 1)
    total = int(sizes.sum())
    stats = {
        "pieces_before": int(n),
        "removed_fraction": float((total - int(sizes.max())) / total),
    }
    return _image_like(keep.astype(np.uint8), mask), stats


def crop_around_mask(
    image: sitk.Image, mask: sitk.Image, valid: sitk.Image, margin_mm: float
) -> tuple[sitk.Image, sitk.Image, sitk.Image, CropInfo]:
    """Crop image, mask and valid-data mask to the mask's bounding box plus ``margin_mm``.

    The box (:func:`aorta_branch.mask.bounding_box_with_margin`) is converted from
    mm to voxels per axis, rounding up, and clamped to the image. Cropping keeps
    the original grid, so physical coordinates are unchanged.
    """
    start, size = mask_ops.bounding_box_with_margin(mask, margin_mm)
    crops = [sitk.RegionOfInterest(im, size, start) for im in (image, mask, valid)]
    lo, hi = _physical_extent(crops[0])
    info = CropInfo(
        index_start=[int(s) for s in start],
        index_size=[int(s) for s in size],
        physical_min_mm=lo.tolist(),
        physical_max_mm=hi.tolist(),
    )
    return crops[0], crops[1], crops[2], info


def _physical_extent(image: sitk.Image) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned physical bounds (mm) of an image's outer voxel faces.

    Uses all 8 corners of the box from continuous index -0.5 to size - 0.5, so a
    tilted grid is covered completely.
    """
    size = np.asarray(image.GetSize(), dtype=float)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) * size - 0.5
    points = io.index_to_physical(image, corners)
    return points.min(axis=0), points.max(axis=0)


# --------------------------------------------------------------------------- step 6

#: A denoiser: ``(image, noise_sd_hu, params) -> (image, resolved_params)``.
#: It must keep the image's size, spacing, origin and direction, take spatial
#: settings in mm, and scale intensity settings by ``noise_sd_hu``.
Denoiser = Callable[[sitk.Image, float, Mapping[str, Any]], tuple[sitk.Image, dict]]


def _denoise_none(
    image: sitk.Image, noise_sd_hu: float, params: Mapping[str, Any]
) -> tuple[sitk.Image, dict]:
    """No denoising: the image is returned unchanged."""
    if params:
        raise ValueError(f"Denoising method 'none' takes no parameters, got {dict(params)}")
    return image, {}


#: Registered denoising methods, by config name. Phase 2 PR 2 adds the others.
DENOISERS: dict[str, Denoiser] = {"none": _denoise_none}


def denoise(
    image: sitk.Image, noise_sd_hu: float, method: str, params: Mapping[str, Any]
) -> tuple[sitk.Image, dict]:
    """Run the named denoising method; returns the image and its resolved parameters."""
    if method not in DENOISERS:
        raise NotImplementedError(
            f"Denoising method {method!r} is not implemented yet; available: {sorted(DENOISERS)}"
        )
    return DENOISERS[method](image, noise_sd_hu, params)


# --------------------------------------------------------------------------- step 7


def output_grid(reference: sitk.Image, spacing_mm: float) -> tuple[list[int], list[float]]:
    """Size and origin of an axis-aligned grid with cubic voxels covering ``reference``.

    The output's outer voxel faces enclose the reference's physical extent (from
    all 8 corners, so a tilted reference is covered). Direction is identity.
    """
    lo, hi = _physical_extent(reference)
    size = np.ceil((hi - lo) / spacing_mm - 1e-6).astype(int)
    size = np.maximum(size, 1)
    origin = lo + spacing_mm / 2.0  # centre of the first output voxel
    return [int(n) for n in size], [float(o) for o in origin]


def _resample(
    image: sitk.Image,
    size: list[int],
    origin: list[float],
    spacing_mm: float,
    interpolator: int,
    default: float,
) -> sitk.Image:
    f = sitk.ResampleImageFilter()
    f.SetSize(size)
    f.SetOutputOrigin(origin)
    f.SetOutputSpacing([spacing_mm] * 3)
    f.SetOutputDirection(_IDENTITY_3D)
    f.SetTransform(sitk.Transform())  # identity: sample the input at the same physical point
    f.SetInterpolator(interpolator)
    f.SetDefaultPixelValue(default)
    f.SetOutputPixelType(sitk.sitkFloat32)
    return f.Execute(sitk.Cast(image, sitk.sitkFloat32))


def resample_isotropic(
    image: sitk.Image,
    mask: sitk.Image,
    valid: sitk.Image,
    spacing_mm: float,
    *,
    mask_threshold: float = 0.5,
    fill_hu: float = -1000.0,
    keep_largest: bool = True,
    connectivity: int = 26,
) -> tuple[sitk.Image, sitk.Image, sitk.Image, dict]:
    """Resample image, mask and valid-data mask onto one axis-aligned isotropic grid.

    * Image: linear interpolation (no overshoot next to bone), float32; ``fill_hu``
      outside the source.
    * Masks: interpolated linearly as float32, then kept where ``>= mask_threshold``,
      as uint8; 0 outside the source. So the valid-data mask also marks the output
      voxels that fall outside the original image.
    * The aorta mask is cleaned again (largest piece), in case resampling split it.

    Returns:
        ``(image, mask, valid, stats)`` with ``removed_fraction_after_resample``.
    """
    size, origin = output_grid(image, spacing_mm)
    out_image = _resample(image, size, origin, spacing_mm, sitk.sitkLinear, fill_hu)

    def resample_mask(m: sitk.Image) -> sitk.Image:
        soft = _resample(m, size, origin, spacing_mm, sitk.sitkLinear, 0.0)
        return _image_like((_array(soft) >= mask_threshold).astype(np.uint8), soft)

    out_mask = resample_mask(mask)
    out_valid = resample_mask(valid)
    removed = 0.0
    if keep_largest:
        out_mask, stats = keep_largest_component(out_mask, connectivity)
        removed = stats["removed_fraction"]
    return out_image, out_mask, out_valid, {"removed_fraction_after_resample": removed}


# --------------------------------------------------------------------------- pipeline


def _percent(fraction: float) -> str:
    return f"{100 * fraction:.2g}%" if fraction < 0.1 else f"{100 * fraction:.0f}%"


def prepare(
    image: sitk.Image,
    mask: sitk.Image,
    cfg: PreprocessConfig,
    case_id: str,
    *,
    source: SourceFiles | None = None,
) -> PreparedCase:
    """Run the preprocessing pipeline (steps 2-7) on an image and mask in memory.

    Raises:
        ValueError: the image and mask grids differ, or the mask is empty.
    """
    problems = io.grid_mismatches(image, mask)
    if problems:
        raise ValueError(f"{case_id}: image and mask grids differ ({', '.join(problems)})")
    warnings: list[str] = []

    # 2. Junk values.
    ic = cfg.intensity
    clean, valid, counts = clean_intensities(
        image, ic.fill_at_or_below, ic.fill_replacement, ic.clip_hu
    )

    # 3. Mask clean-up, before the crop.
    mc = cfg.mask
    aorta, mask_stats = keep_largest_component(mask, mc.connectivity)
    if not mc.keep_largest_component:  # pieces are still counted, but nothing is removed
        aorta = sitk.Cast(mask > 0, sitk.sitkUInt8)
        mask_stats["removed_fraction"] = 0.0
    if mask_stats["removed_fraction"] > mc.removed_fraction_warning:
        warnings.append(
            f"The aorta mask came in {mask_stats['pieces_before']} separate pieces. Only the "
            f"largest was kept, which removed {_percent(mask_stats['removed_fraction'])} of "
            "the mask. Check that the removed part was not part of the aorta."
        )

    # 4. Crop.
    clean, aorta, valid, crop = crop_around_mask(clean, aorta, valid, cfg.crop.margin_mm)
    valid_crop = _array(valid)
    fill_in_crop = int((valid_crop == 0).sum())

    # 5. Measure, on the cropped original grid, before denoising.
    lc = cfg.levels
    levels = intensity.measure_levels(
        _array(clean),
        _array(aorta),
        mask_ops.spacing_zyx(clean),
        valid_crop,
        lumen_depth_mm=lc.lumen_depth_mm,
        noise_window_mm=lc.noise_window_mm,
        tissue_hu=lc.tissue_hu_range,
        cutoff_fraction=lc.cutoff_fraction,
    )

    # 6. Denoise, on the original grid.
    denoised, resolved = denoise(
        clean, levels["noise_sd_hu"], cfg.denoise.method, cfg.denoise.params
    )

    # 7. Resample.
    rc = cfg.resample
    out_image, out_mask, out_valid, resample_stats = resample_isotropic(
        denoised,
        aorta,
        valid,
        rc.spacing_mm,
        mask_threshold=rc.mask_threshold,
        fill_hu=ic.fill_replacement,
        keep_largest=mc.keep_largest_component,
        connectivity=mc.connectivity,
    )
    removed_after = resample_stats["removed_fraction_after_resample"]
    if removed_after > mc.removed_fraction_warning:
        warnings.append(
            "Resampling split the aorta mask, and keeping the largest piece removed "
            f"{_percent(removed_after)} of it. The mask may have very thin parts."
        )

    report = PreprocessReport(
        case_id=case_id,
        source=source,
        config_hash=config_hash(cfg),
        config=cfg.to_dict(),
        original_grid=grid_info(image),
        direction_correction_mm=io.orthonormalisation_shift_mm(image),
        crop=crop,
        output_grid=grid_info(out_image),
        intensity=IntensityStats(
            fill_voxels=counts["fill_voxels"],
            fill_voxels_in_crop=fill_in_crop,
            fill_fraction_in_crop=float(fill_in_crop / valid_crop.size),
            clipped_low_voxels=counts["clipped_low_voxels"],
            clipped_high_voxels=counts["clipped_high_voxels"],
        ),
        mask=MaskStats(
            pieces_before=mask_stats["pieces_before"],
            removed_fraction=mask_stats["removed_fraction"],
            removed_fraction_after_resample=removed_after,
            voxels_after=int(_array(out_mask).sum()),
        ),
        levels=Levels(**levels),
        denoise=DenoiseInfo(method=cfg.denoise.method, params=resolved),
        warnings=warnings,
    )
    return PreparedCase(case_id, out_image, out_mask, out_valid, report)


# --------------------------------------------------------------------------- cache


def cache_folder(case_id: str, cfg: PreprocessConfig, cache_dir: Path | str) -> Path:
    """``<cache_dir>/<case_id>/<config_hash>/``."""
    return Path(cache_dir) / case_id / config_hash(cfg)


def _cache_complete(folder: Path) -> bool:
    files = (IMAGE_FILE, AORTA_MASK_FILE, VALID_MASK_FILE, REPORT_FILE)
    return all((folder / f).is_file() for f in files)


def save_prepared(prepared: PreparedCase, cache_dir: Path | str = DEFAULT_CACHE_DIR) -> Path:
    """Write a prepared case's 3 images and ``report.json`` to its cache folder.

    Files are written to a temporary folder first and then moved into place, so
    an interrupted run never leaves a half-written cache folder behind.
    """
    folder = Path(cache_dir) / prepared.case_id / prepared.report.config_hash
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=folder.parent, prefix=".tmp-"))
    try:
        sitk.WriteImage(prepared.image, str(tmp / IMAGE_FILE), useCompression=True)
        sitk.WriteImage(prepared.aorta_mask, str(tmp / AORTA_MASK_FILE), useCompression=True)
        sitk.WriteImage(prepared.valid_mask, str(tmp / VALID_MASK_FILE), useCompression=True)
        (tmp / REPORT_FILE).write_text(
            json.dumps(prepared.report.to_dict(), indent=2), encoding="utf-8"
        )
        if folder.exists():
            shutil.rmtree(folder)
        tmp.rename(folder)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return folder


def load_prepared(
    case_id: str, cfg: PreprocessConfig, cache_dir: Path | str = DEFAULT_CACHE_DIR
) -> PreparedCase:
    """Read a prepared case from the cache.

    Raises:
        FileNotFoundError: this case has not been prepared with this config.
    """
    folder = cache_folder(case_id, cfg, cache_dir)
    if not _cache_complete(folder):
        raise FileNotFoundError(f"No complete cache for {case_id} with config {cfg.hash}")
    report = PreprocessReport.from_dict(
        json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))
    )
    return PreparedCase(
        case_id=case_id,
        image=sitk.ReadImage(str(folder / IMAGE_FILE)),
        aorta_mask=sitk.ReadImage(str(folder / AORTA_MASK_FILE)),
        valid_mask=sitk.ReadImage(str(folder / VALID_MASK_FILE)),
        report=report,
    )


def prepare_case(
    image_path: Path | str,
    mask_path: Path | str,
    cfg: PreprocessConfig,
    case_id: str,
    use_cache: bool = True,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
) -> PreparedCase:
    """Prepare a case from its files, reusing the cache when it holds this case and config.

    The cache is keyed by ``case_id`` and the config hash. A cached result is
    only reused if it was made from files with the same SHA-256 as the ones given.

    Raises:
        ValueError: the cache holds this case and config but for different source files.
    """
    image_path, mask_path = Path(image_path), Path(mask_path)
    source = SourceFiles(
        image_path=str(image_path),
        image_sha256=_sha256(image_path),
        mask_path=str(mask_path),
        mask_sha256=_sha256(mask_path),
    )
    folder = cache_folder(case_id, cfg, cache_dir)
    if use_cache and _cache_complete(folder):
        cached = load_prepared(case_id, cfg, cache_dir)
        cached_src = cached.report.source
        same = cached_src is not None and (
            cached_src.image_sha256 == source.image_sha256
            and cached_src.mask_sha256 == source.mask_sha256
        )
        if not same:
            raise ValueError(
                f"The cache at {folder} holds {case_id} made from different files. "
                "Use another case_id, or delete that folder."
            )
        return cached

    prepared = prepare(
        io.load_image(image_path), io.load_image(mask_path), cfg, case_id, source=source
    )
    save_prepared(prepared, cache_dir)
    return prepared
