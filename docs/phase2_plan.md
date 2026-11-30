# aorta-branch: Phase 2 plan (preprocessing)

This file is the agreed specification for Phase 2. Every decision below was made in the
planning chat and is **locked**. Do not revisit it. If something in the code makes a
decision impossible or clearly wrong, stop and ask instead of improvising.

Repo context: Phase 1 is complete on `main` (see the Phase 1 handoff and `CLAUDE.md`).
Existing modules live in `src/aorta_branch/` (`io.py`, `geometry.py`, `intensity.py`,
`mask.py`, `plotting.py`, `phase1.py`). Tooling: uv, ruff, pytest.

---

## 1. Goal

Build a preprocessing stage that turns any CT and aorta mask into a clean, standardised
input for the Phase 3 flood fill. It must:

- run on **every** scan the same way, with no case-specific code;
- adapt to each patient through values measured from that patient's own scan;
- preserve SimpleITK physical coordinates exactly.

Phase 2 is validated by **"looks correct" checks only** (figures and visual comparison) plus
unit tests of the mechanics. No accuracy is measured or claimed.

---

## 2. Hard rules (apply to every PR)

1. **Never open the held-out evaluation cases.** Subjects 19–23 stay excluded by the existing
   checksum guard.
2. **No case-specific logic in library code.** No `if case_id == ...`. Lists of cases are
   allowed only in the notebook, for display.
3. **Do not tune anything on subjects 16, 18 or 24.** Run them through the pipeline and show
   them in their own section, but choose settings using only the other 17 cases.
4. **Keep SimpleITK physical coordinates.** A point in the output grid must be at the same
   physical location as in the input.
5. **Library-first.** Logic lives in `src/aorta_branch/`. Values that may change live in
   `configs/preprocess.yaml`. The notebook only calls library functions and draws figures.
6. **Flag any new dependency** in the PR description, saying why it's needed.
7. **No accuracy claims** in code comments, the notebook or PR text. Use "looks correct".
8. **Do not work on runtime or memory optimisation** in this phase.
9. **Workflow:**
   - one branch per PR, created from `main`;
   - run `uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest` before
     opening each PR;
   - each PR description has a summary and a "done when" checklist;
   - **after opening a PR, stop and wait for review. Do not start the next PR until told to.**

---

## 3. Locked decisions

| # | Topic | Decision |
|---|---|---|
| 1 | Orientation | Settled by resampling (decision 2): the output grid is aligned with the axes (identity direction in SimpleITK's physical space). That also removes case 24's 4.4° tilt. No separate reorientation step. |
| 2 | Resampling | Resample once, **after cropping**, to an isotropic grid with **0.75 mm** spacing. Image: **linear** interpolation (not B-spline, which overshoots next to bone). Mask: resampled as float32 with linear interpolation, then thresholded at **0.5**. |
| 3 | Junk values | Replace fill values with **−1000** (air). **Amended in PR 1, by the user's choice:** every value **≤ −1500** counts as fill, not only exactly −2048, because 7 fine cases have a −2047/−2046 ring at the fill's edge and subject 24 has padding near −8192. Clip all values to **[−1024, 3071] HU**. Build a **valid-data mask** that marks the replaced fill voxels and, after resampling, anything outside the original image. Measurements ignore invalid voxels. |
| 4 | Extra mask pieces | Keep **only the largest connected piece** (26-connectivity). Record the fraction of the mask removed, and add a warning if it exceeds **1%**. |
| 5 | Flat ends of the mask | **Deferred to Phase 3.** Do nothing in Phase 2. |
| 6 | Crop | A 3D box: the bounding box of the **cleaned** mask, plus **35 mm** on every side, clamped to the image. Done on the original grid. The margin is converted to voxels per axis using that axis's spacing (round up). |
| 7 | Patient levels | Measure blood level, tissue level, noise SD and CNR with **the same estimators Phase 1 used** for `outputs/phase1/cases.csv`. Measure them on the cropped original grid, **before denoising**. Compute the cutoff as `cutoff_hu = tissue + 0.5 × (blood − tissue)` (the fraction comes from the config) and **record** it. Phase 2 does **not** apply the cutoff. |
| 8 | Denoising | Runs on the **original grid**, after measuring and before resampling. Settings are in **mm**, never voxels, and strength is derived from the measured noise SD. Candidates: none, Gaussian, bilateral, anisotropic diffusion, non-local means. The method is **chosen by the user from side-by-side figures** (PR 3 checkpoint). **Chosen (PR 4):** anisotropic diffusion, `sigma_mm` 1.5, `conductance` 0.5, from the settings sweep on subject 7. |
| 9 | Output | Image in **HU** (float32), cleaned aorta mask (uint8), valid-data mask (uint8), and `report.json`. No binary "above cutoff" volume is saved: the cutoff is applied by the flood fill in Phase 3. |
| 10 | Low-contrast cases 16, 18, 24 | Keep them. Run the full pipeline on them and show them separately as a stress test. They are never used to choose settings. |

**Deferred to Phase 3 (do not implement now):** the flood fill and applying the cutoff,
handling the flat ends of the mask, keeping the fill out of bone, quality-gate thresholds
and messages, and whether branches in the chest (cases 18 and 25) count.

---

## 4. Pipeline

| # | Step | Function (suggested name) | Notes |
|---|---|---|---|
| 1 | Load | existing `io.load_image` | Includes case 24's rotation snap. Must accept `.nii` and `.nii.gz`. |
| 2 | Clean junk values | `clean_intensities` | Replace the fill value, clip, return the image and the valid-data mask. Count the replaced and clipped voxels. |
| 3 | Clean the mask | `keep_largest_component` | Before the crop, so a removed piece can't enlarge the crop box. |
| 4 | Crop | `crop_to_mask` | Bounding box plus margin in mm, clamped. Crop the image, mask and valid-data mask identically. |
| 5 | Measure | `measure_levels` | Blood, tissue, noise SD, CNR, cutoff in HU. Ignore invalid voxels. |
| 6 | Denoise | `denoise` | Uses a registry of methods (section 6). PR 1 ships `none` only. |
| 7 | Resample | `resample_isotropic` | Output: identity direction, spacing 0.75 mm, and an origin and size that cover the **physical** bounding box of the cropped region. Work this out from all 8 corners, so case 24's tilt is handled. Default pixel value outside the source: image −1000, masks 0. After thresholding the mask, apply largest-piece again in case resampling created islands. Resample the valid-data mask the same way as the mask. |
| 8 | Save | `save_prepared` | Writes to the cache (section 5). |

Public entry points:

- `prepare(image: sitk.Image, mask: sitk.Image, cfg: PreprocessConfig, case_id: str) -> PreparedCase`:
  the in-memory pipeline. Phase 3's `run.py` will call this.
- `prepare_case(image_path, mask_path, cfg, case_id, use_cache=True) -> PreparedCase`:
  loads the files, then uses the cache or runs `prepare`.
- `load_prepared(case_id, cfg) -> PreparedCase`: reads from the cache.

`PreparedCase` is a dataclass holding `case_id`, `image`, `aorta_mask`, `valid_mask`
(all `sitk.Image`) and `report` (a typed dataclass that serialises to JSON).

If Phase 1's blood, tissue, noise or CNR estimators currently live in `phase1.py` or
depend on it, move them into `intensity.py` as reusable functions **without changing
their results**. Phase 1's outputs must still regenerate identically.

---

## 5. Config, cache and report

**`configs/preprocess.yaml`** is loaded into a frozen, typed dataclass (`PreprocessConfig`).
Unknown keys raise an error. Suggested structure:

```yaml
intensity:
  fill_at_or_below: -1500   # amended in PR 1 (was fill_value: -2048)
  fill_replacement: -1000
  clip_hu: [-1024, 3071]
mask:
  keep_largest_component: true
  connectivity: 26
  removed_fraction_warning: 0.01
crop:
  margin_mm: 35.0
levels:
  # reuse Phase 1's estimator settings (shell distances, exclusions) here
  cutoff_fraction: 0.5
denoise:
  method: none          # none | gaussian | bilateral | anisotropic_diffusion | nl_means
  params: {}            # method-specific, in mm or in multiples of noise SD
resample:
  spacing_mm: 0.75
  image_interpolator: linear
  mask_threshold: 0.5
```

**Cache:** `data/processed/<case_id>/<config_hash>/` (gitignored, disposable).

- `config_hash` is a short SHA-256 of the canonical, sorted config.
- A changed config means a new folder. Never overwrite another config's folder.
- Files: `image.nii.gz`, `aorta_mask.nii.gz`, `valid_mask.nii.gz`, `report.json`.

**`report.json`** contains at least:

- `case_id`, the source file paths and their SHA-256, `config_hash`, the config itself;
- the original grid: size, spacing, origin, direction, and the direction correction in mm
  (from `io`);
- the crop: index box on the original grid and its physical bounds;
- the output grid: size, spacing, origin;
- intensity: fill-voxel count and fraction within the crop, and counts of voxels clipped
  low and clipped high;
- mask: number of pieces before clean-up, fraction removed, and the fraction removed by the
  post-resample clean-up;
- levels: `blood_hu`, `tissue_hu`, `noise_sd_hu`, `cnr`, `cutoff_hu`;
- denoise: the method and its resolved parameters (after scaling to the noise level);
- `warnings`: a list of plain-language strings.

---

## 6. Denoisers (PR 2)

All denoisers share one signature, for example `denoise(image, noise_sd_hu, params) -> image`.
They are registered by name, and each must:

- work on float32 and return the same size, spacing, origin and direction;
- take spatial settings in **mm**, using the image spacing, because voxels are non-cubic
  and differ between scans;
- derive intensity-related settings from `noise_sd_hu` (for example
  `range_sigma = k × noise_sd`, where `k` is set in the config).

| Method | Implementation | Main settings |
|---|---|---|
| `none` | identity | – |
| `gaussian` | SimpleITK `SmoothingRecursiveGaussian` | sigma in mm |
| `bilateral` | SimpleITK `Bilateral` | domain sigma in mm, range sigma = k × noise SD |
| `anisotropic_diffusion` | SimpleITK `CurvatureAnisotropicDiffusion` or `GradientAnisotropicDiffusion` (pick one and justify it), with image spacing on | iterations, conductance, time step (respecting the stability limit) |
| `nl_means` | `skimage.restoration.denoise_nl_means` | `h` = k × noise SD; patch size and search distance converted from mm to voxels per axis |

scikit-image is the only possible new dependency. Add it only if it isn't already present,
and flag it in the PR.

---

## 7. Notebook `notebooks/02_preprocessing.ipynb` (PR 3)

It must be narrated in plain language (as in `01_data_analysis.ipynb`) and run from top to
bottom. Figures are saved to `outputs/phase2/`.

1. **Pipeline overview:** the eight steps and the decision behind each one (one line each,
   taken from section 3).
2. **Each step, before and after**, on representative cases:
   - the field-of-view fill replaced, with the valid-data mask outlined;
   - clipping of extreme values (a case with very high maxima);
   - mask clean-up on case 18 (ascending aorta removed) and on 8 or 10 (specks);
   - the crop box drawn on axial, coronal and sagittal views;
   - case 24 before and after resampling (the tilt removed);
   - a close-up of the resampled 0.75 mm grid against the original grid, fine and coarse;
   - the measured blood level, tissue level and cutoff on each case's histogram.
3. **Denoising comparison: the checkpoint figure.** For each candidate method, side by side:
   - **Cases:** about 3 fine cases spanning the fine group's CNR range (lowest, median,
     highest), plus 17 and 25. Cases 16, 18 and 24 go in a **separate, clearly labelled
     "stress test" section**.
   - **Views:** a thin-slab maximum intensity projection (about 10 mm slab) through the
     aorta, which shows branches without having to pick slices, plus one axial slice.
     Display each case with a **per-patient window** based on its tissue and blood levels,
     so patients look comparable.
   - **Under each view, the black-and-white version:** voxels at or above that patient's
     `cutoff_hu`, which is what the flood fill will see.
   - No scores or proxy metrics. This is a visual comparison only.
4. **Summary table:** one row per case with the levels, cutoff, fraction removed from the
   mask, and warnings.

**Amended in PR 3, by the user's choice:** a settings sweep is added before the stress
test. One starting value per method is not a fair comparison, so each method's settings
are swept on one typical, non-stress case (subject 7, the median CNR of the fine group),
from a grid in `configs/denoise_sweep.yaml`, and shown as a grid of the same slab MIP
(black and white, then greyscale). The user chooses the method and its settings from the
sweep and the side-by-side figures; the comparison is not re-run with the chosen settings.

---

## 8. PR plan

### PR 1: `phase2/preprocess-core`

**Contents**
- Commit the pending local `CLAUDE.md` edit (Phase 1 complete). Add a line pointing to this
  file.
- Add this file to the repo as `docs/phase2_plan.md`, if it isn't there already.
- `configs/preprocess.yaml` and a `config.py` (or similar) with `PreprocessConfig`, the YAML
  loader and `config_hash`.
- `preprocess.py`: steps 1–5, 7 and 8, the denoiser registry containing only `none`,
  `PreparedCase`, the report, the cache, and `prepare` / `prepare_case` / `load_prepared`.
- If needed, move Phase 1's estimators into `intensity.py` without changing their results.
- `data/processed/` gitignored.

**Tests** (synthetic volumes unless stated otherwise)
- Junk values: −2048 is replaced with −1000, values are clipped to range, and the valid-data
  mask is correct.
- Mask clean-up: with two blobs, the largest is kept, the removed fraction is correct, and
  the warning fires above 1%.
- Crop: the margin in mm becomes the correct voxel count per axis on non-cubic spacing, and
  the box is clamped at the image edges.
- Coordinates:
  - a small bright blob at a known physical point, in an image with a **tilted direction
    (about 4.4°)** and non-cubic spacing, has its intensity-weighted centre at the same
    physical point after `prepare` (tolerance about 0.1 mm);
  - the output direction is identity and the spacing is 0.75 mm.
- Mask resampling: a synthetic sphere's volume is preserved within 2%.
- Levels: on a synthetic volume with known blood and tissue levels and noise, the estimates
  are close to the truth. A real-data test (skipped when `data/` is missing) checks that the
  values match `outputs/phase1/cases.csv` for the 20 cases.
- Config: unknown keys are rejected, and the hash is stable but changes when a value changes.
- Cache: a second call uses the cache, and a changed config writes to a new folder.
- `.nii.gz` input works.

**Done when**
- [ ] All tests pass, along with ruff check and format.
- [ ] `prepare_case` runs on all 20 training cases and writes the 4 files for each.
- [ ] Phase 1 outputs still regenerate identically.

### PR 2: `phase2/denoisers`

**Contents**
- `gaussian`, `bilateral`, `anisotropic_diffusion` and `nl_means` in the registry, as in
  section 6.
- Default parameters for each method in the config. They may live under `denoise.params`,
  keyed by method.
- scikit-image added only if needed, and flagged.

**Tests**
- Every method keeps size, spacing, origin and direction, and `none` is exact identity.
- On a flat synthetic region with known noise, each method other than `none` lowers the
  noise SD.
- On a synthetic step edge, the edge-preserving methods (bilateral, diffusion, NLM) move the
  half-max edge position by no more than one original voxel.
- Spatial settings behave the same on cubic and non-cubic spacing.

**Done when**
- [ ] All tests pass, along with ruff check and format.
- [ ] `prepare_case` runs on all 20 cases with each method (set through the config).

### PR 3: `phase2/notebook`

**Contents**
- `notebooks/02_preprocessing.ipynb` as in section 7.
- Figures in `outputs/phase2/`. Any new plotting helpers go in `plotting.py`.

**Done when**
- [ ] The notebook runs from top to bottom on a fresh clone with `data/` present.
- [ ] The denoising comparison figures exist for every candidate on the chosen cases, with
      the stress-test cases separate.
- [ ] **Checkpoint: stop here.** In the PR description, point to the comparison figures and
      ask the user to choose the denoiser (and, after the amendment above, its settings).
      Do not choose it yourself.

### PR 4: `phase2/freeze`

**Contents**
- Set `denoise.method` and its parameters to the user's choice, and mark the config as
  frozen (for example a `version` field and a comment saying it was frozen at the end of
  Phase 2).
- Re-run the notebook with the frozen config, and add a contact sheet of all 20 preprocessed
  cases (the same layout as `fig5_contact_sheet`) to `outputs/phase2/`.
- Write `docs/phase2_handoff.md`, in the style of the Phase 1 handoff:
  - what was built;
  - the locked decisions and the chosen denoiser, with the visual reason given by the user;
  - what each case looks like after preprocessing, with the stress cases described honestly;
  - the warnings that fired;
  - known limitations;
  - open questions for Phase 3 (the deferred list in section 3).
- Update `CLAUDE.md` to mark Phase 2 complete.

**Done when**
- [ ] Everything in `outputs/phase2/` regenerates from the frozen config.
- [ ] The handoff is written, and `CLAUDE.md` is updated.
- [ ] All tests pass, along with ruff check and format.
