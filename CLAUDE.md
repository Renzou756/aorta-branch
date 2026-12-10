# CLAUDE.md – aorta-branch

## Project goal

A healthcare hackathon project (placed fourth) being rebuilt as a clean, reproducible, presentable tool. Input: CT scans (`origN.nii`) with a binary aorta segmentation mask (`maskN.nii`). Output: every branch leaving the aorta, with each branch's ostium (where it meets the aorta) in physical XYZ millimetres and its diameter, plus an interactive 3D visualization that labels branches and shows measurements. The audience may include clinicians or judges, so keep the tone professional.

## Data

- `data/train/subject001` … `subject025`: one CT (`origN`) and one aorta mask (`maskN`) per folder. No branch labels.
- `data/eval/case_19` … `case_23`: the 5 evaluation subjects with reference annotations from the challenge organisers (`annotations.json` holds the ostium coordinates, diameters and related fields; "draft" in file names does not mean unfinished). These are a **held-out test set**, used only after the method is final to measure accuracy. The method never sees labels at any stage: this is an unsupervised project. Describe their headers if needed, but never tune preprocessing or algorithm choices on them.
- **Training subjects 19–23 are byte-identical copies of the 5 evaluation cases** (SHA-256 checked for both CT and mask). They are excluded from training in code, with that reason stated, so the effective training set is **20 subjects**. Once the project is done, revisit whether the duplicate folders are needed at all; if not, delete them.
- Two acquisition cohorts:
  - Subjects 1–15: uncompressed `.nii`, in-plane 0.625–0.961 mm, slices 0.8 mm, qform and sform both set (code 1). Masks int16, except 10, 11 and 14 (uint8).
  - Subjects 16–25: `.nii.gz`, 1.5 mm isotropic (likely already resampled), qform code 0 and sform code 2, masks uint8. All 5 evaluation cases come from this cohort. Subject 24 is tilted about 4.4°, and its sform is rounded to 4 decimals, so it is not exactly orthonormal. SimpleITK refuses it, and SimpleITK's permissive mode misplaces points by up to 52 mm. `io.load_image` therefore falls back to nibabel and snaps the direction to the nearest rotation (at most 0.056 mm shift, recorded per case).
- All images are int16 with scl_slope 1 and scl_inter 0. Every image grid matches its mask grid exactly.
- The competition problem statement (`docs/Branchseed Challenge.pdf`) is the source of truth for requirements.

## Hard constraints

- No supervised or deep learning, since there are no branch labels. Use classical or unsupervised methods: region growing, vesselness filtering, centerline extraction, geometric analysis.
- Be honest about validation. Separate "looks correct" from "measured accuracy". Only the held-out annotated cases give measured accuracy.
- Python. Flag and justify any unusual dependency.
- Coordinates must be physical millimetres consistent with SimpleITK. Any resampling or reorientation must map exactly back to the original physical space.

## Working rules (important)

1. **Propose first, build second.** Explain what you think should happen and why, list the alternatives considered, and wait for explicit approval before writing or running code.
2. When a decision could go either way, ask before building on it.
3. Keep code modular, documented and runnable, with clear file and function names.
4. End substantive replies with a summary of decisions and open questions.
5. The old repo `ahmedzk123/neuromancer` is background only. Do not edit it, copy from it or treat it as base code. Everything is new work in `aorta-branch`.
6. **Clean up after yourself.** Before opening any PR, review the code the PR touched against the ten-point checklist in `docs/cleanup_review.md`, fix what you find, and list anything left in the PR description.

## Decisions made so far

- Code runs locally on the user's laptop.
- Environment managed with **uv**, with a lockfile for exact reproducibility.
- New GitHub repo named **aorta-branch** on the user's account.
- Data lives inside the repo at `aorta-branch/data/` (`data/train/`, `data/eval/`) and is excluded by `.gitignore`.
- The 5 annotated evaluation cases are held out, and training subjects 19–23 are excluded in code (see Data).
- Phases, each handled separately: (1) data analysis, (2) preprocessing, (3) algorithm, (4) dashboard, (5) release.
- Phase 3's end goal is not a command-line pipeline (that was the hackathon deliverable). It is a project-specific web dashboard/tool where a user drops in a scan and gets an interactive 3D render of the detected branches with their measurements. It is built in Phase 4 as a Streamlit app on Streamlit Community Cloud (free), specified in `docs/phase4_plan.md`. It is separate from the user's portfolio website.
- Code structure: importable modules in `src/aorta_branch/`. Phases 1 and 2 each have one narrated notebook in `notebooks/`, written in a clear, conversational tone. Phase 3 uses scripts in `scripts/` and the 3D viewer instead (the user's choice). Either way, the code stays thin and calls named functions from `src/`. All pipeline logic is plain functions independent of any interface, so the notebooks, scripts, tests and the dashboard share the same code. A small `tests/` folder checks coordinate handling on synthetic volumes.
- The finished project will later feed a conversational PDF report, a short article and an explainer video (made separately). Figures are saved as files so the report can reuse them.
- The challenge PDF is committed in `docs/`. Notebook outputs and derived figures may be committed; the data is de-identified hackathon data.
- Real scans and the public site (the user's decision, Phase 4): the public site's only example is the synthetic one (`example.py`), and no subject data goes onto it. The local five-minute demo (PR 4) may use real development scans. The challenge PDF sets no data-use terms either way; showing a real case on the site would need the organisers' (Toralis Labs) written OK first. Screenshots and recordings of the app on real development scans may be committed (the user's decision, 2026-12-08), as in the README (`docs/media/`), with the scan's file name replaced by a neutral label ("Case A"); the scan files themselves never.
- Files with a slightly non-orthonormal direction (rounding) are corrected on load, not excluded (see Data). Clearly non-rotational transforms still raise an error.
- Preprocessing (Phase 2) is part of the pipeline and runs on every scan, including new scans dropped into the dashboard. Preprocessed files written to disk are only a disposable, gitignored cache (for example `data/processed/`), never the new source data.
- Phase 4 scan-quality check: it stays silent when the scan looks normal. Otherwise it explains the problem in plain language at the top of the results (for example weak contrast, so vessels can't be told from tissue, and the render may be incomplete). Warnings never stop the run; only inputs that can't be run at all (unreadable file, mismatched grids, empty mask) stop with a message. It reuses Phase 1's fixed rules (`phase1.FLAG_CHECKS`), so no new thresholds are tuned.

## Repository layout

Claude Code does not see the chat project's files, so everything it needs lives in the repo or beside it.

- `CLAUDE.md` at the repo root holds this file.
- `docs/` holds the competition problem statement (Branchseed Challenge PDF). It is the source of truth for requirements.
- `data/` holds the scans: `data/train/` (25 subject folders) and `data/eval/` (5 evaluation cases with annotations).
- `data/` is listed in `.gitignore`. The raw scan, mask and annotation files are never committed or pushed to GitHub. Derived figures and notebook outputs are fine.
- `src/aorta_branch/`, `notebooks/`, `tests/`: code, as described under Decisions.

## CI

GitHub Actions (`.github/workflows/ci.yml`, spec in `docs/ci_plan.md`) checks every PR for breakage. It is not an evaluation and uses synthetic data only.

- CI must pass before a PR is ready for review; fix failures before asking for review.
- Never merge.
- Every PR description reports the local result of `uv run pytest -m realdata`, or "N/A: no pipeline change".
- Synthetic test volumes come from `src/aorta_branch/phantoms.py` (moved there from `tests/` in Phase 4 for the dashboard's example).
- No scans in the repo; figures are fine.

## Phase 1 – data analysis (complete: PRs 1–4 merged and reviewed)

The aim is to characterize how the 20 training scans differ, with measured evidence and clear figures that justify the Phase 2 preprocessing decisions. Phase 1 makes no preprocessing decisions itself.

### Area 1: Geometry

- Dimensions, voxel spacing and anisotropy (slice spacing ÷ in-plane spacing), to decide whether to resample to isotropic voxels.
- Physical field of view in mm and length of aorta covered, to show which branches each scan can contain.
- Orientation codes from the direction matrix, to decide whether to reorient.
- Whether qform and sform agree, and whether the image and mask grids match exactly.
- Voxels across a 2 mm branch at each case's spacing.

### Area 2: Intensity

- Raw value range, scaling factors and the fill value outside the scanned area.
- Lumen HU per patient (mean and spread inside a slightly eroded mask), to decide whether thresholds can be absolute or must be patient-relative.
- Noise estimate from a uniform tissue region, to decide on denoising.
- **Bone vs blood, kept simple for now:** histogram the voxels outside the mask within a few centimetres of the aorta and look for non-vessel structures as bright as blood. Do not attempt bone segmentation. Add dedicated bone handling in Phase 3 only if spurious branches appear.

### Area 3: Aorta mask

- Whether it is truly binary, its connected components, holes and volume.
- Diameter profile along the aorta, and whether the ends are flat crop planes (flat ends are not branch origins).
- Mask-to-lumen fit: HU just inside vs just outside the mask boundary, to detect under-segmentation.
- Surface staircasing, to decide on smoothing.

### Planned figures

1. Spacing and dimensions across cases.
2. Aortic coverage length per case, against typical branch heights.
3. Overlaid lumen HU distributions per case.
4. Mask-edge intensity profiles (HU vs distance from the mask surface).
5. Per-case slice gallery (axial, coronal, sagittal) with the mask outlined, as the visual "looks correct" check.
6. A summary table flagging outliers.

### Implementation approach (approved)

Modules `io.py`, `geometry.py`, `intensity.py`, `mask.py` and `plotting.py` in `src/aorta_branch/`, plus a small `phase1.py` that runs every measurement on every case and caches the tables (added in PR 3 to keep the notebook thin), and `notebooks/01_data_analysis.ipynb`, which walks through the three areas and writes a per-case CSV and the figures to `outputs/phase1/`. Python 3.12. Dependencies: SimpleITK, numpy, scipy, scikit-image, matplotlib, pandas, and nibabel (only to read qform and sform separately; SimpleITK stays the source of truth for coordinates). Dev: pytest, ruff, jupyterlab, ipykernel. A 3D library such as plotly is deferred to Phase 3.

### PR plan (approved)

Small PRs, one at a time, squash-merged; each next branch starts from the updated `main`, and each leaves `main` working.

1. `setup/repo-docs`: `CLAUDE.md`, `.gitignore`, challenge PDF.
2. `phase1/env-and-io`: `pyproject.toml`, `uv.lock`, `.python-version`, `io.py` (case discovery, loading, 19–23 exclusion with checksum guard, index↔mm helpers), tests, README setup instructions. Done when `uv sync` and `uv run pytest` pass on a fresh clone.
3. `phase1/analysis`: `geometry.py`, `intensity.py`, `mask.py`, `plotting.py`, notebook chapters 1–3, figures 1–5. Done when the notebook runs top to bottom.
4. `phase1/summary`: outlier summary table (figure 6), closing notebook section on implications for Phase 2, README results. Done when the user has reviewed the conclusions.

## Next steps

1. Phase 1 is complete: PRs 1–4 are merged. PR 4 added the figure 6 flag table (fixed, explained rules in `phase1.FLAG_CHECKS`; CNR < 3 is the only "problem" rule) and a closing notebook section giving the evidence and options for each Phase 2 question, with no recommendations by the user's choice.
2. CI is in place and fully green (PRs 5 and 6 merged; pyright has 0 errors). The repo is public. `main` is protected by the "Protect main" ruleset: PRs only, squash merge, no approval required (set to 0 so the user can merge from the GitHub mobile app), and all seven checks required (`checks`, both `test`, three `install`, `typecheck`).
3. Phase 1 has been reviewed, and the seven preprocessing questions are decided. **Phase 2 (preprocessing) is complete** once PR 4 is merged; it followed the locked spec in `docs/phase2_plan.md` (decisions, pipeline, config, tests and the four-PR plan). `configs/preprocess.yaml` is **frozen** (`version: 1`): Phase 3 builds on it as is, and any later change must be justified and raise the version. Never tune it on the held-out cases or on stress subjects 16, 18 and 24.
4. Phase 2 PR 1 (`phase2/preprocess-core`, merged as #7): config loader, `preprocess.py` pipeline and cache, tests. Agreed details: PyYAML is added as a runtime dependency; the "levels match Phase 1" check is an exact test on the raw (uncleaned) inputs for all 20 cases, plus an information-only report of how much the mask clean-up moves each case's levels; the Phase 2 handoff note stays local (the `*handoff*.md` ignore rule); and, amending decision 3 by the user's choice, every value ≤ −1500 HU counts as fill (not only −2048).
5. Phase 2 PR 2 (`phase2/denoisers`, merged as #8): Gaussian, bilateral, anisotropic diffusion (gradient version) and non-local means in `denoise.py`, with starting values in the config. Agreed limitation, documented and recorded per scan: on non-cubic voxels diffusion reaches further along longer sides (up to 13% here) and non-local means uses one patch size in voxels for all axes.
6. Phase 2 PR 3 (`phase2/notebook`, merged as #9): `notebooks/02_preprocessing.ipynb`, `phase2.py` helpers, Phase 2 figures in `plotting.py`, outputs in `outputs/phase2/`. **Checkpoint:** the user chooses the denoiser and its settings from `outputs/phase2/denoise_comparison/` and the settings sweep in `outputs/phase2/denoise_sweep/` (added by the user's choice: each method swept on subject 7 from `configs/denoise_sweep.yaml`; the comparison is not re-run afterwards). Inline notebook figures are JPEG at 80 dpi to stay under the 5 MB file limit.
7. Phase 2 PR 4 (`phase2/freeze`): the user chose **anisotropic diffusion, `sigma_mm` 1.5, `conductance` 0.5** by eye from the sweep on subject 7, and the config is frozen with it. The other methods' settings in the config are display-only (Gaussian 0.5 mm and bilateral 2 mm × 2 are the user's sweep preferences; non-local means keeps its starting values). The notebook is re-run with the frozen config, adds a contact sheet of all 20 preprocessed cases (`outputs/phase2/figures/fig8_contact_sheet.png`), and shows resampling (figures 6 and 7) without denoising so that step is seen on its own. The Phase 2 handoff stays local (`docs/phase2_handoff.md`).
8. Phase 2 PR 4 is merged (#10), so Phase 2 is complete. **Phase 3 (algorithm) follows `docs/phase3_plan.md`:** six methods (plain flood fill, two-step flood fill, wavefront, Frangi, OOF, wall scan) behind one interface with one shared finish, compared on synthetic aortas and by eye on the 17 normal training scans; PRs one at a time. The held-out test and the dashboard are planned after that.
9. Phase 3 PR 1 (`phase3/foundations`): synthetic branching aortas with known answers (`tests/phantoms.py`), cut-end detection (`ends.py`), the shared input and candidate format (`detect.py`), `configs/detect.yaml` (version 0, unfrozen) and figure 1 in `outputs/phase3/figures/` (`uv run python -m aorta_branch.phase3`). Merged as #11. Known limit: subject 25's upper end (aortic root) is only partly blocked.
10. Phase 3 PR 2 (`phase3/fills`, merged as #12): plain fill, two-step fill and wavefront (`fills.py`), scoring on synthetic aortas (`score.py`), settings sweeps (`configs/fill_sweep.yaml`) and `scripts/phase3_fills.py`. The user chose to compare settings before locking anything, so the values in `detect.yaml` are only starting values. **All settings, for every method, are picked together in PR 6**; PRs 3 and 4 only build methods. A bone blocker (plan, section 9) is built in PR 5 and tested on and off in PR 6. The sweep pictures from PR 2 predate `phase3/no-cutting`; PR 6 redoes them. Known limit: all three fills miss the 2 mm branch at 1.5 mm voxels.
11. Phase 3 PR 3 (`phase3/kernels`, merged as #13): Frangi and OOF (`kernels.py`), a registry of every method (`methods.py`) and `scripts/phase3_methods.py`. Both score tube shapes without the fills' cutoff; a lower threshold recovers the 2 mm branch at 1.5 mm voxels (PR 6 decides). Known weakness: bars along vertebra edges.
12. `phase3/no-cutting` (merged as #14, the user's decision): **no method cuts branches short or drops candidates.** All distance limits and the 5 mm length check are removed, so every method gets an equal chance; cutting, measuring and the size rules are post-processing, added in the final pipeline after a method is picked (plan, sections 2 and 6).
13. Phase 3 PR 4 (`phase3/wall-scan`, merged as #15): the wall scan (`wallscan.py`), the last of the six methods. Rays from the wall find branches, then it follows them by re-aiming (the user's choice).
14. Phase 3 PR 5 (`phase3/bone-blocker`, merged as #16): the bone blocker (`bone.py`), an optional step before any method, off by default (plan, section 12). It clears most of the spine for Frangi and OOF, and part of it for the others; it over-blocks on low-contrast scans.
15. **PR 6, the contest, is three PRs (the user's decisions, plan section "The contest"):** 6a (`phase3/sweep-tools`) builds only the tools and the 3D viewer; 6b (`phase3/round1`) runs each method's most important lever with the bone blocker off and on (46 settings), and the user keeps 2 or 3 finalists; 6c (`phase3/round2`) tunes the finalists in order (one track per cutoff for fills and the wall scan, small grids for settings that probably work together, one loop back), and the user picks the winner and every setting. The user looks at one method, one step and one scan at a time. PR 6a builds `contest.py`, `viewer.py` (plotly), `configs/contest.yaml` and `configs/picks.yaml`, makes the cutoff a detection setting (`cutoff_fraction`), and removes the old fill sweep (plan, section 13).
16. PR 6b (`phase3/round1`): round 1 ran (46 settings). The user's finalists, recorded in `configs/picks.yaml`: **wavefront** (max width 12 mm, blocker off), **Frangi** (threshold 0.2, blocker on) and **OOF** (threshold 0.3, blocker on). Plain, two-step and the wall scan are out. Revisit a candidate volume floor (about 8 µL) in PR 7.
17. PR 6c (`phase3/round2`): **winner: OOF, blocker 1.15, threshold 0.3** (the baseline for further tuning, next PR). Round 2 was **trimmed by the user's decision** to the questions round 1 left open, 18 runs in one sitting (plan, section 15): Frangi threshold 0.2/0.25/0.3 × blocker level 1.15/1.25/1.4; OOF 0.25/0.3 × the same levels; wavefront at cutoff 50/40/30% (max width 12 mm, blocker off), with max width and ballooning tuned only if a lower cutoff leaks. No skin sweep and no loop back. The user then picks the winner and its settings.
18. PR 6d (`phase3/oof-tuning`): tuning the winner, OOF, against the baseline (plan, section 16). Two new settings, off by default: `kernels.merge_touching` (join touching candidates; fixes a vessel beside the aorta split into several) and `bone_blocker.margin_mm` (also block a rim around bone). The blocker level may now be below 1. Round 3: baseline + blocker level 1.15/1.05/0.95 × margin 0/1.5/3 mm × threshold 0.25/0.3, pieces joined (19 runs). **Winner (the user's pick): OOF, blocker level 1.05, margin 1.5 mm, threshold 0.25, pieces joined**: the final OOF settings, frozen in PR 8. Next: PR 7 (finish: cut, measure, size rules; revisit the volume floor).
19. PR 7 (`phase3/finish`): the finish (`finish.py`: trace each candidate, extend its centre line back to the aorta for the ostium, seed 5 mm along, direction, radius at the seed from the area above half way to the vessel's own peak; drop under 5 mm followed, 2 mm across at the seed, or 8 µL in all, the user's choices) and the whole pipeline (`pipeline.py`, challenge JSON, `uv run python -m aorta_branch.pipeline CT MASK --out file`); settings are `detect.yaml` plus the round 3 pick until PR 8. Branch pages: measured part solid, the rest see-through, ostia, arrows; dropped candidates not shown (the user's choices). The 8 µL volume floor was added after the count in plan section 17 (the user's choice). Merged as #21.
20. PR 8 (`phase3/freeze`): `configs/detect.yaml` is **frozen** (version 1): the round 3 pick written in, plus a new `method: oof` line; the pipeline reads it alone (no more pick on top). The old starting values are kept unchanged in `configs/contest_start.yaml` (version 0), which the contest, the earlier method scripts and the method tests read, so the contest stays replayable. Results are byte-identical to PR 7. Merged as #22. Next: the one-time held-out test, then dashboard planning with the user.
21. Held-out test (`phase3/heldout`): the scoring rules are written in plan section 19 **before** the run (pairing closest ostia first, one to one, within **5 mm**, the user's choice; 10 mm as a second view; finding, ostium, seed, direction, radius, time and memory). The organisers' answers are drafts and incomplete (19 branches in 5 cases), so ours with no answer are "not in the reference" and precision is a lower bound. `evaluate.py` is tested on synthetic aortas only; `scripts/heldout.py` runs once (it refuses a second run without `--again`). Nothing is changed after the run. **Run once (the user approved the rules first):** 15 of 19 reference branches found at 5 mm (recall 0.79, precision ≥ 0.50, F1 0.61; 10 mm the same), ostium median 1.2 mm (worst 3.0), seeds 15/15 inside, direction median 14° (worst 28°), radius only checkable on 2 pairs, 2.5–11 s and ≤ 733 MB per case, fresh runs identical. Results in `outputs/heldout/` and plan section 19. Next: the user looks at the held-out pages (reference in red), then dashboard planning.
22. Phase 3 is complete. The user has looked at the held-out 3D pages. The algorithm is final: nothing after #23 changes detection or measurement, and later work must keep the development-set JSON byte-identical. Next: Phase 4, the dashboard.
23. Phase 4 plan agreed (`docs/phase4_plan.md`): a free Streamlit app on Streamlit Community Cloud in the clinical workstation layout. Upload a CT and mask (or try a synthetic example), run the frozen pipeline, then a four-panel view: 3D (measured part solid, the rest faint, draggable slice planes) and live axial, coronal and sagittal slices cut in the browser, with a findings panel (branch list, measurements, draft report, image quality). All interaction stays in one HTML component, with no Streamlit reruns. No subject data goes onto the site. PRs: `phase4/scene-export`, `phase4/app`, `phase4/case-summary`, `phase4/deploy-demo`. Each reports the byte-identical check against `outputs/phase3/finish/predictions/`.
24. Data privacy is Phase 5's job (the user's decision): the committed prediction JSONs (`outputs/phase3/finish/predictions/`, `outputs/heldout/predictions/`) and any other subject-derived files are reviewed there. Phase 4 keeps them, since the byte-identical check compares against them.
25. PR 2b (`phase4/app-viewer`, merged as #27): the results view (3D, live slices, findings). Added at the user's request: a **light mode** (sun / moon button; header, toolbar, findings, New scan panel and 3D view follow it; the CT panels and cross-section stay black; colours in `dashboard.CHROME` and DESIGN.md) and stronger branch colours. PR 3 (`phase4/case-summary`): image quality (`quality.py`, Phase 1's rules unchanged), the draft report and JSON / CSV / Report (.txt) downloads (`report.py`), the status bar. The grainy-scan note and the size guards (voxel-count check on arrival, upload cap) are in PR 4, set from one measurement of memory and run time on the 20 development scans (the user's decision).
26. PR 4 (`phase4/deploy-demo`, merged as #29): memory and run time measured on the 20 development scans (`resources.py`, `scripts/measure_runs.py`; per-subject results local, summary in `docs/phase4_plan.md` section 10). Limits: 60 million voxels from the header before any voxel is read, 25 million after cropping and resampling (checked from the mask before preparing), 128 MB per uploaded file. The grainy-scan note is dropped (noise does not predict run time). One run at a time is not enforced (the user's call: two heavy runs at once are unlikely).
27. Deployed at **https://aorta-branch.streamlit.app/** from `main` (Community Cloud reads `uv.lock`; Python 3.12). Limits confirmed there (largest file 30.5 s, heaviest scan 54.7 s, no crash). #30 fixed speckle on iPhones: Safari adds noise to canvas reads, so `slicer.js` reads the atlas PNGs itself (`readPng`). PR `phase4/deploy-check`: the README tells the whole project's story with the phases' figures and app media in `docs/media/` (a still in dark and light mode, three GIFs recorded in headless Chrome on subject 2 shown as "Case A"). Demo material is figures only; the presentation, article and portfolio are made in another project.
28. **Phase 4 is complete** once `phase4/deploy-check` is merged. Next: Phase 5 (release), which includes the data-privacy review of committed subject-derived files (item 24) and whether the duplicate training folders 19–23 are still needed. The image-quality word "Check" (the middle level) became "Limited" in Phase 5 (D6).
29. Phase 4 complete; Phase 5 plan agreed (`docs/phase5_plan.md`): privacy review, duplicate folders, the quality label, a cleanup review against a ten-point checklist, packaging, then the write-up and release. Decisions D1–D11 are recorded in plan section 14 (2026-12-08): keep all published data and figures, delete the duplicate folders, "Limited", remove the losing methods, no `run.py`, MIT.
30. Phase 5 cleanup-pipeline: the losing methods are gone (`fills.py`, `wallscan.py`, Frangi, `methods.py`), and so are `configs/contest_start.yaml` and `configs/picks.yaml`. `configs/detect.yaml` is **version 2**: the same values OOF reads, with the losers' settings and the `method` line removed and `skin_mm` moved under `kernels`. `cutoff_fraction` stays: OOF uses it to place each candidate's start. Tests written for the contest's starting values use `config.CONTEST_START` (those values as changes to the frozen config).
31. Phase 5 cleanup-last (#40): one pairing rule (`score.score` uses `evaluate.pair`), the CI smoke test written once, current-code wording says OOF. Left by the user's choice: test helpers stay in the package; the `st.components.v1.html` deprecation is a documented limitation (switch to `st.iframe` before upgrading Streamlit).
32. **Phase 5 is complete** once `phase5/write-up` is merged: `docs/method.md` (problem, data, preparation, method, validation in three tiers, run time, limitations, reproducing), the final README (D10 origin line, "Research use only. Not for diagnostic use.", output format, cleanup summary, licence and credits) and the MIT `LICENSE`. Release steps are the user's: tag `v1.0.0`, publish the GitHub Release, reboot the Streamlit app; then check the live app's synthetic example reaches the results view.
