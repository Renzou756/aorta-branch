# Cleanup review

The Phase 5 review of the whole repository (plan: `docs/phase5_plan.md`, section 7). It also
serves every later PR: before opening one, review the code it touched against the checklist
below, fix what you find, and list anything left in the PR description.

## The checklist (equal weight)

| # | Look for |
|---|---|
| 1 | **Dead code and scaffolding**: unused functions and modules, debug prints, commented-out code, finished TODOs, experiments left behind |
| 2 | **Stale files and docs**: files nothing uses; text that describes code that has since changed |
| 3 | **Type errors**: pyright at zero errors in `basic` mode on `src/` and `app/` |
| 4 | **Logic in the wrong place**: logic in the app page, scripts, notebooks or JS that belongs in `src/` |
| 5 | **Duplication**: the same idea written twice |
| 6 | **Hard-to-read code**: several jobs in one function, deep nesting, throwaway variables, unclear names or numbers |
| 7 | **Unchecked input**: outside input used before it is checked, or failing with an unclear message |
| 8 | **Unhandled cases**: every value a status can take, handled everywhere |
| 9 | **Data safety**: uploads deleted on every path, visitors kept apart, nothing subject-derived in logs or new files, no secrets |
| 10 | **Comments and docstrings**: stale, unnecessary or wordy; or missing where a choice needs a reason |

## Rules

- **Do not touch** anything that could change a byte of the pipeline's output, change
  coordinate handling, weaken the held-out, scan or privacy guards, or break a notebook, the
  held-out script, `check_unchanged.py` or the app.
- Search the whole repository (notebooks, configs, scripts, HTML and JS) before calling
  anything unused.
- Notebooks are not re-run here: a notebook fix is text-only or marked "needs a local re-run".
- Signal, not noise: taste is not a finding; clearly easier to read is.
- The frozen pipeline changes only where the byte-identical check proves the output unchanged.
- Behaviour never changes. A function reworked without a test that would catch a change gets
  one first.

## How this review was done (2026-12-09)

**Read in full:** `README.md`, `pyproject.toml`, `.pre-commit-config.yaml`,
`.streamlit/config.toml`, `.github/workflows/ci.yml`, `scripts/check_repo.py`,
`scripts/check_unchanged.py`, `app/streamlit_app.py`, `dashboard.py`, `methods.py`, the
headers and definitions of every other module.

**Checked by search across the repository:** names used only where they are defined; every
importer of the methods D7 removes; duplicated helper names; TODOs, debug prints,
commented-out code and history notes in comments; JS functions referenced once; pyright on
`src/` and `app/` (0 errors).

**Not read line by line:** the bodies of `plotting.py`, `preprocess.py`, `finish.py`,
`ends.py`, `kernels.py` and the three JS files. Readability findings (item 6) there are left
to the PR that touches each file, under the standing rule above.

## Findings

Risk: **low** = docs, or code nothing else imports; **medium** = code with tests around it;
**high** = near a "do not touch" rule.

### `phase5/cleanup-docs`

| ID | Where | What and why | Fixed when | Risk | Status |
|---|---|---|---|---|---|
| REPO-2-1 | `pyproject.toml` (`[tool.pyright]` comment), `ci.yml` (typecheck comment), `docs/ci_plan.md` (lines 78, 119) | All say `typecheck` is not a required check. It is: the "Protect main" ruleset requires all seven checks. | No file says typecheck is optional. | low | fixed in #35 |
| REPO-3-1 | `pyproject.toml` `include = ["src"]`, `ci.yml` `pyright src/` | `app/` is never type-checked in CI. It has 0 errors today, so this only stops future drift. | pyright covers `src/` and `app/` in CI, at 0 errors. | low | fixed in #35 |
| REPO-2-2 | `docs/ci_plan.md` (lines 76, 179, 240) | Says the phantoms live in `tests/phantoms.py`; they moved to `src/aorta_branch/phantoms.py` in Phase 4. | `ci_plan.md` names the current location. | low | fixed in #35 |
| REPO-1-1 | `ci.yml` install job, two `if [ -f run.py ]` lines | `run.py` will not exist (D8), so both lines are dead. | No `run.py` branch in CI. | low | fixed in #35 |
| REPO-2-3 | `docs/` | Nothing marks the phase plans as historical records, so a reader can take an old plan for the current spec. | `docs/README.md` indexes every document and says which are records. | low | fixed in #35 |
| REPO-2-4 | `README.md`, "Data" | Doesn't say that training folders 19–23 copy the held-out cases and are excluded in code (plan, section 5.2), nor the README data note left from the privacy review (D1–D4). | One line on the duplicates, one short note on what the repository publishes. | low | fixed in #35 |
| REPO-2-5 | `.gitignore` | The local `.claude/` folder (editor settings) is untracked but not ignored, so it shows in every `git status`. | `.claude/` is ignored. | low | fixed in #35 |
| REPO-10-1 | `.streamlit/config.toml` ("Set in Phase 4 PR 4"), `resources.py` line 1 ("Phase 4, PR 4"), `scripts/phase3_finish.py` line 1 ("PR 7"), `config.py` line 11 ("Phase 3 PR 8"), `scripts/phase3_bone.py` line 6 ("PR 6") | Notes about which PR wrote the code; they age and say nothing about what the code does. A pointer to a plan section is kept where it gives the reason. | No comment or docstring names the PR that wrote it. | low | fixed in #35, except `scripts/phase3_bone.py` (deleted in cleanup-analysis) |

### `phase5/cleanup-app`

| ID | Where | What and why | Fixed when | Risk | Status |
|---|---|---|---|---|---|
| APP-8-1 | `quality.Quality.level`, `static/app.js` line 132 | A scan whose quality could not be measured reads "Not measured", but its level is "ok", so the page styles it green like "Adequate". A real unhandled case. | "Not measured" is never styled as good; a test covers it. | medium | fixed in cleanup-app |
| APP-9-1 | `app/streamlit_app.py` `PRIVACY` | Says files are "deleted when the run ends". The temporary files are deleted at once, but after an input error the uploads stay in the upload boxes (in memory) until the visitor changes them or leaves, and every run stays in memory for the visit. | The sentence matches what happens, or uploads are also released after an error. | low | fixed in cleanup-app |
| APP-5-1 | `io.grid_mismatches`, `dashboard.check_pair`, `scene._same_grid` | The "same grid?" check is written three times, with different tolerances. | `dashboard` and `scene` call `io.grid_mismatches` (tolerances passed explicitly where they differ); `io` itself is unchanged. | medium | fixed in cleanup-app |
| APP-1-1 | `dashboard.py` (`words` names re-exported with `noqa: F401`), `resources.py` (`HeaderGrid`, `read_header` aliases) | Re-exports kept only so tests can write `dashboard.course_words` or `resources.read_header`. | Tests import from `words` and `io`; the aliases are gone. | low | fixed in cleanup-app |
| APP-1-2 | `scene.write_scene` | Nothing but its own test calls it. The app builds pages in memory. | Removed with its test, unless a reason to keep it is written beside it. | low | fixed in cleanup-app |
| APP-5-2 | `quality.MARGIN_MM` | Copies the 35 mm default of `phase1.analyze_case` by hand. If one changes, quality would quietly stop matching Phase 1. | `quality` reads Phase 1's value. | low | fixed in cleanup-app |

### `phase5/cleanup-analysis`

| ID | Where | What and why | Fixed when | Risk | Status |
|---|---|---|---|---|---|
| ANALYSIS-1-1 | `contest.py`, `score.py`, `phase3.py`, `scripts/contest.py`, `scripts/phase3_methods.py`, `scripts/phase3_bone.py`, `scripts/phantom_inputs.py`, `configs/contest.yaml`, `configs/contest_start.yaml`, `configs/picks.yaml`, `tests/test_contest.py` | The contest tools (D7). **Kept code that imports them:** `scripts/heldout.py` and `scripts/phase3_finish.py` take `DEFAULT_CACHE_DIR` from `contest` and `DEFAULT_OUTPUT_DIR`, `LOW_CONTRAST_CNR` from `phase3`; `tests/test_bone.py` uses `phase3.with_settings` and `score.score`; `tests/test_real_data_ends.py` uses `phase3.build_inputs`. Those move first. The committed contest outputs (`outputs/phase3/contest/`, `methods/`, `bone_blocker/`, `figures/`) stay as the record. | None of these files exist; every kept script and test runs; the README's "Reproducing" list names only scripts that exist and links the last commit that has the contest. | medium | fixed in cleanup-analysis, except: `score.py` stays (trimmed), since the OOF and bone tests score on synthetic aortas with it; `contest_start.yaml` and `picks.yaml` go in cleanup-pipeline, with the tests that read them and the `detect.yaml` comment that names them (done there: the tests use `config.CONTEST_START`, the start values as changes to the frozen config) |
| ANALYSIS-4-1 | `viewer.surface` (used by `scene.py`), `viewer.write_branch_page`, `write_index` (used by `phase3_finish.py`, `heldout.py`) | The live app's meshes come from the contest viewer (plan, D7). | Mesh code lives in `scene.py` (or a small mesh module); `viewer.py` holds only the branch pages; the contest page code is gone. | medium | fixed in cleanup-analysis |
| ANALYSIS-1-2 | `plotting.plot_candidate_grid`, `plotting.plot_bone` | Used only by `phase3.py`, so dead after ANALYSIS-1-1. | Removed. | low | fixed in cleanup-analysis |
| ANALYSIS-2-1 | `plotting.py` | Its docstring says "Phase 1 and Phase 2" but it serves Phases 1–4, in 1,405 lines. | Split by phase into a `plotting` package, with `plotting` re-exporting every old name, so the notebooks need no change or re-run. | medium | fixed in cleanup-analysis |
| ANALYSIS-1-3 | `phase1.worst_level` | Used only by its own test; not by the notebook or the app. | Removed, or used. | low | fixed in cleanup-analysis |
| ANALYSIS-5-1 | `phase3.LOW_CONTRAST_CNR = 3.0` | Copies Phase 1's contrast-to-noise rule (`FLAG_CHECKS`, CNR under 3) by hand. It moves anyway under ANALYSIS-1-1. | `phase3_finish.py` reads the threshold from `phase1.FLAG_CHECKS`. | low | fixed in cleanup-analysis |

### `phase5/cleanup-pipeline`

| ID | Where | What and why | Fixed when | Risk | Status |
|---|---|---|---|---|---|
| PIPELINE-1-1 | `fills.py`, `wallscan.py`, `kernels.frangi*`, `methods.py`, `config.py`, `configs/detect.yaml`, `detect.py`, `tests/test_fills.py`, `tests/test_wallscan.py`, Frangi tests in `tests/test_kernels.py` and `tests/test_finish.py` | The losing methods (D7). OOF first takes `fills.candidates_from_paint` and `fills.skin_mm` (its value unchanged) and `pipeline.py` calls `kernels.oof` directly. Then the settings only losers read go: `cutoff_fraction`, `fills.two_step`, `fills.wavefront`, Frangi's threshold, `wall_scan`; with them, any `DetectInput` member only the fills used (`travel_mm`, `bright`, `travel_distance`, `with_cutoff`), each checked by search first. `detect.yaml` is a frozen file, so its `version` rises to 2 with the reason written in it. | The losers' code and settings are gone; every value OOF reads is unchanged; the byte-identical check passes on all 20 cases. | high | fixed in cleanup-pipeline, except: `cutoff_fraction` and `travel_mm`, `bright`, `travel_distance`, `with_cutoff` stay, because the search found OOF reads them: each candidate's start is placed where its way back to the wall through voxels above the cutoff is shortest. `method` went too (the pipeline runs OOF only), and the fills-only branch of `candidates_from_paint` (no `gap_mm`) |
| PIPELINE-5-1 | `ends._unit`, `evaluate._unit`, `scene._unit`, `wallscan._unit` | One unit-vector helper written four times (the `wallscan` copy goes with PIPELINE-1-1). | One shared helper; byte-identical check passes. | medium | fixed in cleanup-pipeline (`io.unit`, which keeps float32 as float32, as the copies did) |
| PIPELINE-5-2 | `pipeline.peak_memory_mb`, `resources.peak_mb` | Peak memory measured twice, with the same platform branches. | One function, used by both. | low | fixed in cleanup-pipeline (`resources.peak_mb`, used by the pipeline) |
| PIPELINE-5-3 | `io._sha256`, `preprocess._sha256` | The same file hash twice. `preprocess` uses it only for its cache key. | `preprocess` uses `io`'s; the cache key is unchanged (test). | medium | fixed in cleanup-pipeline (`io.sha256`) |
| PIPELINE-10-1 | `denoise.py` docstring, lines 16–17 | "Until then the config selects `none`" is wrong: the frozen config selects anisotropic diffusion. | The docstring names the frozen choice. | low | fixed in cleanup-pipeline |

### `TESTS` (each lands with the PR of the code it tests)

| ID | Where | What and why | Fixed when | Risk | Status |
|---|---|---|---|---|---|
| TESTS-8-1 | `tests/test_real_data.py::test_excluded_subjects_really_duplicate_eval` | Fails, instead of skipping, now that training folders 19–23 are deleted (D5). Lands in `cleanup-docs`. | It skips when the folders are absent; `pytest -m realdata` passes. | low | fixed in #35 |
| TESTS-1-1 | `tests/phantoms.py` | A 12-line shim re-exporting `aorta_branch.phantoms`. Lands in `cleanup-app`. | Tests import `aorta_branch.phantoms` directly and the shim is gone, or it stays with a stated reason. | low | fixed in cleanup-app |

## Last round: Phase 5's own changes (2026-12-09)

Everything Phase 5 changed in code (#34–#39: `src/`, `app/`, `scripts/`, `tests/`, `configs/`,
CI), reviewed with the same checklist (plan, section 7.5). Fixes land in `phase5/cleanup-last`.

| ID | Where | What and why | Fixed when | Risk | Status |
|---|---|---|---|---|---|
| LAST-5-1 | `score.match`, `evaluate.pair` | Two one-to-one pairings of points within a distance. "Looked at and not raised" below dropped this because `score.py` was to go with ANALYSIS-1-1, but it stayed (the OOF and bone tests use it). `score.match` uses an optimal assignment, `evaluate.pair` closest first. | `score.score` counts with `evaluate.pair` and `score.match` is gone; every test that uses `score` passes unchanged. | medium | fixed (`score.score` counts with `evaluate.pair`; `match` and the SciPy assignment are gone; tests unchanged and passing) |
| LAST-5-2 | `.github/workflows/ci.yml`, `install` job | The end-to-end run (write, the README's run command, check) is written twice: once for macOS and Windows, once inside Linux's no-network sandbox. | Written once (one env value both steps run); CI green on all three systems. | low | fixed (the `SMOKE` env value; both steps run it, Linux inside the sandbox) |
| LAST-2-1 | `detect.build_input` ("what the methods need"), `finish.py` line 9 ("methods' candidates"), `bone.py` line 50 ("methods can follow"), README layout table ("pipeline, methods, dashboard data") | Text written when there were six methods; there is one now. | Each says OOF or "the method". | low | fixed (history in the README story and the plans untouched) |
| LAST-10-1 | `resources.py` module docstring | Says the app never uses the module and that measuring needs `psutil`; since #38 the pipeline's command line calls `resources.peak_mb`, which works without `psutil` (it reports nothing on Windows then). | The docstring says who uses what, and what needs `psutil`. | low | fixed |
| LAST-4-1 | `config.with_settings`, `config.CONTEST_START`, `score.py` | Code in the package that only tests use. Same pattern as `phantoms.py` (tests and the example share it), and tests import only from the package; a separate test-helper module would need an import path set up for `tests/`. | Recommended: won't fix; the docstrings say they serve the tests. | low | won't fix (the user's decision) |
| LAST-2-2 | `app/streamlit_app.py` (`streamlit.components.v1.html`); found in passing, not a Phase 5 change | Streamlit logs that `st.components.v1.html` "will be removed after 2026-06-01" and to use `st.iframe`. That date has passed. The locked Streamlit still has it, so the app works, but a Streamlit upgrade may remove the one component the whole results view runs in. | Recommended: not changed before release (moving the app's only component is a risk with no gain on the locked version); listed in the write-up's limitations as maintenance to do before upgrading Streamlit. | — | won't fix now (the user's decision); goes in the write-up's limitations |

## Looked at and not raised

- **Leftovers:** no TODOs, debug prints or commented-out code in `src/`, `scripts/` or `app/`.
- **JS:** every function in `app.js`, `viewer.js` and `slicer.js` is called somewhere.
- **Type errors:** pyright reports 0 errors on `src/` and `app/`, so item 3 is only REPO-3-1.
- **Upload temp files:** they are deleted on every path, errors included (`TemporaryDirectory`).
- **Secrets:** none in the repository.
- **`phantoms.py` helpers used only by tests** (`add_sphere`, `add_region`, `sphere_mask`,
  `FILL_VALUE_HU`): test support by design, not dead code.
- **`scene.read_atlas`** (used only by tests): the reference decoder the JS is tested against.
- **`contest.record_pick` / `record_finalists`** (used only by tests): removed with
  ANALYSIS-1-1, so not raised separately.
- **`score.match` and `evaluate.pair`**, two closest-first pairings: `score.py` goes with
  ANALYSIS-1-1.
- **The `typecheck` required-check step** in the plan (section 7.5): already done on GitHub;
  no settings change is needed from the user.
