# aorta-branch: CI plan (PR 0)

This file is the agreed specification for continuous integration. Every decision below was
made in the planning chat and is **locked**. Do not revisit it. If something in the repo makes
a decision impossible or clearly wrong, stop and ask instead of improvising.

Repo context: `aorta-branch` on GitHub. Phase 1 is complete on `main`. Phase 2 is planned in
`docs/phase2_plan.md` and has **not started**: this PR lands first, so every Phase 2 PR is
checked by CI. Tooling: uv, ruff, pytest. Library code in `src/aorta_branch/`.

---

## 1. Goal

CI catches breakage. On every PR it answers one question: **did this change break something
that used to work?**

CI is **not** an evaluation. It never computes accuracy, never scores against annotations, and
never claims the method is correct. Measuring how well the method works is done locally, on
real scans, in Phase 3. Do not write CI output, test names, comments or PR text that suggest
otherwise.

---

## 2. Hard rules

1. **No patient scans in the repo, ever.** Not in a commit, not in a test, not as a fixture.
   Figures rendered from scans (PNGs, notebook outputs) are allowed.
2. **CI uses synthetic data only.** Tests that need real scans are marked `realdata` and are
   run locally, never in CI.
3. **Never open the held-out cases.** Subjects 19–23 stay excluded by the existing checksum
   guard.
4. **Do not change repository settings** (visibility, branch protection, secrets). The user
   does these. Write the steps in the PR description instead.
5. **Do not rewrite git history.** If the history audit (section 3) finds anything, stop and
   report it.
6. **Flag every new dependency** in the PR description and say why it's needed. Development
   dependencies only; this PR adds nothing to runtime dependencies.
7. Workflow: one branch (`ci/setup`), created from `main`. Run all checks locally before
   opening the PR. **After opening the PR, wait for CI. If it fails, fix it. When it passes,
   stop and ask for review. Never merge.**

---

## 3. Before anything else: history audit

The user will make the repo **public** after this PR. Making it public exposes the whole git
history, including files that were committed and later deleted. CI cannot check that, so do
it once, by hand, before writing any code:

```bash
# any scan file ever committed, on any branch
git log --all --name-only --format= | sort -u \
  | grep -Ei '\.(nii|nii\.gz|nrrd|mha|mhd|dcm)$'

# any file over 5 MB ever committed
git rev-list --objects --all \
  | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' \
  | awk '$1=="blob" && $2>5000000'
```

- If both print nothing: record "history audit clean" in the PR description and continue.
- If either prints anything: **stop**. Report the files and commits to the user. Do not
  rewrite history and do not continue until told to.

---

## 4. Locked decisions

| # | Topic | Decision |
|---|---|---|
| 1 | Platform | GitHub Actions, one workflow file: `.github/workflows/ci.yml`. |
| 2 | Visibility | Repo becomes public after this PR (user does it). Standard runners are free, and branch protection is available. |
| 3 | Triggers | `pull_request`, `push` to `main`, and `workflow_dispatch` (manual). No scheduled runs. |
| 4 | Real data | Never in CI. Tests that need `data/` carry the `realdata` marker. CI runs `pytest -m "not realdata"` explicitly; it does not rely on tests skipping themselves. |
| 5 | Synthetic data | A phantom generator, first in `tests/phantoms.py`; since Phase 4 in **`src/aorta_branch/phantoms.py`** (the dashboard's example uses it too); tests import it as `aorta_branch.phantoms`. |
| 6 | Python versions | Read `requires-python` from `pyproject.toml`. Test on the **lowest** and **newest** supported minor versions. If `requires-python` has no upper bound, use the newest stable Python that SimpleITK publishes wheels for. State the chosen versions in the PR. |
| 7 | Type checking | pyright, in its own job. Originally reporting only; **a required check since Phase 4** (the "Protect main" ruleset). It covers `src/` and `app/`. Do not use `continue-on-error`: a failure must show as a red X. |
| 8 | Judge install path | A `requirements.txt` exported from `uv.lock`, checked for drift in CI. A clean-install job follows the README's setup command with plain pip on Linux, macOS and Windows. The Linux run has **no network** while the program runs. |
| 9 | Scan guard | CI and a local pre-commit hook fail if any tracked file has a medical-image extension or is larger than **5 MB**. |
| 10 | Rule checks | A test that the held-out guard rejects listed files, and a check that library code contains no hard-coded case IDs. |
| 11 | Notebooks | Rendered outputs stay committed. CI lints them with ruff and checks they were executed top to bottom without errors. CI does **not** execute them (that needs data). |
| 12 | Coverage | pytest-cov. Printed in the job summary. No minimum, no external service. |
| 13 | Dependabot | Not now. |
| 14 | Merging | Claude Code never merges. The user enables branch protection on `main` after merge (steps in the PR description). |

---

## 5. Workflow `.github/workflows/ci.yml`

Settings for the whole workflow:

- `permissions: contents: read`
- `concurrency`: group by workflow and ref; `cancel-in-progress: true` for pull requests.
- `timeout-minutes: 15` on every job.
- uv installed with `astral-sh/setup-uv`, cache enabled. Pin actions to a major-version tag.
- Every `uv` command uses the lockfile (`uv sync --locked`, `uv run --locked` or equivalent),
  so an out-of-date `uv.lock` fails CI.

### Job `checks` (Linux, required)

1. `uv sync --locked`
2. `uv run ruff check .`
3. `uv run ruff format --check .`
4. Scan guard: `uv run python scripts/check_repo.py scans`
5. Rule checks: `uv run python scripts/check_repo.py rules`
6. Notebook check: `uv run python scripts/check_repo.py notebooks`
7. Requirements drift: regenerate `requirements.txt` from `uv.lock` with the same command
   used to create it, then `git diff --exit-code requirements.txt`. On failure, print the
   command to fix it.

### Job `test` (Linux, matrix over the two Python versions, required)

1. `uv sync --locked` with the matrix Python.
2. `uv run pytest -m "not realdata" --strict-markers --cov=aorta_branch --cov-report=term`
3. Append the coverage table and the count of deselected `realdata` tests to
   `$GITHUB_STEP_SUMMARY`, so it is visible that those tests did not run.

### Job `typecheck` (Linux, newest Python, required)

1. `uv sync --locked`
2. `uv run pyright` (paths from `[tool.pyright]`: `src/` and `app/`)

Set pyright to `basic` mode in `pyproject.toml`. Do not fix type errors in existing code in
this PR; list how many there are in the PR description.

### Job `install` (matrix: ubuntu, macos, windows; lowest supported Python; required)

Simulates a judge on a fresh machine. Does **not** use uv.

1. `actions/setup-python` with the lowest supported version. Fresh virtual environment.
2. Run the README's setup command **exactly as written** (it must be plain pip).
3. Smoke test: `python -c "import aorta_branch"`. Then end to end (Phase 5): write a synthetic
   aorta (`scripts/clean_machine.py write`), run the README's run command on it word for word,
   and check the JSON (`scripts/clean_machine.py check`: every required field, every drawn
   branch found, nothing else, so the cut ends are not reported).
4. **Linux only:** run step 3 with networking disabled, for example
   `sudo unshare -n -- sudo -u "$USER" env "PATH=$PATH" python ...`. Before the smoke test,
   inside the same no-network command, prove the network is really off (an attempted
   connection to any external host must fail). If that proof passes, the job must fail,
   not silently succeed.

If the README's setup command cannot make `import aorta_branch` work with plain pip (for
example, because the package itself is not installed by it), fix it so one command works.
For example, the exported `requirements.txt` may include the project itself. Update the
README to match, and say what you changed in the PR.

---

## 6. `scripts/check_repo.py`

One small script with three subcommands. Standard library only, so it runs before anything
is installed. Each subcommand prints every problem it finds (not just the first) and exits
non-zero if there are any.

**`scans`**
- Lists tracked files with `git ls-files`.
- Fails on extensions `.nii`, `.nii.gz`, `.nrrd`, `.mha`, `.mhd`, `.dcm` (case-insensitive),
  anywhere in the repo.
- Fails on any tracked file larger than 5 MB (5,000,000 bytes).
- No allowlist. Changing the limit or the extensions means editing this script in a reviewed
  PR.

**`rules`**
- Searches `src/` for hard-coded case identifiers: patterns such as `subject\d+`,
  `case_id\s*==`, `case_id\s*in\s*[\[\(\{]`. Report file and line.
- Does not search `notebooks/`, `tests/` or `docs/`, where listing cases is allowed.
- If the existing code fails this check, stop and report it instead of rewriting library
  logic.

**`notebooks`**
- For every `.ipynb` under `notebooks/`, using `json` from the standard library:
  - every non-empty code cell has an `execution_count`;
  - the counts are `1, 2, 3, ...` in cell order (the notebook was run top to bottom once);
  - no output has `output_type == "error"`.
- If an existing notebook fails, **do not re-execute it** (that needs data). Stop and report
  which notebook and which cells, so the user can re-run it locally.

---

## 7. The phantoms (now `src/aorta_branch/phantoms.py`)

Builds synthetic CT volumes and masks with known geometry, for tests. Everything is
specified in **physical millimetres**, never voxels, so the same shape can be drawn on any
grid.

Required building blocks:

- `make_grid(size, spacing, origin, direction, fill_hu)`: an empty `sitk.Image` (float32)
  with any spacing (including non-cubic) and any direction (including a tilt, for example
  4.4° about one axis).
- `add_sphere(image, centre_mm, radius_mm, value_hu)`
- `add_cylinder(image, start_mm, end_mm, radius_mm, value_hu)`: a straight tube between two
  physical points. This is enough for an aorta and its branches.
- `add_region(image, index_box, value)`: write a raw value into a voxel box. Used for the
  −2048 fill border.
- `add_noise(image, sd_hu, seed)`: Gaussian noise, deterministic for a given seed.
- Matching mask builders (uint8, same grid) for the sphere and cylinder.
- A helper to write an image to `tmp_path` as `.nii` or `.nii.gz`.

Shapes are drawn by computing each voxel's physical position with the image's own spacing,
origin and direction, so a tilted grid is handled correctly.

Tests for the generator itself (`tests/test_phantoms.py`):

- A sphere drawn on a tilted, non-cubic grid has its intensity-weighted centre at the
  requested physical point (within 0.1 mm at fine spacing).
- A sphere's voxel volume is within 2% of `4/3 π r³` at fine spacing.
- Same seed gives identical noise; different seeds differ.

Phase 2 tests use these building blocks. Do not add branch-finding scenarios now; Phase 3
adds those (section 10).

---

## 8. Tests added in this PR

- **`realdata` marker:** registered in `pyproject.toml` (`[tool.pytest.ini_options]`
  `markers`), with `--strict-markers` on. Every existing test that reads from `data/` or
  `outputs/phase1/` gets the marker. List them in the PR description.
- **Held-out guard:** a test (no real data) that the loader refuses a file whose checksum is
  on the excluded list. Use a small synthetic file and patch the list to include its hash.
  Also check that the list is non-empty and has five entries.
- **Phantom tests:** as in section 7.

---

## 9. Other files in this PR

- **`requirements.txt`**: runtime dependencies only, exported from `uv.lock`. Put the exact
  regeneration command as a comment at the top.
- **`.pre-commit-config.yaml`**: ruff (check and format) and a local hook running
  `python scripts/check_repo.py scans`. Mirrors CI; CI stays the source of truth.
- **`pyproject.toml`**: dev dependencies `pytest-cov`, `pyright`, `pre-commit` (flag each);
  the pytest marker; pyright `basic` config.
- **`docs/ci_plan.md`**: this file.
- **`CLAUDE.md`**: add a short "CI" section:
  - CI must pass before a PR is ready for review; fix failures before asking for review.
  - Never merge.
  - Every PR description reports the local result of `uv run pytest -m realdata`, or
    "N/A: no pipeline change".
  - Synthetic test volumes come from `src/aorta_branch/phantoms.py`.
  - No scans in the repo; figures are fine.
- **`README.md`**: a CI status badge, and a "Development" section with the local commands
  (`uv sync`, `uv run pytest -m "not realdata"`, `uv run pytest -m realdata`,
  `pre-commit install`).

---

## 10. Deferred to Phase 3 (do not implement now)

Phase 5 added this as the end-to-end step of the `install` job (step 3), with no `run.py`
(D8); an empty `daughters` list and identical repeated runs are covered by the tests. These are
pass/fail checks that the program still works, not accuracy measurements:

- the output JSON is valid against the challenge's required fields and units;
- an image with no branches returns an empty `daughters` list;
- the flat cut end of the mask is not reported as a branch;
- running twice on the same input gives identical output.

Also deferred: accuracy on the development set (local only, real data), runtime and memory
budgets, publishing the 3D viewer, and making pyright a required check before shipping.

---

## 11. PR description (required content)

- Summary, and the history audit result (section 3).
- The Python versions chosen and why.
- New dependencies, each with a reason.
- The tests that received the `realdata` marker.
- Number of pyright errors in existing code (not fixed in this PR).
- Any existing notebook or library code that failed a check, if you stopped on it.
- **Steps for the user after merge:**
  1. Make the repo public (Settings → General → Danger Zone → Change visibility).
  2. Protect `main` (Settings → Branches, or Rules → Rulesets): require a pull request with
     one approval, and require these status checks to pass: `checks`, both `test` jobs, and
     the three `install` jobs. Do **not** require `typecheck`.
  3. Run `pre-commit install` once locally.

**Done when**
- [ ] History audit clean, or reported and the user has said to continue.
- [ ] All CI jobs pass on the PR, except `typecheck`, which may fail.
- [ ] `uv run pytest -m realdata` passes locally with `data/` present (report the result).
- [ ] Locally, adding a dummy `.nii` file is blocked by the pre-commit hook and by
      `scripts/check_repo.py scans`.
- [ ] **Stop and wait for review.** Do not start Phase 2 PR 1 until told to.
