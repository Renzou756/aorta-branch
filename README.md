# aorta-branch

[![CI](https://github.com/Renzou756/aorta-branch/actions/workflows/ci.yml/badge.svg)](https://github.com/Renzou756/aorta-branch/actions/workflows/ci.yml)

Finds every branch leaving the aorta in a CT scan and measures it: where each branch starts (its ostium, in physical millimetres) and how wide it is. The input is a CT scan plus a binary aorta mask. The method is classical image analysis, with no machine learning, because there are no branch labels to learn from.

This started as a hackathon entry (Branchseed Challenge, fourth place) and is being rebuilt as a clean, reproducible tool. The work runs in three phases: data analysis, preprocessing, then the branch detection algorithm with an interactive web dashboard.

## Setup

You need Python 3.12 or 3.13. In a fresh virtual environment, one command installs the exact package versions and the project itself:

```bash
git clone https://github.com/Renzou756/aorta-branch.git
cd aorta-branch
python -m venv .venv
# activate it: `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows)
python -m pip install -r requirements.txt
```

`requirements.txt` is exported from `uv.lock`, so it pins the same versions as the development setup below. CI checks this exact command on Linux, macOS and Windows.

## Development

For development, use [uv](https://docs.astral.sh/uv/). It installs the right Python and the exact versions from `uv.lock`, plus the development tools.

```bash
uv sync                          # install everything
uv run pytest -m "not realdata"  # tests on synthetic data (what CI runs)
uv run pytest -m realdata        # tests that need the real scans in data/ (local only)
uv run pre-commit install        # once: run ruff and the scan guard on every commit
```

Continuous integration runs on every pull request. It checks that nothing that used to work is broken: linting, formatting, tests on synthetic volumes (`tests/phantoms.py`), a clean pip install on three operating systems, and repository rules (no scan files, no hard-coded case IDs, notebooks run top to bottom). It never uses patient data and does not measure accuracy; see [`docs/ci_plan.md`](docs/ci_plan.md).

If you change dependencies, regenerate `requirements.txt` with the command at its top.

## Data

The scans are not in this repository. Put them in `data/` (which git ignores):

```
data/
├── train/
│   ├── subject001/   orig1.nii   mask1.nii
│   ├── ...
│   └── subject025/   orig25.nii.gz   mask25.nii.gz
└── eval/
    └── case_19/ ... case_23/   (held-out evaluation cases)
```

Training subjects 19–23 are exact copies of the five evaluation cases, so the code leaves them out and works with the other 20. The evaluation cases are only used at the very end, to measure accuracy; nothing is tuned on them.

## Phase 1: data analysis

`notebooks/01_data_analysis.ipynb` walks through the 20 training scans: voxel sizes and coverage, coordinate checks, blood brightness and noise, and the quality of the supplied aorta masks. It runs in about a minute:

```bash
uv run jupyter lab notebooks/01_data_analysis.ipynb
```

Per-case tables are written to `outputs/phase1/` and figures to `outputs/phase1/figures/`.

### Results

- **Two acquisition groups.** 15 scans have 0.8 mm slices (a 2 mm branch is 2–3 voxels wide); 5 are 1.5 mm cubes (1.3 voxels). The held-out evaluation cases are all in the coarse group.
- **Coordinates are consistent** across all 20 scans. One scan (subject 24) stores a slightly rounded rotation that SimpleITK rejects; it is corrected on load, moving points by at most 0.056 mm.
- **Coverage.** Most scans cover 120–170 mm of abdominal aorta and cut it flat at both ends. Two include the chest; none reach the iliac split.
- **Blood brightness varies** from about 250 to 530 HU in well-contrasted scans.
- **Three scans are hard cases.** Subjects 16, 18 and 24 are very noisy, and in 18 and 24 blood is barely brighter than tissue (contrast-to-noise 0.4–0.8, against 6.5 or more elsewhere).
- **The supplied masks are clean** and fit the blood well: binary, no holes, no sign of under-segmentation.

![Which cases need care](outputs/phase1/figures/fig6_flags.png)

The notebook ends with the evidence and options for each Phase 2 preprocessing question.

## Phase 3: finding the branches (in progress)

Six classical methods are being compared; see [`docs/phase3_plan.md`](docs/phase3_plan.md). All six are in place (three flood fills, Frangi, OOF and a wall scan) and give raw candidates; the finish step traces and measures the winner's. To redraw the figures (needs `data/`):

```bash
uv run python -m aorta_branch.phase3      # cut ends of the aorta mask
uv run python scripts/phase3_methods.py   # every method: scores, case pictures, times
uv run python scripts/phase3_bone.py      # the bone blocker, off and on
```

The settings contest (plan, "The contest"): scores go to `outputs/phase3/contest/`, and 3D viewer pages to the disposable cache `data/processed/contest/viewer/`. Start at `viewer/<round>/index.html` (one link per method), opened through a small local web server (`uv run python -m http.server --directory data/processed/contest`), since browsers do not load the pages' shared script from a plain file path everywhere.

```bash
uv run python scripts/contest.py round1 --demo   # synthetic aortas only (no data/ needed)
uv run python scripts/contest.py round1          # synthetic aortas, then the training scans
uv run python scripts/contest.py round2          # the finalists (wavefront, Frangi, OOF)
uv run python scripts/contest.py round3          # tuning the winner, OOF
```

The contest's winner is OOF (plan, section 16); its settings are frozen in `configs/detect.yaml` (version 1, plan, section 18). The whole pipeline (preprocessing, OOF, then tracing and measuring each branch) runs on one scan and writes the challenge's JSON file:

```bash
uv run python -m aorta_branch.pipeline CT.nii.gz MASK.nii.gz --out result.json
uv run python scripts/phase3_finish.py --timing 3   # every training scan: outputs/phase3/finish/
```

The second command also writes one 3D page per scan to `data/processed/contest/viewer/finish/` (open it through the local web server above): each branch is solid where it is measured and see-through beyond, with its ostium, direction arrow and radius.

### Held-out test

The finished pipeline was run once on the 5 annotated evaluation cases, with the scoring rules written down beforehand (plan, section 19; `uv run python scripts/heldout.py`, results in `outputs/heldout/`). The organisers' answers are incomplete drafts (19 branches in 5 cases), so recall is the trustworthy number and precision is only a lower bound.

- **15 of the 19 reference branches found** (recall 0.79) when ostia must be within 5 mm; precision at least 0.50, F1 0.61. The 10 mm view is the same.
- **Ostia** of found branches are a median 1.2 mm from the reference (worst 3.0 mm), and all 15 of our seeds lie inside the reference branch.
- **Directions** are the weakest part: median angle 14°, worst 28°. Radii can't be judged: only 2 matched reference branches have one.
- **2.5 to 11 s and under 750 MB per scan**, with identical answers on a fresh run.

![Counts against the match distance](outputs/heldout/match_curve.png)

Five cases are a small sample, so these numbers are rough. These cases were held out from this rebuild, but the original hackathon team used them during development.

## Dashboard (Phase 4, in progress)

A local web app: upload a CT angiogram and its aorta mask (NIfTI, same grid), or try the
synthetic example, a computer-drawn abdominal scan that holds no one's data. It runs the frozen
pipeline and shows the branches it found in the standard four-panel layout: a 3D view (rotate,
click a branch, drag a slice plane) and axial, coronal and sagittal slices cut live in the
browser, beside the findings (diameter, origin wall, course, ostium, seed, direction and a
cross-section of the selected branch). Every interaction runs in the browser.

```bash
uv run streamlit run app/streamlit_app.py
```

Uploaded files are read from a temporary folder that is deleted at once; nothing is stored. The
page follows the design system in [`DESIGN.md`](DESIGN.md); the plan is
[`docs/phase4_plan.md`](docs/phase4_plan.md). Its fonts, Atkinson Hyperlegible Next and Mono, are
bundled in `src/aorta_branch/static/fonts/` under the SIL Open Font License (licence texts
beside them).

## Layout

| Path | What it holds |
|---|---|
| `src/aorta_branch/` | The code, as importable modules |
| `notebooks/` | Narrated notebooks for Phases 1 and 2 |
| `tests/` | Tests on small synthetic volumes (`phantoms.py` builds them) |
| `scripts/` | Phase 3 runs (methods, contest, finish, held-out test) and repository checks used by CI and pre-commit |
| `outputs/` | Tables and figures produced by the notebooks |
| `docs/` | The challenge problem statement, the CI plan and the phase plans |
