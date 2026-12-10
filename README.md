# aorta-branch

[![CI](https://github.com/Renzou756/aorta-branch/actions/workflows/ci.yml/badge.svg)](https://github.com/Renzou756/aorta-branch/actions/workflows/ci.yml)

**Finds every branch leaving the aorta in a CT scan, and measures each one: where it starts (its ostium, in millimetres) and how wide it is.** You give it a CT angiogram and a mask of the aorta; it gives back the branches, their measurements and an interactive 3D view. It uses classical image analysis only, with no machine learning, because there are no branch labels to learn from.

A rebuild of team Neuromancer's fourth-place entry in the Healthcare track of UTMIST's Battle of the Schools hackathon.

**Try it: [aorta-branch.streamlit.app](https://aorta-branch.streamlit.app/)**. **Research use only. Not for diagnostic use.**

**How it works, how well, and where it falls short:** [`docs/method.md`](docs/method.md).

![The dashboard: a 3D view, three live slice panels and the findings for the selected branch](docs/media/app-dark.png)

<sub>Screens and animations on this page show a de-identified development scan from the challenge data, labelled "Case A". The public site itself offers a computer-drawn example only.</sub>

---

## The story

### The problem

The aorta is the body's main artery. Along the abdomen, branches leave it to feed the gut, the kidneys and the spine. Before surgery or a stent, clinicians want to know exactly where each branch starts and how wide it is, and finding them by hand, slice by slice, is slow.

This project began as a hackathon entry that placed fourth. The task, set by Toralis Labs ([problem statement](docs/Branchseed%20Challenge.pdf)): given a CT scan and a mask of the aorta, report every branch's ostium in physical millimetres and its diameter. The hackathon code worked but was rushed, so it was rebuilt from scratch, in phases, to be clean, reproducible and honest about how well it works.

### 1. Knowing the data

Before writing any method, the 20 development scans were measured ([notebook](notebooks/01_data_analysis.ipynb)). They come from two kinds of scanner setups: 15 have thin 0.8 mm slices, and 5 are coarse 1.5 mm cubes, where a 2 mm branch is barely more than one voxel wide. Blood brightness varies from about 250 to 530 HU between patients, so no single brightness threshold can work for everyone. Three scans (subjects 16, 18 and 24) are so grainy that blood is barely brighter than tissue. The supplied aorta masks turned out clean and well fitted.

![Which scans need care, by fixed rules](outputs/phase1/figures/fig6_flags.png)

Five of the 25 training folders turned out to be byte-for-byte copies of the five scans kept for the final test. They are excluded in code, so the method never saw the test scans.

### 2. Preparing every scan the same way

Every scan, including any new upload, goes through the same preprocessing ([notebook](notebooks/02_preprocessing.ipynb), [plan](docs/phase2_plan.md)): fill values outside the scanner's view become air, the mask is reduced to its largest piece, the scan is cropped to 35 mm around the aorta, each patient's own blood, tissue and noise levels are measured, the noise is smoothed with edge-preserving diffusion, and everything is resampled to 0.75 mm cubes. Every coordinate maps exactly back to the original scan. The smoothing settings were chosen by eye from a sweep on one development scan, then frozen.

![The smoothing sweep the settings were chosen from (chosen: sigma 1.5 mm, conductance 0.5)](outputs/phase2/denoise_sweep/anisotropic_diffusion_greyscale.png)

### 3. Finding the branches

Six classical methods were built behind one interface and compared fairly, on synthetic aortas with known answers and by eye on the development scans ([plan](docs/phase3_plan.md)): three flood fills, two tube filters (Frangi and OOF, optimally oriented flux) and a scan of rays from the aorta wall. Three rounds of a settings contest narrowed them down. **OOF won**: it scores how tube-like each spot is at several sizes, so it finds thin branches the fills miss. A bone blocker keeps it from mistaking the edges of vertebrae for vessels.

![Every method's raw candidates on the development scans, before the contest](outputs/phase3/methods/cases_1.png)

Each candidate is then traced and measured: its centre line is extended back to the aorta wall to place the ostium, a seed point is set 5 mm along, and the diameter is the area-equivalent width of the vessel's cross-section there. Candidates followed for under 5 mm, under 2 mm across, or smaller than 8 µL are dropped. The settings are frozen in [`configs/detect.yaml`](configs/detect.yaml).

### 4. Testing it once, honestly

Only after everything was frozen, the pipeline ran **once** on the five held-out scans, with the scoring rules written down beforehand ([plan, section 19](docs/phase3_plan.md); results in [`outputs/heldout/`](outputs/heldout/)). The organisers' reference answers are incomplete drafts (19 branches in 5 scans), so the number to trust is how many of their branches were found.

- **15 of the 19 reference branches found** (recall 0.79) with ostia required within 5 mm; precision at least 0.50 (only a lower bound, since the reference misses branches).
- **Ostia** a median 1.2 mm from the reference (worst 3.0 mm); all 15 seed points inside the reference branch.
- **Directions** are the weakest part: median 14° off, worst 28°. Diameters could only be checked on 2 branches.

![How many branches match as the allowed distance grows](outputs/heldout/match_curve.png)

Five scans is a small sample, so these numbers are rough. These cases are held out from this rebuild, not from the original hackathon entry: the hackathon team used them during the challenge, and this rebuild kept them out until this one run. Research use only. Not for diagnostic use.

### 5. The dashboard

The result is a web app in the standard radiology layout ([plan](docs/phase4_plan.md), [design system](DESIGN.md)). Upload a CT and its mask, and it runs the frozen pipeline and shows what it found:

![Running a scan: the five steps, then the results](docs/media/run.gif)

Pick a branch and the three slice planes glide to it, with its diameter, the wall it leaves from, its course, its ostium and a cross-section drawn to scale:

![Picking branches from the findings list](docs/media/pick-a-branch.gif)

Rotate the 3D view and drag any slice; every slice is cut live in the browser, so nothing waits on the server:

![Rotating the 3D view and scrolling the axial slice](docs/media/explore.gif)

It also gives an image-quality verdict from the same fixed rules as step 1 (for example, a warning when blood and tissue are too close to tell apart), a draft plain-text report, and JSON / CSV / report downloads. There is a light mode too.

**Running on a free server.** The app is hosted free on Streamlit Community Cloud, which allows about 2.7 GB of memory. Peak memory and run time were measured on all 20 development scans ([plan, section 10](docs/phase4_plan.md)): runs need 0.5 to 2.0 GB and take 3 to 42 s on 2 cores, and on the live server the largest file took 30.5 s and the heaviest scan 54.7 s. Scans too large for the server are refused with a plain explanation before they use any memory, and uploads are capped at 128 MB per file. Uploaded files are processed and deleted, never stored.

### 6. Cleaning up for release

Before release, every file was reviewed against a ten-point checklist ([`docs/cleanup_review.md`](docs/cleanup_review.md)): 33 findings, 31 fixed and 2 left by choice (three small test helpers stay in the package, beside the synthetic aortas they work with; and the app's Streamlit component, deprecated upstream, is left as is on the locked version, see the limitations). The losing methods and the contest tools were removed; [the last commit that has them](https://github.com/Renzou756/aorta-branch/tree/c0d7bbdd7dc09a5d8390a0aa5ca5d4ed1fc101c0) can replay the contest. Through all of it, a check confirmed the pipeline's answers on the 20 development scans stayed byte-for-byte the same.

### What it doesn't do

It is a research prototype, not a medical device. It names no branches anatomically, it needs an aorta mask made elsewhere, thin branches on coarse 1.5 mm scans can be missed, and its branch directions are rough. Accuracy was measured on five scans only. The full list is in [the limitations](docs/method.md#7-known-limitations).

---

## Run it yourself

You need Python 3.12 or 3.13. One command installs the exact package versions and the project:

```bash
git clone https://github.com/Renzou756/aorta-branch.git
cd aorta-branch
python -m venv .venv
# activate it: `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows)
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py      # the dashboard, at http://localhost:8501
```

`requirements.txt` is exported from `uv.lock`, so it pins the same versions as development. The pipeline also runs without the dashboard, on one scan (a CT and its aorta mask, NIfTI), writing the challenge's JSON:

```bash
aorta-branch CT.nii.gz MASK.nii.gz --out result.json
```

`python -m aorta_branch.pipeline` takes the same arguments. CI runs these exact commands on Linux, macOS and Windows: the install, then the run on a synthetic aorta (on Linux with the network off), checking that the JSON has every field the challenge requires.

### Development

Development uses [uv](https://docs.astral.sh/uv/), which installs the right Python, the exact versions from `uv.lock` and the development tools.

```bash
uv sync                                  # install everything
uv run pytest -m "not realdata"          # tests on synthetic data (what CI runs)
uv run pytest -m realdata                # tests that need the real scans in data/ (local only)
uv run pre-commit install                # once: ruff and the scan guard on every commit
uv run streamlit run app/streamlit_app.py
```

Every pull request runs CI: linting, formatting, type checks, tests on synthetic volumes ([`src/aorta_branch/phantoms.py`](src/aorta_branch/phantoms.py)), a clean install on three operating systems and repository rules (no scan files, no hard-coded case IDs, notebooks run top to bottom). It never uses patient data and does not measure accuracy; see [`docs/ci_plan.md`](docs/ci_plan.md). If you change dependencies, regenerate `requirements.txt` with the command at its top.

### Data

The scans are not in this repository. Put them in `data/`, which git ignores:

```
data/
├── train/
│   ├── subject001/   orig1.nii   mask1.nii
│   ├── ...
│   └── subject025/   orig25.nii.gz   mask25.nii.gz
└── eval/
    └── case_19/ ... case_23/   (held-out evaluation cases)
```

In the challenge download, training folders `subject019` to `subject023` are byte-for-byte copies of the five held-out cases. The code excludes them, and a checksum guard refuses to run if a training file matches a held-out one, so they may be present or deleted.

**What this repository publishes from the data.** No scans, masks or annotation files. It does hold results derived from the development scans: per-scan tables (acquisition settings, image statistics, run times), the pipeline's predicted branch positions, a few 2D slices per scan in the figures, and the app recordings above. None of these carry names, dates or scanner metadata. The held-out results give per-branch errors against the organisers' reference, but not the reference positions.

### Reproducing each step (needs `data/`)

```bash
uv run jupyter lab notebooks/01_data_analysis.ipynb   # step 1: tables and figures in outputs/phase1/
uv run jupyter lab notebooks/02_preprocessing.ipynb   # step 2: outputs/phase2/
uv run python -m aorta_branch.phase3                  # step 3: figure 1, the cut ends
uv run python scripts/phase3_finish.py --timing 3     # the frozen pipeline on every development scan
uv run python scripts/heldout.py                      # step 4: the one-time held-out test (refuses a rerun)
uv run python scripts/check_unchanged.py              # results still byte-identical to the frozen run
uv run python scripts/measure_runs.py                 # step 5: memory and run time per scan
```

The finish and held-out scripts also write 3D pages to `data/processed/contest/viewer/`; open them through a local web server (`uv run python -m http.server --directory data/processed/contest`). The method contest that picked OOF (`docs/phase3_plan.md`) ran on code removed in Phase 5 ([the last commit that has it](https://github.com/Renzou756/aorta-branch/tree/c0d7bbdd7dc09a5d8390a0aa5ca5d4ed1fc101c0)); its results stay in `outputs/phase3/`.

### Output format

One JSON file per scan, as the problem statement asks. Coordinates are physical millimetres in the frame SimpleITK reports for the input scan; `radius_mm` is at the seed; `direction_xyz` is a unit vector into the branch. If no branch is found, `daughters` is empty. `case_id` is the CT's file name unless `--case-id` gives another. The example below is the first branch of the synthetic aorta CI runs on.

```json
{
  "case_id": "CT",
  "parent": {"instance_id": "aorta"},
  "daughters": [
    {
      "instance_id": "branch_001",
      "parent_instance_id": "aorta",
      "ostium_xyz_mm": [4.85, 8.08, 64.97],
      "seed_xyz_mm": [7.31, 12.6, 65.08],
      "radius_mm": 1.44,
      "direction_xyz": [0.4747, 0.8799, 0.0204]
    }
  ]
}
```

## Layout

| Path | What it holds |
|---|---|
| `src/aorta_branch/` | All the logic, as importable modules (pipeline, OOF, dashboard data) |
| `app/streamlit_app.py` | The dashboard page; it only lays out what `dashboard.py` returns |
| `configs/` | Frozen settings: `preprocess.yaml`, `detect.yaml` |
| `notebooks/` | Narrated notebooks for steps 1 and 2 |
| `scripts/` | Runs for steps 3 to 5 and repository checks |
| `tests/` | Tests on small synthetic volumes |
| `outputs/` | Tables and figures the notebooks and scripts produce |
| `docs/` | [`method.md`](docs/method.md) (how it works, validation, limitations), the problem statement, phase plans, CI plan, cleanup review and README media |

## Licence and credits

The code is released under the [MIT licence](LICENSE). The interface fonts, Atkinson Hyperlegible Next and Mono, are bundled in `src/aorta_branch/static/fonts/` under the SIL Open Font License (licence texts beside them).

The problem and the data come from Toralis Labs, for the Healthcare track of UTMIST's Battle of the Schools hackathon. The scans are not included in this repository; they belong to the organisers and are used under their terms.

Research use only. Not for diagnostic use.
