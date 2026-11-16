# aorta-branch

Finds every branch leaving the aorta in a CT scan and measures it: where each branch starts (its ostium, in physical millimetres) and how wide it is. The input is a CT scan plus a binary aorta mask. The method is classical image analysis, with no machine learning, because there are no branch labels to learn from.

This started as a hackathon entry (Branchseed Challenge, fourth place) and is being rebuilt as a clean, reproducible tool. The work runs in three phases: data analysis, preprocessing, then the branch detection algorithm with an interactive web dashboard.

## Setup

You need [uv](https://docs.astral.sh/uv/). It installs the right Python (3.12) and the exact package versions from `uv.lock`.

```bash
git clone https://github.com/Renzou756/aorta-branch.git
cd aorta-branch
uv sync
```

Check that everything works:

```bash
uv run pytest
```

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

## Layout

| Path | What it holds |
|---|---|
| `src/aorta_branch/` | The code, as importable modules |
| `notebooks/` | One narrated notebook per phase |
| `tests/` | Tests on small synthetic volumes |
| `outputs/` | Tables and figures produced by the notebooks |
| `docs/` | The challenge problem statement |
