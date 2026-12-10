# How aorta-branch works

**Research use only. Not for diagnostic use.**

This document explains, from start to finish, what aorta-branch does, how it does it, how well
it works, and where it falls short. It is written for a clinician or a judge as much as for a
programmer. The README gives the short version; the phase plans in `docs/` hold every decision
in full.

Contents: [1. The problem](#1-the-problem-and-the-outputs) ·
[2. The data](#2-the-data) · [3. Preparing each scan](#3-preparing-each-scan) ·
[4. Finding and measuring branches](#4-finding-and-measuring-branches) ·
[5. Validation](#5-validation) · [6. Run time and memory](#6-run-time-and-memory) ·
[7. Known limitations](#7-known-limitations) · [8. Reproducing it](#8-reproducing-it)

---

## 1. The problem and the outputs

The aorta is the body's main artery. Along the abdomen, arteries leave it to feed the gut, the
kidneys and the spine, and their number, position and direction vary between patients. Before
surgery or a stent, clinicians want to know where each one starts and how wide it is.

The task, from the hackathon's [problem statement](Branchseed%20Challenge.pdf) (set by Toralis
Labs): given a CT angiogram and a binary mask of the aorta, find every artery that leaves the
aorta directly and report, for each:

| Output | What it is |
|---|---|
| `ostium_xyz_mm` | The centre of the opening where the branch leaves the aorta |
| `seed_xyz_mm` | A point at the centre of the branch, 5 mm out from the ostium along its path |
| `radius_mm` | The branch's radius at the seed, area-equivalent: the radius of a circle with the same cross-section area |
| `direction_xyz` | A unit vector from the ostium into the branch |

Coordinates are physical millimetres in the frame SimpleITK reports for the input scan (LPS:
x towards the patient's left, y towards the back, z towards the head), never voxel indices.
Branches are named `branch_001`, `branch_002`, … from head to foot, with no anatomical names.
A branch counts if it can be followed at least 5 mm beyond the aortic wall and is at least
2 mm across. Not reported: the flat ends where the scan or the mask was cut off (the aorta
continues past them), arteries that leave another branch, and the aorta's final split into the
iliac arteries.

The method is classical image analysis: no machine learning, since the data has no branch
labels to learn from.

## 2. The data

The hackathon supplied 25 CT scans, each with an aorta mask, and reference answers for 5
evaluation cases. Five of the 25 training folders turned out to be byte-for-byte copies of
those 5 evaluation cases. They were excluded, and a checksum guard refuses to run if a training
file matches an evaluation one, so the method was developed on **20 scans** and never saw the
evaluation cases. Every development scan was measured before any method was written
([notebook](../notebooks/01_data_analysis.ipynb)).

- **Two scanner setups.** 15 scans have thin slices (0.8 mm apart, 0.63 to 0.96 mm in-plane); 5
  are coarse 1.5 mm cubes, probably already resampled. On the coarse ones a 2 mm branch is
  barely more than one voxel wide. All 5 evaluation cases come from the coarse group.
- **Coverage.** The length of aorta in view differs from scan to scan, so the number of
  branches a scan can show differs too.
- **Brightness.** Blood inside the aorta averages from about 250 to 530 HU between patients, so
  no single brightness threshold suits everyone. Every threshold is set per patient instead.
- **Noise.** Three scans (subjects 16, 18 and 24) are so grainy that blood is barely brighter
  than tissue (contrast-to-noise ratio under 3). They were kept apart as stress tests and never
  used to choose any setting.
- **Masks** are clean and fit the vessel well. Their ends are flat cut planes, not branch
  origins.
- **Orientation.** One scan (subject 24) is tilted about 4.4° and its stored orientation is
  rounded, so it is not exactly a rotation. It is snapped to the nearest rotation on loading (at
  most 0.056 mm shift).

![Which scans need care, by fixed rules](../outputs/phase1/figures/fig6_flags.png)

## 3. Preparing each scan

Every scan, including any new upload to the app, is prepared the same way, with settings
frozen in [`configs/preprocess.yaml`](../configs/preprocess.yaml)
([notebook](../notebooks/02_preprocessing.ipynb), [plan](phase2_plan.md)):

1. **Fill values become air.** Values at or below −1500 HU mark "outside the scanner's view";
   they become −1000 HU so they cannot look like an edge. All values are clipped to −1024…3071.
2. **The mask keeps its largest piece**, so a stray speck cannot seed a false branch.
3. **Crop** to 35 mm around the aorta: every branch origin lies within it, and the work
   shrinks.
4. **Measure this patient's levels**: blood (inside the mask, at least 2 mm from its edge),
   tissue and noise. Later steps use these levels, never fixed HU numbers.
5. **Smooth the noise** with edge-preserving (anisotropic) diffusion, sigma 1.5 mm and
   conductance 0.5. It smooths flat regions but stops at strong edges, so thin vessels keep
   their outline. The method and its settings were chosen by eye from a sweep on one development
   scan (subject 7), then frozen.
6. **Resample** to 0.75 mm cubes, so every direction is measured the same way.

Every coordinate maps exactly back to the original scan; tests check this on synthetic volumes
with tilted and non-cubic grids.

![The smoothing sweep the settings were chosen from](../outputs/phase2/denoise_sweep/anisotropic_diffusion_greyscale.png)

## 4. Finding and measuring branches

### The method: OOF

The final method is **optimally oriented flux (OOF)**, a tube filter. At each point, and at
several sizes (radius 1, 1.5, 2, 3, 4 and 6 mm), it measures how much brightness flows inward
across a small sphere: the middle of a bright tube scores high, flat or round bright shapes
score low. Scores are scaled so that 1 means the middle of an ideal tube of this patient's blood.

1. **Bone blocker.** Bone is as bright as contrast-filled blood, and the edges of vertebrae
   look like tubes. Before OOF runs, very bright voxels (level 1.05 on a scale where 0 is this
   patient's tissue and 1 their blood) are taken as bone's hard shell. Gaps in the shell up to
   6 mm are closed and its spongy inside is filled. Pieces under 2 mL are left alone (they may
   be calcium in an artery wall). A 1.5 mm rim around the bone is blocked too, because blurring
   leaves a rim as bright as blood.
2. **Cut ends.** The flat ends of the mask are found, and the space just beyond them (2 mm wider
   and 15 mm deep) is blocked, since the aorta continues there.
3. **OOF** scores the region around the aorta. Voxels scoring at least 0.25 are kept, ignoring
   anything dimmer than 0.2 of the way from tissue to blood.
4. **Candidates.** Kept voxels are grouped into connected pieces that come within 3 mm of the
   aortic wall; pieces that touch are joined into one, since a vessel lying beside the aorta can
   otherwise appear as several.

### The finish: from candidate to measured branch

OOF cannot score a tube where it joins the aorta, so its candidates start a little way out
(2 to 3 mm). The finish turns each candidate into a measured branch
([`finish.py`](../src/aorta_branch/finish.py)):

1. **Trace.** The candidate is sliced into layers one voxel thick by distance travelled inside
   it; the middle of each layer is the centre line. It is followed for up to 10 mm, or to its
   first split (a side piece at least a quarter the size of the main one), as the problem
   statement asks.
2. **Ostium.** The first 3 mm of centre line is extended back until it meets the aorta. If that
   would land more than twice the straight distance away (a vessel lying beside the aorta), the
   nearest point of the wall is used instead.
3. **Seed and direction.** The seed is the centre line 5 mm from the ostium. The direction is a
   straight line fitted through the ostium and the centre line up to the seed.
4. **Radius.** A cross-section is cut at the seed and sampled every 0.2 mm, up to 8 mm out. The
   vessel is everything brighter than halfway between this patient's tissue and the vessel's own
   peak (small vessels blur dimmer than the aorta), and radius = √(area / π).
5. **Rules.** A branch is dropped if it cannot be followed 5 mm from the ostium, if it is under
   2 mm across at the seed, or if it is under 8 µL in all (a speck; the smallest branch that
   counts is about 16 µL).

All settings are frozen in [`configs/detect.yaml`](../configs/detect.yaml).

### How OOF was chosen

Six classical methods were built behind one interface and compared on equal terms
([plan](phase3_plan.md), PRs #11 to #22): three flood fills (plain, two-step and a wavefront
that grows outward from the wall), two tube filters (Frangi and OOF) and a scan of rays from
the aorta wall. None cut its candidates short, so that each got the same chance, and the
optional bone blocker was tried on and off with each.

They were compared on synthetic aortas with known answers (straight and curved branches, the
smallest branch that counts, a close pair, a trunk that splits, a vessel lying alongside the
aorta, branches near a cut end, a vertebra, calcium, leaks, and an aorta with no branches), at
both voxel sizes, and by eye
on the 17 normal development scans. The three stress-test scans were shown but never used to
choose.

- **Round 1** (46 settings, each method's main setting, blocker on and off): wavefront, Frangi
  and OOF went through; the plain and two-step fills and the ray scan were out.
- **Round 2** (18 settings): **OOF won**. Wavefront found one more synthetic branch (32 against
  31), but on the normal scans OOF found 34 sizeable vessels that wavefront never reached,
  including vessels that look like the renal arteries and the superior mesenteric artery. The
  synthetic branches are simple tubes and do not test the crowded places where a flood fill
  stops.
- **Round 3** (19 settings) tuned OOF. The pick (blocker level 1.05, 1.5 mm rim, threshold
  0.25, touching pieces joined) is the mildest setting that removed a vertebra ring OOF had been
  following on subject 11. It also kept all 32 synthetic branches and 8 of 8 lumbar artery
  pairs on subject 12.

![Every method's raw candidates on the development scans, before the contest](../outputs/phase3/methods/cases_1.png)

The losing methods and the contest tools were removed from the code in the final cleanup. Their
results stay in `outputs/phase3/`, and the [last commit that has
them](https://github.com/Renzou756/aorta-branch/tree/c0d7bbdd7dc09a5d8390a0aa5ca5d4ed1fc101c0)
can replay the contest.

## 5. Validation

Three kinds of evidence, kept apart, because they mean different things:

| Evidence | What it shows | What it does not |
|---|---|---|
| **Synthetic aortas** | Measured against known answers. Failing one shows a real weakness. | They are cleaner than patients: passing them all does not prove the method works on patients. |
| **The 17 normal development scans** | "Looks correct": judged by eye in 3D, with no answers to compare against. | No accuracy number. |
| **The 5 held-out cases** | The only measured accuracy on real scans. | Five scans is a small sample. |

### Synthetic aortas (measured, synthetic only)

With the final settings, at both 0.8 mm and 1.5 mm voxels, every synthetic branch is kept once,
with no extras. For branches leaving straight out, the ostium is within 0.6 mm (0.8 mm voxels)
and 1.5 mm (1.5 mm voxels) of the truth, the direction within 14°, and the radius within 12%
for radii of 1.5 mm and more. The 2 mm branch reads slightly wide (radius 1.1 to 1.3 mm instead
of 1.0), so it is never dropped as too narrow.

### The development scans ("looks correct")

On the 17 normal scans OOF gives 230 candidates. 171 are kept, 30 are dropped as too short, 26
as too narrow (all 1.6 to 2.0 mm across, just under the line) and 3 as too small. The three
stress-test scans keep 12 of 31, 14 of 132 and 1 of 22 candidates. Each scan's branches were
looked at in 3D; that look is not a measurement.

### The held-out test (measured, once)

The scoring rules were written down and approved **before** the run ([plan, section
19](phase3_plan.md)), and the frozen pipeline ran **once** on the 5 held-out cases (PR #23).
Nothing was changed afterwards.

- **Pairing:** each of our branches pairs with at most one reference branch, closest ostia
  first, and counts if the ostia are within 5 mm (10 mm as a looser second view).
- **The reference is a draft.** The organisers' notes say the annotations still need expert
  review and that not every branch has been marked: 19 branches in 5 cases, against about 10
  kept per development scan. So a branch of ours with no reference nearby is "not in the
  reference" rather than wrong, precision is only a lower bound, and **recall is the number to
  trust**.

**Headline:** 15 of 19 reference branches found within 5 mm (recall 0.79, precision at least
0.50 against an incomplete draft reference), ostium error median 1.2 mm (worst 3.0 mm), all 15
seeds inside the reference branch, direction median 14° (worst 28°). Five scans is a small
sample. These cases are held out from this rebuild, not from the original hackathon entry.

| Case | Ours | Reference | Matched | Ours not in reference | Missed |
|---|---|---|---|---|---|
| 19 | 5 | 3 | 3 | 2 | 0 |
| 20 | 5 | 4 | 3 | 2 | 1 |
| 21 | 9 | 3 | 3 | 6 | 0 |
| 22 | 8 | 6 | 5 | 3 | 1 |
| 23 | 3 | 3 | 1 | 2 | 2 |
| **All** | **30** | **19** | **15** | **15** | **4** |

- F1 is 0.61. The 10 mm view gives the same numbers: every pair is within 3 mm, and none of the
  4 missed branches has one of ours within 11 mm.
- Seeds: the median distance between paired seeds is 1.1 mm.
- Radius: only 2 of the 15 paired reference branches have a radius (13 are marked unresolved),
  so this is two numbers, not a measurement: ours are 0.47 mm and 0.09 mm larger.
- Whether our 15 extra branches are real vessels the draft has not marked yet, or false finds,
  is not measured.

![How many branches match as the allowed distance grows](../outputs/heldout/match_curve.png)

**A recorded exposure.** While reading the original hackathon team's public repository for
background, its method notes were seen. They give a few brightness figures and settings that
probably come from the held-out cases, which that team used for development. No scores,
predictions or annotations were opened, and none of those values is used here: every setting
comes from the problem statement, from physics, from synthetic aortas or from the development
scans. These cases are held out from this rebuild, not from the original hackathon entry.

## 6. Run time and memory

The problem statement's target is 60 s per case on 4 CPU cores and 8 GB of memory, with no GPU
and no internet.

- **Held-out cases** (a fresh process per case, from the raw files, on a laptop): 2.5 to 11.2 s,
  peak memory 345 to 733 MB. Each fresh run gave a byte-identical answer.
- **Development scans:** subjects 1, 7 and 13 take 12 to 14 s with a peak of 0.5 to 1.1 GB; the
  largest, subject 25, takes 56.5 s and 2.0 GB.
- **The app, on 2 cores** (as the free host gives; [plan, section 10](phase4_plan.md)): all 20
  development scans run in 3.4 to 41.6 s with a peak of 0.47 to 2.04 GB. On the live host the
  largest file took 30.5 s and the heaviest scan 54.7 s. Scans too large for the host are
  refused, with a plain explanation, before they use any memory.

The pipeline gives the same bytes on every run of the same input: every result above is checked
against the committed predictions by `scripts/check_unchanged.py`.

## 7. Known limitations

- **Large scans are slow.** Subject 25, the largest, takes 56.5 s and
  2.0 GB, against 12 to 14 s for the others. Run time grows with the size of the region around
  the aorta, not with noise: in the app's measurements, noisier scans ran faster.
- **Direction is the weakest measurement.** It follows the first 5 mm of the branch, so a
  branch that bends within that stretch gets the direction of those 5 mm, not of its very start
  (held-out median 14°, worst 28°).
- **Low-contrast scans keep few branches.** On subjects 16, 18 and 24 blood is barely brighter
  than tissue; the app says so when it sees such a scan.
- **Very thin branches can be missed**, above all on coarse 1.5 mm scans, where a 2 mm branch is
  little more than a voxel wide.
- **The held-out test is only five scans** with an incomplete draft reference.
- **Subject 25's upper cut end** (the aortic root) is only partly blocked, so extra candidates
  can start there on that scan.
- **Two heavy runs at once on the free host** could exceed its memory (about 2 GB each against
  about 2.7 GB). One run at a time is not enforced; it was judged unlikely.
- **Streamlit upgrade.** The app shows its results through `st.components.v1.html`, which
  Streamlit has deprecated in favour of `st.iframe`. The locked version still has it, so the app
  works; before upgrading Streamlit, switch to `st.iframe` and re-test the results view,
  phones included.
- **Out of scope:** it needs an aorta mask made elsewhere, names no branches anatomically, and
  does not report the aorta's final split into the iliac arteries.

## 8. Reproducing it

Setup and a single run (plain pip, as CI checks on Linux, macOS and Windows):

```bash
python -m pip install -r requirements.txt
aorta-branch CT.nii.gz MASK.nii.gz --out result.json
streamlit run app/streamlit_app.py
```

Each step, with the scans in `data/` (see the README) and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run jupyter lab notebooks/01_data_analysis.ipynb   # the data
uv run jupyter lab notebooks/02_preprocessing.ipynb   # preparation
uv run python scripts/phase3_finish.py --timing 3     # the pipeline on every development scan
uv run python scripts/heldout.py                      # the one-time held-out test (refuses a rerun)
uv run python scripts/check_unchanged.py              # results still byte-identical
uv run python scripts/measure_runs.py                 # memory and run time per scan
uv run pytest                                         # tests on synthetic aortas
```

---

**Research use only. Not for diagnostic use.**
