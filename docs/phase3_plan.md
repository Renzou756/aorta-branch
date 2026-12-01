# aorta-branch: Phase 3 plan (finding the branches)

Agreed with the user on 2026-11-29. Phase 2's output (clean CT, aorta mask, patient levels,
0.75 mm grid) is the starting point and stays frozen.

## 1. The question

Where does a bright tube leave the aorta? Six methods are tested. Each gets the same input
and returns the same kind of candidates (`src/aorta_branch/detect.py`), so they can be
swapped like the Phase 2 denoisers.

| Method | Idea |
|---|---|
| Plain flood fill | Follow every connected voxel above the cutoff |
| Two-step flood fill | Fill a short way, block huge blobs (leaks), fill again further |
| Wavefront | Grow ripple by ripple from the wall; stop a patch that suddenly balloons |
| Frangi | Kernel: score tube shapes from local curvature |
| OOF (optimally oriented flux) | Kernel: score tube shapes with small spheres of several sizes |
| Wall scan | Shoot rays outward from the aorta wall |

Considered and left out: a two-cutoff fill, morphological bulge, and consensus. All three
fills therefore use the single half-way cutoff. Very thin branches that blur below it may be
missed; that is accepted for now.

## 2. Finding first, cutting last

**Methods are not cut short or filtered.** Each method returns everything it finds, all the way
out, so every method gets an equal chance in the comparison. Two things are shared by all:

1. The cut ends of the aorta are blocked.
2. Each separate patch just outside the wall is one candidate (for the kernels, up to about
   3 mm away).

The first fill of the two-step method still looks only a set distance for leaks, because that is
how it finds them; its result has no limit. It blocks the whole fat blob it meets, not only the
part it saw, or the second fill would flow around the block.

Rules that *are* a method stay in it: the two-step fill's leak check, the wavefront's balloon and
width rules, the kernels' score thresholds.

**After a method is picked**, the final pipeline adds the finish: trace up to 10 mm, stopping at
the first split; measure the ostium, direction and diameter; drop anything under 5 mm long or
2 mm wide (the challenge's rules).

## 3. How the methods are compared

- **Synthetic aortas** (`tests/phantoms.py`) with known branches: found, missed, false, and
  error in mm. They are cleaner than patients: failing one shows a weakness, passing them
  all does not prove a method works on patients.
- **The 17 normal training scans:** judged by eye by the user ("looks correct").
- **Subjects 16, 18 and 24:** shown separately, never used to choose anything.
- **The held-out cases:** once, after everything is frozen. That is the only measured accuracy.

## 4. Other decisions

- Branches are named `branch_001`, and so on, as the challenge asks; no anatomical names.
- Any branch leaving the supplied mask counts, in the chest too. The iliac split is out of scope.
- Settings live in `configs/detect.yaml`, version 0 until frozen at the end of the phase.
- No new dependencies are expected for detection.

## 5. Held-out data: a recorded exposure

While reviewing the hackathon team's public repository for background, its README's method
section was read. It gives a few brightness figures and settings that probably come from the
held-out cases, which the team used as its development set. No score tables, predictions or
annotations were opened. None of those values is used here: every setting comes from the
problem statement, from physics, from synthetic aortas, or from training scans. The cases are
held out from this rebuild, not from the original hackathon entry, and the final report
must say so.

## 6. PR plan

| # | Branch | Contents |
|---|---|---|
| 1 | `phase3/foundations` | Synthetic branching aortas, cut ends, shared format, `detect.yaml` |
| 2 | `phase3/fills` | Plain fill, two-step fill, wavefront |
| 3 | `phase3/kernels` | Frangi, OOF |
| 3b | `phase3/no-cutting` | Remove every distance limit and length check from the methods |
| 4 | `phase3/wall-scan` | Wall scan |
| 5 | `phase3/bone-blocker` | The bone blocker (section 9) |
| 6a | `phase3/sweeps` | Every settings sweep, for every method, run and scored on the synthetic aortas |
| 6b | `phase3/compare` | A simple 3D viewer and the notebook: all six side by side, with the bone blocker on and off. **The user picks everything here** |
| 7 | `phase3/finish` | Assemble the final pipeline: cutting, measuring, size rules (section 2) |
| 8 | `phase3/freeze` | Final settings, locked |

The held-out test and the dashboard come after this and are planned then.

"PR 6" elsewhere means 6a and 6b together; the user split it because 2D pictures cannot show this
many settings. **The viewer** is a local page per scan with two 3D views that turn together, a
method and setting chosen for each, the aorta in grey and bright bone faint. Rotating GIFs were
considered: they also need a 3D renderer, and every comparison would be its own file seen from a
fixed path. The pages are large, so they stay out of git. Settings are changed one at a time, so
combinations that only work together may be missed.

## 7. PR 1: cut ends of the mask

The mask covers only part of the aorta, and the aorta usually continues past the cut. At each
tip the code finds the end face and blocks a short zone beyond it (15 mm deep, 2 mm wider than
the face). The tips are the two points furthest apart *inside* the mask, so bends and tilt do
not matter. The face is the direction most of the surface near the tip agrees on, because a
scan cuts the aorta at its own edge, sometimes more than 45 degrees off the aorta's direction.

Known limits:
- **Subject 25's upper end** is the aortic root at the heart. It is irregular, not a flat cut,
  so the face is only partly found and the zone is approximate. False candidates may appear there.
- **Rounded ends:** the block covers the aorta's width from the edge of the face it finds, but
  not the lower sides of the dome.
- Blocking begins up to 2 mm before the cut, so an origin right at the edge is lost.
- Subjects 17 and 25 are cut right at the iliac split, which the block covers.

## 8. PR 2: the three fills

`src/aorta_branch/fills.py`. All three read the same above/below-cutoff picture.

- **The skin.** Blood blurs slightly past the mask, so a fill paints a thin skin around the
  whole aorta that joins every branch. Branches are counted a little way out (`skin_mm`),
  one candidate per separate patch.
- **Nothing is locked.** `configs/detect.yaml` holds starting values, and
  `configs/fill_sweep.yaml` lists the alternatives compared in `outputs/phase3/fill_sweep/`.
  Settings are picked by comparing, not up front. The leak-check and width
  sweeps were added during the build, after the first pictures.
- **All picking happens in PR 6** (the user's decision), for every method at once. Until then
  every value is a starting value, including the two-step leak check (15 mm) and leak rule
  (thick part, 12 mm ball). PRs 3 and 4 only build methods.

**To sweep in PR 6 (the user's decision):** the brightness cutoff of the three fills and the wall
scan, at 50, 40 and 30% of the way from tissue to blood. A lower one may catch the 2 mm branch at
1.5 mm voxels, with more leaking. `configs/preprocess.yaml` stays frozen at 50%: preprocessing only
records the cutoff, so the sweep is done in Phase 3's own settings (`detect.yaml`).

The sweeps are regenerated by `uv run python scripts/phase3_fills.py` (a preview; PR 6 redoes them
for every method).

## 9. Bone blocker (an option to test, added at the user's request)

The fills showed spurious paint in the spine, so bone handling is now worth testing. Find very
bright voxels (bone's hard shell), close the shape, fill its inside, and block large pieces so
that no method can enter. It is an on/off option for all six methods, compared in PR 6, and the
frozen preprocessing is untouched. Main risk: calcium in artery walls is also very bright, so
small pieces must not be blocked.

Considered first: giving each shape one HU value. A rough check on the 17 normal training scans
put the spine's middle value within 25% of blood in 12 of them, and above the cutoff in all 17,
so flattening would not separate bone from blood, and could absorb thin branches.

## 10. PR 3: the two kernels

`src/aorta_branch/kernels.py`. Each voxel bright enough to matter gets a tube score at several
sizes (radius 1 to 6 mm), strong voxels are grouped, and a group counts if it comes within 3 mm
of the wall. The image is scaled so this patient's tissue is 0 and blood is 1, so the kernels do
not use the fills' cutoff (they ignore voxels below 0.2 on that scale).

- Frangi was first proposed through scikit-image. It is written here instead, sharing its code
  with OOF, for speed.
- The 2 mm branch at 1.5 mm voxels stands out (OOF about 0.27, against 0.07 for background) but
  sits just under the starting threshold of 0.3; a test shows a lower one finds it. Not tuned:
  picking is PR 6.
- Expected weakness, seen on real scans: bars along the edges of vertebrae. This is what the bone
  blocker is for.

All methods together (`src/aorta_branch/methods.py`) are run by
`uv run python scripts/phase3_methods.py`: scores, case pictures and times in
`outputs/phase3/methods/`.

## 11. PR 4: the wall scan

`src/aorta_branch/wallscan.py`, the sixth and last method.

1. **Look:** every wall point shoots 17 short rays (straight out, and rings tilted 30 and 55
   degrees). A ray that stays above the cutoff for 5 mm is a hit. This is how the method decides
   "branch or not"; it does not cut the branch.
2. **Group:** neighbouring hits looking the same way are one branch, and groups whose paths run
   together from the start are merged.
3. **Follow, re-aiming** (the user's choice, over straight rays only): step 1 mm, aim down the
   brightest direction in a 60 degree cone, move to the middle of the vessel, repeat until it goes
   dark. No length limit.

Filling from each hit was left out: it would be another flood fill.

**To sweep in PR 6 (the user's decision):** ray lengths 2, 3 and 5 mm. On the synthetic aortas a
2 mm ray catches a branch that bends away at once (25 of 26 found, against 23 at 5 mm), at the cost
of more candidates on some real scans. 5 mm stays the starting value.

Known limits: it follows one side of a split; a branch that bends away within the first 5 mm is
missed; bone touching the aorta gives false hits, and inside bone or the heart it wanders; one
vessel is sometimes found twice on real scans (seen in subjects 4 and 7); and it shares the fills' cutoff, so the 2 mm
branch at 1.5 mm voxels is missed.

## 12. PR 5: the bone blocker

`src/aorta_branch/bone.py`, switched by `bone_blocker.enabled` in `detect.yaml` (off by default).
It is an extra step in `detect.build_input`, before any method: very bright voxels, gaps closed,
inside filled (in 3D and slice by slice along each axis), pieces under 2 mL ignored. What is left
is taken out of the "allowed" voxels. The CT and the methods do not change.

- **The first idea of "very bright" (1.4 on the tissue 0, blood 1 scale, 3 mm gaps) missed most
  vertebral bodies.** Their front shell is thin and about as bright as blood. The starting values
  are now 1.25 and 6 mm: a lower level blocks more bone but comes closer to blood (the aorta's own
  99.5th percentile is at most 1.14 in the 17 normal scans). Picked by looking at those scans, as
  starting values only; on/off and the settings are picked in PR 6.
- **Effect on the 17 normal scans** (candidate volume, not accuracy): Frangi 318 to 119 mL, OOF 276
  to 114 mL, plain 2647 to 1903 mL, two-step 2105 to 1509 mL, wall scan 355 to 274 mL, wavefront
  about the same (162 to 164 mL). The number of candidates barely changes.
- **Frangi and OOF still see bone** when they score shapes; they only cannot mark it.
- **Synthetic aortas:** no known branch is lost by any method. Two new scenes: `vertebra` (hard
  shell, spongy inside, a bridge to the aorta, a branch passing close by) and `calcium` (hard specks
  in a branch wall, which must not be blocked). False candidates go down for the wall scan (9 to
  4), Frangi and OOF (by 1 each), and up for two-step (2 to 4) and wavefront (4 to 5), probably
  because the bridge to the bone is left as a stub once the bone behind it is gone.
- **Known limits:** many vertebral bodies are only partly blocked, so fills still get in; very
  bright blood elsewhere is blocked too (a large vein by the heart in subject 25, and something
  bright in front of the spine in subject 13); the slice-by-slice filling also blocks thin sheets
  of the spinal canal. On two of the low-contrast scans it blocks far too much (subject 18: 1.7 L,
  subject 24: 0.8 L), because there blood is hardly brighter than tissue. Those scans were not
  used to set anything.

Run by `uv run python scripts/phase3_bone.py` into `outputs/phase3/bone_blocker/`.

**To sweep in 6a (the user's decision):** the blocker's brightness level at 1.15, 1.25 and 1.4. A
lower one removes more bone but may block real vessels.
