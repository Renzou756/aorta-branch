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
| 6a | `phase3/sweep-tools` | Tools only, nothing real run: the settings list, running, scoring and saving each setting, a record of the user's picks, and the 3D viewer, shown on a synthetic aorta |
| 6b | `phase3/round1` | Round 1: run, look, and the user picks 2 or 3 finalists |
| 6c | `phase3/round2` | Round 2, trimmed to 18 runs (section 15); the user picks the winner and every setting |
| 7 | `phase3/finish` | Assemble the final pipeline: cutting, measuring, size rules (section 2) |
| 8 | `phase3/freeze` | Final settings, locked |

The held-out test and the dashboard come after this and are planned then.

### The contest (PR 6, the user's decisions)

"PR 6" elsewhere in this plan means 6a, 6b and 6c together. Tuning all six methods fully would
spend most of the effort on methods that lose, so it is done in two rounds.

**Round 1 (6b): every method with its most important lever, bone blocker off and on.** A method is
never judged without its main lever.

| Method | Lever | Why | Settings |
|---|---|---|---|
| Plain | Cutoff 50 / 40 / 30% | The only thing that changes what it follows | 6 |
| Two-step | Leak rule (thick part 8, 12 or 16 mm ball; whole piece over 2, 5 or 10 mL) | Whether it floods the spine or not | 12 |
| Wavefront | Max width 12 / 16 / 20 mm | When it stops; 12 mm lost big branches in subject 1 | 6 |
| Frangi | Threshold 0.15 / 0.2 / 0.3 / 0.4 | Finds the 2 mm branch lower, adds spine bars | 8 |
| OOF | Threshold 0.2 / 0.25 / 0.3 / 0.4 | The same | 8 |
| Wall scan | Ray 2 / 3 / 5 mm | What counts as a branch at all | 6 |

46 settings, about 30 to 45 minutes of computing on the user's laptop. The blocker runs at its
starting level. The user looks at one method at a time, then all six together, and keeps the best
2 or 3. A method that only just misses the final goes through.

**Round 2 (6c): the finalists, tuned in order.** Each step starts from the user's earlier picks.
Settings that probably work together are tried as small grids (every combination). Fills and the
wall scan run one separate track per cutoff (50, 40 and 30%), each with its own picks, and the
best of each track are compared last, which also picks the cutoff. Within a track: skin, the
method's own pair (two-step: leak rule x leak check; wavefront: ballooning x max width; wall scan:
ray), then the blocker (off, 1.15, 1.25, 1.4). Frangi and OOF: threshold x blocker level as one
grid. After a method's last step, its first step is re-run at the final picks; if the pick there
changes, it goes round once more. This does not guarantee the best combination: settings in
different steps can still interact. **Trimmed by the user after round 1: see section 15.**

**Scores** (synthetic aortas): found, missed, false (all, and only those at least 5 mm long, since
shorter ones are dropped later), and how far each start lies from the true ostium. **Real scans:**
candidates and their volume per setting, not accuracy; subjects 16, 18 and 24 shown apart.

**The viewer** is a local page that shows one method, one step and one scan at a time: the
settings of that step side by side in 3D views that turn together, the step's scores above, and
next and previous buttons for the scans. The aorta is grey and blocked bone faint. Rotating GIFs
were considered: they also need a 3D renderer, and every view would be its own file seen from a
fixed path. The pages are large, so they stay out of git.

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
- **Nothing is locked.** `configs/detect.yaml` holds starting values.
  The fill-only sweep of this PR (`configs/fill_sweep.yaml`, `scripts/phase3_fills.py` and
  `outputs/phase3/fill_sweep/`) was removed in PR 6a: it predated `phase3/no-cutting`, and the
  contest replaces it.
  Settings are picked by comparing, not up front. The leak-check and width
  sweeps were added during the build, after the first pictures.
- **All picking happens in PR 6** (the user's decision), for every method at once. Until then
  every value is a starting value, including the two-step leak check (15 mm) and leak rule
  (thick part, 12 mm ball). PRs 3 and 4 only build methods.

**To sweep in PR 6 (the user's decision; see "The contest"):** the brightness cutoff of the three
fills and the wall scan, at 50, 40 and 30% of the way from tissue to blood. A lower one may catch the 2 mm branch at
1.5 mm voxels, with more leaking. `configs/preprocess.yaml` stays frozen at 50%: preprocessing only
records the cutoff, so the sweep is done in Phase 3's own settings (`detect.yaml`).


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

**To sweep in round 2 (the user's decision):** the blocker's brightness level at 1.15, 1.25 and 1.4. A
lower one removes more bone but may block real vessels.

## 13. PR 6a: the contest's tools

Nothing real is run in this PR. `uv run python scripts/contest.py round1 --demo` runs round 1 on
the synthetic aortas only, to show that the tools and the viewer work.

- `configs/contest.yaml`: the steps of each round. A step is one method and the settings shown
  side by side; every combination of its "vary" axes is run. Round 2 is written in 6c.
- `src/aorta_branch/contest.py`: runs a step on every case, scores it, saves each setting's
  candidates to `data/processed/contest/` (gitignored) and writes the viewer pages. Inputs are
  built once per case and per setting that changes them (cutoff, cut ends, bone blocker).
- **The cutoff is now a detection setting** (`cutoff_fraction` in `detect.yaml`, starting at
  0.5). Phase 2 recorded its cutoff at 0.5 in the frozen `preprocess.yaml`; at 0.5 the two agree
  (a test checks it), and the contest can change the detection one without touching Phase 2.
- `configs/picks.yaml`: the user's picks and finalists, written by `contest.record_pick` and
  `contest.record_finalists`. Empty until 6b.
- **Scores** (`score.details`): found, missed, false; false candidates that reach at least 5 mm
  from the aorta (straight-line distance, so a branch running along the aorta counts as short);
  and the distance from each found start to the true ostium.
- `src/aorta_branch/viewer.py`: the 3D pages, drawn with plotly (new dependency, MIT licence;
  chosen by the user over hand-written three.js). Up to four panels with a menu each, turning
  together, at one fixed scale. Candidates starting within 3 mm of each other share a colour, so a
  branch keeps its colour across panels. Surfaces of more than 20,000 voxels, the aorta and bone
  are drawn coarser to keep pages quick.

## 14. PR 6b: round 1

`uv run python scripts/contest.py round1` ran the 46 settings on the synthetic aortas and on the
20 training scans. Scores are in `outputs/phase3/contest/round1/` (one synthetic and one scans
table per method); candidates and viewer pages are in the disposable cache. Low-contrast subjects
16, 18 and 24 are shown last on each step and marked "not for choosing".

Changes made while running it:
- **Memory:** inputs of every setting stayed in memory (14 GB of 32), so only the two most
  recently used sets are now kept (`InputCache(max_variants=2)`); older ones are rebuilt if needed.
- **Page size:** flood fills give surfaces of millions of voxels, and the first pages reached
  360 MB and ran out of memory while being written. Surfaces are now stored as packed binary
  (base64) instead of lists of numbers, and grow coarser with the cube root of their size.
  Normal scans' pages are now about 15 to 35 MB; subject 18 (low contrast) about 150 MB.
- `--pages-only` redraws pages from saved results without running anything.

The user looks at one method at a time, then picks 2 or 3 finalists, recorded in
`configs/picks.yaml` with `contest.record_finalists`.

**The user's picks (by eye in the viewer):** three finalists go to round 2.

| Finalist | Round 1 pick |
|---|---|
| Wavefront | max width 12 mm, bone blocker off |
| Frangi | threshold 0.2, bone blocker on |
| OOF | threshold 0.3, bone blocker on |

Plain fill, two-step fill and the wall scan are out. Seen while choosing, kept for later:
- The bone blocker takes only the bright outer rind of the spine; the softer inside stays above
  the fills' cutoff (subject 3). The user kept the blocker as it is.
- With the blocker on, the blurred edge left around blocked bone gives wavefront and two-step 4
  long false branches on the synthetic aortas (scenes "leaks" and "vertebra").
- Tiny specks next to the wall (subject 5: 24 candidates under 5 mm, 0.08 mL in all) are dropped
  by the finish step's size rules. A volume floor (about 8 µL, below the 16 µL of the smallest
  branch that counts) is to be revisited in PR 7.

## 15. PR 6c: round 2, trimmed (the user's decision)

The planned round 2 (three cutoff tracks for each fill, every setting stepped in order, one loop
back) would have been about 86 runs for these three finalists. Round 1 had already answered most
of its questions, so the user chose to sweep only what it left open: 18 runs, looked at in one
sitting.

| Finalist | Swept | Runs | Why |
|---|---|---|---|
| Frangi | threshold 0.2 / 0.25 / 0.3 x blocker level 1.15 / 1.25 / 1.4 | 9 | 0.15 floods (604 mL even with the blocker on), 0.3 misses 2 fake branches; the blocker halves the volume, so how much it blocks matters |
| OOF | threshold 0.25 / 0.3 x blocker level 1.15 / 1.25 / 1.4 | 6 | 0.25 finds all 32 fake branches, 0.3 misses 1 at half the volume; 0.2 floods, 0.4 misses more |
| Wavefront | cutoff 50 / 40 / 30% at max width 12 mm, blocker off | 3 | its one weakness is the smallest fake branch, which only a lower cutoff could catch |

Not swept, with the reason:
- **Blocker off** for Frangi and OOF: it lost in round 1.
- **Blocker for wavefront:** it changed nothing on real scans (162 against 164 mL) and added
  4 long false branches on the fakes. It stays off.
- **Wavefront max width and ballooning:** wavefront is already clean (about 10 mL per scan). They
  are tuned only if a lower cutoff leaks, as a short follow-up.
- **Skin:** it mostly changes tiny specks by the wall, which the finish step's size rules drop.
- **Everything else** (cut ends, tube sizes, ripples, kernel gap and dim limit): not about the
  methods, or unlikely to change the winner. They keep their starting values.

The user then picks the winner and its settings, recorded in `configs/picks.yaml`.

**The user's pick: OOF, bone blocker on at level 1.15, threshold 0.3** (recorded in
`configs/picks.yaml`). It is the baseline: any further tuning of OOF is compared against it.
Why it beat wavefront (cutoff 40%), which found all 32 fake branches against OOF's 31: on the 17
normal scans OOF finds 34 sizeable candidates (0.2 to 0.3 mL or more) that wavefront never reaches,
most as bright as blood and away from bone; on subject 1 these include vessels that look like the
renal arteries and a front branch such as the SMA. Wavefront finds 8 that OOF lacks. The fakes are
simple tubes and do not test the crowded places where wavefront stops.
Known weak spots of the pick, for the next PR: the vertebra's bright ring is taken for a branch
when the blocker misses it (subject 11), and the smallest fake branch (2 mm wide at 1.5 mm voxels,
the held-out cohort's spacing) is missed at 0.3 but found at 0.25.

## 16. PR 6d: tuning the winner, OOF (the user's decisions)

The baseline is the round 2 pick: OOF, bone blocker 1.15, threshold 0.3. Everything here is
compared against it, shown in the same view. Two new settings, both off by default so the
baseline is unchanged:

- **`kernels.merge_touching`:** candidates whose voxels touch become one. A vessel running beside
  the aorta can cross the thin counting layer several times and come out as several candidates
  (subject 2: one vessel as three; on the 17 normal scans 28 vessels were split by OOF, 7 by
  wavefront). The joined candidate keeps the start of the piece that comes closest to the wall.
  Risk: two separate branches that touch would become one; the synthetic "close pair" stays two.
- **`bone_blocker.margin_mm`:** the blocker also takes this much around the bone it finds.
  Blurring leaves a rim around bone that is as bright as blood (subject 11: OOF followed a
  vertebra's ring; on that scan level 1.05 with 1.5 mm reached 74% of the ring and none of the
  vessel candidates). The blocker level may now go below 1, since in some scans the shell is no
  brighter than blood.

**Round 3** (`configs/contest.yaml`): the baseline, then pieces joined, with blocker level 1.15 /
1.05 / 0.95 x margin 0 / 1.5 / 3 mm x threshold 0.25 / 0.3. 19 runs. Things to check by eye: the
vertebra ring on subject 11, the lumbar artery pairs on subject 12 (real branches the blocker must
not remove), the split vessel on subject 2, and the smallest fake branch.

**Round 3 results** (17 normal scans; threshold 0.25, pieces joined unless noted):

| Setting | Fakes found | Short false | Reach 5 mm | Volume | Subject 11 ring left | Subject 12 lumbar pairs |
|---|---|---|---|---|---|---|
| Baseline (1.15, no margin, 0.3, not joined) | 31/32 | 3 | 205 | 102 mL | 21% | 8/8 |
| 1.15, 1.5 mm | 32/32 | 0 | 196 | 162 mL | 56% | 8/8 |
| 1.15, 3 mm | 32/32 | 0 | 194 | 158 mL | 45% | 8/8 |
| **1.05, 1.5 mm (winner)** | **32/32** | **0** | **191** | **147 mL** | **0%** | **8/8** |
| 0.95, 1.5 mm | 32/32 | 0 | 179 | 126 mL | 0% | 8/8 |
| 0.95, 3 mm | 32/32 | 0 | 174 | 123 mL | 0% | 7/8 |

Joining turns subject 2's split vessel into one candidate in every setting. Any margin removes
the 3 short false candidates on the fakes. Threshold 0.3 misses the smallest fake branch at 1.5 mm
voxels.

**Winner (the user's pick): OOF, bone blocker level 1.05, margin 1.5 mm, threshold 0.25, pieces
joined.** It is the mildest setting that clears subject 11's vertebra ring, it keeps the lumbar
pairs and every fake branch, and its smaller margin spares two candidates that hug the spine on
subjects 3 and 12, which a 3 mm margin removes or shortens. These are the final OOF settings;
PR 8 freezes them in `configs/detect.yaml`.

## 17. PR 7: the finish and the whole pipeline (the user's decisions)

The contest's winner, OOF with the round 3 pick, gives candidates. The finish turns each into a
measured branch, as the challenge asks (`src/aorta_branch/finish.py`; settings in the `finish`
section of `configs/detect.yaml`):

1. **Trace.** The candidate is sliced into layers one voxel thick by how far each voxel is from
   the candidate's start, travelling inside the candidate. The middle of each layer is the
   centre line. When a layer falls into two pieces, each at least a quarter of the size of the
   larger (`split_share`), the branch splits there; the larger piece is followed.
2. **Ostium.** OOF's candidates never touch the aorta (on subject 7 they start 2.1 to 3.2 mm
   out: OOF cannot score a tube where it joins the aorta). So the first 3 mm of centre line is
   extended back until it meets the aorta. If it would meet it more than twice the straight
   distance away (a vessel lying beside the aorta), the nearest point of the wall is used.
3. **Seed and direction.** The seed is the centre line 5 mm from the ostium; the direction is a
   straight line through the ostium and the centre line up to the seed.
4. **Radius at the seed.** A cut across the vessel, sampled every 0.2 mm up to 8 mm out
   (`section_radius_mm`). The vessel is what is brighter than half way between this patient's
   tissue and the vessel's own peak, without the aorta; radius = sqrt(area / pi). The vessel's
   own peak, not the aorta's blood, because small vessels blur dimmer than the aorta.
5. **Rules** (the challenge's): a branch that cannot be followed 5 mm from the ostium is dropped
   (along the vessel, so one lying beside the aorta counts), and so is one under 2 mm across at
   the seed (the user's choice: measured at the seed, the one clean measurement). A third rule,
   the volume floor, drops a candidate under 8 µL in all (`min_volume_ul`, the user's choice;
   see below).

Kept branches are named `branch_001`, ... from head to foot. The pipeline
(`src/aorta_branch/pipeline.py`) runs preprocessing, the detection input, OOF and the finish on
a CT and mask and writes the challenge's JSON. Its settings were `configs/detect.yaml` with the
round 3 pick on top until PR 8 wrote the pick into the config (section 18).

**Viewer** (the user's choices): each kept branch is solid where it is measured (to 10 mm or its
first split) and see-through beyond; a dot marks each ostium and an arrow each direction, with
the name and radius. Dropped candidates are not shown.

**Synthetic aortas** (final settings, both voxel sizes): every branch is kept once, with no
extras. For branches leaving straight out, the ostium is within 0.6 mm (0.8 mm voxels) and
1.5 mm (1.5 mm voxels) of the truth, the direction within 14 degrees, and the radius within 12%
for radii of 1.5 mm and more. The 2 mm branch reads wide (radius 1.1 and 1.3 mm instead of 1.0),
so it is never dropped as narrow. Known limits: a branch that bends within its first 5 mm gets
the direction of its first 5 mm, not of its very start (curved branch 15 to 17 degrees, the
branch passing the vertebra 20 to 38 degrees, the one lying beside the aorta 54 to 60 degrees),
and the trunk's split reads at 10 to 11 mm instead of 7 mm (the two daughters stay joined in
the layers until they separate).

**Training scans** (`scripts/phase3_finish.py`, tables in `outputs/phase3/finish/`). On the 17
normal scans OOF gives 230 candidates: 171 are kept, 30 dropped as too short, 26 as too
narrow and 3 as too small (the volume floor). Every narrow one measures 1.6 to 2.0 mm across,
just under the line; every kept one is 2.0 mm or more. The three low-contrast stress scans (not
used for any choice) keep 12 of 31, 14 of 132 and 1 of 22.

**The volume floor** (decided from the count, the user's choice): among the kept branches of the
normal scans, 3 are smaller than 8 µL (subject 4: 2.1 µL; subject 25: 5.5 and 2.5 µL), so the
size rules alone do not remove every speck. They pass the 5 mm rule because the gap between the
wall and the candidate's start counts as followed. The stress scans keep 9 more. The smallest
real branch that counts (2 mm across, followed 5 mm) is about 16 µL, and still about 9 µL if
OOF's candidate starts 2 mm out, so the user chose to add an 8 µL floor (`min_volume_ul`). With
it, those 3 (and the stress scans' 9) are dropped as too small, and every synthetic branch is
still kept.

**Time and memory** (the whole pipeline from the raw files, a fresh process per scan, on this
laptop): subjects 1, 7 and 13 take 12 to 14 s with a peak of 0.5 to 1.1 GB; subject 25, the
largest, takes 56.5 s and 2.0 GB. The challenge's target is 60 s per case on 4 cores and 8 GB.

## 18. PR 8: the settings frozen

`configs/detect.yaml` is now the final recipe, frozen at version 1, the same rule as
`configs/preprocess.yaml`: any later change must be justified and raise the version. It holds:

- `method: oof`, a new line: the method the pipeline runs (the user's round 3 pick).
- The user's round 3 settings: bone blocker on, level 1.05, margin 1.5 mm; OOF threshold 0.25;
  touching pieces joined.
- Everything else as it was. Settings only other methods use keep their starting values, so
  those methods can still be run.

Before this, the pipeline read the old starting values from `detect.yaml` and put the pick from
`configs/picks.yaml` on top. Now it reads `detect.yaml` alone; `picks.yaml` stays as the record of
each round's pick.

**The contest stays replayable.** Every round started from the old starting values, so they are
kept, unchanged, in `configs/contest_start.yaml` (version 0). The contest, the earlier method
scripts and each method's tests read that file, so they give the same results as before. A test
checks that `detect.yaml` equals `contest_start.yaml` plus the round 3 pick, so the two can never
disagree.

**Nothing changes in the results.** The 20 training scans give byte-identical JSON files and
branch tables to PR 7's.

## 19. The held-out test (written before it is run)

The 5 annotated cases (19 to 23) are run once with the frozen pipeline (section 18). This
section fixes how they are scored **before** any prediction is compared with an answer, so the
rules cannot be bent to suit the results. Nothing is changed after the run: whatever the numbers
are, they are the result. A later fix would be a new version that these cases can no longer
score fairly.

**What the answers are.** The organisers' annotations (`data/eval/case_*/annotations.json`, never
committed) are drafts: their notes say each case still needs expert review and that not every
branch has been found. They list 19 branches across the 5 cases, while the pipeline keeps about
10 per training scan. So a branch of ours with no answer near it is reported as **"not in the
reference"**, not as wrong, and precision is a lower bound. Recall (how many of their branches
we find) is the more trustworthy number. These facts and the field names were read after the
freeze; no answer value was looked at before the run.

**Pairing.** Each of our branches is paired with at most one answer branch and each answer with
at most one of ours, closest ostia first. A pair counts if the ostia are at most **5 mm** apart
(the user's choice; about 3 voxels at these scans' 1.5 mm). **10 mm** is reported as a looser
second view. A chart shows how the counts change as the distance goes from 1 to 15 mm.

**Numbers reported**, per case and pooled over all 5 cases:

- **Branch finding** (the challenge's 45%): matched, ours not in the reference, answers missed;
  precision, recall and F1.
- **Ostium error** (25%): distance between paired ostia, in mm.
- **Branch quality** (15%): whether our seed lands inside the paired answer's branch outline
  (its label in `daughters#_draft.nii.gz`, at the nearest voxel); the distance between seeds;
  the angle between the two directions; and our radius minus theirs. Answers with no radius
  (`null`, which their notes say means unresolved) are left out of the radius numbers and
  counted.
- **Speed and memory** (10%): a fresh process per case from the raw files, as a user would run
  it. Its JSON must equal the scored one.

**Pages.** One 3D page per case shows our branches with the answers' ostia and directions in
red, so the unmatched ones can be looked at by eye. That look is reported separately, as
"looks correct", and changes no number.

**Code.** `src/aorta_branch/evaluate.py` (reading the answers, pairing, the numbers), tested only
on synthetic aortas, and `scripts/heldout.py`, which runs everything and writes
`outputs/heldout/` (our predictions, tables, the chart). The answers' files never leave `data/`.

The report must also repeat section 5: these cases are held out from this rebuild, not from the
original hackathon entry, whose team used them for development.

### Results (run once, after the rules above were approved)

The run used the frozen pipeline unchanged; the rules above were not touched afterwards. Tables
and the chart are in `outputs/heldout/` (`cases.csv`, `pairs.csv`, `curve.csv`,
`match_curve.png`, `timing.csv`, and our predictions in `predictions/`).

| Case | Ours | Reference | Matched | Ours not in reference | Missed |
|---|---|---|---|---|---|
| 19 | 5 | 3 | 3 | 2 | 0 |
| 20 | 5 | 4 | 3 | 2 | 1 |
| 21 | 9 | 3 | 3 | 6 | 0 |
| 22 | 8 | 6 | 5 | 3 | 1 |
| 23 | 3 | 3 | 1 | 2 | 2 |
| **All** | **30** | **19** | **15** | **15** | **4** |

- **Finding, at 5 mm:** recall **0.79** (15 of the 19 reference branches found), precision at
  least 0.50 (a lower bound, since the reference is an incomplete draft), F1 0.61. The 10 mm
  view gives exactly the same numbers: every pair is within 3 mm, and the 4 missed branches have
  none of ours within 11 mm (one is 11 to 12 mm away).
- **Ostium error** of the 15 pairs: median **1.2 mm**, worst 3.0 mm (under 2 voxels).
- **Seeds:** all **15 of 15** of our seeds land inside the paired reference branch's outline;
  median distance between seeds 1.1 mm.
- **Direction:** median angle **14°**, worst 28°. Seven pairs are between 18° and 28°.
- **Radius:** only 2 of the 15 paired reference branches have a radius (13 are unresolved), so
  this is two numbers, not a measurement: ours is 0.47 mm and 0.09 mm larger.
- **Speed and memory** (fresh process per case): 2.5 to 11.2 s, peak 345 to 733 MB. Each fresh
  run gave a byte-identical answer to the scored one.

What this does and does not show: the branches the organisers marked are mostly found and placed
within about 1 to 3 mm, which is the measured part. Whether our 15 extra branches are real
vessels the draft has not marked yet, or false finds, is not measured; the 3D pages
(`data/processed/contest/viewer/heldout/`, reference in red) are for a "looks correct" check
only. Directions are the weakest measured part. Five cases and 19 reference branches are a small
sample, so these numbers are rough.
