# aorta-branch: Phase 4 plan (the dashboard)

Agreed with the user on 2026-12-06. Sections 2–9 of the Phase 4 brief.

## 2. Goal

A free, public web app. A visitor uploads a CT and its aorta mask (or clicks "Try the synthetic
example"). The app runs the frozen pipeline and shows the branches it found in an interactive 3D
view, with every measurement, clear warnings when the scan is poor, and downloads of the
results.

The approved look is the Design canvas "aorta-branch dashboard mockup" (section 5), built from
real subject 2 data.

---

## 3. Hard rules (every PR)

1. **The algorithm is final.** Nothing changes detection or measurement. Every PR runs
   `scripts/check_unchanged.py` (section 8): the 20 development JSONs must be byte-identical to
   `outputs/phase3/finish/predictions/`. A progress callback or timing hook may be added to the
   pipeline only if this check still passes.
2. **No subject data is released.** No scan, mask, mesh, slice image, prediction or anything
   else derived from a subject goes onto the site or into a new committed file. The site's
   example is a synthetic aorta built at start-up (no file committed). Demo figures for
   presentations stay local unless the user says otherwise. **Amended by the user
   (2026-12-08):** screenshots and recordings of the app on a real development scan may be
   committed for the README (`docs/media/`, de-identified data, the scan's file name replaced by
   "Case A"; the scan files themselves never). The site still offers only the synthetic example.
3. **Library-first.** Logic is plain functions in `src/aorta_branch/`. `app/streamlit_app.py`
   only lays out the page and calls them.
4. **Dependencies.** One new runtime dependency: `streamlit` (the upload page and the free
   hosting). Flag it in the PR that adds it. Anything else new must be flagged and justified.
5. **Validation wording.** The app never claims accuracy for an uploaded scan. The "How it
   works" text may quote the held-out result as above, with "five scans is a small sample".
   The app carries "Research prototype · not for clinical use".
6. **Workflow.** One branch per PR from `main`; `uv run ruff check .`, `uv run ruff format
   --check .`, pyright and `uv run pytest` pass; CI green; the PR description reports `uv run
   pytest -m realdata` and the byte-identical check; after opening a PR, stop and wait for
   review. Never merge. Propose first, build second (CLAUDE.md working rule 1).

---

## 4. Hosting

**Streamlit Community Cloud** (free; the user's choice). It deploys from the public GitHub repo.

- Limits (approximate; Streamlit says they may change without notice): up to 2 CPU cores, about
  2.7 GB of memory, 50 GB storage. Memory is the tight one: the pipeline's worst measured case
  is subject 25 at 2.0 GB on the user's laptop; typical scans are well under 1 GB. Runs may be
  slower than on the laptop.
- The app sleeps when unused and wakes on the next visit (a short wait).
- Uploaded files are held in memory by Streamlit; write them to a temporary folder at once and
  drop the in-memory copy, so they don't count twice.
- The upload size cap (`.streamlit/config.toml`, `server.maxUploadSize`, default 200 MB) is
  128 MB per file, with two voxel limits, set in PR 4 from measured memory (section 10).
- Rejected: Hugging Face Spaces (compute Spaces now need a paid plan), Vercel (4.5 MB request
  and response limits on functions, 2 GB memory cap on the free plan).
- To check in PR 4: which dependency file Community Cloud reads for this repo (uv.lock if
  supported; otherwise a `requirements.txt` exported with `uv export`), and the Python version
  setting (3.12).

---

## 5. What the dashboard looks like

The approved look is the Design canvas **"aorta-branch clinical v2"**
(claude.ai/artifact/LYQNJHRUgw38x45yrcFqLy), built on real data (subject 2's scan and mask, and the
frozen pipeline's committed output for subject 2). It adds, from the reference check
(`reference_check.md`, decisions recorded there): a small **cross-section** image in the findings
panel, cut perpendicular to the selected branch at its seed, with the measured diameter drawn to
scale and a 5 mm bar; a **slider** in every slice panel (needed on touch screens and for the
keyboard); **a corner button to maximize** a panel (no double-click: it fired when people clicked twice on a slider or in an image); the diameter labelled
**area-equivalent**; and one fixed **CTA window** (W 700 / L 200). Clock positions and
window/level presets were tried and removed by the user's choice. UI copy is terse. The earlier canvas ("aorta-branch dashboard mockup") keeps
the calm, flashy and first clinical screens for reference. Both canvases are private: they
contain subject 2's anatomy. Where this section and the v2 canvas differ, the canvas wins,
except for the branch shapes (5.6).

### 5.1 Design rules (the user's references: impeccable.style, taste-skill, uizze, thinkui, outclass)

- It should read as clinical software: the standard radiology four-panel layout, anatomical
  terms (anterior, posterior, superior, inferior, left, right), "Research use only. Not for
  diagnostic use." in the header.
- Integrated, not boxed: panels are separated by 2 px gutters and hairlines, never cards inside
  cards. No hero-metric tiles, chips, side-stripe borders, hairline-plus-wide-shadow, gradients,
  glows, pulsing dots, emoji or all-caps labels. Plain copy.
- **`DESIGN.md` is the design system** (sent with this brief; committed at the repo root in PR 2).
  Every font, colour, size, radius, spacing and motion value in the interface comes from it, and
  PR reviews check against it, as Impeccable's "not in DESIGN.md" rules require.
- Fonts: Atkinson Hyperlegible Next (interface) and Atkinson Hyperlegible Mono (every number),
  chosen for legibility of easily confused characters in coordinates (the user compared it with
  IBM Plex side by side and chose Atkinson). Scale 12 / 13 / 14 / 16 /
  18 / 26 px; nothing under 12.
- Colours, all text ≥ 4.5 : 1 on its surface (ratios in `DESIGN.md`): viewports #000000; chrome
  #0C1015 / #0A0D11; hairlines #1A1F26; text #D7DCE2, strong #F1F3F6, muted #8B949E. Plane
  colours follow the 3D Slicer convention: axial red #E35D5D, coronal green #5DBB7A, sagittal
  yellow #E2C04D. Branch colours in order: #5B9BF8, #F59E4C, #43C59E, #B48CF2, #EF6F9B. Cut ends
  #E0A458. Good status #4CC285. Focus ring #8AB4F8 on every control.
- Radii: 2 (swatches), 6 (controls, rows), 10 (floating containers), pill. "Research use only.
  Not for diagnostic use." appears once, in the header. Under 900 px the four panels stack and
  the findings move below; check at 1440, 1024, 768 and 390 px.
- Motion: ease-out only, 150–600 ms, with a meaning (the opening sweep, branches growing, planes
  gliding to a branch). Numbers never animate. Everything is skipped under
  prefers-reduced-motion. No bounce.

### 5.2 Header and toolbar

- **Header**: line mark, "aorta-branch", the case name (the uploaded CT's file name without
  `.nii` / `.nii.gz`; "Synthetic example" for the example; the mockup's case name is a
  placeholder), and in mono the study line ("CT
  angiography · 512 × 512 × 400 · 0.70 × 0.70 × 0.80 mm · 6.0 s"; placeholder values). Right: "Research use only.
  Not for diagnostic use.", JSON / CSV / Report exports, and the one light primary button,
  **New scan**.
- **Toolbar** under it: layer switches (Aorta, Ostia, Directions, Labels, Cut ends, Planes, Mask
  outline, Crosshair), **Reset planes**, an Orbit switch (off by default), and 3D views
  Anterior / Left / Posterior / reset camera.

### 5.3 New scan (upload)

**New scan** slides in a panel from the right over a dimmed screen: two drop zones (CT
angiogram, Aorta segmentation; NIfTI, same grid; file name and size with "Loaded"), the
**Find branches** button, "Or try the synthetic example", and the privacy line ("Files are
processed on the app's server, deleted when the run ends, and never stored."). With no scan
loaded (first visit), the panel is open. While running it shows the five steps (Checked the
files, Prepared the scan, Found branches, Measured them, Built the 3D view) and the time. (A
"grainy scan, about a minute" note was planned and dropped in PR 4: noise does not predict run
time; section 10.) Input errors (unreadable
file, different grids, empty mask, a transform that isn't a rotation) are shown in the panel in
plain language and stop the run.

### 5.4 The four panels (MPR), all live

- **3D** (top left): the aorta see-through; each branch as everything the method found, the
  measured stretch (up to 10 mm from the aorta, or its first split) solid in its colour and the
  rest faint at opacity 0.25 (`Branch.measured` / `Branch.rest`, `viewer.REST_OPACITY`); ostia as
  white dots ringed in colour; 18 mm direction arrows; both cut ends dashed amber with a faint
  fill; numbered badges, the selected one a filled pill "Branch N"; an orientation marker
  (L/R, A/P, S/I in the plane colours). The three slice planes are drawn as squares over the
  80 mm field, meeting at the cursor. Opening: an axial plane sweeps down the aorta and each
  branch grows out of the wall as the plane passes its ostium.
- **Axial, coronal, sagittal**: each panel is **cut live in the browser** from the scan through
  the cursor, over an 80 mm field centred on the selected ostium, CTA window W 700 / L 200,
  radiological orientation (patient right on the image left; anterior or superior at the top).
  Overlays: panel title with its plane colour and the plane position ("z 123.45 mm"),
  "W 700  L 200", orientation letters on each edge, a 10 mm scale bar, crosshairs in the other
  two planes' colours with a gap at the centre, the mask outline (marching squares on the
  resampled mask), a ring on every ostium that lies within 1.5 mm of the plane, and **the
  branches' own 2D masks, updated live as the planes move**: each branch in its colour, the
  measured stretch as a solid outline with a light fill and the rest faint (same split as 3D),
  with its own layer switch ("Branches in slices").
- **Interaction, all in the browser**:
  - drag in a slice panel: moves the crosshair (the other two planes) to that point;
  - scroll in a slice panel: steps that plane by one voxel per wheel notch (Shift: five), **only
    after you click into that panel** (a thin frame in the plane colour shows it; leaving the
    panel releases it), so the wheel never hijacks page scrolling. Trackpad deltas are summed
    (one step per 60 px), and the plane stops at the edge of the scan. Wheel up moves toward
    superior / posterior / left;
  - drag a plane's edge in 3D: moves it along its axis (only when the axis shows at least 2 px
    per mm on screen; otherwise the drag rotates the view);
  - drag elsewhere in 3D: rotate; scroll: zoom (again only after clicking into the 3D panel);
    click a branch: select it;
  - selecting a branch (3D, list, arrows) glides the cursor and field to its ostium over 480 ms.
  - **Reset planes** (toolbar, crosshair icon) glides the three planes and the slice field back
    to the selected branch's ostium. The separate reset icon after Anterior / Left / Posterior
    resets only the 3D camera.

### 5.5 Findings panel (right)

- **Findings**: the branch list, superior to inferior (colour dot, name, origin wall and z,
  diameter). Clicking selects.
- **Selected branch**: previous / next buttons; Diameter (large; it simply changes, no counting
  animation, which looked like twitching), Origin
  ("Right anterolateral wall"), Course ("Right, slightly inferior"), Ostium, Seed and Direction
  in mono, and the coordinate note (LPS: +x left, +y posterior, +z superior).
- **Draft report**, "Generated from the measurements": one sentence per branch, the selected one
  brighter, e.g. "Branch 3 arises from the right anterolateral wall at z 123.5 mm, measures
  5.00 mm and courses to the right, slightly inferiorly." Then "Both ends of the mask are cut
  planes, not branch origins." The origin wall is the side of the aorta the ostium sits on,
  from the angle between the mask's centroid on that axial slice and the ostium (eight sectors).
  Course: components with |c| ≥ 0.5 are named, 0.25 ≤ |c| < 0.5 are "slightly".
- **Image quality**: Adequate / Limited / Low ("Check" until Phase 5), with contrast-to-noise, in-plane spacing, slice
  spacing and whether the mask is continuous. A problem or caution adds a warning line at the top
  of the panel in plain language (rules from `phase1.FLAG_CHECKS`, no new thresholds; e.g.
  subject 16: "Blood stands only 2.4 times the noise above the surrounding tissue, so vessels are
  hard to tell from tissue. Real branches may be missed, some branches found may not be real,
  and the 3D view may be incomplete.").

### 5.5b Status bar (bottom)

A 28 px bar across the full width, toolbar colour with a hairline on top, 12 px muted text: left,
the crosshair position in mono, updated live as the planes move ("Crosshair  x 12.34  y −56.78
z 123.45 mm · LPS"); right, the method name only ("OOF tube filter"; the user dropped "no ML" and the held-out
figure as not useful there). It ends the screen like
clinical viewers do, instead of the panels running into the window edge. No CT values are shown
under the cursor: the browser only has the 8-bit windowed image, not Hounsfield units.

### 5.6 How it is built (decided)

- **Each slice panel caches its image** and re-cuts only when its own plane (or the field) moves;
  input is drawn at most once per screen refresh (`requestAnimationFrame`). Without both, every
  slider step re-cut all four images, the browser fell behind, panels the user wasn't touching
  flickered and the visible frame lagged (found in the mockup, checked in the canvas viewer).
- **The screen fills the browser window instead of a fixed size.** Header, toolbar and status bar keep their
  height; the four panels share the rest (`minmax(0, 1fr)` rows); the findings column scrolls
  inside itself. Minimum height 640 px (below that the page scrolls rather than squashing the
  CT images); under 900 px wide it stacks as in 5.1. In Streamlit: wide layout, its header and
  page padding hidden, and the component's height set from the browser window's height, since
  `components.html` needs a pixel height. (The mockup was first built at a fixed 1440 × 920 and
  overflowed full screen on laptops; fixed in the v2 canvas, checked at 1200 × 800, 1440 × 760,
  1440 × 1000, 1024 × 620 and 390 px wide.)
- **State changes are tracked in the component itself, never by comparing with the previous
  render's state**: the mockup's first version compared against `prevState`, which its runtime
  didn't pass, so every re-render restarted the animations (the twitching diameter).
- **One HTML component** (`streamlit.components.v1.html`) holds the whole results screen's
  interactive part: the 3D view, the three slice panels, the findings panel and the toolbar.
  Every drag, scroll, click and selection is handled in its JavaScript. **Nothing interactive
  goes through a Streamlit rerun**; only New scan / Find branches / the example call Python.
  (Streamlit reruns the whole script on each widget event, which would make the viewer lag.)
- **Reference files** sent with this brief: `DESIGN.md` (the design system), `engine4.js` (the 3D renderer) and
  `clinical_screen_reference.html` (the approved v2 screen's full source as of 2026-12-06: markup,
  the slicer with per-panel caching, atlas decoding, all interaction, the fit-to-window layout and
  the status bar). It is in the Design canvas's format (`{{ }}` holes, `sc-for` / `sc-if`, a
  `DCLogic` class), not plain HTML, and its `/_blob/...` addresses point at the mockup's private
  assets. Port from them; they are mockup code, not library code. **Keep them outside the repo
  (a sibling folder, `../phase4-refs/`) and never commit them**: the reference screen contains
  subject 2's ostium coordinates. Only `DESIGN.md` is committed (PR 2).
- **3D**: the mockup's WebGL renderer (`engine4.js`; no library), in
  `src/aorta_branch/static/viewer.js`. It replaces plotly here: same look as approved, picking,
  eased camera, draggable planes, and no 5 MB plotly.js. plotly stays for the Phase 3 pages.
- **Slices**: `scene.py` writes, next to the meshes, the scan cropped to the mask's bounding box
  ± 45 mm in-plane (all slices) at 8 bits in the CTA window, and the mask, as two lossless
  grayscale PNG atlases (one tile per axial slice), plus the voxel-to-mm geometry. The page
  decodes them once (`createImageBitmap` with colour conversion off; verified bit-exact) and cuts
  slices with inline trilinear sampling. A third atlas holds the branch labels (0 background,
  `2·id − 1` measured stretch, `2·id` the rest), sampled nearest-neighbour (labels must not be
  interpolated) and outlined per label with the same marching squares. Measured on a CPU-only test machine: about 6 ms to
  redraw all three panels, so dragging stays smooth. Subject 2's atlases are 3.0 MB (CT) and
  10 KB (mask).
- In the app, branch surfaces come from the pipeline's own voxels. (The mockup's branch shapes
  are a stand-in, drawn uniformly solid, because SimpleITK wasn't available in the mockup chat:
  the CT's bright vessel grown from each committed seed. The app must use `Branch.measured` and
  `Branch.rest`.)
- The uploaded scan only ever goes to the visitor's own browser and back; nothing is stored.

## 6. Code layout

| File | Holds |
|---|---|
| `src/aorta_branch/scene.py` | Prediction + prepared case → scene data: meshes in mm (via `viewer.surface`, coarser past a vertex budget; measured and rest separately), ostia, seeds, arrows, cut-end rings (via `ends.find_ends`), labels, origin walls; and the CT and mask PNG atlases with their geometry. Pure data, no HTML. |
| `src/aorta_branch/quality.py` | Input check (5.4) and scan-quality warnings (5.3, 5.5) for one scan: runs the Phase 1 measurements on that scan and applies `FLAG_CHECKS`; returns typed results with plain-language text and a level. |
| `src/aorta_branch/dashboard.py` | Everything the page shows, as functions: `run_upload` (input check → pipeline with progress callback → scene → quality → slices), the 3D component's HTML from scene data, the table rows, plain-words direction, the slices, the downloads. |
| `src/aorta_branch/static/viewer.js` | The WebGL renderer from the mockup (`engine4.js`), wrapped as `createViewer(glCanvas, labelCanvas, scene, colours, onPick, onCursor)`. |
| `src/aorta_branch/static/slicer.js` | Atlas decoding, live MPR slicing, overlays and slice-panel interaction (from the clinical screen's component code). |
| `src/aorta_branch/phantoms.py` | The synthetic aorta builder, moved from `tests/phantoms.py`; `tests/phantoms.py` re-exports it so no test changes. |
| `app/streamlit_app.py` | The page only (layout, widgets, calls into `dashboard.py`). |
| `.streamlit/config.toml` | Upload size cap, theme. |
| `scripts/check_unchanged.py` | The byte-identical check (section 8). |

---

## 7. PR plan

### PR 1: `phase4/scene-export`

- `scene.py` (section 6) and `scripts/check_unchanged.py`.
- Tests (synthetic): every ostium, seed, arrow and mesh vertex is in physical mm and matches the
  phantom's known branches within tolerance; labels follow head-to-feet order; cut-end faces lie
  on the mask's cut ends; the vertex budget is respected.
- **Done when**: tests, ruff, pyright pass; CI green; byte-identical check passes.

### PR 2: `phase4/app`

- Adds `streamlit` (flagged) and `DESIGN.md` at the repo root. `phantoms.py` move, `dashboard.py`, `static/viewer.js`,
  `static/slicer.js`, `app/streamlit_app.py`: header and toolbar (5.2), New scan panel with
  steps and input errors (5.3), the four live panels with all interactions (5.4), the findings
  panel without quality and report (5.5). Uploads go to a temporary folder deleted after the run.
- A progress callback in the pipeline, if needed, without changing results.
- Tests: Streamlit's `AppTest` runs the synthetic example end to end; bad uploads (different
  grids, empty mask, unreadable file) show their message and do not run; course words on known
  vectors; origin wall on a synthetic aorta with branches at known angles; the atlases (CT, mask,
  branch labels) decode to the cropped volumes exactly; a slice through a phantom branch shows
  its label at the right place and a slice through a phantom's known branch shows it at the right
  mm position; the component's HTML contains every branch, ostium and cut end.
- Local measurement, recorded in the PR: app peak memory and time on the largest development
  case and on subject 25.
- **Done when**: `uv run streamlit run app/streamlit_app.py` works on the example and on
  development cases; tests pass; CI green; byte-identical check passes. Stop for the user to
  try it.

### PR 3: `phase4/case-summary`

- `quality.py`: Image quality and the warning line (5.5). `report.py`: the draft report (5.5)
  and the JSON / CSV / Report (.txt, the user's choice) exports (5.2). The status bar (5.5b).
  `words.py` holds the shared wording helpers (moved out of `dashboard.py` so the report can use
  them).
- Moved to PR 4 (the user's decision, 2026-12-07): the grainy-scan time note (5.3), since its
  trigger needs the same run-time and memory measurement as the size guards.
- Light mode (added in PR 2b at the user's request): every new piece uses the chrome's colour
  variables and is checked in both modes; the CT panels stay black.
- Tests: synthetic scans with weak contrast and coarse voxels fire the right messages in plain
  language; a clean phantom shows no warning and "Adequate"; the report sentences match the
  JSON; downloads are well-formed.
- Local check, recorded in the PR: subjects 16, 18 and 24 show the weak-contrast warning; the
  other 17 match their Phase 1 flags (figure 6 table).
- **Done when**: tests pass; CI green; byte-identical check passes.

### PR 4: `phase4/deploy-demo`

- Measure on the 20 development scans: peak memory and run time against file size, voxel count
  and noise (the user's decision, 2026-12-07; subject 3 is the largest file, subject 25 the
  heaviest run). From it:
  - **Size guards**: a voxel-count check on the header as files arrive, refusing scans above a
    limit a bit over the worst development case in plain language; and the upload cap
    (`server.maxUploadSize`) a bit above the largest development file.
  - **The grainy-scan time note** (5.3), with its trigger set from what actually predicts run
    time (or dropped if nothing does). Moved here from PR 3. **Dropped** (section 10).
  - Done: `resources.py` and `scripts/measure_runs.py` measure; the limits and their reasons
    are in section 10.
- Deploy to Streamlit Community Cloud: dependency file, Python 3.12, privacy note, the "not for
  clinical use" pill. Confirm the limits on the real host. README: the app link and how to run it
  locally. **Done** (section 10): deployed from `main` (it reads `uv.lock`), limits confirmed,
  iPhone speckle fixed (#30).
- Demo figures (**figures only**: no presentation script, slides or speaker notes; the
  presentation, article and portfolio are made separately, the user's decision 2026-12-07).
  **Replaced by the user (2026-12-08)** with README media: the README now tells the whole
  project's story with the phases' committed figures, a full-screen still (dark and light) and
  three GIFs of the app on a real development scan shown as "Case A" (`docs/media/`, rule 2 as
  amended), recorded in headless Chrome.
- `docs/phase4_handoff.md` (local, like earlier handoffs) and `CLAUDE.md` marks Phase 4
  complete.
- **Done when**: the public app runs the synthetic example; the user uploads a development case
  to it and it runs within the limits (or the PR states which scans exceed them and what the app
  says); byte-identical check passes.

---

## 8. The byte-identical check

`scripts/check_unchanged.py` runs the pipeline on the 20 development cases and compares each
JSON byte for byte with `outputs/phase3/finish/predictions/subjectNNN.json`. It needs `data/`,
so it runs locally, never in CI. It prints one line per case and exits non-zero on any
difference. Every Phase 4 PR description reports its result.

---

## 9. Out of scope for Phase 4

Anatomical names for branches; any change to detection, measurement or the frozen configs; user
accounts; storing uploads; paid hosting; publishing subject-derived 3D views or images.

---

## 10. Limits (measured in PR 4, 2026-12-07)

**Why.** Streamlit Community Cloud gives about 2.7 GB of memory and 2 cores; a run that needs
more is killed. The limits refuse, in plain language, scans the app cannot run there.

**How it was measured.** `scripts/measure_runs.py` ran each of the 20 development scans in its
own fresh process, the way the app runs it (the upload's bytes held twice, the five steps, the
page's HTML and the downloads; `resources.measure_upload`), on 2 cores with every thread pool
capped at 2, twice each, and once more with all cores. Memory was sampled every 20 ms. Repeats
agreed within a few MB. The per-subject table and figures stay local (`outputs/phase4/measure/`,
git-ignored; rule 2); only these summary numbers are committed.

**What it showed.**

- Peak memory 0.47–2.04 GB (worst: the 1.5 mm scan with the longest aorta). It peaks in one of
  two places, set by a different size each:
  - preparing the scan (13 of 20, the 0.8 mm scans): about 110 MB + 28.5 MB per million voxels
    as stored (r = 0.99);
  - finding branches (7 of 20, the 1.5 mm scans): about 490 MB + 69 MB per million voxels after
    cropping to the aorta and resampling to 0.75 mm (r = 0.88).
  The larger of the two predicts every peak within about 60 MB, or above it. File size alone
  does not (a 25 MB compressed scan was the heaviest), nor does noise (ρ = 0.02).
- Streamlit adds about 50 MB (the synthetic example: 1.04 GB in the app, 0.99 GB alone). A
  finished run stays in memory (about 0.4 GB for the example) until its visitor leaves; two
  heavy runs at the same moment could exceed the host, accepted as unlikely (the user's call).
- Run time 3.4–41.6 s on 2 cores (1.0–1.9 × the time on all cores). Finding branches is
  proportional to the cropped voxels (r = 1.00), but preparation varies 7–21 s on the 0.8 mm
  scans with nothing measured explaining it. **Noise does not predict slow runs**: noisier
  scans ran faster (ρ = −0.44), so the grainy-scan note is dropped.

**The limits (the user's choice).**

| Limit | Value | Worst development scan | Predicted peak at the limit |
|---|---|---|---|
| Voxels as stored, from the header before any voxel is read (`dashboard.MAX_SCAN_VOXELS`) | 60 million | 54 million | about 1.8 GB |
| Voxels after cropping and resampling, from the mask before preparing (`dashboard.MAX_PREPARED_VOXELS`) | 25 million | 21.8 million | about 2.2 GB |
| Upload size per file (`server.maxUploadSize`) | 128 MB | 103.5 MB | (an int16 scan at the voxel limit is 114 MB) |

The header check catches a small compressed file that unpacks to a huge scan. The cropped
count uses the same box and grid as preparation, from the mask as uploaded, so it never
undercounts (it matched preparation exactly on 17 scans and was higher on 3 with stray mask
pieces).

**Confirmed on the host (2026-12-08,
[aorta-branch.streamlit.app](https://aorta-branch.streamlit.app/)).** The synthetic example ran in
13.9 s (9 branches). The user uploaded the largest file (30.5 s, the same as the 2-core
measurement) and the heaviest run (54.7 s, against 41.6 s locally); neither ran out of memory.
The upload boxes show the 128 MB cap.

**Found on the host: speckle on iPhones** (fixed in #30). Safari adds slight random noise to
canvas reads against fingerprinting, and the page read its slice atlases through a canvas, so
background label 0 became branch 1 in specks. `slicer.js` now reads the PNG pages itself
(`readPng`, with the browser's `DecompressionStream`); checked on the user's iPhone.
