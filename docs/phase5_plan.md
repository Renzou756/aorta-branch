# aorta-branch: Phase 5 brief (release)

Written 2026-12-08 for a fresh Claude Code chat. Give it as a file, not pasted text. Repo:
`Renzou756/aorta-branch` (public). The old hackathon repo `ahmedzk123/neuromancer` is background
only; never edit or copy from it.

This brief contains no subject data, so it may be committed as `docs/phase5_plan.md`.

---

## 0. Where the project stands

| Phase | Status |
|---|---|
| 1 Data analysis | Complete (#2–#4). `notebooks/01_data_analysis.ipynb`. |
| CI | Complete (#5–#6). Seven required checks; `typecheck` (pyright) reports but is not required. |
| 2 Preprocessing | Complete (#7–#10). `configs/preprocess.yaml` frozen at version 1. |
| 3 Algorithm | Complete (#11–#22). OOF tube filter; `configs/detect.yaml` frozen at version 1 (version 2 after D7 removed the losing methods' settings). |
| Held-out test | Complete (#23). Run once. Final. |
| 4 Dashboard | Complete (the user, 2026-12-08). Streamlit app on Community Cloud. |
| **5 Release** | **This brief.** |

**Read first:** `CLAUDE.md` ("Next steps"), `docs/phase4_plan.md` and `docs/phase4_handoff.md`
(local). They record what Phase 4 actually shipped and anything it carried over. Where they
disagree with this brief on facts (file names, PR numbers, what exists), they win; tell the user
what differed.

**Held-out headline (locked, quote exactly):** 15 of 19 reference branches found within 5 mm
(recall 0.79, precision at least 0.50 against an incomplete draft reference), ostium error median
1.2 mm (worst 3.0 mm), all 15 seeds inside the reference branch, direction median 14° (worst 28°).
Five scans is a small sample. These cases are held out from this rebuild, not from the original
hackathon entry.

---

## 1. Goal

Make the repository releasable: a stranger (a judge, a clinician, an engineer) can read what it
does, install it with one command, run it with one command, and find an honest account of how
well it works. Nothing derived from a real subject stays publicly visible unless the user has
decided to keep it.

Six work items:

| | Item | Output |
|---|---|---|
| A | Privacy review | Inventory, then PR `phase5/privacy` |
| B | Duplicate data folders (training 19–23) | Local audit and cleanup; no PR unless docs change |
| C | The middle image-quality word ("Check") | PR `phase5/quality-label` |
| D | Cleanup: Claude Code reviews and tidies its own code against a ten-point checklist; pyright made required | Review list, then four PRs ordered by risk (`phase5/cleanup-*`) |
| E | Packaging: one setup command, one run command, clean-machine check | PR `phase5/packaging` |
| F | Write-up and release | PR `phase5/write-up` |

---

## 2. Hard rules (every PR and every local step)

1. **The algorithm is final.** Nothing changes detection or measurement. Every PR runs
   `scripts/check_unchanged.py` and reports its result. The 20 development JSONs must stay
   byte-identical (section 11 covers the switch to hashes).
2. **No new subject-derived files.** No new scan, mask, mesh, slice image, prediction or other
   subject-derived content in any commit, README, release asset or app page. New figures and
   screenshots use the synthetic example only. Existing files are handled by section 4.
3. **Things only the user does** (write the exact steps in the PR description instead): rewrite
   git history or force-push; create, move or delete tags, releases or branches on GitHub; change
   repository settings (visibility, branch protection, required checks); edit or delete PR,
   issue or comment text on GitHub; redeploy or change the Streamlit Community Cloud app's
   settings.
4. **Nothing in `data/` is deleted** without the user's explicit yes in chat for the exact list
   of paths (section 5). Prefer moving to a quarantine folder over deleting.
5. **Never open the held-out cases' images or annotations.** The checksum guard stays in place
   (section 5 explains why it is still needed).
6. **Dependencies.** Phase 5 adds no runtime dependency. A dev-only tool, if needed, is flagged
   and justified in the PR. The cleanup adds no new scanners or linters (section 7).
7. **Validation wording.** Development cases: "looks correct" only. Synthetic aortas: measured,
   reported as synthetic. Held-out cases: the only measured result on real scans, quoted as in
   section 0 with "five scans is a small sample". "Research use only. Not for diagnostic use."
   wherever results are shown.
8. **Workflow.** Propose first, build second (CLAUDE.md working rule 1). One branch per PR from
   `main`; `uv run ruff check .`, `uv run ruff format --check .`, pyright and `uv run pytest`
   pass; CI green; the PR description reports `uv run pytest -m realdata` and the byte-identical
   check. After opening a PR, stop and wait for review. Never merge.

---

## 3. Decisions the user makes before building

Do sections 4.1, 5.1 and 5.3 first. All three are read-only. Then put these decisions to the
user, using the real numbers from them (how many files, which ones, what they show), with
`AskUserQuestion` where it fits. The "Recommended" column is the planning chat's suggestion, not
a decision. Do not build anything that depends on an unanswered decision.

| # | Decision | Options | Recommended | Blocks |
|---|---|---|---|---|
| D1 | Prediction JSONs (ostium coordinates) for the 20 development and 5 held-out cases | Keep public · remove from the current tree | Remove, and switch the byte-identical check to committed SHA-256 hashes. The coordinates are not identifying, but "nothing from a subject is public" is easier to state and defend than a list of exceptions. | A, D |
| D2 | Images of real anatomy: Phase 1 slice galleries, scan-derived image outputs in the notebooks, README media | Keep · remove from the tree and replace with synthetic · keep notebooks, replace only README media | Remove from the tree. README media becomes synthetic-example screenshots. Notebooks keep their text and aggregate plots, with anatomy images stripped and a note saying how to regenerate them locally. | A, F |
| D3 | Per-case numbers that describe acquisition, not anatomy (spacing, size, intensity range, contrast-to-noise, runtime per subject) | Keep · aggregate only | Keep. They are the evidence for preprocessing and identify nothing about a person. | A, F |
| D4 | Git history. The repo has been public, so removed files remain in history, in forks and in existing clones | Remove from the current tree only · also rewrite history | Current tree only, unless the data provider's terms forbid redistributing derived images. The problem statement has no data-use terms, so ask the user whether the organisers gave any. A rewrite changes every commit SHA (links in PRs and docs break) and cannot reach forks or clones. | A |
| D5 | Duplicate training folders 19–23 | Delete · keep | Delete, only if every file is byte-identical to its test copy and the checks in 5.2 pass. Quarantine first. | B |
| D6 | Middle image-quality word | Limited · Borderline · Fair · Caution · keep "Check" | **Limited** (see section 6) | C |
| D7 | Phase 3 methods that lost the contest (fills, kernels, wall scan, bone blocker and their scripts) | Keep in `src/` · move to `scripts/phase3/` · remove from `main` | Remove from `main`. The PR description and the write-up link the last commit that contains them, so the contest stays reproducible. | D, F |
| D8 | A challenge-style `run.py` (`python run.py --image … --aorta-mask … --output …`) | Add · skip | Add. It is about 20 lines, adds no dependency, and lets anyone who knows the challenge run it unchanged. | E |
| D9 | Code licence | MIT · Apache-2.0 · none | The user's call. MIT is the simplest; Apache-2.0 adds an explicit patent grant. The data is never covered by the code licence. | F |
| D10 | Credits for the original hackathon team | Names and roles · none | The user supplies names. | F |
| D11 | Local build leftovers (`.venv`, caches, the gitignored 3D viewer cache, scratch outputs) | Clear them · leave them | List with sizes, then the user picks. Never `data/`, never the reference JSONs kept for the byte-identical check. | B |

---

## 4. A: Privacy review

### 4.1 Inventory (read-only, no PR)

Sweep everything publicly visible and classify each item:

| Class | What | Examples |
|---|---|---|
| 1 | Images of real anatomy | PNG / JPG / GIF / SVG / MP4 / HTML rendered from a scan; notebook `image/png` outputs from real cases; README media |
| 2 | Per-case coordinates | Prediction JSONs; held-out per-case reports; any table with mm positions for a real subject |
| 3 | Per-case acquisition descriptors | Spacing, dimensions, intensity range, contrast-to-noise or runtime per subject |
| 4 | Aggregates | Plots and tables pooled across cases with no per-subject values |
| 5 | Synthetic or no data | Phantom figures, code, docs |

Where to look:

- `git ls-files` (every tracked file), including `outputs/`, `docs/`, `notebooks/`, `app/`,
  `src/aorta_branch/static/`, test fixtures and README media.
- Notebook outputs: parse the `.ipynb` JSON; list image outputs and any text output that prints
  per-case coordinates. Report by notebook and cell.
- GitHub, read-only through `gh`: PR descriptions and comments, issues, release assets, Actions
  artifacts and logs, GitHub Pages if enabled. These are outside git; only the user can edit them.
- The deployed Streamlit app: confirm the example is synthetic and nothing real is bundled.

**Stop and report at once** if any committed file contains the organisers' held-out reference
annotations or coordinates. That would break an existing locked rule.

Deliver the inventory in chat (not committed): a table of path, class, size, what it shows, and
what depends on it (README link, notebook narrative, a test, `check_unchanged.py`). Then ask
D1–D4.

The CI plan once allowed "figures rendered from scans" in the repo; the Phase 4 rule banned
new subject-derived files. This review settles what happens to the existing ones.

### 4.2 Apply (PR `phase5/privacy`, after D1–D4)

- **If D1 = remove:** first switch `scripts/check_unchanged.py` to hashes (section 11) and show
  both the old and new forms pass in the same PR. Copy the JSONs to a gitignored local folder so
  they are not lost, then `git rm --cached` them and add ignore rules.
- **If D2 = remove:** replace README media with screenshots or a short GIF of the synthetic
  example (from the app, at 1440 px). For notebooks, strip only the anatomy image outputs, keep
  execution counts unchanged so `check_repo.py notebooks` still passes, and add a short markdown
  note where each figure was ("Figure omitted from the public copy; run the notebook locally with
  `data/` to regenerate it"). Do not re-execute notebooks.
- **Guard against regressions:** extend `scripts/check_repo.py scans` so files can't come back
  (for example, fail on tracked files under `outputs/**/predictions/`, or on image files outside
  an allowed synthetic folder), matching whatever was decided. It's a reviewed change to the
  guard, so say so in the PR.
- **If D4 = rewrite history:** do not run it. Prepare the exact `git filter-repo` command and
  path list, dry-run it on a fresh mirror clone in a temporary folder outside the repo, and report
  what it changes (commits touched, size before and after). The PR description gives the user
  the steps: run it, force-push, ask GitHub Support to purge cached views, and note that forks
  and clones keep the old data. `git filter-repo` is a new tool; flag it.
- **GitHub text (PR descriptions, comments):** list anything sensitive found in 4.1 with links;
  the user edits it.

**Done when:** the current tree matches D1–D3 (recount the inventory); `scans`, `rules` and
`notebooks` checks pass; the byte-identical check passes in its new form; the README renders with
the new media; CI green.

---

## 5. B: Duplicate training folders 19–23

`data/` is gitignored, so this is local disk cleanup, not a repo change.

### 5.1 Audit (read-only)

1. Show the `data/` layout to depth 2 with sizes, and identify the five training folders and the
   five test copies.
2. For each pair, SHA-256 every file in both folders and report identical or different per file.
   Also compare against the held-out guard's checksum list. Hash the files; do not load them as
   images.
3. Search the repo (`src/`, `scripts/`, `configs/`, `tests/`, `notebooks/`, `app/`) for paths
   or IDs that point at those folders.
4. Confirm the development set is still enumerated as exactly 20 cases, none of them 19–23.
5. **Exposure check:** confirm no committed Phase 1–3 development output names subjects 19–23
   (only the held-out run's own outputs may). If any does, stop and report it, because it bears
   on the held-out claim.

### 5.2 If every file is identical and D5 = delete

1. Move the five training folders to a quarantine outside the repo, for example
   `../aorta-branch-quarantine/`. Do not delete yet.
2. Run `scripts/check_unchanged.py`, `uv run pytest -m realdata`, the held-out guard tests, and
   the app on one development case.
3. Report the results, the paths and the space freed. Ask the user for an explicit yes before
   deleting the quarantine, or leave it for the user to delete.
4. If any file differs, or any check fails, stop. Delete nothing and report.

Keep the checksum guard. A fresh download of the dataset brings the copies back. Add one line
about the dataset layout to the data section of the README or `CLAUDE.md` in the cleanup PR.

### 5.3 Local build leftovers (D11)

List, with sizes, the regenerable folders in and next to the repo: `.venv`, `__pycache__`,
`.pytest_cache`, `.ruff_cache`, pyright's cache, the gitignored 3D viewer cache, and scratch
outputs no script or check reads. Mark each as "rebuilt by" a named command. Delete only what the
user picks, after an explicit yes. Never touch `data/`, the quarantine folder (5.2), or the local
reference JSONs kept for the byte-identical check (section 11).

---

## 6. C: The middle image-quality word (PR `phase5/quality-label`)

Today's ladder is **Adequate / Check / Low**. "Check" reads as a verb (an instruction, or a
button) or as a tick meaning "passed", which is the opposite of its meaning, and it sits on a
screen full of buttons.

| Option | For | Against |
|---|---|---|
| **Limited** (recommended) | Radiology's own word: reports say "technically limited study". Clinicians read it correctly. | Starts with L, like Low. |
| Borderline | Clear meaning: between the two. | Less clinical. |
| Fair | Natural in Good / Fair / Poor. | Needs Adequate and Low renamed too, which is more change. |
| Caution | Unambiguous as a warning. | A warning word, not a quality grade. |

Rules:

- A label change only. Thresholds and rules (`phase1.FLAG_CHECKS`) are unchanged; no colours
  or sizes outside `DESIGN.md`.
- Rename every user-facing occurrence: findings panel, warning line, draft report, Report / CSV /
  JSON exports, tests, docs. If an export carries the level as a machine value, rename it too
  (there are no outside consumers yet) and say so in the PR.
- Search for the word precisely. Do **not** touch `check_unchanged`, `check_repo`, the CI job
  `checks`, `FLAG_CHECKS` or any other identifier that merely contains "check".
- PR shows the findings panel at 1440 px on a synthetic weak-contrast phantom (synthetic only).

---

## 7. D: Cleanup: Claude Code reviews and tidies its own code

Claude Code wrote most of this repository across five phases, so the cleanup is Claude Code
reading back over that work and tidying it: removing what's left over, fixing what's in the
wrong place, and making it easier to follow. It is done by reading the code. **No new scanners,
linters or scripts are added for it**; the checks the repo already has (tests, ruff, pyright,
CI, the byte-identical check) are what confirm nothing broke.

The structure borrows the principles of the WALL-E tech-debt tool (TelosLabs/wall-e). It does
not use its code or its tools. Its ideas do two things here:

- **They widen what to look for:** six items join the three already planned, plus a tenth on
  comments that the user added (7.1).
- **They set how the work runs:** look before changing anything; write each finding down with
  how its fix will be checked; never record the same finding twice; get the list approved; fix
  the safest things first; check every fix against what was written down (7.3–7.4).

### 7.1 The checklist: ten things to look for, equal weight

Items 1–3 were already planned, items 4–9 come from the WALL-E principles, and item 10 was
added by the user. None takes priority over another.

| # | Look for | Examples in this repo |
|---|---|---|
| 1 | **Dead code and scaffolding** | Unused functions and modules, debug prints, commented-out code, finished TODOs, experiments left behind, the Phase 3 methods that lost the contest (D7) |
| 2 | **Stale files and docs** | Scripts or output folders nothing uses; README, `CLAUDE.md` or `docs/` text that describes code that has since changed; tests for things that no longer exist |
| 3 | **Type errors** | pyright at zero errors in `basic` mode on `src/` and `app/`, so it can become a required check |
| 4 | **Logic in the wrong place** | Logic in `app/streamlit_app.py` that belongs in `dashboard.py`; measurement or geometry code in `scripts/`, notebooks or the JS that should be a function in `src/` |
| 5 | **Duplication** | The same idea written twice (voxel-to-mm conversion, mesh building, quality measures re-done instead of reusing `phase1`); copy-pasted blocks; a helper several modules re-implement |
| 6 | **Hard-to-read code** | Functions longer than their job needs, doing several jobs, deeply nested, with throwaway variables, unclear names or unexplained numbers. Judged by the standard in 7.1a, not by line counts |
| 7 | **Unchecked input** | Anything read from outside (uploads, files, command-line arguments, configs) used before it is checked, or failing with an unclear message |
| 8 | **Unhandled cases** | Each value a status can take, handled everywhere: every quality level, an empty branch list, a mask with one or no cut ends, a scan with no warnings |
| 9 | **Data safety** | Uploaded files deleted when the run ends, on every path including errors; each visitor's files kept apart; nothing subject-derived written to logs or new files; no secrets in the repo |
| 10 | **Comments and docstrings** | Stale (describe code that has changed), unnecessary (repeat what the code already says), or wordy (a paragraph where one line would do). Missing ones count too, where a non-obvious choice has no reason given |

### 7.1a The readability standard (items 6 and 10)

Working is the minimum, not the goal. Every function should read clearly to a person seeing it
for the first time.

**Behaviour never changes.** A cleaned function does exactly what it did before, for every
input. If a function about to be reworked has no test that would catch a change, first add a
small test that pins its current behaviour, then rework it. In the pipeline, the byte-identical
check is that test.

**When a function is too long.** Length alone is not a problem: a function can be long if its
job is long. It is too long when:

- it does more than one job (it loads, computes and formats; a part could be named and
  tested on its own);
- it repeats itself (the same few lines with small changes);
- it is nested several levels deep where an early return or a small helper would flatten it;
- the reader has to hold many throwaway variables in mind (values used once, right away, that
  name nothing meaningful).

**What good looks like:**

- One job per function, and the name says what that job is.
- Names say what a value is, with units where they matter (`radius_mm`, `spacing_mm`,
  `direction_lps`).
- A variable earns its place when it names a meaningful step. Otherwise fold it in.
- Numbers that mean something get a name or a short comment on where they come from.
- **No cramming.** Don't squeeze code into dense one-liners or clever expressions to make it
  shorter. Shorter is only better when it is also easier to read.

**Comments.** Comments are good; wordy or pointless ones make code tedious to read.

- **Keep, or add,** comments that say *why*: a non-obvious choice, a unit or coordinate frame,
  a convention from the challenge, a trap the next reader could fall into.
- **Remove** comments that repeat *what* the next line plainly does, commented-out code, and
  notes about how the code was written ("changed in PR 3", "fixed the bug").
- **Shorten** the rest: concise and to the point, usually one line.
- **Docstrings:** a one-line summary first. Then arguments and return values only where the
  names and types don't already say it, with units and coordinate frames. No paragraphs
  repeating the body.
- Comments that describe code that has since changed are fixed or removed.

### 7.2 Rules for the review

- **Do not touch** anything that could:
  1. change a byte of the pipeline's output (detection, measurement, the frozen configs);
  2. change coordinate handling (physical mm, LPS, `TransformIndexToPhysicalPoint`);
  3. weaken the held-out checksum guard, the scan guard or the privacy guard;
  4. break a notebook, the held-out script, `check_unchanged.py` or the app.
- **Before calling anything unused, search the whole repo for its name**, including notebooks,
  `configs/*.yaml`, scripts and the component's HTML and JS. Code there can be the only user.
- **Notebooks can't be re-run here** (they need `data/`). A notebook finding is either a
  text-only fix, or listed as "needs a local re-run" for the user.
- **Signal, not noise.** Only findings worth a reviewer's time. Taste-level changes (renaming
  something that is already clear, reformatting) are not findings. A change that makes code
  clearly easier to read by the standard in 7.1a is a finding, not taste.
- **The frozen pipeline** is changed only where the byte-identical check proves the output
  unchanged. Otherwise the finding is "won't fix: frozen code" and goes to the write-up.

### 7.3 How the review is organised

**One review of the whole repository first, then fixes in order of risk.** Not phase by phase:
many findings cross phases (Phase 4's `scene.py` may re-do what Phase 3's `viewer.py` already
does; a README line may describe Phase 2 code that Phase 3 changed), and reviewing one phase at
a time would miss them. Fixing in order of risk means the safe changes land first and the
frozen pipeline is touched last, with every other change already settled.

The review walks the repository by **area**, each read with all ten checklist items:

| Area | Covers |
|---|---|
| `REPO` | `README.md`, `CLAUDE.md`, `docs/`, `.github/workflows/`, `scripts/check_repo.py`, pre-commit, `requirements.txt`, `pyproject.toml` |
| `APP` | `dashboard.py`, `scene.py`, `quality.py`, `static/*.js`, `app/`, `phantoms.py`, `.streamlit/` |
| `ANALYSIS` | The data-analysis module, I/O, figure code, both notebooks, `viewer.py`, the contest and held-out scripts, `check_unchanged.py` |
| `PIPELINE` | Preprocessing, detection, OOF, measurement, `pipeline.py`, `ends.py`, `configs/` (frozen) |
| `TESTS` | `tests/` |

### 7.4 The steps

1. **Review, no edits.** Read each area against the ten-point checklist and the rules in 7.2.
2. **Write the findings down** in `docs/cleanup_review.md`. The file opens with the ten-point
   checklist and the rules from 7.2, so it serves later PRs too (7.5). Then one row per finding:
   - **ID**: area, checklist number, count (for example `APP-9-1`: the app, data safety, first
     finding). IDs are never reused, so a second look doesn't add the same thing twice.
   - **Where**: files and functions (a cross-area finding lists every place).
   - **What and why it matters**, in one or two sentences.
   - **Fixed when**: one concrete, checkable statement (for example "`app/streamlit_app.py`
     contains no measurement code", "one voxel-to-mm function, used by `scene.py` and
     `viewer.py`").
   - **Risk**: low (docs, files nothing imports) · medium (code with tests around it) · high
     (near a "do not touch" rule), and how the fix stays clear of it.
   - **Status**: open · fixed in #N · won't fix (reason).
   Things looked at and rejected go in a short list at the end with the reason, so they aren't
   raised again.
3. **The user approves the list** before any fix.
4. **Fix in four PRs, lowest risk first.** Each finding goes in the PR of its highest-risk
   place:

   | PR | Holds |
   |---|---|
   | `phase5/cleanup-docs` | Stale docs and files, `REPO` findings, a short `docs/README.md` index marking the phase plans as historical records, the dataset-layout line from 5.2, the standing rule (7.5) |
   | `phase5/cleanup-app` | `APP` and `TESTS` findings, most unchecked-input, unhandled-case and data-safety items. Section 6's label rename stays its own small PR before this one |
   | `phase5/cleanup-analysis` | `ANALYSIS` findings, the losing Phase 3 methods (D7); notebook findings are text-only or "needs a local re-run" |
   | `phase5/cleanup-pipeline` | `PIPELINE` findings, last and slowest; pyright reaches zero errors here and the PR gives the user the steps to make `typecheck` a required check |

   Type errors are fixed in whichever PR touches the file. If a PR would be too big to review
   comfortably, split it and say so.
5. **Check each fix** against its "fixed when" statement: fixed, partly fixed, or not fixed.
   The PR description has that table, plus the usual checks (tests, ruff, pyright, CI green,
   `pytest -m realdata`, the byte-identical check). Update the status column.

### 7.5 Cleaning up after itself from now on

- **Phase 5's own work gets the same pass.** Before the write-up, review everything Phase 5
  changed with the checklist, as a last round in `docs/cleanup_review.md`.
- **A standing rule in `CLAUDE.md`** (in `phase5/cleanup-docs`): "Before opening any PR, review
  the code the PR touched against the ten-point checklist in `docs/cleanup_review.md`, fix what
  you find, and list anything left in the PR description." So any later work cleans up after
  itself without a separate cleanup phase.

**Done when:** every finding is fixed or "won't fix" with a reason; pyright is
at zero errors and the PR gives the user the steps to make `typecheck` a required check (Claude
does not change settings); CI green; byte-identical check passes; `pytest -m realdata` passes.

---

## 8. E: Packaging (PR `phase5/packaging`)

- **One setup command** in the README, plain pip, as CI's `install` job already runs it.
- **One run command.** Add a console entry point through `[project.scripts]` (no new
  dependency), for example `aorta-branch CT MASK --out result.json`, keeping
  `python -m aorta_branch.pipeline` working. No `run.py` (D8, section 14: the README explains
  the command).
- **The app:** `streamlit run app/streamlit_app.py` documented, with the public app link.
- **Clean-machine check in CI:** extend the `install` job (Linux, macOS, Windows) so that after
  setup it builds a synthetic aorta with `aorta_branch.phantoms`, writes it to a temporary
  folder, runs the README's run command on it, and validates the JSON against the challenge's
  required fields (`case_id`, `parent`, `daughters` with `ostium_xyz_mm`, `seed_xyz_mm`,
  `radius_mm`, unit `direction_xyz`). On Linux the run happens with the network off, as the
  existing job does.
- **Manual check:** clone into a fresh temporary folder on the user's machine, follow the README
  word for word, and record the time from clone to first JSON.
- Set `version = "1.0.0"` in `pyproject.toml`; keep `requirements.txt` in sync with `uv.lock`.

**Done when:** CI green on all three systems with the end-to-end run; the README's commands work
when copied and pasted; byte-identical check passes.

---

## 9. F: Write-up and release (PR `phase5/write-up`)

**`docs/method.md`**, one document, readable by a clinician or a judge:

1. The problem and the outputs: ostium, seed 5 mm along the branch, area-equivalent diameter at
   the seed, direction, coordinates in SimpleITK physical mm (LPS), cut ends and the iliac
   bifurcation excluded.
2. The data: how the 25 scans vary (per D3).
3. Preprocessing: the frozen pipeline and why each step is there.
4. The method: OOF, the steps, the frozen settings, the alternatives tried and why OOF won
   (PRs #11–#22).
5. Validation: the three tiers and their exact wording; the held-out protocol (rules written
   first, run once, #23); the results table; the exposure note; "five scans is a small sample".
6. Runtime and memory.
7. Known limitations:
   - grainy, low-quality scans are slow (subject 25: 56.5 s and 2.0 GB, against 12–14 s for the
     others);
   - direction is the weakest measurement: a branch that bends in its first 5 mm gets the
     direction of those 5 mm;
   - low-contrast scans (subjects 16, 18, 24) keep few branches;
   - very thin branches can be missed;
   - the held-out test is only five scans;
   - subject 25's upper cut end (the aortic root) is only partly blocked, so extra candidates can
     start there on that scan;
   - on the free host, two heavy runs at the same moment could exceed its memory (about 2 GB
     each against about 2.7 GB); one run at a time is not enforced.
8. Reproducing it: the commands.
9. "Research use only. Not for diagnostic use."

Figures: synthetic, plus aggregates as D2 and D3 allow, generated by a script in `scripts/` so
they can be rebuilt.

**README final pass:** what it does in two sentences; the app link; one synthetic screenshot;
setup and run commands; the output format; the held-out headline with its caveat; a link to
`docs/method.md` and the limitations; licence (D9); credits (D10); a data note (not included;
it belongs to the challenge organisers, under their terms).

**Also:** `LICENSE` per D9; `CLAUDE.md` marks Phase 5 complete; `docs/phase5_handoff.md` (local,
like earlier handoffs). Check that the Phase 4 five-minute demo material quotes the same numbers
as the write-up.

**Release (the user does it after merge):** the PR description includes draft release notes for
`v1.0.0` and the steps to tag it and publish the GitHub Release, and to **reboot the app** on
Streamlit Community Cloud (share.streamlit.io → the app's ⋮ menu → Reboot app). The app pulls new
files from `main` but keeps the Python modules it already loaded, so after any change under
`src/` or `configs/` it runs old code against new files until rebooted. #38 broke the live app this
way (old `config.py`, `detect.yaml` version 2); the user chose to reboot once, after Phase 5.
Afterwards, check the live app: the synthetic example runs to the results view.

---

## 10. Order

1. `docs/phase5-plan`: this brief as `docs/phase5_plan.md`; `CLAUDE.md` "Next steps" gains
   "Phase 4 complete; Phase 5 plan agreed (`docs/phase5_plan.md`)". Docs only.
2. Read-only round: privacy inventory (4.1), duplicate audit (5.1) and leftovers list (5.3).
   Then decisions D1–D11.
3. `phase5/privacy`: first, so later PRs (README media, write-up figures) follow the decided
   rule and the byte-identical check's form is settled.
4. The cleanup review of the whole repository (7.3–7.4), written to `docs/cleanup_review.md`
   and approved by the user.
5. `phase5/quality-label`.
6. `phase5/cleanup-docs`, `phase5/cleanup-app`, `phase5/cleanup-analysis`,
   `phase5/cleanup-pipeline`, in that order. The local cleanup (5.2, 5.3) can happen any time
   after its audit.
7. `phase5/packaging`.
8. The last cleanup round over Phase 5's own changes (7.5).
9. `phase5/write-up`, last, because it describes the final state. It summarises the cleanup
   review (how many findings, fixed, won't fix and why).

---

## 11. The byte-identical check

`scripts/check_unchanged.py` runs the pipeline on the 20 development cases and compares the
output with the reference. It needs `data/`, so it runs locally, never in CI. It prints one line
per case and exits non-zero on any difference.

If D1 removes the committed predictions, the reference becomes a committed file of SHA-256 hashes
(case ID → hash of the JSON bytes), created from the committed JSONs **before** they are removed.
The script compares the hash of each fresh output with it; if a local copy of the old JSONs
exists, it also prints a readable diff on a mismatch. Every PR description reports the result.

---

## 12. Out of scope

Any change to detection, measurement or the frozen configs; re-running the held-out test;
anatomical branch names; new features in the app beyond the label rename; paid hosting; user
accounts; publishing anything subject-derived.

---

## 13. First message to send in the new chat

"We're starting Phase 5 of aorta-branch, the release. Read `../phase5-refs/phase5_brief.md`,
then `CLAUDE.md` and `docs/phase4_handoff.md`, and tell me anything that differs from the brief.
Open the `docs/phase5-plan` PR. Then do the read-only round: the privacy inventory (4.1), the
duplicate-folder audit (5.1) and the leftovers list (5.3). Ask me decisions D1–D11 with the
real numbers. Don't build anything else until I've answered."

---

## 14. Decisions (the user, 2026-12-08)

Made after the read-only round. Where they differ from the recommendations above, they win.

| # | Decision |
|---|---|
| — | `outputs/heldout/pairs.csv` keeps its `reference_radius_mm` column (3 of the organisers' radius values, no coordinates). It is the audit trail behind the held-out headline. |
| D1 | **Keep** the prediction JSONs, `branches.csv` and `slice_profiles.csv`: aorta geometry only, nothing about the person. The byte-identical check keeps comparing against the committed JSONs; no switch to hashes. |
| D2 | **Keep** all figures from real scans (a few slices per scan, never a volume) and the README media. |
| D3 | **Keep** per-case acquisition numbers. |
| D4 | **No history rewrite** (nothing is removed). `phase5/privacy` shrinks to a short data note in the README, if anything. |
| D5 | **Delete** training folders 19–23 (byte-identical to the held-out cases, checked): quarantine first, run the checks, then the user's final yes. **Done 2026-12-09**: all 10 files byte-identical, the byte-identical check passed on all 20 cases, folders deleted. `test_excluded_subjects_really_duplicate_eval` gains a skip when the folders are absent; the checksum guard stays. |
| D6 | The middle quality word becomes **Limited** (Adequate / Limited / Low). |
| D7 | **Remove** the losing methods (fills, wall scan, Frangi) and the contest tools from `main`; the bone blocker stays (the winner uses it). Settings only the losers read may be removed from the frozen `detect.yaml`; every value OOF reads stays unchanged, proven by the byte-identical check. The write-up links the last commit that has them. **Two dependencies come first** (found by the project map, checked in the code): (1) OOF uses fill code: `kernels.oof` calls `fills.candidates_from_paint` and reads `cfg.fills.skin_mm`, and the pipeline gets OOF through `methods.METHODS`, which imports every method. Move that function and the skin setting next to OOF and load OOF directly; `skin_mm` is a setting the final algorithm reads, so its value stays. (2) The dashboard uses the contest viewer: `scene.py` imports `viewer.surface`, and `scripts/phase3_finish.py` and `scripts/heldout.py` write branch pages with `viewer.write_branch_page` and `write_index`. Move the mesh code to `scene.py` (or a small mesh module) and keep the branch-page writer (the user wants those pages for the video). Only then delete. |
| D8 | **Skip** `run.py`; the README explains the existing command. |
| D9 | **MIT** licence. |
| D10 | README origin line: "A rebuild of team Neuromancer's fourth-place entry in the Healthcare track of UTMIST's Battle of the Schools hackathon." No individual names. |
| D11 | Stale preprocessing caches deleted (272 folders, 4.4 GB; only the frozen config's `5e14b1685fae` kept). The contest 3D pages in `data/processed/contest/viewer/` are **kept** (the user may use them in the video). |
