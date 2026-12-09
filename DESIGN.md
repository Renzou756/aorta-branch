# aorta-branch: DESIGN.md

The design system for the dashboard. Every font, colour, size, radius, spacing and motion value
in the interface comes from this file; anything else is a defect (Impeccable's "not in
DESIGN.md" checks). Reference screen: "Clinical workstation version" on the Design canvas.

Sources the rules follow: impeccable.style (its rules and its /slop list of 68 tells),
taste-skill (art direction, checks at four widths), uizze, ThinkUI and Outclass (reference
libraries; real product references over invented ones).

## Type

| Token | Value | Use |
|---|---|---|
| `font-ui` | Atkinson Hyperlegible Next (400, 500, 600) | All interface text |
| `font-data` | Atkinson Hyperlegible Mono (400, 500) | Every number, coordinate and unit |
| `size-meta` | 12 px | Meta lines, axis letters, captions, overlays in panels |
| `size-body` | 13 px | Body text, controls, report |
| `size-strong` | 14 px | Case name, branch names, emphasised values |
| `size-section` | 16 px | Section headings (Findings, New scan dialog uses 18) |
| `size-title` | 18 px | Selected branch name, dialog title |
| `size-figure` | 26 px | The one key figure: the selected diameter |

Why Atkinson Hyperlegible: made by the Braille Institute for legibility, with distinct shapes for
characters people confuse (0/O, 1/l/I, 5/S, 8/B). On this screen people read coordinates and
diameters, so a misread digit is a real error. It is not a SaaS default (Impeccable names Inter).
Two families: interface and data.

Rules: no text under 12 px; line height 1.55–1.65 for paragraphs; lines at most about 75
characters; no all-caps text; no letter-spacing on body text (−0.02 em only on the 26 px
figure); headings never skip a level (h1 case name, h2 sections, h3 sub-sections).

## Colour

Contrast ratios are measured against the darkest and lightest surface each colour sits on.

| Token | Value | Use | Contrast |
|---|---|---|---|
| `bg-viewport` | #000000 | Image panels (radiology convention) | |
| `bg-chrome` | #0C1015 | Header, findings panel, dialogs | |
| `bg-toolbar` | #0A0D11 | Toolbar | |
| `bg-selected` | #141A21 | Selected list row, small buttons | |
| `line` | #1A1F26 | Hairlines and 2 px panel gutters | |
| `line-strong` | #232A33 | Control borders, dividers | |
| `text-strong` | #F1F3F6 | Headings, selected values | 15.8–18.9 : 1 |
| `text` | #D7DCE2 | Body | 12.7–15.2 : 1 |
| `text-soft` | #C3CAD2 | Toolbar labels | 10.6–12.7 : 1 |
| `text-muted` | #8B949E | Meta, captions, overlays | 5.7–6.8 : 1 |
| `text-off` | #7D8691 | Switched-off toggles only | 4.7–5.7 : 1 |
| `axial` | #E35D5D | Axial plane (3D Slicer convention) | |
| `coronal` | #5DBB7A | Coronal plane | |
| `sagittal` | #E2C04D | Sagittal plane | |
| `branch-1…5` | #5B9BF8, #F59E4C, #43C59E, #B48CF2, #EF6F9B | Branches, in order | |
| `cut-end` | #E0A458 | Cut ends of the mask | |
| `ok` | #4CC285 | Adequate image quality | 7.8–9.4 : 1 |
| `focus` | #8AB4F8 | Keyboard focus ring | |
| `primary` | #E6EAEE on #07090C text | The one primary button per screen | |

Rules: every text colour passes 4.5 : 1 on its surface; no text colour below `text-off`; no
gradients, glows, halos, neon, glass, or gray text on coloured fills. Colours that must be told
apart also differ in lightness.

### Light mode

A sun / moon button at the right of the toolbar switches modes. Dark is the default, whatever
the system's setting (the user's choice); a pick of light is remembered by the browser. Light mode changes the header, toolbar,
findings panel, the New scan panel and the 3D view. The CT panels and the cross-section stay
black in both modes (radiology convention), so they keep the dark colours above. The values
live in `dashboard.CHROME` (CSS variables) and `dashboard.COLOURS["light"]` (3D view).
Contrast is measured on #FFFFFF and `bg-selected` (chrome), or #FFFFFF and `bg-3d` (3D view).

| Token | Dark | Light | Light contrast |
|---|---|---|---|
| `bg-chrome` | #0C1015 | #FFFFFF | |
| `bg-toolbar`, `bg-page` | #0A0D11, #07090C | #F7F8FA | |
| `bg-3d` | #000000 | #F7F8FA | |
| `bg-selected` | #141A21 | #E8ECF1 | |
| `bg-hover` | #121820 | #EEF1F4 | |
| `line` / `line-strong` | #1A1F26 / #232A33 | #E2E7ED / #D0D7DF | |
| `track` (switch off, slider) | #2A313B | #C9D0D8 | |
| `swatch-off` | #4A525D | #7A8592 | 3.2–3.8 : 1 (not text) |
| `text-strong` | #F1F3F6 | #0B0E12 | 16.3–19.3 : 1 |
| `text`, `value` | #D7DCE2, #E6EAEE | #1D232B | 13.3–15.8 : 1 |
| `text-soft` | #C3CAD2 | #333B46 | 9.5–11.3 : 1 |
| `text-muted` | #8B949E | #55606C | 5.4–6.4 : 1 (also image quality "Not measured") |
| `text-off` | #7D8691 | #5E6874 | 4.8–5.7 : 1 |
| `ok` | #4CC285 | #17804F | 5.0 : 1 on chrome (the ✓) |
| `warn` | #E8A33D | #8A5300 | 5.8–6.3 : 1 light, 7.4–8.8 : 1 dark (icon, "Limited" / "Low") |
| `bg-warn` | #2A2111 | #FFF4DB | `text` on it: 11.5 : 1 dark, 14.5 : 1 light |
| `focus` | #8AB4F8 | #1F6AD6 | 4.3–5.1 : 1 (not text) |
| `primary` | #E6EAEE on #07090C | #FFFFFF on #1D232B | 15.8 : 1 |
| `axial` / `coronal` / `sagittal` (3D) | as above | #C43C3C / #2B8048 / #8E6E00 | 4.5–5.2 : 1 |
| `branch-1…5` (3D, list dots) | as above | #1F6AD6, #B8560C, #0B7F5E, #7348C8, #C0336A | 4.5–6.0 : 1; white on them ≥ 4.8 : 1 |
| `cut-end` (3D) | #E0A458 | #A8651A | 4.4–4.6 : 1 (not text) |
| arrows, badge fill, pill text | #FFFFFF, #11151B, #0A0D12 | #1D232B, #FFFFFF, #FFFFFF | |
| aorta (3D) | #DCE3EC at 0.12, rim #9FB6D6 | #7F90A6 at 0.10, edges denser (+0.45) | |

The image-quality warning sits at the top of the findings panel on `bg-warn` with a `warn`
triangle (radius 6 px, no border). The status bar is 28 px, `bg-toolbar` with a `line` hairline
on top, 12 px `text-muted`: the crosshair in mono on the left, the method on the right.

Unselected branches in 3D keep 70 % of their colour, fading towards black (dark) or white
(light). In the slices the branch fill is 33 % opaque on the measured stretch and 13 % on the
rest, with the rest's outline at 60 %.

## Shape and space

| Token | Value | Use |
|---|---|---|
| `radius-swatch` | 2 px | Colour bars and toggle swatches |
| `radius-control` | 6 px | Buttons, list rows, inputs |
| `radius-container` | 10 px | Drop zones, panels that float |
| `radius-pill` | 999 px | Dots, switch tracks |
| spacing | 4 px grid: 4, 8, 12, 16, 20, 24 | Padding and gaps |
| `target-min` | 30 px tall (toolbar), 32 px (buttons), 44 px (list rows, primary) | Click targets |

Rules: no cards inside cards; separate with space and hairlines; no side-stripe borders; no
hairline border with a wide shadow; viewports have no radius.

## Motion

| Token | Value |
|---|---|
| `ease` | cubic-bezier(0.2, 0.8, 0.2, 1) (ease-out) |
| `hover` | 150 ms colour change |
| `press` | scale 0.96, 160 ms |
| `glide` | 480–600 ms (planes and cursor to a branch, camera moves) |
| `intro` | 2.3 s sweep, branches grow over 950 ms each |
| `spinner` | a 10 px ring, one turn per 800 ms (linear), beside the step that is running |

Rules: every motion has a meaning; numbers never animate; no bounce or elastic easing, no
pulsing dots, no marquees; everything is skipped under `prefers-reduced-motion`.

## Layout and copy

- Four-panel MPR layout plus a findings panel on the right; under 900 px wide the panels stack in
  one column and the findings move below. Check at 1440, 1024, 768 and 390 px.
- Wheel input never hijacks page scrolling: a panel takes the wheel only after it is clicked.
- Plain copy, anatomical terms, no buzzwords, few em dashes, no text repeated within one view.
  "Research use only. Not for diagnostic use." appears once, in the header.
