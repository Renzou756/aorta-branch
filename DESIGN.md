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
