"""The contest viewer: local web pages that show one step, one scan at a time, in 3D.

Each page shows a step's settings side by side (up to four panels at once, each with its own
menu of all the step's settings). The panels turn together. The aorta is grey, blocked bone is
faint, and every candidate has its own colour; hovering names it. The step's scores sit above.

Surfaces come from scikit-image's marching cubes, in physical mm (SimpleITK's convention), and
are drawn with plotly.js. Pages are written to the disposable cache, not to git: plotly.js
alone is about 5 MB, so pages share one copy of it unless ``inline_js`` is set.
"""

from __future__ import annotations

import base64
import html
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from skimage.measure import marching_cubes

from aorta_branch.detect import Candidate, DetectInput

PLOTLY_FILE = "plotly.min.js"
#: Most panels side by side; each panel can show any of the step's settings.
MAX_PANELS = 4
#: Candidates starting this close together in different panels are taken as the same branch.
SAME_PLACE_MM = 3.0
#: Surfaces are made coarser as shapes grow past this many voxels (a flood fill can cover
#: millions), so that a page stays small enough to open: the step grows with the cube root.
COARSE_VOXELS = 20_000
COLOURS = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
    "#bcbd22", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
)  # fmt: skip


@dataclass(frozen=True)
class Panel:
    """One setting of a step, on one scan."""

    label: str
    data: DetectInput  # the input this setting ran on (its bone and aorta)
    candidates: Sequence[Candidate]


def surface(
    data: DetectInput,
    voxels: np.ndarray,
    min_step: int = 1,
    *,
    step: int | None = None,
    normals: bool = False,
) -> dict:
    """Triangle surface (mm) around a set of ``[z, y, x]`` voxels, packed for the page.

    Points (x, y, z in mm, float32) and triangles (three point numbers, uint32) are stored as
    base64 text, which is several times smaller than lists of numbers; :func:`unpack` reads
    them back. ``lo`` and ``hi`` are the corners of the box around the points.

    ``step`` fixes marching cubes' step size (by default it grows with the number of voxels,
    never below ``min_step``). With ``normals``, unit surface normals in mm space (float32,
    base64) are added as ``"n"``, for renderers that shade by them.
    """
    voxels = np.asarray(voxels).reshape(-1, 3)
    if len(voxels) == 0:
        packed = _pack(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint32))
        if normals:
            packed["n"] = _b64(np.zeros((0, 3), dtype=np.float32))
        return packed
    low = voxels.min(axis=0) - 2
    shape = np.zeros(voxels.max(axis=0) - low + 3, dtype=np.float32)
    shape[tuple((voxels - low).T)] = 1.0
    if step is None:
        step = max(min_step, int(np.ceil(np.cbrt(len(voxels) / COARSE_VOXELS))))
    verts, faces, index_normals, _ = marching_cubes(shape, 0.5, step_size=step)
    packed = _pack(data.to_mm(verts + low), faces)
    if normals:
        packed["n"] = _b64(_normals_to_mm(data, index_normals))
    return packed


def _normals_to_mm(data: DetectInput, normals_zyx: np.ndarray) -> np.ndarray:
    """Surface normals from ``[z, y, x]`` index space to unit vectors in mm space.

    A normal is a gradient, so it maps by the inverse transpose of the index-to-mm matrix
    ``direction @ diag(spacing)``, which is ``direction @ diag(1 / spacing)``.
    """
    reference = data.reference
    direction = np.asarray(reference.GetDirection(), dtype=float).reshape(3, 3)
    spacing = np.asarray(reference.GetSpacing(), dtype=float)
    out = (np.asarray(normals_zyx, dtype=float)[:, ::-1] / spacing) @ direction.T
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.where(length > 0, length, 1.0)).astype(np.float32)


def _b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def _pack(points_mm: np.ndarray, faces: np.ndarray) -> dict:
    points = np.asarray(points_mm, dtype=np.float32).reshape(-1, 3)
    box = [points.min(axis=0).tolist(), points.max(axis=0).tolist()] if len(points) else [[], []]
    return {
        "v": base64.b64encode(points.tobytes()).decode("ascii"),
        "f": base64.b64encode(np.asarray(faces, dtype=np.uint32).tobytes()).decode("ascii"),
        "lo": box[0],
        "hi": box[1],
    }


def unpack(mesh: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """``(points (n, 3) mm, triangles (m, 3))`` from :func:`surface`'s packed form."""
    points = np.frombuffer(base64.b64decode(mesh["v"]), dtype=np.float32).reshape(-1, 3)
    faces = np.frombuffer(base64.b64decode(mesh["f"]), dtype=np.uint32).reshape(-1, 3)
    return points, faces


def page_data(panels: Sequence[Panel]) -> dict:
    """Everything a page draws, with the aorta and each bone map stored once."""
    first = panels[0].data
    bones: dict[int, dict] = {}
    options = []
    colour_of = same_place_colours([[c.start_mm for c in p.candidates] for p in panels])
    for n, panel in enumerate(panels):
        bone_key = None
        if panel.data.bone.any():
            bone_key = id(panel.data.bone)
            if bone_key not in bones:
                bones[bone_key] = surface(panel.data, np.argwhere(panel.data.bone), min_step=2)
        to_ml = panel.data.spacing_mm**3 / 1000
        options.append(
            {
                "label": panel.label,
                "bone": None if bone_key is None else str(bone_key),
                "info": f"{len(panel.candidates)} candidates, "
                f"{sum(len(c.voxels) for c in panel.candidates) * to_ml:.1f} mL",
                "candidates": [surface(panel.data, c.voxels) for c in panel.candidates],
                "colours": [colour_of[(n, m)] for m in range(len(panel.candidates))],
            }
        )
    aorta = surface(first, np.argwhere(first.aorta), min_step=2)
    shapes = [aorta, *bones.values(), *(c for o in options for c in o["candidates"])]
    return {
        "aorta": aorta,
        "bone": {str(k): v for k, v in bones.items()},
        "options": options,
        "colours": COLOURS,
        "box": _box(shapes),
    }


def same_place_colours(
    starts: Sequence[Sequence[np.ndarray]], near_mm: float = SAME_PLACE_MM
) -> dict[tuple[int, int], int]:
    """A colour number per ``(panel, candidate)``: candidates starting at the same place share one.

    So one branch keeps its colour from panel to panel. Places are numbered in the order they
    are first met; a candidate joins the first place whose first start lies within ``near_mm``.
    """
    places: list[np.ndarray] = []
    colour = {}
    for n, panel in enumerate(starts):
        for m, start in enumerate(panel):
            start = np.asarray(start, dtype=float)
            match = next(
                (k for k, p in enumerate(places) if np.linalg.norm(p - start) <= near_mm), None
            )
            if match is None:
                places.append(start)
                match = len(places) - 1
            colour[(n, m)] = match
    return colour


def _box(shapes: Sequence[dict]) -> list[list[float]]:
    """``[[low, high]]`` for x, y and z around every shape, so that all panels share one scale."""
    lows = np.array([s["lo"] for s in shapes if s["lo"]]).reshape(-1, 3)
    highs = np.array([s["hi"] for s in shapes if s["hi"]]).reshape(-1, 3)
    if len(lows) == 0:
        return [[-1.0, 1.0]] * 3
    return [
        [float(lo) - 2, float(hi) + 2] for lo, hi in zip(lows.min(0), highs.max(0), strict=True)
    ]


def write_page(
    path: Path | str,
    title: str,
    panels: Sequence[Panel],
    scores_html: str = "",
    links: Mapping[str, str] | None = None,
    inline_js: bool = False,
) -> Path:
    """Write one viewer page.

    Args:
        scores_html: An HTML table shown above the panels (for example from pandas).
        links: Navigation, text -> relative URL (previous scan, index, next scan).
        inline_js: Put plotly.js inside the page (one self-contained file of about 5 MB);
            otherwise the page loads ``plotly.min.js`` from its own folder's parent.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if inline_js:
        script = f"<script>{_plotly_js()}</script>"
    else:
        shared = path.parent.parent / PLOTLY_FILE
        if not shared.exists():
            shared.write_text(_plotly_js(), encoding="utf-8")
        script = f'<script src="../{PLOTLY_FILE}"></script>'
    nav = " | ".join(
        f'<a href="{html.escape(url)}">{html.escape(text)}</a>'
        for text, url in (links or {}).items()
    )
    data = json.dumps(page_data(panels), separators=(",", ":"))
    count = min(MAX_PANELS, len(panels))
    text = _TEMPLATE.format(
        title=html.escape(title),
        script=script,
        nav=nav,
        scores=scores_html,
        count=count,
        data=data,
    )
    path.write_text(text, encoding="utf-8")
    return path


def write_index(path: Path | str, title: str, pages: Mapping[str, str], intro: str = "") -> Path:
    """A plain page linking to every scan's page (text -> relative URL)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    items = "".join(
        f'<li><a href="{html.escape(url)}">{html.escape(text)}</a></li>'
        for text, url in pages.items()
    )
    path.write_text(
        f"<!doctype html><meta charset=utf-8><title>{html.escape(title)}</title>"
        f"<style>body{{font-family:sans-serif;margin:2em}}</style>"
        f"<h1>{html.escape(title)}</h1>{intro}<ul>{items}</ul>",
        encoding="utf-8",
    )
    return path


def _plotly_js() -> str:
    from plotly.offline import get_plotlyjs

    return get_plotlyjs()


_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
{script}
<style>
:root {{ color-scheme: light; }}
body {{ font-family: sans-serif; margin: 1em; background: #fff; color: #111; }}
details {{ margin: .3em 0; }}
#panels {{ display: grid; grid-template-columns: repeat({count}, 1fr); gap: .5em; }}
.panel {{ border: 1px solid #ccc; }}
.plot {{ height: 72vh; }}
.info {{ font-size: .85em; color: #444; padding: .2em .4em; }}
select {{ width: 100%; font-size: 1em; }}
table {{ border-collapse: collapse; font-size: .85em; margin: .5em 0; }}
td, th {{ border: 1px solid #ddd; padding: .15em .5em; text-align: right; }}
</style></head>
<body>
<div>{nav}</div>
<h2>{title}</h2>
<div>{scores}</div>
<p class="info">Grey: aorta. Beige, faint: blocked bone. Colours: candidates, one colour per place,
so a branch keeps its colour across panels (hover to name them).
The panels turn together; each menu chooses that panel's setting.</p>
<div id="panels"></div>
<script>
const DATA = {data};
const COUNT = {count};
function decode(text, Type) {{
  const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0));
  return new Type(bytes.buffer);
}}
const unpacked = new Map();  // each surface is decoded once, then reused
function parts(m) {{
  if (!unpacked.has(m)) {{
    const v = decode(m.v, Float32Array), f = decode(m.f, Uint32Array);
    const pick = (a, k) => a.filter((_, n) => n % 3 === k);
    unpacked.set(m, {{x: pick(v, 0), y: pick(v, 1), z: pick(v, 2),
                      i: pick(f, 0), j: pick(f, 1), k: pick(f, 2)}});
  }}
  return unpacked.get(m);
}}
function mesh(m, colour, opacity, name) {{
  const p = parts(m);
  return {{type: "mesh3d", x: p.x, y: p.y, z: p.z, i: p.i, j: p.j, k: p.k, color: colour,
          opacity: opacity, name: name, hoverinfo: "name", showscale: false}};
}}
function traces(option) {{
  const t = [mesh(DATA.aorta, "#9a9a9a", 0.35, "aorta")];
  if (option.bone !== null) t.push(mesh(DATA.bone[option.bone], "#d9c7a0", 0.15, "bone"));
  option.candidates.forEach((c, n) => {{
    const colour = DATA.colours[option.colours[n] % DATA.colours.length];
    const name = "candidate " + (n + 1) + ", place " + (option.colours[n] + 1);
    t.push(mesh(c, colour, 1.0, name));
  }});
  return t;
}}
// The same fixed box in every panel, so that all panels show the same scale and view.
DATA.reference.forEach((r, n) => {{
  traces.push({{type: "scatter3d", mode: "lines+markers+text", x: [r.ostium[0], r.tip[0]],
               y: [r.ostium[1], r.tip[1]], z: [r.ostium[2], r.tip[2]],
               line: {{color: "#d62728", width: 5, dash: "dash"}},
               marker: {{size: [6, 0], color: "#d62728", symbol: "diamond"}},
               text: ["ref " + r.name, ""], textposition: "bottom center",
               textfont: {{size: 10, color: "#d62728"}}, legendgroup: "reference",
               showlegend: n === 0, name: "reference (organisers)", hoverinfo: "text"}});
}});
const side = DATA.box.map(([low, high]) => high - low);
const longest = Math.max(...side);
function layout() {{
  const axis = n => ({{visible: false, range: DATA.box[n]}});
  return {{margin: {{l: 0, r: 0, t: 0, b: 0}}, showlegend: false,
          scene: {{aspectmode: "manual", xaxis: axis(0), yaxis: axis(1), zaxis: axis(2),
                   aspectratio: {{x: side[0] / longest, y: side[1] / longest,
                                 z: side[2] / longest}}}}}};
}}
const plots = [];
const moving = new Set();
for (let p = 0; p < COUNT; p++) {{
  const box = document.createElement("div"); box.className = "panel";
  const menu = document.createElement("select");
  DATA.options.forEach((o, n) => menu.add(new Option(o.label, n)));
  menu.value = p;
  const info = document.createElement("div"); info.className = "info";
  const plot = document.createElement("div"); plot.className = "plot";
  box.append(menu, info, plot);
  document.getElementById("panels").append(box);
  plots.push(plot);
  function show() {{
    const option = DATA.options[menu.value];
    info.textContent = option.info;
    const fresh = layout();  // keep the scale fixed, and the view where it was
    if (plot.layout && plot.layout.scene) fresh.scene.camera = plot.layout.scene.camera;
    Plotly.react(plot, traces(option), fresh);
  }}
  menu.addEventListener("change", show);
  show();
  // Turning one panel turns the others, during the drag and at its end. A panel being turned
  // by this code does not pass its own change on, or the panels would keep turning each other.
  const follow = event => {{
    const camera = event["scene.camera"];
    if (!camera || moving.has(plot)) return;
    plots.filter(o => o !== plot).forEach(o => {{
      moving.add(o);
      Plotly.relayout(o, {{"scene.camera": camera}}).finally(() => moving.delete(o));
    }});
  }};
  plot.on("plotly_relayouting", follow);
  plot.on("plotly_relayout", follow);
  // Safety net: plotly does not always report the end of a fast drag, so read the camera
  // the panel really shows when the mouse is let go.
  plot.addEventListener("pointerup", () => setTimeout(() => {{
    const scene = plot._fullLayout && plot._fullLayout.scene && plot._fullLayout.scene._scene;
    if (scene) follow({{"scene.camera": scene.getCamera()}});
  }}, 50));
}}
</script>
</body></html>
"""


# --------------------------------------------------------------------------- branch pages
#
# The finished answer for one scan: each kept branch in its own colour, the measured stretch
# solid and the rest of what the method found see-through, a dot at each ostium, an arrow for
# each direction, and a label with the name and radius. Dropped candidates are not shown.

#: Opacity of the part of a branch beyond its measured stretch.
REST_OPACITY = 0.25
#: Length of the direction arrows (mm).
ARROW_MM = 12.0


def branch_page_data(
    data: DetectInput,
    branches: Sequence[Any],
    names: Sequence[str],
    reference: Sequence[Any] = (),
) -> dict:
    """What a branch page draws. ``branches`` are :class:`aorta_branch.finish.Branch`;
    ``reference`` (optional) are :class:`aorta_branch.evaluate.Reference`, drawn in red."""
    aorta = surface(data, np.argwhere(data.aorta), min_step=2)
    items = []
    for n, (b, name) in enumerate(zip(branches, names, strict=True)):
        items.append(
            {
                "name": name,
                "colour": COLOURS[n % len(COLOURS)],
                "measured": surface(data, b.measured),
                "rest": surface(data, b.rest) if len(b.rest) else None,
                "ostium": [float(v) for v in b.ostium_mm],
                "seed": [float(v) for v in b.seed_mm],
                "tip": [float(v) for v in b.ostium_mm + ARROW_MM * b.direction],
                "direction": [float(v) for v in b.direction],
                "radius": round(float(b.radius_mm), 2),
            }
        )
    shapes = [aorta, *(i["measured"] for i in items), *(i["rest"] for i in items if i["rest"])]
    ref = [
        {
            "name": r.instance_id,
            "ostium": [float(v) for v in r.ostium_mm],
            "tip": [float(v) for v in r.ostium_mm + ARROW_MM * r.direction],
        }
        for r in reference
    ]
    return {"aorta": aorta, "branches": items, "reference": ref, "box": _box(shapes)}


def branch_table_html(branches: Sequence[Any], names: Sequence[str]) -> str:
    """A table of every kept branch's measurements."""

    def xyz(v: np.ndarray, d: int = 1) -> str:
        return ", ".join(f"{x:.{d}f}" for x in v)

    rows = "".join(
        f"<tr><td style='text-align:left'>{html.escape(name)}</td><td>{xyz(b.ostium_mm)}</td>"
        f"<td>{xyz(b.seed_mm)}</td><td>{b.radius_mm:.2f}</td><td>{b.diameter_mm:.2f}</td>"
        f"<td>{xyz(b.direction, 2)}</td><td>{b.reach_mm:.0f}</td>"
        f"<td>{'' if b.split_mm is None else f'{b.split_mm:.1f}'}</td></tr>"
        for name, b in zip(names, branches, strict=True)
    )
    return (
        "<table><tr><th>branch</th><th>ostium x, y, z (mm)</th><th>seed x, y, z (mm)</th>"
        "<th>radius (mm)</th><th>diameter (mm)</th><th>direction</th><th>followed (mm)</th>"
        f"<th>first split (mm)</th></tr>{rows}</table>"
    )


def write_branch_page(
    path: Path | str,
    title: str,
    data: DetectInput,
    branches: Sequence[Any],
    names: Sequence[str],
    links: Mapping[str, str] | None = None,
    intro_html: str = "",
    inline_js: bool = False,
    reference: Sequence[Any] = (),
) -> Path:
    """Write one scan's branch page (plotly.js shared from the parent folder, as above)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if inline_js:
        script = f"<script>{_plotly_js()}</script>"
    else:
        shared = path.parent.parent / PLOTLY_FILE
        if not shared.exists():
            shared.write_text(_plotly_js(), encoding="utf-8")
        script = f'<script src="../{PLOTLY_FILE}"></script>'
    nav = " | ".join(
        f'<a href="{html.escape(url)}">{html.escape(text)}</a>'
        for text, url in (links or {}).items()
    )
    text = _BRANCH_TEMPLATE.format(
        title=html.escape(title),
        script=script,
        nav=nav,
        intro=intro_html,
        table=branch_table_html(branches, names),
        data=json.dumps(branch_page_data(data, branches, names, reference), separators=(",", ":")),
        rest=REST_OPACITY,
    )
    path.write_text(text, encoding="utf-8")
    return path


_BRANCH_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
{script}
<style>
:root {{ color-scheme: light; }}
body {{ font-family: sans-serif; margin: 1em; background: #fff; color: #111; }}
#plot {{ height: 75vh; border: 1px solid #ccc; }}
.info {{ font-size: .85em; color: #444; }}
table {{ border-collapse: collapse; font-size: .85em; margin: .5em 0; }}
td, th {{ border: 1px solid #ddd; padding: .15em .5em; text-align: right; }}
</style></head>
<body>
<div>{nav}</div>
<h2>{title}</h2>
{intro}
<p class="info">Grey: aorta. Each branch has its own colour: solid where it is measured (up to
10 mm from the aorta, or its first split), see-through beyond. Black dots: ostia. Arrows: the
direction each branch leaves in. Red, if shown: the reference annotations' ostia and directions.
Click a name in the legend to hide or show it.</p>
<div id="plot"></div>
{table}
<script>
const DATA = {data};
function decode(text, Type) {{
  const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0));
  return new Type(bytes.buffer);
}}
function mesh(m, colour, opacity, name, group, legend) {{
  const v = decode(m.v, Float32Array), f = decode(m.f, Uint32Array);
  const pick = (a, k) => a.filter((_, n) => n % 3 === k);
  return {{type: "mesh3d", x: pick(v, 0), y: pick(v, 1), z: pick(v, 2),
          i: pick(f, 0), j: pick(f, 1), k: pick(f, 2), color: colour, opacity: opacity,
          name: name, legendgroup: group, showlegend: legend, hoverinfo: "name"}};
}}
const traces = [mesh(DATA.aorta, "#9a9a9a", 0.3, "aorta", "aorta", true)];
DATA.branches.forEach(b => {{
  const label = b.name + ", radius " + b.radius.toFixed(1) + " mm";
  traces.push(mesh(b.measured, b.colour, 1.0, label, b.name, true));
  if (b.rest) traces.push(mesh(b.rest, b.colour, {rest}, b.name + " (beyond the measured part)",
                               b.name, false));
  traces.push({{type: "scatter3d", mode: "lines", x: [b.ostium[0], b.tip[0]],
               y: [b.ostium[1], b.tip[1]], z: [b.ostium[2], b.tip[2]],
               line: {{color: "#111", width: 5}}, legendgroup: b.name, showlegend: false,
               hoverinfo: "skip"}});
  traces.push({{type: "cone", x: [b.tip[0]], y: [b.tip[1]], z: [b.tip[2]],
               u: [b.direction[0]], v: [b.direction[1]], w: [b.direction[2]], sizemode: "absolute",
               sizeref: 3, anchor: "tail", colorscale: [[0, "#111"], [1, "#111"]],
               showscale: false, legendgroup: b.name, showlegend: false, hoverinfo: "skip"}});
  traces.push({{type: "scatter3d", mode: "markers+text", x: [b.ostium[0]], y: [b.ostium[1]],
               z: [b.ostium[2]], marker: {{size: 4, color: "#111"}}, text: [b.name],
               textposition: "top center", textfont: {{size: 10, color: "#111"}},
               legendgroup: b.name, showlegend: false, name: label + " (ostium)",
               hoverinfo: "name"}});
}});
DATA.reference.forEach((r, n) => {{
  traces.push({{type: "scatter3d", mode: "lines+markers+text", x: [r.ostium[0], r.tip[0]],
               y: [r.ostium[1], r.tip[1]], z: [r.ostium[2], r.tip[2]],
               line: {{color: "#d62728", width: 5, dash: "dash"}},
               marker: {{size: [6, 0], color: "#d62728", symbol: "diamond"}},
               text: ["ref " + r.name, ""], textposition: "bottom center",
               textfont: {{size: 10, color: "#d62728"}}, legendgroup: "reference",
               showlegend: n === 0, name: "reference (organisers)", hoverinfo: "text"}});
}});
const side = DATA.box.map(([low, high]) => high - low);
const longest = Math.max(...side);
const axis = n => ({{visible: false, range: DATA.box[n]}});
Plotly.newPlot("plot", traces, {{
  margin: {{l: 0, r: 0, t: 0, b: 0}},  // the legend sits outside, on the right
  scene: {{aspectmode: "manual", xaxis: axis(0), yaxis: axis(1), zaxis: axis(2),
           aspectratio: {{x: side[0] / longest, y: side[1] / longest, z: side[2] / longest}}}}
}});
</script>
</body></html>
"""
