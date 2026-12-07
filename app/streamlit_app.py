"""aorta-branch: the dashboard page.

Run locally with ``uv run streamlit run app/streamlit_app.py``. This file only lays out the page;
every calculation is a function in :mod:`aorta_branch.dashboard`. Colours, sizes and fonts come
from ``DESIGN.md``.

PR 2a: header, the New scan panel (uploads, the example, the five steps, input errors) and the
findings list. The 3D view and live slice panels arrive in PR 2b.
"""

from __future__ import annotations

import html

import streamlit as st

from aorta_branch import dashboard
from aorta_branch.dashboard import InputError, Run

st.set_page_config(page_title="aorta-branch", layout="wide", initial_sidebar_state="collapsed")

#: Branch colours, in order (DESIGN.md, branch-1…5).
BRANCH_COLOURS = ("#5B9BF8", "#F59E4C", "#43C59E", "#B48CF2", "#EF6F9B")
PRIVACY = "Files are processed on the app's server, deleted when the run ends, and never stored."
SYNTHETIC_NOTE = "Synthetic example: a computer-drawn scan, not a patient."

# DESIGN.md tokens. Fonts: Atkinson Hyperlegible Next and Mono, with system fallbacks until the
# font files are bundled (PR 2b).
CSS = """
<style>
:root {
  --ui: "Atkinson Hyperlegible Next", system-ui, -apple-system, "Segoe UI", sans-serif;
  --data: "Atkinson Hyperlegible Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
}
html, body, .stApp, [data-testid="stAppViewContainer"] { background: #0C1015; color: #D7DCE2; }
.stApp, .stApp p, .stApp label, .stApp button { font-family: var(--ui); font-size: 13px; }
header[data-testid="stHeader"], [data-testid="stToolbar"], footer { display: none; }
.block-container { padding: 0 16px 16px 16px !important; max-width: none !important; }
.ab-header { display: flex; align-items: baseline; gap: 12px; padding: 12px 0 10px 0;
  border-bottom: 1px solid #1A1F26; }
.ab-brand { font-size: 14px; font-weight: 600; color: #F1F3F6; }
.ab-case { font-size: 14px; color: #F1F3F6; }
.ab-study { font-family: var(--data); font-size: 12px; color: #8B949E; }
.ab-ruo { font-size: 12px; color: #8B949E; text-align: right; padding-top: 14px; }
.ab-note { font-size: 12px; color: #8B949E; padding: 8px 0 0 0; }
.ab-steps { list-style: none; padding: 0; margin: 8px 0; }
.ab-steps li { font-size: 13px; color: #8B949E; padding: 2px 0; }
.ab-steps li.done { color: #D7DCE2; }
.ab-steps li.done::before { content: "✓"; color: #4CC285; margin-right: 8px; }
.ab-steps li.todo::before { content: "·"; margin-right: 12px; }
.ab-time { font-family: var(--data); font-size: 12px; color: #8B949E; }
.ab-section { font-size: 16px; font-weight: 600; color: #F1F3F6; margin: 16px 0 8px 0; }
.ab-list { width: 100%; border-collapse: collapse; }
.ab-list td { white-space: nowrap; padding: 8px; border-bottom: 1px solid #1A1F26; }
.ab-list td.num { font-family: var(--data); text-align: right; white-space: nowrap; }
.ab-dot { display: inline-block; width: 8px; height: 8px; border-radius: 999px; margin-right: 8px; }
.ab-muted { color: #8B949E; }
.ab-placeholder { border: 1px solid #1A1F26; background: #000; color: #8B949E; font-size: 13px;
  min-height: 420px; display: flex; align-items: center; justify-content: center; }
.stButton button[kind="primary"] { background: #E6EAEE; color: #07090C; border-radius: 6px;
  border: none; min-height: 32px; }
.stButton button { border-radius: 6px; }
*:focus-visible { outline: 2px solid #8AB4F8 !important; outline-offset: 2px; }
</style>
"""


@st.cache_resource(show_spinner=False)
def example_run(_on_step: dashboard.StepCallback | None = None) -> Run:
    """The synthetic example, run once per server and shared (it holds no one's data)."""
    return dashboard.run_example(_on_step)


def steps_html(done: int, seconds: float | None = None) -> str:
    items = "".join(
        f'<li class="{"done" if n < done else "todo"}">{html.escape(step)}</li>'
        for n, step in enumerate(dashboard.STEPS)
    )
    time = f'<div class="ab-time">{seconds:.1f} s</div>' if seconds is not None else ""
    return f'<ul class="ab-steps">{items}</ul>{time}'


def run_with_steps(start_run) -> None:
    """Run, showing the five steps as they end; keep the result or show the input error."""
    area = st.empty()
    area.markdown(steps_html(0), unsafe_allow_html=True)

    def on_step(step: int, seconds: float) -> None:
        area.markdown(steps_html(step + 1, seconds), unsafe_allow_html=True)

    try:
        run = start_run(on_step)
    except InputError as err:
        area.empty()
        st.error(str(err))
        return
    st.session_state["run"] = run
    st.session_state["upload_key"] = st.session_state.get("upload_key", 0) + 1  # release files
    st.rerun()


@st.dialog("New scan", width="medium", position="right")
def new_scan() -> None:
    key = st.session_state.get("upload_key", 0)
    ct = st.file_uploader("CT angiogram", type=["nii", "gz"], key=f"ct_{key}")
    mask = st.file_uploader("Aorta segmentation", type=["nii", "gz"], key=f"mask_{key}")
    st.markdown('<div class="ab-note">NIfTI, same grid.</div>', unsafe_allow_html=True)
    find = st.button(
        "Find branches", type="primary", disabled=ct is None or mask is None, key="find"
    )
    example = st.button("Or try the synthetic example", type="tertiary", key="example")
    st.markdown(f'<div class="ab-note">{PRIVACY}</div>', unsafe_allow_html=True)
    if find and ct is not None and mask is not None:
        ct_name, ct_data = ct.name, ct.getvalue()
        mask_name, mask_data = mask.name, mask.getvalue()
        run_with_steps(
            lambda on_step: dashboard.run_upload(ct_name, ct_data, mask_name, mask_data, on_step)
        )
    elif example:
        run_with_steps(lambda on_step: example_run(on_step))


def header(run: Run | None) -> None:
    left, right = st.columns([5, 2], vertical_alignment="center")
    case = html.escape(run.case_name) if run else "No scan loaded"
    study = html.escape(run.study_line) if run else ""
    left.markdown(
        '<div class="ab-header"><span class="ab-brand">aorta-branch</span>'
        f'<span class="ab-case">{case}</span><span class="ab-study">{study}</span></div>',
        unsafe_allow_html=True,
    )
    with right:
        ruo, button = st.columns([3, 1], vertical_alignment="center")
        ruo.markdown(
            '<div class="ab-ruo">Research use only. Not for diagnostic use.</div>',
            unsafe_allow_html=True,
        )
        if button.button("New scan", type="primary", key="new_scan"):
            new_scan()


def findings(run: Run) -> None:
    rows = dashboard.finding_rows(run)
    st.markdown('<div class="ab-section">Findings</div>', unsafe_allow_html=True)
    if not rows:
        st.markdown('<div class="ab-muted">No branches found.</div>', unsafe_allow_html=True)
        return
    body = "".join(
        "<tr>"
        f'<td><span class="ab-dot" style="background:{BRANCH_COLOURS[r["colour"]]}"></span>'
        f"{html.escape(r['name'])}</td>"
        f'<td class="ab-muted">{html.escape(r["origin"])}</td>'
        f'<td class="num">z {r["z_mm"]:.1f}</td>'
        f'<td class="num">{r["diameter_mm"]:.2f} mm</td>'
        "</tr>"
        for r in rows
    )
    st.markdown(f'<table class="ab-list">{body}</table>', unsafe_allow_html=True)


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    run: Run | None = st.session_state.get("run")
    header(run)
    if run is None:
        new_scan()  # first visit: the panel opens by itself
        return
    if run.synthetic:
        st.markdown(f'<div class="ab-note">{SYNTHETIC_NOTE}</div>', unsafe_allow_html=True)
    views, side = st.columns([3, 1])
    views.markdown(
        '<div class="ab-placeholder">3D view and slice panels: next update</div>',
        unsafe_allow_html=True,
    )
    with side:
        findings(run)


main()
