"""aorta-branch: the dashboard page.

Run locally with ``uv run streamlit run app/streamlit_app.py``. This file only lays out the page;
every calculation is a function in :mod:`aorta_branch.dashboard`. Colours, sizes and fonts come
from ``DESIGN.md``.

The header and the New scan panel (uploads, the example, the five steps, input errors) are
Streamlit; the results view below them (toolbar, 3D view, the three live slice panels and the
findings panel) is one HTML component, :func:`aorta_branch.dashboard.component_html`, whose every
interaction runs in the browser without a Streamlit rerun.
"""

from __future__ import annotations

import html

import streamlit as st
import streamlit.components.v1 as components

from aorta_branch import dashboard
from aorta_branch.dashboard import InputError, Run
from aorta_branch.report import RUO

st.set_page_config(
    page_title="aorta-branch",
    page_icon=dashboard.favicon(),
    layout="wide",
    initial_sidebar_state="collapsed",
)

PRIVACY = (
    "Files are processed on the app's server and never stored: temporary copies are deleted "
    "after each run, and the rest when you close the page."
)
SYNTHETIC_NOTE = "Synthetic example: a computer-drawn scan, not a patient."

#: The line mark: the aorta with branches leaving it.
LOGO = (
    '<svg class="ab-logo" width="16" height="16" viewBox="0 0 18 18" fill="none" '
    'aria-hidden="true">'
    '<path d="M8 1.5v15M8 6.5l6-2.5M8 10l-5 1.5M8 13l5 2" stroke="currentColor" stroke-width="1.8" '
    'stroke-linecap="round"/></svg>'
)
#: Puts the user's light or dark choice on the page before the results view exists (the New
#: scan panel on a first visit); the results view keeps it in step after that.
THEME_LOADER = f"""<script>
try {{
  const root = window.parent.document.documentElement;
  const saved = localStorage.getItem("{dashboard.THEME_KEY}");
  if (saved) {{ root.classList.toggle("ab-light", saved === "light");
    root.classList.toggle("ab-dark", saved !== "light"); }}
}} catch (err) {{}}
</script>"""
#: The results view's height before its own script fits it to the browser window.
VIEW_HEIGHT = 900

# DESIGN.md tokens. Fonts: Atkinson Hyperlegible Next and Mono (bundled), system fallbacks.
# Colours are the chrome's variables (dashboard.CHROME): dark, or light when <html> has the
# class "ab-light", which the results view (or THEME_LOADER) sets from the user's choice.
CSS = """
<style>
/*__FONT_FACES__*/
/*__THEME__*/
:root {
  --ui: "Atkinson Hyperlegible Next", system-ui, -apple-system, "Segoe UI", sans-serif;
  --data: "Atkinson Hyperlegible Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
}
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: var(--bg-chrome); color: var(--text); }
.stApp, .stApp p, .stApp label, .stApp button { font-family: var(--ui); font-size: 13px; }
header[data-testid="stHeader"], [data-testid="stToolbar"], footer { display: none; }
.block-container { padding: 0 16px 0 16px !important; max-width: none !important; }
/* The results view ends exactly at the window's bottom edge: no baseline gap under the frame. */
iframe[data-testid="stIFrame"] { display: block; }
.ab-header { display: flex; align-items: baseline; gap: 12px; padding: 12px 0 10px 0; min-width: 0;
  white-space: nowrap; overflow: hidden;
  border-bottom: 1px solid var(--line); }
/* The name and study line give way first ("…"); the buttons wrap only on narrow screens. */
[data-testid="stElementContainer"]:has(.ab-header) { flex: 1 1 240px; min-width: 240px; }
.ab-logo { flex: none; align-self: center; color: var(--text); }
.ab-rule { flex: none; align-self: center; width: 1px; height: 20px;
  background: var(--line-strong); }
.ab-brand { flex: none; font-size: 14px; font-weight: 600; color: var(--text-strong); }
.ab-case { flex: none; font-size: 14px; font-weight: 600; color: var(--text-strong); }
.ab-study { min-width: 0; overflow: hidden; text-overflow: ellipsis; font-family: var(--data);
  font-size: 12px; color: var(--text-muted); }
.ab-ruo { font-size: 12px; color: var(--text-muted); text-align: right; white-space: nowrap; }
.ab-note { font-size: 12px; color: var(--text-muted); padding: 8px 0 0 0; }
.ab-steps { list-style: none; padding: 0; margin: 8px 0; }
.ab-steps li { font-size: 13px; color: var(--text-muted); padding: 2px 0; }
.ab-steps li.done { color: var(--text); }
.ab-steps li.done::before { content: "✓"; color: var(--ok); margin-right: 8px; }
.ab-steps li.todo::before { content: "·"; margin-right: 12px; }
.ab-steps li.doing { color: var(--text); }
.ab-steps li.doing::before { content: ""; display: inline-block; box-sizing: border-box;
  width: 10px; height: 10px; margin-right: 8px; vertical-align: -1px; border-radius: 999px;
  border: 1.5px solid var(--track); border-top-color: var(--text);
  animation: ab-spin 800ms linear infinite; }
@keyframes ab-spin { to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { .ab-steps li.doing::before { animation: none; } }
.ab-time { font-family: var(--data); font-size: 12px; color: var(--text-muted); }
.stButton button[kind="primary"] { background: var(--primary-bg); color: var(--primary-fg);
  border-radius: 6px; border: none; min-height: 32px; }
.stButton button[kind="primary"]:disabled { background: var(--bg-selected);
  color: var(--text-off); }
.stButton button[kind="tertiary"] { color: var(--text-soft); }
.stButton button[kind="tertiary"]:hover { color: var(--text-strong); }
.stButton button { border-radius: 6px; white-space: nowrap; }
.stDownloadButton button { border-radius: 6px; white-space: nowrap; min-height: 32px; width: 100%;
  background: transparent; color: var(--text-soft); border: 1px solid var(--line-strong); }
.stDownloadButton button:hover { background: var(--bg-control-hover); color: var(--text-strong);
  border-color: var(--line-strong); }
*:focus-visible { outline: 2px solid var(--focus) !important; outline-offset: 2px; }
/* Streamlit's own parts the chrome shows: the New scan panel and its file pickers. */
[data-testid="stDialog"] [role="dialog"] { background: var(--bg-chrome); color: var(--text); }
[data-testid="stDialog"] [role="dialog"] h2,
[data-testid="stDialog"] [role="dialog"] button[aria-label="Close"] { color: var(--text-strong); }
[data-testid="stWidgetLabel"] p { color: var(--text); }
[data-testid="stFileUploaderDropzone"] { background: var(--bg-toolbar);
  border: 1px dashed var(--line-strong); }
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] svg { color: var(--text-muted); }
[data-testid="stFileUploaderDropzone"] button { background: var(--bg-chrome); color: var(--text);
  border: 1px solid var(--line-strong); }
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileName"] { color: var(--text); }
[data-testid="stElementContainer"]:has(iframe[height="0"]) { display: none; }
</style>
"""


@st.cache_resource(show_spinner=False)
def page_css() -> str:
    """The page's CSS with the bundled fonts inlined (read once per server)."""
    return CSS.replace("/*__FONT_FACES__*/", dashboard.font_faces()).replace(
        "/*__THEME__*/", dashboard.theme_css("ab-")
    )


@st.cache_resource(show_spinner=False)
def example_store() -> dict[str, Run]:
    """Holds the synthetic example's run, shared by every visitor (it holds no one's data)."""
    return {}


def example_run(on_step: dashboard.StepCallback) -> Run:
    """The synthetic example, run once per server; later visitors see its steps at once.

    The run is kept outside ``st.cache_resource``'s own return value on purpose: a cached
    function that draws (the steps) cannot be replayed on the next visit.
    """
    store = example_store()
    if "run" not in store:
        store["run"] = dashboard.run_example(on_step)
    else:
        for step, seconds in enumerate(store["run"].step_seconds):
            on_step(step, seconds)
    return store["run"]


def step_state(n: int, done: int) -> str:
    """``done``, ``doing`` (the running step, which spins) or ``todo``."""
    return "done" if n < done else "doing" if n == done else "todo"


def steps_html(done: int, seconds: float | None = None) -> str:
    items = "".join(
        f'<li class="{step_state(n, done)}">{html.escape(step)}</li>'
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
    """One row: the mark, name, case and study line (cut short with "…" when space runs out),
    then the research-use line, the three downloads and New scan, each as wide as its text."""
    case = html.escape(run.case_name) if run else "No scan loaded"
    study = html.escape(run.study_line) if run else ""
    bar = st.container(horizontal=True, vertical_alignment="center", gap="small", wrap=True)
    bar.markdown(
        f'<div class="ab-header">{LOGO}<span class="ab-brand">aorta-branch</span>'
        '<span class="ab-rule" aria-hidden="true"></span>'
        f'<span class="ab-case">{case}</span><span class="ab-study">{study}</span></div>',
        unsafe_allow_html=True,
        width="stretch",
    )
    bar.markdown(f'<div class="ab-ruo">{RUO}</div>', unsafe_allow_html=True, width="content")
    if run is not None:
        for label, (name, data, mime) in run_downloads(run).items():
            # on_click="ignore": a download does not rerun the page.
            bar.download_button(
                label, data, file_name=name, mime=mime, on_click="ignore", key=f"dl_{label}"
            )
    if bar.button("New scan", type="primary", key="new_scan"):
        new_scan()


def run_downloads(run: Run) -> dict[str, tuple[str, str, str]]:
    """The run's three downloads, made once per run and kept in the session."""
    if st.session_state.get("downloads_for") is not run:
        st.session_state["downloads"] = dashboard.downloads(run)
        st.session_state["downloads_for"] = run
    return st.session_state["downloads"]


def results_view(run: Run) -> None:
    """The results view, built once per run and kept in the session (reruns reuse it)."""
    if st.session_state.get("view_for") is not run:
        st.session_state["view_html"] = dashboard.component_html(run)
        st.session_state["view_for"] = run
    components.html(st.session_state["view_html"], height=VIEW_HEIGHT, scrolling=False)


def main() -> None:
    st.markdown(page_css(), unsafe_allow_html=True)
    run: Run | None = st.session_state.get("run")
    header(run)
    if run is None:
        components.html(THEME_LOADER, height=0)
        new_scan()  # first visit: the panel opens by itself
        return
    if run.synthetic:
        st.markdown(f'<div class="ab-note">{SYNTHETIC_NOTE}</div>', unsafe_allow_html=True)
    results_view(run)


main()
