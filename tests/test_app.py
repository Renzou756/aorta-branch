"""End-to-end tests of the dashboard page with Streamlit's AppTest (synthetic data only)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import SimpleITK as sitk
from streamlit.testing.v1 import AppTest

import phantoms
from aorta_branch import dashboard

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
TIMEOUT_S = 300


def fresh() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    return at


def page_text(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def test_the_first_visit_opens_the_new_scan_panel():
    at = fresh()
    assert not at.exception
    assert at.button(key="find").disabled  # nothing uploaded yet
    assert "Or try the synthetic example" in [b.label for b in at.button]
    assert "never stored" in page_text(at)
    assert "Research use only. Not for diagnostic use." in page_text(at)


def test_the_header_follows_the_light_or_dark_mode():
    at = fresh()
    css = next(m.value for m in at.markdown if "--bg-chrome" in m.value)
    assert "html.ab-light" in css
    assert "prefers-color-scheme" not in css  # dark by default, even on a light system
    assert dashboard.theme_css("ab-") in css
    rules = css.replace(dashboard.theme_css("ab-"), "").replace(dashboard.font_faces(), "")
    assert not re.findall(r"#[0-9A-Fa-f]{6}\b", rules)  # every other colour is a variable
    assert at.get("iframe")  # the loader that applies a saved choice before any results


def test_the_synthetic_example_runs_end_to_end():
    at = fresh()
    at.button(key="example").click().run()
    assert not at.exception
    run = at.session_state["run"]
    assert run.synthetic and run.case_name == "Synthetic example"
    assert len(run.scene["branches"]) == 9
    assert "Synthetic example: a computer-drawn scan, not a patient." in page_text(at)
    view = results_view(at)
    assert '"name":"Branch 1"' in view and '"name":"Branch 9"' in view
    assert '"label":"Adequate"' in view and "Draft report" in view
    labels = [b.label for b in at.get("download_button")]
    assert labels == ["JSON", "CSV", "Report"]


def results_view(at: AppTest) -> str:
    """The results view's HTML (the one component on the page)."""
    frames = at.get("iframe")
    assert len(frames) == 1
    return frames[0].proto.srcdoc


def test_a_second_visit_to_the_example_reuses_the_first_run():
    first = fresh()
    first.button(key="example").click().run()
    second = fresh()  # another visitor, same server: the example is not run again
    second.button(key="example").click().run()
    assert not second.exception
    assert second.session_state["run"] is first.session_state["run"]


def upload(at: AppTest, ct: tuple[str, bytes], mask: tuple[str, bytes]) -> AppTest:
    at.file_uploader(key="ct_0").upload(*ct)
    at.file_uploader(key="mask_0").upload(*mask)
    at.run()
    at.button(key="find").click().run()
    return at


@pytest.fixture(scope="module")
def scan_files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("uploads")
    p = phantoms.aorta_phantom("straight", spacing_mm=1.5, noise_sd_hu=20.0)
    ct = phantoms.write_image(p.image, folder / "ct.nii.gz").read_bytes()
    mask = phantoms.write_image(p.mask, folder / "mask.nii.gz").read_bytes()
    small = sitk.RegionOfInterest(p.mask, [10, 10, 10], [0, 0, 0])
    cropped = phantoms.write_image(small, folder / "small.nii.gz").read_bytes()
    empty = phantoms.write_image(p.mask * 0, folder / "empty.nii.gz").read_bytes()
    return {"ct": ct, "mask": mask, "small": cropped, "empty": empty}


@pytest.mark.parametrize(
    ("ct_name", "mask_name", "message"),
    [
        ("broken.nii", "mask", "could not be read"),
        ("ct", "small", "different sizes"),
        ("ct", "empty", "mask is empty"),
    ],
)
def test_bad_uploads_show_their_message_and_do_not_run(scan_files, ct_name, mask_name, message):
    ct = (
        (ct_name, b"not a scan" * 100)
        if ct_name == "broken.nii"
        else ("ct.nii.gz", scan_files[ct_name])
    )
    at = upload(fresh(), ct, (f"{mask_name}.nii.gz", scan_files[mask_name]))
    assert not at.exception
    assert any(message in e.value for e in at.error)
    assert "run" not in at.session_state


def test_an_upload_runs_and_names_the_case_after_the_ct_file(scan_files):
    at = upload(fresh(), ("ct.nii.gz", scan_files["ct"]), ("mask.nii.gz", scan_files["mask"]))
    assert not at.exception and not at.error
    run = at.session_state["run"]
    assert run.case_name == "ct" and not run.synthetic
    assert len(run.scene["branches"]) > 0
