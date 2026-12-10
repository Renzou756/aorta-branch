"""Memory and run time of one dashboard run, and what might predict them.

The public app runs on Streamlit Community Cloud, which gives about 2.7 GB of memory and 2 CPU
cores. A run that needs more memory is killed. This module measures, for one scan, what the
app's run actually uses, so the size limits can be set from evidence:

- :func:`aorta_branch.io.read_header`: a NIfTI file's grid from its header
  alone (no voxels read), and the voxel count after resampling to the pipeline's isotropic
  grid. This is what a size check can see as a file arrives.
- :class:`MemorySampler`: this process's memory, sampled every few milliseconds in a
  background thread, with marks at each step, so the peak can be placed in a step.
- :func:`limit_cpus`: keep this process on ``n`` cores, to behave more like the host.
- :func:`measure_upload`: one run as the app does it, from the files' bytes to the page's HTML
  and downloads, returning one row of numbers.

Who uses what: the app uses none of this module; the pipeline's command line uses only
:func:`peak_mb`, to report peak memory, which needs no extra package except on Windows (there
it needs ``psutil`` and reports nothing without it); ``scripts/measure_runs.py`` uses the rest,
which needs ``psutil`` (a development dependency). Each case should run in a fresh process
(``scripts/measure_runs.py`` does that), since a process's peak memory never goes down.
"""

from __future__ import annotations

import math
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from aorta_branch import io

#: Sampling interval of :class:`MemorySampler` (seconds).
SAMPLE_SECONDS = 0.02

#: Environment variables that cap the thread pools of numpy's BLAS and OpenMP. They only take
#: effect if set before numpy is imported, so the parent process passes them to the child.
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
)


def thread_env(n: int) -> dict[str, str]:
    """A copy of the environment with every thread pool capped at ``n``."""
    env = dict(os.environ)
    env.update({name: str(n) for name in THREAD_VARIABLES})
    return env


# --------------------------------------------------------------------------- memory


def _process():
    import psutil  # development dependency only

    return psutil.Process()


def current_mb() -> float:
    """This process's resident memory now (MB; the working set on Windows)."""
    return _process().memory_info().rss / 1024**2


def peak_mb() -> float | None:
    """This process's peak memory so far, as the system records it (MB).

    ``None`` on Windows without ``psutil`` (the pipeline's command line can run there).
    """
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 1024**2 if sys.platform == "darwin" else peak / 1024
    try:
        return _process().memory_info().peak_wset / 1024**2
    except ImportError:
        return None


@dataclass
class MemorySampler:
    """Samples this process's memory in a background thread.

    Use as a context manager; :meth:`mark` names the moment a step ends, so
    :meth:`step_peaks` can give each step's highest sample.
    """

    interval: float = SAMPLE_SECONDS
    samples: list[tuple[float, float]] = field(default_factory=list)  # (seconds, MB)
    marks: list[tuple[str, float]] = field(default_factory=list)  # (name, seconds)
    _start: float = 0.0
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def __enter__(self) -> MemorySampler:
        self._start = perf_counter()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()

    def _sample(self) -> None:
        self.samples.append((perf_counter() - self._start, current_mb()))

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def mark(self, name: str) -> None:
        self._sample()
        self.marks.append((name, perf_counter() - self._start))

    def step_peaks(self) -> dict[str, float]:
        """Highest sample (MB) between each mark and the one before it."""
        peaks: dict[str, float] = {}
        begin = 0.0
        for name, end in self.marks:
            inside = [mb for t, mb in self.samples if begin <= t <= end]
            peaks[name] = max(inside) if inside else math.nan
            begin = end
        return peaks


def limit_cpus(n: int) -> list[int]:
    """Keep this process (and its threads) on its first ``n`` allowed cores.

    Thread pools that size themselves from the machine's core count (SciPy's FFT with
    ``workers=-1``) still start more threads, but they share ``n`` cores, as on a host that
    grants ``n`` cores. SimpleITK's own pool is capped too. Returns the cores used.
    """
    import SimpleITK as sitk

    process = _process()
    cores = process.cpu_affinity()[:n]  # type: ignore[union-attr]
    process.cpu_affinity(cores)  # type: ignore[union-attr]
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(n)
    return cores


# --------------------------------------------------------------------------- one run

#: Names of the app's five steps, then the page (HTML and downloads), as recorded marks.
STEP_KEYS = ("checked", "prepared", "found", "measured", "built", "page")


def measure_upload(ct_path: Path | str, mask_path: Path | str) -> dict[str, Any]:
    """Run one scan the way the app does and return its time, memory and size figures.

    The app's memory holds, on top of the pipeline: Streamlit's copy of each uploaded file, and
    the copy the page takes out of it (``UploadedFile.getvalue``). Both are held here too, for
    the whole run, as in the app. Then :func:`aorta_branch.dashboard.run_upload` (the five
    steps), the page's HTML and the downloads.
    """
    from aorta_branch import dashboard
    from aorta_branch.config import load_config

    ct_path, mask_path = Path(ct_path), Path(mask_path)
    ct_grid = io.read_header(ct_path)
    spacing = load_config().resample.spacing_mm
    start_mb = current_mb()
    with MemorySampler() as sampler:
        held = [bytearray(ct_path.read_bytes()), bytearray(mask_path.read_bytes())]  # Streamlit
        ct_data, mask_data = bytes(held[0]), bytes(held[1])  # the page's getvalue() copies

        def on_step(step: int, seconds: float) -> None:
            sampler.mark(STEP_KEYS[step])

        run = dashboard.run_upload(ct_path.name, ct_data, mask_path.name, mask_data, on_step)
        page = dashboard.component_html(run)
        dashboard.downloads(run)
        sampler.mark("page")
    data = run.result.data
    levels = data.levels
    voxel_ml = data.spacing_mm**3 / 1000
    row: dict[str, Any] = {
        "ct_mb": ct_path.stat().st_size / 1024**2,
        "mask_mb": mask_path.stat().st_size / 1024**2,
        "upload_mb": (ct_path.stat().st_size + mask_path.stat().st_size) / 1024**2,
        "size": " x ".join(str(n) for n in ct_grid.size),
        "spacing_mm": " x ".join(f"{s:.3f}" for s in ct_grid.spacing_mm),
        "voxels_m": ct_grid.voxels / 1e6,
        "voxels_resampled_m": ct_grid.voxels_at(spacing) / 1e6,
        "prepared_voxels_m": data.image_hu.size / 1e6,
        "aorta_ml": float(np.count_nonzero(data.aorta)) * voxel_ml,
        "noise_sd_hu": levels.noise_sd_hu,
        "cnr": levels.cnr,
        "candidates": len(run.result.candidates),
        "branches": len(run.result.branches),
        "seconds": run.seconds,
        "page_mb": len(page.encode()) / 1024**2,
        "start_mb": start_mb,
        "peak_mb": peak_mb(),
        "sampled_peak_mb": max(mb for _, mb in sampler.samples),
    }
    begin = 0.0
    for name, at in sampler.marks:
        row[f"s_{name}"] = at - begin
        begin = at
    row["seconds_with_page"] = begin
    for name, mb in sampler.step_peaks().items():
        row[f"mb_{name}"] = mb
    row["trace"] = [[round(t, 3), round(mb, 1)] for t, mb in sampler.samples]
    row["trace_marks"] = [[name, round(t, 3)] for name, t in sampler.marks]
    return row


# --------------------------------------------------------------------------- what predicts it


def spearman(runs, targets: list[str], predictors: list[str]):
    """Spearman's rank correlation of each predictor with each target (a DataFrame,
    predictors as rows). Rank-based, so one extreme scan does not dominate."""
    import pandas as pd

    return pd.DataFrame(
        {
            target: [runs[p].corr(runs[target], method="spearman") for p in predictors]
            for target in targets
        },
        index=predictors,
    )
