"""Every branch-finding method, by name, all called the same way."""

from __future__ import annotations

from collections.abc import Callable

from aorta_branch import fills, kernels, wallscan
from aorta_branch.config import DetectConfig
from aorta_branch.detect import Candidate, DetectInput

Method = Callable[[DetectInput, DetectConfig], list[Candidate]]


def _fill(name: str) -> Method:
    return lambda data, cfg: fills.METHODS[name](data, cfg.fills)


METHODS: dict[str, Method] = {
    **{name: _fill(name) for name in fills.METHODS},
    "frangi": kernels.frangi,
    "oof": kernels.oof,
    "wall_scan": wallscan.wall_scan,
}
