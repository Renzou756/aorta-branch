"""Plain words and numbers as the screen and the report write them (no maths beyond that).

Directions are LPS: +x left, +y posterior, +z superior. Negative numbers use a true minus sign
(U+2212).
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Names of each direction's positive and negative sense, in LPS order (x, y, z).
_SENSES = (("left", "right"), ("posterior", "anterior"), ("superior", "inferior"))
#: A component this large is named; half as large is "slightly".
NAMED, SLIGHT = 0.5, 0.25


def course_terms(direction: Any) -> tuple[list[str], list[str]]:
    """The words for where a branch heads: (clear, slight), largest component first.

    Components with ``|c| >= 0.5`` are named, ``0.25 <= |c| < 0.5`` are "slightly"; smaller
    ones are left out. LPS: +x left, +y posterior, +z superior.
    """
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    clear, slight = [], []
    for k in np.argsort(-np.abs(d)):
        word = _SENSES[k][0] if d[k] > 0 else _SENSES[k][1]
        if abs(d[k]) >= NAMED:
            clear.append(word)
        elif abs(d[k]) >= SLIGHT:
            slight.append(word)
    return clear, slight


def course_words(direction: Any) -> str:
    """Plain words for a branch's course, e.g. ``"Right, slightly inferior"``."""
    clear, slight = course_terms(direction)
    parts = []
    if clear:
        parts.append(" and ".join(clear))
    if slight:
        parts.append("slightly " + " and ".join(slight))
    text = ", ".join(parts)
    return text[:1].upper() + text[1:]


def wall_words(wall: str) -> str:
    """``"right anterolateral"`` → ``"Right anterolateral wall"``."""
    return wall[:1].upper() + wall[1:] + " wall"


def signed(value: float, decimals: int) -> str:
    """A number with a true minus sign (U+2212), as the screen shows numbers."""
    return f"{value:.{decimals}f}".replace("-", "−")


def point_words(point: Any, decimals: int = 2) -> str:
    """``"12.34, −56.78, 123.45"``."""
    return ", ".join(signed(float(v), decimals) for v in point)
