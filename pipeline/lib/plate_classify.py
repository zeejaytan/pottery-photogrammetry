#!/usr/bin/env python3
"""Shared base-plate classifier for split components (blue 2025 and grey 2026 plates)."""

from __future__ import annotations

import colorsys
from typing import Any, Dict, Sequence


_PLATE_LONG_MIN_MM = 160.0
_PLATE_LONG_MAX_MM = 260.0
_PLATE_MID_MIN_MM = 105.0
_PLATE_MID_MAX_MM = 195.0
_PLATE_THIN_MAX_MM = 75.0
_GREY_MAX_CHROMA = 25.0
_GREY_MIN_MEAN = 110.0
_BLUE_MIN_DIFF = 20.0
_BLUE_MIN_SAT = 0.25
_BLUE_HUE_MIN = 0.52
_BLUE_HUE_MAX = 0.72


def _channels(mean_bgr: Sequence[float]) -> tuple[float, float, float]:
    vals = [float(v) for v in mean_bgr]
    if len(vals) != 3:
        raise ValueError(f"mean_bgr must have 3 BGR channels, got {len(vals)}")
    return vals[0], vals[1], vals[2]


def _extent_dims(extent_mm: Sequence[float]) -> tuple[float, float, float]:
    vals = sorted(float(v) for v in extent_mm)
    if len(vals) != 3:
        raise ValueError(f"extent_mm must have 3 dimensions, got {len(vals)}")
    return vals[0], vals[1], vals[2]


def _is_plate_extent(extent_mm: Sequence[float]) -> bool:
    thin, mid, longest = _extent_dims(extent_mm)
    return (
        _PLATE_LONG_MIN_MM <= longest <= _PLATE_LONG_MAX_MM
        and _PLATE_MID_MIN_MM <= mid <= _PLATE_MID_MAX_MM
        and thin <= _PLATE_THIN_MAX_MM
    )


def _is_blue(mean_bgr: Sequence[float]) -> bool:
    b, g, r = _channels(mean_bgr)
    if b - max(r, g) >= _BLUE_MIN_DIFF:
        return True
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    return _BLUE_HUE_MIN <= h <= _BLUE_HUE_MAX and s >= _BLUE_MIN_SAT and v > 0.0


def _is_neutral_grey(mean_bgr: Sequence[float]) -> bool:
    b, g, r = _channels(mean_bgr)
    chroma = max(b, g, r) - min(b, g, r)
    mean = (b + g + r) / 3.0
    return chroma <= _GREY_MAX_CHROMA and mean >= _GREY_MIN_MEAN


def classify_component(
    mean_bgr: Sequence[float],
    extent_mm: Sequence[float],
    watertight: bool,
) -> Dict[str, Any]:
    """Classify a split component as PLATE or SHERD from colour, size and openness."""
    b, g, r = _channels(mean_bgr)
    is_open_bottom = not bool(watertight)
    plate_sized = _is_plate_extent(extent_mm)
    if _is_blue(mean_bgr) and (plate_sized or is_open_bottom):
        where = "plate-sized" if plate_sized else "open-bottom"
        return {
            "is_plate_guess": True,
            "role_guess": "PLATE",
            "plate_reason": (
                f"blue-dominant mean_bgr=[{b:.1f}, {g:.1f}, {r:.1f}] "
                f"on {where} component"
            ),
        }
    if _is_neutral_grey(mean_bgr) and is_open_bottom and plate_sized:
        mean = (b + g + r) / 3.0
        return {
            "is_plate_guess": True,
            "role_guess": "PLATE",
            "plate_reason": (
                f"neutral-grey mean_bgr=[{b:.1f}, {g:.1f}, {r:.1f}] "
                f"(mean {mean:.1f}), open-bottom plate-sized component"
            ),
        }
    return {"is_plate_guess": False, "role_guess": "SHERD", "plate_reason": ""}


def is_plate_guess(
    mean_bgr: Sequence[float],
    extent_mm: Sequence[float],
    watertight: bool,
) -> Dict[str, Any]:
    """Spec-named alias for :func:`classify_component`."""
    return classify_component(mean_bgr, extent_mm, watertight)
