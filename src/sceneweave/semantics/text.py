"""Semantic label normalization."""

from __future__ import annotations

import re
from typing import Any


def normalize_label(value: Any, fallback: str = "") -> str:
    label = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
    return label or fallback
