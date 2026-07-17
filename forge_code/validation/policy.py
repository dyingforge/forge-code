from __future__ import annotations

from typing import Any


def is_lossless_coercion(expected_type: str, raw: Any, coerced: Any) -> bool:
    if expected_type == "integer":
        if isinstance(raw, bool):
            return False
        if isinstance(raw, int):
            return True
        if isinstance(raw, str) and raw.strip().lstrip("+-").isdigit():
            return int(raw) == coerced
        return False
    if expected_type == "number":
        if isinstance(raw, bool):
            return False
        if isinstance(raw, (int, float)):
            return True
        if isinstance(raw, str):
            try:
                return float(raw) == float(coerced)
            except ValueError:
                return False
        return False
    if expected_type == "boolean":
        return isinstance(raw, bool)
    if expected_type == "string":
        return isinstance(raw, str) or raw is None
    return False
