from __future__ import annotations

from typing import Any

from .policy import is_lossless_coercion


def coerce_arguments(schema: dict[str, Any], raw: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    props = schema.get("properties", {})
    result = dict(raw)
    corrections: list[dict[str, Any]] = []
    for key, meta in props.items():
        if key not in result:
            if "default" in meta:
                result[key] = meta["default"]
                corrections.append({"field": key, "from": None, "to": meta["default"], "reason": "default"})
            continue
        value = result[key]
        expected = meta.get("type")
        if expected == "integer" and not isinstance(value, bool) and isinstance(value, str) and value.strip().lstrip("+-").isdigit():
            coerced = int(value)
            if is_lossless_coercion("integer", value, coerced):
                corrections.append({"field": key, "from": value, "to": coerced, "reason": "int_string"})
                result[key] = coerced
        elif expected == "number" and not isinstance(value, bool) and isinstance(value, str):
            try:
                coerced = float(value)
            except ValueError:
                continue
            if is_lossless_coercion("number", value, coerced):
                corrections.append({"field": key, "from": value, "to": coerced, "reason": "float_string"})
                result[key] = coerced
    return result, corrections
