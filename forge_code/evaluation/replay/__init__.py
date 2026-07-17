"""Replay regression: 从历史 trace 证据重放当前 runtime 并做长期回归。"""

from .driver import ReplayDriver, ReplayModelClient, ReplayResult
from .extractor import (
    REPLAY_CASE_SCHEMA_VERSION,
    extract_case,
    load_case,
    load_cases,
    validate_case,
    write_case,
)
from .freeze import freeze_baseline_cases
from .scorecard import (
    REPLAY_REGRESSION_SCHEMA_VERSION,
    evaluate_gate,
    run_replay_regression,
    summarize_trend,
)
from .tape import ReplayTape
from .verifier import verify_case

__all__ = [
    "ReplayTape",
    "REPLAY_CASE_SCHEMA_VERSION",
    "extract_case",
    "validate_case",
    "write_case",
    "load_case",
    "load_cases",
    "freeze_baseline_cases",
    "ReplayDriver",
    "ReplayModelClient",
    "ReplayResult",
    "verify_case",
    "run_replay_regression",
    "summarize_trend",
    "evaluate_gate",
    "REPLAY_REGRESSION_SCHEMA_VERSION",
]
