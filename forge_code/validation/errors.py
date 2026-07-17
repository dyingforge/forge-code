from __future__ import annotations

from typing import Any

from pydantic import Field

from ..contracts.base import StrictModel


class ValidationIssue(StrictModel):
    loc: list[str | int] = Field(default_factory=list)
    msg: str
    type: str = "value_error"
    input: Any = None


class ValidationFailure(StrictModel):
    code: str = "invalid_arguments"
    message: str
    issues: list[ValidationIssue] = Field(default_factory=list)
    corrections: list[dict[str, Any]] = Field(default_factory=list)

    def raise_error(self) -> None:
        raise ToolValidationError(self)


class ToolValidationError(ValueError):
    def __init__(self, failure: ValidationFailure):
        self.failure = failure
        super().__init__(failure.message)


class PathEscapeError(ValueError):
    pass
