import pytest

from forge_code.contracts.tools import ReadFileArgs, tool_contracts, openai_tools_payload
from forge_code.validation import coerce_arguments, validate_tool_call
from forge_code.validation.policy import is_lossless_coercion
from forge_code.tool_context import ToolContext


def test_tool_contracts_expose_openai_strict_schema():
    contracts = tool_contracts()
    payload = openai_tools_payload(["read_file"])
    assert payload[0]["type"] == "function"
    assert payload[0]["name"] == "read_file"
    assert payload[0]["strict"] is True
    assert payload[0]["parameters"]["additionalProperties"] is False
    assert "path" in payload[0]["parameters"]["properties"]
    assert set(payload[0]["parameters"]["required"]) == set(
        payload[0]["parameters"]["properties"]
    )
    assert all(
        "default" not in field
        for field in payload[0]["parameters"]["properties"].values()
    )
    assert contracts["read_file"].args_model is ReadFileArgs


def test_validate_tool_call_coerces_int_strings():
    validated = validate_tool_call("read_file", {"path": "README.md", "start": "1", "end": "20"})
    assert validated.args.start == 1
    assert validated.args.end == 20
    assert any(item["reason"] == "int_string" for item in validated.corrections)


def test_validate_tool_call_rejects_bool_as_int():
    with pytest.raises(ValueError):
        validate_tool_call("read_file", {"path": "README.md", "start": True, "end": 20})


def test_validate_tool_call_rejects_unknown_fields():
    with pytest.raises(ValueError):
        validate_tool_call("list_files", {"path": ".", "extra": 1})


def test_validate_tool_call_rejects_inverted_line_range():
    with pytest.raises(ValueError):
        validate_tool_call(
            "read_file",
            {"path": "README.md", "start": 20, "end": 10},
        )


def test_validated_tool_call_round_trips_with_concrete_args_type():
    validated = validate_tool_call(
        "read_file",
        {"path": "README.md", "start": 1, "end": 20},
    )
    restored = type(validated).model_validate(validated.model_dump())
    assert isinstance(restored.args, ReadFileArgs)


def test_is_lossless_coercion_policy():
    assert is_lossless_coercion("integer", "12", 12) is True
    assert is_lossless_coercion("integer", True, 1) is False
    assert is_lossless_coercion("integer", "12.5", 12) is False


def test_domain_validation_blocks_path_escape(tmp_path):
    context = ToolContext(
        root=tmp_path,
        path_resolver=lambda raw_path: (_ for _ in ()).throw(ValueError(f"path escapes workspace: {raw_path}")),
        shell_env_provider=lambda: {},
        depth=0,
        max_depth=1,
        spawn_delegate=lambda args: "unused",
    )
    with pytest.raises(ValueError, match="path escapes workspace"):
        validate_tool_call("read_file", {"path": "../secret", "start": 1, "end": 1}, context=context)


def test_coerce_arguments_fills_defaults():
    schema = tool_contracts()["list_files"].json_schema()
    coerced, corrections = coerce_arguments(schema, {})
    assert coerced["path"] == "."
    assert corrections
