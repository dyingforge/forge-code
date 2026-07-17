# Forge Code Review Pack

## Project pitch

Forge Code is a lightweight local coding agent harness for repository-grounded engineering tasks. It wraps a model with workspace context, explicit tools, state tracking, memory, run artifacts, and benchmark evidence.

## Architecture map

- `forge_code.cli` wires configuration, provider clients, workspace context, and the runtime.
- `forge_code.runtime.ForgeCode` coordinates the agent control surface.
- `forge_code.context_manager` builds bounded model context from prefix, memory, history, and the current request.
- `forge_code.tools` defines the explicit tool allowlist used by the runtime.
- `forge_code.run_store` writes per-run artifacts for review and replay.

## Benchmark evidence

Benchmark runs should preserve reproducibility metadata, task rows, summary counts, and failure categories so reviewers can distinguish runtime regressions from task or provider failures.

## Sample run artifact list

- `.forge-code/runs/<run_id>/task_state.json`
- `.forge-code/runs/<run_id>/trace.jsonl`
- `.forge-code/runs/<run_id>/report.json`
