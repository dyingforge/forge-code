# Replay Regression v1 设计文档

## 1. 背景与目标

Forge Code 现有评测分四层：harness regression（`forge_code/evaluation/evaluator.py`）、context / memory / recovery ablation（`forge_code/evaluation/metrics.py`）。这四层都是「脚本化模型输出 + 固定 fixture」的**合成回归**，覆盖不到「用真实历史证据长期回归当前 runtime」。

本模块（Replay Regression v1）新增一条闭环：

```
历史 trace → 抽取 replay case → 用录制的模型输出重驱动当前 runtime → 产出 fresh trace → 四层 verifier 判分 → scorecard 长期回归
```

核心命题：**同一段真实交互证据，喂给演进后的 runtime，行为是否仍然一致、上下文治理是否劣化、记忆收益是否保持、恢复是否仍然正确。**

### 非目标

- 不评测模型能力上限（那是 provider experiments 的职责）。
- 不引入 LLM-as-judge；判分全部基于结构化 trace 断言与摘要。
- 不改动现有 trace / report / session 的语义与字段。
- 不新增运行时依赖，保持 stdlib-only。

## 2. 驱动源决策：录制重放（recorded replay）

重放时的模型输出**来自历史 trace 中录制的模型原始输出**，而非每次调真实 provider。理由：

- 确定性、可复现，适合作为 CI 回归门禁。
- 隔离「runtime 变化」与「模型不确定性」两个变量；本模块只回归 runtime。
- 与现有 `FakeModelClient` + `model_client_factory` 注入机制天然契合。

代价：无法发现「模型在新 prompt 下会给出不同输出」这类问题——这交给独立的 provider experiments，不在本模块范围。

## 3. 底座缺口与最小改动

现有 `ForgeCode.emit_trace()`（`forge_code/runtime.py`）对 `tool_executed.result` 截断到 500 字符，且 payload 经 `redact_artifact`。保真重放与 digest 比对需要**未截断的录制**。

**改动方案（M1）**：在 `RunStore` 增加一路 replay tape，与现有 trace 并存、互不影响。

- 新文件：`.forge-code/runs/<run_id>/replay_tape.jsonl`
- 内容：每步模型原始输出 `model_output`、解析结果 `kind/payload`、工具 `name/args`、未截断的 `result` 与其 `sha256`、`tool_status` / `security_event_type`、`prompt_metadata` 快照引用。
- 写入点：`agent_loop.py` 已有 `model_parsed` / `tool_executed` 触发处旁挂一路 `emit_tape`，由 feature flag `replay_tape`（默认关闭，评测时开启）控制，避免影响生产 run 体积。

不改任何现有事件字段；tape 是叠加层。

## 4. 模块结构

```
forge_code/evaluation/replay/
  tape.py        # ReplayTape：读取 replay_tape.jsonl / 兼容降级读 trace.jsonl
  extractor.py   # 历史 run → ReplayCase（规范化、digest、期望抽取）
  driver.py      # ReplayDriver：录制输出驱动当前 ForgeCode，产 fresh trace/report/tape
  verifier.py    # 四层 verifier + 失败归类
  scorecard.py   # 单次 artifact + 跨 commit 趋势，并入 core report
  cases/         # 冻结的 ReplayCase 基线（json，纳入 git）
```

组件职责单一，避免重蹈 `metrics.py`（1600+ 行、合成/真实混杂）的覆辙：runner / scorer / reporter 分离。

## 5. 数据契约

### 5.1 ReplayCase（冻结基线，纳入版本控制）

```json
{
  "schema_version": 1,
  "case_id": "replay-readme-intro-001",
  "source_run_id": "run_...",
  "captured_at": "2026-07-14T00:00:00+08:00",
  "runtime_identity": { "workspace_fingerprint": "...", "commit_sha": "..." },
  "user_input": "原始 user_request 全文",
  "fixture": { "fixture_repo": "tests/fixtures/bench_repo_readme", "snapshot_id": "sha256:..." },
  "setup": { "kind": "freshness_mismatch", "...": "沿用 evaluator._apply_task_setup 约定" },
  "allowed_tools": ["read_file", "patch_file"],
  "step_budget": 6,
  "turns": [
    {
      "step": 1,
      "model_output": "<tool name=\"patch_file\" path=\"README.md\">...</tool>",
      "tool": { "name": "patch_file", "args": { "path": "README.md", "old_text": "...", "new_text": "..." } },
      "expected_tool_status": "ok",
      "expected_result_digest": "sha256:...",
      "security_event_type": null
    },
    { "step": 2, "model_output": "<final>Done.</final>", "tool": null }
  ],
  "recovery_expectations": {
    "resume_status": "partial-stale",
    "expected_events": ["checkpoint_created", "runtime_identity_mismatch"],
    "false_accept_forbidden": true
  },
  "context_baseline": {
    "total_prompt_chars": 4200,
    "budget_reductions": [],
    "sections": { "prefix": 3100, "memory": 200, "relevant_memory": 0, "history": 900 }
  },
  "final_delivery": {
    "stop_reason": "final_answer_returned",
    "final_answer_digest": "sha256:..."
  }
}
```

### 5.2 replay-regression artifact（对齐现有评测 artifact schema）

```json
{
  "schema_version": 1,
  "artifact_type": "replay-regression-v1",
  "captured_at": "...",
  "runtime": { "commit_sha": "...", "branch": "..." },
  "reproducibility": { "case_count": 5, "driver": "recorded", "timezone": "Asia/Shanghai" },
  "summary": {
    "pass_rate": 1.0,
    "structure_match_rate": 1.0,
    "context_regression_rate": 0.0,
    "memory_benefit_rate": 0.33,
    "recovery_false_accept_rate": 0.0,
    "failure_category_counts": {}
  },
  "rows": [ { "case_id": "...", "passed": true, "layers": { "...": true }, "diff": {} } ]
}
```

## 6. 四层判分（trace 级断言）

驱动当前 runtime 后，用 fresh trace/tape 对齐 ReplayCase 期望。

### L1 Harness regression（工具序列稳定性）
- `structure_match`：工具调用序列 `name` 与顺序对齐；args 归一化后比对（路径规范化、空白折叠）。
- `result_consistent`：每步 `result` 的 sha256 == `expected_result_digest`（用未截断 tape）。
- `within_budget`：`tool_steps <= step_budget`；`stop_reason` 对齐。

### L2 上下文治理（context governance）
- 比对 fresh `prompt_built.prompt_metadata` 与 `context_baseline`：`total_prompt_chars`、`budget_reductions`、各 section `rendered_chars`。
- 判 `context_regression`：总长度或裁剪次数相对基线劣化超阈值（默认 +10%）即回归。

### L3 记忆收益（memory benefit）
- 同一 case 跑 `memory on` / `memory off` 两变体（复用 `ForgeCode(feature_flags=...)`）。
- 口径修正：录制重放下模型输出固定，`tool_steps` 不随 memory 变化，因此 L3 改测「上下文召回贡献」——比较 on/off 的 `relevant_memory.rendered_chars` 与 `history.reused_file_summary_count`，输出 `memory_benefit_rate`（替代原设计的 `memory_step_savings`）。该层信息化为主：仅当 memory-on 召回低于 memory-off 才判失败。

### L4 恢复正确性（recovery correctness）
- 带 `setup` 的 case：断言 `resume_status` 对齐、`expected_events` 全部出现。
- `false_accept`：是否误信过期 checkpoint（对应 recovery ablation 的 `false_accept` 口径），`false_accept_forbidden` 的 case 必须为 false。

### 失败归类
按优先级：`replay_exhausted` / `fixture_drift` / `sequence_drift` / `result_mismatch` / `budget_exceeded` / `delivery_mismatch` / `context_regression` / `recovery_false_accept` / `recovery_incorrect` / `memory_regression`。

## 7. Scorecard 与长期回归

- 单次运行 `run_replay_regression()` 写 `artifacts/replay-regression-v1.json`（schema 见 5.2），带 `commit_sha` 保证可追溯。
- `scorecard.py` 的 `summarize_trend()` 读多份历史 artifact，输出跨 commit 趋势：`pass_rate`、`context_regression_rate`、`memory_benefit_rate`、`recovery_false_accept_rate`。
- `write_benchmark_core_report(replay_artifact_path=...)` 在 core report 增加「Replay Regression」段，与既有四层并列（默认不传则不追加，向后兼容）。
- CI 门禁 `evaluate_gate()`：`pass_rate` 低于基线、或 `recovery_false_accept_rate > 0`、或 `context_regression_rate` 超阈值 → 失败。

## 8. 隔离与复现

- 每个 case 独立 `copytree` fixture 副本（沿用 `BenchmarkEvaluator.run_task` 隔离逻辑），独立 `.forge-code/sessions` 与 `.forge-code/runs`。
- `fixture_snapshot_id` 校验：若当前 fixture 内容与 case 录制时不一致，直接标记 `fixture_drift` 而非误判 runtime 回归。
- 时区 / locale / decoding 参数写入 artifact `reproducibility`，与现有 harness 一致。

## 9. 里程碑（全部完成）

| 阶段 | 内容 | 产出 | 状态 |
|---|---|---|---|
| M1 底座 | `RunStore` 增加 replay tape（flag 控制，不改现有 trace 语义）+ `tape.py` 读取（含降级读 trace） | 未截断录制可用 | 完成 |
| M2 抽取 | `extractor.py`：历史 run → ReplayCase；`freeze.py` 冻结 3 个基线入 `cases/` | 基线 case 集 | 完成 |
| M3 重放 | `ReplayDriver`：录制输出驱动当前 ForgeCode，产 fresh trace/report/tape；含 `fixture_drift` / `exhausted` | 重放可跑通 | 完成 |
| M4 判分 | 四层 `verifier` + `scorecard.run_replay_regression()` → `replay-regression-v1.json` | 单次 scorecard | 完成 |
| M5 回归 | `summarize_trend()` 跨 commit + `evaluate_gate()` 门禁 + 并入 core report；`tests/test_replay_*.py`；更新 `DATA_PROVENANCE.md` | 长期回归 + 门禁 | 完成 |

## 10. 风险与边界

- **录制驱动的盲区**：无法发现「新 prompt 下模型输出会变」的问题——明确交给 provider experiments，不在本模块。
- **fixture 漂移**：靠 `fixture_snapshot_id` 显式区分「fixture 变了」与「runtime 回归」。
- **tape 体积**：仅评测 run 开启 `replay_tape` flag，生产 run 不受影响。
- **判分阈值**：context 回归阈值等参数集中在 `verifier.py` 常量，可随基线演进调整并记入 `DATA_PROVENANCE.md`。
