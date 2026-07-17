"""Agent control loop extracted from the runtime facade."""

import json
import time

from .checkpoint import CHECKPOINT_NONE_STATUS, CHECKPOINT_PARTIAL_STALE_STATUS, CHECKPOINT_WORKSPACE_MISMATCH_STATUS
from .contracts.model import FinalAction, ModelRequest, RetryAction, ToolCallAction
from .task_state import TaskState
from .validation.output_parser import parse_model_text
from .workspace import clip, now


class AgentLoop:
    def __init__(self, agent):
        self.agent = agent

    def run(self, user_message):
        agent = self.agent
        run_started_at = time.monotonic()
        agent.memory.set_task_summary(user_message)
        agent.record({"role": "user", "content": user_message, "created_at": now()})

        task_state = TaskState.create(run_id=agent.new_run_id(), task_id=agent.new_task_id(), user_request=user_message)
        task_state.resume_status = agent.resume_state.get("status", CHECKPOINT_NONE_STATUS)
        agent.current_task_state = task_state
        agent.current_run_dir = agent.run_store.start_run(task_state)
        agent.emit_trace(
            task_state,
            "run_started",
            {
                "task_id": task_state.task_id,
                "user_request": clip(user_message, 300),
            },
        )
        agent.emit_tape(
            task_state,
            "run_started",
            {
                "task_id": task_state.task_id,
                "user_input": user_message,
                "allowed_tools": list(agent.allowed_tools) if agent.allowed_tools is not None else None,
                "max_steps": agent.max_steps,
                "resume_status": task_state.resume_status,
                "runtime_identity": agent.current_runtime_identity(),
            },
        )

        tool_steps = 0
        attempts = 0
        max_attempts = max(agent.max_steps * 3, agent.max_steps + 4)
        pending_function_outputs = []
        previous_response_id = None

        while tool_steps < agent.max_steps and attempts < max_attempts:
            attempts += 1
            task_state.record_attempt()
            agent.run_store.write_task_state(task_state)
            prompt_started_at = time.monotonic()
            prompt, prompt_metadata = agent._build_prompt_and_metadata(user_message)
            agent.emit_trace(
                task_state,
                "prompt_built",
                {
                    "prompt_metadata": prompt_metadata,
                    "duration_ms": int((time.monotonic() - prompt_started_at) * 1000),
                },
            )
            if prompt_metadata.get("resume_status") == CHECKPOINT_PARTIAL_STALE_STATUS:
                checkpoint = agent.create_checkpoint(task_state, user_message, trigger="freshness_mismatch")
                agent.run_store.write_task_state(task_state)
                agent.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "freshness_mismatch",
                    },
                )
            elif prompt_metadata.get("resume_status") == CHECKPOINT_WORKSPACE_MISMATCH_STATUS:
                agent.emit_trace(
                    task_state,
                    "runtime_identity_mismatch",
                    {
                        "fields": list(prompt_metadata.get("runtime_identity_mismatch_fields", [])),
                    },
                )
                checkpoint = agent.create_checkpoint(task_state, user_message, trigger="workspace_mismatch")
                agent.run_store.write_task_state(task_state)
                agent.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "workspace_mismatch",
                    },
                )
            if prompt_metadata.get("budget_reductions"):
                checkpoint = agent.create_checkpoint(task_state, user_message, trigger="context_reduction")
                agent.run_store.write_task_state(task_state)
                agent.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "context_reduction",
                    },
                )
            agent.emit_trace(
                task_state,
                "model_requested",
                {
                    "attempts": task_state.attempts,
                    "tool_steps": task_state.tool_steps,
                    "prompt_cache_key": prompt_metadata.get("prompt_cache_key"),
                },
            )
            prompt_cache_key = None
            prompt_cache_retention = None
            if getattr(agent.model_client, "supports_prompt_cache", False):
                prompt_cache_key = prompt_metadata.get("prompt_cache_key")
                prompt_cache_retention = "in_memory"
            model_started_at = time.monotonic()
            native_tools = bool(getattr(agent.model_client, "supports_native_tools", False))
            tools_payload = []
            if native_tools:
                tools_payload = [
                    tool["contract"].openai_tool()
                    for tool in agent.tools.values()
                    if tool.get("contract") is not None
                ]
            request = ModelRequest(
                prompt=prompt,
                max_output_tokens=agent.max_new_tokens,
                tools=tools_payload,
                tool_choice="auto",
                prompt_cache_key=prompt_cache_key,
                prompt_cache_retention=prompt_cache_retention,
                previous_response_id=previous_response_id if native_tools else None,
                input_items=list(pending_function_outputs) if native_tools else [],
            )
            if native_tools and hasattr(agent.model_client, "respond"):
                model_response = agent.model_client.respond(request)
            else:
                raw = agent.model_client.complete(
                    prompt,
                    agent.max_new_tokens,
                    prompt_cache_key=prompt_cache_key,
                    prompt_cache_retention=prompt_cache_retention,
                    tools=tools_payload,
                    previous_response_id=request.previous_response_id,
                    input_items=request.input_items,
                )
                from .contracts.model import ModelResponse as MR
                if isinstance(raw, MR):
                    model_response = raw
                else:
                    model_response = MR(actions=[parse_model_text(raw)], raw_text=str(raw))
            pending_function_outputs = []
            completion_metadata = dict(getattr(agent.model_client, "last_completion_metadata", {}) or {})
            if not completion_metadata and getattr(model_response, "metadata", None):
                completion_metadata = dict(model_response.metadata)
            if completion_metadata:
                prompt_metadata.update(completion_metadata)
            agent.last_completion_metadata = completion_metadata
            agent.last_prompt_metadata = prompt_metadata
            actions = list(model_response.actions)
            tool_actions = [item for item in actions if isinstance(item, ToolCallAction)]
            invalid_tool_action = next((item for item in tool_actions if item.argument_error), None)
            action = model_response.primary
            raw = model_response.raw_text or ""
            if invalid_tool_action is not None:
                kind = "retry"
                payload = f"Runtime notice: {invalid_tool_action.argument_error}."
            elif tool_actions:
                kind = "tool"
                payload = {
                    "name": tool_actions[0].name,
                    "args": tool_actions[0].arguments,
                    "call_id": tool_actions[0].call_id,
                }
            elif isinstance(action, FinalAction):
                kind = "final"
                payload = action.text
            else:
                kind = "retry"
                payload = action.notice if isinstance(action, RetryAction) else str(action)
            agent.emit_trace(
                task_state,
                "model_parsed",
                {
                    "kind": kind,
                    "completion_metadata": completion_metadata,
                    "duration_ms": int((time.monotonic() - model_started_at) * 1000),
                    "call_id": getattr(action, "call_id", ""),
                    "raw_arguments": getattr(action, "raw_arguments", ""),
                    "call_ids": [item.call_id for item in tool_actions],
                },
            )
            agent.emit_tape(
                task_state,
                "model_output",
                {
                    "attempt": task_state.attempts,
                    "raw": ((raw or json.dumps(payload, ensure_ascii=True)) if kind == "tool" else (raw or str(payload))),
                    "parsed_kind": kind,
                    "prompt_cache_key": prompt_metadata.get("prompt_cache_key"),
                },
            )

            if kind == "tool":
                function_outputs = []
                for tool_action in tool_actions:
                    tool_steps += 1
                    name = tool_action.name
                    args = tool_action.arguments
                    call_id = tool_action.call_id
                    task_state.record_tool(name)
                    tool_started_at = time.monotonic()
                    tool_result = agent.execute_tool(name, args)
                    result = tool_result.content
                    normalized_args = dict(getattr(tool_result, "arguments", None) or args)
                    tool_metadata = dict(tool_result.metadata or {})
                    agent.record(
                        {
                            "role": "tool",
                            "name": name,
                            "args": normalized_args,
                            "content": result,
                            "created_at": now(),
                            "call_id": call_id,
                            "corrections": list(tool_metadata.get("corrections") or []),
                        }
                    )
                    agent.emit_trace(
                        task_state,
                        "tool_executed",
                        {
                            "name": name,
                            "args": normalized_args,
                            "call_id": call_id,
                            "result": clip(result, 500),
                            "duration_ms": int((time.monotonic() - tool_started_at) * 1000),
                            **tool_metadata,
                        },
                    )
                    agent.emit_tape(
                        task_state,
                        "tool_executed",
                        {
                            "attempt": task_state.attempts,
                            "tool_step": tool_steps,
                            "name": name,
                            "args": normalized_args,
                            "result": result,
                            "result_digest": agent.content_digest(result),
                            "tool_status": tool_metadata.get("tool_status"),
                            "security_event_type": tool_metadata.get("security_event_type"),
                        },
                    )
                    if native_tools:
                        function_outputs.append(
                            {
                                "type": "function_call_output",
                                "call_id": call_id,
                                "output": result,
                            }
                        )
                agent.run_store.write_task_state(task_state)
                if native_tools:
                    previous_response_id = model_response.response_id or None
                    pending_function_outputs = function_outputs
                    if previous_response_id is None:
                        pending_function_outputs = list(model_response.output_items) + function_outputs
                else:
                    previous_response_id = None
                checkpoint = agent.create_checkpoint(task_state, user_message, trigger="tool_executed")
                agent.run_store.write_task_state(task_state)
                agent.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "tool_executed",
                    },
                )
                continue

            if kind == "retry":
                previous_response_id = None
                agent.record({"role": "assistant", "content": payload, "created_at": now()})
                agent.run_store.write_task_state(task_state)
                continue

            previous_response_id = None
            final = (payload or raw).strip()
            agent.record({"role": "assistant", "content": final, "created_at": now()})
            task_state.finish_success(final)
            agent.promote_durable_memory(user_message, final)
            checkpoint = agent.create_checkpoint(task_state, user_message, trigger="run_finished")
            agent.run_store.write_task_state(task_state)
            agent.emit_trace(
                task_state,
                "checkpoint_created",
                {
                    "checkpoint_id": checkpoint["checkpoint_id"],
                    "trigger": "run_finished",
                },
            )
            agent.emit_trace(
                task_state,
                "run_finished",
                {
                    "status": task_state.status,
                    "stop_reason": task_state.stop_reason,
                    "final_answer": final,
                    "run_duration_ms": int((time.monotonic() - run_started_at) * 1000),
                },
            )
            agent.emit_tape(
                task_state,
                "run_finished",
                {
                    "status": task_state.status,
                    "stop_reason": task_state.stop_reason,
                    "final_answer": final,
                    "final_answer_digest": agent.content_digest(final),
                },
            )
            agent.run_store.write_report(task_state, agent.redact_artifact(agent.build_report(task_state)))
            return final

        if attempts >= max_attempts and tool_steps < agent.max_steps:
            final = "Stopped after too many malformed model responses without a valid tool call or final answer."
            task_state.stop_retry_limit(final)
        else:
            final = "Stopped after reaching the step limit without a final answer."
            task_state.stop_step_limit(final)
        agent.record({"role": "assistant", "content": final, "created_at": now()})
        agent.promote_durable_memory(user_message, final)
        agent.run_store.write_task_state(task_state)
        checkpoint = agent.create_checkpoint(task_state, user_message, trigger=task_state.stop_reason or "run_stopped")
        agent.emit_trace(
            task_state,
            "checkpoint_created",
            {
                "checkpoint_id": checkpoint["checkpoint_id"],
                "trigger": task_state.stop_reason or "run_stopped",
            },
        )
        agent.emit_trace(
            task_state,
            "run_finished",
            {
                "status": task_state.status,
                "stop_reason": task_state.stop_reason,
                "final_answer": final,
                "run_duration_ms": int((time.monotonic() - run_started_at) * 1000),
            },
        )
        agent.emit_tape(
            task_state,
            "run_finished",
            {
                "status": task_state.status,
                "stop_reason": task_state.stop_reason,
                "final_answer": final,
                "final_answer_digest": agent.content_digest(final),
            },
        )
        agent.run_store.write_report(task_state, agent.redact_artifact(agent.build_report(task_state)))
        return final
