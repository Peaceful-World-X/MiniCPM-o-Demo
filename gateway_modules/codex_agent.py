"""Codex SDK bridge for MiniCPM realtime sessions."""

from __future__ import annotations

import logging
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, Optional
from zoneinfo import ZoneInfo

from config import CodexAgentConfig
from gateway_modules.agent_context import AgentContextStore, build_context_prompt, estimate_tokens
from gateway_modules.agent_result import clean_agent_result

logger = logging.getLogger(__name__)

EmitFn = Callable[[Dict[str, Any]], Awaitable[None]]


@dataclass
class CodexTaskContext:
    session_id: str
    response_id: Optional[str]
    source_mode: Optional[str]
    request_type: str


class CodexAgentBridge:
    """Run Codex SDK tasks and emit websocket-friendly events."""

    def __init__(self, config: CodexAgentConfig, *, project_dir: str) -> None:
        self.config = config
        self.project_dir = project_dir
        self._install_file_logger()

    def _install_file_logger(self) -> None:
        log_path = os.path.join(self.project_dir, "tmp", "codex_agent.log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        abs_log_path = os.path.abspath(log_path)
        for handler in logger.handlers:
            if isinstance(handler, logging.FileHandler) and handler.baseFilename == abs_log_path:
                return
        handler = logging.FileHandler(abs_log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def skip_reason(self, context: CodexTaskContext) -> Optional[str]:
        if not self.enabled:
            return "disabled"
        mode = context.source_mode or ""
        if mode not in set(self.config.trigger_modes):
            return f"mode_not_enabled:{mode}"
        return None

    def should_trigger(self, context: CodexTaskContext) -> bool:
        reason = self.skip_reason(context)
        if reason:
            logger.info(
                "Codex trigger skipped: session=%s response=%s mode=%s reason=%s",
                context.session_id,
                context.response_id,
                context.source_mode,
                reason,
            )
            return False
        return True

    def log_minicpm_output(self, answer: str, context: CodexTaskContext, *, reason: str) -> None:
        logger.info(
            "MiniCPM output ready for Codex: session=%s response=%s mode=%s reason=%s chars=%s\n%s",
            context.session_id,
            context.response_id,
            context.source_mode,
            reason,
            len(answer),
            answer,
        )

    def workspace_for(self, context: CodexTaskContext) -> str:
        if self.config.cwd:
            workspace = self.config.cwd
        else:
            root = self.config.workshop_dir
            if not os.path.isabs(root):
                root = os.path.join(self.project_dir, root)
            safe_session_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", context.session_id).strip("._")
            if not safe_session_id:
                safe_session_id = f"session_{uuid.uuid4().hex[:8]}"
            workspace = os.path.join(root, safe_session_id)
        os.makedirs(workspace, exist_ok=True)
        return workspace

    def build_prompt(self, answer: str, context: CodexTaskContext, *, workspace_dir: str) -> str:
        trimmed = answer.strip()
        if len(trimmed) > self.config.max_prompt_chars:
            trimmed = trimmed[: self.config.max_prompt_chars] + "\n...[truncated]"
        current_time = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z (%A)")
        beijing_time = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S %Z (%A)")
        prompt = self.config.prompt_template.format(
            minicpm_answer=trimmed,
            session_id=context.session_id,
            source_mode=context.source_mode or context.request_type,
            response_id=context.response_id or "",
            workspace_dir=workspace_dir,
            project_dir=self.project_dir,
        )
        prompt += (
            "\n\n当前服务器时间: "
            f"{current_time}\n"
            "默认地点: 北京。用户没有明确地点，或使用“本地、这里、附近、当前城市”等说法时，"
            "按北京处理；用户明确给出地点时，以用户地点为准。\n"
            "当前北京时间: "
            f"{beijing_time}\n"
            "如果用户问题只是查询今天日期、当前时间或当前星期，且没有明确时区或地点，请直接使用上面的当前北京时间回答，"
            "不要调用终端、命令、文件或网络工具。"
        )
        if self.config.context_memory_enabled:
            store = AgentContextStore(workspace_dir)
            token_budget = max(
                1024,
                self.config.context_window_tokens
                - self.config.context_reserve_tokens
                - estimate_tokens(prompt),
            )
            memory = store.ensure_budget(
                token_budget,
                summary_max_chars=self.config.context_summary_max_chars,
            )
            prompt += build_context_prompt(memory)
        return prompt

    def _sandbox_value(self, Sandbox: Any) -> Any:
        name = self.config.sandbox.replace("-", "_")
        return getattr(Sandbox, name)

    async def _run_streaming(self, thread: Any, prompt: str, task_id: str, emit: EmitFn) -> str:
        turn = await thread.turn(prompt)
        chunks: list[str] = []
        async for event in turn.stream():
            method = getattr(event, "method", "")
            payload = getattr(event, "payload", None)
            logger.info("Codex stream event: task=%s method=%s payload=%r", task_id, method, payload)
            if method == "item/agentMessage/delta":
                delta = getattr(payload, "delta", "") or ""
                if delta:
                    chunks.append(str(delta))
                    await emit({"type": "codex.delta", "task_id": task_id, "text": str(delta)})
            elif method == "item/completed":
                item = getattr(payload, "item", None)
                root = getattr(item, "root", None)
                root_type = getattr(root, "type", None)
                if root_type == "agentMessage":
                    text = getattr(root, "text", "") or ""
                    if text and not chunks:
                        chunks.append(str(text))
                elif root_type:
                    await emit({
                        "type": "codex.tool",
                        "task_id": task_id,
                        "tool": str(root_type),
                    })
            elif method == "turn/completed":
                turn_payload = getattr(payload, "turn", None)
                status = getattr(getattr(turn_payload, "status", None), "value", None)
                await emit({
                    "type": "codex.turn_completed",
                    "task_id": task_id,
                    "status": status,
                })
        return "".join(chunks).strip()

    async def run(self, answer: str, context: CodexTaskContext, emit: EmitFn) -> None:
        if not answer.strip():
            return

        task_id = f"codex_{uuid.uuid4().hex[:12]}"
        workspace_dir = self.workspace_for(context)
        prompt = self.build_prompt(answer, context, workspace_dir=workspace_dir)
        logger.info(
            "Codex task started: task=%s session=%s response=%s mode=%s workspace=%s",
            task_id,
            context.session_id,
            context.response_id,
            context.source_mode,
            workspace_dir,
        )
        logger.info("Codex prompt begin: task=%s\n%s\nCodex prompt end: task=%s", task_id, prompt, task_id)
        await emit({
            "type": "codex.started",
            "task_id": task_id,
            "session_id": context.session_id,
            "response_id": context.response_id,
            "workspace_dir": workspace_dir,
        })

        try:
            from openai_codex import AsyncCodex, CodexConfig, Sandbox
        except Exception as exc:
            logger.exception("Codex SDK import failed")
            await emit({
                "type": "codex.error",
                "task_id": task_id,
                "message": "Codex SDK is not available. Install openai-codex.",
            })
            logger.warning("Codex SDK import failed: %s", exc)
            return

        codex_kwargs: Dict[str, Any] = {}
        if self.config.codex_bin:
            codex_kwargs["config"] = CodexConfig(codex_bin=self.config.codex_bin)

        try:
            async with AsyncCodex(**codex_kwargs) as codex:
                thread = await codex.thread_start(
                    model=self.config.model,
                    sandbox=self._sandbox_value(Sandbox),
                )
                try:
                    final_response = await self._run_streaming(thread, prompt, task_id, emit)
                except AttributeError:
                    result = await thread.run(prompt)
                    final_response = str(getattr(result, "final_response", "") or result)
                final_response = clean_agent_result(final_response)
                if self.config.context_memory_enabled:
                    store = AgentContextStore(workspace_dir)
                    store.append_turn(
                        minicpm_answer=answer,
                        agent_result=final_response,
                        task_id=task_id,
                    )
                    store.ensure_budget(
                        max(1024, self.config.context_window_tokens - self.config.context_reserve_tokens),
                        summary_max_chars=self.config.context_summary_max_chars,
                    )
                logger.info("Codex result: task=%s result=%r", task_id, final_response)
                await emit({
                    "type": "codex.result",
                    "task_id": task_id,
                    "result": final_response,
                })
            logger.info("Codex task done: task=%s", task_id)
            await emit({"type": "codex.done", "task_id": task_id})
        except Exception as exc:
            logger.exception("Codex task failed")
            await emit({
                "type": "codex.error",
                "task_id": task_id,
                "message": str(exc),
            })
