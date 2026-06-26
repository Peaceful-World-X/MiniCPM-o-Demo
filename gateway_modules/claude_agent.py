"""Claude Agent SDK bridge for MiniCPM realtime sessions."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, Optional
from zoneinfo import ZoneInfo

from config import ClaudeAgentConfig
from gateway_modules.agent_context import AgentContextStore, build_context_prompt, estimate_tokens
from gateway_modules.agent_result import clean_agent_result

logger = logging.getLogger(__name__)

EmitFn = Callable[[Dict[str, Any]], Awaitable[None]]


@dataclass
class ClaudeTaskContext:
    session_id: str
    response_id: Optional[str]
    source_mode: Optional[str]
    request_type: str


class ClaudeAgentBridge:
    """Run Claude Agent SDK tasks and emit websocket-friendly events."""

    def __init__(self, config: ClaudeAgentConfig, *, project_dir: str) -> None:
        self.config = config
        self.project_dir = project_dir
        self._install_file_logger()

    def _install_file_logger(self) -> None:
        log_path = os.path.join(self.project_dir, "tmp", "claude_agent.log")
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

    def should_trigger(self, context: ClaudeTaskContext) -> bool:
        reason = self.skip_reason(context)
        if reason:
            logger.info(
                "Claude trigger skipped: session=%s response=%s mode=%s reason=%s",
                context.session_id,
                context.response_id,
                context.source_mode,
                reason,
            )
            return False
        return True

    def log_minicpm_output(self, answer: str, context: ClaudeTaskContext, *, reason: str) -> None:
        logger.info(
            "MiniCPM output ready for Claude: session=%s response=%s mode=%s reason=%s chars=%s\n%s",
            context.session_id,
            context.response_id,
            context.source_mode,
            reason,
            len(answer),
            answer,
        )

    def skip_reason(self, context: ClaudeTaskContext) -> Optional[str]:
        if not self.enabled:
            return "disabled"
        mode = context.source_mode or ""
        if mode not in set(self.config.trigger_modes):
            return f"mode_not_enabled:{mode}"
        return None

    def workspace_for(self, context: ClaudeTaskContext) -> str:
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

    def build_prompt(self, answer: str, context: ClaudeTaskContext, *, workspace_dir: str) -> str:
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

    def _auth_type(self) -> Optional[str]:
        if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            return "auth_token"
        if os.environ.get("ANTHROPIC_API_KEY"):
            return "api_key"
        return None

    async def run(self, answer: str, context: ClaudeTaskContext, emit: EmitFn) -> None:
        if not answer.strip():
            return

        task_id = f"claude_{uuid.uuid4().hex[:12]}"
        workspace_dir = self.workspace_for(context)
        prompt = self.build_prompt(answer, context, workspace_dir=workspace_dir)
        logger.info(
            "Claude task started: task=%s session=%s response=%s mode=%s workspace=%s",
            task_id,
            context.session_id,
            context.response_id,
            context.source_mode,
            workspace_dir,
        )
        logger.info("Claude prompt begin: task=%s\n%s\nClaude prompt end: task=%s", task_id, prompt, task_id)
        await emit({
            "type": "claude.started",
            "task_id": task_id,
            "session_id": context.session_id,
            "response_id": context.response_id,
            "workspace_dir": workspace_dir,
        })

        auth_type = self._auth_type()
        base_url = os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
        if auth_type is None:
            logger.error(
                "Claude task error: task=%s neither ANTHROPIC_AUTH_TOKEN nor ANTHROPIC_API_KEY is set",
                task_id,
            )
            await emit({
                "type": "claude.error",
                "task_id": task_id,
                "message": "Set ANTHROPIC_AUTH_TOKEN or ANTHROPIC_API_KEY.",
            })
            return
        logger.info(
            "Claude authentication configured: task=%s auth_type=%s base_url=%s",
            task_id,
            auth_type,
            base_url,
        )

        try:
            from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query
            from claude_agent_sdk.types import StreamEvent
        except Exception as exc:
            logger.exception("Claude Agent SDK import failed")
            await emit({
                "type": "claude.error",
                "task_id": task_id,
                "message": (
                    "Claude Agent SDK is not available. Install claude-agent-sdk "
                    "and set ANTHROPIC_AUTH_TOKEN or ANTHROPIC_API_KEY."
                ),
            })
            logger.warning("Claude Agent SDK import failed: %s", exc)
            return

        options_kwargs: Dict[str, Any] = {
            "allowed_tools": list(self.config.allowed_tools),
            "cwd": workspace_dir,
            "setting_sources": list(self.config.setting_sources),
            "include_partial_messages": self.config.include_partial_messages,
        }
        if self.config.permission_mode:
            options_kwargs["permission_mode"] = self.config.permission_mode

        try:
            options = ClaudeAgentOptions(**options_kwargs)
            tool_name: Optional[str] = None
            async for message in query(prompt=prompt, options=options):
                if isinstance(message, StreamEvent):
                    event = message.event or {}
                    event_type = event.get("type")
                    if event_type == "content_block_start":
                        block = event.get("content_block") or {}
                        if block.get("type") == "tool_use":
                            tool_name = block.get("name") or "tool"
                            await emit({
                                "type": "claude.tool_start",
                                "task_id": task_id,
                                "tool": tool_name,
                            })
                            logger.info("Claude tool start: task=%s tool=%s", task_id, tool_name)
                    elif event_type == "content_block_delta":
                        delta = event.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            text = delta.get("text") or ""
                            if text:
                                logger.info("Claude delta: task=%s text=%r", task_id, text)
                                await emit({
                                    "type": "claude.delta",
                                    "task_id": task_id,
                                    "text": text,
                                })
                        elif delta.get("type") == "input_json_delta" and tool_name:
                            logger.info(
                                "Claude tool delta: task=%s tool=%s text=%r",
                                task_id,
                                tool_name,
                                delta.get("partial_json") or "",
                            )
                            await emit({
                                "type": "claude.tool_delta",
                                "task_id": task_id,
                                "tool": tool_name,
                                "text": delta.get("partial_json") or "",
                            })
                    elif event_type == "content_block_stop" and tool_name:
                        logger.info("Claude tool stop: task=%s tool=%s", task_id, tool_name)
                        await emit({
                            "type": "claude.tool_stop",
                            "task_id": task_id,
                            "tool": tool_name,
                        })
                        tool_name = None
                    continue

                if isinstance(message, ResultMessage):
                    result_text = clean_agent_result(str(getattr(message, "result", None) or ""))
                    if self.config.context_memory_enabled:
                        store = AgentContextStore(workspace_dir)
                        store.append_turn(
                            minicpm_answer=answer,
                            agent_result=result_text,
                            task_id=task_id,
                        )
                        store.ensure_budget(
                            max(1024, self.config.context_window_tokens - self.config.context_reserve_tokens),
                            summary_max_chars=self.config.context_summary_max_chars,
                        )
                    logger.info(
                        "Claude result: task=%s subtype=%s result=%r",
                        task_id,
                        getattr(message, "subtype", None),
                        result_text,
                    )
                    await emit({
                        "type": "claude.result",
                        "task_id": task_id,
                        "result": result_text,
                        "subtype": getattr(message, "subtype", None),
                    })

            logger.info("Claude task done: task=%s", task_id)
            await emit({"type": "claude.done", "task_id": task_id})
        except asyncio.CancelledError:
            logger.info("Claude task cancelled: task=%s", task_id)
            raise
        except Exception as exc:
            logger.exception("Claude Agent task failed")
            await emit({
                "type": "claude.error",
                "task_id": task_id,
                "message": str(exc),
            })
