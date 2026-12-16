"""In-process interactive POSIX shell harness backed directly by `Runtime`."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import json
import re
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

import httpx
from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, ValidationError

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.dialects.chat import message_to_wire, strip_thinking_from_wire
from verifiers.v1.errors import InterceptionError, SandboxError
from verifiers.v1.harness import Harness, HarnessSession
from verifiers.v1.harnesses.utils.compaction import is_context_overflow
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.runtimes.base import RuntimeProcess
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import Messages
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.text import strip_ansi

logger = get_logger(__name__)

SHELL_SYSTEM_PROMPT = (
    "You are a software engineer with shell access to the runtime environment. "
    "Use the provided shell and file tools to inspect the system, make changes, "
    "and verify your work."
)

_IDLE_SETTLE_SECONDS = 0.5
_IDLE_MAX_WAIT_SECONDS = 5.0
_EOF_IDLE_GRACE_SECONDS = 0.5
_EOF_MAX_GRACE_SECONDS = 2.0
_CLOSE_KILL_TIMEOUT_SECONDS = 5.0
_MAX_HEAD_CHARS = 4 * 1024 * 1024
_MAX_TAIL_CHARS = 4 * 1024 * 1024

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")
_SHELL_WRAPPER_INTERACTIVE = (
    'if command -v bash >/dev/null 2>&1; then exec bash -c "$1"; else exec sh -c "$1"; fi'
)
_SHELL_WRAPPER_BLOCK = f"exec </dev/null; {_SHELL_WRAPPER_INTERACTIVE}"

_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]


def _tool(
    name: str,
    description: str,
    props: dict[str, tuple[str | list[str], str]],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": {
                "properties": {
                    k: {"type": t, "description": d} for k, (t, d) in props.items()
                },
                "required": list(props),
                "type": "object",
                "additionalProperties": False,
            },
        },
    }


def build_shell_tools(
    command_timeout: float = 20.0,
    max_wait_seconds: float = 10.0,
) -> list[dict[str, Any]]:
    """OpenAI strict function-tool schemas for the 6 interactive shell tools."""
    return [
        _tool(
            "shell_exec",
            (
                "Execute a shell command in the runtime environment.\n"
                f"block=True (default): waits up to {command_timeout:g}s; on timeout the "
                "process keeps running as a non-blocking session.\n"
                "block=False: starts in the background and returns initial output."
            ),
            {
                "id": ("string", "A unique identifier for the session."),
                "command": ("string", "The shell command to execute."),
                "block": (["boolean", "null"], "Whether to wait for completion. Defaults to True."),
            },
        ),
        _tool(
            "shell_view",
            (
                "Retrieve new output from a non-blocking session since the last call. "
                "Appends ``[completed]`` once the process has terminated."
            ),
            {
                "id": (
                    "string",
                    "The session ID created with shell_exec(block=False) or a timed-out exec.",
                )
            },
        ),
        _tool(
            "shell_wait",
            "Wait for a non-blocking session to produce output or terminate (wall-clock time).",
            {
                "id": ("string", "The session ID created with shell_exec(block=False)."),
                "wait_seconds": (
                    ["number", "null"],
                    f"Maximum seconds to wait (capped at {max_wait_seconds:.1f}). Defaults to 5.0.",
                ),
            },
        ),
        _tool(
            "shell_write_to_process",
            "Send text plus a trailing ``\\n`` to a running session's stdin and return new output.",
            {
                "id": ("string", "The session ID created with shell_exec(block=False)."),
                "command": ("string", "The text to write to the process's stdin."),
            },
        ),
        _tool(
            "shell_kill_process",
            "Terminate a running non-blocking session and clean up its state.",
            {"id": ("string", "The session ID to terminate.")},
        ),
        _tool(
            "shell_write_content_to_file",
            "Write content to a file inside the runtime environment, creating parent directories.",
            {
                "content": ("string", "The content to write."),
                "file_path": ("string", "Destination path inside the runtime."),
            },
        ),
    ]


class _ToolArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _ShellExecArgs(_ToolArgs):
    id: _NonEmptyStr
    command: str
    block: bool | None = None


class _SessionIdArgs(_ToolArgs):
    id: _NonEmptyStr


class _ShellWaitArgs(_ToolArgs):
    id: _NonEmptyStr
    wait_seconds: FiniteFloat | None = None


class _ShellWriteProcessArgs(_ToolArgs):
    id: _NonEmptyStr
    command: str


class _ShellWriteFileArgs(_ToolArgs):
    content: str
    file_path: _NonEmptyStr


_TOOL_ARG_MODELS: dict[str, type[_ToolArgs]] = {
    "shell_exec": _ShellExecArgs,
    "shell_view": _SessionIdArgs,
    "shell_wait": _ShellWaitArgs,
    "shell_write_to_process": _ShellWriteProcessArgs,
    "shell_kill_process": _SessionIdArgs,
    "shell_write_content_to_file": _ShellWriteFileArgs,
}


class _ShellSession:
    """Tracked `RuntimeProcess` with bounded head+tail merged stdout/stderr draining."""

    def __init__(self, proc: RuntimeProcess, *, accepts_stdin: bool = True) -> None:
        self._proc = proc
        self.accepts_stdin = accepts_stdin
        self._head: list[str] = []
        self._head_chars = 0
        self._tail: deque[str] = deque()
        self._tail_chars = 0
        self._dropped_middle = False
        self._output_event = asyncio.Event()
        self._done_event = asyncio.Event()
        self._last_output_at = asyncio.get_running_loop().time()
        self._error: SandboxError | None = None
        self._closing = False
        self._stdout_task = asyncio.create_task(self._read_stream(proc.stdout))
        self._stderr_task = asyncio.create_task(self._read_stream(proc.stderr))
        self._watch_task = asyncio.create_task(self._watch())

    @property
    def is_done(self) -> bool:
        return self._done_event.is_set()

    def _raise_if_error(self) -> None:
        if self._error is not None:
            raise self._error

    def _record_error(self, exc: Exception) -> None:
        if self._closing or self._error is not None:
            return
        self._error = (
            exc if isinstance(exc, SandboxError) else SandboxError(f"shell process failed: {exc}")
        )
        self._output_event.set()

    def _append(self, text: str) -> None:
        if not text:
            return
        if self._head_chars < _MAX_HEAD_CHARS:
            take = _MAX_HEAD_CHARS - self._head_chars
            self._head.append(text[:take])
            self._head_chars += min(len(text), take)
            text = text[take:]
        if text:
            if len(text) >= _MAX_TAIL_CHARS:
                if self._tail_chars > 0 or len(text) > _MAX_TAIL_CHARS:
                    self._dropped_middle = True
                self._tail.clear()
                self._tail.append(text[-_MAX_TAIL_CHARS:])
                self._tail_chars = _MAX_TAIL_CHARS
            else:
                self._tail.append(text)
                self._tail_chars += len(text)
                while self._tail_chars > _MAX_TAIL_CHARS:
                    self._dropped_middle = True
                    excess = self._tail_chars - _MAX_TAIL_CHARS
                    if len(self._tail[0]) > excess:
                        self._tail[0] = self._tail[0][excess:]
                        self._tail_chars = _MAX_TAIL_CHARS
                    else:
                        self._tail_chars -= len(self._tail.popleft())
        self._last_output_at = asyncio.get_running_loop().time()
        self._output_event.set()

    async def _read_stream(self, stream: AsyncIterator[bytes]) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            async for chunk in stream:
                self._append(decoder.decode(chunk))
            self._append(decoder.decode(b"", final=True))
        except Exception as exc:
            self._record_error(exc)

    async def _watch(self) -> None:
        try:
            await self._proc.wait()
            loop = asyncio.get_running_loop()
            exit_at = loop.time()
            hard_deadline = exit_at + _EOF_MAX_GRACE_SECONDS
            while pending := {t for t in (self._stdout_task, self._stderr_task) if not t.done()}:
                now = loop.time()
                last_activity = max(self._last_output_at, exit_at)
                timeout = min(
                    hard_deadline - now, _EOF_IDLE_GRACE_SECONDS - (now - last_activity)
                )
                if timeout <= 0:
                    break
                await asyncio.wait(pending, timeout=timeout)
            for task in (self._stdout_task, self._stderr_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(self._stdout_task, self._stderr_task, return_exceptions=True)
        except Exception as exc:
            self._record_error(exc)
        finally:
            self._done_event.set()
            self._output_event.set()

    def drain(self) -> tuple[str, str, bool]:
        self._raise_if_error()
        if not self._head and not self._tail:
            return "", "", False
        capped = self._dropped_middle
        if capped:
            head_text = "".join(self._head)
            tail_text = "".join(self._tail)
        else:
            head_text = "".join(self._head) + "".join(self._tail)
            tail_text = ""
        self._head.clear()
        self._head_chars = 0
        self._tail.clear()
        self._tail_chars = 0
        self._dropped_middle = False
        return head_text, tail_text, capped

    async def write(self, data: bytes) -> None:
        self._raise_if_error()
        await self._proc.write(data)
        self._last_output_at = asyncio.get_running_loop().time()

    async def poll(self) -> int | None:
        try:
            return await self._proc.poll()
        except Exception:
            return None

    async def wait_done(self, timeout: float) -> None:
        self._raise_if_error()
        await asyncio.wait_for(self._done_event.wait(), timeout=timeout)
        self._raise_if_error()

    async def wait_until_idle(
        self,
        *,
        idle_duration: float = _IDLE_SETTLE_SECONDS,
        max_wait: float = _IDLE_MAX_WAIT_SECONDS,
    ) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max_wait
        while not self.is_done:
            self._raise_if_error()
            now = loop.time()
            wait_for = min(deadline - now, idle_duration - (now - self._last_output_at))
            if wait_for <= 0:
                break
            self._output_event.clear()
            if self.is_done:
                break
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._output_event.wait(), timeout=wait_for)
        self._raise_if_error()

    async def close(self) -> None:
        self._closing = True
        if not self._done_event.is_set():
            try:
                async with asyncio.timeout(_CLOSE_KILL_TIMEOUT_SECONDS):
                    await self._proc.kill()
            except Exception as exc:
                logger.debug("Failed to kill shell process: %s", exc)
            await asyncio.wait({self._watch_task}, timeout=0.5)
        for task in (self._watch_task, self._stdout_task, self._stderr_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(
            self._watch_task, self._stdout_task, self._stderr_task, return_exceptions=True
        )


class _ShellExecutor:
    """Stateful per-rollout dispatcher for the 6 interactive POSIX shell tools."""

    def __init__(self, runtime: Runtime, config: ShellHarnessConfig, env: dict[str, str]) -> None:
        self._runtime = runtime
        self._config = config
        self._env = env
        self._disabled = frozenset(config.disabled_tools or ())
        self._sessions: dict[str, _ShellSession] = {}

    async def close_all(self) -> None:
        sessions = list(self._sessions.values())
        self._sessions.clear()
        if sessions:
            await asyncio.gather(*(s.close() for s in sessions), return_exceptions=True)

    async def _format_output(
        self,
        head_raw: str,
        tail_raw: str,
        session_id: str,
        *,
        memory_capped: bool = False,
    ) -> str:
        limit = self._config.max_output_chars
        head = limit // 2
        tail = limit - head
        if memory_capped:
            window = max(limit * 8, 65_536)
            clean_head = strip_ansi(head_raw[:window])[:head]
            clean_tail = strip_ansi(tail_raw[-window:])[-tail:]
            banner = "\n... [Output truncated; output exceeded in-memory buffer cap.] ...\n"
            return clean_head + banner + clean_tail
        cleaned = strip_ansi(head_raw)
        if len(cleaned) <= limit:
            return cleaned
        safe_id = _SAFE_ID_RE.sub("_", session_id).strip("_") or "session"
        filename = f"full_output_{safe_id}_{int(time.time())}_{uuid.uuid4().hex[:8]}.txt"
        path = self._runtime.temp_path(filename, env=self._env)
        try:
            await self._runtime.write(path, cleaned.encode("utf-8"))
            banner = f"\n... [Output truncated. Full output saved at: {path}] ...\n"
        except (SandboxError, OSError) as exc:
            logger.warning("Failed to save full shell output to %s: %s", path, exc)
            banner = "\n... [Output truncated.] ...\n"
        return cleaned[:head] + banner + cleaned[-tail:]

    async def shell_exec(self, id: str, command: str, block: bool | None = True) -> str:
        if (existing := self._sessions.pop(id, None)) is not None:
            await existing.close()
        is_blocking = True if block is None else block
        wrapper = _SHELL_WRAPPER_BLOCK if is_blocking else _SHELL_WRAPPER_INTERACTIVE
        session = _ShellSession(
            await self._runtime.exec(["sh", "-c", wrapper, "_", command], self._env),
            accepts_stdin=not is_blocking,
        )
        self._sessions[id] = session
        if is_blocking:
            try:
                await session.wait_done(timeout=self._config.command_timeout)
            except TimeoutError:
                head_raw, tail_raw, capped = session.drain()
                partial = await self._format_output(
                    head_raw, tail_raw, id, memory_capped=capped
                )
                msg = (
                    f"Command did not complete within {self._config.command_timeout:g} "
                    f"seconds. Session '{id}' is still running.\n\n"
                    "You can use:\n"
                    f"  - shell_view('{id}') - get current output\n"
                    f"  - shell_wait('{id}', wait_seconds={self._config.max_wait_seconds:g}) "
                    "- wait for completion\n"
                    f"  - shell_kill_process('{id}') - terminate"
                )
                return f"{msg}\n\n[Partial output so far]:\n{partial}" if partial else msg
            head_raw, tail_raw, capped = session.drain()
            self._sessions.pop(id, None)
            await session.close()
            return await self._format_output(head_raw, tail_raw, id, memory_capped=capped)

        await session.wait_until_idle()
        head_raw, tail_raw, capped = session.drain()
        output = await self._format_output(head_raw, tail_raw, id, memory_capped=capped)
        return f"Session '{id}' started.\n\n[Initial Output]:\n{output}"

    async def shell_view(self, id: str) -> str:
        session = self._sessions.get(id)
        if session is None:
            return f"Error: No session '{id}'."
        done = session.is_done
        head_raw, tail_raw, capped = session.drain()
        output = await self._format_output(head_raw, tail_raw, id, memory_capped=capped)
        if done:
            self._sessions.pop(id, None)
            await session.close()
            return f"{output}\n[completed]"
        return output

    async def shell_wait(self, id: str, wait_seconds: float | None = 5.0) -> str:
        session = self._sessions.get(id)
        if session is None:
            return f"Error: No session '{id}'."
        if session.is_done:
            return "Session is no longer running. Use shell_view to get final output."
        seconds = max(0.0, min(5.0 if wait_seconds is None else float(wait_seconds), self._config.max_wait_seconds))
        with contextlib.suppress(TimeoutError):
            await session.wait_done(timeout=seconds)
        head_raw, tail_raw, capped = session.drain()
        return await self._format_output(head_raw, tail_raw, id, memory_capped=capped)

    async def shell_write_to_process(self, id: str, command: str) -> str:
        session = self._sessions.get(id)
        if session is None or session.is_done:
            return f"Error: No active session '{id}'."
        if not session.accepts_stdin:
            return (
                f"Error: Session '{id}' does not accept stdin "
                "(started in blocking mode)."
            )
        session.drain()
        try:
            await session.write(f"{command}\n".encode("utf-8"))
        except Exception as exc:
            if session.is_done or await session.poll() is not None:
                return f"Error: No active session '{id}'."
            if isinstance(exc, SandboxError):
                raise
            raise SandboxError(f"shell_write_to_process '{id}' failed: {exc}") from exc
        await session.wait_until_idle()
        head_raw, tail_raw, capped = session.drain()
        return await self._format_output(head_raw, tail_raw, id, memory_capped=capped)

    async def shell_kill_process(self, id: str) -> str:
        session = self._sessions.get(id)
        if session is None or session.is_done:
            if session is not None:
                self._sessions.pop(id, None)
                await session.close()
            return f"Error: No active session '{id}'."
        self._sessions.pop(id, None)
        await session.close()
        return f"Session '{id}' terminated."

    async def shell_write_content_to_file(self, content: str, file_path: str) -> str:
        try:
            await self._runtime.write(file_path, content.encode("utf-8"))
        except (SandboxError, OSError) as exc:
            return f"Error writing to '{file_path}': {exc}"
        return f"Content written to '{file_path}'."

    async def dispatch(self, name: str, raw_arguments: str | None) -> str:
        if name in self._disabled:
            return f"Error: tool '{name}' is disabled."
        model = _TOOL_ARG_MODELS.get(name)
        if model is None:
            return f"Error: unknown tool '{name}'."
        try:
            raw = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as exc:
            return f"Error: invalid JSON in tool arguments ({exc}); resend the call with valid JSON."
        if not isinstance(raw, dict):
            return f"Error: tool arguments must be a JSON object, got {type(raw).__name__}."
        try:
            parsed = model.model_validate(raw)
        except ValidationError as exc:
            err = exc.errors()[0]
            loc = ".".join(str(part) for part in err["loc"])
            return f"Error: invalid arguments for '{name}' ({loc}: {err['msg']})."
        return await getattr(self, name)(**parsed.model_dump())


class ShellHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    command_timeout: FiniteFloat = Field(20.0, gt=0)
    """Seconds a blocking `shell_exec` waits before converting to a background session."""
    max_wait_seconds: FiniteFloat = Field(10.0, gt=0)
    """Upper bound in seconds for a single `shell_wait` call."""
    max_output_chars: int = Field(8000, gt=0)
    """Maximum characters returned per tool output before head+tail truncation."""
    max_parallel_tool_calls: int = Field(0, ge=0)
    """Maximum tool calls executed per assistant turn (`0` = unlimited)."""
    strip_prior_thinking: bool = False
    """Strip reasoning fields and inline `<think>` blocks from prior assistant turns in history."""


class _ShellHarnessSession(HarnessSession):
    """Rollout-scoped session keeping background shell processes alive across turns and
    shared-box grading until `close()` terminates them."""

    harness: ShellHarness

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._executor = _ShellExecutor(
            self.runtime, self.harness.config, self.harness.config.resolved_env
        )

    async def _run(self, messages: Messages | None) -> ProgramResult:
        data = self.data
        if messages is not None:
            branch = self.trace.branches[-1].messages if self.trace.branches else []
            conversation = [
                *(m for m in branch if m.role != "system" or self.data.system_prompt is None),
                *messages,
            ]
            data = self.data.model_copy(update={"prompt": conversation})
        return await self.harness._run_loop(
            self.ctx, self.trace, self.endpoint, self.secret, data, self._executor
        )

    async def close(self) -> None:
        await super().close()
        await run_shielded(self._executor.close_all())


class ShellHarness(Harness[ShellHarnessConfig]):
    """In-process agent loop exposing 6 interactive POSIX shell tools over `Runtime`."""

    IN_PROCESS = True
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_RESUME = True
    SUPPORTS_TOOL_INTERCEPTION = False
    NEEDS_CONTAINER = False

    async def session(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        tool_interception_url: str | None = None,
    ) -> HarnessSession:
        return _ShellHarnessSession(
            self, ctx, trace, runtime, endpoint, secret, mcp_urls, data, tool_interception_url
        )

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
    ) -> ProgramResult:
        del mcp_urls
        executor = _ShellExecutor(runtime, self.config, self.config.resolved_env)
        try:
            return await self._run_loop(ctx, trace, endpoint, secret, data, executor)
        finally:
            await run_shielded(executor.close_all())

    async def _run_loop(
        self,
        ctx: ModelContext,
        trace: Trace,
        endpoint: str,
        secret: str,
        data: TaskData,
        executor: _ShellExecutor,
    ) -> ProgramResult:
        system_prompt, prompt = self.resolve_prompt(data)
        has_system = (
            prompt is not None
            and not isinstance(prompt, str)
            and any(m.role == "system" for m in prompt)
        )
        if system_prompt is None and not has_system:
            system_prompt = SHELL_SYSTEM_PROMPT

        messages: list[dict[str, Any]] = (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        )
        if isinstance(prompt, str):
            if prompt:
                messages.append({"role": "user", "content": prompt})
        elif prompt:
            history = (message_to_wire(m) for m in prompt)
            messages.extend(
                strip_thinking_from_wire(m) if self.config.strip_prior_thinking else m
                for m in history
            )

        disabled = frozenset(self.config.disabled_tools or ())
        tools = [
            t
            for t in build_shell_tools(self.config.command_timeout, self.config.max_wait_seconds)
            if t["function"]["name"] not in disabled
        ]
        cap = self.config.max_parallel_tool_calls

        async with (
            httpx.AsyncClient(timeout=httpx.Timeout(None, connect=30.0), trust_env=False) as http_client,
            AsyncOpenAI(
                base_url=endpoint, api_key=secret, http_client=http_client, max_retries=0
            ) as client,
        ):
            while trace.stop_condition is None:
                req: dict[str, Any] = {"model": ctx.model, "messages": messages}
                if tools:
                    req["tools"] = tools
                try:
                    completion = await client.chat.completions.create(**req)
                except APIStatusError as error:
                    if trace.stop_condition is not None:
                        break
                    if is_context_overflow(error):
                        trace.stop("prompt_too_long")
                        break
                    raise
                except (APIConnectionError, httpx.TransportError) as error:
                    raise InterceptionError(
                        f"shell harness model connection failed: {error}"
                    ) from error

                message = completion.choices[0].message
                wire_msg = message.model_dump(exclude_none=True)
                if self.config.strip_prior_thinking:
                    wire_msg = strip_thinking_from_wire(wire_msg)
                messages.append(wire_msg)
                if not message.tool_calls:
                    break
                for idx, call in enumerate(message.tool_calls):
                    name = call.function.name
                    content = (
                        "Rejected: parallel tool-call cap exceeded; retry next turn."
                        if cap > 0 and idx >= cap
                        else await executor.dispatch(name, call.function.arguments)
                    )
                    messages.append(
                        {"role": "tool", "tool_call_id": call.id, "name": name, "content": content}
                    )
        return ProgramResult(exit_code=0, stdout="", stderr="")
