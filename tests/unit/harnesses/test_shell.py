"""Unit tests for the IN_PROCESS interception seam and ShellHarness."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from openai import APIStatusError
from pydantic import ValidationError

from verifiers.v1.agent import Agent
from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
from verifiers.v1.clients.train import tool_to_wire
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.configs.env import SingleAgentEnvConfig
from verifiers.v1.configs.interception import (
    InterceptionServerConfig,
    StaticInterceptionPoolConfig,
)
from verifiers.v1.configs.runtime import PrimeConfig, SubprocessConfig
from verifiers.v1.configs.scoring import ScoringConfig
from verifiers.v1.dialects.chat import ChatDialect
from verifiers.v1.envs.single_agent import SingleAgentEnv
import httpx
from verifiers.v1.errors import InterceptionError, SandboxError, ToolsetError
from verifiers.v1.harness import Harness
from verifiers.v1.harnesses.shell import ShellHarness, ShellHarnessConfig
from verifiers.v1.harnesses.shell import harness as shell_mod
from verifiers.v1.harnesses.shell.harness import (
    SHELL_SYSTEM_PROMPT,
    _ShellExecutor,
    _ShellSession,
    build_shell_tools,
)
from verifiers.v1.interception import (
    Interception,
    InterceptionServer,
    Slot,
    serve_interception,
)
from verifiers.v1.interception.pool import ElasticInterceptionPool, StaticInterceptionPool
from verifiers.v1.mcp import SharedToolServer, serve_tools
from verifiers.v1.rollout import Rollout, RolloutTimeouts
from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend
from verifiers.v1.runtimes.base import (
    BaseRuntimeInfo,
    ProgramResult,
    RuntimeBackend,
    RuntimeProcess,
)
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.session import RolloutLimits, RolloutSession
from verifiers.v1.task import Task, TaskData
from verifiers.v1.trace import AgentInfo, Trace, TraceTask
from verifiers.v1.types import AssistantMessage, SystemMessage, UserMessage
from verifiers.v1.utils.decorators import reward
from verifiers.v1.utils.loaders import (
    builtin_harness_ids,
    harness_class,
    harness_config_type,
    load_harness,
)


def _make_trace(data: TaskData | None = None) -> Trace:
    return Trace(
        task=TraceTask(type="Task", data=data or TaskData(idx=0, prompt="hello")),
        agent=AgentInfo(config=AgentConfig()),
    )


@asynccontextmanager
async def _subprocess_runtime() -> AsyncIterator[Runtime]:
    backend = SubprocessBackend(SubprocessConfig())
    await backend.start()
    try:
        yield backend.bind()
    finally:
        await backend.teardown()


@asynccontextmanager
async def _fake_openai_server(handler) -> AsyncIterator[str]:
    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.5)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        await runner.cleanup()


def _completion_payload(
    *,
    content: str | None = None,
    tool_calls: list[dict] | None = None,
    finish_reason: str = "stop",
) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "test-model",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


# --- Registration, config, and schemas ---------------------------------------


def test_shell_harness_registration_and_config() -> None:
    assert "shell" in builtin_harness_ids()
    assert harness_class("shell") is ShellHarness
    assert harness_config_type("shell") is ShellHarnessConfig

    agent_cfg = AgentConfig.model_validate(
        {
            "harness": {
                "id": "shell",
                "command_timeout": 12.5,
                "max_wait_seconds": 8.0,
                "max_output_chars": 4000,
                "max_parallel_tool_calls": 3,
            }
        }
    )
    assert isinstance(agent_cfg.harness, ShellHarnessConfig)
    harness = load_harness(agent_cfg.harness)
    assert isinstance(harness, ShellHarness)
    assert harness.IN_PROCESS is True
    assert harness.APPENDS_SYSTEM_PROMPT is True
    assert harness.SUPPORTS_RESUME is True
    assert harness.SUPPORTS_TOOL_INTERCEPTION is False
    assert harness.NEEDS_CONTAINER is False
    assert type(harness).setup is Harness.setup

    for bad in (
        {"command_timeout": 0},
        {"command_timeout": math.inf},
        {"max_wait_seconds": -1},
        {"max_wait_seconds": math.nan},
        {"max_output_chars": 0},
        {"max_parallel_tool_calls": -1},
    ):
        with pytest.raises(ValidationError):
            ShellHarnessConfig(**bad)


def test_shell_tool_schemas_roundtrip_chat_dialect_and_train_client() -> None:
    tools = build_shell_tools()
    assert [t["function"]["name"] for t in tools] == [
        "shell_exec",
        "shell_view",
        "shell_wait",
        "shell_write_to_process",
        "shell_kill_process",
        "shell_write_content_to_file",
    ]
    for tool in tools:
        fn = tool["function"]
        assert fn["strict"] is True
        assert fn["parameters"]["type"] == "object"
        assert fn["parameters"]["additionalProperties"] is False

    assert tools[0]["function"]["parameters"]["properties"]["block"]["type"] == [
        "boolean",
        "null",
    ]
    assert tools[0]["function"]["parameters"]["required"] == ["id", "command", "block"]
    assert tools[2]["function"]["parameters"]["properties"]["wait_seconds"]["type"] == [
        "number",
        "null",
    ]
    assert tools[2]["function"]["parameters"]["required"] == ["id", "wait_seconds"]

    parsed = ChatDialect().parse_request(
        {"messages": [{"role": "user", "content": "hi"}], "tools": tools}
    )
    assert parsed.tools is not None
    assert [tool_to_wire(t) for t in parsed.tools] == tools


# --- IN_PROCESS interception seam --------------------------------------------


@pytest.mark.asyncio
async def test_interception_server_and_pools_expose_local_base_url() -> None:
    session = RolloutSession(
        route=ModelRoute(
            ctx=ModelContext(model="test-model", client=EvalClientConfig())
        ),
        trace=_make_trace(),
    )
    async with InterceptionServer() as server:
        server.base_url = "https://tunnel.example"
        server.host = "0.0.0.0"
        assert server.local_base_url == f"http://127.0.0.1:{server.port}"
        server.host = "10.0.0.9"
        assert server.local_base_url == f"http://10.0.0.9:{server.port}"
        server.host = "127.0.0.1"
        async with server.acquire(session) as slot:
            assert isinstance(slot, Slot)
            assert slot.base_url == "https://tunnel.example"
            assert slot.local_base_url == f"http://127.0.0.1:{server.port}"

    async with ElasticInterceptionPool() as pool:
        async with pool.acquire(session) as slot:
            assert slot.local_base_url.startswith("http://127.0.0.1:")
            assert slot.base_url == slot.local_base_url

    pool = StaticInterceptionPool(
        StaticInterceptionPoolConfig(servers=[InterceptionServerConfig()])
    )
    async with pool:
        async with pool.acquire(session) as slot:
            assert slot.local_base_url.startswith("http://127.0.0.1:")


@pytest.mark.asyncio
async def test_serve_interception_and_serve_tools_respect_in_process() -> None:
    session = RolloutSession(
        route=ModelRoute(
            ctx=ModelContext(model="test-model", client=EvalClientConfig())
        ),
        trace=_make_trace(),
    )
    seen_host_urls: list[str] = []
    remote_runtime = SimpleNamespace(
        is_local=False,
        host_url=lambda u: (seen_host_urls.append(u) or f"https://rewritten/{u}"),
    )
    async with serve_interception(
        None,
        remote_runtime,  # type: ignore[arg-type]
        session,
        [],
        {},
        harness_is_local=True,
    ) as slot:
        assert slot.base_url.startswith("http://127.0.0.1:")
        assert slot.local_base_url == slot.base_url

    shared = {
        "ext": SharedToolServer(
            url="http://127.0.0.1:9999/mcp", local=True, external=True
        )
    }
    async with serve_tools(
        [],
        remote_runtime,  # type: ignore[arg-type]
        shared=shared,
        in_process=True,
    ) as urls:
        assert urls == {"ext": "http://127.0.0.1:9999/mcp"}
    assert seen_host_urls == []


def test_env_runs_local_respects_in_process_harness(monkeypatch) -> None:
    class _DummyTaskset:
        config = SimpleNamespace(task=None)

        @classmethod
        def task_type(cls):
            return Task

    monkeypatch.setattr(
        "verifiers.v1.utils.loaders.load_taskset", lambda _cfg: _DummyTaskset()
    )

    shell_env = SingleAgentEnv(
        SingleAgentEnvConfig(
            taskset={"id": "harbor"},
            agent=AgentConfig(
                harness=ShellHarnessConfig(id="shell"),
                runtime=PrimeConfig(),
            ),
        )
    )
    assert shell_env._runs_local() is True
    assert shell_env._requires_tunnel({}) is False

    bash_env = SingleAgentEnv(
        SingleAgentEnvConfig(
            taskset={"id": "harbor"},
            agent=AgentConfig(
                harness={"id": "bash"},
                runtime=PrimeConfig(),
            ),
        )
    )
    assert bash_env._runs_local() is False
    assert bash_env._requires_tunnel({}) is True


@pytest.mark.asyncio
async def test_agent_in_process_skips_tunnel_and_reuses_server() -> None:
    agent = Agent(
        AgentConfig(
            model="test-model",
            harness=ShellHarnessConfig(id="shell"),
            runtime=PrimeConfig(),
        )
    )
    async with agent:
        assert agent._server is not None
        assert agent._server.tunnel is None
        task = Task(TaskData(idx=0, prompt="hi"))
        assert agent._interception_for(False, task, {}) is agent._server


@pytest.mark.asyncio
async def test_rollout_open_loopback_no_firewall_route_and_empty_local_url_fails() -> None:
    seen_routes: list[list[str] | None] = []
    seen_host_urls: list[str] = []
    seen_endpoints: list[str] = []

    class _RemoteFakeBackend(RuntimeBackend):
        is_local = False
        SUPPORTS_TASK_IMAGES = True

        def __init__(self) -> None:
            super().__init__("fake-remote")
            self.config = PrimeConfig()
            self.info = BaseRuntimeInfo(id="fake-1")

        async def start(self) -> None:
            return

        async def exec(
            self, runtime: Runtime, argv: list[str], env: dict[str, str]
        ) -> RuntimeProcess:
            raise AssertionError("not called")

        async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
            return

        def host_url(self, url: str) -> str:
            seen_host_urls.append(url)
            return f"https://rewritten.example/{url}"

        async def prepare_execution(self, routes: list[str] | None, network=None) -> None:
            seen_routes.append(routes)

        def cleanup(self) -> None:
            return

    class _FakeInterception(Interception):
        def __init__(self, local_base_url: str) -> None:
            super().__init__()
            self._local = local_base_url

        async def start(self) -> None:
            return

        @asynccontextmanager
        async def acquire(self, session: RolloutSession) -> AsyncIterator[Slot]:
            del session
            yield Slot(
                base_url="https://public-tunnel.example",
                model_secret="m-secret",
                state_secret="s-secret",
                local_base_url=self._local,
            )

    class _ProbeInProcessHarness(Harness[ShellHarnessConfig]):
        IN_PROCESS = True
        NEEDS_CONTAINER = False

        async def launch(
            self, ctx, trace, runtime, endpoint, secret, mcp_urls, data
        ) -> ProgramResult:
            del ctx, trace, runtime, secret, mcp_urls, data
            seen_endpoints.append(endpoint)
            return ProgramResult(exit_code=0, stdout="", stderr="")

    backend = _RemoteFakeBackend()
    task = Task(TaskData(idx=0, prompt="hi"))
    rollout = Rollout(
        agent_config=AgentConfig(model="test-model", runtime=PrimeConfig()),
        harness=_ProbeInProcessHarness(ShellHarnessConfig(id="shell")),
        route=ModelRoute(
            ctx=ModelContext(model="test-model", client=EvalClientConfig())
        ),
        runtime_config=PrimeConfig(),
        timeouts=RolloutTimeouts(),
        limits=RolloutLimits(),
        task=task,
        interception=_FakeInterception("http://127.0.0.1:41234"),
        runtime=backend.bind(),
    )
    assert await rollout.open() is True
    assert rollout._endpoint == "http://127.0.0.1:41234/v1"
    assert seen_host_urls == []
    assert seen_routes == [[]]
    await rollout.step()
    assert seen_endpoints == ["http://127.0.0.1:41234/v1"]
    await rollout.close()

    # Empty local_base_url fails fast with InterceptionError.
    bad_rollout = Rollout(
        agent_config=AgentConfig(model="test-model", runtime=PrimeConfig()),
        harness=_ProbeInProcessHarness(ShellHarnessConfig(id="shell")),
        route=ModelRoute(
            ctx=ModelContext(model="test-model", client=EvalClientConfig())
        ),
        runtime_config=PrimeConfig(),
        timeouts=RolloutTimeouts(),
        limits=RolloutLimits(),
        task=task,
        interception=_FakeInterception(""),
        runtime=backend.bind(),
    )
    assert await bad_rollout.open() is False
    bad_trace = await bad_rollout.close()
    assert bad_trace.ok is False
    assert bad_trace.last_error is not None
    assert bad_trace.last_error.type == "InterceptionError"


# --- Interactive shell tool semantics ----------------------------------------


@pytest.mark.asyncio
async def test_shell_exec_blocking_stdin_eof_and_sh_fallback(tmp_path: Path) -> None:
    async with _subprocess_runtime() as runtime:
        executor = _ShellExecutor(runtime, ShellHarnessConfig(id="shell", command_timeout=3.0), {})
        try:
            # ANSI stripped, stderr merged, no exit code appended, session cleaned up.
            out = await executor.shell_exec(
                "s1",
                "printf '\\033[32mok\\033[0m\\n'; echo err >&2; exit 7",
                block=None,
            )
            assert "ok" in out and "err" in out and "\x1b[" not in out and "7" not in out
            assert await executor.shell_view("s1") == "Error: No session 's1'."

            # Blocking `cat` reads /dev/null and exits immediately instead of hanging.
            t0 = time.monotonic()
            assert await executor.shell_exec("eof", "cat", block=True) == ""
            assert time.monotonic() - t0 < 1.0
        finally:
            await executor.close_all()

        # Fallback to POSIX `sh` when `bash` is absent from PATH.
        sh_only = tmp_path / "sh_only_bin"
        sh_only.mkdir()
        os.symlink("/bin/sh", sh_only / "sh")
        sh_exec = _ShellExecutor(
            runtime,
            ShellHarnessConfig(id="shell"),
            {"PATH": str(sh_only)},
        )
        try:
            assert (await sh_exec.shell_exec("sh1", "echo from-posix-sh", block=True)).strip() == "from-posix-sh"
        finally:
            await sh_exec.close_all()


@pytest.mark.asyncio
async def test_shell_exec_timeout_converts_to_session_and_drains_partial() -> None:
    cfg = ShellHarnessConfig(id="shell", command_timeout=0.35, max_wait_seconds=2.0)
    async with _subprocess_runtime() as runtime:
        executor = _ShellExecutor(runtime, cfg, {})
        try:
            out = await executor.shell_exec("slow", "echo part1; sleep 0.6; echo part2", block=True)
            assert "Command did not complete within 0.35 seconds" in out
            assert "Session 'slow' is still running." in out
            assert "[Partial output so far]:" in out
            assert "part1" in out and "part2" not in out

            waited = await executor.shell_wait("slow", wait_seconds=1.5)
            assert "part2" in waited and "part1" not in waited and "[completed]" not in waited
            assert (
                await executor.shell_wait("slow", wait_seconds=1.0)
                == "Session is no longer running. Use shell_view to get final output."
            )
            assert (await executor.shell_view("slow")).endswith("\n[completed]")
            assert await executor.shell_view("slow") == "Error: No session 'slow'."
        finally:
            await executor.close_all()


@pytest.mark.asyncio
async def test_nonblocking_interactive_write_kill_and_dead_session_cleanup() -> None:
    async with _subprocess_runtime() as runtime:
        executor = _ShellExecutor(runtime, ShellHarnessConfig(id="shell"), {})
        try:
            started = await executor.shell_exec(
                "repl",
                "echo READY; while IFS= read -r line; do echo GOT:$line; done",
                block=False,
            )
            assert started.startswith("Session 'repl' started.\n\n[Initial Output]:\n")
            assert "READY" in started

            reply = await executor.shell_write_to_process("repl", "alpha")
            assert "GOT:alpha" in reply and "READY" not in reply

            # Reusing ID kills old session cleanly.
            assert "Session 'repl' started." in await executor.shell_exec(
                "repl", "sleep 30", block=False
            )
            assert await executor.shell_kill_process("repl") == "Session 'repl' terminated."
            assert await executor.shell_kill_process("repl") == "Error: No active session 'repl'."

            # Dead session popped by shell_kill_process (no leak in _sessions).
            await executor.shell_exec("short", "echo hi", block=False)
            assert "short" in executor._sessions
            assert await executor.shell_kill_process("short") == "Error: No active session 'short'."
            assert "short" not in executor._sessions
        finally:
            await executor.close_all()


@pytest.mark.asyncio
async def test_shell_wait_caps_and_write_file_and_temp_path_truncation(tmp_path: Path) -> None:
    cfg = ShellHarnessConfig(id="shell", max_wait_seconds=0.25, max_output_chars=100)
    env = {"TMPDIR": str(tmp_path)}
    async with _subprocess_runtime() as runtime:
        executor = _ShellExecutor(runtime, cfg, env)
        try:
            await executor.shell_exec("sleeper", "sleep 10", block=False)
            t0 = time.monotonic()
            await executor.shell_wait("sleeper", wait_seconds=60.0)
            await executor.shell_wait("sleeper", wait_seconds=None)
            assert time.monotonic() - t0 < 1.2

            res = await executor.shell_write_content_to_file("hello utf8 ✓\n", "nested/dir/out.txt")
            assert res == "Content written to 'nested/dir/out.txt'."
            assert await runtime.read("nested/dir/out.txt") == "hello utf8 ✓\n".encode()
            assert (await executor.shell_write_content_to_file("x", "nested/dir")).startswith(
                "Error writing to 'nested/dir':"
            )

            out = await executor.shell_exec(
                "../weird id", "python3 -c \"print('A' * 80 + 'B' * 80)\"", block=True
            )
            match = re.search(r"saved at: ([^\]]+txt)", out)
            assert match is not None
            saved_path = Path(match.group(1))
            assert saved_path.parent == tmp_path
            assert ".." not in saved_path.name
            assert saved_path.read_text().strip() == "A" * 80 + "B" * 80
        finally:
            await executor.close_all()


@pytest.mark.asyncio
async def test_memory_cap_preserves_true_tail_without_false_saved_claim(
    monkeypatch,
) -> None:
    monkeypatch.setattr(shell_mod, "_MAX_HEAD_CHARS", 60)
    monkeypatch.setattr(shell_mod, "_MAX_TAIL_CHARS", 60)
    cfg = ShellHarnessConfig(id="shell", max_output_chars=80)
    async with _subprocess_runtime() as runtime:
        executor = _ShellExecutor(runtime, cfg, {})
        try:
            out = await executor.shell_exec(
                "huge",
                "python3 -c \"print('HEAD_' + 'x'*500 + '_TRUE_TAIL_END')\"",
                block=True,
            )
            assert "HEAD_" in out
            assert "_TRUE_TAIL_END" in out
            assert "exceeded in-memory buffer cap" in out
            assert "Full output saved at:" not in out
        finally:
            await executor.close_all()


@pytest.mark.asyncio
async def test_prime_style_non_sandbox_stream_exception_wrapped_loudly() -> None:
    class _BrokenStreamProc(RuntimeProcess):
        def __init__(self) -> None:
            self.stdout = self._boom()
            self.stderr = self._empty()

        async def _boom(self) -> AsyncIterator[bytes]:
            yield b"partial"
            raise RuntimeError("rpc stream reset")

        async def _empty(self) -> AsyncIterator[bytes]:
            if False:
                yield b""

        async def write(self, data: bytes) -> None:
            del data

        async def wait(self) -> int:
            await asyncio.sleep(0.05)
            return 1

        async def poll(self) -> int | None:
            return None

        async def terminate(self) -> None:
            return

        async def kill(self) -> None:
            return

    session = _ShellSession(_BrokenStreamProc())
    try:
        with pytest.raises(SandboxError, match="rpc stream reset"):
            await session.wait_done(timeout=2.0)
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_dispatch_strict_validation_and_disabled_tools() -> None:
    cfg = ShellHarnessConfig(id="shell", disabled_tools=["shell_kill_process"])
    async with _subprocess_runtime() as runtime:
        executor = _ShellExecutor(runtime, cfg, {})
        try:
            assert "invalid JSON" in await executor.dispatch("shell_exec", "{bad")
            assert "JSON object" in await executor.dispatch("shell_exec", "[1, 2]")
            assert "invalid arguments" in await executor.dispatch(
                "shell_exec", '{"id": "a", "command": "ls", "extra": 1}'
            )
            assert "invalid arguments" in await executor.dispatch(
                "shell_wait", '{"id": "a", "wait_seconds": true}'
            )
            # Integer wait_seconds accepted under Pydantic strict FiniteFloat.
            assert "No session" in await executor.dispatch(
                "shell_wait", '{"id": "missing", "wait_seconds": 5}'
            )
            assert "disabled" in await executor.dispatch(
                "shell_kill_process", '{"id": "a"}'
            )
            assert "unknown tool 'nope'" in await executor.dispatch("nope", "{}")
        finally:
            await executor.close_all()


# --- Full ShellHarness loop, session lifecycle, resume, & Rollout tests ------


@pytest.mark.asyncio
async def test_launch_multiturn_parallel_cap_disabled_tools_and_prompts() -> None:
    seen_requests: list[dict] = []

    async def handler(request: web.Request) -> web.Response:
        body = await request.json()
        seen_requests.append(body)
        if len(seen_requests) == 1:
            return web.json_response(
                _completion_payload(
                    content="running",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "shell_exec",
                                "arguments": json.dumps(
                                    {"id": "c1", "command": "echo first", "block": True}
                                ),
                            },
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "shell_exec",
                                "arguments": json.dumps(
                                    {"id": "c2", "command": "echo second", "block": True}
                                ),
                            },
                        },
                    ],
                    finish_reason="stop",
                )
            )
        return web.json_response(_completion_payload(content="done"))

    harness = ShellHarness(
        ShellHarnessConfig(
            id="shell",
            max_parallel_tool_calls=1,
            disabled_tools=["shell_kill_process"],
        )
    )
    data = TaskData(idx=0, prompt="do work", system_prompt="CUSTOM SYS")
    ctx = ModelContext(model="test-model", client=EvalClientConfig())

    async with _subprocess_runtime() as runtime, _fake_openai_server(handler) as url:
        result = await harness.launch(ctx, _make_trace(data), runtime, url, "secret", {}, data)

    assert result.exit_code == 0
    assert len(seen_requests) == 2
    sent_tool_names = [t["function"]["name"] for t in seen_requests[0]["tools"]]
    assert "shell_kill_process" not in sent_tool_names
    assert len(sent_tool_names) == 5
    assert seen_requests[0]["messages"][0] == {"role": "system", "content": "CUSTOM SYS"}
    turn2_tools = [m for m in seen_requests[1]["messages"] if m["role"] == "tool"]
    assert turn2_tools[0]["content"].strip() == "first"
    assert (
        turn2_tools[1]["content"]
        == "Rejected: parallel tool-call cap exceeded; retry next turn."
    )


@pytest.mark.asyncio
async def test_launch_default_prompt_resume_dedup_overflow_and_transport_error() -> None:
    seen_requests: list[dict] = []
    mode = {"kind": "ok"}

    async def handler(request: web.Request) -> web.Response:
        seen_requests.append(await request.json())
        if mode["kind"] == "overflow":
            return web.json_response(
                {"error": {"message": "Prompt exceeds maximum context length"}},
                status=400,
            )
        if mode["kind"] == "500":
            return web.json_response({"error": {"message": "boom"}}, status=500)
        return web.json_response(_completion_payload(content="ok"))

    harness = ShellHarness(ShellHarnessConfig(id="shell"))
    ctx = ModelContext(model="test-model", client=EvalClientConfig())

    async with _subprocess_runtime() as runtime, _fake_openai_server(handler) as url:
        d1 = TaskData(idx=0, prompt="hello")
        await harness.launch(ctx, _make_trace(d1), runtime, url, "s", {}, d1)
        assert seen_requests[0]["messages"][0] == {
            "role": "system",
            "content": SHELL_SYSTEM_PROMPT,
        }

        resumed = TaskData(
            idx=0,
            prompt=[
                SystemMessage(content=SHELL_SYSTEM_PROMPT),
                UserMessage(content="hello"),
                AssistantMessage(content="ok"),
                UserMessage(content="next"),
            ],
        )
        await harness.launch(ctx, _make_trace(resumed), runtime, url, "s", {}, resumed)
        assert len([m for m in seen_requests[1]["messages"] if m["role"] == "system"]) == 1

        mode["kind"] = "overflow"
        t_over = _make_trace(d1)
        assert (await harness.launch(ctx, t_over, runtime, url, "s", {}, d1)).exit_code == 0
        assert t_over.stop_condition == "prompt_too_long"
        assert t_over.is_truncated is True

        mode["kind"] = "500"
        with pytest.raises(APIStatusError):
            await harness.launch(ctx, _make_trace(d1), runtime, url, "s", {}, d1)

        # Unreachable loopback port raises InterceptionError.
        with pytest.raises(InterceptionError):
            await harness.launch(
                ctx, _make_trace(d1), runtime, "http://127.0.0.1:1/v1", "s", {}, d1
            )


@pytest.mark.asyncio
async def test_session_preserves_bg_process_for_resume_and_shared_grading(
    monkeypatch,
) -> None:
    """Background service survives across resume() turns AND through shared-box grading,
    then is terminated when Rollout.close() closes the harness session."""
    monkeypatch.setenv("TEST_SHELL_API_KEY", "test-key")
    pid_holder: dict[str, int] = {}
    alive_during_score = {"ok": False}
    call_idx = {"n": 0}

    async def upstream(request: web.Request) -> web.Response:
        body = await request.json()
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return web.json_response(
                _completion_payload(
                    tool_calls=[
                        {
                            "id": "start_svc",
                            "type": "function",
                            "function": {
                                "name": "shell_exec",
                                "arguments": json.dumps(
                                    {
                                        "id": "svc",
                                        "command": "echo $$ > svc.pid; while IFS= read -r l; do echo PONG:$l; done",
                                        "block": False,
                                    }
                                ),
                            },
                        }
                    ]
                )
            )
        if call_idx["n"] == 2:
            return web.json_response(_completion_payload(content="service started"))
        if call_idx["n"] == 3:
            # Second rollout.step() (resume): interact with the SAME live `svc` session!
            return web.json_response(
                _completion_payload(
                    tool_calls=[
                        {
                            "id": "ping_svc",
                            "type": "function",
                            "function": {
                                "name": "shell_write_to_process",
                                "arguments": json.dumps({"id": "svc", "command": "hello"}),
                            },
                        }
                    ]
                )
            )
        tool_msgs = [m for m in body["messages"] if m["role"] == "tool"]
        assert any("PONG:hello" in m["content"] for m in tool_msgs)
        return web.json_response(_completion_payload(content="verified live"))

    class _ServiceTask(Task):
        @reward(weight=1.0)
        async def check(self, runtime: Runtime) -> float:
            pid = int((await runtime.read("svc.pid")).decode().strip())
            pid_holder["pid"] = pid
            os.kill(pid, 0)
            alive_during_score["ok"] = True
            return 1.0

    async with _fake_openai_server(upstream) as upstream_url:
        client_cfg = EvalClientConfig(base_url=upstream_url, api_key_var="TEST_SHELL_API_KEY")
        rollout = Rollout(
            agent_config=AgentConfig(
                model="test-model",
                client=client_cfg,
                harness=ShellHarnessConfig(id="shell"),
                runtime=SubprocessConfig(),
            ),
            harness=ShellHarness(ShellHarnessConfig(id="shell")),
            route=ModelRoute(ctx=ModelContext(model="test-model", client=client_cfg)),
            runtime_config=SubprocessConfig(),
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
            task=_ServiceTask(TaskData(idx=0, prompt="Start service")),
        )
        assert await rollout.open() is True
        assert await rollout.step() is True
        assert await rollout.step([UserMessage(content="Ping the service")]) is True
        trace = await rollout.close()

    assert trace.ok is True
    assert trace.reward == pytest.approx(1.0)
    assert alive_during_score["ok"] is True
    # After close(), the background service must be dead.
    pid = pid_holder["pid"]
    for _ in range(20):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.05)
    else:
        pytest.fail(f"background service {pid} survived Rollout.close()")


@pytest.mark.asyncio
async def test_rollout_overflow_grades_by_default_and_skips_when_skip_on_truncated(
    monkeypatch,
) -> None:
    monkeypatch.setenv("TEST_SHELL_API_KEY", "test-key")

    def _make_upstream():
        turn = {"n": 0}

        async def upstream(request: web.Request) -> web.Response:
            del request
            turn["n"] += 1
            if turn["n"] == 1:
                return web.json_response(
                    _completion_payload(
                        tool_calls=[
                            {
                                "id": "call_bg",
                                "type": "function",
                                "function": {
                                    "name": "shell_exec",
                                    "arguments": json.dumps(
                                        {
                                            "id": "bg",
                                            "command": "echo $$ > bg.pid; exec sleep 60",
                                            "block": False,
                                        }
                                    ),
                                },
                            },
                            {
                                "id": "call_write",
                                "type": "function",
                                "function": {
                                    "name": "shell_write_content_to_file",
                                    "arguments": json.dumps(
                                        {"content": "42", "file_path": "answer.txt"}
                                    ),
                                },
                            }
                        ],
                        finish_reason="stop",
                    )
                )
            return web.json_response(
                {"error": {"message": "Prompt exceeds maximum context length"}},
                status=400,
            )

        return upstream

    bg_dead_before_grade = {"ok": False}

    class _AnswerTask(Task):
        @reward(weight=1.0)
        async def check(self, runtime: Runtime) -> float:
            pid = int((await runtime.read("bg.pid")).decode().strip())
            # Early stop (`prompt_too_long`) must close the harness session BEFORE grading.
            for _ in range(20):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    bg_dead_before_grade["ok"] = True
                    break
                await asyncio.sleep(0.05)
            return 1.0 if (await runtime.read("answer.txt")).decode() == "42" else 0.0

    # Default scoring: grades sandbox even after prompt_too_long.
    async with _fake_openai_server(_make_upstream()) as upstream_url:
        client_cfg = EvalClientConfig(base_url=upstream_url, api_key_var="TEST_SHELL_API_KEY")
        rollout = Rollout(
            agent_config=AgentConfig(
                model="test-model",
                client=client_cfg,
                harness=ShellHarnessConfig(id="shell"),
                runtime=SubprocessConfig(),
            ),
            harness=ShellHarness(ShellHarnessConfig(id="shell")),
            route=ModelRoute(ctx=ModelContext(model="test-model", client=client_cfg)),
            runtime_config=SubprocessConfig(),
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
            task=_AnswerTask(TaskData(idx=0, prompt="Write 42")),
        )
        assert await rollout.open() is True
        await rollout.step()
        trace = await rollout.close()

    assert trace.ok is True
    assert trace.stop_condition == "prompt_too_long"
    assert trace.is_truncated is True
    assert trace.reward == pytest.approx(1.0)
    assert bg_dead_before_grade["ok"] is True

    # With ScoringConfig(skip_on_truncated=True): skips scoring on prompt_too_long.
    async with _fake_openai_server(_make_upstream()) as upstream_url:
        client_cfg = EvalClientConfig(base_url=upstream_url, api_key_var="TEST_SHELL_API_KEY")
        rollout2 = Rollout(
            agent_config=AgentConfig(
                model="test-model",
                client=client_cfg,
                harness=ShellHarnessConfig(id="shell"),
                runtime=SubprocessConfig(),
            ),
            harness=ShellHarness(ShellHarnessConfig(id="shell")),
            route=ModelRoute(ctx=ModelContext(model="test-model", client=client_cfg)),
            runtime_config=SubprocessConfig(),
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
            task=_AnswerTask(
                TaskData(
                    idx=0,
                    prompt="Write 42",
                    scoring=ScoringConfig(skip_on_truncated=True),
                )
            ),
        )
        assert await rollout2.open() is True
        await rollout2.step()
        trace2 = await rollout2.close()

    assert trace2.ok is True
    assert trace2.stop_condition == "prompt_too_long"
    assert trace2.info.get("scoring_skipped") == "truncated"
    assert trace2.rewards == {}


@pytest.mark.asyncio
async def test_launch_kills_live_sessions_on_cancellation() -> None:
    started_turn2 = asyncio.Event()
    release_handler = asyncio.Event()
    pid_file_holder: dict[str, Path] = {}

    async def handler(request: web.Request) -> web.Response:
        body = await request.json()
        if not any(m["role"] == "tool" for m in body["messages"]):
            pid_file = pid_file_holder["path"]
            return web.json_response(
                _completion_payload(
                    tool_calls=[
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "shell_exec",
                                "arguments": json.dumps(
                                    {
                                        "id": "bg",
                                        "command": f"echo $$ > {pid_file}; exec sleep 60",
                                        "block": False,
                                    }
                                ),
                            },
                        }
                    ]
                )
            )
        started_turn2.set()
        await release_handler.wait()
        return web.json_response(_completion_payload(content="never"))

    harness = ShellHarness(ShellHarnessConfig(id="shell"))
    ctx = ModelContext(model="test-model", client=EvalClientConfig())
    data = TaskData(idx=0, prompt="start bg")

    async with _subprocess_runtime() as runtime, _fake_openai_server(handler) as url:
        pid_file = Path(runtime.info.id) / "bg.pid"
        pid_file_holder["path"] = pid_file
        task = asyncio.create_task(
            harness.launch(ctx, _make_trace(data), runtime, url, "s", {}, data)
        )
        await asyncio.wait_for(started_turn2.wait(), timeout=5.0)
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release_handler.set()

        for _ in range(20):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail(f"background process {pid} survived launch cancellation")


@pytest.mark.asyncio
async def test_write_to_timed_out_blocking_session_returns_clean_error() -> None:
    cfg = ShellHarnessConfig(id="shell", command_timeout=0.25)
    async with _subprocess_runtime() as runtime:
        executor = _ShellExecutor(runtime, cfg, {})
        try:
            out = await executor.shell_exec("blk", "sleep 10", block=True)
            assert "Session 'blk' is still running." in out
            res = await executor.shell_write_to_process("blk", "hello")
            assert res == "Error: Session 'blk' does not accept stdin (started in blocking mode)."
        finally:
            await executor.close_all()


@pytest.mark.asyncio
async def test_write_to_process_handles_prime_httpx_error_exited_and_live() -> None:
    class _WriteFailProc(RuntimeProcess):
        def __init__(self, exited: bool) -> None:
            self._exited = exited
            self._gate = asyncio.Event()
            self.stdout = self._empty()
            self.stderr = self._empty()

        async def _empty(self) -> AsyncIterator[bytes]:
            await self._gate.wait()
            if False:
                yield b""

        async def write(self, data: bytes) -> None:
            del data
            raise httpx.ConnectError("upstream reset")

        async def wait(self) -> int:
            await self._gate.wait()
            return 0

        async def poll(self) -> int | None:
            return 0 if self._exited else None

        async def terminate(self) -> None:
            self._gate.set()

        async def kill(self) -> None:
            self._gate.set()

    async with _subprocess_runtime() as runtime:
        executor = _ShellExecutor(runtime, ShellHarnessConfig(id="shell"), {})
        try:
            # Exited process raising httpx.HTTPError -> clean "No active session" error.
            executor._sessions["exited"] = _ShellSession(_WriteFailProc(exited=True))
            assert (
                await executor.shell_write_to_process("exited", "hi")
                == "Error: No active session 'exited'."
            )

            # Still-live process raising httpx.HTTPError -> wrapped loudly as SandboxError.
            executor._sessions["live"] = _ShellSession(_WriteFailProc(exited=False))
            with pytest.raises(SandboxError, match="upstream reset"):
                await executor.shell_write_to_process("live", "hi")
        finally:
            await executor.close_all()


@pytest.mark.asyncio
async def test_memory_cap_ansi_heavy_short_cleaned_output_has_zero_duplication(
    monkeypatch,
) -> None:
    monkeypatch.setattr(shell_mod, "_MAX_HEAD_CHARS", 120)
    monkeypatch.setattr(shell_mod, "_MAX_TAIL_CHARS", 120)
    cfg = ShellHarnessConfig(id="shell", max_output_chars=100)
    async with _subprocess_runtime() as runtime:
        executor = _ShellExecutor(runtime, cfg, {})
        try:
            # Each colored char is 10 raw bytes (\x1b[32mX\x1b[0m), so 120 head + 120 tail
            # raw bytes exceed the cap while cleaning down to only 12 + 12 = 24 chars (<= 100).
            cmd = (
                "python3 -c \""
                "print(''.join('\\x1b[32mH\\x1b[0m' for _ in range(12))"
                " + 'M' * 400"
                " + ''.join('\\x1b[31mT\\x1b[0m' for _ in range(12)), end='')\""
            )
            out = await executor.shell_exec("ansi_cap", cmd, block=True)
            assert "exceeded in-memory buffer cap" in out
            head_part, tail_part = out.split(
                "\n... [Output truncated; output exceeded in-memory buffer cap.] ...\n"
            )
            assert head_part == "H" * 12
            assert tail_part == "T" * 12
        finally:
            await executor.close_all()


@pytest.mark.asyncio
async def test_in_process_mcp_rejects_docker_harbor_adapter_and_private_lan_host(
    monkeypatch,
) -> None:
    from verifiers.v1.mcp import launch as mcp_launch
    from verifiers.v1.tasksets.harbor.toolset import HarborMCPAdapter, HarborMCPConfig

    # Docker-like local container runtime (`is_local=True`, `SUPPORTS_TASK_IMAGES=True`)
    docker_runtime = SimpleNamespace(
        is_local=True,
        backend=SimpleNamespace(SUPPORTS_TASK_IMAGES=True),
    )
    adapter = HarborMCPAdapter(
        HarborMCPConfig(server={"name": "local_mcp", "transport": "stdio", "command": "true"})
    )
    with pytest.raises(ToolsetError, match="containerized or remote runtime"):
        async with adapter.serve(docker_runtime, in_process=True):  # type: ignore[arg-type]
            pass

    # Private LAN host (`host is not None`) unreachable when `in_process=True`
    async def _fake_serve_in_runtime(*args, **kwargs):
        del args, kwargs
        return 8123

    monkeypatch.setattr(mcp_launch, "serve_in_runtime", _fake_serve_in_runtime)
    fake_server = SimpleNamespace(
        server_name="lan_srv",
        config=SimpleNamespace(service=None),
    )
    fake_vm = SimpleNamespace(
        is_local=False,
        host_url=lambda u: u,
    )
    with pytest.raises(ToolsetError, match="private LAN host"):
        async with mcp_launch._serve(
            fake_server,  # type: ignore[arg-type]
            placements={"lan_srv": fake_vm},  # type: ignore[dict-item]
            hosts={"lan_srv": "10.99.0.5"},
            in_process=True,
        ):
            pass


@pytest.mark.asyncio
async def test_strip_prior_thinking_default_preserves_and_opt_in_strips_history_and_resume(
    monkeypatch,
) -> None:
    monkeypatch.setenv("TEST_SHELL_STRIP_KEY", "test-key")
    tc = [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "shell_exec",
                "arguments": json.dumps({"id": "s1", "command": "echo ok"}),
            },
        }
    ]

    async def _run_launch(strip: bool):
        seen: list[list[dict]] = []

        async def handler(request: web.Request) -> web.Response:
            body = await request.json()
            seen.append(body["messages"])
            if len(seen) == 1:
                payload = _completion_payload(
                    content="<think>plan 1</think>\nCheck <think> in parser.py",
                    tool_calls=tc,
                )
                payload["choices"][0]["message"]["reasoning_content"] = "extra rc"
                return web.json_response(payload)
            if len(seen) == 2:
                payload = _completion_payload(
                    content="prefilled thought\n</think>\nkept after prefill",
                    tool_calls=tc,
                )
                return web.json_response(payload)
            if len(seen) == 3:
                payload = _completion_payload(content=None, tool_calls=tc)
                payload["choices"][0]["message"]["reasoning_content"] = "rc only with tc"
                return web.json_response(payload)
            return web.json_response(_completion_payload(content="done"))

        harness = ShellHarness(ShellHarnessConfig(id="shell", strip_prior_thinking=strip))
        data = TaskData(idx=0, prompt="go")
        ctx = ModelContext(model="test-model", client=EvalClientConfig())
        async with _subprocess_runtime() as runtime, _fake_openai_server(handler) as endpoint:
            await harness.launch(ctx, _make_trace(data), runtime, endpoint, "secret", {}, data)
        return seen

    # Default (False): preserves inline <think> and reasoning_content across turns.
    seen_keep = await _run_launch(False)
    asst_keep = [m for m in seen_keep[1] if m["role"] == "assistant"][0]
    assert asst_keep["content"] == "<think>plan 1</think>\nCheck <think> in parser.py"
    assert asst_keep["reasoning_content"] == "extra rc"

    # Opt-in (True): strips leading <think>, prefilled </think>, and reasoning_content while
    # preserving non-leading <think> prose and tool_calls with content=None.
    seen_strip = await _run_launch(True)
    assts_final = [m for m in seen_strip[3] if m["role"] == "assistant"]
    assert assts_final[0]["content"] == "Check <think> in parser.py"
    assert "reasoning_content" not in assts_final[0]
    assert assts_final[1]["content"] == "kept after prefill"
    assert assts_final[2].get("content") is None
    assert "reasoning_content" not in assts_final[2]
    assert assts_final[2]["tool_calls"][0]["id"] == "call_1"

    # Real _ShellHarnessSession._run multi-segment resume strips prior sampled thinking from Trace.
    seen_resume: list[list[dict]] = []

    async def resume_upstream(request: web.Request) -> web.Response:
        body = await request.json()
        seen_resume.append(body["messages"])
        if len(seen_resume) == 1:
            payload = _completion_payload(content="<think>seg1 thought</think>\nseg1 reply")
            payload["choices"][0]["message"]["reasoning_content"] = "seg1 rc"
            return web.json_response(payload)
        return web.json_response(_completion_payload(content="seg2 reply"))

    async with _fake_openai_server(resume_upstream) as upstream_url:
        client_cfg = EvalClientConfig(base_url=upstream_url, api_key_var="TEST_SHELL_STRIP_KEY")
        hcfg = ShellHarnessConfig(id="shell", strip_prior_thinking=True)
        rollout = Rollout(
            agent_config=AgentConfig(
                model="test-model",
                client=client_cfg,
                harness=hcfg,
                runtime=SubprocessConfig(),
            ),
            harness=ShellHarness(hcfg),
            route=ModelRoute(ctx=ModelContext(model="test-model", client=client_cfg)),
            runtime_config=SubprocessConfig(),
            task=Task(data=TaskData(idx=0, prompt="first")),
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
        )
        assert await rollout.open() is True
        assert await rollout.step() is True
        assert await rollout.step([UserMessage(content="follow up")]) is True
        resume_trace = await rollout.close()

    assert len(seen_resume) == 2
    resumed_asst = [m for m in seen_resume[1] if m["role"] == "assistant"][0]
    assert resumed_asst["content"] == "seg1 reply"
    assert "reasoning_content" not in resumed_asst
    # The Trace itself retains the full sampled thinking on the first sampled assistant node.
    sampled_nodes = [n for n in resume_trace.nodes if n.sampled]
    assert "<think>seg1 thought</think>" in (sampled_nodes[0].message.content or "")
    assert sampled_nodes[0].message.reasoning_content == "seg1 rc"


@pytest.mark.asyncio
async def test_strip_prior_thinking_interception_and_rollout_limits(monkeypatch) -> None:
    """End-to-end InterceptionServer + RolloutLimits(max_total_tokens) verification:
    multi-turn strip_prior_thinking forks branches cleanly without O(T^2) num_input_tokens
    inflation or premature max_total_tokens termination."""
    monkeypatch.setenv("TEST_SHELL_LIMIT_KEY", "test-key")
    seen_requests: list[list[dict]] = []

    async def upstream(request: web.Request) -> web.Response:
        body = await request.json()
        turn = len(seen_requests)
        seen_requests.append(body["messages"])
        prompt_tokens = 2000 + turn * 300
        if turn < 5:
            payload = _completion_payload(
                content=f"<think>hidden step {turn}</think>\nstep {turn}",
                tool_calls=[
                    {
                        "id": f"tc_{turn}",
                        "type": "function",
                        "function": {
                            "name": "shell_exec",
                            "arguments": json.dumps(
                                {"id": "s1", "command": f"echo step-{turn}", "block": True}
                            ),
                        },
                    }
                ],
                finish_reason="tool_calls",
            )
        else:
            payload = _completion_payload(
                content="<think>final thought</think>\nall done",
                finish_reason="stop",
            )
        payload["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 1000,
            "total_tokens": prompt_tokens + 1000,
        }
        return web.json_response(payload)

    async with _fake_openai_server(upstream) as upstream_url:
        client_cfg = EvalClientConfig(base_url=upstream_url, api_key_var="TEST_SHELL_LIMIT_KEY")
        hcfg = ShellHarnessConfig(id="shell", strip_prior_thinking=True)
        rollout = Rollout(
            agent_config=AgentConfig(
                model="test-model",
                client=client_cfg,
                harness=hcfg,
                runtime=SubprocessConfig(),
                max_total_tokens=10000,
            ),
            harness=ShellHarness(hcfg),
            route=ModelRoute(ctx=ModelContext(model="test-model", client=client_cfg)),
            runtime_config=SubprocessConfig(),
            task=Task(data=TaskData(idx=0, prompt="multi-turn")),
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(max_total_tokens=10000),
        )
        assert await rollout.open() is True
        assert await rollout.step() is True
        trace = await rollout.close()
    assert len(seen_requests) == 6
    assert trace.stop_condition is None
    assert trace.num_turns == 6
    assert trace.num_branches == 6
    # Without the P0 fix, num_input_tokens inflated to sum(2000..3500) = 16500 and killed on turn 4.
    assert trace.num_input_tokens == 2000
    assert trace.num_output_tokens == 6000
    assert trace.num_total_tokens == 8000
    # Wire history sent on final turn had every prior <think> stripped, while Trace kept them.
    final_wire_assts = [m for m in seen_requests[-1] if m["role"] == "assistant"]
    assert all("<think>" not in (m.get("content") or "") for m in final_wire_assts)
    sampled_nodes = [n for n in trace.nodes if n.sampled]
    assert len(sampled_nodes) == 6
    assert all("<think>" in (n.message.content or "") for n in sampled_nodes)
