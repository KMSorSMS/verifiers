"""Unit tests for Terminus2Harness setup/launch hardening."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from verifiers.v1.harnesses.terminus_2.harness import (
    Terminus2Harness,
    Terminus2HarnessConfig,
)
from verifiers.v1.runtimes.base import ProgramResult


class _FakeRuntime:
    def __init__(self, *, tmux_exit_code: int = 0) -> None:
        self.user = None
        self.backend = SimpleNamespace(SUPPORTS_USER_SWITCHING=False)
        self.run_calls: list[tuple[list[str], dict[str, str]]] = []
        self.written: dict[str, bytes] = {}
        self.prepared_scripts: list[tuple[str, dict[str, str]]] = []
        self._tmux_exit_code = tmux_exit_code

    async def run(self, argv: list[str], env: dict[str, str]) -> ProgramResult:
        self.run_calls.append((argv, dict(env)))
        if len(self.run_calls) == 1:
            return ProgramResult(exit_code=self._tmux_exit_code, stdout="", stderr="tmux missing")
        return ProgramResult(exit_code=0, stdout="tmux 3.4", stderr="")

    def temp_path(self, *parts: str, **_kw) -> str:
        return '/tmp/' + '/'.join(parts)

    async def write(self, path: str, data: bytes) -> None:
        self.written[path] = data

    async def prepare_uv_script(self, script: str, env: dict[str, str]) -> list[str]:
        self.prepared_scripts.append((script, dict(env)))
        return ["/venv/bin/python", "/var/tmp/vf-scripts/script.py"]


@pytest.mark.asyncio
async def test_terminus2_setup_ensures_tmux_and_supports_fallback_bin(tmp_path: Path) -> None:
    fake_bin = tmp_path / "tmux-static"
    fake_bin.write_bytes(b"#!/bin/sh\necho tmux 3.4\n")
    rt = _FakeRuntime(tmux_exit_code=1)
    harness = Terminus2Harness(
        Terminus2HarnessConfig(env={"VF_TMUX_FALLBACK_BIN": str(fake_bin)})
    )
    await harness.setup(rt)  # type: ignore[arg-type]

    assert "/usr/local/bin/tmux" in rt.written
    assert rt.written["/usr/local/bin/tmux"] == fake_bin.read_bytes()
    assert len(rt.prepared_scripts) == 1


@pytest.mark.asyncio
async def test_terminus2_launch_defaults_litellm_local_cost_map() -> None:
    rt = _FakeRuntime(tmux_exit_code=0)
    harness = Terminus2Harness(Terminus2HarnessConfig(env={"VF_CONTEXT_LIMIT": "26624"}))
    ctx = SimpleNamespace(model="Qwen/Qwen3-8B")
    trace = SimpleNamespace(id="abc123")
    data = SimpleNamespace(prompt="solve it", system_prompt=None)
    harness.resolve_text_prompt = lambda _d: (None, "solve it")  # type: ignore[method-assign]

    await harness.launch(ctx, trace, rt, "http://127.0.0.1:8000/v1", "secret", {}, data)  # type: ignore[arg-type]
    # Find the launch invocation (not stage_text / cleanup)
    launch_envs = [env for argv, env in rt.run_calls if any("--base-url=" in a for a in argv)]
    assert len(launch_envs) == 1
    assert launch_envs[0]["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
    assert launch_envs[0]["TMUX_TMPDIR"] == "/var/tmp/vf-terminus-2-abc123"
