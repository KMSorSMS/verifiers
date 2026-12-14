"""Unit tests for Harbor verifier PATH / uv reuse and curl stall guard."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("harbor")

from verifiers.v1.runtimes.base import _DOWNLOAD_UV, _ENSURE_UV
from verifiers.v1.runtimes.base import ProgramResult
from verifiers.v1.tasksets.harbor.taskset import (
    HarborConfig,
    HarborTask,
    HarborTaskConfig,
    parse_task,
)


def _make_task(tmp_path: Path) -> HarborTask:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "instruction.md").write_text("Do nothing.")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    (tmp_path / "task.toml").write_text(
        'version = "1.0"\n[environment]\ndocker_image = "python:3.11-slim"\n'
    )
    data = parse_task(tmp_path, 0, HarborConfig())
    return HarborTask(data, HarborTaskConfig())


@pytest.mark.asyncio
async def test_run_verifier_reuses_home_local_bin_uv_and_creates_env(tmp_path: Path) -> None:
    """`if ! command -v uv` inside test.sh must find $HOME/.local/bin/uv without re-installing."""
    fake_home = tmp_path / "home"
    local_bin = fake_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    fake_uv = local_bin / "uv"
    fake_uv.write_text("#!/bin/sh\necho fake-uv-ok\n")
    fake_uv.chmod(fake_uv.stat().st_mode | stat.S_IXUSR)

    tests_dir = tmp_path / "tests_sandbox"
    tests_dir.mkdir()
    test_script = tests_dir / "test.sh"
    test_script.write_text(
        "#!/bin/bash\n"
        "set -e\n"
        "if ! command -v uv >/dev/null 2>&1; then\n"
        "  echo REINSTALLED_UV >&2\n"
        "  exit 42\n"
        "fi\n"
        'source "$HOME/.local/bin/env"\n'
        'echo "UV_PATH=$(command -v uv)"\n'
        'echo "UV_HTTP_TIMEOUT=$UV_HTTP_TIMEOUT"\n'
    )

    captured_cmd: list[list[str]] = []

    class _FakeRuntime:
        async def run(self, argv: list[str], env: dict[str, str]) -> ProgramResult:
            captured_cmd.append(argv)
            # Execute the wrapper locally with stripped PATH (no $HOME/.local/bin)
            # and substitute /tests/test.sh -> local test_script path.
            cmd = [arg.replace("/tests/test.sh", str(test_script)) for arg in argv]
            proc = subprocess.run(
                cmd,
                env={
                    "HOME": str(fake_home),
                    "PATH": "/usr/bin:/bin",
                    **env,
                },
                capture_output=True,
                text=True,
                check=False,
            )
            return ProgramResult(
                exit_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr
            )

        async def read(self, path: str, max_bytes: int | None = None) -> bytes:
            del max_bytes
            assert path == "/logs/verifier/reward.txt"
            return b"1\n"

    class _FakeTrace:
        def __init__(self) -> None:
            self.info: dict = {}
            self.metrics: dict = {}

        def record_metrics(self, m: dict) -> None:
            self.metrics.update(m)

    task = _make_task(tmp_path / "pkg")
    # Patch read_reward_json to return None so reward.txt path runs cleanly
    async def _no_json(_rt):
        return None

    task.read_reward_json = _no_json  # type: ignore[method-assign]
    trace = _FakeTrace()
    scores = await task.run_verifier(_FakeRuntime(), trace)  # type: ignore[arg-type]

    assert scores == {"reward": 1.0}
    diag = trace.info["scoring_diagnostics"]["harbor"]
    assert diag["exit_code"] == 0, f"stderr={diag['stderr']}"
    assert "REINSTALLED_UV" not in diag["stderr"]
    assert f"UV_PATH={fake_uv}" in diag["stdout"]
    assert "UV_HTTP_TIMEOUT=30" in diag["stdout"]
    assert (local_bin / "env").is_file()
    assert len(captured_cmd) == 1


def test_ensure_uv_has_curl_timeouts_and_mirror_support() -> None:
    assert "--connect-timeout" in _DOWNLOAD_UV
    assert "--speed-time" in _DOWNLOAD_UV
    assert "UV_INSTALLER_GITHUB_BASE_URL" in _DOWNLOAD_UV
    assert "UV_HTTP_TIMEOUT" in _ENSURE_UV
    assert "/etc/seta-build-curl/.curlrc" in _ENSURE_UV


@pytest.mark.asyncio
async def test_run_verifier_does_not_hang_on_background_child_holding_stdio(
    tmp_path: Path,
) -> None:
    """Background daemons holding stdio or scripts reading stdin must not hang run_verifier."""
    import asyncio
    import time

    tests_dir = tmp_path / "tests_bg"
    tests_dir.mkdir()
    capture_dir = tmp_path / "capture"
    capture_dir.mkdir()
    pid_file = tmp_path / "bg.pid"
    test_script = tests_dir / "test.sh"
    test_script.write_text(
        "#!/bin/bash\n"
        f"sleep 30 & echo $! > {pid_file}\n"
        "cat >/dev/null\n"
        "echo STDOUT_LINE\n"
        "echo STDERR_LINE >&2\n"
        "exit 7\n"
    )

    class _FakeRuntime:
        async def run(self, argv: list[str], env: dict[str, str]) -> ProgramResult:
            cmd = [arg.replace("/tests/test.sh", str(test_script)) for arg in argv]
            # Keep parent stdin open via PIPE + bounded concurrent reads so any
            # regression in </dev/null or file capture fails fast instead of hanging.
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                env={
                    "HOME": str(tmp_path),
                    "TMPDIR": str(capture_dir),
                    "PATH": "/usr/bin:/bin",
                    **env,
                },
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                assert proc.stdout is not None and proc.stderr is not None
                out_b, err_b, rc = await asyncio.wait_for(
                    asyncio.gather(
                        proc.stdout.read(),
                        proc.stderr.read(),
                        proc.wait(),
                    ),
                    timeout=5.0,
                )
            except TimeoutError:
                proc.kill()
                await proc.wait()
                raise
            finally:
                if proc.stdin is not None:
                    proc.stdin.close()
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            return ProgramResult(
                exit_code=rc,
                stdout=out_b.decode("utf-8", errors="replace"),
                stderr=err_b.decode("utf-8", errors="replace"),
            )

        async def read(self, path: str, max_bytes: int | None = None) -> bytes:
            del max_bytes
            assert path == "/logs/verifier/reward.txt"
            return b"1\n"

    class _FakeTrace:
        def __init__(self) -> None:
            self.info: dict = {}
            self.metrics: dict = {}

        def record_metrics(self, m: dict) -> None:
            self.metrics.update(m)

    task = _make_task(tmp_path / "pkg_bg")
    async def _no_json(_rt):
        return None
    task.read_reward_json = _no_json  # type: ignore[method-assign]
    trace = _FakeTrace()
    t0 = time.monotonic()
    try:
        scores = await task.run_verifier(_FakeRuntime(), trace)  # type: ignore[arg-type]
    finally:
        if pid_file.is_file():
            try:
                os.kill(int(pid_file.read_text().strip()), 9)
            except OSError:
                pass
    dt = time.monotonic() - t0
    assert dt < 4.0, f"run_verifier hung on background child ({dt:.1f}s)"
    assert scores == {"reward": 1.0}
    diag = trace.info["scoring_diagnostics"]["harbor"]
    assert diag["exit_code"] == 7
    assert "STDOUT_LINE" in diag["stdout"]
    assert "STDERR_LINE" in diag["stderr"]
    # Wrapper prefers TMPDIR (capture_dir) over /logs/verifier and cleans up on exit.
    assert not list(capture_dir.glob(".vf-stdout.*"))
    assert not list(capture_dir.glob(".vf-stderr.*"))


@pytest.mark.asyncio
async def test_run_verifier_falls_back_to_logs_verifier_when_tmpdir_unusable(
    tmp_path: Path,
) -> None:
    """When TMPDIR and /tmp are unusable, wrapper captures via /logs/verifier and cleans up."""
    import asyncio

    tests_dir = tmp_path / "tests_fb"
    tests_dir.mkdir()
    logs_dir = tmp_path / "logs_verifier"
    logs_dir.mkdir()
    missing_dir = tmp_path / "missing_tmp"
    pid_file = tmp_path / "fb_bg.pid"
    test_script = tests_dir / "test.sh"
    # Falsifiable: proves capture files actually live in logs_dir during execution
    # AND that background children still do not hang under the fallback branch.
    test_script.write_text(
        "#!/bin/bash\n"
        f"sleep 30 & echo $! > {pid_file}\n"
        f"ls {logs_dir}/.vf-stdout.* >/dev/null 2>&1 || exit 99\n"
        f"ls {logs_dir}/.vf-stderr.* >/dev/null 2>&1 || exit 98\n"
        "echo FALLBACK_OK\n"
    )

    class _FakeRuntime:
        async def run(self, argv: list[str], env: dict[str, str]) -> ProgramResult:
            cmd = [
                arg.replace("/tests/test.sh", str(test_script))
                .replace(" /tmp ", f" {missing_dir} ")
                .replace("/logs/verifier", str(logs_dir))
                for arg in argv
            ]
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                env={
                    "HOME": str(tmp_path),
                    "TMPDIR": str(missing_dir),
                    "PATH": "/usr/bin:/bin",
                    **env,
                },
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                assert proc.stdout is not None and proc.stderr is not None
                out_b, err_b, rc = await asyncio.wait_for(
                    asyncio.gather(
                        proc.stdout.read(),
                        proc.stderr.read(),
                        proc.wait(),
                    ),
                    timeout=5.0,
                )
            except TimeoutError:
                proc.kill()
                await proc.wait()
                raise
            return ProgramResult(
                exit_code=rc,
                stdout=out_b.decode("utf-8", errors="replace"),
                stderr=err_b.decode("utf-8", errors="replace"),
            )

        async def read(self, path: str, max_bytes: int | None = None) -> bytes:
            del max_bytes
            assert path == "/logs/verifier/reward.txt"
            return b"1\n"

    class _FakeTrace:
        def __init__(self) -> None:
            self.info: dict = {}
            self.metrics: dict = {}

        def record_metrics(self, m: dict) -> None:
            self.metrics.update(m)

    task = _make_task(tmp_path / "pkg_fb")
    async def _no_json(_rt):
        return None
    task.read_reward_json = _no_json  # type: ignore[method-assign]
    trace = _FakeTrace()
    try:
        scores = await task.run_verifier(_FakeRuntime(), trace)  # type: ignore[arg-type]
    finally:
        if pid_file.is_file():
            try:
                os.kill(int(pid_file.read_text().strip()), 9)
            except OSError:
                pass
    assert scores == {"reward": 1.0}
    diag = trace.info["scoring_diagnostics"]["harbor"]
    assert diag["exit_code"] == 0
    assert "FALLBACK_OK" in diag["stdout"]
    assert not list(logs_dir.glob(".vf-stdout.*"))
    assert not list(logs_dir.glob(".vf-stderr.*"))
