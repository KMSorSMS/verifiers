"""Unit tests for Harbor pass_ratio scoring from CTRF and pytest output."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

pytest.importorskip("harbor")

from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.errors import SandboxError, TaskError
from verifiers.v1.runtimes.base import ProgramResult
from verifiers.v1.tasksets.harbor.taskset import (
    CTRF_JSON,
    MAX_CTRF_BYTES,
    MAX_VERIFIER_OUTPUT_CHARS,
    REWARD_JSON,
    HarborConfig,
    HarborTask,
    HarborTaskConfig,
    parse_ctrf_results,
    parse_pytest_stdout_results,
    parse_task,
)
from verifiers.v1.trace import AgentInfo, Trace, TraceTask
from verifiers.v1.utils.text import strip_ansi


def _make_task(tmp_path: Path, task_config: HarborTaskConfig | None = None) -> HarborTask:
    pkg = tmp_path / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "instruction.md").write_text("Solve the task.")
    (pkg / "tests").mkdir(exist_ok=True)
    (pkg / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")
    (pkg / "task.toml").write_text(
        'version = "1.0"\n[environment]\ndocker_image = "python:3.11-slim"\n'
    )
    data = parse_task(pkg, 0, HarborConfig())
    return HarborTask(data, task_config or HarborTaskConfig())


class _FakeRuntime:
    def __init__(
        self,
        *,
        verifier_result: ProgramResult | None = None,
        files: dict[str, bytes] | None = None,
        broken_symlinks: set[str] | None = None,
        read_errors: dict[str, Exception] | None = None,
    ) -> None:
        self.verifier_result = verifier_result or ProgramResult(
            exit_code=0, stdout="", stderr=""
        )
        self.files = dict(files or {})
        self.broken_symlinks = set(broken_symlinks or ())
        self.read_errors = dict(read_errors or {})
        self.commands: list[list[str]] = []
        self.reads: list[tuple[str, int | None]] = []
        self.writes: list[tuple[str, bytes]] = []
        self.backend = SimpleNamespace(SUPPORTS_USER_SWITCHING=False)

    async def run(self, argv: list[str], env: dict[str, str]) -> ProgramResult:
        del env
        self.commands.append(argv)
        if len(argv) >= 5 and argv[0] == "sh" and argv[3] == "vf-reward":
            path = argv[4]
            exists = path in self.files or path in self.broken_symlinks
            return ProgramResult(exit_code=0 if exists else 1, stdout="", stderr="")
        if len(argv) >= 5 and argv[0] == "sh" and argv[3] == "vf-ctrf":
            path = argv[4]
            # `test -f` returns false (1) on broken symlinks.
            assert argv[2] == 'test -f "$1"'
            is_regular = path in self.files and path not in self.broken_symlinks
            return ProgramResult(exit_code=0 if is_regular else 1, stdout="", stderr="")
        if argv[0] == "bash" and len(argv) >= 3 and "/tests/test.sh" in argv[2]:
            return self.verifier_result
        return ProgramResult(exit_code=0, stdout="", stderr="")

    async def read(self, path: str, max_bytes: int | None = None) -> bytes:
        self.reads.append((path, max_bytes))
        if path in self.read_errors:
            raise self.read_errors[path]
        if path not in self.files:
            raise SandboxError(f"missing file: {path}")
        data = self.files[path]
        if max_bytes is not None and len(data) > max_bytes:
            raise SandboxError(f"read {path!r}: over the {max_bytes} byte limit")
        return data

    async def write(self, path: str, data: bytes) -> None:
        self.writes.append((path, data))
        self.files[path] = data

    async def set_network(self, policy) -> None:
        del policy


def _make_trace(task: HarborTask) -> Trace:
    return Trace(
        task=TraceTask(type="HarborTask", data=task.data),
        agent=AgentInfo(config=AgentConfig()),
    )


# --- Config & shared utils ---------------------------------------------------


def test_strip_ansi_utility() -> None:
    assert (
        strip_ansi("\x1b[32mPASSED\x1b[0m \x1b]0;title\x07x\r\ny\rz")
        == "PASSED x\ny\nz"
    )


def test_config_defaults_and_validation() -> None:
    default = HarborTaskConfig()
    assert default.reward_mode == "binary"
    assert default.full_pass_bonus == 0.0

    with pytest.raises(ValidationError, match="full_pass_bonus requires reward_mode"):
        HarborTaskConfig(reward_mode="binary", full_pass_bonus=0.2)

    with pytest.raises(ValidationError):
        HarborTaskConfig(reward_mode="pass_ratio", full_pass_bonus=-0.1)

    with pytest.raises(ValidationError):
        HarborTaskConfig(reward_mode="pass_ratio", full_pass_bonus=math.inf)

    with pytest.raises(ValidationError):
        HarborTaskConfig(reward_mode="pass_ratio", full_pass_bonus=math.nan)

    valid = HarborTaskConfig(reward_mode="pass_ratio", full_pass_bonus=0.25)
    assert valid.reward_mode == "pass_ratio"
    assert valid.full_pass_bonus == 0.25


# --- Pure parsing helpers ----------------------------------------------------


def test_parse_ctrf_results_valid_and_statuses() -> None:
    payload = json.dumps(
        {
            "results": {
                "tool": {"name": "pytest"},
                "tests": [
                    {"name": "test_a", "status": "passed", "duration": 12},
                    {"name": "test_b", "status": "failed"},
                    {"name": "test_c", "status": "skipped"},
                    {"name": "test_b", "status": "passed"},
                ],
            }
        }
    ).encode()
    assert parse_ctrf_results(payload) == {
        "test_a": 1,
        "test_b": 1,
        "test_c": 0,
    }


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b"\xff\xfe",
        b"[]",
        b"{}",
        b'{"results": []}',
        b'{"results": {"tests": []}}',
        b'{"results": {"tests": ["bad"]}}',
        b'{"results": {"tests": [{"name": "a"}]}}',
        b'{"results": {"tests": [{"name": "", "status": "passed"}]}}',
        b'{"results": {"tests": [{"name": "a", "status": 1}]}}',
    ],
)
def test_parse_ctrf_results_malformed_or_empty_returns_none(raw: bytes) -> None:
    assert parse_ctrf_results(raw) is None


def test_parse_pytest_stdout_results_ansi_error_spaces_and_duplicates() -> None:
    stdout = (
        "tests/test_app.py::test_one PASSED [ 25%]\r\n"
        "tests/test_app.py::test_x[case 1] PASSED [ 50%]\r\n"
        "=========================== short test summary info ============================\r\n"
        "\x1b[32mPASSED\x1b[0m tests/test_app.py::test_one\r\n"
        "\x1b[32mPASSED\x1b[0m tests/test_app.py::test_x[case 1]   \r\n"
        "\x1b[31mFAILED\x1b[0m tests/test_app.py::test_x[case 2] - AssertionError: a - b\r\n"
        "\x1b[31mERROR\x1b[0m tests/test_app.py::test_fixture_err - RuntimeError: db down\r\n"
        "\x1b[31mFAILED\x1b[0m tests/test_app.py::test_one - flaky rerun\r\n"
    )
    assert parse_pytest_stdout_results(stdout) == {
        "tests/test_app.py::test_one": 0,
        "tests/test_app.py::test_x[case 1]": 1,
        "tests/test_app.py::test_x[case 2]": 0,
        "tests/test_app.py::test_fixture_err": 0,
    }


def test_parse_pytest_stdout_results_none_on_collection_error() -> None:
    stdout = (
        "============================= test session starts ==============================\n"
        "ERROR collecting tests/test_app.py\n"
        "SyntaxError: invalid syntax\n"
    )
    assert parse_pytest_stdout_results(stdout) is None


# --- HarborTask integration --------------------------------------------------


@pytest.mark.asyncio
async def test_stage_tests_clears_stale_ctrf_json(tmp_path: Path) -> None:
    task = _make_task(tmp_path)
    runtime = _FakeRuntime()
    await task.stage_tests(runtime)  # type: ignore[arg-type]
    rm_cmds = [cmd[2] for cmd in runtime.commands if len(cmd) >= 3 and "rm -f" in cmd[2]]
    assert any(
        REWARD_JSON in cmd and "/logs/verifier/reward.txt" in cmd and CTRF_JSON in cmd
        for cmd in rm_cmds
    )


@pytest.mark.asyncio
async def test_binary_mode_unchanged_and_skips_ctrf(tmp_path: Path) -> None:
    task = _make_task(tmp_path, HarborTaskConfig(reward_mode="binary"))
    ctrf = json.dumps(
        {
            "results": {
                "tests": [
                    {"name": "t1", "status": "passed"},
                    {"name": "t2", "status": "failed"},
                ]
            }
        }
    ).encode()
    runtime = _FakeRuntime(
        verifier_result=ProgramResult(
            exit_code=1, stdout="PASSED tests/t.py::t1\nFAILED tests/t.py::t2\n", stderr=""
        ),
        files={CTRF_JSON: ctrf, "/logs/verifier/reward.txt": b"0\n"},
    )
    trace = _make_trace(task)
    scores = await task.run_verifier(runtime, trace)  # type: ignore[arg-type]

    assert scores == {"reward": 0.0}
    assert trace.metrics == {}
    assert not any("vf-ctrf" in cmd for cmd in runtime.commands)
    assert all(path != CTRF_JSON for path, _ in runtime.reads)


@pytest.mark.asyncio
async def test_pass_ratio_from_ctrf_partial_and_full_with_bonus(tmp_path: Path) -> None:
    cfg = HarborTaskConfig(reward_mode="pass_ratio", full_pass_bonus=0.2)

    partial_ctrf = json.dumps(
        {
            "results": {
                "tests": [
                    {"name": "t1", "status": "passed"},
                    {"name": "t2", "status": "passed"},
                    {"name": "t3", "status": "passed"},
                    {"name": "t4", "status": "failed"},
                ]
            }
        }
    ).encode()
    task = _make_task(tmp_path, cfg)
    runtime = _FakeRuntime(files={CTRF_JSON: partial_ctrf})
    trace = _make_trace(task)
    scores = await task.run_verifier(runtime, trace)  # type: ignore[arg-type]

    assert scores == {"reward": pytest.approx(0.75)}
    assert trace.metrics == {
        "binary_reward": 0.0,
        "pass_ratio": pytest.approx(0.75),
        "tests_passed": 3.0,
        "tests_total": 4.0,
    }

    full_ctrf = json.dumps(
        {
            "results": {
                "tests": [
                    {"name": "t1", "status": "passed"},
                    {"name": "t2", "status": "passed"},
                ]
            }
        }
    ).encode()
    runtime_full = _FakeRuntime(files={CTRF_JSON: full_ctrf})
    trace_full = _make_trace(task)
    scores_full = await task.run_verifier(runtime_full, trace_full)  # type: ignore[arg-type]

    assert scores_full == {"reward": pytest.approx(1.2)}
    assert trace_full.metrics == {
        "binary_reward": 1.0,
        "pass_ratio": 1.0,
        "tests_passed": 2.0,
        "tests_total": 2.0,
    }


@pytest.mark.asyncio
async def test_pass_ratio_from_full_pytest_stdout_before_truncation(
    tmp_path: Path,
) -> None:
    task = _make_task(tmp_path, HarborTaskConfig(reward_mode="pass_ratio"))
    stdout = (
        "\x1b[32mPASSED\x1b[0m tests/test_a.py::test_1[arg 1]\n"
        "\x1b[31mERROR\x1b[0m tests/test_a.py::test_2[arg 2] - fixture error\n"
        + ("x" * (MAX_VERIFIER_OUTPUT_CHARS + 4096))
    )
    runtime = _FakeRuntime(
        verifier_result=ProgramResult(exit_code=1, stdout=stdout, stderr=""),
        files={"/logs/verifier/reward.txt": b"0\n"},
    )
    trace = _make_trace(task)
    scores = await task.run_verifier(runtime, trace)  # type: ignore[arg-type]

    assert trace.info["scoring_diagnostics"]["harbor"]["stdout_truncated"] is True
    assert scores == {"reward": pytest.approx(0.5)}
    assert trace.metrics == {
        "binary_reward": 0.0,
        "pass_ratio": pytest.approx(0.5),
        "tests_passed": 1.0,
        "tests_total": 2.0,
    }


@pytest.mark.asyncio
async def test_fallback_applies_full_pass_bonus_on_binary_pass_and_not_on_fail(
    tmp_path: Path,
) -> None:
    task = _make_task(
        tmp_path, HarborTaskConfig(reward_mode="pass_ratio", full_pass_bonus=0.2)
    )
    runtime_pass = _FakeRuntime(
        verifier_result=ProgramResult(exit_code=0, stdout="custom pass", stderr=""),
        files={
            CTRF_JSON: b'{"results": {"tests": []}}',
            "/logs/verifier/reward.txt": b"1\n",
        },
    )
    trace_pass = _make_trace(task)
    assert await task.run_verifier(runtime_pass, trace_pass) == {  # type: ignore[arg-type]
        "reward": pytest.approx(1.2)
    }
    assert trace_pass.metrics == {"binary_reward": 1.0, "pass_ratio": 1.0}

    runtime_fail = _FakeRuntime(
        verifier_result=ProgramResult(exit_code=1, stdout="custom fail", stderr=""),
        files={"/logs/verifier/reward.txt": b"0\n"},
    )
    trace_fail = _make_trace(task)
    assert await task.run_verifier(runtime_fail, trace_fail) == {  # type: ignore[arg-type]
        "reward": 0.0
    }
    assert trace_fail.metrics == {"binary_reward": 0.0, "pass_ratio": 0.0}


@pytest.mark.asyncio
async def test_non_pytest_reward_json_weighted_and_preserves_custom_pass_ratio(
    tmp_path: Path,
) -> None:
    task = _make_task(
        tmp_path,
        HarborTaskConfig(
            reward_key="score", reward_mode="pass_ratio", full_pass_bonus=0.2
        ),
    )
    runtime = _FakeRuntime(
        verifier_result=ProgramResult(exit_code=0, stdout="custom grader ok", stderr=""),
        files={REWARD_JSON: b'{"score": 0.65, "lint": 0.9, "pass_ratio": 0.8}'},
    )
    trace = _make_trace(task)
    scores = await task.run_verifier(runtime, trace)  # type: ignore[arg-type]

    assert scores == {"score": pytest.approx(0.65)}
    assert trace.metrics == {
        "lint": pytest.approx(0.9),
        "binary_reward": 0.0,
        "pass_ratio": pytest.approx(0.8),
    }


@pytest.mark.asyncio
async def test_broken_symlink_and_oversized_ctrf_fall_back_cleanly(
    tmp_path: Path, caplog
) -> None:
    task = _make_task(tmp_path, HarborTaskConfig(reward_mode="pass_ratio"))

    # Broken symlink: `test -f` exits 1, falls back to pytest stdout cleanly.
    rt_symlink = _FakeRuntime(
        verifier_result=ProgramResult(
            exit_code=1,
            stdout="PASSED tests/t.py::test_a\nFAILED tests/t.py::test_b\n",
            stderr="",
        ),
        broken_symlinks={CTRF_JSON},
    )
    trace_sym = _make_trace(task)
    assert await task.run_verifier(rt_symlink, trace_sym) == {  # type: ignore[arg-type]
        "reward": pytest.approx(0.5)
    }

    # Oversized CTRF (> MAX_CTRF_BYTES): logs debug and falls back to reward.txt.
    rt_big = _FakeRuntime(
        verifier_result=ProgramResult(exit_code=0, stdout="ok", stderr=""),
        files={
            CTRF_JSON: b"{" + b" " * (MAX_CTRF_BYTES + 10) + b"}",
            "/logs/verifier/reward.txt": b"1\n",
        },
    )
    trace_big = _make_trace(task)
    with caplog.at_level(logging.DEBUG):
        assert await task.run_verifier(rt_big, trace_big) == {  # type: ignore[arg-type]
            "reward": 1.0
        }
    assert "Ignoring oversized CTRF report" in caplog.text

    # Genuine dead-sandbox SandboxError during read_ctrf_results still propagates loudly.
    rt_dead = _FakeRuntime(
        files={CTRF_JSON: b"{}"},
        read_errors={CTRF_JSON: SandboxError("sandbox died")},
    )
    with pytest.raises(SandboxError, match="sandbox died"):
        await task.run_verifier(rt_dead, _make_trace(task))  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_pass_ratio_missing_everything_raises_task_error(tmp_path: Path) -> None:
    task = _make_task(tmp_path, HarborTaskConfig(reward_mode="pass_ratio"))
    runtime = _FakeRuntime(
        verifier_result=ProgramResult(exit_code=1, stdout="no tests ran", stderr="boom"),
        files={},
    )
    trace = _make_trace(task)
    with pytest.raises(TaskError, match="no reward.json and no valid reward.txt"):
        await task.run_verifier(runtime, trace)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_trace_reward_single_key_sum_invariant(tmp_path: Path) -> None:
    """Task.score -> Trace.reward sums all returned keys; only one reward key may be returned."""
    task = _make_task(
        tmp_path, HarborTaskConfig(reward_mode="pass_ratio", full_pass_bonus=0.2)
    )
    task.verifier_staged = True
    ctrf = json.dumps(
        {
            "results": {
                "tests": [
                    {"name": "t1", "status": "passed"},
                    {"name": "t2", "status": "passed"},
                ]
            }
        }
    ).encode()
    runtime = _FakeRuntime(files={CTRF_JSON: ctrf})
    trace = _make_trace(task)

    await task.score(trace, runtime)  # type: ignore[arg-type]

    assert list(trace.rewards.keys()) == ["reward"]
    assert trace.reward == pytest.approx(1.2)
    assert trace.metrics == {
        "binary_reward": 1.0,
        "pass_ratio": 1.0,
        "tests_passed": 2.0,
        "tests_total": 2.0,
    }


@pytest.mark.asyncio
async def test_non_pytest_error_log_lines_do_not_override_reward_txt(
    tmp_path: Path,
) -> None:
    """Arbitrary `ERROR ...` log lines in non-pytest verifiers must not be parsed as
    pytest failures and override `reward.txt`."""
    task = _make_task(tmp_path, HarborTaskConfig(reward_mode="pass_ratio"))
    stdout = (
        "ERROR connection refused on retry 1\n"
        "FAILED to reach cache, using fallback\n"
        "PASSED all custom verifier checks\n"
    )
    assert parse_pytest_stdout_results(stdout) is None

    runtime = _FakeRuntime(
        verifier_result=ProgramResult(exit_code=0, stdout=stdout, stderr=""),
        files={"/logs/verifier/reward.txt": b"1\n"},
    )
    trace = _make_trace(task)
    scores = await task.run_verifier(runtime, trace)  # type: ignore[arg-type]

    assert scores == {"reward": 1.0}
    assert trace.metrics == {"binary_reward": 1.0, "pass_ratio": 1.0}
