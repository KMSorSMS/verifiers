"""Unit tests for verifiers.v1.utils.trace_store."""

from __future__ import annotations

import asyncio
import io
import json
import tarfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import verifiers.v1 as vf
from verifiers.v1.episode import EnvInfo, Episode
from verifiers.v1.state import State
from verifiers.v1.task import TaskData
from verifiers.v1.utils.artifacts import Artifact
from verifiers.v1.utils.trace_store import (
    TRACES_FILE,
    EpisodeWriter,
    write_episode,
)


def _make_archive(member_name: str, payload: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:", format=tarfile.GNU_FORMAT) as tar:
        info = tarfile.TarInfo(member_name)
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _make_episode(
    trace_id: str,
    *,
    collected: dict[str, bytes | None] | None = None,
    declared: list[Artifact] | None = None,
) -> Episode:
    data = TaskData(idx=0, artifacts=declared or [])
    task = vf.TraceTask(type="TaskData", data=data)
    trace = vf.Trace[TaskData, State](
        id=trace_id,
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=task,
        state=State(artifacts=collected or {}),
    )
    return Episode(env=EnvInfo(id="test-env"), task=task, traces=[trace], ok=True)


def test_write_episode_skips_empty_implicit_artifact_dir(tmp_path: Path) -> None:
    ep = _make_episode("tr-empty", collected={"/logs/artifacts": None})
    write_episode(tmp_path, ep)
    assert (tmp_path / TRACES_FILE).is_file()
    assert not (tmp_path / "artifacts").exists()


def test_write_episode_saves_manifest_for_declared_empty_or_nonempty_artifacts(
    tmp_path: Path,
) -> None:
    # Declared optional artifact that is empty still writes manifest.json
    ep_decl = _make_episode(
        "tr-declared",
        collected={"/app/out.txt": None},
        declared=[Artifact(source="/app/out.txt", required=False)],
    )
    write_episode(tmp_path, ep_decl)
    assert (tmp_path / "artifacts" / "tr-declared" / "manifest.json").is_file()

    # Non-empty implicit artifact writes archive contents and manifest.json
    arc = _make_archive("logs/artifacts/result.txt", b"ok")
    ep_data = _make_episode("tr-data", collected={"/logs/artifacts": arc})
    write_episode(tmp_path, ep_data)
    assert (tmp_path / "artifacts" / "tr-data" / "logs" / "artifacts" / "result.txt").read_bytes() == b"ok"
    assert (tmp_path / "artifacts" / "tr-data" / "manifest.json").is_file()


@pytest.mark.asyncio
async def test_episode_writer_fifo_nonblocking_and_full_queue_close(
    tmp_path: Path,
) -> None:
    started = threading.Event()
    release = threading.Event()
    real_write = write_episode
    call_count = 0

    def slow_first_write(results_dir: Path, episode: Episode) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            started.set()
            release.wait(timeout=5.0)
        real_write(results_dir, episode)

    with patch("verifiers.v1.utils.trace_store.write_episode", side_effect=slow_first_write):
        writer = EpisodeWriter(tmp_path, maxsize=2)
        async with writer:
            await writer.enqueue(_make_episode("t0"))
            await asyncio.to_thread(started.wait, 5.0)
            # Enqueue 2 more items to fill the bounded queue while t0 is blocked in write_episode.
            t_enq = time.monotonic()
            await writer.enqueue(_make_episode("t1"))
            await writer.enqueue(_make_episode("t2"))
            assert time.monotonic() - t_enq < 0.2

            # Calling aclose() while queue is full must not deadlock once writer unblocks.
            close_task = asyncio.create_task(writer.aclose())
            await asyncio.sleep(0.05)
            release.set()
            await asyncio.wait_for(close_task, timeout=5.0)

        with pytest.raises(RuntimeError, match="closed"):
            await writer.enqueue(_make_episode("t3"))

    lines = [json.loads(ln) for ln in (tmp_path / TRACES_FILE).read_text().splitlines()]
    assert [ln["traces"][0]["id"] for ln in lines] == ["t0", "t1", "t2"]


@pytest.mark.asyncio
async def test_episode_writer_survives_write_error_and_drains_remaining(
    tmp_path: Path,
) -> None:
    real_write = write_episode

    def flaky_write(results_dir: Path, episode: Episode) -> None:
        if episode.traces[0].id == "bad":
            raise OSError("transient NFS error")
        real_write(results_dir, episode)

    with patch("verifiers.v1.utils.trace_store.write_episode", side_effect=flaky_write):
        async with EpisodeWriter(tmp_path, maxsize=4) as writer:
            await writer.enqueue(_make_episode("good-1"))
            await writer.enqueue(_make_episode("bad"))
            await writer.enqueue(_make_episode("good-2"))
            await writer.flush()
            assert writer.failed_writes == 1
            assert isinstance(writer.last_error, OSError)

    lines = [json.loads(ln) for ln in (tmp_path / TRACES_FILE).read_text().splitlines()]
    assert [ln["traces"][0]["id"] for ln in lines] == ["good-1", "good-2"]


@pytest.mark.asyncio
async def test_episode_writer_validation_and_empty_or_concurrent_close(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="maxsize"):
        EpisodeWriter(tmp_path, maxsize=-1)

    # Close without ever enqueueing is a clean no-op and idempotent.
    empty_writer = EpisodeWriter(tmp_path, maxsize=0)
    await empty_writer.aclose()
    await empty_writer.aclose()

    # maxsize=0 (unbounded) + concurrent aclose() calls both succeed cleanly.
    writer = EpisodeWriter(tmp_path, maxsize=0)
    await writer.enqueue(_make_episode("u0"))
    await writer.enqueue(_make_episode("u1"))
    await asyncio.gather(writer.aclose(), writer.aclose())
    lines = [json.loads(ln) for ln in (tmp_path / TRACES_FILE).read_text().splitlines()]
    assert [ln["traces"][0]["id"] for ln in lines] == ["u0", "u1"]


@pytest.mark.asyncio
async def test_episode_writer_blocked_enqueue_rejected_on_aclose(
    tmp_path: Path,
) -> None:
    started = threading.Event()
    release = threading.Event()
    real_write = write_episode

    def slow_write(results_dir: Path, episode: Episode) -> None:
        if episode.traces[0].id == "t0":
            started.set()
            release.wait(timeout=5.0)
        real_write(results_dir, episode)

    with patch("verifiers.v1.utils.trace_store.write_episode", side_effect=slow_write):
        writer = EpisodeWriter(tmp_path, maxsize=1)
        await writer.enqueue(_make_episode("t0"))
        await asyncio.to_thread(started.wait, 5.0)
        await writer.enqueue(_make_episode("t1"))  # fills buffer (maxsize=1)

        # Third enqueue blocks on full buffer; aclose() must wake and reject it.
        blocked_enqueue = asyncio.create_task(writer.enqueue(_make_episode("t2")))
        await asyncio.sleep(0.05)
        assert not blocked_enqueue.done()

        close_task = asyncio.create_task(writer.aclose())
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(blocked_enqueue, timeout=2.0)

        release.set()
        await asyncio.wait_for(close_task, timeout=5.0)

    lines = [json.loads(ln) for ln in (tmp_path / TRACES_FILE).read_text().splitlines()]
    assert [ln["traces"][0]["id"] for ln in lines] == ["t0", "t1"]


@pytest.mark.asyncio
async def test_episode_writer_aclose_drains_under_cancellation(
    tmp_path: Path,
) -> None:
    started = threading.Event()
    release = threading.Event()
    real_write = write_episode

    def slow_write(results_dir: Path, episode: Episode) -> None:
        if episode.traces[0].id == "c0":
            started.set()
            release.wait(timeout=5.0)
        real_write(results_dir, episode)

    with patch("verifiers.v1.utils.trace_store.write_episode", side_effect=slow_write):
        writer = EpisodeWriter(tmp_path, maxsize=4)
        await writer.enqueue(_make_episode("c0"))
        await asyncio.to_thread(started.wait, 5.0)
        await writer.enqueue(_make_episode("c1"))

        close_task = asyncio.create_task(writer.aclose())
        await asyncio.sleep(0.05)
        close_task.cancel()
        await asyncio.sleep(0.05)
        assert not close_task.done()  # shielded while draining
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(close_task, timeout=5.0)

    lines = [json.loads(ln) for ln in (tmp_path / TRACES_FILE).read_text().splitlines()]
    assert [ln["traces"][0]["id"] for ln in lines] == ["c0", "c1"]


@pytest.mark.asyncio
async def test_episode_writer_external_worker_cancel_never_deadlocks(
    tmp_path: Path,
) -> None:
    started = threading.Event()
    release = threading.Event()
    real_write = write_episode

    def slow_write(results_dir: Path, episode: Episode) -> None:
        started.set()
        release.wait(timeout=5.0)
        real_write(results_dir, episode)

    with patch("verifiers.v1.utils.trace_store.write_episode", side_effect=slow_write):
        writer = EpisodeWriter(tmp_path, maxsize=1)
        await writer.enqueue(_make_episode("w0"))
        await asyncio.to_thread(started.wait, 5.0)
        await writer.enqueue(_make_episode("w1"))

        assert writer._worker_task is not None
        writer._worker_task.cancel()
        release.set()
        await asyncio.sleep(0.05)

        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            await asyncio.wait_for(writer.flush(), timeout=2.0)
        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            await asyncio.wait_for(writer.enqueue(_make_episode("w2")), timeout=2.0)
        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            await asyncio.wait_for(writer.aclose(), timeout=2.0)


@pytest.mark.asyncio
async def test_episode_writer_worker_cancel_mid_single_episode_fails_flush(
    tmp_path: Path,
) -> None:
    started = threading.Event()
    release = threading.Event()

    def slow_write(results_dir: Path, episode: Episode) -> None:
        started.set()
        release.wait(timeout=5.0)

    with patch("verifiers.v1.utils.trace_store.write_episode", side_effect=slow_write):
        writer = EpisodeWriter(tmp_path, maxsize=2)
        await writer.enqueue(_make_episode("only-one"))
        await asyncio.to_thread(started.wait, 5.0)
        assert writer._worker_task is not None
        writer._worker_task.cancel()
        release.set()
        await asyncio.sleep(0.05)

        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            await asyncio.wait_for(writer.flush(), timeout=2.0)

