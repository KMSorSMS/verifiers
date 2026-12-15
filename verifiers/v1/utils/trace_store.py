"""Read and write standard saved traces."""

from __future__ import annotations

import asyncio
import collections
import json
import logging
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from verifiers.v1.episode import EnvInfo, Episode, WireEpisode
from verifiers.v1.state import StateT
from verifiers.v1.task import DataT
from verifiers.v1.trace import AgentConfigT, Trace
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.artifacts import save_artifacts

logger = logging.getLogger(__name__)
TRACES_FILE = "traces.jsonl"
type_adapter = cache(TypeAdapter)


def write_episode(
    results_dir: Path, episode: Episode[DataT, StateT, AgentConfigT]
) -> None:
    """Serialize and append one rollout episode in the worker thread."""
    # Preserve fields declared by typed Trace subclasses nested in the episode.
    data = type_adapter(type(episode)).dump_json(episode, exclude_none=True)
    for trace in episode.traces:
        if trace.state.artifacts and (
            trace.task.data.artifacts
            or any(archive is not None for archive in trace.state.artifacts.values())
        ):
            if trace.id == ".." or Path(trace.id).parts != (trace.id,):
                raise ValueError(
                    f"trace ID must be a single path component: {trace.id!r}"
                )
            save_artifacts(
                results_dir / "artifacts" / trace.id,
                trace.state.artifacts,
                trace.task.data.artifacts,
                workdir=getattr(trace.agent.runtime, "workdir", None) or "/",
            )
    with (results_dir / TRACES_FILE).open("ab") as f:
        f.write(data + b"\n")


def read_episodes(results_dir: Path, trace_type: type) -> list[WireEpisode]:
    """Load a run's saved rollouts from `traces.jsonl` with traces typed as
    `trace_type` (`Trace[WireTaskData, ...]` reads any taskset's file without
    importing it)."""
    trace_adapter = type_adapter(trace_type)
    episodes: list[WireEpisode] = []
    with (results_dir / TRACES_FILE).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            record = WireEpisode.model_validate({**row, "traces": []})
            record.traces = [
                trace_adapter.validate_python(trace) for trace in row["traces"]
            ]
            episodes.append(record)
    return episodes


async def append_episode(
    results_dir: Path,
    episode: Episode[DataT, StateT, AgentConfigT],
    lock: asyncio.Lock,
) -> None:
    """Append one finished rollout episode without blocking the event loop. The run's
    shared lock preserves whole-line ordering, and awaiting the worker preserves
    per-episode durability."""

    async def persist() -> None:
        async with lock:
            await asyncio.to_thread(write_episode, results_dir, episode)

    # Run lock acquisition and the worker to completion even under cancellation, so
    # finalized episodes are never lost mid-write (`run_shielded` re-raises the cancellation).
    await run_shielded(persist())


async def append_trace(
    results_dir: Path, trace: Trace, lock: asyncio.Lock, env: str = ""
) -> None:
    """Append one finished trace as a single-agent rollout episode — debug and replay,
    which complete trace-at-a-time, both go through here."""
    episode = Episode(
        env=EnvInfo(id=env),
        task=trace.task,
        traces=[trace],
        ok=trace.ok,
    )
    await append_episode(results_dir, episode, lock)


class EpisodeWriter:
    """Single-writer bounded async queue for persisting episodes to ``traces.jsonl``.

    Decouples episode completion from filesystem stalls (e.g. NFS checkpoint
    flushes) while preserving strict FIFO whole-line ordering, bounded memory
    under backpressure, and shielded draining on :meth:`aclose`.
    """

    def __init__(self, results_dir: Path, *, maxsize: int = 1024) -> None:
        if maxsize < 0:
            raise ValueError(f"maxsize must be >= 0, got {maxsize}")
        self.results_dir = results_dir
        self._maxsize = maxsize
        self._buf: collections.deque[Episode[Any, Any, Any]] = collections.deque()
        self._cond = asyncio.Condition()
        self._worker_task: asyncio.Task[None] | None = None
        self._closed = False
        self._active = False
        self._worker_done = False
        self._worker_failed = False
        self.failed_writes = 0
        self.last_error: Exception | None = None

    def _ensure_started(self) -> None:
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._worker())

    async def _worker(self) -> None:
        try:
            while True:
                async with self._cond:
                    while not self._buf and not self._closed:
                        await self._cond.wait()
                    if not self._buf and self._closed:
                        return
                    episode = self._buf.popleft()
                    self._active = True
                    self._cond.notify_all()
                try:
                    await asyncio.to_thread(write_episode, self.results_dir, episode)
                except Exception as exc:
                    self.failed_writes += 1
                    self.last_error = exc
                    logger.exception(
                        "Failed to write episode to %s", self.results_dir / TRACES_FILE
                    )
                async with self._cond:
                    self._active = False
                    self._cond.notify_all()
        except BaseException:
            self._worker_failed = True
            raise
        finally:
            async def _notify_done() -> None:
                async with self._cond:
                    self._active = False
                    self._worker_done = True
                    self._cond.notify_all()

            await run_shielded(_notify_done())

    async def enqueue(self, episode: Episode[Any, Any, Any]) -> None:
        async with self._cond:
            if self._closed:
                raise RuntimeError("EpisodeWriter is closed")
            if self._worker_failed or self._worker_done:
                raise RuntimeError("EpisodeWriter worker exited unexpectedly")
            self._ensure_started()
            while (
                not self._closed
                and not self._worker_done
                and self._maxsize > 0
                and len(self._buf) >= self._maxsize
            ):
                await self._cond.wait()
            if self._closed:
                raise RuntimeError("EpisodeWriter is closed")
            if self._worker_failed or self._worker_done:
                raise RuntimeError("EpisodeWriter worker exited unexpectedly")
            self._buf.append(episode)
            self._cond.notify_all()

    async def flush(self) -> None:
        async with self._cond:
            while (self._buf or self._active) and not self._worker_done:
                await self._cond.wait()
            if self._worker_failed or self._buf or self._active:
                raise RuntimeError("EpisodeWriter worker exited unexpectedly")

    async def aclose(self) -> None:
        async def _finish() -> None:
            async with self._cond:
                self._closed = True
                self._cond.notify_all()
            worker = self._worker_task
            if worker is None:
                return
            try:
                await worker
            except asyncio.CancelledError:
                if worker.cancelled():
                    raise RuntimeError(
                        "EpisodeWriter worker exited unexpectedly"
                    ) from None
                raise

        await run_shielded(_finish())

    async def __aenter__(self) -> EpisodeWriter:
        self._ensure_started()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()
