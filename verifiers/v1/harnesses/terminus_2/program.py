# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["harbor=={version}"]
# ///

import argparse
import asyncio
import os
import subprocess
from pathlib import Path, PurePosixPath

from harbor.agents.terminus_2 import Terminus2
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.trial.paths import EnvironmentPaths


class LocalEnvironment:
    default_user = None
    session_id = "verifiers"

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        _ = user
        result = await asyncio.to_thread(
            subprocess.run,
            command,
            shell=True,
            cwd=cwd,
            env={**os.environ, **(env or {})},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        return ExecResult(
            stdout=result.stdout,
            stderr=result.stderr,
            return_code=result.returncode,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--system-prompt-file", default="")
    parser.add_argument("--task-file", required=True)
    return parser.parse_args()


def read_staged(path: str) -> str:
    """Read and delete a file the harness staged for this launch; empty without one."""
    if not path:
        return ""
    file = Path(path)
    text = file.read_text(encoding="utf-8")
    file.unlink()
    return text


async def main() -> None:
    args = parse_args()
    model = args.model
    system_prompt = read_staged(args.system_prompt_file)
    task = read_staged(args.task_file)
    logs_dir = Path(os.environ["TMUX_TMPDIR"])
    logs_dir.mkdir(mode=0o700, exist_ok=True)
    EnvironmentPaths.agent_dir = PurePosixPath(logs_dir)

    summarize_threshold = os.environ.get("VF_SUMMARIZE_THRESHOLD")
    agent = Terminus2(
        logs_dir=logs_dir,
        model_name=model,
        api_base=args.base_url,
        llm_kwargs={"custom_llm_provider": "openai", "api_key": args.api_key},
        record_terminal_session=False,
        interleaved_thinking=True,
        **(
            {"proactive_summarization_threshold": int(summarize_threshold)}
            if summarize_threshold
            else {}
        ),
    )
    # Harbor's LiteLLM client falls back to a 1,000,000-token context when it does
    # not know the model, so proactive summarization never fires before the serving
    # stack rejects the prompt and the rollout loops on summarization. Tell it the
    # window the server actually enforces.
    context_limit = os.environ.get("VF_CONTEXT_LIMIT")
    if context_limit:
        agent._llm.get_model_context_limit = lambda: int(context_limit)
    if system_prompt:
        call = agent._llm.call

        async def call_with_system_prompt(*args, message_history, **kwargs):
            return await call(
                *args,
                message_history=[
                    {"role": "system", "content": system_prompt},
                    *message_history,
                ],
                **kwargs,
            )

        agent._llm.call = call_with_system_prompt
    def _is_dead_tmux_error(exc: RuntimeError) -> bool:
        msg = str(exc)
        return (
            "no server running" in msg
            or "can't find session" in msg
            or "can't find pane" in msg
            or "error connecting to" in msg
        )

    max_cmd_dur_raw = os.environ.get("VF_MAX_COMMAND_DURATION")
    max_cmd_dur = (
        float(max_cmd_dur_raw)
        if max_cmd_dur_raw is not None and max_cmd_dur_raw.strip() != "" and float(max_cmd_dur_raw) > 0
        else None
    )

    async def _execute_commands_safe(commands, session):
        # Harbor checks session.is_session_alive() between turns, not between
        # commands inside one turn. If an agent-issued command closes the shell
        # (e.g. `exit`, `exec ...`, `set -e`, or pasting a script after a
        # missing editor), treat the dead tmux server cleanly so _run_agent_loop
        # exits normally and scores the episode instead of crashing with exit 1.
        # Also optionally cap per-command unconditional sleep (VF_MAX_COMMAND_DURATION)
        # so bloated model-predicted durations cannot stall sandboxes for 60s/cmd.
        for command in commands:
            wait_sec = (
                min(command.duration_sec, max_cmd_dur)
                if max_cmd_dur is not None
                else command.duration_sec
            )
            try:
                await session.send_keys(
                    command.keystrokes,
                    block=False,
                    min_timeout_sec=wait_sec,
                )
            except TimeoutError:
                return True, agent._timeout_template.format(
                    timeout_sec=command.duration_sec,
                    command=command.keystrokes,
                    terminal_state=agent._limit_output_length(
                        await session.get_incremental_output()
                    ),
                )
            except RuntimeError as exc:
                if _is_dead_tmux_error(exc) and not await session.is_session_alive():
                    return False, "[Terminal session ended]"
                raise
        try:
            output = await session.get_incremental_output()
        except RuntimeError as exc:
            if _is_dead_tmux_error(exc) and not await session.is_session_alive():
                return False, "[Terminal session ended]"
            raise
        return False, agent._limit_output_length(output)

    agent._execute_commands = _execute_commands_safe
    environment = LocalEnvironment()
    await agent.setup(environment)
    await agent.run(task, environment, AgentContext())


if __name__ == "__main__":
    asyncio.run(main())
