import os
from pathlib import Path
from typing import Literal

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.harness import Harness
from verifiers.v1.harnesses.utils.launch import stage_text
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.utils.logging import get_logger

PROGRAM_SOURCE = (Path(__file__).resolve().parent / "program.py").read_text()
logger = get_logger(__name__)


class Terminus2HarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: PinnedVersion = "0.25.0"
    """Harbor release to install, pinned for reproducibility."""


class Terminus2Harness(Harness[Terminus2HarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = False
    # Beyond the usual host leaks, Terminus drives tmux: on the host its tmux server —
    # and the `tmux kill-server` cleanup in `launch` — would share the user's own.

    _ENSURE_TMUX = (
        'export PATH="/usr/local/bin:$PATH"; '
        "command -v tmux >/dev/null 2>&1 || { "
        "for _i in 1 2 3; do "
        "if command -v apt-get >/dev/null 2>&1; then "
        "DEBIAN_FRONTEND=noninteractive apt-get update -qq "
        "-o Acquire::Retries=2 -o Acquire::http::Timeout=20 "
        "&& DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends tmux; "
        "elif command -v apk >/dev/null 2>&1; then "
        "apk add --no-cache tmux; "
        "elif command -v dnf >/dev/null 2>&1; then "
        "dnf install -y -q tmux; "
        "elif command -v yum >/dev/null 2>&1; then "
        "yum install -y -q tmux; "
        "fi; "
        "command -v tmux >/dev/null 2>&1 && break; "
        '[ "$_i" -lt 3 ] && sleep 2; '
        "done; "
        "command -v tmux >/dev/null 2>&1; "
        "}"
    )

    async def _ensure_tmux(self, runtime: Runtime) -> None:
        # Pre-install tmux via the sandbox's configured mirror (e.g. HuaweiCloud APT)
        # before Harbor falls back to building tmux 3.4 from GitHub source (which
        # times out on restricted networks). Never mutates /etc/apt or /var/lib/dpkg
        # on intentionally broken-package tasks; optionally stages VF_TMUX_FALLBACK_BIN.
        target = (
            runtime.with_user(None)
            if runtime.user is not None and runtime.backend.SUPPORTS_USER_SWITCHING
            else runtime
        )
        result = await target.run(["sh", "-c", self._ENSURE_TMUX], self.config.resolved_env)
        if result.exit_code == 0:
            return
        fallback_path = (
            self.config.resolved_env.get("VF_TMUX_FALLBACK_BIN")
            or os.environ.get("VF_TMUX_FALLBACK_BIN")
            or ""
        ).strip()
        if fallback_path and Path(fallback_path).is_file():
            try:
                await target.write("/usr/local/bin/tmux", Path(fallback_path).read_bytes())
                verify = await target.run(
                    ["sh", "-c", "chmod 0755 /usr/local/bin/tmux && /usr/local/bin/tmux -V"],
                    {},
                )
                if verify.exit_code == 0:
                    return
            except Exception:
                logger.warning("Failed to stage VF_TMUX_FALLBACK_BIN=%s", fallback_path, exc_info=True)
        logger.warning(
            "Unable to pre-install tmux during Terminus 2 setup (exit=%d): %s",
            result.exit_code,
            result.stderr.strip()[-300:],
        )

    async def setup(self, runtime: Runtime) -> None:
        await self._ensure_tmux(runtime)
        source = PROGRAM_SOURCE.replace("{version}", self.config.version)
        await runtime.prepare_uv_script(source, self.config.resolved_env)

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
        if self.config.disabled_tools:
            raise ValueError("Terminus 2 does not support disabling tools")
        system_prompt, prompt = self.resolve_text_prompt(data)
        if prompt is None:
            raise ValueError("Terminus 2 requires a task prompt")
        tmux_dir = f"/var/tmp/vf-terminus-2-{trace.id}"
        env = {
            # Avoid 3x overseas GitHub fetches for LiteLLM's pricing map on every rollout;
            # callers can still opt into remote fetches by setting this env var explicitly.
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            **self.config.resolved_env,
            "TMUX_TMPDIR": tmux_dir,
        }
        task_file = await stage_text(
            runtime, trace, "task.txt", prompt, env=self.config.resolved_env
        )
        args = [
            f"--base-url={endpoint}",
            f"--api-key={secret}",
            f"--model={ctx.model}",
            f"--task-file={task_file}",
        ]
        if system_prompt:
            path = await stage_text(
                runtime,
                trace,
                "system-prompt.txt",
                system_prompt,
                env=self.config.resolved_env,
            )
            args.append(f"--system-prompt-file={path}")
        try:
            source = PROGRAM_SOURCE.replace("{version}", self.config.version)
            program = await runtime.prepare_uv_script(source, self.config.resolved_env)
            return await runtime.run([*program, *args], env)
        finally:
            # Harbor normally destroys its whole sandbox; this adapter borrows the
            # Verifiers runtime, so clean up Terminus's detached tmux server ourselves.
            try:
                await runtime.run(
                    [
                        "sh",
                        "-c",
                        'tmux kill-server >/dev/null 2>&1 || true; rm -rf "$TMUX_TMPDIR"',
                    ],
                    {"TMUX_TMPDIR": tmux_dir},
                )
            except Exception:
                # Runtime teardown is the final backstop; preserve the rollout's
                # result or original failure when this best-effort cleanup cannot run.
                logger.warning(
                    "Failed to clean up the Terminus 2 tmux server", exc_info=True
                )
