"""Google Colab execution helper for shed (wraps google-colab-cli safely)."""

from __future__ import annotations

import asyncio
import os
import shlex
import shutil
import time
from pathlib import Path

from shed.config import ShedConfig
from shed.models import VALID_COLAB_GPUS, Job

_PYTHON_BASENAMES = frozenset({"python", "python3", "python3.11", "python3.12", "python3.13"})

# Health-check cache keyed by colab binary path: (monotonic_ts, ok, error_msg)
_HEALTH_CACHE: dict[str, tuple[float, bool, str]] = {}
_HEALTH_OK_TTL_S = 20.0
_HEALTH_ERR_TTL_S = 5.0

# Error markers from google-colab-cli indicating Colab provisioning/quota/auth failure
COLAB_ERROR_MARKERS = (
    "backend rejected accelerator",
    "may not have quota or entitlement",
    "no quota",
    "not authenticated",
    "colab cli not found",
    "could not connect to colab",
    "too many sessions",
    "assignment failed",
    "unauthorized",
    "401",
    "403",
    "permissionerror",
    "connectionerror",
    "timed out",
)


def validate_colab_gpu(gpu_name: str | None) -> str | None:
    """Validate and normalize a Colab GPU tier name (prevents silent A100 fallback)."""
    if gpu_name is None:
        return None
    cleaned = gpu_name.strip().upper()
    if not cleaned or cleaned in {"NONE", "CPU"}:
        return None
    if cleaned not in VALID_COLAB_GPUS:
        valid_str = ", ".join(sorted(VALID_COLAB_GPUS))
        raise ValueError(f"Invalid colab_gpu '{gpu_name}'. Choose one of: {valid_str}")
    return cleaned


def resolve_colab_bin(config: ShedConfig) -> str | None:
    """Locate the `colab` CLI executable."""
    if config.colab_bin:
        p = Path(config.colab_bin).expanduser()
        if p.exists():
            return str(p)
        found = shutil.which(config.colab_bin)
        if found:
            return found
        return None
    found = shutil.which("colab")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "colab"
    if local_bin.exists():
        return str(local_bin)
    return None


def effective_colab_gpu(job: Job, config: ShedConfig) -> str | None:
    """Determine which Colab GPU accelerator (if any) a job should request."""
    if job.colab_gpu:
        return validate_colab_gpu(job.colab_gpu)
    if job.gpu:
        return validate_colab_gpu(config.colab_default_gpu)
    return None


def get_colab_sessions_dir(home: Path) -> Path:
    d = home / "colab-sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _is_python_exe(token: str) -> bool:
    base = os.path.basename(token)
    return base in _PYTHON_BASENAMES or base.startswith("python3.")


def _resolve_local_script(token: str, cwd: str | None) -> Path | None:
    p = Path(token).expanduser()
    if not p.is_absolute() and cwd:
        p = Path(cwd) / p
    if p.is_file() and p.suffix == ".py":
        return p.resolve()
    return None


def build_colab_exec_argv(
    job: Job,
    config: ShedConfig,
    home: Path,
    command_override: str | None = None,
) -> tuple[list[str], Path | None]:
    """Translate a job's command into an isolated `colab` CLI argv list.

    Returns `(argv, temp_wrapper_path)` where `temp_wrapper_path` (if created)
    should be cleaned up after execution.
    """
    colab_bin = resolve_colab_bin(config)
    if not colab_bin:
        raise FileNotFoundError(
            "colab CLI not found (install with: uv tool install google-colab-cli)"
        )

    sessions_dir = get_colab_sessions_dir(home)
    state_json = sessions_dir / f"{job.id}.json"
    gpu_tier = effective_colab_gpu(job, config)
    gpu_args = ["--gpu", gpu_tier] if gpu_tier else []

    raw_cmd = (command_override if command_override is not None else (job.command or "")).strip()
    if not raw_cmd:
        raise ValueError("Cannot run empty command on Colab")

    try:
        tokens = shlex.split(raw_cmd)
    except ValueError:
        tokens = []

    # Case 1: User already passed an explicit `colab ...` invocation
    if tokens and os.path.basename(tokens[0]) == "colab":
        rest = tokens[1:]
        if "--config" not in rest:
            return [colab_bin, "--config", str(state_json), *rest], None
        return [colab_bin, *rest], None

    # Case 2: `python script.py [args...]` or `script.py [args...]` pointing to a local .py file
    if tokens and _is_python_exe(tokens[0]) and len(tokens) >= 2:
        if tokens[1] == "-c" and len(tokens) >= 3:
            # Inline `python -c "code" [args...]` -> wrap into temp script for `colab run`
            code = tokens[2]
            extra_args = tokens[3:]
            wrapper = sessions_dir / f"{job.id}_inline.py"
            wrapper.write_text(code + "\n", encoding="utf-8")
            return (
                [
                    colab_bin,
                    "--config",
                    str(state_json),
                    "run",
                    *gpu_args,
                    str(wrapper),
                    *extra_args,
                ],
                wrapper,
            )
        script_path = _resolve_local_script(tokens[1], job.cwd)
        if script_path is not None:
            return (
                [
                    colab_bin,
                    "--config",
                    str(state_json),
                    "run",
                    *gpu_args,
                    str(script_path),
                    *tokens[2:],
                ],
                None,
            )

    if tokens:
        direct_script = _resolve_local_script(tokens[0], job.cwd)
        if direct_script is not None:
            return (
                [
                    colab_bin,
                    "--config",
                    str(state_json),
                    "run",
                    *gpu_args,
                    str(direct_script),
                    *tokens[1:],
                ],
                None,
            )

    # Case 3: General shell command -> wrap in a tiny Python runner executed via `colab run`
    wrapper = sessions_dir / f"{job.id}_shell.py"
    wrapper_code = (
        "import subprocess, sys\n"
        f"rc = subprocess.run({raw_cmd!r}, shell=True).returncode\n"
        "sys.exit(rc)\n"
    )
    wrapper.write_text(wrapper_code, encoding="utf-8")
    return (
        [
            colab_bin,
            "--config",
            str(state_json),
            "run",
            *gpu_args,
            str(wrapper),
        ],
        wrapper,
    )


def clear_colab_health_cache() -> None:
    """Clear cached Colab health-check results (mainly for tests / config updates)."""
    _HEALTH_CACHE.clear()


def extract_colab_error(output: str, max_len: int = 280) -> str:
    """Extract the most informative Colab error message from CLI/log output."""
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    filtered = [
        ln
        for ln in lines
        if not ln.startswith("[shed]")
        and not set(ln) <= {"-", "=", "─"}
    ]
    if not filtered:
        return "Google Colab execution failed (no error details in output)"

    # Prefer explicit [colab] error / rejection lines or known error markers
    for ln in reversed(filtered):
        low = ln.lower()
        if any(marker in low for marker in COLAB_ERROR_MARKERS):
            return ln[:max_len]

    for ln in reversed(filtered):
        low = ln.lower()
        if "error" in low or "failed" in low or "rejected" in low or "exception" in low:
            return ln[:max_len]

    return filtered[-1][:max_len]


def is_colab_infra_error(log_text: str) -> bool:
    """Return True if output indicates Colab itself is down, unauthenticated, or rejected the GPU."""
    lower = log_text.lower()
    return any(marker in lower for marker in COLAB_ERROR_MARKERS)


async def async_check_colab_health(
    config: ShedConfig,
    *,
    force: bool = False,
    timeout_seconds: float = 8.0,
) -> tuple[bool, str]:
    """Probe whether `google-colab-cli` is installed and able to reach Google Colab."""
    if not config.colab_enabled or config.colab_slots <= 0:
        return False, "Google Colab is disabled in shed config (enable with `shed config --colab --colab-slots 1`)"

    colab_bin = resolve_colab_bin(config)
    if not colab_bin:
        return False, "colab CLI not found (install with: uv tool install google-colab-cli)"

    if not config.colab_health_check:
        return True, ""

    now_mono = time.monotonic()
    if not force and colab_bin in _HEALTH_CACHE:
        ts, ok, msg = _HEALTH_CACHE[colab_bin]
        ttl = _HEALTH_OK_TTL_S if ok else _HEALTH_ERR_TTL_S
        if now_mono - ts < ttl:
            return ok, msg

    try:
        proc = await asyncio.create_subprocess_exec(
            colab_bin,
            "sessions",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            stdin=asyncio.subprocess.DEVNULL,
        )
        try:
            out_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            err = f"colab health check timed out after {timeout_seconds:.0f}s (Colab unreachable or awaiting interactive login)"
            _HEALTH_CACHE[colab_bin] = (now_mono, False, err)
            return False, err

        output = out_bytes.decode("utf-8", errors="replace")
        if proc.returncode == 0:
            _HEALTH_CACHE[colab_bin] = (now_mono, True, "")
            return True, ""

        err = extract_colab_error(output)
        _HEALTH_CACHE[colab_bin] = (now_mono, False, err)
        return False, err
    except Exception as exc:
        err = f"failed to invoke colab CLI: {exc}"
        _HEALTH_CACHE[colab_bin] = (now_mono, False, err)
        return False, err
