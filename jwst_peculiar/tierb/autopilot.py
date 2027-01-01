"""Run the self-healing Git and Hugging Face autopilot for hosted Colab sessions."""

from __future__ import annotations

import argparse
from collections import deque
import contextlib
from dataclasses import dataclass
from datetime import UTC, datetime
import importlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, TypeVar

import huggingface_hub
from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError
import requests
import torch

from jwst_peculiar.config import written

if TYPE_CHECKING:
    from collections.abc import Callable

WALL_STOP_EXIT_CODE = 75
SESSION_START_ENV = "TIERB_SESSION_START_EPOCH"
MAX_WALL_SECONDS = 11.0 * 3600.0
DEFAULT_MIN_REMAINING_SEC = 1800.0
COMPLETE_UPLOAD_RETRIES = 3
DEFAULT_HF_REPO = "hoyporti/jwst-tierb-runs"
DEFAULT_QUEUE_REL = "colab/tierb/queue.json"
DEFAULT_RETRY_WAIT_SEC = 600
DEFAULT_POLL_SEC = 15
DEFAULT_MAX_RETRIES = 6
HEARTBEAT_LOG_SEC = 120.0
GIT_TIMEOUT_SEC = 120
_T = TypeVar("_T")
_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504, 520, 522, 524})
_PERMANENT_HTTP_CODES = frozenset({400, 401, 403, 404, 405, 410, 422})
_PERMANENT_XET_NAMES = frozenset({"XetAuthenticationError", "XetObjectNotFoundError"})
_TRANSIENT_XET_NAMES = frozenset({"XetDownloadError", "XetUploadError"})


def _http_status_code(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    return code if isinstance(code, int) else None


def _http_status_transient(exc: BaseException) -> bool:
    code = _http_status_code(exc)
    return code is not None and code in _TRANSIENT_HTTP_CODES


def _httpx_like_transient(exc: BaseException) -> bool | None:
    mod = type(exc).__module__.lower()
    if not (mod.startswith(("httpx", "httpx2"))):
        return None
    for pkg_name in ("httpx2", "httpx"):
        try:
            hx = importlib.import_module(pkg_name)
        except ModuleNotFoundError:
            continue
        if isinstance(exc, getattr(hx, "HTTPStatusError", ())):
            return _http_status_transient(exc)
        t_types = tuple(
            t
            for name in ("TransportError", "TimeoutException", "RequestError")
            if isinstance(t := getattr(hx, name, None), type)
        )
        if t_types and isinstance(exc, t_types):
            return True
    return None


def _classify_xet_exc(exc: BaseException) -> bool | None:
    name = type(exc).__name__
    if name in _PERMANENT_XET_NAMES:
        return False
    if name in _TRANSIENT_XET_NAMES:
        return True
    mod = type(exc).__module__.lower()
    msg = str(exc).lower()
    if "hf_xet" in mod or "xet" in mod or "cas service" in msg or "xet" in msg:
        return not any(
            tok in msg
            for tok in ("401", "403", "404", "unauthorized", "forbidden", "not found")
        )
    return None


def _classify_hf_exc(exc: BaseException) -> bool | None:
    res = _classify_xet_exc(exc)
    if res is None:
        if isinstance(exc, (HfHubHTTPError, requests.HTTPError)):
            res = _http_status_transient(exc)
        elif (hx_res := _httpx_like_transient(exc)) is not None:
            res = hx_res
        elif isinstance(
            exc,
            (requests.Timeout, requests.ConnectionError, TimeoutError, ConnectionError),
        ):
            res = True
        else:
            code = _http_status_code(exc)
            if code in _PERMANENT_HTTP_CODES:
                res = False
            elif code in _TRANSIENT_HTTP_CODES:
                res = True
    return res


def is_transient_hf_error(exc: BaseException) -> bool:
    """Return True iff `exc` (or its cause chain) is a retryable HF/httpx2/Xet blip."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        verdict = _classify_hf_exc(cur)
        if verdict is not None:
            return verdict
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return False


def hf_retry(fn: Callable[[], _T], *, label: str = "hf", max_attempts: int = 5) -> _T:
    """Retry transient HF Hub / httpx2 / hf_xet operations with exponential backoff."""
    n_tries = max(1, int(max_attempts))
    for attempt in range(n_tries):
        try:
            return fn()
        except Exception as exc:
            if attempt + 1 >= n_tries or not is_transient_hf_error(exc):
                raise
            wait_s = min(60.0, 2.0 * (2**attempt))
            sys.stderr.write(
                f"[tierb.cloud] {label} transient error ({type(exc).__name__}: {exc}); "
                f"retrying in {wait_s:.0f}s ({attempt + 1}/{n_tries})\n"
            )
            sys.stderr.flush()
            time.sleep(wait_s)
    msg = f"{label} retry loop exited unexpectedly"
    raise RuntimeError(msg)


def session_elapsed_sec(*, warn_prefix: str = "") -> float | None:
    """Return elapsed seconds since `SESSION_START_ENV`, or None if unset/invalid."""
    raw = os.environ.get(SESSION_START_ENV, "").strip()
    if not raw:
        return None
    try:
        epoch = float(raw)
    except ValueError:
        if warn_prefix:
            sys.stderr.write(
                f"[{warn_prefix}] Ignoring invalid {SESSION_START_ENV}={raw!r}; "
                "using per-process wall clock.\n"
            )
        return None
    now = time.time()
    if not math.isfinite(epoch) or epoch <= 0.0 or epoch > now:
        if warn_prefix:
            sys.stderr.write(
                f"[{warn_prefix}] Ignoring out-of-range {SESSION_START_ENV}={raw!r}; "
                "using per-process wall clock.\n"
            )
        return None
    return now - epoch


@dataclass(frozen=True)
class AutopilotConfig:
    """Hold runtime settings for the self-healing Colab autopilot loop."""

    repo_dir: Path
    queue_rel: str = DEFAULT_QUEUE_REL
    hf_repo: str = DEFAULT_HF_REPO
    work_dir: Path = Path("/content/tierb_autopilot")
    retry_wait_sec: int = DEFAULT_RETRY_WAIT_SEC
    poll_sec: int = DEFAULT_POLL_SEC
    max_retries: int = DEFAULT_MAX_RETRIES
    max_wall_sec: float = MAX_WALL_SECONDS


def _utc_stamp() -> str:
    return datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")


def _hardware_summary() -> dict[str, Any]:
    has_cuda = bool(torch.cuda.is_available())
    info: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_available": has_cuda,
    }
    if has_cuda:
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["bf16_supported"] = bool(
            torch.cuda.is_bf16_supported(including_emulation=False)
        )
    return info


def _git(
    repo_dir: Path,
    args: list[str],
    *,
    check: bool = False,
    timeout: int = GIT_TIMEOUT_SEC,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # noqa: S603 Call invokes a fixed git subcommand.
            ["git", *args],  # noqa: S607 The git executable is on PATH.
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=check,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        if check:
            raise
        sys.stderr.write(
            f"[autopilot] git {' '.join(args)} timed out after {timeout}s\n"
        )
        sys.stderr.flush()
        return subprocess.CompletedProcess(
            ["git", *args], returncode=124, stdout="", stderr=str(exc)
        )


def _git_output(repo_dir: Path, args: list[str]) -> str:
    return _git(repo_dir, args, check=True).stdout.strip()


def _git_ref() -> str:
    return os.environ.get("TIERB_GIT_REF", "main").strip() or "main"


def _reset_to_fetched(repo_dir: Path) -> bool:
    return _git(repo_dir, ["reset", "--hard", "FETCH_HEAD^{commit}"]).returncode == 0


def _sync_repo_head(repo_dir: Path) -> str:
    if _git(repo_dir, ["fetch", "origin", _git_ref()]).returncode == 0:
        _reset_to_fetched(repo_dir)
    return _git_output(repo_dir, ["rev-parse", "--short", "HEAD"])


_CREATED_HF_REPOS: set[str] = set()


def _ensure_hf_dataset_repo(api: huggingface_hub.HfApi, hf_repo: str) -> None:
    if hf_repo not in _CREATED_HF_REPOS:
        hf_retry(
            lambda: api.create_repo(
                repo_id=hf_repo, repo_type="dataset", private=True, exist_ok=True
            ),
            label=f"autopilot_create_repo:{hf_repo}",
        )
        _CREATED_HF_REPOS.add(hf_repo)


def _upload_hf_bytes(
    hf_repo: str, path_in_repo: str, payload: bytes, *, token: str | None
) -> bool:
    if not hf_repo or not token:
        return True
    try:
        api = huggingface_hub.HfApi(token=token)
        _ensure_hf_dataset_repo(api, hf_repo)
        hf_retry(
            lambda: api.upload_file(
                path_or_fileobj=payload,
                path_in_repo=path_in_repo,
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Update {path_in_repo}",
            ),
            label=f"autopilot_upload:{path_in_repo}",
        )
    except Exception as exc:  # noqa: BLE001 Log upload errors must not crash training.
        sys.stderr.write(f"[autopilot] HF upload failed for {path_in_repo}: {exc}\n")
        sys.stderr.flush()
        return False
    return True


def _download_completed_ids(hf_repo: str, *, token: str | None) -> dict[str, Any]:
    if not hf_repo or not token:
        return {}
    _ensure_hf_dataset_repo(huggingface_hub.HfApi(token=token), hf_repo)
    try:
        local = Path(
            # A failed check must raise, not return a stale cached copy.
            hf_retry(
                lambda: huggingface_hub.hf_hub_download(
                    repo_id=hf_repo,
                    filename="completed.json",
                    repo_type="dataset",
                    token=token,
                    force_download=True,
                ),
                label="autopilot_download:completed.json",
            )
        )
    except RemoteEntryNotFoundError:
        return {}
    data = json.loads(local.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _publish_status(
    cfg: AutopilotConfig,
    *,
    token: str | None,
    status: dict[str, Any],
    log_text: str,
    run_log_name: str | None = None,
) -> None:
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    status_bytes = json.dumps(status, indent=2).encode("utf-8")
    log_bytes = log_text.encode("utf-8", errors="replace")
    with written(cfg.work_dir / "status.json") as tmp:
        tmp.write_bytes(status_bytes)
    with written(cfg.work_dir / "latest.log") as tmp:
        tmp.write_bytes(log_bytes)
    _upload_hf_bytes(cfg.hf_repo, "status.json", status_bytes, token=token)
    _upload_hf_bytes(cfg.hf_repo, "latest.log", log_bytes, token=token)
    if run_log_name is not None:
        _upload_hf_bytes(cfg.hf_repo, f"runs/{run_log_name}", log_bytes, token=token)


def _maybe_spawn_heartbeat(
    lines: deque[str],
    *,
    last_hb: float,
    hb_thread: threading.Thread | None,
    on_heartbeat: Callable[[str], None] | None,
) -> tuple[float, threading.Thread | None]:
    now = time.monotonic()
    if (
        on_heartbeat is None
        or (now - last_hb) < HEARTBEAT_LOG_SEC
        or (hb_thread is not None and hb_thread.is_alive())
    ):
        return last_hb, hb_thread
    tail = "".join(itertools.islice(lines, max(0, len(lines) - 200), None))

    def _run_hb(payload: str) -> None:
        try:
            on_heartbeat(payload)
        except Exception as exc:  # noqa: BLE001 Heartbeat uploads must not crash job drain.
            sys.stderr.write(f"[autopilot] async heartbeat failed: {exc}\n")
            sys.stderr.flush()

    thread = threading.Thread(target=_run_hb, args=(tail,), daemon=True)
    thread.start()
    return now, thread


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5.0)


def _run_job_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    on_heartbeat: Callable[[str], None] | None = None,
) -> tuple[int, str, float]:
    t0 = time.monotonic()
    last_hb = t0
    full_cmd = [sys.executable, *cmd]
    lines: deque[str] = deque([f"$ {' '.join(full_cmd)}\n"], maxlen=20_000)
    hb_thread: threading.Thread | None = None
    proc = subprocess.Popen(  # noqa: S603 Controlled queue jobs use sys.executable.
        full_cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lines.append(line)
                last_hb, hb_thread = _maybe_spawn_heartbeat(
                    lines,
                    last_hb=last_hb,
                    hb_thread=hb_thread,
                    on_heartbeat=on_heartbeat,
                )
        rc = proc.wait()
    except BaseException:
        _terminate_proc(proc)
        raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if hb_thread is not None:
            hb_thread.join(timeout=30.0)
    return rc, "".join(lines), time.monotonic() - t0


def _wait_for_git_fix(
    repo_dir: Path, *, current_sha: str, wait_sec: int, poll_sec: int
) -> str | None:
    ref = _git_ref()
    deadline = time.monotonic() + max(wait_sec, 0)
    while time.monotonic() < deadline:
        time.sleep(max(poll_sec, 1))
        if _git(repo_dir, ["fetch", "origin", ref]).returncode != 0:
            continue
        remote_sha = _git_output(
            repo_dir, ["rev-parse", "--short", "FETCH_HEAD^{commit}"]
        )
        if remote_sha != current_sha and _reset_to_fetched(repo_dir):
            return _git_output(repo_dir, ["rev-parse", "--short", "HEAD"])
    return None


def _load_queue(cfg: AutopilotConfig) -> dict[str, Any]:
    path = cfg.repo_dir / cfg.queue_rel
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = f"Expected JSON object in queue file {path}."
        raise TypeError(msg)
    return data


def _job_eligible(
    job: dict[str, Any],
    *,
    completed: dict[str, Any],
    hw: dict[str, Any],
    current_sha: str = "",
) -> bool:
    job_id = str(job.get("id", ""))
    rec = completed.get(job_id)
    is_gate = "stage0" in [str(x) for x in job.get("cmd", [])]
    same_sha = (
        not is_gate
        or not current_sha
        or (isinstance(rec, dict) and str(rec.get("git_sha", "")) == current_sha)
    )
    done = rec is not None and same_sha
    if not job_id or done:
        return False
    has_cuda = bool(hw.get("cuda_available", False))
    if job.get("requires_gpu") is True and not has_cuda:
        return False
    return float(hw.get("vram_gb", 0.0)) >= float(job.get("min_vram_gb", 0.0))


def _session_remaining_sec(max_wall_sec: float) -> float:
    elapsed = session_elapsed_sec()
    return max_wall_sec if elapsed is None else max_wall_sec - elapsed


def _job_min_remaining_sec(job: dict[str, Any]) -> float:
    if "min_remaining_sec" in job:
        return max(0.0, float(job["min_remaining_sec"]))
    cmd = [str(x) for x in job.get("cmd", [])]
    return 0.0 if "stage0" in cmd else DEFAULT_MIN_REMAINING_SEC


def _done_utc(rec: object) -> str:
    return str(rec.get("completed_utc", "")) if isinstance(rec, dict) else ""


def _record_completion(
    cfg: AutopilotConfig,
    *,
    job_id: str,
    sha: str,
    completed: dict[str, Any],
    token: str | None,
) -> None:
    completed[job_id] = {"git_sha": sha, "completed_utc": _utc_stamp()}
    for attempt in range(COMPLETE_UPLOAD_RETRIES):
        try:
            remote = _download_completed_ids(cfg.hf_repo, token=token)
        except Exception as exc:  # noqa: BLE001 Retry instead of overwriting peers.
            sys.stderr.write(f"[autopilot] HF completed.json fetch failed: {exc}\n")
            sys.stderr.flush()
        else:
            for key, rec in remote.items():
                if key not in completed or _done_utc(rec) > _done_utc(completed[key]):
                    completed[key] = rec
            ok = _upload_hf_bytes(
                cfg.hf_repo,
                "completed.json",
                json.dumps(completed, indent=2).encode("utf-8"),
                token=token,
            )
            if ok is not False:
                return
        if attempt + 1 < COMPLETE_UPLOAD_RETRIES:
            time.sleep(0.5 * (attempt + 1))


@dataclass(frozen=True)
class _JobOutcome:
    rc: int
    sha: str
    run_name: str
    log_text: str


def _execute_one_job(
    cfg: AutopilotConfig,
    job: dict[str, Any],
    *,
    hw: dict[str, Any],
    token: str | None,
) -> _JobOutcome:
    job_id = str(job["id"])
    cmd = [str(x) for x in job["cmd"]]
    sha = _git_output(cfg.repo_dir, ["rev-parse", "--short", "HEAD"])
    _publish_status(
        cfg,
        token=token,
        status={
            "state": "running",
            "job_id": job_id,
            "git_sha": sha,
            "started_utc": _utc_stamp(),
            "hardware": hw,
        },
        log_text=f"Starting job {job_id} at commit {sha}\n",
    )

    def _hb(tail: str) -> None:
        _upload_hf_bytes(
            cfg.hf_repo,
            "latest.log",
            tail.encode("utf-8", errors="replace"),
            token=token,
        )

    rc, log_text, elapsed = _run_job_subprocess(cmd, cwd=cfg.repo_dir, on_heartbeat=_hb)
    stamp = _utc_stamp()
    run_name = f"{stamp}_{job_id}.log"
    if rc == 0:
        state = "succeeded"
    elif rc == WALL_STOP_EXIT_CODE:
        state = "wall_stopped_requeue"
    else:
        state = "failed_waiting_fix"
    _publish_status(
        cfg,
        token=token,
        status={
            "state": state,
            "job_id": job_id,
            "git_sha": sha,
            "exit_code": rc,
            "elapsed_sec": round(elapsed, 2),
            "finished_utc": stamp,
            "run_log": f"runs/{run_name}",
            "hardware": hw,
        },
        log_text=log_text,
        run_log_name=run_name,
    )
    return _JobOutcome(rc=rc, sha=sha, run_name=run_name, log_text=log_text)


def _try_head_sha(repo_dir: Path) -> str:
    try:
        return _git_output(repo_dir, ["rev-parse", "--short", "HEAD"])
    except (OSError, subprocess.CalledProcessError):
        return ""


def _defer_if_low_time(
    cfg: AutopilotConfig,
    job: dict[str, Any],
    *,
    hw: dict[str, Any],
    token: str | None,
) -> bool:
    remaining = _session_remaining_sec(cfg.max_wall_sec)
    need = _job_min_remaining_sec(job)
    if remaining > 0.0 and remaining >= need:
        return False
    job_id = str(job["id"])
    _publish_status(
        cfg,
        token=token,
        status={
            "state": "wall_stopped_requeue",
            "job_id": job_id,
            "remaining_sec": round(remaining, 1),
            "min_remaining_sec": round(need, 1),
            "finished_utc": _utc_stamp(),
            "hardware": hw,
        },
        log_text=(
            f"Deferring job {job_id}: {remaining:.0f}s left in session, "
            f"need {need:.0f}s.\n"
        ),
    )
    return True


def _next_pending_job(
    cfg: AutopilotConfig, *, completed: dict[str, Any], hw: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    queue = _load_queue(cfg)
    cur_sha = _try_head_sha(cfg.repo_dir)
    for job in queue.get("jobs", []):
        if _job_eligible(job, completed=completed, hw=hw, current_sha=cur_sha):
            return queue, job
    return queue, None


def _resolve_fail_state(
    cfg: AutopilotConfig,
    queue: dict[str, Any],
    *,
    sha: str,
    retries: int,
) -> str | None:
    if retries > cfg.max_retries:
        return "failed_exhausted"
    fixed = _wait_for_git_fix(
        cfg.repo_dir,
        current_sha=sha,
        wait_sec=int(queue.get("retry_wait_sec", cfg.retry_wait_sec)),
        poll_sec=int(queue.get("poll_interval_sec", cfg.poll_sec)),
    )
    return "failed_timeout" if fixed is None else None


def run_autopilot(cfg: AutopilotConfig, *, token: str | None = None) -> int:
    """Execute queued jobs, upload logs to HF, and retry automatically on git fixes."""
    if not os.environ.get(SESSION_START_ENV, "").strip():
        os.environ[SESSION_START_ENV] = repr(time.time())
    hf_tok = token if token is not None else os.environ.get("HF_TOKEN")
    hw = _hardware_summary()
    completed = _download_completed_ids(cfg.hf_repo, token=hf_tok)
    retries = 0
    while True:
        queue, job = _next_pending_job(cfg, completed=completed, hw=hw)
        if job is None:
            _publish_status(
                cfg,
                token=hf_tok,
                status={
                    "state": "idle_complete",
                    "completed_count": len(completed),
                    "finished_utc": _utc_stamp(),
                    "hardware": hw,
                },
                log_text="All eligible jobs in queue completed.\n",
            )
            return 0
        job_id = str(job["id"])
        if _defer_if_low_time(cfg, job, hw=hw, token=hf_tok):
            return WALL_STOP_EXIT_CODE
        out = _execute_one_job(cfg, job, hw=hw, token=hf_tok)
        if out.rc == 0:
            _record_completion(
                cfg, job_id=job_id, sha=out.sha, completed=completed, token=hf_tok
            )
            retries = 0
            _sync_repo_head(cfg.repo_dir)
            continue
        if out.rc == WALL_STOP_EXIT_CODE:
            return WALL_STOP_EXIT_CODE
        retries += 1
        fail_state = _resolve_fail_state(cfg, queue, sha=out.sha, retries=retries)
        if fail_state is not None:
            _publish_status(
                cfg,
                token=hf_tok,
                status={
                    "state": fail_state,
                    "job_id": job_id,
                    "git_sha": out.sha,
                    "exit_code": out.rc,
                    "run_log": f"runs/{out.run_name}",
                    "finished_utc": _utc_stamp(),
                    "hardware": hw,
                },
                log_text=out.log_text,
            )
            return 1


def main(argv: list[str] | None = None) -> int:
    """Run the CLI entry point for the Colab self-healing autopilot."""
    p = argparse.ArgumentParser(prog="python -m jwst_peculiar.tierb.autopilot")
    p.add_argument("--repo-dir", type=Path, default=Path("/content/jwst-peculiar"))
    p.add_argument("--queue-rel", type=str, default=DEFAULT_QUEUE_REL)
    p.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    p.add_argument("--work-dir", type=Path, default=Path("/content/tierb_autopilot"))
    p.add_argument("--retry-wait-sec", type=int, default=DEFAULT_RETRY_WAIT_SEC)
    p.add_argument("--poll-sec", type=int, default=DEFAULT_POLL_SEC)
    args = p.parse_args(argv)
    cfg = AutopilotConfig(
        repo_dir=args.repo_dir,
        queue_rel=args.queue_rel,
        hf_repo=args.hf_repo,
        work_dir=args.work_dir,
        retry_wait_sec=args.retry_wait_sec,
        poll_sec=args.poll_sec,
    )
    return run_autopilot(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
