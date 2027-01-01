"""Provide the Tier B cloud FIFO streamer and atomic checkpoint guard.

This module also includes the Stage 0/1/2 runner.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
from dataclasses import dataclass, replace
from email.message import Message
from functools import lru_cache, partial
import hashlib
from http.cookiejar import DefaultCookiePolicy
import importlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, cast
import urllib.error
import urllib.parse
import urllib.request
import weakref

import huggingface_hub
from huggingface_hub import CommitOperationAdd
from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from safetensors.torch import load_file, save_file
import torch
from typing_extensions import override

from jwst_peculiar.config import written
from jwst_peculiar.tierb.autopilot import (
    MAX_WALL_SECONDS,
    WALL_STOP_EXIT_CODE,
    session_elapsed_sec,
)
from jwst_peculiar.tierb.autopilot import (
    SESSION_START_ENV as SESSION_START_ENV,  # noqa: PLC0414 PEP 484 re-export.
)
from jwst_peculiar.tierb.autopilot import (
    hf_retry as hf_retry,  # noqa: PLC0414 PEP 484 re-export.
)
from jwst_peculiar.tierb.autopilot import (
    is_transient_hf_error as is_transient_hf_error,  # noqa: PLC0414 PEP 484 re-export.
)
from jwst_peculiar.tierb.backbone import (
    BACKBONE_PRESETS,
    EMA_DEFAULT_DECAY,
    NUM_CORE_STREAMS,
    UNUSED_BACKBONE_PREFIXES,
    WIDE_STREAM_ID,
    BackboneConfig,
    FP32MasterEMA,
    JWSTFoundationBackbone,
    PackedBandInputs,
    active_stream_patches,
    apply_d4_transform,
    engine1_total_loss,
    engine1_total_loss_v7,
    migrate_backbone_band_slots,
)
from jwst_peculiar.tierb.eval_ceiling import evaluate_detectability_ceiling
from jwst_peculiar.tierb.harmonize import (
    BAND_REGISTRY,
    ResampleSpec,
    band_optical_meta,
    canonical_surface_brightness,
    pack_sanitized_pair,
    resample_affine_area,
    unpack_sanitized_pair,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator, Sequence

DEFAULT_FIFO_SLOTS = 8
CKPT_INTERVAL_SECONDS = 35.0 * 60.0
UPLOAD_JOIN_TIMEOUT = 900.0
MAX_NONFINITE_STEPS = 4
FP24_REL_BAR = 1e-4
BF16_REL_BAR = 1e-2
SMOKE_SHARDS = 6
SENTINEL_COUNT = 3
PATCH_SIDE = 8
CROSS_ARM_SW_PROB = 0.15
CROSS_ARM_TOTAL_PROB = 0.30
# NIRCam ends at 5 um and m_opt stores ln(wavelength / 2 um).
LOG_NIRCAM_MAX = math.log(5.0 / 2.0)
CEILING_PT_KS_MAX = 0.10
CEILING_ARC_KS_MAX = 0.12
CEILING_NULL_STD_TOL = 0.10
CEILING_SED_AUC_MIN = 0.80
CEILING_WHT_TOL = 1e-2
CEILING_BRIGHT_TOL = 0.05
CEILING_CHROM_MAX = 3.5
CEILING_ART_RHO_MIN = 0.50
CEILING_CLEAN_RHO_MAX = 0.20
CEILING_POS_COS_MIN = 0.95
CEILING_PAIR_BITS_MIN = 4.0
CEILING_ZHULONG_MAX_RANK = 2.0
CEILING_EFF_RATIO_MIN = 0.50
CEILING_RECALL_1PCT_MIN = 0.20
ALL_STAGE0_GATES = frozenset({"0.2", "0.3", "0.4", "0.5"})
OPTIMIZER_CHOICES = ("adamw", "adamw8bit")
_OPT_MOMENT_KEYS = frozenset({"exp_avg", "exp_avg_sq"})


@dataclass(frozen=True)
class TrainOptions:
    """Hold optional runtime controls for Engine 1 training and checkpoint sync."""

    lr: float = 2e-4
    batch_size: int = 2
    grad_accum_steps: int = 1
    sync_dir: Path | None = None
    hf_repo: str | None = None
    batch_iter: Iterator[PackedBandInputs] | None = None
    log_interval: int = 10
    device: torch.device | None = None
    grad_checkpointing: bool = False
    compile_trunk: bool = False
    ckpt_interval_s: float = CKPT_INTERVAL_SECONDS
    compact_ckpt: bool = False
    band_drop_prob: float = 0.0
    band_drop_weight: float = 0.25
    init_weights: Path | None = None
    seed: int | None = None
    manifest_sha256: str = ""
    optim: str = "adamw"
    wht_ph_weight: float = 0.10
    vjepa_dense_weight: float = 0.0


def configure_cuda_runtime() -> None:
    """Enable TF32 and SDPA kernels without ragged benchmark or sm_120 BF16 loss."""
    # PyTorch 2.9+ Inductor forbids mixing legacy allow_tf32 with fp32_precision.
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        if hasattr(torch.backends.cudnn, "fp32_precision"):
            torch.backends.cudnn.fp32_precision = "tf32"
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        # cuBLASLt 13 loses BF16 accuracy in biased layers (pytorch/pytorch#207005).
        if torch.cuda.get_device_capability(0)[0] == 12:  # noqa: PLR2004 Blackwell sm_120.
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        # Ragged band counts change the batch shape every step.
        torch.backends.cudnn.benchmark = False
        for fn_name in (
            "enable_cudnn_sdp",
            "enable_flash_sdp",
            "enable_mem_efficient_sdp",
        ):
            fn = getattr(torch.backends.cuda, fn_name, None)
            if callable(fn):
                fn(True)  # noqa: FBT003 PyTorch SDP toggles take a positional bool.


def resume_seed(seed: int, step: int) -> int:
    """Derive a collision-resistant RNG seed from `(seed, step)`."""
    digest = hashlib.blake2b(f"{seed}:{step}".encode(), digest_size=4).digest()
    return int.from_bytes(digest, "little") % (2**31 - 1)


def step_grad_finite(
    params: Iterable[torch.Tensor],
    opt: torch.optim.Optimizer,
    loss: torch.Tensor,
    *,
    label: str,
) -> float | None:
    """Backpropagate, clip grads, and skip only non-finite gradient errors."""
    loss.backward()  # type: ignore[no-untyped-call]
    try:
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    except RuntimeError as exc:
        if "non-finite" not in str(exc).lower():
            raise
        opt.zero_grad(set_to_none=True)
        sys.stderr.write(f"[{label}] skipped non-finite gradient step\n")
        return None
    opt.step()
    return float(loss.detach())


def _is_permanent_http(exc: BaseException | None) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return (
            400 <= exc.code < 500  # noqa: PLR2004 HTTP 4xx client errors are permanent.
            and exc.code not in {408, 429}
        )
    return isinstance(exc, urllib.error.URLError) and isinstance(
        exc.reason, FileNotFoundError
    )


def move_packed(packed: PackedBandInputs, device: torch.device) -> PackedBandInputs:
    """Move a packed variable-band batch to `device`."""
    nb = device.type == "cuda"
    return packed.map_tensors(lambda t: t.to(device=device, non_blocking=nb))


_SHA256_CACHE_MIN_BYTES = 65_536


@lru_cache(maxsize=256)
def _file_sha256_cached(resolved: str, stat_key: tuple[int, int, int, int]) -> str:
    _ = stat_key
    with Path(resolved).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a local file, caching large files by stat."""
    resolved = path.resolve()
    st = resolved.stat()
    if st.st_size < _SHA256_CACHE_MIN_BYTES:
        with resolved.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()
    return _file_sha256_cached(
        str(resolved), (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
    )


def git_sha() -> str:
    """Return the current git commit SHA (with '-dirty' if modified), or 'unknown'."""
    repo_dir = Path(__file__).parent
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 The git executable is on PATH.
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    sha = proc.stdout.strip()
    try:
        env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],  # noqa: S607 The git executable is on PATH.
            cwd=repo_dir,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return sha
    return f"{sha}-dirty" if dirty.stdout.strip() else sha


def _hf_owner_from_url(url: str) -> str:
    parts = [p for p in urllib.parse.urlparse(url).path.split("/") if p]
    if len(parts) >= 2 and parts[0] in {"datasets", "spaces"}:  # noqa: PLR2004 /datasets/<owner>/...
        return parts[1]
    return parts[0] if parts else ""


def _hf_token_for_url(url: str) -> str | None:
    ext_user = os.environ.get("HF_TOKEN_EXT_USER", "").strip()
    ext_tok = os.environ.get("HF_TOKEN_EXT")
    if ext_user and ext_tok and _hf_owner_from_url(url) == ext_user:
        return ext_tok
    return os.environ.get("HF_TOKEN")


def hf_token_for_repo(repo_id: str) -> str | None:
    """Return the Hugging Face token matching `repo_id`'s owner namespace."""
    return _hf_token_for_url(f"https://huggingface.co/{repo_id.strip('/')}/")


class _NoNetrcSession(requests.Session):
    """HTTP session that keeps proxy settings while blocking .netrc credential leaks."""

    @override
    def prepare_request(self, request: requests.Request) -> requests.PreparedRequest:
        saved = self.trust_env
        self.trust_env = False
        try:
            return super().prepare_request(request)
        finally:
            self.trust_env = saved

    @override
    def rebuild_auth(
        self, prepared_request: requests.PreparedRequest, response: requests.Response
    ) -> None:
        headers = prepared_request.headers
        if (
            "Authorization" in headers
            and response.request.url is not None
            and prepared_request.url is not None
            and self.should_strip_auth(response.request.url, prepared_request.url)
        ):
            del headers["Authorization"]


class _SessionBox:
    __slots__ = ("__weakref__", "session")

    def __init__(self, session: requests.Session) -> None:
        self.session = session


_DOWNLOAD_TLS = threading.local()
_SESS_LOCK = threading.Lock()
_ALL_SESSIONS: set[requests.Session] = set()
_HTTP_TIMEOUT = (15, 60)


def _reap_session(sess: requests.Session) -> None:
    with _SESS_LOCK:
        _ALL_SESSIONS.discard(sess)
    with contextlib.suppress(Exception):
        sess.close()


@atexit.register
def _close_all_download_sessions() -> None:
    with _SESS_LOCK:
        live = list(_ALL_SESSIONS)
        _ALL_SESSIONS.clear()
    for sess in live:
        with contextlib.suppress(Exception):
            sess.close()


def _download_session() -> requests.Session:
    box = cast("_SessionBox | None", getattr(_DOWNLOAD_TLS, "box", None))
    if box is None:
        sess = _NoNetrcSession()
        sess.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"User-Agent": "jwst-tierb/1.0"})
        box = _SessionBox(sess)
        with _SESS_LOCK:
            _ALL_SESSIONS.add(sess)
        weakref.finalize(box, _reap_session, sess)
        _DOWNLOAD_TLS.box = box
    return box.session


def _fetch_file_url(
    req: urllib.request.Request, tmp: Path, *, stop: threading.Event | None
) -> str | None:
    with (
        urllib.request.urlopen(req, timeout=120) as resp,  # noqa: S310 Validated file scheme.
        tmp.open("wb") as out,
    ):
        while chunk := resp.read(1024 * 1024):
            if stop is not None and stop.is_set():
                msg = "Download stopped"
                raise InterruptedError(msg)
            out.write(chunk)
        return cast("str | None", resp.headers.get("Content-Length"))


def _fetch_http_url(
    req: urllib.request.Request, tmp: Path, *, stop: threading.Event | None
) -> tuple[str | None, str | None]:
    url = req.full_url
    hdrs = dict(req.header_items())
    hdrs["Accept-Encoding"] = "identity"
    auth = req.unredirected_hdrs.get("Authorization")
    if auth:
        hdrs["Authorization"] = auth
    try:
        with _download_session().get(
            url, headers=hdrs, stream=True, timeout=_HTTP_TIMEOUT
        ) as resp:
            resp.raise_for_status()
            expected = resp.headers.get("Content-Length")
            encoding = resp.headers.get("Content-Encoding")
            with tmp.open("wb") as out:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if stop is not None and stop.is_set():
                        msg = "Download stopped"
                        raise InterruptedError(msg)
                    if chunk:
                        out.write(chunk)
    except requests.HTTPError as exc:
        code = exc.response.status_code if exc.response is not None else 500
        raise urllib.error.HTTPError(url, code, str(exc), Message(), None) from exc
    except requests.RequestException as exc:
        raise OSError(str(exc)) from exc
    return expected, encoding


def _parse_content_length(expected: str | None) -> int | None:
    if expected is None:
        return None
    parts = [p.strip() for p in expected.split(",") if p.strip()]
    if not parts:
        return None
    if len(set(parts)) > 1:
        msg = f"Conflicting Content-Length header: {expected!r}"
        raise OSError(msg)
    try:
        size = int(parts[0])
    except ValueError:
        return None
    return size if size >= 0 else None


def _fetch_once(
    req: urllib.request.Request,
    tmp: Path,
    dst: Path,
    *,
    stop: threading.Event | None = None,
) -> None:
    if stop is not None and stop.is_set():
        msg = "Download stopped"
        raise InterruptedError(msg)
    scheme = urllib.parse.urlparse(req.full_url).scheme
    if scheme == "file":
        expected = _fetch_file_url(req, tmp, stop=stop)
        encoding = None
    else:
        expected, encoding = _fetch_http_url(req, tmp, stop=stop)
    if (encoding or "").strip().lower() in {"", "identity"}:
        exp_size = _parse_content_length(expected)
        if exp_size is not None:
            got_size = tmp.stat().st_size
            if got_size != exp_size:
                msg = f"Shard download size mismatch: {got_size} != {exp_size}"
                raise OSError(msg)
    tmp.replace(dst)


def _wait_retry(attempt: int, stop: threading.Event | None) -> bool:
    delay = min(60.0, 2.0 ** (attempt + 1))
    if stop is not None:
        return stop.wait(delay)
    time.sleep(delay)
    return False


def _build_download_request(url: str) -> urllib.request.Request:
    if urllib.parse.urlparse(url).scheme not in {"http", "https", "file"}:
        msg = f"Unsupported shard URL scheme: {url!r}"
        raise ValueError(msg)
    req = urllib.request.Request(  # noqa: S310 URL scheme validated above.
        url, headers={"User-Agent": "jwst-tierb/1.0"}
    )
    if url.startswith("https://huggingface.co/"):
        tok = _hf_token_for_url(url)
        if tok:
            req.add_unredirected_header("Authorization", f"Bearer {tok}")
    return req


def download_file(url: str, dst: Path, *, stop: threading.Event | None = None) -> None:
    """Download `url` atomically to `dst` with retries and Content-Length checks."""
    req = _build_download_request(url)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(8):
        try:
            _fetch_once(req, tmp, dst, stop=stop)
        except InterruptedError:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            if stop is not None and stop.is_set():
                return
            raise
        except BaseException:
            exc = sys.exc_info()[1]
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            if (
                attempt == 7  # noqa: PLR2004 Transient IO retries up to 8 times (~3 min).
                or not isinstance(exc, OSError)
                or _is_permanent_http(exc)
            ):
                raise
            if _wait_retry(attempt, stop):
                return
        else:
            return


def bf16_autocast(device: torch.device) -> torch.amp.autocast:
    """Return a CUDA BF16 autocast context, excluding emulated BF16 (e.g. T4)."""
    return torch.amp.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=(
            device.type == "cuda"
            and bool(torch.cuda.is_bf16_supported(including_emulation=False))
        ),
    )


def safe_symlink(src: Path, dst: Path) -> None:
    """Replace an existing symlink or file at `dst` with a symlink to `src`."""
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def _prune_xet_and_fifo(work_dir: Path) -> None:
    xet_dirs = [
        *(Path(v) for k in ("HF_XET_CACHE",) if (v := os.environ.get(k))),
        *(Path(v) / "xet" for k in ("HF_HOME",) if (v := os.environ.get(k))),
        Path.home() / ".cache" / "huggingface" / "xet",
        work_dir / "phys_repo" / ".cache",
    ]
    for cache_dir in dict.fromkeys(xet_dirs):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)
    for fp in work_dir.glob("fifo_*"):
        shutil.rmtree(fp, ignore_errors=True)


def _prune_stale_run_caches(work_dir: Path, active_run_dir: Path | None) -> None:
    runs_dir = work_dir / "runs"
    if not runs_dir.is_dir():
        return
    active_res = active_run_dir.resolve() if active_run_dir is not None else None
    for run_sub in runs_dir.iterdir():
        if not run_sub.is_dir():
            continue
        if active_res is not None and run_sub.resolve() == active_res:
            continue
        for pat in ("fifo_*", "phys_merged"):
            for stale in run_sub.glob(pat):
                shutil.rmtree(stale, ignore_errors=True)


def ensure_disk_headroom(
    work_dir: Path,
    *,
    min_free_gb: float = 45.0,
    active_run_dir: Path | None = None,
    label: str = "DISK",
) -> float:
    """Prune transient caches when free disk drops below `min_free_gb`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(work_dir).free / 1e9
    if free_gb >= min_free_gb:
        return free_gb
    _prune_xet_and_fifo(work_dir)
    _prune_stale_run_caches(work_dir, active_run_dir)
    free_after = shutil.disk_usage(work_dir).free / 1e9
    inductor_dir = work_dir / "inductor_cache"
    if free_after < 20.0 and inductor_dir.is_dir():  # noqa: PLR2004 Acute pressure only.
        shutil.rmtree(inductor_dir, ignore_errors=True)
        free_after = shutil.disk_usage(work_dir).free / 1e9
    sys.stderr.write(
        f"[{label}] Pruned caches: free {free_gb:.1f} -> {free_after:.1f} GiB\n"
    )
    sys.stderr.flush()
    return free_after


def download_hf_file(
    hf_repo: str,
    filename: str,
    *,
    repo_type: str = "model",
    force_download: bool = False,
) -> Path | None:
    """Download one file from an HF repo, returning None when absent."""
    token = hf_token_for_repo(hf_repo)
    try:
        return Path(
            hf_retry(
                lambda: huggingface_hub.hf_hub_download(
                    repo_id=hf_repo,
                    filename=filename,
                    repo_type=repo_type,
                    token=token,
                    force_download=force_download,
                ),
                label=f"hf_download:{filename}",
            )
        )
    except RemoteEntryNotFoundError:
        return None


def upload_hf_files(
    hf_repo: str | None,
    paths: Sequence[Path],
    *,
    squash_message: str | None = None,
) -> None:
    """Create a private HF model repo if needed and upload files in one commit."""
    if not hf_repo or not paths:
        return
    ops: list[CommitOperationAdd] = []
    for fp in paths:
        if not fp.exists():
            msg = f"Expected output artifact is missing: {fp}"
            raise FileNotFoundError(msg)
        ops.append(CommitOperationAdd(path_in_repo=fp.name, path_or_fileobj=str(fp)))
    api = huggingface_hub.HfApi(token=hf_token_for_repo(hf_repo))
    hf_retry(
        lambda: api.create_repo(
            repo_id=hf_repo, repo_type="model", private=True, exist_ok=True
        ),
        label="hf_create_repo",
    )
    hf_retry(
        lambda: api.create_commit(
            repo_id=hf_repo,
            repo_type="model",
            operations=ops,
            commit_message=f"Upload {', '.join(fp.name for fp in paths)}",
        ),
        label="hf_upload_files",
    )
    if squash_message is not None:
        try:
            hf_retry(
                lambda: api.super_squash_history(
                    repo_id=hf_repo,
                    repo_type="model",
                    commit_message=squash_message,
                ),
                label="hf_squash_history",
            )
        except Exception as exc:  # noqa: BLE001 Non-fatal squash failure must not abort upload.
            sys.stderr.write(
                f"[tierb.cloud] WARNING: super_squash_history failed for {hf_repo}: "
                f"{exc}\n"
            )
            sys.stderr.flush()


FifoItem = tuple[Path, bool] | BaseException | None


def put_stop_aware(
    buf: queue.Queue[Any],
    stop: threading.Event,
    item: Any,  # noqa: ANN401 Generic bounded-queue helper shared with harvest.
) -> bool:
    """Enqueue `item` while polling `stop` so cancelled producers exit promptly."""
    while not stop.is_set():
        try:
            buf.put(item, timeout=0.2)
        except queue.Full:
            continue
        else:
            return True
    return False


def drain_queue(
    buf: queue.Queue[Any],
    *,
    on_item: Callable[[Any], None] | None = None,
) -> None:
    """Drain all queued items without blocking, invoking `on_item` on each."""
    while True:
        try:
            rem = buf.get_nowait()
        except queue.Empty:
            break
        if on_item is not None:
            on_item(rem)


def _unlink_fifo_item(item: Any) -> None:  # noqa: ANN401 Queue drain callback.
    if isinstance(item, tuple) and len(item) == 2:  # noqa: PLR2004 (Path, should_unlink).
        path, should_unlink = item
        if should_unlink and isinstance(path, Path):
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)


def local_file_url_path(url: str) -> Path | None:
    """Return the local Path for a `file://` URL (supporting Windows UNC), else None."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "file":
        return None
    raw_path = urllib.request.url2pathname(parsed.path)
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        raw_path = f"//{parsed.netloc}{raw_path}"
    return Path(raw_path)


def url_basename(url: str) -> str:
    """Return the basename of a local `file://` or remote HTTP(S) URL."""
    local_p = local_file_url_path(url)
    if local_p is not None:
        return local_p.name
    return urllib.parse.unquote(urllib.parse.urlsplit(url).path).rsplit("/", 1)[-1]


def _resolve_local_shard(url: str) -> Path | None:
    local_p = local_file_url_path(url)
    if local_p is None:
        return None
    if not local_p.is_file():
        msg = f"Local shard file does not exist: {local_p}"
        raise FileNotFoundError(msg)
    return local_p


def get_stop_aware(
    buf: queue.Queue[Any], stop: threading.Event, worker: threading.Thread
) -> tuple[bool, Any]:
    """Dequeue one item while polling `stop` and worker liveness to prevent hangs."""
    while not stop.is_set():
        try:
            return True, buf.get(timeout=0.2)
        except queue.Empty:
            if not worker.is_alive() and buf.empty():
                return False, None
    return False, None


class _LinkedStop(threading.Event):
    def __init__(self, parent: threading.Event | None) -> None:
        super().__init__()
        self._parent = parent

    @override
    def is_set(self) -> bool:
        return super().is_set() or (self._parent is not None and self._parent.is_set())

    @override
    def wait(self, timeout: float | None = None) -> bool:
        if self._parent is None:
            return super().wait(timeout)
        end = None if timeout is None else time.monotonic() + timeout
        while not self.is_set():
            rem = 0.05 if end is None else min(0.05, end - time.monotonic())
            if rem <= 0.0:
                return self.is_set()
            super().wait(rem)
        return True


def _fifo_produce_one(
    seq: int,
    name_url: tuple[str, str],
    *,
    io_cfg: tuple[Path, Callable[[str, Path], None], bool],
    state: tuple[queue.Queue[FifoItem], threading.Event],
) -> bool:
    fifo_dir, fetch, zero_copy_file = io_cfg
    buf, stop = state
    name, url = name_url
    if zero_copy_file:
        local_p = _resolve_local_shard(url)
        if local_p is not None:
            return put_stop_aware(buf, stop, (local_p, False))
    dst = fifo_dir / f"{seq:08d}_{Path(name).name}"
    fetch(url, dst)
    if stop.is_set() or not put_stop_aware(buf, stop, (dst, True)):
        with contextlib.suppress(OSError):
            dst.unlink(missing_ok=True)
        return False
    return True


def _fifo_producer(
    shard_urls: list[tuple[str, str]],
    *,
    fifo_dir: Path,
    fetch: Callable[[str, Path], None],
    zero_copy_file: bool,
    state: tuple[queue.Queue[FifoItem], threading.Event],
) -> None:
    buf, stop = state
    io_cfg = (fifo_dir, fetch, zero_copy_file)
    try:
        for seq, name_url in enumerate(shard_urls):
            if stop.is_set():
                break
            if not _fifo_produce_one(seq, name_url, io_cfg=io_cfg, state=state):
                break
    except InterruptedError:
        if not stop.is_set():
            put_stop_aware(buf, stop, sys.exc_info()[1])
    except BaseException as exc:  # noqa: BLE001 Propagate the worker failure.
        put_stop_aware(buf, stop, exc)
    finally:
        if (
            box := cast("_SessionBox | None", getattr(_DOWNLOAD_TLS, "box", None))
        ) is not None:
            _DOWNLOAD_TLS.box = None
            _reap_session(box.session)
        put_stop_aware(buf, stop, None)


def stream_shards_fifo(
    shard_urls: list[tuple[str, str]],
    *,
    fifo_dir: Path,
    max_slots: int = DEFAULT_FIFO_SLOTS,
    downloader: Callable[[str, Path], None] | None = None,
    stop: threading.Event | None = None,
) -> Generator[Path, None, None]:
    """Stream shards via a bounded FIFO, unlinking downloaded copies after yield."""
    local_stop: threading.Event = _LinkedStop(stop)
    if local_stop.is_set():
        return
    fifo_dir.mkdir(parents=True, exist_ok=True)
    buf: queue.Queue[FifoItem] = queue.Queue(maxsize=max_slots)
    fetch = (
        partial(download_file, stop=local_stop) if downloader is None else downloader
    )
    worker = threading.Thread(
        target=_fifo_producer,
        args=(shard_urls,),
        kwargs={
            "fifo_dir": fifo_dir,
            "fetch": fetch,
            "zero_copy_file": downloader is None,
            "state": (buf, local_stop),
        },
        daemon=True,
    )
    worker.start()
    try:
        while (res := get_stop_aware(buf, local_stop, worker))[0] and (
            res[1] is not None
        ):
            item = res[1]
            if isinstance(item, BaseException):
                raise item
            path, should_unlink = item
            try:
                yield path
            finally:
                if should_unlink:
                    with contextlib.suppress(OSError):
                        path.unlink(missing_ok=True)
    finally:
        local_stop.set()
        drain_queue(buf, on_item=_unlink_fifo_item)
        worker.join(timeout=5.0)
        if worker.is_alive():
            sys.stderr.write(
                f"[tierb.cloud] WARNING: FIFO producer still active for {fifo_dir} "
                "after 5.0s join timeout\n"
            )
            sys.stderr.flush()
        drain_queue(buf, on_item=_unlink_fifo_item)


def _session_start_monotonic(now_mono: float) -> float:
    elapsed = session_elapsed_sec(warn_prefix="cloud")
    return now_mono if elapsed is None else now_mono - elapsed


class AtomicCheckpointSyncer:
    """Manage atomic local checkpoint staging and asynchronous remote backup.

    A mandatory join waits for uploads before unassign.
    """

    def __init__(
        self,
        local_dir: Path,
        *,
        sync_fn: Callable[[Path], None] | None = None,
        interval_s: float = CKPT_INTERVAL_SECONDS,
        max_wall_s: float = MAX_WALL_SECONDS,
    ) -> None:
        self.local_dir = local_dir
        self.sync_fn = sync_fn
        self.interval_s = interval_s
        self.max_wall_s = max_wall_s
        now_mono = time.monotonic()
        self.t_start = _session_start_monotonic(now_mono)
        self.t_last_ckpt = now_mono
        self._thread: threading.Thread | None = None
        self._sync_error: BaseException | None = None
        self._consecutive_failures = 0

    def should_checkpoint(self) -> bool:
        """Return True when the checkpoint interval has elapsed."""
        return (time.monotonic() - self.t_last_ckpt) >= self.interval_s

    def wall_expired(self) -> bool:
        """Return True when the 11.0-hour exit ceiling is reached."""
        return (time.monotonic() - self.t_start) >= self.max_wall_s

    def _run_sync(self, dst: Path) -> None:
        if self.sync_fn is None:
            return
        try:
            self.sync_fn(dst)
        except BaseException as exc:  # noqa: BLE001 Re-raise sync errors on join.
            self._sync_error = exc
        else:
            self._consecutive_failures = 0

    def save_atomic(self, writer: Callable[[Path], None]) -> Path:
        """Write a temporary checkpoint, replace the latest atomically, and sync."""
        self.local_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.local_dir / f"ckpt_latest.{os.getpid()}.{threading.get_ident()}.tmp"
        dst = self.local_dir / "ckpt_latest.pt"
        try:
            writer(tmp)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
        try:
            self.wait_sync()
        except Exception as exc:
            if self._thread is not None or _is_permanent_sync_error(exc):
                # Keep the fresh local checkpoint before surfacing the error.
                _preserve_failed_replace(tmp, dst)
                raise
            self._consecutive_failures += 1
            if self._consecutive_failures > 2:  # noqa: PLR2004 Fail after 3 consecutive sync errors.
                _preserve_failed_replace(tmp, dst)
                raise
            sys.stderr.write(
                f"[tierb.cloud] previous sync failed "
                f"({self._consecutive_failures}/3): {exc}\n"
            )
            sys.stderr.flush()
        _preserve_failed_replace(tmp, dst, raise_on_error=True)
        self.t_last_ckpt = time.monotonic()
        if self.sync_fn is not None:
            self._sync_error = None
            self._thread = threading.Thread(
                target=self._run_sync, args=(dst,), daemon=True
            )
            self._thread.start()
        return dst

    def wait_sync(self, timeout_s: float = UPLOAD_JOIN_TIMEOUT) -> None:
        """Join any in-flight background checkpoint upload before runtime.unassign()."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout_s)
            if thread.is_alive():
                msg = f"Background checkpoint sync timed out after {timeout_s:.1f}s."
                raise TimeoutError(msg)
            self._thread = None
        if self._sync_error is not None:
            err = self._sync_error
            self._sync_error = None
            raise err


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    for stale in dst.parent.glob(f"{dst.stem}.part-*{dst.suffix}"):
        with contextlib.suppress(OSError):
            stale.unlink(missing_ok=True)
    with written(dst) as tmp:
        shutil.copy2(src, tmp)


class _PermanentSyncError(RuntimeError):
    """Non-transient checkpoint sync failure that must halt training immediately."""


def _is_permanent_sync_error(exc: BaseException) -> bool:
    if isinstance(exc, _PermanentSyncError):
        return True
    if isinstance(exc, HfHubHTTPError):
        code = exc.response.status_code
        return code in {401, 403} or (
            code == 400 and "storage limit" in str(exc).lower()  # noqa: PLR2004 HTTP 400 quota error.
        )
    return False


def _preserve_failed_replace(
    tmp: Path, dst: Path, *, raise_on_error: bool = False
) -> None:
    try:
        tmp.replace(dst)
    except OSError as replace_exc:
        rec = dst.with_name(
            f"{dst.stem}.recovery.{os.getpid()}.{threading.get_ident()}{dst.suffix}"
        )
        try:
            tmp.replace(rec)
            sys.stderr.write(
                f"[tierb.cloud] WARNING: could not replace {dst} ({replace_exc}); "
                f"preserved checkpoint at {rec}\n"
            )
        except OSError as rec_exc:
            sys.stderr.write(
                f"[tierb.cloud] WARNING: could not replace {dst} ({replace_exc}) "
                f"or preserve {tmp} at {rec} ({rec_exc})\n"
            )
        sys.stderr.flush()
        if raise_on_error:
            raise


def _remote_ckpt_step(hf_repo: str, token: str | None) -> int | None:
    try:
        meta_path = Path(
            hf_retry(
                lambda: huggingface_hub.hf_hub_download(
                    repo_id=hf_repo,
                    filename="ckpt_step.json",
                    repo_type="model",
                    token=token,
                    force_download=True,
                ),
                label="hf_ckpt_step",
            )
        )
    except RemoteEntryNotFoundError:
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return int(data["step"]) if isinstance(data, dict) and "step" in data else None
    except (ValueError, TypeError):
        return None


def _upload_to_hf(src: Path, hf_repo: str, created: set[str]) -> None:
    token = hf_token_for_repo(hf_repo)
    api = huggingface_hub.HfApi(token=token)
    if hf_repo not in created:
        hf_retry(
            lambda: api.create_repo(
                repo_id=hf_repo, repo_type="model", private=True, exist_ok=True
            ),
            label="hf_create_repo",
        )
        created.add(hf_repo)
    local_step = (
        _ckpt_step(src) if src.name == "ckpt_latest.pt" and src.is_file() else -1
    )
    if local_step >= 0:
        remote_step = _remote_ckpt_step(hf_repo, token)
        if remote_step is not None and remote_step > local_step:
            msg = (
                f"Refusing to overwrite {hf_repo} step {remote_step} with older "
                f"local step {local_step}."
            )
            raise _PermanentSyncError(msg)
        step_bytes = json.dumps({"step": local_step}).encode("utf-8")
        hf_retry(
            lambda: api.create_commit(
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"Checkpoint step {local_step}",
                operations=[
                    CommitOperationAdd(path_in_repo=src.name, path_or_fileobj=str(src)),
                    CommitOperationAdd(
                        path_in_repo="ckpt_step.json", path_or_fileobj=step_bytes
                    ),
                ],
            ),
            label="hf_ckpt_commit",
        )
    else:
        hf_retry(
            lambda: api.upload_file(
                path_or_fileobj=str(src),
                path_in_repo=src.name,
                repo_id=hf_repo,
                repo_type="model",
            ),
            label=f"hf_upload:{src.name}",
        )
    if src.name == "ckpt_latest.pt":
        try:
            hf_retry(
                lambda: api.super_squash_history(
                    repo_id=hf_repo,
                    repo_type="model",
                    commit_message="Squash rolling checkpoint LFS history",
                ),
                label="hf_squash_ckpt",
            )
        except Exception as exc:  # noqa: BLE001 Non-fatal squash failure must still be visible.
            sys.stderr.write(
                f"[tierb.cloud] WARNING: super_squash_history failed for {hf_repo}: "
                f"{exc}\n"
            )
            sys.stderr.flush()


def _run_remote_targets(targets: list[tuple[str, Callable[[], None]]]) -> None:
    errs: list[Exception] = []
    perm_err: _PermanentSyncError | None = None
    for label, fn in targets:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 Try every backup target before raising.
            sys.stderr.write(f"[tierb.cloud] {label} sync failed: {exc}\n")
            sys.stderr.flush()
            if isinstance(exc, _PermanentSyncError) and perm_err is None:
                perm_err = exc
            errs.append(exc)
    if perm_err is not None:
        raise perm_err
    if len(errs) == len(targets):
        raise errs[0]


def _make_remote_sync_fn(
    sync_dir: Path | None, hf_repo: str | None
) -> Callable[[Path], None] | None:
    if sync_dir is None and hf_repo is None:
        return None
    created: set[str] = set()

    def _sync(src: Path) -> None:
        targets: list[tuple[str, Callable[[], None]]] = []
        if sync_dir is not None:
            targets.append(("Drive", partial(_atomic_copy, src, sync_dir / src.name)))
        if hf_repo is not None:
            targets.append(("HF", partial(_upload_to_hf, src, hf_repo, created)))
        _run_remote_targets(targets)

    return _sync


def _ckpt_step(path: Path) -> int:
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except OSError:
        raise
    except Exception as exc:  # noqa: BLE001 Corrupt candidate loses to any valid checkpoint.
        sys.stderr.write(f"[tierb.cloud] ignoring corrupt checkpoint {path}: {exc}\n")
        sys.stderr.flush()
        return -1
    return int(raw.get("step", -1)) if isinstance(raw, dict) else -1


def _hf_restore_candidate(hf_repo: str, local_step: int) -> Path | None:
    token = hf_token_for_repo(hf_repo)
    hf_retry(
        lambda: huggingface_hub.HfApi(token=token).create_repo(
            repo_id=hf_repo, repo_type="model", private=True, exist_ok=True
        ),
        label="hf_restore_create_repo",
    )
    if local_step >= 0:
        remote_step = _remote_ckpt_step(hf_repo, token)
        if remote_step is not None and remote_step <= local_step:
            return None
    with contextlib.suppress(RemoteEntryNotFoundError):
        return Path(
            hf_retry(
                lambda: huggingface_hub.hf_hub_download(
                    repo_id=hf_repo,
                    filename="ckpt_latest.pt",
                    repo_type="model",
                    token=token,
                    force_download=True,
                ),
                label="hf_restore_ckpt",
            )
        )
    return None


def _safe_remote_candidate(
    label: str, fetch: Callable[[], Path | None], local_step: int
) -> tuple[int, Path] | None:
    try:
        path = fetch()
        if path is None:
            return None
        return _ckpt_step(path), path
    except Exception as exc:
        if local_step < 0:
            raise
        sys.stderr.write(
            f"[tierb.cloud] WARNING: ignoring {label} restore error ({exc}). "
            f"Keeping local step {local_step}.\n"
        )
        return None


def _restore_checkpoint_from_sync(
    local_dir: Path, sync_dir: Path | None, hf_repo: str | None = None
) -> None:
    local_ckpt = local_dir / "ckpt_latest.pt"
    local_step = _ckpt_step(local_ckpt) if local_ckpt.exists() else -1
    candidates: list[tuple[int, Path]] = (
        [(local_step, local_ckpt)] if local_step >= 0 else []
    )
    sources: list[tuple[str, Callable[[], Path | None]]] = []
    if sync_dir is not None:
        drive_ckpt = sync_dir / "ckpt_latest.pt"
        sources.append(("Drive", lambda: drive_ckpt if drive_ckpt.exists() else None))
    if hf_repo is not None:
        sources.append(("Hub", partial(_hf_restore_candidate, hf_repo, local_step)))
    for label, fetch in sources:
        cand = _safe_remote_candidate(label, fetch, local_step)
        if cand is not None:
            candidates.append(cand)
    if not candidates:
        return
    best_step, newest = max(candidates, key=lambda item: item[0])
    if best_step < 0:
        msg = "All remote checkpoints are corrupt or unreadable."
        raise RuntimeError(msg)
    if newest != local_ckpt:
        _atomic_copy(newest, local_ckpt)


def safe_colab_unassign() -> None:
    """Release the hosted Colab runtime when available."""
    try:
        from google.colab import (  # type: ignore[import-not-found]  # noqa: PLC0415 Colab runtime is optional.
            runtime,
        )

        runtime.unassign()
    except (ImportError, AttributeError, RuntimeError):
        pass


def export_inference_safetensors(
    model: JWSTFoundationBackbone,
    dst: Path,
    *,
    preset: str,
    seed: int | None = None,
    manifest_sha256: str = "",
) -> Path:
    """Export a BF16 inference-only safetensors milestone for HF PRO and laptop sync."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    drop_heads = model.cfg.stem_version == "v7"
    tensors = {
        k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        for k, v in model.state_dict().items()
        if not (drop_heads and k.startswith(UNUSED_BACKBONE_PREFIXES))
    }
    meta = {
        "flux_unit": "nJy",
        "preset": preset,
        "stem_version": model.cfg.stem_version,
        "patch_size_core": str(model.cfg.patch_size_core),
    }
    if seed is not None:
        meta["seed"] = str(seed)
    if manifest_sha256:
        meta["manifest_sha256"] = manifest_sha256
    with written(dst) as tmp:
        save_file(tensors, str(tmp), metadata=meta)
    return dst


def _max_rel_err(
    rec: np.ndarray[Any, Any], ref: np.ndarray[Any, Any], floor: float
) -> float:
    return float(np.max(np.abs(rec - ref) / np.maximum(np.abs(ref), floor)))


def _codec_report(
    cut: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]],
    rec: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]],
) -> dict[str, Any]:
    cut_f, cut_w = cut
    rec_f, rec_w = rec
    ok = rec_w > 0.0
    rel_f = _max_rel_err(rec_f[ok], cut_f[ok], 1e-6)
    rel_w = _max_rel_err(rec_w[ok], cut_w[ok], 1e-12)
    masked = cut_w == 0.0
    bad = int((~np.isfinite(rec_f)).sum() + (~np.isfinite(rec_w)).sum())
    sentinel_ok = (
        int(masked.sum()) >= SENTINEL_COUNT
        and bool(np.all(rec_w[masked] == 0.0))
        and bool(np.all(rec_f[masked] == 0.0))
    )
    passed = rel_f < FP24_REL_BAR and rel_w < BF16_REL_BAR and bad == 0 and sentinel_ok
    return {
        "fp24_max_rel_err": rel_f,
        "bf16_wht_max_rel_err": rel_w,
        "non_finite_count": bad,
        "sentinel_masked_ok": sentinel_ok,
        "pass": passed,
    }


def _smoke_harmonize_codec() -> dict[str, Any]:
    raw_f = np.random.default_rng(7).normal(0.0, 2.0, (96, 96)).astype(np.float32)
    raw_w = np.full((96, 96), 4.0, dtype=np.float32)
    raw_f[48, 48], raw_f[48, 49], raw_w[48, 50] = np.nan, np.inf, 0.0
    f_ref, w_ref = canonical_surface_brightness(
        raw_f, raw_w, unit="mjy/sr", pix_area_arcsec2=0.03**2
    )
    spec = ResampleSpec(src_pix_arcsec=0.03, dst_pix_arcsec=0.03, dst_size=64)
    cut_f, cut_w, _ = resample_affine_area(f_ref, w_ref, spec)
    rec_f, rec_w = unpack_sanitized_pair(pack_sanitized_pair(cut_f, cut_w))
    return _codec_report((cut_f, cut_w), (rec_f, rec_w))


def _copy_local_shard(url: str, dst: Path) -> None:
    dst.write_bytes(Path(url).read_bytes())


def _smoke_fifo_streamer(work_dir: Path) -> dict[str, Any]:
    src_dir, fifo_dir = work_dir / "src_shards", work_dir / "fifo"
    src_dir.mkdir(parents=True, exist_ok=True)
    urls: list[tuple[str, str]] = []
    for idx in range(SMOKE_SHARDS):
        p = src_dir / f"shard_{idx:03d}.bin"
        p.write_bytes(bytes([idx]) * 4096)
        urls.append((p.name, str(p)))
    seen, max_live = 0, 0
    for shard in stream_shards_fifo(
        urls, fifo_dir=fifo_dir, max_slots=2, downloader=_copy_local_shard
    ):
        if shard.exists():
            seen += 1
        max_live = max(max_live, len(list(fifo_dir.glob("*.bin"))))
    leftover = len(list(fifo_dir.glob("*.bin")))
    return {
        "shards_streamed": seen,
        "max_live_slots": max_live,
        "leftover_files": leftover,
        "pass": seen == SMOKE_SHARDS and leftover == 0,
    }


def _make_dummy_packed(
    device: torch.device, *, d4_k: int = 0, batch_size: int = 2
) -> PackedBandInputs:
    n_valid = batch_size * 3
    flux = apply_d4_transform(torch.randn((n_valid, 64, 64), device=device) * 4.0, d4_k)
    wht = apply_d4_transform(torch.ones((n_valid, 64, 64), device=device) * 2.0, d4_k)
    meta_np = np.stack(
        [
            band_optical_meta("f115w", pix_arcsec=0.03, sigma_med=0.7, is_wide=False),
            band_optical_meta("f444w", pix_arcsec=0.03, sigma_med=0.7, is_wide=False),
            band_optical_meta("f444w", pix_arcsec=0.09, sigma_med=0.7, is_wide=True),
        ]
        * batch_size,
        axis=0,
    )
    meta = torch.from_numpy(meta_np).to(device=device)
    b_idx = torch.arange(batch_size, device=device).repeat_interleave(3)
    s_id = torch.tensor([0, 1, 2] * batch_size, device=device)
    slot = torch.tensor([0, 1, 1] * batch_size, device=device)
    return PackedBandInputs(flux, wht, meta, b_idx, s_id, slot, batch_size)


def _expand_stream_pix_mask(
    sp_mask: torch.Tensor, stream_id: int, *, cfg: BackboneConfig
) -> torch.Tensor:
    start, n_tok, side, patch_px = cfg.stream_layout(stream_id)
    patch = sp_mask[:, start : start + n_tok].view(-1, side, side)
    expanded = patch.repeat_interleave(patch_px, dim=1).repeat_interleave(
        patch_px, dim=2
    )
    return expanded.to(dtype=torch.float32)


def _select_recon_stream(
    s_packed: PackedBandInputs, packed: PackedBandInputs
) -> tuple[int, torch.Tensor]:
    present = [sid for sid in (0, 1, 2) if bool((s_packed.stream_id == sid).any())]
    if not present:
        return 0, torch.empty(0, device=packed.stream_id.device, dtype=torch.long)
    sid = present[int(torch.randint(len(present), ()).item())]
    keep_b = torch.unique(s_packed.batch_idx[s_packed.stream_id == sid])
    mask = (packed.stream_id == sid) & torch.isin(packed.batch_idx, keep_b)
    return sid, torch.nonzero(mask, as_tuple=False).flatten()


def _sample_block_grid(
    bsz: int, device: torch.device, *, n_blocks: int = 2, side: int = PATCH_SIDE
) -> torch.Tensor:
    grid = torch.zeros((bsz, side, side), device=device, dtype=torch.bool)
    lo = max(2, side * 3 // 8)
    hi = max(lo + 1, side * 6 // 8)
    for _ in range(n_blocks):
        h = int(torch.randint(lo, hi, ()).item())
        w = int(torch.randint(lo, hi, ()).item())
        y0 = torch.randint(0, side - h + 1, (bsz,), device=device)
        x0 = torch.randint(0, side - w + 1, (bsz,), device=device)
        ys = torch.arange(side, device=device)[None, :, None]
        xs = torch.arange(side, device=device)[None, None, :]
        blk = (
            (ys >= y0[:, None, None])
            & (ys < (y0 + h)[:, None, None])
            & (xs >= x0[:, None, None])
            & (xs < (x0 + w)[:, None, None])
        )
        grid |= blk
    return grid.view(bsz, side * side)


def _sample_jepa_spatial_mask(
    packed: PackedBandInputs,
    device: torch.device,
    *,
    cfg: BackboneConfig,
) -> torch.Tensor:
    bsz = packed.batch_size
    c_side, w_side = cfg.core_grid_side, cfg.wide_grid_side
    n_c = c_side * c_side
    core = _sample_block_grid(bsz, device, side=c_side)
    mask = torch.cat(
        [core, core.clone(), _sample_block_grid(bsz, device, side=w_side)],
        dim=1,
    )
    has_sw = torch.zeros(bsz, device=device, dtype=torch.bool)
    has_lw = torch.zeros(bsz, device=device, dtype=torch.bool)
    has_sw.index_fill_(0, packed.batch_idx[packed.stream_id == 0], value=True)
    has_lw.index_fill_(0, packed.batch_idx[packed.stream_id == 1], value=True)
    coin = torch.rand(bsz, device=device)
    mask_sw_arm = has_sw & has_lw & (coin < CROSS_ARM_SW_PROB)
    mask_lw_arm = (
        has_sw & has_lw & (coin >= CROSS_ARM_SW_PROB) & (coin < CROSS_ARM_TOTAL_PROB)
    )
    mask[mask_sw_arm, :n_c] = True
    mask[mask_sw_arm, n_c : 2 * n_c] = False
    mask[mask_lw_arm, :n_c] = False
    mask[mask_lw_arm, n_c : 2 * n_c] = True
    return mask


def _slice_packed(packed: PackedBandInputs, keep: torch.Tensor) -> PackedBandInputs:
    if bool(keep.all()):
        return packed
    return packed.map_tensors(lambda t: t[keep])


def _apply_band_dropout(
    packed: PackedBandInputs, *, drop_prob: float = 0.35
) -> tuple[PackedBandInputs, torch.Tensor]:
    n_valid = packed.flux_ref.shape[0]
    dev = packed.flux_ref.device
    if n_valid <= packed.batch_size or drop_prob <= 0.0:
        return packed, torch.ones(n_valid, device=dev, dtype=torch.bool)
    # LW core and wide records of one filter share a draw so neither leaks the other.
    key = torch.cat([packed.batch_idx[:, None].float(), packed.m_opt[:, :2].float()], 1)
    filt = torch.unique(key, dim=0, return_inverse=True)[1]
    n_filt = int(filt.max()) + 1
    keep = (torch.rand(n_filt, device=dev) >= drop_prob)[filt]
    # Protect one filter per object, drawn per filter so the bluest can also drop.
    rank = torch.rand(n_filt, device=dev)[filt]
    top = torch.zeros(packed.batch_size, device=dev).scatter_reduce_(
        0, packed.batch_idx, rank, reduce="amax", include_self=False
    )
    keep |= rank == top[packed.batch_idx]
    return _slice_packed(packed, keep), keep


def _drop_leaking_twins(
    packed: PackedBandInputs,
    sp_mask: torch.Tensor,
    *,
    cfg: BackboneConfig,
) -> PackedBandInputs:
    """Hide the wide twins of NIRCam LW filters for objects whose LW arm is masked."""
    n_c = cfg.n_core_tokens
    lw_hidden = sp_mask[:, n_c : 2 * n_c].all(dim=1)
    is_twin = (packed.stream_id == WIDE_STREAM_ID) & (
        packed.m_opt[:, 0] < LOG_NIRCAM_MAX
    )
    return _slice_packed(packed, ~(lw_hidden[packed.batch_idx] & is_twin))


def _dense_patch_health(
    t_tok: torch.Tensor,
    pad_valid: torch.Tensor,
    *,
    cfg: BackboneConfig,
) -> dict[str, float]:
    """Compute Gate G5 effective rank (r_eff) and patch-to-CLS cosine (p2c)."""
    n_spatial, cls_idx = cfg.n_spatial_tokens, cfg.cls_idx
    with torch.no_grad():
        tok = t_tok.detach().float()
        patches, mask = tok[:, :n_spatial], pad_valid[:, :n_spatial]
        flat = patches[mask]
        if flat.shape[0] < 4:  # noqa: PLR2004 SVD rank requires at least 4 patches.
            return {"r_eff": 0.0, "p2c": 0.0}
        p = torch.linalg.svdvals(flat - flat.mean(dim=0, keepdim=True)).square()
        p = p / p.sum().clamp_min(1e-12)
        r_eff = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))
        cls_n = torch.nn.functional.normalize(tok[:, cls_idx].unsqueeze(1), dim=-1)
        cos = (torch.nn.functional.normalize(patches, dim=-1) * cls_n).sum(dim=-1)[mask]
        return {"r_eff": r_eff, "p2c": float(cos.mean())}


def _active_dense_vis_mask(
    packed: PackedBandInputs,
    keep_rec: torch.Tensor,
    *,
    cfg: BackboneConfig,
    sp_mask: torch.Tensor,
    pad_valid: torch.Tensor,
) -> torch.Tensor:
    """Return active non-blank visible patches on zero-band-drop samples only."""
    bsz, dev = packed.batch_size, packed.flux_ref.device
    has_drop = torch.zeros(bsz, device=dev, dtype=torch.bool)
    if bool((~keep_rec).any()):
        has_drop.index_fill_(0, packed.batch_idx[~keep_rec], value=True)
    valid = (packed.wht_cal > 0.0) & torch.isfinite(packed.flux_ref)
    wht = torch.where(valid, packed.wht_cal, 0.0).float()
    sig = torch.where(valid, packed.flux_ref, 0.0).float() * wht
    core_i = torch.nonzero(
        packed.stream_id < NUM_CORE_STREAMS, as_tuple=False
    ).flatten()
    wide_i = torch.nonzero(packed.stream_id == WIDE_STREAM_ID, as_tuple=False).flatten()
    active = torch.cat(
        [
            active_stream_patches(
                sig[core_i],
                wht[core_i],
                packed.batch_idx[core_i] * 2 + packed.stream_id[core_i],
                shape_spec=(bsz, bsz * 2, cfg.core_grid_side, cfg.patch_size_core),
            ),
            active_stream_patches(
                sig[wide_i],
                wht[wide_i],
                packed.batch_idx[wide_i],
                shape_spec=(bsz, bsz, cfg.wide_grid_side, cfg.patch_size_wide),
            ),
        ],
        dim=1,
    )
    return (
        active
        & pad_valid[:, : cfg.n_spatial_tokens]
        & (~sp_mask)
        & (~has_drop)[:, None]
    )


def _compute_engine1_objective(  # noqa: PLR0913 Objective dispatch collects tensors explicitly.
    student: JWSTFoundationBackbone,
    s_tok: torch.Tensor,
    t_tok: torch.Tensor,
    *,
    pad_valid: torch.Tensor,
    t_pad_valid: torch.Tensor,
    sp_mask: torch.Tensor,
    u_pred: torch.Tensor,
    target_flux_wht: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    packed: PackedBandInputs,
    keep_rec: torch.Tensor,
    wht_ph_weight: float,
    vjepa_dense_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cfg = student.cfg
    nbt = cfg.num_band_tokens
    if cfg.stem_version != "v7":
        return engine1_total_loss(
            s_tok,
            t_tok,
            spatial_mask=sp_mask,
            u_phys_pred=u_pred,
            target_flux_wht=target_flux_wht,
            pad_valid=pad_valid,
            s_pred=student.predict_jepa(s_tok, sp_mask, pad_valid),
            num_band_tokens=nbt,
        )
    n_sp = cfg.n_spatial_tokens
    band_q = t_pad_valid[:, n_sp : n_sp + nbt] & (~pad_valid[:, n_sp : n_sp + nbt])
    s_pred = student.predict_jepa(s_tok, sp_mask, pad_valid, band_query_mask=band_q)
    dense_mask = (
        _active_dense_vis_mask(
            packed, keep_rec, cfg=cfg, sp_mask=sp_mask, pad_valid=pad_valid
        )
        if vjepa_dense_weight > 0.0 and student.training
        else None
    )
    return engine1_total_loss_v7(
        s_tok,
        t_tok,
        cfg=cfg,
        spatial_mask=sp_mask,
        band_query_mask=band_q,
        u_phys_pred=u_pred,
        target_flux_wht=target_flux_wht,
        pad_valid=pad_valid,
        s_pred=s_pred,
        wht_ph_weight=wht_ph_weight,
        vjepa_dense_weight=vjepa_dense_weight,
        dense_active_mask=dense_mask,
    )


def _forward_engine1_loss(  # noqa: PLR0913, PLR0914 Engine 1 forward collects explicit v6/v7 options.
    student: JWSTFoundationBackbone,
    teacher: JWSTFoundationBackbone,
    packed: PackedBandInputs,
    *,
    device: torch.device,
    record_health: bool = False,
    band_drop_prob: float = 0.0,
    band_drop_weight: float = 0.25,
    wht_ph_weight: float = 0.10,
    vjepa_dense_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    cfg = student.cfg
    if student.training:
        s_packed, keep_rec = _apply_band_dropout(packed)
    else:
        s_packed = packed
        keep_rec = torch.ones(packed.flux_ref.shape[0], device=device, dtype=torch.bool)
    sp_mask = _sample_jepa_spatial_mask(s_packed, device, cfg=cfg)
    s_packed = _drop_leaking_twins(s_packed, sp_mask, cfg=cfg)
    tgt_stream, tgt_idx = _select_recon_stream(s_packed, packed)
    coords = cfg.rope_coords(device)
    with bf16_autocast(device):
        s_tok, _, pad_valid = student.forward_tokens(
            s_packed, spatial_mask=sp_mask, return_readouts=False
        )
        with torch.no_grad():
            t_tok, _, t_pad_valid = teacher.forward_tokens(
                packed, spatial_mask=None, return_readouts=False, compact=False
            )
        u_pred = student.decoder.decode_band(
            student.decoder.encode_tokens(s_tok, coords, pad_valid=pad_valid),
            packed.m_opt[tgt_idx],
            stream_id=tgt_stream,
            target_batch_idx=packed.batch_idx[tgt_idx],
        )
        pix_mask = torch.where(
            (~keep_rec[tgt_idx])[:, None, None],
            1.0,
            _expand_stream_pix_mask(sp_mask, tgt_stream, cfg=cfg)[
                packed.batch_idx[tgt_idx]
            ].float(),
        )
        loss, raw_stats = _compute_engine1_objective(
            student,
            s_tok,
            t_tok,
            pad_valid=pad_valid,
            t_pad_valid=t_pad_valid,
            sp_mask=sp_mask,
            u_pred=u_pred,
            target_flux_wht=(
                packed.flux_ref[tgt_idx],
                packed.wht_cal[tgt_idx],
                pix_mask,
            ),
            packed=packed,
            keep_rec=keep_rec,
            wht_ph_weight=wht_ph_weight,
            vjepa_dense_weight=vjepa_dense_weight,
        )
    out_stats: dict[str, Any] = dict(raw_stats)
    if band_drop_prob > 0.0 and student.training and cfg.stem_version != "v7":
        z_s = s_tok[:, cfg.cls_idx].float()
        z_t = t_tok[:, cfg.cls_idx].detach().float()
        cons = (1.0 - torch.nn.functional.cosine_similarity(z_s, z_t, dim=-1)).mean()
        loss = loss + band_drop_weight * cons
        out_stats["band_cons"] = cons.detach()
    if record_health:
        out_stats.update(_dense_patch_health(t_tok, pad_valid, cfg=cfg))
    return loss, out_stats


@dataclass(frozen=True)
class _TrainState:
    student: JWSTFoundationBackbone
    teacher: JWSTFoundationBackbone
    ema: FP32MasterEMA
    opt: torch.optim.Optimizer
    start_step: int
    preset: str
    seed: int | None = None
    ramp_ema: bool = False


def _train_one_step(
    state: _TrainState,
    *,
    device: torch.device,
    step: int,
    options: TrainOptions | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    opts = TrainOptions() if options is None else options
    accum = max(1, opts.grad_accum_steps)
    state.opt.zero_grad(set_to_none=True)
    loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    last_stats: dict[str, Any] = {}
    for micro in range(accum):
        packed = (
            move_packed(next(opts.batch_iter), device)
            if opts.batch_iter is not None
            else _make_dummy_packed(
                device, d4_k=(step + micro) % 8, batch_size=opts.batch_size
            )
        )
        loss, last_stats = _forward_engine1_loss(
            state.student,
            state.teacher,
            packed,
            device=device,
            record_health=(micro == accum - 1 and (step == 0 or (step + 1) % 500 == 0)),
            band_drop_prob=opts.band_drop_prob,
            band_drop_weight=opts.band_drop_weight,
            wht_ph_weight=opts.wht_ph_weight,
            vjepa_dense_weight=opts.vjepa_dense_weight,
        )
        (loss / float(accum)).backward()  # type: ignore[no-untyped-call]
        loss_acc = loss_acc + loss.detach().float() / float(accum)
    torch.nn.utils.clip_grad_norm_(
        state.student.parameters(), 1.0, error_if_nonfinite=True
    )
    state.opt.step()
    return loss_acc, last_stats


def _cast_opt_state(opt_sd: dict[str, Any], *, to_bf16: bool) -> dict[str, Any]:
    dtype = torch.bfloat16 if to_bf16 else torch.float32
    new_state: dict[Any, Any] = {}
    for k, entry in opt_sd.get("state", {}).items():
        new_state[k] = {
            sk: (
                (sv.to("cpu", dtype=dtype) if to_bf16 else sv.to(dtype=dtype))
                if sk in _OPT_MOMENT_KEYS
                and isinstance(sv, torch.Tensor)
                and sv.is_floating_point()
                and sv.ndim > 0
                else (sv.cpu() if to_bf16 and isinstance(sv, torch.Tensor) else sv)
            )
            for sk, sv in entry.items()
        }
    return {"state": new_state, "param_groups": opt_sd.get("param_groups", [])}


def _make_state_writer(
    step: int, state: _TrainState, *, compact: bool = False
) -> Callable[[Path], None]:
    def _write(path: Path) -> None:
        student_sd = state.student.state_dict()
        opt_sd = state.opt.state_dict()
        if compact:
            student_sd = {
                k: v.to("cpu", dtype=torch.bfloat16)
                if v.is_floating_point()
                else v.cpu()
                for k, v in student_sd.items()
            }
            opt_sd = _cast_opt_state(opt_sd, to_bf16=True)
        payload: dict[str, Any] = {
            "step": step,
            "preset": state.preset,
            "stem_version": state.student.cfg.stem_version,
            "optim": type(state.opt).__name__.lower(),
            "betas": list(state.opt.param_groups[0].get("betas", (0.9, 0.95))),
            "student": student_sd,
            "opt": opt_sd,
            "ema_shadow": state.ema.state_dict(),
        }
        if state.seed is not None:
            payload["seed"] = state.seed
        torch.save(payload, path)

    return _write


def scheduled_lr(step: int, max_steps: int, base_lr: float) -> float:
    """Compute the stateless linear-warmup and cosine-decay learning rate."""
    if max_steps <= 1:
        return base_lr
    warmup = min(2000, max(1, max_steps // 20))
    if step < warmup:
        return base_lr * (0.1 + 0.9 * float(step + 1) / float(warmup))
    progress = min(1.0, float(step - warmup) / float(max(1, max_steps - warmup)))
    return base_lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * progress)))


def _set_optimizer_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for group in opt.param_groups:
        group["lr"] = lr


def _log_train_step(
    step_num: int,
    max_steps: int,
    *,
    loss_val: float,
    stats: dict[str, Any],
    meta: tuple[float, float, torch.device],
) -> None:
    lr_val, step_s, device = meta
    vram = (
        f" vram={torch.cuda.max_memory_allocated(device) / (1024**3):.1f}GB"
        if device.type == "cuda"
        else ""
    )
    jepa = float(stats.get("jepa", 0.0))
    sigreg = float(stats.get("sigreg", 0.0))
    wht = float(stats.get("wht_ph", 0.0))
    g5 = (
        f" r_eff={float(stats['r_eff']):.1f} p2c={float(stats['p2c']):.3f}"
        if "r_eff" in stats
        else ""
    )
    sys.stdout.write(
        f"[train] step={step_num}/{max_steps} loss={loss_val:.4f} "
        f"jepa={jepa:.4f} sigreg={sigreg:.4f} wht_ph={wht:.4f} "
        f"lr={lr_val:.2e} step_s={step_s:.2f}{vram}{g5}\n"
    )
    sys.stdout.flush()


def _load_init_weights(path: Path) -> dict[str, torch.Tensor]:
    """Load EMA or student weights from a safetensors or pt checkpoint."""
    if path.suffix == ".safetensors":
        return {
            k: v.float() if v.is_floating_point() else v
            for k, v in load_file(str(path)).items()
        }
    raw: dict[str, Any] = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )
    if "ema_shadow" in raw:
        shadow: Any = raw["ema_shadow"]
        if isinstance(shadow, dict) and "shadow" in shadow:
            shadow = shadow["shadow"]
        raw = shadow
    elif "student" in raw:
        raw = raw["student"]
    return {k: v.float() if v.is_floating_point() else v for k, v in raw.items()}


def _validate_ckpt_identity(
    st: dict[str, Any],
    *,
    preset: str,
    seed: int | None,
    optim: str | None = None,
    stem_version: str | None = None,
) -> None:
    if "flux_unit_njy" not in st.get("student", {}):
        msg = (
            "Legacy MJy/sr checkpoint cannot resume in nJy mode; check out tag "
            "legacy-mjysr-fcb7962 (set TIERB_GIT_REF and TIERB_SYNC_DIR in the "
            "notebooks) or use a fresh --work-dir, --sync-dir, and --hf-repo."
        )
        raise ValueError(msg)
    saved_preset = st.get("preset")
    if saved_preset is not None and str(saved_preset) != preset:
        msg = f"Checkpoint preset {saved_preset!r} does not match {preset!r}."
        raise ValueError(msg)
    saved_stem = st.get("stem_version")
    if (
        stem_version is not None
        and saved_stem is not None
        and str(saved_stem) != stem_version
    ):
        msg = f"Checkpoint stem_version {saved_stem!r} does not match {stem_version!r}."
        raise ValueError(msg)
    saved_seed = st.get("seed")
    if seed is not None and saved_seed is not None and int(saved_seed) != seed:
        msg = f"Checkpoint seed {saved_seed} does not match requested seed {seed}."
        raise ValueError(msg)
    # A checkpoint with no optimizer key came from AdamW.
    saved_optim = str(st.get("optim", "adamw"))
    if optim is not None and saved_optim != optim:
        msg = f"Checkpoint optimizer {saved_optim!r} does not match {optim!r}."
        raise ValueError(msg)


def _build_optimizer(
    student: JWSTFoundationBackbone,
    *,
    lr: float,
    device: torch.device,
    optim: str = "adamw",
) -> torch.optim.Optimizer:
    groups = [
        {
            "params": [
                p for p in student.parameters() if p.requires_grad and p.ndim > 1
            ],
            "weight_decay": 0.05,
        },
        {
            "params": [
                p for p in student.parameters() if p.requires_grad and p.ndim <= 1
            ],
            "weight_decay": 0.0,
        },
    ]
    if optim == "adamw":
        return torch.optim.AdamW(
            groups, lr=lr, betas=(0.9, 0.95), fused=(device.type == "cuda")
        )
    if optim == "adamw8bit":
        try:
            bnb: Any = importlib.import_module("bitsandbytes")
        except ImportError as exc:
            msg = "optim='adamw8bit' requires bitsandbytes to be installed."
            raise RuntimeError(msg) from exc
        return cast(
            "torch.optim.Optimizer",
            bnb.optim.AdamW8bit(
                groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, min_8bit_size=16384
            ),
        )
    msg = f"Unknown optimizer {optim!r}; expected one of {OPTIMIZER_CHOICES}."
    raise ValueError(msg)


def _init_training_state(  # noqa: PLR0913 Init-weights, seed, and optim are keyword-only.
    preset: str,
    *,
    work_dir: Path,
    lr: float,
    device: torch.device,
    grad_checkpointing: bool = False,
    init_weights: Path | None = None,
    seed: int | None = None,
    optim: str = "adamw",
) -> _TrainState:
    if device.type == "cuda":
        configure_cuda_runtime()
    cfg = replace(BACKBONE_PRESETS[preset], grad_checkpointing=grad_checkpointing)
    student = JWSTFoundationBackbone(cfg).to(device)
    teacher = JWSTFoundationBackbone(cfg).to(device)
    teacher.eval().requires_grad_(requires_grad=False)
    opt = _build_optimizer(student, lr=lr, device=device, optim=optim)
    start_step = 0
    ema_state: dict[str, Any] | None = None
    ckpt = work_dir / "ckpts" / "ckpt_latest.pt"
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=True)
        _validate_ckpt_identity(
            st, preset=preset, seed=seed, optim=optim, stem_version=cfg.stem_version
        )
        student.load_state_dict({
            k: v.float() if v.is_floating_point() else v
            for k, v in st["student"].items()
        })
        opt.load_state_dict(_cast_opt_state(st["opt"], to_bf16=False))
        start_step = int(st["step"])
        ema_state = st.get("ema_shadow")
        del st
    elif init_weights is not None:
        student.load_state_dict(
            migrate_backbone_band_slots(
                _load_init_weights(init_weights),
                cfg,
            )
        )
    ema = FP32MasterEMA(student, decay=EMA_DEFAULT_DECAY)
    if ema_state is not None:
        ema.load_state_dict(ema_state)
        ema.to(device)
    # Share teacher storage with FP32 EMA shadow to save ~3.9 GiB on 1B backbones.
    for name, param in teacher.named_parameters():
        param.data = ema.shadow[name]
    ema.copy_to(teacher)
    ramp_ema = (
        start_step == 0 and init_weights is None
    ) or ema.decay < EMA_DEFAULT_DECAY
    return _TrainState(
        student,
        teacher,
        ema,
        opt,
        start_step,
        preset=preset,
        seed=seed,
        ramp_ema=ramp_ema,
    )


def _snapshot_teacher_ema_cpu(
    state: _TrainState,
) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
    t_snap = [p.detach().cpu().clone() for p in state.teacher.parameters()]
    e_snap = {k: v.detach().cpu().clone() for k, v in state.ema.shadow.items()}
    return t_snap, e_snap


def _snapshot_exact_parity(
    snap: tuple[list[torch.Tensor], dict[str, torch.Tensor]], state_b: _TrainState
) -> bool:
    t_snap, e_snap = snap
    t_ok = all(
        torch.equal(p_a, p_b.detach().cpu())
        for p_a, p_b in zip(t_snap, state_b.teacher.parameters(), strict=True)
    )
    e_ok = all(
        torch.equal(v_a, state_b.ema.shadow[k].detach().cpu())
        for k, v_a in e_snap.items()
    )
    return t_ok and e_ok


def _smoke_backbone_and_resume(
    work_dir: Path,
    *,
    preset: str,
    device: torch.device,
    syncer: AtomicCheckpointSyncer,
    grad_checkpointing: bool = False,
) -> dict[str, Any]:
    torch.manual_seed(0)
    state = _init_training_state(
        preset,
        work_dir=work_dir,
        lr=1e-4,
        device=device,
        grad_checkpointing=grad_checkpointing,
    )
    t0 = time.perf_counter()
    loss_t, raw_stats = _train_one_step(state, device=device, step=0)
    state.ema.update(state.student)
    state.ema.copy_to(state.teacher)
    syncer.save_atomic(_make_state_writer(1, state))
    syncer.wait_sync()
    snap = _snapshot_teacher_ema_cpu(state)
    del state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    reloaded = _init_training_state(
        preset,
        work_dir=work_dir,
        lr=1e-4,
        device=device,
        grad_checkpointing=grad_checkpointing,
    )
    loss2_val = float(_train_one_step(reloaded, device=device, step=1)[0])
    loss_val = float(loss_t)
    ckpt_ok = reloaded.start_step == 1
    resume_ok = _snapshot_exact_parity(snap, reloaded) and math.isfinite(loss2_val)
    passed = math.isfinite(loss_val) and ckpt_ok and resume_ok and bool(BAND_REGISTRY)
    return {
        "preset": preset,
        "device": str(device),
        "step_sec": round(time.perf_counter() - t0, 3),
        "loss": loss_val,
        "resumed_loss": loss2_val,
        "stats": {k: float(v) for k, v in raw_stats.items()},
        "ckpt_ok": ckpt_ok,
        "resume_ok": resume_ok,
        "pass": passed,
    }


def _parse_stage0_gates(gates: str) -> set[str]:
    cleaned = gates.strip().lower()
    if cleaned in {"", "all"}:
        return set(ALL_STAGE0_GATES)
    selected = {part.strip() for part in cleaned.split(",") if part.strip()}
    unknown = selected - ALL_STAGE0_GATES
    if unknown:
        msg = f"Unknown Stage 0 gate(s): {sorted(unknown)}."
        raise ValueError(msg)
    return selected


def _ceiling_passes(ceil: dict[str, Any]) -> bool:
    inv = ceil.get("physics_invariants", {})
    sed = ceil.get("sed_class_aurocs", {})
    man = ceil.get("manifold_and_zhulong", {})
    pt_c = ceil.get("point_transient_curve", [])
    arc_c = ceil.get("einstein_arc_curve", [])
    sed_ok = bool(sed) and all(
        math.isfinite(float(v)) and float(v) >= CEILING_SED_AUC_MIN
        for v in sed.values()
    )
    ks_ok = (
        float(ceil.get("point_null_ks", 1.0)) < CEILING_PT_KS_MAX
        and float(ceil.get("arc_null_ks", 1.0)) < CEILING_ARC_KS_MAX
        and abs(float(ceil.get("point_null_std", 0.0)) - 1.0) <= CEILING_NULL_STD_TOL
        and abs(float(ceil.get("arc_null_std", 0.0)) - 1.0) <= CEILING_NULL_STD_TOL
    )
    inv_ok = (
        abs(float(inv.get("wht_1e4x_loss_ratio", 0.0)) - 1.0) < CEILING_WHT_TOL
        and abs(float(inv.get("bright_1000sig_calib_ratio", 0.0)) - 1.0)
        < CEILING_BRIGHT_TOL
        and float(inv.get("fp32_ema_update_frac", 0.0)) == 1.0
        and float(inv.get("dual_agn_preserved", 0.0)) == 1.0
        and float(inv.get("sae_art_rho_med", 0.0)) > CEILING_ART_RHO_MIN
        and float(inv.get("sae_clean_rho_med", 1.0)) < CEILING_CLEAN_RHO_MAX
        and float(inv.get("spike_adjacent_pos_cos", 0.0)) > CEILING_POS_COS_MIN
        and float(inv.get("tied_evt_constant_max", 1.0)) == 0.0
        and float(inv.get("dpp_top1pct_order_ok", 0.0)) == 1.0
        and float(inv.get("achromatic_star_chrom_max", math.inf)) < CEILING_CHROM_MAX
    )
    man_ok = (
        float(man.get("zhulong_eb_pair_bits", 0.0)) > CEILING_PAIR_BITS_MIN
        and float(man.get("zhulong_tension_rank", math.inf)) <= CEILING_ZHULONG_MAX_RANK
        and float(man.get("unseen_ood_margin", 0.0)) > 0.0
    )
    detect_ok = (
        bool(pt_c)
        and bool(arc_c)
        and all(
            float(c[-1].get("efficiency_ratio", 0.0)) >= CEILING_EFF_RATIO_MIN
            and float(c[-1].get("measured_recall_at_1pct", 0.0))
            >= CEILING_RECALL_1PCT_MIN
            for c in (pt_c, arc_c)
        )
    )
    return sed_ok and ks_ok and inv_ok and man_ok and detect_ok


def run_stage0_gates(
    work_dir: Path,
    *,
    preset: str = "tiny",
    unassign: bool = False,
    gates: str = "all",
    grad_checkpointing: bool = False,
) -> dict[str, Any]:
    """Execute Stage 0 smoke gates with guaranteed sync join and optional unassign."""
    syncer = AtomicCheckpointSyncer(work_dir / "ckpts")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = _parse_stage0_gates(gates)
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        report: dict[str, Any] = {}
        if "0.2" in selected:
            report["gate_0_2_harmonize_codec"] = _smoke_harmonize_codec()
        if "0.3" in selected:
            report["gate_0_3_fifo_streamer"] = _smoke_fifo_streamer(work_dir)
        if "0.4" in selected:
            report["gate_0_4_backbone_resume"] = _smoke_backbone_and_resume(
                work_dir,
                preset=preset,
                device=device,
                syncer=syncer,
                grad_checkpointing=grad_checkpointing,
            )
        if "0.5" in selected:
            ceil = evaluate_detectability_ceiling(
                seed=42, snr_grid=(3.0, 5.0, 7.0), n_trials=40
            )
            ceil["pass"] = _ceiling_passes(ceil)
            report["gate_0_5_detectability_ceiling"] = ceil
        with written(work_dir / "stage0_report.json") as tmp:
            tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        try:
            syncer.wait_sync(timeout_s=UPLOAD_JOIN_TIMEOUT)
        finally:
            if unassign:
                safe_colab_unassign()


def _flush_if_advanced(
    syncer: AtomicCheckpointSyncer,
    completed: int,
    state: _TrainState,
    *,
    compact: bool,
) -> None:
    if completed > state.start_step:
        syncer.save_atomic(_make_state_writer(completed, state, compact=compact))


def _try_train_step(
    state: _TrainState,
    *,
    device: torch.device,
    step: int,
    opts: TrainOptions,
    bad_steps: int,
) -> tuple[torch.Tensor | None, dict[str, Any], int]:
    try:
        loss, stats = _train_one_step(state, device=device, step=step, options=opts)
    except RuntimeError as exc:
        if "non-finite" not in str(exc).lower():
            raise
        state.opt.zero_grad(set_to_none=True)
        bad_steps += 1
        sys.stderr.write(
            f"[train] skipped non-finite gradient at step={step + 1} "
            f"({bad_steps}/{MAX_NONFINITE_STEPS})\n"
        )
        sys.stderr.flush()
        if bad_steps > MAX_NONFINITE_STEPS:
            raise
        return None, {}, bad_steps
    return loss, stats, 0


def _update_ema(state: _TrainState, step: int) -> None:
    # Ramp EMA only on fresh runs so resumed and warm-start runs stay smooth.
    if state.ramp_ema:
        state.ema.decay = min(EMA_DEFAULT_DECAY, (1.0 + step) / (10.0 + step))
    state.ema.update(state.student)
    state.ema.copy_to(state.teacher)


def _run_training_loop(
    state: _TrainState,
    syncer: AtomicCheckpointSyncer,
    *,
    max_steps: int,
    device: torch.device,
    opts: TrainOptions,
) -> tuple[int, torch.Tensor, bool]:
    completed, bad_steps = state.start_step, 0
    init_loss = 0.0 if state.start_step >= max_steps else float("nan")
    last_loss = torch.tensor(init_loss, device=device, dtype=torch.float32)
    wall_stopped, log_every = False, max(1, opts.log_interval)
    for step in range(state.start_step, max_steps):
        if syncer.wall_expired():
            wall_stopped = True
            _flush_if_advanced(syncer, completed, state, compact=opts.compact_ckpt)
            break
        lr_val = scheduled_lr(step, max_steps, opts.lr)
        _set_optimizer_lr(state.opt, lr_val)
        t0 = time.perf_counter()
        try:
            step_loss, stats, bad_steps = _try_train_step(
                state, device=device, step=step, opts=opts, bad_steps=bad_steps
            )
        except StopIteration:
            _flush_if_advanced(syncer, completed, state, compact=opts.compact_ckpt)
            break
        except Exception:
            _flush_if_advanced(syncer, completed, state, compact=opts.compact_ckpt)
            raise
        if step_loss is not None:
            last_loss = step_loss
            _update_ema(state, step)
        completed = step + 1
        if step_loss is not None and (
            completed in {1, max_steps} or completed % log_every == 0
        ):
            _log_train_step(
                completed,
                max_steps,
                loss_val=float(last_loss),
                stats=stats,
                meta=(lr_val, time.perf_counter() - t0, device),
            )
        if syncer.should_checkpoint() or completed == max_steps:
            syncer.save_atomic(
                _make_state_writer(completed, state, compact=opts.compact_ckpt)
            )
    return completed, last_loss, wall_stopped


def _finish_sync_and_export(
    state: _TrainState,
    syncer: AtomicCheckpointSyncer,
    *,
    work_dir: Path,
    preset: str,
    export: tuple[bool, int | None, str],
) -> str:
    do_export, seed, manifest_sha256 = export
    mile = (
        export_inference_safetensors(
            state.teacher,
            work_dir / "milestones" / f"{preset}_bf16.safetensors",
            preset=preset,
            seed=seed,
            manifest_sha256=manifest_sha256,
        )
        if do_export
        else None
    )
    if syncer.sync_fn is not None:
        try:
            syncer.wait_sync(timeout_s=UPLOAD_JOIN_TIMEOUT)
        finally:
            if mile is not None:
                syncer.sync_fn(mile)
    return "" if mile is None else str(mile)


def train_steps(
    *,
    preset: str,
    work_dir: Path,
    max_steps: int,
    unassign: bool = False,
    options: TrainOptions | None = None,
) -> dict[str, Any]:
    """Run the resumable Engine 1 training loop with atomic periodic checkpoints."""
    opts = TrainOptions() if options is None else options
    syncer = AtomicCheckpointSyncer(
        work_dir / "ckpts",
        sync_fn=_make_remote_sync_fn(opts.sync_dir, opts.hf_repo),
        interval_s=opts.ckpt_interval_s,
    )
    device = (
        opts.device
        if opts.device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    try:
        _restore_checkpoint_from_sync(work_dir / "ckpts", opts.sync_dir, opts.hf_repo)
        state = _init_training_state(
            preset,
            work_dir=work_dir,
            lr=opts.lr,
            device=device,
            grad_checkpointing=opts.grad_checkpointing,
            init_weights=opts.init_weights,
            seed=opts.seed,
            optim=opts.optim,
        )
        if opts.compile_trunk and device.type == "cuda":
            state.student.compile_blocks()
            state.teacher.compile_blocks(include_heads=False)
        completed, last_loss, wall_stopped = _run_training_loop(
            state, syncer, max_steps=max_steps, device=device, opts=opts
        )
        milestone = _finish_sync_and_export(
            state,
            syncer,
            work_dir=work_dir,
            preset=preset,
            export=(
                completed >= max_steps and not wall_stopped,
                opts.seed,
                opts.manifest_sha256,
            ),
        )
        return {
            "preset": preset,
            "steps_completed": completed,
            "last_loss": float(last_loss),
            "milestone": milestone,
            "wall_stopped": wall_stopped,
        }
    finally:
        close_fn = getattr(opts.batch_iter, "close", None)
        if callable(close_fn):
            close_fn()
        try:
            syncer.wait_sync(timeout_s=UPLOAD_JOIN_TIMEOUT)
        finally:
            if unassign:
                safe_colab_unassign()


def _resolve_shard_manifest(
    manifest: Path | None, hf_shard_repo: str | None
) -> Path | None:
    if manifest is not None and hf_shard_repo:
        msg = "Pass either --shard-manifest or --hf-shard-repo, not both."
        raise SystemExit(msg)
    if manifest is not None or not hf_shard_repo:
        return manifest
    return Path(
        hf_retry(
            lambda: huggingface_hub.hf_hub_download(
                repo_id=hf_shard_repo,
                filename="shard_manifest.json",
                repo_type="dataset",
                token=hf_token_for_repo(hf_shard_repo),
                force_download=True,
            ),
            label="hf_shard_manifest",
        )
    )


def _parse_cloud_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Tier B Colab cloud runner.")
    parser.add_argument("mode", choices=("stage0", "train"))
    parser.add_argument(
        "--preset", choices=tuple(BACKBONE_PRESETS), default="vit_l_plus_36"
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/content/tierb_run"))
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--gates", type=str, default="all")
    parser.add_argument("--sync-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--shard-manifest", type=Path, default=None)
    parser.add_argument("--hf-shard-repo", type=str, default=None)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--compile-trunk", action="store_true")
    parser.add_argument("--ckpt-interval-min", type=float, default=35.0)
    parser.add_argument("--compact-ckpt", action="store_true")
    parser.add_argument(
        "--band-drop-prob",
        type=float,
        default=0.0,
        help=(
            "Training always applies 35%% paired filter dropout. Any value above 0 "
            "adds the CLS consistency loss between dropped and full-band views."
        ),
    )
    parser.add_argument("--band-drop-weight", type=float, default=0.25)
    parser.add_argument("--wht-ph-weight", type=float, default=0.10)
    parser.add_argument("--vjepa-dense-weight", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--init-weights", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--optim", choices=OPTIMIZER_CHOICES, default="adamw")
    parser.add_argument("--unassign", action="store_true")
    return parser.parse_args(argv)


def _run_train_cli(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    try:
        manifest_p = _resolve_shard_manifest(args.shard_manifest, args.hf_shard_repo)
        if manifest_p is None:
            msg = "train mode requires --shard-manifest or --hf-shard-repo."
            raise SystemExit(msg)
        from jwst_peculiar.tierb.harvest import (  # noqa: PLC0415 Local import avoids a circular dependency with harvest.
            iter_packed_shard_batches,
        )

        # Restore before reading step so fresh VMs shift the shard shuffle seed too.
        ckpt_dir = args.work_dir / "ckpts"
        _restore_checkpoint_from_sync(ckpt_dir, args.sync_dir, args.hf_repo)
        ckpt_p = ckpt_dir / "ckpt_latest.pt"
        step_offset = max(0, _ckpt_step(ckpt_p)) if ckpt_p.exists() else 0
        run_seed = resume_seed(args.seed, step_offset)
        torch.manual_seed(run_seed)
        batch_iter = iter_packed_shard_batches(
            manifest_p,
            fifo_dir=args.work_dir / "fifo",
            batch_size=args.batch_size,
            seed=run_seed,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        opts = TrainOptions(
            lr=args.lr,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            sync_dir=args.sync_dir,
            hf_repo=args.hf_repo,
            batch_iter=batch_iter,
            grad_checkpointing=args.grad_checkpointing,
            compile_trunk=args.compile_trunk,
            ckpt_interval_s=max(60.0, float(args.ckpt_interval_min) * 60.0),
            compact_ckpt=bool(args.compact_ckpt),
            band_drop_prob=args.band_drop_prob,
            band_drop_weight=args.band_drop_weight,
            init_weights=args.init_weights,
            seed=args.seed,
            manifest_sha256=file_sha256(manifest_p),
            optim=args.optim,
            wht_ph_weight=args.wht_ph_weight,
            vjepa_dense_weight=args.vjepa_dense_weight,
        )
        out = train_steps(
            preset=args.preset,
            work_dir=args.work_dir,
            max_steps=args.max_steps,
            unassign=False,
            options=opts,
        )
        finite = bool(np.isfinite(float(out["last_loss"])))
        if out.get("wall_stopped"):
            rc = WALL_STOP_EXIT_CODE
        elif finite and int(out["steps_completed"]) >= args.max_steps:
            rc = 0
        else:
            rc = 1
        return out, rc
    finally:
        if args.unassign:
            safe_colab_unassign()


def main(argv: list[str] | None = None) -> int:
    """Run the Tier B Colab CLI for Stage 0 smoke and Stage 1/2 training."""
    args = _parse_cloud_args(argv)
    if args.mode == "stage0":
        out = run_stage0_gates(
            args.work_dir,
            preset=args.preset,
            unassign=args.unassign,
            gates=args.gates,
            grad_checkpointing=args.grad_checkpointing,
        )
        rc = (
            0
            if (out and all(bool(gate.get("pass", False)) for gate in out.values()))
            else 1
        )
    else:
        out, rc = _run_train_cli(args)
    sys.stdout.write(json.dumps(out, indent=2) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
