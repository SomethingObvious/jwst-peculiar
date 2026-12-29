"""Run subprocess-isolated Native-BF16 deployment on Windows 11 RTX 4070."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import torch

from jwst_peculiar.config import written
from jwst_peculiar.tierb.stage_e34 import CACHE_VERSION

WDDM_VRAM_FRACTION = 0.88
MAX_VRAM_FRACTION = 0.92
MIN_VRAM_FRACTION = 0.1
DEFAULT_ALLOC_CONF = "max_split_size_mb:128"
PASS_NAMES = (
    "pass1_backbone",
    "pass3_residuals_3c",
    "pass4b_manifold_triage",
)
WORKER = "jwst_peculiar.tierb.laptop_worker"


@dataclass(frozen=True)
class LaptopDeployConfig:
    """Hold settings for deterministic chunked RTX 4070 laptop execution."""

    work_dir: Path
    n_objects: int
    chunk_size: int = 0
    vram_fraction: float = WDDM_VRAM_FRACTION


def configure_cuda_runtime() -> None:
    """Enable TF32 and SDPA kernels without ragged benchmark or sm_120 BF16 loss."""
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


def configure_wddm_runtime(*, vram_fraction: float = WDDM_VRAM_FRACTION) -> str:
    """Set the Windows WDDM VRAM cap and check native PyTorch BF16 support."""
    configure_cuda_runtime()
    if not torch.cuda.is_available():
        return "cpu"
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        msg = "CUDA device does not support native BF16 execution."
        raise RuntimeError(msg)
    frac = min(max(float(vram_fraction), MIN_VRAM_FRACTION), MAX_VRAM_FRACTION)
    torch.cuda.set_per_process_memory_fraction(frac, device=0)
    return "cuda:0"


def chunk_marker_path(work_dir: Path, pass_name: str, chunk_idx: int) -> Path:
    """Return the path to the atomic `.done` marker for one pass chunk."""
    return work_dir / "markers" / pass_name / f"chunk_{chunk_idx:06d}.done"


def mark_chunk_done(
    work_dir: Path,
    pass_name: str,
    chunk_idx: int,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Atomically flush and commit a chunk completion marker via os.replace."""
    marker = chunk_marker_path(work_dir, pass_name, chunk_idx)
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pass": pass_name, "chunk": chunk_idx, "meta": meta or {}}
    with written(marker) as tmp:
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return marker


def _effective_chunk(cfg: LaptopDeployConfig) -> int:
    if cfg.n_objects < 1:
        msg = f"n_objects must be >= 1, got {cfg.n_objects}."
        raise ValueError(msg)
    if cfg.chunk_size < 0:
        msg = f"chunk_size must be >= 0, got {cfg.chunk_size}."
        raise ValueError(msg)
    return cfg.chunk_size if cfg.chunk_size > 0 else cfg.n_objects


def pending_chunks(
    cfg: LaptopDeployConfig, pass_name: str
) -> list[tuple[int, int, int]]:
    """Return [(chunk_idx, start_row, end_row)] for chunks lacking a `.done` marker."""
    chunk = _effective_chunk(cfg)
    n_chunks = (cfg.n_objects + chunk - 1) // chunk
    out: list[tuple[int, int, int]] = []
    for c_idx in range(n_chunks):
        if chunk_marker_path(cfg.work_dir, pass_name, c_idx).exists():
            continue
        start = c_idx * chunk
        end = min(cfg.n_objects, start + chunk)
        out.append((c_idx, start, end))
    return out


def run_isolated_pass(module_entry: str, args: list[str]) -> int:
    """Execute one deployment pass in an isolated child process to reset WDDM VRAM."""
    env = os.environ.copy()
    alloc_conf = (
        "expandable_segments:True"
        if sys.platform.startswith("linux")
        else DEFAULT_ALLOC_CONF
    )
    env.setdefault("PYTORCH_ALLOC_CONF", alloc_conf)
    cmd = [sys.executable, "-m", module_entry, *args]
    res = subprocess.run(cmd, env=env, check=False)  # noqa: S603 Command runs the local interpreter.
    return int(res.returncode)


_V2_FILE_KEYS = (
    "ref",
    "blind",
    "veto_model",
    "paired_head",
    "hst_sidecar",
    "hst_sidecar_ref",
    "hst_sidecar_blind",
    "holdout_null_ref",
    "phys_null_ref",
)


def _run_key_payload(cfg: LaptopDeployConfig) -> str:
    key: list[Any] = [cfg.n_objects, _effective_chunk(cfg)]
    ens = cfg.work_dir / "ensemble.json"
    if ens.is_file():
        raw = ens.read_bytes()
        spec = json.loads(raw)
        digest = hashlib.sha256(raw + str(CACHE_VERSION).encode())
        paths = [
            *spec.get("backbones", []),
            *spec.get("unets", []),
            *spec.get("paired_heads", []),
        ]
        paths += [spec[k] for k in _V2_FILE_KEYS if spec.get(k)]
        for p in paths:
            with Path(p).open("rb") as fh:
                digest.update(hashlib.file_digest(fh, "sha256").digest())
        key.append(digest.hexdigest()[:16])
    return json.dumps(key)


def _guard_run_key(cfg: LaptopDeployConfig) -> tuple[Path, str]:
    """Reject a work directory whose chunks, cache version, or ensemble spec changed."""
    # Markers record only a chunk index, so a new layout or spec would reuse stale rows.
    want = _run_key_payload(cfg)
    key_path = cfg.work_dir / "run_key.json"
    if key_path.exists():
        got = key_path.read_text(encoding="utf-8")
        if got != want:
            msg = (
                f"{cfg.work_dir} holds a run with key {got}, not "
                f"{want}. Use a new work directory."
            )
            raise ValueError(msg)
    elif (cfg.work_dir / "markers").is_dir() and any(
        (cfg.work_dir / "markers").rglob("*.done")
    ):
        msg = (
            f"{cfg.work_dir} has pass markers without run_key.json. "
            "Use a new work directory."
        )
        raise ValueError(msg)
    return key_path, want


def _commit_run_key(key_path: Path, payload: str) -> None:
    if not key_path.exists():
        key_path.parent.mkdir(parents=True, exist_ok=True)
        with written(key_path) as tmp:
            tmp.write_text(payload, encoding="utf-8")


def run_pipeline(cfg: LaptopDeployConfig, worker_map: dict[str, str]) -> dict[str, int]:
    """Dispatch configured PASS_NAMES workers chunk by chunk with `.done` markers."""
    unknown = sorted(set(worker_map) - set(PASS_NAMES))
    if unknown:
        msg = f"Unknown pass name(s) in worker_map: {unknown}."
        raise KeyError(msg)
    key_path, key_payload = _guard_run_key(cfg)
    results: dict[str, int] = {}
    for pass_name in PASS_NAMES:
        chunks = pending_chunks(cfg, pass_name)
        if not chunks:
            results[pass_name] = 0
            continue
        entry = worker_map.get(pass_name, WORKER)
        rc = 0
        for chunk_idx, start_row, end_row in chunks:
            rc = run_isolated_pass(
                entry,
                [
                    "--work-dir",
                    str(cfg.work_dir),
                    "--pass-name",
                    pass_name,
                    "--start-row",
                    str(start_row),
                    "--end-row",
                    str(end_row),
                    "--n-objects",
                    str(cfg.n_objects),
                    "--vram-fraction",
                    str(cfg.vram_fraction),
                ],
            )
            if rc != 0:
                break
            _commit_run_key(key_path, key_payload)
            mark_chunk_done(
                cfg.work_dir,
                pass_name,
                chunk_idx,
                meta={"start_row": start_row, "end_row": end_row},
            )
        results[pass_name] = rc
        if rc != 0:
            break
    return results


def _parse_worker_map(items: list[str]) -> dict[str, str]:
    worker_map: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            msg = f"Invalid --worker spec {item!r}, expected pass_name=module.entry."
            raise ValueError(msg)
        key, val = item.split("=", 1)
        worker_map[key.strip()] = val.strip()
    return worker_map


def main(argv: list[str] | None = None) -> int:
    """Run the CLI entry point for chunked subprocess-isolated laptop deployment."""
    parser = argparse.ArgumentParser(description="Run Tier B laptop deployment.")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--n-objects", type=int, required=True)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=0,
        help="0 runs one global chunk covering every object.",
    )
    parser.add_argument("--vram-fraction", type=float, default=WDDM_VRAM_FRACTION)
    parser.add_argument(
        "--worker", action="append", default=[], help="Map pass_name=module.entry."
    )
    args = parser.parse_args(argv)
    if args.n_objects < 1:
        parser.error("--n-objects must be at least 1.")
    if args.chunk_size < 0:
        parser.error("--chunk-size must be at least 0.")
    cfg = LaptopDeployConfig(
        work_dir=args.work_dir,
        n_objects=args.n_objects,
        chunk_size=args.chunk_size,
        vram_fraction=args.vram_fraction,
    )
    results = run_pipeline(cfg, _parse_worker_map(args.worker))
    sys.stdout.write(json.dumps(results, indent=2) + "\n")
    return 0 if all(rc == 0 for rc in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
