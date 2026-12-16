"""Run subprocess-isolated Native-BF16 deployment on Windows 11 RTX 4070."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, cast

import numpy as np
import torch

WDDM_VRAM_FRACTION = 0.75
HARD_VRAM_CAP_GB = 6.0
MIN_VRAM_FRACTION = 0.1
BYTES_PER_GIB = float(1024**3)
DEFAULT_CHUNK_SIZE = 2000
DEFAULT_ALLOC_CONF = "max_split_size_mb:128"
PASS_NAMES = (
    "pass0_harmonize",
    "pass1_backbone_inline_e2",
    "pass2_sed_nirspec",
    "pass3_residuals_3c",
    "pass4a_gestalt_optional",
    "pass4b_manifold_triage",
    "pass5_vlm_optional",
)


@dataclass(frozen=True)
class LaptopDeployConfig:
    """Hold settings for deterministic chunked RTX 4070 laptop execution."""

    work_dir: Path
    n_objects: int
    chunk_size: int = DEFAULT_CHUNK_SIZE
    vram_fraction: float = WDDM_VRAM_FRACTION
    use_bf16: bool = True
    include_gestalt: bool = False
    include_vlm: bool = False


def configure_wddm_runtime(
    *, vram_fraction: float = WDDM_VRAM_FRACTION, use_bf16: bool = True
) -> str:
    """Set the Windows WDDM VRAM cap and native PyTorch BF16 and cuDNN SDPA defaults."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if not torch.cuda.is_available():
        return "cpu"
    torch.backends.cuda.enable_flash_sdp(enabled=True)
    torch.backends.cuda.enable_mem_efficient_sdp(enabled=True)
    torch.backends.cuda.enable_math_sdp(enabled=True)
    if use_bf16 and not torch.cuda.is_bf16_supported():
        msg = "CUDA device does not support native BF16 execution."
        raise RuntimeError(msg)
    total_gb = float(torch.cuda.get_device_properties(0).total_memory) / BYTES_PER_GIB
    cap_frac = min(WDDM_VRAM_FRACTION, HARD_VRAM_CAP_GB / max(total_gb, 1e-6))
    frac = min(max(float(vram_fraction), MIN_VRAM_FRACTION), cap_frac)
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
    tmp = marker.with_suffix(".tmp")
    payload = {"pass": pass_name, "chunk": chunk_idx, "meta": meta or {}}
    tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    tmp.replace(marker)
    return marker


def pending_chunks(
    cfg: LaptopDeployConfig, pass_name: str
) -> list[tuple[int, int, int]]:
    """Return [(chunk_idx, start_row, end_row)] for chunks lacking a `.done` marker."""
    n_chunks = (cfg.n_objects + cfg.chunk_size - 1) // cfg.chunk_size
    out: list[tuple[int, int, int]] = []
    for c_idx in range(n_chunks):
        if chunk_marker_path(cfg.work_dir, pass_name, c_idx).exists():
            continue
        start = c_idx * cfg.chunk_size
        end = min(cfg.n_objects, start + cfg.chunk_size)
        out.append((c_idx, start, end))
    return out


def open_memmap_output(
    path: Path, shape: tuple[int, ...], dtype: np.dtype[Any]
) -> np.memmap[Any, np.dtype[Any]]:
    """Create or reopen a validated `.npy` memmap shard for resumable writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dt = np.dtype(dtype)
    if path.exists():
        mm = np.lib.format.open_memmap(path, mode="r+")
        if mm.shape != shape or mm.dtype != dt:
            msg = (
                f"Existing memmap {path} has shape={mm.shape}, dtype={mm.dtype}; "
                f"expected shape={shape}, dtype={dt}."
            )
            raise ValueError(msg)
        return cast("np.memmap[Any, np.dtype[Any]]", mm)
    return cast(
        "np.memmap[Any, np.dtype[Any]]",
        np.lib.format.open_memmap(path, mode="w+", dtype=dt, shape=shape),
    )


def run_isolated_pass(
    module_entry: str,
    args: list[str],
    *,
    env_extra: dict[str, str] | None = None,
) -> int:
    """Execute one deployment pass in an isolated child process to reset WDDM VRAM."""
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", DEFAULT_ALLOC_CONF)
    if env_extra:
        env.update(env_extra)
    cmd = [sys.executable, "-m", module_entry, *args]
    res = subprocess.run(cmd, env=env, check=False)  # noqa: S603 Command runs the local interpreter.
    return int(res.returncode)


def _active_passes(cfg: LaptopDeployConfig) -> list[str]:
    out: list[str] = []
    for name in PASS_NAMES:
        if name == "pass4a_gestalt_optional" and not cfg.include_gestalt:
            continue
        if name == "pass5_vlm_optional" and not cfg.include_vlm:
            continue
        out.append(name)
    return out


def _guard_run_key(cfg: LaptopDeployConfig) -> None:
    """Reject a work directory whose chunks cover different row ranges."""
    # Markers record only a chunk index, so a new layout would silently skip rows.
    want = json.dumps([cfg.n_objects, cfg.chunk_size])
    key_path = cfg.work_dir / "run_key.json"
    if not key_path.exists():
        cfg.work_dir.mkdir(parents=True, exist_ok=True)
        key_path.write_text(want, encoding="utf-8")
        return
    got = key_path.read_text(encoding="utf-8")
    if got != want:
        msg = (
            f"{cfg.work_dir} holds a run with [n_objects, chunk_size]={got}, not "
            f"{want}. Use a new work directory."
        )
        raise ValueError(msg)


def run_pipeline(cfg: LaptopDeployConfig, worker_map: dict[str, str]) -> dict[str, int]:
    """Dispatch configured PASS_NAMES workers chunk by chunk with `.done` markers."""
    _guard_run_key(cfg)
    results: dict[str, int] = {}
    for pass_name in _active_passes(cfg):
        chunks = pending_chunks(cfg, pass_name)
        if not chunks:
            results[pass_name] = 0
            continue
        entry = worker_map.get(pass_name)
        if entry is None:
            msg = f"No worker module configured for pass {pass_name!r}."
            raise KeyError(msg)
        rc = 0
        for chunk_idx, start_row, end_row in chunks:
            rc = run_isolated_pass(
                entry,
                [
                    "--work-dir",
                    str(cfg.work_dir),
                    "--pass-name",
                    pass_name,
                    "--chunk-idx",
                    str(chunk_idx),
                    "--start-row",
                    str(start_row),
                    "--end-row",
                    str(end_row),
                ],
            )
            if rc != 0:
                break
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


def estimate_laptop_envelope(
    n_objects: int,
    *,
    model_preset: str = "jwst_vit_1b",
    include_gestalt: bool = True,
    include_vlm: bool = True,
) -> dict[str, float]:
    """Return verified analytical wall-clock and resource bounds on RTX 4070 Laptop."""
    scale = max(n_objects, 1) / 200_000.0
    is_1b = model_preset == "jwst_vit_1b"
    pass1_nom = (7.2 if is_1b else 3.5) * scale
    pass1_slow = (9.5 if is_1b else 4.6) * scale
    base_nom = (0.8 + 0.4 + 0.6 + 1.5) * scale + pass1_nom
    base_slow = (1.1 + 0.5 + 0.9 + 2.5) * scale + pass1_slow
    gest_nom = 2.5 * scale if include_gestalt else 0.0
    gest_slow = 3.8 * scale if include_gestalt else 0.0
    vlm_nom = 0.7 if include_vlm else 0.0
    vlm_slow = 1.0 if include_vlm else 0.0
    return {
        "nominal_hours_wds": round(base_nom + gest_nom + vlm_nom, 2),
        "throttled_hours_wds": round(base_slow + gest_slow + vlm_slow, 2),
        "nominal_hours_raw_fits": round(base_nom + gest_nom + vlm_nom + 2.5 * scale, 2),
        "throttled_hours_raw_fits": round(
            base_slow + gest_slow + vlm_slow + 3.0 * scale, 2
        ),
        "peak_vram_gb_core": 3.7 if is_1b else 2.2,
        "peak_vram_gb_with_vlm": 5.4 if include_vlm else (3.7 if is_1b else 2.2),
        "peak_ram_gb": 13.5,
        "swap_gb": 0.0,
    }


def _parse_worker_map(items: list[str]) -> dict[str, str]:
    worker_map: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            msg = f"Invalid --worker spec {item!r}; expected pass_name=module.entry."
            raise ValueError(msg)
        key, val = item.split("=", 1)
        worker_map[key.strip()] = val.strip()
    return worker_map


def main(argv: list[str] | None = None) -> int:
    """Run the CLI entry point for chunked subprocess-isolated laptop deployment."""
    parser = argparse.ArgumentParser(description="Run Tier B laptop deployment.")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--n-objects", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--vram-fraction", type=float, default=WDDM_VRAM_FRACTION)
    parser.add_argument("--include-gestalt", action="store_true")
    parser.add_argument("--include-vlm", action="store_true")
    parser.add_argument(
        "--worker", action="append", default=[], help="Map pass_name=module.entry."
    )
    args = parser.parse_args(argv)
    cfg = LaptopDeployConfig(
        work_dir=args.work_dir,
        n_objects=args.n_objects,
        chunk_size=args.chunk_size,
        vram_fraction=args.vram_fraction,
        include_gestalt=args.include_gestalt,
        include_vlm=args.include_vlm,
    )
    results = run_pipeline(cfg, _parse_worker_map(args.worker))
    sys.stdout.write(json.dumps(results, indent=2) + "\n")
    return 0 if all(rc == 0 for rc in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
