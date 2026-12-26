"""Run CU-efficient patch OOD scoring on a Colab L4."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import sys
import tarfile
import time

import numpy as np
import timm
import torch

from jwst_peculiar.embed import ENCODERS
from jwst_peculiar.patch_ood import (
    MAX_BANK_PATCHES,
    musc_patch_scores,
    source_patch_mask,
)

MIN_COHORT = 8
COHORT_SIZE = 128
DEFAULT_PATCH_SIZE = 8
TOKENS_3D = 3


@dataclass(frozen=True)
class RunConfig:
    """This configuration holds paths and hyperparameters for one Colab L4 run."""

    drive_dir: Path
    stamps_tar: str = "primer_stamps.tar"
    run_euclid_patch_ood: bool = True
    patch_batch: int = 256


def unpack_to_local(drive_dir: Path, tar_name: str, dest: Path) -> Path:
    """Copy one uncompressed tar from Drive to local SSD and unpack it."""
    src = drive_dir / tar_name
    if not src.exists():
        msg = f"Missing {src} on Drive."
        raise FileNotFoundError(msg)
    if dest.exists():
        return dest
    t0 = time.monotonic()
    tmp_dest = dest.with_name(f"{dest.name}.tmp")
    if tmp_dest.exists():
        shutil.rmtree(tmp_dest)
    tmp_dest.mkdir(parents=True, exist_ok=True)
    local_tar = dest.parent / tar_name
    shutil.copy2(src, local_tar)
    try:
        with tarfile.open(local_tar, "r") as archive:
            archive.extractall(tmp_dest, filter="data")
        tmp_dest.replace(dest)
    except BaseException:
        shutil.rmtree(tmp_dest, ignore_errors=True)
        raise
    finally:
        local_tar.unlink(missing_ok=True)
    sys.stdout.write(
        f"Unpacked {tar_name} to {dest} in {time.monotonic() - t0:.1f}s\n",
    )
    return dest


def _strip_cls(feat: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Drop a leading CLS token when present and return the grid side length."""
    if feat.ndim != TOKENS_3D:
        return feat, 0
    n_tok = int(feat.shape[1])
    side_cls = round((n_tok - 1) ** 0.5)
    if side_cls * side_cls + 1 == n_tok:
        return feat[:, 1:, :], side_cls
    side = round(n_tok**0.5)
    return (feat, side) if side * side == n_tok else (feat, 0)


def _field_tokens(
    net: torch.nn.Module,
    sf: Path,
    *,
    batch_size: int,
    patch_size: int | None,
) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Extract float16 spatial patch tokens and a sky mask for one stamp file."""
    first_param = next(net.parameters(), None)
    device = first_param.device if first_param is not None else torch.device("cpu")
    stamps = np.load(sf, mmap_mode="r")
    batches: list[np.ndarray] = []
    mask_batches: list[np.ndarray] = []
    for start in range(0, len(stamps), batch_size):
        chunk = np.array(stamps[start : start + batch_size])
        x = (
            torch
            .from_numpy(chunk)
            .permute(0, 3, 1, 2)
            .to(device, non_blocking=True)
            .float()
        )
        feat, side = _strip_cls(net.forward_features(x / 255.0))  # type: ignore[operator]
        if patch_size is None and side > 0:
            patch_size = int(stamps.shape[1]) // side
        batches.append(feat.float().cpu().numpy().astype(np.float16))
        # Mask each batch to avoid materializing the full field as float64 on host RAM.
        mask_batches.append(
            source_patch_mask(chunk, patch_size=patch_size or DEFAULT_PATCH_SIZE)
        )
    return (
        np.concatenate(batches, axis=0),
        np.concatenate(mask_batches, axis=0),
        patch_size,
    )


def _extract_tokens(
    net: torch.nn.Module,
    stamp_files: list[Path],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract float16 spatial patch tokens and sky masks across stamp files."""
    first_param = next(net.parameters(), None)
    dev_type = first_param.device.type if first_param is not None else "cpu"
    all_tokens: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    patch_size: int | None = None
    with (
        torch.inference_mode(),
        torch.autocast(dev_type, dtype=torch.bfloat16, enabled=dev_type == "cuda"),
    ):
        for sf in stamp_files:
            if len(np.load(sf, mmap_mode="r")) == 0:
                continue
            tok, mask, patch_size = _field_tokens(
                net,
                sf,
                batch_size=batch_size,
                patch_size=patch_size,
            )
            all_tokens.append(tok)
            all_masks.append(mask)
    if not all_tokens:
        return np.zeros((0, 0, 0), dtype=np.float16), np.zeros((0, 0), dtype=bool)
    tokens = np.concatenate(all_tokens, axis=0)
    masks = np.concatenate(all_masks, axis=0)
    if masks.shape[1] != tokens.shape[1]:
        msg = f"Mask patch count {masks.shape[1]} != token count {tokens.shape[1]}"
        raise ValueError(msg)
    return tokens, masks


def _score_cohorts(tokens: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Run MuSc patch scoring in shuffled bounded cohorts to stay within bank limits."""
    if len(tokens) < 2:  # noqa: PLR2004 MuSc needs at least two objects to compare.
        return np.zeros(len(tokens), dtype=np.float32)
    cohort_size = min(
        COHORT_SIZE, max(MIN_COHORT, MAX_BANK_PATCHES // max(1, int(tokens.shape[1])))
    )
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(tokens))
    scores = np.zeros(len(tokens), dtype=np.float32)
    for start in range(0, len(perm), cohort_size):
        idx = perm[start : start + cohort_size]
        short_tail = len(idx) < MIN_COHORT and start > 0
        if short_tail:
            idx = perm[-cohort_size:]
        sc, _ = musc_patch_scores(
            tokens[idx].astype(np.float32),
            masks=masks[idx],
            k=5,
            top_q=3,
        )
        if short_tail:
            tail = len(perm) - start
            scores[perm[start:]] = sc[-tail:].astype(np.float32)
        else:
            scores[idx] = sc.astype(np.float32)
    return scores


def _write_field_patch_ood(
    fields_out: Path,
    stamp_files: list[Path],
    *,
    counts: list[int],
    scores: np.ndarray,
) -> None:
    off = 0
    for sf, count in zip(stamp_files, counts, strict=True):
        fdir = fields_out / sf.parent.name
        fdir.mkdir(parents=True, exist_ok=True)
        np.save(fdir / "patch_ood.npy", scores[off : off + count])
        off += count


def run_euclid_patch_ood(work: Path, out_dir: Path, batch_size: int = 256) -> Path:
    """Compute euclid-dr1-mae localised patch OOD scores per field."""
    net = (
        timm
        .create_model(
            ENCODERS["euclid-mae"],
            pretrained=True,
            num_classes=0,
        )
        .eval()
        .to(torch.device("cuda"))
    )
    stamp_files = sorted(work.glob("fields/*/stamps.npy"))
    if not stamp_files:
        msg = f"No fields/*/stamps.npy found in {work}"
        raise FileNotFoundError(msg)
    t0 = time.monotonic()
    counts = [len(np.load(sf, mmap_mode="r")) for sf in stamp_files]
    tokens, masks = _extract_tokens(net, stamp_files, batch_size)
    scores = _score_cohorts(tokens, masks)
    fields_out = out_dir / "fields"
    _write_field_patch_ood(fields_out, stamp_files, counts=counts, scores=scores)
    elapsed = time.monotonic() - t0
    sys.stdout.write(
        f"Saved per-field patch_ood.npy under {fields_out} ({len(scores)} objects) "
        f"in {elapsed:.1f}s\n",
    )
    return fields_out


def run(cfg: RunConfig, *, local_dir: Path = Path("/content")) -> None:
    """Run enabled GPU jobs on a Colab L4 hosted runtime."""
    if not torch.cuda.is_available():
        msg = "No GPU attached. Pick L4 under Runtime -> Change runtime type."
        raise RuntimeError(msg)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    sys.stdout.write(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)\n")
    if "H100" in gpu_name:
        sys.stdout.write(
            "Warning: H100 burns ~11x more CU/hr than L4 for ~2.6x less work/CU.\n",
        )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    out_dir = cfg.drive_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.run_euclid_patch_ood:
        work = unpack_to_local(cfg.drive_dir, cfg.stamps_tar, local_dir / "work_stamps")
        run_euclid_patch_ood(work, out_dir, cfg.patch_batch)
