"""Run CU-efficient patch OOD and native multi-band MAE training on a Colab L4."""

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
from jwst_peculiar.native_fits import NativeFitsMAE
from jwst_peculiar.patch_ood import musc_patch_scores, source_patch_mask

MIN_COHORT = 8
COHORT_SIZE = 128
CHECKPOINT_EVERY = 10
DEFAULT_PATCH_SIZE = 8
TOKENS_3D = 3


@dataclass(frozen=True)
class RunConfig:
    """This configuration holds paths and hyperparameters for one Colab L4 run."""

    drive_dir: Path
    stamps_tar: str = "primer_stamps.tar"
    native_npz: str = "native_cutouts.npz"
    run_euclid_patch_ood: bool = True
    run_native_fits_mae: bool = False
    patch_batch: int = 256
    mae_epochs: int = 80
    mae_batch: int = 256
    mae_lr: float = 3e-4


def unpack_to_local(drive_dir: Path, tar_name: str, dest: Path) -> Path:
    """Copy one uncompressed tar from Drive to local SSD and unpack it."""
    src = drive_dir / tar_name
    if not src.exists():
        msg = f"Missing {src} on Drive."
        raise FileNotFoundError(msg)
    if dest.exists():
        return dest
    t0 = time.monotonic()
    dest.mkdir(parents=True, exist_ok=True)
    local_tar = dest.parent / tar_name
    shutil.copy2(src, local_tar)
    with tarfile.open(local_tar, "r") as archive:
        archive.extractall(dest, filter="data")
    local_tar.unlink()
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
    device = torch.device("cuda")
    stamps = np.load(sf, mmap_mode="r")
    batches: list[np.ndarray] = []
    for start in range(0, len(stamps), batch_size):
        raw = torch.from_numpy(np.array(stamps[start : start + batch_size]))
        x = raw.permute(0, 3, 1, 2).to(device, non_blocking=True).float()
        feat, side = _strip_cls(net.forward_features(x / 255.0))  # type: ignore[operator]
        if patch_size is None and side > 0:
            patch_size = int(stamps.shape[1]) // side
        batches.append(feat.float().cpu().numpy().astype(np.float16))
    ps = patch_size or DEFAULT_PATCH_SIZE
    mask = source_patch_mask(np.asarray(stamps), patch_size=ps)
    return np.concatenate(batches, axis=0), mask, patch_size


def _extract_tokens(
    net: torch.nn.Module,
    stamp_files: list[Path],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract float16 spatial patch tokens and sky masks across stamp files."""
    all_tokens: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    patch_size: int | None = None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for sf in stamp_files:
            tok, mask, patch_size = _field_tokens(
                net,
                sf,
                batch_size=batch_size,
                patch_size=patch_size,
            )
            all_tokens.append(tok)
            all_masks.append(mask)
    tokens = np.concatenate(all_tokens, axis=0)
    masks: np.ndarray | None = np.concatenate(all_masks, axis=0)
    if masks is not None and masks.shape[1] != tokens.shape[1]:
        masks = None
    return tokens, masks


def _score_cohorts(tokens: np.ndarray, masks: np.ndarray | None) -> np.ndarray:
    """Run MuSc patch scoring in shuffled 128-object cohorts to bound memory."""
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(tokens))
    scores = np.zeros(len(tokens), dtype=np.float32)
    for start in range(0, len(perm), COHORT_SIZE):
        idx = perm[start : start + COHORT_SIZE]
        if len(idx) < MIN_COHORT:
            idx = perm[-COHORT_SIZE:]
        m_sub = masks[idx] if masks is not None else None
        sc, _ = musc_patch_scores(
            tokens[idx].astype(np.float32),
            masks=m_sub,
            k=5,
            top_q=3,
        )
        scores[idx] = sc.astype(np.float32)
    return scores


def run_euclid_patch_ood(work: Path, out_dir: Path, batch_size: int = 256) -> Path:
    """Compute euclid-dr1-mae localised patch OOD scores and write patch_ood.npy."""
    device = torch.device("cuda")
    net = timm.create_model(
        ENCODERS["euclid-mae"],
        pretrained=True,
        num_classes=0,
    )
    net = net.eval().to(device)
    compiled = torch.compile(net, mode="reduce-overhead")
    stamp_files = sorted(work.glob("fields/*/stamps.npy"))
    if not stamp_files:
        msg = f"No fields/*/stamps.npy found in {work}"
        raise FileNotFoundError(msg)
    t0 = time.monotonic()
    tokens, masks = _extract_tokens(compiled, stamp_files, batch_size)  # type: ignore[arg-type]
    scores = _score_cohorts(tokens, masks)
    dest = out_dir / "patch_ood.npy"
    np.save(dest, scores)
    elapsed = time.monotonic() - t0
    sys.stdout.write(f"Saved {dest} ({len(scores)} objects) in {elapsed:.1f}s\n")
    return dest


def _train_epoch(
    compiled: torch.nn.Module,
    model: NativeFitsMAE,
    *,
    opt: torch.optim.Optimizer,
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    batch_size: int,
) -> float:
    """Run one BF16 training epoch of NativeFitsMAE and return the mean loss."""
    flux, wht, waves_gpu = tensors
    device = waves_gpu.device
    perm = torch.randperm(len(flux))
    total, steps = 0.0, 0
    for start in range(0, len(flux), batch_size):
        idx = perm[start : start + batch_size]
        fb = flux[idx].to(device, non_blocking=True)
        wb = wht[idx].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = compiled(fb, wb, waves_gpu, mask_ratio=0.75)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += float(loss.item())
        steps += 1
    return total / max(steps, 1)


def _load_mae_data(
    cfg: RunConfig,
    local_dir: Path,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Copy the multi-band cutout npz to local SSD and return tensors."""
    src = cfg.drive_dir / cfg.native_npz
    if not src.exists():
        msg = f"Missing {src} on Drive."
        raise FileNotFoundError(msg)
    local_npz = local_dir / cfg.native_npz
    if not local_npz.exists():
        shutil.copy2(src, local_npz)
    data = np.load(local_npz)
    return (
        torch.from_numpy(data["flux"].astype(np.float32)),
        torch.from_numpy(data["wht"].astype(np.float32)),
        torch.from_numpy(data["wavelengths"].astype(np.float32)).to(device),
    )


def run_native_fits_mae(cfg: RunConfig, out_dir: Path, local_dir: Path) -> Path:
    """Train NativeFitsMAE in BF16 on local SSD cutouts with Drive checkpoints."""
    device = torch.device("cuda")
    tensors = _load_mae_data(cfg, local_dir, device)
    model = NativeFitsMAE(
        img_size=int(tensors[0].shape[-1]),
        patch_size=DEFAULT_PATCH_SIZE,
        embed_dim=256,
        depth=6,
        heads=8,
    ).to(device)
    ckpt = out_dir / "native_fits_mae.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    compiled = torch.compile(model, mode="reduce-overhead")
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.mae_lr,
        weight_decay=0.05,
        fused=True,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.mae_epochs)
    t0 = time.monotonic()
    for epoch in range(1, cfg.mae_epochs + 1):
        loss = _train_epoch(
            compiled,  # type: ignore[arg-type]
            model,
            opt=opt,
            tensors=tensors,
            batch_size=cfg.mae_batch,
        )
        sched.step()
        if epoch % CHECKPOINT_EVERY == 0 or epoch == cfg.mae_epochs:
            torch.save(model.state_dict(), ckpt)
            elapsed = time.monotonic() - t0
            sys.stdout.write(
                f"epoch {epoch:03d}/{cfg.mae_epochs} loss={loss:.4f} {elapsed:.0f}s\n",
            )
    return ckpt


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
    if cfg.run_native_fits_mae:
        run_native_fits_mae(cfg, out_dir, local_dir)
