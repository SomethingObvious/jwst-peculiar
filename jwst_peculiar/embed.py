"""Compute Zoobot embeddings for every field's stamps.

Each stamp is embedded in its eight turns and mirror images, and the mean is
normalised so an embedding does not depend on which way the object faces.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from typing import TYPE_CHECKING, cast

from huggingface_hub import constants, try_to_load_from_cache
import numpy as np
import timm
import torch

from jwst_peculiar.config import written

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import numpy.typing as npt

    from jwst_peculiar.config import Config

BATCH = 32
ENCODERS = {
    **{
        size: f"hf_hub:mwalmsley/zoobot-encoder-convnext_{size}"
        for size in ("nano", "small", "base")
    },
    "euclid-mae": "hf_hub:mwalmsley/euclid-dr1-mae",
    "greyscale": "hf_hub:mwalmsley/zoobot-encoder-greyscale-convnext_nano",
}


def resolve_device(spec: str) -> torch.device:
    """Find the device a --device value names and fail early when it is not there."""
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(spec)
    if device.type == "cuda" and not torch.cuda.is_available():
        msg = f"--device {spec} asks for CUDA, but torch can't see a CUDA device"
        raise RuntimeError(msg)
    if device.type == "mps" and not torch.backends.mps.is_available():
        msg = f"--device {spec} asks for MPS, but it isn't available here"
        raise RuntimeError(msg)
    return device


def load_encoder(size: str, device: torch.device) -> torch.nn.Module:
    """Return a Zoobot encoder with its classifier head removed."""
    repo = ENCODERS[size].removeprefix("hf_hub:")

    def have(name: str) -> bool:
        return isinstance(try_to_load_from_cache(repo, name), str)

    # Zoobot's encoders ship pytorch_model.bin, but timm looks for safetensors first.
    cached = have("config.json") and (
        have("model.safetensors") or have("pytorch_model.bin")
    )
    # Otherwise the hub checks for a newer copy first, and without internet that
    # takes five retries per file before it falls back to the cache anyway.
    was = constants.HF_HUB_OFFLINE
    constants.HF_HUB_OFFLINE = was or cached
    try:
        net: torch.nn.Module = timm.create_model(
            ENCODERS[size], pretrained=True, num_classes=0
        )
    except OSError as err:
        msg = (
            f"Couldn't load {ENCODERS[size]} ({err}). The first embed downloads it from"
            " the Hugging Face hub, so it needs the internet once."
        )
        raise SystemExit(msg) from err
    finally:
        constants.HF_HUB_OFFLINE = was
    return net.eval().to(device)


def _over_views(
    stamps: npt.NDArray[np.uint8],
    f: Callable[[torch.Tensor], torch.Tensor],
    *,
    device: torch.device,
) -> torch.Tensor:
    # Return the mean of f over each stamp's four turns and their mirror images.
    out = []
    amp = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode(), amp:
        # Run once even with no stamps so a tile with no objects gets (0, d)
        # rows.
        for i in range(0, max(len(stamps), 1), BATCH):
            # Copy the slice because the stamps are a read-only memory map.
            chunk = np.array(stamps[i : i + BATCH])
            x = torch.from_numpy(chunk).to(device).float().div(255).permute(0, 3, 1, 2)
            turns = [torch.rot90(x, k, (2, 3)) for k in range(4)]
            views = turns + [v.flip(3) for v in turns]
            out.append(torch.stack([f(v).float() for v in views]).mean(0).cpu())
    return torch.cat(out)


def embed(
    stamps: npt.NDArray[np.uint8], net: torch.nn.Module, *, device: torch.device
) -> npt.NDArray[np.float32]:
    """Embed (n, N, N, 3) uint8 stamps as the mean over eight orientations."""
    return torch.nn.functional.normalize(
        _over_views(stamps, net, device=device), dim=1
    ).numpy()


def _resolve_band_device(
    model: torch.nn.Module | None, device: torch.device | str | None
) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return resolve_device(device)
    if model is not None:
        param = next(model.parameters(), None)
        return param.device if param is not None else torch.device("cpu")
    return resolve_device("auto")


def _over_views_single(
    band: npt.NDArray[np.generic],
    net: torch.nn.Module,
    *,
    device: torch.device,
) -> torch.Tensor:
    out: list[torch.Tensor] = []
    scale = 255.0 if np.issubdtype(band.dtype, np.integer) else 1.0
    amp = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode(), amp:
        for i in range(0, max(len(band), 1), BATCH):
            chunk = np.array(band[i : i + BATCH], dtype=np.float32) / scale
            x = torch.from_numpy(chunk).to(device).unsqueeze(1)
            turns = [torch.rot90(x, k, (2, 3)) for k in range(4)]
            views = turns + [v.flip(3) for v in turns]
            out.append(torch.stack([net(v).float() for v in views]).mean(0).cpu())
    return torch.cat(out)


def embed_per_band(
    bands_array: npt.NDArray[np.generic],
    *,
    model: torch.nn.Module | None = None,
    device: torch.device | str | None = None,
) -> npt.NDArray[np.float32]:
    """Embed (n, n_bands, H, W) greyscale stamps per band as unit vectors."""
    expected_dims = 4
    if bands_array.ndim != expected_dims:
        msg = f"Expected (N_obj, N_bands, H, W) array, got shape {bands_array.shape}."
        raise ValueError(msg)
    target = _resolve_band_device(model, device)
    net = (
        load_encoder("greyscale", target) if model is None else model.eval().to(target)
    )
    parts = [
        torch.nn.functional.normalize(
            _over_views_single(bands_array[:, b], net, device=target), dim=1
        )
        for b in range(bands_array.shape[1])
    ]
    if not parts:
        return np.zeros((bands_array.shape[0], 0), dtype=np.float32)
    return torch.cat(parts, dim=1).numpy().astype(np.float32, copy=False)


def classifier() -> torch.nn.Sequential:
    """Return Zoobot nano's shape with a one-unit head, as artefact models are saved."""
    net = timm.create_model("convnext_nano", pretrained=False, num_classes=0)
    return torch.nn.Sequential(net, torch.nn.Linear(cast("int", net.num_features), 1))


def artefact_chances(
    path: Path, tiles: dict[str, npt.NDArray[np.uint8]], *, device: torch.device
) -> tuple[npt.NDArray[np.float32], float]:
    """Return each tile's mean chance of being an artefact, and the cut saved with them.

    `tiles` holds the same candidates drawn each way the file has a model for. A
    file can hold several models for one drawing, such as `peak`, `peak.1`, and
    so on, trained alike from different seeds, and they are averaged.

    Returns:
        Mean artefact probabilities per tile and the saved threshold.

    Raises:
        SystemExit: If the checkpoint has no models matching the keys of `tiles`.
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    pairs = [
        (key, drawn)
        for which, drawn in tiles.items()
        for key in saved
        if key.split(".")[0] == which
    ]
    if not pairs:
        msg = f"{path} has no models matching {sorted(tiles)}."
        raise SystemExit(msg)
    net = classifier().eval().to(device)

    # Run sigmoid in fp32 so bf16 autocast does not quantise probabilities.
    def chance(v: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(net(v).float())

    out = []
    for key, drawn in pairs:
        net.load_state_dict(saved[key])
        out.append(_over_views(drawn, chance, device=device)[:, 0])
    return torch.stack(out).mean(0).numpy(), float(saved["cut"])


def main(cfg: Config, argv: list[str]) -> int:
    """Embed every cut field that has no embeddings yet."""
    p = argparse.ArgumentParser(prog="jwst-peculiar embed CONFIG")
    p.add_argument("--encoder", choices=ENCODERS, default="nano")
    p.add_argument("--redo", action="store_true", help="embed fields already embedded")
    a = p.parse_args(argv)
    fields = cfg.cut_fields()
    device = resolve_device(cfg.device)
    net = load_encoder(a.encoder, device)
    name = "embeddings.npy" if a.encoder == "nano" else f"embeddings_{a.encoder}.npy"
    for field in fields:
        folder = cfg.out / "fields" / field
        target = folder / name
        if a.redo or not target.exists():
            stamps = np.load(folder / "stamps.npy", mmap_mode="r")
            rows = embed(stamps, net, device=device).astype(np.float32)
            with written(target) as tmp:
                np.save(tmp, rows)
            print(f"{folder.name}: {len(stamps)} stamps embedded", flush=True)
    return 0
