"""Score localised substructure anomalies over spatial patches."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

_MAD_SCALE = 1.4826
_NDIM_3D = 3
_NDIM_4D = 4
_CHANNEL_LAST_LIMIT = 4
_MIN_MUSC_OBJECTS = 2
_PEAK_SIGMA_OFFSET = 2.0
MAX_BANK_PATCHES = 65_536


def _to_luminance(images: npt.NDArray[np.generic]) -> npt.NDArray[np.float64]:
    arr = np.asarray(images, dtype=np.float64)
    if arr.ndim == _NDIM_3D:
        return arr
    if arr.ndim == _NDIM_4D:
        # Handle both (N, H, W, C) RGB stamps and (N, C, H, W) multi-band stacks.
        if arr.shape[-1] <= _CHANNEL_LAST_LIMIT and arr.shape[1] > _CHANNEL_LAST_LIMIT:
            return arr.mean(axis=-1)
        return arr.mean(axis=1)
    msg = f"Expected 3D or 4D image batch, got shape {arr.shape}."
    raise ValueError(msg)


def _mask_one_image(
    img: npt.NDArray[np.float64],
    patches: npt.NDArray[np.float64],
    *,
    sigma: float,
    area_root: float,
) -> npt.NDArray[np.bool_]:
    med = float(np.median(img))
    noise = _MAD_SCALE * float(np.median(np.abs(img - med)))
    centered = patches - med
    if noise <= 0.0:
        return np.asarray(centered.max(axis=1) > 0.0, dtype=np.bool_)
    above_mean = centered.mean(axis=1) > sigma * noise / area_root
    above_peak = centered.max(axis=1) > (sigma + _PEAK_SIGMA_OFFSET) * noise
    return np.asarray(above_mean | above_peak, dtype=np.bool_)


def source_patch_mask(
    images: npt.NDArray[np.generic],
    *,
    patch_size: int = 16,
    sigma: float = 2.0,
) -> npt.NDArray[np.bool_]:
    """Return a boolean (N, P) mask separating source patches from background sky."""
    if patch_size < 1:
        msg = f"patch_size must be positive, got {patch_size}."
        raise ValueError(msg)
    lum = _to_luminance(images)
    n_obj, height, width = lum.shape
    grid_h, grid_w = height // patch_size, width // patch_size
    if grid_h < 1 or grid_w < 1:
        msg = f"Image size {(height, width)} is smaller than patch_size {patch_size}."
        raise ValueError(msg)
    cropped = lum[:, : grid_h * patch_size, : grid_w * patch_size]
    flat = (
        cropped
        .reshape(n_obj, grid_h, patch_size, grid_w, patch_size)
        .transpose(0, 1, 3, 2, 4)
        .reshape(n_obj, grid_h * grid_w, patch_size * patch_size)
    )
    area_root = float(patch_size)
    return np.stack(
        [
            _mask_one_image(cropped[i], flat[i], sigma=sigma, area_root=area_root)
            for i in range(n_obj)
        ],
        axis=0,
    )


def _unit_tokens(
    tokens: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    arr = np.asarray(tokens, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    nonzero = (norms[..., 0] > 0.0) & np.isfinite(norms[..., 0])
    safe = np.where(norms > 0.0, norms, np.float32(1.0))
    unit = np.where(nonzero[..., None], arr / safe, np.float32(0.0))
    return np.asarray(unit, dtype=np.float32), nonzero


def _score_one_image(
    bank: npt.NDArray[np.float32],
    own: tuple[int, int],
    *,
    k: int,
    top_q: int,
) -> tuple[float, npt.NDArray[np.float32]]:
    start, stop = own
    sim = np.clip(bank[start:stop] @ bank.T, np.float32(-1.0), np.float32(1.0))
    dist = np.asarray(np.float32(1.0) - sim, dtype=np.float32)
    dist[:, start:stop] = np.inf
    k_eff = min(k, len(bank) - (stop - start))
    p_scores = np.asarray(
        np.partition(dist, k_eff - 1, axis=1)[:, :k_eff].mean(axis=1),
        dtype=np.float32,
    )
    q_eff = min(top_q, len(p_scores))
    top_vals = np.partition(p_scores, len(p_scores) - q_eff)[-q_eff:]
    return float(top_vals.mean()), p_scores


def _active_mask(
    nonzero: npt.NDArray[np.bool_],
    masks: npt.NDArray[np.bool_] | None,
) -> npt.NDArray[np.bool_]:
    if masks is None:
        return nonzero
    mask_arr = np.asarray(masks, dtype=np.bool_)
    if mask_arr.shape != nonzero.shape:
        msg = f"Mask shape {mask_arr.shape} does not match {nonzero.shape}."
        raise ValueError(msg)
    return mask_arr & nonzero


def musc_patch_scores(
    tokens: npt.NDArray[np.floating[Any]],
    *,
    masks: npt.NDArray[np.bool_] | None = None,
    k: int = 5,
    top_q: int = 3,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Score localised patch anomalies via sky-masked nearest neighbours."""
    if tokens.ndim != _NDIM_3D:
        msg = f"Expected (N, P, D) tokens, got shape {tokens.shape}."
        raise ValueError(msg)
    n_obj, n_patches, _ = tokens.shape
    if n_obj < _MIN_MUSC_OBJECTS or k < 1 or top_q < 1:
        msg = (
            "Need at least 2 objects and positive k/top_q, "
            f"got N={n_obj}, k={k}, top_q={top_q}."
        )
        raise ValueError(msg)
    unit, nonzero = _unit_tokens(tokens)
    active = _active_mask(nonzero, masks)
    bank = unit[active]
    if len(bank) > MAX_BANK_PATCHES:
        msg = (
            f"Active patch bank has {len(bank)} patches, exceeding "
            f"{MAX_BANK_PATCHES}. Score in smaller cohorts."
        )
        raise ValueError(msg)
    offsets = np.cumsum(active.sum(axis=1), dtype=np.intp)
    image_scores = np.zeros(n_obj, dtype=np.float32)
    patch_scores = np.zeros((n_obj, n_patches), dtype=np.float32)
    for i in range(n_obj):
        own = (int(offsets[i - 1]) if i else 0, int(offsets[i]))
        if own[0] == own[1] or own[1] - own[0] == len(bank):
            continue
        image_scores[i], patch_scores[i, np.flatnonzero(active[i])] = _score_one_image(
            bank, own, k=k, top_q=top_q
        )
    return image_scores, patch_scores
