"""Score localised substructure anomalies over spatial patches."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

_MAD_SCALE = 1.4826
_NDIM_3D = 3
_NDIM_4D = 4
_CHANNEL_LAST_LIMIT = 4
_MIN_MUSC_OBJECTS = 2
_PEAK_SIGMA_OFFSET = 2.0
_CHECKER_PHASES = ((0, 0), (0, 1), (1, 0), (1, 1))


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
    area_root = math.sqrt(patch_size * patch_size)
    return np.stack(
        [
            _mask_one_image(cropped[i], flat[i], sigma=sigma, area_root=area_root)
            for i in range(n_obj)
        ],
        axis=0,
    )


def _unit_tokens(
    tokens: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    arr = np.asarray(tokens, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    nonzero = (norms[..., 0] > 0.0) & np.isfinite(norms[..., 0])
    safe = np.where(norms > 0.0, norms, 1.0)
    return np.where(nonzero[..., None], arr / safe, 0.0), nonzero


def _score_one_image(
    query: npt.NDArray[np.float64],
    ref: npt.NDArray[np.float64],
    *,
    k: int,
    top_q: int,
) -> tuple[float, npt.NDArray[np.float64]]:
    # Dense matmul is exact here. Chunk or index past ~50k patches.
    dist = 1.0 - np.clip(query @ ref.T, -1.0, 1.0)
    k_eff = min(k, dist.shape[1])
    p_scores = np.partition(dist, k_eff - 1, axis=1)[:, :k_eff].mean(axis=1)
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
    """Score localised patch anomalies via sky-masked mutual nearest neighbours."""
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
    owner = np.repeat(np.arange(n_obj), n_patches)[active.ravel()]
    bank = unit[active]
    image_scores = np.zeros(n_obj, dtype=np.float32)
    patch_scores = np.zeros((n_obj, n_patches), dtype=np.float32)
    for i in range(n_obj):
        q_idx = np.flatnonzero(active[i])
        if len(q_idx) == 0 or not np.any(owner != i):
            continue
        image_scores[i], patch_scores[i, q_idx] = _score_one_image(
            unit[i, q_idx], bank[owner != i], k=k, top_q=top_q
        )
    return image_scores, patch_scores


def _normalize_weights(
    weights: npt.NDArray[np.floating[Any]] | None,
    shape: tuple[int, int, int, int],
) -> npt.NDArray[np.float64]:
    if weights is None:
        return np.ones(shape, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == _NDIM_3D and w.shape == (shape[0], shape[2], shape[3]):
        w = w[:, None, :, :]
    w_broad = np.broadcast_to(w, shape).copy()
    return np.where(np.isfinite(w_broad) & (w_broad > 0.0), w_broad, 0.0)


def _patch_weighted_rms(
    diff: npt.NDArray[np.float64],
    w_pos: npt.NDArray[np.float64],
    patch_size: int,
) -> npt.NDArray[np.float32]:
    n_obj, n_ch, height, width = diff.shape
    grid = (
        n_obj,
        n_ch,
        height // patch_size,
        patch_size,
        width // patch_size,
        patch_size,
    )
    safe_diff = np.where((w_pos > 0.0) & np.isfinite(diff), diff, 0.0)
    num = (w_pos * (safe_diff**2)).reshape(grid).sum(axis=(1, 3, 5))
    den = (w_pos > 0.0).reshape(grid).sum(axis=(1, 3, 5))
    rms = np.zeros_like(num, dtype=np.float64)
    np.sqrt(num, out=rms, where=den > 0)
    np.divide(rms, np.sqrt(np.maximum(den, 1)), out=rms, where=den > 0)
    return rms.astype(np.float32)


def _checker_reconstruct(
    arr: npt.NDArray[np.float64],
    predict_fn: Callable[
        [npt.NDArray[np.float64], npt.NDArray[np.bool_]],
        npt.NDArray[np.floating[Any]],
    ],
    patch_size: int,
) -> npt.NDArray[np.float64]:
    n_obj, height, width = arr.shape[0], arr.shape[-2], arr.shape[-1]
    grid_h, grid_w = height // patch_size, width // patch_size
    recon = np.zeros_like(arr)
    for dr, dc in _CHECKER_PHASES:
        patch_mask = np.zeros((grid_h, grid_w), dtype=np.bool_)
        patch_mask[dr::2, dc::2] = True
        pix_mask = np.repeat(
            np.repeat(patch_mask, patch_size, axis=0), patch_size, axis=1
        )
        masked = arr.copy()
        masked[..., pix_mask] = 0.0
        batch_mask = np.broadcast_to(pix_mask, (n_obj, height, width)).copy()
        pred = np.asarray(predict_fn(masked, batch_mask), dtype=np.float64)
        recon[..., pix_mask] = pred[..., pix_mask]
    return recon


def checkerboard_residual(
    images: npt.NDArray[np.floating[Any]],
    predict_fn: Callable[
        [npt.NDArray[np.float64], npt.NDArray[np.bool_]],
        npt.NDArray[np.floating[Any]],
    ],
    *,
    weights: npt.NDArray[np.floating[Any]] | None = None,
    patch_size: int = 8,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Reconstruct every patch from its neighbours via four checkerboard passes."""
    arr = np.asarray(images, dtype=np.float64)
    if arr.ndim not in (_NDIM_3D, _NDIM_4D):
        msg = f"Expected (N, H, W) or (N, C, H, W) images, got shape {arr.shape}."
        raise ValueError(msg)
    height, width = arr.shape[-2], arr.shape[-1]
    if patch_size < 1 or height % patch_size != 0 or width % patch_size != 0:
        msg = (
            f"Image size {(height, width)} must be divisible by "
            f"patch_size {patch_size}."
        )
        raise ValueError(msg)
    diff = arr - _checker_reconstruct(arr, predict_fn, patch_size)
    diff_4d = diff[:, None, :, :] if diff.ndim == _NDIM_3D else diff
    w_pos = _normalize_weights(weights, diff_4d.shape)
    patch_map = _patch_weighted_rms(diff_4d, w_pos, patch_size)
    return patch_map.max(axis=(1, 2)), patch_map
