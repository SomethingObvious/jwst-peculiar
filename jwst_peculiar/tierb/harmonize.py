"""Provide the shared cloud and laptop radiometric harmoniser and deduplicator.

This module also defines the split manifest.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import TYPE_CHECKING, Any, overload
import zlib

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]
    Float32s = npt.NDArray[np.float32]
    Bools = npt.NDArray[np.bool_]
    Ints = npt.NDArray[np.intp]

MJY_SR_TO_NJY_ARCSEC2 = 23504.4305391
AB_ZERO_NJY = 3631.0e9
REF_PIX_ARCSEC = 0.03
REF_PIX_AREA = REF_PIX_ARCSEC**2
# This factor turns MJy/sr into nJy per 0.03-arcsec pixel.
MJY_SR_TO_NJY_PIX = MJY_SR_TO_NJY_ARCSEC2 * REF_PIX_AREA
CANONICAL_F0 = 10.0
MAD_TO_SIGMA = 1.4826
MIN_VALID_WHT = 1e-30
MIN_VAR_FLOOR = 1e-24
MAX_FINITE_FLUX = 3.38e38
COVERAGE_THRESHOLD = 0.5
INT_SLICE_TOL = 0.02
ROT_SLICE_TOL = 1e-3
DEFAULT_ALPHA_SYS = 0.02
TRANSIENT_EPS_VAR = 0.02
DEDUP_MAX_DIAMETER_ARCSEC = 0.55
BLIND_LOCKOUT_ARCSEC = 60.0
TRAIN_VAL_BUFFER_ARCSEC = 10.0
SKY_CLUSTER_DEG = 1.0
FWHM_TO_SIGMA = 1.0 / 2.354820045
MIN_BEAM_COVER = 0.90
AUTOCORR_HALF = 4
MIN_SKY_PIX = 32
QUARTILE_DEPTH_RATIO = 4.0
# Grizli / DJA JWST drizzle pixfrac default (STScI pipeline default is 1.0).
DRIZZLE_PIXFRAC = 0.8
FP24_MASK = np.uint32(0xFFFFFF00)
BF16_MASK = np.uint32(0xFFFF0000)


@dataclass(frozen=True)
class BandSpec:
    """Store the static optical specification for one JWST NIRCam or MIRI filter."""

    name: str
    lam_um: float
    dlam_um: float
    fwhm_nom_arcsec: float
    native_pix_arcsec: float
    is_miri: bool = False


@dataclass(frozen=True)
class ResampleSpec:
    """Define target geometry for affine exact-area cutout extraction."""

    src_pix_arcsec: float
    dst_pix_arcsec: float
    dst_size: int = 64
    center_xy: tuple[float, float] | None = None
    rot_deg: float = 0.0


@dataclass(frozen=True)
class DedupConfig:
    """Hold parameters for constrained cross-survey union-find deduplication."""

    sigma_ast_arcsec: float = 0.08
    max_diameter_arcsec: float = DEDUP_MAX_DIAMETER_ARCSEC
    sigma_mag: float = 0.25
    bg_mag_width: float = 3.0


def _build_band_registry() -> dict[str, BandSpec]:
    rows: list[tuple[str, float, float, float, float, bool]] = [
        ("f070w", 0.704, 0.128, 0.029, 0.031, False),
        ("f090w", 0.901, 0.194, 0.033, 0.031, False),
        ("f115w", 1.154, 0.225, 0.040, 0.031, False),
        ("f140m", 1.404, 0.142, 0.048, 0.031, False),
        ("f150w", 1.501, 0.318, 0.050, 0.031, False),
        ("f162m", 1.626, 0.168, 0.055, 0.031, False),
        ("f164n", 1.644, 0.020, 0.056, 0.031, False),
        ("f182m", 1.845, 0.238, 0.062, 0.031, False),
        ("f187n", 1.874, 0.024, 0.064, 0.031, False),
        ("f200w", 1.990, 0.461, 0.066, 0.031, False),
        ("f210m", 2.093, 0.205, 0.071, 0.031, False),
        ("f212n", 2.120, 0.027, 0.072, 0.031, False),
        ("f250m", 2.503, 0.181, 0.085, 0.063, False),
        ("f277w", 2.786, 0.672, 0.092, 0.063, False),
        ("f300m", 2.996, 0.318, 0.100, 0.063, False),
        ("f322w2", 3.247, 1.339, 0.108, 0.063, False),
        ("f335m", 3.365, 0.347, 0.111, 0.063, False),
        ("f356w", 3.563, 0.787, 0.116, 0.063, False),
        ("f360m", 3.621, 0.372, 0.120, 0.063, False),
        ("f410m", 4.092, 0.436, 0.137, 0.063, False),
        ("f430m", 4.280, 0.228, 0.142, 0.063, False),
        ("f444w", 4.421, 1.024, 0.145, 0.063, False),
        ("f460m", 4.624, 0.228, 0.151, 0.063, False),
        ("f480m", 4.834, 0.303, 0.160, 0.063, False),
        ("f560w", 5.635, 1.200, 0.207, 0.110, True),
        ("f770w", 7.639, 1.950, 0.269, 0.110, True),
        ("f1000w", 9.954, 1.800, 0.328, 0.110, True),
        ("f1130w", 11.309, 0.730, 0.375, 0.110, True),
        ("f1280w", 12.810, 2.470, 0.420, 0.110, True),
        ("f1500w", 15.064, 2.920, 0.488, 0.110, True),
        ("f1800w", 17.984, 2.950, 0.591, 0.110, True),
        ("f2100w", 20.795, 4.580, 0.674, 0.110, True),
        ("f2550w", 25.365, 3.670, 0.803, 0.110, True),
        ("f2550wr", 25.365, 3.670, 0.803, 0.110, True),
    ]
    return {r[0]: BandSpec(*r) for r in rows}


BAND_REGISTRY: dict[str, BandSpec] = _build_band_registry()


def log_depth(sigma_njy: float) -> float:
    """Return the `m_opt[4]` log depth for a sky sigma in nJy per pixel."""
    return float(np.clip(math.log(max(sigma_njy, 1e-12) / CANONICAL_F0), -6.0, 6.0))


def band_optical_meta(
    band_name: str,
    *,
    pix_arcsec: float,
    sigma_med: float,
    is_wide: bool,
) -> Float32s:
    """Return the 6D optical metadata vector `m_opt` for Engine 1 DOFA."""
    spec = BAND_REGISTRY[band_name.lower()]
    return np.array(
        [
            math.log(spec.lam_um / 2.0),
            math.log(spec.dlam_um / spec.lam_um),
            math.log(max(spec.fwhm_nom_arcsec / max(pix_arcsec, 1e-6), 1e-3)),
            math.log(max(pix_arcsec, 1e-6) / REF_PIX_ARCSEC),
            log_depth(sigma_med),
            1.0 if is_wide else 0.0,
        ],
        dtype=np.float32,
    )


def unit_conversion_factor(
    unit: str,
    *,
    pix_area_arcsec2: float,
    zeropoint_ab: float | None = None,
) -> float:
    """Return the scalar c_u that maps raw mosaic pixels into nJy/arcsec^2."""
    if pix_area_arcsec2 <= 0.0:
        msg = f"pix_area_arcsec2 must be positive, got {pix_area_arcsec2}."
        raise ValueError(msg)
    key = unit.strip().lower()
    table: dict[str, float] = {
        "mjy/sr": MJY_SR_TO_NJY_ARCSEC2,
        "mjysr": MJY_SR_TO_NJY_ARCSEC2,
        "10njy": 10.0 / pix_area_arcsec2,
        "10_njy": 10.0 / pix_area_arcsec2,
        "njy": 1.0 / pix_area_arcsec2,
        "njy/px": 1.0 / pix_area_arcsec2,
        "njy/arcsec2": 1.0,
        "njy_arcsec2": 1.0,
    }
    if key in table:
        return table[key]
    if key in {"zp", "ab_zp"}:
        if zeropoint_ab is None:
            msg = "zeropoint_ab is required when unit='zp'."
            raise ValueError(msg)
        return float((AB_ZERO_NJY * (10.0 ** (-0.4 * zeropoint_ab))) / pix_area_arcsec2)
    msg = f"Unsupported flux unit {unit!r}."
    raise ValueError(msg)


def canonical_surface_brightness(
    flux_raw: npt.NDArray[np.floating[Any]],
    wht_raw: npt.NDArray[np.floating[Any]],
    *,
    unit: str,
    pix_area_arcsec2: float,
    zeropoint_ab: float | None = None,
) -> tuple[Float32s, Float32s]:
    """Convert raw flux and inverse-variance WHT into canonical f_ref and W_ref."""
    c_u = unit_conversion_factor(
        unit, pix_area_arcsec2=pix_area_arcsec2, zeropoint_ab=zeropoint_ab
    )
    scale_ref = c_u * REF_PIX_AREA
    f_arr = np.asarray(flux_raw, dtype=np.float64)
    w_arr = np.asarray(wht_raw, dtype=np.float64)
    valid = np.isfinite(f_arr) & np.isfinite(w_arr) & (w_arr > 0.0)
    f_ref = np.zeros(f_arr.shape, dtype=np.float32)
    w_ref = np.zeros(w_arr.shape, dtype=np.float32)
    f_ref[valid] = np.clip(
        f_arr[valid] * scale_ref, -MAX_FINITE_FLUX, MAX_FINITE_FLUX
    ).astype(np.float32)
    w_ref[valid] = np.clip(
        w_arr[valid] / (scale_ref**2), MIN_VALID_WHT, MAX_FINITE_FLUX
    ).astype(np.float32)
    return f_ref, w_ref


def _slice_bounds(center: float, dst_size: int, limit: int) -> tuple[int, int, int]:
    start = round(center - (dst_size - 1) / 2.0)
    s0, s1 = max(0, start), min(limit, start + dst_size)
    return s0, s1, s0 - start


def _integer_slice_cutout(
    img: npt.NDArray[np.floating[Any]],
    wht: npt.NDArray[np.floating[Any]],
    *,
    center_xy: tuple[float, float],
    dst_size: int,
) -> tuple[Float32s, Float32s, tuple[float, float]]:
    sx0, sx1, dx0 = _slice_bounds(center_xy[0], dst_size, img.shape[1])
    sy0, sy1, dy0 = _slice_bounds(center_xy[1], dst_size, img.shape[0])
    out_f = np.zeros((dst_size, dst_size), dtype=np.float32)
    out_w = np.zeros((dst_size, dst_size), dtype=np.float32)
    if sx1 > sx0 and sy1 > sy0:
        sub_f = np.asarray(img[sy0:sy1, sx0:sx1], dtype=np.float64)
        sub_w = np.asarray(wht[sy0:sy1, sx0:sx1], dtype=np.float64)
        ok = np.isfinite(sub_f) & np.isfinite(sub_w) & (sub_w > 0.0)
        out_f[dy0 : dy0 + sy1 - sy0, dx0 : dx0 + sx1 - sx0] = np.where(
            ok, sub_f, 0.0
        ).astype(np.float32)
        out_w[dy0 : dy0 + sy1 - sy0, dx0 : dx0 + sx1 - sx0] = np.where(
            ok, np.clip(sub_w, MIN_VALID_WHT, MAX_FINITE_FLUX), 0.0
        ).astype(np.float32)
    return (
        out_f,
        out_w,
        (
            float(center_xy[0] - (sx0 - dx0 + (dst_size - 1) / 2.0)),
            float(center_xy[1] - (sy0 - dy0 + (dst_size - 1) / 2.0)),
        ),
    )


def _choose_sub_n(ratio: float, rot_deg: float) -> int:
    if (
        abs(rot_deg) < ROT_SLICE_TOL
        and ratio >= 2.0  # noqa: PLR2004 Integer downsampling starts at 2.0.
        and abs(ratio - round(ratio)) < ROT_SLICE_TOL
    ):
        return max(2, 2 * round(ratio))
    return max(2, math.ceil(ratio * 2.0))


def shared_pixel_scale(ratio: float) -> float:
    """Return beam-error inflation from output pixels sharing source pixels."""
    if not math.isfinite(ratio) or ratio <= 0.0 or abs(ratio - 1.0) < INT_SLICE_TOL:
        return 1.0
    n = _choose_sub_n(round(ratio, 6), 0.0)
    own = 1.0 / n + 2.0 / (n * n) * sum(
        (n - k) * max(0.0, 1.0 - k * ratio / n) for k in range(1, n)
    )
    return max(1.0 / (ratio * own), 1.0)


def drizzle_noise_scale(
    native_pix_arcsec: float,
    src_pix_arcsec: float,
    *,
    pixfrac: float = DRIZZLE_PIXFRAC,
) -> float:
    """Return the Fruchter & Hook (2002) correlated drizzle noise factor."""
    if (
        not math.isfinite(native_pix_arcsec)
        or not math.isfinite(src_pix_arcsec)
        or native_pix_arcsec <= 0.0
        or src_pix_arcsec <= 0.0
    ):
        return 1.0
    r = pixfrac * native_pix_arcsec / src_pix_arcsec
    if r <= 1.0:
        return 1.0 / (1.0 - r / 3.0)
    return r / (1.0 - 1.0 / (3.0 * r))


def effective_mosaic_fwhm_arcsec(
    spec: BandSpec,
    src_pix_arcsec: float,
    *,
    pixfrac: float = DRIZZLE_PIXFRAC,
) -> float:
    """Return the drizzle-broadened mosaic PSF FWHM in arcsec."""
    if not math.isfinite(src_pix_arcsec) or src_pix_arcsec <= 0.0:
        return spec.fwhm_nom_arcsec
    return math.hypot(
        spec.fwhm_nom_arcsec, pixfrac * spec.native_pix_arcsec, src_pix_arcsec
    )


def _exact_multiplicity_var(keys: Ints, safe_var_flat: Floats, w_cell: float) -> Floats:
    keys.sort(axis=0)
    n_dst = keys.shape[1]
    run = np.zeros(n_dst, dtype=np.intp)
    prev = np.full(n_dst, -2, dtype=np.intp)
    acc_var = np.zeros(n_dst, dtype=np.float64)
    for cur in keys:
        valid_k = cur >= 0
        same = valid_k & (cur == prev)
        run = np.where(valid_k, np.where(same, run + 1, 1), 0)
        acc_var += np.where(
            valid_k, (2 * run - 1) * safe_var_flat[np.maximum(cur, 0)], 0.0
        )
        prev = np.where(valid_k, cur, -2)
    return acc_var * (w_cell * w_cell)


def _subcell_shifts(
    sub_n: int, ratio: float, rot_deg: float
) -> list[tuple[float, float]]:
    offs = (np.arange(sub_n, dtype=np.float64) + 0.5) / sub_n - 0.5
    cos_a, sin_a = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    return [
        (
            float(ratio * (cos_a * ox - sin_a * oy)),
            float(ratio * (sin_a * ox + cos_a * oy)),
        )
        for oy in offs
        for ox in offs
    ]


def _collect_subcells(
    safe_f: Floats,
    valid_src: Bools,
    coords: tuple[Floats, Floats],
    *,
    shifts: list[tuple[float, float]],
) -> tuple[Floats, Floats, Ints]:
    h, w = safe_f.shape
    w_cell = 1.0 / len(shifts)
    acc_f, acc_w = np.zeros_like(coords[0]), np.zeros_like(coords[0])
    keys = np.empty((len(shifts), coords[0].size), dtype=np.intp)
    for slot, (dx, dy) in enumerate(shifts):
        px = np.rint(coords[0] + dx).astype(np.intp)
        py = np.rint(coords[1] + dy).astype(np.intp)
        cx, cy = np.clip(px, 0, w - 1), np.clip(py, 0, h - 1)
        ok = (px >= 0) & (px < w) & (py >= 0) & (py < h) & valid_src[cy, cx]
        acc_f += np.where(ok, w_cell * safe_f[cy, cx], 0.0)
        acc_w += np.where(ok, w_cell, 0.0)
        keys[slot] = np.where(ok, cy * w + cx, -1).ravel()
    return acc_f, acc_w, keys


def _box_overlap_sample(
    img: Floats,
    wht: Floats,
    coords: tuple[Floats, Floats],
    *,
    ratio: float,
    rot_deg: float,
) -> tuple[Float32s, Float32s]:
    shifts = _subcell_shifts(_choose_sub_n(ratio, rot_deg), ratio, rot_deg)
    valid_src = np.isfinite(img) & np.isfinite(wht) & (wht > 0.0)
    safe_f = np.where(valid_src, img, 0.0)
    safe_var = np.where(valid_src, 1.0 / np.maximum(wht, MIN_VALID_WHT), 0.0)
    acc_f, acc_w, keys = _collect_subcells(safe_f, valid_src, coords, shifts=shifts)
    acc_var = _exact_multiplicity_var(
        keys, safe_var.ravel(), 1.0 / len(shifts)
    ).reshape(coords[0].shape)
    keep = acc_w >= COVERAGE_THRESHOLD
    out_f = np.where(keep, acc_f / np.maximum(acc_w, 1e-12), 0.0).astype(np.float32)
    eff_var = acc_var / np.maximum(acc_w**2, 1e-12)
    out_w = np.where(
        keep & (eff_var > 0.0),
        np.clip(1.0 / np.maximum(eff_var, 1e-30), MIN_VALID_WHT, MAX_FINITE_FLUX),
        0.0,
    ).astype(np.float32)
    return out_f, out_w


def _roi_bounds(
    center: tuple[float, float], shape: tuple[int, int], margin: int
) -> tuple[int, int, int, int]:
    h, w = shape
    x0 = max(0, math.floor(center[0]) - margin)
    x1 = min(w, math.ceil(center[0]) + margin + 1)
    y0 = max(0, math.floor(center[1]) - margin)
    y1 = min(h, math.ceil(center[1]) + margin + 1)
    return x0, x1, y0, y1


def _affine_coords(
    center: tuple[float, float], spec: ResampleSpec, *, ratio: float
) -> tuple[Floats, Floats]:
    grid = np.arange(spec.dst_size, dtype=np.float64) - (spec.dst_size / 2.0) + 0.5
    gy, gx = np.meshgrid(grid, grid, indexing="ij")
    ang = math.radians(spec.rot_deg)
    sx = center[0] + ratio * (math.cos(ang) * gx - math.sin(ang) * gy)
    sy = center[1] + ratio * (math.sin(ang) * gx + math.cos(ang) * gy)
    return sx, sy


_SEP_ROT_TOL = 1e-9


def _separable_axis_weights(
    center_rel: float,
    *,
    dst_size: int,
    ratio: float,
    roi_len: int,
    sub_n: int,
) -> tuple[int, int, Floats] | None:
    offs = (np.arange(sub_n, dtype=np.float64) + 0.5) / sub_n - 0.5
    grid = np.arange(dst_size, dtype=np.float64) - (dst_size / 2.0) + 0.5
    # Compute ROI-relative rounded indices before trimming so odd x0/y0 shifts
    # preserve exact IEEE-754 half-integer round-to-even ties.
    idx = np.rint(
        (center_rel + ratio * grid)[:, None] + (ratio * offs)[None, :]
    ).astype(np.intp)
    ok = (idx >= 0) & (idx < roi_len)
    if not np.any(ok):
        return None
    idx_ok = idx[ok]
    lo, hi = int(np.min(idx_ok)), int(np.max(idx_ok)) + 1
    mat = np.zeros((dst_size, hi - lo), dtype=np.float64)
    rows, _ = np.nonzero(ok)
    np.add.at(mat, (rows, idx_ok - lo), 1.0)
    return lo, hi, mat


def _separable_reduce(
    a_mat: Floats,
    b_mat: Floats,
    *,
    img_s: Floats,
    wht_s: Floats,
    sub_n: int,
) -> tuple[Float32s, Float32s]:
    valid = np.isfinite(img_s) & np.isfinite(wht_s) & (wht_s > 0.0)
    cnt = (a_mat @ valid.astype(np.float64)) @ b_mat.T
    keep = cnt >= COVERAGE_THRESHOLD * float(sub_n * sub_n)
    out_f = np.where(
        keep,
        ((a_mat @ np.where(valid, img_s, 0.0)) @ b_mat.T) / np.maximum(cnt, 1e-12),
        0.0,
    ).astype(np.float32)
    safe_var = np.where(valid, 1.0 / np.maximum(wht_s, MIN_VALID_WHT), 0.0)
    eff_var = (((a_mat * a_mat) @ safe_var) @ (b_mat * b_mat).T) / np.maximum(
        cnt * cnt, 1e-12
    )
    out_w = np.where(
        keep & (eff_var > 0.0),
        np.clip(1.0 / np.maximum(eff_var, 1e-30), MIN_VALID_WHT, MAX_FINITE_FLUX),
        0.0,
    ).astype(np.float32)
    return out_f, out_w


def _box_overlap_separable(
    img: npt.NDArray[np.floating[Any]],
    wht: npt.NDArray[np.floating[Any]],
    *,
    roi: tuple[int, int, int, int],
    center_rel: tuple[float, float],
    spec: tuple[int, float],
) -> tuple[Float32s, Float32s]:
    x0, x1, y0, y1 = roi
    dst_size, ratio = spec
    sub_n = _choose_sub_n(ratio, 0.0)
    ax_x = _separable_axis_weights(
        center_rel[0], dst_size=dst_size, ratio=ratio, roi_len=x1 - x0, sub_n=sub_n
    )
    ax_y = _separable_axis_weights(
        center_rel[1], dst_size=dst_size, ratio=ratio, roi_len=y1 - y0, sub_n=sub_n
    )
    if ax_x is None or ax_y is None:
        z = np.zeros((dst_size, dst_size), dtype=np.float32)
        return z, z.copy()
    ys = slice(y0 + ax_y[0], y0 + ax_y[1])
    xs = slice(x0 + ax_x[0], x0 + ax_x[1])
    return _separable_reduce(
        ax_y[2],
        ax_x[2],
        img_s=np.asarray(img[ys, xs], dtype=np.float64),
        wht_s=np.asarray(wht[ys, xs], dtype=np.float64),
        sub_n=sub_n,
    )


def resample_affine_area(
    img: npt.NDArray[np.floating[Any]],
    wht: npt.NDArray[np.floating[Any]],
    spec: ResampleSpec,
) -> tuple[Float32s, Float32s, tuple[float, float]]:
    """Resample (img, wht) onto a dst_size grid by exact slice or non-negative box."""
    center = (
        spec.center_xy
        if spec.center_xy is not None
        else ((img.shape[1] - 1) / 2.0, (img.shape[0] - 1) / 2.0)
    )
    ratio = spec.dst_pix_arcsec / max(spec.src_pix_arcsec, 1e-9)
    if abs(spec.rot_deg) < ROT_SLICE_TOL and abs(ratio - 1.0) < INT_SLICE_TOL:
        return _integer_slice_cutout(img, wht, center_xy=center, dst_size=spec.dst_size)
    margin = math.ceil(0.5 * math.hypot(spec.dst_size, spec.dst_size) * ratio) + 2
    x0, x1, y0, y1 = _roi_bounds(center, (img.shape[0], img.shape[1]), margin)
    if x1 <= x0 or y1 <= y0:
        z = np.zeros((spec.dst_size, spec.dst_size), dtype=np.float32)
        return z, z.copy(), (0.0, 0.0)
    if abs(spec.rot_deg) < _SEP_ROT_TOL:
        out_f, out_w = _box_overlap_separable(
            img,
            wht,
            roi=(x0, x1, y0, y1),
            center_rel=(center[0] - x0, center[1] - y0),
            spec=(spec.dst_size, ratio),
        )
        return out_f, out_w, (0.0, 0.0)
    coords = _affine_coords((center[0] - x0, center[1] - y0), spec, ratio=ratio)
    out_f, out_w = _box_overlap_sample(
        np.asarray(img[y0:y1, x0:x1], dtype=np.float64),
        np.asarray(wht[y0:y1, x0:x1], dtype=np.float64),
        coords,
        ratio=ratio,
        rot_deg=spec.rot_deg,
    )
    return out_f, out_w, (0.0, 0.0)


def _clipped_centered(z_sky: Floats, mask: Bools) -> tuple[Floats, float]:
    raw_c = np.where(mask, z_sky - float(np.median(z_sky[mask])), 0.0)
    mad_sig = _mad_sigma(raw_c[mask])
    centered = (
        np.where(mask, np.clip(raw_c, -5.0 * mad_sig, 5.0 * mad_sig), 0.0)
        if mad_sig > 0.0
        else raw_c
    )
    return centered, float(np.mean(centered[mask] ** 2))


def _lag_corr(
    centered: Floats, mask: Bools, *, lag: tuple[int, int], var0: float
) -> float | None:
    dy, dx = lag
    h, w = centered.shape
    y0, y1 = 0, h - dy
    x0, x1 = max(0, -dx), min(w, w - dx)
    cnt = int(
        np.count_nonzero(
            mask[y0:y1, x0:x1] & mask[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        )
    )
    if cnt < MIN_SKY_PIX:
        return None
    prod = float(
        np.einsum(
            "ij,ij->",
            centered[y0:y1, x0:x1],
            centered[y0 + dy : y1 + dy, x0 + dx : x1 + dx],
        )
    )
    return prod / (cnt * var0)


def _empirical_autocorr_9x9(z_sky: Floats, mask: Bools) -> Float32s:
    k = 2 * AUTOCORR_HALF + 1
    out = np.zeros((k, k), dtype=np.float64)
    centered, var0 = _clipped_centered(z_sky, mask)
    if var0 <= MIN_VAR_FLOOR:
        out[AUTOCORR_HALF, AUTOCORR_HALF] = 1.0
        return out.astype(np.float32)
    for dy in range(AUTOCORR_HALF + 1):
        dx_lo = 1 if dy == 0 else -AUTOCORR_HALF
        for dx in range(dx_lo, AUTOCORR_HALF + 1):
            val = _lag_corr(centered, mask, lag=(dy, dx), var0=var0)
            if val is not None:
                out[AUTOCORR_HALF + dy, AUTOCORR_HALF + dx] = val
                out[AUTOCORR_HALF - dy, AUTOCORR_HALF - dx] = val
    out[AUTOCORR_HALF, AUTOCORR_HALF] = 1.0
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _mad_sigma(vals: Floats) -> float:
    return float(MAD_TO_SIGMA * np.median(np.abs(vals - np.median(vals))))


def _bin_alpha_lut(z_vals: Floats, sky_bins: Ints) -> tuple[Floats, float]:
    raw_a = [
        max(_mad_sigma(z_vals[in_q]), 1e-3)
        if int((in_q := sky_bins == q_i).sum()) >= MIN_SKY_PIX
        else math.nan
        for q_i in range(4)
    ]
    valid = [a for a in raw_a if math.isfinite(a)]
    med_alpha = max(
        float(np.median(valid)) if valid else _mad_sigma(z_vals),
        1e-3,
    )
    lut = np.array([a if math.isfinite(a) else med_alpha for a in raw_a], dtype=float)
    return lut, med_alpha


_CALIB_MAX_SAMPLE_PIX = 4_000_000
_AUTOCORR_CROP_SIDE = 2048
_CALIB_ROW_CHUNK = 2048


def _quartile_alpha_params(
    z_sub: Floats, w_sub: Floats, sky_sub: Bools
) -> tuple[Floats | None, Floats, float]:
    w_vals = w_sub[sky_sub]
    z_vals = z_sub[sky_sub]
    q10, q90 = float(np.quantile(w_vals, 0.1)), float(np.quantile(w_vals, 0.9))
    if q90 <= QUARTILE_DEPTH_RATIO * max(q10, MIN_VALID_WHT):
        alpha = max(_mad_sigma(z_vals), 1e-3)
        return None, np.array([alpha], dtype=np.float64), alpha
    inner_edges = np.quantile(w_vals, [0.25, 0.5, 0.75])
    sky_bins = np.searchsorted(inner_edges, w_vals, side="right")
    lut, med_alpha = _bin_alpha_lut(z_vals, sky_bins)
    return inner_edges, lut, med_alpha


def _alpha_for_block(w_blk: Floats, inner_edges: Floats | None, lut: Floats) -> Floats:
    if inner_edges is None:
        return np.full(w_blk.shape, float(lut[0]), dtype=np.float64)
    bins = np.searchsorted(
        inner_edges, np.where(np.isfinite(w_blk), w_blk, 0.0), side="right"
    )
    return np.asarray(lut[bins], dtype=np.float64)


def _autocorr_crop_bounds(
    shape: tuple[int, int], sky_sub: Bools, stride: int
) -> tuple[slice, slice]:
    h, w = shape
    if h <= _AUTOCORR_CROP_SIDE and w <= _AUTOCORR_CROP_SIDE:
        return slice(0, h), slice(0, w)
    ys, xs = np.nonzero(sky_sub)
    cy = int(np.median(ys)) * stride if len(ys) else h // 2
    cx = int(np.median(xs)) * stride if len(xs) else w // 2
    ch = min(h, _AUTOCORR_CROP_SIDE)
    cw = min(w, _AUTOCORR_CROP_SIDE)
    y0 = min(max(0, cy - ch // 2), h - ch)
    x0 = min(max(0, cx - cw // 2), w - cw)
    return slice(y0, y0 + ch), slice(x0, x0 + cw)


def _apply_wht_calibration_chunked(
    wht_diag: npt.NDArray[np.floating[Any]],
    inner_edges: Floats | None,
    lut: Floats,
    *,
    inplace: bool = False,
) -> Float32s:
    h, w = wht_diag.shape
    out: Float32s = (
        wht_diag
        if inplace and wht_diag.dtype == np.float32 and wht_diag.flags.writeable
        else np.zeros((h, w), dtype=np.float32)
    )
    for y0 in range(0, h, _CALIB_ROW_CHUNK):
        y1 = min(h, y0 + _CALIB_ROW_CHUNK)
        wb = np.asarray(wht_diag[y0:y1], dtype=np.float64)
        ab = _alpha_for_block(wb, inner_edges, lut)
        out[y0:y1] = np.where(
            np.isfinite(wb) & (wb > 0.0),
            np.clip(wb / (ab**2), MIN_VALID_WHT, MAX_FINITE_FLUX),
            0.0,
        ).astype(np.float32)
    return out


def identity_autocorr() -> Float32s:
    """Return the 9x9 identity sky autocorrelation kernel."""
    eye = np.zeros((2 * AUTOCORR_HALF + 1, 2 * AUTOCORR_HALF + 1), dtype=np.float32)
    eye[AUTOCORR_HALF, AUTOCORR_HALF] = 1.0
    return eye


def _measure_crop_autocorr(
    img: npt.NDArray[np.floating[Any]],
    wht_diag: npt.NDArray[np.floating[Any]],
    *,
    bounds: tuple[slice, slice],
    calib: tuple[Floats | None, Floats],
) -> Float32s:
    sy, sx = bounds
    f_c = np.asarray(img[sy, sx], dtype=np.float64)
    w_c = np.asarray(wht_diag[sy, sx], dtype=np.float64)
    sky_c = np.isfinite(f_c) & np.isfinite(w_c) & (w_c > 0.0)
    if int(sky_c.sum()) < MIN_SKY_PIX:
        return identity_autocorr()
    a_c = _alpha_for_block(w_c, calib[0], calib[1])
    z_c = np.where(sky_c, f_c * np.sqrt(np.maximum(w_c, 0.0)) / a_c, 0.0)
    return _empirical_autocorr_9x9(z_c, sky_c)


def calibrate_sky_noise(
    img: npt.NDArray[np.floating[Any]],
    wht_diag: npt.NDArray[np.floating[Any]],
    *,
    inplace: bool = False,
    compute_autocorr: bool = True,
) -> tuple[Float32s, float, Float32s]:
    """Calibrate sky-only W_cal via standardised blank-sky MAD and measure 9x9 R_k."""
    stride = max(1, math.ceil(math.sqrt(img.size / _CALIB_MAX_SAMPLE_PIX)))
    f_sub = np.asarray(img[::stride, ::stride], dtype=np.float64)
    w_sub = np.asarray(wht_diag[::stride, ::stride], dtype=np.float64)
    sky_sub = np.isfinite(f_sub) & np.isfinite(w_sub) & (w_sub > 0.0)
    if int(sky_sub.sum()) < MIN_SKY_PIX:
        return (
            _apply_wht_calibration_chunked(
                wht_diag,
                None,
                np.array([1.0], dtype=np.float64),
                inplace=inplace,
            ),
            1.0,
            identity_autocorr(),
        )
    z_sub = np.where(
        sky_sub,
        np.where(sky_sub, f_sub, 0.0)
        * np.sqrt(np.where(sky_sub, np.maximum(w_sub, 0.0), 0.0)),
        0.0,
    )
    inner_edges, lut, alpha = _quartile_alpha_params(z_sub, w_sub, sky_sub)
    autocorr = (
        _measure_crop_autocorr(
            img,
            wht_diag,
            bounds=_autocorr_crop_bounds((img.shape[0], img.shape[1]), sky_sub, stride),
            calib=(inner_edges, lut),
        )
        if compute_autocorr
        else identity_autocorr()
    )
    return (
        _apply_wht_calibration_chunked(wht_diag, inner_edges, lut, inplace=inplace),
        alpha,
        autocorr,
    )


def total_pixel_variance(
    flux_hat: npt.NDArray[np.floating[Any]],
    wht_cal: npt.NDArray[np.floating[Any]],
    *,
    alpha_sys: float = DEFAULT_ALPHA_SYS,
) -> Float32s:
    """Return total physical variance W_cal^-1 + alpha_sys^2 f^2."""
    f_arr = np.asarray(flux_hat, dtype=np.float64)
    w_arr = np.asarray(wht_cal, dtype=np.float64)
    valid = np.isfinite(f_arr) & np.isfinite(w_arr) & (w_arr > 0.0)
    safe_f = np.where(valid, f_arr, 0.0)
    sky_var = np.where(valid, 1.0 / np.maximum(w_arr, MIN_VALID_WHT), 0.0)
    sys_var = (alpha_sys * safe_f) ** 2
    return np.asarray(np.where(valid, sky_var + sys_var, 0.0), dtype=np.float32)


def pack_sanitized_pair(
    flux: npt.NDArray[np.floating[Any]],
    wht_cal: npt.NDArray[np.floating[Any]],
) -> bytes:
    """Sanitise and compress (flux [fp24], wht_cal [bfloat16]) with zero-masking."""
    f_arr = np.asarray(flux, dtype=np.float32)
    w_arr = np.asarray(wht_cal, dtype=np.float32)
    if f_arr.shape != w_arr.shape:
        msg = f"flux shape {f_arr.shape} does not match wht_cal shape {w_arr.shape}."
        raise ValueError(msg)
    valid = np.isfinite(f_arr) & np.isfinite(w_arr) & (w_arr > 0.0)
    f_clean = np.where(
        valid, np.clip(f_arr, -MAX_FINITE_FLUX, MAX_FINITE_FLUX), 0.0
    ).astype(np.float32)
    w_clean = np.where(
        valid, np.clip(w_arr, MIN_VALID_WHT, MAX_FINITE_FLUX), 0.0
    ).astype(np.float32)
    f_bits = np.bitwise_and(f_clean.view(np.uint32), FP24_MASK)
    w_bits = np.bitwise_and(w_clean.view(np.uint32), BF16_MASK)
    header = np.array([f_arr.ndim, *f_arr.shape], dtype=np.int32).tobytes()
    return zlib.compress(header + f_bits.tobytes() + w_bits.tobytes(), level=3)


def unpack_sanitized_pair(payload: bytes | memoryview) -> tuple[Float32s, Float32s]:
    """Decompress a payload from `pack_sanitized_pair` back to (flux, wht_cal)."""
    raw = zlib.decompress(payload)
    ndim = int(np.frombuffer(raw[:4], dtype=np.int32)[0])
    head_end = 4 * (1 + ndim)
    shape = tuple(int(v) for v in np.frombuffer(raw[4:head_end], dtype=np.int32))
    n_bytes = int(np.prod(shape)) * 4
    f_u32 = np.frombuffer(raw[head_end : head_end + n_bytes], dtype=np.uint32)
    w_u32 = np.frombuffer(
        raw[head_end + n_bytes : head_end + 2 * n_bytes], dtype=np.uint32
    )
    return (
        f_u32.view(np.float32).reshape(shape).copy(),
        w_u32.view(np.float32).reshape(shape).copy(),
    )


def sky_xyz(ra_deg: Floats, dec_deg: Floats) -> Floats:
    """Convert sky coordinates in degrees to 3D unit-sphere Cartesian vectors."""
    ra_r, dec_r = np.radians(ra_deg), np.radians(dec_deg)
    cos_d = np.cos(dec_r)
    return np.column_stack([cos_d * np.cos(ra_r), cos_d * np.sin(ra_r), np.sin(dec_r)])


def chord_from_arcsec(arcsec: float) -> float:
    """Convert an angular separation in arcseconds to a unit-sphere chord length."""
    return 2.0 * math.sin(math.radians(arcsec / 3600.0) / 2.0)


@overload
def arcsec_from_chord(chord: float) -> float: ...


@overload
def arcsec_from_chord(chord: Floats) -> Floats: ...


def arcsec_from_chord(chord: float | Floats) -> float | Floats:
    """Convert unit-sphere chord length(s) to angular separation in arcseconds."""
    if isinstance(chord, float):
        return math.degrees(2.0 * math.asin(min(1.0, 0.5 * chord))) * 3600.0
    half = np.minimum(np.asarray(chord, dtype=np.float64) * 0.5, 1.0)
    return np.asarray(np.degrees(2.0 * np.arcsin(half)) * 3600.0, dtype=np.float64)


@lru_cache(maxsize=16)
def radius_grid(size: int, width: int | None = None) -> Floats:
    """Return a cached read-only radial grid centred on a `(size, width)` stamp."""
    w = size if width is None else width
    gy = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    gx = np.arange(w, dtype=np.float64) - (w - 1) / 2.0
    rad = np.asarray(np.hypot(gx[None, :], gy[:, None]), dtype=np.float64)
    rad.setflags(write=False)
    return rad


def beam_matched_flux(
    flux_njy: Floats,
    wht_njy: Floats,
    *,
    fwhm_px: float,
    beam_px: float,
    sky_radius_px: float,
) -> tuple[float, float]:
    """Measure local sky-subtracted Gaussian-matched-beam flux and 1-sigma error."""
    rad = radius_grid(flux_njy.shape[0])
    ok = (wht_njy > 0.0) & np.isfinite(flux_njy)
    sky = ok & (rad > sky_radius_px)
    var = (beam_px**2 - fwhm_px**2) * (FWHM_TO_SIGMA**2)
    if var <= 0.0 or int(np.sum(sky)) < MIN_SKY_PIX:
        return math.nan, math.nan
    kern = np.exp(-0.5 * (rad**2) / var)
    tot = float(np.sum(kern[ok]))
    if tot < MIN_BEAM_COVER * float(np.sum(kern)):
        return math.nan, math.nan
    k = kern[ok] / tot
    return (
        float(np.sum(k * (flux_njy[ok] - float(np.median(flux_njy[sky]))))),
        math.sqrt(float(np.sum((k**2) / wht_njy[ok]))),
    )


def sky_cluster_ids(
    ra_deg: Floats, dec_deg: Floats, *, radius_deg: float = SKY_CLUSTER_DEG
) -> Ints:
    """Group sky positions into connected components within `radius_deg`."""
    if len(ra_deg) == 0:
        return np.zeros(0, dtype=np.intp)
    xyz = sky_xyz(ra_deg, dec_deg)
    chord = chord_from_arcsec(radius_deg * 3600.0)
    tree = cKDTree(xyz)
    adj = tree.sparse_distance_matrix(tree, max_distance=chord)
    _, labels = connected_components(adj, directed=False)
    return np.asarray(labels, dtype=np.intp)


def _bayesian_phot_log_bf(mag_i: Floats, mag_j: Floats, cfg: DedupConfig) -> float:
    ok = np.isfinite(mag_i) & np.isfinite(mag_j)
    if not ok.any():
        return 0.0
    dm = mag_i[ok] - mag_j[ok]
    log_like = float(
        np.sum(
            -0.5 * (dm / cfg.sigma_mag) ** 2
            - math.log(cfg.sigma_mag * math.sqrt(2.0 * math.pi))
            + math.log(cfg.bg_mag_width)
        )
    )
    log_a = math.log(1.0 - TRANSIENT_EPS_VAR) + log_like
    log_b = math.log(TRANSIENT_EPS_VAR)
    return float(np.logaddexp(log_a, log_b))


def _query_dedup_pairs(xyz: Floats, max_arcsec: float) -> tuple[Ints, Floats]:
    tree = cKDTree(xyz)
    pairs = tree.query_pairs(r=chord_from_arcsec(max_arcsec), output_type="ndarray")
    if len(pairs) == 0:
        return pairs, np.zeros(0, dtype=np.float64)
    loc_rad = 30.0
    counts = tree.query_ball_point(
        xyz, r=chord_from_arcsec(loc_rad), return_length=True
    )
    n_loc_arr = np.maximum(
        np.asarray(counts, dtype=np.float64) / (math.pi * loc_rad**2), 1e-4
    )
    return pairs, n_loc_arr


def _dedup_edges(
    xyz: Floats,
    survey_ids: Ints,
    *,
    mags: Floats | None,
    cfg: DedupConfig,
) -> list[tuple[float, int, int]]:
    pairs, n_loc_arr = _query_dedup_pairs(xyz, cfg.max_diameter_arcsec)
    if len(pairs) == 0:
        return []
    edges: list[tuple[float, int, int]] = []
    for i_raw, j_raw in pairs:
        i, j = int(i_raw), int(j_raw)
        if int(survey_ids[i]) == int(survey_ids[j]):
            continue
        chord = float(np.linalg.norm(xyz[i] - xyz[j]))
        sep = arcsec_from_chord(chord)
        n_loc = 0.5 * float(n_loc_arr[i] + n_loc_arr[j])
        ln_o = (
            math.log(
                1.0 / max(2.0 * math.pi * (cfg.sigma_ast_arcsec**2) * n_loc, 1e-12)
            )
            - 0.5 * (sep / cfg.sigma_ast_arcsec) ** 2
        )
        bf = _bayesian_phot_log_bf(mags[i], mags[j], cfg) if mags is not None else 0.0
        if ln_o + bf > 0.0:
            edges.append((ln_o + bf, i, j))
    edges.sort(key=lambda item: -item[0])
    return edges


def _max_cluster_chord(pts_a: Floats, pts_b: Floats) -> float:
    dists = np.linalg.norm(pts_a[:, None, :] - pts_b[None, :, :], axis=-1)
    return float(np.max(dists))


def _greedy_union_find(
    edges: list[tuple[float, int, int]],
    xyz: Floats,
    *,
    sids: Ints,
    max_chord: float,
) -> Ints:
    n = len(sids)
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    surveys: dict[int, set[int]] = {i: {int(sids[i])} for i in range(n)}
    root = list(range(n))
    for _, i, j in edges:
        ri, rj = root[i], root[j]
        if ri == rj or (surveys[ri] & surveys[rj]):
            continue
        if _max_cluster_chord(xyz[members[ri]], xyz[members[rj]]) > max_chord:
            continue
        if len(members[ri]) < len(members[rj]):
            ri, rj = rj, ri
        for node in members[rj]:
            root[node] = ri
        members[ri].extend(members[rj])
        surveys[ri] |= surveys[rj]
        del members[rj], surveys[rj]
    _, entity_ids = np.unique(np.asarray(root, dtype=np.intp), return_inverse=True)
    return entity_ids.astype(np.intp)


def constrained_dedup(
    ra_deg: npt.NDArray[np.floating[Any]],
    dec_deg: npt.NDArray[np.floating[Any]],
    survey_ids: npt.NDArray[np.integer[Any]],
    *,
    mags: npt.NDArray[np.floating[Any]] | None = None,
    config: DedupConfig | None = None,
) -> Ints:
    """Link cross-survey detections via constrained greedy union-find."""
    cfg = DedupConfig() if config is None else config
    sids = np.asarray(survey_ids, dtype=np.intp)
    if len(sids) == 0:
        return np.zeros(0, dtype=np.intp)
    xyz = sky_xyz(np.asarray(ra_deg, float), np.asarray(dec_deg, float))
    mag_arr = np.asarray(mags, float) if mags is not None else None
    edges = _dedup_edges(xyz, sids, mags=mag_arr, cfg=cfg)
    return _greedy_union_find(
        edges, xyz, sids=sids, max_chord=chord_from_arcsec(cfg.max_diameter_arcsec)
    )


_SPLIT_PRIORITY = ("train", "val", "boundary_exclude", "test_field")


def _unify_entity_splits(
    splits: npt.NDArray[np.str_], entity_ids: npt.NDArray[np.integer[Any]]
) -> None:
    eids = np.asarray(entity_ids, dtype=np.intp)
    if len(eids) != len(splits):
        msg = f"entity_ids length {len(eids)} != splits length {len(splits)}."
        raise ValueError(msg)
    if len(eids) == 0:
        return
    rank = np.zeros(len(splits), dtype=np.intp)
    for prio, name in enumerate(_SPLIT_PRIORITY):
        rank[splits == name] = prio
    uniq, inv = np.unique(eids, return_inverse=True)
    best = np.zeros(len(uniq), dtype=np.intp)
    np.maximum.at(best, inv, rank)
    lookup = np.array(_SPLIT_PRIORITY, dtype="<U16")
    splits[:] = lookup[best[inv]]


def _near_indices(
    src_idx: Ints, ref_idx: Ints, *, xyz: Floats, buf_chord: float
) -> Ints:
    src_ok = src_idx[np.all(np.isfinite(xyz[src_idx]), axis=1)]
    ref_ok = ref_idx[np.all(np.isfinite(xyz[ref_idx]), axis=1)]
    if len(src_ok) == 0 or len(ref_ok) == 0:
        return np.zeros(0, dtype=np.intp)
    counts = cKDTree(xyz[ref_ok]).query_ball_point(
        xyz[src_ok], r=buf_chord, return_length=True
    )
    return src_ok[np.asarray(counts, dtype=np.intp) > 0]


def _flag_boundary_exclude(
    splits: npt.NDArray[np.str_], xyz: Floats, buf_chord: float
) -> None:
    tr_idx = np.flatnonzero(splits == "train")
    va_idx = np.flatnonzero(splits == "val")
    te_idx = np.flatnonzero(splits == "test_field")
    bad_tr = _near_indices(
        tr_idx, np.concatenate([va_idx, te_idx]), xyz=xyz, buf_chord=buf_chord
    )
    bad_va = _near_indices(
        va_idx, np.concatenate([tr_idx, te_idx]), xyz=xyz, buf_chord=buf_chord
    )
    if len(bad_tr) > 0:
        splits[bad_tr] = "boundary_exclude"
    if len(bad_va) > 0:
        splits[bad_va] = "boundary_exclude"


class SplitManifest:
    """Manage a zero-leakage sky-polygon split manifest.

    This manifest is shared across JWST, NIRSpec, and Euclid.
    """

    def __init__(
        self,
        blind_centers_ra_dec_radius_arcsec: list[tuple[float, float, float]],
        *,
        lockout_buffer_arcsec: float = BLIND_LOCKOUT_ARCSEC,
        val_buffer_arcsec: float = TRAIN_VAL_BUFFER_ARCSEC,
    ) -> None:
        self.blind_regions = [
            (float(ra), float(dec), float(rad))
            for ra, dec, rad in blind_centers_ra_dec_radius_arcsec
        ]
        self.lockout_buffer_arcsec = lockout_buffer_arcsec
        self.val_buffer_arcsec = val_buffer_arcsec

    def _in_blind_regions(self, xyz: Floats, *, extra_arcsec: float = 0.0) -> Bools:
        locked = np.asarray(~np.all(np.isfinite(xyz), axis=1), dtype=np.bool_)
        if len(xyz) == 0 or not self.blind_regions:
            return locked
        for bra, bdec, brad in self.blind_regions:
            bxyz = sky_xyz(np.array([bra]), np.array([bdec]))[0]
            locked |= np.linalg.norm(xyz - bxyz[None, :], axis=1) <= chord_from_arcsec(
                brad + extra_arcsec
            )
        return np.asarray(locked, dtype=np.bool_)

    def is_blind_locked(
        self,
        ra_deg: npt.NDArray[np.floating[Any]],
        dec_deg: npt.NDArray[np.floating[Any]],
    ) -> Bools:
        """Return a mask of coordinates inside any dilated blind lockout zone."""
        ra = np.asarray(ra_deg, dtype=np.float64)
        dec = np.asarray(dec_deg, dtype=np.float64)
        return self._in_blind_regions(
            sky_xyz(ra, dec), extra_arcsec=self.lockout_buffer_arcsec
        )

    def assign_splits(
        self,
        ra_deg: npt.NDArray[np.floating[Any]],
        dec_deg: npt.NDArray[np.floating[Any]],
        tile_ids: npt.NDArray[np.integer[Any]],
        *,
        val_tiles: Mapping[int, bool] | set[int],
        entity_ids: npt.NDArray[np.integer[Any]] | None = None,
    ) -> npt.NDArray[np.str_]:
        """Assign each sky entity to test_field, boundary_exclude, val, or train."""
        ra, dec = np.asarray(ra_deg, float), np.asarray(dec_deg, float)
        xyz = sky_xyz(ra, dec)
        splits = np.full(len(ra), "train", dtype="<U16")
        val_set = (
            {k for k, v in val_tiles.items() if v}
            if isinstance(val_tiles, Mapping)
            else set(val_tiles)
        )
        splits[np.isin(np.asarray(tile_ids, dtype=np.intp), list(val_set))] = "val"
        in_core = self._in_blind_regions(xyz, extra_arcsec=0.0)
        in_lock = self._in_blind_regions(xyz, extra_arcsec=self.lockout_buffer_arcsec)
        splits[in_lock & ~in_core] = "boundary_exclude"
        splits[in_core] = "test_field"
        if entity_ids is not None:
            _unify_entity_splits(splits, entity_ids)
        _flag_boundary_exclude(splits, xyz, chord_from_arcsec(self.val_buffer_arcsec))
        if entity_ids is not None:
            _unify_entity_splits(splits, entity_ids)
        return splits
