"""Sibling Tier B v7 zero-leakage physical-injection and field-bootstrap eval gate.

Keeps CI `eval_ceiling.py` untouched while adding 18-hex pupil FFT PSFs, WFE/drizzle
pre-integration, 10 astro classes + null renderer controls + hard artefacts, dev/final
host splits, clean-BG-only Recall@1%, and field-grouped bootstrap 95% CIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import hashlib
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.ndimage import shift as ndi_shift
from scipy.signal import fftconvolve
from sklearn.metrics import roc_auc_score

from jwst_peculiar.config import MIRI_MIN_UM
from jwst_peculiar.tierb.harmonize import BAND_REGISTRY, radius_grid
from jwst_peculiar.tierb.harvest import STREAM_LW_PIX, STREAM_WIDE_PIX

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]
    Float32s = npt.NDArray[np.float32]

PUPIL_N = 512
PUPIL_U_SPAN_M = 26.0
HEX_PITCH_M = 1.32
HEX_FLAT_RADIUS_M = 0.655
STRUT_HALF_WIDTH_M = 0.055
WFE_DRIZZLE_SIGMA_ARCSEC = 0.015
CORE_REF_PIX = STREAM_LW_PIX
STAMP_PX = 64
CLEAN_CORE_MIN_SNR = 5.0
CLEAN_CORE_MASK_PX = 2.5
CLEAN_CORE_SNR_PX = 6.0
CLEAN_CORE_MIN_VALID_FRAC = 0.85
SHIFT_EPS_PX = 1e-6
ARCSEC_PER_RAD = 206264.80624709636
LYA_REST_UM = 0.1216
BALMER_REST_UM = 0.3645
BD_RED_UM = 3.2
WD_OPT_UM = 0.9
EELG_LO_UM = 2.4
EELG_HI_UM = 4.5
POP3_LO_UM = 1.3
POP3_HI_UM = 2.3
SKY_RHO_DEFAULT = 0.48
SKY_RHO_LO = 0.25
SKY_RHO_HI = 0.70
SKY_ANNULUS_MIN_PX = 18.0
SKY_MIN_PIX = 64
SKY_MAD_TOL = 1e-12
SKY_VAR_TOL = 1e-18

V7_ASTRO_CLASSES: tuple[str, ...] = (
    "nuclear_sn_chromatic",
    "nuclear_sn_host_color",
    "offnuclear_sn",
    "compact_lens_ring",
    "lrd_and_highz_dropout",
    "ultracool_bd_ty",
    "cool_white_dwarf",
    "extreme_eelg",
    "nitrogen_pop3_emitter",
    "miri_only_obscured",
)
V7_EXTENDED_ASTRO_CLASSES: tuple[str, ...] = (
    *V7_ASTRO_CLASSES,
    "quad_lens",
    "curved_giant_arc",
    "dual_offset_agn",
)
V7_LENS_FAMILY_CLASSES: tuple[str, ...] = (
    "compact_lens_ring",
    "quad_lens",
    "curved_giant_arc",
)
V7_ISOLATED_CLASSES: frozenset[str] = frozenset({
    "lrd_and_highz_dropout",
    "ultracool_bd_ty",
    "cool_white_dwarf",
    "miri_only_obscured",
})


@dataclass(frozen=True)
class GateMetric:
    """Store point estimate and field-grouped 95% bootstrap CI for one class."""

    class_name: str
    n_pos: int
    recall_1pct: float
    ci_lo: float
    ci_hi: float
    auroc: float
    quarantine_rate: float


def _hex_centers_m() -> list[tuple[float, float]]:
    """Return the 18 JWST primary-mirror hexagonal segment centres in metres."""
    centers: list[tuple[float, float]] = []
    for q in range(-2, 3):
        for r in range(-2, 3):
            if abs(q + r) <= 2 and not (q == 0 and r == 0):  # noqa: PLR2004 2 hex rings.
                x = HEX_PITCH_M * (q + 0.5 * r)
                y = HEX_PITCH_M * (math.sqrt(3.0) / 2.0 * r)
                centers.append((x, y))
    return centers


@lru_cache(maxsize=1)
def _jwst_pupil_mask() -> Floats:
    """Build the 512x512 18-hex JWST primary pupil aperture across 26.0 metres."""
    coords = (np.arange(PUPIL_N, dtype=np.float64) - PUPIL_N / 2.0) * (
        PUPIL_U_SPAN_M / PUPIL_N
    )
    xx, yy = np.meshgrid(coords, coords)
    pupil = np.zeros((PUPIL_N, PUPIL_N), dtype=np.bool_)
    r_flat = HEX_FLAT_RADIUS_M
    for cx, cy in _hex_centers_m():
        dx = np.abs(xx - cx)
        dy = np.abs(yy - cy)
        pupil |= (dx <= r_flat) & (0.5 * dx + (math.sqrt(3.0) / 2.0) * dy <= r_flat)
    # Three secondary-mirror support struts cast 6 diffraction spikes.
    for deg in (90.0, 210.0, 330.0):
        ang = math.radians(deg)
        along = xx * math.cos(ang) + yy * math.sin(ang)
        perp = np.abs(-xx * math.sin(ang) + yy * math.cos(ang))
        pupil &= ~((along > 0.0) & (perp <= STRUT_HALF_WIDTH_M))
    out = pupil.astype(np.float64)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=1)
def _jwst_pupil_psf() -> Floats:
    """Return cached read-only 512x512 FFT intensity PSF of the 18-hex JWST pupil."""
    psf = (
        np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(_jwst_pupil_mask())))) ** 2
    )
    psf = np.asarray(psf / max(float(np.sum(psf)), 1e-30), dtype=np.float64)
    psf.setflags(write=False)
    return psf


@lru_cache(maxsize=64)
def jwst_hex_psf_kernel(
    lam_um: float, *, pix_arcsec: float = CORE_REF_PIX, size: int = 33
) -> Floats:
    """Compute a unit-sum 18-hex JWST FFT PSF with 0.015-arcsec WFE/drizzle blur."""
    lam_f, pix_f = float(lam_um), float(pix_arcsec)
    if not (math.isfinite(lam_f) and lam_f > 0.0):
        msg = f"lam_um must be finite and positive, got {lam_um!r}."
        raise ValueError(msg)
    if not (math.isfinite(pix_f) and pix_f > 0.0):
        msg = f"pix_arcsec must be finite and positive, got {pix_arcsec!r}."
        raise ValueError(msg)
    if size < 3 or size % 2 == 0:  # noqa: PLR2004 Odd centred kernel >= 3 px.
        msg = f"size must be an odd integer >= 3, got {size!r}."
        raise ValueError(msg)
    dtheta_as = (max(lam_f, 0.3) * 1e-6 / PUPIL_U_SPAN_M) * ARCSEC_PER_RAD
    psf_nat = _jwst_pupil_psf()

    half = size // 2
    g = np.arange(-half, half + 1, dtype=np.float64) * (pix_f / dtheta_as)
    gy, gx = np.meshgrid(g + PUPIL_N / 2.0, g + PUPIL_N / 2.0, indexing="ij")
    kernel = np.asarray(
        map_coordinates(psf_nat, [gy, gx], order=1, mode="constant"), dtype=np.float64
    )
    wfe_px = WFE_DRIZZLE_SIGMA_ARCSEC / max(pix_f, 1e-4)
    if wfe_px > 0.0:
        kernel = np.asarray(gaussian_filter(kernel, sigma=wfe_px), dtype=np.float64)
    out = np.asarray(kernel / max(float(np.sum(kernel)), 1e-30), dtype=np.float64)
    out.setflags(write=False)
    return out


def psf_fwhm_arcsec(kernel: Floats, *, pix_arcsec: float = CORE_REF_PIX) -> float:
    """Estimate circularised FWHM in arcseconds from a centred PSF kernel."""
    c = kernel.shape[0] // 2
    prof = 0.25 * (kernel[c, c:] + kernel[c, c::-1] + kernel[c:, c] + kernel[c::-1, c])
    half = 0.5 * float(prof[0])
    below = np.flatnonzero(prof < half)
    if below.size == 0:
        return float(kernel.shape[0] * pix_arcsec)
    i = int(below[0])
    if i == 0:
        return pix_arcsec
    frac = (float(prof[i - 1]) - half) / max(float(prof[i - 1] - prof[i]), 1e-12)
    return float(2.0 * ((i - 1) + frac) * pix_arcsec)


def area_scale_for_pixel(pix_arcsec: float) -> float:
    """Return surface-brightness pixel-area scaling `(0.03 / pix)^2`."""
    pix = float(pix_arcsec)
    if not (math.isfinite(pix) and pix > 0.0):
        msg = f"pix_arcsec must be finite and positive, got {pix_arcsec!r}."
        raise ValueError(msg)
    return float((CORE_REF_PIX / pix) ** 2)


def clean_isolated_core(flux: Floats, wht: Floats) -> bool:
    """Check whether a host stamp has an unmasked, detected central core."""
    if flux.ndim != 3 or flux.shape[0] == 0:  # noqa: PLR2004 (K, H, W) tensor.
        return False
    rad = radius_grid(flux.shape[-2], flux.shape[-1])
    valid = (wht > 0.0) & np.isfinite(flux) & np.isfinite(wht)
    if float(np.mean(valid)) < CLEAN_CORE_MIN_VALID_FRAC:
        return False
    if not bool(np.all(np.any(valid, axis=0)[rad <= CLEAN_CORE_MASK_PX])):
        return False
    safe_f = np.where(valid, flux, 0.0)
    safe_w = np.where(valid, np.maximum(wht, 0.0), 0.0)
    snr = safe_f * np.sqrt(safe_w)
    return float(np.max(snr[:, rad <= CLEAN_CORE_SNR_PX])) >= CLEAN_CORE_MIN_SNR


def _place_kernel(size: int, kernel: Floats, *, dy: float, dx: float) -> Floats:
    out = np.zeros((size, size), dtype=np.float64)
    kh, kw = kernel.shape
    cy, cx = size // 2 - kh // 2, size // 2 - kw // 2
    out[cy : cy + kh, cx : cx + kw] = kernel
    if abs(dy) > SHIFT_EPS_PX or abs(dx) > SHIFT_EPS_PX:
        out = np.asarray(
            ndi_shift(out, shift=(dy, dx), order=3, mode="constant"), dtype=np.float64
        )
    return np.maximum(out, 0.0)


def _sed_lrd(lam_um: Floats, rng: np.random.Generator) -> Floats:
    rest = lam_um / (1.0 + float(rng.uniform(5.5, 9.5)))
    return np.asarray(
        np.where(
            rest < LYA_REST_UM,
            0.01,
            np.where(rest < BALMER_REST_UM, 0.3, (rest / BALMER_REST_UM) ** 2.2),
        ),
        dtype=np.float64,
    )


def _sed_line_boost(
    lam_um: Floats,
    rng: np.random.Generator,
    *,
    band_range: tuple[float, float],
    ew_range: tuple[float, float],
    scale_cont: tuple[float, float],
) -> Floats:
    ew_scale, cont = scale_cont
    boost = 1.0 + float(rng.uniform(ew_range[0], ew_range[1])) / ew_scale
    return np.asarray(
        np.where((lam_um > band_range[0]) & (lam_um < band_range[1]), boost, cont),
        dtype=np.float64,
    )


_SED_BUILDERS: dict[str, Callable[[Floats, np.random.Generator], Floats]] = {
    "nuclear_sn_chromatic": lambda lam, _: np.asarray(
        (lam / 1.5) ** (-1.4), np.float64
    ),
    "compact_lens_ring": lambda lam, _: np.asarray((lam / 1.5) ** (-1.2), np.float64),
    "quad_lens": lambda lam, _: np.asarray((lam / 1.5) ** (-1.1), np.float64),
    "curved_giant_arc": lambda lam, _: np.asarray((lam / 1.5) ** (-1.3), np.float64),
    "dual_offset_agn": lambda lam, _: np.asarray((lam / 2.0) ** 0.4, np.float64),
    "lrd_and_highz_dropout": _sed_lrd,
    "ultracool_bd_ty": lambda lam, _: np.asarray(
        np.where(lam > BD_RED_UM, 2.5, 0.6)
        * (1.0 - 0.75 * np.exp(-0.5 * ((lam - 1.65) / 0.25) ** 2)),
        np.float64,
    ),
    "cool_white_dwarf": lambda lam, _: np.asarray(
        np.where(lam < WD_OPT_UM, 2.2, 0.8)
        * (1.0 - 0.65 * np.exp(-0.5 * ((lam - 2.6) / 0.8) ** 2)),
        np.float64,
    ),
    "extreme_eelg": partial(
        _sed_line_boost,
        band_range=(EELG_LO_UM, EELG_HI_UM),
        ew_range=(500.0, 2500.0),
        scale_cont=(400.0, 0.5),
    ),
    "nitrogen_pop3_emitter": partial(
        _sed_line_boost,
        band_range=(POP3_LO_UM, POP3_HI_UM),
        ew_range=(20.0, 180.0),
        scale_cont=(80.0, 0.6),
    ),
    "miri_only_obscured": lambda lam, _: np.asarray(
        np.where(lam >= MIRI_MIN_UM, 4.0, 0.05), np.float64
    ),
}


def _class_sed_weights(
    cls_name: str, lam_um: Floats, rng: np.random.Generator
) -> Floats:
    fn = _SED_BUILDERS.get(cls_name)
    return fn(lam_um, rng) if fn is not None else np.ones_like(lam_um, dtype=np.float64)


def _convolve_psf(img: Floats, lam_um: float, *, pix_arcsec: float) -> Floats:
    kern = jwst_hex_psf_kernel(lam_um, pix_arcsec=pix_arcsec)
    conv = np.maximum(fftconvolve(img, kern, mode="same"), 0.0)
    return np.asarray(conv / max(float(np.sum(conv)), 1e-12), dtype=np.float64)


def _elliptical_coords(q: float, pa_rad: float) -> tuple[Floats, Floats]:
    gy, gx = np.mgrid[:STAMP_PX, :STAMP_PX] - (STAMP_PX / 2.0)
    ca, sa = math.cos(pa_rad), math.sin(pa_rad)
    xr = gx * ca + gy * sa
    yr = (-gx * sa + gy * ca) / max(q, 0.3)
    return np.hypot(xr, yr), np.arctan2(yr, xr)


def _tpl_ring(lam_um: float, *, pix_arcsec: float, rng: np.random.Generator) -> Floats:
    scale = CORE_REF_PIX / max(pix_arcsec, 1e-4)
    r_ell, _ = _elliptical_coords(
        float(rng.uniform(0.65, 1.0)), float(rng.uniform(0.0, math.pi))
    )
    r_ring = float(rng.uniform(4.5, 11.0)) * scale
    ring = np.exp(-0.5 * ((r_ell - r_ring) / max(0.6 * scale, 0.4)) ** 2)
    return _convolve_psf(ring, lam_um, pix_arcsec=pix_arcsec)


def _tpl_arc(lam_um: float, *, pix_arcsec: float, rng: np.random.Generator) -> Floats:
    scale = CORE_REF_PIX / max(pix_arcsec, 1e-4)
    r_ell, phi = _elliptical_coords(
        float(rng.uniform(0.70, 1.0)), float(rng.uniform(0.0, math.pi))
    )
    r_arc = float(rng.uniform(5.0, 13.0)) * scale
    p0 = float(rng.uniform(-math.pi, math.pi))
    dphi = np.abs(np.arctan2(np.sin(phi - p0), np.cos(phi - p0)))
    span = float(rng.uniform(math.radians(22.5), math.radians(60.0)))
    arc = np.exp(-0.5 * ((r_ell - r_arc) / max(0.7 * scale, 0.4)) ** 2) * np.exp(
        -0.5 * (dphi / max(span, 0.1)) ** 4
    )
    return _convolve_psf(arc, lam_um, pix_arcsec=pix_arcsec)


def _tpl_quad(lam_um: float, *, pix_arcsec: float, rng: np.random.Generator) -> Floats:
    kern = jwst_hex_psf_kernel(lam_um, pix_arcsec=pix_arcsec)
    r_e = float(rng.uniform(4.5, 10.0)) * (CORE_REF_PIX / max(pix_arcsec, 1e-4))
    q, phi0 = float(rng.uniform(0.65, 0.95)), float(rng.uniform(0.0, 0.5 * math.pi))
    img = np.zeros((STAMP_PX, STAMP_PX), dtype=np.float64)
    for k in range(4):
        ang = phi0 + k * 0.5 * math.pi + float(rng.uniform(-0.18, 0.18))
        img += float(rng.uniform(0.5, 1.2)) * _place_kernel(
            STAMP_PX, kern, dy=r_e * q * math.sin(ang), dx=r_e * math.cos(ang)
        )
    return np.asarray(img / max(float(np.sum(img)), 1e-12), dtype=np.float64)


def _tpl_sersic_null(
    lam_um: float, *, pix_arcsec: float, rng: np.random.Generator
) -> Floats:
    r_ell, _ = _elliptical_coords(
        float(rng.uniform(0.50, 1.0)), float(rng.uniform(0.0, math.pi))
    )
    r_e = float(rng.uniform(2.5, 8.0)) * (CORE_REF_PIX / max(pix_arcsec, 1e-4))
    n_set = float(rng.uniform(0.8, 3.0))
    b_n = 1.9992 * n_set - 0.3271
    prof = np.exp(-b_n * (np.maximum(r_ell / max(r_e, 0.5), 1e-4) ** (1.0 / n_set)))
    return _convolve_psf(prof, lam_um, pix_arcsec=pix_arcsec)


_EXTENDED_BUILDERS = {
    "compact_lens_ring": _tpl_ring,
    "curved_giant_arc": _tpl_arc,
    "quad_lens": _tpl_quad,
    "null_ordinary": _tpl_sersic_null,
}


def _spatial_template(
    cls_name: str,
    lam_um: float,
    *,
    pix_arcsec: float,
    offset: tuple[float, float],
    rng: np.random.Generator,
) -> Floats:
    if cls_name == "artefact_cr":
        img = np.zeros((STAMP_PX, STAMP_PX), dtype=np.float64)
        img[STAMP_PX // 2 + round(offset[0]), STAMP_PX // 2 + round(offset[1])] = 1.0
        return img
    if cls_name == "artefact_spike":
        img = np.zeros((STAMP_PX, STAMP_PX), dtype=np.float64)
        img[STAMP_PX // 2, :] = 1.0 / STAMP_PX
        return img
    builder = _EXTENDED_BUILDERS.get(cls_name)
    if builder is not None:
        return builder(lam_um, pix_arcsec=pix_arcsec, rng=rng)
    return _place_kernel(
        STAMP_PX,
        jwst_hex_psf_kernel(lam_um, pix_arcsec=pix_arcsec),
        dy=offset[0],
        dx=offset[1],
    )


def _pick_injection_offset(
    cls_name: str, shift_px: float, gen: np.random.Generator
) -> tuple[float, float]:
    if cls_name in {"offnuclear_sn", "dual_offset_agn"}:
        lo, hi = (4.0, 11.0) if cls_name == "offnuclear_sn" else (2.5, 7.5)
        ang, r_off = float(gen.uniform(0.0, 2.0 * math.pi)), float(gen.uniform(lo, hi))
        return r_off * math.sin(ang), r_off * math.cos(ang)
    if cls_name == "artefact_cr":
        return float(gen.integers(-6, 7)), float(gen.integers(-6, 7))
    if shift_px > 0.0:
        return (
            float(gen.uniform(-shift_px, shift_px)),
            float(gen.uniform(-shift_px, shift_px)),
        )
    return 0.0, 0.0


def _resolve_sed(
    cls_name: str, out_f: Float32s, *, lam_um: Floats, gen: np.random.Generator
) -> Floats:
    if cls_name == "nuclear_sn_host_color":
        core_f = np.maximum(np.sum(out_f[:, 29:35, 29:35], axis=(1, 2)), 1e-3)
        return np.asarray(
            core_f / max(float(np.median(core_f)), 1e-3), dtype=np.float64
        )
    return _class_sed_weights(cls_name, lam_um, gen)


def _outer_sky_rho1(plane: Float32s, ok: npt.NDArray[np.bool_]) -> float:
    rad = radius_grid(plane.shape[0], plane.shape[1])
    sky = ok & (rad > SKY_ANNULUS_MIN_PX)
    if int(np.sum(sky)) < SKY_MIN_PIX:
        return SKY_RHO_DEFAULT
    vals = np.asarray(plane[sky], dtype=np.float64)
    med = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - med)))
    if mad <= SKY_MAD_TOL:
        return SKY_RHO_DEFAULT
    clipped = np.where(sky, np.clip(plane - med, -3.0 * mad, 3.0 * mad), 0.0)
    h_ok, v_ok = sky[:, :-1] & sky[:, 1:], sky[:-1, :] & sky[1:, :]
    n_pairs = int(np.sum(h_ok) + np.sum(v_ok))
    var = float(np.mean(clipped[sky] ** 2))
    if n_pairs < SKY_MIN_PIX or var <= SKY_VAR_TOL:
        return SKY_RHO_DEFAULT
    cov = (
        float(
            np.sum(clipped[:, :-1][h_ok] * clipped[:, 1:][h_ok])
            + np.sum(clipped[:-1, :][v_ok] * clipped[1:, :][v_ok])
        )
        / n_pairs
    )
    return float(np.clip(cov / var, SKY_RHO_LO, SKY_RHO_HI))


def _correlated_sky_plane(
    plane: Float32s,
    ok: npt.NDArray[np.bool_],
    *,
    sig_px: float,
    gen: np.random.Generator,
) -> Float32s:
    rho1 = _outer_sky_rho1(plane, ok)
    k = np.arange(-4, 5, dtype=np.float64)
    lo, hi = 0.2, 3.0
    for _ in range(15):
        mid = 0.5 * (lo + hi)
        g = np.exp(-0.5 * (k / mid) ** 2)
        if float(np.sum(g[:-1] * g[1:]) / np.sum(g * g)) < rho1:
            lo = mid
        else:
            hi = mid
    sigma = 0.5 * (lo + hi)
    g = np.exp(-0.5 * (k / sigma) ** 2)
    g /= float(np.sum(g))
    # For separable 2D filter g*g^T on unit white noise, exact SD is sum(g**2).
    sd_filt = max(float(np.sum(g * g)), 1e-6)
    noise = gaussian_filter(gen.normal(0.0, 1.0, size=plane.shape), sigma=sigma)
    return np.where(ok, noise * (sig_px / sd_filt), 0.0).astype(np.float32)


def _band_sig_px(wht_b: Float32s, ok: npt.NDArray[np.bool_]) -> float:
    return 1.0 / math.sqrt(max(float(np.median(wht_b[ok])), 1e-12))


def _sky_noise_plane(
    plane: Float32s,
    ok: npt.NDArray[np.bool_],
    wht_b: Float32s,
    *,
    gen: np.random.Generator,
) -> tuple[Float32s, float]:
    sig_px = _band_sig_px(wht_b, ok)
    return _correlated_sky_plane(plane, ok, sig_px=sig_px, gen=gen), sig_px


def _apply_band_injection(  # noqa: PLR0913 Explicit per-band injection inputs.
    plane: Float32s,
    ok: npt.NDArray[np.bool_],
    wht_b: Float32s,
    *,
    tpl: Floats,
    scale_snr: float,
    use_sky: bool,
    add_shot_noise: bool,
    gen: np.random.Generator,
) -> Float32s:
    if use_sky:
        out, sig_px = _sky_noise_plane(plane, ok, wht_b, gen=gen)
    else:
        sig_px = _band_sig_px(wht_b, ok)
        out = plane
    added = (scale_snr * sig_px / math.sqrt(max(float(np.sum(tpl * tpl)), 1e-12))) * tpl
    if add_shot_noise:
        # Scale Poisson variance with local depth (sig_px) rather than fixed gain.
        added = added + gen.normal(
            0.0, np.sqrt(np.maximum(added, 0.0) * max(sig_px, 1e-4) * 0.25)
        )
    return (out + added.astype(np.float32)).astype(np.float32)


def _inject_artefact_edge(
    out_f: Float32s,
    out_w: Float32s,
    *,
    force_sky_host: bool,
    gen: np.random.Generator,
) -> tuple[Float32s, Float32s]:
    if force_sky_host:
        for b_i in range(len(out_f)):
            ok = out_w[b_i] > 0.0
            if np.any(ok):
                out_f[b_i], _ = _sky_noise_plane(out_f[b_i], ok, out_w[b_i], gen=gen)
    out_w[:, :, :16] = 0.0
    out_f[:, :, :16] = 0.0
    return out_f, out_w


def inject_v7_object(  # noqa: PLR0913 Explicit flux/wht/band/class injection inputs.
    flux: Float32s,
    wht: Float32s,
    *,
    lam_um: Floats,
    pix_arcsec: Floats,
    cls_name: str,
    target_snr: float = 20.0,
    shift_px: float = 0.0,
    rng: np.random.Generator | None = None,
    add_shot_noise: bool = False,
    isolated_sky_host: bool = False,
    force_sky_host: bool = False,
) -> tuple[Float32s, Float32s]:
    """Inject a v7 astrophysical, null, or artefact signal into a host cutout."""
    gen = np.random.default_rng(0) if rng is None else rng
    out_f = np.asarray(flux, dtype=np.float32).copy()
    out_w = np.asarray(wht, dtype=np.float32).copy()
    if cls_name == "artefact_edge":
        return _inject_artefact_edge(
            out_f, out_w, force_sky_host=force_sky_host, gen=gen
        )
    dy, dx = _pick_injection_offset(cls_name, shift_px, gen)
    sed = _resolve_sed(cls_name, out_f, lam_um=lam_um, gen=gen)
    cr_band = int(gen.integers(0, len(lam_um))) if cls_name == "artefact_cr" else -1
    use_sky = force_sky_host or (isolated_sky_host and cls_name in V7_ISOLATED_CLASSES)
    geo_seed = int(gen.integers(0, 2**31 - 1))
    for b_i in range(len(lam_um)):
        ok = out_w[b_i] > 0.0
        if not np.any(ok):
            continue
        if cr_band >= 0 and b_i != cr_band:
            if use_sky:
                out_f[b_i], _ = _sky_noise_plane(out_f[b_i], ok, out_w[b_i], gen=gen)
            continue
        if not (math.isfinite(float(pix_arcsec[b_i])) and float(pix_arcsec[b_i]) > 0.0):
            msg = (
                f"pix_arcsec[{b_i}] must be finite and positive, "
                f"got {pix_arcsec[b_i]!r}."
            )
            raise ValueError(msg)
        out_f[b_i] = _apply_band_injection(
            out_f[b_i],
            ok,
            out_w[b_i],
            tpl=_spatial_template(
                cls_name,
                float(lam_um[b_i]),
                pix_arcsec=float(pix_arcsec[b_i]),
                offset=(
                    dy * CORE_REF_PIX / float(pix_arcsec[b_i]),
                    dx * CORE_REF_PIX / float(pix_arcsec[b_i]),
                ),
                rng=np.random.default_rng(geo_seed),
            ),
            scale_snr=target_snr * float(sed[b_i]),
            use_sky=use_sky,
            add_shot_noise=add_shot_noise,
            gen=gen,
        )
    return out_f, out_w


def split_dev_final_hosts(sample_ids: Sequence[str]) -> tuple[list[int], list[int]]:
    """Deterministically split host indices 50/50 into disjoint dev and final sets."""
    dev_idx: list[int] = []
    fin_idx: list[int] = []
    for i, sid in enumerate(sample_ids):
        bit = hashlib.sha256(str(sid).encode("utf-8")).digest()[0] & 1
        (dev_idx if bit == 0 else fin_idx).append(i)
    return dev_idx, fin_idx


def _sanitize_gate_scores(
    pos_scores: Floats, clean_bg_scores: Floats
) -> tuple[Floats, Floats, npt.NDArray[np.bool_]]:
    bg = clean_bg_scores[np.isfinite(clean_bg_scores)]
    # Keep -inf quarantined positives in the denominator to match field_bootstrap_ci.
    keep = ~np.isnan(pos_scores)
    return pos_scores[keep], bg, keep


def clean_bg_recall_at_fpr(
    pos_scores: Floats, clean_bg_scores: Floats, *, fpr: float = 0.01
) -> float:
    """Return recall at `fpr` calibrated strictly on clean background rows alone."""
    pos, bg, _ = _sanitize_gate_scores(pos_scores, clean_bg_scores)
    if len(bg) == 0 or len(pos) == 0:
        return 0.0
    thr = float(np.quantile(bg, 1.0 - fpr))
    return float(np.mean(pos >= thr))


def field_bootstrap_ci(  # noqa: PLR0913 Explicit scores, groups, and bootstrap knobs.
    pos_scores: Floats,
    pos_fields: Sequence[str],
    clean_bg_scores: Floats,
    *,
    fpr: float = 0.01,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute field-grouped cluster bootstrap (point, 2.5%, 97.5%) Recall@FPR."""
    pos_k, bg, keep = _sanitize_gate_scores(pos_scores, clean_bg_scores)
    if len(bg) == 0 or len(pos_k) == 0:
        return 0.0, 0.0, 0.0
    thr = float(np.quantile(bg, 1.0 - fpr))
    point = float(np.mean(pos_k >= thr))
    f_arr = np.asarray(pos_fields)[keep]
    by_f = [np.flatnonzero(f_arr == u) for u in sorted(set(f_arr.tolist()))]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([
            by_f[int(p)] for p in rng.integers(0, len(by_f), size=len(by_f))
        ])
        draws[b] = float(np.mean(pos_k[idx] >= thr))
    lo, hi = (float(v) for v in np.percentile(draws, [2.5, 97.5]).tolist())
    return point, lo, hi


def evaluate_class_gate(  # noqa: PLR0913 Explicit evaluation arrays and class metadata.
    class_name: str,
    pos_scores: Floats,
    pos_fields: Sequence[str],
    *,
    pos_quarantine: npt.NDArray[np.bool_],
    clean_bg_scores: Floats,
    fpr: float = 0.01,
    n_boot: int = 500,
) -> GateMetric:
    """Evaluate one v7 injection class against clean-background scores."""
    eff_pos = np.where(pos_quarantine, -np.inf, pos_scores)
    rec, lo, hi = field_bootstrap_ci(
        eff_pos, pos_fields, clean_bg_scores, fpr=fpr, n_boot=n_boot
    )
    pos_keep, bg_fin, _ = _sanitize_gate_scores(eff_pos, clean_bg_scores)
    if len(pos_keep) > 0 and len(bg_fin) > 0:
        y_true = np.concatenate([
            np.ones(len(pos_keep), dtype=np.int8),
            np.zeros(len(bg_fin), dtype=np.int8),
        ])
        y_score = np.concatenate([
            np.nan_to_num(pos_keep, nan=-1e9, neginf=-1e9, posinf=1e9),
            bg_fin,
        ])
        auroc = float(
            np.asarray(roc_auc_score(y_true, y_score), dtype=np.float64).item()
        )
    else:
        auroc = 0.5
    return GateMetric(
        class_name=class_name,
        n_pos=len(eff_pos),
        recall_1pct=rec,
        ci_lo=lo,
        ci_hi=hi,
        auroc=auroc,
        quarantine_rate=float(np.mean(pos_quarantine)) if len(pos_quarantine) else 0.0,
    )


def verify_hex_psf_fwhm_table(
    bands: Sequence[str] = ("f115w", "f200w", "f444w"),
) -> dict[str, Any]:
    """Check 18-hex FFT PSF FWHMs against `BAND_REGISTRY` within tolerance."""
    out: dict[str, Any] = {}
    for b in bands:
        spec = BAND_REGISTRY[b]
        pix = STREAM_WIDE_PIX if spec.is_miri else CORE_REF_PIX
        kern = jwst_hex_psf_kernel(spec.lam_um, pix_arcsec=pix)
        got = psf_fwhm_arcsec(kern, pix_arcsec=pix)
        out[b] = {
            "fwhm_got_arcsec": round(got, 4),
            "fwhm_ref_arcsec": round(spec.fwhm_nom_arcsec, 4),
            "ratio": round(got / max(spec.fwhm_nom_arcsec, 1e-4), 3),
        }
    return out
