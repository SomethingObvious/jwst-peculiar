"""Isolated CPU HST optical photometry sidecar for Engine 4 SED and LOBO scoring.

HST bands never enter BAND_REGISTRY, Engine 1, Engine 3, or training shards.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from jwst_peculiar.config import safe_world2pix, written
from jwst_peculiar.tierb.harmonize import (
    MJY_SR_TO_NJY_ARCSEC2,
    ResampleSpec,
    beam_matched_flux,
    drizzle_noise_scale,
    resample_affine_area,
    shared_pixel_scale,
)
from jwst_peculiar.tierb.harvest import load_fits_pair

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]
    Float32s = npt.NDArray[np.float32]

HST_BANDS: tuple[str, ...] = ("f435w", "f606w", "f814w")
HST_LAM_UM = np.array([0.433, 0.592, 0.804], dtype=np.float64)
HST_DLAM_UM = np.array([0.101, 0.231, 0.154], dtype=np.float64)
HST_FWHM_ARCSEC = np.array([0.105, 0.105, 0.105], dtype=np.float64)
HST_BEAM_ARCSEC = 0.18
HST_STAMP_PX = 32
HST_NATIVE_PIX_ARCSEC = 0.05
HST_DST_PIX_ARCSEC = 0.04
JWST_REF_PIX_ARCSEC = 0.03
_LEGACY_NOISE_INFLATE = drizzle_noise_scale(
    HST_NATIVE_PIX_ARCSEC, HST_DST_PIX_ARCSEC
) * shared_pixel_scale(1.0)
_SKY_RADIUS_PX = 11.0


def _measure_band_column(
    band_idx: int,
    sci_wht: tuple[Path, Path],
    *,
    ra_deg: Floats,
    dec_deg: Floats,
) -> tuple[Float32s, Float32s]:
    flx = np.full(len(ra_deg), np.nan, dtype=np.float32)
    err = np.full(len(ra_deg), np.nan, dtype=np.float32)
    mos = load_fits_pair(sci_wht[0], sci_wht[1])
    xs, ys = safe_world2pix(mos.wcs, ra_deg, dec_deg)
    njy_scale = MJY_SR_TO_NJY_ARCSEC2 * (HST_DST_PIX_ARCSEC**2)
    for i, (cx, cy) in enumerate(zip(xs, ys, strict=True)):
        cx_f, cy_f = float(cx), float(cy)
        if not (
            math.isfinite(cx_f)
            and math.isfinite(cy_f)
            and 0.0 <= cx_f < mos.flux.shape[1]
            and 0.0 <= cy_f < mos.flux.shape[0]
        ):
            continue
        cf, cw, _ = resample_affine_area(
            mos.flux,
            mos.wht,
            ResampleSpec(
                src_pix_arcsec=mos.pix_arcsec,
                dst_pix_arcsec=HST_DST_PIX_ARCSEC,
                dst_size=HST_STAMP_PX,
                rot_deg=0.0,
                center_xy=(cx_f, cy_f),
            ),
        )
        flx[i], err[i] = beam_matched_flux(
            cf.astype(np.float64) * njy_scale,
            cw.astype(np.float64) / (njy_scale**2),
            fwhm_px=float(HST_FWHM_ARCSEC[band_idx]) / HST_DST_PIX_ARCSEC,
            beam_px=HST_BEAM_ARCSEC / HST_DST_PIX_ARCSEC,
            sky_radius_px=_SKY_RADIUS_PX,
        )
    err *= np.float32(
        drizzle_noise_scale(HST_NATIVE_PIX_ARCSEC, mos.pix_arcsec)
        * shared_pixel_scale(HST_DST_PIX_ARCSEC / max(mos.pix_arcsec, 1e-6))
    )
    return flx, err


def extract_hst_sidecar(
    sample_ids: list[str],
    ra_deg: Floats,
    dec_deg: Floats,
    *,
    band_files: Mapping[str, tuple[Path, Path]],
    out_path: Path,
) -> Path:
    """Extract matched 0.18-arcsec HST ACS optical fluxes into a sidecar `.npz`."""
    n = len(sample_ids)
    hst_flux = np.full((n, len(HST_BANDS)), np.nan, dtype=np.float32)
    hst_err = np.full((n, len(HST_BANDS)), np.nan, dtype=np.float32)
    for b_i, band in enumerate(HST_BANDS):
        pair = band_files.get(band)
        if pair is None:
            continue
        hst_flux[:, b_i], hst_err[:, b_i] = _measure_band_column(
            b_i, pair, ra_deg=ra_deg, dec_deg=dec_deg
        )
    has_hst = np.any(
        np.isfinite(hst_flux) & np.isfinite(hst_err) & (hst_err > 0.0), axis=1
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with written(out_path) as tmp, tmp.open("wb") as fh:
        np.savez_compressed(
            fh,
            sample_id=np.array(sample_ids, dtype=np.str_),
            hst_bands=np.array(HST_BANDS, dtype=np.str_),
            hst_flux=hst_flux,
            hst_err=hst_err,
            has_hst=has_hst,
            unit_pix_arcsec=np.float32(HST_DST_PIX_ARCSEC),
            noise_inflated=np.array(1, dtype=np.bool_),
        )
    return out_path


def validate_hst_sidecar(path: Path) -> None:
    """Validate an HST sidecar `.npz` header and array shapes upfront."""
    _read_hst_npz(path)


def _read_hst_npz(
    path: Path,
) -> tuple[dict[str, int], Float32s, Float32s, npt.NDArray[np.bool_]]:
    with np.load(path, allow_pickle=False) as z:
        if "hst_bands" in z.files:
            got_bands = tuple(str(b).lower() for b in z["hst_bands"].tolist())
            if got_bands != HST_BANDS:
                msg = f"HST sidecar bands {got_bands} do not match {HST_BANDS}."
                raise ValueError(msg)
        raw_ids = [str(sid) for sid in z["sample_id"].tolist()]
        unit_pix = (
            float(np.asarray(z["unit_pix_arcsec"]).item())
            if "unit_pix_arcsec" in z.files
            else HST_DST_PIX_ARCSEC
        )
        if not (math.isfinite(unit_pix) and unit_pix > 0.0):
            msg = f"HST sidecar has invalid unit_pix_arcsec={unit_pix!r}."
            raise ValueError(msg)
        # Convert nJy/(unit_pix)^2 sidecar values to JWST nJy/(0.03")^2 units once.
        scale = np.float32((JWST_REF_PIX_ARCSEC / unit_pix) ** 2)
        err_mult = np.float32(
            1.0
            if "noise_inflated" in z.files
            and bool(np.asarray(z["noise_inflated"]).item())
            else _LEGACY_NOISE_INFLATE
        )
        src_f = np.asarray(z["hst_flux"], dtype=np.float32) * scale
        src_e = np.asarray(z["hst_err"], dtype=np.float32) * scale * err_mult
        src_h = np.asarray(z["has_hst"], dtype=np.bool_)
    expected = (len(raw_ids), len(HST_BANDS))
    if (
        src_f.shape != expected
        or src_e.shape != expected
        or src_h.shape != (len(raw_ids),)
    ):
        msg = (
            f"HST sidecar shapes {src_f.shape}/{src_e.shape}/{src_h.shape} "
            f"do not match expected {expected}."
        )
        raise ValueError(msg)
    lut = {sid: idx for idx, sid in enumerate(raw_ids)}
    if len(lut) != len(raw_ids):
        msg = f"HST sidecar {path} contains duplicate sample_id entries."
        raise ValueError(msg)
    return lut, src_f, src_e, src_h


def load_hst_sidecar(
    path: Path, sample_ids: list[str]
) -> tuple[Float32s, Float32s, npt.NDArray[np.bool_]]:
    """Load an HST sidecar aligned by `sample_id` in canonical (0.03-arcsec)^2 units."""
    n = len(sample_ids)
    flx = np.full((n, len(HST_BANDS)), np.nan, dtype=np.float32)
    err = np.full((n, len(HST_BANDS)), np.nan, dtype=np.float32)
    has = np.zeros(n, dtype=np.bool_)
    lut, src_f, src_e, src_h = _read_hst_npz(path)
    for i, sid in enumerate(sample_ids):
        j = lut.get(sid)
        if j is not None:
            flx[i] = src_f[j]
            err[i] = src_e[j]
            has[i] = src_h[j]
    return flx, err, has


def merge_hst_with_jwst_sed(  # noqa: PLR0913 Explicit flux/err/lam/dlam inputs.
    jwst_flux: Floats,
    jwst_err: Floats,
    *,
    jwst_lam: Floats,
    jwst_dlam: Floats,
    hst_flux: npt.NDArray[np.floating[Any]] | None,
    hst_err: npt.NDArray[np.floating[Any]] | None,
) -> tuple[Floats, Floats, Floats, Floats]:
    """Prepend HST optical sidecar columns for SED Bayes factors and phot LOBO."""
    if hst_flux is None or hst_err is None:
        return jwst_flux, jwst_err, jwst_lam, jwst_dlam
    return (
        np.concatenate([np.asarray(hst_flux, dtype=np.float64), jwst_flux], axis=1),
        np.concatenate([np.asarray(hst_err, dtype=np.float64), jwst_err], axis=1),
        np.concatenate([HST_LAM_UM, jwst_lam]),
        np.concatenate([HST_DLAM_UM, jwst_dlam]),
    )
