"""Provide cloud-ready public DJA v7 JWST mosaic harvesting and shard streaming."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import queue
import re
import struct
import sys
import tarfile
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Self
import urllib.parse
import urllib.request
import warnings
import zipfile
import zlib

from astropy.io import fits
import numpy as np
from scipy.ndimage import label as ndi_label
from scipy.ndimage import maximum_filter, uniform_filter1d
import torch

from jwst_peculiar.config import (
    arcsec_per_pixel,
    safe_world2pix,
    sky_wcs,
    to_mjy_sr,
    written,
)
from jwst_peculiar.tierb.backbone import (
    NUM_BAND_TOKENS,
    PackedBandInputs,
    apply_d4_transform,
)
from jwst_peculiar.tierb.cloud import (
    download_file,
    drain_queue,
    file_sha256,
    get_stop_aware,
    local_file_url_path,
    put_stop_aware,
    stream_shards_fifo,
    url_basename,
)
from jwst_peculiar.tierb.harmonize import (
    BAND_REGISTRY,
    MJY_SR_TO_NJY_ARCSEC2,
    MJY_SR_TO_NJY_PIX,
    ResampleSpec,
    SplitManifest,
    band_optical_meta,
    calibrate_sky_noise,
    log_depth,
    pack_sanitized_pair,
    resample_affine_area,
    unpack_sanitized_pair,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Mapping

    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]

DJA_V7_INDEX_URL = "https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/index.html"
SW_MAX_UM = 2.4
LW_MAX_UM = 5.0
STREAM_SW_PIX = 0.03
STREAM_LW_PIX = 0.03
STREAM_WIDE_PIX = 0.09
STAMP_SIZE = 64
DEFAULT_SAMPLES_PER_SHARD = 512
MIN_CUTOUT_VALID_FRAC = 0.25
MAX_SHARD_LANES = 4
SHUFFLE_BUFFER_SAMPLES = 2048
# Blind holdout sky cones (ra_deg, dec_deg, radius_arcsec) are enforced at both
# harvest time and stream-time training via _BLIND_GUARD. Because v7 locks out
# MINERVA-UDS DR0 and MACS 1423 in FRESH_HOLDOUT_LOCKOUTS, training requires a
# UDS-free re-harvested manifest (or downstream strict_blind filtering for eval).
DEFAULT_BLIND_HOLDOUTS: tuple[tuple[float, float, float], ...] = (
    (150.12, 2.25, 1200.0),  # PRIMER-COSMOS is a blind holdout core.
    (3.59, -30.39, 720.0),  # Abell 2744 is widened past abell2744par (570.8").
    (24.35, -8.45, 360.0),  # WHL0137 / Sunrise is a blind holdout core.
    (110.83, -73.45, 360.0),  # SMACS 0723 is a blind holdout core.
)
FRESH_HOLDOUT_LOCKOUTS: tuple[tuple[float, float, float], ...] = (
    (34.35, -5.18, 1800.0),  # MINERVA-UDS DR0 stays training- and ref-disjoint.
    (215.949, 24.078, 900.0),  # CANUCS MACS 1423 is the fresh Phase 3 holdout.
)
ALL_BLIND_HOLDOUTS: tuple[tuple[float, float, float], ...] = (
    *DEFAULT_BLIND_HOLDOUTS,
    *FRESH_HOLDOUT_LOCKOUTS,
)
_BLIND_GUARD = SplitManifest(list(ALL_BLIND_HOLDOUTS))
MIN_MULTIBAND_COUNT = 2
_QUALITY_CHUNK_LINES = 256
_QUALITY_MAX_SAMPLE_PIX = 4_000_000
_LOCAL_EXCLUDED_TOKENS = (
    "bgsub",
    "bcgmodel",
    "psfconv",
    "jwst_niriss",
    "hst_wfc3",
)
_SKY_WHT_BLOCK = 64
_SKY_WHT_MIN_PIX = 16
_BRIGHT_SNR_CUT = 3.0
_POISSON_DIP_RATIO = 0.85
_STRIPE_MIN_LINE_PIX = 32
_STRIPE_DETREND_WIN = 65
_STRIPE_MAX_Z = 6.0
_DEAD_BAND_MIN_SNR = 2.0
_QUALITY_MIN_SOURCES = 10
_QUALITY_MAX_SOURCES = 200
_QUALITY_HALF_BOX = 2
_MAD_TO_SIGMA = 1.4826
_HREF_RE = re.compile(
    r'href=["\'](https://s3\.amazonaws\.com/grizli-v2/JwstMosaics/v7/[^"\']+)["\']'
)
_MOSAIC_RE = re.compile(
    r"^(?P<field>.+?)-(?:grizli-)?v(?P<ver>\d+\.\d+)-(?P<band>f\d{3,4}[wmn]2?)"
    r"(?:-(?P<pupil>f\d{3,4}[wmn]2?))?(?:-[a-z0-9]+)*_(?:dr[cz])_(?P<kind>sci|wht)\.fits\.gz$"
)
_PHOT_RE = re.compile(
    r"^(?P<field>.+?)-grizli-v(?P<ver>\d+\.\d+)(?:-fix)?_phot(?P<ap>_apcorr)?\.fits$"
)
# Harvested 24-slot shards and their checkpoints store these slots, so the map stays
# fixed even though its modulo puts some MIRI bands on NIRCam slots.
BAND_SLOT_MAP: dict[str, int] = {
    name: idx % NUM_BAND_TOKENS for idx, name in enumerate(sorted(BAND_REGISTRY))
}


@dataclass(frozen=True)
class DjaBandPair:
    """Store matched public science and weight mosaic URLs for one field band."""

    band: str
    sci_url: str
    wht_url: str


@dataclass(frozen=True)
class DjaFieldAssets:
    """Hold resolved public DJA v7 mosaic bands and a photometric catalogue.

    Each instance covers one field.
    """

    field: str
    bands: dict[str, DjaBandPair]
    phot_url: str | None


@dataclass(frozen=True)
class HarvestConfig:
    """Configure cloud CPU High-RAM DJA or local mosaic shard harvesting."""

    out_dir: Path
    max_sources_per_field: int = 2000
    samples_per_shard: int = DEFAULT_SAMPLES_PER_SHARD
    val_fraction: float = 0.08
    seed: int = 42
    blind: bool = False
    blind_all: bool = False


@dataclass(frozen=True)
class LoadedMosaic:
    """Calibrated FITS mosaic flux, inverse-variance weight, WCS, and scale."""

    flux: npt.NDArray[np.float32]
    wht: npt.NDArray[np.float32]
    wcs: Any
    pix_arcsec: float


def _parse_ver(raw: str) -> tuple[int, int]:
    major, minor = raw.split(".", 1)
    return int(major), int(minor)


def _update_best_phot(
    phots: dict[str, tuple[tuple[int, int, int], str]],
    url: str,
    match: re.Match[str],
) -> None:
    field = match.group("field")
    rank = (*_parse_ver(match.group("ver")), 1 if match.group("ap") else 0)
    prev = phots.get(field)
    if prev is None or rank > prev[0]:
        phots[field] = (rank, url)


def _update_best_mosaic(
    mosaics: dict[tuple[str, str], dict[str, tuple[tuple[int, int], str]]],
    url: str,
    match: re.Match[str],
) -> None:
    band = (match.group("pupil") or match.group("band")).lower()
    if band not in BAND_REGISTRY:
        return
    key = (match.group("field"), band)
    kind = match.group("kind")
    ver = _parse_ver(match.group("ver"))
    slot = mosaics[key]
    prev = slot.get(kind)
    if prev is None or ver > prev[0]:
        slot[kind] = (ver, url)


def parse_dja_v7_index(html_text: str) -> dict[str, DjaFieldAssets]:
    """Parse the live DJA v7 HTML index into field-grouped (sci, wht, phot) assets."""
    mosaics: dict[tuple[str, str], dict[str, tuple[tuple[int, int], str]]] = (
        defaultdict(dict)
    )
    phots: dict[str, tuple[tuple[int, int, int], str]] = {}
    for url in sorted(set(_HREF_RE.findall(html_text))):
        fname = url_basename(url)
        if m_mos := _MOSAIC_RE.match(fname):
            _update_best_mosaic(mosaics, url, m_mos)
        elif m_ph := _PHOT_RE.match(fname):
            _update_best_phot(phots, url, m_ph)

    by_field: dict[str, dict[str, DjaBandPair]] = defaultdict(dict)
    for (field, band), parts in mosaics.items():
        if "sci" in parts and "wht" in parts:
            by_field[field][band] = DjaBandPair(
                band=band,
                sci_url=parts["sci"][1],
                wht_url=parts["wht"][1],
            )
    return {
        field: DjaFieldAssets(
            field=field,
            bands=dict(sorted(bands.items())),
            phot_url=phots[field][1] if field in phots else None,
        )
        for field, bands in sorted(by_field.items())
        if len(bands) >= MIN_MULTIBAND_COUNT
    }


def _open_url(url: str, *, timeout: int) -> Any:  # noqa: ANN401 urllib returns a response stream.
    if not url.startswith(("https://", "http://", "file://")):
        msg = f"Unsupported URL scheme: {url}"
        raise ValueError(msg)
    req = urllib.request.Request(  # noqa: S310 The http/https/file URL is validated.
        url, headers={"User-Agent": "jwst-tierb-harvester/1.0"}
    )
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 The http/https/file URL is validated.


def fetch_dja_v7_index(url: str = DJA_V7_INDEX_URL) -> dict[str, DjaFieldAssets]:
    """Download and parse the public DJA v7 mosaic index without credentials."""
    with _open_url(url, timeout=30) as resp:
        html_text = resp.read().decode("utf-8", errors="ignore")
    return parse_dja_v7_index(html_text)


def _apply_catalog_quality_masks(
    cols: dict[str, str], getter: Callable[[str], Any], ok: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    if "flag" in cols:
        # SEP bit 1 (0x01) marks deblended sources (arcs, pairs), not defects.
        ok &= (np.asarray(getter(cols["flag"]), dtype=np.int64) & ~1) == 0
    for zero_col in ("flag_artifact", "flag_high_bcgcontami", "warn_flag"):
        if zero_col in cols:
            vals = np.asarray(getter(cols[zero_col]), dtype=np.float64)
            ok &= np.isfinite(vals) & (vals == 0.0)
    for one_col in ("use_phot", "flag_nircam"):
        if one_col in cols:
            vals = np.asarray(getter(cols[one_col]), dtype=np.float64)
            ok &= np.isfinite(vals) & (vals == 1.0)
    return ok


def _extract_catalog_coords(
    cols: dict[str, str],
    getter: Callable[[str], Any],
    *,
    source_path: Path,
    max_sources: int,
    seed: int,
) -> tuple[Floats, Floats]:
    if "ra" not in cols or "dec" not in cols:
        msg = f"{source_path} must contain 'ra' and 'dec' columns."
        raise ValueError(msg)
    ra = np.asarray(getter(cols["ra"]), dtype=np.float64)
    dec = np.asarray(getter(cols["dec"]), dtype=np.float64)
    ok = _apply_catalog_quality_masks(cols, getter, np.isfinite(ra) & np.isfinite(dec))
    return _subsample_coords(ra[ok], dec[ok], max_sources=max_sources, seed=seed)


def _read_phot_catalog(
    phot_path: Path, *, max_sources: int, seed: int
) -> tuple[Floats, Floats]:
    """Read finite (ra_deg, dec_deg) sky positions from a DJA `_phot.fits` table."""
    with fits.open(phot_path, memmap=True) as hdul:
        hdul_any: Any = hdul
        data = hdul_any[1].data
        cols = {c.lower(): c for c in data.columns.names}
        return _extract_catalog_coords(
            cols,
            lambda name: data[name],
            source_path=phot_path,
            max_sources=max_sources,
            seed=seed,
        )


def _band_stream_specs(band: str) -> list[tuple[int, float, bool]]:
    lam = BAND_REGISTRY[band].lam_um
    if lam < SW_MAX_UM:
        return [(0, STREAM_SW_PIX, False)]
    if lam < LW_MAX_UM:
        return [(1, STREAM_LW_PIX, False), (2, STREAM_WIDE_PIX, True)]
    return [(2, STREAM_WIDE_PIX, True)]


def _read_first_image(path: Path) -> tuple[npt.NDArray[np.float32], Any]:
    with fits.open(path, memmap=False) as hdul:
        h_any: Any = hdul
        for hdu in h_any:
            data = hdu.data
            if (
                isinstance(data, np.ndarray)
                and data.ndim == 2  # noqa: PLR2004 2D celestial image plane.
                and data.dtype.kind in "fiu"
            ):
                return np.asarray(data, dtype=np.float32), hdu.header
    msg = f"{path} does not contain a 2D numeric image HDU."
    raise ValueError(msg)


def _read_i2d_sci_wht(
    path: Path,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], Any]:
    with fits.open(path, memmap=False) as hdul:
        h_any: Any = hdul
        sci_hdu = h_any["SCI"]
        wht_hdu = h_any["WHT"]
        return (
            np.asarray(sci_hdu.data, dtype=np.float32),
            np.asarray(wht_hdu.data, dtype=np.float32),
            sci_hdu.header,
        )


def _repair_poisson_wht_blocks(
    wht: npt.NDArray[np.float32],
    sky: npt.NDArray[np.bool_],
    bright: npt.NDArray[np.bool_],
    *,
    w_global: float,
) -> npt.NDArray[np.float32]:
    h, w = wht.shape
    out = wht.copy()
    for y0 in range(0, h, _SKY_WHT_BLOCK):
        y1 = min(h, y0 + _SKY_WHT_BLOCK)
        for x0 in range(0, w, _SKY_WHT_BLOCK):
            x1 = min(w, x0 + _SKY_WHT_BLOCK)
            b_tile = bright[y0:y1, x0:x1]
            if not np.any(b_tile):
                continue
            s_tile = sky[y0:y1, x0:x1]
            w_tile = out[y0:y1, x0:x1]
            w_loc = (
                float(np.median(w_tile[s_tile]))
                if int(np.sum(s_tile)) >= _SKY_WHT_MIN_PIX
                else w_global
            )
            dip = b_tile & (w_tile < _POISSON_DIP_RATIO * w_loc)
            if np.any(dip):
                w_tile[dip] = np.float32(w_loc)
    return out


def reconstruct_sky_wht(
    flux: npt.NDArray[np.floating[Any]],
    wht_or_rms: npt.NDArray[np.floating[Any]],
    *,
    is_rms: bool = False,
) -> npt.NDArray[np.float32]:
    """Reconstruct sky-only inverse-variance weight by undoing Poisson source dips."""
    f_arr = np.asarray(flux, dtype=np.float32)
    raw = np.asarray(wht_or_rms, dtype=np.float32)
    valid = np.isfinite(f_arr) & np.isfinite(raw) & (raw > 0.0)
    wht = np.zeros_like(raw, dtype=np.float32)
    if is_rms:
        safe_raw = np.where(valid, raw, np.float32(1.0))
        np.divide(np.float32(1.0), np.square(safe_raw), out=wht, where=valid)
    else:
        wht = np.where(valid, raw, np.float32(0.0)).astype(np.float32)
    safe_f = np.where(valid, f_arr, np.float32(0.0))
    safe_w = np.where(valid, np.maximum(wht, np.float32(0.0)), np.float32(0.0))
    snr = safe_f * np.sqrt(safe_w)
    sky = valid & (np.abs(snr) <= _BRIGHT_SNR_CUT)
    bright = valid & (snr > _BRIGHT_SNR_CUT)
    if int(np.sum(sky)) < _SKY_WHT_MIN_PIX or not np.any(bright):
        return wht
    return _repair_poisson_wht_blocks(
        wht, sky, bright, w_global=float(np.median(wht[sky]))
    )


def _stripe_chunk_medians(
    f_blk: npt.NDArray[np.float32],
    w_blk: npt.NDArray[np.float32],
    *,
    min_pix: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.intp]] | None:
    ok = np.isfinite(f_blk) & np.isfinite(w_blk) & (w_blk > 0.0)
    cnt = np.sum(ok, axis=1)
    good_i = np.flatnonzero(cnt >= min_pix)
    if good_i.size == 0:
        return None
    ok_g = ok[good_i]
    z_g = np.clip(
        np.where(ok_g, f_blk[good_i], np.float32(0.0))
        * np.sqrt(np.where(ok_g, w_blk[good_i], np.float32(0.0))),
        np.float32(-20.0),
        np.float32(20.0),
    )
    return (
        np.nanmedian(np.where(ok_g, z_g, np.float32(np.nan)), axis=1).astype(
            np.float64
        ),
        cnt[good_i],
    )


def _axis_stripe_z_chunked(
    flux: npt.NDArray[np.floating[Any]],
    wht: npt.NDArray[np.floating[Any]],
    *,
    axis: int,
) -> float:
    line_dim, cross_dim = flux.shape if axis == 1 else (flux.shape[1], flux.shape[0])
    # Cap cross-axis stride at <=2 so 0.10-sigma 1/f stripes remain >6 sigma while
    # keeping per-chunk working sets small (~16-32 MiB on 16k x 16k mosaics).
    step = 2 if cross_dim > 8192 else 1  # noqa: PLR2004 Halve only >8k cross-axis.
    min_pix = max(8, _STRIPE_MIN_LINE_PIX // step)
    meds_parts: list[npt.NDArray[np.float64]] = []
    cnt_parts: list[npt.NDArray[np.intp]] = []
    for lo in range(0, line_dim, _QUALITY_CHUNK_LINES):
        hi = min(line_dim, lo + _QUALITY_CHUNK_LINES)
        res = _stripe_chunk_medians(
            np.asarray(
                flux[lo:hi, ::step] if axis == 1 else flux[::step, lo:hi].T,
                dtype=np.float32,
            ),
            np.asarray(
                wht[lo:hi, ::step] if axis == 1 else wht[::step, lo:hi].T,
                dtype=np.float32,
            ),
            min_pix=min_pix,
        )
        if res is not None:
            meds_parts.append(res[0])
            cnt_parts.append(res[1])
    if not meds_parts:
        return 0.0
    meds = np.concatenate(meds_parts)
    if meds.size < _STRIPE_MIN_LINE_PIX:
        return 0.0
    # High-pass detrend removes smooth cluster ICL gradients while keeping 1/f stripes.
    hp = meds - uniform_filter1d(
        meds, size=min(_STRIPE_DETREND_WIN, meds.size), mode="nearest"
    )
    mad_lines = float(np.median(np.abs(hp - float(np.median(hp)))))
    return mad_lines * math.sqrt(float(np.median(np.concatenate(cnt_parts))))


def _box_peak_snr(mos: LoadedMosaic, iy: int, ix: int) -> float:
    hb = _QUALITY_HALF_BOX
    f_box = np.asarray(
        mos.flux[iy - hb : iy + hb + 1, ix - hb : ix + hb + 1], dtype=np.float64
    )
    w_box = np.asarray(
        mos.wht[iy - hb : iy + hb + 1, ix - hb : ix + hb + 1], dtype=np.float64
    )
    ok = np.isfinite(f_box) & np.isfinite(w_box) & (w_box > 0.0)
    z_box = np.where(
        ok, np.where(ok, f_box, 0.0) * np.sqrt(np.where(ok, w_box, 0.0)), 0.0
    )
    return float(np.max(z_box))


def _median_bright_peak_snr(
    mos: LoadedMosaic,
    coords: tuple[Floats, Floats] | None,
) -> float:
    if coords is None or len(coords[0]) < _QUALITY_MIN_SOURCES:
        return math.nan
    h_img, w_img = mos.flux.shape
    xs, ys = safe_world2pix(mos.wcs, coords[0], coords[1])
    hb = _QUALITY_HALF_BOX
    peaks: list[float] = []
    for cx, cy in zip(xs, ys, strict=True):
        cx_f, cy_f = float(cx), float(cy)
        if not (math.isfinite(cx_f) and math.isfinite(cy_f)):
            continue
        ix, iy = round(cx_f), round(cy_f)
        if hb <= ix < w_img - hb and hb <= iy < h_img - hb:
            peaks.append(_box_peak_snr(mos, iy, ix))
    if len(peaks) < _QUALITY_MIN_SOURCES:
        return math.nan
    top = np.sort(np.asarray(peaks, dtype=np.float64))[-_QUALITY_MAX_SOURCES:]
    return float(np.median(top))


def check_mosaic_band_quality(
    mos: LoadedMosaic,
    coords: tuple[Floats, Floats] | None = None,
) -> tuple[bool, dict[str, float]]:
    """Flag dead-flux or strongly striped mosaics before shard harvesting."""
    stride = max(1, math.ceil(math.sqrt(mos.flux.size / _QUALITY_MAX_SAMPLE_PIX)))
    f_sub = np.asarray(mos.flux[::stride, ::stride], dtype=np.float32)
    w_sub = np.asarray(mos.wht[::stride, ::stride], dtype=np.float32)
    valid_s = np.isfinite(f_sub) & np.isfinite(w_sub) & (w_sub > 0.0)
    z_sub = f_sub[valid_s] * np.sqrt(w_sub[valid_s])
    sky_vals = z_sub[np.abs(z_sub) <= _BRIGHT_SNR_CUT].astype(np.float64)
    sky_mad = (
        float(np.median(np.abs(sky_vals - float(np.median(sky_vals)))))
        if sky_vals.size >= _SKY_WHT_MIN_PIX
        else 0.0
    )
    norm_mad = max(sky_mad, 1.0 / _MAD_TO_SIGMA)
    stripe_z = (
        max(
            _axis_stripe_z_chunked(mos.flux, mos.wht, axis=1),
            _axis_stripe_z_chunked(mos.flux, mos.wht, axis=0),
        )
        / norm_mad
    )
    med_peak_snr = _median_bright_peak_snr(mos, coords)
    dead = math.isfinite(med_peak_snr) and med_peak_snr < _DEAD_BAND_MIN_SNR
    metrics = {
        "sky_sigma_mad": sky_mad * _MAD_TO_SIGMA,
        "stripe_z": stripe_z,
        "med_peak_snr": med_peak_snr,
    }
    return (not dead and stripe_z <= _STRIPE_MAX_Z), metrics


def _resolve_bunit_scale(sci_path: Path, hdr: Any, pix_arcsec: float) -> float:  # noqa: ANN401 astropy has no types
    raw_bunit = str(hdr.get("BUNIT", "")).strip() if "BUNIT" in hdr else ""
    if not raw_bunit:
        # Missing BUNIT falls back to DJA 10 nJy/px rather than silent MJy/sr.
        warnings.warn(
            f"{sci_path} has an unusable BUNIT. Assuming DJA 10 nJy per pixel.",
            stacklevel=3,
        )
        return 10.0 / (pix_arcsec**2 * MJY_SR_TO_NJY_ARCSEC2)
    scale = to_mjy_sr(hdr)
    if scale is None or scale <= 0.0:
        msg = f"{sci_path} has unrecognised BUNIT {raw_bunit!r}."
        raise ValueError(msg)
    return scale


def load_fits_pair(sci_path: Path, wht_path: Path) -> LoadedMosaic:
    """Load and sky-calibrate a FITS science and weight or RMS mosaic pair."""
    if sci_path == wht_path:
        raw_f, raw_w, hdr = _read_i2d_sci_wht(sci_path)
    else:
        raw_f, hdr = _read_first_image(sci_path)
        raw_w, _ = _read_first_image(wht_path)
        if "_rms.fits" in wht_path.name.lower():
            raw_w = reconstruct_sky_wht(raw_f, raw_w, is_rms=True)
    wcs = sky_wcs(hdr)
    pix_arcsec = arcsec_per_pixel(wcs)
    scale = _resolve_bunit_scale(sci_path, hdr, pix_arcsec)
    raw_f *= np.float32(scale)
    raw_w /= np.float32(scale**2)
    w_cal, _, _ = calibrate_sky_noise(
        raw_f, raw_w, inplace=True, compute_autocorr=False
    )
    del raw_w
    return LoadedMosaic(flux=raw_f, wht=w_cal, wcs=wcs, pix_arcsec=pix_arcsec)


def _cut_single_stream(
    band: str,
    mos: LoadedMosaic,
    *,
    center: tuple[float, float],
    stream_spec: tuple[int, float, bool],
) -> dict[str, Any] | None:
    stream_id, dst_pix, is_wide = stream_spec
    spec = ResampleSpec(
        src_pix_arcsec=mos.pix_arcsec,
        dst_pix_arcsec=dst_pix,
        dst_size=STAMP_SIZE,
        rot_deg=0.0,
        center_xy=center,
    )
    cf, cw, _ = resample_affine_area(mos.flux, mos.wht, spec)
    valid_w = cw[cw > 0.0]
    if len(valid_w) < int(STAMP_SIZE * STAMP_SIZE * MIN_CUTOUT_VALID_FRAC):
        return None
    sigma_med = float(1.0 / math.sqrt(float(np.median(valid_w))))
    raw_bytes = pack_sanitized_pair(cf, cw)
    return {
        "stream_id": stream_id,
        "band_slot": BAND_SLOT_MAP[band],
        "m_opt": band_optical_meta(
            band, pix_arcsec=dst_pix, sigma_med=sigma_med, is_wide=is_wide
        ),
        "packed": np.frombuffer(raw_bytes, dtype=np.uint8).copy(),
        "src_pix_arcsec": float(mos.pix_arcsec),
    }


def _cut_one_object(
    band: str,
    mos: LoadedMosaic,
    *,
    center: tuple[float, float],
    specs: list[tuple[int, float, bool]],
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for s_spec in specs:
        rec = _cut_single_stream(band, mos, center=center, stream_spec=s_spec)
        if rec is not None:
            recs.append(rec)
    return recs


_SPILL_HDR = struct.Struct("<IHHf6fI")
_SPILL_MAX_BUCKETS = 128
_SPILL_OBJS_PER_BUCKET = 1024
_SPILL_BUF_BYTES = 65536


class _BandSpillStore:
    """Spill packed band records to sequential binary buckets to bound RAM and SSD."""

    def __init__(self, tmp_dir: Path, *, n_objects: int) -> None:
        self._tmp_dir = tmp_dir
        self._n_buckets = min(
            _SPILL_MAX_BUCKETS,
            max(1, math.ceil(max(n_objects, 1) / _SPILL_OBJS_PER_BUCKET)),
        )
        self._bucket_span = max(1, math.ceil(max(n_objects, 1) / self._n_buckets))
        self._paths: dict[int, Path] = {}
        self._fhs: dict[int, Any] = {}

    def _bucket_fh(self, b_id: int) -> Any:  # noqa: ANN401 BufferedWriter handle.
        fh = self._fhs.get(b_id)
        if fh is None:
            path = self._tmp_dir / f"spill_b{b_id:03d}.bin"
            self._paths[b_id] = path
            fh = path.open("wb", buffering=_SPILL_BUF_BYTES)
            self._fhs[b_id] = fh
        return fh

    def add(self, obj_idx: int, recs: list[dict[str, Any]]) -> None:
        if not recs:
            return
        b_id = min(obj_idx // self._bucket_span, self._n_buckets - 1)
        fh = self._bucket_fh(b_id)
        for rec in recs:
            m_opt = np.asarray(rec["m_opt"], dtype=np.float32)
            if m_opt.shape != (6,):
                msg = f"Expected m_opt shape (6,), got {m_opt.shape}."
                raise ValueError(msg)
            blob = np.asarray(rec["packed"], dtype=np.uint8).tobytes()
            fh.write(
                _SPILL_HDR.pack(
                    int(obj_idx),
                    int(rec["stream_id"]),
                    int(rec["band_slot"]),
                    float(rec.get("src_pix_arcsec", 0.0)),
                    *m_opt.tolist(),
                    len(blob),
                )
            )
            fh.write(blob)

    def _close_writers(self) -> None:
        for fh in self._fhs.values():
            fh.close()
        self._fhs.clear()

    @staticmethod
    def _unpack_bucket(raw: bytes) -> dict[int, list[dict[str, Any]]]:
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        hdr_size = _SPILL_HDR.size
        pos, end = 0, len(raw)
        while pos < end:
            hdr = _SPILL_HDR.unpack_from(raw, pos)
            pos += hdr_size
            p_len = int(hdr[10])
            grouped[int(hdr[0])].append({
                "stream_id": int(hdr[1]),
                "band_slot": int(hdr[2]),
                "m_opt": np.array(hdr[4:10], dtype=np.float32),
                "packed": np.frombuffer(
                    raw, dtype=np.uint8, count=p_len, offset=pos
                ).copy(),
                "src_pix_arcsec": float(hdr[3]),
            })
            pos += p_len
        return grouped

    def iter_objects(self) -> Iterator[tuple[int, list[dict[str, Any]]]]:
        self._close_writers()
        for b_id in sorted(self._paths):
            path = self._paths.pop(b_id)
            if not path.is_file():
                continue
            try:
                raw = path.read_bytes()
            finally:
                path.unlink(missing_ok=True)
            grouped = self._unpack_bucket(raw)
            for obj_idx in sorted(grouped):
                yield obj_idx, grouped[obj_idx]

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._close_writers()
        for path in self._paths.values():
            path.unlink(missing_ok=True)
        self._paths.clear()


def _blas_single_thread_ctx() -> Any:  # noqa: ANN401 Optional threadpoolctl context manager.
    try:
        tpc = importlib.import_module("threadpoolctl")
    except ModuleNotFoundError:
        return nullcontext()
    return tpc.threadpool_limits(limits=1)


def _cut_band_objects(
    band: str,
    mos: LoadedMosaic,
    *,
    coords: tuple[Floats, Floats],
    store: _BandSpillStore,
) -> None:
    h_img, w_img = mos.flux.shape
    xs, ys = safe_world2pix(mos.wcs, coords[0], coords[1])
    specs = _band_stream_specs(band)
    valid_items = [
        (obj_i, (cx_f, cy_f))
        for obj_i, (cx, cy) in enumerate(zip(xs, ys, strict=True))
        if math.isfinite(cx_f := float(cx))
        and math.isfinite(cy_f := float(cy))
        and 0.0 <= cx_f < w_img
        and 0.0 <= cy_f < h_img
    ]
    n_workers = min(8, os.cpu_count() or 1)
    if n_workers <= 1 or len(valid_items) < 64:  # noqa: PLR2004 Tiny batches skip thread overhead.
        for obj_i, center in valid_items:
            recs = _cut_one_object(band, mos, center=center, specs=specs)
            if recs:
                store.add(obj_i, recs)
        return

    def _work(
        item: tuple[int, tuple[float, float]],
    ) -> tuple[int, list[dict[str, Any]]]:
        return item[0], _cut_one_object(band, mos, center=item[1], specs=specs)

    with _blas_single_thread_ctx(), ThreadPoolExecutor(max_workers=n_workers) as pool:
        for obj_i, recs in pool.map(_work, valid_items):
            if recs:
                store.add(obj_i, recs)


def _serialize_sample_npz(
    sample_id: str,
    *,
    ra: float,
    dec: float,
    bands: list[dict[str, Any]],
) -> bytes:
    buf = io.BytesIO()
    blobs = [b["packed"] for b in bands]
    np.savez(
        buf,
        sample_id=np.array(sample_id),
        ra_deg=np.float64(ra),
        dec_deg=np.float64(dec),
        stream_id=np.array([b["stream_id"] for b in bands], dtype=np.int64),
        band_slot=np.array([b["band_slot"] for b in bands], dtype=np.int64),
        m_opt=np.stack([b["m_opt"] for b in bands]).astype(np.float32),
        packed_blob=np.concatenate(blobs),
        packed_lens=np.array([len(x) for x in blobs], dtype=np.int64),
        src_pix_arcsec=np.array(
            [float(b.get("src_pix_arcsec", 0.0)) for b in bands], dtype=np.float32
        ),
    )
    return buf.getvalue()


def _write_one_tar_shard(chunk: list[tuple[str, bytes]], dst: Path) -> str:
    with written(dst) as tmp, tarfile.open(tmp, "w") as tf:
        for name, payload in chunk:
            info = tarfile.TarInfo(name=f"{name}.npz")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return dst.as_uri()


SKY_SPLIT_CELL_DEG = 0.05


@lru_cache(maxsize=4096)
def _cell_bucket(dec_idx: int, ra_idx: int, n_tiles: int) -> int:
    digest = hashlib.blake2b(f"{dec_idx}:{ra_idx}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % n_tiles


def _sky_tile_ids(
    ra_deg: Floats, dec_deg: Floats, n_tiles: int
) -> npt.NDArray[np.int64]:
    """Hash each source's equal-area sky cell into [0, n_tiles) across mosaics."""
    ra_safe = np.where(np.isfinite(ra_deg), np.mod(ra_deg, 360.0), 0.0)
    dec_safe = np.where(np.isfinite(dec_deg), np.clip(dec_deg, -90.0, 90.0), 0.0)
    dec_bin = np.floor(dec_safe / SKY_SPLIT_CELL_DEG).astype(np.int64)
    dec_mid = (dec_bin.astype(np.float64) + 0.5) * SKY_SPLIT_CELL_DEG
    cos_dec = np.maximum(np.cos(np.radians(np.clip(dec_mid, -89.9, 89.9))), 0.05)
    ra_bin = np.floor((ra_safe * cos_dec) / SKY_SPLIT_CELL_DEG).astype(np.int64)
    return np.fromiter(
        (
            _cell_bucket(d_i, r_i, n_tiles)
            for d_i, r_i in zip(dec_bin.tolist(), ra_bin.tolist(), strict=True)
        ),
        dtype=np.int64,
        count=len(ra_deg),
    )


def _near_split_boundary(
    ra_deg: Floats,
    dec_deg: Floats,
    *,
    is_val: npt.NDArray[np.bool_],
    n_tiles: int,
    buf_arcsec: float,
) -> npt.NDArray[np.bool_]:
    """Flag sources within `buf_arcsec` of a sky cell with opposite train/val split."""
    if buf_arcsec <= 0.0 or len(ra_deg) == 0:
        return np.zeros(len(ra_deg), dtype=np.bool_)
    d_deg = buf_arcsec / 3600.0
    cos_pt = np.maximum(np.cos(np.radians(np.clip(dec_deg, -89.9, 89.9))), 0.05)
    d_ra = d_deg / cos_pt
    val_bucket = n_tiles - 1
    bad = np.zeros(len(ra_deg), dtype=np.bool_)
    for s_dec in (-1.0, 0.0, 1.0):
        for s_ra in (-1.0, 0.0, 1.0):
            if s_dec == 0.0 and s_ra == 0.0:
                continue
            nb = _sky_tile_ids(
                ra_deg + s_ra * d_ra,
                np.clip(dec_deg + s_dec * d_deg, -90.0, 90.0),
                n_tiles,
            )
            bad |= (nb == val_bucket) != is_val
    return bad


def _assign_field_splits(
    ra_deg: Floats,
    dec_deg: Floats,
    *,
    manifest: SplitManifest,
    val_fraction: float,
) -> npt.NDArray[np.str_]:
    n = len(ra_deg)
    if n == 0:
        return np.empty(0, dtype="<U20")
    n_tiles = max(10, round(1.0 / max(val_fraction, 0.02)))
    tile_ids = _sky_tile_ids(ra_deg, dec_deg, n_tiles)
    splits = manifest.assign_splits(ra_deg, dec_deg, tile_ids, val_tiles={n_tiles - 1})
    # Geometrically exclude the train/val cell border so overlapping mosaics cannot
    # leak across a cell edge even when independently subsampled.
    geom_bad = _near_split_boundary(
        ra_deg,
        dec_deg,
        is_val=tile_ids == (n_tiles - 1),
        n_tiles=n_tiles,
        buf_arcsec=manifest.val_buffer_arcsec,
    )
    active = (splits == "train") | (splits == "val")
    splits[active & geom_bad] = "boundary_exclude"
    return splits


def _write_spilled_shards(
    field_name: str,
    store: _BandSpillStore,
    *,
    coords_splits: tuple[Floats, Floats, npt.NDArray[np.str_]],
    cfg: HarvestConfig,
) -> dict[str, list[str]]:
    if cfg.samples_per_shard < 1:
        msg = f"samples_per_shard must be at least 1, got {cfg.samples_per_shard}."
        raise ValueError(msg)
    ra_k, dec_k, sp_k = coords_splits
    sub = "blind" if (cfg.blind or cfg.blind_all) else None
    out_dirs = {sp: (cfg.out_dir / (sub or sp)).resolve() for sp in ("train", "val")}
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    pending: dict[str, list[tuple[str, bytes]]] = {"train": [], "val": []}
    uris: dict[str, list[str]] = {"train": [], "val": []}

    def _flush(sp: str) -> None:
        if not pending[sp]:
            return
        idx = len(uris[sp])
        dst = out_dirs[sp] / f"{field_name}_{sub or sp}_{idx:04d}.tar"
        uris[sp].append(_write_one_tar_shard(pending[sp], dst))
        pending[sp].clear()

    for obj_idx, b_list in store.iter_objects():
        if len({float(b["m_opt"][0]) for b in b_list}) < MIN_MULTIBAND_COUNT:
            continue
        sp = str(sp_k[obj_idx])
        sid = f"{field_name}_{obj_idx:06d}"
        pending[sp].append((
            sid,
            _serialize_sample_npz(
                sid, ra=float(ra_k[obj_idx]), dec=float(dec_k[obj_idx]), bands=b_list
            ),
        ))
        if len(pending[sp]) >= cfg.samples_per_shard:
            _flush(sp)
    _flush("train")
    _flush("val")
    return uris


def _select_allowed_coords(
    ra_deg: Floats,
    dec_deg: Floats,
    *,
    cfg: HarvestConfig,
    manifest: SplitManifest | None,
) -> tuple[Floats, Floats, npt.NDArray[np.str_]] | None:
    if cfg.blind_all:
        keep = np.flatnonzero(np.isfinite(ra_deg) & np.isfinite(dec_deg))
        splits = np.full(len(ra_deg), "train", dtype="<U20")
    else:
        split_m = _BLIND_GUARD if manifest is None else manifest
        splits = _assign_field_splits(
            ra_deg, dec_deg, manifest=split_m, val_fraction=cfg.val_fraction
        )
        if cfg.blind:
            # engine4_blind reads the train split, so held-out blind cones go there.
            splits = np.where(splits == "test_field", "train", "boundary_exclude")
        keep = np.flatnonzero((splits == "train") | (splits == "val"))
    if len(keep) == 0:
        return None
    if (
        (cfg.blind_all or cfg.blind)
        and cfg.max_sources_per_field > 0
        and len(keep) > cfg.max_sources_per_field
    ):
        rng = np.random.default_rng(cfg.seed)
        keep = np.sort(rng.choice(keep, size=cfg.max_sources_per_field, replace=False))
    return ra_deg[keep], dec_deg[keep], splits[keep]


_LOCAL_BAND_RE = re.compile(
    r"(?<![a-z0-9])(f\d{3,4}[wmn]2?)(?![a-z0-9])", re.IGNORECASE
)


def _match_weight_companion(sci: Path) -> Path | None:
    low = sci.name.lower()
    if low.endswith(("_i2d.fits", "_i2d.fits.gz")):
        return sci
    if not low.endswith(("_sci.fits", "_sci.fits.gz")):
        return None
    sci_ext = ".fits.gz" if low.endswith(".fits.gz") else ".fits"
    alt_ext = ".fits" if sci_ext == ".fits.gz" else ".fits.gz"
    for suffix in ("_wht", "_rms"):
        for ext in (sci_ext, alt_ext):
            cand = sci.with_name(
                re.sub(
                    r"_sci\.fits(?:\.gz)?$",
                    f"{suffix}{ext}",
                    sci.name,
                    flags=re.IGNORECASE,
                )
            )
            if cand.is_file():
                return cand
    return None


def discover_local_band_pairs(local_dir: Path) -> dict[str, tuple[Path, Path]]:
    """Discover local science/weight FITS pairs (DJA, MINERVA, CANUCS, COSMOS-Web)."""
    pairs: dict[str, tuple[Path, Path]] = {}
    for sci in sorted(local_dir.iterdir()):
        if not sci.is_file():
            continue
        low = sci.name.lower()
        if any(tok in low for tok in _LOCAL_EXCLUDED_TOKENS):
            continue
        wht = _match_weight_companion(sci)
        if wht is None:
            continue
        all_hits = [m.group(1).lower() for m in _LOCAL_BAND_RE.finditer(sci.name)]
        if all_hits and all_hits[-1] in BAND_REGISTRY:
            band = all_hits[-1]
            if band in pairs:
                msg = (
                    f"Duplicate {band!r} science mosaic in {local_dir}: "
                    f"{pairs[band][0].name} and {sci.name}."
                )
                raise ValueError(msg)
            pairs[band] = (sci, wht)
    return pairs


def _detect_coords_from_loaded_mosaic(
    mos: LoadedMosaic, *, max_sources: int, seed: int = 42
) -> tuple[Floats, Floats]:
    snr = _snr_map(mos)
    peaks = (snr >= 5.0) & (snr == maximum_filter(snr, size=11))  # noqa: PLR2004 5-sigma peak floor.
    ys, xs = np.nonzero(peaks[32:-32, 32:-32])
    ys, xs = ys + 32, xs + 32
    ra, dec = mos.wcs.all_pix2world(xs.astype(float), ys.astype(float), 0)
    return _subsample_coords(
        np.asarray(ra, dtype=np.float64),
        np.asarray(dec, dtype=np.float64),
        max_sources=max_sources,
        seed=seed,
    )


def _peak_connected_size(snr: npt.NDArray[np.float32], y: int, x: int) -> int:
    sub = snr[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] >= 3.0  # noqa: PLR2004 3-sigma pixel floor.
    lbl_arr = ndi_label(sub)[0]
    cy, cx = min(3, y), min(3, x)
    cid = int(lbl_arr[cy, cx])
    return int(np.sum(lbl_arr == cid)) if cid > 0 else 0


def _snr_map(mos: LoadedMosaic) -> npt.NDArray[np.float32]:
    ok = np.isfinite(mos.flux) & np.isfinite(mos.wht) & (mos.wht > 0.0)
    safe_f = np.where(ok, mos.flux, np.float32(0.0))
    safe_w = np.where(ok, np.maximum(mos.wht, np.float32(0.0)), np.float32(0.0))
    return (safe_f * np.sqrt(safe_w)).astype(np.float32)


def _mark_secondary_band_hits(
    keep: npt.NDArray[np.bool_],
    coords: tuple[Floats, Floats],
    mos_o: LoadedMosaic,
) -> None:
    ra, dec = coords
    snr_o = _snr_map(mos_o)
    h_o, w_o = snr_o.shape
    todo = np.flatnonzero(~keep)
    xs_o, ys_o = safe_world2pix(mos_o.wcs, ra[todo], dec[todo])
    for loc, cx, cy in zip(todo.tolist(), xs_o, ys_o, strict=True):
        cx_f, cy_f = float(cx), float(cy)
        if not (math.isfinite(cx_f) and math.isfinite(cy_f)):
            continue
        ix, iy = round(cx_f), round(cy_f)
        if (
            1 <= ix < w_o - 1
            and 1 <= iy < h_o - 1
            and float(np.max(snr_o[iy - 1 : iy + 2, ix - 1 : ix + 2])) >= 3.5  # noqa: PLR2004 3.5-sigma confirm.
        ):
            keep[loc] = True


def _filter_multiband_peaks(
    ra: Floats,
    dec: Floats,
    *,
    det_mos: LoadedMosaic,
    det_band: str,
    band_files: dict[str, tuple[Path, Path]],
) -> tuple[Floats, Floats]:
    """Require >=3.5-sigma confirmation in another band or >=7-sigma 4-px extent."""
    if len(ra) == 0 or len(band_files) < MIN_MULTIBAND_COUNT:
        return ra, dec
    snr_d = _snr_map(det_mos)
    xs_d, ys_d = safe_world2pix(det_mos.wcs, ra, dec)
    h_d, w_d = snr_d.shape
    keep = np.array(
        [
            math.isfinite(cx_f := float(cx))
            and math.isfinite(cy_f := float(cy))
            and 0 <= (ix := round(cx_f)) < w_d
            and 0 <= (iy := round(cy_f)) < h_d
            and snr_d[iy, ix] >= 7.0  # noqa: PLR2004 Single-band floor.
            and _peak_connected_size(snr_d, iy, ix) >= 4  # noqa: PLR2004 4 connected pixels.
            for cx, cy in zip(xs_d, ys_d, strict=True)
        ],
        dtype=np.bool_,
    )
    det_lam = BAND_REGISTRY[det_band].lam_um if det_band in BAND_REGISTRY else 4.4
    # Check secondary bands nearest in wavelength (reddest-first) to confirm quickly.
    sec_bands = sorted(
        (b for b in band_files if b != det_band and b in BAND_REGISTRY),
        key=lambda b: (
            abs(BAND_REGISTRY[b].lam_um - det_lam),
            -BAND_REGISTRY[b].lam_um,
        ),
    )
    for band in sec_bands:
        if bool(np.all(keep)):
            break
        sci_p, wht_p = band_files[band]
        _mark_secondary_band_hits(keep, (ra, dec), load_fits_pair(sci_p, wht_p))
    return ra[keep], dec[keep]


def _subsample_coords(
    ra: Floats, dec: Floats, *, max_sources: int, seed: int
) -> tuple[Floats, Floats]:
    if max_sources > 0 and len(ra) > max_sources:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(len(ra), size=max_sources, replace=False))
        return ra[pick], dec[pick]
    return ra, dec


def _load_local_coords(
    coords_path: Path | None,
    band_files: dict[str, tuple[Path, Path]],
    *,
    max_sources: int,
    seed: int,
) -> tuple[Floats, Floats]:
    if coords_path is not None:
        if coords_path.name.lower().endswith((".fits", ".fits.gz", ".fit", ".fit.gz")):
            return _read_phot_catalog(coords_path, max_sources=max_sources, seed=seed)
        import pandas as pd  # noqa: PLC0415 Local import keeps CLI startup light.

        df = pd.read_csv(coords_path)
        cols = {c.lower(): c for c in df.columns}
        return _extract_catalog_coords(
            cols,
            lambda name: df[name].to_numpy(),
            source_path=coords_path,
            max_sources=max_sources,
            seed=seed,
        )
    det_band = _pick_detect_band(band_files)
    det_mos = load_fits_pair(*band_files[det_band])
    ra, dec = _detect_coords_from_loaded_mosaic(det_mos, max_sources=0, seed=seed)
    ra, dec = _filter_multiband_peaks(
        ra, dec, det_mos=det_mos, det_band=det_band, band_files=band_files
    )
    return _subsample_coords(ra, dec, max_sources=max_sources, seed=seed)


def _cut_checked_band(
    field_name: str,
    band: str,
    pair: tuple[Path, Path],
    *,
    coords: tuple[Floats, Floats],
    store: _BandSpillStore,
) -> None:
    mos = load_fits_pair(*pair)
    ok_q, q_metrics = check_mosaic_band_quality(mos, coords=coords)
    if not ok_q:
        sys.stderr.write(
            f"[tierb.harvest] skipping low-quality band {band} "
            f"in {field_name}: {q_metrics}\n"
        )
        return
    _cut_band_objects(band, mos, coords=coords, store=store)


def _harvest_with_spill(  # noqa: PLR0913 Explicit spill harness arguments.
    field_name: str,
    coords: tuple[Floats, Floats],
    *,
    prefix: str,
    cfg: HarvestConfig,
    manifest: SplitManifest | None,
    populate: Callable[[Path, tuple[Floats, Floats], _BandSpillStore], None],
) -> dict[str, list[str]]:
    selected = _select_allowed_coords(coords[0], coords[1], cfg=cfg, manifest=manifest)
    if selected is None:
        return {"train": [], "val": []}
    ra_k, dec_k, _ = selected
    with (
        tempfile.TemporaryDirectory(
            prefix=f"{prefix}_{field_name}_", ignore_cleanup_errors=True
        ) as tmp_s,
        _BandSpillStore(Path(tmp_s), n_objects=len(ra_k)) as store,
    ):
        populate(Path(tmp_s), (ra_k, dec_k), store)
        return _write_spilled_shards(field_name, store, coords_splits=selected, cfg=cfg)


def harvest_local_mosaics_to_shards(
    field_name: str,
    band_files: dict[str, tuple[Path, Path]],
    coords: tuple[Floats, Floats],
    *,
    cfg: HarvestConfig,
    manifest: SplitManifest | None = None,
) -> dict[str, list[str]]:
    """Cut calibrated, blind-locked FP24+BF16 `.tar` shards from local FITS mosaics."""

    def _populate(
        _tmp: Path, xy: tuple[Floats, Floats], store: _BandSpillStore
    ) -> None:
        for band, pair in sorted(band_files.items()):
            if band in BAND_REGISTRY:
                _cut_checked_band(field_name, band, pair, coords=xy, store=store)

    return _harvest_with_spill(
        field_name,
        coords,
        prefix="spill",
        cfg=cfg,
        manifest=manifest,
        populate=_populate,
    )


@contextmanager
def _download_band_pair(
    sci_url: str, wht_url: str, tmp: Path, *, prefix: str
) -> Generator[tuple[Path, Path]]:
    sci_path = urllib.parse.urlsplit(sci_url).path.lower()
    sci_ext = ".fits.gz" if sci_path.endswith(".gz") else ".fits"
    if sci_url == wht_url:
        sci_p = tmp / f"{prefix}_i2d{sci_ext}"
        try:
            download_file(sci_url, sci_p)
            yield sci_p, sci_p
        finally:
            sci_p.unlink(missing_ok=True)
        return
    wht_path = urllib.parse.urlsplit(wht_url).path.lower()
    wht_ext = ".fits.gz" if wht_path.endswith(".gz") else ".fits"
    wht_kind = "rms" if ("_rms.fits" in wht_path or "_err.fits" in wht_path) else "wht"
    sci_p = tmp / f"{prefix}_sci{sci_ext}"
    wht_p = tmp / f"{prefix}_{wht_kind}{wht_ext}"
    try:
        download_file(sci_url, sci_p)
        download_file(wht_url, wht_p)
        yield sci_p, wht_p
    finally:
        sci_p.unlink(missing_ok=True)
        wht_p.unlink(missing_ok=True)


def harvest_streaming_band_urls(
    field_name: str,
    band_urls: Mapping[str, tuple[str, str]],
    coords: tuple[Floats, Floats],
    *,
    cfg: HarvestConfig,
    manifest: SplitManifest | None = None,
) -> dict[str, list[str]]:
    """Download, cut, and immediately unlink one remote mosaic band at a time."""

    def _populate(tmp: Path, xy: tuple[Floats, Floats], store: _BandSpillStore) -> None:
        for band, (sci_url, wht_url) in sorted(band_urls.items()):
            if band not in BAND_REGISTRY:
                continue
            with _download_band_pair(sci_url, wht_url, tmp, prefix=band) as (
                sci_p,
                wht_p,
            ):
                _cut_checked_band(
                    field_name, band, (sci_p, wht_p), coords=xy, store=store
                )

    return _harvest_with_spill(
        field_name,
        coords,
        prefix="stream",
        cfg=cfg,
        manifest=manifest,
        populate=_populate,
    )


def _pick_detect_band(bands: Mapping[str, Any]) -> str:
    for pref in ("f444w", "f356w", "f277w", "f200w", "f150w"):
        if pref in bands:
            return pref
    return max(bands)


def _detect_coords_from_mosaic(
    pair: DjaBandPair,
    tmp: Path,
    *,
    max_sources: int,
    seed: int = 42,
) -> tuple[Floats, Floats]:
    with _download_band_pair(pair.sci_url, pair.wht_url, tmp, prefix="det") as (
        sci_p,
        wht_p,
    ):
        return _detect_coords_from_loaded_mosaic(
            load_fits_pair(sci_p, wht_p), max_sources=max_sources, seed=seed
        )


def harvest_dja_field(
    assets: DjaFieldAssets,
    *,
    cfg: HarvestConfig,
    manifest: SplitManifest | None = None,
) -> dict[str, list[str]]:
    """Download one public DJA v7 field band by band to scratch and write shards."""
    if not assets.bands:
        return {"train": [], "val": []}
    with tempfile.TemporaryDirectory(
        prefix=f"dja_{assets.field}_", ignore_cleanup_errors=True
    ) as tmp_s:
        tmp = Path(tmp_s)
        if assets.phot_url is not None:
            phot_p = tmp / "phot.fits"
            download_file(assets.phot_url, phot_p)
            ra, dec = _read_phot_catalog(
                phot_p,
                max_sources=0 if cfg.blind else cfg.max_sources_per_field,
                seed=cfg.seed,
            )
            phot_p.unlink(missing_ok=True)
        else:
            det_band = _pick_detect_band(assets.bands)
            ra, dec = _detect_coords_from_mosaic(
                assets.bands[det_band],
                tmp,
                max_sources=0 if cfg.blind else cfg.max_sources_per_field,
                seed=cfg.seed,
            )
    band_urls = {b: (p.sci_url, p.wht_url) for b, p in assets.bands.items()}
    return harvest_streaming_band_urls(
        assets.field, band_urls, (ra, dec), cfg=cfg, manifest=manifest
    )


def _unpack_blob_pairs(
    blob: npt.NDArray[np.uint8], lens: list[int], m_opt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    flux_list, wht_list = [], []
    view = memoryview(blob)
    off = 0
    for b_i, ln in enumerate(lens):
        f_i, w_i = unpack_sanitized_pair(view[off : off + ln])
        off += ln
        flux_list.append(f_i)
        wht_list.append(w_i)
        seen = w_i[w_i > 0.0]
        if seen.size:
            # The stored depth sits at its -6 clip in MJy/sr, so weights replace it.
            m_opt[b_i, 4] = log_depth(
                MJY_SR_TO_NJY_PIX / math.sqrt(float(np.median(seen)))
            )
    return torch.from_numpy(np.stack(flux_list)), torch.from_numpy(np.stack(wht_list))


def _unpack_sample_full(
    raw_bytes: bytes,
    *,
    d4_k: int,
    check_blind: bool = False,
    source_label: str = "",
) -> tuple[str, float, float, dict[str, torch.Tensor]]:
    """Unpack metadata and tensors in one archive read, optionally checking blind."""
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as npz:
        ra = float(npz["ra_deg"])
        dec = float(npz["dec_deg"])
        sid = str(npz["sample_id"]) if "sample_id" in npz else ""
        if check_blind:
            ra_a = np.array([ra], dtype=np.float64)
            dec_a = np.array([dec], dtype=np.float64)
            if bool(_BLIND_GUARD.is_blind_locked(ra_a, dec_a)[0]):
                msg = (
                    f"{source_label} lies in a blind cone (including v7 "
                    "MINERVA-UDS/MACS 1423 lockouts). Re-harvest a clean manifest."
                )
                raise RuntimeError(msg)
        blob = np.asarray(npz["packed_blob"], dtype=np.uint8)
        lens = np.asarray(npz["packed_lens"], dtype=np.int64).tolist()
        m_opt = torch.from_numpy(np.asarray(npz["m_opt"], dtype=np.float32))
        out: dict[str, torch.Tensor] = {
            "m_opt": m_opt,
            "stream_id": torch.from_numpy(np.asarray(npz["stream_id"], dtype=np.int64)),
            "band_slot": torch.from_numpy(np.asarray(npz["band_slot"], dtype=np.int64)),
        }
        if "src_pix_arcsec" in npz:
            out["src_pix_arcsec"] = torch.from_numpy(
                np.asarray(npz["src_pix_arcsec"], dtype=np.float32)
            )
    flux_t, wht_t = _unpack_blob_pairs(blob, lens, m_opt)
    if d4_k != 0:
        flux_t = apply_d4_transform(flux_t, d4_k)
        wht_t = apply_d4_transform(wht_t, d4_k)
    out["flux"] = flux_t * MJY_SR_TO_NJY_PIX
    out["wht"] = wht_t / MJY_SR_TO_NJY_PIX**2
    return sid, ra, dec, out


def unpack_sample_with_meta(
    raw_bytes: bytes, *, d4_k: int = 0
) -> tuple[str, float, float, dict[str, torch.Tensor]]:
    """Unpack `(sample_id, ra_deg, dec_deg, sample)` in one `.npz` read."""
    return _unpack_sample_full(raw_bytes, d4_k=d4_k, check_blind=False)


def unpack_sample_dict(raw_bytes: bytes, *, d4_k: int) -> dict[str, torch.Tensor]:
    """Unpack one `.npz` sample from MJy/sr to nJy per pixel with a D4 transform."""
    return _unpack_sample_full(raw_bytes, d4_k=d4_k, check_blind=False)[3]


def collate_packed(samples: list[dict[str, torch.Tensor]]) -> PackedBandInputs:
    """Collate unpacked multi-band sample dictionaries into ragged PackedBandInputs."""
    bsz = len(samples)
    batch_idx = torch.cat([
        torch.full((len(s["stream_id"]),), i, dtype=torch.long)
        for i, s in enumerate(samples)
    ])
    return PackedBandInputs(
        flux_ref=torch.cat([s["flux"] for s in samples], dim=0),
        wht_cal=torch.cat([s["wht"] for s in samples], dim=0),
        m_opt=torch.cat([s["m_opt"] for s in samples], dim=0),
        batch_idx=batch_idx,
        stream_id=torch.cat([s["stream_id"] for s in samples], dim=0),
        band_slot=torch.cat([s["band_slot"] for s in samples], dim=0),
        batch_size=bsz,
    )


def iter_tar_npz(
    tar_path: Path,
    *,
    rng: np.random.Generator | None = None,
    keep: Callable[[str], bool] | None = None,
) -> Iterator[tuple[str, bytes]]:
    """Yield `(member_name, raw_bytes)` for each `.npz` entry in `tar_path`."""
    with tarfile.open(tar_path, "r") as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(".npz")]
        if keep is not None:
            members = [m for m in members if keep(m.name)]
        if rng is not None:
            rng.shuffle(members)
        for member in members:
            extracted = tf.extractfile(member)
            if extracted is not None:
                yield member.name, extracted.read()


def _iter_tar_samples(
    tar_path: Path,
    rng: np.random.Generator,
    *,
    shuffle: bool = True,
    pool: ThreadPoolExecutor | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    try:
        items = iter_tar_npz(tar_path, rng=rng if shuffle else None)
        if pool is None:
            for name, raw in items:
                yield _unpack_sample_full(
                    raw,
                    d4_k=int(rng.integers(0, 8)),
                    check_blind=True,
                    source_label=f"{name} in {tar_path.name}",
                )[3]
            return
        chunk_size = 32

        def _unpack(entry: tuple[str, bytes, int]) -> dict[str, torch.Tensor]:
            return _unpack_sample_full(
                entry[1],
                d4_k=entry[2],
                check_blind=True,
                source_label=f"{entry[0]} in {tar_path.name}",
            )[3]

        while True:
            chunk = [
                (name, raw, int(rng.integers(0, 8)))
                for name, raw in itertools.islice(items, chunk_size)
            ]
            if not chunk:
                break
            yield from pool.map(_unpack, chunk)
    except (
        tarfile.TarError,
        EOFError,
        OSError,
        zipfile.BadZipFile,
        zlib.error,
        ValueError,
    ) as exc:
        sys.stderr.write(
            f"[tierb.harvest] skipping corrupt shard {tar_path.name}: {exc}\n"
        )
        sys.stderr.flush()
        return


def _pop_random_batch(
    buf: list[dict[str, torch.Tensor]], batch_size: int, rng: np.random.Generator
) -> PackedBandInputs:
    pick = sorted(
        rng.choice(len(buf), size=batch_size, replace=False).tolist(), reverse=True
    )
    batch = [buf.pop(i) for i in pick]
    return collate_packed(batch[::-1])


def _iter_lane_samples(  # noqa: PLR0913 Internal lane streamer forwards stop Event.
    shard_pairs: list[tuple[str, str]],
    *,
    fifo_dir: Path,
    rng: np.random.Generator,
    shuffle: bool,
    pool: ThreadPoolExecutor | None = None,
    stop: threading.Event | None = None,
) -> Generator[dict[str, torch.Tensor], None, None]:
    # The streamer deletes a shard once the next one is requested, so each lane needs
    # its own streamer to keep several shards open together.
    with closing(
        stream_shards_fifo(shard_pairs, fifo_dir=fifo_dir, max_slots=1, stop=stop)
    ) as stream:
        for tar_path in stream:
            if stop is not None and stop.is_set():
                return
            yield from _iter_tar_samples(tar_path, rng, shuffle=shuffle, pool=pool)


def _iter_epoch_samples(  # noqa: PLR0913 Internal epoch streamer forwards stop Event.
    shard_pairs: list[tuple[str, str]],
    *,
    fifo_dir: Path,
    rng: np.random.Generator,
    shuffle: bool,
    pool: ThreadPoolExecutor | None = None,
    stop: threading.Event | None = None,
) -> Generator[dict[str, torch.Tensor], None, None]:
    n_lanes = min(MAX_SHARD_LANES, len(shard_pairs)) if shuffle else 1
    lanes = [
        _iter_lane_samples(
            shard_pairs[k::n_lanes],
            fifo_dir=fifo_dir,
            rng=rng,
            shuffle=shuffle,
            pool=pool,
            stop=stop,
        )
        for k in range(n_lanes)
    ]
    try:
        while lanes:
            if stop is not None and stop.is_set():
                return
            for lane in tuple(lanes):
                sample = next(lane, None)
                if sample is None:
                    lanes.remove(lane)
                else:
                    yield sample
    finally:
        for lane in lanes:
            lane.close()


def _pin_packed_batch(batch: PackedBandInputs) -> PackedBandInputs:
    return batch.map_tensors(lambda t: t.pin_memory())


def _iter_batches_sync(  # noqa: PLR0913 Internal sync generator mirrors public options.
    urls: list[str],
    manifest_path: Path,
    *,
    fifo_dir: Path,
    batch_size: int,
    split: str,
    seed: int,
    shuffle: bool,
    pool: ThreadPoolExecutor | None = None,
    stop: threading.Event | None = None,
) -> Generator[PackedBandInputs, None, None]:
    rng = np.random.default_rng(seed)
    target_buf = max(batch_size * 4, SHUFFLE_BUFFER_SAMPLES) if shuffle else batch_size
    buf: list[dict[str, torch.Tensor]] = []
    for epoch in itertools.count():
        if stop is not None and stop.is_set():
            return
        order = rng.permutation(len(urls)) if shuffle else np.arange(len(urls))
        shard_pairs = [(f"e{epoch}_{i:04d}.tar", urls[i]) for i in order.tolist()]
        n_seen = 0
        with closing(
            _iter_epoch_samples(
                shard_pairs,
                fifo_dir=fifo_dir,
                rng=rng,
                shuffle=shuffle,
                pool=pool,
                stop=stop,
            )
        ) as ep_iter:
            for sample in ep_iter:
                n_seen += 1
                buf.append(sample)
                if len(buf) >= target_buf:
                    yield _pop_random_batch(buf, batch_size, rng)
        if stop is not None and stop.is_set():
            return
        if n_seen == 0:
            msg = f"No readable samples in {len(urls)} {split} shards: {manifest_path}"
            raise RuntimeError(msg)
        while len(buf) >= batch_size:
            yield _pop_random_batch(buf, batch_size, rng)


def _produce_prefetched(
    gen_factory: Callable[
        [ThreadPoolExecutor, threading.Event], Generator[PackedBandInputs, None, None]
    ],
    out_q: queue.Queue[PackedBandInputs | BaseException | None],
    stop: threading.Event,
    *,
    num_workers: int,
    pin_memory: bool,
) -> None:
    try:
        with (
            ThreadPoolExecutor(max_workers=num_workers) as pool,
            closing(gen_factory(pool, stop)) as gen,
        ):
            for batch in gen:
                ready = _pin_packed_batch(batch) if pin_memory else batch
                if not put_stop_aware(out_q, stop, ready):
                    return
        put_stop_aware(out_q, stop, None)
    except BaseException as exc:  # noqa: BLE001 Propagate producer errors to consumer.
        put_stop_aware(out_q, stop, exc)


def _iter_prefetched_batches(
    gen_factory: Callable[
        [ThreadPoolExecutor, threading.Event], Generator[PackedBandInputs, None, None]
    ],
    *,
    num_workers: int,
    pin_memory: bool,
) -> Generator[PackedBandInputs, None, None]:
    out_q: queue.Queue[PackedBandInputs | BaseException | None] = queue.Queue(
        maxsize=max(4, num_workers * 2)
    )
    stop = threading.Event()
    worker = threading.Thread(
        target=_produce_prefetched,
        args=(gen_factory, out_q, stop),
        kwargs={"num_workers": num_workers, "pin_memory": pin_memory},
        daemon=True,
    )
    worker.start()
    try:
        while (res := get_stop_aware(out_q, stop, worker))[0] and (res[1] is not None):
            item = res[1]
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        drain_queue(out_q)
        worker.join(timeout=5.0)
        drain_queue(out_q)
        if worker.is_alive():
            sys.stderr.write(
                "[tierb.harvest] WARNING: prefetch worker did not exit within 5s.\n"
            )
            sys.stderr.flush()


def iter_packed_shard_batches(  # noqa: PLR0913 Streaming options are keyword-only.
    manifest_path: Path,
    *,
    fifo_dir: Path,
    batch_size: int = 8,
    split: str = "train",
    seed: int = 42,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Generator[PackedBandInputs, None, None]:
    """Stream `.tar` shards endlessly, mixing up to 4 at once when `shuffle` is set.

    The buffer empties at the end of each epoch, so a small split starts without
    filling all 2,048 places. D4 augmentation stays random when `shuffle` is off.
    Setting `num_workers > 0` runs a background GIL-releasing prefetcher that
    optionally pins tensors for non-blocking GPU transfers.

    Yields:
        Packed batches of `batch_size` samples.

    Raises:
        RuntimeError: If a full pass over the split yields no readable sample, or if
            any training sample falls inside a blind holdout cone.
    """
    manifest = json.loads(manifest_path.read_bytes())
    urls: list[str] = list(manifest.get(split, []))
    if manifest.get("blind") or any("_blind_" in url_basename(u).lower() for u in urls):
        msg = f"Refusing to stream blind manifest {manifest_path} for training."
        raise RuntimeError(msg)
    if not urls:
        msg = f"No {split!r} shards found in manifest {manifest_path}."
        raise RuntimeError(msg)
    if num_workers <= 0:
        for batch in _iter_batches_sync(
            urls,
            manifest_path,
            fifo_dir=fifo_dir,
            batch_size=batch_size,
            split=split,
            seed=seed,
            shuffle=shuffle,
        ):
            yield _pin_packed_batch(batch) if pin_memory else batch
        return
    yield from _iter_prefetched_batches(
        lambda pool, stop: _iter_batches_sync(
            urls,
            manifest_path,
            fifo_dir=fifo_dir,
            batch_size=batch_size,
            split=split,
            seed=seed,
            shuffle=shuffle,
            pool=pool,
            stop=stop,
        ),
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def _local_shard_digests(shard_map: dict[str, list[str]]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for urls in shard_map.values():
        for url in urls:
            path = local_file_url_path(url)
            if path is not None and path.is_file():
                digests[path.name] = file_sha256(path)[:16]
    return digests


def write_shard_manifest(
    out_dir: Path,
    shard_map: dict[str, list[str]],
    *,
    filename: str = "shard_manifest.json",
    blind: bool = False,
    digests: dict[str, str] | None = None,
) -> Path:
    """Write a shard manifest atomically to index train/val `.tar` shard URIs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = dict(shard_map)
    if blind:
        payload["blind"] = True
    kept_names = {url_basename(u) for urls in shard_map.values() for u in urls}
    kept_digests = (
        _local_shard_digests(shard_map)
        if digests is None
        else {k: v for k, v in digests.items() if k in kept_names}
    )
    if kept_digests:
        payload["shard_sha256"] = kept_digests
    dst = out_dir / filename
    with written(dst) as tmp:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dst


def _load_existing_manifest(dst: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    if not dst.is_file():
        return {"train": [], "val": []}, {}
    raw = json.loads(dst.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"Existing manifest {dst} must be a JSON object."
        raise TypeError(msg)
    return (
        {"train": list(raw.get("train", [])), "val": list(raw.get("val", []))},
        dict(raw.get("shard_sha256", {})),
    )


def _merge_field_shards(
    base: dict[str, list[str]],
    *,
    field_name: str,
    new_shards: dict[str, list[str]],
    is_blind: bool,
) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {"train": [], "val": []}
    for sp in ("train", "val"):
        tag = "blind" if is_blind else sp
        pat = re.compile(rf"^{re.escape(field_name)}_{tag}_\d+\.tar$", re.IGNORECASE)
        kept = [url for url in base.get(sp, []) if not pat.match(url_basename(url))]
        merged[sp] = [*kept, *new_shards[sp]]
    return merged


def _parse_harvest_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m jwst_peculiar.tierb.harvest")
    p.add_argument("--out-dir", type=Path, default=Path("/content/tierb_shards"))
    p.add_argument("--fields", type=str, default="auto")
    p.add_argument("--max-fields", type=int, default=4)
    p.add_argument(
        "--max-sources-per-field",
        type=int,
        default=None,
        help="0 keeps all sources (default 0 with --blind/--blind-all, else 2000)",
    )
    p.add_argument("--samples-per-shard", type=int, default=DEFAULT_SAMPLES_PER_SHARD)
    p.add_argument("--blind", action="store_true", help="cut only held-out blind cones")
    p.add_argument(
        "--blind-all",
        action="store_true",
        help="cut all sources from --local-dir into blind shards without val split",
    )
    p.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="harvest local *_sci.fits* / *_wht.fits* mosaics (e.g. MINERVA)",
    )
    p.add_argument(
        "--local-field", type=str, default="", help="field name for --local-dir"
    )
    p.add_argument(
        "--coords",
        type=Path,
        default=None,
        help="optional RA/Dec CSV or FITS table for --local-dir",
    )
    p.add_argument("--list-fields", action="store_true")
    args = p.parse_args(argv)
    if args.max_sources_per_field is None:
        args.max_sources_per_field = 0 if (args.blind or args.blind_all) else 2000
    if args.samples_per_shard < 1:
        p.error("--samples-per-shard must be at least 1")
    if args.blind_all and args.local_dir is None:
        p.error("--blind-all requires --local-dir")
    if args.blind and args.local_dir is None and args.fields == "auto":
        p.error("--blind requires explicit --fields overlapping a blind holdout cone")
    return args


def _count_shard_objects(urls: list[str]) -> int | None:
    total = 0
    try:
        for url in urls:
            path = local_file_url_path(url)
            if path is None:
                return None
            with tarfile.open(path, "r") as tf:
                total += sum(1 for m in tf.getmembers() if m.name.endswith(".npz"))
    except (OSError, tarfile.TarError) as exc:
        sys.stderr.write(f"[harvest] Could not count shard objects: {exc}\n")
        return None
    return total


def _commit_field_manifest(  # noqa: PLR0913 Explicit manifest commit arguments.
    out_dir: Path,
    *,
    existing_shards: dict[str, list[str]],
    existing_digests: dict[str, str],
    field_name: str,
    new_shards: dict[str, list[str]],
    filename: str,
    is_blind: bool,
) -> tuple[dict[str, list[str]], Path]:
    if new_shards["train"] or new_shards["val"]:
        existing_digests.update(_local_shard_digests(new_shards))
        merged = _merge_field_shards(
            existing_shards,
            field_name=field_name,
            new_shards=new_shards,
            is_blind=is_blind,
        )
    else:
        merged = existing_shards
    manifest_p = write_shard_manifest(
        out_dir, merged, filename=filename, blind=is_blind, digests=existing_digests
    )
    return merged, manifest_p


def _run_local_harvest(args: argparse.Namespace) -> int:
    local_dir = args.local_dir.resolve()
    band_files = discover_local_band_pairs(local_dir)
    if len(band_files) < MIN_MULTIBAND_COUNT:
        msg = (
            f"Found fewer than {MIN_MULTIBAND_COUNT} science/weight FITS "
            f"pairs in {local_dir}."
        )
        raise SystemExit(msg)
    out_dir = args.out_dir.resolve()
    filename = (
        "blind_manifest.json"
        if (args.blind or args.blind_all)
        else "shard_manifest.json"
    )
    existing_shards, existing_digests = _load_existing_manifest(out_dir / filename)
    cfg = HarvestConfig(
        out_dir=out_dir,
        max_sources_per_field=args.max_sources_per_field,
        samples_per_shard=args.samples_per_shard,
        blind=args.blind,
        blind_all=args.blind_all,
    )
    field_name = args.local_field.strip() or local_dir.name
    all_shards = harvest_local_mosaics_to_shards(
        field_name,
        band_files,
        _load_local_coords(
            args.coords,
            band_files,
            max_sources=0 if args.blind else args.max_sources_per_field,
            seed=cfg.seed,
        ),
        cfg=cfg,
    )
    if (args.blind or args.blind_all) and not all_shards["train"]:
        msg = f"No blind shards produced from {local_dir}."
        raise SystemExit(msg)
    merged, manifest_p = _commit_field_manifest(
        out_dir,
        existing_shards=existing_shards,
        existing_digests=existing_digests,
        field_name=field_name,
        new_shards=all_shards,
        filename=filename,
        is_blind=bool(args.blind or args.blind_all),
    )
    _print_manifest_summary(
        manifest_p, fields=[field_name], shards=merged, bands=sorted(band_files)
    )
    return 0


def _print_manifest_summary(
    manifest_p: Path,
    *,
    fields: list[str],
    shards: dict[str, list[str]],
    bands: list[str] | None = None,
) -> None:
    payload: dict[str, Any] = {"manifest": str(manifest_p), "fields": fields}
    if bands is not None:
        payload["bands"] = bands
    payload.update({
        "train_shards": len(shards["train"]),
        "val_shards": len(shards["val"]),
        "train_objects": _count_shard_objects(shards["train"]),
        "val_objects": _count_shard_objects(shards["val"]),
    })
    print(json.dumps(payload))


def _select_dja_fields(
    index: dict[str, DjaFieldAssets], args: argparse.Namespace
) -> list[str]:
    if args.fields == "auto":
        return [f for f, a in sorted(index.items()) if a.phot_url is not None][
            : args.max_fields
        ]
    requested = [f.strip() for f in args.fields.split(",") if f.strip()]
    unknown = [f for f in requested if f not in index]
    if unknown:
        msg = f"Unknown DJA field(s): {', '.join(unknown)}"
        raise SystemExit(msg)
    return requested


def main(argv: list[str] | None = None) -> int:
    """Run the CLI to harvest DJA v7 or local mosaics into Tier B `.tar` shards."""
    args = _parse_harvest_args(argv)
    if args.local_dir is not None:
        return _run_local_harvest(args)
    index = fetch_dja_v7_index()
    if args.list_fields:
        print(json.dumps({"total_fields": len(index), "fields": sorted(index)}))
        return 0
    chosen = _select_dja_fields(index, args)
    out_dir = args.out_dir.resolve()
    filename = "blind_manifest.json" if args.blind else "shard_manifest.json"
    all_shards, existing_digests = _load_existing_manifest(out_dir / filename)
    cfg = HarvestConfig(
        out_dir=out_dir,
        max_sources_per_field=args.max_sources_per_field,
        samples_per_shard=args.samples_per_shard,
        blind=args.blind,
    )
    produced_blind = False
    manifest_p: Path | None = None
    for field in chosen:
        got = harvest_dja_field(index[field], cfg=cfg)
        if got["train"]:
            produced_blind = True
        if got["train"] or got["val"]:
            all_shards, manifest_p = _commit_field_manifest(
                out_dir,
                existing_shards=all_shards,
                existing_digests=existing_digests,
                field_name=field,
                new_shards=got,
                filename=filename,
                is_blind=args.blind,
            )
    if args.blind and not produced_blind:
        msg = "No blind-cone shards produced for the requested fields."
        raise SystemExit(msg)
    if manifest_p is None:
        manifest_p = write_shard_manifest(
            out_dir,
            all_shards,
            filename=filename,
            blind=args.blind,
            digests=existing_digests,
        )
    _print_manifest_summary(manifest_p, fields=chosen, shards=all_shards)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
