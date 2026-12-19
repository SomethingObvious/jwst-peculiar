"""Provide cloud-ready public DJA v7 JWST mosaic harvesting and shard streaming."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import tarfile
import tempfile
from typing import TYPE_CHECKING, Any
import urllib.request
import zipfile
import zlib

from astropy.io import fits
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
import torch

from jwst_peculiar.config import arcsec_per_pixel, sky_wcs, to_mjy_sr
from jwst_peculiar.tierb.backbone import (
    NUM_BAND_TOKENS,
    PackedBandInputs,
    apply_d4_transform,
)
from jwst_peculiar.tierb.cloud import stream_shards_fifo
from jwst_peculiar.tierb.harmonize import (
    BAND_REGISTRY,
    BLIND_LOCKOUT_ARCSEC,
    ResampleSpec,
    SplitManifest,
    band_optical_meta,
    calibrate_sky_noise,
    canonical_surface_brightness,
    constrained_dedup,
    pack_sanitized_pair,
    resample_affine_area,
    sky_xyz,
    unpack_sanitized_pair,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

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
# Blind holdout sky cones (ra_deg, dec_deg, radius_arcsec) are never written to
# train shards.
DEFAULT_BLIND_HOLDOUTS: tuple[tuple[float, float, float], ...] = (
    (150.12, 2.25, 1200.0),  # PRIMER-COSMOS is a blind holdout core.
    (3.59, -30.39, 600.0),  # Abell 2744 is a blind holdout core.
    (24.35, -8.45, 360.0),  # WHL0137 / Sunrise is a blind holdout core.
    (110.83, -73.45, 360.0),  # SMACS 0723 is a blind holdout core.
)
_HREF_RE = re.compile(
    r'href=["\'](https://s3\.amazonaws\.com/grizli-v2/JwstMosaics/v7/[^"\']+)["\']'
)
_MOSAIC_RE = re.compile(
    r"^(?P<field>.+?)-(?:grizli-)?v(?P<ver>\d+\.\d+)-(?P<band>f\d{3,4}[wmn]2?)"
    r"(?:-[a-z0-9]+)*_(?:dr[cz])_(?P<kind>sci|wht)\.fits\.gz$"
)
_PHOT_RE = re.compile(
    r"^(?P<field>.+?)-grizli-v(?P<ver>\d+\.\d+)(?:-fix)?_phot(?P<ap>_apcorr)?\.fits$"
)
# Harvested 24-slot shards and their checkpoints store these slots, so the map stays
# fixed even though its modulo puts some MIRI bands on NIRCam slots.
_BAND_SLOT_MAP: dict[str, int] = {
    name: idx % NUM_BAND_TOKENS for idx, name in enumerate(sorted(BAND_REGISTRY))
}


def wavelength_band_slot_map(num_slots: int = NUM_BAND_TOKENS) -> dict[str, int]:
    """Map bands to unique slots in wavelength order, omitting any that do not fit.

    Every registered band needs `num_slots >= len(BAND_REGISTRY)`. The default of 24
    covers NIRCam exactly, so a MIRI lookup raises `KeyError` instead of sharing a slot.

    Returns:
        The slot index of each band that fits.
    """
    ordered = sorted(BAND_REGISTRY, key=lambda name: (BAND_REGISTRY[name].lam_um, name))
    return {name: slot for slot, name in enumerate(ordered[: max(0, num_slots)])}


def assert_blind_disjoint(  # noqa: PLR0917 Two coordinate pairs read in order.
    ref_ra: Floats,
    ref_dec: Floats,
    blind_ra: Floats,
    blind_dec: Floats,
    min_arcsec: float = BLIND_LOCKOUT_ARCSEC,
) -> float:
    """Verify that every reference object lies beyond `min_arcsec` of the blind set.

    Returns:
        The minimum separation in arcsec, or infinity when either set is empty.

    Raises:
        ValueError: If a reference object is within `min_arcsec` of a blind object.
    """
    if len(ref_ra) == 0 or len(blind_ra) == 0:
        return math.inf
    chords, _ = cKDTree(sky_xyz(blind_ra, blind_dec)).query(sky_xyz(ref_ra, ref_dec))
    sep = np.degrees(2.0 * np.arcsin(np.minimum(0.5 * chords, 1.0))) * 3600.0
    worst = int(np.argmin(sep))
    min_sep = float(sep[worst])
    if min_sep <= min_arcsec:
        msg = (
            f"{int(np.sum(sep <= min_arcsec))} reference objects lie within "
            f"{min_arcsec} arcsec of the blind set. The closest is at "
            f"({ref_ra[worst]:.6f}, {ref_dec[worst]:.6f}), {min_sep:.3f} arcsec away."
        )
        raise ValueError(msg)
    return min_sep


@dataclass(frozen=True)
class DjaBandPair:
    """Store matched public science and weight mosaic URLs for one field band."""

    band: str
    version: tuple[int, int]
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
    """Configure cloud CPU High-RAM DJA v7 shard harvesting."""

    out_dir: Path
    max_sources_per_field: int = 2000
    samples_per_shard: int = DEFAULT_SAMPLES_PER_SHARD
    val_fraction: float = 0.08
    seed: int = 42


@dataclass(frozen=True)
class _LoadedMosaic:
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
    band = match.group("band").lower()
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
        fname = url.rsplit("/", 1)[-1]
        if m_mos := _MOSAIC_RE.match(fname):
            _update_best_mosaic(mosaics, url, m_mos)
        elif m_ph := _PHOT_RE.match(fname):
            _update_best_phot(phots, url, m_ph)

    by_field: dict[str, dict[str, DjaBandPair]] = defaultdict(dict)
    for (field, band), parts in mosaics.items():
        if "sci" in parts and "wht" in parts:
            by_field[field][band] = DjaBandPair(
                band=band,
                version=min(parts["sci"][0], parts["wht"][0]),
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
        if len(bands) >= 2  # noqa: PLR2004 Each field requires at least 2 bands.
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


def _download_file(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_name(f"{dst.name}.tmp")
    try:
        with _open_url(url, timeout=300) as resp, tmp.open("wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        tmp.replace(dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def _read_phot_catalog(
    phot_path: Path, *, max_sources: int, seed: int
) -> tuple[Floats, Floats]:
    """Read finite (ra_deg, dec_deg) sky positions from a DJA `_phot.fits` table."""
    with fits.open(phot_path, memmap=True) as hdul:
        hdul_any: Any = hdul
        data = hdul_any[1].data
        cols = {c.lower(): c for c in data.columns.names}
        ra = np.asarray(data[cols["ra"]], dtype=np.float64)
        dec = np.asarray(data[cols["dec"]], dtype=np.float64)
        ok = np.isfinite(ra) & np.isfinite(dec)
        if "flag" in cols:
            ok &= np.asarray(data[cols["flag"]], dtype=np.int64) == 0
        ra, dec = ra[ok], dec[ok]
    if len(ra) > max_sources:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(len(ra), size=max_sources, replace=False))
        ra, dec = ra[pick], dec[pick]
    return ra, dec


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
        hdu = h_any[1] if len(h_any) > 1 and h_any[1].data is not None else h_any[0]
        return np.asarray(hdu.data, dtype=np.float32), hdu.header


def _load_fits_pair(sci_path: Path, wht_path: Path) -> _LoadedMosaic:
    raw_f, hdr = _read_first_image(sci_path)
    raw_w, _ = _read_first_image(wht_path)
    wcs = sky_wcs(hdr)
    pix_arcsec = arcsec_per_pixel(wcs)
    scale = to_mjy_sr(hdr)
    if scale is not None and scale > 0.0:
        raw_f *= np.float32(scale)
        raw_w /= np.float32(scale**2)
    else:
        raw_f, raw_w = canonical_surface_brightness(
            raw_f, raw_w, unit="10njy", pix_area_arcsec2=pix_arcsec**2
        )
    w_cal, _, _ = calibrate_sky_noise(raw_f, raw_w)
    del raw_w
    return _LoadedMosaic(flux=raw_f, wht=w_cal, wcs=wcs, pix_arcsec=pix_arcsec)


def _cut_single_stream(
    band: str,
    mos: _LoadedMosaic,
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
        "band_slot": _BAND_SLOT_MAP[band],
        "m_opt": band_optical_meta(
            band, pix_arcsec=dst_pix, sigma_med=sigma_med, is_wide=is_wide
        ),
        "packed": np.frombuffer(raw_bytes, dtype=np.uint8).copy(),
    }


def _cut_one_object(
    band: str,
    mos: _LoadedMosaic,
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


def _cut_band_objects(
    band: str,
    mos: _LoadedMosaic,
    *,
    coords: tuple[Floats, Floats],
    buffers: list[list[dict[str, Any]]],
) -> None:
    h_img, w_img = mos.flux.shape
    xs, ys = mos.wcs.all_world2pix(coords[0], coords[1], 0)
    specs = _band_stream_specs(band)
    valid_items = [
        (obj_i, (float(cx), float(cy)))
        for obj_i, (cx, cy) in enumerate(zip(xs, ys, strict=True))
        if 0.0 <= cx < w_img and 0.0 <= cy < h_img
    ]
    n_workers = min(8, os.cpu_count() or 1)
    if n_workers <= 1 or len(valid_items) < 64:  # noqa: PLR2004 Tiny batches skip thread overhead.
        for obj_i, center in valid_items:
            buffers[obj_i].extend(
                _cut_one_object(band, mos, center=center, specs=specs)
            )
        return

    def _work(
        item: tuple[int, tuple[float, float]],
    ) -> tuple[int, list[dict[str, Any]]]:
        return item[0], _cut_one_object(band, mos, center=item[1], specs=specs)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for obj_i, recs in pool.map(_work, valid_items):
            if recs:
                buffers[obj_i].extend(recs)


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
    )
    return buf.getvalue()


def _write_tar_shards(
    samples: list[tuple[str, bytes]],
    *,
    out_dir: Path,
    prefix: str,
    samples_per_shard: int,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for s_idx, start in enumerate(range(0, len(samples), max(1, samples_per_shard))):
        chunk = samples[start : start + samples_per_shard]
        dst = out_dir / f"{prefix}_{s_idx:04d}.tar"
        tmp = dst.with_name(f"{dst.name}.tmp")
        try:
            with tarfile.open(tmp, "w") as tf:
                for name, payload in chunk:
                    info = tarfile.TarInfo(name=f"{name}.npz")
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))
            tmp.replace(dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        written.append(dst.as_uri())
    return written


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
    eids = constrained_dedup(ra_deg, dec_deg, np.zeros(n, dtype=np.int64))
    n_tiles = max(10, round(1.0 / max(val_fraction, 0.02)))
    order = np.argsort(ra_deg)
    tile_ids = np.zeros(n, dtype=np.int64)
    tile_ids[order] = (np.arange(n) * n_tiles) // max(n, 1)
    return manifest.assign_splits(
        ra_deg, dec_deg, tile_ids, val_tiles={n_tiles - 1}, entity_ids=eids
    )


def _pack_buffers_to_shards(
    field_name: str,
    buffers: list[list[dict[str, Any]]],
    *,
    coords_splits: tuple[Floats, Floats, npt.NDArray[np.str_]],
    cfg: HarvestConfig,
) -> dict[str, list[str]]:
    ra_k, dec_k, sp_k = coords_splits
    by_split: dict[str, list[tuple[str, bytes]]] = {"train": [], "val": []}
    for i, b_list in enumerate(buffers):
        if len({float(b["m_opt"][0]) for b in b_list}) < 2:  # noqa: PLR2004 Require at least 2 distinct bands.
            continue
        sid = f"{field_name}_{i:06d}"
        by_split[str(sp_k[i])].append((
            sid,
            _serialize_sample_npz(
                sid, ra=float(ra_k[i]), dec=float(dec_k[i]), bands=b_list
            ),
        ))
    return {
        sp: _write_tar_shards(
            items,
            out_dir=cfg.out_dir / sp,
            prefix=f"{field_name}_{sp}",
            samples_per_shard=cfg.samples_per_shard,
        )
        for sp, items in by_split.items()
    }


def _select_allowed_coords(
    ra_deg: Floats,
    dec_deg: Floats,
    *,
    cfg: HarvestConfig,
    manifest: SplitManifest | None,
) -> tuple[Floats, Floats, npt.NDArray[np.str_]] | None:
    split_m = (
        SplitManifest(list(DEFAULT_BLIND_HOLDOUTS), lockout_buffer_arcsec=60.0)
        if manifest is None
        else manifest
    )
    splits = _assign_field_splits(
        ra_deg, dec_deg, manifest=split_m, val_fraction=cfg.val_fraction
    )
    keep = np.flatnonzero((splits == "train") | (splits == "val"))
    if len(keep) == 0:
        return None
    return ra_deg[keep], dec_deg[keep], splits[keep]


def harvest_local_mosaics_to_shards(
    field_name: str,
    band_files: dict[str, tuple[Path, Path]],
    coords: tuple[Floats, Floats],
    *,
    cfg: HarvestConfig,
    manifest: SplitManifest | None = None,
) -> dict[str, list[str]]:
    """Cut calibrated, blind-locked, deduplicated FP24+BF16 `.tar` shards from FITS."""
    selected = _select_allowed_coords(coords[0], coords[1], cfg=cfg, manifest=manifest)
    if selected is None:
        return {"train": [], "val": []}
    ra_k, dec_k, _ = selected
    buffers: list[list[dict[str, Any]]] = [[] for _ in range(len(ra_k))]
    for band, (sci_p, wht_p) in sorted(band_files.items()):
        if band not in BAND_REGISTRY:
            continue
        _cut_band_objects(
            band,
            _load_fits_pair(sci_p, wht_p),
            coords=(ra_k, dec_k),
            buffers=buffers,
        )
    return _pack_buffers_to_shards(field_name, buffers, coords_splits=selected, cfg=cfg)


def _pick_detect_band(bands: dict[str, DjaBandPair]) -> str:
    for pref in ("f444w", "f356w", "f277w", "f200w", "f150w"):
        if pref in bands:
            return pref
    return max(bands)


def _detect_coords_from_mosaic(
    pair: DjaBandPair,
    tmp: Path,
    *,
    max_sources: int,
) -> tuple[Floats, Floats]:
    sci_p = _download_file(pair.sci_url, tmp / "det_sci.fits.gz")
    wht_p = _download_file(pair.wht_url, tmp / "det_wht.fits.gz")
    try:
        mos = _load_fits_pair(sci_p, wht_p)
        snr = np.where(
            np.isfinite(mos.flux) & (mos.wht > 0.0),
            mos.flux * np.sqrt(np.maximum(mos.wht, 0.0)),
            0.0,
        ).astype(np.float32)
        peaks = (snr >= 5.0) & (snr == maximum_filter(snr, size=11))  # noqa: PLR2004 5.0 is the 5-sigma detection floor.
        ys, xs = np.nonzero(peaks[32:-32, 32:-32])
        ys, xs = ys + 32, xs + 32
        if len(xs) > max_sources:
            order = np.argsort(-snr[ys, xs])[:max_sources]
            ys, xs = ys[order], xs[order]
        ra, dec = mos.wcs.all_pix2world(xs.astype(np.float64), ys.astype(np.float64), 0)
        return np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    finally:
        sci_p.unlink(missing_ok=True)
        wht_p.unlink(missing_ok=True)


def harvest_dja_field(
    assets: DjaFieldAssets,
    *,
    cfg: HarvestConfig,
    manifest: SplitManifest | None = None,
) -> dict[str, list[str]]:
    """Download one public DJA v7 field band by band to scratch and write shards."""
    if not assets.bands:
        return {"train": [], "val": []}
    with tempfile.TemporaryDirectory(prefix=f"dja_{assets.field}_") as tmp_s:
        tmp = Path(tmp_s)
        if assets.phot_url is not None:
            phot_p = _download_file(assets.phot_url, tmp / "phot.fits")
            ra, dec = _read_phot_catalog(
                phot_p, max_sources=cfg.max_sources_per_field, seed=cfg.seed
            )
            phot_p.unlink(missing_ok=True)
        else:
            det_band = _pick_detect_band(assets.bands)
            ra, dec = _detect_coords_from_mosaic(
                assets.bands[det_band],
                tmp,
                max_sources=cfg.max_sources_per_field,
            )
        selected = _select_allowed_coords(ra, dec, cfg=cfg, manifest=manifest)
        if selected is None:
            return {"train": [], "val": []}
        ra_k, dec_k, _ = selected
        buffers: list[list[dict[str, Any]]] = [[] for _ in range(len(ra_k))]
        for band, pair in sorted(assets.bands.items()):
            sci_p = _download_file(pair.sci_url, tmp / f"{band}_sci.fits.gz")
            wht_p = _download_file(pair.wht_url, tmp / f"{band}_wht.fits.gz")
            try:
                _cut_band_objects(
                    band,
                    _load_fits_pair(sci_p, wht_p),
                    coords=(ra_k, dec_k),
                    buffers=buffers,
                )
            finally:
                sci_p.unlink(missing_ok=True)
                wht_p.unlink(missing_ok=True)
    return _pack_buffers_to_shards(
        assets.field, buffers, coords_splits=selected, cfg=cfg
    )


def unpack_sample_dict(raw_bytes: bytes, *, d4_k: int) -> dict[str, torch.Tensor]:
    """Unpack one serialised FP24+BF16 `.npz` sample with a D4 transform."""
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as npz:
        blob = np.asarray(npz["packed_blob"], dtype=np.uint8)
        lens = np.asarray(npz["packed_lens"], dtype=np.int64).tolist()
        stream_id = torch.from_numpy(np.asarray(npz["stream_id"], dtype=np.int64))
        band_slot = torch.from_numpy(np.asarray(npz["band_slot"], dtype=np.int64))
        m_opt = torch.from_numpy(np.asarray(npz["m_opt"], dtype=np.float32))
    flux_list, wht_list = [], []
    off = 0
    for ln in lens:
        f_i, w_i = unpack_sanitized_pair(bytes(blob[off : off + ln].tobytes()))
        off += ln
        flux_list.append(f_i)
        wht_list.append(w_i)
    f_t = apply_d4_transform(torch.from_numpy(np.stack(flux_list)), d4_k)
    w_t = apply_d4_transform(torch.from_numpy(np.stack(wht_list)), d4_k)
    return {
        "flux": f_t,
        "wht": w_t,
        "m_opt": m_opt,
        "stream_id": stream_id,
        "band_slot": band_slot,
    }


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


def _iter_tar_samples(
    tar_path: Path, rng: np.random.Generator, *, shuffle: bool = True
) -> Iterator[dict[str, torch.Tensor]]:
    try:
        with tarfile.open(tar_path, "r") as tf:
            members = [m for m in tf.getmembers() if m.name.endswith(".npz")]
            if shuffle:
                rng.shuffle(members)
            for member in members:
                extracted = tf.extractfile(member)
                if extracted is not None:
                    yield unpack_sample_dict(
                        extracted.read(), d4_k=int(rng.integers(0, 8))
                    )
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


def _iter_lane_samples(
    shard_pairs: list[tuple[str, str]],
    *,
    fifo_dir: Path,
    rng: np.random.Generator,
    shuffle: bool,
) -> Iterator[dict[str, torch.Tensor]]:
    # The streamer deletes a shard once the next one is requested, so each lane needs
    # its own streamer to keep several shards open together.
    for tar_path in stream_shards_fifo(shard_pairs, fifo_dir=fifo_dir, max_slots=1):
        yield from _iter_tar_samples(tar_path, rng, shuffle=shuffle)


def _iter_epoch_samples(
    shard_pairs: list[tuple[str, str]],
    *,
    fifo_dir: Path,
    rng: np.random.Generator,
    shuffle: bool,
) -> Iterator[dict[str, torch.Tensor]]:
    n_lanes = min(MAX_SHARD_LANES, len(shard_pairs)) if shuffle else 1
    lanes = [
        _iter_lane_samples(
            shard_pairs[k::n_lanes], fifo_dir=fifo_dir, rng=rng, shuffle=shuffle
        )
        for k in range(n_lanes)
    ]
    while lanes:
        for lane in tuple(lanes):
            sample = next(lane, None)
            if sample is None:
                lanes.remove(lane)
            else:
                yield sample


def iter_packed_shard_batches(  # noqa: PLR0913 Streaming options are keyword-only.
    manifest_path: Path,
    *,
    fifo_dir: Path,
    batch_size: int = 8,
    split: str = "train",
    seed: int = 42,
    shuffle: bool = True,
) -> Iterator[PackedBandInputs]:
    """Stream `.tar` shards endlessly, mixing up to 4 at once when `shuffle` is set.

    The buffer empties at the end of each epoch, so a small split starts without
    filling all 2,048 places. D4 augmentation stays random when `shuffle` is off.

    Yields:
        Packed batches of `batch_size` samples.

    Raises:
        RuntimeError: If a full pass over the split yields no readable sample.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    urls: list[str] = list(manifest.get(split, []))
    if not urls:
        msg = f"No {split!r} shards found in manifest {manifest_path}."
        raise RuntimeError(msg)
    rng = np.random.default_rng(seed)
    target_buf = max(batch_size * 4, SHUFFLE_BUFFER_SAMPLES) if shuffle else batch_size
    buf: list[dict[str, torch.Tensor]] = []
    for epoch in itertools.count():
        order = rng.permutation(len(urls)) if shuffle else np.arange(len(urls))
        shard_pairs = [(f"e{epoch}_{i:04d}.tar", urls[i]) for i in order.tolist()]
        n_seen = 0
        for sample in _iter_epoch_samples(
            shard_pairs, fifo_dir=fifo_dir, rng=rng, shuffle=shuffle
        ):
            n_seen += 1
            buf.append(sample)
            if len(buf) >= target_buf:
                yield _pop_random_batch(buf, batch_size, rng)
        if n_seen == 0:
            msg = f"No readable samples in {len(urls)} {split} shards: {manifest_path}"
            raise RuntimeError(msg)
        while len(buf) >= batch_size:
            yield _pop_random_batch(buf, batch_size, rng)


def write_shard_manifest(out_dir: Path, shard_map: dict[str, list[str]]) -> Path:
    """Write `shard_manifest.json` atomically to index train/val `.tar` shard URIs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "shard_manifest.json"
    tmp = dst.with_name(f"{dst.name}.tmp")
    tmp.write_text(json.dumps(shard_map, indent=2), encoding="utf-8")
    tmp.replace(dst)
    return dst


def main(argv: list[str] | None = None) -> int:
    """Run the CLI to harvest public DJA v7 mosaics into Tier B `.tar` shards."""
    p = argparse.ArgumentParser(prog="python -m jwst_peculiar.tierb.harvest")
    p.add_argument("--out-dir", type=Path, default=Path("/content/tierb_shards"))
    p.add_argument("--fields", type=str, default="auto")
    p.add_argument("--max-fields", type=int, default=4)
    p.add_argument("--max-sources-per-field", type=int, default=2000)
    p.add_argument("--samples-per-shard", type=int, default=DEFAULT_SAMPLES_PER_SHARD)
    p.add_argument("--list-fields", action="store_true")
    args = p.parse_args(argv)

    index = fetch_dja_v7_index()
    if args.list_fields:
        print(json.dumps({"total_fields": len(index), "fields": sorted(index)[:40]}))
        return 0
    if args.fields != "auto":
        requested = [f.strip() for f in args.fields.split(",") if f.strip()]
        unknown = [f for f in requested if f not in index]
        if unknown:
            p.error(f"Unknown DJA field(s): {', '.join(unknown)}")
        chosen = requested
    else:
        chosen = [f for f, a in sorted(index.items()) if a.phot_url is not None][
            : args.max_fields
        ]
    cfg = HarvestConfig(
        out_dir=args.out_dir,
        max_sources_per_field=args.max_sources_per_field,
        samples_per_shard=args.samples_per_shard,
    )
    all_shards: dict[str, list[str]] = {"train": [], "val": []}
    for field in chosen:
        got = harvest_dja_field(index[field], cfg=cfg)
        all_shards["train"].extend(got["train"])
        all_shards["val"].extend(got["val"])
    manifest_p = write_shard_manifest(args.out_dir, all_shards)
    print(
        json.dumps({
            "manifest": str(manifest_p),
            "fields": chosen,
            "train_shards": len(all_shards["train"]),
            "val_shards": len(all_shards["val"]),
        })
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
