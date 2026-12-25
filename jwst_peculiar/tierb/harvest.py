"""Provide cloud-ready public DJA v7 JWST mosaic harvesting and shard streaming."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import tarfile
import tempfile
from typing import TYPE_CHECKING, Any
import urllib.parse
import urllib.request
import warnings
import zipfile
import zlib

from astropy.io import fits
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
import torch

from jwst_peculiar.config import arcsec_per_pixel, sky_wcs, to_mjy_sr, written
from jwst_peculiar.tierb.backbone import (
    NUM_BAND_TOKENS,
    PackedBandInputs,
    apply_d4_transform,
)
from jwst_peculiar.tierb.cloud import download_file, file_sha256, stream_shards_fifo
from jwst_peculiar.tierb.harmonize import (
    BAND_REGISTRY,
    BLIND_LOCKOUT_ARCSEC,
    MJY_SR_TO_NJY_ARCSEC2,
    MJY_SR_TO_NJY_PIX,
    ResampleSpec,
    SplitManifest,
    band_optical_meta,
    calibrate_sky_noise,
    log_depth,
    pack_sanitized_pair,
    resample_affine_area,
    sky_xyz,
    unpack_sanitized_pair,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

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
# train shards. Existing DJA training shards already contain public UDS, EGS, and
# GOODS-N sky, so adding those cones requires re-harvesting the training archive;
# downstream scoring enforces strict_blind / ref_overlap_dropped checks instead.
DEFAULT_BLIND_HOLDOUTS: tuple[tuple[float, float, float], ...] = (
    (150.12, 2.25, 1200.0),  # PRIMER-COSMOS is a blind holdout core.
    (3.59, -30.39, 600.0),  # Abell 2744 is a blind holdout core.
    (24.35, -8.45, 360.0),  # WHL0137 / Sunrise is a blind holdout core.
    (110.83, -73.45, 360.0),  # SMACS 0723 is a blind holdout core.
)
_BLIND_GUARD = SplitManifest(list(DEFAULT_BLIND_HOLDOUTS))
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
BAND_SLOT_MAP: dict[str, int] = {
    name: idx % NUM_BAND_TOKENS for idx, name in enumerate(sorted(BAND_REGISTRY))
}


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
    download_file(url, dst)
    return dst


def _read_phot_catalog(
    phot_path: Path, *, max_sources: int, seed: int
) -> tuple[Floats, Floats]:
    """Read finite (ra_deg, dec_deg) sky positions from a DJA `_phot.fits` table."""
    with fits.open(phot_path, memmap=True) as hdul:
        hdul_any: Any = hdul
        data = hdul_any[1].data
        cols = {c.lower(): c for c in data.columns.names}
        if "ra" not in cols or "dec" not in cols:
            msg = f"{phot_path} must contain 'ra' and 'dec' columns."
            raise ValueError(msg)
        ra = np.asarray(data[cols["ra"]], dtype=np.float64)
        dec = np.asarray(data[cols["dec"]], dtype=np.float64)
        ok = np.isfinite(ra) & np.isfinite(dec)
        if "flag" in cols:
            # SEP bit 1 (0x01) marks deblended sources (arcs, pairs), not defects.
            ok &= (np.asarray(data[cols["flag"]], dtype=np.int64) & ~1) == 0
        if "flag_artifact" in cols:
            fa = np.asarray(data[cols["flag_artifact"]], dtype=np.float64)
            ok &= np.isfinite(fa) & (fa == 0.0)
        ra, dec = ra[ok], dec[ok]
    if max_sources > 0 and len(ra) > max_sources:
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
    # Missing BUNIT must fall through to the 10 nJy fallback instead of silently
    # assuming MJy/sr (which would bias fluxes by 4x-15x).
    scale = to_mjy_sr(hdr) if "BUNIT" in hdr and str(hdr["BUNIT"]).strip() else None
    if scale is None or scale <= 0.0:
        # Shards hold MJy/sr only, so an unusable BUNIT is read as the DJA 10 nJy.
        warnings.warn(
            f"{sci_path} has an unusable BUNIT; assuming DJA 10 nJy per pixel.",
            stacklevel=2,
        )
        scale = 10.0 / (pix_arcsec**2 * MJY_SR_TO_NJY_ARCSEC2)
    raw_f *= np.float32(scale)
    raw_w /= np.float32(scale**2)
    w_cal, _, _ = calibrate_sky_noise(raw_f, raw_w, inplace=True)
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
        "band_slot": BAND_SLOT_MAP[band],
        "m_opt": band_optical_meta(
            band, pix_arcsec=dst_pix, sigma_med=sigma_med, is_wide=is_wide
        ),
        "packed": np.frombuffer(raw_bytes, dtype=np.uint8).copy(),
        "src_pix_arcsec": float(mos.pix_arcsec),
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


class _BandSpillStore:
    """Spill packed band records to a temporary SQLite DB to bound host RAM."""

    def __init__(self, tmp_dir: Path) -> None:
        self._db_path = tmp_dir / "band_spill.sqlite3"
        self._conn = sqlite3.connect(self._db_path)
        self._conn.execute("PRAGMA synchronous = OFF")
        self._conn.execute("PRAGMA journal_mode = OFF")
        self._conn.execute("PRAGMA temp_store = FILE")
        self._conn.execute(
            "CREATE TABLE recs ("
            "obj_idx INTEGER NOT NULL, "
            "seq INTEGER PRIMARY KEY AUTOINCREMENT, "
            "stream_id INTEGER NOT NULL, "
            "band_slot INTEGER NOT NULL, "
            "m_opt BLOB NOT NULL, "
            "packed BLOB NOT NULL, "
            "src_pix_arcsec REAL NOT NULL)"
        )
        self._batch: list[tuple[int, int, int, bytes, bytes, float]] = []

    def add(self, obj_idx: int, recs: list[dict[str, Any]]) -> None:
        for rec in recs:
            self._batch.append((
                obj_idx,
                int(rec["stream_id"]),
                int(rec["band_slot"]),
                np.asarray(rec["m_opt"], dtype=np.float32).tobytes(),
                np.asarray(rec["packed"], dtype=np.uint8).tobytes(),
                float(rec.get("src_pix_arcsec", 0.0)),
            ))
        if len(self._batch) >= 2048:  # noqa: PLR2004 Flush inserts in small chunks.
            self._flush()

    def _flush(self) -> None:
        if not self._batch:
            return
        self._conn.executemany(
            "INSERT INTO recs "
            "(obj_idx, stream_id, band_slot, m_opt, packed, src_pix_arcsec) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            self._batch,
        )
        self._conn.commit()
        self._batch.clear()

    def iter_objects(self) -> Iterator[tuple[int, list[dict[str, Any]]]]:
        self._flush()
        self._conn.execute("CREATE INDEX IF NOT EXISTS recs_obj ON recs (obj_idx, seq)")
        cur = self._conn.execute(
            "SELECT obj_idx, stream_id, band_slot, m_opt, packed, src_pix_arcsec "
            "FROM recs ORDER BY obj_idx, seq"
        )
        for obj_idx, rows in itertools.groupby(cur, key=lambda r: int(r[0])):
            b_list = [
                {
                    "stream_id": int(r[1]),
                    "band_slot": int(r[2]),
                    "m_opt": np.frombuffer(r[3], dtype=np.float32).copy(),
                    "packed": np.frombuffer(r[4], dtype=np.uint8).copy(),
                    "src_pix_arcsec": float(r[5]),
                }
                for r in rows
            ]
            yield obj_idx, b_list

    def close(self) -> None:
        self._batch.clear()
        self._conn.close()


def _cut_band_objects(
    band: str,
    mos: _LoadedMosaic,
    *,
    coords: tuple[Floats, Floats],
    store: _BandSpillStore,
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
            recs = _cut_one_object(band, mos, center=center, specs=specs)
            if recs:
                store.add(obj_i, recs)
        return

    def _work(
        item: tuple[int, tuple[float, float]],
    ) -> tuple[int, list[dict[str, Any]]]:
        return item[0], _cut_one_object(band, mos, center=item[1], specs=specs)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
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


def write_tar_shards(
    samples: list[tuple[str, bytes]],
    *,
    out_dir: Path,
    prefix: str,
    samples_per_shard: int,
) -> list[str]:
    """Write pre-serialized `(sample_id, npz_bytes)` pairs into `.tar` shards."""
    if samples_per_shard < 1:
        msg = f"samples_per_shard must be at least 1, got {samples_per_shard}."
        raise ValueError(msg)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    uris: list[str] = []
    for s_idx, start in enumerate(range(0, len(samples), samples_per_shard)):
        chunk = samples[start : start + samples_per_shard]
        uris.append(_write_one_tar_shard(chunk, out_dir / f"{prefix}_{s_idx:04d}.tar"))
    return uris


SKY_SPLIT_CELL_DEG = 0.05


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
    tile_ids = np.empty(len(ra_deg), dtype=np.int64)
    cache: dict[tuple[int, int], int] = {}
    for i, key in enumerate(zip(dec_bin.tolist(), ra_bin.tolist(), strict=True)):
        bucket = cache.get(key)
        if bucket is None:
            bucket = _cell_bucket(key[0], key[1], n_tiles)
            cache[key] = bucket
        tile_ids[i] = bucket
    return tile_ids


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
        if len({float(b["m_opt"][0]) for b in b_list}) < 2:  # noqa: PLR2004 Require at least 2 distinct bands.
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
        ok = np.isfinite(ra_deg) & np.isfinite(dec_deg)
        keep = np.flatnonzero(ok)
        if len(keep) == 0:
            return None
        if cfg.max_sources_per_field > 0 and len(keep) > cfg.max_sources_per_field:
            rng = np.random.default_rng(cfg.seed)
            keep = np.sort(
                rng.choice(keep, size=cfg.max_sources_per_field, replace=False)
            )
        return ra_deg[keep], dec_deg[keep], np.full(len(keep), "train", dtype="<U20")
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
        cfg.blind
        and cfg.max_sources_per_field > 0
        and len(keep) > cfg.max_sources_per_field
    ):
        rng = np.random.default_rng(cfg.seed)
        keep = np.sort(rng.choice(keep, size=cfg.max_sources_per_field, replace=False))
    return ra_deg[keep], dec_deg[keep], splits[keep]


_LOCAL_BAND_RE = re.compile(
    r"(?<![a-z0-9])(f\d{3,4}[wmn]2?)(?![a-z0-9])", re.IGNORECASE
)


def discover_local_band_pairs(local_dir: Path) -> dict[str, tuple[Path, Path]]:
    """Discover local science/weight FITS pairs (DJA v7/v8, MINERVA, COSMOS-Web)."""
    pairs: dict[str, tuple[Path, Path]] = {}
    for sci in sorted(local_dir.iterdir()):
        if not sci.is_file():
            continue
        low = sci.name.lower()
        if not (low.endswith(("_sci.fits", "_sci.fits.gz"))):
            continue
        wht_name = re.sub(
            r"_sci(\.fits(?:\.gz)?)$", r"_wht\1", sci.name, flags=re.IGNORECASE
        )
        wht = sci.with_name(wht_name)
        if not wht.is_file():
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
    mos: _LoadedMosaic, *, max_sources: int, seed: int = 42
) -> tuple[Floats, Floats]:
    snr = np.where(
        np.isfinite(mos.flux) & (mos.wht > 0.0),
        mos.flux * np.sqrt(np.maximum(mos.wht, 0.0)),
        0.0,
    ).astype(np.float32)
    peaks = (snr >= 5.0) & (snr == maximum_filter(snr, size=11))  # noqa: PLR2004 5-sigma peak floor.
    ys, xs = np.nonzero(peaks[32:-32, 32:-32])
    ys, xs = ys + 32, xs + 32
    if max_sources > 0 and len(xs) > max_sources:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(xs), size=max_sources, replace=False)
        xs, ys = xs[pick], ys[pick]
    ra, dec = mos.wcs.all_pix2world(xs.astype(float), ys.astype(float), 0)
    return np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)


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
        if "ra" not in cols or "dec" not in cols:
            msg = f"{coords_path} must contain 'ra' and 'dec' columns."
            raise ValueError(msg)
        ra = df[cols["ra"]].to_numpy(dtype=np.float64)
        dec = df[cols["dec"]].to_numpy(dtype=np.float64)
        ok = np.isfinite(ra) & np.isfinite(dec)
        if "flag_artifact" in cols:
            fa = df[cols["flag_artifact"]].to_numpy(dtype=np.float64)
            ok &= np.isfinite(fa) & (fa == 0.0)
        ra, dec = ra[ok], dec[ok]
        if max_sources > 0 and len(ra) > max_sources:
            rng = np.random.default_rng(seed)
            pick = np.sort(rng.choice(len(ra), size=max_sources, replace=False))
            return ra[pick], dec[pick]
        return ra, dec
    det_band = _pick_detect_band(band_files)
    sci_p, wht_p = band_files[det_band]
    return _detect_coords_from_loaded_mosaic(
        _load_fits_pair(sci_p, wht_p), max_sources=max_sources, seed=seed
    )


def harvest_local_mosaics_to_shards(
    field_name: str,
    band_files: dict[str, tuple[Path, Path]],
    coords: tuple[Floats, Floats],
    *,
    cfg: HarvestConfig,
    manifest: SplitManifest | None = None,
) -> dict[str, list[str]]:
    """Cut calibrated, blind-locked FP24+BF16 `.tar` shards from local FITS mosaics."""
    selected = _select_allowed_coords(coords[0], coords[1], cfg=cfg, manifest=manifest)
    if selected is None:
        return {"train": [], "val": []}
    ra_k, dec_k, _ = selected
    with tempfile.TemporaryDirectory(
        prefix=f"spill_{field_name}_", ignore_cleanup_errors=True
    ) as tmp_s:
        store = _BandSpillStore(Path(tmp_s))
        try:
            for band, (sci_p, wht_p) in sorted(band_files.items()):
                if band not in BAND_REGISTRY:
                    continue
                _cut_band_objects(
                    band,
                    _load_fits_pair(sci_p, wht_p),
                    coords=(ra_k, dec_k),
                    store=store,
                )
            return _write_spilled_shards(
                field_name, store, coords_splits=selected, cfg=cfg
            )
        finally:
            store.close()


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
    sci_p = _download_file(pair.sci_url, tmp / "det_sci.fits.gz")
    wht_p = _download_file(pair.wht_url, tmp / "det_wht.fits.gz")
    try:
        return _detect_coords_from_loaded_mosaic(
            _load_fits_pair(sci_p, wht_p), max_sources=max_sources, seed=seed
        )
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
    with tempfile.TemporaryDirectory(
        prefix=f"dja_{assets.field}_", ignore_cleanup_errors=True
    ) as tmp_s:
        tmp = Path(tmp_s)
        if assets.phot_url is not None:
            phot_p = _download_file(assets.phot_url, tmp / "phot.fits")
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
        selected = _select_allowed_coords(ra, dec, cfg=cfg, manifest=manifest)
        if selected is None:
            return {"train": [], "val": []}
        ra_k, dec_k, _ = selected
        store = _BandSpillStore(tmp)
        try:
            for band, pair in sorted(assets.bands.items()):
                sci_p = _download_file(pair.sci_url, tmp / f"{band}_sci.fits.gz")
                wht_p = _download_file(pair.wht_url, tmp / f"{band}_wht.fits.gz")
                try:
                    _cut_band_objects(
                        band,
                        _load_fits_pair(sci_p, wht_p),
                        coords=(ra_k, dec_k),
                        store=store,
                    )
                finally:
                    sci_p.unlink(missing_ok=True)
                    wht_p.unlink(missing_ok=True)
            return _write_spilled_shards(
                assets.field, store, coords_splits=selected, cfg=cfg
            )
        finally:
            store.close()


def unpack_sample_dict(raw_bytes: bytes, *, d4_k: int) -> dict[str, torch.Tensor]:
    """Unpack one `.npz` sample from MJy/sr to nJy per pixel with a D4 transform."""
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as npz:
        blob = np.asarray(npz["packed_blob"], dtype=np.uint8)
        lens = np.asarray(npz["packed_lens"], dtype=np.int64).tolist()
        stream_id = torch.from_numpy(np.asarray(npz["stream_id"], dtype=np.int64))
        band_slot = torch.from_numpy(np.asarray(npz["band_slot"], dtype=np.int64))
        m_opt = torch.from_numpy(np.asarray(npz["m_opt"], dtype=np.float32))
        src_pix = (
            torch.from_numpy(np.asarray(npz["src_pix_arcsec"], dtype=np.float32))
            if "src_pix_arcsec" in npz
            else None
        )
    flux_list, wht_list = [], []
    off = 0
    for ln in lens:
        f_i, w_i = unpack_sanitized_pair(bytes(blob[off : off + ln].tobytes()))
        off += ln
        flux_list.append(f_i)
        wht_list.append(w_i)
    # The stored depth sits at its -6 clip in MJy/sr, so the weights replace it.
    for b_i, w_i in enumerate(wht_list):
        seen = w_i[w_i > 0.0]
        if seen.size:
            m_opt[b_i, 4] = log_depth(
                MJY_SR_TO_NJY_PIX / math.sqrt(float(np.median(seen)))
            )
    out: dict[str, torch.Tensor] = {
        "flux": apply_d4_transform(torch.from_numpy(np.stack(flux_list)), d4_k)
        * MJY_SR_TO_NJY_PIX,
        "wht": apply_d4_transform(torch.from_numpy(np.stack(wht_list)), d4_k)
        / MJY_SR_TO_NJY_PIX**2,
        "m_opt": m_opt,
        "stream_id": stream_id,
        "band_slot": band_slot,
    }
    if src_pix is not None:
        out["src_pix_arcsec"] = src_pix
    return out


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
    tar_path: Path, rng: np.random.Generator, *, shuffle: bool = True
) -> Iterator[dict[str, torch.Tensor]]:
    try:
        for name, raw in iter_tar_npz(tar_path, rng=rng if shuffle else None):
            with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
                ra_a = np.array([float(npz["ra_deg"])], dtype=np.float64)
                dec_a = np.array([float(npz["dec_deg"])], dtype=np.float64)
            # RuntimeError bypasses the corrupt-shard handler below.
            if bool(_BLIND_GUARD.is_blind_locked(ra_a, dec_a)[0]):
                msg = f"{name} in {tar_path.name} lies in a blind cone."
                raise RuntimeError(msg)
            yield unpack_sample_dict(raw, d4_k=int(rng.integers(0, 8)))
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
        RuntimeError: If a full pass over the split yields no readable sample, or if
            any training sample falls inside a blind holdout cone.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    urls: list[str] = list(manifest.get(split, []))
    if manifest.get("blind") or any(
        "_blind_" in _url_basename(u).lower() for u in urls
    ):
        msg = f"Refusing to stream blind manifest {manifest_path} for training."
        raise RuntimeError(msg)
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


def _local_shard_digests(shard_map: dict[str, list[str]]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for urls in shard_map.values():
        for url in urls:
            parsed = urllib.parse.urlsplit(url)
            if parsed.scheme != "file":
                continue
            path = Path(urllib.request.url2pathname(parsed.path))
            if path.is_file():
                digests[path.name] = file_sha256(path)[:16]
    return digests


def _url_basename(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme == "file":
        return Path(urllib.request.url2pathname(parsed.path)).name
    return parsed.path.rsplit("/", 1)[-1]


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
    kept_names = {_url_basename(u) for urls in shard_map.values() for u in urls}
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
        kept = [url for url in base.get(sp, []) if not pat.match(_url_basename(url))]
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
            path = Path(urllib.request.url2pathname(urllib.parse.urlsplit(url).path))
            with tarfile.open(path, "r") as tf:
                total += sum(1 for m in tf.getmembers() if m.name.endswith(".npz"))
    except (OSError, tarfile.TarError) as exc:
        sys.stderr.write(f"[harvest] Could not count shard objects: {exc}\n")
        return None
    return total


def _run_local_harvest(args: argparse.Namespace) -> int:
    local_dir = args.local_dir.resolve()
    band_files = discover_local_band_pairs(local_dir)
    if len(band_files) < 2:  # noqa: PLR2004 Require at least 2 bands for multi-band stamps.
        msg = f"Found fewer than 2 science/weight FITS pairs in {local_dir}."
        raise SystemExit(msg)
    field_name = args.local_field.strip() or local_dir.name
    out_dir = args.out_dir.resolve()
    is_blind = args.blind or args.blind_all
    filename = "blind_manifest.json" if is_blind else "shard_manifest.json"
    existing_shards, existing_digests = _load_existing_manifest(out_dir / filename)
    cfg = HarvestConfig(
        out_dir=out_dir,
        max_sources_per_field=args.max_sources_per_field,
        samples_per_shard=args.samples_per_shard,
        blind=args.blind,
        blind_all=args.blind_all,
    )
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
    if is_blind and not all_shards["train"]:
        msg = f"No blind shards produced from {local_dir}."
        raise SystemExit(msg)
    if all_shards["train"] or all_shards["val"]:
        existing_digests.update(_local_shard_digests(all_shards))
        merged = _merge_field_shards(
            existing_shards,
            field_name=field_name,
            new_shards=all_shards,
            is_blind=is_blind,
        )
    else:
        merged = existing_shards
    _print_manifest_summary(
        write_shard_manifest(
            out_dir, merged, filename=filename, blind=is_blind, digests=existing_digests
        ),
        fields=[field_name],
        shards=merged,
        bands=sorted(band_files),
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
            existing_digests.update(_local_shard_digests(got))
            all_shards = _merge_field_shards(
                all_shards, field_name=field, new_shards=got, is_blind=args.blind
            )
            manifest_p = write_shard_manifest(
                out_dir,
                all_shards,
                filename=filename,
                blind=args.blind,
                digests=existing_digests,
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
