"""Find the objects in each field, measure them, and cut their stamps."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from functools import partial
import hashlib
import json
import multiprocessing
from multiprocessing.connection import wait as wait_sentinels
import os
from pathlib import Path
import threading
import time
import traceback
from typing import TYPE_CHECKING, Any
import warnings

from astropy.io import fits
from astropy.utils.exceptions import AstropyWarning
import numpy as np
import pandas as pd
import photutils
from photutils.aperture import CircularAperture, aperture_photometry
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import SourceCatalog, deblend_sources, detect_sources
from PIL import Image
import pyvo
import requests
from scipy.ndimage import (
    affine_transform,
    gaussian_filter,
    map_coordinates,
    maximum_filter,
)
from scipy.ndimage import maximum as ndimage_max
from scipy.spatial import cKDTree
from typing_extensions import override

from jwst_peculiar import compact
from jwst_peculiar.config import (
    BYTES_PER_PIXEL,
    CHI2_DETECT,
    COMPACT_VERSION,
    EMPTY,
    MESH,
    OBJECT_VERSION,
    REDO_MARKER,
    Settings,
    arcsec_per_pixel,
    is_miri,
    memory_size,
    sky_wcs,
    sort_bands,
    split_tile,
    to_mjy_sr,
    written,
)
from jwst_peculiar.flags import blobs, flags, grid, stamp_pixels
from jwst_peculiar.verdicts import read_verdicts

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from jwst_peculiar.config import Box, Config, FitsHDUList, SkyWcs

    Floats = npt.NDArray[np.float64]
    Bools = npt.NDArray[np.bool_]
    Prepared = tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]

# photutils 3.1 deprecates progress_bar, and before that a bar shows without it.
QUIET: dict[str, Any] = (
    {}
    if tuple(map(int, photutils.__version__.split(".")[:2])) >= (3, 1)
    else {"progress_bar": False}
)

# Stamps are N pixels across and cover 3.5 semimajor axes and at least 0.6" on
# each side.
N = 224
MIN_HALF, HALF_PER_A = 0.6, 3.5
# This factor sets how hard the asinh stretch compresses a stamp's bright end.
STRETCH = 8.0
# A stamp more than 5% blank is dropped, and a centre under 0.6 of the brightest
# pixel is outshone.
MAX_ZEROS, OUTSHONE = 0.05, 0.6
# A red point this close to the centre of a detection-band segment is that segment.
RED_APART = 0.5
# This is the detection smoothing width in pixels (FWHM 2 px).
DETECT_SIGMA = 2 / 2.355
# These are the aperture radii in arcsec.
RADII = (0.05, 0.1, 0.25)
NJY_PER_MJY_SR_ARCSEC2 = 2.350443e-11 * 1e15
FINE = grid(N)
GAIA_TAP = (
    "https://gea.esac.esa.int/tap-server/tap",
    # Use Heidelberg's copy of DR3 when ESA's archive is down.
    "https://gaia.ari.uni-heidelberg.de/tap",
)
# cut waits this many seconds for a quiet Gaia server before giving up.
TIMEOUT_S = 60
# Wait this many seconds before each retry because Gaia turns away fields cut at
# once (HTTP 429).
GAIA_WAITS = (10, 30, 90)


class NoData(Exception):  # noqa: N818 it is not an error for a tile off a mosaic's edge
    """Signal a field or tile that has no sources to find."""


class PatientSession(requests.Session):
    """Give up on a stalled server, which pyvo's own session never does."""

    @override
    def request(
        self, method: str, url: Any, *args: Any, **kwargs: Any
    ) -> requests.Response:
        # Read TIMEOUT_S when called so a test can shorten it.
        kwargs.setdefault("timeout", TIMEOUT_S)
        return super().request(method, url, *args, **kwargs)


def asinh_to_uint8(
    img: npt.NDArray[np.floating[Any]], lo: float, hi: float, *, asinh_q: float = 10.0
) -> npt.NDArray[np.uint8]:
    """Stretch flux to 8 bits through an asinh between fixed limits."""
    flux = np.asarray(img, dtype=np.float32)
    flux = np.where(np.isfinite(flux) & (flux != 0), flux, np.float32(0))
    x = np.clip((flux - lo) / (hi - lo + 1e-12), 0.0, 1.0)
    # Round the result because truncating would put the upper limit itself at 254.
    out: npt.NDArray[np.uint8] = np.rint(
        255.0 * np.arcsinh(asinh_q * x) / np.arcsinh(asinh_q)
    ).astype(np.uint8)
    return out


def wcs_record(wcs: SkyWcs) -> tuple[dict[str, Any], float]:
    """Return a WCS as the header cards the viewer reads, and its pixel scale."""
    cd = wcs.pixel_scale_matrix
    record = {
        "CTYPE1": wcs.wcs.ctype[0],
        "CTYPE2": wcs.wcs.ctype[1],
        "CRPIX1": float(wcs.wcs.crpix[0]),
        "CRPIX2": float(wcs.wcs.crpix[1]),
        "CRVAL1": float(wcs.wcs.crval[0]),
        "CRVAL2": float(wcs.wcs.crval[1]),
        "CD1_1": float(cd[0, 0]),
        "CD1_2": float(cd[0, 1]),
        "CD2_1": float(cd[1, 0]),
        "CD2_2": float(cd[1, 1]),
    }
    return record, round(arcsec_per_pixel(wcs), 5)


@dataclass
class Band:
    """Hold one background-subtracted band of a field with uncovered pixels as NaN."""

    raw: npt.NDArray[np.float32]
    data: npt.NDArray[np.float32]
    rms: npt.NDArray[np.float32]
    wcs: SkyWcs
    scale: float
    roll: float | None

    def pixels(self, ra: Floats, dec: Floats) -> tuple[Floats, Floats]:
        """Return pixel x and y of sky positions."""
        x, y = self.wcs.all_world2pix(ra, dec, 0)
        return np.asarray(x, float), np.asarray(y, float)


def _read(path: Path, hdu: int | str, box: Box | None) -> tuple[Any, Any]:
    try:
        hdul: FitsHDUList = fits.open(path, memmap=True)
        with hdul as h:
            header = h[hdu].header.copy()
            if box is None:
                return np.asarray(h[hdu].data, np.float32), header
            x0, x1, y0, y1 = box
            raw = np.asarray(h[hdu].section[y0:y1, x0:x1], np.float32)
    except (TypeError, ValueError, OSError, EOFError) as err:
        msg = f"Couldn't read {path} ({err}). A short file is a stopped download."
        raise SystemExit(msg) from err
    except (KeyError, IndexError) as err:
        msg = f"{path} has no HDU {hdu!r}. Is hdu: {hdu} right in the config?"
        raise SystemExit(msg) from err
    # Moving the reference pixel puts the WCS, distortion included, on the box.
    header["CRPIX1"] -= x0
    header["CRPIX2"] -= y0
    return raw, header


def read_band(path: Path, hdu: int | str, box: Box | None = None) -> Band:
    """Read a mosaic, or the box x0, x1, y0, y1 of one, less its background."""
    raw, header = _read(path, hdu, box)
    factor = to_mjy_sr(header) or 1.0
    if factor != 1:
        raw *= np.float32(factor)
    wcs = sky_wcs(header)
    off = ~np.isfinite(raw) | (raw == 0)
    z = np.where(off, 0, raw).astype(np.float32)
    scale = arcsec_per_pixel(wcs)
    roll = float(header["PA_V3"]) if "PA_V3" in header else None
    try:
        bkg = Background2D(
            z, MESH, filter_size=3, bkg_estimator=MedianBackground(), mask=off
        )
    except ValueError:
        # Too little of the box has data to fit a sky to, which happens at a
        # tile's corner, so the band counts as having no data there.
        nan = np.full(raw.shape, np.nan, np.float32)
        return Band(raw, nan, nan, wcs, scale, roll)
    data = np.where(off, np.nan, z - bkg.background).astype(np.float32)
    return Band(raw, data, bkg.background_rms.astype(np.float32), wcs, scale, roll)


def _parents(
    pieces: npt.NDArray[np.int32],
    parent: npt.NDArray[np.int32],
    labels: npt.NDArray[np.int_],
) -> list[int]:
    # Every deblended piece lies inside exactly one segment of the map before
    # deblending.
    on = pieces > 0
    pairs = np.unique(pieces[on].astype(np.int64) * (1 << 31) + parent[on])
    keys, values = (pairs >> 31).tolist(), (pairs & ((1 << 31) - 1)).tolist()
    parent_of = dict(zip(keys, values, strict=True))
    return [parent_of[int(lab)] for lab in labels]


def _smooth(det: npt.NDArray[np.float32], off: Bools) -> npt.NDArray[np.float32]:
    # Separable float32 normalised convolution avoids astropy's float64 2D
    # kernel.
    num = gaussian_filter(
        np.where(off, np.float32(0.0), det), DETECT_SIGMA, mode="constant", cval=0.0
    )
    den = gaussian_filter(
        (~off).astype(np.float32), DETECT_SIGMA, mode="constant", cval=0.0
    )
    return np.asarray(
        np.where(
            den > np.float32(1e-6),
            num / np.maximum(den, np.float32(1e-6)),
            np.float32(0.0),
        ),
        np.float32,
    )


def detect(
    band: Band, *, s: Settings = compact.DEFAULT
) -> tuple[pd.DataFrame, npt.NDArray[np.int32]]:
    """Find and deblend sources, and say which parent each piece came from."""
    off = np.isnan(band.data)
    if off.all():
        msg = "The detect band has no data here."
        raise NoData(msg)
    det = np.nan_to_num(band.data)
    smooth = _smooth(det, off)
    with warnings.catch_warnings():
        # Each warning covers a case handled here, including NaN where nothing
        # was observed (masked by `off`), finding nothing, and a deblend falling
        # back to linear.
        warnings.simplefilter("ignore", AstropyWarning)
        seg = detect_sources(
            smooth, s.detect_sigma * band.rms, s.detect_pixels, mask=off
        )
        if seg is None:
            msg = "Found no sources at all in this field. Is the detect band right?"
            raise NoData(msg)
        parent = seg.data.copy()
        seg = deblend_sources(
            smooth,
            seg,
            s.detect_pixels,
            n_levels=32,
            contrast=s.deblend_contrast,
            **QUIET,
        )
    cat = SourceCatalog(det, seg, convolved_data=smooth, error=band.rms, mask=off)
    cols = ["label", "x_centroid", "y_centroid", "area", "semimajor_axis"]
    cols += ["semiminor_axis", "segment_flux", "segment_flux_err", "max_value"]
    t = cat.to_table(columns=cols).to_pandas()
    t["parent"] = _parents(seg.data, parent, t.label.to_numpy(int))
    t["area"] = t.area.astype(float)
    t["sn"] = t.segment_flux / t.segment_flux_err
    t["a_arcsec"] = t.semimajor_axis * band.scale
    t["b_arcsec"] = t.semiminor_axis * band.scale
    sky = band.wcs.pixel_to_world(t.x_centroid.to_numpy(), t.y_centroid.to_numpy())
    t["ra"], t["dec"] = sky.ra.deg, sky.dec.deg
    return t.drop(columns=["x_centroid", "y_centroid"]), seg.data.astype(np.int32)


def _same_grid(a: Band, b: Band) -> bool:
    if a.data.shape != b.data.shape:
        return False
    if a.wcs is None or b.wcs is None:
        return True
    return bool(
        np.allclose(a.wcs.wcs.crpix, b.wcs.wcs.crpix, rtol=0.0, atol=1e-3)
        and np.allclose(a.wcs.wcs.crval, b.wcs.wcs.crval, rtol=0.0, atol=1e-8)
        and np.allclose(
            a.wcs.pixel_scale_matrix, b.wcs.pixel_scale_matrix, rtol=1e-6, atol=1e-12
        )
    )


def _grid_affine(band: Band, ref: Band) -> tuple[Floats, Floats]:
    ny, nx = ref.data.shape
    corners = ref.wcs.pixel_to_world([0, nx - 1, 0], [0, 0, ny - 1])
    cx, cy = (np.asarray(v, float) for v in band.wcs.world_to_pixel(corners))
    dx, dy = float(max(nx - 1, 1)), float(max(ny - 1, 1))
    matrix = np.array(
        [
            [(cy[2] - cy[0]) / dy, (cy[1] - cy[0]) / dx],
            [(cx[2] - cx[0]) / dy, (cx[1] - cx[0]) / dx],
        ],
        dtype=np.float64,
    )
    return matrix, np.array([cy[0], cx[0]], dtype=np.float64)


def _align_to_ref(
    band: Band, ref: Band, *, need_rms: bool = True
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    if _same_grid(band, ref):
        return band.data, band.rms
    matrix, offset = _grid_affine(band, ref)
    data = affine_transform(
        band.data,
        matrix,
        offset=offset,
        output_shape=ref.data.shape,
        order=1,
        mode="constant",
        cval=np.nan,
    )
    # Recompute RMS after resampling so finer-grid bands (e.g. 20 mas onto 40 mas)
    # do not keep their higher native pixel noise and lose S/N in the chi2 stack.
    rms = _chi2_rms(data, np.isnan(data)) if need_rms else np.empty((0, 0), np.float32)
    return np.asarray(data, np.float32), rms


def _chi2_rms(
    chi: npt.NDArray[np.floating[Any]], off: Bools
) -> npt.NDArray[np.float32]:
    arr = np.asarray(chi, np.float32)
    try:
        bkg = Background2D(
            np.where(off, 0.0, arr),
            MESH,
            filter_size=3,
            bkg_estimator=MedianBackground(),
            mask=off,
        )
        return np.asarray(np.where(off, np.nan, bkg.background_rms), np.float32)
    except ValueError:
        fin = chi[~off]
        mad = (
            1.4826 * float(np.median(np.abs(fin - float(np.median(fin)))))
            if fin.size
            else 1.0
        )
        return np.asarray(np.where(off, np.nan, max(mad, 1e-6)), np.float32)


def chi2_band(
    bands: dict[str, Band],
    ref_name: str,
    *,
    include: tuple[str, ...] | None = None,
) -> Band:
    """Build a signed inverse-variance chi2 detection band on `ref_name`'s grid."""
    ref = bands[ref_name]
    names = include if include is not None else tuple(bands)
    acc = np.zeros(ref.data.shape, np.float64)
    count = np.zeros(ref.data.shape, np.int32)
    for name in names:
        data, rms = _align_to_ref(bands[name], ref)
        ok = np.isfinite(data) & np.isfinite(rms) & (rms > 0)
        z = np.where(ok, data / np.maximum(rms, 1e-12), 0.0)
        # Signed z^2 keeps pure sky noise centred on zero while preserving
        # 1-band S/N.
        acc += np.where(ok, np.sign(z) * z * z, 0.0)
        count += ok.astype(np.int32)
    chi = np.where(count > 0, np.sign(acc) * np.sqrt(np.abs(acc)), np.nan)
    arr = np.asarray(chi, np.float32)
    return Band(arr, arr, _chi2_rms(chi, count == 0), ref.wcs, ref.scale, ref.roll)


def _novel_mask(
    extra_t: pd.DataFrame, base_map: npt.NDArray[np.int32], ref: Band
) -> Bools:
    x, y = ref.pixels(extra_t.ra.to_numpy(float), extra_t.dec.to_numpy(float))
    ny, nx = base_map.shape
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    novel = np.zeros(len(extra_t), bool)
    novel[inside] = base_map[iy[inside], ix[inside]] == 0
    return novel


def _base_centre_labels(
    base_t: pd.DataFrame, extra_map: npt.NDArray[np.int32], ref: Band
) -> npt.NDArray[np.int32]:
    bx, by = ref.pixels(base_t.ra.to_numpy(float), base_t.dec.to_numpy(float))
    ix, iy = np.rint(bx).astype(int), np.rint(by).astype(int)
    ny, nx = extra_map.shape
    on = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    return np.unique(extra_map[iy[on], ix[on]]) if on.any() else np.empty(0, np.int32)


def _drop_weak_under(
    base: tuple[pd.DataFrame, npt.NDArray[np.int32]],
    extra_t: pd.DataFrame,
    ref: Band,
    *,
    s: Settings,
) -> tuple[pd.DataFrame, npt.NDArray[np.int32]]:
    base_t, base_map = base
    bright = extra_t.loc[extra_t["sn"] >= s.compact_sn]
    if bright.empty:
        return base_t, base_map
    weak = base_t["label"].isin(_base_centre_labels(bright, base_map, ref)) & (
        base_t["sn"] < s.compact_sn
    )
    if not weak.any():
        return base_t, base_map
    cleared = np.where(
        np.isin(base_map, base_t.loc[weak, "label"].to_numpy(int)),
        np.int32(0),
        base_map,
    )
    return base_t.loc[~weak].reset_index(drop=True), np.asarray(cleared, np.int32)


def _union_miri(
    base: tuple[pd.DataFrame, npt.NDArray[np.int32]],
    extra: tuple[pd.DataFrame, npt.NDArray[np.int32]],
    ref: Band,
    *,
    s: Settings = compact.DEFAULT,
) -> tuple[pd.DataFrame, npt.NDArray[np.int32]]:
    extra_t, extra_map = extra
    offset = int(np.max(base[1]))
    # Let a bright MIRI source replace a sub-threshold base segment under its centre.
    base_t, base_map = _drop_weak_under(base, extra_t, ref, s=s)
    novel = _novel_mask(extra_t, base_map, ref)
    # Only significant base detections reject overlapping MIRI segments so faint
    # noise peaks in a bluer band cannot suppress bright red MIRI-only sources.
    sure = base_t.loc[base_t["sn"] >= s.compact_sn]
    novel &= (
        ~extra_t["label"].isin(_base_centre_labels(sure, extra_map, ref)).to_numpy()
    )
    if not novel.any():
        return base_t, base_map
    kept = extra_t.loc[novel].reset_index(drop=True)
    out_map = base_map.copy()
    mask = (out_map == 0) & np.isin(extra_map, kept.label.to_numpy(int))
    out_map[mask] = extra_map[mask] + offset
    kept["label"] += offset
    kept["parent"] += offset
    kept = kept.loc[kept["label"].isin(np.unique(out_map))].reset_index(drop=True)
    return pd.concat([base_t, kept], ignore_index=True), out_map


def _chi2_flux_max(
    t: pd.DataFrame,
    segmap: npt.NDArray[np.int32],
    *,
    bands: dict[str, Band],
    ref: Band,
) -> None:
    """Replace chi-sigma max_value with peak flux over the aligned flux bands."""
    peak = np.full(ref.data.shape, -np.inf, dtype=np.float32)
    for b in bands.values():
        aligned, _ = _align_to_ref(b, ref, need_rms=False)
        peak = np.fmax(peak, aligned)
    labels = t["label"].to_numpy(int)
    vals = np.asarray(ndimage_max(peak, labels=segmap, index=labels), dtype=np.float64)
    t["max_value"] = np.where(np.isfinite(vals), vals, 0.0)


def _detect_miri_native(
    band: Band, ref: Band, *, s: Settings
) -> tuple[pd.DataFrame, npt.NDArray[np.int32]] | None:
    px = max(4, round(s.detect_pixels * (ref.scale / band.scale) ** 2))
    miri_s = replace(s, detect_pixels=min(s.detect_pixels, px))
    try:
        # Detect each MIRI band on its native coarse grid so upsampling MIRI
        # noise to NIRCam pixels does not invent correlated false segments.
        m_t, m_map = detect(band, s=miri_s)
    except NoData:
        return None
    if not _same_grid(band, ref):
        matrix, offset = _grid_affine(band, ref)
        m_map = np.asarray(
            affine_transform(
                m_map,
                matrix,
                offset=offset,
                output_shape=ref.data.shape,
                order=0,
                mode="constant",
                cval=0,
            ),
            np.int32,
        )
        m_t["area"] = m_t["area"] * (band.scale / ref.scale) ** 2
    return m_t, m_map


def _merge_miri_bands(
    base: tuple[pd.DataFrame, npt.NDArray[np.int32]] | None,
    bands: dict[str, Band],
    *,
    miri: tuple[str, ...],
    ref: Band,
    s: Settings,
) -> tuple[pd.DataFrame, npt.NDArray[np.int32]] | None:
    cur = base
    for g in sort_bands(miri):
        extra = _detect_miri_native(bands[g], ref, s=s)
        if extra is None:
            continue
        if cur is None:
            m_t, m_map = extra
            m_t = m_t.loc[m_t["label"].isin(np.unique(m_map))].reset_index(drop=True)
            if not m_t.empty:
                cur = (m_t, m_map)
        else:
            cur = _union_miri(cur, extra, ref, s=s)
    return cur


def detect_chi2(
    bands: dict[str, Band],
    ref_name: str,
    *,
    s: Settings = compact.DEFAULT,
    max_bands: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, npt.NDArray[np.int32]]:
    """Detect on an inverse-variance chi2 stack, unioned with MIRI if present."""
    ref = bands[ref_name]
    miri = tuple(b for b in bands if is_miri(b))
    nircam = tuple(b for b in bands if not is_miri(b))
    found: tuple[pd.DataFrame, npt.NDArray[np.int32]] | None = None
    first_err: NoData | None = None
    try:
        found = detect(chi2_band(bands, ref_name, include=nircam or None), s=s)
    except NoData as exc:
        if not miri or not nircam:
            raise
        first_err = exc
    if miri and nircam:
        found = _merge_miri_bands(found, bands, miri=miri, ref=ref, s=s)
    if found is None:
        raise first_err or NoData("Found no sources at all in this field.")
    t, segmap = found
    flux_bands = (
        {b: bands[b] for b in max_bands if b in bands}
        if max_bands is not None
        else bands
    )
    _chi2_flux_max(t, segmap, bands=flux_bands, ref=ref)
    return t, segmap


def blank_sky(
    segmap: npt.NDArray[np.int32], band: Band, *, n: int = 2000, clear: float = 0.5
) -> tuple[Floats, Floats]:
    """Return sky positions `clear` arcsec from any segment or uncovered pixel."""
    rng = np.random.default_rng(0)
    k = int(np.ceil(clear / band.scale))
    busy = maximum_filter((segmap > 0) | np.isnan(band.data), size=2 * k + 1)
    yy, xx = np.nonzero(~busy[k:-k, k:-k])
    if len(xx) < n:
        msg = "Too little empty sky in this field to measure aperture noise on."
        raise NoData(msg)
    pick = rng.choice(len(xx), n, replace=False)
    sky = band.wcs.pixel_to_world(xx[pick] + k, yy[pick] + k)
    return np.asarray(sky.ra.deg, float), np.asarray(sky.dec.deg, float)


def _prepare(band: Band) -> Prepared:
    return np.nan_to_num(band.data), np.isnan(band.data).astype(np.float32)


def _sums(
    band: Band, xy: Floats, r: float, *, prepared: Prepared | None = None
) -> tuple[Floats, Floats, Bools]:
    # Return aperture flux, the noise the RMS map predicts for it, and whether
    # it is all covered.
    clean, off = _prepare(band) if prepared is None else prepared
    ap = CircularAperture(xy, r / band.scale)
    phot = aperture_photometry(clean, ap, error=band.rms)
    flux = np.asarray(phot["aperture_sum"], float)
    noise = np.asarray(phot["aperture_sum_err"], float)
    # An aperture wholly off this band's image sums to NaN, and NaN > 0 is False.
    bad = ~(np.asarray(aperture_photometry(off, ap)["aperture_sum"], float) == 0)
    return flux, noise, bad


def noise_factor(
    band: Band, blank: Floats, r: float, *, prepared: Prepared | None = None
) -> float:
    """Return how much more blank-sky apertures scatter than the RMS map predicts."""
    # Drizzled pixels are correlated, so the map alone understates aperture noise.
    flux, noise, bad = _sums(band, blank, r, prepared=prepared)
    ok = ~bad & (noise > 0)
    # The scatter of one aperture is nothing, which would make every error zero.
    if ok.sum() <= 1:
        return float("nan")
    spread = 1.4826 * np.median(np.abs(flux[ok] - np.median(flux[ok])))
    return float(spread / np.median(noise[ok]))


def _band_factors(band: Band, blank: Floats, prepared: Prepared) -> dict[float, float]:
    bxy = np.column_stack(band.pixels(blank[:, 0], blank[:, 1]))
    return {r: noise_factor(band, bxy, r, prepared=prepared) for r in RADII}


def photometry(
    t: pd.DataFrame,
    band: Band,
    *,
    name: str,
    blank: Floats | None = None,
    factors: dict[float, float] | None = None,
) -> str:
    """Add one band's aperture fluxes and errors to `t`, in nJy."""
    njy = band.scale**2 * NJY_PER_MJY_SR_ARCSEC2
    xy = np.column_stack(band.pixels(t.ra.to_numpy(float), t.dec.to_numpy(float)))
    prepared = _prepare(band)
    if factors is None or not factors:
        if blank is None:
            msg = f"photometry needs blank sky or calibrated factors for {name}."
            raise ValueError(msg)
        got = _band_factors(band, blank, prepared)
        if factors is not None:
            factors.update(got)
        else:
            factors = got
    said = []
    for r in RADII:
        flux, noise, bad = _sums(band, xy, r, prepared=prepared)
        factor = factors[r]
        tag = f"{name}_{round(r * 100):02d}"
        t[f"f_{tag}"] = flux * njy
        # With no blank sky in this band, factor is NaN so e_{tag} is NaN.
        t[f"e_{tag}"] = np.where(bad, np.nan, factor * noise * njy)
        said.append(f"{tag} {factor:.2f}")
    return ", ".join(said)


def render(rgb: Floats) -> npt.NDArray[np.uint8]:
    """Turn a (3, N, N) flux stamp into uint8, asinh in total brightness."""
    edge = np.ones((N, N), bool)
    edge[N // 10 : -N // 10, N // 10 : -N // 10] = False
    rgb = rgb - np.nanmedian(rgb[:, edge], axis=1)[:, None, None]
    total = np.clip(rgb.mean(axis=0), 0, None)
    ref = max(float(np.percentile(total, 99.7)), 1e-12)
    gain = np.arcsinh(STRETCH * total / ref) / np.arcsinh(STRETCH)
    gain /= np.maximum(total, 1e-12)
    out = np.clip(rgb * gain, 0, None)
    out /= np.maximum(out.max(axis=0), 1.0)
    return np.asarray(np.rint(255 * out).transpose(1, 2, 0), np.uint8)


def _rgb(colour: list[Band], centre: tuple[float, float], h: float) -> Floats:
    # The middle band is read on its own grid, and the other two are mapped onto
    # it.
    green = colour[1]
    x, y = centre
    corners = green.wcs.pixel_to_world([x, x + h, x], [y, y, y + h])
    gx, gy = FINE
    own = map_coordinates(green.raw, [y + gy * h, x + gx * h], order=1)
    red, blue = (
        map_coordinates(b.raw, stamp_pixels(b, corners, FINE), order=1)
        for b in (colour[0], colour[2])
    )
    return np.stack([red, own, blue]).astype(float)


def stamps(t: pd.DataFrame, colour: list[Band]) -> tuple[npt.NDArray[np.uint8], Bools]:
    """Cut one colour stamp per object on the middle band's pixel grid."""
    green = colour[1]
    xs, ys = green.pixels(t.ra.to_numpy(float), t.dec.to_numpy(float))
    hs = t.half.to_numpy(float) / green.scale
    ny, nx = green.raw.shape
    out = np.zeros((len(t), N, N, 3), np.uint8)
    ok = np.zeros(len(t), bool)
    for i, (x, y, h) in enumerate(zip(xs, ys, hs, strict=True)):
        if not (h < x < nx - h and h < y < ny - h):
            continue
        rgb = _rgb(colour, (x, y), h)
        blank = ~np.isfinite(rgb) | (rgb == 0)
        if float(np.max(blank.mean(axis=(1, 2)))) <= MAX_ZEROS:
            if not np.isfinite(rgb).all():
                med = np.nanmedian(rgb, axis=(1, 2), keepdims=True)
                rgb = np.where(
                    np.isfinite(rgb), rgb, np.where(np.isfinite(med), med, 0.0)
                )
            out[i] = render(rgb)
            ok[i] = True
    return out, ok


def outshone(cut: npt.NDArray[np.uint8]) -> Bools:
    """Say which stamps have a pixel well away from the centre much brighter than it."""
    out = np.zeros(len(cut), bool)
    c = slice(N * 3 // 8, N * 5 // 8)
    for i, s in enumerate(cut):
        total = np.asarray(s, float).sum(axis=2)
        out[i] = total[c, c].max() < OUTSHONE * total.max()
    return out


def _mosaic_cone(cfg: Config, mosaic: str) -> str:
    # One Gaia query covers every tile of the mosaic so tiled runs do not hit
    # TAP 429.
    h = fits.getheader(cfg.band_path(mosaic, cfg.ref_band()), cfg.hdu)
    nx, ny = int(h["NAXIS1"]), int(h["NAXIS2"])
    xs, ys = [0, nx - 1, nx - 1, 0], [0, 0, ny - 1, ny - 1]
    ra, dec = sky_wcs(h).all_pix2world(xs, ys, 0)
    return _cone(pd.DataFrame({"ra": ra, "dec": dec}))


_GAIA_COLS = ("ra", "dec", "phot_g_mean_mag", "classprob_dsc_combmod_star")


def _fetch_gaia_cached(cfg: Config, mosaic: str, cone: str) -> pd.DataFrame:
    cache = cfg.out / "gaia" / f"{mosaic}.csv"
    fields = ", ".join(_GAIA_COLS)
    q = (
        f"SELECT {fields} FROM gaiadr3.gaia_source "  # noqa: S608 only numbers go in
        f"WHERE phot_g_mean_mag < 21 AND 1 = CONTAINS(POINT('ICRS', ra, dec), {cone})"
    )
    got = _query_gaia(q, mosaic)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with written(cache) as tmp:
        got.to_csv(tmp, index=False)
    return got


def _tiled_gaia(
    cfg: Config, name: str, t: pd.DataFrame, *, mosaic: str
) -> pd.DataFrame:
    gaia_dir = cfg.out / "gaia"
    tile_cache = gaia_dir / f"{name}.csv"
    if tile_cache.exists():
        return pd.read_csv(tile_cache)
    trunc_mark = gaia_dir / f"{mosaic}.truncated"
    if not trunc_mark.exists() and cfg.band_path(mosaic, cfg.ref_band()).is_file():
        try:
            return _fetch_gaia_cached(cfg, mosaic, _mosaic_cone(cfg, mosaic))
        except _GaiaTruncated:
            gaia_dir.mkdir(parents=True, exist_ok=True)
            trunc_mark.touch()
    return _fetch_gaia_cached(cfg, name, _cone(t))


def gaia_stars(cfg: Config, name: str, t: pd.DataFrame) -> pd.DataFrame:
    """Return Gaia DR3 sources to G 21 over the field, cached in the run folder."""
    cols = list(_GAIA_COLS)
    if cfg.gaia is False:
        return pd.DataFrame({c: [] for c in cols}, dtype=float)
    if cfg.gaia is not True:
        return pd.read_csv(cfg.gaia, usecols=cols)
    mosaic, tile = split_tile(name)
    cache = cfg.out / "gaia" / f"{mosaic}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    return (
        _tiled_gaia(cfg, name, t, mosaic=mosaic)
        if tile is not None
        else _fetch_gaia_cached(cfg, mosaic, _cone(t))
    )


def _gaia_once(url: str, q: str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("error", pyvo.dal.DALOverflowWarning)
        got: pd.DataFrame = (
            pyvo.dal
            .TAPService(url, session=PatientSession())
            .run_sync(q)
            .to_table()
            .to_pandas()
        )
        return got


class _GaiaTruncated(SystemExit):
    """Raised when Gaia TAP truncates a single mosaic's crowded cone query."""


def _query_gaia(q: str, name: str) -> pd.DataFrame:
    """Run a query on each of GAIA_TAP in turn and retry after each of GAIA_WAITS."""
    errors: list[Exception] = []
    overflowed: set[str] = set()
    for wait in (0, *GAIA_WAITS):
        time.sleep(wait)
        for url in GAIA_TAP:
            if url in overflowed:
                continue
            try:
                return _gaia_once(url, q)
            except pyvo.dal.DALOverflowWarning as err:
                overflowed.add(url)
                errors.append(err)
            except (pyvo.dal.DALAccessError, requests.RequestException) as err:
                errors.append(err)
        if len(overflowed) == len(GAIA_TAP):
            break
    overflow = next(
        (e for e in errors if isinstance(e, pyvo.dal.DALOverflowWarning)), None
    )
    if overflow is not None:
        msg = (
            f"Gaia query for {name} was truncated by the server. "
            "Pass a local gaia CSV or set gaia: false to skip spikes."
        )
        raise _GaiaTruncated(msg) from overflow
    last = errors[-1]
    msg = f"Couldn't query Gaia for {name} ({last})."
    msg += " Set gaia: false to skip spikes."
    raise SystemExit(msg) from last


def _cone(t: pd.DataFrame) -> str:
    # Every copy of Gaia indexes a cone, while a range of RA scans the whole table.
    # Its 0.075 deg margin takes in all of a box 0.05 deg past the sources, corners too.
    ra, dec = t.ra.to_numpy(float), t.dec.to_numpy(float)
    # Measure from the first source so a field across RA 0 stays one piece.
    ra = ra[0] + (ra - ra[0] + 180) % 360 - 180
    ra0, dec0 = ((ra.min() + ra.max()) / 2) % 360, (dec.min() + dec.max()) / 2
    half = np.ptp(ra) / 2 * np.cos(np.radians(dec0)), np.ptp(dec) / 2
    return f"CIRCLE('ICRS', {ra0}, {dec0}, {float(np.hypot(*half)) + 0.075})"


def describe(out: Path, band: Band, filters: tuple[str, ...]) -> None:
    """Write a preview of the field and field.json, which `view` shows."""
    h, w = band.data.shape
    step = max(1, int(np.ceil(max(h, w) / 2048)))
    # Put the top row first so the preview is the right way up like the stamps
    # in the viewer.
    ys, xs = np.arange(0, h, step)[::-1], np.arange(0, w, step)
    small = band.data[np.ix_(ys, xs)]
    lo, hi = np.nanpercentile(small, [50, 99.5])
    with written(out / "field.png") as tmp:
        Image.fromarray(asinh_to_uint8(small, float(lo), float(hi))).save(tmp)
    cards, scale = wcs_record(band.wcs)
    meta = {
        "shape": [h, w],
        "filters": [f.upper() for f in filters],
        "wcs": cards,
        "pixel_scale_arcsec": scale,
    }
    with written(out / "field.json") as tmp:
        tmp.write_text(json.dumps(meta), encoding="utf-8")


@dataclass
class Measured:
    """Hold one field's segments measured in every band and what they were found in."""

    seg: pd.DataFrame
    segmap: npt.NDArray[np.int32]
    bands: dict[str, Band]
    noise: list[str]
    strong: npt.NDArray[np.bool_]
    # These are the pixel centres of the strong segments.
    centres: Floats
    core: Box | None = None
    origin: tuple[int, int] = (0, 0)
    all_seg: pd.DataFrame | None = None
    factors: dict[str, dict[float, float]] | None = None
    red: pd.DataFrame | None = None


def _own(
    t: pd.DataFrame, det: Band, *, core: Box | None, origin: tuple[int, int]
) -> Bools:
    # A tile keeps only what is centred in its own square so neighbours never
    # share one.
    if core is None:
        return np.ones(len(t), bool)
    x, y = det.pixels(t.ra.to_numpy(float), t.dec.to_numpy(float))
    x, y = x + origin[0], y + origin[1]
    return (core[0] <= x) & (x < core[1]) & (core[2] <= y) & (y < core[3])


def _boxes(cfg: Config, name: str) -> dict[str, Box]:
    try:
        return cfg.boxes(name) or {}
    except (KeyError, IndexError) as err:
        path = cfg.band_path(name, cfg.ref_band())
        msg = f"{path} has no HDU {cfg.hdu!r}. Is hdu: {cfg.hdu} right in the config?"
        raise SystemExit(msg) from err


def strong_segments(
    seg: pd.DataFrame, segmap: npt.NDArray[np.int32], det: Band, *, s: Settings
) -> tuple[Bools, Floats]:
    """Return which labels reach S/N 10 and those segments' pixel centres."""
    # Index by label before a tile drops what is not its own because a neighbour
    # may own one.
    strong = np.zeros(int(np.max(segmap)) + 1, dtype=np.bool_)
    bright = seg.sn.to_numpy(float) >= s.compact_sn
    strong[seg.label.to_numpy(int)[bright]] = True
    ra, dec = seg.ra.to_numpy(float)[bright], seg.dec.to_numpy(float)[bright]
    return strong, np.column_stack(det.pixels(ra, dec))


def _measure_bands(
    cfg: Config, seg: pd.DataFrame, bands: dict[str, Band], *, blank: Floats
) -> tuple[list[str], dict[str, dict[float, float]]]:
    factors: dict[str, dict[float, float]] = {b: {} for b in cfg.bands}
    noise = [
        photometry(seg, bands[b], name=b, blank=blank, factors=factors[b])
        for b in cfg.bands
    ]
    return noise, factors


def _run_detect(
    cfg: Config, bands: dict[str, Band]
) -> tuple[pd.DataFrame, npt.NDArray[np.int32]]:
    if cfg.detect == CHI2_DETECT:
        return detect_chi2(bands, cfg.ref_band(), s=cfg.settings, max_bands=cfg.colour)
    return detect(bands[cfg.detect], s=cfg.settings)


def measure(cfg: Config, name: str) -> Measured:
    """Detect every segment in a field or tile and measure it in every band."""
    boxes = _boxes(cfg, name)
    bands = {
        b: read_band(cfg.band_path(name, b), cfg.hdu, boxes.get(b)) for b in cfg.bands
    }
    all_seg, segmap = _run_detect(cfg, bands)
    strong, centres = strong_segments(
        all_seg, segmap, bands[cfg.ref_band()], s=cfg.settings
    )
    core = cfg.core(name)
    origin = (boxes[cfg.ref_band()][0], boxes[cfg.ref_band()][2]) if boxes else (0, 0)
    own = _own(all_seg, bands[cfg.ref_band()], core=core, origin=origin)
    if not own.any():
        msg = "Every source here is centred in a neighbouring tile."
        raise NoData(msg)
    all_seg["field"] = name
    noise, factors = _measure_bands(
        cfg,
        all_seg,
        bands,
        blank=np.column_stack(blank_sky(segmap, bands[cfg.ref_band()])),
    )
    return Measured(
        all_seg.loc[own].reset_index(drop=True),
        segmap,
        bands,
        noise,
        strong,
        centres,
        core,
        origin,
        all_seg,
        factors,
    )


def _on_strong(t: pd.DataFrame, det: Band, m: Measured) -> tuple[Bools, Bools]:
    # Return whether each source lies on a strong segment and whether it sits
    # clear of all their centres.
    x, y = det.pixels(t.ra.to_numpy(float), t.dec.to_numpy(float))
    ny, nx = m.segmap.shape
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    on = np.zeros(len(t), bool)
    on[inside] = m.strong[m.segmap[iy[inside], ix[inside]]]
    apart = (
        np.asarray(cKDTree(m.centres).query(np.c_[x, y])[0] * det.scale > RED_APART)
        if len(m.centres)
        else np.ones(len(t), bool)
    )
    return on, apart


def red_only(cfg: Config, name: str, m: Measured) -> pd.DataFrame:
    """Return F444W's segments that the detection band has not found already.

    A segment on a detection-band segment of S/N 10 counts as found unless it is
    a point well clear of every such segment's centre, because a star in a bright
    galaxy's outskirts is merged into the galaxy's segment.

    Returns:
        Measured F444W-only segments with labels offset past `compact.OFFSET`.

    Raises:
        ValueError: If detection-band segment labels reach `compact.OFFSET`.
    """
    red_name = cfg.settings.compact_bands[-1]
    if cfg.detect == red_name:
        return m.seg.iloc[:0].copy()
    existing = m.all_seg if m.all_seg is not None else m.seg
    if not existing.empty and int(existing.label.max()) >= compact.OFFSET:
        msg = f"{name}: detection labels reach {compact.OFFSET}."
        raise ValueError(msg)
    red = m.bands[red_name]
    t, redmap = detect(red, s=cfg.settings)
    det = m.bands[cfg.ref_band()]
    on, apart = _on_strong(t, det, m)
    keep = (~on | apart) & _own(t, det, core=m.core, origin=m.origin)
    t = pd.DataFrame(t.loc[keep].reset_index(drop=True))
    if t.empty:
        return m.seg.iloc[:0].copy()
    on = on[keep]
    t["label"] += compact.OFFSET
    t["parent"] += compact.OFFSET
    t["field"] = name
    blank = None if m.factors is not None else np.column_stack(blank_sky(redmap, red))
    for b in cfg.bands:
        photometry(
            t,
            m.bands[b],
            name=b,
            blank=blank,
            factors=None if m.factors is None else m.factors[b],
        )
    return pd.DataFrame(
        t.loc[~on | compact.red_point(t, s=cfg.settings)].reset_index(drop=True)
    )


def _margin_big(m: Measured, s: Settings) -> pd.DataFrame:
    # Return stamped-size segments in the tile's overlap margin so boundary
    # pieces see their parents.
    if m.core is None or m.all_seg is None:
        return m.seg.iloc[:0].copy()
    margin = m.all_seg.loc[~m.all_seg.label.isin(set(m.seg.label))]
    big = (
        (margin.area >= s.stamp_area)
        & (margin.sn > s.stamp_sn)
        & (margin.a_arcsec > s.stamp_a)
    )
    out = margin.loc[big.to_numpy()].reset_index(drop=True)
    out["half"] = np.maximum(MIN_HALF, HALF_PER_A * out.a_arcsec)
    return out


def _label_sky_map(name: str, frame: pd.DataFrame) -> dict[str, tuple[float, float]]:
    return {
        f"{name}:{int(lab)}": (float(ra), float(dec))
        for lab, ra, dec in zip(
            frame["label"].to_numpy(int),
            frame["ra"].to_numpy(float),
            frame["dec"].to_numpy(float),
            strict=True,
        )
    }


def _sky_moved(p0: tuple[float, float], p1: tuple[float, float]) -> bool:
    dra = ((p1[0] - p0[0] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(p0[1]))
    return float(np.hypot(dra, p1[1] - p0[1])) * 3600.0 > 0.3  # noqa: PLR2004 Match radius is 0.3 arcsec.


def _verdict_label(key: str) -> int | None:
    _, _, tail = key.rpartition(":")
    return int(tail) if tail.isdigit() else None


def _red_verdict_maps(
    cfg: Config, name: str, *, out: Path, m: Measured
) -> tuple[
    dict[str, tuple[float, float]],
    dict[str, tuple[float, float]],
    pd.DataFrame | None,
]:
    old_compact = out / compact.LIST
    if not old_compact.is_file():
        old_compact = out / f".{compact.LIST}.prev"
    if not old_compact.is_file():
        return {}, {}, None
    prior = pd.read_csv(old_compact, usecols=["label", "ra", "dec"])
    prior_red = prior.loc[prior["label"].to_numpy(int) >= compact.OFFSET]
    if prior_red.empty:
        return {}, {}, None
    old_map = _label_sky_map(name, prior_red)
    if not compact.has_bands(cfg):
        return old_map, {}, None
    try:
        new_red = red_only(cfg, name, m)
    except NoData:
        new_red = m.seg.iloc[:0]
    return old_map, _label_sky_map(name, new_red), new_red


def _check_verdict_positions(
    cfg: Config, name: str, *, out: Path, m: Measured
) -> pd.DataFrame | None:
    """Stop a recut if any saved verdict's FIELD:LABEL moved over 0.3 arcsec."""
    keys = [k for k in read_verdicts(cfg.out) if k.startswith(f"{name}:")]
    if not keys:
        return None
    old_map: dict[str, tuple[float, float]] = {}
    new_map: dict[str, tuple[float, float]] = {}
    old_seg = (
        out / "segments.csv"
        if (out / "segments.csv").is_file()
        else out / "objects.csv"
    )
    if not old_seg.is_file():
        msg = (
            f"{name} has {len(keys)} verdict(s) but no earlier cut to check them "
            "against. Move verdicts.csv aside or start a new run folder."
        )
        raise SystemExit(msg)
    old_map.update(
        _label_sky_map(name, pd.read_csv(old_seg, usecols=["label", "ra", "dec"]))
    )
    new_map.update(_label_sky_map(name, m.seg))
    pre_red: pd.DataFrame | None = None
    if any(
        (lab := _verdict_label(k)) is not None and lab >= compact.OFFSET for k in keys
    ):
        old_red, new_red_map, pre_red = _red_verdict_maps(cfg, name, out=out, m=m)
        old_map.update(old_red)
        new_map.update(new_red_map)
    moved = [
        k
        for k in keys
        if k in old_map and (k not in new_map or _sky_moved(old_map[k], new_map[k]))
    ]
    if moved:
        sample = ", ".join(moved[:5])
        msg = (
            f"Recutting {name} would renumber {len(moved)} verdicted object(s) "
            f"({sample}). Move verdicts.csv aside or start a new run folder."
        )
        raise SystemExit(msg)
    return pre_red


def _clear_field_markers(out: Path) -> None:
    # Keep the old compact list aside until cut_compact finishes so an
    # interrupted redo still guards red-only verdicts on retry.
    if (out / compact.LIST).is_file():
        (out / compact.LIST).replace(out / f".{compact.LIST}.prev")
    for marker in ("stamps.npy", "patch_ood.npy"):
        (out / marker).unlink(missing_ok=True)
    # Embeddings of the stamps these replace would be paired with the wrong objects.
    for old in out.glob("embeddings*.npy"):
        old.unlink()


def _stamp_mask(seg: pd.DataFrame, s: Settings) -> pd.Series:
    return (
        (seg.area >= s.stamp_area) & (seg.sn > s.stamp_sn) & (seg.a_arcsec > s.stamp_a)
    )


def cut_objects(
    cfg: Config, name: str, m: Measured, *, lone: pd.DataFrame
) -> pd.DataFrame:
    """Cut, flag and write one field's stamped objects."""
    seg, bands = m.seg, m.bands
    s = cfg.settings
    big = _stamp_mask(seg, s)
    t = seg.loc[big.to_numpy()].reset_index(drop=True)
    t["half"] = np.maximum(MIN_HALF, HALF_PER_A * t.a_arcsec)
    cut, ok = stamps(t, [bands[b] for b in cfg.colour])
    t, cut = t.loc[ok].reset_index(drop=True), cut[ok]
    all_seg = m.all_seg if m.all_seg is not None else seg
    gaia = gaia_stars(cfg, name, all_seg)
    extra = _margin_big(m, s)
    extra = extra.loc[extra.parent.isin(set(t.parent))]
    both = pd.concat([t, extra], ignore_index=True) if len(extra) else t
    flags(both, bands, cfg=cfg, gaia=gaia, lone=lone)
    t = both.iloc[: len(t)].reset_index(drop=True) if len(extra) else both
    t["flag_outshone"] = outshone(cut)
    t["flags_version"] = OBJECT_VERSION
    out = cfg.out / "fields" / name
    _clear_field_markers(out)
    with written(out / "segments.csv") as tmp:
        seg.to_csv(tmp, index=False)
    with written(out / "objects.csv") as tmp:
        t.to_csv(tmp, index=False)
    with written(out / "noise.json") as tmp:
        tmp.write_text(json.dumps(m.noise), encoding="utf-8")
    describe(out, bands[cfg.colour[1]], cfg.colour)
    # Write stamps.npy last because a field with stamps.npy counts as cut.
    with written(out / "stamps.npy") as tmp:
        np.save(tmp, cut)
    return t


def cut_compact(
    cfg: Config, name: str, m: Measured, *, objects: pd.DataFrame, lone: pd.DataFrame
) -> pd.DataFrame:
    """Flag and write one field's compact candidates."""
    if m.red is not None:
        small = pd.concat([m.seg, m.red], ignore_index=True)
    else:
        try:
            small = pd.concat([m.seg, red_only(cfg, name, m)], ignore_index=True)
        except NoData:
            small = m.seg
    small = small.loc[compact.is_candidate(small, s=cfg.settings)].reset_index(
        drop=True
    )
    all_seg = m.all_seg if m.all_seg is not None else m.seg
    gaia = gaia_stars(cfg, name, all_seg)
    margin = _margin_big(m, cfg.settings)
    all_objects = (
        pd.concat([objects, margin], ignore_index=True) if len(margin) else objects
    )
    compact.compact_flags(
        small,
        m.bands,
        cfg=cfg,
        objects=all_objects,
        segments=all_seg,
        gaia=gaia,
        lone=lone,
    )
    small["flags_version"] = COMPACT_VERSION
    field_out = cfg.out / "fields" / name
    with written(field_out / compact.LIST) as tmp:
        small.to_csv(tmp, index=False)
    (field_out / f".{compact.LIST}.prev").unlink(missing_ok=True)
    return small


def _unflagged(t: pd.DataFrame, s: Settings) -> int:
    return int((~s.flagged(t)).sum())


def _clear_empty_tile(out: Path) -> None:
    _clear_field_markers(out)
    for stale in (
        "objects.csv",
        "segments.csv",
        "noise.json",
        "field.png",
        "field.json",
        compact.LIST,
        f".{compact.LIST}.prev",
    ):
        (out / stale).unlink(missing_ok=True)


def cut_field(cfg: Config, name: str, *, redo: bool = False) -> str:
    """Detect, measure, flag and cut one field into the run folder."""
    # A field already cut keeps its stamps, so its embeddings stay good.
    out = cfg.out / "fields" / name
    try:
        m = measure(cfg, name)
    except NoData as err:
        if split_tile(name)[1] is None:
            msg = f"{name}: {err}"
            raise SystemExit(msg) from err
        verdicted = [k for k in read_verdicts(cfg.out) if k.startswith(f"{name}:")]
        if verdicted:
            sample = ", ".join(verdicted[:5])
            msg = (
                f"Recutting {name} would orphan {len(verdicted)} verdicted object(s) "
                f"({sample}). Move verdicts.csv aside or start a new run folder."
            )
            raise SystemExit(msg) from err
        out.mkdir(parents=True, exist_ok=True)
        _clear_empty_tile(out)
        (out / EMPTY).touch()
        return f"{name}: left out at the mosaic's edge. {err}"
    out.mkdir(parents=True, exist_ok=True)
    # A square left out on an earlier cut counts again once it measures.
    (out / EMPTY).unlink(missing_ok=True)
    m.red = _check_verdict_positions(cfg, name, out=out, m=m)
    lone = blobs(m.bands, cfg.bands)
    if redo or not (out / "stamps.npy").exists():
        t = cut_objects(cfg, name, m, lone=lone)
        dropped = max(0, int(_stamp_mask(m.seg, cfg.settings).sum()) - len(t))
        note = f" ({dropped} dropped near edge/blank)" if dropped else ""
    else:
        t, note = pd.read_csv(out / "objects.csv", dtype={"field": str}), ""
    said = f"{name}: {len(m.seg)} segments, {len(t)} with stamps{note}"
    said += f", {_unflagged(t, cfg.settings)} unflagged"
    if not compact.has_bands(cfg):
        return said
    small = cut_compact(cfg, name, m, objects=t, lone=lone)
    return f"{said}, {len(small)} compact, {_unflagged(small, cfg.settings)} unflagged"


def _pixels(cfg: Config, name: str) -> int:
    # A mosaic that cannot be read fails as its own field once it is cut.
    try:
        return cfg.pixels(name)
    except (OSError, KeyError, IndexError):
        return 0


def fitting_workers(cfg: Config, names: list[str]) -> int:
    """Return how many fields to cut at once with a core in four and half memory."""
    if len(names) <= 1:
        return 1
    need = BYTES_PER_PIXEL * max(1, *(_pixels(cfg, n) for n in names))
    fit = int(memory_size() / 2 // need)
    return max(1, min(len(names), (os.cpu_count() or 1) // 4, fit))


def _watch_parent() -> None:
    """Exit if the parent dies.

    Windows leaves pool workers behind on hard kills.
    """
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch() -> None:
        wait_sentinels([parent.sentinel])
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


TILE_STAMP = "tile_size.txt"
CUT_STAMP = "cut_config.json"


def _file_digest(path: Path | None) -> str | None:
    if path is None:
        return None
    if not path.is_file():
        return f"missing:{path.name}"
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _cut_signature(cfg: Config) -> dict[str, Any]:
    """Return a JSON-normalised snapshot of config keys that change cut outputs."""
    settings = {k: v for k, v in asdict(cfg.settings).items() if k != "skip"}
    gaia_val: bool | str | None = (
        cfg.gaia if isinstance(cfg.gaia, bool) else _file_digest(cfg.gaia)
    )
    raw = {
        "tile": cfg.tile,
        "detect": cfg.detect,
        "pattern": Path(cfg.pattern).name,
        "bands": list(cfg.bands),
        "colour": list(cfg.colour),
        "hdu": cfg.hdu,
        "roll": list(cfg.roll),
        "gaia": gaia_val,
        "stars": _file_digest(cfg.stars),
        "settings": settings,
    }
    return dict(json.loads(json.dumps(raw)))


def _read_cut_stamp(cfg: Config) -> dict[str, Any] | None:
    cut_stamp = cfg.out / CUT_STAMP
    if not cut_stamp.is_file():
        return None
    try:
        saved = json.loads(cut_stamp.read_text(encoding="utf-8"))
    except (ValueError, OSError) as err:
        msg = (
            f"Run folder {cfg.out} has an unreadable {CUT_STAMP}. "
            f"Re-run cut with --redo or use a fresh out folder."
        )
        raise SystemExit(msg) from err
    if not isinstance(saved, dict):
        msg = (
            f"Run folder {cfg.out} has an unreadable {CUT_STAMP}. "
            f"Re-run cut with --redo or use a fresh out folder."
        )
        raise SystemExit(msg)
    return saved


def _check_cut_stamp(cfg: Config) -> None:
    saved_cfg = _read_cut_stamp(cfg)
    if saved_cfg is None:
        return
    cur_cfg = _cut_signature(cfg)
    changed = sorted(
        k for k in set(saved_cfg) | set(cur_cfg) if saved_cfg.get(k) != cur_cfg.get(k)
    )
    if changed:
        keys = ", ".join(changed)
        msg = (
            f"Run folder {cfg.out} was cut with different {keys}. "
            f"Re-run cut with --redo or use a fresh out folder."
        )
        raise SystemExit(msg)


def _has_cut_fields(cfg: Config) -> bool:
    root = cfg.out / "fields"
    if not root.is_dir():
        return False
    return any(
        f.is_dir() and ((f / "stamps.npy").is_file() or (f / EMPTY).is_file())
        for f in root.iterdir()
    )


def _check_stale_tiles(cfg: Config, expected: list[str], *, redo: bool = False) -> None:
    root = cfg.out / "fields"
    if not root.is_dir():
        return
    dirs = [f for f in root.iterdir() if f.is_dir()]
    if not dirs:
        return
    stamp = cfg.out / TILE_STAMP
    if stamp.is_file():
        saved = int(stamp.read_text(encoding="utf-8").strip())
        if saved != cfg.tile:
            msg = (
                f"Run folder {cfg.out} was cut with tile: {saved}, not {cfg.tile}. "
                f"Use a fresh out folder, or move verdicts.csv aside before "
                f"removing {root}."
            )
            raise SystemExit(msg)
    mosaics = set(cfg.mosaics())
    if cfg.tile:
        mosaics -= set(expected)
    want = set(expected)
    stale = sorted(
        f.name for f in dirs if split_tile(f.name)[0] in mosaics and f.name not in want
    )
    if stale:
        shown = ", ".join(stale[:5])
        msg = (
            f"Stale field/tile folder(s) from an earlier grid sit in {root}: "
            f"{shown}. Remove them or use a fresh out folder."
        )
        raise SystemExit(msg)
    if not redo and _has_cut_fields(cfg):
        _check_cut_stamp(cfg)


def _prepare_cut_dir(cfg: Config, *, redo: bool = False) -> None:
    cfg.out.mkdir(parents=True, exist_ok=True)
    with written(cfg.out / TILE_STAMP) as tmp:
        tmp.write_text(f"{cfg.tile}\n", encoding="utf-8")
    if redo or (cfg.out / CUT_STAMP).is_file() or not _has_cut_fields(cfg):
        with written(cfg.out / CUT_STAMP) as tmp:
            tmp.write_text(
                json.dumps(_cut_signature(cfg), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    else:
        print(
            f"note: {cfg.out} has older cut fields without {CUT_STAMP}; "
            f"re-run with --redo to stamp its config",
            flush=True,
        )


def _cut_stamp_changed(cfg: Config) -> bool:
    try:
        saved_cfg = _read_cut_stamp(cfg)
    except SystemExit:
        return True
    return saved_cfg is None or saved_cfg != _cut_signature(cfg)


def _pending_fields(
    cfg: Config, expected: list[str], want: list[str], *, redo: bool
) -> list[tuple[str, bool]]:
    if redo:
        root = cfg.out / "fields"
        if root.is_dir():
            targets = (
                [d for d in root.iterdir() if d.is_dir()]
                if _cut_stamp_changed(cfg)
                else [root / n for n in expected if (root / n).is_dir()]
            )
            for fdir in targets:
                (fdir / REDO_MARKER).touch()
    pending: list[tuple[str, bool]] = []
    for name in expected:
        fdir = cfg.out / "fields" / name
        needs_redo = redo or (fdir / REDO_MARKER).exists()
        done = (fdir / EMPTY).exists() or all((fdir / f).exists() for f in want)
        if needs_redo or not done:
            pending.append((name, needs_redo))
    return pending


def _prefetch_gaia(cfg: Config, waiting: list[tuple[str, bool]]) -> None:
    """Fetch each mosaic's Gaia cache once in the parent before cutting fields."""
    if cfg.gaia is not True:
        return
    mosaics = sorted({split_tile(name)[0] for name, _ in waiting})
    tiled = {
        split_tile(name)[0] for name, _ in waiting if split_tile(name)[1] is not None
    }
    for mosaic in mosaics:
        cache = cfg.out / "gaia" / f"{mosaic}.csv"
        trunc = cfg.out / "gaia" / f"{mosaic}.truncated"
        if (
            cache.exists()
            or (mosaic in tiled and trunc.exists())
            or not cfg.band_path(mosaic, cfg.ref_band()).is_file()
        ):
            continue
        try:
            _fetch_gaia_cached(cfg, mosaic, _mosaic_cone(cfg, mosaic))
        except _GaiaTruncated:
            if mosaic in tiled:
                # Record truncation so tiled workers fall back to per-tile cones.
                (cfg.out / "gaia").mkdir(parents=True, exist_ok=True)
                trunc.touch()
        except (OSError, KeyError, IndexError, ValueError, TypeError):
            # Network outages fail fast, while unreadable mosaics fall back per field.
            continue


def _run_pool_jobs(
    cfg: Config,
    waiting: list[tuple[str, bool]],
    *,
    workers: int,
    said: Callable[[str, Callable[[], str]], None],
) -> None:
    print(f"cutting {len(waiting)} fields, {workers} at a time", flush=True)
    pool = ProcessPoolExecutor(workers, initializer=_watch_parent)
    try:
        jobs = {
            pool.submit(cut_field, cfg, name, redo=do_redo): name
            for name, do_redo in waiting
        }
        for job in as_completed(jobs):
            said(jobs[job], job.result)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        for child in multiprocessing.active_children():
            child.terminate()
        raise
    else:
        pool.shutdown(wait=True)


def _run_cut_jobs(
    cfg: Config, waiting: list[tuple[str, bool]], workers: int
) -> list[str]:
    failed: list[str] = []

    def said(name: str, job: Callable[[], str]) -> None:
        try:
            print(job(), flush=True)
        except SystemExit as err:
            failed.append(f"{name}: {err}")
        except Exception as err:  # noqa: BLE001 printed whole and named at the end
            traceback.print_exception(err)
            failed.append(f"{name}: {err}")
        else:
            (cfg.out / "fields" / name / REDO_MARKER).unlink(missing_ok=True)

    _prefetch_gaia(cfg, waiting)
    if workers <= 1:
        for name, do_redo in waiting:
            said(name, partial(cut_field, cfg, name, redo=do_redo))
    else:
        _run_pool_jobs(cfg, waiting, workers=workers, said=said)
    return failed


def main(cfg: Config, argv: list[str]) -> int:
    """Cut every field that has not been cut yet."""
    p = argparse.ArgumentParser(prog="jwst-peculiar cut CONFIG")
    p.add_argument("--redo", action="store_true", help="cut fields already cut again")
    p.add_argument(
        "--workers",
        type=int,
        default=0,
        help="fields to cut at once (each needs the memory check gives, and the"
        " default is as many as fit in half this machine's memory)",
    )
    a = p.parse_args(argv)
    want = ["stamps.npy", compact.LIST] if compact.has_bands(cfg) else ["stamps.npy"]
    expected = cfg.field_names()
    _check_stale_tiles(cfg, expected, redo=a.redo)
    waiting = _pending_fields(cfg, expected, want, redo=a.redo)
    _prepare_cut_dir(cfg, redo=a.redo)
    workers = a.workers or fitting_workers(cfg, [name for name, _ in waiting])
    failed = _run_cut_jobs(cfg, waiting, workers)
    if failed:
        msg = "These failed, and the rest are cut. Cut again to retry just these.\n"
        raise SystemExit(msg + "\n".join(failed))
    return 0
