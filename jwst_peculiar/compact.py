"""Rank compact sources that are too small for a stamp by how rare they look.

`cut` writes each field's candidates and their `flag_*` tests to compact.csv.
`compact` then ranks the unflagged candidates under a Gaussian mixture averaged
over three seeds and drops what the config's artefact models call artefacts.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any
import warnings

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
import astropy.units as u
import numpy as np
import pandas as pd
from photutils.aperture import CircularAperture, aperture_photometry
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from jwst_peculiar.axes import fit_xd_gmm, score_xd_gmm
from jwst_peculiar.config import (
    COMPACT_TESTS,
    COMPACT_VERSION,
    Settings,
    current,
    model_file,
    read_config,
    sky_wcs,
    split_tile,
    to_mjy_sr,
    written,
)
from jwst_peculiar.flags import (
    DETECTED,
    MIN_BANDS,
    box_max,
    known_stars,
    mid_sky,
    on_spikes,
    sky_xy,
)
from jwst_peculiar.rank import Sky
from jwst_peculiar.verdicts import read_verdicts

if TYPE_CHECKING:
    import numpy.typing as npt

    from jwst_peculiar.config import Config, FitsHDUList
    from jwst_peculiar.cut import Band

    Floats = npt.NDArray[np.float64]
    Bools = npt.NDArray[np.bool_]

DEFAULT = Settings()
# The reddest band's own detections receive labels past this offset, clear of
# the detection band's labels.
OFFSET = 1_000_000
# These thresholds define one_band and the faint red candidate it lets through.
PEAK_SN, PEAK_FLOOR, PEAK_SHARE = 10.0, 4.0, 20.0
RED_SEEN, RED_CENTRED = 2.0, 0.3
# In blue, the fourth band is no more than 0.3 magnitudes brighter than the
# third because a cool star is about flat there, and the first band sees it at
# S/N 3. A brown dwarf is far brighter in the fourth band, and a dropout is not
# seen in the first.
BLUE_RISE, BLUE_SEEN = 10**-0.12, 3.0
SHARP_SIG, SHARP_FLOOR = 3.0, 5.0
# The star limits come from bright Gaia stars, and fainter point sources on the
# same mosaic run up to about 0.03 sharper. Without this scatter in the error,
# every point source past S/N 300 reads as sharper than any star.
SHARP_SCATTER = 0.015
# sharp also checks the 0.05" over 0.1" flux ratio in both long bands. Stars and
# little red dots stay between 0.22 and 0.50, a pixel-sharp dot reaches 0.67 or
# more, and a point between a moving source's dots falls under 0.15.
CORE_LOW, CORE_TOP = 0.15, 0.6
SEEN, UNSEEN = 5.0, 2.0
DARK_SEEN, DARK = 3.0, 1.0
# These radii and ratios configure listed_star, and gaia uses the 0.3" radius too.
POINT, HALO_REACH, HALO_RATIO = 0.3, 2.0, 20.0
# These thresholds match a segment concentrated like a star, which holds for 97%
# of COSMOS-Web's bright listed stars.
POINT_SN, POINT_F150W, POINT_F277W = 100.0, 0.75, (0.5, 0.8)
# This concentration threshold identifies a red point, which holds for 95% of
# PRIMER-COSMOS's 1,020 point sources in the reddest band.
RED_POINT = 0.55
NEG_SIG, APERTURE, BLOCK = 5.0, 0.25, 1.5
# A lone peak under this share of a candidate's own peak is its PSF ring, which
# in F444W is about 1% of the peak and shows in no other band of a red point.
RING = 0.05
# This is the aperture radius that every band has.
INNER = 0.1
# These constants configure line, where a median of n pixels has 1.2533 times
# the noise of their mean.
LINE_IN, LINE_OUT, LINE_SIDE = 0.4, 1.5, 0.25
LINE_SIG, LINE_SHARE, MEDIAN_NOISE = 4.0, 0.2, 1.2533
# row checks for 4-sigma peaks 0.2" to 1.2" out that are evenly spaced to within
# 0.1" because peaks sit on pixels.
ROW_SIG, ROW_SAME, ROW_IN, ROW_OUT = 4.0, 0.12, 0.2, 1.2
ROW_LIKE, ROW_TOL = 3.0, 0.1
COMPONENTS, FITS = 20, 3
LIST, STAMPS = "compact.csv", "compact_stamps.npy"
# Each listed candidate's stamp is 2.4" across at twice 112 pixels.
TILE, CUTOUT = 112, 2.4
# The artefact models score this many candidates for each one listed because on
# the six surveys they were judged on they dropped up to 70% of the top 100, and
# the 100th kept candidate sat at 345.
DEPTH = 4
# An snr tile's panels run from 0 to 100 sigma.
SNR_TOP = 100.0
# In cold_point, a brown dwarf near 400 K shows in the reddest band alone, so
# one_band and pixel take it for a hot pixel. Its S/N, dark short bands, and
# shape there match the range that 98% of dwarfs planted at F444W 24 to 27 fall
# into. The brightest segment from 0.15" to 1.5" out may give it up to 4 times
# its own 0.1" flux over distance squared in arcsec, which drops 8% of the
# planted dwarfs it would rescue and 10 of the 13 real ones on PRIMER-COSMOS
# graded as junk.
COLD_SN, COLD_DARK = 8.0, 2.0
COLD_CORE, COLD_INNER = (0.31, 0.41), (0.5, 0.8)
COLD_SELF, COLD_REACH, COLD_LIGHT = 0.15, 1.5, 4.0
# These astrophysical soft flags route into sidecar lists instead of silent drops.
SOFT_LANES: dict[str, str] = {
    "blue": "flag_blue",
    "single_band": "flag_one_band",
    "vshape": "flag_dark_middle",
    "movers": "flag_row",
    "blends": "flag_piece",
}


def soft_lane_mask(t: pd.DataFrame, lane: str, *, skip: tuple[str, ...] = ()) -> Bools:
    """Select rows failing only the soft flag for `lane` and no other active flag."""
    if lane not in SOFT_LANES:
        msg = f"Unknown soft lane {lane!r}. Choose from {sorted(SOFT_LANES)}."
        raise ValueError(msg)
    target = SOFT_LANES[lane]
    skipped = {f"flag_{k}" for k in skip}
    if target not in t.columns or target in skipped or t.empty:
        return np.zeros(len(t), bool)
    want = t[target].to_numpy(bool)
    other_cols = [
        c
        for c in t.columns
        if c.startswith("flag_") and c != target and c not in skipped
    ]
    other_fail = (
        t[other_cols].to_numpy(bool).any(axis=1)
        if other_cols
        else np.zeros(len(t), bool)
    )
    return np.asarray(want & ~other_fail, bool)


def has_bands(cfg: Config) -> bool:
    """Return whether the run has every band the compact tests are written for."""
    return all(b in cfg.bands for b in cfg.settings.compact_bands)


def is_candidate(t: pd.DataFrame, *, s: Settings = DEFAULT) -> Bools:
    """Return which segments are compact or unstamped faint-resolved candidates."""
    a, area = t.a_arcsec.to_numpy(float), t.area.to_numpy(float)
    sn = t.sn.to_numpy(float)
    small = (a <= s.compact_a) | (area < s.compact_area)
    # Detection-image segments missed by `cut`'s stamp rule join from
    # S/N >= compact_sn. The reddest band's own finds stay gated on being small
    # or a red point.
    red = t.label.to_numpy(int) >= OFFSET
    stamped = (area >= s.stamp_area) & (sn > s.stamp_sn) & (a > s.stamp_a)
    small |= (~red & ~stamped) | (red & red_point(t, s=s))
    return np.asarray(small & (sn >= s.compact_sn), bool)


def _concentration(t: pd.DataFrame, b: str) -> Floats:
    f10, f25 = t[f"f_{b}_10"].to_numpy(float), t[f"f_{b}_25"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where((f10 > 0) & (f25 > 0), f10 / f25, np.nan), float)


def red_point(t: pd.DataFrame, *, s: Settings = DEFAULT) -> Bools:
    """Return which segments are as concentrated as a star in the reddest band."""
    c = _concentration(t, s.compact_bands[-1])
    return np.asarray((c >= RED_POINT) & (c <= 1), bool)


def _snr(t: pd.DataFrame, band: str) -> Floats:
    f, e = t[f"f_{band}_10"].to_numpy(float), t[f"e_{band}_10"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(e > 0, f / e, np.nan), float)


def blue(t: pd.DataFrame, *, s: Settings = DEFAULT) -> Bools:
    """Return which candidates are brightest in the short bands, as a faint star is."""
    b = s.compact_bands
    f150, f277, f444 = (t[f"f_{band}_10"].to_numpy(float) for band in b[1:])
    # Compare by multiplying because a band that scattered under zero is still
    # the fainter one.
    falls = (f150 > np.maximum(f277, 0)) & ((f277 > BLUE_RISE * f444) | (f444 <= 0))
    return np.asarray(falls & (_snr(t, b[0]) >= BLUE_SEEN), bool)


def faint_red(t: pd.DataFrame, *, s: Settings = DEFAULT) -> Bools:
    """Return which candidates peak in the reddest band and show in the next."""
    z = np.column_stack([_snr(t, b) for b in s.compact_bands])
    zf = np.where(np.isfinite(z), z, -np.inf)
    nxt = s.compact_bands[2]
    inner, outer = t[f"f_{nxt}_10"].to_numpy(float), t[f"f_{nxt}_25"].to_numpy(float)
    centred = inner >= RED_CENTRED * outer
    return np.asarray(
        np.isfinite(z[:, -1])
        & (zf.argmax(axis=1) == len(s.compact_bands) - 1)
        & (z[:, 2] >= RED_SEEN)
        & centred,
        bool,
    )


def one_band(t: pd.DataFrame, *, s: Settings = DEFAULT) -> Bools:
    """Return which candidates show in only one band, or are a one-band peak."""
    z = np.column_stack([_snr(t, b) for b in s.compact_bands])
    zf = np.where(np.isfinite(z), z, -np.inf)
    red = faint_red(t, s=s)
    top, rest = zf.max(axis=1), np.sort(zf, axis=1)[:, -2]
    peak = (top >= PEAK_SN) & (rest < np.maximum(PEAK_FLOOR, top / PEAK_SHARE)) & ~red
    seen = (z >= DETECTED).sum(axis=1) + (red & (z[:, 2] < DETECTED))
    return np.asarray((seen < MIN_BANDS) | peak, bool)


def _sharpness(t: pd.DataFrame, b: str, top: float) -> tuple[Floats, Floats, Bools]:
    # Return how far the 0.1" over 0.25" flux ratio sits above a star's, its
    # measured error, and where that counts.
    f1, f2 = t[f"f_{b}_10"].to_numpy(float), t[f"f_{b}_25"].to_numpy(float)
    e1, e2 = t[f"e_{b}_10"].to_numpy(float), t[f"e_{b}_25"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        # The inner aperture and the ring around it have independent noise.
        ring, e_ring = f2 - f1, np.sqrt(np.maximum(e2**2 - e1**2, 0))
        err = np.sqrt(ring**2 * e1**2 + f1**2 * e_ring**2) / f2**2
        ok = (f1 / e1 >= SHARP_FLOOR) & (f2 > 0) & (err > 0)
        return np.where(ok, f1 / f2 - top, 0.0), np.where(ok, err, 0.0), ok


def _combined(over: Floats, err: Floats, ok: Bools) -> Floats:
    # The scatter is one offset shared by every band, so it does not average down.
    spread = np.hypot(np.sqrt((err**2).sum(axis=0)), ok.sum(axis=0) * SHARP_SCATTER)
    return np.asarray(over.sum(axis=0) / np.maximum(spread, SHARP_SCATTER), float)


def sharp(t: pd.DataFrame, *, s: Settings = DEFAULT) -> Bools:
    """Return which candidates have their light gathered unlike any star's."""
    pairs = zip(s.compact_bands, s.psf_sharpest, strict=True)
    got = [_sharpness(t, b, top) for b, top in pairs]
    over, err = np.array([g[0] for g in got]), np.array([g[1] for g in got])
    z = over / np.hypot(err, SHARP_SCATTER)
    combined = _combined(over, err, np.array([g[2] for g in got]))
    high, low = np.ones(len(t), bool), np.ones(len(t), bool)
    for b in s.compact_bands[2:]:
        f05, f10 = t[f"f_{b}_05"].to_numpy(float), t[f"f_{b}_10"].to_numpy(float)
        seen = _snr(t, b) >= SHARP_FLOOR
        high &= seen & (f05 > CORE_TOP * f10)
        low &= seen & (f05 < CORE_LOW * f10)
    flux = (z.max(axis=0) > SHARP_SIG) | (combined > SHARP_SIG)
    return np.asarray(flux | high | low, bool)


def one_pair(t: pd.DataFrame, *, s: Settings = DEFAULT) -> Bools:
    """Return which candidates show in one exposure pair and not at all in the other."""
    z = {b: _snr(t, b) for b in s.compact_bands}
    a1, b1, a2, b2 = s.compact_bands
    first = (np.minimum(z[a1], z[a2]) >= SEEN) & (np.maximum(z[b1], z[b2]) < UNSEEN)
    second = (np.minimum(z[b1], z[b2]) >= SEEN) & (np.maximum(z[a1], z[a2]) < UNSEEN)
    return first | second


def dark_middle(t: pd.DataFrame, *, s: Settings = DEFAULT) -> Bools:
    """Return which candidates have a dark band between two bright ones."""
    z = np.array([_snr(t, b) for b in s.compact_bands])
    zf = np.where(np.isfinite(z), z, -np.inf)
    out = np.zeros(len(t), bool)
    for i in range(1, len(z) - 1):
        bluer, redder = zf[:i].max(axis=0), zf[i + 1 :].max(axis=0)
        out |= (z[i] < DARK) & (bluer >= DARK_SEEN) & (redder >= DARK_SEEN)
    return out


def _wing_light(t: pd.DataFrame, segments: pd.DataFrame, band: str) -> Floats:
    # Return the most light any segment from COLD_SELF to COLD_REACH out gives
    # each row in `band`, as its 0.25" flux over distance squared in arcsec.
    out = np.zeros(len(t))
    if not len(t) or not len(segments):
        return out
    mid = mid_sky(t)
    pts, at = sky_xy(segments.ra, segments.dec, mid), sky_xy(t.ra, t.dec, mid)
    flux = np.nan_to_num(segments[f"f_{band}_25"].to_numpy(float)).clip(0)
    for i, near in enumerate(cKDTree(pts).query_ball_point(at, COLD_REACH)):
        d = np.hypot(*(pts[near] - at[i]).T)
        far = d > COLD_SELF
        out[i] = (flux[near][far] / d[far] ** 2).max(initial=0.0)
    return out


def cold_point(
    t: pd.DataFrame, segments: pd.DataFrame, *, s: Settings = DEFAULT
) -> Bools:
    """Return which candidates look like a cold brown dwarf clear of anything bright."""
    b = s.compact_bands[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f05, f10, f25 = (t[f"f_{b}_{ap}"].to_numpy(float) for ap in ("05", "10", "25"))
        core, inner = f05 / f10, f10 / f25
    dark = np.maximum(_snr(t, s.compact_bands[0]), _snr(t, s.compact_bands[1]))
    ok = (_snr(t, b) >= COLD_SN) & (dark < COLD_DARK)
    ok &= (core >= COLD_CORE[0]) & (core <= COLD_CORE[1])
    ok &= (inner >= COLD_INNER[0]) & (inner <= COLD_INNER[1])
    rows = np.flatnonzero(ok)
    ok[rows] = _wing_light(t.iloc[rows], segments, b) <= COLD_LIGHT * f10[rows]
    return np.asarray(ok, bool)


def point_sources(segments: pd.DataFrame, *, s: Settings = DEFAULT) -> pd.DataFrame:
    """Return the bright segments as concentrated as a star in the middle two bands."""
    c150, c277 = (_concentration(segments, b) for b in s.compact_bands[1:3])
    keep = (segments.sn.to_numpy(float) >= POINT_SN) & (c150 >= POINT_F150W)
    keep &= (c150 <= 1) & (c277 >= POINT_F277W[0]) & (c277 <= POINT_F277W[1])
    return pd.DataFrame(segments.loc[keep, ["ra", "dec"]])


def listed_star(
    t: pd.DataFrame,
    stars: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    s: Settings = DEFAULT,
) -> Bools:
    """Return which candidates are a blue listed star or in a bright star's halo."""
    b = s.compact_bands
    out = np.zeros(len(t), bool)
    if not len(t):
        return out
    mid = mid_sky(t)
    txy = sky_xy(t.ra, t.dec, mid)
    if len(stars):
        d = cKDTree(sky_xy(stars.ra, stars.dec, mid)).query(txy)[0]
        blue = t[f"f_{b[1]}_25"].to_numpy(float) > t[f"f_{b[3]}_25"].to_numpy(float)
        out |= (d < POINT) & blue
    halo = pd.concat([stars[["ra", "dec"]], point_sources(segments, s=s)])
    if not len(halo) or not len(segments):
        return out
    sxy = sky_xy(halo.ra, halo.dec, mid)
    dseg, j = cKDTree(sky_xy(segments.ra, segments.dec, mid)).query(sxy)
    flux = np.where(dseg < POINT, segments[f"f_{b[2]}_25"].to_numpy(float)[j], np.nan)
    # Include the reddest band so pure-F444W dwarfs are not floored at zero in
    # F277W.
    mine = np.maximum(
        np.nan_to_num(t[f"f_{b[2]}_25"].to_numpy(float), nan=0.0).clip(0.0),
        np.nan_to_num(t[f"f_{b[3]}_25"].to_numpy(float), nan=0.0).clip(0.0),
    )
    for i, near in enumerate(cKDTree(sxy).query_ball_point(txy, HALO_REACH)):
        if mine[i] > 0:
            out[i] |= bool(np.any(flux[near] > HALO_RATIO * mine[i]))
    return out


def piece(t: pd.DataFrame, objects: pd.DataFrame) -> Bools:
    """Return which candidates are a piece of a stamped object's parent in its stamp."""
    out = np.zeros(len(t), bool)
    if not len(objects) or not len(t):
        return out
    mid = mid_sky(t)
    txy = sky_xy(t.ra, t.dec, mid)
    groups = objects.groupby("parent").indices
    oxy, half = sky_xy(objects.ra, objects.dec, mid), objects.half.to_numpy(float)
    for i, parent in enumerate(t.parent.to_numpy(int)):
        if parent in groups:
            k = groups[parent]
            d = np.abs(oxy[k] - txy[i])
            out[i] = bool(((d[:, 0] < half[k]) & (d[:, 1] < half[k])).any())
    return out


def _within(  # noqa: PLR0913 the floor is optional and keyword only
    t: pd.DataFrame,
    ra: Floats,
    dec: Floats,
    *,
    r: float,
    past: float = -1.0,
    floor: tuple[Floats, Floats] | None = None,
) -> Bools:
    # Return whether any of the points lies further than `past` and within `r`
    # of each row, and reaches that row's minimum when `floor` gives each
    # point's value and each row's least.
    out = np.zeros(len(t), bool)
    if not len(ra) or not len(t):
        return out
    mid = mid_sky(t)
    pts, rows = sky_xy(ra, dec, mid), sky_xy(t.ra, t.dec, mid)
    for i, near in enumerate(cKDTree(pts).query_ball_point(rows, r)):
        if near:
            ok = np.hypot(*(pts[near] - rows[i]).T) > past
            if floor is not None:
                ok &= floor[0][near] >= floor[1][i]
            out[i] = bool(ok.any())
    return out


def _neg_near(t: pd.DataFrame, band: Band, near: float) -> Bools:
    neg = ((band.data < -NEG_SIG * band.rms) & (band.rms > 0)).astype(np.float32)
    if not len(t) or not neg.any():
        return np.zeros(len(t), bool)
    xy = np.column_stack(band.pixels(t.ra.to_numpy(float), t.dec.to_numpy(float)))
    hit = aperture_photometry(neg, CircularAperture(xy, near / band.scale))[
        "aperture_sum"
    ]
    return np.asarray(np.asarray(hit, float) > 0, bool)


def bad_pixel(
    t: pd.DataFrame,
    bands: dict[str, Band],
    lone: pd.DataFrame,
    *,
    s: Settings = DEFAULT,
) -> Bools:
    """Return which candidates have a pixel 5 sigma under the sky or a lone peak."""
    out = np.zeros(len(t), bool)
    red = faint_red(t, s=s)
    for i, b in enumerate(s.compact_bands):
        band = bands[b]
        reach = APERTURE + BLOCK * band.scale
        # The ranking reads only the 0.1" flux of the two shorter bands.
        near = (APERTURE if i >= 2 else INNER) + BLOCK * band.scale  # noqa: PLR2004 the two longer bands
        out |= _neg_near(t, band, near)
        hit = _lone_near(t, band, lone.loc[lone.band == b], reach=reach)
        if i == 3:  # noqa: PLR2004 the reddest band
            # A faint red source's own peak shows in the reddest band alone.
            hit &= ~red | _lone_near(
                t, band, lone.loc[lone.band == b], reach=reach, past=INNER
            )
        out |= hit
    return out


def _lone_near(
    t: pd.DataFrame, band: Band, lone: pd.DataFrame, *, reach: float, past: float = -1.0
) -> Bools:
    # Return whether a lone peak brighter than the row's own PSF ring lies
    # within `reach`.
    x, y = band.pixels(t.ra.to_numpy(float), t.dec.to_numpy(float))
    own = box_max(band, np.rint(x).astype(int), np.rint(y).astype(int))
    ra, dec = lone.ra.to_numpy(float), lone.dec.to_numpy(float)
    floor = (lone.peak.to_numpy(float), RING * own)
    return _within(t, ra, dec, r=reach, past=past, floor=floor)


def near_edge(
    t: pd.DataFrame, bands: dict[str, Band], *, s: Settings = DEFAULT
) -> Bools:
    """Return which candidates have uncovered sky within `edge` in any band."""
    out = np.zeros(len(t), bool)
    for b in s.compact_bands:
        band = bands[b]
        off = (~np.isfinite(band.raw) | (band.raw == 0)).astype(np.float32)
        xy = np.column_stack(band.pixels(t.ra.to_numpy(float), t.dec.to_numpy(float)))
        r = s.edge / band.scale
        ny, nx = off.shape
        inside = (xy - r >= 0).all(axis=1) & (xy[:, 0] + r < nx) & (xy[:, 1] + r < ny)
        hit = aperture_photometry(off, CircularAperture(xy, r))["aperture_sum"]
        out |= ~inside | ~(np.asarray(hit, float) == 0)
    return out


def _medians(band: Band, x: Floats, y: Floats) -> Floats:
    # Return the median along each row of sample points, or NaN off the image.
    ny, nx = band.data.shape
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    v = band.data[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.asarray(np.nanmedian(np.where(inside, v, np.nan), axis=-1), float)


def _brightest_line(band: Band, x: Floats, y: Floats, *, r: Floats) -> Floats:
    # Return each candidate's brightest line through it, minus the brighter of
    # its two sides.
    th = np.arange(0, np.pi, 1 / r[-1])[:, None]
    rx, ry = np.cos(th) * r, np.sin(th) * r
    sx, sy = -np.sin(th) * LINE_SIDE / band.scale, np.cos(th) * LINE_SIDE / band.scale
    xb, yb = x[:, None, None], y[:, None, None]
    arms = []
    for sign in (1, -1):
        mid = _medians(band, xb + sign * rx, yb + sign * ry)
        left = _medians(band, xb + sign * rx + sx, yb + sign * ry + sy)
        right = _medians(band, xb + sign * rx - sx, yb + sign * ry - sy)
        arms.append(mid - np.fmax(left, right))
    line = np.minimum(*arms)
    return np.asarray(np.max(np.where(np.isfinite(line), line, -np.inf), axis=1), float)


def _on_line(band: Band, x: Floats, y: Floats) -> Bools:
    # Sample arms 1 pixel apart and angles 1 pixel apart at their end.
    r = np.arange(LINE_IN / band.scale, LINE_OUT / band.scale)
    best = _brightest_line(band, x, y, r=r)
    ny, nx = band.data.shape
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    cx, cy = np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1)
    rms = np.where(inside, band.rms[cy, cx], np.nan)
    noise = MEDIAN_NOISE * np.sqrt(2) * rms / np.sqrt(len(r))
    # Pixels off the image are NaN, so a band that misses the candidate never flags it.
    centre = np.maximum(np.where(inside, band.data[cy, cx], np.nan), rms)
    return np.asarray(
        inside & (best > LINE_SIG * noise) & (best > LINE_SHARE * centre), bool
    )


def on_line(t: pd.DataFrame, bands: dict[str, Band], batch: int = 200) -> Bools:
    """Return which candidates sit on a thin straight line in any band."""
    out = np.zeros(len(t), bool)
    ra, dec = t.ra.to_numpy(float), t.dec.to_numpy(float)
    for band in bands.values():
        x, y = band.pixels(ra, dec)
        for s in range(0, len(t), batch):
            out[s : s + batch] |= _on_line(band, x[s : s + batch], y[s : s + batch])
    return out


def _evenness(pts: Floats, sig: Floats) -> float:
    # Return how many arcsec the peak nearest the centre and two like peaks sit
    # off an evenly spaced row.
    r = np.asarray(np.hypot(*pts.T), dtype=float)
    if not len(r) or r.min() > ROW_SAME:
        return np.inf
    c = int(np.argmin(r))
    like = (r >= ROW_IN) & (sig >= sig[c] / ROW_LIKE) & (sig <= sig[c] * ROW_LIKE)
    p = pts[like] - pts[c]
    best = np.inf
    for i in range(len(p)):
        for j in range(len(p)):
            if i != j:
                # Check one peak on either side of it, or two in a row going
                # away from it.
                gap = min(np.hypot(*(p[i] + p[j])), np.hypot(*(p[j] - 2 * p[i])))
                best = min(best, float(gap))
    return best


def in_a_row(
    t: pd.DataFrame, bands: dict[str, Band], *, s: Settings = DEFAULT
) -> Bools:
    """Return which candidates are one of three like dots in an evenly spaced row."""
    a, b = (_band_peaks(t, bands[name]) for name in s.compact_bands[2:])
    return np.array(
        [_evenness(*_merged(p, q)) < ROW_TOL for p, q in zip(a, b, strict=True)], bool
    )


def _merged(
    a: tuple[Floats, Floats], b: tuple[Floats, Floats]
) -> tuple[Floats, Floats]:
    # Merge both bands' peaks and count any pair within ROW_SAME once at its
    # stronger significance because a little red dot can be faint in F277W and
    # bright in F444W.
    if not len(a[0]) or not len(b[0]):
        return a if len(a[0]) else b
    d = np.hypot(*(b[0][:, None, :] - a[0][None, :, :]).transpose(2, 0, 1))
    new = d.min(axis=1) > ROW_SAME
    sig = a[1].copy()
    for i, j in zip(np.flatnonzero(~new), d[~new].argmin(axis=1), strict=True):
        sig[j] = max(sig[j], b[1][i])
    return np.r_[a[0], b[0][new]], np.r_[sig, b[1][new]]


def _band_peaks(t: pd.DataFrame, band: Band) -> list[tuple[Floats, Floats]]:
    # Return each candidate's peaks within ROW_OUT as sky offsets in arcsec and
    # their strength.
    sm = np.asarray(gaussian_filter(np.nan_to_num(band.data), 1.0), np.float32)
    top = sm == maximum_filter(sm, 3)
    to_sky = np.asarray(band.wcs.pixel_scale_matrix, float).T * 3600
    xs, ys = band.pixels(t.ra.to_numpy(float), t.dec.to_numpy(float))
    out = []
    for x, y in zip(xs, ys, strict=True):
        pix, sig = _peaks(sm, top, (x, y), scale=band.scale)
        pts = pix @ to_sky
        near = np.hypot(*pts.T) <= ROW_OUT
        out.append((pts[near], sig[near]))
    return out


def _peaks(
    sm: npt.NDArray[np.float32], top: Bools, at: tuple[float, float], *, scale: float
) -> tuple[Floats, Floats]:
    # Return pixel offsets and significance of the peaks at ROW_SIG around `at`.
    n = int(np.ceil(ROW_OUT / scale)) + 2
    x0, y0 = round(at[0]), round(at[1])
    ny, nx = sm.shape
    none = np.zeros((0, 2)), np.zeros(0)
    if not (n <= x0 < nx - n and n <= y0 < ny - n):
        return none
    win = sm[y0 - n : y0 + n + 1, x0 - n : x0 + n + 1]
    med = float(np.median(win))
    noise = float(1.4826 * np.median(np.abs(win - med)))
    # A window that is mostly blank has no noise to measure peaks by.
    if noise <= 0:
        return none
    over = win - med
    yy, xx = np.nonzero(
        top[y0 - n : y0 + n + 1, x0 - n : x0 + n + 1] & (over > ROW_SIG * noise)
    )
    return (
        np.c_[xx + x0 - n - at[0], yy + y0 - n - at[1]],
        over[yy, xx].astype(float) / noise,
    )


def compact_flags(  # noqa: PLR0913 every test needs its own input
    t: pd.DataFrame,
    bands: dict[str, Band],
    *,
    cfg: Config,
    objects: pd.DataFrame,
    segments: pd.DataFrame,
    gaia: pd.DataFrame,
    lone: pd.DataFrame,
) -> None:
    """Add every compact test to `t` as a `flag_*` column."""
    s = cfg.settings
    err_cols = [f"e_{b}_{ap}" for b in s.compact_bands for ap in ("10", "25")]
    t["flag_uncovered"] = ~np.isfinite(t[err_cols].to_numpy(float)).all(axis=1)
    t["flag_edge"] = near_edge(t, bands, s=s)
    t["flag_line"] = on_line(t, bands)
    cold = cold_point(t, segments, s=s)
    t["flag_one_band"] = one_band(t, s=s) & ~cold
    t["flag_blue"] = blue(t, s=s)
    t["flag_sharp"] = sharp(t, s=s)
    t["flag_one_pair"] = one_pair(t, s=s)
    t["flag_dark_middle"] = dark_middle(t, s=s)
    t["flag_listed_star"] = listed_star(t, known_stars(cfg), segments, s=s)
    det_roll = bands[cfg.ref_band()].roll
    roll = det_roll if det_roll is not None else cfg.roll
    t["flag_gaia"] = on_spikes(t.assign(half=POINT), gaia, roll=roll, square=False)
    t["flag_piece"] = piece(t, objects)
    t["flag_pixel"] = bad_pixel(t, bands, lone, s=s) & ~cold
    t["flag_row"] = in_a_row(t, bands, s=s)


def _mags(t: pd.DataFrame, ap: str, bands: tuple[str, ...]) -> tuple[Floats, Floats]:
    # Return asinh magnitudes and their errors, which stay finite for faint and
    # negative fluxes.
    f = t[[f"f_{b}_{ap}" for b in bands]].to_numpy(float)
    e = t[[f"e_{b}_{ap}" for b in bands]].to_numpy(float)
    good = e > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(good, -1.0857 * (np.arcsinh(f / (2 * e)) + np.log(e)), np.nan)
        s = np.where(good, 1.0857 * e / np.sqrt(f**2 + 4 * e**2), np.nan)
    return m, s


def features(t: pd.DataFrame, *, s: Settings = DEFAULT) -> tuple[Floats, Floats]:
    """Return the three 0.1" colours and two long-wave concentrations, with errors."""
    m1, s1 = _mags(t, "10", s.compact_bands)
    m2, s2 = _mags(t, "25", s.compact_bands)
    x = np.c_[m1[:, :-1] - m1[:, 1:], m1[:, 2:] - m2[:, 2:]]
    xe = np.c_[np.hypot(s1[:, :-1], s1[:, 1:]), np.hypot(s1[:, 2:], s2[:, 2:])]
    return x, xe


def _fit_gmm(x: Floats, n: int, seed: int) -> Any:  # noqa: ANN401 scikit-learn has no types
    last_err: ValueError | None = None
    for reg in (1e-6, 1e-4, 1e-2):
        mix: Any = GaussianMixture(
            n, covariance_type="full", reg_covar=reg, random_state=seed, max_iter=500
        )
        try:
            mix.fit(x)
        except ValueError as err:
            last_err = err
        else:
            return mix
    if last_err is not None:
        raise last_err
    msg = "Failed to fit GaussianMixture."
    raise RuntimeError(msg)


def fit(x: Floats, seed: int = 0) -> Any:  # noqa: ANN401 scikit-learn has no types
    """Return the mixture the candidates are ranked under, fitted to `x`."""
    # Use fewer components for a run of fewer than 200 candidates, with at least
    # 10 candidates per component.
    n = min(COMPONENTS, max(1, len(x) // 10))
    mix = _fit_gmm(x, n, seed)
    # Drop tiny components so lone outliers cannot vouch for themselves.
    tiny = mix.weights_ * len(x) < min(10.0, len(x) / (2.0 * n))
    if bool(np.any(tiny)) and not bool(np.all(tiny)):
        keep = ~tiny
        mix.weights_ = mix.weights_[keep]
        mix.weights_ /= mix.weights_.sum()
        mix.means_ = mix.means_[keep]
        mix.covariances_ = mix.covariances_[keep]
        mix.precisions_cholesky_ = mix.precisions_cholesky_[keep]
        if hasattr(mix, "precisions_"):
            mix.precisions_ = mix.precisions_[keep]
        mix.n_components = int(keep.sum())
    return mix


def rarity(gmm: Any, x: Floats, xe: Floats) -> Floats:  # noqa: ANN401 scikit-learn has no types
    """Return how far each row is from the mixture with errors added to each component.

    It leaves out each component's normalising term, so it is not a log density. With
    the term put back, fewer known little red dots land in the first 400 places.
    """
    means = np.asarray(gmm.means_, float)
    covs = np.asarray(gmm.covariances_, float)
    weights = np.asarray(gmm.weights_, float)
    own = np.einsum("ni,ij->nij", xe**2, np.eye(x.shape[1]))
    ll = np.empty((len(x), len(weights)))
    for k in range(len(weights)):
        d = x - means[k]
        sol = np.linalg.solve(covs[k][None] + own, d[..., None])[..., 0]
        ll[:, k] = np.log(weights[k]) - 0.5 * np.einsum("ni,ni->n", d, sol)
    return np.asarray(-logsumexp(ll, axis=1), float)


def _stretch(a: Floats, scale: float) -> Floats:
    return np.asarray(np.clip(np.arcsinh(10 * a / scale) / np.arcsinh(10), 0, 1), float)


def _cutout(hdu: tuple[Any, Any, float], at: Any) -> npt.NDArray[np.float32]:  # noqa: ANN401 astropy has no types
    data, wcs, _ = hdu
    cut = Cutout2D(data, at, CUTOUT * u.arcsec, wcs=wcs, mode="partial", fill_value=0)
    return np.asarray(cut.data, np.float32)


def _peak_panel(raw: npt.NDArray[np.float32], factor: float) -> Floats:
    a = np.nan_to_num(raw)
    if factor != 1:
        a = a * np.float32(factor)
    small = Image.fromarray(a - np.median(a))
    return np.asarray(small.resize((TILE, TILE), Image.Resampling.BILINEAR), float)


def _peak_tile(img: list[Floats]) -> npt.NDArray[np.uint8]:
    mid = slice(TILE // 2 - TILE // 12, TILE // 2 + TILE // 12)
    peak = [max(float(np.max(v[mid, mid])), 1e-6) for v in img]
    rgb = _stretch(np.stack([img[3], img[2], img[1]], -1), max(peak[1:]))
    return _arrange([_stretch(v, p) for v, p in zip(img, peak, strict=True)], rgb)


def tile(
    hdus: list[tuple[Any, Any, float]], ra: float, dec: float
) -> npt.NDArray[np.uint8]:
    """Cut a 2.4" four-panel tile with its first row lowest like the stamps."""
    at = SkyCoord(ra * u.deg, dec * u.deg)
    return _peak_tile([_peak_panel(_cutout(h, at), h[2]) for h in hdus])


def _arrange(img: list[Floats], rgb: Floats) -> npt.NDArray[np.uint8]:
    """Lay out colour and the bluest band above, and the two reddest bands below."""
    grey = [np.repeat(v[..., None], 3, -1) for v in img]
    out = np.vstack([np.hstack([grey[2], grey[3]]), np.hstack([rgb, grey[0]])])
    return np.asarray(np.rint(255 * out), np.uint8)


def _snr_panel(raw: npt.NDArray[np.float32]) -> Floats:
    # Uncovered sky and the cutout's own fill are 0 or NaN, and they are not sky
    # to measure.
    real = np.isfinite(raw) & (raw != 0)
    a = np.nan_to_num(raw)
    if real.any():
        a -= np.median(a[real])
    sig = max(1.4826 * float(np.median(np.abs(a[real]))), 1e-12) if real.any() else 1.0
    # asinh(x / 2) is linear to about 2 sigma, so a 3-sigma peak stays faint.
    s = np.clip(np.arcsinh(a / sig / 2) / np.arcsinh(SNR_TOP / 2), 0, 1)
    small = Image.fromarray(s.astype(np.float32))
    return np.asarray(small.resize((TILE, TILE), Image.Resampling.BILINEAR), float)


def _both_tiles(
    hdus: list[tuple[Any, Any, float]], ra: float, dec: float
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    at = SkyCoord(ra * u.deg, dec * u.deg)
    cuts = [_cutout(h, at) for h in hdus]
    peak = _peak_tile([_peak_panel(c, h[2]) for c, h in zip(cuts, hdus, strict=True)])
    snr_img = [_snr_panel(c) for c in cuts]
    snr = _arrange(snr_img, np.stack([snr_img[3], snr_img[2], snr_img[1]], -1))
    return peak, snr


def load(cfg: Config) -> pd.DataFrame:
    """Read every field's compact candidates."""
    cats = []
    for name in cfg.cut_fields():
        path = cfg.out / "fields" / name / LIST
        if not path.exists():
            msg = f"{name} has no {LIST}. Run jwst-peculiar cut first."
            raise SystemExit(msg)
        cat = pd.read_csv(path, dtype={"field": str})
        # An empty file reads back untyped, just as in rank.load.
        if len(cat):
            cats.append(cat)
    if not cats:
        msg = "No field has any compact candidates."
        raise SystemExit(msg)
    t = pd.concat(cats, ignore_index=True)
    current(t, COMPACT_TESTS, cfg.out, version=COMPACT_VERSION)
    t["id"] = t.field + ":" + t.label.astype(str)
    return t


def _mosaic_rows(top: pd.DataFrame) -> dict[str, npt.NDArray[np.int_]]:
    mosaics = top.field.map(lambda f: split_tile(str(f))[0])
    return {
        str(name): np.asarray(rows, int)
        for name, rows in top.groupby(mosaics).indices.items()
    }


def _open_hdus(
    cfg: Config, name: str
) -> tuple[list[FitsHDUList], list[tuple[Any, Any, float]]]:
    opened: list[FitsHDUList] = []
    try:
        opened.extend(
            fits.open(cfg.band_path(name, b), memmap=True)
            for b in cfg.settings.compact_bands
        )
        hdus = [
            (
                h[cfg.hdu].data,
                sky_wcs(h[cfg.hdu].header),
                to_mjy_sr(h[cfg.hdu].header) or 1.0,
            )
            for h in opened
        ]
    except BaseException:
        for h in opened:
            h.close()
        raise
    return opened, hdus


def stamps(cfg: Config, top: pd.DataFrame) -> npt.NDArray[np.uint8]:
    """Cut a tile for every listed candidate, a mosaic at a time."""
    out = np.zeros((len(top), 2 * TILE, 2 * TILE, 3), np.uint8)
    for name, rows in _mosaic_rows(top).items():
        opened, hdus = _open_hdus(cfg, name)
        try:
            for i in rows:
                out[i] = tile(hdus, float(top.ra.iloc[i]), float(top.dec.iloc[i]))
        finally:
            for h in opened:
                h.close()
    return out


def _stamps_both(
    cfg: Config, top: pd.DataFrame
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    shape = (len(top), 2 * TILE, 2 * TILE, 3)
    peak, snr = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    for name, rows in _mosaic_rows(top).items():
        opened, hdus = _open_hdus(cfg, name)
        try:
            for i in rows:
                peak[i], snr[i] = _both_tiles(
                    hdus, float(top.ra.iloc[i]), float(top.dec.iloc[i])
                )
        finally:
            for h in opened:
                h.close()
    return peak, snr


def _score_features(
    x: Floats,
    xe: Floats,
    *,
    ref_xy: tuple[Floats, Floats] | None = None,
    use_xd: bool = False,
) -> Floats:
    if use_xd:
        ok = np.isfinite(x).all(axis=1) & np.isfinite(xe).all(axis=1)
        score = np.where(ok, 0.0, -np.inf)
        rx, rxe = ref_xy if ref_xy is not None else (x, xe)
        rok = np.isfinite(rx).all(axis=1) & np.isfinite(rxe).all(axis=1)
        if ok.any() and rok.sum() > 1:
            n_comp = min(COMPONENTS, max(1, int(rok.sum()) // 10))
            fits_ = [
                score_xd_gmm(
                    x[ok],
                    xe[ok],
                    *fit_xd_gmm(rx[rok], rxe[rok], n_components=n_comp, seed=seed),
                )
                for seed in range(FITS)
            ]
            score[ok] = np.mean(fits_, axis=0)
        return np.asarray(score, dtype=float)
    ok = np.isfinite(x).all(axis=1) & np.isfinite(xe).all(axis=1)
    score = np.where(ok, 0.0, -np.inf)
    rx = ref_xy[0] if ref_xy is not None else x
    rok = np.isfinite(rx).all(axis=1)
    if ok.any() and rok.sum() > 1:
        fits_ = [rarity(fit(rx[rok], seed), x[ok], xe[ok]) for seed in range(FITS)]
        score[ok] = np.mean(fits_, axis=0)
    return np.asarray(score, dtype=float)


def ranked(
    t: pd.DataFrame,
    n: int,
    *,
    s: Settings = DEFAULT,
    ref: pd.DataFrame | None = None,
    use_xd: bool = False,
) -> pd.DataFrame:
    """Return the `n` rarest unflagged candidates, rarest first."""
    keep = t.loc[~s.flagged(t)].reset_index(drop=True)
    score = np.zeros(len(keep))
    # A mixture needs two candidates to fit.
    if len(keep) > 1 or (len(keep) == 1 and ref is not None and len(ref) > 1):
        x, xe = features(keep, s=s)
        ref_xy = features(ref, s=s) if ref is not None and len(ref) > 1 else None
        score = _score_features(x, xe, ref_xy=ref_xy, use_xd=use_xd)
    keep["score"] = score
    cols = ["id", "field", "label", "ra", "dec", "sn", "a_arcsec", "score"]
    best = keep.sort_values("score", ascending=False).head(n)[cols]
    k = len(best)
    return best.reset_index(drop=True).assign(
        half=CUTOUT / 2, rank=range(1, k + 1), tile=range(k)
    )


def _known_ids(out: Path, t: pd.DataFrame | None = None) -> set[str]:
    ids = {k for k, v in read_verdicts(out).items() if v.get("verdict") == "known"}
    if not ids or t is None or t.empty:
        return ids
    known = t["id"].isin(ids).to_numpy(copy=True)
    if not known.any():
        return ids
    sky = Sky(t if "half" in t else t.assign(half=CUTOUT / 2))
    hits = [
        j for i in np.flatnonzero(known) for j in sky.near(int(i), radius=CUTOUT / 2)
    ]
    known[hits] = True
    return ids | set(t.loc[known, "id"])


def _lane_frame(
    cfg: Config,
    sub: pd.DataFrame,
    *,
    ref_xy: tuple[Floats, Floats] | None,
    args: argparse.Namespace,
    offset: int,
) -> tuple[pd.DataFrame, npt.NDArray[np.uint8]]:
    x, xe = features(sub, s=cfg.settings)
    sub = sub.assign(score=_score_features(x, xe, ref_xy=ref_xy, use_xd=bool(args.xd)))
    cols = ["id", "field", "label", "ra", "dec", "sn", "a_arcsec", "score"]
    ordered = (
        sub
        .sort_values(["score", "sn"], ascending=[False, False])[cols]
        .reset_index(drop=True)
        .assign(half=CUTOUT / 2)
    )
    keep = one_a_tile(ordered, int(args.n))
    out = (
        ordered
        .iloc[keep]
        .reset_index(drop=True)
        .assign(rank=range(1, len(keep) + 1), tile=range(offset, offset + len(keep)))
    )
    return out, stamps(cfg, out)


def _prepare_lanes(
    cfg: Config,
    t: pd.DataFrame,
    *,
    offset: int,
    args: argparse.Namespace,
    ref: pd.DataFrame | None = None,
) -> tuple[dict[str, tuple[pd.DataFrame, int]], list[npt.NDArray[np.uint8]]]:
    s = cfg.settings
    ref_pool = ref if ref is not None and len(ref) > 1 else t.loc[~s.flagged(t)]
    ref_xy = features(ref_pool, s=s) if len(ref_pool) > 1 else None
    known = _known_ids(cfg.out, t)
    frames: dict[str, tuple[pd.DataFrame, int]] = {}
    tile_blocks: list[npt.NDArray[np.uint8]] = []
    for lane in SOFT_LANES:
        mask = soft_lane_mask(t, lane, skip=s.skip) & ~t["id"].isin(known)
        sub = t.loc[mask].reset_index(drop=True)
        if sub.empty:
            continue
        out, block = _lane_frame(cfg, sub, ref_xy=ref_xy, args=args, offset=offset)
        frames[lane] = (out, len(sub))
        tile_blocks.append(block)
        offset += len(out)
    return frames, tile_blocks


def _clear_lanes(out: Path) -> None:
    for lane in SOFT_LANES:
        (out / f"compact_{lane}.csv").unlink(missing_ok=True)


def _write_lane_csvs(out: Path, frames: dict[str, tuple[pd.DataFrame, int]]) -> None:
    for lane, (frame, total) in frames.items():
        lane_path = out / f"compact_{lane}.csv"
        with written(lane_path) as tmp:
            frame.to_csv(tmp, index=False)
        print(f"lane {lane}: {len(frame)} of {total} in {lane_path}")


def one_a_tile(top: pd.DataFrame, n: int) -> list[int]:
    """Return the first `n` rows of `top` that are not in a higher kept row's tile."""
    return Sky(top).unique(np.arange(len(top)), n)


def _score_batch(
    cfg: Config,
    batch: pd.DataFrame,
    *,
    models: Path,
    device: Any,  # noqa: ANN401 torch.device
) -> tuple[pd.DataFrame, npt.NDArray[np.uint8], int]:
    from jwst_peculiar.embed import (  # noqa: PLC0415 Keep cut workers free of torch/timm.
        artefact_chances,
    )

    peak, snr = _stamps_both(cfg, batch)
    chance, cut = artefact_chances(models, {"peak": peak, "snr": snr}, device=device)
    good = np.flatnonzero(chance <= cut)
    kept = batch.iloc[good].assign(artefact=chance[good])
    return kept, peak[good], len(chance) - len(good)


def _screen_artefacts(
    cfg: Config, pool: pd.DataFrame, *, models: Path, n: int
) -> tuple[pd.DataFrame, npt.NDArray[np.uint8]]:
    from jwst_peculiar.embed import (  # noqa: PLC0415 Keep cut workers free of torch/timm.
        resolve_device,
    )

    # Expand candidate depth in chunks if artefact rejection leaves fewer than n
    # unique candidates.
    device = resolve_device(cfg.device)
    kept_rows: list[pd.DataFrame] = []
    kept_tiles: list[npt.NDArray[np.uint8]] = []
    start, size, dropped = 0, max(1, n * DEPTH), 0
    while start < len(pool):
        batch = pool.iloc[start : start + size]
        rows, tiles, bad = _score_batch(cfg, batch, models=models, device=device)
        dropped += bad
        if len(rows):
            kept_rows.append(rows)
            kept_tiles.append(tiles)
        start += len(batch)
        if kept_rows:
            got = pd.concat(kept_rows, ignore_index=True)
            if len(one_a_tile(got, n)) >= n:
                break
        size = max(n * DEPTH, start)
    print(f"{dropped} of the top {start} look like artefacts")
    if not kept_rows:
        empty = pool.iloc[:0].assign(artefact=pd.Series(dtype=float))
        return empty, np.zeros((0, 2 * TILE, 2 * TILE, 3), np.uint8)
    return pd.concat(kept_rows, ignore_index=True), np.concatenate(kept_tiles)


def _load_reference(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    ref_cfg = read_config(path)
    ref_t = load(ref_cfg)
    return ref_t.loc[~ref_cfg.settings.flagged(ref_t)].reset_index(drop=True)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="jwst-peculiar compact CONFIG")
    p.add_argument("-n", type=int, default=500, help="how many candidates to list")
    p.add_argument(
        "--lanes",
        action="store_true",
        help="write up to -n candidates per non-empty soft lane to compact_<lane>.csv",
    )
    p.add_argument(
        "--reference",
        type=Path,
        help="another run's config whose unflagged candidates fit the mixture",
    )
    p.add_argument(
        "--xd",
        action="store_true",
        help="fit an Extreme-Deconvolution GMM that deconvolves feature errors",
    )
    return p.parse_args(argv)


def write_compact_outputs(
    out: Path,
    top: pd.DataFrame,
    tiles: npt.NDArray[np.uint8],
    *,
    list_name: str = LIST,
) -> None:
    """Publish a list CSV and its stamp stack together so a lock leaves them paired."""
    # Move the old list aside before publishing stamps so a locked list fails
    # before stamps change, while a locked stamps file restores the old list.
    list_path = out / list_name
    backup = out / f".{list_name}.bak"
    moved = False
    with written(list_path) as list_to:
        top.to_csv(list_to, index=False)
        try:
            with written(out / STAMPS) as tiles_to:
                np.save(tiles_to, tiles)
                if list_path.is_file():
                    list_path.replace(backup)
                    moved = True
        except BaseException:
            if moved and backup.is_file() and not list_path.exists():
                backup.replace(list_path)
            raise
    if moved:
        backup.unlink(missing_ok=True)


def _resolve_models(cfg: Config) -> Path | None:
    if not has_bands(cfg):
        need = ", ".join(cfg.settings.compact_bands)
        msg = f"The compact branch needs {need} in the config's bands."
        raise SystemExit(msg)
    # Use a new name for each retrain because older versions download the hub
    # file by name.
    models = model_file(cfg.artefacts, "artefacts-0.20.pt") if cfg.artefacts else None
    if models and not models.is_file():
        msg = f"The config names artefact models at {models}, but there's none."
        raise SystemExit(msg)
    return models


def main(cfg: Config, argv: list[str]) -> int:
    """Rank the unflagged compact candidates and cut tiles for the top of the list."""
    a = _parse_args(argv)
    models = _resolve_models(cfg)
    t = load(cfg)
    ref = _load_reference(a.reference)
    pool = ranked(t, len(t), s=cfg.settings, ref=ref, use_xd=a.xd)
    known = _known_ids(cfg.out, t)
    pool = pool.loc[~pool["id"].isin(known)].reset_index(drop=True)
    if models:
        top, tiles = _screen_artefacts(cfg, pool, models=models, n=a.n)
    else:
        top, tiles = pool, None
    keep = one_a_tile(top, a.n)
    top = top.iloc[keep].reset_index(drop=True)
    top = top.assign(rank=range(1, len(top) + 1), tile=range(len(top)))
    tiles = stamps(cfg, top) if tiles is None else tiles[keep]
    lane_frames: dict[str, tuple[pd.DataFrame, int]] = {}
    if a.lanes:
        lane_frames, lane_tiles = _prepare_lanes(
            cfg, t, offset=len(top), args=a, ref=ref
        )
        if lane_tiles:
            tiles = np.concatenate([tiles, *lane_tiles], axis=0)
    # Remove existing lane CSVs before publishing new stamps so a locked lane
    # file fails while stamps and every list still match.
    _clear_lanes(cfg.out)
    write_compact_outputs(cfg.out, top, tiles)
    _write_lane_csvs(cfg.out, lane_frames)
    print(f"{len(t)} compact candidates, list in {cfg.out / LIST}")
    return 0
