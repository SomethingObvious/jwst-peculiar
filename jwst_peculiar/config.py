"""Read a survey's YAML config and share field and tile helpers across steps.

With `tile` set, each mosaic is cut into squares named `FIELD~ROW-COL`. Each
square is read with an `OVERLAP` margin and keeps only the objects centred in
its own square.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass, field, fields, replace
import difflib
from functools import lru_cache
import glob
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import TYPE_CHECKING, Any, TypeAlias
import warnings

from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning, NoConvergence, WcsError
import numpy as np
import yaml

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    import numpy.typing as npt
    import pandas as pd

RGB = ("red", "green", "blue")
TILE_MARK = "~"
# This marker is written in place of a tile's outputs when the tile has no
# sources off a mosaic's edge.
EMPTY = "empty"
REDO_MARKER = ".redo"
OVERLAP = 12.0
# This is the box size in which cut measures the sky background.
MESH = 64
# cut committed 3.7 GB at its peak on SMACS 0723, whose four bands add up to 121 Mpx.
BYTES_PER_PIXEL = 3.7e9 / 121e6
Box = tuple[int, int, int, int]
# astropy has no type hints, so these aliases only name what a value is.
FitsHDUList: TypeAlias = Any
SkyWcs: TypeAlias = Any
SkyCoords: TypeAlias = Any
# These are the tests that cut writes as `flag_NAME` for objects and for
# compact candidates.
OBJECT_TESTS = (
    "one_band", "target_star", "blob", "star", "spike", "edge", "merged", "piece",
    "outshone",
)  # fmt: skip
COMPACT_TESTS = (
    "uncovered", "edge", "line", "one_band", "blue", "sharp", "one_pair",
    "dark_middle", "listed_star", "gaia", "piece", "pixel", "row",
)  # fmt: skip
# This tuple holds every test name that `skip` can accept.
FLAGS = tuple(dict.fromkeys((*OBJECT_TESTS, *COMPACT_TESTS)))
# Raise a version whenever its tests flag differently so runs cut earlier are
# cut again.
OBJECT_VERSION, COMPACT_VERSION = 4, 7
# A model key set to this path reads the published model of that name.
HUB = Path("hub")
HUB_REPO = "hoyporti/jwst-peculiar-artefacts"
NIRCAM_SHARPEST = (("f115w", "f150w", "f277w", "f444w"), (0.88, 0.865, 0.70, 0.61))
CHI2_DETECT = "chi2"
MIRI_MIN_UM = 5.0
# The NIRCam dichroic splits short-wave (< 2.4 um) and long-wave (>= 2.4 um) channels.
SW_LW_SPLIT_UM = 2.4
_BAND_RE = re.compile(r"f(\d{3,4})([wmn])2?$")
# JWST NIRCam wide/medium/narrow, NIRISS, and MIRI imaging pivot wavelengths (um).
BAND_PIVOT_UM: dict[str, float] = {
    "f070w": 0.704,
    "f090w": 0.901,
    "f115w": 1.154,
    "f140m": 1.404,
    "f150w": 1.501,
    "f158m": 1.582,
    "f162m": 1.626,
    "f164n": 1.644,
    "f150w2": 1.671,
    "f182m": 1.845,
    "f187n": 1.874,
    "f200w": 1.990,
    "f210m": 2.093,
    "f212n": 2.120,
    "f250m": 2.503,
    "f277w": 2.786,
    "f300m": 2.996,
    "f322w2": 3.247,
    "f323n": 3.237,
    "f335m": 3.365,
    "f356w": 3.563,
    "f360m": 3.621,
    "f380m": 3.825,
    "f405n": 4.055,
    "f410m": 4.092,
    "f430m": 4.280,
    "f444w": 4.421,
    "f460m": 4.624,
    "f466n": 4.654,
    "f470n": 4.707,
    "f480m": 4.834,
    "f560w": 5.635,
    "f770w": 7.639,
    "f1000w": 9.954,
    "f1130w": 11.309,
    "f1280w": 12.810,
    "f1500w": 15.064,
    "f1800w": 17.984,
    "f2100w": 20.795,
    "f2550w": 25.365,
}


def band_wavelength(name: str) -> float | None:
    """Return a known JWST filter's pivot wavelength in microns, or None."""
    return BAND_PIVOT_UM.get(name.lower())


def is_medium_band(name: str) -> bool:
    """Return whether `name` is a JWST medium- or narrow-band filter."""
    m = _BAND_RE.match(name.lower())
    return bool(m and m.group(2) != "w")


def is_miri(name: str) -> bool:
    """Return whether `name` is a MIRI filter (5 microns or redder)."""
    w = band_wavelength(name)
    return w is not None and w >= MIRI_MIN_UM


def sort_bands(names: Iterable[str]) -> tuple[str, ...]:
    """Return filter names ordered from bluest to reddest pivot wavelength."""

    def key(name: str) -> tuple[float, str]:
        w = band_wavelength(name)
        return (w if w is not None else math.inf, name.lower())

    return tuple(sorted(names, key=key))


def memory_size() -> float:
    """Return the machine's memory in bytes, or 0 when it cannot be read."""
    if os.name == "nt":
        # MEMORYSTATUSEX is 64 bytes long, with its own length first and the
        # total memory at byte 8.
        status = (ctypes.c_ulonglong * 8)(64)
        kernel = getattr(ctypes, "windll").kernel32  # noqa: B009 windll is Windows only
        return float(status[1]) if kernel.GlobalMemoryStatusEx(status) else 0.0
    try:
        conf = getattr(os, "sysconf")  # noqa: B009 sysconf is not on Windows
        return float(conf("SC_PAGE_SIZE") * conf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return 0.0


def tile_side(nx: int, ny: int, share: float) -> float:
    """Return the side of a square tile that holds `share` of an nx by ny mosaic."""
    # A tile wider than the mosaic's short side only holds a strip of it.
    return max(math.sqrt(nx * ny * share), max(nx, ny) * share)


def split_tile(name: str) -> tuple[str, tuple[int, int] | None]:
    """Split a field name into its mosaic and, for a tile, its row and column."""
    if TILE_MARK not in name:
        return name, None
    field, where = name.rsplit(TILE_MARK, 1)
    parts = where.split("-")
    if len(parts) == 2 and all(p.isdecimal() for p in parts):  # noqa: PLR2004 row and column
        return field, (int(parts[0]), int(parts[1]))
    return name, None


def sky_wcs(header: Any) -> Any:  # noqa: ANN401 astropy has no types
    """Return a header's celestial WCS, without astropy's notes on fixing it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header).celestial


def arcsec_per_pixel(wcs: SkyWcs) -> float:
    """Return the side of a WCS's pixels in arcsec."""
    return float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600)


def safe_world2pix(
    wcs: SkyWcs,
    ra_deg: Any,  # noqa: ANN401 astropy accepts scalars or arrays
    dec_deg: Any,  # noqa: ANN401 astropy accepts scalars or arrays
    *,
    origin: int = 0,
) -> tuple[Any, Any]:
    """Convert sky coordinates to pixels, setting divergent/slow SIP points to NaN."""
    ra_arr, dec_arr = np.broadcast_arrays(
        np.asarray(ra_deg, dtype=np.float64), np.asarray(dec_deg, dtype=np.float64)
    )
    is_scalar = ra_arr.ndim == 0
    ra_1d = np.atleast_1d(ra_arr).ravel()
    dec_1d = np.atleast_1d(dec_arr).ravel()
    try:
        x_raw, y_raw = wcs.all_world2pix(ra_1d, dec_1d, origin)
        x_out = np.asarray(x_raw, dtype=np.float64).reshape(ra_arr.shape)
        y_out = np.asarray(y_raw, dtype=np.float64).reshape(dec_arr.shape)
    except NoConvergence as exc:
        best = np.asarray(exc.best_solution, dtype=np.float64).reshape(-1, 2)
        bad_parts = [
            np.asarray(p, dtype=np.intp).ravel()
            for p in (exc.divergent, exc.slow_conv)
            if p is not None and np.asarray(p).size > 0
        ]
        if bad_parts:
            best[np.concatenate(bad_parts)] = np.nan
        x_out = best[:, 0].reshape(ra_arr.shape)
        y_out = best[:, 1].reshape(dec_arr.shape)
    if is_scalar:
        return float(x_out.item()), float(y_out.item())
    return x_out, y_out


_C_ANG_PER_S = 2.99792458e18
_ELECTRONS_PER_S_UNITS = frozenset({"electron/s", "electrons/s", "e-/s", "e/s"})


def _electrons_per_sec_to_jy(raw_bunit: str, header: Any) -> float | None:  # noqa: ANN401 astropy has no types
    if raw_bunit.strip().lower().replace(" ", "") not in _ELECTRONS_PER_S_UNITS:
        return None
    photflam, photplam = header.get("PHOTFLAM"), header.get("PHOTPLAM")
    try:
        flam = float(photflam) if photflam is not None else math.nan
        plam = float(photplam) if photplam is not None else math.nan
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(flam) and math.isfinite(plam) and flam > 0.0 and plam > 0.0):
        return None
    # Convert erg/(cm^2 s A) per (e-/s) at pivot wavelength PHOTPLAM to Jy/pixel.
    return flam * (plam**2) / _C_ANG_PER_S * 1e23


def _pixel_area_deg2(header: Any) -> float | None:  # noqa: ANN401 astropy has no types
    try:
        area = float(abs(np.linalg.det(sky_wcs(header).pixel_scale_matrix)))
    except (WcsError, ValueError):
        return None
    return area if (math.isfinite(area) and area > 0.0) else None


def to_mjy_sr(header: Any) -> float | None:  # noqa: ANN401 astropy has no types
    """Return the factor that converts a mosaic's pixels to MJy/sr from its BUNIT."""
    raw_bunit = str(header.get("BUNIT", "MJy/sr"))
    elec_jy = _electrons_per_sec_to_jy(raw_bunit, header)
    if elec_jy is not None:
        area = _pixel_area_deg2(header)
        scale_jy: Any = (u.Jy / u.deg**2).to(u.MJy / u.sr)
        return None if area is None else elec_jy * float(scale_jy) / area
    try:
        unit = u.Unit(raw_bunit)
    except (TypeError, ValueError):
        return None
    area = 1.0
    if unit.is_equivalent(u.Jy / u.pix):
        unit *= u.pix
    if unit.is_equivalent(u.Jy):
        # Compute the square degrees that a pixel covers.
        area = _pixel_area_deg2(header)
        unit /= u.deg**2
    if area is None or not unit.is_equivalent(u.MJy / u.sr):
        return None
    # astropy types the scale as possibly complex, though a unit scale never is.
    scale: Any = unit.to(u.MJy / u.sr)
    return float(scale) / area


def _box(header: Any, ra: Any, dec: Any) -> Box:  # noqa: ANN401 astropy has no types
    # Return the pixels of one band that cover the given sky corners, clipped to
    # its image.
    x, y = sky_wcs(header).all_world2pix(ra, dec, 0)
    nx, ny = int(header["NAXIS1"]), int(header["NAXIS2"])
    # Starting on a multiple of the background mesh keeps a tile's sky the same
    # as the field's.
    x0 = min(max(0, math.floor(float(x.min())) // MESH * MESH), nx - 1)
    y0 = min(max(0, math.floor(float(y.min())) // MESH * MESH), ny - 1)
    # A band whose image stops short of the corners still gets a pixel to read.
    return (
        x0,
        max(x0 + 1, min(nx, math.ceil(float(x.max())) + 1)),
        y0,
        max(y0 + 1, min(ny, math.ceil(float(y.max())) + 1)),
    )


# Name up to this many stale fields before counting the rest.
NAMED = 5


def current(
    t: pd.DataFrame, tests: tuple[str, ...], run: Path, *, version: int
) -> None:
    """Stop if a field of `run` was cut by a version that wrote other tests."""
    # An old field's flags would be read as they are, or its gaps as flagged.
    want = [f"flag_{n}" for n in tests]
    gone = [c for c in t.columns if c.startswith("flag_") and c not in want]
    old = t[gone].notna().any(axis=1) | t.reindex(columns=want).isna().any(axis=1)
    stale = t.reindex(columns=["flags_version"]).iloc[:, 0].ne(version)
    old |= stale
    if not old.any():
        return
    names = sorted(set(t.loc[old, "field"]))
    who = ", ".join(names[:NAMED])
    if len(names) > NAMED:
        who += f" and {len(names) - NAMED} more"
    lacks = [c for c in want if c not in t.columns or t[c].isna().any()]
    if stale.any():
        lacks.append("tests that flag differently now")
    msg = (
        f"{who} in {run} were cut by a version with other tests"
        f" ({', '.join([*gone, *lacks])}). Cut that run again with --redo."
    )
    raise SystemExit(msg)


@dataclass(frozen=True)
class Settings:
    """Store detection and test settings a survey can change under `settings:`."""

    # These are the compact list's four bands, shortest first, where NIRCam
    # takes the first with the third and the second with the fourth.
    compact_bands: tuple[str, ...] = NIRCAM_SHARPEST[0]
    # Each value is a compact band's 99th percentile of 0.1" over 0.25" flux for
    # 742 Gaia stars.
    psf_sharpest: tuple[float, ...] = NIRCAM_SHARPEST[1]
    compact_sn: float = 10.0
    compact_a: float = 0.12
    compact_area: float = 60.0
    stamp_sn: float = 40.0
    stamp_a: float = 0.12
    stamp_area: float = 60.0
    detect_sigma: float = 1.5
    detect_pixels: int = 10
    deblend_contrast: float = 0.005
    # Flag a compact candidate when it lies within this many arcsec of uncovered sky.
    edge: float = 1.0
    skip: tuple[str, ...] = ()

    def flagged(self, t: pd.DataFrame) -> npt.NDArray[np.bool_]:
        """Return which rows a test caught without counting the tests in `skip`."""
        cols = [
            c for c in t.columns if c.startswith("flag_") and c[5:] not in self.skip
        ]
        return np.asarray(t[cols].to_numpy(bool).any(axis=1), bool)


@lru_cache(maxsize=64)
def _cached_header(path: Path, hdu: int | str, *, stamp: tuple[int, int]) -> Any:  # noqa: ANN401 astropy has no types
    del stamp
    return fits.getheader(path, hdu)


@dataclass(frozen=True)
class Config:
    """Describe where a survey's mosaics are and how to search them."""

    name: str
    out: Path
    pattern: str
    bands: tuple[str, ...] = ("f115w", "f150w", "f277w", "f444w")
    detect: str = "f277w"
    colour: tuple[str, str, str] = ("f277w", "f150w", "f115w")
    hdu: int | str = 1
    fields: tuple[str, ...] = ()
    stars: Path | None = None
    gaia: bool | Path = True
    # Optional PA_V3 roll angles in degrees for mosaics whose headers omit PA_V3.
    roll: tuple[float, ...] = ()
    # These are the fine-tuned models that drop artefacts from the compact list.
    artefacts: Path | None = None
    # This is the label model that rank uses until the run fits its own.
    label_model: Path | None = None
    device: str = "auto"
    tile: int = 0
    settings: Settings = field(default_factory=Settings)

    def band_path(self, name: str, band: str) -> Path:
        """Return the mosaic of one band of one field, or of the field a tile is in."""
        field = split_tile(name)[0]
        return Path(self.pattern.format(field=field, band=band, BAND=band.upper()))

    def _header(self, name: str, band: str) -> Any:  # noqa: ANN401 astropy has no types
        path = self.band_path(name, band)
        st = path.stat()
        return _cached_header(path, self.hdu, stamp=(st.st_mtime_ns, st.st_size))

    def ref_band(self) -> str:
        """Return the band whose pixel grid anchors detection and tiling."""
        return self.colour[0] if self.detect == CHI2_DETECT else self.detect

    def core(self, name: str) -> Box | None:
        """Return a tile's own square, x0, x1, y0, y1 in detection-band pixels."""
        _, where = split_tile(name)
        if where is None:
            return None
        row, col = where
        h = self._header(name, self.ref_band())
        nx, ny = int(h["NAXIS1"]), int(h["NAXIS2"])
        t = self.tile
        return col * t, min((col + 1) * t, nx), row * t, min((row + 1) * t, ny)

    def boxes(self, name: str) -> dict[str, Box] | None:
        """Return each band's part to read for a tile as its square plus a margin."""
        core = self.core(name)
        if core is None:
            return None
        det = sky_wcs(self._header(name, self.ref_band()))
        pad = OVERLAP / arcsec_per_pixel(det)
        x0, x1, y0, y1 = core
        xs = np.array([x0 - pad, x1 + pad, x1 + pad, x0 - pad])
        ys = np.array([y0 - pad, y0 - pad, y1 + pad, y1 + pad])
        ra, dec = det.all_pix2world(xs, ys, 0)
        return {b: _box(self._header(name, b), ra, dec) for b in self.bands}

    def cut_fields(self) -> list[str]:
        """Return the fields to read, the configured ones or every one cut."""
        root = self.out / "fields"
        found = (
            sorted(f.name for f in root.iterdir() if f.is_dir())
            if root.is_dir()
            else []
        )
        names = found
        if self.fields:
            # A configured mosaic cut into tiles is read as its tiles.
            names = []
            for f in self.fields:
                names += [n for n in found if n != f and split_tile(n)[0] == f] or [f]
        names = [
            n
            for n in names
            if not (root / n / EMPTY).is_file() or (root / n / REDO_MARKER).exists()
        ]
        uncut = [
            n
            for n in names
            if not (root / n / "stamps.npy").is_file()
            or (root / n / REDO_MARKER).exists()
        ]
        if not names or uncut:
            what = ", ".join(uncut[:3]) if uncut else "Nothing"
            msg = (
                f"{what} hasn't been cut into {root} yet. Run jwst-peculiar cut first."
            )
            raise SystemExit(msg)
        return names

    def pixels(self, name: str) -> int:
        """Return the pixels cut reads for a field or tile, over all its bands."""
        boxes = self.boxes(name)
        if boxes is not None:
            return sum((x1 - x0) * (y1 - y0) for x0, x1, y0, y1 in boxes.values())
        shapes = [self._header(name, b) for b in self.bands]
        return sum(int(h["NAXIS1"]) * int(h["NAXIS2"]) for h in shapes)

    def missing(self) -> list[Path]:
        """Return the mosaics the fields to search should have and do not."""
        return [
            p
            for name in self.mosaics()
            for p in (self.band_path(name, b) for b in self.bands)
            if not p.is_file()
        ]

    def field_names(self) -> list[str]:
        """Return each mosaic to search, or each of its tiles with `tile`."""
        names = self.mosaics()
        if not self.tile:
            return names
        out = []
        for name in names:
            if split_tile(name)[1] is not None:
                out.append(name)
                continue
            try:
                h = self._header(name, self.ref_band())
                rows = math.ceil(int(h["NAXIS2"]) / self.tile)
                cols = math.ceil(int(h["NAXIS1"]) / self.tile)
            except (OSError, KeyError, IndexError):
                # check names it as missing or cut short, and cut reports it as
                # a field that failed.
                out.append(name)
                continue
            out += [
                f"{name}{TILE_MARK}{r}-{c}" for r in range(rows) for c in range(cols)
            ]
        return out

    def mosaics(self) -> list[str]:
        """Return the mosaics to search, the configured ones or every one on disk."""
        if self.fields:
            return list(self.fields)
        ref = self.ref_band()
        pre, post = (
            part.format(band=ref, BAND=ref.upper())
            for part in self.pattern.split("{field}", 1)
        )
        # Escape the prefix and suffix because a folder like "data [2024]" would
        # otherwise act as a character class.
        hits = glob.glob(glob.escape(pre) + "*" + glob.escape(post))  # noqa: PTH207 {field} can sit in a folder name
        found = (Path(f).as_posix() for f in hits)
        names = sorted(f[len(pre) : len(f) - len(post)] for f in found)
        if not names:
            msg = f"No {ref} mosaics match {self.pattern}."
            raise SystemExit(msg)
        return names


_REPLACE_TRIES = 25


@contextmanager
def written(path: Path) -> Generator[Path]:
    """Yield a path beside `path` to write to and move it onto `path` once done."""
    # The process and thread IDs keep parallel workers and threads from
    # colliding when they write the same shared file.
    tmp = path.with_name(
        f"{path.stem}.part-{os.getpid()}-{threading.get_ident()}{path.suffix}"
    )
    try:
        yield tmp
        # Windows can briefly refuse a rename while a reader or scanner holds dst.
        for attempt in range(_REPLACE_TRIES):
            try:
                tmp.replace(path)
            except PermissionError:
                if attempt == _REPLACE_TRIES - 1:
                    raise
                time.sleep(0.02)
            else:
                break
    finally:
        tmp.unlink(missing_ok=True)


def _check_keys(path: Path, raw: dict[str, Any]) -> None:
    _unknown(path, raw, set(Config.__dataclass_fields__), what="key")
    for key in ("name", "out", "pattern"):
        if key not in raw or raw[key] is None:
            msg = f"{path} has no {key!r}, which every config needs."
            raise SystemExit(msg)


def _check_bands(path: Path, cfg: Config) -> None:
    named = "{band}" in cfg.pattern or "{BAND}" in cfg.pattern
    if not named or ("{field}" not in cfg.pattern and not cfg.fields):
        msg = (
            f"{path}'s pattern {cfg.pattern!r} needs {{band}} (or {{BAND}} for file"
            " names in capitals), and {field} unless the config lists its fields."
        )
        raise SystemExit(msg)
    try:
        cfg.pattern.format(field="f", band="f115w", BAND="F115W")
    except (KeyError, ValueError, IndexError, AttributeError, TypeError) as err:
        msg = f"{path}'s pattern {cfg.pattern!r} has an invalid placeholder: {err}."
        raise SystemExit(msg) from err
    if cfg.pattern.count("{field}") > 1 and not cfg.fields:
        msg = f"{path}'s pattern has {{field}} twice, so the config needs to list its"
        msg += " fields."
        raise SystemExit(msg)
    check = cfg.colour if cfg.detect == CHI2_DETECT else (cfg.detect, *cfg.colour)
    missing = [b for b in check if b not in cfg.bands]
    if missing:
        msg = f"{path} uses {missing} for detect or colour, but its bands are"
        msg += f" {list(cfg.bands)}."
        raise SystemExit(msg)


def _names(path: Path, key: str, value: object, *, keep_case: bool) -> tuple[str, ...]:
    # Papers write F115W, but the column names and every test use f115w.
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(v, str) for v in items):
        msg = f"{path}'s {key} must be a name or list of quoted strings, not {value!r}."
        raise SystemExit(msg)
    return tuple(items if keep_case else (n.lower() for n in items))


def _finite_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise TypeError
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError
    return fv


def _setting_tuple(key: str, value: object) -> tuple[Any, ...]:
    items = (
        [value]
        if isinstance(value, str | int | float) and not isinstance(value, bool)
        else value
    )
    if not isinstance(items, list):
        raise TypeError
    if key == "psf_sharpest":
        return tuple(_finite_float(v) for v in items)
    out_s: list[str] = []
    for v in items:
        if not isinstance(v, str):
            raise TypeError
        out_s.append(v.lower())
    return tuple(out_s)


def _setting_value(default: object, key: str, value: object) -> object:
    if isinstance(default, tuple):
        return _setting_tuple(key, value)
    if isinstance(default, int):
        if isinstance(value, bool):
            raise TypeError
        if isinstance(value, int):
            return value
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return int(value)
        raise TypeError
    return _finite_float(value)


def _check_sizes(path: Path, s: Settings) -> None:
    # A segment on both lists would share one id, and therefore one verdict.
    if s.compact_a > s.stamp_a or s.compact_area > s.stamp_area:
        msg = (
            f"{path}'s compact_a and compact_area can't pass stamp_a and stamp_area, "
            "or a segment could be on both lists."
        )
        raise SystemExit(msg)


def _settings(path: Path, raw: object) -> Settings:
    if not isinstance(raw, dict):
        msg = f"{path}'s settings should be keys like compact_sn: 10, not {raw!r}."
        raise SystemExit(msg)
    _unknown(path, raw, {f.name for f in fields(Settings)}, what="settings key")
    defaults = asdict(Settings())
    args: dict[str, Any] = {}
    for key, value in raw.items():
        default = defaults[key]
        try:
            args[key] = _setting_value(default, key, value)
        except (TypeError, ValueError) as err:
            msg = (
                f"{path}'s settings {key} can't be {value!r}, as it's like {default!r}."
            )
            raise SystemExit(msg) from err
    out = replace(Settings(), **args)
    if out.compact_bands != NIRCAM_SHARPEST[0] and "psf_sharpest" not in raw:
        msg = (
            f"{path} sets compact_bands, so it needs psf_sharpest for those bands too."
        )
        raise SystemExit(msg)
    if len(out.compact_bands) != 4 or len(out.psf_sharpest) != 4:  # noqa: PLR2004 the tests read four bands
        msg = f"{path}'s compact_bands and psf_sharpest need four each, shortest first."
        raise SystemExit(msg)
    _check_sizes(path, out)
    if "blue_star" in out.skip:
        msg = f"{path} skips blue_star, a test that is blue in this version."
        raise SystemExit(msg)
    _unknown(path, dict.fromkeys(out.skip), set(FLAGS), what="flag in skip")
    return out


def _unknown(path: Path, raw: dict[str, Any], known: set[str], *, what: str) -> None:
    for key in raw:
        if key not in known:
            near = difflib.get_close_matches(str(key), known, n=1)
            hint = f" Did you mean {near[0]!r}?" if near else ""
            msg = (
                f"{path} has an unknown {what} {key!r}.{hint} It knows {sorted(known)}."
            )
            raise SystemExit(msg)


def _path_arg(path: Path, key: str, value: str, *, here: Path) -> Path:
    if value == str(HUB):
        if key in {"artefacts", "label_model"}:
            return HUB
        msg = f"{path}'s {key} can't be 'hub'. Give a file path."
        raise SystemExit(msg)
    if not value.strip():
        msg = f"{path}'s {key} can't be blank."
        raise SystemExit(msg)
    return here / value


def _check_tile(path: Path, raw: dict[str, Any]) -> None:
    if "tile" not in raw:
        return
    tile = raw["tile"]
    if isinstance(tile, bool) or not isinstance(tile, int) or tile < 0:
        msg = f"{path}'s tile must be a non-negative whole number, not {tile!r}."
        raise SystemExit(msg)


def _parse_roll(path: Path, value: object) -> tuple[float, ...]:
    items = [value] if isinstance(value, int | float) else value
    if isinstance(value, bool) or not isinstance(items, list):
        msg = (
            f"{path}'s roll must be an angle or list of angles in degrees, "
            f"not {value!r}."
        )
        raise SystemExit(msg)
    out: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int | float):
            msg = f"{path}'s roll entries must be numbers in degrees, not {item!r}."
            raise SystemExit(msg)
        ang = float(item)
        if not math.isfinite(ang):
            msg = f"{path}'s roll entries must be finite numbers, not {item!r}."
            raise SystemExit(msg)
        out.append(ang)
    return tuple(out)


def _require_str(path: Path, key: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        msg = f"{path}'s {key} must be a non-empty string, not {value!r}."
        raise SystemExit(msg)
    return value


def _resolve_paths(
    path: Path, raw: dict[str, Any], args: dict[str, Any], *, here: Path
) -> None:
    args["out"] = here / _require_str(path, "out", raw["out"])
    raw_pat = _require_str(path, "pattern", raw["pattern"])
    escaped_here = Path(here.as_posix().replace("{", "{{").replace("}", "}}"))
    args["pattern"] = (escaped_here / raw_pat).as_posix()
    for key in ("stars", "artefacts", "label_model"):
        if key in raw:
            if key == "artefacts" and raw[key] is False:
                args[key] = None
            else:
                args[key] = _path_arg(
                    path, key, _require_str(path, key, raw[key]), here=here
                )
    if "gaia" in raw:
        val = raw["gaia"]
        if isinstance(val, str):
            args["gaia"] = _path_arg(path, "gaia", val, here=here)
        elif not isinstance(val, bool):
            msg = f"{path}'s gaia must be true, false, or a file path, not {val!r}."
            raise SystemExit(msg)


def _resolve(path: Path, raw: dict[str, Any]) -> dict[str, Any]:
    args = dict(raw)
    args["name"] = _require_str(path, "name", raw["name"])
    _resolve_paths(path, raw, args, here=path.resolve().parent)
    if "hdu" in raw and (
        isinstance(raw["hdu"], bool) or not isinstance(raw["hdu"], int | str)
    ):
        msg = f"{path}'s hdu must be an integer or extension name, not {raw['hdu']!r}."
        raise SystemExit(msg)
    for key in ("device", "detect"):
        if key in raw:
            val = _require_str(path, key, raw[key])
            args[key] = val.lower() if key == "detect" else val
    _check_tile(path, raw)
    if "roll" in raw:
        args["roll"] = _parse_roll(path, raw["roll"])
    for key in ("bands", "colour", "fields"):
        if key in raw:
            args[key] = _names(path, key, raw[key], keep_case=key == "fields")
    args["settings"] = _settings(path, raw.get("settings", {}))
    if len(args.get("colour", RGB)) != len(RGB):
        msg = f"{path}'s colour needs three bands, red to blue, not {args['colour']}."
        raise SystemExit(msg)
    return args


def model_file(path: Path, name: str) -> Path:
    """Return a model's file and download the published `name` for `hub`."""
    if path != HUB:
        return path
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 only hub configs need it

    try:
        return Path(hf_hub_download(HUB_REPO, name))
    except OSError as err:
        msg = f"Couldn't download {name} from {HUB_REPO}: {err}"
        raise SystemExit(msg) from err


def read_config(path: Path) -> Config:
    """Read a config, with paths in it taken relative to the config's folder."""
    if not path.is_file():
        msg = f"There's no config at {path}."
        raise SystemExit(msg)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, UnicodeDecodeError) as err:
        msg = f"{path} isn't valid YAML in UTF-8: {err}"
        raise SystemExit(msg) from err
    if not isinstance(raw, dict):
        msg = f"{path} should hold keys such as name: and pattern:, not {raw!r}."
        raise SystemExit(msg)
    _check_keys(path, raw)
    raw = {k: v for k, v in raw.items() if v is not None}
    cfg = Config(**_resolve(path, raw))
    _check_bands(path, cfg)
    return cfg
