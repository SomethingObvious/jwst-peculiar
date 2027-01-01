"""Open a list of objects in the web viewer via `view` to judge and label them.

A row with a `tile` takes its picture from the compact list's tiles, so one list can
mix both kinds, and a `description` column shows in the viewer beside each object.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import html
import io
import json
import logging
from pathlib import Path
import re
import shutil
import threading
from typing import TYPE_CHECKING, Any

from astropy.wcs import WCS
import numpy as np
import pandas as pd
from PIL import Image

from jwst_peculiar.compact import LIST, SOFT_LANES, STAMPS
from jwst_peculiar.config import REDO_MARKER
from jwst_peculiar.rank import on_sphere
from jwst_peculiar.server import built_viewer, serve
from jwst_peculiar.verdicts import TRUTHY, read_verdicts

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import numpy.typing as npt

    from jwst_peculiar.config import Config


@dataclass(frozen=True)
class ObjectTile:
    """Store one listed object and the location of its stamp."""

    key: str
    field: str
    row: int
    compact: bool


def _rank(row: pd.Series[Any], default: int) -> int:
    val = row.get("rank")
    return int(val) if val is not None and np.isfinite(float(val)) else default


def _finite_num(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float, str, np.number)):
        return None
    try:
        num = float(val)
    except ValueError:
        return None
    return num if np.isfinite(num) else None


def _sed_points(raw: object) -> list[list[float]] | None:
    if not isinstance(raw, str) or not raw.lstrip().startswith("["):
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list):
        return None
    clean: list[list[float]] = []
    for pt in parsed:
        if not isinstance(pt, list) or len(pt) != 3:  # noqa: PLR2004 Triples are (um, flux, err).
            continue
        vals = [_finite_num(v) for v in pt]
        if all(v is not None for v in vals):
            clean.append([v for v in vals if v is not None])
    return clean or None


def _evidence(row: pd.Series[Any]) -> dict[str, Any]:
    """Return per-axis scores, SED points, and artefact context for one row."""
    axes: dict[str, float] = {}
    for c, v in row.items():
        if str(c).startswith("axis_") and (num := _finite_num(v)) is not None:
            axes[str(c)[5:]] = round(num, 2)
    nums = {
        k: num
        for k in ("artefact", "z_phot", "panels")
        if k in row and (num := _finite_num(row[k])) is not None
    }
    sed = _sed_points(row.get("sed"))
    flagged = row.get("flagged")
    lane_raw = row.get("lane")
    lane = (
        str(lane_raw).strip() if isinstance(lane_raw, str) and lane_raw.strip() else ""
    )
    triage_raw = row.get("triage_status")
    triage = (
        str(triage_raw).strip()
        if isinstance(triage_raw, str) and triage_raw.strip()
        else ""
    )
    tier_b = "panels" in nums
    return {
        **nums,
        **({"axes": axes} if axes else {}),
        **({"sed": sed} if sed is not None else {}),
        **({"lane": lane} if lane and tier_b else {}),
        **({"triage": triage} if triage and tier_b else {}),
        **(
            {"flagged": True}
            if pd.notna(flagged) and str(flagged).strip().lower() in TRUTHY
            else {}
        ),
    }


def _entry(
    rank: int,
    row: pd.Series[Any],
    meta: dict[str, Any],
    *,
    compact: bool = False,
    wcs: Any,  # noqa: ANN401 astropy WCS has no types.
) -> dict[str, Any]:
    # Compute the stamp's square on the field, which uses the middle colour band's grid.
    x, y = wcs.all_world2pix(row.ra, row.dec, 0)
    h = float(row.half) / float(meta["pixel_scale_arcsec"])
    score = row.get("score", row.get("similarity"))
    about = row.get("description")
    return {
        **_evidence(row),
        **({"description": about} if isinstance(about, str) and about else {}),
        **({"compact": True} if compact else {}),
        "key": row.id,
        "rank": rank,
        # JSON has no NaN, so a blank score goes out as null.
        "score": None
        if score is None or not np.isfinite(float(score))
        else float(score),
        "mosaic": row.field,
        "x0": round(float(x) - h, 2),
        "y0": round(float(y) - h, 2),
        "size": round(2 * h, 2),
        "ra": float(row.ra),
        "dec": float(row.dec),
    }


_PUBLIC_VERDICT_KEYS = ("verdict", "star", "note", "updated")
LIST_MOVE_ARCSEC = 0.3


@dataclass(frozen=True)
class _BundleCatalog:
    mosaics: dict[str, dict[str, Any]]
    rows: dict[str, int]
    obj_sky: dict[str, tuple[float, float]]
    compact_sky: dict[str, dict[str, tuple[float, float]]]


def _read_sky_table(
    path: Path, field: str
) -> tuple[dict[str, int], dict[str, tuple[float, float]]]:
    df = pd.read_csv(path, usecols=["label", "ra", "dec"])
    keys = [f"{field}:{lab}" for lab in df.label]
    rows = {k: i for i, k in enumerate(keys)}
    sky = {
        k: (float(ra), float(dec))
        for k, ra, dec in zip(keys, df.ra, df.dec, strict=True)
    }
    return rows, sky


def _require_cut_file(path: Path, field: str, root: Path) -> Path:
    if not path.is_file():
        msg = (
            f"Field {field} hasn't been cut into {root} yet. "
            "Run jwst-peculiar cut first."
        )
        raise SystemExit(msg)
    return path


def _load_bundle_fields(
    root: Path,
    shown: pd.DataFrame,
    stamps: dict[str, Any],
    *,
    small: npt.NDArray[np.bool_],
    listing: Path,
) -> _BundleCatalog:
    fields = sorted(set(shown.field))
    for f in fields:
        if Path(f).name != f or f in (".", ".."):
            msg = f"Invalid field name {f!r} in {listing.name}."
            raise SystemExit(msg)
    mosaics: dict[str, dict[str, Any]] = {}
    rows: dict[str, int] = {}
    obj_sky: dict[str, tuple[float, float]] = {}
    compact_sky: dict[str, dict[str, tuple[float, float]]] = {}
    for f in fields:
        if (root / f / REDO_MARKER).exists():
            msg = (
                f"Field {f} has an unfinished --redo. Finish cut and "
                f"rebuild {listing.name}."
            )
            raise SystemExit(msg)
        meta = json.loads(
            _require_cut_file(root / f / "field.json", f, root).read_text("utf-8")
        )
        mosaics[f] = {**meta, "preview": f"mosaics/{f}.png"}
        in_field = shown.field.to_numpy() == f
        if not small[in_field].all():
            f_rows, f_sky = _read_sky_table(
                _require_cut_file(root / f / "objects.csv", f, root), f
            )
            rows.update(f_rows)
            obj_sky.update(f_sky)
            stamps[f] = np.load(
                _require_cut_file(root / f / "stamps.npy", f, root), mmap_mode="r"
            )
        compact_csv = root / f / "compact.csv"
        if small[in_field].any() and compact_csv.is_file():
            _, compact_sky[f] = _read_sky_table(compact_csv, f)
    return _BundleCatalog(mosaics, rows, obj_sky, compact_sky)


def _check_sky_match(
    shown: pd.DataFrame,
    small: npt.NDArray[np.bool_],
    *,
    cat: _BundleCatalog,
    listing: Path,
) -> None:
    keys: list[str] = []
    list_ra: list[float] = []
    list_dec: list[float] = []
    cat_ra: list[float] = []
    cat_dec: list[float] = []
    for k, f, ra, dec, is_small in zip(
        shown.id, shown.field, shown.ra, shown.dec, small, strict=True
    ):
        if is_small:
            if f not in cat.compact_sky:
                continue
            pos = cat.compact_sky[f].get(k)
        else:
            pos = cat.obj_sky.get(k)
        if pos is None:
            msg = (
                f"{listing.name} is older than the cut ({k} is missing). "
                "Rebuild this list."
            )
            raise SystemExit(msg)
        keys.append(k)
        list_ra.append(float(ra))
        list_dec.append(float(dec))
        cat_ra.append(pos[0])
        cat_dec.append(pos[1])
    if not keys:
        return
    sep = np.linalg.norm(
        on_sphere(list_ra, list_dec) - on_sphere(cat_ra, cat_dec), axis=1
    )
    moved = np.flatnonzero(~np.isfinite(sep) | (sep > LIST_MOVE_ARCSEC))
    if len(moved):
        bad = keys[int(moved[0])]
        msg = (
            f"{listing.name} is older than the cut ({bad} moved over "
            f'{LIST_MOVE_ARCSEC:.1f}"). Rebuild this list.'
        )
        raise SystemExit(msg)


def _compact_tile_owners(run_dir: Path) -> dict[int, str]:
    owner: dict[int, str] = {}
    for name in (LIST, *(f"compact_{lane}.csv" for lane in SOFT_LANES)):
        path = run_dir / name
        if not path.is_file():
            continue
        try:
            df = pd.read_csv(path, dtype={"id": str})
        except ValueError as exc:
            msg = f"{path.name} is unreadable. Rebuild it."
            raise SystemExit(msg) from exc
        if "id" not in df or "tile" not in df:
            msg = f"{path.name} is missing id or tile. Rebuild it."
            raise SystemExit(msg)
        df = df.dropna(subset=["id", "tile"])
        for k, n in zip(df["id"], df["tile"], strict=True):
            try:
                val = float(n)
            except (TypeError, ValueError, OverflowError) as exc:
                msg = f"{path.name} has a bad tile index ({n!r}). Rebuild it."
                raise SystemExit(msg) from exc
            if not np.isfinite(val) or not val.is_integer():
                msg = f"{path.name} has a bad tile index ({n!r}). Rebuild it."
                raise SystemExit(msg)
            owner.setdefault(int(val), str(k))
    return owner


def _check_tile_owners(
    shown: pd.DataFrame,
    tile: pd.Series[Any],
    *,
    run_dir: Path,
    listing: Path,
) -> None:
    small = tile.notna().to_numpy()
    if not small.any():
        return
    owner = _compact_tile_owners(run_dir)
    for k, n in zip(shown.id[small], tile.loc[small], strict=True):
        if owner.get(int(n), k) != k:
            msg = f"{listing.name} is older than {STAMPS} ({k}). Rebuild this list."
            raise SystemExit(msg)


def _validate_bundle_tiles(
    shown: pd.DataFrame,
    tile: pd.Series[Any],
    *,
    cat: _BundleCatalog,
    n_compact: int,
    listing: Path,
) -> list[ObjectTile]:
    small = tile.notna().to_numpy()
    missing = [
        k for k, s in zip(shown.id, small, strict=True) if not s and k not in cat.rows
    ]
    if missing:
        msg = f"{listing.name} lists {missing[0]}, which isn't in fields/."
        raise SystemExit(msg)
    if small.any():
        idx = tile.loc[small].to_numpy(dtype=np.float64)
        if (
            not np.isfinite(idx).all()
            or not np.all(idx == np.floor(idx))
            or np.any((idx < 0) | (idx >= n_compact))
        ):
            msg = f"{listing.name} has an out-of-range compact tile index."
            raise SystemExit(msg)
    _check_sky_match(shown, small, cat=cat, listing=listing)
    return [
        ObjectTile(k, f, int(n) if s else cat.rows[k], compact=bool(s))
        for k, f, n, s in zip(shown.id, shown.field, tile, small, strict=True)
    ]


def _stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _field_cat_stamps(
    root: Path, fields: Iterable[str]
) -> dict[str, tuple[tuple[int, int] | None, tuple[int, int] | None]]:
    return {
        f: (_stat_sig(root / f / "objects.csv"), _stat_sig(root / f / "compact.csv"))
        for f in fields
    }


def _run_meta(
    cfg: Config, listing: Path, tiles: list[ObjectTile], *, writable: bool
) -> tuple[str, dict[str, Any]]:
    run_id = f"{cfg.name} {listing.stem}"
    st = listing.stat()
    rev_h = hashlib.sha256(
        f"{listing.resolve()}\0{st.st_mtime_ns}\0{len(tiles)}".encode()
    )
    for t in tiles:
        rev_h.update(f"\0{t.key}".encode())
    rev = rev_h.hexdigest()[:12]
    meta: dict[str, Any] = {
        "id": run_id,
        "name": run_id,
        "rev": rev,
        "created": datetime.fromtimestamp(st.st_mtime, UTC).isoformat(),
    }
    if writable:
        meta["scope"] = hashlib.sha256(str(cfg.out.resolve()).encode()).hexdigest()[:8]
    return rev, meta


def _read_listing(listing: Path) -> pd.DataFrame:
    try:
        shown = pd.read_csv(listing, dtype={"id": str, "field": str})
    except ValueError as exc:
        msg = f"{listing.name} is empty or unreadable. Rebuild this list."
        raise SystemExit(msg) from exc
    for col in ("id", "field", "ra", "dec", "half"):
        if col not in shown or shown[col].isna().any():
            msg = f"Every row of {listing.name} needs {col}."
            raise SystemExit(msg)
    return shown


class ObjectBundle:
    """Expose the objects in one list in the layout the viewer reads for a run."""

    def __init__(self, cfg: Config, listing: Path, *, writable: bool) -> None:
        """Read the list and every field it draws on."""
        self.run_dir = cfg.out
        self.root = cfg.out / "fields"
        self._listing = listing
        self._listing_stamp = _stat_sig(listing)
        shown = _read_listing(listing)
        tile = shown.get("tile", pd.Series(np.nan, index=shown.index))
        small = tile.notna().to_numpy()
        stamps_path = cfg.out / STAMPS
        if small.any() and not stamps_path.is_file():
            msg = f"Missing {stamps_path}. Run jwst-peculiar compact first."
            raise SystemExit(msg)
        self._compact = np.load(stamps_path, mmap_mode="r") if small.any() else None
        self._stamps: dict[str, Any] = {}
        self._io_lock = threading.RLock()
        self._png_cache: OrderedDict[int, bytes] = OrderedDict()
        self._closed = False
        self._cat_stamps = _field_cat_stamps(self.root, sorted(set(shown.field)))
        try:
            cat = _load_bundle_fields(
                self.root, shown, self._stamps, small=small, listing=listing
            )
            n_compact = len(self._compact) if self._compact is not None else 0
            self.tiles = _validate_bundle_tiles(
                shown,
                tile,
                cat=cat,
                n_compact=n_compact,
                listing=listing,
            )
            _check_tile_owners(shown, tile, run_dir=cfg.out, listing=listing)
        except BaseException:
            self.close()
            raise
        self._init_index(
            cfg, listing, shown, small=small, mosaics=cat.mosaics, writable=writable
        )

    def _init_index(  # noqa: PLR0913 Internal init helper.
        self,
        cfg: Config,
        listing: Path,
        shown: pd.DataFrame,
        *,
        small: npt.NDArray[np.bool_],
        mosaics: dict[str, dict[str, Any]],
        writable: bool,
    ) -> None:
        wcs_by_field = {f: WCS(m["wcs"]) for f, m in mosaics.items()}
        self.tile_keys = frozenset(t.key for t in self.tiles)
        self._field_by_key = {t.key: t.field for t in self.tiles}
        entries = [
            _entry(
                _rank(shown.iloc[i], i + 1),
                shown.iloc[i],
                mosaics[shown.field.iloc[i]],
                compact=bool(small[i]),
                wcs=wcs_by_field[shown.field.iloc[i]],
            )
            for i in range(len(shown))
        ]
        self.rev, run_meta = _run_meta(cfg, listing, self.tiles, writable=writable)
        self.index: dict[str, Any] = {
            "version": 1,
            "writable": writable,
            "run": run_meta,
            "mosaics": mosaics,
            "tiles": entries,
        }

    def stale_reason(self, key: str) -> str | None:
        """Return a conflict message if `key`'s field or list changed since load."""
        field = self._field_by_key.get(key)
        if field is None:
            return None
        want = self._cat_stamps.get(field)
        now = (
            _stat_sig(self.root / field / "objects.csv"),
            _stat_sig(self.root / field / "compact.csv"),
        )
        reason: str | None = None
        if (self.root / field / REDO_MARKER).exists():
            reason = (
                f"Field {field} has an unfinished --redo. "
                "Rebuild this list, restart view, and reload to save verdicts"
            )
        elif now != want:
            reason = (
                f"Field {field} changed on disk since this viewer opened. "
                "Rebuild this list, restart view, and reload to save verdicts"
            )
        elif want == (None, None) and _stat_sig(self._listing) != self._listing_stamp:
            reason = (
                f"{self._listing.name} changed on disk since this viewer opened. "
                "Restart view and reload to save verdicts"
            )
        return reason

    def close(self) -> None:
        """Close any memory-mapped stamp arrays opened for this list."""
        with self._io_lock:
            self._closed = True
            self._png_cache.clear()
            arrays = [*self._stamps.values(), self._compact]
            self._stamps.clear()
            self._compact = None
            for arr in arrays:
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    mm.close()

    def _png(self, i: int) -> bytes:
        with self._io_lock:
            if self._closed:
                msg = f"tiles/{i:06d}.png"
                raise FileNotFoundError(msg)
            cached = self._png_cache.get(i)
            if cached is not None:
                self._png_cache.move_to_end(i)
                return cached
            tile = self.tiles[i]
            if tile.compact and self._compact is not None:
                stamp = self._compact[tile.row]
            else:
                stamp = self._stamps[tile.field][tile.row]
            # The stamp's first row is lowest; the viewer wants top row first.
            out = io.BytesIO()
            Image.fromarray(np.asarray(stamp[::-1])).save(out, "png")
            data = out.getvalue()
            self._png_cache[i] = data
            if len(self._png_cache) > 64:  # noqa: PLR2004 Bounded LRU keeps RAM tiny.
                self._png_cache.popitem(last=False)
            return data

    def read(self, path: str) -> tuple[bytes, str]:
        """Read one viewer path."""
        folder, _, name = path.partition("/")
        if path in ("index.json", "verdicts.json"):
            data = self.index if path == "index.json" else read_verdicts(self.run_dir)
            return json.dumps(data, allow_nan=False).encode(), "application/json"
        if folder == "mosaics" and name.endswith(".png"):
            field = name[:-4]
            if field in self.index["mosaics"]:
                return (self.root / field / "field.png").read_bytes(), "image/png"
        if folder != "tiles" or not name.endswith(".png"):
            raise FileNotFoundError(path)
        stem = name[:-4]
        if not stem.isascii() or not stem.isdigit() or int(stem) >= len(self.tiles):
            raise FileNotFoundError(path)
        return self._png(int(stem)), "image/png"

    def paths(self) -> Iterator[str]:
        """List every path the viewer can ask this list for."""
        yield "index.json"
        yield "verdicts.json"
        for i in range(len(self.tiles)):
            yield f"tiles/{i:06d}.png"
        for f in self.index["mosaics"]:
            yield f"mosaics/{f}.png"


def export(bundle: ObjectBundle, out_dir: Path, app_dir: Path | None = None) -> int:
    """Write the list under out_dir/run/, with the viewer app beside it when given."""
    out_dir = Path(out_dir)
    run_out = out_dir / "run"
    if (
        out_dir.is_dir()
        and any(out_dir.iterdir())
        and not (run_out / "index.json").is_file()
    ):
        msg = (
            f"{out_dir} isn't empty and isn't an earlier export, so nothing was "
            "written. Pick a new folder."
        )
        raise SystemExit(msg)
    # Read verdicts before removing the old export so a corrupt CSV does not leave
    # an incomplete site behind.
    all_v = read_verdicts(bundle.run_dir)
    scoped_v = {
        k: {f: v[f] for f in _PUBLIC_VERDICT_KEYS if f in v}
        for k, v in all_v.items()
        if k in bundle.tile_keys
    }
    verdicts_bytes = json.dumps(scoped_v, allow_nan=False).encode()
    # Remove only the folders an export writes so a CNAME or similar file stays.
    for ours in (run_out, out_dir / "assets"):
        if ours.exists():
            shutil.rmtree(ours)
    if app_dir is not None:
        shutil.copytree(app_dir, out_dir, dirs_exist_ok=True)
    bundle.index["writable"] = False
    bundle.index["run"].pop("scope", None)
    n = 0
    for path in bundle.paths():
        if path == "verdicts.json":
            data = verdicts_bytes
        else:
            data, _ = bundle.read(path)
        dest = run_out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        n += 1
    # GitHub Pages runs Jekyll otherwise, which is slow on a thousand files and does
    # nothing here.
    (out_dir / ".nojekyll").touch()
    return n


def add_site_meta(bundle: ObjectBundle, out_dir: Path, site_url: str) -> None:
    """Make an exported list findable once it is hosted at `site_url`."""
    out_dir = Path(out_dir)
    url = site_url.rstrip("/") + "/"
    run = bundle.index["run"]
    title = f"{run['name']} \u00b7 jwst-peculiar"
    desc = (
        f"The {len(bundle.index['tiles'])} oddest objects in {run['name']} as ranked "
        "by jwst-peculiar, which finds odd galaxies in James Webb Space Telescope "
        "images. Step through their colour stamps with RA and Dec."
    )
    _social_card(bundle, out_dir / "social.png")
    page = (out_dir / "index.html").read_text(encoding="utf-8")
    page = re.sub(
        r"<title>.*?</title>",
        lambda _: f"<title>{html.escape(title)}</title>",
        page,
        count=1,
    )
    for attr, value in (
        ('name="description"', desc),
        ('property="og:title"', title),
        ('property="og:description"', desc),
    ):
        page = _set_meta(page, attr, value)
    ld = {
        "@context": "https://schema.org",
        "@type": "WebApplication",
        "name": title,
        "url": url,
        "description": desc,
        "applicationCategory": "Science",
        "operatingSystem": "Any current browser",
        "isAccessibleForFree": True,
        "image": url + "social.png",
    }
    page = re.sub(
        r"[ \t]*</head>",
        lambda _: _head_tags(url, run["name"], ld),
        page,
        count=1,
        flags=re.IGNORECASE,
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    (out_dir / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"  <url><loc>{html.escape(url)}</loc>"
        f"<lastmod>{run['created'][:10]}</lastmod></url>\n"
        "</urlset>\n",
        encoding="utf-8",
    )


def _set_meta(page: str, attr: str, value: str) -> str:
    escaped = html.escape(value)
    return re.sub(
        # Match across lines too because the built page wraps its longer tags.
        rf'(<meta\s+{attr}\s+content=")[^"]*(")',
        lambda m: m.group(1) + escaped + m.group(2),
        page,
        count=1,
    )


def _head_tags(url: str, name: str, ld: dict[str, Any]) -> str:
    url = html.escape(url)
    # Escape '<' so </script> or <!--<script> cannot break out of the block.
    data = json.dumps(ld).replace("<", "\\u003c")
    return "\n".join([
        f'    <link rel="canonical" href="{url}" />',
        f'    <meta property="og:url" content="{url}" />',
        f'    <meta property="og:image" content="{url}social.png" />',
        '    <meta property="og:image:width" content="1200" />',
        '    <meta property="og:image:height" content="630" />',
        f'    <meta property="og:image:alt" content="{html.escape(name)}" />',
        f'    <meta name="twitter:image" content="{url}social.png" />',
        f'    <script type="application/ld+json">{data}</script>',
        "  </head>",
    ])


def _social_card(bundle: ObjectBundle, path: Path) -> None:
    """Save a 1200x630 crop of the top object's preview, or its tile if blank."""
    if not bundle.index["tiles"]:
        return
    top = bundle.index["tiles"][0]
    preview, _ = bundle.read(f"mosaics/{top['mosaic']}.png")
    with Image.open(io.BytesIO(preview)) as src:
        im = src.convert("RGB")
        lit = np.asarray(im.convert("L")) > 0
        if np.any(lit):
            box = _card_box(
                lit,
                top,
                bundle.index["mosaics"][top["mosaic"]]["shape"][0],
            )
            card = im.crop(box).resize((1200, 630), Image.Resampling.LANCZOS)
        else:
            tile_bytes, _ = bundle.read("tiles/000000.png")
            with Image.open(io.BytesIO(tile_bytes)) as t_src:
                tile_im = t_src.convert("RGB")
                scale = min(1200 / max(tile_im.width, 1), 630 / max(tile_im.height, 1))
                w = max(1, round(tile_im.width * scale))
                h = max(1, round(tile_im.height * scale))
                card = Image.new("RGB", (1200, 630), (12, 13, 16))
                card.paste(
                    tile_im.resize((w, h), Image.Resampling.LANCZOS),
                    ((1200 - w) // 2, (630 - h) // 2),
                )
    card.save(path, optimize=True)


def _card_box(
    lit: npt.NDArray[np.bool_], top: dict[str, Any], h_field: int
) -> tuple[int, int, int, int]:
    height, width = lit.shape
    scale = height / h_field
    cx = (top["x0"] + top["size"] / 2) * scale
    cy = (h_field - top["y0"] - top["size"] / 2) * scale
    # Half the field's height keeps the card on the field, clear of gaps between
    # detectors, and still shows plenty of sky around the object.
    h = max(1, min(height // 2, round(width * 630 / 1200)))
    w = max(1, min(width, round(h * 1200 / 630)))
    # Keep the crop off blank columns and rows, like the gap between NIRCam's modules.
    left = _card_start(lit.mean(axis=0), cx, w)
    upper = _card_start(lit.mean(axis=1), cy, h)
    return left, upper, left + w, upper + h


def _card_start(lit: npt.NDArray[np.floating[Any]], centre: float, length: int) -> int:
    lo, hi = lit_span(lit, centre, length)
    return int(min(max(centre - length / 2, lo), hi - length))


def lit_span(
    lit: npt.NDArray[np.floating[Any]], centre: float, length: int
) -> tuple[int, int]:
    """Find the run of indices around `centre` that is lit, 5 at a time."""
    nz = lit[lit > 0]
    if not len(nz):
        return 0, len(lit)
    good = np.convolve(lit, np.ones(5) / 5, mode="same") >= 0.25 * np.median(nz)
    i = min(max(int(centre), 0), len(lit) - 1)
    if not good[i]:
        return 0, len(lit)
    start, end = i, i + 1
    while start > 0 and good[start - 1]:
        start -= 1
    while end < len(lit) and good[end]:
        end += 1
    return (start, end) if end - start >= length else (0, len(lit))


def main(cfg: Config, argv: list[str]) -> int:
    """Serve a list in the viewer, or export it as a static site."""
    p = argparse.ArgumentParser(prog="jwst-peculiar view CONFIG")
    p.add_argument(
        "--list",
        default="rank.csv",
        help="Select a list in the run folder (rank.csv by default, or discover.csv, "
        "compact.csv, colour.csv, sample.csv, or like.csv).",
    )
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", dest="browser", action="store_false")
    p.add_argument(
        "--export", type=Path, default=None, help="Write a static site here."
    )
    p.add_argument(
        "--site-url",
        default=None,
        help="Set the hosted site URL for the social card when using --export.",
    )
    p.add_argument("--name", default=None, help="Set the list's name in the viewer.")
    a = p.parse_args(argv)
    if not 0 <= a.port <= 65535:  # noqa: PLR2004 TCP port range.
        p.error("--port must be between 0 and 65535")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    listing = cfg.out / a.list
    if not listing.is_file():
        msg = (
            f"There's no {listing} yet. "
            "Run jwst-peculiar rank, discover, like, or compact first."
        )
        raise SystemExit(msg)
    app = built_viewer()
    bundle = ObjectBundle(cfg, listing, writable=a.export is None)
    if a.name:
        bundle.index["run"]["name"] = a.name
    try:
        if a.export is not None:
            export(bundle, a.export, app)
            if a.site_url:
                add_site_meta(bundle, a.export, a.site_url)
        else:
            serve(bundle, port=a.port, browser=a.browser)
    finally:
        bundle.close()
    return 0
