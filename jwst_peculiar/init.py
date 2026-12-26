"""Write a config for a folder of NIRCam mosaics via `init FOLDER CONFIG`.

The field is what remains of each file name around its filter after removing
`_nircam` or `_clear`, or the part that varies when the field comes after the
filter.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import re

from astropy.io import fits
import yaml

from jwst_peculiar.config import (
    BYTES_PER_PIXEL,
    HUB,
    MIRI_MIN_UM,
    RGB,
    SW_LW_SPLIT_UM,
    Settings,
    band_wavelength,
    is_medium_band,
    is_miri,
    sort_bands,
    tile_side,
)

BAND = re.compile(r"f(\d{3,4})[wmn]2?", re.IGNORECASE)
COMPACT = Settings().compact_bands
NOISE = re.compile(r"([-_](nircam|miri|clear))+$", re.IGNORECASE)
SEPARATORS = "-_."
IMAGE_AXES = 2
# A field needing more than twice this for `cut` is cut in tiles of about this
# size.
TILE_BYTES = 4e9
# Match auxiliary maps that sit beside a mosaic and cover the same fields.
AUXILIARY = re.compile(
    r"[-_.](wht|err|var|exp|ctx|con|rms|weight|mask)[-_.]", re.IGNORECASE
)


def _microns(band: str) -> float:
    w = band_wavelength(band)
    return w if w is not None else float("inf")


def split_name(name: str) -> tuple[str, str, str] | None:
    """Split a mosaic's file name into its field, pattern, and known JWST band."""
    hits = [m for m in BAND.finditer(name) if band_wavelength(m.group(0)) is not None]
    if not hits:
        return None
    m = hits[-1]
    before, band, after = name[: m.start()], m.group(0).lower(), name[m.end() :]
    field = NOISE.sub("", before.rstrip("-_"))
    if not field:
        return None
    # `{BAND}` fills in capitals for file systems where case matters.
    slot = "{BAND}" if m.group(0).isupper() else "{band}"
    return field, "{field}" + before[len(field) :] + slot + after, band


def _nearest(bands: list[str], microns: float) -> str:
    pool = [b for b in bands if not is_miri(b)] if microns < MIRI_MIN_UM else bands
    pool = pool or bands
    same_side = [
        b
        for b in pool
        if not is_medium_band(b)
        and (_microns(b) >= SW_LW_SPLIT_UM) == (microns >= SW_LW_SPLIT_UM)
    ]
    return min(same_side or pool, key=lambda b: abs(_microns(b) - microns))


def colours(bands: list[str]) -> tuple[str, str, str]:
    """Pick the red, green, and blue bands, where red is also the detection band."""
    red = _nearest(bands, 2.77)
    green = _nearest([b for b in bands if b != red], 1.5)
    blue = min((b for b in bands if b not in {red, green}), key=_microns)
    return red, green, blue


Seen = dict[str, dict[str, set[str]]]


def _after_band(seen: Seen) -> Seen:
    # Names that put the field after the filter leave one identical field per pattern.
    names = {
        p.replace("{field}", f): b for p, fs in seen.items() for f, b in fs.items()
    }
    if len(names) <= 1 or any(len(fs) > 1 for fs in seen.values()):
        return seen
    pre = os.path.commonprefix(list(names))  # noqa: RUF071 names, not paths, character by character
    pre = pre[: max(pre.rfind(c) for c in SEPARATORS) + 1]
    suf = os.path.commonprefix([n[::-1] for n in names])[::-1]  # noqa: RUF071 as above
    cut = [i for i in (suf.find(c) for c in SEPARATORS) if i >= 0]
    suf = suf[min(cut) :] if cut else ""
    named = "{band}" in pre + suf or "{BAND}" in pre + suf
    if not named or len(pre) + len(suf) >= min(map(len, names)):
        return seen
    out: Seen = defaultdict(lambda: defaultdict(set))
    for name, bands in names.items():
        out[pre + "{field}" + suf][name[len(pre) : len(name) - len(suf)]] |= bands
    return out


def _scan(folder: Path) -> Seen:
    seen: Seen = defaultdict(lambda: defaultdict(set))
    if not folder.is_dir():
        return seen
    for path in sorted(folder.iterdir()):
        if not path.is_file() or not path.name.lower().endswith((".fits", ".fits.gz")):
            continue
        got = split_name(path.name)
        if got:
            field, pattern, band = got
            seen[pattern][field].add(band)
    science = {p: fs for p, fs in seen.items() if not AUXILIARY.search(p)}
    return _after_band(science or seen)


def _image_hdu(path: Path) -> int:
    # DJA and JADES mosaics keep the image in the primary HDU, while MAST mosaics keep
    # it in the next HDU.
    try:
        primary = fits.getheader(path, 0)
    except OSError:
        return 1
    return 0 if primary.get("NAXIS") == IMAGE_AXES else 1


def guess(folder: Path, *, all_bands: bool = False) -> dict[str, object]:
    """Work out a config's pattern, bands, detect band, and colour from file names."""
    seen = _scan(folder)
    if not seen:
        msg = f"No .fits or .fits.gz in {folder} has a filter like f277w in its name."
        raise SystemExit(msg)
    pattern = max(seen, key=lambda p: sum(map(len, seen[p].values())))
    fields = seen[pattern]
    common: list[str] = list(sort_bands(set.intersection(*fields.values())))
    if len(common) < len(RGB):
        msg = f"The fields in {folder} share only {common}, and a colour stamp needs 3."
        raise SystemExit(msg)
    detect, green, blue = colours(common)
    keep = (
        set(common)
        if all_bands
        else {detect, green, blue} | {b for b in COMPACT if b in common}
    )
    out: dict[str, object] = {
        "name": folder.resolve().name,
        "out": f"runs/{folder.resolve().name}",
        "pattern": f"{folder.resolve().name}/{pattern}",
        "bands": list(sort_bands(keep)),
        "detect": detect,
        # Sort reddest first because with nothing bluer left the third band is the
        # reddest.
        "colour": sorted([detect, green, blue], key=_microns, reverse=True),
    }
    # The published models were trained on these bands and no others.
    if out["colour"] == ["f277w", "f150w", "f115w"]:
        out["label_model"] = str(HUB)
    if all(b in common for b in COMPACT):
        out["artefacts"] = str(HUB)
    if len(fields) == 1:
        out["fields"] = list(fields)
    one = min(fields)
    paths = {
        b: folder / pattern.format(field=one, band=b, BAND=b.upper()) for b in keep
    }
    return out | _reading(paths, detect)


def _reading(paths: dict[str, Path], detect: str) -> dict[str, int]:
    # Return the image HDU and tile size where they are not the defaults.
    hdu = _image_hdu(paths[detect])
    tile = _tile(list(paths.values()), paths[detect], hdu)
    return ({"hdu": 0} if hdu == 0 else {}) | ({"tile": tile} if tile else {})


def _tile(paths: list[Path], det: Path, hdu: int) -> int:
    # Return a tile side in detection pixels that keeps `cut` near TILE_BYTES, or 0 for
    # none.
    try:
        shapes = [fits.getheader(p, hdu) for p in paths]
        h = fits.getheader(det, hdu)
    except (OSError, KeyError, IndexError):
        return 0
    need = BYTES_PER_PIXEL * sum(int(x["NAXIS1"]) * int(x["NAXIS2"]) for x in shapes)
    if need <= 2 * TILE_BYTES:
        return 0
    side = tile_side(int(h["NAXIS1"]), int(h["NAXIS2"]), TILE_BYTES / need)
    return max(2000, int(side) // 1000 * 1000)


def main(argv: list[str] | None = None) -> int:
    """Write a config for a folder of mosaics next to it."""
    p = argparse.ArgumentParser(prog="jwst-peculiar init FOLDER CONFIG")
    p.add_argument("folder", type=Path, help="Specify the folder of mosaics.")
    p.add_argument(
        "config",
        type=Path,
        help="Specify the config file to write beside the folder.",
    )
    p.add_argument(
        "--all-bands",
        action="store_true",
        help="Keep every filter shared by all fields, including medium and MIRI bands.",
    )
    a = p.parse_args(argv)
    if a.config.exists():
        msg = f"{a.config} is already there, so it was left alone."
        raise SystemExit(msg)
    keys = guess(a.folder, all_bands=a.all_bands)
    keys["name"] = a.config.stem
    keys["out"] = f"runs/{a.config.stem}"
    if a.config.resolve().parent != a.folder.resolve().parent:
        keys["pattern"] = (
            a.folder.resolve() / str(keys["pattern"]).split("/", 1)[1]
        ).as_posix()
    a.config.write_text(yaml.safe_dump(keys, sort_keys=False), encoding="utf-8")
    print(f"Wrote {a.config}. Run jwst-peculiar check {a.config} next.")
    return 0
