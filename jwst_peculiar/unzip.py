"""Expand every .gz mosaic in a folder and delete the .gz via `unzip FOLDER`.

astropy cannot memory-map a .fits.gz, so a big one would have to fit in RAM.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import shutil


def decompress_dir(base_dir: Path) -> int:
    """Expand each .fits.gz in `base_dir` to .fits and delete the .gz."""
    if not base_dir.is_dir():
        msg = f"{base_dir} isn't a folder."
        raise SystemExit(msg)
    gz_paths = sorted(
        p
        for p in base_dir.iterdir()
        if p.is_file() and p.name.lower().endswith(".fits.gz")
    )
    expanded = 0
    for gz_path in gz_paths:
        out_path = gz_path.with_suffix("")
        if out_path.exists():
            print(f"keeping existing {out_path.name}", flush=True)
            continue
        print(f"expanding {gz_path.name}", flush=True)
        # Write under another name until the file is whole so a broken archive or a
        # Ctrl+C does not leave half a FITS file that `cut` would open.
        part = out_path.with_name(out_path.name + ".part")
        try:
            with gzip.open(gz_path, "rb") as f_in, part.open("wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        part.replace(out_path)
        gz_path.unlink()
        expanded += 1
    return expanded


def main(argv: list[str]) -> int:
    """Expand the archives in the folder named on the command line."""
    p = argparse.ArgumentParser(prog="jwst-peculiar unzip FOLDER")
    p.add_argument("folder", type=Path)
    n = decompress_dir(p.parse_args(argv).folder)
    print(f"expanded {n} files")
    return 0
