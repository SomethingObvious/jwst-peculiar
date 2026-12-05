"""Bundle existing JWST tile caches into one tar for fast Colab local-SSD loading.

Reading thousands of small files over Drive FUSE wastes GPU compute units waiting on
I/O. Packing them into a single uncompressed tar lets Colab copy everything to local
NVMe in one sequential read before the GPU work starts.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tarfile

DEFAULT_PATTERNS = (
    "art_tiles.npz",
    "art_tiles_snr.npy",
    "art_fresh.npz",
    "art_planted.npz",
    "art_planted_faint.npz",
    "labels/extra_tiles/*.npz",
)


def collect_files(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    """Return existing files under ``root`` matching ``patterns`` in sorted order."""
    found: list[Path] = []
    seen: set[Path] = set()
    for pat in patterns:
        for path in sorted(root.glob(pat)):
            if path.is_file() and path not in seen:
                seen.add(path)
                found.append(path)
    return found


def pack_tar(
    root: Path, dest: Path, patterns: tuple[str, ...] = DEFAULT_PATTERNS
) -> int:
    """Write matched files under ``root`` into an uncompressed tar at ``dest``."""
    files = collect_files(root, patterns)
    if not files:
        msg = f"No files matched under {root}."
        raise SystemExit(msg)
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with tarfile.open(dest, "w") as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(root).as_posix())
            total += path.stat().st_size
    sys.stdout.write(f"wrote {len(files)} files ({total / 1e6:.1f} MB) to {dest}\n")
    return len(files)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI to pack local caches before uploading to Drive."""
    p = argparse.ArgumentParser(description="Pack JWST caches into one tar for Colab.")
    p.add_argument(
        "source",
        type=Path,
        help="Specify the folder containing tile caches or rawfits.",
    )
    p.add_argument("dest", type=Path, help="Specify the output .tar file path.")
    p.add_argument(
        "--stamps",
        action="store_true",
        help="Pack fields/*/stamps.npy and objects.csv instead of artefact caches.",
    )
    a = p.parse_args(argv)
    patterns = (
        ("fields/*/stamps.npy", "fields/*/objects.csv", "fields/*/compact.csv")
        if a.stamps
        else DEFAULT_PATTERNS
    )
    pack_tar(a.source.resolve(), a.dest.resolve(), patterns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
