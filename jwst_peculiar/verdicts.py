"""Read and save viewer verdicts in verdicts.csv inside the run folder."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import UTC, datetime
import os
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any
import uuid

if TYPE_CHECKING:
    from collections.abc import Generator

VERDICTS = ("interesting", "artifact", "known", "not_anomalous")
_FIELDS = ["key", "verdict", "star", "note", "updated"]
# A save takes milliseconds, so a lock this old was left by a viewer that died.
STALE_LOCK = 10.0
_REPLACE_TRIES = 10
csv.field_size_limit(1 << 20)


def _reap_stale(lock: Path) -> bool:
    try:
        if time.time() - lock.stat().st_mtime <= STALE_LOCK:
            return False
        # Claim before unlinking so Windows rejects a still-open lock and concurrent
        # reapers do not unlink a fresh lock someone else just created.
        gone = lock.with_name(f"{lock.name}.{uuid.uuid4().hex[:8]}.stale")
        lock.rename(gone)
    except (FileNotFoundError, PermissionError):
        return False
    gone.unlink(missing_ok=True)
    return True


def _take(lock: Path) -> int:
    start = time.monotonic()
    while True:
        try:
            return os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError):
            if _reap_stale(lock):
                continue
            if time.monotonic() - start > 2 * STALE_LOCK:
                msg = f"{lock} is held by another viewer or the folder is read-only."
                raise OSError(msg) from None
            time.sleep(0.02)


def _replace(src: Path, dst: Path) -> None:
    # Windows can briefly refuse a rename while a reader or scanner has dst open.
    for attempt in range(_REPLACE_TRIES):
        try:
            src.replace(dst)
        except PermissionError:
            if attempt == _REPLACE_TRIES - 1:
                raise
            time.sleep(0.02)
        else:
            return


@contextmanager
def _locked(run_dir: Path) -> Generator[None]:
    # Two viewers on one run each read, change, and write the whole file.
    lock = run_dir / "verdicts.csv.lock"
    fd = _take(lock)
    try:
        yield
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def read_verdicts(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Read the verdicts saved in a run folder."""
    path = Path(run_dir) / "verdicts.csv"
    if not path.is_file():
        return {}
    # A spreadsheet saving CSV as UTF-8 puts a byte order mark before the header.
    with path.open(newline="", encoding="utf-8-sig") as f:
        return {
            row["key"]: {
                **{k: v for k, v in row.items() if k not in _FIELDS and k},
                "verdict": row["verdict"] or None,
                "star": row["star"] == "1",
                "note": row["note"],
                "updated": row["updated"],
            }
            for row in csv.DictReader(f)
        }


def save_verdict(
    run_dir: Path,
    key: str,
    verdict: str | None,
    *,
    star: bool = False,
    note: str = "",
) -> str:
    """Write one verdict into verdicts.csv."""
    if verdict is not None and verdict not in VERDICTS:
        msg = f"Unknown verdict {verdict!r}, expected one of {VERDICTS} or null"
        raise ValueError(msg)
    run_dir = Path(run_dir)
    with _locked(run_dir):
        return _save(run_dir, key, verdict, star=star, note=note)


def _save(
    run_dir: Path, key: str, verdict: str | None, *, star: bool, note: str
) -> str:
    try:
        rows = read_verdicts(run_dir)
    except (ValueError, KeyError, csv.Error) as exc:
        msg = f"Existing verdicts.csv could not be read: {exc}"
        raise OSError(msg) from exc
    updated = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    mine = {k: v for k, v in rows.get(key, {}).items() if k not in _FIELDS}
    if verdict is None and not star and not note and not any(mine.values()):
        rows.pop(key, None)
    else:
        rows[key] = {
            **mine,
            "verdict": verdict,
            "star": star,
            "note": note,
            "updated": updated,
        }
    extra = dict.fromkeys(k for r in rows.values() for k in r if k not in _FIELDS)
    tag = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    tmp = run_dir / f"verdicts.csv.{tag}.tmp"
    try:
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[*_FIELDS, *extra])
            w.writeheader()
            for k in sorted(rows):
                r = rows[k]
                w.writerow({
                    **r,
                    "key": k,
                    "verdict": r["verdict"] or "",
                    "star": int(r["star"]),
                })
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, run_dir / "verdicts.csv")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return updated
