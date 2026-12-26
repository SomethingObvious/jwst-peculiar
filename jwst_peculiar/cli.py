"""Run the `jwst-peculiar` command one step of the object search at a time.

Each step's module is imported only when it runs, so `--help` does not wait for torch.
"""

from __future__ import annotations

import argparse
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import io
from pathlib import Path
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from jwst_peculiar.config import Config

STEPS = (
    "init",
    "unzip",
    "check",
    "run",
    "cut",
    "embed",
    "rank",
    "discover",
    "like",
    "label",
    "view",
    "compact",
)
STEP_HELP = """steps:
  init     write a config from a folder of mosaics (give the folder for CONFIG)
  unzip    expand the .gz mosaics in a folder (give the folder for CONFIG)
  check    say what the config finds and anything wrong with it
  run      run check, cut, embed, rank, plus colour and compact when all four
           compact bands are present
  cut      find sources, flag artefacts, and cut stamps
  embed    compute Zoobot embeddings of the stamps on the GPU if there is one
  rank     build the rarity list (weighted by the label model after `label`
           or with `label_model:` set), or list odd colours with --colour
  discover build the multi-axis EVT discovery queue with diverse
           explore/exploit lanes
  like     find the objects that look most like the ones you give
  label    fit the label model on the verdicts given in the viewer
  view     open a list in the browser
  compact  rank unstamped detection-band sources (S/N >= 10) and small or
           star-like F444W-only sources

jwst-peculiar STEP --help shows a step's own options."""


def run(cfg: Config, rest: list[str]) -> int:
    """Run every step in turn and stop at the first that fails."""
    steps = [("check", []), ("cut", rest), ("embed", []), ("rank", ["rank"])]
    if import_module("jwst_peculiar.compact").has_bands(cfg):
        steps += [("rank", ["rank", "--colour"]), ("compact", [])]
    for name, args in steps:
        step: Callable[[Config, list[str]], int] = import_module(
            f"jwst_peculiar.{name}"
        ).main
        code = step(cfg, args)
        if code:
            return code
    return 0


def _step(step: str, rest: list[str]) -> int:
    if step in {"init", "unzip"}:
        # These steps take a folder rather than a config.
        folder_step: Callable[[list[str]], int] = import_module(
            f"jwst_peculiar.{step}"
        ).main
        return folder_step(rest)
    from jwst_peculiar.config import Config, read_config  # noqa: PLC0415 loads astropy

    asks = bool({"-h", "--help"} & set(rest))
    # A step's options can be looked up before there is a config to give it.
    if asks:
        cfg = Config("help", Path(), "{field}_{band}")
        step_args = rest[1:] if rest and not rest[0].startswith("-") else rest
    else:
        cfg = read_config(Path(rest[0]))
        step_args = rest[1:]
    if step == "run" and not asks:
        return run(cfg, step_args)
    # run's own help is cut's because run passes its options to cut.
    module = {"run": "cut", "like": "rank", "label": "rank"}.get(step, step)
    func: Callable[[Config, list[str]], int] = import_module(
        f"jwst_peculiar.{module}"
    ).main
    # rank, like, and label share a module that takes the step as its first argument.
    return func(cfg, [step, *step_args] if module == "rank" else step_args)


def _pkg_version() -> str:
    try:
        return version("jwst-peculiar")
    except PackageNotFoundError:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    """Run one step of the object search."""
    # Piped output on Windows uses the ANSI code page, so printing a path with
    # other letters in it would crash. This escapes them the way stderr does.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(
        prog="jwst-peculiar",
        description="Find odd objects in JWST NIRCam mosaics.",
        epilog=STEP_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"jwst-peculiar {_pkg_version()}",
    )
    p.add_argument("step", choices=STEPS)
    p.add_argument(
        "rest",
        nargs=argparse.REMAINDER,
        metavar="CONFIG ...",
        help="the survey's YAML config (or its folder for init and unzip) and options",
    )
    a = p.parse_args(argv)
    if a.step not in {"init", "unzip"} and not a.rest:
        p.error("the following arguments are required: config")
    try:
        return _step(a.step, a.rest)
    except PermissionError as err:
        sys.stderr.write(
            f"jwst-peculiar: permission denied ({err}). "
            "Close the viewer or any app using these files and try again.\n"
        )
        return 1
    except KeyboardInterrupt:
        # Every step writes its outputs whole, so a rerun picks up where this left off.
        sys.stderr.write("jwst-peculiar: stopped.\n")
        return 130
