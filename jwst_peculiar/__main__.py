"""Allow `python -m jwst_peculiar` to run the command line."""

from __future__ import annotations

from jwst_peculiar.cli import main

raise SystemExit(main())
