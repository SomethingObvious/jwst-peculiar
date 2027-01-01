"""Provide the local server behind `view` to serve a list and save its verdicts."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
from pathlib import Path
import re
import sys
import threading
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser

from typing_extensions import override

from jwst_peculiar.verdicts import KEEP, save_verdict

if TYPE_CHECKING:
    from jwst_peculiar.view import ObjectBundle

APP_DIR = Path(__file__).resolve().parent / "viewer_static"
# Fixed web asset types avoid broken Windows registry overrides for .js/.css.
_MIME: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".woff2": "font/woff2",
}
logger = logging.getLogger(__name__)
_LOCAL_HOST_RE = re.compile(r"^(?:127\.0\.0\.1|localhost)(?::(\d{1,5}))?$")
_MAX_PORT = 65535


class _ConflictError(Exception):
    """Raised when a stale tab requests or posts against an older list revision."""


def built_viewer() -> Path:
    """Return the folder of the built viewer."""
    if not (APP_DIR / "index.html").is_file():
        msg = (
            f"The viewer isn't built, as {APP_DIR / 'index.html'} is missing. "
            "Run `npm ci && npm run build` in web/."
        )
        raise SystemExit(msg)
    return APP_DIR


def serve(bundle: ObjectBundle, *, port: int, browser: bool) -> None:
    """Serve `bundle` and the viewer on localhost until Ctrl+C."""
    server = open_server(bundle, port)
    url = f"http://127.0.0.1:{server.server_port}/"
    logger.info("Serving %d objects at %s, Ctrl+C to stop", len(bundle.tiles), url)
    if browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        bundle.close()


def open_server(bundle: ObjectBundle, port: int) -> Server:
    """Bind the viewer to `port` on localhost, or to a free port if it is taken."""
    handler = make_handler(bundle)
    try:
        return Server(("127.0.0.1", port), handler)
    except OSError:
        logger.warning("Port %d is taken, so the viewer is using a free one", port)
        return Server(("127.0.0.1", 0), handler)


class Server(ThreadingHTTPServer):
    """Serve requests without sharing a port with a server that is already running."""

    # Windows lets a second socket bind a port that has SO_REUSEADDR set, so a
    # second viewer would share the first one's port.
    allow_reuse_address = sys.platform != "win32"
    # A browser opens six connections at once, and the default queue of five refuses
    # one whenever Python is too busy to accept them straight away.
    request_queue_size = 64


def make_handler(bundle: ObjectBundle) -> type[BaseHTTPRequestHandler]:
    """Return a request handler class that serves `bundle` and the viewer."""

    class Handler(_ViewerHandler):
        pass

    Handler.bundle = bundle
    Handler.lock = threading.Lock()
    return Handler


class _ViewerHandler(BaseHTTPRequestHandler):
    bundle: ClassVar[ObjectBundle]
    lock: ClassVar[threading.Lock]
    # Limit how many seconds a request may stall so a body shorter than its
    # Content-Length cannot hold a thread forever.
    timeout: ClassVar[float | None] = 10

    @override
    def log_message(self, format: str, *args: Any) -> None:
        logger.debug(format, *args)

    def _send(
        self, status: int, body: bytes, ctype: str, *, cache: bool = False
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            pass

    def _error(self, status: int, message: str) -> None:
        self._send(status, json.dumps({"error": message}).encode(), "application/json")

    def _from_elsewhere(self) -> bool:
        """Tell a request from the viewer's own page from one sent by another site."""
        # Allow any valid loopback port so documented SSH port forwarding works
        # when the local forwarded port differs from the remote viewer port.
        host = self.headers.get("Host") or ""
        m = _LOCAL_HOST_RE.match(host)
        if m is None or (
            m.group(1) is not None and not 1 <= int(m.group(1)) <= _MAX_PORT
        ):
            return True
        origin = self.headers.get("Origin")
        return (
            (origin is not None and origin != f"http://{host}")
            # A cross-site or cross-port localhost GET carries no Origin, so only
            # direct navigation or same-origin requests are accepted.
            or self.headers.get("Sec-Fetch-Site") not in {None, "none", "same-origin"}
        )

    def _read(self, path: str) -> tuple[bytes, str, bool]:
        # A backslash, drive, or NUL byte would escape or fail path resolution.
        if "\\" in path or ":" in path or "\0" in path:
            raise FileNotFoundError(path)
        if path.startswith("run/"):
            sub = path[4:]
            # List files are named by rank, so another list on this port reuses the
            # names and a cached copy would show the wrong object.
            return (*self.bundle.read(sub), False)
        target = (APP_DIR / path).resolve()
        if not target.is_relative_to(APP_DIR) or not target.is_file():
            raise FileNotFoundError(path)
        ctype = (
            _MIME.get(target.suffix.lower())
            or mimetypes.guess_type(target.name)[0]
            or "application/octet-stream"
        )
        return target.read_bytes(), ctype, path != "index.html"

    def do_GET(self) -> None:
        """Serve a list file under run/, or a file of the built viewer otherwise."""
        if self._from_elsewhere():
            self._error(HTTPStatus.FORBIDDEN, "This viewer only answers its own page")
            return
        parts = urlsplit(self.path)
        path = unquote(parts.path).lstrip("/") or "index.html"
        rev_vals = parse_qs(parts.query).get("v")
        if (
            rev_vals
            and (
                path == "run/verdicts.json"
                or path.startswith(("run/tiles/", "run/mosaics/"))
            )
            and rev_vals[0] != self.bundle.rev
        ):
            self._error(HTTPStatus.CONFLICT, "This tab loaded an older list. Reload it")
            return
        try:
            body, ctype, cache = self._read(path)
        except FileNotFoundError:
            self._error(HTTPStatus.NOT_FOUND, f"There is nothing at {path}")
            return
        except Exception as exc:
            # A hand-edited verdicts.csv can fail here, and the page shows this error
            # instead of a dropped connection.
            logger.exception("Couldn't read %s", path)
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                f"Couldn't read {path}: {type(exc).__name__}: {exc}",
            )
            return
        self._send(HTTPStatus.OK, body, ctype, cache=cache)

    def do_POST(self) -> None:
        """Save the verdict posted to run/api/verdict."""
        if self._from_elsewhere():
            self._error(HTTPStatus.FORBIDDEN, "This viewer only answers its own page")
            return
        if urlsplit(self.path).path != "/run/api/verdict":
            self._error(HTTPStatus.NOT_FOUND, "Only run/api/verdict takes writes")
            return
        try:
            saved = self._save_posted_verdict()
        except _ConflictError as exc:
            self._error(HTTPStatus.CONFLICT, str(exc))
        except TimeoutError as exc:
            # A stalled body returns 408 so the client retries instead of reverting.
            self._error(HTTPStatus.REQUEST_TIMEOUT, str(exc))
        except (ValueError, KeyError, TypeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except OSError as exc:
            # This can happen if verdicts.csv is open in a spreadsheet, and the viewer
            # tries again.
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Couldn't save it: {exc}")
        else:
            self._send(
                HTTPStatus.OK, json.dumps({"saved": saved}).encode(), "application/json"
            )

    def _save_posted_verdict(self) -> str:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(max(0, min(length, 1 << 20))))
        if not isinstance(body, dict):
            msg = "Expected a JSON object"
            raise TypeError(msg)
        if "rev" in body and str(body["rev"]) != self.bundle.rev:
            msg = "This tab loaded an older list. Reload to save verdicts."
            raise _ConflictError(msg)
        key = str(body["key"])
        if key not in self.bundle.tile_keys:
            msg = f"{key} isn't in this list"
            raise KeyError(msg)
        verdict = body.get("verdict", KEEP)
        if verdict is not KEEP and verdict is not None and not isinstance(verdict, str):
            msg = f"verdict has to be text or null, not {verdict!r}"
            raise TypeError(msg)
        star = body.get("star", KEEP)
        if star is not KEEP and not isinstance(star, bool):
            msg = f"star has to be true or false, not {star!r}"
            raise TypeError(msg)
        raw_note = body.get("note", KEEP)
        if (
            raw_note is not KEEP
            and raw_note is not None
            and not isinstance(raw_note, str)
        ):
            msg = f"note has to be text or null, not {raw_note!r}"
            raise TypeError(msg)
        note = "" if raw_note is None else raw_note
        with self.lock:
            stale = self.bundle.stale_reason(key)
            if stale is not None:
                raise _ConflictError(stale)
            return save_verdict(self.bundle.run_dir, key, verdict, star=star, note=note)
