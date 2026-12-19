"""Render multi-panel diagnostic cards and run vision-language candidate reranking."""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any
from urllib.parse import urlparse
import urllib.request

import numpy as np
import numpy.typing as npt
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

_DIVIDER = 2
_CAPTION_BAR = 24
_RGB_CHANNELS = 3
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_COLUMNS = ["id", "interest", "category", "artifact", "reason"]
_ALLOWED_SCHEMES = frozenset({"http", "https"})
_HEATMAP_ALPHA = 0.55


def _stretch_u8(arr: npt.NDArray[np.generic]) -> npt.NDArray[np.uint8]:
    data = np.asarray(arr, dtype=np.float64)
    finite = np.isfinite(data)
    if not np.any(finite):
        return np.zeros(data.shape, dtype=np.uint8)
    lo, hi = np.percentile(data[finite], [1.0, 99.5])
    if hi <= lo:
        return np.zeros(data.shape, dtype=np.uint8)
    scaled = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
    # A soft arcsinh stretch keeps faint outskirts visible alongside bright cores.
    curved = np.arcsinh(5.0 * scaled) / np.arcsinh(5.0)
    out = np.where(finite, curved * 255.0, 0.0)
    return np.asarray(np.clip(out, 0.0, 255.0), dtype=np.uint8)


def _rgb_panel(rgb: npt.NDArray[np.generic]) -> Image.Image:
    arr = np.asarray(rgb)
    if arr.ndim == _RGB_CHANNELS and arr.shape[-1] >= _RGB_CHANNELS:
        trimmed = arr[..., :_RGB_CHANNELS]
        u8 = (
            trimmed.astype(np.uint8)
            if trimmed.dtype == np.uint8
            else np.stack(
                [_stretch_u8(trimmed[..., c]) for c in range(_RGB_CHANNELS)], axis=-1
            )
        )
        return Image.fromarray(u8, mode="RGB")
    return Image.fromarray(_stretch_u8(arr), mode="L").convert("RGB")


def _band_panel(band: npt.NDArray[np.generic], size: tuple[int, int]) -> Image.Image:
    panel = Image.fromarray(_stretch_u8(band), mode="L").convert("RGB")
    return panel.resize(size, Image.Resampling.BILINEAR)


def _heat_overlay(
    base: Image.Image,
    heatmap: npt.NDArray[np.generic] | None,
    *,
    sw: npt.NDArray[np.generic],
    lw: npt.NDArray[np.generic],
) -> Image.Image:
    raw = (
        np.abs(np.asarray(lw, dtype=np.float64) - np.asarray(sw, dtype=np.float64))
        if heatmap is None
        else np.asarray(heatmap, dtype=np.float64)
    )
    vals = np.where(np.isfinite(raw), raw, 0.0)
    hi = float(np.max(vals)) if vals.size else 0.0
    lo = float(np.min(vals)) if vals.size else 0.0
    norm = (vals - lo) / (hi - lo) if hi > lo else np.zeros_like(vals)
    heat_img = Image.fromarray((norm * 255.0).astype(np.uint8), mode="L").resize(
        base.size, Image.Resampling.BILINEAR
    )
    h_arr = np.asarray(heat_img, dtype=np.float32) / 255.0
    # A warm red-yellow-white ramp highlights localised residuals against dark sky.
    colour = np.stack(
        [
            np.clip(h_arr * 1.6, 0.0, 1.0),
            np.clip((h_arr - 0.35) * 1.6, 0.0, 1.0),
            np.clip((h_arr - 0.75) * 4.0, 0.0, 1.0),
        ],
        axis=-1,
    )
    base_arr = np.asarray(base, dtype=np.float32) / 255.0
    alpha = (_HEATMAP_ALPHA * h_arr)[..., None]
    blended = np.clip(base_arr * (1.0 - alpha) + colour * alpha, 0.0, 1.0)
    return Image.fromarray((blended * 255.0).astype(np.uint8), mode="RGB")


def _stamp_label(draw: ImageDraw.ImageDraw, pos: tuple[int, int], label: str) -> None:
    font = ImageFont.load_default()
    x, y = pos
    draw.rectangle([x, y, x + len(label) * 7 + 8, y + 14], fill=(12, 12, 16))
    draw.text((x + 4, y + 2), label, fill=(240, 240, 240), font=font)


def diagnostic_card(  # noqa: PLR0917 four panel inputs match the 2x2 card layout
    rgb: npt.NDArray[np.generic],
    sw: npt.NDArray[np.generic],
    lw: npt.NDArray[np.generic],
    heatmap: npt.NDArray[np.generic] | None = None,
    *,
    caption: str = "",
) -> Image.Image:
    """Render a 2x2 diagnostic PNG card (RGB, SW, LW, and anomaly overlay)."""
    p_rgb = _rgb_panel(rgb)
    w, h = p_rgb.size
    p_sw = _band_panel(sw, (w, h))
    p_lw = _band_panel(lw, (w, h))
    p_heat = _heat_overlay(p_rgb, heatmap, sw=sw, lw=lw)
    extra_h = _CAPTION_BAR if caption else 0
    canvas = Image.new(
        "RGB", (2 * w + _DIVIDER, 2 * h + _DIVIDER + extra_h), (28, 28, 32)
    )
    heat_label = "Anomaly" if heatmap is not None else "Diff"
    coords = [
        (0, 0, p_rgb, "RGB"),
        (w + _DIVIDER, 0, p_sw, "SW"),
        (0, h + _DIVIDER, p_lw, "LW"),
        (w + _DIVIDER, h + _DIVIDER, p_heat, heat_label),
    ]
    draw = ImageDraw.Draw(canvas)
    for x, y, panel, label in coords:
        canvas.paste(panel, (x, y))
        _stamp_label(draw, (x + 2, y + 2), label)
    if caption:
        font = ImageFont.load_default()
        draw.text((6, 2 * h + _DIVIDER + 6), caption, fill=(235, 235, 235), font=font)
    return canvas


def build_prompt(meta: dict[str, Any]) -> str:
    """Build a physics-grounded prompt for vision-language triage of a 2x2 card."""
    details = ", ".join(f"{k}={v}" for k, v in sorted(meta.items()))
    context = f"Object metadata: {details}.\n" if details else ""
    return (
        "You are reviewing a 2x2 JWST NIRCam diagnostic card: top-left RGB composite, "
        "top-right bluest short-wavelength band (SW), bottom-left reddest "
        "long-wavelength band (LW), and bottom-right localized anomaly heatmap.\n"
        f"{context}"
        "Distinguish instrument artifacts (diffraction spikes, cosmic rays, edge "
        "seams, 1/f readout stripes, saturated star ghosts) from real astrophysical "
        "anomalies (gravitational lensing arcs, dual nuclei, tidal tails, off-nuclear "
        "transients, extreme dropout colours, unclassifiable morphology).\n"
        "Respond with strict JSON only, using this exact schema: "
        '{"interest": <number 0..10>, "category": "<short label>", '
        '"artifact": <true|false>, "reason": "<one concise sentence>"}.'
    )


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    match = _FENCE_RE.search(stripped)
    candidate = match.group(1).strip() if match else stripped
    for snippet in (candidate, stripped):
        try:
            loaded = json.loads(snippet)
        except json.JSONDecodeError:
            start, end = snippet.find("{"), snippet.rfind("}")
            if start < 0 or end <= start:
                continue
            try:
                loaded = json.loads(snippet[start : end + 1])
            except json.JSONDecodeError:
                continue
        if isinstance(loaded, dict):
            return loaded
    return None


def _coerce_bool(val: object) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return bool(val)


def parse_vlm_response(text: str) -> dict[str, Any]:
    """Extract structured triage fields from a vision-language model response."""
    parsed = _extract_json_object(text)
    if parsed is None:
        return {
            "interest": 0.0,
            "category": "parse_error",
            "artifact": False,
            "reason": text.strip()[:200],
        }
    raw_interest = parsed.get("interest", 0.0)
    try:
        interest = float(np.clip(float(raw_interest), 0.0, 10.0))
    except (TypeError, ValueError):
        interest = 0.0
    return {
        "interest": interest,
        "category": str(parsed.get("category", "unknown")),
        "artifact": _coerce_bool(parsed.get("artifact", False)),
        "reason": str(parsed.get("reason", "")),
    }


def _encode_png_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_message_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices", [])
    if not choices:
        return ""
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "\n".join(parts)
    return str(content)


def _post_chat(
    url: str,
    body: dict[str, Any],
    *,
    api_key: str,
    timeout: float,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310 scheme checked in rerank_cards
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 scheme checked in rerank_cards
        decoded = json.loads(resp.read().decode("utf-8"))
    if not isinstance(decoded, dict):
        msg = "Expected JSON object from chat completions endpoint."
        raise TypeError(msg)
    return decoded


def rerank_cards(
    cards: list[tuple[str, Image.Image, dict[str, Any]]],
    *,
    base_url: str = "http://127.0.0.1:8420/v1",
    model: str = "local-qwen",
    api_key: str = "local",
    timeout: float = 60.0,
) -> pd.DataFrame:
    """Rerank diagnostic cards through an OpenAI-compatible multimodal endpoint."""
    scheme = urlparse(base_url).scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        msg = f"Unsupported URL scheme {scheme!r}; expected http or https."
        raise ValueError(msg)
    if not cards:
        return pd.DataFrame(columns=_COLUMNS)
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    rows: list[dict[str, Any]] = []
    for obj_id, image, meta in cards:
        b64 = _encode_png_b64(image)
        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": build_prompt(meta)},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
        }
        response = _post_chat(endpoint, payload, api_key=api_key, timeout=timeout)
        parsed = parse_vlm_response(_extract_message_text(response))
        rows.append({"id": obj_id, **parsed})
    df = pd.DataFrame(rows, columns=_COLUMNS)
    return df.sort_values(
        by=["interest", "artifact"], ascending=[False, True]
    ).reset_index(drop=True)
