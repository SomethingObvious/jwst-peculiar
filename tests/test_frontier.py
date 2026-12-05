"""These fast CPU-only unit tests cover the frontier anomaly detection modules."""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
import torch
from torch import nn
from typing_extensions import override

from jwst_peculiar.embed import ENCODERS, embed_per_band
from jwst_peculiar.native_fits import NativeFitsMAE, snr_asinh
from jwst_peculiar.patch_ood import (
    checkerboard_residual,
    musc_patch_scores,
    source_patch_mask,
)
from jwst_peculiar.vlm_rerank import (
    build_prompt,
    diagnostic_card,
    parse_vlm_response,
    rerank_cards,
)

if TYPE_CHECKING:
    import urllib.request

    import pytest


class _TinySingleBandNet(nn.Module):
    def __init__(self, out_dim: int = 8) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, out_dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast("torch.Tensor", self.pool(torch.relu(self.conv(x))).flatten(1))


def test_encoders_registry_and_embed_per_band() -> None:
    assert {"nano", "small", "base", "euclid-mae", "greyscale"} <= set(ENCODERS)
    assert ENCODERS["euclid-mae"] == "hf_hub:mwalmsley/euclid-dr1-mae"
    expected_grey = "hf_hub:mwalmsley/zoobot-encoder-greyscale-convnext_nano"
    assert ENCODERS["greyscale"] == expected_grey

    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    stamps_u8 = rng.integers(0, 255, size=(4, 5, 16, 16), dtype=np.uint8)
    stub = _TinySingleBandNet(out_dim=8)
    emb = embed_per_band(stamps_u8, model=stub, device="cpu")
    assert emb.shape == (4, 5 * 8)
    assert emb.dtype == np.float32
    for b in range(5):
        norms = np.linalg.norm(emb[:, b * 8 : (b + 1) * 8], axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    stamps_f32 = stamps_u8.astype(np.float32) / 255.0
    emb_f32 = embed_per_band(stamps_f32, model=stub, device=torch.device("cpu"))
    assert np.allclose(emb, emb_f32, atol=1e-5)


def test_source_patch_mask_separates_sky_and_galaxy() -> None:
    rng = np.random.default_rng(42)
    imgs = rng.normal(0.0, 0.2, size=(3, 64, 64)).astype(np.float32)
    yy, xx = np.mgrid[:64, :64]
    r2 = (yy - 32.0) ** 2 + (xx - 32.0) ** 2
    imgs += (5.0 * np.exp(-r2 / 32.0)).astype(np.float32)
    mask = source_patch_mask(imgs, patch_size=16, sigma=2.0)
    assert mask.shape == (3, 16)
    # The central 2x2 patches (indices 5, 6, 9, 10) hold the galaxy, and the
    # corners are sky.
    assert np.all(mask[:, [5, 6, 9, 10]])
    assert not np.any(mask[:, [0, 3, 12, 15]])


def test_musc_patch_scores_ranks_and_localizes_anomaly() -> None:
    rng = np.random.default_rng(123)
    base_patch = np.zeros(16, dtype=np.float32)
    base_patch[0] = 1.0
    tokens = base_patch + 0.03 * rng.normal(size=(12, 16, 16)).astype(np.float32)
    masks = np.zeros((12, 16), dtype=np.bool_)
    masks[:, [5, 6, 9, 10]] = True

    # Inject a 2-patch localised anomaly (orthogonal direction) into object 7.
    anom_obj = 7
    tokens[anom_obj, [5, 6]] = 0.0
    tokens[anom_obj, [5, 6], 8] = 1.0
    # Put wild values in masked-out sky patches of object 2 to prove sky masking works.
    tokens[2, 0] = 0.0
    tokens[2, 0, 12] = 1.0

    img_scores, patch_scores = musc_patch_scores(tokens, masks=masks, k=5, top_q=2)
    assert img_scores.shape == (12,)
    assert patch_scores.shape == (12, 16)
    assert int(np.argmax(img_scores)) == anom_obj
    assert img_scores[anom_obj] > 0.8
    assert np.max(np.delete(img_scores, anom_obj)) < 0.05
    assert set(np.argsort(patch_scores[anom_obj])[-2:].tolist()) == {5, 6}
    assert patch_scores[2, 0] == 0.0


def test_checkerboard_residual_spikes_on_point_source_and_ignores_zero_wht() -> None:
    yy, xx = np.mgrid[:32, :32]
    smooth = np.exp(-((yy - 16.0) ** 2 + (xx - 16.0) ** 2) / 40.0)
    imgs = np.stack([smooth, smooth.copy()], axis=0)[:, None, :, :].astype(np.float64)
    # Add an off-nuclear 3x3 PSF knot in patch (0, 3) of object 1.
    imgs[1, 0, 2:5, 26:29] += 10.0

    def neighbor_predict(masked: np.ndarray, pix_mask: np.ndarray) -> np.ndarray:
        visible = (~pix_mask).astype(np.float64)[:, None, :, :]
        num = uniform_filter(masked, size=(1, 1, 17, 17), mode="nearest")
        den = uniform_filter(visible, size=(1, 1, 17, 17), mode="nearest")
        return np.asarray(num / np.maximum(den, 1e-6), dtype=np.float64)

    weights = np.ones_like(imgs)
    max_r, patch_r = checkerboard_residual(
        imgs, neighbor_predict, weights=weights, patch_size=8
    )
    assert max_r.shape == (2,)
    assert patch_r.shape == (2, 4, 4)
    assert max_r[1] > max_r[0] * 5.0
    flat_peak = int(np.argmax(patch_r[1]))
    peak_rc = tuple(int(v) for v in np.unravel_index(flat_peak, (4, 4)))
    assert peak_rc == (0, 3)

    # Zeroing WHT over the anomalous patch must zero its residual completely.
    weights_masked = weights.copy()
    weights_masked[1, :, 0:8, 24:32] = 0.0
    max_r_masked, patch_r_masked = checkerboard_residual(
        imgs, neighbor_predict, weights=weights_masked, patch_size=8
    )
    assert patch_r_masked[1, 0, 3] == 0.0
    assert max_r_masked[1] < max_r[1] * 0.4


def test_diagnostic_card_and_vlm_parsing() -> None:
    rng = np.random.default_rng(9)
    rgb = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    sw = rng.normal(0.0, 1.0, size=(64, 64)).astype(np.float32)
    lw = rng.normal(0.0, 1.0, size=(64, 64)).astype(np.float32)
    heatmap = rng.uniform(0.0, 1.0, size=(8, 8)).astype(np.float32)

    card = diagnostic_card(rgb, sw, lw, heatmap, caption="obj-42 z=3.1")
    assert isinstance(card, Image.Image)
    assert card.mode == "RGB"
    assert card.size == (2 * 64 + 2, 2 * 64 + 2 + 24)
    buf = io.BytesIO()
    card.save(buf, format="PNG")
    assert buf.getvalue().startswith(b"\x89PNG")

    assert diagnostic_card(rgb, sw, lw).size == (2 * 64 + 2, 2 * 64 + 2)
    prompt = build_prompt({"id": "obj-42", "snr": 24.5})
    assert "obj-42" in prompt
    assert "interest" in prompt

    plain = parse_vlm_response(
        '{"interest": 8.5, "category": "lensed_arc", '
        '"artifact": false, "reason": "Blue arc around red core."}'
    )
    assert plain == {
        "interest": 8.5,
        "category": "lensed_arc",
        "artifact": False,
        "reason": "Blue arc around red core.",
    }
    fenced = parse_vlm_response(
        'Result:\n```json\n{"interest": 14, "category": "dual_core", '
        '"artifact": "false", "reason": "Two nuclei."}\n```'
    )
    assert fenced["interest"] == 10.0
    assert fenced["category"] == "dual_core"
    assert fenced["artifact"] is False

    bad = parse_vlm_response("not valid json at all")
    assert bad["category"] == "parse_error"
    assert bad["interest"] == 0.0
    assert bad["artifact"] is False


def test_rerank_cards_with_mock_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter([
        (
            '{"interest": 2.0, "category": "diffraction_spike", '
            '"artifact": true, "reason": "Linear spike."}'
        ),
        (
            '```json\n{"interest": 9.2, "category": "lensed_arc", '
            '"artifact": false, "reason": "Curved blue arc."}\n```'
        ),
    ])
    captured_urls: list[str] = []
    captured_bodies: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, content: str) -> None:
            self._data = json.dumps({
                "choices": [{"message": {"content": content}}]
            }).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(req: urllib.request.Request, timeout: float = 60.0) -> _FakeResp:
        captured_urls.append(req.full_url)
        assert isinstance(req.data, bytes)
        captured_bodies.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(next(responses))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    img = Image.new("RGB", (32, 32), (10, 20, 30))
    df = rerank_cards(
        [("spike-1", img, {"snr": 12}), ("arc-9", img, {"snr": 30})],
        base_url="http://127.0.0.1:8420/v1",
        model="test-vlm",
    )
    expected_url = "http://127.0.0.1:8420/v1/chat/completions"
    assert captured_urls == [expected_url, expected_url]
    assert captured_bodies[0]["model"] == "test-vlm"
    img_url = captured_bodies[0]["messages"][0]["content"][1]["image_url"]["url"]
    assert img_url.startswith("data:image/png;base64,")
    assert list(df.columns) == ["id", "interest", "category", "artifact", "reason"]
    assert list(df["id"]) == ["arc-9", "spike-1"]
    assert bool(df.loc[0, "artifact"]) is False
    assert bool(df.loc[1, "artifact"]) is True


def test_snr_asinh_zeroes_invalid_pixels() -> None:
    flux_np = np.array([0.0, 3.0, 30.0, np.nan, 10.0], dtype=np.float32)
    err_np = np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    scaled = snr_asinh(flux_np, err_np, scale=3.0)
    assert scaled.dtype == np.float32
    assert np.isclose(scaled[0], 0.0)
    assert np.isclose(scaled[1], np.arcsinh(1.0), atol=1e-6)
    assert scaled[2] > scaled[1]
    assert scaled[3] == 0.0
    assert scaled[4] == 0.0


def test_native_fits_mae_forward_backward_and_zero_wht() -> None:
    torch.manual_seed(0)
    model = NativeFitsMAE(embed_dim=32, depth=2, heads=4, patch_size=8)
    flux = torch.randn(2, 6, 32, 32, requires_grad=True)
    wht = torch.ones(2, 6, 32, 32)
    wht[:, :, :8, :8] = 0.0
    waves_6 = torch.tensor([0.9, 1.15, 1.5, 2.0, 2.77, 4.44])

    loss, pred = model(flux, wht, waves_6, mask_ratio=0.75)
    assert pred.shape == (2, 6, 32, 32)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert flux.grad is not None
    # The zero-weight corner must have a strictly zero gradient.
    assert torch.all(flux.grad[:, :, :8, :8] == 0.0)
    assert any(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0
        for p in model.parameters()
    )

    # Mutating flux on wht == 0 pixels must not change the loss at all.
    model.eval()
    flux_a = torch.randn(2, 6, 32, 32)
    flux_b = flux_a.clone()
    flux_b[:, :, :8, :8] = 1e6
    torch.manual_seed(99)
    loss_a, _ = model(flux_a, wht, waves_6, mask_ratio=0.75)
    torch.manual_seed(99)
    loss_b, _ = model(flux_b, wht, waves_6, mask_ratio=0.75)
    assert torch.allclose(loss_a, loss_b, atol=1e-7)


def test_native_fits_mae_variable_band_counts() -> None:
    torch.manual_seed(1)
    model = NativeFitsMAE(embed_dim=32, depth=2, heads=4, patch_size=8)
    for n_bands, waves in [
        (3, torch.tensor([1.15, 2.77, 4.44])),
        (7, torch.tensor([0.9, 1.15, 1.5, 2.0, 2.77, 3.56, 4.44])),
    ]:
        f_var = torch.randn(2, n_bands, 32, 32)
        w_var = torch.ones(2, n_bands, 32, 32)
        toks = model.encode(f_var, w_var, waves)
        assert toks.shape == (2, 16, 32)
        loss_v, pred_v = model(f_var, w_var, waves, mask_ratio=0.5)
        assert pred_v.shape == (2, n_bands, 32, 32)
        assert torch.isfinite(loss_v)
