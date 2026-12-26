"""These fast CPU-only unit tests cover the patch OOD and encoder registry modules."""

from __future__ import annotations

import numpy as np
import pytest

from jwst_peculiar.embed import ENCODERS
from jwst_peculiar.patch_ood import musc_patch_scores, source_patch_mask


def test_encoders_registry() -> None:
    assert {"nano", "small", "base", "euclid-mae"} <= set(ENCODERS)
    assert ENCODERS["euclid-mae"] == "hf_hub:mwalmsley/euclid-dr1-mae"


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


def test_musc_patch_scores_enforces_bank_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    from jwst_peculiar import patch_ood

    monkeypatch.setattr(patch_ood, "MAX_BANK_PATCHES", 10)
    tokens = np.ones((4, 4, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="exceeding 10"):
        musc_patch_scores(tokens, k=2, top_q=1)
