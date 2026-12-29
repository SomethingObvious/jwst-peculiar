"""Fast (<15 s CPU) contract tests for Round 2 Tier-1 and Anti-Slop fixes."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import json
import math
import threading
from typing import TYPE_CHECKING, cast
import warnings

import numpy as np
import pytest
import torch

from jwst_peculiar.tierb import (
    backbone as bb_mod,
)
from jwst_peculiar.tierb import (
    cloud as cloud_mod,
)
from jwst_peculiar.tierb import (
    discovery_triage as tri_mod,
)
from jwst_peculiar.tierb import (
    harvest as harvest_mod,
)
from jwst_peculiar.tierb import (
    hst_sidecar as hst_mod,
)
from jwst_peculiar.tierb import (
    laptop_worker as lw_mod,
)
from jwst_peculiar.tierb import (
    manifold as manifold_mod,
)
from jwst_peculiar.tierb import (
    multi_epoch as me_mod,
)
from jwst_peculiar.tierb import (
    paired_head as ph_mod,
)
from jwst_peculiar.tierb import (
    residuals as res_mod,
)
from jwst_peculiar.tierb import (
    spectral as spectral_mod,
)
from jwst_peculiar.tierb import (
    stage_e34 as e34,
)
from jwst_peculiar.tierb import (
    v7_eval_gate as vg_mod,
)
from jwst_peculiar.tierb import (
    view_run as vr_mod,
)
from jwst_peculiar.triage import (
    build_phenomenon_subqueues,
    evt_surprise,
    greedy_dpp,
)

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


def test_f1_highz_dropout_null_and_negative_noise_veto() -> None:
    """Blue z=11.5 dropouts must not trigger lrd, balmer_break, or brown_dwarf."""
    lam = np.array([0.90, 1.15, 1.50, 2.00, 2.77, 3.56, 4.44, 4.80], dtype=np.float64)
    dlam = np.array([0.19, 0.22, 0.32, 0.46, 0.67, 0.78, 1.02, 0.30], dtype=np.float64)
    # Pure blue z=11.5 Lyman-break dropout (f_nu ~ lam^-0.5, beta_UV = -2.5).
    f_drop = np.where(lam >= 1.55, 100.0 * (lam / 2.0) ** (-0.5), 0.0)[None, :]
    err = np.full_like(f_drop, 2.0)
    bf = spectral_mod.analytical_sed_bayes_factors(
        f_drop, err, lam_um=lam, dlam_um=dlam
    )
    assert float(bf["dropout_z10"][0]) > 50.0
    assert float(bf["lrd"][0]) < 0.0
    assert float(bf["balmer_break"][0]) < 0.0
    assert float(bf["brown_dwarf"][0]) < 0.0

    # Negative-noise shallow F480M must not contradict a real F444W dropout.
    bp = np.full((2, len(e34.PHOT_BANDS), 2), np.nan, dtype=np.float64)
    sed_lams = e34.SED_LAM_UM
    i444 = int(np.argmin(np.abs(sed_lams - 4.421)))
    i480 = int(np.argmin(np.abs(sed_lams - 4.834)))
    for i_b in (0, 1, 2):
        bp[:, i_b, :] = [0.0, 4.0]
    bp[0, i444, :] = [80.0, 4.0]
    bp[0, i480, :] = [-40.0, 20.0]  # -2 sigma shallow noise draw
    bp[1, i444, :] = [80.0, 4.0]
    bp[1, i480, :] = [0.0, 2.0]  # deep contradiction -> real CR
    _, c_1b, r_12 = e34._veto_cr_band_stats(bp, 2)
    assert c_1b[0] == 0.0
    assert r_12[0] == 0.0
    assert c_1b[1] > 0.9
    assert r_12[1] > 2.0


def test_f2_chrom_unblinding_and_central_cr_beam_chrom() -> None:
    """E3C v7 unblinds clean drizzled s_chrom and blocks central 1-px CR beam leak."""
    rng = np.random.default_rng(7)
    z_clean = rng.normal(0.0, 1.0, size=(18, 64, 64))
    psf_ok = res_mod.psf_support_mask(z_clean)
    surv = float(np.mean(np.sum(psf_ok, axis=0) >= res_mod.MIN_CHROM_BANDS))
    assert surv >= 0.98

    # 40-mas F070W hex PSF (fwhm=0.72 px, nbr/pk=0.0721) must pass psf_support_mask.
    z_f070 = np.zeros((4, 32, 32), dtype=np.float64)
    z_f070[0, 16, 16] = 100.0
    z_f070[0, 16, 17] = 7.21
    ok_f070 = res_mod.psf_support_mask(z_f070, fwhm_px=np.array([0.72, 1.1, 1.4, 2.0]))
    assert bool(ok_f070[0, 16, 16]) is True

    # Central 1-px 300-sigma CR must not leak into _clean_beam_chrom.
    bp = np.full((len(e34.PHOT_BANDS), 2), np.nan, dtype=np.float64)
    bp[:6, 0] = [10.0, 10.0, 300.0, 10.0, 10.0, 10.0]
    bp[:6, 1] = 1.0
    z_cr = np.zeros((6, 64, 64), dtype=np.float32)
    z_cr[2, 32, 32] = 300.0
    bc = e34._clean_beam_chrom(
        bp,
        {"z_res": z_cr},
        lam_um=e34.SED_LAM_UM[:6],
        fwhm=np.full(6, 2.0, dtype=np.float64),
    )
    assert bc < 1e-4


def test_c2_empty_wide_substream_and_p11_paired_head() -> None:
    """SW/LW-only batch runs on tiny_v7_p4 and paired_ranking_loss routes families."""
    cfg = bb_mod.BACKBONE_PRESETS["tiny_v7_p4"]
    model = bb_mod.JWSTFoundationBackbone(cfg).eval()
    packed = bb_mod.PackedBandInputs(
        flux_ref=torch.randn(2, 64, 64),
        wht_cal=torch.ones(2, 64, 64),
        m_opt=torch.zeros(2, 6),
        batch_idx=torch.tensor([0, 0], dtype=torch.long),
        stream_id=torch.tensor([0, 1], dtype=torch.long),
        band_slot=torch.tensor([0, 1], dtype=torch.long),
        batch_size=1,
    )
    cls_z, toks = model(packed)
    assert cls_z.shape == (1, cfg.embed_dim)
    assert toks.shape == (1, cfg.seq_len, cfg.embed_dim)

    pos = torch.tensor([[2.0, -2.0, -2.0, -2.0], [-2.0, 2.0, -2.0, -2.0]])
    neg = torch.full((2, 4), -2.0)
    host = torch.full((2, 4), -2.0)
    fam = torch.tensor([0, 1], dtype=torch.long)
    loss_good = ph_mod.paired_ranking_loss(pos, neg, host, family_idx=fam)
    loss_bad = ph_mod.paired_ranking_loss(pos.flip(1), neg, host, family_idx=fam)
    assert float(loss_good) < float(loss_bad)


def test_c3_f3_paired_logit_2d_standardization_and_rare_sed() -> None:
    """Per-column 2D paired_logit standardization and rare SED lanes work cleanly."""
    rng = np.random.default_rng(11)
    r_arr = np.column_stack([
        rng.normal(-10.0, 0.2, 40),
        rng.normal(50.0, 10.0, 40),
        rng.normal(0.0, 1.0, 40),
        rng.normal(5.0, 0.5, 40),
    ]).astype(np.float32)
    b_arr = np.array([[-9.0, 50.0, 0.0, 5.0]], dtype=np.float32)
    empty = e34._empty_archive(4)
    pz = lw_mod._standardize_paired_logit(
        replace(empty, paired_logit=r_arr), replace(empty, paired_logit=b_arr)
    )
    assert pz is not None
    assert pz.shape == (1, 4)
    assert float(pz[0, 0]) > 3.5
    assert abs(float(pz[0, 1])) < 1.0
    assert (
        lw_mod._standardize_paired_logit(
            replace(empty, paired_logit=r_arr[:2]), replace(empty, paired_logit=b_arr)
        )
        is None
    )

    # 5-row rare positive SED lane stays finite when >= 10 finite clean rows exist.
    sed_arr = np.full((30, 1), -1.0, dtype=np.float64)
    sed_arr[:5, 0] = np.linspace(3.0, 10.0, 5)
    lane = lw_mod._calibrated_sed_lane(sed_arr, (0,), clean=np.ones(30, dtype=bool))
    assert int(np.isfinite(lane).sum()) == 5


def test_c4_readout_cache_key(tmp_path: Path) -> None:
    """Readout weights must fold into shard cache paths even with backbone_sha256."""
    bb = bb_mod.JWSTFoundationBackbone(bb_mod.BACKBONE_PRESETS["tiny"])
    r1 = spectral_mod.FrozenInlineSpectralReadout(bb.cfg.embed_dim, out_dim=8)
    r2 = spectral_mod.FrozenInlineSpectralReadout(bb.cfg.embed_dim, out_dim=8)
    with torch.no_grad():
        for p in r2.parameters():
            p.add_(1.0)
    opts = e34.ExtractOptions(work_dir=tmp_path, backbone_sha256="bb_deadbeef")
    paths = [
        e34._shard_cache_paths(["a.tar"], (bb, r), opts)[0] for r in (None, r1, r2)
    ]
    assert len(set(paths)) == 3


def test_c6_fail_closed_veto_and_hst_sidecar(tmp_path: Path) -> None:
    """Corrupt veto JSON and scrambled HST bands fail closed; calibrate works."""
    bad_veto = tmp_path / "bad_veto.json"
    bad_veto.write_text(
        json.dumps({
            "c_reg": 1.0,
            "tau_quar": 0.5,
            "x_med": [0.0],
            "x_scale": [1.0],
            "coef": [float("nan")],
            "intercept": 0.0,
            "prior_shift": 0.0,
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid"):
        manifold_mod.PhysicalArtifactVeto.load(bad_veto)

    rng = np.random.default_rng(3)
    x_tr = np.vstack([rng.normal(0, 1, (40, 3)), rng.normal(4, 1, (40, 3))])
    y_tr = np.array([False] * 40 + [True] * 40, dtype=np.bool_)
    veto = manifold_mod.PhysicalArtifactVeto().fit(x_tr, y_tr)
    tau = veto.calibrate_clean_threshold(x_tr[:40], alpha=0.05)
    assert 0.0 <= tau <= 1.0

    bad_hst = tmp_path / "scrambled_hst.npz"
    np.savez(
        bad_hst,
        sample_id=np.array(["s0"]),
        hst_bands=np.array(["f814w", "f606w", "f435w"]),
        hst_flux=np.ones((1, 3), dtype=np.float32),
        hst_err=np.ones((1, 3), dtype=np.float32),
        has_hst=np.array([True]),
    )
    with pytest.raises(ValueError, match="bands"):
        hst_mod.load_hst_sidecar(bad_hst, ["s0"])


def test_c7_f18_nan_pm_gate_seam_and_affine_dof() -> None:
    """NaN blink/span, local WCS seams fail closed; affine DOF & 2D dimming hold."""
    rng = np.random.default_rng(5)
    xy = rng.uniform(-15.0, 15.0, size=(12, 2))
    offs = rng.normal(0.0, 4.0, size=(12, 2))
    cand_nan = tri_mod.TargetedPMInput(
        sample_id="s0",
        hst_epoch_yr=2010.0,
        jwst_epoch_yr=2024.0,
        hst_coadd_span_yr=0.1,
        compact_both_epochs=True,
        opposite_epoch_snr=math.nan,
        raw_offset_mas=(200.0, 0.0),
        stat_sig_mas=(5.0, 5.0),
        anchor_offsets_mas=offs,
        anchor_xy_arcsec=xy,
    )
    res_nan = tri_mod.evaluate_targeted_pm(cand_nan)
    assert res_nan["passed"] is False

    # 45-mas half-plane WCS seam must fail with local_wcs_seam.
    seam_offs = offs.copy()
    seam_offs[xy[:, 0] > 0.0, 0] += 45.0
    cand_seam = replace(cand_nan, opposite_epoch_snr=0.5, anchor_offsets_mas=seam_offs)
    res_seam = tri_mod.evaluate_targeted_pm(cand_seam)
    assert res_seam["passed"] is False
    assert "local_wcs_seam" in res_seam["reasons"]

    # 2D ncx2 dimming is strictly positive for a moving source.
    assert me_mod.estimate_fixed_aperture_dimming_mag(20.0, 10.0) > 0.5


def test_c21_f5_evt_fit_mask_dpp_outliers_and_subqueue_budget() -> None:
    """fit_mask isolates GPD from quarantined spikes; DPP survives 1e6 outliers."""
    rng = np.random.default_rng(9)
    base = rng.normal(0.0, 1.0, size=100)
    poisoned = base.copy()
    poisoned[95:] = 500.0
    clean = np.arange(100) < 95
    s_clean = evt_surprise(base[:95])
    s_masked = evt_surprise(poisoned, fit_mask=clean)[:95]
    assert np.allclose(s_clean, s_masked, atol=1e-12)

    # Under one 1e6 outlier at qw=0.99, all 5 real anomalies (10..14) must survive.
    scores = np.zeros(40, dtype=np.float64)
    scores[0] = 1e6
    scores[1:6] = np.linspace(10.0, 14.0, 5)
    emb = rng.normal(size=(40, 8))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        picks = greedy_dpp(scores, emb, k=6, quality_weight=0.99)
    assert set(range(1, 6)).issubset(set(picks))

    # Subqueue budget <= total and audit_frac=0 emits 0 Q0 rows.
    ch = {
        "Q6_unimagined_ood": scores,
        "Q1_lens_arc": np.where(np.arange(40) < 2, scores, -np.inf),
    }
    q = build_phenomenon_subqueues(
        ch,
        emb,
        total=10,
        audit_scores=scores,
        quarantine=np.arange(40) >= 35,
        audit_frac=0.05,
    )
    assert len(q) <= 10
    q0 = build_phenomenon_subqueues(
        ch,
        emb,
        total=10,
        audit_scores=scores,
        quarantine=np.arange(40) >= 35,
        audit_frac=0.0,
    )
    assert not (q0["lane"] == "Q0_quarantined_audit").any()


def test_c23_f4_eval_gate_core_and_miri_sed_scale() -> None:
    """clean_isolated_core checks 0.85 valid frac; view_run avoids mixed MIRI scale."""
    assert "compact_lens_ring" in vg_mod.V7_LENS_FAMILY_CLASSES
    wht = np.ones((2, 64, 64), dtype=np.float64)
    wht[:, :, :24] = 0.0
    assert vg_mod.clean_isolated_core(np.zeros_like(wht), wht) is False
    assert vg_mod.field_bootstrap_ci(
        np.array([1.0, 2.0]), ["f0", "f0"], np.array([math.nan, math.nan])
    ) == (0.0, 0.0, 0.0)

    # Mixed core/wide MIRI: F444W_036 >= 3s but F444W_072 < 3s skips unscaled F1500W.
    phot = np.full((len(e34.PHOT_BANDS), 2), np.nan, dtype=np.float64)
    phot[vr_mod._F444W_SED_COL] = [10.0, 1.0]
    phot[-2] = [20.0, 2.0]  # F444W_036 >= 3s
    phot[-1] = [30.0, 2.0]  # F770W
    phot[e34.PHOT_TIER2_REF_COL] = [1.0, 2.0]  # F444W_072 < 3s
    phot[e34.PHOT_TIER2_MIRI_COLS[3]] = [40.0, 2.0]  # F1500W
    pts, used_wide = vr_mod._harmonised_miri_points(phot)
    assert len(pts) == 1
    assert pts[0][1] == pytest.approx(15.0, rel=1e-4)
    assert used_wide is False


def test_f8_f12_f22_binary_spill_fifo_and_lobo_sidak(tmp_path: Path) -> None:
    """Binary spill round-trips, file:// FIFO keeps source, LOBO Sidak stays >0."""
    store = harvest_mod._BandSpillStore(tmp_path, n_objects=4)
    for i in (2, 0):
        store.add(
            i,
            [
                {
                    "stream_id": 0,
                    "band_slot": 1,
                    "m_opt": np.ones(6, dtype=np.float32),
                    "packed": np.full(8, i + 1, dtype=np.uint8),
                    "src_pix_arcsec": 0.03,
                }
            ],
        )
    got = list(store.iter_objects())
    assert [idx for idx, _ in got] == [0, 2]
    assert list(tmp_path.glob("*.bin")) == []

    # Zero-copy file:// FIFO must never unlink local source shard on early close.
    src = tmp_path / "local.tar"
    src.write_bytes(b"abc")
    stop = threading.Event()
    with closing(
        cast(
            "Generator[Path, None, None]",
            cloud_mod.stream_shards_fifo(
                [("local.tar", src.as_uri())], fifo_dir=tmp_path / "fifo", stop=stop
            ),
        )
    ) as it:
        yielded = next(it)
    assert yielded == src
    assert src.is_file()

    # Exact two-sided Mills-Newton Sidak stays finite, positive, monotone past z=7.5.
    z_grid = np.array([1.0, 4.0, 7.49, 7.51, 12.0, 25.0], dtype=np.float64)
    z_eq = manifold_mod._sidak_two_sided_z(z_grid, 16)
    assert np.all(np.isfinite(z_eq))
    assert np.all(z_eq > 0.0)
    assert np.all(np.diff(z_eq) > 0.0)
    assert abs(float(z_eq[3] - z_eq[2])) < 0.05
