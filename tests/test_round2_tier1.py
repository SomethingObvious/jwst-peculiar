"""Fast (<15 s CPU) contract tests for Round 2 Tier-1 and Anti-Slop fixes."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import json
import math
import os
import tarfile
import threading
import time
from typing import TYPE_CHECKING
import warnings

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import pandas as pd
import pytest
import requests
from safetensors.torch import save_file
import torch

from jwst_peculiar import verdicts as verd_mod
from jwst_peculiar import view as view_mod
from jwst_peculiar.config import safe_world2pix, to_mjy_sr
from jwst_peculiar.tierb import (
    autopilot as ap_mod,
)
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
    harmonize as harmonize_mod,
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

    # Exact two-sided Mills-Newton Sidak stays finite, positive, monotone past z=7.5.
    z_grid = np.array([1.0, 4.0, 7.49, 7.51, 12.0, 25.0], dtype=np.float64)
    z_eq = manifold_mod._sidak_two_sided_z(z_grid, 16)
    assert np.all(np.isfinite(z_eq))
    assert np.all(z_eq > 0.0)
    assert np.all(np.diff(z_eq) > 0.0)
    assert abs(float(z_eq[3] - z_eq[2])) < 0.05


def test_stream_shards_fifo_preserves_local_file_uri(tmp_path: Path) -> None:
    """Zero-copy file:// FIFO must never unlink local source shard on early close."""
    src = tmp_path / "local.tar"
    src.write_bytes(b"abc")
    stop = threading.Event()
    with closing(
        cloud_mod.stream_shards_fifo(
            [("local.tar", src.as_uri())], fifo_dir=tmp_path / "fifo", stop=stop
        )
    ) as it:
        yielded = next(it)
    assert yielded == src
    assert src.is_file()


def _mk_r3_archive(
    rng: np.random.Generator, n: int, *, ra0: float, prefix: str
) -> e34.ExtractedArchive:
    bp = np.full((n, len(e34.PHOT_BANDS), 2), np.nan, dtype=np.float32)
    for c in range(6):
        bp[:, c, 0] = rng.uniform(5.0, 40.0, size=n).astype(np.float32)
        bp[:, c, 1] = 1.0
    return e34.ExtractedArchive(
        sample_ids=[f"{prefix}_{i}" for i in range(n)],
        ra_deg=np.linspace(ra0, ra0 + 0.05, n),
        dec_deg=np.full(n, 2.0),
        field_names=[prefix] * n,
        z_cls=rng.normal(size=(n, 16)).astype(np.float32),
        z_spec=np.zeros((n, 0), dtype=np.float32),
        u_obs=rng.normal(size=(n, manifold_mod.NUISANCE_DIM)),
        phot_vec=rng.normal(size=(n, 4)).astype(np.float32),
        spike=np.zeros(n, dtype=np.float32),
        band_phot=bp,
        e3c_scores=np.zeros((n, 5), dtype=np.float32),
        achrom_morph=rng.normal(size=(n, 6)).astype(np.float32),
        compact_ratio=np.full(n, 0.5, dtype=np.float32),
    )


def test_r3_f2_asymmetric_hst_sidecar_lobo(tmp_path: Path) -> None:
    """Asymmetric ref-only and blind-only HST sidecars must not crash LOBO."""
    rng = np.random.default_rng(41)
    ref_a = _mk_r3_archive(rng, 48, ra0=10.0, prefix="ref")
    bl_a = _mk_r3_archive(rng, 24, ra0=50.0, prefix="bl")
    hst_ref, hst_bl = tmp_path / "hst_ref.npz", tmp_path / "hst_bl.npz"
    for p, arch in ((hst_ref, ref_a), (hst_bl, bl_a)):
        n_s = len(arch.sample_ids)
        np.savez(
            p,
            sample_id=np.array(arch.sample_ids),
            hst_bands=np.array(hst_mod.HST_BANDS),
            hst_flux=rng.uniform(2.0, 15.0, size=(n_s, 3)).astype(np.float32),
            hst_err=np.ones((n_s, 3), dtype=np.float32),
            has_hst=np.ones(n_s, dtype=np.bool_),
            unit_pix_arcsec=np.float32(hst_mod.JWST_REF_PIX_ARCSEC),
            noise_inflated=np.array(1, dtype=np.bool_),
        )
    r_ref = e34.run_engine4_v7(
        ref_a,
        bl_a,
        opts=e34.Engine4V7Options(
            work_dir=tmp_path / "e4_ref", hst_sidecar_ref=hst_ref
        ),
    )
    r_bl = e34.run_engine4_v7(
        ref_a,
        bl_a,
        opts=e34.Engine4V7Options(
            work_dir=tmp_path / "e4_bl", hst_sidecar_blind=hst_bl
        ),
    )
    assert r_ref["n_blind"] == 24
    assert r_bl["n_blind"] == 24


def test_r3_f2_gpd_exp_floor_and_sed_err_mask() -> None:
    """Light-tailed GPD clamps to exponential and err<=0 SED masks to NaN."""
    rng = np.random.default_rng(41)
    u_vals = np.concatenate([rng.uniform(0.0, 1.0, size=200), [1.5, 5.0, 12.0]])
    s_u = evt_surprise(u_vals)
    assert np.all(np.isfinite(s_u))
    assert float(s_u[-1]) > float(s_u[-2]) > float(s_u[-3])

    lam = np.array([0.90, 1.15, 1.50, 2.00, 2.77, 3.56, 4.44], dtype=np.float64)
    flx = np.full((1, len(lam)), 10.0, dtype=np.float64)
    err = np.array([[0.0, -1.0, math.nan, 1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
    bf = spectral_mod.analytical_sed_bayes_factors(
        flx, err, lam_um=lam, dlam_um=np.full_like(lam, 0.3)
    )
    assert all(not np.isinf(v).any() for v in bf.values())


def test_r3_f2_manifold_guards() -> None:
    """Cosine metric requires unit_norm=True and program_ids must match."""
    rng = np.random.default_rng(42)
    z_ref = rng.normal(size=(40, 16)).astype(np.float32)
    z_q = rng.normal(size=(8, 16)).astype(np.float32)
    meta_r = manifold_mod.ReferenceMetadata(
        u_obs=rng.normal(size=(40, manifold_mod.NUISANCE_DIM)),
        ra_deg=np.linspace(10.0, 30.0, 40),
        dec_deg=np.zeros(40),
        field_ids=np.arange(40) % 5,
        program_masks=np.full(40, 1, dtype=np.uint64),
        program_ids=np.arange(40, dtype=np.int32) % 4,
    )
    meta_q = manifold_mod.ReferenceMetadata(
        u_obs=rng.normal(size=(8, manifold_mod.NUISANCE_DIM)),
        ra_deg=np.linspace(50.0, 70.0, 8),
        dec_deg=np.zeros(8),
        field_ids=np.full(8, 99, dtype=np.intp),
        program_masks=np.full(8, 2, dtype=np.uint64),
    )
    idx_euc = manifold_mod.DeconfoundedReferenceIndex(z_ref, meta_r, unit_norm=False)
    with pytest.raises(ValueError, match="unit_norm=True"):
        idx_euc.query_cohort_ood(z_q, meta_q, metric="cosine")
    with pytest.raises(ValueError, match="program_ids"):
        idx_euc.query_cohort_ood(z_q, meta_q, metric="euclidean")


def test_r3_f16_cohort_cuda_cpu_parity() -> None:
    """Cohort GPU scoring matches CPU across n in (7, 8) and restores precision."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    rng = np.random.default_rng(42)
    z_ref = rng.normal(size=(140, 24)).astype(np.float32)
    meta_r = manifold_mod.ReferenceMetadata(
        u_obs=rng.normal(size=(140, manifold_mod.NUISANCE_DIM)),
        ra_deg=np.linspace(10.0, 30.0, 140),
        dec_deg=np.zeros(140),
        field_ids=np.arange(140) % 7,
        program_masks=np.full(140, 1, dtype=np.uint64),
        program_ids=np.arange(140, dtype=np.int32) % 5,
    )
    z_q = rng.normal(size=(68, 24)).astype(np.float32)
    pools = np.tile(np.arange(80, dtype=np.intp), (68, 1))
    for metric, u_norm in (("euclidean", False), ("cosine", True)):
        idx = manifold_mod.DeconfoundedReferenceIndex(z_ref, meta_r, unit_norm=u_norm)
        zq_u = manifold_mod._unit_rows(z_q, dtype=np.float32) if u_norm else z_q
        cpu_s = np.array([
            idx._score_one_cohort_row(pools[i], zq_u[i], take=15, metric=metric)
            for i in range(len(pools))
        ])
        assert np.allclose(
            cpu_s,
            idx._score_pools_gpu(pools, zq_u, take=15, metric=metric),
            atol=2e-3,
            equal_nan=True,
        )
    idx_e = manifold_mod.DeconfoundedReferenceIndex(z_ref, meta_r, unit_norm=False)
    for n_q in (7, 8):
        zq_n = rng.normal(size=(n_q, 24)).astype(np.float32)
        mq = manifold_mod.ReferenceMetadata(
            u_obs=rng.normal(size=(n_q, manifold_mod.NUISANCE_DIM)),
            ra_deg=np.linspace(50.0, 55.0, n_q),
            dec_deg=np.zeros(n_q),
            field_ids=np.full(n_q, 99, dtype=np.intp),
            program_masks=np.full(n_q, 1 << 10, dtype=np.uint64),
            program_ids=np.full(n_q, 9, dtype=np.int32),
        )
        got = idx_e.query_cohort_ood(zq_n, mq, cohort=40, k=10, metric="euclidean")
        assert np.all(np.isfinite(got))


def test_r3_c6_phot_chi2_knn_cuda_cpu_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """_phot_chi2_knn_raw GPU matches CPU across n=63/64 and tiled self_cols."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    rng = np.random.default_rng(42)
    n_bank = e34.PHOT_KNN_BANK_TILE + 40
    rf = rng.uniform(5.0, 40.0, size=(n_bank, 6))
    rn = np.linalg.norm(rf, axis=1, keepdims=True)
    bank = (rf / rn, np.full_like(rf, 1.5) / rn)
    for n_rows in (63, 64):
        qf = rng.uniform(5.0, 40.0, size=(n_rows, 6))
        qe = np.full_like(qf, 1.5)
        sc = np.arange(n_rows, dtype=np.intp) % n_bank
        got = e34._phot_chi2_knn_raw((qf, qe), bank, k=10, self_cols=sc)
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_available", lambda: False)
            want = e34._phot_chi2_knn_raw((qf, qe), bank, k=10, self_cols=sc)
        assert np.allclose(got, want, atol=1e-4, rtol=1e-4)


def test_r3_f5_paired_head_promoted_cols(tmp_path: Path) -> None:
    """PairedHeadConfig validation, max-width selection, and promoted_cols work."""
    with pytest.raises(ValueError, match="Invalid PairedHeadConfig"):
        ph_mod.PairedHeadConfig(embed_dim=16, hidden_dim=15, num_heads=4)
    h4 = ph_mod.PairedInjectionHead(
        ph_mod.PairedHeadConfig(embed_dim=8, hidden_dim=8, num_heads=2, num_outputs=4)
    )
    h1 = ph_mod.PairedInjectionHead(
        ph_mod.PairedHeadConfig(embed_dim=8, hidden_dim=8, num_heads=2, num_outputs=1)
    )
    p4 = ph_mod.save_paired_head(
        h4,
        tmp_path / "h4.safetensors",
        backbone_sha256="sha_a",
        preset="tiny",
        promoted_cols=(True, False, True, False),
    )
    p1 = ph_mod.save_paired_head(
        h1, tmp_path / "h1.safetensors", backbone_sha256="sha_a", preset="tiny"
    )
    assert ph_mod.read_paired_head_promoted_cols(p4) == (True, False, True, False)
    assert lw_mod._matching_paired_head_paths(
        {"paired_heads": [str(p1), str(p4)]}, bb_sha="sha_a"
    )[0] == [p4]

    rng = np.random.default_rng(43)
    r_arr = np.column_stack([
        rng.normal(0.0, 1.0, 40),
        rng.normal(0.0, 1.0, 40),
        np.ones(40),
        rng.normal(0.0, 1.0, 40),
    ]).astype(np.float32)
    empty = e34._empty_archive(4)
    pz = lw_mod._standardize_paired_logit(
        replace(empty, paired_logit=r_arr),
        replace(empty, paired_logit=np.array([[5.0, 5.0, 1.0, 5.0]], dtype=np.float32)),
        promoted_cols=(True, False, True, True),
    )
    assert pz is not None
    assert float(pz[0, 0]) > 3.0
    assert np.isnan(pz[0, 1])
    assert np.isnan(pz[0, 2])


def test_r3_f5_q5_compactness_and_bf16_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q5 rejects extended galaxies and _load_unets respects BF16 hardware guard."""
    ok_q5 = lw_mod._q5_compact_ok(
        {
            "compact_ratio": np.array([0.85, 0.10, math.nan], dtype=np.float32),
            "field": np.array(["f0", "f0", "f0"]),
        },
        np.array([10.0, 10.0, 10.0], dtype=np.float64),
    )
    assert ok_q5.tolist() == [True, False, True]

    net = res_mod.HeteroscedasticResidualUNet(res_mod.RESIDUAL_PRESETS["het_35m_v7"])
    ck = tmp_path / "u_v7.safetensors"
    save_file(net.state_dict(), str(ck))
    calls = {"n": 0}

    def _no_bf16(**_kw: object) -> bool:
        calls["n"] += 1
        return False

    def _stay_cpu(
        self: res_mod.HeteroscedasticResidualUNet, *_a: object, **_kw: object
    ) -> res_mod.HeteroscedasticResidualUNet:
        return self

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", _no_bf16)
    monkeypatch.setattr(res_mod.HeteroscedasticResidualUNet, "to", _stay_cpu)
    loaded = lw_mod._load_unets([str(ck)], torch.device("cuda"), preset="het_35m_v7")
    assert calls["n"] == 1
    assert loaded[0].stem.weight.dtype == torch.float32


def test_r3_f6_lobo_mar_joint_em_and_outliers() -> None:
    """MAR Joint-EM LOBO resists narrow-deep missingness and saturated stars."""
    rng = np.random.default_rng(44)
    lam = np.array([0.90, 1.15, 1.50, 2.00, 2.77, 3.56, 4.44, 7.70])
    base = np.exp(rng.normal(2.0, 0.4, size=(180, 1))) * np.linspace(1.0, 2.5, 8)
    flx = base + rng.normal(0.0, 0.2, size=base.shape)
    err = np.full_like(flx, 0.2)
    flx[45:, 6:] = np.nan
    err[45:, 6:] = np.nan
    flx[:8] *= 50.0
    lobo = manifold_mod.PhotometricLOBOModel().fit(flx, err, lam_um=lam)
    assert lobo._mu is not None
    assert lobo._sigma is not None
    assert np.all(np.isfinite(lobo._mu))
    assert np.all(np.isfinite(lobo._sigma))
    assert float(np.min(np.linalg.eigvalsh(lobo._sigma))) > 0.0

    q_clean = np.exp(rng.normal(2.0, 0.3, size=(30, 1))) * np.linspace(1.0, 2.5, 8)
    q_err = np.full_like(q_clean, 0.2)
    q_out = q_clean[:1].copy()
    q_out[0, 3] *= 10.0
    assert (
        float(lobo.score(q_out, q_err[:1])[0])
        > float(np.nanmax(lobo.score(q_clean, q_err))) + 3.0
    )


def test_r3_f7_download_band_pair_and_f10_hf_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_download_band_pair handles _rms/_i2d; hf_retry retries transient blips."""
    calls: list[tuple[str, str]] = []

    def _fake_dl(url: str, dst: Path, **_kw: object) -> Path:
        calls.append((url, dst.name))
        dst.write_bytes(b"ok")
        return dst

    monkeypatch.setattr(harvest_mod, "download_file", _fake_dl)
    with harvest_mod._download_band_pair(
        "https://example.org/tile_f444w_i2d.fits?sig=1",
        "https://example.org/tile_f444w_i2d.fits?sig=1",
        tmp_path,
        prefix="f444w",
    ) as (sci_p, wht_p):
        assert sci_p == wht_p
        assert len(calls) == 1
    with harvest_mod._download_band_pair(
        "https://example.org/canucs_f090w_sci.fits.gz?x=1",
        "https://example.org/canucs_f090w_rms.fits.gz?x=1",
        tmp_path,
        prefix="f090w",
    ) as (sci_p, wht_p):
        assert sci_p.name.endswith("_sci.fits.gz")
        assert wht_p.name.endswith("_rms.fits.gz")

    resp_503, resp_404 = requests.Response(), requests.Response()
    resp_503.status_code, resp_404.status_code = 503, 404
    assert cloud_mod.is_transient_hf_error(TimeoutError("t")) is True
    assert cloud_mod.is_transient_hf_error(requests.HTTPError(response=resp_503))
    assert not cloud_mod.is_transient_hf_error(requests.HTTPError(response=resp_404))
    assert cloud_mod.is_transient_hf_error(ValueError("bad")) is False

    def _no_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr(time, "sleep", _no_sleep)
    tries = {"n": 0}

    def _flaky() -> int:
        tries["n"] += 1
        if tries["n"] < 3:
            err_msg = "transient"
            raise TimeoutError(err_msg)
        return 7

    assert cloud_mod.hf_retry(_flaky, label="t", max_attempts=4) == 7
    assert tries["n"] == 3


def test_r3_c5_c7_c8_c26_c27_guards(tmp_path: Path) -> None:
    """Verify zero-area WCS, HST sidecar, ensemble NaN, e3c_cols, and cache guards."""
    hdr = fits.Header({
        "NAXIS": 2,
        "NAXIS1": 16,
        "NAXIS2": 16,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": 8.0,
        "CRPIX2": 8.0,
        "CRVAL1": 150.0,
        "CRVAL2": 2.0,
        "CDELT1": 0.0,
        "CDELT2": 0.0,
        "BUNIT": "Jy",
    })
    assert to_mjy_sr(hdr) is None

    for name, sids, upix, pat in (
        ("dup.npz", ["s0", "s0"], 0.04, "duplicate"),
        ("bad_pix.npz", ["s0"], 0.0, "unit_pix_arcsec"),
    ):
        p = tmp_path / name
        n_s = len(sids)
        np.savez(
            p,
            sample_id=np.array(sids),
            hst_bands=np.array(hst_mod.HST_BANDS),
            hst_flux=np.ones((n_s, 3), dtype=np.float32),
            hst_err=np.ones((n_s, 3), dtype=np.float32),
            has_hst=np.ones(n_s, dtype=np.bool_),
            unit_pix_arcsec=np.float32(upix),
        )
        with pytest.raises(ValueError, match=pat):
            hst_mod.load_hst_sidecar(p, ["s0"])

    comps = np.random.default_rng(45).normal(size=(2, 7, 30))
    comps[0, 1, 0] = math.nan
    comb, ood, z_out = lw_mod.ensemble(
        comps,
        np.zeros((2, 30)),
        np.zeros(30),
        fids=np.zeros(30, dtype=np.intp),
        strata=np.zeros(30, dtype=np.intp),
        v7=True,
    )
    assert np.all(np.isfinite(comb))
    assert np.all(np.isfinite(ood))
    assert np.isnan(z_out[0, 1, 0])
    with pytest.raises(ValueError, match="finite with positive scales"):
        me_mod.estimate_fixed_aperture_dimming_mag(10.0, 2.0, aper_arcsec=0.0)

    bad_u = tmp_path / "bad_u"
    bad_u.mkdir()
    np.savez(
        bad_u / "00000.npz",
        ids=np.array(["s0"]),
        e3c_scores=np.zeros((1, 5), dtype=np.float32),
        u_unet_mi=np.zeros(1, dtype=np.float32),
        e3c_cols=np.array(["a", "b", "c", "d", "e"]),
    )
    with pytest.raises(ValueError, match="e3c_cols"):
        lw_mod._load_unet_named_shards(bad_u, 1)

    assert res_mod._cached_box_area(32, 32, 9).flags.writeable is False
    with pytest.raises(ValueError, match="raw="):
        res_mod.prepare_unet_inputs(
            (torch.zeros(1, 4, 64, 64), torch.zeros(1, 6)),
            torch.zeros(1, 64, 64, dtype=torch.bool),
            res_mod.RESIDUAL_PRESETS["het_35m_v7"],
        )


def test_r3_f17_token_compaction_parity() -> None:
    """Pass-1 token compaction matches uncompacted full-sequence eval forward."""
    cfg = bb_mod.BACKBONE_PRESETS["tiny_v7_p8"]
    bb = bb_mod.JWSTFoundationBackbone(cfg).eval()
    packed = bb_mod.PackedBandInputs(
        flux_ref=torch.randn(2, 64, 64),
        wht_cal=torch.ones(2, 64, 64),
        m_opt=torch.zeros(2, 6),
        batch_idx=torch.tensor([0, 1], dtype=torch.long),
        stream_id=torch.tensor([0, 0], dtype=torch.long),
        band_slot=torch.tensor([0, 0], dtype=torch.long),
        batch_size=2,
    )
    tok_c, ro_c, pv_c = bb.forward_tokens(packed, return_readouts=True)
    with torch.no_grad():
        tokens, pv_raw = bb.stem(packed)
        rope = bb_mod._cached_axial_rope(
            bb._rope_cache, cfg, device=tokens.device, head_dim=bb.head_dim
        )
        h_ref = tokens
        ro_ref: dict[int, torch.Tensor] = {}
        for idx, blk in enumerate(bb.blocks, start=1):
            h_ref = blk(h_ref, rope, attn_mask=pv_raw[:, None, None, :])
            if idx in cfg.readout_layers:
                ro_ref[idx] = h_ref
        tok_ref = bb.norm(h_ref) * pv_raw.to(dtype=h_ref.dtype).unsqueeze(-1)
    assert torch.equal(pv_c, pv_raw)
    assert torch.allclose(tok_c, tok_ref, atol=1e-5)
    for layer_i, r_ref in ro_ref.items():
        assert torch.allclose(ro_c[layer_i][pv_raw], r_ref[pv_raw], atol=1e-5)


def test_r3_p16_f23_and_view_run_val_shards(tmp_path: Path) -> None:
    """One-sided affine leverage, bounded autopilot tail, and val manifest shards."""
    rng = np.random.default_rng(46)
    xy_edge = np.column_stack([
        rng.uniform(10.0, 40.0, size=20),
        rng.uniform(-10.0, 10.0, size=20),
    ])
    tie_edge = me_mod.tie_local_anchors(
        rng.normal(0.0, 2.0, size=(20, 2)), xy_edge, affine=True, min_anchors=8
    )
    assert tie_edge.intercept_leverage > 4.0 / max(tie_edge.n_used, 1)

    rc, tail, _ = ap_mod._run_job_subprocess(
        ["-c", "print('\\n'.join(str(i) for i in range(50)))"],
        cwd=tmp_path,
        on_heartbeat=lambda _t: None,
    )
    assert rc == 0
    assert tail.strip().endswith("49")

    tar_p = tmp_path / "val_shard.tar"
    val_npz = tmp_path / "val_0.npz"
    np.savez(val_npz, dummy=np.array([1]))
    with tarfile.open(tar_p, "w") as tf:
        tf.add(val_npz, arcname="val_0.npz")
    man_p = tmp_path / "man.json"
    man_p.write_text(
        json.dumps({"train": [], "val": [tar_p.as_uri()]}), encoding="utf-8"
    )
    chrom = vr_mod.export_queue_viewer_bundle(
        man_p, tmp_path / "missing_s0.npz", keep_sids={"val_0"}, out_dir=tmp_path / "b"
    )
    assert "val_0" in chrom


def test_r4_f2_separable_resample_parity() -> None:
    """Separable integer-multiplicity BLAS matches exact 2D box resampling."""
    rng = np.random.default_rng(77)
    img = rng.normal(10.0, 2.0, size=(80, 80)).astype(np.float32)
    wht = np.ones_like(img) * 4.0
    img[30, 30] = np.nan
    wht[31, 31] = 0.0
    for src_pix, dst_pix, center in (
        (0.04, 0.03, (40.5, 40.25)),
        (0.02, 0.03, (39.75, 41.5)),
        (0.06, 0.09, (40.0, 39.5)),
    ):
        spec = harmonize_mod.ResampleSpec(
            src_pix_arcsec=src_pix,
            dst_pix_arcsec=dst_pix,
            dst_size=16,
            rot_deg=0.0,
            center_xy=center,
        )
        f_sep, w_sep, _ = harmonize_mod.resample_affine_area(img, wht, spec)
        ratio = dst_pix / src_pix
        roi = harmonize_mod._roi_bounds(
            center, img.shape, math.ceil(0.5 * math.hypot(16, 16) * ratio) + 2
        )
        f_2d, w_2d = harmonize_mod._box_overlap_sample(
            img[roi[2] : roi[3], roi[0] : roi[1]].astype(np.float64),
            wht[roi[2] : roi[3], roi[0] : roi[1]].astype(np.float64),
            harmonize_mod._affine_coords(
                (center[0] - roi[0], center[1] - roi[2]), spec, ratio=ratio
            ),
            ratio=ratio,
            rot_deg=0.0,
        )
        assert float(np.max(np.abs(f_sep - f_2d))) <= 2e-6
        assert float(np.max(np.abs(w_sep - w_2d))) == 0.0


def test_r4_f5_safe_world2pix() -> None:
    """safe_world2pix handles antipodal arrays and scalar inputs cleanly."""
    w = WCS(naxis=2)
    w.wcs.crpix = [50.0, 50.0]
    w.wcs.cdelt = [-0.03 / 3600.0, 0.03 / 3600.0]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    xs, ys = safe_world2pix(w, np.array([150.0, 330.0]), np.array([2.0, -2.0]))
    assert math.isfinite(float(xs[0]))
    assert math.isfinite(float(ys[0]))
    sx, sy = safe_world2pix(w, 150.0, 2.0)
    assert math.isfinite(float(sx))
    assert math.isfinite(float(sy))


def test_r4_f4_nan_safety_and_f10_f24_streamed_schema(tmp_path: Path) -> None:
    """NaN rows survive v7 Engine 4 and archive schema checks fail fast."""
    rng = np.random.default_rng(78)
    ref_a = _mk_r3_archive(rng, 40, ra0=10.0, prefix="ref")
    bl_a = _mk_r3_archive(rng, 20, ra0=50.0, prefix="bl")
    ref_a.z_cls[0, 0] = np.nan
    bl_a.z_cls[0, 0] = np.nan
    rep = e34.run_engine4_v7(
        ref_a, bl_a, opts=e34.Engine4V7Options(work_dir=tmp_path / "e4_nan")
    )
    assert rep["n_blind"] == 20
    assert rep["n_phys_ref"] == 40

    a1 = replace(ref_a, paired_logit=np.ones(40, dtype=np.float32))
    a2 = replace(ref_a, paired_logit=None)
    with pytest.raises(ValueError, match="Incompatible archive shard schema"):
        e34.concat_archives([a1, a2], embed_dim=16, limit=0)
    p1, p2 = tmp_path / "s1.npz", tmp_path / "s2.npz"
    e34._save_archive(a1, p1)
    e34._save_archive(a2, p2)
    with pytest.raises(ValueError, match="Incompatible archive shard schema"):
        e34._load_cached_archive_streamed([p1, p2], embed_dim=16, limit=0)
    loaded = e34._load_cached_archive_streamed(
        [p1], embed_dim=16, limit=0, fields=frozenset({"ra_deg", "dec_deg"})
    )
    assert loaded.sample_ids == a1.sample_ids
    assert np.array_equal(loaded.ra_deg, a1.ra_deg)
    assert loaded.z_cls.shape == (40, 16)


def test_r4_f19_adaptive_rgb_and_triage_description() -> None:
    """MIRI-hero RGB rescues NIRCam-dark Q4 sources and triage text drops raw dicts."""
    flux = np.zeros((3, 64, 64), dtype=np.float64)
    wht = np.ones_like(flux)
    flux[2, 32, 32] = 25.0  # F770W 25 sigma while NIRCam is 0
    rows = {"f150w": 0, "f444w": 1, "f770w": 2}
    lbl, names = vr_mod._select_adaptive_rgb(flux, rows, wht=wht)
    assert lbl.startswith("F770W")
    assert names[0] == "f770w"
    desc = vr_mod._format_triage_desc({
        "triage_status": "novel_candidate",
        "mw_matches": [{"catalog": "CSC21", "sep_arcsec": 0.42}],
        "mw_best_p_chance": 0.0012,
        "l2_status": "pass",
        "chromatic_offset_mas": 14.5,
    })
    assert "Triage: novel_candidate" in desc
    assert "CSC21" in desc
    assert "L2: pass" in desc
    assert "nan" not in desc.lower()


def test_miri_view_ignores_nircam_noise_peaks() -> None:
    """A 3.5 sigma NIRCam peak is noise, so it must not hide a MIRI source."""
    flux = np.zeros((4, 64, 64))
    flux[3, 32, 32] = 9.0
    rows = {"f150w": 0, "f277w": 1, "f444w": 2, "f770w": 3}
    for peak, first in ((3.5, "f770w"), (4.5, "f444w")):
        flux[2, 32, 32] = peak
        _, names = vr_mod._select_adaptive_rgb(flux, rows, wht=np.ones_like(flux))
        assert names[0] == first


def test_r4_f25_lazy_e3c_and_f30_phases_outer_unet_parity() -> None:
    """Phases-outer _unet_moments matches single-net eval and rejects bad floor_mas."""
    net1 = res_mod.HeteroscedasticResidualUNet(res_mod.RESIDUAL_PRESETS["tiny"]).eval()
    net2 = res_mod.HeteroscedasticResidualUNet(res_mod.RESIDUAL_PRESETS["tiny"]).eval()
    sc, cx = res_mod.make_guarded_checkerboard_masks(64, 64)
    masks = (torch.from_numpy(sc), torch.from_numpy(cx))
    x4 = torch.randn(2, 4, 64, 64)
    meta = torch.zeros(2, 6)
    mu_both, lv_both = lw_mod._unet_moments([net1, net2], masks, x4=x4, meta=meta)
    mu1, lv1 = lw_mod._unet_moments([net1], masks, x4=x4, meta=meta)
    assert torch.allclose(mu_both[0], mu1[0], atol=1e-6)
    assert torch.allclose(lv_both[0], lv1[0], atol=1e-6)
    with pytest.raises(ValueError, match="floor_mas"):
        me_mod.fit_proper_motion(
            me_mod.MotionSeries(
                np.array([2020.0, 2024.0]),
                np.array([0.0, 10.0]),
                np.array([0.0, 0.0]),
                np.array([1.0, 1.0]),
            ),
            floor_mas=-1.0,
        )


def test_f24_prepilot_viewer_axes_lru_and_readonly_fastfail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F24: exact -log10 p axes (no SAE clamp), lane/triage plumbing, locked close."""
    # 1. Exact -log10 p calibration and retired z_m[6] gate on v7
    z_arr = np.zeros((2, 7, 1), dtype=np.float64)
    z_arr[:, 0, 0] = 3.0902323
    z_arr[:, 5, 0] = -1.5
    z_arr[:, 6, 0] = 0.0
    ens = {
        "ids": ["src_0"],
        "fields": ["f1"],
        "ra": np.array([150.0]),
        "dec": np.array([2.0]),
        "comb": np.array([4.0]),
        "ranks": np.array([1]),
        "rho": np.array([0.1]),
        "quar": np.array([False]),
        "z_mean": z_arr.mean(axis=0),
        "is_v7": True,
        "report": {"n_blind": 100, "quarantined": 0, "ax3_gallery": "none"},
    }
    row = vr_mod._ensemble_row(0, 0, "Q1_lens_arc", ens=ens, phot={})
    assert abs(float(row["axis_E1_embedding"]) - 3.0) < 0.02
    assert float(row["axis_E4_tension"]) < 0.05  # negative z=-1.5 not clamped by z[6]=0

    # 2. _evidence plumbs lane/triage strictly on Tier B rows (panels present)
    ev_v7 = view_mod._evidence(
        pd.Series({
            "panels": 4,
            "lane": "Q4_miri_obscured",
            "triage_status": "no match found",
        })
    )
    assert ev_v7["lane"] == "Q4_miri_obscured"
    assert ev_v7["triage"] == "no match found"
    ev_a = view_mod._evidence(pd.Series({"score": 1.0, "lane": "tail"}))
    assert "lane" not in ev_a
    assert "triage" not in ev_a

    # 3. Read-only verdicts fast-fail (< 0.5 s instead of 20 s spin)
    def _deny_open(*_args: object, **_kwargs: object) -> int:
        raise PermissionError

    monkeypatch.setattr(os, "open", _deny_open)
    t0 = time.monotonic()
    with pytest.raises(OSError, match="read-only"):
        verd_mod.save_verdict(tmp_path, "src_0", "interesting")
    assert time.monotonic() - t0 < 0.5


def test_claude1_viewer_triage_and_seed_scale() -> None:
    """Verify viewer triage NaNs, Q0 denominator, seed z-scale, and isolation."""
    from jwst_peculiar.tierb import view_run as vr_mod
    from jwst_peculiar.tierb.discovery_triage import triage_candidates

    desc_nan = vr_mod._format_triage_desc({
        "has_wfss_coverage": float("nan"),
        "chromatic_offset_mas": 12.0,
        "chromatic_blend_flag": float("nan"),
    })
    assert "WFSS" not in desc_nan
    assert "blend-flag" not in desc_nan
    rng = np.random.default_rng(7)
    shared = rng.standard_normal(500)
    z_cube = np.zeros((2, 7, 500), dtype=np.float64)
    z_cube[0, 0] = 0.8 * shared + 0.6 * rng.standard_normal(500)
    z_cube[1, 0] = 0.8 * shared + 0.6 * rng.standard_normal(500)
    zm = vr_mod._nanmean_seeds(z_cube)
    assert abs(float(np.std(zm[0])) - 1.0) < 0.02
    assert float(np.max(zm[0])) == pytest.approx(2.879, abs=1e-3)
    q0_row = vr_mod._ensemble_row(
        0,
        0,
        "Q0_quarantine_audit",
        ens={
            "ids": ["src_0"],
            "fields": ["f0"],
            "ra": np.array([150.0]),
            "dec": np.array([2.0]),
            "comb": np.array([1.0]),
            "ranks": np.array([98]),
            "rho": np.array([0.9]),
            "quar": np.array([True]),
            "z_mean": np.zeros((7, 1), dtype=np.float64),
            "is_v7": True,
            "report": {"n_blind": 100, "quarantined": 10, "ax3_gallery": "none"},
        },
        phot={},
    )
    assert "of 100 by combined score." in str(q0_row["description"])
    tr_iso = triage_candidates(
        ["cand_0"],
        np.array([150.0]),
        np.array([2.0]),
        catalogs=[],
        all_sky=(np.array([150.0 + 0.5 / 3600.0]), np.array([2.0])),
    )
    assert tr_iso[0]["isolated_1as"] is False


def test_multi_seed_rank_scale_matches_one_seed() -> None:
    """Verify that the top of 5,000 objects reads 3.70 with one seed or two."""
    raw = np.random.default_rng(3).standard_normal((7, 5000))
    z_one = lw_mod._rank_gauss_by_group(raw, np.zeros(5000, dtype=np.intp))
    one = vr_mod._nanmean_seeds(z_one[None])
    two = vr_mod._nanmean_seeds(np.stack([z_one, z_one]))
    np.testing.assert_allclose(two, one, atol=1e-9)
    top = vr_mod._gauss_z_to_neg_log10_p(float(np.max(two[0])))
    assert top == pytest.approx(math.log10(5001.0), abs=1e-3)


def test_assess_local_seam_catches_three_anchor_side() -> None:
    """Verify that three anchors on the far side of a seam still reject it."""
    x = np.r_[np.arange(-38.0, -1.0), 1.0, 2.0, 3.0]
    xy = np.column_stack([x, np.tile([-9.0, -3.0, 3.0, 9.0], 10)])
    offs = np.zeros_like(xy)
    offs[x > 0.0, 0] = 75.0
    assert not me_mod.assess_local_seam(offs, xy).is_clean


def test_claude1_lso_veto_and_holdout_guards(tmp_path: Path) -> None:
    """Verify LSO radius persistence, >=60 arcsec enforcement, and holdout check."""
    from jwst_peculiar.tierb import laptop_worker as lw_mod
    from jwst_peculiar.tierb.manifold import PhysicalArtifactVeto

    rng = np.random.default_rng(11)
    x_v = np.vstack([rng.normal(-2.0, 0.3, (20, 4)), rng.normal(2.0, 0.3, (20, 4))])
    y_v = np.array([False] * 20 + [True] * 20)
    sky_l = (np.linspace(10.0, 10.1, 40), np.zeros(40))
    far = (np.array([50.0]), np.array([0.0]))
    ref_m, hold_m = tmp_path / "ref.json", tmp_path / "hold.json"
    ref_m.write_text(json.dumps({"train": ["https://x/a.tar"]}), encoding="utf-8")
    vp_ok = (
        PhysicalArtifactVeto()
        .fit_leave_survey_out(
            x_v, y_v, label_sky=sky_l, survey_sky=far, radius_arcsec=60.0
        )[0]
        .save(tmp_path / "veto_ok.json", blind_manifest=ref_m)
    )
    assert PhysicalArtifactVeto.load(vp_ok).lso_radius_arcsec == 60.0
    assert (
        lw_mod._load_checked_veto({
            "veto_model": str(vp_ok),
            "blind": str(ref_m),
            "require_lso_veto": True,
        })
        is not None
    )
    vp_lo = (
        PhysicalArtifactVeto()
        .fit_leave_survey_out(
            x_v, y_v, label_sky=sky_l, survey_sky=far, radius_arcsec=15.0
        )[0]
        .save(tmp_path / "veto_lo.json")
    )
    with pytest.raises(ValueError, match="leave-survey-out floor"):
        lw_mod._load_checked_veto({"veto_model": str(vp_lo)})
    vp_plain = PhysicalArtifactVeto().fit(x_v, y_v).save(tmp_path / "veto_plain.json")
    with pytest.raises(ValueError, match="missing lso_radius_arcsec"):
        lw_mod._load_checked_veto({
            "veto_model": str(vp_plain),
            "require_lso_veto": True,
        })
    v_empty, _ = PhysicalArtifactVeto().fit_leave_survey_out(
        x_v,
        y_v,
        label_sky=sky_l,
        survey_sky=(np.array([]), np.array([])),
        radius_arcsec=60.0,
    )
    assert v_empty.lso_radius_arcsec is None
    hold_m.write_text(json.dumps({"train": ["https://y/a.tar"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="shares 1 training shard"):
        lw_mod._validate_holdout_disjoint({
            "ref": str(ref_m),
            "holdout_null_ref": str(hold_m),
        })


def test_veto_is_bound_to_its_blind_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify hash persistence, mismatch rejection, and older veto files."""
    fit_m, other_m = tmp_path / "fit.json", tmp_path / "other.json"
    fit_m.write_text(json.dumps({"train": ["a.tar"]}), encoding="utf-8")
    other_m.write_text(json.dumps({"train": ["b.tar"]}), encoding="utf-8")
    x_v = np.r_[np.full((20, 4), -2.0), np.full((20, 4), 2.0)]
    veto, _ = manifold_mod.PhysicalArtifactVeto().fit_leave_survey_out(
        x_v,
        np.arange(40) >= 20,
        label_sky=(np.linspace(10.0, 10.1, 40), np.zeros(40)),
        survey_sky=(np.array([50.0]), np.array([0.0])),
    )
    older = {"veto_model": str(veto.save(tmp_path / "v0.json")), "blind": str(fit_m)}
    # A run that started before the hash was saved must still reach its later passes.
    assert lw_mod._load_checked_veto({**older, "require_lso_veto": True}) is not None
    assert "has no blind_manifest_sha256" in capsys.readouterr().err

    bound_p = veto.save(tmp_path / "v1.json", blind_manifest=fit_m)
    bound = manifold_mod.PhysicalArtifactVeto.load(bound_p)
    assert bound.blind_manifest_sha256 == cloud_mod.file_sha256(fit_m)
    spec = {"veto_model": str(bound_p), "blind": str(fit_m), "require_lso_veto": True}
    assert lw_mod._load_checked_veto(spec) is not None
    # A recorded hash is always checked, even when the spec does not require one.
    with pytest.raises(ValueError, match="not the manifest being scored"):
        lw_mod._load_checked_veto({"veto_model": str(bound_p), "blind": str(other_m)})


def test_holdout_guard_warns_and_rejects_training_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify the v7 fallback warning and the backbone training manifest check."""
    ref_m, hold_m = tmp_path / "ref.json", tmp_path / "hold.json"
    ref_m.write_text(json.dumps({"train": ["a.tar"]}), encoding="utf-8")
    hold_m.write_text(json.dumps({"train": ["b.tar"]}), encoding="utf-8")
    lw_mod._validate_holdout_disjoint({"ref": str(ref_m), "engine4_v7": True})
    assert "holdout_null_ref omitted on v7 spec" in capsys.readouterr().err
    lw_mod._validate_holdout_disjoint({"ref": str(ref_m)})
    assert not capsys.readouterr().err

    spec = {"ref": str(ref_m), "holdout_null_ref": str(hold_m)}
    bb_ok, bb_bad = tmp_path / "ok.safetensors", tmp_path / "bad.safetensors"
    for bb_p, sha in ((bb_ok, "0" * 64), (bb_bad, cloud_mod.file_sha256(hold_m))):
        save_file({"w": torch.zeros(1)}, str(bb_p), metadata={"manifest_sha256": sha})
    lw_mod._validate_holdout_disjoint({**spec, "backbones": [str(bb_ok)]})
    with pytest.raises(ValueError, match="matches training manifest SHA"):
        lw_mod._validate_holdout_disjoint({**spec, "backbones": [str(bb_bad)]})
