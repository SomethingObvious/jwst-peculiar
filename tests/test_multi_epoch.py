"""Unit tests for multi-epoch astrometry, dimming, transient vetting, and VRAM cap."""

from __future__ import annotations

import numpy as np
import pytest

from jwst_peculiar.tierb import deploy_laptop
from jwst_peculiar.tierb.multi_epoch import (
    MotionSeries,
    TransientCandidate,
    assess_local_seam,
    estimate_fixed_aperture_dimming_mag,
    fit_proper_motion,
    tie_local_anchors,
    vet_dual_band_transient,
)


def test_tie_local_anchors_removes_affine_shear_and_outliers() -> None:
    rng = np.random.default_rng(42)
    xy = rng.uniform(-50.0, 50.0, size=(40, 2))
    # True shift (+12, -18) mas plus +1.2 mas/arcsec East shear like a mosaic edge.
    de = 12.0 + 1.2 * xy[:, 0] - 0.3 * xy[:, 1] + rng.normal(0.0, 1.5, size=40)
    dn = -18.0 + 0.1 * xy[:, 0] + 0.4 * xy[:, 1] + rng.normal(0.0, 1.5, size=40)
    de[:3] += 250.0
    dn[:3] -= 200.0
    tie = tie_local_anchors(np.column_stack([de, dn]), xy, affine=True, min_anchors=8)
    assert tie.used_affine
    assert tie.n_used == 37
    assert abs(tie.shift_e_mas - 12.0) < 1.0
    assert abs(tie.shift_n_mas - (-18.0)) < 1.0
    assert tie.max_shear_mas_per_arcsec > 1.0


def test_tie_local_anchors_prevents_mad_collapse() -> None:
    offsets = np.array(
        [[0.0, 0.0]] * 6 + [[20.0, -15.0], [22.0, -12.0], [18.0, -17.0], [25.0, -10.0]],
        dtype=np.float64,
    )
    tie = tie_local_anchors(offsets, affine=False, min_anchors=8)
    assert tie.n_used >= 8


def test_fit_proper_motion_recovers_rate_floor_and_lopo() -> None:
    t = np.array([2023.29, 2023.29, 2025.30, 2026.40], dtype=np.float64)
    dt = t - t[0]
    series = MotionSeries(
        epochs_yr=t,
        d_east_mas=-21.8 * dt,
        d_north_mas=-45.7 * dt,
        sig_mas=np.array([2.5, 2.5, 2.0, 2.0], dtype=np.float64),
        programs=("P1727", "P1727", "P5893", "P5893"),
    )
    res = fit_proper_motion(series, floor_mas=5.0)
    assert abs(res.mu_e_mas_yr - (-21.8)) < 1e-6
    assert abs(res.mu_n_mas_yr - (-45.7)) < 1e-6
    assert abs(res.mu_tot_mas_yr - 50.634) < 0.01
    assert res.snr_raw > res.snr_floor > 20.0
    assert res.chi2 < 1e-9


def test_fit_proper_motion_flags_single_program_jump_via_lopo() -> None:
    series = MotionSeries(
        epochs_yr=np.array([2023.0, 2023.5, 2026.0], dtype=np.float64),
        d_east_mas=np.array([0.0, 0.0, 30.0], dtype=np.float64),
        d_north_mas=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        sig_mas=np.array([2.0, 2.0, 2.0], dtype=np.float64),
        programs=("P1837", "P1837", "P7814"),
    )
    res = fit_proper_motion(series, floor_mas=5.0)
    assert res.snr_raw > 10.0
    assert res.lopo_min_snr < 0.01


def test_fixed_aperture_dimming_scales_with_motion() -> None:
    zero = estimate_fixed_aperture_dimming_mag(0.0, 3.0)
    fast = estimate_fixed_aperture_dimming_mag(
        30.0, 3.0, aper_arcsec=0.10, psf_fwhm_arcsec=0.07
    )
    assert zero == pytest.approx(0.0, abs=1e-9)
    assert 0.3 < fast < 1.2


def test_vet_dual_band_transient_checks() -> None:
    ok = vet_dual_band_transient(
        TransientCandidate(
            sw_snr=140.0,
            lw_snr=24.0,
            sep_arcsec=0.03,
            dipole_ratio=0.0,
            sw_diff_sign=1,
            lw_diff_sign=1,
            dither_drift_as_hr=0.005,
        )
    )
    assert ok.passed
    assert ok.status == "REAL_TRANSIENT"

    mimic = vet_dual_band_transient(
        TransientCandidate(
            sw_snr=1.0,
            lw_snr=25.0,
            sep_arcsec=0.02,
            dipole_ratio=0.0,
            sw_diff_sign=0,
            lw_diff_sign=1,
        )
    )
    assert not mimic.passed
    assert mimic.status == "FILTER_MISMATCH_EMISSION_LINE"

    tno = vet_dual_band_transient(
        TransientCandidate(
            sw_snr=30.0,
            lw_snr=20.0,
            sep_arcsec=0.02,
            dipole_ratio=0.0,
            sw_diff_sign=1,
            lw_diff_sign=1,
            dither_drift_as_hr=0.35,
        )
    )
    assert not tno.passed
    assert tno.status == "MOVING_OBJECT"

    dip = vet_dual_band_transient(
        TransientCandidate(sw_snr=30.0, lw_snr=20.0, sep_arcsec=0.02, dipole_ratio=0.45)
    )
    assert not dip.passed
    assert "dipole_residual" in dip.reasons

    nan_cand = vet_dual_band_transient(
        TransientCandidate(
            sw_snr=float("nan"),
            lw_snr=float("nan"),
            sep_arcsec=float("nan"),
            dipole_ratio=float("nan"),
        )
    )
    assert not nan_cand.passed
    assert nan_cand.status == "INVALID_METRICS"

    rev_mimic = vet_dual_band_transient(
        TransientCandidate(
            sw_snr=20.0,
            lw_snr=1.0,
            sep_arcsec=0.02,
            dipole_ratio=0.0,
            sw_diff_sign=1,
            lw_diff_sign=0,
        )
    )
    assert not rev_mimic.passed
    assert rev_mimic.status == "FILTER_MISMATCH_EMISSION_LINE"


def test_multi_epoch_rejects_nonfinite_inputs_and_floors_lopo() -> None:
    rng = np.random.default_rng(7)
    xy = rng.uniform(-30.0, 30.0, size=(20, 2))
    offsets = np.column_stack([10.0 + 0.2 * xy[:, 0], -5.0 + 0.1 * xy[:, 1]])
    xy[0, 0] = float("nan")
    tie = tie_local_anchors(offsets, xy, affine=True, min_anchors=8)
    assert tie.used_affine
    assert tie.n_used == 19

    bad = MotionSeries(
        epochs_yr=np.array([2023.0, 2025.0]),
        d_east_mas=np.array([0.0, 40.0]),
        d_north_mas=np.array([0.0, 0.0]),
        sig_mas=np.array([0.0, 2.0]),
    )
    with pytest.raises(ValueError, match="strictly positive"):
        fit_proper_motion(bad)

    prog_series = MotionSeries(
        epochs_yr=np.array([2023.0, 2024.0, 2025.0, 2026.0]),
        d_east_mas=np.array([0.0, 10.0, 20.0, 30.0]),
        d_north_mas=np.zeros(4),
        sig_mas=np.full(4, 1.0),
        programs=("P1", "P1", "P2", "P2"),
    )
    res = fit_proper_motion(prog_series, floor_mas=5.0)
    assert res.lopo_min_snr <= res.snr_floor + 1e-9
    assert res.lopo_status == "tested"

    two_prog_pair = MotionSeries(
        epochs_yr=np.array([2023.0, 2025.0]),
        d_east_mas=np.array([0.0, 40.0]),
        d_north_mas=np.zeros(2),
        sig_mas=np.full(2, 1.0),
        programs=("P1", "P2"),
    )
    pair_res = fit_proper_motion(two_prog_pair, floor_mas=5.0)
    assert pair_res.lopo_status == "untestable"
    assert not np.isfinite(pair_res.lopo_min_snr)


def test_vram_fraction_lifts_six_gb_ceiling() -> None:
    assert deploy_laptop.WDDM_VRAM_FRACTION >= 0.85
    assert deploy_laptop.MAX_VRAM_FRACTION >= 0.90
    assert not hasattr(deploy_laptop, "HARD_VRAM_CAP_GB")
    deploy_laptop.configure_cuda_runtime()


def test_assess_local_seam_tolerates_isolated_movers_and_vetoes_seams() -> None:
    rng = np.random.default_rng(2026)
    xy = rng.uniform(-60.0, 60.0, size=(25, 2))
    base = rng.normal(0.0, 5.0, size=(25, 2))
    one_mover = base.copy()
    one_mover[0] += [120.0, -50.0]
    res_mover = assess_local_seam(one_mover, xy)
    assert res_mover.is_clean
    assert res_mover.n_outliers == 1
    seam = base.copy()
    seam[xy[:, 0] > 0.0, 0] += 45.0
    res_seam = assess_local_seam(seam, xy)
    assert not res_seam.is_clean
    assert res_seam.max_step_mas > 30.0
    sheared = np.column_stack([
        10.0 + 1.0 * xy[:, 0] + base[:, 0],
        -5.0 + 0.2 * xy[:, 1] + base[:, 1],
    ])
    sheared[0, 0] += 70.0
    tie = tie_local_anchors(sheared, xy, affine=True, min_anchors=12)
    assert tie.used_affine
    assert tie.n_used == 24
    assert abs(tie.shift_e_mas - 10.0) < 2.5
