"""Provide multi-epoch proper-motion and dual-band transient vetting for Tier B."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import erf

if TYPE_CHECKING:
    from numpy.typing import NDArray

    Floats = NDArray[np.float64]

MAD_TO_SIGMA = 1.4826
PAIR_DIM = 2
MIN_EPOCHS = 2
MIN_ANCHORS = 8
MIN_AFFINE_ANCHORS = 12
CLIP_SIGMA = 3.0
CLIP_PASSES = 3
MIN_TIME_VAR = 1e-12
MIN_SPAN_YR = 1e-4
DEFAULT_EPOCH_FLOOR_MAS = 5.0
MAX_COINCIDENCE_ARCSEC = 0.08
MAX_DIPOLE_RATIO = 0.15
MIN_SW_TRANSIENT_SNR = 5.0
MIN_LW_TRANSIENT_SNR = 4.0
MAX_STATIONARY_DRIFT_AS_HR = 0.05


@dataclass(frozen=True)
class AnchorTie:
    """Hold local astrometric registration shift and residual scatter."""

    shift_e_mas: float
    shift_n_mas: float
    rms_e_mas: float
    rms_n_mas: float
    n_used: int
    max_shear_mas_per_arcsec: float
    used_affine: bool


@dataclass(frozen=True)
class MotionSeries:
    """Hold epoch times, east/north offsets in mas, uncertainties, and programs."""

    epochs_yr: Floats
    d_east_mas: Floats
    d_north_mas: Floats
    sig_mas: Floats
    programs: tuple[str, ...] | None = None


@dataclass(frozen=True)
class MotionResult:
    """Hold weighted proper-motion fit, systematic-floor SNR, and LOPO check."""

    mu_e_mas_yr: float
    mu_n_mas_yr: float
    sig_e_mas_yr: float
    sig_n_mas_yr: float
    mu_tot_mas_yr: float
    snr_raw: float
    snr_floor: float
    lopo_min_snr: float
    chi2: float
    dof: int
    lopo_status: str = "tested"


@dataclass(frozen=True)
class TransientCandidate:
    """Hold dual-band difference-imaging metrics for a transient candidate."""

    sw_snr: float
    lw_snr: float
    sep_arcsec: float
    dipole_ratio: float
    sw_diff_sign: int | None = None
    lw_diff_sign: int | None = None
    dither_drift_as_hr: float | None = None


@dataclass(frozen=True)
class TransientVerdict:
    """Hold classification and veto flags for a dual-band difference candidate."""

    status: str
    passed: bool
    reasons: tuple[str, ...]


def _robust_mask(de: Floats, dn: Floats, min_anchors: int) -> NDArray[np.bool_]:
    """Clip outlier anchors iteratively without collapsing below min_anchors."""
    mask = np.isfinite(de) & np.isfinite(dn)
    for _ in range(CLIP_PASSES):
        if int(mask.sum()) <= min_anchors:
            break
        re = de - float(np.median(de[mask]))
        rn = dn - float(np.median(dn[mask]))
        se = max(MAD_TO_SIGMA * float(np.median(np.abs(re[mask]))), 1e-6)
        sn = max(MAD_TO_SIGMA * float(np.median(np.abs(rn[mask]))), 1e-6)
        keep = mask & (np.hypot(re / se, rn / sn) <= CLIP_SIGMA)
        if int(keep.sum()) < min_anchors:
            break
        mask = keep
    return mask


def _fit_affine_plane(
    xy: Floats, offsets: Floats
) -> tuple[float, float, float, float, float]:
    """Fit a 6-parameter local affine plane evaluated at target origin (0, 0)."""
    design = np.column_stack([
        np.ones(xy.shape[0], dtype=np.float64),
        xy[:, 0],
        xy[:, 1],
    ])
    ce, *_ = np.linalg.lstsq(design, offsets[:, 0], rcond=None)
    cn, *_ = np.linalg.lstsq(design, offsets[:, 1], rcond=None)
    re = offsets[:, 0] - design @ ce
    rn = offsets[:, 1] - design @ cn
    rms_e = MAD_TO_SIGMA * float(np.median(np.abs(re)))
    rms_n = MAD_TO_SIGMA * float(np.median(np.abs(rn)))
    shear = max(
        float(math.hypot(float(ce[1]), float(ce[2]))),
        float(math.hypot(float(cn[1]), float(cn[2]))),
    )
    return float(ce[0]), float(cn[0]), rms_e, rms_n, shear


def tie_local_anchors(
    offsets_mas: Floats,
    xy_arcsec: Floats | None = None,
    *,
    affine: bool = True,
    min_anchors: int = MIN_ANCHORS,
) -> AnchorTie:
    """Measure local frame-to-frame WCS shift with optional 6-parameter affine tie."""
    arr = np.asarray(offsets_mas, dtype=np.float64)
    if arr.ndim != PAIR_DIM or arr.shape[1] != PAIR_DIM:
        msg = f"offsets_mas must have shape (N, 2), got {arr.shape}."
        raise ValueError(msg)
    mask = _robust_mask(arr[:, 0], arr[:, 1], min_anchors=min_anchors)
    n_used = int(mask.sum())
    if n_used < min_anchors:
        msg = f"Need at least {min_anchors} finite anchors, got {n_used}."
        raise ValueError(msg)
    use_aff = (
        affine
        and xy_arcsec is not None
        and n_used >= max(min_anchors, MIN_AFFINE_ANCHORS)
    )
    if use_aff:
        xy = np.asarray(xy_arcsec, dtype=np.float64)
        if xy.shape != arr.shape:
            msg = f"xy_arcsec must match offsets_mas shape {arr.shape}, got {xy.shape}."
            raise ValueError(msg)
        aff_mask = mask & np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
        if int(aff_mask.sum()) >= max(min_anchors, MIN_AFFINE_ANCHORS):
            se, sn, re, rn, shear = _fit_affine_plane(xy[aff_mask], arr[aff_mask])
            return AnchorTie(
                se, sn, re, rn, int(aff_mask.sum()), shear, used_affine=True
            )
    se = float(np.median(arr[mask, 0]))
    sn = float(np.median(arr[mask, 1]))
    re = MAD_TO_SIGMA * float(np.median(np.abs(arr[mask, 0] - se)))
    rn = MAD_TO_SIGMA * float(np.median(np.abs(arr[mask, 1] - sn)))
    return AnchorTie(se, sn, re, rn, n_used, 0.0, used_affine=False)


def _wls_slope(t: Floats, y: Floats, sig: Floats) -> tuple[float, float, float]:
    """Fit y(t) = a + b*t with inverse-variance weights, returning (b, sig_b, chi2)."""
    w = 1.0 / np.maximum(sig, 1e-6) ** 2
    sw = float(w.sum())
    t0 = float((w * t).sum() / sw)
    dt = t - t0
    sxx = float((w * dt * dt).sum())
    if sxx <= MIN_TIME_VAR:
        msg = "Cannot fit proper motion with zero time baseline."
        raise ValueError(msg)
    y0 = float((w * y).sum() / sw)
    slope = float((w * dt * (y - y0)).sum() / sxx)
    res = y - (y0 + slope * dt)
    return slope, math.sqrt(1.0 / sxx), float((w * res * res).sum())


def _pair_snr(series: MotionSeries, sig: Floats) -> float:
    """Compute 2D weighted proper-motion SNR sqrt((mu_e/s_e)^2 + (mu_n/s_n)^2)."""
    me, se, _ = _wls_slope(series.epochs_yr, series.d_east_mas, sig)
    mn, sn, _ = _wls_slope(series.epochs_yr, series.d_north_mas, sig)
    return math.hypot(me / max(se, 1e-9), mn / max(sn, 1e-9))


def _lopo_snr(
    series: MotionSeries, sig_fl: Floats, snr_floor: float
) -> tuple[float, str]:
    """Compute minimum floored proper-motion SNR when dropping each programme."""
    if series.programs is None:
        return snr_floor, "untestable"
    if len(set(series.programs)) < MIN_EPOCHS:
        return math.nan, "untestable"
    prog_arr = np.asarray(series.programs)
    lopo = snr_floor
    tested = False
    for prog in sorted(set(series.programs)):
        keep = prog_arr != prog
        if (
            int(keep.sum()) >= MIN_EPOCHS
            and float(np.ptp(series.epochs_yr[keep])) > MIN_SPAN_YR
        ):
            sub = MotionSeries(
                series.epochs_yr[keep],
                series.d_east_mas[keep],
                series.d_north_mas[keep],
                sig_fl[keep],
            )
            lopo = min(lopo, _pair_snr(sub, sub.sig_mas))
            tested = True
    if not tested:
        return math.nan, "untestable"
    return lopo, "tested"


def _validate_series(series: MotionSeries) -> MotionSeries:
    """Validate and cast a MotionSeries to matching finite 1D float64 arrays."""
    t = np.asarray(series.epochs_yr, dtype=np.float64)
    de = np.asarray(series.d_east_mas, dtype=np.float64)
    dn = np.asarray(series.d_north_mas, dtype=np.float64)
    sig = np.asarray(series.sig_mas, dtype=np.float64)
    if not (t.ndim == 1 and t.shape == de.shape == dn.shape == sig.shape):
        msg = "epochs_yr, d_east_mas, d_north_mas, and sig_mas must share 1D shape."
        raise ValueError(msg)
    if t.size < MIN_EPOCHS:
        msg = f"Need at least {MIN_EPOCHS} epochs, got {t.size}."
        raise ValueError(msg)
    if not (
        np.all(np.isfinite(t))
        and np.all(np.isfinite(de))
        and np.all(np.isfinite(dn))
        and np.all(np.isfinite(sig))
        and np.all(sig > 0.0)
    ):
        msg = "MotionSeries arrays must be finite with strictly positive sig_mas."
        raise ValueError(msg)
    if series.programs is not None and len(series.programs) != t.size:
        msg = f"programs length {len(series.programs)} does not match {t.size} epochs."
        raise ValueError(msg)
    return MotionSeries(t, de, dn, sig, series.programs)


def fit_proper_motion(
    series: MotionSeries,
    *,
    floor_mas: float = DEFAULT_EPOCH_FLOOR_MAS,
) -> MotionResult:
    """Fit linear proper motion with raw, systematic-floor, and LOPO stability SNRs."""
    clean = _validate_series(series)
    me, se, ce = _wls_slope(clean.epochs_yr, clean.d_east_mas, clean.sig_mas)
    mn, sn, cn = _wls_slope(clean.epochs_yr, clean.d_north_mas, clean.sig_mas)
    snr_raw = math.hypot(me / max(se, 1e-9), mn / max(sn, 1e-9))
    sig_fl = np.hypot(clean.sig_mas, max(0.0, float(floor_mas)))
    snr_floor = _pair_snr(clean, sig_fl)
    lopo_snr, lopo_status = _lopo_snr(clean, sig_fl, snr_floor)
    return MotionResult(
        mu_e_mas_yr=me,
        mu_n_mas_yr=mn,
        sig_e_mas_yr=se,
        sig_n_mas_yr=sn,
        mu_tot_mas_yr=math.hypot(me, mn),
        snr_raw=snr_raw,
        snr_floor=snr_floor,
        lopo_min_snr=lopo_snr,
        chi2=ce + cn,
        dof=max(0, PAIR_DIM * int(clean.epochs_yr.size) - 4),
        lopo_status=lopo_status,
    )


def estimate_fixed_aperture_dimming_mag(
    mu_mas_yr: float,
    dt_yr: float,
    *,
    aper_arcsec: float = 0.20,
    psf_fwhm_arcsec: float = 0.14,
) -> float:
    """Estimate fixed-aperture flux loss in magnitudes for a moving point source."""
    shift_as = abs(float(mu_mas_yr) * float(dt_yr)) / 1000.0
    sigma = max(float(psf_fwhm_arcsec) / 2.354820045, 1e-4)
    rad = max(float(aper_arcsec), 1e-4)
    # Use the 1D separable Gaussian enclosed-flux ratio along the motion axis.
    ref = float(erf(rad / (math.sqrt(2.0) * sigma)))
    shifted = 0.5 * float(
        erf((rad + shift_as) / (math.sqrt(2.0) * sigma))
        + erf((rad - shift_as) / (math.sqrt(2.0) * sigma))
    )
    frac = max(shifted / max(ref, 1e-9), 1e-6)
    return float(-2.5 * math.log10(min(frac, 1.0)))


def _hard_transient_veto(cand: TransientCandidate) -> TransientVerdict | None:
    metrics = (cand.sw_snr, cand.lw_snr, cand.sep_arcsec, cand.dipole_ratio)
    if not all(math.isfinite(v) for v in metrics) or (
        cand.dither_drift_as_hr is not None
        and not math.isfinite(cand.dither_drift_as_hr)
    ):
        return TransientVerdict(
            status="INVALID_METRICS", passed=False, reasons=("non_finite_metric",)
        )
    sw_s, lw_s = cand.sw_diff_sign, cand.lw_diff_sign
    if sw_s is not None and lw_s is not None and sw_s != lw_s:
        return TransientVerdict(
            status="FILTER_MISMATCH_EMISSION_LINE",
            passed=False,
            reasons=("sw_lw_sign_mismatch",),
        )
    if (
        cand.dither_drift_as_hr is not None
        and abs(cand.dither_drift_as_hr) > MAX_STATIONARY_DRIFT_AS_HR
    ):
        return TransientVerdict(
            status="MOVING_OBJECT",
            passed=False,
            reasons=("excess_dither_drift",),
        )
    return None


def vet_dual_band_transient(cand: TransientCandidate) -> TransientVerdict:
    """Vet a dual-band difference candidate against dipoles, mimics, and drift."""
    if veto := _hard_transient_veto(cand):
        return veto
    reasons = [
        tag
        for flag, tag in (
            (cand.dipole_ratio > MAX_DIPOLE_RATIO, "dipole_residual"),
            (cand.sep_arcsec > MAX_COINCIDENCE_ARCSEC, "sw_lw_offset"),
            (
                cand.sw_snr < MIN_SW_TRANSIENT_SNR
                or cand.lw_snr < MIN_LW_TRANSIENT_SNR,
                "low_snr",
            ),
        )
        if flag
    ]
    if reasons:
        return TransientVerdict(status="REJECTED", passed=False, reasons=tuple(reasons))
    return TransientVerdict(status="REAL_TRANSIENT", passed=True, reasons=())
