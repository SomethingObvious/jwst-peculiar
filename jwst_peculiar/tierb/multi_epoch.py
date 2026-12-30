"""Provide multi-epoch proper-motion and dual-band transient vetting for Tier B."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.stats import ncx2

if TYPE_CHECKING:
    from numpy.typing import NDArray

    Floats = NDArray[np.float64]

MAD_TO_SIGMA = 1.4826
PAIR_DIM = 2
MIN_EPOCHS = 2
MIN_ANCHORS = 8
MIN_AFFINE_ANCHORS = 12
CLIP_SIGMA = 3.0
CLIP_AFFINE_SIGMA = 4.0
CLIP_PASSES = 3
MIN_TIME_VAR = 1e-12
MIN_SPAN_YR = 1e-4
DEFAULT_EPOCH_FLOOR_MAS = 5.0
MAX_COINCIDENCE_ARCSEC = 0.08
MAX_DIPOLE_RATIO = 0.15
MIN_SW_TRANSIENT_SNR = 5.0
MIN_LW_TRANSIENT_SNR = 4.0
MAX_STATIONARY_DRIFT_AS_HR = 0.05
SEAM_ANGLES = 12
SEAM_MAX_OUTLIERS = 2
SEAM_MIN_SIDE = 5
SEAM_MIN_SIDE_FLOOR = 3
SEAM_SIDE_DIVISOR = 4
SEAM_MAX_TRIM_RMS_MAS = 15.0
SEAM_MAX_TRIM_GRAD = 0.15
SEAM_MIN_GRAD_T = 3.0
SEAM_MAX_STEP_MAS = 25.0


@dataclass(frozen=True)
class SeamAssessment:
    """Hold trimmed affine scatter, studentized shear, and half-plane step metrics."""

    trim_rms_mas: float
    trim_grad_mas_per_arcsec: float
    trim_grad_t: float
    max_step_mas: float
    n_outliers: int
    n_anchors: int
    is_clean: bool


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
    intercept_leverage: float = 0.0


class _SeamLimits(NamedTuple):
    max_rms: float
    max_grad: float
    min_grad_t: float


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


def _affine_design(xy: Floats) -> Floats:
    return np.column_stack([np.ones(len(xy), dtype=np.float64), xy[:, 0], xy[:, 1]])


def _affine_ols(xk: Floats, yk: Floats) -> tuple[Floats, Floats, float]:
    beta, *_ = np.linalg.lstsq(xk, yk, rcond=None)
    res = yk - xk @ beta
    shear = max(
        float(math.hypot(float(beta[1, 0]), float(beta[2, 0]))),
        float(math.hypot(float(beta[1, 1]), float(beta[2, 1]))),
    )
    return beta, res, shear


def _fit_affine_plane(
    xy: Floats, offsets: Floats
) -> tuple[float, float, float, float, float, float]:
    """Fit a 6-parameter local affine plane evaluated at target origin (0, 0)."""
    design = _affine_design(xy)
    beta, res, shear = _affine_ols(design, offsets)
    dof_scale = math.sqrt(len(xy) / max(len(xy) - 3, 1))
    rms_e = dof_scale * MAD_TO_SIGMA * float(np.median(np.abs(res[:, 0])))
    rms_n = dof_scale * MAD_TO_SIGMA * float(np.median(np.abs(res[:, 1])))
    h00 = max(float(np.linalg.pinv(design.T @ design)[0, 0]), 1.0 / max(len(xy), 1))
    return float(beta[0, 0]), float(beta[0, 1]), rms_e, rms_n, shear, h00


def _clip_affine_mask(
    xy: Floats, offsets: Floats, *, mask: NDArray[np.bool_], min_keep: int
) -> NDArray[np.bool_]:
    """Iteratively clip high-residual anchors after detrending the affine plane."""
    keep = mask.copy()
    design = _affine_design(xy)
    for _ in range(CLIP_PASSES):
        if int(keep.sum()) <= min_keep:
            break
        beta, _, _ = _affine_ols(design[keep], offsets[keep])
        res = offsets - design @ beta
        se = max(MAD_TO_SIGMA * float(np.median(np.abs(res[keep, 0]))), 1e-6)
        sn = max(MAD_TO_SIGMA * float(np.median(np.abs(res[keep, 1]))), 1e-6)
        nxt = keep & (np.hypot(res[:, 0] / se, res[:, 1] / sn) <= CLIP_AFFINE_SIGMA)
        if int(nxt.sum()) < min_keep or np.array_equal(nxt, keep):
            break
        keep = nxt
    return keep


def _affine_grad_tstat(
    xk: Floats, res: Floats, beta: Floats, *, xtx_inv: Floats
) -> float:
    """Return max isotropic 2-dof Wald sqrt(F) statistic across affine shear slopes."""
    dof = max(len(xk) - xk.shape[1], 1)
    cov_inv = np.linalg.pinv(xtx_inv[1:, 1:])
    t_max = 0.0
    for col in range(2):
        s2 = max(float(np.sum(res[:, col] ** 2)) / dof, 1e-12)
        b_s = beta[1:, col]
        wald_f = max(float(b_s @ cov_inv @ b_s) / (2.0 * s2), 0.0)
        t_max = max(t_max, math.sqrt(wald_f))
    return t_max


def _affine_step_fit(
    xk: Floats, yk: Floats
) -> tuple[float, float, float, Floats, Floats]:
    beta, res, grad = _affine_ols(xk, yk)
    dof = max(len(xk) - xk.shape[1], 1)
    rms = math.hypot(
        math.sqrt(float(np.sum(res[:, 0] ** 2)) / dof),
        math.sqrt(float(np.sum(res[:, 1] ** 2)) / dof),
    )
    xtx_inv = np.linalg.pinv(xk.T @ xk)
    grad_t = _affine_grad_tstat(xk, res, beta, xtx_inv=xtx_inv)
    return rms, grad, grad_t, res, xtx_inv


def _trim_affine_outliers(
    offs: Floats,
    xy: Floats,
    *,
    limits: _SeamLimits,
) -> tuple[float, float, float, int, NDArray[np.bool_]]:
    """Drop up to SEAM_MAX_OUTLIERS isolated movers via leverage-safe PRESS."""
    design = _affine_design(xy)
    keep = np.ones(len(offs), dtype=np.bool_)
    n_drop, rms, grad, grad_t = 0, math.inf, math.inf, math.inf
    for _ in range(SEAM_MAX_OUTLIERS + 1):
        xk = design[keep]
        rms, grad, grad_t, res, xtx_inv = _affine_step_fit(xk, offs[keep])
        if (
            (
                rms <= limits.max_rms
                and not (grad > limits.max_grad and grad_t >= limits.min_grad_t)
            )
            or n_drop >= SEAM_MAX_OUTLIERS
            or int(keep.sum()) <= MIN_ANCHORS
        ):
            break
        hat = np.sum((xk @ xtx_inv) * xk, axis=1)
        # Internally studentized residual ||r_i||^2 / (1 - h_ii) avoids over-trimming
        # healthy edge anchors while retaining outlier sensitivity.
        press = np.sum(res**2, axis=1) / np.maximum(1.0 - hat, 1e-6)
        keep[np.flatnonzero(keep)[int(np.argmax(press))]] = False
        n_drop += 1
    return rms, grad, grad_t, n_drop, keep


def _max_halfplane_step(offs: Floats, xy: Floats, min_side: int) -> float:
    """Measure the largest oriented half-plane median step across SEAM_ANGLES."""
    n = len(offs)
    max_step = 0.0
    for idx in range(SEAM_ANGLES):
        theta = idx * math.pi / SEAM_ANGLES
        order = np.argsort(xy[:, 0] * math.cos(theta) + xy[:, 1] * math.sin(theta))
        for split in range(min_side, n - min_side + 1):
            a_i, b_i = order[:split], order[split:]
            step = math.hypot(
                float(np.median(offs[b_i, 0]) - np.median(offs[a_i, 0])),
                float(np.median(offs[b_i, 1]) - np.median(offs[a_i, 1])),
            )
            max_step = max(max_step, step)
    return max_step


def assess_local_seam(  # noqa: PLR0913 Explicit seam tolerance thresholds.
    offsets_mas: Floats,
    xy_arcsec: Floats,
    *,
    max_trim_rms_mas: float = SEAM_MAX_TRIM_RMS_MAS,
    max_trim_grad: float = SEAM_MAX_TRIM_GRAD,
    min_grad_t: float = SEAM_MIN_GRAD_T,
    max_step_mas: float = SEAM_MAX_STEP_MAS,
) -> SeamAssessment:
    """Distinguish 1-2 isolated moving anchors from a coherent local WCS mosaic seam."""
    offs = np.asarray(offsets_mas, dtype=np.float64)
    xy = np.asarray(xy_arcsec, dtype=np.float64)
    if offs.ndim != PAIR_DIM or offs.shape[1] != PAIR_DIM or xy.shape != offs.shape:
        msg = f"Expected matching (N, 2) arrays, got {offs.shape} and {xy.shape}."
        raise ValueError(msg)
    ok = np.isfinite(offs).all(axis=1) & np.isfinite(xy).all(axis=1)
    n = int(ok.sum())
    if n < MIN_ANCHORS:
        return SeamAssessment(
            math.inf, math.inf, math.inf, math.inf, 0, n, is_clean=False
        )
    rms, grad, grad_t, n_drop, keep = _trim_affine_outliers(
        offs[ok],
        xy[ok],
        limits=_SeamLimits(max_trim_rms_mas, max_trim_grad, min_grad_t),
    )
    step = _max_halfplane_step(
        offs[ok][keep],
        xy[ok][keep],
        min(
            SEAM_MIN_SIDE,
            max(SEAM_MIN_SIDE_FLOOR, int(keep.sum()) // SEAM_SIDE_DIVISOR),
        ),
    )
    shear_ok = (grad <= max_trim_grad) or (grad_t < min_grad_t)
    return SeamAssessment(
        rms,
        grad,
        grad_t,
        step,
        n_drop,
        n,
        is_clean=rms <= max_trim_rms_mas and shear_ok and step <= max_step_mas,
    )


def _try_affine_tie(
    arr: Floats,
    xy_arcsec: Floats,
    fin: NDArray[np.bool_],
    *,
    min_anchors: int,
) -> AnchorTie | None:
    xy = np.asarray(xy_arcsec, dtype=np.float64)
    if xy.shape != arr.shape:
        msg = f"xy_arcsec must match offsets_mas shape {arr.shape}, got {xy.shape}."
        raise ValueError(msg)
    aff_fin = fin & np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
    if int(aff_fin.sum()) < max(min_anchors, MIN_AFFINE_ANCHORS):
        return None
    min_keep = max(MIN_ANCHORS, min_anchors - SEAM_MAX_OUTLIERS)
    aff_mask = _clip_affine_mask(xy, arr, mask=aff_fin, min_keep=min_keep)
    se, sn, re, rn, shear, h00 = _fit_affine_plane(xy[aff_mask], arr[aff_mask])
    return AnchorTie(
        se,
        sn,
        re,
        rn,
        int(aff_mask.sum()),
        shear,
        used_affine=True,
        intercept_leverage=h00,
    )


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
    fin = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
    if int(fin.sum()) < min_anchors:
        msg = f"Need at least {min_anchors} finite anchors, got {int(fin.sum())}."
        raise ValueError(msg)
    if affine and xy_arcsec is not None:
        tied = _try_affine_tie(arr, xy_arcsec, fin, min_anchors=min_anchors)
        if tied is not None:
            return tied
    mask = _robust_mask(arr[:, 0], arr[:, 1], min_anchors=min_anchors)
    se = float(np.median(arr[mask, 0]))
    sn = float(np.median(arr[mask, 1]))
    re = MAD_TO_SIGMA * float(np.median(np.abs(arr[mask, 0] - se)))
    rn = MAD_TO_SIGMA * float(np.median(np.abs(arr[mask, 1] - sn)))
    n_used = int(mask.sum())
    return AnchorTie(
        se,
        sn,
        re,
        rn,
        n_used,
        0.0,
        used_affine=False,
        intercept_leverage=1.0 / max(n_used, 1),
    )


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
    if not (math.isfinite(floor_mas) and floor_mas >= 0.0):
        msg = f"floor_mas must be finite and non-negative, got {floor_mas!r}."
        raise ValueError(msg)
    clean = _validate_series(series)
    me, se, ce = _wls_slope(clean.epochs_yr, clean.d_east_mas, clean.sig_mas)
    mn, sn, cn = _wls_slope(clean.epochs_yr, clean.d_north_mas, clean.sig_mas)
    sig_fl = np.hypot(clean.sig_mas, float(floor_mas))
    snr_floor = _pair_snr(clean, sig_fl)
    lopo_snr, lopo_status = _lopo_snr(clean, sig_fl, snr_floor)
    return MotionResult(
        mu_e_mas_yr=me,
        mu_n_mas_yr=mn,
        sig_e_mas_yr=se,
        sig_n_mas_yr=sn,
        mu_tot_mas_yr=math.hypot(me, mn),
        snr_raw=math.hypot(me / max(se, 1e-9), mn / max(sn, 1e-9)),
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
    mu_f, dt_f = float(mu_mas_yr), float(dt_yr)
    rad, fwhm = float(aper_arcsec), float(psf_fwhm_arcsec)
    if not (
        math.isfinite(mu_f)
        and math.isfinite(dt_f)
        and math.isfinite(rad)
        and math.isfinite(fwhm)
        and rad > 0.0
        and fwhm > 0.0
    ):
        msg = (
            "mu_mas_yr, dt_yr, aper_arcsec, and psf_fwhm_arcsec must be "
            "finite with positive scales."
        )
        raise ValueError(msg)
    shift_as = abs(mu_f * dt_f) / 1000.0
    sigma = fwhm / 2.354820045
    # Exact 2D circular-aperture Gaussian enclosed-flux ratio (non-central chi2).
    r2 = (rad / sigma) ** 2
    ref = max(1.0 - math.exp(-0.5 * r2), 1e-9)
    shifted = float(ncx2.cdf(r2, df=2.0, nc=(shift_as / sigma) ** 2))
    frac = max(shifted / ref, 1e-6)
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
