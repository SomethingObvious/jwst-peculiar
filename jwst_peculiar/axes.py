"""Extract physical anomalies across SED, chromatic, LSB, graph, and epoch axes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np
import pandas as pd
from photutils.aperture import CircularAperture
from photutils.background import Background2D, MedianBackground
from scipy.ndimage import (
    convolve1d,
    find_objects,
    gaussian_filter,
    gaussian_filter1d,
    maximum_filter,
)
from scipy.ndimage import label as and_label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from jwst_peculiar.config import band_wavelength, is_medium_band, sort_bands

if TYPE_CHECKING:
    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]
    Bools = npt.NDArray[np.bool_]
    Ints = npt.NDArray[np.intp]
    GmmParams = tuple[Floats, Floats, Floats]

# The NIRCam dichroic splits short-wave (< 2.4 um) and long-wave (>= 2.4 um) channels.
SW_LW_SPLIT_UM = 2.4
MIN_SLOPE_BANDS = 2
MIN_VSHAPE_BANDS = 3

# These constants configure the Extreme-Deconvolution GMM.
XD_MIN_WEIGHT = 1e-6
XD_COV_REG = 1e-4
XD_TOL = 1e-5
XD_MIN_SAMPLES_PER_COMP = 5
XD_LLOYD_STEPS = 8

# These constants configure the chromatic structure axis.
CHROM_CORE_ARCSEC = 0.25
CHROM_MIN_CUT_ARCSEC = 0.35
CHROM_MAX_CUT_ARCSEC = 1.0
CHROM_ASTROM_FLOOR = 0.005
CHROM_SUBPEAK_SIG = 5.0
CHROM_CENTROID_MIN_SNR = 3.0
CHROM_INNER_R = 0.10
CHROM_OUTER_R = 0.25
# These arrays hold calibrated JWST EE(0.10") / EE(0.25") values anchored to
# NIRCAM_SHARPEST and WebbPSF curves.
_PSF_EE_LOG_LAM = np.log([
    0.704,
    0.901,
    1.154,
    1.501,
    2.000,
    2.786,
    3.563,
    4.421,
    5.635,
    7.639,
    9.954,
    12.810,
    15.064,
    17.984,
    20.795,
    25.365,
])
_PSF_EE_RATIOS = np.array(
    [
        0.895,
        0.890,
        0.880,
        0.865,
        0.790,
        0.700,
        0.650,
        0.610,
        0.480,
        0.370,
        0.285,
        0.225,
        0.195,
        0.175,
        0.168,
        0.162,
    ],
    dtype=float,
)

# These constants configure the low-surface-brightness pyramid.
LSB_SCALES = (2, 4, 8)
LSB_PIX_THRESH = 2.5
LSB_MIN_SUPERPIX = 4
LSB_TOTAL_SNR = 5.0
LSB_BRIGHT_SIG = 3.0
LSB_MIN_ARCSEC = 0.60
LSB_MAX_ARCSEC = 1.44
LSB_DIFFUSE_INNER = 0.35
LSB_RING_START = 3
LSB_RING_MIN_PIX = 8
PSF_FWHM_PER_UM = 0.033
PSF_FWHM_MIN_ARCSEC = 0.032
FWHM_TO_SIGMA = 2.354820045
MAD_TO_SIGMA = 1.4826

# These constants configure the spatial graph axis.
LENS_MIN_ARCSEC = 0.3
LENS_MAX_ARCSEC = 4.0
LENS_COL_SIGMA = 0.5
LENS_CONTRAST_CAP = 3.0
OVERDENSITY_MIN_ARCSEC = 5.0
OVERDENSITY_MAX_ARCSEC = 60.0
OVERDENSITY_COL_SIGMA = 0.4
CHAIN_MAX_ARCSEC = 10.0
CHAIN_MIN_NODES = 3
CHAIN_MAX_NODES = 50
CHAIN_DEGREE_TWO = 2
BRIDGE_MIN_ARCSEC = 1.0
BRIDGE_MAX_ARCSEC = 15.0
BRIDGE_MID_FRAC = 0.25
POLAR_COS_CUT = 0.9


def _band_flux_err(table: pd.DataFrame, band: str) -> tuple[Floats, Floats] | None:
    for ap in ("10", "25"):
        fc, ec = f"f_{band}_{ap}", f"e_{band}_{ap}"
        if fc in table.columns and ec in table.columns:
            return table[fc].to_numpy(float), table[ec].to_numpy(float)
    return None


def _sed_step_snr(flux: Floats, err: Floats) -> Floats:
    n, m = flux.shape
    if m < MIN_SLOPE_BANDS:
        return np.zeros(n, float)
    best = np.zeros(n, float)
    for j in range(m - 1):
        f0, f1 = flux[:, j], flux[:, j + 1]
        e0, e1 = err[:, j], err[:, j + 1]
        ok = np.isfinite(f0) & np.isfinite(f1) & (e0 > 0) & (e1 > 0)
        de = np.hypot(e0, e1)
        jump = np.where(ok, np.maximum(f1 - f0, 0.0) / np.maximum(de, 1e-12), 0.0)
        # Scale by fractional break depth so gentle bright slopes do not mimic
        # dropouts.
        frac = np.clip(
            (f1 - np.maximum(f0, 0.0)) / np.maximum(np.maximum(f1, e1), 1e-12),
            0.0,
            1.0,
        )
        best = np.maximum(best, np.where(ok, jump * frac, 0.0))
    return best


def _log_slope(log_w: Floats, log_f: Floats, valid: Bools) -> Floats:
    count = valid.sum(axis=1)
    ok = count >= MIN_SLOPE_BANDS
    w_mean = np.where(ok, (valid * log_w).sum(axis=1) / np.maximum(count, 1), 0.0)
    f_mean = np.where(ok, (valid * log_f).sum(axis=1) / np.maximum(count, 1), 0.0)
    dw = np.where(valid, log_w[None, :] - w_mean[:, None], 0.0)
    df = np.where(valid, log_f - f_mean[:, None], 0.0)
    den = (dw * dw).sum(axis=1)
    good = ok & (den > 0)
    return np.asarray(
        np.where(good, (dw * df).sum(axis=1) / np.maximum(den, 1e-12), np.nan), float
    )


def _vshape_split(waves: Floats) -> tuple[slice, slice]:
    m = len(waves)
    cut = int(np.searchsorted(waves, SW_LW_SPLIT_UM))
    if MIN_SLOPE_BANDS <= cut <= m - MIN_SLOPE_BANDS:
        return slice(0, cut), slice(cut, m)
    mid = m // 2
    return slice(0, mid + (m % 2)), slice(mid, m)


def _sed_vshape(
    flux: Floats, err: Floats, *, waves: Floats, names: tuple[str, ...]
) -> Floats:
    bb = [i for i, b in enumerate(names) if not is_medium_band(b)]
    use = bb if len(bb) >= MIN_VSHAPE_BANDS else list(range(len(names)))
    if len(use) < MIN_VSHAPE_BANDS:
        return np.zeros(len(flux), float)
    f_sub, e_sub = flux[:, use], err[:, use]
    valid = np.isfinite(f_sub) & np.isfinite(e_sub) & (e_sub > 0)
    # Flooring at 1-sigma noise keeps faint or negative bands finite as upper limits.
    log_f = np.where(valid, np.log(np.maximum(f_sub, np.maximum(e_sub, 1e-12))), 0.0)
    log_w = np.log(waves[use])
    s_lo, s_hi = _vshape_split(waves[use])
    diff = _log_slope(log_w[s_hi], log_f[:, s_hi], valid[:, s_hi]) - _log_slope(
        log_w[s_lo], log_f[:, s_lo], valid[:, s_lo]
    )
    return np.asarray(np.where(np.isfinite(diff), diff, 0.0), float)


def _bracket_excess(
    flux: Floats, err: Floats, *, idx: tuple[int, int, int], t: float
) -> Floats:
    i_lo, i_m, i_hi = idx
    interp = (1.0 - t) * flux[:, i_lo] + t * flux[:, i_hi]
    sigma = np.hypot(err[:, i_m], np.hypot((1.0 - t) * err[:, i_lo], t * err[:, i_hi]))
    ok = (
        np.isfinite(flux[:, i_m])
        & np.isfinite(interp)
        & np.isfinite(err[:, i_m])
        & (err[:, i_m] > 0)
        & np.isfinite(err[:, i_lo])
        & (err[:, i_lo] > 0)
        & np.isfinite(err[:, i_hi])
        & (err[:, i_hi] > 0)
    )
    return np.asarray(
        np.where(
            ok & (sigma > 0), (flux[:, i_m] - interp) / np.maximum(sigma, 1e-12), 0.0
        ),
        float,
    )


def _sed_mb_excess(
    flux: Floats, err: Floats, *, waves: Floats, names: tuple[str, ...]
) -> Floats:
    bb = [i for i, b in enumerate(names) if not is_medium_band(b)]
    mb = [i for i, b in enumerate(names) if is_medium_band(b)]
    if not mb or len(bb) < MIN_SLOPE_BANDS:
        return np.zeros(len(flux), float)
    log_w = np.log(waves)
    best = np.zeros(len(flux), float)
    for m_idx in mb:
        lo = [b for b in bb if waves[b] < waves[m_idx]]
        hi = [b for b in bb if waves[b] > waves[m_idx]]
        if not lo or not hi:
            continue
        i_lo, i_hi = lo[-1], hi[0]
        t = float((log_w[m_idx] - log_w[i_lo]) / (log_w[i_hi] - log_w[i_lo]))
        exc = _bracket_excess(flux, err, idx=(i_lo, m_idx, i_hi), t=t)
        best = np.maximum(best, exc)
    return best


def sed_invariants(table: pd.DataFrame, bands: tuple[str, ...]) -> pd.DataFrame:
    """Compute spectral break S/N, V-shape slope reversal, and medium-band excess."""
    present: list[tuple[str, Floats, Floats]] = []
    for b in sort_bands(bands):
        if band_wavelength(b) is None:
            continue
        got = _band_flux_err(table, b)
        if got is not None:
            present.append((b, got[0], got[1]))
    if not present:
        zeros = np.zeros(len(table), float)
        return pd.DataFrame(
            {"sed_step_snr": zeros, "sed_vshape": zeros, "sed_mb_excess": zeros},
            index=table.index,
        )
    names = tuple(p[0] for p in present)
    flux = np.column_stack([p[1] for p in present])
    err = np.column_stack([p[2] for p in present])
    waves = np.array([band_wavelength(b) or 0.0 for b in names], float)
    return pd.DataFrame(
        {
            "sed_step_snr": _sed_step_snr(flux, err),
            "sed_vshape": _sed_vshape(flux, err, waves=waves, names=names),
            "sed_mb_excess": _sed_mb_excess(flux, err, waves=waves, names=names),
        },
        index=table.index,
    )


# ---------------------------------------------------------------------------
# Extreme-Deconvolution GMM (Bovy, Hogg & Roweis 2011)
# ---------------------------------------------------------------------------


def _obs_groups(x: Floats, xe: Floats) -> list[tuple[Ints, Ints]]:
    # Grouping rows by their observed-dimension mask lets us batch Cholesky solves.
    obs = np.isfinite(x) & np.isfinite(xe) & (xe >= 0)
    buckets: dict[bytes, list[int]] = {}
    for i, row in enumerate(obs):
        if row.any():
            buckets.setdefault(row.tobytes(), []).append(i)
    return [
        (np.array(rows, dtype=np.intp), np.flatnonzero(obs[rows[0]]))
        for rows in buckets.values()
    ]


def _impute_median(x: Floats) -> Floats:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return np.asarray(np.where(np.isfinite(x), x, med[None, :]), float)


def _lloyd_clusters(filled: Floats, means: Floats) -> Ints:
    labels = np.zeros(len(filled), dtype=np.intp)
    for _ in range(XD_LLOYD_STEPS):
        dist2 = ((filled[:, None, :] - means[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(dist2, axis=1)
        for j in range(len(means)):
            in_j = labels == j
            if in_j.any():
                means[j] = filled[in_j].mean(axis=0)
    return labels


def _xd_init(x: Floats, k: int, seed: int) -> GmmParams:
    rng = np.random.default_rng(seed)
    filled = _impute_median(x)
    n, d = filled.shape
    means = filled[rng.choice(n, k, replace=False)].copy()
    # A few Lloyd steps place components in the bulk modes before XD-EM starts.
    labels = _lloyd_clusters(filled, means)
    base = np.diag(np.maximum(np.var(filled, axis=0), 1e-2)) + XD_COV_REG * np.eye(d)
    covs = np.empty((k, d, d), float)
    for j in range(k):
        sub = filled[labels == j]
        covs[j] = (
            _reg_cov(np.atleast_2d(np.cov(sub, rowvar=False))) if len(sub) > d else base
        )
    return np.full(k, 1.0 / k, float), means, covs


def _group_component_ll(
    xg: Floats, eg: Floats, *, mean_o: Floats, cov_oo: Floats
) -> tuple[Floats, Floats, Floats]:
    d_o = xg.shape[1]
    eye_o = np.eye(d_o)
    t_mat = cov_oo[None, :, :] + np.einsum("ni,ij->nij", eg**2, eye_o)
    chol = np.linalg.cholesky(t_mat + (XD_COV_REG * 0.1) * eye_o[None, :, :])
    y = np.linalg.solve(chol, (xg - mean_o[None, :])[..., None])[..., 0]
    log_det = 2.0 * np.sum(np.log(np.diagonal(chol, axis1=1, axis2=2)), axis=1)
    ll = -0.5 * (d_o * math.log(2.0 * math.pi) + log_det + np.sum(y * y, axis=1))
    return ll, y, chol


def _xd_group_ll(xg: Floats, eg: Floats, *, params: GmmParams, obs: Ints) -> Floats:
    weights, means, covs = params
    ll = np.empty((len(xg), len(weights)), float)
    log_w = np.log(np.maximum(weights, XD_MIN_WEIGHT))
    for j in range(len(weights)):
        comp_ll, _, _ = _group_component_ll(
            xg, eg, mean_o=means[j, obs], cov_oo=covs[j][np.ix_(obs, obs)]
        )
        ll[:, j] = log_w[j] + comp_ll
    return ll


def _posterior_moments(
    q: Floats,
    y: Floats,
    chol: Floats,
    *,
    cov_k: Floats,
    obs: Ints,
) -> tuple[Floats, Floats]:
    v_full_o = cov_k[:, obs]
    u = np.linalg.solve(np.swapaxes(chol, 1, 2), y[..., None])[..., 0]
    delta = u @ v_full_o.T
    v_b = np.broadcast_to(v_full_o.T, (len(q), len(obs), cov_k.shape[0]))
    z = np.linalg.solve(chol, v_b)
    b_post = cov_k[None, :, :] - np.einsum("nid,nie->nde", z, z)
    sum_bb = np.einsum("n,ni,nj->ij", q, delta, delta) + np.einsum(
        "n,nij->ij", q, b_post
    )
    return q @ delta, sum_bb


def _xd_accumulate(
    xg: Floats,
    eg: Floats,
    params: GmmParams,
    *,
    obs: Ints,
    acc: GmmParams,
) -> float:
    weights, means, covs = params
    log_w = np.log(np.maximum(weights, XD_MIN_WEIGHT))
    parts = [
        _group_component_ll(
            xg, eg, mean_o=means[j, obs], cov_oo=covs[j][np.ix_(obs, obs)]
        )
        for j in range(len(weights))
    ]
    ll = np.column_stack([log_w[j] + parts[j][0] for j in range(len(weights))])
    norm = logsumexp(ll, axis=1)
    resp = np.exp(ll - norm[:, None])
    for j in range(len(weights)):
        q = resp[:, j]
        qj = float(q.sum())
        if qj <= 0:
            continue
        sd, sbb = _posterior_moments(
            q, parts[j][1], parts[j][2], cov_k=covs[j], obs=obs
        )
        acc[0][j] += qj
        acc[1][j] += sd
        acc[2][j] += sbb
    return float(norm.sum())


def _reg_cov(mat: Floats) -> Floats:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    return np.asarray((vecs * np.maximum(vals, XD_COV_REG)) @ vecs.T, float)


def _xd_m_step(old_means: Floats, acc: GmmParams, n_obs: int) -> GmmParams:
    sum_q, sum_d, sum_bb = acc
    k, d = old_means.shape
    weights = np.maximum(sum_q / max(n_obs, 1), XD_MIN_WEIGHT)
    weights /= weights.sum()
    means = old_means.copy()
    covs = np.empty((k, d, d), float)
    for j in range(k):
        if sum_q[j] <= XD_MIN_WEIGHT:
            covs[j] = np.eye(d)
            continue
        shift = sum_d[j] / sum_q[j]
        means[j] = old_means[j] + shift
        covs[j] = _reg_cov(sum_bb[j] / sum_q[j] - np.outer(shift, shift))
    return weights, means, covs


def fit_xd_gmm(
    x: Floats,
    xe: Floats,
    *,
    n_components: int = 8,
    seed: int = 0,
    max_iter: int = 25,
) -> GmmParams:
    """Fit an Extreme-Deconvolution GMM while marginalising NaN dimensions."""
    x_arr, xe_arr = np.asarray(x, float), np.asarray(xe, float)
    groups = _obs_groups(x_arr, xe_arr)
    n_obs = sum(len(rows) for rows, _ in groups)
    d = x_arr.shape[1]
    if n_obs < MIN_SLOPE_BANDS:
        return np.ones(1, float), np.zeros((1, d), float), np.eye(d)[None, :, :]
    k = min(n_components, max(1, n_obs // XD_MIN_SAMPLES_PER_COMP))
    params = _xd_init(x_arr, k, seed)
    prev_ll = -np.inf
    for _ in range(max_iter):
        acc = (np.zeros(k, float), np.zeros((k, d), float), np.zeros((k, d, d), float))
        total_ll = sum(
            _xd_accumulate(
                x_arr[np.ix_(rows, obs)],
                xe_arr[np.ix_(rows, obs)],
                params,
                obs=obs,
                acc=acc,
            )
            for rows, obs in groups
        )
        params = _xd_m_step(params[1], acc, n_obs)
        if abs(total_ll - prev_ll) <= XD_TOL * n_obs:
            break
        prev_ll = total_ll
    return params


def score_xd_gmm(  # noqa: PLR0917 public (x, xe, weights, means, covs) signature
    x: Floats,
    xe: Floats,
    weights: Floats,
    means: Floats,
    covs: Floats,
) -> Floats:
    """Return per-object negative log-likelihood under an XD-GMM with NaN handling."""
    x_arr, xe_arr = np.asarray(x, float), np.asarray(xe, float)
    out = np.full(len(x_arr), np.nan, float)
    params = (
        np.asarray(weights, float),
        np.asarray(means, float),
        np.asarray(covs, float),
    )
    for rows, obs in _obs_groups(x_arr, xe_arr):
        ll = _xd_group_ll(
            x_arr[np.ix_(rows, obs)],
            xe_arr[np.ix_(rows, obs)],
            params=params,
            obs=obs,
        )
        out[rows] = -logsumexp(ll, axis=1)
    return out


# ---------------------------------------------------------------------------
# Chromatic structure axis
# ---------------------------------------------------------------------------


def _split_sw_lw(
    bands: dict[str, Any], band_names: tuple[str, ...]
) -> tuple[list[str], list[str]]:
    avail = [b for b in sort_bands(band_names) if b in bands]
    if not avail:
        return [], []
    sw = [b for b in avail if (band_wavelength(b) or math.inf) < SW_LW_SPLIT_UM]
    lw = [b for b in avail if (band_wavelength(b) or 0.0) >= SW_LW_SPLIT_UM]
    if not sw:
        sw = avail[: max(1, len(avail) // 2)]
    if not lw:
        lw = avail[len(avail) // 2 :]
    return sw, lw


def _cutout_patch_xy(
    band: Any,  # noqa: ANN401 Band duck-typed
    xy: tuple[float, float],
    r_arcsec: float,
) -> tuple[Floats, Floats, tuple[float, float], tuple[int, int]] | None:
    cx, cy = xy
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return None
    half = max(3, math.ceil(r_arcsec / band.scale))
    x0 = max(0, math.floor(cx) - half)
    x1 = min(band.data.shape[1], math.ceil(cx) + half + 1)
    y0 = max(0, math.floor(cy) - half)
    y1 = min(band.data.shape[0], math.ceil(cy) + half + 1)
    if x1 - x0 < MIN_VSHAPE_BANDS or y1 - y0 < MIN_VSHAPE_BANDS:
        return None
    patch = np.asarray(band.data[y0:y1, x0:x1], float)
    rms = np.asarray(band.rms[y0:y1, x0:x1], float)
    if not (np.isfinite(patch) & np.isfinite(rms) & (rms > 0)).any():
        return None
    return patch, rms, (cx - x0, cy - y0), (x0, y0)


def _weighted_centroid(
    patch: Floats, rms: Floats, local: tuple[float, float], *, r_px: float
) -> tuple[float, float, float] | None:
    gy, gx = np.mgrid[: patch.shape[0], : patch.shape[1]]
    inside = (gx - local[0]) ** 2 + (gy - local[1]) ** 2 <= r_px**2
    ok = inside & np.isfinite(patch) & np.isfinite(rms) & (rms > 0)
    if not ok.any():
        return None
    net_flux = float(patch[ok].sum())
    snr = net_flux / max(float(np.sqrt((rms[ok] ** 2).sum())), 1e-12)
    if net_flux <= 0.0 or snr < CHROM_CENTROID_MIN_SNR:
        return None
    w = np.where(ok, np.clip(patch, 0.0, None), 0.0)
    wsum = float(w.sum())
    if wsum <= 0.0:
        return None
    return float((w * gx).sum() / wsum), float((w * gy).sum() / wsum), snr


def _radial_median_model(patch: Floats, center: tuple[float, float]) -> Floats:
    lx, ly = center
    gy, gx = np.mgrid[: patch.shape[0], : patch.shape[1]]
    r_bin = np.rint(np.hypot(gx - lx, gy - ly)).astype(int)
    model = np.zeros_like(patch)
    for rb in range(int(r_bin.max()) + 1):
        ring = (r_bin == rb) & np.isfinite(patch)
        if ring.any():
            model[r_bin == rb] = float(np.median(patch[ring]))
    return model


def _azimuthal_residual(
    patch: Floats, rms: Floats, *, center: tuple[float, float], r_px: float
) -> tuple[int, float]:
    lx, ly = center
    gy, gx = np.mgrid[: patch.shape[0], : patch.shape[1]]
    inside = (gx - lx) ** 2 + (gy - ly) ** 2 <= r_px**2
    res = patch - _radial_median_model(patch, center)
    ok = inside & np.isfinite(res) & np.isfinite(rms) & (rms > 0)
    if not ok.any():
        return 0, 0.0
    snr = np.where(ok, res / np.maximum(rms, 1e-12), -np.inf)
    peaks = ok & (snr >= CHROM_SUBPEAK_SIG) & (snr == maximum_filter(snr, size=3))
    return int(peaks.sum()), max(0.0, float(np.max(snr)))


def _patch_concentration_from_cut(
    patch: Floats, local: tuple[float, float], scale: float
) -> float:
    lx, ly = local
    ok = np.isfinite(patch)
    r_in = CHROM_INNER_R / scale
    r_out = CHROM_OUTER_R / scale
    if r_in < MIN_SLOPE_BANDS:
        clean = np.where(ok, patch, 0.0)
        f10 = float(
            CircularAperture((lx, ly), r=r_in).do_photometry(
                clean, mask=~ok, method="exact"
            )[0][0]
        )
        f25 = float(
            CircularAperture((lx, ly), r=r_out).do_photometry(
                clean, mask=~ok, method="exact"
            )[0][0]
        )
        return f10 / f25 if f10 > 0.0 and f25 > 0.0 else math.nan
    gy, gx = np.mgrid[: patch.shape[0], : patch.shape[1]]
    r_arc = np.hypot(gx - lx, gy - ly) * scale
    f10 = float(patch[ok & (r_arc <= CHROM_INNER_R)].sum())
    f25 = float(patch[ok & (r_arc <= CHROM_OUTER_R)].sum())
    return f10 / f25 if f10 > 0.0 and f25 > 0.0 else math.nan


def _psf_ee_ratio(name: str) -> float:
    """Return the calibrated JWST PSF encircled-energy ratio EE(0.10") / EE(0.25")."""
    lam = band_wavelength(name)
    lam_um = 2.0 if lam is None else max(lam, 0.5)
    return float(np.interp(math.log(lam_um), _PSF_EE_LOG_LAM, _PSF_EE_RATIOS))


def _catalog_concentrations(
    table: pd.DataFrame, band_names: list[str]
) -> dict[str, Floats]:
    out: dict[str, Floats] = {}
    for name in band_names:
        c10, c25 = f"f_{name}_10", f"f_{name}_25"
        if c10 in table.columns and c25 in table.columns:
            f10 = table[c10].to_numpy(float)
            f25 = table[c25].to_numpy(float)
            ok = np.isfinite(f10) & np.isfinite(f25) & (f10 > 0.0) & (f25 > 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[name] = np.where(ok, f10 / f25, np.nan)
    return out


def _band_hit_xy(
    band: Any,  # noqa: ANN401 Band duck-typed
    xy: tuple[float, float],
    cat_c: float,
) -> tuple[float, float, float, float] | None:
    got = _cutout_patch_xy(band, xy, max(CHROM_CORE_ARCSEC, CHROM_OUTER_R + band.scale))
    if got is None:
        return None
    patch, rms, local, origin = got
    cent = _weighted_centroid(patch, rms, local, r_px=CHROM_CORE_ARCSEC / band.scale)
    if cent is None:
        return None
    err = math.hypot(band.scale * 1.5 / max(cent[2], 1.0), CHROM_ASTROM_FLOOR)
    conc = (
        cat_c
        if math.isfinite(cat_c)
        else _patch_concentration_from_cut(patch, local, band.scale)
    )
    return cent[0] + origin[0], cent[1] + origin[1], err, conc


def _pixel_hits_to_sky(
    bands: dict[str, Any],
    by_band: dict[str, list[int]],
    gx_arr: Floats,
    *,
    gy_arr: Floats,
) -> tuple[Floats, Floats]:
    ra_arr = np.full(len(gx_arr), np.nan)
    dec_arr = np.full(len(gx_arr), np.nan)
    for name, idx_list in by_band.items():
        idx = np.asarray(idx_list, dtype=np.intp)
        ra_c, dec_c = bands[name].wcs.pixel_to_world_values(gx_arr[idx], gy_arr[idx])
        ra_arr[idx] = np.asarray(ra_c, float)
        dec_arr[idx] = np.asarray(dec_c, float)
    return ra_arr, dec_arr


def _collect_side_hits(
    bands: dict[str, Any],
    names: list[str],
    *,
    pix_xy: dict[str, tuple[Floats, Floats]],
    cat_conc: dict[str, Floats],
    n_rows: int,
) -> tuple[list[str | None], Floats, Floats, Floats, Floats]:
    hit_band: list[str | None] = [None] * n_rows
    gx_arr, gy_arr = np.full(n_rows, np.nan), np.full(n_rows, np.nan)
    err_arr, conc_arr = np.full(n_rows, np.nan), np.full(n_rows, np.nan)
    by_band: dict[str, list[int]] = {}
    for row in range(n_rows):
        for name in names:
            cat_c = float(cat_conc[name][row]) if name in cat_conc else math.nan
            xy = (float(pix_xy[name][0][row]), float(pix_xy[name][1][row]))
            hit = _band_hit_xy(bands[name], xy, cat_c)
            if hit is not None:
                hit_band[row] = name
                gx_arr[row], gy_arr[row], err_arr[row], conc_arr[row] = hit
                by_band.setdefault(name, []).append(row)
                break
    ra_arr, dec_arr = _pixel_hits_to_sky(bands, by_band, gx_arr, gy_arr=gy_arr)
    return hit_band, ra_arr, dec_arr, err_arr, conc_arr


def _sky_shift(
    dec_all: Floats,
    sw_hits: tuple[list[str | None], Floats, Floats, Floats, Floats],
    lw_hits: tuple[list[str | None], Floats, Floats, Floats, Floats],
    *,
    both: Bools,
) -> Floats:
    cos_d = np.cos(np.radians(dec_all))
    dra = (sw_hits[1] - lw_hits[1] + 180.0) % 360.0 - 180.0
    sep = np.hypot(dra * cos_d, sw_hits[2] - lw_hits[2]) * 3600.0
    return np.asarray(
        np.where(both, sep / np.hypot(sw_hits[3], lw_hits[3]), 0.0), float
    )


def _compact_ratio(
    sw_hits: tuple[list[str | None], Floats, Floats, Floats, Floats],
    lw_hits: tuple[list[str | None], Floats, Floats, Floats, Floats],
    *,
    both: Bools,
) -> Floats:
    ee_sw = np.array([
        _psf_ee_ratio(b) if b is not None else np.nan for b in sw_hits[0]
    ])
    ee_lw = np.array([
        _psf_ee_ratio(b) if b is not None else np.nan for b in lw_hits[0]
    ])
    with np.errstate(divide="ignore", invalid="ignore"):
        c_sw_norm = sw_hits[4] / ee_sw
        c_lw_norm = lw_hits[4] / ee_lw
        ok = both & np.isfinite(c_sw_norm) & np.isfinite(c_lw_norm) & (c_sw_norm > 0.0)
        return np.asarray(np.where(ok, c_lw_norm / c_sw_norm, np.nan), float)


def _shift_and_ratio(
    dec_all: Floats,
    sw_hits: tuple[list[str | None], Floats, Floats, Floats, Floats],
    lw_hits: tuple[list[str | None], Floats, Floats, Floats, Floats],
) -> tuple[Floats, Floats]:
    both = np.array(
        [
            a is not None and b is not None
            for a, b in zip(sw_hits[0], lw_hits[0], strict=True)
        ],
        dtype=bool,
    )
    return _sky_shift(dec_all, sw_hits, lw_hits, both=both), _compact_ratio(
        sw_hits, lw_hits, both=both
    )


def _residual_metrics(
    bands: dict[str, Any],
    pix_xy: dict[str, tuple[Floats, Floats]],
    probes: list[str | None],
    *,
    r_cuts: Floats,
) -> tuple[npt.NDArray[np.intp], Floats]:
    subpeaks = np.zeros(len(probes), dtype=np.intp)
    resids = np.zeros(len(probes), dtype=float)
    for row, probe in enumerate(probes):
        if probe is None:
            continue
        xs, ys = pix_xy[probe]
        got = _cutout_patch_xy(
            bands[probe], (float(xs[row]), float(ys[row])), float(r_cuts[row])
        )
        if got is not None:
            subpeaks[row], resids[row] = _azimuthal_residual(
                got[0],
                got[1],
                center=got[2],
                r_px=float(r_cuts[row]) / bands[probe].scale,
            )
    return subpeaks, resids


def _band_pixels(
    bands: dict[str, Any], used: list[str], ra_all: Floats, *, dec_all: Floats
) -> dict[str, tuple[Floats, Floats]]:
    pix_xy: dict[str, tuple[Floats, Floats]] = {}
    for name in used:
        xs, ys = bands[name].pixels(ra_all, dec_all)
        pix_xy[name] = (np.asarray(xs, float), np.asarray(ys, float))
    return pix_xy


def _cut_radii(table: pd.DataFrame) -> Floats:
    a_all = (
        table["a_arcsec"].to_numpy(float)
        if "a_arcsec" in table.columns
        else np.full(len(table), 0.2)
    )
    return np.asarray(
        np.clip(
            2.5 * np.where(np.isfinite(a_all), a_all, 0.2),
            CHROM_MIN_CUT_ARCSEC,
            CHROM_MAX_CUT_ARCSEC,
        ),
        float,
    )


def _compute_chromatic_hits(
    table: pd.DataFrame,
    bands: dict[str, Any],
    band_names: tuple[str, ...],
) -> tuple[
    Floats,
    dict[str, tuple[Floats, Floats]],
    tuple[list[str | None], Floats, Floats, Floats, Floats],
    tuple[list[str | None], Floats, Floats, Floats, Floats],
]:
    sw, lw = _split_sw_lw(bands, band_names)
    used = list(dict.fromkeys([*sw, *lw]))
    dec_all = table.dec.to_numpy(float)
    pix_xy = _band_pixels(bands, used, table.ra.to_numpy(float), dec_all=dec_all)
    cat_conc = _catalog_concentrations(table, used)
    sw_hits = _collect_side_hits(
        bands, sw, pix_xy=pix_xy, cat_conc=cat_conc, n_rows=len(table)
    )
    lw_hits = _collect_side_hits(
        bands, list(reversed(lw)), pix_xy=pix_xy, cat_conc=cat_conc, n_rows=len(table)
    )
    return dec_all, pix_xy, sw_hits, lw_hits


def chromatic_structure(
    table: pd.DataFrame,
    bands: dict[str, Any],
    band_names: tuple[str, ...],
) -> pd.DataFrame:
    """Measure SW-LW centroid shift, compactness ratio, SW subpeaks and residual S/N."""
    if table.empty:
        return pd.DataFrame(
            {
                "chrom_shift": np.zeros(0, float),
                "chrom_compact_ratio": np.zeros(0, float),
                "sw_subpeaks": np.zeros(0, int),
                "resid_snr": np.zeros(0, float),
            },
            index=table.index,
        )
    dec_all, pix_xy, sw_hits, lw_hits = _compute_chromatic_hits(
        table, bands, band_names
    )
    shifts, ratios = _shift_and_ratio(dec_all, sw_hits, lw_hits)
    subpeaks, resids = _residual_metrics(
        bands,
        pix_xy,
        [a or b for a, b in zip(sw_hits[0], lw_hits[0], strict=True)],
        r_cuts=_cut_radii(table),
    )
    return pd.DataFrame(
        {
            "chrom_shift": shifts,
            "chrom_compact_ratio": ratios,
            "sw_subpeaks": subpeaks,
            "resid_snr": resids,
        },
        index=table.index,
    )


# ---------------------------------------------------------------------------
# Low-surface-brightness axis
# ---------------------------------------------------------------------------


def _lsb_background(
    band: Any,  # noqa: ANN401 Band duck-typed
    bright_mask: Bools | None,
    mesh: int,
) -> tuple[Floats, Floats, Bools]:
    raw = np.asarray(band.raw, float)
    # read_band leaves NaN in band.data wherever raw was 0 or NaN.
    off = ~np.isfinite(raw) | ~np.isfinite(band.data)
    rms = np.asarray(band.rms, float)
    ok = ~off & np.isfinite(rms) & (rms > 0)
    if not ok.any():
        nan = np.full(raw.shape, np.nan, float)
        return nan, nan, off
    if bright_mask is None:
        above = ok & ((raw - float(np.median(raw[ok]))) > LSB_BRIGHT_SIG * rms)
        bright = maximum_filter(above, size=5)
    else:
        bright = np.asarray(bright_mask, bool)
    bg_mask = off | bright
    if min(raw.shape) >= MIN_SLOPE_BANDS * mesh and (~bg_mask).sum() > mesh:
        bkg = Background2D(
            np.where(off, 0.0, raw),
            mesh,
            filter_size=3,
            bkg_estimator=MedianBackground(),
            mask=bg_mask,
        )
        bg = np.asarray(bkg.background, float)
    else:
        bg = np.full(
            raw.shape,
            float(np.median(raw[~bg_mask] if (~bg_mask).any() else raw[ok])),
            float,
        )
    return np.where(off, np.nan, raw - bg), np.where(ok, rms, np.nan), off


def _rebin_scale(
    w_sig: Floats, ivar: Floats, scale: int
) -> tuple[Floats, Floats, Floats]:
    ny, nx = w_sig.shape
    by, bx = ny // scale, nx // scale
    hy, hx = by * scale, bx * scale
    ws = w_sig[:hy, :hx].reshape(by, scale, bx, scale).sum(axis=(1, 3))
    iv = ivar[:hy, :hx].reshape(by, scale, bx, scale).sum(axis=(1, 3))
    snr = np.where(iv > 0, ws / np.sqrt(np.maximum(iv, 1e-30)), 0.0)
    return snr, ws, iv


def _blob_record(
    snr: Floats, ws: Floats, iv: Floats, *, coords: tuple[Ints, Ints], scale: int
) -> dict[str, float] | None:
    yy, xx = coords
    if len(xx) < LSB_MIN_SUPERPIX:
        return None
    tot_iv = float(iv[yy, xx].sum())
    tot_ws = float(ws[yy, xx].sum())
    tot_snr = tot_ws / math.sqrt(max(tot_iv, 1e-30))
    if tot_snr < LSB_TOTAL_SNR:
        return None
    w = np.clip(snr[yy, xx], 0.0, None)
    wsum = max(float(w.sum()), 1e-12)
    area = float(len(xx) * scale * scale)
    return {
        "x": (float((xx * w).sum() / wsum) + 0.5) * scale - 0.5,
        "y": (float((yy * w).sum() / wsum) + 0.5) * scale - 0.5,
        "scale": float(scale),
        "snr": tot_snr,
        "area_px": area,
        "flux": tot_ws / max(tot_iv, 1e-30) * area,
    }


def _scale_detections(
    w_sig: Floats, ivar: Floats, scale: int
) -> list[dict[str, float]]:
    if min(w_sig.shape) < scale * MIN_SLOPE_BANDS:
        return []
    snr, ws, iv = _rebin_scale(w_sig, ivar, scale)
    labels, _ = and_label(snr >= LSB_PIX_THRESH)
    out: list[dict[str, float]] = []
    for lab, sl in enumerate(find_objects(labels), start=1):
        if sl is None:
            continue
        ly, lx = np.nonzero(labels[sl] == lab)
        yy, xx = ly + int(sl[0].start), lx + int(sl[1].start)
        rec = _blob_record(snr, ws, iv, coords=(yy, xx), scale=scale)
        if rec is not None:
            out.append(rec)
    return out


def _dedup_detections(found: list[dict[str, float]]) -> list[dict[str, float]]:
    found.sort(key=lambda r: r["snr"], reverse=True)
    kept: list[dict[str, float]] = []
    for cand in found:
        r_cand = math.sqrt(cand["area_px"] / math.pi)
        if all(
            math.hypot(cand["x"] - k["x"], cand["y"] - k["y"])
            > max(r_cand, math.sqrt(k["area_px"] / math.pi))
            for k in kept
        ):
            kept.append(cand)
    return kept


def detect_lsb(
    band: Any,  # noqa: ANN401 Band duck-typed
    *,
    bright_mask: Bools | None = None,
    mesh: int = 256,
) -> pd.DataFrame:
    """Detect extended low-surface-brightness sources on a 2x/4x/8x S/N pyramid."""
    resid, rms, off = _lsb_background(band, bright_mask, mesh)
    masked = off if bright_mask is None else (off | np.asarray(bright_mask, bool))
    ok = ~masked & np.isfinite(resid) & np.isfinite(rms) & (rms > 0)
    ivar = np.where(ok, 1.0 / np.maximum(rms, 1e-12) ** 2, 0.0)
    w_sig = np.where(ok, resid * ivar, 0.0)
    found = [d for s in LSB_SCALES for d in _scale_detections(w_sig, ivar, s)]
    cols = ["ra", "dec", "x", "y", "scale", "snr", "area_px", "flux"]
    if not found:
        return pd.DataFrame({c: np.zeros(0, float) for c in cols})
    df = pd.DataFrame(_dedup_detections(found))
    ra, dec = band.wcs.pixel_to_world_values(df["x"].to_numpy(), df["y"].to_numpy())
    df.insert(0, "dec", np.asarray(dec, float))
    df.insert(0, "ra", np.asarray(ra, float))
    return df[cols]


def _ring_power(resid: Floats, rms: Floats, *, r: Floats, r_out: int) -> float:
    r_bin = np.rint(r).astype(int)
    best = 0.0
    trough = math.inf
    for rb in range(LSB_RING_START, r_out):
        ring = (r_bin == rb) & np.isfinite(resid) & np.isfinite(rms) & (rms > 0)
        n_pix = int(ring.sum())
        if n_pix < LSB_RING_MIN_PIX:
            continue
        vals = resid[ring]
        med = float(np.median(vals))
        mad = MAD_TO_SIGMA * float(np.median(np.abs(vals - med)))
        sig = float(np.median(rms[ring]))
        if rb > LSB_RING_START and med > trough:
            # The azimuthal median rejects unilateral tails. Uniformity rejects
            # single knots.
            coh = (med - trough) / max(sig / math.sqrt(n_pix), 1e-12)
            unif = 1.0 / (1.0 + mad / max(abs(med), sig, 1e-12))
            best = max(best, coh * unif)
        trough = min(trough, med)
    return best


def _annulus_metrics(
    sub: Floats, srms: Floats, *, dx: Floats, dy: Floats, r_out: int
) -> tuple[float, float, float]:
    r = np.hypot(dx, dy)
    ok = (r <= r_out) & np.isfinite(sub) & np.isfinite(srms) & (srms > 0)
    if not ok.any():
        return 0.0, 0.0, 0.0
    ann = ok & (r >= LSB_DIFFUSE_INNER * r_out)
    pos = np.where(ok, np.clip(sub, 0.0, None), 0.0)
    tot_pos = float(pos.sum())
    diffuse = float(pos[ann].sum()) / tot_pos if tot_pos > 0 and ann.any() else 0.0
    dipole = 0.0
    if ann.any():
        ivar = 1.0 / np.maximum(srms[ann], 1e-12) ** 2
        ang = np.arctan2(dy[ann], dx[ann])
        vec = complex(
            float((sub[ann] * ivar * np.cos(ang)).sum()),
            float((sub[ann] * ivar * np.sin(ang)).sum()),
        )
        dipole = abs(vec) / math.sqrt(max(float(ivar.sum()), 1e-30))
    return diffuse, dipole, _ring_power(sub, srms, r=r, r_out=r_out)


def _object_lsb(
    resid: Floats, rms: Floats, *, center: tuple[float, float], r_out: int
) -> tuple[float, float, float]:
    ny, nx = resid.shape
    cx, cy = center
    x0, x1 = max(0, math.floor(cx) - r_out), min(nx, math.ceil(cx) + r_out + 1)
    y0, y1 = max(0, math.floor(cy) - r_out), min(ny, math.ceil(cy) + r_out + 1)
    if x1 - x0 < LSB_RING_MIN_PIX or y1 - y0 < LSB_RING_MIN_PIX:
        return 0.0, 0.0, 0.0
    gy, gx = np.mgrid[y0:y1, x0:x1]
    return _annulus_metrics(
        resid[y0:y1, x0:x1], rms[y0:y1, x0:x1], dx=gx - cx, dy=gy - cy, r_out=r_out
    )


def lsb_features(
    band: Any,  # noqa: ANN401 Band duck-typed
    table: pd.DataFrame,
    *,
    bright_mask: Bools | None = None,
    mesh: int = 256,
) -> pd.DataFrame:
    """Measure diffuse fraction, unilateral dipole S/N and ring power per object."""
    resid, rms, _ = _lsb_background(band, bright_mask, mesh)
    if table.empty:
        zeros = np.zeros(0, float)
        return pd.DataFrame(
            {"lsb_diffuse_frac": zeros, "lsb_dipole": zeros, "lsb_ring_power": zeros},
            index=table.index,
        )
    xs, ys = band.pixels(table.ra.to_numpy(float), table.dec.to_numpy(float))
    a_col = (
        table["a_arcsec"].to_numpy(float)
        if "a_arcsec" in table.columns
        else np.full(len(table), 0.25)
    )
    min_r = max(LSB_RING_START + 2, round(LSB_MIN_ARCSEC / band.scale))
    max_r = max(min_r, round(LSB_MAX_ARCSEC / band.scale))
    radii = [
        max(
            min_r,
            min(
                max_r,
                round(4.0 * (a if np.isfinite(a) else 0.25) / band.scale),
            ),
        )
        for a in a_col
    ]
    rows = [
        _object_lsb(resid, rms, center=(float(x), float(y)), r_out=r_out)
        for x, y, r_out in zip(xs, ys, radii, strict=True)
    ]
    return pd.DataFrame(
        {
            "lsb_diffuse_frac": [r[0] for r in rows],
            "lsb_dipole": [r[1] for r in rows],
            "lsb_ring_power": [r[2] for r in rows],
        },
        index=table.index,
    )


# ---------------------------------------------------------------------------
# Spatial & SED graph anomaly axis
# ---------------------------------------------------------------------------


def _unit_sphere_arcsec(table: pd.DataFrame) -> Floats:
    ra = np.radians(table.ra.to_numpy(float))
    dec = np.radians(table.dec.to_numpy(float))
    unit = np.column_stack([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ])
    return np.asarray(unit * math.degrees(1.0) * 3600.0, float)


def _colour_matrix(
    table: pd.DataFrame, bands: tuple[str, ...]
) -> tuple[Floats, Floats]:
    mags: list[Floats] = []
    last_flux = np.ones(len(table), float)
    for b in sort_bands(bands):
        got = _band_flux_err(table, b)
        if got is None:
            continue
        f, e = got
        last_flux = np.where(np.isfinite(f), f, 0.0)
        ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
        e_safe = np.where(ok, e, 1.0)
        f_safe = np.where(ok, f, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where(
                ok,
                -1.0857 * (np.arcsinh(f_safe / (2.0 * e_safe)) + np.log(e_safe)),
                np.nan,
            )
        mags.append(m)
    if len(mags) < MIN_SLOPE_BANDS:
        return np.zeros((len(table), 0), float), last_flux
    mat = np.column_stack(mags)
    return mat[:, :-1] - mat[:, 1:], last_flux


def _colour_dist(a: Floats, b: Floats) -> float:
    if a.size == 0:
        return 0.0
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return math.inf
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))


def _tangent_angles(xy: Floats, host: int, nbrs: list[int]) -> tuple[Floats, Floats]:
    # Project neighbour chords into the local tangent plane around `host`.
    h = xy[host]
    h_unit = h / max(float(np.linalg.norm(h)), 1e-12)
    ref = (
        np.array([0.0, 0.0, 1.0])
        if abs(h_unit[2]) < POLAR_COS_CUT
        else np.array([1.0, 0.0, 0.0])
    )
    east = np.cross(ref, h_unit)
    east /= max(float(np.linalg.norm(east)), 1e-12)
    north = np.cross(h_unit, east)
    rel = xy[nbrs] - h[None, :]
    dx, dy = rel @ east, rel @ north
    return np.hypot(dx, dy), np.arctan2(dy, dx)


def _pair_weight(colours: Floats, host: int, pair: tuple[int, int]) -> float:
    if colours.shape[1] == 0:
        return 1.0
    ja, jb = pair
    c_pair = _colour_dist(colours[ja], colours[jb])
    sim = math.exp(-(c_pair**2) / (2.0 * LENS_COL_SIGMA**2))
    c_host = _colour_dist(0.5 * (colours[ja] + colours[jb]), colours[host])
    contrast = min(c_host, LENS_CONTRAST_CAP) if math.isfinite(c_host) else 0.0
    return sim * contrast


def _pair_lens_score(
    dist: Floats, phi: Floats, colours: Floats, *, host: int, nbrs: list[int]
) -> tuple[float, list[tuple[int, float]]]:
    total = 0.0
    hits: list[tuple[int, float]] = []
    for a in range(len(nbrs)):
        for b in range(a + 1, len(nbrs)):
            opp = max(0.0, -math.cos(float(phi[a] - phi[b])))
            if opp <= 0:
                continue
            r_max = max(float(dist[a]), float(dist[b]), 1e-6)
            r_match = math.exp(-(((float(dist[a] - dist[b])) / (0.35 * r_max)) ** 2))
            s = r_match * opp * _pair_weight(colours, host, (nbrs[a], nbrs[b]))
            if s > 0:
                total += s
                hits.extend(((nbrs[a], s), (nbrs[b], s)))
    return total, hits


def _pa_bonus(pa_col: Floats | None, nbrs: list[int], phi: Floats) -> float:
    if pa_col is None:
        return 0.0
    return sum(
        max(0.0, math.cos(2.0 * (float(pa_col[j]) - (float(phi[k]) + 0.5 * math.pi))))
        for k, j in enumerate(nbrs)
        if np.isfinite(pa_col[j])
    )


def _pa_column(table: pd.DataFrame) -> Floats | None:
    for col in ("pa", "theta"):
        if col in table.columns:
            return table[col].to_numpy(float)
    return None


def _ball_neighbors(xy: Floats, radius: float) -> list[list[int]]:
    raw: Any = cKDTree(xy).query_ball_point(xy, radius)
    return [[int(j) for j in hits] for hits in raw]


def _lens_scores(
    xy: Floats, colours: Floats, *, red_flux: Floats, table: pd.DataFrame
) -> Floats:
    n = len(xy)
    out = np.zeros(n, float)
    if n < CHAIN_MIN_NODES:
        return out
    pa_col = _pa_column(table)
    med_flux = float(np.nanmedian(red_flux))
    for i, near in enumerate(_ball_neighbors(xy, LENS_MAX_ARCSEC)):
        if red_flux[i] < med_flux or len(near) < CHAIN_MIN_NODES:
            continue
        nbrs = [
            j
            for j in near
            if j != i and float(np.linalg.norm(xy[j] - xy[i])) >= LENS_MIN_ARCSEC
        ]
        if len(nbrs) < MIN_SLOPE_BANDS:
            continue
        dist, phi = _tangent_angles(xy, i, nbrs)
        total, hits = _pair_lens_score(dist, phi, colours, host=i, nbrs=nbrs)
        if total > 0.0:
            out[i] = max(out[i], total + _pa_bonus(pa_col, nbrs, phi))
        for j, s in hits:
            out[j] = max(out[j], s)
    return out


def _overdensity_row(colours: Floats, row: int, nb: Ints) -> float:
    if colours.shape[1] == 0:
        return float(len(nb))
    diff = colours[nb] - colours[row]
    ok = np.isfinite(diff)
    cnt = ok.sum(axis=1)
    has_ok = cnt > 0
    if not has_ok.any():
        return 0.0
    cd2 = np.where(ok, diff * diff, 0.0).sum(axis=1)[has_ok] / cnt[has_ok]
    return float(np.exp(-cd2 / (2.0 * OVERDENSITY_COL_SIGMA**2)).sum())


def _sed_overdensity(xy: Floats, colours: Floats) -> Floats:
    n = len(xy)
    if n < MIN_SLOPE_BANDS:
        return np.zeros(n, float)
    rho = np.zeros(n, float)
    raw_near: Any = cKDTree(xy).query_ball_point(xy, OVERDENSITY_MAX_ARCSEC)
    for i, near in enumerate(raw_near):
        if len(near) <= 1:
            continue
        nb = np.asarray(near, dtype=np.intp)
        nb = nb[nb != i]
        if len(nb) == 0:
            continue
        dists = np.linalg.norm(xy[nb] - xy[i], axis=1)
        nb = nb[dists >= OVERDENSITY_MIN_ARCSEC]
        if len(nb) > 0:
            rho[i] = _overdensity_row(colours, i, nb)
    med = float(np.median(rho))
    mad = max(MAD_TO_SIGMA * float(np.median(np.abs(rho - med))), 1e-6)
    return np.asarray((rho - med) / mad, dtype=np.float64)


def _node_straightness(
    xy: Floats, colours: Floats, *, tri: tuple[int, int, int]
) -> float:
    v1, u, v2 = tri
    a, b = xy[u] - xy[v1], xy[v2] - xy[u]
    den = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
    straight = max(0.0, float(np.dot(a, b) / den))
    if colours.shape[1] == 0:
        return straight
    c1 = _colour_dist(colours[u], colours[v1])
    c2 = _colour_dist(colours[u], colours[v2])
    return straight * math.exp(-0.5 * (c1**2 + c2**2) / (2.0 * LENS_COL_SIGMA**2))


def _component_chain_score(
    nodes: Ints, xy: Floats, colours: Floats, *, adj: list[list[int]]
) -> float:
    deg2 = [int(u) for u in nodes if len(adj[int(u)]) == CHAIN_DEGREE_TWO]
    if not deg2:
        return 0.0
    unbranched = sum(len(adj[int(u)]) <= CHAIN_DEGREE_TWO for u in nodes) / len(nodes)
    vals = [
        _node_straightness(xy, colours, tri=(adj[u][0], u, adj[u][1])) for u in deg2
    ]
    return float(np.mean(vals)) * unbranched * math.log1p(len(nodes))


def _filter_colour_pairs(pairs: Ints, colours: Floats) -> Ints:
    if colours.shape[1] == 0 or len(pairs) == 0:
        return pairs
    diff = colours[pairs[:, 0]] - colours[pairs[:, 1]]
    ok = np.isfinite(diff)
    cnt = ok.sum(axis=1)
    sq_sum = np.where(ok, diff * diff, 0.0).sum(axis=1)
    cd2 = np.where(cnt > 0, sq_sum / np.maximum(cnt, 1), np.inf)
    return np.asarray(pairs[cd2 <= (2.0 * LENS_COL_SIGMA) ** 2], dtype=np.int64)


def _chain_scores(xy: Floats, colours: Floats) -> Floats:
    n = len(xy)
    out = np.zeros(n, float)
    if n < CHAIN_MIN_NODES:
        return out
    pairs = _filter_colour_pairs(
        cKDTree(xy).query_pairs(CHAIN_MAX_ARCSEC, output_type="ndarray"), colours
    )
    if len(pairs) == 0:
        return out
    dists = np.maximum(np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1), 1e-12)
    graph: Any = csr_matrix((dists, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    mst = minimum_spanning_tree(graph)
    coo = mst.tocoo()
    adj: list[list[int]] = [[] for _ in range(n)]
    for r, c in zip(coo.row, coo.col, strict=True):
        adj[int(r)].append(int(c))
        adj[int(c)].append(int(r))
    _, labels = connected_components(mst, directed=False)
    order = np.argsort(labels, kind="mergesort")
    splits = np.flatnonzero(np.diff(labels[order])) + 1
    for nodes in np.split(order, splits):
        if CHAIN_MIN_NODES <= len(nodes) <= CHAIN_MAX_NODES:
            out[nodes] = _component_chain_score(nodes, xy, colours, adj=adj)
    return out


def _score_pair_bridge(
    xy: Floats,
    red_flux: Floats,
    hits: list[int],
    *,
    pair: tuple[int, int],
    out: Floats,
) -> None:
    a, b = pair
    sep = float(np.linalg.norm(xy[a] - xy[b]))
    mid = 0.5 * (xy[a] + xy[b])
    r_mid = BRIDGE_MID_FRAC * sep
    pair_flux = max(float(red_flux[a] + red_flux[b]), 1.0)
    for k in hits:
        if k in {a, b}:
            continue
        align = max(0.0, 1.0 - float(np.linalg.norm(xy[k] - mid)) / max(r_mid, 1e-6))
        score = align * math.log1p(pair_flux / max(abs(float(red_flux[k])), 1.0))
        out[k] = max(out[k], score)


def _bridge_scores(xy: Floats, red_flux: Floats) -> Floats:
    out = np.zeros(len(xy), float)
    if len(xy) < CHAIN_MIN_NODES:
        return out
    bright = np.flatnonzero(red_flux >= float(np.nanpercentile(red_flux, 75)))
    if len(bright) < MIN_SLOPE_BANDS:
        return out
    all_tree = cKDTree(xy)
    for ia, ib in cKDTree(xy[bright]).query_pairs(BRIDGE_MAX_ARCSEC):
        a, b = int(bright[ia]), int(bright[ib])
        sep = float(np.linalg.norm(xy[a] - xy[b]))
        if sep < BRIDGE_MIN_ARCSEC:
            continue
        mid = 0.5 * (xy[a] + xy[b])
        raw: Any = all_tree.query_ball_point(mid, BRIDGE_MID_FRAC * sep)
        hits = [int(k) for k in raw]
        _score_pair_bridge(xy, red_flux, hits, pair=(a, b), out=out)
    return out


def graph_anomalies(table: pd.DataFrame, bands: tuple[str, ...]) -> pd.DataFrame:
    """Compute lens, SED overdensity, knot-chain and pair-bridge graph scores."""
    if table.empty:
        zeros = np.zeros(0, float)
        return pd.DataFrame(
            {
                "lens_graph_score": zeros,
                "sed_overdensity": zeros,
                "chain_score": zeros,
                "bridge_excess": zeros,
            },
            index=table.index,
        )
    xy = _unit_sphere_arcsec(table)
    colours, red_flux = _colour_matrix(table, bands)
    return pd.DataFrame(
        {
            "lens_graph_score": _lens_scores(
                xy, colours, red_flux=red_flux, table=table
            ),
            "sed_overdensity": _sed_overdensity(xy, colours),
            "chain_score": _chain_scores(xy, colours),
            "bridge_excess": _bridge_scores(xy, red_flux),
        },
        index=table.index,
    )


# ---------------------------------------------------------------------------
# Multi-epoch difference axis
# ---------------------------------------------------------------------------


def _gaussian_1d_kernel(sigma: float, order: int) -> Floats:
    rad = max(int(4.0 * sigma + 0.5), 1)
    delta = np.zeros(2 * rad + 1, dtype=float)
    delta[rad] = 1.0
    return np.asarray(
        gaussian_filter1d(delta, sigma, order=order, mode="constant"), float
    )


def _separable_var(ivar: Floats, ky: Floats, kx: Floats) -> Floats:
    tmp = convolve1d(ivar, kx * kx, axis=1, mode="constant")
    return np.asarray(convolve1d(tmp, ky * ky, axis=0, mode="constant"), float)


def _matched_snr(img: Floats, err: Floats, psf_sigma: float) -> Floats:
    ok = np.isfinite(img) & np.isfinite(err) & (err > 0)
    ivar = np.where(ok, 1.0 / np.maximum(err, 1e-12) ** 2, 0.0)
    num = gaussian_filter(np.where(ok, img, 0.0) * ivar, psf_sigma, mode="constant")
    k0 = _gaussian_1d_kernel(psf_sigma, 0)
    den_var = _separable_var(ivar, k0, k0)
    return np.asarray(
        np.where(den_var > 0, num / np.sqrt(np.maximum(den_var, 1e-30)), 0.0), float
    )


def _dipole_snr(diff: Floats, ivar: Floats, psf_sigma: float) -> Floats:
    weighted = diff * ivar
    k0 = _gaussian_1d_kernel(psf_sigma, 0)
    k1 = _gaussian_1d_kernel(psf_sigma, 1)
    var_x = _separable_var(ivar, k0, k1)
    var_y = _separable_var(ivar, k1, k0)
    gx = gaussian_filter(weighted, psf_sigma, order=(0, 1), mode="constant")
    gy = gaussian_filter(weighted, psf_sigma, order=(1, 0), mode="constant")
    sx = np.where(var_x > 0, gx / np.sqrt(np.maximum(var_x, 1e-30)), 0.0)
    sy = np.where(var_y > 0, gy / np.sqrt(np.maximum(var_y, 1e-30)), 0.0)
    return np.asarray(np.hypot(sx, sy), float)


def epoch_diff(  # noqa: PLR0917 public (img_a, err_a, img_b, err_b) signature
    img_a: Floats,
    err_a: Floats,
    img_b: Floats,
    err_b: Floats,
    *,
    psf_sigma: float = 1.5,
) -> dict[str, Floats]:
    """Return transient S/N, proper-motion dipole S/N and half-exposure consistency."""
    a, ea = np.asarray(img_a, float), np.asarray(err_a, float)
    b, eb = np.asarray(img_b, float), np.asarray(err_b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (ea > 0) & (eb > 0)
    diff = np.where(ok, b - a, 0.0)
    comb_err = np.where(ok, np.hypot(ea, eb), np.nan)
    ivar = np.where(ok, 1.0 / np.maximum(ea**2 + eb**2, 1e-24), 0.0)
    snr_a = _matched_snr(a, ea, psf_sigma)
    snr_b = _matched_snr(b, eb, psf_sigma)
    split = (2.0 * snr_a * snr_b) / (snr_a**2 + snr_b**2 + 1.0)
    return {
        "transient_snr": _matched_snr(diff, comb_err, psf_sigma),
        "dipole_snr": _dipole_snr(diff, ivar, psf_sigma),
        "split_consistency": np.asarray(split, float),
    }
