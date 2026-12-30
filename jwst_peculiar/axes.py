"""Extract physical anomalies across SED, XD-GMM, and spatial graph axes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from jwst_peculiar.config import (
    SW_LW_SPLIT_UM,
    band_wavelength,
    is_medium_band,
    is_miri,
    sort_bands,
)
from jwst_peculiar.rank import on_sphere

if TYPE_CHECKING:
    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]
    Bools = npt.NDArray[np.bool_]
    Ints = npt.NDArray[np.intp]
    GmmParams = tuple[Floats, Floats, Floats]

MIN_SLOPE_BANDS = 2
MIN_VSHAPE_BANDS = 3
MIN_OBJECTS = 2
VSHAPE_SNR_MIN = 3.0

# These constants configure the Extreme-Deconvolution GMM.
XD_MIN_WEIGHT = 1e-6
XD_COV_REG = 1e-4
XD_TOL = 1e-5
XD_MIN_SAMPLES_PER_COMP = 5
XD_LLOYD_STEPS = 8
MAD_TO_SIGMA = 1.4826

# These constants configure the spatial graph axis.
LENS_MIN_ARCSEC = 0.3
LENS_MAX_ARCSEC = 4.0
LENS_COL_SIGMA = 0.5
LENS_CONTRAST_CAP = 3.0
LENS_MAX_PAIRS = 2
OVERDENSITY_MIN_ARCSEC = 5.0
OVERDENSITY_MAX_ARCSEC = 60.0
OVERDENSITY_COL_SIGMA = 0.4
OVERDENSITY_BG_SAMPLE = 256
CHAIN_MIN_ARCSEC = 2.0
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
    # Exclude MIRI bands whose much wider PSF biases aperture slopes blueward.
    nircam = [i for i, b in enumerate(names) if not is_miri(b)]
    bb = [i for i in nircam if not is_medium_band(names[i])]
    use = bb if len(bb) >= MIN_VSHAPE_BANDS else nircam
    if len(use) < MIN_VSHAPE_BANDS:
        return np.full(len(flux), np.nan, float)
    f_sub, e_sub = flux[:, use], err[:, use]
    # Require >= 3-sigma detections so faint power laws do not invent flat blue slopes.
    valid = (
        np.isfinite(f_sub)
        & np.isfinite(e_sub)
        & (e_sub > 0)
        & (f_sub >= VSHAPE_SNR_MIN * e_sub)
    )
    log_f = np.where(valid, np.log(np.maximum(f_sub, 1e-12)), 0.0)
    log_w = np.log(waves[use])
    s_lo, s_hi = _vshape_split(waves[use])
    diff = _log_slope(log_w[s_hi], log_f[:, s_hi], valid[:, s_hi]) - _log_slope(
        log_w[s_lo], log_f[:, s_lo], valid[:, s_lo]
    )
    return np.asarray(diff, float)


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
    bb = [i for i, b in enumerate(names) if not is_medium_band(b) and not is_miri(b)]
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
            {
                "sed_step_snr": zeros,
                "sed_vshape": np.full(len(table), np.nan, float),
                "sed_mb_excess": zeros,
            },
            index=table.index,
        )
    names = tuple(p[0] for p in present)
    flux = np.column_stack([p[1] for p in present])
    # A 3% calibration floor stops bright smooth sources from drowning real anomalies.
    err = np.hypot(np.column_stack([p[2] for p in present]), 0.03 * np.abs(flux))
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
        cov_oo = covs[j][np.ix_(obs, obs)]
        _, y, _ = _group_component_ll(xg, eg, mean_o=means[j, obs], cov_oo=cov_oo)
        # Keep intrinsic component volume log|Sigma_k| and drop per-object noise S_i.
        sign, log_det_k = np.linalg.slogdet(cov_oo)
        vol = 0.5 * float(log_det_k) if sign > 0 else 0.0
        ll[:, j] = log_w[j] - vol - 0.5 * np.sum(y * y, axis=1)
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


def _prune_xd_params(params: GmmParams, n_obs: int) -> GmmParams:
    weights, means, covs = params
    tiny = weights * n_obs < min(10.0, n_obs / (2.0 * len(weights)))
    if bool(np.any(tiny)) and not bool(np.all(tiny)):
        keep = ~tiny
        return weights[keep] / float(weights[keep].sum()), means[keep], covs[keep]
    return params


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
    if n_obs < MIN_OBJECTS:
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
    return _prune_xd_params(params, n_obs)


def score_xd_gmm(  # noqa: PLR0917 public (x, xe, weights, means, covs) signature
    x: Floats,
    xe: Floats,
    weights: Floats,
    means: Floats,
    covs: Floats,
) -> Floats:
    """Return per-object rarity under an XD-GMM without per-object noise volume."""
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
# Spatial & SED graph anomaly axis
# ---------------------------------------------------------------------------


def _unit_sphere_arcsec(table: pd.DataFrame) -> Floats:
    return on_sphere(table.ra.to_numpy(float), table.dec.to_numpy(float))


def _colour_matrix(
    table: pd.DataFrame, bands: tuple[str, ...]
) -> tuple[Floats, Floats]:
    mags: list[Floats] = []
    ref_flux: Floats | None = None
    last_flux = np.full(len(table), np.nan, float)
    for b in sort_bands(bands):
        if band_wavelength(b) is None:
            continue
        got = _band_flux_err(table, b)
        if got is None:
            continue
        f, e = got
        last_flux = np.where(np.isfinite(f), f, np.nan)
        if not is_miri(b):
            ref_flux = last_flux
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
    chosen_flux = ref_flux if ref_flux is not None else last_flux
    if len(mags) < MIN_SLOPE_BANDS:
        return np.zeros((len(table), 0), float), chosen_flux
    mat = np.column_stack(mags)
    return mat[:, :-1] - mat[:, 1:], chosen_flux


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
    scored: list[tuple[float, int, int]] = []
    for a in range(len(nbrs)):
        for b in range(a + 1, len(nbrs)):
            opp = max(0.0, -math.cos(float(phi[a] - phi[b])))
            if opp <= 0:
                continue
            r_max = max(float(dist[a]), float(dist[b]), 1e-6)
            r_match = math.exp(-(((float(dist[a] - dist[b])) / (0.35 * r_max)) ** 2))
            s = r_match * opp * _pair_weight(colours, host, (nbrs[a], nbrs[b]))
            if s > 0:
                scored.append((s, nbrs[a], nbrs[b]))
    # Keep at most two vertex-disjoint pairs so crowded fields cannot beat a cross.
    scored.sort(key=lambda item: item[0], reverse=True)
    top: list[tuple[float, int, int]] = []
    used: set[int] = set()
    for s, ja, jb in scored:
        if ja in used or jb in used:
            continue
        top.append((s, ja, jb))
        used.update((ja, jb))
        if len(top) >= LENS_MAX_PAIRS:
            break
    total = sum(s for s, _, _ in top)
    hits = [entry for s, ja, jb in top for entry in ((ja, s), (jb, s))]
    return total, hits


def _ball_neighbors(xy: Floats, radius: float) -> list[list[int]]:
    raw: Any = cKDTree(xy).query_ball_point(xy, radius)
    return [[int(j) for j in hits] for hits in raw]


def _lens_scores(xy: Floats, colours: Floats, *, red_flux: Floats) -> Floats:
    n = len(xy)
    out = np.zeros(n, float)
    if n < CHAIN_MIN_NODES or not np.isfinite(red_flux).any():
        return out
    med_flux = float(np.nanmedian(red_flux))
    for i, near in enumerate(_ball_neighbors(xy, LENS_MAX_ARCSEC)):
        if not (red_flux[i] >= med_flux) or len(near) < CHAIN_MIN_NODES:
            continue
        nbrs = [
            j
            for j in near
            if j != i and float(np.linalg.norm(xy[j] - xy[i])) >= LENS_MIN_ARCSEC
        ]
        if len(nbrs) < MIN_OBJECTS:
            continue
        dist, phi = _tangent_angles(xy, i, nbrs)
        total, hits = _pair_lens_score(dist, phi, colours, host=i, nbrs=nbrs)
        if total > 0.0:
            out[i] = max(out[i], total)
        for j, s in hits:
            out[j] = max(out[j], s)
    return out


def _colour_sim_sum(colours: Floats, row: int, nb: Ints) -> float:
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


def _overdensity_excess(colours: Floats, row: int, nb: Ints, *, bg_idx: Ints) -> float:
    rho = _colour_sim_sum(colours, row, nb)
    bg = bg_idx[bg_idx != row]
    expected = (_colour_sim_sum(colours, row, bg) / max(len(bg), 1)) * len(nb)
    return (rho - expected) / math.sqrt(expected + 1.0)


def _sed_overdensity(xy: Floats, colours: Floats) -> Floats:
    n = len(xy)
    if n < MIN_OBJECTS:
        return np.zeros(n, float)
    bg_idx = (
        np.random.default_rng(0).choice(n, size=OVERDENSITY_BG_SAMPLE, replace=False)
        if n > OVERDENSITY_BG_SAMPLE
        else np.arange(n, dtype=np.intp)
    )
    excess = np.zeros(n, float)
    tree: Any = cKDTree(xy)
    for i in range(n):
        near: Any = tree.query_ball_point(xy[i], OVERDENSITY_MAX_ARCSEC)
        if len(near) <= 1:
            continue
        nb = np.asarray(near, dtype=np.intp)
        nb = nb[nb != i]
        nb = nb[np.linalg.norm(xy[nb] - xy[i], axis=1) >= OVERDENSITY_MIN_ARCSEC]
        if len(nb) > 0:
            excess[i] = (
                float(len(nb))
                if colours.shape[1] == 0
                else _overdensity_excess(colours, i, nb, bg_idx=bg_idx)
            )
    med = float(np.median(excess))
    # Sparse or edge tiles can leave over half the rows at zero (MAD = 0), so
    # floor the scale at 1.0 instead of 1e-6 so dense clusters do not skew MAD.
    scale = max(MAD_TO_SIGMA * float(np.median(np.abs(excess - med))), 1.0)
    return np.asarray((excess - med) / scale, dtype=np.float64)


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


def _chain_link_radius(tree: Any, xy: Floats) -> float:  # noqa: ANN401 scipy cKDTree generic
    if len(xy) < 6:  # noqa: PLR2004 5th nearest neighbour sets the local spacing scale.
        return CHAIN_MAX_ARCSEC
    r5 = float(np.median(tree.query(xy, k=6)[0][:, -1]))
    return min(CHAIN_MAX_ARCSEC, max(CHAIN_MIN_ARCSEC, 0.45 * r5))


def _chain_scores(xy: Floats, colours: Floats) -> Floats:
    n = len(xy)
    out = np.zeros(n, float)
    if n < CHAIN_MIN_NODES:
        return out
    tree = cKDTree(xy)
    pairs = _filter_colour_pairs(
        tree.query_pairs(_chain_link_radius(tree, xy), output_type="ndarray"), colours
    )
    if len(pairs) == 0:
        return out
    dists = np.maximum(np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1), 1e-12)
    graph = cast(
        "csr_array[np.float64]",
        csr_array((dists, (pairs[:, 0], pairs[:, 1])), shape=(n, n), dtype=np.float64),
    )
    mst = minimum_spanning_tree(graph)
    coo = mst.tocoo()
    adj: list[list[int]] = [[] for _ in range(n)]
    for r, c in zip(coo.row, coo.col, strict=True):
        adj[int(r)].append(int(c))
        adj[int(c)].append(int(r))
    _, labels = connected_components(mst, directed=False)
    order = np.argsort(labels, kind="mergesort")
    for nodes in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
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
        rf_k = float(red_flux[k])
        if not math.isfinite(rf_k):
            continue
        align = max(0.0, 1.0 - float(np.linalg.norm(xy[k] - mid)) / max(r_mid, 1e-6))
        score = align * math.log1p(pair_flux / max(abs(rf_k), 1.0))
        out[k] = max(out[k], score)


def _bridge_scores(xy: Floats, red_flux: Floats) -> Floats:
    out = np.zeros(len(xy), float)
    if len(xy) < CHAIN_MIN_NODES or not np.isfinite(red_flux).any():
        return out
    bright = np.flatnonzero(red_flux >= float(np.nanpercentile(red_flux, 75)))
    if len(bright) < MIN_OBJECTS:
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


def _merge_cross_field_clusters(
    xy: Floats, fields: npt.NDArray[Any], cross: Ints
) -> tuple[list[list[int]], Ints]:
    """Greedily merge cross-field duplicates without merging same-field sources."""
    n = len(xy)
    dists = np.linalg.norm(xy[cross[:, 0]] - xy[cross[:, 1]], axis=1)
    owner = list(range(n))
    members: list[list[int]] = [[i] for i in range(n)]
    field_sets: list[set[str]] = [{str(f)} for f in fields]
    for idx in np.argsort(dists, kind="mergesort").tolist():
        ca, cb = owner[int(cross[idx, 0])], owner[int(cross[idx, 1])]
        if ca == cb or not field_sets[ca].isdisjoint(field_sets[cb]):
            continue
        ma, mb = members[ca], members[cb]
        pair_d = np.linalg.norm(xy[ma][:, None, :] - xy[mb][None, :, :], axis=2)
        if float(np.max(pair_d)) > LENS_MIN_ARCSEC:
            continue
        members[ca].extend(mb)
        field_sets[ca].update(field_sets[cb])
        for m in mb:
            owner[m] = ca
        members[cb] = []
    active = [m for m in members if m]
    labels = np.empty(n, dtype=np.intp)
    for cid, grp in enumerate(active):
        labels[grp] = cid
    return active, labels


def _dedup_cross_field(
    table: pd.DataFrame, xy: Floats, *, colours: Floats, red_flux: Floats
) -> tuple[Ints, Ints] | None:
    """Collapse overlapping cross-field detections within 0.3 arcsec."""
    if "field" not in table.columns:
        return None
    fields = table["field"].astype(str).to_numpy()
    if np.all(fields == fields[0]):
        return None
    pairs = cKDTree(xy).query_pairs(LENS_MIN_ARCSEC, output_type="ndarray")
    cross = (
        pairs[fields[pairs[:, 0]] != fields[pairs[:, 1]]] if len(pairs) > 0 else pairs
    )
    if len(cross) == 0:
        return None
    active, labels = _merge_cross_field_clusters(xy, fields, cross)
    n_col = np.isfinite(colours).sum(axis=1) if colours.shape[1] else np.zeros(len(xy))

    def _rep_key(m: int) -> tuple[int, float, int]:
        rf = float(red_flux[m])
        return (int(n_col[m]), rf if math.isfinite(rf) else -math.inf, -m)

    reps = np.array([max(grp, key=_rep_key) for grp in active], dtype=np.intp)
    return reps, labels


def graph_anomalies(table: pd.DataFrame, bands: tuple[str, ...]) -> pd.DataFrame:
    """Compute lens, SED overdensity, knot-chain, and pair-bridge graph scores."""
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
    dedup = _dedup_cross_field(table, xy, colours=colours, red_flux=red_flux)
    if dedup is None:
        return pd.DataFrame(
            {
                "lens_graph_score": _lens_scores(xy, colours, red_flux=red_flux),
                "sed_overdensity": _sed_overdensity(xy, colours),
                "chain_score": _chain_scores(xy, colours),
                "bridge_excess": _bridge_scores(xy, red_flux),
            },
            index=table.index,
        )
    reps, labels = dedup
    xy_r, col_r, rf_r = xy[reps], colours[reps], red_flux[reps]
    return pd.DataFrame(
        {
            "lens_graph_score": _lens_scores(xy_r, col_r, red_flux=rf_r)[labels],
            "sed_overdensity": _sed_overdensity(xy_r, col_r)[labels],
            "chain_score": _chain_scores(xy_r, col_r)[labels],
            "bridge_excess": _bridge_scores(xy_r, rf_r)[labels],
        },
        index=table.index,
    )
