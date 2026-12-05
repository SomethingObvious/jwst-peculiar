"""Run open-set de-confounded multi-axis anomaly triage and diverse queue selection.

This module scores objects within covariate-matched cohorts, removes conditional
drift, and detects cross-modal morphology and SED tension via closed-form
leave-one-out Ridge regression. It also calibrates tails with generalised Pareto
extreme-value theory and builds a diverse explore, exploit, and disagreement review
queue via greedy MAP determinantal point processes.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import genpareto

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]
    Ints = npt.NDArray[np.intp]

EPS = 1e-12
EPS_SCALE = 1e-6
MAD_SCALE = 1.4826
MIN_POOL = 2
MIN_CROSS_MODAL = 4
MIN_TAIL = 10
MAX_SURPRISE = 30.0
PCA_DIM = 16
LOO_FLOOR = 1e-6
MIN_QUANTILE_K = 20
MAX_QUANTILE_K = 512
QUANTILE_BLOCK = 2048
MIN_BLOCK = 16
MAX_BLOCK = 512
BLOCK_FLOATS = 2_000_000
DPP_QUALITY = 0.65
DPP_MIN_WEIGHT = 0.01
DPP_MAX_WEIGHT = 0.99
DPP_SCORE_Q = 0.9999
GPD_SHAPE_MIN = -0.20
GPD_SHAPE_MAX = 0.50
# A small isotropic ridge keeps the DPP kernel full-rank even when k > embedding dim.
DPP_REG = 1e-3
DEFAULT_COHORT = 200
DEFAULT_K = 15
DEFAULT_BINS = 8
DEFAULT_ALPHA = 10.0
DEFAULT_TAIL_FRAC = 0.05
DEFAULT_PARETO_LAYERS = 20
DEFAULT_QUEUE_TOTAL = 200
DEFAULT_RATIOS = (0.4, 0.4, 0.2)


def _as_2d(x: npt.NDArray[np.floating[Any]]) -> Floats:
    arr = np.asarray(x, dtype=float)
    return arr[:, None] if arr.ndim == 1 else arr


def _robust_standardize(x: Floats) -> Floats:
    med = np.median(x, axis=0)
    mad = MAD_SCALE * np.median(np.abs(x - med), axis=0)
    std = np.std(x, axis=0)
    scale = np.where(mad > EPS, mad, np.where(std > EPS, std, 1.0))
    return np.asarray((x - med) / scale, dtype=float)


def _robust_z(v: Floats) -> Floats:
    med = float(np.median(v))
    mad = MAD_SCALE * float(np.median(np.abs(v - med)))
    scale = mad if mad > EPS else float(np.std(v))
    return np.asarray((v - med) / (scale if scale > EPS else 1.0), dtype=float)


def _unit_rows(x: Floats) -> Floats:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    out = np.zeros_like(x, dtype=float)
    return np.asarray(np.divide(x, norms, out=out, where=norms > 0), dtype=float)


def _cohort_kth_dist(e_unit: Floats, nbrs: Ints, k_eff: int) -> Floats:
    m, m_cohort = nbrs.shape
    dim = max(e_unit.shape[1], 1)
    # A chunked gather avoids allocating an (N, cohort, D) tensor for large catalogues.
    block = max(MIN_BLOCK, min(MAX_BLOCK, BLOCK_FLOATS // max(m_cohort * dim, 1)))
    dists = np.empty(m, dtype=float)
    for start in range(0, m, block):
        end = min(start + block, m)
        sub = nbrs[start:end]
        sims = np.einsum("ij,ikj->ik", e_unit[start:end], e_unit[sub])
        sims[sub == np.arange(start, end)[:, None]] = -np.inf
        sims.partition(-k_eff, axis=1)
        dists[start:end] = np.clip(1.0 - sims[:, -k_eff], 0.0, 2.0)
    return dists


def covariate_knn_ood(
    emb: npt.NDArray[np.floating[Any]],
    covariates: npt.NDArray[np.floating[Any]],
    *,
    pool: npt.NDArray[np.bool_] | None = None,
    cohort: int = DEFAULT_COHORT,
    k: int = DEFAULT_K,
) -> Floats:
    """Return cosine k-NN distance within each object's covariate-matched cohort."""
    e_arr, c_arr = _as_2d(emb), _as_2d(covariates)
    out = np.full(len(e_arr), -np.inf, dtype=float)
    valid = np.isfinite(e_arr).all(axis=1) & np.isfinite(c_arr).all(axis=1)
    if pool is not None:
        valid &= np.asarray(pool, dtype=bool)
    idx = np.flatnonzero(valid)
    if len(idx) < MIN_POOL:
        return out
    c_std = _robust_standardize(c_arr[idx])
    m_cohort = min(max(cohort + 1, MIN_POOL), len(idx))
    _, raw_nbrs = cKDTree(c_std).query(c_std, k=m_cohort)
    nbrs = np.asarray(raw_nbrs, dtype=np.intp).reshape(len(idx), m_cohort)
    out[idx] = _cohort_kth_dist(
        _unit_rows(e_arr[idx]), nbrs, min(max(1, k), m_cohort - 1)
    )
    return out


def quantile_residualize(
    score: npt.NDArray[np.floating[Any]],
    covariates: npt.NDArray[np.floating[Any]],
    *,
    n_bins: int = DEFAULT_BINS,
) -> Floats:
    """Standardise `score` by local conditional median and upper-tail spread."""
    s = np.asarray(score, dtype=float)
    cov = _as_2d(covariates)
    out = np.where(np.isfinite(s), np.nan, s)
    idx = np.flatnonzero(np.isfinite(s) & np.isfinite(cov).all(axis=1))
    if len(idx) < MIN_POOL:
        if len(idx) == 1:
            out[idx] = 0.0
        return out
    s_fin = s[idx]
    target_k = int(np.ceil(len(idx) / max(n_bins, 1)))
    k_loc = min(len(idx), max(MIN_QUANTILE_K, min(MAX_QUANTILE_K, target_k)))
    q50, q95 = _local_quantiles(_robust_standardize(cov[idx]), s_fin, k_loc)
    g_spread = float(np.quantile(s_fin, 0.95) - np.quantile(s_fin, 0.5))
    eps = max(EPS, EPS_SCALE * max(g_spread, 0.0))
    out[idx] = (s_fin - q50) / (np.maximum(q95 - q50, 0.0) + eps)
    return out


def _local_quantiles(
    c_std: Floats, values: Floats, k_loc: int
) -> tuple[Floats, Floats]:
    m = len(values)
    tree = cKDTree(c_std)
    q50 = np.empty(m, dtype=float)
    q95 = np.empty(m, dtype=float)
    for start in range(0, m, QUANTILE_BLOCK):
        end = min(start + QUANTILE_BLOCK, m)
        _, raw_nbrs = tree.query(c_std[start:end], k=k_loc)
        nbrs = np.asarray(raw_nbrs, dtype=np.intp).reshape(end - start, k_loc)
        vals = values[nbrs]
        q50[start:end] = np.quantile(vals, 0.5, axis=1)
        q95[start:end] = np.quantile(vals, 0.95, axis=1)
    return q50, q95


def _top_pca(x: Floats, max_dim: int) -> Floats:
    xc = x - x.mean(axis=0, keepdims=True)
    d_out = min(max_dim, x.shape[1], max(1, len(x) - 2))
    if len(x) > x.shape[1]:
        eigvals, eigvecs = np.linalg.eigh(xc.T @ xc)
        order = np.argsort(eigvals)[::-1][:d_out]
        proj = xc @ eigvecs[:, order]
    else:
        u, s_vals, _ = np.linalg.svd(xc, full_matrices=False)
        proj = u[:, :d_out] * s_vals[:d_out]
    return _robust_standardize(proj)


def _loo_ridge_rms(x: Floats, y: Floats, alpha: float) -> Floats:
    # Centring decouples the unpenalised intercept, so its hat contribution is 1/N.
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    u, s_vals, _ = np.linalg.svd(xc, full_matrices=False)
    s2 = s_vals**2
    weights = s2 / (s2 + max(alpha, EPS))
    y_hat = u @ (weights[:, None] * (u.T @ yc))
    hat_diag = 1.0 / len(x) + (u**2) @ weights
    loo = (yc - y_hat) / np.maximum(1.0 - hat_diag, LOO_FLOOR)[:, None]
    return np.asarray(np.sqrt(np.mean(loo**2, axis=1)), dtype=float)


def cross_modal_tension(
    morph_emb: npt.NDArray[np.floating[Any]],
    sed_feats: npt.NDArray[np.floating[Any]],
    *,
    alpha: float = DEFAULT_ALPHA,
) -> Floats:
    """Return bidirectional closed-form LOO Ridge residual of morphology vs SED."""
    m_arr, s_arr = _as_2d(morph_emb), _as_2d(sed_feats)
    out = np.full(len(m_arr), -np.inf, dtype=float)
    valid = np.isfinite(m_arr).all(axis=1) & np.isfinite(s_arr).all(axis=1)
    idx = np.flatnonzero(valid)
    if len(idx) < MIN_CROSS_MODAL:
        return out
    m_pca = _top_pca(m_arr[idx], PCA_DIM)
    s_std = _robust_standardize(s_arr[idx])
    z_m2s = _robust_z(_loo_ridge_rms(m_pca, s_std, alpha))
    z_s2m = _robust_z(_loo_ridge_rms(s_std, m_pca, alpha))
    out[idx] = np.maximum(z_m2s, z_s2m)
    return out


def _empirical_sf(vals: Floats) -> Floats:
    order = np.sort(vals)
    left = np.searchsorted(order, vals, side="left")
    return np.asarray((len(vals) - left + 0.5) / (len(vals) + 1.0), dtype=float)


def _fit_gpd_unit(u: Floats) -> tuple[float, float] | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            shape, _, scale = genpareto.fit(u, floc=0.0)
            clamped = float(np.clip(shape, GPD_SHAPE_MIN, GPD_SHAPE_MAX))
            if clamped != shape:
                init_scale = max(float(np.mean(u)), -clamped * 1.05 + 1e-3)
                shape, _, scale = genpareto.fit(
                    u, fc=clamped, floc=0.0, scale=init_scale
                )
        except (ValueError, RuntimeError):
            return None
    bad_support = shape < 0.0 and -scale / shape <= 1.0
    if not (np.isfinite(shape) and np.isfinite(scale) and scale > 0.0) or bad_support:
        return None
    return float(shape), float(scale)


def _gpd_tail_log10p(exceed: Floats, base_p: float) -> Floats | None:
    if len(exceed) < MIN_TAIL or float(np.ptp(exceed)) <= EPS:
        return None
    max_ex = float(np.max(exceed))
    if not np.isfinite(max_ex) or max_ex <= EPS:
        return None
    u = exceed / max_ex
    fitted = _fit_gpd_unit(u)
    if fitted is None:
        return None
    shape, scale = fitted
    log_sf = np.asarray(genpareto.logsf(u, shape, loc=0.0, scale=scale), dtype=float)
    return np.asarray(np.log10(base_p) + log_sf / np.log(10.0), dtype=float)


def evt_surprise(
    scores: npt.NDArray[np.floating[Any]], *, tail_frac: float = DEFAULT_TAIL_FRAC
) -> Floats:
    """Return Peaks-Over-Threshold GPD surprise `-log10 p(x)` for one anomaly axis."""
    s = np.asarray(scores, dtype=float)
    out = np.full(len(s), -np.inf, dtype=float)
    fin = np.isfinite(s)
    if not fin.any():
        return out
    vals = s[fin]
    if float(np.ptp(vals)) <= EPS:
        out[fin] = 0.0
        return out
    surprise = -np.log10(_empirical_sf(vals))
    frac = float(np.clip(tail_frac, EPS, 1.0 - EPS))
    threshold = float(np.quantile(vals, 1.0 - frac))
    above = vals > threshold
    n_above = int(above.sum())
    base_p = (n_above + 0.5) / (len(vals) + 1.0)
    log10p = _gpd_tail_log10p(vals[above] - threshold, base_p) if n_above > 0 else None
    if log10p is not None:
        pot = np.where(np.isfinite(log10p), -log10p, MAX_SURPRISE)
        surprise[above] = np.clip(pot, 0.0, MAX_SURPRISE)
    out[fin] = np.clip(surprise, 0.0, MAX_SURPRISE)
    return out


def _pareto_front(mat: Floats, active: Ints) -> Ints:
    # Dominance strictly raises the coordinate sum, so sorting by sum descending
    # guarantees the first remaining point is non-dominated.
    order = active[np.argsort(-mat[active].sum(axis=1))]
    front: list[int] = []
    while len(order):
        head = int(order[0])
        front.append(head)
        rest = order[1:]
        if not len(rest):
            break
        vals = mat[rest]
        dominated = (vals <= mat[head]).all(axis=1) & (vals < mat[head]).any(axis=1)
        order = rest[~dominated]
    return np.asarray(front, dtype=np.intp)


def pareto_peel(
    axis_matrix: npt.NDArray[np.floating[Any]],
    *,
    max_layers: int = DEFAULT_PARETO_LAYERS,
) -> Ints:
    """Return non-dominated Pareto front layer index (0 = outermost) per row."""
    raw = _as_2d(axis_matrix)
    n = len(raw)
    layers = np.full(n, max_layers, dtype=np.intp)
    finite_mask = np.isfinite(raw)
    has_any = finite_mask.any(axis=1)
    if not has_any.any():
        return layers
    floor = float(np.min(raw[finite_mask])) - 1.0
    mat = np.where(finite_mask, raw, floor)
    active = np.flatnonzero(has_any)
    for layer in range(max_layers):
        if not len(active):
            break
        front = _pareto_front(mat, active)
        layers[front] = layer
        keep = np.ones(n, dtype=bool)
        keep[front] = False
        active = active[keep[active]]
    return layers


def combine_axes(
    axes: Mapping[str, npt.NDArray[np.floating[Any]]],
) -> tuple[Floats, list[str], Ints]:
    """EVT-calibrate each axis and return max-axis surprise, winning axis and front."""
    if not axes:
        msg = "combine_axes requires at least one anomaly axis."
        raise ValueError(msg)
    names = list(axes)
    mat = np.column_stack([evt_surprise(axes[name]) for name in names])
    n = len(mat)
    has_any = np.isfinite(mat).any(axis=1)
    safe = np.where(np.isfinite(mat), mat, -np.inf)
    best = np.argmax(safe, axis=1)
    max_surprise = np.where(has_any, safe[np.arange(n), best], -np.inf)
    top_axis = [
        names[int(col)] if ok else "" for col, ok in zip(best, has_any, strict=True)
    ]
    return max_surprise, top_axis, pareto_peel(mat)


def _dpp_select(
    q: Floats,
    phi: Floats,
    take: int,
    *,
    groups: Ints | None = None,
    group_cap: int = 0,
) -> list[int]:
    q64, phi64 = np.asarray(q, dtype=np.float64), np.asarray(phi, dtype=np.float64)
    cis = np.zeros((take, len(q64)), dtype=np.float64)
    di2 = q64**2
    counts: dict[int, int] = {}
    selected: list[int] = []
    for step in range(take):
        best = int(np.argmax(di2))
        if not np.isfinite(di2[best]) or float(di2[best]) <= EPS:
            break
        selected.append(best)
        sim = (1.0 - DPP_REG) * (phi64 @ phi64[best])
        sim[best] = 1.0
        proj = cis[:step, best] @ cis[:step] if step else 0.0
        chol_row = (q64[best] * q64 * sim - proj) / math.sqrt(float(di2[best]))
        cis[step] = chol_row
        di2 = np.maximum(0.0, di2 - chol_row**2)
        di2[best] = 0.0
        if groups is not None and group_cap > 0:
            gid = int(groups[best])
            counts[gid] = counts.get(gid, 0) + 1
            if counts[gid] >= group_cap:
                di2[groups == gid] = 0.0
    return selected


def _log1p_norm(sv: Floats) -> Floats:
    lo = float(np.quantile(sv, 0.01))
    sv_c = np.maximum(sv, lo)
    hi = float(np.max(sv_c))
    if hi <= lo:
        return np.zeros(len(sv), dtype=float)
    return np.asarray(
        np.clip(np.log1p(sv_c - lo) / max(math.log1p(hi - lo), EPS), 0.0, 1.0),
        dtype=float,
    )


def _adaptive_group_cap(groups: Ints, take: int) -> int:
    n_groups = len(np.unique(groups))
    if n_groups <= 1:
        return take
    return max(int(np.ceil(0.25 * take)), int(np.ceil(1.5 * take / n_groups)))


def greedy_dpp(
    scores: npt.NDArray[np.floating[Any]],
    emb: npt.NDArray[np.floating[Any]],
    *,
    k: int,
    quality_weight: float = DPP_QUALITY,
    group_ids: npt.NDArray[np.integer[Any]] | None = None,
) -> list[int]:
    """Select `k` high-scoring diverse indices via float64 greedy MAP DPP."""
    s = np.asarray(scores, dtype=float)
    e_arr = _as_2d(emb)
    idx = np.flatnonzero(np.isfinite(s) & np.isfinite(e_arr).all(axis=1))
    take = min(max(0, k), len(idx))
    if take == 0:
        return []
    norm = _log1p_norm(s[idx])
    theta = float(np.clip(quality_weight, DPP_MIN_WEIGHT, DPP_MAX_WEIGHT))
    beta = theta / (1.0 - theta)
    q = np.exp(np.minimum(0.5 * beta * norm, 50.0))
    g_sub = np.asarray(group_ids, dtype=np.intp)[idx] if group_ids is not None else None
    cap = _adaptive_group_cap(g_sub, take) if g_sub is not None else 0
    picked = _dpp_select(q, _unit_rows(e_arr[idx]), take, groups=g_sub, group_cap=cap)
    return [int(idx[i]) for i in picked]


def _lane_quotas(
    total: int, ratios: tuple[float, float, float]
) -> tuple[int, int, int]:
    r_exp, r_xpl, r_dis = (max(0.0, float(r)) for r in ratios)
    r_sum = r_exp + r_xpl + r_dis
    if total <= 0 or r_sum <= 0.0:
        return 0, 0, 0
    q_exp = min(round(total * r_exp / r_sum), total)
    q_xpl = min(round(total * r_xpl / r_sum), total - q_exp)
    q_dis = max(0, total - q_exp - q_xpl)
    if r_dis == 0.0 and q_dis > 0:
        q_exp += q_dis
        q_dis = 0
    return q_exp, q_xpl, q_dis


def _top_unseen(scores: Floats, taken: set[int], quota: int) -> list[int]:
    if quota <= 0:
        return []
    picks: list[int] = []
    for i in np.argsort(-scores):
        idx = int(i)
        if not np.isfinite(scores[idx]):
            continue
        if idx in taken:
            continue
        picks.append(idx)
        taken.add(idx)
        if len(picks) == quota:
            break
    return picks


def _interleave_lanes(
    lanes: list[tuple[str, list[int], Floats]],
) -> list[tuple[int, str, float]]:
    cursors = [0] * len(lanes)
    totals = [max(len(items), 1) for _, items, _ in lanes]
    rows: list[tuple[int, str, float]] = []
    while True:
        best_lane = -1
        best_progress = np.inf
        for lane_i, (_, items, _) in enumerate(lanes):
            pos = cursors[lane_i]
            if pos < len(items):
                progress = pos / totals[lane_i]
                if progress < best_progress:
                    best_progress = progress
                    best_lane = lane_i
        if best_lane < 0:
            break
        name, items, sc = lanes[best_lane]
        idx = items[cursors[best_lane]]
        cursors[best_lane] += 1
        rows.append((idx, name, float(sc[idx])))
    return rows


def _queue_frame(merged: list[tuple[int, str, float]]) -> pd.DataFrame:
    if not merged:
        return pd.DataFrame({
            "index": pd.Series(dtype=int),
            "lane": pd.Series(dtype=str),
            "score": pd.Series(dtype=float),
            "rank": pd.Series(dtype=int),
        })
    indices, lane_names, lane_scores = zip(*merged, strict=True)
    return pd.DataFrame({
        "index": list(indices),
        "lane": list(lane_names),
        "score": list(lane_scores),
        "rank": list(range(1, len(merged) + 1)),
    })


def split_budget_queue(  # noqa: PLR0913, PLR0917 three lane score arrays plus embedding and queue options
    explore_scores: npt.NDArray[np.floating[Any]],
    exploit_scores: npt.NDArray[np.floating[Any]],
    disagree_scores: npt.NDArray[np.floating[Any]],
    emb: npt.NDArray[np.floating[Any]],
    *,
    total: int = DEFAULT_QUEUE_TOTAL,
    ratios: tuple[float, float, float] = DEFAULT_RATIOS,
    quality_weight: float = DPP_QUALITY,
    group_ids: npt.NDArray[np.integer[Any]] | None = None,
) -> pd.DataFrame:
    """Build a deduplicated explore/exploit/disagree queue with fixed lane quotas.

    This selects `explore` first via pure greedy DPP so positive labels in `exploit`
    cannot alter or suppress exploration discoveries. The `ratios` argument sets the
    `(explore, exploit, disagree)` shares of `total`.

    Returns:
        DataFrame with columns `index`, `lane`, `score`, and `rank`.
    """
    exp_s = np.asarray(explore_scores, dtype=float)
    xpl_s = np.asarray(exploit_scores, dtype=float)
    dis_s = np.asarray(disagree_scores, dtype=float)
    q_exp, q_xpl, q_dis = _lane_quotas(total, ratios)
    explore_picks = greedy_dpp(
        exp_s, emb, k=q_exp, quality_weight=quality_weight, group_ids=group_ids
    )
    taken = set(explore_picks)
    merged = _interleave_lanes([
        ("exploit", _top_unseen(xpl_s, taken, q_xpl), xpl_s),
        ("explore", explore_picks, exp_s),
        ("disagree", _top_unseen(dis_s, taken, q_dis), dis_s),
    ])
    return _queue_frame(merged)
