"""Run open-set de-confounded multi-axis anomaly triage and diverse queue selection.

This module scores objects within covariate-matched cohorts and detects
cross-modal morphology and SED tension via closed-form leave-one-out Ridge
regression. It also calibrates tails with generalised Pareto extreme-value theory
and builds a diverse explore, exploit, and disagreement review queue via greedy
MAP determinantal point processes.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import genpareto

from jwst_peculiar.tierb.harmonize import chord_from_arcsec, sky_xyz

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]
    Ints = npt.NDArray[np.intp]

EPS = 1e-12
MAD_SCALE = 1.4826
MIN_POOL = 2
MIN_CROSS_MODAL = 4
MIN_TAIL = 10
MAX_SURPRISE = 30.0
PCA_DIM = 16
LOO_FLOOR = 1e-6
MIN_BLOCK = 16
MAX_BLOCK = 512
BLOCK_FLOATS = 2_000_000
# 0.95 gives q^2 enough dynamic range across the 5k shortlist so rare modes win
# over clones without letting low-scoring background filler displace top anomalies.
DPP_QUALITY = 0.95
DPP_MIN_WEIGHT = 0.01
DPP_MAX_WEIGHT = 0.99
GPD_SHAPE_MIN = 0.0
GPD_SHAPE_MAX = 0.50
# A small isotropic ridge keeps the DPP kernel full-rank even when k > embedding dim.
DPP_REG = 1e-3
DPP_POOL_MIN = 5000
DPP_POOL_MULT = 10
DPP_FINITE_CHUNK = 4096
DEFAULT_COHORT = 200
DEFAULT_K = 15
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
    z_m2s = _robust_standardize(_loo_ridge_rms(m_pca, s_std, alpha))
    z_s2m = _robust_standardize(_loo_ridge_rms(s_std, m_pca, alpha))
    out[idx] = np.maximum(z_m2s, z_s2m)
    return out


def _empirical_sf(vals: Floats, ref_vals: Floats) -> Floats:
    order = np.sort(ref_vals)
    left = np.searchsorted(order, vals, side="left")
    return np.asarray((len(ref_vals) - left + 0.5) / (len(ref_vals) + 1.0), dtype=float)


def _fit_gpd_unit(u: Floats) -> tuple[float, float] | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            shape, _, scale = genpareto.fit(u, floc=0.0)
            clamped = float(np.clip(shape, GPD_SHAPE_MIN, GPD_SHAPE_MAX))
            if clamped == 0.0 and shape <= 0.0:
                shape, scale = 0.0, float(np.mean(u))
            elif clamped != shape:
                init_scale = max(float(np.mean(u)), 1e-3)
                shape, _, scale = genpareto.fit(
                    u, fc=clamped, floc=0.0, scale=init_scale
                )
        except (ValueError, RuntimeError):
            return None
    if not (np.isfinite(shape) and np.isfinite(scale) and scale > 0.0):
        return None
    return float(shape), float(scale)


def _gpd_tail_log10p(
    fit_exceed: Floats, eval_exceed: Floats, base_p: float
) -> Floats | None:
    if len(fit_exceed) < MIN_TAIL or float(np.ptp(fit_exceed)) <= EPS:
        return None
    max_ex = float(np.max(fit_exceed))
    if not np.isfinite(max_ex) or max_ex <= EPS:
        return None
    fitted = _fit_gpd_unit(fit_exceed / max_ex)
    if fitted is None:
        return None
    shape, scale = fitted
    log_sf = np.asarray(
        genpareto.logsf(eval_exceed / max_ex, shape, loc=0.0, scale=scale),
        dtype=float,
    )
    return np.asarray(np.log10(base_p) + log_sf / np.log(10.0), dtype=float)


def _evt_fit_values(
    s: Floats,
    fin: npt.NDArray[np.bool_],
    fit_mask: npt.NDArray[np.bool_] | None,
) -> Floats:
    if fit_mask is None:
        return s[fin]
    f_mask = np.asarray(fit_mask, dtype=np.bool_)
    if len(f_mask) != len(s):
        msg = f"fit_mask length {len(f_mask)} does not match scores length {len(s)}."
        raise ValueError(msg)
    return s[fin & f_mask]


def evt_surprise(
    scores: npt.NDArray[np.floating[Any]],
    *,
    tail_frac: float = DEFAULT_TAIL_FRAC,
    fit_mask: npt.NDArray[np.bool_] | None = None,
) -> Floats:
    """Return Peaks-Over-Threshold GPD surprise `-log10 p(x)` for one anomaly axis."""
    s = np.asarray(scores, dtype=float)
    out = np.full(len(s), -np.inf, dtype=float)
    fin = np.isfinite(s)
    if not fin.any():
        return out
    vals = s[fin]
    fit_vals = _evt_fit_values(s, fin, fit_mask)
    if len(fit_vals) == 0 or float(np.ptp(fit_vals)) <= EPS:
        out[fin] = 0.0
        return out
    surprise = -np.log10(_empirical_sf(vals, fit_vals))
    threshold = float(
        np.quantile(fit_vals, 1.0 - float(np.clip(tail_frac, EPS, 1.0 - EPS)))
    )
    fit_above, eval_above = fit_vals > threshold, vals > threshold
    n_above = int(fit_above.sum())
    if n_above > 0 and bool(eval_above.any()):
        log10p = _gpd_tail_log10p(
            fit_vals[fit_above] - threshold,
            vals[eval_above] - threshold,
            (n_above + 0.5) / (len(fit_vals) + 1.0),
        )
        if log10p is not None:
            pot = np.where(np.isfinite(log10p), -log10p, MAX_SURPRISE)
            surprise[eval_above] = np.clip(pot, 0.0, MAX_SURPRISE)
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
    """Return max-axis surprise, winning axis, and Pareto front from surprise axes."""
    if not axes:
        msg = "combine_axes requires at least one anomaly axis."
        raise ValueError(msg)
    names = list(axes)
    mat = np.column_stack([np.asarray(axes[name], dtype=float) for name in names])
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
    # Anchor the scale at q995 + 6 and soft-compress extreme outliers above hi_ref
    # while keeping strictly monotone ordering at the top of the tail.
    hi_ref = min(float(np.max(sv_c)), float(np.quantile(sv_c, 0.995)) + 6.0)
    if hi_ref <= lo:
        return np.zeros(len(sv), dtype=float)
    span = max(hi_ref - lo, EPS)
    denom = max(math.log1p(span), EPS)
    excess = np.maximum(sv_c - hi_ref, 0.0)
    return np.asarray(
        np.where(
            sv_c <= hi_ref,
            np.log1p(sv_c - lo) / denom,
            1.0 + 0.1 * np.log1p(excess / span),
        ),
        dtype=float,
    )


def _adaptive_group_cap(groups: Ints, take: int) -> int:
    n_groups = len(np.unique(groups))
    if n_groups <= 1:
        return take
    return max(int(np.ceil(0.25 * take)), int(np.ceil(1.5 * take / n_groups)))


def _finite_emb_rows(emb: npt.NDArray[np.floating[Any]], rows: Ints) -> Ints:
    """Filter candidate row indices to those with all-finite embeddings in chunks."""
    if len(rows) == 0:
        return rows
    keep: list[Ints] = []
    for start in range(0, len(rows), DPP_FINITE_CHUNK):
        blk_idx = rows[start : start + DPP_FINITE_CHUNK]
        blk = emb[blk_idx]
        ok = np.isfinite(blk) if blk.ndim == 1 else np.isfinite(blk).all(axis=1)
        keep.append(blk_idx[ok])
    return np.concatenate(keep) if keep else np.empty(0, dtype=np.intp)


def _top_positions(scores: Floats, limit: int) -> Ints:
    if len(scores) <= limit:
        return np.arange(len(scores), dtype=np.intp)
    return np.sort(np.argpartition(scores, len(scores) - limit)[-limit:])


def _shortlist_positions(scores: Floats, groups: Ints | None, pool_limit: int) -> Ints:
    """Return sorted relative indices of up to ~pool_limit high-scoring candidates."""
    n = len(scores)
    if n <= pool_limit:
        return np.arange(n, dtype=np.intp)
    if groups is None:
        return _top_positions(scores, pool_limit)
    uniq = np.unique(groups)
    n_groups = len(uniq)
    if n_groups <= 1 or n_groups > pool_limit:
        return _top_positions(scores, pool_limit)
    per_group = max(1, math.ceil(pool_limit / n_groups))
    parts: list[Ints] = []
    for gid in uniq:
        pos = np.flatnonzero(groups == gid)
        parts.append(pos[_top_positions(scores[pos], per_group)])
    picked = np.sort(np.concatenate(parts))
    if len(picked) < pool_limit:
        used = np.zeros(n, dtype=np.bool_)
        used[picked] = True
        rem = np.flatnonzero(~used)
        extra = rem[_top_positions(scores[rem], pool_limit - len(picked))]
        picked = np.sort(np.concatenate([picked, extra]))
    return picked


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
    if len(emb) != len(s) or (group_ids is not None and len(group_ids) != len(s)):
        msg = "scores, emb, and group_ids must have the same length."
        raise ValueError(msg)
    take = min(max(0, k), len(s))
    if take == 0:
        return []
    # Compute quality weights and adaptive group caps on all finite rows, then
    # shortlist per group before allocating float64 embeddings for large surveys.
    idx = _finite_emb_rows(emb, np.flatnonzero(np.isfinite(s)))
    take = min(take, len(idx))
    if take == 0:
        return []
    theta = float(np.clip(quality_weight, DPP_MIN_WEIGHT, DPP_MAX_WEIGHT))
    log_q = 0.5 * (theta / (1.0 - theta)) * _log1p_norm(s[idx])
    q = np.exp(np.minimum(log_q, 300.0))
    g_sub = np.asarray(group_ids, dtype=np.intp)[idx] if group_ids is not None else None
    cap = _adaptive_group_cap(g_sub, take) if g_sub is not None else 0
    pool_limit = max(DPP_POOL_MIN, DPP_POOL_MULT * take)
    if len(idx) > pool_limit:
        sel = _shortlist_positions(s[idx], g_sub, pool_limit)
        idx, q = idx[sel], q[sel]
        if g_sub is not None:
            g_sub = g_sub[sel]
    picked = _dpp_select(
        q, _unit_rows(_as_2d(emb[idx])), take, groups=g_sub, group_cap=cap
    )
    if len(picked) < take and g_sub is not None:
        picked = _backfill_dpp(picked, s[idx], take)
    return [int(idx[i]) for i in picked]


def _backfill_dpp(picked: list[int], scores: Floats, take: int) -> list[int]:
    # Deliberately relax the group cap on backfill so explore keeps its full
    # quota when minority groups run out instead of spilling slots to exploit.
    used = set(picked)
    rem = [i for i in np.argsort(-scores, kind="stable").tolist() if i not in used]
    return [*picked, *rem[: take - len(picked)]]


def _lane_quotas(
    total: int, ratios: tuple[float, float, float]
) -> tuple[int, int, int]:
    r_exp, r_xpl, r_dis = (max(0.0, float(r)) for r in ratios)
    r_sum = r_exp + r_xpl + r_dis
    if total <= 0 or r_sum <= 0.0:
        return 0, 0, 0
    q_dis = min(round(total * r_dis / r_sum), total)
    q_exp = min(round(total * r_exp / r_sum), total - q_dis)
    rem = max(0, total - q_exp - q_dis)
    if r_xpl > 0.0:
        q_xpl = rem
    elif r_exp > 0.0:
        q_exp += rem
        q_xpl = 0
    else:
        q_dis += rem
        q_xpl = 0
    return q_exp, q_xpl, q_dis


def _top_unseen(
    scores: Floats,
    taken: set[int],
    quota: int,
    *,
    group_ids: npt.NDArray[np.integer[Any]] | None = None,
) -> list[int]:
    if quota <= 0:
        return []
    order = [
        int(i)
        for i in np.argsort(-scores, kind="stable")
        if np.isfinite(scores[int(i)]) and int(i) not in taken
    ]
    if group_ids is None:
        picks = order[:quota]
    else:
        g_arr = np.asarray(group_ids, dtype=np.intp)
        cap = _adaptive_group_cap(g_arr, quota)
        used: dict[int, int] = {}
        head: list[int] = []
        tail: list[int] = []
        for idx in order:
            grp = int(g_arr[idx])
            if used.get(grp, 0) < cap:
                head.append(idx)
                used[grp] = used.get(grp, 0) + 1
            else:
                tail.append(idx)
        picks = (head + tail)[:quota]
    taken.update(picks)
    return picks


def _interleave_lanes(
    lanes: list[tuple[str, list[int], Floats]],
) -> list[tuple[int, str, float]]:
    keyed = sorted(
        (pos / len(items), li, idx, name, float(sc[idx]))
        for li, (name, items, sc) in enumerate(lanes)
        for pos, idx in enumerate(items)
    )
    return [(idx, name, s) for _, _, idx, name, s in keyed]


def queue_frame(merged: list[tuple[int, str, float]]) -> pd.DataFrame:
    """Format `(index, lane, score)` rows as a ranked triage queue DataFrame."""
    out = pd.DataFrame(merged, columns=["index", "lane", "score"])
    return out.astype({"index": int, "score": float}).assign(
        rank=range(1, len(out) + 1)
    )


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
    xpl_quota = q_xpl + (q_exp - len(explore_picks) if ratios[1] > 0.0 else 0)
    exploit_picks = _top_unseen(xpl_s, taken, xpl_quota, group_ids=group_ids)
    dis_quota = q_dis + (
        max(0, total - len(explore_picks) - len(exploit_picks) - q_dis)
        if ratios[2] > 0.0
        else 0
    )
    merged = _interleave_lanes([
        ("exploit", exploit_picks, xpl_s),
        ("explore", explore_picks, exp_s),
        (
            "disagree",
            _top_unseen(dis_s, taken, dis_quota, group_ids=group_ids),
            dis_s,
        ),
    ])
    return queue_frame(merged)


PHENOMENON_QUEUE_SHARES: tuple[tuple[str, float], ...] = (
    ("Q6_unimagined_ood", 0.20),
    ("Q1_lens_arc", 0.15),
    ("Q2_transient_point", 0.15),
    ("Q3_lrd_highz", 0.18),
    ("Q4_miri_obscured", 0.14),
    ("Q5_compact_wdbd", 0.18),
)


def _shrink_quotas(
    quotas: dict[str, int], order: list[str], *, total: int, excess: int
) -> None:
    q6_min = max(1, round(total * 0.20))
    while excess > 0:
        shrunk = False
        for target in order:
            min_q = q6_min if target == "Q6_unimagined_ood" else 1
            if quotas[target] > min_q:
                quotas[target] -= 1
                excess -= 1
                shrunk = True
                if excess == 0:
                    break
        if not shrunk:
            for target in reversed(order):
                if quotas[target] > 0:
                    quotas[target] -= 1
                    excess -= 1
                    break


def _allocate_subqueue_quotas(
    channel_scores: Mapping[str, Floats],
    total: int,
    shares: tuple[tuple[str, float], ...],
) -> list[tuple[str, int]]:
    active = [
        (name, w)
        for name, w in shares
        if name in channel_scores and bool(np.any(np.isfinite(channel_scores[name])))
    ]
    if total <= 0 or not active:
        return []
    # Lock Q6_unimagined_ood to at least its base share (20%) when active.
    raw_sum = sum(w for _, w in active)
    quotas = {name: max(1, round(total * (w / raw_sum))) for name, w in active}
    diff = total - sum(quotas.values())
    order = [name for name, _ in active]
    if diff > 0:
        for idx in range(diff):
            quotas[order[idx % len(order)]] += 1
    elif diff < 0:
        _shrink_quotas(quotas, order, total=total, excess=-diff)
    return [(name, quotas[name]) for name, _ in active if quotas[name] > 0]


class _DppCtx(NamedTuple):
    emb: npt.NDArray[np.floating[Any]]
    quality_weight: float
    group_ids: npt.NDArray[np.integer[Any]] | None


def _pick_unseen_dpp(
    scores: Floats,
    taken: set[int],
    *,
    k: int,
    dpp_ctx: _DppCtx,
) -> list[int]:
    if k <= 0:
        return []
    sc = scores.copy()
    if taken:
        sc[list(taken)] = -np.inf
    picks = greedy_dpp(
        sc,
        dpp_ctx.emb,
        k=k,
        quality_weight=dpp_ctx.quality_weight,
        group_ids=dpp_ctx.group_ids,
    )
    taken.update(picks)
    return picks


def _q0_audit_picks(
    *,
    taken: set[int],
    a_sc: Floats,
    flagged: npt.NDArray[np.intp],
    n_target: int,
) -> list[tuple[int, str, float]]:
    n_audit = min(len(flagged), n_target)
    if n_audit <= 0:
        return []
    order = flagged[np.argsort(-a_sc[flagged], kind="stable")]
    picks = [int(i) for i in order.tolist() if int(i) not in taken][:n_audit]
    return [(idx, "Q0_quarantined_audit", float(a_sc[idx])) for idx in picks]


def _backfill_subqueues(
    lanes: list[tuple[str, list[int], Floats]],
    clean_map: Mapping[str, Floats],
    *,
    taken: set[int],
    shortfall: int,
    dpp_ctx: _DppCtx,
) -> None:
    if shortfall <= 0 or not lanes:
        return
    for name, picks, _ in lanes:
        if shortfall <= 0:
            break
        extra = _pick_unseen_dpp(clean_map[name], taken, k=shortfall, dpp_ctx=dpp_ctx)
        if extra:
            picks.extend(extra)
            shortfall -= len(extra)


# A review card reaches this far from its source, so it shows every row it replaces.
CARD_HALF_ARCSEC = 0.96


def _one_per_source(scores: Floats, sky: tuple[Floats, Floats] | None) -> Floats:
    """Blank each row that a better-scoring row's review card already shows."""
    if sky is None:
        return scores
    xyz = sky_xyz(*sky)
    rows = np.flatnonzero(np.isfinite(scores) & np.isfinite(xyz).all(axis=1))
    if len(rows) == 0:
        return scores
    order = rows[np.argsort(-scores[rows], kind="stable")]
    tree, radius = cKDTree(xyz[order]), chord_from_arcsec(CARD_HALF_ARCSEC)
    out = scores.copy()
    # Each pair starts with its better row, so sorting settles rows from the top.
    for best, other in sorted(tree.query_pairs(radius)):
        if np.isfinite(out[order[best]]):
            out[order[other]] = -np.inf
    return out


def build_phenomenon_subqueues(  # noqa: PLR0913 Explicit channel scores, embeddings, and audit inputs.
    channel_scores: Mapping[str, npt.NDArray[np.floating[Any]]],
    emb: npt.NDArray[np.floating[Any]],
    *,
    total: int = 300,
    audit_scores: npt.NDArray[np.floating[Any]] | None = None,
    quarantine: npt.NDArray[np.bool_] | None = None,
    audit_frac: float = 0.05,
    quality_weight: float = DPP_QUALITY,
    group_ids: npt.NDArray[np.integer[Any]] | None = None,
    sky: tuple[Floats, Floats] | None = None,
) -> pd.DataFrame:
    """Build Q6-first deduplicated physics phenomenon sub-queues plus Q0 audit.

    `Q6_unimagined_ood` is selected first so known-class sub-queues (`Q1`-`Q5`)
    cannot displace unimagined anomalies. Inactive channels (such as `Q4` on
    zero-MIRI surveys) automatically redistribute their quota across live queues.
    With `sky` as `(ra_deg, dec_deg)`, each lane keeps one row per review card.

    Returns:
        DataFrame with columns `index`, `lane`, `score`, and `rank`.

    Raises:
        ValueError: If `audit_frac` is outside `[0, 1]` or mask lengths mismatch.
    """
    if not (math.isfinite(audit_frac) and 0.0 <= audit_frac <= 1.0):
        msg = f"audit_frac must be finite in [0, 1], got {audit_frac!r}."
        raise ValueError(msg)
    n_rows = len(emb)
    if quarantine is not None and len(quarantine) != n_rows:
        msg = f"quarantine length {len(quarantine)} does not match emb length {n_rows}."
        raise ValueError(msg)
    if audit_scores is not None and len(audit_scores) != n_rows:
        msg = (
            f"audit_scores length {len(audit_scores)} does not match "
            f"emb length {n_rows}."
        )
        raise ValueError(msg)
    clean_map = {
        name: _one_per_source(np.asarray(vals, dtype=np.float64), sky)
        for name, vals in channel_scores.items()
    }
    a_sc: Floats | None = None
    flagged = np.zeros(0, dtype=np.intp)
    n_audit_target = 0
    if (
        quarantine is not None
        and audit_scores is not None
        and audit_frac > 0.0
        and total > 0
    ):
        a_sc = _one_per_source(
            np.where(quarantine, audit_scores, -np.inf).astype(np.float64), sky
        )
        flagged = np.flatnonzero(np.isfinite(a_sc))
        n_audit_target = min(len(flagged), total, max(1, round(total * audit_frac)))
    clean_budget = max(0, total - n_audit_target)
    taken: set[int] = set()
    dpp_ctx = _DppCtx(emb=emb, quality_weight=quality_weight, group_ids=group_ids)
    lanes: list[tuple[str, list[int], Floats]] = []
    for name, quota in _allocate_subqueue_quotas(
        clean_map, clean_budget, PHENOMENON_QUEUE_SHARES
    ):
        picks = _pick_unseen_dpp(clean_map[name], taken, k=quota, dpp_ctx=dpp_ctx)
        lanes.append((name, picks, clean_map[name]))
    _backfill_subqueues(
        lanes,
        clean_map,
        taken=taken,
        shortfall=clean_budget - len(taken),
        dpp_ctx=dpp_ctx,
    )
    merged = _interleave_lanes(lanes)
    if a_sc is not None and n_audit_target > 0:
        merged.extend(
            _q0_audit_picks(
                taken=taken,
                a_sc=a_sc,
                flagged=flagged,
                n_target=min(n_audit_target, max(0, total - len(merged))),
            )
        )
    return queue_frame(merged)
