"""Score multi-axis EVT anomalies and build a diverse explore/exploit triage queue.

This module combines covariate-matched morphology OOD, arbitrary-band SED
invariants, bidirectional cross-modal morphology/SED tension, spatial-chromatic
graph anomalies, and optional localised patch OOD into a calibrated
`discover.csv` queue for the viewer.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

import numpy as np

from jwst_peculiar.axes import graph_anomalies, sed_invariants
from jwst_peculiar.config import Settings, is_medium_band, written
from jwst_peculiar.rank import (
    ENCODERS,
    ORDINARY,
    Objects,
    load,
    load_label_model,
    p_classes,
    ranked,
)
from jwst_peculiar.triage import (
    DEFAULT_COHORT,
    DEFAULT_K,
    DEFAULT_QUEUE_TOTAL,
    combine_axes,
    covariate_knn_ood,
    cross_modal_tension,
    evt_surprise,
    queue_frame,
    split_budget_queue,
)
from jwst_peculiar.verdicts import read_verdicts

if TYPE_CHECKING:
    import numpy.typing as npt
    import pandas as pd

    from jwst_peculiar.config import Config

    Floats = npt.NDArray[np.float64]

SED_AXIS_NAMES = ("sed_step_snr", "sed_vshape", "sed_mb_excess")
GRAPH_AXIS_NAMES = (
    "lens_graph_score",
    "sed_overdensity",
    "chain_score",
    "bridge_excess",
)
QUEUE_POOL_MULT = 10
QUEUE_POOL_FLOOR = 2000
ASINH_MAG_COEFF = -1.0857
MIN_SED_BANDS = 2
MIN_SIZE_ARCSEC = 1e-4
AXIS_MIN_SPREAD = 1e-12
DISAGREE_BAD_CUT = 0.25
DISAGREE_BAD_FALLBACK = 0.5
GRAPH_EXEMPT = ("merged", "piece", "outshone")
OUT_NAME = "discover.csv"


def _covariates(cfg: Config, t: pd.DataFrame) -> Floats:
    n = len(t)
    det_col = f"f_{cfg.detect}_25"
    if "segment_flux" in t:
        flux = t["segment_flux"].to_numpy(float)
    elif det_col in t:
        flux = t[det_col].to_numpy(float)
    elif "sn" in t:
        flux = t["sn"].to_numpy(float)
    else:
        flux = np.ones(n, dtype=float)
    size = (
        t["a_arcsec"].to_numpy(float) if "a_arcsec" in t else t["half"].to_numpy(float)
    )
    sn = t["sn"].to_numpy(float) if "sn" in t else np.ones(n, dtype=float)
    return np.column_stack([
        np.log1p(np.maximum(np.nan_to_num(flux, nan=0.0), 0.0)),
        np.log(np.maximum(np.nan_to_num(size, nan=MIN_SIZE_ARCSEC), MIN_SIZE_ARCSEC)),
        np.log1p(np.maximum(np.nan_to_num(sn, nan=0.0), 0.0)),
    ])


def _asinh_mags(t: pd.DataFrame, bands: list[str], ap: str) -> Floats:
    f = t[[f"f_{b}_{ap}" for b in bands]].to_numpy(float)
    e = t[[f"e_{b}_{ap}" for b in bands]].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = ASINH_MAG_COEFF * (np.arcsinh(f / (2 * e)) + np.log(e))
        return np.asarray(np.where(e > 0, val, np.nan), dtype=float)


def _sed_features(cfg: Config, t: pd.DataFrame) -> Floats | None:
    bands = [b for b in cfg.bands if f"f_{b}_10" in t and f"e_{b}_10" in t]
    if len(bands) < MIN_SED_BANDS:
        return None
    m10 = _asinh_mags(t, bands, "10")
    cols: list[Floats] = [m10[:, :-1] - m10[:, 1:]]
    if all(f"f_{b}_25" in t and f"e_{b}_25" in t for b in bands):
        cols.append(m10 - _asinh_mags(t, bands, "25"))
    return np.column_stack(cols)


def _extract_named(
    result: pd.DataFrame,
    names: tuple[str, ...],
    pool: npt.NDArray[np.bool_],
) -> dict[str, Floats]:
    out: dict[str, Floats] = {}
    for name in names:
        if name not in result.columns:
            continue
        vals = result[name].to_numpy(float)
        masked = np.where(pool, vals, -np.inf)
        fin = masked[np.isfinite(masked)]
        if len(fin) > 0 and float(np.ptp(fin)) > AXIS_MIN_SPREAD:
            out[name] = masked
    return out


def _load_patch_ood(cfg: Config, t: pd.DataFrame) -> Floats | None:
    fields = cfg.cut_fields()
    paths = [cfg.out / "fields" / field / "patch_ood.npy" for field in fields]
    if not any(p.is_file() for p in paths):
        return None
    remedy = (
        "Rerun colab/run_l4.py, or delete the remaining patch_ood.npy files "
        "to skip this axis."
    )
    missing = [f for f, p in zip(fields, paths, strict=True) if not p.is_file()]
    if missing:
        msg = f"Missing patch_ood.npy for field(s): {', '.join(missing[:3])}. {remedy}"
        raise SystemExit(msg)
    if "field" not in t:
        msg = (
            f"Catalogue is missing a field column for patch_ood.npy alignment. {remedy}"
        )
        raise SystemExit(msg)
    counts: dict[str, int] = {
        str(k): int(v) for k, v in t["field"].astype(str).value_counts().items()
    }
    parts: list[Floats] = []
    for field, p in zip(fields, paths, strict=True):
        arr = np.asarray(np.load(p), dtype=float).ravel()
        expected = int(counts.get(field, 0))
        if len(arr) != expected:
            msg = (
                f"{field}/patch_ood.npy has {len(arr)} rows, "
                f"expected {expected}. {remedy}"
            )
            raise SystemExit(msg)
        parts.append(arr)
    expected_fields = np.repeat(fields, [len(a) for a in parts])
    actual_fields = t["field"].astype(str).to_numpy()
    if len(actual_fields) != len(expected_fields) or not np.array_equal(
        actual_fields, expected_fields
    ):
        msg = f"patch_ood.npy field order does not match catalogue rows. {remedy}"
        raise SystemExit(msg)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=float)


def _optional_axes(
    cfg: Config,
    obj: Objects,
    pool: npt.NDArray[np.bool_],
) -> dict[str, Floats]:
    t = obj.t
    sed_names = (
        SED_AXIS_NAMES
        if any(is_medium_band(b) for b in cfg.bands)
        else tuple(n for n in SED_AXIS_NAMES if n != "sed_mb_excess")
    )
    # Keep deblended companions (merged/piece/outshone) as graph nodes while
    # still excluding artefacts and masking the returned scores to `pool`.
    graph_pool = ~Settings(skip=(*obj.skip, *GRAPH_EXEMPT)).flagged(t)
    out: dict[str, Floats] = {}
    for frame, col_names in (
        (sed_invariants(t.loc[pool], cfg.bands), sed_names),
        (graph_anomalies(t.loc[graph_pool], cfg.bands), GRAPH_AXIS_NAMES),
    ):
        out.update(_extract_named(frame.reindex(t.index), col_names, pool))
    return out


def _impute_pool_sed(sed_feats: Floats, pool: npt.NDArray[np.bool_]) -> Floats | None:
    """Drop all-NaN columns and fill partial-band NaNs with pool medians."""
    sub = sed_feats[pool]
    keep = np.any(np.isfinite(sub), axis=0)
    if not np.any(keep):
        return None
    kept = sed_feats[:, keep]
    has_any = np.any(np.isfinite(kept), axis=1)
    med = np.nanmedian(sub[:, keep], axis=0)
    filled = np.where(np.isfinite(kept), kept, med)
    return np.asarray(np.where((pool & has_any)[:, None], filled, np.nan), dtype=float)


def build_axes(
    cfg: Config,
    obj: Objects,
    *,
    cohort: int = DEFAULT_COHORT,
    k: int = DEFAULT_K,
) -> dict[str, Floats]:
    """Compute all available orthogonal anomaly axes for `obj`."""
    pool = obj.pool
    raw: dict[str, Floats] = {}
    if obj.e.shape[1] > 0:
        raw["morph_ood"] = covariate_knn_ood(
            obj.e, _covariates(cfg, obj.t), pool=pool, cohort=cohort, k=k
        )
    sed_feats = _sed_features(cfg, obj.t)
    if sed_feats is not None and obj.e.shape[1] > 0:
        clean_sed = _impute_pool_sed(sed_feats, pool)
        if clean_sed is not None:
            masked = np.where(pool, cross_modal_tension(obj.e, clean_sed), -np.inf)
            if np.isfinite(masked).any():
                raw["cross_modal"] = masked
    raw.update(_optional_axes(cfg, obj, pool))
    patch = _load_patch_ood(cfg, obj.t)
    if patch is not None:
        masked_patch = np.where(pool, patch, -np.inf)
        if np.isfinite(masked_patch).any():
            raw["patch_ood"] = masked_patch
    return raw


def _queue_table(
    obj: Objects,
    queue: pd.DataFrame,
    cand: list[int],
    *,
    summary: tuple[Floats, list[str], npt.NDArray[np.intp]],
    calibrated: dict[str, Floats],
) -> pd.DataFrame:
    max_surprise, top_axis, fronts = summary
    rows = [cand[int(i)] for i in queue["index"]]
    base_cols = [
        c for c in ("id", "field", "ra", "dec", "half", "sn", "a_arcsec") if c in obj.t
    ]
    out = obj.t.iloc[rows][base_cols].reset_index(drop=True)
    lanes = queue["lane"].astype(str).tolist()
    winners = [top_axis[r] for r in rows]
    layer_vals = [int(fronts[r]) for r in rows]
    out["rank"] = queue["rank"].to_numpy(int)
    out["score"] = queue["score"].to_numpy(float)
    out["lane"] = lanes
    out["top_axis"] = winners
    out["surprise"] = max_surprise[rows]
    out["pareto_front"] = layer_vals
    out["description"] = [
        f"{lane} | {axis} | front {layer}"
        for lane, axis, layer in zip(lanes, winners, layer_vals, strict=True)
    ]
    for name, vals in calibrated.items():
        out[f"axis_{name}"] = vals[rows]
    return out


def _build_queue(
    cand: list[int],
    obj: Objects,
    max_surprise: Floats,
    *,
    model: dict[str, Any] | None,
    total: int,
) -> pd.DataFrame:
    if not cand:
        return queue_frame([])
    emb_c = (
        obj.e[cand]
        if obj.e.shape[1] > 0
        else np.zeros((len(cand), 1), dtype=np.float32)
    )
    explore_s = max_surprise[cand]
    if model is None or obj.e.shape[1] == 0:
        empty = np.full(len(cand), -np.inf, dtype=float)
        return split_budget_queue(
            explore_s, empty, empty, emb_c, total=total, ratios=(1.0, 0.0, 0.0)
        )
    p_bad, p_ord, pw = p_classes(model, obj.e[cand])
    has_ord = ORDINARY in {int(c) for c in model["classes"]}
    ord_prob = p_ord if has_ord else np.maximum(0.0, 1.0 - pw - p_bad)
    clean = p_bad < DISAGREE_BAD_CUT
    if not clean.any():
        clean = p_bad < DISAGREE_BAD_FALLBACK
    disagree = np.where(clean, explore_s * ord_prob, -np.inf)
    return split_budget_queue(
        explore_s,
        explore_s * pw,
        disagree,
        emb_c,
        total=total,
    )


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jwst-peculiar discover CONFIG")
    p.add_argument(
        "-n",
        type=int,
        default=DEFAULT_QUEUE_TOTAL,
        help=f"how many systems to queue (default {DEFAULT_QUEUE_TOTAL})",
    )
    p.add_argument("--encoder", choices=ENCODERS, default="nano")
    p.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"nearest neighbour rank for covariate OOD (default {DEFAULT_K})",
    )
    p.add_argument(
        "--cohort",
        type=int,
        default=DEFAULT_COHORT,
        help=f"covariate cohort size (default {DEFAULT_COHORT})",
    )
    p.add_argument(
        "--dedupe-arcsec",
        type=float,
        default=None,
        help="tight sky deduplication radius in arcsec instead of stamp half-width",
    )
    p.add_argument(
        "--image-only",
        action="store_true",
        help="pure diverse explore queue that ignores any label model",
    )
    return p


def main(cfg: Config, argv: list[str]) -> int:
    """Compute multi-axis EVT anomaly scores and write the diverse `discover.csv`."""
    a = _parser().parse_args(argv)
    if a.n < 1 or a.k < 1 or a.cohort < 1:
        msg = (
            f"-n, --k, and --cohort must be positive, got {a.n}, {a.k}, and {a.cohort}."
        )
        raise SystemExit(msg)
    obj = load(cfg, encoder=a.encoder)
    raw_axes = build_axes(cfg, obj, cohort=a.cohort, k=a.k)
    if not raw_axes:
        msg = "No finite anomaly axes could be computed for this run."
        raise SystemExit(msg)
    calibrated = {name: evt_surprise(vals) for name, vals in raw_axes.items()}
    summary = combine_axes(calibrated)
    judged = {k for k, v in read_verdicts(cfg.out).items() if v.get("verdict")}
    cand = ranked(
        cfg,
        obj,
        summary[0],
        n=min(len(obj.t), max(a.n * QUEUE_POOL_MULT, QUEUE_POOL_FLOOR) + len(judged)),
        dedupe_arcsec=a.dedupe_arcsec,
    )
    if judged:
        cand = [i for i in cand if str(obj.t.id.iloc[i]) not in judged]
    model = None if a.image_only else load_label_model(cfg)
    queue = _build_queue(cand, obj, summary[0], model=model, total=a.n)
    out = _queue_table(obj, queue, cand, summary=summary, calibrated=calibrated)
    with written(cfg.out / OUT_NAME) as tmp:
        out.to_csv(tmp, index=False)
    print(
        f"{len(out)} systems across {len(raw_axes)} axes ({', '.join(raw_axes)}) using "
        f"{'40/40/20 triage' if model is not None else 'pure diverse explore'} "
        f"in {cfg.out / OUT_NAME}"
    )
    return 0
