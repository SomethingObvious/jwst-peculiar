"""Score multi-axis EVT anomalies and build a diverse explore/exploit triage queue.

This module combines covariate-matched morphology OOD, arbitrary-band SED
invariants, bidirectional cross-modal morphology/SED tension, spatial-chromatic
graph anomalies, and optional localised patch OOD into a calibrated
`discover.csv` queue for the viewer.
"""

from __future__ import annotations

import argparse
from importlib import import_module
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from jwst_peculiar.config import is_medium_band, model_file, written
from jwst_peculiar.rank import (
    ENCODERS,
    MODEL,
    ORDINARY,
    Objects,
    Sky,
    load,
    p_classes,
    read_labels,
)
from jwst_peculiar.triage import (
    DEFAULT_COHORT,
    DEFAULT_K,
    DEFAULT_QUEUE_TOTAL,
    combine_axes,
    covariate_knn_ood,
    cross_modal_tension,
    evt_surprise,
    split_budget_queue,
)

if TYPE_CHECKING:
    import numpy.typing as npt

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


def _optional_axes_module() -> Any:  # noqa: ANN401 optional sibling module
    try:
        return import_module("jwst_peculiar.axes")
    except ModuleNotFoundError:
        return None


def _call_axes_fn(fn: Any, t: pd.DataFrame, bands: tuple[str, ...]) -> Any:  # noqa: ANN401 optional sibling module
    try:
        return fn(t, bands)
    except TypeError:
        return fn(t)


def _extract_named(
    result: Any,  # noqa: ANN401 DataFrame or dict from sibling module
    names: tuple[str, ...],
    pool: npt.NDArray[np.bool_],
) -> dict[str, Floats]:
    out: dict[str, Floats] = {}
    if isinstance(result, pd.DataFrame):
        getter = {c: result[c].to_numpy(float) for c in names if c in result.columns}
    elif isinstance(result, dict):
        getter = {c: np.asarray(result[c], dtype=float) for c in names if c in result}
    else:
        return out
    for name, vals in getter.items():
        if len(vals) == len(pool):
            masked = np.where(pool, vals, -np.inf)
            fin = masked[np.isfinite(masked)]
            if len(fin) > 0 and float(np.ptp(fin)) > AXIS_MIN_SPREAD:
                out[name] = masked
    return out


def _load_patch_ood(cfg: Config, n_rows: int) -> Floats | None:
    root = cfg.out / "patch_ood.npy"
    if root.is_file():
        arr = np.asarray(np.load(root), dtype=float).ravel()
        return arr if len(arr) == n_rows else None
    parts: list[Floats] = []
    for field in cfg.cut_fields():
        path = cfg.out / "fields" / field / "patch_ood.npy"
        if not path.is_file():
            return None
        parts.append(np.asarray(np.load(path), dtype=float).ravel())
    if not parts:
        return None
    joined = np.concatenate(parts)
    return joined if len(joined) == n_rows else None


def _optional_axes(
    cfg: Config, t: pd.DataFrame, pool: npt.NDArray[np.bool_]
) -> dict[str, Floats]:
    axes_mod = _optional_axes_module()
    if axes_mod is None:
        return {}
    sed_names = (
        SED_AXIS_NAMES
        if any(is_medium_band(b) for b in cfg.bands)
        else tuple(n for n in SED_AXIS_NAMES if n != "sed_mb_excess")
    )
    out: dict[str, Floats] = {}
    for fn_name, col_names in (
        ("sed_invariants", sed_names),
        ("graph_anomalies", GRAPH_AXIS_NAMES),
    ):
        fn = getattr(axes_mod, fn_name, None)
        if fn is not None:
            out.update(_extract_named(_call_axes_fn(fn, t, cfg.bands), col_names, pool))
    return out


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
        masked = np.where(pool, cross_modal_tension(obj.e, sed_feats), -np.inf)
        if np.isfinite(masked).any():
            raw["cross_modal"] = masked
    raw.update(_optional_axes(cfg, obj.t, pool))
    patch = _load_patch_ood(cfg, len(obj.t))
    if patch is not None:
        masked_patch = np.where(pool, patch, -np.inf)
        if np.isfinite(masked_patch).any():
            raw["patch_ood"] = masked_patch
    return raw


def _load_label_model(cfg: Config) -> dict[str, Any] | None:
    path = cfg.out / MODEL
    if not path.exists():
        if cfg.label_model is None:
            return None
        path = model_file(cfg.label_model, MODEL)
        if not path.is_file():
            msg = f"The config names a label model at {path}, but there's none."
            raise SystemExit(msg)
    return dict(np.load(path))


def _dedupe_candidates(
    cfg: Config,
    obj: Objects,
    surprise: Floats,
    *,
    n: int,
    dedupe_arcsec: float | None = None,
) -> list[int]:
    lab = read_labels(cfg)
    known = obj.t.id.isin(set(lab.id[lab.label == "known"])).to_numpy()
    shown = np.where(obj.flagged | known, -np.inf, surprise)
    pool_n = min(len(obj.t), max(n * QUEUE_POOL_MULT, QUEUE_POOL_FLOOR))
    order = Sky(obj.t).unique(np.argsort(-shown), pool_n, tight_arcsec=dedupe_arcsec)
    return [i for i in order if np.isfinite(shown[i])]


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
        return pd.DataFrame({
            "index": pd.Series(dtype=int),
            "lane": pd.Series(dtype=str),
            "score": pd.Series(dtype=float),
            "rank": pd.Series(dtype=int),
        })
    emb_c = obj.e[cand] if obj.e.shape[1] > 0 else np.eye(len(cand), dtype=float)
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
        clean = p_bad < 0.5  # noqa: PLR2004 fallback when model is near-uniform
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
    obj = load(cfg, encoder=a.encoder)
    raw_axes = build_axes(cfg, obj, cohort=a.cohort, k=a.k)
    if not raw_axes:
        msg = "No finite anomaly axes could be computed for this run."
        raise SystemExit(msg)
    summary = combine_axes(raw_axes)
    calibrated = {name: evt_surprise(vals) for name, vals in raw_axes.items()}
    cand = _dedupe_candidates(
        cfg, obj, summary[0], n=a.n, dedupe_arcsec=a.dedupe_arcsec
    )
    model = None if a.image_only else _load_label_model(cfg)
    queue = _build_queue(cand, obj, summary[0], model=model, total=a.n)
    out = _queue_table(obj, queue, cand, summary=summary, calibrated=calibrated)
    path = cfg.out / OUT_NAME
    with written(path) as tmp:
        out.to_csv(tmp, index=False)
    mode = "40/40/20 triage" if model is not None else "pure diverse explore"
    print(f"{len(out)} systems across {len(raw_axes)} axes ({mode}) in {path}")
    return 0
