"""Deterministic catalogue novelty deduplication and targeted HST-JWST PM triage.

Unmatched sources are labelled strictly `"no match found"` and never `"novel"`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import cKDTree

from jwst_peculiar.config import written
from jwst_peculiar.tierb.harmonize import chord_from_arcsec, sky_xyz
from jwst_peculiar.tierb.multi_epoch import (
    DEFAULT_EPOCH_FLOOR_MAS,
    MIN_AFFINE_ANCHORS,
    MotionSeries,
    fit_proper_motion,
    tie_local_anchors,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]

JWST_MATCH_ARCSEC = 0.35
EXT_MATCH_ARCSEC = 0.50
GAIA_MATCH_ARCSEC = 0.35
GAIA_REF_EPOCH = 2016.0
ISOLATION_RADIUS_ARCSEC = 1.0
NO_MATCH_LABEL = "no match found"
PM_MAX_CANDIDATES = 100
PM_MAX_COADD_SPAN_YR = 3.0
PM_BLINK_MAX_SNR = 3.0
PM_MIN_SNR = 5.0
MAS_PER_DEG = 3.6e6


@dataclass(frozen=True)
class CatalogSpec:
    """Describe one reference catalogue for deterministic sky cross-matching."""

    name: str
    ra_deg: Floats
    dec_deg: Floats
    labels: list[str]
    radius_arcsec: float = JWST_MATCH_ARCSEC
    pm_ra_mas_yr: Floats | None = None
    pm_dec_mas_yr: Floats | None = None
    ref_epoch: float = GAIA_REF_EPOCH
    is_spectroscopic: bool = False


@dataclass(frozen=True)
class TargetedPMInput:
    """Hold per-target measurements for targeted HST-JWST proper-motion follow-up."""

    sample_id: str
    hst_epoch_yr: float
    jwst_epoch_yr: float
    hst_coadd_span_yr: float
    compact_both_epochs: bool
    opposite_epoch_snr: float
    raw_offset_mas: tuple[float, float]
    stat_sig_mas: tuple[float, float]
    anchor_offsets_mas: Floats
    anchor_xy_arcsec: Floats


def propagate_gaia_epoch(  # noqa: PLR0913 Explicit sky, PM, and epoch args.
    ra_deg: Floats,
    dec_deg: Floats,
    *,
    pm_ra_mas_yr: Floats,
    pm_dec_mas_yr: Floats,
    obs_epoch: float,
    ref_epoch: float = GAIA_REF_EPOCH,
) -> tuple[Floats, Floats]:
    """Propagate Gaia DR3 sky positions from `ref_epoch` to `obs_epoch`."""
    dt = float(obs_epoch) - float(ref_epoch)
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    pm_ra = np.where(np.isfinite(pm_ra_mas_yr), pm_ra_mas_yr, 0.0)
    pm_dec = np.where(np.isfinite(pm_dec_mas_yr), pm_dec_mas_yr, 0.0)
    cos_d = np.maximum(np.cos(np.radians(dec)), 1e-6)
    ra_new = (ra + (pm_ra * dt) / (MAS_PER_DEG * cos_d)) % 360.0
    dec_new = np.clip(dec + (pm_dec * dt) / MAS_PER_DEG, -90.0, 90.0)
    return np.asarray(ra_new, dtype=np.float64), np.asarray(dec_new, dtype=np.float64)


def _match_one_catalog(
    q_xyz: Floats, cat: CatalogSpec, *, obs_epoch: float
) -> tuple[Floats, npt.NDArray[np.intp]]:
    if len(cat.ra_deg) == 0:
        n = len(q_xyz)
        return np.full(n, np.inf, dtype=np.float64), np.full(n, -1, dtype=np.intp)
    ra, dec = cat.ra_deg, cat.dec_deg
    if cat.pm_ra_mas_yr is not None and cat.pm_dec_mas_yr is not None:
        ra, dec = propagate_gaia_epoch(
            ra,
            dec,
            pm_ra_mas_yr=cat.pm_ra_mas_yr,
            pm_dec_mas_yr=cat.pm_dec_mas_yr,
            obs_epoch=obs_epoch,
            ref_epoch=cat.ref_epoch,
        )
    chord, idx = cKDTree(sky_xyz(ra, dec)).query(q_xyz, k=1)
    half = np.minimum(np.asarray(chord, dtype=np.float64) / 2.0, 1.0)
    seps = np.degrees(2.0 * np.arcsin(half)) * 3600.0
    return np.asarray(seps, dtype=np.float64), np.asarray(idx, dtype=np.intp)


def triage_candidates(
    sample_ids: list[str],
    ra_deg: Floats,
    dec_deg: Floats,
    *,
    catalogs: Sequence[CatalogSpec],
    obs_epoch: float = 2024.0,
) -> list[dict[str, Any]]:
    """Cross-match candidates against pinned JWST/external/Gaia catalogues."""
    n = len(sample_ids)
    if n == 0:
        return []
    q_xyz = sky_xyz(ra_deg, dec_deg)
    iso_chord = chord_from_arcsec(ISOLATION_RADIUS_ARCSEC)
    q_tree = cKDTree(q_xyz)
    isolated = [
        len(q_tree.query_ball_point(q_xyz[i], r=iso_chord)) <= 1 for i in range(n)
    ]
    best_sep = np.full(n, np.inf, dtype=np.float64)
    best_spec = [False] * n
    best_cat = [""] * n
    best_lbl = [""] * n
    for cat in catalogs:
        seps, idx = _match_one_catalog(q_xyz, cat, obs_epoch=obs_epoch)
        for i in range(n):
            if seps[i] > cat.radius_arcsec:
                continue
            # A spectroscopic match always outranks a nearer photometric match.
            better = (cat.is_spectroscopic and not best_spec[i]) or (
                cat.is_spectroscopic == best_spec[i] and seps[i] < best_sep[i]
            )
            if better:
                best_sep[i] = float(seps[i])
                best_spec[i] = cat.is_spectroscopic
                best_cat[i] = cat.name
                best_lbl[i] = cat.labels[int(idx[i])]
    return [
        {
            "sample_id": sample_ids[i],
            "ra_deg": round(float(ra_deg[i]), 6),
            "dec_deg": round(float(dec_deg[i]), 6),
            "triage_status": (
                f"matched:{best_cat[i]}" if best_cat[i] else NO_MATCH_LABEL
            ),
            "triage_catalog": best_cat[i],
            "triage_match_id": best_lbl[i],
            "triage_sep_arcsec": (
                round(float(best_sep[i]), 4) if math.isfinite(best_sep[i]) else None
            ),
            "triage_is_spec": best_spec[i],
            "isolated_1as": isolated[i],
        }
        for i in range(n)
    ]


def write_triage_outputs(
    rows: list[dict[str, Any]], out_dir: Path
) -> tuple[Path, Path]:
    """Write deterministic `triage.csv` and `triage.json` atomically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = out_dir / "triage.csv"
    json_p = out_dir / "triage.json"
    base_fields: list[str] = [
        "sample_id",
        "ra_deg",
        "dec_deg",
        "triage_status",
        "triage_catalog",
        "triage_match_id",
        "triage_sep_arcsec",
        "triage_is_spec",
        "isolated_1as",
    ]
    extras = [k for r in rows for k in r if k not in base_fields]
    fields = [*base_fields, *dict.fromkeys(extras)]
    with written(csv_p) as tmp, tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with written(json_p) as tmp:
        tmp.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return csv_p, json_p


def evaluate_targeted_pm(cand: TargetedPMInput) -> dict[str, Any]:
    """Vet one compact candidate for >=5-sigma HST-JWST proper motion."""
    reasons: list[str] = []
    if not cand.compact_both_epochs:
        reasons.append("not_compact_both_epochs")
    if cand.opposite_epoch_snr >= PM_BLINK_MAX_SNR:
        reasons.append("dirty_opposite_epoch_blink")
    if cand.hst_coadd_span_yr > PM_MAX_COADD_SPAN_YR:
        reasons.append("hst_coadd_span_exceeds_3yr")
    if len(cand.anchor_offsets_mas) < MIN_AFFINE_ANCHORS:
        reasons.append("fewer_than_12_anchors")
    if reasons:
        return {"sample_id": cand.sample_id, "passed": False, "reasons": reasons}
    tie = tie_local_anchors(
        cand.anchor_offsets_mas,
        cand.anchor_xy_arcsec,
        affine=True,
        min_anchors=MIN_AFFINE_ANCHORS,
    )
    de = cand.raw_offset_mas[0] - tie.shift_e_mas
    dn = cand.raw_offset_mas[1] - tie.shift_n_mas
    sig_tie = math.hypot(tie.rms_e_mas, tie.rms_n_mas) / math.sqrt(max(tie.n_used, 1))
    s_hst = math.hypot(cand.stat_sig_mas[0], sig_tie)
    s_jw = math.hypot(cand.stat_sig_mas[1], sig_tie)
    # Apply the 5.0 mas epoch floor strictly once inside fit_proper_motion.
    fit = fit_proper_motion(
        MotionSeries(
            epochs_yr=np.array(
                [cand.hst_epoch_yr, cand.jwst_epoch_yr], dtype=np.float64
            ),
            d_east_mas=np.array([0.0, de], dtype=np.float64),
            d_north_mas=np.array([0.0, dn], dtype=np.float64),
            sig_mas=np.array([max(s_hst, 1e-3), max(s_jw, 1e-3)], dtype=np.float64),
        ),
        floor_mas=DEFAULT_EPOCH_FLOOR_MAS,
    )
    passed = fit.snr_floor >= PM_MIN_SNR
    return {
        "sample_id": cand.sample_id,
        "passed": passed,
        "mu_tot_mas_yr": round(fit.mu_tot_mas_yr, 3),
        "snr_raw": round(fit.snr_raw, 2),
        "snr_floor": round(fit.snr_floor, 2),
        "n_anchors": tie.n_used,
        "used_affine": tie.used_affine,
        "reasons": [] if passed else ["pm_snr_below_5sigma"],
    }
