"""Turn a Tier B blind run into a run folder that `jwst-peculiar view` opens."""

from __future__ import annotations

import argparse
from contextlib import closing
import io
import json
import logging
import math
from pathlib import Path
import shutil
import tarfile
from typing import TYPE_CHECKING, Any, cast

from astropy.coordinates import SkyCoord
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.special import log_ndtr, ndtri
from scipy.stats import rankdata

from jwst_peculiar.compact import write_compact_outputs
from jwst_peculiar.config import MIRI_MIN_UM, SW_LW_SPLIT_UM, Config, written
from jwst_peculiar.cut import asinh_to_uint8
from jwst_peculiar.server import serve
from jwst_peculiar.tierb.backbone import NUM_CORE_STREAMS
from jwst_peculiar.tierb.cloud import stream_shards_fifo
from jwst_peculiar.tierb.harmonize import BAND_REGISTRY, radius_grid
from jwst_peculiar.tierb.harvest import (
    BAND_SLOT_MAP,
    iter_tar_npz,
    unpack_sample_dict,
)
from jwst_peculiar.tierb.hst_sidecar import (
    HST_BANDS,
    HST_DST_PIX_ARCSEC,
    load_hst_sidecar,
    merge_hst_with_jwst_sed,
)
from jwst_peculiar.tierb.spectral import MIN_SED_BANDS, analytical_sed_bayes_factors
from jwst_peculiar.tierb.stage_e34 import (
    FLAGGED_PREVIEW,
    PHOT_BANDS,
    PHOT_LAM_UM,
    PHOT_MIRI_REF_PAIRS,
    SED_BANDS,
    SED_DLAM_UM,
    SED_LAM_UM,
    phys_shard_cache_paths,
    read_shard_digests,
)
from jwst_peculiar.verdicts import TRUTHY, read_verdicts
from jwst_peculiar.view import ObjectBundle

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt
    import torch

    Floats = npt.NDArray[np.floating[Any]]
    U8s = npt.NDArray[np.uint8]
    Sample = dict[str, torch.Tensor]

PANEL = 128
STAMP_PIX = 0.03
HALF = 0.96
MATCH_ARCSEC = 0.3
MIN_PEAK_SNR = 10.0
CHROM_MIN_SNR = 8.0
CHROM_AP_PX = 5.0
CHROM_SKY_IN_PX = 12.0
CHROM_SKY_OUT_PX = 24.0
CHROM_FLOOR_MAS = 50.0
CHROM_SIG_MULT = 3.0
CHROM_SW_FWHM_MAS = 60.0
CHROM_LW_FWHM_MAS = 140.0
_FWHM_TO_SIG = 2.354820045
# ponytail: both ratios come from 160 COSMOS cards. Recheck them on CANUCS and
# PANORAMIC cards before holding rows there.
LONE_RATIO = 20.0
NOISY_RATIO = 4.0
# Brighter sources cross the noise cut on their own photon noise.
NOISY_MAX_FLUX = 500.0
_TRIAGE_COLS = (
    "triage_status",
    "triage_catalog",
    "triage_match_id",
    "triage_sep_arcsec",
    "triage_is_spec",
    "has_wfss_coverage",
    "wfss_obs_ids",
    "hst_span_yr_mast",
    "chromatic_offset_mas",
    "chromatic_blend_flag",
    "mw_matches",
    "mw_best_p_chance",
    "l2_status",
    "l2_reason",
    "l2_n_dithers",
)
_RGB_CANONICAL = ("f444w", "f277w", "f150w")
_RGB_RED_FALLBACK = ("f444w", "f410m", "f356w", "f770w")
# Noise alone often tops 3 sigma somewhere in 256 pixels per band.
_MIRI_HERO_NIRCAM_MAX_SNR = 4.0
_MIRI_HERO_MIN_SNR = 5.0
SPECS = sorted(BAND_REGISTRY.values(), key=lambda s: s.lam_um)
LAMS = np.array([s.lam_um for s in SPECS], dtype=np.float64)
SPEC_SLOT_BY_POS = np.array([BAND_SLOT_MAP[s.name] for s in SPECS], dtype=np.int64)
SUBQUEUE_LANES = {
    "Q0_quarantined_audit": "a high-scoring quarantined audit check",
    "Q1_lens_arc": "an arc, ring, or lensed-morphology candidate",
    "Q2_transient_point": "a point-source residual or transient candidate",
    "Q3_lrd_highz": "a little red dot, high-redshift dropout, or He II candidate",
    "Q4_miri_obscured": "a MIRI-bright optically faint candidate",
    "Q5_compact_wdbd": "a compact cool white dwarf or ultracool brown dwarf candidate",
    "Q6_unimagined_ood": "a physics-first unimagined out-of-distribution anomaly",
}
LANES = {
    "explore": "a diverse pick on the combined score",
    "exploit": "the next highest embedding score",
    "disagree": "the next highest tension score",
    "quarantined_audit": "a high-scoring quarantined audit check",
    **SUBQUEUE_LANES,
}
ENSEMBLE_LANES = {
    "explore": "a diverse pick on the ensemble combined score",
    "exploit": "the sharpest single fused axis across the ensemble",
    "disagree": "the next highest cross-seed and U-Net disagreement",
    "quarantined_audit": "a high-scoring quarantined audit check",
    **SUBQUEUE_LANES,
}
_F444W_SED_COL = next(i for i, spec in enumerate(SED_BANDS) if spec.name == "f444w")
SED_NAMES = {
    "lrd": "a little red dot",
    "brown_dwarf": "a brown dwarf",
    "white_dwarf": "a cool white dwarf",
    "dropout_z10": "a dropout beyond redshift 10",
    "oiii": "an [O III] emitter",
    "pop3_heii": "a He II 1640 emitter",
}


def _band_rows(sample: Sample) -> dict[str, int]:
    """Return each filter's row by wavelength, using band_slot to break ties."""
    lam = 2.0 * np.exp(sample["m_opt"].numpy()[:, 0].astype(np.float64))
    slots = sample["band_slot"].numpy() if "band_slot" in sample else None
    rows: dict[int, int] = {}
    for i in np.argsort(-sample["stream_id"].numpy(), kind="stable").tolist():
        diffs = np.abs(LAMS - lam[i])
        best = float(np.min(diffs))
        tied = np.flatnonzero(np.isclose(diffs, best, rtol=0.0, atol=1e-6))
        pick = int(tied[0])
        if len(tied) > 1 and slots is not None:
            want = int(slots[i])
            matched = [
                int(k) for k in tied.tolist() if int(SPEC_SLOT_BY_POS[k]) == want
            ]
            if matched:
                pick = matched[0]
        rows[pick] = i
    return {SPECS[k].name: i for k, i in sorted(rows.items())}


def _central_band_snr(flux: Floats, wht: Floats | None, row_idx: int) -> float:
    f_c = flux[row_idx, 24:40, 24:40].astype(np.float64)
    if wht is None:
        return float(np.max(f_c)) if f_c.size else 0.0
    w_c = np.maximum(wht[row_idx, 24:40, 24:40].astype(np.float64), 0.0)
    ok = np.isfinite(f_c) & np.isfinite(w_c) & (w_c > 0.0)
    if not np.any(ok):
        return 0.0
    return float(np.max(f_c[ok] * np.sqrt(w_c[ok])))


def _miri_hero_rgb(
    flux: Floats, rows: dict[str, int], wht: Floats
) -> tuple[str, tuple[str, str, str]] | None:
    nircam_snrs = [
        _central_band_snr(flux, wht, idx)
        for name, idx in rows.items()
        if BAND_REGISTRY[name].lam_um < MIRI_MIN_UM
    ]
    miri_snrs = [
        (_central_band_snr(flux, wht, idx), name)
        for name, idx in rows.items()
        if BAND_REGISTRY[name].lam_um >= MIRI_MIN_UM
    ]
    if not miri_snrs or max(nircam_snrs, default=0.0) >= _MIRI_HERO_NIRCAM_MAX_SNR:
        return None
    best_m_snr, best_m = max(miri_snrs, key=lambda x: x[0])
    if best_m_snr < _MIRI_HERO_MIN_SNR:
        return None
    nc_red = sorted(
        (b for b in rows if BAND_REGISTRY[b].lam_um < MIRI_MIN_UM),
        key=lambda b: BAND_REGISTRY[b].lam_um,
        reverse=True,
    )
    g_b = nc_red[0] if len(nc_red) >= 1 else best_m
    b_b = nc_red[1] if len(nc_red) >= 2 else g_b  # noqa: PLR2004 Distinct blue fallback.
    return f"{best_m.upper()} {g_b.upper()} {b_b.upper()}", (best_m, g_b, b_b)


def _select_adaptive_rgb(
    flux: Floats,
    rows: dict[str, int],
    *,
    wht: Floats | None = None,
) -> tuple[str, tuple[str | None, str | None, str | None]]:
    if wht is not None and rows and (hero := _miri_hero_rgb(flux, rows, wht)):
        return hero
    if all(b in rows for b in _RGB_CANONICAL):
        return "F444W F277W F150W", _RGB_CANONICAL
    avail = sorted(rows, key=lambda b: BAND_REGISTRY[b].lam_um)
    if not avail:
        return "no F444W no F277W no F150W", (None, None, None)
    r_b = next((b for b in _RGB_RED_FALLBACK if b in rows), avail[-1])
    rem = [b for b in avail if b != r_b]
    b_b = "f150w" if "f150w" in rem else (rem[0] if rem else r_b)
    mid = [
        b
        for b in rem
        if b != b_b
        and BAND_REGISTRY[b_b].lam_um
        <= BAND_REGISTRY[b].lam_um
        <= BAND_REGISTRY[r_b].lam_um
    ]
    g_b = (
        "f277w"
        if "f277w" in mid
        else (mid[len(mid) // 2] if mid else (rem[len(rem) // 2] if rem else r_b))
    )
    # Enforce red-to-blue wavelength ordering across the 3 display channels.
    ordered = sorted(
        (r_b, g_b, b_b), key=lambda b: BAND_REGISTRY[b].lam_um, reverse=True
    )
    return " ".join(b.upper() for b in ordered), (ordered[0], ordered[1], ordered[2])


def _colour(flux: Floats, rows: dict[str, int], *, wht: Floats | None = None) -> U8s:
    """Return F444W/F277W/F150W RGB, or an SNR-gated adaptive fallback when needed."""
    _, names = _select_adaptive_rgb(flux, rows, wht=wht)
    blank = np.zeros(flux.shape[1:], dtype=np.float64)
    rgb = np.dstack([
        flux[rows[b]].astype(np.float64) if b is not None and b in rows else blank
        for b in names
    ])
    peak = float(np.max(rgb[24:40, 24:40]))
    top = peak if peak > 0.0 else max(float(np.max(rgb)), 1e-6)
    return asinh_to_uint8(rgb, 0.0, top)


def _band_cells(sample: Sample) -> list[tuple[str, U8s]]:
    flux = np.nan_to_num(sample["flux"].numpy())
    wht, stream = sample["wht"].numpy().copy(), sample["stream_id"].numpy()
    # The 0.09-arcsec cut is 5.76 arcsec wide, so crop its middle third to 1.92 arcsec.
    for i in np.flatnonzero(stream >= NUM_CORE_STREAMS).tolist():
        for arr in (flux, wht):
            arr[i] = np.kron(arr[i], np.ones((3, 3), dtype=np.float32))[64:128, 64:128]
    rows = _band_rows(sample)
    _, names = _select_adaptive_rgb(flux, rows, wht=wht)
    # Three full filter names are wider than a panel, so only their numbers go on it.
    rgb_label = "RGB " + "/".join(b.strip("fwmnr") for b in names if b)
    cells: list[tuple[str, U8s]] = [(rgb_label, _colour(flux, rows, wht=wht))]
    for name, i in rows.items():
        snr = flux[i] * np.sqrt(np.maximum(wht[i], 0.0))
        # The floor keeps a band with no detection looking like noise.
        top = max(MIN_PEAK_SNR, float(snr[24:40, 24:40].max()))
        cells.append((name.upper(), asinh_to_uint8(snr, 0.0, top)))
    return cells


def _grid(n_panels: int) -> tuple[int, int]:
    """Return the columns and rows of the squarest sheet with no empty row."""
    cols = math.ceil(math.sqrt(n_panels))
    return cols, math.ceil(n_panels / cols)


def _sheet(sample: Sample, bands: list[str]) -> U8s:
    """Draw a colour panel and then each of `bands`, each 1.92 arcsec across."""
    colour, *singles = _band_cells(sample)
    have = dict(singles)
    cells: list[tuple[str, U8s | None]] = [colour, *((b, have.get(b)) for b in bands)]
    cols, rows = _grid(len(cells))
    sheet = Image.new("RGB", (cols * PANEL, rows * PANEL))
    draw = ImageDraw.Draw(sheet, "RGBA")
    for k, (label, cell) in enumerate(cells):
        x, y = (k % cols) * PANEL, (k // cols) * PANEL
        if cell is None:
            left = (PANEL - draw.textlength("No Data")) / 2
            draw.text((x + left, y + PANEL // 2 - 6), "No Data", fill="#a9b0bf")
        else:
            img = Image.fromarray(np.ascontiguousarray(cell[::-1]))
            sheet.paste(img.resize((PANEL, PANEL), Image.Resampling.NEAREST), (x, y))
        # Bare text disappears into bright noise, so each label has a dark backing.
        draw.rounded_rectangle(
            (x + 3, y + 3, x + 10 + draw.textlength(label), y + 17),
            3,
            fill=(7, 12, 22, 205),
        )
        draw.text((x + 7, y + 4), label, fill="#ffb347")
    # The viewer expects the lowest row first.
    return np.asarray(sheet, dtype=np.uint8)[::-1]


def _arm_coadd(
    flux: Floats, wht: Floats, rows: npt.NDArray[np.intp]
) -> tuple[Floats, Floats, npt.NDArray[np.bool_]] | None:
    if len(rows) == 0:
        return None
    f_sub = np.asarray(flux[rows], dtype=np.float64)
    w_sub = np.asarray(wht[rows], dtype=np.float64)
    ok = np.isfinite(f_sub) & np.isfinite(w_sub) & (w_sub > 0.0)
    den = np.sum(np.where(ok, w_sub, 0.0), axis=0)
    good = den > 0.0
    if not np.any(good):
        return None
    safe_den = np.maximum(den, 1e-30)
    num = np.sum(np.where(ok, f_sub * w_sub, 0.0), axis=0)
    return (
        np.where(good, num / safe_den, np.nan),
        np.where(good, 1.0 / safe_den, np.nan),
        good,
    )


def _arm_centroid_and_snr(
    flux: Floats, wht: Floats, rows: npt.NDArray[np.intp]
) -> tuple[float, float, float] | None:
    coadd = _arm_coadd(flux, wht, rows)
    if coadd is None:
        return None
    img, var, good = coadd
    rad = radius_grid(img.shape[0], img.shape[1])
    sky = good & (rad >= CHROM_SKY_IN_PX) & (rad <= CHROM_SKY_OUT_PX)
    ap = good & (rad <= CHROM_AP_PX)
    if not np.any(sky) or not np.any(ap):
        return None
    sub = img - float(np.median(img[sky]))
    snr = float(np.sum(sub[ap])) / math.sqrt(max(float(np.sum(var[ap])), 1e-30))
    pos = np.where(ap, np.maximum(sub, 0.0), 0.0)
    tot = float(np.sum(pos))
    if snr < CHROM_MIN_SNR or tot <= 0.0:
        return None
    return (
        float(
            np.sum(
                pos
                * (
                    np.arange(img.shape[1], dtype=np.float64) - (img.shape[1] - 1) / 2.0
                )[None, :]
            )
            / tot
        ),
        float(
            np.sum(
                pos
                * (
                    np.arange(img.shape[0], dtype=np.float64) - (img.shape[0] - 1) / 2.0
                )[:, None]
            )
            / tot
        ),
        snr,
    )


def chromatic_offset_mas(sample: Sample) -> tuple[float, bool]:
    """Measure SW-vs-LW core centroid shift (mas) and compact-blend flag."""
    flux = sample["flux"].numpy()
    wht = sample["wht"].numpy()
    stream = sample["stream_id"].numpy()
    lam = 2.0 * np.exp(sample["m_opt"].numpy()[:, 0].astype(np.float64))
    core = stream < NUM_CORE_STREAMS
    sw = _arm_centroid_and_snr(flux, wht, np.flatnonzero(core & (lam < SW_LW_SPLIT_UM)))
    lw = _arm_centroid_and_snr(
        flux, wht, np.flatnonzero(core & (lam >= SW_LW_SPLIT_UM))
    )
    if sw is None or lw is None:
        return math.nan, False
    dr_mas = math.hypot(sw[0] - lw[0], sw[1] - lw[1]) * (STAMP_PIX * 1000.0)
    sig_dr = math.hypot(
        CHROM_SW_FWHM_MAS / (_FWHM_TO_SIG * sw[2]),
        CHROM_LW_FWHM_MAS / (_FWHM_TO_SIG * lw[2]),
    )
    flagged = bool(dr_mas > max(CHROM_FLOOR_MAS, CHROM_SIG_MULT * sig_dr))
    return round(dr_mas, 2), flagged


def _is_det3(flux: float, err: float) -> bool:
    return (
        math.isfinite(flux) and math.isfinite(err) and err > 0.0 and flux >= 3.0 * err
    )


def _harmonised_miri_points(phot: Floats) -> tuple[list[list[float]], bool]:
    """Anchor MIRI onto 0.18-arcsec F444W, or emit wide-beam MIRI if NIRCam-dark."""
    if phot.shape[0] < len(SED_BANDS) + 2:
        return [], False
    f444_core = float(phot[_F444W_SED_COL, 0])
    has_core_444 = _is_det3(f444_core, float(phot[_F444W_SED_COL, 1]))
    pairs = (
        PHOT_MIRI_REF_PAIRS
        if phot.shape[0] >= len(PHOT_BANDS)
        else (PHOT_MIRI_REF_PAIRS[0],)
    )
    pts: list[list[float]] = []
    used_wide = False
    for ref_col, miri_col in pairs:
        f_m, e_m = float(phot[miri_col, 0]), float(phot[miri_col, 1])
        if not (math.isfinite(f_m) and math.isfinite(e_m) and e_m > 0.0):
            continue
        if has_core_444:
            f_ref, e_ref = float(phot[ref_col, 0]), float(phot[ref_col, 1])
            if not _is_det3(f_ref, e_ref):
                continue
            ratio = f444_core / f_ref
        else:
            ratio, used_wide = 1.0, True
        lam = float(PHOT_LAM_UM[miri_col])
        pts.append([round(lam, 5), round(f_m * ratio, 5), round(e_m * ratio, 5)])
    pts.sort(key=lambda row: row[0])
    return pts, used_wide


def _sed_summary_text(
    sed_ok: Floats,
    lam_ok: Floats,
    dlam_ok: Floats,
    *,
    used_wide_miri: bool,
) -> str:
    bf = analytical_sed_bayes_factors(
        sed_ok[None, :, 0],
        sed_ok[None, :, 1],
        lam_um=lam_ok,
        dlam_um=dlam_ok,
    )
    balm_pos = max(float(np.nan_to_num(bf["balmer_break"][0], nan=0.0)), 0.0)
    ln_b = {
        k: float(np.nan_to_num(bf[k][0], nan=-np.inf))
        - (balm_pos if k in ("oiii", "pop3_heii") else 0.0)
        for k in SED_NAMES
    }
    best = max(ln_b, key=lambda k: ln_b[k])
    wide_note = (
        " MIRI point(s) are unscaled wide-beam surface brightness."
        if used_wide_miri
        else ""
    )
    if ln_b[best] <= 0.0:
        return (
            "A smooth continuum fits its SED better than any class these bands "
            f"can test.{wide_note}"
        )
    return (
        f"Of the rare SED classes, {SED_NAMES[best]} fits best, with ln B "
        f"{ln_b[best]:.1f} against a smooth continuum.{wide_note}"
    )


def _sed(
    phot: Floats | None, *, hst_row: tuple[Floats, Floats] | None = None
) -> tuple[list[list[float]], str]:
    """Return (wavelength, flux, error) points and a sentence on the best class."""
    if phot is None:
        return [], "No matched-beam photometry was saved for this object."
    f_all, e_all, lam_all, dlam_all = merge_hst_with_jwst_sed(
        phot[: len(SED_BANDS), 0].astype(np.float64)[None, :],
        phot[: len(SED_BANDS), 1].astype(np.float64)[None, :],
        jwst_lam=SED_LAM_UM,
        jwst_dlam=SED_DLAM_UM,
        hst_flux=None
        if hst_row is None
        else np.asarray(hst_row[0], dtype=np.float64)[None, :],
        hst_err=None
        if hst_row is None
        else np.asarray(hst_row[1], dtype=np.float64)[None, :],
    )
    sed = np.column_stack([f_all[0], e_all[0]])
    ok = np.isfinite(sed).all(axis=1) & (sed[:, 1] > 0.0)
    points: list[list[float]] = (
        np.column_stack([lam_all[ok], sed[ok]]).round(5).tolist()
    )
    miri_pts, used_wide_miri = _harmonised_miri_points(phot.astype(np.float64))
    points.extend(miri_pts)
    if int(ok.sum()) < MIN_SED_BANDS:
        msg = (
            "Wide-beam MIRI surface brightness (NIRCam-dark; 4x-16x below "
            '0.18" core scale).'
            if used_wide_miri
            else "Too few bands were measured to test its SED."
        )
        return points, msg
    return points, _sed_summary_text(
        sed[ok], lam_all[ok], dlam_all[ok], used_wide_miri=used_wide_miri
    )


def lone_filter(points: list[list[float]]) -> float | None:
    """Return the wavelength of the one band that holds nearly all the light."""
    near = sorted((p for p in points if p[0] < MIRI_MIN_UM), key=lambda p: -p[1])
    miri_sees_it = any(p[1] >= 5.0 * p[2] for p in points if p[0] >= MIRI_MIN_UM)
    if len(near) <= 1 or miri_sees_it:
        return None
    lam, flux, err = near[0]
    hidden = max(max(p[1], 0.0) + 3.0 * p[2] for p in near[1:])
    return lam if flux >= max(10.0 * err, LONE_RATIO * hidden) else None


def _noisy_f444w_err(phot: dict[str, Floats]) -> float:
    """Return the F444W error that counts as unusually noisy in this field."""
    err = np.array([p[_F444W_SED_COL, 1] for p in phot.values()], dtype=np.float64)
    err = err[np.isfinite(err) & (err > 0.0)]
    return NOISY_RATIO * float(np.percentile(err, 10)) if err.size else math.inf


def _sed_marks(points: list[list[float]], noisy_err: float) -> str:
    """Note light that sits in one band alone, and F444W noise far above normal."""
    text, lam = "", lone_filter(points)
    if lam is not None:
        text = f" No other HST or NIRCam band reaches 5% of its {lam:.2f} um flux."
    f444w = float(SED_LAM_UM[_F444W_SED_COL])
    if any(
        math.isclose(p[0], f444w, abs_tol=1e-4)
        and p[1] < NOISY_MAX_FLUX
        and p[2] >= noisy_err
        for p in points
    ):
        text += " F444W is unusually noisy here."
    return text


def _row_entry(  # noqa: PLR0913 Explicit report, photometry, and optional HST sidecar.
    n: int,
    r: dict[str, Any],
    *,
    report: dict[str, Any],
    phot: dict[str, Floats],
    hst_map: dict[str, tuple[Floats, Floats]] | None = None,
    lanes: dict[str, str] = LANES,
) -> dict[str, Any]:
    ax1, ax2, ax3, ax4 = (float(v) for v in r["axes"])
    sid = str(r["sample_id"])
    points, text = _sed(
        phot.get(sid), hst_row=None if hst_map is None else hst_map.get(sid)
    )
    why = "The artefact gate took this object out of the ranking."
    lane_str = str(r.get("lane", ""))
    if "lane" in r:
        denom = (
            max(int(report["n_blind"]), 1)
            if bool(r["quarantine"])
            else max(int(report["n_blind"]) - int(report.get("quarantined", 0)), 1)
        )
        why = (
            f"This is {lanes.get(lane_str, f'a pick from {lane_str}')}, and number "
            f"{int(r['combined_rank']):,} of {denom:,} by combined score."
        )
    if report.get("ax3_gallery", "none") != "none":
        text += f" Its NIRSpec surprise is {ax3:.1f}, which the score leaves out."
    return {
        "id": sid,
        "field": str(r["field"]),
        "lane": lane_str,
        "ra": float(r["ra_deg"]),
        "dec": float(r["dec_deg"]),
        "half": HALF,
        "rank": n + 1,
        "tile": n,
        "score": float(r["combined"]),
        "axis_E1_embedding": ax1,
        "axis_E1_patch": float(r["ax_patch"]),
        "axis_E3_residual": ax2,
        "axis_E4_tension": ax4,
        "artefact": float(r["rho_art"]),
        "flagged": bool(r["quarantine"]),
        "sed": json.dumps(points),
        "description": f"{why} {text}",
    }


def _load_band_phot_map(npz_path: Path) -> dict[str, Floats]:
    if not npz_path.is_file():
        return {}
    with np.load(npz_path, allow_pickle=False) as z:
        if "band_phot" not in z.files:
            return {}
        return dict(
            zip(
                [str(v) for v in z["sample_id"].tolist()],
                z["band_phot"],
                strict=True,
            )
        )


def _load_hst_map(
    hst_path: Path | None, sample_ids: list[str]
) -> dict[str, tuple[Floats, Floats]]:
    if hst_path is None:
        return {}
    if not hst_path.is_file():
        msg = f"HST sidecar file not found: {hst_path}"
        raise SystemExit(msg)
    if not sample_ids:
        return {}
    flx, err, has = load_hst_sidecar(hst_path, sample_ids)
    return {sid: (flx[i], err[i]) for i, sid in enumerate(sample_ids) if bool(has[i])}


def _nanmean_seeds(z_arr: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float64]:
    arr = np.asarray(z_arr, dtype=np.float64)
    ok = np.isfinite(arr)
    if bool(ok.all()):
        mean = np.asarray(arr.mean(axis=0), dtype=np.float64)
    else:
        cnt = np.sum(ok, axis=0)
        tot = np.sum(np.where(ok, arr, 0.0), axis=0)
        mean = np.asarray(
            np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan), dtype=np.float64
        )
    # Averaging imperfectly correlated seed z-scores shrinks variance. Rank-normalise
    # seed-dependent rows (0..2) with rank / (n + 1), as _rank_gauss_by_group does for
    # each seed, so one-seed and multi-seed runs show -log10 p on the same scale.
    if arr.ndim == 3 and arr.shape[0] > 1 and mean.shape[1] >= 2:  # noqa: PLR2004 Multi-seed cube.
        for row_idx in range(min(3, mean.shape[0])):
            fin = np.isfinite(mean[row_idx])
            n_fin = int(np.sum(fin))
            if n_fin >= 2:  # noqa: PLR2004 Need spread to rank-normalise.
                ranks = rankdata(mean[row_idx, fin], method="average")
                mean[row_idx, fin] = ndtri(ranks / (n_fin + 1.0))
    return mean


def _nanmax_pair(a: float, b: float) -> float:
    fa, fb = float(a), float(b)
    if math.isnan(fa):
        return fb
    if math.isnan(fb):
        return fa
    return max(fa, fb)


def _gauss_z_to_neg_log10_p(val: float) -> float:
    if not math.isfinite(val):
        return math.nan
    return float(-log_ndtr(-val) / math.log(10.0))


def _ensemble_row(  # noqa: PLR0913 Explicit ensemble, phot, and HST inputs.
    n: int,
    i: int,
    lane: str | None,
    *,
    ens: dict[str, Any],
    phot: dict[str, Floats],
    hst_map: dict[str, tuple[Floats, Floats]] | None = None,
) -> dict[str, Any]:
    z_m = ens["z_mean"]
    ax4_z = (
        float(z_m[5, i])
        if ens.get("is_v7")
        else _nanmax_pair(float(z_m[5, i]), float(z_m[6, i]))
    )
    axes = [
        _gauss_z_to_neg_log10_p(_nanmax_pair(float(z_m[0, i]), float(z_m[1, i]))),
        _gauss_z_to_neg_log10_p(float(z_m[3, i])),
        _gauss_z_to_neg_log10_p(float(z_m[4, i])),
        _gauss_z_to_neg_log10_p(ax4_z),
    ]
    rec: dict[str, Any] = {
        "sample_id": ens["ids"][i],
        "field": ens["fields"][i],
        "ra_deg": float(ens["ra"][i]),
        "dec_deg": float(ens["dec"][i]),
        "combined": float(ens["comb"][i]),
        "combined_rank": int(ens["ranks"][i]),
        "axes": axes,
        "ax_patch": _gauss_z_to_neg_log10_p(float(z_m[2, i])),
        "rho_art": float(ens["rho"][i]),
        "quarantine": bool(ens["quar"][i]),
    }
    if lane is not None:
        rec["lane"] = lane
    entry = _row_entry(
        n, rec, report=ens["report"], phot=phot, hst_map=hst_map, lanes=ENSEMBLE_LANES
    )
    q_seeds = ens.get("quar_seeds")
    if q_seeds is not None and bool(q_seeds[:, i].any()) and not bool(ens["quar"][i]):
        entry["description"] += " One backbone seed flagged this object as an artefact."
    noisy_err = ens.get("noisy_err")
    if noisy_err is not None:
        entry["description"] += _sed_marks(json.loads(entry["sed"]), noisy_err)
    return entry


def _ensemble_items(
    q: pd.DataFrame,
    ens: dict[str, Any],
    *,
    subqueues: set[str] | None,
) -> list[tuple[int, str | None]]:
    ids = ens["ids"]
    idxs = [int(v) for v in q["index"].tolist()]
    if "sample_id" in q.columns:
        for idx, qid in zip(
            idxs, [str(v) for v in q["sample_id"].tolist()], strict=True
        ):
            if idx < 0 or idx >= len(ids) or ids[idx] != qid:
                msg = (
                    f"ensemble_queue.csv row index {idx} ({qid}) does not match "
                    "ensemble_scores.npz. Rerun the ensemble before viewing."
                )
                raise SystemExit(msg)
    items: list[tuple[int, str | None]] = [
        (idx, str(lane)) for idx, lane in zip(idxs, q["lane"].tolist(), strict=True)
    ]
    if subqueues is not None:
        return [(idx, lane) for idx, lane in items if lane in subqueues]
    seen = set(idxs)
    flagged = np.flatnonzero(ens["quar"])
    flagged = flagged[np.argsort(ens["ranks"][flagged], kind="stable")]
    items.extend(
        [(int(i), None) for i in flagged.tolist() if int(i) not in seen][
            :FLAGGED_PREVIEW
        ]
    )
    return items


def _ensemble_listing(
    work_dir: Path,
    *,
    subqueues: set[str] | None = None,
    hst_sidecar: Path | None = None,
) -> pd.DataFrame:
    q = pd.read_csv(work_dir / "ensemble_queue.csv")
    with np.load(work_dir / "ensemble_scores.npz", allow_pickle=False) as z:
        quar = z["quarantine"].astype(np.bool_)
        ids = [str(v) for v in z["sample_id"].tolist()]
        ens: dict[str, Any] = {
            "ids": ids,
            "fields": [str(v) for v in z["field"].tolist()],
            "ra": z["ra_deg"].astype(np.float64),
            "dec": z["dec_deg"].astype(np.float64),
            "comb": z["combined"].astype(np.float64),
            "ranks": z["rank"].astype(np.int64),
            "rho": (
                z["veto_proba"] if "veto_proba" in z.files else z["rho_art"]
            ).astype(np.float64),
            "quar": quar,
            "quar_seeds": (
                z["quarantine_seeds"].astype(np.bool_)
                if "quarantine_seeds" in z.files
                else None
            ),
            "z_mean": _nanmean_seeds(z["z"]),
            "is_v7": "veto_proba" in z.files,
            "report": {
                "n_blind": len(ids),
                "quarantined": int(np.sum(quar)),
                "ax3_gallery": "none",
            },
        }
    phot = _load_band_phot_map(work_dir / "queue_band_phot.npz") or _load_band_phot_map(
        work_dir / "score_s0" / "blind_scores.npz"
    )
    # Canaries are too faint to earn the one-band mark, so a blind list shows no marks.
    if (work_dir / "i4_injection_audit.json").is_file():
        ens["noisy_err"] = _noisy_f444w_err(phot)
    items = _ensemble_items(q, ens, subqueues=subqueues)
    hst_map = _load_hst_map(hst_sidecar, [ids[idx] for idx, _ in items])
    return pd.DataFrame([
        _ensemble_row(n, idx, lane, ens=ens, phot=phot, hst_map=hst_map)
        for n, (idx, lane) in enumerate(items)
    ])


def _listing(
    work_dir: Path,
    *,
    subqueues: set[str] | None = None,
    hst_sidecar: Path | None = None,
) -> pd.DataFrame:
    if (work_dir / "ensemble_scores.npz").is_file() and (
        work_dir / "ensemble_queue.csv"
    ).is_file():
        return _ensemble_listing(work_dir, subqueues=subqueues, hst_sidecar=hst_sidecar)
    report = json.loads(
        (work_dir / "blind_discovery_report.json").read_text(encoding="utf-8")
    )
    phot = _load_band_phot_map(work_dir / "blind_scores.npz")
    listed = [*report.get("top200_shortlist", []), *report.get("flagged_objects", [])]
    if subqueues is not None:
        listed = [r for r in listed if str(r.get("lane", "")) in subqueues]
    hst_map = _load_hst_map(hst_sidecar, [str(r["sample_id"]) for r in listed])
    return pd.DataFrame([
        _row_entry(n, r, report=report, phot=phot, hst_map=hst_map)
        for n, r in enumerate(listed)
    ])


def _moved_ids(
    keys: list[str],
    a: dict[str, tuple[float, float]],
    b: dict[str, tuple[float, float]],
) -> list[str]:
    if not keys:
        return []
    c0 = SkyCoord([a[k][0] for k in keys], [a[k][1] for k in keys], unit="deg")
    c1 = SkyCoord([b[k][0] for k in keys], [b[k][1] for k in keys], unit="deg")
    seps = np.asarray(c0.separation(c1).arcsec, dtype=np.float64).tolist()
    return [k for k, sep in zip(keys, seps, strict=True) if float(sep) > MATCH_ARCSEC]


def _verify_loaded_samples(
    out: dict[str, Sample],
    got_sky: dict[str, tuple[float, float]],
    expected: dict[str, tuple[float, float]],
    *,
    source_label: Path,
) -> dict[str, Sample]:
    missing = set(expected) - set(out)
    if missing:
        msg = f"{len(missing)} listed objects are missing from {source_label}."
        raise SystemExit(msg)
    moved = _moved_ids(sorted(expected), expected, got_sky)
    if moved:
        sample = ", ".join(moved[:5])
        msg = (
            f"{len(moved)} listed object(s) ({sample}) do not match the sky positions "
            f"in {source_label}. Pass the blind manifest that produced this report."
        )
        raise SystemExit(msg)
    return out


def _collect_tar_samples(
    tar_path: Path,
    expected: dict[str, tuple[float, float]],
    *,
    out: dict[str, Sample],
    got_sky: dict[str, tuple[float, float]],
) -> None:
    for name, raw in iter_tar_npz(
        tar_path, keep=lambda n: n.removesuffix(".npz") in expected
    ):
        sid = name.removesuffix(".npz")
        with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
            got_sky[sid] = (float(npz["ra_deg"]), float(npz["dec_deg"]))
        out[sid] = unpack_sample_dict(raw, d4_k=0)


def _samples_from_tar(
    tar_path: Path, expected: dict[str, tuple[float, float]]
) -> dict[str, Sample]:
    out: dict[str, Sample] = {}
    got_sky: dict[str, tuple[float, float]] = {}
    _collect_tar_samples(tar_path, expected, out=out, got_sky=got_sky)
    return _verify_loaded_samples(out, got_sky, expected, source_label=tar_path)


def _samples(
    manifest: Path, expected: dict[str, tuple[float, float]], fifo: Path
) -> dict[str, Sample]:
    raw_man = json.loads(manifest.read_bytes())
    urls: list[str] = [*raw_man.get("train", []), *raw_man.get("val", [])]
    pairs = [(f"{i:04d}.tar", u) for i, u in enumerate(urls)]
    out: dict[str, Sample] = {}
    got_sky: dict[str, tuple[float, float]] = {}
    try:
        with closing(stream_shards_fifo(pairs, fifo_dir=fifo, max_slots=2)) as stream:
            for tar_path in stream:
                _collect_tar_samples(tar_path, expected, out=out, got_sky=got_sky)
                if len(out) == len(expected):
                    break
    finally:
        shutil.rmtree(fifo, ignore_errors=True)
    return _verify_loaded_samples(out, got_sky, expected, source_label=manifest)


def _export_queue_band_phot(
    score_s0_npz: Path, keep_sids: set[str], out_dir: Path
) -> None:
    if not score_s0_npz.is_file():
        return
    with np.load(score_s0_npz, allow_pickle=False) as z:
        if "band_phot" not in z.files:
            return
        sids = [str(v) for v in z["sample_id"].tolist()]
        keep_idx = np.array(
            [i for i, s in enumerate(sids) if s in keep_sids], dtype=np.intp
        )
        if len(keep_idx) == 0:
            return
        with (
            written(out_dir / "queue_band_phot.npz") as tmp_phot,
            tmp_phot.open("wb") as fh,
        ):
            np.savez_compressed(
                fh,
                sample_id=np.array([sids[i] for i in keep_idx.tolist()], dtype=np.str_),
                band_phot=np.asarray(z["band_phot"][keep_idx], dtype=np.float32),
            )


def _export_queue_hst_sidecar(
    hst_sidecar: Path | None, keep_sids: set[str], out_dir: Path
) -> None:
    if hst_sidecar is None or not hst_sidecar.is_file() or not keep_sids:
        return
    with np.load(hst_sidecar, allow_pickle=False) as z:
        sids = [str(v) for v in z["sample_id"].tolist()]
        keep_idx = np.array(
            [i for i, s in enumerate(sids) if s in keep_sids], dtype=np.intp
        )
        if len(keep_idx) == 0:
            return
        payload: dict[str, Any] = {
            "sample_id": np.array([sids[i] for i in keep_idx.tolist()], dtype=np.str_),
            "hst_bands": (
                np.asarray(z["hst_bands"], dtype=np.str_)
                if "hst_bands" in z.files
                else np.array(HST_BANDS, dtype=np.str_)
            ),
            "hst_flux": np.asarray(z["hst_flux"][keep_idx], dtype=np.float32),
            "hst_err": np.asarray(z["hst_err"][keep_idx], dtype=np.float32),
            "has_hst": np.asarray(z["has_hst"][keep_idx], dtype=np.bool_),
            "unit_pix_arcsec": (
                np.asarray(z["unit_pix_arcsec"], dtype=np.float32)
                if "unit_pix_arcsec" in z.files
                else np.float32(HST_DST_PIX_ARCSEC)
            ),
            "noise_inflated": (
                np.asarray(z["noise_inflated"], dtype=np.bool_)
                if "noise_inflated" in z.files
                else np.array(0, dtype=np.bool_)
            ),
        }
    with (
        written(out_dir / "queue_hst_sidecar.npz") as tmp_hst,
        tmp_hst.open("wb") as fh,
    ):
        np.savez_compressed(fh, **payload)


def _prune_urls_by_phys_cache(
    urls: list[str],
    *,
    manifest_path: Path,
    phys_cache_dir: Path | None,
    keep_sids: set[str],
) -> list[str]:
    """Prune tars fail-open: skip only when a cached phys shard has zero hits."""
    if phys_cache_dir is None or not phys_cache_dir.is_dir() or not urls:
        return urls
    digests = read_shard_digests(manifest_path)
    cand_lists = [
        phys_shard_cache_paths(
            urls,
            phys_cache_dir,
            compute_e3c=False,
            e3c_v7=v7_flag,
            ac_digest="none",
            shard_digests=digests,
        )
        for v7_flag in (True, False)
    ]
    kept: list[str] = []
    for idx, url in enumerate(urls):
        hit_path = next(
            (p_list[idx] for p_list in cand_lists if p_list[idx].is_file()), None
        )
        if hit_path is None:
            kept.append(url)
            continue
        try:
            with np.load(hit_path, allow_pickle=False) as z:
                sids = (
                    {str(v) for v in z["sample_id"].tolist()}
                    if "sample_id" in z.files
                    else {str(v) for v in z["sample_ids"].tolist()}
                )
        except (OSError, ValueError, KeyError):
            kept.append(url)
            continue
        if sids & keep_sids:
            kept.append(url)
    return kept


def export_queue_viewer_bundle(  # noqa: PLR0913 Explicit export paths and cache pruning options.
    manifest_path: Path,
    score_s0_npz: Path,
    *,
    keep_sids: set[str],
    out_dir: Path,
    hst_sidecar: Path | None = None,
    phys_cache_dir: Path | None = None,
) -> dict[str, tuple[float, bool]]:
    """Export atomic `queue_stamps.tar`, `queue_band_phot.npz`, and HST sidecar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chrom: dict[str, tuple[float, bool]] = {}
    written_sids: set[str] = set()
    raw_man = json.loads(manifest_path.read_bytes())
    all_urls: list[str] = [
        *raw_man.get("train", []),
        *raw_man.get("val", []),
    ]
    urls = _prune_urls_by_phys_cache(
        all_urls,
        manifest_path=manifest_path,
        phys_cache_dir=phys_cache_dir,
        keep_sids=keep_sids,
    )
    fifo_dir = out_dir / "fifo_qexp"
    try:
        with (
            written(out_dir / "queue_stamps.tar") as tmp_tar,
            tarfile.open(tmp_tar, "w") as tf_out,
            closing(
                stream_shards_fifo(
                    [(f"qexp_{i:04d}.tar", u) for i, u in enumerate(urls)],
                    fifo_dir=fifo_dir,
                    max_slots=2,
                )
            ) as stream,
        ):
            for tar_p in stream:
                for name, raw in iter_tar_npz(
                    tar_p,
                    keep=lambda n: (
                        (s := n.removesuffix(".npz")) in keep_sids
                        and s not in written_sids
                    ),
                ):
                    sid = name.removesuffix(".npz")
                    info = tarfile.TarInfo(name=f"{sid}.npz")
                    info.size = len(raw)
                    tf_out.addfile(info, io.BytesIO(raw))
                    written_sids.add(sid)
                    try:
                        chrom[sid] = chromatic_offset_mas(
                            unpack_sample_dict(raw, d4_k=0)
                        )
                    except (KeyError, ValueError, RuntimeError):
                        chrom[sid] = (math.nan, False)
                if len(written_sids) >= len(keep_sids):
                    break
            _assert_all_sids_written(keep_sids, written_sids)
    finally:
        shutil.rmtree(fifo_dir, ignore_errors=True)
    _export_queue_band_phot(score_s0_npz, keep_sids, out_dir)
    _export_queue_hst_sidecar(hst_sidecar, keep_sids, out_dir)
    return chrom


def _assert_all_sids_written(keep_sids: set[str], written_sids: set[str]) -> None:
    missing = sorted(keep_sids - written_sids)
    if missing:
        msg = (
            f"queue_stamps.tar export missed {len(missing)} of "
            f"{len(keep_sids)} keep_sids (e.g. {', '.join(missing[:5])})."
        )
        raise RuntimeError(msg)


def _load_contact_sheet_samples(
    manifest_path: Path,
    want: set[str],
    *,
    queue_tar: Path | None,
    fifo_dir: Path,
) -> dict[str, Sample]:
    found: dict[str, Sample] = {}
    if queue_tar is not None and queue_tar.is_file():
        for name, raw in iter_tar_npz(
            queue_tar, keep=lambda n: n.removesuffix(".npz") in want
        ):
            found[name.removesuffix(".npz")] = unpack_sample_dict(raw, d4_k=0)
            if len(found) >= len(want):
                return found
    if len(found) >= len(want) or not manifest_path.is_file():
        return found
    raw_man = json.loads(manifest_path.read_bytes())
    urls: list[str] = [*raw_man.get("train", []), *raw_man.get("val", [])]
    try:
        with closing(
            stream_shards_fifo(
                [(f"cs_{i:04d}.tar", u) for i, u in enumerate(urls)],
                fifo_dir=fifo_dir,
                max_slots=2,
            )
        ) as stream:
            for tar_p in stream:
                for name, raw in iter_tar_npz(
                    tar_p,
                    keep=lambda n: (
                        (s := n.removesuffix(".npz")) in want and s not in found
                    ),
                ):
                    found[name.removesuffix(".npz")] = unpack_sample_dict(raw, d4_k=0)
                if len(found) >= len(want):
                    break
    finally:
        shutil.rmtree(fifo_dir, ignore_errors=True)
    return found


def render_contact_sheet(  # noqa: PLR0913 Explicit contact-sheet rendering inputs.
    manifest_path: Path,
    top_ids: list[str],
    *,
    titles: list[str],
    out_png: Path,
    queue_tar: Path | None = None,
    cols: int = 5,
) -> Path:
    """Render an atomic multi-band RGB contact sheet PNG from queue tar or manifest."""
    found = _load_contact_sheet_samples(
        manifest_path,
        set(top_ids),
        queue_tar=queue_tar,
        fifo_dir=out_png.parent / "fifo_cs",
    )
    title_h = 20
    n_cols = max(1, int(cols))
    n_rows = max(1, (len(top_ids) + n_cols - 1) // n_cols)
    sheet = Image.new(
        "RGB", (n_cols * PANEL, n_rows * (PANEL + title_h)), color=(18, 20, 26)
    )
    draw = ImageDraw.Draw(sheet)
    for idx, (sid, ttl) in enumerate(zip(top_ids, titles, strict=True)):
        x0, y0 = (idx % n_cols) * PANEL, (idx // n_cols) * (PANEL + title_h)
        if (samp := found.get(sid)) is not None:
            tile = Image.fromarray(
                np.ascontiguousarray(_band_cells(samp)[0][1][::-1])
            ).resize((PANEL, PANEL), Image.Resampling.NEAREST)
            sheet.paste(tile, (x0, y0 + title_h))
        draw.text((x0 + 3, y0 + 3), str(ttl)[:22], fill="#f0c060")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with written(out_png) as tmp:
        sheet.save(tmp, format="PNG")
    return out_png


def _redshifts(t: pd.DataFrame, path: Path) -> npt.NDArray[np.float64]:
    cat = pd.read_csv(path)
    ra_c = pd.to_numeric(cat["ra"], errors="coerce").to_numpy(dtype=np.float64)
    dec_c = pd.to_numeric(cat["dec"], errors="coerce").to_numpy(dtype=np.float64)
    z_c = pd.to_numeric(cat["z_phot"], errors="coerce").to_numpy(dtype=np.float64)
    ok = np.isfinite(ra_c) & np.isfinite(dec_c) & np.isfinite(z_c)
    if not np.any(ok):
        return np.full(len(t), np.nan, dtype=np.float64)
    sky = SkyCoord(ra_c[ok], dec_c[ok], unit="deg")
    here = SkyCoord(t["ra"].to_numpy(), t["dec"].to_numpy(), unit="deg")
    near, sep, _ = here.match_to_catalog_sky(sky)
    z = z_c[ok][near]
    sep_as = np.asarray(sep.arcsec, dtype=np.float64)
    return np.asarray(
        np.where((sep_as < MATCH_ARCSEC) & (z > 0.0), z, np.nan), dtype=np.float64
    )


def _write_field(folder: Path, t: pd.DataFrame) -> None:
    # ponytail: shards keep no WCS or preview, so the locator is blank and the
    # compass assumes north is up. Store both in harvest if a mosaic is rotated.
    ra_deg = t["ra"].to_numpy(dtype=np.float64)
    unwrapped = ra_deg[0] + ((ra_deg - ra_deg[0] + 180.0) % 360.0) - 180.0
    ra0 = float(np.median(unwrapped)) % 360.0
    dec0 = float(t["dec"].median())
    dra = ((ra_deg - ra0 + 180.0) % 360.0) - 180.0
    dx = dra * math.cos(math.radians(dec0))
    dy = t["dec"].to_numpy(dtype=np.float64) - dec0
    reach = float(np.hypot(dx, dy).max()) * 3600.0
    n, deg = 2 * int(reach / STAMP_PIX) + 400, STAMP_PIX / 3600.0
    wcs = {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": n / 2.0,
        "CRPIX2": n / 2.0,
        "CRVAL1": ra0,
        "CRVAL2": dec0,
        "CD1_1": -deg,
        "CD1_2": 0.0,
        "CD2_1": 0.0,
        "CD2_2": deg,
    }
    meta = {"shape": [n, n], "filters": [], "pixel_scale_arcsec": STAMP_PIX, "wcs": wcs}
    folder.mkdir(parents=True, exist_ok=True)
    with written(folder / "field.json") as tmp_json:
        tmp_json.write_text(json.dumps(meta), encoding="utf-8")
    with written(folder / "field.png") as tmp_png:
        Image.new("RGB", (64, 64)).save(tmp_png, format="PNG")


def _sky_map(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    return {
        sid: (ra, dec)
        for sid, ra, dec in zip(
            df["id"].astype(str).tolist(),
            df["ra"].to_numpy(dtype=np.float64).tolist(),
            df["dec"].to_numpy(dtype=np.float64).tolist(),
            strict=True,
        )
    }


VERDICT_SKY_FILE = "verdict_sky.json"


def _load_verdict_sky(out: Path) -> dict[str, tuple[float, float]]:
    path = out / VERDICT_SKY_FILE
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        msg = (
            f"Cannot read {path}: {exc}. Move verdicts.csv and {VERDICT_SKY_FILE} "
            "aside or use a new folder."
        )
        raise SystemExit(msg) from None
    if not isinstance(raw, dict):
        msg = f"Invalid {path}: expected a JSON object."
        raise SystemExit(msg)
    out_sky: dict[str, tuple[float, float]] = {}
    for k, v in raw.items():
        if isinstance(v, list):
            try:
                ra_v, dec_v = v
                ra, dec = float(ra_v), float(dec_v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(ra) and math.isfinite(dec):
                out_sky[str(k)] = (ra, dec)
    return out_sky


def _check_verdicts(out: Path, t: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Refuse a rerun if any saved verdict would attach to a different sky object."""
    if not (out / "verdicts.csv").is_file():
        return {}
    keys = set(read_verdicts(out))
    if not keys:
        return {}
    old_csv = out / "rank.csv"
    old_sky = _load_verdict_sky(out)
    if old_csv.is_file():
        old_sky.update(_sky_map(pd.read_csv(old_csv, usecols=["id", "ra", "dec"])))
    elif not old_sky:
        msg = (
            f"{out} has {len(keys)} verdict(s) but no earlier rank.csv to check them "
            "against. Move verdicts.csv aside or use a new folder."
        )
        raise SystemExit(msg)
    new_sky = _sky_map(t)
    hit = sorted(keys & set(new_sky))
    if hit:
        bad = [k for k in hit if k not in old_sky]
        bad.extend(_moved_ids([k for k in hit if k in old_sky], old_sky, new_sky))
        if bad:
            sample = ", ".join(bad[:5])
            msg = (
                f"Rerunning into {out} would shift {len(bad)} verdicted object(s) "
                f"({sample}). Move verdicts.csv aside or use a new folder."
            )
            raise SystemExit(msg)
    return {k: old_sky[k] for k in keys if k in old_sky}


def _clean_text_val(val: Any) -> str:  # noqa: ANN401 Heterogeneous JSON/CSV cell.
    if val is None or isinstance(val, (dict, list)):
        return ""
    if isinstance(val, float) and not math.isfinite(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in {"", "nan", "none", "null"} else s


def _format_mw_item(item: Any) -> str:  # noqa: ANN401 Heterogeneous JSON entry.
    if not isinstance(item, dict):
        return _clean_text_val(item)
    cat = _clean_text_val(item.get("catalog") or item.get("table"))
    if not cat:
        return ""
    sep = item.get("sep_arcsec")
    if isinstance(sep, (int, float)) and math.isfinite(float(sep)):
        return f'{cat} ({float(sep):.2f}")'
    return cat


def _format_mw_summary(raw_mw: Any, raw_p: Any) -> str:  # noqa: ANN401 JSON/CSV cell.
    if isinstance(raw_mw, list):
        mw_txt = ", ".join(p for item in raw_mw[:3] if (p := _format_mw_item(item)))
    else:
        txt = _clean_text_val(raw_mw)
        mw_txt = "" if txt.startswith(("{", "[")) else txt
    if not mw_txt:
        return ""
    try:
        p_val = float(raw_p)
        if math.isfinite(p_val):
            return f"MW: {mw_txt} (p_chance={p_val:.2g})"
    except (TypeError, ValueError):
        pass
    return f"MW: {mw_txt}"


def _is_truthy(val: Any) -> bool:  # noqa: ANN401 JSON/CSV cell.
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        return math.isfinite(fval) and fval != 0.0
    return str(val).strip().lower() in TRUTHY


def _format_triage_desc(row: Mapping[str, Any]) -> str:
    segs: list[str] = []
    status = _clean_text_val(row.get("triage_status"))
    if status:
        cat = _clean_text_val(row.get("triage_catalog"))
        mid = _clean_text_val(row.get("triage_match_id"))
        detail = f"{status} ({cat} {mid})".strip() if (cat or mid) else status
        segs.append(f"Triage: {detail}")
    if _is_truthy(row.get("has_wfss_coverage")):
        wfss = _clean_text_val(
            _format_triage_cell("wfss_obs_ids", row.get("wfss_obs_ids"))
        )
        segs.append(f"WFSS: {wfss}" if wfss else "WFSS: covered")
    mw_seg = _format_mw_summary(row.get("mw_matches"), row.get("mw_best_p_chance"))
    if mw_seg:
        segs.append(mw_seg)
    l2_st = _clean_text_val(row.get("l2_status")) or "not run"
    l2_r = _clean_text_val(row.get("l2_reason"))
    segs.append(f"L2: {l2_st} ({l2_r})" if l2_r else f"L2: {l2_st}")
    chrom = row.get("chromatic_offset_mas")
    if isinstance(chrom, (int, float, str)):
        try:
            c_val = float(chrom)
            if math.isfinite(c_val):
                flag_s = (
                    " blend-flag" if _is_truthy(row.get("chromatic_blend_flag")) else ""
                )
                segs.append(f"Chromatic: {c_val:.1f} mas{flag_s}")
        except ValueError:
            pass
    return " | ".join(segs)


def _load_l2_lookup(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    rows = raw.get("results", raw) if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        return {}
    lut: dict[str, dict[str, Any]] = {}
    for rec in rows:
        if not isinstance(rec, dict):
            continue
        sid = _clean_text_val(rec.get("sample_id") or rec.get("id"))
        if not sid:
            continue
        lut[sid] = {
            "l2_status": _clean_text_val(
                rec.get("l2_status") or rec.get("verdict") or rec.get("status")
            ),
            "l2_reason": _clean_text_val(
                rec.get("l2_reason")
                or rec.get("reason")
                or _format_triage_cell("l2_reason", rec.get("reasons"))
            ),
            "l2_n_dithers": rec.get(
                "l2_n_dithers", rec.get("n_dithers", rec.get("n_exp", ""))
            ),
        }
    return lut


def _load_triage_lookup(
    path: Path | None, l2_path: Path | None
) -> dict[str, dict[str, Any]]:
    lut: dict[str, dict[str, Any]] = {}
    if path is not None and path.is_file():
        if path.suffix.lower() == ".json":
            raw_rows = cast(
                "list[dict[str, Any]]", json.loads(path.read_text(encoding="utf-8"))
            )
        else:
            raw_rows = [
                {str(k): v for k, v in rec.items()}
                for rec in pd.read_csv(path).to_dict(orient="records")
            ]
        lut = {str(r["sample_id"]): dict(r) for r in raw_rows if "sample_id" in r}
    if l2_path is not None and l2_path.is_file():
        for sid, l2_rec in _load_l2_lookup(l2_path).items():
            lut.setdefault(sid, {}).update({k: v for k, v in l2_rec.items() if v != ""})
    return lut


def _format_triage_cell(col: str, val: Any) -> Any:  # noqa: ANN401 Heterogeneous cell.
    if not isinstance(val, list):
        return val
    if col == "mw_matches":
        return _format_mw_summary(val, None).removeprefix("MW: ")
    return ",".join(_clean_text_val(x) for x in val if _clean_text_val(x))


def _merge_triage(
    t: pd.DataFrame,
    path: Path | None,
    *,
    l2_path: Path | None = None,
) -> pd.DataFrame:
    """Attach optional triage/MW/L2 columns and synthesise clean card descriptions."""
    lut = _load_triage_lookup(path, l2_path)
    if not lut:
        return t
    out = t.copy()
    id_list = out["id"].astype(str).tolist()
    for col in _TRIAGE_COLS:
        out[col] = [
            _format_triage_cell(col, lut.get(sid, {}).get(col, "")) for sid in id_list
        ]
    if "description" in out.columns:
        out["description"] = [
            f"{base} {extra}".strip()
            if (extra := _format_triage_desc(lut.get(sid, {})))
            else base
            for sid, base in zip(
                id_list, out["description"].astype(str).tolist(), strict=True
            )
        ]
    return out


def _parse_view_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m jwst_peculiar.tierb.view_run")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--blind-manifest", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--redshifts", type=Path, help="CSV with ra, dec, and z_phot")
    p.add_argument("--triage", type=Path, help="CSV or JSON from discovery_triage.py")
    p.add_argument(
        "--subqueue",
        type=str,
        default=None,
        help="Comma-separated sub-queue lane(s) to render (e.g. Q6_unimagined_ood)",
    )
    p.add_argument(
        "--hst-sidecar",
        type=Path,
        default=None,
        help="Optional HST sidecar .npz to include scaled optical points on SED plots",
    )
    p.add_argument(
        "--serve",
        action="store_true",
        help="Launch the interactive web viewer on --out immediately after building",
    )
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", dest="browser", action="store_false")
    return p.parse_args(argv)


def _load_view_samples(
    a: argparse.Namespace, expected: dict[str, tuple[float, float]]
) -> dict[str, Sample]:
    if a.blind_manifest is not None:
        return _samples(a.blind_manifest, expected, a.work_dir / "fifo_view")
    local_tar = a.work_dir / "queue_stamps.tar"
    if local_tar.is_file():
        return _samples_from_tar(local_tar, expected)
    msg = f"Pass --blind-manifest or provide {local_tar}."
    raise SystemExit(msg)


def _auto_companion_paths(
    work_dir: Path, a: argparse.Namespace
) -> tuple[Path | None, Path | None, Path | None]:
    hst_p = a.hst_sidecar
    if hst_p is None and (cand_h := work_dir / "queue_hst_sidecar.npz").is_file():
        hst_p = cand_h
    triage_p = a.triage
    if triage_p is None:
        for cand_t in (
            work_dir / "triage" / "triage_enriched.json",
            work_dir / "triage_enriched.json",
        ):
            if cand_t.is_file():
                triage_p = cand_t
                break
    l2_p = (
        cand_l2
        if (cand_l2 := work_dir / "l2_dither_forensics.json").is_file()
        else None
    )
    return hst_p, triage_p, l2_p


def _serve_view_dir(out: Path, *, port: int, browser: bool) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = Config(name=out.resolve().name, out=out, pattern="{field}_{band}.fits")
    bundle = ObjectBundle(cfg, out / "rank.csv", writable=True)
    try:
        serve(bundle, port=port, browser=browser)
    finally:
        bundle.close()


def _write_view_bundle(
    out: Path,
    t: pd.DataFrame,
    *,
    got: dict[str, Sample],
    kept_sky: dict[str, tuple[float, float]],
) -> None:
    ids = [str(v) for v in t["id"].tolist()]
    # A filter keeps its place on every sheet, even where it never saw the object.
    # ponytail: one grid serves the whole list, so a run that mixes surveys shows
    # "No Data" for filters only the other has. Give each field its own grid then.
    found = {b for s in got.values() for b in _band_rows(s)}
    bands = [s.name.upper() for s in SPECS if s.name in found]
    out.mkdir(parents=True, exist_ok=True)
    if kept_sky:
        with written(out / VERDICT_SKY_FILE) as tmp:
            tmp.write_text(
                json.dumps({k: [v[0], v[1]] for k, v in sorted(kept_sky.items())}),
                encoding="utf-8",
            )
    with written(out / "view.yaml") as tmp:
        tmp.write_text(
            f"name: {json.dumps(out.resolve().name)}\nout: .\n"
            "pattern: '{field}_{band}.fits'\n",
            encoding="utf-8",
        )
    for name, part in t.groupby("field"):
        _write_field(out / "fields" / str(name), part)
    tiles = np.stack([_sheet(got[i], bands) for i in ids])
    t = t.assign(panels=_grid(1 + len(bands))[0])
    write_compact_outputs(out, t, tiles, list_name="rank.csv")


def main(argv: list[str] | None = None) -> int:
    """Write view.yaml, rank.csv, and multi-band sheets for one Tier B blind run."""
    a = _parse_view_args(argv)
    if a.out.exists() and any(a.out.iterdir()) and not (a.out / "view.yaml").exists():
        msg = f"{a.out} is non-empty and is not an existing Tier B view folder."
        raise SystemExit(msg)
    subqueues = (
        {s.strip() for s in a.subqueue.split(",") if s.strip()} if a.subqueue else None
    )
    hst_p, triage_p, l2_p = _auto_companion_paths(a.work_dir, a)
    t = _listing(a.work_dir, subqueues=subqueues, hst_sidecar=hst_p)
    if t.empty:
        msg = f"No shortlist or flagged objects found in {a.work_dir}."
        raise SystemExit(msg)
    _check_verdicts(a.out, t)
    if a.redshifts is not None:
        t["z_phot"] = _redshifts(t, a.redshifts)
    if triage_p is not None or l2_p is not None:
        t = _merge_triage(t, triage_p, l2_path=l2_p)
    got = _load_view_samples(a, _sky_map(t))
    # Re-check verdicts right before writing outputs so saves made during the shard
    # stream are also checked and preserved across dropped-out reruns.
    _write_view_bundle(a.out, t, got=got, kept_sky=_check_verdicts(a.out, t))
    if a.serve:
        _serve_view_dir(a.out, port=a.port, browser=a.browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
