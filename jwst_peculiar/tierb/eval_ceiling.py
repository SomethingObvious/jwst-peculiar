"""Provide the synthetic physical-injection and Neyman-Pearson harness.

This harness measures the detectability ceiling.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import kstest, norm
from sklearn.metrics import roc_auc_score
import torch

from jwst_peculiar.native_fits import pseudo_huber_wht_loss
from jwst_peculiar.tierb.backbone import FP32MasterEMA
from jwst_peculiar.tierb.harmonize import (
    BAND_REGISTRY,
    DEFAULT_ALPHA_SYS,
    calibrate_sky_noise,
    constrained_dedup,
)
from jwst_peculiar.tierb.manifold import (
    BatchTopKSAE,
    ConceptPairSurprisal,
    DeconfoundedReferenceIndex,
    NonCircularTensionMLP,
    ReferenceMetadata,
    shrinkage_mid_pc_residual,
)
from jwst_peculiar.tierb.residuals import (
    LocalizationContext,
    azimuthal_host_subtract,
    whitened_localization_maps,
)
from jwst_peculiar.tierb.spectral import (
    analytical_sed_bayes_factors,
    nonparametric_nirspec_retrieval,
)
from jwst_peculiar.triage import evt_surprise, greedy_dpp

if TYPE_CHECKING:
    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]

DRIZZLE_SIGMA_PX = 0.75
STAMPS_SIZE = 64
DEFAULT_BANDS = ("f090w", "f115w", "f150w", "f200w", "f277w", "f356w", "f410m", "f444w")
MED_BANDS = ("f115w", "f140m", "f150w", "f162m", "f182m", "f200w", "f210m", "f277w")
BALMER_REST_UM = 0.3646
DPP_TOP_IDX = 999
PAIR_GROUP_A = 400
PAIR_GROUP_B = 800
MIN_NULL_DRAWS = 2000


@dataclass(frozen=True)
class CeilingPoint:
    """Store measured recovery at one SNR.

    This record compares recovery with the Neyman-Pearson theoretical oracle ceiling.
    """

    target_snr: float
    oracle_recall_at_1pct: float
    measured_recall_at_1pct: float
    efficiency_ratio: float
    auroc: float


@dataclass(frozen=True)
class _SweepProbe:
    ctx: LocalizationContext
    map_key: str
    peak_xy: tuple[int, int]
    n_trials: int


def oracle_neyman_pearson_recall(snr: float, *, false_pos_rate: float = 0.01) -> float:
    """Return the exact theoretical maximum recall at a false-positive rate in noise."""
    return float(1.0 - norm.cdf(float(norm.ppf(1.0 - false_pos_rate)) - snr))


def _make_correlated_sky(
    rng: np.random.Generator,
    shape: tuple[int, int],
    *,
    sigma_px: float,
    drizzle_sig: float = DRIZZLE_SIGMA_PX,
) -> tuple[Floats, Floats]:
    raw = rng.normal(0.0, 1.0, size=shape)
    corr = gaussian_filter(raw, sigma=drizzle_sig, mode="wrap")
    corr = corr / max(float(np.std(corr)), 1e-12) * sigma_px
    return corr, np.full(shape, 1.0 / (sigma_px**2), dtype=np.float64)


def _template_oracle_norm(
    tpl: Floats,
    r_k: npt.NDArray[np.floating[Any]],
    *,
    sigma_px: float,
    host: Floats | None = None,
) -> float:
    """Get Fourier-domain Neyman-Pearson oracle SNR with host and systematic terms."""
    eff_tpl = tpl
    if host is not None:
        w1 = np.ones((1, *tpl.shape), dtype=np.float64)
        eff_tpl = tpl - azimuthal_host_subtract(tpl[None, :, :], w1)[0].astype(
            np.float64
        )
        inv_sd = 1.0 / np.sqrt(sigma_px**2 + (DEFAULT_ALPHA_SYS * host) ** 2)
        eff_tpl = eff_tpl * inv_sd
    else:
        eff_tpl = tpl / max(sigma_px, 1e-12)
    h, w = eff_tpl.shape
    rk64 = np.asarray(r_k, dtype=np.float64)
    r_pad = np.zeros((h, w), dtype=np.float64)
    kh, kw = rk64.shape
    r_pad[:kh, :kw] = rk64
    r_pad = np.roll(r_pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    psd = np.maximum(np.real(np.fft.fft2(r_pad)), 0.05)
    t_fft = np.fft.fft2(eff_tpl)
    snr2 = float(np.mean((np.abs(t_fft) ** 2) / psd))
    return math.sqrt(max(snr2, 1e-12))


def _point_template(size: int, center: tuple[float, float], fwhm_px: float) -> Floats:
    gy, gx = np.mgrid[:size, :size]
    sig = max(fwhm_px / 2.354820045, 0.5)
    tpl = np.exp(-0.5 * ((gx - center[0]) ** 2 + (gy - center[1]) ** 2) / (sig**2))
    return np.asarray(tpl / max(float(np.sum(tpl)), 1e-12), dtype=np.float64)


def _arc_template(size: int, radius_px: float = 14.0) -> Floats:
    gy, gx = np.mgrid[:size, :size]
    cy, cx = (size - 1) / 2.0, (size - 1) / 2.0
    rr = np.hypot(gx - cx, gy - cy)
    ang = np.arctan2(gy - cy, gx - cx)
    tpl = np.exp(-0.5 * ((rr - radius_px) / 0.85) ** 2) * np.exp(
        -0.5 * ((ang - 0.6) / 0.25) ** 2
    )
    return np.asarray(tpl / max(float(np.sum(tpl)), 1e-12), dtype=np.float64)


def _smooth_host(size: int, peak_flux: float) -> Floats:
    gy, gx = np.mgrid[:size, :size]
    rr = np.hypot(gx - (size - 1) / 2.0, gy - (size - 1) / 2.0)
    return np.asarray(peak_flux * np.exp(-rr / 6.0), dtype=np.float64)


def _sample_peak_scores(
    rng: np.random.Generator, signal: Floats, probe: _SweepProbe, *, n_draws: int
) -> Floats:
    vals = np.empty(n_draws, dtype=np.float64)
    for idx in range(n_draws):
        sky, w_diag = _make_correlated_sky(
            rng, (STAMPS_SIZE, STAMPS_SIZE), sigma_px=1.0
        )
        img, wht = (signal + sky)[None, :, :], w_diag[None, :, :]
        maps = whitened_localization_maps(
            img, azimuthal_host_subtract(img, wht), wht, ctx=probe.ctx
        )
        vals[idx] = float(maps[probe.map_key][0, probe.peak_xy[0], probe.peak_xy[1]])
    return vals


def _sample_null_field(
    rng: np.random.Generator, host: Floats, probe: _SweepProbe, *, min_samples: int
) -> Floats:
    """Gather at least min_samples spatially separated host-subtracted null samples."""
    chunks: list[Floats] = []
    got = 0
    while got < min_samples:
        sky, w_diag = _make_correlated_sky(
            rng, (STAMPS_SIZE, STAMPS_SIZE), sigma_px=1.0
        )
        img, wht = (host + sky)[None, :, :], w_diag[None, :, :]
        maps = whitened_localization_maps(
            img, azimuthal_host_subtract(img, wht), wht, ctx=probe.ctx
        )
        sub = maps[probe.map_key][0, 10:-10:4, 10:-10:4].ravel().astype(np.float64)
        chunks.append(sub)
        got += len(sub)
    return np.concatenate(chunks)[:min_samples]


def _score_snr_point(
    rng: np.random.Generator,
    *,
    signal: Floats,
    null_arr: Floats,
    probe: _SweepProbe,
    snr: float,
) -> CeilingPoint:
    pos = _sample_peak_scores(rng, signal, probe, n_draws=probe.n_trials)
    eff = (float(np.mean(pos)) - float(np.mean(null_arr))) / max(
        float(np.std(null_arr)), 1e-6
    )
    auc = float(
        np.asarray(
            roc_auc_score(
                np.concatenate([np.zeros(len(null_arr)), np.ones(len(pos))]),
                np.concatenate([null_arr, pos]),
            )
        ).item()
    )
    return CeilingPoint(
        target_snr=snr,
        oracle_recall_at_1pct=oracle_neyman_pearson_recall(snr, false_pos_rate=0.01),
        measured_recall_at_1pct=float(
            np.mean(pos > float(np.quantile(null_arr, 0.99)))
        ),
        efficiency_ratio=eff / max(snr, 1e-6),
        auroc=auc,
    )


def _run_localized_sweep(
    rng: np.random.Generator,
    *,
    kind: str,
    snr_grid: tuple[float, ...],
    n_trials: int,
) -> tuple[list[CeilingPoint], float, float]:
    fwhm_px = 1.67
    sky_cal, w_cal = _make_correlated_sky(rng, (256, 256), sigma_px=1.0)
    _, _, r_k = calibrate_sky_noise(sky_cal, w_cal)
    tpl = (
        _point_template(STAMPS_SIZE, (42.0, 24.0), fwhm_px)
        if kind == "point"
        else _arc_template(STAMPS_SIZE, radius_px=14.0)
    )
    host = _smooth_host(STAMPS_SIZE, peak_flux=40.0)
    unit_snr = _template_oracle_norm(tpl, r_k, sigma_px=1.0, host=host)
    peak = tuple(int(v) for v in np.unravel_index(int(np.argmax(tpl)), tpl.shape))
    probe = _SweepProbe(
        ctx=LocalizationContext(autocorr_9x9=r_k, fwhm_px=np.array([fwhm_px])),
        map_key="s_pt" if kind == "point" else "s_arc",
        peak_xy=(peak[0], peak[1]),
        n_trials=n_trials,
    )
    null_arr = _sample_null_field(
        rng, host, probe, min_samples=max(MIN_NULL_DRAWS, n_trials)
    )
    pts = [
        _score_snr_point(
            rng,
            signal=host + (snr / max(unit_snr, 1e-6)) * tpl,
            null_arr=null_arr,
            probe=probe,
            snr=snr,
        )
        for snr in snr_grid
    ]
    return pts, float(kstest(null_arr, "norm").statistic), float(np.std(null_arr))


def _sed_auroc(  # noqa: PLR0913 Negative/positive grids plus wavelength and key options.
    neg: Floats,
    pos: Floats,
    *,
    lam: Floats,
    dlam: Floats,
    key: str,
    subtract_key: str | None = None,
) -> float:
    all_f = np.vstack([neg, pos])
    res = analytical_sed_bayes_factors(
        all_f, np.ones_like(all_f), lam_um=lam, dlam_um=dlam
    )
    bf = res[key]
    if subtract_key is not None:
        bf = bf - np.maximum(np.nan_to_num(res[subtract_key], nan=0.0), 0.0)
    labels = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    return float(np.asarray(roc_auc_score(labels, bf)).item())


def _offgrid_background(rng: np.random.Generator, lam: Floats, n_per: int) -> Floats:
    """Draw power-law and dusty galaxies at realistic 13-24 sigma total SNR."""
    beta = rng.uniform(-1.6, 1.4, size=(n_per, 1))
    av = rng.uniform(0.0, 1.2, size=(n_per, 1))
    tau = av * np.power(lam[None, :] / 1.5, -0.7) * 0.25
    base = np.power(lam[None, :] / 2.0, beta) * np.exp(-tau)
    scale = rng.uniform(4.5, 8.5, size=(n_per, 1))
    normed = base / np.maximum(np.sqrt(np.mean(base**2, axis=1, keepdims=True)), 1e-6)
    return np.asarray(scale * normed + rng.normal(0.0, 1.0, base.shape), float)


def _offgrid_brown_dwarfs(rng: np.random.Generator, lam: Floats, n_per: int) -> Floats:
    """Draw independent blackbody brown dwarfs with perturbed H2O/CH4/CO absorption."""
    teff = rng.uniform(550.0, 1250.0, size=(n_per, 1))
    x_bb = np.clip(14388.0 / (lam[None, :] * teff), 0.1, 40.0)
    bb = 1.0 / (np.power(lam[None, :], 3.0) * np.expm1(x_bb))
    h2o_d = rng.uniform(0.65, 0.90, size=(n_per, 1))
    ch4_d = rng.uniform(0.70, 0.92, size=(n_per, 1))
    trans = np.ones_like(bb)
    for c_w, w_w, dep in (
        (1.42, 0.12, h2o_d),
        (1.88, 0.15, h2o_d),
        (2.72, 0.18, h2o_d),
        (1.66, 0.11, ch4_d),
        (2.28, 0.14, ch4_d),
        (3.32, 0.17, ch4_d),
    ):
        trans *= 1.0 - dep * np.exp(-0.5 * ((lam[None, :] - c_w) / w_w) ** 2)
    sed = bb * trans
    scale = rng.uniform(4.5, 8.5, size=(n_per, 1))
    normed = sed / np.maximum(np.sqrt(np.mean(sed**2, axis=1, keepdims=True)), 1e-6)
    return np.asarray(scale * normed + rng.normal(0.0, 1.0, sed.shape), float)


def _offgrid_lrds(rng: np.random.Generator, lam: Floats, n_per: int) -> Floats:
    """Draw continuous off-grid redshift V-shaped LRDs at realistic 13-24 sigma SNR."""
    z_lrd = rng.uniform(4.4, 8.6, size=(n_per, 1))
    b_uv = rng.uniform(-0.8, 0.0, size=(n_per, 1))
    b_opt = rng.uniform(1.6, 2.9, size=(n_per, 1))
    l_brk = BALMER_REST_UM * (1.0 + z_lrd)
    sed = np.where(
        lam[None, :] < l_brk,
        np.power(lam[None, :] / l_brk, b_uv),
        np.power(lam[None, :] / l_brk, b_opt),
    )
    sed = np.where(lam[None, :] < 0.1216 * (1.0 + z_lrd), 1e-3, sed)
    scale = rng.uniform(4.5, 8.5, size=(n_per, 1))
    normed = sed / np.maximum(np.sqrt(np.mean(sed**2, axis=1, keepdims=True)), 1e-6)
    return np.asarray(scale * normed + rng.normal(0.0, 1.0, sed.shape), float)


def _offgrid_breaks(
    rng: np.random.Generator, lam: Floats, n_per: int
) -> tuple[Floats, Floats]:
    z_d = rng.uniform(10.8, 14.5, size=(n_per, 1))
    l_lya = 0.1216 * (1.0 + z_d)
    drop_raw = np.where(
        lam[None, :] < l_lya,
        0.02,
        np.power(
            np.maximum(lam[None, :] / l_lya, 1.0), rng.uniform(-0.6, 0.2, (n_per, 1))
        ),
    )
    drop = rng.uniform(7.5, 12.0, (n_per, 1)) * drop_raw + rng.normal(
        0.0, 1.0, drop_raw.shape
    )
    z_b = rng.uniform(4.2, 8.2, size=(n_per, 1))
    l_b = BALMER_REST_UM * (1.0 + z_b)
    balm_raw = np.where(
        lam[None, :] < l_b,
        rng.uniform(0.12, 0.25, (n_per, 1)),
        np.power(
            np.maximum(lam[None, :] / l_b, 1.0), rng.uniform(-0.2, 0.4, (n_per, 1))
        ),
    )
    balm = rng.uniform(9.0, 14.0, (n_per, 1)) * balm_raw + rng.normal(
        0.0, 1.0, balm_raw.shape
    )
    return np.asarray(drop, float), np.asarray(balm, float)


def _offgrid_line_emitters(
    rng: np.random.Generator,
    lam: Floats,
    dlam: Floats,
    *,
    line_spec: tuple[float, float, float],
    n_per: int,
) -> Floats:
    lam_rest, z_lo, z_hi = line_spec
    bg = _offgrid_background(rng, lam, n_per)
    z_em = rng.uniform(z_lo, z_hi, size=n_per)
    f_line = rng.uniform(2.8, 5.0, size=n_per)
    out = bg.copy()
    break_rng = np.random.default_rng(12345)
    for i in range(n_per):
        zf = float(z_em[i])
        blue = lam < 0.1216 * (1.0 + zf)
        if bool(np.any(blue)):
            out[i, blue] = break_rng.normal(0.0, 1.0, int(np.sum(blue)))
        obs = lam_rest * (1.0 + zf)
        hit = np.abs(lam - obs) <= 0.5 * dlam
        if hit.any():
            out[i, hit] += f_line[i] / np.maximum(dlam[hit], 0.05)
    return out


def _evaluate_sed_classes(
    rng: np.random.Generator, n_per: int = 80
) -> dict[str, float]:
    lam = np.array([BAND_REGISTRY[b].lam_um for b in DEFAULT_BANDS], dtype=np.float64)
    dlam = np.array([BAND_REGISTRY[b].dlam_um for b in DEFAULT_BANDS], dtype=np.float64)
    bg = _offgrid_background(rng, lam, n_per)
    lrd = _offgrid_lrds(rng, lam, n_per)
    bd = _offgrid_brown_dwarfs(rng, lam, n_per)
    drop, balm = _offgrid_breaks(rng, lam, n_per)
    oiii = _offgrid_line_emitters(
        rng, lam, dlam, line_spec=(0.5007, 6.8, 7.6), n_per=n_per
    )
    mlam = np.array([BAND_REGISTRY[b].lam_um for b in MED_BANDS], dtype=np.float64)
    mdlam = np.array([BAND_REGISTRY[b].dlam_um for b in MED_BANDS], dtype=np.float64)
    m_bg = _offgrid_background(rng, mlam, n_per)
    m_heii = _offgrid_line_emitters(
        rng, mlam, mdlam, line_spec=(0.1640, 8.5, 9.3), n_per=n_per
    )
    return {
        "lrd_auroc": _sed_auroc(bg, lrd, lam=lam, dlam=dlam, key="lrd"),
        "brown_dwarf_auroc": _sed_auroc(bg, bd, lam=lam, dlam=dlam, key="brown_dwarf"),
        "lrd_vs_bd_auroc": _sed_auroc(bd, lrd, lam=lam, dlam=dlam, key="lrd_vs_bd"),
        "dropout_z12_auroc": _sed_auroc(
            bg, drop, lam=lam, dlam=dlam, key="dropout_z10"
        ),
        "balmer_break_auroc": _sed_auroc(
            bg, balm, lam=lam, dlam=dlam, key="balmer_break"
        ),
        "oiii_emitter_auroc": _sed_auroc(bg, oiii, lam=lam, dlam=dlam, key="oiii"),
        "oiii_vs_balmer_auroc": _sed_auroc(
            balm, oiii, lam=lam, dlam=dlam, key="oiii", subtract_key="balmer_break"
        ),
        "pop3_heii_medband_auroc": _sed_auroc(
            m_bg, m_heii, lam=mlam, dlam=mdlam, key="pop3_heii"
        ),
    }


def _check_bf16_ema_unfreeze() -> float:
    student = torch.nn.Linear(16, 16, bias=False).to(dtype=torch.bfloat16)
    teacher = torch.nn.Linear(16, 16, bias=False).to(dtype=torch.bfloat16)
    with torch.no_grad():
        student.weight.fill_(1.0)
        teacher.weight.fill_(1.0)
    ema = FP32MasterEMA(student, decay=0.9998)
    before = ema.shadow["weight"].clone()
    with torch.no_grad():
        student.weight.fill_(2.0)
    for _ in range(40):
        ema.update(student)
    ema.copy_to(teacher)
    return float(
        (ema.shadow["weight"] != before).all() and (teacher.weight != 1.0).all()
    )


def _check_wht_and_ema() -> tuple[float, float, float, float]:
    pm, u0 = torch.ones((2, 1, 16, 16)), torch.zeros((2, 1, 16, 16))
    wht_ratio = float(
        pseudo_huber_wht_loss(u0, pm * 0.2, pm * 100.0, pix_mask=pm).item()
        / max(
            pseudo_huber_wht_loss(u0, pm * 20.0, pm * 0.01, pix_mask=pm).item(), 1e-12
        )
    )
    w1 = torch.ones((1, 1, 8, 8))
    u_arc = torch.zeros((1, 1, 8, 8), requires_grad=True)
    u_sky = torch.zeros((1, 1, 8, 8), requires_grad=True)
    g_arc = torch.autograd.grad(
        pseudo_huber_wht_loss(u_arc, w1 * 100.0, w1, pix_mask=w1), [u_arc]
    )[0]
    g_sky = torch.autograd.grad(
        pseudo_huber_wht_loss(u_sky, w1 * 2.0, w1, pix_mask=w1), [u_sky]
    )[0]
    arc_ratio = float(g_arc.abs().mean().item() / max(g_sky.abs().mean().item(), 1e-12))
    # This bright-regime check (f_pred = 1000 * sigma) verifies that alpha_sys
    # is not double-counted.
    u_b = torch.full((1, 1, 8, 8), math.asinh(100.0))
    sig_b = math.sqrt(1.0 + (DEFAULT_ALPHA_SYS * 1000.0) ** 2)
    bright_ratio = float(
        pseudo_huber_wht_loss(u_b, w1 * (1000.0 + sig_b), w1, pix_mask=w1).item()
    ) / (25.0 * (math.sqrt(1.0 + 1.0 / 25.0) - 1.0))
    return wht_ratio, arc_ratio, bright_ratio, _check_bf16_ema_unfreeze()


def _check_sae_steering(rng: np.random.Generator) -> tuple[float, float, float]:
    """Verify BatchTopKSAE steering removes artefact latents while keeping signal."""
    sae = BatchTopKSAE(in_dim=32, dict_size=32, top_k=4).eval()
    eye = torch.eye(32, dtype=torch.float32)
    with torch.no_grad():
        sae.dec.weight.copy_(eye)
        sae.enc.weight.copy_(eye)
        sae.enc.bias.zero_()
    clean = torch.from_numpy(rng.normal(0.0, 0.3, size=(100, 32)).astype(np.float32))
    art_dir = torch.zeros(1, 32, dtype=torch.float32)
    art_dir[0, 0] = 4.0
    art_idx = torch.tensor([0], dtype=torch.long)
    rho_art = float(sae.steer_and_score(clean + art_dir, art_idx).rho_art.median())
    rho_clean = float(sae.steer_and_score(clean, art_idx).rho_art.median())
    pos = torch.zeros(1, 32, dtype=torch.float32)
    pos[0, 5] = 4.0
    steered_pos = sae.steer_and_score(pos + art_dir, art_idx).z_steered[0]
    pos_cos = float(torch.dot(steered_pos, pos[0] / torch.linalg.norm(pos[0])))
    return rho_art, rho_clean, pos_cos


def _check_cross_survey_dual_agn(rng: np.random.Generator) -> float:
    """Test a cross-survey dual AGN embedded in realistic local JWST field density."""
    ra = np.concatenate([
        [150.0, 150.0 + 0.32 / 3600.0, 150.0 + 0.03 / 3600.0],
        150.0 + rng.uniform(-15.0, 15.0, size=100) / 3600.0,
    ])
    dec = np.concatenate([
        [2.0, 2.0, 2.0],
        2.0 + rng.uniform(-15.0, 15.0, size=100) / 3600.0,
    ])
    sids = np.concatenate([[0, 2, 1], rng.integers(0, 3, size=100)])
    eids = constrained_dedup(ra, dec, sids)
    return float(eids[0] != eids[1] and eids[0] == eids[2])


def _evaluate_physics_invariants(rng: np.random.Generator) -> dict[str, float]:
    wht_ratio, arc_ratio, bright_ratio, ema_ok = _check_wht_and_ema()
    rho_art, rho_clean, pos_cos = _check_sae_steering(rng)
    dpp_scores = np.concatenate([
        np.linspace(0.0, 1.0, 990),
        np.linspace(2.0, 20.0, 10),
    ])
    dpp_top = greedy_dpp(dpp_scores, rng.normal(0.0, 1.0, (1000, 8)), k=5)[0]
    return {
        "wht_1e4x_loss_ratio": wht_ratio,
        "bright_1000sig_calib_ratio": bright_ratio,
        "arc_100sig_to_2sig_grad_ratio": arc_ratio,
        "fp32_ema_update_frac": ema_ok,
        "dual_agn_preserved": _check_cross_survey_dual_agn(rng),
        "sae_art_rho_med": rho_art,
        "sae_clean_rho_med": rho_clean,
        "spike_adjacent_pos_cos": pos_cos,
        "tied_evt_constant_max": float(np.max(evt_surprise(np.ones(200)))),
        "dpp_top1pct_order_ok": float(dpp_top == DPP_TOP_IDX),
        "achromatic_star_chrom_max": _check_achromatic_chrom(rng),
    }


def _check_achromatic_chrom(rng: np.random.Generator) -> float:
    """Verify a bright off-centre achromatic star does not trigger s_chrom."""
    fwhms = np.array([1.33, 2.20, 3.87], dtype=np.float64)
    wht = np.ones((len(fwhms), STAMPS_SIZE, STAMPS_SIZE), dtype=np.float64)
    sky = rng.normal(0.0, 1.0, wht.shape)
    star = np.stack([_point_template(STAMPS_SIZE, (32.0, 42.0), f) for f in fwhms])
    star *= (
        150.0 / np.maximum(np.sqrt(np.sum(star**2, axis=(1, 2))), 1e-6)[:, None, None]
    )
    rk = np.zeros((9, 9), dtype=np.float64)
    rk[4, 4] = 1.0
    maps = whitened_localization_maps(
        sky + star,
        np.zeros_like(sky),
        wht,
        ctx=LocalizationContext(autocorr_9x9=rk, fwhm_px=fwhms),
    )
    return float(np.max(np.abs(maps["s_chrom"])))


def _evaluate_zhulong_scores(
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    n_each = 120
    m_a = rng.normal(0.0, 0.2, (n_each, 12)) + np.pad([2.0, -1.5], (0, 10))
    s_a = rng.normal(0.0, 0.2, (n_each, 4)) + np.array([-1.5, -1.0, 0.5, 0.5])
    m_b = rng.normal(0.0, 0.2, (n_each, 12)) + np.pad([-2.0, 1.5], (0, 10))
    s_b = rng.normal(0.0, 0.2, (n_each, 4)) + np.array([1.5, 1.0, -0.5, -0.5])
    m_z = np.pad([2.0, -1.5], (0, 10))[None, :]
    s_z = np.array([[1.5, 1.0, -0.5, -0.5]])
    t_mlp = NonCircularTensionMLP(n_splits=5, seed=7)
    tension = t_mlp.fit_score(np.vstack([m_a, m_b, m_z]), np.vstack([s_a, s_b, s_z]))
    rank_z = float(int(np.sum(tension > tension[-1])) + 1)
    rows = [
        [0, 2 + (i % 5)]
        if i < PAIR_GROUP_A
        else ([1, 7 + (i % 5)] if i < PAIR_GROUP_B else [2 + (i % 10), 12 + (i % 10)])
        for i in range(2000)
    ]
    cps = ConceptPairSurprisal(n_features=32).fit(rows)
    return (
        rank_z,
        float(t_mlp.oof_predict_r2),
        cps.score_one([(0, 1.0), (1, 1.0)]),
        cps.score_one([(0, 1.0), (2, 1.0)]),
    )


def _evaluate_manifold_and_zhulong(rng: np.random.Generator) -> dict[str, float]:
    rank_z, r2_pred, z_bits, o_bits = _evaluate_zhulong_scores(rng)
    z_ref = rng.normal(0.0, 0.15, size=(300, 16))
    z_ref[:, 0] += 1.0
    u_ref = rng.uniform(0.0, 1.0, size=(300, 13))
    meta_ref = ReferenceMetadata(
        ra_deg=np.linspace(150.0, 152.0, 300),
        dec_deg=np.full(300, 2.0),
        field_ids=np.arange(300) % 5,
        program_masks=np.left_shift(
            np.uint64(1), (np.arange(300) % 5).astype(np.uint64)
        ),
        u_obs=u_ref,
    )
    pair = np.vstack([z_ref[:1], np.eye(16)[12:13]])
    ood = DeconfoundedReferenceIndex(z_ref, meta_ref).query_cohort_ood(
        pair,
        ReferenceMetadata(
            ra_deg=np.full(2, 160.0),
            dec_deg=np.full(2, 2.0),
            field_ids=np.full(2, 99),
            program_masks=np.full(2, np.uint64(1 << 20), dtype=np.uint64),
            u_obs=u_ref[:2],
        ),
        cohort=80,
        k=10,
    )
    mid_pc = shrinkage_mid_pc_residual(z_ref, pair, pc_lo=4, pc_hi=16)
    _, _, spec_ood = nonparametric_nirspec_retrieval(pair, z_ref, k=10)
    return {
        "zhulong_tension_rank": rank_z,
        "tension_oof_predict_r2": r2_pred,
        "zhulong_eb_pair_bits": z_bits,
        "ordinary_eb_pair_bits": o_bits,
        "unseen_ood_margin": float(ood[1] - ood[0]),
        "unseen_mid_pc_ratio": float(mid_pc[1] / max(mid_pc[0], 1e-6)),
        "unseen_spec_ood_margin": float(spec_ood[1] - spec_ood[0]),
    }


def evaluate_detectability_ceiling(
    *,
    seed: int = 42,
    snr_grid: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0, 7.0, 10.0),
    n_trials: int = 60,
) -> dict[str, Any]:
    """Run the physical-injection and Neyman-Pearson detectability ceiling benchmark."""
    rng = np.random.default_rng(seed)
    pt_curve, pt_ks, pt_std = _run_localized_sweep(
        rng, kind="point", snr_grid=snr_grid, n_trials=n_trials
    )
    arc_curve, arc_ks, arc_std = _run_localized_sweep(
        rng, kind="arc", snr_grid=snr_grid, n_trials=n_trials
    )
    return {
        "point_transient_curve": [pt.__dict__ for pt in pt_curve],
        "point_null_ks": pt_ks,
        "point_null_std": pt_std,
        "einstein_arc_curve": [pt.__dict__ for pt in arc_curve],
        "arc_null_ks": arc_ks,
        "arc_null_std": arc_std,
        "sed_class_aurocs": _evaluate_sed_classes(rng),
        "physics_invariants": _evaluate_physics_invariants(rng),
        "manifold_and_zhulong": _evaluate_manifold_and_zhulong(rng),
    }
