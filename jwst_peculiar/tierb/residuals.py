"""Provide Engine 3 base host subtraction and 3C maps.

This module also defines the gated 35M heteroscedastic U-Net.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.stats import norm
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812 F is the PyTorch functional alias.
from typing_extensions import override

from jwst_peculiar.tierb.harmonize import DEFAULT_ALPHA_SYS, total_pixel_variance

if TYPE_CHECKING:
    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]
    Float32s = npt.NDArray[np.float32]

ARC_ANGLES = 8
ARC_KERNEL_SIZE = 13
PREWHITEN_KERNEL_SIZE = 13
PREWHITEN_FFT_SIZE = 32
PREWHITEN_PSD_FLOOR = 0.05
MIN_QUAD_REL_FLOOR = 1e-4
PATCH_CHI2_SIZE = 7
MIN_VALID_VAR = 1e-24
CHECKER_CORE = 8
CHECKER_GUARD = 2
MIN_CHI2_PIX = 4.0
MIN_CHROM_BANDS = 2
MAX_CHROM_TABLE_K = 32
MIN_RING_PIX = 12
MIN_OUTER_RING_PIX = 4
INNER_RING_LIMIT = 2
MIN_PT_COVERAGE = 0.5
NDIM_3D = 3
_ARC_MC_SAMPLES = 8192
_CHROM_MC_SAMPLES = 16384
_CHROM_KNOTS = 256
_TWO_RINGS = 2


@dataclass(frozen=True)
class LocalizationContext:
    """Hold noise, PSF, and autocorrelation parameters for Engine 3C maps."""

    autocorr_9x9: npt.NDArray[np.floating[Any]]
    fwhm_px: npt.NDArray[np.floating[Any]]
    g_eff: float = math.inf
    var_epi: npt.NDArray[np.floating[Any]] | None = None


@dataclass(frozen=True)
class ResidualUNetConfig:
    """Configure the gated Engine 3 dual-mode heteroscedastic ConvNeXt-U-Net."""

    base_ch: int = 96
    vib_dim: int = 128
    meta_dim: int = 6
    target_kl_nats: float = 25.0
    ch_mults: tuple[int, ...] = (1, 2, 4, 8)
    blocks_per_stage: int = 3


RESIDUAL_PRESETS: dict[str, ResidualUNetConfig] = {
    "tiny": ResidualUNetConfig(
        base_ch=16,
        vib_dim=16,
        ch_mults=(1, 2),
        blocks_per_stage=1,
    ),
    "het_35m": ResidualUNetConfig(
        base_ch=96,
        vib_dim=128,
        ch_mults=(1, 2, 4, 8),
        blocks_per_stage=3,
    ),
}


@dataclass(frozen=True)
class _BandFilterCache:
    pk: Floats
    w_pt: Floats
    sig_pt: float
    border_sig_pt: Floats
    r_mat: Floats
    bank_norm: Floats
    arc_mean: float
    arc_std: float


@lru_cache(maxsize=16)
def _radial_ring_groups(
    height: int, width: int
) -> tuple[npt.NDArray[np.intp], tuple[npt.NDArray[np.intp], ...]]:
    gy, gx = np.mgrid[:height, :width]
    r_flat = (
        np
        .rint(np.hypot(gx - (width - 1) / 2.0, gy - (height - 1) / 2.0))
        .astype(np.intp)
        .ravel()
    )
    order = np.argsort(r_flat, kind="mergesort")
    sorted_r = r_flat[order]
    splits = np.flatnonzero(np.diff(sorted_r)) + 1
    starts = np.concatenate(([0], splits))
    r_vals = sorted_r[starts]
    groups = tuple(np.split(order, splits))
    return r_vals, groups


def _extrapolate_inner_ring(rb: int, inner_ok: list[tuple[int, float]]) -> float:
    if not inner_ok:
        return 0.0
    if len(inner_ok) < _TWO_RINGS:
        return inner_ok[0][1]
    (r0, m0), (r1, m1) = inner_ok[0], inner_ok[1]
    return m0 + (m1 - m0) * float(rb - r0) / float(max(r1 - r0, 1))


def _fit_band_rings(
    fb: Floats,
    ok: npt.NDArray[np.bool_],
    rings: tuple[npt.NDArray[np.intp], tuple[npt.NDArray[np.intp], ...]],
) -> tuple[dict[int, float], list[tuple[int, float]]]:
    r_vals, groups = rings
    ring_meds: dict[int, float] = {}
    inner_ok: list[tuple[int, float]] = []
    for rb_i, idx in zip(r_vals, groups, strict=True):
        rb = int(rb_i)
        if rb < INNER_RING_LIMIT:
            continue
        vals = fb[idx[ok[idx]]]
        if len(vals) >= MIN_RING_PIX:
            med = float(np.median(vals))
            ring_meds[rb] = med
            if len(inner_ok) < _TWO_RINGS:
                inner_ok.append((rb, med))
        elif len(vals) >= MIN_OUTER_RING_PIX:
            ring_meds[rb] = float(np.median(vals))
    return ring_meds, inner_ok


def _fill_band_rings(
    rings: tuple[npt.NDArray[np.intp], tuple[npt.NDArray[np.intp], ...]],
    ring_meds: dict[int, float],
    inner_ok: list[tuple[int, float]],
) -> Float32s:
    r_vals, groups = rings
    out = np.zeros(sum(len(g) for g in groups), dtype=np.float32)
    last_val = inner_ok[-1][1] if inner_ok else 0.0
    first_ok_r = inner_ok[0][0] if inner_ok else -1
    for rb_i, idx in zip(r_vals, groups, strict=True):
        rb = int(rb_i)
        if rb in ring_meds:
            val = ring_meds[rb]
            last_val = val
        elif rb < INNER_RING_LIMIT or (first_ok_r >= 0 and rb < first_ok_r):
            val = _extrapolate_inner_ring(rb, inner_ok)
        else:
            val = last_val
        out[idx] = np.float32(val)
    return out


def azimuthal_host_subtract(
    flux: npt.NDArray[np.floating[Any]],
    wht: npt.NDArray[np.floating[Any]],
) -> Float32s:
    """Fit a 0-CU O(C*H*W) azimuthal radial-median host model that keeps inner cores."""
    f_arr, w_arr = np.asarray(flux, dtype=np.float64), np.asarray(wht, dtype=np.float64)
    c, h, w = f_arr.shape
    rings = _radial_ring_groups(h, w)
    model = np.zeros((c, h * w), dtype=np.float32)
    for b in range(c):
        fb, wb = f_arr[b].ravel(), w_arr[b].ravel()
        ok = np.isfinite(fb) & np.isfinite(wb) & (wb > 0.0)
        ring_meds, inner_ok = _fit_band_rings(fb, ok, rings)
        model[b] = _fill_band_rings(rings, ring_meds, inner_ok)
    return model.reshape(c, h, w)


def _dilate_mask(mask: npt.NDArray[np.bool_], guard: int) -> npt.NDArray[np.bool_]:
    h, w = mask.shape
    out = mask.copy()
    for dy in range(-guard, guard + 1):
        for dx in range(-guard, guard + 1):
            if dy == 0 and dx == 0:
                continue
            y0, y1 = max(0, -dy), min(h, h - dy)
            x0, x1 = max(0, -dx), min(w, w - dx)
            out[y0 + dy : y1 + dy, x0 + dx : x1 + dx] |= mask[y0:y1, x0:x1]
    return out


def make_guarded_checkerboard_masks(
    height: int = 64,
    width: int = 64,
    *,
    core: int = CHECKER_CORE,
    guard: int = CHECKER_GUARD,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Return 4-phase (score_masks, context_masks) with a 2-pixel PSF guard ring."""
    score = np.zeros((4, height, width), dtype=bool)
    ctx = np.zeros((4, height, width), dtype=bool)
    gy, gx = np.mgrid[:height, :width]
    by, bx = gy // core, gx // core
    for phase in range(4):
        s_mask = ((by % 2) == (phase // 2)) & ((bx % 2) == (phase % 2))
        score[phase] = s_mask
        ctx[phase] = _dilate_mask(s_mask, guard)
    return score, ctx


class _ChannelRMSNorm2d(nn.Module):
    """Apply FP32 channel-wise RMSNorm with zero spatial GroupNorm seam leakage."""

    def __init__(self, ch: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, ch, 1, 1))
        self.eps = eps

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(dtype=x.dtype)


class _ConvNeXtBlock(nn.Module):
    def __init__(self, ch: int, meta_dim: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, kernel_size=5, padding=2, groups=ch)
        self.norm = _ChannelRMSNorm2d(ch)
        self.pw1 = nn.Conv2d(ch, ch * 3, kernel_size=1)
        self.pw2 = nn.Conv2d(ch * 3, ch, kernel_size=1)
        self.film = nn.Linear(meta_dim, 2 * ch)

    @override
    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x))
        gamma, beta = self.film(meta).chunk(2, dim=-1)
        h = (1.0 + gamma[:, :, None, None]) * h + beta[:, :, None, None]
        h = self.pw2(F.gelu(self.pw1(h)))
        return cast("torch.Tensor", x + h)


class _ConvNeXtStage(nn.Module):
    def __init__(self, ch: int, meta_dim: int, depth: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            _ConvNeXtBlock(ch, meta_dim) for _ in range(depth)
        ])

    @override
    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h, meta)
        return h


def _spatial_coord_grid(
    batch: int,
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gr = torch.hypot(gx, gy)
    coords = torch.stack([gx, gy, gr], dim=0).unsqueeze(0).to(dtype=dtype)
    return coords.expand(batch, -1, -1, -1)


class HeteroscedasticResidualUNet(nn.Module):
    """Implement a gated dual-mode multi-stage heteroscedastic ConvNeXt-U-Net."""

    def __init__(self, cfg: ResidualUNetConfig | None = None) -> None:
        super().__init__()
        self.cfg = ResidualUNetConfig() if cfg is None else cfg
        chs = [self.cfg.base_ch * m for m in self.cfg.ch_mults]
        depth = self.cfg.blocks_per_stage
        self.stem = nn.Conv2d(4, chs[0], kernel_size=3, padding=1)
        self.enc_stages = nn.ModuleList([
            _ConvNeXtStage(ch, self.cfg.meta_dim, depth) for ch in chs
        ])
        self.downs = nn.ModuleList([
            nn.Conv2d(chs[i], chs[i + 1], kernel_size=2, stride=2)
            for i in range(len(chs) - 1)
        ])
        c_bot = chs[-1]
        self.vib_mu = nn.Linear(c_bot, self.cfg.vib_dim)
        self.vib_logvar = nn.Linear(c_bot, self.cfg.vib_dim)
        self.vib_up = nn.Linear(self.cfg.vib_dim, c_bot)
        self.vib_coord_proj = nn.Conv2d(c_bot + 3, c_bot, kernel_size=1)
        self.vib_dec = _ConvNeXtStage(c_bot, self.cfg.meta_dim, max(1, depth))
        self.ups = nn.ModuleList([
            nn.ConvTranspose2d(chs[i + 1], chs[i], kernel_size=2, stride=2)
            for i in range(len(chs) - 2, -1, -1)
        ])
        self.dec_stages = nn.ModuleList([
            _ConvNeXtStage(chs[i], self.cfg.meta_dim, depth)
            for i in range(len(chs) - 2, -1, -1)
        ])
        self.head = nn.Conv2d(chs[0], 2, kernel_size=1)

    def _vib_bottleneck(
        self, h_bot: torch.Tensor, meta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = h_bot.mean(dim=(-2, -1))
        mu_z = self.vib_mu(pooled)
        lv_z = self.vib_logvar(pooled).clamp(-8.0, 4.0)
        z = (
            mu_z + torch.exp(0.5 * lv_z) * torch.randn_like(lv_z)
            if self.training
            else mu_z
        )
        kl = -0.5 * torch.sum(
            1.0 + lv_z.float() - mu_z.float().pow(2) - lv_z.float().exp(), dim=-1
        )
        bsz, _, hb, wb = h_bot.shape
        z_map = self.vib_up(z)[:, :, None, None].expand(bsz, -1, hb, wb)
        coords = _spatial_coord_grid(bsz, hb, wb, device=z.device, dtype=z_map.dtype)
        h_sbd = self.vib_coord_proj(torch.cat([z_map, coords], dim=1))
        return cast("torch.Tensor", self.vib_dec(h_sbd, meta)), kl

    @override
    def forward(
        self,
        x4: torch.Tensor,
        meta: torch.Tensor,
        *,
        use_vib: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mu_pred [B,H,W], log_var_epi [B,H,W], kl_nats [B])."""
        skips: list[torch.Tensor] = []
        h = self.stem(x4)
        for idx, stage in enumerate(self.enc_stages):
            h = stage(h, meta)
            if idx < len(self.downs):
                skips.append(h)
                h = self.downs[idx](h)
        if use_vib:
            h, kl = self._vib_bottleneck(h, meta)
        else:
            kl = torch.zeros(x4.shape[0], device=x4.device, dtype=torch.float32)
        for up, dec, skip in zip(
            self.ups, self.dec_stages, reversed(skips), strict=True
        ):
            u = up(h)
            if u.shape[-2:] != skip.shape[-2:]:
                u = F.interpolate(
                    u, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            h = dec(u if use_vib else u + skip, meta)
        out = self.head(h)
        return out[:, 0], out[:, 1].clamp(-12.0, 12.0), kl


def direct_heteroscedastic_nll(
    y_obs: torch.Tensor,
    mu_pred: torch.Tensor,
    log_var_epi: torch.Tensor,
    *,
    var_alea: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute exact direct heteroscedastic NLL over observed and epistemic variance."""
    y_f = y_obs.float()
    va_f = var_alea.float()
    valid = (mask > 0.0) & torch.isfinite(y_f) & torch.isfinite(va_f)
    safe_y = torch.where(valid, y_f, 0.0)
    v_tot = torch.where(valid, va_f, 1.0).clamp(min=1e-12)
    v_tot = v_tot + torch.exp(log_var_epi.float()).clamp(min=1e-12)
    err2 = torch.where(valid, (safe_y - mu_pred.float()) ** 2, 0.0)
    nll = 0.5 * (err2 / v_tot + torch.log(v_tot))
    m_f = valid.float()
    return (m_f * nll).sum() / m_f.sum().clamp(min=1.0)


def _gaussian_psf_kernel(fwhm_px: float, size: int = 9) -> Floats:
    half = size // 2
    gy, gx = np.mgrid[-half : half + 1, -half : half + 1]
    sig = max(fwhm_px / 2.354820045, 0.5)
    k = np.exp(-0.5 * (gx**2 + gy**2) / (sig**2))
    return np.asarray(k / max(float(np.sum(k)), 1e-12), dtype=np.float64)


def _arc_ridge_kernels(size: int = ARC_KERNEL_SIZE) -> list[Floats]:
    """Build eight-angle matched 2-pixel arc ridge filters for positive thin arcs."""
    half = size // 2
    gy, gx = np.mgrid[-half : half + 1, -half : half + 1]
    kernels: list[Floats] = []
    for idx in range(ARC_ANGLES):
        theta = idx * math.pi / ARC_ANGLES
        u = gx * math.cos(theta) + gy * math.sin(theta)
        v = -gx * math.sin(theta) + gy * math.cos(theta)
        kern = np.exp(-0.5 * (v / 0.85) ** 2) * np.exp(-0.5 * (u / 2.8) ** 2)
        norm_val = math.sqrt(float(np.sum(kern**2)))
        kernels.append(np.asarray(kern / max(norm_val, 1e-12), dtype=np.float64))
    return kernels


def _build_autocorr_matrix(rk: Floats, size: int) -> Floats:
    kh, kw = rk.shape
    ry, rx = kh // 2, kw // 2
    yy, xx = np.mgrid[:size, :size]
    yf, xf = yy.ravel(), xx.ravel()
    dy = yf[:, None] - yf[None, :]
    dx = xf[:, None] - xf[None, :]
    inside = (np.abs(dy) <= ry) & (np.abs(dx) <= rx)
    mat = np.zeros((size * size, size * size), dtype=np.float64)
    mat[inside] = rk[dy[inside] + ry, dx[inside] + rx]
    return mat


def _prewhiten_kernel(kern: Floats, psd: Floats) -> Floats:
    p = PREWHITEN_FFT_SIZE
    k_pad = np.zeros((p, p), dtype=np.float64)
    th, tw = kern.shape
    k_pad[:th, :tw] = kern
    k_pad = np.roll(k_pad, (-(th // 2), -(tw // 2)), axis=(0, 1))
    w_full = np.fft.irfft2(np.fft.rfft2(k_pad) / psd, s=(p, p))
    w_shift = np.fft.fftshift(w_full)
    center = p // 2
    half = PREWHITEN_KERNEL_SIZE // 2
    return np.asarray(
        w_shift[center - half : center + half + 1, center - half : center + half + 1],
        dtype=np.float64,
    ).copy()


def _quad_sigma(k_flat: Floats, r_mat: Floats) -> float:
    quad = float(k_flat @ (r_mat @ k_flat))
    return math.sqrt(max(quad, float(np.sum(k_flat**2)) * MIN_QUAD_REL_FLOOR, 1e-12))


@lru_cache(maxsize=1)
def _arc_mc_normals() -> Floats:
    return np.random.default_rng(12345).standard_normal((_ARC_MC_SAMPLES, ARC_ANGLES))


def _border_sigma_table(w_pt: Floats, r_mat: Floats) -> Floats:
    size = w_pt.shape[0]
    half = size // 2
    table = np.empty((half + 1, half + 1), dtype=np.float64)
    for dy in range(half + 1):
        for dx in range(half + 1):
            mask = np.zeros((size, size), dtype=np.float64)
            mask[half - dy :, half - dx :] = 1.0
            table[dy, dx] = _quad_sigma((w_pt * mask).ravel(), r_mat)
    return table


def _psd_from_autocorr(rk: Floats) -> Floats:
    p = PREWHITEN_FFT_SIZE
    r_pad = np.zeros((p, p), dtype=np.float64)
    kh, kw = rk.shape
    r_pad[:kh, :kw] = rk
    r_pad = np.roll(r_pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.maximum(np.real(np.fft.rfft2(r_pad)), PREWHITEN_PSD_FLOOR)


def floor_autocorr_psd(rk: Floats) -> Floats:
    """Shrink towards white noise until the PSD is positive definite."""
    half = rk.shape[0] // 2
    p = PREWHITEN_FFT_SIZE
    pad = np.zeros((p, p), dtype=np.float64)
    pad[: rk.shape[0], : rk.shape[1]] = rk
    rolled = np.roll(pad, (-half, -half), axis=(0, 1))
    psd_min = float(np.min(np.fft.fft2(rolled).real))
    if psd_min >= PREWHITEN_PSD_FLOOR:
        return rk
    lam = (PREWHITEN_PSD_FLOOR - psd_min) / (1.0 - psd_min)
    out = (1.0 - lam) * rk
    out[half, half] += lam
    return out


def _calibrate_arc_bank(psd: Floats, r_mat: Floats) -> tuple[Floats, float, float]:
    w_arcs = np.stack(
        [_prewhiten_kernel(ak, psd) for ak in _arc_ridge_kernels()], axis=0
    )
    wf = w_arcs.reshape(ARC_ANGLES, -1)
    cov = wf @ r_mat @ wf.T
    sig_arcs = np.sqrt(
        np.maximum(
            np.maximum(np.diag(cov), MIN_QUAD_REL_FLOOR * np.sum(wf**2, axis=1)), 1e-12
        )
    )
    corr = cov / (sig_arcs[:, None] * sig_arcs[None, :])
    chol = np.linalg.cholesky(corr + 1e-9 * np.eye(ARC_ANGLES))
    arc_max = np.max(_arc_mc_normals() @ chol.T, axis=1)
    return (
        w_arcs / sig_arcs[:, None, None],
        float(np.mean(arc_max)),
        max(float(np.std(arc_max)), 1e-6),
    )


@lru_cache(maxsize=64)
def _cached_band_filters(
    rk_bytes: bytes, rk_shape: tuple[int, int], fwhm_q: float
) -> _BandFilterCache:
    rk = floor_autocorr_psd(np.frombuffer(rk_bytes, dtype=np.float64).reshape(rk_shape))
    psd = _psd_from_autocorr(rk)
    r_mat = _build_autocorr_matrix(rk, PREWHITEN_KERNEL_SIZE)
    pk = _gaussian_psf_kernel(fwhm_q)
    w_pt = _prewhiten_kernel(pk, psd)
    sig_pt = _quad_sigma(w_pt.ravel(), r_mat)
    arc_norm, arc_mean, arc_std = _calibrate_arc_bank(psd, r_mat)
    bank_norm = np.concatenate([(w_pt / sig_pt)[None, :, :], arc_norm], axis=0)
    return _BandFilterCache(
        pk=pk,
        w_pt=w_pt,
        sig_pt=sig_pt,
        border_sig_pt=_border_sigma_table(w_pt, r_mat),
        r_mat=r_mat,
        bank_norm=bank_norm,
        arc_mean=arc_mean,
        arc_std=arc_std,
    )


@lru_cache(maxsize=64)
def _cached_bank_fft(
    rk_key: tuple[bytes, tuple[int, int], float],
    fft_shape: tuple[int, int],
) -> npt.NDArray[np.complex128]:
    filt = _cached_band_filters(*rk_key)
    return np.asarray(
        rfft2(filt.bank_norm[:, ::-1, ::-1], s=fft_shape, axes=(-2, -1)),
        dtype=np.complex128,
    )


@lru_cache(maxsize=64)
def _cached_pk_fft(
    fwhm_q: float, fft_shape: tuple[int, int]
) -> npt.NDArray[np.complex128]:
    pk = _gaussian_psf_kernel(fwhm_q)
    return np.asarray(rfft2(pk[::-1, ::-1], s=fft_shape), dtype=np.complex128)


def _correlate_with_fft(
    image: Floats,
    k_fft: npt.NDArray[np.complex128],
    *,
    k_size: int,
    fft_shape: tuple[int, int],
) -> Floats:
    h, w = image.shape
    half = k_size // 2
    img_fft = rfft2(image, s=fft_shape)
    prod = img_fft[None, :, :] * k_fft if k_fft.ndim == NDIM_3D else img_fft * k_fft
    out = irfft2(prod, s=fft_shape, axes=(-2, -1))
    if k_fft.ndim == NDIM_3D:
        return np.asarray(out[:, half : half + h, half : half + w], dtype=np.float64)
    return np.asarray(out[half : half + h, half : half + w], dtype=np.float64)


def _box_sum_sat(arr: Floats, size: int) -> Floats:
    h, w = arr.shape
    half = size // 2
    padded = np.pad(arr, ((half + 1, half), (half + 1, half)), mode="constant")
    sat = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    return np.asarray(
        sat[size : size + h, size : size + w]
        - sat[:h, size : size + w]
        - sat[size : size + h, :w]
        + sat[:h, :w],
        dtype=np.float64,
    )


def _bartlett_eta_corr(r_k: Floats) -> float:
    rk = np.asarray(r_k, dtype=np.float64)
    kh, kw = rk.shape
    dy = np.arange(-(kh // 2), kh // 2 + 1, dtype=np.float64)[:, None]
    dx = np.arange(-(kw // 2), kw // 2 + 1, dtype=np.float64)[None, :]
    bart = np.maximum(0.0, 1.0 - np.abs(dy) / PATCH_CHI2_SIZE) * np.maximum(
        0.0, 1.0 - np.abs(dx) / PATCH_CHI2_SIZE
    )
    return max(1.0, float(np.sum(bart * (rk**2))))


def _satterthwaite_chi2_z(
    z_band: Floats, valid: npt.NDArray[np.bool_], r_k: Floats
) -> Floats:
    """Compute a Bartlett-weighted Satterthwaite Wilson-Hilferty patch chi2 Z-map."""
    eta_corr = _bartlett_eta_corr(r_k)
    sum_z2 = _box_sum_sat(np.where(valid, z_band**2, 0.0), PATCH_CHI2_SIZE)
    cnt = _box_sum_sat(valid.astype(np.float64), PATCH_CHI2_SIZE)
    nu_eff = np.maximum(cnt / eta_corr, 1.0)
    x_ratio = np.maximum(sum_z2 / np.maximum(cnt, 1.0), 1e-9)
    two_over_9nu = 2.0 / (9.0 * nu_eff)
    wh = (np.cbrt(x_ratio) - (1.0 - two_over_9nu)) / np.sqrt(two_over_9nu)
    return np.asarray(
        np.where(valid & (cnt >= MIN_CHI2_PIX), wh, 0.0), dtype=np.float64
    )


def _extreme_loo_diff(s_sorted: Floats, k_vec: npt.NDArray[np.intp]) -> Floats:
    """Compute exact O(N) extreme leave-one-out median diffs on sorted (C, N) arrays."""
    c_max, n_pix = s_sorted.shape
    idx_n = np.arange(n_pix)
    k_c = np.maximum(k_vec, MIN_CHROM_BANDS)
    half = k_c // 2
    is_odd = (k_c % 2) == 1
    med_lo = np.where(
        is_odd,
        0.5
        * (s_sorted[half, idx_n] + s_sorted[np.minimum(half + 1, c_max - 1), idx_n]),
        s_sorted[half, idx_n],
    )
    med_hi = np.where(
        is_odd,
        0.5 * (s_sorted[half - 1, idx_n] + s_sorted[half, idx_n]),
        s_sorted[half - 1, idx_n],
    )
    diff_lo = s_sorted[0, idx_n] - med_lo
    diff_hi = s_sorted[k_c - 1, idx_n] - med_hi
    return np.asarray(
        np.where(np.abs(diff_hi) >= np.abs(diff_lo), diff_hi, diff_lo), dtype=np.float64
    )


@lru_cache(maxsize=MAX_CHROM_TABLE_K)
def _chrom_null_knots(k_val: int) -> tuple[Floats, Floats]:
    rng = np.random.default_rng(202500 + k_val)
    samples = np.sort(rng.standard_normal((k_val, _CHROM_MC_SAMPLES)), axis=0)
    k_vec = np.full(_CHROM_MC_SAMPLES, k_val, dtype=np.intp)
    raw = np.abs(_extreme_loo_diff(samples, k_vec))
    probs = np.linspace(0.0, 0.999, _CHROM_KNOTS)
    x_knots = np.quantile(raw, probs).astype(np.float64)
    z_knots = np.asarray(norm.ppf(0.5 + 0.5 * probs), dtype=np.float64)
    z_knots[0] = 0.0
    return x_knots, z_knots


def _calibrate_k_subset(raw_sub: Floats, kv: int) -> Floats:
    x_knots, z_knots = _chrom_null_knots(min(kv, MAX_CHROM_TABLE_K))
    shift = (
        math.sqrt(2.0 * math.log(kv)) - math.sqrt(2.0 * math.log(MAX_CHROM_TABLE_K))
        if kv > MAX_CHROM_TABLE_K
        else 0.0
    )
    adj = np.maximum(np.abs(raw_sub) - shift, 0.0)
    x_max, z_max = float(x_knots[-1]), float(z_knots[-1])
    z_abs = np.where(
        adj <= x_max, np.interp(adj, x_knots, z_knots), z_max + (adj - x_max)
    )
    return np.asarray(np.copysign(z_abs, raw_sub), dtype=np.float64)


def _calibrate_chromatic_map(s_pt: Floats, valid_b: npt.NDArray[np.bool_]) -> Floats:
    """Map signed K_valid-calibrated null order-statistic chromatic excess/trough."""
    c, h, w = s_pt.shape
    if c < MIN_CHROM_BANDS:
        return np.zeros((h, w), dtype=np.float64)
    s_sorted = np.sort(np.where(valid_b, s_pt, np.inf), axis=0).reshape(c, h * w)
    k_flat = np.sum(valid_b, axis=0, dtype=np.intp).ravel()
    raw = _extreme_loo_diff(s_sorted, k_flat)
    out = np.zeros(h * w, dtype=np.float64)
    for k_val in np.unique(k_flat):
        kv = int(k_val)
        if kv >= MIN_CHROM_BANDS:
            sel = k_flat == kv
            out[sel] = _calibrate_k_subset(raw[sel], kv)
    return out.reshape(h, w)


def _rescale_hole_pixels(
    pt_map: Floats,
    valid_f: Floats,
    *,
    hole_mask: npt.NDArray[np.bool_],
    filt: _BandFilterCache,
) -> Floats:
    ys, xs = np.nonzero(hole_mask)
    if len(ys) == 0:
        return pt_map
    half = PREWHITEN_KERNEL_SIZE // 2
    padded = np.pad(valid_f, half, mode="constant")
    w_flat = filt.w_pt.ravel()
    patches = np.stack([
        padded[
            int(y_i) : int(y_i) + PREWHITEN_KERNEL_SIZE,
            int(x_i) : int(x_i) + PREWHITEN_KERNEL_SIZE,
        ].ravel()
        for y_i, x_i in zip(ys, xs, strict=True)
    ])
    w_m = patches * w_flat[None, :]
    quad = np.sum((w_m @ filt.r_mat) * w_m, axis=1)
    sig_loc = np.sqrt(
        np.maximum(np.maximum(quad, MIN_QUAD_REL_FLOOR * np.sum(w_m**2, axis=1)), 1e-12)
    )
    out = pt_map.copy()
    out[ys, xs] *= filt.sig_pt / sig_loc
    return out


def _rescale_border_pixels(
    pt_map: Floats, border_only: npt.NDArray[np.bool_], filt: _BandFilterCache
) -> Floats:
    if not np.any(border_only):
        return pt_map
    h, w = pt_map.shape
    half = PREWHITEN_KERNEL_SIZE // 2
    dy_min = np.minimum(np.arange(h), np.arange(h - 1, -1, -1))
    dx_min = np.minimum(np.arange(w), np.arange(w - 1, -1, -1))
    sig_b = filt.border_sig_pt[
        np.minimum(dy_min, half)[:, None], np.minimum(dx_min, half)[None, :]
    ]
    return np.where(border_only, pt_map * (filt.sig_pt / sig_b), pt_map)


def _pt_coverage_mask(
    valid_band: npt.NDArray[np.bool_],
    valid_f: Floats,
    *,
    fwhm_q: float,
    pk_size: int,
) -> npt.NDArray[np.bool_]:
    h, w = valid_band.shape
    fft_pk = (next_fast_len(h + pk_size - 1), next_fast_len(w + pk_size - 1))
    cov = _correlate_with_fft(
        valid_f, _cached_pk_fft(fwhm_q, fft_pk), k_size=pk_size, fft_shape=fft_pk
    )
    return np.asarray(valid_band & (cov >= MIN_PT_COVERAGE), dtype=bool)


def _apply_pt_variance_mask(
    pt_raw: Floats,
    valid_band: npt.NDArray[np.bool_],
    filt: _BandFilterCache,
    *,
    fwhm_q: float,
) -> tuple[Floats, npt.NDArray[np.bool_]]:
    h, w = pt_raw.shape
    valid_f = valid_band.astype(np.float64)
    pt_ok = _pt_coverage_mask(
        valid_band, valid_f, fwhm_q=fwhm_q, pk_size=filt.pk.shape[0]
    )
    cnt_kw = _box_sum_sat(valid_f, PREWHITEN_KERNEL_SIZE)
    box_area = _box_sum_sat(np.ones((h, w), dtype=np.float64), PREWHITEN_KERNEL_SIZE)
    kw_area = float(PREWHITEN_KERNEL_SIZE * PREWHITEN_KERNEL_SIZE)
    small_stamp = h < PREWHITEN_KERNEL_SIZE or w < PREWHITEN_KERNEL_SIZE
    border_only = (
        pt_ok
        & (not small_stamp)
        & (cnt_kw >= box_area - 0.5)
        & (cnt_kw < kw_area - 0.5)
    )
    pt_map = _rescale_border_pixels(pt_raw.copy(), border_only, filt)
    hole_mask = pt_ok & (small_stamp | (cnt_kw < box_area - 0.5))
    pt_map = _rescale_hole_pixels(pt_map, valid_f, hole_mask=hole_mask, filt=filt)
    return np.where(pt_ok, pt_map, 0.0), pt_ok


def _band_whitened_maps(
    z_band: Floats,
    valid_band: npt.NDArray[np.bool_],
    *,
    rk: Floats,
    fwhm_px: float,
) -> tuple[Floats, Floats, Floats]:
    rk64 = np.ascontiguousarray(rk, dtype=np.float64)
    fwhm_q = round(fwhm_px, 4)
    rk_key = (rk64.tobytes(), (rk64.shape[0], rk64.shape[1]), fwhm_q)
    filt = _cached_band_filters(*rk_key)
    fft_shape = (
        next_fast_len(z_band.shape[0] + PREWHITEN_KERNEL_SIZE - 1),
        next_fast_len(z_band.shape[1] + PREWHITEN_KERNEL_SIZE - 1),
    )
    z_clean = np.where(valid_band, z_band, 0.0)
    resp = _correlate_with_fft(
        z_clean,
        _cached_bank_fft(rk_key, fft_shape),
        k_size=PREWHITEN_KERNEL_SIZE,
        fft_shape=fft_shape,
    )
    s_pt, pt_ok = _apply_pt_variance_mask(resp[0], valid_band, filt, fwhm_q=fwhm_q)
    arc_cal = (np.max(resp[1:], axis=0) - filt.arc_mean) / filt.arc_std
    return (
        s_pt,
        np.where(pt_ok, arc_cal, 0.0),
        _satterthwaite_chi2_z(z_clean, valid_band, rk64),
    )


def _compute_z_res(
    f_arr: Floats,
    fh_arr: Floats,
    w_arr: Floats,
    *,
    ctx: LocalizationContext,
) -> tuple[Floats, npt.NDArray[np.bool_]]:
    valid = (
        np.isfinite(f_arr) & np.isfinite(fh_arr) & np.isfinite(w_arr) & (w_arr > 0.0)
    )
    var_tot = total_pixel_variance(
        fh_arr, w_arr, g_eff=ctx.g_eff, alpha_sys=DEFAULT_ALPHA_SYS
    ).astype(np.float64)
    if ctx.var_epi is not None:
        ve = np.asarray(ctx.var_epi, dtype=np.float64)
        valid &= np.isfinite(ve)
        var_tot = var_tot + np.where(np.isfinite(ve), np.maximum(ve, 0.0), 0.0)
    z_res = np.where(
        valid, (f_arr - fh_arr) / np.sqrt(np.maximum(var_tot, MIN_VALID_VAR)), 0.0
    )
    return z_res, valid


def whitened_localization_maps(
    flux: npt.NDArray[np.floating[Any]],
    flux_hat: npt.NDArray[np.floating[Any]],
    wht_cal: npt.NDArray[np.floating[Any]],
    *,
    ctx: LocalizationContext,
) -> dict[str, Float32s]:
    """Compute Engine 3C Fourier pre-whitened optimal localisation maps."""
    z_res, valid = _compute_z_res(
        np.asarray(flux, dtype=np.float64),
        np.asarray(flux_hat, dtype=np.float64),
        np.asarray(wht_cal, dtype=np.float64),
        ctx=ctx,
    )
    rk_arr = np.asarray(ctx.autocorr_9x9, dtype=np.float64)
    fwhm_arr = np.asarray(ctx.fwhm_px, dtype=np.float64)
    s_pt = np.zeros_like(z_res)
    s_arc = np.zeros_like(z_res)
    z_chi2 = np.zeros_like(z_res)
    for b in range(z_res.shape[0]):
        rk = rk_arr[b] if rk_arr.ndim == NDIM_3D else rk_arr
        s_pt[b], s_arc[b], z_chi2[b] = _band_whitened_maps(
            z_res[b], valid[b], rk=rk, fwhm_px=float(fwhm_arr[b])
        )
    return {
        "s_pt": s_pt.astype(np.float32),
        "s_arc": s_arc.astype(np.float32),
        "z_chi2": z_chi2.astype(np.float32),
        "s_chrom": _calibrate_chromatic_map(s_pt, valid).astype(np.float32),
        "z_res": z_res.astype(np.float32),
    }
