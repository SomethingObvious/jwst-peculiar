"""Provide Engine 3 base host subtraction and 3C maps.

This module also defines the ~21M pure-checkerboard heteroscedastic U-Net.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import maximum_filter
from scipy.special import ndtri
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812 F is the PyTorch functional alias.
from typing_extensions import override

from jwst_peculiar.tierb.backbone import NUM_CORE_STREAMS
from jwst_peculiar.tierb.harmonize import (
    CANONICAL_F0,
    DEFAULT_ALPHA_SYS,
    MIN_VALID_WHT,
    total_pixel_variance,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]
    Float32s = npt.NDArray[np.float32]

E3C_COLS: tuple[str, ...] = (
    "s_pt_xband_coinc",
    "s_pt_intra_coinc",
    "s_arc_best",
    "z_chi2_best",
    "s_chrom_full",
)
E3C_NUM_COLS = len(E3C_COLS)
E3C_MAX_BANDS_V7 = 24
ARC_ANGLES = 8
ARC_CURVED_RADIUS_PX = 5.0
ARC_KERNEL_SIZE = 13
PREWHITEN_KERNEL_SIZE = 13
PREWHITEN_FFT_SIZE = 32
PREWHITEN_PSD_FLOOR = 0.05
AUTOCORR_MAT_EIG_FLOOR = 0.01
MIN_QUAD_REL_FLOOR = 1e-4
PATCH_CHI2_SIZE = 7
MIN_VALID_VAR = 1e-24
CHECKER_CORE = 8
CHECKER_GUARD = 2
MIN_CHI2_PIX = 4.0
MIN_CHROM_BANDS = 3
CHROM_SYS_FRAC = 0.05
CHROM_POWER_BETAS = (-2.0, -1.0, 1.0, 2.0)
MIN_RING_PIX = 12
MIN_OUTER_RING_PIX = 4
INNER_RING_LIMIT = 2
MIN_PT_COVERAGE = 0.5
NDIM_3D = 3
_ARC_MC_SAMPLES = 8192
_TWO_RINGS = 2
_MIN_COINC_BANDS = 2
_CR_Z_THRESH = 2.5
_CR_PEAK_Z_THRESH = 3.5
_CR_MIN_CHI2_PIX = 3.0
_CR_SUPPORT_FRAC = 0.12
PSF_MASK_THRESH = 0.5
_SATTERTHWAITE_MIN_STD = 1e-6


@dataclass(frozen=True)
class LocalizationContext:
    """Hold noise, PSF, and autocorrelation parameters for Engine 3C maps."""

    autocorr_9x9: npt.NDArray[np.floating[Any]]
    fwhm_px: npt.NDArray[np.floating[Any]]
    var_epi: npt.NDArray[np.floating[Any]] | None = None
    lam_um: npt.NDArray[np.floating[Any]] | None = None
    curved_arcs: bool = False
    support_fwhm_px: npt.NDArray[np.floating[Any]] | None = None


@dataclass(frozen=True)
class ResidualUNetConfig:
    """Configure the Engine 3 checkerboard-masked heteroscedastic ConvNeXt-U-Net."""

    base_ch: int = 96
    in_ch: int = 4
    meta_dim: int = 6
    ch_mults: tuple[int, ...] = (1, 2, 4, 8)
    blocks_per_stage: int = 3
    mode: str = "single"
    cbpa_scales: tuple[int, ...] = ()
    fused_rmsnorm: bool = False
    random_grid_offset: bool = False

    @property
    def is_v7(self) -> bool:
        """Return whether this preset uses the v7 5+-channel validity input."""
        return self.in_ch >= 5  # noqa: PLR2004 v7 adds a pixel-validity channel.


RESIDUAL_PRESETS: dict[str, ResidualUNetConfig] = {
    "tiny": ResidualUNetConfig(
        base_ch=16,
        ch_mults=(1, 2),
        blocks_per_stage=1,
    ),
    "het_35m": ResidualUNetConfig(
        base_ch=96,
        ch_mults=(1, 2, 4, 8),
        blocks_per_stage=3,
    ),
    "het_75m": ResidualUNetConfig(
        base_ch=160,
        ch_mults=(1, 2, 4, 8),
        blocks_per_stage=4,
    ),
    "het_35m_v7": ResidualUNetConfig(
        base_ch=96,
        in_ch=5,
        meta_dim=6,
        ch_mults=(1, 2, 4, 8),
        blocks_per_stage=3,
        mode="single",
        fused_rmsnorm=True,
        random_grid_offset=True,
    ),
    "het_35m_ctx": ResidualUNetConfig(
        base_ch=96,
        in_ch=8,
        meta_dim=8,
        ch_mults=(1, 2, 4, 8),
        blocks_per_stage=3,
        mode="ctx_stem",
        fused_rmsnorm=True,
        random_grid_offset=True,
    ),
    "xband_dual_24m": ResidualUNetConfig(
        base_ch=96,
        in_ch=5,
        meta_dim=8,
        ch_mults=(1, 2, 4, 8),
        blocks_per_stage=3,
        mode="xband_cbpa",
        cbpa_scales=(16, 8),
        fused_rmsnorm=True,
        random_grid_offset=True,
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
    curved_mean: float
    curved_std: float
    eta_corr: float


class _ArcGateOpts(NamedTuple):
    iso_ratio: float
    pt_mask_size: int
    has_core: bool | Callable[[], bool]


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
    r_vals = sorted_r[starts].copy()
    r_vals.setflags(write=False)
    groups = tuple(g.copy() for g in np.split(order, splits))
    for g in groups:
        g.setflags(write=False)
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


def make_guarded_checkerboard_masks(  # noqa: PLR0913 Grid offset options are keyword-only.
    height: int = 64,
    width: int = 64,
    *,
    core: int = CHECKER_CORE,
    guard: int = CHECKER_GUARD,
    offset_y: int = 0,
    offset_x: int = 0,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Return 4-phase (score_masks, context_masks) with a 2-pixel PSF guard ring."""
    score = np.zeros((4, height, width), dtype=bool)
    ctx = np.zeros((4, height, width), dtype=bool)
    gy, gx = np.mgrid[:height, :width]
    by = (gy + (offset_y % core)) // core
    bx = (gx + (offset_x % core)) // core
    size = 2 * guard + 1
    for phase in range(4):
        s_mask = ((by % 2) == (phase // 2)) & ((bx % 2) == (phase % 2))
        score[phase] = s_mask
        ctx[phase] = maximum_filter(s_mask, size=size, mode="constant", cval=False)
    return score, ctx


def unet_aleatoric_variance(
    flux: torch.Tensor,
    wht: torch.Tensor,
    *,
    cfg: ResidualUNetConfig,
    mu_hat: torch.Tensor | None = None,
    blend_weight: float = 0.0,
) -> torch.Tensor:
    """Return canonical asinh-space aleatoric variance for v6 or v7 U-Nets."""
    if cfg.is_v7:
        return asinh_aleatoric_variance(
            flux, wht, mu_hat=mu_hat, blend_weight=blend_weight
        )
    return 1.0 / (wht.clamp(min=1e-6) * (CANONICAL_F0**2 + flux.square()))


class UnetRawBatch(NamedTuple):
    """Named tuple carrying raw flux, weight, batch index, and stream ID for U-Net."""

    flux: torch.Tensor
    wht: torch.Tensor
    batch_idx: torch.Tensor
    stream_id: torch.Tensor


def _attach_v7_unet_inputs(
    base: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    cfg: ResidualUNetConfig,
    raw: UnetRawBatch | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ctx_opts: tuple[tuple[torch.Tensor, torch.Tensor] | None, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    vis, meta, c_m = base
    flux, wht, b_idx, s_id = raw
    valid = ((wht > 0.0) & torch.isfinite(flux)).to(dtype=vis.dtype).unsqueeze(1)
    vis = torch.cat([vis, valid * c_m], dim=1)
    if cfg.mode == "ctx_stem":
        cross, has_c = (
            build_cross_arm_context(
                flux,
                wht,
                m_opt=meta,
                batch_idx=b_idx,
                stream_id=s_id,
                max_shift_px=ctx_opts[1],
            )
            if ctx_opts[0] is None
            else ctx_opts[0]
        )
        return (
            torch.cat([vis, cross.to(dtype=vis.dtype)], dim=1),
            torch.cat([meta, has_c.to(dtype=meta.dtype)], dim=1),
        )
    if cfg.mode == "xband_cbpa":
        zeros = torch.zeros((len(flux), 2), device=meta.device, dtype=meta.dtype)
        return vis, torch.cat([meta, zeros], dim=1)
    return vis, meta


def prepare_unet_inputs(
    x4_meta: tuple[torch.Tensor, torch.Tensor],
    ctx_mask: torch.Tensor,
    cfg: ResidualUNetConfig,
    *,
    raw: UnetRawBatch
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    ctx_opts: tuple[tuple[torch.Tensor, torch.Tensor] | None, float] = (None, 0.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble masked U-Net spatial and metadata inputs for training and inference."""
    x4, meta = x4_meta
    c_m = (~ctx_mask).to(dtype=x4.dtype)
    vis = x4 * c_m
    if cfg.is_v7:
        if raw is None:
            msg = (
                "v7 ResidualUNetConfig requires raw=(flux, wht, batch_idx, stream_id)."
            )
            raise ValueError(msg)
        vis, meta = _attach_v7_unet_inputs(
            (vis, meta, c_m), cfg=cfg, raw=raw, ctx_opts=ctx_opts
        )
    if x4.device.type == "cuda":
        vis = vis.contiguous(memory_format=torch.channels_last)
    return vis, meta


def asinh_aleatoric_variance(
    flux_var: torch.Tensor,
    wht: torch.Tensor,
    *,
    alpha_sys: float = DEFAULT_ALPHA_SYS,
    mu_hat: torch.Tensor | None = None,
    blend_weight: float = 0.0,
) -> torch.Tensor:
    """Transform physical pixel variance W^-1 + (alpha_sys * f)^2 into asinh space."""
    f_f = flux_var.float()
    if mu_hat is not None and blend_weight > 0.0:
        f_hat = CANONICAL_F0 * torch.sinh(mu_hat.detach().float().clamp(-12.0, 12.0))
        bw = min(max(float(blend_weight), 0.0), 1.0)
        f_f = (1.0 - bw) * f_f + bw * f_hat
    w_f = wht.float().clamp(min=MIN_VALID_WHT)
    var_f = (1.0 / w_f) + (alpha_sys * f_f).square()
    return var_f / (CANONICAL_F0**2 + f_f.square())


def _shift_spatial_tensor(x: torch.Tensor, dy: float, dx: float) -> torch.Tensor:
    if dy == 0.0 and dx == 0.0:
        return x
    n, _, h, w = x.shape
    theta = torch.zeros((n, 2, 3), device=x.device, dtype=torch.float32)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = -2.0 * dx / max(w - 1, 1)
    theta[:, 1, 2] = -2.0 * dy / max(h - 1, 1)
    grid = F.affine_grid(theta, list(x.size()), align_corners=True)
    return F.grid_sample(
        x.float(), grid, mode="bilinear", padding_mode="border", align_corners=True
    ).to(dtype=x.dtype)


def _accumulate_arm_maps(
    flux: torch.Tensor,
    wht: torch.Tensor,
    *,
    m_opt: torch.Tensor,
    slot: torch.Tensor,
    n_slots: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, h, w = flux.device, flux.shape[1], flux.shape[2]
    valid = torch.isfinite(flux) & torch.isfinite(wht) & (wht > 0.0)
    f_c = torch.where(valid, flux.float(), 0.0)
    w_c = torch.where(valid, wht.float(), 0.0)
    w_sum = torch.zeros((n_slots, h, w), device=dev).index_add_(0, slot, w_c)
    fw_sum = torch.zeros((n_slots, h, w), device=dev).index_add_(0, slot, f_c * w_c)
    w_mean = w_c.mean(dim=(1, 2))
    lam_w = torch.zeros((n_slots,), device=dev).index_add_(0, slot, w_mean)
    lam_num = torch.zeros((n_slots,), device=dev).index_add_(
        0, slot, m_opt[:, 0].float() * w_mean
    )
    return w_sum, fw_sum, lam_w, lam_num


def build_cross_arm_context(  # noqa: PLR0913 Context builder inputs are explicit.
    flux: torch.Tensor,
    wht: torch.Tensor,
    *,
    m_opt: torch.Tensor,
    batch_idx: torch.Tensor,
    stream_id: torch.Tensor,
    max_shift_px: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 3-channel opposite-arm context (asinh flux, log wht, eff log lam)."""
    n = flux.shape[0]
    if n > 0 and int(stream_id.max().item()) >= NUM_CORE_STREAMS:
        msg = "Cross-arm context requires core bands only (stream_id < 2)."
        raise ValueError(msg)
    n_slots = (int(batch_idx.max().item()) + 1) * 2 if n > 0 else 0
    w_sum, fw_sum, lam_w, lam_num = _accumulate_arm_maps(
        flux, wht, m_opt=m_opt, slot=batch_idx * 2 + stream_id, n_slots=n_slots
    )
    opp = batch_idx * 2 + (1 - stream_id)
    has_opp = (w_sum[opp] > 0.0).float()
    ctx3 = torch.stack(
        [
            has_opp
            * torch.asinh(fw_sum[opp] / w_sum[opp].clamp(min=1e-12) / CANONICAL_F0),
            has_opp
            * (0.5 * torch.log((w_sum[opp] * 100.0).clamp(min=1e-12))).clamp(-8.0, 8.0),
            has_opp * (lam_num[opp] / lam_w[opp].clamp(min=1e-12))[:, None, None],
        ],
        dim=1,
    )
    if max_shift_px > 0.0 and n > 0:
        shift = torch.empty((2,)).uniform_(-max_shift_px, max_shift_px)
        ctx3 = _shift_spatial_tensor(
            ctx3, float(shift[0].item()), float(shift[1].item())
        )
    opp_has = (lam_w[opp] > 0.0).float()
    return ctx3.to(dtype=flux.dtype), torch.stack(
        [opp_has, opp_has * (lam_num[opp] / lam_w[opp].clamp(min=1e-12))], dim=-1
    )


class _ChannelRMSNorm2d(nn.Module):
    """Apply FP32 channel-wise RMSNorm with zero spatial GroupNorm seam leakage."""

    def __init__(self, ch: int, eps: float = 1e-6, *, fused: bool = False) -> None:
        super().__init__()
        self.ch = ch
        self.weight = nn.Parameter(torch.ones(1, ch, 1, 1))
        self.eps = eps
        self.fused = fused

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            nhwc = x.permute(0, 2, 3, 1)
            normed = F.rms_norm(
                nhwc,
                (self.ch,),
                self.weight.view(self.ch).to(dtype=nhwc.dtype),
                self.eps,
            )
            return normed.permute(0, 3, 1, 2)
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(dtype=x.dtype)


class _CrossBandPixelAttention(nn.Module):
    """Attend across bands of the same object per spatial cell using FP32 softmax."""

    def __init__(self, ch: int, num_heads: int = 4) -> None:
        super().__init__()
        attn_dim = max(num_heads * 8, ch // 2)
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.attn_dim = self.num_heads * self.head_dim
        self.norm = _ChannelRMSNorm2d(ch, fused=True)
        self.qkv = nn.Conv2d(ch, 3 * self.attn_dim, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(self.attn_dim, ch, kernel_size=1, bias=False)
        self.ls = nn.Parameter(torch.full((1, ch, 1, 1), 1e-4))

    def _pack_by_object(
        self, feat: torch.Tensor, batch_idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = int(batch_idx.max().item()) + 1
        counts = torch.bincount(batch_idx, minlength=bsz)
        k_max = max(int(counts.max().item()), 1)
        order = torch.argsort(batch_idx, stable=True)
        offsets = torch.cumsum(counts, dim=0) - counts
        pos = torch.empty_like(batch_idx)
        pos[order] = (
            torch.arange(batch_idx.shape[0], device=batch_idx.device)
            - offsets[batch_idx[order]]
        )
        _, c, h, w = feat.shape
        packed = feat.new_zeros((bsz, k_max, c, h, w))
        packed[batch_idx, pos] = feat
        valid = torch.zeros((bsz, k_max), device=feat.device, dtype=torch.bool)
        valid[batch_idx, pos] = True
        return packed, valid, pos

    def _attend_fp32(
        self, packed: torch.Tensor, valid: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        bsz, k_max, _, h, w = packed.shape
        # Explicit FP32-softmax matmul avoids cuDNN SDP float-mask issues.
        q, k, v = (
            t.transpose(1, 2)
            for t in packed
            .permute(0, 3, 4, 1, 2)
            .reshape(bsz * h * w, k_max, 3, self.num_heads, self.head_dim)
            .unbind(dim=2)
        )
        with torch.amp.autocast(device_type=packed.device.type, enabled=False):
            logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(
                self.head_dim
            )
            k_mask = (
                valid[:, None, None, :]
                .expand(bsz, h, w, k_max)
                .reshape(bsz * h * w, 1, 1, k_max)
            )
            out_hw = torch.matmul(
                F.softmax(logits.masked_fill(~k_mask, -1e9), dim=-1), v.float()
            ).to(dtype=dtype)
        return (
            out_hw
            .transpose(1, 2)
            .reshape(bsz, h, w, k_max, self.attn_dim)
            .permute(0, 3, 4, 1, 2)
        )

    @override
    def forward(
        self,
        x: torch.Tensor,
        batch_idx: torch.Tensor | None,
        stream_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if batch_idx is None or x.shape[0] <= 1:
            return x
        if stream_id is not None and int(stream_id.max().item()) >= NUM_CORE_STREAMS:
            msg = "Cross-band attention requires core bands only (stream_id < 2)."
            raise ValueError(msg)
        packed, valid, pos = self._pack_by_object(self.qkv(self.norm(x)), batch_idx)
        out_p = self._attend_fp32(packed, valid, x.dtype)
        return cast("torch.Tensor", x + self.ls * self.proj(out_p[batch_idx, pos]))


class _ConvNeXtBlock(nn.Module):
    def __init__(self, ch: int, meta_dim: int, *, fused_norm: bool = False) -> None:
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, kernel_size=5, padding=2, groups=ch)
        self.norm = _ChannelRMSNorm2d(ch, fused=fused_norm)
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
    def __init__(
        self, ch: int, meta_dim: int, depth: int, *, fused_norm: bool = False
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            _ConvNeXtBlock(ch, meta_dim, fused_norm=fused_norm) for _ in range(depth)
        ])

    @override
    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h, meta)
        return h


class HeteroscedasticResidualUNet(nn.Module):
    """Implement a multi-stage heteroscedastic ConvNeXt-U-Net for host modelling."""

    def __init__(self, cfg: ResidualUNetConfig | None = None) -> None:
        super().__init__()
        self.cfg = ResidualUNetConfig() if cfg is None else cfg
        chs = [self.cfg.base_ch * m for m in self.cfg.ch_mults]
        depth = self.cfg.blocks_per_stage
        fn = self.cfg.fused_rmsnorm
        self.stem = nn.Conv2d(self.cfg.in_ch, chs[0], kernel_size=3, padding=1)
        self.enc_stages = nn.ModuleList([
            _ConvNeXtStage(ch, self.cfg.meta_dim, depth, fused_norm=fn) for ch in chs
        ])
        self.downs = nn.ModuleList([
            nn.Conv2d(chs[i], chs[i + 1], kernel_size=2, stride=2)
            for i in range(len(chs) - 1)
        ])
        self.ups = nn.ModuleList([
            nn.ConvTranspose2d(chs[i + 1], chs[i], kernel_size=2, stride=2)
            for i in range(len(chs) - 2, -1, -1)
        ])
        self.dec_stages = nn.ModuleList([
            _ConvNeXtStage(chs[i], self.cfg.meta_dim, depth, fused_norm=fn)
            for i in range(len(chs) - 2, -1, -1)
        ])
        self.cbpa_enc = nn.ModuleDict()
        self.cbpa_dec = nn.ModuleDict()
        if self.cfg.mode == "xband_cbpa":
            scales = set(self.cfg.cbpa_scales)
            for idx, ch in enumerate(chs):
                side = 64 // (2**idx)
                if side in scales:
                    self.cbpa_enc[str(idx)] = _CrossBandPixelAttention(ch)
            for dec_i, enc_i in enumerate(range(len(chs) - 2, -1, -1)):
                side = 64 // (2**enc_i)
                if side in scales:
                    self.cbpa_dec[str(dec_i)] = _CrossBandPixelAttention(chs[enc_i])
        self.head = nn.Conv2d(chs[0], 2, kernel_size=1)

    @override
    def forward(
        self,
        x4: torch.Tensor,
        meta: torch.Tensor,
        *,
        batch_idx: torch.Tensor | None = None,
        stream_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mu_pred [B,H,W], log_var_epi [B,H,W])."""
        skips: list[torch.Tensor] = []
        h = self.stem(x4)
        for idx, stage in enumerate(self.enc_stages):
            h = stage(h, meta)
            if str(idx) in self.cbpa_enc:
                h = self.cbpa_enc[str(idx)](h, batch_idx, stream_id)
            if idx < len(self.downs):
                skips.append(h)
                h = self.downs[idx](h)
        for dec_i, (up, dec, skip) in enumerate(
            zip(self.ups, self.dec_stages, reversed(skips), strict=True)
        ):
            u = up(h)
            if u.shape[-2:] != skip.shape[-2:]:
                u = F.interpolate(
                    u, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            h = dec(u + skip, meta)
            if str(dec_i) in self.cbpa_dec:
                h = self.cbpa_dec[str(dec_i)](h, batch_idx, stream_id)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            bias = None if self.head.bias is None else self.head.bias.float()
            out = F.conv2d(h.float(), self.head.weight.float(), bias)
        # -16.0 lowers the epistemic noise floor to ~0.0033 nJy for ultra-deep bands.
        return out[:, 0], out[:, 1].clamp(-16.0, 12.0)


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


def _build_arc_kernels(
    size: int = ARC_KERNEL_SIZE, *, radius: float | None = None
) -> list[Floats]:
    """Build eight-angle straight or curved thin-arc ridge filters."""
    half = size // 2
    gy, gx = np.mgrid[-half : half + 1, -half : half + 1]
    span = 2.0 * math.pi if radius is not None else math.pi
    kernels: list[Floats] = []
    for idx in range(ARC_ANGLES):
        theta = idx * span / ARC_ANGLES
        u = gx * math.cos(theta) + gy * math.sin(theta)
        v = -gx * math.sin(theta) + gy * math.cos(theta)
        if radius is None:
            dr, along = v, u
        else:
            dr = np.hypot(u, v - radius) - radius
            along = radius * np.arctan2(u, np.maximum(radius - v, 1e-6))
        kern = np.exp(-0.5 * (dr / 0.85) ** 2) * np.exp(-0.5 * (along / 2.8) ** 2)
        norm_val = math.sqrt(float(np.sum(kern**2)))
        kernels.append(np.asarray(kern / max(norm_val, 1e-12), dtype=np.float64))
    return kernels


def _centered_fft_pad(arr: Floats, size: int = PREWHITEN_FFT_SIZE) -> Floats:
    pad = np.zeros((size, size), dtype=np.float64)
    kh, kw = arr.shape
    pad[:kh, :kw] = arr
    return np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))


def _edge_fill_value(rk: Floats) -> float:
    kh, kw = rk.shape
    if kh <= 2 or kw <= 2:  # noqa: PLR2004 Need interior pixels to define a perimeter.
        return 0.0
    border = np.ones((kh, kw), dtype=bool)
    border[1:-1, 1:-1] = False
    return float(np.clip(np.mean(rk[border]), 0.0, 1.0))


def _build_autocorr_matrix(rk: Floats, size: int) -> Floats:
    ry, rx = rk.shape[0] // 2, rk.shape[1] // 2
    # Extend beyond the 9x9 window with the clipped boundary mean so long-range
    # background correlations do not create a step discontinuity at lag 4 px.
    yy, xx = np.mgrid[:size, :size]
    dy = yy.ravel()[:, None] - yy.ravel()[None, :]
    dx = xx.ravel()[:, None] - xx.ravel()[None, :]
    inside = (np.abs(dy) <= ry) & (np.abs(dx) <= rx)
    mat = np.full((size * size, size * size), _edge_fill_value(rk), dtype=np.float64)
    mat[inside] = rk[dy[inside] + ry, dx[inside] + rx]
    vals, vecs = np.linalg.eigh(0.5 * (mat + mat.T))
    if float(vals[0]) < AUTOCORR_MAT_EIG_FLOOR:
        mat = (vecs * np.maximum(vals, AUTOCORR_MAT_EIG_FLOOR)) @ vecs.T
    return mat


def _prewhiten_kernel(kern: Floats, psd: Floats) -> Floats:
    p = PREWHITEN_FFT_SIZE
    w_full = np.fft.irfft2(np.fft.rfft2(_centered_fft_pad(kern, p)) / psd, s=(p, p))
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
    out = np.random.default_rng(12345).standard_normal((_ARC_MC_SAMPLES, ARC_ANGLES))
    out.setflags(write=False)
    return out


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


def _bartlett_taper_autocorr(rk: Floats) -> Floats:
    """Apply a 2D Bartlett taper so sky pedestals do not distort the PSD."""
    kh, kw = rk.shape
    ty = 1.0 - np.abs(np.arange(-(kh // 2), kh // 2 + 1)) / (kh // 2 + 1)
    tx = 1.0 - np.abs(np.arange(-(kw // 2), kw // 2 + 1)) / (kw // 2 + 1)
    return np.asarray(rk * np.outer(ty, tx), dtype=np.float64)


def floor_autocorr_psd(rk: Floats) -> Floats:
    """Shrink towards white noise until the PSD is positive definite."""
    half = rk.shape[0] // 2
    psd_min = float(np.min(np.fft.rfft2(_centered_fft_pad(rk)).real))
    if psd_min >= PREWHITEN_PSD_FLOOR:
        return rk
    lam = (PREWHITEN_PSD_FLOOR - psd_min) / (1.0 - psd_min)
    out = (1.0 - lam) * rk
    out[half, half] += lam
    return out


def _calibrate_arc_family(
    kernels: list[Floats], psd: Floats, r_mat: Floats
) -> tuple[Floats, float, float]:
    w_arcs = np.stack([_prewhiten_kernel(ak, psd) for ak in kernels], axis=0)
    n_k = len(kernels)
    wf = w_arcs.reshape(n_k, -1)
    cov = wf @ r_mat @ wf.T
    sig_arcs = np.sqrt(
        np.maximum(
            np.maximum(np.diag(cov), MIN_QUAD_REL_FLOOR * np.sum(wf**2, axis=1)), 1e-12
        )
    )
    corr = cov / (sig_arcs[:, None] * sig_arcs[None, :])
    vals, vecs = np.linalg.eigh(0.5 * (corr + corr.T))
    corr_psd = (vecs * np.maximum(vals, 1e-6)) @ vecs.T
    diag = np.sqrt(np.maximum(np.diag(corr_psd), 1e-12))
    corr_psd = corr_psd / (diag[:, None] * diag[None, :])
    chol = np.linalg.cholesky(corr_psd + 1e-9 * np.eye(n_k))
    arc_max = np.max(_arc_mc_normals()[:, :n_k] @ chol.T, axis=1)
    return (
        w_arcs / sig_arcs[:, None, None],
        float(np.mean(arc_max)),
        max(float(np.std(arc_max)), 1e-6),
    )


@lru_cache(maxsize=512)
def _cached_band_filters(
    rk_bytes: bytes, rk_shape: tuple[int, int], fwhm_q: float
) -> _BandFilterCache:
    rk_raw = np.frombuffer(rk_bytes, dtype=np.float64).reshape(rk_shape)
    # Taper only for PSD design. Raw rk gives the true correlated variance.
    psd = np.maximum(
        np.real(
            np.fft.rfft2(
                _centered_fft_pad(floor_autocorr_psd(_bartlett_taper_autocorr(rk_raw)))
            )
        ),
        PREWHITEN_PSD_FLOOR,
    )
    r_mat = _build_autocorr_matrix(rk_raw, PREWHITEN_KERNEL_SIZE)
    pk = _gaussian_psf_kernel(fwhm_q)
    w_pt = _prewhiten_kernel(pk, psd)
    sig_pt = _quad_sigma(w_pt.ravel(), r_mat)
    arc = _calibrate_arc_family(_build_arc_kernels(), psd, r_mat)
    curved = _calibrate_arc_family(
        _build_arc_kernels(radius=ARC_CURVED_RADIUS_PX), psd, r_mat
    )
    border_sig = _border_sigma_table(w_pt, r_mat)
    bank_norm = np.concatenate([(w_pt / sig_pt)[None, :, :], arc[0], curved[0]], axis=0)
    for arr in (pk, w_pt, border_sig, r_mat, bank_norm):
        arr.setflags(write=False)
    return _BandFilterCache(
        pk=pk,
        w_pt=w_pt,
        sig_pt=sig_pt,
        border_sig_pt=border_sig,
        r_mat=r_mat,
        bank_norm=bank_norm,
        arc_mean=arc[1],
        arc_std=arc[2],
        curved_mean=curved[1],
        curved_std=curved[2],
        eta_corr=_bartlett_eta_corr(rk_raw),
    )


@lru_cache(maxsize=512)
def _cached_bank_fft(
    rk_key: tuple[bytes, tuple[int, int], float],
    fft_shape: tuple[int, int],
    *,
    curved_arcs: bool = False,
) -> npt.NDArray[np.complex64]:
    filt = _cached_band_filters(*rk_key)
    bank = filt.bank_norm if curved_arcs else filt.bank_norm[: 1 + ARC_ANGLES]
    out = np.asarray(
        rfft2(bank[:, ::-1, ::-1].astype(np.float32), s=fft_shape, axes=(-2, -1)),
        dtype=np.complex64,
    )
    out.setflags(write=False)
    return out


@lru_cache(maxsize=512)
def _cached_pk_fft(
    fwhm_q: float, fft_shape: tuple[int, int]
) -> npt.NDArray[np.complex64]:
    pk = _gaussian_psf_kernel(fwhm_q).astype(np.float32)
    out = np.asarray(rfft2(pk[::-1, ::-1], s=fft_shape), dtype=np.complex64)
    out.setflags(write=False)
    return out


def _correlate_with_fft(
    image: Floats,
    k_fft: npt.NDArray[np.complex64],
    *,
    k_size: int,
    fft_shape: tuple[int, int],
) -> Floats:
    h, w = image.shape
    half = k_size // 2
    img_fft = rfft2(image.astype(np.float32), s=fft_shape)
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


def _box_sum_sat_3d(arr: Floats, size: int) -> Floats:
    _, h, w = arr.shape
    half = size // 2
    padded = np.pad(arr, ((0, 0), (half + 1, half), (half + 1, half)), mode="constant")
    sat = np.cumsum(np.cumsum(padded, axis=1), axis=2)
    return np.asarray(
        sat[:, size : size + h, size : size + w]
        - sat[:, :h, size : size + w]
        - sat[:, size : size + h, :w]
        + sat[:, :h, :w],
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


def _satterthwaite_chi2_z_3d(
    z_clean: Floats,
    valid: npt.NDArray[np.bool_],
    eta_arr: Floats,
) -> Floats:
    """Vectorised 3D Satterthwaite Wilson-Hilferty patch chi2 Z-map (bit-exact)."""
    _, h, w = z_clean.shape
    sum_z2 = _box_sum_sat_3d(z_clean * z_clean, PATCH_CHI2_SIZE)
    cnt = (
        np.broadcast_to(_cached_box_area(h, w, PATCH_CHI2_SIZE), z_clean.shape)
        if bool(valid.all())
        else _box_sum_sat_3d(valid.astype(np.float64), PATCH_CHI2_SIZE)
    )
    nu_eff = np.maximum(cnt / eta_arr[:, None, None], 1.0)
    x_ratio = np.maximum(sum_z2 / np.maximum(cnt, 1.0), 1e-9)
    two_over_9nu = 2.0 / (9.0 * nu_eff)
    wh = (np.cbrt(x_ratio) - (1.0 - two_over_9nu)) / np.sqrt(two_over_9nu)
    return np.asarray(
        np.where(valid & (cnt >= MIN_CHI2_PIX), wh, 0.0), dtype=np.float64
    )


def _loglinear_residual(
    y: Floats, g: Floats, x: Floats
) -> tuple[Floats, npt.NDArray[np.bool_]]:
    """Return studentised residuals from a flux linear in `x`, with fit validity."""
    s0, s1, s2 = (np.sum(g**2 * x**p, axis=0) for p in range(3))
    t0, t1 = (np.sum(g * y * x**p, axis=0) for p in range(2))
    det = s0 * s2 - s1**2
    ok = (np.sum(g > 0.0, axis=0) >= MIN_CHROM_BANDS) & (det > 1e-9 * s0 * s2)
    safe = np.where(ok, det, 1.0)
    fit = g * (s2 * t0 - s1 * t1 + x * (s0 * t1 - s1 * t0)) / safe
    lever = g**2 * (s2 - 2.0 * x * s1 + x**2 * s0) / safe
    return (y - fit) / np.sqrt(np.maximum(1.0 - lever, 1e-6)), ok


def _signed_peak_excess(y: Floats, g: Floats, x: Floats, *, trials: Floats) -> Floats:
    z, ok = _loglinear_residual(y, g, x)
    z = np.where(g > 0.0, z, 0.0)
    hi, lo = np.max(z, axis=0), np.min(z, axis=0)
    peak = np.where(hi >= -lo, hi, lo)
    out = np.sign(peak) * np.sqrt(np.maximum(peak**2 - trials, 0.0))
    return np.where(ok, out, 0.0)


def chromatic_excess(s_pt: Floats, gain: Floats, log_fwhm: Floats) -> Floats:
    """Return the strongest one-band excess over a smooth SED, in signed sigma."""
    # PSF width tracks wavelength, so log FWHM stands in for log wavelength.
    x = (log_fwhm - float(np.mean(log_fwhm)))[:, None, None]
    damp = 1.0 / np.sqrt(1.0 + (CHROM_SYS_FRAC * s_pt) ** 2)
    y = s_pt * damp
    g0 = gain * damp
    # In a Gaussian tail, K trials lower the squared significance by 2 ln K
    # (at K == 3 a 2-param log-linear fit leaves 1 collinear residual dof -> 1 trial).
    n_act = np.sum(gain > 0.0, axis=0)
    trials = 2.0 * np.log(np.where(n_act == MIN_CHROM_BANDS, 1, np.maximum(n_act, 1)))
    # Power-law slopes in [-2, 2] keep smooth stars and dusty galaxies near zero.
    best = _signed_peak_excess(y, g0, x, trials=trials)
    for beta in CHROM_POWER_BETAS:
        cand = _signed_peak_excess(y, g0 * np.exp(beta * x), x, trials=trials)
        best = np.where(np.abs(cand) < np.abs(best), cand, best)
    return best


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
    win = np.lib.stride_tricks.sliding_window_view(
        padded, (PREWHITEN_KERNEL_SIZE, PREWHITEN_KERNEL_SIZE)
    )
    patches = win[ys, xs].reshape(len(ys), -1)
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


@lru_cache(maxsize=64)
def _cached_box_area(h: int, w: int, size: int) -> Floats:
    area = _box_sum_sat(np.ones((h, w), dtype=np.float64), size)
    area.setflags(write=False)
    return area


@lru_cache(maxsize=256)
def _cached_all_valid_masks(
    h: int, w: int, fwhm_q: float
) -> tuple[
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
]:
    ones_b = np.ones((h, w), dtype=bool)
    ones_f = np.ones((h, w), dtype=np.float64)
    pk_size = _gaussian_psf_kernel(fwhm_q).shape[0]
    masks = _partial_valid_pt_masks(ones_b, ones_f, fwhm_q=fwhm_q, pk_size=pk_size)
    for arr in masks:
        arr.setflags(write=False)
    return masks


def clear_e3c_caches() -> None:
    """Free cached E3C FFT filter banks and geometry grids at stage boundaries."""
    for cached_fn in (
        _cached_band_filters,
        _cached_bank_fft,
        _cached_pk_fft,
        _cached_box_area,
        _cached_all_valid_masks,
        _radial_ring_groups,
        _arc_mc_normals,
    ):
        cached_fn.cache_clear()


def _partial_valid_pt_masks(
    valid_band: npt.NDArray[np.bool_],
    valid_f: Floats,
    *,
    fwhm_q: float,
    pk_size: int,
) -> tuple[
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
]:
    h, w = valid_band.shape
    pt_ok = _pt_coverage_mask(valid_band, valid_f, fwhm_q=fwhm_q, pk_size=pk_size)
    cnt_kw = _box_sum_sat(valid_f, PREWHITEN_KERNEL_SIZE)
    box_area = _cached_box_area(h, w, PREWHITEN_KERNEL_SIZE)
    kw_area = float(PREWHITEN_KERNEL_SIZE * PREWHITEN_KERNEL_SIZE)
    small = h < PREWHITEN_KERNEL_SIZE or w < PREWHITEN_KERNEL_SIZE
    border_only = (
        pt_ok & (not small) & (cnt_kw >= box_area - 0.5) & (cnt_kw < kw_area - 0.5)
    )
    hole_mask = pt_ok & (small | (cnt_kw < box_area - 0.5))
    return pt_ok, border_only, hole_mask, pt_ok & ~border_only & ~hole_mask


def _apply_pt_variance_mask(
    pt_raw: Floats,
    valid_band: npt.NDArray[np.bool_],
    filt: _BandFilterCache,
    *,
    fwhm_q: float,
) -> tuple[Floats, npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    h, w = pt_raw.shape
    if bool(valid_band.all()):
        pt_ok, border_only, hole_mask, full_ok = _cached_all_valid_masks(h, w, fwhm_q)
        valid_f: Floats | None = None
    else:
        valid_f = valid_band.astype(np.float64)
        pt_ok, border_only, hole_mask, full_ok = _partial_valid_pt_masks(
            valid_band, valid_f, fwhm_q=fwhm_q, pk_size=filt.pk.shape[0]
        )
    pt_map = _rescale_border_pixels(pt_raw.copy(), border_only, filt)
    if bool(hole_mask.any()):
        vf = np.ones((h, w), dtype=np.float64) if valid_f is None else valid_f
        pt_map = _rescale_hole_pixels(pt_map, vf, hole_mask=hole_mask, filt=filt)
    return np.where(pt_ok, pt_map, 0.0), pt_ok, full_ok


def _norm_arc_pair(
    resp_slice: Floats,
    full_ok: npt.NDArray[np.bool_],
    *,
    mean: float,
    std: float,
) -> tuple[Floats, Floats]:
    hi = np.where(full_ok, (np.max(resp_slice, axis=0) - mean) / std, 0.0)
    lo = np.where(
        full_ok, np.maximum((np.min(resp_slice, axis=0) - mean) / std, 0.0), 0.0
    )
    return hi, lo


def _arc_maps_from_resp(
    resp: Floats,
    full_ok: npt.NDArray[np.bool_],
    filt: _BandFilterCache,
    *,
    curved_arcs: bool,
) -> tuple[Floats, Floats]:
    s_end = 1 + ARC_ANGLES
    s_arc, s_arc_iso = _norm_arc_pair(
        resp[1:s_end], full_ok, mean=filt.arc_mean, std=filt.arc_std
    )
    if not curved_arcs:
        return s_arc, s_arc_iso
    c_arc, c_iso = _norm_arc_pair(
        resp[s_end:], full_ok, mean=filt.curved_mean, std=filt.curved_std
    )
    return np.maximum(s_arc, c_arc), np.maximum(s_arc_iso, c_iso)


def _band_whitened_maps(
    z_band: Floats,
    valid_band: npt.NDArray[np.bool_],
    *,
    rk: Floats,
    fwhm_px: float,
    curved_arcs: bool = False,
) -> tuple[Floats, Floats, Floats, npt.NDArray[np.bool_], float, float]:
    rk64 = np.ascontiguousarray(rk, dtype=np.float64)
    rk_key = (rk64.tobytes(), (rk64.shape[0], rk64.shape[1]), round(fwhm_px, 4))
    filt = _cached_band_filters(*rk_key)
    fft_shape = (
        next_fast_len(z_band.shape[0] + PREWHITEN_KERNEL_SIZE - 1),
        next_fast_len(z_band.shape[1] + PREWHITEN_KERNEL_SIZE - 1),
    )
    z_clean = np.where(valid_band, z_band, 0.0)
    resp = _correlate_with_fft(
        z_clean,
        _cached_bank_fft(rk_key, fft_shape, curved_arcs=curved_arcs),
        k_size=PREWHITEN_KERNEL_SIZE,
        fft_shape=fft_shape,
    )
    s_pt, _, full_ok = _apply_pt_variance_mask(
        resp[0], valid_band, filt, fwhm_q=rk_key[2]
    )
    s_arc, s_arc_iso = _arc_maps_from_resp(resp, full_ok, filt, curved_arcs=curved_arcs)
    pad = (PREWHITEN_KERNEL_SIZE - filt.pk.shape[0]) // 2
    return (
        s_pt,
        s_arc,
        s_arc_iso,
        full_ok,
        float(np.sum(filt.w_pt[pad:-pad, pad:-pad] * filt.pk)) / filt.sig_pt,
        filt.eta_corr,
    )


def _compute_z_res(
    f_arr: Floats,
    fh_arr: Floats,
    w_arr: Floats,
    *,
    ctx: LocalizationContext,
) -> tuple[Floats, npt.NDArray[np.bool_], Floats]:
    valid = (
        np.isfinite(f_arr) & np.isfinite(fh_arr) & np.isfinite(w_arr) & (w_arr > 0.0)
    )
    var_tot = total_pixel_variance(fh_arr, w_arr, alpha_sys=DEFAULT_ALPHA_SYS).astype(
        np.float64
    )
    if ctx.var_epi is not None:
        ve = np.asarray(ctx.var_epi, dtype=np.float64)
        valid &= np.isfinite(ve)
        var_tot = var_tot + np.where(np.isfinite(ve), np.maximum(ve, 0.0), 0.0)
    sig = np.sqrt(np.maximum(var_tot, MIN_VALID_VAR))
    safe_diff = np.where(valid, f_arr, 0.0) - np.where(valid, fh_arr, 0.0)
    return np.where(valid, safe_diff / sig, 0.0), valid, sig


def _peak_chromatic_excess(s_pt: Floats, gain: Floats, fwhm_arr: Floats) -> Float32s:
    # Gate chromatic excess to local point-source peaks so wavelength-dependent
    # PSF wings of achromatic stars do not fake off-centre colour anomalies.
    # Evaluating chromatic_excess strictly on the sparse peak pixels is bit-exact.
    tot = np.sum(s_pt**2, axis=0)
    peak = (tot > 0.0) & (tot == maximum_filter(tot, size=5))
    ys, xs = np.nonzero(peak)
    out = np.zeros(tot.shape, dtype=np.float32)
    if ys.size == 0:
        return out
    vals = chromatic_excess(
        s_pt[:, ys, xs][:, None, :],
        gain[:, ys, xs][:, None, :],
        np.log(fwhm_arr),
    )[0]
    out[ys, xs] = vals.astype(np.float32)
    return out


def _masked_peak_chrom(
    s_pt: Floats,
    gain: Floats,
    *,
    psf_ok: npt.NDArray[np.bool_],
    ctx: LocalizationContext,
) -> Float32s:
    axis = (
        np.asarray(ctx.lam_um, dtype=np.float64)
        if ctx.lam_um is not None
        else np.asarray(ctx.fwhm_px, dtype=np.float64)
    )
    return _peak_chromatic_excess(
        np.where(psf_ok, s_pt, 0.0), np.where(psf_ok, gain, 0.0), axis
    )


def _run_band_whitening_loop(
    z_res: Floats,
    valid: npt.NDArray[np.bool_],
    sig: Floats,
    *,
    ctx: LocalizationContext,
) -> tuple[Floats, Floats, Floats, Floats, Floats]:
    rk_arr = np.asarray(ctx.autocorr_9x9, dtype=np.float64)
    fwhm_arr = np.asarray(ctx.fwhm_px, dtype=np.float64)
    k = z_res.shape[0]
    s_pt, s_arc, s_arc_iso, gain = (np.zeros_like(z_res) for _ in range(4))
    eta_arr = np.ones(k, dtype=np.float64)
    for b in range(k):
        s_pt[b], s_arc[b], s_arc_iso[b], full_ok, unit, eta_arr[b] = (
            _band_whitened_maps(
                z_res[b],
                valid[b],
                rk=rk_arr[b] if rk_arr.ndim == NDIM_3D else rk_arr,
                fwhm_px=float(fwhm_arr[b]),
                curved_arcs=ctx.curved_arcs,
            )
        )
        # Skip border and hole-adjacent pixels whose clipped PSF would fake a trough.
        gain[b] = np.where(full_ok, unit / sig[b], 0.0)
    z_clean = np.where(valid, z_res, 0.0)
    z_chi2 = _satterthwaite_chi2_z_3d(z_clean, valid, eta_arr)
    return s_pt, s_arc, s_arc_iso, z_chi2, gain


def whitened_localization_maps(
    flux: npt.NDArray[np.floating[Any]],
    flux_hat: npt.NDArray[np.floating[Any]],
    wht_cal: npt.NDArray[np.floating[Any]],
    *,
    ctx: LocalizationContext,
) -> dict[str, Float32s]:
    """Compute Engine 3C Fourier pre-whitened optimal localisation maps."""
    z_res, valid, sig = _compute_z_res(
        np.asarray(flux, dtype=np.float64),
        np.asarray(flux_hat, dtype=np.float64),
        np.asarray(wht_cal, dtype=np.float64),
        ctx=ctx,
    )
    s_pt, s_arc, s_arc_iso, z_chi2, gain = _run_band_whitening_loop(
        z_res, valid, sig, ctx=ctx
    )
    psf_ok = psf_support_mask(
        z_res,
        fwhm_px=np.asarray(
            ctx.support_fwhm_px if ctx.support_fwhm_px is not None else ctx.fwhm_px,
            dtype=np.float64,
        ),
    )
    return {
        "s_pt": s_pt.astype(np.float32),
        "s_arc": s_arc.astype(np.float32),
        "s_arc_iso": s_arc_iso.astype(np.float32),
        "z_chi2": z_chi2.astype(np.float32),
        "s_chrom": _masked_peak_chrom(s_pt, gain, psf_ok=psf_ok, ctx=ctx),
        "z_res": z_res.astype(np.float32),
        "psf_ok": psf_ok.astype(np.float32),
    }


def _ev_deflate(score: float, n_trials: float) -> float:
    if score <= 0.0 or n_trials <= 1.0:
        return max(score, 0.0)
    return math.sqrt(max(score**2 - 2.0 * math.log(n_trials), 0.0))


def _box_sum_3x3_u8(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.uint8]:
    """Return exact 3x3 zero-padded neighbour counts over `(K, H, W)` in uint8."""
    p = np.pad(mask.astype(np.uint8), ((0, 0), (1, 1), (1, 1)), mode="constant")
    row_s = p[:, :, :-2] + p[:, :, 1:-1] + p[:, :, 2:]
    return np.asarray(row_s[:, :-2, :] + row_s[:, 1:-1, :] + row_s[:, 2:, :], np.uint8)


def psf_support_mask(
    z_res: Floats,
    *,
    frac: float = _CR_SUPPORT_FRAC,
    fwhm_px: npt.NDArray[np.floating[Any]] | None = None,
) -> npt.NDArray[np.bool_]:
    """Return boolean mask of pixels passing 3x3 PSF support (CR-clean)."""
    abs_z = np.abs(z_res)
    peak = maximum_filter(abs_z, size=(1, PATCH_CHI2_SIZE, PATCH_CHI2_SIZE))
    frac_b: float | Floats = frac
    if fwhm_px is not None:
        fw = np.minimum(np.atleast_1d(np.asarray(fwhm_px, dtype=np.float64)), 1.0)
        frac_b = np.clip(frac * fw * fw, 0.055, frac)[:, None, None]
    thr = np.maximum(frac_b * peak, _CR_Z_THRESH)
    # Require a same-sign 3x3 neighbour so sharp F070W/F090W PSFs pass while
    # random 7x7 noise cannot rescue a 1-pixel cosmic ray. Also exempt pixels
    # independently exceeding Bonferroni coinc_z in >= 2 bands.
    pos_s = _box_sum_3x3_u8(z_res >= thr)
    neg_s = _box_sum_3x3_u8(z_res <= -thr)
    supp = np.where(z_res >= 0.0, pos_s, neg_s)
    # Require same-sign >= 2-band coincidence so a 1-pixel CR whose cross-arm
    # context produces an opposite-sign echo in another arm never self-exempts.
    coinc_z = max(_CR_PEAK_Z_THRESH, float(-ndtri(0.005 / max(z_res.shape[0] - 1, 1))))
    same_sign_multi = (
        (z_res >= 0.0)
        & (np.sum(z_res > coinc_z, axis=0)[None, :, :] >= _MIN_COINC_BANDS)
    ) | (
        (z_res < 0.0)
        & (np.sum(z_res < -coinc_z, axis=0)[None, :, :] >= _MIN_COINC_BANDS)
    )
    cr_peak = (
        (abs_z > _CR_PEAK_Z_THRESH)
        & (abs_z == peak)
        & (supp < _MIN_COINC_BANDS)
        & ~same_sign_multi
    )
    cr_halo = (
        maximum_filter(
            cr_peak.astype(np.uint8), size=(1, PATCH_CHI2_SIZE, PATCH_CHI2_SIZE)
        )
        > 0
    )
    return np.asarray(~cr_halo, dtype=bool)


def _second_same_sign(arr: Floats) -> Floats:
    return np.asarray(
        np.maximum(
            np.sort(np.maximum(arr, 0.0), axis=0)[-2],
            np.sort(np.maximum(-arr, 0.0), axis=0)[-2],
        ),
        dtype=np.float64,
    )


def gate_arc_map(
    s_arc: Floats,
    s_arc_iso: Floats,
    *,
    iso_ratio: float,
    pt_mask_size: int,
) -> Floats:
    """Suppress isotropic point-source leakage in a 3D arc response stack."""
    return np.asarray(
        np.where(
            s_arc
            > iso_ratio
            * maximum_filter(s_arc_iso, size=(1, pt_mask_size, pt_mask_size)),
            s_arc,
            0.0,
        ),
        dtype=np.float64,
    )


def resolve_psf_ok_mask(
    maps: dict[str, Float32s],
    *,
    fwhm_px: npt.NDArray[np.floating[Any]] | None = None,
) -> tuple[npt.NDArray[np.bool_], bool]:
    """Return `(psf_ok, has_premasked)` from an Engine 3C map bundle."""
    if "psf_ok" in maps:
        return np.asarray(maps["psf_ok"] > PSF_MASK_THRESH, dtype=bool), True
    return (
        psf_support_mask(np.asarray(maps["z_res"], dtype=np.float64), fwhm_px=fwhm_px),
        False,
    )


def _satterthwaite_m_eff(s_pt: Floats, mask_2d: npt.NDArray[np.bool_]) -> float:
    k = s_pt.shape[0]
    if k <= 1:
        return float(k)
    flat = s_pt[:, mask_2d]
    if flat.shape[1] < MIN_RING_PIX:
        return float(k)
    # Trim strong multi-band coincidence peaks (coinc > 3.0) so bright arcs/SNe
    # do not self-correlate bands and artificially deflate m_eff.
    if k >= _MIN_COINC_BANDS:
        coinc = _second_same_sign(flat)
        bg = flat[:, coinc <= 3.0]  # noqa: PLR2004 Trim >=3-sigma multi-band peaks.
        if bg.shape[1] >= MIN_RING_PIX:
            flat = bg
    std = np.std(flat, axis=1, keepdims=True)
    active = std[:, 0] > _SATTERTHWAITE_MIN_STD
    if int(np.sum(active)) <= 1:
        return 1.0
    normed = (flat[active] - np.mean(flat[active], axis=1, keepdims=True)) / std[active]
    corr = (normed @ normed.T) / float(flat.shape[1])
    np.fill_diagonal(corr, 1.0)
    n_act = float(int(np.sum(active)))
    return max(1.0, (n_act * n_act) / max(float(np.sum(corr * corr)), n_act))


def _xband_coinc_score(
    s_pt: Floats, near_mask: npt.NDArray[np.bool_], m_eff: float
) -> float:
    k = s_pt.shape[0]
    if k < _MIN_COINC_BANDS:
        return 0.0
    # Drop the strongest band at each pixel (1-band CRs -> 0) and require same-sign
    # coincidence so opposite-sign noise cannot double the false-positive rate.
    near = s_pt[:, near_mask]
    if near.shape[1] == 0:
        return 0.0
    coinc = _second_same_sign(near)
    n_act = int(np.sum(np.std(near, axis=1) > _SATTERTHWAITE_MIN_STD))
    if n_act < _MIN_COINC_BANDS:
        return 0.0
    # Convert the 2nd-strongest band into an equivalent 1-band bivariate Gaussian
    # sigma without 1/(k-1) sparsity collapse as v7 scales to 24 bands.
    rho_eff = math.sqrt(
        min(max((float(n_act) / max(m_eff, 1.0) - 1.0) / max(n_act - 1, 1), 0.0), 1.0)
    )
    raw = float(np.max(coinc)) * math.sqrt(2.0 / (1.0 + rho_eff))
    n_pairs = max(m_eff * (m_eff - 1.0) / 2.0, 1.0)
    return _ev_deflate(raw, n_pairs)


def _cr_proof_arc_and_chi2(
    maps: dict[str, Float32s],
    psf_ok: npt.NDArray[np.bool_],
    *,
    near_mask: npt.NDArray[np.bool_],
    arc_opts: _ArcGateOpts,
) -> tuple[float, float]:
    arc_gated = gate_arc_map(
        np.asarray(maps["s_arc"], dtype=np.float64),
        np.asarray(maps["s_arc_iso"], dtype=np.float64),
        iso_ratio=arc_opts.iso_ratio,
        pt_mask_size=arc_opts.pt_mask_size,
    )
    k = arc_gated.shape[0]
    has_near = bool(np.any(near_mask))
    arc_clean = np.where(
        psf_ok
        | (np.sum(arc_gated > _CR_Z_THRESH, axis=0) >= _MIN_COINC_BANDS)[None, :, :],
        arc_gated,
        0.0,
    )
    arc_in = float(np.max(arc_clean[:, near_mask])) if has_near else 0.0
    arc_all = float(np.max(arc_clean)) if arc_clean.size > 0 else 0.0
    if arc_all > arc_in:
        core_ok = (
            bool(arc_opts.has_core())
            if callable(arc_opts.has_core)
            else bool(arc_opts.has_core)
        )
        arc_peak = arc_all if core_ok else arc_in
    else:
        arc_peak = arc_in
    if not has_near:
        return _ev_deflate(arc_peak, float(k)), 0.0
    z_chi2_psf = np.where(psf_ok, np.asarray(maps["z_chi2"], dtype=np.float64), 0.0)
    chi2_pix = _box_sum_sat_3d(
        (np.abs(np.asarray(maps["z_res"], dtype=np.float64)) > _CR_Z_THRESH).astype(
            np.float64
        ),
        PATCH_CHI2_SIZE,
    )
    chi2_ok = psf_ok & (
        (chi2_pix >= _CR_MIN_CHI2_PIX)
        | (np.sum(z_chi2_psf > _CR_Z_THRESH, axis=0) >= _MIN_COINC_BANDS)[None, :, :]
    )
    return (
        _ev_deflate(arc_peak, float(k)),
        _ev_deflate(
            float(np.max(np.where(chi2_ok, z_chi2_psf, 0.0)[:, near_mask])), float(k)
        ),
    )


def summarize_e3c_v7(  # noqa: PLR0913 Summary inputs mirror Engine 3C map bundle.
    maps: dict[str, Float32s],
    *,
    near_mask: npt.NDArray[np.bool_],
    chrom_inner_mask: npt.NDArray[np.bool_],
    arc_iso_ratio: float = 1.5,
    arc_pt_mask_size: int = 21,
    has_core: bool | Callable[[], bool] = True,
    beam_chrom: float = 0.0,
    fwhm_px: npt.NDArray[np.floating[Any]] | None = None,
) -> Float32s:
    """Compute the 5-D CR-proof E3C summary vector matching `E3C_COLS`."""
    s_pt = np.asarray(maps["s_pt"], dtype=np.float64)
    k = s_pt.shape[0]
    if k == 0:
        return np.zeros(E3C_NUM_COLS, dtype=np.float32)
    psf_ok, has_premasked = resolve_psf_ok_mask(maps, fwhm_px=fwhm_px)
    s_pt_clean = np.where(psf_ok, s_pt, 0.0)
    s_pt_xband = _xband_coinc_score(
        s_pt_clean, near_mask, _satterthwaite_m_eff(s_pt_clean, near_mask)
    )
    s_pt_intra = (
        _ev_deflate(float(np.max(np.abs(s_pt_clean)[:, near_mask])), float(k))
        if bool(np.any(near_mask))
        else 0.0
    )
    s_arc_best, z_chi2_best = _cr_proof_arc_and_chi2(
        maps,
        psf_ok,
        near_mask=near_mask,
        arc_opts=_ArcGateOpts(arc_iso_ratio, arc_pt_mask_size, has_core),
    )
    chrom_ok = (
        (np.sum(psf_ok, axis=0) >= min(k, MIN_CHROM_BANDS))
        & near_mask
        & chrom_inner_mask
    )
    if not has_premasked:
        chrom_ok &= np.take_along_axis(
            psf_ok, np.argmax(np.abs(s_pt), axis=0)[None], axis=0
        )[0]
    return np.array(
        [
            s_pt_xband,
            s_pt_intra,
            s_arc_best,
            z_chi2_best,
            max(
                float(np.max(np.where(chrom_ok, np.abs(maps["s_chrom"]), 0.0))),
                beam_chrom,
            ),
        ],
        dtype=np.float32,
    )
