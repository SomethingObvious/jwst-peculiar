"""Define the Engine 1 multi-scale native JWST foundation backbone.

This module also implements the 3-term SSL losses.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import sys
from typing import TYPE_CHECKING, Any, cast

from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812 PyTorch uses F as a standard alias.
from torch.utils.checkpoint import checkpoint
from typing_extensions import override

from jwst_peculiar.native_fits import pseudo_huber_wht_loss
from jwst_peculiar.tierb.harmonize import BAND_REGISTRY, CANONICAL_F0

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

ASINH_SNR_SCALE = 5.0
OPT_META_DIM = 6
STEM_DIM = 256
NUM_SPATIAL_STREAM = 64
NUM_BAND_TOKENS = 24
NUM_CONTROL_TOKENS = 8
WIDE_PITCH_SCALE = 3.0
SIGREG_SLICES = 256
SIGREG_KNOTS = 17
SIGREG_T_MAX = 3.0
SIGREG_V7_N_REF = 16.0
V7_SLOPE_RIDGE = 0.15
EMA_DEFAULT_DECAY = 0.9998
D4_FLIP_START = 4
MIN_SIGREG_BATCH = 2
LAYERSCALE_INIT = 1e-4
STAMP_SIDE = 64
NUM_CORE_STREAMS = 2
WIDE_STREAM_ID = 2
V7_CONTROL_TOKENS = 12
V7_PATCH_ACTIVE_SNR = 5.0

RopeTable = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class BackboneConfig:
    """Store architecture configuration for the Engine 1 Vision Transformer."""

    depth: int = 24
    embed_dim: int = 1280
    num_heads: int = 20
    mlp_dim: int = 3584
    dec_depth: int = 4
    dec_dim: int = 384
    dec_heads: int = 6
    patch_size_core: int = 8
    patch_size_wide: int = 8
    readout_layers: tuple[int, ...] = (12, 18, 24)
    grad_checkpointing: bool = False
    num_band_tokens: int = NUM_BAND_TOKENS
    num_control_tokens: int = NUM_CONTROL_TOKENS
    stem_version: str = "v6"

    @property
    def core_grid_side(self) -> int:
        """Return spatial grid side for SW and LW core streams."""
        return STAMP_SIDE // self.patch_size_core

    @property
    def wide_grid_side(self) -> int:
        """Return spatial grid side for the wide/MIRI stream."""
        return STAMP_SIDE // self.patch_size_wide

    @property
    def n_core_tokens(self) -> int:
        """Return spatial token count for one core stream."""
        return self.core_grid_side * self.core_grid_side

    @property
    def n_wide_tokens(self) -> int:
        """Return spatial token count for the wide/MIRI stream."""
        return self.wide_grid_side * self.wide_grid_side

    @property
    def n_spatial_tokens(self) -> int:
        """Return total spatial tokens across SW core, LW core, and wide."""
        return 2 * self.n_core_tokens + self.n_wide_tokens

    @property
    def cls_idx(self) -> int:
        """Return the index of the first control (CLS) token."""
        return self.n_spatial_tokens + self.num_band_tokens

    @property
    def seq_len(self) -> int:
        """Return full Transformer sequence length."""
        return self.cls_idx + self.num_control_tokens

    def stream_layout(self, stream_id: int) -> tuple[int, int, int, int]:
        """Return `(start, n_tok, grid_side, patch_px)` for one spatial stream."""
        n_c = self.n_core_tokens
        if stream_id == WIDE_STREAM_ID:
            return (
                2 * n_c,
                self.n_wide_tokens,
                self.wide_grid_side,
                self.patch_size_wide,
            )
        return stream_id * n_c, n_c, self.core_grid_side, self.patch_size_core

    def rope_coords(self, device: torch.device) -> torch.Tensor:
        """Build physical axial RoPE coordinates matching this backbone geometry."""
        return unified_physical_rope_coords(
            device,
            torch.float32,
            num_band_tokens=self.num_band_tokens,
            patch_size_core=self.patch_size_core,
            patch_size_wide=self.patch_size_wide,
            num_control_tokens=self.num_control_tokens,
        )


_TINY_CFG = BackboneConfig(
    depth=4,
    embed_dim=64,
    num_heads=4,
    mlp_dim=192,
    dec_depth=2,
    dec_dim=64,
    dec_heads=4,
    readout_layers=(2, 3, 4),
)

_V7_VIT_L_BASE = BackboneConfig(
    depth=24,
    embed_dim=1024,
    num_heads=16,
    mlp_dim=2816,
    dec_depth=4,
    dec_dim=384,
    dec_heads=6,
    patch_size_core=8,
    patch_size_wide=8,
    readout_layers=(12, 18, 24),
    num_band_tokens=36,
    num_control_tokens=V7_CONTROL_TOKENS,
    stem_version="v7",
)

_TINY_V7_P8 = replace(
    _TINY_CFG,
    num_band_tokens=36,
    num_control_tokens=V7_CONTROL_TOKENS,
    stem_version="v7",
)

BACKBONE_PRESETS: dict[str, BackboneConfig] = {
    "tiny": _TINY_CFG,
    "vit_l_plus": BackboneConfig(),
    "tiny_36": replace(_TINY_CFG, num_band_tokens=36),
    "vit_l_plus_36": BackboneConfig(num_band_tokens=36),
    "jwst_vit_1b": BackboneConfig(
        depth=36,
        embed_dim=1536,
        num_heads=24,
        mlp_dim=4096,
        dec_depth=4,
        dec_dim=512,
        dec_heads=8,
        readout_layers=(18, 27, 36),
        num_band_tokens=36,
    ),
    "tiny_v7_p8": _TINY_V7_P8,
    "tiny_v7_p4": replace(_TINY_V7_P8, patch_size_core=4),
    "vit_l_p8_36": _V7_VIT_L_BASE,
    "vit_l_p4_36": replace(_V7_VIT_L_BASE, patch_size_core=4),
}


@dataclass(frozen=True)
class PackedBandInputs:
    """Hold ragged packed valid-band inputs across compact SW/LW and wide scales."""

    flux_ref: torch.Tensor  # Shape is (N_valid, 64, 64).
    wht_cal: torch.Tensor  # Shape is (N_valid, 64, 64).
    m_opt: torch.Tensor  # Shape is (N_valid, 6).
    batch_idx: torch.Tensor  # Shape is (N_valid,) with long values in [0, B).
    # Shape is (N_valid,) with long IDs where 0 is SW core, 1 is LW/MIRI core,
    # and 2 is Wide.
    stream_id: torch.Tensor
    band_slot: torch.Tensor  # Shape is (N_valid,) with long slot indices.
    batch_size: int

    def map_tensors(
        self, fn: Callable[[torch.Tensor], torch.Tensor]
    ) -> PackedBandInputs:
        """Apply `fn` to all six packed tensor fields, keeping `batch_size`."""
        return PackedBandInputs(
            flux_ref=fn(self.flux_ref),
            wht_cal=fn(self.wht_cal),
            m_opt=fn(self.m_opt),
            batch_idx=fn(self.batch_idx),
            stream_id=fn(self.stream_id),
            band_slot=fn(self.band_slot),
            batch_size=self.batch_size,
        )


def derive_four_channel_inputs(
    flux_ref: torch.Tensor, wht_cal: torch.Tensor
) -> torch.Tensor:
    """Derive the 4 canonical channels (asinh_f, asinh_snr, log_wht, mask) on device."""
    valid = torch.isfinite(flux_ref) & torch.isfinite(wht_cal) & (wht_cal > 0.0)
    mask = valid.to(dtype=flux_ref.dtype)
    sf = torch.where(valid, flux_ref, 0.0)
    sw = torch.where(valid, wht_cal, 0.0)
    ch0 = mask * torch.asinh(sf / CANONICAL_F0)
    ch1 = mask * torch.asinh(sf * torch.sqrt(sw) / ASINH_SNR_SCALE)
    ch2 = mask * (0.5 * torch.log((sw * 100.0).clamp(min=1e-12))).clamp(-8.0, 8.0)
    return torch.stack([ch0, ch1, ch2, mask], dim=1)


def apply_d4_transform(x: torch.Tensor, k: int) -> torch.Tensor:
    """Apply deterministic dihedral D4 transform k in [0..7] to the last two axes."""
    rot = k % D4_FLIP_START
    out = torch.rot90(x, k=rot, dims=(-2, -1))
    return torch.flip(out, dims=(-1,)) if k >= D4_FLIP_START else out


def unified_physical_rope_coords(  # noqa: PLR0913 Grid options are keyword-only.
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    *,
    num_band_tokens: int = NUM_BAND_TOKENS,
    patch_size_core: int = 8,
    patch_size_wide: int = 8,
    num_control_tokens: int = NUM_CONTROL_TOKENS,
) -> torch.Tensor:
    """Return unified FP32 2D RoPE coordinates in 0.24-arcsec physical units."""
    _ = dtype
    c_side, w_side = STAMP_SIDE // patch_size_core, STAMP_SIDE // patch_size_wide
    c_span = 3.5 * (1.0 - 1.0 / c_side) / (1.0 - 1.0 / 8.0)
    gy_c, gx_c = torch.meshgrid(
        torch.linspace(-c_span, c_span, c_side, device=device, dtype=torch.float32),
        torch.linspace(-c_span, c_span, c_side, device=device, dtype=torch.float32),
        indexing="ij",
    )
    core = torch.stack([gx_c.reshape(-1), gy_c.reshape(-1)], dim=-1)
    gy_w, gx_w = torch.meshgrid(
        torch.linspace(-3.5, 3.5, w_side, device=device, dtype=torch.float32),
        torch.linspace(-3.5, 3.5, w_side, device=device, dtype=torch.float32),
        indexing="ij",
    )
    wide = torch.stack([gx_w.reshape(-1), gy_w.reshape(-1)], dim=-1) * WIDE_PITCH_SCALE
    zeros = torch.zeros(
        (num_band_tokens + num_control_tokens, 2), device=device, dtype=torch.float32
    )
    return torch.cat([core, core, wide, zeros], dim=0)


def _precompute_axial_rope(coords: torch.Tensor, head_dim: int) -> RopeTable:
    """Precompute FP32 (cos, sin) tables for 2D axial rotary embeddings."""
    coords_f = coords.float()
    quarter = head_dim // 4
    freqs = torch.exp(
        torch.arange(quarter, device=coords_f.device, dtype=torch.float32)
        * (-math.log(10000.0) / max(quarter, 1))
    )
    ang = torch.cat(
        [coords_f[:, 0:1] * freqs[None, :], coords_f[:, 1:2] * freqs[None, :]],
        dim=-1,
    )
    return torch.cos(ang)[None, None, :, :], torch.sin(ang)[None, None, :, :]


def apply_axial_rope(x: torch.Tensor, rope: RopeTable) -> torch.Tensor:
    """Apply precomputed FP32 rotary embeddings to (B, H, T, d_h)."""
    cos, sin = rope
    half = cos.shape[-1]
    d_h = x.shape[-1]
    x_f = x.float()
    x1, x2 = x_f[..., :half], x_f[..., half : 2 * half]
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    out = torch.cat([rot, x_f[..., 2 * half :]], dim=-1) if 2 * half < d_h else rot
    return out.to(dtype=x.dtype)


class SwiGLUBlock(nn.Module):
    """Implement a Pre-RMSNorm Transformer block.

    This block combines QK-RMSNorm, 2D RoPE, SwiGLU, and LayerScale.
    """

    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.embed_dim // cfg.num_heads
        self.norm1 = nn.RMSNorm(cfg.embed_dim, eps=1e-6)
        self.qkv = nn.Linear(cfg.embed_dim, 3 * cfg.embed_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(cfg.embed_dim, cfg.embed_dim, bias=False)
        self.ls1 = nn.Parameter(torch.full((cfg.embed_dim,), LAYERSCALE_INIT))
        self.norm2 = nn.RMSNorm(cfg.embed_dim, eps=1e-6)
        self.w12 = nn.Linear(cfg.embed_dim, 2 * cfg.mlp_dim, bias=False)
        self.w3 = nn.Linear(cfg.mlp_dim, cfg.embed_dim, bias=False)
        self.ls2 = nn.Parameter(torch.full((cfg.embed_dim,), LAYERSCALE_INIT))

    def _attn(
        self,
        x: torch.Tensor,
        rope: RopeTable,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, seq, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_axial_rope(self.q_norm(q).transpose(1, 2), rope)
        k = apply_axial_rope(self.k_norm(k).transpose(1, 2), rope)
        out = F.scaled_dot_product_attention(
            q, k, v.transpose(1, 2), attn_mask=attn_mask
        )
        flat = out.transpose(1, 2).reshape(bsz, seq, dim)
        return cast("torch.Tensor", self.proj(flat))

    @override
    def forward(
        self,
        x: torch.Tensor,
        rope: RopeTable,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = x + self.ls1 * self._attn(self.norm1(x), rope, attn_mask)
        g, u = self.w12(self.norm2(h)).chunk(2, dim=-1)
        return cast("torch.Tensor", h + self.ls2 * self.w3(F.silu(g) * u))


def _core_gauss_weights(
    side: int, *, sigma_cells: float, device: torch.device
) -> torch.Tensor:
    coords = torch.arange(side, device=device, dtype=torch.float32) - (side - 1) / 2.0
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    r2 = gx.square() + gy.square()
    return (
        torch.exp(-0.5 * r2 / (sigma_cells**2)).reshape(1, side * side).clamp(min=1e-4)
    )


def active_stream_patches(
    sig: torch.Tensor,
    wht: torch.Tensor,
    slot: torch.Tensor,
    *,
    shape_spec: tuple[int, int, int, int],
    snr_thresh: float = V7_PATCH_ACTIVE_SNR,
) -> torch.Tensor:
    """Return `(B, n_tok)` boolean active patches with patch SNR above `snr_thresh`."""
    bsz, n_grp, side, p_px = shape_spec
    best = torch.zeros((n_grp, side * side), device=sig.device)
    if sig.shape[0] > 0:
        num = sig.reshape(-1, side, p_px, side, p_px).sum(dim=(2, 4)).flatten(1)
        den = wht.reshape(-1, side, p_px, side, p_px).sum(dim=(2, 4)).flatten(1)
        snr = num / den.clamp(min=1e-12).sqrt()
        best = best.scatter_reduce(
            0, slot[:, None].expand_as(snr), snr, "amax", include_self=True
        )
    return (best > snr_thresh).reshape(bsz, -1)


class PackedFilmDofaStem(nn.Module):
    """Run a dynamic ragged-packed FiLM+Linear dual-scale DOFA tokeniser."""

    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.patch_size_core == 4:  # noqa: PLR2004 p=4 core uses 2 stride-2 conv stages.
            self.conv = nn.Sequential(
                nn.Conv2d(4, 96, kernel_size=2, stride=2, padding=0),
                nn.GELU(),
                nn.Conv2d(96, STEM_DIM, kernel_size=2, stride=2, padding=0),
            )
            self.wide_down: nn.Module | None = nn.Conv2d(
                STEM_DIM, STEM_DIM, kernel_size=2, stride=2, padding=0
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(4, 64, kernel_size=2, stride=2, padding=0),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=2, stride=2, padding=0),
                nn.GELU(),
                nn.Conv2d(128, STEM_DIM, kernel_size=2, stride=2, padding=0),
            )
            self.wide_down = None
        self.film = nn.Sequential(
            nn.Linear(OPT_META_DIM, 128),
            nn.GELU(),
            nn.Linear(128, 2 * STEM_DIM),
        )
        self.out_proj = nn.Linear(
            2 * STEM_DIM if cfg.stem_version == "v7" else STEM_DIM, cfg.embed_dim
        )
        self.band_meta_proj: nn.Module | None = (
            nn.Linear(3, cfg.embed_dim) if cfg.stem_version == "v7" else None
        )
        self.control_tokens = nn.Parameter(
            torch.randn(1, cfg.num_control_tokens, cfg.embed_dim) * 0.02
        )
        self.stream_emb = nn.Parameter(torch.randn(3, 1, cfg.embed_dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, cfg.embed_dim) * 0.02)
        ordered = sorted(
            BAND_REGISTRY.values(), key=lambda spec: (spec.lam_um, spec.name)
        )
        band_coords = torch.tensor(
            [
                [math.log(spec.lam_um / 2.0), math.log(spec.dlam_um / spec.lam_um)]
                for spec in ordered
            ],
            dtype=torch.float32,
        )
        self.register_buffer("band_m_opt_table", band_coords, persistent=False)

    def _visible_band_features(
        self,
        feat: torch.Tensor,
        packed: PackedBandInputs,
        spatial_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, dt = packed.batch_size, feat.dtype
        if spatial_mask is None:
            ones = torch.ones((feat.shape[0], 1), device=feat.device, dtype=dt)
            return feat.mean(dim=1), ones
        vis = ~spatial_mask.view(bsz, 3, NUM_SPATIAL_STREAM)[
            packed.batch_idx, packed.stream_id
        ]
        vis_f = vis.to(dtype=dt)
        vis_cnt = vis_f.sum(dim=1, keepdim=True)
        has_vis = (vis_cnt > 0.0).to(dtype=dt)
        pooled = (feat * vis_f.unsqueeze(-1)).sum(dim=1) / vis_cnt.clamp(min=1.0)
        return pooled, has_vis

    def _resolve_band_slots(self, packed: PackedBandInputs) -> torch.Tensor:
        nb = self.cfg.num_band_tokens
        if nb <= NUM_BAND_TOKENS:
            return packed.band_slot
        table = cast("torch.Tensor", self.band_m_opt_table)
        d2 = (
            (packed.m_opt[:, :2].float().unsqueeze(1) - table.unsqueeze(0))
            .square()
            .sum(dim=-1)
        )
        return d2.argmin(dim=-1).clamp(max=nb - 1)

    def _scatter_streams(
        self,
        feat: torch.Tensor,
        packed: PackedBandInputs,
        spatial_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, dev, dt = packed.batch_size, feat.device, feat.dtype
        s_flat = packed.batch_idx * 3 + packed.stream_id
        spatial = torch.zeros(
            (bsz * 3, NUM_SPATIAL_STREAM, STEM_DIM), device=dev, dtype=dt
        ).index_add_(0, s_flat, feat)
        s_cnt = torch.zeros((bsz * 3, 1, 1), device=dev, dtype=dt).index_add_(
            0, s_flat, torch.ones((feat.shape[0], 1, 1), device=dev, dtype=dt)
        )
        nb = self.cfg.num_band_tokens
        b_flat = packed.batch_idx * nb + self._resolve_band_slots(packed)
        band_pool, has_vis = self._visible_band_features(feat, packed, spatial_mask)
        band_tok = torch.zeros((bsz * nb, STEM_DIM), device=dev, dtype=dt).index_add_(
            0, b_flat, band_pool.to(dtype=dt)
        )
        b_cnt = torch.zeros((bsz * nb, 1), device=dev, dtype=dt).index_add_(
            0, b_flat, has_vis.to(dtype=dt)
        )
        return (
            (spatial / s_cnt.clamp(min=1.0)).view(bsz, 3, NUM_SPATIAL_STREAM, STEM_DIM),
            (band_tok / b_cnt.clamp(min=1.0)).view(bsz, nb, STEM_DIM),
            torch.cat(
                [
                    (s_cnt.view(bsz, 3) > 0.0).repeat_interleave(
                        NUM_SPATIAL_STREAM, dim=1
                    ),
                    b_cnt.view(bsz, nb) > 0.0,
                    torch.ones(
                        (bsz, self.cfg.num_control_tokens),
                        device=dev,
                        dtype=torch.bool,
                    ),
                ],
                dim=1,
            ),
        )

    def _mask_spatial_tokens(
        self, s_proj: torch.Tensor, spatial_mask: torch.Tensor | None
    ) -> torch.Tensor:
        if spatial_mask is None:
            return s_proj
        n_c = self.cfg.n_core_tokens
        n_w, emb = self.cfg.n_wide_tokens, self.cfg.embed_dim
        stream_flat = torch.cat(
            [
                self.stream_emb[0:1].expand(1, n_c, emb),
                self.stream_emb[1:2].expand(1, n_c, emb),
                self.stream_emb[2:3].expand(1, n_w, emb),
            ],
            dim=1,
        )
        masked_tok = (self.mask_token + stream_flat).to(dtype=s_proj.dtype)
        return torch.where(spatial_mask.unsqueeze(-1), masked_tok, s_proj)

    def _two_moment_stream(
        self,
        feat_full: torch.Tensor,
        feat_nobeta: torch.Tensor,
        *,
        lam: torch.Tensor,
        s_idx: torch.Tensor,
        n_groups: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute FP32 [mu, ridge-normalised wavelength slope] per (obj, stream)."""
        dev, n_tok = feat_full.device, feat_full.shape[1]
        lam_f = lam.float()
        cnt = torch.zeros((n_groups,), device=dev).index_add_(
            0, s_idx, torch.ones_like(lam_f)
        )
        inv = cnt.clamp(min=1.0)
        mu = (
            torch.zeros((n_groups, n_tok, STEM_DIM), device=dev).index_add_(
                0, s_idx, feat_full.float()
            )
            / inv[:, None, None]
        )
        fn = feat_nobeta.float()
        mu_nb = (
            torch.zeros((n_groups, n_tok, STEM_DIM), device=dev).index_add_(
                0, s_idx, fn
            )
            / inv[:, None, None]
        )
        d_lam = (
            lam_f
            - (torch.zeros((n_groups,), device=dev).index_add_(0, s_idx, lam_f) / inv)[
                s_idx
            ]
        )
        var_lam = (
            torch.zeros((n_groups,), device=dev).index_add_(0, s_idx, d_lam.square())
            / inv
        )
        cov = (
            torch.zeros((n_groups, n_tok, STEM_DIM), device=dev).index_add_(
                0, s_idx, d_lam[:, None, None] * (fn - mu_nb[s_idx])
            )
            / inv[:, None, None]
        )
        slope = cov / torch.sqrt(var_lam + V7_SLOPE_RIDGE**2)[:, None, None]
        return torch.cat([mu, slope], dim=-1).to(dtype=feat_full.dtype), cnt > 0.0

    def _v7_band_pool(
        self,
        feat: torch.Tensor,
        vis_mask: torch.Tensor | None,
        *,
        side: int,
        sigma_cells: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_w = _core_gauss_weights(side, sigma_cells=sigma_cells, device=feat.device)
        if vis_mask is None:
            w_g = g_w.expand(feat.shape[0], -1)
            w_u = torch.ones_like(w_g)
            has_vis = torch.ones((feat.shape[0], 1), device=feat.device)
        else:
            vf = vis_mask.float()
            w_g = g_w * vf
            w_u = vf
            has_vis = (vf.sum(dim=1, keepdim=True) > 0.0).float()
        f32 = feat.float()
        g_pool = (f32 * w_g.unsqueeze(-1)).sum(dim=1) / w_g.sum(
            dim=1, keepdim=True
        ).clamp(min=1e-6)
        u_pool = (f32 * w_u.unsqueeze(-1)).sum(dim=1) / w_u.sum(
            dim=1, keepdim=True
        ).clamp(min=1.0)
        return torch.cat([g_pool, u_pool], dim=-1).to(dtype=feat.dtype), has_vis

    def _v7_scatter_bands(
        self,
        pooled: torch.Tensor,
        has_vis: torch.Tensor,
        packed: PackedBandInputs,
        *,
        keep_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, nb, dev = packed.batch_size, self.cfg.num_band_tokens, pooled.device
        b_flat = (
            packed.batch_idx[keep_idx] * nb + self._resolve_band_slots(packed)[keep_idx]
        )
        # Deduplicate LW core + wide by giving core records (stream_id < 2) priority.
        is_core = (packed.stream_id[keep_idx] < NUM_CORE_STREAMS).float()
        has_core = torch.zeros((bsz * nb,), device=dev).index_add_(0, b_flat, is_core)
        w_rec = has_vis * (
            (has_core[b_flat] == 0.0) | (is_core > 0.0)
        ).float().unsqueeze(-1)
        cnt = torch.zeros((bsz * nb, 1), device=dev).index_add_(0, b_flat, w_rec)
        inv = cnt.clamp(min=1.0)
        tok_n = (
            torch.zeros((bsz * nb, 2 * STEM_DIM), device=dev).index_add_(
                0, b_flat, pooled.float() * w_rec
            )
            / inv
        ).to(dtype=pooled.dtype)
        proj = self.out_proj(tok_n)
        if self.band_meta_proj is not None:
            meta_n = (
                torch.zeros((bsz * nb, 3), device=dev).index_add_(
                    0, b_flat, packed.m_opt[keep_idx, :3].float() * w_rec
                )
                / inv
            ).to(dtype=pooled.dtype)
            proj = proj + self.band_meta_proj(meta_n)
        return proj.view(bsz, nb, self.cfg.embed_dim), (cnt.view(bsz, nb) > 0.0)

    def _v7_encode_subset(
        self,
        conv_map: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        *,
        idx: torch.Tensor,
        downsample: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sub = conv_map[idx]
        if downsample and self.wide_down is not None:
            w_side = self.cfg.wide_grid_side
            sub = (
                self.wide_down(sub)
                if idx.numel() > 0
                else sub.new_empty((0, sub.shape[1], w_side, w_side))
            )
        h = sub.flatten(2).transpose(1, 2)
        fn = (1.0 + gamma[idx, None, :]) * h
        return fn + beta[idx, None, :], fn

    def _v7_encode_stream(
        self,
        packed: PackedBandInputs,
        conv_map: torch.Tensor,
        *,
        film_gb: tuple[torch.Tensor, torch.Tensor],
        idx: torch.Tensor,
        is_wide: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = packed.batch_size
        ff, fn = self._v7_encode_subset(
            conv_map, film_gb[0], film_gb[1], idx=idx, downsample=is_wide
        )
        s_idx = (
            packed.batch_idx[idx]
            if is_wide
            else packed.batch_idx[idx] * 2 + packed.stream_id[idx]
        )
        sp, ok = self._two_moment_stream(
            ff,
            fn,
            lam=packed.m_opt[idx, 0],
            s_idx=s_idx,
            n_groups=bsz if is_wide else bsz * 2,
        )
        if is_wide:
            s_tok = self.out_proj(sp) + self.stream_emb[2:3, :, :]
            ok_tok = ok.view(bsz, 1).repeat_interleave(self.cfg.n_wide_tokens, dim=1)
        else:
            n_c, emb = self.cfg.n_core_tokens, self.cfg.embed_dim
            s_tok = (
                self.out_proj(sp).view(bsz, 2, n_c, emb)
                + self.stream_emb[None, :2, :, :]
            ).reshape(bsz, 2 * n_c, emb)
            ok_tok = ok.view(bsz, 2).repeat_interleave(n_c, dim=1)
        return s_tok, ok_tok, ff

    def _v7_encode_bands(
        self,
        packed: PackedBandInputs,
        feats: tuple[torch.Tensor, torch.Tensor],
        idx_pair: tuple[torch.Tensor, torch.Tensor],
        *,
        spatial_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = packed.batch_size
        ff_c, ff_w = feats
        core_i, wide_i = idx_pair
        n_c = self.cfg.n_core_tokens
        bp_c, hv_c = self._v7_band_pool(
            ff_c,
            None
            if spatial_mask is None
            else ~spatial_mask[:, : 2 * n_c].view(bsz, 2, n_c)[
                packed.batch_idx[core_i], packed.stream_id[core_i]
            ],
            side=self.cfg.core_grid_side,
            sigma_cells=0.24 / (0.03 * self.cfg.patch_size_core),
        )
        bp_w, hv_w = self._v7_band_pool(
            ff_w,
            None
            if spatial_mask is None
            else ~spatial_mask[:, 2 * n_c :][packed.batch_idx[wide_i]],
            side=self.cfg.wide_grid_side,
            sigma_cells=1.0,
        )
        return self._v7_scatter_bands(
            torch.cat([bp_c, bp_w], dim=0),
            torch.cat([hv_c, hv_w], dim=0),
            packed,
            keep_idx=torch.cat([core_i, wide_i], dim=0),
        )

    def _forward_v7(
        self,
        packed: PackedBandInputs,
        *,
        spatial_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        conv_map = self.conv(
            derive_four_channel_inputs(packed.flux_ref, packed.wht_cal)
        )
        film_gb = self.film(packed.m_opt).chunk(2, dim=-1)
        idx_pair = (
            torch.nonzero(
                packed.stream_id < NUM_CORE_STREAMS, as_tuple=False
            ).flatten(),
            torch.nonzero(packed.stream_id == WIDE_STREAM_ID, as_tuple=False).flatten(),
        )
        core = self._v7_encode_stream(
            packed, conv_map, film_gb=film_gb, idx=idx_pair[0], is_wide=False
        )
        wide = self._v7_encode_stream(
            packed, conv_map, film_gb=film_gb, idx=idx_pair[1], is_wide=True
        )
        band_proj, band_ok = self._v7_encode_bands(
            packed, (core[2], wide[2]), idx_pair, spatial_mask=spatial_mask
        )
        ctrl_ok = torch.ones(
            (packed.batch_size, self.cfg.num_control_tokens),
            device=packed.flux_ref.device,
            dtype=torch.bool,
        )
        s_proj = self._mask_spatial_tokens(
            torch.cat([core[0], wide[0]], dim=1), spatial_mask
        )
        tokens = torch.cat(
            [s_proj, band_proj, self.control_tokens.expand(packed.batch_size, -1, -1)],
            dim=1,
        )
        return tokens, torch.cat([core[1], wide[1], band_ok, ctrl_ok], dim=1)

    @override
    def forward(
        self,
        packed: PackedBandInputs,
        *,
        spatial_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.stem_version == "v7":
            return self._forward_v7(packed, spatial_mask=spatial_mask)
        x4 = derive_four_channel_inputs(packed.flux_ref, packed.wht_cal)
        h = self.conv(x4).flatten(2).transpose(1, 2)
        gamma, beta = self.film(packed.m_opt).chunk(2, dim=-1)
        feat = (1.0 + gamma[:, None, :]) * h + beta[:, None, :]
        spatial, band_tok, pad_valid = self._scatter_streams(feat, packed, spatial_mask)
        s_proj = (self.out_proj(spatial) + self.stream_emb[None, :, :, :]).reshape(
            packed.batch_size, 3 * NUM_SPATIAL_STREAM, self.cfg.embed_dim
        )
        s_proj = self._mask_spatial_tokens(s_proj, spatial_mask)
        ctrl = self.control_tokens.expand(packed.batch_size, -1, -1)
        return torch.cat([s_proj, self.out_proj(band_tok), ctrl], dim=1), pad_valid


class JEPAPredictor(nn.Module):
    """Predict masked JEPA targets with a lightweight asymmetric transformer."""

    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_band_tokens = cfg.num_band_tokens
        pred_dim = cfg.dec_dim
        pred_heads = cfg.dec_heads
        pred_depth = max(1, cfg.dec_depth // 2)
        self.head_dim = pred_dim // pred_heads
        self.in_proj = nn.Linear(cfg.embed_dim, pred_dim)
        self.pred_mask_token = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)
        self.band_query_emb: nn.Parameter | None = (
            nn.Parameter(torch.randn(1, cfg.num_band_tokens, pred_dim) * 0.02)
            if cfg.stem_version == "v7"
            else None
        )
        self.blocks = nn.ModuleList([
            SwiGLUBlock(
                BackboneConfig(
                    depth=pred_depth,
                    embed_dim=pred_dim,
                    num_heads=pred_heads,
                    mlp_dim=pred_dim * 3,
                )
            )
            for _ in range(pred_depth)
        ])
        self.norm = nn.RMSNorm(pred_dim, eps=1e-6)
        self.out_proj = nn.Linear(pred_dim, cfg.embed_dim)
        self._rope_cache: dict[tuple[str, int], RopeTable] = {}

    @override
    def forward(
        self,
        tokens: torch.Tensor,
        spatial_mask: torch.Tensor,
        pad_valid: torch.Tensor | None = None,
        *,
        band_query_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict target latent representations at masked spatial and band slots."""
        h = self.in_proj(tokens)
        n_sp, n_b = self.cfg.n_spatial_tokens, self.num_band_tokens
        q_tok = self.pred_mask_token.to(dtype=h.dtype)
        h_sp = torch.where(spatial_mask.unsqueeze(-1), h[:, :n_sp] + q_tok, h[:, :n_sp])
        h_band = h[:, n_sp : n_sp + n_b]
        if band_query_mask is not None and self.band_query_emb is not None:
            h_band = torch.where(
                band_query_mask.unsqueeze(-1),
                (self.band_query_emb + q_tok).to(dtype=h.dtype),
                h_band,
            )
        h = torch.cat([h_sp, h_band, h[:, n_sp + n_b :]], dim=1)
        rope = _cached_axial_rope(
            self._rope_cache, self.cfg, device=tokens.device, head_dim=self.head_dim
        )
        attn_mask = None if pad_valid is None else pad_valid[:, None, None, :]
        for blk in self.blocks:
            h = blk(h, rope, attn_mask=attn_mask)
        out = cast("torch.Tensor", self.out_proj(self.norm(h)))
        if pad_valid is not None:
            keep = pad_valid
            if band_query_mask is not None:
                full_q = torch.zeros_like(pad_valid)
                full_q[:, :n_sp] = spatial_mask
                full_q[:, n_sp : n_sp + n_b] = band_query_mask
                keep = pad_valid | full_q
            out = out * keep.to(dtype=out.dtype).unsqueeze(-1)
        return out


class PixelReconstructionDecoder(nn.Module):
    """Decode depth-invariant surface brightness during Engine 1 pretraining."""

    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.dec_dim // cfg.dec_heads
        self.proj = nn.Linear(cfg.embed_dim, cfg.dec_dim)
        self.blocks = nn.ModuleList([
            SwiGLUBlock(
                BackboneConfig(
                    depth=cfg.dec_depth,
                    embed_dim=cfg.dec_dim,
                    num_heads=cfg.dec_heads,
                    mlp_dim=cfg.dec_dim * 3,
                )
            )
            for _ in range(cfg.dec_depth)
        ])
        self.norm = nn.RMSNorm(cfg.dec_dim, eps=1e-6)
        p_core = cfg.patch_size_core
        self.band_head = nn.Sequential(
            nn.Linear(cfg.dec_dim + OPT_META_DIM, cfg.dec_dim),
            nn.GELU(),
            nn.Linear(cfg.dec_dim, p_core * p_core),
        )
        self.band_head_wide: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(cfg.dec_dim + OPT_META_DIM, cfg.dec_dim),
                nn.GELU(),
                nn.Linear(cfg.dec_dim, cfg.patch_size_wide * cfg.patch_size_wide),
            )
            if p_core != cfg.patch_size_wide
            else None
        )

    def encode_tokens(
        self,
        tokens: torch.Tensor,
        coords: torch.Tensor,
        pad_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the shared decoder blocks once per object before per-band heads."""
        h = self.proj(tokens)
        rope = _precompute_axial_rope(coords, self.head_dim)
        attn_mask = None if pad_valid is None else pad_valid[:, None, None, :]
        for blk in self.blocks:
            h = blk(h, rope, attn_mask=attn_mask)
        h = self.norm(h)
        if pad_valid is not None:
            h = h * pad_valid.to(dtype=h.dtype).unsqueeze(-1)
        return cast("torch.Tensor", h)

    def _stream_decode_layout(
        self, stream_id: int
    ) -> tuple[int, int, int, int, nn.Sequential]:
        start, n_tok, side, patch_px = self.cfg.stream_layout(stream_id)
        head = (
            self.band_head_wide
            if stream_id == WIDE_STREAM_ID and self.band_head_wide is not None
            else self.band_head
        )
        return start, n_tok, side, patch_px, head

    def decode_band(
        self,
        decoded_tokens: torch.Tensor,
        m_opt_band: torch.Tensor,
        *,
        stream_id: int = 0,
        target_batch_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project decoded stream tokens for one or more target bands (N, 64, 64)."""
        start, n_tok, side, p, head = self._stream_decode_layout(stream_id)
        stream_toks = decoded_tokens[:, start : start + n_tok]
        if target_batch_idx is not None:
            stream_toks = stream_toks[target_batch_idx]
        x = torch.cat([stream_toks, m_opt_band[:, None, :].expand(-1, n_tok, -1)], -1)
        lin0, act, lin1 = (
            cast("nn.Linear", head[0]),
            head[1],
            cast("nn.Linear", head[2]),
        )
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = act(F.linear(x.float(), lin0.weight.float(), lin0.bias.float()))
            patches = F.linear(h, lin1.weight.float(), lin1.bias.float())
        return (
            patches
            .view(-1, side, side, p, p)
            .permute(0, 1, 3, 2, 4)
            .reshape(-1, side * p, side * p)
        )

    @override
    def forward(
        self,
        tokens: torch.Tensor,
        coords: torch.Tensor,
        m_opt_band: torch.Tensor,
        *,
        stream_id: int = 0,
        pad_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict depth-invariant u_phys (B, 64, 64) for one target band and stream."""
        h = self.encode_tokens(tokens, coords, pad_valid=pad_valid)
        return self.decode_band(h, m_opt_band, stream_id=stream_id)


def _cached_axial_rope(
    cache: dict[tuple[str, int], RopeTable],
    cfg: BackboneConfig,
    *,
    device: torch.device,
    head_dim: int,
) -> RopeTable:
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    raw_idx = cast("int | None", getattr(device, "index", None))
    idx = (
        torch.cuda.current_device()
        if device.type == "cuda" and raw_idx is None
        else (-1 if raw_idx is None else int(raw_idx))
    )
    key = (device.type, idx)
    rope = None if capturing else cache.get(key)
    if rope is None:
        with torch.no_grad():
            rope = _precompute_axial_rope(cfg.rope_coords(device), head_dim)
        if not capturing:
            cache[key] = rope
    return rope


class JWSTFoundationBackbone(nn.Module):
    """Implement the Engine 1 multi-scale native JWST ViT.

    This backbone covers the `ViT-L+` (488M) and `JWST-ViT-1B` (1.02B) sizes.
    """

    def __init__(self, cfg: BackboneConfig | None = None) -> None:
        super().__init__()
        self.cfg = BackboneConfig() if cfg is None else cfg
        self.grad_checkpointing = self.cfg.grad_checkpointing
        self.head_dim = self.cfg.embed_dim // self.cfg.num_heads
        self.stem = PackedFilmDofaStem(self.cfg)
        self.blocks = nn.ModuleList([
            SwiGLUBlock(self.cfg) for _ in range(self.cfg.depth)
        ])
        self.norm = nn.RMSNorm(self.cfg.embed_dim, eps=1e-6)
        self.jepa_predictor = JEPAPredictor(self.cfg)
        self.decoder = PixelReconstructionDecoder(self.cfg)
        # MJy/sr checkpoints lack this key, so every loader rejects them. It must be a
        # parameter because the EMA copies no buffers.
        self.flux_unit_njy = nn.Parameter(torch.ones(()), requires_grad=False)
        self._rope_cache: dict[tuple[str, int], RopeTable] = {}

    def compile_blocks(
        self, *, include_heads: bool = True, dynamic: bool | None = None
    ) -> None:
        """Compile Transformer blocks in place and preserve state_dict keys."""
        for blk in self.blocks:
            blk.compile(mode="default", dynamic=dynamic)
        if include_heads and self.cfg.stem_version == "v7":
            for blk in self.jepa_predictor.blocks:
                blk.compile(mode="default", dynamic=dynamic)
            for blk in self.decoder.blocks:
                blk.compile(mode="default", dynamic=dynamic)

    def predict_jepa(
        self,
        tokens: torch.Tensor,
        spatial_mask: torch.Tensor,
        pad_valid: torch.Tensor | None = None,
        *,
        band_query_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the lightweight JEPA predictor over encoded tokens."""
        return cast(
            "torch.Tensor",
            self.jepa_predictor(
                tokens, spatial_mask, pad_valid, band_query_mask=band_query_mask
            ),
        )

    def _run_blocks_compact(
        self,
        tokens: torch.Tensor,
        pad_valid: torch.Tensor,
        *,
        rope: RopeTable,
        wanted: set[int],
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        # Exact column compaction: drop token positions unused across the whole batch.
        keep_cols = pad_valid.any(dim=0)
        keep_idx = torch.nonzero(keep_cols, as_tuple=False).flatten()
        n_tok = tokens.shape[1]
        readouts: dict[int, torch.Tensor] = {}
        if int(keep_idx.numel()) > n_tok - 16 or int(keep_idx.numel()) == 0:
            attn_mask = None if bool(pad_valid.all()) else pad_valid[:, None, None, :]
            h = tokens
            for idx, blk in enumerate(self.blocks, start=1):
                h = blk(h, rope, attn_mask=attn_mask)
                if idx in wanted:
                    readouts[idx] = h
            return h, readouts
        sub_valid = pad_valid[:, keep_idx]
        attn_mask = None if bool(sub_valid.all()) else sub_valid[:, None, None, :]
        sub_rope = (rope[0][:, :, keep_idx, :], rope[1][:, :, keep_idx, :])
        h_sub = tokens[:, keep_idx, :]
        for idx, blk in enumerate(self.blocks, start=1):
            h_sub = blk(h_sub, sub_rope, attn_mask=attn_mask)
            if idx in wanted:
                full_r = tokens.new_zeros(tokens.shape, dtype=h_sub.dtype)
                full_r[:, keep_idx, :] = h_sub
                readouts[idx] = full_r
        full_h = tokens.new_zeros(tokens.shape, dtype=h_sub.dtype)
        full_h[:, keep_idx, :] = h_sub
        return full_h, readouts

    def forward_tokens(
        self,
        packed: PackedBandInputs,
        *,
        spatial_mask: torch.Tensor | None = None,
        return_readouts: bool = True,
        compact: bool = True,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor], torch.Tensor]:
        """Encode packed inputs and return (final_tokens, readout_layers, pad_valid)."""
        tokens, pad_valid = self.stem(packed, spatial_mask=spatial_mask)
        rope = _cached_axial_rope(
            self._rope_cache, self.cfg, device=tokens.device, head_dim=self.head_dim
        )
        wanted = set(self.cfg.readout_layers) if return_readouts else set()
        if compact and not self.training and spatial_mask is None:
            h, readouts = self._run_blocks_compact(
                tokens, pad_valid, rope=rope, wanted=wanted
            )
        else:
            key_valid = pad_valid.clone()
            if spatial_mask is not None:
                key_valid[:, : self.cfg.n_spatial_tokens] &= ~spatial_mask
            attn_mask = key_valid[:, None, None, :]
            readouts = {}
            h = tokens
            for idx, blk in enumerate(self.blocks, start=1):
                if self.grad_checkpointing and self.training:
                    h = cast(
                        "torch.Tensor",
                        checkpoint(blk, h, rope, attn_mask, use_reentrant=False),
                    )
                else:
                    h = blk(h, rope, attn_mask=attn_mask)
                if idx in wanted:
                    readouts[idx] = h
        out = self.norm(h) * pad_valid.to(dtype=h.dtype).unsqueeze(-1)
        return out, readouts, pad_valid

    @override
    def forward(
        self,
        packed: PackedBandInputs,
        *,
        spatial_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cls_embedding [B, D], all_tokens [B, T, D])."""
        tokens, _, _ = self.forward_tokens(
            packed, spatial_mask=spatial_mask, return_readouts=False
        )
        return tokens[:, self.cfg.cls_idx], tokens


# Shared hint when a legacy MJy/sr checkpoint fails the flux_unit_njy check.
LEGACY_MJY_HINT = " (legacy MJy/sr checkpoint; use tag legacy-mjysr-fcb7962)"
UNUSED_BACKBONE_PREFIXES = ("decoder.", "jepa_predictor.")


def read_safetensors_metadata(path: Path) -> dict[str, str]:
    """Read `__metadata__` from a `.safetensors` header without loading tensors."""
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        meta = fh.metadata()
    return dict(meta) if meta else {}


def _validate_backbone_meta(path: Path, meta: dict[str, Any], *, preset: str) -> None:
    ckpt_preset = meta.get("preset")
    if isinstance(ckpt_preset, str) and ckpt_preset and ckpt_preset != preset:
        msg = f"{path} was exported for preset {ckpt_preset!r}, not {preset!r}."
        raise ValueError(msg)
    exp = BACKBONE_PRESETS.get(preset)
    if exp is None:
        return
    stem_ver = meta.get("stem_version")
    if isinstance(stem_ver, str) and stem_ver and stem_ver != exp.stem_version:
        msg = (
            f"{path} records stem_version={stem_ver!r}, "
            f"expected {exp.stem_version!r} for {preset!r}."
        )
        raise ValueError(msg)
    raw_patch = meta.get("patch_size_core")
    if raw_patch not in (None, ""):
        try:
            got_patch = int(raw_patch)
        except (TypeError, ValueError) as exc:
            msg = f"{path} has invalid patch_size_core={raw_patch!r}."
            raise ValueError(msg) from exc
        if got_patch != exp.patch_size_core:
            msg = (
                f"{path} records patch_size_core={got_patch}, "
                f"expected {exp.patch_size_core} for {preset!r}."
            )
            raise ValueError(msg)


def _extract_backbone_state(path: Path, *, preset: str) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        meta = read_safetensors_metadata(path)
        _validate_backbone_meta(path, meta, preset=preset)
        if not meta.get("preset"):
            sys.stderr.write(
                f"[backbone] {path} has no preset metadata; skipping preset check.\n"
            )
        return load_file(str(path), device="cpu")
    st = cast("dict[str, Any]", torch.load(path, map_location="cpu", weights_only=True))
    _validate_backbone_meta(path, st, preset=preset)
    ema = cast("dict[str, Any]", st.get("ema_shadow", st.get("ema", {})))
    shadow = cast("dict[str, torch.Tensor]", ema.get("shadow", {}))
    student = cast("dict[str, torch.Tensor]", st.get("student", {}))
    if not shadow and not student:
        return cast("dict[str, torch.Tensor]", st)
    return {**student, **shadow}


def load_backbone_checkpoint(
    model: JWSTFoundationBackbone, path: Path, *, preset: str
) -> None:
    """Load EMA-preferred backbone weights and verify preset and nJy unit provenance.

    Raises:
        RuntimeError: If required weights are missing or unexpected keys are present.
        ValueError: If checkpoint metadata records a different preset.
    """
    res = model.load_state_dict(
        _extract_backbone_state(path, preset=preset), strict=False
    )
    missing = [
        k for k in res.missing_keys if not k.startswith(UNUSED_BACKBONE_PREFIXES)
    ]
    if missing or res.unexpected_keys:
        hint = LEGACY_MJY_HINT if "flux_unit_njy" in missing else ""
        msg = (
            f"{path} does not match {preset}: missing {missing[:5]}, "
            f"unexpected {res.unexpected_keys[:5]}{hint}."
        )
        raise RuntimeError(msg)


def migrate_backbone_band_slots(
    state_dict: dict[str, torch.Tensor],
    target_cfg: BackboneConfig,
) -> dict[str, torch.Tensor]:
    """Validate and copy a checkpoint for a different num_band_tokens.

    No learnable weight in JWSTFoundationBackbone is indexed by
    num_band_tokens: band tokens are computed dynamically in the
    stem's scatter/gather path. This function asserts that invariant
    and returns a clean copy of the state_dict.

    Returns:
        A detached clone of the state_dict with all shapes verified.

    Raises:
        ValueError: If the source has missing, extra, or mismatched keys.
    """
    ref_sd = JWSTFoundationBackbone(target_cfg).state_dict()
    missing = set(ref_sd) - set(state_dict)
    extra = set(state_dict) - set(ref_sd)
    if missing:
        hint = LEGACY_MJY_HINT if "flux_unit_njy" in missing else ""
        msg = (
            f"Source state_dict lacks {len(missing)} keys: {sorted(missing)[:3]}{hint}"
        )
        raise ValueError(msg)
    if extra:
        msg = f"Source state_dict has {len(extra)} extra keys: {sorted(extra)[:3]}"
        raise ValueError(msg)
    for key in ref_sd:
        if state_dict[key].shape != ref_sd[key].shape:
            msg = (
                f"Shape mismatch for {key}: "
                f"{state_dict[key].shape} vs {ref_sd[key].shape}"
            )
            raise ValueError(msg)
    return {k: v.detach().clone() for k, v in state_dict.items()}


def _unwrap_compiled(model: nn.Module) -> nn.Module:
    return cast("nn.Module", getattr(model, "_orig_mod", model))


class FP32MasterEMA:
    """Update FP32 master EMA weights to avoid BF16 weight freeze at tau=0.9998."""

    def __init__(self, model: nn.Module, decay: float = EMA_DEFAULT_DECAY) -> None:
        self.decay = float(decay)
        raw = _unwrap_compiled(model)
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().float().clone()
            for name, param in raw.named_parameters()
        }
        self._names: list[str] = list(self.shadow.keys())
        self._shadows: list[torch.Tensor] = [self.shadow[n] for n in self._names]

    def to(self, device: torch.device | str) -> FP32MasterEMA:
        """Move all FP32 shadow weights to the target device."""
        target = torch.device(device)
        for name in self._names:
            self.shadow[name] = self.shadow[name].to(device=target, dtype=torch.float32)
        self._shadows = [self.shadow[n] for n in self._names]
        return self

    def state_dict(self) -> dict[str, Any]:
        """Serialise EMA decay and FP32 shadow parameters for checkpointing."""
        return {
            "decay": self.decay,
            "shadow": {k: v.detach().cpu().clone() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore EMA decay and FP32 shadow parameters and preserve the device."""
        if "decay" in state:
            self.decay = float(state["decay"])
        loaded = cast("dict[str, torch.Tensor]", state.get("shadow", state))
        for name, tensor in loaded.items():
            dev = self.shadow[name].device if name in self.shadow else tensor.device
            self.shadow[name] = (
                tensor.detach().to(device=dev, dtype=torch.float32).clone()
            )
        self._names = list(self.shadow.keys())
        self._shadows = [self.shadow[n] for n in self._names]

    @torch.no_grad()
    def update(self, student: nn.Module) -> None:
        """Update FP32 master weights from student parameters."""
        raw = _unwrap_compiled(student)
        named = dict(raw.named_parameters())
        if not self._names:
            return
        first_dev = named[self._names[0]].device
        if self._shadows[0].device != first_dev:
            self.to(first_dev)
        src = [
            named[n].detach().to(device=s.device, dtype=torch.float32)
            for n, s in zip(self._names, self._shadows, strict=True)
        ]
        weight = 1.0 - self.decay
        torch._foreach_lerp_(self._shadows, src, weight)  # pyright: ignore[reportPrivateUsage,reportPrivateImportUsage]

    @torch.no_grad()
    def copy_to(self, teacher: nn.Module) -> None:
        """Load FP32 master weights into the teacher module cast to its dtype."""
        raw = _unwrap_compiled(teacher)
        dst: list[torch.Tensor] = []
        src: list[torch.Tensor] = []
        for name, param in raw.named_parameters():
            sh = self.shadow[name]
            if param.data_ptr() == sh.data_ptr() and param.dtype == sh.dtype:
                continue
            dst.append(param)
            src.append(sh.to(dtype=param.dtype, device=param.device))
        if not dst:
            return
        torch._foreach_copy_(dst, src)  # pyright: ignore[reportPrivateUsage,reportPrivateImportUsage]


def _epps_pulley_quadrature(
    num_knots: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_grid = torch.linspace(
        0.0, SIGREG_T_MAX, num_knots, device=device, dtype=torch.float32
    )
    dt = SIGREG_T_MAX / max(num_knots - 1, 1)
    quad_w = torch.full((num_knots,), dt, device=device, dtype=torch.float32)
    quad_w[0] *= 0.5
    quad_w[-1] *= 0.5
    target = torch.exp(-0.5 * (t_grid**2))[None, :]
    return t_grid, quad_w, target


def sigreg_loss(
    z: torch.Tensor,
    *,
    num_slices: int = SIGREG_SLICES,
    num_knots: int = SIGREG_KNOTS,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute Epps-Pulley isotropic Gaussianity regularisation (LeJEPA SIGReg)."""
    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        zf = z.float()
        if valid_mask is None and zf.shape[0] < MIN_SIGREG_BATCH:
            return torch.zeros((), device=z.device, dtype=torch.float32)
        if valid_mask is not None:
            zf = torch.where(valid_mask.unsqueeze(-1), zf, 0.0)
        dirs = torch.randn(
            (zf.shape[-1], num_slices), device=z.device, dtype=torch.float32
        )
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-6)
        t_grid, quad_w, target = _epps_pulley_quadrature(num_knots, z.device)
        angles = (zf @ dirs)[:, :, None] * t_grid[None, None, :]
        if valid_mask is None:
            n_eff = torch.tensor(
                float(zf.shape[0]), device=z.device, dtype=torch.float32
            )
            emp_re, emp_im = (
                torch.cos(angles).mean(dim=0),
                torch.sin(angles).mean(dim=0),
            )
        else:
            w = valid_mask.float()
            n_eff = w.sum()
            emp_re = (torch.cos(angles) * w[:, None, None]).sum(dim=0) / n_eff.clamp(
                min=1.0
            )
            emp_im = (torch.sin(angles) * w[:, None, None]).sum(dim=0) / n_eff.clamp(
                min=1.0
            )
        loss = (
            n_eff
            * ((target * ((emp_re - target) ** 2 + emp_im**2)) * quad_w[None, :])
            .sum(dim=-1)
            .mean()
        )
        return torch.where(n_eff >= MIN_SIGREG_BATCH, loss, torch.zeros_like(loss))


def _sample_visible_spatial_tokens(
    student_tokens: torch.Tensor, vis_mask: torch.Tensor, *, max_per_obj: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, n_sp, dim = student_tokens.shape
    scores = torch.rand((bsz, n_sp), device=student_tokens.device) + vis_mask.float()
    k = min(max_per_obj, n_sp)
    idx = torch.topk(scores, k=k, dim=1).indices
    picked = torch.gather(student_tokens, 1, idx.unsqueeze(-1).expand(-1, -1, dim))
    picked_valid = torch.gather(vis_mask, 1, idx)
    return picked.reshape(-1, dim), picked_valid.reshape(-1)


def engine1_total_loss(  # noqa: PLR0913 Loss API requires these parameters.
    student_tokens: torch.Tensor,
    teacher_tokens: torch.Tensor,
    *,
    spatial_mask: torch.Tensor,
    u_phys_pred: torch.Tensor,
    target_flux_wht: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    pad_valid: torch.Tensor | None = None,
    s_pred: torch.Tensor | None = None,
    num_band_tokens: int = NUM_BAND_TOKENS,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the hardened 3-term loss L_JEPA + 0.05 * L_SIGReg + 0.015 * L_WHT-PH."""
    n_sp = 3 * NUM_SPATIAL_STREAM
    sp_valid = (
        torch.ones_like(spatial_mask) if pad_valid is None else pad_valid[:, :n_sp]
    )
    jepa = _unit_masked_l2(
        (student_tokens if s_pred is None else s_pred)[:, :n_sp],
        teacher_tokens[:, :n_sp],
        spatial_mask & sp_valid,
    )
    cls_z = student_tokens[:, n_sp + num_band_tokens]
    vis_toks, vis_valid = _sample_visible_spatial_tokens(
        student_tokens[:, :n_sp], sp_valid & (~spatial_mask)
    )
    sigreg = 0.5 * (sigreg_loss(cls_z) + sigreg_loss(vis_toks, valid_mask=vis_valid))
    wht_ph = pseudo_huber_wht_loss(
        u_phys_pred,
        target_flux_wht[0],
        target_flux_wht[1],
        pix_mask=target_flux_wht[2],
    )
    return jepa + 0.05 * sigreg + 0.015 * wht_ph, {
        "jepa": jepa.detach(),
        "sigreg": sigreg.detach(),
        "wht_ph": wht_ph.detach(),
    }


def _stream_dense_weights(stream_mask: torch.Tensor, side: int) -> torch.Tensor:
    """Return distance-decayed weights to nearest masked patch, 0 if unmasked."""
    bsz = stream_mask.shape[0]
    dev = stream_mask.device
    has_mask = stream_mask.any(dim=1)
    coords = torch.arange(side, device=dev, dtype=torch.float32)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    xy = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    dist = torch.cdist(xy, xy)[None, :, :]
    d_min = (
        torch
        .where(
            stream_mask[:, None, :],
            dist,
            torch.full_like(dist, 1e6).expand(bsz, -1, -1),
        )
        .min(dim=-1)
        .values
    )
    w = torch.exp(-d_min / 2.0) * (~stream_mask).float()
    return torch.where(has_mask[:, None], w, torch.zeros_like(w))


def _vjepa_dense_visible_loss(
    s_pred: torch.Tensor,
    t_tok: torch.Tensor,
    *,
    cfg: BackboneConfig,
    spatial_mask: torch.Tensor,
    active_vis: torch.Tensor,
) -> torch.Tensor:
    """Supervise active visible patches on zero-band-drop samples (V-JEPA 2.1 arm)."""
    n_c = cfg.n_core_tokens
    w_all = torch.cat(
        [
            _stream_dense_weights(spatial_mask[:, :n_c], cfg.core_grid_side),
            _stream_dense_weights(spatial_mask[:, n_c : 2 * n_c], cfg.core_grid_side),
            _stream_dense_weights(spatial_mask[:, 2 * n_c :], cfg.wide_grid_side),
        ],
        dim=1,
    )
    return _unit_masked_l2(
        s_pred[:, : cfg.n_spatial_tokens],
        t_tok[:, : cfg.n_spatial_tokens],
        w_all * active_vis.float(),
    )


def _pooled_sigreg_and_varfloor(
    student_spatial: torch.Tensor, vis_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    vis_toks, vis_valid = _sample_visible_spatial_tokens(
        student_spatial, vis_mask, max_per_obj=16
    )
    n_vis = vis_valid.float().sum().clamp(min=1.0)
    sigreg = sigreg_loss(vis_toks, valid_mask=vis_valid) * (SIGREG_V7_N_REF / n_vis)
    v_sel = vis_toks[vis_valid].float()
    var_floor = (
        F.relu(1.0 - v_sel.std(dim=0, unbiased=False)).mean()
        if v_sel.shape[0] >= MIN_SIGREG_BATCH
        else torch.zeros((), device=student_spatial.device, dtype=torch.float32)
    )
    return sigreg, var_floor


def _unit_masked_l2(
    pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    w_f = weight.float()
    diff = F.normalize(pred.float(), dim=-1) - F.normalize(
        target.detach().float(), dim=-1
    )
    return (diff.pow(2).sum(dim=-1) * w_f).sum() / w_f.sum().clamp(min=1.0)


def engine1_total_loss_v7(  # noqa: PLR0913 Loss API requires explicit v7 terms.
    student_tokens: torch.Tensor,
    teacher_tokens: torch.Tensor,
    *,
    cfg: BackboneConfig,
    spatial_mask: torch.Tensor,
    band_query_mask: torch.Tensor,
    u_phys_pred: torch.Tensor,
    target_flux_wht: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    pad_valid: torch.Tensor,
    s_pred: torch.Tensor,
    wht_ph_weight: float = 0.10,
    vjepa_dense_weight: float = 0.0,
    dense_active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the v7 Engine 1 loss with pooled SIGReg, band JEPA, and dense arm."""
    n_sp, n_b = cfg.n_spatial_tokens, cfg.num_band_tokens
    jepa_sp = _unit_masked_l2(
        s_pred[:, :n_sp], teacher_tokens[:, :n_sp], spatial_mask & pad_valid[:, :n_sp]
    )
    jepa_band = _unit_masked_l2(
        s_pred[:, n_sp : n_sp + n_b],
        teacher_tokens[:, n_sp : n_sp + n_b],
        band_query_mask,
    )
    sigreg, var_floor = _pooled_sigreg_and_varfloor(
        student_tokens[:, :n_sp], pad_valid[:, :n_sp] & (~spatial_mask)
    )
    wht_ph = pseudo_huber_wht_loss(
        u_phys_pred,
        target_flux_wht[0],
        target_flux_wht[1],
        pix_mask=target_flux_wht[2],
    )
    dense = (
        _vjepa_dense_visible_loss(
            s_pred,
            teacher_tokens,
            cfg=cfg,
            spatial_mask=spatial_mask,
            active_vis=dense_active_mask,
        )
        if vjepa_dense_weight > 0.0 and dense_active_mask is not None
        else torch.zeros((), device=jepa_sp.device, dtype=torch.float32)
    )
    total = (
        jepa_sp
        + 0.50 * jepa_band
        + wht_ph_weight * wht_ph
        + 0.05 * (sigreg + var_floor)
        + vjepa_dense_weight * dense
    )
    return total, {
        "jepa": jepa_sp.detach(),
        "jepa_band": jepa_band.detach(),
        "sigreg": sigreg.detach(),
        "var_floor": var_floor.detach(),
        "wht_ph": wht_ph.detach(),
        "vjepa_dense": dense.detach(),
    }
