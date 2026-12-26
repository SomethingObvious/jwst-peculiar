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
EMA_DEFAULT_DECAY = 0.9998
D4_FLIP_START = 4
MIN_SIGREG_BATCH = 2
LAYERSCALE_INIT = 1e-4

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
    patch_size: int = 8
    readout_layers: tuple[int, ...] = (12, 18, 24)
    grad_checkpointing: bool = False
    num_band_tokens: int = NUM_BAND_TOKENS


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


def unified_physical_rope_coords(
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    *,
    num_band_tokens: int = NUM_BAND_TOKENS,
) -> torch.Tensor:
    """Return unified FP32 2D RoPE coordinates at 0.24-arcsec pitch."""
    _ = dtype
    base = torch.linspace(-3.5, 3.5, 8, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(base, base, indexing="ij")
    core = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    wide = core * WIDE_PITCH_SCALE
    zeros = torch.zeros(
        (num_band_tokens + NUM_CONTROL_TOKENS, 2),
        device=device,
        dtype=torch.float32,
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


class PackedFilmDofaStem(nn.Module):
    """Run a dynamic ragged-packed FiLM+Linear dual-scale DOFA tokeniser."""

    def __init__(
        self,
        embed_dim: int,
        *,
        num_band_tokens: int = NUM_BAND_TOKENS,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_band_tokens = num_band_tokens
        self.conv = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=2, stride=2, padding=0),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=2, stride=2, padding=0),
            nn.GELU(),
            nn.Conv2d(128, STEM_DIM, kernel_size=2, stride=2, padding=0),
        )
        self.film = nn.Sequential(
            nn.Linear(OPT_META_DIM, 128),
            nn.GELU(),
            nn.Linear(128, 2 * STEM_DIM),
        )
        self.out_proj = nn.Linear(STEM_DIM, embed_dim)
        self.control_tokens = nn.Parameter(
            torch.randn(1, NUM_CONTROL_TOKENS, embed_dim) * 0.02
        )
        self.stream_emb = nn.Parameter(torch.randn(3, 1, embed_dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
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
        nb = self.num_band_tokens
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
        nb = self.num_band_tokens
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
                        (bsz, NUM_CONTROL_TOKENS),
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
        stream_flat = self.stream_emb.repeat_interleave(
            NUM_SPATIAL_STREAM, dim=1
        ).reshape(1, 3 * NUM_SPATIAL_STREAM, self.embed_dim)
        masked_tok = (self.mask_token + stream_flat).to(dtype=s_proj.dtype)
        return torch.where(spatial_mask.unsqueeze(-1), masked_tok, s_proj)

    @override
    def forward(
        self,
        packed: PackedBandInputs,
        *,
        spatial_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x4 = derive_four_channel_inputs(packed.flux_ref, packed.wht_cal)
        h = self.conv(x4).flatten(2).transpose(1, 2)
        gamma, beta = self.film(packed.m_opt).chunk(2, dim=-1)
        feat = (1.0 + gamma[:, None, :]) * h + beta[:, None, :]
        spatial, band_tok, pad_valid = self._scatter_streams(feat, packed, spatial_mask)
        s_proj = (self.out_proj(spatial) + self.stream_emb[None, :, :, :]).reshape(
            packed.batch_size, 3 * NUM_SPATIAL_STREAM, self.embed_dim
        )
        s_proj = self._mask_spatial_tokens(s_proj, spatial_mask)
        ctrl = self.control_tokens.expand(packed.batch_size, -1, -1)
        return torch.cat([s_proj, self.out_proj(band_tok), ctrl], dim=1), pad_valid


class JEPAPredictor(nn.Module):
    """Predict masked JEPA targets with a lightweight asymmetric transformer."""

    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.num_band_tokens = cfg.num_band_tokens
        pred_dim = cfg.dec_dim
        pred_heads = cfg.dec_heads
        pred_depth = max(1, cfg.dec_depth // 2)
        self.head_dim = pred_dim // pred_heads
        self.in_proj = nn.Linear(cfg.embed_dim, pred_dim)
        self.pred_mask_token = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)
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

    @override
    def forward(
        self,
        tokens: torch.Tensor,
        spatial_mask: torch.Tensor,
        pad_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict target latent representations at masked spatial positions."""
        h = self.in_proj(tokens)
        n_sp = 3 * NUM_SPATIAL_STREAM
        q_tok = self.pred_mask_token.to(dtype=h.dtype)
        h_sp = torch.where(spatial_mask.unsqueeze(-1), h[:, :n_sp] + q_tok, h[:, :n_sp])
        h = torch.cat([h_sp, h[:, n_sp:]], dim=1)
        coords = unified_physical_rope_coords(
            tokens.device,
            torch.float32,
            num_band_tokens=self.num_band_tokens,
        )
        rope = _precompute_axial_rope(coords, self.head_dim)
        attn_mask = None if pad_valid is None else pad_valid[:, None, None, :]
        for blk in self.blocks:
            h = blk(h, rope, attn_mask=attn_mask)
        out = cast("torch.Tensor", self.out_proj(self.norm(h)))
        if pad_valid is not None:
            out = out * pad_valid.to(dtype=out.dtype).unsqueeze(-1)
        return out


class PixelReconstructionDecoder(nn.Module):
    """Decode depth-invariant surface brightness during Engine 1 pretraining."""

    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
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
        self.band_head = nn.Sequential(
            nn.Linear(cfg.dec_dim + OPT_META_DIM, cfg.dec_dim),
            nn.GELU(),
            nn.Linear(cfg.dec_dim, cfg.patch_size * cfg.patch_size),
        )
        self.patch_size = cfg.patch_size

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

    def decode_band(
        self,
        decoded_tokens: torch.Tensor,
        m_opt_band: torch.Tensor,
        *,
        stream_id: int = 0,
        target_batch_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project decoded stream tokens for one or more target bands (N, 64, 64)."""
        start = stream_id * NUM_SPATIAL_STREAM
        stream_toks = decoded_tokens[:, start : start + NUM_SPATIAL_STREAM]
        if target_batch_idx is not None:
            stream_toks = stream_toks[target_batch_idx]
        meta = m_opt_band[:, None, :].expand(-1, NUM_SPATIAL_STREAM, -1)
        x = torch.cat([stream_toks, meta], dim=-1)
        lin0 = cast("nn.Linear", self.band_head[0])
        act = self.band_head[1]
        lin1 = cast("nn.Linear", self.band_head[2])
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = act(F.linear(x.float(), lin0.weight.float(), lin0.bias.float()))
            patches = F.linear(h, lin1.weight.float(), lin1.bias.float())
        p = self.patch_size
        grid = patches.view(-1, 8, 8, p, p).permute(0, 1, 3, 2, 4)
        return grid.reshape(-1, 8 * p, 8 * p)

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


class JWSTFoundationBackbone(nn.Module):
    """Implement the Engine 1 multi-scale native JWST ViT.

    This backbone covers the `ViT-L+` (488M) and `JWST-ViT-1B` (1.02B) sizes.
    """

    def __init__(self, cfg: BackboneConfig | None = None) -> None:
        super().__init__()
        self.cfg = BackboneConfig() if cfg is None else cfg
        self.grad_checkpointing = self.cfg.grad_checkpointing
        self.head_dim = self.cfg.embed_dim // self.cfg.num_heads
        self.stem = PackedFilmDofaStem(
            self.cfg.embed_dim,
            num_band_tokens=self.cfg.num_band_tokens,
        )
        self.blocks = nn.ModuleList([
            SwiGLUBlock(self.cfg) for _ in range(self.cfg.depth)
        ])
        self.norm = nn.RMSNorm(self.cfg.embed_dim, eps=1e-6)
        self.jepa_predictor = JEPAPredictor(self.cfg)
        self.decoder = PixelReconstructionDecoder(self.cfg)
        # MJy/sr checkpoints lack this key, so every loader rejects them. It must be a
        # parameter because the EMA copies no buffers.
        self.flux_unit_njy = nn.Parameter(torch.ones(()), requires_grad=False)

    def compile_blocks(self) -> None:
        """Compile fixed-shape Transformer blocks in place and preserve state_dict."""
        for blk in self.blocks:
            blk.compile(mode="default")

    def predict_jepa(
        self,
        tokens: torch.Tensor,
        spatial_mask: torch.Tensor,
        pad_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the lightweight JEPA predictor over encoded tokens."""
        return cast(
            "torch.Tensor", self.jepa_predictor(tokens, spatial_mask, pad_valid)
        )

    def forward_tokens(
        self,
        packed: PackedBandInputs,
        *,
        spatial_mask: torch.Tensor | None = None,
        return_readouts: bool = True,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor], torch.Tensor]:
        """Encode packed inputs and return (final_tokens, readout_layers, pad_valid)."""
        tokens, pad_valid = self.stem(packed, spatial_mask=spatial_mask)
        coords = unified_physical_rope_coords(
            tokens.device,
            torch.float32,
            num_band_tokens=self.cfg.num_band_tokens,
        )
        rope = _precompute_axial_rope(coords, self.head_dim)
        key_valid = pad_valid.clone()
        if spatial_mask is not None:
            key_valid[:, : 3 * NUM_SPATIAL_STREAM] &= ~spatial_mask
        attn_mask = key_valid[:, None, None, :]
        readouts: dict[int, torch.Tensor] = {}
        wanted = set(self.cfg.readout_layers) if return_readouts else set()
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
        cls_idx = 3 * NUM_SPATIAL_STREAM + self.cfg.num_band_tokens
        return tokens[:, cls_idx], tokens


# Shared hint when a legacy MJy/sr checkpoint fails the flux_unit_njy check.
LEGACY_MJY_HINT = " (legacy MJy/sr checkpoint; use tag legacy-mjysr-fcb7962)"
UNUSED_BACKBONE_PREFIXES = ("decoder.", "jepa_predictor.")


def read_safetensors_metadata(path: Path) -> dict[str, str]:
    """Read `__metadata__` from a `.safetensors` header without loading tensors."""
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        meta = fh.metadata()
    return dict(meta) if meta else {}


def _extract_backbone_state(path: Path, *, preset: str) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        ckpt_preset = read_safetensors_metadata(path).get("preset")
        if ckpt_preset and ckpt_preset != preset:
            msg = f"{path} was exported for preset {ckpt_preset!r}, not {preset!r}."
            raise ValueError(msg)
        if not ckpt_preset:
            sys.stderr.write(
                f"[backbone] {path} has no preset metadata; skipping preset check.\n"
            )
        return load_file(str(path), device="cpu")
    st = cast("dict[str, Any]", torch.load(path, map_location="cpu", weights_only=True))
    ckpt_preset = st.get("preset")
    if isinstance(ckpt_preset, str) and ckpt_preset and ckpt_preset != preset:
        msg = f"{path} was trained for preset {ckpt_preset!r}, not {preset!r}."
        raise ValueError(msg)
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
    s_sp = F.normalize(
        (student_tokens if s_pred is None else s_pred)[:, :n_sp].float(), dim=-1
    )
    t_sp = F.normalize(teacher_tokens[:, :n_sp].detach().float(), dim=-1)
    sp_valid = (
        torch.ones_like(spatial_mask) if pad_valid is None else pad_valid[:, :n_sp]
    )
    m_f = (spatial_mask & sp_valid).float()
    jepa = ((s_sp - t_sp).pow(2).sum(dim=-1) * m_f).sum() / m_f.sum().clamp(min=1.0)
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
