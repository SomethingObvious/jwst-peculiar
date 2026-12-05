"""Implement a native arbitrary-N-band FITS Masked Autoencoder with WHT-aware loss."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812 standard PyTorch functional alias
from typing_extensions import override

_DEFAULT_SCALE = 5.0
_DEFAULT_WAVE_DIM = 32
_MIN_WAVELENGTH_UM = 1e-3
_DECODER_DEPTH = 2
_NDIM_4D = 4
_HALF_PROB = 0.5
_RIEMANN_C0 = 1.03619
_ALPHA_SYS = 0.02
_PSEUDO_HUBER_DELTA = 5.0
_CANONICAL_F0 = 10.0


def snr_asinh(
    flux: npt.NDArray[np.floating[Any]],
    err: npt.NDArray[np.floating[Any]],
    *,
    scale: float = _DEFAULT_SCALE,
) -> npt.NDArray[np.float32]:
    """Compute SNR-normalised arcsinh(flux / (scale * err)) with zero-masking."""
    if scale <= 0.0:
        msg = f"scale must be positive, got {scale}."
        raise ValueError(msg)
    flux_f = np.asarray(flux, dtype=np.float64)
    err_f = np.asarray(err, dtype=np.float64)
    if flux_f.shape != err_f.shape:
        msg = f"flux shape {flux_f.shape} does not match err shape {err_f.shape}."
        raise ValueError(msg)
    valid = np.isfinite(flux_f) & np.isfinite(err_f) & (err_f > 0.0)
    out = np.zeros(flux_f.shape, dtype=np.float32)
    out[valid] = np.arcsinh(flux_f[valid] / (scale * err_f[valid])).astype(np.float32)
    return out


def _wavelength_features(wavelengths: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        torch.linspace(
            0.0,
            math.log(100.0),
            half,
            device=wavelengths.device,
            dtype=wavelengths.dtype,
        )
    )
    angles = torch.log(wavelengths.clamp(min=_MIN_WAVELENGTH_UM))[:, None] * freqs[None]
    feats = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if feats.shape[-1] < dim:
        pad = torch.zeros(
            (feats.shape[0], dim - feats.shape[-1]),
            device=feats.device,
            dtype=feats.dtype,
        )
        return torch.cat([feats, pad], dim=-1)
    return feats


def _sin_1d(pos: torch.Tensor, dim: int) -> torch.Tensor:
    half = max(dim // 2, 1)
    omega = torch.exp(
        torch.arange(half, device=pos.device, dtype=pos.dtype)
        * (-math.log(10000.0) / max(half, 1))
    )
    angles = pos[:, None] * omega[None, :]
    out = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    return out[:, :dim]


def _pos_embed_2d(
    grid: tuple[int, int],
    dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    grid_h, grid_w = grid
    half = dim // 2
    ys = torch.arange(grid_h, device=device, dtype=dtype)
    xs = torch.arange(grid_w, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    emb_y = _sin_1d(yy.reshape(-1), half)
    emb_x = _sin_1d(xx.reshape(-1), dim - half)
    return torch.cat([emb_y, emb_x], dim=-1).unsqueeze(0)


class WavelengthPatchEmbed(nn.Module):
    """Provide a dynamic wavelength-conditioned patch stem for arbitrary filter sets."""

    def __init__(
        self,
        *,
        embed_dim: int = 384,
        patch_size: int = 8,
        wave_dim: int = _DEFAULT_WAVE_DIM,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.wave_dim = wave_dim
        hidden = max(wave_dim * 2, 64)
        self.weight_mlp = nn.Sequential(
            nn.Linear(wave_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim * patch_size * patch_size),
        )
        self.bias = nn.Parameter(torch.zeros(embed_dim))
        self.norm = nn.LayerNorm(embed_dim)

    @override
    def forward(self, x: torch.Tensor, wavelengths: torch.Tensor) -> torch.Tensor:
        """Embed (B, C, H, W) bands conditioned on pivot wavelengths in microns."""
        if x.ndim != _NDIM_4D:
            msg = f"Expected (B, C, H, W) tensor, got shape {tuple(x.shape)}."
            raise ValueError(msg)
        _, n_ch, height, width = x.shape
        if wavelengths.shape != (n_ch,):
            msg = (
                f"Expected wavelengths shape ({n_ch},), got {tuple(wavelengths.shape)}."
            )
            raise ValueError(msg)
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            msg = (
                f"Spatial size {(height, width)} must be divisible by "
                f"patch_size {self.patch_size}."
            )
            raise ValueError(msg)
        waves = wavelengths.to(device=x.device, dtype=x.dtype)
        feats = _wavelength_features(waves, self.wave_dim)
        raw_w = self.weight_mlp(feats).view(
            n_ch, self.embed_dim, self.patch_size, self.patch_size
        )
        # Scale by 1/sqrt(C) so token variance stays steady across band counts.
        conv_w = raw_w.permute(1, 0, 2, 3) / math.sqrt(max(n_ch, 1))
        proj = F.conv2d(x, conv_w, bias=self.bias, stride=self.patch_size)
        tokens = proj.flatten(2).transpose(1, 2)
        return cast("torch.Tensor", self.norm(tokens))


class _WavelengthPatchHead(nn.Module):
    """Project patch tokens back to (B, C, H, W) images with a per-band decoder head."""

    def __init__(
        self,
        *,
        in_dim: int,
        patch_size: int,
        wave_dim: int = _DEFAULT_WAVE_DIM,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.patch_size = patch_size
        self.wave_dim = wave_dim
        out_pix = patch_size * patch_size
        hidden = max(wave_dim * 2, 64)
        self.weight_mlp = nn.Sequential(
            nn.Linear(wave_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_pix * in_dim),
        )
        self.bias_mlp = nn.Sequential(
            nn.Linear(wave_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_pix),
        )

    @override
    def forward(
        self,
        tokens: torch.Tensor,
        wavelengths: torch.Tensor,
        grid: tuple[int, int],
    ) -> torch.Tensor:
        """Project (B, N, D) decoder tokens to (B, C, H, W) images."""
        n_ch = wavelengths.shape[0]
        p = self.patch_size
        waves = wavelengths.to(device=tokens.device, dtype=tokens.dtype)
        feats = _wavelength_features(waves, self.wave_dim)
        weight = self.weight_mlp(feats).view(n_ch, p * p, self.in_dim)
        bias = self.bias_mlp(feats).view(n_ch, p * p)
        patches = torch.einsum("bnd,cpd->bncp", tokens, weight) + bias[None, None]
        grid_h, grid_w = grid
        batch = tokens.shape[0]
        out = (
            patches
            .view(batch, grid_h, grid_w, n_ch, p, p)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(batch, n_ch, grid_h * p, grid_w * p)
        )
        return cast("torch.Tensor", out)


def riemann_asinh_weight(
    y_detached: torch.Tensor,
    *,
    scale: float = _DEFAULT_SCALE,
    alpha_sys: float = _ALPHA_SYS,
) -> torch.Tensor:
    """Return bounded overflow-proof Riemannian weight on asinh(SNR/scale) residuals."""
    tanh_sq = torch.tanh(y_detached.float()) ** 2
    sech_sq = 1.0 - tanh_sq
    num = (1.0 + (_RIEMANN_C0 - 1.0) * sech_sq) * (scale**2)
    den = sech_sq + (alpha_sys**2) * (scale**2) * tanh_sq
    return num / den.clamp(min=1e-12)


def _pseudo_huber(sq_err: torch.Tensor) -> torch.Tensor:
    sq_f = sq_err.float()
    d2 = _PSEUDO_HUBER_DELTA**2
    return sq_f / (torch.sqrt(1.0 + sq_f / d2) + 1.0)


def _valid_pixel_weights(
    flux_f: torch.Tensor,
    wht_f: torch.Tensor,
    *,
    pm_f: torch.Tensor,
    density_w: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = (
        torch.isfinite(wht_f)
        & (wht_f > 0.0)
        & torch.isfinite(flux_f)
        & torch.isfinite(pm_f)
        & (pm_f > 0.0)
    )
    if density_w is not None:
        dw_f = density_w.float()
        valid = valid & torch.isfinite(dw_f)
        return valid, torch.where(valid, pm_f, 0.0) * torch.where(valid, dw_f, 0.0)
    return valid, torch.where(valid, pm_f, 0.0)


def pseudo_huber_wht_loss(
    u_phys_pred: torch.Tensor,
    flux_ref: torch.Tensor,
    wht_cal: torch.Tensor,
    *,
    pix_mask: torch.Tensor,
    density_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute depth-invariant overflow-proof pseudo-Huber WHT-NLL in physical flux."""
    flux_ref, wht_cal = flux_ref.float(), wht_cal.float()
    valid, w_pix = _valid_pixel_weights(
        flux_ref, wht_cal, pm_f=pix_mask.float(), density_w=density_w
    )
    f_pred = _CANONICAL_F0 * torch.sinh(u_phys_pred.float().clamp(-12.0, 12.0))
    inv_sig = torch.rsqrt(
        (
            (1.0 / torch.where(valid, wht_cal, 1.0).clamp(min=1e-30))
            + (_ALPHA_SYS * f_pred.detach()) ** 2
        ).clamp(min=1e-30)
    )
    y_pred = torch.asinh(f_pred * inv_sig / _DEFAULT_SCALE)
    y_diff = y_pred - torch.asinh(
        torch.where(valid, flux_ref, 0.0) * inv_sig / _DEFAULT_SCALE
    )
    ph = _pseudo_huber(
        riemann_asinh_weight(y_pred.detach(), alpha_sys=0.0) * (y_diff**2)
    )
    return (w_pix * torch.where(valid, ph, 0.0)).sum() / w_pix.sum().clamp(min=1.0)


def masked_wht_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    wht: torch.Tensor,
    *,
    patch_mask: torch.Tensor,
    patch_size: int,
) -> torch.Tensor:
    """Compute depth-invariant Riemannian pseudo-Huber loss on masked WHT>0 pixels."""
    pred, target, wht = pred.float(), target.float(), wht.float()
    pix_mask = (
        patch_mask
        .view(
            pred.shape[0],
            1,
            pred.shape[2] // patch_size,
            pred.shape[3] // patch_size,
        )
        .repeat_interleave(patch_size, dim=2)
        .repeat_interleave(patch_size, dim=3)
        .to(dtype=torch.float32)
    )
    valid = (
        torch.isfinite(wht)
        & (wht > 0.0)
        & torch.isfinite(target)
        & torch.isfinite(pix_mask)
    )
    eff_mask = torch.where(valid, pix_mask, 0.0)
    diff = torch.where(valid, pred - target, 0.0)
    ph = _pseudo_huber(riemann_asinh_weight(pred.detach()) * (diff**2))
    return (eff_mask * ph).sum() / eff_mask.sum().clamp(min=1.0)


def _sample_channel_indices(
    wavelengths: torch.Tensor, *, training: bool
) -> torch.Tensor:
    n_ch = wavelengths.shape[0]
    all_idx = torch.arange(n_ch, device=wavelengths.device)
    if not training or n_ch <= 1 or float(torch.rand(()).item()) < _HALF_PROB:
        return all_idx
    # Split bands into short-wave, long-wave, or a random subset using the CPU RNG.
    mode = int(torch.randint(0, 3, ()).item())
    if mode == 0:
        pick = torch.argsort(wavelengths)[: (n_ch + 1) // 2]
    elif mode == 1:
        pick = torch.argsort(wavelengths)[n_ch // 2 :]
    else:
        lo = max(1, n_ch // 2)
        count = int(torch.randint(lo, n_ch + 1, ()).item())
        pick = torch.randperm(n_ch, device=wavelengths.device)[:count]
    return pick


class NativeFitsMAE(nn.Module):
    """Implement a wavelength-conditioned MAE for arbitrary-N-band FITS cutouts."""

    def __init__(
        self,
        *,
        embed_dim: int = 384,
        depth: int = 8,
        heads: int = 6,
        patch_size: int = 8,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.scale = _DEFAULT_SCALE
        self.patch_embed = WavelengthPatchEmbed(
            embed_dim=embed_dim, patch_size=patch_size
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=depth, enable_nested_tensor=False
        )
        self.enc_norm = nn.LayerNorm(embed_dim)

        dec_dim = max(embed_dim // 2, heads * 4)
        dec_heads = max(1, min(heads, dec_dim // 4))
        while dec_dim % dec_heads != 0:
            dec_heads -= 1
        self.dec_proj = nn.Linear(embed_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        dec_layer = nn.TransformerEncoderLayer(
            d_model=dec_dim,
            nhead=dec_heads,
            dim_feedforward=dec_dim * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(
            dec_layer, num_layers=_DECODER_DEPTH, enable_nested_tensor=False
        )
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.head = _WavelengthPatchHead(in_dim=dec_dim, patch_size=patch_size)

    def _prepare_input(self, flux: torch.Tensor, wht: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(flux) & torch.isfinite(wht) & (wht > 0.0)
        safe_flux = torch.where(valid, flux, 0.0)
        safe_wht = torch.where(valid, wht, 0.0)
        return torch.asinh(safe_flux * torch.sqrt(safe_wht) / self.scale)

    def encode(
        self,
        flux: torch.Tensor,
        wht: torch.Tensor,
        wavelengths: torch.Tensor,
    ) -> torch.Tensor:
        """Encode full (B, C, H, W) cutouts into (B, N_patches, embed_dim) tokens."""
        x = self._prepare_input(flux, wht)
        grid = (x.shape[2] // self.patch_size, x.shape[3] // self.patch_size)
        tokens = self.patch_embed(x, wavelengths)
        pos = _pos_embed_2d(grid, self.embed_dim, device=x.device, dtype=x.dtype)
        return cast("torch.Tensor", self.enc_norm(self.encoder(tokens + pos)))

    def _random_mask(
        self,
        shape: tuple[int, int],
        mask_ratio: float,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, n_patches = shape
        num_mask = max(1, min(n_patches - 1, round(n_patches * mask_ratio)))
        order = torch.argsort(torch.rand(batch, n_patches, device=device), dim=1)
        restore = torch.argsort(order, dim=1)
        keep_idx = order[:, : n_patches - num_mask]
        mask = torch.ones((batch, n_patches), dtype=torch.bool, device=device)
        mask.scatter_(1, keep_idx, value=False)
        return keep_idx, restore, mask

    def _decode(
        self,
        encoded: torch.Tensor,
        restore: torch.Tensor,
        *,
        wavelengths: torch.Tensor,
        grid: tuple[int, int],
    ) -> torch.Tensor:
        dec_vis = self.dec_proj(encoded)
        batch, n_vis, dec_dim = dec_vis.shape
        n_mask = grid[0] * grid[1] - n_vis
        full = torch.cat([dec_vis, self.mask_token.expand(batch, n_mask, -1)], dim=1)
        unshuffled = torch.gather(
            full, 1, restore.unsqueeze(-1).expand(-1, -1, dec_dim)
        )
        pos = _pos_embed_2d(grid, dec_dim, device=dec_vis.device, dtype=dec_vis.dtype)
        decoded = self.dec_norm(self.decoder(unshuffled + pos))
        return cast("torch.Tensor", self.head(decoded, wavelengths, grid))

    @override
    def forward(
        self,
        flux: torch.Tensor,
        wht: torch.Tensor,
        wavelengths: torch.Tensor,
        mask_ratio: float = 0.75,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run masked autoencoding and return (wht_loss, reconstructed_bands)."""
        target = self._prepare_input(flux, wht)
        grid = (target.shape[2] // self.patch_size, target.shape[3] // self.patch_size)
        active = _sample_channel_indices(wavelengths, training=self.training)
        tokens = self.patch_embed(target[:, active], wavelengths[active])
        enc_pos = _pos_embed_2d(
            grid, self.embed_dim, device=target.device, dtype=target.dtype
        )
        keep_idx, restore, patch_mask = self._random_mask(
            (target.shape[0], grid[0] * grid[1]), mask_ratio, device=target.device
        )
        visible = torch.gather(
            tokens + enc_pos,
            1,
            keep_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim),
        )
        encoded = self.enc_norm(self.encoder(visible))
        pred = self._decode(encoded, restore, wavelengths=wavelengths, grid=grid)
        loss = masked_wht_loss(
            pred,
            target,
            torch.where(torch.isfinite(flux), wht, 0.0),
            patch_mask=patch_mask,
            patch_size=self.patch_size,
        )
        return loss, pred
