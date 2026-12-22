"""Compute depth-invariant Riemannian pseudo-Huber WHT-aware FITS flux loss."""

from __future__ import annotations

import torch

_DEFAULT_SCALE = 5.0
_RIEMANN_C0 = 1.03619
_ALPHA_SYS = 0.02
_PSEUDO_HUBER_DELTA = 5.0
_CANONICAL_F0 = 10.0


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
