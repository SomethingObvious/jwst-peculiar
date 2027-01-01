"""Engine 2 handles OmniSpectra alignment, frozen readout, and SED Bayes factors."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy.special import logsumexp
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812 F is the PyTorch functional alias.
from typing_extensions import override

from jwst_peculiar.tierb.backbone import apply_axial_rope

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]

OIII_5007_REST_UM = 0.5007
HALPHA_REST_UM = 0.6563
# Line flux ratios of 0.3 and 1.0, times (0.6563 / 0.5007)^2 to convert to f_nu.
HALPHA_OIII_FNU_RATIOS = (0.52, 1.72)
MEDIUM_BAND_MAX_FRAC = 0.14
NIRSPEC_RED_EDGE_UM = 5.25
# This value sets the ~9.485 / 9.59 guard.
OIII_MAX_REDSHIFT = NIRSPEC_RED_EDGE_UM / OIII_5007_REST_UM - 1.0
HEII_1640_REST_UM = 0.1640
HEII_Z_MIN = 5.0
HEII_Z_MAX = 15.0
LYA_1216_REST_UM = 0.1216
BALMER_BREAK_REST_UM = 0.3646
# (center_um, sigma_um) for H2O/CH4 troughs. Placing 1.82 um keeps F162M at the H peak.
BD_TROUGHS = (
    (1.40, 0.11),
    (1.82, 0.11),
    (2.30, 0.15),
    (2.70, 0.15),
    (3.30, 0.15),
)
# Non-equilibrium 4.63 um CO absorption (F460M) is deep in mixed dwarfs, weak in eq. Y.
BD_CO_CENTER_UM = 4.63
BD_CO_SIGMA_UM = 0.14
BD_CO_DEPTHS = (0.0, 0.65)
BD_TEFF_GRID_K = (300.0, 380.0, 500.0, 750.0, 1000.0, 1300.0)
# J-band light escapes from layers near 1.6 Teff, so a Teff blackbody alone is too red.
BD_J_HEATING = (1.0, 1.6)
WD_TEFF_GRID_K = (3000.0, 4000.0, 5000.0, 7000.0, 10000.0, 15000.0)
WD_CIA_TEFF_MAX = 5000.0
WD_OPTICAL_MAX_UM = 0.85
WD_IR_MIN_UM = 1.5
STELLAR_LOCUS_TEFF_K = (2800.0, 3400.0, 4200.0, 5200.0, 6200.0)
LRD_Z_GRID = tuple(round(4.0 + 0.25 * i, 2) for i in range(35))
SIGLIP_INIT_LOG_TEMP = math.log(10.0)
SIGLIP_INIT_BIAS = -5.0
MIN_CHI2_DENOM = 1e-24
MIN_VEC_NORM = 1e-12
MIN_SED_BANDS = 3
LINE_CONT_SNR_MIN = 3.0
LINE_MIN_DET_BANDS = 2
MAX_READOUT_HEADS = 16
MAX_READOUT_HEAD_DIM = 96
MIN_READOUT_HEAD_DIM = 16
SED_CHUNK_SIZE = 512
SED_CLASS_KEYS = (
    "lrd",
    "brown_dwarf",
    "lrd_vs_bd",
    "dropout_z10",
    "balmer_break",
    "oiii",
    "pop3_heii",
    "white_dwarf",
)

SpecRopeTable = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class SpectralConfig:
    """Configure the OmniSpectra continuous log-lambda encoder architecture."""

    depth: int = 6
    embed_dim: int = 384
    num_heads: int = 6
    mlp_dim: int = 1024
    out_dim: int = 512


SPECTRAL_PRESETS: dict[str, SpectralConfig] = {
    "tiny": SpectralConfig(depth=2, embed_dim=64, num_heads=4, mlp_dim=192, out_dim=64),
    "omni_12m": SpectralConfig(
        depth=6, embed_dim=384, num_heads=6, mlp_dim=1024, out_dim=512
    ),
}


@dataclass(frozen=True)
class _SedChunkContext:
    safe_f: Floats
    ivar: Floats
    y2: Floats
    log_n: Floats


def _precompute_log_lambda_rope(log_lam: torch.Tensor, head_dim: int) -> SpecRopeTable:
    """Precompute ascending FP32 log-spaced rotary tables spanning R~2700."""
    half = head_dim // 2
    freqs = torch.exp(
        torch.linspace(
            math.log(1.0),
            math.log(3000.0),
            half,
            device=log_lam.device,
            dtype=torch.float32,
        )
    )
    ang = log_lam.float()[:, :, None] * freqs[None, None, :]
    return torch.cos(ang)[:, None, :, :], torch.sin(ang)[:, None, :, :]


class _SpecBlock(nn.Module):
    def __init__(self, cfg: SpectralConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.embed_dim // cfg.num_heads
        self.n1 = nn.LayerNorm(cfg.embed_dim)
        self.qkv = nn.Linear(cfg.embed_dim, 3 * cfg.embed_dim, bias=False)
        self.proj = nn.Linear(cfg.embed_dim, cfg.embed_dim, bias=False)
        self.n2 = nn.LayerNorm(cfg.embed_dim)
        self.w12 = nn.Linear(cfg.embed_dim, 2 * cfg.mlp_dim, bias=False)
        self.w3 = nn.Linear(cfg.mlp_dim, cfg.embed_dim, bias=False)

    @override
    def forward(
        self,
        x: torch.Tensor,
        rope: SpecRopeTable,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq, dim = x.shape
        qkv = self.qkv(self.n1(x)).view(bsz, seq, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_axial_rope(q.transpose(1, 2), rope)
        k = apply_axial_rope(k.transpose(1, 2), rope)
        attn = F.scaled_dot_product_attention(
            q, k, v.transpose(1, 2), attn_mask=valid_mask[:, None, None, :]
        )
        h = x + self.proj(attn.transpose(1, 2).reshape(bsz, seq, dim))
        g, u = self.w12(self.n2(h)).chunk(2, dim=-1)
        return cast("torch.Tensor", h + self.w3(F.silu(g) * u))


class OmniSpectraEncoder(nn.Module):
    """A wavelength-native 1D NIRSpec encoder uses continuous log-lambda RoPE."""

    def __init__(self, cfg: SpectralConfig | None = None) -> None:
        super().__init__()
        self.cfg = SpectralConfig() if cfg is None else cfg
        self.head_dim = self.cfg.embed_dim // self.cfg.num_heads
        self.in_proj = nn.Sequential(
            nn.Linear(5, self.cfg.embed_dim),
            nn.GELU(),
            nn.Linear(self.cfg.embed_dim, self.cfg.embed_dim),
        )
        self.blocks = nn.ModuleList([
            _SpecBlock(self.cfg) for _ in range(self.cfg.depth)
        ])
        self.norm = nn.LayerNorm(self.cfg.embed_dim)
        self.out_proj = nn.Linear(self.cfg.embed_dim, self.cfg.out_dim)

    def _prepare_tokens(
        self,
        flux: torch.Tensor,
        ivar: torch.Tensor,
        *,
        lam_um: torch.Tensor,
        res_r: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flux_f, ivar_f = flux.float(), ivar.float()
        lam_f, res_f = lam_um.float(), res_r.float()
        valid = (
            torch.isfinite(flux_f)
            & torch.isfinite(ivar_f)
            & (ivar_f > 0.0)
            & torch.isfinite(lam_f)
            & (lam_f > 0.0)
            & torch.isfinite(res_f)
            & (res_f > 0.0)
        )
        sigma = torch.rsqrt(torch.where(valid, ivar_f, 1.0).clamp(min=1e-30))
        med_sig = (
            torch
            .nanmedian(torch.where(valid, sigma, float("nan")), dim=-1, keepdim=True)
            .values.nan_to_num(nan=1.0)
            .clamp(min=1e-12)
        )
        log_lam = torch.where(
            valid, torch.log(torch.where(valid, lam_f, 1.0).clamp(min=0.1)), 0.0
        )
        feats = torch.stack(
            [
                torch.where(
                    valid,
                    torch.asinh(torch.where(valid, flux_f, 0.0) / (3.0 * med_sig)),
                    0.0,
                ),
                torch.where(
                    valid,
                    torch.log((sigma / med_sig).clamp(min=1e-6)).clamp(-6.0, 6.0),
                    0.0,
                ),
                log_lam,
                torch.where(
                    valid,
                    torch.log(torch.where(valid, res_f, 100.0).clamp(min=10.0)),
                    0.0,
                ),
                valid.float(),
            ],
            dim=-1,
        ).to(dtype=cast("nn.Linear", self.in_proj[0]).weight.dtype)
        return cast("torch.Tensor", self.in_proj(feats)), log_lam, valid

    @override
    def forward(
        self,
        flux: torch.Tensor,
        ivar: torch.Tensor,
        *,
        lam_um: torch.Tensor,
        res_r: torch.Tensor,
    ) -> torch.Tensor:
        """Encode variable-grid NIRSpec spectra into unit-normalised embeddings."""
        h, log_lam, valid = self._prepare_tokens(flux, ivar, lam_um=lam_um, res_r=res_r)
        row_has_valid = valid.any(dim=-1, keepdim=True)
        safe_valid = valid.clone()
        safe_valid[:, 0] |= ~row_has_valid.squeeze(-1)
        rope = _precompute_log_lambda_rope(log_lam, self.head_dim)
        for blk in self.blocks:
            h = blk(h, rope, safe_valid)
        h = self.norm(h)
        w = valid.to(dtype=h.dtype).unsqueeze(-1)
        pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        out = F.normalize(self.out_proj(pooled), dim=-1)
        return torch.where(row_has_valid, out, torch.zeros_like(out))


def _choose_readout_heads(in_dim: int) -> int:
    for heads in range(MAX_READOUT_HEADS, 0, -1):
        head_dim = in_dim // heads
        if (
            in_dim % heads == 0
            and MIN_READOUT_HEAD_DIM <= head_dim <= MAX_READOUT_HEAD_DIM
        ):
            return heads
    for heads in range(1, in_dim + 1):
        if in_dim % heads == 0 and in_dim // heads <= MAX_READOUT_HEAD_DIM:
            return heads
    return 1


class FrozenInlineSpectralReadout(nn.Module):
    """Provide an inline multi-layer attentive readout for 100% frozen Engine 1.

    It introduces 0.00% drift.
    """

    def __init__(self, in_dim: int, out_dim: int = 512, num_layers: int = 3) -> None:
        super().__init__()
        self.num_heads = _choose_readout_heads(in_dim)
        self.head_dim = in_dim // self.num_heads
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.query = nn.Parameter(
            torch.randn(1, self.num_heads, 1, self.head_dim) * 0.02
        )
        self.norm = nn.LayerNorm(in_dim)
        self.kv_proj = nn.Linear(in_dim, 2 * in_dim, bias=False)
        self.out_proj = nn.Linear(in_dim, in_dim, bias=False)
        self.head = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
        )

    def _fuse_layers(self, layer_tokens: list[torch.Tensor]) -> torch.Tensor:
        dt = self.layer_weights.dtype
        weights = torch.softmax(self.layer_weights, dim=0)
        fused = sum(
            w * tok.detach().to(dtype=dt)
            for w, tok in zip(weights, layer_tokens, strict=True)
        )
        return cast("torch.Tensor", self.norm(cast("torch.Tensor", fused)))

    @override
    def forward(
        self, layer_tokens: list[torch.Tensor], pad_valid: torch.Tensor
    ) -> torch.Tensor:
        """Pool frozen Engine 1 layer tokens inline into normalised spectral space."""
        h = self._fuse_layers(layer_tokens)
        bsz, seq, dim = h.shape
        k, v = (
            self
            .kv_proj(h)
            .view(bsz, seq, 2, self.num_heads, self.head_dim)
            .unbind(dim=2)
        )
        q = self.query.to(dtype=h.dtype).expand(bsz, -1, -1, -1)
        row_has_valid = pad_valid.any(dim=-1, keepdim=True)
        safe_valid = pad_valid.clone()
        safe_valid[:, 0] |= ~row_has_valid.squeeze(-1)
        attn = F.scaled_dot_product_attention(
            q,
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=safe_valid[:, None, None, :],
        )
        out = F.normalize(
            self.head(self.out_proj(attn.transpose(1, 2).reshape(bsz, dim))), dim=-1
        )
        return torch.where(row_has_valid, out, torch.zeros_like(out))


def readout_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Return a deterministic SHA-256 digest of a spectral readout state dict."""
    digest = hashlib.sha256()
    for name in sorted(state):
        arr = state[name].detach().cpu().float().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(arr.shape).encode("utf-8"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def ipsw_siglip_loss(
    z_img: torch.Tensor,
    z_spec: torch.Tensor,
    *,
    sample_weights: torch.Tensor | None = None,
    log_temp: torch.Tensor | float = SIGLIP_INIT_LOG_TEMP,
    bias: torch.Tensor | float = SIGLIP_INIT_BIAS,
) -> torch.Tensor:
    """Compute inverse-propensity-weighted SigLIP loss for frozen images and spectra."""
    lt = (
        log_temp.to(device=z_img.device, dtype=torch.float32)
        if isinstance(log_temp, torch.Tensor)
        else torch.tensor(log_temp, device=z_img.device, dtype=torch.float32)
    )
    b_val = (
        bias.to(device=z_img.device, dtype=torch.float32)
        if isinstance(bias, torch.Tensor)
        else torch.tensor(bias, device=z_img.device, dtype=torch.float32)
    )
    with torch.amp.autocast(device_type=z_img.device.type, enabled=False):
        scale = torch.exp(lt.clamp(max=math.log(100.0)))
        logits = scale * (z_img.float() @ z_spec.float().T) + b_val
        bsz = z_img.shape[0]
        labels = 2.0 * torch.eye(bsz, device=z_img.device, dtype=torch.float32) - 1.0
        row_loss = (-F.logsigmoid(labels * logits)).sum(dim=1)
        if sample_weights is None:
            return row_loss.mean()
        w = sample_weights.to(device=z_img.device, dtype=torch.float32).clamp(min=0.0)
        return (w * row_loss).sum() / w.sum().clamp(min=1e-6)


def _retrieve_chunk(
    qc: npt.NDArray[np.float32],
    r_unit: npt.NDArray[np.float32],
    *,
    orig_idx: npt.NDArray[np.intp],
    take: int,
) -> tuple[npt.NDArray[np.intp], Floats, Floats]:
    n_ref = len(orig_idx)
    q_norms = np.linalg.norm(qc, axis=1)
    q_ok = (
        np.all(np.isfinite(qc), axis=1)
        & np.isfinite(q_norms)
        & (q_norms > MIN_VEC_NORM)
    )
    q_unit = (
        np.where(q_ok[:, None], qc, np.float32(0.0))
        / np.where(q_ok, q_norms, np.float32(1.0))[:, None]
    )
    sims = q_unit @ r_unit.T
    part = (
        np.argpartition(sims, kth=n_ref - take, axis=1)[:, -take:]
        if take < n_ref
        else np.broadcast_to(np.arange(n_ref, dtype=np.intp), (len(qc), n_ref))
    )
    rows = np.arange(len(qc))[:, None]
    top_s = sims[rows, part]
    order = np.argsort(-top_s, axis=1)
    sim_sorted = top_s[rows, order].astype(np.float64)
    ood = np.where(q_ok, 1.0 - np.mean(sim_sorted, axis=1), np.nan)
    return orig_idx[part[rows, order]].astype(np.intp), sim_sorted, ood


def _prepare_ref_gallery(
    z_ref_spec: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.intp]]:
    r_raw = np.asarray(z_ref_spec, dtype=np.float32)
    if len(r_raw) == 0:
        return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.intp)
    r_norms = np.linalg.norm(r_raw, axis=1)
    r_ok = (
        np.all(np.isfinite(r_raw), axis=1)
        & np.isfinite(r_norms)
        & (r_norms > MIN_VEC_NORM)
    )
    orig_idx = np.flatnonzero(r_ok).astype(np.intp)
    r_unit = (r_raw[r_ok] / r_norms[r_ok, None]).astype(np.float32, copy=False)
    return r_unit, orig_idx


def nonparametric_nirspec_retrieval(
    z_query: npt.NDArray[np.floating[Any]],
    z_ref_spec: npt.NDArray[np.floating[Any]],
    *,
    k: int = 20,
    batch_size: int = 2048,
) -> tuple[npt.NDArray[np.intp], Floats, Floats]:
    """Return (idx, sim, ood_score) for top-K real grade==3 NIRSpec analogues."""
    q_raw = np.asarray(z_query, dtype=np.float32)
    r_unit, orig_idx = _prepare_ref_gallery(z_ref_spec)
    n_q, n_ref = len(q_raw), len(orig_idx)
    if n_ref == 0:
        return (
            np.empty((n_q, 0), dtype=np.intp),
            np.empty((n_q, 0), dtype=np.float64),
            np.full(n_q, np.nan, dtype=np.float64),
        )
    take = min(max(1, k), n_ref)
    out_idx = np.empty((n_q, take), dtype=np.intp)
    out_sim = np.empty((n_q, take), dtype=np.float64)
    out_ood = np.full(n_q, np.nan, dtype=np.float64)
    step = max(1, batch_size)
    for start in range(0, n_q, step):
        stop = min(start + step, n_q)
        out_idx[start:stop], out_sim[start:stop], out_ood[start:stop] = _retrieve_chunk(
            q_raw[start:stop], r_unit, orig_idx=orig_idx, take=take
        )
    return out_idx, out_sim, out_ood


def _planck_fnu(lam_um: Floats, teff_k: float) -> Floats:
    x_bb = np.clip(14388.0 / (lam_um * teff_k), 0.05, 60.0)
    base = 1.0 / (np.power(lam_um, 3.0) * np.expm1(x_bb))
    return np.asarray(
        np.maximum(base / max(float(np.max(base)), 1e-12), 1e-4), dtype=np.float64
    )


def _white_dwarf_template(lam_um: Floats, teff_k: float) -> Floats:
    base = _planck_fnu(lam_um, teff_k)
    if teff_k <= WD_CIA_TEFF_MAX:
        # Cool H-rich white dwarfs show broad H2 CIA absorption longward of 1.8 um.
        cia = 1.0 - 0.70 * np.exp(-0.5 * ((lam_um - 2.6) / 0.9) ** 2)
        base = base * np.where(lam_um > WD_IR_MIN_UM, cia, 1.0)
    return np.asarray(
        np.maximum(base / max(float(np.max(base)), 1e-12), 1e-4), dtype=np.float64
    )


def _white_dwarf_bank(lam: Floats) -> tuple[Floats, Floats]:
    # Only evaluate cool white dwarfs when optical HST bands (< 0.85 um) are present.
    if not bool(np.any(lam < WD_OPTICAL_MAX_UM) and np.any(lam > WD_IR_MIN_UM)):
        empty = np.empty((0, len(lam)), dtype=np.float64)
        return empty, empty
    wd = np.vstack([_white_dwarf_template(lam, t) for t in WD_TEFF_GRID_K])
    stellar = np.vstack([_planck_fnu(lam, t) for t in STELLAR_LOCUS_TEFF_K])
    return wd, stellar


def _brown_dwarf_template(
    lam_um: Floats, teff_k: float, heating: float, *, co_depth: float = 0.0
) -> Floats:
    t_bright = teff_k * np.interp(lam_um, (1.3, 4.0), (heating, 1.0))
    x_bb = np.clip(14388.0 / (lam_um * t_bright), 0.1, 40.0)
    base = 1.0 / (np.power(lam_um, 3.0) * np.expm1(x_bb))
    for c_trough, w_trough in BD_TROUGHS:
        base *= 1.0 - 0.80 * np.exp(-0.5 * ((lam_um - c_trough) / w_trough) ** 2)
    if co_depth > 0.0:
        base *= 1.0 - co_depth * np.exp(
            -0.5 * ((lam_um - BD_CO_CENTER_UM) / BD_CO_SIGMA_UM) ** 2
        )
    scale = max(float(np.max(base)), 1e-12)
    return np.asarray(np.maximum(base / scale, 1e-4), dtype=np.float64)


def _lrd_vshape_template(lam_um: Floats, z: float) -> Floats:
    rest = lam_um / (1.0 + z)
    vshape = np.where(
        rest < BALMER_BREAK_REST_UM,
        (rest / BALMER_BREAK_REST_UM) ** (-0.3),
        (rest / BALMER_BREAK_REST_UM) ** 2.2,
    )
    # Apply the IGM Lyman-alpha break so z >= 7 LRDs are not penalised in F090W.
    return np.where(lam_um < LYA_1216_REST_UM * (1.0 + z), 1e-3, vshape)


def _dropout_template(lam_um: Floats, z: float) -> Floats:
    lam_break = LYA_1216_REST_UM * (1.0 + z)
    return np.where(lam_um < lam_break, 1e-3, (lam_um / lam_break) ** (-0.2))


def _balmer_break_template(lam_um: Floats, z: float) -> Floats:
    lam_bb = BALMER_BREAK_REST_UM * (1.0 + z)
    return np.where(lam_um < lam_bb, 0.12, 1.0 * (lam_um / lam_bb) ** 0.3)


def _line_masks_for_rest(
    lam: Floats,
    dlam: Floats,
    *,
    lam_rest_um: float,
    z_grid: Floats,
) -> list[Floats]:
    z_min, z_max = float(np.min(z_grid)), float(np.max(z_grid))
    z_filters = (lam / lam_rest_um) - 1.0
    z_in = z_filters[(z_filters >= z_min) & (z_filters <= z_max)]
    z_all = np.concatenate([z_grid, z_in])
    masks: list[Floats] = []
    seen: set[bytes] = set()
    for z in z_all:
        obs = lam_rest_um * (1.0 + float(z))
        hit = (np.abs(lam - obs) <= 0.55 * dlam).astype(np.float64)
        key = hit.tobytes()
        if float(np.sum(hit)) >= 1.0 and key not in seen:
            seen.add(key)
            masks.append(hit)
    return masks


def _line_templates_from_masks(masks: list[Floats], dlam: Floats) -> Floats:
    if not masks:
        return np.empty((0, len(dlam)), dtype=np.float64)
    dlam_safe = np.maximum(dlam, 1e-4)
    raw = np.vstack(masks) / dlam_safe[None, :]
    scale = np.maximum(np.max(raw, axis=1, keepdims=True), MIN_CHI2_DENOM)
    return np.asarray(raw / scale, dtype=np.float64)


def _oiii_halpha_comb(lam: Floats, dlam: Floats) -> Floats:
    """Return templates that light [O III] and H-alpha at one shared redshift."""
    zp1 = np.arange(3.0, NIRSPEC_RED_EDGE_UM / HALPHA_REST_UM, 0.02)[:, None]
    oiii, halpha = (
        np.abs(lam - rest * zp1) <= 0.5 * dlam
        for rest in (OIII_5007_REST_UM, HALPHA_REST_UM)
    )
    # Two broad bands can mimic a break, so a medium band must see a line.
    medium = (oiii | halpha) & (dlam < MEDIUM_BAND_MAX_FRAC * lam)
    keep = oiii.any(axis=1) & halpha.any(axis=1) & medium.any(axis=1)
    pairs = np.unique(np.hstack([oiii, halpha])[keep], axis=0).astype(np.float64)
    if pairs.shape[0] == 0:
        return np.empty((0, len(lam)), dtype=np.float64)
    n = len(lam)
    raw = np.vstack([
        (pairs[:, :n] + r * pairs[:, n:]) / dlam for r in HALPHA_OIII_FNU_RATIOS
    ])
    return np.asarray(raw / np.max(raw, axis=1, keepdims=True), dtype=np.float64)


def _break_templates(
    lam: Floats,
    z_grid: tuple[float, ...],
    *,
    rest_um: float,
    fn: Callable[[Floats, float], Floats],
) -> Floats:
    # Keep only redshifts where measured filters straddle the break. Otherwise, a
    # one-sided constant or power law mimics the null continuum.
    rows = [
        fn(lam, z)
        for z in z_grid
        if bool(
            np.any(lam < rest_um * (1.0 + z)) and np.any(lam >= rest_um * (1.0 + z))
        )
    ]
    return np.vstack(rows) if rows else np.empty((0, len(lam)), dtype=np.float64)


def _heii_mask_pairs(lam: Floats, dlam: Floats) -> list[tuple[Floats, Floats]]:
    z_filters = (lam / HEII_1640_REST_UM) - 1.0
    z_all = np.concatenate([
        np.linspace(HEII_Z_MIN, HEII_Z_MAX, 50),
        z_filters[(z_filters >= HEII_Z_MIN) & (z_filters <= HEII_Z_MAX)],
    ])
    dlam_safe = np.maximum(dlam, 1e-4)
    pairs: list[tuple[Floats, Floats]] = []
    seen: set[tuple[bytes, bytes]] = set()
    for zf in z_all.tolist():
        blue = lam < LYA_1216_REST_UM * (1.0 + zf)
        # Require a band blueward of Ly-alpha so low-z H-alpha cannot mimic He II.
        if not bool(np.any(blue)) or not bool(np.any(~blue)):
            continue
        hit = (np.abs(lam - HEII_1640_REST_UM * (1.0 + zf)) <= 0.55 * dlam).astype(
            np.float64
        )
        key = (hit.tobytes(), blue.tobytes())
        if float(np.sum(hit)) >= 1.0 and key not in seen:
            seen.add(key)
            raw_l = hit / dlam_safe
            pairs.append((
                np.where(blue, 1e-3, 1.0),
                raw_l / max(float(np.max(raw_l)), MIN_CHI2_DENOM),
            ))
    return pairs


def _heii_coupled_templates(
    lam: Floats, dlam: Floats, null_cont: Floats
) -> tuple[Floats, Floats, Floats]:
    """Pair He II 1640 line masks with Lyman-alpha-absorbed continua at z >= 5."""
    pairs = _heii_mask_pairs(lam, dlam)
    if not pairs:
        empty = np.empty((0, len(lam)), dtype=np.float64)
        return empty, empty, empty
    cont_rows = np.vstack([null_cont * cm[None, :] for cm, _ in pairs])
    line_rows = np.vstack([
        np.broadcast_to(lt[None, :], (len(null_cont), len(lam))) for _, lt in pairs
    ])
    # Deduplicate the broken continua without a line so line-free dropouts cannot win.
    uniq_masks = list({cm.tobytes(): cm for cm, _ in pairs}.values())
    heii_null = np.vstack([null_cont * cm[None, :] for cm in uniq_masks])
    return (
        np.asarray(cont_rows, dtype=np.float64),
        np.asarray(line_rows, dtype=np.float64),
        np.asarray(heii_null, dtype=np.float64),
    )


def _lya_null_bank(
    lam: Floats, null_cont: Floats, *, z_hi: float, steps: int
) -> Floats:
    lya_masks: dict[bytes, Floats] = {}
    for zf in np.linspace(5.0, z_hi, steps).tolist():
        blue = lam < LYA_1216_REST_UM * (1.0 + zf)
        if bool(np.any(blue)) and bool(np.any(~blue)):
            cm = np.where(blue, 1e-3, 1.0)
            lya_masks.setdefault(cm.tobytes(), cm)
    return (
        np.vstack([null_cont * cm[None, :] for cm in lya_masks.values()])
        if lya_masks
        else np.empty((0, len(lam)), dtype=np.float64)
    )


def _sed_template_bank(lam: Floats, dlam: Floats) -> dict[str, Floats]:
    oiii_masks = _line_masks_for_rest(
        lam,
        dlam,
        lam_rest_um=OIII_5007_REST_UM,
        z_grid=np.linspace(2.0, OIII_MAX_REDSHIFT, 40),
    )
    log_r = np.log(lam / 2.0)
    null_cont = np.vstack(
        [np.power(lam / 2.0, b) for b in (-1.5, -0.5, 0.0, 0.5, 1.2, 2.0)]
        + [
            np.exp(b * log_r + g * log_r**2)
            for b in (-0.5, 0.5, 1.2)
            for g in (-0.8, -0.3, 0.3)
        ]
    )
    heii_cont, heii_line, heii_null = _heii_coupled_templates(lam, dlam, null_cont)
    # Keep Lyman-alpha-absorbed continua (z = 5..10) separate so taking max(smooth,
    # lya) avoids diluting smooth-galaxy priors. Line classes also get z = 5..16 so
    # z > 10 dropouts never mimic [O III].
    null_lya = _lya_null_bank(lam, null_cont, z_hi=10.0, steps=41)
    null_lya_hi = _lya_null_bank(lam, null_cont, z_hi=16.0, steps=61)
    wd_tpls, stellar_null = _white_dwarf_bank(lam)
    return {
        "null": null_cont,
        "null_lya": null_lya,
        "null_lya_hi": null_lya_hi,
        "null_stellar": stellar_null,
        "white_dwarf": wd_tpls,
        "brown_dwarf": np.vstack([
            _brown_dwarf_template(lam, t_eff, heating, co_depth=co_depth)
            for t_eff in BD_TEFF_GRID_K
            for heating in BD_J_HEATING
            for co_depth in BD_CO_DEPTHS
        ]),
        "lrd": _break_templates(
            lam,
            LRD_Z_GRID,
            rest_um=BALMER_BREAK_REST_UM,
            fn=_lrd_vshape_template,
        ),
        "dropout_z10": _break_templates(
            lam,
            (10.5, 11.2, 12.0, 13.0, 14.0, 16.0),
            rest_um=LYA_1216_REST_UM,
            fn=_dropout_template,
        ),
        "balmer_break": _break_templates(
            lam,
            (3.5, 5.0, 6.5, 8.0),
            rest_um=BALMER_BREAK_REST_UM,
            fn=_balmer_break_template,
        ),
        "oiii_lines": np.vstack([
            _line_templates_from_masks(oiii_masks, dlam),
            _oiii_halpha_comb(lam, dlam),
        ]),
        "heii_cont": heii_cont,
        "heii_lines": heii_line,
        "heii_null": heii_null,
    }


def _logsumexp_mean(log_z: Floats) -> Floats:
    if log_z.shape[1] == 0:
        return np.full(log_z.shape[0], -np.inf, dtype=np.float64)
    out = np.asarray(
        logsumexp(log_z, axis=1) - math.log(log_z.shape[1]), dtype=np.float64
    )
    return np.asarray(np.where(np.isfinite(out), out, -np.inf), dtype=np.float64)


def _one_param_log_evidence(ctx: _SedChunkContext, templates: Floats) -> Floats:
    if templates.shape[0] == 0:
        return np.full(len(ctx.y2), -np.inf, dtype=np.float64)
    s_tt = ctx.ivar @ (templates**2).T
    s_ty = (ctx.ivar * ctx.safe_f) @ templates.T
    ok = s_tt > MIN_CHI2_DENOM
    c_hat = np.where(ok, np.maximum(0.0, s_ty / np.where(ok, s_tt, 1.0)), 0.0)
    chi2 = np.where(
        ok,
        np.maximum(0.0, ctx.y2[:, None] - 2.0 * c_hat * s_ty + (c_hat**2) * s_tt),
        np.inf,
    )
    log_z = -0.5 * chi2 - 0.5 * ctx.log_n[:, None]
    return _logsumexp_mean(log_z)


def _kkt_boundary_chi2(
    y2: Floats, diag: tuple[Floats, Floats], rhs: tuple[Floats, Floats]
) -> Floats:
    a_tt, b_ll = diag
    r_t, r_l = rhs
    c_b = np.maximum(0.0, r_t / np.where(a_tt > MIN_CHI2_DENOM, a_tt, 1.0))
    a_b = np.maximum(0.0, r_l / np.where(b_ll > MIN_CHI2_DENOM, b_ll, 1.0))
    return np.asarray(
        np.minimum(
            np.maximum(0.0, y2 - 2.0 * c_b * r_t + (c_b**2) * a_tt),
            np.maximum(0.0, y2 - 2.0 * a_b * r_l + (a_b**2) * b_ll),
        ),
        dtype=np.float64,
    )


def _solve_kkt_two_param(
    y2: Floats,
    gram: tuple[Floats, Floats, Floats],
    rhs: tuple[Floats, Floats],
) -> Floats:
    a_tt, b_ll, c_tl = gram
    r_t, r_l = rhs
    det = a_tt * b_ll - c_tl * c_tl
    valid_2x2 = (
        (a_tt > MIN_CHI2_DENOM) & (b_ll > MIN_CHI2_DENOM) & (det > 1e-12 * a_tt * b_ll)
    )
    safe_det = np.where(valid_2x2, det, 1.0)
    c_unc = (b_ll * r_t - c_tl * r_l) / safe_det
    a_unc = (a_tt * r_l - c_tl * r_t) / safe_det
    q_int = np.maximum(0.0, y2 - c_unc * r_t - a_unc * r_l)
    q_bnd = _kkt_boundary_chi2(y2, (a_tt, b_ll), rhs)
    return np.where(
        valid_2x2, np.where((c_unc >= 0.0) & (a_unc >= 0.0), q_int, q_bnd), np.inf
    )


def _two_param_line_log_evidence(
    ctx: _SedChunkContext,
    cont_tpls: Floats,
    line_tpls: Floats,
) -> Floats:
    n_obj = len(ctx.y2)
    m_c, m_l = cont_tpls.shape[0], line_tpls.shape[0]
    if m_c == 0:
        return np.full(n_obj, -np.inf, dtype=np.float64)
    wf = ctx.ivar * ctx.safe_f
    a_tt = (ctx.ivar @ (cont_tpls**2).T)[:, :, None]
    b_ll = (ctx.ivar @ (line_tpls**2).T)[:, None, :]
    cross = (cont_tpls[:, None, :] * line_tpls[None, :, :]).reshape(m_c * m_l, -1)
    c_tl = (ctx.ivar @ cross.T).reshape(n_obj, m_c, m_l)
    r_t = (wf @ cont_tpls.T)[:, :, None]
    r_l = (wf @ line_tpls.T)[:, None, :]
    chi2 = _solve_kkt_two_param(
        ctx.y2[:, None, None], (a_tt, b_ll, c_tl), (r_t, r_l)
    ).reshape(n_obj, m_c * m_l)
    log_z = -0.5 * chi2 - ctx.log_n[:, None]
    return _logsumexp_mean(log_z)


def _paired_two_param_log_evidence(
    ctx: _SedChunkContext,
    cont_pairs: Floats,
    line_pairs: Floats,
) -> Floats:
    if len(cont_pairs) == 0:
        return np.full(len(ctx.y2), -np.inf, dtype=np.float64)
    wf = ctx.ivar * ctx.safe_f
    a_tt = ctx.ivar @ (cont_pairs**2).T
    b_ll = ctx.ivar @ (line_pairs**2).T
    c_tl = ctx.ivar @ (cont_pairs * line_pairs).T
    r_t = wf @ cont_pairs.T
    r_l = wf @ line_pairs.T
    chi2 = _solve_kkt_two_param(ctx.y2[:, None], (a_tt, b_ll, c_tl), (r_t, r_l))
    return _logsumexp_mean(-0.5 * chi2 - ctx.log_n[:, None])


def _safe_log_bf(alt: Floats, base: Floats, eligible: npt.NDArray[np.bool_]) -> Floats:
    ok = eligible & np.isfinite(alt) & np.isfinite(base)
    return np.asarray(
        np.where(ok, np.where(ok, alt, 0.0) - np.where(ok, base, 0.0), 0.0),
        dtype=np.float64,
    )


def _build_sed_chunk_ctx(
    f_chunk: Floats, e_chunk: Floats
) -> tuple[_SedChunkContext, npt.NDArray[np.bool_]]:
    valid = np.isfinite(f_chunk) & np.isfinite(e_chunk) & (e_chunk > 0.0)
    n_valid = np.sum(valid, axis=1)
    safe_f = np.where(valid, f_chunk, 0.0)
    safe_e = np.where(valid, e_chunk, 1.0)
    ivar = np.where(valid, 1.0 / np.maximum(safe_e**2, MIN_CHI2_DENOM), 0.0)
    ctx = _SedChunkContext(
        safe_f=safe_f,
        ivar=ivar,
        y2=np.sum(ivar * (safe_f**2), axis=1),
        log_n=np.log(np.maximum(n_valid.astype(np.float64), 2.0)),
    )
    return ctx, n_valid >= MIN_SED_BANDS


def _line_log_bf(
    ctx: _SedChunkContext,
    bank: dict[str, Floats],
    key: str,
    *,
    z_null: Floats,
    eligible: npt.NDArray[np.bool_],
) -> Floats:
    if len(bank[key]) == 0:
        return np.full(len(ctx.y2), np.nan, dtype=np.float64)
    z_alt = _two_param_line_log_evidence(ctx, bank["null"], bank[key])
    if len(bank["null_lya"]) > 0:
        z_alt = np.maximum(
            z_alt, _two_param_line_log_evidence(ctx, bank["null_lya"], bank[key])
        )
    return _safe_log_bf(z_alt, z_null, eligible)


def _break_bf(
    z_alt: Floats,
    z_base: Floats,
    *,
    eligible: npt.NDArray[np.bool_],
    has_templates: bool,
) -> Floats:
    if not has_templates:
        return np.full(len(z_alt), np.nan, dtype=np.float64)
    return _safe_log_bf(z_alt, z_base, eligible)


def _line_support_mask(ctx: _SedChunkContext) -> npt.NDArray[np.bool_]:
    """Require >=2 3-sigma bands or >=3-sigma continuum outside the peak band."""
    # ponytail: suppresses extreme single-band continuum-free emitters (<3-sigma
    # continuum) to veto hot pixels and cosmic rays. Revisit with _cal dither checks.
    snr_b = np.where(ctx.ivar > 0.0, ctx.safe_f * np.sqrt(ctx.ivar), -np.inf)
    n_det = np.sum(snr_b >= LINE_CONT_SNR_MIN, axis=1)
    peak_col = np.argmax(np.where(ctx.ivar > 0.0, snr_b, -1e9), axis=1)
    iv_other = ctx.ivar.copy()
    iv_other[np.arange(len(ctx.y2)), peak_col] = 0.0
    snr_excl = np.sum(ctx.safe_f * iv_other, axis=1) / np.sqrt(
        np.maximum(np.sum(iv_other, axis=1), MIN_CHI2_DENOM)
    )
    return np.asarray(
        (n_det >= LINE_MIN_DET_BANDS) | (snr_excl >= LINE_CONT_SNR_MIN), dtype=np.bool_
    )


def _score_sed_chunk(
    f_chunk: Floats, e_chunk: Floats, bank: dict[str, Floats]
) -> dict[str, Floats]:
    ctx, eligible = _build_sed_chunk_ctx(f_chunk, e_chunk)
    z_null_smooth = _one_param_log_evidence(ctx, bank["null"])
    z_null = (
        np.maximum(z_null_smooth, _one_param_log_evidence(ctx, bank["null_lya"]))
        if len(bank["null_lya"]) > 0
        else z_null_smooth
    )
    z_null_line = (
        np.maximum(z_null, _one_param_log_evidence(ctx, bank["null_lya_hi"]))
        if len(bank["null_lya_hi"]) > 0
        else z_null
    )
    z_lrd = _one_param_log_evidence(ctx, bank["lrd"])
    z_bd = _one_param_log_evidence(ctx, bank["brown_dwarf"])
    has_lrd = len(bank["lrd"]) > 0
    line_eligible = eligible & _line_support_mask(ctx)
    return {
        "lrd": _break_bf(z_lrd, z_null_line, eligible=eligible, has_templates=has_lrd),
        "brown_dwarf": _safe_log_bf(z_bd, z_null_line, eligible),
        "lrd_vs_bd": _break_bf(z_lrd, z_bd, eligible=eligible, has_templates=has_lrd),
        "dropout_z10": _break_bf(
            _one_param_log_evidence(ctx, bank["dropout_z10"]),
            z_null,
            eligible=eligible,
            has_templates=len(bank["dropout_z10"]) > 0,
        ),
        "balmer_break": _break_bf(
            _one_param_log_evidence(ctx, bank["balmer_break"]),
            z_null_line,
            eligible=eligible,
            has_templates=len(bank["balmer_break"]) > 0,
        ),
        "oiii": _line_log_bf(
            ctx, bank, "oiii_lines", z_null=z_null_line, eligible=line_eligible
        ),
        "pop3_heii": _break_bf(
            _paired_two_param_log_evidence(ctx, bank["heii_cont"], bank["heii_lines"]),
            np.maximum(z_null_line, _one_param_log_evidence(ctx, bank["heii_null"])),
            eligible=line_eligible,
            has_templates=len(bank["heii_lines"]) > 0,
        ),
        "white_dwarf": _break_bf(
            _one_param_log_evidence(ctx, bank["white_dwarf"]),
            np.maximum(z_null, _one_param_log_evidence(ctx, bank["null_stellar"])),
            eligible=eligible,
            has_templates=len(bank["white_dwarf"]) > 0,
        ),
    }


def analytical_sed_bayes_factors(
    flux: npt.NDArray[np.floating[Any]],
    err: npt.NDArray[np.floating[Any]],
    *,
    lam_um: npt.NDArray[np.floating[Any]],
    dlam_um: npt.NDArray[np.floating[Any]],
    chunk_size: int = SED_CHUNK_SIZE,
) -> dict[str, Floats]:
    """Compute 0-CU vectorised analytical photometric SED log Bayes factors."""
    f_arr = np.asarray(flux, dtype=np.float64)
    raw_e = np.asarray(err, dtype=np.float64)
    e_arr = np.where(
        np.isfinite(raw_e) & (raw_e > 0.0),
        np.hypot(raw_e, 0.05 * np.abs(f_arr)),
        np.nan,
    )
    bank = _sed_template_bank(
        np.asarray(lam_um, dtype=np.float64), np.asarray(dlam_um, dtype=np.float64)
    )
    n_obj = len(f_arr)
    out: dict[str, Floats] = {
        k: np.zeros(n_obj, dtype=np.float64) for k in SED_CLASS_KEYS
    }
    step = max(1, chunk_size)
    for start in range(0, n_obj, step):
        stop = min(start + step, n_obj)
        res = _score_sed_chunk(f_arr[start:stop], e_arr[start:stop], bank)
        for key in SED_CLASS_KEYS:
            out[key][start:stop] = res[key]
    return out
