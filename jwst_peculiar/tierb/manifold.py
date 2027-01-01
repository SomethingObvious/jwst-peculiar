"""Engine 4 provides surgical artefact steering and a de-confounded manifold.

It also provides the tension MLP.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import functools
import hashlib
import json
import math
import operator
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import hypergeom, norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812 F is the PyTorch functional alias.
from typing_extensions import override

from jwst_peculiar.config import written
from jwst_peculiar.tierb.harmonize import chord_from_arcsec, sky_xyz

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator
    from pathlib import Path

    import numpy.typing as npt

    Floats = npt.NDArray[np.float64]
    Float32s = npt.NDArray[np.float32]
    Bools = npt.NDArray[np.bool_]
    Ints = npt.NDArray[np.intp]

SAE_QUARANTINE_RHO = 0.70
SAE_SUPPRESS_RHO = 0.35
GESTALT_ART_GATE = 0.15
PAIR_MIN_MU = 15.0
PAIR_MAX_POIS_P = 1e-5
MIN_PAIR_ACTIVE = 2
TOP_PAIR_COUNT = 3
CONE_EXCLUSION_ARCSEC = 300.0
NUISANCE_DIM = 11
ENERGY_ZERO_TOL = 1e-12
SCALE_ZERO_TOL = 1e-6
MIN_CLEAN_NORM_RATIO = 1e-2
MIN_EARLY_STOP_TRAIN = 20
MIN_SED_COVERAGE = 0.5
DEFAULT_DEAD_STEPS = 1000
DEFAULT_COV_CHUNK = 4096
OAS_MIN_ALPHA = 1e-3
OUTLIER_CHANNEL_MULT = 3.0
RIDGE_Z_CLIP = 10.0
LOBO_SAME_LAM_UM = 0.01
LOBO_MIN_REF_ROWS = 40
LOBO_ASINH_SCALE = 0.2115
LOBO_EM_MAX_ITERS = 40
LOBO_EM_TOL = 1e-4
LOBO_BATCH_ROWS = 2048
LOBO_SIDAK_SWITCH_Z = 7.5
COHORT_GPU_BATCH = 128
VETO_DEFAULT_C = 0.5
_GH9_Z, _GH9_W_RAW = np.polynomial.hermite_e.hermegauss(9)
_GH9_W = np.asarray(_GH9_W_RAW / math.sqrt(2.0 * math.pi), dtype=np.float64)


@contextmanager
def cuda_exact_fp32_matmul() -> Generator[None, None, None]:
    """Force exact IEEE FP32 matmul on CUDA and restore the previous precision mode."""
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        prev = torch.backends.cuda.matmul.fp32_precision
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        try:
            yield
        finally:
            torch.backends.cuda.matmul.fp32_precision = prev
        return
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class _ProgNeighborsBatch(NamedTuple):
    xyz_q: Floats
    q_fields: Ints
    q_progs: npt.NDArray[np.uint64]
    uq_std: Floats
    batches: list[tuple[int, Floats, Ints]]


class _GpuRefTensors(NamedTuple):
    z_ref: torch.Tensor
    field_ids: torch.Tensor
    prog: torch.Tensor
    xyz_ref: torch.Tensor


class _QueryPoint(NamedTuple):
    uq_std: Floats
    xyz_q: Floats
    field_id: int
    prog_key: np.uint64


@dataclass(frozen=True)
class SAESteerResult:
    """Results hold singularity-free BatchTopK SAE steering and anomaly diagnostics."""

    z_steered: torch.Tensor
    r_sae: torch.Tensor
    rho_art: torch.Tensor
    quarantine: torch.Tensor
    top_idx: torch.Tensor
    top_vals: torch.Tensor


class BatchTopKSAE(nn.Module):
    """A 16k global BatchTopK Sparse Autoencoder provides singularity-free steering."""

    def __init__(
        self,
        in_dim: int,
        dict_size: int = 16384,
        *,
        top_k: int = 64,
        aux_k: int = 256,
        dead_steps: int = DEFAULT_DEAD_STEPS,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.dict_size = dict_size
        self.top_k = top_k
        self.aux_k = min(aux_k, dict_size)
        self.dead_steps = dead_steps
        self.b_pre = nn.Parameter(torch.zeros(in_dim))
        self.enc = nn.Linear(in_dim, dict_size, bias=True)
        self.dec = nn.Linear(dict_size, in_dim, bias=False)
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(self.dec.weight, dim=0, eps=1e-8))
            self.enc.weight.copy_(self.dec.weight.T)
        self.register_buffer("sigma_ref", torch.tensor(1.0))
        self.register_buffer("sigma_initialized", torch.zeros((), dtype=torch.bool))
        self.register_buffer("theta_inf", torch.tensor(0.0))
        self.register_buffer("theta_initialized", torch.zeros((), dtype=torch.bool))
        self.register_buffer(
            "steps_since_active", torch.zeros(dict_size, dtype=torch.long)
        )

    def _unit_dec_weight(self) -> torch.Tensor:
        return F.normalize(self.dec.weight, dim=0, eps=1e-8)

    def _decode(self, acts: torch.Tensor) -> torch.Tensor:
        return F.linear(acts, self._unit_dec_weight())

    @torch.no_grad()
    def _update_sigma_ref(self, xc: torch.Tensor) -> None:
        if xc.shape[0] == 0:
            return
        med = torch.linalg.norm(xc.detach().float(), dim=-1).median().clamp(min=1e-6)
        sig_buf = cast("torch.Tensor", self.sigma_ref)
        init_buf = cast("torch.Tensor", self.sigma_initialized)
        next_sig = torch.where(init_buf, sig_buf.float() * 0.95 + med * 0.05, med)
        sig_buf.copy_(next_sig.to(dtype=sig_buf.dtype))
        init_buf.fill_(1)

    @torch.no_grad()
    def _update_theta_inf(self, vals: torch.Tensor) -> None:
        pos_mask = vals > 0.0
        has_pos = pos_mask.any()
        min_pos = torch.where(pos_mask, vals.float(), float("inf")).amin()
        thresh_buf = cast("torch.Tensor", self.theta_inf)
        init_buf = cast("torch.Tensor", self.theta_initialized)
        safe_min = torch.where(has_pos, min_pos, thresh_buf.float())
        ema_next = thresh_buf.float() * 0.95 + safe_min * 0.05
        next_thresh = torch.where(
            has_pos, torch.where(init_buf, ema_next, safe_min), thresh_buf.float()
        )
        thresh_buf.copy_(next_thresh.to(dtype=thresh_buf.dtype))
        init_buf.logical_or_(has_pos)

    def _eval_topk(self, pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        acts = F.relu(pre)
        thresh = cast("torch.Tensor", self.theta_inf).to(
            device=acts.device, dtype=acts.dtype
        )
        gated = torch.where(acts > thresh, acts, torch.zeros_like(acts))
        k_eval = min(4 * self.top_k, self.dict_size)
        top_vals, top_idx = torch.topk(gated, k=k_eval, dim=-1, sorted=True)
        return top_idx, top_vals

    def _batch_topk(self, pre: torch.Tensor) -> torch.Tensor:
        if not self.training:
            top_idx, top_vals = self._eval_topk(pre)
            return torch.zeros_like(pre).scatter(1, top_idx, top_vals)
        acts = F.relu(pre)
        k_tot = min(acts.numel(), acts.shape[0] * self.top_k)
        vals, idx = torch.topk(acts.reshape(-1), k=k_tot, sorted=False)
        out = torch.zeros_like(acts.reshape(-1))
        out.scatter_(0, idx, vals)
        self._update_theta_inf(vals)
        return out.view_as(acts)

    def _aux_dead_loss(
        self, pre: torch.Tensor, acts: torch.Tensor, resid: torch.Tensor
    ) -> torch.Tensor:
        steps_buf = cast("torch.Tensor", self.steps_since_active)
        if self.training:
            with torch.no_grad():
                active_now = (acts > 0.0).any(dim=0)
                steps_buf.copy_(
                    torch.where(active_now, torch.zeros_like(steps_buf), steps_buf + 1)
                )
        dead_mask = steps_buf >= self.dead_steps
        aux_pre = F.relu(pre).masked_fill(~dead_mask[None, :], 0.0)
        av, ai = torch.topk(aux_pre, k=self.aux_k, dim=-1)
        aux_acts = torch.zeros_like(aux_pre).scatter(1, ai, av)
        has_dead = dead_mask.any().to(dtype=pre.dtype)
        return has_dead * (resid - self._decode(aux_acts)).pow(2).mean()

    @override
    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (x_hat, sparse_acts, total_loss)."""
        xc = x - self.b_pre
        if self.training:
            self._update_sigma_ref(xc)
        pre = self.enc(xc)
        acts = self._batch_topk(pre)
        rec = self._decode(acts) + self.b_pre
        mse = (x - rec).pow(2).mean()
        aux_loss = self._aux_dead_loss(pre, acts, (x - rec).detach())
        return rec, acts, mse + (1.0 / 32.0) * aux_loss

    @torch.no_grad()
    def steer_and_score(
        self, x: torch.Tensor, artifact_latents: torch.Tensor
    ) -> SAESteerResult:
        """Steer surgically with no singularity, bounded rho_art, and clamped gamma."""
        xc = x - self.b_pre
        top_idx, top_vals = self._eval_topk(self.enc(xc))
        w_t = self._unit_dec_weight().T.float()
        vals_f = top_vals.float()
        x_all_f = F.embedding_bag(top_idx, w_t, per_sample_weights=vals_f, mode="sum")
        art_mask = torch.zeros(self.dict_size, device=x.device, dtype=torch.bool)
        if artifact_latents.numel() > 0:
            art_mask[artifact_latents.to(device=x.device, dtype=torch.long)] = True
        art_vals = torch.where(art_mask[top_idx], vals_f, torch.zeros_like(vals_f))
        x_art_f = F.embedding_bag(top_idx, w_t, per_sample_weights=art_vals, mode="sum")
        return self._finish_steer(
            x, (xc.float(), x_all_f, x_art_f), (top_idx, top_vals)
        )

    def _finish_steer(
        self,
        x: torch.Tensor,
        vecs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        top_sparse: tuple[torch.Tensor, torch.Tensor],
    ) -> SAESteerResult:
        xc_f, x_all_f, x_art_f = vecs
        sig_ref = (
            cast("torch.Tensor", self.sigma_ref)
            .to(device=x.device, dtype=torch.float32)
            .clamp(min=1e-6)
        )
        gamma = (
            (xc_f * x_art_f).sum(dim=-1) / (x_art_f.pow(2).sum(dim=-1) + 1e-8)
        ).clamp(0.0, 1.0)
        eff_art = gamma[:, None] * x_art_f
        eff_art_e = eff_art.pow(2).sum(dim=-1)
        rho_art = (
            eff_art_e
            / (eff_art_e + (xc_f - eff_art).pow(2).sum(dim=-1) + (0.1 * sig_ref) ** 2)
        ).clamp(0.0, 1.0)
        r_raw = torch.linalg.norm(xc_f - x_all_f, dim=-1) / sig_ref
        steered_raw = x.float() - eff_art
        steered_norm = torch.linalg.norm(steered_raw, dim=-1, keepdim=True)
        z_steered = torch.where(
            steered_norm >= MIN_CLEAN_NORM_RATIO * sig_ref,
            steered_raw / steered_norm.clamp(min=1e-12),
            torch.zeros_like(steered_raw),
        )
        return SAESteerResult(
            z_steered=z_steered.to(dtype=x.dtype),
            r_sae=torch.where(
                rho_art >= SAE_SUPPRESS_RHO, torch.zeros_like(r_raw), r_raw
            ).to(dtype=x.dtype),
            rho_art=rho_art.to(dtype=x.dtype),
            quarantine=rho_art >= SAE_QUARANTINE_RHO,
            top_idx=top_sparse[0],
            top_vals=top_sparse[1],
        )


def _validate_feature_index(idx: int, n_features: int) -> int:
    if not 0 <= idx < n_features:
        msg = f"Feature index {idx} out of bounds [0, {n_features})."
        raise ValueError(msg)
    return idx


class ConceptPairSurprisal:
    """Score empirical-Bayes hypergeometric Zhulong concept-pair surprisal."""

    def __init__(self, n_features: int) -> None:
        self.n_features = n_features
        self.n_ref = 0
        self.marg = np.zeros(n_features, dtype=np.float64)
        self.valid_latents = np.ones(n_features, dtype=bool)
        self._depleted_bits: dict[tuple[int, int], float] = {}

    def _build_elig_matrix(
        self, active_indices: list[list[int]]
    ) -> tuple[Ints, csr_matrix[Any]]:
        rows_clean: list[list[int]] = []
        for row in active_indices:
            clean = sorted({
                _validate_feature_index(int(j), self.n_features)
                for j in row
                if self.valid_latents[_validate_feature_index(int(j), self.n_features)]
            })
            rows_clean.append(clean)
            for j in clean:
                self.marg[j] += 1.0
        elig_raw = np.flatnonzero(self.valid_latents & (self.marg >= PAIR_MIN_MU))
        order = np.argsort(-self.marg[elig_raw])
        elig = np.asarray(elig_raw[order], dtype=np.intp)
        remap = np.full(self.n_features, -1, dtype=np.intp)
        remap[elig] = np.arange(len(elig), dtype=np.intp)
        indptr = [0]
        indices: list[int] = []
        for clean in rows_clean:
            for j in clean:
                col = int(remap[j])
                if col >= 0:
                    indices.append(col)
            indptr.append(len(indices))
        data = np.ones(len(indices), dtype=np.int32)
        mat: csr_matrix[Any] = csr_matrix(
            (data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, np.int32)),
            shape=(self.n_ref, len(elig)),
        )
        return elig, mat

    def _precompute_depleted(self, elig: Ints, cooc_mat: csr_matrix[Any]) -> None:
        m_elig = self.marg[elig]
        n_elig = len(elig)
        min_prod = PAIR_MIN_MU * float(self.n_ref)
        for a in range(n_elig):
            if a + 1 >= n_elig or m_elig[a] * m_elig[a + 1] < min_prod:
                break
            b_end = int(np.sum(m_elig[a + 1 :] * m_elig[a] >= min_prod)) + a + 1
            c_ab = np.zeros(b_end - (a + 1), dtype=np.int64)
            p0, p1 = int(cooc_mat.indptr[a]), int(cooc_mat.indptr[a + 1])
            cols = cooc_mat.indices[p0:p1]
            mask = (cols > a) & (cols < b_end)
            c_ab[cols[mask] - (a + 1)] = cooc_mat.data[p0:p1][mask]
            bs = np.arange(a + 1, b_end, dtype=np.intp)
            mu_ab = (m_elig[a] * m_elig[bs]) / float(self.n_ref)
            cand = c_ab < mu_ab
            if not np.any(cand):
                continue
            self._store_sig_pairs(
                int(elig[a]),
                elig[bs[cand]],
                marg_a=int(m_elig[a]),
                stats=(c_ab[cand], m_elig[bs[cand]].astype(np.int64), mu_ab[cand]),
            )

    def _store_sig_pairs(
        self,
        feat_a: int,
        feats_b: Ints,
        *,
        marg_a: int,
        stats: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], Floats],
    ) -> None:
        c_sub, m_sub, mu_sub = stats
        p_vals = np.asarray(
            hypergeom.cdf(c_sub, self.n_ref, marg_a, m_sub), dtype=np.float64
        )
        for idx in np.flatnonzero(p_vals < PAIR_MAX_POIS_P):
            fb = int(feats_b[idx])
            lo, hi = (feat_a, fb) if feat_a < fb else (fb, feat_a)
            self._depleted_bits[(lo, hi)] = math.log2(
                (float(mu_sub[idx]) + 1.0) / (float(c_sub[idx]) + 1.0)
            )

    def fit(
        self,
        active_indices: list[list[int]],
        *,
        valid_latents: Bools | None = None,
    ) -> ConceptPairSurprisal:
        """Build a sparse co-occurrence table and precompute depleted pairs."""
        self.n_ref = len(active_indices)
        self.marg = np.zeros(self.n_features, dtype=np.float64)
        self._depleted_bits = {}
        if valid_latents is not None:
            vl = np.asarray(valid_latents, dtype=bool)
            if len(vl) != self.n_features:
                msg = f"valid_latents length {len(vl)} != n_features {self.n_features}."
                raise ValueError(msg)
            self.valid_latents = vl
        if self.n_ref == 0:
            return self
        elig, x_mat = self._build_elig_matrix(active_indices)
        if len(elig) >= MIN_PAIR_ACTIVE:
            cooc_mat: csr_matrix[Any] = (x_mat.T @ x_mat).tocsr()
            self._precompute_depleted(elig, cooc_mat)
        return self

    def _dedup_active(self, active: list[tuple[int, float]]) -> dict[int, float]:
        dedup: dict[int, float] = {}
        for j_raw, w_raw in active:
            j = _validate_feature_index(int(j_raw), self.n_features)
            w = float(w_raw)
            if not self.valid_latents[j] or not math.isfinite(w) or w <= 0.0:
                continue
            prev = dedup.get(j)
            if prev is None or w > prev:
                dedup[j] = w
        return dedup

    def score_one(self, active: list[tuple[int, float]]) -> float:
        """Compute the top-3 empirical-Bayes pair surprisal sum via O(1) lookups."""
        dedup = self._dedup_active(active)
        if self.n_ref == 0 or len(dedup) < MIN_PAIR_ACTIVE:
            return 0.0
        keys = sorted(dedup)
        scores = [
            math.sqrt(dedup[j] * dedup[k]) * eb_bits
            for a_i, j in enumerate(keys)
            for k in keys[a_i + 1 :]
            if (eb_bits := self._depleted_bits.get((j, k))) is not None
        ]
        if not scores:
            return 0.0
        scores.sort(reverse=True)
        return float(sum(scores[:TOP_PAIR_COUNT]))


@dataclass(frozen=True)
class ReferenceMetadata:
    """Hold reference sky and provenance metadata.

    These fields support the cross-reduction self-vouching lockout.
    """

    ra_deg: Floats
    dec_deg: Floats
    field_ids: Ints
    program_masks: npt.NDArray[np.uint64]
    u_obs: Floats
    program_ids: npt.NDArray[np.int32] | None = None


def _validate_meta_len(meta: ReferenceMetadata, n_rows: int) -> None:
    lengths = [
        len(meta.ra_deg),
        len(meta.dec_deg),
        len(meta.field_ids),
        len(meta.program_masks),
        len(meta.u_obs),
    ]
    if meta.program_ids is not None:
        lengths.append(len(meta.program_ids))
    if any(n != n_rows for n in lengths):
        msg = f"Metadata lengths {tuple(lengths)} do not match embedding rows {n_rows}."
        raise ValueError(msg)


def _fit_robust_scaler(
    x: npt.NDArray[np.floating[Any]],
) -> tuple[Floats, Floats, Floats]:
    """Sanitise covariates and return `(clean, median, robust_scale)`."""
    clean, med = _sanitize_covariates(x)
    mad = 1.4826 * np.median(np.abs(clean - med[None, :]), axis=0)
    std = np.std(clean, axis=0)
    scale = np.where(
        mad > SCALE_ZERO_TOL, mad, np.where(std > SCALE_ZERO_TOL, std, 1.0)
    )
    return clean, med, np.asarray(scale, dtype=np.float64)


def _sanitize_covariates(
    u_obs: npt.NDArray[np.floating[Any]], fallback_med: Floats | None = None
) -> tuple[Floats, Floats]:
    arr = np.asarray(u_obs, dtype=np.float64)
    finite = np.isfinite(arr)
    if fallback_med is None:
        masked = np.where(finite, arr, np.nan)
        has_fin = np.any(finite, axis=0)
        med = np.zeros(arr.shape[1], dtype=np.float64)
        if np.any(has_fin):
            med[has_fin] = np.nanmedian(masked[:, has_fin], axis=0)
    else:
        med = fallback_med
    return np.where(finite, arr, med[None, :]), med


def _unit_rows(
    arr: npt.NDArray[np.floating[Any]], *, dtype: type[np.floating[Any]]
) -> npt.NDArray[Any]:
    x = np.asarray(arr, dtype=dtype)
    fin_row = np.all(np.isfinite(x), axis=1, keepdims=True)
    safe_x = np.where(fin_row, x, 0.0)
    norms = np.linalg.norm(safe_x, axis=1, keepdims=True)
    unit = np.where(
        norms > ENERGY_ZERO_TOL,
        safe_x / np.maximum(norms, ENERGY_ZERO_TOL),
        0.0,
    )
    return np.where(fin_row, unit, np.nan).astype(dtype)


def _mad_loc_scale(vals: Floats) -> tuple[float, float]:
    med = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - med)))
    return med, max(mad, SCALE_ZERO_TOL)


def _chunked_mean(
    arr: npt.NDArray[np.floating[Any]],
    *,
    chunk_size: int,
    prep: Callable[[npt.NDArray[np.floating[Any]]], Floats] | None = None,
    row_mask: Bools | None = None,
) -> Floats:
    n, dim = arr.shape
    acc = np.zeros(dim, dtype=np.float64)
    n_used = 0
    for st in range(0, n, chunk_size):
        ed = min(n, st + chunk_size)
        raw = arr[st:ed]
        if row_mask is not None:
            m = row_mask[st:ed]
            if not np.any(m):
                continue
            raw = raw[m]
        blk = np.asarray(raw, dtype=np.float64) if prep is None else prep(raw)
        acc += np.sum(blk, axis=0)
        n_used += len(blk)
    return np.asarray(acc / max(n_used, 1), dtype=np.float64)


def _chunked_cov(  # noqa: PLR0913 Chunked covariance helper with optional prep/mask.
    arr: npt.NDArray[np.floating[Any]],
    mu: Floats,
    *,
    chunk_size: int,
    ddof: int = 0,
    prep: Callable[[npt.NDArray[np.floating[Any]]], Floats] | None = None,
    row_mask: Bools | None = None,
) -> Floats:
    n, dim = arr.shape
    cov = np.zeros((dim, dim), dtype=np.float64)
    n_used = 0
    for st in range(0, n, chunk_size):
        ed = min(n, st + chunk_size)
        raw = arr[st:ed]
        if row_mask is not None:
            m = row_mask[st:ed]
            if not np.any(m):
                continue
            raw = raw[m]
        blk = (np.asarray(raw, dtype=np.float64) if prep is None else prep(raw)) - mu[
            None, :
        ]
        cov += blk.T @ blk
        n_used += len(blk)
    return np.asarray(cov / max(n_used - ddof, 1), dtype=np.float64)


def _finite_row_mask(
    arr: npt.NDArray[np.floating[Any]], *, chunk_size: int = DEFAULT_COV_CHUNK
) -> Bools:
    n = len(arr)
    out = np.empty(n, dtype=np.bool_)
    for st in range(0, n, chunk_size):
        ed = min(n, st + chunk_size)
        out[st:ed] = np.all(np.isfinite(arr[st:ed]), axis=1)
    return out


class DeconfoundedReferenceIndex:
    """Provide a universal reference manifold.

    Exclusions enforce field_id, program bitmask, and a 5-arcminute cone.
    """

    def __init__(
        self,
        z_ref: npt.NDArray[np.floating[Any]],
        meta: ReferenceMetadata,
        *,
        cone_arcsec: float = CONE_EXCLUSION_ARCSEC,
        unit_norm: bool = True,
    ) -> None:
        arr = np.asarray(z_ref, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            msg = "z_ref must contain only finite values."
            raise ValueError(msg)
        _validate_meta_len(meta, len(arr))
        self.unit_norm = unit_norm
        self.cone_arcsec = float(cone_arcsec)
        self.z_ref: Float32s = _unit_rows(arr, dtype=np.float32) if unit_norm else arr
        self.meta = meta
        self.field_ids = np.asarray(meta.field_ids, dtype=np.intp)
        self.program_masks = np.asarray(meta.program_masks, dtype=np.uint64)
        self.program_ids: npt.NDArray[np.int32] | None = (
            np.asarray(meta.program_ids, dtype=np.int32)
            if meta.program_ids is not None
            else None
        )
        self._unique_progs = np.unique(self.program_masks)
        self._unique_pids = (
            np.unique(self.program_ids) if self.program_ids is not None else None
        )
        self.xyz_ref = sky_xyz(meta.ra_deg, meta.dec_deg)
        self.cone_chord = chord_from_arcsec(cone_arcsec)
        u_clean, self.u_med, self.u_scale = _fit_robust_scaler(meta.u_obs)
        self.u_std = (u_clean - self.u_med[None, :]) / self.u_scale[None, :]
        prog_vals, uniq_vals = (
            (self.program_ids, self._unique_pids)
            if self.program_ids is not None and self._unique_pids is not None
            else (self.program_masks, self._unique_progs)
        )
        self._prog_trees = [
            (
                np.uint64(int(p_val)),
                rows := np.flatnonzero(prog_vals == p_val).astype(np.intp),
                cKDTree(self.u_std[rows]),
            )
            for p_val in uniq_vals
        ]

    def _prog_int_array(self) -> npt.NDArray[Any]:
        return (
            self.program_ids
            if self.program_ids is not None
            else self.program_masks.view(np.int64)
        )

    def _prog_excluded(self, cand: Ints, *, xyz_q: Floats, field_id: int) -> Bools:
        same_field = self.field_ids[cand] == field_id
        cone = (
            np.linalg.norm(self.xyz_ref[cand] - xyz_q[None, :], axis=1)
            <= self.cone_chord
        )
        return np.asarray(same_field | cone, dtype=bool)

    def _expand_prog(
        self,
        prog_idx: int,
        start_ask: int,
        query_info: tuple[Floats, Floats, int],
        *,
        cap: int,
        cutoff: float,
    ) -> tuple[Floats, Ints]:
        _, p_rows, p_tree = self._prog_trees[prog_idx]
        ask = start_ask
        while True:
            ask = min(len(p_rows), max(ask * 2, cap + 32))
            raw_d, raw_l = p_tree.query(query_info[0], k=ask)
            dists = np.atleast_1d(np.asarray(raw_d, dtype=np.float64))
            loc = np.atleast_1d(np.asarray(raw_l, dtype=np.intp))
            cand = p_rows[loc]
            keep = ~self._prog_excluded(
                cand, xyz_q=query_info[1], field_id=query_info[2]
            )
            if (
                int(np.count_nonzero(keep)) >= cap
                or ask >= len(p_rows)
                or float(dists[-1]) > cutoff
            ):
                return dists[keep][:cap], cand[keep][:cap]

    def _prog_same(self, ref_key: np.uint64, q_key: np.uint64) -> bool:
        if self.program_ids is not None:
            return bool(ref_key == q_key)
        return bool((ref_key & q_key) != np.uint64(0))

    def _require_query_program_ids(self, q_meta: ReferenceMetadata) -> None:
        if self.program_ids is not None and q_meta.program_ids is None:
            msg = (
                "Query ReferenceMetadata must provide program_ids "
                "when reference uses program_ids."
            )
            raise ValueError(msg)

    def _query_prog_keys(
        self, q_meta: ReferenceMetadata, sl: slice
    ) -> npt.NDArray[np.uint64]:
        self._require_query_program_ids(q_meta)
        return (
            np.asarray(q_meta.program_ids[sl], dtype=np.uint64)
            if self.program_ids is not None and q_meta.program_ids is not None
            else np.asarray(q_meta.program_masks[sl], dtype=np.uint64)
        )

    def _batch_prog_neighbors(
        self, q_meta: ReferenceMetadata, *, cap: int, sl: slice
    ) -> _ProgNeighborsBatch:
        xyz_q = sky_xyz(q_meta.ra_deg[sl], q_meta.dec_deg[sl])
        q_fields = np.asarray(q_meta.field_ids[sl], dtype=np.intp)
        q_progs = self._query_prog_keys(q_meta, sl)
        uq_clean, _ = _sanitize_covariates(q_meta.u_obs[sl], self.u_med)
        uq_std = (uq_clean - self.u_med[None, :]) / self.u_scale[None, :]
        batches: list[tuple[int, Floats, Ints]] = []
        for prog_idx, (p_mask, p_rows, p_tree) in enumerate(self._prog_trees):
            has_elig = (
                np.any(q_progs != p_mask)
                if self.program_ids is not None
                else np.any((q_progs & p_mask) == np.uint64(0))
            )
            if not has_elig:
                continue
            k_p = min(len(p_rows), cap + 32)
            raw_d, raw_l = p_tree.query(uq_std, k=k_p, workers=-1)
            batches.append((
                prog_idx,
                np.asarray(raw_d, dtype=np.float64).reshape(len(uq_std), k_p),
                np.asarray(raw_l, dtype=np.intp).reshape(len(uq_std), k_p),
            ))
        return _ProgNeighborsBatch(xyz_q, q_fields, q_progs, uq_std, batches)

    def _cohort_dmat(self, pool: Ints, metric: str) -> Floats:
        zp = self.z_ref[pool].astype(np.float64)
        if metric == "euclidean":
            sq = np.sum(zp * zp, axis=1)
            dmat = np.sqrt(
                np.maximum(sq[:, None] + sq[None, :] - 2.0 * (zp @ zp.T), 0.0)
            )
        else:
            dmat = 1.0 - (zp @ zp.T)
        f_p, xyz_p = self.field_ids[pool], self.xyz_ref[pool]
        if self.program_ids is not None:
            pid_p = self.program_ids[pool]
            same_prog = pid_p[:, None] == pid_p[None, :]
        else:
            p_p = self.program_masks[pool]
            same_prog = (p_p[:, None] & p_p[None, :]) != np.uint64(0)
        dmat[
            (f_p[:, None] == f_p[None, :])
            | same_prog
            | (
                np.linalg.norm(xyz_p[:, None, :] - xyz_p[None, :, :], axis=2)
                <= self.cone_chord
            )
        ] = np.inf
        return np.asarray(dmat, dtype=np.float64)

    def _loo_cohort_score(
        self, pool: Ints, d_query: float, take: int, *, metric: str = "cosine"
    ) -> float:
        """Return the cohort-calibrated LOO z-score, or NaN when calibration fails."""
        n_pool = len(pool)
        if n_pool < 2:  # noqa: PLR2004 Need at least 2 baseline rows for a scale.
            return math.nan
        dmat = self._cohort_dmat(pool, metric)
        n_valid = np.sum(np.isfinite(dmat), axis=1)
        valid_idx = np.flatnonzero(n_valid >= take)
        if len(valid_idx) < min(n_pool, 20):
            return math.nan
        sub = np.sort(dmat[valid_idx], axis=1)
        tk = np.maximum(1, np.rint(take * n_valid[valid_idx] / n_pool).astype(np.intp))
        base = (
            np.cumsum(np.where(np.isfinite(sub), sub, 0.0), axis=1)[
                np.arange(len(valid_idx)), tk - 1
            ]
            / tk
        )
        med, scale = _mad_loc_scale(base)
        return (d_query - med) / scale

    def _has_cross_program_pairs(self, prog_mask: np.uint64) -> bool:
        if self._unique_pids is not None:
            return int(np.sum(self._unique_pids != int(prog_mask))) >= 2  # noqa: PLR2004 Need >=2 distinct progs.
        elig = self._unique_progs[(self._unique_progs & prog_mask) == np.uint64(0)]
        if len(elig) == 0:
            return False
        # When every eligible reference row shares a non-zero program bit, LOO
        # excludes every pair and cannot calibrate a cohort baseline.
        return bool(functools.reduce(operator.and_, elig.tolist()) == 0)

    def _cutoff_distance(self, d_parts: list[Floats], *, cohort: int) -> float:
        if not d_parts:
            return math.inf
        all_d = np.concatenate(d_parts)
        if len(all_d) < cohort:
            return math.inf
        return float(np.partition(all_d, cohort - 1)[cohort - 1])

    def _expand_pending(
        self,
        d_parts: list[Floats],
        g_parts: list[Ints],
        pending: list[tuple[int, int, float, int]],
        *,
        q_geom: tuple[Floats, Floats, int],
        cohort: int,
    ) -> None:
        cap = max(cohort // 2, 1)
        cutoff = self._cutoff_distance(d_parts, cohort=cohort)
        for slot, prog_idx, last_d, start_ask in pending:
            if last_d > cutoff:
                continue
            d_parts[slot], g_parts[slot] = self._expand_prog(
                prog_idx,
                start_ask,
                q_geom,
                cap=cap,
                cutoff=cutoff,
            )
            cutoff = self._cutoff_distance(d_parts, cohort=cohort)

    @staticmethod
    def _select_top_cohort(
        all_g: Ints, all_d: Floats, *, cohort: int
    ) -> tuple[Ints, float]:
        if len(all_g) == 0:
            return all_g, math.nan
        if len(all_g) <= cohort:
            return all_g, float(np.median(all_d))
        # Partition first in O(M) and only lexsort ties on the boundary distance.
        cut_d = float(np.partition(all_d, cohort - 1)[cohort - 1])
        below = np.flatnonzero(all_d < cut_d)
        if len(below) == cohort:
            return np.asarray(all_g[below], dtype=np.intp), float(
                np.median(all_d[below])
            )
        at_cut = np.flatnonzero(all_d == cut_d)
        need = cohort - len(below)
        if len(at_cut) > need:
            at_cut = at_cut[np.argsort(all_g[at_cut], kind="mergesort")[:need]]
        chosen = np.concatenate([below, at_cut])
        return np.asarray(all_g[chosen], dtype=np.intp), float(np.median(all_d[chosen]))

    def _merge_prog_pool(
        self,
        i: int,
        batches: list[tuple[int, Floats, Ints]],
        q_pt: _QueryPoint | tuple[Floats, Floats, int, int | np.uint64],
        *,
        cohort: int,
    ) -> tuple[Ints, float]:
        cap = max(cohort // 2, 1)
        q_prog = np.uint64(q_pt[3])
        d_parts: list[Floats] = []
        g_parts: list[Ints] = []
        pending: list[tuple[int, int, float, int]] = []
        for prog_idx, d_mat, l_mat in batches:
            p_mask, p_rows, _ = self._prog_trees[prog_idx]
            if self._prog_same(p_mask, q_prog):
                continue
            cand = p_rows[l_mat[i]]
            keep = ~self._prog_excluded(cand, xyz_q=q_pt[1], field_id=q_pt[2])
            d_parts.append(d_mat[i][keep][:cap])
            g_parts.append(cand[keep][:cap])
            if len(g_parts[-1]) < cap and len(l_mat[i]) < len(p_rows):
                pending.append((
                    len(d_parts) - 1,
                    prog_idx,
                    float(d_mat[i][-1]),
                    len(l_mat[i]),
                ))
        if pending:
            self._expand_pending(
                d_parts,
                g_parts,
                pending,
                q_geom=(q_pt[0], q_pt[1], q_pt[2]),
                cohort=cohort,
            )
        if not g_parts:
            return np.zeros(0, dtype=np.intp), math.nan
        return self._select_top_cohort(
            np.concatenate(g_parts), np.concatenate(d_parts), cohort=cohort
        )

    def _score_one_cohort_row(
        self, pool: Ints, z_row: Float32s, *, take: int, metric: str
    ) -> float:
        zp = self.z_ref[pool].astype(np.float64)
        zr = z_row.astype(np.float64)
        dists = (
            np.linalg.norm(zp - zr[None, :], axis=1)
            if metric == "euclidean"
            else 1.0 - (zp @ zr)
        )
        return self._loo_cohort_score(
            pool,
            float(np.mean(np.partition(dists, take - 1)[:take])),
            take,
            metric=metric,
        )

    def _gpu_pool_dists(
        self,
        zp: torch.Tensor,
        zq: torch.Tensor,
        *,
        metric: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if metric == "euclidean":
            mu_p = zp.mean(dim=1, keepdim=True)
            zp_c, zq_c = zp - mu_p, zq.unsqueeze(1) - mu_p
            d_q = torch.linalg.vector_norm(zp_c - zq_c, dim=2)
            sq = (zp_c * zp_c).sum(dim=2)
            dmat = torch.sqrt(
                (
                    sq.unsqueeze(2)
                    + sq.unsqueeze(1)
                    - 2.0 * torch.bmm(zp_c, zp_c.transpose(1, 2))
                ).clamp(min=0.0)
            )
            dmat.diagonal(dim1=1, dim2=2).zero_()
            return d_q, dmat
        return (
            1.0 - torch.bmm(zp, zq.unsqueeze(2)).squeeze(2),
            1.0 - torch.bmm(zp, zp.transpose(1, 2)),
        )

    def _gpu_pool_excl(
        self,
        f_p: torch.Tensor,
        prog_p: torch.Tensor,
        xyz_p: torch.Tensor,
    ) -> torch.Tensor:
        if self.program_ids is not None:
            same_prog = prog_p.unsqueeze(2) == prog_p.unsqueeze(1)
        else:
            same_prog = (prog_p.unsqueeze(2) & prog_p.unsqueeze(1)) != 0
        cone_sq = self.cone_chord * self.cone_chord
        # Keep sky-cone chord distance in FP64 to prevent 5" FP32 cancellation.
        if self.cone_arcsec >= 1.0:
            sq_chord = 2.0 - 2.0 * torch.bmm(xyz_p, xyz_p.transpose(1, 2))
        else:
            diff = xyz_p.unsqueeze(2) - xyz_p.unsqueeze(1)
            sq_chord = (diff * diff).sum(dim=3)
        return (
            (f_p.unsqueeze(2) == f_p.unsqueeze(1)) | same_prog | (sq_chord <= cone_sq)
        )

    @staticmethod
    def _gpu_masked_med_mad(
        vals: torch.Tensor, ok_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_ok = ok_mask.sum(dim=1)
        row_i = torch.arange(len(vals), device=vals.device)
        lo = torch.clamp((n_ok - 1) // 2, min=0)
        hi = torch.clamp(n_ok // 2, min=0)
        inf_t = torch.tensor(float("inf"), device=vals.device, dtype=torch.float64)
        s_val = torch.sort(torch.where(ok_mask, vals, inf_t), dim=1).values
        med = 0.5 * (s_val[row_i, lo] + s_val[row_i, hi])
        s_dev = torch.sort(
            torch.where(ok_mask, torch.abs(vals - med.unsqueeze(1)), inf_t), dim=1
        ).values
        mad = 1.4826 * 0.5 * (s_dev[row_i, lo] + s_dev[row_i, hi])
        return med, mad, n_ok

    @classmethod
    def _gpu_pool_zscores(
        cls, d_q: torch.Tensor, dmat: torch.Tensor, *, take: int, n_pool: int
    ) -> Floats:
        qm_t = torch.topk(d_q, k=take, dim=1, largest=False).values.mean(
            dim=1, dtype=torch.float64
        )
        n_val = torch.isfinite(dmat).sum(dim=2)
        top_d = torch.topk(dmat, k=take, dim=2, largest=False, sorted=True).values
        csum = torch.cumsum(
            torch.where(torch.isfinite(top_d), top_d.to(torch.float64), 0.0), 2
        )
        tk = torch.clamp(
            torch.round((take * n_val.to(torch.float64)) / float(n_pool)).long(),
            min=1,
            max=take,
        )
        base_f64 = csum.gather(2, (tk - 1).unsqueeze(2)).squeeze(2) / tk.to(
            torch.float64
        )
        med, mad, n_ok = cls._gpu_masked_med_mad(base_f64, n_val >= take)
        nan_t = torch.tensor(float("nan"), device=d_q.device, dtype=torch.float64)
        res_t = torch.where(
            n_ok >= min(n_pool, 20),
            (qm_t - med) / torch.clamp(mad, min=SCALE_ZERO_TOL),
            nan_t,
        )
        return np.asarray(res_t.cpu().numpy(), dtype=np.float64)

    def _effective_free_vram(self, dev: torch.device) -> int:
        try:
            free_vram, total_vram = torch.cuda.mem_get_info(dev)
        except RuntimeError:
            return 0
        get_frac = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        if callable(get_frac):
            try:
                raw_frac = get_frac(dev)
                frac = float(raw_frac) if isinstance(raw_frac, (int, float)) else 1.0
            except (RuntimeError, TypeError, ValueError):
                frac = 1.0
            if 0.0 < frac < 1.0:
                cap_bytes = int(total_vram * frac)
                used_bytes = int(torch.cuda.memory_reserved(dev))
                free_vram = min(free_vram, max(0, cap_bytes - used_bytes))
        return int(free_vram)

    def _try_pin_gpu_ref(self, dev: torch.device) -> _GpuRefTensors | None:
        prog_arr = self._prog_int_array()
        ref_bytes = (
            self.z_ref.nbytes
            + self.field_ids.nbytes
            + prog_arr.nbytes
            + self.xyz_ref.nbytes
        )
        max_res_bytes = 512 * 1024 * 1024
        if ref_bytes > max_res_bytes:
            return None
        if self._effective_free_vram(dev) < int(2.5 * ref_bytes):
            return None
        try:
            return _GpuRefTensors(
                z_ref=torch.from_numpy(self.z_ref).to(dev, dtype=torch.float32),
                field_ids=torch.from_numpy(self.field_ids).to(dev),
                prog=torch.from_numpy(prog_arr).to(dev),
                xyz_ref=torch.from_numpy(self.xyz_ref).to(dev, dtype=torch.float64),
            )
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            return None

    def _gather_gpu_pool_block(
        self,
        p_blk: Ints,
        dev: torch.device,
        gpu_ref: _GpuRefTensors | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if gpu_ref is not None:
            p_idx = torch.from_numpy(p_blk).to(dev, dtype=torch.long)
            return (
                gpu_ref.z_ref[p_idx],
                gpu_ref.field_ids[p_idx],
                gpu_ref.prog[p_idx],
                gpu_ref.xyz_ref[p_idx],
            )
        prog_cpu = self._prog_int_array()
        return (
            torch.from_numpy(self.z_ref[p_blk]).to(dev, dtype=torch.float32),
            torch.from_numpy(self.field_ids[p_blk]).to(dev),
            torch.from_numpy(prog_cpu[p_blk]).to(dev),
            torch.from_numpy(self.xyz_ref[p_blk]).to(dev, dtype=torch.float64),
        )

    def _run_gpu_pool_slice(
        self,
        p_blk: Ints,
        zq_blk: Float32s,
        *,
        dev: torch.device,
        gpu_ref: _GpuRefTensors | None,
        params: tuple[int, str],
    ) -> Floats:
        take, metric = params
        zq_t = torch.from_numpy(zq_blk).to(dev, dtype=torch.float32)
        zp_t, f_p, prog_p, xyz_p = self._gather_gpu_pool_block(p_blk, dev, gpu_ref)
        d_q, dmat = self._gpu_pool_dists(zp_t, zq_t, metric=metric)
        dmat = dmat.masked_fill(self._gpu_pool_excl(f_p, prog_p, xyz_p), float("inf"))
        return self._gpu_pool_zscores(d_q, dmat, take=take, n_pool=p_blk.shape[1])

    def _initial_gpu_batch_sz(self, dev: torch.device, *, n_pool: int, dim: int) -> int:
        bytes_per_row = max(n_pool * dim * 4 * 3 + n_pool * n_pool * 8 * 3, 1024 * 1024)
        free_b = self._effective_free_vram(dev)
        if free_b <= 0:
            return COHORT_GPU_BATCH
        return max(1, min(COHORT_GPU_BATCH, int(0.45 * free_b // bytes_per_row)))

    @torch.inference_mode()
    def _score_pools_gpu(
        self,
        pools: Ints,
        zq_sub: Float32s,
        *,
        take: int,
        metric: str,
        gpu_ref: _GpuRefTensors | None = None,
    ) -> Floats:
        """Score fixed-width `(N, C)` cohort pools on CUDA with OOM step-down."""
        out = np.full(len(pools), np.nan, dtype=np.float64)
        dev = torch.device("cuda", torch.cuda.current_device())
        owned_ref = gpu_ref is None
        active_ref = self._try_pin_gpu_ref(dev) if owned_ref else gpu_ref
        batch_sz = self._initial_gpu_batch_sz(
            dev, n_pool=pools.shape[1], dim=zq_sub.shape[1]
        )
        try:
            with cuda_exact_fp32_matmul():
                st = 0
                while st < len(pools):
                    ed = min(len(pools), st + batch_sz)
                    try:
                        out[st:ed] = self._run_gpu_pool_slice(
                            pools[st:ed],
                            zq_sub[st:ed],
                            dev=dev,
                            gpu_ref=active_ref,
                            params=(take, metric),
                        )
                    except torch.OutOfMemoryError:
                        oom = True
                    else:
                        oom = False
                    if oom:
                        # Release GPU cache outside the except frame so locals clear.
                        active_ref = None if owned_ref else active_ref
                        torch.cuda.empty_cache()
                        if batch_sz > 1:
                            batch_sz = max(1, batch_sz // 2)
                            continue
                        for row in range(st, ed):
                            out[row] = self._score_one_cohort_row(
                                pools[row], zq_sub[row], take=take, metric=metric
                            )
                    st = ed
        finally:
            if owned_ref:
                del active_ref
        return out

    def _collect_chunk_pools(
        self,
        zq_chunk: Float32s,
        batch_info: _ProgNeighborsBatch,
        *,
        cohort: int,
        k: int,
        metric: str,
    ) -> tuple[Floats, Floats, list[tuple[int, Ints]]]:
        chunk_out = np.full(len(zq_chunk), np.nan, dtype=np.float64)
        u_dist_out = np.full(len(zq_chunk), np.nan, dtype=np.float64)
        fin_q = np.all(np.isfinite(zq_chunk), axis=1)
        full_items: list[tuple[int, Ints]] = []
        for i in range(len(zq_chunk)):
            q_prog = batch_info.q_progs[i]
            if not self._has_cross_program_pairs(q_prog):
                continue
            pool, u_med = self._merge_prog_pool(
                i,
                batch_info.batches,
                _QueryPoint(
                    batch_info.uq_std[i],
                    batch_info.xyz_q[i],
                    int(batch_info.q_fields[i]),
                    q_prog,
                ),
                cohort=cohort,
            )
            if len(pool) == 0:
                continue
            u_dist_out[i] = u_med
            if not bool(fin_q[i]):
                continue
            if len(pool) == cohort and cohort >= 2:  # noqa: PLR2004 Fixed-width batch.
                full_items.append((i, pool))
            else:
                chunk_out[i] = self._score_one_cohort_row(
                    pool, zq_chunk[i], take=min(k, len(pool)), metric=metric
                )
        return chunk_out, u_dist_out, full_items

    def _score_cohort_chunk(
        self,
        zq_chunk: Float32s,
        q_meta: ReferenceMetadata,
        sl: slice,
        *,
        params: tuple[int, int, str],
        gpu_ref: _GpuRefTensors | None = None,
    ) -> tuple[Floats, Floats]:
        cohort, k, metric = params
        batch_info = self._batch_prog_neighbors(q_meta, cap=max(cohort // 2, 1), sl=sl)
        chunk_out, u_dist_out, full_items = self._collect_chunk_pools(
            zq_chunk, batch_info, cohort=cohort, k=k, metric=metric
        )
        if full_items:
            take_c = min(k, cohort)
            if torch.cuda.is_available() and len(full_items) >= 8:  # noqa: PLR2004 Amortize CUDA launch.
                idx_arr = np.asarray([r for r, _ in full_items], dtype=np.intp)
                chunk_out[idx_arr] = self._score_pools_gpu(
                    np.stack([p for _, p in full_items], axis=0),
                    zq_chunk[idx_arr],
                    take=take_c,
                    metric=metric,
                    gpu_ref=gpu_ref,
                )
            else:
                for row, pool in full_items:
                    chunk_out[row] = self._score_one_cohort_row(
                        pool, zq_chunk[row], take=take_c, metric=metric
                    )
        return chunk_out, u_dist_out

    def query_cohort_ood(  # noqa: PLR0913 Query options are keyword-only.
        self,
        z_query: npt.NDArray[np.floating[Any]],
        q_meta: ReferenceMetadata,
        *,
        cohort: int = 200,
        k: int = 15,
        chunk_size: int = DEFAULT_COV_CHUNK,
        metric: str = "cosine",
        return_u_dist: bool = False,
    ) -> Floats | tuple[Floats, Floats]:
        """Compute LOO-calibrated cross-program, sky-excluded cohort OOD z-scores."""
        zq = np.asarray(z_query, dtype=np.float32)
        _validate_meta_len(q_meta, len(zq))
        if metric == "cosine" and not self.unit_norm:
            msg = "metric='cosine' requires DeconfoundedReferenceIndex(unit_norm=True)."
            raise ValueError(msg)
        self._require_query_program_ids(q_meta)
        if len(zq) == 0:
            empty = np.zeros(0, dtype=np.float64)
            return (empty, empty.copy()) if return_u_dist else empty
        if len(self.z_ref) == 0:
            nans = np.full(len(zq), np.nan, dtype=np.float64)
            return (nans, nans.copy()) if return_u_dist else nans
        if self.unit_norm:
            zq = _unit_rows(zq, dtype=np.float32)
        out = np.full(len(zq), np.nan, dtype=np.float64)
        u_dist = np.full(len(zq), np.nan, dtype=np.float64)
        step = max(1, chunk_size)
        gpu_ref: _GpuRefTensors | None = None
        if torch.cuda.is_available() and len(zq) >= 8:  # noqa: PLR2004 Amortize GPU pin.
            gpu_ref = self._try_pin_gpu_ref(
                torch.device("cuda", torch.cuda.current_device())
            )
        try:
            for start in range(0, len(zq), step):
                stop = min(start + step, len(zq))
                out[start:stop], u_dist[start:stop] = self._score_cohort_chunk(
                    zq[start:stop],
                    q_meta,
                    slice(start, stop),
                    params=(cohort, k, metric),
                    gpu_ref=gpu_ref,
                )
        finally:
            del gpu_ref
        return (out, u_dist) if return_u_dist else out


class MidPCResidualModel:
    """Model shrinkage-whitened mid-spectrum PC residuals in reusable O(D^2) memory."""

    def __init__(
        self,
        *,
        pc_lo: int = 64,
        pc_hi: int = 512,
        shrink: float = 0.05,
        chunk_size: int = DEFAULT_COV_CHUNK,
    ) -> None:
        self.pc_lo = pc_lo
        self.pc_hi = pc_hi
        self.shrink = shrink
        self.chunk_size = chunk_size
        self.mu: Floats | None = None
        self.vecs: Floats | None = None
        self.lam: Floats | None = None

    def fit(self, z_ref: npt.NDArray[np.floating[Any]]) -> MidPCResidualModel:
        """Estimate the mid-PC subspace and shrunk eigenvalues by chunked covariance."""
        xr = np.asarray(z_ref)
        n_ref, dim = xr.shape
        mu = _chunked_mean(xr, chunk_size=self.chunk_size)
        self.mu = mu
        max_rank = min(max(n_ref - 1, 0), dim)
        lo = min(self.pc_lo, max_rank)
        hi = min(self.pc_hi, max_rank)
        if hi <= lo:
            self.vecs = np.zeros((dim, 0), dtype=np.float64)
            self.lam = np.zeros(0, dtype=np.float64)
            return self
        cov = _chunked_cov(xr, mu, chunk_size=self.chunk_size, ddof=1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        var_mid = np.maximum(eigvals[::-1][lo:hi], 0.0)
        self.lam = (1.0 - self.shrink) * var_mid + self.shrink * float(np.mean(var_mid))
        self.vecs = eigvecs[:, ::-1][:, lo:hi].copy()
        return self

    def score(self, z_query: npt.NDArray[np.floating[Any]]) -> Floats:
        """Score query vectors against the fitted mid-PC residual subspace."""
        if self.mu is None or self.vecs is None or self.lam is None:
            msg = "MidPCResidualModel must be fitted before calling score()."
            raise RuntimeError(msg)
        arr = np.asarray(z_query)
        zq = arr[None, :] if (arr.ndim == 1 and arr.size > 0) else arr
        n_q = len(zq)
        if self.vecs.shape[1] == 0 or n_q == 0:
            return np.zeros(n_q, dtype=np.float64)
        inv_lam = 1.0 / np.maximum(self.lam, ENERGY_ZERO_TOL)
        out = np.empty(n_q, dtype=np.float64)
        for start in range(0, n_q, self.chunk_size):
            end = min(start + self.chunk_size, n_q)
            blk = np.asarray(zq[start:end], dtype=np.float64) - self.mu[None, :]
            proj = blk @ self.vecs
            out[start:end] = np.sqrt(np.mean((proj**2) * inv_lam[None, :], axis=1))
        return out


def shrinkage_mid_pc_residual(
    z_ref: npt.NDArray[np.floating[Any]],
    z_query: npt.NDArray[np.floating[Any]],
    *,
    pc_lo: int = 64,
    pc_hi: int = 512,
    shrink: float = 0.05,
) -> Floats:
    """Compute shrinkage-whitened Mahalanobis residuals r_perp on mid-spectrum PCs."""
    return (
        MidPCResidualModel(pc_lo=pc_lo, pc_hi=pc_hi, shrink=shrink)
        .fit(z_ref)
        .score(z_query)
    )


def _make_oof_splits(
    m_feat: Floats,
    sed2: Floats,
    *,
    n_splits: int,
    seed: int,
    groups: npt.NDArray[Any] | None,
) -> list[tuple[Ints, Ints]]:
    if groups is not None:
        grp = np.asarray(groups)
        n_groups = len(np.unique(grp))
        if n_groups >= 2:  # noqa: PLR2004 GroupKFold needs at least 2 groups.
            n_sp = min(n_splits, n_groups)
            splitter = GroupKFold(n_splits=n_sp)
            return [
                (np.asarray(tr, np.intp), np.asarray(va, np.intp))
                for tr, va in splitter.split(m_feat, sed2, grp)
            ]
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [
        (np.asarray(tr, np.intp), np.asarray(va, np.intp))
        for tr, va in kf.split(m_feat)
    ]


def _robust_tension_scores(diff: Floats, sed2: Floats) -> Floats:
    scale = np.maximum(np.std(sed2, axis=0), SCALE_ZERO_TOL)
    resid = np.linalg.norm(diff / scale[None, :], axis=1)
    med, mad = _mad_loc_scale(resid)
    return np.asarray((resid - med) / mad, dtype=np.float64)


@dataclass(frozen=True)
class _TensionModel:
    """Hold one fitted MLP with its input and target standardisation."""

    mlp: Any
    x_mu: Floats
    x_sd: Floats
    y_mu: Floats
    y_sd: Floats

    def predict(self, x: Floats) -> Floats:
        """Predict photometry in the original target units."""
        pred = np.asarray(
            self.mlp.predict((x - self.x_mu) / self.x_sd), dtype=np.float64
        )
        pred_2d = pred[:, None] if pred.ndim == 1 else pred
        return np.asarray(pred_2d * self.y_sd + self.y_mu, dtype=np.float64)


@dataclass(frozen=True)
class _TensionCalibration:
    """Hold the reference residual scales that make query scores out of sample."""

    model: _TensionModel
    cols: Ints
    x_q01: Floats
    x_q99: Floats
    y_med: Floats
    res_med: Floats
    res_scale: Floats
    corr: Floats
    norm_med: float
    norm_mad: float


def _residual_corr(r_std: Floats) -> Floats:
    n_cols = r_std.shape[1]
    if n_cols <= 1 or len(r_std) < 2:  # noqa: PLR2004 Correlation requires >= 2 rows and columns.
        return np.eye(n_cols, dtype=np.float64)
    clipped = np.clip(r_std, -10.0, 10.0)
    raw = np.atleast_2d(np.corrcoef(clipped, rowvar=False))
    corr = np.where(np.isfinite(raw), np.clip(raw, -1.0, 1.0), 0.0)
    np.fill_diagonal(corr, 1.0)
    return np.asarray(corr, dtype=np.float64)


def _wh_chi2_z(resid: Floats, *, corr: Floats | None = None) -> Floats:
    """Return Satterthwaite Wilson-Hilferty chi-square z-scores over finite bins."""
    seen = np.isfinite(resid)
    cnt = np.sum(seen, axis=1)
    k = np.maximum(cnt, 1).astype(np.float64)
    sq = np.sum(np.where(seen, resid, 0.0) ** 2, axis=1)
    # Use Satterthwaite effective dof so correlated colours (e.g. shared F444W
    # anchor) do not over-correct 1- or 2-colour rows relative to complete rows.
    if corr is None:
        nu = k
    else:
        sf = seen.astype(np.float64)
        denom = np.einsum("ni,ij,nj->n", sf, corr**2, sf)
        nu = np.where(cnt > 0, (k**2) / np.maximum(denom, 1.0), 1.0)
    t = 2.0 / (9.0 * nu)
    z = (np.cbrt(sq / k) - (1.0 - t)) / np.sqrt(t)
    return np.asarray(np.where(cnt > 0, z, np.nan), dtype=np.float64)


def _column_matrix(x: npt.NDArray[np.floating[Any]]) -> Floats:
    arr = np.asarray(x, dtype=np.float64)
    return arr[:, None] if arr.ndim == 1 else arr


def complete_sed_subset(sed2: Floats) -> tuple[Ints, Bools]:
    """Return well-covered photometry bins and the rows that are complete in them."""
    seen = np.isfinite(sed2)
    cols = np.flatnonzero(np.sum(seen, axis=0) >= MIN_SED_COVERAGE * len(sed2))
    rows = np.all(seen[:, cols], axis=1) & (len(cols) > 0)
    return np.asarray(cols, dtype=np.intp), np.asarray(rows, dtype=np.bool_)


def _calibrate_tension(
    model: _TensionModel,
    diff: Floats,
    cols: Ints,
    *,
    x_fit: Floats,
    y_fit: Floats,
) -> _TensionCalibration:
    res_med = np.median(diff, axis=0)
    res_scale = np.maximum(
        1.4826 * np.median(np.abs(diff - res_med), axis=0), SCALE_ZERO_TOL
    )
    r_std = (diff - res_med) / res_scale
    corr = _residual_corr(r_std)
    norms = _wh_chi2_z(r_std, corr=corr)
    norm_med, norm_mad = _mad_loc_scale(norms)
    return _TensionCalibration(
        model=model,
        cols=cols,
        x_q01=np.quantile(x_fit, 0.01, axis=0),
        x_q99=np.quantile(x_fit, 0.99, axis=0),
        y_med=np.median(y_fit, axis=0),
        res_med=res_med,
        res_scale=res_scale,
        corr=corr,
        norm_med=norm_med,
        norm_mad=norm_mad,
    )


class NonCircularTensionMLP:
    """Predict measured photometry from achromatic morphology with a 5-fold OOF MLP."""

    def __init__(self, *, n_splits: int = 5, seed: int = 42) -> None:
        self.n_splits = n_splits
        self.seed = seed
        self.oof_predict_r2: float = 0.0
        self._calib: _TensionCalibration | None = None

    def _fit_model(self, x_tr: Floats, y_tr: Floats) -> _TensionModel:
        x_mu = np.mean(x_tr, axis=0)
        x_sd = np.maximum(np.std(x_tr, axis=0), SCALE_ZERO_TOL)
        y_mu = np.mean(y_tr, axis=0)
        y_sd = np.maximum(np.std(y_tr, axis=0), SCALE_ZERO_TOL)
        y_fit = (y_tr - y_mu) / y_sd
        target = y_fit[:, 0] if y_fit.shape[1] == 1 else y_fit
        mlp = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            early_stopping=len(x_tr) >= MIN_EARLY_STOP_TRAIN,
            random_state=self.seed,
        ).fit((x_tr - x_mu) / x_sd, target)
        return _TensionModel(mlp=mlp, x_mu=x_mu, x_sd=x_sd, y_mu=y_mu, y_sd=y_sd)

    def _oof_residuals(
        self, m_feat: Floats, sed2: Floats, groups: npt.NDArray[Any] | None
    ) -> Floats:
        splits = _make_oof_splits(
            m_feat, sed2, n_splits=self.n_splits, seed=self.seed, groups=groups
        )
        oof_pred = np.zeros_like(sed2)
        for tr, va in splits:
            oof_pred[va] = self._fit_model(m_feat[tr], sed2[tr]).predict(m_feat[va])
        ss_res = float(np.sum((sed2 - oof_pred) ** 2))
        ss_tot = max(
            float(np.sum((sed2 - np.mean(sed2, axis=0)) ** 2)), ENERGY_ZERO_TOL
        )
        self.oof_predict_r2 = max(0.0, 1.0 - ss_res / ss_tot)
        return np.asarray(sed2 - oof_pred, dtype=np.float64)

    def fit(
        self,
        m_achromatic: npt.NDArray[np.floating[Any]],
        sed_measured: npt.NDArray[np.floating[Any]],
        *,
        groups: npt.NDArray[Any] | None = None,
    ) -> NonCircularTensionMLP:
        """Fit on reference rows only, where a NaN photometry bin means unobserved.

        Bins measured in under half of the reference rows are dropped, and the
        residual scales come from out-of-fold predictions so that `score` is not
        calibrated on residuals the network has already memorised.

        Returns:
            The fitted model.

        Raises:
            ValueError: If fewer than `n_splits` rows have complete photometry.
        """
        sed2 = _column_matrix(sed_measured)
        ma = np.asarray(m_achromatic, dtype=np.float64)
        cols, sed_rows = complete_sed_subset(sed2)
        rows = sed_rows & np.all(np.isfinite(ma), axis=1)
        n_fit = int(np.sum(rows))
        if n_fit < self.n_splits:
            msg = f"Only {n_fit} complete rows for {self.n_splits} tension folds."
            raise ValueError(msg)
        x_fit = ma[rows]
        y_fit = sed2[rows][:, cols]
        grp = None if groups is None else np.asarray(groups)[rows]
        if grp is not None and len(np.unique(grp)) < 2:  # noqa: PLR2004 GroupKFold needs at least 2 groups.
            grp = None
        diff = self._oof_residuals(x_fit, y_fit, grp)
        self._calib = _calibrate_tension(
            self._fit_model(x_fit, y_fit), diff, cols, x_fit=x_fit, y_fit=y_fit
        )
        return self

    def _require_calib(self, caller: str) -> _TensionCalibration:
        cal = self._calib
        if cal is None:
            msg = f"NonCircularTensionMLP must be fitted before {caller}."
            raise RuntimeError(msg)
        return cal

    @staticmethod
    def _predict_clamped(cal: _TensionCalibration, ma: Floats) -> Floats:
        out = np.full((len(ma), len(cal.cols)), np.nan, dtype=np.float64)
        if len(ma) == 0 or len(cal.cols) == 0:
            return out
        fin = np.all(np.isfinite(ma), axis=1)
        if np.any(fin):
            out[fin] = cal.model.predict(np.clip(ma[fin], cal.x_q01, cal.x_q99))
        return out

    @property
    def target_median(self) -> Floats:
        """Return training target medians in original units for fitted columns."""
        return self._require_calib("reading target_median").y_med

    def predict(self, m_achromatic: npt.NDArray[np.floating[Any]]) -> Floats:
        """Predict reference SED columns from achromatic morphology."""
        cal = self._require_calib("calling predict()")
        return self._predict_clamped(cal, np.asarray(m_achromatic, dtype=np.float64))

    def score(
        self,
        m_achromatic: npt.NDArray[np.floating[Any]],
        sed_measured: npt.NDArray[np.floating[Any]],
    ) -> Floats:
        """Score unseen rows in reference MAD units, or NaN without photometry."""
        cal = self._require_calib("calling score()")
        ma = np.asarray(m_achromatic, dtype=np.float64)
        sed2 = _column_matrix(sed_measured)
        if len(ma) == 0:
            return np.zeros(0, dtype=np.float64)
        diff = sed2[:, cal.cols] - self._predict_clamped(cal, ma)
        norms = _wh_chi2_z((diff - cal.res_med) / cal.res_scale, corr=cal.corr)
        return np.asarray((norms - cal.norm_med) / cal.norm_mad, dtype=np.float64)

    def score_signed(
        self,
        m_achromatic: npt.NDArray[np.floating[Any]],
        sed_measured: npt.NDArray[np.floating[Any]],
        *,
        use_median_mask: npt.NDArray[np.bool_] | None = None,
    ) -> Floats:
        """Score single-column signed residuals in reference MAD units."""
        cal = self._require_calib("calling score_signed()")
        ma = np.asarray(m_achromatic, dtype=np.float64)
        sed2 = _column_matrix(sed_measured)
        if len(ma) == 0 or len(cal.cols) == 0:
            return np.zeros(len(ma), dtype=np.float64)
        if len(cal.cols) != 1:
            msg = f"score_signed requires 1 fitted column, got {len(cal.cols)}."
            raise ValueError(msg)
        col = int(cal.cols[0])
        pred = self._predict_clamped(cal, ma)[:, 0]
        if use_median_mask is not None:
            pred = np.where(
                np.asarray(use_median_mask, dtype=np.bool_), cal.y_med[0], pred
            )
        val = sed2[:, col]
        ok = np.isfinite(val) & np.isfinite(pred)
        safe_val = np.where(ok, val, 0.0)
        safe_pred = np.where(ok, pred, 0.0)
        out = ((safe_val - safe_pred) - cal.res_med[0]) / cal.res_scale[0]
        return np.asarray(np.where(ok, out, np.nan), dtype=np.float64)

    def fit_score(
        self,
        m_achromatic: npt.NDArray[np.floating[Any]],
        sed_measured: npt.NDArray[np.floating[Any]],
        *,
        groups: npt.NDArray[Any] | None = None,
    ) -> Floats:
        """Predict OOF measured photometry strictly from achromatic morphology."""
        ma = np.asarray(m_achromatic, dtype=np.float64)
        sed2 = _column_matrix(sed_measured)
        fin = np.all(np.isfinite(ma), axis=1) & np.all(np.isfinite(sed2), axis=1)
        if bool(fin.all()):
            return _robust_tension_scores(self._oof_residuals(ma, sed2, groups), sed2)
        out = np.full(len(ma), np.nan, dtype=np.float64)
        if int(np.sum(fin)) < self.n_splits:
            return out
        grp = None if groups is None else np.asarray(groups)[fin]
        if grp is not None and len(np.unique(grp)) < 2:  # noqa: PLR2004 GroupKFold needs at least 2 groups.
            grp = None
        out[fin] = _robust_tension_scores(
            self._oof_residuals(ma[fin], sed2[fin], grp), sed2[fin]
        )
        return out


def artifact_gated_disagreement(
    s_disagree: npt.NDArray[np.floating[Any]],
    rho_art: npt.NDArray[np.floating[Any]],
    *,
    rho_cap: float = GESTALT_ART_GATE,
) -> Floats:
    """Zero Gestalt disagreement on high-artefact-energy rows with rho_art >= 0.15."""
    sd = np.asarray(s_disagree, dtype=np.float64)
    ra = np.asarray(rho_art, dtype=np.float64)
    return np.where(ra < rho_cap, sd, 0.0)


class NuisanceRidgeResidualizer:
    """Mean-centred, quantile-clamped Ridge residualiser with outlier channel cap."""

    def __init__(self, *, alpha: float = 10.0) -> None:
        self.alpha = alpha
        self.u_med: Floats | None = None
        self.u_scale: Floats | None = None
        self.u_lo: Floats | None = None
        self.u_hi: Floats | None = None
        self.u_mean: Floats | None = None
        self.z_mean: Floats | None = None
        self.w_ridge: Floats | None = None
        self.ch_rescale: Floats | None = None

    def _std_u(self, u_obs: npt.NDArray[np.floating[Any]]) -> Floats:
        params = (self.u_med, self.u_scale, self.u_lo, self.u_hi, self.u_mean)
        if any(p is None for p in params):
            msg = "NuisanceRidgeResidualizer must be fitted before _std_u()."
            raise RuntimeError(msg)
        u_med = cast("Floats", self.u_med)
        u_scale = cast("Floats", self.u_scale)
        u_lo = cast("Floats", self.u_lo)
        u_hi = cast("Floats", self.u_hi)
        u_mean = cast("Floats", self.u_mean)
        uc, _ = _sanitize_covariates(u_obs, u_med)
        us = np.clip((uc - u_med[None, :]) / u_scale[None, :], u_lo, u_hi)
        return np.asarray(us - u_mean[None, :], dtype=np.float64)

    def _fit_u_cent(self, u_ref: npt.NDArray[np.floating[Any]]) -> Floats:
        uc, u_med, u_scale = _fit_robust_scaler(u_ref)
        u_raw = (uc - u_med[None, :]) / u_scale[None, :]
        u_lo = np.quantile(u_raw, 0.01, axis=0)
        u_hi = np.quantile(u_raw, 0.99, axis=0)
        # Exempt binary indicators (e.g. rare has_miri) from [q01, q99] collapse.
        for col in range(u_raw.shape[1]):
            uniq = np.unique(u_raw[:, col])
            if len(uniq) <= 2:  # noqa: PLR2004 Binary covariate indicator.
                u_lo[col], u_hi[col] = float(uniq[0]), float(uniq[-1])
        u_c = np.clip(u_raw, u_lo, u_hi)
        u_mean = np.mean(u_c, axis=0)
        self.u_med, self.u_scale = u_med, u_scale
        self.u_lo, self.u_hi, self.u_mean = u_lo, u_hi, u_mean
        return np.asarray(u_c - u_mean[None, :], dtype=np.float64)

    @staticmethod
    def _iter_valid_blocks(
        z_ref: npt.NDArray[np.floating[Any]],
        u_cent: Floats,
        row_mask: Bools | None,
    ) -> Iterator[tuple[Floats, Floats]]:
        u_pos = 0
        for st in range(0, len(z_ref), DEFAULT_COV_CHUNK):
            ed = min(len(z_ref), st + DEFAULT_COV_CHUNK)
            raw = z_ref[st:ed]
            if row_mask is not None:
                m = row_mask[st:ed]
                if not np.any(m):
                    continue
                raw = raw[m]
            u_blk = u_cent[u_pos : u_pos + len(raw)]
            u_pos += len(raw)
            yield np.asarray(raw, dtype=np.float64), u_blk

    @classmethod
    def _chunked_channel_rescale(
        cls,
        z_ref: npt.NDArray[np.floating[Any]],
        u_cent: Floats,
        *,
        z_mean: Floats,
        w_ridge: Floats,
        row_mask: Bools | None = None,
    ) -> Floats:
        res_sum = np.zeros(z_ref.shape[1], dtype=np.float64)
        res_sq = np.zeros(z_ref.shape[1], dtype=np.float64)
        n_used = 0
        for raw, u_blk in cls._iter_valid_blocks(z_ref, u_cent, row_mask):
            rb = (raw - z_mean[None, :]) - u_blk @ w_ridge
            res_sum += np.sum(rb, axis=0)
            res_sq += np.sum(rb * rb, axis=0)
            n_used += len(raw)
        r_mean = res_sum / max(n_used, 1)
        ch_sd = np.maximum(
            np.sqrt(np.maximum(res_sq / max(n_used, 1) - r_mean * r_mean, 0.0)),
            SCALE_ZERO_TOL,
        )
        cap = OUTLIER_CHANNEL_MULT * float(np.median(ch_sd))
        return np.asarray(np.where(ch_sd > cap, cap / ch_sd, 1.0), dtype=np.float64)

    def fit(
        self,
        z_ref: npt.NDArray[np.floating[Any]],
        u_ref: npt.NDArray[np.floating[Any]],
    ) -> NuisanceRidgeResidualizer:
        """Fit centred, [q01, q99]-clamped nuisance Ridge and outlier channel cap."""
        fin_mask = _finite_row_mask(z_ref)
        row_mask = None if bool(fin_mask.all()) else fin_mask
        u_fit = u_ref if row_mask is None else u_ref[fin_mask]
        if len(u_fit) == 0:
            msg = "NuisanceRidgeResidualizer requires at least 1 finite reference row."
            raise ValueError(msg)
        u_cent = self._fit_u_cent(u_fit)
        z_mean = _chunked_mean(z_ref, chunk_size=DEFAULT_COV_CHUNK, row_mask=row_mask)
        utz = np.zeros((u_cent.shape[1], z_ref.shape[1]), dtype=np.float64)
        for raw, u_blk in self._iter_valid_blocks(z_ref, u_cent, row_mask):
            utz += u_blk.T @ (raw - z_mean[None, :])
        w_ridge = np.linalg.solve(
            u_cent.T @ u_cent + self.alpha * np.eye(u_cent.shape[1]), utz
        )
        self.z_mean = z_mean
        self.w_ridge = w_ridge
        self.ch_rescale = self._chunked_channel_rescale(
            z_ref, u_cent, z_mean=z_mean, w_ridge=w_ridge, row_mask=row_mask
        )
        return self

    def transform(
        self,
        z: npt.NDArray[np.floating[Any]],
        u_obs: npt.NDArray[np.floating[Any]],
    ) -> Float32s:
        """Return nuisance-residualised, channel-capped embeddings."""
        if self.w_ridge is None or self.z_mean is None or self.ch_rescale is None:
            msg = "NuisanceRidgeResidualizer must be fitted before transform()."
            raise RuntimeError(msg)
        u_cent = self._std_u(u_obs)
        n, p = z.shape
        out = np.empty((n, p), dtype=np.float32)
        for st in range(0, n, DEFAULT_COV_CHUNK):
            ed = min(n, st + DEFAULT_COV_CHUNK)
            raw = np.asarray(z[st:ed], dtype=np.float64)
            fin = np.all(np.isfinite(raw), axis=1)
            if bool(fin.all()):
                res = (raw - self.z_mean[None, :]) - u_cent[st:ed] @ self.w_ridge
                out[st:ed] = np.clip(
                    res * self.ch_rescale[None, :], -RIDGE_Z_CLIP, RIDGE_Z_CLIP
                ).astype(np.float32)
            else:
                blk = np.full((ed - st, p), np.nan, dtype=np.float32)
                if np.any(fin):
                    res = (raw[fin] - self.z_mean[None, :]) - u_cent[st:ed][
                        fin
                    ] @ self.w_ridge
                    blk[fin] = np.clip(
                        res * self.ch_rescale[None, :], -RIDGE_Z_CLIP, RIDGE_Z_CLIP
                    ).astype(np.float32)
                out[st:ed] = blk
        return out


class OASMahalanobisModel:
    """Score full-spectrum OAS-shrunk Mahalanobis distance with optional unit norm."""

    def __init__(
        self, *, chunk_size: int = DEFAULT_COV_CHUNK, unit_norm: bool = False
    ) -> None:
        self.chunk_size = chunk_size
        self.unit_norm = unit_norm
        self.mu: Floats | None = None
        self.vecs: Floats | None = None
        self.inv_lam: Floats | None = None
        self.alpha_oas: float = OAS_MIN_ALPHA

    def _prep_block(self, blk: npt.NDArray[np.floating[Any]]) -> Floats:
        if not self.unit_norm:
            return np.asarray(blk, dtype=np.float64)
        return cast("Floats", _unit_rows(blk, dtype=np.float64))

    def fit(self, z_ref: npt.NDArray[np.floating[Any]]) -> OASMahalanobisModel:
        """Estimate chunked covariance and closed-form OAS shrinkage in [1e-3, 1]."""
        fin_mask = _finite_row_mask(z_ref, chunk_size=self.chunk_size)
        row_mask = None if bool(fin_mask.all()) else fin_mask
        n = len(z_ref) if row_mask is None else int(np.sum(fin_mask))
        p = z_ref.shape[1]
        if n == 0:
            msg = "OASMahalanobisModel requires at least 1 finite reference row."
            raise ValueError(msg)
        self.mu = _chunked_mean(
            z_ref, chunk_size=self.chunk_size, prep=self._prep_block, row_mask=row_mask
        )
        cov = _chunked_cov(
            z_ref,
            self.mu,
            chunk_size=self.chunk_size,
            ddof=0,
            prep=self._prep_block,
            row_mask=row_mask,
        )
        tr_s, tr_s2 = float(np.trace(cov)), float(np.sum(cov * cov))
        num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
        den = (n + 1.0 - 2.0 / p) * (tr_s2 - (tr_s * tr_s) / p)
        self.alpha_oas = float(
            np.clip(num / max(den, ENERGY_ZERO_TOL), OAS_MIN_ALPHA, 1.0)
        )
        vals, self.vecs = np.linalg.eigh(
            (1.0 - self.alpha_oas) * cov + self.alpha_oas * (tr_s / p) * np.eye(p)
        )
        self.inv_lam = 1.0 / np.maximum(vals, ENERGY_ZERO_TOL)
        return self

    def score(self, z_query: npt.NDArray[np.floating[Any]]) -> Floats:
        """Return sqrt Mahalanobis distance / sqrt(D) for query vectors."""
        if self.mu is None or self.vecs is None or self.inv_lam is None:
            msg = "OASMahalanobisModel must be fitted before score()."
            raise RuntimeError(msg)
        n, dim = z_query.shape
        out = np.empty(n, dtype=np.float64)
        for st in range(0, n, self.chunk_size):
            ed = min(n, st + self.chunk_size)
            blk = self._prep_block(z_query[st:ed])
            fin = np.all(np.isfinite(blk), axis=1)
            if bool(fin.all()):
                proj = (blk - self.mu[None, :]) @ self.vecs
                out[st:ed] = np.sqrt(
                    np.maximum(
                        np.sum((proj * proj) * self.inv_lam[None, :], axis=1), 0.0
                    )
                    / max(dim, 1)
                )
            else:
                res = np.full(ed - st, np.nan, dtype=np.float64)
                if np.any(fin):
                    proj = (blk[fin] - self.mu[None, :]) @ self.vecs
                    res[fin] = np.sqrt(
                        np.maximum(
                            np.sum((proj * proj) * self.inv_lam[None, :], axis=1), 0.0
                        )
                        / max(dim, 1)
                    )
                out[st:ed] = res
        return out


class PhysicalArtifactVeto:
    """Quarantine-only physical L2 Logistic veto with LSO refit and prior shift."""

    def __init__(self, *, c_reg: float = VETO_DEFAULT_C, tau_quar: float = 0.5) -> None:
        self.c_reg = c_reg
        self.tau_quar = tau_quar
        self.x_med: Floats | None = None
        self.x_scale: Floats | None = None
        self.coef: Floats | None = None
        self.intercept: float = 0.0
        self.prior_shift: float = 0.0
        self.lso_radius_arcsec: float | None = None
        self.blind_manifest_sha256: str | None = None

    def _standardize(self, x: npt.NDArray[np.floating[Any]]) -> Floats:
        if self.x_med is None or self.x_scale is None:
            msg = "PhysicalArtifactVeto must be fitted before _standardize()."
            raise RuntimeError(msg)
        xc, _ = _sanitize_covariates(x, self.x_med)
        return np.clip((xc - self.x_med[None, :]) / self.x_scale[None, :], -10.0, 10.0)

    def fit(
        self,
        x_phys: npt.NDArray[np.floating[Any]],
        y_art: npt.NDArray[np.bool_],
        *,
        pi_tail: float | None = None,
    ) -> PhysicalArtifactVeto:
        """Fit physical L2 Logistic veto and optional Bayes tail-prior recalibration."""
        xc, self.x_med, self.x_scale = _fit_robust_scaler(x_phys)
        xs = self._standardize(xc)
        y = np.asarray(y_art, dtype=np.int64)
        clf = LogisticRegression(
            C=self.c_reg,  # pyright: ignore[reportArgumentType]
            max_iter=500,
            class_weight="balanced",
            random_state=42,
        ).fit(xs, y)
        self.coef = np.asarray(clf.coef_[0], dtype=np.float64)
        self.intercept = float(clf.intercept_[0])
        # class_weight="balanced" already centres the base rate at 0.5 (logit 0).
        if pi_tail is not None:
            pt = float(np.clip(pi_tail, 1e-4, 1.0 - 1e-4))
            self.prior_shift = math.log(pt / (1.0 - pt))
        else:
            self.prior_shift = 0.0
        self.lso_radius_arcsec = None
        self.blind_manifest_sha256 = None
        return self

    def fit_leave_survey_out(  # noqa: PLR0913 Explicit sky/exclusion kwargs.
        self,
        x_phys: npt.NDArray[np.floating[Any]],
        y_art: npt.NDArray[np.bool_],
        *,
        label_sky: tuple[Floats, Floats],
        survey_sky: tuple[Floats, Floats],
        radius_arcsec: float = 60.0,
        pi_tail: float | None = None,
    ) -> tuple[PhysicalArtifactVeto, int]:
        """Refit excluding every label row within `radius_arcsec` of scored survey."""
        if not math.isfinite(radius_arcsec) or radius_arcsec < 0.0:
            msg = f"LSO radius_arcsec must be finite and >= 0, got {radius_arcsec}."
            raise ValueError(msg)
        if len(survey_sky[0]) == 0:
            keep = np.ones(len(y_art), dtype=np.bool_)
        else:
            chord = chord_from_arcsec(radius_arcsec)
            dists, _ = cKDTree(sky_xyz(*survey_sky)).query(sky_xyz(*label_sky), k=1)
            keep = np.asarray(dists, dtype=np.float64) > chord
        excluded = int(np.sum(~keep))
        y_keep = np.asarray(y_art[keep], dtype=np.bool_)
        if int(keep.sum()) < 2 or len(np.unique(y_keep)) < 2:  # noqa: PLR2004 Need both classes.
            msg = (
                f"Only {int(keep.sum())} surviving label(s) with "
                f"{len(np.unique(y_keep))} class(es) after LSO exclusion."
            )
            raise ValueError(msg)
        self.fit(x_phys[keep], y_keep, pi_tail=pi_tail)
        self.lso_radius_arcsec = (
            float(radius_arcsec) if len(survey_sky[0]) > 0 else None
        )
        return self, excluded

    def predict_proba(self, x_phys: npt.NDArray[np.floating[Any]]) -> Floats:
        """Return calibrated artefact probability in [0, 1]."""
        if self.coef is None:
            msg = "PhysicalArtifactVeto must be fitted before predict_proba()."
            raise RuntimeError(msg)
        if x_phys.ndim != 2 or x_phys.shape[1] != len(self.coef):  # noqa: PLR2004 2-D feature matrix.
            msg = f"Expected x_phys width {len(self.coef)}, got shape {x_phys.shape}."
            raise ValueError(msg)
        logits = (
            self._standardize(x_phys) @ self.coef + self.intercept + self.prior_shift
        )
        return np.asarray(
            1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))), np.float64
        )

    def calibrate_clean_threshold(
        self,
        x_clean: npt.NDArray[np.floating[Any]],
        *,
        alpha: float = 0.01,
        min_tau: float = 0.20,
    ) -> float:
        """Set Neyman-Pearson quarantine threshold on clean-interior reference rows."""
        if len(x_clean) == 0:
            return self.tau_quar
        q = float(np.quantile(self.predict_proba(x_clean), 1.0 - alpha))
        self.tau_quar = max(float(min_tau), min(q, 0.999))
        return self.tau_quar

    def quarantine_mask(self, x_phys: npt.NDArray[np.floating[Any]]) -> Bools:
        """Return quarantine-only boolean mask (never multiplies anomaly score)."""
        return np.asarray(self.predict_proba(x_phys) >= self.tau_quar, dtype=np.bool_)

    def save(self, path: Path, *, blind_manifest: Path | None = None) -> Path:
        """Save the fitted veto and its blind manifest hash as deterministic JSON."""
        if self.x_med is None or self.x_scale is None or self.coef is None:
            msg = "PhysicalArtifactVeto must be fitted before save()."
            raise RuntimeError(msg)
        if blind_manifest is not None:
            # The hash lets scoring reject a veto fitted for another survey. Importing
            # cloud.file_sha256 for it would be circular through eval_ceiling.
            self.blind_manifest_sha256 = hashlib.sha256(
                blind_manifest.read_bytes()
            ).hexdigest()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "c_reg": float(self.c_reg),
            "tau_quar": float(self.tau_quar),
            "x_med": self.x_med.tolist(),
            "x_scale": self.x_scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": float(self.intercept),
            "prior_shift": float(self.prior_shift),
        }
        if self.lso_radius_arcsec is not None:
            payload["lso_radius_arcsec"] = float(self.lso_radius_arcsec)
        if self.blind_manifest_sha256 is not None:
            payload["blind_manifest_sha256"] = self.blind_manifest_sha256
        with written(path) as tmp:
            tmp.write_text(
                json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
            )
        return path

    @staticmethod
    def _parse_lso_radius(raw: dict[str, Any], path: Path) -> float | None:
        val = raw.get("lso_radius_arcsec")
        if val is None:
            return None
        rad = float(val)
        if not math.isfinite(rad) or rad < 0.0:
            msg = f"Invalid lso_radius_arcsec={val!r} in {path}."
            raise ValueError(msg)
        return rad

    @classmethod
    def load(cls, path: Path) -> PhysicalArtifactVeto:
        """Load a fitted veto model from deterministic JSON with fail-closed checks."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        c_reg, tau_quar = float(raw["c_reg"]), float(raw["tau_quar"])
        intercept, prior_shift = float(raw["intercept"]), float(raw["prior_shift"])
        if not (
            math.isfinite(c_reg)
            and c_reg > 0.0
            and math.isfinite(tau_quar)
            and 0.0 <= tau_quar <= 1.0
            and math.isfinite(intercept)
            and math.isfinite(prior_shift)
        ):
            msg = f"Invalid scalar veto parameter(s) in {path}."
            raise ValueError(msg)
        x_med = np.asarray(raw["x_med"], dtype=np.float64)
        x_scale = np.asarray(raw["x_scale"], dtype=np.float64)
        coef = np.asarray(raw["coef"], dtype=np.float64)
        bad_shape = (
            x_med.ndim != 1
            or x_med.size == 0
            or x_scale.shape != x_med.shape
            or coef.shape != x_med.shape
        )
        bad_vals = not (
            np.all(np.isfinite(x_med))
            and np.all(np.isfinite(x_scale))
            and np.all(x_scale > 0.0)
            and np.all(np.isfinite(coef))
        )
        if bad_shape or bad_vals:
            msg = f"Invalid or non-finite veto array(s) in {path}."
            raise ValueError(msg)
        model = cls(c_reg=c_reg, tau_quar=tau_quar)
        model.x_med, model.x_scale, model.coef = x_med, x_scale, coef
        model.intercept, model.prior_shift = intercept, prior_shift
        model.lso_radius_arcsec = cls._parse_lso_radius(raw, path)
        model.blind_manifest_sha256 = raw.get("blind_manifest_sha256")
        return model


def _sidak_two_sided_z(z_max: Floats, k_act: int) -> Floats:
    """Equalise max two-sided Gaussian z over `k_act` bands via exact Šidák + Mills."""
    z = np.maximum(np.asarray(z_max, dtype=np.float64), 0.0)
    if k_act <= 1:
        return z
    log_k = math.log(float(k_act))
    out = np.zeros_like(z)
    mid = (z > 0.0) & (z <= LOBO_SIDAK_SWITCH_Z)
    if np.any(mid):
        zm = z[mid]
        p_one = np.clip(
            0.5 * (-np.expm1(float(k_act) * np.log1p(-2.0 * norm.sf(zm)))),
            1e-300,
            0.5,
        )
        out[mid] = np.maximum(norm.isf(p_one), 0.0)
    hi = z > LOBO_SIDAK_SWITCH_Z
    if np.any(hi):
        zh = z[hi]
        target = 0.5 * zh * zh + np.log(zh) - log_k
        zs = np.sqrt(np.maximum(zh * zh - 2.0 * log_k, 1.0))
        for _ in range(3):
            f_val = 0.5 * zs * zs + np.log(np.maximum(zs, 1e-6)) - target
            f_der = zs + 1.0 / np.maximum(zs, 1e-6)
            zs = np.maximum(zs - f_val / f_der, 1e-6)
        out[hi] = np.where(target > 0.0, zs, 0.0)
    return out


def _collision_clusters(lam_o: Floats) -> list[Ints]:
    """Partition observed bands into connected colliding-wavelength clusters."""
    if len(lam_o) == 0:
        return []
    same = np.abs(lam_o[:, None] - lam_o[None, :]) < LOBO_SAME_LAM_UM
    n_comp, labels = connected_components(same, directed=False)
    return [np.flatnonzero(labels == c).astype(np.intp) for c in range(n_comp)]


class PhotometricLOBOModel:
    """Pattern-exact Schur-complement EIV LOBO preserving same-wavelength exclusion."""

    def __init__(
        self,
        *,
        shrink: float = 0.02,
        sys_frac: float = 0.05,
        floor_std: float = 0.03,
        asinh_scale: float = LOBO_ASINH_SCALE,
    ) -> None:
        self.shrink = shrink
        self.sys_frac = sys_frac
        self.floor_std = floor_std
        self.asinh_scale = asinh_scale
        self._mu: Floats | None = None
        self._sigma: Floats | None = None
        self._lam_um: Floats | None = None
        self._fit_ok: Bools | None = None
        self._s0_band: Floats | None = None

    def _to_asinh_and_sig(self, flux: Floats, err: Floats) -> tuple[Floats, Floats]:
        base_s0 = max(float(self.asinh_scale), 1e-6)
        s0_b = (
            self._s0_band
            if self._s0_band is not None and len(self._s0_band) == flux.shape[1]
            else np.full(flux.shape[1], base_s0, dtype=np.float64)
        )
        x = np.arcsinh(flux / s0_b[None, :])
        eff_err = np.hypot(err, self.sys_frac * np.abs(flux))
        sig_x = np.empty_like(x, dtype=np.float64)
        # Integrate nonlinear asinh variance via 9-pt Gauss-Hermite quadrature so
        # noisy MIRI/HST bands (e/s0 ~ 0.5-1) do not over-subtract delta variance.
        for st in range(0, len(flux), LOBO_BATCH_ROWS):
            ed = min(len(flux), st + LOBO_BATCH_ROWS)
            f_q = flux[st:ed, :, None] + eff_err[st:ed, :, None] * _GH9_Z[None, None, :]
            x_q = np.arcsinh(f_q / s0_b[None, :, None])
            mu_q = np.einsum("nbq,q->nb", x_q, _GH9_W)
            var_q = np.einsum("nbq,q->nb", (x_q - mu_q[:, :, None]) ** 2, _GH9_W)
            sig_x[st:ed] = np.sqrt(np.maximum(var_q, 0.0))
        return np.asarray(x, dtype=np.float64), sig_x

    def _band_robust_stats(
        self, x_raw: Floats, sig_x: Floats, valid: Bools
    ) -> tuple[Floats, Floats, Floats, Bools]:
        b_cnt = x_raw.shape[1]
        mu = np.zeros(b_cnt, dtype=np.float64)
        scale = np.full(b_cnt, 0.05, dtype=np.float64)
        med_var = np.zeros(b_cnt, dtype=np.float64)
        fit_ok = np.zeros(b_cnt, dtype=np.bool_)
        min_rows = min(LOBO_MIN_REF_ROWS, max(len(x_raw) // 2, 10))
        for b in range(b_cnt):
            vb = valid[:, b]
            if int(np.sum(vb)) < min_rows:
                continue
            vals = x_raw[vb, b]
            m_b = float(np.median(vals))
            sc = max(1.4826 * float(np.median(np.abs(vals - m_b))), 0.05)
            v2 = sig_x[vb, b] ** 2
            in_c = np.abs(vals - m_b) <= 6.0 * sc
            mu[b], scale[b], fit_ok[b] = m_b, sc, True
            med_var[b] = float(
                np.mean(np.minimum(v2[in_c] if np.any(in_c) else v2, (6.0 * sc) ** 2))
            )
        return mu, scale, med_var, fit_ok

    @staticmethod
    def _clip_spd(cov: Floats, f2: float) -> Floats:
        vals, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
        spd = (vecs * np.maximum(vals, f2)[None, :]) @ vecs.T
        return np.asarray(0.5 * (spd + spd.T), dtype=np.float64)

    @staticmethod
    def _anchor_init_mu(
        x_obs: Floats, valid: Bools, *, mu_med: Floats, fit_ok: Bools
    ) -> Floats:
        mu0, fit_idx = mu_med.copy(), np.flatnonzero(fit_ok)
        if len(fit_idx) < 2:  # noqa: PLR2004 Need >= 2 bands for OLS anchor init.
            return mu0
        cnt = valid.sum(axis=0)
        anchors = fit_idx[cnt[fit_idx] >= 0.8 * int(np.max(cnt[fit_idx]))]
        anchors = (
            anchors[np.argsort(-cnt[anchors])[:6]]
            if len(anchors) > 6  # noqa: PLR2004 Cap anchor count.
            else anchors
        )
        anchor_all = valid[:, anchors].all(axis=1)
        if int(np.sum(anchor_all)) < len(anchors) + 2:
            return mu0
        mu_a = np.mean(x_obs[anchor_all][:, anchors], axis=0)
        anchor_set = set(anchors.tolist())
        for b in fit_idx.tolist():
            if b in anchor_set:
                mu0[b] = float(np.mean(x_obs[valid[:, b], b]))
            elif int(np.sum(sb := valid[:, b] & anchor_all)) >= len(anchors) + 2:
                xa, xb = x_obs[sb][:, anchors], x_obs[sb, b]
                da = xa - xa.mean(axis=0)
                reg = (da.T @ da) / len(xa) + 1e-4 * np.eye(len(anchors))
                beta = np.linalg.solve(reg, (da.T @ (xb - float(xb.mean()))) / len(xa))
                mu0[b] = float(xb.mean()) + float(beta @ (mu_a - xa.mean(axis=0)))
        return mu0

    def _project_spd(self, cov: Floats, med_var: Floats) -> Floats:
        cov_s = 0.5 * (cov + cov.T)
        f2 = self.floor_std**2
        diag = np.maximum(np.diag(cov_s) - med_var, f2)
        np.fill_diagonal(cov_s, diag)
        shrunk = (1.0 - self.shrink) * cov_s + self.shrink * np.diag(diag)
        return self._clip_spd(shrunk, f2)

    @classmethod
    def _em_cov_step(
        cls,
        x_obs: Floats,
        pat_rows: list[tuple[Ints, Ints, Ints]],
        state: tuple[Floats, Floats],
        *,
        f2: float,
        fit_ok: Bools,
    ) -> tuple[Floats, Floats, float]:
        mu, sigma = state
        sum_x, s_acc = np.zeros_like(mu), np.zeros_like(sigma)
        for obs, miss, rows in pat_rows:
            if len(obs) == 0:
                sum_x += float(len(rows)) * mu
                s_acc += float(len(rows)) * (sigma + np.outer(mu, mu))
                continue
            x_blk = np.broadcast_to(mu, (len(rows), len(mu))).copy()
            x_blk[:, obs] = x_obs[rows][:, obs]
            if len(miss) > 0:
                sig_mo = sigma[np.ix_(miss, obs)]
                b_mat = np.linalg.solve(sigma[np.ix_(obs, obs)], sig_mo.T).T
                x_blk[:, miss] = mu[miss] + (x_blk[:, obs] - mu[obs]) @ b_mat.T
                s_acc[np.ix_(miss, miss)] += float(len(rows)) * (
                    sigma[np.ix_(miss, miss)] - b_mat @ sig_mo.T
                )
            sum_x += x_blk.sum(axis=0)
            s_acc += x_blk.T @ x_blk
        n_tot = max(len(x_obs), 1)
        mu_n = np.where(fit_ok, sum_x / n_tot, 0.0)
        nxt = cls._clip_spd(s_acc / n_tot - np.outer(mu_n, mu_n), f2)
        diff = max(float(np.max(np.abs(nxt - sigma))), float(np.max(np.abs(mu_n - mu))))
        return mu_n, nxt, diff

    def _init_damped_cov(self, centered: Floats, valid: Bools) -> Floats:
        vf = valid.astype(np.float64)
        n_ij = vf.T @ vf
        # Dampen sparse/disjoint off-diagonals without pre-subtracting EIV noise.
        damp = np.where(
            np.eye(centered.shape[1], dtype=bool), 1.0, n_ij / (n_ij + 50.0)
        )
        cov0 = ((centered.T @ centered) / np.maximum(n_ij - 1.0, 1.0)) * damp
        return self._clip_spd(cov0, self.floor_std**2)

    def _fit_spd_cov(
        self,
        x_raw: Floats,
        valid: Bools,
        *,
        stats: tuple[Floats, Floats, Floats],
        fit_ok: Bools,
    ) -> tuple[Floats, Floats]:
        mu_med, scale, med_var = stats
        f2 = self.floor_std**2
        if len(x_raw) == 0 or not np.any(fit_ok):
            return mu_med, np.eye(x_raw.shape[1], dtype=np.float64) * f2
        # Pre-clip observed values around observed-subset medians before OLS/EM.
        half = 6.0 * scale[None]
        x_obs = np.where(
            valid, np.clip(x_raw, mu_med[None] - half, mu_med[None] + half), 0.0
        )
        mu = self._anchor_init_mu(x_obs, valid, mu_med=mu_med, fit_ok=fit_ok)
        sigma = self._init_damped_cov(np.where(valid, x_obs - mu[None], 0.0), valid)
        if bool(valid[:, fit_ok].all()):
            return mu, self._project_spd(sigma, med_var)
        pats, inv = np.unique(valid, axis=0, return_inverse=True)
        pat_rows = [
            (
                np.flatnonzero(pats[p]),
                np.flatnonzero(fit_ok & ~pats[p]),
                np.flatnonzero(inv == p),
            )
            for p in range(len(pats))
        ]
        for _ in range(LOBO_EM_MAX_ITERS):
            mu, sigma, diff = self._em_cov_step(
                x_obs, pat_rows, (mu, sigma), f2=f2, fit_ok=fit_ok
            )
            if diff < LOBO_EM_TOL:
                break
        return mu, self._project_spd(sigma, med_var)

    def fit(
        self,
        flux: Floats,
        err: Floats,
        *,
        lam_um: Floats,
    ) -> PhotometricLOBOModel:
        """Fit deconvolved SPD covariance on observed arcsinh fluxes."""
        f64, e64 = np.asarray(flux, dtype=np.float64), np.asarray(err, dtype=np.float64)
        valid = np.isfinite(f64) & np.isfinite(e64) & (e64 > 0.0)
        base_s0 = max(float(self.asinh_scale), 1e-6)
        s0_band = np.full(f64.shape[1], base_s0, dtype=np.float64)
        for b in range(f64.shape[1]):
            vb = valid[:, b]
            if np.any(vb):
                s0_band[b] = max(base_s0, 2.0 * float(np.median(e64[vb, b])))
        self._s0_band = s0_band
        x_raw, sig_x = self._to_asinh_and_sig(
            np.where(valid, f64, 0.0), np.where(valid, e64, 0.0)
        )
        mu, scale, med_var, fit_ok = self._band_robust_stats(x_raw, sig_x, valid)
        self._mu, self._sigma = self._fit_spd_cov(
            x_raw, valid & fit_ok[None, :], stats=(mu, scale, med_var), fit_ok=fit_ok
        )
        self._lam_um, self._fit_ok = np.asarray(lam_um, dtype=np.float64), fit_ok
        return self

    @staticmethod
    def _block_schur_zmax(
        dx: Floats,
        vx: Floats,
        sig_oo: Floats,
        *,
        clusters: list[Ints],
    ) -> Floats:
        k = sig_oo.shape[0]
        cov = np.broadcast_to(sig_oo, (len(dx), k, k)).copy()
        diag_idx = np.arange(k)
        cov[:, diag_idx, diag_idx] += vx
        prec = np.linalg.inv(cov)
        p_dx = np.einsum("bij,bj->bi", prec, dx)
        z_max = np.zeros(len(dx), dtype=np.float64)
        for c_idx in clusters:
            if len(c_idx) == 1:
                j = int(c_idx[0])
                v_j = 1.0 / np.maximum(prec[:, j, j], 1e-12)
                z_j = np.abs(p_dx[:, j] * v_j) / np.sqrt(np.maximum(v_j, 1e-8))
                z_max = np.maximum(z_max, z_j)
            else:
                a_c = np.linalg.inv(prec[:, c_idx][:, :, c_idx])
                r_c = np.einsum("bij,bj->bi", a_c, p_dx[:, c_idx])
                v_c = np.maximum(np.diagonal(a_c, axis1=1, axis2=2), 1e-8)
                z_max = np.maximum(z_max, np.max(np.abs(r_c) / np.sqrt(v_c), axis=1))
        return z_max

    def _score_pattern(
        self,
        obs: Ints,
        rows: Ints,
        *,
        x_q: Floats,
        sx_q: Floats,
    ) -> Floats | None:
        if self._mu is None or self._sigma is None or self._lam_um is None:
            return None
        k = len(obs)
        clusters = [
            c
            for c in _collision_clusters(self._lam_um[obs])
            if k - len(c) >= 2  # noqa: PLR2004 Need >=2 predictors.
        ]
        if not clusters:
            return None
        k_act = sum(len(c) for c in clusters)
        sig_oo = self._sigma[np.ix_(obs, obs)]
        diag_floor = np.maximum(1e-8 * np.diag(sig_oo), 1e-12)
        out = np.empty(len(rows), dtype=np.float64)
        for st in range(0, len(rows), LOBO_BATCH_ROWS):
            ed = min(len(rows), st + LOBO_BATCH_ROWS)
            r_blk = rows[st:ed]
            z_max = self._block_schur_zmax(
                x_q[np.ix_(r_blk, obs)] - self._mu[obs][None, :],
                np.maximum(sx_q[np.ix_(r_blk, obs)] ** 2, diag_floor[None, :]),
                sig_oo,
                clusters=clusters,
            )
            out[st:ed] = _sidak_two_sided_z(z_max, k_act)
        return out

    def score(self, flux: Floats, err: Floats) -> Floats:
        """Return Šidák-equalised max Block-Schur EIV LOBO z-score per object."""
        n = len(flux)
        out = np.full(n, np.nan, dtype=np.float64)
        if self._mu is None or self._sigma is None or self._fit_ok is None or n == 0:
            return out
        f64, e64 = np.asarray(flux, dtype=np.float64), np.asarray(err, dtype=np.float64)
        valid = np.isfinite(f64) & np.isfinite(e64) & (e64 > 0.0) & self._fit_ok[None]
        x_q, sx_q = self._to_asinh_and_sig(
            np.where(valid, f64, 0.0), np.where(valid, e64, 0.0)
        )
        ok_rows = np.flatnonzero(np.sum(valid, axis=1) >= 3)  # noqa: PLR2004 Need >= 3 bands.
        if len(ok_rows) == 0:
            return out
        pats, inv = np.unique(valid[ok_rows], axis=0, return_inverse=True)
        for p_idx, pat in enumerate(pats):
            rows = ok_rows[inv == p_idx]
            vals = self._score_pattern(np.flatnonzero(pat), rows, x_q=x_q, sx_q=sx_q)
            if vals is not None:
                out[rows] = vals
        return out
