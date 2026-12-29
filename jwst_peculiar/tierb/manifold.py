"""Engine 4 provides surgical artefact steering and a de-confounded manifold.

It also provides the tension MLP.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
import math
import operator
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import hypergeom
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812 F is the PyTorch functional alias.
from typing_extensions import override

from jwst_peculiar.config import written
from jwst_peculiar.tierb.harmonize import (
    SKY_CLUSTER_DEG as _SKY_CLUSTER_DEG,
)
from jwst_peculiar.tierb.harmonize import (
    chord_from_arcsec,
    sky_xyz,
)
from jwst_peculiar.tierb.harmonize import (
    sky_cluster_ids as _sky_cluster_ids,
)

if TYPE_CHECKING:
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
SKY_CLUSTER_DEG = _SKY_CLUSTER_DEG
sky_cluster_ids = _sky_cluster_ids
LOBO_SAME_LAM_UM = 0.01
LOBO_MAX_REF_ROWS = 50000
LOBO_MIN_REF_ROWS = 40
VETO_DEFAULT_C = 0.5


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


def _validate_meta_len(meta: ReferenceMetadata, n_rows: int) -> None:
    lengths = (
        len(meta.ra_deg),
        len(meta.dec_deg),
        len(meta.field_ids),
        len(meta.program_masks),
        len(meta.u_obs),
    )
    if any(n != n_rows for n in lengths):
        msg = f"Metadata lengths {lengths} do not match embedding rows {n_rows}."
        raise ValueError(msg)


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
    ) -> None:
        arr = np.asarray(z_ref, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            msg = "z_ref must contain only finite values."
            raise ValueError(msg)
        _validate_meta_len(meta, len(arr))
        norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), ENERGY_ZERO_TOL)
        self.z_ref = arr / norms
        self.meta = meta
        self.field_ids = np.asarray(meta.field_ids, dtype=np.intp)
        self.program_masks = np.asarray(meta.program_masks, dtype=np.uint64)
        self._unique_progs = np.unique(self.program_masks)
        self.xyz_ref = sky_xyz(meta.ra_deg, meta.dec_deg)
        self.cone_chord = chord_from_arcsec(cone_arcsec)
        u_clean, u_med = _sanitize_covariates(meta.u_obs)
        mad = 1.4826 * np.median(np.abs(u_clean - u_med[None, :]), axis=0)
        std = np.std(u_clean, axis=0)
        self.u_med = u_med
        self.u_scale = np.where(
            mad > SCALE_ZERO_TOL, mad, np.where(std > SCALE_ZERO_TOL, std, 1.0)
        )
        self.u_std = (u_clean - self.u_med[None, :]) / self.u_scale[None, :]
        self._prog_trees = [
            (
                p_mask,
                rows := np.flatnonzero(self.program_masks == p_mask).astype(np.intp),
                cKDTree(self.u_std[rows]),
            )
            for p_mask in self._unique_progs
        ]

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

    def _batch_prog_neighbors(
        self, q_meta: ReferenceMetadata, *, cap: int, sl: slice
    ) -> tuple[
        Floats,
        Ints,
        npt.NDArray[np.uint64],
        Floats,
        list[tuple[int, Floats, Ints]],
    ]:
        xyz_q = sky_xyz(q_meta.ra_deg[sl], q_meta.dec_deg[sl])
        q_fields = np.asarray(q_meta.field_ids[sl], dtype=np.intp)
        q_progs = np.asarray(q_meta.program_masks[sl], dtype=np.uint64)
        uq_clean, _ = _sanitize_covariates(q_meta.u_obs[sl], self.u_med)
        uq_std = (uq_clean - self.u_med[None, :]) / self.u_scale[None, :]
        n_q = len(uq_std)
        batches: list[tuple[int, Floats, Ints]] = []
        for prog_idx, (p_mask, p_rows, p_tree) in enumerate(self._prog_trees):
            if not np.any((q_progs & p_mask) == np.uint64(0)):
                continue
            k_p = min(len(p_rows), cap + 32)
            raw_d, raw_l = p_tree.query(uq_std, k=k_p, workers=-1)
            batches.append((
                prog_idx,
                np.asarray(raw_d, dtype=np.float64).reshape(n_q, k_p),
                np.asarray(raw_l, dtype=np.intp).reshape(n_q, k_p),
            ))
        return xyz_q, q_fields, q_progs, uq_std, batches

    def _loo_cohort_score(self, pool: Ints, d_query: float, take: int) -> float:
        """Return the cohort-calibrated LOO z-score, or NaN when calibration fails.

        Baseline rows apply the same field, program, and sky-cone exclusion as
        queries, and scale their neighbour count to match the query's top
        fraction (`take / len(pool)`) across each baseline row's eligible set.
        """
        n_pool = len(pool)
        if n_pool < 2:  # noqa: PLR2004 Need at least 2 baseline rows for a scale.
            return math.nan
        sim = self.z_ref[pool] @ self.z_ref[pool].T
        f_p, p_p, xyz_p = (
            self.field_ids[pool],
            self.program_masks[pool],
            self.xyz_ref[pool],
        )
        sim[
            (f_p[:, None] == f_p[None, :])
            | ((p_p[:, None] & p_p[None, :]) != np.uint64(0))
            | (
                np.linalg.norm(xyz_p[:, None, :] - xyz_p[None, :, :], axis=2)
                <= self.cone_chord
            )
        ] = -np.inf
        n_valid = np.sum(np.isfinite(sim), axis=1)
        valid_idx = np.flatnonzero(n_valid >= take)
        if len(valid_idx) < min(n_pool, 20):
            return math.nan
        sub = np.sort(sim[valid_idx], axis=1)[:, ::-1]
        tk = np.maximum(1, np.rint(take * n_valid[valid_idx] / n_pool).astype(np.intp))
        base = (
            1.0
            - np.cumsum(np.where(np.isfinite(sub), sub, 0.0), axis=1)[
                np.arange(len(valid_idx)), tk - 1
            ]
            / tk
        )
        med = float(np.median(base))
        mad = 1.4826 * float(np.median(np.abs(base - med)))
        return (d_query - med) / max(mad, SCALE_ZERO_TOL)

    def _has_cross_program_pairs(self, prog_mask: np.uint64) -> bool:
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

    def _merge_prog_pool(
        self,
        i: int,
        batches: list[tuple[int, Floats, Ints]],
        query_info: tuple[Floats, Floats, int, np.uint64],
        *,
        cohort: int,
    ) -> Ints:
        cap = max(cohort // 2, 1)
        d_parts: list[Floats] = []
        g_parts: list[Ints] = []
        pending: list[tuple[int, int, float, int]] = []
        for prog_idx, d_mat, l_mat in batches:
            p_mask, p_rows, _ = self._prog_trees[prog_idx]
            if (p_mask & query_info[3]) != np.uint64(0):
                continue
            cand = p_rows[l_mat[i]]
            keep = ~self._prog_excluded(
                cand, xyz_q=query_info[1], field_id=query_info[2]
            )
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
                q_geom=(query_info[0], query_info[1], query_info[2]),
                cohort=cohort,
            )
        all_g = np.concatenate(g_parts) if g_parts else np.zeros(0, dtype=np.intp)
        if len(all_g) <= cohort:
            return all_g
        return np.asarray(
            all_g[np.lexsort((all_g, np.concatenate(d_parts)))[:cohort]], dtype=np.intp
        )

    def _score_one_cohort_row(
        self, pool: Ints, z_row: Float32s, *, take: int, metric: str
    ) -> float:
        if metric == "euclidean":
            dists = np.linalg.norm(
                self.z_ref[pool].astype(np.float64) - z_row.astype(np.float64)[None, :],
                axis=1,
            )
            return self._loo_cohort_score_euclid(
                pool, float(np.mean(np.partition(dists, take - 1)[:take])), take
            )
        dists = 1.0 - (self.z_ref[pool] @ z_row)
        return self._loo_cohort_score(
            pool, float(np.mean(np.partition(dists, take - 1)[:take])), take
        )

    def _score_cohort_chunk(
        self,
        zq_chunk: Float32s,
        q_meta: ReferenceMetadata,
        sl: slice,
        *,
        params: tuple[int, int, str],
    ) -> tuple[Floats, Floats]:
        cohort, k, metric = params
        xyz_q, q_fields, q_progs, uq_std, batches = self._batch_prog_neighbors(
            q_meta, cap=max(cohort // 2, 1), sl=sl
        )
        chunk_out = np.full(len(zq_chunk), np.nan, dtype=np.float64)
        u_dist_out = np.full(len(zq_chunk), np.nan, dtype=np.float64)
        for i in range(len(zq_chunk)):
            if not self._has_cross_program_pairs(q_progs[i]):
                continue
            pool = self._merge_prog_pool(
                i,
                batches,
                (uq_std[i], xyz_q[i], int(q_fields[i]), q_progs[i]),
                cohort=cohort,
            )
            if len(pool) == 0:
                continue
            u_dist_out[i] = float(
                np.median(np.linalg.norm(self.u_std[pool] - uq_std[i], axis=1))
            )
            chunk_out[i] = self._score_one_cohort_row(
                pool, zq_chunk[i], take=min(k, len(pool)), metric=metric
            )
        return chunk_out, u_dist_out

    def _loo_cohort_score_euclid(self, pool: Ints, d_query: float, take: int) -> float:
        n_pool = len(pool)
        if n_pool < 2:  # noqa: PLR2004 Need >= 2 baseline rows for a scale.
            return math.nan
        zp = self.z_ref[pool].astype(np.float64)
        sq = np.sum(zp * zp, axis=1)
        dmat = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (zp @ zp.T), 0.0))
        dmat[
            (self.field_ids[pool][:, None] == self.field_ids[pool][None, :])
            | (
                (self.program_masks[pool][:, None] & self.program_masks[pool][None, :])
                != np.uint64(0)
            )
            | (
                np.linalg.norm(
                    self.xyz_ref[pool][:, None, :] - self.xyz_ref[pool][None, :, :],
                    axis=2,
                )
                <= self.cone_chord
            )
        ] = np.inf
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
        med = float(np.median(base))
        return (d_query - med) / max(
            1.4826 * float(np.median(np.abs(base - med))), SCALE_ZERO_TOL
        )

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
        if len(zq) == 0:
            empty = np.zeros(0, dtype=np.float64)
            return (empty, empty.copy()) if return_u_dist else empty
        if len(self.z_ref) == 0:
            nans = np.full(len(zq), np.nan, dtype=np.float64)
            return (nans, nans.copy()) if return_u_dist else nans
        zq = np.asarray(
            zq / np.maximum(np.linalg.norm(zq, axis=1, keepdims=True), ENERGY_ZERO_TOL),
            dtype=np.float32,
        )
        out = np.full(len(zq), np.nan, dtype=np.float64)
        u_dist = np.full(len(zq), np.nan, dtype=np.float64)
        step = max(1, chunk_size)
        for start in range(0, len(zq), step):
            stop = min(start + step, len(zq))
            out[start:stop], u_dist[start:stop] = self._score_cohort_chunk(
                zq[start:stop],
                q_meta,
                slice(start, stop),
                params=(cohort, k, metric),
            )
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
        mu = np.zeros(dim, dtype=np.float64)
        for start in range(0, n_ref, self.chunk_size):
            blk = np.asarray(xr[start : start + self.chunk_size], dtype=np.float64)
            mu += np.sum(blk, axis=0)
        mu /= max(n_ref, 1)
        self.mu = mu
        max_rank = min(max(n_ref - 1, 0), dim)
        lo = min(self.pc_lo, max_rank)
        hi = min(self.pc_hi, max_rank)
        if hi <= lo:
            self.vecs = np.zeros((dim, 0), dtype=np.float64)
            self.lam = np.zeros(0, dtype=np.float64)
            return self
        cov = np.zeros((dim, dim), dtype=np.float64)
        for start in range(0, n_ref, self.chunk_size):
            blk = (
                np.asarray(xr[start : start + self.chunk_size], dtype=np.float64)
                - mu[None, :]
            )
            cov += blk.T @ blk
        cov /= max(n_ref - 1, 1)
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
    med = float(np.median(resid))
    mad = max(1.4826 * float(np.median(np.abs(resid - med))), SCALE_ZERO_TOL)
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
    norm_med = float(np.median(norms))
    norm_mad = 1.4826 * float(np.median(np.abs(norms - norm_med)))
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
        norm_mad=max(norm_mad, SCALE_ZERO_TOL),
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
        cols, rows = complete_sed_subset(sed2)
        n_fit = int(np.sum(rows))
        if n_fit < self.n_splits:
            msg = f"Only {n_fit} complete rows for {self.n_splits} tension folds."
            raise ValueError(msg)
        x_fit = np.asarray(m_achromatic, dtype=np.float64)[rows]
        y_fit = sed2[rows][:, cols]
        grp = None if groups is None else np.asarray(groups)[rows]
        if grp is not None and len(np.unique(grp)) < 2:  # noqa: PLR2004 GroupKFold needs at least 2 groups.
            grp = None
        diff = self._oof_residuals(x_fit, y_fit, grp)
        self._calib = _calibrate_tension(
            self._fit_model(x_fit, y_fit), diff, cols, x_fit=x_fit, y_fit=y_fit
        )
        return self

    @property
    def target_median(self) -> Floats:
        """Return training target medians in original units for fitted columns."""
        cal = self._calib
        if cal is None:
            msg = "NonCircularTensionMLP must be fitted before reading target_median."
            raise RuntimeError(msg)
        return cal.y_med

    def predict(self, m_achromatic: npt.NDArray[np.floating[Any]]) -> Floats:
        """Predict reference SED columns from achromatic morphology."""
        cal = self._calib
        if cal is None:
            msg = "NonCircularTensionMLP must be fitted before calling predict()."
            raise RuntimeError(msg)
        ma = np.asarray(m_achromatic, dtype=np.float64)
        if len(ma) == 0:
            return np.zeros((0, len(cal.cols)), dtype=np.float64)
        return cal.model.predict(np.clip(ma, cal.x_q01, cal.x_q99))

    def score(
        self,
        m_achromatic: npt.NDArray[np.floating[Any]],
        sed_measured: npt.NDArray[np.floating[Any]],
    ) -> Floats:
        """Score unseen rows in reference MAD units, or NaN without photometry."""
        cal = self._calib
        if cal is None:
            msg = "NonCircularTensionMLP must be fitted before calling score()."
            raise RuntimeError(msg)
        ma = np.asarray(m_achromatic, dtype=np.float64)
        sed2 = _column_matrix(sed_measured)
        if len(ma) == 0:
            return np.zeros(0, dtype=np.float64)
        diff = sed2[:, cal.cols] - cal.model.predict(np.clip(ma, cal.x_q01, cal.x_q99))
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
        cal = self._calib
        if cal is None:
            msg = "NonCircularTensionMLP must be fitted before calling score_signed()."
            raise RuntimeError(msg)
        ma = np.asarray(m_achromatic, dtype=np.float64)
        sed2 = _column_matrix(sed_measured)
        if len(ma) == 0 or len(cal.cols) == 0:
            return np.zeros(len(ma), dtype=np.float64)
        if len(cal.cols) != 1:
            msg = f"score_signed requires 1 fitted column, got {len(cal.cols)}."
            raise ValueError(msg)
        col = int(cal.cols[0])
        pred = cal.model.predict(np.clip(ma, cal.x_q01, cal.x_q99))[:, 0]
        if use_median_mask is not None:
            pred = np.where(
                np.asarray(use_median_mask, dtype=np.bool_), cal.y_med[0], pred
            )
        val = sed2[:, col]
        out = ((val - pred) - cal.res_med[0]) / cal.res_scale[0]
        return np.asarray(np.where(np.isfinite(val), out, np.nan), dtype=np.float64)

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
        return _robust_tension_scores(self._oof_residuals(ma, sed2, groups), sed2)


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

    def fit(
        self,
        z_ref: npt.NDArray[np.floating[Any]],
        u_ref: npt.NDArray[np.floating[Any]],
    ) -> NuisanceRidgeResidualizer:
        """Fit centred, [q01, q99]-clamped nuisance Ridge and outlier channel cap."""
        uc, self.u_med = _sanitize_covariates(u_ref)
        mad = 1.4826 * np.median(np.abs(uc - self.u_med[None, :]), axis=0)
        std = np.std(uc, axis=0)
        self.u_scale = np.where(
            mad > SCALE_ZERO_TOL, mad, np.where(std > SCALE_ZERO_TOL, std, 1.0)
        )
        u_raw = (uc - self.u_med[None, :]) / self.u_scale[None, :]
        self.u_lo = np.quantile(u_raw, 0.01, axis=0)
        self.u_hi = np.quantile(u_raw, 0.99, axis=0)
        u_c = np.clip(u_raw, self.u_lo, self.u_hi)
        self.u_mean = np.mean(u_c, axis=0)
        u_cent = u_c - self.u_mean[None, :]
        zf = np.asarray(z_ref, dtype=np.float64)
        self.z_mean = np.mean(zf, axis=0)
        zc = zf - self.z_mean[None, :]
        self.w_ridge = np.linalg.solve(
            u_cent.T @ u_cent + self.alpha * np.eye(u_cent.shape[1]), u_cent.T @ zc
        )
        ch_sd = np.maximum(np.std(zc - u_cent @ self.w_ridge, axis=0), SCALE_ZERO_TOL)
        cap = OUTLIER_CHANNEL_MULT * float(np.median(ch_sd))
        self.ch_rescale = np.where(ch_sd > cap, cap / ch_sd, 1.0)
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
        res = (
            np.asarray(z, dtype=np.float64) - self.z_mean[None, :]
        ) - u_cent @ self.w_ridge
        return np.clip(
            res * self.ch_rescale[None, :], -RIDGE_Z_CLIP, RIDGE_Z_CLIP
        ).astype(np.float32)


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

    def _prep(self, x: npt.NDArray[np.floating[Any]]) -> Floats:
        arr = np.asarray(x, dtype=np.float64)
        if not self.unit_norm:
            return arr
        norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), ENERGY_ZERO_TOL)
        return np.asarray(arr / norms, dtype=np.float64)

    def fit(self, z_ref: npt.NDArray[np.floating[Any]]) -> OASMahalanobisModel:
        """Estimate chunked covariance and closed-form OAS shrinkage in [1e-3, 1]."""
        xr = self._prep(z_ref)
        n, p = xr.shape
        self.mu = np.mean(xr, axis=0)
        cov = np.zeros((p, p), dtype=np.float64)
        for st in range(0, n, self.chunk_size):
            blk = xr[st : st + self.chunk_size] - self.mu[None, :]
            cov += blk.T @ blk
        cov /= max(n, 1)
        tr_s = float(np.trace(cov))
        tr_s2 = float(np.sum(cov * cov))
        num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
        den = (n + 1.0 - 2.0 / p) * (tr_s2 - (tr_s * tr_s) / p)
        self.alpha_oas = float(
            np.clip(num / max(den, ENERGY_ZERO_TOL), OAS_MIN_ALPHA, 1.0)
        )
        shrunk = (1.0 - self.alpha_oas) * cov + self.alpha_oas * (tr_s / p) * np.eye(p)
        vals, self.vecs = np.linalg.eigh(shrunk)
        self.inv_lam = 1.0 / np.maximum(vals, ENERGY_ZERO_TOL)
        return self

    def score(self, z_query: npt.NDArray[np.floating[Any]]) -> Floats:
        """Return sqrt Mahalanobis distance / sqrt(D) for query vectors."""
        if self.mu is None or self.vecs is None or self.inv_lam is None:
            msg = "OASMahalanobisModel must be fitted before score()."
            raise RuntimeError(msg)
        zq = self._prep(z_query)
        out = np.empty(len(zq), dtype=np.float64)
        dim = zq.shape[1]
        for st in range(0, len(zq), self.chunk_size):
            ed = min(len(zq), st + self.chunk_size)
            proj = (zq[st:ed] - self.mu[None, :]) @ self.vecs
            out[st:ed] = np.sqrt(
                np.maximum(np.sum((proj * proj) * self.inv_lam[None, :], axis=1), 0.0)
                / max(dim, 1)
            )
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
        xc, x_med = _sanitize_covariates(x_phys)
        mad = 1.4826 * np.median(np.abs(xc - x_med[None, :]), axis=0)
        std = np.std(xc, axis=0)
        self.x_med = x_med
        self.x_scale = np.where(
            mad > SCALE_ZERO_TOL, mad, np.where(std > SCALE_ZERO_TOL, std, 1.0)
        )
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

    def save(self, path: Path) -> Path:
        """Save fitted veto parameters atomically as deterministic JSON."""
        if self.x_med is None or self.x_scale is None or self.coef is None:
            msg = "PhysicalArtifactVeto must be fitted before save()."
            raise RuntimeError(msg)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "c_reg": float(self.c_reg),
            "tau_quar": float(self.tau_quar),
            "x_med": self.x_med.tolist(),
            "x_scale": self.x_scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": float(self.intercept),
            "prior_shift": float(self.prior_shift),
        }
        with written(path) as tmp:
            tmp.write_text(
                json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
            )
        return path

    @classmethod
    def load(cls, path: Path) -> PhysicalArtifactVeto:
        """Load a fitted veto model from deterministic JSON."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        model = cls(
            c_reg=float(raw["c_reg"]),
            tau_quar=float(raw["tau_quar"]),
        )
        model.x_med = np.asarray(raw["x_med"], dtype=np.float64)
        model.x_scale = np.asarray(raw["x_scale"], dtype=np.float64)
        model.coef = np.asarray(raw["coef"], dtype=np.float64)
        model.intercept = float(raw["intercept"])
        model.prior_shift = float(raw["prior_shift"])
        return model


class PhotometricLOBOModel:
    """Pattern-exact Schur-complement EIV LOBO preserving same-wavelength exclusion."""

    def __init__(
        self,
        *,
        alpha: float = 10.0,
        seed: int = 42,
        shrink: float = 0.02,
        sys_frac: float = 0.05,
        floor_std: float = 0.03,
    ) -> None:
        self.alpha = alpha
        self.seed = seed
        self.shrink = shrink
        self.sys_frac = sys_frac
        self.floor_std = floor_std
        self._mu: Floats | None = None
        self._sigma: Floats | None = None
        self._lam_um: Floats | None = None
        self._fit_ok: Bools | None = None

    def _to_asinh_and_sig(self, flux: Floats, err: Floats) -> tuple[Floats, Floats]:
        x = np.arcsinh(flux / 10.0)
        eff_err = np.hypot(err, self.sys_frac * np.abs(flux))
        sig_x = eff_err / np.hypot(10.0, flux)
        return np.asarray(x, dtype=np.float64), np.asarray(sig_x, dtype=np.float64)

    def _band_robust_stats(
        self, x_raw: Floats, sig_x: Floats, valid: Bools
    ) -> tuple[Floats, Floats, Floats, Bools]:
        n, b_cnt = x_raw.shape
        mu = np.zeros(b_cnt, dtype=np.float64)
        scale = np.full(b_cnt, 0.05, dtype=np.float64)
        med_var = np.zeros(b_cnt, dtype=np.float64)
        fit_ok = np.zeros(b_cnt, dtype=np.bool_)
        min_rows = min(LOBO_MIN_REF_ROWS, max(n // 2, 10))
        for b in range(b_cnt):
            vb = valid[:, b]
            if int(np.sum(vb)) < min_rows:
                continue
            vals = x_raw[vb, b]
            m_b = float(np.median(vals))
            mu[b] = m_b
            scale[b] = max(1.4826 * float(np.median(np.abs(vals - m_b))), 0.05)
            med_var[b] = float(np.median(sig_x[vb, b] ** 2))
            fit_ok[b] = True
        return mu, scale, med_var, fit_ok

    def _fit_spd_cov(
        self, x_raw: Floats, valid: Bools, stats: tuple[Floats, Floats, Floats]
    ) -> Floats:
        mu, scale, med_var = stats
        centered = np.where(
            valid,
            np.clip(x_raw - mu[None, :], -6.0 * scale[None, :], 6.0 * scale[None, :]),
            0.0,
        )
        vf = valid.astype(np.float64)
        cov = (centered.T @ centered) / np.maximum(vf.T @ vf - 1.0, 1.0)
        cov = 0.5 * (cov + cov.T)
        f2 = self.floor_std**2
        diag = np.maximum(np.diag(cov) - med_var, f2)
        np.fill_diagonal(cov, diag)
        shrunk = (1.0 - self.shrink) * cov + self.shrink * np.diag(diag)
        vals_e, vecs_e = np.linalg.eigh(shrunk)
        spd = (vecs_e * np.maximum(vals_e, f2)[None, :]) @ vecs_e.T
        return np.asarray(0.5 * (spd + spd.T), dtype=np.float64)

    def fit(
        self,
        flux: Floats,
        err: Floats,
        *,
        lam_um: Floats,
        groups: Ints | None = None,
    ) -> PhotometricLOBOModel:
        """Fit deconvolved SPD covariance on observed arcsinh fluxes."""
        _ = groups
        f64, e64 = np.asarray(flux, dtype=np.float64), np.asarray(err, dtype=np.float64)
        valid = np.isfinite(f64) & np.isfinite(e64) & (e64 > 0.0)
        x_raw, sig_x = self._to_asinh_and_sig(
            np.where(valid, f64, 0.0), np.where(valid, e64, 0.0)
        )
        mu, scale, med_var, fit_ok = self._band_robust_stats(x_raw, sig_x, valid)
        self._mu = mu
        self._sigma = self._fit_spd_cov(x_raw, valid, (mu, scale, med_var))
        self._lam_um, self._fit_ok = np.asarray(lam_um, dtype=np.float64), fit_ok
        return self

    def _pattern_weights(self, obs: Ints) -> tuple[Floats, Floats, Bools]:
        if self._sigma is None or self._lam_um is None:
            msg = "PhotometricLOBOModel must be fitted before _pattern_weights()."
            raise RuntimeError(msg)
        k = len(obs)
        lam_o = self._lam_um[obs]
        sig_oo = self._sigma[np.ix_(obs, obs)]
        same = np.abs(lam_o[:, None] - lam_o[None, :]) < LOBO_SAME_LAM_UM
        same[np.arange(k), np.arange(k)] = False
        if not np.any(same):
            prec = np.linalg.inv(sig_oo)
            d_p = np.maximum(np.diag(prec), 1e-12)
            return prec / d_p[:, None], 1.0 / d_p, np.ones(k, dtype=np.bool_)
        # Block-Schur exclusion preserves exact 0.0 weight on colliding wavelengths.
        w_mat = np.zeros((k, k), dtype=np.float64)
        v_cond = np.ones(k, dtype=np.float64)
        active = np.zeros(k, dtype=np.bool_)
        for j in range(k):
            rem = np.flatnonzero((np.arange(k) != j) & ~same[j])
            if len(rem) < 2:  # noqa: PLR2004 Need >= 2 non-colliding predictors.
                continue
            w_r = np.linalg.solve(sig_oo[np.ix_(rem, rem)], sig_oo[rem, j])
            w_mat[j, j], w_mat[j, rem] = 1.0, -w_r
            v_cond[j] = max(float(sig_oo[j, j] - sig_oo[j, rem] @ w_r), 1e-6)
            active[j] = True
        return w_mat, v_cond, active

    def _score_pattern(
        self,
        obs: Ints,
        rows: Ints,
        *,
        x_q: Floats,
        sx_q: Floats,
    ) -> Floats | None:
        if self._mu is None:
            return None
        w_mat, v_cond, active = self._pattern_weights(obs)
        if not np.any(active):
            return None
        dx = x_q[np.ix_(rows, obs)] - self._mu[obs][None, :]
        vx = sx_q[np.ix_(rows, obs)] ** 2
        res = dx @ w_mat[active].T
        var_tot = v_cond[active][None, :] + vx @ (w_mat[active] ** 2).T
        return np.asarray(
            np.max(np.abs(res) / np.sqrt(np.maximum(var_tot, 1e-8)), axis=1),
            dtype=np.float64,
        )

    def score(self, flux: Floats, err: Floats) -> Floats:
        """Return max absolute Schur-complement EIV LOBO z-score per object."""
        n = len(flux)
        out = np.full(n, np.nan, dtype=np.float64)
        if self._mu is None or self._sigma is None or self._fit_ok is None or n == 0:
            return out
        f64, e64 = np.asarray(flux, dtype=np.float64), np.asarray(err, dtype=np.float64)
        valid = np.isfinite(f64) & np.isfinite(e64) & (e64 > 0.0) & self._fit_ok[None]
        x_q, sx_q = self._to_asinh_and_sig(
            np.where(valid, f64, 0.0), np.where(valid, e64, 0.0)
        )
        groups: dict[bytes, list[int]] = {}
        for i in range(n):
            if int(np.sum(valid[i])) >= 3:  # noqa: PLR2004 Need >= 3 observed bands.
                groups.setdefault(valid[i].tobytes(), []).append(i)
        for key, idxs in groups.items():
            rows = np.asarray(idxs, dtype=np.intp)
            obs = np.flatnonzero(np.frombuffer(key, dtype=np.bool_))
            vals = self._score_pattern(obs, rows, x_q=x_q, sx_q=sx_q)
            if vals is not None:
                out[rows] = vals
        return out
