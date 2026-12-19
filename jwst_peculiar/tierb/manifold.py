"""Engine 4 provides surgical artefact steering and a de-confounded manifold.

It also provides the tension MLP.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import hypergeom
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812 F is the PyTorch functional alias.
from typing_extensions import override

from jwst_peculiar.tierb.harmonize import chord_from_arcsec, sky_xyz

if TYPE_CHECKING:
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


class PairedArtifactEraser:
    """Linear concept erasure uses 0-CU constrained Paired-SVD."""

    def __init__(self, max_rank: int = 32) -> None:
        self.max_rank = max_rank
        self.basis: Floats | None = None
        self.sigma_ref: float = 1.0

    def fit(
        self,
        z_clean: npt.NDArray[np.floating[Any]],
        z_artifact: npt.NDArray[np.floating[Any]],
    ) -> PairedArtifactEraser:
        """Fit an orthonormal artefact subspace from paired clean/artefact vectors."""
        zc = np.asarray(z_clean, dtype=np.float64)
        self.sigma_ref = (
            max(float(np.median(np.linalg.norm(zc, axis=1))), SCALE_ZERO_TOL)
            if len(zc) > 0
            else 1.0
        )
        diff = np.asarray(z_artifact, dtype=np.float64) - zc
        _, svals, vt = np.linalg.svd(diff, full_matrices=False)
        total_energy = float(np.sum(svals**2))
        if total_energy <= ENERGY_ZERO_TOL:
            self.basis = np.zeros((zc.shape[1], 0), dtype=np.float64)
            return self
        energy = np.cumsum(svals**2) / total_energy
        keep = int(np.searchsorted(energy, 0.99)) + 1
        rank = min(self.max_rank, keep, len(svals))
        self.basis = vt[:rank].T.copy()
        return self

    def steer(self, z: npt.NDArray[np.floating[Any]]) -> tuple[Floats, Floats]:
        """Project out the artefact subspace and return (steered_unit_z, rho_art)."""
        if self.basis is None:
            msg = "PairedArtifactEraser must be fitted before calling steer()."
            raise RuntimeError(msg)
        x = np.asarray(z, dtype=np.float64)
        proj = (x @ self.basis) @ self.basis.T
        clean = x - proj
        art_e = np.sum(proj**2, axis=1)
        clean_e = np.sum(clean**2, axis=1)
        rho = art_e / (art_e + clean_e + (0.1 * self.sigma_ref) ** 2)
        clean_norm = np.linalg.norm(clean, axis=1, keepdims=True)
        keep = clean_norm >= MIN_CLEAN_NORM_RATIO * self.sigma_ref
        steered = np.where(keep, clean / np.maximum(clean_norm, ENERGY_ZERO_TOL), 0.0)
        return steered, np.clip(rho, 0.0, 1.0)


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
        k_eval = min(self.top_k, self.dict_size)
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
        _validate_meta_len(meta, len(arr))
        norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), ENERGY_ZERO_TOL)
        self.z_ref = arr / norms
        self.meta = meta
        self.field_ids = np.asarray(meta.field_ids, dtype=np.intp)
        self.program_masks = np.asarray(meta.program_masks, dtype=np.uint64)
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
        self.u_tree = cKDTree(self.u_std)

    def _candidate_excluded(
        self,
        cand: Ints,
        *,
        xyz_q: Floats,
        field_id: int,
        program_mask: np.uint64,
    ) -> Bools:
        same_field = self.field_ids[cand] == field_id
        same_prog = (self.program_masks[cand] & program_mask) != np.uint64(0)
        cone = (
            np.linalg.norm(self.xyz_ref[cand] - xyz_q[None, :], axis=1)
            <= self.cone_chord
        )
        return np.asarray(same_field | same_prog | cone, dtype=bool)

    def _cap_pool_per_field(self, pool: Ints, *, cohort: int) -> Ints:
        """Limit any single field to half the cohort so LOO retains cross-field rows."""
        cap = max(cohort // 2, 1)
        counts: dict[int, int] = {}
        kept: list[int] = []
        for idx in pool.tolist():
            fid = int(self.field_ids[idx])
            n_f = counts.get(fid, 0)
            if n_f < cap:
                counts[fid] = n_f + 1
                kept.append(idx)
                if len(kept) >= cohort:
                    break
        return np.asarray(kept, dtype=np.intp)

    def _gather_pool(
        self,
        init_cand: Ints,
        uq_row: Floats,
        query_info: tuple[Floats, int, np.uint64],
        *,
        cohort: int,
    ) -> Ints:
        xyz_q, field_id, prog_mask = query_info
        n_ref = len(self.z_ref)
        ask = len(init_cand)
        cand = init_cand
        while True:
            excl = self._candidate_excluded(
                cand, xyz_q=xyz_q, field_id=field_id, program_mask=prog_mask
            )
            pool = self._cap_pool_per_field(cand[~excl], cohort=cohort)
            if len(pool) >= cohort or ask >= n_ref:
                return pool
            ask = min(n_ref, max(ask * 2, cohort))
            _, raw = self.u_tree.query(uq_row, k=ask)
            cand = np.atleast_1d(np.asarray(raw, dtype=np.intp))

    def _batch_u_neighbors(
        self, q_meta: ReferenceMetadata, init_ask: int
    ) -> tuple[Floats, Ints, npt.NDArray[np.uint64], Floats, Ints]:
        xyz_q = sky_xyz(q_meta.ra_deg, q_meta.dec_deg)
        q_fields = np.asarray(q_meta.field_ids, dtype=np.intp)
        q_progs = np.asarray(q_meta.program_masks, dtype=np.uint64)
        uq_clean, _ = _sanitize_covariates(q_meta.u_obs, self.u_med)
        uq_std = (uq_clean - self.u_med[None, :]) / self.u_scale[None, :]
        _, raw_nbrs = self.u_tree.query(uq_std, k=init_ask, workers=-1)
        nbrs = np.asarray(raw_nbrs, dtype=np.intp).reshape(len(uq_std), -1)
        return xyz_q, q_fields, q_progs, uq_std, nbrs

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
        base = np.array(
            [
                1.0
                - float(
                    np.mean(
                        np.partition(
                            sim[i],
                            -(tk := max(1, round(take * int(n_valid[i]) / n_pool))),
                        )[-tk:]
                    )
                )
                for i in valid_idx.tolist()
            ],
            dtype=np.float64,
        )
        med = float(np.median(base))
        mad = 1.4826 * float(np.median(np.abs(base - med)))
        return (d_query - med) / max(mad, SCALE_ZERO_TOL)

    def query_cohort_ood(
        self,
        z_query: npt.NDArray[np.floating[Any]],
        q_meta: ReferenceMetadata,
        *,
        cohort: int = 200,
        k: int = 15,
    ) -> Floats:
        """Compute LOO-calibrated cross-program, sky-excluded cohort OOD z-scores."""
        zq = np.asarray(z_query, dtype=np.float32)
        _validate_meta_len(q_meta, len(zq))
        if len(zq) == 0:
            return np.zeros(0, dtype=np.float64)
        if len(self.z_ref) == 0:
            return np.full(len(zq), np.nan, dtype=np.float64)
        zq = zq / np.maximum(np.linalg.norm(zq, axis=1, keepdims=True), ENERGY_ZERO_TOL)
        init_ask = min(len(self.z_ref), max(cohort * 3, k * 4, 1))
        xyz_q, q_fields, q_progs, uq_std, nbrs = self._batch_u_neighbors(
            q_meta, init_ask
        )
        out = np.full(len(zq), np.nan, dtype=np.float64)
        for i in range(len(zq)):
            pool = self._gather_pool(
                nbrs[i],
                uq_std[i],
                (xyz_q[i], int(q_fields[i]), q_progs[i]),
                cohort=cohort,
            )
            if len(pool) == 0:
                continue
            dists = 1.0 - (self.z_ref[pool] @ zq[i])
            take = min(k, len(dists))
            d_query = float(np.mean(np.partition(dists, take - 1)[:take]))
            out[i] = self._loo_cohort_score(pool, d_query, take)
        return out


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
        xq = np.asarray(z_query, dtype=np.float64)
        if self.vecs.shape[1] == 0 or len(xq) == 0:
            return np.zeros(len(xq), dtype=np.float64)
        proj = (xq - self.mu[None, :]) @ self.vecs
        return np.asarray(
            np.sqrt(
                np.mean(
                    (proj**2) / np.maximum(self.lam[None, :], ENERGY_ZERO_TOL), axis=1
                )
            ),
            dtype=np.float64,
        )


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
        n_sp = min(n_splits, len(np.unique(grp)))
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


def _robust_tension_scores(
    diff: Floats,
    sed2: Floats,
    sed_err: npt.NDArray[np.floating[Any]] | None,
) -> Floats:
    if sed_err is not None:
        err = np.asarray(sed_err, dtype=np.float64)
        err2 = err[:, None] if err.ndim == 1 else err
        sigma_model = np.maximum(
            1.4826 * np.median(np.abs(diff - np.median(diff, axis=0)), axis=0),
            SCALE_ZERO_TOL,
        )
        denom = np.sqrt(np.maximum(err2, 0.0) ** 2 + sigma_model[None, :] ** 2)
        resid = np.linalg.norm(diff / np.maximum(denom, SCALE_ZERO_TOL), axis=1)
    else:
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
    res_med: Floats
    res_scale: Floats
    norm_med: float
    norm_mad: float


def _rms_seen(resid: Floats) -> Floats:
    """Average squared residuals over finite bins only, with NaN where none exist."""
    seen = np.isfinite(resid)
    cnt = np.sum(seen, axis=1)
    sq = np.sum(np.where(seen, resid, 0.0) ** 2, axis=1)
    return np.asarray(
        np.where(cnt > 0, np.sqrt(sq / np.maximum(cnt, 1)), np.nan), dtype=np.float64
    )


def _column_matrix(x: npt.NDArray[np.floating[Any]]) -> Floats:
    arr = np.asarray(x, dtype=np.float64)
    return arr[:, None] if arr.ndim == 1 else arr


def _complete_sed_subset(sed2: Floats) -> tuple[Ints, Bools]:
    """Return well-covered photometry bins and the rows that are complete in them."""
    seen = np.isfinite(sed2)
    cols = np.flatnonzero(np.sum(seen, axis=0) >= MIN_SED_COVERAGE * len(sed2))
    rows = np.all(seen[:, cols], axis=1) & (len(cols) > 0)
    return np.asarray(cols, dtype=np.intp), np.asarray(rows, dtype=np.bool_)


def _calibrate_tension(
    model: _TensionModel, diff: Floats, cols: Ints
) -> _TensionCalibration:
    res_med = np.median(diff, axis=0)
    res_scale = np.maximum(
        1.4826 * np.median(np.abs(diff - res_med), axis=0), SCALE_ZERO_TOL
    )
    norms = _rms_seen((diff - res_med) / res_scale)
    norm_med = float(np.median(norms))
    norm_mad = 1.4826 * float(np.median(np.abs(norms - norm_med)))
    return _TensionCalibration(
        model=model,
        cols=cols,
        res_med=res_med,
        res_scale=res_scale,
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
        cols, rows = _complete_sed_subset(sed2)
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
        self._calib = _calibrate_tension(self._fit_model(x_fit, y_fit), diff, cols)
        return self

    def score(
        self,
        m_achromatic: npt.NDArray[np.floating[Any]],
        sed_measured: npt.NDArray[np.floating[Any]],
    ) -> Floats:
        """Score unseen rows in reference MAD units, with 0 for no usable photometry."""
        cal = self._calib
        if cal is None:
            msg = "NonCircularTensionMLP must be fitted before calling score()."
            raise RuntimeError(msg)
        ma = np.asarray(m_achromatic, dtype=np.float64)
        sed2 = _column_matrix(sed_measured)
        if len(ma) == 0:
            return np.zeros(0, dtype=np.float64)
        diff = sed2[:, cal.cols] - cal.model.predict(ma)
        norms = _rms_seen((diff - cal.res_med) / cal.res_scale)
        return np.nan_to_num((norms - cal.norm_med) / cal.norm_mad, nan=0.0)

    def fit_score(
        self,
        m_achromatic: npt.NDArray[np.floating[Any]],
        sed_measured: npt.NDArray[np.floating[Any]],
        *,
        shape_feats: npt.NDArray[np.floating[Any]] | None = None,
        groups: npt.NDArray[Any] | None = None,
        sed_err: npt.NDArray[np.floating[Any]] | None = None,
    ) -> Floats:
        """Predict OOF measured photometry strictly from achromatic morphology."""
        ma = np.asarray(m_achromatic, dtype=np.float64)
        sed2 = _column_matrix(sed_measured)
        m_feat = (
            np.hstack([ma, np.asarray(shape_feats, dtype=np.float64)])
            if shape_feats is not None
            else ma
        )
        return _robust_tension_scores(
            self._oof_residuals(m_feat, sed2, groups), sed2, sed_err
        )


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
