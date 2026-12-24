"""Run cloud Engine 2 OmniSpectra pretraining and frozen E1 SigLIP alignment."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys
import tarfile
from typing import Any, cast

from huggingface_hub import HfApi
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
from torch import nn

from jwst_peculiar.config import written
from jwst_peculiar.tierb.backbone import (
    BACKBONE_PRESETS,
    JWSTFoundationBackbone,
    load_backbone_checkpoint,
)
from jwst_peculiar.tierb.cloud import (
    MAX_NONFINITE_STEPS,
    file_sha256,
    git_sha,
    hf_token_for_repo,
    move_packed,
    scheduled_lr,
    step_grad_finite,
    stream_shards_fifo,
)
from jwst_peculiar.tierb.harmonize import SplitManifest, chord_from_arcsec, sky_xyz
from jwst_peculiar.tierb.harvest import (
    DEFAULT_BLIND_HOLDOUTS,
    collate_packed,
    unpack_sample_dict,
)
from jwst_peculiar.tierb.spectral import (
    SIGLIP_INIT_BIAS,
    SIGLIP_INIT_LOG_TEMP,
    SPECTRAL_PRESETS,
    FrozenInlineSpectralReadout,
    OmniSpectraEncoder,
    ipsw_siglip_loss,
)

MAX_SPEC_LEN = 512
MATCH_RADIUS_ARCSEC = 0.35
MASK_DROP_PROB = 0.35
GRADE_HIGH = 3
MIN_CONTRASTIVE_ROWS = 2
ALIGN_BATCH_SIZE = 128
ALIGN_LR = 3e-4
FROZEN_MICRO_BATCH = 32
MIN_PAIRS_FOR_VAL = 20
VAL_SOURCE_FRACTION = 0.10
RECALL_KS = (1, 5, 10)
# Engine 4 averages its query embeddings over the same 4 rotations.
NUM_ROTATIONS = 4
SHARD_SHUFFLE_SEED = 42

Float32s = np.ndarray[Any, np.dtype[np.float32]]
Ints = np.ndarray[Any, np.dtype[np.intp]]


@dataclass(frozen=True)
class SpecRecord:
    """Hold a loaded 1D NIRSpec spectrum record for training and gallery indexing."""

    lam_um: np.ndarray[Any, np.dtype[np.float32]]
    flux: np.ndarray[Any, np.dtype[np.float32]]
    ivar: np.ndarray[Any, np.dtype[np.float32]]
    res_r: np.ndarray[Any, np.dtype[np.float32]]
    ra_deg: float
    dec_deg: float
    sn50: float
    z_spec: float
    grade: int
    spec_id: str


def _rebin_spectrum(  # noqa: PLR0917 The four arrays share one pixel grid.
    lam: Float32s, flux: Float32s, ivar: Float32s, res_r: Float32s
) -> tuple[Float32s, Float32s, Float32s, Float32s]:
    """Rebin a spectrum by an integer factor to at most `MAX_SPEC_LEN` pixels."""
    # Gratings have up to 4667 pixels, and truncation would drop their red lines.
    k = -(-len(lam) // MAX_SPEC_LEN)
    if k <= 1:
        return lam, flux, ivar, res_r
    pad = (0, -len(lam) % k)
    ok = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0.0)
    w = np.pad(np.where(ok, ivar, 0.0).astype(np.float64), pad).reshape(-1, k)
    f = np.pad(np.where(ok, flux, 0.0).astype(np.float64), pad).reshape(-1, k)
    w_b = w.sum(axis=1)
    f_b = (w * f).sum(axis=1) / np.where(w_b > 0.0, w_b, 1.0)
    lam_b, res_b = (
        np.pad(a.astype(np.float64), pad, mode="edge").reshape(-1, k).mean(axis=1)
        for a in (lam, res_r)
    )
    return (
        lam_b.astype(np.float32),
        f_b.astype(np.float32),
        w_b.astype(np.float32),
        res_b.astype(np.float32),
    )


def _parse_spec_npz(raw: bytes) -> SpecRecord:
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        lam, flux, ivar, res_r = _rebin_spectrum(
            np.asarray(z["lam_um"], dtype=np.float32),
            np.asarray(z["flux"], dtype=np.float32),
            np.asarray(z["ivar"], dtype=np.float32),
            np.asarray(z["res_r"], dtype=np.float32),
        )
        return SpecRecord(
            lam_um=lam,
            flux=flux,
            ivar=ivar,
            res_r=res_r,
            ra_deg=float(z["ra_deg"]),
            dec_deg=float(z["dec_deg"]),
            sn50=float(z["sn50"]),
            z_spec=float(z["z_spec"]),
            grade=int(z["grade"]),
            spec_id=str(z["spec_id"]),
        )


def _is_blind_record(guard: SplitManifest, rec: SpecRecord) -> bool:
    return bool(
        guard.is_blind_locked(np.array([rec.ra_deg]), np.array([rec.dec_deg]))[0]
    )


def _iter_tar_spec_records(tar_path: Path) -> list[SpecRecord]:
    out: list[SpecRecord] = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.name.endswith(".npz"):
                continue
            fh = tf.extractfile(member)
            if fh is not None:
                out.append(_parse_spec_npz(fh.read()))
    return out


def _shuffled_shard_urls(manifest_path: Path, split: str) -> list[str]:
    urls: list[str] = list(
        json.loads(manifest_path.read_text(encoding="utf-8")).get(split, [])
    )
    if len(urls) <= 1:
        return urls
    # Shards sort by field name, so a capped read in order would drop whole fields.
    order = np.random.default_rng(SHARD_SHUFFLE_SEED).permutation(len(urls))
    return [urls[int(i)] for i in order]


def load_nirspec_records(
    manifest_path: Path,
    *,
    fifo_dir: Path,
    split: str = "train",
    max_records: int = 40000,
) -> list[SpecRecord]:
    """Load non-blind NIRSpec 1D spectrum records from a tar shard manifest."""
    urls = _shuffled_shard_urls(manifest_path, split)
    pairs = [(f"{split}_{i:04d}.tar", u) for i, u in enumerate(urls)]
    guard = SplitManifest(list(DEFAULT_BLIND_HOLDOUTS))
    records: list[SpecRecord] = []
    n_locked = 0
    capped = False
    for tar_path in stream_shards_fifo(pairs, fifo_dir=fifo_dir, max_slots=4):
        for rec in _iter_tar_spec_records(tar_path):
            if _is_blind_record(guard, rec):
                n_locked += 1
                continue
            if len(records) >= max_records:
                capped = True
                break
            records.append(rec)
        if capped:
            break
    if capped:
        sys.stderr.write(
            f"[tierb.stage_e2] reached max_records={max_records} across "
            f"{len(urls)} shuffled {split} shard(s); remaining spectra skipped\n"
        )
        sys.stderr.flush()
    if n_locked > 0:
        sys.stderr.write(f"[tierb.stage_e2] dropped {n_locked} blind-locked spectra\n")
        sys.stderr.flush()
    return records


def collate_spec_batch(
    records: list[SpecRecord], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length 1D spectra into contiguous (B, L) tensors."""
    bsz = len(records)
    max_len = max((len(r.lam_um) for r in records), default=16)
    flux = np.zeros((bsz, max_len), dtype=np.float32)
    ivar = np.zeros((bsz, max_len), dtype=np.float32)
    lam = np.ones((bsz, max_len), dtype=np.float32)
    res_r = np.full((bsz, max_len), 100.0, dtype=np.float32)
    for i, r in enumerate(records):
        ln = len(r.lam_um)
        flux[i, :ln], ivar[i, :ln] = r.flux, r.ivar
        lam[i, :ln], res_r[i, :ln] = r.lam_um, r.res_r
    return (
        torch.from_numpy(flux).to(device),
        torch.from_numpy(ivar).to(device),
        torch.from_numpy(lam).to(device),
        torch.from_numpy(res_r).to(device),
    )


def _autocast(dev: torch.device) -> torch.amp.autocast:
    return torch.amp.autocast(
        device_type=dev.type,
        dtype=torch.bfloat16,
        enabled=dev.type == "cuda"
        and bool(torch.cuda.is_bf16_supported(including_emulation=False)),
    )


def _mask_ivar_view(ivar: torch.Tensor, drop_prob: float) -> torch.Tensor:
    keep = torch.rand_like(ivar) >= drop_prob
    row_ok = (keep & (ivar > 0.0)).any(dim=1, keepdim=True)
    return torch.where(row_ok & keep, ivar, torch.where(row_ok, 0.0, ivar))


def _pretrain_step(
    enc: OmniSpectraEncoder,
    head: tuple[nn.Parameter, nn.Parameter, torch.optim.Optimizer],
    *,
    batch: list[SpecRecord],
    dev: torch.device,
) -> float | None:
    log_temp, bias, opt = head
    flux, ivar, lam, res_r = collate_spec_batch(batch, dev)
    opt.zero_grad(set_to_none=True)
    with _autocast(dev):
        z_a = enc(flux, _mask_ivar_view(ivar, MASK_DROP_PROB), lam_um=lam, res_r=res_r)
        z_b = enc(flux, _mask_ivar_view(ivar, MASK_DROP_PROB), lam_um=lam, res_r=res_r)
        loss = ipsw_siglip_loss(z_a, z_b, log_temp=log_temp, bias=bias)
    return step_grad_finite(enc.parameters(), opt, loss, label="e2a")


def pretrain_omnispectra(  # noqa: PLR0913 Seed is an optional keyword argument.
    records: list[SpecRecord],
    *,
    preset: str = "omni_12m",
    steps: int = 1200,
    batch_size: int = 64,
    device: torch.device | None = None,
    seed: int = 42,
) -> tuple[OmniSpectraEncoder, float]:
    """Run self-supervised multi-view masked contrastive pretraining for OmniSpectra."""
    dev = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    enc = OmniSpectraEncoder(SPECTRAL_PRESETS[preset]).to(dev)
    if steps <= 0 or len(records) < MIN_CONTRASTIVE_ROWS:
        return enc, 0.0
    log_temp = nn.Parameter(torch.tensor(SIGLIP_INIT_LOG_TEMP, device=dev))
    bias = nn.Parameter(torch.tensor(SIGLIP_INIT_BIAS, device=dev))
    opt = torch.optim.AdamW(
        [*enc.parameters(), log_temp, bias], lr=3e-4, weight_decay=0.02
    )
    rng = np.random.default_rng(seed)
    last_loss, bad_steps = float("nan"), 0
    for step in range(steps):
        lr_val = scheduled_lr(step, steps, 3e-4)
        for grp in opt.param_groups:
            grp["lr"] = lr_val
        pick = rng.choice(
            len(records), size=min(batch_size, len(records)), replace=False
        )
        step_loss = _pretrain_step(
            enc,
            (log_temp, bias, opt),
            batch=[records[int(i)] for i in pick],
            dev=dev,
        )
        if step_loss is None:
            bad_steps += 1
            if bad_steps > MAX_NONFINITE_STEPS:
                msg = f"OmniSpectra pretraining hit {bad_steps} non-finite steps."
                raise RuntimeError(msg)
            continue
        last_loss, bad_steps = step_loss, 0
        if (step + 1) in {1, steps} or (step + 1) % 100 == 0:
            sys.stdout.write(
                f"[e2a] step={step + 1}/{steps} loss={last_loss:.4f} lr={lr_val:.2e}\n"
            )
            sys.stdout.flush()
    return enc, last_loss


def _match_tar_members(
    tar_path: Path,
    tree: Any,  # noqa: ANN401 The scipy cKDTree generic differs across stubs.
    *,
    chord: float,
    limit: int,
) -> list[tuple[bytes, int]]:
    hits: list[tuple[bytes, int]] = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.name.endswith(".npz"):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw = fh.read()
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                xyz = sky_xyz(
                    np.array([float(z["ra_deg"])], dtype=np.float64),
                    np.array([float(z["dec_deg"])], dtype=np.float64),
                )[0]
            dist, idx = tree.query(xyz, k=1)
            if float(dist) <= chord:
                hits.append((raw, int(idx)))
                if len(hits) >= limit:
                    break
    return hits


def match_image_spec_pairs(
    img_manifest: Path,
    records: list[SpecRecord],
    *,
    fifo_dir: Path,
    split: str = "train",
    max_pairs: int = 12000,
) -> list[tuple[bytes, int]]:
    """Cross-match JWST cutout shards against NIRSpec records within 0.35 arcsec."""
    if not records:
        return []
    tree = cKDTree(
        sky_xyz(
            np.array([r.ra_deg for r in records], dtype=np.float64),
            np.array([r.dec_deg for r in records], dtype=np.float64),
        )
    )
    chord = chord_from_arcsec(MATCH_RADIUS_ARCSEC)
    urls = _shuffled_shard_urls(img_manifest, split)
    pairs = [(f"{split}_{i:04d}.tar", u) for i, u in enumerate(urls)]
    matched: list[tuple[bytes, int]] = []
    capped = False
    for tar_path in stream_shards_fifo(pairs, fifo_dir=fifo_dir, max_slots=4):
        rem = max_pairs - len(matched)
        if rem <= 0:
            capped = True
            break
        hits = _match_tar_members(tar_path, tree, chord=chord, limit=rem + 1)
        if len(hits) > rem:
            matched.extend(hits[:rem])
            capped = True
            break
        matched.extend(hits)
    if capped:
        sys.stderr.write(
            f"[tierb.stage_e2] reached max_pairs={max_pairs} across "
            f"{len(urls)} shuffled {split} shard(s); remaining matches skipped\n"
        )
        sys.stderr.flush()
    return matched


@dataclass(frozen=True)
class _AlignSet:
    raws: list[bytes]
    z_spec: torch.Tensor
    weights: torch.Tensor
    source: Ints
    train_idx: Ints


def _sky_source_labels(records: list[SpecRecord]) -> Ints:
    xyz = sky_xyz(
        np.array([r.ra_deg for r in records], dtype=np.float64),
        np.array([r.dec_deg for r in records], dtype=np.float64),
    )
    links = cKDTree(xyz).query_pairs(
        r=chord_from_arcsec(MATCH_RADIUS_ARCSEC), output_type="ndarray"
    )
    graph = coo_matrix(
        (np.ones(len(links), dtype=np.float64), (links[:, 0], links[:, 1])),
        shape=(len(records), len(records)),
    )
    _, labels = connected_components(graph, directed=False)
    return np.asarray(labels, dtype=np.intp)


def _split_by_source(source: Ints, rng: np.random.Generator) -> tuple[Ints, Ints]:
    """Split pair rows into train and validation sets that share no sky source."""
    groups = rng.permutation(np.unique(source))
    n_val = min(
        max(MIN_CONTRASTIVE_ROWS, round(VAL_SOURCE_FRACTION * len(groups))),
        len(groups) - MIN_CONTRASTIVE_ROWS,
    )
    if len(source) < MIN_PAIRS_FOR_VAL or n_val < MIN_CONTRASTIVE_ROWS:
        return np.arange(len(source), dtype=np.intp), np.empty(0, dtype=np.intp)
    is_val = np.isin(source, groups[:n_val])
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def _pick_unique_sources(data: _AlignSet, rng: np.random.Generator) -> Ints:
    # SigLIP treats every off-diagonal pair as a negative, so a repeated source would
    # push an object away from its own spectrum.
    perm = rng.permutation(data.train_idx)
    _, first = np.unique(data.source[perm], return_index=True)
    size = min(ALIGN_BATCH_SIZE, len(first))
    return np.asarray(perm[rng.choice(first, size=size, replace=False)], dtype=np.intp)


@torch.no_grad()
def _frozen_layer_tokens(
    backbone: JWSTFoundationBackbone, samples: list[dict[str, torch.Tensor]]
) -> tuple[list[torch.Tensor], torch.Tensor]:
    dev = next(backbone.parameters()).device
    chunks: list[list[torch.Tensor]] = []
    pads: list[torch.Tensor] = []
    for start in range(0, len(samples), FROZEN_MICRO_BATCH):
        packed = move_packed(
            collate_packed(samples[start : start + FROZEN_MICRO_BATCH]), dev
        )
        with _autocast(dev):
            _, r_dict, pad_valid = backbone.forward_tokens(
                packed, spatial_mask=None, return_readouts=True
            )
        chunks.append([r_dict[k] for k in backbone.cfg.readout_layers])
        pads.append(pad_valid)
    return [torch.cat(layer) for layer in zip(*chunks, strict=True)], torch.cat(pads)


def _align_step(
    readout: FrozenInlineSpectralReadout,
    head: tuple[nn.Parameter, nn.Parameter, torch.optim.Optimizer],
    *,
    frozen: tuple[list[torch.Tensor], torch.Tensor],
    targets: tuple[torch.Tensor, torch.Tensor],
) -> float | None:
    log_temp, bias, opt = head
    z_spec, weights = targets
    opt.zero_grad(set_to_none=True)
    with _autocast(z_spec.device):
        loss = ipsw_siglip_loss(
            readout(*frozen),
            z_spec,
            sample_weights=weights,
            log_temp=log_temp,
            bias=bias,
        )
    return step_grad_finite(readout.parameters(), opt, loss, label="e2b")


def _fit_readout(
    backbone: JWSTFoundationBackbone,
    readout: FrozenInlineSpectralReadout,
    data: _AlignSet,
    *,
    steps: int,
    rng: np.random.Generator,
) -> float:
    dev = data.z_spec.device
    log_temp = nn.Parameter(torch.tensor(SIGLIP_INIT_LOG_TEMP, device=dev))
    bias = nn.Parameter(torch.tensor(SIGLIP_INIT_BIAS, device=dev))
    opt = torch.optim.AdamW(
        [*readout.parameters(), log_temp, bias], lr=ALIGN_LR, weight_decay=0.02
    )
    last_loss, bad_steps = float("nan"), 0
    for step in range(steps):
        lr_val = scheduled_lr(step, steps, ALIGN_LR)
        for grp in opt.param_groups:
            grp["lr"] = lr_val
        pick = _pick_unique_sources(data, rng)
        samples = [
            unpack_sample_dict(data.raws[int(i)], d4_k=int(rng.integers(0, 8)))
            for i in pick
        ]
        rows = torch.from_numpy(pick).to(dev)
        step_loss = _align_step(
            readout,
            (log_temp, bias, opt),
            frozen=_frozen_layer_tokens(backbone, samples),
            targets=(data.z_spec[rows], data.weights[rows]),
        )
        if step_loss is None:
            bad_steps += 1
            if bad_steps > MAX_NONFINITE_STEPS:
                msg = f"Readout alignment hit {bad_steps} non-finite steps."
                raise RuntimeError(msg)
            continue
        last_loss, bad_steps = step_loss, 0
        if (step + 1) in {1, steps} or (step + 1) % 100 == 0:
            sys.stdout.write(
                f"[e2b] step={step + 1}/{steps} batch={len(pick)} "
                f"loss={last_loss:.4f} lr={lr_val:.2e}\n"
            )
            sys.stdout.flush()
    return last_loss


def _source_recall(z_img: Float32s, z_spec: Float32s, source: Ints) -> dict[str, float]:
    """Compute image-to-spectrum recall@k, ranking each source by its best spectrum."""
    groups, own = np.unique(source, return_inverse=True)
    best = np.full((len(groups), len(own)), -np.inf, dtype=np.float32)
    np.maximum.at(best, own, z_spec @ z_img.T)
    # Ties and NaN count against the query, so collapsed embeddings cannot score well.
    rank = np.sum(~(best < best[own, np.arange(len(own))]), axis=0) - 1
    return {f"val_recall_at_{k}": float(np.mean(rank < k)) for k in RECALL_KS}


@torch.no_grad()
def encode_image_readouts(
    backbone: JWSTFoundationBackbone,
    readout: FrozenInlineSpectralReadout,
    raws: list[bytes],
) -> Float32s:
    """Encode packed cutouts into unit-normalised, rotation-averaged embeddings."""
    out_dim = cast("nn.Linear", readout.head[-1]).out_features
    chunks: list[Float32s] = [np.zeros((0, out_dim), dtype=np.float32)]
    for start in range(0, len(raws), FROZEN_MICRO_BATCH):
        sub = raws[start : start + FROZEN_MICRO_BATCH]
        views = [
            readout(
                *_frozen_layer_tokens(
                    backbone, [unpack_sample_dict(raw, d4_k=k) for raw in sub]
                )
            )
            for k in range(NUM_ROTATIONS)
        ]
        z = nn.functional.normalize(torch.stack(views).float().mean(dim=0), dim=-1)
        chunks.append(np.asarray(z.cpu().numpy(), dtype=np.float32))
    return np.concatenate(chunks, axis=0)


def align_frozen_readout(  # noqa: PLR0913 Seed is an optional keyword argument.
    backbone: JWSTFoundationBackbone,
    omni: OmniSpectraEncoder,
    *,
    pairs: list[tuple[bytes, int]],
    records: list[SpecRecord],
    steps: int = 800,
    seed: int = 42,
) -> tuple[FrozenInlineSpectralReadout, dict[str, float]]:
    """Train only the readout, against frozen Engine 1 tokens and frozen spectra.

    Returns:
        The readout and its statistics, including source-disjoint validation recall.
        Recall is NaN when there are too few pairs or sources to hold any out.
    """
    dev = next(backbone.parameters()).device
    backbone.eval().requires_grad_(requires_grad=False)
    readout = FrozenInlineSpectralReadout(
        backbone.cfg.embed_dim,
        out_dim=omni.cfg.out_dim,
        num_layers=len(backbone.cfg.readout_layers),
    ).to(dev)
    stats: dict[str, float] = dict.fromkeys(
        ("last_loss", "train_sources", "val_sources"), 0.0
    )
    stats["pairs"] = float(len(pairs))
    stats.update({f"val_recall_at_{k}": float("nan") for k in RECALL_KS})
    if len(pairs) < MIN_CONTRASTIVE_ROWS:
        return readout, stats
    split_rng = np.random.default_rng(7)
    matched = [records[j] for _, j in pairs]
    source = _sky_source_labels(matched)
    train_idx, val_idx = _split_by_source(source, split_rng)
    stats["train_sources"] = float(len(np.unique(source[train_idx])))
    stats["val_sources"] = float(len(np.unique(source[val_idx])))
    if stats["train_sources"] < MIN_CONTRASTIVE_ROWS:
        return readout, stats
    z_spec = encode_nirspec_gallery(omni, matched)
    data = _AlignSet(
        raws=[raw for raw, _ in pairs],
        z_spec=torch.from_numpy(z_spec).to(dev),
        weights=torch.tensor(
            [2.0 if r.grade >= GRADE_HIGH else 1.0 for r in matched], device=dev
        ),
        source=source,
        train_idx=train_idx,
    )
    stats["last_loss"] = _fit_readout(
        backbone, readout, data, steps=steps, rng=np.random.default_rng(seed)
    )
    if len(val_idx) > 0:
        z_val = encode_image_readouts(
            backbone, readout, [data.raws[int(i)] for i in val_idx]
        )
        stats.update(_source_recall(z_val, z_spec[val_idx], source[val_idx]))
    return readout, stats


@torch.no_grad()
def encode_nirspec_gallery(
    omni: OmniSpectraEncoder, records: list[SpecRecord], *, batch_size: int = 128
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Encode all reference NIRSpec spectra into unit-normalised float32 embeddings."""
    dev = next(omni.parameters()).device
    omni.eval()
    chunks: list[np.ndarray[Any, np.dtype[np.float32]]] = []
    for start in range(0, len(records), batch_size):
        sub = records[start : start + batch_size]
        flux, ivar, lam, res_r = collate_spec_batch(sub, dev)
        z = omni(flux, ivar, lam_um=lam, res_r=res_r).float().cpu().numpy()
        chunks.append(np.asarray(z, dtype=np.float32))
    return (
        np.concatenate(chunks, axis=0)
        if chunks
        else np.zeros((0, omni.cfg.out_dim), dtype=np.float32)
    )


_file_sha256 = file_sha256
_git_sha = git_sha


def _load_frozen_backbone(
    preset: str, ckpt_path: Path, dev: torch.device
) -> JWSTFoundationBackbone:
    model = JWSTFoundationBackbone(BACKBONE_PRESETS[preset]).to(dev)
    load_backbone_checkpoint(model, ckpt_path, preset=preset)
    return model.eval().requires_grad_(requires_grad=False)


def _build_gallery(
    omni: OmniSpectraEncoder,
    records: list[SpecRecord],
    z_img_ref: Float32s,
) -> dict[str, Any]:
    """Build the gallery from grade 3 spectra, or from all spectra if none exist."""
    high = [r for r in records if r.grade >= GRADE_HIGH]
    rows = high or records
    return {
        "z_spec": encode_nirspec_gallery(omni, rows),
        "z_img_ref": z_img_ref,
        "ra_deg": np.array([r.ra_deg for r in rows], dtype=np.float64),
        "dec_deg": np.array([r.dec_deg for r in rows], dtype=np.float64),
        "sn50": np.array([r.sn50 for r in rows], dtype=np.float32),
        "z_spec_val": np.array([r.z_spec for r in rows], dtype=np.float32),
        "grade": np.array([r.grade for r in rows], dtype=np.int32),
        "spec_id": np.array([r.spec_id for r in rows]),
        "gallery_grade_filtered": bool(high),
    }


def _save_and_upload_e2(
    work_dir: Path,
    payload: dict[str, Any],
    *,
    gallery: dict[str, Any],
    hf_repo: str | None,
) -> None:
    ckpt_dst = work_dir / "engine2_omni_readout.pt"
    gal_dst = work_dir / "nirspec_gallery.npz"
    torch.save(payload, ckpt_dst)
    np.savez_compressed(gal_dst, **gallery)
    if hf_repo:
        api = HfApi(token=hf_token_for_repo(hf_repo))
        api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
        for fpath in (ckpt_dst, gal_dst):
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fpath.name,
                repo_id=hf_repo,
                repo_type="model",
            )


def _parse_e2_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m jwst_peculiar.tierb.stage_e2")
    p.add_argument(
        "--backbone-preset", choices=tuple(BACKBONE_PRESETS), default="vit_l_plus_36"
    )
    p.add_argument(
        "--spectral-preset", choices=tuple(SPECTRAL_PRESETS), default="omni_12m"
    )
    p.add_argument("--backbone-ckpt", type=Path, required=True)
    p.add_argument("--img-manifest", type=Path, required=True)
    p.add_argument("--nirspec-manifest", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=Path("/content/tierb_e2"))
    p.add_argument("--pretrain-steps", type=int, default=1200)
    p.add_argument("--omni-init", type=Path, default=None)
    p.add_argument("--align-steps", type=int, default=800)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hf-repo", type=str, default=None)
    return p.parse_args(argv)


def _load_or_pretrain_omni(
    args: argparse.Namespace, records: list[SpecRecord], dev: torch.device
) -> tuple[OmniSpectraEncoder, float | None]:
    if args.omni_init is None:
        return pretrain_omnispectra(
            records,
            preset=args.spectral_preset,
            steps=args.pretrain_steps,
            device=dev,
            seed=args.seed,
        )
    if not args.omni_init.exists():
        msg = f"OmniSpectra checkpoint does not exist: {args.omni_init}"
        raise FileNotFoundError(msg)
    omni = OmniSpectraEncoder(SPECTRAL_PRESETS[args.spectral_preset]).to(dev)
    raw = torch.load(args.omni_init, map_location="cpu", weights_only=True)
    if isinstance(raw, dict):
        saved_preset = raw.get("spectral_preset")
        if (
            isinstance(saved_preset, str)
            and saved_preset
            and saved_preset != args.spectral_preset
        ):
            msg = (
                f"{args.omni_init} was trained for {saved_preset!r}, "
                f"not {args.spectral_preset!r}."
            )
            raise ValueError(msg)
    omni.load_state_dict(raw.get("omni", raw) if isinstance(raw, dict) else raw)
    return omni, None


def _align_and_build_gallery(
    args: argparse.Namespace,
    records: list[SpecRecord],
    *,
    omni: OmniSpectraEncoder,
    dev: torch.device,
) -> tuple[FrozenInlineSpectralReadout, dict[str, Any], dict[str, float], str]:
    # Hash before loading so a rolling checkpoint cannot drift during alignment.
    backbone_sha = _file_sha256(args.backbone_ckpt)
    backbone = _load_frozen_backbone(args.backbone_preset, args.backbone_ckpt, dev)
    pairs = match_image_spec_pairs(
        args.img_manifest, records, fifo_dir=args.work_dir / "fifo_img", split="train"
    )
    readout, align_stats = align_frozen_readout(
        backbone,
        omni,
        pairs=pairs,
        records=records,
        steps=args.align_steps,
        seed=args.seed,
    )
    if align_stats["train_sources"] < MIN_CONTRASTIVE_ROWS:
        msg = (
            f"Only {int(align_stats['train_sources'])} matched training sources; "
            f"need at least {MIN_CONTRASTIVE_ROWS} to fit the spectral readout."
        )
        raise RuntimeError(msg)
    gallery = _build_gallery(
        omni,
        records,
        encode_image_readouts(backbone, readout, [p[0] for p in pairs]),
    )
    return readout, gallery, align_stats, backbone_sha


def _checkpoint_omni(
    work_dir: Path, omni: OmniSpectraEncoder, *, preset: str, hf_repo: str | None
) -> None:
    dst = work_dir / "omni_pretrained.pt"
    with written(dst) as tmp:
        torch.save({"spectral_preset": preset, "omni": omni.state_dict()}, tmp)
    if hf_repo:
        try:
            api = HfApi(token=hf_token_for_repo(hf_repo))
            api.create_repo(
                repo_id=hf_repo, repo_type="model", private=True, exist_ok=True
            )
            api.upload_file(
                path_or_fileobj=str(dst),
                path_in_repo=dst.name,
                repo_id=hf_repo,
                repo_type="model",
            )
        except Exception as exc:  # noqa: BLE001 Backup upload is best-effort.
            sys.stderr.write(f"[e2] omni backup upload failed: {exc!r}\n")


def main(argv: list[str] | None = None) -> int:
    """Run the CLI for Engine 2 OmniSpectra and frozen E1 SigLIP alignment."""
    args = _parse_e2_args(argv)
    torch.manual_seed(args.seed)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_nirspec_records(
        args.nirspec_manifest, fifo_dir=args.work_dir / "fifo_spec", split="train"
    )
    if not records:
        msg = "No NIRSpec records remain after blind-field lockout."
        raise RuntimeError(msg)
    omni, pre_loss = _load_or_pretrain_omni(args, records, dev)
    if args.omni_init is None and args.pretrain_steps > 0:
        _checkpoint_omni(
            args.work_dir, omni, preset=args.spectral_preset, hf_repo=args.hf_repo
        )
    readout, gallery, align_stats, backbone_sha = _align_and_build_gallery(
        args, records, omni=omni, dev=dev
    )
    summary = {
        "pretrain_loss": pre_loss,
        "align_stats": align_stats,
        "gallery_grade_filtered": gallery["gallery_grade_filtered"],
        "backbone_sha256": backbone_sha,
        "git_sha": _git_sha(),
        "seed": args.seed,
    }
    _save_and_upload_e2(
        args.work_dir,
        {
            "spectral_preset": args.spectral_preset,
            "backbone_preset": args.backbone_preset,
            "omni": omni.state_dict(),
            "readout": readout.state_dict(),
            **summary,
        },
        gallery=gallery,
        hf_repo=args.hf_repo,
    )
    summary["records"] = len(records)
    summary["matched_pairs"] = int(align_stats["pairs"])
    summary["gallery_spectra"] = len(gallery["spec_id"])
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
