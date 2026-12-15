"""Provide cloud runners for Engine 3, Engine 4, and Blind Eval.

Engine 3 covers het_35m and 3C, and Engine 4 covers the SAE and Manifold.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile
from typing import Any, cast

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from jwst_peculiar.tierb.backbone import (
    BACKBONE_PRESETS,
    JWSTFoundationBackbone,
    PackedBandInputs,
    apply_d4_transform,
    derive_four_channel_inputs,
)
from jwst_peculiar.tierb.cloud import scheduled_lr, stream_shards_fifo
from jwst_peculiar.tierb.harvest import collate_packed, unpack_sample_dict
from jwst_peculiar.tierb.manifold import (
    BatchTopKSAE,
    ConceptPairSurprisal,
    DeconfoundedReferenceIndex,
    MidPCResidualModel,
    NonCircularTensionMLP,
    ReferenceMetadata,
)
from jwst_peculiar.tierb.residuals import (
    RESIDUAL_PRESETS,
    HeteroscedasticResidualUNet,
    LocalizationContext,
    azimuthal_host_subtract,
    direct_heteroscedastic_nll,
    make_guarded_checkerboard_masks,
    whitened_localization_maps,
)
from jwst_peculiar.tierb.spectral import (
    SPECTRAL_PRESETS,
    FrozenInlineSpectralReadout,
    nonparametric_nirspec_retrieval,
)
from jwst_peculiar.triage import evt_surprise, split_budget_queue

MAX_BANDS_PER_STEP = 64
VIB_KL_WEIGHT = 1e-4
NUM_C4_VIEWS = 4
MEDIUM_BAND_LOG_BW = -1.5
INFER_BATCH_SIZE = 32
TARGET_MATCH_ARCSEC = 2.0
ART_VALID_FRAC_MAX = 0.85
ART_ENRICH_RATIO_MIN = 4.0
KNOWN_BLIND_TARGETS: tuple[tuple[str, float, float], ...] = (
    ("Shabgard_BD", 150.08825, 2.26492),
    ("CAPERS_LRD_z9", 150.13567, 2.25783),
    ("CW_LRD_z10", 150.09721, 2.22658),
    ("Cosmic_Owl", 150.10729, 2.23836),
)


@dataclass(frozen=True)
class ExtractedArchive:
    """Hold extracted Tier B embeddings and instrumental covariates.

    The archive also includes the extracted physics features.
    """

    sample_ids: list[str]
    field_names: list[str]
    ra_deg: np.ndarray[Any, np.dtype[np.float64]]
    dec_deg: np.ndarray[Any, np.dtype[np.float64]]
    z_cls: np.ndarray[Any, np.dtype[np.float32]]
    z_spec: np.ndarray[Any, np.dtype[np.float32]]
    u_obs: np.ndarray[Any, np.dtype[np.float64]]
    e3c_scores: np.ndarray[Any, np.dtype[np.float32]]
    phot_vec: np.ndarray[Any, np.dtype[np.float32]]


@dataclass(frozen=True)
class ExtractOptions:
    """Control Engine 4 and Blind archive extraction options."""

    work_dir: Path
    split: str = "train"
    max_objects: int = 80000
    compute_e3c: bool = False


def _move_packed_dev(packed: PackedBandInputs, dev: torch.device) -> PackedBandInputs:
    return PackedBandInputs(
        flux_ref=packed.flux_ref.to(dev),
        wht_cal=packed.wht_cal.to(dev),
        m_opt=packed.m_opt.to(dev),
        batch_idx=packed.batch_idx.to(dev),
        stream_id=packed.stream_id.to(dev),
        band_slot=packed.band_slot.to(dev),
        batch_size=packed.batch_size,
    )


def _build_het_step_inputs(
    packed: PackedBandInputs,
    masks: tuple[torch.Tensor, torch.Tensor],
    *,
    use_vib: bool,
    phase: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    score_m, ctx_m = masks
    n_take = min(packed.flux_ref.shape[0], MAX_BANDS_PER_STEP)
    flux, wht, meta = (
        packed.flux_ref[:n_take],
        packed.wht_cal[:n_take],
        packed.m_opt[:n_take],
    )
    x4 = derive_four_channel_inputs(flux, wht)
    var_a = 1.0 / (wht.clamp(min=1e-6) * (100.0 + flux.square()))
    if use_vib:
        return x4, meta, x4[:, 0], var_a, (wht > 0.0).float()
    c_mask = ctx_m[phase][None, None, :, :].to(dtype=x4.dtype)
    s_mask = score_m[phase][None, :, :].to(dtype=torch.float32) * (wht > 0.0).float()
    return x4 * (1.0 - c_mask), meta, x4[:, 0], var_a, s_mask


def _engine3_one_step(
    model: HeteroscedasticResidualUNet,
    opt: torch.optim.Optimizer,
    *,
    packed: PackedBandInputs,
    masks: tuple[torch.Tensor, torch.Tensor],
    step: int,
) -> float:
    dev = next(model.parameters()).device
    use_vib = (step % 2) == 0
    x_in, meta, y_obs, var_a, mask = _build_het_step_inputs(
        _move_packed_dev(packed, dev), masks, use_vib=use_vib, phase=(step // 2) % 4
    )
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(
        device_type=dev.type,
        dtype=torch.bfloat16,
        enabled=(dev.type == "cuda" and bool(torch.cuda.is_bf16_supported())),
    ):
        mu, log_var, kl = model(x_in, meta, use_vib=use_vib)
        loss = direct_heteroscedastic_nll(y_obs, mu, log_var, var_alea=var_a, mask=mask)
        if use_vib:
            loss = (
                loss
                + VIB_KL_WEIGHT * (kl - model.cfg.target_kl_nats).clamp(min=0.0).mean()
            )
    loss.backward()  # type: ignore[no-untyped-call]
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


def train_engine3_het(
    manifest_path: Path,
    *,
    preset: str = "het_35m",
    steps: int = 3000,
    work_dir: Path,
    device: torch.device | None = None,
) -> tuple[HeteroscedasticResidualUNet, dict[str, float]]:
    """Train the Engine 3 dual-mode VIB and 2-px checkerboard heteroscedastic U-Net."""
    from jwst_peculiar.tierb.harvest import (  # noqa: PLC0415 Avoid a circular import.
        iter_packed_shard_batches,
    )

    dev = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = HeteroscedasticResidualUNet(RESIDUAL_PRESETS[preset]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.02)
    sc_np, cx_np = make_guarded_checkerboard_masks(64, 64)
    masks = (torch.from_numpy(sc_np).to(dev), torch.from_numpy(cx_np).to(dev))
    b_iter = iter_packed_shard_batches(
        manifest_path,
        fifo_dir=work_dir / "fifo_e3",
        batch_size=2 if preset == "tiny" else 8,
        split="train",
    )
    last_loss = 0.0
    for step in range(steps):
        lr_val = scheduled_lr(step, steps, 3e-4)
        for grp in opt.param_groups:
            grp["lr"] = lr_val
        last_loss = _engine3_one_step(
            model, opt, packed=next(b_iter), masks=masks, step=step
        )
        if (step + 1) in {1, steps} or (step + 1) % 100 == 0:
            sys.stdout.write(
                f"[e3] step={step + 1}/{steps} loss={last_loss:.4f} lr={lr_val:.2e}\n"
            )
            sys.stdout.flush()
    return model, {"steps": float(steps), "last_loss": last_loss}


def _compute_phot_bins(
    flux: np.ndarray[Any, Any], wht: np.ndarray[Any, Any], lam_log: np.ndarray[Any, Any]
) -> np.ndarray[Any, np.dtype[np.float32]]:
    core = np.where(wht[:, 28:36, 28:36] > 0.0, flux[:, 28:36, 28:36], np.nan)
    core_f = np.nan_to_num(np.nanmean(core, axis=(1, 2)), nan=0.0)
    edges = np.array([-2.0, -0.35, 0.15, 0.65, 3.0])
    phot = np.zeros(4, dtype=np.float32)
    for b_i in range(4):
        sel = (lam_log >= edges[b_i]) & (lam_log < edges[b_i + 1])
        if np.any(sel):
            phot[b_i] = float(np.arcsinh(np.median(core_f[sel]) / 10.0))
    return phot


def _spike_anisotropy(snr: np.ndarray[Any, Any]) -> float:
    """Estimate diffraction-spike or satellite-trail anisotropy in [0, 1]."""
    img = np.max(snr, axis=0)
    tot = float(np.sum(img)) + 1e-6
    row_p = float(np.max(np.sum(img, axis=1)))
    col_p = float(np.max(np.sum(img, axis=0)))
    return min(1.0, max(row_p, col_p) / tot)


def _sample_u_obs_and_phot(
    sample: dict[str, torch.Tensor],
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float32]]
]:
    flux, wht, m_opt = (
        sample["flux"].numpy(),
        sample["wht"].numpy(),
        sample["m_opt"].numpy(),
    )
    valid = (wht > 0.0) & np.isfinite(flux)
    snr = np.where(valid, np.abs(flux) * np.sqrt(np.maximum(wht, 0.0)), 0.0)
    lam_log, fwhm_log = m_opt[:, 0], m_opt[:, 2]
    u = np.array(
        [
            float(np.log1p(np.percentile(snr, 95))),
            float(np.median(m_opt[:, 4])),
            float(np.std(np.log1p(np.maximum(wht, 0.0)))),
            float(np.mean(valid)),
            float(np.min(fwhm_log)),
            float(np.max(fwhm_log)),
            float(np.min(lam_log)),
            float(np.max(lam_log)),
            float(len(m_opt)),
            float(np.sum(m_opt[:, 1] < MEDIUM_BAND_LOG_BW)),
            float(np.any(lam_log > math.log(5.0 / 2.0))),
            float(np.median(m_opt[:, 3])),
            _spike_anisotropy(snr),
        ],
        dtype=np.float64,
    )
    return u, _compute_phot_bins(flux, wht, lam_log)


def _quick_e3c_max_scores(
    sample: dict[str, torch.Tensor],
) -> np.ndarray[Any, np.dtype[np.float32]]:
    flux, wht = sample["flux"].numpy()[:4], sample["wht"].numpy()[:4]
    if flux.shape[0] == 0:
        return np.zeros(4, dtype=np.float32)
    rk = np.zeros((9, 9), dtype=np.float64)
    rk[4, 4] = 1.0
    ctx = LocalizationContext(
        autocorr_9x9=rk, fwhm_px=np.full(flux.shape[0], 2.0, dtype=np.float64)
    )
    maps = whitened_localization_maps(
        flux, azimuthal_host_subtract(flux, wht), wht, ctx=ctx
    )
    return np.array(
        [
            float(np.max(np.abs(maps["s_pt"]))),
            float(np.max(maps["s_arc"])),
            float(np.max(maps["z_chi2"])),
            float(np.max(np.abs(maps["s_chrom"]))),
        ],
        dtype=np.float32,
    )


def _load_backbone_and_readout(
    preset: str,
    backbone_ckpt: Path,
    *,
    e2_ckpt: Path | None,
    dev: torch.device,
) -> tuple[JWSTFoundationBackbone, FrozenInlineSpectralReadout | None]:
    model = JWSTFoundationBackbone(BACKBONE_PRESETS[preset]).to(dev)
    if backbone_ckpt.suffix == ".safetensors":
        model.load_state_dict(load_file(str(backbone_ckpt), device="cpu"), strict=False)
    else:
        st = torch.load(backbone_ckpt, map_location="cpu", weights_only=True)
        sd = cast("dict[str, torch.Tensor]", st.get("student", st))
        model.load_state_dict(sd, strict=False)
    model.eval().requires_grad_(requires_grad=False)
    if e2_ckpt is None or not e2_ckpt.exists():
        return model, None
    st2 = torch.load(e2_ckpt, map_location="cpu", weights_only=True)
    sp_preset = str(st2.get("spectral_preset", "omni_12m"))
    readout = FrozenInlineSpectralReadout(
        model.cfg.embed_dim,
        out_dim=SPECTRAL_PRESETS[sp_preset].out_dim,
        num_layers=len(model.cfg.readout_layers),
    ).to(dev)
    readout.load_state_dict(st2["readout"])
    return model, readout.eval().requires_grad_(requires_grad=False)


@torch.no_grad()
def _embed_batch_c4(
    models: tuple[JWSTFoundationBackbone, FrozenInlineSpectralReadout | None],
    samples: list[dict[str, torch.Tensor]],
    dev: torch.device,
) -> tuple[
    np.ndarray[Any, np.dtype[np.float32]], np.ndarray[Any, np.dtype[np.float32]]
]:
    backbone, readout = models
    z_sum: torch.Tensor | None = None
    sp_sum: torch.Tensor | None = None
    bf16 = dev.type == "cuda" and bool(torch.cuda.is_bf16_supported())
    for k in range(NUM_C4_VIEWS):
        p_dev = _move_packed_dev(
            collate_packed([
                {
                    **s,
                    "flux": apply_d4_transform(s["flux"], k),
                    "wht": apply_d4_transform(s["wht"], k),
                }
                for s in samples
            ]),
            dev,
        )
        with torch.amp.autocast(
            device_type=dev.type, dtype=torch.bfloat16, enabled=bf16
        ):
            toks, r_dict, pad_valid = backbone.forward_tokens(
                p_dev, spatial_mask=None, return_readouts=(readout is not None)
            )
            z_sum = (
                toks[:, 216].float() if z_sum is None else z_sum + toks[:, 216].float()
            )
            if readout is not None:
                z_sp = readout(
                    [r_dict[li] for li in backbone.cfg.readout_layers], pad_valid
                ).float()
                sp_sum = z_sp if sp_sum is None else sp_sum + z_sp
    assert z_sum is not None  # noqa: S101 NUM_C4_VIEWS is 4.
    z_out = (z_sum / float(NUM_C4_VIEWS)).cpu().numpy().astype(np.float32)
    sp_out = (
        (sp_sum / float(NUM_C4_VIEWS)).cpu().numpy().astype(np.float32)
        if sp_sum is not None
        else np.zeros((len(samples), 0), dtype=np.float32)
    )
    return z_out, sp_out


def _read_tar_records(
    tar_path: Path, limit: int
) -> list[tuple[str, float, float, dict[str, torch.Tensor]]]:
    rows: list[tuple[str, float, float, dict[str, torch.Tensor]]] = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.name.endswith(".npz"):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw = fh.read()
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                rows.append((
                    str(z["sample_id"]),
                    float(z["ra_deg"]),
                    float(z["dec_deg"]),
                    unpack_sample_dict(raw, d4_k=0),
                ))
            if len(rows) >= limit:
                break
    return rows


class _ArchiveBuilder:
    def __init__(self, embed_dim: int, *, compute_e3c: bool) -> None:
        self.embed_dim = embed_dim
        self.compute_e3c = compute_e3c
        self.meta: list[tuple[str, str, float, float]] = []
        self.u_list: list[np.ndarray[Any, np.dtype[np.float64]]] = []
        self.phot_list: list[np.ndarray[Any, np.dtype[np.float32]]] = []
        self.e3c_list: list[np.ndarray[Any, np.dtype[np.float32]]] = []
        self.z_chunks: list[np.ndarray[Any, np.dtype[np.float32]]] = []
        self.sp_chunks: list[np.ndarray[Any, np.dtype[np.float32]]] = []
        self.batch: list[dict[str, torch.Tensor]] = []

    def add(
        self,
        row: tuple[str, float, float, dict[str, torch.Tensor]],
        models: tuple[JWSTFoundationBackbone, FrozenInlineSpectralReadout | None],
        dev: torch.device,
    ) -> None:
        sid, ra, dec, samp = row
        self.meta.append((sid, sid.rsplit("_", 1)[0], ra, dec))
        u_vec, p_vec = _sample_u_obs_and_phot(samp)
        self.u_list.append(u_vec)
        self.phot_list.append(p_vec)
        self.e3c_list.append(
            _quick_e3c_max_scores(samp)
            if self.compute_e3c
            else np.zeros(4, dtype=np.float32)
        )
        self.batch.append(samp)
        if len(self.batch) >= INFER_BATCH_SIZE:
            self.flush(models, dev)

    def flush(
        self,
        models: tuple[JWSTFoundationBackbone, FrozenInlineSpectralReadout | None],
        dev: torch.device,
    ) -> None:
        if not self.batch:
            return
        zc, spc = _embed_batch_c4(models, self.batch, dev)
        self.z_chunks.append(zc)
        self.sp_chunks.append(spc)
        self.batch.clear()

    def build(self) -> ExtractedArchive:
        return ExtractedArchive(
            sample_ids=[r[0] for r in self.meta],
            field_names=[r[1] for r in self.meta],
            ra_deg=np.array([r[2] for r in self.meta], dtype=np.float64),
            dec_deg=np.array([r[3] for r in self.meta], dtype=np.float64),
            z_cls=(
                np.concatenate(self.z_chunks, axis=0)
                if self.z_chunks
                else np.zeros((0, self.embed_dim), dtype=np.float32)
            ),
            z_spec=(
                np.concatenate(self.sp_chunks, axis=0)
                if self.sp_chunks
                else np.zeros((0, 0), dtype=np.float32)
            ),
            u_obs=(
                np.stack(self.u_list, axis=0)
                if self.u_list
                else np.zeros((0, 13), dtype=np.float64)
            ),
            e3c_scores=(
                np.stack(self.e3c_list, axis=0)
                if self.e3c_list
                else np.zeros((0, 4), dtype=np.float32)
            ),
            phot_vec=(
                np.stack(self.phot_list, axis=0)
                if self.phot_list
                else np.zeros((0, 4), dtype=np.float32)
            ),
        )


def extract_archive_features(
    manifest_path: Path,
    backbone: JWSTFoundationBackbone,
    readout: FrozenInlineSpectralReadout | None,
    *,
    opts: ExtractOptions,
) -> ExtractedArchive:
    """Extract 4-view C4 embeddings, covariates, photometry, and optional E3C."""
    dev = next(backbone.parameters()).device
    urls: list[str] = list(
        json.loads(manifest_path.read_text(encoding="utf-8")).get(opts.split, [])
    )
    pairs = [(f"{opts.split}_{i:04d}.tar", u) for i, u in enumerate(urls)]
    builder = _ArchiveBuilder(backbone.cfg.embed_dim, compute_e3c=opts.compute_e3c)
    models = (backbone, readout)
    for tar_path in stream_shards_fifo(
        pairs, fifo_dir=opts.work_dir / f"fifo_{opts.split}", max_slots=4
    ):
        rem = opts.max_objects - len(builder.meta)
        if rem <= 0:
            break
        for row in _read_tar_records(tar_path, rem):
            builder.add(row, models, dev)
    builder.flush(models, dev)
    return builder.build()


def train_batchtopk_sae(
    z_ref: np.ndarray[Any, np.dtype[np.float32]],
    *,
    dict_size: int = 16384,
    steps: int = 1500,
    device: torch.device,
) -> tuple[BatchTopKSAE, float]:
    """Train Engine 4A BatchTopK Sparse Autoencoder on extracted Engine 1 embeddings."""
    sae = BatchTopKSAE(
        in_dim=z_ref.shape[1], dict_size=dict_size, top_k=64, aux_k=256
    ).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=5e-4, weight_decay=0.0)
    z_t = torch.from_numpy(z_ref).to(device=device, dtype=torch.float32)
    bsz = min(512, z_t.shape[0])
    last_loss = 0.0
    for step in range(steps):
        idx = torch.randint(0, z_t.shape[0], (bsz,), device=device)
        opt.zero_grad(set_to_none=True)
        _, _, loss = sae(z_t[idx])
        loss.backward()
        opt.step()
        last_loss = float(loss.detach())
        if (step + 1) in {1, steps} or (step + 1) % 300 == 0:
            sys.stdout.write(f"[e4-sae] step={step + 1}/{steps} loss={last_loss:.5f}\n")
            sys.stdout.flush()
    return sae.eval(), last_loss


def _field_ids_and_masks(
    names: list[str], *, offset: int = 0
) -> tuple[np.ndarray[Any, np.dtype[np.intp]], np.ndarray[Any, np.dtype[np.uint64]]]:
    lut = {f: i + offset for i, f in enumerate(sorted(set(names)))}
    fids = np.array([lut[f] for f in names], dtype=np.intp)
    pmasks = np.left_shift(np.uint64(1), (fids % 63).astype(np.uint64))
    return fids, pmasks


def _match_known_targets(
    ra: np.ndarray[Any, np.dtype[np.float64]],
    dec: np.ndarray[Any, np.dtype[np.float64]],
    ranks: np.ndarray[Any, np.dtype[np.intp]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    if len(ra) == 0:
        return out
    cos_dec = np.cos(np.deg2rad(dec))
    for name, r0, d0 in KNOWN_BLIND_TARGETS:
        sep = np.hypot((ra - r0) * cos_dec, dec - d0) * 3600.0
        best = int(np.argmin(sep))
        if float(sep[best]) <= TARGET_MATCH_ARCSEC:
            out[name] = {
                "sep_arcsec": round(float(sep[best]), 3),
                "rank": float(ranks[best]),
                "pct": round(100.0 * float(ranks[best]) / float(len(ra)), 3),
            }
    return out


def _score_axes_1_to_3(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    nirspec_gallery_path: Path | None,
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.intp]],
]:
    ref_fids, ref_pm = _field_ids_and_masks(ref_arch.field_names, offset=0)
    bl_fids, bl_pm = _field_ids_and_masks(blind_arch.field_names, offset=1000)
    d_cohort = np.nan_to_num(
        DeconfoundedReferenceIndex(
            ref_arch.z_cls,
            ReferenceMetadata(
                ref_arch.ra_deg, ref_arch.dec_deg, ref_fids, ref_pm, ref_arch.u_obs
            ),
        ).query_cohort_ood(
            blind_arch.z_cls,
            ReferenceMetadata(
                blind_arch.ra_deg, blind_arch.dec_deg, bl_fids, bl_pm, blind_arch.u_obs
            ),
            cohort=200,
            k=15,
        ),
        nan=0.0,
    )
    mpc = MidPCResidualModel(
        pc_lo=min(64, max(1, ref_arch.z_cls.shape[1] // 8)),
        pc_hi=min(512, ref_arch.z_cls.shape[1] - 1),
    ).fit(ref_arch.z_cls)
    ax1 = np.maximum(evt_surprise(d_cohort), evt_surprise(mpc.score(blind_arch.z_cls)))
    ax2 = evt_surprise(np.max(blind_arch.e3c_scores, axis=1))
    ax3 = np.zeros(len(blind_arch.sample_ids), dtype=np.float64)
    if (
        nirspec_gallery_path is not None
        and nirspec_gallery_path.exists()
        and blind_arch.z_spec.shape[1] > 0
    ):
        with np.load(nirspec_gallery_path, allow_pickle=False) as g:
            _, _, spec_ood = nonparametric_nirspec_retrieval(
                blind_arch.z_spec, np.asarray(g["z_spec"], dtype=np.float32), k=20
            )
        ax3 = evt_surprise(spec_ood)
    return ax1, ax2, ax3, bl_fids


@torch.no_grad()
def _select_artifact_latents(
    sae: BatchTopKSAE,
    z_ref: np.ndarray[Any, np.dtype[np.float32]],
    u_ref: np.ndarray[Any, np.dtype[np.float64]],
    *,
    dev: torch.device,
) -> torch.Tensor:
    """Identify SAE latents strongly enriched on edge, chip-gap, or spike artefacts."""
    n = len(z_ref)
    if n < 64:  # noqa: PLR2004 Quantile enrichment needs 64 reference samples.
        return torch.empty(0, dtype=torch.long, device=dev)
    art_flag = (
        (u_ref[:, 3] < ART_VALID_FRAC_MAX)
        | (u_ref[:, 2] > float(np.quantile(u_ref[:, 2], 0.97)))
        | (u_ref[:, 12] > float(np.quantile(u_ref[:, 12], 0.97)))
    )
    n_art = int(np.sum(art_flag))
    if n_art < 8 or n_art > n // 2:  # noqa: PLR2004 Skip a degenerate artefact split.
        return torch.empty(0, dtype=torch.long, device=dev)
    art_sum = torch.zeros(sae.dict_size, device=dev, dtype=torch.float32)
    cln_sum = torch.zeros(sae.dict_size, device=dev, dtype=torch.float32)
    for st in range(0, n, 1024):
        xb = torch.from_numpy(z_ref[st : st + 1024]).to(dev)
        res = sae.steer_and_score(xb, torch.empty(0, dtype=torch.long, device=dev))
        fb = torch.from_numpy(art_flag[st : st + 1024]).to(dev)
        a_w = torch.where(fb[:, None], res.top_vals.float(), 0.0)
        c_w = torch.where(~fb[:, None], res.top_vals.float(), 0.0)
        art_sum.scatter_add_(0, res.top_idx.reshape(-1), a_w.reshape(-1))
        cln_sum.scatter_add_(0, res.top_idx.reshape(-1), c_w.reshape(-1))
    ratio = (art_sum / float(n_art)) / (cln_sum / float(n - n_art) + 1e-4)
    sel = torch.nonzero(
        (ratio >= ART_ENRICH_RATIO_MIN) & (art_sum > 0.0), as_tuple=False
    ).reshape(-1)
    return sel[:64]


def _score_axis_4(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    bl_fids: np.ndarray[Any, np.dtype[np.intp]],
    *,
    sae_steps: int,
    dev: torch.device,
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.bool_]],
    BatchTopKSAE,
    tuple[float, int],
]:
    groups = bl_fids if len(np.unique(bl_fids)) >= 2 else None  # noqa: PLR2004 GroupKFold needs at least 2 groups.
    tension = NonCircularTensionMLP(n_splits=3, seed=42).fit_score(
        blind_arch.z_cls, blind_arch.phot_vec, groups=groups
    )
    sae_dict = min(16384, max(256, ref_arch.z_cls.shape[0] // 4))
    sae, sae_loss = train_batchtopk_sae(
        ref_arch.z_cls, dict_size=sae_dict, steps=sae_steps, device=dev
    )
    art_latents = _select_artifact_latents(sae, ref_arch.z_cls, ref_arch.u_obs, dev=dev)
    res_bl = sae.steer_and_score(
        torch.from_numpy(blind_arch.z_cls).to(dev), art_latents
    )
    csr = ConceptPairSurprisal(sae_dict).fit(res_bl.top_idx.cpu().numpy().tolist())
    pair_s = np.array(
        [
            csr.score_one(
                list(
                    zip(
                        res_bl.top_idx[i].cpu().tolist(),
                        res_bl.top_vals[i].cpu().tolist(),
                        strict=True,
                    )
                )
            )
            for i in range(len(blind_arch.sample_ids))
        ],
        dtype=np.float64,
    )
    ax4 = np.maximum(
        evt_surprise(tension),
        np.maximum(evt_surprise(res_bl.r_sae.cpu().numpy()), evt_surprise(pair_s)),
    )
    quarantine = res_bl.quarantine.cpu().numpy().astype(np.bool_)
    return ax4, quarantine, sae, (sae_loss, int(art_latents.numel()))


def _write_blind_outputs(
    work_dir: Path,
    blind_arch: ExtractedArchive,
    *,
    axes: tuple[
        np.ndarray[Any, np.dtype[np.float64]],
        np.ndarray[Any, np.dtype[np.float64]],
        np.ndarray[Any, np.dtype[np.float64]],
        np.ndarray[Any, np.dtype[np.float64]],
    ],
    group_and_mask: tuple[
        np.ndarray[Any, np.dtype[np.intp]], np.ndarray[Any, np.dtype[np.bool_]]
    ],
    summary_meta: tuple[int, float, int],
) -> dict[str, Any]:
    ax1, ax2, ax3, ax4 = axes
    bl_fids, quarantine = group_and_mask
    combined = np.where(
        quarantine, 0.0, np.max(np.stack([ax1, ax2, ax3, ax4], axis=0), axis=0)
    )
    order = np.argsort(-combined)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(order) + 1)
    q = split_budget_queue(
        combined,
        ax1,
        ax4,
        blind_arch.z_cls,
        total=min(200, len(blind_arch.sample_ids)),
        group_ids=bl_fids,
    )
    np.savez_compressed(
        work_dir / "blind_scores.npz",
        sample_id=np.array(blind_arch.sample_ids),
        field=np.array(blind_arch.field_names),
        ra_deg=blind_arch.ra_deg,
        dec_deg=blind_arch.dec_deg,
        ax1=ax1,
        ax2=ax2,
        ax3=ax3,
        ax4=ax4,
        quarantine=quarantine,
        combined=combined,
        rank=ranks,
        e3c_scores=blind_arch.e3c_scores,
    )
    top_rows = [
        {
            "rank": int(r_i + 1),
            "sample_id": blind_arch.sample_ids[int(idx_v)],
            "field": blind_arch.field_names[int(idx_v)],
            "lane": str(lane_v),
            "ra_deg": round(float(blind_arch.ra_deg[int(idx_v)]), 6),
            "dec_deg": round(float(blind_arch.dec_deg[int(idx_v)]), 6),
            "combined": round(float(combined[int(idx_v)]), 3),
            "axes": [
                round(float(ax1[int(idx_v)]), 2),
                round(float(ax2[int(idx_v)]), 2),
                round(float(ax3[int(idx_v)]), 2),
                round(float(ax4[int(idx_v)]), 2),
            ],
        }
        for r_i, (idx_v, lane_v) in enumerate(
            zip(q["index"].tolist(), q["lane"].tolist(), strict=True)
        )
    ]
    report = {
        "n_ref": summary_meta[0],
        "n_blind": len(blind_arch.sample_ids),
        "sae_loss": summary_meta[1],
        "artifact_latents": summary_meta[2],
        "quarantined": int(np.sum(quarantine)),
        "known_blind_recovery": _match_known_targets(
            blind_arch.ra_deg, blind_arch.dec_deg, ranks
        ),
        "top20_preview": top_rows[:20],
        "top200_shortlist": top_rows,
    }
    (work_dir / "blind_discovery_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def run_engine4_and_blind(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    nirspec_gallery_path: Path | None,
    work_dir: Path,
    sae_steps: int = 1500,
) -> dict[str, Any]:
    """Fit Engine 4 manifold, SAE, and tension MLP and score blind 4-field discovery."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ax1, ax2, ax3, bl_fids = _score_axes_1_to_3(
        ref_arch, blind_arch, nirspec_gallery_path
    )
    ax4, quarantine, sae, (sae_loss, n_art_lat) = _score_axis_4(
        ref_arch, blind_arch, bl_fids, sae_steps=sae_steps, dev=dev
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    torch.save(sae.state_dict(), work_dir / "sae_16k.pt")
    return _write_blind_outputs(
        work_dir,
        blind_arch,
        axes=(ax1, ax2, ax3, ax4),
        group_and_mask=(bl_fids, quarantine),
        summary_meta=(len(ref_arch.sample_ids), sae_loss, n_art_lat),
    )


def _upload_hf_files(hf_repo: str | None, paths: list[Path]) -> None:
    if not hf_repo:
        return
    from huggingface_hub import HfApi  # noqa: PLC0415 huggingface_hub is optional.

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    for fp in paths:
        if fp.exists():
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=fp.name,
                repo_id=hf_repo,
                repo_type="model",
            )


def _parse_e34_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m jwst_peculiar.tierb.stage_e34")
    p.add_argument("mode", choices=("engine3", "engine4_blind"))
    p.add_argument("--preset", default="vit_l_plus")
    p.add_argument("--backbone-ckpt", type=Path, default=None)
    p.add_argument("--e2-ckpt", type=Path, default=None)
    p.add_argument("--nirspec-gallery", type=Path, default=None)
    p.add_argument("--img-manifest", type=Path, required=True)
    p.add_argument("--blind-manifest", type=Path, default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/tierb_e34"))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--max-ref", type=int, default=80000)
    p.add_argument("--max-blind", type=int, default=30000)
    p.add_argument("--hf-repo", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI for Engine 3, Engine 4, and Blind 4-Field Discovery."""
    args = _parse_e34_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "engine3":
        model, stats = train_engine3_het(
            args.img_manifest,
            preset="het_35m" if args.preset == "vit_l_plus" else args.preset,
            steps=args.steps,
            work_dir=args.work_dir,
            device=dev,
        )
        dst = args.work_dir / "het_35m_bf16.safetensors"
        save_file(
            {
                k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                for k, v in model.state_dict().items()
            },
            str(dst),
        )
        _upload_hf_files(args.hf_repo, [dst])
        sys.stdout.write(json.dumps(stats, indent=2) + "\n")
        return 0

    assert args.backbone_ckpt is not None  # noqa: S101 engine4_blind requires this.
    assert args.blind_manifest is not None  # noqa: S101 engine4_blind requires this.
    backbone, readout = _load_backbone_and_readout(
        args.preset, args.backbone_ckpt, e2_ckpt=args.e2_ckpt, dev=dev
    )
    ref_arch = extract_archive_features(
        args.img_manifest,
        backbone,
        readout,
        opts=ExtractOptions(
            work_dir=args.work_dir,
            split="train",
            max_objects=args.max_ref,
            compute_e3c=False,
        ),
    )
    blind_arch = extract_archive_features(
        args.blind_manifest,
        backbone,
        readout,
        opts=ExtractOptions(
            work_dir=args.work_dir,
            split="train",
            max_objects=args.max_blind,
            compute_e3c=True,
        ),
    )
    rep = run_engine4_and_blind(
        ref_arch,
        blind_arch,
        nirspec_gallery_path=args.nirspec_gallery,
        work_dir=args.work_dir,
        sae_steps=args.steps,
    )
    _upload_hf_files(
        args.hf_repo,
        [
            args.work_dir / "sae_16k.pt",
            args.work_dir / "blind_scores.npz",
            args.work_dir / "blind_discovery_report.json",
        ],
    )
    sys.stdout.write(json.dumps(rep, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
