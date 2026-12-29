"""Run one deploy_laptop pass of the multi-backbone, multi-U-Net ensemble."""
# Sibling module reuses stage_e34 internals to avoid widening its public API.
# ruff: noqa: SLF001
# pyright: reportPrivateUsage=false

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, cast
import zipfile
import zlib

import numpy as np
from safetensors.torch import load_file
from scipy.special import ndtri
from scipy.stats import rankdata
import torch
from torch import nn

from jwst_peculiar.config import written
from jwst_peculiar.tierb import stage_e34 as e34
from jwst_peculiar.tierb.backbone import (
    BACKBONE_PRESETS,
    derive_four_channel_inputs,
    read_safetensors_metadata,
)
from jwst_peculiar.tierb.cloud import (
    bf16_autocast,
    file_sha256,
    git_sha,
    stream_shards_fifo,
)
from jwst_peculiar.tierb.deploy_laptop import (
    PASS_NAMES,
    WDDM_VRAM_FRACTION,
    configure_wddm_runtime,
)
from jwst_peculiar.tierb.harmonize import CANONICAL_F0
from jwst_peculiar.tierb.manifold import (
    PhysicalArtifactVeto,
    artifact_gated_disagreement,
)
from jwst_peculiar.tierb.paired_head import load_paired_head
from jwst_peculiar.tierb.residuals import (
    E3C_COLS,
    E3C_MAX_BANDS_V7,
    E3C_NUM_COLS,
    RESIDUAL_PRESETS,
    HeteroscedasticResidualUNet,
    asinh_aleatoric_variance,
    build_cross_arm_context,
    make_guarded_checkerboard_masks,
)
from jwst_peculiar.tierb.spectral import SED_CLASS_KEYS
from jwst_peculiar.triage import (
    build_phenomenon_subqueues,
    evt_surprise,
    split_budget_queue,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

    import numpy.typing as npt

    AnyFloats = npt.NDArray[np.floating[Any]]
    Floats = npt.NDArray[np.float64]
    Float32s = npt.NDArray[np.float32]
    Ints = npt.NDArray[np.intp]
    Sample = dict[str, torch.Tensor]
    ScoredSeed = tuple[e34.ExtractedArchive, dict[str, np.ndarray[Any, Any]], int, int]

LEAD_AXES = [3, 5]  # Engine 3C and tension can each find a rare source alone.
SEED_AXES = [0, 1, 2]  # Cohort, OAS/midpc, and patch depend on seed (SAE retired).
MIN_BACKBONES = 1
MAX_INFER_BANDS = 96  # Caps 18-band MINERVA U-Net pass <= 3.2 GiB VRAM on laptop.
DEFAULT_E3C_WORKERS = 4
MU_CLAMP = 25.0
V7_QUEUE_TOTAL = 300
V7_VETO_OOD_CAP = 0.50
SED_Q_MIN_LNB = 2.0
SED_Q_MIN_ROWS = 10
STEP_BACKBONE, STEP_RESIDUALS, STEP_TRIAGE = PASS_NAMES
_SEED_SCORE_KEYS = (
    "components",
    "rho_art",
    "quarantine",
    "veto_proba",
    "has_hst",
    "sed_lnb",
    "miri_tension",
    "lobo_ood",
    "opt_tension",
    "phot_ood",
    "u_cohort_dist",
    "compact_ratio",
)


@dataclass(frozen=True)
class _RunCtx:
    spec: dict[str, Any]
    work: Path
    out: Path
    dev: torch.device


def _spec_presets(spec: dict[str, Any]) -> list[str]:
    backbones = list(spec.get("backbones", []))
    raw = spec.get("presets")
    if isinstance(raw, list) and raw:
        return [str(p) for p in raw]
    default = str(spec.get("preset", "vit_l_plus_36"))
    return [default] * len(backbones)


def _is_v7_spec(spec: dict[str, Any]) -> bool:
    if bool(spec.get("engine4_v7", False)) or bool(spec.get("e3c_v7", False)):
        return True
    unet_p = str(spec.get("unet_preset", "het_35m"))
    return unet_p in RESIDUAL_PRESETS and RESIDUAL_PRESETS[unet_p].in_ch >= 5  # noqa: PLR2004 v7 U-Net.


def _load_matching_paired_heads(
    spec: dict[str, Any], *, bb_sha: str, dev: torch.device
) -> tuple[tuple[Any, ...], str]:
    raw = list(spec.get("paired_heads", []))
    if spec.get("paired_head") and spec["paired_head"] not in raw:
        raw.append(spec["paired_head"])
    heads: list[Any] = []
    shas: list[str] = []
    for p_str in raw:
        p = Path(p_str)
        meta_sha = str(read_safetensors_metadata(p).get("backbone_sha256", ""))
        if not meta_sha or meta_sha != bb_sha:
            continue
        heads.append(load_paired_head(p, expected_backbone_sha256=bb_sha).to(dev))
        shas.append(file_sha256(p))
    if not heads:
        return (), ""
    digest = hashlib.sha256("|".join(shas).encode()).hexdigest()[:16]
    return tuple(heads), digest


def _archives(
    ctx: _RunCtx, seed: int
) -> tuple[e34.ExtractedArchive, e34.ExtractedArchive]:
    bb_path = Path(ctx.spec["backbones"][seed])
    bb_sha = file_sha256(bb_path)
    model, _ = e34._load_backbone_and_readout(
        _spec_presets(ctx.spec)[seed], bb_path, e2_ckpt=None, dev=ctx.dev
    )
    p_heads, ph_sha = _load_matching_paired_heads(ctx.spec, bb_sha=bb_sha, dev=ctx.dev)
    common: dict[str, Any] = {
        "work_dir": ctx.work,
        "tta_views": int(ctx.spec.get("tta_views", e34.NUM_D4_VIEWS)),
        "e3c_v7": _is_v7_spec(ctx.spec),
        "phys_cache_dir": (
            Path(ctx.spec["phys_cache_dir"]) if ctx.spec.get("phys_cache_dir") else None
        ),
        "backbone_sha256": bb_sha,
        "paired_heads": p_heads,
        "paired_head_sha256": ph_sha,
    }
    ref_manifest = Path(ctx.spec.get("holdout_null_ref") or ctx.spec["ref"])
    ref = e34.extract_archive_features(
        ref_manifest,
        model,
        None,
        opts=e34.ExtractOptions(max_objects=int(ctx.spec.get("max_ref", 0)), **common),
    )
    blind = e34.extract_archive_features(
        Path(ctx.spec["blind"]),
        model,
        None,
        opts=e34.ExtractOptions(max_objects=0, **common),
    )
    return ref, blind


def _prepare_unet_phase_input(  # noqa: PLR0913 Phase input with optional hoisted cross-arm context.
    x4: torch.Tensor,
    meta: torch.Tensor,
    *,
    ctx_mask: torch.Tensor,
    net: HeteroscedasticResidualUNet,
    raw: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    cached_ctx: tuple[torch.Tensor, torch.Tensor] | None = None,
    cross_arm_mode: str = "unmasked",
) -> tuple[torch.Tensor, torch.Tensor]:
    c_m = (~ctx_mask).to(dtype=x4.dtype)
    vis = x4 * c_m
    if net.cfg.in_ch >= 5 and raw is not None:  # noqa: PLR2004 v7 validity channel.
        flux, wht, b_idx, s_id = raw
        valid = ((wht > 0.0) & torch.isfinite(flux)).to(dtype=x4.dtype).unsqueeze(1)
        vis = torch.cat([vis, valid * c_m], dim=1)
        if net.cfg.mode == "ctx_stem":
            if cross_arm_mode == "blind":
                cross = torch.zeros(
                    (len(flux), 3, *flux.shape[1:]), device=vis.device, dtype=vis.dtype
                )
                has_c = torch.zeros(
                    (len(flux), 2), device=meta.device, dtype=meta.dtype
                )
            else:
                if cached_ctx is None:
                    cross, has_c = build_cross_arm_context(
                        flux,
                        wht,
                        m_opt=meta,
                        batch_idx=b_idx,
                        stream_id=s_id,
                        max_shift_px=0.0,
                    )
                else:
                    cross, has_c = cached_ctx
                cross = cross.to(dtype=vis.dtype)
                if cross_arm_mode == "masked_ctx":
                    cross = cross * c_m
                has_c = has_c.to(dtype=meta.dtype)
            vis = torch.cat([vis, cross], dim=1)
            meta = torch.cat([meta, has_c], dim=1)
        elif net.cfg.mode == "xband_cbpa":
            zeros = torch.zeros((len(flux), 2), device=meta.device, dtype=meta.dtype)
            meta = torch.cat([meta, zeros], dim=1)
    if x4.device.type == "cuda":
        vis = vis.contiguous(memory_format=torch.channels_last)
    return vis, meta


@torch.no_grad()
def _unet_moments(  # noqa: PLR0913 Explicit U-Net ensemble inference inputs.
    nets: list[HeteroscedasticResidualUNet],
    masks: tuple[torch.Tensor, torch.Tensor],
    *,
    x4: torch.Tensor,
    meta: torch.Tensor,
    raw: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    cross_arm_mode: str = "unmasked",
) -> tuple[torch.Tensor, torch.Tensor]:
    # Models-outer / phases-inner keeps peak activation VRAM minimal on laptops.
    mu = torch.zeros(
        (len(nets), x4.shape[0], *x4.shape[2:]), device=x4.device, dtype=torch.float32
    )
    lv = torch.zeros_like(mu)
    b_idx = None if raw is None else raw[2]
    s_id = None if raw is None else raw[3]
    # Hoist cross-arm context once per chunk instead of recomputing 3 models x 4 phases.
    cached_ctx: tuple[torch.Tensor, torch.Tensor] | None = None
    if (
        raw is not None
        and cross_arm_mode != "blind"
        and any(net.cfg.mode == "ctx_stem" and net.cfg.in_ch >= 5 for net in nets)  # noqa: PLR2004 v7 ctx_stem.
    ):
        cached_ctx = build_cross_arm_context(
            raw[0],
            raw[1],
            m_opt=meta,
            batch_idx=raw[2],
            stream_id=raw[3],
            max_shift_px=0.0,
        )
    for m, net in enumerate(nets):
        is_cbpa = net.cfg.mode == "xband_cbpa"
        for score, ctx in zip(*masks, strict=True):
            x_in, m_in = _prepare_unet_phase_input(
                x4,
                meta,
                ctx_mask=ctx,
                net=net,
                raw=raw,
                cached_ctx=cached_ctx,
                cross_arm_mode=cross_arm_mode,
            )
            with bf16_autocast(x4.device):
                a, s = net(
                    x_in,
                    m_in,
                    batch_idx=b_idx if is_cbpa else None,
                    stream_id=s_id if is_cbpa else None,
                )
            mu[m] = torch.where(score, a.float(), mu[m])
            lv[m] = torch.where(score, s.float(), lv[m])
    return mu, lv


@torch.no_grad()
def _unet_host(  # noqa: PLR0913 Explicit U-Net host reconstruction options.
    nets: list[HeteroscedasticResidualUNet],
    masks: tuple[torch.Tensor, torch.Tensor],
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    batch_stream: tuple[torch.Tensor, torch.Tensor] | None = None,
    cross_arm_mode: str = "unmasked",
    decouple_epistemic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flux, wht, meta = tensors
    mu, lv = _unet_moments(
        nets,
        masks,
        x4=derive_four_channel_inputs(flux, wht),
        meta=meta,
        raw=None if batch_stream is None else (flux, wht, *batch_stream),
        cross_arm_mode=cross_arm_mode,
    )
    f0_sq = CANONICAL_F0**2
    mu_mean = mu.mean(dim=0)
    var_a = (
        asinh_aleatoric_variance(flux, wht, mu_hat=mu_mean, blend_weight=1.0)
        if nets and nets[0].cfg.in_ch >= 5  # noqa: PLR2004 v7 exact variance parity.
        else 1.0 / (wht.clamp(min=1e-6) * (f0_sq + flux.square()))
    )
    v_m = lv.exp()
    epi = v_m.mean(dim=0) + mu.var(dim=0, correction=0)
    mi = (0.5 * ((var_a + epi).log() - (var_a + v_m).log().mean(dim=0))).clamp(min=0.0)
    host = CANONICAL_F0 * torch.sinh(mu_mean.clamp(-MU_CLAMP, MU_CLAMP))
    # Keep aleatoric host variance v_m intact while keeping inter-seed epistemic
    # disagreement strictly in MI so OOD anomalies do not self-suppress z_res.
    return (
        host,
        (f0_sq + host.square()) * (v_m.mean(dim=0) if decouple_epistemic else epi),
        mi,
    )


def _score_e3c_cpu_batch(
    samples: list[Sample],
    kernels: Sequence[Floats | tuple[Floats, Floats]],
    parts: list[tuple[torch.Tensor, ...]],
    *,
    e3c_v7: bool,
) -> tuple[list[list[float]], list[float]]:
    scorer = e34._quick_e3c_v7_scores if e3c_v7 else e34._quick_e3c_max_scores
    e3c_out: list[list[float]] = []
    mi_out: list[float] = []
    for s, rk_pair, h, v, u in zip(samples, kernels, *parts, strict=True):
        e3c_out.append(
            scorer(
                s,
                rk_pair[0] if isinstance(rk_pair, tuple) else rk_pair,
                host=(h.numpy(), v.numpy()),
                sky_alpha=rk_pair[1] if isinstance(rk_pair, tuple) else None,
            ).tolist()
        )
        mi_out.append(max((float(val) for val in u.tolist()), default=0.0))
    return e3c_out, mi_out


def _unet_chunk_gpu(  # noqa: PLR0913 Explicit U-Net chunk execution arguments.
    nets: list[HeteroscedasticResidualUNet],
    masks: tuple[torch.Tensor, torch.Tensor],
    samples: list[Sample],
    *,
    dev: torch.device,
    e3c_v7: bool,
    cross_arm_mode: str = "unmasked",
) -> list[tuple[torch.Tensor, ...]] | None:
    max_b = E3C_MAX_BANDS_V7 if e3c_v7 else e34.E3C_MAX_BANDS
    sel = [torch.from_numpy(e34._rank_core_bands(s, max_bands=max_b)) for s in samples]
    sizes = [len(j) for j in sel]
    if sum(sizes) == 0:
        return None
    tensors = tuple(
        torch.cat([s[k][j] for s, j in zip(samples, sel, strict=True)]).to(dev)
        for k in ("flux", "wht", "m_opt")
    )
    b_idx = torch.cat([
        torch.full((sz,), i, dtype=torch.long) for i, sz in enumerate(sizes)
    ]).to(dev)
    s_id = torch.cat([s["stream_id"][j] for s, j in zip(samples, sel, strict=True)]).to(
        dev
    )
    host, var, mi = _unet_host(
        nets,
        masks,
        (tensors[0], tensors[1], tensors[2]),
        batch_stream=(b_idx, s_id),
        cross_arm_mode=cross_arm_mode,
    )
    near = torch.from_numpy(
        e34._radius_grid(e34.STAMP_PX) <= e34.E3C_TARGET_RADIUS_PX
    ).to(dev) & (tensors[1] > 0.0)
    mi_band = (mi * near).sum((1, 2)) / near.sum((1, 2)).clamp(min=1)
    return [torch.split(t.cpu(), sizes) for t in (host, var, mi_band)]


def _unet_rows(  # pyright: ignore[reportUnusedFunction]
    nets: list[HeteroscedasticResidualUNet],
    masks: tuple[torch.Tensor, torch.Tensor],
    samples: list[Sample],
    *,
    kernels: list[Floats],
    dev: torch.device,
) -> list[list[float]]:
    parts = _unet_chunk_gpu(nets, masks, samples, dev=dev, e3c_v7=False)
    if parts is None:
        return [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in samples]
    e3c_list, mi_list = _score_e3c_cpu_batch(samples, kernels, parts, e3c_v7=False)
    return [[*e3c, mi_v] for e3c, mi_v in zip(e3c_list, mi_list, strict=True)]


def _cast_selective_bf16(net: HeteroscedasticResidualUNet) -> None:
    """Cast non-head Conv2d/ConvTranspose2d/Linear weights to BF16 keeping head FP32."""
    for name, mod in net.named_modules():
        if name == "head" or name.startswith("head."):
            mod.to(dtype=torch.float32)
        elif isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            mod.to(dtype=torch.bfloat16)


def _load_unets(
    paths: list[str], dev: torch.device, *, preset: str = "het_35m"
) -> list[HeteroscedasticResidualUNet]:
    nets: list[HeteroscedasticResidualUNet] = []
    use_bf16 = dev.type == "cuda" and RESIDUAL_PRESETS[preset].in_ch >= 5  # noqa: PLR2004 v7 selective BF16.
    for path in paths:
        net = HeteroscedasticResidualUNet(RESIDUAL_PRESETS[preset])
        net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
        net = net.to(dev)
        if dev.type == "cuda":
            net = net.to(memory_format=torch.channels_last)
        if use_bf16:
            _cast_selective_bf16(net)
        nets.append(net.eval())
    return nets


def _field_kernel(
    rk: Mapping[str, Floats | tuple[Floats, Floats]], sid: str
) -> Floats | tuple[Floats, Floats]:
    field = sid.rsplit("_", 1)[0].removesuffix("_gold")
    if field not in rk:
        msg = (
            f"Sky autocorrelation kernel missing for field {field!r}. "
            "The blind manifest must include non-gold shards for every field."
        )
        raise ValueError(msg)
    return rk[field]


def _band_budget_chunks(
    samples: list[Sample], *, max_bands: int = MAX_INFER_BANDS, e3c_v7: bool = False
) -> list[slice]:
    """Partition objects so each U-Net chunk stays within `MAX_INFER_BANDS`."""
    cap = E3C_MAX_BANDS_V7 if e3c_v7 else e34.E3C_MAX_BANDS
    chunks: list[slice] = []
    st = 0
    acc = 0
    for i, s in enumerate(samples):
        nb = max(1, min(len(e34._core_bands(s)), cap))
        if i > st and acc + nb > max_bands:
            chunks.append(slice(st, i))
            st, acc = i, nb
        else:
            acc += nb
    if st < len(samples):
        chunks.append(slice(st, len(samples)))
    return chunks


def _collect_unet_futures(
    pending: list[Future[tuple[list[list[float]], list[float]]] | tuple[int, int]],
    *,
    dim: int,
) -> tuple[Float32s, Float32s]:
    e3c_rows: list[list[float]] = []
    mi_rows: list[float] = []
    for item in pending:
        if isinstance(item, tuple):
            e3c_rows.extend([[0.0] * item[1] for _ in range(item[0])])
            mi_rows.extend([0.0] * item[0])
        else:
            e_part, m_part = item.result()
            e3c_rows.extend(e_part)
            mi_rows.extend(m_part)
    e3c_arr = (
        np.array(e3c_rows, dtype=np.float32)
        if e3c_rows
        else np.empty((0, dim), dtype=np.float32)
    )
    return e3c_arr, np.array(mi_rows, dtype=np.float32)


def _save_unet_shard(
    dst: Path,
    ids: list[str],
    e3c_arr: Float32s,
    *,
    mi_arr: Float32s,
    e3c_v7: bool,
) -> None:
    with written(dst) as tmp, tmp.open("wb") as fh:
        if e3c_v7:
            np.savez(
                fh,
                ids=np.array(ids, dtype=np.str_),
                e3c_scores=e3c_arr,
                u_unet_mi=mi_arr,
                e3c_cols=np.array(E3C_COLS, dtype=np.str_),
            )
            return
        rows_arr = (
            np.column_stack([e3c_arr, mi_arr]).astype(np.float32)
            if len(e3c_arr)
            else np.empty((0, 5), dtype=np.float32)
        )
        np.savez(fh, ids=np.array(ids, dtype=np.str_), rows=rows_arr)


def _run_unet_shard(  # noqa: PLR0913 Explicit shard runtime inputs.
    tar: Path,
    dst: Path,
    *,
    nets: list[HeteroscedasticResidualUNet],
    masks: tuple[torch.Tensor, torch.Tensor],
    rk: Mapping[str, Floats | tuple[Floats, Floats]],
    e3c_v7: bool = False,
    e3c_workers: int = DEFAULT_E3C_WORKERS,
    cross_arm_mode: str = "unmasked",
) -> None:
    records = e34._read_tar_records(tar)
    ids = [r[0] for r in records]
    samples = [r[3] for r in records]
    kern = [_field_kernel(rk, sid) for sid in ids]
    dim = E3C_NUM_COLS if e3c_v7 else 4
    pending: list[Future[tuple[list[list[float]], list[float]]] | tuple[int, int]] = []
    with ThreadPoolExecutor(
        max_workers=max(1, min(e3c_workers, os.cpu_count() or 1))
    ) as pool:
        for cut in _band_budget_chunks(samples, e3c_v7=e3c_v7):
            sub_s, sub_k = samples[cut], kern[cut]
            parts = _unet_chunk_gpu(
                nets,
                masks,
                sub_s,
                dev=masks[0].device,
                e3c_v7=e3c_v7,
                cross_arm_mode=cross_arm_mode,
            )
            pending.append(
                (len(sub_s), dim)
                if parts is None
                else pool.submit(
                    _score_e3c_cpu_batch, sub_s, sub_k, parts, e3c_v7=e3c_v7
                )
            )
    e3c_arr, mi_arr = _collect_unet_futures(pending, dim=dim)
    _save_unet_shard(dst, ids, e3c_arr, mi_arr=mi_arr, e3c_v7=e3c_v7)


def _unet_pass(ctx: _RunCtx) -> None:
    e3c_v7 = _is_v7_spec(ctx.spec)
    grid_off = int(ctx.spec.get("grid_offset_px", 0))
    nets = _load_unets(
        list(ctx.spec["unets"]),
        ctx.dev,
        preset=str(ctx.spec.get("unet_preset", "het_35m")),
    )
    raw = make_guarded_checkerboard_masks(offset_y=grid_off, offset_x=grid_off)
    masks = (torch.from_numpy(raw[0]).to(ctx.dev), torch.from_numpy(raw[1]).to(ctx.dev))
    blind_path = Path(ctx.spec["blind"])
    urls: list[str] = list(json.loads(blind_path.read_bytes())["train"])
    rk = e34._measure_manifest_autocorr(
        urls,
        ctx.work / "fifo_ac",
        cache_path=ctx.work / "autocorr.npz",
        shard_digests=e34._read_shard_digests(blind_path),
    )
    ctx.out.mkdir(parents=True, exist_ok=True)
    jobs = [(ctx.out / f"{i:05d}.npz", u) for i, u in enumerate(urls)]
    jobs = [(dst, u) for dst, u in jobs if not dst.exists()]
    stream = cast(
        "Generator[Path, None, None]",
        stream_shards_fifo(
            [(f"{dst.stem}.tar", u) for dst, u in jobs],
            fifo_dir=ctx.work / "fifo_unet",
            max_slots=2,
        ),
    )
    with closing(stream):
        for (dst, _), tar in zip(jobs, stream, strict=True):
            _run_unet_shard(
                tar,
                dst,
                nets=nets,
                masks=masks,
                rk=rk,
                e3c_v7=e3c_v7,
                e3c_workers=int(ctx.spec.get("e3c_workers", DEFAULT_E3C_WORKERS)),
            )


def _seed_disagreement(z: Floats) -> Floats:
    if z.shape[0] <= 1:
        return np.zeros(z.shape[2], dtype=np.float64)
    d2 = z[:, SEED_AXES].var(axis=0)
    return np.asarray(
        (d2 / np.maximum(d2.mean(axis=1, keepdims=True), 1e-12)).mean(axis=0),
        dtype=np.float64,
    )


def ensemble(  # noqa: PLR0913 Explicit ensemble arrays and v7 gating flags.
    comps: AnyFloats,
    rho: AnyFloats,
    u_unet: AnyFloats,
    *,
    fids: Ints,
    strata: Ints,
    v7: bool = False,
    veto_proba: AnyFloats | None = None,
    quarantine: npt.NDArray[np.bool_] | None = None,
) -> tuple[Floats, Floats, Floats]:
    """Fuse (M, K, N) components into the consensus score, seed OOD, and z."""
    c_arr = np.asarray(comps, dtype=np.float64)
    rho_raw = np.asarray(rho, dtype=np.float64)
    z = np.zeros_like(c_arr)
    groups = e34._stratified_groups(fids, strata)
    for grp in np.unique(groups):
        rows = np.flatnonzero(groups == grp)
        z[..., rows] = -ndtri(rankdata(-c_arr[..., rows], axis=-1) / (len(rows) + 1.0))
    fused = e34._fuse_components_by_field(
        z.mean(axis=0)[list(e34.FUSED_COMPONENTS_V7 if v7 else e34.FUSED_COMPONENTS)],
        fids,
        weights=e34.FAMILY_WEIGHTS_V7 if v7 else e34.FAMILY_WEIGHTS,
        strata=strata,
    )
    combined = (
        fused if v7 else fused * (1.0 - e34.ART_RHO_PENALTY * rho_raw.mean(axis=0))
    )
    ood = e34._fuse_components_by_field(
        np.stack([_seed_disagreement(z), np.asarray(u_unet, dtype=np.float64)]),
        fids,
        strata=strata,
    )
    if v7 and quarantine is not None:
        ood_out = np.where(np.asarray(quarantine, dtype=np.bool_), 0.0, ood)
    else:
        use_veto = v7 and veto_proba is not None
        gate_arr = (
            np.asarray(veto_proba, dtype=np.float64).max(axis=0)
            if use_veto
            else rho_raw.max(axis=0)
        )
        ood_out = artifact_gated_disagreement(
            ood,
            gate_arr,
            rho_cap=V7_VETO_OOD_CAP if use_veto else e34.SPIKE_FLAG_MIN,
        )
    return combined, ood_out, z


def _load_unet_named_shards(out: Path, n: int) -> tuple[list[str], Float32s, Float32s]:
    """Load named v7 (`e3c_scores`, `u_unet_mi`) or legacy (`rows`) U-Net shards."""
    paths = sorted(out.glob("?????.npz"))
    if not paths:
        msg = f"No U-Net shard caches found in {out}. Run {STEP_RESIDUALS} first."
        raise ValueError(msg)
    id_parts: list[list[str]] = []
    e3c_parts: list[Float32s] = []
    mi_parts: list[Float32s] = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            id_parts.append([str(v) for v in z["ids"].tolist()])
            if "e3c_scores" in z.files and "u_unet_mi" in z.files:
                e3c_parts.append(np.asarray(z["e3c_scores"], dtype=np.float32))
                mi_parts.append(np.asarray(z["u_unet_mi"], dtype=np.float32))
            else:
                rows = np.asarray(z["rows"], dtype=np.float32)
                e3c_parts.append(rows[:, :4])
                mi_parts.append(rows[:, 4])
    ids = [sid for part in id_parts for sid in part]
    if len(ids) != n:
        msg = f"The manifest holds {len(ids)} objects, not {n}."
        raise ValueError(msg)
    return ids, np.concatenate(e3c_parts, axis=0), np.concatenate(mi_parts, axis=0)


def _load_unet_shards(  # pyright: ignore[reportUnusedFunction]
    out: Path, n: int
) -> tuple[list[str], npt.NDArray[np.float32]]:
    ids, e3c_arr, mi_arr = _load_unet_named_shards(out, n)
    return ids, np.column_stack([e3c_arr, mi_arr]).astype(np.float32)


def _load_seed_score_dict(npz_path: Path) -> dict[str, np.ndarray[Any, Any]]:
    with np.load(npz_path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in _SEED_SCORE_KEYS if k in z.files}


def _try_resume_seed_scores(
    dst: Path, *, want_prov: dict[str, Any], ids: list[str]
) -> dict[str, np.ndarray[Any, Any]] | None:
    scores_p = dst / "blind_scores.npz"
    rep_p = dst / "blind_discovery_report.json"
    if not (scores_p.is_file() and rep_p.is_file()):
        return None
    try:
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        if any(rep.get(key) != want for key, want in want_prov.items()):
            return None
        with np.load(scores_p, allow_pickle=False) as z:
            ok = (
                "cache_version" in z.files
                and int(np.asarray(z["cache_version"]).item()) == e34.CACHE_VERSION
                and [str(v) for v in z["sample_id"].tolist()] == ids
            )
            return (
                {k: np.array(z[k]) for k in _SEED_SCORE_KEYS if k in z.files}
                if ok
                else None
            )
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
        return None


def _opt_file_sha(spec: dict[str, Any], key: str) -> str:
    raw = spec.get(key)
    return file_sha256(Path(raw)) if raw else ""


def _build_seed_prov(
    spec: dict[str, Any], seed: int, *, dropped: int, phys_dropped: int = 0
) -> dict[str, Any]:
    hst_b = spec.get("hst_sidecar_blind") or spec.get("hst_sidecar")
    hst_r = spec.get("hst_sidecar_ref")
    veto_p = spec.get("veto_model")
    return {
        "git_sha": git_sha(),
        "tta_views": int(spec.get("tta_views", e34.NUM_D4_VIEWS)),
        "backbone_sha256": file_sha256(Path(spec["backbones"][seed])),
        "unet_sha256s": [file_sha256(Path(p)) for p in spec["unets"]],
        "ref_manifest_sha256": file_sha256(Path(spec["ref"])),
        "blind_manifest_sha256": file_sha256(Path(spec["blind"])),
        "holdout_null_ref_sha256": _opt_file_sha(spec, "holdout_null_ref"),
        "phys_null_ref_sha256": _opt_file_sha(spec, "phys_null_ref"),
        "max_phys_ref": int(spec.get("max_phys_ref", 0)),
        "phys_ref_overlap_dropped": phys_dropped,
        "hst_sidecar_ref_sha256": file_sha256(Path(hst_r)) if hst_r else "",
        "hst_sidecar_blind_sha256": file_sha256(Path(hst_b)) if hst_b else "",
        "veto_model_sha256": file_sha256(Path(veto_p)) if veto_p else "",
        "band_match_ref": bool(spec.get("band_match_ref", False)),
        "mahal_unit_norm": bool(spec.get("mahal_unit_norm", False)),
        "veto_pi_tail": spec.get("veto_pi_tail"),
        "strict_blind": bool(spec.get("strict_blind", False)),
        "max_ref": int(spec.get("max_ref", 0)),
        "ref_overlap_dropped": dropped,
    }


def _load_phys_null_ref_raw(ctx: _RunCtx) -> e34.ExtractedArchive | None:
    raw_man = ctx.spec.get("phys_null_ref")
    if not raw_man:
        return None
    cache_raw = ctx.spec.get("phys_cache_dir")
    if not cache_raw:
        msg = "phys_null_ref requires a non-empty phys_cache_dir in ensemble.json."
        raise ValueError(msg)
    phys_man = Path(raw_man)
    max_phys = int(ctx.spec.get("max_phys_ref", 0))
    opts = e34.ExtractOptions(
        work_dir=ctx.work,
        split="train",
        max_objects=max_phys,
        compute_e3c=False,
        e3c_v7=_is_v7_spec(ctx.spec),
    )
    urls = e34._ordered_shard_urls(phys_man, opts)
    digests = e34._read_shard_digests(phys_man)
    paths = e34._phys_shard_cache_paths(
        urls,
        Path(cache_raw),
        compute_e3c=False,
        e3c_v7=_is_v7_spec(ctx.spec),
        ac_digest="none",
        shard_digests=digests,
    )
    parts: list[e34.ExtractedArchive] = []
    n_rows = 0
    for p in paths:
        if not p.is_file():
            continue
        part = e34._load_archive(p)
        parts.append(part)
        n_rows += len(part.sample_ids)
        if 0 < max_phys <= n_rows:
            break
    if not parts:
        msg = (
            f"Found 0 cached Pass-0 physics shards for phys_null_ref={phys_man} "
            f"in {cache_raw}."
        )
        raise FileNotFoundError(msg)
    return e34._concat_archives(parts, embed_dim=0, limit=max_phys)


def _load_checked_veto(spec: dict[str, Any]) -> PhysicalArtifactVeto | None:
    veto_p = spec.get("veto_model")
    if not veto_p:
        return None
    veto = PhysicalArtifactVeto.load(Path(veto_p))
    if spec.get("veto_pi_tail") is not None:
        pt = float(np.clip(float(spec["veto_pi_tail"]), 1e-4, 1.0 - 1e-4))
        want = math.log(pt / (1.0 - pt))
        if abs(veto.prior_shift - want) >= 1e-3:  # noqa: PLR2004 Prior drift tolerance.
            msg = (
                f"veto_model prior_shift {veto.prior_shift:.4f} does not match "
                f"veto_pi_tail={pt} ({want:.4f})."
            )
            raise ValueError(msg)
    return veto


def _standardize_paired_logit(
    ref: e34.ExtractedArchive, blind: e34.ExtractedArchive
) -> Float32s | None:
    if blind.paired_logit is None or ref.paired_logit is None:
        return None
    ref_ph = np.asarray(ref.paired_logit, dtype=np.float64)
    ref_fin = ref_ph[np.isfinite(ref_ph)]
    if len(ref_fin) < 8:  # noqa: PLR2004 Need >= 8 val rows for standardisation.
        return None
    med = float(np.median(ref_fin))
    mad = 1.4826 * float(np.median(np.abs(ref_fin - med)))
    scale = (
        mad
        if mad > e34.MIN_UNIT_NORM
        else max(float(np.std(ref_fin)), e34.MIN_UNIT_NORM)
    )
    return ((np.asarray(blind.paired_logit, dtype=np.float64) - med) / scale).astype(
        np.float32
    )


def _filter_phys_ref(
    ctx: _RunCtx,
    phys_ref_raw: e34.ExtractedArchive | None,
    blind: e34.ExtractedArchive,
) -> tuple[e34.ExtractedArchive | None, int]:
    phys_base = (
        phys_ref_raw if phys_ref_raw is not None else _load_phys_null_ref_raw(ctx)
    )
    if phys_base is None:
        return None, 0
    phys_ref, phys_dropped = e34._filter_ref_overlap(
        phys_base, blind, strict_blind=bool(ctx.spec.get("strict_blind", False))
    )
    if len(phys_ref.sample_ids) < e34.MIN_SURVIVING_REF_ROWS:
        msg = (
            f"Only {len(phys_ref.sample_ids)} phys_null_ref rows survive "
            f"(need >= {e34.MIN_SURVIVING_REF_ROWS})."
        )
        raise RuntimeError(msg)
    return phys_ref, phys_dropped


def _score_one_seed(
    ctx: _RunCtx,
    seed: int,
    *,
    unet_e3c: npt.NDArray[np.float32],
    ids: list[str],
    phys_ref_raw: e34.ExtractedArchive | None = None,
) -> ScoredSeed:
    ref, blind = _archives(ctx, seed)
    if blind.sample_ids != ids:
        msg = "U-Net and backbone rows differ."
        raise ValueError(msg)
    ref, dropped = e34._filter_ref_overlap(
        ref, blind, strict_blind=bool(ctx.spec.get("strict_blind", False))
    )
    phys_ref, phys_dropped = _filter_phys_ref(ctx, phys_ref_raw, blind)
    dst = ctx.work / f"score_s{seed}"
    seed_prov = _build_seed_prov(
        ctx.spec, seed, dropped=dropped, phys_dropped=phys_dropped
    )
    saved = _try_resume_seed_scores(dst, want_prov=seed_prov, ids=ids)
    if saved is None:
        blind = replace(blind, e3c_scores=unet_e3c)
        if _is_v7_spec(ctx.spec):
            e34.run_engine4_v7(
                ref,
                blind,
                opts=e34.Engine4V7Options(
                    work_dir=dst,
                    seed=42 + seed,
                    mahal_unit_norm=bool(ctx.spec.get("mahal_unit_norm", False)),
                    hst_sidecar_ref=(
                        Path(ctx.spec["hst_sidecar_ref"])
                        if ctx.spec.get("hst_sidecar_ref")
                        else None
                    ),
                    hst_sidecar_blind=(
                        Path(
                            ctx.spec.get("hst_sidecar_blind") or ctx.spec["hst_sidecar"]
                        )
                        if (
                            ctx.spec.get("hst_sidecar_blind")
                            or ctx.spec.get("hst_sidecar")
                        )
                        else None
                    ),
                    veto_model=_load_checked_veto(ctx.spec),
                    band_match_ref=bool(ctx.spec.get("band_match_ref", False)),
                    phys_ref_arch=phys_ref,
                    provenance=seed_prov,
                ),
            )
        else:
            e34.run_engine4_and_blind(
                ref,
                blind,
                nirspec_gallery_path=None,
                work_dir=dst,
                seed=42 + seed,
                provenance=seed_prov,
            )
        saved = _load_seed_score_dict(dst / "blind_scores.npz")
    ph_z = _standardize_paired_logit(ref, blind)
    if ph_z is not None:
        saved["paired_z"] = ph_z
    # Drop multi-GB per-seed intermediate arrays before the second seed loads.
    slim_blind = replace(
        blind,
        z_layers=None,
        z_band=None,
        z_patch=None,
        patch_peak=None,
        achrom_morph=None,
        spike=None,
        band_phot=None,
    )
    return slim_blind, saved, dropped, phys_dropped


def _unit_rows_f32(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.asarray(x / np.maximum(norm, 1e-12), dtype=np.float32)


def _clean_evt(vals: AnyFloats, clean: npt.NDArray[np.bool_]) -> Floats:
    """Fit EVT surprise only on non-quarantined rows so artefacts cannot skew GPD."""
    return evt_surprise(np.where(clean, np.asarray(vals, dtype=np.float64), np.nan))


def _build_q6_score(
    payload: dict[str, Any],
    *,
    fids: Ints,
    strata: Ints,
    clean: npt.NDArray[np.bool_],
) -> Floats:
    n = len(payload["sample_id"])
    z_arr = np.asarray(payload["z"], dtype=np.float64)
    z_mean = z_arr.mean(axis=0)
    # Q6 weights physics channels at 1.0 and Engine 1 channels at 1/12.
    phys_keys = ("u_unet", "lobo_ood", "opt_tension", "phot_ood")
    missing = np.full(n, np.nan, dtype=np.float64)
    q6_axes = [
        *(_clean_evt(payload.get(k, missing), clean) for k in phys_keys),
        z_mean[0],
        z_mean[1],
        _seed_disagreement(z_arr),
    ]
    q6_w = np.array([1.0, 1.0, 1.0, 1.0, 1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0])
    raw = e34._fuse_components_by_field(
        np.stack(q6_axes, axis=0),
        fids,
        weights=q6_w,
        strata=strata,
    )
    return np.asarray(np.where(clean, raw, -np.inf), dtype=np.float64)


def _calibrated_sed_lane(
    sed_arr: Floats, cols: tuple[int, ...], *, clean: npt.NDArray[np.bool_]
) -> Floats:
    best = np.full(len(sed_arr), -np.inf, dtype=np.float64)
    for col in cols:
        col_clean = np.where(clean, sed_arr[:, col], np.nan)
        qual = np.isfinite(col_clean) & (col_clean >= SED_Q_MIN_LNB)
        if int(np.sum(qual)) < SED_Q_MIN_ROWS:
            continue
        # Fit EVT on all finite clean rows first, then apply the ln B >= 2.0 floor.
        surp = evt_surprise(col_clean)
        best = np.maximum(best, np.where(qual, surp, -np.inf))
    return best


def _build_sed_q_scores(
    payload: dict[str, Any], n: int, *, clean: npt.NDArray[np.bool_]
) -> tuple[Floats, Floats]:
    sed_lnb = payload.get("sed_lnb")
    if sed_lnb is None:
        empty = np.full(n, -np.inf, dtype=np.float64)
        return empty, empty.copy()
    sed_arr = np.asarray(sed_lnb, dtype=np.float64)
    idx_map = {k: i for i, k in enumerate(SED_CLASS_KEYS)}
    q3_cols = tuple(
        idx_map[k] for k in ("lrd", "dropout_z10", "pop3_heii", "oiii") if k in idx_map
    )
    q5_cols = tuple(idx_map[k] for k in ("brown_dwarf", "white_dwarf") if k in idx_map)
    return (
        _calibrated_sed_lane(sed_arr, q3_cols, clean=clean),
        _calibrated_sed_lane(sed_arr, q5_cols, clean=clean),
    )


def _build_v7_channel_scores(
    payload: dict[str, Any],
    *,
    fids: Ints,
    strata: Ints,
    quar: npt.NDArray[np.bool_],
) -> dict[str, Floats]:
    n = len(payload["sample_id"])
    clean = ~quar
    z_mean = np.asarray(payload["z"], dtype=np.float64).mean(axis=0)
    e3c = np.asarray(payload["e3c_scores"], dtype=np.float64)
    if e3c.shape[1] >= E3C_NUM_COLS:
        q1_raw = np.maximum(_clean_evt(e3c[:, 2], clean), _clean_evt(e3c[:, 3], clean))
        q2_raw = np.max(
            [
                _clean_evt(e3c[:, 0], clean),
                _clean_evt(e3c[:, 1], clean),
                _clean_evt(e3c[:, 4], clean),
            ],
            axis=0,
        )
    else:
        q1_raw, q2_raw = z_mean[3], z_mean[3]
    # PairedInjectionHead enters strictly known-phenomenon lanes, never Q6.
    if "paired_z" in payload:
        pz = np.asarray(payload["paired_z"], dtype=np.float64)
        if pz.ndim == 2 and pz.shape[1] >= 4:  # noqa: PLR2004 4-family routed head.
            q1_raw = np.maximum(q1_raw, _clean_evt(pz[:, 0], clean))
            q2_raw = np.maximum(q2_raw, _clean_evt(pz[:, 1], clean))
        else:
            q1_raw = np.maximum(q1_raw, _clean_evt(pz, clean))
    q3_raw, q5_raw = _build_sed_q_scores(payload, n, clean=clean)
    if "paired_z" in payload:
        pz = np.asarray(payload["paired_z"], dtype=np.float64)
        if pz.ndim == 2 and pz.shape[1] >= 4:  # noqa: PLR2004 4-family routed head.
            q3_raw = np.maximum(q3_raw, _clean_evt(pz[:, 2], clean))
            q5_raw = np.maximum(q5_raw, _clean_evt(pz[:, 3], clean))
    miri_raw = np.asarray(
        payload.get("miri_tension", np.full(n, np.nan)), dtype=np.float64
    )
    miri_surp = evt_surprise(np.where(clean, miri_raw, np.nan))
    q4_miri = np.where(
        clean & np.isfinite(miri_raw) & (miri_raw > 0.0), miri_surp, -np.inf
    )
    return {
        "Q6_unimagined_ood": _build_q6_score(
            payload, fids=fids, strata=strata, clean=clean
        ),
        "Q1_lens_arc": np.where(clean, q1_raw, -np.inf),
        "Q2_transient_point": np.where(clean, q2_raw, -np.inf),
        "Q3_lrd_highz": np.where(clean & np.isfinite(q3_raw), q3_raw, -np.inf),
        "Q4_miri_obscured": q4_miri,
        "Q5_compact_wdbd": np.where(clean & np.isfinite(q5_raw), q5_raw, -np.inf),
    }


def _write_ensemble_outputs(  # noqa: PLR0913 Explicit output path, payload, and queue mode.
    work: Path,
    blinds: list[e34.ExtractedArchive],
    *,
    payload: dict[str, Any],
    fids: Ints,
    strata: Ints | None = None,
    v7: bool = False,
) -> None:
    with written(work / "ensemble_scores.npz") as tmp, tmp.open("wb") as fh:
        np.savez_compressed(fh, **payload)
    flags = payload["quarantine_seeds"]
    quar_all = flags.sum(axis=0) * 2 > len(flags)
    emb = np.concatenate([_unit_rows_f32(b.z_cls) for b in blinds], axis=1)
    ids = payload["sample_id"]
    if v7:
        st_arr = np.zeros(len(ids), dtype=np.intp) if strata is None else strata
        with written(work / "_queue_dpp_ctx.npz") as ctx_tmp, ctx_tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                emb=emb.astype(np.float16),
                strata=st_arr.astype(np.int8),
            )
        q = build_phenomenon_subqueues(
            _build_v7_channel_scores(payload, fids=fids, strata=st_arr, quar=quar_all),
            emb,
            total=min(V7_QUEUE_TOTAL, len(ids)),
            audit_scores=np.asarray(payload["combined"], dtype=np.float64),
            quarantine=quar_all,
            audit_frac=e34.AUDIT_LANE_FRAC,
            group_ids=fids,
        )
    else:
        z_lead = np.asarray(payload["z"], dtype=np.float64).mean(axis=0)[LEAD_AXES]
        pen = 1.0 - e34.ART_RHO_PENALTY * np.asarray(
            payload["rho_art"], dtype=np.float64
        )
        # Exclude single-seed artefacts from disagreement to block steering drift.
        q = split_budget_queue(
            np.where(quar_all, -np.inf, payload["combined"]),
            np.where(quar_all, -np.inf, np.max(z_lead, axis=0) * pen),
            np.where(flags.any(axis=0), -np.inf, payload["ood"]),
            emb,
            total=min(e34.TOP_SHORTLIST, len(ids)),
            group_ids=fids,
        )
    i = q["index"].to_numpy()
    with written(work / "ensemble_queue.csv") as q_tmp:
        q.assign(
            sample_id=ids[i], ra=blinds[0].ra_deg[i], dec=blinds[0].dec_deg[i]
        ).to_csv(q_tmp, index=False)


def _ckpt_meta(path: Path) -> dict[str, Any]:
    if path.suffix == ".safetensors":
        return dict(read_safetensors_metadata(path))
    if path.suffix in {".pt", ".pth"}:
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        return dict(raw) if isinstance(raw, dict) else {}
    return {}


def _backbone_train_manifest_sha256(path: Path) -> str:
    if path.suffix == ".safetensors":
        return str(_ckpt_meta(path).get("manifest_sha256") or "").strip()
    return ""


def _ensemble_provenance(
    ctx: _RunCtx, total_dropped: int, *, phys_dropped: int = 0
) -> str:
    hst_b = ctx.spec.get("hst_sidecar_blind") or ctx.spec.get("hst_sidecar")
    return json.dumps(
        {
            "git_sha": git_sha(),
            "cache_version": e34.CACHE_VERSION,
            "engine4_v7": _is_v7_spec(ctx.spec),
            "preset": str(ctx.spec.get("preset", "vit_l_plus_36")),
            "unet_preset": str(ctx.spec.get("unet_preset", "het_35m")),
            "tta_views": int(ctx.spec.get("tta_views", e34.NUM_D4_VIEWS)),
            "max_ref": int(ctx.spec.get("max_ref") or 0),
            "max_phys_ref": int(ctx.spec.get("max_phys_ref") or 0),
            "phys_ref_overlap_dropped": phys_dropped,
            "strict_blind": bool(ctx.spec.get("strict_blind", False)),
            "band_match_ref": bool(ctx.spec.get("band_match_ref", False)),
            "mahal_unit_norm": bool(ctx.spec.get("mahal_unit_norm", False)),
            "veto_pi_tail": ctx.spec.get("veto_pi_tail"),
            "ref_disjoint_status": (
                "ref_disjoint" if total_dropped == 0 else "ref_overlap_dropped"
            ),
            "backbone_sha256s": [file_sha256(Path(p)) for p in ctx.spec["backbones"]],
            "backbone_train_manifest_sha256s": [
                _backbone_train_manifest_sha256(Path(p)) for p in ctx.spec["backbones"]
            ],
            "unet_sha256s": [file_sha256(Path(p)) for p in ctx.spec["unets"]],
            "paired_head_sha256s": [
                file_sha256(Path(p)) for p in ctx.spec.get("paired_heads", [])
            ],
            "ref_manifest_sha256": file_sha256(Path(ctx.spec["ref"])),
            "blind_manifest_sha256": file_sha256(Path(ctx.spec["blind"])),
            "holdout_null_ref_sha256": _opt_file_sha(ctx.spec, "holdout_null_ref"),
            "phys_null_ref_sha256": _opt_file_sha(ctx.spec, "phys_null_ref"),
            "hst_sidecar_ref_sha256": _opt_file_sha(ctx.spec, "hst_sidecar_ref"),
            "hst_sidecar_blind_sha256": file_sha256(Path(hst_b)) if hst_b else "",
            "veto_model_sha256": _opt_file_sha(ctx.spec, "veto_model"),
        },
        sort_keys=True,
    )


def _attach_v7_ensemble_fields(
    payload: dict[str, Any],
    scored: list[ScoredSeed],
    *,
    veto_seeds: npt.NDArray[Any] | None,
    has_hst: npt.NDArray[np.bool_] | None,
) -> None:
    if veto_seeds is not None:
        payload["veto_proba"] = veto_seeds.mean(axis=0).astype(np.float32)
        payload["veto_proba_seeds"] = veto_seeds.astype(np.float32)
    if has_hst is not None:
        payload["has_hst"] = has_hst
    for opt_k in (
        "sed_lnb",
        "miri_tension",
        "lobo_ood",
        "opt_tension",
        "phot_ood",
        "u_cohort_dist",
        "compact_ratio",
    ):
        if opt_k in scored[0][1]:
            payload[opt_k] = np.asarray(scored[0][1][opt_k], dtype=np.float32)
    ph_parts = [
        np.asarray(s[1]["paired_z"], dtype=np.float64)
        for s in scored
        if "paired_z" in s[1]
    ]
    if ph_parts:
        payload["paired_z"] = np.mean(np.stack(ph_parts, axis=0), axis=0).astype(
            np.float32
        )


def _assemble_ensemble_payload(
    ctx: _RunCtx,
    scored: list[ScoredSeed],
    *,
    ids: list[str],
    unet_e3c: Float32s,
    u_unet_mi: Float32s,
) -> tuple[dict[str, Any], Ints, Ints]:
    bl0 = scored[0][0]
    rho_seeds = np.stack([s[1]["rho_art"] for s in scored], axis=0)
    flags = np.array([s[1]["quarantine"] for s in scored], dtype=np.bool_)
    veto_seeds = (
        np.stack([s[1]["veto_proba"] for s in scored], axis=0)
        if all("veto_proba" in s[1] for s in scored)
        else None
    )
    has_hst = (
        np.asarray(scored[0][1]["has_hst"], dtype=np.bool_)
        if "has_hst" in scored[0][1]
        else None
    )
    fids = e34._field_ids(bl0.field_names, offset=e34.BLIND_FIELD_OFFSET)
    strata = e34._coverage_strata(bl0, has_hst=has_hst)
    quar = flags.sum(axis=0) * 2 > len(flags)
    combined, ood, z = ensemble(
        np.stack([s[1]["components"].T for s in scored]),
        rho_seeds,
        u_unet_mi.astype(np.float64),
        fids=fids,
        strata=strata,
        v7=_is_v7_spec(ctx.spec),
        veto_proba=veto_seeds,
        quarantine=quar,
    )
    payload: dict[str, Any] = {
        "sample_id": np.array(ids, dtype=np.str_),
        "field": np.array(bl0.field_names, dtype=np.str_),
        "ra_deg": bl0.ra_deg,
        "dec_deg": bl0.dec_deg,
        "combined": combined,
        "rank": e34._rank_descending(combined, quarantine=quar),
        "ood": ood,
        "rho_art": rho_seeds.mean(axis=0),
        "rho_art_seeds": rho_seeds,
        "u_unet": u_unet_mi,
        "e3c_scores": unet_e3c,
        "z": z,
        "quarantine": quar,
        "quarantine_seeds": flags,
        "ref_overlap_dropped": np.array([s[2] for s in scored], dtype=np.int64),
        "provenance_json": np.array(
            _ensemble_provenance(
                ctx,
                sum(s[2] for s in scored),
                phys_dropped=max((s[3] for s in scored), default=0),
            ),
            dtype=np.str_,
        ),
    }
    _attach_v7_ensemble_fields(payload, scored, veto_seeds=veto_seeds, has_hst=has_hst)
    return payload, fids, strata


def _score_pass(ctx: _RunCtx, n: int) -> None:
    ids, unet_e3c, u_unet_mi = _load_unet_named_shards(ctx.out, n)
    phys_ref_raw = _load_phys_null_ref_raw(ctx)
    scored = [
        _score_one_seed(
            ctx, seed, unet_e3c=unet_e3c, ids=ids, phys_ref_raw=phys_ref_raw
        )
        for seed in range(len(ctx.spec["backbones"]))
    ]
    payload, fids, strata = _assemble_ensemble_payload(
        ctx, scored, ids=ids, unet_e3c=unet_e3c, u_unet_mi=u_unet_mi
    )
    _write_ensemble_outputs(
        ctx.work,
        [s[0] for s in scored],
        payload=payload,
        fids=fids,
        strata=strata,
        v7=_is_v7_spec(ctx.spec),
    )


def _check_backbones(backbones: list[str], presets: str | list[str]) -> None:
    p_list = [presets] * len(backbones) if isinstance(presets, str) else list(presets)
    if len(p_list) != len(backbones):
        msg = (
            f"ensemble.json presets length {len(p_list)} != backbones {len(backbones)}."
        )
        raise ValueError(msg)
    for p_str, preset in zip(backbones, p_list, strict=True):
        if preset not in BACKBONE_PRESETS:
            msg = f"Unknown backbone preset {preset!r} in ensemble.json."
            raise ValueError(msg)
        path = Path(p_str)
        meta = _ckpt_meta(path)
        if path.suffix == ".safetensors":
            unit = meta.get("flux_unit")
            if unit != "nJy":
                msg = f"{path} has flux_unit={unit!r}, expected 'nJy'."
                raise RuntimeError(msg)
        got_p = str(meta.get("preset") or "")
        if got_p and got_p != preset:
            msg = (
                f"{path} has preset={got_p!r}, but ensemble.json requested {preset!r}."
            )
            raise ValueError(msg)


def _check_unet_units(unets: list[str]) -> None:
    for path in unets:
        meta = read_safetensors_metadata(Path(path))
        unit = meta.get("flux_unit")
        if unit != "nJy":
            msg = (
                f"{path} has flux_unit={unit!r}, expected 'nJy'. "
                "Retrain Engine 3 in canonical nJy units."
            )
            raise RuntimeError(msg)
        gate = meta.get("c1_gate")
        if gate != "pass":
            msg = (
                f"{path} has c1_gate={gate!r}, expected 'pass'. "
                "Refusing U-Net weights without a passing c1_gate metadata flag."
            )
            raise RuntimeError(msg)


def _checkpoint_seed(path: Path) -> str:
    seed = _ckpt_meta(path).get("seed")
    return "" if seed is None else str(seed).strip()


def _check_distinct_seeds(
    paths: list[str], *, kind: str, presets: list[str] | None = None
) -> None:
    keys: list[tuple[str, str]] = []
    for idx, p in enumerate(paths):
        seed = _checkpoint_seed(Path(p))
        if not seed:
            sys.stderr.write(
                f"[laptop_worker] {p} records no seed metadata. Skipping seed check.\n"
            )
        else:
            pr = presets[idx] if presets is not None else ""
            keys.append((pr, seed))
    if len(keys) != len(set(keys)):
        msg = f"ensemble.json {kind} must come from distinct training seeds."
        raise ValueError(msg)


def _validate_runtime_options(spec: dict[str, Any]) -> None:
    unet_preset = str(spec.get("unet_preset", "het_35m"))
    if unet_preset not in RESIDUAL_PRESETS:
        msg = f"Unknown unet_preset {unet_preset!r} in ensemble.json."
        raise ValueError(msg)
    tta_views = int(spec.get("tta_views", e34.NUM_D4_VIEWS))
    if tta_views not in e34.ALLOWED_TTA_VIEWS:
        msg = f"Unsupported tta_views {tta_views!r} in ensemble.json."
        raise ValueError(msg)


def _validate_spec(spec: dict[str, Any]) -> None:
    for key in ("ref", "blind"):
        if not spec.get(key):
            msg = f"ensemble.json requires a non-empty {key!r} manifest path."
            raise ValueError(msg)
    backbones = list(spec.get("backbones", []))
    if len(backbones) < MIN_BACKBONES:
        msg = f"ensemble.json requires at least {MIN_BACKBONES} backbone checkpoints."
        raise ValueError(msg)
    if len({file_sha256(Path(p)) for p in backbones}) != len(backbones):
        msg = (
            "ensemble.json backbones must have at least two distinct "
            "checkpoint weights."
        )
        raise ValueError(msg)
    presets = _spec_presets(spec)
    _check_backbones(backbones, presets)
    _check_distinct_seeds(backbones, kind="backbones", presets=presets)
    _validate_runtime_options(spec)
    unets = list(spec.get("unets", []))
    if not unets:
        msg = "ensemble.json requires at least one U-Net checkpoint."
        raise ValueError(msg)
    _check_unet_units(unets)
    if len({file_sha256(Path(p)) for p in unets}) != len(unets):
        msg = "ensemble.json unets must not repeat identical checkpoint weights."
        raise ValueError(msg)
    _check_distinct_seeds(unets, kind="unets")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--pass-name", required=True)
    p.add_argument("--start-row", type=int, default=0)
    p.add_argument("--end-row", type=int, default=0)
    p.add_argument("--n-objects", type=int, required=True)
    p.add_argument("--vram-fraction", type=float, default=WDDM_VRAM_FRACTION)
    return p.parse_args(argv)


def _resolve_n_objects(args: argparse.Namespace) -> int:
    n = int(args.n_objects)
    if n < 1:
        msg = f"--n-objects must be at least 1, got {n}."
        raise ValueError(msg)
    span = int(args.end_row) - int(args.start_row)
    if args.end_row > 0 and (args.start_row != 0 or span < n):
        msg = "Ranks are global, so --chunk-size must cover every object."
        raise ValueError(msg)
    return n


def _unet_cache_dir(work: Path, spec: dict[str, Any]) -> Path:
    parts = [
        str(e34.CACHE_VERSION),
        str(spec.get("unet_preset", "het_35m")),
        str(_is_v7_spec(spec)),
        str(int(spec.get("grid_offset_px", 0))),
        file_sha256(Path(spec["blind"])),
        *(file_sha256(Path(p)) for p in spec["unets"]),
    ]
    digest = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]
    return work / f"unet_{digest}"


def _run_backbone_pass(ctx: _RunCtx, n: int) -> None:
    strict_blind = bool(ctx.spec.get("strict_blind", False))
    for seed in range(len(ctx.spec["backbones"])):
        ref, blind = _archives(ctx, seed)
        if len(blind.sample_ids) != n:
            got_n = len(blind.sample_ids)
            msg = f"The blind manifest holds {got_n} objects, not {n}."
            raise ValueError(msg)
        # Fail fast on strict_blind or gutted reference before the U-Net pass.
        e34._filter_ref_overlap(ref, blind, strict_blind=strict_blind)
        # Release multi-GB per-seed archives and CUDA cache between seeds.
        del ref, blind
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> int:
    """Run the pass that deploy_laptop names."""
    args = _parse_args(argv)
    work = Path(args.work_dir)
    n = _resolve_n_objects(args)
    spec: dict[str, Any] = json.loads((work / "ensemble.json").read_bytes())
    _validate_spec(spec)
    dev = torch.device(configure_wddm_runtime(vram_fraction=float(args.vram_fraction)))
    if dev.type != "cuda":
        msg = "CUDA is unavailable."
        raise RuntimeError(msg)
    ctx = _RunCtx(spec, work, _unet_cache_dir(work, spec), dev)
    stage = str(args.pass_name)
    if stage == STEP_BACKBONE:
        _run_backbone_pass(ctx, n)
    elif stage == STEP_RESIDUALS:
        _unet_pass(ctx)
    elif stage == STEP_TRIAGE:
        _score_pass(ctx, n)
    else:
        msg = f"Unknown pass_name: {stage!r}."
        raise ValueError(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
