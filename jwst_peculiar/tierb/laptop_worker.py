"""Run one deploy_laptop pass of the multi-backbone, multi-U-Net ensemble."""
# Sibling module reuses stage_e34 internals to avoid widening its public API.
# ruff: noqa: SLF001
# pyright: reportPrivateUsage=false

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
import hashlib
import json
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
from jwst_peculiar.tierb.manifold import artifact_gated_disagreement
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
from jwst_peculiar.triage import split_budget_queue

if TYPE_CHECKING:
    from collections.abc import Generator

    import numpy.typing as npt

    AnyFloats = npt.NDArray[np.floating[Any]]
    Floats = npt.NDArray[np.float64]
    Float32s = npt.NDArray[np.float32]
    Ints = npt.NDArray[np.intp]
    Sample = dict[str, torch.Tensor]

LEAD_AXES = [3, 5]  # Engine 3C and tension can each find a rare source alone.
SEED_AXES = [0, 1, 2]  # Cohort, OAS/midpc, and patch depend on seed (SAE retired).
MIN_BACKBONES = 1
MAX_INFER_BANDS = 96  # Caps 18-band MINERVA U-Net pass <= 3.2 GiB VRAM on laptop.
DEFAULT_E3C_WORKERS = 4
MU_CLAMP = 25.0
STEP_BACKBONE, STEP_RESIDUALS, STEP_TRIAGE = PASS_NAMES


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


def _archives(
    ctx: _RunCtx, seed: int
) -> tuple[e34.ExtractedArchive, e34.ExtractedArchive]:
    preset = _spec_presets(ctx.spec)[seed]
    tta_views = int(ctx.spec.get("tta_views", e34.NUM_D4_VIEWS))
    bb_path = Path(ctx.spec["backbones"][seed])
    bb_sha = file_sha256(bb_path)
    phys_dir = (
        Path(ctx.spec["phys_cache_dir"]) if ctx.spec.get("phys_cache_dir") else None
    )
    e3c_v7 = _is_v7_spec(ctx.spec)
    model, _ = e34._load_backbone_and_readout(
        preset, bb_path, e2_ckpt=None, dev=ctx.dev
    )
    ref_manifest = Path(ctx.spec.get("holdout_null_ref") or ctx.spec["ref"])
    ref = e34.extract_archive_features(
        ref_manifest,
        model,
        None,
        opts=e34.ExtractOptions(
            work_dir=ctx.work,
            max_objects=int(ctx.spec.get("max_ref", 0)),
            tta_views=tta_views,
            e3c_v7=e3c_v7,
            phys_cache_dir=phys_dir,
            backbone_sha256=bb_sha,
        ),
    )
    blind = e34.extract_archive_features(
        Path(ctx.spec["blind"]),
        model,
        None,
        opts=e34.ExtractOptions(
            work_dir=ctx.work,
            max_objects=0,
            tta_views=tta_views,
            e3c_v7=e3c_v7,
            phys_cache_dir=phys_dir,
            backbone_sha256=bb_sha,
        ),
    )
    return ref, blind


def _prepare_unet_phase_input(
    x4: torch.Tensor,
    meta: torch.Tensor,
    *,
    ctx_mask: torch.Tensor,
    net: HeteroscedasticResidualUNet,
    raw: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    c_m = (~ctx_mask).to(dtype=x4.dtype)
    vis = x4 * c_m
    if net.cfg.in_ch >= 5 and raw is not None:  # noqa: PLR2004 v7 validity channel.
        flux, wht, b_idx, s_id = raw
        valid = ((wht > 0.0) & torch.isfinite(flux)).to(dtype=x4.dtype).unsqueeze(1)
        vis = torch.cat([vis, valid * c_m], dim=1)
        if net.cfg.mode == "ctx_stem":
            cross, has_c = build_cross_arm_context(
                flux,
                wht,
                m_opt=meta,
                batch_idx=b_idx,
                stream_id=s_id,
                max_shift_px=0.0,
            )
            vis = torch.cat([vis, cross.to(dtype=vis.dtype)], dim=1)
            meta = torch.cat([meta, has_c.to(dtype=meta.dtype)], dim=1)
        elif net.cfg.mode == "xband_cbpa":
            zeros = torch.zeros((len(flux), 2), device=meta.device, dtype=meta.dtype)
            meta = torch.cat([meta, zeros], dim=1)
    if x4.device.type == "cuda":
        vis = vis.contiguous(memory_format=torch.channels_last)
    return vis, meta


@torch.no_grad()
def _unet_moments(
    nets: list[HeteroscedasticResidualUNet],
    masks: tuple[torch.Tensor, torch.Tensor],
    *,
    x4: torch.Tensor,
    meta: torch.Tensor,
    raw: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Models-outer / phases-inner keeps peak activation VRAM minimal on laptops.
    mu = torch.zeros(
        (len(nets), x4.shape[0], *x4.shape[2:]), device=x4.device, dtype=torch.float32
    )
    lv = torch.zeros_like(mu)
    b_idx = None if raw is None else raw[2]
    s_id = None if raw is None else raw[3]
    for m, net in enumerate(nets):
        is_cbpa = net.cfg.mode == "xband_cbpa"
        for score, ctx in zip(*masks, strict=True):
            x_in, m_in = _prepare_unet_phase_input(
                x4, meta, ctx_mask=ctx, net=net, raw=raw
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
def _unet_host(
    nets: list[HeteroscedasticResidualUNet],
    masks: tuple[torch.Tensor, torch.Tensor],
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    batch_stream: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flux, wht, meta = tensors
    mu, lv = _unet_moments(
        nets,
        masks,
        x4=derive_four_channel_inputs(flux, wht),
        meta=meta,
        raw=None if batch_stream is None else (flux, wht, *batch_stream),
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
    return host, (f0_sq + host.square()) * epi, mi


def _score_e3c_cpu_batch(
    samples: list[Sample],
    kernels: list[Floats],
    parts: list[tuple[torch.Tensor, ...]],
    *,
    e3c_v7: bool,
) -> tuple[list[list[float]], list[float]]:
    scorer = e34._quick_e3c_v7_scores if e3c_v7 else e34._quick_e3c_max_scores
    e3c_out: list[list[float]] = []
    mi_out: list[float] = []
    for s, rk, h, v, u in zip(samples, kernels, *parts, strict=True):
        e3c_out.append(scorer(s, rk, host=(h.numpy(), v.numpy())).tolist())
        mi_out.append(max((float(val) for val in u.tolist()), default=0.0))
    return e3c_out, mi_out


def _unet_chunk_gpu(
    nets: list[HeteroscedasticResidualUNet],
    masks: tuple[torch.Tensor, torch.Tensor],
    samples: list[Sample],
    *,
    dev: torch.device,
    e3c_v7: bool,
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
    """Cast non-head Conv2d/Linear weights to BF16 while keeping net.head FP32."""
    for name, mod in net.named_modules():
        if name == "head" or name.startswith("head."):
            mod.to(dtype=torch.float32)
        elif isinstance(mod, (nn.Conv2d, nn.Linear)):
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


def _field_kernel(rk: dict[str, Floats], sid: str) -> Floats:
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
    rk: dict[str, Floats],
    e3c_v7: bool = False,
    e3c_workers: int = DEFAULT_E3C_WORKERS,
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
                nets, masks, sub_s, dev=masks[0].device, e3c_v7=e3c_v7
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
    rk = {
        k: v[0]
        for k, v in e34._measure_manifest_autocorr(
            urls,
            ctx.work / "fifo_ac",
            cache_path=ctx.work / "autocorr.npz",
            shard_digests=e34._read_shard_digests(blind_path),
        ).items()
    }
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


def ensemble(
    comps: AnyFloats,
    rho: AnyFloats,
    u_unet: AnyFloats,
    *,
    fids: Ints,
    strata: Ints,
) -> tuple[Floats, Floats, Floats]:
    """Fuse (M, K, N) components into the consensus score, seed OOD, and z."""
    c_arr = np.asarray(comps, dtype=np.float64)
    rho_raw = np.asarray(rho, dtype=np.float64)
    z = np.zeros_like(c_arr)
    groups = e34._stratified_groups(fids, strata)
    for grp in np.unique(groups):
        rows = np.flatnonzero(groups == grp)
        p = rankdata(-c_arr[..., rows], axis=-1) / (len(rows) + 1.0)
        z[..., rows] = -ndtri(p)
    combined = e34._fuse_components_by_field(
        z.mean(axis=0)[list(e34.FUSED_COMPONENTS)],
        fids,
        weights=e34.FAMILY_WEIGHTS,
        strata=strata,
    ) * (1.0 - e34.ART_RHO_PENALTY * rho_raw.mean(axis=0))
    if c_arr.shape[0] > 1:
        d2 = z[:, SEED_AXES].var(axis=0)
        d2_mean = (d2 / np.maximum(d2.mean(axis=1, keepdims=True), 1e-12)).mean(axis=0)
    else:
        d2_mean = np.zeros(c_arr.shape[2], dtype=np.float64)
    ood = e34._fuse_components_by_field(
        np.stack([d2_mean, np.asarray(u_unet, dtype=np.float64)]),
        fids,
        strata=strata,
    )
    return (
        combined,
        artifact_gated_disagreement(
            ood, rho_raw.max(axis=0), rho_cap=e34.SPIKE_FLAG_MIN
        ),
        z,
    )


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
                {k: np.array(z[k]) for k in ("components", "rho_art", "quarantine")}
                if ok
                else None
            )
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
        return None


def _score_one_seed(
    ctx: _RunCtx,
    seed: int,
    *,
    unet_e3c: npt.NDArray[np.float32],
    ids: list[str],
) -> tuple[e34.ExtractedArchive, dict[str, np.ndarray[Any, Any]], int]:
    ref, blind = _archives(ctx, seed)
    if blind.sample_ids != ids:
        msg = "U-Net and backbone rows differ."
        raise ValueError(msg)
    strict_blind = bool(ctx.spec.get("strict_blind", False))
    ref, dropped = e34._filter_ref_overlap(ref, blind, strict_blind=strict_blind)
    dst = ctx.work / f"score_s{seed}"
    seed_prov: dict[str, Any] = {
        "git_sha": git_sha(),
        "tta_views": int(ctx.spec.get("tta_views", e34.NUM_D4_VIEWS)),
        "backbone_sha256": file_sha256(Path(ctx.spec["backbones"][seed])),
        "unet_sha256s": [file_sha256(Path(p)) for p in ctx.spec["unets"]],
        "ref_manifest_sha256": file_sha256(Path(ctx.spec["ref"])),
        "blind_manifest_sha256": file_sha256(Path(ctx.spec["blind"])),
        "strict_blind": strict_blind,
        "max_ref": int(ctx.spec.get("max_ref", 0)),
        "ref_overlap_dropped": dropped,
    }
    saved = _try_resume_seed_scores(dst, want_prov=seed_prov, ids=ids)
    if saved is None:
        blind = replace(blind, e3c_scores=unet_e3c)
        if _is_v7_spec(ctx.spec):
            hst_b = ctx.spec.get("hst_sidecar_blind") or ctx.spec.get("hst_sidecar")
            hst_r = ctx.spec.get("hst_sidecar_ref")
            e34.run_engine4_v7(
                ref,
                blind,
                opts=e34.Engine4V7Options(
                    work_dir=dst,
                    seed=42 + seed,
                    mahal_unit_norm=bool(ctx.spec.get("mahal_unit_norm", False)),
                    hst_sidecar_ref=Path(hst_r) if hst_r else None,
                    hst_sidecar_blind=Path(hst_b) if hst_b else None,
                    band_match_ref=bool(ctx.spec.get("band_match_ref", False)),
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
        with np.load(dst / "blind_scores.npz", allow_pickle=False) as z:
            saved = {k: np.array(z[k]) for k in ("components", "rho_art", "quarantine")}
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
    return slim_blind, saved, dropped


def _unit_rows_f32(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.asarray(x / np.maximum(norm, 1e-12), dtype=np.float32)


def _write_ensemble_outputs(
    work: Path,
    blinds: list[e34.ExtractedArchive],
    *,
    payload: dict[str, Any],
    fids: Ints,
) -> None:
    with written(work / "ensemble_scores.npz") as tmp, tmp.open("wb") as fh:
        np.savez_compressed(fh, **payload)
    flags = payload["quarantine_seeds"]
    quar_all = flags.sum(axis=0) * 2 > len(flags)
    score = np.where(quar_all, -np.inf, payload["combined"])
    z_lead = np.asarray(payload["z"], dtype=np.float64).mean(axis=0)[LEAD_AXES]
    penalty = 1.0 - e34.ART_RHO_PENALTY * np.asarray(
        payload["rho_art"], dtype=np.float64
    )
    exploit = np.where(quar_all, -np.inf, np.max(z_lead, axis=0) * penalty)
    # Exclude single-seed artefacts from the disagreement lane so steering
    # asymmetry between seeds cannot fill the queue.
    split = np.where(flags.any(axis=0), -np.inf, payload["ood"])
    emb = np.concatenate([_unit_rows_f32(b.z_cls) for b in blinds], axis=1)
    ids = payload["sample_id"]
    q = split_budget_queue(
        score,
        exploit,
        split,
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


def _ensemble_provenance(ctx: _RunCtx, total_dropped: int) -> str:
    return json.dumps(
        {
            "git_sha": git_sha(),
            "cache_version": e34.CACHE_VERSION,
            "preset": str(ctx.spec.get("preset", "vit_l_plus_36")),
            "unet_preset": str(ctx.spec.get("unet_preset", "het_35m")),
            "tta_views": int(ctx.spec.get("tta_views", e34.NUM_D4_VIEWS)),
            "max_ref": int(ctx.spec.get("max_ref") or 0),
            "strict_blind": bool(ctx.spec.get("strict_blind", False)),
            "ref_disjoint_status": (
                "ref_disjoint" if total_dropped == 0 else "ref_overlap_dropped"
            ),
            "backbone_sha256s": [file_sha256(Path(p)) for p in ctx.spec["backbones"]],
            "backbone_train_manifest_sha256s": [
                _backbone_train_manifest_sha256(Path(p)) for p in ctx.spec["backbones"]
            ],
            "unet_sha256s": [file_sha256(Path(p)) for p in ctx.spec["unets"]],
            "ref_manifest_sha256": file_sha256(Path(ctx.spec["ref"])),
            "blind_manifest_sha256": file_sha256(Path(ctx.spec["blind"])),
        },
        sort_keys=True,
    )


def _score_pass(ctx: _RunCtx, n: int) -> None:
    ids, unet_e3c, u_unet_mi = _load_unet_named_shards(ctx.out, n)
    scored = [
        _score_one_seed(ctx, seed, unet_e3c=unet_e3c, ids=ids)
        for seed in range(len(ctx.spec["backbones"]))
    ]
    blinds = [s[0] for s in scored]
    rho_seeds = np.stack([s[1]["rho_art"] for s in scored], axis=0)
    flags = np.array([s[1]["quarantine"] for s in scored], dtype=np.bool_)
    fids = e34._field_ids(blinds[0].field_names, offset=e34.BLIND_FIELD_OFFSET)
    combined, ood, z = ensemble(
        np.stack([s[1]["components"].T for s in scored]),
        rho_seeds,
        u_unet_mi.astype(np.float64),
        fids=fids,
        strata=e34._coverage_strata(blinds[0]),
    )
    quar = flags.sum(axis=0) * 2 > len(flags)
    _write_ensemble_outputs(
        ctx.work,
        blinds,
        payload={
            "sample_id": np.array(ids, dtype=np.str_),
            "field": np.array(blinds[0].field_names, dtype=np.str_),
            "ra_deg": blinds[0].ra_deg,
            "dec_deg": blinds[0].dec_deg,
            "combined": combined,
            "rank": e34._rank_descending(combined, quarantine=quar),
            "ood": ood,
            "rho_art": rho_seeds.mean(axis=0),
            "rho_art_seeds": rho_seeds,
            "u_unet": u_unet_mi,
            "z": z.astype(np.float32),
            "quarantine": quar,
            "quarantine_seeds": flags,
            "ref_overlap_dropped": np.array([s[2] for s in scored], dtype=np.int64),
            "provenance_json": np.array(
                _ensemble_provenance(ctx, sum(s[2] for s in scored)), dtype=np.str_
            ),
        },
        fids=fids,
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
        strict_blind = bool(spec.get("strict_blind", False))
        for seed in range(len(spec["backbones"])):
            ref, blind = _archives(ctx, seed)
            if len(blind.sample_ids) != n:
                got_n = len(blind.sample_ids)
                msg = f"The blind manifest holds {got_n} objects, not {n}."
                raise ValueError(msg)
            # Fail fast on strict_blind or gutted reference before the U-Net pass.
            e34._filter_ref_overlap(ref, blind, strict_blind=strict_blind)
            # Release multi-GB per-seed archives before loading the second seed.
            del ref, blind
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
