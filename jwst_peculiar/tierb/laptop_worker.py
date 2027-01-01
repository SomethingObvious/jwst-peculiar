"""Run one deploy_laptop pass of the multi-backbone, multi-U-Net ensemble."""
# Sibling module reuses stage_e34 internals to avoid widening its public API.
# ruff: noqa: SLF001
# pyright: reportPrivateUsage=false

from __future__ import annotations

import argparse
from concurrent.futures import (
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
)
from contextlib import closing
from dataclasses import dataclass, replace
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, NamedTuple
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
    _validate_backbone_meta,
    derive_four_channel_inputs,
    read_safetensors_metadata,
)
from jwst_peculiar.tierb.cloud import (
    bf16_autocast,
    file_sha256,
    git_sha,
    stream_shards_fifo,
    url_basename,
)
from jwst_peculiar.tierb.deploy_laptop import (
    PASS_NAMES,
    WDDM_VRAM_FRACTION,
    configure_wddm_runtime,
)
from jwst_peculiar.tierb.harmonize import CANONICAL_F0, radius_grid
from jwst_peculiar.tierb.hst_sidecar import validate_hst_sidecar
from jwst_peculiar.tierb.manifold import (
    PhysicalArtifactVeto,
    artifact_gated_disagreement,
)
from jwst_peculiar.tierb.paired_head import (
    PairedHeadConfig,
    load_paired_head,
    read_paired_head_promoted_cols,
)
from jwst_peculiar.tierb.residuals import (
    E3C_COLS,
    E3C_MAX_BANDS_V7,
    E3C_NUM_COLS,
    RESIDUAL_PRESETS,
    HeteroscedasticResidualUNet,
    UnetRawBatch,
    build_cross_arm_context,
    clear_e3c_caches,
    make_guarded_checkerboard_masks,
    prepare_unet_inputs,
    unet_aleatoric_variance,
)
from jwst_peculiar.tierb.spectral import SED_CLASS_KEYS
from jwst_peculiar.triage import (
    build_phenomenon_subqueues,
    evt_surprise,
    split_budget_queue,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    AnyFloats = npt.NDArray[np.floating[Any]]
    Floats = npt.NDArray[np.float64]
    Float32s = npt.NDArray[np.float32]
    Ints = npt.NDArray[np.intp]
    Sample = dict[str, torch.Tensor]
    ScoredSeed = tuple[e34.ExtractedArchive, dict[str, np.ndarray[Any, Any]], int, int]
    PhysRefState = tuple[e34.ExtractedArchive | None, int, str]
    E3cNumpyItem = (
        tuple[
            Float32s,
            Float32s,
            Ints,
            Floats,
            Floats,
            Floats | tuple[Floats, Floats],
            Float32s,
            Float32s,
            Float32s,
            float,
        ]
        | None
    )

LEAD_AXES = [3, 5]  # Engine 3C and tension can each find a rare source alone.
SEED_AXES = [0, 1, 2]  # Cohort, OAS/midpc, and patch depend on seed (SAE retired).
MIN_BACKBONES = 1
MAX_INFER_BANDS = 96  # Caps 18-band MINERVA U-Net pass <= 3.2 GiB VRAM on laptop.
DEFAULT_E3C_WORKERS = 4
PROC_E3C_MIN_OBJECTS = 512
PROC_E3C_HIGH_RAM_GIB = 40.0
COMPILE_BACKBONE_MIN_OBJECTS = 2048
COMPILE_UNET_MIN_OBJECTS = 512
_RESUME_SEED_FIELDS = frozenset({
    "ra_deg",
    "dec_deg",
    "z_cls",
    "paired_logit",
    "phot_vec",
    "u_obs",
})
_BACKBONE_PASS_FIELDS = frozenset({"ra_deg", "dec_deg"})
MU_CLAMP = 25.0
V7_QUEUE_TOTAL = 300
SED_Q_MIN_LNB = 2.0
SED_Q_MIN_ROWS = 10
STEP_BACKBONE, STEP_RESIDUALS, STEP_TRIAGE = PASS_NAMES
_V7_SCALAR_KEYS = (
    "sed_lnb",
    "miri_tension",
    "lobo_ood",
    "opt_tension",
    "phot_ood",
    "u_cohort_dist",
    "compact_ratio",
)
_SEED_SCORE_KEYS = (
    "components",
    "rho_art",
    "quarantine",
    "veto_proba",
    "has_hst",
    *_V7_SCALAR_KEYS,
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
    return unet_p in RESIDUAL_PRESETS and RESIDUAL_PRESETS[unet_p].is_v7


def _spec_paired_head_paths(spec: dict[str, Any]) -> list[str]:
    paths = [str(p) for p in spec.get("paired_heads", [])]
    single = spec.get("paired_head")
    if single and str(single) not in paths:
        paths.append(str(single))
    return paths


def _paired_head_meta(spec: dict[str, Any]) -> list[tuple[Path, dict[str, str]]]:
    return [
        (Path(p_str), read_safetensors_metadata(Path(p_str)))
        for p_str in _spec_paired_head_paths(spec)
    ]


def _matching_paired_head_paths(
    spec: dict[str, Any], *, bb_sha: str
) -> tuple[list[Path], str]:
    cands: list[tuple[Path, int]] = []
    for p, meta in _paired_head_meta(spec):
        meta_sha = str(meta.get("backbone_sha256", "")).strip()
        if not meta_sha or meta_sha != bb_sha:
            continue
        cands.append((p, int(meta.get("num_outputs", "1"))))
    if not cands:
        return [], ""
    # Prefer highest num_outputs (e.g. 4-family over legacy 1-output) in mixed folders.
    max_out = max(n_out for _, n_out in cands)
    matched = [p for p, n_out in cands if n_out == max_out]
    shas = [file_sha256(p) for p in matched]
    return matched, hashlib.sha256("|".join(shas).encode()).hexdigest()[:16]


def _matching_promoted_cols(
    spec: dict[str, Any], *, bb_sha: str
) -> tuple[bool, ...] | None:
    matched, _ = _matching_paired_head_paths(spec, bb_sha=bb_sha)
    if not matched:
        return None
    flags = [read_paired_head_promoted_cols(p) for p in matched]
    present = [f for f in flags if f is not None]
    if not present:
        return None
    return tuple(all(f[i] for f in present) for i in range(len(present[0])))


def _release_loaded_models(
    loaded: list[tuple[Any, tuple[Any, ...]]], *, did_compile: bool
) -> None:
    if not loaded:
        return
    bb_loaded, heads_loaded = loaded.pop()
    bb_loaded._rope_cache.clear()
    del bb_loaded, heads_loaded
    if did_compile:
        torch._dynamo.reset()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _archives(
    ctx: _RunCtx,
    seed: int,
    *,
    load_fields: frozenset[str] | None = None,
    compile_blocks: bool = False,
) -> tuple[e34.ExtractedArchive, e34.ExtractedArchive]:
    bb_path = Path(ctx.spec["backbones"][seed])
    bb_sha = file_sha256(bb_path)
    preset = _spec_presets(ctx.spec)[seed]
    matched_ph, ph_sha = _matching_paired_head_paths(ctx.spec, bb_sha=bb_sha)
    loaded: list[tuple[Any, tuple[Any, ...]]] = []
    did_compile = (
        compile_blocks
        and ctx.dev.type == "cuda"
        and sys.platform.startswith("linux")
        and os.environ.get("JWST_NO_COMPILE") != "1"
    )

    def _lazy_models() -> tuple[Any, tuple[Any, ...]]:
        if not loaded:
            bb, _ = e34._load_backbone_and_readout(
                preset,
                bb_path,
                e2_ckpt=None,
                dev=ctx.dev,
                compile_blocks=did_compile,
            )
            heads = tuple(
                load_paired_head(p, expected_backbone_sha256=bb_sha).to(ctx.dev)
                for p in matched_ph
            )
            loaded.append((bb, heads))
        return loaded[0]

    common: dict[str, Any] = {
        "work_dir": ctx.work,
        "tta_views": int(ctx.spec.get("tta_views", e34.NUM_D4_VIEWS)),
        "e3c_v7": _is_v7_spec(ctx.spec),
        "phys_cache_dir": (
            Path(ctx.spec["phys_cache_dir"]) if ctx.spec.get("phys_cache_dir") else None
        ),
        "backbone_sha256": bb_sha,
        "paired_head_sha256": ph_sha,
        "embed_dim": BACKBONE_PRESETS[preset].embed_dim,
        "num_band_tokens": BACKBONE_PRESETS[preset].num_band_tokens,
        "model_loader": _lazy_models,
        "load_fields": load_fields,
    }
    try:
        ref = e34.extract_archive_features(
            Path(ctx.spec.get("holdout_null_ref") or ctx.spec["ref"]),
            None,
            None,
            opts=e34.ExtractOptions(
                max_objects=int(ctx.spec.get("max_ref", 0)),
                cache_dir=Path(r) if (r := ctx.spec.get("ref_cache_dir")) else None,
                **common,
            ),
        )
        blind = e34.extract_archive_features(
            Path(ctx.spec["blind"]),
            None,
            None,
            opts=e34.ExtractOptions(max_objects=0, **common),
        )
    finally:
        _release_loaded_models(loaded, did_compile=did_compile)
    return ref, blind


@torch.inference_mode()
def _wddm_yield(dev: torch.device) -> None:
    """Break Windows WDDM U-Net bursts under the 2 s TDR watchdog limit."""
    if sys.platform == "win32" and dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _unet_moments(
    nets: list[HeteroscedasticResidualUNet],
    masks: tuple[torch.Tensor, torch.Tensor],
    *,
    x4: torch.Tensor,
    meta: torch.Tensor,
    raw: UnetRawBatch | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    mu = torch.zeros(
        (len(nets), x4.shape[0], *x4.shape[2:]), device=x4.device, dtype=torch.float32
    )
    lv = torch.zeros_like(mu)
    b_idx = None if raw is None else raw.batch_idx
    s_id = None if raw is None else raw.stream_id
    # Hoist cross-arm context once per chunk instead of recomputing 3 models x 4 phases.
    cached_ctx: tuple[torch.Tensor, torch.Tensor] | None = None
    if raw is not None and any(
        net.cfg.mode == "ctx_stem" and net.cfg.is_v7 for net in nets
    ):
        cached_ctx = build_cross_arm_context(
            raw.flux,
            raw.wht,
            m_opt=meta,
            batch_idx=raw.batch_idx,
            stream_id=raw.stream_id,
            max_shift_px=0.0,
        )
    same_prep = len({(n.cfg.mode, n.cfg.is_v7) for n in nets}) == 1 if nets else False
    if same_prep:
        cfg0 = nets[0].cfg
        is_cbpa = cfg0.mode == "xband_cbpa"
        for score, ctx in zip(*masks, strict=True):
            x_in, m_in = prepare_unet_inputs(
                (x4, meta),
                ctx,
                cfg0,
                raw=raw,
                ctx_opts=(cached_ctx, 0.0),
            )
            for m, net in enumerate(nets):
                with bf16_autocast(x4.device):
                    a, s = net(
                        x_in,
                        m_in,
                        batch_idx=b_idx if is_cbpa else None,
                        stream_id=s_id if is_cbpa else None,
                    )
                mu[m] = torch.where(score, a.float(), mu[m])
                lv[m] = torch.where(score, s.float(), lv[m])
                _wddm_yield(x4.device)
        return mu, lv
    for m, net in enumerate(nets):
        is_cbpa = net.cfg.mode == "xband_cbpa"
        for score, ctx in zip(*masks, strict=True):
            x_in, m_in = prepare_unet_inputs(
                (x4, meta),
                ctx,
                net.cfg,
                raw=raw,
                ctx_opts=(cached_ctx, 0.0),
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
            _wddm_yield(x4.device)
    return mu, lv


@torch.inference_mode()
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
        raw=(
            None
            if batch_stream is None
            else UnetRawBatch(flux, wht, batch_stream[0], batch_stream[1])
        ),
    )
    f0_sq = CANONICAL_F0**2
    mu_mean = mu.mean(dim=0)
    var_a = unet_aleatoric_variance(
        flux, wht, cfg=nets[0].cfg, mu_hat=mu_mean, blend_weight=1.0
    )
    v_m = lv.exp()
    epi = v_m.mean(dim=0) + mu.var(dim=0, correction=0)
    mi = (0.5 * ((var_a + epi).log() - (var_a + v_m).log().mean(dim=0))).clamp(min=0.0)
    host = CANONICAL_F0 * torch.sinh(mu_mean.clamp(-MU_CLAMP, MU_CLAMP))
    # Keep aleatoric host variance v_m intact while keeping inter-seed epistemic
    # disagreement strictly in MI so OOD anomalies do not self-suppress z_res.
    return host, (f0_sq + host.square()) * v_m.mean(dim=0), mi


def _pack_e3c_numpy_batch(
    samples: list[Sample],
    kernels: Sequence[Floats | tuple[Floats, Floats]],
    parts: list[tuple[torch.Tensor, ...]],
    *,
    e3c_v7: bool,
    band_phots: Sequence[Float32s | None] | None = None,
) -> list[E3cNumpyItem]:
    """Pack pure-NumPy core arrays so spawn E3C workers never touch Torch IPC."""
    max_b = E3C_MAX_BANDS_V7 if e3c_v7 else e34.E3C_MAX_BANDS
    bp_seq: Sequence[Float32s | None] = (
        [None] * len(samples) if band_phots is None else band_phots
    )
    items: list[E3cNumpyItem] = []
    for s, rk_pair, bp, h, v, u in zip(samples, kernels, bp_seq, *parts, strict=True):
        sel = e34._rank_core_bands(s, max_bands=max_b)
        if len(sel) == 0:
            items.append(None)
            continue
        items.append((
            s["flux"].numpy()[sel],
            s["wht"].numpy()[sel],
            s["stream_id"].numpy()[sel],
            e34._core_effective_fwhm_px(s, sel),
            2.0 * np.exp(s["m_opt"].numpy()[sel, 0].astype(np.float64)),
            rk_pair,
            e34._band_photometry(s) if bp is None else bp,
            h.numpy(),
            v.numpy(),
            max((float(val) for val in u.tolist()), default=0.0),
        ))
    return items


def _score_e3c_numpy_batch(
    items: list[E3cNumpyItem], *, e3c_v7: bool
) -> tuple[list[list[float]], list[float]]:
    dim = E3C_NUM_COLS if e3c_v7 else 4
    e3c_out: list[list[float]] = []
    mi_out: list[float] = []
    for item in items:
        if item is None:
            e3c_out.append([0.0] * dim)
            mi_out.append(0.0)
            continue
        rk_pair = item[5]
        e3c_out.append(
            e34._score_e3c_from_core_arrays(
                item[0],
                item[1],
                item[2],
                fwhm=item[3],
                lam_um=item[4],
                band_phot=item[6],
                autocorr_9x9=rk_pair[0] if isinstance(rk_pair, tuple) else rk_pair,
                host=(item[7], item[8]),
                sky_alpha=rk_pair[1] if isinstance(rk_pair, tuple) else None,
                e3c_v7=e3c_v7,
            ).tolist()
        )
        mi_out.append(item[9])
    return e3c_out, mi_out


def score_e3c_cpu_batch(
    samples: list[Sample],
    kernels: Sequence[Floats | tuple[Floats, Floats]],
    parts: list[tuple[torch.Tensor, ...]],
    *,
    e3c_v7: bool,
    band_phots: Sequence[Float32s | None] | None = None,
) -> tuple[list[list[float]], list[float]]:
    """Score one GPU U-Net output batch through Engine 3C on CPU."""
    return _score_e3c_numpy_batch(
        _pack_e3c_numpy_batch(
            samples, kernels, parts, e3c_v7=e3c_v7, band_phots=band_phots
        ),
        e3c_v7=e3c_v7,
    )


# The Colab runners import this under its private name.
_score_e3c_cpu_batch = score_e3c_cpu_batch


def _unet_chunk_gpu(  # noqa: PLR0913 Explicit U-Net chunk execution arguments.
    nets: list[HeteroscedasticResidualUNet],
    masks: tuple[torch.Tensor, torch.Tensor],
    samples: list[Sample],
    *,
    dev: torch.device,
    e3c_v7: bool,
    near_grid: torch.Tensor | None = None,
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
    base_near = (
        torch.from_numpy(radius_grid(e34.STAMP_PX) <= e34.E3C_TARGET_RADIUS_PX).to(dev)
        if near_grid is None
        else near_grid
    )
    near = base_near & (tensors[1] > 0.0)
    mi_band = (mi * near).sum((1, 2)) / near.sum((1, 2)).clamp(min=1)
    return [torch.split(t.cpu(), sizes) for t in (host, var, mi_band)]


def _cast_selective_bf16(net: HeteroscedasticResidualUNet) -> None:
    """Cast non-head Conv2d/ConvTranspose2d/Linear weights to BF16 keeping head FP32."""
    for name, mod in net.named_modules():
        if name == "head" or name.startswith("head."):
            mod.to(dtype=torch.float32)
        elif isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            mod.to(dtype=torch.bfloat16)


def _load_unets(
    paths: list[str],
    dev: torch.device,
    *,
    preset: str = "het_35m",
    compile_unet: bool = False,
) -> list[HeteroscedasticResidualUNet]:
    nets: list[HeteroscedasticResidualUNet] = []
    cfg = RESIDUAL_PRESETS[preset]
    use_bf16 = (
        dev.type == "cuda"
        and cfg.is_v7
        and bool(torch.cuda.is_bf16_supported(including_emulation=False))
    )
    do_compile = (
        compile_unet
        and dev.type == "cuda"
        and sys.platform.startswith("linux")
        and os.environ.get("JWST_NO_COMPILE") != "1"
    )
    for path in paths:
        net = HeteroscedasticResidualUNet(cfg)
        net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
        if use_bf16:
            _cast_selective_bf16(net)
        net = net.to(dev)
        if dev.type == "cuda":
            net = net.to(memory_format=torch.channels_last)
        net.eval().requires_grad_(requires_grad=False)
        if do_compile:
            net.compile(mode="default", dynamic=True)
        nets.append(net)
    return nets


def _field_kernel(
    rk: Mapping[str, Floats | tuple[Floats, Floats]], sid: str
) -> Floats | tuple[Floats, Floats]:
    field = e34._field_from_sample_id(sid)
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


class _UnetRuntime(NamedTuple):
    nets: list[HeteroscedasticResidualUNet]
    masks: tuple[torch.Tensor, torch.Tensor]
    near_grid: torch.Tensor
    e3c_v7: bool
    compiled: bool


def _submit_e3c_bounded(
    pool: Executor,
    sem: threading.BoundedSemaphore,
    payload: list[E3cNumpyItem],
    *,
    e3c_v7: bool,
) -> Future[tuple[list[list[float]], list[float]]]:
    sem.acquire()
    try:
        fut = pool.submit(_score_e3c_numpy_batch, payload, e3c_v7=e3c_v7)
    except BaseException:
        sem.release()
        raise
    fut.add_done_callback(lambda _f: sem.release())
    return fut


def _score_unet_chunks(  # noqa: PLR0913 Explicit U-Net chunk scoring state.
    samples: list[Sample],
    kern: list[Floats | tuple[Floats, Floats]],
    *,
    rt: _UnetRuntime,
    pool: Executor,
    sem: threading.BoundedSemaphore,
    band_phots: list[Float32s | None] | None = None,
) -> tuple[Float32s, Float32s]:
    dim = E3C_NUM_COLS if rt.e3c_v7 else 4
    pending: list[Future[tuple[list[list[float]], list[float]]] | tuple[int, int]] = []
    max_b = MAX_INFER_BANDS // 2 if sys.platform == "win32" else MAX_INFER_BANDS
    try:
        for cut in _band_budget_chunks(samples, max_bands=max_b, e3c_v7=rt.e3c_v7):
            sub_s = samples[cut]
            sub_bp = None if band_phots is None else band_phots[cut]
            parts = _unet_chunk_gpu(
                rt.nets,
                rt.masks,
                sub_s,
                dev=rt.masks[0].device,
                e3c_v7=rt.e3c_v7,
                near_grid=rt.near_grid,
            )
            if parts is None:
                pending.append((len(sub_s), dim))
            else:
                payload = _pack_e3c_numpy_batch(
                    sub_s, kern[cut], parts, e3c_v7=rt.e3c_v7, band_phots=sub_bp
                )
                pending.append(
                    _submit_e3c_bounded(pool, sem, payload, e3c_v7=rt.e3c_v7)
                )
        return _collect_unet_futures(pending, dim=dim)
    except BaseException:
        for item in pending:
            if isinstance(item, Future):
                item.cancel()
        raise


def _run_unet_shard(  # noqa: PLR0913 Explicit shard runtime inputs.
    tar: Path,
    dst: Path,
    *,
    rt: _UnetRuntime,
    rk: Mapping[str, Floats | tuple[Floats, Floats]],
    pool: Executor,
    sem: threading.BoundedSemaphore,
    phys_shard: Path | None = None,
) -> None:
    records = e34._read_tar_records(tar)
    ids = [r[0] for r in records]
    band_phots: list[Float32s | None] | None = None
    if phys_shard is not None:
        part = e34._try_load_archive(phys_shard, fields=frozenset({"band_phot"}))
        if part is not None and part.band_phot is not None and part.sample_ids == ids:
            band_phots = [part.band_phot[i] for i in range(len(ids))]
    e3c_arr, mi_arr = _score_unet_chunks(
        [r[3] for r in records],
        [_field_kernel(rk, sid) for sid in ids],
        rt=rt,
        pool=pool,
        sem=sem,
        band_phots=band_phots,
    )
    _save_unet_shard(dst, ids, e3c_arr, mi_arr=mi_arr, e3c_v7=rt.e3c_v7)


def _prepare_unet_jobs(
    ctx: _RunCtx, *, e3c_v7: bool
) -> tuple[
    list[tuple[Path, str, Path | None]],
    Mapping[str, Floats | tuple[Floats, Floats]],
]:
    blind_path = Path(ctx.spec["blind"])
    urls: list[str] = list(json.loads(blind_path.read_bytes())["train"])
    digests = e34.read_shard_digests(blind_path)
    rk = e34._measure_manifest_autocorr(
        urls,
        ctx.work / "fifo_ac",
        cache_path=ctx.work / "autocorr.npz",
        shard_digests=digests,
    )
    phys_dir_raw = ctx.spec.get("phys_cache_dir")
    phys_paths: list[Path | None] = (
        list(
            e34.phys_shard_cache_paths(
                urls,
                Path(phys_dir_raw),
                compute_e3c=False,
                e3c_v7=e3c_v7,
                ac_digest="none",
                shard_digests=digests,
            )
        )
        if phys_dir_raw
        else [None] * len(urls)
    )
    ctx.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (dst, u, pp)
        for i, (u, pp) in enumerate(zip(urls, phys_paths, strict=True))
        if not e34._is_valid_npz(dst := ctx.out / f"{i:05d}.npz")
    ]
    return jobs, rk


def _load_unet_runtime(
    ctx: _RunCtx, *, e3c_v7: bool, compile_unet: bool = False
) -> _UnetRuntime:
    compiled = (
        compile_unet
        and ctx.dev.type == "cuda"
        and sys.platform.startswith("linux")
        and os.environ.get("JWST_NO_COMPILE") != "1"
    )
    nets = _load_unets(
        list(ctx.spec["unets"]),
        ctx.dev,
        preset=str(ctx.spec.get("unet_preset", "het_35m")),
        compile_unet=compiled,
    )
    raw = make_guarded_checkerboard_masks(
        offset_y=int(ctx.spec.get("grid_offset_px", 0)),
        offset_x=int(ctx.spec.get("grid_offset_px", 0)),
    )
    masks = (torch.from_numpy(raw[0]).to(ctx.dev), torch.from_numpy(raw[1]).to(ctx.dev))
    near_grid = torch.from_numpy(
        radius_grid(e34.STAMP_PX) <= e34.E3C_TARGET_RADIUS_PX
    ).to(ctx.dev)
    return _UnetRuntime(nets, masks, near_grid, e3c_v7, compiled)


def _e3c_pool_config(
    spec: dict[str, Any], *, n_objects: int | None
) -> tuple[int, bool]:
    n_req = int(spec.get("e3c_workers", DEFAULT_E3C_WORKERS))
    n_cpu = os.cpu_count() or 1
    use_proc = n_req >= 2 and (  # noqa: PLR2004 Process pool amortizes at >=2 workers.
        n_objects >= PROC_E3C_MIN_OBJECTS if n_objects is not None else False
    )
    if use_proc:
        cap = (
            8
            if sys.platform.startswith("linux")
            and e34._system_ram_gib() >= PROC_E3C_HIGH_RAM_GIB
            else 4
        )
        return max(1, min(n_req, n_cpu, cap)), True
    return max(1, min(n_req, n_cpu)), False


def _unet_pass(ctx: _RunCtx, *, n_objects: int | None = None) -> None:
    e3c_v7 = _is_v7_spec(ctx.spec)
    jobs, rk = _prepare_unet_jobs(ctx, e3c_v7=e3c_v7)
    if not jobs:
        return
    compile_unet = n_objects is None or n_objects >= COMPILE_UNET_MIN_OBJECTS
    rt = _load_unet_runtime(ctx, e3c_v7=e3c_v7, compile_unet=compile_unet)
    n_w, use_proc = _e3c_pool_config(ctx.spec, n_objects=n_objects)
    sem = threading.BoundedSemaphore(n_w * 2)
    fifo_dir = ctx.work / "fifo_unet"
    stream = stream_shards_fifo(
        [(f"{dst.stem}.tar", u) for dst, u, _ in jobs],
        fifo_dir=fifo_dir,
        max_slots=2,
    )
    t0 = time.monotonic()
    pool: Executor = (
        ProcessPoolExecutor(
            max_workers=n_w,
            mp_context=mp.get_context("spawn"),
            initializer=e34._phys_worker_init,
        )
        if use_proc
        else ThreadPoolExecutor(max_workers=n_w)
    )
    try:
        with pool, closing(stream):
            for idx, ((dst, _, pp), tar) in enumerate(
                zip(jobs, stream, strict=True), start=1
            ):
                _run_unet_shard(
                    tar,
                    dst,
                    rt=rt,
                    rk=rk,
                    pool=pool,
                    sem=sem,
                    phys_shard=pp,
                )
                if idx == len(jobs) or idx % 10 == 0:
                    el = time.monotonic() - t0
                    sys.stdout.write(
                        f"[pass3_unet] shard {idx}/{len(jobs)} "
                        f"elapsed={el:.0f}s eta={(el / idx) * (len(jobs) - idx):.0f}s\n"
                    )
                    sys.stdout.flush()
    finally:
        shutil.rmtree(fifo_dir, ignore_errors=True)
        clear_e3c_caches()
        if rt.compiled:
            torch._dynamo.reset()
        del rt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _nanmean_axis(arr: Floats, axis: int, *, keepdims: bool = False) -> Floats:
    if np.isfinite(arr).all():
        res = (
            np.mean(arr, axis=axis, keepdims=True)
            if keepdims
            else np.mean(arr, axis=axis)
        )
        return np.asarray(res, dtype=np.float64)
    ok = np.isfinite(arr)
    clean = np.where(ok, arr, 0.0)
    if keepdims:
        cnt = np.sum(ok, axis=axis, keepdims=True)
        tot = np.sum(clean, axis=axis, keepdims=True)
    else:
        cnt = np.sum(ok, axis=axis)
        tot = np.sum(clean, axis=axis)
    return np.asarray(
        np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan), dtype=np.float64
    )


def _seed_disagreement(z: Floats) -> Floats:
    if z.shape[0] <= 1:
        return np.zeros(z.shape[2], dtype=np.float64)
    sub = z[:, SEED_AXES]
    if np.isfinite(sub).all():
        d2 = sub.var(axis=0)
        return np.asarray(
            (d2 / np.maximum(d2.mean(axis=1, keepdims=True), 1e-12)).mean(axis=0),
            dtype=np.float64,
        )
    ok = np.isfinite(sub)
    cnt = ok.sum(axis=0)
    mu = _nanmean_axis(sub, 0, keepdims=True)
    sq = np.where(ok, (sub - np.where(ok, mu, 0.0)) ** 2, 0.0)
    d2 = np.where(cnt >= 2, sq.sum(axis=0) / np.maximum(cnt, 1), np.nan)  # noqa: PLR2004 >=2 seeds.
    return _nanmean_axis(d2 / np.maximum(_nanmean_axis(d2, 1, keepdims=True), 1e-12), 0)


def _rank_gauss_by_group(c_arr: Floats, groups: Ints) -> Floats:
    z = np.zeros_like(c_arr)
    for grp in np.unique(groups):
        rows = np.flatnonzero(groups == grp)
        sub = c_arr[..., rows]
        if np.isfinite(sub).all():
            z[..., rows] = -ndtri(rankdata(-sub, axis=-1) / (len(rows) + 1.0))
        else:
            clean_sub = np.where(np.isfinite(sub), sub, np.nan)
            n_ok = np.sum(~np.isnan(clean_sub), axis=-1, keepdims=True)
            ranks = rankdata(-clean_sub, axis=-1, nan_policy="omit")
            z[..., rows] = np.where(
                np.isnan(ranks), np.nan, -ndtri(ranks / (n_ok + 1.0))
            )
    return z


def ensemble(  # noqa: PLR0913 Explicit ensemble arrays and v7 gating flags.
    comps: AnyFloats,
    rho: AnyFloats,
    u_unet: AnyFloats,
    *,
    fids: Ints,
    strata: Ints,
    v7: bool = False,
    quarantine: npt.NDArray[np.bool_] | None = None,
) -> tuple[Floats, Floats, Floats]:
    """Fuse (M, K, N) components into the consensus score, seed OOD, and z."""
    rho_raw = np.asarray(rho, dtype=np.float64)
    z = _rank_gauss_by_group(
        np.asarray(comps, dtype=np.float64), e34._stratified_groups(fids, strata)
    )
    fused = e34._fuse_components_by_field(
        _nanmean_axis(z, 0)[
            list(e34.FUSED_COMPONENTS_V7 if v7 else e34.FUSED_COMPONENTS)
        ],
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
        ood_out = artifact_gated_disagreement(
            ood, rho_raw.max(axis=0), rho_cap=e34.SPIKE_FLAG_MIN
        )
    return combined, ood_out, z


def _read_one_unet_shard(p: Path) -> tuple[list[str], Float32s, Float32s]:
    with np.load(p, allow_pickle=False) as z:
        ids_p = [str(v) for v in z["ids"].tolist()]
        if "e3c_scores" in z.files and "u_unet_mi" in z.files:
            if "e3c_cols" in z.files:
                got_cols = tuple(str(v) for v in z["e3c_cols"].tolist())
                if got_cols != E3C_COLS:
                    msg = f"{p} e3c_cols {got_cols} != {E3C_COLS}."
                    raise ValueError(msg)
            e3c_p = np.asarray(z["e3c_scores"], dtype=np.float32)
            mi_p = np.asarray(z["u_unet_mi"], dtype=np.float32)
        else:
            rows = np.asarray(z["rows"], dtype=np.float32)
            e3c_p = rows[:, :4]
            mi_p = rows[:, 4]
    if (
        e3c_p.ndim != 2  # noqa: PLR2004 (N, K) E3C score matrix.
        or len(ids_p) != len(e3c_p)
        or len(ids_p) != len(mi_p)
    ):
        msg = f"{p} has inconsistent U-Net shard lengths."
        raise ValueError(msg)
    return ids_p, e3c_p, mi_p


def _load_unet_named_shards(out: Path, n: int) -> tuple[list[str], Float32s, Float32s]:
    """Load named v7 (`e3c_scores`, `u_unet_mi`) or legacy (`rows`) U-Net shards."""
    paths = sorted(out.glob("?????.npz"))
    if not paths:
        msg = f"No U-Net shard caches found in {out}. Run {STEP_RESIDUALS} first."
        raise ValueError(msg)
    id_parts: list[list[str]] = []
    e3c_parts: list[Float32s] = []
    mi_parts: list[Float32s] = []
    expected_cols: int | None = None
    for p in paths:
        ids_p, e3c_p, mi_p = _read_one_unet_shard(p)
        if expected_cols is None:
            expected_cols = int(e3c_p.shape[1])
        elif int(e3c_p.shape[1]) != expected_cols:
            msg = f"{p} e3c width {e3c_p.shape[1]} != {expected_cols}."
            raise ValueError(msg)
        id_parts.append(ids_p)
        e3c_parts.append(e3c_p)
        mi_parts.append(mi_p)
    ids = [sid for part in id_parts for sid in part]
    if len(ids) != n:
        msg = f"The manifest holds {len(ids)} objects, not {n}."
        raise ValueError(msg)
    return ids, np.concatenate(e3c_parts, axis=0), np.concatenate(mi_parts, axis=0)


def _extract_seed_scores(
    z: Mapping[str, np.ndarray[Any, Any]],
) -> dict[str, np.ndarray[Any, Any]]:
    return {k: np.array(z[k]) for k in _SEED_SCORE_KEYS if k in z}


def _load_seed_score_dict(npz_path: Path) -> dict[str, np.ndarray[Any, Any]]:
    with np.load(npz_path, allow_pickle=False) as z:
        return _extract_seed_scores(z)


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
            return _extract_seed_scores(z) if ok else None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
        return None


def _opt_file_sha(spec: dict[str, Any], key: str) -> str:
    raw = spec.get(key)
    return file_sha256(Path(raw)) if raw else ""


def _common_provenance(spec: dict[str, Any]) -> dict[str, Any]:
    hst_b = spec.get("hst_sidecar_blind") or spec.get("hst_sidecar")
    return {
        "git_sha": git_sha(),
        "engine4_v7": _is_v7_spec(spec),
        "e3c_v7": _is_v7_spec(spec),
        "unet_preset": str(spec.get("unet_preset", "het_35m")),
        "grid_offset_px": int(spec.get("grid_offset_px", 0)),
        "tta_views": int(spec.get("tta_views", e34.NUM_D4_VIEWS)),
        "unet_sha256s": [file_sha256(Path(p)) for p in spec["unets"]],
        "ref_manifest_sha256": file_sha256(Path(spec["ref"])),
        "blind_manifest_sha256": file_sha256(Path(spec["blind"])),
        "holdout_null_ref_sha256": _opt_file_sha(spec, "holdout_null_ref"),
        "phys_null_ref_sha256": _opt_file_sha(spec, "phys_null_ref"),
        "max_phys_ref": int(spec.get("max_phys_ref") or 0),
        "hst_sidecar_ref_sha256": _opt_file_sha(spec, "hst_sidecar_ref"),
        "hst_sidecar_blind_sha256": file_sha256(Path(hst_b)) if hst_b else "",
        "veto_model_sha256": _opt_file_sha(spec, "veto_model"),
        "band_match_ref": bool(spec.get("band_match_ref", False)),
        "mahal_unit_norm": bool(spec.get("mahal_unit_norm", False)),
        "veto_pi_tail": spec.get("veto_pi_tail"),
        "strict_blind": bool(spec.get("strict_blind", False)),
        "max_ref": int(spec.get("max_ref") or 0),
    }


def _build_seed_prov(
    spec: dict[str, Any],
    seed: int,
    *,
    dropped: int,
    phys_dropped: int = 0,
    phys_digest: str = "",
) -> dict[str, Any]:
    bb_sha = file_sha256(Path(spec["backbones"][seed]))
    matched_ph, _ = _matching_paired_head_paths(spec, bb_sha=bb_sha)
    return {
        **_common_provenance(spec),
        "preset": _spec_presets(spec)[seed],
        "backbone_sha256": bb_sha,
        "paired_head_sha256s": sorted(file_sha256(p) for p in matched_ph),
        "phys_ref_overlap_dropped": phys_dropped,
        "phys_ref_loaded_digest": phys_digest,
        "ref_overlap_dropped": dropped,
    }


def _phys_ref_shard_paths(ctx: _RunCtx) -> tuple[list[Path], int, Path] | None:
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
    digests = e34.read_shard_digests(phys_man)
    paths = e34.phys_shard_cache_paths(
        urls,
        Path(cache_raw),
        compute_e3c=False,
        e3c_v7=_is_v7_spec(ctx.spec),
        ac_digest="none",
        shard_digests=digests,
    )
    return paths, max_phys, phys_man


def _load_phys_null_ref_raw(
    ctx: _RunCtx,
) -> tuple[e34.ExtractedArchive, str] | None:
    spec_paths = _phys_ref_shard_paths(ctx)
    if spec_paths is None:
        return None
    paths, max_phys, phys_man = spec_paths
    used_paths: list[Path] = []
    loaded_names: list[str] = []
    n_rows = 0
    for p in paths:
        if not p.is_file():
            msg = (
                f"Missing cached Pass-0 physics shard {p} for phys_null_ref="
                f"{phys_man} (loaded {n_rows} rows; max_phys_ref={max_phys})."
            )
            raise FileNotFoundError(msg)
        with np.load(p, allow_pickle=False) as z:
            n_p = len(z["sample_ids"])
        used_paths.append(p)
        loaded_names.append(f"{p.name}:{n_p}")
        n_rows += n_p
        if 0 < max_phys <= n_rows:
            break
    if not used_paths:
        msg = f"Found 0 cached Pass-0 physics shards for phys_null_ref={phys_man}."
        raise FileNotFoundError(msg)
    digest = hashlib.sha256("|".join(loaded_names).encode()).hexdigest()[:16]
    return e34._load_cached_archive_streamed(
        used_paths, embed_dim=0, limit=max_phys
    ), digest


def _load_checked_veto(spec: dict[str, Any]) -> PhysicalArtifactVeto | None:
    veto_p = spec.get("veto_model")
    if not veto_p:
        return None
    veto = PhysicalArtifactVeto.load(Path(veto_p))
    min_lso = 60.0
    if veto.lso_radius_arcsec is not None and veto.lso_radius_arcsec < min_lso:
        msg = (
            f"veto_model lso_radius_arcsec={veto.lso_radius_arcsec:.1f} "
            f"is below the {min_lso:.0f}-arcsec leave-survey-out floor."
        )
        raise ValueError(msg)
    if spec.get("require_lso_veto") and veto.lso_radius_arcsec is None:
        msg = (
            "veto_model is missing lso_radius_arcsec while require_lso_veto=True; "
            "refit with PhysicalArtifactVeto.fit_leave_survey_out()."
        )
        raise ValueError(msg)
    fit_sha = veto.blind_manifest_sha256
    if fit_sha is None:
        # Every pass reloads the veto, so raising here would stop a run that was
        # fitted before the hash was saved.
        sys.stderr.write(
            "[tierb.laptop_worker] WARNING: veto_model has no "
            "blind_manifest_sha256, so its survey cannot be checked.\n"
        )
    elif fit_sha != file_sha256(Path(spec["blind"])):
        msg = (
            f"veto_model was fitted for blind manifest {fit_sha[:12]}, which is "
            f"not the manifest being scored: {spec['blind']}"
        )
        raise ValueError(msg)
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
    ref: e34.ExtractedArchive,
    blind: e34.ExtractedArchive,
    *,
    promoted_cols: tuple[bool, ...] | None = None,
) -> Float32s | None:
    if blind.paired_logit is None or ref.paired_logit is None:
        return None
    r_raw = np.asarray(ref.paired_logit, dtype=np.float64)
    b_raw = np.asarray(blind.paired_logit, dtype=np.float64)
    if (
        r_raw.ndim not in (1, 2)
        or r_raw.ndim != b_raw.ndim
        or r_raw.shape[1:] != b_raw.shape[1:]
    ):
        msg = f"paired_logit shape mismatch: ref={r_raw.shape}, blind={b_raw.shape}."
        raise ValueError(msg)
    r2 = r_raw[:, None] if r_raw.ndim == 1 else r_raw
    b2 = b_raw[:, None] if b_raw.ndim == 1 else b_raw
    out = np.full_like(b2, np.nan)
    mn = e34.MIN_UNIT_NORM
    for col in range(r2.shape[1]):
        if (
            promoted_cols is not None
            and col < len(promoted_cols)
            and not promoted_cols[col]
        ):
            continue
        fin = r2[:, col][np.isfinite(r2[:, col])]
        if len(fin) < 8:  # noqa: PLR2004 Need >= 8 val rows per column.
            continue
        med = float(np.median(fin))
        mad = 1.4826 * float(np.median(np.abs(fin - med)))
        std = float(np.std(fin))
        if mad <= mn and std <= mn:
            continue
        out[:, col] = (b2[:, col] - med) / (mad if mad > mn else std)
    if not np.any(np.isfinite(out)):
        return None
    return (out[:, 0] if r_raw.ndim == 1 else out).astype(np.float32)


def _can_resume_seed_candidate(dst: Path, spec: dict[str, Any], seed: int) -> bool:
    scores_p = dst / "blind_scores.npz"
    rep_p = dst / "blind_discovery_report.json"
    if not (scores_p.is_file() and rep_p.is_file()):
        return False
    bb_sha = file_sha256(Path(spec["backbones"][seed]))
    matched_ph, _ = _matching_paired_head_paths(spec, bb_sha=bb_sha)
    static_prov = {
        **_common_provenance(spec),
        "preset": _spec_presets(spec)[seed],
        "backbone_sha256": bb_sha,
        "paired_head_sha256s": sorted(file_sha256(p) for p in matched_ph),
    }
    try:
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        return all(rep.get(k) == want for k, want in static_prov.items())
    except (OSError, ValueError, KeyError):
        return False


def _filter_phys_ref(
    ctx: _RunCtx,
    phys_ref_raw: tuple[e34.ExtractedArchive, str],
    blind: e34.ExtractedArchive,
) -> PhysRefState:
    phys_base, digest = phys_ref_raw
    phys_ref, phys_dropped = e34._filter_ref_overlap(
        phys_base, blind, strict_blind=bool(ctx.spec.get("strict_blind", False))
    )
    if len(phys_ref.sample_ids) < e34.MIN_SURVIVING_REF_ROWS:
        msg = (
            f"Only {len(phys_ref.sample_ids)} phys_null_ref rows survive "
            f"(need >= {e34.MIN_SURVIVING_REF_ROWS})."
        )
        raise RuntimeError(msg)
    return phys_ref, phys_dropped, digest


def _run_seed_engine4(  # noqa: PLR0913 Explicit seed Engine 4 execution inputs.
    ctx: _RunCtx,
    seed: int,
    *,
    ref: e34.ExtractedArchive,
    blind: e34.ExtractedArchive,
    phys_ref: e34.ExtractedArchive | None,
    dst: Path,
    seed_prov: dict[str, Any],
    phys_cache: dict[str, e34.V7PhysBundle] | None,
) -> dict[str, np.ndarray[Any, Any]]:
    if not _is_v7_spec(ctx.spec):
        e34.run_engine4_and_blind(
            ref,
            blind,
            nirspec_gallery_path=None,
            work_dir=dst,
            seed=42 + seed,
            provenance=seed_prov,
        )
        return _load_seed_score_dict(dst / "blind_scores.npz")
    hst_b = ctx.spec.get("hst_sidecar_blind") or ctx.spec.get("hst_sidecar")
    opts = e34.Engine4V7Options(
        work_dir=dst,
        seed=42 + seed,
        mahal_unit_norm=bool(ctx.spec.get("mahal_unit_norm", False)),
        hst_sidecar_ref=(
            Path(ctx.spec["hst_sidecar_ref"])
            if ctx.spec.get("hst_sidecar_ref")
            else None
        ),
        hst_sidecar_blind=Path(hst_b) if hst_b else None,
        veto_model=_load_checked_veto(ctx.spec),
        band_match_ref=bool(ctx.spec.get("band_match_ref", False)),
        phys_ref_arch=phys_ref,
        provenance=seed_prov,
        phys_bundle=None if phys_cache is None else phys_cache.get("bundle"),
    )
    if phys_cache is not None and "bundle" not in phys_cache:
        bundle = e34.prepare_v7_phys_bundle(ref, blind, opts=opts)
        phys_cache["bundle"] = bundle
        opts = replace(opts, phys_bundle=bundle)
    e34.run_engine4_v7(ref, blind, opts=opts)
    return _load_seed_score_dict(dst / "blind_scores.npz")


def _load_seed_archives_and_phys(  # noqa: PLR0913 Explicit seed archive/phys inputs.
    ctx: _RunCtx,
    seed: int,
    *,
    dst: Path,
    ids: list[str],
    phys_ref_state: PhysRefState | None,
    phys_raw_box: list[tuple[e34.ExtractedArchive, str]] | None,
) -> tuple[e34.ExtractedArchive, e34.ExtractedArchive, bool, PhysRefState | None]:
    slim_load = _can_resume_seed_candidate(dst, ctx.spec, seed)
    ref, blind = (
        _archives(ctx, seed, load_fields=_RESUME_SEED_FIELDS)
        if slim_load
        else _archives(ctx, seed)
    )
    if blind.sample_ids != ids:
        msg = "U-Net and backbone rows differ."
        raise ValueError(msg)
    if phys_ref_state is None and phys_raw_box:
        raw_phys = phys_raw_box.pop()
        phys_ref_state = _filter_phys_ref(ctx, raw_phys, blind)
        del raw_phys
        gc.collect()
    return ref, blind, slim_load, phys_ref_state


def _score_one_seed(  # noqa: PLR0913 Explicit per-seed scoring state and caches.
    ctx: _RunCtx,
    seed: int,
    *,
    unet_e3c: npt.NDArray[np.float32],
    ids: list[str],
    phys_ref_state: PhysRefState | None = None,
    phys_raw_box: list[tuple[e34.ExtractedArchive, str]] | None = None,
    phys_cache: dict[str, e34.V7PhysBundle] | None = None,
) -> tuple[ScoredSeed, PhysRefState | None]:
    dst = ctx.work / f"score_s{seed}"
    ref, blind, slim_load, phys_ref_state = _load_seed_archives_and_phys(
        ctx,
        seed,
        dst=dst,
        ids=ids,
        phys_ref_state=phys_ref_state,
        phys_raw_box=phys_raw_box,
    )
    phys_ref, phys_dropped, phys_digest = (
        phys_ref_state if phys_ref_state is not None else (None, 0, "")
    )
    ref_f, dropped = e34._filter_ref_overlap(
        ref, blind, strict_blind=bool(ctx.spec.get("strict_blind", False))
    )
    seed_prov = _build_seed_prov(
        ctx.spec,
        seed,
        dropped=dropped,
        phys_dropped=phys_dropped,
        phys_digest=phys_digest,
    )
    saved = _try_resume_seed_scores(dst, want_prov=seed_prov, ids=ids)
    if saved is None:
        if slim_load:
            del ref, ref_f, blind
            gc.collect()
            ref, blind = _archives(ctx, seed)
            ref_f, dropped = e34._filter_ref_overlap(
                ref, blind, strict_blind=bool(ctx.spec.get("strict_blind", False))
            )
            seed_prov = _build_seed_prov(
                ctx.spec,
                seed,
                dropped=dropped,
                phys_dropped=phys_dropped,
                phys_digest=phys_digest,
            )
        saved = _run_seed_engine4(
            ctx,
            seed,
            ref=ref_f,
            blind=replace(blind, e3c_scores=unet_e3c),
            phys_ref=phys_ref,
            dst=dst,
            seed_prov=seed_prov,
            phys_cache=phys_cache,
        )
    bb_sha = file_sha256(Path(ctx.spec["backbones"][seed]))
    ph_z = _standardize_paired_logit(
        ref_f, blind, promoted_cols=_matching_promoted_cols(ctx.spec, bb_sha=bb_sha)
    )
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
    del ref, ref_f, blind
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (slim_blind, saved, dropped, phys_dropped), phys_ref_state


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
    z_mean = _nanmean_axis(z_arr, 0)
    # Q6 weights physics channels at 1.0 and Engine 1 channels at 1/12.
    phys_keys = ("u_unet", "lobo_ood", "opt_tension", "phot_ood")
    missing = np.full(n, np.nan, dtype=np.float64)
    q6_axes = [
        *(_clean_evt(payload.get(k, missing), clean) for k in phys_keys),
        np.where(clean, z_mean[0], np.nan),
        np.where(clean, z_mean[1], np.nan),
        np.where(clean, _seed_disagreement(z_arr), np.nan),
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
    line_cols = {i for i, k in enumerate(SED_CLASS_KEYS) if k in ("oiii", "pop3_heii")}
    for col in cols:
        raw = sed_arr[:, col]
        ok_c = clean & (raw != 0.0) if col in line_cols else clean
        col_clean = np.where(ok_c, raw, np.nan)
        qual = np.isfinite(col_clean) & (col_clean >= SED_Q_MIN_LNB)
        if not np.any(qual) or int(np.sum(np.isfinite(col_clean))) < SED_Q_MIN_ROWS:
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


def _q5_compact_ok(payload: dict[str, Any], q5_raw: Floats) -> npt.NDArray[np.bool_]:
    cr = payload.get("compact_ratio")
    if cr is None:
        return np.isfinite(q5_raw)
    cr_arr = np.asarray(cr, dtype=np.float64)
    keep = np.isfinite(
        e34._mask_extended_compact(
            np.ones(len(q5_raw), dtype=np.float64),
            achrom_morph=None,
            compact_ratio=cr_arr,
            field_names=payload.get("field"),
        )
    )
    return np.asarray(keep & ((cr_arr > 0.0) | np.isfinite(q5_raw)), dtype=np.bool_)


def _merge_paired_z_channels(
    raw_qs: tuple[Floats, Floats, Floats, Floats],
    paired_z: AnyFloats,
    clean: npt.NDArray[np.bool_],
    *,
    compact_ok: npt.NDArray[np.bool_] | None = None,
) -> tuple[Floats, Floats, Floats, Floats]:
    q1, q2, q3, q5 = raw_qs
    pz = np.asarray(paired_z, dtype=np.float64)
    if pz.ndim == 2 and pz.shape[1] == 4:  # noqa: PLR2004 4-family routed head.
        q5_gate = np.isfinite(q5) if compact_ok is None else compact_ok
        q5_out = np.where(q5_gate, np.maximum(q5, _clean_evt(pz[:, 3], clean)), -np.inf)
        return (
            np.maximum(q1, _clean_evt(pz[:, 0], clean)),
            np.maximum(q2, _clean_evt(pz[:, 1], clean)),
            np.maximum(q3, _clean_evt(pz[:, 2], clean)),
            q5_out,
        )
    if pz.ndim == 1:
        return np.maximum(q1, _clean_evt(pz, clean)), q2, q3, q5
    msg = f"Unsupported paired_z shape {pz.shape}; expected (N,) or (N, 4)."
    raise ValueError(msg)


def _build_v7_channel_scores(
    payload: dict[str, Any],
    *,
    fids: Ints,
    strata: Ints,
    quar: npt.NDArray[np.bool_],
) -> dict[str, Floats]:
    n = len(payload["sample_id"])
    clean = ~quar
    z_mean = _nanmean_axis(np.asarray(payload["z"], dtype=np.float64), 0)
    e3c = np.asarray(payload["e3c_scores"], dtype=np.float64)
    if e3c.shape[1] >= E3C_NUM_COLS:
        q1_raw: Floats = np.asarray(
            np.maximum(_clean_evt(e3c[:, 2], clean), _clean_evt(e3c[:, 3], clean)),
            dtype=np.float64,
        )
        q2_raw: Floats = np.asarray(
            np.max(
                [
                    _clean_evt(e3c[:, 0], clean),
                    _clean_evt(e3c[:, 1], clean),
                    _clean_evt(e3c[:, 4], clean),
                ],
                axis=0,
            ),
            dtype=np.float64,
        )
    else:
        q1_raw = np.asarray(z_mean[3], dtype=np.float64)
        q2_raw = np.asarray(z_mean[3], dtype=np.float64)
    q3_raw, q5_raw = _build_sed_q_scores(payload, n, clean=clean)
    # PairedInjectionHead enters strictly known-phenomenon lanes, never Q6.
    if "paired_z" in payload:
        q1_raw, q2_raw, q3_raw, q5_raw = _merge_paired_z_channels(
            (q1_raw, q2_raw, q3_raw, q5_raw),
            payload["paired_z"],
            clean,
            compact_ok=_q5_compact_ok(payload, q5_raw),
        )
    miri_raw = np.asarray(
        payload.get("miri_tension", np.full(n, np.nan)), dtype=np.float64
    )
    miri_surp = _clean_evt(miri_raw, clean)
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
            np.savez(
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
            sky=(blinds[0].ra_deg, blinds[0].dec_deg),
        )
    else:
        z_lead = _nanmean_axis(np.asarray(payload["z"], dtype=np.float64), 0)[LEAD_AXES]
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
    return json.dumps(
        {
            **_common_provenance(ctx.spec),
            "cache_version": e34.CACHE_VERSION,
            "preset": str(ctx.spec.get("preset", "vit_l_plus_36")),
            "presets": _spec_presets(ctx.spec),
            "phys_ref_overlap_dropped": phys_dropped,
            "ref_blind_sky_status": (
                "disjoint" if total_dropped == 0 else "overlap_dropped"
            ),
            "backbone_sha256s": [file_sha256(Path(p)) for p in ctx.spec["backbones"]],
            "backbone_train_manifest_sha256s": [
                _backbone_train_manifest_sha256(Path(p)) for p in ctx.spec["backbones"]
            ],
            "paired_head_sha256s": [
                file_sha256(Path(p)) for p in _spec_paired_head_paths(ctx.spec)
            ],
            "paired_head_promoted_cols": {
                file_sha256(Path(bb))[:12]: list(cols)
                for bb in ctx.spec["backbones"]
                if (
                    cols := _matching_promoted_cols(
                        ctx.spec, bb_sha=file_sha256(Path(bb))
                    )
                )
                is not None
            },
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
    for opt_k in _V7_SCALAR_KEYS:
        if opt_k in scored[0][1]:
            payload[opt_k] = np.asarray(scored[0][1][opt_k], dtype=np.float32)
    ph_parts = [
        np.asarray(s[1]["paired_z"], dtype=np.float64)
        for s in scored
        if "paired_z" in s[1]
    ]
    if ph_parts:
        if len({p.shape for p in ph_parts}) > 1:
            msg = f"Inconsistent paired_z shapes: {[p.shape for p in ph_parts]}"
            raise ValueError(msg)
        payload["paired_z"] = _nanmean_axis(np.stack(ph_parts, axis=0), 0).astype(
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
    phys_raw_box = [phys_ref_raw] if phys_ref_raw is not None else []
    del phys_ref_raw
    phys_cache: dict[str, e34.V7PhysBundle] = {}
    phys_state: PhysRefState | None = None
    scored: list[ScoredSeed] = []
    try:
        for seed in range(len(ctx.spec["backbones"])):
            seed_res, phys_state = _score_one_seed(
                ctx,
                seed,
                unet_e3c=unet_e3c,
                ids=ids,
                phys_ref_state=phys_state,
                phys_raw_box=phys_raw_box,
                phys_cache=phys_cache,
            )
            scored.append(seed_res)
            if (
                phys_state is not None
                and phys_state[0] is not None
                and "bundle" in phys_cache
            ):
                phys_state = (None, phys_state[1], phys_state[2])
                gc.collect()
    finally:
        phys_cache.clear()
        phys_raw_box.clear()
        del phys_state
        gc.collect()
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
        _validate_backbone_meta(path, meta, preset=preset)


def _check_unet_units(unets: list[str], *, preset: str = "") -> None:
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
        got_p = str(meta.get("preset") or "").strip()
        if preset and got_p and got_p != preset:
            msg = f"{path} has preset={got_p!r}, expected {preset!r}."
            raise ValueError(msg)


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


def _validate_paired_heads(spec: dict[str, Any], bb_dim_by_sha: dict[str, int]) -> None:
    for p, meta in _paired_head_meta(spec):
        meta_sha = str(meta.get("backbone_sha256", "")).strip()
        if not meta_sha or meta_sha not in bb_dim_by_sha:
            msg = (
                f"paired_head {p} targets backbone_sha256={meta_sha!r}, "
                "which matches none of ensemble.json backbones."
            )
            raise ValueError(msg)
        n_out = int(meta.get("num_outputs", "1"))
        if n_out not in {1, 4}:
            msg = (
                f"paired_head {p} has unsupported num_outputs={n_out} "
                "(expected 1 or 4)."
            )
            raise ValueError(msg)
        emb_dim = int(meta.get("embed_dim", "0"))
        if emb_dim != bb_dim_by_sha[meta_sha]:
            msg = (
                f"paired_head {p} embed_dim={emb_dim} != backbone "
                f"embed_dim={bb_dim_by_sha[meta_sha]}."
            )
            raise ValueError(msg)
        PairedHeadConfig(
            embed_dim=emb_dim,
            hidden_dim=int(meta.get("hidden_dim", "384")),
            num_heads=int(meta.get("num_heads", "8")),
            num_outputs=n_out,
        )
        read_paired_head_promoted_cols(p)
    active_outs = {
        int(read_safetensors_metadata(matched[0]).get("num_outputs", "1"))
        for sha in bb_dim_by_sha
        if (matched := _matching_paired_head_paths(spec, bb_sha=sha)[0])
    }
    if len(active_outs) > 1:
        msg = (
            f"Active paired_heads across backbones have mixed "
            f"num_outputs {active_outs}."
        )
        raise ValueError(msg)


def _validate_phys_null_ref_shards(spec: dict[str, Any]) -> None:
    phys_man = Path(spec["phys_null_ref"])
    max_phys = int(spec.get("max_phys_ref", 0))
    opts = e34.ExtractOptions(
        work_dir=phys_man.parent,
        split="train",
        max_objects=max_phys,
        compute_e3c=False,
        e3c_v7=_is_v7_spec(spec),
    )
    urls = e34._ordered_shard_urls(phys_man, opts)
    paths = e34.phys_shard_cache_paths(
        urls,
        Path(spec["phys_cache_dir"]),
        compute_e3c=False,
        e3c_v7=_is_v7_spec(spec),
        ac_digest="none",
        shard_digests=e34.read_shard_digests(phys_man),
    )
    if not paths:
        msg = f"Found 0 Pass-0 shard paths for phys_null_ref={phys_man}."
        raise FileNotFoundError(msg)
    to_check = paths if max_phys == 0 else paths[:1]
    for p in to_check:
        if not p.is_file():
            msg = f"Missing cached Pass-0 physics shard {p} for {phys_man}."
            raise FileNotFoundError(msg)


def _validate_holdout_disjoint(spec: dict[str, Any]) -> None:
    raw_holdout = spec.get("holdout_null_ref")
    if not raw_holdout:
        if _is_v7_spec(spec):
            sys.stderr.write(
                "[tierb.laptop_worker] WARNING: holdout_null_ref omitted on v7 spec; "
                "falling back to ref.\n"
            )
        return
    hold_path = Path(raw_holdout)
    hold_urls = json.loads(hold_path.read_bytes()).get("train", [])
    ref_urls = json.loads(Path(spec["ref"]).read_bytes()).get("train", [])
    overlap = sorted(
        {url_basename(str(u)) for u in hold_urls}
        & {url_basename(str(u)) for u in ref_urls}
    )
    if overlap:
        msg = (
            f"holdout_null_ref shares {len(overlap)} training shard(s) with ref "
            f"(e.g. {overlap[0]})."
        )
        raise ValueError(msg)
    hold_sha = file_sha256(hold_path)
    for bb_raw in spec.get("backbones", []):
        train_sha = _backbone_train_manifest_sha256(Path(bb_raw))
        if train_sha and train_sha == hold_sha:
            msg = (
                f"holdout_null_ref matches training manifest SHA {hold_sha[:12]} "
                f"of backbone {Path(bb_raw).name}."
            )
            raise ValueError(msg)


def _validate_paired_and_aux(
    spec: dict[str, Any], bb_dim_by_sha: dict[str, int]
) -> None:
    if spec.get("phys_null_ref") and not spec.get("phys_cache_dir"):
        msg = "phys_null_ref requires a non-empty phys_cache_dir in ensemble.json."
        raise ValueError(msg)
    for aux_k in (
        "holdout_null_ref",
        "phys_null_ref",
        "hst_sidecar",
        "hst_sidecar_ref",
        "hst_sidecar_blind",
    ):
        raw_p = spec.get(aux_k)
        if raw_p and not Path(raw_p).is_file():
            msg = f"Configured {aux_k} file does not exist: {raw_p}"
            raise FileNotFoundError(msg)
    for hst_k in ("hst_sidecar", "hst_sidecar_ref", "hst_sidecar_blind"):
        if raw_hst := spec.get(hst_k):
            validate_hst_sidecar(Path(raw_hst))
    _validate_holdout_disjoint(spec)
    if spec.get("phys_null_ref"):
        _validate_phys_null_ref_shards(spec)
    _load_checked_veto(spec)
    _validate_paired_heads(spec, bb_dim_by_sha)


def _validate_spec(spec: dict[str, Any]) -> None:
    for key in ("ref", "blind"):
        raw_man = spec.get(key)
        if not raw_man:
            msg = f"ensemble.json requires a non-empty {key!r} manifest path."
            raise ValueError(msg)
        if not Path(raw_man).is_file():
            msg = f"Configured {key!r} manifest does not exist: {raw_man}"
            raise FileNotFoundError(msg)
    backbones = list(spec.get("backbones", []))
    if len(backbones) < MIN_BACKBONES:
        msg = f"ensemble.json requires at least {MIN_BACKBONES} backbone checkpoints."
        raise ValueError(msg)
    bb_shas = [file_sha256(Path(p)) for p in backbones]
    if len(set(bb_shas)) != len(backbones):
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
    _check_unet_units(unets, preset=str(spec.get("unet_preset", "het_35m")))
    if len({file_sha256(Path(p)) for p in unets}) != len(unets):
        msg = "ensemble.json unets must not repeat identical checkpoint weights."
        raise ValueError(msg)
    _check_distinct_seeds(unets, kind="unets")
    bb_dim_by_sha = {
        sha: BACKBONE_PRESETS[pr].embed_dim
        for sha, pr in zip(bb_shas, presets, strict=True)
    }
    _validate_paired_and_aux(spec, bb_dim_by_sha)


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
    compile_bb = n >= COMPILE_BACKBONE_MIN_OBJECTS
    for seed in range(len(ctx.spec["backbones"])):
        ref, blind = _archives(
            ctx,
            seed,
            load_fields=_BACKBONE_PASS_FIELDS,
            compile_blocks=compile_bb,
        )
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
        _unet_pass(ctx, n_objects=n)
    elif stage == STEP_TRIAGE:
        _score_pass(ctx, n)
    else:
        msg = f"Unknown pass_name: {stage!r}."
        raise ValueError(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
