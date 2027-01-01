"""Provide cloud runners for Engine 3, Engine 4, and Blind Eval.

Engine 3 covers het_35m and 3C, and Engine 4 covers the SAE and Manifold.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import contextlib
from contextlib import closing
import ctypes
from dataclasses import dataclass, replace
from functools import lru_cache, partial
import hashlib
import importlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import struct
import sys
from typing import TYPE_CHECKING, Any, NamedTuple, cast
import warnings
import zipfile
import zlib

import numpy as np
from numpy.lib import format as np_format
from safetensors.torch import save_file
from scipy.ndimage import gaussian_filter, label
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import binom, chi2, norm, rankdata
import torch
from torch.nn import functional as F  # noqa: N812 F is the PyTorch functional alias.

from jwst_peculiar.config import written
from jwst_peculiar.tierb.autopilot import WALL_STOP_EXIT_CODE
from jwst_peculiar.tierb.backbone import (
    BACKBONE_PRESETS,
    NUM_CORE_STREAMS,
    FP32MasterEMA,
    JWSTFoundationBackbone,
    PackedBandInputs,
    active_stream_patches,
    apply_d4_transform,
    derive_four_channel_inputs,
    load_backbone_checkpoint,
)
from jwst_peculiar.tierb.cloud import (
    MAX_NONFINITE_STEPS,
    AtomicCheckpointSyncer,
    bf16_autocast,
    configure_cuda_runtime,
    download_hf_file,
    file_sha256,
    git_sha,
    local_file_url_path,
    move_packed,
    resume_seed,
    scheduled_lr,
    step_grad_finite,
    stream_shards_fifo,
    upload_hf_files,
    url_basename,
)
from jwst_peculiar.tierb.harmonize import (
    BAND_REGISTRY,
    MIN_SKY_PIX,
    MJY_SR_TO_NJY_PIX,
    arcsec_from_chord,
    beam_matched_flux,
    calibrate_sky_noise,
    chord_from_arcsec,
    drizzle_noise_scale,
    effective_mosaic_fwhm_arcsec,
    identity_autocorr,
    radius_grid,
    shared_pixel_scale,
    sky_xyz,
)
from jwst_peculiar.tierb.harvest import (
    MIN_MULTIBAND_COUNT,
    STREAM_LW_PIX,
    STREAM_WIDE_PIX,
    SW_MAX_UM,
    collate_packed,
    iter_packed_shard_batches,
    iter_tar_npz,
    unpack_sample_with_meta,
)
from jwst_peculiar.tierb.hst_sidecar import (
    HST_BANDS,
    load_hst_sidecar,
    merge_hst_with_jwst_sed,
    validate_hst_sidecar,
)
from jwst_peculiar.tierb.manifold import (
    NUISANCE_DIM,
    BatchTopKSAE,
    ConceptPairSurprisal,
    DeconfoundedReferenceIndex,
    MidPCResidualModel,
    NonCircularTensionMLP,
    NuisanceRidgeResidualizer,
    OASMahalanobisModel,
    PhotometricLOBOModel,
    PhysicalArtifactVeto,
    ReferenceMetadata,
    SAESteerResult,
    complete_sed_subset,
    cuda_exact_fp32_matmul,
)
from jwst_peculiar.tierb.residuals import (
    E3C_COLS,
    E3C_MAX_BANDS_V7,
    E3C_NUM_COLS,
    RESIDUAL_PRESETS,
    HeteroscedasticResidualUNet,
    LocalizationContext,
    UnetRawBatch,
    azimuthal_host_subtract,
    chromatic_excess,
    clear_e3c_caches,
    direct_heteroscedastic_nll,
    gate_arc_map,
    make_guarded_checkerboard_masks,
    prepare_unet_inputs,
    resolve_psf_ok_mask,
    summarize_e3c_v7,
    unet_aleatoric_variance,
    whitened_localization_maps,
)
from jwst_peculiar.tierb.spectral import (
    MIN_SED_BANDS,
    SED_CLASS_KEYS,
    SPECTRAL_PRESETS,
    FrozenInlineSpectralReadout,
    analytical_sed_bayes_factors,
    nonparametric_nirspec_retrieval,
    readout_sha256,
)
from jwst_peculiar.triage import evt_surprise, split_budget_queue

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
        Mapping,
        Sequence,
    )

    import numpy.typing as npt

    from jwst_peculiar.tierb.backbone import BackboneConfig
    from jwst_peculiar.tierb.residuals import ResidualUNetConfig

    AnyFloats = npt.NDArray[np.floating[Any]]
    Floats = npt.NDArray[np.float64]
    Float32s = npt.NDArray[np.float32]
    Bools = npt.NDArray[np.bool_]
    Ints = npt.NDArray[np.intp]
    Sample = dict[str, torch.Tensor]
    Models = tuple[JWSTFoundationBackbone, FrozenInlineSpectralReadout | None]
    Target = tuple[str, float, float]

MAX_BANDS_PER_STEP = 64
NUM_C4_VIEWS = 4
NUM_D4_VIEWS = 8
ALLOWED_TTA_VIEWS = frozenset({NUM_C4_VIEWS, NUM_D4_VIEWS})
MEDIUM_BAND_LOG_BW = -2.0
INFER_BATCH_SIZE = 32
TARGET_MATCH_ARCSEC = 0.50
ART_VALID_FRAC_MAX = 0.85
ART_ENRICH_RATIO_MIN = 4.0
ART_MIN_FLAGGED_ACTIVE = 10
ART_MAX_LATENTS = 64
ART_RHO_PENALTY = 0.75
DEFAULT_E3_STEPS = 3000
DEFAULT_E3_CKPT_EVERY = 2000
DEFAULT_SAE_STEPS = 1500
STEER_BATCH_SIZE = 1024
MIN_UNIT_NORM = 1e-6
BLIND_MIN_SEP_ARCSEC = 60.0
BLIND_FIELD_OFFSET = 1000
SHARD_SHUFFLE_SEED = 42
# Raise this whenever an extracted feature changes meaning.
CACHE_VERSION = 20
FUSED_COMPONENTS = (0, 1, 2, 3, 5, 6)
FUSED_COMPONENTS_V7 = (0, 1, 2, 3, 5)
# The backbone and SAE axes rank injected sources near chance when used alone.
FAMILY_WEIGHTS = np.array([1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0, 1.0, 1.0, 0.0])
FAMILY_WEIGHTS_V7 = np.array([1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0, 1.0, 1.0])
AUDIT_LANE_FRAC = 0.05
MIN_STRATUM_ROWS = 32
STRATA_SLOTS = 32
E3_BLEND_START = 1000
E3_BLEND_END = 2000
E3_GRID_OFFSET_MOD = 8
E3_SHIFT_AUG_MAX_PX = 0.5
COMPACT_INNER_PX = 3.0
COMPACT_OUTER_PX = 6.0
COMPACT_RATIO_MIN = 0.35
COMPACT_RATIO_MAX_THR = 0.55
COMPACT_RATIO_FIELD_FRAC = 0.85
MIN_SURVIVING_REF_ROWS = 200
MIN_SURVIVING_REF_SURVEYS = 2
MIN_SURVIVING_SURVEY_ROWS = 20
AUTOCORR_SHARDS_PER_FIELD = 4
# Analytic std of unit white noise after sigma=1.0 blur and (G_1 - G_8) DoG:
# sqrt(1/(4*pi) + 1/(256*pi) - 1/(65*pi)).
WHITE_SMOOTH_SIGMA = 1.0 / (2.0 * math.sqrt(math.pi))
WHITE_DIFF_SIGMA = math.sqrt((0.25 + 1.0 / 256.0 - 1.0 / 65.0) / math.pi)
EMPTY_BG_SIGMA = 8.0
EDGE_MARGIN_PX = 3
EDGE_GAP_LOW = 0.03
EDGE_GAP_HIGH = 0.20
EMPTY_CORE_RADIUS_PX = 14.0
EMPTY_EXCESS_LOW = 1.0
EMPTY_EXCESS_HIGH = 2.0
HEX_CORE_RADIUS_PX = 4.0
HEX_CORE_SNR_MIN = 40.0
HEX_COH_LOW = 0.22
HEX_COH_HIGH = 0.55
HEX_HARMONIC = 6.0
HEX_SPOKE_SNR_MIN = 3.0
HEX_SPOKE_TOT_MIN = 25.0
HEX_MIN_SPOKES = 4
HEX_SPOKE_MIN_FRAC = 0.05
HEX_ALIAS_HARMONICS: tuple[float, ...] = (1.0, 2.0, 4.0)
MORPH_MIN_SEG_PIX = 9
VETO_REDDEST_GUARD_UM = 3.5
U_WHT_STD = 1
U_VALID_FRAC = 2
PATCH_ACTIVE_SNR = 5.0
PATCH_TOP_K = 3
E3C_MAX_BANDS = 6
E3C_FWHM_MIN_PX = 1.0
E3C_FWHM_MAX_PX = 12.0
STAMP_PX = 64
SKY_RADIUS_PX = 22.0
# Require 256 outer-sky pixels so median DC estimation stays below 0.08 sigma SE.
HET_SKY_MIN_PIX = 256
# Beyond 0.45 arcsec, a compact peak usually belongs to a catalogued neighbour.
E3C_TARGET_RADIUS_PX = 15.0
# Inside 6 px, azimuthal subtraction over-subtracts centred wide-PSF stars.
E3C_CHROM_INNER_PX = 6.0
# Local +/-10 px isotropic ridge footprint suppresses round sources of any size.
ARC_PT_MASK_SIZE = 21
ARC_ISO_RATIO = 1.3
# This equals 0.01 MJy/sr in nJy per 0.03-arcsec pixel, which is near the sky noise.
PHOT_ASINH_SCALE = 0.2115
SKY_MAX_STAMPS = 64
# The 9-pixel gap exceeds the largest lag of 4, so stamps never correlate.
SKY_STAMP_PITCH = STAMP_PX + 9
SPIKE_MIN_RADIUS_PX = 6.0
SPIKE_FWHM_MULT = 3.0
SPIKE_NUM_ANGLES = 36
SPIKE_LINE_WIDTH_PX = 3.0
SPIKE_MIN_LINE_PIX = 48
SPIKE_HIT_SIGMA = 3.0
# On synthetic stamps, neighbours and edge-on discs peak near 0.49, whereas trails
# and diffraction spikes start at 0.54.
SPIKE_FLAG_MIN = 0.5
# This exceeds the empirical mosaic FWHM of F480M, the broadest core band.
MORPH_FWHM_PX = 6.0
MORPH_SEG_SIGMA = 2.0
MORPH_FALLBACK_RADIUS_PX = 6.0
BD_MAX_LOG_R_HALF = math.log(MORPH_FWHM_PX)
BD_MAX_ELLIPTICITY = 0.45
ARC_CORE_EMPTY_MAX = 0.5
BURST_RADIUS_ARCSEC = 30.0
BURST_TOP_FRAC = 0.01
BURST_MIN_HITS = 8
BURST_FWER = 0.01
FWHM_TO_SIGMA = 1.0 / 2.354820045
MAD_TO_SIGMA = 1.4826
# This beam is 0.36 arcsec, which exceeds the F770W FWHM of 0.269 arcsec.
WIDE_BEAM_PX = 4.0
# Tier-2 MIRI beam is 0.72 arcsec (8 px at 0.09"/px), covering F1000W..F2100W.
WIDE_BEAM_TIER2_PX = 8.0
MIRI_MIN_SNR = 3.0
SED_BANDS = tuple(s for s in BAND_REGISTRY.values() if not s.is_miri)
SED_LAM_UM = np.array([s.lam_um for s in SED_BANDS])
SED_DLAM_UM = np.array([s.dlam_um for s in SED_BANDS])
MIRI_TIER2_NAMES: tuple[str, ...] = (
    "f1000w",
    "f1130w",
    "f1280w",
    "f1500w",
    "f1800w",
    "f2100w",
)
# Keep (f444w_036, f770w_036) in the last two columns for 26-col legacy parity.
PHOT_BANDS = (
    *SED_BANDS,
    BAND_REGISTRY["f560w"],
    BAND_REGISTRY["f444w"],
    *(BAND_REGISTRY[name] for name in MIRI_TIER2_NAMES),
    BAND_REGISTRY["f444w"],
    BAND_REGISTRY["f770w"],
)
PHOT_LAM_UM = np.array([s.lam_um for s in PHOT_BANDS])
PHOT_WIDE = np.arange(len(PHOT_BANDS)) >= len(SED_BANDS)
PHOT_F560W_COL = len(SED_BANDS)
PHOT_TIER2_REF_COL = len(SED_BANDS) + 1
PHOT_TIER2_MIRI_COLS = tuple(
    range(PHOT_TIER2_REF_COL + 1, PHOT_TIER2_REF_COL + 1 + len(MIRI_TIER2_NAMES))
)
PHOT_MIRI_REF_PAIRS: tuple[tuple[int, int], ...] = (
    (-2, -1),
    (-2, PHOT_F560W_COL),
    *((PHOT_TIER2_REF_COL, col) for col in PHOT_TIER2_MIRI_COLS),
)
PHOT_BEAM_PX = np.array(
    [
        *(MORPH_FWHM_PX for _ in SED_BANDS),
        WIDE_BEAM_PX,
        WIDE_BEAM_TIER2_PX,
        *(WIDE_BEAM_TIER2_PX for _ in MIRI_TIER2_NAMES),
        WIDE_BEAM_PX,
        WIDE_BEAM_PX,
    ],
    dtype=np.float64,
)
# Legacy shards omit src_pix_arcsec. Fall back to DJA's 0.02" SW / 0.04" LW scales.
DJA_SW_PIX = 0.02
DJA_LW_PIX = 0.04
PHOT_MOSAIC_PIX = np.where(PHOT_LAM_UM < SW_MAX_UM, DJA_SW_PIX, DJA_LW_PIX)
# Balmer breaks are common, so that class would bury the rare ones.
SED_RARE_KEYS = (
    "lrd",
    "brown_dwarf",
    "white_dwarf",
    "dropout_z10",
    "oiii",
    "pop3_heii",
)
PHOT_KNN_K = 10
PHOT_KNN_MAX_BANK = 2000
PHOT_KNN_MAX_CAL = 4000
PHOT_KNN_MIN_BANK = 200
PHOT_KNN_MIN_CAL = 30
PHOT_KNN_MIN_BIN = 10
PHOT_KNN_BANK_SNR = 15.0
PHOT_KNN_QUERY_SNR = 5.0
PHOT_KNN_SYS_FLOOR = 0.06
PHOT_KNN_CHUNK = 256
PHOT_KNN_BANK_TILE = 256
TENSION_SPLITS = 3
TENSION_MAX_REF_ROWS = 50_000
MIRI_MIN_REF_ROWS = 100
MIRI_MIN_REF_FIELDS = 2
NIRCAM_DARK_MIN_BANDS = 2
TOP_SHORTLIST = 200
FLAGGED_PREVIEW = 50
COMPONENT_NAMES = (
    "ax1_cohort",
    "ax1_midpc",
    "ax1_patch",
    "ax2_e3c",
    "ax3_spec",
    "ax4_tension",
    "ax4_sae",
)
KNOWN_BLIND_TARGETS: tuple[tuple[str, float, float], ...] = (
    ("Shabgard_BD", 150.0634341, 2.3552216),
    ("CAPERS_LRD_z9", 150.1362532, 2.3080298),
    ("CW_LRD_z10", 150.0840984, 2.4538950),
    ("Cosmic_Owl", 150.0591202, 2.2199215),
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
    z_layers: AnyFloats | None = None
    z_band: AnyFloats | None = None
    z_patch: AnyFloats | None = None
    patch_peak: AnyFloats | None = None
    achrom_morph: AnyFloats | None = None
    spike: AnyFloats | None = None
    band_phot: AnyFloats | None = None
    compact_ratio: AnyFloats | None = None
    paired_logit: AnyFloats | None = None
    readout_sha256: str = ""


ARCHIVE_ARRAYS = (
    "ra_deg",
    "dec_deg",
    "z_cls",
    "z_spec",
    "u_obs",
    "e3c_scores",
    "phot_vec",
    "z_layers",
    "z_band",
    "z_patch",
    "patch_peak",
    "achrom_morph",
    "spike",
    "band_phot",
    "compact_ratio",
    "paired_logit",
)


@dataclass(frozen=True)
class ExtractOptions:
    """Control archive extraction, where `max_objects=0` reads every object."""

    work_dir: Path
    split: str = "train"
    max_objects: int = 0
    compute_e3c: bool = False
    tta_views: int = NUM_C4_VIEWS
    e3c_v7: bool = False
    phys_cache_dir: Path | None = None
    backbone_sha256: str = ""
    paired_heads: tuple[Any, ...] = ()
    paired_head_sha256: str = ""
    cache_dir: Path | None = None
    embed_dim: int | None = None
    num_band_tokens: int | None = None
    model_loader: (
        Callable[[], tuple[JWSTFoundationBackbone, tuple[Any, ...]]] | None
    ) = None
    load_fields: frozenset[str] | None = None


def _field_from_sample_id(sid: str) -> str:
    return sid.rsplit("_", 1)[0].removesuffix("_gold")


def _survey_prefix(name: str) -> str:
    return name.removesuffix("_v6").split("-", 1)[0]


def _system_ram_gib() -> float:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    return float(line.split()[1]) / (1024.0 * 1024.0)
        except (OSError, ValueError, IndexError):
            return 0.0
    if sys.platform == "win32":
        buf = ctypes.create_string_buffer(64)
        struct.pack_into("<I", buf, 0, 64)
        windll = getattr(ctypes, "windll", None)
        if windll is not None and windll.kernel32.GlobalMemoryStatusEx(buf):
            return float(struct.unpack_from("<Q", buf, 8)[0]) / float(1024**3)
    return 0.0


def _is_valid_npz(path: Path) -> bool:
    if not path.is_file():
        return False
    if zipfile.is_zipfile(path):
        return True
    path.unlink(missing_ok=True)
    return False


@dataclass(frozen=True)
class _HetStepBatch:
    x_in: torch.Tensor
    meta: torch.Tensor
    y_obs: torch.Tensor
    flux: torch.Tensor
    wht: torch.Tensor
    s_mask: torch.Tensor
    batch_idx: torch.Tensor | None = None
    stream_id: torch.Tensor | None = None


def _select_e3_bands(
    packed: PackedBandInputs, *, core_only: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = (
        torch.nonzero(packed.stream_id < NUM_CORE_STREAMS, as_tuple=False).flatten()
        if core_only
        else torch.arange(packed.flux_ref.shape[0], device=packed.flux_ref.device)
    )
    if len(idx) > MAX_BANDS_PER_STEP:
        pick = torch.randperm(len(idx), device=idx.device)[:MAX_BANDS_PER_STEP]
        idx = idx[pick]
    return (
        packed.flux_ref[idx],
        packed.wht_cal[idx],
        packed.m_opt[idx],
        packed.batch_idx[idx],
        packed.stream_id[idx],
    )


def _e3_step_masks(
    masks: tuple[torch.Tensor, torch.Tensor],
    *,
    phase: int,
    random_offset: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not random_offset:
        return masks[0][phase], masks[1][phase]
    oy = int(torch.randint(0, E3_GRID_OFFSET_MOD, (1,)).item())
    ox = int(torch.randint(0, E3_GRID_OFFSET_MOD, (1,)).item())
    sc_np, cx_np = make_guarded_checkerboard_masks(64, 64, offset_y=oy, offset_x=ox)
    return (
        torch.from_numpy(sc_np[phase]).to(device),
        torch.from_numpy(cx_np[phase]).to(device),
    )


def _build_het_step_inputs(
    packed: PackedBandInputs,
    masks: tuple[torch.Tensor, torch.Tensor],
    *,
    phase: int,
    model_cfg: ResidualUNetConfig,
) -> _HetStepBatch | None:
    mode = model_cfg.mode
    flux, wht, meta, b_idx, s_id = _select_e3_bands(
        packed, core_only=(mode != "single")
    )
    if len(flux) == 0:
        return None
    x4 = derive_four_channel_inputs(flux, wht)
    sc_m, cx_m = _e3_step_masks(
        masks,
        phase=phase,
        random_offset=model_cfg.random_grid_offset,
        device=x4.device,
    )
    vis, meta = prepare_unet_inputs(
        (x4, meta),
        cx_m[None, None, :, :],
        model_cfg,
        raw=UnetRawBatch(flux, wht, b_idx, s_id),
        ctx_opts=(None, E3_SHIFT_AUG_MAX_PX),
    )
    return _HetStepBatch(
        x_in=vis,
        meta=meta,
        y_obs=x4[:, 0],
        flux=flux,
        wht=wht,
        s_mask=sc_m[None, :, :].to(dtype=torch.float32) * (wht > 0.0).float(),
        batch_idx=b_idx if mode == "xband_cbpa" else None,
        stream_id=s_id if mode == "xband_cbpa" else None,
    )


def _engine3_one_step(
    model: HeteroscedasticResidualUNet,
    opt: torch.optim.Optimizer,
    *,
    packed: PackedBandInputs,
    masks: tuple[torch.Tensor, torch.Tensor],
    step: int,
) -> float | None:
    dev = next(model.parameters()).device
    batch = _build_het_step_inputs(
        move_packed(packed, dev), masks, phase=step % 4, model_cfg=model.cfg
    )
    if batch is None:
        return math.nan
    opt.zero_grad(set_to_none=True)
    with bf16_autocast(dev):
        mu, log_var = model(
            batch.x_in,
            batch.meta,
            batch_idx=batch.batch_idx,
            stream_id=batch.stream_id,
        )
        blend = float(
            np.clip(
                (step - E3_BLEND_START) / max(E3_BLEND_END - E3_BLEND_START, 1),
                0.0,
                1.0,
            )
        )
        var_a = unet_aleatoric_variance(
            batch.flux, batch.wht, cfg=model.cfg, mu_hat=mu, blend_weight=blend
        )
        loss = direct_heteroscedastic_nll(
            batch.y_obs, mu, log_var, var_alea=var_a, mask=batch.s_mask
        )
    return step_grad_finite(model.parameters(), opt, loss, label="e3")


@dataclass(frozen=True)
class _E3CkptConfig:
    path: Path
    every: int
    steps: int
    preset: str
    seed: int
    manifest_sha: str
    hf_repo: str | None


def _restore_e3_ckpt(
    ckpt: _E3CkptConfig,
    model: HeteroscedasticResidualUNet,
    opt: torch.optim.Optimizer,
    *,
    ema: FP32MasterEMA,
) -> tuple[int, float]:
    src = ckpt.path if ckpt.path.is_file() else None
    if src is None and ckpt.hf_repo:
        src = download_hf_file(ckpt.hf_repo, ckpt.path.name, force_download=True)
    if src is None:
        return 0, float("nan")
    raw = torch.load(src, map_location="cpu", weights_only=True)
    if (
        raw.get("preset") != ckpt.preset
        or int(raw.get("seed", -1)) != ckpt.seed
        or raw.get("manifest_sha") != ckpt.manifest_sha
        or int(raw.get("total_steps", -1)) != ckpt.steps
    ):
        msg = (
            f"Engine 3 checkpoint {src} does not match preset={ckpt.preset!r}, "
            f"seed={ckpt.seed}, steps={ckpt.steps}, and manifest "
            f"{ckpt.manifest_sha[:12]}. Delete local/remote {ckpt.path.name} "
            "or use a fresh --seed / --hf-repo."
        )
        raise ValueError(msg)
    model.load_state_dict(raw["model"])
    opt.load_state_dict(raw["opt"])
    if "ema" in raw:
        ema.load_state_dict(raw["ema"])
    else:
        ema.load_state_dict({
            "shadow": {n: p.detach() for n, p in model.named_parameters()}
        })
    step = int(raw["step"])
    sys.stdout.write(f"[e3] restored {ckpt.path.name} at step={step}/{ckpt.steps}\n")
    sys.stdout.flush()
    return step, float(raw.get("last_loss", float("nan")))


def _save_e3_ckpt(  # noqa: PLR0913 Checkpoint state components are explicit.
    ckpt: _E3CkptConfig,
    model: HeteroscedasticResidualUNet,
    opt: torch.optim.Optimizer,
    *,
    ema: FP32MasterEMA,
    step: int,
    last_loss: float,
) -> None:
    ckpt.path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "total_steps": ckpt.steps,
        "preset": ckpt.preset,
        "seed": ckpt.seed,
        "manifest_sha": ckpt.manifest_sha,
        "last_loss": last_loss,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "ema": ema.state_dict(),
    }
    with written(ckpt.path) as tmp:
        torch.save(payload, tmp)
    if ckpt.hf_repo:
        try:
            upload_hf_files(
                ckpt.hf_repo,
                [ckpt.path],
                squash_message="Squash E3 staging checkpoint",
            )
        except Exception as exc:  # noqa: BLE001 Periodic remote sync is best-effort.
            sys.stderr.write(f"[e3] checkpoint upload failed: {exc!r}\n")
            sys.stderr.flush()


def _maybe_log_e3(step: int, total: int, *, loss: float, lr_val: float) -> None:
    if step in {1, total} or step % 100 == 0:
        sys.stdout.write(f"[e3] step={step}/{total} loss={loss:.4f} lr={lr_val:.2e}\n")
        sys.stdout.flush()


def _maybe_save_e3_ckpt(  # noqa: PLR0913 Explicit checkpoint decision inputs.
    ckpt: _E3CkptConfig,
    model: HeteroscedasticResidualUNet,
    opt: torch.optim.Optimizer,
    *,
    ema: FP32MasterEMA,
    last_good: int,
    last_ckpt: int,
    last_loss: float,
) -> int:
    if ckpt.every > 0 and (
        last_good == ckpt.steps or last_good - last_ckpt >= ckpt.every
    ):
        _save_e3_ckpt(ckpt, model, opt, ema=ema, step=last_good, last_loss=last_loss)
        return last_good
    return last_ckpt


def _run_e3_loop(  # noqa: PLR0913 Training state and checkpoint config are keyword-only.
    model: HeteroscedasticResidualUNet,
    opt: torch.optim.Optimizer,
    ema: FP32MasterEMA,
    *,
    b_iter: Iterator[PackedBandInputs],
    masks: tuple[torch.Tensor, torch.Tensor],
    start_step: int,
    last_loss: float,
    ckpt: _E3CkptConfig,
    syncer: AtomicCheckpointSyncer | None = None,
) -> tuple[float, int, bool]:
    bad_steps, last_ckpt, last_good = 0, start_step, start_step
    wall_stopped = False
    for step in range(start_step, ckpt.steps):
        if syncer is not None and syncer.wall_expired():
            wall_stopped = True
            break
        lr_val = scheduled_lr(step, ckpt.steps, 3e-4)
        for grp in opt.param_groups:
            grp["lr"] = lr_val
        step_loss = _engine3_one_step(
            model, opt, packed=next(b_iter), masks=masks, step=step
        )
        if step_loss is None:
            bad_steps += 1
            if bad_steps > MAX_NONFINITE_STEPS:
                msg = f"Engine 3 training hit {bad_steps} non-finite steps."
                raise RuntimeError(msg)
            continue
        if math.isnan(step_loss):
            continue
        ema.update(model)
        last_loss, bad_steps, last_good = step_loss, 0, step + 1
        _maybe_log_e3(last_good, ckpt.steps, loss=last_loss, lr_val=lr_val)
        last_ckpt = _maybe_save_e3_ckpt(
            ckpt,
            model,
            opt,
            ema=ema,
            last_good=last_good,
            last_ckpt=last_ckpt,
            last_loss=last_loss,
        )
    if ckpt.every > 0 and last_good > last_ckpt:
        _save_e3_ckpt(ckpt, model, opt, ema=ema, step=last_good, last_loss=last_loss)
    return last_loss, last_good, wall_stopped


def _init_e3_model(
    preset: str, dev: torch.device
) -> tuple[HeteroscedasticResidualUNet, torch.optim.Optimizer, FP32MasterEMA]:
    if dev.type == "cuda":
        configure_cuda_runtime()
    cfg = RESIDUAL_PRESETS[preset]
    model = HeteroscedasticResidualUNet(cfg).to(dev)
    if dev.type == "cuda" and cfg.is_v7:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=0.02, fused=(dev.type == "cuda")
    )
    return model, opt, FP32MasterEMA(model, decay=0.995)


def train_engine3_het(  # noqa: PLR0913 Training controls are keyword-only.
    manifest_path: Path,
    *,
    preset: str = "het_35m",
    steps: int = DEFAULT_E3_STEPS,
    work_dir: Path,
    device: torch.device | None = None,
    seed: int = 42,
    ckpt_every: int = DEFAULT_E3_CKPT_EVERY,
    hf_repo: str | None = None,
    batch_size: int | None = None,
    max_wall_s: float | None = None,
) -> tuple[HeteroscedasticResidualUNet, dict[str, float]]:
    """Train the Engine 3 2-px guarded checkerboard heteroscedastic U-Net."""
    torch.manual_seed(seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, opt, ema = _init_e3_model(preset, dev)
    ckpt = _E3CkptConfig(
        work_dir / "ckpts" / f"ckpt_e3_{preset}_s{seed}.pt",
        ckpt_every,
        steps,
        preset,
        seed,
        file_sha256(manifest_path),
        hf_repo,
    )
    start_step, last_loss = _restore_e3_ckpt(ckpt, model, opt, ema=ema)
    if start_step >= steps:
        sys.stdout.write(
            f"[e3] checkpoint already at step={start_step}/{steps}; skipping training\n"
        )
        sys.stdout.flush()
        ema.copy_to(model)
        return model, {"steps": float(start_step), "last_loss": last_loss}
    run_seed = resume_seed(seed, start_step)
    torch.manual_seed(run_seed)
    cb_masks = make_guarded_checkerboard_masks(64, 64)
    b_iter = iter_packed_shard_batches(
        manifest_path,
        fifo_dir=work_dir / "fifo_e3",
        batch_size=(
            batch_size if batch_size is not None else (2 if preset == "tiny" else 8)
        ),
        split="train",
        seed=run_seed,
    )
    with closing(b_iter):
        last_loss, last_good, wall_stopped = _run_e3_loop(
            model,
            opt,
            ema,
            b_iter=b_iter,
            masks=(
                torch.from_numpy(cb_masks[0]).to(dev),
                torch.from_numpy(cb_masks[1]).to(dev),
            ),
            start_step=start_step,
            last_loss=last_loss,
            ckpt=ckpt,
            syncer=(
                AtomicCheckpointSyncer(work_dir / "ckpts", max_wall_s=max_wall_s)
                if max_wall_s is not None
                else None
            ),
        )
    ema.copy_to(model)
    return model, {
        "steps": float(last_good),
        "last_loss": last_loss,
        "wall_stopped": float(wall_stopped),
    }


def _compute_phot_bins(
    flux: np.ndarray[Any, Any], wht: np.ndarray[Any, Any], lam_log: np.ndarray[Any, Any]
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Return arcsinh core flux in four wavelength bins, with 0 for an unseen bin."""
    f_c, w_c = flux[:, 28:36, 28:36], wht[:, 28:36, 28:36]
    ok = (w_c > 0.0) & np.isfinite(f_c)
    cnt = np.sum(ok, axis=(1, 2))
    core_f = np.sum(np.where(ok, f_c, 0.0), axis=(1, 2)) / np.maximum(cnt, 1)
    edges = np.array([-2.0, -0.35, 0.15, 0.65, 3.0])
    phot = np.zeros(4, dtype=np.float32)
    for b_i in range(4):
        sel = (lam_log >= edges[b_i]) & (lam_log < edges[b_i + 1]) & (cnt > 0)
        if np.any(sel):
            phot[b_i] = float(np.arcsinh(np.median(core_f[sel]) / PHOT_ASINH_SCALE))
    return phot


def _core_bands(sample: Sample) -> Ints:
    """Return the 0.03-arcsec bands, because wide stamps cover 9 times the area."""
    return np.flatnonzero(sample["stream_id"].numpy() < NUM_CORE_STREAMS)


@lru_cache(maxsize=4)
def _line_incidence(size: int) -> csr_matrix[Any]:
    """Map pixels to 3-pixel-wide lines at 36 angles, as a sparse Radon transform."""
    gy, gx = np.mgrid[:size, :size] - (size - 1) / 2.0
    half = size / math.sqrt(2.0) + SPIKE_LINE_WIDTH_PX
    n_off = math.ceil(2.0 * half / SPIKE_LINE_WIDTH_PX)
    theta = np.arange(SPIKE_NUM_ANGLES)[:, None] * math.pi / SPIKE_NUM_ANGLES
    off = gy.ravel()[None, :] * np.cos(theta) - gx.ravel()[None, :] * np.sin(theta)
    rows = np.floor((off + half) / SPIKE_LINE_WIDTH_PX).astype(np.intp)
    rows += np.arange(SPIKE_NUM_ANGLES, dtype=np.intp)[:, None] * n_off
    cols = np.tile(np.arange(size * size, dtype=np.intp), SPIKE_NUM_ANGLES)
    mat: csr_matrix[Any] = csr_matrix(
        (np.ones(rows.size, dtype=np.float64), (rows.ravel(), cols)),
        shape=(SPIKE_NUM_ANGLES * n_off, size * size),
    )
    for arr in (mat.data, mat.indices, mat.indptr):
        arr.setflags(write=False)
    return mat


def _peak_line_excess(hits: Bools, ring: Bools) -> float:
    """Return the fullest line occupancy above the median line occupancy."""
    lines = _line_incidence(len(ring))
    n_pix = np.asarray(lines @ ring.ravel().astype(np.float64))
    n_hit = np.asarray(lines @ hits.ravel().astype(np.float64))
    keep = n_pix >= SPIKE_MIN_LINE_PIX
    if not np.any(keep):
        return 0.0
    occ = n_hit[keep] / n_pix[keep]
    return float(np.clip(np.max(occ) - np.median(occ), 0.0, 1.0))


def _mosaic_edge_score(cover: Bools) -> float:
    """Return a [0, 1] penalty when dead footprint edge cuts into the core box."""
    n = len(cover)
    lo = min(EDGE_MARGIN_PX, n // 4)
    interior = cover[lo : n - lo, lo : n - lo]
    if interior.size == 0:
        return 0.0
    gap = 1.0 - float(np.mean(interior))
    return float(
        np.clip((gap - EDGE_GAP_LOW) / (EDGE_GAP_HIGH - EDGE_GAP_LOW), 0.0, 1.0)
    )


def _has_hex_spokes(pos: Floats, theta: Floats, *, z6: complex, tot: float) -> bool:
    coh = abs(z6) / tot
    # Reject dipole (off-nuclear SN/arc), quadrupole (elliptical), and 4-fold (quad).
    if any(
        abs(complex(np.sum(pos * np.exp(1j * m * theta)))) / tot >= coh
        for m in HEX_ALIAS_HARMONICS
    ):
        return False
    n_sec = int(HEX_HARMONIC)
    phi0 = math.atan2(z6.imag, z6.real) / HEX_HARMONIC
    step = 2.0 * math.pi / HEX_HARMONIC
    sec = (
        np.floor(((theta - phi0 + step / 2.0) % (2.0 * math.pi)) / step).astype(np.intp)
        % n_sec
    )
    sec_flux = np.bincount(sec.ravel(), weights=pos.ravel(), minlength=n_sec)
    return int(np.sum(sec_flux >= HEX_SPOKE_MIN_FRAC * tot)) >= HEX_MIN_SPOKES


def _hex_star_score(snr: Floats, resid: Floats, ring: Bools) -> float:
    """Score in [0, 1] 6-fold hexagonal diffraction spokes around bright stars."""
    n = len(snr)
    c = (n - 1) / 2.0
    y, x = np.ogrid[:n, :n]
    core = radius_grid(n) <= HEX_CORE_RADIUS_PX
    if not np.any(core) or float(np.max(snr[core])) < HEX_CORE_SNR_MIN:
        return 0.0
    pos = np.where(ring & (resid > HEX_SPOKE_SNR_MIN), resid, 0.0)
    tot = float(np.sum(pos))
    if tot < HEX_SPOKE_TOT_MIN:
        return 0.0
    theta = np.arctan2(y - c, x - c)
    z6 = complex(np.sum(pos * np.exp(1j * HEX_HARMONIC * theta)))
    if not _has_hex_spokes(pos, theta, z6=z6, tot=tot):
        return 0.0
    return float(
        np.clip((abs(z6) / tot - HEX_COH_LOW) / (HEX_COH_HIGH - HEX_COH_LOW), 0.0, 1.0)
    )


def _empty_core_score(
    snr: Floats, cover: Bools, *, radius_px: float = EMPTY_CORE_RADIUS_PX
) -> float:
    """Return a [0, 1] penalty when a stamp holds sky noise with no coherent source."""
    if not np.any(cover):
        return 1.0
    # Measure both core excess and outer sky noise on the same (G_1 - G_8)
    # band-pass so smooth neighbour wings subtract out while correlated drizzled
    # sky noise cancels out in the ratio.
    diff = np.asarray(gaussian_filter(snr, sigma=1.0), dtype=np.float64) - np.asarray(
        gaussian_filter(snr, sigma=EMPTY_BG_SIGMA), dtype=np.float64
    )
    rad = radius_grid(len(snr))
    core = cover & (rad <= radius_px)
    if not np.any(core):
        return 1.0
    sky = diff[cover & (rad > SKY_RADIUS_PX)]
    sig = (
        MAD_TO_SIGMA * float(np.median(np.abs(sky - np.median(sky))))
        if sky.size >= MIN_SKY_PIX
        else 0.0
    )
    excess = float(np.max(diff[core]) - np.median(diff[cover]))
    excess *= WHITE_SMOOTH_SIGMA / max(sig, WHITE_DIFF_SIGMA)
    return float(
        np.clip(
            (EMPTY_EXCESS_HIGH - excess) / (EMPTY_EXCESS_HIGH - EMPTY_EXCESS_LOW),
            0.0,
            1.0,
        )
    )


def _scan_empty_core(
    snr: Floats,
    valid: Bools,
    *,
    radius_px: float,
    best: float,
    stop_below: float,
) -> float:
    for v, s in zip(valid, snr, strict=True):
        if not np.any(v):
            continue
        sc = _empty_core_score(np.where(v, s, 0.0), v, radius_px=radius_px)
        if sc < best:
            best = sc
            if best <= stop_below:
                return best
    return best


def _min_band_empty_score(
    band_snr: Floats,
    valid: Bools,
    *,
    core_radius_px: float = EMPTY_CORE_RADIUS_PX,
    extra_bands: tuple[AnyFloats, AnyFloats] | None = None,
    stop_below: float = 0.0,
) -> float:
    best = _scan_empty_core(
        band_snr, valid, radius_px=core_radius_px, best=1.0, stop_below=stop_below
    )
    if best <= stop_below or extra_bands is None:
        return best
    ef, ew = extra_bands
    ev = (ew > 0.0) & np.isfinite(ef)
    es = np.where(ev, ef * np.sqrt(np.maximum(ew, 0.0)), 0.0)
    # Wide/MIRI stamps sit on 0.09"/px (3x coarser than 0.03"/px NIRCam core).
    return _scan_empty_core(
        es, ev, radius_px=EMPTY_CORE_RADIUS_PX / 3.0, best=best, stop_below=stop_below
    )


def _spike_anisotropy(
    flux: AnyFloats,
    wht: AnyFloats,
    fwhm_px: float,
    *,
    core_radius_px: float = EMPTY_CORE_RADIUS_PX,
    extra_bands: tuple[AnyFloats, AnyFloats] | None = None,
) -> float:
    """Score in [0, 1] trails, mosaic edges, empty sky noise, and 6-spike stars."""
    # Occupancy is counted instead of flux, so one bright neighbour cannot fill a line
    # and a compact source with an empty annulus scores near 0.
    valid = (wht > 0.0) & np.isfinite(flux)
    cover = np.any(valid, axis=0)
    # A saturated core has zero weight in every band, so its S/N cannot be tested.
    if not np.all(cover[radius_grid(len(cover)) <= 2.0]):  # noqa: PLR2004 2-px core radius.
        return 1.0
    band_snr = np.where(
        valid, np.where(valid, flux, 0.0) * np.sqrt(np.where(valid, wht, 0.0)), -np.inf
    )
    snr = np.where(cover, np.max(band_snr, axis=0), 0.0)
    base_art = max(
        _mosaic_edge_score(cover),
        _min_band_empty_score(
            band_snr, valid, core_radius_px=core_radius_px, extra_bands=extra_bands
        ),
    )
    host = azimuthal_host_subtract(snr[None], cover[None].astype(np.float64))[0]
    inner = min(max(SPIKE_MIN_RADIUS_PX, SPIKE_FWHM_MULT * fwhm_px), SKY_RADIUS_PX)
    ring = cover & (radius_grid(len(snr)) > inner)
    if not np.any(ring):
        return base_art
    resid = snr - host
    resid -= float(np.median(resid[ring]))
    sigma = max(1.0, MAD_TO_SIGMA * float(np.median(np.abs(resid[ring]))))
    line_art = _peak_line_excess(ring & (resid > SPIKE_HIT_SIGMA * sigma), ring)
    spike_part = max(line_art, _hex_star_score(snr, resid, ring))
    # Suppress mild sub-threshold anisotropy from crowded neighbours or edge-on discs
    # while preserving mosaic-edge and empty-core penalties intact.
    return max(base_art, spike_part if spike_part >= SPIKE_FLAG_MIN else 0.0)


def _psf_matched_stack(flux: AnyFloats, wht: AnyFloats, fwhm_px: Floats) -> Floats:
    """Stack bands by inverse variance at one common PSF."""
    # Without the matching, the size of a point source would reveal its colour.
    num = np.zeros(flux.shape[1:], dtype=np.float64)
    den = np.zeros_like(num)
    for b_i, fwhm in enumerate(fwhm_px.tolist()):
        ok = (wht[b_i] > 0.0) & np.isfinite(flux[b_i])
        if not np.any(ok):
            continue
        sig = math.sqrt(max(MORPH_FWHM_PX**2 - fwhm**2, 0.0)) * FWHM_TO_SIGMA
        w_med = float(np.median(wht[b_i][ok]))
        band = np.where(ok, flux[b_i], 0.0).astype(np.float64)
        num += w_med * (
            np.asarray(gaussian_filter(band, sig), dtype=np.float64)
            if sig > 0.0
            else band
        )
        den += (
            w_med
            if bool(ok.all()) or sig <= 0.0
            else w_med
            * np.asarray(gaussian_filter(ok.astype(np.float64), sig), dtype=np.float64)
        )
    floor = 0.1 * float(np.max(den))
    return np.where(den > floor, num / np.maximum(den, 1e-30), 0.0)


def _central_segment(img: Floats) -> Bools:
    """Return the detected region touching the centre, or a 6-pixel disc without one."""
    rad = radius_grid(len(img))
    sky = img[rad > SKY_RADIUS_PX]
    sigma = MAD_TO_SIGMA * float(np.median(np.abs(sky - np.median(sky))))
    found = cast("tuple[Ints, int]", label(img > MORPH_SEG_SIGMA * sigma))
    labels = np.asarray(found[0], dtype=np.intp)
    mid = len(img) // 2
    hit = int(np.max(labels[mid - 1 : mid + 1, mid - 1 : mid + 1]))
    seg = labels == hit if hit > 0 else rad <= MORPH_FALLBACK_RADIUS_PX
    if int(np.sum(seg)) < MORPH_MIN_SEG_PIX:
        seg = rad <= MORPH_FALLBACK_RADIUS_PX
    return np.asarray(seg, dtype=np.bool_)


def _light_profile_stats(flux: Floats, rad: Floats) -> tuple[float, float, float]:
    """Return (log half-light radius, concentration, Gini) of the segment pixels."""
    order = np.argsort(rad)
    cum = np.cumsum(flux[order]) / np.sum(flux)
    at = np.minimum(np.searchsorted(cum, [0.2, 0.5, 0.8]), len(cum) - 1)
    r20, r50, r80 = (float(r) + 0.5 for r in rad[order][at])
    asc = np.sort(flux)
    n = len(asc)
    weights = 2.0 * np.arange(1, n + 1, dtype=np.float64) - n - 1.0
    gini = float(np.sum(weights * asc) / (np.sum(asc) * max(n - 1, 1)))
    return math.log(r50), 5.0 * math.log10(r80 / r20), gini


def _m20(flux: Floats, moment: Floats) -> float:
    """Return the log share of the second moment held by the brightest 20% of flux."""
    order = np.argsort(-flux)
    bright = np.cumsum(flux[order]) <= 0.2 * float(np.sum(flux))
    bright[0] = True
    share = float(np.sum(moment[order][bright])) / max(float(np.sum(moment)), 1e-12)
    return math.log10(max(share, 1e-6))


def _moment_stats(flux: Floats, ys: Floats, xs: Floats) -> tuple[float, float]:
    """Return (M20, ellipticity) about the flux centroid."""
    tot = float(np.sum(flux))
    dy, dx = ys - np.sum(flux * ys) / tot, xs - np.sum(flux * xs) / tot
    q_xy = float(np.sum(flux * dy * dx))
    second = np.array([
        [float(np.sum(flux * dy**2)), q_xy],
        [q_xy, float(np.sum(flux * dx**2))],
    ])
    lo, hi = (max(float(v), 0.0) for v in np.linalg.eigvalsh(second))
    ell = 1.0 - math.sqrt(lo / hi) if hi > 0.0 else 0.0
    return _m20(flux, flux * (dy**2 + dx**2)), ell


def _asymmetry(img: Floats, seg: Bools) -> float:
    """Return the 180-degree rotational asymmetry over the symmetrised segment."""
    both = seg | seg[::-1, ::-1]
    diff = float(np.sum(np.abs(img - img[::-1, ::-1])[both]))
    return diff / (2.0 * max(float(np.sum(np.abs(img[both]))), 1e-12))


def _morph_from_stack(img: Floats) -> Float32s:
    """Compute achromatic morphology from a sky-subtracted PSF-matched core stack."""
    rad = radius_grid(len(img))
    seg = _central_segment(img)
    pix = np.maximum(img[seg], 0.0)
    if float(np.sum(pix)) <= 0.0:
        return np.zeros(6, dtype=np.float32)
    log_r, conc, gini = _light_profile_stats(pix, rad[seg])
    ys, xs = np.nonzero(seg)
    m20, ell = _moment_stats(pix, ys.astype(np.float64), xs.astype(np.float64))
    return np.array(
        [log_r, conc, _asymmetry(img, seg), gini, m20, ell], dtype=np.float32
    )


def _sample_u_obs_and_phot(
    sample: dict[str, torch.Tensor],
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float32]]
]:
    """Return strictly instrumental covariates and core-aperture photometry."""
    # Source brightness and compactness are excluded from the covariates. Matching
    # cohorts on them would hide little red dots and brown dwarfs among their own kind.
    flux, wht, m_opt = (
        sample["flux"].numpy(),
        sample["wht"].numpy(),
        sample["m_opt"].numpy(),
    )
    lam_log, fwhm_log = m_opt[:, 0], m_opt[:, 2]
    # The depth in m_opt[:, 4] still clips below 0.025 nJy per pixel, so the
    # weights supply the log sky sigma instead.
    seen = [w[w > 0.0] for w in wht]
    depths = [-0.5 * math.log(float(np.median(v))) for v in seen if v.size]
    # Scale weights back into MJy/sr so log1p stays logarithmic on shallow bands.
    w_scale = MJY_SR_TO_NJY_PIX**2
    band_wht_std = float(
        np.mean([np.std(np.log1p(np.maximum(w, 0.0) * w_scale)) for w in wht])
    )
    core = _core_bands(sample)
    u = np.array(
        [
            float(np.median(depths)) if depths else 0.0,
            band_wht_std,
            float(np.mean((wht > 0.0) & np.isfinite(flux))),
            float(np.min(fwhm_log)),
            float(np.max(fwhm_log)),
            float(np.min(lam_log)),
            float(np.max(lam_log)),
            # Count distinct filters so LW wide copies don't double columns 7 or 8.
            float(len(np.unique(np.round(lam_log, 4)))),
            float(np.sum(m_opt[core, 1] < MEDIUM_BAND_LOG_BW)),
            float(np.any(lam_log > math.log(5.0 / 2.0))),
            float(np.median(m_opt[:, 3])),
        ],
        dtype=np.float64,
    )
    return u, _compute_phot_bins(flux[core], wht[core], lam_log[core])


def _core_effective_fwhm_px(sample: Sample, core: Ints) -> Floats:
    """Return drizzle-broadened PSF widths for core bands, matching photometry."""
    meta = np.exp(sample["m_opt"].numpy()[:, :3].astype(np.float64))
    src_t = sample.get("src_pix_arcsec")
    src_arr = src_t.numpy().astype(np.float64) if src_t is not None else None
    out = meta[core, 2].copy()
    for pos, b_i in enumerate(core.tolist()):
        src_pix = (
            float(src_arr[b_i]) if src_arr is not None and b_i < len(src_arr) else 0.0
        )
        near = np.flatnonzero(
            np.isclose(PHOT_LAM_UM, 2.0 * meta[b_i, 0], atol=1e-3) & ~PHOT_WIDE
        )
        if len(near) > 0:
            out[pos] = _effective_band_fwhm_px(
                int(near[0]),
                stored_fwhm_px=float(out[pos]),
                wide=False,
                src_pix=src_pix,
            )
    return np.asarray(out, dtype=np.float64)


def _core_psf_stack(sample: Sample) -> Floats | None:
    """Return sky-subtracted PSF-matched core stack, or None if no core bands exist."""
    core = _core_bands(sample)
    if len(core) == 0:
        return None
    flux, wht = sample["flux"].numpy()[core], sample["wht"].numpy()[core]
    img = _psf_matched_stack(flux, wht, _core_effective_fwhm_px(sample, core))
    rad = radius_grid(len(img))
    img -= float(np.median(img[rad > SKY_RADIUS_PX]))
    return img


def _compact_from_stack(img: Floats | None) -> float:
    if img is None:
        return 0.0
    rad = radius_grid(len(img))
    f_out = float(np.sum(np.maximum(img[rad <= COMPACT_OUTER_PX], 0.0)))
    if f_out <= 0.0:
        return 0.0
    f_in = float(np.sum(np.maximum(img[rad <= COMPACT_INNER_PX], 0.0)))
    return float(np.clip(f_in / f_out, 0.0, 2.0))


def _sample_structure(
    sample: Sample, *, core_stack: Floats | None
) -> tuple[Float32s, float]:
    """Return (achromatic morphology, outer-annulus spike score) for one object."""
    flux, wht = sample["flux"].numpy(), sample["wht"].numpy()
    fwhm = np.exp(sample["m_opt"].numpy()[:, 2].astype(np.float64))
    core = _core_bands(sample)
    morph = (
        _morph_from_stack(core_stack)
        if core_stack is not None
        else np.zeros(6, dtype=np.float32)
    )
    wide = np.flatnonzero(sample["stream_id"].numpy() >= NUM_CORE_STREAMS)
    # MIRI-only objects have no core stamps, so the wide ones stand in. When both
    # exist, pass wide/MIRI stamps to the empty-core check so NIRCam-dark MIRI
    # detections are not penalised as empty sky.
    use = core if len(core) > 0 else np.arange(len(flux), dtype=np.intp)
    core_r = EMPTY_CORE_RADIUS_PX if len(core) > 0 else EMPTY_CORE_RADIUS_PX / 3.0
    extra = (flux[wide], wht[wide]) if len(core) > 0 and len(wide) > 0 else None
    return morph, _spike_anisotropy(
        flux[use],
        wht[use],
        float(np.max(fwhm[use])),
        core_radius_px=core_r,
        extra_bands=extra,
    )


def _phot_pixel_scales(col: int, *, wide: bool, src_pix: float) -> tuple[float, float]:
    eff_src = (
        src_pix
        if math.isfinite(src_pix) and src_pix > 0.0
        else float(PHOT_MOSAIC_PIX[col])
    )
    return eff_src, STREAM_WIDE_PIX if wide else STREAM_LW_PIX


def _phot_noise_scale(col: int, *, wide: bool, src_pix: float) -> float:
    eff_src, dst_pix = _phot_pixel_scales(col, wide=wide, src_pix=src_pix)
    return drizzle_noise_scale(
        PHOT_BANDS[col].native_pix_arcsec, eff_src
    ) * shared_pixel_scale(dst_pix / eff_src)


def _effective_band_fwhm_px(
    col: int, *, stored_fwhm_px: float, wide: bool, src_pix: float
) -> float:
    eff_src, dst_pix = _phot_pixel_scales(col, wide=wide, src_pix=src_pix)
    beam = float(PHOT_BEAM_PX[col])
    eff_px = effective_mosaic_fwhm_arcsec(PHOT_BANDS[col], eff_src) / dst_pix
    return min(max(stored_fwhm_px, eff_px), 0.95 * beam)


def _band_photometry(sample: Sample) -> Float32s:
    """Return (band, 2) matched-beam flux and error in nJy/pix, with NaN if unseen."""
    flux, wht = sample["flux"].numpy(), sample["wht"].numpy()
    meta = np.exp(sample["m_opt"].numpy()[:, :3].astype(np.float64))
    src_t = sample.get("src_pix_arcsec")
    src_arr = src_t.numpy().astype(np.float64) if src_t is not None else None
    out = np.full((len(PHOT_BANDS), 2), np.nan, dtype=np.float32)
    for b_i, stream in enumerate(sample["stream_id"].tolist()):
        wide = stream >= NUM_CORE_STREAMS
        src_pix = (
            float(src_arr[b_i]) if src_arr is not None and b_i < len(src_arr) else 0.0
        )
        near = np.isclose(PHOT_LAM_UM, 2.0 * meta[b_i, 0], atol=1e-3)
        for col in np.flatnonzero(near & (wide == PHOT_WIDE)).tolist():
            val, err = beam_matched_flux(
                flux[b_i].astype(np.float64),
                wht[b_i].astype(np.float64),
                fwhm_px=_effective_band_fwhm_px(
                    col, stored_fwhm_px=float(meta[b_i, 2]), wide=wide, src_pix=src_pix
                ),
                beam_px=float(PHOT_BEAM_PX[col]),
                sky_radius_px=SKY_RADIUS_PX,
            )
            out[col] = val, err * _phot_noise_scale(col, wide=wide, src_pix=src_pix)
    return out


def _stream_sky_autocorr(
    stamps: list[tuple[Float32s, Float32s]],
) -> tuple[Floats, float]:
    """Measure 9x9 sky autocorrelation and noise amplitude alpha from stamp borders."""
    picked = (
        [
            stamps[i]
            for i in sorted(
                np.random
                .default_rng(SHARD_SHUFFLE_SEED)
                .choice(len(stamps), size=SKY_MAX_STAMPS, replace=False)
                .tolist()
            )
        ]
        if len(stamps) > SKY_MAX_STAMPS
        else stamps
    )
    side = max(1, math.ceil(math.sqrt(len(picked))))
    mos_f = np.zeros((side * SKY_STAMP_PITCH, side * SKY_STAMP_PITCH), dtype=np.float32)
    mos_w = np.zeros_like(mos_f)
    sky = radius_grid(STAMP_PX) > SKY_RADIUS_PX
    for i, (f_i, w_i) in enumerate(picked):
        ok = sky & (w_i > 0.0) & np.isfinite(f_i)
        if not ok.any():
            continue
        y0, x0 = (SKY_STAMP_PITCH * v for v in divmod(i, side))
        # Remove per-stamp border pedestals so alpha reflects pixel noise, not offsets.
        mos_f[y0 : y0 + STAMP_PX, x0 : x0 + STAMP_PX] = np.where(
            ok, f_i - float(np.median(f_i[ok])), 0.0
        )
        mos_w[y0 : y0 + STAMP_PX, x0 : x0 + STAMP_PX] = np.where(ok, w_i, 0.0)
    # Store the raw empirical kernel so variance calibration stays exact. Residuals
    # applies the Bartlett taper only when estimating the prewhitening PSD.
    _, alpha, rk_raw = calibrate_sky_noise(mos_f, mos_w)
    return rk_raw.astype(np.float64), float(alpha)


def _measure_sky_autocorr(samples: list[Sample]) -> tuple[Floats, Floats]:
    """Return ((2, 9, 9) autocorr, (2,) alpha) for the SW and LW core streams."""
    # The streams stay separate because LW detectors are resampled from 0.063 arcsec
    # and have far stronger pixel correlations.
    by_stream: tuple[list[tuple[Float32s, Float32s]], ...] = ([], [])
    for samp in samples:
        for b_i in _core_bands(samp).tolist():
            by_stream[int(samp["stream_id"][b_i])].append((
                samp["flux"][b_i].numpy(),
                samp["wht"][b_i].numpy(),
            ))
    got = [_stream_sky_autocorr(stamps) for stamps in by_stream]
    return (
        np.stack([rk for rk, _ in got]),
        np.array([alpha for _, alpha in got], dtype=np.float64),
    )


def _rank_core_bands(sample: Sample, *, max_bands: int = E3C_MAX_BANDS) -> Ints:
    """Return up to `max_bands` core bands in descending order of central 8x8 S/N."""
    core = _core_bands(sample)
    f_c = sample["flux"].numpy()[core][:, 28:36, 28:36]
    w_c = np.maximum(sample["wht"].numpy()[core][:, 28:36, 28:36], 0.0)
    noise = np.sqrt(np.maximum(np.sum(w_c, axis=(1, 2)), 1e-12))
    snr = np.abs(np.sum(f_c * w_c, axis=(1, 2))) / noise
    return np.asarray(core[np.argsort(-snr, kind="stable")[:max_bands]], np.intp)


def _beam_chromatic_excess(band_phot: AnyFloats) -> float:
    """Return centred chromatic excess from beam-matched core NIRCam photometry."""
    sed = np.asarray(band_phot[: len(SED_BANDS)], dtype=np.float64)
    ok = np.isfinite(sed[:, 0]) & np.isfinite(sed[:, 1]) & (sed[:, 1] > 0.0)
    if int(np.sum(ok)) < MIN_SED_BANDS:
        return 0.0
    err = sed[ok, 1]
    s_pt = (sed[ok, 0] / err)[:, None, None]
    gain = (1.0 / err)[:, None, None]
    return float(abs(chromatic_excess(s_pt, gain, np.log(SED_LAM_UM[ok]))[0, 0]))


def _scale_wht_by_alpha(
    wht: Float32s, streams: Ints, sky_alpha: Floats | None
) -> Float32s:
    if sky_alpha is None:
        return wht
    scale = np.asarray(sky_alpha, dtype=np.float64)[streams][:, None, None]
    return np.asarray(wht / np.maximum(scale, 1e-3) ** 2, dtype=wht.dtype)


def _center_het_host(flux: AnyFloats, host: AnyFloats, wht: AnyFloats) -> Floats:
    """Remove per-band outer-sky DC bias between the U-Net host and flux."""
    out = np.asarray(host, dtype=np.float64).copy()
    sky = radius_grid(out.shape[-1]) > SKY_RADIUS_PX
    for i in range(len(out)):
        ok = sky & (wht[i] > 0.0) & np.isfinite(flux[i]) & np.isfinite(out[i])
        if int(np.sum(ok)) >= HET_SKY_MIN_PIX:
            out[i] += float(np.median(flux[i, ok] - out[i, ok]))
    return out


def _has_core_flux(flux: AnyFloats, wht: AnyFloats) -> bool:
    valid_c = (wht > 0.0) & np.isfinite(flux)
    safe_f = np.where(valid_c, flux, 0.0)
    safe_w = np.where(valid_c, wht, 0.0)
    band_snr = np.where(valid_c, safe_f * np.sqrt(safe_w), -np.inf)
    return (
        _min_band_empty_score(
            band_snr,
            valid_c,
            core_radius_px=E3C_CHROM_INNER_PX,
            stop_below=ARC_CORE_EMPTY_MAX - 1e-6,
        )
        < ARC_CORE_EMPTY_MAX
    )


def _clean_beam_chrom(
    bp: AnyFloats,
    maps: dict[str, Float32s],
    *,
    lam_um: Floats,
    fwhm: Floats,
) -> float:
    """Drop bands with a central 5x5 CR flag before computing beam chromatic excess."""
    bp_clean = np.array(bp, dtype=np.float64, copy=True)
    psf_ok, _ = resolve_psf_ok_mask(maps, fwhm_px=fwhm)
    psf_ok_c = psf_ok[:, 30:35, 30:35]
    for b_i, lam_b in enumerate(lam_um.tolist()):
        if not bool(np.all(psf_ok_c[b_i])):
            hit = np.isclose(SED_LAM_UM, lam_b, atol=1e-3)
            bp_clean[: len(SED_BANDS)][hit] = np.nan
    return _beam_chromatic_excess(bp_clean)


def _summarize_e3c_legacy(
    maps: dict[str, Float32s],
    flux: AnyFloats,
    wht: AnyFloats,
    *,
    bp: AnyFloats,
) -> Float32s:
    rad = radius_grid(STAMP_PX)
    near = rad <= E3C_TARGET_RADIUS_PX
    off_chrom = float(
        np.max(np.abs(maps["s_chrom"][near & (rad >= E3C_CHROM_INNER_PX)]))
    )
    arc_gated = gate_arc_map(
        np.asarray(maps["s_arc"], dtype=np.float64),
        np.asarray(maps["s_arc_iso"], dtype=np.float64),
        iso_ratio=ARC_ISO_RATIO,
        pt_mask_size=ARC_PT_MASK_SIZE,
    )
    arc_in = float(np.max(arc_gated[:, near]))
    arc_all = float(np.max(arc_gated))
    arc_peak = arc_all if arc_all > arc_in and _has_core_flux(flux, wht) else arc_in
    return np.array(
        [
            float(np.max(np.abs(maps["s_pt"][:, near]))),
            arc_peak,
            float(np.max(maps["z_chi2"][:, near])),
            max(off_chrom, _beam_chromatic_excess(bp)),
        ],
        dtype=np.float32,
    )


def _score_e3c_from_core_arrays(  # noqa: PLR0913 Pure-NumPy E3C worker entry point.
    flux: Float32s,
    wht: Float32s,
    streams: Ints,
    *,
    fwhm: Floats,
    lam_um: Floats,
    band_phot: AnyFloats,
    autocorr_9x9: Floats | None = None,
    host: tuple[AnyFloats, AnyFloats] | None = None,
    sky_alpha: Floats | None = None,
    e3c_v7: bool = False,
) -> Float32s:
    """Compute 4-D legacy or 5-D v7 E3C scores strictly from NumPy arrays."""
    if len(flux) == 0:
        return np.zeros(E3C_NUM_COLS if e3c_v7 else 4, dtype=np.float32)
    if host is not None and (
        host[0].shape != flux.shape or host[1].shape != flux.shape
    ):
        msg = (
            f"Expected host arrays of shape {flux.shape}, "
            f"got {host[0].shape} and {host[1].shape}."
        )
        raise ValueError(msg)
    wht_s = _scale_wht_by_alpha(wht, streams, sky_alpha)
    rk = (
        identity_autocorr().astype(np.float64) if autocorr_9x9 is None else autocorr_9x9
    )
    if rk.ndim == 3:  # noqa: PLR2004 A 3D stack holds one kernel per stream.
        rk = rk[streams]
    maps = whitened_localization_maps(
        flux,
        azimuthal_host_subtract(flux, wht_s)
        if host is None
        else _center_het_host(flux, host[0], wht_s),
        wht_s,
        ctx=LocalizationContext(
            autocorr_9x9=rk,
            fwhm_px=np.clip(fwhm, E3C_FWHM_MIN_PX, E3C_FWHM_MAX_PX),
            var_epi=None if host is None else host[1],
            lam_um=lam_um if e3c_v7 else None,
            curved_arcs=e3c_v7,
            support_fwhm_px=fwhm if e3c_v7 else None,
        ),
    )
    if not e3c_v7:
        return _summarize_e3c_legacy(maps, flux, wht_s, bp=band_phot)
    rad = radius_grid(STAMP_PX)
    return summarize_e3c_v7(
        maps,
        near_mask=rad <= E3C_TARGET_RADIUS_PX,
        chrom_inner_mask=rad >= E3C_CHROM_INNER_PX,
        arc_iso_ratio=ARC_ISO_RATIO,
        arc_pt_mask_size=ARC_PT_MASK_SIZE,
        has_core=lambda: _has_core_flux(flux, wht_s),
        beam_chrom=_clean_beam_chrom(band_phot, maps, lam_um=lam_um, fwhm=fwhm),
        fwhm_px=fwhm,
    )


def _quick_e3c_max_scores(  # noqa: PLR0913 Explicit E3C scoring options.
    sample: dict[str, torch.Tensor],
    autocorr_9x9: Floats | None = None,
    *,
    band_phot: AnyFloats | None = None,
    host: tuple[AnyFloats, AnyFloats] | None = None,
    sky_alpha: Floats | None = None,
    e3c_v7: bool = False,
) -> Float32s:
    """Return peak 4-D legacy or 5-D v7 CR-proof E3C localisation scores.

    Only `s_arc` searches the whole stamp, because lensed arcs can have wide radii.

    Raises:
        ValueError: If `host` arrays do not match the selected core flux shape.
    """
    sel = _rank_core_bands(
        sample, max_bands=E3C_MAX_BANDS_V7 if e3c_v7 else E3C_MAX_BANDS
    )
    if len(sel) == 0:
        return np.zeros(E3C_NUM_COLS if e3c_v7 else 4, dtype=np.float32)
    bp = _band_photometry(sample) if band_phot is None else band_phot
    return _score_e3c_from_core_arrays(
        sample["flux"].numpy()[sel],
        sample["wht"].numpy()[sel],
        sample["stream_id"].numpy()[sel],
        fwhm=_core_effective_fwhm_px(sample, sel),
        lam_um=2.0 * np.exp(sample["m_opt"].numpy()[sel, 0].astype(np.float64)),
        band_phot=bp,
        autocorr_9x9=autocorr_9x9,
        host=host,
        sky_alpha=sky_alpha,
        e3c_v7=e3c_v7,
    )


def _check_backbone_provenance(
    e2_state: dict[str, Any], e2_ckpt: Path, backbone_ckpt: Path
) -> None:
    want = str(e2_state.get("backbone_sha256", "unknown"))
    if want == "unknown":
        sys.stderr.write(f"[e4] {e2_ckpt} records no backbone_sha256 to verify.\n")
        return
    got = file_sha256(backbone_ckpt)
    if got != want:
        msg = f"{e2_ckpt} was aligned on backbone {want}, but {backbone_ckpt} is {got}."
        raise ValueError(msg)


def _maybe_compile_backbone(
    model: JWSTFoundationBackbone, dev: torch.device, *, compile_blocks: bool
) -> None:
    if (
        compile_blocks
        and dev.type == "cuda"
        and sys.platform.startswith("linux")
        and os.environ.get("JWST_NO_COMPILE") != "1"
    ):
        model.compile_blocks(include_heads=False, dynamic=True)


def _load_backbone_and_readout(
    preset: str,
    backbone_ckpt: Path,
    *,
    e2_ckpt: Path | None,
    dev: torch.device,
    compile_blocks: bool = False,
) -> tuple[JWSTFoundationBackbone, FrozenInlineSpectralReadout | None]:
    model = JWSTFoundationBackbone(BACKBONE_PRESETS[preset])
    load_backbone_checkpoint(model, backbone_ckpt, preset=preset)
    # Inference never runs the SSL decoder or JEPA predictor; strip before GPU move.
    del model.decoder
    del model.jepa_predictor
    model.eval().requires_grad_(requires_grad=False)
    if dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        # Cast blocks to BF16 on CPU before .to(dev) to avoid a 2 GiB FP32 VRAM spike.
        for mod in model.blocks.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.to(dtype=torch.bfloat16)
    model = model.to(dev)
    _maybe_compile_backbone(model, dev, compile_blocks=compile_blocks)
    if e2_ckpt is None:
        return model, None
    if not e2_ckpt.exists():
        msg = f"Engine 2 checkpoint does not exist: {e2_ckpt}"
        raise FileNotFoundError(msg)
    st2 = torch.load(e2_ckpt, map_location="cpu", weights_only=True)
    _check_backbone_provenance(st2, e2_ckpt, backbone_ckpt)
    sp_preset = str(st2.get("spectral_preset", "omni_12m"))
    readout = FrozenInlineSpectralReadout(
        model.cfg.embed_dim,
        out_dim=SPECTRAL_PRESETS[sp_preset].out_dim,
        num_layers=len(model.cfg.readout_layers),
    ).to(dev)
    readout.load_state_dict(st2["readout"])
    want_r = str(st2.get("readout_sha256", ""))
    if want_r:
        got_r = readout_sha256(readout.state_dict())
        if got_r != want_r:
            msg = (
                f"{e2_ckpt} readout weights hash {got_r} does not match "
                f"recorded {want_r}."
            )
            raise ValueError(msg)
    return model, readout.eval().requires_grad_(requires_grad=False)


def _active_core_patches(
    packed: PackedBandInputs, *, patch_size: int = 8
) -> torch.Tensor:
    """Return (B, 2, G*G) core patches holding signal above 5 sigma in any band."""
    g = STAMP_PX // patch_size
    valid = (packed.wht_cal > 0.0) & torch.isfinite(packed.flux_ref)
    wht = torch.where(valid, packed.wht_cal, 0.0).float()
    signal = torch.where(valid, packed.flux_ref, 0.0).float() * wht
    slot = packed.batch_idx * 3 + packed.stream_id
    active = active_stream_patches(
        signal,
        wht,
        slot,
        shape_spec=(packed.batch_size, packed.batch_size * 3, g, patch_size),
        snr_thresh=PATCH_ACTIVE_SNR,
    )
    return active.view(packed.batch_size, 3, -1)[:, :NUM_CORE_STREAMS]


def _patch_outliers(
    patches: torch.Tensor, active: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (peak cosine deviation, mean top-3 outlier embedding) per object."""
    # Each stream has its own median patch, because the stream embedding alone would
    # otherwise separate every SW patch from every LW patch.
    unit = F.normalize(patches.float(), dim=-1)
    masked = torch.where(active.unsqueeze(-1), unit, float("nan"))
    med = torch.nan_to_num(torch.nanmedian(masked, dim=2, keepdim=True).values)
    dist = 1.0 - (unit * F.normalize(med, dim=-1)).sum(dim=-1)
    ranked = torch.where(active, dist.clamp(min=0.0), -1.0).flatten(1)
    top_d, top_i = torch.topk(ranked, k=PATCH_TOP_K, dim=1)
    keep = (top_d >= 0.0).float().unsqueeze(-1)
    idx = top_i.unsqueeze(-1).expand(-1, -1, unit.shape[-1])
    picked = torch.gather(unit.flatten(1, 2), 1, idx)
    mean = (picked * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
    return top_d[:, 0].clamp(min=0.0), mean


def _run_backbone(
    models: Models, packed: PackedBandInputs
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Return (final tokens, readout layers, token validity, spectral readout)."""
    backbone, readout = models
    dev = packed.flux_ref.device
    with bf16_autocast(dev):
        toks, r_dict, pad_valid = backbone.forward_tokens(packed, spatial_mask=None)
        layers = [r_dict[li] for li in backbone.cfg.readout_layers]
        z_spec = (
            readout(layers, pad_valid).float()
            if readout is not None
            else torch.zeros((packed.batch_size, 0), device=dev)
        )
    return toks, layers, pad_valid, z_spec


def _token_pooled_readout(
    toks: torch.Tensor,
    pad_valid: torch.Tensor,
    active_core: torch.Tensor,
    *,
    n_core: int,
    band_sl: slice,
) -> torch.Tensor:
    """Pool active core spatial tokens and valid band tokens (no CLS token)."""
    core_end = NUM_CORE_STREAMS * n_core
    core_ok = (active_core.flatten(1) & pad_valid[:, :core_end]).float().unsqueeze(-1)
    core_fallback = pad_valid[:, :core_end].float().unsqueeze(-1)
    use_core = torch.where(
        core_ok.sum(dim=1, keepdim=True) > 0.0, core_ok, core_fallback
    )
    z_sp = (toks[:, :core_end].float() * use_core).sum(dim=1) / use_core.sum(
        dim=1
    ).clamp(min=1.0)
    b_ok = pad_valid[:, band_sl].float().unsqueeze(-1)
    z_bd = (toks[:, band_sl].float() * b_ok).sum(dim=1) / b_ok.sum(dim=1).clamp(min=1.0)
    has_b = (b_ok.sum(dim=1) > 0.0).float()
    return 0.5 * (z_sp + z_bd) * has_b + z_sp * (1.0 - has_b)


def _main_and_layer_readouts(
    toks: torch.Tensor,
    layers: list[torch.Tensor],
    *,
    pad_valid: torch.Tensor,
    active: torch.Tensor,
    cfg: BackboneConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    band = slice(cfg.cls_idx - cfg.num_band_tokens, cfg.cls_idx)
    if cfg.stem_version == "v7":
        z_main = _token_pooled_readout(
            toks, pad_valid, active, n_core=cfg.n_core_tokens, band_sl=band
        )
        unit_layers = [
            F.normalize(
                _token_pooled_readout(
                    h, pad_valid, active, n_core=cfg.n_core_tokens, band_sl=band
                ),
                dim=-1,
            )
            for h in layers
        ]
        return z_main, torch.stack(unit_layers).mean(dim=0)
    z_main = toks[:, cfg.cls_idx].float()
    unit_layers = [F.normalize(h[:, cfg.cls_idx].float(), dim=-1) for h in layers]
    return z_main, torch.stack(unit_layers).mean(dim=0)


def _embed_view(
    models: Models,
    packed: PackedBandInputs,
    *,
    paired_heads: tuple[Any, ...] = (),
    active: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Embed one orientation, with keys that match `ExtractedArchive` fields."""
    toks, layers, pad_valid, z_spec = _run_backbone(models, packed)
    cfg = models[0].cfg
    peak, z_patch = _patch_outliers(
        toks[:, : NUM_CORE_STREAMS * cfg.n_core_tokens].reshape(
            packed.batch_size, NUM_CORE_STREAMS, cfg.n_core_tokens, -1
        ),
        active,
    )
    band = slice(cfg.cls_idx - cfg.num_band_tokens, cfg.cls_idx)
    band_ok = pad_valid[:, band].float().unsqueeze(-1)
    z_main, z_layers = _main_and_layer_readouts(
        toks, layers, pad_valid=pad_valid, active=active, cfg=cfg
    )
    return {
        "z_cls": z_main,
        "z_spec": z_spec,
        "z_layers": z_layers,
        "z_band": (toks[:, band].float() * band_ok).sum(dim=1)
        / band_ok.sum(dim=1).clamp(min=1.0),
        "z_patch": z_patch,
        "patch_peak": peak,
        **(
            {
                "paired_logit": torch.stack(
                    [
                        h(toks[:, : cfg.cls_idx], pad_valid[:, : cfg.cls_idx]).float()
                        for h in paired_heads
                    ],
                    dim=0,
                ).mean(dim=0)
            }
            if paired_heads
            else {}
        ),
    }


@torch.inference_mode()
def _embed_batch_c4(
    models: Models,
    samples: list[Sample],
    dev: torch.device,
    *,
    tta_views: int = NUM_C4_VIEWS,
    paired_heads: tuple[Any, ...] = (),
) -> dict[str, Float32s]:
    """Average every embedding over C4 (4) or full dihedral D4 (8) symmetries."""
    if tta_views not in ALLOWED_TTA_VIEWS:
        msg = f"tta_views must be one of {sorted(ALLOWED_TTA_VIEWS)}, got {tta_views}."
        raise ValueError(msg)
    base = move_packed(collate_packed(samples), dev)
    cfg = models[0].cfg
    g = cfg.core_grid_side
    active_0 = _active_core_patches(base, patch_size=cfg.patch_size_core).reshape(
        base.batch_size, NUM_CORE_STREAMS, g, g
    )
    views: list[dict[str, torch.Tensor]] = []
    for k in range(tta_views):
        packed_k = (
            base
            if k == 0
            else replace(
                base,
                flux_ref=apply_d4_transform(base.flux_ref, k),
                wht_cal=apply_d4_transform(base.wht_cal, k),
            )
        )
        act_k = (
            active_0.flatten(2)
            if k == 0
            else apply_d4_transform(active_0, k).flatten(2)
        )
        views.append(
            _embed_view(models, packed_k, paired_heads=paired_heads, active=act_k)
        )
    return {
        key: np.asarray(
            torch
            .nan_to_num(
                torch.nanmean(torch.stack([v[key] for v in views]), dim=0), nan=0.0
            )
            .cpu()
            .numpy(),
            dtype=np.float32,
        )
        for key in views[0]
    }


def _read_tar_records(
    tar_path: Path, *, threaded: bool = True
) -> list[tuple[str, float, float, Sample]]:
    raw_items = [raw for _, raw in iter_tar_npz(tar_path)]
    if not threaded or len(raw_items) < 64:  # noqa: PLR2004 Small shards unpack sequentially.
        return [unpack_sample_with_meta(raw, d4_k=0) for raw in raw_items]
    n_w = min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=n_w) as pool:
        return list(pool.map(unpack_sample_with_meta, raw_items))


def _empty_archive(embed_dim: int) -> ExtractedArchive:
    z_none = np.zeros((0, embed_dim), dtype=np.float32)
    return ExtractedArchive(
        sample_ids=[],
        field_names=[],
        ra_deg=np.zeros(0, dtype=np.float64),
        dec_deg=np.zeros(0, dtype=np.float64),
        z_cls=z_none,
        z_spec=np.zeros((0, 0), dtype=np.float32),
        u_obs=np.zeros((0, NUISANCE_DIM), dtype=np.float64),
        e3c_scores=np.zeros((0, 4), dtype=np.float32),
        phot_vec=np.zeros((0, 4), dtype=np.float32),
    )


def _field_e3c_scores(
    fields: list[str],
    samples: list[Sample],
    *,
    field_autocorr: dict[str, tuple[Floats, Floats]],
    band_phot: Float32s,
    e3c_v7: bool = False,
) -> Float32s:
    """Score E3C using parent-field sky autocorrelation kernels and noise alpha."""
    for name in sorted(set(fields)):
        if name not in field_autocorr:
            msg = (
                f"No non-gold stamps found to measure sky autocorrelation "
                f"for field {name!r}."
            )
            raise ValueError(msg)
    return np.stack([
        _quick_e3c_max_scores(
            s,
            field_autocorr[f][0],
            band_phot=bp,
            sky_alpha=field_autocorr[f][1],
            e3c_v7=e3c_v7,
        )
        for f, s, bp in zip(fields, samples, band_phot, strict=True)
    ])


def _extract_phys_records(
    rows: list[tuple[str, float, float, Sample]],
    *,
    field_autocorr: dict[str, tuple[Floats, Floats]] | None,
    e3c_v7: bool,
) -> dict[str, Any]:
    sample_ids = [r[0] for r in rows]
    samples = [r[3] for r in rows]
    # Rank gold recuts against their full parent field.
    fields = [_field_from_sample_id(sid) for sid in sample_ids]
    band_phot = np.stack([_band_photometry(s) for s in samples])
    e3c_dim = E3C_NUM_COLS if e3c_v7 else 4
    e3c_scores = (
        _field_e3c_scores(
            fields,
            samples,
            field_autocorr=field_autocorr,
            band_phot=band_phot,
            e3c_v7=e3c_v7,
        )
        if field_autocorr is not None
        else np.zeros((len(rows), e3c_dim), dtype=np.float32)
    )
    cov = [_sample_u_obs_and_phot(s) for s in samples]
    stacks = [_core_psf_stack(s) for s in samples]
    structure = [
        _sample_structure(s, core_stack=st)
        for s, st in zip(samples, stacks, strict=True)
    ]
    return {
        "sample_ids": sample_ids,
        "field_names": fields,
        "ra_deg": np.array([r[1] for r in rows], dtype=np.float64),
        "dec_deg": np.array([r[2] for r in rows], dtype=np.float64),
        "u_obs": np.stack([c[0] for c in cov]),
        "e3c_scores": e3c_scores,
        "phot_vec": np.stack([c[1] for c in cov]),
        "achrom_morph": np.stack([m for m, _ in structure]),
        "spike": np.array([v for _, v in structure], dtype=np.float32),
        "band_phot": band_phot,
        "compact_ratio": np.array(
            [_compact_from_stack(st) for st in stacks], dtype=np.float32
        ),
    }


def _extract_phys_shard(
    tar_path: Path,
    *,
    field_autocorr: dict[str, tuple[Floats, Floats]] | None = None,
    e3c_v7: bool = False,
    threaded: bool = True,
) -> ExtractedArchive:
    rows = _read_tar_records(tar_path, threaded=threaded)
    if not rows:
        return _empty_archive(0)
    phys = _extract_phys_records(rows, field_autocorr=field_autocorr, e3c_v7=e3c_v7)
    n = len(rows)
    return ExtractedArchive(
        z_cls=np.zeros((n, 0), dtype=np.float32),
        z_spec=np.zeros((n, 0), dtype=np.float32),
        **phys,
    )


def _extract_shard(  # noqa: PLR0913 Explicit extraction options.
    tar_path: Path,
    models: Models,
    *,
    field_autocorr: dict[str, tuple[Floats, Floats]] | None = None,
    tta_views: int = NUM_C4_VIEWS,
    e3c_v7: bool = False,
    phys_part: ExtractedArchive | None = None,
    paired_heads: tuple[Any, ...] = (),
) -> ExtractedArchive:
    rows = _read_tar_records(tar_path)
    if not rows:
        return _empty_archive(models[0].cfg.embed_dim)
    dev = next(models[0].parameters()).device
    samples = [r[3] for r in rows]
    chunks = [
        _embed_batch_c4(
            models,
            samples[st : st + INFER_BATCH_SIZE],
            dev,
            tta_views=tta_views,
            paired_heads=paired_heads,
        )
        for st in range(0, len(samples), INFER_BATCH_SIZE)
    ]
    emb = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}
    emb_fields: dict[str, Any] = {
        "z_cls": emb["z_cls"],
        "z_spec": emb["z_spec"],
        # Half precision halves host RAM for large reference archives.
        "z_layers": emb["z_layers"].astype(np.float16),
        "z_band": emb["z_band"].astype(np.float16),
        "z_patch": emb["z_patch"].astype(np.float16),
        "patch_peak": emb["patch_peak"],
        "paired_logit": emb.get("paired_logit"),
    }
    if phys_part is not None and phys_part.sample_ids == [r[0] for r in rows]:
        return replace(phys_part, **emb_fields)
    phys = _extract_phys_records(rows, field_autocorr=field_autocorr, e3c_v7=e3c_v7)
    return ExtractedArchive(**emb_fields, **phys)


def _archive_arrays(arch: ExtractedArchive) -> dict[str, Any]:
    return {
        name: getattr(arch, name)
        for name in ARCHIVE_ARRAYS
        if getattr(arch, name) is not None
    }


def _save_archive(arch: ExtractedArchive, dst: Path) -> None:
    """Write atomically, so an interrupted Colab run never leaves half a shard."""
    payload: dict[str, Any] = {
        "sample_ids": np.array(arch.sample_ids, dtype=np.str_),
        "field_names": np.array(arch.field_names, dtype=np.str_),
        **_archive_arrays(arch),
    }
    with written(dst) as tmp, tmp.open("wb") as fh:
        np.savez(fh, **payload)


def _empty_required_arrays(n: int, *, embed_dim: int = 0) -> dict[str, Any]:
    return {
        "ra_deg": np.zeros(n, dtype=np.float64),
        "dec_deg": np.zeros(n, dtype=np.float64),
        "z_cls": np.zeros((n, embed_dim), dtype=np.float32),
        "z_spec": np.zeros((n, 0), dtype=np.float32),
        "u_obs": np.zeros((n, 0), dtype=np.float64),
        "e3c_scores": np.zeros((n, 0), dtype=np.float32),
        "phot_vec": np.zeros((n, 0), dtype=np.float32),
    }


def _load_archive(
    src: Path, *, fields: frozenset[str] | None = None
) -> ExtractedArchive:
    with np.load(src, allow_pickle=False) as z:
        sids = [str(v) for v in z["sample_ids"]]
        fnames = [str(v) for v in z["field_names"]]
        if fields is None:
            arrays: dict[str, Any] = {k: z[k] for k in ARCHIVE_ARRAYS if k in z.files}
        else:
            arrays = _empty_required_arrays(len(sids))
            for k in ARCHIVE_ARRAYS:
                if k in fields and k in z.files:
                    arrays[k] = z[k]
        return ExtractedArchive(sample_ids=sids, field_names=fnames, **arrays)


def _try_load_archive(
    src: Path, *, fields: frozenset[str] | None = None
) -> ExtractedArchive | None:
    if not src.is_file():
        return None
    try:
        return _load_archive(src, fields=fields)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
        return None


def _archive_schema(
    arrays: Mapping[str, Any],
) -> dict[str, tuple[tuple[int, ...], np.dtype[Any]]]:
    return {name: (arr.shape[1:], arr.dtype) for name, arr in arrays.items()}


def _npz_member_header(
    zf: zipfile.ZipFile, key: str
) -> tuple[tuple[int, ...], np.dtype[Any]] | None:
    member = f"{key}.npy"
    with zf.open(member, "r") as fh:
        major, minor = np_format.read_magic(fh)
        if (major, minor) == (1, 0):
            shape, _, dtype = np_format.read_array_header_1_0(fh)
            return shape, dtype
        if (major, minor) == (2, 0):
            shape, _, dtype = np_format.read_array_header_2_0(fh)
            return shape, dtype
    return None


def _scan_npz_shard_meta(
    path: Path, *, fields: frozenset[str] | None
) -> tuple[list[str], list[str], dict[str, tuple[tuple[int, ...], np.dtype[Any]]]]:
    with np.load(path, allow_pickle=False) as z:
        sids = [str(v) for v in z["sample_ids"]]
        fnames = [str(v) for v in z["field_names"]]
        if not sids:
            return sids, fnames, {}
        keys = [
            k
            for k in ARCHIVE_ARRAYS
            if k in z.files and (fields is None or k in fields)
        ]
        schema: dict[str, tuple[tuple[int, ...], np.dtype[Any]]] = {}
        zf = z.zip
        for k in keys:
            hdr = _npz_member_header(zf, k) if zf is not None else None
            if hdr is not None:
                schema[k] = (hdr[0][1:], hdr[1])
            else:
                arr = z[k]
                schema[k] = (arr.shape[1:], arr.dtype)
        return sids, fnames, schema


def _plan_cached_shards(
    paths: Sequence[Path], *, limit: int, fields: frozenset[str] | None
) -> tuple[
    list[tuple[Path, int]],
    list[str],
    list[str],
    dict[str, tuple[tuple[int, ...], np.dtype[Any]]] | None,
]:
    shard_rows: list[tuple[Path, int]] = []
    sids: list[str] = []
    fnames: list[str] = []
    schema: dict[str, tuple[tuple[int, ...], np.dtype[Any]]] | None = None
    for p in paths:
        sids_p, fnames_p, p_schema = _scan_npz_shard_meta(p, fields=fields)
        if not sids_p:
            continue
        if schema is None:
            schema = p_schema
        elif p_schema != schema:
            msg = (
                f"Incompatible archive shard schema in {p}: "
                f"expected {schema}, got {p_schema}."
            )
            raise ValueError(msg)
        take = min(len(sids_p), limit - len(sids)) if limit > 0 else len(sids_p)
        sids.extend(sids_p[:take])
        fnames.extend(fnames_p[:take])
        shard_rows.append((p, take))
        if 0 < limit <= len(sids):
            break
    return shard_rows, sids, fnames, schema


def _load_cached_archive_streamed(
    paths: Sequence[Path],
    *,
    embed_dim: int,
    limit: int,
    readout_sha: str = "",
    fields: frozenset[str] | None = None,
) -> ExtractedArchive:
    """Stream cached `.npz` shards in two passes for 1.0x peak host RAM."""
    shard_rows, sids, fnames, schema = _plan_cached_shards(
        paths, limit=limit, fields=fields
    )
    if not sids or schema is None:
        return _empty_archive(embed_dim)
    n_out = len(sids)
    arrays: dict[str, Any] = (
        _empty_required_arrays(n_out, embed_dim=embed_dim) if fields is not None else {}
    )
    for name, (tail, dtype) in schema.items():
        arrays[name] = np.empty((n_out, *tail), dtype=dtype)
    pos = 0
    for p, take in shard_rows:
        with np.load(p, allow_pickle=False) as z:
            for name in schema:
                arrays[name][pos : pos + take] = z[name][:take]
        pos += take
    return ExtractedArchive(
        sample_ids=sids,
        field_names=fnames,
        readout_sha256=readout_sha,
        **arrays,
    )


def concat_archives(
    parts: list[ExtractedArchive],
    *,
    embed_dim: int,
    limit: int,
    readout_sha: str = "",
) -> ExtractedArchive:
    """Concatenate compatible non-empty `ExtractedArchive` parts up to `limit`."""
    kept = [p for p in parts if p.sample_ids]
    if not kept:
        return _empty_archive(embed_dim)
    base_schema = _archive_schema(_archive_arrays(kept[0]))
    for idx, part in enumerate(kept[1:], start=1):
        p_schema = _archive_schema(_archive_arrays(part))
        if p_schema != base_schema:
            msg = (
                f"Incompatible archive shard schema at index {idx}: "
                f"expected {base_schema}, got {p_schema}."
            )
            raise ValueError(msg)
    total = sum(len(p.sample_ids) for p in kept)
    n_out = min(total, limit) if limit > 0 else total
    # Pre-allocate once and pop shards as copied so large archives avoid 2x RAM peaks.
    arrays: dict[str, Any] = {
        name: np.empty((n_out, *tail), dtype=dtype)
        for name, (tail, dtype) in base_schema.items()
    }
    sids: list[str] = []
    fnames: list[str] = []
    pos = 0
    while kept and pos < n_out:
        part = kept.pop(0)
        take = min(len(part.sample_ids), n_out - pos)
        sids.extend(part.sample_ids[:take])
        fnames.extend(part.field_names[:take])
        for name, buf in arrays.items():
            buf[pos : pos + take] = getattr(part, name)[:take]
        pos += take
        del part
    return ExtractedArchive(
        sample_ids=sids,
        field_names=fnames,
        readout_sha256=readout_sha,
        **arrays,
    )


# The Colab runners import this under its private name.
_concat_archives = concat_archives


@torch.no_grad()
def _model_fingerprint(models: Iterable[torch.nn.Module | None]) -> str:
    """Identify the weights, so a newer checkpoint never reuses stale features."""
    digest = hashlib.sha256()
    for mod in models:
        if mod is not None:
            sums = torch.stack([p.detach().double().sum() for p in mod.parameters()])
            digest.update(sums.cpu().numpy().tobytes())
    return digest.hexdigest()


def _ordered_shard_urls(manifest_path: Path, opts: ExtractOptions) -> list[str]:
    urls: list[str] = list(json.loads(manifest_path.read_bytes()).get(opts.split, []))
    if opts.max_objects <= 0:
        return urls
    # Shards sort by field name, so a capped read in order would drop whole fields.
    order = np.random.default_rng(SHARD_SHUFFLE_SEED).permutation(len(urls))
    return [urls[int(i)] for i in order]


def _select_autocorr_urls(urls: list[str]) -> list[str]:
    """Select evenly spaced non-gold shards per field prefix to avoid edge bias."""
    ordered = sorted(urls)
    if len(ordered) <= 8:  # noqa: PLR2004 Small archives scan all shards for safety.
        return ordered
    by_prefix: dict[str, list[str]] = {}
    for u in ordered:
        stem = Path(url_basename(u)).stem
        if "_gold" not in stem:
            by_prefix.setdefault(stem.rsplit("_", 1)[0], []).append(u)
    picked: list[str] = []
    for group in by_prefix.values():
        k = min(len(group), AUTOCORR_SHARDS_PER_FIELD)
        idxs = np.linspace(0, len(group) - 1, k, dtype=int).tolist()
        picked.extend(group[i] for i in dict.fromkeys(idxs))
    return picked or ordered


def _stride_non_gold_samples(tar_path: Path) -> dict[str, list[Sample]]:
    per_field: dict[str, list[Sample]] = {}
    for sid, _, _, sample in _read_tar_records(tar_path):
        stem = sid.rsplit("_", 1)[0]
        if not stem.endswith("_gold"):
            per_field.setdefault(stem, []).append(sample)
    return {
        name: rows[:: max(1, len(rows) // SKY_MAX_STAMPS)][:SKY_MAX_STAMPS]
        for name, rows in per_field.items()
    }


def _streams_present(samples: list[Sample]) -> set[int]:
    seen: set[int] = set()
    for samp in samples:
        for b_i in _core_bands(samp).tolist():
            seen.add(int(samp["stream_id"][b_i]))
            if len(seen) == NUM_CORE_STREAMS:
                return seen
    return seen


def _shard_field_key(url_or_stem: str) -> str:
    base = Path(url_basename(url_or_stem)).stem.rsplit("_", 1)[0]
    for suf in ("_train", "_val", "_blind"):
        if base.endswith(suf):
            return base[: -len(suf)]
    return base


def _collect_autocorr_stamps(
    pairs: list[tuple[str, str]],
    fifo_dir: Path,
    by_field: dict[str, list[Sample]],
) -> None:
    prefix_counts = Counter(
        _shard_field_key(url)
        for _, url in pairs
        if "_gold" not in Path(url_basename(url)).stem
    )
    stream = stream_shards_fifo(pairs, fifo_dir=fifo_dir, max_slots=2)
    try:
        with closing(stream):
            for tar_path in stream:
                for name, samples in _stride_non_gold_samples(tar_path).items():
                    n_sh = max(1, prefix_counts.get(name, 1))
                    quota = max(1, math.ceil(SKY_MAX_STAMPS / n_sh))
                    stride = max(1, len(samples) // quota)
                    picked = samples[::stride][:quota]
                    bucket = by_field.setdefault(name, [])
                    if len(bucket) < SKY_MAX_STAMPS:
                        bucket.extend(picked[: SKY_MAX_STAMPS - len(bucket)])
                    missing = {0, 1} - _streams_present(bucket)
                    if missing and len(bucket) < 2 * SKY_MAX_STAMPS:
                        extras = [s for s in samples if _streams_present([s]) & missing]
                        bucket.extend(extras[: 2 * SKY_MAX_STAMPS - len(bucket)])
    finally:
        shutil.rmtree(fifo_dir, ignore_errors=True)


def _load_autocorr_cache(
    cache_path: Path | None, url_tag: str
) -> dict[str, tuple[Floats, Floats]] | None:
    if cache_path is None or not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as cached:
            if (
                "__url_tag__" not in cached.files
                or str(cached["__url_tag__"]) != url_tag
            ):
                return None
            return {
                k: (
                    np.asarray(cached[k], dtype=np.float64),
                    np.asarray(cached[f"{k}__alpha"], dtype=np.float64),
                )
                for k in cached.files
                if k != "__url_tag__" and not k.endswith("__alpha")
            }
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
        return None


def _save_autocorr_cache(
    cache_path: Path | None,
    url_tag: str,
    kernels: dict[str, tuple[Floats, Floats]],
) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"__url_tag__": np.array(url_tag)}
    for name, (rk, alpha) in kernels.items():
        payload[name] = rk
        payload[f"{name}__alpha"] = alpha
    with written(cache_path) as tmp, tmp.open("wb") as fh:
        np.savez(fh, **payload)


def read_shard_digests(manifest_path: Path) -> dict[str, str]:
    """Read filename-keyed shard SHA-256 digests from a shard manifest JSON."""
    raw = json.loads(manifest_path.read_bytes()).get("shard_sha256", {})
    if not isinstance(raw, dict):
        return {}
    return {Path(str(k)).name: str(v) for k, v in raw.items()}


# The Colab runners import this under its private name.
_read_shard_digests = read_shard_digests


def _shard_digest_lookup(urls: list[str], dig: dict[str, str]) -> dict[str, str]:
    if not dig:
        if urls:
            sys.stderr.write(
                f"[tierb.stage_e34] Manifest has no shard_sha256 digests for "
                f"{len(urls)} shard(s); falling back to URL-only cache keys.\n"
            )
        return {}
    out: dict[str, str] = {}
    missing = 0
    for u in urls:
        val = dig.get(url_basename(u), "")
        if not val:
            missing += 1
        out[u] = val
    if missing:
        sys.stderr.write(
            f"[tierb.stage_e34] {missing} shard(s) missing from shard_sha256 digests.\n"
        )
    return out


def _measure_manifest_autocorr(
    urls: list[str],
    fifo_dir: Path,
    *,
    cache_path: Path | None = None,
    shard_digests: dict[str, str] | None = None,
) -> dict[str, tuple[Floats, Floats]]:
    """Measure per-field sky autocorrelation kernels and noise amplitudes alpha."""
    if not urls:
        return {}
    selected = _select_autocorr_urls(urls)
    dig = _shard_digest_lookup(urls, shard_digests or {})
    url_tag = hashlib.sha256(
        (
            f"{CACHE_VERSION}\n"
            + "\n".join(f"{u}|{dig.get(u, '')}" for u in sorted(urls))
        ).encode()
    ).hexdigest()[:16]
    cached = _load_autocorr_cache(cache_path, url_tag)
    if cached is not None:
        return cached
    by_field: dict[str, list[Sample]] = {}
    pairs = [(f"ac_{i:04d}.tar", u) for i, u in enumerate(selected)]
    _collect_autocorr_stamps(pairs, fifo_dir, by_field)
    missing_stream = {
        k for k, v in by_field.items() if len(_streams_present(v)) < NUM_CORE_STREAMS
    }
    if missing_stream:
        prefixes = tuple(f"{f}_" for f in missing_stream)
        extra = [
            u
            for u in sorted(urls)
            if u not in set(selected)
            and "_gold" not in (stem := Path(url_basename(u)).stem)
            and stem.startswith(prefixes)
        ]
        if extra:
            extra_pairs = [(f"acx_{i:04d}.tar", u) for i, u in enumerate(extra)]
            _collect_autocorr_stamps(extra_pairs, fifo_dir, by_field)
        still_missing = sorted(
            k
            for k, v in by_field.items()
            if len(_streams_present(v)) < NUM_CORE_STREAMS
        )
        if still_missing:
            warnings.warn(
                "Sky autocorrelation is missing an SW or LW stream for "
                f"{still_missing}. Using the identity kernel for the absent stream.",
                stacklevel=2,
            )
    kernels = {name: _measure_sky_autocorr(stamps) for name, stamps in by_field.items()}
    _save_autocorr_cache(cache_path, url_tag, kernels)
    return kernels


def _autocorr_digest(field_autocorr: dict[str, tuple[Floats, Floats]] | None) -> str:
    if not field_autocorr:
        return "none"
    h = hashlib.sha256()
    for name in sorted(field_autocorr):
        rk, alpha = field_autocorr[name]
        h.update(name.encode("utf-8"))
        h.update(np.ascontiguousarray(rk, dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(alpha, dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def _hashed_shard_paths(
    urls: list[str],
    cache_dir: Path,
    *,
    tag: str,
    shard_digests: dict[str, str] | None = None,
) -> list[Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dig = _shard_digest_lookup(urls, shard_digests or {})
    return [
        cache_dir
        / (
            hashlib.sha256(f"{tag}|{u}|{dig.get(u, '')}".encode()).hexdigest()[:32]
            + ".npz"
        )
        for u in urls
    ]


def phys_shard_cache_paths(  # noqa: PLR0913 Explicit cache key fields.
    urls: list[str],
    cache_dir: Path,
    *,
    compute_e3c: bool,
    e3c_v7: bool,
    ac_digest: str = "none",
    shard_digests: dict[str, str] | None = None,
) -> list[Path]:
    """Return content-addressed Pass-0 physics cache `.npz` paths for shard URLs."""
    return _hashed_shard_paths(
        urls,
        cache_dir,
        tag=f"phys|{CACHE_VERSION}|{compute_e3c}|{e3c_v7}|{ac_digest}",
        shard_digests=shard_digests,
    )


# The Colab runners import this under its private name.
_phys_shard_cache_paths = phys_shard_cache_paths


def _prepare_manifest_scan(
    manifest_path: Path, opts: ExtractOptions
) -> tuple[list[str], dict[str, str], dict[str, tuple[Floats, Floats]] | None]:
    urls = _ordered_shard_urls(manifest_path, opts)
    digests = read_shard_digests(manifest_path)
    field_autocorr = (
        _measure_manifest_autocorr(
            urls,
            opts.work_dir / f"fifo_ac_{opts.split}",
            cache_path=opts.work_dir / f"autocorr_{opts.split}.npz",
            shard_digests=digests,
        )
        if opts.compute_e3c
        else None
    )
    return urls, digests, field_autocorr


def _materialize_cached_shards(
    jobs: list[tuple[Path, bool, Path | None]],
    pending: list[tuple[str, str]],
    *,
    fifo_dir: Path,
    max_objects: int,
    extract_fn: Callable[[Path, Path | None], ExtractedArchive],
) -> list[Path]:
    if not pending:
        return [dst for dst, _, _ in jobs]
    stream = stream_shards_fifo(pending, fifo_dir=fifo_dir, max_slots=4)
    used_paths: list[Path] = []
    n_rows = 0
    try:
        with closing(stream):
            for dst, hit, p_dst in jobs:
                if hit:
                    with np.load(dst, allow_pickle=False) as z:
                        n_rows += len(z["sample_ids"])
                else:
                    part = extract_fn(next(stream), p_dst)
                    _save_archive(part, dst)
                    n_rows += len(part.sample_ids)
                used_paths.append(dst)
                if 0 < max_objects <= n_rows:
                    break
    finally:
        shutil.rmtree(fifo_dir, ignore_errors=True)
    return used_paths


def _phys_worker_init() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with contextlib.suppress(Exception):
        tp = importlib.import_module("threadpoolctl")
        tp.threadpool_limits(limits=1)


def _extract_phys_file_task(args: tuple[str, str, bool]) -> None:
    tar_s, dst_s, e3c_v7 = args
    part = _extract_phys_shard(
        Path(tar_s), field_autocorr=None, e3c_v7=e3c_v7, threaded=False
    )
    _save_archive(part, Path(dst_s))


def _run_local_phys_parallel(
    urls: list[str],
    paths: list[Path],
    pending_idx: list[int],
    *,
    e3c_v7: bool,
) -> bool:
    cap = 12 if _system_ram_gib() >= 32.0 else 6  # noqa: PLR2004 RAM-gated cap.
    n_workers = min(len(pending_idx), max(1, min(cap, os.cpu_count() or 1)))
    if len(pending_idx) < 4 or n_workers < 2:  # noqa: PLR2004 Amortize spawn pool.
        return False
    local_pairs = [(local_file_url_path(urls[i]), paths[i]) for i in pending_idx]
    if not all(lp is not None and lp.is_file() for lp, _ in local_pairs):
        return False
    tasks = [(str(cast("Path", lp)), str(dst), e3c_v7) for lp, dst in local_pairs]
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp.get_context("spawn"),
        initializer=_phys_worker_init,
    ) as pool:
        list(pool.map(_extract_phys_file_task, tasks))
    return True


def extract_physics_archive(  # noqa: PLR0913 Explicit CPU physics controls.
    manifest_path: Path,
    *,
    work_dir: Path,
    split: str = "train",
    max_objects: int = 0,
    compute_e3c: bool = False,
    e3c_v7: bool = False,
    load_fields: frozenset[str] | None = None,
) -> ExtractedArchive:
    """Extract CPU-only physics shards into `cache_phys_{split}` with zero GPU."""
    opts = ExtractOptions(
        work_dir=work_dir,
        split=split,
        max_objects=max_objects,
        compute_e3c=compute_e3c,
        e3c_v7=e3c_v7,
        load_fields=load_fields,
    )
    try:
        urls, digests, field_autocorr = _prepare_manifest_scan(manifest_path, opts)
        paths = phys_shard_cache_paths(
            urls,
            work_dir / f"cache_phys_{split}",
            compute_e3c=compute_e3c,
            e3c_v7=e3c_v7,
            ac_digest=_autocorr_digest(field_autocorr),
            shard_digests=digests,
        )
        jobs: list[tuple[Path, bool, Path | None]] = [
            (p, _is_valid_npz(p), None) for p in paths
        ]
        pending_idx = [i for i, (_, hit, _) in enumerate(jobs) if not hit]
        if (
            not compute_e3c
            and max_objects == 0
            and _run_local_phys_parallel(urls, paths, pending_idx, e3c_v7=e3c_v7)
        ):
            return _load_cached_archive_streamed(
                paths, embed_dim=0, limit=max_objects, fields=load_fields
            )
        pending = [(f"phys_{split}_{i:04d}.tar", urls[i]) for i in pending_idx]
        used_paths = _materialize_cached_shards(
            jobs,
            pending,
            fifo_dir=work_dir / f"fifo_phys_{split}",
            max_objects=max_objects,
            extract_fn=lambda tar_p, _p: _extract_phys_shard(
                tar_p, field_autocorr=field_autocorr, e3c_v7=e3c_v7
            ),
        )
        return _load_cached_archive_streamed(
            used_paths, embed_dim=0, limit=max_objects, fields=load_fields
        )
    finally:
        clear_e3c_caches()


def _shard_cache_paths(  # noqa: PLR0913 Explicit cache key inputs.
    urls: list[str],
    models: Models | None,
    opts: ExtractOptions,
    *,
    readout: FrozenInlineSpectralReadout | None = None,
    ac_digest: str = "none",
    shard_digests: dict[str, str] | None = None,
) -> list[Path]:
    cache_dir = (
        opts.cache_dir
        if opts.cache_dir is not None
        else opts.work_dir / f"cache_{opts.split}"
    )
    eff_readout = models[1] if models is not None else readout
    if models is not None:
        base_fp = opts.backbone_sha256 or _model_fingerprint(models)
        n_band = models[0].cfg.num_band_tokens
        append_readout = bool(opts.backbone_sha256)
    else:
        if not opts.backbone_sha256 or opts.num_band_tokens is None:
            msg = "Lazy extraction requires backbone_sha256 and num_band_tokens."
            raise ValueError(msg)
        base_fp = opts.backbone_sha256
        n_band = opts.num_band_tokens
        append_readout = True
    fp = (
        f"{base_fp}|r={readout_sha256(eff_readout.state_dict())[:16]}"
        if append_readout and eff_readout is not None
        else base_fp
    )
    tag = f"{CACHE_VERSION}|{n_band}|{fp}|{opts.compute_e3c}|{opts.e3c_v7}|{ac_digest}"
    if opts.tta_views != NUM_C4_VIEWS:
        tag = f"{tag}|tta={opts.tta_views}"
    ph_tag = opts.paired_head_sha256 or (
        _model_fingerprint(opts.paired_heads)[:16] if opts.paired_heads else ""
    )
    if ph_tag:
        tag = f"{tag}|ph={ph_tag}"
    return _hashed_shard_paths(urls, cache_dir, tag=tag, shard_digests=shard_digests)


def _resolve_extract_jobs(  # noqa: PLR0913 Explicit manifest job resolution inputs.
    urls: list[str],
    models: Models | None,
    opts: ExtractOptions,
    *,
    readout: FrozenInlineSpectralReadout | None = None,
    ac_digest: str,
    digests: dict[str, str],
) -> tuple[list[tuple[Path, bool, Path | None]], list[tuple[str, str]]]:
    phys_paths: list[Path | None] = (
        list(
            phys_shard_cache_paths(
                urls,
                opts.phys_cache_dir,
                compute_e3c=opts.compute_e3c,
                e3c_v7=opts.e3c_v7,
                ac_digest=ac_digest,
                shard_digests=digests,
            )
        )
        if opts.phys_cache_dir is not None
        else [None] * len(urls)
    )
    jobs = [
        (p, _is_valid_npz(p), pp)
        for p, pp in zip(
            _shard_cache_paths(
                urls,
                models,
                opts,
                readout=readout,
                ac_digest=ac_digest,
                shard_digests=digests,
            ),
            phys_paths,
            strict=True,
        )
    ]
    pending = [
        (f"{opts.split}_{i:04d}.tar", url)
        for i, (url, (_, hit, _)) in enumerate(zip(urls, jobs, strict=True))
        if not hit
    ]
    return jobs, pending


def _resolve_extract_models(
    backbone: JWSTFoundationBackbone | None,
    readout: FrozenInlineSpectralReadout | None,
    opts: ExtractOptions,
    *,
    need_models: bool,
) -> tuple[Models | None, tuple[Any, ...], int]:
    paired_heads = opts.paired_heads
    if backbone is not None:
        if next(backbone.parameters()).device.type == "cuda":
            configure_cuda_runtime()
        return (backbone, readout), paired_heads, backbone.cfg.embed_dim
    embed_dim = opts.embed_dim or 0
    if not need_models:
        return None, paired_heads, embed_dim
    if opts.model_loader is None:
        msg = "backbone is None and opts.model_loader was not provided."
        raise ValueError(msg)
    loaded_bb, loaded_heads = opts.model_loader()
    if next(loaded_bb.parameters()).device.type == "cuda":
        configure_cuda_runtime()
    return (
        (loaded_bb, readout),
        paired_heads or loaded_heads,
        loaded_bb.cfg.embed_dim,
    )


def extract_archive_features(
    manifest_path: Path,
    backbone: JWSTFoundationBackbone | None,
    readout: FrozenInlineSpectralReadout | None,
    *,
    opts: ExtractOptions,
) -> ExtractedArchive:
    """Extract archive features shard by shard and resume from `cache_{split}`."""
    init_models: Models | None = (backbone, readout) if backbone is not None else None
    try:
        urls, digests, field_autocorr = _prepare_manifest_scan(manifest_path, opts)
        jobs, pending = _resolve_extract_jobs(
            urls,
            init_models,
            opts,
            readout=readout,
            ac_digest=_autocorr_digest(field_autocorr),
            digests=digests,
        )
        models, paired_heads, embed_dim = _resolve_extract_models(
            backbone, readout, opts, need_models=bool(pending)
        )

        def _extract_one(tar_p: Path, p_dst: Path | None) -> ExtractedArchive:
            if models is None:
                msg = "Missing models for uncached shard extraction."
                raise RuntimeError(msg)
            phys_part = _try_load_archive(p_dst) if p_dst is not None else None
            return _extract_shard(
                tar_p,
                models,
                field_autocorr=field_autocorr,
                tta_views=opts.tta_views,
                e3c_v7=opts.e3c_v7,
                phys_part=phys_part,
                paired_heads=paired_heads,
            )

        used_paths = _materialize_cached_shards(
            jobs,
            pending,
            fifo_dir=opts.work_dir / f"fifo_{opts.split}",
            max_objects=opts.max_objects,
            extract_fn=_extract_one,
        )
        return _load_cached_archive_streamed(
            used_paths,
            embed_dim=embed_dim,
            limit=opts.max_objects,
            readout_sha=(
                readout_sha256(readout.state_dict()) if readout is not None else ""
            ),
            fields=opts.load_fields,
        )
    finally:
        clear_e3c_caches()


def train_batchtopk_sae(
    z_ref: np.ndarray[Any, np.dtype[np.float32]],
    *,
    dict_size: int = 16384,
    steps: int = DEFAULT_SAE_STEPS,
    device: torch.device,
    seed: int = 42,
) -> tuple[BatchTopKSAE, float]:
    """Train Engine 4A BatchTopK Sparse Autoencoder on extracted Engine 1 embeddings."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    sae = BatchTopKSAE(
        in_dim=z_ref.shape[1], dict_size=dict_size, top_k=64, aux_k=256
    ).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=5e-4, weight_decay=0.0)
    z_t = torch.from_numpy(z_ref).to(device=device, dtype=torch.float32)
    bsz = min(512, z_t.shape[0])
    last_loss = 0.0
    for step in range(steps):
        idx = torch.randint(0, z_t.shape[0], (bsz,), device=device, generator=gen)
        opt.zero_grad(set_to_none=True)
        _, _, loss = sae(z_t[idx])
        loss.backward()
        opt.step()
        last_loss = float(loss.detach())
        if (step + 1) in {1, steps} or (step + 1) % 300 == 0:
            sys.stdout.write(f"[e4-sae] step={step + 1}/{steps} loss={last_loss:.5f}\n")
            sys.stdout.flush()
    return sae.eval(), last_loss


def _field_ids(names: list[str], *, offset: int = 0) -> Ints:
    lut = {f: i + offset for i, f in enumerate(sorted(set(names)))}
    return np.array([lut[f] for f in names], dtype=np.intp)


def _program_masks(
    names: list[str], prog_lut: dict[str, int]
) -> npt.NDArray[np.uint64]:
    # ponytail: DJA prefix as programme. Merged mosaics such as gds need a PID table.
    bits = np.array([prog_lut[_survey_prefix(f)] for f in names], dtype=np.uint64)
    return np.left_shift(np.uint64(1), bits)


def _nearest_sep_arcsec(
    ref: tuple[Floats, Floats], query: tuple[Floats, Floats]
) -> tuple[Floats, Ints]:
    """Return the separation and index of the nearest reference for each query."""
    chord, idx = cKDTree(sky_xyz(*ref)).query(sky_xyz(*query), k=1)
    return arcsec_from_chord(np.asarray(chord, dtype=np.float64)), np.asarray(
        idx, dtype=np.intp
    )


def _verify_sky_disjoint(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    allow_overlap: bool,
) -> float:
    """Return the minimum ref-to-blind separation and refuse leaked blind sky.

    Returns:
        The minimum separation in arcseconds.

    Raises:
        ValueError: If overlap is not allowed and a pair sits within 60 arcsec.
    """
    sep, _ = _nearest_sep_arcsec(
        (ref_arch.ra_deg, ref_arch.dec_deg), (blind_arch.ra_deg, blind_arch.dec_deg)
    )
    min_sep = float(np.min(sep))
    if min_sep <= BLIND_MIN_SEP_ARCSEC and not allow_overlap:
        leaked = np.flatnonzero(sep <= BLIND_MIN_SEP_ARCSEC)
        fields = sorted({blind_arch.field_names[int(i)] for i in leaked})
        msg = (
            f"{len(leaked)} blind objects in {fields} sit within "
            f"{BLIND_MIN_SEP_ARCSEC:.0f} arcsec of a reference object "
            f"(minimum {min_sep:.2f} arcsec)."
        )
        raise ValueError(msg)
    return min_sep


def _match_known_targets(
    ra: np.ndarray[Any, np.dtype[np.float64]],
    dec: np.ndarray[Any, np.dtype[np.float64]],
    ranks: np.ndarray[Any, np.dtype[np.intp]],
    *,
    quarantine: Bools | None = None,
    targets: Sequence[Target] = KNOWN_BLIND_TARGETS,
) -> dict[str, dict[str, Any]]:
    """Report every target as ranked (among clean rows), flagged, or missing."""
    missing = {"status": "missing", "sep_arcsec": None, "rank": None, "pct": None}
    if len(targets) == 0 or len(ra) == 0:
        return {t[0]: dict(missing) for t in targets}
    n_clean = int(np.sum(~quarantine)) if quarantine is not None else len(ra)
    sky = np.array([t[1:] for t in targets], dtype=np.float64)
    seps, nearest = _nearest_sep_arcsec((ra, dec), (sky[:, 0], sky[:, 1]))
    out: dict[str, dict[str, Any]] = {}
    for target, sep, best in zip(targets, seps.tolist(), nearest.tolist(), strict=True):
        row: dict[str, Any] = {**missing, "sep_arcsec": round(sep, 3)}
        if sep <= TARGET_MATCH_ARCSEC:
            flagged = quarantine is not None and bool(quarantine[best])
            row["status"] = "flagged" if flagged else "ranked"
            eff_rank = float(ranks[best])
            row["rank"] = eff_rank
            row["pct"] = round(
                100.0 * eff_rank / (len(ra) if flagged else max(n_clean, 1)), 3
            )
        out[target[0]] = row
    return out


def _load_gold_catalog(path: Path) -> list[tuple[Target, str]]:
    """Read `[{name, ra_deg, dec_deg, category}]` and keep repeated names distinct."""
    out: list[tuple[Target, str]] = []
    used: set[str] = set()
    for i, row in enumerate(json.loads(path.read_text(encoding="utf-8"))):
        name = str(row["name"])
        if name in used:
            name = f"{name} (entry {i})"
        used.add(name)
        target = (name, float(row["ra_deg"]), float(row["dec_deg"]))
        out.append((target, str(row.get("category", "uncategorised"))))
    return out


def _category_summary(hits: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise recall over the catalogue entries that the archive contains."""
    found = [h for h in hits if h["status"] != "missing"]
    ranked = [h for h in found if h["status"] == "ranked"]
    n = len(found)
    return {
        "n_targets": len(hits),
        "n_matched": n,
        "n_flagged": sum(h["status"] == "flagged" for h in found),
        "recall_top_1pct": sum(h["pct"] <= 1.0 for h in ranked) / n if n else None,
        "recall_top_200": (
            sum(h["rank"] <= TOP_SHORTLIST for h in ranked) / n if n else None
        ),
        "median_pct": (
            float(np.median([h["pct"] for h in ranked])) if ranked else None
        ),
    }


def _score_gold_catalog(
    path: Path, blind_arch: ExtractedArchive, *, ranks: Ints, quarantine: Bools
) -> dict[str, Any]:
    gold = _load_gold_catalog(path)
    hits = _match_known_targets(
        blind_arch.ra_deg,
        blind_arch.dec_deg,
        ranks,
        quarantine=quarantine,
        targets=[t for t, _ in gold],
    )
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for target, category in gold:
        by_cat.setdefault(category, []).append(hits[target[0]])
    return {
        "overall": _category_summary(list(hits.values())),
        "by_category": {c: _category_summary(h) for c, h in sorted(by_cat.items())},
        "targets": hits,
    }


@torch.no_grad()
def _steer_and_score_batched(
    sae: BatchTopKSAE,
    z: AnyFloats,
    art_latents: torch.Tensor,
    *,
    dev: torch.device,
    batch_size: int = STEER_BATCH_SIZE,
) -> SAESteerResult:
    """Steer in chunks on the device and collect every result tensor on the CPU."""
    # One pass over 66k objects would hold four dense 66k x 16384 activation buffers.
    parts: list[dict[str, torch.Tensor]] = []
    for st in range(0, len(z), batch_size):
        xb = torch.from_numpy(z[st : st + batch_size]).to(dev, dtype=torch.float32)
        res = sae.steer_and_score(xb, art_latents)
        parts.append({k: v.cpu() for k, v in vars(res).items()})
    return SAESteerResult(**{k: torch.cat([p[k] for p in parts]) for k in parts[0]})


def _flag_artifact_rows(ref_arch: ExtractedArchive) -> Bools:
    """Flag reference stamps with lost coverage, uneven depth, or a crossing spike."""
    wht_std = ref_arch.u_obs[:, U_WHT_STD]
    fin_w = wht_std[np.isfinite(wht_std)]
    w_thr = float(np.quantile(fin_w, 0.97)) if len(fin_w) else math.inf
    flag = (
        (ref_arch.u_obs[:, U_VALID_FRAC] < ART_VALID_FRAC_MAX)
        | ~np.isfinite(wht_std)
        | (wht_std > w_thr)
    )
    if ref_arch.spike is not None:
        flag |= ref_arch.spike > SPIKE_FLAG_MIN
    return np.asarray(flag, dtype=np.bool_)


def _select_artifact_latents(
    sae: BatchTopKSAE, ref_arch: ExtractedArchive, *, dev: torch.device
) -> torch.Tensor:
    """Identify SAE latents strongly enriched on edge, chip-gap, or spike artefacts."""
    none = torch.empty(0, dtype=torch.long, device=dev)
    n = len(ref_arch.z_cls)
    if n < 64:  # noqa: PLR2004 Quantile enrichment needs 64 reference samples.
        return none
    flag = _flag_artifact_rows(ref_arch)
    n_art = int(np.sum(flag))
    if n_art < ART_MIN_FLAGGED_ACTIVE or n_art > n // 2:
        return none
    res = _steer_and_score_batched(sae, ref_arch.z_cls, none, dev=dev)
    idx, vals = res.top_idx.numpy(), res.top_vals.float().numpy()
    art_mean, clean_mean = (
        np.bincount(
            idx[rows].ravel(), weights=vals[rows].ravel(), minlength=sae.dict_size
        )
        / float(np.sum(rows))
        for rows in (flag, ~flag)
    )
    # Require minimum active support so rare clean objects cannot trigger enrichment.
    art_hits = np.bincount(idx[flag][vals[flag] > 0.0], minlength=sae.dict_size)
    ratio = np.where(
        art_hits >= ART_MIN_FLAGGED_ACTIVE, art_mean / (clean_mean + 1e-4), 0.0
    )
    order = np.argsort(-ratio)[:ART_MAX_LATENTS]
    return torch.from_numpy(order[ratio[order] >= ART_ENRICH_RATIO_MIN]).to(dev)


def _steered_or_raw(res: SAESteerResult, z: AnyFloats) -> Float32s:
    """Return steered embeddings, with unit raw ones where steering zeroed a row."""
    out = np.array(res.z_steered.numpy(), dtype=np.float32)
    lost = np.linalg.norm(out, axis=1) < MIN_UNIT_NORM
    raw = np.asarray(z[lost], dtype=np.float32)
    out[lost] = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    return out


@dataclass(frozen=True)
class _SteeredArchives:
    """Hold the fitted SAE and artefact-steered embeddings for both archives."""

    sae: BatchTopKSAE
    sae_loss: float
    art_latents: torch.Tensor
    ref: SAESteerResult
    blind: SAESteerResult
    z_ref: Float32s
    z_blind: Float32s


def _steer_archives(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    sae_steps: int,
    dev: torch.device,
    seed: int = 42,
) -> _SteeredArchives:
    """Fit the SAE and artefact latents on the reference, then steer both archives."""
    sae, sae_loss = train_batchtopk_sae(
        ref_arch.z_cls,
        dict_size=min(16384, max(256, ref_arch.z_cls.shape[0] // 4)),
        steps=sae_steps,
        device=dev,
        seed=seed,
    )
    art_latents = _select_artifact_latents(sae, ref_arch, dev=dev)
    res_ref = _steer_and_score_batched(sae, ref_arch.z_cls, art_latents, dev=dev)
    res_bl = _steer_and_score_batched(sae, blind_arch.z_cls, art_latents, dev=dev)
    return _SteeredArchives(
        sae=sae,
        sae_loss=sae_loss,
        art_latents=art_latents,
        ref=res_ref,
        blind=res_bl,
        z_ref=_steered_or_raw(res_ref, ref_arch.z_cls),
        z_blind=_steered_or_raw(res_bl, blind_arch.z_cls),
    )


class _CohortMetaPair(NamedTuple):
    ref_fids: Ints
    ref_pmasks: npt.NDArray[np.uint64]
    ref_pids: npt.NDArray[np.int32]
    bl_fids: Ints
    bl_pmasks: npt.NDArray[np.uint64]
    bl_pids: npt.NDArray[np.int32]


def _cohort_field_masks(
    ref_names: list[str], blind_names: list[str]
) -> _CohortMetaPair:
    """Compute field IDs, bitmasks, and int32 programme IDs, stripping _v6 suffixes."""
    ref_f = [f.removesuffix("_v6") for f in ref_names]
    bl_f = [f.removesuffix("_v6") for f in blind_names]
    ordered = dict.fromkeys(
        _survey_prefix(f) for f in (*sorted(set(bl_f)), *sorted(set(ref_f)))
    )
    prog_id_lut = {p: i for i, p in enumerate(ordered)}
    prog_bit_lut = {p: min(i, 63) for p, i in prog_id_lut.items()}
    ref_pids = np.array([prog_id_lut[_survey_prefix(f)] for f in ref_f], dtype=np.int32)
    bl_pids = np.array([prog_id_lut[_survey_prefix(f)] for f in bl_f], dtype=np.int32)
    return _CohortMetaPair(
        _field_ids(ref_f),
        _program_masks(ref_f, prog_bit_lut),
        ref_pids,
        _field_ids(bl_f, offset=BLIND_FIELD_OFFSET),
        _program_masks(bl_f, prog_bit_lut),
        bl_pids,
    )


def _cohort_ood(  # noqa: PLR0913 Shared v6 cosine and v7 Euclidean cohort OOD scorer.
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    z_ref: AnyFloats,
    z_blind: AnyFloats,
    metric: str = "cosine",
    return_u_dist: bool = False,
) -> tuple[Floats, Floats | None, int]:
    masks = _cohort_field_masks(ref_arch.field_names, blind_arch.field_names)
    index = DeconfoundedReferenceIndex(
        z_ref,
        ReferenceMetadata(
            ref_arch.ra_deg,
            ref_arch.dec_deg,
            masks.ref_fids,
            masks.ref_pmasks,
            ref_arch.u_obs,
            program_ids=masks.ref_pids,
        ),
        unit_norm=(metric == "cosine"),
    )
    q_meta = ReferenceMetadata(
        blind_arch.ra_deg,
        blind_arch.dec_deg,
        masks.bl_fids,
        masks.bl_pmasks,
        blind_arch.u_obs,
        program_ids=masks.bl_pids,
    )
    res = index.query_cohort_ood(
        z_blind,
        q_meta,
        cohort=200,
        k=15,
        metric=metric,
        return_u_dist=return_u_dist,
    )
    if return_u_dist:
        raw, u_dist = cast("tuple[Floats, Floats]", res)
    else:
        raw, u_dist = cast("Floats", res), None
    finite = np.isfinite(raw)
    n_nan = int(np.sum(~finite))
    if n_nan == len(raw) and len(raw) > 0:
        warnings.warn(
            "All cohort OOD scores were NaN (need at least 2 reference surveys). "
            "Dropping the cohort axis from fusion.",
            stacklevel=2,
        )
    fill = float(np.median(raw[finite])) if np.any(finite) else 0.0
    return np.where(finite, raw, fill), u_dist, n_nan


def _midpc_surprise(
    z_ref: AnyFloats | None, z_query: AnyFloats | None, n_query: int
) -> Floats:
    """Score mid-PC residuals and ignore all-zero rows, which mean no evidence."""
    raw = np.zeros(n_query, dtype=np.float64)
    if z_ref is None or z_query is None:
        return raw
    ok_ref, ok_q = np.any(z_ref != 0.0, axis=1), np.any(z_query != 0.0, axis=1)
    if not np.any(ok_ref) or not np.any(ok_q):
        return raw
    dim = z_ref.shape[1]
    model = MidPCResidualModel(
        pc_lo=min(64, max(1, dim // 8)), pc_hi=min(512, dim - 1)
    ).fit(z_ref[ok_ref])
    raw[ok_q] = model.score(z_query[ok_q])
    return evt_surprise(raw)


def _verify_gallery_readout(
    gallery_path: Path,
    readout_sha: str,
    *,
    loaded: Mapping[str, object] | None = None,
) -> None:
    if not readout_sha:
        return
    if loaded is None:
        if not gallery_path.exists():
            msg = f"NIRSpec gallery does not exist: {gallery_path}"
            raise FileNotFoundError(msg)
        with np.load(gallery_path, allow_pickle=False) as g:
            _verify_gallery_readout(gallery_path, readout_sha, loaded=g)
        return
    gal_sha = (
        str(np.asarray(loaded["readout_sha256"]).item())
        if "readout_sha256" in loaded
        else ""
    )
    if not gal_sha:
        sys.stderr.write(f"[e4] {gallery_path} records no readout_sha256 to verify.\n")
    elif gal_sha != readout_sha:
        msg = (
            f"{gallery_path} was built for readout {gal_sha}, "
            f"but archive used {readout_sha}."
        )
        raise ValueError(msg)


def _spectral_ood(
    blind_arch: ExtractedArchive, gallery_path: Path | None
) -> tuple[Floats, str]:
    """Return kNN distances and the gallery used, preferring image readouts."""
    # Image readouts and spectra occupy separate cones of the SigLIP space, so a
    # cross-modal distance mostly measures that gap.
    n = len(blind_arch.sample_ids)
    if gallery_path is None:
        return np.zeros(n, dtype=np.float64), "none"
    if not gallery_path.exists():
        msg = f"NIRSpec gallery does not exist: {gallery_path}"
        raise FileNotFoundError(msg)
    if blind_arch.z_spec.shape[1] == 0:
        return np.zeros(n, dtype=np.float64), "none"
    with np.load(gallery_path, allow_pickle=False) as g:
        _verify_gallery_readout(gallery_path, blind_arch.readout_sha256, loaded=g)
        has_img = "z_img_ref" in g.files and len(g["z_img_ref"]) > 0
        key = "z_img_ref" if has_img else "z_spec"
        gallery = np.asarray(g[key], dtype=np.float32)
    _, _, ood = nonparametric_nirspec_retrieval(blind_arch.z_spec, gallery, k=20)
    return np.nan_to_num(ood, nan=0.0), key


def _lw_colours(phot_vec: AnyFloats) -> Floats:
    """Return arcsinh colours against F444W, where faint colours compress near 0."""
    phot = np.where(phot_vec == 0.0, np.nan, phot_vec).astype(np.float64)
    return np.asarray(phot[:, :3] - phot[:, 3:4], dtype=np.float64)


def _tension_scores(
    ref_arch: ExtractedArchive, blind_arch: ExtractedArchive
) -> tuple[Floats, float]:
    """Fit morphology to photometry on the reference and score blind rows."""
    m_ref, m_bl = ref_arch.achrom_morph, blind_arch.achrom_morph
    missing = np.full(len(blind_arch.sample_ids), np.nan, dtype=np.float64)
    if m_ref is None or m_bl is None:
        return missing, 0.0
    ref_phot, bl_phot = (_lw_colours(a.phot_vec) for a in (ref_arch, blind_arch))
    cols, rows = complete_sed_subset(ref_phot)
    fit_idx = np.flatnonzero(rows)
    if len(fit_idx) < TENSION_SPLITS:
        warnings.warn(
            "Skipping optical tension: insufficient F444W-bin reference coverage.",
            stacklevel=2,
        )
        return missing, 0.0
    if len(fit_idx) > TENSION_MAX_REF_ROWS:
        fit_idx = np.sort(
            np.random.default_rng(42).choice(
                fit_idx, size=TENSION_MAX_REF_ROWS, replace=False
            )
        )
    ref_fids = _field_ids(ref_arch.field_names)
    model = NonCircularTensionMLP(n_splits=TENSION_SPLITS, seed=42).fit(
        m_ref[fit_idx], ref_phot[fit_idx][:, cols], groups=ref_fids[fit_idx]
    )
    return model.score(m_bl, bl_phot[:, cols]), model.oof_predict_r2


def _mask_extended_brown_dwarf(bf_bd: Floats, achrom_morph: AnyFloats | None) -> Floats:
    if achrom_morph is None:
        return bf_bd
    if len(achrom_morph) != len(bf_bd):
        msg = (
            f"achrom_morph length {len(achrom_morph)} != band_phot length {len(bf_bd)}."
        )
        raise ValueError(msg)
    log_r = np.asarray(achrom_morph[:, 0], dtype=np.float64)
    ell = np.asarray(achrom_morph[:, 5], dtype=np.float64)
    extended = (log_r > 0.0) & (
        (log_r > BD_MAX_LOG_R_HALF) | (ell > BD_MAX_ELLIPTICITY)
    )
    return np.asarray(np.where(extended, np.nan, bf_bd), dtype=np.float64)


def _mask_extended_compact(
    bf_vals: Floats,
    *,
    achrom_morph: AnyFloats | None,
    compact_ratio: AnyFloats | None,
    field_names: Sequence[str] | None,
) -> Floats:
    if compact_ratio is None:
        return _mask_extended_brown_dwarf(bf_vals, achrom_morph)
    cr = np.asarray(compact_ratio, dtype=np.float64)
    if len(cr) != len(bf_vals):
        msg = f"compact_ratio length {len(cr)} != band_phot length {len(bf_vals)}."
        raise ValueError(msg)
    thr = np.full(len(cr), COMPACT_RATIO_MIN, dtype=np.float64)
    if field_names is not None and len(field_names) == len(cr):
        f_arr = np.array(field_names)
        for fname in sorted(set(field_names)):
            rows = np.flatnonzero((f_arr == fname) & (cr > 0.0))
            if len(rows) >= MIN_STRATUM_ROWS:
                q90 = float(np.quantile(cr[rows], 0.90))
                cut = float(
                    np.clip(
                        COMPACT_RATIO_FIELD_FRAC * q90,
                        COMPACT_RATIO_MIN,
                        COMPACT_RATIO_MAX_THR,
                    )
                )
                thr[f_arr == fname] = cut
    extended = (cr > 0.0) & (cr < thr)
    return np.asarray(np.where(extended, np.nan, bf_vals), dtype=np.float64)


def _eval_sed_patterns(
    flx: Floats, err: Floats, *, lam: Floats, dlam: Floats
) -> dict[str, Floats]:
    n = len(flx)
    valid = np.isfinite(flx) & np.isfinite(err) & (err > 0.0)
    patterns, inv = np.unique(valid, axis=0, return_inverse=True)
    bf_all = {k: np.full(n, np.nan, dtype=np.float64) for k in SED_CLASS_KEYS}
    for p_i, pat in enumerate(patterns):
        if int(np.sum(pat)) < MIN_SED_BANDS:
            continue
        rows = np.flatnonzero(inv == p_i)
        sub = analytical_sed_bayes_factors(
            flx[rows][:, pat], err[rows][:, pat], lam_um=lam[pat], dlam_um=dlam[pat]
        )
        balm_pos = np.maximum(np.nan_to_num(sub["balmer_break"], nan=0.0), 0.0)
        for k in SED_CLASS_KEYS:
            val = sub[k]
            if k in ("oiii", "pop3_heii"):
                val = np.where(val == 0.0, np.nan, val) - balm_pos
            bf_all[k][rows] = val
    return bf_all


def _sed_bayes_table(  # noqa: PLR0913 Optional morphology, compactness, HST, and mask.
    band_phot: AnyFloats | None,
    n: int,
    *,
    achrom_morph: AnyFloats | None = None,
    compact_ratio: AnyFloats | None = None,
    hst_flux: AnyFloats | None = None,
    hst_err: AnyFloats | None = None,
    field_names: Sequence[str] | None = None,
    fit_mask: Bools | None = None,
) -> tuple[Floats, Float32s]:
    """Return rare-class EVT surprise and the SED log Bayes factor table."""
    table = np.full((n, len(SED_CLASS_KEYS)), np.nan, dtype=np.float32)
    if band_phot is None:
        return np.zeros(n, dtype=np.float64), table
    sed = np.asarray(band_phot[:, : len(SED_BANDS)], dtype=np.float64)
    flx, err, lam, dlam = merge_hst_with_jwst_sed(
        sed[..., 0],
        sed[..., 1],
        jwst_lam=SED_LAM_UM,
        jwst_dlam=SED_DLAM_UM,
        hst_flux=hst_flux,
        hst_err=hst_err,
    )
    bf_all = _eval_sed_patterns(flx, err, lam=lam, dlam=dlam)
    for pt_key in ("brown_dwarf", "white_dwarf"):
        bf_all[pt_key] = _mask_extended_compact(
            bf_all[pt_key],
            achrom_morph=achrom_morph,
            compact_ratio=compact_ratio,
            field_names=field_names,
        )
    for col_i, k in enumerate(SED_CLASS_KEYS):
        table[:, col_i] = bf_all[k].astype(np.float32)
    surp = np.asarray(
        np.maximum(
            np.max(
                [evt_surprise(bf_all[k], fit_mask=fit_mask) for k in SED_RARE_KEYS],
                axis=0,
            ),
            0.0,
        ),
        dtype=np.float64,
    )
    return surp, table


@dataclass(frozen=True)
class _PhotTable:
    flux: Floats
    err: Floats
    valid: Bools


@dataclass(frozen=True)
class _PhotKnnBank:
    f_bank: Floats
    e_bank: Floats
    snr_edges: tuple[float, float]
    all_sorted: Floats
    terciles: tuple[Floats, ...]


def _phot_signed_snr(flux: Floats, err: Floats) -> Floats:
    ivar = 1.0 / np.maximum(err**2, 1e-24)
    return np.asarray(
        (flux * ivar).sum(axis=1) / np.sqrt(np.maximum(ivar.sum(axis=1), 1e-24)),
        dtype=np.float64,
    )


def _phot_chi2_chunk(
    fq: Floats,
    s0_sq: Floats,
    *,
    bank: tuple[Floats, Floats],
) -> Floats:
    iv0 = 1.0 / np.maximum(s0_sq, 1e-24)
    c_hat = np.maximum(
        0.0, ((iv0 * fq) @ bank[0].T) / np.maximum(iv0 @ (bank[0] ** 2).T, 1e-24)
    )
    ch = c_hat[:, :, None]
    diff = fq[:, None, :] - ch * bank[0][None, :, :]
    var_tot = s0_sq[:, None, :] + (ch * bank[1][None, :, :]) ** 2
    mat = np.sum((diff**2) / np.maximum(var_tot, 1e-24), axis=2)
    return np.asarray(np.where(c_hat > 0.0, mat, np.inf), dtype=np.float64)


def _phot_chi2_gpu_block(
    fq_t: torch.Tensor,
    s0_t: torch.Tensor,
    bank_t: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    b0, b0_sq, b1_sq = bank_t
    iv0 = 1.0 / s0_t.clamp(min=1e-24)
    c_hat = torch.clamp((iv0 * fq_t) @ b0.T / (iv0 @ b0_sq.T).clamp(min=1e-24), min=0.0)
    diff = fq_t[:, None, :] - c_hat[:, :, None] * b0[None, :, :]
    var_tot = s0_t[:, None, :] + (c_hat[:, :, None] ** 2) * b1_sq[None, :, :]
    mat = torch.sum((diff * diff) / var_tot.clamp(min=1e-24), dim=2)
    return torch.where(c_hat > 0.0, mat, math.inf)


def _phot_chi2_gpu_chunk(
    fq_t: torch.Tensor,
    s0_t: torch.Tensor,
    bank_t: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    k_eff: int,
    sc: Ints | None,
) -> Floats:
    b0_all, b0_sq_all, b1_sq_all = bank_t
    n_bank = b0_all.shape[0]
    best = torch.full(
        (fq_t.shape[0], k_eff), math.inf, dtype=torch.float32, device=fq_t.device
    )
    for j0 in range(0, n_bank, PHOT_KNN_BANK_TILE):
        j1 = min(n_bank, j0 + PHOT_KNN_BANK_TILE)
        mat = _phot_chi2_gpu_block(
            fq_t, s0_t, (b0_all[j0:j1], b0_sq_all[j0:j1], b1_sq_all[j0:j1])
        )
        if sc is not None:
            in_tile = np.flatnonzero((sc >= j0) & (sc < j1))
            if len(in_tile):
                mat[in_tile, sc[in_tile] - j0] = math.inf
        best = torch.topk(
            torch.cat([best, mat], dim=1), k_eff, dim=1, largest=False
        ).values
    return np.asarray(
        torch
        .where(torch.isfinite(best).all(dim=1), best.double().mean(dim=1), math.nan)
        .cpu()
        .numpy(),
        dtype=np.float64,
    )


@torch.inference_mode()
def _phot_chi2_knn_gpu(
    fq: Floats,
    s0_sq: Floats,
    bank: tuple[Floats, Floats],
    *,
    k_eff: int,
    self_cols: Ints | None,
) -> Floats:
    """Compute tiled FP32 profile-ML chi2 k-NN using FP64 row-normalised queries."""
    dev = torch.device("cuda", torch.cuda.current_device())
    with cuda_exact_fp32_matmul():
        q_scale = np.maximum(np.linalg.norm(fq, axis=1, keepdims=True), 1e-12)
        fq_n = np.asarray(fq / q_scale, dtype=np.float32)
        s0_n = np.asarray(s0_sq / (q_scale * q_scale), dtype=np.float32)
        b0_all = torch.as_tensor(bank[0], dtype=torch.float32, device=dev)
        bank_t = (
            b0_all,
            b0_all * b0_all,
            torch.as_tensor(bank[1] ** 2, dtype=torch.float32, device=dev),
        )
        out = np.full(len(fq), np.nan, dtype=np.float64)
        for st in range(0, len(fq), PHOT_KNN_CHUNK):
            ed = min(len(fq), st + PHOT_KNN_CHUNK)
            out[st:ed] = _phot_chi2_gpu_chunk(
                torch.as_tensor(fq_n[st:ed], dtype=torch.float32, device=dev),
                torch.as_tensor(s0_n[st:ed], dtype=torch.float32, device=dev),
                bank_t,
                k_eff=k_eff,
                sc=None if self_cols is None else self_cols[st:ed],
            )
        return out


def _phot_chi2_knn_raw(
    query: tuple[Floats, Floats],
    bank: tuple[Floats, Floats],
    *,
    k: int = PHOT_KNN_K,
    self_cols: Ints | None = None,
) -> Floats:
    """Return mean k-nearest profile-ML chi2 carrying both query and template errors."""
    fq, eq = query
    chi2_k = np.full(len(fq), np.nan, dtype=np.float64)
    k_eff = min(k, len(bank[0]) - (1 if self_cols is not None else 0))
    if len(fq) == 0 or k_eff < 1:
        return chi2_k
    s0_sq = eq**2 + (PHOT_KNN_SYS_FLOOR * np.abs(fq)) ** 2
    if torch.cuda.is_available() and len(fq) >= 64:  # noqa: PLR2004 GPU fast path.
        return _phot_chi2_knn_gpu(fq, s0_sq, bank, k_eff=k_eff, self_cols=self_cols)
    for st in range(0, len(fq), PHOT_KNN_CHUNK):
        ed = min(len(fq), st + PHOT_KNN_CHUNK)
        mat = _phot_chi2_chunk(fq[st:ed], s0_sq[st:ed], bank=bank)
        if self_cols is not None:
            has_self = self_cols[st:ed] >= 0
            if np.any(has_self):
                mat[np.flatnonzero(has_self), self_cols[st:ed][has_self]] = np.inf
        part = np.partition(mat, k_eff - 1, axis=1)[:, :k_eff]
        chi2_k[st:ed] = np.where(
            np.isfinite(part).all(axis=1), part.mean(axis=1), np.nan
        )
    return chi2_k


def _empirical_tail_z(ref_sorted: Floats, query_vals: Floats) -> Floats:
    """Map query chi2 to N(0, 1) via reference empirical ranks with smooth tail."""
    m = len(ref_sorted)
    out = np.full(len(query_vals), np.nan, dtype=np.float64)
    fin = np.isfinite(query_vals)
    if m < PHOT_KNN_MIN_BIN or not np.any(fin):
        return out
    q = query_vals[fin]
    pos = 0.5 * (
        np.searchsorted(ref_sorted, q, side="left")
        + np.searchsorted(ref_sorted, q, side="right")
    )
    p = np.clip((pos + 0.5) / (m + 1.0), 1e-6, 1.0 - 1e-6)
    z_bulk = np.asarray(norm.ppf(p), dtype=np.float64)
    r_max = float(ref_sorted[-1])
    scale_hi = max(r_max - float(np.median(ref_sorted)), 1e-6)
    z_top = float(norm.ppf((m + 0.5) / (m + 1.0)))
    out[fin] = np.where(
        q > r_max, z_top + np.log1p(np.maximum(q - r_max, 0.0) / scale_hi), z_bulk
    )
    return out


def _resolve_phot_cols(cols_in: list[int], ref: _PhotTable) -> tuple[int, ...]:
    """Return maximal subset of cols_in with enough high-SNR reference templates."""
    cols = list(cols_in)
    col_counts = ref.valid.sum(axis=0)
    while len(cols) >= MIN_SED_BANDS:
        sub = ref.valid[:, cols]
        n_miss = (~sub).sum(axis=1)
        has_all = n_miss == 0
        n_all = int(np.sum(has_all))
        if n_all >= PHOT_KNN_MIN_BANK:
            s_snr = _phot_signed_snr(
                ref.flux[has_all][:, cols], ref.err[has_all][:, cols]
            )
            if int(np.sum(s_snr >= PHOT_KNN_BANK_SNR)) >= PHOT_KNN_MIN_BANK:
                return tuple(cols)
        # Maximize joint overlap, breaking ties by dropping the rarest band.
        joint = n_all + (~sub[n_miss == 1]).sum(axis=0)
        counts = col_counts[cols]
        cols.pop(int(np.lexsort((counts, -joint))[0]))
    return ()


def _build_phot_terciles(
    cal_snr: Floats, cal_chi2: Floats
) -> tuple[tuple[float, float], Floats, tuple[Floats, ...]] | None:
    fin_cal = np.isfinite(cal_chi2)
    if int(np.sum(fin_cal)) < PHOT_KNN_MIN_CAL:
        return None
    q33, q67 = (
        float(v) for v in np.percentile(cal_snr[fin_cal], [33.33, 66.67]).tolist()
    )
    bins = np.digitize(cal_snr, [q33, q67])
    terciles = tuple(np.sort(cal_chi2[fin_cal & (bins == b)]) for b in range(3))
    return (q33, q67), np.sort(cal_chi2[fin_cal]), terciles


def _select_phot_templates(
    f_r: Floats, e_r: Floats, s_snr: Floats, *, rng: np.random.Generator
) -> tuple[Ints, Floats, Floats] | None:
    hi = np.flatnonzero(s_snr >= PHOT_KNN_BANK_SNR)
    f_pos = np.clip(f_r[hi], 0.0, None)
    bnorm = np.linalg.norm(f_pos, axis=1, keepdims=True)
    keep = bnorm[:, 0] > 0.0
    hi, f_pos, bnorm = hi[keep], f_pos[keep], bnorm[keep]
    if len(hi) < PHOT_KNN_MIN_BANK:
        return None
    if len(hi) > PHOT_KNN_MAX_BANK:
        sel = np.sort(rng.choice(len(hi), size=PHOT_KNN_MAX_BANK, replace=False))
        hi, f_pos, bnorm = hi[sel], f_pos[sel], bnorm[sel]
    return hi, f_pos / bnorm, e_r[hi] / bnorm


def _fit_phot_bank(
    ref: _PhotTable, cols: tuple[int, ...], *, seed: int
) -> _PhotKnnBank | None:
    ref_rows = np.flatnonzero(ref.valid[:, list(cols)].all(axis=1))
    f_r, e_r = ref.flux[ref_rows][:, list(cols)], ref.err[ref_rows][:, list(cols)]
    s_snr = _phot_signed_snr(f_r, e_r)
    rng = np.random.default_rng(seed)
    picked = _select_phot_templates(f_r, e_r, s_snr, rng=rng)
    cal_idx = np.flatnonzero(s_snr >= PHOT_KNN_QUERY_SNR)
    if picked is None or len(cal_idx) < PHOT_KNN_MIN_CAL:
        return None
    if len(cal_idx) > PHOT_KNN_MAX_CAL:
        cal_idx = np.sort(rng.choice(cal_idx, size=PHOT_KNN_MAX_CAL, replace=False))
    bank_pos = np.full(len(f_r), -1, dtype=np.intp)
    bank_pos[picked[0]] = np.arange(len(picked[0]), dtype=np.intp)
    cal = _build_phot_terciles(
        s_snr[cal_idx],
        _phot_chi2_knn_raw(
            (f_r[cal_idx], e_r[cal_idx]),
            (picked[1], picked[2]),
            self_cols=bank_pos[cal_idx],
        ),
    )
    if cal is None:
        return None
    return _PhotKnnBank(
        f_bank=picked[1],
        e_bank=picked[2],
        snr_edges=cal[0],
        all_sorted=cal[1],
        terciles=cal[2],
    )


def _phot_table(band_phot: AnyFloats, n_sed: int) -> _PhotTable:
    core = np.asarray(band_phot[:, :n_sed, :], dtype=np.float64)
    flux, err = core[:, :, 0], core[:, :, 1]
    valid = np.isfinite(flux) & np.isfinite(err) & (err > 0.0)
    return _PhotTable(flux=flux, err=err, valid=valid)


def _score_phot_rows(
    rows: Ints,
    blind: _PhotTable,
    *,
    cols: tuple[int, ...],
    bank: _PhotKnnBank,
) -> tuple[Ints, Floats]:
    col_list = list(cols)
    fq, eq = blind.flux[rows][:, col_list], blind.err[rows][:, col_list]
    signed_snr = _phot_signed_snr(fq, eq)
    q_ok = np.flatnonzero(signed_snr >= PHOT_KNN_QUERY_SNR)
    if len(q_ok) == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)
    chi2_q = _phot_chi2_knn_raw((fq[q_ok], eq[q_ok]), (bank.f_bank, bank.e_bank))
    bins = np.digitize(signed_snr[q_ok], list(bank.snr_edges))
    z_local = np.full(len(q_ok), np.nan, dtype=np.float64)
    for b_id, terc in enumerate(bank.terciles):
        bm = bins == b_id
        if np.any(bm):
            ref_s = terc if len(terc) >= PHOT_KNN_MIN_BIN else bank.all_sorted
            z_local[bm] = _empirical_tail_z(ref_s, chi2_q[bm])
    return rows[q_ok], z_local


def _phot_chi2_knn_ood(
    ref_arch: ExtractedArchive, blind_arch: ExtractedArchive, *, seed: int = 42
) -> Floats:
    """Return empirical LOO-calibrated multi-band photometric chi2 k-NN z-scores."""
    out = np.full(len(blind_arch.sample_ids), np.nan, dtype=np.float64)
    if ref_arch.band_phot is None or blind_arch.band_phot is None:
        return out
    n_sed = min(
        len(SED_BANDS), ref_arch.band_phot.shape[1], blind_arch.band_phot.shape[1]
    )
    if n_sed < MIN_SED_BANDS:
        return out
    ref = _phot_table(ref_arch.band_phot, n_sed)
    blind = _phot_table(blind_arch.band_phot, n_sed)
    pats, inv = np.unique(blind.valid, axis=0, return_inverse=True)
    banks: dict[tuple[int, ...], _PhotKnnBank | None] = {}
    for p_i, pat in enumerate(pats):
        cols = _resolve_phot_cols(np.flatnonzero(pat).tolist(), ref)
        if not cols:
            continue
        if cols not in banks:
            banks[cols] = _fit_phot_bank(ref, cols, seed=seed)
        bank = banks[cols]
        if bank is not None:
            hit_rows, z_vals = _score_phot_rows(
                np.flatnonzero(inv == p_i), blind, cols=cols, bank=bank
            )
            out[hit_rows] = z_vals
    return out


def _miri_pair_colour(
    arch: ExtractedArchive,
    ref_col: int,
    target_col: int,
    *,
    allow_f444w_limit: bool = False,
) -> Floats:
    if arch.band_phot is None:
        return np.full(len(arch.sample_ids), np.nan, dtype=np.float64)
    bp = arch.band_phot.astype(np.float64)
    f444, e444 = bp[:, ref_col, 0], bp[:, ref_col, 1]
    f_m, e_m = bp[:, target_col, 0], bp[:, target_col, 1]
    has_m = (
        np.isfinite(f_m) & np.isfinite(e_m) & (e_m > 0.0) & (f_m > MIRI_MIN_SNR * e_m)
    )
    has_444_err = np.isfinite(e444) & (e444 > 0.0)
    if allow_f444w_limit:
        seen = has_m & has_444_err
        denom = np.where(
            np.isfinite(f444),
            np.maximum(f444, MIRI_MIN_SNR * e444),
            MIRI_MIN_SNR * e444,
        )
    else:
        seen = has_m & has_444_err & np.isfinite(f444) & (f444 > MIRI_MIN_SNR * e444)
        denom = f444
    safe_num = np.where(seen, f_m, 1.0)
    safe_den = np.where(seen, denom, 1.0)
    return np.where(seen, np.log(safe_num / safe_den), np.nan)


def _n_nircam_det(arch: ExtractedArchive) -> Ints:
    n = len(arch.sample_ids)
    if arch.band_phot is None:
        return np.zeros(n, dtype=np.intp)
    n_sed = min(len(SED_BANDS), arch.band_phot.shape[1])
    bp = np.asarray(arch.band_phot[:, :n_sed, :], dtype=np.float64)
    ok = np.isfinite(bp[..., 0]) & np.isfinite(bp[..., 1]) & (bp[..., 1] > 0.0)
    return np.asarray(
        np.sum(ok & (bp[..., 0] >= MIRI_MIN_SNR * bp[..., 1]), axis=1), dtype=np.intp
    )


def _miri_pair_tension(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    ref_col: int,
    target_col: int,
) -> Floats:
    m_ref, m_bl = ref_arch.achrom_morph, blind_arch.achrom_morph
    c_ref = _miri_pair_colour(ref_arch, ref_col, target_col, allow_f444w_limit=False)
    ok = np.isfinite(c_ref)
    fids = _field_ids(ref_arch.field_names)
    if (
        m_ref is None
        or m_bl is None
        or int(np.sum(ok)) < MIRI_MIN_REF_ROWS
        or len(np.unique(fids[ok])) < MIRI_MIN_REF_FIELDS
    ):
        return np.full(len(blind_arch.sample_ids), np.nan, dtype=np.float64)
    model = NonCircularTensionMLP(n_splits=TENSION_SPLITS, seed=42).fit(
        m_ref[ok], c_ref[ok], groups=fids[ok]
    )
    c_exact = _miri_pair_colour(
        blind_arch, ref_col, target_col, allow_f444w_limit=False
    )
    c_lim = _miri_pair_colour(blind_arch, ref_col, target_col, allow_f444w_limit=True)
    is_lim = np.isfinite(c_lim) & ~np.isfinite(c_exact)
    y_med = float(model.target_median[0])
    if np.any(is_lim):
        # Compare NIRCam-dark limits against the training median, not noisy MLP output.
        c_lim = np.where(is_lim & (c_lim <= y_med), np.nan, c_lim)
    dark_nircam = _n_nircam_det(blind_arch) < NIRCAM_DARK_MIN_BANDS
    return model.score_signed(m_bl, c_lim, use_median_mask=is_lim | dark_nircam)


def _miri_tension(ref_arch: ExtractedArchive, blind_arch: ExtractedArchive) -> Floats:
    """Score univariate dual-beam MIRI colours given morphology."""
    pairs = (
        PHOT_MIRI_REF_PAIRS
        if (
            ref_arch.band_phot is not None
            and blind_arch.band_phot is not None
            and ref_arch.band_phot.shape[1] == len(PHOT_BANDS)
            and blind_arch.band_phot.shape[1] == len(PHOT_BANDS)
        )
        else (PHOT_MIRI_REF_PAIRS[0],)
    )
    scores = [
        _miri_pair_tension(ref_arch, blind_arch, ref_col=rc, target_col=tc)
        for rc, tc in pairs
    ]
    stacked = np.stack(scores, axis=0)
    any_fin = np.any(np.isfinite(stacked), axis=0)
    out = np.full(len(blind_arch.sample_ids), np.nan, dtype=np.float64)
    if np.any(any_fin):
        out[any_fin] = np.nanmax(stacked[:, any_fin], axis=0)
    return out


def _pair_surprisal(steer: _SteeredArchives) -> Floats:
    """Fit concept pairs on reference latents alone, with artefact latents masked."""
    valid = np.ones(steer.sae.dict_size, dtype=np.bool_)
    valid[steer.art_latents.cpu().numpy()] = False
    # Top-k pads short rows with zero-valued latents, which are not active.
    active = [
        idx[vals > 0.0].tolist()
        for idx, vals in zip(
            steer.ref.top_idx.numpy(), steer.ref.top_vals.numpy(), strict=True
        )
    ]
    model = ConceptPairSurprisal(steer.sae.dict_size).fit(active, valid_latents=valid)
    b_idx = steer.blind.top_idx.numpy()
    b_vals = steer.blind.top_vals.numpy()
    out = np.empty(len(b_idx), dtype=np.float64)
    for i in range(len(b_idx)):
        v = b_vals[i]
        nz = v > 0.0
        out[i] = model.score_one(
            list(zip(b_idx[i, nz].tolist(), v[nz].tolist(), strict=True))
        )
    return out


def _stratified_groups(fids: Ints, strata: Ints | None) -> Ints:
    groups = fids * STRATA_SLOTS
    if strata is None:
        return groups
    # Merge sparse coverage strata into the field's dominant stratum so a single
    # rare object never disables stratification for the whole field.
    for fid in np.unique(fids):
        f_rows = np.flatnonzero(fids == fid)
        sub = strata[f_rows].copy()
        vals, counts = np.unique(sub, return_counts=True)
        if len(vals) > 1:
            major = vals[int(np.argmax(counts))]
            for v, c in zip(vals, counts, strict=True):
                if int(c) < MIN_STRATUM_ROWS:
                    sub[sub == v] = major
            if len(np.unique(sub)) > 1:
                groups[f_rows] = fid * STRATA_SLOTS + sub
    return groups


def _stratum_pvals(live: Floats, live_fin: Bools, rows: Ints) -> Floats:
    sub_fin = live_fin[:, rows]
    if bool(sub_fin.all()):
        return np.asarray(
            rankdata(-live[:, rows], axis=1) / (len(rows) + 1.0), dtype=np.float64
        )
    # Missing axes contribute -2 ln(exp(-1)) = 2.0 = E[chi2_2], keeping dof fixed.
    p_val = np.full((len(live), len(rows)), math.exp(-1.0), dtype=np.float64)
    for k in range(len(live)):
        ok_k = sub_fin[k]
        if np.any(ok_k):
            p_val[k, ok_k] = rankdata(-live[k, rows[ok_k]]) / (int(ok_k.sum()) + 1.0)
    return p_val


def _fuse_components_by_field(
    components: Floats,
    fids: Ints,
    *,
    weights: Floats | None = None,
    strata: Ints | None = None,
) -> Floats:
    """Fuse (K, N) scores into weighted Fisher -log10 p within field/coverage strata."""
    # The components are correlated, so the result orders objects but is not a
    # calibrated p-value.
    if components.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)
    fin = np.isfinite(components)
    hi = np.where(fin, components, -np.inf).max(axis=1)
    lo = np.where(fin, components, np.inf).min(axis=1)
    mask = np.any(fin, axis=1) & (hi > lo)
    live, live_fin = components[mask], fin[mask]
    stat = np.zeros(components.shape[1], dtype=np.float64)
    if len(live) == 0:
        return stat
    w = (
        np.ones(len(live), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)[mask]
    )
    groups = _stratified_groups(fids, strata)
    for grp in np.unique(groups):
        rows = np.flatnonzero(groups == grp)
        stat[rows] = -2.0 * (w @ np.log(_stratum_pvals(live, live_fin, rows)))
    return np.asarray(
        -chi2.logsf(stat, 2.0 * float(np.sum(w))) / math.log(10.0), np.float64
    )


@dataclass(frozen=True)
class _BlindScores:
    """Hold per-axis surprises, the fused score, and artefact flags for blind rows."""

    ax1: Floats
    ax2: Floats
    ax3: Floats
    ax4: Floats
    ax_patch: Floats
    components: Floats
    combined: Floats
    ranks: Ints
    rho_art: Floats
    quarantine: Bools
    fids: Ints
    sae_rho: Floats | None = None
    spike: Floats | None = None
    sed_lnb: Float32s | None = None
    phot_ood: Floats | None = None
    u_cohort_dist: Floats | None = None
    veto_proba: Floats | None = None
    has_hst: Bools | None = None
    e3c_cols: tuple[str, ...] = ()
    miri_tension: Floats | None = None
    lobo_ood: Floats | None = None
    opt_tension: Floats | None = None


def _rank_descending(scores: Floats, *, quarantine: Bools | None = None) -> Ints:
    if quarantine is None or not np.any(quarantine):
        order = np.argsort(-scores, kind="stable")
    else:
        # Rank clean rows 1..N_clean first so report and recovery ranks match.
        order = np.lexsort((-scores, quarantine.astype(np.int8)))
    ranks = np.empty(len(order), dtype=np.intp)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.intp)
    return ranks


def _coverage_strata(
    blind_arch: ExtractedArchive, *, has_hst: Bools | None = None
) -> Ints:
    has_sw = np.any(blind_arch.phot_vec[:, :2] != 0.0, axis=1).astype(np.intp)
    has_lw = np.any(blind_arch.phot_vec[:, 2:] != 0.0, axis=1).astype(np.intp)
    has_med = (blind_arch.u_obs[:, 8] >= 4.0).astype(np.intp)  # noqa: PLR2004 Medium-band survey threshold.
    has_miri = (blind_arch.u_obs[:, 9] > 0.0).astype(np.intp)
    base = has_sw * 8 + has_lw * 4 + has_med * 2 + has_miri
    if has_hst is not None and np.any(has_hst):
        base = base + has_hst.astype(np.intp) * 16
    return np.asarray(base, dtype=np.intp)


def _flag_field_bursts(
    xyz: Floats,
    rows: Ints,
    *,
    clean_mask: Bools,
    is_top: Bools,
    rho_art: Floats,
) -> list[int]:
    tree = cKDTree(xyz)
    chord = chord_from_arcsec(BURST_RADIUS_ARCSEC)
    p_crit = BURST_FWER / float(len(rows))
    p_hit = max(BURST_TOP_FRAC, float(np.mean(is_top[clean_mask])))
    clean_rho = rho_art[rows[clean_mask]]
    fin_clean = clean_rho[np.isfinite(clean_rho)]
    if len(fin_clean) == 0:
        return []
    rho_q75 = float(np.quantile(fin_clean, 0.75))
    flagged: list[int] = []
    for loc in np.flatnonzero(is_top).tolist():
        nbrs = np.asarray(tree.query_ball_point(xyz[loc], r=chord), dtype=np.intp)
        hit_nbrs = nbrs[is_top[nbrs]]
        if (
            len(hit_nbrs) >= BURST_MIN_HITS
            and (n_other := int(np.sum(clean_mask[nbrs])) - 1) > 0
            and float(binom.sf(len(hit_nbrs) - 2, n_other, p_hit)) < p_crit
        ):
            hit_rho = rho_art[rows[hit_nbrs]]
            fin_hit = hit_rho[np.isfinite(hit_rho)]
            if len(fin_hit) > 0 and float(np.median(fin_hit)) > rho_q75:
                flagged.append(int(rows[loc]))
    return flagged


def _spatial_burst_quarantine(
    blind_arch: ExtractedArchive,
    *,
    fids: Ints,
    combined: Floats,
    rho_art: Floats,
    quarantine: Bools,
) -> Bools:
    """Flag 30-arcsec bursts of top-1% hits carrying elevated rho_art."""
    # ponytail: skips fields with <800 clean finite rows. Add Gaia G<14 harvest masking.
    out = quarantine.copy()
    min_clean = int(BURST_MIN_HITS / BURST_TOP_FRAC)
    finite_sky = (
        np.isfinite(blind_arch.ra_deg)
        & np.isfinite(blind_arch.dec_deg)
        & np.isfinite(combined)
    )
    for fid in np.unique(fids):
        rows = np.flatnonzero((fids == fid) & finite_sky)
        clean_mask = ~quarantine[rows]
        if int(np.sum(clean_mask)) < min_clean:
            continue
        top_cut = float(
            np.nanquantile(combined[rows[clean_mask]], 1.0 - BURST_TOP_FRAC)
        )
        is_top = clean_mask & (combined[rows] >= top_cut)
        if int(np.sum(is_top)) < BURST_MIN_HITS:
            continue
        xyz = sky_xyz(blind_arch.ra_deg[rows], blind_arch.dec_deg[rows])
        out[
            _flag_field_bursts(
                xyz, rows, clean_mask=clean_mask, is_top=is_top, rho_art=rho_art
            )
        ] = True
    return out


def _assemble_scores(
    blind_arch: ExtractedArchive,
    steer: _SteeredArchives,
    components: Floats,
    *,
    sed_lnb: Float32s | None = None,
    phot_ood: Floats | None = None,
) -> _BlindScores:
    fids = _field_ids(blind_arch.field_names, offset=BLIND_FIELD_OFFSET)
    sae_rho = steer.blind.rho_art.numpy().astype(np.float64)
    spike = (
        np.clip(blind_arch.spike.astype(np.float64), 0.0, 1.0)
        if blind_arch.spike is not None
        else np.zeros(len(sae_rho), dtype=np.float64)
    )
    rho_art = np.maximum(sae_rho, spike) if blind_arch.spike is not None else sae_rho
    # NIRSpec gallery targets rare sources (LRDs, lenses), so gallery distance is kept
    # in ax3 for twin matching but omitted from the anomaly rank fusion.
    combined = _fuse_components_by_field(
        components[list(FUSED_COMPONENTS)],
        fids,
        weights=FAMILY_WEIGHTS,
        strata=_coverage_strata(blind_arch),
    ) * (1.0 - ART_RHO_PENALTY * rho_art)
    quarantine = _spatial_burst_quarantine(
        blind_arch,
        fids=fids,
        combined=combined,
        rho_art=rho_art,
        quarantine=steer.blind.quarantine.numpy().astype(np.bool_),
    )
    return _BlindScores(
        ax1=np.maximum(evt_surprise(components[0]), components[1]),
        ax2=components[3],
        ax3=evt_surprise(components[4]),
        ax4=np.maximum(components[5], components[6]),
        ax_patch=components[2],
        components=components,
        combined=combined,
        ranks=_rank_descending(combined, quarantine=quarantine),
        rho_art=rho_art,
        quarantine=quarantine,
        fids=fids,
        sae_rho=sae_rho,
        spike=spike,
        sed_lnb=sed_lnb,
        phot_ood=phot_ood,
    )


def _recovery_without_templates(
    blind_arch: ExtractedArchive,
    steer: _SteeredArchives,
    components: Floats,
    *,
    learned_tension: Floats,
) -> dict[str, dict[str, Any]]:
    bare = components.copy()
    bare[COMPONENT_NAMES.index("ax4_tension")] = learned_tension
    alt = _assemble_scores(blind_arch, steer, bare)
    return _match_known_targets(
        blind_arch.ra_deg, blind_arch.dec_deg, alt.ranks, quarantine=alt.quarantine
    )


class _TensionParts(NamedTuple):
    learned: Floats
    phot_ood: Floats
    opt_tension: Floats
    miri_tension: Floats
    tension_r2: float


def _learned_tension_parts(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    fit_mask: Bools | None = None,
) -> _TensionParts:
    n = len(blind_arch.sample_ids)
    opt_t, tension_r2 = _tension_scores(ref_arch, blind_arch)
    miri_t = _miri_tension(ref_arch, blind_arch)
    phot_ood = _phot_chi2_knn_ood(ref_arch, blind_arch)
    learned = np.asarray(
        np.max(
            [
                evt_surprise(opt_t, fit_mask=fit_mask),
                evt_surprise(miri_t, fit_mask=fit_mask),
                evt_surprise(phot_ood, fit_mask=fit_mask),
                np.zeros(n, dtype=np.float64),
            ],
            axis=0,
        ),
        dtype=np.float64,
    )
    return _TensionParts(learned, phot_ood, opt_t, miri_t, tension_r2)


def _score_blind(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    steer: _SteeredArchives,
    *,
    nirspec_gallery_path: Path | None,
) -> tuple[_BlindScores, dict[str, Any]]:
    """Score all axes and return them with the diagnostics for the report."""
    n = len(blind_arch.sample_ids)
    patch = _midpc_surprise(ref_arch.z_patch, blind_arch.z_patch, n)
    if blind_arch.patch_peak is not None:
        patch = np.maximum(patch, evt_surprise(blind_arch.patch_peak))
    spec, gallery = _spectral_ood(blind_arch, nirspec_gallery_path)
    t_parts = _learned_tension_parts(ref_arch, blind_arch)
    cohort, _, cohort_nan = _cohort_ood(
        ref_arch, blind_arch, z_ref=steer.z_ref, z_blind=steer.z_blind
    )
    sed_surp, sed_lnb = _sed_bayes_table(
        blind_arch.band_phot, n, achrom_morph=blind_arch.achrom_morph
    )
    # Separate calibration per map stops z_chi2 from drowning out the other three.
    components = np.stack([
        cohort,
        np.max(
            [
                _midpc_surprise(steer.z_ref, steer.z_blind, n),
                _midpc_surprise(ref_arch.z_layers, blind_arch.z_layers, n),
                _midpc_surprise(ref_arch.z_band, blind_arch.z_band, n),
            ],
            axis=0,
        ),
        patch,
        np.max([evt_surprise(c) for c in blind_arch.e3c_scores.T], axis=0),
        spec,
        np.maximum(t_parts[0], sed_surp),
        np.maximum(
            evt_surprise(steer.blind.r_sae.numpy()),
            evt_surprise(_pair_surprisal(steer)),
        ),
    ])
    return _assemble_scores(
        blind_arch, steer, components, sed_lnb=sed_lnb, phot_ood=t_parts[1]
    ), {
        "tension_r2": round(t_parts[4], 4),
        "ax3_gallery": gallery,
        "cohort_nan": cohort_nan,
        "recovery_without_templates": _recovery_without_templates(
            blind_arch, steer, components, learned_tension=t_parts[0]
        ),
    }


def _report_row(
    blind_arch: ExtractedArchive, scores: _BlindScores, idx: int
) -> dict[str, Any]:
    return {
        "sample_id": blind_arch.sample_ids[idx],
        "field": blind_arch.field_names[idx],
        "ra_deg": round(float(blind_arch.ra_deg[idx]), 6),
        "dec_deg": round(float(blind_arch.dec_deg[idx]), 6),
        "combined": round(float(scores.combined[idx]), 3),
        "combined_rank": int(scores.ranks[idx]),
        "axes": [
            round(float(ax[idx]), 2)
            for ax in (scores.ax1, scores.ax2, scores.ax3, scores.ax4)
        ],
        "ax_patch": round(float(scores.ax_patch[idx]), 2),
        "rho_art": round(float(scores.rho_art[idx]), 3),
        "quarantine": bool(scores.quarantine[idx]),
    }


def _attach_optional_score_fields(
    payload: dict[str, Any], blind_arch: ExtractedArchive, scores: _BlindScores
) -> None:
    if blind_arch.band_phot is not None:
        payload["band_phot"] = blind_arch.band_phot
    if blind_arch.compact_ratio is not None:
        payload["compact_ratio"] = np.asarray(
            blind_arch.compact_ratio, dtype=np.float32
        )
    if scores.sed_lnb is not None:
        payload["sed_lnb"] = scores.sed_lnb
        payload["sed_keys"] = np.array(SED_CLASS_KEYS)
    if scores.e3c_cols:
        payload["e3c_cols"] = np.array(scores.e3c_cols, dtype=np.str_)
    if scores.has_hst is not None:
        payload["has_hst"] = scores.has_hst.astype(np.bool_)
    for key in (
        "sae_rho",
        "spike",
        "phot_ood",
        "u_cohort_dist",
        "veto_proba",
        "miri_tension",
        "lobo_ood",
        "opt_tension",
    ):
        val = getattr(scores, key)
        if val is not None:
            payload[key] = np.asarray(val, dtype=np.float32)


def _save_blind_scores(
    dst: Path,
    blind_arch: ExtractedArchive,
    scores: _BlindScores,
    *,
    summary: dict[str, Any],
) -> None:
    payload: dict[str, Any] = {
        "sample_id": np.array(blind_arch.sample_ids),
        "field": np.array(blind_arch.field_names),
        "ra_deg": blind_arch.ra_deg,
        "dec_deg": blind_arch.dec_deg,
        "ax1": scores.ax1,
        "ax2": scores.ax2,
        "ax3": scores.ax3,
        "ax4": scores.ax4,
        "ax_patch": scores.ax_patch,
        "components": scores.components.T,
        "component_names": np.array(COMPONENT_NAMES),
        "rho_art": scores.rho_art,
        "quarantine": scores.quarantine,
        "combined": scores.combined,
        "rank": scores.ranks,
        "e3c_scores": blind_arch.e3c_scores,
        "phot_vec": blind_arch.phot_vec,
        "u_obs": blind_arch.u_obs,
        "cache_version": np.int64(CACHE_VERSION),
        "git_sha": np.array(git_sha()),
    }
    if "ref_overlap_dropped" in summary:
        payload["ref_overlap_dropped"] = np.int64(int(summary["ref_overlap_dropped"]))
    prov = {
        k: v
        for k, v in summary.items()
        if k not in {"recovery_without_templates", "field_counts"}
    }
    if prov:
        payload["provenance_json"] = np.array(json.dumps(prov, sort_keys=True))
    _attach_optional_score_fields(payload, blind_arch, scores)
    with written(dst) as tmp, tmp.open("wb") as fh:
        np.savez_compressed(fh, **payload)


def _write_blind_outputs(  # noqa: PLR0913 Explicit report output controls.
    work_dir: Path,
    blind_arch: ExtractedArchive,
    *,
    scores: _BlindScores,
    summary: dict[str, Any],
    gold_catalog_path: Path | None,
    include_audit_lane: bool = False,
) -> dict[str, Any]:
    _save_blind_scores(
        work_dir / "blind_scores.npz", blind_arch, scores, summary=summary
    )
    penalty = 1.0 - ART_RHO_PENALTY * scores.rho_art
    clean = ~scores.quarantine
    q_combined = np.where(clean, scores.combined, -np.inf)
    # Each of these axes finds rare sources that the fused score ranks too low.
    q_e3c, q_tension = (
        np.where(clean, scores.components[COMPONENT_NAMES.index(k)] * penalty, -np.inf)
        for k in ("ax2_e3c", "ax4_tension")
    )
    q = split_budget_queue(
        q_combined,
        q_e3c,
        q_tension,
        blind_arch.z_cls,
        total=min(TOP_SHORTLIST, len(blind_arch.sample_ids)),
        group_ids=scores.fids,
    )
    top_rows = [
        {
            "rank": r_i,
            "lane": str(lane),
            **_report_row(blind_arch, scores, int(idx)),
        }
        for r_i, (idx, lane) in enumerate(
            zip(q["index"].tolist(), q["lane"].tolist(), strict=True), start=1
        )
    ]
    if include_audit_lane:
        top_rows = _append_audit_lane(
            top_rows,
            blind_arch,
            scores,
            total_budget=min(TOP_SHORTLIST, len(blind_arch.sample_ids)),
        )
    flagged = np.flatnonzero(scores.quarantine)
    flagged = flagged[np.argsort(scores.ranks[flagged])]
    report = {
        **summary,
        "n_blind": len(blind_arch.sample_ids),
        "quarantined": len(flagged),
        "flagged_objects": [
            _report_row(blind_arch, scores, int(i)) for i in flagged[:FLAGGED_PREVIEW]
        ],
        "known_blind_recovery": _match_known_targets(
            blind_arch.ra_deg,
            blind_arch.dec_deg,
            scores.ranks,
            quarantine=scores.quarantine,
        ),
        "top20_preview": top_rows[:20],
        "top200_shortlist": top_rows,
    }
    if gold_catalog_path is not None:
        report["gold_recovery"] = _score_gold_catalog(
            gold_catalog_path,
            blind_arch,
            ranks=scores.ranks,
            quarantine=scores.quarantine,
        )
    with written(work_dir / "blind_discovery_report.json") as tmp:
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _init_engine4_summary(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    seed: int,
    min_sep: float,
) -> dict[str, Any]:
    return {
        "seed": seed,
        "n_ref": len(ref_arch.sample_ids),
        "field_counts": {
            "ref": dict(sorted(Counter(ref_arch.field_names).items())),
            "blind": dict(sorted(Counter(blind_arch.field_names).items())),
        },
        "min_ref_blind_sep_arcsec": round(min_sep, 2),
    }


def run_engine4_and_blind(  # noqa: PLR0913 The public runner has optional inputs.
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    nirspec_gallery_path: Path | None,
    work_dir: Path,
    sae_steps: int = DEFAULT_SAE_STEPS,
    gold_catalog_path: Path | None = None,
    allow_overlap: bool = False,
    seed: int = 42,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit Engine 4 on the reference archive and rank the blind fields out of sample.

    Returns:
        The report that is also written to `blind_discovery_report.json`.

    Raises:
        ValueError: If an archive is empty.
    """
    if not ref_arch.sample_ids or not blind_arch.sample_ids:
        msg = (
            f"Need objects in both archives, got {len(ref_arch.sample_ids)} reference "
            f"and {len(blind_arch.sample_ids)} blind."
        )
        raise ValueError(msg)
    min_sep = _verify_sky_disjoint(ref_arch, blind_arch, allow_overlap=allow_overlap)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    steer = _steer_archives(
        ref_arch, blind_arch, sae_steps=sae_steps, dev=dev, seed=seed
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    with written(work_dir / "sae_16k.pt") as tmp:
        torch.save(steer.sae.state_dict(), tmp)
    scores, diagnostics = _score_blind(
        ref_arch, blind_arch, steer, nirspec_gallery_path=nirspec_gallery_path
    )
    summary: dict[str, Any] = {
        **_init_engine4_summary(ref_arch, blind_arch, seed=seed, min_sep=min_sep),
        "sae_loss": steer.sae_loss,
        "artifact_latents": int(steer.art_latents.numel()),
        **diagnostics,
    }
    if provenance:
        summary.update(provenance)
    return _write_blind_outputs(
        work_dir,
        blind_arch,
        scores=scores,
        summary=summary,
        gold_catalog_path=gold_catalog_path,
    )


@dataclass(frozen=True)
class V7PhysBundle:
    """Hold seed-invariant v7 physics scores shared across ensemble backbone seeds."""

    learned_tension: Floats
    phot_ood: Floats
    opt_tension: Floats
    miri_tension: Floats
    tension_r2: float
    lobo_ood: Floats
    sed_surp: Floats
    sed_lnb: Float32s
    has_hst: Bools | None
    n_phys_ref: int = 0


@dataclass(frozen=True)
class Engine4V7Options:
    """Configure SAE-free v7 Engine 4 scoring, LSO veto, HST sidecar, and lanes."""

    work_dir: Path
    gold_catalog_path: Path | None = None
    allow_overlap: bool = False
    seed: int = 42
    mahal_unit_norm: bool = False
    hst_sidecar_ref: Path | None = None
    hst_sidecar_blind: Path | None = None
    veto_model: PhysicalArtifactVeto | None = None
    band_match_ref: bool = False
    phys_ref_arch: ExtractedArchive | None = None
    provenance: dict[str, Any] | None = None
    phys_bundle: V7PhysBundle | None = None


def _uncontradicted_red_peak(
    bp: Floats, ok: Bools, top_col: Ints, *, lam: Floats
) -> Bools:
    """Return True when a >=3.5 um peak has no deeper redder-band non-detection."""
    lam_star = lam[top_col]
    f_star = bp[np.arange(len(bp)), top_col, 0]
    red_contra = (
        ok
        & (lam[None, :] > lam_star[:, None] + 0.05)
        & (np.maximum(bp[..., 0], 0.0) + 3.0 * bp[..., 1] < 0.30 * f_star[:, None])
    )
    return np.asarray(
        (lam_star >= VETO_REDDEST_GUARD_UM) & ~np.any(red_contra, axis=1),
        dtype=np.bool_,
    )


def _veto_cr_band_stats(
    band_phot: AnyFloats | None, n: int
) -> tuple[Floats, Floats, Floats]:
    zeros = np.zeros(n, dtype=np.float64)
    if band_phot is None:
        return zeros, zeros.copy(), zeros.copy()
    n_sed = min(len(SED_BANDS), band_phot.shape[1])
    bp = np.asarray(band_phot[:, :n_sed, :], dtype=np.float64)
    ok = np.isfinite(bp[..., 0]) & np.isfinite(bp[..., 1]) & (bp[..., 1] > 0.0)
    snr = np.where(
        ok,
        np.maximum(
            np.where(ok, bp[..., 0], 0.0)
            / np.maximum(np.where(ok, bp[..., 1], 1.0), 1e-12),
            0.0,
        ),
        0.0,
    )
    order = np.argsort(snr, axis=1)
    snr1 = snr[np.arange(n), order[:, -1]]
    snr2 = snr[np.arange(n), order[:, -2]] if n_sed >= MIN_MULTIBAND_COUNT else zeros
    is_red = _uncontradicted_red_peak(bp, ok, order[:, -1], lam=SED_LAM_UM[:n_sed])
    cr_ok = (np.sum(ok, axis=1) >= 3) & (snr1 > 5.0) & ~is_red  # noqa: PLR2004 >=3 bands, >5s.
    s_tot = np.sum(snr, axis=1)
    return (
        np.sum(ok & (snr >= 3.0), axis=1).astype(np.float64),  # noqa: PLR2004 3-sigma det.
        np.where(cr_ok & (s_tot > 5.0), snr1 / np.maximum(s_tot, 1e-6), 0.0),  # noqa: PLR2004 >5s.
        np.where(cr_ok, np.log1p(snr1) - np.log1p(snr2), 0.0),
    )


def build_physical_veto_features(arch: ExtractedArchive) -> Floats:
    """Build strictly instrumental & brightness-invariant 14-D artefact features."""
    n = len(arch.sample_ids)
    spike = (
        np.asarray(arch.spike, dtype=np.float64)
        if arch.spike is not None
        else np.zeros(n, dtype=np.float64)
    )
    # Zero all 6 astrophysical morphology slots (log_r, conc, asym, gini, m20, ell)
    # so off-nuclear SNe, quad lenses, and curved arcs cannot shift the veto logit
    # while keeping the 14-column physical veto schema intact (CACHE_VERSION = 20).
    n_det, c_1b, r_12 = _veto_cr_band_stats(arch.band_phot, n)
    return np.column_stack([
        spike,
        arch.u_obs[:, U_WHT_STD],
        arch.u_obs[:, U_VALID_FRAC],
        np.zeros((n, 6), dtype=np.float64),
        (n_det >= float(MIN_MULTIBAND_COUNT)).astype(np.float64),
        np.log1p(np.minimum(n_det, 4.0)),
        c_1b,
        r_12,
        np.zeros(n, dtype=np.float64),
    ])


def _mask_ref_to_blind_bands(
    ref_arch: ExtractedArchive, blind_arch: ExtractedArchive
) -> ExtractedArchive:
    if ref_arch.band_phot is None or blind_arch.band_phot is None:
        return ref_arch
    n_cols = min(ref_arch.band_phot.shape[1], blind_arch.band_phot.shape[1])
    bl_seen = np.any(
        np.isfinite(blind_arch.band_phot[:, :n_cols, 0])
        & (blind_arch.band_phot[:, :n_cols, 1] > 0.0),
        axis=0,
    )
    masked = ref_arch.band_phot.copy()
    masked[:, :n_cols, :] = np.where(
        bl_seen[None, :, None], masked[:, :n_cols, :], np.nan
    )
    return replace(ref_arch, band_phot=masked)


def _unit_rows_f64(x: AnyFloats) -> Floats:
    arr = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    floor = MIN_UNIT_NORM * MIN_UNIT_NORM
    return np.asarray(arr / np.where(norms > floor, norms, 1.0), dtype=np.float64)


def _ridge_residualize_pair(
    z_ref: AnyFloats,
    z_query: AnyFloats,
    *,
    u_ref: Floats,
    u_query: Floats,
    unit_norm: bool,
) -> tuple[Float32s, Float32s]:
    zr_in = _unit_rows_f64(z_ref) if unit_norm else z_ref
    zq_in = _unit_rows_f64(z_query) if unit_norm else z_query
    ridge = NuisanceRidgeResidualizer().fit(zr_in, u_ref)
    return ridge.transform(zr_in, u_ref), ridge.transform(zq_in, u_query)


def _oas_surprise(  # noqa: PLR0913 Explicit deconfounded OAS inputs and clean fit mask.
    z_ref: AnyFloats | None,
    z_query: AnyFloats | None,
    *,
    u_ref: Floats,
    u_query: Floats,
    unit_norm: bool,
    fit_mask: Bools | None = None,
    pre_res: tuple[Float32s, Float32s] | None = None,
) -> Floats:
    n_q = len(u_query)
    if z_ref is None or z_query is None:
        return np.zeros(n_q, dtype=np.float64)
    fin_q = np.all(np.isfinite(z_query), axis=1)
    ok_r = np.all(np.isfinite(z_ref), axis=1) & np.any(z_ref != 0.0, axis=1)
    ok_q = fin_q & np.any(z_query != 0.0, axis=1)
    if int(np.sum(ok_r)) < 8 or not np.any(ok_q):  # noqa: PLR2004 Need >= 8 ref rows.
        return np.where(fin_q, 0.0, np.nan)
    all_r, all_q = bool(ok_r.all()), bool(ok_q.all())
    zr, zq = (
        pre_res
        if pre_res is not None and all_r and all_q
        else _ridge_residualize_pair(
            z_ref if all_r else z_ref[ok_r],
            z_query if all_q else z_query[ok_q],
            u_ref=u_ref if all_r else u_ref[ok_r],
            u_query=u_query if all_q else u_query[ok_q],
            unit_norm=unit_norm,
        )
    )
    raw = np.where(fin_q, 0.0, np.nan)
    raw[ok_q] = OASMahalanobisModel(unit_norm=False).fit(zr).score(zq)
    return evt_surprise(raw, fit_mask=fit_mask)


def _lobo_ood_v7(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    hst_ref: tuple[Float32s, Float32s] | None,
    hst_blind: tuple[Float32s, Float32s] | None,
) -> Floats:
    n = len(blind_arch.sample_ids)
    if ref_arch.band_phot is None or blind_arch.band_phot is None:
        return np.full(n, np.nan, dtype=np.float64)
    n_sed = min(
        len(SED_BANDS), ref_arch.band_phot.shape[1], blind_arch.band_phot.shape[1]
    )
    if hst_ref is None or hst_blind is None:
        hst_ref = hst_blind = None
    rf, re, lam, _ = merge_hst_with_jwst_sed(
        ref_arch.band_phot[:, :n_sed, 0].astype(np.float64),
        ref_arch.band_phot[:, :n_sed, 1].astype(np.float64),
        jwst_lam=SED_LAM_UM[:n_sed],
        jwst_dlam=SED_DLAM_UM[:n_sed],
        hst_flux=None if hst_ref is None else hst_ref[0],
        hst_err=None if hst_ref is None else hst_ref[1],
    )
    bf, be, _, _ = merge_hst_with_jwst_sed(
        blind_arch.band_phot[:, :n_sed, 0].astype(np.float64),
        blind_arch.band_phot[:, :n_sed, 1].astype(np.float64),
        jwst_lam=SED_LAM_UM[:n_sed],
        jwst_dlam=SED_DLAM_UM[:n_sed],
        hst_flux=None if hst_blind is None else hst_blind[0],
        hst_err=None if hst_blind is None else hst_blind[1],
    )
    lobo = PhotometricLOBOModel(asinh_scale=PHOT_ASINH_SCALE).fit(rf, re, lam_um=lam)
    return lobo.score(bf, be)


def _append_audit_lane(
    top_rows: list[dict[str, Any]],
    blind_arch: ExtractedArchive,
    scores: _BlindScores,
    *,
    total_budget: int,
) -> list[dict[str, Any]]:
    flagged = np.flatnonzero(scores.quarantine)
    n_audit = (
        min(len(flagged), max(1, round(total_budget * AUDIT_LANE_FRAC)))
        if len(flagged)
        else 0
    )
    if n_audit == 0:
        return top_rows
    order = flagged[np.argsort(-scores.combined[flagged], kind="stable")[:n_audit]]
    kept = top_rows[: max(0, total_budget - n_audit)]
    for idx in order.tolist():
        kept.append({
            "rank": len(kept) + 1,
            "lane": "quarantined_audit",
            **_report_row(blind_arch, scores, int(idx)),
        })
    return kept


class _V7E1Axes(NamedTuple):
    cohort: Floats
    mahal: Floats
    patch: Floats
    u_dist: Floats
    cohort_nan: int


class _PreVeto(NamedTuple):
    spike: Floats
    veto_p: Floats
    quar: Bools


def _slice_archive(arch: ExtractedArchive, mask: Bools) -> ExtractedArchive:
    keep = mask.tolist()
    return ExtractedArchive(
        sample_ids=[s for s, ok in zip(arch.sample_ids, keep, strict=True) if ok],
        field_names=[f for f, ok in zip(arch.field_names, keep, strict=True) if ok],
        readout_sha256=arch.readout_sha256,
        **{k: v[mask] for k, v in _archive_arrays(arch).items()},
    )


def _v7_e1_axes(
    ref_use: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    unit_norm: bool,
    fit_mask: Bools | None = None,
) -> _V7E1Axes:
    fin_ref = np.all(np.isfinite(ref_use.z_cls), axis=1)
    ref_clean = ref_use if bool(fin_ref.all()) else _slice_archive(ref_use, fin_ref)
    zr_cls, zb_cls = _ridge_residualize_pair(
        ref_clean.z_cls,
        blind_arch.z_cls,
        u_ref=ref_clean.u_obs,
        u_query=blind_arch.u_obs,
        unit_norm=unit_norm,
    )
    cohort, u_dist_opt, cohort_nan = _cohort_ood(
        ref_clean,
        blind_arch,
        z_ref=zr_cls,
        z_blind=zb_cls,
        metric="euclidean",
        return_u_dist=True,
    )
    oas = partial(
        _oas_surprise,
        u_ref=ref_use.u_obs,
        u_query=blind_arch.u_obs,
        unit_norm=unit_norm,
        fit_mask=fit_mask,
    )
    mahal = np.fmax(
        np.fmax(
            oas(
                ref_use.z_cls,
                blind_arch.z_cls,
                pre_res=(zr_cls, zb_cls) if ref_clean is ref_use else None,
            ),
            oas(ref_use.z_layers, blind_arch.z_layers),
        ),
        oas(ref_use.z_band, blind_arch.z_band),
    )
    patch = oas(ref_use.z_patch, blind_arch.z_patch)
    if blind_arch.patch_peak is not None:
        patch = np.fmax(patch, evt_surprise(blind_arch.patch_peak, fit_mask=fit_mask))
    return _V7E1Axes(
        cohort,
        np.asarray(mahal, dtype=np.float64),
        np.asarray(patch, dtype=np.float64),
        np.zeros(len(blind_arch.sample_ids), dtype=np.float64)
        if u_dist_opt is None
        else u_dist_opt,
        cohort_nan,
    )


def _pre_quarantine(blind_arch: ExtractedArchive, opts: Engine4V7Options) -> _PreVeto:
    """Compute Pass-0 physical quarantine before fitting internal EVT tails."""
    n = len(blind_arch.sample_ids)
    spike = (
        np.clip(blind_arch.spike.astype(np.float64), 0.0, 1.0)
        if blind_arch.spike is not None
        else np.zeros(n, dtype=np.float64)
    )
    if opts.veto_model is not None:
        x_phys = build_physical_veto_features(blind_arch)
        veto_p = opts.veto_model.predict_proba(x_phys)
        quar = opts.veto_model.quarantine_mask(x_phys)
    else:
        veto_p = spike
        quar = spike >= SPIKE_FLAG_MIN
    return _PreVeto(spike, veto_p, quar & ~_miri_detected_clean_mask(blind_arch, spike))


def compute_v7_phys_bundle(
    phys_use: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    opts: Engine4V7Options,
    fit_mask: Bools | None = None,
) -> V7PhysBundle:
    """Compute seed-invariant v7 physics scores shared across ensemble seeds."""
    hst_r = _load_hst_checked(
        opts.hst_sidecar_ref, phys_use.sample_ids, label="physics reference"
    )
    hst_b = _load_hst_checked(
        opts.hst_sidecar_blind, blind_arch.sample_ids, label="blind"
    )
    t_parts = _learned_tension_parts(phys_use, blind_arch, fit_mask=fit_mask)
    lobo_ood = _lobo_ood_v7(
        phys_use,
        blind_arch,
        hst_ref=None if hst_r is None else (hst_r[0], hst_r[1]),
        hst_blind=None if hst_b is None else (hst_b[0], hst_b[1]),
    )
    sed_surp, sed_lnb = _sed_bayes_table(
        blind_arch.band_phot,
        len(blind_arch.sample_ids),
        achrom_morph=blind_arch.achrom_morph,
        compact_ratio=blind_arch.compact_ratio,
        hst_flux=None if hst_b is None else hst_b[0],
        hst_err=None if hst_b is None else hst_b[1],
        field_names=blind_arch.field_names,
        fit_mask=fit_mask,
    )
    return V7PhysBundle(
        learned_tension=t_parts.learned,
        phot_ood=t_parts.phot_ood,
        opt_tension=t_parts.opt_tension,
        miri_tension=t_parts.miri_tension,
        tension_r2=t_parts.tension_r2,
        lobo_ood=lobo_ood,
        sed_surp=sed_surp,
        sed_lnb=sed_lnb,
        has_hst=None if hst_b is None else hst_b[2],
        n_phys_ref=len(phys_use.sample_ids),
    )


def _score_v7_components(
    ref_use: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    phys_bundle: V7PhysBundle,
    opts: Engine4V7Options,
    fit_mask: Bools,
) -> tuple[Floats, dict[str, Any]]:
    e1 = _v7_e1_axes(
        ref_use, blind_arch, unit_norm=opts.mahal_unit_norm, fit_mask=fit_mask
    )
    zeros = np.zeros(len(blind_arch.sample_ids), dtype=np.float64)
    components = np.stack([
        e1.cohort,
        e1.mahal,
        e1.patch,
        np.max(
            [evt_surprise(c, fit_mask=fit_mask) for c in blind_arch.e3c_scores.T],
            axis=0,
        ),
        zeros,
        np.max(
            [
                phys_bundle.learned_tension,
                evt_surprise(phys_bundle.lobo_ood, fit_mask=fit_mask),
                phys_bundle.sed_surp,
            ],
            axis=0,
        ),
        zeros,
    ])
    return components, {
        "u_dist": e1.u_dist,
        "cohort_nan": e1.cohort_nan,
        "tension_r2": phys_bundle.tension_r2,
        "sed_lnb": phys_bundle.sed_lnb,
        "phot_ood": phys_bundle.phot_ood,
        "miri_tension": phys_bundle.miri_tension,
        "lobo_ood": phys_bundle.lobo_ood,
        "opt_tension": phys_bundle.opt_tension,
    }


def _miri_detected_clean_mask(blind_arch: ExtractedArchive, spike: Floats) -> Bools:
    """Exempt NIRCam-dark MIRI-detected (>= 5 sigma) clean sources from quarantine."""
    n = len(blind_arch.sample_ids)
    if (
        blind_arch.band_phot is None
        or blind_arch.band_phot.shape[1] < MIN_MULTIBAND_COUNT
    ):
        return np.zeros(n, dtype=np.bool_)
    miri_cols = (
        [col for _, col in PHOT_MIRI_REF_PAIRS]
        if blind_arch.band_phot.shape[1] == len(PHOT_BANDS)
        else [-1]
    )
    bp = blind_arch.band_phot[:, miri_cols, :].astype(np.float64)
    f_m, e_m = bp[..., 0], bp[..., 1]
    has_miri = np.any(
        np.isfinite(f_m) & np.isfinite(e_m) & (e_m > 0.0) & (f_m >= 5.0 * e_m),
        axis=1,
    )
    dark_nircam = _n_nircam_det(blind_arch) < NIRCAM_DARK_MIN_BANDS
    valid_ok = blind_arch.u_obs[:, U_VALID_FRAC] >= ART_VALID_FRAC_MAX
    return np.asarray(
        has_miri & dark_nircam & valid_ok & (spike < SPIKE_FLAG_MIN), dtype=np.bool_
    )


def _assemble_v7_scores(
    blind_arch: ExtractedArchive,
    components: Floats,
    diag: dict[str, Any],
    *,
    pre_veto: _PreVeto,
    has_hst: Bools | None,
) -> _BlindScores:
    n = len(blind_arch.sample_ids)
    spike, veto_p, pre_quar = pre_veto
    fids = _field_ids(blind_arch.field_names, offset=BLIND_FIELD_OFFSET)
    combined = _fuse_components_by_field(
        components[list(FUSED_COMPONENTS_V7)],
        fids,
        weights=FAMILY_WEIGHTS_V7,
        strata=_coverage_strata(blind_arch, has_hst=has_hst),
    )
    quar = _spatial_burst_quarantine(
        blind_arch, fids=fids, combined=combined, rho_art=veto_p, quarantine=pre_quar
    )
    return _BlindScores(
        ax1=np.maximum(evt_surprise(components[0], fit_mask=~pre_quar), components[1]),
        ax2=components[3],
        ax3=np.zeros(n, dtype=np.float64),
        ax4=components[5],
        ax_patch=components[2],
        components=components,
        combined=combined,
        ranks=_rank_descending(combined, quarantine=quar),
        rho_art=np.zeros(n, dtype=np.float64),
        quarantine=quar,
        fids=fids,
        spike=spike,
        sed_lnb=diag["sed_lnb"],
        phot_ood=diag["phot_ood"],
        u_cohort_dist=diag["u_dist"],
        veto_proba=veto_p,
        has_hst=has_hst,
        e3c_cols=E3C_COLS if blind_arch.e3c_scores.shape[1] == E3C_NUM_COLS else (),
        miri_tension=diag["miri_tension"],
        lobo_ood=diag["lobo_ood"],
        opt_tension=diag["opt_tension"],
    )


def _load_hst_checked(
    path: Path | None, sample_ids: list[str], *, label: str
) -> tuple[Float32s, Float32s, Bools] | None:
    if path is None:
        return None
    hf, he, has_h = load_hst_sidecar(path, sample_ids)
    if int(has_h.sum()) == 0:
        msg = (
            f"HST {label} sidecar {path} matched 0/{len(sample_ids)} rows "
            f"in the {label} archive."
        )
        raise ValueError(msg)
    return hf, he, has_h


def prepare_v7_phys_bundle(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    opts: Engine4V7Options,
    fit_mask: Bools | None = None,
) -> V7PhysBundle:
    """Validate sky disjointness, band-match if configured, and compute v7 physics."""
    phys_base = opts.phys_ref_arch or ref_arch
    if opts.phys_ref_arch is not None:
        _verify_sky_disjoint(phys_base, blind_arch, allow_overlap=opts.allow_overlap)
    phys_use = (
        _mask_ref_to_blind_bands(phys_base, blind_arch)
        if opts.band_match_ref
        else phys_base
    )
    eff_mask = ~_pre_quarantine(blind_arch, opts)[2] if fit_mask is None else fit_mask
    return compute_v7_phys_bundle(phys_use, blind_arch, opts=opts, fit_mask=eff_mask)


def run_engine4_v7(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    opts: Engine4V7Options,
) -> dict[str, Any]:
    """Run SAE-free v7 Engine 4 with quarantine veto, OAS, LOBO, and HST sidecar."""
    if not ref_arch.sample_ids or not blind_arch.sample_ids:
        msg = "Need objects in both reference and blind archives."
        raise ValueError(msg)
    min_sep = _verify_sky_disjoint(
        ref_arch, blind_arch, allow_overlap=opts.allow_overlap
    )
    phys_base = opts.phys_ref_arch or ref_arch
    ref_use = (
        _mask_ref_to_blind_bands(ref_arch, blind_arch)
        if opts.band_match_ref
        else ref_arch
    )
    pre_veto = _pre_quarantine(blind_arch, opts)
    fit_mask = ~pre_veto[2]
    phys_bundle = (
        opts.phys_bundle
        if opts.phys_bundle is not None
        else prepare_v7_phys_bundle(ref_arch, blind_arch, opts=opts, fit_mask=fit_mask)
    )
    components, diag = _score_v7_components(
        ref_use, blind_arch, phys_bundle=phys_bundle, opts=opts, fit_mask=fit_mask
    )
    scores = _assemble_v7_scores(
        blind_arch, components, diag, pre_veto=pre_veto, has_hst=phys_bundle.has_hst
    )
    summary: dict[str, Any] = {
        **_init_engine4_summary(ref_use, blind_arch, seed=opts.seed, min_sep=min_sep),
        "engine4_version": "v7",
        "n_phys_ref": phys_bundle.n_phys_ref or len(phys_base.sample_ids),
        "tension_r2": round(float(diag["tension_r2"]), 4),
        "cohort_nan": int(diag["cohort_nan"]),
        "hst_bands": list(HST_BANDS) if phys_bundle.has_hst is not None else [],
        "band_match_ref": opts.band_match_ref,
        "mahal_unit_norm": opts.mahal_unit_norm,
        **(opts.provenance or {}),
    }
    opts.work_dir.mkdir(parents=True, exist_ok=True)
    return _write_blind_outputs(
        opts.work_dir,
        blind_arch,
        scores=scores,
        summary=summary,
        gold_catalog_path=opts.gold_catalog_path,
        include_audit_lane=True,
    )


def _add_e34_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("mode", choices=("engine3", "engine4_blind", "phys_only"))
    p.add_argument(
        "--preset",
        choices=tuple(dict.fromkeys((*BACKBONE_PRESETS, *RESIDUAL_PRESETS))),
        default="vit_l_plus_36",
    )
    p.add_argument("--backbone-ckpt", type=Path, default=None)
    p.add_argument("--e2-ckpt", type=Path, default=None)
    p.add_argument("--nirspec-gallery", type=Path, default=None)
    p.add_argument("--img-manifest", type=Path, required=True)
    p.add_argument("--blind-manifest", type=Path, default=None)
    p.add_argument("--gold-catalog", type=Path, default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/tierb_e34"))
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--max-wall-s", type=float, default=None)
    p.add_argument("--max-ref", type=int, default=0, help="0 reads every object")
    p.add_argument("--max-blind", type=int, default=0, help="0 reads every object")
    p.add_argument("--split", type=str, default="train")
    p.add_argument("--compute-e3c", action="store_true")
    p.add_argument("--e3c-v7", action="store_true")
    p.add_argument("--phys-cache-dir", type=Path, default=None)
    p.add_argument(
        "--drop-ref-overlap",
        action="store_true",
        help="drop reference rows within 60 arcsec of blind sky before scoring",
    )
    p.add_argument("--v7", action="store_true")
    p.add_argument("--mahal-unit-norm", action="store_true")
    p.add_argument("--band-match-ref", action="store_true")
    p.add_argument("--hst-sidecar-ref", type=Path, default=None)
    p.add_argument("--hst-sidecar-blind", type=Path, default=None)
    p.add_argument("--veto-model", type=Path, default=None)
    p.add_argument("--hf-repo", type=str, default=None)


def _parse_e34_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m jwst_peculiar.tierb.stage_e34")
    _add_e34_flags(p)
    args = p.parse_args(argv)
    if args.mode == "engine4_blind":
        if args.preset not in BACKBONE_PRESETS:
            p.error(f"engine4_blind requires a backbone preset, got {args.preset!r}")
        if args.backbone_ckpt is None:
            p.error("engine4_blind requires --backbone-ckpt")
        if args.blind_manifest is None:
            p.error("engine4_blind requires --blind-manifest")
        args.steps = DEFAULT_SAE_STEPS if args.steps is None else args.steps
    elif args.mode == "engine3":
        args.preset = "het_35m" if args.preset == "vit_l_plus_36" else args.preset
        if args.preset not in RESIDUAL_PRESETS:
            p.error(f"engine3 requires a residual preset, got {args.preset!r}")
        args.steps = DEFAULT_E3_STEPS if args.steps is None else args.steps
    return args


def _run_engine3_cli(args: argparse.Namespace, dev: torch.device) -> dict[str, float]:
    model, stats = train_engine3_het(
        args.img_manifest,
        preset=args.preset,
        steps=args.steps,
        work_dir=args.work_dir,
        device=dev,
        seed=args.seed,
        hf_repo=args.hf_repo,
        batch_size=args.batch_size,
        max_wall_s=args.max_wall_s,
    )
    if stats.get("wall_stopped", 0.0) > 0.0:
        return stats
    stem = (
        f"{args.preset}_bf16"
        if args.seed == 42  # noqa: PLR2004 Default seed keeps legacy filename.
        else f"{args.preset}_s{args.seed}_bf16"
    )
    dst = args.work_dir / f"{stem}.safetensors"
    with written(dst) as tmp:
        save_file(
            {
                k: v
                .detach()
                .to(
                    device="cpu",
                    dtype=(torch.float32 if k.startswith("head.") else torch.bfloat16),
                )
                .contiguous()
                for k, v in model.state_dict().items()
            },
            str(tmp),
            metadata={
                "flux_unit": "nJy",
                "preset": args.preset,
                "seed": str(args.seed),
            },
        )
    upload_hf_files(args.hf_repo, [dst])
    return stats


def _valid_cohort_surveys(field_names: list[str], *, exclude_prefixes: set[str]) -> int:
    counts = Counter(_survey_prefix(f) for f in field_names)
    return sum(
        1
        for pref, cnt in counts.items()
        if pref not in exclude_prefixes and cnt >= MIN_SURVIVING_SURVEY_ROWS
    )


def _filter_ref_overlap(
    ref_arch: ExtractedArchive,
    blind_arch: ExtractedArchive,
    *,
    strict_blind: bool = False,
) -> tuple[ExtractedArchive, int]:
    sep, _ = _nearest_sep_arcsec(
        (blind_arch.ra_deg, blind_arch.dec_deg), (ref_arch.ra_deg, ref_arch.dec_deg)
    )
    keep = sep > BLIND_MIN_SEP_ARCSEC
    dropped = int(np.sum(~keep))
    if dropped == 0:
        return ref_arch, 0
    if strict_blind:
        msg = (
            f"{dropped} reference row(s) lie within "
            f'{BLIND_MIN_SEP_ARCSEC:.0f}" of blind sky under strict_blind=True.'
        )
        raise RuntimeError(msg)
    blind_prefixes = {_survey_prefix(f) for f in blind_arch.field_names}
    pre_rows = len(ref_arch.sample_ids)
    pre_surveys = _valid_cohort_surveys(
        ref_arch.field_names, exclude_prefixes=blind_prefixes
    )
    filtered = _slice_archive(ref_arch, keep)
    post_counts = dict(sorted(Counter(filtered.field_names).items()))
    post_surveys = _valid_cohort_surveys(
        filtered.field_names, exclude_prefixes=blind_prefixes
    )
    sys.stderr.write(
        f"[e4] dropped {dropped}/{pre_rows} reference row(s) within "
        f"{BLIND_MIN_SEP_ARCSEC:.0f} arcsec of blind sky; surviving={post_counts}\n"
    )
    if (
        pre_rows >= MIN_SURVIVING_REF_ROWS
        and len(filtered.sample_ids) < MIN_SURVIVING_REF_ROWS
    ):
        msg = (
            f"Only {len(filtered.sample_ids)} reference rows survived overlap removal "
            f"(minimum {MIN_SURVIVING_REF_ROWS}). Harvest more non-overlapping fields."
        )
        raise RuntimeError(msg)
    if (
        pre_surveys >= MIN_SURVIVING_REF_SURVEYS
        and post_surveys < MIN_SURVIVING_REF_SURVEYS
    ):
        msg = (
            f"Only {post_surveys} non-blind reference survey(s) with >= "
            f"{MIN_SURVIVING_SURVEY_ROWS} rows survived overlap removal "
            f"(need at least {MIN_SURVIVING_REF_SURVEYS} for cross-survey cohort OOD). "
            "Harvest more non-overlapping reference fields."
        )
        raise RuntimeError(msg)
    return filtered, dropped


def _run_phys_only_cli(args: argparse.Namespace) -> dict[str, Any]:
    arch = extract_physics_archive(
        args.img_manifest,
        work_dir=args.work_dir,
        split=args.split,
        max_objects=args.max_ref,
        compute_e3c=args.compute_e3c,
        e3c_v7=args.e3c_v7,
        load_fields=frozenset(),
    )
    return {
        "mode": "phys_only",
        "split": args.split,
        "n_objects": len(arch.sample_ids),
        "cache_dir": str(args.work_dir / f"cache_phys_{args.split}"),
        "cache_version": CACHE_VERSION,
    }


def _validate_engine4_cli_inputs(
    args: argparse.Namespace,
) -> PhysicalArtifactVeto | None:
    req = [
        ("--img-manifest", args.img_manifest),
        ("--blind-manifest", args.blind_manifest),
        ("--backbone-ckpt", args.backbone_ckpt),
    ]
    opt = [
        ("--e2-ckpt", None if args.v7 else args.e2_ckpt),
        ("--nirspec-gallery", None if args.v7 else args.nirspec_gallery),
        ("--gold-catalog", args.gold_catalog),
        ("--hst-sidecar-ref", args.hst_sidecar_ref),
        ("--hst-sidecar-blind", args.hst_sidecar_blind),
        ("--veto-model", args.veto_model),
    ]
    for flag, p in (*req, *opt):
        if p is not None and not Path(p).is_file():
            msg = f"{flag} file does not exist: {p}"
            raise FileNotFoundError(msg)
    for hst_p in (args.hst_sidecar_ref, args.hst_sidecar_blind):
        if hst_p is not None:
            validate_hst_sidecar(Path(hst_p))
    if args.v7 and args.veto_model is not None:
        return PhysicalArtifactVeto.load(args.veto_model)
    return None


def _run_engine4_cli(args: argparse.Namespace, dev: torch.device) -> dict[str, Any]:
    veto = _validate_engine4_cli_inputs(args)
    if dev.type == "cuda":
        configure_cuda_runtime()
    backbone_sha = file_sha256(args.backbone_ckpt)
    backbone, readout = _load_backbone_and_readout(
        args.preset,
        args.backbone_ckpt,
        e2_ckpt=None if args.v7 else args.e2_ckpt,
        dev=dev,
    )
    if not args.v7 and args.nirspec_gallery is not None and readout is not None:
        _verify_gallery_readout(
            args.nirspec_gallery, readout_sha256(readout.state_dict())
        )
    ref_arch, blind_arch = (
        extract_archive_features(
            manifest,
            backbone,
            readout,
            opts=ExtractOptions(
                work_dir=args.work_dir,
                split="train",
                max_objects=limit,
                compute_e3c=is_blind,
                e3c_v7=bool(args.e3c_v7 or args.v7),
                phys_cache_dir=args.phys_cache_dir,
                backbone_sha256=backbone_sha,
            ),
        )
        for manifest, limit, is_blind in (
            (args.img_manifest, args.max_ref, False),
            (args.blind_manifest, args.max_blind, True),
        )
    )
    dropped = 0
    if args.drop_ref_overlap:
        ref_arch, dropped = _filter_ref_overlap(ref_arch, blind_arch)
    prov = {
        "git_sha": git_sha(),
        "backbone_sha256": backbone_sha,
        "ref_overlap_dropped": dropped,
        "ref_manifest_sha256": file_sha256(args.img_manifest),
        "blind_manifest_sha256": file_sha256(args.blind_manifest),
    }
    if args.v7:
        report = run_engine4_v7(
            ref_arch,
            blind_arch,
            opts=Engine4V7Options(
                work_dir=args.work_dir,
                gold_catalog_path=args.gold_catalog,
                allow_overlap=False,
                seed=args.seed,
                mahal_unit_norm=args.mahal_unit_norm,
                hst_sidecar_ref=args.hst_sidecar_ref,
                hst_sidecar_blind=args.hst_sidecar_blind,
                veto_model=veto,
                band_match_ref=args.band_match_ref,
                provenance=prov,
            ),
        )
        names: tuple[str, ...] = ("blind_scores.npz", "blind_discovery_report.json")
    else:
        report = run_engine4_and_blind(
            ref_arch,
            blind_arch,
            nirspec_gallery_path=args.nirspec_gallery,
            work_dir=args.work_dir,
            sae_steps=args.steps,
            gold_catalog_path=args.gold_catalog,
            allow_overlap=False,
            seed=args.seed,
            provenance=prov,
        )
        names = ("sae_16k.pt", "blind_scores.npz", "blind_discovery_report.json")
    upload_hf_files(args.hf_repo, [args.work_dir / name for name in names])
    return report


def main(argv: list[str] | None = None) -> int:
    """Run the CLI for Engine 3, Engine 4, and CPU physics extraction."""
    args = _parse_e34_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "phys_only":
        sys.stdout.write(json.dumps(_run_phys_only_cli(args), indent=2) + "\n")
        return 0
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = (
        _run_engine3_cli(args, dev)
        if args.mode == "engine3"
        else _run_engine4_cli(args, dev)
    )
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
    return WALL_STOP_EXIT_CODE if res.get("wall_stopped", 0.0) > 0.0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
