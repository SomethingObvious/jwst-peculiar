"""This verification suite covers the Tier B modules and core hardening fixes."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import gzip
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, cast
import zlib

from astropy.io import fits
from huggingface_hub.errors import (
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RemoteEntryNotFoundError,
)
import numpy as np
import numpy.typing as npt
import pandas as pd
from PIL import Image
import pytest
import requests
from safetensors.torch import save_file
from scipy.ndimage import gaussian_filter
import torch

from jwst_peculiar import axes as axes_mod
from jwst_peculiar import compact as compact_mod
from jwst_peculiar import cut as cut_mod
from jwst_peculiar import discover as discover_mod
from jwst_peculiar import triage as triage_mod
from jwst_peculiar import view as view_mod
from jwst_peculiar.config import REDO_MARKER, Config, read_config, to_mjy_sr
from jwst_peculiar.native_fits import (
    pseudo_huber_wht_loss,
    riemann_asinh_weight,
)
from jwst_peculiar.rank import Objects
from jwst_peculiar.rank import fit as fit_label_model
from jwst_peculiar.tierb import autopilot as autopilot_mod
from jwst_peculiar.tierb import cloud as cloud_mod
from jwst_peculiar.tierb import deploy_laptop as deploy_mod
from jwst_peculiar.tierb import discovery_triage as tri_mod
from jwst_peculiar.tierb import eval_ceiling as ceil_mod
from jwst_peculiar.tierb import harmonize as harmonize_mod
from jwst_peculiar.tierb import harvest as harvest_mod
from jwst_peculiar.tierb import hst_sidecar as hst_mod
from jwst_peculiar.tierb import laptop_worker as lw_mod
from jwst_peculiar.tierb import manifold as manifold_mod
from jwst_peculiar.tierb import paired_head as ph_mod
from jwst_peculiar.tierb import residuals as residuals_mod
from jwst_peculiar.tierb import spectral as spectral_mod
from jwst_peculiar.tierb import stage_e2, stage_e34, view_run
from jwst_peculiar.tierb import v7_eval_gate as vg_mod
from jwst_peculiar.tierb.autopilot import AutopilotConfig, run_autopilot
from jwst_peculiar.tierb.backbone import (
    BACKBONE_PRESETS,
    NUM_BAND_TOKENS,
    NUM_SPATIAL_STREAM,
    BackboneConfig,
    FP32MasterEMA,
    JWSTFoundationBackbone,
    PackedBandInputs,
    apply_d4_transform,
    engine1_total_loss,
    load_backbone_checkpoint,
    migrate_backbone_band_slots,
    read_safetensors_metadata,
    sigreg_loss,
    unified_physical_rope_coords,
)
from jwst_peculiar.tierb.cloud import (
    AtomicCheckpointSyncer,
    TrainOptions,
    export_inference_safetensors,
    run_stage0_gates,
    step_grad_finite,
    stream_shards_fifo,
    train_steps,
)
from jwst_peculiar.tierb.deploy_laptop import (
    PASS_NAMES,
    LaptopDeployConfig,
    mark_chunk_done,
    pending_chunks,
    run_isolated_pass,
    run_pipeline,
)
from jwst_peculiar.tierb.eval_ceiling import evaluate_detectability_ceiling
from jwst_peculiar.tierb.harmonize import (
    BAND_REGISTRY,
    ResampleSpec,
    SplitManifest,
    band_optical_meta,
    calibrate_sky_noise,
    canonical_surface_brightness,
    constrained_dedup,
    effective_mosaic_fwhm_arcsec,
    identity_autocorr,
    pack_sanitized_pair,
    resample_affine_area,
    total_pixel_variance,
    unpack_sanitized_pair,
)
from jwst_peculiar.tierb.harvest import (
    HarvestConfig,
    harvest_local_mosaics_to_shards,
    iter_packed_shard_batches,
    parse_dja_v7_index,
    write_shard_manifest,
)
from jwst_peculiar.tierb.manifold import (
    NUISANCE_DIM,
    BatchTopKSAE,
    ConceptPairSurprisal,
    DeconfoundedReferenceIndex,
    MidPCResidualModel,
    NonCircularTensionMLP,
    ReferenceMetadata,
    artifact_gated_disagreement,
    shrinkage_mid_pc_residual,
)
from jwst_peculiar.tierb.residuals import (
    RESIDUAL_PRESETS,
    HeteroscedasticResidualUNet,
    LocalizationContext,
    azimuthal_host_subtract,
    direct_heteroscedastic_nll,
    make_guarded_checkerboard_masks,
    psf_support_mask,
    whitened_localization_maps,
)
from jwst_peculiar.tierb.spectral import (
    SPECTRAL_PRESETS,
    FrozenInlineSpectralReadout,
    OmniSpectraEncoder,
    analytical_sed_bayes_factors,
    ipsw_siglip_loss,
    nonparametric_nirspec_retrieval,
)
from jwst_peculiar.triage import (
    PHENOMENON_QUEUE_SHARES,
    build_phenomenon_subqueues,
    evt_surprise,
    greedy_dpp,
    split_budget_queue,
)
from jwst_peculiar.verdicts import save_verdict
from jwst_peculiar.view import ObjectBundle

if TYPE_CHECKING:
    from collections.abc import Callable
    import urllib.request


def _blind_archive(n: int, *, seed: int = 0) -> stage_e34.ExtractedArchive:
    rng = np.random.default_rng(seed)
    return stage_e34.ExtractedArchive(
        sample_ids=[f"b{i}" for i in range(n)],
        field_names=["cosmos"] * n,
        ra_deg=np.linspace(150.0, 150.0 + (n - 1) * 1e-2, n),
        dec_deg=np.full(n, 2.0),
        z_cls=rng.normal(0.0, 1.0, (n, 16)).astype(np.float32),
        z_spec=np.zeros((n, 16), dtype=np.float32),
        u_obs=np.zeros((n, 11)),
        e3c_scores=np.zeros((n, 4), dtype=np.float32),
        phot_vec=np.zeros((n, 3), dtype=np.float32),
    )


def _stub_blind_scores(n: int, **overrides: object) -> object:
    fields: dict[str, object] = {
        "ax1": np.zeros(n),
        "ax2": np.zeros(n),
        "ax3": np.zeros(n),
        "ax4": np.zeros(n),
        "ax_patch": np.zeros(n),
        "components": np.zeros((len(stage_e34.COMPONENT_NAMES), n)),
        "combined": np.zeros(n),
        "ranks": np.arange(1, n + 1, dtype=np.intp),
        "rho_art": np.zeros(n),
        "quarantine": np.zeros(n, dtype=np.bool_),
        "fids": np.zeros(n, dtype=np.intp),
    }
    fields.update(overrides)
    return vars(stage_e34)["_BlindScores"](**fields)


def _write_ensemble_dir(
    out_dir: Path,
    *,
    queue_csv: str | None = None,
    n: int = 2,
    **npz_overrides: npt.NDArray[Any],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, npt.NDArray[Any]] = {
        "sample_id": np.array([f"f_{i}" for i in range(n)]),
        "field": np.array(["f"] * n),
        "ra_deg": 150.0 + 0.1 * np.arange(n),
        "dec_deg": 2.0 + 0.1 * np.arange(n),
        "combined": np.array([8.5, 3.2]) if n == 2 else np.linspace(9.0, 1.0, n),
        "rank": np.arange(1, n + 1),
        "rho_art": np.array([0.05, 0.80]) if n == 2 else np.linspace(0.1, 0.9, n),
        "quarantine": np.arange(n) == n - 1,
        "z": np.ones((2, 7, n), dtype=np.float32),
    }
    arrays.update(npz_overrides)
    np.savez(out_dir / "ensemble_scores.npz", allow_pickle=False, **arrays)
    csv_text = (
        queue_csv
        if queue_csv is not None
        else "index,lane,score,rank,sample_id,ra,dec\n0,explore,8.5,1,f_0,150.0,2.0\n"
    )
    (out_dir / "ensemble_queue.csv").write_text(csv_text, encoding="utf-8")
    return out_dir


def _ref_meta(
    n: int,
    *,
    u_obs: npt.NDArray[np.float64] | None = None,
    ra: npt.NDArray[np.float64] | tuple[float, float] = (10.0, 12.0),
    n_groups: int = 3,
    query: bool = False,
) -> ReferenceMetadata:
    ra_arr = (
        np.linspace(ra[0], ra[1], n)
        if isinstance(ra, tuple)
        else np.asarray(ra, dtype=np.float64)
    )
    fids = (
        np.full(n, 9, dtype=np.intp)
        if query
        else np.arange(n, dtype=np.intp) % n_groups
    )
    progs = (
        np.full(n, np.uint64(1 << 10), dtype=np.uint64)
        if query
        else np.left_shift(np.uint64(1), fids.astype(np.uint64))
    )
    return ReferenceMetadata(
        ra_deg=ra_arr,
        dec_deg=np.zeros(n),
        field_ids=fids,
        program_masks=progs,
        u_obs=np.zeros((n, NUISANCE_DIM)) if u_obs is None else u_obs,
    )


def _packed_inputs(
    batch_idx: list[int],
    stream_id: list[int],
    band_slot: list[int],
    *,
    m_opt: torch.Tensor | None = None,
) -> PackedBandInputs:
    n = len(batch_idx)
    if m_opt is None:
        m_one = band_optical_meta(
            "f115w", pix_arcsec=0.03, sigma_med=0.5, is_wide=False
        )
        m_opt = torch.from_numpy(np.tile(m_one, (n, 1)))
    return PackedBandInputs(
        flux_ref=torch.randn(n, 64, 64),
        wht_cal=torch.ones(n, 64, 64),
        m_opt=m_opt,
        batch_idx=torch.tensor(batch_idx, dtype=torch.long),
        stream_id=torch.tensor(stream_id, dtype=torch.long),
        band_slot=torch.tensor(band_slot, dtype=torch.long),
        batch_size=max(batch_idx) + 1,
    )


def _patch_hf_api(
    monkeypatch: pytest.MonkeyPatch,
    *,
    download: object = None,
    commits: list[list[str]] | None = None,
    **api_methods: object,
) -> None:
    def _noop(**_kw: object) -> None:
        return None

    methods: dict[str, object] = {
        "create_repo": _noop,
        "super_squash_history": _noop,
    }
    if commits is not None:

        def _rec_commit(**kw: object) -> None:
            ops = cast("list[Any]", kw["operations"])
            commits.append([str(op.path_in_repo) for op in ops])

        methods["create_commit"] = _rec_commit
    methods.update(api_methods)
    api = SimpleNamespace(**methods)
    monkeypatch.setattr("huggingface_hub.HfApi", _returns(api))
    if download is not None:
        monkeypatch.setattr("huggingface_hub.hf_hub_download", download)


def _returns(value: object) -> Callable[..., object]:
    def _fn(*_a: object, **_k: object) -> object:
        return value

    return _fn


def _raiser(exc: Exception) -> Callable[..., NoReturn]:
    def _fn(*_a: object, **_k: object) -> NoReturn:
        raise exc

    return _fn


def _bytes_writer(data: bytes) -> Callable[[Path], None]:
    def _write(p: Path) -> None:
        p.write_bytes(data)

    return _write


def _spec_record(
    spec_id: str,
    *,
    ra_deg: float = 60.0,
    dec_deg: float = 10.0,
    flux: npt.NDArray[np.float32] | None = None,
    ivar_scale: float = 1.0,
) -> stage_e2.SpecRecord:
    return stage_e2.SpecRecord(
        lam_um=np.linspace(0.7, 5.0, 32, dtype=np.float32),
        flux=np.ones(32, dtype=np.float32) if flux is None else flux,
        ivar=np.full(32, ivar_scale, dtype=np.float32),
        res_r=np.full(32, 100.0, dtype=np.float32),
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        sn50=5.0,
        z_spec=2.0,
        grade=3,
        spec_id=spec_id,
    )


def _band_lam_dlam(
    bands: tuple[str, ...],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    return (
        np.array([BAND_REGISTRY[b].lam_um for b in bands], dtype=np.float64),
        np.array([BAND_REGISTRY[b].dlam_um for b in bands], dtype=np.float64),
    )


def _synth_shard_manifest(
    tmp_path: Path, n: int, *, samples_per_shard: int | None = None
) -> Path:
    fits_dir = tmp_path / "fits"
    fits_dir.mkdir(exist_ok=True)
    pairs = {
        b: _write_synth_fits_pair(fits_dir, b, ra0=60.0, dec0=10.0)
        for b in ("f115w", "f444w")
    }
    ra = np.array(
        [60.0 + (i - n // 2) * 0.25 / 3600.0 for i in range(n)], dtype=np.float64
    )
    shards = harvest_local_mosaics_to_shards(
        "sf",
        pairs,
        (ra, np.full(n, 10.0, dtype=np.float64)),
        cfg=HarvestConfig(
            out_dir=tmp_path / "sh", samples_per_shard=samples_per_shard or n
        ),
    )
    return write_shard_manifest(tmp_path / "sh", shards)


def test_triage_tied_evt_gpd_dpp_and_split_budget() -> None:
    assert np.all(evt_surprise(np.full(100, 3.5)) == 0.0)
    s_ties = evt_surprise(np.array([1.0] * 95 + [5.0] * 5))
    assert float(s_ties[0]) < 1.0
    assert float(s_ties[-1]) > float(s_ties[0])
    s_bnd = evt_surprise(np.linspace(0.0, 500.0, 1000))
    assert float(np.max(s_bnd)) < 25.0
    assert float(s_bnd[-1]) > float(s_bnd[-20])

    emb = np.random.default_rng(1).normal(0.0, 1.0, size=(500, 8))
    scores = np.concatenate([np.linspace(0.0, 1.0, 490), np.linspace(2.0, 50.0, 10)])
    scores[0] = -1000.0
    groups = np.zeros(500, dtype=np.intp)
    groups[250:] = 1
    picked = greedy_dpp(scores, emb, k=10, quality_weight=0.99, group_ids=groups)
    assert len(set(picked)) == 10
    assert picked[0] == 499
    assert int(np.sum(groups[picked] == 1)) <= 8

    exp_s = scores.copy()
    exp_s[1] = np.inf
    q = split_budget_queue(
        exp_s, scores, scores, emb, total=12, group_ids=groups, quality_weight=0.9
    )
    assert len(q) == 12
    assert set(q["lane"]) == {"explore", "exploit", "disagree"}


def test_axes_sparse_chain_and_mb_excess_gate() -> None:
    rng = np.random.default_rng(4)
    n = 120
    df = pd.DataFrame({
        "ra": 150.0 + rng.uniform(0.0, 12.0, n) / 3600.0,
        "dec": 2.0 + rng.uniform(0.0, 12.0, n) / 3600.0,
        "f_f200w_10": rng.uniform(5.0, 20.0, n),
        "e_f200w_10": np.ones(n),
        "f_f444w_10": rng.uniform(5.0, 20.0, n),
        "e_f444w_10": np.ones(n),
    })
    ga = axes_mod.graph_anomalies(df, ("f200w", "f444w"))
    assert np.isfinite(ga["chain_score"]).all()
    sed_bb = axes_mod.sed_invariants(df, ("f200w", "f444w"))
    ext_fn = vars(discover_mod)["_extract_named"]
    assert "sed_mb_excess" not in ext_fn(sed_bb, ("sed_mb_excess",), np.ones(n, bool))


def test_discover_disagree_gates_predicted_artifacts() -> None:
    emb_art = np.zeros((60, 8), dtype=np.float32)
    emb_art[:20, 0] = 3.0
    emb_art[20:40, 1] = 3.0
    emb_art[40:, 2] = 3.0
    mdl = fit_label_model(
        emb_art, np.array([0] * 20 + [1] * 20 + [2] * 20, dtype=np.intp)
    )
    tbl = pd.DataFrame({
        "id": [f"f:{i}" for i in range(60)],
        "ra": np.linspace(150.0, 150.5, 60),
        "dec": np.full(60, 2.0),
        "half": np.full(60, 0.5),
    })
    surp = np.concatenate([np.full(20, 20.0), np.full(20, 8.0), np.full(20, 9.0)])
    build_q = vars(discover_mod)["_build_queue"]
    q = build_q(list(range(60)), Objects(tbl, emb_art), surp, model=mdl, total=15)
    dis_rows = q.loc[q["lane"] == "disagree", "index"].to_numpy(int)
    assert len(dis_rows) > 0
    assert not np.any(dis_rows < 20)


def test_harmonize_radiometry_and_codec() -> None:
    assert len(BAND_REGISTRY) == 34
    f_10, _ = canonical_surface_brightness(
        np.full((8, 8), 2.0),
        np.full((8, 8), 5.0),
        unit="10njy",
        pix_area_arcsec2=0.03**2,
    )
    f_zp, _ = canonical_surface_brightness(
        np.full((8, 8), 2.0),
        np.full((8, 8), 5.0),
        unit="zp",
        pix_area_arcsec2=0.03**2,
        zeropoint_ab=28.9,
    )
    assert np.allclose(f_10, f_zp, rtol=1e-2)


def test_harmonize_resampling_flux_variance_and_sentinels() -> None:
    img = np.random.default_rng(10).normal(0.0, 1.0, (128, 128))
    wht = np.full((128, 128), 4.0)
    img[62:66, 62:66], wht[62:66, 66:70] = np.nan, 0.0
    spec_dn = ResampleSpec(
        src_pix_arcsec=0.03, dst_pix_arcsec=0.09, dst_size=32, rot_deg=15.0
    )
    cut_f, cut_w, _ = resample_affine_area(img, wht, spec_dn)
    rec_f, rec_w = unpack_sanitized_pair(pack_sanitized_pair(cut_f, cut_w))
    assert rec_f.shape == (32, 32)
    assert np.isfinite(rec_f).all()
    assert np.isfinite(rec_w).all()
    assert float(np.min(rec_w)) == 0.0

    up_f, up_w, _ = resample_affine_area(
        np.ones((64, 64), dtype=np.float64),
        np.full((64, 64), 4.0, dtype=np.float64),
        ResampleSpec(
            src_pix_arcsec=0.11, dst_pix_arcsec=0.03, dst_size=32, rot_deg=25.0
        ),
    )
    assert np.allclose(up_f[4:-4, 4:-4], 1.0, atol=1e-5)
    assert float(np.median(up_w[4:-4, 4:-4])) <= 6.0


def test_harmonize_noise_dedup_and_zero_leakage() -> None:
    img = np.random.default_rng(12).normal(0.0, 1.0, size=(100, 100))
    _, alpha, r_k = calibrate_sky_noise(img, np.full((100, 100), 4.0))
    assert 1.5 < alpha < 2.5
    assert r_k.shape == (9, 9)
    assert math.isclose(float(r_k[4, 4]), 1.0, abs_tol=1e-5)

    ra = np.array([150.0, 150.0 + 0.24 / 3600.0, 150.0 + 0.02 / 3600.0])
    mags = np.array([[24.0, 23.5], [24.0, 23.5], [21.0, 20.5]])
    eids = constrained_dedup(ra, np.full(3, 2.0), np.array([0, 0, 1]), mags=mags)
    assert eids[0] != eids[1]
    assert eids[0] == eids[2]
    manifest = SplitManifest([(150.0, 2.0, 30.0)], lockout_buffer_arcsec=60.0)
    ra_s = np.array([150.0, 150.0 + 85.0 / 3600.0, 151.0, 151.0 + 5.0 / 3600.0, 151.1])
    splits = manifest.assign_splits(
        ra_s,
        np.full(5, 2.0),
        np.array([0, 0, 1, 2, 2]),
        val_tiles={2},
        entity_ids=np.array([10, 11, 12, 13, 14]),
    )
    assert splits.tolist() == [
        "test_field",
        "boundary_exclude",
        "boundary_exclude",
        "boundary_exclude",
        "val",
    ]


def _tiny_packed_batch() -> tuple[PackedBandInputs, torch.Tensor]:
    flux = apply_d4_transform(torch.randn((4, 64, 64)) * 3.0, 5)
    wht = apply_d4_transform(torch.ones((4, 64, 64)) * 2.0, 5)
    meta_np = np.stack([
        band_optical_meta("f115w", pix_arcsec=0.03, sigma_med=0.5, is_wide=False),
        band_optical_meta("f444w", pix_arcsec=0.03, sigma_med=0.5, is_wide=False),
        band_optical_meta("f115w", pix_arcsec=0.03, sigma_med=0.5, is_wide=False),
        band_optical_meta("f444w", pix_arcsec=0.09, sigma_med=0.5, is_wide=True),
    ])
    packed = PackedBandInputs(
        flux,
        wht,
        torch.from_numpy(meta_np),
        torch.tensor([0, 0, 1, 1]),
        torch.tensor([0, 1, 0, 2]),
        torch.tensor([0, 1, 0, 1]),
        2,
    )
    sp_mask = torch.zeros((2, 192), dtype=torch.bool)
    sp_mask[:, :16] = True
    return packed, sp_mask


def test_engine1_rope_and_sigreg_collapse_guard() -> None:
    assert torch.isfinite(
        riemann_asinh_weight(torch.tensor([0.0, 5.0, 50.0, 100.0]))
    ).all()
    coords = unified_physical_rope_coords(torch.device("cpu"), torch.float32)
    assert coords.shape == (224, 2)
    assert torch.allclose(coords[128:192], coords[0:64] * 3.0)
    z_ok = torch.randn(128, 32)
    assert float(sigreg_loss(z_ok * 1e-3)) > 5.0 * float(sigreg_loss(z_ok))


def test_engine1_backbone_forward_and_loss() -> None:
    torch.manual_seed(0)
    model = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"])
    teacher = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"])
    FP32MasterEMA(model, decay=0.9998).copy_to(teacher)
    packed, sp_mask = _tiny_packed_batch()
    tokens, readouts, pad_valid = model.forward_tokens(packed, spatial_mask=sp_mask)
    assert tokens.shape == (2, 224, 64)
    assert set(readouts) == {2, 3, 4}
    assert float(tokens[0, 128:192].detach().abs().max()) == 0.0
    sw_idx = torch.nonzero(packed.stream_id == 0, as_tuple=False).flatten()
    u_pred = model.decoder(
        tokens,
        unified_physical_rope_coords(torch.device("cpu"), torch.float32),
        packed.m_opt[sw_idx],
        stream_id=0,
        pad_valid=pad_valid,
    )
    with torch.no_grad():
        t_tok = teacher(packed)[1]
    loss, stats = engine1_total_loss(
        tokens,
        t_tok,
        spatial_mask=sp_mask,
        u_phys_pred=u_pred,
        target_flux_wht=(
            packed.flux_ref[sw_idx],
            packed.wht_cal[sw_idx],
            sp_mask[:, :64]
            .view(2, 8, 8)
            .repeat_interleave(8, dim=1)
            .repeat_interleave(8, dim=2)
            .float(),
        ),
        pad_valid=pad_valid,
        s_pred=model.predict_jepa(tokens, sp_mask, pad_valid=pad_valid),
    )
    assert torch.isfinite(loss)
    assert all(math.isfinite(float(v)) for v in stats.values())


def test_pseudo_huber_wht_loss_zero_and_nan_masking() -> None:
    u_g = torch.zeros((1, 1, 8, 8), requires_grad=True)
    w_z = torch.ones((1, 1, 8, 8))
    w_z[:, :, :4, :4] = 0.0
    loss = pseudo_huber_wht_loss(
        u_g, torch.ones_like(u_g) * 5.0, w_z, pix_mask=torch.ones_like(w_z)
    )
    assert torch.all(torch.autograd.grad(loss, [u_g])[0][:, :, :4, :4] == 0.0)
    nan_loss = pseudo_huber_wht_loss(
        u_g,
        torch.full_like(u_g, float("nan")),
        w_z,
        pix_mask=torch.ones_like(w_z),
    )
    assert float(nan_loss.detach()) == 0.0


def test_engine2_spectral_and_frozen_readout() -> None:
    torch.manual_seed(2)
    enc = OmniSpectraEncoder(SPECTRAL_PRESETS["tiny"])
    flux, ivar = torch.randn(4, 32), torch.ones(4, 32) * 5.0
    flux[0, :4], ivar[0, :4], ivar[1, :] = float("nan"), 0.0, 0.0
    lam = torch.linspace(0.7, 5.1, 32).unsqueeze(0).expand(4, -1)
    z_spec = enc(flux, ivar, lam_um=lam, res_r=torch.full((4, 32), 100.0))
    assert z_spec.shape == (4, 64)
    assert torch.isfinite(z_spec).all()
    assert float(z_spec[1].detach().abs().max()) == 0.0

    toks = [torch.randn(4, 20, 64, requires_grad=True) for _ in range(3)]
    z_img = FrozenInlineSpectralReadout(64, out_dim=64, num_layers=3)(
        toks, torch.ones(4, 20, dtype=torch.bool)
    )
    log_temp = torch.nn.Parameter(torch.tensor(2.3))
    loss = ipsw_siglip_loss(
        z_img, z_spec, sample_weights=torch.ones(4), log_temp=log_temp
    )
    grads = torch.autograd.grad(loss, [*toks, log_temp], allow_unused=True)
    assert all(g is None for g in grads[:-1])
    assert grads[-1] is not None


def test_engine2_retrieval_and_sed_nan_resilience() -> None:
    rng = np.random.default_rng(7)
    idx, sims, ood = nonparametric_nirspec_retrieval(
        rng.normal(0.0, 1.0, (4, 16)), rng.normal(0.0, 1.0, (8, 16)), k=2
    )
    assert idx.shape == (4, 2)
    assert sims.shape == (4, 2)
    assert np.isfinite(ood).all()
    lam_np = np.array([0.9, 1.15, 1.5, 2.0, 2.77, 3.56, 4.10, 4.44])
    dlam_np = np.array([0.19, 0.22, 0.32, 0.46, 0.67, 0.79, 0.44, 1.02])
    f_nan = np.ones((2, 8)) * 10.0
    f_nan[0, 2] = np.nan
    bf = analytical_sed_bayes_factors(
        f_nan, np.ones((2, 8)), lam_um=lam_np, dlam_um=dlam_np
    )
    assert {"lrd", "brown_dwarf", "lrd_vs_bd", "dropout_z10", "pop3_heii"} <= set(bf)
    assert np.isnan(bf["white_dwarf"]).all()
    assert all(np.isfinite(v).all() for k, v in bf.items() if k != "white_dwarf")


def test_engine3_residuals_vib_and_nll() -> None:
    score, ctx_m = make_guarded_checkerboard_masks(64, 64, core=8, guard=2)
    assert int(np.min(score.sum(axis=0))) == 1
    assert int(np.max(score.sum(axis=0))) == 1
    assert int(ctx_m.sum()) > int(score.sum())

    unet = HeteroscedasticResidualUNet(RESIDUAL_PRESETS["tiny"])
    mu, lv = unet(torch.randn(2, 4, 31, 31), torch.randn(2, 6))
    assert mu.shape == (2, 31, 31)
    assert lv.shape == (2, 31, 31)
    assert float(mu[0, 6:-6, 6:-6].detach().std()) > 1e-4
    y_nan, m_nll = torch.randn(2, 31, 31), torch.ones(2, 31, 31)
    y_nan[0, 0, 0], m_nll[0, 0, 0] = float("nan"), 0.0
    loss = direct_heteroscedastic_nll(
        y_nan, mu, lv, var_alea=torch.ones(2, 31, 31), mask=m_nll
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(torch.autograd.grad(loss, [mu])[0]).all()


def test_engine3_prewhitened_maps_and_masking() -> None:
    sky = np.random.default_rng(11).normal(0.0, 1.0, size=(3, 64, 64))
    wht = np.ones((3, 64, 64))
    sky[0, 18:22, 40:44] += 8.0
    wht[0, 5, 5] = 0.0
    rk = np.zeros((9, 9))
    rk[4, 4] = 1.0
    maps = whitened_localization_maps(
        sky,
        azimuthal_host_subtract(sky, wht),
        wht,
        ctx=LocalizationContext(autocorr_9x9=rk, fwhm_px=np.array([1.7, 2.0, 3.0])),
    )
    assert float(maps["s_pt"][0, 20, 42]) > 8.0
    assert float(maps["s_pt"][0, 5, 5]) == 0.0
    assert float(np.max(np.abs(maps["s_chrom"]))) > 4.0


def test_engine4_sae_and_artifact_steering() -> None:
    torch.manual_seed(3)
    sae = BatchTopKSAE(in_dim=16, dict_size=64, top_k=8, aux_k=16)
    x = torch.randn(8, 16) * 5.0
    rec, acts, loss = sae(x)
    assert rec.shape == x.shape
    assert acts.shape == (8, 64)
    assert torch.isfinite(loss)
    assert float(cast("torch.Tensor", sae.sigma_ref).item()) > 10.0
    res = sae.steer_and_score(x, torch.tensor([0, 1, 2]))
    assert bool(((res.rho_art >= 0.0) & (res.rho_art <= 1.0)).all())
    assert res.top_idx.shape == (8, 32)
    gated = artifact_gated_disagreement(np.array([5.0, 5.0]), np.array([0.05, 0.50]))
    assert float(gated[1]) == 0.0


def test_engine4_deconfounded_manifold_and_pair_surprisal() -> None:
    rng = np.random.default_rng(9)
    z_ref = rng.normal(0.0, 0.1, (60, 16))
    z_ref[:, 0] += 1.0
    u_obs = rng.uniform(0.0, 1.0, (60, 13))
    u_obs[:, 12] = (np.arange(60) < 5).astype(float)
    meta = _ref_meta(60, u_obs=u_obs)
    q_meta = _ref_meta(2, u_obs=u_obs[:2], ra=np.array([15.0, 15.1]), query=True)
    ood = DeconfoundedReferenceIndex(z_ref, meta).query_cohort_ood(
        z_ref[:2], q_meta, cohort=20, k=5
    )
    assert np.isfinite(ood).all()
    mpc = MidPCResidualModel(pc_lo=2, pc_hi=8).fit(z_ref)
    assert np.allclose(
        mpc.score(z_ref[:2]),
        shrinkage_mid_pc_residual(z_ref, z_ref[:2], pc_lo=2, pc_hi=8),
    )
    assert (
        ConceptPairSurprisal(8)
        .fit([[0, 1]] * 20)
        .score_one([(0, 1.0), (0, 1.0), (1, 1.0)])
        == 0.0
    )
    assert NonCircularTensionMLP(n_splits=3, seed=1).fit_score(
        z_ref, rng.normal(0.0, 1.0, (60, 3)), groups=np.arange(60) % 6
    ).shape == (60,)


def test_detectability_ceiling_invariants() -> None:
    ceil = evaluate_detectability_ceiling(
        seed=42, snr_grid=(4.0, 5.0, 7.0), n_trials=40
    )
    assert ceil["point_null_ks"] < 0.05
    assert ceil["arc_null_ks"] < 0.06
    assert ceil["point_transient_curve"][1]["efficiency_ratio"] > 0.78
    assert ceil["einstein_arc_curve"][1]["efficiency_ratio"] > 0.62
    for auc in ceil["sed_class_aurocs"].values():
        assert auc >= 0.90
    inv = ceil["physics_invariants"]
    assert abs(inv["wht_1e4x_loss_ratio"] - 1.0) < 1e-4
    assert abs(inv["bright_1000sig_calib_ratio"] - 1.0) < 0.05
    assert inv["arc_100sig_to_2sig_grad_ratio"] > 1.0
    assert inv["fp32_ema_update_frac"] == 1.0
    assert inv["dual_agn_preserved"] == 1.0
    assert inv["sae_art_rho_med"] > 0.50
    assert inv["sae_clean_rho_med"] < 0.20
    assert inv["spike_adjacent_pos_cos"] > 0.99
    assert inv["tied_evt_constant_max"] == 0.0
    assert ceil["manifold_and_zhulong"]["zhulong_tension_rank"] <= 2.0
    assert ceil["manifold_and_zhulong"]["zhulong_eb_pair_bits"] > 4.0


def test_cloud_stage0_train_fifo_and_sync_errors(tmp_path: Path) -> None:
    st0 = run_stage0_gates(
        tmp_path / "s0", preset="tiny", unassign=False, gates="0.2,0.3,0.4"
    )
    assert st0["gate_0_2_harmonize_codec"]["pass"]
    assert st0["gate_0_3_fifo_streamer"]["pass"]
    assert st0["gate_0_4_backbone_resume"]["pass"]

    sync_dir = tmp_path / "sync"
    tr = train_steps(
        preset="tiny",
        work_dir=tmp_path / "tr",
        max_steps=2,
        unassign=False,
        options=TrainOptions(sync_dir=sync_dir, grad_checkpointing=True),
    )
    assert tr["steps_completed"] == 2
    assert (sync_dir / "ckpt_latest.pt").exists()
    assert (tmp_path / "tr" / "milestones" / "tiny_bf16.safetensors").exists()

    src_shards = []
    for i in range(4):
        p = tmp_path / f"shard_{i}.bin"
        p.write_bytes(b"jwst" * 64)
        src_shards.append((p.name, p.as_uri()))
    fifo_dir = tmp_path / "fifo"
    for path in stream_shards_fifo(src_shards, fifo_dir=fifo_dir, max_slots=2):
        assert path.exists()
        break
    assert list(fifo_dir.glob("*")) == []

    syncer = AtomicCheckpointSyncer(
        tmp_path / "err_ckpt", sync_fn=_raiser(RuntimeError("simulated_upload_failure"))
    )
    syncer.save_atomic(_bytes_writer(b"x"))
    with pytest.raises(RuntimeError, match="simulated_upload_failure"):
        syncer.wait_sync()


def test_decoder_dedup_and_lw_only_training(tmp_path: Path) -> None:
    torch.manual_seed(5)
    mdl = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"])
    packed, sp_mask = _tiny_packed_batch()
    s_tok, _, pad_valid = mdl.forward_tokens(packed, spatial_mask=sp_mask)
    coords = unified_physical_rope_coords(torch.device("cpu"), torch.float32)
    b_idx = torch.tensor([0, 0, 1])
    u_fast = mdl.decoder.decode_band(
        mdl.decoder.encode_tokens(s_tok, coords, pad_valid=pad_valid),
        packed.m_opt[:3],
        stream_id=0,
        target_batch_idx=b_idx,
    )
    u_ref = mdl.decoder(
        s_tok[b_idx], coords, packed.m_opt[:3], stream_id=0, pad_valid=pad_valid[b_idx]
    )
    assert torch.allclose(u_fast, u_ref, atol=1e-5)

    lw_only = replace(packed, stream_id=torch.ones_like(packed.stream_id))
    tr_lw = train_steps(
        preset="tiny",
        work_dir=tmp_path / "tr_lw",
        max_steps=1,
        unassign=False,
        options=TrainOptions(batch_iter=iter([lw_only]), device=torch.device("cpu")),
    )
    assert math.isfinite(float(tr_lw["last_loss"]))


def test_laptop_deploy_chunks_and_isolated_pass(tmp_path: Path) -> None:
    dep = LaptopDeployConfig(work_dir=tmp_path / "dep", n_objects=4500, chunk_size=2000)
    assert len(pending_chunks(dep, "pass1")) == 3
    mark_chunk_done(dep.work_dir, "pass1", 0)
    assert len(pending_chunks(dep, "pass1")) == 2
    assert run_isolated_pass("json.tool", ["--help"]) == 0


def test_laptop_pipeline_rejects_changed_key_or_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = LaptopDeployConfig(work_dir=tmp_path, n_objects=1000, chunk_size=100)
    for name in PASS_NAMES:
        for c_idx in range(10):
            mark_chunk_done(tmp_path, name, c_idx)
    with pytest.raises(ValueError, match=r"without run_key\.json"):
        run_pipeline(cfg, {})
    (tmp_path / "run_key.json").write_text("[1000, 100]", encoding="utf-8")
    done = run_pipeline(cfg, {})
    assert set(done.values()) == {0}
    for n_objects, chunk_size in ((5000, 100), (1000, 500), (5000, 500)):
        changed = LaptopDeployConfig(tmp_path, n_objects, chunk_size)
        with pytest.raises(ValueError, match=r"holds a run with key .*\[1000, 100\]"):
            run_pipeline(changed, {})
    with pytest.raises(KeyError, match="Unknown pass name"):
        run_pipeline(cfg, {"pass9_typo": "json.tool"})
    ens_dir = tmp_path / "ens"
    ens_dir.mkdir()
    b0, b1, u0, ref_m, bl_m = (
        ens_dir / f for f in ("b0.st", "b1.st", "u0.st", "ref.json", "bl.json")
    )
    for idx, fp in enumerate((b0, b1, u0, ref_m, bl_m)):
        fp.write_bytes(f"v1-{idx}".encode())
    spec = {
        "backbones": [str(b0), str(b1)],
        "unets": [str(u0)],
        "ref": str(ref_m),
        "blind": str(bl_m),
    }
    (ens_dir / "ensemble.json").write_text(json.dumps(spec), encoding="utf-8")
    ens_cfg = LaptopDeployConfig(work_dir=ens_dir, n_objects=10)
    (ens_dir / "run_key.json").write_text(
        vars(deploy_mod)["_run_key_payload"](ens_cfg), encoding="utf-8"
    )
    for name in PASS_NAMES:
        mark_chunk_done(ens_dir, name, 0)
    assert set(run_pipeline(ens_cfg, {}).values()) == {0}
    with monkeypatch.context() as mp:
        mp.setattr(deploy_mod, "CACHE_VERSION", 999)
        with pytest.raises(ValueError, match="holds a run with key"):
            run_pipeline(ens_cfg, {})
    # Rewriting a checkpoint in place at the same path must invalidate the run key.
    b0.write_bytes(b"v2-new-milestone")
    with pytest.raises(ValueError, match="holds a run with key"):
        run_pipeline(ens_cfg, {})


def test_ensemble_ranks_consensus_and_flags_seed_splits() -> None:
    rng = np.random.default_rng(0)
    comps = rng.normal(size=(7, 400)) + 0.1 * rng.normal(size=(2, 7, 400))
    comps[:, :, 0] = 20.0
    comps[0, :, 1], comps[1, :, 1] = 10.0, -10.0
    comps[0, :, 2], comps[1, :, 2] = 10.0, -10.0
    # Single-seed artefact (0.90 vs 0.05 gives mean 0.475 < 0.5) must still gate OOD.
    rho = np.zeros((2, 400))
    rho[0, 2], rho[1, 2] = 0.90, 0.05
    same = np.zeros(400, dtype=np.intp)
    combined, ood, _ = lw_mod.ensemble(
        comps, rho, np.zeros(400), fids=same, strata=same
    )
    assert int(np.argmax(combined)) == 0
    assert int(np.argmax(ood)) == 1
    assert ood[2] == 0.0
    # Three-seed ensembles preserve consensus and multi-seed disagreement.
    comps3 = np.concatenate([comps, comps[:1]], axis=0)
    rho3 = np.concatenate([rho, np.zeros((1, 400))], axis=0)
    comb3, ood3, z3 = lw_mod.ensemble(
        comps3, rho3, np.zeros(400), fids=same, strata=same
    )
    assert z3.shape == (3, 7, 400)
    assert int(np.argmax(comb3)) == 0
    assert int(np.argmax(ood3)) == 1
    assert ood3[2] == 0.0


def test_exploit_lane_ignores_axes_that_cannot_lead(tmp_path: Path) -> None:
    arch = replace(_blind_archive(20), z_cls=np.eye(20, dtype=np.float32))
    z = np.zeros((1, len(stage_e34.COMPONENT_NAMES), 20), dtype=np.float32)
    z[0, stage_e34.COMPONENT_NAMES.index("ax1_patch"), 18] = 9.0
    z[0, stage_e34.COMPONENT_NAMES.index("ax2_e3c"), 19] = 5.0
    payload = {
        "sample_id": np.array(arch.sample_ids),
        "combined": np.arange(20.0, 0.0, -1.0),
        "ood": np.zeros(20),
        "rho_art": np.zeros(20),
        "z": z,
        "quarantine_seeds": np.zeros((1, 20), dtype=bool),
    }
    vars(lw_mod)["_write_ensemble_outputs"](
        tmp_path, [arch], payload=payload, fids=np.zeros(20, dtype=np.intp)
    )
    q = pd.read_csv(tmp_path / "ensemble_queue.csv")
    assert q.loc[q["lane"] == "exploit", "sample_id"].iloc[0] == "b19"


def test_v7_queue_lists_a_source_once_per_lane(tmp_path: Path) -> None:
    """Sixty rows share one position here, so no lane can hold two of them."""
    rng = np.random.default_rng(106)
    sed_lnb = np.full((60, len(spectral_mod.SED_CLASS_KEYS)), -2.0, dtype=np.float32)
    payload = _make_v7_channel_payload(
        rng,
        sed_lnb,
        combined=rng.normal(size=60),
        quarantine_seeds=np.arange(60)[None, :] >= 50,
    )
    arch = replace(_blind_archive(60), ra_deg=np.full(60, 150.0))
    vars(lw_mod)["_write_ensemble_outputs"](
        tmp_path, [arch], payload=payload, fids=np.zeros(60, dtype=np.intp), v7=True
    )
    q = pd.read_csv(tmp_path / "ensemble_queue.csv")
    assert {"Q6_unimagined_ood", "Q0_quarantined_audit"} <= set(q["lane"])
    assert q["lane"].is_unique


def test_laptop_worker_guards(tmp_path: Path) -> None:
    b0, b1, b0_copy, b_same = (
        tmp_path / f
        for f in ("b0.safetensors", "b1.pt", "b0_copy.safetensors", "b_same.pt")
    )
    save_file(
        {"w": torch.zeros(1)},
        str(b0),
        metadata={"seed": "1", "flux_unit": "nJy"},
    )
    torch.save({"seed": 2, "step": 1, "student": {"w": torch.ones(1)}}, b1)
    b0_copy.write_bytes(b0.read_bytes())
    torch.save({"seed": 1, "step": 2, "student": {"w": torch.full((1,), 2.0)}}, b_same)
    u0, u0_copy, u_bad, u_fail = (
        tmp_path / f"{k}.safetensors" for k in ("u0", "u0_copy", "u_bad", "u_fail")
    )
    save_file(
        {"w": torch.zeros(1)}, str(u0), metadata={"flux_unit": "nJy", "c1_gate": "pass"}
    )
    u0_copy.write_bytes(u0.read_bytes())
    save_file({"w": torch.zeros(1)}, str(u_bad))
    save_file(
        {"w": torch.zeros(1)},
        str(u_fail),
        metadata={"flux_unit": "nJy", "c1_gate": "fail"},
    )
    validate = vars(lw_mod)["_validate_spec"]
    (tmp_path / "r.json").write_text("{}", encoding="utf-8")
    (tmp_path / "b.json").write_text("{}", encoding="utf-8")
    base = {
        "ref": str(tmp_path / "r.json"),
        "blind": str(tmp_path / "b.json"),
        "backbones": [str(b0), str(b1)],
        "unets": [str(u0)],
    }
    validate(base)
    for patch, exc, msg in (
        ({"backbones": [str(b0), str(b0_copy)]}, ValueError, "two distinct"),
        ({"backbones": [str(b0), str(b_same)]}, ValueError, "distinct training seeds"),
        ({"unets": [str(u_bad)]}, RuntimeError, "flux_unit"),
        ({"unets": [str(u_fail)]}, RuntimeError, "c1_gate"),
        ({"unets": [str(u0), str(u0_copy)]}, ValueError, "identical checkpoint"),
    ):
        with pytest.raises(exc, match=msg):
            validate({**base, **patch})
    with pytest.raises(ValueError, match="missing for field"):
        vars(lw_mod)["_field_kernel"]({}, "cosmos_gold_000001")
    bad_args = vars(lw_mod)["_parse_args"]([
        "--work-dir",
        str(tmp_path),
        "--pass-name",
        PASS_NAMES[0],
        "--n-objects",
        "10",
        "--start-row",
        "0",
        "--end-row",
        "5",
    ])
    with pytest.raises(ValueError, match="cover every object"):
        vars(lw_mod)["_resolve_n_objects"](bad_args)


def test_laptop_worker_output_writer_excludes_single_seed_artefacts(
    tmp_path: Path,
) -> None:
    out = tmp_path / "unet"
    out.mkdir()
    np.savez(
        out / "00000.npz",
        ids=np.array(["f_0", "f_1", "f_2"]),
        rows=np.zeros((3, 5), dtype=np.float32),
    )
    # Leftover partial temp files must be ignored by the 5-digit shard glob.
    (out / "00001.part-999.npz").write_bytes(b"corrupt")
    ids, e3c, mi = vars(lw_mod)["_load_unet_named_shards"](out, 3)
    assert ids == ["f_0", "f_1", "f_2"]
    assert e3c.shape == (3, 4)
    assert mi.shape == (3,)
    # Single-seed quarantine on row 1 must keep it out of the disagree lane.
    arch = replace(
        _blind_archive(3),
        sample_ids=ids,
        field_names=["f"] * 3,
        ra_deg=np.array([1.0, 2.0, 3.0]),
        dec_deg=np.zeros(3),
        z_cls=np.eye(3, 4, dtype=np.float32),
    )
    flags = np.array([[False, True, False], [False, False, False]])
    payload = {
        "sample_id": np.array(ids, dtype=np.str_),
        "field": np.array(["f"] * 3, dtype=np.str_),
        "combined": np.array([5.0, 1.0, 2.0]),
        "ood": np.array([0.1, 99.0, 3.0]),
        "rho_art": np.zeros(3, dtype=np.float64),
        "z": np.ones((2, 7, 3), dtype=np.float32),
        "quarantine": flags.all(axis=0),
        "quarantine_seeds": flags,
    }
    vars(lw_mod)["_write_ensemble_outputs"](
        tmp_path, [arch, arch], payload=payload, fids=np.zeros(3, dtype=np.intp)
    )
    with np.load(tmp_path / "ensemble_scores.npz", allow_pickle=False) as z:
        assert z["quarantine"].shape == (3,)
        assert z["quarantine_seeds"].shape == (2, 3)
        assert z["field"].tolist() == ["f", "f", "f"]
    q = pd.read_csv(tmp_path / "ensemble_queue.csv")
    assert "f_1" not in q.loc[q["lane"] == "disagree", "sample_id"].tolist()


def test_wave_m4_provenance_deblend_and_preset_guards(tmp_path: Path) -> None:
    assert BACKBONE_PRESETS["jwst_vit_1b"].num_band_tokens == 36
    assert RESIDUAL_PRESETS["het_75m"].base_ch == 160
    assert RESIDUAL_PRESETS["het_75m"].blocks_per_stage == 4
    model = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"])
    st_path = export_inference_safetensors(
        model, tmp_path / "tiny_bf16.safetensors", preset="tiny"
    )
    assert read_safetensors_metadata(st_path)["preset"] == "tiny"
    with pytest.raises(ValueError, match="exported for preset"):
        load_backbone_checkpoint(model, st_path, preset="vit_l_plus_36")
    load_backbone_checkpoint(model, st_path, preset="tiny")
    # SEP flag bit 1 marks deblended sources and must be kept. Bit 2 is dropped.
    tbl = fits.BinTableHDU.from_columns([
        fits.Column(name="ra", format="D", array=[10.0, 10.1, 10.2]),
        fits.Column(name="dec", format="D", array=[1.0, 1.1, 1.2]),
        fits.Column(name="flag", format="J", array=[0, 1, 2]),
    ])
    phot_p = tmp_path / "cat_phot.fits"
    tbl.writeto(phot_p)
    ra, _ = vars(harvest_mod)["_read_phot_catalog"](phot_p, max_sources=0, seed=0)
    assert ra.tolist() == [10.0, 10.1]


def test_wave_m43_multi_seed_and_c1_gate(tmp_path: Path) -> None:
    bbs = [tmp_path / f"s{i}.safetensors" for i in range(1, 4)]
    for idx, p in enumerate(bbs, start=1):
        save_file(
            {"w": torch.full((1,), float(idx))},
            str(p),
            metadata={"seed": str(idx), "flux_unit": "nJy"},
        )
    u0, u_nogate = tmp_path / "u0.safetensors", tmp_path / "u_nogate.safetensors"
    save_file(
        {"w": torch.zeros(1)}, str(u0), metadata={"flux_unit": "nJy", "c1_gate": "pass"}
    )
    save_file({"w": torch.zeros(1)}, str(u_nogate), metadata={"flux_unit": "nJy"})
    validate = vars(lw_mod)["_validate_spec"]
    r_man, b_man = tmp_path / "r3.json", tmp_path / "b3.json"
    r_man.write_text("{}", encoding="utf-8")
    b_man.write_text("{}", encoding="utf-8")
    spec3 = {
        "ref": str(r_man),
        "blind": str(b_man),
        "backbones": [str(p) for p in bbs],
        "unets": [str(u0)],
        "unet_preset": "het_75m",
        "tta_views": 8,
    }
    validate(spec3)
    with pytest.raises(ValueError, match="Unknown unet_preset"):
        validate({**spec3, "unet_preset": "nope"})
    with pytest.raises(ValueError, match="Unsupported tta_views"):
        validate({**spec3, "tta_views": 6})
    with pytest.raises(RuntimeError, match="c1_gate"):
        validate({**spec3, "unets": [str(u_nogate)]})


def test_wave_m43_paired_band_dropout() -> None:
    m_opt = torch.tensor(
        [
            [0.5, -1.0, 0, 0, 0, 0],
            [0.5, -1.0, 0, 0, 0, 1],
            [1.0, -1.0, 0, 0, 0, 0],
            [1.0, -1.0, 0, 0, 0, 1],
        ],
        dtype=torch.float32,
    )
    packed = PackedBandInputs(
        flux_ref=torch.zeros((4, 64, 64)),
        wht_cal=torch.ones((4, 64, 64)),
        m_opt=m_opt,
        batch_idx=torch.zeros(4, dtype=torch.long),
        stream_id=torch.tensor([1, 2, 1, 2], dtype=torch.long),
        band_slot=torch.tensor([0, 0, 1, 1], dtype=torch.long),
        batch_size=1,
    )
    drop_fn = vars(cloud_mod)["_apply_band_dropout"]
    torch.manual_seed(0)
    for _ in range(10):
        slots = drop_fn(packed, drop_prob=0.5)[0].band_slot.tolist()
        assert slots.count(0) in {0, 2}
        assert slots.count(1) in {0, 2}
    cast_fn = vars(cloud_mod)["_cast_opt_state"]
    opt_sd = {
        "state": {
            0: {
                "exp_avg": torch.ones(4, dtype=torch.float32),
                "absmax1": torch.ones(4, dtype=torch.float32),
                "state1": torch.ones(4, dtype=torch.uint8),
            }
        },
        "param_groups": [],
    }
    comp = cast_fn(opt_sd, to_bf16=True)["state"][0]
    assert comp["exp_avg"].dtype == torch.bfloat16
    assert comp["absmax1"].dtype == torch.float32
    assert comp["state1"].dtype == torch.uint8


def test_wave_m45_random_band_dropout_and_optim_guard() -> None:
    bsz = 16
    per_obj_sid = torch.tensor([0, 0, 1, 2, 1, 2], dtype=torch.long)
    packed = PackedBandInputs(
        flux_ref=torch.zeros((bsz * 6, 64, 64)),
        wht_cal=torch.ones((bsz * 6, 64, 64)),
        m_opt=torch.tensor(
            [
                [-0.7, -1.0, 0, 0, 0, 0],
                [-0.3, -1.0, 0, 0, 0, 0],
                [0.5, -1.0, 0, 0, 0, 0],
                [0.5, -1.0, 0, 0, 0, 1],
                [1.0, -1.0, 0, 0, 0, 0],
                [1.0, -1.0, 0, 0, 0, 1],
            ],
            dtype=torch.float32,
        ).repeat(bsz, 1),
        batch_idx=torch.arange(bsz).repeat_interleave(6),
        stream_id=per_obj_sid.repeat(bsz),
        band_slot=torch.tensor([0, 1, 2, 2, 3, 3], dtype=torch.long).repeat(bsz),
        batch_size=bsz,
    )
    torch.manual_seed(0)
    dropped_bluest = 0
    for _ in range(40):
        _, keep = vars(cloud_mod)["_apply_band_dropout"](packed, drop_prob=0.35)
        kept = torch.zeros(bsz).index_add_(0, packed.batch_idx, keep.float())
        assert bool((kept > 0).all())
        k_obj = keep.view(bsz, 6)
        assert bool((k_obj[:, 2] == k_obj[:, 3]).all())
        assert bool((k_obj[:, 4] == k_obj[:, 5]).all())
        dropped_bluest += int((~k_obj[:, 0]).sum())
    assert dropped_bluest > 0
    validate = vars(cloud_mod)["_validate_ckpt_identity"]
    base_st = {
        "student": {"flux_unit_njy": torch.tensor(1)},
        "preset": "tiny",
        "seed": 1,
    }
    validate(base_st, preset="tiny", seed=1, optim="adamw")
    with pytest.raises(ValueError, match="Checkpoint optimizer"):
        validate(base_st, preset="tiny", seed=1, optim="adamw8bit")
    validate(
        {**base_st, "optim": "adamw8bit"},
        preset="tiny",
        seed=1,
        optim="adamw8bit",
    )


def test_wide_twins_are_hidden_with_their_lw_arm() -> None:
    m_opt = torch.zeros((4, 6))
    m_opt[:, 0] = torch.log(torch.tensor([4.4, 4.4, 7.7, 4.4]) / 2.0)
    packed = PackedBandInputs(
        flux_ref=torch.zeros((4, 64, 64)),
        wht_cal=torch.ones((4, 64, 64)),
        m_opt=m_opt,
        batch_idx=torch.tensor([0, 0, 0, 1]),
        stream_id=torch.tensor([1, 2, 2, 2]),
        band_slot=torch.arange(4),
        batch_size=2,
    )
    cfg = BackboneConfig()
    n_arm = cfg.n_core_tokens
    sp_mask = torch.zeros((2, 3 * n_arm), dtype=torch.bool)
    sp_mask[0, n_arm : 2 * n_arm] = True
    drop = vars(cloud_mod)["_drop_leaking_twins"]
    # Only the F444W twin of the object with a hidden LW arm goes. MIRI stays.
    assert drop(packed, sp_mask, cfg=cfg).band_slot.tolist() == [0, 2, 3]
    kept = drop(packed, torch.zeros_like(sp_mask), cfg=cfg)
    assert kept.band_slot.tolist() == [0, 1, 2, 3]


def test_wave_m4_recon_stream_ema_and_nonfinite_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packed = vars(cloud_mod)["_make_dummy_packed"](torch.device("cpu"), batch_size=2)
    # Drop stream 0 from object 0 so only object 1 keeps stream 0 in s_packed.
    keep = ~((packed.batch_idx == 0) & (packed.stream_id == 0))
    s_packed = PackedBandInputs(
        packed.flux_ref[keep],
        packed.wht_cal[keep],
        packed.m_opt[keep],
        packed.batch_idx[keep],
        packed.stream_id[keep],
        packed.band_slot[keep],
        packed.batch_size,
    )
    pick_stream = vars(cloud_mod)["_select_recon_stream"]
    for _ in range(12):
        sid, idx = pick_stream(s_packed, packed)
        live_b = set(s_packed.batch_idx[s_packed.stream_id == sid].tolist())
        assert set(packed.batch_idx[idx].tolist()).issubset(live_b)
    # Fresh runs ramp EMA decay. Resumed and warm-start runs keep constant 0.9998.
    fresh = vars(cloud_mod)["_init_training_state"](
        "tiny", work_dir=tmp_path / "f", lr=1e-3, device=torch.device("cpu")
    )
    vars(cloud_mod)["_update_ema"](fresh, 0)
    assert fresh.ema.decay < 0.5
    resumed = replace(fresh, start_step=5, ramp_ema=False)
    resumed.ema.decay = 0.9998
    vars(cloud_mod)["_update_ema"](resumed, 5)
    assert resumed.ema.decay == pytest.approx(0.9998)
    # step_grad_finite skips non-finite grads and re-raises unrelated RuntimeErrors.
    w = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([w], lr=0.1)
    assert step_grad_finite([w], opt, (w * float("nan")).sum(), label="t") is None
    assert w.grad is None
    assert step_grad_finite([w], opt, (w**2).sum(), label="t") is not None

    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_", _raiser(RuntimeError("CUDA out of memory"))
    )
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        step_grad_finite([w], opt, (w**2).sum(), label="t")


def test_unet_host_and_quick_e3c_host_override() -> None:
    torch.manual_seed(0)
    net_a = residuals_mod.HeteroscedasticResidualUNet(
        residuals_mod.RESIDUAL_PRESETS["tiny"]
    ).eval()
    torch.manual_seed(1)
    net_b = residuals_mod.HeteroscedasticResidualUNet(
        residuals_mod.RESIDUAL_PRESETS["tiny"]
    ).eval()
    masks = tuple(
        torch.from_numpy(m) for m in residuals_mod.make_guarded_checkerboard_masks()
    )
    flux = torch.zeros((2, 64, 64), dtype=torch.float32)
    flux[:, 31:33, 31:33] = 5.0
    sample = {
        "flux": flux,
        "wht": torch.ones((2, 64, 64), dtype=torch.float32),
        "m_opt": torch.stack([
            torch.from_numpy(
                band_optical_meta(b, pix_arcsec=0.03, sigma_med=1.0, is_wide=False)
            )
            for b in ("f150w", "f277w")
        ]),
        "stream_id": torch.tensor([0, 1], dtype=torch.int64),
        "band_slot": torch.tensor([0, 1], dtype=torch.int64),
    }
    tensors = (sample["flux"], sample["wht"], sample["m_opt"])
    host, var_epi, mi_diff = vars(lw_mod)["_unet_host"]([net_a, net_b], masks, tensors)
    _, _, mi_same = vars(lw_mod)["_unet_host"]([net_a, net_a], masks, tensors)
    assert host.shape == (2, 64, 64)
    assert bool(torch.isfinite(host).all())
    assert float(var_epi.min()) >= 0.0
    assert float(mi_diff.mean()) > float(mi_same.mean())
    scores = vars(stage_e34)["_quick_e3c_max_scores"](
        sample, host=(host.numpy(), var_epi.numpy())
    )
    assert scores.shape == (4,)
    assert bool(np.isfinite(scores).all())
    with pytest.raises(ValueError, match="Expected host arrays"):
        vars(stage_e34)["_quick_e3c_max_scores"](
            sample, host=(np.zeros((1, 64, 64)), np.zeros((1, 64, 64)))
        )


def test_unet_rows_matches_single_sample_on_ragged_batch() -> None:
    torch.manual_seed(0)
    net = residuals_mod.HeteroscedasticResidualUNet(
        residuals_mod.RESIDUAL_PRESETS["tiny"]
    ).eval()
    masks = tuple(
        torch.from_numpy(m) for m in residuals_mod.make_guarded_checkerboard_masks()
    )

    def _sample(n_core: int, peak: float) -> dict[str, torch.Tensor]:
        n_b = max(n_core, 1)
        f = torch.zeros((n_b, 64, 64), dtype=torch.float32)
        f[:, 30:34, 30:34] = peak
        sid = torch.arange(n_b, dtype=torch.int64) if n_core else torch.tensor([2])
        return {
            "flux": f,
            "wht": torch.ones((n_b, 64, 64), dtype=torch.float32),
            "m_opt": torch.stack([
                torch.from_numpy(
                    band_optical_meta(
                        "f150w", pix_arcsec=0.03, sigma_med=1.0, is_wide=n_core == 0
                    )
                )
                for _ in range(n_b)
            ]),
            "stream_id": sid,
            "band_slot": torch.arange(n_b, dtype=torch.int64),
        }

    batch = [_sample(2, 6.0), _sample(0, 9.0), _sample(1, 3.0)]
    rk = np.zeros((9, 9), dtype=np.float64)
    rk[4, 4] = 1.0

    def _run_unet_batch(
        items: list[dict[str, torch.Tensor]], kernels: list[np.ndarray]
    ) -> list[list[float]]:
        parts = vars(lw_mod)["_unet_chunk_gpu"](
            [net], masks, items, dev=torch.device("cpu"), e3c_v7=False
        )
        if parts is None:
            return [[0.0] * 5 for _ in items]
        e3c, mi = vars(lw_mod)["_score_e3c_cpu_batch"](
            items, kernels, parts, e3c_v7=False
        )
        return [[*row, u] for row, u in zip(e3c, mi, strict=True)]

    got = _run_unet_batch(batch, [rk, rk, rk])
    single = [_run_unet_batch([s], [rk])[0] for s in batch]
    assert np.allclose(got, single, atol=1e-5)
    assert got[1] == [0.0, 0.0, 0.0, 0.0, 0.0]


def test_compact_gap_rule_includes_unstamped_faint_resolved() -> None:
    df = pd.DataFrame({
        "label": [1, 2, 3, compact_mod.OFFSET + 1],
        "a_arcsec": [0.18, 0.18, 0.08, 0.25],
        "area": [80.0, 80.0, 20.0, 120.0],
        "sn": [22.0, 55.0, 15.0, 25.0],
        "f_f444w_10": [10.0, 10.0, 10.0, 2.0],
        "f_f444w_25": [30.0, 30.0, 15.0, 20.0],
    })
    # Row 0 is an unstamped gap source (S/N 22) and returns True. Row 1 is
    # stamped and returns False. Row 2 is compact and returns True, whereas row 3
    # is a large red-only non-point source and returns False.
    assert compact_mod.is_candidate(df).tolist() == [True, False, True, False]


def _write_synth_fits_pair(
    root: Path, band: str, *, ra0: float, dec0: float
) -> tuple[Path, Path]:
    rng = np.random.default_rng(zlib.crc32(band.encode()))
    hdr = fits.Header({
        "NAXIS": 2,
        "NAXIS1": 160,
        "NAXIS2": 160,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": 80.0,
        "CRPIX2": 80.0,
        "CRVAL1": ra0,
        "CRVAL2": dec0,
        "CDELT1": -0.03 / 3600.0,
        "CDELT2": 0.03 / 3600.0,
        "BUNIT": "MJy/sr",
    })
    sci_p, wht_p = root / f"{band}_sci.fits", root / f"{band}_wht.fits"
    fits.PrimaryHDU(rng.normal(0.0, 0.5, (160, 160)).astype(np.float32), hdr).writeto(
        sci_p, overwrite=True
    )
    fits.PrimaryHDU(np.full((160, 160), 4.0, dtype=np.float32), hdr).writeto(
        wht_p, overwrite=True
    )
    return sci_p, wht_p


def test_dja_index_parser_and_end_to_end_shard_training(tmp_path: Path) -> None:
    html = (
        '<a href="https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/'
        'testf-grizli-v7.4-f115w-clear_drc_sci.fits.gz">a</a>'
        '<a href="https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/'
        'testf-grizli-v7.4-f115w-clear_drc_wht.fits.gz">b</a>'
        '<a href="https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/'
        'testf-grizli-v7.4-f444w-clear_drz_sci.fits.gz">c</a>'
        '<a href="https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/'
        'testf-grizli-v7.4-f444w-clear_drz_wht.fits.gz">d</a>'
        '<a href="https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/'
        'testf-grizli-v7.4_phot_apcorr.fits">e</a>'
    )
    parsed = parse_dja_v7_index(html)
    assert "testf" in parsed
    assert set(parsed["testf"].bands) == {"f115w", "f444w"}
    assert parsed["testf"].phot_url is not None

    fits_dir = tmp_path / "fits"
    fits_dir.mkdir()
    pairs = {
        b: _write_synth_fits_pair(fits_dir, b, ra0=60.0, dec0=10.0)
        for b in ("f115w", "f444w")
    }
    ra = np.array([60.0 + (i - 3) * 0.25 / 3600.0 for i in range(6)], dtype=np.float64)
    dec = np.full(6, 10.0, dtype=np.float64)
    # A blind lockout at (60.0, 10.0) must produce 0 train or val shards.
    locked = harvest_local_mosaics_to_shards(
        "locked",
        pairs,
        (ra, dec),
        cfg=HarvestConfig(out_dir=tmp_path / "locked_out"),
        manifest=SplitManifest([(60.0, 10.0, 60.0)], lockout_buffer_arcsec=60.0),
    )
    assert locked == {"train": [], "val": []}

    shards = harvest_local_mosaics_to_shards(
        "openf",
        pairs,
        (ra, dec),
        cfg=HarvestConfig(out_dir=tmp_path / "shards", samples_per_shard=4),
    )
    assert len(shards["train"]) >= 1
    manifest_p = write_shard_manifest(tmp_path / "shards", shards)
    b_iter = iter_packed_shard_batches(
        manifest_p, fifo_dir=tmp_path / "fifo", batch_size=2, split="train"
    )
    tr = train_steps(
        preset="tiny",
        work_dir=tmp_path / "real_tr",
        max_steps=2,
        unassign=False,
        options=TrainOptions(
            batch_size=2, batch_iter=b_iter, device=torch.device("cpu")
        ),
    )
    assert tr["steps_completed"] == 2
    assert math.isfinite(float(tr["last_loss"]))


def test_autopilot_queue_runner_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(autopilot_mod.SESSION_START_ENV, "")

    git = shutil.which("git")
    assert git is not None
    repo = tmp_path / "repo"
    (repo / "colab" / "tierb").mkdir(parents=True)

    def _run_git(*args: str) -> None:
        subprocess.run(  # noqa: S603 test fixture git command
            [git, *args], cwd=repo, check=True, capture_output=True
        )

    _run_git("init")
    _run_git("config", "user.email", "test@example.com")
    _run_git("config", "user.name", "Test")
    (repo / "colab" / "tierb" / "queue.json").write_text(
        '{"jobs": [{"id": "echo_ok", "requires_gpu": false, '
        '"cmd": ["-c", "print(42)"]}]}',
        encoding="utf-8",
    )
    _run_git("add", ".")
    _run_git("commit", "-m", "init")
    cfg = AutopilotConfig(
        repo_dir=repo,
        hf_repo="",
        work_dir=tmp_path / "ap_work",
        retry_wait_sec=1,
        poll_sec=1,
    )
    assert run_autopilot(cfg, token="") == 0
    assert (tmp_path / "ap_work" / "status.json").exists()


def test_stage_e2_cpu() -> None:
    specs = [
        _spec_record(
            f"s{i}",
            ra_deg=60.0 + i * 1e-4,
            flux=np.random.default_rng(i).normal(0.0, 1.0, 32).astype(np.float32),
            ivar_scale=4.0,
        )
        for i in range(6)
    ]
    omni, pre_l = stage_e2.pretrain_omnispectra(
        specs, preset="tiny", steps=2, batch_size=4, device=torch.device("cpu")
    )
    assert math.isfinite(pre_l)
    assert stage_e2.encode_nirspec_gallery(omni, specs).shape == (6, 64)
    bb = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"])
    _, st_al = stage_e2.align_frozen_readout(bb, omni, pairs=[], records=specs, steps=1)
    assert st_al["pairs"] == 0.0


def test_stage_e34_cpu(tmp_path: Path) -> None:
    manifest_p = _synth_shard_manifest(tmp_path, 8)
    _, e3_st = stage_e34.train_engine3_het(
        manifest_p,
        preset="tiny",
        steps=2,
        work_dir=tmp_path / "e3",
        device=torch.device("cpu"),
    )
    assert math.isfinite(e3_st["last_loss"])
    arch = stage_e34.extract_archive_features(
        manifest_p,
        JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"]),
        None,
        opts=stage_e34.ExtractOptions(
            work_dir=tmp_path / "ex", split="train", max_objects=10, compute_e3c=True
        ),
    )
    assert len(arch.sample_ids) >= 6
    rep = stage_e34.run_engine4_and_blind(
        arch,
        arch,
        nirspec_gallery_path=None,
        work_dir=tmp_path / "e4",
        sae_steps=2,
        allow_overlap=True,
    )
    assert rep["n_blind"] == len(arch.sample_ids)


def test_dense_patch_health_reads_cls_after_band_tokens() -> None:
    health = vars(cloud_mod)["_dense_patch_health"]
    cfg = BackboneConfig()
    n_spatial = 3 * NUM_SPATIAL_STREAM
    cls_idx = n_spatial + NUM_BAND_TOKENS
    gen = torch.Generator().manual_seed(0)
    tok = torch.randn((4, cls_idx + 8, 32), generator=gen)
    pad_valid = torch.ones(tok.shape[:2], dtype=torch.bool)
    collapsed = tok.clone()
    collapsed[:, :n_spatial] = tok[:, :n_spatial, :1] * tok[0, 0]
    assert health(tok, pad_valid, cfg=cfg)["r_eff"] > 25.0
    assert health(collapsed, pad_valid, cfg=cfg)["r_eff"] < 1.01

    axis = torch.nn.functional.normalize(tok[0, 0], dim=0)
    aligned = axis + 0.01 * tok
    aligned[:, 0] = -50.0 * axis
    aligned[:, cls_idx] = axis
    base = health(aligned, pad_valid, cfg=cfg)
    # The outlier is 1 of 192 patches, so it can move the mean cosine by 2 / 192.
    assert base["p2c"] > 0.98
    aligned[:, n_spatial:cls_idx] = -axis
    assert health(aligned, pad_valid, cfg=cfg) == base
    aligned[:, cls_idx] = -axis
    assert health(aligned, pad_valid, cfg=cfg)["p2c"] == pytest.approx(-base["p2c"])


def test_syncer_honors_inherited_session_start_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(autopilot_mod.SESSION_START_ENV, f"{time.time() - 40000.0:.3f}")
    syncer = AtomicCheckpointSyncer(tmp_path, max_wall_s=39600.0)
    assert syncer.wall_expired()
    # A zero-step wall stop from an inherited expired session must return exit 75.
    manifest = write_shard_manifest(tmp_path, {"train": ["a.tar"], "val": []})
    rc = cloud_mod.main([
        "train",
        "--preset",
        "tiny",
        "--work-dir",
        str(tmp_path / "run"),
        "--shard-manifest",
        str(manifest),
        "--max-steps",
        "3",
        "--batch-size",
        "2",
    ])
    assert rc == autopilot_mod.WALL_STOP_EXIT_CODE
    monkeypatch.setenv(autopilot_mod.SESSION_START_ENV, "not-a-number")
    fresh = AtomicCheckpointSyncer(tmp_path, max_wall_s=39600.0)
    assert not fresh.wall_expired()


def test_migrate_24_to_36_slot_backbone() -> None:
    torch.manual_seed(0)
    src = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"])
    migrated = migrate_backbone_band_slots(
        src.state_dict(),
        BACKBONE_PRESETS["tiny_36"],
    )
    dst = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny_36"])
    dst.load_state_dict(migrated)
    packed = _packed_inputs(
        [0, 0, 0, 1, 1, 1], [0, 1, 2, 0, 1, 2], [0, 10, 25, 5, 30, 35]
    )
    cls_emb, _ = dst(packed)
    assert cls_emb.shape == (2, 64)
    assert torch.isfinite(cls_emb).all()


def test_band_drop_consistency_training(tmp_path: Path) -> None:
    torch.manual_seed(0)
    packed = _packed_inputs(
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 2, 0, 0, 1, 1, 2],
        [0, 1, 2, 3, 4, 0, 1, 2, 3, 4],
    )
    tr = train_steps(
        preset="tiny",
        work_dir=tmp_path / "bd",
        max_steps=1,
        unassign=False,
        options=TrainOptions(
            batch_iter=iter([packed]),
            device=torch.device("cpu"),
            band_drop_prob=0.5,
            band_drop_weight=0.25,
        ),
    )
    assert math.isfinite(float(tr["last_loss"]))


def _write_tar_shards(
    samples: list[tuple[str, bytes]],
    *,
    out_dir: Path,
    prefix: str,
    samples_per_shard: int,
) -> list[str]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_one = vars(harvest_mod)["_write_one_tar_shard"]
    return [
        str(
            write_one(
                samples[start : start + samples_per_shard],
                out_dir / f"{prefix}_{i:04d}.tar",
            )
        )
        for i, start in enumerate(range(0, len(samples), samples_per_shard))
    ]


def _packed_sample(
    tag: int,
    *,
    size: int,
    name: str | None = None,
    ra: float = 60.0,
    dec: float = 10.0,
) -> bytes:
    rng = np.random.default_rng(tag)
    bands = []
    for slot, band in enumerate(("f115w", "f444w")):
        blob = pack_sanitized_pair(
            rng.normal(0.0, 1.0, (size, size)), np.full((size, size), 4.0)
        )
        meta = band_optical_meta(band, pix_arcsec=0.03, sigma_med=0.5, is_wide=False)
        bands.append({
            "packed": np.frombuffer(blob, dtype=np.uint8),
            "stream_id": slot,
            "band_slot": slot,
            "m_opt": np.concatenate([[float(tag)], meta[1:]]),
        })
    raw = vars(harvest_mod)["_serialize_sample_npz"](
        name or f"s{tag}", ra=ra, dec=dec, bands=bands
    )
    return cast("bytes", raw)


def test_shard_batches_interleave_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A buffer smaller than one shard means that only open lanes can mix the shards.
    monkeypatch.setattr(harvest_mod, "SHUFFLE_BUFFER_SAMPLES", 1)
    urls = _write_tar_shards(
        [(f"s{i:02d}", _packed_sample(i, size=8)) for i in range(64)],
        out_dir=tmp_path / "train",
        prefix="mix",
        samples_per_shard=32,
    )
    assert len(urls) == 2
    manifest_p = write_shard_manifest(tmp_path, {"train": urls, "val": []})

    def _epoch_tags(*, shuffle: bool) -> list[list[int]]:
        batches = iter_packed_shard_batches(
            manifest_p, fifo_dir=tmp_path / "fifo", batch_size=8, shuffle=shuffle
        )
        return [b.m_opt[::2, 0].int().tolist() for b in itertools.islice(batches, 8)]

    mixed = _epoch_tags(shuffle=True)
    assert {tag // 32 for tag in mixed[0]} == {0, 1}
    assert sorted(itertools.chain(*mixed)) == list(range(64))
    assert list(itertools.chain(*_epoch_tags(shuffle=False))) == list(range(64))


def test_frozen_backbone_prefers_ema_and_rejects_missing_trunk(tmp_path: Path) -> None:
    load = vars(stage_e2)["_load_frozen_backbone"]
    student = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"])
    ema = FP32MasterEMA(student)
    with torch.no_grad():
        for param in student.parameters():
            param.add_(1.0)
    ckpt = tmp_path / "ckpt.pt"
    torch.save({"student": student.state_dict(), "ema_shadow": ema.state_dict()}, ckpt)
    model = load("tiny", ckpt, torch.device("cpu"))
    assert all(torch.equal(p, ema.shadow[n]) for n, p in model.named_parameters())
    assert not any(p.requires_grad for p in model.parameters())

    heads = ("decoder.", "jepa_predictor.")
    trunk = {k: v for k, v in ema.shadow.items() if not k.startswith(heads)}
    torch.save({"ema_shadow": {"shadow": trunk}}, ckpt)
    load("tiny", ckpt, torch.device("cpu"))
    dropped = next(k for k in trunk if k.startswith("blocks."))
    del trunk[dropped]
    torch.save({"ema_shadow": {"shadow": trunk}}, ckpt)
    with pytest.raises(
        RuntimeError, match=rf"does not match tiny: missing \['{re.escape(dropped)}'\]"
    ):
        load("tiny", ckpt, torch.device("cpu"))


def test_align_readout_holds_out_whole_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    # Each of the 12 sources has two spectra 0.04 arcsec apart.
    records = [
        _spec_record(
            f"s{i}",
            ra_deg=60.0 + (i // 2) * 1e-2,
            dec_deg=10.0 + (i % 2) * 1e-5,
            flux=rng.normal(0.0, 1.0, 32).astype(np.float32),
        )
        for i in range(24)
    ]
    pick_fn, recall_fn = (
        vars(stage_e2)[name] for name in ("_pick_unique_sources", "_source_recall")
    )
    trained: list[int] = []
    held_out: list[int] = []

    def _spy_pick(data: Any, gen: np.random.Generator) -> Any:  # noqa: ANN401 Private type.
        pick = pick_fn(data, gen)
        trained.extend(data.source[pick].tolist())
        return pick

    def _spy_recall(*args: Any) -> Any:  # noqa: ANN401 Forwards unchanged arguments.
        held_out.extend(args[2].tolist())
        return recall_fn(*args)

    monkeypatch.setattr(stage_e2, "_pick_unique_sources", _spy_pick)
    monkeypatch.setattr(stage_e2, "_source_recall", _spy_recall)
    _, stats = stage_e2.align_frozen_readout(
        JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"]),
        OmniSpectraEncoder(SPECTRAL_PRESETS["tiny"]),
        pairs=[(_packed_sample(i, size=64), i) for i in range(24)],
        records=records,
        steps=2,
    )
    recalls = [stats[f"val_recall_at_{k}"] for k in (1, 5, 10)]
    assert all(0.0 <= r <= 1.0 for r in recalls)
    assert recalls == sorted(recalls)
    assert (stats["train_sources"], stats["val_sources"]) == (10.0, 2.0)
    assert len(held_out) == 4
    assert len(trained) == 2 * len(set(trained)) == 20
    assert set(trained).isdisjoint(held_out)


def test_spike_anisotropy_separates_trails_from_point_sources() -> None:
    spike_fn = vars(stage_e34)["_spike_anisotropy"]
    gy, gx = np.mgrid[:64, :64] - 31.5
    wht = np.ones((2, 64, 64))
    for seed in range(5):
        sky = np.random.default_rng(seed).normal(0.0, 1.0, (2, 64, 64))
        # A sigma of 0.85 pixels gives a FWHM of 2.0 pixels.
        star = sky + 200.0 * np.exp(-(gx**2 + gy**2) / (2.0 * 0.85**2))
        assert spike_fn(star, wht, 2.0) < 0.15
        for angle, offset in ((0.0, 0.0), (0.6, 0.0), (2.1, 9.0)):
            dist = gy * math.cos(angle) - gx * math.sin(angle) - offset
            trail = 15.0 * np.exp(-(dist**2) / (2.0 * 1.2**2))
            assert spike_fn(star + trail, wht, 2.0) >= 0.50


def test_chunked_steering_matches_and_downweights_softly() -> None:
    torch.manual_seed(4)
    cpu = torch.device("cpu")
    steer_fn = vars(stage_e34)["_steer_and_score_batched"]
    sae = BatchTopKSAE(in_dim=16, dict_size=64, top_k=8, aux_k=16).eval()
    arch = _blind_archive(23, seed=5)
    # The first 3 rows lie along one decoder atom, which is marked as an artefact.
    arch.z_cls[:3] = 10.0 * sae.dec.weight[:, 7].detach().numpy()
    art = torch.tensor([7])
    chunked = steer_fn(sae, arch.z_cls, art, dev=cpu, batch_size=5)
    whole = sae.steer_and_score(torch.from_numpy(arch.z_cls), art)
    for name, value in vars(whole).items():
        torch.testing.assert_close(getattr(chunked, name), value, rtol=1e-5, atol=1e-5)
    assert chunked.quarantine[:3].all()

    def _combined(steered: object) -> Any:  # noqa: ANN401 The score type is private.
        steer = vars(stage_e34)["_SteeredArchives"](
            sae=sae,
            sae_loss=0.0,
            art_latents=art,
            ref=steered,
            blind=steered,
            z_ref=arch.z_cls,
            z_blind=arch.z_cls,
        )
        components = np.random.default_rng(6).uniform(0.0, 5.0, (7, 23))
        return vars(stage_e34)["_assemble_scores"](arch, steer, components).combined

    clean = _combined(steer_fn(sae, arch.z_cls, art[:0], dev=cpu))
    flagged = _combined(chunked)
    assert np.all(flagged > 0.0)
    assert np.all(flagged[:3] < clean[:3])
    assert np.allclose(
        flagged, clean * (1.0 - stage_e34.ART_RHO_PENALTY * chunked.rho_art.numpy())
    )


def test_tension_mlp_scores_blind_rows_out_of_sample() -> None:
    rng = np.random.default_rng(8)
    mix = rng.normal(0.0, 1.0, (4, 3))
    m_ref, m_blind = rng.normal(0.0, 1.0, (200, 4)), rng.normal(0.0, 1.0, (12, 4))
    sed_ref = m_ref @ mix + rng.normal(0.0, 0.1, (200, 3))
    sed_blind = m_blind @ mix
    sed_ref[:5, 1] = np.nan
    sed_blind[0] += 30.0
    sed_blind[1, 2] = np.nan
    sed_blind[2] = np.nan
    model = NonCircularTensionMLP(n_splits=3, seed=1)
    with pytest.raises(RuntimeError, match="must be fitted"):
        model.score(m_blind, sed_blind)
    model.fit(m_ref, sed_ref, groups=np.arange(200) % 6)
    scores = model.score(m_blind, sed_blind)
    assert scores.shape == (12,)
    assert np.isnan(scores[2])
    measured = np.arange(12) != 2
    assert np.isfinite(scores[measured]).all()
    assert int(np.nanargmax(scores)) == 0
    # Unmeasured NaN rows must not shift a measured row's EVT surprise.
    assert np.allclose(
        evt_surprise(scores)[measured], evt_surprise(scores[measured]), atol=1e-12
    )
    # Scores use reference scales only, so the other blind rows cannot change them.
    assert np.allclose(model.score(m_blind[:1], sed_blind[:1]), scores[:1])


def test_unmatched_targets_are_reported_missing(tmp_path: Path) -> None:
    arch = _blind_archive(10, seed=0)
    ranks = np.arange(1, 11, dtype=np.intp)
    quarantine = np.arange(10) == 1
    match_fn = vars(stage_e34)["_match_known_targets"]
    name, ra, dec = stage_e34.KNOWN_BLIND_TARGETS[0]
    known = match_fn(np.array([ra]), np.array([dec]), ranks[:1])
    assert set(known) == {t[0] for t in stage_e34.KNOWN_BLIND_TARGETS}
    assert known.pop(name)["status"] == "ranked"
    assert {row["status"] for row in known.values()} == {"missing"}
    empty = match_fn(np.empty(0), np.empty(0), ranks[:0])
    assert {row["status"] for row in empty.values()} == {"missing"}

    gold_p = tmp_path / "gold.json"
    gold_p.write_text(
        json.dumps([
            {"name": "hit", "ra_deg": 150.0, "dec_deg": 2.0, "category": "lrd"},
            {"name": "art", "ra_deg": 150.01, "dec_deg": 2.0, "category": "lrd"},
            {"name": "gone", "ra_deg": 10.0, "dec_deg": -5.0, "category": "lrd"},
        ]),
        encoding="utf-8",
    )
    gold = vars(stage_e34)["_score_gold_catalog"](
        gold_p, arch, ranks=ranks, quarantine=quarantine
    )
    status = {key: row["status"] for key, row in gold["targets"].items()}
    assert status == {"hit": "ranked", "art": "flagged", "gone": "missing"}
    assert gold["targets"]["gone"]["rank"] is None
    assert gold["overall"]["n_targets"] == 3
    assert gold["overall"]["n_matched"] == 2


def test_rebin_spectrum_keeps_ivar_and_red_lines() -> None:
    rng = np.random.default_rng(11)
    n = 3800
    lam = np.linspace(2.87, 5.27, n, dtype=np.float32)
    ivar = rng.uniform(0.5, 2.0, n).astype(np.float32)
    flux = np.zeros(n, dtype=np.float32)
    flux[3600:3608] = 50.0
    ivar[100:120] = 0.0
    flux[100:120] = np.nan
    buf = io.BytesIO()
    np.savez(
        buf,
        lam_um=lam,
        flux=flux,
        ivar=ivar,
        res_r=np.full(n, 2700.0),
        ra_deg=150.0,
        dec_deg=2.0,
        sn50=5.0,
        z_spec=2.0,
        grade=3,
        spec_id="g395h",
    )
    rec = vars(stage_e2)["_parse_spec_npz"](buf.getvalue())
    assert len(rec.lam_um) == len(rec.flux) == len(rec.ivar) == len(rec.res_r) == 475
    assert float(rec.ivar.sum()) == pytest.approx(float(ivar.sum()), rel=1e-5)
    assert float(rec.lam_um[-1]) == pytest.approx(float(lam[-8:].mean()))
    # Pixels 3600 to 3607 form bin 450 at a factor of 8.
    assert int(np.argmax(rec.flux)) == 450
    assert float(rec.flux[450]) == pytest.approx(50.0)
    assert np.isfinite(rec.flux).all()
    assert rec.ivar[13] == 0.0

    short = tuple(a[:473] for a in (lam, flux, ivar, ivar))
    same = vars(stage_e2)["_rebin_spectrum"](*short)
    assert all(a is b for a, b in zip(same, short, strict=True))


def test_gold_recuts_share_their_parent_field(tmp_path: Path) -> None:
    names = ["cosmos_east_00001", "cosmos_east_gold_00000", "gold_coast_00002"]
    urls = _write_tar_shards(
        [(n, _packed_sample(i, size=64, name=n)) for i, n in enumerate(names)],
        out_dir=tmp_path,
        prefix="gold",
        samples_per_shard=8,
    )
    arch = stage_e34.extract_archive_features(
        write_shard_manifest(tmp_path, {"train": urls, "val": []}),
        JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"]),
        None,
        opts=stage_e34.ExtractOptions(work_dir=tmp_path / "ex"),
    )
    assert dict(zip(arch.sample_ids, arch.field_names, strict=True)) == {
        "cosmos_east_00001": "cosmos_east",
        "cosmos_east_gold_00000": "cosmos_east",
        "gold_coast_00002": "gold_coast",
    }


def _core_sample(
    sigma: float, source_x: float | None = None
) -> dict[str, torch.Tensor]:
    """Return two 64x64 core bands of sky in nJy, with an optional 200-sigma star."""
    flux = np.random.default_rng(12).normal(0.0, sigma, (2, 64, 64))
    if source_x is not None:
        gy, gx = np.mgrid[:64, :64] - 31.5
        flux += 200.0 * sigma * np.exp(-((gx - source_x) ** 2 + gy**2) / 2.0)
    meta = [
        band_optical_meta(b, pix_arcsec=0.03, sigma_med=sigma, is_wide=False)
        for b in ("f115w", "f444w")
    ]
    return {
        "flux": torch.from_numpy(flux.astype(np.float32)),
        "wht": torch.full((2, 64, 64), sigma**-2),
        "m_opt": torch.from_numpy(np.stack(meta)),
        "stream_id": torch.tensor([0, 1]),
    }


def test_depth_covariate_follows_the_weight_scale() -> None:
    cov = vars(stage_e34)["_sample_u_obs_and_phot"]
    for sigma in (0.02, 0.1, 0.4):
        sample = _core_sample(sigma)
        assert cov(sample)[0][0] == pytest.approx(math.log(sigma), abs=1e-5)
    blank = _core_sample(0.005)
    blank["wht"][0] = 0.0
    assert cov(blank)[0][0] == pytest.approx(math.log(0.005), abs=1e-5)
    blank["wht"][1] = 0.0
    assert cov(blank)[0][0] == 0.0


def test_shards_load_in_njy_and_reject_mjy_models() -> None:
    scale = 23504.4305391 * 0.03**2
    sample = harvest_mod.unpack_sample_dict(_packed_sample(0, size=64), d4_k=0)
    raw = np.random.default_rng(0).normal(0.0, 1.0, (64, 64))
    assert np.allclose(sample["flux"][0].numpy(), scale * raw, rtol=1e-4)
    assert np.allclose(sample["wht"].numpy(), 4.0 / scale**2)
    depth = math.log(0.5 * scale / 10.0)
    assert sample["m_opt"][:, 4].tolist() == pytest.approx([depth, depth], abs=1e-6)
    old = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"]).state_dict()
    del old["flux_unit_njy"]
    with pytest.raises(ValueError, match="lacks 1 keys"):
        migrate_backbone_band_slots(old, BACKBONE_PRESETS["tiny"])
    validate = vars(cloud_mod)["_validate_ckpt_identity"]
    with pytest.raises(ValueError, match="Legacy MJy/sr"):
        validate({"student": old, "preset": "tiny", "seed": 42}, preset="tiny", seed=42)


def test_unusable_bunit_is_stored_in_mjy_sr(tmp_path: Path) -> None:
    sci, wht = _write_synth_fits_pair(tmp_path, "f115w", ra0=60.0, dec0=10.0)
    load = harvest_mod.load_fits_pair
    fits.setval(sci, "BUNIT", value="10*nJy")
    want = load(sci, wht).flux
    # Non-empty unrecognised BUNIT fails closed instead of assuming 10 nJy/px.
    fits.setval(sci, "BUNIT", value="electron/s")
    with pytest.raises(ValueError, match="unrecognised BUNIT"):
        load(sci, wht)
    # Missing BUNIT keeps the DJA 10 nJy/px fallback with a warning.
    with fits.open(sci, mode="update") as hdul:
        h_any: Any = hdul
        h_any[0].header.pop("BUNIT", None)
    with pytest.warns(UserWarning, match="unusable BUNIT"):
        assert np.allclose(load(sci, wht).flux, want, rtol=1e-4)


def test_point_source_score_ignores_distant_neighbours() -> None:
    score = vars(stage_e34)["_quick_e3c_max_scores"]
    sky, centre, offset, neighbour = (
        score(_core_sample(0.005, x)) for x in (None, 0.0, 10.0, 24.0)
    )
    # The columns are s_pt, s_arc, z_chi2 and s_chrom.
    compact = [0, 2]
    assert np.allclose(neighbour[compact], sky[compact], rtol=1e-3)
    assert np.all(centre[compact] > 5.0 * sky[compact])
    assert np.all(offset[compact] > 5.0 * sky[compact])
    # A distant round neighbour must not trigger s_arc, while a distant arc does.
    assert neighbour[1] < 2.0 * max(float(sky[1]), 1.0)
    arc_samp = _core_sample(0.005, 0.0)
    y, x = np.mgrid[:64, :64]
    arc = np.sum(
        [
            np.exp(-0.5 * ((y - (31.5 + dy)) ** 2 + (x - 55.5) ** 2) / 1.0**2)
            for dy in np.linspace(-6.0, 6.0, 13)
        ],
        axis=0,
    )
    arc_samp["flux"][0] += torch.from_numpy(arc.astype(np.float32))
    arc_sc = score(arc_samp)
    assert np.allclose(arc_sc[compact], centre[compact], rtol=1e-3)
    assert arc_sc[1] > 50.0 * sky[1]


def test_tension_colours_ignore_brightness() -> None:
    colours = vars(stage_e34)["_lw_colours"]
    flux = np.array([[8.0, 16.0, 32.0, 64.0]])
    phot = np.arcsinh(np.vstack([flux, 50.0 * flux]) / stage_e34.PHOT_ASINH_SCALE)
    c0, c1 = colours(phot)
    assert np.allclose(c0, c1, atol=1e-3)
    phot[0, 3] = 0.0
    assert np.isnan(colours(phot)[0]).all()


def test_band_photometry_matches_beams() -> None:
    sample = _core_sample(0.005)
    rad2 = np.sum((np.mgrid[:64, :64] - 31.5) ** 2, axis=0)
    fwhm = [
        effective_mosaic_fwhm_arcsec(BAND_REGISTRY[b], px) / 0.03
        for b, px in (("f115w", 0.02), ("f444w", 0.04))
    ]
    stars = [np.exp(-4.0 * math.log(2.0) * rad2 / w**2) / w**2 for w in fwhm]
    sample["flux"] = torch.from_numpy(np.stack(stars).astype(np.float32))
    phot = vars(stage_e34)["_band_photometry"](sample)
    blue, red = phot[np.isfinite(phot[:, 0]), 0]
    assert blue == pytest.approx(red, rel=0.02)


def _drizzle_phot_row(
    case: tuple[str, float, float, float, float | None],
    rng: np.random.Generator,
) -> np.ndarray[Any, Any]:
    band, src_px, dst_px, sig_px, store_px = case
    side = max(144, math.ceil(64 * dst_px / src_px) + 16)
    mos = rng.normal(0.0, 1.0, (side, side))
    mos = gaussian_filter(mos, sig_px) if sig_px > 0.0 else mos
    cf, cw, _ = resample_affine_area(
        (mos / mos.std()).astype(np.float32),
        np.ones((side, side), dtype=np.float32),
        ResampleSpec(src_pix_arcsec=src_px, dst_pix_arcsec=dst_px, dst_size=64),
    )
    sample: dict[str, torch.Tensor] = {
        "flux": torch.from_numpy(cf[None]),
        "wht": torch.from_numpy(cw[None]),
        "m_opt": torch.from_numpy(
            band_optical_meta(
                band, pix_arcsec=dst_px, sigma_med=1.0, is_wide=dst_px >= 0.08
            )[None]
        ),
        "stream_id": torch.tensor([2 if dst_px >= 0.08 else 0]),
    }
    if store_px is not None:
        sample["src_pix_arcsec"] = torch.tensor([store_px], dtype=torch.float32)
    phot = vars(stage_e34)["_band_photometry"](sample)
    return np.asarray(phot[np.isfinite(phot[:, 0])][0], dtype=np.float32)


@pytest.mark.parametrize(
    "case",
    [
        ("f770w", 0.04, 0.09, 0.78, None),
        ("f770w", 0.08, 0.09, 0.6, 0.08),
        ("f150w", 0.04, 0.03, 0.35, 0.04),
    ],
)
def test_band_photometry_drizzle_error_tracks_scatter(
    case: tuple[str, float, float, float, float | None],
) -> None:
    # Correlated drizzle + shared-pixel resampling errors track empirical scatter.
    rng = np.random.default_rng(5)
    arr = np.asarray(
        [_drizzle_phot_row(case, rng) for _ in range(60)], dtype=np.float64
    )
    assert 0.65 < float(np.std(arr[:, 0])) / float(np.median(arr[:, 1])) < 1.45


def test_brown_dwarf_template_keeps_the_j_band_peak() -> None:
    template = vars(spectral_mod)["_brown_dwarf_template"]
    lam = np.array([1.154, 4.421])
    cold, hot = (float(np.divide(*template(lam, 1000.0, h))) for h in (1.0, 1.6))
    assert cold < 0.02
    assert 0.2 < hot < 1.0
    # F162M sits on the H-band peak while F182M sits in the CH4/H2O trough.
    h_vals = template(np.array([1.626, 1.845]), 750.0, 1.6)
    assert float(h_vals[0]) > 2.2 * float(h_vals[1])
    # Non-equilibrium CO absorption selectively depresses F460M relative to F444W.
    co_eq = template(np.array([4.421, 4.630]), 750.0, 1.0, co_depth=0.0)
    co_mix = template(np.array([4.421, 4.630]), 750.0, 1.0, co_depth=0.65)
    assert float(co_mix[1] / co_mix[0]) < 0.55 * float(co_eq[1] / co_eq[0])


def test_oiii_halpha_comb_lights_both_lines() -> None:
    lam, dlam = _band_lam_dlam(("f277w", "f356w", "f410m", "f444w"))
    comb = vars(spectral_mod)["_oiii_halpha_comb"]
    assert [False, True, True, True] in (comb(lam, dlam) > 0.0).tolist()
    broad = [0, 1, 3]
    assert comb(lam[broad], dlam[broad]).shape == (0, 3)


def test_miri_colour_needs_both_detections() -> None:
    phot = np.full((3, 26, 2), np.nan, dtype=np.float32)
    phot[:, -2:, 0] = [[1.0, math.e], [1.0, 0.1], [1.0, np.nan]]
    phot[:, -2:, 1] = 0.1
    arch = replace(_blind_archive(3, seed=0), band_phot=phot)
    colour = vars(stage_e34)["_miri_pair_colour"](arch, -2, -1)
    assert colour[0] == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(colour[1:]).all()


def test_chromatic_excess_ignores_depth_slope_powerlaw_and_masked() -> None:
    gain = np.array([10.0, 20.0, 10.0, 20.0, 10.0])[:, None, None]
    log_lam = np.log(np.array([1.154, 1.501, 1.990, 2.786, 4.421]))
    s_pt = gain * (1.0 + 0.4 * log_lam[:, None, None])
    assert float(residuals_mod.chromatic_excess(s_pt, gain, log_lam)[0, 0]) == (
        pytest.approx(0.0, abs=1e-6)
    )
    # A bright Rayleigh-Jeans star (f_nu ~ lambda^-2) stays near zero excess.
    rj = gain * 100.0 * np.exp(-2.0 * log_lam[:, None, None])
    assert abs(float(residuals_mod.chromatic_excess(rj, gain, log_lam)[0, 0])) < 1e-5
    # A masked zero-gain band with high s_pt must not register as chromatic excess.
    masked_g = gain.copy()
    masked_g[0] = 0.0
    masked_s = rj.copy()
    masked_s[0] = 1000.0
    assert (
        abs(float(residuals_mod.chromatic_excess(masked_s, masked_g, log_lam)[0, 0]))
        < 1e-5
    )
    s_pt[2] += 15.0
    assert float(residuals_mod.chromatic_excess(s_pt, gain, log_lam)[0, 0]) > 5.0


def test_quick_e3c_flat_star_is_achromatic() -> None:
    bands = ("f115w", "f150w", "f200w", "f277w", "f356w", "f444w")
    meta = np.stack([
        band_optical_meta(b, pix_arcsec=0.03, sigma_med=0.05, is_wide=False)
        for b in bands
    ])
    fwhm = np.exp(meta[:, 2].astype(np.float64))
    rad2 = np.sum((np.mgrid[:64, :64] - 31.5) ** 2, axis=0)
    rng = np.random.default_rng(7)
    stars = [
        rng.normal(0.0, 0.05, (64, 64))
        + 150.0 * np.exp(-4.0 * math.log(2.0) * rad2 / w**2) / (math.pi * w**2)
        for w in fwhm
    ]
    sample = {
        "flux": torch.from_numpy(np.stack(stars).astype(np.float32)),
        "wht": torch.full((len(bands), 64, 64), 0.05**-2),
        "m_opt": torch.from_numpy(meta),
        "stream_id": torch.tensor([0, 0, 0, 1, 1, 1]),
    }
    score = vars(stage_e34)["_quick_e3c_max_scores"]
    assert float(score(sample)[3]) < 3.0
    sample["flux"][4] += torch.from_numpy(
        (
            200.0
            * np.exp(-4.0 * math.log(2.0) * rad2 / fwhm[4] ** 2)
            / (math.pi * fwhm[4] ** 2)
        ).astype(np.float32)
    )
    assert float(score(sample)[3]) > 5.0


def test_sed_surprise_groups_observed_band_patterns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_widths: list[int] = []

    def spy_bf(
        flux: np.ndarray[Any, Any],
        err: np.ndarray[Any, Any],
        *,
        lam_um: np.ndarray[Any, Any],
        dlam_um: np.ndarray[Any, Any],
    ) -> dict[str, np.ndarray[Any, Any]]:
        seen_widths.append(len(lam_um))
        return analytical_sed_bayes_factors(flux, err, lam_um=lam_um, dlam_um=dlam_um)

    monkeypatch.setattr(stage_e34, "analytical_sed_bayes_factors", spy_bf)
    phot = np.full((4, len(stage_e34.PHOT_BANDS), 2), np.nan, dtype=np.float32)
    names = [s.name for s in stage_e34.SED_BANDS]
    for b, f_val in (("f115w", 1.0), ("f150w", 1.5), ("f277w", 8.0), ("f444w", 12.0)):
        idx = names.index(b)
        phot[:2, idx, 0] = f_val
        phot[:2, idx, 1] = 0.2
    phot[2, names.index("f410m")] = (15.0, 0.2)
    for b in ("f115w", "f150w", "f277w", "f444w"):
        phot[2, names.index(b)] = (2.0, 0.2)
    # Row 3 has only 2 bands (unmeasured for SED BF) and must score 0, not top-ranked.
    phot[3, names.index("f115w")] = (2.0, 0.2)
    phot[3, names.index("f444w")] = (2.0, 0.2)
    out = vars(stage_e34)["_sed_bayes_table"](phot, 4)[0]
    assert sorted(seen_widths) == [4, 5]
    assert np.all(np.isfinite(out))
    assert float(out[3]) == 0.0
    # Long-band-only photometry has no He II template and returns NaN for pop3_heii.
    lw_lam, lw_dlam = _band_lam_dlam(("f356w", "f410m", "f444w"))
    bf_lw = analytical_sed_bayes_factors(
        np.array([[1.0, 1.0, 1.0]]),
        np.array([[0.1, 0.1, 0.1]]),
        lam_um=lw_lam,
        dlam_um=lw_dlam,
    )
    assert np.isnan(bf_lw["pop3_heii"]).all()


def _git_clone_and_commit(bare: Path, dst: Path, text: str, *, msg: str) -> str:
    git = vars(autopilot_mod)["_git_output"]
    git(dst.parent, ["clone", str(bare), str(dst)])
    git(dst, ["config", "user.email", "t@example.com"])
    git(dst, ["config", "user.name", "Test"])
    (dst / "a.txt").write_text(text, encoding="utf-8")
    git(dst, ["add", "a.txt"])
    git(dst, ["commit", "-m", msg])
    return cast("str", git(dst, ["rev-parse", "--short", "HEAD"]))


def test_autopilot_git_ref_handles_annotated_tag_and_fetch_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git = vars(autopilot_mod)["_git_output"]
    bare, work, peer = tmp_path / "remote.git", tmp_path / "work", tmp_path / "peer"
    git(tmp_path, ["init", "--bare", str(bare)])
    sha = _git_clone_and_commit(bare, work, "v1\n", msg="init")
    git(work, ["tag", "-a", "v1", "-m", "tag"])
    git(work, ["push", "origin", "HEAD", "v1"])
    wait = vars(autopilot_mod)["_wait_for_git_fix"]

    def _run_one_poll(ref: str) -> str | None:
        ticks = iter((0.0, 0.0, 2.0))
        monkeypatch.setenv("TIERB_GIT_REF", ref)
        monkeypatch.setattr(time, "monotonic", lambda: next(ticks))
        monkeypatch.setattr(time, "sleep", _returns(None))
        return cast("str | None", wait(work, current_sha=sha, wait_sec=1, poll_sec=1))

    assert _run_one_poll("v1") is None
    assert _run_one_poll("nonexistent-ref") is None
    assert vars(autopilot_mod)["_sync_repo_head"](work) == sha
    sha2 = _git_clone_and_commit(bare, peer, "v2\n", msg="second")
    branch = git(peer, ["rev-parse", "--abbrev-ref", "HEAD"])
    git(peer, ["push", "origin", branch])
    assert _run_one_poll(branch) == sha2
    assert git(work, ["rev-parse", "--short", "HEAD"]) == sha2


def test_training_loader_blocks_blind_cones(tmp_path: Path) -> None:
    urls = _write_tar_shards(
        [("blind_0", _packed_sample(0, size=8, ra=150.12, dec=2.25))],
        out_dir=tmp_path / "b",
        prefix="leak",
        samples_per_shard=4,
    )
    man = write_shard_manifest(tmp_path, {"train": urls, "val": []})
    it = iter_packed_shard_batches(man, fifo_dir=tmp_path / "f", batch_size=1)
    with pytest.raises(RuntimeError, match="blind cone"):
        next(it)
    sel = vars(harvest_mod)["_select_allowed_coords"]
    ra = np.array([150.12, 150.13, 150.14, 60.0])
    dec = np.array([2.25, 2.25, 2.25, 10.0])
    assert sel(ra, dec, cfg=HarvestConfig(out_dir=tmp_path), manifest=None)[
        0
    ].tolist() == [60.0]
    blind_cfg = HarvestConfig(out_dir=tmp_path, max_sources_per_field=2, blind=True)
    got_ra = sel(ra, dec, cfg=blind_cfg, manifest=None)[0]
    assert len(got_ra) == 2
    assert set(got_ra.tolist()).issubset({150.12, 150.13, 150.14})


def test_harvest_blind_cli_writes_blind_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stub = {"cosmos": harvest_mod.DjaFieldAssets("cosmos", {}, None)}
    shard_dir = tmp_path / "My Drive"
    shard_dir.mkdir()
    shard = shard_dir / "cosmos_blind_0000.tar"
    with tarfile.open(shard, "w") as tf:
        for name in ("0.npz", "1.npz"):
            info = tarfile.TarInfo(name=name)
            info.size = 0
            tf.addfile(info, io.BytesIO(b""))

    monkeypatch.setattr(harvest_mod, "fetch_dja_v7_index", lambda: stub)
    with pytest.raises(SystemExit):
        harvest_mod.main(["--blind", "--out-dir", str(tmp_path)])
    monkeypatch.setattr(
        harvest_mod, "harvest_dja_field", _returns({"train": [], "val": []})
    )
    with pytest.raises(SystemExit, match="No blind-cone shards"):
        harvest_mod.main(["--blind", "--fields", "cosmos", "--out-dir", str(tmp_path)])
    monkeypatch.setattr(
        harvest_mod,
        "harvest_dja_field",
        _returns({"train": [shard.as_uri()], "val": []}),
    )
    capsys.readouterr()
    rc = harvest_mod.main([
        "--blind",
        "--fields",
        "cosmos",
        "--max-sources-per-field",
        "0",
        "--out-dir",
        str(tmp_path),
    ])
    assert rc == 0
    assert (tmp_path / "blind_manifest.json").exists()
    summary = json.loads(capsys.readouterr().out)
    assert summary["train_objects"] == 2
    assert summary["val_objects"] == 0


def test_program_mask_shares_survey_prefix() -> None:
    # Two same-survey fields near the query must not starve a third distant survey.
    rng = np.random.default_rng(19)
    n_f = 120
    names = (
        ["primer-uds-north"] * n_f + ["primer-uds-south"] * n_f + ["ceers-full"] * n_f
    )
    u_ref = np.zeros((3 * n_f, NUISANCE_DIM), dtype=np.float64)
    u_ref[2 * n_f :, 0] = 5.0
    z_ref = rng.normal(0.0, 1.0, (3 * n_f, 8)).astype(np.float32)
    ref = replace(
        _blind_archive(3 * n_f, seed=1),
        field_names=names,
        ra_deg=np.linspace(10.0, 20.0, 3 * n_f),
        dec_deg=np.full(3 * n_f, 10.0),
        z_cls=z_ref,
        u_obs=u_ref,
    )
    bl = replace(
        _blind_archive(4, seed=2),
        field_names=["jades-deep"] * 4,
        ra_deg=np.full(4, 150.0),
        dec_deg=np.full(4, 2.0),
        z_cls=rng.normal(0.0, 1.0, (4, 8)).astype(np.float32),
        u_obs=np.zeros((4, NUISANCE_DIM), dtype=np.float64),
    )
    scores, _, n_nan = vars(stage_e34)["_cohort_ood"](
        ref, bl, z_ref=z_ref, z_blind=bl.z_cls
    )
    assert n_nan == 0
    assert np.isfinite(scores).all()


def test_saturated_core_scores_full_artefact() -> None:
    gy, gx = np.mgrid[:64, :64] - 31.5
    gal = (50.0 * np.exp(-(gx**2 + gy**2) / 32.0)).astype(np.float32)
    flux = np.stack([gal, gal])
    wht = np.ones((2, 64, 64), dtype=np.float32)
    assert vars(stage_e34)["_spike_anisotropy"](flux, wht, 2.0) < 0.1
    wht[:, 30:34, 30:34] = 0.0
    assert vars(stage_e34)["_spike_anisotropy"](flux, wht, 2.0) == 1.0


def test_recovery_without_templates_drops_template_boost() -> None:
    arch = _blind_archive(20, seed=3)
    target, ra, dec = stage_e34.KNOWN_BLIND_TARGETS[0]
    arch.ra_deg[0], arch.dec_deg[0] = ra, dec
    steer = SimpleNamespace(
        blind=SimpleNamespace(
            rho_art=torch.zeros(20), quarantine=torch.zeros(20, dtype=torch.bool)
        )
    )
    comps = np.zeros((len(stage_e34.COMPONENT_NAMES), 20), dtype=np.float64)
    comps[0] = np.linspace(0.0, 1.0, 20)
    learned = np.zeros(20, dtype=np.float64)
    comps[stage_e34.COMPONENT_NAMES.index("ax4_tension"), 0] = 25.0
    full = vars(stage_e34)["_assemble_scores"](arch, steer, comps)
    no_tpl = vars(stage_e34)["_recovery_without_templates"](
        arch, steer, comps, learned_tension=learned
    )
    assert int(full.ranks[0]) == 1
    assert int(no_tpl[target]["rank"]) > 1


def _write_mini_blind_run(tmp_path: Path) -> tuple[Path, Path]:
    ids = ["cosmos_000000", "cosmos_000001"]
    rows: list[dict[str, Any]] = [
        {
            "sample_id": sid,
            "field": "cosmos",
            "ra_deg": 150.0 + i / 100.0,
            "dec_deg": 2.0,
            "combined": 5.0 - i,
            "combined_rank": i + 1,
            "axes": [1.0, 2.0, 0.0, 3.0],
            "ax_patch": 0.5,
            "rho_art": 0.1 + 0.8 * i,
            "quarantine": i == 1,
        }
        for i, sid in enumerate(ids)
    ]
    report = {
        "top200_shortlist": [{**rows[0], "lane": "explore"}],
        "flagged_objects": rows[1:],
        "ax3_gallery": "none",
        "n_blind": 2,
        "quarantined": 1,
    }
    (tmp_path / "blind_discovery_report.json").write_text(
        json.dumps(report), encoding="utf-8"
    )
    phot = np.full((2, len(stage_e34.PHOT_BANDS), 2), np.nan, dtype=np.float32)
    phot[:, :4] = [5.0, 0.1]
    np.savez(tmp_path / "blind_scores.npz", sample_id=np.array(ids), band_phot=phot)
    # Give sample 0 an upper-right star in core f150w + wide f444w, and sample 1
    # a lower-left star in core f150w so swapped tiles fail the test.
    core0, wide0, core1 = (np.zeros((64, 64), dtype=np.float32) for _ in range(3))
    core0[37:40, 37:40] = 20.0
    wide0[33:35, 33:35] = 20.0
    core1[15:18, 15:18] = 20.0
    wht = np.ones((64, 64), dtype=np.float32)
    blobs = {
        "zero": np.frombuffer(pack_sanitized_pair(np.zeros((64, 64)), wht), np.uint8),
        "core0": np.frombuffer(pack_sanitized_pair(core0, wht), np.uint8),
        "wide0": np.frombuffer(pack_sanitized_pair(wide0, wht), np.uint8),
        "core1": np.frombuffer(pack_sanitized_pair(core1, wht), np.uint8),
    }

    def _bands(core_k: str, wide_k: str) -> list[dict[str, Any]]:
        return [
            {
                "packed": blobs[kind],
                "stream_id": s,
                "band_slot": s,
                "m_opt": band_optical_meta(
                    b, pix_arcsec=p, sigma_med=1.0, is_wide=s == 2
                ),
            }
            for b, s, p, kind in (
                ("f150w", 0, 0.03, core_k),
                ("f277w", 1, 0.03, "zero"),
                ("f444w", 2, 0.09, wide_k),
                ("f1280w", 2, 0.09, "zero"),
            )
        ]

    pack = vars(harvest_mod)["_serialize_sample_npz"]
    records = [
        (ids[0], pack(ids[0], ra=150.0, dec=2.0, bands=_bands("core0", "wide0"))),
        (ids[1], pack(ids[1], ra=150.01, dec=2.0, bands=_bands("core1", "zero"))),
    ]
    urls = _write_tar_shards(
        records, out_dir=tmp_path, prefix="cosmos_blind", samples_per_shard=8
    )
    return tmp_path, write_shard_manifest(
        tmp_path, {"train": urls, "val": []}, filename="blind_manifest.json"
    )


def test_view_run_refuses_nonempty_dir_and_moved_positions(tmp_path: Path) -> None:
    work, man = _write_mini_blind_run(tmp_path)
    out = tmp_path / "v"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    args = ["--work-dir", str(work), "--blind-manifest", str(man), "--out", str(out)]
    with pytest.raises(SystemExit, match="non-empty"):
        view_run.main(args)
    (out / "keep.txt").unlink()
    assert view_run.main(args) == 0
    save_verdict(out, "cosmos_000000", "interesting")
    # Re-running with identical positions succeeds. Shifting the sky fails both guards.
    assert view_run.main(args) == 0
    rep_path = work / "blind_discovery_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rep["top200_shortlist"][0]["ra_deg"] = 150.005
    rep_path.write_text(json.dumps(rep), encoding="utf-8")
    with pytest.raises(SystemExit, match="verdicted"):
        view_run.main(args)
    fresh = [
        "--work-dir",
        str(work),
        "--blind-manifest",
        str(man),
        "--out",
        str(tmp_path / "v2"),
    ]
    with pytest.raises(SystemExit, match="sky positions"):
        view_run.main(fresh)


def test_viewer_evidence_and_one_sided_dropout_filter() -> None:
    evidence = vars(view_mod)["_evidence"]
    assert evidence(pd.Series({"axis_label": "spiral", "axis_flag": True})) == {}
    assert evidence(pd.Series({"sed": "plain text"})) == {}
    assert evidence(pd.Series({"sed": "[[1.5, NaN, 0.1]]"})) == {}
    assert evidence(pd.Series({"sed": "[1, 2, 3]"})) == {}
    assert evidence(pd.Series({"sed": "[[1.5, 2.0, 0.1], [2.0, NaN, 0.1]]"})) == {
        "sed": [[1.5, 2.0, 0.1]]
    }
    # LW-only bands straddle no z > 10 Ly-alpha break, so dropout_z10 is NaN.
    lw_bf = analytical_sed_bayes_factors(
        np.array([[5.0, 5.0, 5.0]]),
        np.array([[0.1, 0.1, 0.1]]),
        lam_um=np.array([2.77, 3.56, 4.44]),
        dlam_um=np.array([0.67, 0.78, 1.02]),
    )
    assert np.isnan(lw_bf["dropout_z10"][0])


def test_a_blind_run_opens_in_the_viewer(tmp_path: Path) -> None:
    work, man = _write_mini_blind_run(tmp_path)
    z_csv = tmp_path / "z.csv"
    z_csv.write_text(
        "ra,dec,z_phot\n150.0,2.0,6.25\n150.01,2.0,-1.0\n", encoding="utf-8"
    )
    out = tmp_path / "v"
    assert (
        view_run.main([
            "--work-dir",
            str(work),
            "--blind-manifest",
            str(man),
            "--out",
            str(out),
            "--redshifts",
            str(z_csv),
        ])
        == 0
    )
    bundle = ObjectBundle(
        read_config(out / "view.yaml"), out / "rank.csv", writable=False
    )
    try:
        first, gated = bundle.index["tiles"]
        assert first["axes"]["E3_residual"] == 2.0
        assert first["z_phot"] == pytest.approx(6.25)
        assert len(first["sed"]) == 4
        assert "better than any class these bands can test" in first["description"]
        assert "of 1 by combined score" in first["description"]
        assert "z_phot" not in gated
        assert "flagged" not in first
        assert gated["flagged"]
        png0, png1 = (
            np.asarray(Image.open(io.BytesIO(bundle.read(f"tiles/00000{k}.png")[0])))
            for k in (0, 1)
        )
        # Five panels fill two rows of three, less the last cell.
        assert first["panels"] == 3
        assert png0.shape == (256, 384, 3)
        assert not png0[128:, 256:].any()
        # Sample 0 aligns wide+core star upper-right. Sample 1 puts core lower-left.
        assert min(int(png0[48:58, 72:82, c].max()) for c in (0, 2)) > 100
        assert int(png1[90:100, 28:38, 2].max()) > 100
        assert int(png1[48:58, 72:82, 2].max()) == 0
    finally:
        bundle.close()


@pytest.mark.parametrize(
    ("panels", "grid"),
    [(2, (2, 1)), (5, (3, 2)), (6, (3, 2)), (7, (3, 3)), (9, (3, 3)), (10, (4, 3))],
)
def test_a_band_sheet_has_no_empty_row(panels: int, grid: tuple[int, int]) -> None:
    assert vars(view_run)["_grid"](panels) == grid


def test_a_filter_with_no_data_keeps_its_panel() -> None:
    flux = torch.full((2, 64, 64), 9.0)
    meta = [
        band_optical_meta(b, pix_arcsec=0.03, sigma_med=1.0, is_wide=False)
        for b in ("f150w", "f277w")
    ]
    sample = {
        "flux": flux,
        "wht": torch.ones_like(flux),
        "stream_id": torch.tensor([0, 1]),
        "m_opt": torch.from_numpy(np.stack(meta)),
    }
    sheet = vars(view_run)["_sheet"](sample, ["F150W", "F277W", "F770W"])[::-1]
    assert sheet.shape == (256, 256, 3)
    # A label keeps its dark backing even on a bright panel.
    f150w, f770w = sheet[:128, 128:], sheet[128:, 128:]
    assert int(f150w[120, 120].min()) > 200
    assert int(f150w[5, 20].max()) < 80
    # F770W never saw this object, so its cell holds only the label and "No Data".
    assert f770w[56:72].any()
    assert not f770w[20:50].any()
    assert not f770w[80:].any()


def test_view_run_write_field_unwraps_ra_zero(tmp_path: Path) -> None:
    wrap_dir = tmp_path / "wrap_field"
    vars(view_run)["_write_field"](
        wrap_dir, pd.DataFrame({"ra": [359.99, 0.01], "dec": [1.0, 1.0]})
    )
    wrap_meta = json.loads((wrap_dir / "field.json").read_text(encoding="utf-8"))
    assert wrap_meta["shape"][0] < 10_000


def test_sky_autocorr_taper_keeps_pixel_correlation() -> None:
    rng = np.random.default_rng(13)
    stamps = []
    for _ in range(16):
        sky = gaussian_filter(rng.normal(0.0, 1.0, (64, 64)), 0.7)
        # The stamp-to-stamp pedestal mimics imperfect background subtraction.
        flux = sky / sky.std() + rng.normal(0.0, 0.7)
        stamps.append((flux.astype(np.float32), np.ones((64, 64), dtype=np.float32)))
    rk, alpha = vars(stage_e34)["_stream_sky_autocorr"](stamps)
    assert rk[4, 4] == pytest.approx(1.0)
    assert min(rk[4, 3], rk[4, 5], rk[3, 4], rk[5, 4]) > 0.4
    assert abs(rk[4, 8]) < 0.15
    assert 0.7 <= alpha <= 1.3


def test_bright_smooth_sed_no_spurious_line_bf() -> None:
    """Smooth curved galaxy SEDs at S/N=100 must not yield spurious line BFs."""
    lam = np.array([0.9, 1.15, 1.5, 2.0, 2.77, 3.56, 4.10, 4.44])
    dlam = np.array([0.19, 0.22, 0.32, 0.46, 0.67, 0.79, 0.44, 1.02])
    log_r = np.log(lam / 2.0)
    shape = np.exp(0.5 * log_r - 0.4 * log_r**2)
    flux = 100.0 * shape / float(np.max(shape))
    err = np.ones_like(flux)
    bf = analytical_sed_bayes_factors(
        flux[None, :], err[None, :], lam_um=lam, dlam_um=dlam
    )
    assert float(bf["oiii"][0]) < 20.0
    assert float(bf["pop3_heii"][0]) < 20.0
    # A z=6 LRD V-shape (break at 2.55 μm) at S/N~50 should still
    # score positively against the null despite the curved templates.
    rest = lam / 7.0
    lrd_z6 = np.where(
        rest < 0.3646,
        (rest / 0.3646) ** (-0.3),
        (rest / 0.3646) ** 2.2,
    )
    bf_lrd = analytical_sed_bayes_factors(
        (lrd_z6 * 50.0)[None, :],
        np.ones((1, 8)),
        lam_um=lam,
        dlam_um=dlam,
    )
    assert float(bf_lrd["lrd"][0]) > 2.0


def test_nirspec_retrieval_invalid_query_returns_nan() -> None:
    """Zero-norm and NaN query vectors must yield NaN OOD scores instead of 1.0."""
    rng = np.random.default_rng(99)
    ref = rng.normal(0.0, 1.0, (20, 16))
    query = np.zeros((3, 16))
    query[2] = rng.normal(0.0, 1.0, 16)
    query[1] = np.nan
    _, _, ood = nonparametric_nirspec_retrieval(query, ref, k=5)
    assert np.isnan(ood[0])
    assert np.isnan(ood[1])
    assert np.isfinite(ood[2])
    _, _, ood_empty = nonparametric_nirspec_retrieval(query, np.empty((0, 16)), k=5)
    assert np.all(np.isnan(ood_empty))


def test_whitened_maps_non_psd_autocorr_no_crash() -> None:
    """A non-PSD 9x9 autocorrelation matrix must not raise LinAlgError in Cholesky."""
    rng = np.random.default_rng(42)
    sky = rng.normal(0.0, 1.0, (1, 32, 32))
    wht = np.ones((1, 32, 32))
    rk = np.zeros((9, 9))
    rk[4, 4] = 1.0
    rk[4, 3] = rk[4, 5] = rk[3, 4] = rk[5, 4] = -0.6
    maps = whitened_localization_maps(
        sky,
        np.zeros_like(sky),
        wht,
        ctx=LocalizationContext(autocorr_9x9=rk, fwhm_px=np.array([2.0])),
    )
    assert np.isfinite(maps["s_pt"]).all()
    assert np.isfinite(maps["s_arc"]).all()


def test_ceiling_gate_enforces_detectability() -> None:
    """Ceiling gate checks efficiency_ratio and recall at the highest SNR point."""
    ceil = evaluate_detectability_ceiling(
        seed=42, snr_grid=(4.0, 5.0, 7.0), n_trials=40
    )
    gate = vars(cloud_mod)["_ceiling_passes"]
    assert gate(ceil)
    broken = dict(ceil)
    broken["point_transient_curve"] = [
        {"efficiency_ratio": 0.1, "measured_recall_at_1pct": 0.0}
    ]
    assert not gate(broken)
    for key in ("point_null_std", "arc_null_std"):
        assert not gate({**ceil, key: 1.3}), key
    for section, key, bad in (
        ("physics_invariants", "bright_1000sig_calib_ratio", 1.5),
        ("physics_invariants", "sae_art_rho_med", 0.1),
        ("physics_invariants", "sae_clean_rho_med", 0.9),
        ("physics_invariants", "dpp_top1pct_order_ok", 0.0),
        ("physics_invariants", "achromatic_star_chrom_max", 6.0),
        ("manifold_and_zhulong", "zhulong_tension_rank", 9.0),
        ("manifold_and_zhulong", "unseen_ood_margin", -1.0),
    ):
        assert not gate({**ceil, section: {**ceil[section], key: bad}}), key


def test_artifact_guards_flag_mosaic_edge_and_hex_star_not_lrd() -> None:
    """Mosaic-edge cutouts and 6-spike JWST stars must score high, not compact LRDs."""
    spike_fn = vars(stage_e34)["_spike_anisotropy"]
    y, x = np.mgrid[:64, :64]
    r = np.hypot(y - 31.5, x - 31.5)
    wht = np.ones((2, 64, 64), dtype=np.float64)

    # Half-dead and narrow-strip mosaic-edge cutouts.
    wht_edge = wht.copy()
    wht_edge[:, :, :28] = 0.0
    assert spike_fn(np.zeros_like(wht), wht_edge, 2.0) > 0.7
    wht_strip = wht.copy()
    wht_strip[:, :, -8:] = 0.0
    lrd = 80.0 * np.exp(-0.5 * (r / 1.4) ** 2)
    assert spike_fn(np.stack([lrd, lrd]), wht_strip, 2.0) > 0.3

    # Pure uncorrelated sky noise with no coherent central source.
    noise = np.random.default_rng(7).normal(0.0, 1.0, (6, 64, 64))
    assert spike_fn(noise, np.ones_like(noise), 2.0) > 0.8

    # Bright foreground star with 6-fold hexagonal diffraction spokes.
    spokes = np.maximum(np.cos(6.0 * np.arctan2(y - 31.5, x - 31.5)), 0.0) ** 8
    star = 120.0 * np.exp(-0.5 * (r / 1.5) ** 2) + 12.0 * spokes * (r > 5.0)
    assert spike_fn(np.stack([star, star]), wht, 2.0) > 0.5

    # Compact high-S/N Little Red Dot and faint 6-sigma galaxy stay clean.
    assert spike_fn(np.stack([lrd, lrd]), wht, 2.0) < 0.05
    faint = noise.copy()
    faint[0] += 6.0 * np.exp(-0.5 * (r / 1.5) ** 2)
    assert spike_fn(faint, np.ones_like(faint), 2.0) < 0.05


@pytest.mark.parametrize("job", ["restore", "completed"])
def test_hub_outage_is_not_a_fresh_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job: str
) -> None:
    """Transient HF errors must raise rather than wiping checkpoints or history."""
    test_tok = "test-hub-tok"

    def ask() -> object:
        if job == "restore":
            restore = vars(cloud_mod)["_restore_checkpoint_from_sync"]
            return restore(tmp_path, None, "u/r")
        return vars(autopilot_mod)["_download_completed_ids"]("u/r", token=test_tok)

    _patch_hf_api(monkeypatch, download=_raiser(LocalEntryNotFoundError("503")))
    with pytest.raises(LocalEntryNotFoundError):
        ask()
    reply: Any = SimpleNamespace(headers={}, request=None)
    _patch_hf_api(
        monkeypatch, download=_raiser(RemoteEntryNotFoundError("404", response=reply))
    )
    assert not ask()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("err_cls", [RuntimeError, TimeoutError])
def test_failed_upload_keeps_newest_checkpoint(
    tmp_path: Path, err_cls: type[Exception]
) -> None:
    """A failed previous upload must not delete the freshly written checkpoint."""
    sent: list[bytes] = []

    def flaky(path: Path) -> None:
        sent.append(path.read_bytes())
        if len(sent) == 1:
            msg = "503"
            raise err_cls(msg)

    syncer = AtomicCheckpointSyncer(tmp_path, sync_fn=flaky)
    syncer.save_atomic(_bytes_writer(b"old"))
    syncer.save_atomic(_bytes_writer(b"new"))
    syncer.wait_sync()
    assert (tmp_path / "ckpt_latest.pt").read_bytes() == b"new"
    assert sent == [b"old", b"new"]


def test_train_cli_requires_manifest_and_nonempty_split(tmp_path: Path) -> None:
    """CLI train mode must fail rather than train on random noise or empty splits."""
    work = tmp_path / "w"
    args = ["train", "--preset", "tiny", "--work-dir", str(work), "--max-steps", "1"]
    empty = write_shard_manifest(tmp_path, {"train": [], "val": []})
    with pytest.raises(SystemExit):
        cloud_mod.main(args)
    with pytest.raises(RuntimeError, match="No 'train' shards"):
        cloud_mod.main([*args, "--shard-manifest", str(empty)])
    assert not (work / "milestones").exists()


def test_hub_token_not_redirected_and_scheme_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bearer tokens must be unredirected and unsupported URL schemes rejected."""
    seen: list[urllib.request.Request] = []

    def _record(req: urllib.request.Request, *_a: object, **_kw: object) -> None:
        seen.append(req)

    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setattr(cloud_mod, "_fetch_once", _record)
    url = "https://huggingface.co/datasets/u/r/resolve/main/a.tar"
    cloud_mod.download_file(url, tmp_path / "a.tar")
    assert seen[0].get_header("Authorization") == "Bearer secret"
    assert "Authorization" not in seen[0].headers
    with pytest.raises(ValueError, match="Unsupported"):
        cloud_mod.download_file("ftp://example.com/a.tar", tmp_path / "b")


@pytest.mark.parametrize("order", [("field", "gold"), ("gold", "field")])
def test_gold_stamp_whitened_by_parent_field(
    tmp_path: Path, order: tuple[str, str]
) -> None:
    """Gold recut shards must share their parent field's non-gold autocorrelation."""
    rng = np.random.default_rng(21)
    sky = rng.normal(0.0, 1.0, (9, 2, 64, 64))
    smooth = gaussian_filter(rng.normal(0.0, 1.0, (6, 2, 64, 64)), (0, 0, 1.5, 1.5))
    pack = vars(harvest_mod)["_serialize_sample_npz"]

    def _mk(name: str, flux: np.ndarray[Any, Any]) -> tuple[str, bytes]:
        bands = [
            {
                "packed": np.frombuffer(
                    pack_sanitized_pair(flux[s], np.ones((64, 64))), dtype=np.uint8
                ),
                "stream_id": s,
                "band_slot": s,
                "m_opt": band_optical_meta(
                    b, pix_arcsec=0.03, sigma_med=1.0, is_wide=False
                ),
            }
            for s, b in enumerate(("f115w", "f444w"))
        ]
        return name, cast("bytes", pack(name, ra=60.0, dec=10.0, bands=bands))

    stamps: dict[str, tuple[str, list[np.ndarray[Any, Any]]]] = {
        "field": ("f", list(sky)),
        "gold": ("f_gold", [sky[0], *list(smooth)]),
    }

    def scores(shards: tuple[str, ...]) -> dict[str, np.ndarray[Any, Any]]:
        root = tmp_path / "_".join(shards)
        urls: list[str] = []
        for shard in shards:
            stem, cuts = stamps[shard]
            urls += _write_tar_shards(
                [_mk(f"{stem}_{i:05d}", c) for i, c in enumerate(cuts)],
                out_dir=root,
                prefix=shard,
                samples_per_shard=16,
            )
        arch = stage_e34.extract_archive_features(
            write_shard_manifest(root, {"train": urls, "val": []}),
            JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"]),
            None,
            opts=stage_e34.ExtractOptions(work_dir=root / "ex", compute_e3c=True),
        )
        return dict(zip(arch.sample_ids, arch.e3c_scores, strict=True))

    got = scores(order)
    assert np.array_equal(got["f_gold_00000"], got["f_00000"])
    with pytest.raises(ValueError, match="non-gold"):
        scores(("gold",))


def test_single_lw_band_rejected_and_lockout_catches_nan(tmp_path: Path) -> None:
    """Single-band LW stamps fail the multi-band filter, and NaN sky stays locked."""
    pairs = {"f444w": _write_synth_fits_pair(tmp_path, "f444w", ra0=60.0, dec0=10.0)}
    shards = harvest_local_mosaics_to_shards(
        "one_lw",
        pairs,
        (np.array([60.0]), np.array([10.0])),
        cfg=HarvestConfig(out_dir=tmp_path / "sh"),
    )
    assert shards["train"] == []
    assert shards["val"] == []
    locked = SplitManifest([(0.0, 0.0, 0.0)]).is_blind_locked(
        np.array([360.0 - 59.0 / 3600.0, 360.0 - 61.0 / 3600.0, np.nan]),
        np.array([0.0, 0.0, 0.0]),
    )
    assert locked.tolist() == [True, False, True]


def test_shortlist_quarantine_and_strict_overlap_and_spectral_nan(
    tmp_path: Path,
) -> None:
    """Quarantined rows stay off shortlist, overlap defaults strict, NaN maps to 0."""
    arch = _blind_archive(10, seed=0)
    with pytest.raises(ValueError, match="arcsec"):
        stage_e34.run_engine4_and_blind(
            arch, arch, nirspec_gallery_path=None, work_dir=tmp_path / "strict"
        )
    gal_p = tmp_path / "empty_gal.npz"
    np.savez(gal_p, z_spec=np.zeros((1, 8), dtype=np.float32))
    arch_z = replace(arch, z_spec=np.zeros((len(arch.sample_ids), 8), dtype=np.float32))
    ood, _ = vars(stage_e34)["_spectral_ood"](arch_z, gal_p)
    assert np.isfinite(ood).all()
    with pytest.raises(FileNotFoundError):
        vars(stage_e34)["_spectral_ood"](arch_z, tmp_path / "missing.npz")
    # _write_blind_outputs excludes a top-scoring quarantined row.
    n = len(arch.sample_ids)
    forced = _stub_blind_scores(
        n,
        ax1=np.linspace(10.0, 1.0, n),
        ax2=np.ones(n),
        ax4=np.linspace(10.0, 1.0, n),
        combined=np.linspace(10.0, 1.0, n),
        quarantine=np.arange(n) == 0,
    )
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    rep = vars(stage_e34)["_write_blind_outputs"](
        ok_dir,
        arch,
        scores=forced,
        summary={"n_ref": n},
        gold_catalog_path=None,
    )
    assert rep["quarantined"] == 1
    assert all(
        row["sample_id"] != arch.sample_ids[0] for row in rep["top200_shortlist"]
    )


def test_stage_e2_blind_lockout_and_missing_omni_init(tmp_path: Path) -> None:
    """Stage E2 must drop blind-locked spectra and reject missing --omni-init paths."""
    buf, one = io.BytesIO(), np.ones(16, np.float32)
    np.savez(
        buf,
        lam_um=np.linspace(1.0, 5.0, 16),
        flux=one,
        ivar=one,
        res_r=one,
        ra_deg=150.12,
        dec_deg=2.25,
        sn50=5.0,
        z_spec=2.0,
        grade=3,
        spec_id="blind_spec",
    )
    urls = _write_tar_shards(
        [("s0", buf.getvalue())], out_dir=tmp_path, prefix="sp", samples_per_shard=1
    )
    man = write_shard_manifest(tmp_path, {"train": urls, "val": []})
    assert stage_e2.load_nirspec_records(man, fifo_dir=tmp_path / "f") == []
    ns = SimpleNamespace(omni_init=tmp_path / "missing.pt", spectral_preset="tiny")
    with pytest.raises(FileNotFoundError):
        vars(stage_e2)["_load_or_pretrain_omni"](ns, [], torch.device("cpu"))


def test_cohort_ood_ranks_outlier_above_inlier() -> None:
    rng = np.random.default_rng(7)
    base = np.zeros((90, 16), dtype=np.float32)
    base[:, 0] = 1.0
    z_ref = base + rng.normal(0.0, 0.05, size=base.shape).astype(np.float32)
    u_obs = rng.normal(0.0, 1.0, size=(90, 13))
    meta = _ref_meta(90, u_obs=u_obs, ra=(10.0, 40.0))
    inlier = np.zeros((1, 16), dtype=np.float32)
    inlier[0, 0] = 1.0
    outlier = np.zeros((1, 16), dtype=np.float32)
    outlier[0, 1] = 1.0
    q_meta = _ref_meta(2, u_obs=u_obs[:2], ra=np.array([60.0, 61.0]), query=True)
    ood = DeconfoundedReferenceIndex(z_ref, meta).query_cohort_ood(
        np.vstack([inlier, outlier]), q_meta, cohort=60, k=5
    )
    assert np.isfinite(ood).all()
    assert float(ood[1]) > float(ood[0]) + 3.0


def test_autopilot_wall_stop_returns_exit_75(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue_p = tmp_path / "queue.json"
    queue_p.write_text(
        json.dumps({
            "jobs": [
                {
                    "id": "train_wall",
                    "cmd": ["python", "-m", "jwst_peculiar.tierb.cloud", "train"],
                }
            ]
        }),
        encoding="utf-8",
    )
    cfg = AutopilotConfig(
        repo_dir=tmp_path, hf_repo="dummy/repo", queue_rel="queue.json"
    )
    outcome = vars(autopilot_mod)["_JobOutcome"](
        rc=autopilot_mod.WALL_STOP_EXIT_CODE,
        sha="deadbeef",
        run_name="r.log",
        log_text="wall",
    )
    fake_tr = {
        "preset": "tiny",
        "steps_completed": 5,
        "last_loss": 1.0,
        "wall_stopped": True,
    }
    monkeypatch.setenv(autopilot_mod.SESSION_START_ENV, "")
    monkeypatch.setattr(
        autopilot_mod, "_hardware_summary", lambda: {"gpu_name": "L4", "vram_gb": 24.0}
    )
    monkeypatch.setattr(autopilot_mod, "_download_completed_ids", _returns({}))
    monkeypatch.setattr(autopilot_mod, "_execute_one_job", _returns(outcome))
    rc = run_autopilot(
        cfg,
        token="tok",  # noqa: S106 Dummy token for local monkeypatched test.
    )
    assert rc == autopilot_mod.WALL_STOP_EXIT_CODE
    assert float(os.environ[autopilot_mod.SESSION_START_ENV]) <= time.time()

    manifest = write_shard_manifest(tmp_path, {"train": ["a.tar"], "val": []})
    monkeypatch.setattr(cloud_mod, "train_steps", _returns(fake_tr))
    monkeypatch.setattr(harvest_mod, "iter_packed_shard_batches", _returns(iter(())))
    cli_rc = cloud_mod.main([
        "train",
        "--preset",
        "tiny",
        "--work-dir",
        str(tmp_path / "w"),
        "--shard-manifest",
        str(manifest),
        "--max-steps",
        "10",
    ])
    assert cli_rc == autopilot_mod.WALL_STOP_EXIT_CODE


def test_syncer_stops_after_repeated_failures_and_dominant_field_widens(
    tmp_path: Path,
) -> None:
    syncer = AtomicCheckpointSyncer(
        tmp_path / "s", sync_fn=_raiser(RuntimeError("quota_exceeded"))
    )
    for i in range(3):
        syncer.save_atomic(_bytes_writer(f"v{i}".encode()))
    with pytest.raises(RuntimeError, match="quota_exceeded"):
        syncer.save_atomic(_bytes_writer(b"v3"))
    assert (tmp_path / "s" / "ckpt_latest.pt").read_bytes() == b"v3"

    rng = np.random.default_rng(19)
    n_dom, n_other = 200, 40
    z_ref = rng.normal(0.0, 1.0, size=(n_dom + n_other, 16)).astype(np.float32)
    u_obs = np.vstack([
        rng.normal(0.0, 0.05, size=(n_dom, 13)),
        rng.normal(3.0, 0.05, size=(n_other, 13)),
    ])
    fids = np.array([0] * n_dom + [1] * 20 + [2] * 20, dtype=np.intp)
    meta = replace(
        _ref_meta(n_dom + n_other, u_obs=u_obs, ra=(10.0, 50.0)),
        field_ids=fids,
        program_masks=np.left_shift(np.uint64(1), fids.astype(np.uint64)),
    )
    q_meta = _ref_meta(1, u_obs=np.zeros((1, 13)), ra=np.array([70.0]), query=True)
    ood = DeconfoundedReferenceIndex(z_ref, meta).query_cohort_ood(
        z_ref[:1], q_meta, cohort=20, k=5
    )
    assert np.isfinite(ood).all()


def test_restore_picks_newer_hf_over_stale_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_dir = tmp_path / "drive"
    sync_dir.mkdir()
    torch.save({"step": 1}, sync_dir / "ckpt_latest.pt")
    hf_file = tmp_path / "hf_ckpt.pt"
    torch.save({"step": 3}, hf_file)

    _patch_hf_api(monkeypatch, download=_returns(str(hf_file)))
    local_dir = tmp_path / "local"
    vars(cloud_mod)["_restore_checkpoint_from_sync"](
        local_dir, sync_dir, hf_repo="dummy/repo"
    )
    restored = torch.load(local_dir / "ckpt_latest.pt", weights_only=True)
    assert restored["step"] == 3


def test_syncer_timeout_preserves_local_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = threading.Event()

    def _wait_gate(_p: Path) -> None:
        gate.wait(5.0)

    try:
        syncer = AtomicCheckpointSyncer(tmp_path / "to", sync_fn=_wait_gate)
        syncer.save_atomic(_bytes_writer(b"first"))
        orig_wait = syncer.wait_sync
        monkeypatch.setattr(syncer, "wait_sync", lambda: orig_wait(timeout_s=0.05))
        with pytest.raises(TimeoutError):
            syncer.save_atomic(_bytes_writer(b"second"))
        assert (tmp_path / "to" / "ckpt_latest.pt").read_bytes() == b"second"
    finally:
        gate.set()


def test_try_train_step_skips_nonfinite_and_aborts_on_fifth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zeroed = 0

    def fake_zero(*_a: object, **_k: object) -> None:
        nonlocal zeroed
        zeroed += 1

    monkeypatch.setattr(
        cloud_mod,
        "_train_one_step",
        _raiser(
            RuntimeError("The total norm of order 2.0 for gradients is non-finite")
        ),
    )
    state = SimpleNamespace(opt=SimpleNamespace(zero_grad=fake_zero))
    try_step = vars(cloud_mod)["_try_train_step"]
    loss, _, bad = try_step(
        state,
        device=torch.device("cpu"),
        step=0,
        opts=TrainOptions(),
        bad_steps=0,
    )
    assert loss is None
    assert bad == 1
    assert zeroed == 1
    with pytest.raises(RuntimeError, match="non-finite"):
        try_step(
            state,
            device=torch.device("cpu"),
            step=4,
            opts=TrainOptions(),
            bad_steps=4,
        )


def test_measure_manifest_autocorr_fetches_missing_stream_from_extra_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When >8 shards exist and shard 0 lacks LW, extra harvested shards fill LW."""
    rng = np.random.default_rng(23)

    def _one_stream_sample(stream: int) -> dict[str, Any]:
        return {
            "flux": torch.from_numpy(rng.normal(0, 1, (1, 64, 64)).astype(np.float32)),
            "wht": torch.ones((1, 64, 64), dtype=torch.float32),
            "stream_id": torch.tensor([stream], dtype=torch.long),
            "m_opt": torch.zeros((1, 10), dtype=torch.float32),
        }

    # Build 9 fake URLs (>8 triggers prefix selection): f1_train_0000 has SW only,
    # f1_train_0001 has LW only, and 7 filler shards from f2.
    urls = [f"file:///f1_train_000{i}.tar" for i in range(2)] + [
        f"file:///f2_train_000{i}.tar" for i in range(7)
    ]
    seen_urls: list[str] = []

    def fake_stream(pairs: list[tuple[str, str]], **_k: object) -> object:
        for _, u in pairs:
            seen_urls.append(u)
            yield tmp_path / u.removeprefix("file:///")

    def fake_stride(tar_path: Path) -> dict[str, list[dict[str, Any]]]:
        if tar_path.name == "f1_train_0000.tar":
            return {"f1": [_one_stream_sample(0) for _ in range(4)]}
        if tar_path.name == "f1_train_0001.tar":
            return {"f1": [_one_stream_sample(1) for _ in range(4)]}
        return {"f2": [_one_stream_sample(0), _one_stream_sample(1)]}

    monkeypatch.setattr(stage_e34, "stream_shards_fifo", fake_stream)
    monkeypatch.setattr(stage_e34, "_stride_non_gold_samples", fake_stride)
    kernels = vars(stage_e34)["_measure_manifest_autocorr"](
        urls, tmp_path / "fifo", cache_path=tmp_path / "ac.npz"
    )
    assert "file:///f1_train_0001.tar" in seen_urls
    rk, alpha = kernels["f1"]
    assert rk.shape == (2, 9, 9)
    assert alpha.shape == (2,)
    # LW stream was measured from f1_train_0001 (not the exact identity kernel).
    assert not np.allclose(rk[1], identity_autocorr())


def test_train_steps_wall_stop_flushes_and_identity_rejects_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def trip_after_one(_self: AtomicCheckpointSyncer) -> bool:
        nonlocal calls
        calls += 1
        return calls > 1

    monkeypatch.setattr(AtomicCheckpointSyncer, "wall_expired", trip_after_one)
    out = train_steps(
        preset="tiny",
        work_dir=tmp_path / "run",
        max_steps=5,
        options=TrainOptions(device=torch.device("cpu"), batch_size=1),
    )
    assert out["wall_stopped"] is True
    assert out["steps_completed"] == 1
    assert out["milestone"] == ""
    saved = torch.load(tmp_path / "run" / "ckpts" / "ckpt_latest.pt", weights_only=True)
    assert saved["step"] == 1
    assert saved["preset"] == "tiny"
    with pytest.raises(ValueError, match="does not match"):
        vars(cloud_mod)["_validate_ckpt_identity"](saved, preset="vit_l_plus", seed=42)

    # When both Drive and HF are set, a Drive failure must not kill a working HF backup.
    commits: list[list[str]] = []
    os_err = _raiser(OSError("io_err"))
    resp_404 = requests.Response()
    resp_404.status_code = 404
    not_found = _raiser(
        RemoteEntryNotFoundError("absent", response=cast("Any", resp_404))
    )
    monkeypatch.setattr(cloud_mod, "_atomic_copy", os_err)
    _patch_hf_api(monkeypatch, download=not_found, commits=commits)
    sync_fn = vars(cloud_mod)["_make_remote_sync_fn"](tmp_path / "drv", "dummy/repo")
    assert sync_fn is not None
    sync_fn(tmp_path / "run" / "ckpts" / "ckpt_latest.pt")
    assert commits == [["ckpt_latest.pt", "ckpt_step.json"]]


def test_stage_e34_stratified_weights_autocorr_and_flagged_recall() -> None:
    fids = np.array([0] * 12 + [1] * 64 + [4] * 12, dtype=np.intp)
    strata = np.array([0] * 10 + [1, 1] + [0] * 32 + [1] * 32 + [0] * 12, dtype=np.intp)
    groups = vars(stage_e34)["_stratified_groups"](fids, strata)
    # Sparse 2-row stratum merges. The 32/32 stratum stays split and never collides.
    assert len(np.unique(groups[:12])) == 1
    assert len(np.unique(groups[12:76])) == 2
    assert set(groups[12:76]).isdisjoint(set(groups[76:]))
    assert len(stage_e34.FAMILY_WEIGHTS) == len(stage_e34.FUSED_COMPONENTS)
    urls = [
        f"https://x/{f}_train_000{i}.tar" for f in ("a", "b", "c") for i in range(4)
    ]
    urls.append("https://x/a_train_gold_0000.tar")
    picked = vars(stage_e34)["_select_autocorr_urls"](urls)
    assert len(picked) == 12
    assert all("_gold" not in u for u in picked)
    summary = vars(stage_e34)["_category_summary"]([
        {"status": "flagged", "rank": 1.0, "pct": 0.1},
        {"status": "ranked", "rank": 2.0, "pct": 0.5},
    ])
    assert summary["n_flagged"] == 1
    assert summary["recall_top_200"] == pytest.approx(0.5)
    assert summary["recall_top_1pct"] == pytest.approx(0.5)


def test_blind_queue_gives_residual_and_tension_their_own_lanes(
    tmp_path: Path,
) -> None:
    comps = np.zeros((len(stage_e34.COMPONENT_NAMES), 20))
    for name, row in (("ax1_patch", 17), ("ax2_e3c", 18), ("ax4_tension", 19)):
        comps[stage_e34.COMPONENT_NAMES.index(name), row] = 9.0
    scores = _stub_blind_scores(
        20, components=comps, ax1=comps[2], combined=np.arange(20.0, 0.0, -1.0)
    )
    vars(stage_e34)["_write_blind_outputs"](
        tmp_path, _blind_archive(20), scores=scores, summary={}, gold_catalog_path=None
    )
    report = json.loads((tmp_path / "blind_discovery_report.json").read_text())
    first: dict[str, str] = {}
    for row in report["top200_shortlist"]:
        first.setdefault(row["lane"], row["sample_id"])
    assert first["exploit"] == "b18"
    assert first["disagree"] == "b19"


def test_wave_m11_sae_eval_sky_alpha_and_harvest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Eval top-k admits more than top_k active latents above theta_inf.
    sae = BatchTopKSAE(in_dim=8, dict_size=32, top_k=4, aux_k=8)
    cast("torch.Tensor", sae.theta_inf).fill_(0.0)
    idx, vals = vars(BatchTopKSAE)["_eval_topk"](sae, torch.full((2, 32), 0.5))
    assert idx.shape == (2, 16)
    assert int((vals[0] > 0.0).sum()) == 16

    # sky_alpha divides weights by alpha^2, scaling point-source S/N down by alpha.
    flux = torch.zeros((1, 64, 64), dtype=torch.float32)
    flux[0, 32, 36] = 20.0
    sample = {
        "flux": flux,
        "wht": torch.ones((1, 64, 64), dtype=torch.float32),
        "stream_id": torch.tensor([0], dtype=torch.long),
        "m_opt": torch.zeros((1, 10), dtype=torch.float32),
    }
    s_base = vars(stage_e34)["_quick_e3c_max_scores"](
        sample, sky_alpha=np.array([1.0, 1.0])
    )
    s_scaled = vars(stage_e34)["_quick_e3c_max_scores"](
        sample, sky_alpha=np.array([2.0, 1.0])
    )
    assert s_scaled[0] == pytest.approx(s_base[0] * 0.5, rel=0.05)

    # Relative out_dir works for tar shard writing.
    monkeypatch.chdir(tmp_path)
    uris = _write_tar_shards(
        [("a", b"123")], out_dir=Path("rel_shards"), prefix="p", samples_per_shard=1
    )
    assert len(uris) == 1
    assert uris[0].startswith("file://")


def test_wave_m11_cohort_early_return_corrupt_ckpt_and_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A single eligible reference programme returns NaN immediately.
    rng = np.random.default_rng(11)
    z_ref = rng.normal(0.0, 1.0, (20, 8)).astype(np.float32)
    meta = replace(
        _ref_meta(20, u_obs=np.zeros((20, 4)), ra=(10.0, 11.0)),
        field_ids=np.arange(20),
        program_masks=np.full(20, np.uint64(1), dtype=np.uint64),
    )
    q_meta = replace(
        _ref_meta(1, u_obs=np.zeros((1, 4)), ra=np.array([50.0]), query=True),
        field_ids=np.array([99]),
        program_masks=np.array([np.uint64(2)], dtype=np.uint64),
    )
    assert np.isnan(
        DeconfoundedReferenceIndex(z_ref, meta).query_cohort_ood(z_ref[:1], q_meta)
    ).all()

    # Corrupt remote checkpoint raises instead of copying locally.
    bad_sync = tmp_path / "bad_sync"
    bad_sync.mkdir()
    (bad_sync / "ckpt_latest.pt").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="corrupt"):
        vars(cloud_mod)["_restore_checkpoint_from_sync"](
            tmp_path / "local_ckpt", bad_sync
        )

    # Seed metadata is saved and verified, and HF token selects the external owner.
    monkeypatch.setenv("HF_TOKEN", "tok_main")
    monkeypatch.setenv("HF_TOKEN_EXT", "tok_ext")
    monkeypatch.setenv("HF_TOKEN_EXT_USER", "extuser")
    assert cloud_mod.hf_token_for_repo("extuser/repo") == "tok_ext"
    assert cloud_mod.hf_token_for_repo("other/extuser") == "tok_main"
    assert cloud_mod.hf_token_for_repo("other/repo") == "tok_main"
    assert (
        vars(cloud_mod)["_hf_token_for_url"](
            "https://huggingface.co/datasets/extuser/s/resolve/main/a.tar"
        )
        == "tok_ext"
    )
    assert (
        vars(cloud_mod)["_hf_token_for_url"](
            "https://huggingface.co/datasets/other/extuser/resolve/main/a.tar"
        )
        == "tok_main"
    )
    bb = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"])
    p1 = cloud_mod.export_inference_safetensors(
        bb, tmp_path / "b1.safetensors", preset="tiny", seed=7
    )
    with torch.no_grad():
        next(iter(bb.parameters())).add_(0.01)
    p2 = cloud_mod.export_inference_safetensors(
        bb, tmp_path / "b2.safetensors", preset="tiny", seed=7
    )
    with pytest.raises(ValueError, match="distinct training seeds"):
        vars(lw_mod)["_check_distinct_seeds"]([str(p1), str(p2)], kind="backbones")


def test_wave_m11_basename_shard_digests_survive_url_rewrite(tmp_path: Path) -> None:
    bb = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"])
    opts = stage_e34.ExtractOptions(work_dir=tmp_path / "ex_c", compute_e3c=False)
    tar_a = tmp_path / "f_train_0000.tar"
    tar_a.write_bytes(b"v1")
    man1 = write_shard_manifest(tmp_path / "m1", {"train": [tar_a.as_uri()], "val": []})
    d1 = vars(stage_e34)["_read_shard_digests"](man1)
    tar_a.write_bytes(b"v2")
    man2 = write_shard_manifest(tmp_path / "m2", {"train": [tar_a.as_uri()], "val": []})
    d2 = vars(stage_e34)["_read_shard_digests"](man2)
    rewritten = ["https://huggingface.co/datasets/x/y/resolve/main/f_train_0000.tar"]
    c1 = vars(stage_e34)["_shard_cache_paths"](
        rewritten, (bb, None), opts, shard_digests=d1
    )
    c2 = vars(stage_e34)["_shard_cache_paths"](
        rewritten, (bb, None), opts, shard_digests=d2
    )
    assert c1 != c2


def test_engine3_checkpoint_resume_and_seed_guard(tmp_path: Path) -> None:
    man = _synth_shard_manifest(tmp_path, 4)
    work = tmp_path / "e3_res"

    def _run_e3(*, steps: int = 2) -> tuple[object, dict[str, float]]:
        return stage_e34.train_engine3_het(
            man,
            preset="tiny",
            steps=steps,
            work_dir=work,
            device=torch.device("cpu"),
            seed=11,
            ckpt_every=1,
        )

    _, st1 = _run_e3(steps=2)
    ckpt = work / "ckpts" / "ckpt_e3_tiny_s11.pt"
    assert ckpt.is_file()
    assert math.isfinite(st1["last_loss"])
    # Resuming with a different step budget must raise ValueError.
    with pytest.raises(ValueError, match="steps"):
        _run_e3(steps=3)
    # Rewind checkpoint to step 1 (also verifying legacy checkpoints without EMA load).
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert "ema" in raw
    raw["step"] = 1
    raw.pop("ema")
    torch.save(raw, ckpt)
    _, st2 = _run_e3(steps=2)
    assert st2["steps"] == 2.0
    assert math.isfinite(st2["last_loss"])
    assert "ema" in torch.load(ckpt, map_location="cpu", weights_only=True)
    # Resuming with a mismatched seed metadata file must raise ValueError.
    raw["seed"] = 99
    torch.save(raw, ckpt)
    with pytest.raises(ValueError, match="seed"):
        _run_e3(steps=2)


def test_wave_m13_sky_cell_splits_match_across_overlapping_mosaics() -> None:
    """Overlapping mosaics must give identical train/val splits to shared coords."""
    assign_fn = vars(harvest_mod)["_assign_field_splits"]
    manifest = SplitManifest([], lockout_buffer_arcsec=60.0)
    shared_ra = np.linspace(150.0, 150.5, 40)
    shared_dec = np.linspace(2.0, 2.5, 40)
    extra_a_ra = np.linspace(150.55, 151.0, 40)
    extra_a_dec = np.linspace(2.55, 3.0, 40)
    extra_b_ra = np.linspace(149.2, 149.95, 40)
    extra_b_dec = np.linspace(1.2, 1.95, 40)

    sp_a = assign_fn(
        np.concatenate([shared_ra, extra_a_ra]),
        np.concatenate([shared_dec, extra_a_dec]),
        manifest=manifest,
        val_fraction=0.2,
    )
    sp_b = assign_fn(
        np.concatenate([extra_b_ra, shared_ra]),
        np.concatenate([extra_b_dec, shared_dec]),
        manifest=manifest,
        val_fraction=0.2,
    )
    assert sp_a[:40].tolist() == sp_b[40:].tolist()
    assert "train" in set(sp_a.tolist())
    assert "val" in set(sp_a.tolist())


def test_wave_m13_geometric_cell_edge_buffer_excludes_opposite_border() -> None:
    """Exclude sources within 10 arcsec of an opposite-split sky cell edge."""
    assign_fn = vars(harvest_mod)["_assign_field_splits"]
    manifest = SplitManifest([], lockout_buffer_arcsec=60.0)
    cell = float(vars(harvest_mod)["SKY_SPLIT_CELL_DEG"])
    bucket_fn = vars(harvest_mod)["_cell_bucket"]
    dec_idx = 40
    ra_idx = next(
        r
        for r in range(500)
        if (bucket_fn(dec_idx, r, 10) == 9) != (bucket_fn(dec_idx, r + 1, 10) == 9)
    )
    dec_mid = (dec_idx + 0.5) * cell
    cos_mid = math.cos(math.radians(dec_mid))
    edge_ra = ((ra_idx + 1) * cell) / cos_mid
    edge_split = assign_fn(
        np.array([edge_ra - 3.0 / (3600.0 * cos_mid)], dtype=np.float64),
        np.array([dec_mid], dtype=np.float64),
        manifest=manifest,
        val_fraction=0.1,
    )
    assert edge_split.tolist() == ["boundary_exclude"]


def test_wave_m15_minerva_local_harvest_and_bunit(tmp_path: Path) -> None:
    """Verify MINERVA v8 discovery, blind_all, and missing BUNIT fallback."""
    mos_dir = tmp_path / "minerva_uds"
    mos_dir.mkdir()
    for band in ("f090w", "f444w"):
        sci, wht = _write_synth_fits_pair(tmp_path, band, ra0=34.4, dec0=-5.2)
        sci.replace(
            mos_dir / f"uds-grizli-v8.0-minerva-v2.3-40mas-{band}-clear_drc_sci.fits"
        )
        wht.replace(
            mos_dir / f"uds-grizli-v8.0-minerva-v2.3-40mas-{band}-clear_drc_wht.fits"
        )
    pairs = harvest_mod.discover_local_band_pairs(mos_dir)
    assert set(pairs) == {"f090w", "f444w"}

    coords_csv = tmp_path / "coords.csv"
    coords_csv.write_text(
        "RA,DEC\n34.4000,-5.2000\n34.4001,-5.2001\n34.4002,-5.2000\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "blind_out"
    rc = harvest_mod.main([
        "--local-dir",
        str(mos_dir),
        "--local-field",
        "minerva_uds",
        "--coords",
        str(coords_csv),
        "--blind-all",
        "--max-sources-per-field",
        "0",
        "--out-dir",
        str(out_dir),
    ])
    assert rc == 0
    assert (
        json.loads((out_dir / "blind_manifest.json").read_text(encoding="utf-8"))["val"]
        == []
    )
    with tarfile.open(out_dir / "blind" / "minerva_uds_blind_0000.tar", "r") as tf:
        raw_npz = tf.extractfile(tf.getmembers()[0])
        assert raw_npz is not None
        assert np.allclose(
            harvest_mod.unpack_sample_dict(raw_npz.read(), d4_k=0)[
                "src_pix_arcsec"
            ].numpy(),
            0.03,
            atol=1e-4,
        )

    # Missing BUNIT must emit the DJA 10 nJy fallback warning instead of silent MJy/sr.
    nob_s, nob_w = pairs["f090w"]
    with fits.open(nob_s, mode="update") as hdul:
        h_any: Any = hdul
        h_any[0].header.pop("BUNIT", None)
    with pytest.warns(UserWarning, match="unusable BUNIT"):
        harvest_mod.load_fits_pair(nob_s, nob_w)


def test_wave_m15_upfront_backbone_guard_and_fp32_head(tmp_path: Path) -> None:
    """Verify upfront backbone guard, FP32 head under autocast, and export metadata."""
    bad_bb = tmp_path / "legacy_bb.safetensors"
    save_file({"w": torch.zeros(2)}, str(bad_bb), metadata={"flux_unit": "MJy/sr"})
    with pytest.raises(RuntimeError, match="flux_unit"):
        vars(lw_mod)["_check_backbones"]([str(bad_bb)], "vit_l_plus_36")

    # PyTorch CPU oneDNN bf16 ConvTranspose2d hits 0xc000001d on some Windows CPUs.
    unet_cfg = (
        residuals_mod.ResidualUNetConfig(base_ch=8, ch_mults=(1,), blocks_per_stage=1)
        if sys.platform == "win32"
        else RESIDUAL_PRESETS["tiny"]
    )
    net = HeteroscedasticResidualUNet(unet_cfg)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        mu, lv = net(
            torch.zeros((1, 4, 32, 32), dtype=torch.float32),
            torch.zeros((1, 6), dtype=torch.float32),
        )
    assert mu.dtype == torch.float32
    assert lv.dtype == torch.float32

    assert cloud_mod.resume_seed(42, 1) != cloud_mod.resume_seed(43, 0)
    exported = export_inference_safetensors(
        JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"]),
        tmp_path / "m.safetensors",
        preset="tiny",
        seed=42,
        manifest_sha256="deadbeef",
    )
    assert read_safetensors_metadata(exported)["manifest_sha256"] == "deadbeef"


def test_wave_m15_dpp_and_strict_blind(tmp_path: Path) -> None:
    """Verify large-pool DPP group diversity and strict_blind provenance."""
    rng = np.random.default_rng(7)
    scores = np.concatenate([np.linspace(10.0, 20.0, 5190), np.full(10, 5.0)])
    groups = np.concatenate([np.zeros(5190, dtype=np.intp), np.ones(10, dtype=np.intp)])
    emb = rng.normal(size=(5200, 8)).astype(np.float32)
    picks = greedy_dpp(scores, emb, k=40, group_ids=groups)
    assert len(picks) == 40
    assert any(p >= 5190 for p in picks)
    with pytest.raises(ValueError, match="same length"):
        greedy_dpp(scores, emb[:-1], k=5)

    arch = replace(
        _blind_archive(1),
        sample_ids=["a"],
        field_names=["f"],
        ra_deg=np.array([34.4]),
        dec_deg=np.array([-5.2]),
    )
    with pytest.raises(RuntimeError, match="strict_blind=True"):
        vars(stage_e34)["_filter_ref_overlap"](arch, arch, strict_blind=True)
    ref_m = tmp_path / "ref.json"
    ref_m.write_text("{}", encoding="utf-8")
    bb_p = tmp_path / "b.safetensors"
    save_file(
        {"w": torch.zeros(1)},
        str(bb_p),
        metadata={"flux_unit": "nJy", "manifest_sha256": "deadbeef"},
    )
    prov = json.loads(
        vars(lw_mod)["_ensemble_provenance"](
            vars(lw_mod)["_RunCtx"](
                spec={
                    "preset": "tiny",
                    "strict_blind": True,
                    "backbones": [str(bb_p), str(bb_p)],
                    "unets": [str(bb_p)],
                    "ref": str(ref_m),
                    "blind": str(ref_m),
                },
                work=tmp_path,
                out=tmp_path,
                dev=torch.device("cpu"),
            ),
            0,
        )
    )
    assert prov["ref_blind_sky_status"] == "disjoint"
    assert prov["strict_blind"] is True
    assert prov["backbone_train_manifest_sha256s"] == ["deadbeef", "deadbeef"]


def test_wave_m15_harvest_and_midpc_guards(tmp_path: Path) -> None:
    """Verify duplicate band error, .csv.gz coords, and 1-D MidPC scoring."""
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    # Narrowband pairings whose primary filter is outside BAND_REGISTRY must be ignored.
    (dup_dir / "uds-v8.0-f444w-f470n_drc_sci.fits").write_bytes(b"")
    (dup_dir / "uds-v8.0-f444w-f470n_drc_wht.fits").write_bytes(b"")
    assert harvest_mod.discover_local_band_pairs(dup_dir) == {}
    for tag in ("v7.4", "v7.10"):
        (dup_dir / f"uds-{tag}-f444w_drc_sci.fits").write_bytes(b"")
        (dup_dir / f"uds-{tag}-f444w_drc_wht.fits").write_bytes(b"")
    with pytest.raises(ValueError, match="Duplicate 'f444w'"):
        harvest_mod.discover_local_band_pairs(dup_dir)
    gz_csv = tmp_path / "coords.csv.gz"
    with gzip.open(gz_csv, "wt", encoding="utf-8") as fh:
        fh.write("ra,dec\n34.4,-5.2\n")
    ra_gz, dec_gz = vars(harvest_mod)["_load_local_coords"](
        gz_csv, {}, max_sources=0, seed=0
    )
    assert ra_gz.tolist() == [34.4]
    assert dec_gz.tolist() == [-5.2]
    rng = np.random.default_rng(7)
    mpc = MidPCResidualModel(pc_lo=1, pc_hi=3).fit(rng.normal(size=(12, 6)))
    assert mpc.score(rng.normal(size=(6,))).shape == (1,)


def test_wave_m16_src_pix_noise_and_omni_init(tmp_path: Path) -> None:
    """Verify native mosaic src_pix_arcsec noise scaling and omni_init None loss."""
    flux = np.zeros((1, 64, 64), dtype=np.float32)
    flux[0, 30:34, 30:34] = 5.0
    wht = np.full((1, 64, 64), 4.0, dtype=np.float32)
    meta = band_optical_meta("f770w", pix_arcsec=0.09, sigma_med=0.5, is_wide=True)
    base_sample = {
        "flux": torch.from_numpy(flux),
        "wht": torch.from_numpy(wht),
        "m_opt": torch.from_numpy(meta[None, :]),
        "stream_id": torch.tensor([2], dtype=torch.long),
        "band_slot": torch.tensor([0], dtype=torch.long),
    }
    err_legacy = float(vars(stage_e34)["_band_photometry"](base_sample)[-1, 1])
    err_minerva = float(
        vars(stage_e34)["_band_photometry"]({
            **base_sample,
            "src_pix_arcsec": torch.tensor([0.08], dtype=torch.float32),
        })[-1, 1]
    )
    # Noise scales give 1.369048, and the wider 0.08" PSF kernel multiplies by 0.9487.
    assert np.isclose(err_legacy / err_minerva, 1.298765, rtol=1e-3)
    assert np.isclose(harmonize_mod.drizzle_noise_scale(0.05, 0.04, pixfrac=0.8), 1.5)
    assert harmonize_mod.drizzle_noise_scale(0.031, 0.04) > 1.2
    assert harmonize_mod.shared_pixel_scale(1.0) == 1.0
    assert np.isclose(
        harmonize_mod.shared_pixel_scale(0.03 / float(np.float32(0.02))),
        1.2,
        rtol=1e-6,
    )

    # Round-trip src_pix_arcsec through _serialize_sample_npz and unpack_sample_dict.
    raw = vars(harvest_mod)["_serialize_sample_npz"](
        "s0",
        ra=1.0,
        dec=2.0,
        bands=[
            {
                "stream_id": 2,
                "band_slot": 0,
                "m_opt": meta,
                "packed": np.frombuffer(
                    pack_sanitized_pair(flux[0], wht[0]), dtype=np.uint8
                ),
                "src_pix_arcsec": 0.08,
            }
        ],
    )
    unpacked = harvest_mod.unpack_sample_dict(raw, d4_k=0)
    assert np.isclose(float(unpacked["src_pix_arcsec"][0]), 0.08)

    # --omni-init returns None pretrain_loss instead of misleading 0.0.
    omni = OmniSpectraEncoder(SPECTRAL_PRESETS["tiny"])
    ckpt = tmp_path / "omni.pt"
    torch.save({"spectral_preset": "tiny", "omni": omni.state_dict()}, ckpt)
    _, pre_loss = vars(stage_e2)["_load_or_pretrain_omni"](
        SimpleNamespace(omni_init=ckpt, spectral_preset="tiny"),
        [],
        torch.device("cpu"),
    )
    assert pre_loss is None


def test_wave_m19_effective_fwhm() -> None:
    """Verify drizzle-broadened mosaic PSF matches COSMOS-Web and stays in-beam."""
    assert effective_mosaic_fwhm_arcsec(BAND_REGISTRY["f115w"], 0.03) == pytest.approx(
        0.0558, abs=1e-3
    )
    assert effective_mosaic_fwhm_arcsec(BAND_REGISTRY["f444w"], 0.03) == pytest.approx(
        0.1564, abs=1e-3
    )
    # Broadest core (F480M at 0.04") and wide (F770W at 0.08") stay inside their beams.
    assert (
        effective_mosaic_fwhm_arcsec(BAND_REGISTRY["f480m"], 0.04) / 0.03
        < stage_e34.MORPH_FWHM_PX
    )
    assert (
        effective_mosaic_fwhm_arcsec(BAND_REGISTRY["f770w"], 0.08) / 0.09
        < stage_e34.WIDE_BEAM_PX
    )


def test_wave_m19_heii_lya_guard() -> None:
    """Verify low-z H-alpha and line-free dropouts are rejected while keeping He II."""
    bands = ("f090w", "f115w", "f150w", "f162m", "f182m", "f200w", "f277w", "f444w")
    lam, dlam = _band_lam_dlam(bands)
    fluxes = np.array([
        [25.0, 26.0, 27.0, 55.0, 28.0, 28.0, 29.0, 30.0],  # z=1.5 H-alpha + blue cont
        [0.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0],  # z=8 line-free Ly-a dropout
        [0.0, 0.0, 12.0, 12.0, 55.0, 12.0, 11.0, 10.0],  # z=10 Pop III He II 1640
    ])
    bf = analytical_sed_bayes_factors(
        fluxes, np.ones_like(fluxes), lam_um=lam, dlam_um=dlam
    )
    assert float(bf["pop3_heii"][0]) < 0.0
    assert float(bf["pop3_heii"][1]) < 0.0
    assert float(bf["pop3_heii"][2]) > 5.0


def test_wave_m19_flag_artifact_and_blind_cap(tmp_path: Path) -> None:
    """Verify --blind-all default cap and flag_artifact screening."""
    parsed = vars(harvest_mod)["_parse_harvest_args"]([
        "--local-dir",
        str(tmp_path),
        "--blind-all",
    ])
    assert parsed.max_sources_per_field == 0

    csv_p = tmp_path / "cat.csv"
    csv_p.write_text(
        "ra,dec,flag_artifact\n34.4,-5.2,0\n34.5,-5.2,1\n34.6,-5.2,0\n",
        encoding="utf-8",
    )
    ra_c, dec_c = vars(harvest_mod)["_load_local_coords"](
        csv_p, {}, max_sources=0, seed=0
    )
    assert ra_c.tolist() == [34.4, 34.6]
    assert dec_c.tolist() == [-5.2, -5.2]
    fits_p = tmp_path / "cat.fits"
    fits.BinTableHDU.from_columns([
        fits.Column(name="ra", format="D", array=np.array([34.4, 34.5])),
        fits.Column(name="dec", format="D", array=np.array([-5.2, -5.2])),
        fits.Column(name="flag_artifact", format="K", array=np.array([0, 1])),
    ]).writeto(fits_p)
    ra_f, _ = vars(harvest_mod)["_read_phot_catalog"](fits_p, max_sources=0, seed=0)
    assert ra_f.tolist() == [34.4]


def test_wave_m19_blind_guard_and_manifest_merge(tmp_path: Path) -> None:
    """Verify blind manifest training refusal and multi-field manifest merge."""
    out_dir = tmp_path / "merged_out"
    for field_idx, field_name in enumerate(("minerva_uds", "minerva_egs")):
        fdir = tmp_path / field_name
        fdir.mkdir()
        for band in ("f090w", "f444w"):
            s_p, w_p = _write_synth_fits_pair(
                tmp_path, band, ra0=34.4 + field_idx, dec0=-5.2
            )
            s_p.replace(fdir / f"{field_name}-{band}_drc_sci.fits")
            w_p.replace(fdir / f"{field_name}-{band}_drc_wht.fits")
        c_p = fdir / "coords.csv"
        ra0 = 34.4 + field_idx
        c_p.write_text(
            f"ra,dec,flag_artifact\n{ra0},-5.2,0\n{ra0 + 0.01},-5.2,1\n",
            encoding="utf-8",
        )
        assert (
            harvest_mod.main([
                "--local-dir",
                str(fdir),
                "--local-field",
                field_name,
                "--coords",
                str(c_p),
                "--blind-all",
                "--out-dir",
                str(out_dir),
            ])
            == 0
        )
    man_p = out_dir / "blind_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    assert man["blind"] is True
    assert len(man["train"]) == 2
    assert any("minerva_uds_blind_" in u for u in man["train"])
    assert any("minerva_egs_blind_" in u for u in man["train"])
    with pytest.raises(RuntimeError, match="blind manifest"):
        next(iter_packed_shard_batches(man_p, fifo_dir=tmp_path / "fifo", batch_size=1))
    # Legacy blind manifest without "blind": true must still be refused by filename.
    leg_p = out_dir / "legacy_blind.json"
    leg_p.write_text(json.dumps({"train": man["train"], "val": []}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="blind manifest"):
        next(
            iter_packed_shard_batches(leg_p, fifo_dir=tmp_path / "fifo2", batch_size=1)
        )


def test_wave_m19_manifest_merge_preserves_digests_and_rejects_corrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify remote shard_sha256 entries survive merge and corrupt JSON fails."""
    bad_m = tmp_path / "bad.json"
    bad_m.write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        vars(harvest_mod)["_load_existing_manifest"](bad_m)

    seed_m = tmp_path / "rem_m.json"
    seed_m.write_text(
        json.dumps({
            "train": ["https://x/other_train_0000.tar"],
            "val": [],
            "shard_sha256": {"other_train_0000.tar": "abc123"},
        }),
        encoding="utf-8",
    )
    base, digs = vars(harvest_mod)["_load_existing_manifest"](seed_m)
    merged = vars(harvest_mod)["_merge_field_shards"](
        base, field_name="f2", new_shards={"train": [], "val": []}, is_blind=False
    )
    out_m = write_shard_manifest(
        tmp_path, merged, filename="rem_out.json", digests=digs
    )
    assert (
        json.loads(out_m.read_text(encoding="utf-8"))["shard_sha256"][
            "other_train_0000.tar"
        ]
        == "abc123"
    )
    # Empty DJA --blind rerun must still raise SystemExit even with prior blind shards.
    empty_dir = tmp_path / "empty_blind_out"
    write_shard_manifest(
        empty_dir,
        {"train": ["file:///prior_blind_0000.tar"], "val": []},
        filename="blind_manifest.json",
        blind=True,
    )

    monkeypatch.setattr(
        harvest_mod,
        "fetch_dja_v7_index",
        lambda: {"f0": harvest_mod.DjaFieldAssets(field="f0", bands={}, phot_url=None)},
    )
    monkeypatch.setattr(
        harvest_mod, "harvest_dja_field", _returns({"train": [], "val": []})
    )
    with pytest.raises(SystemExit, match="No blind-cone shards"):
        harvest_mod.main(["--fields", "f0", "--blind", "--out-dir", str(empty_dir)])


def test_wave_m19_arc_mask_and_chunked_cohort() -> None:
    """Verify round-neighbour arc masking and chunked cohort OOD parity."""
    y, x = np.mgrid[:64, :64]
    star = 60.0 * np.exp(-0.5 * ((y - 32.0) ** 2 + (x - 54.0) ** 2) / 1.2**2)
    gal = 60.0 * np.exp(-0.5 * ((y - 32.0) ** 2 + (x - 54.0) ** 2) / 2.0**2)
    deflector = 20.0 * np.exp(-0.5 * ((y - 32.0) ** 2 + (x - 32.0) ** 2) / 2.0**2)
    arc = deflector + np.sum(
        [
            15.0 * np.exp(-0.5 * ((y - (32.0 + dy)) ** 2 + (x - 54.0) ** 2) / 1.0**2)
            for dy in np.linspace(-6.0, 6.0, 13)
        ],
        axis=0,
    )
    base_meta = {
        "wht": torch.ones((1, 64, 64), dtype=torch.float32),
        "stream_id": torch.tensor([0], dtype=torch.long),
        "m_opt": torch.tensor(
            [[0.0, 0.0, math.log(2.5), 0.0, 0.0, 0.0]], dtype=torch.float32
        ),
    }
    for round_src in (star, gal):
        assert (
            float(
                vars(stage_e34)["_quick_e3c_max_scores"]({
                    **base_meta,
                    "flux": torch.from_numpy(round_src[None].astype(np.float32)),
                })[1]
            )
            < 4.0
        )
    assert (
        float(
            vars(stage_e34)["_quick_e3c_max_scores"]({
                **base_meta,
                "flux": torch.from_numpy(arc[None].astype(np.float32)),
            })[1]
        )
        > 50.0
    )

    rng = np.random.default_rng(77)
    ref_m = replace(
        _ref_meta(80, u_obs=rng.normal(size=(80, 4)), ra=rng.uniform(10.0, 20.0, 80)),
        dec_deg=rng.uniform(-5.0, 5.0, 80),
        field_ids=np.arange(80, dtype=np.intp) % 4,
    )
    q_m = replace(
        _ref_meta(
            11,
            u_obs=rng.normal(size=(11, 4)),
            ra=rng.uniform(40.0, 50.0, 11),
            query=True,
        ),
        dec_deg=rng.uniform(-5.0, 5.0, 11),
        field_ids=np.full(11, 99, dtype=np.intp),
        program_masks=np.full(11, np.uint64(1 << 4), dtype=np.uint64),
    )
    z_q = rng.normal(size=(11, 8)).astype(np.float32)
    idx = DeconfoundedReferenceIndex(rng.normal(size=(80, 8)).astype(np.float32), ref_m)
    assert np.allclose(
        idx.query_cohort_ood(z_q, q_m, cohort=30, k=5, chunk_size=100),
        idx.query_cohort_ood(z_q, q_m, cohort=30, k=5, chunk_size=3),
        equal_nan=True,
    )


def _brute_cohort_pool(
    idx: DeconfoundedReferenceIndex,
    q_geom: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int, np.uint64],
    *,
    cohort: int,
    cap: int,
) -> list[int]:
    uq_row, xyz_row, q_field, q_prog = q_geom
    dists = np.linalg.norm(idx.u_std - uq_row[None, :], axis=1)
    clean = (
        (np.linalg.norm(idx.xyz_ref - xyz_row[None, :], axis=1) > idx.cone_chord)
        & (idx.field_ids != q_field)
        & ((idx.program_masks & q_prog) == np.uint64(0))
    )
    counts: dict[int, int] = {}
    want: list[int] = []
    for g in np.lexsort((np.arange(len(dists)), dists)).tolist():
        if not clean[g]:
            continue
        pm = int(idx.program_masks[g])
        if counts.get(pm, 0) < cap:
            counts[pm] = counts.get(pm, 0) + 1
            want.append(g)
            if len(want) == cohort:
                break
    return want


def test_wave_m21_per_prog_cohort_search() -> None:
    """Verify per-programme cohort search matches exact brute-force selection."""
    rng = np.random.default_rng(21)
    # 50 tight in-cone rows in prog 1 force _expand_prog. Another 55 distant + 5 clean
    # rows in multi-bit prog 3 hit the cutoff skip and bitwise mask exclusion.
    ref_m = replace(
        _ref_meta(
            400,
            u_obs=np.vstack([
                rng.normal(0.0, 0.001, (50, 4)),
                rng.normal(0.3, 0.05, (250, 4)),
                rng.normal(0.5, 0.05, (40, 4)),
                rng.normal(10.0, 0.01, (60, 4)),
            ]),
            ra=np.concatenate([
                np.full(50, 50.0),
                rng.uniform(10.0, 20.0, 290),
                np.full(55, 50.0),
                rng.uniform(10.0, 20.0, 5),
            ]),
        ),
        dec_deg=np.concatenate([
            np.full(50, 0.0),
            rng.uniform(-5.0, 5.0, 290),
            np.full(55, 0.0),
            rng.uniform(-5.0, 5.0, 5),
        ]),
        field_ids=np.arange(400, dtype=np.intp),
        program_masks=np.array(
            [np.uint64(1)] * 300
            + [np.uint64(2)] * 20
            + [np.uint64(4)] * 20
            + [np.uint64(3)] * 60,
            dtype=np.uint64,
        ),
    )
    q_m = replace(
        _ref_meta(2, u_obs=np.zeros((2, 4)), ra=np.array([50.0, 51.0]), query=True),
        field_ids=np.array([999, 305], dtype=np.intp),
        program_masks=np.array([np.uint64(8), np.uint64(1)], dtype=np.uint64),
    )
    idx = DeconfoundedReferenceIndex(
        rng.normal(size=(400, 8)).astype(np.float32), ref_m
    )
    xyz_q, q_f, q_p, uq_s, batches = vars(DeconfoundedReferenceIndex)[
        "_batch_prog_neighbors"
    ](idx, q_m, cap=20, sl=slice(0, 2))
    for qi in range(2):
        geom = (uq_s[qi], xyz_q[qi], int(q_f[qi]), q_p[qi])
        got_pool = vars(DeconfoundedReferenceIndex)["_merge_prog_pool"](
            idx, qi, batches, geom, cohort=40
        )[0]
        assert sorted(got_pool.tolist()) == sorted(
            _brute_cohort_pool(idx, geom, cohort=40, cap=20)
        )
    scores = idx.query_cohort_ood(
        rng.normal(size=(2, 8)).astype(np.float32), q_m, cohort=40, k=5
    )
    assert np.isfinite(scores).all()


def test_wave_m21_guards_and_seed_resume(tmp_path: Path) -> None:
    """Verify manifest conflict, autopilot gate SHA, and seed resume guards."""
    with pytest.raises(SystemExit, match="not both"):
        vars(cloud_mod)["_resolve_shard_manifest"](tmp_path / "m.json", "u/r")

    gate_job = {"id": "stage0_smoke", "cmd": ["python", "-m", "cloud", "stage0"]}
    done = {"stage0_smoke": {"git_sha": "aaaa111"}}
    hw = {"cuda_available": False, "vram_gb": 0.0}
    assert not vars(autopilot_mod)["_job_eligible"](
        gate_job, completed=done, hw=hw, current_sha="aaaa111"
    )
    assert vars(autopilot_mod)["_job_eligible"](
        gate_job, completed=done, hw=hw, current_sha="bbbb222"
    )

    seed_dir = tmp_path / "score_s0"
    seed_dir.mkdir()
    prov = {"backbone_sha256": "bb0", "strict_blind": False, "ref_overlap_dropped": 0}
    (seed_dir / "blind_discovery_report.json").write_text(
        json.dumps(prov), encoding="utf-8"
    )
    np.savez(
        seed_dir / "blind_scores.npz",
        sample_id=np.array(["s0", "s1"]),
        components=np.ones((2, 7)),
        rho_art=np.zeros(2),
        quarantine=np.zeros(2, dtype=bool),
        cache_version=np.int64(stage_e34.CACHE_VERSION),
    )
    got = vars(lw_mod)["_try_resume_seed_scores"](
        seed_dir, want_prov=prov, ids=["s0", "s1"]
    )
    assert got is not None
    assert got["components"].shape == (2, 7)
    assert (
        vars(lw_mod)["_try_resume_seed_scores"](
            seed_dir, want_prov={**prov, "backbone_sha256": "other"}, ids=["s0", "s1"]
        )
        is None
    )
    # Truncate a real compressed archive to exercise BadZipFile / EOF / zlib handling.
    np.savez_compressed(
        seed_dir / "blind_scores.npz",
        sample_id=np.array(["s0", "s1"]),
        components=np.ones((2, 7)),
    )
    raw_npz = (seed_dir / "blind_scores.npz").read_bytes()
    (seed_dir / "blind_scores.npz").write_bytes(raw_npz[: len(raw_npz) // 2])
    assert (
        vars(lw_mod)["_try_resume_seed_scores"](
            seed_dir, want_prov=prov, ids=["s0", "s1"]
        )
        is None
    )

    kept_ref, dropped = vars(stage_e34)["_filter_ref_overlap"](
        _blind_archive(3, seed=0), _blind_archive(1, seed=1)
    )
    assert dropped == 2
    assert kept_ref.sample_ids == ["b2"]


def test_wave_m21_ensemble_view_run_and_nan_redshifts(tmp_path: Path) -> None:
    """Verify view_run ensemble listing and NaN redshift filtering."""
    _write_ensemble_dir(tmp_path)
    df = vars(view_run)["_listing"](tmp_path)
    assert df["id"].tolist() == ["f_0", "f_1"]
    assert df["score"].iloc[0] == pytest.approx(8.5)
    assert bool(df["flagged"].iloc[1]) is True
    assert "ensemble combined score" in str(df["description"].iloc[0])

    z_csv = tmp_path / "z.csv"
    z_csv.write_text("ra,dec,z_phot\n,2.0,5.0\n150.0,2.0,6.2\n", encoding="utf-8")
    zs = vars(view_run)["_redshifts"](df, z_csv)
    assert float(zs[0]) == pytest.approx(6.2)
    assert np.isnan(float(zs[1]))


def test_wave_m22_band_tie_and_verdict_sky_rerun(tmp_path: Path) -> None:
    """Verify F2550W/F2550WR tie-break and verdict sky persistence across reruns."""
    lam_2550 = math.log(25.365 / 2.0)
    slots = harvest_mod.BAND_SLOT_MAP
    sample = {
        "m_opt": torch.tensor([[lam_2550, 0, 0, 0, 0, 0], [lam_2550, 0, 0, 0, 0, 0]]),
        "stream_id": torch.tensor([0, 0]),
        "band_slot": torch.tensor([slots["f2550w"], slots["f2550wr"]]),
    }
    rows = vars(view_run)["_band_rows"](sample)
    assert rows == {"f2550w": 0, "f2550wr": 1}

    # Verdicted a_0 drops out in run 2, then returns at the same position in run 3.
    (tmp_path / "verdicts.csv").write_text(
        "key,verdict,star,note,updated\na_0,interesting,0,,2026-01-01T00:00:00Z\n",
        encoding="utf-8",
    )
    pd.DataFrame([{"id": "a_0", "ra": 150.0, "dec": 2.0}]).to_csv(
        tmp_path / "rank.csv", index=False
    )
    run2 = pd.DataFrame([{"id": "a_1", "ra": 150.1, "dec": 2.1}])
    kept = vars(view_run)["_check_verdicts"](tmp_path, run2)
    assert kept == {"a_0": (150.0, 2.0)}
    (tmp_path / "verdict_sky.json").write_text(
        json.dumps({"a_0": [150.0, 2.0]}), encoding="utf-8"
    )
    run2.to_csv(tmp_path / "rank.csv", index=False)
    run3_same = pd.DataFrame([{"id": "a_0", "ra": 150.0, "dec": 2.0}])
    assert vars(view_run)["_check_verdicts"](tmp_path, run3_same) == {
        "a_0": (150.0, 2.0)
    }
    run3_moved = pd.DataFrame([{"id": "a_0", "ra": 150.01, "dec": 2.0}])
    with pytest.raises(SystemExit, match="would shift"):
        vars(view_run)["_check_verdicts"](tmp_path, run3_moved)
    (tmp_path / "verdict_sky.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(SystemExit, match="Cannot read"):
        vars(view_run)["_load_verdict_sky"](tmp_path)


def _setup_m22_view_dir(tmp_path: Path) -> tuple[Path, Path]:
    fld = tmp_path / "fields" / "f1"
    fld.mkdir(parents=True)
    wcs = {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": 32.0,
        "CRPIX2": 32.0,
        "CRVAL1": 150.0,
        "CRVAL2": 2.0,
        "CD1_1": -1e-5,
        "CD1_2": 0.0,
        "CD2_1": 0.0,
        "CD2_2": 1e-5,
    }
    (fld / "field.json").write_text(
        json.dumps({
            "shape": [64, 64],
            "filters": [],
            "pixel_scale_arcsec": 0.03,
            "wcs": wcs,
        }),
        encoding="utf-8",
    )
    Image.new("RGB", (64, 64), (0, 0, 0)).save(fld / "field.png")
    pd.DataFrame([{"label": 0, "ra": 150.0, "dec": 2.0}]).to_csv(
        fld / "compact.csv", index=False
    )
    np.save(
        tmp_path / "compact_stamps.npy", np.full((1, 16, 16, 3), 200, dtype=np.uint8)
    )
    listing = tmp_path / "rank.csv"
    pd.DataFrame([
        {
            "id": "f1:0",
            "field": "f1",
            "ra": 150.0,
            "dec": 2.0,
            "half": 1.0,
            "x0": 0,
            "y0": 0,
            "size": 16,
            "tile": 0,
        }
    ]).to_csv(listing, index=False)
    return fld, listing


def test_wave_m22_bundle_stale_reason_and_blank_social_card(tmp_path: Path) -> None:
    """Verify stale field detection on save and blank-preview social card fallback."""
    fld, listing = _setup_m22_view_dir(tmp_path)
    cfg = Config(name="demo", out=tmp_path, pattern="{field}_{band}.fits")
    with closing(ObjectBundle(cfg, listing, writable=True)) as bundle:
        assert bundle.stale_reason("f1:0") is None
        card = tmp_path / "social.png"
        vars(view_mod)["_social_card"](bundle, card)
        with Image.open(card) as im:
            assert im.size == (1200, 630)
            assert int(np.asarray(im).max()) > 100
        (fld / REDO_MARKER).touch()
        assert "restart view" in (bundle.stale_reason("f1:0") or "")
        (fld / REDO_MARKER).unlink()
        (fld / "compact.csv").write_text(
            "label,ra,dec\n0,150.0,2.0\n#chg\n", encoding="utf-8"
        )
        assert bundle.stale_reason("f1:0") is not None
    # Tier B folder (no per-field catalogues) detects listing edits on disk.
    (fld / "compact.csv").unlink()
    with closing(ObjectBundle(cfg, listing, writable=True)) as bundle2:
        assert bundle2.stale_reason("f1:0") is None
        listing.write_text(listing.read_text("utf-8") + "\n", encoding="utf-8")
        assert bundle2.stale_reason("f1:0") is not None


def test_wave_m23_empty_core_miri_and_strata() -> None:
    """Verify 20-band 1-band dropout, NIRCam-dark MIRI rescue, and 4-bit strata."""
    rng = np.random.default_rng(23)
    y, x = np.mgrid[:64, :64]
    r = np.hypot(y - 31.5, x - 31.5)
    # A 10-sigma 1-band source in a 20-band mosaic must not score as empty sky,
    # while correlated drizzled blank sky across 16 bands still scores high.
    flux20 = rng.normal(0.0, 1.0, (20, 64, 64))
    flux20[0] += 10.0 * np.exp(-0.5 * (r / 1.5) ** 2)
    assert vars(stage_e34)["_spike_anisotropy"](flux20, np.ones_like(flux20), 2.0) < 0.1
    corr_sky = gaussian_filter(
        rng.normal(0.0, 1.0, (16, 64, 64)), sigma=(0.0, 0.8, 0.8)
    )
    corr_sky /= np.std(corr_sky, axis=(1, 2), keepdims=True)
    assert (
        vars(stage_e34)["_spike_anisotropy"](corr_sky, np.ones_like(corr_sky), 2.0)
        > 0.75
    )
    # A NIRCam-dark, MIRI-bright source is rescued by the extra_bands empty-core check.
    dark_nc = rng.normal(0.0, 1.0, (4, 64, 64))
    bright_miri = rng.normal(0.0, 1.0, (1, 64, 64))
    bright_miri[0] += 12.0 * np.exp(-0.5 * (r / 1.5) ** 2)
    assert (
        vars(stage_e34)["_spike_anisotropy"](dark_nc, np.ones_like(dark_nc), 2.0) > 0.8
    )
    assert (
        vars(stage_e34)["_spike_anisotropy"](
            dark_nc,
            np.ones_like(dark_nc),
            2.0,
            extra_bands=(bright_miri, np.ones_like(bright_miri)),
        )
        < 0.1
    )
    # F444W upper-limit MIRI colour applies on blind rows only.
    phot = np.full((2, 26, 2), np.nan, dtype=np.float32)
    phot[:, -2:, 0] = [[0.0, 2.0], [1.0, 0.1]]
    phot[:, -2:, 1] = 0.1
    arch = replace(_blind_archive(2, seed=0), band_phot=phot)
    assert np.isnan(vars(stage_e34)["_miri_pair_colour"](arch, -2, -1)).all()
    lim = vars(stage_e34)["_miri_pair_colour"](arch, -2, -1, allow_f444w_limit=True)
    assert lim[0] == pytest.approx(math.log(2.0 / 0.3), rel=1e-4)
    assert np.isnan(lim[1])
    # 4-bit coverage strata distinguish medium-band and MIRI coverage.
    u = np.zeros((2, 11), dtype=np.float64)
    u[1, 8], u[1, 9] = 6.0, 1.0
    assert vars(stage_e34)["_coverage_strata"](
        replace(_blind_archive(2, seed=1), u_obs=u)
    ).tolist() == [0, 3]


def test_wave_m23_lane_diversity_ref_guard_and_queue_id_check(tmp_path: Path) -> None:
    """Verify group caps, ref-overlap minimum guard, and queue sample_id check."""
    n = 40
    # Group 0 dominates top scores. Group caps must pull group 1 into exploit/disagree.
    groups = np.array([0] * 30 + [1] * 10, dtype=np.intp)
    scores = np.concatenate([np.linspace(100.0, 71.0, 30), np.linspace(50.0, 41.0, 10)])
    q = split_budget_queue(
        scores,
        scores,
        scores,
        np.eye(n, dtype=np.float32),
        total=20,
        group_ids=groups,
    )
    for lane in ("exploit", "disagree"):
        lane_g = groups[q.loc[q["lane"] == lane, "index"].to_numpy()]
        assert (lane_g == 1).any()

    # Dropping 2 non-blind surveys down to 1 (while keeping >=200 rows) raises.
    ref_big = replace(
        _blind_archive(250, seed=0),
        field_names=["uds-1"] * 30 + ["jades-1"] * 220,
        ra_deg=np.concatenate([np.full(30, 150.0), np.full(220, 160.0)]),
    )
    bl_hit = replace(
        _blind_archive(1, seed=1), field_names=["minerva-1"], ra_deg=np.array([150.0])
    )
    with pytest.raises(RuntimeError, match="survey"):
        vars(stage_e34)["_filter_ref_overlap"](ref_big, bl_hit)

    # view_run refuses mismatched sample_id between ensemble_queue.csv and npz.
    _write_ensemble_dir(
        tmp_path,
        queue_csv=(
            "index,lane,score,rank,sample_id,ra,dec\n"
            "0,explore,8.5,1,WRONG_ID,150.0,2.0\n"
        ),
    )
    with pytest.raises(SystemExit, match="does not match"):
        vars(view_run)["_listing"](tmp_path)


def test_wave_m25_crowded_sw_empty_core_and_helpers(tmp_path: Path) -> None:
    """Verify DoG empty-core scoring on crowded SW stamps and shared helper paths."""
    empty_fn = vars(stage_e34)["_min_band_empty_score"]
    rng = np.random.default_rng(25)
    y, x = np.mgrid[:64, :64]
    r = np.hypot(y - 31.5, x - 31.5)
    valid = np.ones((2, 64, 64), dtype=np.bool_)
    nbr_wing = 200.0 * np.exp(-np.hypot(y - 60.0, x - 60.0) / 12.0)[None]
    crowded_src = (
        rng.normal(0.0, 1.0, (2, 64, 64))
        + nbr_wing
        + 10.0 * np.exp(-0.5 * (r / 1.5) ** 2)[None]
    )
    assert empty_fn(crowded_src, valid) < 0.1
    assert empty_fn(rng.normal(0.0, 1.0, (2, 64, 64)) + nbr_wing, valid) > 0.75
    nbr_mid = 20.0 * np.exp(-np.hypot(y - 60.0, x - 31.5) / 6.0)[None]
    assert empty_fn(rng.normal(0.0, 1.0, (2, 64, 64)) + nbr_mid, valid) > 0.75
    ext = rng.normal(0.0, 1.0, (2, 64, 64)) + 5.0 * np.exp(-0.5 * (r / 10.0) ** 2)[None]
    assert empty_fn(ext, valid) < 0.1
    with cloud_mod.bf16_autocast(torch.device("cpu")):
        assert (torch.ones(1, 1) @ torch.ones(1, 1)).dtype == torch.float32
    sample = tmp_path / "payload.bin"
    sample.write_bytes(b"jwst-peculiar")
    assert vars(cut_mod)["_file_digest"](sample) == cloud_mod.file_sha256(sample)


def test_wave_m26_medium_band_count_iter_tar_and_provenance(tmp_path: Path) -> None:
    """Verify core-only medium-band counting, iter_tar_npz, and provenance_json."""
    # Two LW medium bands each present in core (stream 1) and wide (stream 2)
    # must count as 2 distinct filters and 2 medium bands, not 4.
    med_meta = np.stack([
        band_optical_meta(b, pix_arcsec=pix, sigma_med=1.0, is_wide=wide)
        for pix, wide in ((0.03, False), (0.09, True))
        for b in ("f300m", "f410m")
    ])
    samp = {
        "flux": torch.zeros((4, 64, 64), dtype=torch.float32),
        "wht": torch.ones((4, 64, 64), dtype=torch.float32),
        "m_opt": torch.from_numpy(med_meta),
        "stream_id": torch.tensor([1, 1, 2, 2]),
    }
    u, _ = vars(stage_e34)["_sample_u_obs_and_phot"](samp)
    assert u[7] == pytest.approx(2.0)
    assert u[8] == pytest.approx(2.0)
    # Confirm the 3-vs-4 medium-band stratum boundary.
    u_bound = np.zeros((2, 11), dtype=np.float64)
    u_bound[:, 8] = [3.0, 4.0]
    assert vars(stage_e34)["_coverage_strata"](
        replace(_blind_archive(2, seed=0), u_obs=u_bound)
    ).tolist() == [0, 2]

    # iter_tar_npz skips non-npz members and honours keep=.
    tar_p = tmp_path / "mini.tar"
    with tarfile.open(tar_p, "w") as tf:
        for name, body in (("a.npz", b"A"), ("skip.txt", b"X"), ("b.npz", b"B")):
            info = tarfile.TarInfo(name=name)
            info.size = len(body)
            tf.addfile(info, io.BytesIO(body))
    assert list(harvest_mod.iter_tar_npz(tar_p, keep=lambda n: n == "b.npz")) == [
        ("b.npz", b"B")
    ]

    # provenance_json and CACHE_VERSION are persisted to blind_scores.npz.
    arch = _blind_archive(2, seed=0)
    scores = _stub_blind_scores(2, combined=np.array([2.0, 1.0]))
    vars(stage_e34)["_write_blind_outputs"](
        tmp_path,
        arch,
        scores=scores,
        summary={"git_sha": "abc", "unet_sha256s": ["u1"], "ref_overlap_dropped": 3},
        gold_catalog_path=None,
    )
    with np.load(tmp_path / "blind_scores.npz", allow_pickle=False) as z:
        assert int(z["cache_version"]) == stage_e34.CACHE_VERSION
        assert int(z["ref_overlap_dropped"]) == 3
        prov = json.loads(str(z["provenance_json"]))
        assert prov["unet_sha256s"] == ["u1"]


def test_wave_m27_chrom_peak_gate_and_lyman_sed() -> None:
    """Verify peak-gated s_chrom and Lyman-break LRD and null SED scoring."""
    assert vars(ceil_mod)["_check_achromatic_chrom"](np.random.default_rng(7)) < 3.5
    bands = ("f090w", "f115w", "f150w", "f200w", "f277w", "f356w", "f410m", "f444w")
    lam, dlam = _band_lam_dlam(bands)
    # Build the z = 7.5 LRD directly with an IGM Lyman-alpha break so the test
    # does not reuse _lrd_vshape_template itself.
    rest = lam / 8.5
    raw_v = np.where(rest < 0.3646, (rest / 0.3646) ** (-0.3), (rest / 0.3646) ** 2.2)
    lrd_z75 = np.where(lam < 0.1216 * 8.5, 1e-3, raw_v)
    lrd_z75 = 20.0 * lrd_z75 / np.sqrt(np.mean(lrd_z75**2))
    gal_z9 = np.where(lam < 0.1216 * 10.0, 1e-3, 1.0) * 20.0
    drop_z12 = vars(spectral_mod)["_dropout_template"](lam, 12.0) * 20.0
    bf = analytical_sed_bayes_factors(
        np.vstack([lrd_z75, gal_z9, drop_z12]),
        np.ones((3, len(bands))),
        lam_um=lam,
        dlam_um=dlam,
    )
    assert float(bf["lrd"][0]) > 10.0
    assert float(bf["oiii"][1]) < 1.0
    assert float(bf["dropout_z10"][2]) > 10.0


def test_wave_m27_tension_dof_finite_guards_and_dpp_fill() -> None:
    """Verify Satterthwaite tension, finite NaN guards, and DPP backfill."""
    rng = np.random.default_rng(27)
    # Correlated colours (r = 0.5, as with a shared F444W anchor) must keep the
    # 1-colour tail rate near 1%, not over-flagged or crushed toward 0.
    cov = np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
    r3 = rng.multivariate_normal(np.zeros(3), cov, size=6000)
    r1 = r3.copy()
    r1[:, 1:] = np.nan
    wh = vars(manifold_mod)["_wh_chi2_z"]
    cut = float(np.quantile(wh(r3, corr=cov), 0.99))
    assert 0.004 < float(np.mean(wh(r1, corr=cov) > cut)) < 0.02

    splits = SplitManifest([(150.0, 2.0, 60.0)]).assign_splits(
        np.array([10.0, 10.1, np.nan]), np.ones(3), np.array([0, 1, 2]), val_tiles={1}
    )
    assert splits.tolist() == ["train", "val", "test_field"]

    bad_z = np.zeros((4, 8), dtype=np.float32)
    bad_z[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        DeconfoundedReferenceIndex(
            bad_z,
            replace(
                _ref_meta(4, ra=(10.0, 11.0)),
                field_ids=np.arange(4, dtype=np.intp),
                program_masks=np.ones(4, dtype=np.uint64),
            ),
        )

    groups = np.array([0] * 95 + [1] * 5, dtype=np.intp)
    picks = greedy_dpp(
        np.linspace(1.0, 100.0, 100),
        rng.normal(size=(100, 8)),
        k=40,
        group_ids=groups,
    )
    assert len(picks) == 40
    assert any(groups[i] == 1 for i in picks)


def test_wave_m30_cloud_permanent_sync_and_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify quota 400 fail-fast and Hub outage survival with a local checkpoint."""
    resp = SimpleNamespace(status_code=400, headers={}, request=None, text="quota")
    syncer = AtomicCheckpointSyncer(
        tmp_path / "perm",
        sync_fn=_raiser(
            HfHubHTTPError("Private storage limit reached", response=cast("Any", resp))
        ),
    )
    syncer.save_atomic(lambda p: torch.save({"step": 1}, p))
    with pytest.raises(HfHubHTTPError):
        syncer.save_atomic(lambda p: torch.save({"step": 2}, p))
    assert (
        torch.load(tmp_path / "perm" / "ckpt_latest.pt", weights_only=True)["step"] == 2
    )

    loc_dir, drv_dir = tmp_path / "loc_restore", tmp_path / "drv_restore"
    loc_dir.mkdir()
    drv_dir.mkdir()
    torch.save({"step": 10}, loc_dir / "ckpt_latest.pt")
    torch.save({"step": 25}, drv_dir / "ckpt_latest.pt")

    monkeypatch.setattr(
        "huggingface_hub.HfApi", _raiser(RuntimeError("connect timeout"))
    )
    vars(cloud_mod)["_restore_checkpoint_from_sync"](loc_dir, drv_dir, hf_repo="u/r")
    assert torch.load(loc_dir / "ckpt_latest.pt", weights_only=True)["step"] == 25


def test_wave_m30_cloud_step_guard_and_squash_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify upload refuses older local checkpoints and logs squash failures."""
    meta_file = tmp_path / "remote_step.json"
    meta_file.write_text('{"step": 100}', encoding="utf-8")
    local_ckpt = tmp_path / "ckpt_latest.pt"
    torch.save({"step": 50}, local_ckpt)
    commits: list[list[str]] = []
    _patch_hf_api(
        monkeypatch,
        download=_returns(str(meta_file)),
        commits=commits,
        super_squash_history=_raiser(RuntimeError("squash boom")),
    )
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        vars(cloud_mod)["_upload_to_hf"](local_ckpt, "u/r", set())
    assert not commits

    torch.save({"step": 120}, local_ckpt)
    vars(cloud_mod)["_upload_to_hf"](local_ckpt, "u/r", set())
    assert commits == [["ckpt_latest.pt", "ckpt_step.json"]]
    assert "super_squash_history failed" in capsys.readouterr().err


def test_wave_m32_autopilot_eligible_and_utf8(tmp_path: Path) -> None:
    """Verify force removal and non-UTF-8 child stdout decoding."""
    hw = {"cuda_available": True, "vram_gb": 24.0}
    job = {"id": "j1", "force": True, "cmd": ["-c", "print(1)"]}
    assert not vars(autopilot_mod)["_job_eligible"](
        job, completed={"j1": {"git_sha": "aaa"}}, hw=hw, current_sha="aaa"
    )
    rc, log_text, _ = vars(autopilot_mod)["_run_job_subprocess"](
        ["-c", "import sys; sys.stdout.buffer.write(b'ok\\xff\\n')"], cwd=tmp_path
    )
    assert rc == 0
    assert "\ufffd" in log_text


def test_wave_m32_autopilot_completion_and_wall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify completion merge with retry and remaining-time wall stop."""
    remote_state: dict[str, Any] = {"peer_job": {"git_sha": "bbb"}}
    attempts = {"n": 0}

    def _fake_dl(_repo: str, *, token: str | None) -> dict[str, Any]:
        del token
        return dict(remote_state)

    def _fake_up(_repo: str, _path: str, payload: bytes, *, token: str | None) -> bool:
        del token
        attempts["n"] += 1
        if attempts["n"] == 1:
            return False
        remote_state.clear()
        remote_state.update(json.loads(payload.decode("utf-8")))
        return True

    monkeypatch.setattr(autopilot_mod, "_download_completed_ids", _fake_dl)
    monkeypatch.setattr(autopilot_mod, "_upload_hf_bytes", _fake_up)
    completed: dict[str, Any] = {}
    cfg_ap = AutopilotConfig(repo_dir=tmp_path, hf_repo="u/r", work_dir=tmp_path / "ap")
    vars(autopilot_mod)["_record_completion"](
        cfg_ap,
        job_id="j1",
        sha="ccc",
        completed=completed,
        token="tok",  # noqa: S106 Dummy token for monkeypatched test.
    )
    assert attempts["n"] == 2
    assert set(completed) == set(remote_state) == {"peer_job", "j1"}

    repo = tmp_path / "qrepo"
    (repo / "colab" / "tierb").mkdir(parents=True)
    (repo / "colab" / "tierb" / "queue.json").write_text(
        '{"jobs": [{"id": "e3_job", "requires_gpu": false, '
        '"cmd": ["-m", "jwst_peculiar.tierb.stage_e34"]}]}',
        encoding="utf-8",
    )
    monkeypatch.setenv(autopilot_mod.SESSION_START_ENV, repr(time.time() - 39000.0))

    monkeypatch.setattr(
        autopilot_mod, "_hardware_summary", lambda: {"cuda_available": False}
    )
    monkeypatch.setattr(autopilot_mod, "_download_completed_ids", _returns({}))
    monkeypatch.setattr(autopilot_mod, "_publish_status", _returns(None))
    cfg_wall = AutopilotConfig(repo_dir=repo, hf_repo="", work_dir=tmp_path / "wall_ap")
    assert run_autopilot(cfg_wall, token="") == autopilot_mod.WALL_STOP_EXIT_CODE


def test_wave_m32_harvest_and_fwhm() -> None:
    """Verify DJA pupil filter parsing and effective morphology FWHM."""
    base = "https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/"
    html = (
        f'<a href="{base}f1-grizli-v7.2-f150w2-f162m_drc_sci.fits.gz">a</a>'
        f'<a href="{base}f1-grizli-v7.2-f150w2-f162m_drc_wht.fits.gz">b</a>'
        f'<a href="{base}f1-grizli-v7.2-f444w-f470n_drz_sci.fits.gz">c</a>'
        f'<a href="{base}f1-grizli-v7.2-f444w-f470n_drz_wht.fits.gz">d</a>'
        f'<a href="{base}f1-grizli-v7.2-f444w-clear_drz_sci.fits.gz">e</a>'
        f'<a href="{base}f1-grizli-v7.2-f444w-clear_drz_wht.fits.gz">f</a>'
    )
    parsed = parse_dja_v7_index(html)
    assert set(parsed["f1"].bands) == {"f162m", "f444w"}
    assert "f444w-clear" in parsed["f1"].bands["f444w"].sci_url

    assert stage_e34.CACHE_VERSION == 20
    m_f115w = band_optical_meta("f115w", pix_arcsec=0.03, sigma_med=0.5, is_wide=False)
    sample_eff = {
        "m_opt": torch.tensor([m_f115w], dtype=torch.float32),
        "stream_id": torch.tensor([0], dtype=torch.long),
        "src_pix_arcsec": torch.tensor([0.04], dtype=torch.float32),
    }
    eff_fwhm = vars(stage_e34)["_core_effective_fwhm_px"](
        sample_eff, np.array([0], dtype=np.intp)
    )
    assert float(eff_fwhm[0]) > math.exp(float(m_f115w[2]))


def test_wave_m32_readout_hash_and_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify readout_sha256 gallery validation and single-commit upload."""
    ro = FrozenInlineSpectralReadout(16, out_dim=8, num_layers=2)
    r_sha = spectral_mod.readout_sha256(ro.state_dict())
    gal_ok = tmp_path / "gal_ok.npz"
    gal_bad = tmp_path / "gal_bad.npz"
    np.savez(
        gal_ok, z_spec=np.ones((2, 8), dtype=np.float32), readout_sha256=np.array(r_sha)
    )
    np.savez(
        gal_bad,
        z_spec=np.ones((2, 8), dtype=np.float32),
        readout_sha256=np.array("0" * 64),
    )
    arch_r = replace(
        _blind_archive(4, seed=2),
        z_spec=np.ones((4, 8), dtype=np.float32),
        readout_sha256=r_sha,
    )
    ood, _ = vars(stage_e34)["_spectral_ood"](arch_r, gal_ok)
    assert np.isfinite(ood).all()
    with pytest.raises(ValueError, match="was built for readout"):
        vars(stage_e34)["_spectral_ood"](arch_r, gal_bad)

    commits: list[list[str]] = []
    _patch_hf_api(monkeypatch, commits=commits)
    monkeypatch.setenv("HF_TOKEN", "tok")
    cloud_mod.upload_hf_files("u/r", [gal_ok, gal_bad])
    assert commits == [["gal_ok.npz", "gal_bad.npz"]]


def test_wave_m32_stage_e2_corrupt_shard(tmp_path: Path) -> None:
    """Verify corrupt image shard skipping and abort threshold in Engine 2."""
    good_urls = _write_tar_shards(
        [("s0", _packed_sample(0, size=8, ra=60.0, dec=10.0))],
        out_dir=tmp_path / "e2_shards",
        prefix="good",
        samples_per_shard=1,
    )
    bad_tar = tmp_path / "e2_shards" / "bad.tar"
    bad_tar.write_bytes(b"not a valid tar archive")
    e2_manifest = write_shard_manifest(
        tmp_path / "e2_shards", {"train": [bad_tar.as_uri(), *good_urls], "val": []}
    )
    rec = replace(
        _spec_record("sp0"),
        sn50=10.0,
        lam_um=np.linspace(1.0, 5.0, 32, dtype=np.float32),
    )
    pairs = stage_e2.match_image_spec_pairs(
        e2_manifest, [rec], fifo_dir=tmp_path / "e2_fifo", split="train"
    )
    assert len(pairs) == 1
    bad_only = write_shard_manifest(
        tmp_path / "e2_bad", {"train": [bad_tar.as_uri()], "val": []}
    )
    with pytest.raises(RuntimeError, match="corrupt"):
        stage_e2.match_image_spec_pairs(
            bad_only, [rec], fifo_dir=tmp_path / "e2_fifo_bad", split="train"
        )


def test_wave_m32_completion_timestamp_and_fetch_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify newer remote markers win and failed downloads never overwrite peers."""
    cfg_ap = AutopilotConfig(repo_dir=tmp_path, hf_repo="u/r", work_dir=tmp_path / "ap")
    uploads: list[dict[str, Any]] = []
    dl_calls = {"n": 0}

    def _flaky_dl(_repo: str, *, token: str | None) -> dict[str, Any]:
        del token
        dl_calls["n"] += 1
        if dl_calls["n"] == 1:
            msg = "503 temporary"
            raise OSError(msg)
        return {
            "gate": {"git_sha": "new1", "completed_utc": "20261225T120000Z"},
            "peer": {"git_sha": "p1", "completed_utc": "20261225T113000Z"},
        }

    def _rec_up(_repo: str, _path: str, payload: bytes, *, token: str | None) -> bool:
        del token
        uploads.append(json.loads(payload.decode("utf-8")))
        return True

    monkeypatch.setattr(autopilot_mod, "_download_completed_ids", _flaky_dl)
    monkeypatch.setattr(autopilot_mod, "_upload_hf_bytes", _rec_up)
    completed: dict[str, Any] = {
        "gate": {"git_sha": "old1", "completed_utc": "20261225T110000Z"}
    }
    vars(autopilot_mod)["_record_completion"](
        cfg_ap,
        job_id="local_job",
        sha="loc1",
        completed=completed,
        token="tok",  # noqa: S106 Dummy token for monkeypatched test.
    )
    assert dl_calls["n"] == 2
    assert len(uploads) == 1
    assert uploads[0]["gate"]["git_sha"] == "new1"
    assert set(uploads[0]) == {"gate", "peer", "local_job"}

    uploads.clear()
    monkeypatch.setattr(
        autopilot_mod, "_download_completed_ids", _raiser(OSError("down"))
    )
    vars(autopilot_mod)["_record_completion"](
        cfg_ap,
        job_id="local_job_2",
        sha="loc2",
        completed=completed,
        token="tok",  # noqa: S106 Dummy token for monkeypatched test.
    )
    assert not uploads
    assert "local_job_2" in completed


def test_wave_m32_force_download_and_gallery_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify completed.json bypasses stale cache and path-only gallery check."""
    dl_kwargs: list[dict[str, object]] = []
    cached = tmp_path / "completed.json"
    cached.write_text('{"x": {"git_sha": "abc"}}', encoding="utf-8")

    def _cap_dl(**kw: object) -> str:
        dl_kwargs.append(dict(kw))
        return str(cached)

    _patch_hf_api(monkeypatch, download=_cap_dl)
    got = vars(autopilot_mod)["_download_completed_ids"](
        "u/r",
        token="tok",  # noqa: S106 Dummy token for monkeypatched test.
    )
    assert got == {"x": {"git_sha": "abc"}}
    assert len(dl_kwargs) == 1
    assert dl_kwargs[0].get("force_download") is True

    gal = tmp_path / "gal.npz"
    np.savez(gal, readout_sha256=np.array("a" * 64))
    verify = vars(stage_e34)["_verify_gallery_readout"]
    verify(gal, "a" * 64)
    with pytest.raises(ValueError, match="was built for readout"):
        verify(gal, "b" * 64)


def _sky_scatter_stds(
    gen_sky: Callable[[], npt.NDArray[np.float64]], *, n_trials: int
) -> list[tuple[float, float]]:
    stamps = [
        (gen_sky().astype(np.float32), np.ones((64, 64), dtype=np.float32))
        for _ in range(32)
    ]
    rk, _ = vars(stage_e34)["_stream_sky_autocorr"](stamps)
    out: list[tuple[float, float]] = []
    for fwhm in (1.7, 4.8):
        pt: list[float] = []
        arc: list[float] = []
        for _ in range(n_trials):
            img = gen_sky()[None, :, :]
            maps = whitened_localization_maps(
                img,
                np.zeros_like(img),
                np.ones_like(img),
                ctx=LocalizationContext(autocorr_9x9=rk, fwhm_px=np.array([fwhm])),
            )
            pt.extend(maps["s_pt"][0, 16:48, 16:48].ravel().tolist())
            arc.extend(maps["s_arc"][0, 16:48, 16:48].ravel().tolist())
        out.append((float(np.std(pt)), float(np.std(arc))))
    return out


def test_wave_m33_e3c_unit_scatter() -> None:
    """Verify SW and LW E3C unit scatter with tapered PSD and raw variance."""
    rng = np.random.default_rng(33)

    def _sky() -> npt.NDArray[np.float64]:
        s = gaussian_filter(rng.normal(0.0, 1.0, (64, 64)), 1.0)
        return np.asarray(s / s.std(), dtype=np.float64)

    for pt_std, _ in _sky_scatter_stds(_sky, n_trials=40):
        assert 0.92 <= pt_std <= 1.08


def test_wave_m33_large_scale_sky_scatter() -> None:
    """Verify edge-filled raw autocorr keeps s_pt and s_arc O(1) under strong bg."""
    rng = np.random.default_rng(34)

    def _bg_sky() -> npt.NDArray[np.float64]:
        bg = gaussian_filter(rng.normal(0.0, 1.0, (64, 64)), 6.0)
        lo = gaussian_filter(rng.normal(0.0, 1.0, (64, 64)), 1.0)
        sky = 0.8 * (bg / bg.std()) + 0.6 * (lo / lo.std())
        return np.asarray(sky / sky.std(), dtype=np.float64)

    for pt_std, arc_std in _sky_scatter_stds(_bg_sky, n_trials=25):
        assert 0.7 <= pt_std <= 1.3
        assert 0.7 <= arc_std <= 1.4


def test_wave_m33_sed_nulls_and_mapping() -> None:
    """Verify dropout and OIII nulls and MappingProxyType split assignment."""
    bands = ("f090w", "f115w", "f150w", "f200w", "f277w", "f356w", "f410m", "f444w")
    lam, dlam = _band_lam_dlam(bands)
    gal_z9 = np.where(lam < 0.1216 * 10.0, 1e-3, 1.0) * 20.0
    drop_z12 = vars(spectral_mod)["_dropout_template"](lam, 12.0) * 20.0
    drop_z14 = vars(spectral_mod)["_dropout_template"](lam, 14.0) * 20.0
    drop_z16 = vars(spectral_mod)["_dropout_template"](lam, 16.0) * 20.0
    bf = analytical_sed_bayes_factors(
        np.vstack([gal_z9, drop_z12, drop_z14, drop_z16]),
        np.ones((4, len(bands))),
        lam_um=lam,
        dlam_um=dlam,
    )
    assert float(bf["dropout_z10"][0]) < 1.0
    assert float(bf["dropout_z10"][1]) > 10.0
    assert float(bf["oiii"][2]) < 1.0
    assert float(bf["pop3_heii"][3]) < 1.0

    splits = SplitManifest([]).assign_splits(
        np.array([10.0, 11.0]),
        np.array([0.0, 0.0]),
        np.array([1, 2]),
        val_tiles=MappingProxyType({1: False, 2: True}),
    )
    assert splits.tolist() == ["train", "val"]


def test_wave_m34_audit_x_and_z_fixes(tmp_path: Path) -> None:
    """Verify sparse _sed_overdensity floor, BOM manifests, and ensemble viewer."""
    # Sparse field (10 isolated objects + 1 tight pair) stays bounded instead of 1e6.
    xy = np.vstack([
        np.column_stack([np.arange(10, dtype=float) * 200.0, np.zeros(10)]),
        np.array([[5000.0, 0.0], [5015.0, 0.0]]),
    ])
    z_od = vars(axes_mod)["_sed_overdensity"](xy, np.empty((len(xy), 0)))
    assert np.isfinite(z_od).all()
    assert float(np.max(np.abs(z_od))) < 50.0

    # BOM-prefixed manifest loads in stage_e34.
    bom_manifest = tmp_path / "bom.json"
    bom_manifest.write_bytes(
        b'\xef\xbb\xbf{"train": ["file:///a.tar"], "shard_sha256": {"a.tar": "aa"}}'
    )
    opts = stage_e34.ExtractOptions(work_dir=tmp_path, split="train", max_objects=0)
    assert vars(stage_e34)["_ordered_shard_urls"](bom_manifest, opts) == [
        "file:///a.tar"
    ]

    # Ensemble viewer notes one-seed artefact flags and appends fully quarantined rows.
    e_dir = _write_ensemble_dir(
        tmp_path / "ens_view",
        n=3,
        queue_csv="index,lane,sample_id\n0,explore,s0\n1,exploit,s1\n",
        sample_id=np.array(["s0", "s1", "s2"]),
        field=np.array(["f1", "f1", "f1"]),
        dec_deg=np.full(3, 2.0),
        rho_art=np.array([0.4, 0.1, 0.9]),
        quarantine_seeds=np.array([[True, False, True], [False, False, True]]),
    )
    df_ens = vars(view_run)["_ensemble_listing"](e_dir)
    assert df_ens["id"].tolist() == ["s0", "s1", "s2"]
    assert "One backbone seed flagged" in str(df_ens.loc[0, "description"])
    assert bool(df_ens.loc[2, "flagged"]) is True


def test_card_marks_wait_for_the_canary_audit(tmp_path: Path) -> None:
    """Pilot SEDs earn the right marks, and a list with hidden canaries shows none."""
    marks = vars(view_run)["_sed_marks"]
    lone = " No other HST or NIRCam band reaches 5% of its 4.42 um flux."
    noisy = " F444W is unusually noisy here."
    dark = [[0.804, 0.07, 0.1], [1.154, -0.1, 0.11], [1.501, -0.05, 0.08]]
    for late, want in (
        ([[2.786, -0.02, 0.06], [4.421, 89.9, 0.22]], lone),
        ([[2.786, -0.13, 0.07], [4.421, 38.6, 0.5]], lone + noisy),
        ([[2.786, 38.4, 0.2], [4.421, 40.4, 0.39]], noisy),
        ([[4.421, 25.0, 0.08], [7.639, 12.0, 0.18]], ""),
        ([[2.786, 900.0, 0.3], [4.421, 800.0, 0.4]], ""),
    ):
        assert marks(dark + late, 0.29) == want

    run = _write_ensemble_dir(tmp_path / "run")
    phot = np.full((2, len(stage_e34.PHOT_BANDS), 2), np.nan)
    phot[:, 0] = [0.0, 0.1]
    phot[:, vars(view_run)["_F444W_SED_COL"]] = [[50.0, 1.0], [5.0, 0.1]]
    np.savez(run / "queue_band_phot.npz", sample_id=["f_0", "f_1"], band_phot=phot)
    listing = vars(view_run)["_ensemble_listing"]
    assert noisy not in str(listing(run).loc[0, "description"])
    (run / "i4_injection_audit.json").write_text("{}", encoding="utf-8")
    assert str(listing(run).loc[0, "description"]).endswith(lone + noisy)


def test_wave_m35_het_host_centering() -> None:
    """Verify _center_het_host removes a constant outer-sky DC bias on host maps."""
    rng = np.random.default_rng(35)
    flux = rng.normal(0.0, 1.0, size=(2, 64, 64)).astype(np.float32)
    host_exact = flux.copy()
    host_biased = host_exact - 0.5
    var_epi = np.zeros_like(flux)
    sample = {
        "flux": torch.from_numpy(flux),
        "wht": torch.ones((2, 64, 64), dtype=torch.float32),
        "stream_id": torch.tensor([0, 1], dtype=torch.long),
        "m_opt": torch.tensor(
            [
                [0.0, 0.0, math.log(2.0), 0.0, 0.0, 0.0],
                [0.0, 0.0, math.log(2.5), 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        ),
    }
    s_exact = vars(stage_e34)["_quick_e3c_max_scores"](
        sample, host=(host_exact, var_epi)
    )
    s_biased = vars(stage_e34)["_quick_e3c_max_scores"](
        sample, host=(host_biased, var_epi)
    )
    assert np.allclose(s_biased, s_exact, atol=1e-4)
    # Heavily masked sky (< HET_SKY_MIN_PIX valid outer pixels) leaves host unchanged.
    wht_sparse = np.zeros_like(flux)
    wht_sparse[:, 24:40, 24:40] = 1.0
    centered_sparse = vars(stage_e34)["_center_het_host"](flux, host_biased, wht_sparse)
    assert np.allclose(centered_sparse, host_biased)


def test_wave_m38_phot_chi2_knn() -> None:
    """Verify empirical LOO phot chi2 k-NN scoring, SNR gating, and subset fallback."""
    rng = np.random.default_rng(38)
    cols = [0, 2, 5, 9, 14, 20]
    lam = stage_e34.SED_LAM_UM[cols]
    ref_phot = np.full((240, len(stage_e34.PHOT_BANDS), 2), np.nan, dtype=np.float32)
    for i in range(240):
        f = float(rng.uniform(20.0, 80.0)) * np.power(
            lam / 2.0, float(rng.normal(0.2, 0.25))
        )
        ref_phot[i, cols, 0] = (f + rng.normal(0.0, 0.5, size=len(cols))).astype(
            np.float32
        )
        ref_phot[i, cols, 1] = 0.5
    bl_phot = np.full((4, len(stage_e34.PHOT_BANDS), 2), np.nan, dtype=np.float32)
    base = 40.0 * np.power(lam / 2.0, 0.2)
    notch = base.copy()
    notch[3] *= 0.05
    # Row 0: normal, Row 1: notch, Row 2: negative flux, Row 3: two extra bands.
    for r_i, arr in enumerate((base, notch, np.full_like(lam, -5.0), notch)):
        bl_phot[r_i, cols, 0] = arr.astype(np.float32)
        bl_phot[r_i, cols, 1] = 0.5
    bl_phot[3, 1] = (35.0, 0.5)
    bl_phot[3, 3] = (35.0, 0.5)
    z_phot = vars(stage_e34)["_phot_chi2_knn_ood"](
        replace(_blind_archive(len(ref_phot)), band_phot=ref_phot),
        replace(_blind_archive(len(bl_phot)), band_phot=bl_phot),
        seed=38,
    )
    assert np.isfinite(z_phot[0])
    assert z_phot[1] > z_phot[0] + 2.0
    assert np.isnan(z_phot[2])
    assert np.isclose(z_phot[3], z_phot[1], atol=1e-6)


def test_wave_m38_diagnostics_and_viewer_balmer(tmp_path: Path) -> None:
    """Verify diagnostic array persistence and viewer Balmer subtraction parity."""
    n_bands = len(stage_e34.PHOT_BANDS)
    bl_phot = np.full((4, n_bands, 2), np.nan, dtype=np.float32)
    _, sed_lnb = vars(stage_e34)["_sed_bayes_table"](bl_phot, 4)
    assert sed_lnb.shape == (4, len(spectral_mod.SED_CLASS_KEYS))
    sc = _stub_blind_scores(
        4,
        sae_rho=np.full(4, 0.1),
        spike=np.full(4, 0.2),
        sed_lnb=sed_lnb,
        phot_ood=np.zeros(4),
    )
    npz_path = tmp_path / "blind_scores.npz"
    vars(stage_e34)["_save_blind_scores"](
        npz_path,
        replace(_blind_archive(len(bl_phot)), band_phot=bl_phot),
        sc,
        summary={},
    )
    with np.load(npz_path, allow_pickle=False) as z:
        for key in ("sae_rho", "spike", "sed_lnb", "sed_keys", "phot_ood"):
            assert key in z.files
        assert z["sed_lnb"].shape == (4, len(spectral_mod.SED_CLASS_KEYS))
    bb_phot = np.full((n_bands, 2), np.nan, dtype=np.float64)
    bb_cols = [0, 1, 2, 4, 8, 12, 17, 22]
    bb_phot[bb_cols, 0] = np.where(
        stage_e34.SED_LAM_UM[bb_cols] < 0.3646 * 7.0, 12.0, 100.0
    )
    bb_phot[bb_cols, 1] = 2.0
    _, text = vars(view_run)["_sed"](bb_phot)
    assert "[O III]" not in text
    assert "He II" not in text


def test_wave_m40_arc_and_sed_guards() -> None:
    """Verify full_ok border s_arc clipping, empty-center arc guard, and CR veto."""
    y, x = np.mgrid[:64, :64]
    bare_arc = np.sum(
        [
            15.0 * np.exp(-0.5 * ((y - (32.0 + dy)) ** 2 + (x - 54.0) ** 2) / 1.0**2)
            for dy in np.linspace(-6.0, 6.0, 13)
        ],
        axis=0,
    )
    meta = {
        "wht": torch.ones((1, 64, 64), dtype=torch.float32),
        "stream_id": torch.tensor([0], dtype=torch.long),
        "m_opt": torch.tensor(
            [[0.0, 0.0, math.log(2.5), 0.0, 0.0, 0.0]], dtype=torch.float32
        ),
    }
    assert (
        float(
            vars(stage_e34)["_quick_e3c_max_scores"]({
                **meta,
                "flux": torch.from_numpy(bare_arc[None].astype(np.float32)),
            })[1]
        )
        < 4.0
    )
    z_edge = np.zeros((1, 64, 64), dtype=np.float64)
    z_edge[0, :, :2] = 40.0
    maps = whitened_localization_maps(
        z_edge,
        np.zeros_like(z_edge),
        np.ones_like(z_edge),
        ctx=LocalizationContext(
            autocorr_9x9=identity_autocorr(), fwhm_px=np.array([2.5])
        ),
    )
    assert np.all(maps["s_arc"][0, :, :6] == 0.0)

    lam = np.array([0.9, 1.15, 1.5, 2.0, 2.77, 3.56, 4.1, 4.44])
    dlam = np.array([0.2, 0.23, 0.32, 0.46, 0.68, 0.78, 0.44, 1.02])
    cr_f = np.array([[0.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0]])
    eelg_f = np.array([[1.2, 1.2, 1.2, 1.2, 18.0, 1.2, 1.2, 1.2]])
    bf_cr = spectral_mod.analytical_sed_bayes_factors(
        cr_f, np.ones_like(cr_f), lam_um=lam, dlam_um=dlam
    )
    bf_eelg = spectral_mod.analytical_sed_bayes_factors(
        eelg_f, np.ones_like(eelg_f), lam_um=lam, dlam_um=dlam
    )
    assert bf_cr["oiii"][0] == 0.0
    assert bf_cr["pop3_heii"][0] == 0.0
    assert bf_eelg["oiii"][0] > 5.0


def test_wave_m40_bd_compactness() -> None:
    """Verify brown-dwarf compactness gating keeps compact sources and masks disks."""
    bd_idx = spectral_mod.SED_CLASS_KEYS.index("brown_dwarf")
    phot = np.full((2, len(stage_e34.PHOT_BANDS), 2), np.nan, dtype=np.float32)
    cols = [0, 1, 2, 4, 8, 12, 17, 22]
    bd_sed = 20.0 * vars(spectral_mod)["_brown_dwarf_template"](
        stage_e34.SED_LAM_UM[cols], 750.0, 1.6
    )
    phot[:, cols, 0] = bd_sed.astype(np.float32)
    phot[:, cols, 1] = 0.2
    morph = np.array(
        [
            [math.log(4.5), 0.0, 0.0, 0.0, 0.0, 0.1],
            [math.log(8.0), 0.0, 0.0, 0.0, 0.0, 0.1],
        ],
        dtype=np.float32,
    )
    _, sed_lnb = vars(stage_e34)["_sed_bayes_table"](phot, 2, achrom_morph=morph)
    assert np.isfinite(sed_lnb[0, bd_idx])
    assert sed_lnb[0, bd_idx] > 5.0
    assert np.isnan(sed_lnb[1, bd_idx])


def test_wave_m40_burst_quarantine() -> None:
    """Verify spatial-burst quarantine spares clean clusters and flags halo bursts."""
    rng = np.random.default_rng(40)
    ra = rng.uniform(150.0, 150.3, size=1000)
    dec = rng.uniform(2.0, 2.3, size=1000)
    ra[:15] = 150.15 + rng.uniform(-0.002, 0.002, size=15)
    dec[:15] = 2.15 + rng.uniform(-0.002, 0.002, size=15)
    arch = replace(_blind_archive(1000), ra_deg=ra, dec_deg=dec)
    comb = np.linspace(0.0, 1.0, 1000)
    comb[:15] = 10.0
    rho = np.full(1000, 0.1)
    burst_fn = vars(stage_e34)["_spatial_burst_quarantine"]
    fids = np.zeros(1000, dtype=np.intp)
    q0 = np.zeros(1000, dtype=np.bool_)
    assert not np.any(
        burst_fn(arch, fids=fids, combined=comb, rho_art=rho, quarantine=q0)
    )
    rho[:15] = 0.8
    q_art = burst_fn(arch, fids=fids, combined=comb, rho_art=rho, quarantine=q0)
    assert int(np.sum(q_art[:15])) == 15
    assert not np.any(q_art[15:])


def test_v7_bunit_electrons_and_fresh_lockouts(tmp_path: Path) -> None:
    """Verify ELECTRONS/S conversion, fresh lockouts, and stripe quality gating."""
    sci, wht = _write_synth_fits_pair(tmp_path, "f115w", ra0=60.0, dec0=10.0)
    with fits.open(sci, mode="update") as hdul:
        h_any: Any = hdul
        h = h_any[0].header
        h["BUNIT"] = "ELECTRONS/S"
        # COSMOS-Web ACS F814W photflam/photplam give 151.492 nJy per (e-/s).
        h["PHOTFLAM"] = 7.02741e-20
        h["PHOTPLAM"] = 8039.1
    scale = to_mjy_sr(fits.getheader(sci))
    assert scale is not None
    assert scale * 23504.4305391 * (0.03**2) == pytest.approx(151.492, rel=1e-4)

    guard = vars(harvest_mod)["_BLIND_GUARD"]
    locked = guard.is_blind_locked(
        np.array([34.35, 215.949, 3.59, 60.0]),
        np.array([-5.18, 24.078, -30.20, 10.0]),
    )
    assert locked.tolist() == [True, True, True, False]

    mos_ok = harvest_mod.load_fits_pair(sci, wht)
    assert harvest_mod.check_mosaic_band_quality(mos_ok)[0] is True
    stripe = (np.arange(mos_ok.flux.shape[0]) % 2 * 2 - 1)[:, None].astype(np.float32)
    striped = replace(
        mos_ok,
        flux=(
            mos_ok.flux + stripe * 5.0 / np.sqrt(np.maximum(mos_ok.wht, 1e-12))
        ).astype(np.float32),
    )
    ok_bad, metrics = harvest_mod.check_mosaic_band_quality(striped)
    assert ok_bad is False
    assert metrics["stripe_z"] > 6.0


def test_stripe_gate_ignores_smooth_icl_gradient(tmp_path: Path) -> None:
    """Verify smooth cluster ICL gradients pass while multi-row 1/f stripes fail."""
    sci, wht = _write_synth_fits_pair(tmp_path, "f277w", ra0=60.0, dec0=10.0)
    mos = harvest_mod.load_fits_pair(sci, wht)
    inv_sig = 1.0 / np.sqrt(np.maximum(mos.wht, 1e-12))
    y_grad = np.linspace(-1.0, 1.0, mos.flux.shape[0], dtype=np.float32)[:, None]
    icl = replace(
        mos,
        flux=(mos.flux + 2.0 * np.exp(-2.0 * y_grad**2) * inv_sig).astype(np.float32),
    )
    ok_icl, m_icl = harvest_mod.check_mosaic_band_quality(icl)
    assert ok_icl is True, m_icl
    stripe8 = ((np.arange(mos.flux.shape[0]) // 8) % 2 * 2 - 1)[:, None].astype(
        np.float32
    )
    striped8 = replace(
        mos, flux=(mos.flux + stripe8 * 3.0 * inv_sig).astype(np.float32)
    )
    ok_bad, m_bad = harvest_mod.check_mosaic_band_quality(striped8)
    assert ok_bad is False
    assert m_bad["stripe_z"] > 6.0


def test_read_first_image_skips_trailing_hdrtab(tmp_path: Path) -> None:
    """Ensure PrimaryHDU 2D images are read even when HDU[1] is a BinTableHDU."""
    sci, wht = _write_synth_fits_pair(tmp_path, "f814w", ra0=150.1, dec0=2.2)
    tab = fits.BinTableHDU.from_columns([
        fits.Column(name="ROOTNAME", format="9A", array=np.array(["j8pu01010"]))
    ])
    tab.name = "HDRTAB"
    with fits.open(sci, mode="update") as hdul:
        hdul.append(tab)
    mos = harvest_mod.load_fits_pair(sci, wht)
    assert mos.flux.ndim == 2
    assert mos.flux.dtype == np.float32


def test_v7_canucs_sky_wht_discovery_and_prefetch(tmp_path: Path) -> None:
    """Verify CANUCS sky-wht repair, derivative filtering, _i2d, and prefetch."""
    rng = np.random.default_rng(7)
    flux = rng.normal(0.0, 1.0, (128, 128)).astype(np.float32)
    rms = np.ones((128, 128), dtype=np.float32)
    flux[60:68, 60:68] = 40.0
    rms[60:68, 60:68] = 4.0
    w_sky = harvest_mod.reconstruct_sky_wht(flux, rms, is_rms=True)
    assert float(np.median(w_sky[60:68, 60:68])) == pytest.approx(1.0, rel=1e-3)

    cdir = tmp_path / "canucs"
    cdir.mkdir()
    for name in (
        "hlsp_canucs_jwst_nircam_macs1423-clu_f090w_v1_sci.fits",
        "hlsp_canucs_jwst_nircam_macs1423-clu_f090w_v1_rms.fits",
        "hlsp_canucs_jwst_nircam_macs1423-clu_f090w_bgsub_sci.fits",
        "hlsp_canucs_jwst_nircam_macs1423-clu_f090w_bgsub_rms.fits",
        "hlsp_canucs_jwst_niriss_macs1423-clu_f090w_v1_sci.fits",
        "hlsp_canucs_jwst_niriss_macs1423-clu_f090w_v1_rms.fits",
        "mosaic_nircam_f444w_COSMOS-Web_30mas_A10_i2d.fits",
    ):
        (cdir / name).write_bytes(b"")
    pairs = harvest_mod.discover_local_band_pairs(cdir)
    assert set(pairs) == {"f090w", "f444w"}
    assert pairs["f090w"][1].name.endswith("_rms.fits")
    assert pairs["f444w"][0] == pairs["f444w"][1]

    urls = _write_tar_shards(
        [(f"p{i:02d}", _packed_sample(i, size=8)) for i in range(16)],
        out_dir=tmp_path / "pf",
        prefix="pf",
        samples_per_shard=8,
    )
    man_p = write_shard_manifest(tmp_path / "pf", {"train": urls, "val": []})
    it = iter_packed_shard_batches(
        man_p,
        fifo_dir=tmp_path / "pf_fifo",
        batch_size=4,
        shuffle=False,
        num_workers=2,
        pin_memory=False,
    )
    got = list(itertools.islice(it, 4))
    close_fn = getattr(it, "close", None)
    if callable(close_fn):
        close_fn()
    assert len(got) == 4
    assert all(b.batch_size == 4 for b in got)


def test_v7_engine3_variance_offset_and_cbpa() -> None:
    """Verify v7 variance parity, 4-px grid offset, and CBPA stream guard."""
    assert residuals_mod.E3C_NUM_COLS == 5
    sc, _ = make_guarded_checkerboard_masks(64, 64, offset_y=4, offset_x=4)
    assert int(np.max(sc[:, 28:36, 28:36].sum(axis=(1, 2)))) == 64

    f, w = torch.tensor([100.0]), torch.tensor([4.0])
    va = residuals_mod.asinh_aleatoric_variance(f, w)
    want_va = total_pixel_variance(f.numpy(), w.numpy()) / (100.0 + 100.0**2)
    assert np.allclose(va.numpy(), want_va, rtol=1e-5)

    cfg_cb = residuals_mod.ResidualUNetConfig(
        base_ch=8,
        in_ch=5,
        meta_dim=8,
        ch_mults=(1, 2, 4, 8),
        blocks_per_stage=1,
        mode="xband_cbpa",
        cbpa_scales=(16, 8),
        fused_rmsnorm=True,
    )
    net = HeteroscedasticResidualUNet(cfg_cb)
    x5, m8 = torch.zeros((2, 5, 64, 64)), torch.zeros((2, 8))
    mu, lv = net(x5, m8, batch_idx=torch.tensor([0, 0]), stream_id=torch.tensor([0, 1]))
    assert mu.shape == (2, 64, 64)
    assert lv.dtype == torch.float32
    with pytest.raises(ValueError, match="stream_id < 2"):
        net(x5, m8, batch_idx=torch.tensor([0, 0]), stream_id=torch.tensor([0, 2]))


def test_v7_engine3_cr_proof_5d_e3c() -> None:
    """Verify 5-D E3C rejects 1-pixel CRs while detecting genuine PSF SNe."""
    gy, gx = np.mgrid[:64, :64] - 31.5
    rad = np.hypot(gx, gy)
    psf = np.exp(-0.5 * ((gx - 4.0) ** 2 + (gy - 4.0) ** 2) / 0.85**2)
    ctx = residuals_mod.LocalizationContext(
        identity_autocorr(),
        np.full(4, 2.0),
        lam_um=np.array([1.15, 1.5, 2.77, 4.44]),
        curved_arcs=True,
    )
    base = np.random.default_rng(0).normal(0.0, 1.0, (4, 64, 64)).astype(np.float32)
    cr = base.copy()
    cr[0, 33, 33] += 50.0
    sn = base.copy()
    sn[0] += (10.0 * psf).astype(np.float32)
    sn[1] += (10.0 * psf).astype(np.float32)
    cr_sc = residuals_mod.summarize_e3c_v7(
        whitened_localization_maps(cr, np.zeros_like(cr), np.ones_like(cr), ctx=ctx),
        near_mask=rad <= 14.0,
        chrom_inner_mask=rad >= 2.5,
    )
    sn_sc = residuals_mod.summarize_e3c_v7(
        whitened_localization_maps(sn, np.zeros_like(sn), np.ones_like(sn), ctx=ctx),
        near_mask=rad <= 14.0,
        chrom_inner_mask=rad >= 2.5,
    )
    assert cr_sc.shape == (5,)
    assert float(np.max(cr_sc)) < 3.5
    assert sn_sc[0] > 7.0
    assert sn_sc[1] > 10.0


def test_v7_engine1_p8_p4_two_moment_and_vjepa_dense(tmp_path: Path) -> None:
    """Verify v7 T%16 presets, 2-moment stem, dense arm, betas, and head strip."""
    assert BACKBONE_PRESETS["vit_l_p8_36"].seq_len == 240
    assert BACKBONE_PRESETS["vit_l_p4_36"].seq_len == 624
    dev = torch.device("cpu")
    packed = vars(cloud_mod)["_make_dummy_packed"](dev, batch_size=2)
    for preset in ("tiny_v7_p8", "tiny_v7_p4"):
        st = JWSTFoundationBackbone(BACKBONE_PRESETS[preset])
        te = JWSTFoundationBackbone(BACKBONE_PRESETS[preset])
        loss, stats = vars(cloud_mod)["_forward_engine1_loss"](
            st,
            te,
            packed,
            device=dev,
            record_health=True,
            vjepa_dense_weight=0.25,
        )
        assert torch.isfinite(loss)
        assert {"jepa", "jepa_band", "sigreg", "wht_ph", "vjepa_dense"} <= set(stats)
        loss.backward()
    m_p8 = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny_v7_p8"])
    opt = vars(cloud_mod)["_build_optimizer"](m_p8, lr=3e-4, device=dev)
    assert opt.param_groups[0]["betas"] == (0.9, 0.95)
    out_p = export_inference_safetensors(
        m_p8, tmp_path / "v7_p8.safetensors", preset="tiny_v7_p8"
    )
    assert read_safetensors_metadata(out_p)["stem_version"] == "v7"
    load_backbone_checkpoint(m_p8, out_p, preset="tiny_v7_p8")


def test_v7_lrd_grid_and_hst_white_dwarf_sidecar(tmp_path: Path) -> None:
    """Verify spectral LRD z=6 grid fix, WD optical gate, and HST sidecar alignment."""
    lam = np.array([0.90, 1.15, 1.50, 2.00, 2.77, 3.56, 4.44], dtype=np.float64)
    dlam = np.array([0.20, 0.22, 0.31, 0.45, 0.67, 0.78, 1.02], dtype=np.float64)
    lrd = np.where(
        lam / 7.0 < 0.3645, (lam / 7.0 / 0.3645) ** (-0.3), (lam / 7.0 / 0.3645) ** 2.2
    )
    bf_jw = spectral_mod.analytical_sed_bayes_factors(
        (20.0 * lrd / float(np.max(lrd)))[None, :],
        np.full((1, len(lam)), 0.25, dtype=np.float64),
        lam_um=lam,
        dlam_um=dlam,
    )
    assert float(bf_jw["lrd"][0]) > 25.0
    assert np.isnan(bf_jw["white_dwarf"][0])

    wd_sed = 20.0 * vars(spectral_mod)["_white_dwarf_template"](
        np.concatenate([hst_mod.HST_LAM_UM, lam]), 4000.0
    )
    side_p = _write_test_hst_npz(
        tmp_path / "hst.npz", sid="s0", flux3=wd_sed[:3], err_val=0.25
    )
    loaded = hst_mod.load_hst_sidecar(side_p, ["s0", "s1"])
    assert loaded[2].tolist() == [True, False]
    merged = hst_mod.merge_hst_with_jwst_sed(
        wd_sed[3:][None, :],
        np.full((1, len(lam)), 0.25, dtype=np.float64),
        jwst_lam=lam,
        jwst_dlam=dlam,
        hst_flux=loaded[0][:1],
        hst_err=loaded[1][:1],
    )
    assert (
        float(
            spectral_mod.analytical_sed_bayes_factors(
                merged[0], merged[1], lam_um=merged[2], dlam_um=merged[3]
            )["white_dwarf"][0]
        )
        > 5.0
    )


def test_v7_paired_injection_head_roundtrip(tmp_path: Path) -> None:
    """Verify PairedInjectionHead forward, ranking loss, and safetensors round-trip."""
    head = ph_mod.PairedInjectionHead(
        ph_mod.PairedHeadConfig(embed_dim=32, hidden_dim=16, num_heads=2)
    )
    tok = torch.randn(4, 10, 32)
    val = torch.ones(4, 10, dtype=torch.bool)
    loss = ph_mod.paired_ranking_loss(
        head(tok + 1.0, val), head(tok, val), head(tok - 0.5, val)
    )
    assert torch.isfinite(loss)
    grads = torch.autograd.grad(loss, list(head.parameters()))
    assert all(torch.isfinite(g).all() for g in grads)
    head.eval()
    hp = ph_mod.save_paired_head(
        head,
        tmp_path / "paired.safetensors",
        backbone_sha256="abc123",
        preset="tiny_v7_p8",
    )
    reloaded = ph_mod.load_paired_head(hp, expected_backbone_sha256="abc123")
    assert torch.allclose(reloaded(tok, val), head(tok, val), atol=1e-6)
    head4 = ph_mod.PairedInjectionHead(
        ph_mod.PairedHeadConfig(embed_dim=16, hidden_dim=8, num_heads=2, num_outputs=4)
    )
    hp4 = ph_mod.save_paired_head(
        head4, tmp_path / "h4.safetensors", backbone_sha256="sha1", preset="p"
    )
    assert ph_mod.load_paired_head(hp4, expected_backbone_sha256="sha1")(
        torch.randn(3, 5, 16)
    ).shape == (3, 4)


def test_v7_manifold_ridge_oas_and_lso_veto() -> None:
    """Verify centred Ridge, OAS Mahalanobis, and leave-survey-out veto exclusion."""
    rng = np.random.default_rng(7)
    u_ref = rng.normal(size=(64, manifold_mod.NUISANCE_DIM))
    u_bl = rng.normal(size=(20, manifold_mod.NUISANCE_DIM))
    z_ref = rng.normal(size=(64, 12)).astype(np.float32)
    z_bl = rng.normal(size=(20, 12)).astype(np.float32)
    z_bl[0] += 8.0
    ridge = manifold_mod.NuisanceRidgeResidualizer().fit(z_ref, u_ref)
    sc = (
        manifold_mod
        .OASMahalanobisModel(unit_norm=True)
        .fit(ridge.transform(z_ref, u_ref))
        .score(ridge.transform(z_bl, u_bl))
    )
    assert float(sc[0]) > float(np.median(sc[1:]))

    x_phys = rng.normal(size=(50, 4))
    y_art = np.arange(50) % 2 == 0
    x_phys[y_art, 0] += 3.0
    veto, excl = manifold_mod.PhysicalArtifactVeto().fit_leave_survey_out(
        x_phys,
        y_art,
        label_sky=(np.linspace(10.0, 15.0, 50), np.zeros(50)),
        survey_sky=(np.array([10.0]), np.array([0.0])),
        radius_arcsec=60.0,
        pi_tail=0.1,
    )
    assert excl >= 1
    assert veto.predict_proba(x_phys).shape == (50,)


def test_v7_photometric_lobo_scores_band_outlier() -> None:
    """Verify PhotometricLOBOModel masks same-wavelength bands and flags outliers."""
    rng = np.random.default_rng(9)
    lam = np.array([1.15, 1.50, 2.00, 2.77, 3.56, 4.44])
    base_f = np.exp(rng.normal(2.0, 0.3, size=(60, 1))) * np.linspace(1.0, 2.0, 6)
    err = np.full_like(base_f, 0.2)
    q_f = base_f[:4].copy()
    q_f[0, 3] *= 12.0
    l_sc = (
        manifold_mod
        .PhotometricLOBOModel()
        .fit(base_f, err, lam_um=lam)
        .score(q_f, err[:4])
    )
    assert float(l_sc[0]) > float(np.nanmax(l_sc[1:])) + 3.0


def test_v7_run_engine4_v7_sae_free_and_audit_lane(tmp_path: Path) -> None:
    """Verify SAE-free run_engine4_v7 writes v7 fields, 34 phot bands, and audit."""
    rng = np.random.default_rng(13)
    assert len(stage_e34.PHOT_BANDS) == 34
    ref_a = _blind_archive(64, seed=11)
    bl_a = _blind_archive(40, seed=12)
    bl_a = replace(
        bl_a,
        ra_deg=bl_a.ra_deg + 40.0,
        e3c_scores=rng.uniform(0.0, 2.0, size=(40, 5)).astype(np.float32),
        spike=np.where(np.arange(40) < 3, 0.9, 0.05).astype(np.float32),
        compact_ratio=np.full(40, 0.65, dtype=np.float32),
    )
    rep = stage_e34.run_engine4_v7(
        ref_a,
        bl_a,
        opts=stage_e34.Engine4V7Options(
            work_dir=tmp_path / "e4v7", band_match_ref=True
        ),
    )
    assert rep["engine4_version"] == "v7"
    assert not (tmp_path / "e4v7" / "sae_16k.pt").exists()
    assert any(r["lane"] == "quarantined_audit" for r in rep["top200_shortlist"])
    with np.load(tmp_path / "e4v7" / "blind_scores.npz", allow_pickle=False) as z:
        assert "u_cohort_dist" in z.files
        assert "veto_proba" in z.files
        assert list(z["e3c_cols"]) == list(residuals_mod.E3C_COLS)


def test_v7_laptop_worker_named_shards_and_band_budget(tmp_path: Path) -> None:
    """Verify v7 SEED_AXES, MIN_BACKBONES=1, named shards, and <=96 band budget."""
    assert lw_mod.SEED_AXES == [0, 1, 2]
    assert lw_mod.MIN_BACKBONES == 1
    assert lw_mod.MAX_INFER_BANDS == 96

    u_dir = tmp_path / "unet_v7"
    u_dir.mkdir()
    np.savez(
        u_dir / "00000.npz",
        ids=np.array(["f_0", "f_1"]),
        e3c_scores=np.arange(10, dtype=np.float32).reshape(2, 5),
        u_unet_mi=np.array([0.25, 0.75], dtype=np.float32),
        e3c_cols=np.array(residuals_mod.E3C_COLS),
    )
    ids, e3c, mi = vars(lw_mod)["_load_unet_named_shards"](u_dir, 2)
    assert ids == ["f_0", "f_1"]
    assert e3c.shape == (2, 5)
    assert mi.tolist() == pytest.approx([0.25, 0.75])

    samples_18 = [{"stream_id": torch.zeros(18, dtype=torch.long)} for _ in range(12)]
    chunks = vars(lw_mod)["_band_budget_chunks"](samples_18, e3c_v7=True)
    assert len(chunks) == 3
    assert all((c.stop - c.start) * 18 <= lw_mod.MAX_INFER_BANDS for c in chunks)


def test_v7_selective_bf16_and_deploy_v2_run_key(tmp_path: Path) -> None:
    """Verify selective BF16 keeps net.head FP32 and deploy_laptop hashes v2 files."""
    net = residuals_mod.HeteroscedasticResidualUNet(
        residuals_mod.RESIDUAL_PRESETS["het_35m_v7"]
    )
    vars(lw_mod)["_cast_selective_bf16"](net)
    assert net.head.weight.dtype == torch.float32
    assert net.stem.weight.dtype == torch.bfloat16

    ens_d = tmp_path / "run_v2"
    ens_d.mkdir()
    f_ref, f_bl, f_hst, f_phys = (
        ens_d / k for k in ("r.json", "b.json", "hst.npz", "phys.json")
    )
    f_ref.write_text("{}", encoding="utf-8")
    f_bl.write_text("{}", encoding="utf-8")
    f_hst.write_bytes(b"v1")
    f_phys.write_text('{"train":[]}', encoding="utf-8")
    spec = {
        "ref": str(f_ref),
        "blind": str(f_bl),
        "hst_sidecar_blind": str(f_hst),
        "phys_null_ref": str(f_phys),
    }
    (ens_d / "ensemble.json").write_text(json.dumps(spec), encoding="utf-8")
    cfg = deploy_mod.LaptopDeployConfig(work_dir=ens_d, n_objects=4)
    k1 = vars(deploy_mod)["_run_key_payload"](cfg)
    f_hst.write_bytes(b"v2-updated")
    k2 = vars(deploy_mod)["_run_key_payload"](cfg)
    assert k2 != k1
    f_phys.write_text('{"train":["a.tar"]}', encoding="utf-8")
    assert vars(deploy_mod)["_run_key_payload"](cfg) != k2


def test_v7_discovery_triage_matching_gaia_epoch_and_pm(tmp_path: Path) -> None:
    """Verify 0.35/0.50 match, Gaia epoch shift, no-match label, and PM gate."""
    gaia = tri_mod.CatalogSpec(
        name="gaia_dr3",
        ra_deg=np.array([150.0]),
        dec_deg=np.array([2.0]),
        labels=["G1"],
        radius_arcsec=tri_mod.GAIA_MATCH_ARCSEC,
        pm_ra_mas_yr=np.array([100.0]),
        pm_dec_mas_yr=np.array([0.0]),
        ref_epoch=2016.0,
    )
    simbad = tri_mod.CatalogSpec(
        name="simbad",
        ra_deg=np.array([151.0]),
        dec_deg=np.array([2.0]),
        labels=["S1"],
        radius_arcsec=tri_mod.EXT_MATCH_ARCSEC,
    )
    ra_prop, dec_prop = tri_mod.propagate_gaia_epoch(
        gaia.ra_deg,
        gaia.dec_deg,
        pm_ra_mas_yr=np.array([100.0]),
        pm_dec_mas_yr=np.array([0.0]),
        obs_epoch=2024.0,
    )
    rows = tri_mod.triage_candidates(
        ["gaia_hit", "simbad_hit", "unmatched"],
        np.array([float(ra_prop[0]), 151.0 + 0.45 / 3600.0, 152.0]),
        np.array([float(dec_prop[0]), 2.0, 2.0]),
        catalogs=[gaia, simbad],
        obs_epoch=2024.0,
    )
    assert rows[0]["triage_status"] == "matched:gaia_dr3"
    assert rows[1]["triage_status"] == "matched:simbad"
    assert rows[2]["triage_status"] == tri_mod.NO_MATCH_LABEL
    csv_p, _ = tri_mod.write_triage_outputs(rows, tmp_path / "tri")
    merged = vars(view_run)["_merge_triage"](
        pd.DataFrame({"id": ["gaia_hit", "unmatched"]}), csv_p
    )
    assert merged["triage_status"].tolist() == ["matched:gaia_dr3", "no match found"]

    rng = np.random.default_rng(5)
    pm_ok = tri_mod.evaluate_targeted_pm(
        tri_mod.TargetedPMInput(
            sample_id="wd_pm",
            hst_epoch_yr=2009.0,
            jwst_epoch_yr=2024.0,
            hst_coadd_span_yr=0.5,
            compact_both_epochs=True,
            opposite_epoch_snr=1.2,
            raw_offset_mas=(300.0, 0.0),
            stat_sig_mas=(2.0, 1.5),
            anchor_offsets_mas=rng.normal(0.0, 2.0, size=(16, 2)),
            anchor_xy_arcsec=rng.uniform(-20.0, 20.0, size=(16, 2)),
        )
    )
    assert pm_ok["passed"] is True
    assert pm_ok["snr_floor"] > 30.0
    pm_dirty = tri_mod.evaluate_targeted_pm(
        tri_mod.TargetedPMInput(
            sample_id="dirty",
            hst_epoch_yr=2009.0,
            jwst_epoch_yr=2024.0,
            hst_coadd_span_yr=4.5,
            compact_both_epochs=True,
            opposite_epoch_snr=6.0,
            raw_offset_mas=(300.0, 0.0),
            stat_sig_mas=(2.0, 1.5),
            anchor_offsets_mas=rng.normal(0.0, 2.0, size=(16, 2)),
            anchor_xy_arcsec=rng.uniform(-20.0, 20.0, size=(16, 2)),
        )
    )
    assert pm_dirty["passed"] is False
    assert "dirty_opposite_epoch_blink" in pm_dirty["reasons"]
    assert "hst_coadd_span_exceeds_3yr" in pm_dirty["reasons"]


def test_l2_reasons_and_grism_ids_reach_the_viewer(tmp_path: Path) -> None:
    """Lists from the L2 vetter and MAST show up as text on the card."""
    l2 = tmp_path / "l2_dither_forensics.json"
    rec = {"sample_id": "a", "status": "reject", "reasons": ["x", "y"], "n_exp": 4}
    l2.write_text(json.dumps([rec]), encoding="utf-8")
    t = pd.DataFrame({"id": ["a"], "description": ["base"]})
    out = vars(view_run)["_merge_triage"](t, None, l2_path=l2)
    assert out.loc[0, "l2_n_dithers"] == 4
    assert out.loc[0, "description"] == "base L2: reject (x,y)"
    desc = vars(view_run)["_format_triage_desc"]
    row = {"has_wfss_coverage": True, "wfss_obs_ids": ["x", "y"]}
    assert desc(row) == "WFSS: x,y | L2: not run"


def test_v7_eval_gate_hex_psf_injections_and_bootstrap() -> None:
    """Verify 18-hex pupil FFT PSF, area scaling, dev/final split, and bootstrap CI."""
    assert len(vg_mod.V7_ASTRO_CLASSES) == 10
    assert vg_mod.area_scale_for_pixel(0.09) == pytest.approx(1.0 / 9.0, rel=1e-6)
    fwhms = vg_mod.verify_hex_psf_fwhm_table(("f150w", "f200w", "f444w"))
    assert fwhms["f444w"]["fwhm_got_arcsec"] > fwhms["f150w"]["fwhm_got_arcsec"]

    rng = np.random.default_rng(42)
    base_f = np.zeros((3, 64, 64), dtype=np.float32)
    base_f[:, 30:34, 30:34] = 8.0
    base_w = np.ones_like(base_f)
    assert vg_mod.clean_isolated_core(
        base_f.astype(np.float64), base_w.astype(np.float64)
    )
    lam = np.array([1.50, 2.77, 7.70], dtype=np.float64)
    pix = np.array([0.03, 0.03, 0.09], dtype=np.float64)
    for cls in (
        "nuclear_sn_chromatic",
        "compact_lens_ring",
        "miri_only_obscured",
        "null_ordinary",
    ):
        inj_f, inj_w = vg_mod.inject_v7_object(
            base_f,
            base_w,
            lam_um=lam,
            pix_arcsec=pix,
            cls_name=cls,
            target_snr=20.0,
            rng=rng,
        )
        assert np.all(np.isfinite(inj_f))
        assert np.all(inj_w >= 0.0)

    assert len(vg_mod.V7_EXTENDED_ASTRO_CLASSES) == 13
    for cls in ("quad_lens", "curved_giant_arc", "dual_offset_agn"):
        inj_f, _ = vg_mod.inject_v7_object(
            base_f,
            base_w,
            lam_um=lam,
            pix_arcsec=pix,
            cls_name=cls,
            target_snr=20.0,
            rng=rng,
            add_shot_noise=True,
        )
        assert np.all(np.isfinite(inj_f))

    dev_i, fin_i = vg_mod.split_dev_final_hosts([f"f0_{i}" for i in range(40)])
    assert set(dev_i).isdisjoint(fin_i)
    assert len(dev_i) + len(fin_i) == 40
    m = vg_mod.evaluate_class_gate(
        "compact_lens_ring",
        np.concatenate([np.full(20, 9.0), np.full(20, 1.0)]),
        [f"f{i % 4}" for i in range(40)],
        pos_quarantine=np.zeros(40, dtype=np.bool_),
        clean_bg_scores=rng.normal(0.0, 1.0, size=400),
        n_boot=200,
    )
    assert m.recall_1pct == pytest.approx(0.5, abs=0.05)
    assert m.ci_lo <= m.recall_1pct <= m.ci_hi


def _write_synthetic_hst_pair(
    tmp_path: Path, *, ra0: float, dec0: float, total_flux_njy: float
) -> tuple[Path, Path]:
    n_pix, pix_as = 96, 0.04
    pix_deg = pix_as / 3600.0
    hdr = fits.Header({
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": n_pix / 2.0 + 0.5,
        "CRPIX2": n_pix / 2.0 + 0.5,
        "CRVAL1": ra0,
        "CRVAL2": dec0,
        "CD1_1": -pix_deg,
        "CD1_2": 0.0,
        "CD2_1": 0.0,
        "CD2_2": pix_deg,
        "BUNIT": "MJy/sr",
    })
    gy, gx = np.mgrid[:n_pix, :n_pix] - (n_pix - 1) / 2.0
    sig_px = (0.105 / 2.354820045) / pix_as
    psf = np.exp(-0.5 * (gx**2 + gy**2) / (sig_px**2))
    psf /= float(np.sum(psf))
    # Convert total point-source flux (nJy) to MJy/sr on 0.04"/px grid.
    njy_per_mjy_sr = harmonize_mod.MJY_SR_TO_NJY_ARCSEC2 * (pix_as**2)
    sci = (
        (total_flux_njy / njy_per_mjy_sr) * psf
        + np.random.default_rng(123).normal(0.0, 1e-4, psf.shape)
    ).astype(np.float32)
    sci_p, wht_p = tmp_path / "hst_f814w_sci.fits", tmp_path / "hst_f814w_wht.fits"
    fits.PrimaryHDU(sci, header=hdr).writeto(sci_p)
    fits.PrimaryHDU(np.full_like(sci, 1e8), header=hdr).writeto(wht_p)
    return sci_p, wht_p


def _jwst_f090w_point_flux(total_flux_njy: float) -> float:
    jw_g = np.mgrid[:64, :64] - 31.5
    fwhm = harmonize_mod.effective_mosaic_fwhm_arcsec(
        harmonize_mod.BAND_REGISTRY["f090w"], 0.03
    )
    sig = (fwhm / 2.354820045) / 0.03
    psf = np.exp(-0.5 * (jw_g[0] ** 2 + jw_g[1] ** 2) / (sig**2))
    jw_njy = (total_flux_njy * (psf / float(np.sum(psf)))).astype(np.float32)
    f090_idx = next(i for i, b in enumerate(stage_e34.SED_BANDS) if b.name == "f090w")
    samp = {
        "flux": torch.from_numpy(jw_njy[None, :, :]),
        "wht": torch.full((1, 64, 64), 1e4, dtype=torch.float32),
        "stream_id": torch.tensor([0], dtype=torch.long),
        "band_slot": torch.tensor(
            [harvest_mod.BAND_SLOT_MAP["f090w"]], dtype=torch.long
        ),
        "m_opt": torch.from_numpy(
            harmonize_mod.band_optical_meta(
                "f090w", pix_arcsec=0.03, sigma_med=0.01, is_wide=False
            )[None, :]
        ),
        "src_pix_arcsec": torch.tensor([0.03], dtype=torch.float32),
    }
    return float(vars(stage_e34)["_band_photometry"](samp)[f090_idx, 0])


def test_v7_hst_sidecar_unit_parity_end_to_end(tmp_path: Path) -> None:
    """Verify HST sidecar extract/load matches JWST band_phot within [0.95, 1.05]."""
    ra0, dec0, total_flux_njy = 150.0, 2.0, 5000.0
    side_p = hst_mod.extract_hst_sidecar(
        ["obj_0"],
        np.array([ra0], dtype=np.float64),
        np.array([dec0], dtype=np.float64),
        band_files={
            "f814w": _write_synthetic_hst_pair(
                tmp_path, ra0=ra0, dec0=dec0, total_flux_njy=total_flux_njy
            )
        },
        out_path=tmp_path / "hst_parity.npz",
    )
    h_flx, _, h_ok = hst_mod.load_hst_sidecar(side_p, ["obj_0"])
    assert bool(h_ok[0]) is True
    ratio = float(h_flx[0, 2]) / _jwst_f090w_point_flux(total_flux_njy)
    assert 0.95 <= ratio <= 1.05


def test_v7_veto_prior_shift_json_and_miri_bypass(tmp_path: Path) -> None:
    """Verify single prior-shift calibration, JSON veto round-trip, and MIRI bypass."""
    rng = np.random.default_rng(77)
    x = rng.normal(size=(400, 4))
    veto = manifold_mod.PhysicalArtifactVeto(c_reg=1.0).fit(
        x, rng.random(400) < 0.15, pi_tail=0.10
    )
    assert 0.06 <= float(np.mean(veto.predict_proba(x))) <= 0.15
    reloaded = manifold_mod.PhysicalArtifactVeto.load(veto.save(tmp_path / "veto.json"))
    assert np.allclose(veto.predict_proba(x), reloaded.predict_proba(x), atol=1e-12)

    ref_a = _blind_archive(48, seed=21)
    bl_a = _blind_archive(24, seed=22)
    bp = np.full((24, len(stage_e34.PHOT_BANDS), 2), np.nan, dtype=np.float32)
    bp[0, -1, :] = [50.0, 5.0]
    bp[2, -1, :] = [50.0, 5.0]
    bp[3, -1, :] = [50.0, 5.0]
    bp[3, 0, :] = [50.0, 5.0]
    bp[3, 1, :] = [50.0, 5.0]
    u_obs = bl_a.u_obs.copy()
    u_obs[:, stage_e34.U_VALID_FRAC] = 1.0
    u_obs[2, stage_e34.U_VALID_FRAC] = 0.70
    bl_a = replace(
        bl_a,
        ra_deg=bl_a.ra_deg + 40.0,
        band_phot=bp,
        u_obs=u_obs,
        spike=np.zeros(24, np.float32),
    )
    always = manifold_mod.PhysicalArtifactVeto(tau_quar=0.01)
    always.x_med, always.x_scale = np.zeros(14), np.ones(14)
    always.coef, always.intercept, always.prior_shift = np.zeros(14), 2.0, 0.0
    stage_e34.run_engine4_v7(
        ref_a,
        bl_a,
        opts=stage_e34.Engine4V7Options(work_dir=tmp_path / "mb", veto_model=always),
    )
    with np.load(tmp_path / "mb" / "blind_scores.npz", allow_pickle=False) as z:
        assert bool(z["quarantine"][0]) is False
        assert bool(z["quarantine"][1]) is True
        assert bool(z["quarantine"][2]) is True
        assert bool(z["quarantine"][3]) is True
        assert {"miri_tension", "lobo_ood", "opt_tension"} <= set(z.files)


def test_v7_phenomenon_subqueues_and_triage_spec_priority() -> None:
    """Verify Q6-first sub-queues, Q4 redistribution, and spec-over-phot triage."""
    rng = np.random.default_rng(79)
    n_q = 60
    q_df = build_phenomenon_subqueues(
        {
            "Q6_unimagined_ood": np.linspace(1.0, 10.0, n_q),
            "Q1_lens_arc": np.linspace(10.0, 1.0, n_q),
            "Q2_transient_point": rng.uniform(0.0, 5.0, n_q),
            "Q3_lrd_highz": rng.uniform(0.0, 5.0, n_q),
            "Q4_miri_obscured": np.full(n_q, -np.inf),
            "Q5_compact_wdbd": rng.uniform(0.0, 5.0, n_q),
        },
        rng.normal(size=(n_q, 8)),
        total=20,
        audit_scores=np.linspace(0.0, 10.0, n_q),
        quarantine=np.arange(n_q) < 4,
    )
    lanes = set(q_df["lane"].tolist())
    assert {"Q6_unimagined_ood", "Q0_quarantined_audit"} <= lanes
    assert "Q4_miri_obscured" not in lanes
    assert lanes <= set(view_run.ENSEMBLE_LANES)

    t_rows = tri_mod.triage_candidates(
        ["src0"],
        np.array([150.0]),
        np.array([2.0]),
        catalogs=[
            tri_mod.CatalogSpec(
                "phot_cat",
                np.array([150.0 + 0.04 / 3600.0]),
                np.array([2.0]),
                ["PHOT1"],
                radius_arcsec=0.35,
                is_spectroscopic=False,
            ),
            tri_mod.CatalogSpec(
                "dja_v46_spec",
                np.array([150.0 + 0.25 / 3600.0]),
                np.array([2.0]),
                ["SPEC1"],
                radius_arcsec=0.35,
                is_spectroscopic=True,
            ),
        ],
    )
    assert t_rows[0]["triage_catalog"] == "dja_v46_spec"
    assert t_rows[0]["triage_is_spec"] is True


def _write_test_hst_npz(
    path: Path, *, sid: str, flux3: np.ndarray, err_val: float
) -> Path:
    np.savez(
        path,
        sample_id=np.array([sid]),
        hst_bands=np.array(hst_mod.HST_BANDS),
        hst_flux=flux3[None, :].astype(np.float32),
        hst_err=np.full((1, 3), err_val, dtype=np.float32),
        has_hst=np.array([True]),
        unit_pix_arcsec=np.float32(hst_mod.JWST_REF_PIX_ARCSEC),
    )
    return path


def _make_v7_channel_payload(
    rng: np.random.Generator,
    sed_lnb: np.ndarray,
    *,
    e3c: np.ndarray | None = None,
    **extra: object,
) -> dict[str, Any]:
    n = len(sed_lnb)
    return {
        "sample_id": np.array([f"s{i}" for i in range(n)]),
        "z": rng.normal(size=(2, 7, n)).astype(np.float32),
        "e3c_scores": (
            rng.normal(size=(n, 5)).astype(np.float32) if e3c is None else e3c
        ),
        "u_unet": rng.uniform(0.0, 2.0, size=n).astype(np.float32),
        "sed_lnb": sed_lnb,
        **extra,
    }


def test_r4_t01_miri_signed_clamp_and_field_gate() -> None:
    """Verify 2-field MIRI clamp/signed scoring and NIRCam-dark y_med immunity."""
    rng = np.random.default_rng(101)
    n_ref = 120
    bp_r = np.full((n_ref, len(stage_e34.PHOT_BANDS), 2), np.nan, dtype=np.float32)
    bp_r[:, -2, :] = np.column_stack([rng.uniform(40, 80, n_ref), np.full(n_ref, 2.0)])
    bp_r[:, -1, :] = np.column_stack([rng.uniform(40, 80, n_ref), np.full(n_ref, 2.0)])
    f1130_col = stage_e34.PHOT_TIER2_MIRI_COLS[1]
    bp_r[:, stage_e34.PHOT_TIER2_REF_COL, :] = bp_r[:, -2, :]
    bp_r[:70, f1130_col, :] = bp_r[:70, -1, :]
    ref_a = replace(
        _blind_archive(n_ref, seed=31),
        field_names=["f_a" if i < 70 else "f_b" for i in range(n_ref)],
        band_phot=bp_r,
        achrom_morph=rng.normal(0.0, 1.0, size=(n_ref, 6)).astype(np.float32),
    )
    bp_b = np.full((16, len(stage_e34.PHOT_BANDS), 2), np.nan, dtype=np.float32)
    bp_b[:, -2, :], bp_b[:, -1, :] = [50.0, 2.0], [50.0, 2.0]
    bp_b[0, -2, :], bp_b[0, -1, :] = [0.0, 2.0], [400.0, 2.0]
    bp_b[1, -1, :] = [10.0, 2.0]
    m_bl = rng.normal(0.0, 1.0, size=(16, 6)).astype(np.float32)
    m_bl[0] = 50.0
    bl_a = replace(
        _blind_archive(16, seed=32),
        ra_deg=_blind_archive(16, seed=32).ra_deg + 40.0,
        band_phot=bp_b,
        achrom_morph=m_bl,
    )
    assert np.all(
        np.isnan(
            vars(stage_e34)["_miri_pair_tension"](
                ref_a, bl_a, ref_col=stage_e34.PHOT_TIER2_REF_COL, target_col=f1130_col
            )
        )
    )
    f770_sc = vars(stage_e34)["_miri_pair_tension"](
        ref_a, bl_a, ref_col=-2, target_col=-1
    )
    assert np.isfinite(f770_sc[0])
    assert float(f770_sc[0]) > 2.0
    assert float(f770_sc[1]) < 0.0


def test_r4_t01_phys_ref_hst_alignment_guard(tmp_path: Path) -> None:
    """Verify dual-ref Engine 4 fails fast if hst_sidecar_ref matches 0 phys rows."""
    bad_hst = _write_test_hst_npz(
        tmp_path / "wrong_ids_hst.npz",
        sid="nonexistent_0",
        flux3=np.ones(3, dtype=np.float32),
        err_val=1.0,
    )
    bl_a = _blind_archive(16, seed=32)
    bl_a = replace(bl_a, ra_deg=bl_a.ra_deg + 40.0)
    with pytest.raises(ValueError, match="matched 0/"):
        stage_e34.run_engine4_v7(
            _blind_archive(20, seed=33),
            bl_a,
            opts=stage_e34.Engine4V7Options(
                work_dir=tmp_path / "dual_fail",
                phys_ref_arch=_blind_archive(24, seed=31),
                hst_sidecar_ref=bad_hst,
            ),
        )


def test_r4_t02_fisher_exp_neg1_and_quota() -> None:
    """Verify finite-span p=exp(-1) fusion, empty stratum safety, and quotas."""
    allocate_quotas = vars(triage_mod)["_allocate_subqueue_quotas"]

    rng = np.random.default_rng(102)
    n = 400
    fids = np.zeros(n, dtype=np.intp)
    mat_nan = rng.normal(size=(4, n))
    mat_nan[0, 0] = 20.0
    mat_nan[1:, 0] = np.nan
    fused_nan = vars(stage_e34)["_fuse_components_by_field"](mat_nan, fids)
    assert int(np.sum(fused_nan > fused_nan[0])) + 1 <= 5

    mat_empty = np.vstack([rng.normal(size=(1, n)), np.full((1, n), np.nan)])
    mat_empty[1, :50] = rng.normal(size=50)
    fids2 = np.where(np.arange(n) < 50, 0, 1)
    assert np.all(
        np.isfinite(vars(stage_e34)["_fuse_components_by_field"](mat_empty, fids2))
    )
    for tot in (1, 2, 3, 4, 5, 6, 10, 300):
        qs = allocate_quotas(
            {k: np.ones(10) for k, _ in PHENOMENON_QUEUE_SHARES},
            tot,
            PHENOMENON_QUEUE_SHARES,
        )
        assert sum(v for _, v in qs) == tot


def test_r4_t02_clean_channels_and_miri_q6() -> None:
    """Verify clean Q3/Q4/Q5 calibration and MIRI-exempt Q6 retention."""
    rng = np.random.default_rng(103)
    sed_lnb = np.full((60, len(spectral_mod.SED_CLASS_KEYS)), -2.0, dtype=np.float32)
    lrd_c = spectral_mod.SED_CLASS_KEYS.index("lrd")
    sed_lnb[:15, lrd_c] = np.linspace(2.5, 12.0, 15)
    sed_lnb[59, lrd_c] = 1e6
    quar = np.zeros(60, dtype=np.bool_)
    quar[59] = True
    payload = _make_v7_channel_payload(
        rng,
        sed_lnb,
        miri_tension=np.where(np.arange(60) == 0, 8.0, -3.0).astype(np.float32),
        veto_proba_seeds=np.full((2, 60), 0.70, dtype=np.float32),
        rho_art=np.zeros(60, dtype=np.float32),
    )
    ch = vars(lw_mod)["_build_v7_channel_scores"](
        payload,
        fids=np.zeros(60, dtype=np.intp),
        strata=np.zeros(60, dtype=np.intp),
        quar=quar,
    )
    assert np.isfinite(ch["Q6_unimagined_ood"][0])
    assert np.isfinite(ch["Q4_miri_obscured"][0])
    assert np.isneginf(ch["Q4_miri_obscured"][1])
    assert np.all(np.isneginf(ch["Q3_lrd_highz"][15:]))
    assert np.all(np.isneginf(ch["Q5_compact_wdbd"]))


def test_r4_t04_wide_snr_and_empty_sha_guard(tmp_path: Path) -> None:
    """Verify T0-04 wide MIRI SNR parity, correlated sky, and empty SHA reject."""
    rng = np.random.default_rng(104)
    base_f = rng.normal(0.0, 1.0, size=(2, 64, 64)).astype(np.float32)
    base_w = np.ones_like(base_f)
    inj_f, _ = vg_mod.inject_v7_object(
        base_f,
        base_w,
        lam_um=np.array([1.50, 7.70]),
        pix_arcsec=np.array([0.03, 0.09]),
        cls_name="miri_only_obscured",
        target_snr=14.0,
        rng=rng,
        force_sky_host=True,
    )
    assert float(np.max(inj_f[1])) > 12.0

    head = ph_mod.PairedInjectionHead(
        ph_mod.PairedHeadConfig(embed_dim=8, hidden_dim=8, num_heads=2)
    )
    hp = ph_mod.save_paired_head(
        head, tmp_path / "empty_sha.safetensors", backbone_sha256="", preset="p"
    )
    with pytest.raises(ValueError, match="was trained on backbone"):
        ph_mod.load_paired_head(hp, expected_backbone_sha256="abc123")


def test_r4_t06_hst_noise_and_nircam_dark_sed(tmp_path: Path) -> None:
    """Verify HST single noise inflation and NIRCam-dark wide-beam MIRI SED."""
    jw_lam = np.array([0.90, 1.15, 1.50, 2.00, 2.77, 3.56, 4.44])
    wd_sed = 15.0 * vars(spectral_mod)["_white_dwarf_template"](
        np.concatenate([hst_mod.HST_LAM_UM, jw_lam]), 4000.0
    )
    sp = _write_test_hst_npz(
        tmp_path / "legacy_hst.npz", sid="w0", flux3=wd_sed[:3], err_val=0.4
    )
    _, e_leg, _ = hst_mod.load_hst_sidecar(sp, ["w0"])
    assert float(e_leg[0, 0]) == pytest.approx(0.4 * 1.5, rel=1e-3)

    phot_dark = np.full((len(stage_e34.PHOT_BANDS), 2), np.nan, dtype=np.float64)
    phot_dark[-1] = [25.0, 2.0]
    pts_dark, txt_dark = vars(view_run)["_sed"](phot_dark)
    assert len(pts_dark) == 1
    assert "NIRCam-dark" in txt_dark


def test_r4_t06_t21_chromatic_companion_and_cluster(tmp_path: Path) -> None:
    """Verify chromatic offset, cross-compression companion, and sky_cluster_ids."""
    gy, gx = np.mgrid[:64, :64] - 31.5
    psf_sw = np.exp(-0.5 * (gx**2 + gy**2) / 1.0)
    psf_lw_shift = np.exp(-0.5 * ((gx - 2.7) ** 2 + gy**2) / 2.0)
    samp_blend = {
        "flux": torch.from_numpy(
            np.stack([20.0 * psf_sw, 20.0 * psf_lw_shift]).astype(np.float32)
        ),
        "wht": torch.ones((2, 64, 64), dtype=torch.float32),
        "stream_id": torch.tensor([0, 1], dtype=torch.long),
        "m_opt": torch.tensor(
            [[math.log(1.5 / 2.0)], [math.log(4.44 / 2.0)]], dtype=torch.float32
        ),
    }
    dr_mas, is_blend = view_run.chromatic_offset_mas(samp_blend)
    assert dr_mas > 50.0
    assert is_blend is True

    (tmp_path / "tile_f444w_sci.fits").write_bytes(b"")
    (tmp_path / "tile_f444w_wht.fits.gz").write_bytes(b"")
    assert vars(harvest_mod)["_match_weight_companion"](
        tmp_path / "tile_f444w_sci.fits"
    ) == (tmp_path / "tile_f444w_wht.fits.gz")
    cl = harmonize_mod.sky_cluster_ids(
        np.array([150.0, 150.01, 200.0]), np.array([2.0, 2.0, -5.0])
    )
    assert cl[0] == cl[1]
    assert cl[0] != cl[2]


def test_r5_wave0_e3c_and_veto_invariance() -> None:
    """Verify sparse 2-of-16 xband, F070W 3x3 PSF support, hex spokes, and veto."""
    rng = np.random.default_rng(7)
    s_pt = rng.normal(0.0, 1.0, (16, 64, 64))
    s_pt[0, 32, 32] = 20.0
    s_pt[1, 32, 32] = 20.0
    assert (
        vars(residuals_mod)["_xband_coinc_score"](
            s_pt, np.ones((64, 64), dtype=bool), 12.0
        )
        > 20.0
    )
    k = vg_mod.jwst_hex_psf_kernel(0.704, pix_arcsec=0.03)
    z_pt = np.zeros((1, 64, 64), dtype=np.float64)
    c0 = k.shape[0] // 2
    z_pt[0, 32 - c0 : 32 + c0 + 1, 32 - c0 : 32 + c0 + 1] = (
        25.0 * k / np.sqrt(np.sum(k**2))
    )
    assert bool(psf_support_mask(z_pt)[0, 32, 32]) is True
    z_cr = np.zeros((1, 64, 64), dtype=np.float64)
    z_cr[0, 32, 32] = 50.0
    assert bool(psf_support_mask(z_cr)[0, 32, 32]) is False
    arch = _blind_archive(8, seed=29)
    m1 = np.ones((8, 6), dtype=np.float32)
    x1 = stage_e34.build_physical_veto_features(replace(arch, achrom_morph=m1))
    assert x1.shape == (8, 14)
    assert np.allclose(
        x1, stage_e34.build_physical_veto_features(replace(arch, achrom_morph=m1 + 5.0))
    )


def test_r5_wave0_hex_spokes() -> None:
    """Verify multi-spoke hex guard keeps 4-spoke stars and rejects off-nuclear SNe."""
    y, x = np.mgrid[:64, :64]
    r, th = np.hypot(y - 31.5, x - 31.5), np.arctan2(y - 31.5, x - 31.5)
    star4 = (
        120.0 * np.exp(-0.5 * (r / 1.5) ** 2)
        + 12.0 * np.maximum(np.cos(6.0 * th), 0.0) ** 8 * (r > 5.0)
    ) * (x >= 20)
    sn = 80.0 * np.exp(-0.5 * (r / 2.5) ** 2) + 30.0 * np.exp(
        -0.5 * ((x - 40.5) ** 2 + (y - 31.5) ** 2)
    )
    for img, want_hi in ((star4, True), (sn, False)):
        res_a = (
            img
            - residuals_mod.azimuthal_host_subtract(img[None], np.ones((1, 64, 64)))[0]
        )
        sc = vars(stage_e34)["_hex_star_score"](
            img, res_a - float(np.median(res_a[r > 6.0])), r > 6.0
        )
        assert (sc > 0.8) if want_hi else (sc == 0.0)


def test_r5_wave0_lobo_collision_and_ci() -> None:
    """Verify Schur-LOBO same-wavelength exclusion and CI alignment."""
    rng = np.random.default_rng(19)
    lam_dup = np.array([0.810, 0.814, 1.50, 2.00, 3.56, 4.44])
    bf = np.exp(rng.normal(2.0, 0.3, size=(80, 1))) * np.linspace(1.0, 2.0, 6)
    err = np.full_like(bf, 0.2)
    lobo = manifold_mod.PhotometricLOBOModel().fit(bf, err, lam_um=lam_dup)
    # Colliding bands (0.810, 0.814) must mutually exclude each other when scoring:
    # spiking both 0.810 and 0.814 together must still trigger a strong outlier.
    q_both = bf[:2].copy()
    q_both[0, 0] *= 10.0
    q_both[0, 1] *= 10.0
    sc_both = lobo.score(q_both, err[:2])
    assert float(sc_both[0]) > float(sc_both[1]) + 3.0
    pt, lo, hi = vg_mod.field_bootstrap_ci(
        np.array([10.0, 10.0, -np.inf, -np.inf]),
        ["a", "a", "b", "b"],
        np.linspace(0.0, 1.0, 100),
        n_boot=200,
    )
    assert lo <= pt <= hi
    assert pt == pytest.approx(0.5)


def test_r5_wave0_q3_clean_evt() -> None:
    """Verify Q3 OIII routing and quarantined spike immunity on Q1/Q2/Q6."""
    rng = np.random.default_rng(105)
    sed_lnb = np.full((60, len(spectral_mod.SED_CLASS_KEYS)), -2.0, dtype=np.float32)
    sed_lnb[:12, spectral_mod.SED_CLASS_KEYS.index("oiii")] = np.linspace(3.0, 12.0, 12)
    e3c = rng.normal(1.0, 0.4, size=(60, 5)).astype(np.float32)
    e3c[0, [0, 2]] = 10.0
    quar = np.arange(60) >= 50
    base = _make_v7_channel_payload(rng, sed_lnb, e3c=e3c)
    f0 = np.zeros(60, dtype=np.intp)
    ch_clean = vars(lw_mod)["_build_v7_channel_scores"](
        base, fids=f0, strata=f0, quar=quar
    )
    poison = {**base, "e3c_scores": e3c.copy(), "u_unet": base["u_unet"].copy()}
    poison["e3c_scores"][50:] = 999.0
    poison["u_unet"][50:] = 999.0
    ch_pois = vars(lw_mod)["_build_v7_channel_scores"](
        poison, fids=f0, strata=f0, quar=quar
    )
    assert np.all(np.isfinite(ch_clean["Q3_lrd_highz"][:12]))
    for key in ("Q1_lens_arc", "Q2_transient_point", "Q6_unimagined_ood"):
        assert np.allclose(ch_clean[key][:50], ch_pois[key][:50], atol=1e-12)


def test_download_session_strips_auth_on_cross_host_redirect() -> None:
    """Verify _download_session strips Authorization on cross-host/scheme/port."""
    sess = cloud_mod._download_session()
    orig = requests.Request(
        "GET", "https://huggingface.co/f.tar", headers={"Authorization": "Bearer s"}
    ).prepare()
    resp = requests.Response()
    resp.request = orig
    for url in (
        "https://cdn-lfs.hf.co/b",
        "http://huggingface.co/f.tar",
        "https://huggingface.co:8443/f.tar",
    ):
        redir = requests.Request(
            "GET", url, headers={"Authorization": "Bearer s"}
        ).prepare()
        sess.rebuild_auth(redir, resp)
        assert "Authorization" not in redir.headers


def test_r5_cr_cross_arm_echo_and_chrom_mask() -> None:
    """Verify 1-px CR with opposite-sign cross-arm echo stays masked in E3C."""
    z_res = np.zeros((4, 32, 32), dtype=np.float64)
    z_res[0, 16, 16] = 25.0
    z_res[1, 16, 16] = -5.0  # opposite-sign cross-arm echo must not exempt CR
    psf_ok = psf_support_mask(z_res)
    assert not bool(psf_ok[0, 16, 16])
    maps = {
        "s_pt": z_res.astype(np.float32),
        "s_arc": np.zeros_like(z_res, dtype=np.float32),
        "s_arc_iso": np.zeros_like(z_res, dtype=np.float32),
        "z_chi2": np.zeros_like(z_res, dtype=np.float32),
        "s_chrom": np.where(z_res[0] > 10.0, 20.0, 0.0).astype(np.float32),
        "z_res": z_res.astype(np.float32),
    }
    mask_all = np.ones((32, 32), dtype=np.bool_)
    row = residuals_mod.summarize_e3c_v7(
        maps, near_mask=mask_all, chrom_inner_mask=mask_all
    )
    assert float(row[4]) == 0.0
    # Same-sign 2-band compact source (e.g. sharp SW star) stays exempt.
    z_star = np.zeros((4, 32, 32), dtype=np.float64)
    z_star[0, 16, 16] = 20.0
    z_star[1, 16, 16] = 18.0
    assert bool(psf_support_mask(z_star)[0, 16, 16])
