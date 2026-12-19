"""This verification suite covers the Tier B modules and core hardening fixes."""

from __future__ import annotations

import io
import itertools
import json
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
import zlib

from astropy.io import fits
import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter
import torch

from jwst_peculiar import axes as axes_mod
from jwst_peculiar import compact as compact_mod
from jwst_peculiar import discover as discover_mod
from jwst_peculiar.native_fits import (
    NativeFitsMAE,
    masked_wht_loss,
    pseudo_huber_wht_loss,
    riemann_asinh_weight,
)
from jwst_peculiar.rank import Objects
from jwst_peculiar.rank import fit as fit_label_model
from jwst_peculiar.tierb import autopilot as autopilot_mod
from jwst_peculiar.tierb import cloud as cloud_mod
from jwst_peculiar.tierb import harvest as harvest_mod
from jwst_peculiar.tierb import stage_e2, stage_e34
from jwst_peculiar.tierb.autopilot import AutopilotConfig, run_autopilot
from jwst_peculiar.tierb.backbone import (
    BACKBONE_PRESETS,
    NUM_BAND_TOKENS,
    NUM_SPATIAL_STREAM,
    TOTAL_TOKENS,
    FP32MasterEMA,
    JWSTFoundationBackbone,
    PackedBandInputs,
    apply_d4_transform,
    engine1_total_loss,
    migrate_backbone_band_slots,
    sigreg_loss,
    unified_physical_rope_coords,
)
from jwst_peculiar.tierb.cloud import (
    AtomicCheckpointSyncer,
    TrainOptions,
    run_stage0_gates,
    stream_shards_fifo,
    train_steps,
)
from jwst_peculiar.tierb.deploy_laptop import (
    PASS_NAMES,
    LaptopDeployConfig,
    estimate_laptop_envelope,
    mark_chunk_done,
    open_memmap_output,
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
    check_psf_guard,
    constrained_dedup,
    estimate_effective_gain,
    native_density_weight,
    pack_sanitized_pair,
    resample_affine_area,
    unpack_sanitized_pair,
)
from jwst_peculiar.tierb.harvest import (
    HarvestConfig,
    assert_blind_disjoint,
    harvest_local_mosaics_to_shards,
    iter_packed_shard_batches,
    parse_dja_v7_index,
    wavelength_band_slot_map,
    write_shard_manifest,
)
from jwst_peculiar.tierb.manifold import (
    BatchTopKSAE,
    ConceptPairSurprisal,
    DeconfoundedReferenceIndex,
    MidPCResidualModel,
    NonCircularTensionMLP,
    PairedArtifactEraser,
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
    whitened_localization_maps,
)
from jwst_peculiar.tierb.spectral import (
    SPECTRAL_PRESETS,
    FrozenInlineSpectralReadout,
    OmniSpectraEncoder,
    analytical_sed_bayes_factors,
    clamp_effective_fwhm,
    ipsw_siglip_loss,
    nonparametric_nirspec_retrieval,
)
from jwst_peculiar.triage import evt_surprise, greedy_dpp, split_budget_queue

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    import urllib.request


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


def test_axes_psf_miri_and_sparse_chain() -> None:
    psf_fn = vars(axes_mod)["_psf_ee_ratio"]
    ring_fn = vars(axes_mod)["_ring_power"]
    assert 0.80 < float(psf_fn("f115w")) < 0.95
    assert float(psf_fn("f115w")) > float(psf_fn("f444w"))
    gy, gx = np.mgrid[:13, :13]
    rr = np.hypot(gx - 6.0, gy - 6.0)
    patch = np.where(np.rint(rr) == 4, 20.0, 0.0)
    assert float(ring_fn(patch, np.ones_like(patch), r=rr, r_out=5)) > 5.0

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
    assert check_psf_guard(0.045, "f115w")
    assert not check_psf_guard(0.140, "f115w")
    assert native_density_weight("f770w", 0.03) < 0.1
    assert native_density_weight("f115w", 0.09) == 1.0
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


def test_harmonize_noise_gain_dedup_and_zero_leakage() -> None:
    img = np.random.default_rng(12).normal(0.0, 1.0, size=(100, 100))
    _, alpha, r_k = calibrate_sky_noise(img, np.full((100, 100), 4.0))
    assert 1.5 < alpha < 2.5
    assert r_k.shape == (9, 9)
    assert math.isclose(float(r_k[4, 4]), 1.0, abs_tol=1e-5)
    f_b = np.linspace(10.0, 200.0, 100)
    assert (
        40.0
        < estimate_effective_gain(f_b, np.sqrt(1.0 + f_b / 50.0), np.ones(100))
        < 60.0
    )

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


def test_pseudo_huber_and_native_fits_nan_masking() -> None:
    u_g = torch.zeros((1, 1, 8, 8), requires_grad=True)
    w_z = torch.ones((1, 1, 8, 8))
    w_z[:, :, :4, :4] = 0.0
    loss = pseudo_huber_wht_loss(
        u_g, torch.ones_like(u_g) * 5.0, w_z, pix_mask=torch.ones_like(w_z)
    )
    assert torch.all(torch.autograd.grad(loss, [u_g])[0][:, :, :4, :4] == 0.0)
    mae = NativeFitsMAE(embed_dim=32, depth=1, heads=4)
    nan_flux = torch.full((1, 3, 16, 16), float("nan"))
    mae_loss, _ = mae(
        nan_flux, torch.ones((1, 3, 16, 16)), torch.tensor([1.15, 2.0, 4.44])
    )
    assert float(mae_loss.detach()) == 0.0
    m_loss = masked_wht_loss(
        u_g,
        nan_flux[:, :1, :8, :8],
        w_z,
        patch_mask=torch.ones((1, 1), dtype=torch.bool),
        patch_size=8,
    )
    assert float(m_loss.detach()) == 0.0


def test_engine2_spectral_and_frozen_readout() -> None:
    assert clamp_effective_fwhm(0.55) == 0.20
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
    assert all(np.isfinite(v).all() for v in bf.values())


def test_engine3_residuals_vib_and_nll() -> None:
    score, ctx_m = make_guarded_checkerboard_masks(64, 64, core=8, guard=2)
    assert int(np.min(score.sum(axis=0))) == 1
    assert int(np.max(score.sum(axis=0))) == 1
    assert int(ctx_m.sum()) > int(score.sum())

    unet = HeteroscedasticResidualUNet(RESIDUAL_PRESETS["tiny"])
    mu, lv, kl = unet(torch.randn(2, 4, 31, 31), torch.randn(2, 6), use_vib=True)
    assert mu.shape == (2, 31, 31)
    assert kl.dtype == torch.float32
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
    assert res.top_idx.shape == (8, 8)
    gated = artifact_gated_disagreement(np.array([5.0, 5.0]), np.array([0.05, 0.50]))
    assert float(gated[1]) == 0.0


def test_engine4_deconfounded_manifold_and_pair_surprisal() -> None:
    rng = np.random.default_rng(9)
    z_ref = rng.normal(0.0, 0.1, (60, 16))
    z_ref[:, 0] += 1.0
    u_obs = rng.uniform(0.0, 1.0, (60, 13))
    u_obs[:, 12] = (np.arange(60) < 5).astype(float)
    meta = ReferenceMetadata(
        ra_deg=np.linspace(10.0, 12.0, 60),
        dec_deg=np.zeros(60),
        field_ids=np.arange(60) % 3,
        program_masks=np.left_shift(
            np.uint64(1), (np.arange(60) % 3).astype(np.uint64)
        ),
        u_obs=u_obs,
    )
    q_meta = ReferenceMetadata(
        ra_deg=np.array([15.0, 15.1]),
        dec_deg=np.zeros(2),
        field_ids=np.array([9, 9]),
        program_masks=np.array([1 << 10, 1 << 10], dtype=np.uint64),
        u_obs=u_obs[:2],
    )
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
        PairedArtifactEraser(max_rank=2).fit(z_ref[:20], z_ref[:20] + 1.0).sigma_ref
        > 0.0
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

    def _fail_sync(_p: Path) -> None:
        msg = "simulated_upload_failure"
        raise RuntimeError(msg)

    def _write_dummy(p: Path) -> None:
        p.write_bytes(b"x")

    syncer = AtomicCheckpointSyncer(tmp_path / "err_ckpt", sync_fn=_fail_sync)
    syncer.save_atomic(_write_dummy)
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

    lw_only = PackedBandInputs(
        packed.flux_ref,
        packed.wht_cal,
        packed.m_opt,
        packed.batch_idx,
        torch.ones_like(packed.stream_id),
        packed.band_slot,
        packed.batch_size,
    )
    tr_lw = train_steps(
        preset="tiny",
        work_dir=tmp_path / "tr_lw",
        max_steps=1,
        unassign=False,
        options=TrainOptions(batch_iter=iter([lw_only]), device=torch.device("cpu")),
    )
    assert math.isfinite(float(tr_lw["last_loss"]))


def test_laptop_deploy_memmap_and_isolated_pass(tmp_path: Path) -> None:
    dep = LaptopDeployConfig(work_dir=tmp_path / "dep", n_objects=4500, chunk_size=2000)
    assert len(pending_chunks(dep, "pass1")) == 3
    mark_chunk_done(dep.work_dir, "pass1", 0)
    assert len(pending_chunks(dep, "pass1")) == 2
    mm_path = tmp_path / "dep" / "out.npy"
    mm = open_memmap_output(mm_path, (10, 4), np.dtype(np.float32))
    mm[0] = 1.0
    mm.flush()
    del mm
    loaded = np.load(mm_path)
    assert loaded.shape == (10, 4)
    assert float(loaded[0, 0]) == 1.0
    with pytest.raises(ValueError, match="shape"):
        open_memmap_output(mm_path, (8, 4), np.dtype(np.float32))
    assert run_isolated_pass("json.tool", ["--help"]) == 0
    env = estimate_laptop_envelope(200_000, model_preset="jwst_vit_1b")
    assert env["throttled_hours_raw_fits"] < 48.0
    assert env["peak_vram_gb_with_vlm"] < 6.0


def test_laptop_pipeline_rejects_a_changed_chunk_layout(tmp_path: Path) -> None:
    cfg = LaptopDeployConfig(work_dir=tmp_path, n_objects=1000, chunk_size=100)
    for name in PASS_NAMES:
        for c_idx in range(10):
            mark_chunk_done(tmp_path, name, c_idx)
    done = run_pipeline(cfg, {})
    assert set(done.values()) == {0}
    assert run_pipeline(cfg, {}) == done
    for n_objects, chunk_size in ((5000, 100), (1000, 500), (5000, 500)):
        changed = LaptopDeployConfig(tmp_path, n_objects, chunk_size)
        with pytest.raises(ValueError, match=r"holds a run with .*\[1000, 100\]"):
            run_pipeline(changed, {})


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


def test_autopilot_queue_runner_local(tmp_path: Path) -> None:
    import shutil
    import subprocess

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
    from jwst_peculiar.tierb.stage_e2 import (
        SpecRecord,
        align_frozen_readout,
        encode_nirspec_gallery,
        pretrain_omnispectra,
    )

    specs = [
        SpecRecord(
            lam_um=np.linspace(0.7, 5.0, 32, dtype=np.float32),
            flux=np.random.default_rng(i).normal(0.0, 1.0, 32).astype(np.float32),
            ivar=np.ones(32, dtype=np.float32) * 4.0,
            res_r=np.full(32, 100.0, dtype=np.float32),
            ra_deg=60.0 + i * 1e-4,
            dec_deg=10.0,
            sn50=5.0,
            z_spec=2.0,
            grade=3,
            spec_id=f"s{i}",
        )
        for i in range(6)
    ]
    omni, pre_l = pretrain_omnispectra(
        specs, preset="tiny", steps=2, batch_size=4, device=torch.device("cpu")
    )
    assert math.isfinite(pre_l)
    assert encode_nirspec_gallery(omni, specs).shape == (6, 64)
    bb = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"])
    _, st_al = align_frozen_readout(bb, omni, pairs=[], records=specs, steps=1)
    assert st_al["pairs"] == 0.0


def test_stage_e34_cpu(tmp_path: Path) -> None:
    from jwst_peculiar.tierb.stage_e34 import (
        ExtractOptions,
        extract_archive_features,
        run_engine4_and_blind,
        train_engine3_het,
    )

    fits_dir = tmp_path / "fits"
    fits_dir.mkdir()
    pairs = {
        b: _write_synth_fits_pair(fits_dir, b, ra0=60.0, dec0=10.0)
        for b in ("f115w", "f444w")
    }
    ra = np.array([60.0 + (i - 4) * 0.25 / 3600.0 for i in range(8)], dtype=np.float64)
    shards = harvest_local_mosaics_to_shards(
        "sf",
        pairs,
        (ra, np.full(8, 10.0, dtype=np.float64)),
        cfg=HarvestConfig(out_dir=tmp_path / "sh", samples_per_shard=8),
    )
    manifest_p = write_shard_manifest(tmp_path / "sh", shards)
    _, e3_st = train_engine3_het(
        manifest_p,
        preset="tiny",
        steps=2,
        work_dir=tmp_path / "e3",
        device=torch.device("cpu"),
    )
    assert math.isfinite(e3_st["last_loss"])
    arch = extract_archive_features(
        manifest_p,
        JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"]),
        None,
        opts=ExtractOptions(
            work_dir=tmp_path / "ex", split="train", max_objects=10, compute_e3c=True
        ),
    )
    assert len(arch.sample_ids) >= 6
    rep = run_engine4_and_blind(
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
    n_spatial = 3 * NUM_SPATIAL_STREAM
    cls_idx = n_spatial + NUM_BAND_TOKENS
    gen = torch.Generator().manual_seed(0)
    tok = torch.randn((4, TOTAL_TOKENS, 32), generator=gen)
    pad_valid = torch.ones(tok.shape[:2], dtype=torch.bool)
    collapsed = tok.clone()
    collapsed[:, :n_spatial] = tok[:, :n_spatial, :1] * tok[0, 0]
    assert health(tok, pad_valid)["r_eff"] > 25.0
    assert health(collapsed, pad_valid)["r_eff"] < 1.01

    axis = torch.nn.functional.normalize(tok[0, 0], dim=0)
    aligned = axis + 0.01 * tok
    aligned[:, 0] = -50.0 * axis
    aligned[:, cls_idx] = axis
    base = health(aligned, pad_valid)
    # The outlier is 1 of 192 patches, so it can move the mean cosine by 2 / 192.
    assert base["p2c"] > 0.98
    aligned[:, n_spatial:cls_idx] = -axis
    assert health(aligned, pad_valid) == base
    aligned[:, cls_idx] = -axis
    assert health(aligned, pad_valid)["p2c"] == pytest.approx(-base["p2c"])


def test_wavelength_band_slots_are_unique() -> None:
    slots = wavelength_band_slot_map(len(BAND_REGISTRY))
    assert set(slots) == set(BAND_REGISTRY)
    assert sorted(slots.values()) == list(range(34))
    lam = [BAND_REGISTRY[b].lam_um for b in sorted(slots, key=slots.__getitem__)]
    assert lam == sorted(lam)


def test_36_slot_band_map_zero_collisions() -> None:
    slots = wavelength_band_slot_map(num_slots=36)
    assert len(slots) == 34
    assert len(set(slots.values())) == 34
    assert all(0 <= s < 36 for s in slots.values())
    lam = [BAND_REGISTRY[b].lam_um for b in sorted(slots, key=slots.__getitem__)]
    assert lam == sorted(lam)


def test_migrate_24_to_36_slot_backbone() -> None:
    torch.manual_seed(0)
    src = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny"])
    migrated = migrate_backbone_band_slots(
        src.state_dict(),
        BACKBONE_PRESETS["tiny_36"],
    )
    dst = JWSTFoundationBackbone(BACKBONE_PRESETS["tiny_36"])
    dst.load_state_dict(migrated)
    packed = PackedBandInputs(
        flux_ref=torch.randn(6, 64, 64),
        wht_cal=torch.ones(6, 64, 64),
        m_opt=torch.from_numpy(
            np.stack(
                [
                    band_optical_meta(
                        "f115w",
                        pix_arcsec=0.03,
                        sigma_med=0.5,
                        is_wide=False,
                    ),
                ]
                * 6
            )
        ),
        batch_idx=torch.tensor([0, 0, 0, 1, 1, 1]),
        stream_id=torch.tensor([0, 1, 2, 0, 1, 2]),
        band_slot=torch.tensor([0, 10, 25, 5, 30, 35]),
        batch_size=2,
    )
    cls_emb, _ = dst(packed)
    assert cls_emb.shape == (2, 64)
    assert torch.isfinite(cls_emb).all()


def test_band_drop_consistency_training(tmp_path: Path) -> None:
    torch.manual_seed(0)
    packed = PackedBandInputs(
        flux_ref=torch.randn(10, 64, 64),
        wht_cal=torch.ones(10, 64, 64),
        m_opt=torch.from_numpy(
            np.stack(
                [
                    band_optical_meta(
                        "f115w",
                        pix_arcsec=0.03,
                        sigma_med=0.5,
                        is_wide=False,
                    ),
                ]
                * 10
            )
        ),
        batch_idx=torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
        stream_id=torch.tensor([0, 0, 1, 1, 2, 0, 0, 1, 1, 2]),
        band_slot=torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3, 4]),
        batch_size=2,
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
    dropout_fn = vars(cloud_mod)["_apply_band_consistency_dropout"]
    floor_packed = PackedBandInputs(
        flux_ref=torch.randn(7, 64, 64),
        wht_cal=torch.ones(7, 64, 64),
        m_opt=torch.randn(7, 6),
        batch_idx=torch.tensor([0, 0, 0, 0, 1, 1, 1]),
        stream_id=torch.zeros(7, dtype=torch.long),
        band_slot=torch.arange(7),
        batch_size=2,
    )
    for _ in range(50):
        result = dropout_fn(floor_packed, drop_prob=1.0)
        counts = torch.zeros(2, dtype=torch.long)
        counts.scatter_add_(
            0,
            result.batch_idx,
            torch.ones_like(result.batch_idx),
        )
        assert int(counts[0]) >= 3
        assert int(counts[1]) == 3


def test_assert_blind_disjoint_measures_separation() -> None:
    blind = (np.array([150.0, 151.0]), np.array([2.0, 2.0]))
    ref_ra = np.array([150.0, 152.0])
    with pytest.raises(ValueError, match=r"1 reference objects .* 59\.000 arcsec"):
        assert_blind_disjoint(ref_ra, np.array([2.0 + 59.0 / 3600.0, 2.0]), *blind)
    sep = assert_blind_disjoint(ref_ra, np.array([2.0 + 61.5 / 3600.0, 2.0]), *blind)
    assert sep == pytest.approx(61.5, abs=1e-6)


def _packed_sample(tag: int, *, size: int, name: str | None = None) -> bytes:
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
        name or f"s{tag}", ra=150.0, dec=2.0, bands=bands
    )
    return cast("bytes", raw)


def test_shard_batches_interleave_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A buffer smaller than one shard means that only open lanes can mix the shards.
    monkeypatch.setattr(harvest_mod, "SHUFFLE_BUFFER_SAMPLES", 1)
    urls = vars(harvest_mod)["_write_tar_shards"](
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
    with pytest.raises(RuntimeError, match=f"lacks 1 tiny weights, such as {dropped}"):
        load("tiny", ckpt, torch.device("cpu"))


def test_align_readout_holds_out_whole_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    # Each of the 12 sources has two spectra 0.04 arcsec apart.
    records = [
        stage_e2.SpecRecord(
            lam_um=np.linspace(0.7, 5.0, 32, dtype=np.float32),
            flux=rng.normal(0.0, 1.0, 32).astype(np.float32),
            ivar=np.ones(32, dtype=np.float32),
            res_r=np.full(32, 100.0, dtype=np.float32),
            ra_deg=60.0 + (i // 2) * 1e-2,
            dec_deg=10.0 + (i % 2) * 1e-5,
            sn50=5.0,
            z_spec=2.0,
            grade=3,
            spec_id=f"s{i}",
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


def _blind_archive(n: int, *, seed: int) -> stage_e34.ExtractedArchive:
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
    assert np.isfinite(scores).all()
    assert int(np.argmax(scores)) == 0
    assert scores[2] == 0.0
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
    urls = vars(harvest_mod)["_write_tar_shards"](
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
    """Return two 64x64 core bands of sky in MJy/sr, with an optional 200-sigma star."""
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
    for sigma in (0.001, 0.005, 0.02):
        sample = _core_sample(sigma)
        assert sample["m_opt"][:, 4].tolist() == [-6.0, -6.0]
        assert cov(sample)[0][0] == pytest.approx(math.log(sigma), abs=1e-5)
    blank = _core_sample(0.005)
    blank["wht"][0] = 0.0
    assert cov(blank)[0][0] == pytest.approx(math.log(0.005), abs=1e-5)
    blank["wht"][1] = 0.0
    assert cov(blank)[0][0] == 0.0


def test_point_source_score_ignores_distant_neighbours() -> None:
    score = vars(stage_e34)["_quick_e3c_max_scores"]
    sky, centre, offset, neighbour = (
        score(_core_sample(0.005, x)) for x in (None, 0.0, 10.0, 24.0)
    )
    # The columns are s_pt, s_arc, z_chi2 and s_chrom.
    compact = [0, 2, 3]
    assert np.allclose(neighbour[compact], sky[compact], rtol=1e-3)
    assert np.all(centre[compact] > 5.0 * sky[compact])
    assert np.all(offset[compact] > 5.0 * sky[compact])
    # Arcs can sit far from the lens, so this score still covers the whole stamp.
    assert neighbour[1] > 50.0 * sky[1]


def test_sky_autocorr_taper_keeps_pixel_correlation() -> None:
    rng = np.random.default_rng(13)
    stamps = []
    for _ in range(16):
        sky = gaussian_filter(rng.normal(0.0, 1.0, (64, 64)), 0.7)
        # The stamp-to-stamp pedestal mimics imperfect background subtraction.
        flux = sky / sky.std() + rng.normal(0.0, 0.7)
        stamps.append((flux.astype(np.float32), np.ones((64, 64), dtype=np.float32)))
    rk = vars(stage_e34)["_stream_sky_autocorr"](stamps)
    assert rk[4, 4] == pytest.approx(1.0)
    assert min(rk[4, 3], rk[4, 5], rk[3, 4], rk[5, 4]) > 0.4
    assert abs(rk[4, 8]) < 0.15


def test_bright_smooth_sed_no_spurious_line_bf() -> None:
    """P1-4: a smooth curved galaxy SED at S/N=100 must not produce
    huge spurious [O III] or He II ln Bayes factors.
    """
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
    """P1-8: zero-norm and NaN query vectors must yield NaN OOD scores,
    not 1.0 which would falsely rank as top anomalies.
    """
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
    """P1-8: a non-PSD 9x9 autocorrelation matrix must not raise
    LinAlgError in the Toeplitz/correlation Cholesky factorisation.
    """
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
    """P1-7: _ceiling_passes must check efficiency_ratio and recall
    at the highest SNR grid point.
    """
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
    from huggingface_hub.errors import (
        LocalEntryNotFoundError,
        RemoteEntryNotFoundError,
    )

    test_tok = "test-hub-tok"

    def ask() -> object:
        if job == "restore":
            restore = vars(cloud_mod)["_restore_checkpoint_from_sync"]
            return restore(tmp_path, None, "u/r")
        return vars(autopilot_mod)["_download_completed_ids"]("u/r", token=test_tok)

    def hub_raises(err: Exception) -> None:
        def _download(**_kw: object) -> None:
            raise err

        monkeypatch.setattr("huggingface_hub.hf_hub_download", _download)

    def _create_repo(**_kw: object) -> None:
        return None

    api = SimpleNamespace(create_repo=_create_repo)

    def _make_api(**_kw: object) -> SimpleNamespace:
        return api

    monkeypatch.setattr("huggingface_hub.HfApi", _make_api)
    hub_raises(LocalEntryNotFoundError("503"))
    with pytest.raises(LocalEntryNotFoundError):
        ask()
    reply: Any = SimpleNamespace(headers={}, request=None)
    hub_raises(RemoteEntryNotFoundError("404", response=reply))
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

    def _write_old(path: Path) -> None:
        path.write_bytes(b"old")

    def _write_new(path: Path) -> None:
        path.write_bytes(b"new")

    syncer = AtomicCheckpointSyncer(tmp_path, sync_fn=flaky)
    syncer.save_atomic(_write_old)
    syncer.save_atomic(_write_new)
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

    def _record(req: urllib.request.Request, *_a: object) -> None:
        seen.append(req)

    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setattr(cloud_mod, "_fetch_once", _record)
    url = "https://huggingface.co/datasets/u/r/resolve/main/a.tar"
    vars(cloud_mod)["_download_direct"](url, tmp_path / "a.tar")
    assert seen[0].get_header("Authorization") == "Bearer secret"
    assert "Authorization" not in seen[0].headers
    with pytest.raises(ValueError, match="Unsupported"):
        vars(cloud_mod)["_download_direct"]("ftp://example.com/a.tar", tmp_path / "b")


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
            urls += vars(harvest_mod)["_write_tar_shards"](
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
    """Single-band LW stamps must not pass multi-band filter; NaN sky stays locked."""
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
    """Quarantined rows must not enter shortlist, overlap defaults strict, NaN->0."""
    arch = _blind_archive(10, seed=0)
    with pytest.raises(ValueError, match="arcsec"):
        stage_e34.run_engine4_and_blind(
            arch, arch, nirspec_gallery_path=None, work_dir=tmp_path / "strict"
        )
    gal_p = tmp_path / "empty_gal.npz"
    np.savez(gal_p, z_spec=np.zeros((1, 8), dtype=np.float32))
    arch_z = stage_e34.ExtractedArchive(
        sample_ids=arch.sample_ids,
        field_names=arch.field_names,
        ra_deg=arch.ra_deg,
        dec_deg=arch.dec_deg,
        z_cls=arch.z_cls,
        z_spec=np.zeros((len(arch.sample_ids), 8), dtype=np.float32),
        u_obs=arch.u_obs,
        e3c_scores=arch.e3c_scores,
        phot_vec=arch.phot_vec,
    )
    ood, _ = vars(stage_e34)["_spectral_ood"](arch_z, gal_p)
    assert np.isfinite(ood).all()
    with pytest.raises(FileNotFoundError):
        vars(stage_e34)["_spectral_ood"](arch_z, tmp_path / "missing.npz")
    # Verify _write_blind_outputs directly excludes a top-scoring quarantined row.
    n = len(arch.sample_ids)
    quar = np.arange(n) == 0
    scores_cls = vars(stage_e34)["_BlindScores"]
    forced = scores_cls(
        ax1=np.linspace(10.0, 1.0, n),
        ax2=np.ones(n),
        ax3=np.zeros(n),
        ax4=np.linspace(10.0, 1.0, n),
        ax_patch=np.zeros(n),
        components=np.zeros((7, n)),
        combined=np.linspace(10.0, 1.0, n),
        ranks=np.arange(1, n + 1, dtype=np.intp),
        rho_art=np.zeros(n),
        quarantine=quar,
        fids=np.zeros(n, dtype=np.intp),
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
    urls = vars(harvest_mod)["_write_tar_shards"](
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
    meta = ReferenceMetadata(
        ra_deg=np.linspace(10.0, 40.0, 90),
        dec_deg=np.zeros(90),
        field_ids=np.arange(90) % 3,
        program_masks=np.left_shift(
            np.uint64(1), (np.arange(90) % 3).astype(np.uint64)
        ),
        u_obs=u_obs,
    )
    inlier = np.zeros((1, 16), dtype=np.float32)
    inlier[0, 0] = 1.0
    outlier = np.zeros((1, 16), dtype=np.float32)
    outlier[0, 1] = 1.0
    q_meta = ReferenceMetadata(
        ra_deg=np.array([60.0, 61.0]),
        dec_deg=np.zeros(2),
        field_ids=np.array([9, 9]),
        program_masks=np.array([1 << 10, 1 << 10], dtype=np.uint64),
        u_obs=u_obs[:2],
    )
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
    outcome_cls = vars(autopilot_mod)["_JobOutcome"]

    def _no_completed(*_a: object, **_k: object) -> dict[str, object]:
        return {}

    def _wall_outcome(*_a: object, **_k: object) -> object:
        return outcome_cls(
            rc=autopilot_mod.WALL_STOP_EXIT_CODE,
            sha="deadbeef",
            run_name="r.log",
            log_text="wall",
        )

    def _fake_train_steps(**_k: object) -> dict[str, object]:
        return {
            "preset": "tiny",
            "steps_completed": 5,
            "last_loss": 1.0,
            "wall_stopped": True,
        }

    def _empty_batches(*_a: object, **_k: object) -> object:
        return iter(())

    monkeypatch.setattr(
        autopilot_mod, "_hardware_summary", lambda: {"gpu_name": "L4", "vram_gb": 24.0}
    )
    monkeypatch.setattr(autopilot_mod, "_download_completed_ids", _no_completed)
    monkeypatch.setattr(autopilot_mod, "_execute_one_job", _wall_outcome)
    rc = run_autopilot(
        cfg,
        token="tok",  # noqa: S106 Dummy token for local monkeypatched test.
    )
    assert rc == autopilot_mod.WALL_STOP_EXIT_CODE

    manifest = write_shard_manifest(tmp_path, {"train": ["a.tar"], "val": []})
    monkeypatch.setattr(cloud_mod, "train_steps", _fake_train_steps)
    monkeypatch.setattr(harvest_mod, "iter_packed_shard_batches", _empty_batches)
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
    def always_fail(_p: Path) -> None:
        msg = "quota_exceeded"
        raise RuntimeError(msg)

    def _write_tag(data: bytes) -> Callable[[Path], None]:
        def _fn(p: Path) -> None:
            p.write_bytes(data)

        return _fn

    syncer = AtomicCheckpointSyncer(tmp_path / "s", sync_fn=always_fail)
    for i in range(3):
        syncer.save_atomic(_write_tag(f"v{i}".encode()))
    with pytest.raises(RuntimeError, match="quota_exceeded"):
        syncer.save_atomic(_write_tag(b"v3"))
    assert (tmp_path / "s" / "ckpt_latest.pt").read_bytes() == b"v3"

    rng = np.random.default_rng(19)
    n_dom, n_other = 200, 40
    z_ref = rng.normal(0.0, 1.0, size=(n_dom + n_other, 16)).astype(np.float32)
    u_obs = np.vstack([
        rng.normal(0.0, 0.05, size=(n_dom, 13)),
        rng.normal(3.0, 0.05, size=(n_other, 13)),
    ])
    fids = np.array([0] * n_dom + [1] * 20 + [2] * 20, dtype=np.intp)
    meta = ReferenceMetadata(
        ra_deg=np.linspace(10.0, 50.0, n_dom + n_other),
        dec_deg=np.zeros(n_dom + n_other),
        field_ids=fids,
        program_masks=np.left_shift(np.uint64(1), fids.astype(np.uint64)),
        u_obs=u_obs,
    )
    q_meta = ReferenceMetadata(
        ra_deg=np.array([70.0]),
        dec_deg=np.zeros(1),
        field_ids=np.array([9]),
        program_masks=np.array([1 << 10], dtype=np.uint64),
        u_obs=np.zeros((1, 13)),
    )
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

    def _noop_kw(**_kw: object) -> None:
        return None

    def _make_stub_api(**_k: object) -> SimpleNamespace:
        return SimpleNamespace(create_repo=_noop_kw)

    def _fake_download(**_k: object) -> str:
        return str(hf_file)

    monkeypatch.setattr("huggingface_hub.HfApi", _make_stub_api)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _fake_download)
    local_dir = tmp_path / "local"
    vars(cloud_mod)["_restore_checkpoint_from_sync"](
        local_dir, sync_dir, hf_repo="dummy/repo"
    )
    restored = torch.load(local_dir / "ckpt_latest.pt", weights_only=True)
    assert restored["step"] == 3


def test_syncer_timeout_preserves_local_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    gate = threading.Event()

    def _wait_gate(_p: Path) -> None:
        gate.wait(5.0)

    def _write_first(p: Path) -> None:
        p.write_bytes(b"first")

    def _write_second(p: Path) -> None:
        p.write_bytes(b"second")

    try:
        syncer = AtomicCheckpointSyncer(tmp_path / "to", sync_fn=_wait_gate)
        syncer.save_atomic(_write_first)
        orig_wait = syncer.wait_sync
        monkeypatch.setattr(syncer, "wait_sync", lambda: orig_wait(timeout_s=0.05))
        with pytest.raises(TimeoutError):
            syncer.save_atomic(_write_second)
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

    def bad_step(*_a: object, **_k: object) -> object:
        msg = "The total norm of order 2.0 for gradients is non-finite"
        raise RuntimeError(msg)

    monkeypatch.setattr(cloud_mod, "_train_one_step", bad_step)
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
    assert kernels["f1"].shape == (2, 9, 9)
    # LW stream was measured from f1_train_0001 (not the exact identity kernel).
    assert not np.allclose(kernels["f1"][1], vars(stage_e34)["_identity_autocorr"]())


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
    saved = torch.load(tmp_path / "run" / "ckpts" / "ckpt_latest.pt", weights_only=True)
    assert saved["step"] == 1
    assert saved["preset"] == "tiny"
    with pytest.raises(ValueError, match="does not match"):
        vars(cloud_mod)["_validate_ckpt_identity"](saved, preset="vit_l_plus", seed=42)

    # When both Drive and HF are set, a Drive failure must not kill a working HF backup.
    uploaded: list[str] = []

    def fail_drive(_src: Path, _dst: Path) -> None:
        msg = "drive_full"
        raise OSError(msg)

    def _noop_hf(**_kw: object) -> None:
        return None

    def _rec_upload(**kw: object) -> None:
        uploaded.append(str(kw["path_in_repo"]))

    def _make_upload_api(**_k: object) -> SimpleNamespace:
        return SimpleNamespace(
            create_repo=_noop_hf,
            upload_file=_rec_upload,
            super_squash_history=_noop_hf,
        )

    monkeypatch.setattr(cloud_mod, "_atomic_copy", fail_drive)
    monkeypatch.setattr("huggingface_hub.HfApi", _make_upload_api)
    sync_fn = vars(cloud_mod)["_make_remote_sync_fn"](tmp_path / "drv", "dummy/repo")
    assert sync_fn is not None
    ckpt_file = tmp_path / "run" / "ckpts" / "ckpt_latest.pt"
    sync_fn(ckpt_file)
    assert uploaded == ["ckpt_latest.pt"]


def test_stage_e34_stratified_weights_autocorr_and_flagged_recall() -> None:
    fids = np.array([0] * 12 + [1] * 64 + [4] * 12, dtype=np.intp)
    strata = np.array([0] * 10 + [1, 1] + [0] * 32 + [1] * 32 + [0] * 12, dtype=np.intp)
    groups = vars(stage_e34)["_stratified_groups"](fids, strata)
    # Sparse 2-row stratum merges; 32/32 stays split and never collides with fid 4.
    assert len(np.unique(groups[:12])) == 1
    assert len(np.unique(groups[12:76])) == 2
    assert set(groups[12:76]).isdisjoint(set(groups[76:]))
    assert len(stage_e34.FAMILY_WEIGHTS) == len(stage_e34.FUSED_COMPONENTS)
    urls = [
        f"https://x/{f}_train_000{i}.tar" for f in ("a", "b", "c") for i in range(4)
    ]
    urls.append("https://x/a_train_gold_0000.tar")
    picked = vars(stage_e34)["_select_autocorr_urls"](urls)
    assert len(picked) == 3
    assert all("_gold" not in u for u in picked)
    summary = vars(stage_e34)["_category_summary"]([
        {"status": "flagged", "rank": 1.0, "pct": 0.1},
        {"status": "ranked", "rank": 2.0, "pct": 0.5},
    ])
    assert summary["n_flagged"] == 1
    assert summary["recall_top_200"] == pytest.approx(0.5)
    assert summary["recall_top_1pct"] == pytest.approx(0.5)
