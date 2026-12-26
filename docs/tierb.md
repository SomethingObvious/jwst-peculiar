# Tier B Multi-Engine Anomaly Discovery Modules

`jwst_peculiar.tierb` implements the multi-engine Tier B pipeline for JWST anomaly discovery. It is built for hosted Google Colab BF16 training (`vit_l_plus_36` and `jwst_vit_1b`) and local GPU inference. Tier B has not yet completed a scored test like those in [results.md](results.md).

## Architecture

1. **Radiometric Harmonisation and Zero-Leakage Splits (`jwst_peculiar.tierb.harmonize`)**
   - A 34-entry static optical registry covers 24 NIRCam SW/LW and 9 harvestable MIRI imaging filters (`f2550w` and `f2550wr` share identical optical constants).
   - `resample_affine_area` performs ROI-sliced rotated-subcell affine resampling with repeated-source-pixel variance multiplicity.
   - `calibrate_sky_noise` computes depth-quartile sky-noise calibration and the 9x9 empirical drizzle autocorrelation $\hat{R}_k$.
   - `pack_sanitized_pair` and `unpack_sanitized_pair` implement the sanitised FP24+BF16 storage codec. Shards store `MJy/sr` and unpack to canonical `nJy` per 0.03-arcsec pixel with recomputed `m_opt[4]` depth.
   - `SplitManifest` holds out four sky cones from Tier B training (PRIMER-COSMOS, Abell 2744, WHL0137 / Sunrise, and SMACS 0723, all previously examined by Tier A) with 60-arcsec lockout dead zones and 10-arcsec train/val boundary exclusion (`constrained_dedup` is available as a helper for multi-survey catalogues).

2. **Engine 1: Variable-Band Foundation Backbone (`jwst_peculiar.tierb.backbone`)**
   - `PackedFilmDofaStem` pairs a non-overlapping 2x2 stride-2 stem with 2D physical Axial RoPE at a unified 0.24-arcsec cadence (`T = 224` for `vit_l_plus`, `T = 236` for `vit_l_plus_36` and `jwst_vit_1b`), leak-free visible band pooling, and mask-token spatial occlusion.
   - `JWSTFoundationBackbone` uses pre-RMSNorm SwiGLU blocks, QK-RMSNorm, LayerScale, optional gradient checkpointing, an asymmetric `JEPAPredictor`, a masked `PixelReconstructionDecoder`, and a frozen `flux_unit_njy` marker that rejects legacy `MJy/sr` checkpoints.
   - `FP32MasterEMA` stores serialisable FP32 master shadow weights so BF16 EMA updates do not freeze at $\tau = 0.9998$.
   - `engine1_total_loss` combines JEPA latent prediction, depth-invariant `pseudo_huber_wht_loss`, and LeJEPA trapezoidal `sigreg_loss`. Training applies 35% paired filter dropout (hiding LW core and wide twins together) and supports optional `--optim adamw8bit` so `jwst_vit_1b` fits on 22 GB L4 GPUs alongside A100, H100, and Blackwell (`sm_120`) GPUs.

3. **Engine 2: Frozen Spectral Readout and Analytical SED Bayes Factors (`jwst_peculiar.tierb.spectral`)**
   - `OmniSpectraEncoder` applies continuous $\log \lambda$-RoPE (`[1, 3000]` frequency bank) over inverse-variance rebinned NIRSpec spectra (up to 512 bins in `stage_e2`).
   - `FrozenInlineSpectralReadout` uses multi-head attentive pooling over detached backbone layers with zero gradient flow into Engine 1.
   - `nonparametric_nirspec_retrieval` runs chunked float32 Top-K cosine retrieval.
   - `analytical_sed_bayes_factors` computes vectorised BIC/Laplace marginal Bayes factors for LRDs, 500 to 1300 K brown dwarfs, $z > 10$ dropouts, Balmer breaks, `[O III]`, and He II 1640 photometric excess with exact $1/\Delta\lambda$ line-excess KKT fits.

4. **Engine 3: Host Subtraction, Heteroscedastic U-Net, and Pre-Whitened 3C Maps (`jwst_peculiar.tierb.residuals`)**
   - `azimuthal_host_subtract` is an $O(C H W)$ radial-median host estimator with inner-core extrapolation that partly preserves short-wavelength (e.g. F115W) nuclear transients.
   - `HeteroscedasticResidualUNet` is a 4-stage ConvNeXt-U-Net (`het_35m`, ~21.0M parameters, and `het_75m`, ~74.5M parameters) trained with 2-pixel PSF-guarded checkerboard masking in canonical `nJy` and run in `channels_last` NHWC on CUDA.
   - `whitened_localization_maps` provides Fourier-domain pre-whitened matched filters for point transients (`s_pt`) and 8-angle Einstein arcs (`s_arc`), Cholesky inter-angle null calibration, Bartlett finite-box Satterthwaite `z_chi2`, and studentized log-linear chromatic excess (`s_chrom`).

5. **Engine 4: Artefact Steering, SAE, Deconfounded Manifold, and Multi-Epoch Vetting (`jwst_peculiar.tierb.manifold`, `jwst_peculiar.tierb.multi_epoch`)**
   - `BatchTopKSAE` trains unit-norm decoder columns with dead-latent AuxK revival, residual-preserving `rho_art`, and sparse top-k steering.
   - `ConceptPairSurprisal` uses sparse-matrix co-occurrence and exact hypergeometric tail filtering for cross-regime rarities.
   - `DeconfoundedReferenceIndex`, `MidPCResidualModel`, and grouped `NonCircularTensionMLP` score cross-survey novelty and colour-morphology tension (the MIRI tension axis uses matched-beam `F770W`/`F444W` at 0.36 arcsec, since `F770W` is the standard MIRI band across DJA reference fields).
   - `jwst_peculiar.tierb.multi_epoch` provides local affine anchor registration, floored and leave-one-programme-out proper-motion fitting, fixed-aperture dimming estimates, and dual-band transient vetting.

## Hosted Colab and Laptop Runners

### Stage 0 Smoke Gates

Run [tierb_stage0_smoke.ipynb](../colab/tierb/tierb_stage0_smoke.ipynb) or (gate `0.4` requires a CUDA GPU, and GPUs below 70 GiB VRAM need `--grad-checkpointing`):

```
python -m jwst_peculiar.tierb.cloud stage0 --work-dir /content/tierb_s0 --gates 0.2,0.3,0.4,0.5 --grad-checkpointing
```

### Stage 0 DJA v7 and Local Mosaic Harvester (CPU High-RAM)

- Run [tierb_stage0_harvest.ipynb](../colab/tierb/tierb_stage0_harvest.ipynb) or `python -m jwst_peculiar.tierb.harvest --out-dir /content/drive/MyDrive/jwst_tierb_shards --max-fields 8`. It prints `train_objects` and `val_objects`. Pass `--max-sources-per-field 0` to keep all sources.
- For the four Tier B holdout cones (PRIMER-COSMOS, Abell 2744, Sunrise, and SMACS 0723, previously examined by Tier A), harvest each cone with `--blind` and its field names to write `blind_manifest.json`. For PRIMER-COSMOS, pass `--blind --fields primer-cosmos-east,primer-cosmos-west --max-sources-per-field 0`.
- For local mosaics (such as MINERVA), pass `--local-dir <dir> --local-field <name> --blind-all --max-sources-per-field 0` with `--coords <table.csv|.fits>` (required to include faint or MIRI-only catalogue detections). A 200k-source, 16-band survey uses roughly 60 GiB of shards plus similar temporary space, so harvest one field per command.
- DJA v7 training shards include UDS, EGS, and GOODS-N outside the four holdout cones, so MINERVA scores on overlapping fields are not blind to the Engine 1 backbone.
- When using `--hf-shard-repo` (or `TIERB_HF_SHARD_REPO` in the Stage 1 notebook) instead of Drive, upload the `.tar` shards and a `shard_manifest.json` pointing to `https://huggingface.co/datasets/...`. `HF_TOKEN` needs write access. Set `HF_TOKEN_EXT` and `HF_TOKEN_EXT_USER` as environment variables when reading or writing a second Hugging Face account (Colab Secrets only loads `HF_TOKEN` automatically).

### Stage 1 Training (L4, A100, or H100)

- Run [tierb_stage1_train.ipynb](../colab/tierb/tierb_stage1_train.ipynb) (auto-enables `--grad-checkpointing` below 70 GiB VRAM) or:
  `python -m jwst_peculiar.tierb.cloud train --preset vit_l_plus_36 --max-steps 29000 --batch-size 8 --grad-accum-steps 8 --grad-checkpointing --work-dir /content/tierb_run --sync-dir /content/drive/MyDrive/jwst_tierb_ckpts_vit_l_plus_36_njy_29000 --shard-manifest /content/drive/MyDrive/jwst_tierb_shards/shard_manifest.json`
- Pass the final `--max-steps` from step 0 so the 11-hour wall stop resumes along one cosine LR schedule.
- Train additional independent seeds with distinct `--seed` values in separate `--work-dir`, `--sync-dir`, and `--hf-repo` paths for the multi-backbone (`N >= 2`) ensemble.
- Start canonical `nJy` training in fresh directories and repos. To resume a legacy `MJy/sr` checkpoint in the Stage 1 notebook, set `TIERB_GIT_REF=legacy-mjysr-fcb7962`, `TIERB_SYNC_DIR=/content/drive/MyDrive/jwst_tierb_ckpts` (plus `TIERB_HF_REPO` if backed up to HF), and match `TIERB_PRESET`, `TIERB_MAX_STEPS`, `TIERB_SEED`, `TIERB_BATCH_SIZE`, `TIERB_GRAD_ACCUM`, and `TIERB_BAND_DROP_PROB` to the original run. The legacy tag's autopilot syncs `main`, so use the Stage 1 notebook for pinned legacy resumes.

### Engine 2, Engine 3, and Engine 4

- **Engine 2 Spectral Alignment (optional, user-supplied NIRSpec archive):** `python -m jwst_peculiar.tierb.stage_e2 --backbone-preset vit_l_plus_36 --backbone-ckpt <ckpt> --img-manifest <img_manifest> --nirspec-manifest <nirspec_manifest> --work-dir <dir>` (where `<nirspec_manifest>` is `{"train": ["file:///...tar", "https://..."]}` of `.npz` spectra containing `lam_um`, `flux`, `ivar`, `res_r`, `ra_deg`, `dec_deg`, `sn50`, `z_spec`, `grade`, and `spec_id`).
- **Engine 3 Residual U-Net:** `python -m jwst_peculiar.tierb.stage_e34 engine3 --img-manifest <ref_manifest> --work-dir <e3_dir> --steps 10000 --seed 42`. It exports `het_35m_bf16.safetensors` for seed 42 or `het_35m_s43_bf16.safetensors` for `--seed 43`, with `flux_unit=nJy` metadata. Multi-U-Net ensembles require distinct seeds.
- **Engine 4 Holdout Scoring:** `python -m jwst_peculiar.tierb.stage_e34 engine4_blind --preset vit_l_plus_36 --backbone-ckpt <ckpt> --img-manifest <ref_manifest> --blind-manifest <blind_manifest> --work-dir <dir>`. Pass `--drop-ref-overlap` when reference and target surveys share sky (such as MINERVA), `--gold-catalog <gold.json>` to report known-target recovery, and optionally `--e2-ckpt <e2_ckpt> --nirspec-gallery <gallery.npz>` for `ax3` (excluded from the combined ranking).

### Opening Runs in the Viewer and Local Laptop Deployment

- **Viewer:** `python -m jwst_peculiar.tierb.view_run --work-dir <dir> --blind-manifest <blind_manifest> --out <view_dir>`, then `jwst-peculiar view <view_dir>/view.yaml`. It opens `ensemble_scores.npz` and `ensemble_queue.csv` automatically when present, or single-seed `blind_scores.npz` and `blind_discovery_report.json`. Pass `--redshifts <z.csv>` (with `ra`, `dec`, and `z_phot`) to attach photometric redshifts.
- **Local Laptop Deployment (`jwst_peculiar.tierb.deploy_laptop`):** Isolated three-pass inference (`pass1_backbone`, `pass3_residuals_3c`, `pass4b_manifold_triage`) defaults to `WDDM_VRAM_FRACTION = 0.88` (up to `0.92`), full 8-way dihedral D4 TTA (`"tta_views": 8`), `N >= 2` distinct backbone seeds with majority quarantine, and C1-gated `het_35m` or `het_75m` U-Nets (`"unet_preset"`). Overlapping reference rows within 60 arcsec of blind sky are dropped by default unless `"strict_blind": true` is set (which aborts instead). Place `ensemble.json` in `--work-dir` using forward slashes on Windows:

```json
{
  "preset": "jwst_vit_1b",
  "unet_preset": "het_75m",
  "tta_views": 8,
  "max_ref": 200000,
  "backbones": ["C:/jwst/seed0_bf16.safetensors", "C:/jwst/seed1_bf16.safetensors"],
  "unets": ["C:/jwst/het_75m_s42_bf16.safetensors"],
  "ref": "C:/jwst/ref_manifest.json",
  "blind": "C:/jwst/blind_manifest.json",
  "strict_blind": false
}
```

Rewrite any Colab `file:///content/...` entries in the local manifests to `file:///C:/...`, then run `python -m jwst_peculiar.tierb.deploy_laptop --work-dir <work_dir> --n-objects <blind_count>`, using `train_objects` from `harvest --blind` (`--chunk-size 0` runs in one global pass).
