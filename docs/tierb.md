# Tier B Multi-Engine Anomaly Discovery Modules

`jwst_peculiar.tierb` implements a physics-calibrated multi-engine architecture for JWST anomaly discovery. It is built for hosted Google Colab BF16 training (`vit_l_plus_36` and `jwst_vit_1b`) and local GPU inference. Tier B has not yet completed a scored test like those in [results.md](results.md).

## Architecture

1. **Radiometric Harmonisation and Zero-Leakage Splits (`jwst_peculiar.tierb.harmonize`)**
   - 34-entry static optical registry covering 24 NIRCam SW/LW and 9 harvestable MIRI imaging filters (`f2550w` and `f2550wr` share identical optical constants).
   - ROI-sliced rotated-subcell affine resampling (`resample_affine_area`) with repeated-source-pixel variance multiplicity.
   - Depth-quartile sky-noise calibration (`calibrate_sky_noise`) and 9x9 empirical drizzle autocorrelation $\hat{R}_k$.
   - Sanitised FP24+BF16 storage codec (`pack_sanitized_pair` and `unpack_sanitized_pair`); shards store `MJy/sr` and unpack to canonical `nJy` per 0.03-arcsec pixel with recomputed `m_opt[4]` depth.
   - `SplitManifest` holding out four sky cones from Tier B training (PRIMER-COSMOS, Abell 2744, WHL0137 / Sunrise, and SMACS 0723, all previously examined by Tier A) with 60-arcsec lockout dead zones and 10-arcsec train/val boundary exclusion (`constrained_dedup` is available as a helper for multi-survey catalogues).

2. **Engine 1: Variable-Band Foundation Backbone (`jwst_peculiar.tierb.backbone`)**
   - `PackedFilmDofaStem` with a non-overlapping 2x2 stride-2 stem, 2D physical Axial RoPE at a unified 0.24-arcsec cadence (`T = 224` for `vit_l_plus`, `T = 236` for `vit_l_plus_36` and `jwst_vit_1b`), leak-free visible band pooling, and mask-token spatial occlusion.
   - `JWSTFoundationBackbone` with pre-RMSNorm SwiGLU blocks, QK-RMSNorm, LayerScale, optional gradient checkpointing, an asymmetric `JEPAPredictor`, a masked `PixelReconstructionDecoder`, and a frozen `flux_unit_njy` marker that rejects legacy `MJy/sr` checkpoints.
   - `FP32MasterEMA` storing serializable FP32 master shadow weights so BF16 EMA updates do not freeze at $\tau = 0.9998$.
   - `engine1_total_loss` combining JEPA latent prediction, depth-invariant `pseudo_huber_wht_loss`, and LeJEPA trapezoidal `sigreg_loss`.

3. **Engine 2: Frozen Spectral Readout and Analytical SED Bayes Factors (`jwst_peculiar.tierb.spectral`)**
   - `OmniSpectraEncoder` with continuous $\log \lambda$-RoPE (`[1, 3000]` frequency bank) over inverse-variance rebinned NIRSpec spectra (up to 512 bins in `stage_e2`).
   - `FrozenInlineSpectralReadout` using multi-head attentive pooling over detached backbone layers with zero gradient flow into Engine 1.
   - `nonparametric_nirspec_retrieval` for chunked float32 Top-K cosine retrieval.
   - `analytical_sed_bayes_factors` computing vectorised BIC/Laplace marginal Bayes factors for LRDs, 500 to 1300 K brown dwarfs, $z > 10$ dropouts, Balmer breaks, `[O III]`, and He II 1640 photometric excess with exact $1/\Delta\lambda$ line-excess KKT fits.

4. **Engine 3: Host Subtraction, Heteroscedastic U-Net, and Pre-Whitened 3C Maps (`jwst_peculiar.tierb.residuals`)**
   - `azimuthal_host_subtract`, an $O(C H W)$ radial-median host estimator with inner-core extrapolation that preserves nuclear transients.
   - `HeteroscedasticResidualUNet`, a 4-stage ConvNeXt-U-Net (`het_35m`, ~21.0M parameters) trained with 2-pixel PSF-guarded checkerboard masking in canonical `nJy`.
   - `whitened_localization_maps` providing Fourier-domain pre-whitened matched filters for point transients (`s_pt`) and 8-angle Einstein arcs (`s_arc`), Cholesky inter-angle null calibration, Bartlett finite-box Satterthwaite `z_chi2`, and studentised log-linear chromatic excess (`s_chrom`).

5. **Engine 4: Artefact Steering, SAE, and Deconfounded Manifold (`jwst_peculiar.tierb.manifold`)**
   - `BatchTopKSAE` with unit-norm decoder columns, dead-latent AuxK revival, residual-preserving `rho_art`, and sparse top-k steering.
   - `ConceptPairSurprisal` using sparse-matrix co-occurrence and exact hypergeometric tail filtering for cross-regime rarities.
   - `DeconfoundedReferenceIndex`, `MidPCResidualModel`, and grouped `NonCircularTensionMLP`.

## Hosted Colab and Laptop Runners

- **Stage 0 Smoke Gates:** [tierb_stage0_smoke.ipynb](../colab/tierb/tierb_stage0_smoke.ipynb) or `python -m jwst_peculiar.tierb.cloud stage0 --work-dir /content/tierb_s0 --gates 0.2,0.3,0.4,0.5`.
- **Stage 0 DJA v7 Harvester (CPU High-RAM):** [tierb_stage0_harvest.ipynb](../colab/tierb/tierb_stage0_harvest.ipynb) or `python -m jwst_peculiar.tierb.harvest --out-dir /content/drive/MyDrive/jwst_tierb_shards --max-fields 8` (prints `train_objects` and `val_objects`; for shards inside the four Tier B holdout cones, namely PRIMER-COSMOS, Abell 2744, Sunrise, and SMACS 0723, which were previously examined by Tier A, run with `--blind --fields primer-cosmos-east,primer-cosmos-west --max-sources-per-field 0` to write `blind_manifest.json`). When using `--hf-shard-repo` instead of Drive, upload the `.tar` shards and a `shard_manifest.json` whose URLs point to their `https://huggingface.co/datasets/...` paths (`HF_TOKEN` needs write access to the target repo).
- **Stage 1 Training (L4/A100/H100):** [tierb_stage1_train.ipynb](../colab/tierb/tierb_stage1_train.ipynb) or `python -m jwst_peculiar.tierb.cloud train --preset vit_l_plus_36 --max-steps 29000 --batch-size 8 --grad-accum-steps 8 --grad-checkpointing --work-dir /content/tierb_run --sync-dir /content/drive/MyDrive/jwst_tierb_ckpts_vit_l_plus_36_njy_29000 --shard-manifest /content/drive/MyDrive/jwst_tierb_shards/shard_manifest.json` (pass the final `--max-steps` from step 0 so the 11-hour wall stop resumes along one cosine LR schedule; train a second independent seed with `--seed 43` in a separate `--work-dir` and `--sync-dir` for the two-backbone laptop ensemble). Start canonical `nJy` training in a fresh `--work-dir`, `--sync-dir`, and `--hf-repo`; to resume a legacy `MJy/sr` checkpoint in the Stage 1 notebook, set `TIERB_GIT_REF=legacy-mjysr-fcb7962`, `TIERB_SYNC_DIR=/content/drive/MyDrive/jwst_tierb_ckpts` (and `TIERB_HF_REPO` if backed up to HF), and match `TIERB_PRESET`, `TIERB_MAX_STEPS`, `TIERB_SEED`, `TIERB_BATCH_SIZE`, `TIERB_GRAD_ACCUM`, and `TIERB_BAND_DROP_PROB` to the original run (the legacy tag's autopilot syncs `main`, so use the Stage 1 notebook for pinned legacy resumes).
- **Engine 2 Spectral Alignment (optional, user-supplied NIRSpec archive):** `python -m jwst_peculiar.tierb.stage_e2 --backbone-preset vit_l_plus_36 --backbone-ckpt <ckpt> --img-manifest <img_manifest> --nirspec-manifest <nirspec_manifest> --work-dir <dir>` (where `<nirspec_manifest>` is a JSON object `{"train": ["file:///...tar", "https://..."]}` pointing to `.tar` shards of NIRSpec `.npz` spectra containing `lam_um`, `flux`, `ivar`, `res_r`, `ra_deg`, `dec_deg`, `sn50`, `z_spec`, `grade`, and `spec_id`).
- **Engine 3 Residual U-Net:** `python -m jwst_peculiar.tierb.stage_e34 engine3 --img-manifest <ref_manifest> --work-dir <e3_dir> --steps 10000 --seed 42` (exports `het_35m_bf16.safetensors` with `flux_unit=nJy` metadata).
- **Engine 4 Holdout Scoring:** `python -m jwst_peculiar.tierb.stage_e34 engine4_blind --preset vit_l_plus_36 --backbone-ckpt <ckpt> --img-manifest <ref_manifest> --blind-manifest <blind_manifest> --work-dir <dir>` (optionally pass `--e2-ckpt <e2_ckpt> --nirspec-gallery <gallery.npz>` to report `ax3`; the combined ranking excludes `ax3` so scores do not depend on NIRSpec coverage).
- **Opening a Single-Seed Run in the Viewer:** `python -m jwst_peculiar.tierb.view_run --work-dir <dir> --blind-manifest <blind_manifest> --out <view_dir>` (reads `blind_scores.npz` and `blind_discovery_report.json` from `engine4_blind` or a laptop ensemble's `score_s0`/`score_s1` sub-run; optionally pass `--redshifts <z.csv>` with `ra`, `dec`, and `z_phot`), then `jwst-peculiar view <view_dir>/view.yaml`.
- **Local Laptop Deployment (`jwst_peculiar.tierb.deploy_laptop`):** Isolated three-pass inference (`pass1_backbone`, `pass3_residuals_3c`, `pass4b_manifold_triage`) capping PyTorch VRAM at 6.0 GB on 8 GB RTX 4070-class laptop GPUs. Place `ensemble.json` in `--work-dir` with `backbones` (two distinct BF16 safetensors paths), `unets` (one or more distinct `het_35m` BF16 safetensors paths carrying `flux_unit=nJy` metadata), and local `ref` and `blind` manifest files (rewriting any Colab `file:///content/...` shard entries to local `file:///...` URIs, such as `file:///C:/...` on Windows), then run `python -m jwst_peculiar.tierb.deploy_laptop --work-dir <work_dir> --n-objects <blind_count>` (using `train_objects` from `harvest --blind`; `--chunk-size 0` runs in one global pass).
