# Tier B Multi-Engine Anomaly Discovery Modules

`jwst_peculiar.tierb` implements a physics-calibrated multi-engine architecture for JWST anomaly discovery. It is built for hosted Google Colab H100 FP8/BF16 training and chunked Windows RTX 4070 Laptop deployment.

## Architecture

1. **Radiometric Harmonisation and Zero-Leakage Splits (`jwst_peculiar.tierb.harmonize`)**
   - 34-band static optical registry covering NIRCam SW/LW, MIRI, and HST ACS/WFC3.
   - ROI-sliced exact affine box-overlap resampling (`resample_affine_area`) using rotated subcells and exact repeated-source-pixel variance multiplicity.
   - Depth-quartile sky-noise calibration (`calibrate_sky_noise`) and 9x9 empirical drizzle autocorrelation $\hat{R}_k$.
   - Sanitised FP24+BF16 storage codec (`pack_sanitized_pair` and `unpack_sanitized_pair`).
   - Local-density Bayesian astrometric deduplication (`constrained_dedup`) with intra-survey cannot-link constraints that preserve close dual AGN and lensed pairs.
   - `SplitManifest` with raw blind field cores, 60-arcsec lockout dead zones, 10-arcsec train/val boundary exclusion, and cross-survey `entity_ids` unification.

2. **Engine 1: Variable-Band Foundation Backbone (`jwst_peculiar.tierb.backbone`)**
   - `PackedFilmDofaStem` with a non-overlapping 2x2 stride-2 stem, 2D physical Axial RoPE at a unified 0.24-arcsec cadence (`T = 224`), leak-free visible band pooling, and mask-token spatial occlusion.
   - `JWSTFoundationBackbone` with pre-RMSNorm SwiGLU blocks, QK-RMSNorm, LayerScale, optional gradient checkpointing, an asymmetric `JEPAPredictor`, and a masked `PixelReconstructionDecoder`.
   - `FP32MasterEMA` storing serializable FP32 master shadow weights so BF16 EMA updates do not freeze at $\tau = 0.9998$.
   - `engine1_total_loss` combining JEPA latent prediction, depth-invariant `pseudo_huber_wht_loss`, and LeJEPA trapezoidal `sigreg_loss`.

3. **Engine 2: Frozen Spectral Readout and Analytical SED Bayes Factors (`jwst_peculiar.tierb.spectral`)**
   - `OmniSpectraEncoder` with continuous $\log \lambda$-RoPE (`[1, 3000]` frequency bank) and valid-aware strided pooling for long NIRSpec gratings.
   - `FrozenInlineSpectralReadout` using multi-head attentive pooling over detached backbone layers with zero gradient flow into Engine 1.
   - `nonparametric_nirspec_retrieval` for chunked float32 Top-K cosine retrieval.
   - `analytical_sed_bayes_factors` computing vectorised BIC/Laplace marginal Bayes factors for LRDs, T/Y brown dwarfs, $z > 10$ dropouts, Balmer breaks, `[O III]`, and Pop III He II emitters with exact $1/\Delta\lambda$ line-excess KKT fits.

4. **Engine 3: Host Subtraction, Heteroscedastic U-Net, and Pre-Whitened 3C Maps (`jwst_peculiar.tierb.residuals`)**
   - `azimuthal_host_subtract`, an $O(C H W)$ radial-median host estimator with inner-core extrapolation that preserves nuclear transients.
   - `HeteroscedasticResidualUNet`, a 4-stage ConvNeXt-U-Net (`het_35m`, 32.6M parameters) with a Spatial Broadcast VIB decoder and 2-pixel PSF-guarded checkerboard masking.
   - `whitened_localization_maps` providing Fourier-domain pre-whitened matched filters for point transients (`s_pt`) and 8-angle Einstein arcs (`s_arc`), Cholesky inter-angle null calibration, Bartlett finite-box Satterthwaite `z_chi2`, and order-statistic calibrated chromatic excess (`s_chrom`).

5. **Engine 4: Artefact Steering, SAE, and Deconfounded Manifold (`jwst_peculiar.tierb.manifold`)**
   - `PairedArtifactEraser` and `BatchTopKSAE` with unit-norm decoder columns, dead-latent AuxK revival, residual-preserving `rho_art`, and sparse top-k steering.
   - `ConceptPairSurprisal` using sparse-matrix co-occurrence and exact hypergeometric tail filtering for cross-regime rarities.
   - `DeconfoundedReferenceIndex`, `MidPCResidualModel`, and grouped `NonCircularTensionMLP`.

## Hosted Colab and Laptop Runners

- **Stage 0 Smoke Gates:** [tierb_stage0_smoke.ipynb](../colab/tierb/tierb_stage0_smoke.ipynb) or `python -m jwst_peculiar.tierb.cloud stage0 --work-dir /content/tierb_s0 --gates 0.2,0.3,0.4,0.5`.
- **Stage 0 DJA v7 Harvester (CPU High-RAM):** [tierb_stage0_harvest.ipynb](../colab/tierb/tierb_stage0_harvest.ipynb) or `python -m jwst_peculiar.tierb.harvest --out-dir /content/drive/MyDrive/jwst_tierb_shards --max-fields 8`.
- **Stage 1 Training (H100):** [tierb_stage1_train.ipynb](../colab/tierb/tierb_stage1_train.ipynb) or `python -m jwst_peculiar.tierb.cloud train --preset jwst_vit_1b --work-dir /content/tierb_run --sync-dir /content/drive/MyDrive/jwst_tierb_ckpts --shard-manifest /content/drive/MyDrive/jwst_tierb_shards/shard_manifest.json`.
- **Windows RTX 4070 Deployment:** `python -m jwst_peculiar.tierb.deploy_laptop --work-dir <dir> --n-objects 200000 --plan-only`.
