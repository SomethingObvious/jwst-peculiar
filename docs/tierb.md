# Tier B Multi-Engine Anomaly Discovery Modules

`jwst_peculiar.tierb` implements a physics-calibrated multi-engine architecture for
JWST anomaly discovery, designed for hosted Google Colab H100 FP8/BF16 training and
chunked Windows RTX 4070 Laptop deployment.

## Architecture Overview

1. **Radiometric Harmonization & Zero-Leakage Splits (`jwst_peculiar.tierb.harmonize`)**
   - 34-band static optical registry (NIRCam SW/LW, MIRI, HST ACS/WFC3).
   - ROI-sliced exact affine box-overlap resampling (`resample_affine_area`) with
     rotated subcells and exact repeated-source-pixel variance multiplicity.
   - Depth-quartile sky-noise calibration (`calibrate_sky_noise`) and 9x9 empirical
     drizzle autocorrelation $\hat{R}_k$.
   - Sanitized FP24+BF16 storage codec (`pack_sanitized_pair` / `unpack_sanitized_pair`).
   - Local-density Bayesian astrometric deduplication (`constrained_dedup`) with
     intra-survey cannot-link constraints to preserve close dual AGN and lensed pairs.
   - `SplitManifest` with raw blind field cores, 60 arcsec lockout dead zones, 10 arcsec
     train/val boundary exclusion, and cross-survey `entity_ids` unification.

2. **Engine 1: Variable-Band Foundation Backbone (`jwst_peculiar.tierb.backbone`)**
   - `PackedFilmDofaStem`: non-overlapping 2x2 stride-2 stem, 2D physical Axial RoPE
     at unified 0.24 arcsec cadence (`T = 224`), leak-free visible band pooling, and
     mask-token spatial occlusion.
   - `JWSTFoundationBackbone`: pre-RMSNorm SwiGLU blocks with QK-RMSNorm, LayerScale,
     optional gradient checkpointing, asymmetric `JEPAPredictor`, and masked
     `PixelReconstructionDecoder`.
   - `FP32MasterEMA`: serializable FP32 master shadow weights preventing BF16 EMA
     freeze at $\tau = 0.9998$.
   - `engine1_total_loss`: JEPA latent prediction + exact depth-invariant
     `pseudo_huber_wht_loss` + LeJEPA trapezoidal `sigreg_loss`.

3. **Engine 2: Frozen Spectral Readout & Analytical SED Bayes Factors (`jwst_peculiar.tierb.spectral`)**
   - `OmniSpectraEncoder`: continuous $\log \lambda$-RoPE (`[1, 3000]` frequency bank)
     with valid-aware strided pooling for long NIRSpec gratings.
   - `FrozenInlineSpectralReadout`: multi-head attentive pooling over detached backbone
     layers with zero gradient flow into Engine 1.
   - `nonparametric_nirspec_retrieval`: chunked float32 Top-K cosine retrieval.
   - `analytical_sed_bayes_factors`: vectorized BIC/Laplace marginalized Bayes factors
     for LRDs, T/Y brown dwarfs, $z > 10$ dropouts, Balmer breaks, `[O III]`, and
     Pop III He II emitters with exact $1/\Delta\lambda$ line-excess KKT fits.

4. **Engine 3: Host Subtraction, Heteroscedastic U-Net & Pre-Whitened 3C Maps (`jwst_peculiar.tierb.residuals`)**
   - `azimuthal_host_subtract`: O(C H W) radial-median host estimator with inner-core
     extrapolation to preserve nuclear transients.
   - `HeteroscedasticResidualUNet`: 4-stage ConvNeXt-U-Net (`het_35m`, 32.6M params)
     with Spatial Broadcast VIB decoder and 2-px PSF-guarded checkerboard masking.
   - `whitened_localization_maps`: exact Fourier-domain pre-whitened matched filters
     for point transients (`s_pt`) and 8-angle Einstein arcs (`s_arc`), Cholesky
     inter-angle null calibration, Bartlett finite-box Satterthwaite `z_chi2`, and
     order-statistic calibrated chromatic excess (`s_chrom`).

5. **Engine 4: Artifact Steering, SAE, & Deconfounded Manifold (`jwst_peculiar.tierb.manifold`)**
   - `PairedArtifactEraser` and `BatchTopKSAE` with unit-norm decoder columns,
     dead-latent AuxK revival, residual-preserving `rho_art`, and sparse top-k steering.
   - `ConceptPairSurprisal`: sparse matrix co-occurrence + exact hypergeometric tail
     filtering for cross-regime rarities.
   - `DeconfoundedReferenceIndex`, `MidPCResidualModel`, and grouped
     `NonCircularTensionMLP`.

## Hosted Colab & Laptop Runners

- **Stage 0 Smoke Gates:** [tierb_stage0_smoke.ipynb](file:///C:/Users/paulz/repos/JWSTDetector/colab/tierb/tierb_stage0_smoke.ipynb)
  or `python -m jwst_peculiar.tierb.cloud stage0 --work-dir /content/tierb_s0 --gates 0.2,0.3,0.4,0.5`.
- **Stage 0 DJA v7 Harvester (CPU High-RAM):** [tierb_stage0_harvest.ipynb](file:///C:/Users/paulz/repos/JWSTDetector/colab/tierb/tierb_stage0_harvest.ipynb)
  or `python -m jwst_peculiar.tierb.harvest --out-dir /content/drive/MyDrive/jwst_tierb_shards --max-fields 8`.
- **Stage 1 Training (H100):** [tierb_stage1_train.ipynb](file:///C:/Users/paulz/repos/JWSTDetector/colab/tierb/tierb_stage1_train.ipynb)
  or `python -m jwst_peculiar.tierb.cloud train --preset jwst_vit_1b --work-dir /content/tierb_run --sync-dir /content/drive/MyDrive/jwst_tierb_ckpts --shard-manifest /content/drive/MyDrive/jwst_tierb_shards/shard_manifest.json`.
- **Windows RTX 4070 Deployment:** `python -m jwst_peculiar.tierb.deploy_laptop --work-dir <dir> --n-objects 200000 --plan-only`.
