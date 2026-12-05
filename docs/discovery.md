# Discovery

`jwst-peculiar discover` sits alongside the original `rank` and `compact` steps for runs where you want broader anomaly coverage without handing everything to a single global embedding. It reads the same run folder `cut` and `embed` write, scores each source across several independent views, and writes a ranked shortlist for the viewer or downstream triage.

```
jwst-peculiar discover survey.yaml -n 500
jwst-peculiar discover survey.yaml --all-bands -n 500
```

## Soft-Routed Compact Lanes

The original pipeline sends every compact source through hard artefact flags before ranking, which works well for little red dots and brown dwarfs, though it can quietly drop an odd point source that happens to sit near a single cut boundary. Soft-routed compact lanes keep the physics tests as separate lanes rather than one hard gate, so borderline candidates are penalised or routed into a review lane instead of vanishing before anyone sees them.

You still get a clean primary list, and the routed lanes make it much easier to check whether a tight threshold threw away a genuine off-nuclear transient or a lensed knot.

## Arbitrary Bands with `--all-bands`

Standard stamps collapse three chosen bands into an 8-bit RGB image, which leaves out the extra NIRCam, MIRI, or HST filters whenever a survey has more than three. Passing `--all-bands` keeps every available filter in the catalogue and uses the 1-channel greyscale encoder in `embed.py` (`embed_per_band`) to embed each band on its own, normalise each vector to unit length, and concatenate them.

`embed.py` also registers `euclid-mae` (`hf_hub:mwalmsley/euclid-dr1-mae`, 31.8M parameters with 8x8 patches) alongside the three Zoobot ConvNeXt sizes and the `greyscale` encoder, so fields with more or fewer than four standard bands do not need a fixed four-band layout.

## EVT and DPP 40/40/20 Triage

Raw distance scores from different axes (global morphology, multi-band colours, compact concentrations, and patch residuals) do not share a scale, so adding them straight together lets whichever axis has the heaviest tail take over. Extreme Value Theory (EVT) tail fitting converts each axis onto comparable tail probabilities first, and Determinantal Point Process (DPP) selection then picks a diverse set rather than fifty near-duplicate mergers from the same cluster.

Triage splits the output budget 40/40/20 across the top extreme-value anomalies, diverse high-scoring representatives from DPP, and exploratory draws deeper down the tail so the labelling queue does not starve ordinary or subtle outliers.

## Localised Patch OOD (`patch_ood.py`)

Whole-stamp embeddings average over the whole cutout, so a tiny lensed arc, a dual core, or an off-nuclear knot covering two patches can barely move the global vector. `jwst_peculiar.patch_ood` scores anomalies at the patch grid instead.

`source_patch_mask` runs a fast MAD sky-vs-source mask per cutout so blank sky patches never pollute the neighbour bank. `musc_patch_scores` then implements sky-masked mutual scoring over `(N, P, D)` ViT patch tokens, comparing each source patch only against patches from other objects in the batch and averaging the `top_q` worst patches per source so a single hot pixel does not dominate. For reconstruction-based models, `checkerboard_residual` runs four complementary 25% masked passes so every patch is predicted strictly from its neighbours, then weights the residual by `sqrt(WHT)` so uncovered or zero-weight pixels contribute nothing.

## Vision-Language Reranking (`vlm_rerank.py`)

Even with good flags, a handful of diffraction spikes, cosmic rays, mosaic seams, and 1/f stripes still slip into the top candidates. `jwst_peculiar.vlm_rerank` builds a 2x2 diagnostic card (`diagnostic_card`) showing the RGB stamp, bluest short-wavelength band, reddest long-wavelength band, and the anomaly heatmap overlay in one PNG.

`rerank_cards` posts each card with its metadata (`build_prompt`) to any OpenAI-compatible multimodal `/chat/completions` endpoint over stdlib `urllib.request`, so it works against a local `llama-server` on `http://127.0.0.1:8420/v1` or a remote endpoint without extra dependencies. `parse_vlm_response` extracts the JSON verdict (`interest`, `category`, `artifact`, `reason`) and falls back safely if a model wraps the JSON in Markdown fences or returns malformed text.

## Native Multi-Band FITS Encoder (`native_fits.py`)

Converting linear FITS flux into 8-bit RGB discards both high-dynamic-range cores and the per-pixel inverse-variance `WHT` map. `jwst_peculiar.native_fits` provides the Phase 3 self-supervised architecture ready to train directly on linear multi-band cutouts once a training run is scheduled.

`snr_asinh` maps linear flux and noise onto `arcsinh(flux / (scale * sigma))` while zeroing invalid or zero-weight pixels. `WavelengthPatchEmbed` generates per-band convolution kernels on the fly from each filter's pivot wavelength in microns, so one `NativeFitsMAE` checkpoint accepts 3, 6, or 7 bands through the exact same interface. During training it uses hierarchical channel sampling and `masked_wht_loss`, an inverse-variance-weighted Gaussian NLL that gives zero loss and zero gradient on `WHT == 0` edge pixels.
