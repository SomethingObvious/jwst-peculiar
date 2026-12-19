# Discovery

`jwst-peculiar discover` sits alongside the original `rank` and `compact` steps for runs where you want broader anomaly coverage without relying on a single global embedding. It reads the same run folder written by `cut` and `embed`, scores each source across several independent views, and writes a ranked shortlist for the viewer or further triage.

```
jwst-peculiar discover survey.yaml -n 500
```

## Soft-Routed Compact Lanes

The original pipeline passes every compact source through hard artefact flags before ranking. That works well for little red dots and brown dwarfs, though it can drop an unusual point source that happens to sit near a single cut boundary. Passing `--lanes` to `jwst-peculiar compact` writes separate sidecar lists for candidates failing only a single soft physics flag rather than disappearing before anyone sees them.

You still get a primary list, and the routed lanes make it easier to check whether a tight threshold dropped a genuine off-nuclear transient or a lensed knot.

## Arbitrary Bands with `init --all-bands`

Standard stamps collapse three chosen bands into an 8-bit RGB image, which leaves out extra NIRCam or MIRI filters whenever a survey has more than three. Passing `--all-bands` to `jwst-peculiar init` keeps every available filter in the survey config so `cut` measures photometry across all bands and `discover` scores arbitrary-band SED invariants and medium-band excess.

`embed.py` also registers `euclid-mae` (`hf_hub:mwalmsley/euclid-dr1-mae`, 31.8M parameters with 8x8 patches) for the Colab patch-OOD runner (`colab/run_l4.py`) alongside the three Zoobot ConvNeXt sizes supported by `embed`, `rank`, and `discover`.

## EVT and DPP 40/40/20 Triage

Raw distance scores from different axes (global morphology, multi-band colours, compact concentrations, and patch residuals) do not share a scale, so adding them directly lets whichever axis has the heaviest tail take over. Extreme Value Theory (EVT) tail fitting converts each axis onto comparable tail probabilities first. Determinantal Point Process (DPP) selection then picks a diverse set rather than fifty near-duplicate mergers from the same cluster.

When a label model is present, triage splits the output budget 40/40/20 across diverse DPP exploration on combined surprise, exploitation (`surprise * p_worth`), and disagreement (`surprise * p_ordinary`) so the labelling queue balances discovery with classifier correction. Without a label model, 100% of the budget goes to diverse DPP exploration.

## Localised Patch OOD (`patch_ood.py`)

Whole-stamp embeddings average across the full cutout, so a tiny lensed arc, a dual core, or an off-nuclear knot covering two patches barely shifts the global vector. `jwst_peculiar.patch_ood` scores anomalies on the patch grid instead (produced per field by `colab/run_l4.py` under `<drive>/out/fields/<field>/patch_ood.npy`; copy those files into `<run>/fields/<field>/patch_ood.npy` for `discover` to include the `patch_ood` axis).

`source_patch_mask` computes a fast MAD sky-versus-source mask for each cutout so blank sky patches do not pollute the neighbour bank. `musc_patch_scores` then runs sky-masked one-directional patch scoring over `(N, P, D)` ViT patch tokens, comparing each source patch only against patches from other objects in the batch and averaging the `top_q` highest-scoring patches per source so a single hot pixel does not dominate. For reconstruction-based models, `checkerboard_residual` runs four complementary 25% masked passes so each patch is predicted only from its neighbours, and weights the residual by `sqrt(WHT)` so uncovered or zero-weight pixels contribute nothing.

## Vision-Language Reranking (`vlm_rerank.py`)

Even with good flags, a few diffraction spikes, cosmic rays, mosaic seams, and 1/f stripes still reach the top candidates. `jwst_peculiar.vlm_rerank` provides library helpers (not yet wired to a CLI subcommand) to build a 2x2 diagnostic card (`diagnostic_card`) containing the RGB stamp, the bluest short-wavelength band, the reddest long-wavelength band, and the anomaly heatmap overlay in one PNG.

`rerank_cards` posts each card and its metadata (`build_prompt`) to any OpenAI-compatible multimodal `/chat/completions` endpoint over stdlib `urllib.request`, so it works against a local `llama-server` on `http://127.0.0.1:8420/v1` or a remote endpoint with no extra dependencies. `parse_vlm_response` extracts the JSON verdict (`interest`, `category`, `artifact`, `reason`) and falls back safely when a model wraps the JSON in Markdown fences or returns malformed text.

## Native Multi-Band FITS Encoder (`native_fits.py`)

Converting linear FITS flux into 8-bit RGB discards both high-dynamic-range cores and the per-pixel inverse-variance `WHT` map. `jwst_peculiar.native_fits` provides the self-supervised architecture and depth-invariant loss helpers (`pseudo_huber_wht_loss` and `masked_wht_loss`, inverse-variance-weighted pseudo-Huber losses that produce zero loss and zero gradient on `WHT == 0` edge pixels).
