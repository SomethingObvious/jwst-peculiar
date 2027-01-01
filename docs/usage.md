# Usage

Each step is a `jwst-peculiar` subcommand that accepts `--help`. [results.md](results.md) records how well the pipeline performs. See [discovery.md](discovery.md) for multi-axis EVT discovery (`discover`) and [tierb.md](tierb.md) for the Tier B multi-engine architecture. Setting `detect: chi2` in the config detects on an inverse-variance multi-band NIRCam chi2 stack, unioned with native-grid detections from any MIRI bands.

## Config

A YAML file specifies where a survey's mosaics live, with paths resolved relative to the file. Running `init mosaics survey.yaml` writes a config by reading the field and filter from names such as MAST's `jw02736-o001_t001_nircam_clear-f090w_i2d.fits`, DJA's `egs-grizli-v7.2-f115w-clear_drc_sci.fits`, or COSMOS-Web DR1's `mosaic_nircam_f277w_COSMOS-Web_60mas_A1_v1.0_i2d.fits`. It keeps the bands that every field has, prefers same-channel NIRCam wide bands when choosing the detection band nearest F277W (long-wave) and the green band nearest F150W (short-wave), and uses the bluest band for blue. Gzipped mosaics work, though they read slowly, and `unzip mosaics` expands them in place.

```yaml
name: cosmos-web
out: runs/cosmos-web          # everything the steps write goes here
pattern: mosaics/{field}_{band}_sci.fits
bands: [f115w, f150w, f277w, f444w]
detect: f277w                 # band used for source detection
colour: [f277w, f150w, f115w] # red, green, and blue channels for stamps
stars: stars.csv              # optional CSV with ra and dec of known stars
gaia: true                    # query Gaia DR3 for spikes, pass a CSV, or set false
roll: [42.0]                  # optional fallback PA_V3 angle(s) in deg when headers omit PA_V3 (re-cut with --redo)
artefacts: hub                # optional models that drop compact artefacts
label_model: hub              # optional starting label model for rank
device: auto
```

Without `fields`, every mosaic matching the pattern in the detect band becomes a field. Band names work in either case, and `{BAND}` in a pattern expands to capitals.

## Commands

```
jwst-peculiar init mosaics survey.yaml               write a config from the file names
jwst-peculiar init mosaics survey.yaml --all-bands   keep every available band in the config
jwst-peculiar check survey.yaml                      report what the config finds
jwst-peculiar run survey.yaml                        run check, cut, embed, rank, colour, and compact
jwst-peculiar cut survey.yaml                        detect, measure, flag, and cut stamps
jwst-peculiar embed survey.yaml                      compute Zoobot embeddings for the stamps
jwst-peculiar rank survey.yaml -n 500                write the rarest systems to rank.csv
jwst-peculiar rank survey.yaml --diverse -n 500      diversify the top list with greedy DPP
jwst-peculiar rank survey.yaml --sample -n 200       draw a random batch to label
jwst-peculiar rank survey.yaml --reference big.yaml  rank against another run as well
jwst-peculiar rank survey.yaml --colour -n 300       write the oddest colours to colour.csv
jwst-peculiar discover survey.yaml -n 500            score multi-axis EVT anomalies into discover.csv
jwst-peculiar like survey.yaml 150.1192,2.2058       find the objects most like these
jwst-peculiar view survey.yaml --list sample.csv     open a list in the viewer
jwst-peculiar label survey.yaml                      fit the classifier to verdicts
jwst-peculiar compact survey.yaml -n 500             build the compact list (add --reference, --lanes, or --xd)
jwst-peculiar view survey.yaml --export site/        export a list (and its verdicts/notes) as a static site
```

`check` lists the fields, any missing mosaics, the memory and disk space a run requires, the device `embed` will use, and whether the Zoobot weights are already downloaded. It also stops on a misspelled key. `run` executes `check`, `cut`, `embed`, `rank`, and (when F115W, F150W, F277W, and F444W are present) `rank --colour` and `compact`, stopping at the first step that fails. Options passed after the config go to `cut`, such as `run survey.yaml --redo`.

## Cut

`cut` writes each field's objects to `fields/FIELD/objects.csv` with aperture photometry in nJy and a `flag_*` column for each artefact test. Flagged objects are not ranked, though `flag_outshone` (a brighter neighbour inside the stamp) only keeps an object off the list. `flag_merged` marks a segment that falls inside the stamp of the brightest unflagged segment of the same parent, and `flag_piece` marks a segment inside the stamp of its parent's brightest segment (flagged or not) that is at least four times fainter than it. Each field uses about 31 bytes per pixel across all of its bands in memory, and `cut` runs one field per four cores (as many as fit in half of system memory) unless `--workers N` says otherwise.

Setting `tile: 4000` splits a mosaic that is too large for memory into squares of that many detection-band pixels. Each square becomes a field named `FIELD~ROW-COL`, read with a 12" margin while keeping only objects centred inside it. `init` sets `tile` when a mosaic would need more than about 8 GB, and `check` suggests a size. Tiled runs match a whole-mosaic run for all but about 1% of objects, mostly faint ones, because the sky is fitted per tile.

## Rank, Like, and Label

An object's rarity is one minus the cosine similarity between its embedding and the fifth nearest object that does not share its sky. `rank` counts systems, so a galaxy's stamps take a single place. `--reference other.yaml` adds another run's objects as neighbours, which lets a small run be ranked against a larger survey (best with the same colour bands). `like` accepts object ids or `RA,DEC` in degrees.

In `view`, keys `1` to `4` mark an object as interesting, artefact, known, or ordinary, and save the verdicts to `verdicts.csv` in the run folder. Once there are 5 of each, `label` fits a classifier, and `rank` then multiplies rarity by the classifier's probability that an object is worth a look (`--image-only` turns that off). Known objects count as worth a look and stay off later lists. Labelling a `--sample` batch drawn from places 101 to 2,000 now and then ensures the model sees ordinary objects as well.

`--colour` ranks resolved objects by how far their 0.1" colours and long-wave concentrations sit from the rest of the field using the compact list's mixture, and it requires F115W, F150W, F277W, and F444W. Because the encoder barely sees colour, this list catches what rarity misses, mostly dropouts and very red galaxies. On PRIMER-COSMOS the two lists share about 20 of their first 500 entries. It excludes point sources (which belong to the compact list) and objects under 10 sigma in F277W or F444W. View it with `view survey.yaml --list colour.csv`.

Until a run fits its own classifier, `rank` uses the config's `label_model`, which can be a file path or `hub` for the published model. That published model was fitted on 2,424 labels from 17 surveys and COSMOS-Web and expects stamps coloured F277W, F150W, and F115W. `init` names it automatically when the bands match. `view --export` writes a static site, and `--site-url` adds a social card and sitemap. A list containing a `description` column displays each row's text beside its object. The viewer also reads optional `axis_*`, `artefact`, `flagged`, `z_phot`, `sed`, and `panels` columns when present. `panels` is how many panels a band sheet has across, and the image height gives the rows.

## Compact

`compact` ranks unstamped candidates, which is where little red dots and brown dwarfs end up. When F115W, F150W, F277W, and F444W are present, `cut` writes each field's candidates to `fields/FIELD/compact.csv`: every detection-band segment at S/N 10 or more that misses the stamp thresholds, plus F444W-only segments at S/N 10 or more that have a semimajor axis of at most 0.12" or an area under 60 pixels. F444W also adds any point source as concentrated as a star regardless of how large its wings look, even inside a bright F277W galaxy as long as it is at least 0.5" from that galaxy's centre. `compact` ranks the candidates passing every test below by how rare their colours and concentrations are, averaged over three mixture fits, and draws a four-panel tile for each (`jwst-peculiar view survey.yaml --list compact.csv`). Any candidate within 1.2" of a higher-ranked one is omitted because that tile already shows it.

- `uncovered` and `edge`: uncovered sky inside a compact-band aperture, or within 1" in any compact band.
- `line`: a thin straight line passing through the source, such as a trail, stripe, or spike.
- `one_band`: seen in one band only, or a one-band peak. A faint red candidate that is brightest in F444W and at 2 sigma in F277W counts as seen in both.
- `sharp`: more flux inside 0.1" than a star has by more than 3 sigma (with 0.015 added in quadrature for fainter-star scatter, so about 0.045 for a bright source: a cosmic ray or hot pixel), or over 60% or under 15% of its 0.1" flux inside 0.05" in both long-wave bands (a long-wave hot pixel or a mover's dots).
- `one_pair`: seen in only one of NIRCam's two exposure pairs.
- `dark_middle`: a band under S/N 1 situated between two bands at S/N 3.
- `listed_star` and `gaia`: a known star, or a Gaia star's spikes or halo.
- `blue`: S/N 3 in F115W, brighter in F150W than F277W, and no more than 0.3 magnitudes brighter in F444W than F277W. This removes the faint stars Gaia misses along with every small blue source (a third to three fifths of the candidates), so place it under `skip:` if those are what you want.
- `piece`: a deblended piece inside a stamped object's stamp.
- `row`: one of three similar dots evenly spaced in a row, indicating a mover.
- `pixel`: a lone one-band peak over 5% of the candidate's own peak (fainter ones are the PSF's ring), or a pixel far below the sky nearby.

Neither `one_band` nor `pixel` flags a point source that looks like a cold brown dwarf, because a brown dwarf near 400 K shows up in F444W alone. That means S/N 8 in F444W and under 2 sigma in F115W and F150W, with 31% to 41% of its 0.1" flux inside 0.05" and 50% to 80% of its 0.25" flux inside 0.1", where no segment 0.15" to 1.5" away contributes more than 4 times its own 0.1" flux divided by distance squared in arcsec.

With `artefacts:` set, two fine-tuned Zoobot models also drop artefacts that the tests miss. `compact` scores candidates in batches until `-n` survive (or the pool ends), each drawn both as the contact sheets show it and by signal to noise, with each candidate's artefact probability in an `artefact` column. `artefacts: hub` downloads the published pair on first use. On the fresh fields run with the earlier artefact pair (before version 0.20 widened the compact list and retrained the models, as recorded in [results.md](results.md)), 4 to 41 of the top 100 were artefacts, mostly faint stars.

## Settings

Thresholds sit under `settings:`, and any omitted setting keeps its COSMOS-Web default. `check` stops on a misspelled key.

```yaml
settings:
  compact_bands: [f115w, f150w, f277w, f444w]  # four bands, shortest first
  psf_sharpest: [0.88, 0.865, 0.70, 0.61]      # required when overriding compact_bands
  compact_sn: 10        # minimum S/N for a compact candidate
  compact_a: 0.12       # max semimajor axis in arcsec (F444W-only detections)
  compact_area: 60      #   or area in pixels under this limit (F444W-only detections)
  stamp_sn: 40          # minimum S/N for a stamp
  stamp_a: 0.12
  stamp_area: 60
  detect_sigma: 1.5     # detection threshold in background noise units
  detect_pixels: 10     # minimum connected pixels in a source
  deblend_contrast: 0.005
  edge: 1.0             # arcsec from uncovered sky reached by the compact edge test
  # skip: [row, line]   # uncomment to omit specific tests from ranking
```

Do not combine `artefacts: hub` with custom `compact_bands`, because the published artefact models were trained on `[f115w, f150w, f277w, f444w]` tiles. The ranking reads the first two compact bands only through their 0.1" flux, while the last two are read through their concentration as well (the `sharp` test reads the 0.25" ratio in all four). The last band is where little red dots and brown dwarfs are brightest. The one-pair test assumes NIRCam takes the first band with the third and the second with the fourth. `psf_sharpest` is the largest fraction of a star's 0.25" flux inside 0.1" in each band. To measure it for other bands, cut once with a guess, take the 99th percentile of `f_BAND_10 / f_BAND_25` across `segments.csv` rows at S/N 100 or more in that band (`f_BAND_25 / e_BAND_25`), and cut again with `--redo`. On UNCOVER that matched every default within 0.02, and F200W and F356W recovered as many known little red dots as the defaults. A skipped test keeps its column, so changing `skip` only requires re-running `rank` or `compact`. The other thresholds were only checked at their defaults, so test any changed value on known objects first.

## When Something Goes Wrong

Run `check` first, because it catches most of these issues.

- `embed would run on cpu` on a machine with an NVIDIA GPU means pip installed CPU-only PyTorch, which is the default on Windows. Install the CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) into the same environment.
- `operator torchvision::nms does not exist` means torch and torchvision came from different builds. Install both using the same `--index-url`.
- `Couldn't query Gaia` means neither ESA's archive nor Heidelberg's mirror answered across retries (up to ~10 minutes on a stalled server). Try later, point `gaia:` at a CSV containing `ra`, `dec`, `phot_g_mean_mag`, and `classprob_dsc_combmod_star`, or set `gaia: false`.
- `Couldn't load` followed by the Zoobot encoder's name means its weights could not be downloaded. The first `embed` run fetches them and later runs read the local cache.
- Without internet access, such as on most cluster nodes, pass a CSV or `false` to `gaia:`, and either copy `~/.cache/huggingface` from a machine that has run `embed` or point `HF_HOME` at a shared folder.
- `no compact list` means the config is missing one of F115W, F150W, F277W, or F444W. The main list still runs.
- `the mosaics are in ..., so each band is turned into MJy/sr` is informational. `which can't be turned into MJy/sr` indicates a BUNIT such as counts, where colours are only accurate if every band uses the same unit and pixel size.
- `cut short or empty` means a download stopped early. Download the file again.
- `cut by a version with other tests` means a test has changed since the run was cut. Re-run `cut` with `--redo`.
- A field that is too large for memory needs the `tile` size suggested by `check`, and `--workers 1` cuts one field at a time.
- A step interrupted by Ctrl+C or a full disk can be run again, because outputs are written whole and finished fields are skipped.
- On a remote machine, run `view --no-browser` and forward the port with `ssh -L 8765:127.0.0.1:8765 host`, because the viewer only listens locally. `Port 8765 is taken` means another viewer is already open, so this one picks a free port.
