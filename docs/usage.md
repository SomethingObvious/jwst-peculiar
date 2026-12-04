# Usage

Each step is a `jwst-peculiar` subcommand and takes `--help`. [results.md](results.md) has how well it does.

## Config

A YAML file says where a survey's mosaics are, with paths relative to the file. `init mosaics survey.yaml` writes one, reading the field and filter from names like MAST's `jw02736-o001_t001_nircam_clear-f090w_i2d.fits`, DJA's `egs-grizli-v7.2-f115w-clear_drc_sci.fits` or COSMOS-Web DR1's `mosaic_nircam_f277w_COSMOS-Web_60mas_A1_v1.0_i2d.fits`. It keeps the bands every field has, detects in the one nearest F277W, and colours stamps with that, the one nearest F150W and the bluest. Gzipped mosaics work but read slowly, and `unzip mosaics` expands them in place.

```yaml
name: cosmos-web
out: runs/cosmos-web          # everything the steps write goes here
pattern: mosaics/{field}_{band}_sci.fits
bands: [f115w, f150w, f277w, f444w]
detect: f277w                 # the band sources are found in
colour: [f277w, f150w, f115w] # red, green and blue of the stamps
stars: stars.csv              # optional, ra and dec of known stars
gaia: true                    # query Gaia DR3 for spikes, or a CSV, or false
artefacts: hub                # optional, models that drop compact artefacts
label_model: hub              # optional, the label model rank starts from
device: auto
```

Without `fields`, every mosaic the pattern matches in the detect band is a field. Band names work in either case, and `{BAND}` in a pattern fills in capitals.

## Commands

```
jwst-peculiar init mosaics survey.yaml               a config from the file names
jwst-peculiar check survey.yaml                      what the config finds
jwst-peculiar run survey.yaml                        check, cut, embed, rank, colour, compact
jwst-peculiar cut survey.yaml                        detect, measure, flag, cut stamps
jwst-peculiar embed survey.yaml                      Zoobot embeddings of the stamps
jwst-peculiar rank survey.yaml -n 500                the rarest systems, to rank.csv
jwst-peculiar rank survey.yaml --sample -n 200       a random batch to label
jwst-peculiar rank survey.yaml --reference big.yaml  ranked against another run too
jwst-peculiar rank survey.yaml --colour -n 300       the oddest colours, to colour.csv
jwst-peculiar like survey.yaml 150.1192,2.2058       the objects most like these
jwst-peculiar view survey.yaml --list sample.csv     a list in the viewer
jwst-peculiar label survey.yaml                      fit the classifier to verdicts
jwst-peculiar compact survey.yaml -n 500             the compact list
jwst-peculiar view survey.yaml --export site/        a list as a static site
```

`check` shows the fields, any missing mosaic, the memory and disk a run needs, the device `embed` will use and whether the Zoobot weights are downloaded, and stops on a misspelled key. `run` does `check`, `cut`, `embed`, `rank` and, with F115W, F150W, F277W and F444W, `rank --colour` and `compact`, stopping at the first that fails. Options after the config go to `cut`, like `run survey.yaml --redo`.

## Cut

`cut` writes each field's objects to `fields/FIELD/objects.csv` with aperture photometry in nJy and a `flag_*` column per artefact test. Flagged objects aren't ranked, though `flag_outshone` (a brighter neighbour in the stamp) only keeps one off the list. `flag_merged` marks a segment inside the stamp of the brightest unflagged one, and `flag_piece` one at least four times fainter than the brightest. A field takes about 31 bytes per pixel over all its bands in memory, and `cut` runs one field per four cores, as many as fit in half the memory, unless `--workers N` says otherwise.

`tile: 4000` cuts a mosaic too big for memory into squares of that many detection-band pixels. Each square is a field named `FIELD~ROW-COL`, read with a 12" margin and keeping only the objects centred in it. `init` sets `tile` when a mosaic would need more than about 8 GB, and `check` suggests a size. Tiled runs match a whole-mosaic run for all but about 1% of objects, mostly faint ones, as the sky is fitted per tile.

## Rank, Like and Label

An object's rarity is one minus the cosine similarity of its embedding to the fifth nearest object that doesn't share its sky. `rank` counts systems, so a galaxy's stamps take one place. `--reference other.yaml` adds another run's objects as neighbours, so a small run can be ranked against a bigger survey, best with the same colour bands. `like` takes object ids or `RA,DEC` in degrees.

In `view`, keys `1` to `4` mark an object interesting, artefact, known or ordinary, saved to `verdicts.csv` in the run folder. Once there are 5 of each, `label` fits a classifier, and `rank` then multiplies rarity by its chance that an object is worth a look (`--image-only` turns that off). Known objects count as worth a look and stay off later lists. Label a `--sample` batch, drawn from places 101 to 2,000, now and then so the model sees ordinary objects too.

`--colour` ranks resolved objects by how far their 0.1" colours and long-wave concentrations sit from everyone else's, with the compact list's mixture, and needs F115W, F150W, F277W and F444W. The encoder barely sees colour, so this list finds what rarity misses, mostly dropouts and very red galaxies, and on PRIMER-COSMOS the two lists share about 20 of their first 500. It leaves out point sources, which are the compact list's, and objects under 10 sigma in F277W or F444W. View it with `view survey.yaml --list colour.csv`.

Until a run fits its own, `rank` uses the config's `label_model`, a file or `hub` for the published one. That was fitted on 2,424 labels from 17 surveys and COSMOS-Web and expects stamps coloured F277W, F150W and F115W, and `init` names it when the bands match. `view --export` writes a static site, and `--site-url` adds a social card and sitemap. A list with a `description` column shows each row's text beside its object.

## Compact

`compact` ranks the sources too small for a stamp, which is where little red dots and brown dwarfs end up. With F115W, F150W, F277W and F444W, `cut` writes each field's candidates to `fields/FIELD/compact.csv`. These are segments at S/N 10 or more with a semimajor axis of at most 0.12" or an area under 60 pixels, found in F277W or, where F277W has nothing, F444W. F444W also adds any point as concentrated as a star, however big its wings make it look, even inside a bright F277W galaxy as long as it's at least 0.5" from that galaxy's centre. `compact` ranks the ones passing every test below on how rare their colours and concentrations are, averaged over three mixture fits, and draws a four-panel tile of each. A candidate within 1.2" of a higher one is left off, as that tile already shows it.

- `uncovered` and `edge`: uncovered sky in an aperture, or within 1" in any band.
- `line`: a thin straight line through it, a trail, stripe or spike.
- `one_band`: seen in one band only, or a one-band peak. A faint red candidate brightest in F444W and at 2 sigma in F277W counts as seen in both.
- `sharp`: more flux in 0.1" than a star has, by more than the 0.015 that fainter stars run sharper than the limit (a cosmic ray or hot pixel), or over 60% or under 15% of its 0.1" flux inside 0.05" in both long-wave bands (a long-wave hot pixel or a mover's dots).
- `one_pair`: seen in only one of NIRCam's two exposure pairs.
- `dark_middle`: a band under S/N 1 between two at S/N 3.
- `listed_star` and `gaia`: a known star, or a Gaia star's spikes or halo.
- `blue`: S/N 3 in F115W, brighter in F150W than F277W, and no more than 0.3 magnitudes brighter in F444W than F277W. This takes the faint stars Gaia misses along with every small blue source, a third to three fifths of the candidates, so put it under `skip:` if those are what you want.
- `piece`: a deblended piece inside a stamped object's stamp.
- `row`: one of three like dots evenly spaced in a row, a mover.
- `pixel`: a lone one-band peak over 5% of the candidate's own, as fainter ones are its PSF's ring, or a pixel far below the sky near it.

Neither `one_band` nor `pixel` flags a point that looks like a cold brown dwarf, as one near 400 K shows in F444W alone. That's S/N 8 in F444W and under 2 sigma in F115W and F150W, with 31% to 41% of its 0.1" flux inside 0.05" and 50% to 80% of its 0.25" flux inside 0.1", where no segment 0.15" to 1.5" away gives more than 4 times its own 0.1" flux over distance squared in arcsec.

With `artefacts:` set, two fine-tuned Zoobot models also drop the artefacts the tests miss. `compact` scores four times as many candidates as `-n`, each drawn as the sheets show it and by signal to noise, and lists the first `-n` the models keep, with each one's chance of being an artefact in an `artefact` column. `artefacts: hub` downloads the published pair on first use. On the fresh fields run with them, 4 to 41 of the top 100 were artefacts, mostly faint stars.

## Settings

Thresholds sit under `settings:`, and anything left out keeps its COSMOS-Web value. `check` stops on a misspelled one.

```yaml
settings:
  compact_bands: [f150w, f200w, f356w, f444w]  # four, shortest first
  psf_sharpest: [0.88, 0.87, 0.70, 0.61]       # needed with other compact bands
  compact_sn: 10        # S/N a compact candidate needs
  compact_a: 0.12       # semimajor axis in arcsec it can have at most,
  compact_area: 60      #   or else an area in pixels under this
  stamp_sn: 40          # what an object needs for a stamp
  stamp_a: 0.12
  stamp_area: 60
  detect_sigma: 1.5     # detection, in the background noise
  detect_pixels: 10     # the fewest connected pixels a source has
  deblend_contrast: 0.005
  edge: 1.0             # arcsec from uncovered sky the compact edge test reaches
  skip: [row, line]     # tests to leave out of the ranking
```

The first two compact bands are read only through their 0.1" flux, the last two through their concentration too, and the last is where little red dots and brown dwarfs are brightest. The one-pair test assumes NIRCam takes the first with the third and the second with the fourth. `psf_sharpest` is the most of a star's 0.25" flux inside 0.1" in each band. To measure it for other bands, cut once with a guess, take the 99th percentile of `f_BAND_10 / f_BAND_25` over the `segments.csv` rows at S/N 100 or more in that band (`f_BAND_25 / e_BAND_25`), then cut again with `--redo`. On UNCOVER that matched every default to within 0.02, and F200W and F356W found as many known little red dots as the defaults. A skipped test keeps its column, so changing `skip` only needs `rank` or `compact` run again. The other thresholds were only checked at their defaults, so test a changed one on known objects first.

## When Something Goes Wrong

Run `check` first, as it catches most of these.

- `embed would run on cpu` with an NVIDIA GPU means pip installed CPU-only PyTorch, as it does on Windows. Install the CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) into the same environment.
- `operator torchvision::nms does not exist` means torch and torchvision came from different builds. Install both with the same `--index-url`.
- `Couldn't query Gaia` means neither ESA's archive nor Heidelberg's copy answered in about two minutes of retries. Try later, point `gaia:` at a CSV of `ra`, `dec`, `phot_g_mean_mag` and `classprob_dsc_combmod_star`, or set `gaia: false`.
- `Couldn't load` and the Zoobot encoder's name means its weights couldn't be downloaded. The first `embed` fetches them and later runs read the cache.
- Without internet, as on most cluster nodes, give `gaia:` a CSV or `false`, and copy `~/.cache/huggingface` from a machine that ran `embed` or point `HF_HOME` at a shared folder.
- `no compact list` means the config lacks one of F115W, F150W, F277W and F444W. The main list still runs.
- `the mosaics are in ..., so each band is turned into MJy/sr` is only a note. `which can't be turned into MJy/sr` means a BUNIT like counts, and the colours are then only right if every band has the same unit and pixel size.
- `cut short or empty` means a download stopped early. Download it again.
- `cut by a version with other tests` means a test has changed since the run was cut. Cut it again with `--redo`.
- A field too big for memory needs the `tile` size `check` suggests, and `--workers 1` cuts one field at a time.
- A step stopped by Ctrl+C or a full disk can be run again, as outputs are written whole and finished fields are skipped.
- On a remote machine, run `view --no-browser` and forward its port with `ssh -L 8765:127.0.0.1:8765 host`, as the viewer only listens locally. `Port 8765 is taken` means another viewer is open, and this one uses a free port.
