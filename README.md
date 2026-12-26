# jwst-peculiar

[![The viewer on a clumpy galaxy at redshift 1.27 in Webb's First Deep Field, with the ranked list on the left and the verdict buttons on the right](https://raw.githubusercontent.com/SomethingObvious/jwst-peculiar/main/.github/readme/viewer.jpg)](https://somethingobvious.github.io/jwst-peculiar/)

jwst-peculiar finds odd objects in JWST NIRCam mosaics, including mergers, rings, and little red dots. It detects each source, drops instrument artefacts, embeds a colour stamp of every source with Zoobot, and ranks objects by how unlike the rest of the field they look. Verdicts entered in the viewer train a classifier that pushes ordinary galaxies down, while unstamped detection-band sources (S/N 10 or more) plus small or star-like F444W-only sources go into a second list ranked on colour. The [demo](https://somethingobvious.github.io/jwst-peculiar/) shows the top 100 objects in Webb's First Deep Field.

On 148 COSMOS-Web fields (185,811 stamps), cutting took 2 hours 10 minutes on a laptop CPU and embedding took 27 minutes on an RTX 4070 laptop GPU.

## How Well It Works

Each test was scored once against goals that were set before the run, using lists that were labelled blind. On 21 held-out COSMOS-Web observations, the main top 100 had 27 objects worth a look (against a goal of 50) and 5 artefacts, so neither COSMOS-Web block met every goal. On 17 fresh fields from the DAWN JWST Archive, 23% to 70% of the main list's top 100 (or top 5% on small fields) was worth a look. The compact list recovers most published little red dots, though faint stars still crowd it on cluster fields, leaving 4 to 41 artefacts in its top 100 once the artefact models were added. Four of the 17 fields met every goal. When run on PRIMER-COSMOS and checked only afterwards, the lists placed six published objects in their first 233 entries, ranging from a cool brown dwarf to a pair of colliding ring galaxies. These scored counts predate version 0.20 (which widened the compact list, changed several tests, and replaced the artefact models), and each test is recorded in [results.md](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/results.md).

The label and artefact models are hosted on [Hugging Face](https://huggingface.co/hoyporti/jwst-peculiar-artefacts). `init` writes the artefact models into the config when F115W, F150W, F277W, and F444W are present, and writes the label model when the stamp colours are F277W, F150W, and F115W (if F090W is also present, `init` uses F090W as the blue channel and omits `label_model`). Both download on first use.

## Install and Run

```
pip install git+https://github.com/SomethingObvious/jwst-peculiar
```

Python 3.11 or newer is required. On Windows, pip installs CPU-only PyTorch, so if you have an NVIDIA GPU, install the CUDA builds of torch and torchvision from [pytorch.org](https://pytorch.org/get-started/locally/) first. Running `jwst-peculiar check survey.yaml` reports which device will be used.

```
jwst-peculiar init mosaics survey.yaml   # write a config from the mosaic file names
jwst-peculiar run survey.yaml            # run check, cut, embed, rank, rank --colour, and compact
jwst-peculiar view survey.yaml           # open rank.csv in a browser
jwst-peculiar view survey.yaml --list compact.csv  # open the compact list
jwst-peculiar label survey.yaml          # fit the classifier to your verdicts
```

[Usage](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/usage.md) describes the config and each command.

[Tier B](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/tierb.md) is a separate pipeline for surveys with many bands, such as MINERVA, and it reads up to 24 NIRCam and 9 harvestable MIRI filters (34 registered entries, since `f2550wr` aliases `f2550w`). It has not had a scored test like those in [results.md](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/results.md), so none of the numbers above describe it.

## Try It on Public Data

[examples/smacs0723.yaml](https://github.com/SomethingObvious/jwst-peculiar/blob/main/examples/smacs0723.yaml) runs the pipeline on Webb's First Deep Field. The four mosaics total 4.2 GB from MAST. Because SMACS 0723 lacks F115W, this example builds only `rank.csv` (no compact or colour list, and neither published model).

```
git clone https://github.com/SomethingObvious/jwst-peculiar.git
cd jwst-peculiar/examples
mkdir mosaics
curl -L -o mosaics/jw02736-o001_t001_nircam_clear-f090w_i2d.fits "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/jw02736-o001_t001_nircam_clear-f090w_i2d.fits"
curl -L -o mosaics/jw02736-o001_t001_nircam_clear-f150w_i2d.fits "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/jw02736-o001_t001_nircam_clear-f150w_i2d.fits"
curl -L -o mosaics/jw02736-o001_t001_nircam_clear-f277w_i2d.fits "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/jw02736-o001_t001_nircam_clear-f277w_i2d.fits"
curl -L -o mosaics/jw02736-o001_t001_nircam_clear-f444w_i2d.fits "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/jw02736-o001_t001_nircam_clear-f444w_i2d.fits"
jwst-peculiar run smacs0723.yaml
jwst-peculiar view smacs0723.yaml
```

On the same laptop, `cut` took a minute and about 3.7 GB of memory, while `embed` took 26 seconds on the GPU or 4.5 minutes on the CPU.

## What It Will Not Do

By default, a stamp requires S/N over 40, a semimajor axis over 0.12", and an area of at least 60 pixels. Detection-band sources at S/N 10 or more that miss the stamp cut (plus small or star-like F444W-only sources) go to the compact list, which requires four bands. Those thresholds can be changed under [`settings:`](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/usage.md#settings), though they were tuned on COSMOS-Web. Rarity is relative to the fields you pass in, although `rank --reference` can compare against a larger survey. Nothing on a ranked list is a discovery until someone has checked the data.

## Tests

```
pip install -e ".[dev]"
pytest
cd web && npm ci && npm test
```

## Licence

[PolyForm Noncommercial License 1.0.0](https://github.com/SomethingObvious/jwst-peculiar/blob/main/LICENSE.md). It is free for noncommercial use such as research or study, and commercial use is not allowed.
