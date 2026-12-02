# jwst-peculiar

[![The viewer on a clumpy galaxy at redshift 1.27 in Webb's First Deep Field, with the ranked list on the left and the verdict buttons on the right](https://raw.githubusercontent.com/SomethingObvious/jwst-peculiar/main/.github/readme/viewer.jpg)](https://somethingobvious.github.io/jwst-peculiar/)

jwst-peculiar finds odd objects in JWST NIRCam mosaics, like mergers, rings and little red dots. It detects every source, drops instrument artefacts, embeds a colour stamp of each with Zoobot and ranks them by how unlike the rest they look. Verdicts you give in its viewer train a classifier that pushes ordinary galaxies down, and sources too small for a stamp get a second list ranked on colour. The [demo](https://somethingobvious.github.io/jwst-peculiar/) is its top 100 in Webb's First Deep Field.

On 148 COSMOS-Web fields (185,811 stamps) it took 2 hours 10 minutes to cut on a laptop CPU and 27 minutes to embed on an RTX 4070 laptop GPU.

## How Well It Works

Each test was scored once against goals set before the run, on lists labelled blind. On 21 held-out COSMOS-Web observations the main top 100 had 27 worth a look and 5 artefacts. On 17 fresh fields from the DAWN JWST Archive, 23% to 70% of the main list's top 100 (or top 5% on small fields) was worth a look. The compact list finds most published little red dots, but faint stars still crowd it on cluster fields, with 4 to 41 artefacts in its top 100 once its artefact models were added. Four of the 17 fields met every goal. Run on PRIMER-COSMOS and checked only afterwards, its lists had six published objects in their first 233 places, from a cool brown dwarf to a pair of colliding ring galaxies. [results.md](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/results.md) has each test.

The label and artefact models are on [Hugging Face](https://huggingface.co/hoyporti/jwst-peculiar-artefacts). `init` names them in the config when the mosaics have F115W, F150W, F277W and F444W, and they download on first use.

## Install and Run

```
pip install git+https://github.com/SomethingObvious/jwst-peculiar
```

It needs Python 3.11 or newer. On Windows pip installs CPU-only PyTorch, so with an NVIDIA GPU install the CUDA builds of torch and torchvision from [pytorch.org](https://pytorch.org/get-started/locally/) first. `jwst-peculiar check` says which device it will use.

```
jwst-peculiar init mosaics survey.yaml   # a config from the mosaics' file names
jwst-peculiar run survey.yaml            # check, cut, embed, rank and compact
jwst-peculiar view survey.yaml           # the list in your browser
jwst-peculiar label survey.yaml          # fit the classifier to your verdicts
```

[Usage](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/usage.md) covers the config and each step.

## Try It on Public Data

[examples/smacs0723.yaml](https://github.com/SomethingObvious/jwst-peculiar/blob/main/examples/smacs0723.yaml) runs it on Webb's First Deep Field. The four mosaics are 4.2 GB from MAST.

```
cd examples
mkdir mosaics
curl -L -o mosaics/jw02736-o001_t001_nircam_clear-f090w_i2d.fits "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/jw02736-o001_t001_nircam_clear-f090w_i2d.fits"
curl -L -o mosaics/jw02736-o001_t001_nircam_clear-f150w_i2d.fits "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/jw02736-o001_t001_nircam_clear-f150w_i2d.fits"
curl -L -o mosaics/jw02736-o001_t001_nircam_clear-f277w_i2d.fits "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/jw02736-o001_t001_nircam_clear-f277w_i2d.fits"
curl -L -o mosaics/jw02736-o001_t001_nircam_clear-f444w_i2d.fits "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/jw02736-o001_t001_nircam_clear-f444w_i2d.fits"
jwst-peculiar run smacs0723.yaml
jwst-peculiar view smacs0723.yaml
```

On the same laptop `cut` took a minute and 3.1 GB of memory, and `embed` took 26 seconds on the GPU or 4.5 minutes on the CPU.

## What It Won't Do

A stamp needs S/N over 40 and a semimajor axis over 0.12" by default, so smaller sources only reach the compact list, which needs four bands. The thresholds can be changed under [`settings:`](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/usage.md#settings) but were tuned on COSMOS-Web. Rarity is relative to the fields you give it, though `rank --reference` can compare against a bigger survey. Nothing it lists is a discovery until someone has checked the data.

## Tests

```
pip install -e .[dev]
pytest
cd web && npm ci && npm test
```

## Licence

[PolyForm Noncommercial License 1.0.0](https://github.com/SomethingObvious/jwst-peculiar/blob/main/LICENSE.md). It's free for noncommercial use like research or study, and commercial use isn't allowed.
