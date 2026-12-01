# jwst-peculiar

[![The viewer on the 17th oddest object in Webb's First Deep Field, a clumpy galaxy at redshift 1.27, with the ranked list on the left and its RA, Dec and verdict buttons on the right](https://raw.githubusercontent.com/SomethingObvious/jwst-peculiar/main/.github/readme/viewer.jpg)](https://somethingobvious.github.io/jwst-peculiar/)

jwst-peculiar looks for odd objects in JWST NIRCam mosaics, like mergers, rings, little red dots and the strange things nobody has a name for. It finds every source in a field, drops the ones that are instrument artefacts, embeds a colour stamp of each with Zoobot and ranks them by how unlike every other object they look. Verdicts you give in its viewer train a small classifier that pushes big ordinary galaxies down the list. Sources too small for a stamp get a second list, ranked on their colours. The [demo](https://somethingobvious.github.io/jwst-peculiar/) is its top 100 in Webb's First Deep Field.

On 148 COSMOS-Web fields (185,811 stamps) it took 2 hours 10 minutes on a laptop CPU to cut and 27 minutes on an RTX 4070 laptop GPU to embed.

## How Well It Works

Every test was scored once against goals written down before the run, with the lists labelled blind by one labeller. On a held-out block of 21 COSMOS-Web observations the main top 100 had 27 worth a second look and 5 artefacts. A second block, set aside later from observations that development had already used, had 43 worth a look as labelled (57 counting 14 known odd objects the labeller called ordinary) and no artefacts. On 17 fresh fields from the DAWN JWST Archive the main list's top K (100, or 5% of the objects on a small field) was between 23% and 70% worth a look. The compact list finds most published little red dots, but faint stars still crowd it on cluster fields, with 4 to 41 artefacts in its top 100 on the 11 fields run with its artefact models. Four of the 17 fields met every goal. [results.md](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/results.md) has each test.

Those runs used a label model and two artefact models trained on the labels. They're on [Hugging Face](https://huggingface.co/hoyporti/jwst-peculiar-artefacts), and `init` names them in the config when the mosaics have the F115W, F150W, F277W and F444W they were trained on, so they download the first time they're needed.

## Install and Run

```
python -m venv .venv
.venv\Scripts\activate        # or source .venv/bin/activate
pip install -e .
```

It needs Python 3.11 or newer, and `pip install git+https://github.com/SomethingObvious/jwst-peculiar` installs it without a clone. On Windows pip installs the CPU build of PyTorch even when there is an NVIDIA GPU, so install the CUDA builds of torch and torchvision from [pytorch.org](https://pytorch.org/get-started/locally/) first if you have one. `jwst-peculiar check` says which device it will use.

A YAML file says where a survey's mosaics are, and `init` writes one from the file names in a folder of them.

```yaml
name: cosmos-web
out: runs/cosmos-web
pattern: mosaics/{field}_{band}_sci.fits
bands: [f115w, f150w, f277w, f444w]
```

```
jwst-peculiar init mosaics survey.yaml
jwst-peculiar run survey.yaml
jwst-peculiar view survey.yaml
jwst-peculiar label survey.yaml
```

`run` checks the config, then cuts, embeds and ranks, and lists the compact sources when the bands allow it. [Usage](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/usage.md) covers each step on its own and how to label well.

## Try It on Public Data

[examples/smacs0723.yaml](https://github.com/SomethingObvious/jwst-peculiar/blob/main/examples/smacs0723.yaml) runs it on Webb's First Deep Field, which is what the demo shows. The four mosaics are 4.2 GB from MAST, and `curl` comes with Windows 10 and later, macOS and Linux.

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

On the same laptop `cut` took a minute and 3.1 GB of memory, and `embed` took 26 seconds on its GPU or 4.5 minutes on its CPU, after downloading the Zoobot weights the first time. `view` opens the list in your browser.

## What It Won't Do

By default a stamp needs S/N over 40 and a semimajor axis over 0.12", so anything smaller only reaches the compact list, which needs four bands. Those and the other thresholds can be changed under `settings:` in the config, as [the usage guide](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/usage.md#settings) shows, though they were tuned on COSMOS-Web's F115W, F150W, F277W and F444W. Rarity is relative to the fields you give it, so whatever is common there counts as ordinary, though `rank --reference` can add a bigger survey's objects to compare against. Nothing it lists is a discovery until someone has looked at the data.

## Tests

```
pip install -e .[dev]
pytest
cd web && npm ci && npm test
```

## Licence

It's under the [PolyForm Noncommercial License 1.0.0](https://github.com/SomethingObvious/jwst-peculiar/blob/main/LICENSE.md). You can use it, change it and share it for anything noncommercial like research or study. Commercial use isn't allowed.
