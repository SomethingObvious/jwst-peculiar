# jwst-peculiar

[![The viewer on the 17th oddest object in Webb's First Deep Field, a clumpy galaxy at redshift 1.27, with the ranked list on the left and its RA, Dec and verdict buttons on the right](https://raw.githubusercontent.com/SomethingObvious/jwst-peculiar/main/.github/readme/viewer.jpg)](https://somethingobvious.github.io/jwst-peculiar/)

jwst-peculiar looks for odd objects in JWST NIRCam mosaics, like mergers, rings, little red dots and the strange things nobody has a name for. It finds every source in a field, drops the ones that are instrument artefacts, embeds a colour stamp of each with Zoobot and ranks them by how unlike every other object they look. Verdicts you give in its viewer train a small classifier that pushes big ordinary galaxies down the list. Sources too small for a stamp get a second list, ranked on their colours. The [demo](https://somethingobvious.github.io/jwst-peculiar/) is its top 100 in Webb's First Deep Field.

On 148 COSMOS-Web fields (185,811 stamps) it took 2 hours 10 minutes on a laptop CPU to cut and 27 minutes on an RTX 4070 laptop GPU to embed, or about 6 hours on the CPU alone.

## How Well It Works

It was judged once on 21 COSMOS-Web observations it had never seen, against goals written down before the run, with the top 100 labelled blind by a single labeller. That top 100 had 57 worth a second look and no artefacts, and it found 0.41 of the known odd objects in its top 1% of systems and 0.59 in its top 5%, short of the 0.70 goal, as it finds mergers and rings well and lenses badly.

After that it was run once each on 14 surveys it had never seen, from UNCOVER and JADES to six lensing clusters, every time with the goals and the blind labelling fixed in writing before the run. The finish line was two fresh surveys in a row meeting every goal, and Sunrise and then J1235 met it. On J1235 the main top 100 had 59 worth a look and 1 artefact, and the compact top 100 had 9 artefacts. With every main list labelled to [one rubric](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/labelling.md), its top 100 (or top 5% of objects on a small field) is between 28% and 47% worth a look, with no more than 5% artefacts on most surveys. The last four clusters, El Gordo, Abell S1063, Abell 1689 and Sunrise, met the main goal of a third. The compact list puts most known little red dots in its top 5%, but faint stars and compact blue cluster members crowded its top 100 on busy fields, with 10 artefacts there on El Gordo, 28 on MRG0138 and Abell S1063 and 41 on Abell 1689, against a goal of 20. A test that drops every point brightest in the short bands followed, and Sunrise had 12 under it. That test also drops a third to three fifths of each survey's compact candidates, so the compact list is now a list of sources with extra light in the long bands.

Those runs used a label model pooled over every survey's labels and two artefact models fine-tuned on labelled compact tiles, which aren't shipped with the package yet, so a fresh install ranks on rarity and on the verdicts you give it. [objects-plan.md](https://github.com/SomethingObvious/jwst-peculiar/blob/main/docs/objects-plan.md) has every goal and result.

## Install and Run

```
python -m venv .venv
.venv\Scripts\activate        # or source .venv/bin/activate
pip install -e .
```

It needs Python 3.11 or newer, and `pip install git+https://github.com/SomethingObvious/jwst-peculiar` installs it without a clone. On Windows pip installs the CPU build of PyTorch even when there is an NVIDIA GPU, so install the CUDA builds of torch and torchvision from [pytorch.org](https://pytorch.org/get-started/locally/) first if you have one. `embed` ran 9 times faster on a laptop GPU than on its CPU. `jwst-peculiar check` says which device it will use.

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

On a laptop `cut` took a minute and 3.7 GB of memory, and `embed` took 22 seconds on its GPU or 3.5 minutes on its CPU, after downloading the Zoobot weights the first time. `view` opens the list in your browser.

## What It Won't Do

By default a stamp needs S/N over 40 and a semimajor axis over 0.12", so anything smaller only reaches the compact list, which needs four bands. Those and the other thresholds can be changed under `settings:` in the config, as [the usage guide](docs/usage.md#settings) shows, though they were tuned on COSMOS-Web's F115W, F150W, F277W and F444W. Rarity is relative to the fields you give it, so whatever is common there counts as ordinary, though `rank --reference` can add a bigger survey's objects to compare against. Nothing it lists is a discovery until someone has looked at the data.

## Tests

```
pip install -e .[dev]
pytest
cd web && npm ci && npm test
```

## Licence

It's under the [PolyForm Noncommercial License 1.0.0](https://github.com/SomethingObvious/jwst-peculiar/blob/main/LICENSE.md). You can use it, change it and share it for anything noncommercial like research or study. Commercial use isn't allowed.
