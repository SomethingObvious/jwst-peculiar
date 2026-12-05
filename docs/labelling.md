# Labelling the Blind Pools

Each test in [results.md](results.md) is scored by labelling a shuffled pool from numbered contact sheets before any key or catalogue is opened. This page is meant to be enough for a second labeller to work from on their own.

Each entry receives `I` (worth a look), `O` (ordinary), or `A` (artefact), with a detail after a dash where one fits. When several labels apply, the first in the order below wins.

## Entries

A main entry is a colour stamp of a whole system. In every blind test, those stamps used F277W as red, F150W as green, and F115W as blue.

A compact entry is a four-panel tile 2.4" across, centred on the candidate. The top-left panel is a colour view using F444W, F277W, and F150W as red, green, and blue. F115W is top right, F277W is bottom left, and F444W is bottom right, with each panel stretched to its own centre.

## Artefacts

An entry is an artefact when its centre is not a source on the sky, or when it is a star.

- `A-stripe`: striping or a satellite trail passing through the centre.
- `A-spike`: a bright star's diffraction spike or halo.
- `A-piece`: a clump belonging to a larger galaxy, or the edge of a bright galaxy's halo.
- `A-pixel`: a dot one pixel sharp in one or two bands, such as a hot pixel or cosmic ray.
- `A-move`: two or three similar dots in a short line, each in a different band, caused by an object moving between exposures. NIRCam takes F115W and F150W at different times, and F277W and F444W at different times too, so compare the F115W panel with the blue channel of the colour view, and compare the two bottom panels with each other. Dots at the same positions in both bands of a pair are a close pair or a clumpy galaxy regardless of their colours.
- `A-edge`: an image edge, a gap, or a ghost.
- `A-noise`: nothing at the centre stands out from the noise in the bands where it should appear.
- `A-star`: a point source that is bright in F115W and F150W and fades towards F444W, appearing blue or white in the colour view. A point-like brown dwarf that is faint in F150W and bright in F444W is not a star. For a point between cyan and green, treat it as a star if the middle 5 by 5 pixels of the colour view are more blue (F150W) than green (F277W).

## Worth a Look

An entry is worth a look if an astronomer going through a survey would stop at it.

- A main stamp with tidal tails or bridges (`I-tidal`), a shape disturbed by an interaction (`I-merger`, `I-interaction`, or `I-disturbed`), a ring (`I-ring`), an arc or anything lensed (`I-arc`), a one-sided tail (`I-tadpole` or `I-tail`), or a point nucleus much brighter than its host (`I-nucleus`).
- A main stamp with clumps of a clearly different colour from their host, such as blue or green knots in a red disc (`I-clumps`). A clumpy galaxy whose clumps share its colour is ordinary.
- A main stamp whose source is vivid green (bright in F277W alone) or deep red in the colour view (`I-colour`). A red spiral, edge-on disc, or elliptical with nothing else odd is ordinary, because dusty and distant galaxies are common at these depths.
- A compact point or near-point source that is red (much brighter in F444W than F150W), green (bright in F277W alone), or missing in F115W (a dropout), as well as any brown dwarf.

## Ordinary

Everything else is ordinary, including a normal galaxy, a close pair with no sign of interaction, a small source of ordinary colour, or a faint point whose colour cannot be determined.
