# Results

Each test was scored once against goals set before the run. Both lists were pooled, shuffled and labelled blind from contact sheets, with [labelling.md](labelling.md) from the eighth test on. Counts are one labeller's unless a second is given.

## COSMOS-Web Held-Out Blocks

There were two blocks of 21 observations. The first was set aside before development and the second afterwards, from observations development had used. The goals were at least 50 worth a look and at most 5 artefacts in the main top 100, and recall of known odd objects (published rings, mergers, arcs, dusty edge-on discs and little red dots) of 0.35 in the top 1% and 0.70 in the top 5%.

| Block | Main top 100 | Recall, top 1% and 5% | Compact top 100 |
|---|---|---|---|
| First | 27 worth a look, 5 artefacts | 0.280, 0.602 | not built yet |
| Second | 43 worth a look (57 counting 14 known odd objects labelled ordinary), 0 artefacts | 0.407, 0.593 | 48 artefacts, against a goal of 10 |

## Fresh Surveys

Every field is from the DAWN JWST Archive in F115W, F150W, F277W and F444W, and nothing was tuned on it before its test. K is 100, or 5% of the unflagged objects if that's fewer (from the tenth test on).

| Tests | Main list needs | Compact top 100 allows |
|---|---|---|
| 3 to 7 | 50 of 100 worth a look, at most 5 artefacts | 40 artefacts |
| 8 and 9 | 50 of 100 worth a look, at most 5 artefacts | 20 |
| 10 to 15 | a third of K worth a look, at most 5% of K artefacts | 20 |
| 16 to 18 | half of K worth a look, at most 5% of K artefacts | 10 |

Tests 3 to 7 also needed 70% of the field's published little red dots in the compact catalogue and 60% in its top 5%.

| Test | Field | Main list | Compact top 100, artefacts | Goals |
|---|---|---|---|---|
| 3 | UNCOVER | 53 of 100, 3 artefacts | 29 | met |
| 3 | JADES GOODS-S | 45 of 100, 3 | 42 | missed |
| 4 | GOODS-N | 51 of 100, 1 | 38 | missed on recall (3 of 6 little red dots) |
| 5 | PRIMER-UDS | 64 of 100, 0 | 62 | missed |
| 6 | CEERS | 53 of 100, 4 | 49 | missed |
| 7 | NGDEEP | 47 of 100, 2 (second labeller 48 of 99, 0) | 43 (second labeller 48) | missed |
| 8 | NEP-TDF | 31 of 100, 5 (second labeller 37, 2) | 4 (second labeller 12) | missed |
| 9 | MACS0647 | 23 of 100, 3 | 17 | missed |
| 10 | MRG0138 | 10 of 24, 2 | 28 | missed |
| 11 | El Gordo | 33 of 77, 3 | 10 | met |
| 12 | Abell S1063 | 47 of 100, 5 | 28 | missed |
| 13 | Abell 1689 | 16 of 23, 0 | 41 | missed |
| 14 | Sunrise | 33 of 81, 3 (second labeller 42, 1) | 12 (second labeller 12) | met |
| 15 | J1235 | 59 of 100, 1 (second labeller 53, 2) | 9 (second labeller 7) | met |
| 16 | RJ0018+1626 | 30 of 56, 0 (second labeller 26, 1) | 12 (second labeller 9) | missed |
| 17 | Sunburst | 18 of 37, 2 (second labeller 11, 3) | 18 of the 97 that passed the tests (second labeller 14) | missed |
| 18 | RXJ2129 | 14 of 28, 2 (second labeller 16, 2) | 20 (second labeller 14) | missed |

The compact list used two artefact models from the eighth test and the `blue` test from the fourteenth. The main list used a label model pooled over the surveys labelled so far from the ninth.

Of the little red dots in a published catalogue ([arXiv:2404.03576](https://arxiv.org/abs/2404.03576)), the compact list put 16 of 23 in its top 5% on UNCOVER, 26 of 34 on JADES, 83 of 117 on PRIMER-UDS, 45 of 57 on CEERS and 6 of 10 on NGDEEP.

## PRIMER-COSMOS Recovery

This wasn't a scored test. Both PRIMER-COSMOS mosaics from the DAWN JWST Archive (v7.4, east and west) were run with the published models, the main list to 500 and the compact list to 500, and only then checked against published objects.

| Published object | List and place |
|---|---|
| Shabgard, a cool brown dwarf ([arXiv:2610.07861](https://arxiv.org/abs/2610.07861)) | compact, west 3 |
| CAPERS-LRD-z9, a little red dot at z 9.288 ([arXiv:2505.04609](https://arxiv.org/abs/2505.04609)) | compact, east 21 |
| CW-LRD-z10, a little red dot candidate at z 10 or more ([arXiv:2508.00057](https://arxiv.org/abs/2508.00057)) | compact, west 233 |
| A galaxy at z 10.27 ([arXiv:2507.08245](https://arxiv.org/abs/2507.08245)) | compact, east 215 |
| A galaxy at z 9.30 ([arXiv:2606.30787](https://arxiv.org/abs/2606.30787)) | compact, west 41 |
| The Cosmic Owl, colliding ring galaxies at z 1.14 ([arXiv:2506.10058](https://arxiv.org/abs/2506.10058)) | main, west 44 |

## Label Model

A label model refitted on all 2,424 labels (sha256 starting c7734931) was compared with the pooled model before it (81c533fc) on three clusters. Both were fitted on labels by the labeller who judged them, and the refitted one is in use.

| Field | Counted | Earlier model | Refitted model |
|---|---|---|---|
| SGAS1723 | top 11 | 4 worth a look, 1 artefact | 4, 1 |
| PLCK G165 and PLCK G191 | both top 100s | 78, 6 (second labeller 68, 5) | 98, 3 (second labeller 78, 3) |

## Limits

- Most counts rest on one labeller. Two passes over the same entries disagreed on up to a fifth of main verdicts and a third of compact artefacts, so a gap under 20% is within labelling noise.
- There's no blind base rate. Before the tests, 200 development systems drawn at random from places 101 to 2,000 of 141,672 had 31 worth a look, and 200 more from a later ranking had 51.
- The goals differ between tests.
- Faint stars that F115W doesn't detect are still the compact list's main artefact on cluster fields.
