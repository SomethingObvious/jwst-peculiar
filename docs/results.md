# Results

Each test below was scored once, with its goals written down before the run. The main and compact lists were pooled, shuffled and labelled blind from contact sheets with [labelling.md](labelling.md) (written from the eighth test on) before the key was opened. Worth a look and artefact counts are one labeller's unless a second is given.

## COSMOS-Web Held-Out Blocks

Two blocks of 21 COSMOS-Web observations were each scored once. The first was set aside before development began, and the second after the first block's run, from observations development had used until then, so it isn't fully held out. The goal was at least 50 worth a look and at most 5 artefacts in the main top 100, and at least 0.35 of known odd objects (published rings, mergers, arcs, dusty edge-on discs and little red dots, not lenses) in the top 1% of systems and 0.70 in the top 5%.

| Block | Main top 100 | Recall, top 1% and 5% | Compact top 100 |
|---|---|---|---|
| First | 27 worth a look, 5 artefacts | 0.280, 0.602 | not built yet |
| Second | 43 worth a look as labelled, or 57 counting 14 known odd objects labelled ordinary, 0 artefacts | 0.407, 0.593 | 48 artefacts, against a goal of 10 |

## Fresh Surveys

Nothing was tuned on these fields before their test. All are from the DAWN JWST Archive in F115W, F150W, F277W and F444W. K is the main list's depth, 100 or 5% of the unflagged objects if that's fewer (from the tenth test on).

| Tests | Main list needs | Compact top 100 allows |
|---|---|---|
| 3 to 7 | 50 of 100 worth a look, at most 5 artefacts | 40 artefacts |
| 8 and 9 | 50 of 100 worth a look, at most 5 artefacts | 20 |
| 10 to 15 | a third of K worth a look, at most 5% of K artefacts | 20 |
| 16 to 18 | half of K worth a look, at most 5% of K artefacts | 10 |

Tests 3 to 7 also needed 70% of the published little red dots inside the field in the compact catalogue and 60% in its top 5%.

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

From the eighth test the compact list used two fine-tuned artefact models, and from the fourteenth the `blue` test. From the ninth the main list used a label model pooled over the surveys labelled so far.

Of the little red dots in a published catalogue of them ([arXiv:2404.03576](https://arxiv.org/abs/2404.03576)), the compact list put 16 of 23 in its top 5% on UNCOVER, 26 of 34 on JADES, 83 of 117 on PRIMER-UDS, 45 of 57 on CEERS and 6 of 10 on NGDEEP.

## Label Model

A label model refitted on every survey's labels (2,424 rows, sha256 starting c7734931) was compared with the pooled model before it (81c533fc) on three clusters.

| Field | Counted | Earlier model | Refitted model |
|---|---|---|---|
| SGAS1723 | top 11 | 4 worth a look, 1 artefact | 4, 1 |
| PLCK G165 and PLCK G191 | both top 100s | 78, 6 (second labeller 68, 5) | 98, 3 (second labeller 78, 3) |

The refitted model is the one in use. Both models were fitted on labels by the labeller who judged them.

## Limits

- Most counts rest on one labeller, and no label has been checked by an astronomer. Two passes by one labeller over the same entries disagreed on up to a fifth of main verdicts and a third of compact artefacts, so a gap of 20% between two lists can't be told from labelling noise.
- There's no blind base rate. Before the tests, 200 development systems drawn at random from places 101 to 2,000 of 141,672 had 31 worth a look, and 200 more drawn the same way from a later ranking had 51.
- The goals differ between tests, as the table above shows.
- Faint stars that F115W doesn't detect remain the compact list's main artefact on cluster fields.
