"""Run `rank`, `like`, and `label` for rarity, example search, and the label model.

Rarity is one minus the cosine similarity to the fifth nearest object that shares no
sky with it, so the crops of one galaxy never vouch for each other.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression

from jwst_peculiar.config import (
    NIRCAM_SHARPEST,
    OBJECT_TESTS,
    OBJECT_VERSION,
    Settings,
    current,
    model_file,
    read_config,
    written,
)
from jwst_peculiar.triage import greedy_dpp
from jwst_peculiar.verdicts import read_verdicts

if TYPE_CHECKING:
    import numpy.typing as npt

    from jwst_peculiar.config import Config

    Floats = npt.NDArray[np.float64]

K = 5
MODEL = "label_model.npz"
ENCODERS = ("nano", "small", "base")
# Map each viewer verdict to what it teaches the label model. A known odd object
# teaches as much about what is worth a look as a new one does.
CLASSES = {"artifact": 0, "not_anomalous": 1, "interesting": 2, "known": 2}
BAD, ORDINARY, WORTH = 0, 1, 2
SAMPLE_FROM, SAMPLE_TO = 100, 2000
# Require this many verdicts of each kind before `label` fits a model.
MIN_VERDICTS = 5
# An object a brighter neighbour outshines is still a real galaxy, so it stays a
# neighbour for rarity and is only kept off the list.
HIDE_ONLY = ("outshone",)
# Unsaturated stars hold 0.67 to 0.74 of their 0.25" flux within 0.1" in F277W,
# against a star limit of 0.70, so the colour list keeps what is below 0.6 of the
# limit's scale and leaves points to the compact list. Saturated stars run lower and
# a few get in, but cutting lower loses more compact galaxies than it does stars.
RESOLVED = 0.6 / NIRCAM_SHARPEST[1][2]
# Set the candidate pool multiplier and floor before greedy DPP diversification.
DIVERSE_MULT, DIVERSE_FLOOR = 5, 1000
# A colour is only odd if both long bands measure it, and at 10 sigma its error is
# about 0.1 mag. Below that the list fills with spikes and noise.
COLOUR_SN = 10.0


@dataclass
class Objects:
    """Hold every cut object in a run, with its embedding and its place on the sky."""

    t: pd.DataFrame
    e: npt.NDArray[np.float32]
    # Store the tests that the config's settings say not to act on.
    skip: tuple[str, ...] = ()

    @property
    def flagged(self) -> npt.NDArray[np.bool_]:
        """Say which objects any test caught."""
        return Settings(skip=self.skip).flagged(self.t)

    @property
    def pool(self) -> npt.NDArray[np.bool_]:
        """Say which objects are caught by no artefact test and count as neighbours."""
        return ~Settings(skip=(*self.skip, *HIDE_ONLY)).flagged(self.t)


def load(cfg: Config, encoder: str = "nano", *, embedded: bool = True) -> Objects:
    """Read every field's objects, and their embeddings unless `embedded` is False."""
    name = "embeddings.npy" if encoder == "nano" else f"embeddings_{encoder}.npy"
    cats, embs = [], []
    for field in cfg.cut_fields():
        folder = cfg.out / "fields" / field
        if embedded and not (folder / name).exists():
            msg = f"{field} has no {name}. Run jwst-peculiar embed first."
            raise SystemExit(msg)
        cat = pd.read_csv(folder / "objects.csv", dtype={"field": str})
        # A tile with no objects reads back untyped, which would turn every column into
        # Python objects.
        if len(cat):
            emb = np.load(folder / name) if embedded else np.zeros((len(cat), 0))
            if len(emb) != len(cat):
                msg = (
                    f"{field} has {len(emb)} rows in {name} but {len(cat)} in "
                    "objects.csv. Run jwst-peculiar embed again."
                )
                raise SystemExit(msg)
            cats.append(cat)
            embs.append(emb)
    if not cats:
        msg = "No field has any objects."
        raise SystemExit(msg)
    t = pd.concat(cats, ignore_index=True)
    current(t, OBJECT_TESTS, cfg.out, version=OBJECT_VERSION)
    t["id"] = t.field + ":" + t.label.astype(str)
    return Objects(t, np.concatenate(embs).astype(np.float32), cfg.settings.skip)


def on_sphere(
    ra: Floats | pd.Series[float] | list[float],
    dec: Floats | pd.Series[float] | list[float],
) -> Floats:
    """Return points on a sphere of radius one radian in arcsec."""
    a, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    unit = np.column_stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    return np.asarray(unit * np.degrees(1) * 3600, float)


class Sky:
    """Find which objects share sky so a galaxy's crops never vouch for each other."""

    def __init__(self, t: pd.DataFrame) -> None:
        self.xy = on_sphere(t.ra, t.dec)
        self.half = t.half.to_numpy()
        self.tree = cKDTree(self.xy)
        self.reach = float(self.half.max(initial=0))

    def near(self, i: int, *, radius: float | None = None) -> list[int]:
        """Return objects closer to `i` than `radius`, or the larger half-width."""
        if radius is not None:
            hits = self.tree.query_ball_point(self.xy[i], max(radius, 0.0))
            return [int(j) for j in hits]
        hits = self.tree.query_ball_point(self.xy[i], self.reach)
        d = np.linalg.norm(self.xy[hits] - self.xy[i], axis=1)
        lim = np.maximum(self.half[i], self.half[hits])
        return [int(j) for j, dj, lj in zip(hits, d, lim, strict=True) if dj < lj]

    def unique(
        self,
        order: npt.NDArray[np.intp],
        n: int,
        *,
        tight_arcsec: float | None = None,
    ) -> list[int]:
        """Walk an ordering and keep the first object of each system, up to `n`."""
        if n <= 0:
            return []
        keep: list[int] = []
        taken: set[int] = set()
        for i in order:
            idx = int(i)
            if idx in taken:
                continue
            keep.append(idx)
            taken.add(idx)
            taken.update(self.near(idx, radius=tight_arcsec))
            if len(keep) == n:
                break
        return keep


def rarity(
    e: npt.NDArray[np.float32],
    sky: Sky,
    *,
    block: int = 1024,
    ref: npt.NDArray[np.float32] | None = None,
    k: int = K,
) -> Floats:
    """Return one minus the cosine to the k-th nearest object sharing no sky."""
    others = e if ref is None else np.concatenate([e, ref])
    if len(others) <= 1:
        return np.ones(len(e))
    # A block of similarities stays near 200 MB however big the reference is.
    block = max(16, min(block, 50_000_000 // len(others)))
    # A run of a handful of objects makes do with the farthest neighbour it has.
    k_eff = min(max(1, k), len(others) - 1)
    out = np.empty(len(e))
    for i in range(0, len(e), block):
        s = e[i : i + block] @ others.T
        n_other = len(others)
        for a in range(len(s)):
            near = sky.near(i + a)
            s[a, near] = -np.inf
            elig = n_other - len(near)
            if elig <= 0:
                out[i + a] = 1.0
            else:
                rk = min(k_eff, elig)
                out[i + a] = 1.0 - float(np.partition(s[a], -rk)[-rk])
    return out


def read_labels(cfg: Config) -> pd.DataFrame:
    """Return the verdicts given in the viewer, as id and verdict."""
    saved = read_verdicts(cfg.out)
    verdicts = [r["verdict"] or "" for r in saved.values()]
    return pd.DataFrame({"id": list(saved), "label": verdicts}, dtype=str)


def fit(e: npt.NDArray[np.float32], y: npt.NDArray[np.intp]) -> dict[str, Any]:
    """Fit the label model, a balanced multinomial logistic regression with C 0.1."""
    clf = (
        LogisticRegression(class_weight="balanced", max_iter=5000)
        .set_params(C=0.1)
        .fit(e, y)
    )
    return {"coef": clf.coef_, "intercept": clf.intercept_, "classes": clf.classes_}


def p_classes(
    model: dict[str, Any], e: npt.NDArray[np.float32]
) -> tuple[Floats, Floats, Floats]:
    """Return `(p_bad, p_ordinary, p_worth)` class probabilities under `model`."""
    coef = model["coef"]
    if e.shape[1] != coef.shape[1]:
        msg = (
            f"Label model expects {coef.shape[1]}-dim embeddings, got {e.shape[1]}. "
            "Retrain the label model for this encoder or pass --image-only."
        )
        raise SystemExit(msg)
    z = e @ coef.T + model["intercept"]
    if z.ndim == 1 or z.shape[1] == 1:
        p1 = 1.0 / (1.0 + np.exp(-np.clip(z.ravel(), -500.0, 500.0)))
        p = np.column_stack([1.0 - p1, p1])
    else:
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
    cls = [int(c) for c in model["classes"]]
    zeros = np.zeros(len(e), dtype=float)
    p_bad = np.asarray(p[:, cls.index(BAD)], float) if BAD in cls else zeros
    p_ord = np.asarray(p[:, cls.index(ORDINARY)], float) if ORDINARY in cls else zeros
    p_w = np.asarray(p[:, cls.index(WORTH)], float) if WORTH in cls else zeros
    return p_bad, p_ord, p_w


def p_worth(model: dict[str, Any], e: npt.NDArray[np.float32]) -> Floats:
    """Return each row's chance of being worth a look under the model."""
    return p_classes(model, e)[2]


def _away(obj: Objects, other: Objects) -> npt.NDArray[np.bool_]:
    sky = Sky(obj.t)
    pool = other.t.loc[other.pool]
    xy = on_sphere(pool.ra, pool.dec)
    half = np.maximum(pool.half.to_numpy(), sky.reach)
    d, _ = sky.tree.query(xy, distance_upper_bound=float(half.max(initial=0)))
    return np.asarray(d > half, dtype=bool)


def reference(obj: Objects, other: Objects) -> npt.NDArray[np.float32]:
    """Return the embeddings of another run's neighbours, less any on this run's sky."""
    return np.asarray(other.e[other.pool][_away(obj, other)], np.float32)


def load_label_model(cfg: Config) -> dict[str, Any] | None:
    """Load the run's or configured hub label model, or return None when unset."""
    path = cfg.out / MODEL
    if not path.exists():
        if cfg.label_model is None:
            return None
        path = model_file(cfg.label_model, MODEL)
        if not path.is_file():
            msg = f"The config names a label model at {path}, but there's none."
            raise SystemExit(msg)
    with np.load(path) as z:
        return dict(z)


def scores(
    cfg: Config,
    obj: Objects,
    ref: npt.NDArray[np.float32] | None = None,
    *,
    k: int = K,
    use_model: bool = True,
) -> tuple[Floats, Floats | None]:
    """Return rarity and, if a model exists, rarity times the worth-a-look chance."""
    pool = obj.pool
    rar = np.full(len(pool), -np.inf)
    sky = Sky(obj.t.loc[pool].reset_index(drop=True))
    rar[pool] = rarity(obj.e[pool], sky, ref=ref, k=k)
    if not use_model:
        return rar, None
    model = load_label_model(cfg)
    if model is None:
        return rar, None
    weighted = np.full(len(pool), -np.inf)
    if pool.any():
        weighted[pool] = rar[pool] * p_worth(model, obj.e[pool])
    return rar, weighted


def _fit_pool(
    x: Floats,
    use: npt.NDArray[np.bool_],
    *,
    s: Settings,
    ref_t: pd.DataFrame | None,
) -> Floats:
    if ref_t is None:
        return x[use]
    from jwst_peculiar import compact  # noqa: PLC0415 compact imports this module

    xr, xre = compact.features(ref_t, s=s)
    ok_ref = np.isfinite(xr).all(axis=1) & np.isfinite(xre).all(axis=1)
    return np.asarray(xr[ok_ref], dtype=float)


def colour_rarity(
    t: pd.DataFrame,
    use: npt.NDArray[np.bool_],
    s: Settings,
    *,
    ref_t: pd.DataFrame | None = None,
) -> Floats:
    """Return how far each resolved object sits from `use` or `ref_t` in colour.

    This ranks objects by the compact list's mixture of three colours and two
    long-wave concentrations because the encoder barely sees colour, and faint
    dropouts and very red galaxies differ from the rest mostly in colour. When `ref_t`
    is given, the mixture is fitted on `ref_t` instead of `t` to prevent cluster-field
    bias and self-vouching.

    Returns:
        Array of colour rarity scores, with `-inf` for unresolved or excluded rows.
    """
    from jwst_peculiar import compact  # noqa: PLC0415 compact imports this module

    x, xe = compact.features(t, s=s)
    # An object off one band's footprint has no colour to rank.
    use = use & np.isfinite(x).all(axis=1) & np.isfinite(xe).all(axis=1)
    out = np.full(len(t), -np.inf)
    fit_x = _fit_pool(x, use, s=s, ref_t=ref_t)
    if len(fit_x) < 2 or not use.any():  # noqa: PLR2004 the two a mixture needs
        return out
    fits_ = [
        compact.rarity(compact.fit(fit_x, seed), x[use], xe[use])
        for seed in range(compact.FITS)
    ]
    out[use] = np.mean(fits_, axis=0)
    b = s.compact_bands[2]
    f10, f25 = t[f"f_{b}_10"].to_numpy(float), t[f"f_{b}_25"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = f10 / f25
        sn = np.min(
            [t[f"f_{c}_10"] / t[f"e_{c}_10"] for c in s.compact_bands[2:]], axis=0
        )
    resolved = (f10 > 0) & (f25 > 0) & (ratio < RESOLVED * s.psf_sharpest[2])
    return np.where(resolved & (sn >= COLOUR_SN), out, -np.inf)


def ranked(
    cfg: Config,
    obj: Objects,
    score: Floats,
    *,
    n: int,
    dedupe_arcsec: float | None = None,
) -> list[int]:
    """Return the top `n` systems by `score`, leaving out flagged and known objects."""
    lab = read_labels(cfg)
    sky = Sky(obj.t)
    known = obj.t.id.isin(set(lab.id[lab.label == "known"])).to_numpy(copy=True)
    if known.any():
        # Suppress sibling crops within the known object's own crop (or explicit
        # radius) so a tiny known satellite does not hide a large unrelated galaxy.
        hits = [
            j
            for i in np.flatnonzero(known)
            for j in sky.near(
                int(i),
                radius=dedupe_arcsec
                if dedupe_arcsec is not None
                else float(sky.half[i]),
            )
        ]
        known[hits] = True
    shown = np.where(obj.flagged | known, -np.inf, score)
    order = sky.unique(np.argsort(-shown), n, tight_arcsec=dedupe_arcsec)
    return [i for i in order if np.isfinite(shown[i])]


def diverse_ranked(
    cfg: Config,
    obj: Objects,
    score: Floats,
    *,
    n: int,
    dedupe_arcsec: float | None = None,
) -> list[int]:
    """Return `n` diverse top systems selected from the leading pool via greedy DPP."""
    pool_n = min(len(obj.t), max(n * DIVERSE_MULT, DIVERSE_FLOOR))
    cand = ranked(cfg, obj, score, n=pool_n, dedupe_arcsec=dedupe_arcsec)
    if not cand:
        return []
    picked = greedy_dpp(score[cand], obj.e[cand], k=n)
    return [cand[i] for i in picked]


def _save_list(
    cfg: Config, obj: Objects, top: list[int], *, score: Floats, name: str
) -> Path:
    cols = ["id", "field", "ra", "dec", "half", "sn", "a_arcsec"]
    out = obj.t.iloc[top][cols].assign(rank=range(1, len(top) + 1), score=score[top])
    path = cfg.out / name
    with written(path) as tmp:
        out.to_csv(tmp, index=False)
    return path


def write_sample(
    cfg: Config,
    obj: Objects,
    score: Floats,
    *,
    n: int,
    dedupe_arcsec: float | None = None,
) -> Path:
    """Write `n` systems drawn at random from places 101 to 2,000 to sample.csv."""
    judged = set(read_labels(cfg).id)
    order = ranked(cfg, obj, score, n=SAMPLE_TO, dedupe_arcsec=dedupe_arcsec)
    pool = [
        (place, i)
        for place, i in enumerate(order, start=1)
        if place > SAMPLE_FROM and obj.t.id.iloc[i] not in judged
    ]
    if not pool:
        msg = (
            f"No unjudged systems remain past place {SAMPLE_FROM} "
            f"(found {len(order)} ranked)."
        )
        raise SystemExit(msg)
    rng = np.random.default_rng(len(judged))
    picks = sorted(rng.choice(len(pool), min(n, len(pool)), replace=False))
    places = [pool[k][0] for k in picks]
    rows = [pool[k][1] for k in picks]
    cols = ["id", "field", "ra", "dec", "half", "sn", "a_arcsec"]
    out = obj.t.iloc[rows][cols].assign(rank=places, score=score[rows])
    path = cfg.out / "sample.csv"
    with written(path) as tmp:
        out.to_csv(tmp, index=False)
    return path


def write_colour(
    cfg: Config,
    *,
    n: int,
    reference_path: Path | None = None,
    dedupe_arcsec: float | None = None,
) -> Path:
    """Write the top `n` resolved systems by colour rarity to colour.csv."""
    from jwst_peculiar import compact  # noqa: PLC0415 compact imports this module

    if not compact.has_bands(cfg):
        msg = f"The colour list needs {', '.join(cfg.settings.compact_bands)}."
        raise SystemExit(msg)
    obj = load(cfg, embedded=False)
    ref_t: pd.DataFrame | None = None
    if reference_path is not None:
        other = load(read_config(reference_path), embedded=False)
        ref_t = other.t.loc[other.pool].loc[_away(obj, other)]
        print(f"{len(ref_t)} colour reference objects")
    score = colour_rarity(obj.t, ~obj.flagged, cfg.settings, ref_t=ref_t)
    top = ranked(cfg, obj, score, n=n, dedupe_arcsec=dedupe_arcsec)
    return _save_list(cfg, obj, top, score=score, name="colour.csv")


def _rank_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jwst-peculiar rank CONFIG")
    p.add_argument("-n", type=int, default=500, help="Set how many systems to list.")
    p.add_argument(
        "--image-only",
        action="store_true",
        help="Rank by plain rarity without a label model.",
    )
    p.add_argument(
        "--sample",
        action="store_true",
        help="Write n systems from places 101 to 2,000 at random to sample.csv.",
    )
    p.add_argument(
        "--colour",
        action="store_true",
        help="Rank resolved objects by how odd their colours are and write colour.csv.",
    )
    p.add_argument(
        "--reference",
        type=Path,
        help="Use another run's config whose objects form the reference pool.",
    )
    p.add_argument(
        "--dedupe-arcsec",
        type=float,
        default=None,
        help="Use a tight sky deduplication radius in arcsec instead of stamp "
        "half-width.",
    )
    p.add_argument(
        "--diverse",
        action="store_true",
        help="Reorder top candidates with greedy DPP for morphological diversity.",
    )
    p.add_argument(
        "--k",
        type=int,
        default=K,
        help=f"Set the nearest neighbour rank for rarity (default {K}).",
    )
    p.add_argument("--encoder", choices=ENCODERS, default="nano")
    return p


def rank_main(cfg: Config, argv: list[str]) -> int:
    """Write the rarity list, a random sample to label, or the colour list."""
    p = _rank_parser()
    a = p.parse_args(argv)
    if a.colour and (a.sample or a.image_only or a.diverse):
        p.error("--colour takes no --sample, --image-only or --diverse")
    if a.diverse and a.sample:
        p.error("--diverse takes no --sample")
    if a.colour:
        path = write_colour(
            cfg,
            n=a.n,
            reference_path=a.reference,
            dedupe_arcsec=a.dedupe_arcsec,
        )
        print(f"list in {path}")
        return 0
    obj = load(cfg, encoder=a.encoder)
    ref = None
    if a.reference:
        ref = reference(obj, load(read_config(a.reference), encoder=a.encoder))
        print(f"{len(ref)} reference objects")
    rar, weighted = scores(cfg, obj, ref, k=a.k, use_model=not a.image_only)
    use = rar if weighted is None else weighted
    if a.sample:
        path = write_sample(cfg, obj, use, n=a.n, dedupe_arcsec=a.dedupe_arcsec)
    else:
        picker = diverse_ranked if a.diverse else ranked
        top = picker(cfg, obj, use, n=a.n, dedupe_arcsec=a.dedupe_arcsec)
        path = _save_list(cfg, obj, top, score=use, name="rank.csv")
    how = "rarity" if use is rar else f"rarity and {MODEL}"
    print(f"{len(obj.t)} objects, {int(obj.flagged.sum())} flagged, by {how}")
    print(f"list in {path}")
    return 0


def find(obj: Objects, sky: Sky, seed: str) -> int:
    """Return the row of a seed given as FIELD:LABEL, or RA,DEC within 1 arcsec."""
    if ":" in seed:
        hit = np.flatnonzero(obj.t.id.to_numpy() == seed)
        if len(hit):
            return int(hit[0])
    else:
        try:
            ra, dec = (float(v) for v in seed.split(","))
        except ValueError:
            msg = f"A seed is FIELD:LABEL or RA,DEC in degrees, not {seed}."
            raise SystemExit(msg) from None
        d, j = sky.tree.query(on_sphere([ra], [dec])[0])
        if d < 1.0:
            return int(j)
    msg = f"No object in the run matches the seed {seed}."
    raise SystemExit(msg)


def like_main(cfg: Config, argv: list[str]) -> int:
    """Write the objects most like one or more seeds, by mean cosine similarity."""
    p = argparse.ArgumentParser(prog="jwst-peculiar like CONFIG")
    p.add_argument(
        "seeds",
        nargs="+",
        help="Provide FIELD:LABEL ids or RA,DEC in degrees.",
    )
    p.add_argument("-n", type=int, default=100)
    p.add_argument("--encoder", choices=ENCODERS, default="nano")
    a = p.parse_args(argv)
    obj = load(cfg, encoder=a.encoder)
    sky = Sky(obj.t)
    rows = [find(obj, sky, s) for s in a.seeds]
    sim = (obj.e @ obj.e[rows].T).mean(axis=1)
    sim[[j for r in rows for j in sky.near(r)]] = -np.inf
    # A run with fewer other systems than asked for would list the seeds themselves.
    top = [i for i in sky.unique(np.argsort(-sim), a.n) if np.isfinite(sim[i])]
    cols = ["id", "field", "ra", "dec", "half"]
    path = cfg.out / "like.csv"
    with written(path) as tmp:
        obj.t.iloc[top][cols].assign(similarity=sim[top]).to_csv(tmp, index=False)
    print(f"{len(top)} systems like {', '.join(a.seeds)} in {path}")
    return 0


def label_main(cfg: Config, argv: list[str]) -> int:
    """Fit the label model on the viewer's verdicts and save it in the run."""
    p = argparse.ArgumentParser(prog="jwst-peculiar label CONFIG")
    p.add_argument("--encoder", choices=ENCODERS, default="nano")
    a = p.parse_args(argv)
    obj = load(cfg, encoder=a.encoder)
    lab = read_labels(cfg)
    lab = lab[lab.label.isin(list(CLASSES))]
    idx = pd.Index(obj.t.id).get_indexer(pd.Index(lab.id))
    lab, idx = lab[idx >= 0], idx[idx >= 0]
    y = np.asarray(lab.label.map(CLASSES), dtype=np.intp)
    counts = np.bincount(y, minlength=3)
    if np.min(counts) < MIN_VERDICTS:
        msg = (
            f"Need at least {MIN_VERDICTS} verdicts of each kind (artefact, not"
            " anomalous, and"
            " interesting or known),"
            f" have {counts.tolist()}."
        )
        raise SystemExit(msg)
    model = fit(obj.e[idx], y)
    with written(cfg.out / MODEL) as tmp:
        np.savez(tmp, **model)
    kinds = dict(zip(("bad", "ordinary", "worth"), counts.tolist(), strict=True))
    print(json.dumps({"labels": len(y), **kinds}))
    return 0


def main(cfg: Config, argv: list[str]) -> int:
    """Run rank, like, or label, named first in `argv`."""
    steps = {"rank": rank_main, "like": like_main, "label": label_main}
    return steps[argv[0]](cfg, argv[1:])
