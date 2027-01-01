"""Fast CPU-only unit tests cover multi-axis triage, diverse DPP, and discover."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
import yaml

from jwst_peculiar import cli, discover
from jwst_peculiar.config import OBJECT_TESTS, OBJECT_VERSION, Config, Settings
from jwst_peculiar.rank import MODEL, Sky, colour_rarity, fit, rank_main
from jwst_peculiar.triage import (
    CARD_HALF_ARCSEC,
    build_phenomenon_subqueues,
    combine_axes,
    covariate_knn_ood,
    cross_modal_tension,
    evt_surprise,
    greedy_dpp,
    pareto_peel,
    split_budget_queue,
)

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt

RA0, DEC0 = 150.0, 2.0


def _sky_df(
    east: list[float], north: list[float], half: list[float] | float = 0.6
) -> pd.DataFrame:
    dec = DEC0 + np.array(north, dtype=float) / 3600.0
    ra = RA0 + np.array(east, dtype=float) / 3600.0 / np.cos(np.radians(DEC0))
    return pd.DataFrame({"ra": ra, "dec": dec, "half": half})


def _make_colour_catalog(
    n: int,
    *,
    rng: np.random.Generator,
    red_shift: float = 1.0,
    ra_offset_deg: float = 0.0,
) -> pd.DataFrame:
    s = Settings()
    f10 = np.full((n, 4), 1000.0) * rng.normal(1.0, 0.04, (n, 4))
    f10[:, 2:] *= red_shift
    ratio = np.full(n, 0.4)
    cols: dict[str, Any] = {
        "label": list(range(1, n + 1)),
        "field": ["f0"] * n,
        "ra": np.full(n, RA0 + ra_offset_deg) + np.arange(n) * 0.001,
        "dec": np.full(n, DEC0),
        "half": np.full(n, 0.6),
        "sn": np.full(n, 100.0),
        "a_arcsec": np.full(n, 0.25),
        "segment_flux": np.full(n, 2000.0),
        "flags_version": np.full(n, OBJECT_VERSION, dtype=float),
    }
    for test_name in OBJECT_TESTS:
        cols[f"flag_{test_name}"] = np.zeros(n, dtype=float)
    for i, band in enumerate(s.compact_bands):
        cols[f"f_{band}_10"] = f10[:, i]
        cols[f"f_{band}_25"] = f10[:, i] / ratio
        cols[f"e_{band}_10"] = np.full(n, 10.0)
        cols[f"e_{band}_25"] = np.full(n, 20.0)
    df = pd.DataFrame(cols)
    for test_name in OBJECT_TESTS:
        df[f"flag_{test_name}"] = False
    df["flags_version"] = OBJECT_VERSION
    return df


def _write_fake_run(
    root: Path,
    cat: pd.DataFrame,
    emb: npt.NDArray[np.float32],
    *,
    name: str = "run",
) -> tuple[Config, Path]:
    field = str(cat["field"].iloc[0])
    folder = root / "fields" / field
    folder.mkdir(parents=True, exist_ok=True)
    cat.to_csv(folder / "objects.csv", index=False)
    np.save(folder / "embeddings.npy", emb.astype(np.float32))
    np.save(folder / "stamps.npy", np.zeros((len(cat), 4, 4, 3), dtype=np.uint8))
    cfg_path = root / f"{name}.yaml"
    pattern = str(root / "{field}_{band}.fits")
    raw = {
        "name": name,
        "out": str(root),
        "pattern": pattern,
        "fields": [field],
    }
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return Config(name, root, pattern, fields=(field,)), cfg_path


def _make_covariate_dataset(
    n_bg: int, dim: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    rng = np.random.default_rng(1)
    cov = rng.uniform(0.0, 10.0, size=(n_bg, 2))
    theta = 0.25 * cov[:, 0]
    phi = 0.25 * cov[:, 1]
    base = rng.normal(0.0, 0.05, size=(n_bg, dim))
    base[:, 0] += np.cos(theta) * np.cos(phi)
    base[:, 1] += np.sin(theta) * np.cos(phi)
    base[:, 2] += np.sin(phi)

    clones = rng.normal(0.0, 1e-3, size=(6, dim))
    clones[:, 5] += 1.0
    outliers = np.zeros((2, dim), dtype=float)
    outliers[0, 6], outliers[1, 7] = 1.0, 1.0

    emb = np.vstack([base, outliers, clones])
    all_cov = np.vstack([cov, [[1.0, 1.0], [9.0, 9.0]], np.full((6, 2), 5.0)])
    return emb, all_cov


def test_covariate_knn_ood_deconfounds_and_prevents_self_vouching() -> None:
    n_bg = 300
    emb, all_cov = _make_covariate_dataset(n_bg, dim=16)
    pool = np.ones(len(emb), dtype=bool)
    pool[0] = False

    scores_k15 = covariate_knn_ood(emb, all_cov, pool=pool, cohort=80, k=15)
    scores_k5 = covariate_knn_ood(emb, all_cov, pool=pool, cohort=80, k=5)

    assert scores_k15[0] == -np.inf
    bg_scores = scores_k15[1:n_bg]
    assert abs(float(np.corrcoef(bg_scores, all_cov[1:n_bg, 0])[0, 1])) < 0.25
    bg_max = float(np.max(bg_scores))
    assert scores_k15[n_bg] > bg_max + 0.3
    assert scores_k15[n_bg + 1] > bg_max + 0.3
    clones = slice(n_bg + 2, n_bg + 8)
    assert float(np.median(scores_k5[clones])) < 0.05
    assert float(np.min(scores_k15[clones])) > bg_max + 0.3


def test_cross_modal_tension_catches_spiral_with_red_sed() -> None:
    rng = np.random.default_rng(3)
    n_each = 150
    # Population A has spiral morphology and a blue SED.
    morph_a = rng.normal(0.0, 0.15, size=(n_each, 20))
    morph_a[:, :3] += [2.0, -1.0, 0.5]
    sed_a = rng.normal(0.0, 0.15, size=(n_each, 4)) + np.array([-1.5, -1.0, -0.5, 0.2])

    # Population B has compact red morphology and a high-z red SED.
    morph_b = rng.normal(0.0, 0.15, size=(n_each, 20))
    morph_b[:, :3] += [-2.0, 1.0, -0.5]
    sed_b = rng.normal(0.0, 0.15, size=(n_each, 4)) + np.array([1.5, 1.0, 0.5, -0.2])

    # The cross-modal outlier combines normal spiral morphology with a normal
    # red SED.
    morph_odd = np.zeros((1, 20), dtype=float)
    morph_odd[0, :3] = [2.0, -1.0, 0.5]
    sed_odd = np.array([[1.5, 1.0, 0.5, -0.2]])

    morph = np.vstack([morph_a, morph_b, morph_odd])
    sed = np.vstack([sed_a, sed_b, sed_odd])
    tension = cross_modal_tension(morph, sed, alpha=10.0)

    odd_idx = 2 * n_each
    assert int(np.argmax(tension)) == odd_idx
    assert tension[odd_idx] > float(np.max(tension[:odd_idx])) + 5.0


def test_evt_combine_axes_and_pareto_peel_surface_single_axis_outlier() -> None:
    rng = np.random.default_rng(4)
    n = 400
    a1 = rng.normal(0.0, 1.0, size=n)
    a2 = rng.normal(0.0, 1.0, size=n)
    a3 = rng.normal(0.0, 1.0, size=n)
    # Row 7 is extreme on axis 2 only and completely ordinary on axes 1 and 3.
    a1[7], a2[7], a3[7] = 0.0, 14.0, 0.0

    cal = {k: evt_surprise(v) for k, v in {"morph": a1, "sed": a2, "graph": a3}.items()}
    max_s, top_axis, fronts = combine_axes(cal)
    assert int(np.argmax(max_s)) == 7
    assert top_axis[7] == "sed"
    assert int(fronts[7]) == 0
    assert float(max_s[7]) > float(np.median(max_s)) + 2.0

    # The empirical fallback handles tiny and degenerate inputs.
    tiny = evt_surprise(np.array([1.0, 1.0, 2.0, -np.inf]))
    assert np.isfinite(tiny[:3]).all()
    assert tiny[2] > tiny[0]
    assert tiny[3] == -np.inf

    # Pareto peel places strictly dominated points in deeper layers.
    layers = pareto_peel(np.array([[10.0, 0.0], [5.0, 5.0], [2.0, 2.0], [1.0, 1.0]]))
    assert layers.tolist() == [0, 0, 1, 2]


def test_greedy_dpp_surfaces_all_rare_modes_over_cloned_mergers() -> None:
    rng = np.random.default_rng(5)
    dim = 16
    n_clones = 50
    n_rare = 5
    # Build 50 cloned mergers with slightly higher raw scores than 5 orthogonal
    # rare modes.
    merger_dir = np.zeros(dim, dtype=float)
    merger_dir[0] = 1.0
    mergers = merger_dir[None, :] + rng.normal(0.0, 0.02, size=(n_clones, dim))
    rares = np.eye(dim, dtype=float)[1 : 1 + n_rare]
    bg = rng.normal(0.0, 1.0, size=(100, dim))

    emb = np.vstack([mergers, rares, bg])
    scores = np.concatenate([
        np.full(n_clones, 10.0) + rng.uniform(0.0, 0.1, size=n_clones),
        np.full(n_rare, 8.0),
        rng.uniform(0.0, 2.0, size=100),
    ])

    top10 = greedy_dpp(scores, emb, k=10)
    assert len(top10) == 10
    assert len(set(top10)) == 10
    rare_indices = set(range(n_clones, n_clones + n_rare))
    assert rare_indices.issubset(set(top10))
    assert all(idx < n_clones + n_rare for idx in top10)


def test_split_budget_queue_quotas_and_explore_invariance() -> None:
    rng = np.random.default_rng(6)
    n = 120
    emb = rng.normal(0.0, 1.0, size=(n, 12))
    explore = rng.uniform(1.0, 5.0, size=n)
    exploit_a = rng.uniform(1.0, 5.0, size=n)
    disagree = rng.uniform(1.0, 5.0, size=n)

    q_a = split_budget_queue(explore, exploit_a, disagree, emb, total=50)
    assert list(q_a.columns) == ["index", "lane", "score", "rank"]
    assert len(q_a) == 50
    assert q_a["index"].nunique() == 50
    counts = q_a["lane"].value_counts().to_dict()
    assert counts == {"exploit": 20, "explore": 20, "disagree": 10}
    assert q_a["rank"].tolist() == list(range(1, 51))

    # Aggressively boosting positive-label exploit scores cannot change explore picks.
    exploit_b = np.where(np.arange(n) < 30, 1000.0, -50.0)
    q_b = split_budget_queue(explore, exploit_b, disagree, emb, total=50)
    explore_a = q_a.loc[q_a["lane"] == "explore", "index"].tolist()
    explore_b = q_b.loc[q_b["lane"] == "explore", "index"].tolist()
    assert explore_a == explore_b


def test_sky_unique_tight_arcsec_preserves_lensed_arc_near_bcg() -> None:
    # Place a bright BCG (half=5"), a lensed arc 1.5" away, and a 0.2"
    # duplicate.
    t = _sky_df([0.0, 1.5, 0.2], [0.0, 0.0, 0.0], half=[5.0, 0.6, 0.6])
    sky = Sky(t)
    order = np.array([0, 1, 2], dtype=np.intp)

    # Default behaviour keeps only the BCG (both 1.5" and 0.2" fall inside half=5").
    assert sky.unique(order, 3) == [0]
    # Tight 0.5" dedupe drops the 0.2" duplicate but preserves the lensed arc at 1.5".
    assert sky.unique(order, 3, tight_arcsec=0.5) == [0, 1]


def test_colour_rarity_and_cli_with_reference_pool(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    s = Settings()
    # The reference field has blue or flat galaxies, whereas the target cluster
    # field is red-dominated with one very blue outlier.
    ref_cat = _make_colour_catalog(250, rng=rng, red_shift=1.0, ra_offset_deg=2.0)
    tgt_cat = _make_colour_catalog(120, rng=rng, red_shift=5.0, ra_offset_deg=0.0)
    # Row 3 is an extreme dropout in short bands inside the cluster field.
    tgt_cat.loc[3, ["f_f115w_10", "f_f150w_10"]] = 0.0

    # Direct colour_rarity with a reference pool scores the cluster.
    score_ref = colour_rarity(tgt_cat, np.ones(len(tgt_cat), bool), s, ref_t=ref_cat)
    score_self = colour_rarity(tgt_cat, np.ones(len(tgt_cat), bool), s)
    assert np.isfinite(score_ref).all()
    # Against the blue reference field, typical red cluster galaxies score higher
    # rarity than against their own red-dominated cluster distribution.
    assert float(np.median(score_ref)) > float(np.median(score_self)) + 1.0

    # End-to-end `rank --colour --reference` writes colour.csv.
    _, ref_yaml = _write_fake_run(
        tmp_path / "ref",
        ref_cat,
        rng.normal(0.0, 1.0, size=(len(ref_cat), 8)).astype(np.float32),
        name="ref",
    )
    tgt_cfg, _ = _write_fake_run(
        tmp_path / "tgt",
        tgt_cat,
        rng.normal(0.0, 1.0, size=(len(tgt_cat), 8)).astype(np.float32),
        name="tgt",
    )

    args = [
        "--colour",
        "--reference",
        str(ref_yaml),
        "-n",
        "15",
        "--dedupe-arcsec",
        "0.5",
    ]
    assert rank_main(tgt_cfg, args) == 0
    out = pd.read_csv(tgt_cfg.out / "colour.csv")
    assert len(out) == 15
    assert np.isfinite(out["score"]).all()


def test_rank_diverse_and_discover_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = np.random.default_rng(8)
    n = 80
    cat = _make_colour_catalog(n, rng=rng)
    cat["ra"] = RA0 + np.arange(n) * 0.01
    emb = rng.normal(0.0, 0.1, size=(n, 10)).astype(np.float32)
    emb[:, 0] += 1.0
    emb[5] = 0.0
    emb[5, 4] = 1.0
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    cfg, _ = _write_fake_run(tmp_path / "run", cat, emb)

    assert rank_main(cfg, ["-n", "12", "--diverse", "--k", "10"]) == 0
    assert len(pd.read_csv(cfg.out / "rank.csv")) == 12

    assert discover.main(cfg, ["-n", "20", "--k", "10", "--cohort", "40"]) == 0
    disc_df = pd.read_csv(cfg.out / "discover.csv")
    assert len(disc_df) == 20
    assert set(disc_df["lane"]) == {"explore"}
    assert {"rank", "lane", "top_axis", "surprise", "pareto_front"}.issubset(
        disc_df.columns
    )

    y = np.tile([0, 1, 2], n // 3 + 1)[:n].astype(np.intp)
    np.savez(cfg.out / MODEL, **fit(emb, y))
    fld = cfg.cut_fields()[0]
    np.save(cfg.out / "fields" / fld / "patch_ood.npy", rng.uniform(0.0, 1.0, size=n))
    assert discover.main(cfg, ["-n", "20", "--k", "10", "--cohort", "40"]) == 0
    tri_df = pd.read_csv(cfg.out / "discover.csv")
    assert tri_df["lane"].value_counts().to_dict() == {
        "exploit": 8,
        "explore": 8,
        "disagree": 4,
    }
    assert "axis_patch_ood" in tri_df.columns

    with pytest.raises(SystemExit) as done:
        cli.main(["discover", "--help"])
    assert done.value.code == 0
    assert "--cohort" in capsys.readouterr().out


def test_lane_quotas_total_one_and_explore_backfill() -> None:
    from jwst_peculiar import triage

    assert vars(triage)["_lane_quotas"](1, (0.4, 0.4, 0.2)) == (0, 1, 0)
    emb = np.eye(6, dtype=float)
    explore = np.array([5.0, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf])
    exploit = np.array([1.0, 9.0, 8.0, 7.0, 6.0, 5.0])
    disagree = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    q = split_budget_queue(explore, exploit, disagree, emb, total=5)
    assert len(q) == 5
    counts = q["lane"].value_counts().to_dict()
    assert counts["explore"] == 1
    assert counts["exploit"] == 3
    assert counts["disagree"] == 1


def test_one_slot_per_sky_source() -> None:
    """Only rows on a kept row's card lose their slot, in clean and audit lanes."""
    from jwst_peculiar.tierb.view_run import HALF

    assert CARD_HALF_ARCSEC == HALF
    # Row 1 is on row 0's card, row 2 is on no kept card, and row 4 has no position.
    north = np.array([0.0, 0.7, 1.4, 60.0, np.nan])
    sky = (np.full(5, RA0), DEC0 + north / 3600.0)
    scores, blank = np.array([9.0, 8.0, 7.0, 1.0, 6.0]), np.full(5, -np.inf)
    lanes = {"Q1_lens_arc": blank, "Q4_miri_obscured": scores}
    both = build_phenomenon_subqueues(lanes, np.eye(5), total=5)
    assert sorted(both["index"].tolist()) == [0, 1, 2, 3, 4]
    one = build_phenomenon_subqueues(lanes, np.eye(5), total=5, sky=sky)
    assert sorted(one["index"].tolist()) == [0, 2, 3, 4]
    audit = build_phenomenon_subqueues(
        {"Q1_lens_arc": blank},
        np.eye(5),
        total=5,
        audit_scores=scores,
        quarantine=np.ones(5, dtype=np.bool_),
        audit_frac=1.0,
        sky=sky,
    )
    assert audit["index"].tolist() == [0, 2, 4, 3]


def test_discover_excludes_judged_objects(tmp_path: Path) -> None:
    """Already-judged objects must stay off the next discover queue."""
    from jwst_peculiar.verdicts import save_verdict

    rng = np.random.default_rng(14)
    n = 40
    cat = _make_colour_catalog(n, rng=rng)
    cat["ra"] = RA0 + np.arange(n) * 0.01
    emb = rng.normal(0.0, 0.1, size=(n, 10)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    cfg, _ = _write_fake_run(tmp_path / "run", cat, emb)
    assert discover.main(cfg, ["-n", "10", "--k", "8", "--cohort", "20"]) == 0
    first_id = str(pd.read_csv(cfg.out / "discover.csv")["id"].iloc[0])
    save_verdict(cfg.out, first_id, "not_anomalous")
    assert discover.main(cfg, ["-n", "10", "--k", "8", "--cohort", "20"]) == 0
    assert first_id not in pd.read_csv(cfg.out / "discover.csv")["id"].tolist()
