from __future__ import annotations

import codecs
import csv
import dataclasses
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import importlib
import io
import json
import os
import pathlib
import re
import socket
import threading
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote
import warnings

from astropy.io import fits
from astropy.utils.exceptions import AstropyUserWarning
from astropy.wcs import WCS
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from scipy.ndimage import maximum_filter
from sklearn.linear_model import LogisticRegression
import torch
import yaml

from jwst_peculiar import compact, cut, server
from jwst_peculiar.check import report
from jwst_peculiar.cli import main, run
from jwst_peculiar.compact import (
    bad_pixel,
    blue,
    cold_point,
    dark_middle,
    in_a_row,
    listed_star,
    near_edge,
    on_line,
    one_a_tile,
    one_band,
    one_pair,
    piece,
    sharp,
)
from jwst_peculiar.compact import main as compact_main
from jwst_peculiar.config import (
    BYTES_PER_PIXEL,
    COMPACT_TESTS,
    COMPACT_VERSION,
    EMPTY,
    FLAGS,
    HUB,
    HUB_REPO,
    OBJECT_TESTS,
    OBJECT_VERSION,
    REDO_MARKER,
    Config,
    Settings,
    current,
    model_file,
    read_config,
    written,
)
from jwst_peculiar.cut import (
    Band,
    N,
    NoData,
    blank_sky,
    detect,
    fitting_workers,
    gaia_stars,
    photometry,
    read_band,
    render,
    wcs_record,
)
from jwst_peculiar.cut import main as cut_main
from jwst_peculiar.embed import classifier, embed, load_encoder, resolve_device
from jwst_peculiar.embed import main as embed_main
from jwst_peculiar.flags import blobs, box_max, faint_piece, merged, mid_sky, on_spikes
from jwst_peculiar.init import guess, split_name
from jwst_peculiar.init import main as init_main
from jwst_peculiar.rank import (
    CLASSES,
    MODEL,
    Objects,
    Sky,
    colour_rarity,
    find,
    label_main,
    like_main,
    p_worth,
    rank_main,
    rarity,
    reference,
    scores,
)
from jwst_peculiar.rank import load as load_objects
from jwst_peculiar.server import make_handler, open_server
from jwst_peculiar.verdicts import read_verdicts, save_verdict
from jwst_peculiar.view import ObjectBundle, add_site_meta, export, lit_span
from jwst_peculiar.view import main as view_main

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    import numpy.typing as npt

BANDS = Settings().compact_bands
SCALE = 0.03
RA0, DEC0 = 150.0, 2.0


def band(data: npt.NDArray[np.float32]) -> Band:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [RA0, DEC0]
    w.wcs.crpix = [data.shape[1] / 2 + 1, data.shape[0] / 2 + 1]
    w.wcs.cdelt = [-SCALE / 3600, SCALE / 3600]
    rms = np.ones_like(data)
    return Band(raw=data, data=data, rms=rms, wcs=w, scale=SCALE, roll=None)


def gaussian(
    x0: float, y0: float, *, sigma: float, amp: float
) -> npt.NDArray[np.float32]:
    y, x = np.mgrid[:200, :200]
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return np.asarray(amp * np.exp(-r2 / (2 * sigma**2)), np.float32)


def gaia_star(ra: float, dec: float, g: float, *, p: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame({
        "ra": [ra],
        "dec": [dec],
        "phot_g_mean_mag": [g],
        "classprob_dsc_combmod_star": [p],
    })


def offsets(east: list[float], north: list[float]) -> pd.DataFrame:
    # Place objects at offsets in arcsec from RA0 and DEC0, each with a
    # 0.6-arcsec stamp.
    dec = DEC0 + np.array(north) / 3600
    ra = RA0 + np.array(east) / 3600 / np.cos(np.radians(np.median(dec)))
    return pd.DataFrame({"ra": ra, "dec": dec, "half": 0.6})


def test_one_band_peaks_are_blobs_and_real_sources_are_not() -> None:
    sky = gaussian(100, 100, sigma=5, amp=50) + gaussian(40, 40, sigma=1.2, amp=200)
    images = {b: sky.copy() for b in ("f115w", "f150w", "f277w")}
    images["f115w"][100, 112] += 1000
    found = blobs({b: band(v) for b, v in images.items()}, ("f115w", "f150w", "f277w"))
    assert found.band.tolist() == ["f115w"]
    x, y = band(sky).pixels(found.ra.to_numpy(), found.dec.to_numpy())
    assert (round(float(x[0])), round(float(y[0]))) == (112, 100)


def test_snr_tiles_show_how_significant_a_source_is_not_how_bright() -> None:
    noise = np.random.default_rng(0).normal(0, 1, (200, 200)).astype(np.float32)
    sky = noise + gaussian(100, 100, sigma=2.0, amp=30.0)
    w = band(sky).wcs
    both_tiles = vars(compact)["_both_tiles"]
    faint = both_tiles([(sky, w, 1.0)] * 4, RA0, DEC0)[1]
    bright = both_tiles([(10 * sky, w, 1.0)] * 4, RA0, DEC0)[1]
    assert int(np.abs(faint.astype(int) - bright).max()) <= 1
    mid = compact.TILE // 2
    # A 30-sigma peak is bright, and plain sky stays dark.
    assert faint[mid, mid, 0] > 150
    assert np.median(faint[:20, :20, 0]) < 40


def test_a_source_on_a_mosaic_edge_draws_as_bright_as_inside_it() -> None:
    noise = np.random.default_rng(0).normal(0, 1, (200, 200)).astype(np.float32)
    sky = noise + 3 + gaussian(100, 100, sigma=2.0, amp=5.0)
    w = band(sky).wcs
    both_tiles = vars(compact)["_both_tiles"]
    full = both_tiles([(sky, w, 1.0)] * 4, RA0, DEC0)[1]
    edge = sky.copy()
    edge[:, :92] = 0
    cut = both_tiles([(edge, w, 1.0)] * 4, RA0, DEC0)[1]
    mid = compact.TILE // 2
    # If counted as sky, the zeros would pull the median down and the spread up.
    assert abs(int(cut[mid, mid, 0]) - int(full[mid, mid, 0])) <= 4


def test_each_band_draws_in_its_own_panel() -> None:
    noise = np.random.default_rng(0).normal(0, 1, (200, 200)).astype(np.float32)
    w = band(noise).wcs
    lit = noise + gaussian(100, 100, sigma=2.0, amp=30.0)
    t, mid = compact.TILE, compact.TILE // 2

    both_tiles = vars(compact)["_both_tiles"]

    def centres(i: int) -> list[int]:
        bands = [(lit if j == i else noise, w, 1.0) for j in range(4)]
        out = both_tiles(bands, RA0, DEC0)[1].astype(int)
        # The first row is the lowest, with band 2 and band 3 below and colour
        # and band 0 above.
        return [
            out[mid, mid].max(),
            out[mid, t + mid].max(),
            out[t + mid, mid].max(),
            out[t + mid, t + mid, 0],
        ]

    low_left, low_right, colour, top_right = centres(0)
    assert top_right > 150
    assert max(low_left, low_right, colour) < 80
    low_left, low_right, colour, top_right = centres(3)
    assert low_right > 150
    assert colour > 150
    assert max(low_left, top_right) < 80


def test_spike_flags_follow_the_roll_angle() -> None:
    star = gaia_star(RA0, DEC0, 18.0, p=0.9)
    # 4" out is past the halo (2.3") and inside the spikes' reach (4.7") at G 18.
    t = offsets([0.0, 4 * np.sin(np.radians(30))], [4.0, 4 * np.cos(np.radians(30))])
    assert on_spikes(t, star, roll=0.0).tolist() == [True, False]
    assert on_spikes(t, star, roll=30.0).tolist() == [False, True]
    assert on_spikes(t, star, roll=None).tolist() == [False, False]


OTHER_BANDS = Settings(
    compact_bands=("f150w", "f200w", "f356w", "f444w"),
    psf_sharpest=(0.9, 0.9, 0.7, 0.6),
)


@pytest.mark.parametrize("s", [Settings(), OTHER_BANDS])
def test_compact_rules_drop_artefacts_and_keep_a_red_point_source(s: Settings) -> None:
    # Each row holds 0.05", 0.1", and 0.25" fluxes in the four bands, shortest
    # first, all with error 1.
    rows = {
        "little red dot": ([1, 2, 12, 20], [2, 6, 30, 60], [3, 8, 45, 100]),
        "hot pixel in F444W": ([0, 0, 2, 50], [0, 0, 4, 60], [0, 0, 6, 62]),
        "only F150W and F444W": ([0, 8, 0, 12], [0, 20, 0, 30], [0, 30, 0, 50]),
        "dark F150W": ([8, 0, 8, 8], [20, 0, 20, 20], [40, 0, 40, 40]),
        "one band": ([0, 0, 0, 10], [0, 0, 0, 25], [0, 0, 0, 40]),
        "hot pixel in both long bands": ([0, 0, 9, 9], [0, 0, 10, 10], [0, 0, 10, 10]),
        "between two moving dots": ([0, 0, 1, 1], [0, 0, 10, 10], [0, 0, 20, 20]),
    }
    t = pd.DataFrame({
        f"{k}_{b}_{ap}": [v[j][i] if k == "f" else 1.0 for v in rows.values()]
        for k in ("f", "e")
        for i, b in enumerate(s.compact_bands)
        for j, ap in enumerate(("05", "10", "25"))
    })
    caught = one_band(t, s=s) | sharp(t, s=s) | one_pair(t, s=s) | dark_middle(t, s=s)
    assert caught.tolist() == [False, True, True, True, True, True, True]
    assert sharp(t, s=s).tolist() == [False, True, False, False, False, True, True]


def test_colour_rarity_puts_a_dropout_first_and_leaves_out_points() -> None:
    s = Settings()
    rng = np.random.default_rng(0)
    n = 400
    # Build flat galaxies where 0.1" holds 0.4 of the 0.25" flux, followed by a
    # resolved F150W dropout and a point source with nothing in the long bands.
    f10 = np.full((n, 4), 1000.0) * rng.normal(1, 0.05, (n, 4))
    f10[1, :2] = 0.0
    f10[2, 2:] = 0.0
    ratio = np.full(n, 0.4)
    ratio[2] = 0.7
    cols: dict[str, npt.NDArray[np.float64]] = {}
    for i, b in enumerate(s.compact_bands):
        cols[f"f_{b}_10"] = f10[:, i]
        cols[f"f_{b}_25"] = f10[:, i] / ratio
        cols[f"e_{b}_10"] = np.full(n, 10.0)
        cols[f"e_{b}_25"] = np.full(n, 20.0)
    # Row 3 is a galaxy measured at only 1 sigma in F444W.
    cols[f"e_{s.compact_bands[3]}_10"][3] = f10[3, 3]
    # Row 4 lies off the F115W footprint.
    cols[f"f_{s.compact_bands[0]}_10"][4] = np.nan
    t = pd.DataFrame(cols)
    score = colour_rarity(t, np.ones(n, bool), s)
    # With spare components, a lone outlier takes one of its own, so it lands
    # near the top here rather than first, unlike in a real run's pool of
    # thousands.
    assert (score > score[1]).sum() < n // 50
    assert score[2] == score[3] == score[4] == -np.inf
    assert np.isneginf(colour_rarity(t, np.zeros(n, bool), s)).all()


def test_cold_point_keeps_a_lone_f444w_point_and_not_one_in_a_wing() -> None:
    s = Settings()
    # Build three F444W-only points at S/N 10 shaped like the PSF. The second is
    # 0.5" from a galaxy 10 times brighter, and the third is seen at S/N 5 in
    # F115W.
    cols: dict[str, list[float]] = {}
    for b in s.compact_bands:
        red = b == s.compact_bands[-1]
        short = [0.0, 0.0, 5.0] if b == s.compact_bands[0] else [0.0] * 3
        cols[f"f_{b}_05"] = [3.6] * 3 if red else short
        cols[f"f_{b}_10"] = [10.0] * 3 if red else short
        cols[f"f_{b}_25"] = [15.0] * 3 if red else short
        for ap in ("05", "10", "25"):
            cols[f"e_{b}_{ap}"] = [1.0] * 3
    t = pd.concat([offsets([0, 10, 20], [0, 0, 0]), pd.DataFrame(cols)], axis=1)
    segments = pd.concat(
        [t, offsets([10.5], [0]).assign(f_f444w_25=100.0)], ignore_index=True
    )
    assert cold_point(t, segments, s=s).tolist() == [True, False, False]


def test_sharp_keeps_a_bright_star_and_catches_a_hot_pixel() -> None:
    s = Settings()
    # Build three sources at S/N about 500. The first has a 0.1" to 0.25" flux
    # ratio 0.02 over the limit in the long bands, like a faint star on
    # PRIMER-COSMOS. Next is a hot pixel at the same S/N, and the third is a star
    # 0.025 over in all four bands, which only the shared scatter keeps from
    # adding up.
    cols: dict[str, list[float]] = {}
    for i, (b, top) in enumerate(zip(s.compact_bands, s.psf_sharpest, strict=True)):
        f10 = 10000 * (top + 0.02 * (i >= 2))
        every = 10000 * (top + 0.025)
        long = i >= 2
        cols[f"f_{b}_05"] = [0.4 * f10, 9500 if long else 0, 0.4 * every]
        cols[f"f_{b}_10"] = [f10, 9800 if long else 0, every]
        cols[f"f_{b}_25"] = [10000, 10000 if long else 0, 10000]
        for ap in ("05", "10", "25"):
            cols[f"e_{b}_{ap}"] = [1.0, 1.0, 1.0]
    assert sharp(pd.DataFrame(cols), s=s).tolist() == [False, True, False]


def test_settings_change_the_bands_and_skip_tests(tmp_path: Path) -> None:
    (tmp_path / "survey.yaml").write_text(
        f"{BASE}bands: [F150W, F200W, F356W, F444W]\ndetect: f356w\n"
        "colour: [f356w, f200w, f150w]\nsettings:\n"
        "  compact_bands: [F150W, F200W, F356W, F444W]\n"
        "  psf_sharpest: [0.9, 0.9, 0.7, 0.6]\n  compact_sn: 8\n  skip: row\n",
        encoding="utf-8",
    )
    cfg = read_config(tmp_path / "survey.yaml")
    assert cfg.settings == dataclasses.replace(
        OTHER_BANDS, compact_sn=8.0, skip=("row",)
    )
    t = pd.DataFrame({"flag_row": [True, False], "flag_sharp": [False, True]})
    assert cfg.settings.flagged(t).tolist() == [False, True]
    objects = Objects(
        pd.concat([offsets([0, 100], [0, 0]), t], axis=1),
        np.eye(2, dtype=np.float32),
        ("row",),
    )
    assert objects.flagged.tolist() == [False, True]


def test_pieces_of_one_galaxy_merge_into_the_brightest() -> None:
    t = offsets([0.0, 1.0, 5.0, 1.0], [0.0, 0.0, 0.0, 0.5])
    t["half"] = 2.0
    t["parent"] = [1, 1, 1, 2]
    t["segment_flux"] = [100.0, 10.0, 10.0, 1.0]
    none = np.zeros(4, bool)
    assert merged(t, none).tolist() == [False, True, False, False]
    # A flagged piece cannot be the one the others merge into.
    assert merged(t, np.array([True, False, False, False])).tolist() == [False] * 4
    # A piece far fainter than it is still its piece, whereas a partner is not.
    assert faint_piece(t).tolist() == [False, True, False, False]
    t["segment_flux"] = [100.0, 30.0, 10.0, 1.0]
    assert faint_piece(t).tolist() == [False] * 4


def test_render_keeps_colour_and_removes_the_background() -> None:
    rgb = np.full((3, N, N), 5.0)
    y, x = np.mgrid[:N, :N]
    rgb[0] += 100 * np.exp(-((x - N // 2) ** 2 + (y - N // 2) ** 2) / 50)
    out = render(rgb)
    assert out.shape == (N, N, 3)
    assert np.max(out[..., 1:]) == 0
    assert out[N // 2, N // 2, 0] == 255
    assert out[0, 0, 0] == 0


def test_rarity_ignores_neighbours_that_share_its_sky() -> None:
    u, w = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(0.75)])
    e = np.array([u, u, u, u, u, u, w], np.float32)
    # Object 5 sits on object 0, so 0 can only count four objects like it.
    t = offsets([0, 100, 200, 300, 400, 0, 500], [0, 0, 0, 0, 0, 0.1, 0])
    rar = rarity(e, Sky(t))
    assert rar[0] == pytest.approx(0.5, abs=1e-6)
    assert rar[1] == pytest.approx(0.0, abs=1e-6)
    # Flagging every object leaves nothing to compare.
    assert len(rarity(e[:0], Sky(t.iloc[:0]))) == 0


def test_neighbours_share_sky_anywhere_in_a_run_of_many_fields() -> None:
    # Place pairs 0.36" apart across RA 0, at RA 250 opposite most of the run,
    # and at Dec -73 in a run mostly near the equator.
    pairs = [(359.99995, 0.00005, 0.0), (249.99995, 250.00005, 0.0)]
    pairs += [(110.0, 110.0 + 0.36 / 3600 / np.cos(np.radians(73)), -73.0)]
    ra = [r for a, b, _ in pairs for r in (a, b)] + [10.0] * 50 + [130.0] * 50
    dec = [d for *_, d in pairs for _ in range(2)] + [2.0] * 100
    t = pd.DataFrame({"ra": ra, "dec": dec, "half": 0.6})
    t.loc[6:, "ra"] += np.arange(100) * 0.01
    sky = Sky(t)
    assert [set(sky.near(i)) for i in (0, 2, 4)] == [{0, 1}, {2, 3}, {4, 5}]
    # A position that failed to read leaves the middle of the rest.
    one_bad = pd.DataFrame({"ra": [np.nan, 10.0, 10.0002], "dec": 0.0})
    assert mid_sky(one_bad)[0] == pytest.approx(10.0001)
    t = t.head(3)
    sky = Sky(t)
    objects = Objects(t.assign(id="a"), np.eye(3, dtype=np.float32))
    assert find(objects, sky, "0.00005,0") == 1


def test_objects_apart_north_to_south_dont_share_sky() -> None:
    # Place two objects 10" apart beside a 15"-wide stamp that sets how far the
    # search reaches.
    for east, north in (([0.0, 0.0], [0.0, 10.0]), ([0.0, 10.0], [0.0, 0.0])):
        t = offsets([*east, 600.0], [*north, 600.0]).assign(half=[0.6, 0.6, 15.0])
        sky = Sky(t)
        assert sky.near(0) == [0]
        assert sky.unique(np.arange(3), 3) == [0, 1, 2]


def test_a_field_cut_by_a_version_with_other_tests_stops_the_run(
    tmp_path: Path,
) -> None:
    now: dict[str, object] = dict.fromkeys((f"flag_{n}" for n in COMPACT_TESTS), False)
    now["flags_version"] = COMPACT_VERSION
    before = {k: v for k, v in now.items() if k != "flag_blue"} | {
        "flag_blue_star": False
    }
    new = pd.DataFrame({"field": ["c"], **now})
    old = pd.DataFrame({"field": ["a", "b"], **before})
    current(new, COMPACT_TESTS, tmp_path, version=COMPACT_VERSION)
    # A run that is old all through has no gaps to give it away, only the test
    # name.
    for t in (old, pd.concat([old, new], ignore_index=True)):
        with pytest.raises(
            SystemExit, match=r"^a, b in .* \(flag_blue_star, flag_blue\)"
        ):
            current(t, COMPACT_TESTS, tmp_path, version=COMPACT_VERSION)
    # A run cut before a test was added lacks its column.
    with pytest.raises(SystemExit, match=r"^c in .* \(flag_row\)"):
        current(
            new.drop(columns="flag_row"),
            COMPACT_TESTS,
            tmp_path,
            version=COMPACT_VERSION,
        )
    # A run cut when a test still flagged differently has an older version.
    with pytest.raises(SystemExit, match="flag differently now"):
        current(
            new.assign(flags_version=COMPACT_VERSION - 1),
            COMPACT_TESTS,
            tmp_path,
            version=COMPACT_VERSION,
        )
    cfg = fake_run(tmp_path / "run", 3)
    objects = cfg.out / "fields" / "a" / "objects.csv"
    t = pd.read_csv(objects).rename(columns={"flag_blob": "flag_lone"})
    t.to_csv(objects, index=False)
    with pytest.raises(SystemExit, match=r"^a in .* \(flag_lone, flag_blob\)"):
        rank_main(cfg, [])


def test_a_reference_run_supplies_neighbours_from_elsewhere() -> None:
    u, w = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    # Place five objects like w in another field and one sitting on object 0 here.
    here = Objects(
        offsets([0, 100], [0, 0]).assign(flag_x=False), np.array([u, w], np.float32)
    )
    there = offsets([0.1, 5000, 5100, 5200, 5300, 5400], [0] * 6).assign(flag_x=False)
    other = Objects(there, np.array([u] + [w] * 5, np.float32))
    ref = reference(here, other)
    assert ref.tolist() == [w.tolist()] * 5
    # An object 3" away lies on this run's sky for a reference object with a
    # 5" stamp.
    there.loc[0, ["ra", "half"]] = [offsets([3], [0]).ra[0], 5.0]
    assert len(reference(here, other)) == 5
    alone = rarity(here.e, Sky(here.t))
    with_ref = rarity(here.e, Sky(here.t), ref=ref)
    assert alone[1] == pytest.approx(1.0, abs=1e-6)
    assert with_ref.tolist() == pytest.approx([1.0, 0.0], abs=1e-6)


def test_label_model_probabilities_match_scikit_learn() -> None:
    rng = np.random.default_rng(0)
    e = rng.normal(size=(90, 8)).astype(np.float32)
    y = np.repeat([0, 1, 2], 30)
    e[y == CLASSES["interesting"]] += 1
    clf = (
        LogisticRegression(class_weight="balanced", max_iter=5000)
        .set_params(C=0.1)
        .fit(e, y)
    )
    model = {"coef": clf.coef_, "intercept": clf.intercept_, "classes": clf.classes_}
    assert np.allclose(p_worth(model, e), clf.predict_proba(e)[:, 2], atol=1e-6)


def test_the_example_config_reads() -> None:
    examples = pathlib.Path(__file__).parents[1] / "examples"
    cfg = read_config(examples / "smacs0723.yaml")
    assert cfg.band_path("jw02736-o001_t001", "f090w") == (
        examples / "mosaics" / "jw02736-o001_t001_nircam_clear-f090w_i2d.fits"
    )


def test_config_resolves_paths_and_finds_fields(
    tmp_path: Path,
) -> None:
    # Brackets in a folder name mean something to glob.
    data = tmp_path / "data [1]"
    data.mkdir()
    for name in ("a_f277w", "b_f277w", "c_f150w"):
        (data / f"{name}.fits").touch()
    (tmp_path / "survey.yaml").write_text(
        "name: test\nout: run\npattern: data [1]/{field}_{band}.fits\n",
        encoding="utf-8",
    )
    cfg = read_config(tmp_path / "survey.yaml")
    assert cfg.out == tmp_path / "run"
    assert cfg.field_names() == ["a", "b"]
    assert cfg.band_path("a", "f150w") == data / "a_f150w.fits"


def test_band_names_in_capitals_mean_the_same_bands(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "a_F277W.fits").touch()
    (tmp_path / "survey.yaml").write_text(
        "name: t\nout: run\npattern: d/{field}_{BAND}.fits\n"
        "bands: [F115W, F150W, F277W, F444W]\ndetect: F277W\n",
        encoding="utf-8",
    )
    cfg = read_config(tmp_path / "survey.yaml")
    assert cfg.field_names() == ["a"]
    assert cfg.bands == ("f115w", "f150w", "f277w", "f444w")
    assert cfg.detect == "f277w"
    assert cfg.band_path("a", "f115w") == tmp_path / "d" / "a_F115W.fits"


BASE = "name: t\nout: run\npattern: d/{field}_{band}.fits\n"


@pytest.mark.parametrize(
    ("text", "said"),
    [
        (f"{BASE}devise: cpu\n", "Did you mean 'device'?"),
        ("name: t\nout: run\npattern: d/{field}.fits\n", "needs {band}"),
        (
            "name: t\nout: run\npattern: d/{field}/{field}_{band}.fits\n",
            "{field} twice",
        ),
        (f"{BASE}detect: f200w\n", "uses ['f200w']"),
        (f"{BASE}colour: [f277w]\n", "needs three bands"),
        ("name: t\nout: [run\n", "isn't valid YAML"),
        ("- name\n", "should hold keys such as"),
        (f"{BASE}settings:\n  compact_snr: 5\n", "Did you mean 'compact_sn'?"),
        (f"{BASE}settings:\n  compact_sn: lots\n", "can't be 'lots'"),
        (f"{BASE}settings:\n  skip: [rows]\n", "Did you mean 'row'?"),
        (f"{BASE}settings:\n  skip: [blue_star]\n", "is blue in this version"),
        (f"{BASE}settings:\n  compact_bands: [f150w]\n", "needs psf_sharpest"),
        (f"{BASE}settings:\n  psf_sharpest: [1]\n", "need four each"),
        (f"{BASE}settings:\n  compact_a: 0.2\n", "on both lists"),
    ],
)
def test_a_bad_config_says_what_is_wrong(tmp_path: Path, text: str, said: str) -> None:
    (tmp_path / "survey.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit, match=re.escape(said)):
        read_config(tmp_path / "survey.yaml")


def save_then_stop(target: Path) -> None:
    with written(target) as tmp:
        np.save(tmp, np.zeros(3))
        raise KeyboardInterrupt


def test_an_interrupted_write_leaves_no_file(tmp_path: Path) -> None:
    target = tmp_path / "stamps.npy"
    with pytest.raises(KeyboardInterrupt):
        save_then_stop(target)
    assert list(tmp_path.iterdir()) == []
    with written(target) as tmp:
        np.save(tmp, np.ones(3))
    assert np.load(target).tolist() == [1, 1, 1]
    assert [p.name for p in tmp_path.iterdir()] == ["stamps.npy"]


def test_check_lists_missing_mosaics(tmp_path: Path) -> None:
    (tmp_path / "a_f277w.fits").touch()
    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
        device="cpu",
    )
    want = [f"missing {tmp_path / f'a_{b}.fits'}" for b in ("f115w", "f150w", "f444w")]
    assert [p for p in report(cfg) if p.startswith("missing")] == want
    # Missing mosaics are listed with tiles too, though naming them reads the
    # detection band's header.
    tiled = dataclasses.replace(cfg, fields=("a",), tile=1000)
    assert [p for p in report(tiled) if p.startswith("missing")] == want


def fake_run(out: Path, n: int) -> Config:
    # Create one field of n objects 100" apart with each stamp marked on its
    # first row.
    folder = out / "fields" / "a"
    folder.mkdir(parents=True)
    t = offsets(list(np.arange(n) * 100.0), [0.0] * n)
    t = t.assign(label=range(1, n + 1), field="a", sn=50.0, a_arcsec=0.2)
    t = t.assign(**dict.fromkeys((f"flag_{n}" for n in OBJECT_TESTS), False))
    t = t.assign(flags_version=OBJECT_VERSION)
    t.to_csv(folder / "objects.csv", index=False)
    rng = np.random.default_rng(1)
    e = rng.normal(size=(n, 4))
    np.save(folder / "embeddings.npy", (e / np.linalg.norm(e, axis=1)[:, None]))
    stamps = np.zeros((n, N, N, 3), np.uint8)
    stamps[:, 0] = 255
    np.save(folder / "stamps.npy", stamps)
    cards, scale = wcs_record(band(np.zeros((200, 200), np.float32)).wcs)
    meta = {"shape": [200, 200], "filters": ["A", "B", "C"]}
    meta |= {"wcs": cards, "pixel_scale_arcsec": scale}
    (folder / "field.json").write_text(json.dumps(meta), encoding="utf-8")
    return Config(name="test", out=out, pattern="{field}_{band}.fits")


def test_verdicts_train_the_model_and_lists_open_in_the_viewer(
    tmp_path: Path,
) -> None:
    cfg = fake_run(tmp_path, 30)
    kinds = ["artifact", "not_anomalous", "interesting", "known"]
    for i in range(24):
        save_verdict(tmp_path, f"a:{i + 1}", kinds[i % 4])
    assert label_main(cfg, []) == 0
    assert (tmp_path / MODEL).is_file()
    assert rank_main(cfg, ["-n", "10"]) == 0
    listed = pd.read_csv(tmp_path / "rank.csv")
    # Known objects stay off the list.
    assert not set(listed.id) & {f"a:{i + 1}" for i in range(3, 24, 4)}
    bundle = ObjectBundle(cfg, tmp_path / "rank.csv", writable=True)
    assert len(json.loads(bundle.read("index.json")[0])["tiles"]) == len(listed)
    png = np.asarray(Image.open(io.BytesIO(bundle.read("tiles/000000.png")[0])))
    # The stamp's first row is its lowest, so the viewer gets it last.
    assert png.shape == (N, N, 3)
    assert (png[-1] == 255).all()
    assert (png[0] == 0).all()
    with pytest.raises(FileNotFoundError):
        bundle.read("maps/000000.f32")


def test_a_configured_label_model_ranks_until_the_run_fits_its_own(
    tmp_path: Path,
) -> None:
    cfg = fake_run(tmp_path / "run", 6)
    obj = load_objects(cfg)
    assert scores(cfg, obj)[1] is None
    # The worth-a-look score rises with the first embedding value.
    coef = np.array([[0.0] * 4, [0.0] * 4, [5.0, 0, 0, 0]])
    model: dict[str, Any] = {
        "coef": coef,
        "intercept": np.zeros(3),
        "classes": np.arange(3),
    }
    np.savez(tmp_path / "pooled.npz", **model)
    pooled = dataclasses.replace(cfg, label_model=tmp_path / "pooled.npz")
    rar, weighted = scores(pooled, obj)
    assert np.allclose(weighted, rar * p_worth(model, obj.e))
    # A model that the run fitted itself takes over from the configured one.
    own: dict[str, Any] = {**model, "coef": -coef}
    np.savez(cfg.out / MODEL, **own)
    assert np.allclose(scores(pooled, obj)[1], rar * p_worth(own, obj.e))
    (cfg.out / MODEL).unlink()
    gone = dataclasses.replace(cfg, label_model=tmp_path / "missing.npz")
    with pytest.raises(SystemExit, match="names a label model"):
        scores(gone, obj)


def test_hub_in_a_config_downloads_the_published_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "survey.yaml").write_text(
        f"{BASE}artefacts: hub\nlabel_model: models/pooled.npz\n", encoding="utf-8"
    )
    cfg = read_config(tmp_path / "survey.yaml")
    assert cfg.artefacts == HUB
    assert cfg.label_model == tmp_path / "models" / "pooled.npz"
    pooled = tmp_path / "models" / "pooled.npz"
    assert model_file(pooled, "label_model.npz") == pooled
    asked = []

    def download(repo: str, name: str) -> str:
        asked.append((repo, name))
        return str(tmp_path / name)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    assert model_file(HUB, "artefacts.pt") == tmp_path / "artefacts.pt"
    assert asked == [(HUB_REPO, "artefacts.pt")]

    def offline(repo: str, name: str) -> str:
        msg = f"no network for {repo}/{name}"
        raise OSError(msg)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", offline)
    with pytest.raises(SystemExit, match=re.escape("Couldn't download artefacts.pt")):
        model_file(HUB, "artefacts.pt")


def test_init_names_the_published_models_only_for_their_bands(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "mosaics"
    folder.mkdir()
    for b in ("f115w", "f150w", "f277w", "f444w"):
        (folder / f"a1_nircam_clear-{b}_i2d.fits").touch()
    keys = guess(folder)
    assert (keys["label_model"], keys["artefacts"]) == ("hub", "hub")
    (folder / "a1_nircam_clear-f090w_i2d.fits").touch()
    keys = guess(folder)
    # F090W colours the stamps, so the label model would see other colours.
    assert "label_model" not in keys
    assert keys["artefacts"] == "hub"


def test_one_list_can_mix_stamped_and_compact_objects(tmp_path: Path) -> None:
    cfg = fake_run(tmp_path, 3)
    tiles = np.zeros((2, N, N, 3), np.uint8)
    tiles[1] = 77
    np.save(tmp_path / "compact_stamps.npy", tiles)
    listed = offsets([0.0, 50.0], [0.0, 0.0]).assign(
        id=["a:1", "a:1000001"],
        field="a",
        tile=[np.nan, 1.0],
        description=["A pair of galaxies.", np.nan],
    )
    listed.to_csv(tmp_path / "blind.csv", index=False)
    bundle = ObjectBundle(cfg, tmp_path / "blind.csv", writable=True)
    stamped, small = (
        np.asarray(Image.open(io.BytesIO(bundle.read(f"tiles/00000{i}.png")[0])))
        for i in (0, 1)
    )
    assert (stamped[-1] == 255).all()
    assert (small == 77).all()
    shown = [t.get("description") for t in bundle.index["tiles"]]
    assert shown == ["A pair of galaxies.", None]
    assert [t.get("compact") for t in bundle.index["tiles"]] == [None, True]
    bundle.close()


def test_gaia_falls_back_to_a_copy_and_says_the_way_round_if_both_are_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyvo

    star = gaia_star(RA0, DEC0, 15.0)
    asked: list[str] = []
    down = ["esa.int"]

    class Service:
        def __init__(self, url: str, **_kwargs: object) -> None:
            asked.append(url)
            if any(d in url for d in down):
                raise pyvo.dal.DALFormatError(Exception())

        def run_sync(self, _q: str) -> Service:
            return self

        def to_table(self) -> Service:
            return self

        def to_pandas(self) -> pd.DataFrame:
            return star

    monkeypatch.setattr(pyvo.dal, "TAPService", Service)
    cfg = Config(name="t", out=tmp_path, pattern="{field}_{band}.fits")
    got = gaia_stars(cfg, "a", offsets([0.0, 60.0], [0.0, 30.0]))
    assert got.ra.tolist() == [RA0]
    assert asked == list(cut.GAIA_TAP)
    # The result is cached, so a second cut asks nobody.
    assert gaia_stars(cfg, "a", offsets([0.0], [0.0])).ra.tolist() == [RA0]
    assert len(asked) == 2
    down.append("ari.uni")
    monkeypatch.setattr("jwst_peculiar.cut.GAIA_WAITS", (0, 0))
    with pytest.raises(SystemExit, match="Set gaia: false to skip spikes"):
        gaia_stars(cfg, "b", offsets([0.0], [0.0]))


def test_init_sorts_wide_filters_by_their_wavelength(tmp_path: Path) -> None:
    for b in ("f277w", "f150w2", "f090w"):
        (tmp_path / f"a_{b}.fits").touch()
    assert guess(tmp_path)["colour"] == ["f277w", "f150w2", "f090w"]


def test_gaia_is_asked_about_a_field_across_ra_0_and_not_the_whole_sky(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def nothing(q: str, _name: str) -> pd.DataFrame:
        asked.append(q)
        return pd.DataFrame(columns=["ra", "dec", "phot_g_mean_mag"])

    monkeypatch.setattr(cut, "_query_gaia", nothing)
    cfg = Config(name="t", out=tmp_path, pattern="{field}_{band}.fits")
    gaia_stars(cfg, "a", pd.DataFrame({"ra": [359.99, 0.01], "dec": [0.0, 0.0]}))
    ra, radius = re.findall(r"CIRCLE\('ICRS', (\S+), \S+, ([\d.]+)\)", asked[0])[0]
    assert float(ra) % 360 == pytest.approx(0, abs=1e-6)
    assert float(radius) < 0.1


@pytest.mark.parametrize(
    ("name", "split"),
    [
        (
            "jw02736-o001_t001_nircam_clear-f090w_i2d.fits",
            ("jw02736-o001_t001", "{field}_nircam_clear-{band}_i2d.fits", "f090w"),
        ),
        (
            "jw01727-o001_t001_F444W_sci.fits",
            ("jw01727-o001_t001", "{field}_{BAND}_sci.fits", "f444w"),
        ),
        ("notes.fits", None),
    ],
)
def test_init_reads_the_field_and_filter_from_mast_and_survey_names(
    name: str, split: tuple[str, str, str] | None
) -> None:
    assert split_name(name) == split


def test_init_keeps_the_bands_every_field_has(tmp_path: Path) -> None:
    folder = tmp_path / "mosaics"
    folder.mkdir()
    for field in ("a1", "b2"):
        for b in ("f090w", "f150w", "f200w", "f277w", "f356w", "f444w"):
            (folder / f"{field}_nircam_clear-{b}_i2d.fits").touch()
    (folder / "a1_nircam_clear-f115w_i2d.fits").touch()
    keys = guess(folder)
    assert keys["pattern"] == "mosaics/{field}_nircam_clear-{band}_i2d.fits"
    assert keys["bands"] == ["f090w", "f150w", "f277w", "f444w"]
    assert keys["colour"] == ["f277w", "f150w", "f090w"]
    assert "fields" not in keys


def test_photometry_marks_uncovered_errors_nan() -> None:
    t = pd.DataFrame({"ra": [RA0, RA0 + 0.01], "dec": [DEC0, DEC0]})
    blank = np.array([[RA0 + d, DEC0 + d] for d in np.linspace(-2e-4, 2e-4, 9)])
    photometry(t, band(np.zeros((60, 60), np.float32) + 1), name="f444w", blank=blank)
    assert t.e_f444w_10.notna().tolist() == [True, False]
    assert t.e_f444w_25.notna().tolist() == [True, False]
    # No blank sky on this band means no noise to measure, so errors stay NaN.
    away = blank + 0.01
    photometry(t, band(np.zeros((60, 60), np.float32) + 1), name="f444w", blank=away)
    assert t.e_f444w_10.isna().all()
    assert t.e_f444w_25.isna().all()
    # One blank aperture has no scatter, which is not the same as no noise.
    one = np.vstack([blank[4:5], away])
    photometry(t, band(np.zeros((60, 60), np.float32) + 1), name="f444w", blank=one)
    assert t.e_f444w_10.isna().all()
    assert t.e_f444w_25.isna().all()


def test_a_compact_candidate_near_a_mosaic_edge_is_flagged() -> None:
    img = np.ones((200, 200), np.float32)
    img[:, :20] = np.nan
    b = band(img)
    x = np.array([30.0, 100.0, 196.0])
    ra, dec = b.wcs.pixel_to_world_values(x, np.full(3, 100.0))
    t = pd.DataFrame({"ra": ra, "dec": dec})
    assert near_edge(t, dict.fromkeys(BANDS, b)).tolist() == [True, False, True]


@pytest.mark.parametrize(
    "case",
    [
        ("10*nJy", "so each band is turned into MJy/sr with its own pixel size"),
        ("electrons/s", "can't be turned into MJy/sr"),
    ],
)
def test_check_says_what_it_does_with_the_units(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: tuple[str, str]
) -> None:
    unit, said = case
    for b in ("f115w", "f150w", "f277w", "f444w"):
        head = fits.Header({"BUNIT": unit if b == "f444w" else "MJy/sr"})
        hdu = fits.ImageHDU(np.ones((4, 4), np.float32), head)
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp_path / f"a_{b}.fits")
    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
        device="cpu",
    )
    report(cfg)
    assert said in capsys.readouterr().out


def test_flux_per_pixel_gives_the_same_flux_on_any_pixel_size(tmp_path: Path) -> None:
    # Create one galaxy of 1000 nJy written in nJy per pixel at 0.02" and 0.04".
    total = []
    for side in (0.02, 0.04):
        n = round(4 / side)
        y, x = np.mgrid[:n, :n]
        sigma = 0.15 / side
        img = np.exp(-((x - n / 2) ** 2 + (y - n / 2) ** 2) / (2 * sigma**2))
        img = 1000 * img / img.sum()
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [RA0, DEC0]
        w.wcs.crpix = [n / 2 + 1, n / 2 + 1]
        w.wcs.cd = [[-side / 3600, 0], [0, side / 3600]]
        head = w.to_header()
        head["BUNIT"] = "nJy"
        path = tmp_path / f"{side}.fits"
        fits.PrimaryHDU(img.astype(np.float32), head).writeto(path)
        b = read_band(path, 0)
        total.append(float(b.raw.sum()) * b.scale**2)
    assert total[0] == pytest.approx(total[1], rel=1e-4)


def test_check_says_there_is_no_compact_list_without_f115w(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
        bands=("f090w", "f150w", "f277w", "f444w"),
        colour=("f277w", "f150w", "f090w"),
        fields=("a",),
        device="cpu",
    )
    report(cfg)
    said = capsys.readouterr().out
    assert "no compact list, as it needs f115w, f150w, f277w, f444w" in said


def test_detection_splits_a_blend_and_remembers_its_parent() -> None:
    sky = gaussian(90, 100, sigma=4, amp=80) + gaussian(104, 100, sigma=4, amp=60)
    noise = np.random.default_rng(2).normal(0, 1, sky.shape).astype(np.float32)
    seg, _ = detect(band(sky + noise))
    assert len(seg) == 2
    assert seg.parent.tolist()[0] == seg.parent.tolist()[1]


def galaxy_with_red_points() -> dict[str, Band]:
    # Build a nucleus at a galaxy's centre and a point 1.8" out, both seen only
    # in F444W.
    y, x = np.mgrid[:400, :400]

    def blob(x0: float, sigma: float, amp: float) -> npt.NDArray[np.float32]:
        r2 = (x - x0) ** 2 + (y - 200) ** 2
        return np.asarray(amp * np.exp(-r2 / (2 * sigma**2)), np.float32)

    galaxy = blob(200, 25, 50)
    red = galaxy + blob(200, 2, 400) + blob(260, 2, 400)
    rng = np.random.default_rng(3)
    return {
        b: band(
            (red if b == "f444w" else galaxy)
            + rng.normal(0, 1, galaxy.shape).astype(np.float32)
        )
        for b in BANDS
    }


def test_a_red_point_in_a_galaxys_outskirts_is_kept_and_its_nucleus_is_not(
    tmp_path: Path,
) -> None:
    bands = galaxy_with_red_points()
    cfg = Config(name="t", out=tmp_path, pattern="{field}_{band}.fits", device="cpu")
    seg, segmap = detect(bands[cfg.detect])
    strong, centres = cut.strong_segments(
        seg, segmap, bands[cfg.detect], s=cfg.settings
    )
    found = cut.red_only(
        cfg, "t", cut.Measured(seg, segmap, bands, [], strong, centres)
    )
    x, _ = bands["f444w"].pixels(found.ra.to_numpy(), found.dec.to_numpy())
    assert np.round(x).tolist() == [260]
    # A bright point's wings make it look big, which only a red find is exempt
    # from.
    big = found.assign(a_arcsec=0.3, area=700.0)
    assert compact.is_candidate(big).tolist() == [True]
    assert compact.is_candidate(big.assign(label=1)).tolist() == [False]


def test_a_failed_check_stops_run_before_anything_is_cut(tmp_path: Path) -> None:
    (tmp_path / "a_f277w.fits").touch()
    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
        device="cpu",
    )
    assert run(cfg, []) == 1
    assert not (tmp_path / "run" / "fields").exists()


def test_run_writes_the_colour_list_when_the_bands_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[tuple[str, list[str]]] = []
    for name in ("check", "cut", "embed", "rank", "compact"):
        module = importlib.import_module(f"jwst_peculiar.{name}")

        def step(_cfg: Config, argv: list[str], name: str = name) -> int:
            called.append((name, argv))
            return 0

        monkeypatch.setattr(module, "main", step)
    run(Config(name="t", out=tmp_path, pattern="{field}_{band}.fits"), [])
    assert ("rank", ["rank", "--colour"]) in called
    assert called[-1][0] == "compact"


def test_check_spots_a_mosaic_whose_download_stopped_early(tmp_path: Path) -> None:
    for b in ("f115w", "f150w", "f277w", "f444w"):
        hdu = fits.ImageHDU(np.ones((100, 100), np.float32))
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp_path / f"a_{b}.fits")
    short = tmp_path / "a_f277w.fits"
    short.write_bytes(short.read_bytes()[:20000])
    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
        device="cpu",
    )
    with pytest.warns(AstropyUserWarning, match="truncated"):
        said = [p for p in report(cfg) if "stopped early" in p]
    assert said == [
        f"{short} is cut short or empty, so its download probably stopped early"
    ]


def test_init_finds_every_tile_when_tiles_follow_the_filter(tmp_path: Path) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    for tile in ("A1", "A10", "B4"):
        for b in BANDS:
            (
                folder / f"mosaic_nircam_{b}_COSMOS-Web_60mas_{tile}_v1.0_i2d.fits"
            ).touch()
    keys = guess(folder)
    assert (
        keys["pattern"]
        == "m/mosaic_nircam_{band}_COSMOS-Web_60mas_{field}_v1.0_i2d.fits"
    )
    assert "fields" not in keys
    assert "hdu" not in keys


def test_init_and_check_take_gzipped_mosaics_with_the_image_first(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    for b in ("f150w", "f277w", "f444w"):
        name = f"egs-grizli-v7.2-{b}-clear_drc_sci.fits.gz"
        fits.PrimaryHDU(np.ones((40, 40), np.float32)).writeto(folder / name)
    keys = guess(folder)
    assert keys["pattern"] == "m/{field}-{band}-clear_drc_sci.fits.gz"
    assert keys["fields"] == ["egs-grizli-v7.2"]
    assert keys["hdu"] == 0
    # F277W finds the sources, and the reddest remaining band is red.
    assert keys["detect"] == "f277w"
    assert keys["colour"] == ["f444w", "f277w", "f150w"]
    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=f"{tmp_path.as_posix()}/{keys['pattern']}",
        bands=("f150w", "f277w", "f444w"),
        colour=("f444w", "f277w", "f150w"),
        fields=("egs-grizli-v7.2",),
        hdu=0,
        device="cpu",
    )
    assert not [p for p in report(cfg) if "stopped early" in p]


def test_init_ignores_weight_and_error_maps(tmp_path: Path) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    for kind in ("err", "sci", "wht"):
        for b in BANDS:
            (folder / f"jw01727-o001_t001_{b}_{kind}.fits").touch()
    assert guess(folder)["pattern"] == "m/{field}_{band}_sci.fits"


def test_init_keeps_band_names_in_capitals_when_the_files_have_them(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    for b in BANDS:
        (folder / f"jw01727-o001_t001_{b.upper()}_sci.fits").touch()
    keys = guess(folder)
    assert keys["pattern"] == "m/{field}_{BAND}_sci.fits"
    assert keys["bands"] == list(BANDS)


def mosaic(path: Path, nx: int, ny: int) -> None:
    w = band(np.zeros((ny, nx), np.float32)).wcs
    hdu = fits.ImageHDU(np.ones((ny, nx), np.float32), w.to_header())
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)


def tiled(tmp_path: Path, tile: int) -> Config:
    for b in BANDS:
        mosaic(tmp_path / f"a_{b}.fits", 1600, 700)
    return Config(
        name="t",
        out=tmp_path / "run",
        pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
        device="cpu",
        tile=tile,
    )


def test_tiles_overlap_so_an_object_on_a_border_is_whole(tmp_path: Path) -> None:
    cfg = tiled(tmp_path, 512)
    assert cfg.field_names() == [f"a~{r}-{c}" for r in range(2) for c in range(4)]
    assert cfg.band_path("a~1-3", "f150w") == tmp_path / "a_f150w.fits"
    assert cfg.core("a~1-3") == (1536, 1600, 512, 700)
    # At this scale, 12" is 400 pixels, and the box starts on the 64-pixel
    # background mesh.
    assert cfg.boxes("a~1-1") == dict.fromkeys(BANDS, (64, 1426, 64, 700))


def test_a_tile_off_one_bands_image_still_reads_a_pixel_of_it(tmp_path: Path) -> None:
    cfg = tiled(tmp_path, 512)
    # F115W covers only the middle 400 columns, which the last tile's margin misses.
    (tmp_path / "a_f115w.fits").unlink()
    mosaic(tmp_path / "a_f115w.fits", 400, 700)
    boxes = cfg.boxes("a~1-3")
    assert boxes is not None
    x0, x1, y0, y1 = boxes["f115w"]
    assert (x0, x1) == (399, 400)
    assert y0 < y1
    assert cfg.pixels("a~1-3") > 0


def test_a_wrong_hdu_is_said_and_not_a_crash(tmp_path: Path) -> None:
    for b in BANDS:
        fits.PrimaryHDU(np.ones((40, 40), np.float32)).writeto(tmp_path / f"a_{b}.fits")
    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
        device="cpu",
        tile=512,
    )
    assert cfg.field_names() == ["a"]
    # The files are whole, so the only problem is the config rather than a
    # stopped download.
    (said,) = report(cfg)
    assert "Is hdu: 1 right?" in said


def test_cut_says_a_wrong_hdu_for_each_field_and_does_not_crash(tmp_path: Path) -> None:
    for f in "ab":
        for b in BANDS:
            path = tmp_path / f"{f}_{b}.fits"
            fits.PrimaryHDU(np.ones((40, 40), np.float32)).writeto(path)
    for tile in (512, 0):
        cfg = Config(
            name="t",
            out=tmp_path / "run",
            pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
            device="cpu",
            tile=tile,
        )
        assert fitting_workers(cfg, ["a", "b"]) >= 1
        with pytest.raises(
            SystemExit, match=r"(?s)a: .* has no HDU 1.*b: .* has no HDU 1"
        ):
            cut_main(cfg, ["--workers", "1"])


def test_init_sizes_tiles_for_a_long_mosaic_by_what_a_tile_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    for b in ("f150w", "f277w", "f444w"):
        strip = np.zeros((1000, 12000), np.uint8)
        fits.PrimaryHDU(strip).writeto(folder / f"a_{b}.fits")
    # Leave room for a quarter of the mosaic at a time, which equals 3,000 of
    # its columns.
    monkeypatch.setattr("jwst_peculiar.init.TILE_BYTES", 9e6 * BYTES_PER_PIXEL)
    assert guess(folder)["tile"] == 3000


def test_check_says_what_tile_size_would_fit_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tiled(tmp_path, 0)
    monkeypatch.setattr("jwst_peculiar.check.memory_size", lambda: 1e9)
    monkeypatch.setattr("jwst_peculiar.check.BYTES_PER_PIXEL", 1e5)
    said = [p for p in report(cfg) if "tile:" in p]
    assert said == [
        (
            "cut needs about 448 GB for a and this machine has 1 GB,"
            " so add tile: 1000 to the config to cut it in pieces"
        )
    ]


def test_check_sizes_a_long_mosaics_tiles_by_what_a_tile_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = band(np.zeros((1000, 12000), np.float32)).wcs
    for b in BANDS:
        strip = fits.ImageHDU(np.zeros((1000, 12000), np.uint8), w.to_header())
        fits.HDUList([fits.PrimaryHDU(), strip]).writeto(tmp_path / f"a_{b}.fits")
    monkeypatch.setattr("jwst_peculiar.check.BYTES_PER_PIXEL", 1.0)
    # Give memory for half the biggest field, of which cut may use half, so a
    # quarter fits. That leaves 3,000 columns of the whole strip, or 2,000 of an
    # 8,000-pixel-wide tile.
    for tile, fits_ in ((0, 3000), (8000, 2000)):
        cfg = Config(
            name="t",
            out=tmp_path / "run",
            pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
            device="cpu",
            tile=tile,
        )
        half = max(cfg.pixels(n) for n in cfg.field_names()) / 2
        monkeypatch.setattr("jwst_peculiar.check.memory_size", lambda half=half: half)
        (said,) = [p for p in report(cfg) if "tile:" in p]
        assert f"add tile: {fits_} to the config" in said


def test_the_brightest_pixel_near_a_position_is_the_filtered_images() -> None:
    rng = np.random.default_rng(0)
    sky = rng.normal(size=(90, 70)).astype(np.float32)
    sky[5:9, 5:9] = np.nan
    iy, ix = (v.ravel() for v in np.mgrid[:90, :70])
    # At this scale, 0.1" is 4 pixels either way, with edges and gaps included.
    whole = maximum_filter(np.nan_to_num(sky, nan=-np.inf), size=9)
    assert np.array_equal(box_max(band(sky), ix, iy), whole[iy, ix])


def test_one_source_repeated_in_an_even_row_is_flagged() -> None:
    # Place dots 0.5" apart in a row, the same row split between the bands, a
    # lone dot, three spaced 0.5" then 0.8", and a red dot with faint F277W dots
    # in a row.
    both = [(60, 60), (72, 72), (84, 84), (150, 50), (150, 150), (162, 162)]
    both += [(181, 181)]
    faint = [(150, 100), (162, 112), (174, 124)]
    rng = np.random.default_rng(5)
    skies = []
    for only, red in (([(60, 140), (72, 152)], 8), ([(84, 164)], 80)):
        sky = rng.normal(0, 1, (200, 200)).astype(np.float32)
        for x, y in both + only:
            sky += gaussian(x, y, sigma=1.0, amp=50)
        sky += gaussian(*faint[0], sigma=1.0, amp=red)
        if red == 8:
            for x, y in faint[1:]:
                sky += gaussian(x, y, sigma=1.0, amp=8)
        skies.append(band(sky))
    xs, ys = [72, 60, 60, 150, 150, 150], [72, 60, 140, 50, 150, 100]
    ra, dec = skies[0].wcs.pixel_to_world_values(xs, ys)
    t = pd.DataFrame({"ra": ra, "dec": dec})
    got = in_a_row(t, {"f277w": skies[0], "f444w": skies[1]})
    assert got.tolist() == [True, True, True, False, False, False]


def test_a_row_on_blank_sky_has_no_noise_to_measure_it_by() -> None:
    sky = sum(gaussian(100 + 17 * k, 100, sigma=1.2, amp=50) for k in range(3))
    b = band(np.asarray(sky, np.float32))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert in_a_row(offsets([0.0], [0.0]), {"f277w": b, "f444w": b}).tolist() == [
            False
        ]


def test_trails_are_flagged_but_spiky_stars_and_galaxies_are_not() -> None:
    y, x = np.mgrid[:200, :200]
    noise = np.random.default_rng(3).normal(0, 1, (200, 200))
    star = gaussian(100, 100, sigma=1.5, amp=100) + noise
    for k in range(6):
        a = np.radians(30 + 60 * k)
        along = (x - 100) * np.cos(a) + (y - 100) * np.sin(a)
        across = abs(-(x - 100) * np.sin(a) + (y - 100) * np.cos(a))
        star += np.where((across < 1) & (along > 0), 2.0, 0.0)
    cases = {
        "trail": noise + np.where(abs(y - 100) < 1, 3.0, 0.0),
        "star with spikes": star,
        "wide band of light": noise + np.where(abs(y - 100) < 10, 3.0, 0.0),
        "sky": noise,
    }
    t = pd.DataFrame({"ra": [RA0], "dec": [DEC0]})
    flagged = {
        k: bool(on_line(t, {"f115w": band(v.astype(np.float32))})[0])
        for k, v in cases.items()
    }
    assert flagged == {
        "trail": True,
        "star with spikes": False,
        "wide band of light": False,
        "sky": False,
    }


def test_cut_runs_as_many_fields_at_once_as_cores_and_memory_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tiled(tmp_path, 512)
    names = cfg.field_names()
    # The biggest tile reads 3.5 Mpx in all, or about 106 MB at 31 bytes a pixel.
    monkeypatch.setattr("os.cpu_count", lambda: 16)
    monkeypatch.setattr("jwst_peculiar.cut.memory_size", lambda: 1e12)
    assert fitting_workers(cfg, names) == 4
    monkeypatch.setattr("jwst_peculiar.cut.memory_size", lambda: 0.13e9)
    assert fitting_workers(cfg, names) == 1
    assert fitting_workers(cfg, names[:1]) == 1


def test_a_faint_red_source_counts_as_seen_in_f277w_at_2_sigma() -> None:
    # Each entry holds the 0.1" S/N per band from F115W to F444W and the 0.25"
    # F277W flux, which is mostly a galaxy's for a hot pixel on its outskirts.
    rows = {
        "red dot": ([0.5, 0.7, 3.0, 15.0], 5.0),
        "F444W hot pixel": ([0.5, 0.7, 0.4, 15.0], 1.0),
        "F444W hot pixel on a galaxy": ([0.5, 0.7, 2.4, 15.0], 20.0),
    }
    t = pd.DataFrame({
        f"{k}_{b}_10": [v[0][i] if k == "f" else 1.0 for v in rows.values()]
        for i, b in enumerate(BANDS)
        for k in ("f", "e")
    })
    t["f_f277w_25"] = [v[1] for v in rows.values()]
    assert dict(zip(rows, one_band(t).tolist(), strict=True)) == {
        "red dot": False,
        "F444W hot pixel": True,
        "F444W hot pixel on a galaxy": True,
    }


def test_a_faint_red_candidate_is_not_flagged_for_its_own_f444w_peak() -> None:
    # Each entry holds the 0.1" S/N per band from F115W to F444W, its position,
    # and the offset of its F444W peak.
    rows = {
        "red dot, peak at its centre": ([0.5, 0.7, 3.0, 15.0], 4.0, 0.03),
        "red dot, peak 0.2 arcsec off": ([0.5, 0.7, 3.0, 15.0], 8.0, 0.2),
        "blue galaxy, peak at its centre": ([15.0, 10.0, 5.0, 3.0], 12.0, 0.03),
        "bright red point, its ring 0.26 arcsec off": (
            [0.5, 0.7, 3.0, 15.0],
            -6.0,
            0.26,
        ),
    }
    t = offsets([v[1] for v in rows.values()], [0.0] * len(rows))
    for i, b in enumerate(BANDS):
        t[f"f_{b}_10"] = [v[0][i] for v in rows.values()]
        t[f"f_{b}_25"] = t[f"f_{b}_10"] * 2
        t[f"e_{b}_10"] = 1.0
    peaks = offsets([v[1] + v[2] for v in rows.values()], [0.0] * len(rows))
    lone = peaks.assign(band="f444w", peak=1.0)
    bands = {b: band(np.zeros((800, 800), np.float32)) for b in BANDS}
    x, y = bands["f444w"].pixels(t.ra.to_numpy()[-1:], t.dec.to_numpy()[-1:])
    bands["f444w"].data[round(float(y[0])), round(float(x[0]))] = 100.0
    assert dict(zip(rows, bad_pixel(t, bands, lone).tolist(), strict=True)) == {
        "red dot, peak at its centre": False,
        "red dot, peak 0.2 arcsec off": True,
        "blue galaxy, peak at its centre": True,
        "bright red point, its ring 0.26 arcsec off": False,
    }


def test_a_blue_source_is_flagged_and_a_red_or_green_one_is_not() -> None:
    # Each entry lists 0.1" fluxes from F115W to F444W in nJy.
    rows = {
        "star": [40.0, 50.0, 15.0, 8.0],
        "barely falling": [30.0, 22.0, 21.0, 14.0],
        "faint flat star": [12.0, 20.0, 10.0, 11.0],
        "under zero in F444W": [40.0, 50.0, 12.0, -1.0],
        "under zero in F277W and F444W": [40.0, 50.0, -1.0, -2.0],
        "about as far under zero in both": [40.0, 50.0, -1.8, -2.0],
        "brown dwarf": [10.0, 20.0, 15.0, 90.0],
        "little red dot": [5.0, 6.0, 12.0, 60.0],
        "green point": [10.0, 10.0, 30.0, 8.0],
        "unseen in F115W": [2.0, 20.0, 10.0, 11.0],
        "under zero in F150W": [5.0, -2.0, -3.0, -4.0],
    }
    t = pd.DataFrame({
        f"f_{b}_10": [v[i] for v in rows.values()] for i, b in enumerate(BANDS)
    })
    t["e_f115w_10"] = 1.0
    assert dict(zip(rows, blue(t).tolist(), strict=True)) == {
        "star": True,
        "barely falling": True,
        "faint flat star": True,
        "under zero in F444W": True,
        "under zero in F277W and F444W": True,
        "about as far under zero in both": True,
        "brown dwarf": False,
        "little red dot": False,
        "green point": False,
        "unseen in F115W": False,
        "under zero in F150W": False,
    }


@pytest.mark.parametrize(
    ("cached", "offline"),
    [({"config.json", "pytorch_model.bin"}, True), ({"config.json"}, False)],
)
def test_cached_weights_load_without_asking_the_hub(
    monkeypatch: pytest.MonkeyPatch, cached: set[str], *, offline: bool
) -> None:
    from huggingface_hub import constants

    seen = []

    def create_model(*_: object, **__: object) -> torch.nn.Module:
        seen.append(constants.HF_HUB_OFFLINE)
        return torch.nn.Identity()

    def from_cache(_: str, name: str) -> str | None:
        return f"/cache/{name}" if name in cached else None

    monkeypatch.setattr("jwst_peculiar.embed.try_to_load_from_cache", from_cache)
    monkeypatch.setattr("timm.create_model", create_model)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    load_encoder("nano", torch.device("cpu"))
    assert seen == [offline]
    assert constants.HF_HUB_OFFLINE is False


@pytest.mark.parametrize("step", ["cut", "run"])
def test_a_steps_options_show_without_a_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], step: str
) -> None:
    with pytest.raises(SystemExit) as done:
        main([step, str(tmp_path / "none.yaml"), "--help"])
    assert done.value.code == 0
    assert "--workers" in capsys.readouterr().out


@pytest.fixture
def listed(tmp_path: Path) -> Config:
    """Build three objects of one field in rank.csv with the field's preview.

    Returns:
        The run's config.
    """
    cfg = fake_run(tmp_path, 3)
    Image.new("RGB", (200, 200), (40, 40, 40)).save(tmp_path / "fields/a/field.png")
    offsets([0.0, 100.0, 200.0], [0.0] * 3).assign(
        id=["a:1", "a:2", "a:3"], field="a", half=1.0
    ).to_csv(tmp_path / "rank.csv", index=False)
    return cfg


@pytest.fixture
def port(listed: Config) -> Iterator[int]:
    bundle = ObjectBundle(listed, listed.out / "rank.csv", writable=True)
    handler = make_handler(bundle)
    # Use a short timeout so a stalling request fails the test quickly.
    handler.timeout = 1
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port
    server.shutdown()
    server.server_close()
    bundle.close()


def _ask(
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    **headers: str,
) -> tuple[int, bytes]:
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=data, headers=headers)
    res = conn.getresponse()
    out = res.status, res.read()
    conn.close()
    return out


def _raw(port: int, request: bytes) -> int:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(request)
        return int(s.recv(1024).split()[1])


def test_its_own_page_reads_and_writes(port: int, listed: Config) -> None:
    status, body = _ask(port, "GET", "/run/index.json")
    assert status == 200
    assert len(json.loads(body)["tiles"]) == 3
    here = f"http://127.0.0.1:{port}"
    verdict = {"key": "a:3", "verdict": "artifact"}
    status, _ = _ask(port, "POST", "/run/api/verdict", body=verdict, Origin=here)
    assert status == 200
    assert read_verdicts(listed.out)["a:3"]["verdict"] == "artifact"
    status, _ = _ask(port, "POST", "/run/api/verdict", body={"key": "a:9"})
    assert status == 400


def test_another_site_gets_nothing(port: int, listed: Config) -> None:
    # Simulate a page elsewhere posting to localhost, which a browser allows.
    verdict = {"key": "a:3", "verdict": "artifact"}
    status, _ = _ask(
        port, "POST", "/run/api/verdict", body=verdict, Origin="https://example.org"
    )
    assert status == 403
    assert read_verdicts(listed.out) == {}
    # A domain pointed at 127.0.0.1 still names itself in Host.
    status, _ = _ask(port, "GET", "/run/index.json", Host=f"example.org:{port}")
    assert status == 403
    assert _raw(port, b"GET /run/index.json HTTP/1.0\r\n\r\n") == 403
    assert _ask(port, "GET", "/run/index.json", Origin="null")[0] == 403
    # A link or image on another site carries no Origin on a GET.
    for site, want in (("cross-site", 403), ("same-origin", 200)):
        request = f"GET /run/index.json HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n"
        request += f"Sec-Fetch-Site: {site}\r\n\r\n"
        assert _raw(port, request.encode()) == want


def test_paths_stay_inside_the_viewer_and_the_list(port: int) -> None:
    # Each of these paths asks for server.py, one folder above the viewer's folder.
    here = pathlib.Path(server.__file__).resolve()
    assert (server.APP_DIR / ".." / "server.py").resolve() == here
    assert _ask(port, "GET", "/run/mosaics/a.png")[0] == 200
    for path in (
        "/../server.py",
        "/%2e%2e/server.py",
        "/%2E%2E%2Fserver.py",
        "/..%5Cserver.py",
        "/assets/../../server.py",
        "/" + quote(str(here)),
        "/run/../server.py",
        "/run/mosaics/a%00.png",
        "/assets/a%00.js",
    ):
        want = {"error": f"There is nothing at {unquote(path).lstrip('/')}"}
        assert _ask(port, "GET", path) == (404, json.dumps(want).encode()), path


def test_a_bad_body_is_refused(port: int, listed: Config) -> None:
    body = b'{"key": "a:3"}'
    head = f"POST /run/api/verdict HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n"
    head += f"Content-Length: {len(body) + 10}\r\n\r\n"
    assert _raw(port, head.encode() + body) == 408
    verdict = {"key": "a:3", "verdict": None, "star": "false"}
    status, said = _ask(port, "POST", "/run/api/verdict", body=verdict)
    assert (status, json.loads(said)) == (
        400,
        {"error": "star has to be true or false, not 'false'"},
    )
    assert read_verdicts(listed.out) == {}


def test_verdicts_saved_by_a_spreadsheet_still_load(port: int, listed: Config) -> None:
    # Excel's "CSV UTF-8" starts the file with a byte order mark, and a column of
    # your own has to survive the next save.
    (listed.out / "verdicts.csv").write_bytes(
        codecs.BOM_UTF8
        + b"key,verdict,star,note,updated,mine\r\n"
        + b"a:1,artifact,1,x,2026-01-01,keep me\r\n"
    )
    status, body = _ask(port, "GET", "/run/verdicts.json")
    assert status == 200
    assert json.loads(body)["a:1"] == {
        "mine": "keep me",
        "verdict": "artifact",
        "star": True,
        "note": "x",
        "updated": "2026-01-01",
    }
    verdict = {"key": "a:3", "verdict": "known", "star": False, "note": "'=note"}
    assert _ask(port, "POST", "/run/api/verdict", body=verdict)[0] == 200
    # Partial POST with only star=True preserves verdict and note.
    assert (
        _ask(port, "POST", "/run/api/verdict", body={"key": "a:3", "star": True})[0]
        == 200
    )
    got_a3 = read_verdicts(listed.out)["a:3"]
    assert got_a3["verdict"] == "known"
    assert got_a3["star"] is True
    assert got_a3["note"] == "'=note"
    # Hand-edited short rows with missing trailing cells must still load cleanly.
    with (listed.out / "verdicts.csv").open("a", encoding="utf-8", newline="") as f:
        f.write("a:2,known\n")
    assert read_verdicts(listed.out)["a:2"]["note"] == ""
    save_verdict(listed.out, "a:1", None)
    with (listed.out / "verdicts.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["key", "verdict", "star", "note", "updated", "mine"]
    assert rows[1][:4] == ["a:1", "", "0", ""]
    assert rows[1][5] == "keep me"
    assert rows[2][:4] == ["a:2", "known", "0", ""]
    assert rows[3][:4] == ["a:3", "known", "1", "''=note"]
    with pytest.raises(ValueError, match="Unknown verdict"):
        save_verdict(listed.out, "a:1", "odd")


def test_the_page_hears_why_verdicts_did_not_load(port: int, listed: Config) -> None:
    (listed.out / "verdicts.csv").write_text("tile,verdict\na:1,known\n", "utf-8")
    status, body = _ask(port, "GET", "/run/verdicts.json")
    assert (status, json.loads(body)) == (
        500,
        {"error": "Couldn't read run/verdicts.json: KeyError: 'key'"},
    )


def test_export_leaves_a_folder_of_other_files_alone(
    listed: Config, tmp_path: Path
) -> None:
    b = ObjectBundle(listed, listed.out / "rank.csv", writable=False)
    mine = tmp_path / "mine"
    (mine / "run").mkdir(parents=True)
    (mine / "run" / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(SystemExit, match="isn't empty and isn't an earlier export"):
        export(b, mine)
    assert (mine / "run" / "notes.txt").read_text(encoding="utf-8") == "mine"
    # An earlier export is replaced, just like an empty folder.
    site = tmp_path / "site"
    site.mkdir()
    first = export(b, site)
    assert export(b, site) == first
    # A new build of the viewer replaces the old one's assets, and a file of
    # yours beside them stays.
    (site / "CNAME").write_text("example.org", encoding="utf-8")
    for build in ("old", "new"):
        app = tmp_path / build
        (app / "assets").mkdir(parents=True)
        (app / "assets" / f"{build}.js").write_text(build, encoding="utf-8")
        export(b, site, app)
    assert [p.name for p in (site / "assets").iterdir()] == ["new.js"]
    assert (site / "CNAME").is_file()


def test_site_meta_takes_any_name_and_url(listed: Config, tmp_path: Path) -> None:
    b = ObjectBundle(listed, listed.out / "rank.csv", writable=False)
    b.index["run"]["name"] = "COSMOS\\d field</script>"
    site = tmp_path / "site"
    export(b, site)
    (site / "index.html").write_text(
        "<html><head><title>x</title>\n  </head></html>", encoding="utf-8"
    )
    add_site_meta(b, site, "https://example.org/a?x=1&y=2")
    page = (site / "index.html").read_text(encoding="utf-8")
    assert "<title>COSMOS\\d field&lt;/script&gt; · jwst-peculiar</title>" in page
    assert page.count("</script>") == 1
    sitemap = (site / "sitemap.xml").read_text(encoding="utf-8")
    assert "<loc>https://example.org/a?x=1&amp;y=2/</loc>" in sitemap


def test_social_card_keeps_off_a_blank_gap() -> None:
    lit = np.r_[np.full(10, 0.4), np.zeros(5), np.full(30, 0.4)]
    lo, hi = lit_span(lit, 20, 20)
    assert 12 < lo <= 15
    assert hi == 45
    # A run too short to fit the card falls back to the whole axis.
    assert lit_span(lit, 20, 40) == (0, 45)


def test_a_second_viewer_moves_to_a_free_port(listed: Config) -> None:
    served = ObjectBundle(listed, listed.out / "rank.csv", writable=False)
    first = open_server(served, 0)
    port = first.server_port
    try:
        second = open_server(served, port)
        assert second.server_port not in {0, port}
        second.server_close()
    finally:
        first.server_close()


def test_a_band_with_no_data_has_no_sources() -> None:
    nan = np.full((300, 300), np.nan, np.float32)
    with pytest.raises(NoData):
        detect(Band(nan, nan, nan, None, 0.04, None))
    some = nan.copy()
    some[:3, :3] = 0.1
    with pytest.raises(NoData):
        detect(Band(some, some, np.ones_like(some), None, 0.04, None))


def test_a_sliver_of_mosaic_has_too_little_sky_to_measure_noise_on() -> None:
    some = np.full((300, 300), np.nan, np.float32)
    some[:, :20] = 0.1
    with pytest.raises(NoData):
        blank_sky(np.zeros(some.shape, np.int32), band(some))


def half_blank(tmp_path: Path) -> Config:
    # Place galaxies on the left of a 1500 by 600 mosaic and nothing on its right.
    rng = np.random.default_rng(3)
    y, x = np.mgrid[:600, :1500]
    sky = rng.normal(0, 1, (600, 1500)).astype(np.float32)
    # Jitter positions off a regular grid, which the row test would rightly take
    # for one source repeated.
    jitter = np.random.default_rng(4).uniform(-4, 4, (40, 2))
    for i in range(40):
        x0 = float(30 + 12 * i) + float(jitter[i, 0])
        y0 = float(40 + (i * 37) % 520) + float(jitter[i, 1])
        r = 2 + i % 5
        sky += 400 * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * r**2))
    # Add one source too small for a stamp in the next tile along.
    sky += 30 * np.exp(-((x - 600) ** 2 + (y - 250) ** 2) / (2 * 1.5**2))
    sky[:, 700:] = 0
    w = band(sky).wcs
    for b in BANDS:
        data = sky.copy()
        if b == "f150w":
            # Add a hot pixel in one band inside the tile with no objects.
            data[250, 640] = 5000
        hdu = fits.ImageHDU(data, w.to_header())
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp_path / f"a_{b}.fits")
    return Config(
        name="t",
        out=tmp_path / "run",
        pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
        fields=("a",),
        gaia=False,
        tile=500,
    )


def test_a_second_entry_in_a_tile_is_left_out() -> None:
    top = offsets([0.0, 0.3, 5.0, 5.9], [0.0, 0.0, 0.0, 0.9]).assign(half=1.2)
    assert one_a_tile(top, 4) == [0, 2, 3]
    assert one_a_tile(top, 2) == [0, 2]


def drops_what_artefact_models_reject(cfg: Config, models: Path) -> None:
    # Build artefact models that call every candidate half an artefact, with one
    # drawing mode at 0.88 and the other at 0.12.
    with pytest.raises(SystemExit, match="but there's none"):
        compact_main(dataclasses.replace(cfg, artefacts=models), ["-n", "2"])
    halves = {}
    for which, bias in (("peak", 2.0), ("snr", -2.0)):
        net = classifier()
        head = net[1]
        assert isinstance(head, torch.nn.Linear)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.constant_(head.bias, bias)
        halves[which] = net.state_dict()
    for limit, kept in ((0.6, 2), (0.4, 0)):
        torch.save({**halves, "cut": limit}, models)
        assert (
            compact_main(dataclasses.replace(cfg, artefacts=models), ["-n", "2"]) == 0
        )
        listed = pd.read_csv(cfg.out / "compact.csv")
        assert len(listed) == kept
        assert np.allclose(listed.artefact, 0.5)
        assert len(np.load(cfg.out / "compact_stamps.npy")) == kept
    # Set both drawing modes to 0.88 with a second seed at 0.12, so only the
    # average keeps them.
    high, low = halves["peak"], halves["snr"]
    seeds = {"peak": high, "peak.1": low, "snr": high, "snr.1": low, "cut": 0.6}
    torch.save(seeds, models)
    assert compact_main(dataclasses.replace(cfg, artefacts=models), ["-n", "2"]) == 0
    assert np.allclose(pd.read_csv(cfg.out / "compact.csv").artefact, 0.5)


def test_a_tile_off_the_mosaic_is_left_out_of_every_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = dataclasses.replace(half_blank(tmp_path), gaia=True)
    asked: list[str] = []

    def a_star(q: str, _name: str) -> pd.DataFrame:
        # Return one bright star in the middle of the requested cone.
        asked.append(q)
        ra, dec = re.findall(r"CIRCLE\('ICRS', (\S+), (\S+),", q)[0]
        return gaia_star(float(ra), float(dec), 15.0)

    monkeypatch.setattr(cut, "_query_gaia", a_star)
    assert cut_main(cfg, ["--workers", "1"]) == 0
    # A tile with segments but no stamps still asks Gaia over where they are.
    assert asked
    assert not [q for q in asked if "nan" in q]
    root = cfg.out / "fields"
    assert (root / "a~0-2" / EMPTY).is_file()
    # This tile only holds the edges of sources centred in its neighbours.
    assert (root / "a~1-1" / EMPTY).is_file()
    assert cfg.cut_fields() == ["a~0-0", "a~0-1", "a~1-0"]
    assert len(pd.read_csv(root / "a~0-1" / "objects.csv")) == 0
    # The mean colour stands in for Zoobot.
    net = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    for f in cfg.cut_fields():
        stamps = np.load(root / f / "stamps.npy")
        rows = embed(stamps, net, device=torch.device("cpu"))
        assert rows.shape == (len(stamps), 3)
        np.save(
            root / f / "embeddings.npy",
            rows + 0.01 * np.arange(rows.size).reshape(rows.shape),
        )
    assert rank_main(cfg, ["-n", "5"]) == 0
    assert len(pd.read_csv(cfg.out / "rank.csv")) == 5
    assert compact_main(cfg, ["-n", "5"]) == 0
    assert len(pd.read_csv(cfg.out / "compact.csv")) == 5
    drops_what_artefact_models_reject(cfg, tmp_path / "artefacts.pt")
    # Every test that cut writes is one that skip can name.
    written_flags = {
        c[5:]
        for name in ("objects.csv", "compact.csv")
        for c in pd.read_csv(root / "a~0-0" / name, nrows=0).columns
        if c.startswith("flag_")
    }
    assert written_flags == set(FLAGS)
    # A second cut leaves the empty tiles alone.
    assert cut_main(cfg, ["--workers", "1"]) == 0
    assert (root / "a~0-0" / "embeddings.npy").is_file()
    # A redo drops the embeddings of the stamps it replaces.
    assert cut_main(cfg, ["--workers", "1", "--redo"]) == 0
    assert not (root / "a~0-0" / "embeddings.npy").exists()


def test_one_field_failing_leaves_the_rest_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = half_blank(tmp_path)

    def cut_or_fail(_cfg: Config, name: str, *, redo: bool) -> str:
        assert not redo
        if name == "a~0-1":
            msg = "broken"
            raise ValueError(msg)
        if name == "a~1-0":
            msg = "Couldn't query Gaia"
            raise SystemExit(msg)
        return f"{name}: cut"

    monkeypatch.setattr(cut, "cut_field", cut_or_fail)
    with pytest.raises(SystemExit, match=r"a~0-1: broken\na~1-0: Couldn't query Gaia"):
        cut_main(cfg, ["--workers", "1"])
    assert "a~1-1: cut" in capsys.readouterr().out


def test_like_takes_seeds_by_id_or_position(tmp_path: Path) -> None:
    cfg = fake_run(tmp_path, 30)
    t = pd.read_csv(tmp_path / "fields" / "a" / "objects.csv")
    at = f"{t.ra.iloc[6]},{t.dec.iloc[6]}"
    assert like_main(cfg, ["a:3", at, "-n", "5"]) == 0
    like = pd.read_csv(tmp_path / "like.csv")
    assert len(like) == 5
    assert not {"a:3", "a:7"} & set(like.id)
    # When asked for more than the run has, the seed still stays off the list.
    assert like_main(cfg, ["a:3", "-n", "100"]) == 0
    like = pd.read_csv(tmp_path / "like.csv")
    assert len(like) == 29
    assert np.isfinite(like.similarity).all()
    with pytest.raises(SystemExit, match="No object in the run matches"):
        like_main(cfg, ["a:999"])
    with pytest.raises(SystemExit, match="RA,DEC in degrees"):
        like_main(cfg, ["150.1"])


def test_a_lock_left_by_a_dead_viewer_does_not_block_a_save(tmp_path: Path) -> None:
    lock = tmp_path / "verdicts.csv.lock"
    lock.touch()
    os.utime(lock, (0, 0))
    save_verdict(tmp_path, "a:1", "interesting")
    assert read_verdicts(tmp_path)["a:1"]["verdict"] == "interesting"
    assert not lock.exists()


def test_a_sample_skips_the_top_and_whatever_has_a_verdict(tmp_path: Path) -> None:
    cfg = fake_run(tmp_path, 160)
    assert rank_main(cfg, ["-n", "160", "--image-only"]) == 0
    order = pd.read_csv(tmp_path / "rank.csv")
    judged = str(order.id.iloc[120])
    save_verdict(tmp_path, judged, "artifact")
    assert rank_main(cfg, ["--sample", "-n", "20", "--image-only"]) == 0
    sample = pd.read_csv(tmp_path / "sample.csv")
    assert len(sample) == 20
    assert (sample["rank"] > 100).all()
    assert judged not in set(sample.id)


def test_label_wants_five_verdicts_of_each_kind(tmp_path: Path) -> None:
    cfg = fake_run(tmp_path, 30)
    save_verdict(tmp_path, "a:1", "artifact")
    with pytest.raises(SystemExit, match="at least 5 verdicts of each kind"):
        label_main(cfg, [])


def test_embed_writes_each_field_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = dataclasses.replace(fake_run(tmp_path, 5), device="cpu")
    target = tmp_path / "fields" / "a" / "embeddings.npy"
    target.unlink()

    def pool(*_args: object) -> torch.nn.Module:
        return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())

    monkeypatch.setattr("jwst_peculiar.embed.load_encoder", pool)
    assert embed_main(cfg, []) == 0
    assert np.load(target).shape == (5, 3)
    np.save(target, np.zeros((5, 3), np.float32))
    assert embed_main(cfg, []) == 0
    assert not np.load(target).any()
    assert embed_main(cfg, ["--redo"]) == 0
    assert np.load(target).any()


def test_a_device_that_is_not_there_fails_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")
    for spec in ("cuda", "mps"):
        with pytest.raises(RuntimeError, match="asks for"):
            resolve_device(spec)


def test_the_encoder_says_it_needs_the_internet_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def offline(*_args: object, **_kwargs: object) -> torch.nn.Module:
        raise OSError

    monkeypatch.setattr("timm.create_model", offline)
    with pytest.raises(SystemExit, match="needs the internet once"):
        load_encoder("nano", torch.device("cpu"))


def test_init_writes_a_config_once_that_finds_its_mosaics(tmp_path: Path) -> None:
    folder = tmp_path / "data" / "mosaics"
    folder.mkdir(parents=True)
    for b in ("f115w", "f150w", "f277w", "f444w"):
        (folder / f"a1_nircam_clear-{b}_i2d.fits").touch()
    config = tmp_path / "configs" / "mine.yaml"
    config.parent.mkdir()
    assert init_main([str(folder), str(config)]) == 0
    keys = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert keys["name"] == "mine"
    assert keys["out"] == "runs/mine"
    # The config sits elsewhere, so the pattern names the folder in full.
    assert (
        keys["pattern"]
        == f"{folder.resolve().as_posix()}/{{field}}_nircam_clear-{{band}}_i2d.fits"
    )
    with pytest.raises(SystemExit, match="already there"):
        init_main([str(folder), str(config)])


def test_a_verdict_that_cant_be_saved_says_why(
    port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked(*_args: object, **_kwargs: object) -> str:
        raise PermissionError

    monkeypatch.setattr("jwst_peculiar.server.save_verdict", locked)
    here = f"http://127.0.0.1:{port}"
    verdict = {"key": "a:3", "verdict": "artifact"}
    status, body = _ask(port, "POST", "/run/api/verdict", body=verdict, Origin=here)
    assert status == 500
    assert b"Couldn't save it" in body


def test_view_exports_a_named_site_and_wants_a_list_first(
    listed: Config, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit, match="Run jwst-peculiar rank"):
        view_main(listed, ["--list", "like.csv"])
    site = tmp_path / "site"
    url = "https://example.org/demo"
    assert (
        view_main(listed, ["--export", str(site), "--name", "Demo", "--site-url", url])
        == 0
    )
    index = json.loads((site / "run" / "index.json").read_text(encoding="utf-8"))
    assert index["run"]["name"] == "Demo"
    assert index["run"]["id"] == "test rank"
    page = (site / "index.html").read_text(encoding="utf-8")
    assert "<title>Demo · jwst-peculiar</title>" in page
    assert "The 3 oddest objects in Demo" in page
    assert (site / "sitemap.xml").is_file()
    with Image.open(site / "social.png") as card:
        assert card.size == (1200, 630)


def test_a_list_with_nothing_unflagged_is_empty() -> None:
    t = offsets([0.0], [0.0]).assign(id="a:1", field="a", label=1, sn=9.0, flag_x=True)
    t["a_arcsec"] = 0.1
    assert compact.ranked(t, 5).empty


def test_fields_named_with_digits_keep_their_leading_zero(tmp_path: Path) -> None:
    cfg = fake_run(tmp_path, 3)
    (tmp_path / "fields" / "a").rename(tmp_path / "fields" / "01")
    t = pd.read_csv(tmp_path / "fields" / "01" / "objects.csv").assign(field="01")
    t.to_csv(tmp_path / "fields" / "01" / "objects.csv", index=False)
    assert rank_main(cfg, ["-n", "3"]) == 0
    listed = ObjectBundle(cfg, tmp_path / "rank.csv", writable=False)
    assert {e["key"].split(":")[0] for e in listed.index["tiles"]} == {"01"}


def test_cutting_in_parallel_gives_what_one_at_a_time_does(tmp_path: Path) -> None:
    serial = half_blank(tmp_path)
    parallel = dataclasses.replace(serial, out=tmp_path / "run2")
    assert cut_main(serial, ["--workers", "1"]) == 0
    assert cut_main(parallel, ["--workers", "2"]) == 0
    assert parallel.cut_fields() == serial.cut_fields()
    for f in serial.cut_fields():
        for name in ("objects.csv", "segments.csv", "stamps.npy"):
            one = (serial.out / "fields" / f / name).read_bytes()
            assert (parallel.out / "fields" / f / name).read_bytes() == one


def test_blue_listed_stars_and_bright_halos_are_flagged() -> None:
    # Place a blue star too bright for its own halo to matter, a faint red source
    # in that halo, one well clear of it, a red source too bright for it, and a
    # faint red source by a bright point source that Gaia does not list.
    t = offsets([0.0, 1.5, 30.0, 0.0, 61.0], [0.0, 0.0, 0.0, 1.5, 0.0]).assign(
        f_f150w_25=[2.0, 1, 1, 1, 1],
        f_f444w_25=[1.0, 2, 2, 2, 2],
        f_f277w_25=[10.0, 1, 1, 10, 1],
    )
    stars = offsets([0.1], [0.0])
    segments = offsets([0.1, 60.0], [0.0, 0.0]).assign(
        sn=[10.0, 200.0],
        f_f150w_10=[1.0, 0.8],
        f_f150w_25=[1.0, 1.0],
        f_f277w_10=[1.0, 600.0],
        f_f277w_25=[100.0, 1000.0],
    )
    assert listed_star(t, stars, segments).tolist() == [True, True, False, False, True]
    assert not listed_star(t, stars.iloc[:0], segments.iloc[:0]).any()


def test_a_piece_inside_its_parents_stamp_is_flagged() -> None:
    objects = offsets([0.0], [0.0]).assign(parent=7)
    t = offsets([0.3, 2.0, 0.1], [0.0, 0.0, 0.0]).assign(parent=[7, 7, 9])
    assert piece(t, objects).tolist() == [True, False, False]
    assert not piece(t, objects.iloc[:0]).any()


def test_bundle_preserves_sample_ranks_and_rejects_missing_ids(tmp_path: Path) -> None:
    cfg = fake_run(tmp_path, 3)
    sample = offsets([0.0, 200.0], [0.0, 0.0]).assign(
        id=["a:1", "a:3"], field="a", rank=[105, 142]
    )
    sample.to_csv(tmp_path / "sample.csv", index=False)
    bundle = ObjectBundle(cfg, tmp_path / "sample.csv", writable=False)
    try:
        assert [t["rank"] for t in bundle.index["tiles"]] == [105, 142]
        assert bundle.index["run"]["id"] == "test sample"
        with pytest.raises(FileNotFoundError):
            bundle.read("tiles/000000")
        with pytest.raises(FileNotFoundError):
            bundle.read("mosaics/a")
    finally:
        bundle.close()
    bad = sample.assign(id=["a:1", "a:999"])
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(SystemExit, match="a:999"):
        ObjectBundle(cfg, tmp_path / "bad.csv", writable=False)


def test_verdicts_retry_transient_windows_permission_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = os.open
    open_calls = 0

    def flaky_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
    ) -> int:
        nonlocal open_calls
        if str(path).endswith("verdicts.csv.lock") and open_calls < 2:
            open_calls += 1
            raise PermissionError
        return real_open(path, flags, mode)

    real_replace = pathlib.Path.replace
    replace_calls = 0

    def flaky_replace(self: Path, target: Path) -> Path:
        nonlocal replace_calls
        if target.name == "verdicts.csv" and replace_calls < 2:
            replace_calls += 1
            raise PermissionError
        return real_replace(self, target)

    monkeypatch.setattr("os.open", flaky_open)
    monkeypatch.setattr(pathlib.Path, "replace", flaky_replace)
    updated = save_verdict(tmp_path, "a:1", "interesting")
    assert updated.endswith("Z")
    assert open_calls == 2
    assert replace_calls == 2
    assert read_verdicts(tmp_path)["a:1"]["verdict"] == "interesting"


def test_init_resolves_dot_folder_and_uppercase_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "my_mosaics"
    folder.mkdir()
    for b in ("f115w", "f150w", "f277w", "f444w"):
        (folder / f"a1_{b}.FITS").touch()
    monkeypatch.chdir(folder)
    keys = guess(pathlib.Path())
    assert keys["pattern"] == "my_mosaics/{field}_{band}.FITS"


def test_compact_downloads_versioned_artefacts_from_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, str]] = []

    def download(repo: str, name: str) -> str:
        asked.append((repo, name))
        return str(tmp_path / "missing.pt")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    cfg = Config(name="t", out=tmp_path, pattern="{field}_{band}.fits", artefacts=HUB)
    with pytest.raises(SystemExit, match="but there's none"):
        compact_main(cfg, [])
    assert asked == [(HUB_REPO, "artefacts-0.20.pt")]


def _pid_alive(pid: int) -> bool:
    import ctypes

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True
    k32 = windll.kernel32
    k32.OpenProcess.restype = ctypes.c_void_p
    handle = k32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    code = ctypes.c_ulong()
    k32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
    k32.CloseHandle(ctypes.c_void_p(handle))
    return code.value == 259


def test_cut_pool_worker_exits_when_parent_is_killed(tmp_path: Path) -> None:
    import subprocess
    import sys
    import time

    pid_file = tmp_path / "worker.pid"
    runner = tmp_path / "run_pool.py"
    runner.write_text(
        "import os, pathlib, time\n"
        "from concurrent.futures import ProcessPoolExecutor\n"
        "from jwst_peculiar.cut import _watch_parent\n"
        "def hold(p):\n"
        "    pathlib.Path(p).write_text(str(os.getpid()), encoding='utf-8')\n"
        "    time.sleep(60)\n"
        "if __name__ == '__main__':\n"
        "    with ProcessPoolExecutor(1, initializer=_watch_parent) as pool:\n"
        f"        pool.submit(hold, {str(pid_file)!r}).result()\n",
        encoding="utf-8",
    )
    parent = subprocess.Popen([sys.executable, str(runner)])  # noqa: S603 fixed test script
    try:
        deadline = time.monotonic() + 45.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pid_file.exists()
        worker_pid = int(pid_file.read_text(encoding="utf-8"))
        parent.kill()
        parent.wait(timeout=5)
        deadline = time.monotonic() + 5.0
        while _pid_alive(worker_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_alive(worker_pid)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)


def test_long_note_and_server_error_codes(
    port: int, listed: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Long notes remain readable, bad requests return 400, server faults return 500."""
    url, note = "/run/api/verdict", "x" * 200_000
    body = {"key": "a:1", "verdict": "known", "note": note}
    assert _ask(port, "POST", url, body=body)[0] == 200
    status, said = _ask(port, "GET", "/run/verdicts.json")
    assert (status, json.loads(said)["a:1"]["note"]) == (200, note)
    assert _ask(port, "POST", url, body={"key": "a:3", "verdict": "odd"})[0] == 400

    path = listed.out / "verdicts.csv"
    good = {"key": "a:3", "verdict": "artifact"}
    for held in (
        b"tile,verdict\r\na:1,known\r\n",
        b"key,verdict,star,note,updated\r\na:1,known,1,calf\xe9,\r\n",
    ):
        path.write_bytes(held)
        assert _ask(port, "POST", url, body=good)[0] == 500
        assert _ask(port, "GET", "/run/verdicts.json")[0] == 500
        assert path.read_bytes() == held
    path.unlink()
    lock = listed.out / "verdicts.csv.lock"
    lock.touch()
    os.utime(lock, (4e9, 4e9))
    monkeypatch.setattr("jwst_peculiar.verdicts.STALE_LOCK", 0.05)
    assert _ask(port, "POST", url, body=good)[0] == 500


def test_export_scopes_verdicts_to_listed_keys(listed: Config, tmp_path: Path) -> None:
    """Exported verdicts.json must omit verdicts outside the exported list."""
    save_verdict(listed.out, "a:1", "interesting", note="=HYPERLINK(x)")
    save_verdict(listed.out, "other:99", "artifact", note="private")
    # Partial POST merges only supplied fields and never wipes an existing note.
    # Also add a private custom column to confirm export omits it.
    raw_csv = (listed.out / "verdicts.csv").read_text(encoding="utf-8")
    assert "'=HYPERLINK(x)" in raw_csv
    assert read_verdicts(listed.out)["a:1"]["note"] == "=HYPERLINK(x)"
    lines = raw_csv.splitlines()
    lines[0] += ",custom_col"
    lines[1:] = [f"{ln},private_val" for ln in lines[1:]]
    (listed.out / "verdicts.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from jwst_peculiar.verdicts import KEEP

    save_verdict(listed.out, "a:1", KEEP, star=True, note=KEEP)
    merged = read_verdicts(listed.out)["a:1"]
    assert merged["verdict"] == "interesting"
    assert merged["star"] is True
    assert merged["note"] == "=HYPERLINK(x)"
    assert merged["custom_col"] == "private_val"
    b = ObjectBundle(listed, listed.out / "rank.csv", writable=False)
    try:
        out = tmp_path / "site"
        export(b, out)
    finally:
        b.close()
    exported = json.loads((out / "run" / "verdicts.json").read_text(encoding="utf-8"))
    assert "a:1" in exported
    assert "custom_col" not in exported["a:1"]
    assert "other:99" not in exported


def test_encoder_width_mismatch_and_zero_n_and_image_only(tmp_path: Path) -> None:
    """Mismatched model width fails cleanly; --image-only skips model; n<=0 empty."""
    e = np.eye(4, dtype=np.float32)
    t = pd.DataFrame({
        "id": [f"f:{i}" for i in range(4)],
        "field": ["f"] * 4,
        "label": list(range(4)),
        "ra": np.linspace(10.0, 10.01, 4),
        "dec": np.zeros(4),
        "half": np.full(4, 0.6),
        "sn": np.full(4, 20.0),
        "a_arcsec": np.full(4, 0.2),
    })
    assert Sky(t).unique(np.arange(4), 0) == []
    assert Sky(t).unique(np.arange(4), -3) == []
    bad_model = {
        "coef": np.ones((3, 8), dtype=np.float32),
        "intercept": np.zeros(3, dtype=np.float32),
        "classes": np.array([0, 1, 2]),
    }
    from jwst_peculiar.rank import p_classes

    with pytest.raises(SystemExit, match="expects 8-dim"):
        p_classes(bad_model, e)
    cfg = Config(name="t", out=tmp_path, pattern="d/{field}_{band}.fits")
    np.savez(
        cfg.out / MODEL,
        coef=bad_model["coef"],
        intercept=bad_model["intercept"],
        classes=bad_model["classes"],
    )
    obj = Objects(t=t, e=e)
    rar, weighted = scores(cfg, obj, use_model=False)
    assert weighted is None
    assert np.isfinite(rar).all()


@pytest.mark.parametrize("dies_in", ["describe", "cut_compact"])
def test_interrupted_redo_is_retried_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dies_in: str
) -> None:
    """A redo interrupted mid-field unlinks markers so the next cut retries cleanly."""
    cfg = dataclasses.replace(half_blank(tmp_path), tile=0)
    folder = cfg.out / "fields" / "a"
    folder.mkdir(parents=True)
    for name in ("stamps.npy", compact.LIST):
        (folder / name).write_bytes(b"old")

    def die(*_a: object, **_k: object) -> None:
        msg = "power cut"
        raise RuntimeError(msg)

    with monkeypatch.context() as m:
        m.setattr(cut, dies_in, die)
        with pytest.raises(SystemExit, match="power cut"):
            cut_main(cfg, ["--redo", "--workers", "1"])
    assert cut_main(cfg, ["--workers", "1"]) == 0
    rows = pd.read_csv(folder / "objects.csv")
    assert len(np.load(folder / "stamps.npy")) == len(rows)
    assert "flags_version" in pd.read_csv(folder / compact.LIST).columns


def test_wave_m14_rev_conflict_star_bool_and_same_site(
    port: int, listed: Config
) -> None:
    """Verify rev 409 guards, exported true/TRUE stars, and same-site rejection."""
    # M4: exported CSV star values 'true' and 'TRUE' must stay True on reload.
    (listed.out / "verdicts.csv").write_text(
        "key,verdict,star,note,updated\n"
        "a:1,interesting,true,n1,2026-01-01T00:00:00Z\n"
        "a:2,known,TRUE,n2,2026-01-01T00:00:00Z\n"
        "a:3,artifact,false,n3,2026-01-01T00:00:00Z\n",
        encoding="utf-8",
    )
    loaded = read_verdicts(listed.out)
    assert loaded["a:1"]["star"] is True
    assert loaded["a:2"]["star"] is True
    assert loaded["a:3"]["star"] is False

    # H1: stale rev query on tiles and stale rev on POST both return 409 Conflict.
    idx = json.loads(_ask(port, "GET", "/run/index.json")[1])
    rev = idx["run"]["rev"]
    assert _ask(port, "GET", f"/run/tiles/000000.png?v={rev}")[0] == 200
    assert _ask(port, "GET", "/run/tiles/000000.png?v=stale000")[0] == 409
    assert _ask(port, "GET", f"/run/verdicts.json?v={rev}")[0] == 200
    assert _ask(port, "GET", "/run/verdicts.json?v=stale000")[0] == 409
    bad_post = {"key": "a:3", "verdict": "interesting", "rev": "stale000"}
    assert _ask(port, "POST", "/run/api/verdict", body=bad_post)[0] == 409

    # L2: cross-port localhost 'same-site' is refused on GET.
    req = (
        f"GET /run/index.json HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n"
        "Sec-Fetch-Site: same-site\r\n\r\n"
    )
    assert _raw(port, req.encode()) == 403


def test_wave_m18_stale_list_redo_marker_and_blank_yaml(tmp_path: Path) -> None:
    """Verify view sky-mismatch check, REDO_MARKER gating, stray files, blank YAML."""
    cfg = fake_run(tmp_path / "run", 3)
    # L1: stray non-directory files in fields/ must not block cut_fields().
    (cfg.out / "fields" / ".DS_Store").write_bytes(b"")
    assert cfg.cut_fields() == ["a"]

    # M2: a pending .redo marker must block downstream steps (even on empty tiles).
    redo = cfg.out / "fields" / "a" / REDO_MARKER
    redo.touch()
    with pytest.raises(SystemExit, match="hasn't been cut"):
        cfg.cut_fields()
    empty_tile = cfg.out / "fields" / "b"
    empty_tile.mkdir()
    (empty_tile / EMPTY).touch()
    (empty_tile / REDO_MARKER).touch()
    redo.unlink()
    with pytest.raises(SystemExit, match="hasn't been cut"):
        cfg.cut_fields()
    (empty_tile / REDO_MARKER).unlink()
    assert cfg.cut_fields() == ["a"]

    # M1: stale main list whose label moved >0.3" after a recut must be refused.
    stale = offsets([0.0, 100.0], [0.0, 0.0]).assign(id=["a:1", "a:3"], field="a")
    stale.to_csv(cfg.out / "stale.csv", index=False)
    with pytest.raises(SystemExit, match="rebuild this list"):
        ObjectBundle(cfg, cfg.out / "stale.csv", writable=False)

    # M1 compact: when compact.csv exists, moved compact tile rows must be refused.
    np.save(cfg.out / "compact_stamps.npy", np.zeros((1, N, N, 3), np.uint8))
    offsets([10.0], [0.0]).assign(label=[1000001]).to_csv(
        cfg.out / "fields" / "a" / "compact.csv", index=False
    )
    bad_tile = offsets([20.0], [0.0]).assign(id=["a:1000001"], field="a", tile=[0.0])
    bad_tile.to_csv(cfg.out / "bad_tile.csv", index=False)
    with pytest.raises(SystemExit, match="rebuild this list"):
        ObjectBundle(cfg, cfg.out / "bad_tile.csv", writable=False)


def test_wave_m18_blank_yaml_keys(tmp_path: Path) -> None:
    """Verify blank optional YAML keys are dropped and blank typos still fail."""
    yml = tmp_path / "survey.yaml"
    yml.write_text(
        "name: s\nout: run\npattern: '{field}_{band}.fits'\ngaia:\n", encoding="utf-8"
    )
    assert read_config(yml).gaia is True
    yml.write_text(
        "name: s\nout: run\npattern: '{field}_{band}.fits'\nartefcts:\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="artefcts"):
        read_config(yml)


def test_wave_m20_cli_permission_sample_guard_and_gaia_prefetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI PermissionError handling, empty --sample exit, and Gaia prefetch."""
    from jwst_peculiar import cli, cut

    def _deny(_step: str, _rest: list[str]) -> int:
        msg = "stamps.npy locked"
        raise PermissionError(msg)

    monkeypatch.setattr(cli, "_step", _deny)
    assert cli.main(["rank", str(tmp_path / "c.yaml")]) == 1
    assert "Close the viewer" in capsys.readouterr().err

    cfg = fake_run(tmp_path / "small", 12)
    with pytest.raises(SystemExit, match="No unjudged systems remain past place 100"):
        rank_main(cfg, ["--sample", "-n", "5", "--image-only"])

    gaia_cfg = dataclasses.replace(
        fake_run(tmp_path / "gaia_run", 3),
        gaia=True,
        pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
    )
    mosaic_p = gaia_cfg.band_path("a", gaia_cfg.ref_band())
    mosaic_p.parent.mkdir(parents=True, exist_ok=True)
    mosaic_p.write_bytes(b"")

    def _fake_cone(*_a: object) -> str:
        return "CIRCLE('ICRS', 0, 0, 0.1)"

    def _boom(_q: str, _m: str) -> pd.DataFrame:
        msg = "Gaia TAP down"
        raise SystemExit(msg)

    def _trunc(_q: str, _m: str) -> pd.DataFrame:
        msg = "Gaia truncated"
        raise vars(cut)["_GaiaTruncated"](msg)

    monkeypatch.setattr(cut, "_mosaic_cone", _fake_cone)
    monkeypatch.setattr(cut, "_query_gaia", _trunc)
    vars(cut)["_prefetch_gaia"](gaia_cfg, [("a", False)])
    monkeypatch.setattr(cut, "_query_gaia", _boom)
    with pytest.raises(SystemExit, match="Gaia TAP down"):
        vars(cut)["_prefetch_gaia"](gaia_cfg, [("a", False)])


def test_wave_m29_tile_owner_and_ssh_tunnel_host(tmp_path: Path, port: int) -> None:
    """Verify Audit T M1 compact tile ownership check and L3 SSH tunnel port check."""
    from jwst_peculiar import view

    (tmp_path / "compact.csv").write_text("id,tile\na:1,0\na:2,1\n", encoding="utf-8")
    shown = pd.DataFrame({
        "id": ["a:2"],
        "field": ["a"],
        "ra": [150.0],
        "dec": [2.0],
        "half": [1.2],
    })
    with pytest.raises(SystemExit, match=r"older than compact_stamps\.npy"):
        vars(view)["_check_tile_owners"](
            shown, pd.Series([0]), run_dir=tmp_path, listing=tmp_path / "picks.csv"
        )
    # Matching tile owner passes; a stale lane file must not override compact.csv.
    (tmp_path / "compact_blue.csv").write_text("id,tile\na:9,1\n", encoding="utf-8")
    vars(view)["_check_tile_owners"](
        shown, pd.Series([1]), run_dir=tmp_path, listing=tmp_path / "picks.csv"
    )
    # Corrupt compact.csv raises SystemExit rather than a raw traceback.
    bad_dir = tmp_path / "bad_compact"
    bad_dir.mkdir()
    (bad_dir / "compact.csv").write_text("id,tile\na:1,not_a_num\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"compact\.csv has a bad tile index"):
        vars(view)["_check_tile_owners"](
            shown, pd.Series([0]), run_dir=bad_dir, listing=bad_dir / "picks.csv"
        )
    (bad_dir / "compact.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"compact\.csv is missing id or tile"):
        vars(view)["_check_tile_owners"](
            shown, pd.Series([0]), run_dir=bad_dir, listing=bad_dir / "picks.csv"
        )
    # L3: SSH-forwarded loopback port with matching Origin is accepted; mismatch is 403.
    assert (
        _ask(
            port,
            "GET",
            "/run/index.json",
            Host="localhost:9000",
            Origin="http://localhost:9000",
        )[0]
        == 200
    )
    assert (
        _ask(
            port,
            "GET",
            "/run/index.json",
            Host="localhost:9000",
            Origin="http://localhost:9001",
        )[0]
        == 403
    )


def test_wave_m30_config_validation_and_brace_dir(tmp_path: Path) -> None:
    """Verify Audit T LOW #5/#6 config validation and braced folder escaping."""
    base = "name: t\nout: run\npattern: '{field}_{band}.fits'\n"
    for i, extra in enumerate([
        "fields: 1234\n",
        "fields: [007]\n",
        "hdu: 1.5\n",
        "stars: 5\n",
        "1: badkey\n",
        "pattern: '{field}_{band}_{extra}.fits'\n",
        "settings:\n  detect_sigma: true\n",
        "settings:\n  detect_sigma: .nan\n",
        "settings:\n  detect_pixels: 10.9\n",
    ]):
        p = tmp_path / f"bad_{i}.yaml"
        p.write_text(base + extra, encoding="utf-8")
        with pytest.raises(SystemExit):
            read_config(p)
    raw_bad = tmp_path / "non_utf8.yaml"
    raw_bad.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(SystemExit, match="UTF-8"):
        read_config(raw_bad)

    brace_dir = tmp_path / "dir{1}"
    brace_dir.mkdir()
    brace_cfg = brace_dir / "survey.yaml"
    brace_cfg.write_text(
        base
        + "artefacts: false\n"
        + "settings:\n  deblend_contrast: 5e-3\n  detect_pixels: 10.0\n",
        encoding="utf-8",
    )
    cfg = read_config(brace_cfg)
    assert cfg.band_path("a", "f277w").as_posix().endswith("dir{1}/a_f277w.fits")
    assert cfg.artefacts is None
    assert cfg.settings.deblend_contrast == pytest.approx(5e-3)
    assert cfg.settings.detect_pixels == 10


def test_wave_m30_truthy_booleans_and_empty_listing(tmp_path: Path) -> None:
    """Verify Audit T LOW #7/#9 hand-edited booleans and empty listing guard."""
    from jwst_peculiar import verdicts as verdicts_mod
    from jwst_peculiar import view

    (tmp_path / "verdicts.csv").write_text(
        "key,verdict,star,note,updated\na:1,interesting,yes,,2026-01-01T00:00:00Z\n"
        "a:2,known,1.0,,2026-01-01T00:00:00Z\n",
        encoding="utf-8",
    )
    loaded = verdicts_mod.read_verdicts(tmp_path)
    assert loaded["a:1"]["star"] is True
    assert loaded["a:2"]["star"] is True
    assert "flagged" not in vars(view)["_evidence"](pd.Series({"flagged": "False"}))
    assert vars(view)["_evidence"](pd.Series({"flagged": "yes"}))["flagged"] is True

    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="empty or unreadable"):
        vars(view)["_read_listing"](empty)
