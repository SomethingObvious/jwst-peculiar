from __future__ import annotations

from dataclasses import replace
import pathlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from astropy.wcs import WCS
import numpy as np
import pandas as pd
import pytest
import yaml

from jwst_peculiar import axes, compact, cut, discover
from jwst_peculiar.config import (
    BAND_PIVOT_UM,
    COMPACT_TESTS,
    COMPACT_VERSION,
    REDO_MARKER,
    Config,
    SkyWcs,
    band_wavelength,
    is_medium_band,
    is_miri,
    read_config,
    sort_bands,
)
from jwst_peculiar.cut import Band, detect, detect_chi2
from jwst_peculiar.init import guess
from jwst_peculiar.init import main as init_main

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt

SCALE = 0.03
RA0, DEC0 = 150.0, 2.0


def _band(data: npt.NDArray[np.float32], *, scale: float = SCALE) -> Band:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [RA0, DEC0]
    w.wcs.crpix = [data.shape[1] / 2 + 1, data.shape[0] / 2 + 1]
    w.wcs.cdelt = [-scale / 3600, scale / 3600]
    rms = np.ones_like(data, dtype=np.float32)
    return Band(
        raw=data.copy(), data=data.copy(), rms=rms, wcs=w, scale=scale, roll=None
    )


def _gauss(
    shape: tuple[int, int],
    xy: tuple[float, float],
    *,
    sigma: float,
    amp: float,
) -> npt.NDArray[np.float32]:
    y, x = np.mgrid[: shape[0], : shape[1]]
    r2 = (x - xy[0]) ** 2 + (y - xy[1]) ** 2
    return np.asarray(amp * np.exp(-r2 / (2.0 * sigma**2)), np.float32)


def _offsets(east: list[float], north: list[float]) -> pd.DataFrame:
    dec = DEC0 + np.array(north, float) / 3600.0
    ra = RA0 + np.array(east, float) / 3600.0 / np.cos(np.radians(DEC0))
    return pd.DataFrame({"ra": ra, "dec": dec})


def test_band_metadata_helpers_cover_nircam_medium_and_miri() -> None:
    assert "f070w" in BAND_PIVOT_UM
    assert "f410m" in BAND_PIVOT_UM
    assert "f2550w" in BAND_PIVOT_UM
    assert band_wavelength("F410M") == pytest.approx(4.092)
    assert band_wavelength("f770w") == pytest.approx(7.639)
    assert band_wavelength("unknown") is None
    assert is_medium_band("f410m")
    assert is_medium_band("F182M")
    assert not is_medium_band("f444w")
    assert not is_medium_band("f770w")
    assert is_miri("f560w")
    assert is_miri("F2550W")
    assert not is_miri("f480m")
    assert sort_bands(["f770w", "f410m", "f115w", "f444w", "f150w"]) == (
        "f115w",
        "f150w",
        "f410m",
        "f444w",
        "f770w",
    )


def test_init_all_bands_keeps_medium_and_miri_while_default_stays_compact(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "mosaics"
    folder.mkdir()
    all_filters = ("f115w", "f150w", "f277w", "f356w", "f410m", "f444w", "f770w")
    for b in all_filters:
        (folder / f"field1_{b}_sci.fits").touch()
    default_keys = guess(folder)
    assert default_keys["bands"] == ["f115w", "f150w", "f277w", "f444w"]
    cfg_path = tmp_path / "all.yaml"
    assert init_main([str(folder), str(cfg_path), "--all-bands"]) == 0
    all_keys = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert all_keys["bands"] == list(all_filters)
    assert all_keys["colour"] == ["f277w", "f150w", "f115w"]


def test_sed_invariants_catches_dropout_lrd_vshape_and_eelg() -> None:
    bands = ("f115w", "f150w", "f200w", "f277w", "f356w", "f410m", "f444w")
    # These rows hold a flat control, a z=14 dropout, an LRD V-shape, and an
    # F410M EELG.
    fluxes = {
        "flat": [15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0],
        "z14_dropout": [0.0, 0.1, 22.0, 22.0, 22.0, 22.0, 22.0],
        "lrd_vshape": [14.0, 8.0, 5.0, 7.0, 24.0, 45.0, 80.0],
        "f410m_eelg": [10.0, 10.0, 10.0, 10.0, 10.0, 36.0, 10.0],
    }
    cols: dict[str, list[float]] = {}
    for i, b in enumerate(bands):
        cols[f"f_{b}_10"] = [v[i] for v in fluxes.values()]
        cols[f"e_{b}_10"] = [1.0] * len(fluxes)
    res = axes.sed_invariants(pd.DataFrame(cols), bands)
    assert res["sed_step_snr"].iloc[1] > 10.0
    assert res["sed_step_snr"].iloc[1] > res["sed_step_snr"].iloc[0] + 10.0
    assert res["sed_vshape"].iloc[2] > 3.0
    assert res["sed_vshape"].iloc[2] > res["sed_vshape"].iloc[0] + 3.0
    assert res["sed_mb_excess"].iloc[3] > 15.0
    assert res["sed_mb_excess"].iloc[0] == pytest.approx(0.0, abs=1e-6)
    # A bright smooth 2% curved source must not trigger spurious SED excess.
    bright = pd.DataFrame(
        {f"f_{b}_10": [1e5 * (1.0 + 0.02 * (i == 5))] for i, b in enumerate(bands)}
        | {f"e_{b}_10": [10.0] for b in bands}
    )
    b_res = axes.sed_invariants(bright, bands)
    assert float(b_res["sed_mb_excess"].iloc[0]) < 2.0
    assert float(b_res["sed_step_snr"].iloc[0]) < 2.0
    # Narrow bands are line filters, not continuum anchors for nearby medium bands.
    assert is_medium_band("f405n")
    nb_bands = ("f356w", "f405n", "f410m", "f444w")
    nb_df = pd.DataFrame({
        "f_f356w_10": [10.0],
        "e_f356w_10": [1.0],
        "f_f405n_10": [40.0],
        "e_f405n_10": [1.0],
        "f_f410m_10": [36.0],
        "e_f410m_10": [1.0],
        "f_f444w_10": [10.0],
        "e_f444w_10": [1.0],
    })
    assert float(axes.sed_invariants(nb_df, nb_bands)["sed_mb_excess"].iloc[0]) > 15.0


def test_xd_gmm_deconvolves_noise_and_marginalizes_nans() -> None:
    rng = np.random.default_rng(7)
    n, d = 160, 4
    xe = rng.uniform(0.15, 0.45, (n, d))
    obs_x = (
        np.where(np.arange(n)[:, None] % 2 == 0, -1.5, 1.5)
        + rng.normal(0.0, 0.25, (n, d))
        + rng.normal(0.0, xe)
    )
    # Inject one genuine tight outlier and one noisy bulk point.
    obs_x[0], xe[0] = np.array([3.5, -3.5, 3.0, -3.0]), np.full(d, 0.05)
    obs_x[1], xe[1] = np.array([1.2, 0.5, 0.8, 0.9]), np.full(d, 1.5)
    # Inject missing bands (NaN) on a bulk row and on a distinct outlier row.
    obs_x[2, 1] = np.nan
    obs_x[3] = np.array([-3.5, np.nan, 3.0, -3.0])
    xe[3] = np.array([0.05, np.nan, 0.05, 0.05])
    params = axes.fit_xd_gmm(obs_x, xe, n_components=2, seed=0, max_iter=25)
    scores = axes.score_xd_gmm(obs_x, xe, *params)
    assert np.isfinite(scores).all()
    assert scores[0] > scores[1] + 5.0
    assert scores[0] > float(np.median(scores[4:])) + 10.0
    assert scores[3] > scores[2] + 10.0
    # Fitting on one noisy cluster deconvolves measurement variance below the raw
    # sample variance.
    w_b, _, c_b = axes.fit_xd_gmm(
        obs_x[4::2], xe[4::2], n_components=1, seed=0, max_iter=25
    )
    deconv_var = float(np.average([np.trace(c) / d for c in c_b], weights=w_b))
    assert deconv_var < 0.65 * float(np.nanvar(obs_x[4::2]))


def _graph_catalog() -> tuple[pd.DataFrame, dict[str, int]]:
    rng = np.random.default_rng(23)
    n_bg = 60
    ang = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    groups = [
        (
            rng.uniform(200.0, 1200.0, n_bg).tolist(),
            rng.uniform(200.0, 1200.0, n_bg).tolist(),
            rng.uniform(8.0, 40.0, n_bg).tolist(),
            rng.uniform(8.0, 40.0, n_bg).tolist(),
        ),
        (
            [0.0, 1.5, -1.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.5, -1.5],
            [5.0, 40.0, 40.0, 40.0, 40.0],
            [150.0, 10.0, 10.0, 10.0, 10.0],
        ),
        (
            (-200.0 + 15.0 * np.cos(ang)).tolist(),
            (15.0 * np.sin(ang)).tolist(),
            [6.0] * 10,
            [60.0] * 10,
        ),
        ([0.0, 4.0, 8.0, 12.0, 16.0], [-300.0] * 5, [25.0] * 5, [25.0] * 5),
        (
            [-400.0, -392.0, -396.0],
            [-400.0] * 3,
            [100.0, 100.0, 10.0],
            [200.0, 200.0, 15.0],
        ),
    ]
    east = [v for g in groups for v in g[0]]
    north = [v for g in groups for v in g[1]]
    t = _offsets(east, north)
    t["f_f115w_10"] = [v for g in groups for v in g[2]]
    t["f_f444w_10"] = [v for g in groups for v in g[3]]
    t["e_f115w_10"], t["e_f444w_10"] = 1.0, 1.0
    idx = {
        "n_bg": n_bg,
        "lens": n_bg,
        "pc": n_bg + 5,
        "chain": n_bg + 15,
        "bridge": n_bg + 22,
    }
    return t, idx


def test_graph_anomalies_catches_lens_protocluster_chain_and_bridge() -> None:
    t, idx = _graph_catalog()
    g = axes.graph_anomalies(t, ("f115w", "f444w"))
    bg_max_lens = g["lens_graph_score"].iloc[: idx["n_bg"]].max()
    bg_max_bridge = g["bridge_excess"].iloc[: idx["n_bg"]].max()
    assert g["lens_graph_score"].iloc[idx["lens"]] > 2.0
    assert g["lens_graph_score"].iloc[idx["lens"]] > bg_max_lens
    assert g["sed_overdensity"].iloc[idx["pc"] : idx["pc"] + 10].median() > 5.0
    assert g["chain_score"].iloc[idx["chain"]] > 1.0
    assert g["bridge_excess"].iloc[idx["bridge"]] > 2.0
    assert g["bridge_excess"].iloc[idx["bridge"]] > bg_max_bridge


def test_soft_lane_mask_rescues_lanes_and_rejects_hard_artefacts() -> None:
    rows = []
    base = dict.fromkeys(COMPACT_TESTS, False)
    # Row 0 is a pure blue emitter.
    rows.append(base | {"blue": True})
    # Row 1 is a V-shaped LRD caught only by dark_middle.
    rows.append(base | {"dark_middle": True})
    # Row 2 is a mover caught only by row.
    rows.append(base | {"row": True})
    # Row 3 is a blue emitter that also fails a hard pixel test, so it must be
    # rejected.
    rows.append(base | {"blue": True, "pixel": True})
    # Row 4 is a V-shaped source that also fails sharp, so it must be rejected.
    rows.append(base | {"dark_middle": True, "sharp": True})
    # Row 5 is an unflagged source and does not belong to any soft lane.
    rows.append(base)
    t = pd.DataFrame([{f"flag_{k}": v for k, v in r.items()} for r in rows])
    assert compact.soft_lane_mask(t, "blue").tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert compact.soft_lane_mask(t, "vshape").tolist() == [
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert compact.soft_lane_mask(t, "movers").tolist() == [
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    with pytest.raises(ValueError, match="Unknown soft lane"):
        compact.soft_lane_mask(t, "bogus")


def test_chi2_detection_catches_blue_only_and_miri_only_sources(tmp_path: Path) -> None:
    shape = (160, 160)
    rng = np.random.default_rng(31)
    # Band f277w sees source 0, f115w sees blue-only source 1, and f770w sees
    # MIRI-only source 2.
    img_277 = rng.normal(0.0, 1.0, shape).astype(np.float32)
    img_277 += _gauss(shape, (40, 80), sigma=2.0, amp=15.0)
    img_115 = rng.normal(0.0, 1.0, shape).astype(np.float32)
    img_115 += _gauss(shape, (80, 80), sigma=2.0, amp=15.0)
    img_770 = rng.normal(0.0, 1.0, shape).astype(np.float32)
    img_770 += _gauss(shape, (120, 80), sigma=2.0, amp=15.0)
    bands = {
        "f115w": _band(img_115),
        "f277w": _band(img_277),
        "f770w": _band(img_770),
    }
    # Single-band f277w finds only 1 source.
    t_single, _ = detect(bands["f277w"])
    assert len(t_single) == 1
    # Chi2 detection finds all 3 sources across the blue-only and MIRI-only union.
    t_chi2, _ = detect_chi2(bands, "f277w")
    assert len(t_chi2) == 3
    # Config accepts detect set to chi2 and anchors the grid on colour[0].
    cfg_path = tmp_path / "chi2.yaml"
    cfg_path.write_text(
        "name: c\nout: run\npattern: d/{field}_{band}.fits\n"
        "bands: [f115w, f150w, f277w, f444w, f770w]\ndetect: chi2\n",
        encoding="utf-8",
    )
    cfg = read_config(cfg_path)
    assert cfg.detect == "chi2"
    assert cfg.ref_band() == "f277w"


def _make_compact_run(
    root: Path, n: int, *, add_blue: bool, seed: int
) -> tuple[Config, Path]:
    rng = np.random.default_rng(seed)
    fld = root / "fields" / "f1"
    fld.mkdir(parents=True)
    t = _offsets(list(np.arange(n) * 10.0), [0.0] * n)
    t["field"], t["label"] = "f1", np.arange(1, n + 1)
    t["sn"], t["a_arcsec"] = 25.0, 0.08
    for b in ("f115w", "f150w", "f277w", "f444w"):
        f10 = rng.normal(50.0, 2.0, n)
        t[f"f_{b}_10"], t[f"f_{b}_25"] = f10, f10 * 2.0
        t[f"e_{b}_10"], t[f"e_{b}_25"] = 1.0, 1.5
    for name in COMPACT_TESTS:
        t[f"flag_{name}"] = False
    t["flags_version"] = COMPACT_VERSION
    if add_blue:
        t.loc[0, "flag_blue"] = True
        t.loc[1, "f_f444w_10"] = 400.0
        t.loc[2, "flag_one_band"] = True
    t.to_csv(fld / compact.LIST, index=False)
    (fld / "stamps.npy").write_bytes(b"")
    cfg_file = root / "survey.yaml"
    cfg_file.write_text(
        f"name: {root.name}\nout: {root.as_posix()}\n"
        "pattern: d/{field}_{band}.fits\nfields: [f1]\n",
        encoding="utf-8",
    )
    return read_config(cfg_file), cfg_file


def _fake_stamps(_cfg: Config, top: pd.DataFrame) -> npt.NDArray[np.uint8]:
    arr = np.zeros((len(top), 2 * compact.TILE, 2 * compact.TILE, 3), np.uint8)
    for i, lab in enumerate(top["label"].to_numpy(int)):
        arr[i] = lab % 255
    return arr


def test_compact_cli_lanes_reference_and_xd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, ref_yaml = _make_compact_run(tmp_path / "ref", 30, add_blue=False, seed=41)
    cfg, _ = _make_compact_run(tmp_path / "target", 12, add_blue=True, seed=42)
    monkeypatch.setattr(compact, "stamps", _fake_stamps)
    argv = ["-n", "5", "--lanes", "--xd", "--reference", str(ref_yaml)]
    assert compact.main(cfg, argv) == 0
    listed = pd.read_csv(cfg.out / compact.LIST)
    assert len(listed) == 5
    # The injected red outlier (label 2) ranks first under XD with a reference pool.
    assert int(listed["label"].iloc[0]) == 2
    blue_lane = cfg.out / "compact_blue.csv"
    one_lane = cfg.out / "compact_single_band.csv"
    blue_df, one_df = pd.read_csv(blue_lane), pd.read_csv(one_lane)
    assert blue_df["label"].tolist() == [1]
    assert one_df["label"].tolist() == [3]
    stack = np.load(cfg.out / compact.STAMPS)
    assert stack.shape[0] == 7
    for df in (listed, blue_df, one_df):
        for lab, tid in zip(df["label"], df["tile"], strict=True):
            assert int(stack[int(tid), 0, 0, 0]) == int(lab)
    # "known" verdicts drop objects from both the main list and soft lanes.
    from jwst_peculiar.verdicts import save_verdict

    save_verdict(cfg.out, str(listed["id"].iloc[0]), "known")
    save_verdict(cfg.out, str(blue_df["id"].iloc[0]), "known")
    assert compact.main(cfg, argv) == 0
    assert (
        str(listed["id"].iloc[0])
        not in pd.read_csv(cfg.out / compact.LIST)["id"].tolist()
    )
    assert not blue_lane.exists()
    assert one_lane.is_file()
    # Re-running without --lanes removes stale lane CSVs so tile indices stay valid.
    assert compact.main(cfg, ["-n", "5"]) == 0
    assert not one_lane.exists()


@pytest.mark.parametrize("fails", [compact.STAMPS, compact.LIST, "compact_blue.csv"])
def test_compact_stamps_commit_before_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    """A failed stamp, list, or lane replace must leave stamps and lists paired."""
    cfg, _ = _make_compact_run(tmp_path / "r", 12, add_blue=True, seed=1)
    monkeypatch.setattr(compact, "stamps", _fake_stamps)
    assert compact.main(cfg, ["-n", "5", "--lanes"]) == 0
    move = pathlib.Path.replace
    remove = pathlib.Path.unlink

    def refuse_replace(src: Path, dst: Path) -> Path:
        if pathlib.Path(src).name == fails or pathlib.Path(dst).name == fails:
            raise PermissionError(13, "open in another program", str(dst))
        return move(src, dst)

    def refuse_unlink(self: Path, *, missing_ok: bool = False) -> None:
        if pathlib.Path(self).name == fails:
            raise PermissionError(13, "open in another program", str(self))
        remove(self, missing_ok=missing_ok)

    with monkeypatch.context() as m:
        m.setattr(pathlib.Path, "replace", refuse_replace)
        m.setattr(pathlib.Path, "unlink", refuse_unlink)
        with pytest.raises(PermissionError):
            compact.main(cfg, ["-n", "3"])
    listing = cfg.out / compact.LIST
    tiles = np.load(cfg.out / compact.STAMPS)
    assert listing.exists()
    assert len(pd.read_csv(listing)) == 5
    assert len(tiles) == 7
    if fails == "compact_blue.csv":
        assert (cfg.out / "compact_blue.csv").is_file()


def test_chi2_detection_reports_flux_max_value(tmp_path: Path) -> None:
    """chi2 detection must report max_value from colour bands in flux units."""
    rng, shape = np.random.default_rng(5), (160, 160)
    bands = {
        name: _band(
            (
                rng.normal(0, 1, shape) + _gauss(shape, (80, 80), sigma=2.0, amp=amp)
            ).astype(np.float32)
        )
        for name, amp in (("f115w", 90.0), ("f277w", 60.0), ("f444w", 500.0))
    }
    ten = {
        k: replace(b, raw=10 * b.raw, data=10 * b.data, rms=10 * b.rms)
        for k, b in bands.items()
    }
    cfg = Config(name="t", out=tmp_path, pattern="{field}_{band}.fits", detect="chi2")
    (one, _), (big, _) = (vars(cut)["_run_detect"](cfg, b) for b in (bands, ten))
    assert big["max_value"].to_numpy() == pytest.approx(
        10.0 * one["max_value"].to_numpy(), rel=1e-3
    )
    assert float(one["max_value"].max()) == pytest.approx(
        float(np.max(bands["f115w"].data)), rel=1e-3
    )


def test_check_stale_tiles_ignores_unreadable_mosaic_under_tile(
    tmp_path: Path,
) -> None:
    """An unreadable mosaic header under tile: must not flag good tiles stale."""
    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=str(tmp_path / "{field}_{band}.fits"),
        fields=("a",),
        tile=256,
    )
    (cfg.out / "fields" / "a~0-0").mkdir(parents=True)
    vars(cut)["_check_stale_tiles"](cfg, ["a"])
    with pytest.raises(SystemExit, match="Stale field/tile"):
        vars(cut)["_check_stale_tiles"](cfg, ["a~0-1"])
    # Shrinking tile size (4000 -> 2000) keeps old names as a subset; stamp catches it.
    (cfg.out / cut.TILE_STAMP).write_text("4000\n", encoding="utf-8")
    smaller = replace(cfg, tile=2000)
    with pytest.raises(SystemExit, match="tile: 4000, not 2000"):
        vars(cut)["_check_stale_tiles"](smaller, ["a~0-0", "a~0-1", "a~1-0", "a~1-1"])


def test_check_verdict_positions_guards_segments_and_compact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verdict guard protects segments and red-only compact labels, not stamp cuts."""
    cfg = Config(name="t", out=tmp_path, pattern="{field}_{band}.fits")
    field_dir = cfg.out / "fields" / "a"
    field_dir.mkdir(parents=True)
    pd.DataFrame([{"label": 1, "ra": RA0, "dec": DEC0}]).to_csv(
        field_dir / "segments.csv", index=False
    )
    red_lab = compact.OFFSET + 1
    pd.DataFrame([{"label": red_lab, "ra": RA0 + 0.01, "dec": DEC0}]).to_csv(
        field_dir / compact.LIST, index=False
    )
    pd.DataFrame([
        {
            "key": "a:1",
            "verdict": "interesting",
            "star": False,
            "note": "",
            "updated": "",
        },
        {
            "key": f"a:{red_lab}",
            "verdict": "known",
            "star": False,
            "note": "",
            "updated": "",
        },
    ]).to_csv(cfg.out / "verdicts.csv", index=False)
    same_seg = pd.DataFrame([{"label": 1, "ra": RA0, "dec": DEC0}])
    same_red = pd.DataFrame([{"label": red_lab, "ra": RA0 + 0.01, "dec": DEC0}])

    def _ret_same_red(*_a: object, **_k: object) -> pd.DataFrame:
        return same_red

    monkeypatch.setattr(cut, "red_only", _ret_same_red)
    vars(cut)["_check_verdict_positions"](
        cfg, "a", out=field_dir, m=SimpleNamespace(seg=same_seg)
    )
    moved_seg = pd.DataFrame([{"label": 1, "ra": RA0 + 0.02, "dec": DEC0}])
    with pytest.raises(SystemExit, match="a:1"):
        vars(cut)["_check_verdict_positions"](
            cfg, "a", out=field_dir, m=SimpleNamespace(seg=moved_seg)
        )
    moved_red = pd.DataFrame([{"label": red_lab, "ra": RA0 + 0.02, "dec": DEC0}])

    def _ret_moved_red(*_a: object, **_k: object) -> pd.DataFrame:
        return moved_red

    monkeypatch.setattr(cut, "red_only", _ret_moved_red)
    with pytest.raises(SystemExit, match=f"a:{red_lab}"):
        vars(cut)["_check_verdict_positions"](
            cfg, "a", out=field_dir, m=SimpleNamespace(seg=same_seg)
        )
    # Deleting fields/ while verdicts.csv remains must refuse rather than silently pass.
    empty_dir = cfg.out / "fields" / "gone"
    empty_dir.mkdir(parents=True)
    pd.DataFrame([
        {
            "key": "gone:1",
            "verdict": "interesting",
            "star": False,
            "note": "",
            "updated": "",
        }
    ]).to_csv(cfg.out / "verdicts.csv", index=False)
    with pytest.raises(SystemExit, match="no earlier cut"):
        vars(cut)["_check_verdict_positions"](
            cfg, "gone", out=empty_dir, m=SimpleNamespace(seg=same_seg)
        )


def test_failed_redo_marker_is_retried_by_plain_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A field failing before marker clear during --redo must retry on plain cut."""
    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=str(tmp_path / "{field}_{band}.fits"),
        fields=("a",),
    )
    fdir = cfg.out / "fields" / "a"
    fdir.mkdir(parents=True)
    np.save(fdir / "stamps.npy", np.zeros((1, 4, 4, 3), dtype=np.uint8))
    (fdir / compact.LIST).write_text("label\n", encoding="utf-8")
    calls: list[bool] = []

    def fail_then_ok(_cfg: Config, _name: str, *, redo: bool = False) -> str:
        calls.append(redo)
        if len(calls) == 1:
            msg = "simulated measure failure"
            raise RuntimeError(msg)
        return "ok"

    monkeypatch.setattr(cut, "cut_field", fail_then_ok)
    with pytest.raises(SystemExit, match="These failed"):
        cut.main(cfg, ["--redo", "--workers", "1"])
    assert (fdir / REDO_MARKER).is_file()
    assert cut.main(cfg, ["--workers", "1"]) == 0
    assert calls == [True, True]
    assert not (fdir / REDO_MARKER).exists()


def test_config_rejects_negative_tile(tmp_path: Path) -> None:
    """Negative tile sizes must be rejected when reading config."""
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "name": "t",
            "out": "out",
            "pattern": "{field}_{band}.fits",
            "tile": -1,
        }),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="non-negative whole number"):
        read_config(cfg_path)


def test_discover_graph_axes_keep_merged_and_piece_companions(tmp_path: Path) -> None:
    """Host galaxies must still see flag_merged/flag_piece companions in graph axes."""
    from jwst_peculiar.rank import Objects

    cfg = Config(
        name="t",
        out=tmp_path,
        pattern="{field}_{band}.fits",
        bands=("f115w", "f150w", "f277w", "f444w"),
    )
    # One clean host with three deblended pieces (chain/arc), plus field rows.
    n_bg = 12
    ras = [150.0, 150.0 + 1.0 / 3600, 150.0 + 2.0 / 3600, 150.0 + 3.0 / 3600] + [
        150.1 + i * 0.01 for i in range(n_bg)
    ]
    decs = [2.0, 2.0, 2.0, 2.0] + [2.1 + i * 0.01 for i in range(n_bg)]
    n = len(ras)
    df = pd.DataFrame({
        "ra": ras,
        "dec": decs,
        "sn": np.full(n, 50.0),
        "a_arcsec": np.full(n, 0.2),
        "f_f115w_10": np.full(n, 10.0),
        "e_f115w_10": np.full(n, 0.5),
        "f_f150w_10": np.full(n, 12.0),
        "e_f150w_10": np.full(n, 0.5),
        "f_f277w_10": np.full(n, 15.0),
        "e_f277w_10": np.full(n, 0.5),
        "f_f444w_10": np.full(n, 18.0),
        "e_f444w_10": np.full(n, 0.5),
        "flag_piece": [False, True, True, False] + [False] * n_bg,
        "flag_merged": [False, False, False, True] + [False] * n_bg,
        "flag_spike": [False] * n,
    })
    field_dir = tmp_path / "fields" / "f1"
    field_dir.mkdir(parents=True)
    np.save(field_dir / "stamps.npy", np.zeros((n, 4, 4, 3), dtype=np.uint8))
    obj = Objects(t=df, e=np.zeros((n, 0), dtype=np.float32))
    raw = discover.build_axes(cfg, obj)
    assert "chain_score" in raw
    assert np.isfinite(raw["chain_score"][0])
    assert raw["chain_score"][0] > 0.0
    assert not np.isfinite(raw["chain_score"][1])


def test_soft_lane_mask_respects_skip() -> None:
    df = pd.DataFrame({
        "flag_blue": [True, True],
        "flag_edge": [False, True],
    })
    assert compact.soft_lane_mask(df, "blue").tolist() == [True, False]
    assert compact.soft_lane_mask(df, "blue", skip=("blue",)).tolist() == [False, False]


def test_run_l4_skips_empty_stamp_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zero-stamp field must produce an empty patch_ood.npy without crashing."""
    import importlib

    import torch

    monkeypatch.syspath_prepend(
        str(pathlib.Path(__file__).resolve().parents[1] / "colab")
    )
    mod = importlib.import_module("run_l4")

    class TinyViT(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward_features(self, x: torch.Tensor) -> torch.Tensor:
            return torch.ones((x.shape[0], 4, 8), dtype=torch.float32)

    f_empty = tmp_path / "fields" / "empty"
    f_ok = tmp_path / "fields" / "ok"
    f_empty.mkdir(parents=True)
    f_ok.mkdir(parents=True)
    np.save(f_empty / "stamps.npy", np.zeros((0, 32, 32, 3), dtype=np.uint8))
    rng = np.random.default_rng(3)
    np.save(f_ok / "stamps.npy", rng.integers(0, 255, (6, 32, 32, 3), dtype=np.uint8))
    files = [f_empty / "stamps.npy", f_ok / "stamps.npy"]
    tokens, masks = vars(mod)["_extract_tokens"](TinyViT(), files, batch_size=4)
    assert tokens.shape == (6, 4, 8)
    assert masks.shape == (6, 4)
    scores = np.arange(6, dtype=np.float32)
    vars(mod)["_write_field_patch_ood"](
        tmp_path / "out", files, counts=[0, 6], scores=scores
    )
    assert len(np.load(tmp_path / "out" / "empty" / "patch_ood.npy")) == 0
    assert len(np.load(tmp_path / "out" / "ok" / "patch_ood.npy")) == 6


def test_gaia_overflow_tries_second_server_then_suggests_csv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DALOverflowWarning should try the mirror before failing with CSV advice."""
    import pyvo

    seen: list[str] = []
    monkeypatch.setattr(cut, "GAIA_WAITS", ())

    class OverflowTap:
        def __init__(self, url: str, **_kwargs: object) -> None:
            seen.append(url)

        def run_sync(self, _q: str) -> object:
            msg = "truncated"
            raise pyvo.dal.DALOverflowWarning(msg)

    monkeypatch.setattr(pyvo.dal, "TAPService", OverflowTap)
    with pytest.raises(SystemExit, match="local gaia CSV"):
        vars(cut)["_query_gaia"]("SELECT 1", "f1")
    assert len(seen) == len(cut.GAIA_TAP)


def test_load_patch_ood_errors_give_remedy(tmp_path: Path) -> None:
    """Missing or mismatched patch_ood.npy files must tell the user how to recover."""
    cfg = Config(name="t", out=tmp_path, pattern="{field}_{band}.fits")
    for field in ("a", "b"):
        fdir = cfg.out / "fields" / field
        fdir.mkdir(parents=True)
        np.save(fdir / "stamps.npy", np.zeros((2, 4, 4, 3), dtype=np.uint8))
    obj_t = pd.DataFrame({"field": ["a", "a", "b", "b"]})
    np.save(cfg.out / "fields" / "a" / "patch_ood.npy", np.array([1.0, 2.0]))
    with pytest.raises(SystemExit, match=r"run_l4\.py"):
        vars(discover)["_load_patch_ood"](cfg, obj_t)
    # Catch compensating per-field mismatches (3 + 1 == 4 total, wrong per field).
    np.save(cfg.out / "fields" / "a" / "patch_ood.npy", np.array([1.0, 2.0, 3.0]))
    np.save(cfg.out / "fields" / "b" / "patch_ood.npy", np.array([4.0]))
    with pytest.raises(SystemExit, match=r"run_l4\.py"):
        vars(discover)["_load_patch_ood"](cfg, obj_t)
    # Catch field order mismatch even when per-field counts match.
    np.save(cfg.out / "fields" / "a" / "patch_ood.npy", np.array([1.0, 2.0]))
    np.save(cfg.out / "fields" / "b" / "patch_ood.npy", np.array([3.0, 4.0]))
    reordered = pd.DataFrame({"field": ["b", "b", "a", "a"]})
    with pytest.raises(SystemExit, match="field order"):
        vars(discover)["_load_patch_ood"](cfg, reordered)


def test_compact_flag_uncovered_uses_compact_bands_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ignore uncovered extra bands when all compact_bands errors are finite."""
    cfg = Config(name="t", out=tmp_path, pattern="{field}_{band}.fits")
    t = pd.DataFrame({
        "ra": [10.0, 10.001],
        "dec": [20.0, 20.0],
        "sn": [20.0, 20.0],
        "a_arcsec": [0.08, 0.08],
        "f_f770w_25": [np.nan, 10.0],
        "e_f770w_25": [np.nan, 1.0],
    })
    for b in cfg.settings.compact_bands:
        t[f"f_{b}_10"], t[f"f_{b}_25"] = [50.0, 50.0], [100.0, 100.0]
        t[f"e_{b}_10"], t[f"e_{b}_25"] = [1.0, 1.0], [1.5, 1.5]
    t.loc[1, "e_f444w_25"] = np.nan

    def _false(*_a: object, **_kw: object) -> npt.NDArray[np.bool_]:
        return np.zeros(len(t), dtype=bool)

    def _empty(_cfg: Config) -> pd.DataFrame:
        return pd.DataFrame()

    for name in (
        "near_edge",
        "on_line",
        "cold_point",
        "one_band",
        "blue",
        "sharp",
        "one_pair",
        "dark_middle",
        "listed_star",
        "on_spikes",
        "piece",
        "bad_pixel",
        "in_a_row",
    ):
        monkeypatch.setattr(compact, name, _false)
    monkeypatch.setattr(compact, "known_stars", _empty)
    ref_band = cast("Any", SimpleNamespace(roll=0.0))
    empty = pd.DataFrame()
    compact.compact_flags(
        t,
        {cfg.ref_band(): ref_band},
        cfg=cfg,
        objects=empty,
        segments=empty,
        gaia=empty,
        lone=empty,
    )
    assert t["flag_uncovered"].tolist() == [False, True]


def test_graph_anomalies_deduplicates_overlapping_fields() -> None:
    t, idx = _graph_catalog()
    t["field"] = "field_a"
    g_single = axes.graph_anomalies(t, ("f115w", "f444w"))
    dup = t.copy()
    dup["field"] = "field_b"
    # Offset by 0.05 arcsec (< 0.3 arcsec cross-field collapse radius).
    dup["ra"] = dup["ra"] + 0.05 / 3600.0
    both = pd.concat([t, dup], ignore_index=True)
    g_both = axes.graph_anomalies(both, ("f115w", "f444w"))
    assert g_both["lens_graph_score"].iloc[idx["lens"]] == pytest.approx(
        g_single["lens_graph_score"].iloc[idx["lens"]], rel=0.05
    )
    assert g_both["sed_overdensity"].iloc[idx["pc"]] == pytest.approx(
        g_single["sed_overdensity"].iloc[idx["pc"]], rel=0.05
    )
    # M3: a brighter duplicate lacking colours must not replace a full-colour row.
    dup["f_f115w_10"] = np.nan
    dup["f_f444w_10"] = dup["f_f444w_10"] * 1.1
    both_missing = pd.concat([t, dup], ignore_index=True)
    g_miss = axes.graph_anomalies(both_missing, ("f115w", "f444w"))
    assert g_miss["lens_graph_score"].iloc[idx["lens"]] == pytest.approx(
        g_single["lens_graph_score"].iloc[idx["lens"]], rel=0.05
    )


def test_cross_field_dedup_keeps_same_field_sources_separate() -> None:
    # M4: a midpoint blend in field_b must not merge two resolved sources in field_a.
    blend = pd.DataFrame({
        "field": ["a", "a", "b"],
        "ra": [10.0, 10.0 + 0.45 / 3600.0, 10.0 + 0.22 / 3600.0],
        "dec": [0.0, 0.0, 0.0],
        "f_f115w_10": [10.0, 10.0, 10.0],
        "e_f115w_10": [1.0, 1.0, 1.0],
        "f_f444w_10": [20.0, 20.0, 20.0],
        "e_f444w_10": [1.0, 1.0, 1.0],
    })
    xy_b = vars(axes)["_unit_sphere_arcsec"](blend)
    col_b, rf_b = vars(axes)["_colour_matrix"](blend, ("f115w", "f444w"))
    got = vars(axes)["_dedup_cross_field"](blend, xy_b, colours=col_b, red_flux=rf_b)
    assert got is not None
    assert int(got[1][0]) != int(got[1][1])
    # NaN in reddest band stays finite-safe across all graph axes.
    blend.loc[0, "f_f444w_10"] = np.nan
    assert np.isfinite(axes.graph_anomalies(blend, ("f115w", "f444w")).to_numpy()).all()


def test_wave_m12_vshape_and_xd_scoring() -> None:
    # HIGH #4: pure power law f_nu ~ lam^3 with faint SW must NOT invent V-shape.
    bands = ("f115w", "f150w", "f277w", "f444w", "f770w")
    waves = np.array([1.154, 1.501, 2.786, 4.421, 7.639])
    f_pow = 20.0 * (waves / 4.421) ** 3
    df = pd.DataFrame(
        {f"f_{b}_10": [float(f_pow[i])] for i, b in enumerate(bands)}
        | {f"e_{b}_10": [1.0] for b in bands}
    )
    assert np.isnan(axes.sed_invariants(df, bands)["sed_vshape"].iloc[0])

    # MEDIUM #7: XD-GMM scoring must not reward huge measurement errors at a mode mean.
    sc = axes.score_xd_gmm(
        np.zeros((2, 4)),
        np.array([[0.05] * 4, [0.5] * 4]),
        np.array([1.0]),
        np.zeros((1, 4)),
        np.eye(4)[None, :, :] * 0.04,
    )
    assert sc[1] <= sc[0] + 1e-9


def test_wave_m12_lens_crowding_cap() -> None:
    # MEDIUM #11: crowding with 8 random neighbours must not exceed 2x max single pair.
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    dist = np.full(8, 1.5)
    cols = np.vstack([np.array([[0.0]]), np.full((8, 1), 2.0)])
    total, _ = vars(axes)["_pair_lens_score"](
        dist, ang, cols, host=0, nbrs=list(range(1, 9))
    )
    assert total <= 2.0 * axes.LENS_CONTRAST_CAP + 1e-6


def test_wave_m12_spikes_and_compact_fit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from astropy.io import fits

    from jwst_peculiar import check, flags

    star = pd.DataFrame({
        "ra": [RA0],
        "dec": [DEC0],
        "phot_g_mean_mag": [14.0],
        "classprob_dsc_combmod_star": [0.99],
    })
    pts = _offsets([0.0, 2.5], [5.0, 4.33]).assign(half=0.2)
    assert flags.on_spikes(pts, star, roll=(0.0, 30.0)).tolist() == [True, True]

    for b in ("f115w", "f150w", "f277w", "f444w"):
        fits.PrimaryHDU(np.ones((20, 20), np.float32)).writeto(tmp_path / f"a_{b}.fits")
    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
        hdu=0,
        device="cpu",
    )
    assert not any("PA_V3" in p for p in check.report(cfg))
    assert "PA_V3" in capsys.readouterr().out
    check.report(replace(cfg, roll=(15.0,)))
    assert "PA_V3" not in capsys.readouterr().out
    # Zero roll is valid, and short non-ref bands must not crash check.report().
    check.report(replace(cfg, roll=(0.0,)))
    assert "PA_V3" not in capsys.readouterr().out
    (tmp_path / "a_f115w.fits").write_bytes(b"")
    short_problems = check.report(cfg)
    assert any("cut short or empty" in p for p in short_problems)

    rng = np.random.default_rng(5)
    x = np.vstack([rng.normal(0.0, 0.2, (100, 3)), np.array([[20.0, 20.0, 20.0]])])
    gmm = compact.fit(x, seed=0)
    r = compact.rarity(gmm, x, np.full_like(x, 0.05))
    assert float(r[-1]) > float(np.max(r[:-1])) + 50.0


def test_wave_m12_init_and_nan_stamps(tmp_path: Path) -> None:
    assert band_wavelength("f814w") is None
    assert not is_miri("f814w")
    assert band_wavelength("f1130w") is not None
    assert is_miri("f1130w")
    fld = tmp_path / "m"
    fld.mkdir()
    for b in ("f115w", "f150w", "f300m", "f356w", "f814w"):
        (fld / f"x_{b}.fits").touch()
    keys = guess(fld, all_bands=True)
    assert keys["detect"] == "f356w"
    assert "f814w" not in cast("list[str]", keys["bands"])

    miri_fld = tmp_path / "miri"
    miri_fld.mkdir()
    for b in ("f182m", "f210m", "f444w", "f560w", "f770w"):
        (miri_fld / f"y_{b}.fits").touch()
    m_keys = guess(miri_fld, all_bands=True)
    assert m_keys["colour"] == ["f444w", "f210m", "f182m"]

    ms_fld = tmp_path / "megascience"
    ms_fld.mkdir()
    for b in ("f070w", "f090w", "f140m", "f300m", "f410m"):
        (ms_fld / f"z_{b}.fits").touch()
    assert guess(ms_fld, all_bands=True)["detect"] == "f300m"

    img = np.ones((120, 120), np.float32) * 5.0
    img[60, 60] = np.nan
    holed = _band(img)
    _, ok = cut.stamps(
        pd.DataFrame({"ra": [RA0], "dec": [DEC0], "half": [0.6]}), [holed, holed, holed]
    )
    assert ok.tolist() == [True]


def test_wave_m13_cut_config_stamp_and_miri_anchor(tmp_path: Path) -> None:
    """Verify cut_config.json checks (skip allowed) and MIRI anchor exclusion."""
    from jwst_peculiar.config import Settings

    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=str(tmp_path / "{field}_{band}.fits"),
        fields=("a",),
    )
    (cfg.out / "fields" / "a").mkdir(parents=True)
    vars(cut)["_prepare_cut_dir"](cfg)
    # Before any field finishes cutting, changing gaia/detect must still be allowed.
    vars(cut)["_check_stale_tiles"](replace(cfg, gaia=False), ["a"])
    (cfg.out / "fields" / "a" / "stamps.npy").write_bytes(b"")
    # Changing skip only affects ranking, so cut must still allow it.
    skip_cfg = replace(cfg, settings=Settings(skip=("blue",)))
    vars(cut)["_check_stale_tiles"](skip_cfg, ["a"])
    # Changing detect or roll must refuse without --redo and succeed with redo=True.
    diff_cfg = replace(cfg, detect="chi2")
    with pytest.raises(SystemExit, match="detect"):
        vars(cut)["_check_stale_tiles"](diff_cfg, ["a"])
    with pytest.raises(SystemExit, match="roll"):
        vars(cut)["_check_stale_tiles"](replace(cfg, roll=(30.0,)), ["a"])
    vars(cut)["_check_stale_tiles"](diff_cfg, ["a"], redo=True)
    # --redo with unchanged config and narrowed fields marks only expected fields.
    (cfg.out / "fields" / "b").mkdir()
    vars(cut)["_pending_fields"](cfg, ["a"], ["stamps.npy"], redo=True)
    assert (cfg.out / "fields" / "a" / REDO_MARKER).exists()
    assert not (cfg.out / "fields" / "b" / REDO_MARKER).exists()
    # --redo with a changed config and narrowed fields marks all cut folders.
    vars(cut)["_pending_fields"](diff_cfg, ["a"], ["stamps.npy"], redo=True)
    assert (cfg.out / "fields" / "b" / REDO_MARKER).exists()
    # Plain cut on an older unstamped run with finished fields leaves it unstamped.
    (cfg.out / cut.CUT_STAMP).unlink()
    vars(cut)["_prepare_cut_dir"](diff_cfg, redo=False)
    assert not (cfg.out / cut.CUT_STAMP).exists()
    vars(cut)["_prepare_cut_dir"](diff_cfg, redo=True)
    assert (cfg.out / cut.CUT_STAMP).exists()
    # Corrupt cut_config.json raises a clean SystemExit instead of raw JSONDecodeError.
    (cfg.out / cut.CUT_STAMP).write_text("{bad", encoding="utf-8")
    with pytest.raises(SystemExit, match=cut.CUT_STAMP):
        vars(cut)["_check_stale_tiles"](cfg, ["a"])


def test_wave_m13_miri_anchor_excluded() -> None:
    """Ignore MIRI broad bands when bracketing NIRCam medium bands."""
    flux = np.array([[1.0, 10.0, 1.0]], dtype=float)
    err = np.full_like(flux, 0.1)
    waves = np.array([4.421, 4.624, 5.635], dtype=float)
    mb_exc = vars(axes)["_sed_mb_excess"](
        flux, err, waves=waves, names=("f444w", "f460m", "f560w")
    )
    assert float(mb_exc[0]) == 0.0


def test_wave_m28_chi2_resampling_and_miri_grid() -> None:
    """Verify Audit S M1 fine-band chi2 RMS and M2 native-grid MIRI detection."""

    def _wcs(scale_arcsec: float, crpix: float = 1.0) -> SkyWcs:
        w = WCS(naxis=2)
        w.wcs.crpix = [crpix, crpix]
        w.wcs.crval = [150.0, 2.0]
        w.wcs.cdelt = [-scale_arcsec / 3600.0, scale_arcsec / 3600.0]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        return w

    rng = np.random.default_rng(28)
    # Offset crpix=1.5 so bilinear resampling averages 4 fine pixels per ref pixel.
    fine = rng.normal(0.0, 1.0, (256, 256)).astype(np.float32)
    ref_d = rng.normal(0.0, 1.0, (128, 128)).astype(np.float32)
    b_fine = Band(fine, fine, np.ones_like(fine), _wcs(0.02, crpix=1.5), 0.02, None)
    b_ref = Band(ref_d, ref_d, np.ones_like(ref_d), _wcs(0.04), 0.04, None)
    aligned, rms = vars(cut)["_align_to_ref"](b_fine, b_ref)
    assert float(np.nanstd((aligned / rms)[4:-4, 4:-4])) > 0.85

    # One NIRCam source + one compact 2x2 S/N~10 MIRI-only source on 110 mas grid,
    # zero noise detections, and every returned label exists in segmap.
    ref_s = ref_d.copy()
    ref_s[60:68, 60:68] += 12.0
    miri_d = rng.normal(0.0, 1.0, (48, 48)).astype(np.float32)
    miri_d[12:14, 12:14] += 5.0
    cat, seg = detect_chi2(
        {
            "f444w": Band(ref_s, ref_s, np.ones_like(ref_s), _wcs(0.04), 0.04, None),
            "f770w": Band(miri_d, miri_d, np.ones_like(miri_d), _wcs(0.11), 0.11, None),
            # Uncovered 1x1 coarser MIRI band must not hide f770w detections.
            "f1800w": Band(
                np.full((1, 1), np.nan, np.float32),
                np.full((1, 1), np.nan, np.float32),
                np.ones((1, 1), np.float32),
                _wcs(0.12),
                0.12,
                None,
            ),
        },
        "f444w",
    )
    assert len(cat) == 2
    assert set(cat["label"].astype(int)).issubset(set(np.unique(seg).tolist()))


def test_wave_m28_union_miri_rejects_overlap() -> None:
    """Reject MIRI ring/blend segments whose footprint overlaps a base segment."""
    w = WCS(naxis=2)
    w.wcs.crpix = [1.0, 1.0]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.cdelt = [-0.04 / 3600.0, 0.04 / 3600.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    zeros = np.zeros((16, 16), np.float32)
    b_ref = Band(zeros, zeros, np.ones_like(zeros), w, 0.04, None)
    base_map = np.zeros((16, 16), np.int32)
    base_map[4:12, 4:12] = 1
    base_map[7:9, 7:9] = 0
    b_xy = w.all_pix2world(5.0, 5.0, 0)
    e_xy = w.all_pix2world(7.5, 7.5, 0)
    base_t = pd.DataFrame({
        "label": [1],
        "parent": [1],
        "sn": [20.0],
        "ra": [float(b_xy[0])],
        "dec": [float(b_xy[1])],
    })
    extra_t = pd.DataFrame({
        "label": [1],
        "parent": [1],
        "sn": [25.0],
        "ra": [float(e_xy[0])],
        "dec": [float(e_xy[1])],
    })
    union = vars(cut)["_union_miri"]
    shifted = np.pad(base_map[1:, :], ((0, 1), (0, 0)))
    assert len(union((base_t, base_map), (extra_t, shifted), b_ref)[0]) == 1
    # Sub-threshold base noise must not suppress a bright overlapping MIRI source,
    # while a fully covered ring still drops cleanly via the post-mask orphan guard.
    faint_t = base_t.assign(sn=[3.0])
    assert len(union((faint_t, base_map), (extra_t, shifted), b_ref)[0]) == 2
    assert len(union((faint_t, base_map), (extra_t, base_map.copy()), b_ref)[0]) == 1
    # A solid faint base segment directly under a bright MIRI centre is replaced.
    base_map[7:9, 7:9] = 1
    assert union((faint_t, base_map), (extra_t, base_map.copy()), b_ref)[0][
        "sn"
    ].tolist() == [25.0]


def test_wave_m28_known_siblings_and_sed_impute(tmp_path: Path) -> None:
    """Verify Audit S M3 known sibling masking and M4 partial-band SED imputation."""
    from jwst_peculiar import rank
    from jwst_peculiar.verdicts import save_verdict

    save_verdict(tmp_path, "a:1", "known")
    t = pd.DataFrame({
        "id": ["a:1", "b:7", "a:2", "big:9"],
        "field": ["a", "b", "a", "big"],
        "ra": [150.0, 150.0 + 0.1 / 3600.0, 150.02, 150.0 + 5.0 / 3600.0],
        "dec": [2.0, 2.0, 2.0, 2.0],
        "half": [1.2, 1.2, 1.2, 10.0],
    })
    cfg = Config(name="t", out=tmp_path, pattern="d/{field}_{band}.fits")
    obj = rank.Objects(t, np.zeros((4, 2), np.float32))
    # a:1 masks overlapping sibling b:7, but does not hide big:9 at 5" away.
    assert rank.ranked(cfg, obj, np.array([10.0, 9.0, 5.0, 8.0]), n=4) == [3, 2]
    assert vars(compact)["_known_ids"](tmp_path, t) == {"a:1", "b:7"}

    sed = np.array([
        [1.0, np.nan, np.nan],
        [3.0, 5.0, np.nan],
        [np.nan, np.nan, np.nan],
        [9.0, 9.0, np.nan],
    ])
    out = vars(discover)["_impute_pool_sed"](sed, np.array([True, True, True, False]))
    assert out is not None
    assert out.shape == (4, 2)
    assert float(out[0, 1]) == pytest.approx(5.0)
    assert np.isnan(out[2]).all()
    assert np.isnan(out[3]).all()


def test_wave_m36_affine_align() -> None:
    """Verify affine alignment matches map_coordinates on a rotated non-square WCS."""
    from astropy.wcs import WCS
    from scipy.ndimage import map_coordinates

    w_ref, w_sub = WCS(naxis=2), WCS(naxis=2)
    w_ref.wcs.crpix, w_ref.wcs.crval = [11.0, 8.0], [150.0, 2.0]
    w_ref.wcs.cd = [[-0.04 / 3600.0, 0.005 / 3600.0], [0.005 / 3600.0, 0.04 / 3600.0]]
    w_ref.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w_sub.wcs.crpix, w_sub.wcs.crval = [22.0, 16.0], [150.0, 2.0]
    w_sub.wcs.cdelt = [-0.02 / 3600.0, 0.02 / 3600.0]
    w_sub.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    img_sub = np.random.default_rng(7).normal(size=(36, 44)).astype(np.float32)
    z_ref = np.zeros((15, 22), np.float32)
    b_ref = cut.Band(z_ref, z_ref, np.ones_like(z_ref), w_ref, 0.04, None)
    b_sub = cut.Band(img_sub, img_sub, np.ones_like(img_sub), w_sub, 0.02, None)
    got, _ = vars(cut)["_align_to_ref"](b_sub, b_ref, need_rms=False)
    cx, cy = (
        np.asarray(v, float)
        for v in w_sub.world_to_pixel(w_ref.pixel_to_world([0, 21, 0], [0, 0, 14]))
    )
    gy, gx = np.mgrid[:15, :22]
    assert np.allclose(
        got,
        map_coordinates(
            img_sub,
            [
                cy[0] + (gx / 21.0) * (cy[1] - cy[0]) + (gy / 14.0) * (cy[2] - cy[0]),
                cx[0] + (gx / 21.0) * (cx[1] - cx[0]) + (gy / 14.0) * (cx[2] - cx[0]),
            ],
            order=1,
            cval=np.nan,
        ),
        atol=1e-5,
        equal_nan=True,
    )


def test_wave_m36_compact_fit_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compact.fit steps up reg_covar on covariance ValueError."""
    from sklearn.mixture import GaussianMixture

    orig_fit = GaussianMixture.fit
    seen_reg: list[float] = []

    def _flaky_fit(self: object, x: object, y: object = None) -> object:
        seen_reg.append(float(cast("Any", self).reg_covar))
        if len(seen_reg) == 1:
            msg = "ill-defined empirical covariance"
            raise ValueError(msg)
        return cast("Any", orig_fit)(self, x, y)

    monkeypatch.setattr(GaussianMixture, "fit", _flaky_fit)
    mix = compact.fit(np.random.default_rng(0).normal(size=(30, 5)), seed=0)
    assert seen_reg == [1e-6, 1e-4]
    assert mix.means_.shape[1] == 5


def test_wave_m36_tiled_gaia_and_empty_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify tiled Gaia truncation fallback and stale-file cleanup on EMPTY."""
    from jwst_peculiar.config import EMPTY

    cfg = Config(
        name="t",
        out=tmp_path / "run",
        pattern=f"{tmp_path.as_posix()}/{{field}}_{{band}}.fits",
        gaia=True,
    )
    (tmp_path / "m_f277w.fits").write_bytes(b"")
    seen_queries: list[str] = []

    def _fake_cone(*_a: object) -> str:
        return "CIRCLE('ICRS', 150, 2, 0.5)"

    def _fake_query(_q: str, who: str) -> pd.DataFrame:
        seen_queries.append(who)
        if who == "m":
            msg = "truncated"
            raise vars(cut)["_GaiaTruncated"](msg)
        return pd.DataFrame({
            "ra": [150.0],
            "dec": [2.0],
            "phot_g_mean_mag": [18.0],
            "classprob_dsc_combmod_star": [0.99],
        })

    monkeypatch.setattr(cut, "_mosaic_cone", _fake_cone)
    monkeypatch.setattr(cut, "_query_gaia", _fake_query)
    vars(cut)["_prefetch_gaia"](cfg, [("m~0-0", False), ("m~0-1", False)])
    assert (cfg.out / "gaia" / "m.truncated").is_file()
    vars(cut)["_prefetch_gaia"](cfg, [("m~0-0", False), ("m~0-1", False)])
    assert (
        len(cut.gaia_stars(cfg, "m~0-0", pd.DataFrame({"ra": [150.0], "dec": [2.0]})))
        == 1
    )
    assert seen_queries == ["m", "m~0-0"]
    assert (cfg.out / "gaia" / "m~0-0.csv").is_file()

    tile_dir = cfg.out / "fields" / "m~0-0"
    tile_dir.mkdir(parents=True)
    stale_names = ("stamps.npy", "objects.csv", "compact.csv", "embeddings.npy")
    for fname in stale_names:
        (tile_dir / fname).write_bytes(b"stale")

    def _no_data(*_a: object, **_k: object) -> object:
        msg = "empty"
        raise cut.NoData(msg)

    monkeypatch.setattr(cut, "measure", _no_data)
    cut.cut_field(cfg, "m~0-0", redo=True)
    assert (tile_dir / EMPTY).is_file()
    assert not any((tile_dir / fname).exists() for fname in stale_names)
