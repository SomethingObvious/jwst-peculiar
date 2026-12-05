from __future__ import annotations

import math
from typing import TYPE_CHECKING

from astropy.wcs import WCS
import numpy as np
import pandas as pd
import pytest
import yaml

from jwst_peculiar import axes, compact, cut
from jwst_peculiar.config import (
    BAND_PIVOT_UM,
    COMPACT_TESTS,
    COMPACT_VERSION,
    Config,
    band_wavelength,
    is_medium_band,
    is_miri,
    read_config,
    sort_bands,
)
from jwst_peculiar.cut import Band, detect, detect_chi2
from jwst_peculiar.flags import aperture_edge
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
    assert band_wavelength("f770w") == pytest.approx(7.7)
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


def test_aperture_edge_checks_aperture_not_stamp_corners() -> None:
    img = np.ones((120, 120), np.float32)
    # Blank out only the top-left corner and the left border strip.
    img[:15, :15] = np.nan
    img[:, :10] = 0.0
    b = _band(img)
    # A centre at (30, 30) has a clean radius-5 aperture even if the stamp corner
    # hits NaN.
    assert not aperture_edge(b, 30.0, 30.0, 5.0)
    # The centre at (11, 60) overlaps the zero border strip inside radius 5.
    assert aperture_edge(b, 11.0, 60.0, 5.0)
    got = aperture_edge(
        b, np.array([30.0, 11.0, 60.0]), np.array([30.0, 60.0, 60.0]), 5.0
    )
    assert got.tolist() == [False, True, False]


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


def test_chromatic_structure_catches_dual_agn_binary_and_knot() -> None:
    shape = (200, 200)
    rng = np.random.default_rng(11)
    sw_img = rng.normal(0.0, 1.0, shape).astype(np.float32)
    lw_img = rng.normal(0.0, 1.0, shape).astype(np.float32)
    # Source 0 is a normal co-centred symmetric galaxy at (45, 50).
    sw_img += _gauss(shape, (45, 50), sigma=2.5, amp=40.0)
    lw_img += _gauss(shape, (45, 50), sigma=2.5, amp=40.0)
    # Source 1 is an offset dual AGN at (100, 50) whose SW core is shifted 5 px
    # (0.15") from the LW core.
    sw_img += _gauss(shape, (105, 50), sigma=1.5, amp=60.0)
    lw_img += _gauss(shape, (100, 50), sigma=1.5, amp=60.0)
    # Source 2 is a sub-arcsec SW binary at (155, 50) with two peaks 6 px (0.18")
    # apart inside the LW core.
    sw_img += _gauss(shape, (152, 50), sigma=1.2, amp=50.0)
    sw_img += _gauss(shape, (158, 50), sigma=1.2, amp=50.0)
    lw_img += _gauss(shape, (155, 50), sigma=3.0, amp=60.0)
    # Source 3 is a galaxy at (100, 140) with an off-nuclear knot 9 px away.
    sw_img += _gauss(shape, (100, 140), sigma=4.0, amp=40.0)
    sw_img += _gauss(shape, (109, 140), sigma=1.2, amp=25.0)
    lw_img += _gauss(shape, (100, 140), sigma=4.0, amp=40.0)
    bands = {"f115w": _band(sw_img), "f444w": _band(lw_img)}
    xs, ys = np.array([45.0, 102.0, 155.0, 100.0]), np.array([50.0, 50.0, 50.0, 140.0])
    ra, dec = bands["f115w"].wcs.pixel_to_world_values(xs, ys)
    t = pd.DataFrame({"ra": ra, "dec": dec, "a_arcsec": [0.2, 0.2, 0.25, 0.3]})
    res = axes.chromatic_structure(t, bands, ("f115w", "f444w"))
    assert res["chrom_shift"].iloc[1] > 10.0
    assert res["chrom_shift"].iloc[1] > res["chrom_shift"].iloc[0] * 5.0
    assert res["sw_subpeaks"].iloc[2] >= 2
    assert res["sw_subpeaks"].iloc[0] == 0
    assert res["resid_snr"].iloc[3] > 12.0
    assert res["resid_snr"].iloc[3] > res["resid_snr"].iloc[0] * 3.0


def test_lsb_detects_udg_missed_by_standard_detection() -> None:
    shape = (256, 256)
    rng = np.random.default_rng(19)
    # This 0.75-sigma UDG (sigma=20 px) stays under 1.5-sigma single-pixel
    # detection.
    udg_band = _band(
        rng.normal(0.0, 1.0, shape).astype(np.float32)
        + _gauss(shape, (128, 128), sigma=20.0, amp=0.75)
    )
    with pytest.raises(cut.NoData):
        detect(udg_band)
    found = axes.detect_lsb(udg_band, mesh=256)
    assert len(found) >= 1
    assert math.hypot(found["x"].iloc[0] - 128.0, found["y"].iloc[0] - 128.0) < 12.0


def test_lsb_features_separate_jellyfish_tail_and_concentric_ring() -> None:
    rng = np.random.default_rng(20)
    img = rng.normal(0.0, 1.0, (240, 360)).astype(np.float32)
    yy, xx = np.mgrid[:240, :360]
    img += _gauss((240, 360), (60, 120), sigma=4.0, amp=25.0)
    img += _gauss((240, 360), (180, 120), sigma=4.0, amp=25.0)
    tail = (xx > 188) & (xx < 208) & (np.abs(yy - 120) < 5)
    img += np.where(tail, 3.0, 0.0).astype(np.float32)
    img += _gauss((240, 360), (300, 120), sigma=3.0, amp=25.0)
    r_ring = np.hypot(xx - 300.0, yy - 120.0)
    img += (4.0 * np.exp(-((r_ring - 14.0) ** 2) / (2.0 * 1.5**2))).astype(np.float32)
    b = _band(img)
    ra, dec = b.wcs.pixel_to_world_values([60.0, 180.0, 300.0], [120.0, 120.0, 120.0])
    t = pd.DataFrame({"ra": ra, "dec": dec, "a_arcsec": [0.2, 0.2, 0.2]})
    feat = axes.lsb_features(b, t, mesh=256)
    assert feat["lsb_dipole"].iloc[1] > 8.0
    assert feat["lsb_dipole"].iloc[1] > feat["lsb_dipole"].iloc[0] * 3.0
    assert feat["lsb_dipole"].iloc[1] > feat["lsb_dipole"].iloc[2] * 3.0
    assert feat["lsb_ring_power"].iloc[2] > 10.0
    assert feat["lsb_ring_power"].iloc[2] > feat["lsb_ring_power"].iloc[0] * 3.0
    assert feat["lsb_ring_power"].iloc[2] > feat["lsb_ring_power"].iloc[1] * 3.0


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


def test_epoch_diff_separates_transient_mover_and_single_frame_cr() -> None:
    shape = (120, 120)
    rng = np.random.default_rng(29)
    err = np.ones(shape, float)
    a = rng.normal(0.0, 1.0, shape)
    b = rng.normal(0.0, 1.0, shape)
    # Place a stationary source at (30, 30) in both halves.
    stat = _gauss(shape, (30, 30), sigma=1.5, amp=25.0)
    a += stat
    b += stat
    # Add an SN transient at (90, 30) in epoch B only.
    b += _gauss(shape, (90, 30), sigma=1.5, amp=20.0)
    # Add a moving brown dwarf shifting 4 px between (30, 90) and (34, 90) with
    # midpoint (32, 90).
    a += _gauss(shape, (30, 90), sigma=1.5, amp=25.0)
    b += _gauss(shape, (34, 90), sigma=1.5, amp=25.0)
    # Place a single-frame CR or snowball at (90, 90) in epoch B only.
    b[90, 90] += 80.0
    diff = axes.epoch_diff(a, err, b, err, psf_sigma=1.5)
    # The SN produces a strong transient_snr peak.
    assert diff["transient_snr"][30, 90] > 30.0
    # A moving brown dwarf peaks strongly in dipole_snr at its midpoint (32, 90).
    assert diff["dipole_snr"][90, 32] > 30.0
    assert abs(diff["transient_snr"][90, 32]) < 5.0
    # The stationary source has high split_consistency, whereas the single-frame
    # CR is near zero.
    assert diff["split_consistency"][30, 30] > 0.9
    assert diff["split_consistency"][90, 90] < 0.2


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
    t.to_csv(fld / compact.LIST, index=False)
    (fld / "stamps.npy").write_bytes(b"")
    cfg_file = root / "survey.yaml"
    cfg_file.write_text(
        f"name: {root.name}\nout: {root.as_posix()}\n"
        "pattern: d/{field}_{band}.fits\nfields: [f1]\n",
        encoding="utf-8",
    )
    return read_config(cfg_file), cfg_file


def _fake_stamps(
    _cfg: Config, top: pd.DataFrame, _draw: object = None
) -> npt.NDArray[np.uint8]:
    return np.zeros((len(top), 2 * compact.TILE, 2 * compact.TILE, 3), np.uint8)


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
    assert blue_lane.is_file()
    assert pd.read_csv(blue_lane)["label"].tolist() == [1]
