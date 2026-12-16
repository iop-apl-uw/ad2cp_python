# -*- python-fmt -*-

## Copyright (c) 2024  University of Washington.
##
## Redistribution and use in source and binary forms, with or without
## modification, are permitted provided that the following conditions are met:
##
## 1. Redistributions of source code must retain the above copyright notice, this
##    list of conditions and the following disclaimer.
##
## 2. Redistributions in binary form must reproduce the above copyright notice,
##    this list of conditions and the following disclaimer in the documentation
##    and/or other materials provided with the distribution.
##
## 3. Neither the name of the University of Washington nor the names of its
##    contributors may be used to endorse or promote products derived from this
##    software without specific prior written permission.
##
## THIS SOFTWARE IS PROVIDED BY THE UNIVERSITY OF WASHINGTON AND CONTRIBUTORS “AS
## IS” AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
## IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
## DISCLAIMED. IN NO EVENT SHALL THE UNIVERSITY OF WASHINGTON OR CONTRIBUTORS BE
## LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
## CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
## GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
## HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
## LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
## OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import pathlib
import shutil
from typing import Literal

import h5py
import netCDF4
import numpy as np
import pytest

import ADCPUtils
import SGADCP

downward_dir = "testdata/downward"
upward_dir = "testdata/upward"
cmd_lines = [["--verbose", "--mission_dir", downward_dir], ["--verbose", "--mission_dir", upward_dir]]


@pytest.mark.parametrize("cmd_line", cmd_lines)
def test_downward(caplog: pytest.LogCaptureFixture, cmd_line: list[str]):
    result = SGADCP.main(cmd_line)
    assert result == 0
    for record in caplog.records:
        assert record.levelname not in ["CRITICAL", "ERROR", "WARNING"]


def _single_dive_mission(tmp_path: pathlib.Path) -> pathlib.Path:
    """Copies one real dive netCDF into a fresh mission dir, for fast single-dive runs."""
    mission_dir = tmp_path / "mission"
    mission_dir.mkdir()
    shutil.copy("testdata/downward/p2650001.nc", mission_dir / "p2650001.nc")
    return mission_dir


def test_main_explicit_ncf_files_list(tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)
    result = SGADCP.main(["--mission_dir", str(mission_dir), "p2650001.nc"])
    assert result == 0


def test_main_open_netcdf_file_returns_none_skips_file(tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)
    (mission_dir / "p2650099.nc").write_text("not a real netcdf file")
    result = SGADCP.main(["--mission_dir", str(mission_dir)])
    # The corrupt file is skipped (open_netcdf_file returns None); the other
    # real dive still processes successfully.
    assert result == 0


def test_main_unknown_calling_module_returns_1(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(SGADCP.ADCPOpts, "ADCPOptions", lambda *_a, **_k: None)
    assert SGADCP.main(["--mission_dir", "unused"]) == 1


def test_main_check_versions_failure_returns_1(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)
    monkeypatch.setattr(SGADCP.ADCPUtils, "check_versions", lambda: 1)
    assert SGADCP.main(["--mission_dir", str(mission_dir)]) == 1


def test_main_bad_config_returns_1(tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)
    bad_cfg = tmp_path / "bad.yml"
    bad_cfg.write_text("params:\n  bogus_key: 1\n")
    assert SGADCP.main(["--mission_dir", str(mission_dir), "--adcp_config_file", str(bad_cfg)]) == 1


def test_main_no_matching_ncf_files_returns_1(tmp_path: pathlib.Path):
    empty_mission_dir = tmp_path / "empty_mission"
    empty_mission_dir.mkdir()
    assert SGADCP.main(["--mission_dir", str(empty_mission_dir)]) == 1


@pytest.mark.parametrize(
    "target,side_effect,expect_log",
    [
        ("ADCPFiles", "ADCPReadSGNCFGlider", "skipping"),
        ("ADCPRealtime", "TransformToInstrument", "Problem transforming compass data"),
        ("ADCP", "CleanADCP", "Problem cleaning realtime adcp data"),
        ("ADCP", "Inverse", "Problem performing inverse calculation"),
    ],
    ids=["read_sgncf_raises", "transform_raises", "clean_adcp_raises", "inverse_raises"],
)
def test_main_collaborator_exception_skips_dive_returns_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, target: str, side_effect: str, expect_log: str
):
    mission_dir = _single_dive_mission(tmp_path)

    def _raise(*_args: object, **_kwargs: object) -> None:
        raise ValueError("boom")

    monkeypatch.setattr(getattr(SGADCP, target), side_effect, _raise)
    result = SGADCP.main(["--mission_dir", str(mission_dir)])
    # Only dive in the mission fails, so no dives are processed at all.
    assert result == 1


def test_main_read_sgncf_keyerror_skips_dive_returns_1(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)

    def _raise(*_args: object, **_kwargs: object) -> None:
        raise KeyError("some_var")

    monkeypatch.setattr(SGADCP.ADCPFiles, "ADCPReadSGNCFGlider", _raise)
    assert SGADCP.main(["--mission_dir", str(mission_dir)]) == 1


def test_main_clean_adcp_returns_none_skips_dive_returns_1(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)
    monkeypatch.setattr(SGADCP.ADCP, "CleanADCP", lambda *_a, **_k: None)
    assert SGADCP.main(["--mission_dir", str(mission_dir)]) == 1


def test_main_too_few_ensembles_skips_dive_returns_1(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)
    monkeypatch.setattr(SGADCP.ADCP, "enough_for_inverse", lambda *_a, **_k: False)

    def _no_inverse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the inverse ran")

    monkeypatch.setattr(SGADCP.ADCP, "Inverse", _no_inverse)
    assert SGADCP.main(["--mission_dir", str(mission_dir)]) == 1


def test_main_include_glider_vars_writes_glider_vars(tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)
    result = SGADCP.main(["--mission_dir", str(mission_dir), "--include_glider_vars"])
    assert result == 0
    (output_nc,) = mission_dir.glob("*-adcp-realtime.nc")
    with netCDF4.Dataset(output_nc) as ds:
        assert "glider_longitude" in ds.variables


def test_main_save_details_writes_hdf5_sidecar(tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)
    result = SGADCP.main(["--mission_dir", str(mission_dir), "--save_details"])
    assert result == 0
    assert (mission_dir / "p2650001.hdf5").exists()


def test_main_save_details_without_inverse_tmp_logs_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
):
    # Inverse handing back no intermediates: the .hdf5 is still written, without the inverse_tmp group
    real_inverse = SGADCP.ADCP.Inverse

    def _no_tmp(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        D, profile, variables_for_plot, _ = real_inverse(*args, **kwargs)
        return D, profile, variables_for_plot, None

    monkeypatch.setattr(SGADCP.ADCP, "Inverse", _no_tmp)
    mission_dir = _single_dive_mission(tmp_path)
    result = SGADCP.main(["--mission_dir", str(mission_dir), "--save_details"])
    assert result == 0
    hdf5 = mission_dir / "p2650001.hdf5"
    assert hdf5.exists()
    with h5py.File(hdf5) as hdf:
        assert "inverse_tmp" not in hdf
        assert "profile" in hdf
    assert "inverse_tmp not written" in caplog.text


def test_main_output_open_failure_returns_1(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)
    original_open = ADCPUtils.open_netcdf_file

    def _fail_on_write(
        ncf_name: pathlib.Path,
        mode: Literal["r", "w", "r+", "a", "x", "rs", "ws", "r+s", "as"] = "r",
        mask_results: bool = False,
    ) -> netCDF4.Dataset | None:
        if "w" in mode:
            return None
        return original_open(ncf_name, mode, mask_results)

    monkeypatch.setattr(SGADCP.ADCPUtils, "open_netcdf_file", _fail_on_write)
    assert SGADCP.main(["--mission_dir", str(mission_dir)]) == 1


def test_main_create_ncvars_exception_returns_1(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)

    def _raise(*_args: object, **_kwargs: object) -> None:
        raise ValueError("boom")

    monkeypatch.setattr(SGADCP.ADCPUtils, "CreateNCVars", _raise)
    assert SGADCP.main(["--mission_dir", str(mission_dir)]) == 1


def test_main_write_params_weights_exception_returns_1(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)

    def _raise(*_args: object, **_kwargs: object) -> None:
        raise ValueError("boom")

    monkeypatch.setattr(SGADCP.ADCPUtils, "WriteParamsWeights", _raise)
    assert SGADCP.main(["--mission_dir", str(mission_dir)]) == 1


def test_main_global_attr_exception_returns_1(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)
    monkeypatch.setattr(SGADCP.ADCPConfig, "LoadGlobalMeta", lambda *_a, **_k: {})
    assert SGADCP.main(["--mission_dir", str(mission_dir)]) == 1


def test_main_writes_east_and_north_and_the_glider_vars_from_the_right_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    # Regression: u (the real part, east) went into the north variables and v into the east ones, and every
    # glider variable held the glider's time
    mission_dir = _single_dive_mission(tmp_path)
    seen = {}
    real_read, real_inverse = SGADCP.ADCPFiles.ADCPReadSGNCFGlider, SGADCP.ADCP.Inverse

    def _read(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        glider, gps = real_read(*args, **kwargs)
        seen["glider"] = glider
        return glider, gps

    def _inverse(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        D, profile, variables_for_plot, inverse_tmp = real_inverse(*args, **kwargs)
        seen["profile"] = profile
        return D, profile, variables_for_plot, inverse_tmp

    monkeypatch.setattr(SGADCP.ADCPFiles, "ADCPReadSGNCFGlider", _read)
    monkeypatch.setattr(SGADCP.ADCP, "Inverse", _inverse)
    assert SGADCP.main(["--mission_dir", str(mission_dir), "--include_glider_vars"]) == 0
    (output_nc,) = mission_dir.glob("*-adcp-realtime.nc")
    profile, glider = seen["profile"], seen["glider"]
    with netCDF4.Dataset(output_nc) as ds:
        n = ds.dimensions["ad2cp_inv_profile_point"].size
        for nc_name, expected in (
            ("ad2cp_inv_profile_uocn", profile.UVocn.real),
            ("ad2cp_inv_profile_vocn", profile.UVocn.imag),
            ("ad2cp_inv_profile_uttw_solution", profile.UVttw_solution.real),
            ("ad2cp_inv_profile_vttw_solution", profile.UVttw_solution.imag),
            ("ad2cp_inv_profile_uttw_model", profile.UVttw_model.real),
            ("ad2cp_inv_profile_vttw_model", profile.UVttw_model.imag),
        ):
            got = ds.variables[nc_name][:].filled(np.nan)
            # Written to var_meta's 3 decimal places; u and v differ by far more
            np.testing.assert_allclose(got, expected[:n, :], rtol=0, atol=5.1e-4, equal_nan=True, err_msg=nc_name)
        # With var_meta's decimal places, stored as float32 (rtol)
        for nc_name, expected, decimals in (
            ("ctd_time", glider.ctd_time, 0),
            ("ctd_depth", glider.ctd_depth, 2),
            ("T", glider.temperature, 3),
            ("S", glider.salinity, 3),
            ("glider_longitude", glider.longitude, 4),
            ("glider_latitude", glider.latitude, 4),
        ):
            got = ds.variables[nc_name][:].filled(np.nan)
            atol = 0.51 * 10.0**-decimals
            np.testing.assert_allclose(got, expected, rtol=1e-6, atol=atol, equal_nan=True, err_msg=nc_name)


def _raw_dive_mission(tmp_path: pathlib.Path) -> pathlib.Path:
    """One dive with its raw files (sc0005a/b) in the mission dir, which is also the raw dir."""
    mission_dir = tmp_path / "mission"
    mission_dir.mkdir()
    shutil.copy("testdata/downward/p2650005.nc", mission_dir / "p2650005.nc")
    for half in ("sc0005a", "sc0005b"):
        shutil.copytree(f"testdata/downward/{half}", mission_dir / half)
    return mission_dir


def _raw_args(mission_dir: pathlib.Path, process: str = "both") -> list[str]:
    return ["--mission_dir", str(mission_dir), "--adcp_raw_dir", str(mission_dir), "--process", process]


def _check_2026b_outputs(ds: netCDF4.Dataset) -> None:
    n_profiles = ds.dimensions["ad2cp_inv_profile"].size
    n_depths = ds.dimensions["ad2cp_inv_profile_point"].size
    for name in ("shear_x", "shear_y", "shear_z", "uh_x", "uh_y", "w", "pitch", "amplitude"):
        assert ds.variables[f"ad2cp_inv_profile_{name}"].shape == (n_depths, n_profiles)
    heading = ds.variables["ad2cp_inv_profile_mean_heading"][:]
    assert heading.shape == (n_profiles,) and np.all((heading > -360) & (heading < 360))
    n_points = ds.dimensions["ad2cp_inv_glider_point"].size
    lat = ds.variables["ad2cp_inv_glider_latitude"][:]
    assert ds.variables["ad2cp_inv_glider_time"].shape == lat.shape == (n_points,)
    # The track starts at the GPS fix before the dive and stays near it (a dive covers a few km)
    lat0 = ds.variables["ad2cp_inv_profile_latitude"][0]
    assert np.nanmax(np.abs(lat - lat0)) < 0.1
    # The inverse's solution at the glider, as the basestation's mission file has it
    for name in ("depth", "uocn", "vocn", "wocn", "uttw", "vttw", "wttw"):
        assert ds.variables[f"ad2cp_inv_glider_{name}"].shape == (n_points,)
    # What the per-dive plots need: each point's dive, the flight model, the GPS fixes and the GPS windows
    dives = set(ds.variables["ad2cp_inv_profile_dive"][:].tolist())
    assert set(ds.variables["ad2cp_inv_glider_dive"][:].tolist()) == dives
    for name in ("uttw_model", "vttw_model", "wttw_model"):
        assert ds.variables[f"ad2cp_inv_glider_{name}"].shape == (n_points,)
    n_fixes = ds.dimensions["ad2cp_inv_gps_point"].size
    for name in ("dive", "time", "latitude", "longitude", "x", "y"):
        assert ds.variables[f"ad2cp_inv_gps_{name}"].shape == (n_fixes,)
    assert set(ds.variables["ad2cp_inv_gps_dive"][:].tolist()) == dives
    assert np.nanmax(np.abs(ds.variables["ad2cp_inv_gps_latitude"][:] - lat0)) < 0.1
    window_dive = ds.variables["ad2cp_inv_constraint_dive"][:]
    dac = ds.variables["ad2cp_inv_constraint_dac"][:]
    for dive in dives:  # one DAC window per dive
        assert dac[window_dive == dive].tolist().count(1) == 1
    start, end = ds.variables["ad2cp_inv_constraint_time_start"][:], ds.variables["ad2cp_inv_constraint_time_end"][:]
    assert np.all(start < end)


def test_main_both_writes_realtime_and_raw_files(tmp_path: pathlib.Path):
    mission_dir = _raw_dive_mission(tmp_path)
    assert SGADCP.main([*_raw_args(mission_dir), "--save_details"]) == 0
    (realtime_nc,) = mission_dir.glob("*-adcp-realtime.nc")
    (raw_nc,) = mission_dir.glob("*-adcp-raw.nc")
    with netCDF4.Dataset(realtime_nc) as ds:
        # 2026b: the realtime file has the near-glider time series too, and both have the new profiles and track
        assert "realtime data" in ds.variables["ad2cp_timeseries_ux"].comments
        assert "realtime data" in ds.variables["ad2cp_inv_profile_uocn"].comments
        _check_2026b_outputs(ds)
    with netCDF4.Dataset(raw_nc) as ds:
        assert ds.variables["ad2cp_inv_profile_dive"][:].tolist() == [5, 5]
        assert "raw data" in ds.variables["ad2cp_inv_profile_uocn"].comments
        n = ds.dimensions["ad2cp_timeseries_point"].size
        assert n > 100 and ds.variables["ad2cp_timeseries_uz"].shape == (n,)
        assert "raw data" in ds.variables["ad2cp_timeseries_ux"].comments
        _check_2026b_outputs(ds)
        speed = ds.variables["ad2cp_timeseries_speed_ttw"][:]
        assert speed.shape == (n,) and 0.05 < np.nanmedian(speed) < 1.0  # a glider's speed through the water
    with h5py.File(mission_dir / "p2650005_raw.hdf5") as hdf:
        assert {"adcp_raw", "timeseries_adcp", "inverse_tmp"} <= set(hdf.keys())
    assert (mission_dir / "p2650005.hdf5").exists()


def test_main_raw_only_does_not_read_the_realtime_data(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    mission_dir = _raw_dive_mission(tmp_path)

    def _no_realtime(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the realtime data was read")

    monkeypatch.setattr(SGADCP.ADCPFiles.ADCPRealtimeData, "init", _no_realtime)
    assert SGADCP.main(_raw_args(mission_dir, "raw")) == 0
    assert [f.name.split("-adcp-")[1] for f in mission_dir.glob("*-adcp-*.nc")] == ["raw.nc"]


def test_main_raw_without_raw_dir_returns_1(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]):
    mission_dir = _raw_dive_mission(tmp_path)
    assert SGADCP.main(["--mission_dir", str(mission_dir), "--process", "raw"]) == 1
    assert "--adcp_raw_dir" in capsys.readouterr().err


def test_main_no_realtime_data_still_processes_the_raw(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    # A dive netCDF without realtime ADCP data: warned, and the raw data is still processed
    mission_dir = _raw_dive_mission(tmp_path)

    def _missing(*_args: object, **_kwargs: object) -> None:
        raise KeyError("Neither ad2cp_time nor cp_time")

    monkeypatch.setattr(SGADCP.ADCPFiles.ADCPRealtimeData, "init", _missing)
    # No realtime file (no dive had realtime data), so 1 - but the raw file is written
    assert SGADCP.main(_raw_args(mission_dir)) == 1
    assert len(list(mission_dir.glob("*-adcp-raw.nc"))) == 1
    assert not list(mission_dir.glob("*-adcp-realtime.nc"))


def test_main_realtime_read_failure_still_processes_the_raw(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    mission_dir = _raw_dive_mission(tmp_path)

    def _raise(*_args: object, **_kwargs: object) -> None:
        raise ValueError("boom")

    monkeypatch.setattr(SGADCP.ADCPFiles.ADCPRealtimeData, "init", _raise)
    assert SGADCP.main(_raw_args(mission_dir)) == 1
    assert len(list(mission_dir.glob("*-adcp-raw.nc"))) == 1


def test_main_no_raw_files_writes_only_the_realtime(tmp_path: pathlib.Path):
    mission_dir = _single_dive_mission(tmp_path)
    assert SGADCP.main(_raw_args(mission_dir)) == 1
    assert len(list(mission_dir.glob("*-adcp-realtime.nc"))) == 1
    assert not list(mission_dir.glob("*-adcp-raw.nc"))


@pytest.mark.parametrize("load_raw", ["raises", "none"])
def test_main_raw_load_failure_skips_the_raw(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, load_raw: str):
    mission_dir = _raw_dive_mission(tmp_path)

    def _load(*_args: object, **_kwargs: object) -> None:
        if load_raw == "raises":
            raise ValueError("boom")

    monkeypatch.setattr(SGADCP.ADCPRaw, "load_raw", _load)
    assert SGADCP.main(_raw_args(mission_dir, "raw")) == 1
    assert not list(mission_dir.glob("*-adcp-raw.nc"))


def test_raw_var_meta_names_the_raw_data_and_leaves_the_rest():
    var_meta = SGADCP.ADCPConfig.LoadVarMeta(pathlib.Path("config/var_meta.yml"))
    raw = SGADCP.raw_var_meta(var_meta)
    assert raw["inverse_profile_velocity_east"].nc_attribs.comments == (
        "Output of ad2cp inverse processing of raw data"
    )
    assert "realtime" in str(var_meta["inverse_profile_velocity_east"].nc_attribs.comments)
    assert raw["glider_temperature"] is var_meta["glider_temperature"]


def test_main_no_netcdf_file_opens_returns_1(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]):
    mission_dir = tmp_path / "mission"
    mission_dir.mkdir()
    (mission_dir / "p2650001.nc").write_text("not a real netcdf file")
    assert SGADCP.main(["--mission_dir", str(mission_dir)]) == 1
    assert "could be opened" in capsys.readouterr().err
