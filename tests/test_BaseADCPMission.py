# -*- python-fmt -*-

## Copyright (c) 2024, 2025  University of Washington.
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

import netCDF4
import numpy as np
import pytest
import testutils
import xarray as xr


def test_extension(caplog: pytest.LogCaptureFixture, tmp_path: pathlib.Path):
    """Tests directly invoking the extension to process and existing Seaglider netCDF file."""
    # A test like this could be run out of the adcp project in the sub-directory - trying for the direct load of
    # the BaseADCPMission extension and skipping if it doesn't load (ie. being run as a github workflow)

    BaseADCPMission = pytest.importorskip("BaseADCPMission", reason="Not installed under basestation3")

    data_dir = pathlib.Path("testdata/sg171_EKAMSAT_Apr24_with_adcp")
    # Under tmp_path, not testdata/ - tests run in parallel (pytest-xdist)
    mission_dir = tmp_path / "mission_dir"

    allowed_msgs = [""]
    cmd_line = [
        "--verbose",
        "--mission_dir",
        str(mission_dir),
    ]

    testutils.run_mission(
        data_dir,
        mission_dir,
        BaseADCPMission.main,
        cmd_line,
        caplog,
        allowed_msgs,
    )

    # Check for variables
    dsi = xr.load_dataset(mission_dir.joinpath("sg171_EKAMSAT_2024_adcp_profile_timeseries.nc"))

    var_dict = {
        "ad2cp_inv_profile_uocn": np.dtype("float32"),
        "ad2cp_inv_profile_wocn": np.dtype("float32"),
        "ad2cp_inv_glider_uocn": np.dtype("float32"),
        "ad2cp_inv_glider_wocn": np.dtype("float32"),
    }

    for v, t in var_dict.items():
        assert v in dsi.variables
        assert dsi.variables[v].dtype == t

    # The fixture's dive files predate ad2cp_matlab 2026b: their dives are kept, with NaN for the new variables
    assert "predate" in caplog.text
    assert np.isnan(dsi["ad2cp_inv_profile_shear_x"].values).all()
    assert dsi["ad2cp_inv_glider_latitude"].shape == dsi["ad2cp_inv_glider_time"].shape
    assert "ad2cp_timeseries_ux" not in dsi.variables
    assert np.isnan(dsi["ad2cp_inv_profile_uverr"].values).all()
    # The dive number of each glider point: the dive file's own; no GPS fixes or windows from these files
    glider_dive = dsi["ad2cp_inv_glider_dive"].values
    assert glider_dive.shape == dsi["ad2cp_inv_glider_time"].shape
    assert set(np.unique(glider_dive)) == set(np.unique(dsi["ad2cp_inv_profile_dive"].values))
    assert "ad2cp_inv_gps_x" not in dsi.variables
    assert "ad2cp_inv_constraint_dac" not in dsi.variables
    # The fixture's dive files predate BaseADCP recording the processing settings: none in the mission file
    assert "without the processing settings" in caplog.text
    assert "ad2cp_weight_W_DAC" not in dsi.variables


def _processed_mission(tmp_path: pathlib.Path) -> pathlib.Path:
    """The sg171 fixture with its dive files reprocessed by BaseADCP, which records the processing settings."""
    BaseADCP = pytest.importorskip("BaseADCP", reason="Not installed under basestation3")
    mission_dir = tmp_path / "mission_dir"
    shutil.copytree("testdata/sg171_EKAMSAT_Apr24_with_adcp", mission_dir)
    assert BaseADCP.main(["--verbose", "--mission_dir", str(mission_dir)]) == 0
    return mission_dir


def _logged(caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]) -> str:
    captured = capsys.readouterr()
    return caplog.text + captured.out + captured.err


def test_mission_file_records_the_latest_dives_settings_and_warns_of_others(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
):
    BaseADCPMission = pytest.importorskip("BaseADCPMission", reason="Not installed under basestation3")
    mission_dir = _processed_mission(tmp_path)
    with netCDF4.Dataset(mission_dir / "p1710100.nc", "r+") as ds:
        ds.variables["ad2cp_weight_W_DAC"][...] = 7.0

    assert BaseADCPMission.main(["--mission_dir", str(mission_dir)]) == 0

    logged = _logged(caplog, capsys)
    assert "Dives [100] were processed with different settings (W_DAC) than dive 109" in logged
    with (
        xr.open_dataset(mission_dir / "sg171_EKAMSAT_2024_adcp_profile_timeseries.nc") as dsi,
        xr.open_dataset(mission_dir / "p1710109.nc") as last,
    ):
        assert dsi["ad2cp_weight_W_DAC"].item() == 5.0
        for v in ("ad2cp_param_dz", "ad2cp_param_index_bins", "ad2cp_param_VEHICLE_MODEL", "ad2cp_param_time_limits"):
            np.testing.assert_array_equal(dsi[v].values, last[v].values)


def test_dive_file_without_settings_is_kept(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
):
    BaseADCPMission = pytest.importorskip("BaseADCPMission", reason="Not installed under basestation3")
    mission_dir = _processed_mission(tmp_path)
    ncf = mission_dir / "p1710109.nc"
    with xr.open_dataset(ncf, decode_times=False, mask_and_scale=False) as ds:
        trimmed = ds.drop_vars("ad2cp_weight_W_DAC").load()
    trimmed.to_netcdf(ncf)

    assert BaseADCPMission.main(["--verbose", "--mission_dir", str(mission_dir)]) == 0

    assert "without the processing settings (ad2cp_param_*/ad2cp_weight_*): dives [109]" in _logged(caplog, capsys)
    with xr.open_dataset(mission_dir / "sg171_EKAMSAT_2024_adcp_profile_timeseries.nc") as dsi:
        assert 109 in dsi["ad2cp_inv_profile_dive"].values
        assert dsi["ad2cp_weight_W_DAC"].item() == 5.0  # dive 108's, the latest that has them


def test_latest_settings_without_any_or_with_bad_ones():
    BaseADCPMission = pytest.importorskip("BaseADCPMission", reason="Not installed under basestation3")
    assert BaseADCPMission.latest_settings({}) == (None, None)
    assert BaseADCPMission.latest_settings({1: {"dz": "not a number"}}) == (None, None)


def test_dive_cut_off_at_its_deepest_point_is_kept(tmp_path: pathlib.Path):
    """A dive whose data ends at its deepest point (a one-point up cast) keeps its down and up columns.

    BaseADCPMission skipped such dives (from before ADCPUtils.bindata handled a single point); SGADCP keeps them.
    """
    BaseADCPMission = pytest.importorskip("BaseADCPMission", reason="Not installed under basestation3")
    mission_dir = tmp_path / "mission_dir"
    shutil.copytree("testdata/sg171_EKAMSAT_Apr24_with_adcp", mission_dir)
    ncf = mission_dir / "p1710105.nc"
    with xr.open_dataset(ncf, decode_times=False, mask_and_scale=False) as ds:
        imax = int(np.nanargmax(ds["ctd_depth"].values))
        cut = ds.isel(ctd_data_point=slice(0, imax + 1)).load()
    cut.to_netcdf(ncf)

    assert BaseADCPMission.main(["--mission_dir", str(mission_dir)]) == 0

    with xr.open_dataset(mission_dir / "sg171_EKAMSAT_2024_adcp_profile_timeseries.nc") as dsi:
        (columns,) = np.nonzero(dsi["ad2cp_inv_profile_dive"].values == 105)
        assert columns.size == 2
        finite = np.isfinite(dsi["ad2cp_profile_temperature"].values[:, columns]).sum(axis=0)
        assert finite[0] > 1 and finite[1] == 1
