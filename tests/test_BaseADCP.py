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
import re
import shutil

import numpy as np
import pytest
import testutils
import xarray as xr


def test_extension(caplog: pytest.LogCaptureFixture, tmp_path: pathlib.Path):
    """Tests directly invoking the extension to process and existing Seaglider netCDF file."""
    # A test like this could be run out of the adcp project in the sub-directory - trying for the direct load of
    # the BaseADCP extension and skipping if it doesn't load (ie. being run as a github workflow)

    BaseADCP = pytest.importorskip("BaseADCP", reason="Not installed under basestation3")

    data_dir = pathlib.Path("testdata/sg171_EKAMSAT_Apr24")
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
        BaseADCP.main,
        cmd_line,
        caplog,
        allowed_msgs,
    )

    # Check for variables
    dsi = xr.load_dataset(mission_dir.joinpath("p1710100.nc"))

    var_dict = {
        "ad2cp_inv_profile_uocn": np.dtype("float32"),
        "ad2cp_inv_profile_wocn": np.dtype("float32"),
        "ad2cp_velX": np.dtype("float64"),
    }

    for v, t in var_dict.items():
        assert v in dsi.variables
        assert dsi.variables[v].dtype == t

    # ad2cp_matlab 2026b: the new profiles, the realtime time series and the track over ground; the updated
    # lat/lon (on by default) is the inverse solution's track
    for v in (
        "ad2cp_inv_profile_shear_x",
        "ad2cp_inv_profile_uh_x",
        "ad2cp_inv_profile_mean_heading",
        # As SGADCP's mission files have them
        "ad2cp_inv_profile_time",
        "ad2cp_inv_profile_uttw_solution",
        "ad2cp_inv_profile_wttw_model",
        "ad2cp_inv_profile_uverr",
    ):
        assert v in dsi.variables
    assert dsi["ad2cp_timeseries_ux"].size > 0
    np.testing.assert_array_equal(dsi["ad2cp_latitude"].values, dsi["ad2cp_inv_glider_latitude"].values)
    np.testing.assert_array_equal(dsi["ad2cp_lonlat_time"].values, dsi["ad2cp_inv_glider_time"].values)
    gps2 = dsi["log_gps_lat"].values[1]
    assert np.nanmax(np.abs(dsi["ad2cp_latitude"].values - gps2)) < 0.1


def test_extension_skips_dive_without_ctd_results(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
):
    """A partial dive file (MakeDiveProfiles bailed before CTD processing) is skipped with one line.

    sg267 SG267_WHIRLS_CRUISE (dead Legato, 2026-08-29..09-07) logged 11 tracebacks per dive here.
    """
    BaseADCP = pytest.importorskip("BaseADCP", reason="Not installed under basestation3")

    mission_dir = tmp_path / "mission_dir"
    mission_dir.mkdir()
    no_ctd = [
        "longitude",
        "latitude",
        "ctd_depth",
        "ctd_time",
        "temperature",
        "salinity",
        "speed",
        "vert_speed",
        "sound_velocity",
        "depth_avg_curr_east",
        "depth_avg_curr_north",
    ]
    with xr.open_dataset(
        pathlib.Path("testdata/sg171_EKAMSAT_Apr24/p1710100.nc"), decode_times=False, mask_and_scale=False
    ) as ds:
        ds.drop_vars([v for v in no_ctd if v in ds.variables]).to_netcdf(mission_dir / "p1710100.nc")

    assert BaseADCP.main(["--mission_dir", str(mission_dir)]) == 0

    captured = capsys.readouterr()
    logged = caplog.text + captured.out + captured.err
    assert "p1710100.nc: no ctd_time, ctd_depth - skipping" in logged
    assert "skipping ADCP processing for this dive" in logged
    assert "Problem loading data" not in logged
    assert "Traceback" not in logged


def test_convert_to_base_meta():
    """The basestation gets a NcVarMeta per variable, without the optional attributes var_meta.yml doesn't set."""
    BaseADCP = pytest.importorskip("BaseADCP", reason="Not installed under basestation3")

    var_meta = BaseADCP.ADCPConfig.LoadVarMeta(pathlib.Path("config/var_meta.yml"))
    entry = var_meta["inverse_glider_velocity_vertical"]
    assert entry.nc_attribs.standard_name is None

    meta = BaseADCP.convert_to_base_meta(entry, ("ad2cp_inv_glider_point_info",), False)

    assert isinstance(meta, BaseADCP.NcVarMeta)
    assert meta.include_in_mission_profile is False
    assert meta.nc_data_type == "f"
    assert meta.dims == ("ad2cp_inv_glider_point_info",)
    assert meta.attributes == {
        "_FillValue": -999.0,
        "description": "Vertical glider velocity through the water",
        "units": "m s-1",
        "coverage_content_type": "physicalMeasurement",
        "comments": "Output of ad2cp inverse processing of realtime data",
    }


@pytest.mark.parametrize("extension", ["BaseADCP", "BaseADCPMission"])
def test_var_meta_file_option_covers_init_extension_programs(extension: str):
    """Every basestation program that runs the extensions' init_extension gets adcp_var_meta_file.

    BaseADCP.init_extension reads it, so a program missing from the option's group logged a traceback and left
    the ad2cp_inv variables without metadata (BaseParquet skipped them). Both extensions define the option and
    BaseOpts keeps the definition loaded last, so both lists must cover every program.
    """
    module = pytest.importorskip(extension, reason="Not installed under basestation3")
    BaseOpts = pytest.importorskip("BaseOpts", reason="Not installed under basestation3")

    basestation_dir = pathlib.Path(BaseOpts.__file__).parent
    programs = {
        p.stem
        for p in basestation_dir.glob("*.py")
        if re.search(r"process_extensions\(\s*\(\s*\"init_extension\",", p.read_text())
    }
    assert {"Base", "Reprocess", "BaseParquet"} <= programs  # the scan finds the callers

    group = module.load_additional_arguments()[2]["adcp_var_meta_file"].group
    assert programs - group == set()


def test_with_previous_dives_adds_each_existing_previous_dive_once(tmp_path: pathlib.Path):
    BaseADCP = pytest.importorskip("BaseADCP", reason="Not installed under basestation3")
    for dive in (1, 3, 4, 5):
        (tmp_path / f"p171{dive:04d}.nc").touch()
    (tmp_path / "p1710000.nc").touch()
    listed = [tmp_path / "p1710005.nc", tmp_path / "p1710004.nc", tmp_path / "p1710001.nc", tmp_path / "odd.nc"]
    # 5 -> 4 (already listed), 4 -> 3, 1 -> 0; dive 2's file doesn't exist; odd.nc has no dive number
    assert [f.name for f in BaseADCP.with_previous_dives(listed)] == [
        "odd.nc", "p1710000.nc", "p1710001.nc", "p1710003.nc", "p1710004.nc", "p1710005.nc",
    ]


@pytest.mark.parametrize("next_dive_gps", [1, 2])
def test_extension_redoes_the_previous_dive_only_with_next_dive_gps_2(tmp_path: pathlib.Path, next_dive_gps: int):
    BaseADCP = pytest.importorskip("BaseADCP", reason="Not installed under basestation3")
    mission_dir = tmp_path / "mission_dir"
    mission_dir.mkdir()
    for dive in (100, 101):
        shutil.copy(f"testdata/sg171_EKAMSAT_Apr24/p171{dive:04d}.nc", mission_dir)
    cfg = tmp_path / "adcp.yml"
    cfg.write_text(f"params:\n  next_dive_gps: {next_dive_gps}\n")
    # As MakeDiveProfiles calls it, with dive 101 just made
    nc_files_created = [mission_dir / "p1710101.nc"]
    assert (
        BaseADCP.main(
            ["--mission_dir", str(mission_dir), "--adcp_config_file", str(cfg)],
            nc_files_created=nc_files_created,
        )
        == 0
    )
    with xr.open_dataset(mission_dir / "p1710100.nc", decode_times=False) as ds:
        redone = "ad2cp_inv_profile_uocn" in ds.variables
        if redone:
            # Dive 100's GPS window now ends at dive 101's GPS2
            with xr.open_dataset(mission_dir / "p1710101.nc", decode_times=False) as nxt:
                gps2 = float(nxt["log_gps_time"].values[1])
            assert float(ds["ad2cp_param_time_limits"].values[1]) == pytest.approx(gps2, abs=0.01)
    assert redone == (next_dive_gps == 2)
    # The redone dive is reported back, so the basestation plots it etc. too
    expected = ["p1710101.nc", "p1710100.nc"] if next_dive_gps == 2 else ["p1710101.nc"]
    assert [f.name for f in nc_files_created] == expected
