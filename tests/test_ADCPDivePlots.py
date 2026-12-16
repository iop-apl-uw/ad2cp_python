# -*- python-fmt -*-

## Copyright (c) 2026  University of Washington.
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

import dataclasses
import pathlib
import shutil

import netCDF4
import numpy as np
import pytest

import ADCPDivePlots
import SGADCP


@pytest.fixture(scope="module")
def mission_nc(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """SGADCP's realtime file for testdata/downward (dive 1)."""
    mission_dir = tmp_path_factory.mktemp("dive_plots")
    shutil.copy("testdata/downward/p2650001.nc", mission_dir / "p2650001.nc")
    assert SGADCP.main(["--mission_dir", str(mission_dir)]) == 0
    (nc,) = mission_dir.glob("*-adcp-realtime.nc")
    return nc


@pytest.fixture
def data(mission_nc: pathlib.Path) -> ADCPDivePlots.DivePlotData:
    with netCDF4.Dataset(mission_nc) as ds:
        out = ADCPDivePlots.from_mission(ds, 1)
    assert out is not None
    return out


def _names(fig: object) -> list[str]:
    return [t.name for t in fig.data]  # ty: ignore[unresolved-attribute]


def test_from_mission_picks_out_the_dive(data: ADCPDivePlots.DivePlotData):
    assert data.dive == 1
    assert data.model_label in ("FlightModel", "gsm")
    assert data.time.size == data.x_total.size == data.uttw_model.size > 10
    assert data.profile_uocn.shape == (data.profile_depth.size, 2)
    assert data.gps_x.size >= 3 and data.gps_x.size == data.gps_y.size
    assert data.window_dac.tolist().count(1) == 1


def test_from_mission_without_the_dive(mission_nc: pathlib.Path):
    with netCDF4.Dataset(mission_nc) as ds:
        assert ADCPDivePlots.from_mission(ds, 99) is None


def test_from_mission_without_the_flight_model_name(mission_nc: pathlib.Path, tmp_path: pathlib.Path):
    # A file without the settings (e.g. the basestation's, from dive files that predate them)
    copy = tmp_path / "no_settings.nc"
    with netCDF4.Dataset(mission_nc) as src, netCDF4.Dataset(copy, "w") as dst:
        for name, dim in src.dimensions.items():
            dst.createDimension(name, len(dim))
        for name, var in src.variables.items():
            if not name.startswith(("ad2cp_param_", "ad2cp_weight_")):
                dst.createVariable(name, var.dtype, var.dimensions)[:] = var[:]
    with netCDF4.Dataset(copy) as ds:
        out = ADCPDivePlots.from_mission(ds, 1)
    assert out is not None and out.model_label == "model" and out.title == ""


def test_velocity_vs_time_has_matlabs_traces(data: ADCPDivePlots.DivePlotData):
    names = _names(ADCPDivePlots.velocity_vs_time(data))
    for name in (data.model_label, "Inverse ttw", "dPdt", "u ocean inverse", "w ocean inverse"):
        assert name in names
    # One set of DAC lines per GPS window, each name listed once in the legend
    assert names.count("constrain u dac") == data.window_dac.size
    fig = ADCPDivePlots.velocity_vs_time(data)
    shown = [t.name for t in fig.data if t.showlegend is not False]
    assert len(shown) == len(set(shown))


def test_velocity_vs_depth_has_matlabs_traces(data: ADCPDivePlots.DivePlotData):
    names = _names(ADCPDivePlots.velocity_vs_depth(data))
    assert names.count("Ocean (down and up)") == 4  # u and v, down and up
    assert names.count("constrain dac") == 2  # the dive's window, u and v


def test_track_has_matlabs_traces(data: ADCPDivePlots.DivePlotData):
    names = _names(ADCPDivePlots.track(data))
    assert names[:5] == [
        "GPS",
        "Inverse total speed of glider",
        f"{data.model_label} total speed of glider",
        "Inverse ttw",
        f"{data.model_label} ttw",
    ]
    assert "Underwater" in names


def test_without_gps_windows_the_dac_lines_are_left_out(data: ADCPDivePlots.DivePlotData):
    empty = np.empty(0)
    bare = dataclasses.replace(
        data,
        window_start=empty,
        window_end=empty,
        window_u=empty,
        window_v=empty,
        window_dac=np.empty(0, dtype=np.int32),
    )
    for make in ADCPDivePlots.PLOTS.values():
        names = _names(make(bare))
        assert not [n for n in names if "dac" in n or n == "Underwater"]


def test_a_window_with_no_inverse_points_is_skipped(data: ADCPDivePlots.DivePlotData):
    later = data.time[-1] + 1000.0
    out_of_range = dataclasses.replace(
        data, window_start=np.array([later]), window_end=np.array([later + 10.0]), window_u=np.zeros(1),
        window_v=np.zeros(1), window_dac=np.zeros(1, dtype=np.int32),
    )  # fmt: skip
    assert "constrain u dac" not in _names(ADCPDivePlots.velocity_vs_time(out_of_range))


def test_one_cast_and_no_depths(data: ADCPDivePlots.DivePlotData):
    one_cast = dataclasses.replace(
        data,
        profile_uocn=data.profile_uocn[:, :1],
        profile_vocn=data.profile_vocn[:, :1],
        depth=np.full(data.depth.size, np.nan),
    )
    assert _names(ADCPDivePlots.velocity_vs_depth(one_cast)).count("Ocean (down and up)") == 2


def test_dpdt_needs_two_points(data: ADCPDivePlots.DivePlotData):
    single = dataclasses.replace(data, time=data.time[:1], depth=data.depth[:1])
    assert np.isnan(ADCPDivePlots._dpdt(single)).all()
    # Upward-positive: negative while the depth grows
    dpdt = ADCPDivePlots._dpdt(data)
    deepest = int(np.nanargmax(data.depth))
    assert np.nanmin(dpdt[: deepest + 1]) < 0
