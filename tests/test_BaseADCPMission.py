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
