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

"""The basestation's realtime mission file (BaseADCP per dive, then BaseADCPMission) and SGADCP's are the same."""

import pathlib
import shutil

import netCDF4
import numpy as np
import pytest

import SGADCP

FIXTURE = pathlib.Path("testdata/sg171_EKAMSAT_Apr24_with_adcp")
# Different on every run
RUN_ATTRS = {"uuid", "date_created", "date_modified"}


def _values(var: netCDF4.Variable) -> np.ndarray:
    data = var[:]
    return np.ma.filled(data.astype(float), np.nan) if data.dtype.kind in "fiu" else np.ma.getdata(data)


def test_basestation_and_sgadcp_realtime_mission_files_match(tmp_path: pathlib.Path):
    BaseADCP = pytest.importorskip("BaseADCP", reason="Not installed under basestation3")
    BaseADCPMission = pytest.importorskip("BaseADCPMission", reason="Not installed under basestation3")

    base_dir = tmp_path / "base"
    sg_dir = tmp_path / "sg"
    shutil.copytree(FIXTURE, base_dir)
    shutil.copytree(FIXTURE, sg_dir)
    assert BaseADCP.main(["--mission_dir", str(base_dir)]) == 0
    assert BaseADCPMission.main(["--mission_dir", str(base_dir)]) == 0
    assert SGADCP.main(["--mission_dir", str(sg_dir)]) == 0

    (base_nc,) = base_dir.glob("*_adcp_profile_timeseries.nc")
    (sg_nc,) = sg_dir.glob("*-adcp-realtime.nc")
    with netCDF4.Dataset(base_nc) as base, netCDF4.Dataset(sg_nc) as sg:
        assert sorted(base.variables) == sorted(sg.variables)
        assert {k: len(v) for k, v in base.dimensions.items()} == {k: len(v) for k, v in sg.dimensions.items()}
        for name, b in base.variables.items():
            s = sg.variables[name]
            assert (b.dimensions, b.dtype) == (s.dimensions, s.dtype), name
            assert {k: b.getncattr(k) for k in b.ncattrs()} == {k: s.getncattr(k) for k in s.ncattrs()}, name
            np.testing.assert_array_equal(_values(b), _values(s), err_msg=name)
        b_attrs = {k: base.getncattr(k) for k in base.ncattrs() if k not in RUN_ATTRS}
        s_attrs = {k: sg.getncattr(k) for k in sg.ncattrs() if k not in RUN_ATTRS}
        assert b_attrs.keys() == s_attrs.keys()
        for k, v in b_attrs.items():
            np.testing.assert_array_equal(v, s_attrs[k], err_msg=k)
