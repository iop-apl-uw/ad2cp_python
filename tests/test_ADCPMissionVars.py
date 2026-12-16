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

import pathlib

import numpy as np

import ADCPConfig
import ADCPFiles
import ADCPMissionVars
import ADCPRaw

# The dimensions each kind of variable is written on
KIND_DIMS = {
    ADCPMissionVars.Kind.PROFILE: ["ad2cp_inv_profile_point", "ad2cp_inv_profile"],
    ADCPMissionVars.Kind.PER_PROFILE: ["ad2cp_inv_profile"],
    ADCPMissionVars.Kind.GLIDER: ["ad2cp_inv_glider_point"],
    ADCPMissionVars.Kind.TIMESERIES: ["ad2cp_timeseries_point"],
    ADCPMissionVars.Kind.GPS: ["ad2cp_inv_gps_point"],
    ADCPMissionVars.Kind.CONSTRAINT: ["ad2cp_inv_constraint"],
}


def _gps() -> ADCPFiles.GPSData:
    gps = ADCPFiles.GPSData()
    gps.log_gps_time = np.array([0.0, 100.0, 3700.0])
    gps.LL = np.array([0.0, 0.001 + 0.002j, 0.01 + 0.02j])
    gps.LL0 = np.complex128(-120.0 + 47.0j)
    gps.XY = np.array([0.0, 75.0 + 222.0j, 750.0 + 2220.0j])
    return gps


def _constraints() -> ADCPFiles.GPSConstraints:
    c = ADCPFiles.GPSConstraints()
    # As ADCP.Inverse makes them: TL from D.time[ii[[np.r_[0, -1]]]] is (1, 2), UVbt from np.diff is (1,)
    c.TL = {0: np.array([[10.0, 90.0]]), 1: np.array([[110.0, 3690.0]])}
    c.UVbt = {0: np.array([0.75 + 2.2j]), 1: np.array([0.2 + 0.6j])}
    c.dac = {0: 0, 1: 1}
    return c


def _inverse() -> ADCPFiles.ADCPInverseResults:
    D = ADCPFiles.ADCPInverseResults()
    D.time = np.arange(5.0)
    return D


def test_every_mission_var_is_in_var_meta_on_its_kinds_dimensions():
    var_meta = ADCPConfig.LoadVarMeta(pathlib.Path("config/var_meta.yml"))
    for name, var in ADCPMissionVars.MISSION_VARS.items():
        assert var_meta[name].nc_dimensions == KIND_DIMS[var.kind], name


def test_dive_vars_gets_every_variable():
    out = ADCPMissionVars.dive_vars(
        7,
        _inverse(),
        ADCPFiles.ADCPProfile(),
        ADCPFiles.TrackOverGround(),
        ADCPRaw.NearGliderTimeseries(),
        _gps(),
        _constraints(),
    )
    assert list(out) == list(ADCPMissionVars.MISSION_VARS)
    # The dive numbers, one per value of what they index
    assert out["inverse_dive"].tolist() == [7] * 5
    assert out["inverse_gps_dive"].tolist() == [7] * 3
    assert out["inverse_constraint_dive"].tolist() == [7, 7]
    # The fixes: the origin added back to the lat/lon; x/y in metres
    np.testing.assert_allclose(out["inverse_gps_latitude"], [47.0, 47.002, 47.02])
    np.testing.assert_allclose(out["inverse_gps_longitude"], [-120.0, -119.999, -119.99])
    assert out["inverse_gps_x"].tolist() == [0.0, 75.0, 750.0]
    # The constraints, in window order
    assert out["inverse_constraint_time_start"].tolist() == [10.0, 110.0]
    assert out["inverse_constraint_time_end"].tolist() == [90.0, 3690.0]
    assert out["inverse_constraint_velocity_east"].tolist() == [0.75, 0.2]
    assert out["inverse_constraint_velocity_north"].tolist() == [2.2, 0.6]
    assert out["inverse_constraint_dac"].tolist() == [0, 1]


def test_dive_vars_leaves_out_what_was_not_made():
    out = ADCPMissionVars.dive_vars(7, _inverse(), ADCPFiles.ADCPProfile(), None, None, None, None)
    left_out = {
        k
        for k, v in ADCPMissionVars.MISSION_VARS.items()
        if v.source
        in (
            ADCPMissionVars.Source.TRACK,
            ADCPMissionVars.Source.TIMESERIES,
            ADCPMissionVars.Source.GPS,
            ADCPMissionVars.Source.CONSTRAINTS,
        )
    } | {"inverse_gps_dive", "inverse_constraint_dive"}
    assert left_out and set(out) == set(ADCPMissionVars.MISSION_VARS) - left_out


def test_gps_without_its_origin_is_nan():
    gps = _gps()
    gps.LL0 = None
    out = ADCPMissionVars.dive_vars(7, _inverse(), ADCPFiles.ADCPProfile(), None, None, gps, None)
    assert np.isnan(out["inverse_gps_latitude"]).all()
