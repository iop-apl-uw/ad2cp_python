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
}


def test_every_mission_var_is_in_var_meta_on_its_kinds_dimensions():
    var_meta = ADCPConfig.LoadVarMeta(pathlib.Path("config/var_meta.yml"))
    for name, var in ADCPMissionVars.MISSION_VARS.items():
        assert var_meta[name].nc_dimensions == KIND_DIMS[var.kind], name


def test_dive_vars_gets_every_variable():
    out = ADCPMissionVars.dive_vars(
        ADCPFiles.ADCPInverseResults(),
        ADCPFiles.ADCPProfile(),
        ADCPFiles.TrackOverGround(),
        ADCPRaw.NearGliderTimeseries(),
    )
    assert list(out) == list(ADCPMissionVars.MISSION_VARS)


def test_dive_vars_leaves_out_a_track_or_time_series_not_made():
    out = ADCPMissionVars.dive_vars(ADCPFiles.ADCPInverseResults(), ADCPFiles.ADCPProfile(), None, None)
    left_out = {
        k
        for k, v in ADCPMissionVars.MISSION_VARS.items()
        if v.source in (ADCPMissionVars.Source.TRACK, ADCPMissionVars.Source.TIMESERIES)
    }
    assert left_out and set(out) == set(ADCPMissionVars.MISSION_VARS) - left_out
