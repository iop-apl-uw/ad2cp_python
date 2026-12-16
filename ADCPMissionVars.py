#! /usr/bin/env python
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

"""ADCPMissionVars.py - the per-dive inverse outputs that go into the mission files.

One list for every writer: SGADCP's mission files, BaseADCP's per-dive files and BaseADCPMission's mission
file, so the realtime mission files the two paths make carry the same variables.
"""

import dataclasses
import enum
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

import ADCPFiles
import ADCPRaw


class Kind(enum.StrEnum):
    """How a variable is laid out, and so how a mission file stacks it dive after dive."""

    PROFILE = "profile"  # depth x (down, up) - stacked along the profiles
    PER_PROFILE = "per_profile"  # one value per cast (down, up)
    GLIDER = "glider"  # one value per inverse time (ad2cp_inv_glider_point)
    TIMESERIES = "timeseries"  # one value per ensemble (ad2cp_timeseries_point)


class Source(enum.StrEnum):
    """Which of the dive's results a variable comes from."""

    PROFILE = "profile"  # ADCPFiles.ADCPProfile
    INVERSE = "inverse"  # ADCPFiles.ADCPInverseResults
    TRACK = "track"  # ADCPFiles.TrackOverGround
    TIMESERIES = "timeseries"  # ADCPRaw.NearGliderTimeseries


@dataclasses.dataclass(frozen=True)
class MissionVar:
    """One mission-file variable: its layout, where it comes from and how to get it."""

    kind: Kind
    source: Source
    accessor: Callable[[Any], npt.NDArray[Any]]
    # Written since ad2cp_matlab 2026b or the mission-file parity change: per-dive files from before lack it
    added: bool = False


def _track(name: str) -> MissionVar:
    return MissionVar(Kind.GLIDER, Source.TRACK, lambda t: t[name], added=True)


def _timeseries(name: str) -> MissionVar:
    return MissionVar(Kind.TIMESERIES, Source.TIMESERIES, lambda t: t[name], added=True)


# var_meta name -> variable. U + iV: the real part is east, the imaginary north.
MISSION_VARS: dict[str, MissionVar] = {
    # The inverse's profiles
    "inverse_profile_time": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.time, added=True),
    "inverse_profile_velocity_east": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.UVocn.real),
    "inverse_profile_velocity_north": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.UVocn.imag),
    "inverse_profile_velocity_vertical": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.Wocn),
    "inverse_profile_glider_velocity_east": MissionVar(
        Kind.PROFILE, Source.PROFILE, lambda p: p.UVttw_solution.real, added=True
    ),
    "inverse_profile_glider_velocity_north": MissionVar(
        Kind.PROFILE, Source.PROFILE, lambda p: p.UVttw_solution.imag, added=True
    ),
    "inverse_profile_glider_velocity_vertical": MissionVar(
        Kind.PROFILE, Source.PROFILE, lambda p: p.Wttw_solution, added=True
    ),
    "inverse_profile_model_velocity_east": MissionVar(
        Kind.PROFILE, Source.PROFILE, lambda p: p.UVttw_model.real, added=True
    ),
    "inverse_profile_model_velocity_north": MissionVar(
        Kind.PROFILE, Source.PROFILE, lambda p: p.UVttw_model.imag, added=True
    ),
    "inverse_profile_model_velocity_vertical": MissionVar(
        Kind.PROFILE, Source.PROFILE, lambda p: p.Wttw_model, added=True
    ),
    "inverse_profile_velocity_error": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.UVerr, added=True),
    # ad2cp_matlab 2026b: profiles of the measurements in the glider's frame
    "inverse_profile_amplitude": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.A, added=True),
    "inverse_profile_shear_x": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.SH_x, added=True),
    "inverse_profile_shear_y": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.SH_y, added=True),
    "inverse_profile_shear_z": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.SH_z, added=True),
    "inverse_profile_near_velocity_x": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.UH_x, added=True),
    "inverse_profile_near_velocity_y": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.UH_y, added=True),
    "inverse_profile_near_velocity_vertical": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.W, added=True),
    "inverse_profile_pitch": MissionVar(Kind.PROFILE, Source.PROFILE, lambda p: p.pitch, added=True),
    "inverse_profile_mean_heading": MissionVar(Kind.PER_PROFILE, Source.PROFILE, lambda p: p.mean_heading, added=True),
    # The inverse's solution at the glider, on its time grid
    "inverse_time": MissionVar(Kind.GLIDER, Source.INVERSE, lambda d: d.time),
    "inverse_depth": MissionVar(Kind.GLIDER, Source.INVERSE, lambda d: d.Z0),
    "inverse_ocean_velocity_east": MissionVar(Kind.GLIDER, Source.INVERSE, lambda d: d.UVocn_solution.real),
    "inverse_ocean_velocity_north": MissionVar(Kind.GLIDER, Source.INVERSE, lambda d: d.UVocn_solution.imag),
    "inverse_ocean_velocity_vertical": MissionVar(Kind.GLIDER, Source.INVERSE, lambda d: d.Wocn_solution),
    "inverse_glider_velocity_east": MissionVar(Kind.GLIDER, Source.INVERSE, lambda d: d.UVttw_solution.real),
    "inverse_glider_velocity_north": MissionVar(Kind.GLIDER, Source.INVERSE, lambda d: d.UVttw_solution.imag),
    "inverse_glider_velocity_vertical": MissionVar(Kind.GLIDER, Source.INVERSE, lambda d: d.Wttw_solution),
    # The dive's track over ground (ad2cp_matlab 2026b)
    **{f"inverse_track_{f.name}": _track(f.name) for f in dataclasses.fields(ADCPFiles.TrackOverGround)},
    # The near-glider time series
    "timeseries_time": _timeseries("time"),
    "timeseries_velocity_x": _timeseries("Ux"),
    "timeseries_velocity_y": _timeseries("Uy"),
    "timeseries_velocity_z": _timeseries("Uz"),
    "timeseries_speed_ttw": _timeseries("speed_ttw_solution"),
}


def dive_vars(
    D: ADCPFiles.ADCPInverseResults,
    profile: ADCPFiles.ADCPProfile,
    track: ADCPFiles.TrackOverGround | None,
    timeseries: ADCPRaw.NearGliderTimeseries | None,
) -> dict[str, npt.NDArray[Any]]:
    """Gets a dive's mission-file variables from its results.

    Args:
        D: The inverse's results on its time grid.
        profile: The inverse's profiles.
        track: The track over ground, or None when it wasn't made (its variables are left out).
        timeseries: The near-glider time series, or None when it wasn't made (its variables are left out).

    Returns:
        var_meta name -> the dive's values, in ``MISSION_VARS`` order.
    """
    sources = {Source.PROFILE: profile, Source.INVERSE: D, Source.TRACK: track, Source.TIMESERIES: timeseries}
    out = {}
    for name, var in MISSION_VARS.items():
        obj = sources[var.source]
        if obj is not None:
            out[name] = np.asarray(var.accessor(obj))
    return out
