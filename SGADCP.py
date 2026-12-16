#! /usr/bin/env python
# -*- python-fmt -*-
## Copyright (c) 2023, 2024, 2025  University of Washington.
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

"""SGADCP.py - main entry point for stand alone processing of the Seaglider ADCP data."""

import collections
import dataclasses
import os
import pathlib
import pdb
import sys
import time
import traceback
import uuid
from dataclasses import field
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt

import ADCP
import ADCPConfig
import ADCPFiles
import ADCPOpts
import ADCPRaw
import ADCPRealtime
import ADCPUtils
from ADCPLog import ADCPLogger, log_critical, log_debug, log_error, log_info, log_warning

DEBUG_PDB = False


def DEBUG_PDB_F() -> None:
    """Enter the debugger on exceptions."""
    if DEBUG_PDB:
        _, __, traceb = sys.exc_info()
        traceback.print_exc()
        pdb.post_mortem(traceb)


var_t = collections.namedtuple("var_t", ("accessor", "var_meta_name"))

# The inverse's profile variables; U + iV: the real part is east, the imaginary north
PROFILE_VARS = {
    "time": var_t(lambda x: x.time, "inverse_profile_time"),
    "uocn": var_t(lambda x: x.UVocn.real, "inverse_profile_velocity_east"),
    "vocn": var_t(lambda x: x.UVocn.imag, "inverse_profile_velocity_north"),
    "wocn": var_t(lambda x: x.Wocn, "inverse_profile_velocity_vertical"),
    "uttw_solution": var_t(lambda x: x.UVttw_solution.real, "inverse_profile_glider_velocity_east"),
    "vttw_solution": var_t(lambda x: x.UVttw_solution.imag, "inverse_profile_glider_velocity_north"),
    "wttw_solution": var_t(lambda x: x.Wttw_solution, "inverse_profile_glider_velocity_vertical"),
    "uttw_model": var_t(lambda x: x.UVttw_model.real, "inverse_profile_model_velocity_east"),
    "vttw_model": var_t(lambda x: x.UVttw_model.imag, "inverse_profile_model_velocity_north"),
    "wttw_model": var_t(lambda x: x.Wttw_model, "inverse_profile_model_velocity_vertical"),
    "uverr": var_t(lambda x: x.UVerr, "inverse_profile_velocity_error"),
    # ad2cp_matlab 2026b
    "A": var_t(lambda x: x.A, "inverse_profile_amplitude"),
    "SH_x": var_t(lambda x: x.SH_x, "inverse_profile_shear_x"),
    "SH_y": var_t(lambda x: x.SH_y, "inverse_profile_shear_y"),
    "SH_z": var_t(lambda x: x.SH_z, "inverse_profile_shear_z"),
    "UH_x": var_t(lambda x: x.UH_x, "inverse_profile_near_velocity_x"),
    "UH_y": var_t(lambda x: x.UH_y, "inverse_profile_near_velocity_y"),
    "W": var_t(lambda x: x.W, "inverse_profile_near_velocity_vertical"),
    "pitch": var_t(lambda x: x.pitch, "inverse_profile_pitch"),
}

# The dive's track over ground (2026b), on the inverse's time grid: ADCPFiles.TrackOverGround field -> var_meta name
TRACK_VARS = {f.name: f"inverse_track_{f.name}" for f in dataclasses.fields(ADCPFiles.TrackOverGround)}

# The glider's CTD data, with --include_glider_vars
GLIDER_VARS = {
    "ctd_time": var_t(lambda x: x.ctd_time, "glider_ctd_time"),
    "ctd_depth": var_t(lambda x: x.ctd_depth, "glider_ctd_depth"),
    "temperature": var_t(lambda x: x.temperature, "glider_temperature"),
    "salinity": var_t(lambda x: x.salinity, "glider_salinity"),
    "longitude": var_t(lambda x: x.longitude, "glider_longitude"),
    "latitude": var_t(lambda x: x.latitude, "glider_latitude"),
}

# The near-glider time series, realtime and raw (ADCPRaw.NearGliderTimeseries field: var_meta name)
TIMESERIES_VARS = {
    "time": "timeseries_time",
    "Ux": "timeseries_velocity_x",
    "Uy": "timeseries_velocity_y",
    "Uz": "timeseries_velocity_z",
    "speed_ttw_solution": "timeseries_speed_ttw",
}

# Global attributes copied from the dive netCDF files
GLOBAL_NC_ATTRS = [
    "platform_id",
    "source",
    "platform",
    "summary",
    "project",
    "glider",
    "mission",
    "base_station_version",
    "base_station_micro_version",
]


@dataclasses.dataclass
class DiveResult:
    """One dive's processing of one kind of data (realtime or raw)."""

    adcp: ADCPFiles.ADCPRealtimeData
    D: ADCPFiles.ADCPInverseResults
    profile: ADCPFiles.ADCPProfile
    inverse_tmp: dict[str, Any] | None
    timeseries: ADCPRaw.NearGliderTimeseries | None = None
    track: ADCPFiles.TrackOverGround | None = None


@dataclasses.dataclass
class MissionResults:
    """One kind of processing's results (realtime or raw), gathered dive by dive for its mission file."""

    kind: str
    include_glider_vars: bool
    depth_grid: npt.NDArray[np.float64] | None = None
    dives: list[int] = field(default_factory=list)
    longitude: list[float] = field(default_factory=list)
    latitude: list[float] = field(default_factory=list)
    temperature: list[npt.NDArray[np.float64]] = field(default_factory=list)
    salinity: list[npt.NDArray[np.float64]] = field(default_factory=list)
    profiles: dict[str, list[npt.NDArray[np.float64]]] = field(default_factory=lambda: {k: [] for k in PROFILE_VARS})
    glider: dict[str, list[npt.NDArray[np.float64]]] = field(default_factory=lambda: {k: [] for k in GLIDER_VARS})
    timeseries: dict[str, list[npt.NDArray[np.float64]]] = field(
        default_factory=lambda: {k: [] for k in TIMESERIES_VARS}
    )
    mean_heading: list[npt.NDArray[np.float64]] = field(default_factory=list)
    # The inverse's time grid and the track over ground on it
    track_time: list[npt.NDArray[np.float64]] = field(default_factory=list)
    track: dict[str, list[npt.NDArray[np.float64]]] = field(default_factory=lambda: {k: [] for k in TRACK_VARS})
    lon_min: float = 180.0
    lon_max: float = -180.0
    lat_min: float = 90.0
    lat_max: float = -90.0

    def add(self, glider: ADCPFiles.SGData, result: DiveResult) -> None:
        """Adds a dive's down and up profiles.

        Args:
            glider: The dive's glider data.
            result: The dive's processing.
        """
        if self.depth_grid is None:
            self.depth_grid = result.profile.z
        depth_grid = self.depth_grid

        self.dives.extend([glider.dive, glider.dive])

        self.lon_min = min(self.lon_min, np.nanmin(glider.longitude))
        self.lon_max = max(self.lon_max, np.nanmax(glider.longitude))
        self.lat_min = min(self.lat_min, np.nanmin(glider.latitude))
        self.lat_max = max(self.lat_max, np.nanmax(glider.latitude))

        imax = int(np.argmax(glider.ctd_depth))
        for cast in (slice(None, imax + 1), slice(imax, None)):
            self.longitude.append(np.nanmean(glider.longitude[cast]))
            self.latitude.append(np.nanmean(glider.latitude[cast]))
            self.temperature.append(ADCPUtils.bindata(glider.ctd_depth[cast], glider.temperature[cast], depth_grid)[0])
            self.salinity.append(ADCPUtils.bindata(glider.ctd_depth[cast], glider.salinity[cast], depth_grid)[0])

        for k, v in PROFILE_VARS.items():
            self.profiles[k].append(v.accessor(result.profile))
        self.mean_heading.append(result.profile.mean_heading)

        if result.track is not None:
            self.track_time.append(result.D.time)
            for k in TRACK_VARS:
                self.track[k].append(result.track[k])

        if self.include_glider_vars:
            for k, v in GLIDER_VARS.items():
                self.glider[k].append(v.accessor(glider))

        if result.timeseries is not None:
            for k in TIMESERIES_VARS:
                self.timeseries[k].append(result.timeseries[k])

    def write(
        self,
        output_filename: pathlib.Path,
        var_meta: dict[str, ADCPConfig.NCVarMeta],
        global_meta: dict[str, Any],
        copy_ncattrs: dict[str, Any],
        weights: ADCPConfig.Weights,
        param: ADCPConfig.Params,
    ) -> int:
        """Writes the mission file.

        Args:
            output_filename: The mission netCDF file to write.
            var_meta: Variable metadata.
            global_meta: Global attributes to add.
            copy_ncattrs: Global attributes copied from the dive netCDF files.
            weights: Inverse weights, written to the file.
            param: Processing parameters, written to the file.

        Returns:
            0 for success, 1 when no dive was processed or the file couldn't be written.
        """
        depth_grid = self.depth_grid
        if depth_grid is None:
            log_error(f"No dives had their {self.kind} data processed - {output_filename.name} not written")
            return 1

        # Trim the profiles to the deepest observation
        profile_arrs = {k: np.hstack(v) for k, v in self.profiles.items()}
        non_nans = [np.logical_not(np.isnan(v)) for v in profile_arrs.values()]
        deepest_i = max(np.nonzero(np.logical_or.reduce(non_nans))[0]) + 1

        ad2cp_variable_mapping = {
            "inverse_profile_depth": depth_grid[:deepest_i],
            "inverse_profile_dive": np.hstack(self.dives),
            "inverse_profile_longitude": np.hstack(self.longitude),
            "inverse_profile_latitude": np.hstack(self.latitude),
        }
        for k, v in PROFILE_VARS.items():
            ad2cp_variable_mapping[v.var_meta_name] = profile_arrs[k][:deepest_i, :]

        ad2cp_variable_mapping["profile_temperature"] = np.vstack(self.temperature).T[:deepest_i, :]
        ad2cp_variable_mapping["profile_salinity"] = np.vstack(self.salinity).T[:deepest_i, :]

        if self.include_glider_vars:
            for k, v in GLIDER_VARS.items():
                ad2cp_variable_mapping[v.var_meta_name] = np.hstack(self.glider[k])

        ad2cp_variable_mapping["inverse_profile_mean_heading"] = np.hstack(self.mean_heading)

        if self.timeseries["time"]:
            for k, v in TIMESERIES_VARS.items():
                ad2cp_variable_mapping[v] = np.hstack(self.timeseries[k])

        if self.track_time:
            ad2cp_variable_mapping["inverse_time"] = np.hstack(self.track_time)
            for k, v in TRACK_VARS.items():
                ad2cp_variable_mapping[v] = np.hstack(self.track[k])

        if self.kind == "raw":
            var_meta = raw_var_meta(var_meta)

        dso = ADCPUtils.open_netcdf_file(output_filename, "w")
        if dso is None:
            log_error(f"Could not open {output_filename}")
            return 1
        log_info(f"Writing out {output_filename}")

        try:
            ADCPUtils.CreateNCVars(dso, ad2cp_variable_mapping, var_meta)
        except Exception:
            DEBUG_PDB_F()
            log_error(f"Problem creating variables in {output_filename}", "exc")
            dso.close()
            return 1

        try:
            ADCPUtils.WriteParamsWeights(dso, weights, param, var_meta)
        except Exception:
            DEBUG_PDB_F()
            log_error(f"Problem creating config variables in {output_filename}", "exc")
            dso.close()
            return 1

        # Add global attributes
        dso.setncattr("geospatial_lon_min", self.lon_min)
        dso.setncattr("geospatial_lon_max", self.lon_max)
        dso.setncattr("geospatial_lat_min", self.lat_min)
        dso.setncattr("geospatial_lat_max", self.lat_max)

        dso.setncattr("geospatial_vertical_min", np.nanmin(depth_grid[:deepest_i]))
        dso.setncattr("geospatial_vertical_max", np.nanmax(depth_grid[:deepest_i]))

        now_date = time.strftime("%Y-%m-%dT%H:%m:%SZ", time.gmtime(time.time()))
        dso.setncattr("date_created", now_date)
        dso.setncattr("date_modified", now_date)
        dso.setncattr("file_version", "1.0")
        dso.setncattr("uuid", str(uuid.uuid1()))

        a, value = None, None
        try:
            for attr, value in copy_ncattrs.items():
                dso.setncattr(attr, value)

            for a, value in global_meta["global_attributes"].items():
                dso.setncattr(a, value)
        except Exception:
            DEBUG_PDB_F()
            log_error(f"Problem add attribute {a}:{value} to {output_filename}", "exc")
            dso.close()
            return 1

        dso.sync()
        dso.close()
        return 0


def raw_var_meta(var_meta: dict[str, ADCPConfig.NCVarMeta]) -> dict[str, ADCPConfig.NCVarMeta]:
    """The variable metadata for the raw file: each comment that names the realtime data names the raw data.

    Args:
        var_meta: Variable metadata.

    Returns:
        A copy, with the comments changed.
    """
    raw = {}
    for k, v in var_meta.items():
        comments = v.nc_attribs.comments
        if comments is not None and "realtime" in comments:
            attribs = v.nc_attribs.model_copy(update={"comments": comments.replace("realtime", "raw")})
            v = v.model_copy(update={"nc_attribs": attribs})
        raw[k] = v
    return raw


def read_dive(
    ds: Any,  # noqa: ANN401 - an open netCDF4.Dataset
    ncf_name: pathlib.Path,
    param: ADCPConfig.Params,
    realtime: bool,
) -> tuple[ADCPFiles.SGData, ADCPFiles.GPSData, ADCPFiles.ADCPRealtimeData | None] | None:
    """Reads a dive's glider, GPS and (when asked for, and present) realtime ADCP data.

    Args:
        ds: The dive's netCDF file, open.
        ncf_name: Its name.
        param: Processing parameters.
        realtime: Read the realtime ADCP data too.

    Returns:
        ``(glider, gps, adcp_realtime)``, with adcp_realtime None when not asked for or not read;
        None when the glider data can't be read.
    """
    try:
        glider, gps = ADCPFiles.ADCPReadSGNCFGlider(ds, ncf_name, param)
    except KeyError as e:
        log_warning(f"{e} - skipping")
        return None
    except Exception:
        DEBUG_PDB_F()
        log_error(f"Problem loading data from {ncf_name}", "exc")
        return None
    if not realtime:
        return glider, gps, None

    adcp_realtime = ADCPFiles.ADCPRealtimeData()
    try:
        adcp_realtime.init(ds, ncf_name, param)
    except KeyError as e:
        log_warning(f"{e} - no realtime processing for this dive")
        return glider, gps, None
    except Exception:
        DEBUG_PDB_F()
        log_error(f"Problem loading the realtime adcp data from {ncf_name}", "exc")
        return glider, gps, None
    return glider, gps, adcp_realtime


def clean_and_invert(
    kind: str,
    adcp: ADCPFiles.ADCPRealtimeData,
    glider: ADCPFiles.SGData,
    gps: ADCPFiles.GPSData,
    param: ADCPConfig.Params,
    weights: ADCPConfig.Weights,
    save_details: bool,
) -> DiveResult | None:
    """Cleans the ADCP data and runs the inverse - the processing the realtime and raw data share.

    Args:
        kind: realtime or raw, for the messages.
        adcp: The ADCP data, in the instrument frame (realtime) or Earth frame (raw); cleaned in place.
        glider: The dive's glider data.
        gps: The dive's GPS data.
        param: Processing parameters.
        weights: Inverse weights.
        save_details: Keep the inverse's intermediates.

    Returns:
        The results, or None when cleaning failed, too few ensembles were left, or the inverse failed.
    """
    try:
        if ADCP.CleanADCP(adcp, glider, param) is None:
            log_error(f"Failed cleaning {kind} adcp data")
            return None
    except Exception:
        DEBUG_PDB_F()
        log_error(f"Problem cleaning {kind} adcp data", "exc")
        return None
    if not ADCP.enough_for_inverse(adcp):
        return None

    # From the cleaned data, before the inverse (realtime too since ad2cp_matlab 2026b)
    timeseries = ADCPRaw.near_glider_timeseries(adcp)

    try:
        D, profile, _, inverse_tmp = ADCP.Inverse(adcp, gps, glider, weights, param, {} if save_details else None)
    except Exception:
        DEBUG_PDB_F()
        log_error(f"Problem performing the {kind} inverse calculation", "exc")
        return None
    ADCPRaw.add_speed_ttw(timeseries, D)
    return DiveResult(adcp, D, profile, inverse_tmp, timeseries, ADCP.track_over_ground(D, glider, gps))


def process_realtime(
    adcp: ADCPFiles.ADCPRealtimeData,
    glider: ADCPFiles.SGData,
    gps: ADCPFiles.GPSData,
    param: ADCPConfig.Params,
    weights: ADCPConfig.Weights,
    save_details: bool,
) -> DiveResult | None:
    """Processes a dive's realtime ADCP data.

    Args:
        adcp: The realtime data, from the dive's netCDF file.
        glider: The dive's glider data.
        gps: The dive's GPS data.
        param: Processing parameters.
        weights: Inverse weights.
        save_details: Keep the inverse's intermediates.

    Returns:
        The results, or None when a step failed or too few ensembles were left.
    """
    try:
        ADCPRealtime.TransformToInstrument(adcp, glider, param)
    except Exception:
        DEBUG_PDB_F()
        log_error("Problem transforming compass data", "exc")
        return None
    return clean_and_invert("realtime", adcp, glider, gps, param, weights, save_details)


def process_raw(
    raw_dir: pathlib.Path,
    glider: ADCPFiles.SGData,
    gps: ADCPFiles.GPSData,
    param: ADCPConfig.Params,
    weights: ADCPConfig.Weights,
    save_details: bool,
) -> DiveResult | None:
    """Processes a dive's raw ADCP data, from the scicon's files (``sc<dive>*/ad2cp.dao``).

    Args:
        raw_dir: The scicon files' root.
        glider: The dive's glider data.
        gps: The dive's GPS data.
        param: Processing parameters (time_limits set).
        weights: Inverse weights.
        save_details: Keep the inverse's intermediates.

    Returns:
        The results, or None when there's no raw data or a step failed.
    """
    files = ADCPRaw.dive_files(raw_dir, glider.dive)
    if not files:
        log_info(f"No raw adcp files for dive {glider.dive} in {raw_dir}")
        return None
    try:
        adcp = ADCPRaw.load_raw(files, param, glider)
    except Exception:
        DEBUG_PDB_F()
        log_error(f"Problem loading the raw adcp data {[str(f) for f in files]}", "exc")
        return None
    if adcp is None:
        log_info(f"No raw adcp data for dive {glider.dive} in {[str(f) for f in files]}")
        return None
    return clean_and_invert("raw", adcp, glider, gps, param, weights, save_details)


def write_details(
    filename: pathlib.Path, kind: str, glider: ADCPFiles.SGData, gps: ADCPFiles.GPSData, result: DiveResult
) -> None:
    """Writes a dive's processing details (--save_details), for comparison with other processing.

    Args:
        filename: The HDF5 file to write.
        kind: realtime or raw - names the ADCP data's group (adcp_realtime, adcp_raw).
        glider: The dive's glider data.
        gps: The dive's GPS data.
        result: The dive's processing.
    """
    with h5py.File(filename, "w") as hdf:
        log_info(f"Writing out {filename}")
        result.adcp.save_to_hdf5(f"adcp_{kind}", hdf)
        glider.save_to_hdf5("glider", hdf)
        gps.save_to_hdf5("gps", hdf)
        result.D.save_to_hdf5("D", hdf)
        result.profile.save_to_hdf5("profile", hdf)
        if result.timeseries is not None:
            result.timeseries.save_to_hdf5("timeseries_adcp", hdf)
        # inverse_tmp is the {} passed to ADCP.Inverse() (save_details is set)
        if result.inverse_tmp is None:
            log_error(f"No inverse intermediates returned - inverse_tmp not written to {filename}")
        else:
            grp = hdf.create_group("inverse_tmp")
            for k, v in result.inverse_tmp.items():
                grp.create_dataset(k, data=v)


def main(cmdline_args: list[str] = sys.argv[1:]) -> int:
    """Command line driver Seaglider ADCP data processing.

    Args:
        cmdline_args: Command line arguments (default: sys.argv[1:]).

    Returns:
        0 for success
        Non-zero for critical problems.
    """
    # Get options
    adcp_opts = ADCPOpts.ADCPOptions(
        "Command line driver Seaglider ADCPx data processing",
        calling_module=pathlib.Path(__file__).stem,
        cmdline_args=cmdline_args,
    )
    if adcp_opts is None:
        return 1

    global DEBUG_PDB
    DEBUG_PDB = adcp_opts.debug_pdb

    # Initialize log
    ADCPLogger(adcp_opts, include_time=True)

    if ADCPUtils.check_versions():
        return 1

    kinds = ("realtime", "raw") if adcp_opts.process == "both" else (adcp_opts.process,)
    raw_dir = adcp_opts.adcp_raw_dir
    if "raw" in kinds and raw_dir is None:
        log_error("Processing the raw data needs --adcp_raw_dir (the root of the scicon's sc<dive>* directories)")
        return 1

    # Read the config file
    param, weights = ADCPConfig.ProcessConfigFile(adcp_opts.adcp_config_file)
    if param is None or weights is None:
        return 1

    log_debug(param)

    copy_ncattrs = {}
    mission_str = None
    results = {kind: MissionResults(kind, adcp_opts.include_glider_vars) for kind in kinds}

    global_meta = ADCPConfig.LoadGlobalMeta(adcp_opts.global_meta_filename)

    var_meta = ADCPConfig.LoadVarMeta(adcp_opts.var_meta_filename)

    dive_nc_filenames: list[pathlib.Path] = []

    if adcp_opts.ncf_files:
        for ff in adcp_opts.ncf_files:
            dive_nc_filenames.append(adcp_opts.mission_dir / ff)
    else:
        for m in adcp_opts.mission_dir.glob("p[0-9][0-9][0-9][0-9][0-9][0-9][0-9].nc"):
            dive_nc_filenames.append(m)
    dive_nc_filenames = sorted(dive_nc_filenames)

    if not dive_nc_filenames:
        log_error(f"No profile netCDF files found in {adcp_opts.mission_dir} - bailing out")
        return 1

    for ncf_name in dive_nc_filenames:
        log_info(f"Processing {ncf_name}")
        ds = ADCPUtils.open_netcdf_file(ncf_name)
        if ds is None:
            continue

        if not param.sg_id:
            param.sg_id = ds.glider

        if not copy_ncattrs:
            for attr in GLOBAL_NC_ATTRS:
                copy_ncattrs[attr] = ds.getncattr(attr)

        if mission_str is None:
            mission_str = ADCPUtils.GetMissionStr(ds).replace(" ", "-").replace("_", "-")

        try:
            dive = read_dive(ds, ncf_name, param, "realtime" in kinds)
        finally:
            ds.close()
        if dive is None:
            continue
        glider, gps, adcp_realtime = dive

        param.time_limits = np.array((np.min(gps.log_gps_time), np.max(gps.log_gps_time)))

        if adcp_realtime is not None:
            result = process_realtime(adcp_realtime, glider, gps, param, weights, adcp_opts.save_details)
            if result is not None:
                results["realtime"].add(glider, result)
                if adcp_opts.save_details:
                    write_details(ncf_name.with_suffix(".hdf5"), "realtime", glider, gps, result)

        if raw_dir is not None and "raw" in kinds:
            result = process_raw(raw_dir, glider, gps, param, weights, adcp_opts.save_details)
            if result is not None:
                results["raw"].add(glider, result)
                if adcp_opts.save_details:
                    write_details(ncf_name.with_name(f"{ncf_name.stem}_raw.hdf5"), "raw", glider, gps, result)

    if mission_str is None:
        log_error("No profile netCDF files could be opened - bailing out")
        return 1

    ret_val = 0
    for kind, mission_results in results.items():
        output_filename = adcp_opts.mission_dir / f"{mission_str}-adcp-{kind}.nc"
        ret_val |= mission_results.write(output_filename, var_meta, global_meta, copy_ncattrs, weights, param)
    return ret_val


if __name__ == "__main__":
    # Force to be in UTC
    os.environ["TZ"] = "UTC"
    time.tzset()
    ret_val = 1
    try:
        ret_val = main()
    except Exception:
        DEBUG_PDB_F()
        log_critical("Unhandled exception in main -- exiting", "exc")

    sys.exit(ret_val)
