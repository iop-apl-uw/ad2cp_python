#! /usr/bin/env python
# -*- python-fmt -*-

## Copyright (c) 2023, 2024, 2025, 2026  University of Washington.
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

"""Basestation extension for building the whole-mission ADCP netCDF file."""

import dataclasses
import pathlib
import pdb
import sys
import time
import traceback
import uuid
from typing import Any

import netCDF4
import numpy as np

# This needs to be imported before the ADCP files to make sure the Logging infrastructure for the basestation
# is picked up instead of that from the ADCP
sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
# ruff: noqa: E402
import BaseOpts
import BaseOptsType
import MakeDiveProfiles
import Utils
import Utils2
from BaseLog import BaseLogger, log_debug, log_error, log_info, log_warning

import ADCPConfig
import ADCPMissionVars
import ADCPUtils

DEBUG_PDB = False


def DEBUG_PDB_F() -> None:
    """Enter the debugger on exceptions."""
    if DEBUG_PDB:
        _, __, traceb = sys.exc_info()
        traceback.print_exc()
        pdb.post_mortem(traceb)


def load_additional_arguments() -> tuple[list[str], dict[str, str], dict[str, BaseOptsType.options_t]]:
    """Defines and extends arguments related to this extension.

    Called by BaseOpts when the extension is set to be loaded.

    Returns:
        A tuple ``(additional_arguments, additional_option_groups, extension_options)``:
            additional_arguments: Names of options, defined elsewhere in BaseOpts,
                that this extension also applies to.
            additional_option_groups: Description for each option_group tag used below.
            extension_options: Options local to this extension.
    """
    return (
        # Add this module to these options defined in BaseOpts
        ["mission_dir", "netcdf_filename"],
        # Description for any option_group tags used below
        {"adcp": "Nortek ADCP processing for realtime data"},
        # Add these options that are local to this extension
        {
            "adcp_var_meta_file": BaseOptsType.options_t(
                pathlib.Path(__file__).parent.joinpath("config/var_meta.yml"),
                {
                    "Base",
                    "BaseADCP",
                    "BaseADCPMission",
                    "BaseParquet",
                    "CTDAdjustment",
                    "MakeDiveProfiles",
                    "Reprocess",
                    "MakeMissionProfile",
                    "MakeMissionTimeSeries",
                    "WholeMissionModel",
                },
                ("--adcp_var_meta_file",),
                BaseOpts.FullPathlib,
                {
                    "help": "ADCP variable metadata configiuration YAML file",
                    "section": "adcp",
                    "option_group": "adcp",
                    "action": BaseOpts.FullPathlibAction,
                },
            ),
            "adcp_global_meta_filename": BaseOptsType.options_t(
                None,
                {
                    "Base",
                    "BaseADCPMission",
                    "MakeDiveProfiles",
                    "Reprocess",
                    "MakeMissionProfile",
                    "MakeMissionTimeSeries",
                },
                ("--adcp_global_meta_filename",),
                BaseOpts.FullPathlib,
                {
                    "help": "ADCP global metadata configiuration YAML file",
                    "section": "adcp",
                    "option_group": "adcp",
                    "action": BaseOpts.FullPathlibAction,
                },
            ),
        },
    )


# Set by the processing for each dive (its GPS window), not a setting: left out of the comparison between dives
PER_DIVE_PARAMS = ("time_limits",)


def read_settings(ds: netCDF4.Dataset, var_meta: dict[str, ADCPConfig.NCVarMeta]) -> dict[str, Any] | None:
    """Reads the processing settings (params and weights) BaseADCP recorded in a dive file.

    Args:
        ds: The open dive netCDF file.
        var_meta: Variable metadata (the settings' netCDF names).

    Returns:
        Setting name -> value (``Params`` fields, then ``Weights``), or None when the file lacks any of them.
    """
    settings: dict[str, Any] = {}
    for cls in (ADCPConfig.Params, ADCPConfig.Weights):
        for f in dataclasses.fields(cls):
            nc_name = var_meta[f.name].nc_varname
            if nc_name not in ds.variables:
                return None
            value = ds.variables[nc_name][:]
            if var_meta[f.name].nc_type == "c":
                settings[f.name] = b"".join(value.compressed()).decode()
            elif np.ndim(value) == 0:
                settings[f.name] = value.item()
            else:
                settings[f.name] = np.asarray(value.filled(np.nan) if np.ma.isMaskedArray(value) else value)
    return settings


def latest_settings(
    dive_settings: dict[int, dict[str, Any]],
) -> tuple[ADCPConfig.Params, ADCPConfig.Weights] | tuple[None, None]:
    """The latest dive's processing settings, for the mission file; warns when other dives' differ.

    Args:
        dive_settings: Each dive's settings, from ``read_settings``.

    Returns:
        The latest dive's params and weights, or (None, None) when no dive recorded them or they don't validate.
    """
    if not dive_settings:
        return None, None
    latest = max(dive_settings)
    newest = dive_settings[latest]

    def same(a: Any, b: Any) -> bool:  # noqa: ANN401 -- a setting: str, number or array
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))

    differ: dict[int, list[str]] = {}
    for dive, settings in sorted(dive_settings.items()):
        names = [k for k, v in settings.items() if k not in PER_DIVE_PARAMS and not same(v, newest[k])]
        if names:
            differ[dive] = names
    if differ:
        names = sorted({n for v in differ.values() for n in v})
        log_warning(
            f"Dives {sorted(differ)} were processed with different settings ({', '.join(names)}) than dive {latest};"
            f" the mission file records dive {latest}'s - reprocess the others to make them match"
        )

    param_names = {f.name for f in dataclasses.fields(ADCPConfig.Params)}
    try:
        params = ADCPConfig.Params(**{k: v for k, v in newest.items() if k in param_names})
        weights = ADCPConfig.Weights(**{k: v for k, v in newest.items() if k not in param_names})
    except Exception:
        log_error(f"Dive {latest}'s recorded settings don't validate - left out of the mission file", "exc")
        return None, None
    return params, weights


def main(
    cmdline_args: list[str] = sys.argv[1:],
    instrument_id: int | None = None,
    base_opts: BaseOpts.BaseOptions | None = None,
    sg_calib_file_name: pathlib.Path | None = None,
    dive_nc_file_names: list[pathlib.Path] | None = None,
    nc_files_created: list[pathlib.Path] | None = None,
    processed_other_files: list[pathlib.Path] | None = None,
    known_mailer_tags: list[str] | None = None,
    known_ftp_tags: list[str] | None = None,
    processed_file_names: list[pathlib.Path] | None = None,
    session: Any = None,  # noqa: ANN401 -- opaque db session object, untyped even in the reference extension template
) -> int:
    """Basestation extension for building the whole-mission ADCP netCDF file.

    Args:
        cmdline_args: Command line arguments, used only if ``base_opts`` is None.
        instrument_id: Unused; accepted for basestation extension interface consistency.
        base_opts: Basestation options. If None, parsed from ``cmdline_args``.
        sg_calib_file_name: Unused; accepted for basestation extension interface consistency.
        dive_nc_file_names: Dive netCDF files to process. If None, collected from
            ``base_opts.mission_dir`` via ``MakeDiveProfiles.collect_nc_perdive_files``.
        nc_files_created: Dive netCDF files created earlier in this run, when called
            as an extension; if empty/None, bails out early (nothing new to add).
        processed_other_files: Unused; accepted for basestation extension interface consistency.
        known_mailer_tags: Unused; accepted for basestation extension interface consistency.
        known_ftp_tags: Unused; accepted for basestation extension interface consistency.
        processed_file_names: Unused; accepted for basestation extension interface consistency.
        session: Unused; accepted for basestation extension interface consistency.

    Returns:
        0 for success (although there may have been individual errors in
            file processing).
        Non-zero for critical problems.
    """
    # pylint: disable=unused-argument
    f_from_cli = False
    if base_opts is None:
        f_from_cli = True
        add_to_arguments, add_option_groups, additional_arguments = load_additional_arguments()

        base_opts = BaseOpts.BaseOptions(
            "Basestation adcp whole mission extensions",
            additional_arguments=additional_arguments,
            add_option_groups=add_option_groups,
            add_to_arguments=add_to_arguments,
            cmdline_args=cmdline_args,
        )

    global DEBUG_PDB
    DEBUG_PDB = base_opts.debug_pdb

    BaseLogger(base_opts, include_time=True)

    # If called as an extension and no new netcdf filename created, bail out
    if not f_from_cli and not nc_files_created:
        return 0

    if f_from_cli:
        dive_nc_file_names = MakeDiveProfiles.collect_nc_perdive_files(base_opts)

    if not dive_nc_file_names:
        return 0

    global_meta = ADCPConfig.LoadGlobalMeta(base_opts.adcp_global_meta_filename)
    var_meta = ADCPConfig.LoadVarMeta(base_opts.adcp_var_meta_file)

    output_filename = pathlib.Path(Utils2.get_mission_timeseries_name(base_opts, basename="adcp_profile_timeseries"))

    global_nc_attrs = [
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
    copy_ncattrs = {}

    # The inverse's outputs, as SGADCP's mission files carry them (ADCPMissionVars). Those added since the first
    # dive files (ad2cp_matlab 2026b, the mission-file parity) are optional: a dive file from before them gets NaNs
    # of the right shape rather than losing its dive. The rest are required.
    mission_vars = {k: v.kind for k, v in ADCPMissionVars.MISSION_VARS.items() if not v.added}
    optional_vars = {k: v.kind for k, v in ADCPMissionVars.MISSION_VARS.items() if v.added}
    missing_optional: set[str] = set()
    # The processing settings each dive file records, by dive
    dive_settings: dict[int, dict[str, Any]] = {}
    no_settings: list[int] = []

    # Extents
    lat_max = -90.0
    lat_min = 90.0
    lon_max = -180.0
    lon_min = 180.0

    # Whole mission accumulators
    depth_grid = None
    mission_dive = []
    mission_lon = []
    mission_lat = []
    mission_temperature = []
    mission_salinity = []

    mission_accums = {v: [] for v in (*mission_vars, *optional_vars)}

    log_info("Started processing")

    # Collect variable from dive files - load into accumulators
    f_adcp_present = False
    for ncf_name in dive_nc_file_names:
        log_debug(f"Processing {ncf_name}")

        ds = Utils.open_netcdf_file(ncf_name, "r", mask_results=True)

        try:
            vars_tmp: dict[str, np.ndarray] = {}
            for var_name in mission_vars:
                vars_tmp[var_name] = ds.variables[var_meta[var_name].nc_varname][:].filled(fill_value=np.nan)
        except KeyError as e:
            msg = f"Could not load {e} from {ncf_name} - skipping"
            if f_adcp_present:
                log_info(msg, max_count=3)
            else:
                log_debug(msg)
            continue
        except Exception:
            log_error(f"Problems with loading {ncf_name}", "exc")
            continue

        f_adcp_present = True

        # Dive numbers a dive file lacks: its own dive, one per value of the variable they index (set below)
        dive_fill = []
        for var_name, kind in optional_vars.items():
            nc_name = var_meta[var_name].nc_varname
            if nc_name in ds.variables:
                vars_tmp[var_name] = ds.variables[nc_name][:].filled(fill_value=np.nan)
                continue
            if ADCPMissionVars.MISSION_VARS[var_name].source == ADCPMissionVars.Source.DIVE:
                dive_fill.append(var_name)
                continue
            missing_optional.add(var_name)
            if kind == ADCPMissionVars.Kind.PROFILE:
                vars_tmp[var_name] = np.full(np.shape(vars_tmp["inverse_profile_velocity_east"]), np.nan)
            elif kind == ADCPMissionVars.Kind.PER_PROFILE:
                vars_tmp[var_name] = np.full(2, np.nan)
            elif kind == ADCPMissionVars.Kind.GLIDER:
                vars_tmp[var_name] = np.full(np.shape(vars_tmp["inverse_time"]), np.nan)
            else:
                vars_tmp[var_name] = np.empty(0)

        try:
            # This is "inverse_profile_depth" - from the profile_vars
            if depth_grid is None:
                depth_grid = ds.variables["ad2cp_inv_profile_depth"][:].filled(fill_value=np.nan)

            glider_dive = ds.variables["trajectory"][:].filled(fill_value=np.nan)[0]
            for var_name in dive_fill:
                like = vars_tmp[ADCPMissionVars.MISSION_VARS[var_name].like]
                vars_tmp[var_name] = np.full(np.size(like), int(glider_dive), dtype=np.int32)
            glider_longitude = ds.variables["longitude"][:].filled(fill_value=np.nan)
            glider_latitude = ds.variables["latitude"][:].filled(fill_value=np.nan)
            glider_temperature = ds.variables["temperature"][:].filled(fill_value=np.nan)
            glider_salinity = ds.variables["salinity"][:].filled(fill_value=np.nan)
            glider_ctd_depth = ds.variables["ctd_depth"][:].filled(fill_value=np.nan)
        except KeyError as e:
            log_warning(f"Could not load {e} from {ncf_name} - skipping")
            continue
        except Exception:
            log_error(f"Problems with loading {ncf_name}", "exc")
            continue

        # The down cast runs to the deepest point, the up cast from it - each has at least that point, so a dive cut
        # short (no up cast) keeps both its columns, as SGADCP's mission files do
        imax = np.argmax(glider_ctd_depth)

        if not copy_ncattrs:
            for attr in global_nc_attrs:
                copy_ncattrs[attr] = ds.getncattr(attr)

        for var_name in vars_tmp:
            mission_accums[var_name].append(vars_tmp[var_name])

        settings = read_settings(ds, var_meta)
        if settings is None:
            no_settings.append(int(glider_dive))
        else:
            dive_settings[int(glider_dive)] = settings

        mission_dive.append(glider_dive)
        mission_dive.append(glider_dive)

        lon_min = min(lon_min, np.nanmin(glider_longitude))
        lon_max = max(lon_max, np.nanmax(glider_longitude))
        lat_min = min(lat_min, np.nanmin(glider_latitude))
        lat_max = max(lat_max, np.nanmax(glider_latitude))

        mission_lon.append(np.nanmean(glider_longitude[: imax + 1]))
        mission_lon.append(np.nanmean(glider_longitude[imax:]))
        mission_lat.append(np.nanmean(glider_latitude[: imax + 1]))
        mission_lat.append(np.nanmean(glider_latitude[imax:]))
        mission_temperature.append(
            ADCPUtils.bindata(glider_ctd_depth[: imax + 1], glider_temperature[: imax + 1], depth_grid)[0]
        )
        mission_temperature.append(ADCPUtils.bindata(glider_ctd_depth[imax:], glider_temperature[imax:], depth_grid)[0])
        mission_salinity.append(
            ADCPUtils.bindata(glider_ctd_depth[: imax + 1], glider_salinity[: imax + 1], depth_grid)[0]
        )
        mission_salinity.append(ADCPUtils.bindata(glider_ctd_depth[imax:], glider_salinity[imax:], depth_grid)[0])

        # TODO - need a similar reduction in depth for the profile variables

    if not f_adcp_present:
        log_info("No ADCP found - finished processing")
        return 0
    if depth_grid is None:
        log_error("No ad2cp_inv_profile_depth in any ADCP dive file - no mission profile")
        return 1

    if missing_optional:
        log_info(
            f"Some dive files predate {', '.join(sorted(missing_optional))} - NaN for those dives;"
            " reprocess them to fill them in"
        )
    mission_vars |= optional_vars
    mission_vars = {k: kind == ADCPMissionVars.Kind.PROFILE for k, kind in mission_vars.items()}

    if no_settings:
        log_info(f"Dive files without the processing settings (ad2cp_param_*/ad2cp_weight_*): dives {no_settings}")
    params, weights = latest_settings(dive_settings)

    mission_var_arrs = {}
    non_nans = []

    for k, is_profile in mission_vars.items():
        try:
            mission_var_arrs[k] = np.hstack(mission_accums[k])
            if is_profile:
                tmp = np.logical_not(np.isnan(mission_var_arrs[k]))
                # log_info(f"{k}:{np.shape(tmp)}:{tmp.dtype}")
                non_nans.append(tmp)
        except ValueError as e:
            log_warning(f"No data found for variable {k} ({e})- skipping")
            continue

    # Find the deepest data for profile
    deepest_i = max(np.nonzero(np.logical_or.reduce(non_nans))[0]) + 1

    # Associate variables with meta data and trim
    # data to the deepest observation
    ad2cp_variable_mapping = {
        "inverse_profile_depth": depth_grid[:deepest_i],
        "inverse_profile_dive": np.hstack(mission_dive),
        "inverse_profile_longitude": np.hstack(mission_lon),
        "inverse_profile_latitude": np.hstack(mission_lat),
    }
    for v, is_profile in mission_vars.items():
        if is_profile:
            ad2cp_variable_mapping[v] = mission_var_arrs[v][:deepest_i, :]
        elif mission_var_arrs[v].size:  # no dive has the time series - leave it out
            ad2cp_variable_mapping[v] = mission_var_arrs[v]

    ad2cp_variable_mapping["profile_temperature"] = np.vstack(mission_temperature).T[:deepest_i, :]
    ad2cp_variable_mapping["profile_salinity"] = np.vstack(mission_salinity).T[:deepest_i, :]

    dso = ADCPUtils.open_netcdf_file(output_filename, "w")
    if dso is None:
        log_error(f"Could not open {output_filename}")
        return 1
    log_info(f"Writing out {output_filename}")

    try:
        ADCPUtils.CreateNCVars(dso, ad2cp_variable_mapping, var_meta)
    except Exception:
        DEBUG_PDB_F()
        log_error(f"Problem stripping creating variables in {output_filename}", "exc")
        dso.close()
        return 1

    if params is not None and weights is not None:
        try:
            ADCPUtils.WriteParamsWeights(dso, weights, params, var_meta)
        except Exception:
            DEBUG_PDB_F()
            log_error(f"Problem creating config variables in {output_filename}", "exc")
            dso.close()
            return 1

    # Add global attributes
    dso.setncattr("geospatial_lon_min", lon_min)
    dso.setncattr("geospatial_lon_max", lon_max)
    dso.setncattr("geospatial_lat_min", lat_min)
    dso.setncattr("geospatial_lat_max", lat_max)

    dso.setncattr("geospatial_vertical_min", np.nanmin(depth_grid[:deepest_i]))
    dso.setncattr("geospatial_vertical_max", np.nanmax(depth_grid[:deepest_i]))

    now_date = time.strftime("%Y-%m-%dT%H:%m:%SZ", time.gmtime(time.time()))
    dso.setncattr("date_created", now_date)
    dso.setncattr("date_modified", now_date)
    dso.setncattr("file_version", "1.0")
    dso.setncattr("uuid", str(uuid.uuid1()))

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

    log_info("Finished processing")
    return 0


if __name__ == "__main__":
    retval = 0
    try:
        retval = main()
    except SystemExit:
        pass
    except Exception:
        if DEBUG_PDB:
            extype, value, tb = sys.exc_info()
            traceback.print_exc()
            pdb.post_mortem(tb)
        sys.stderr.write(f"Exception in main ({traceback.format_exc()})\n")

    sys.exit(retval)
