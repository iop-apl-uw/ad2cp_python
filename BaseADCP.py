# -*- python-fmt -*-

## Copyright (c) 2024, 2025, 2026  University of Washington.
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

"""Basestation extension for per-dive ADCP post-processing."""

import argparse
import dataclasses
import pathlib
import pdb
import shutil
import sys
import traceback

import numpy as np

# This needs to be imported before the ADCP files to make sure the Logging infrastructure for the basestation
# is picked up instead of that from the ADCP
sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
# ruff: noqa: E402
import BaseNetCDF
import BaseOpts
import BaseOptsType
import MakeDiveProfiles
import Utils
from BaseLog import BaseLogger, log_error, log_info
from NcVarMeta import NcVarMeta

import ADCP
import ADCPConfig
import ADCPFiles
import ADCPRaw
import ADCPRealtime
import ADCPUtils

DEBUG_PDB = False


def DEBUG_PDB_F() -> None:
    """Enter the debugger on exceptions."""
    if DEBUG_PDB:
        _, __, traceb = sys.exc_info()
        traceback.print_exc()
        pdb.post_mortem(traceb)


# The alternative to ADCP.track_over_ground (ad2cp_matlab 2026b's flat-earth track, used since 2026-12): a
# geodesic (WGS84, pyproj) dead reckoning of the inverse solution from GPS2 to the final GPS, stepping
# one point at a time. Kept for reference (Geoff); it needs `import netCDF4` and `from pyproj import Geod`.
#
# def GenerateNewLatLons(
#     ds: netCDF4.Dataset, D: ADCPFiles.ADCPInverseResults
# ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
#     """Dead-reckons lat/lon positions between the dive's two GPS fixes using the inverse solution.
#
#     Args:
#         ds: Open dive netCDF dataset, for the GPS fixes.
#         D: Inverse results on the ADCP ensemble time grid, for ocean/glider velocities.
#
#     Returns:
#         A tuple ``(lons, lats, times)`` of dead-reckoned positions and times
#         between the dive's GPS1 and GPS2 fixes.
#     """
#     gps_lons = ds.variables["log_gps_lon"][:]
#     gps_lats = ds.variables["log_gps_lat"][:]
#     gps_times = ds.variables["log_gps_time"][:]
#
#     # TODO - Need to get the lat/lon for the positions before GPS2
#     # Do that by doing a separate inegration starting at GPS1 for the surface drifts and
#     # combining the two vectors
#
#     # i_dive = np.logical_and(gps_times[1] <= D.time, D.time <= gps_times[2])
#     i_dive = np.logical_and(D.time >= gps_times[1], D.time <= gps_times[2])
#     total_speed = D.UVocn_solution[i_dive] + D.UVttw_solution[i_dive]
#     duration = np.hstack((D.time[i_dive][0] - gps_times[1], np.diff(D.time[i_dive])))
#
#     # pdb.set_trace()
#     azimuths = np.degrees(np.pi / 2.0 - np.angle(total_speed))
#     distances = np.abs(total_speed) * duration
#
#     geod = Geod(ellps="WGS84")
#     lons = [gps_lons[1]]
#     lats = [gps_lats[1]]
#     times = [gps_times[1]]
#     # Needs to be one point at a time in a loop
#     for ii in range(len(azimuths)):
#         lon, lat, _ = geod.fwd(lons[-1], lats[-1], azimuths[ii], distances[ii])
#         lons.append(lon)
#         lats.append(lat)
#         times.append(D.time[i_dive][ii])
#     lons.append(gps_lons[2])
#     lats.append(gps_lats[2])
#     times.append(gps_times[2])
#
#     # Perform quick back check - from the test data,
#     # log_info("Check for lat/lon calculation")
#     # for ii in range(len(lons) - 1):
#     #    _, _, dist = geod.inv(lons[ii], lats[ii], lons[ii + 1], lats[ii + 1])
#     #    log_info(f"{ii}:{dist}")
#     az, _, dist = geod.inv(lons[0], lats[0], lons[-2], lats[-2])
#     last_az, _, last_dist = geod.inv(lons[0], lats[0], lons[-1], lats[-1])
#     log_info(f"{az:.2f}:{dist:.2f} {last_az:.2f}:{last_dist:.2f}")
#
#     # Using 2d local approximation
#     # m_per_deg = 111120.0
#     # lon_fac = np.cos(np.radians((gps_lats[1] + gps_lats[2]) / 2))
#
#     # alt_lons = [gps_lons[1]]
#     # alt_lats = [gps_lats[1]]
#     # alt_times = [gps_times[1]]
#     # for ii in range(len(total_speed)):
#     #     lon, lat, _ = geod.fwd(alt_lons[-1], alt_lats[-1], azimuths[ii], distances[ii])
#     #     alt_lons.append(alt_lons[-1] + total_speed[ii].real * duration[ii] / m_per_deg * lon_fac)
#     #     alt_lats.append(alt_lats[-1] + total_speed[ii].imag * duration[ii] / m_per_deg)
#     #     alt_times.append(D.time[i_dive][ii])
#     # alt_lons.append(gps_lons[2])
#     # alt_lats.append(gps_lats[2])
#     # alt_times.append(gps_times[2])
#
#     # for ii in range(len(lons) - 1):
#     #     _, _, dist = geod.inv(alt_lons[ii], alt_lats[ii], alt_lons[ii + 1], alt_lats[ii + 1])
#     #     log_info(f"{ii}:{dist}")
#
#     return (np.array(lons), np.array(lats), np.array(times))


def convert_to_base_meta(var_meta_d: ADCPConfig.NCVarMeta, nc_info: tuple[str, ...], f_include: bool) -> NcVarMeta:
    """Converts an adcp var_meta entry to the basestation's netCDF variable declaration.

    Args:
        var_meta_d: adcp netCDF variable metadata to convert.
        nc_info: Basestation sensor dim info tuple, passed through unchanged.
        f_include: Whether this variable should be included by default in
            MakeMissionTimeSeries/MakeMissionProfile output.

    Returns:
        The declaration, for the basestation's ``netcdf_metadata_adds`` dict. Optional
        attributes that aren't set in var_meta.yml are left out.
    """
    attribs_d = {}

    for k, v in iter(var_meta_d.nc_attribs):
        if v is None:
            # An optional attribute that isn't set - netCDF4 can't write None
            continue
        if k == "FillValue":
            attribs_d["_FillValue"] = v
        else:
            attribs_d[k] = v

    # MMT and MMP require the time vector to be marked as "included"
    return NcVarMeta(
        include_in_mission_profile=f_include,
        nc_data_type=var_meta_d.nc_type,
        attributes=attribs_d,
        dims=nc_info,
    )


def init_extension(
    module_name: str, base_opts: BaseOpts.BaseOptions | None = None, init_dict: dict | None = None
) -> int:
    """Registers ADCP inverse-solution netCDF metadata with the basestation, for MMT/MMP.

    Args:
        module_name: This extension's module name, used as the key into ``init_dict``.
        base_opts: Basestation options; ``base_opts.adcp_var_meta_file`` is used to load the var_meta.
        init_dict: Basestation's per-extension init dict, updated in place with
            this extension's ``netcdf_metadata_adds``.

    Returns:
        -1 for an error in processing, 0 for success.
    """
    # The only purpose of this function is to add metadata into the basestation's system to
    # allow MakeMissionTimeSeries and MakeMisionProfile to incorporte and act on the
    # ADCP timeseries solutions (along to plotting of those solutions).

    # Plotting for the ADCP profile solutions are handled by a dedicated
    # Basestation plotting routine.  This is because MMT and MMP work strictly on timeseries
    # data.

    # List of possible variables and which are included in MMT and MMP by default
    ad2cp_vars = {
        # Timeseries data - adcp solutions at the gliders position
        "inverse_time": True,  # Note: this has to be True, as it is required my MMP to do binning
        "inverse_depth": True,
        "inverse_ocean_velocity_north": True,
        "inverse_ocean_velocity_east": True,
        "inverse_glider_velocity_north": False,
        "inverse_glider_velocity_east": False,
        "inverse_ocean_velocity_vertical": False,
        "inverse_glider_velocity_vertical": False,
    }

    if init_dict is None:
        log_error("No datafile supplied for init_extension - version mismatch?")
        return -1
    if base_opts is None:
        log_error("No base_opts supplied for init_extension - version mismatch?")
        return -1

    var_meta = ADCPConfig.LoadVarMeta(base_opts.adcp_var_meta_file)

    # CONSIDER - this should data driven from the above list
    # hardcode it for now
    BaseNetCDF.register_sensor_dim_info(
        "ad2cp_inv_glider_point_info",
        "ad2cp_inv_glider_point",
        "ad2cp_inv_glider_time",  # A time variable must be registered for MMP to run - see note on "inverse_time" above
        True,
        # If an instrumnent varaible is need, change to and see note below "ad2cp_inv_glider",
        None,
    )

    adds_dict = {
        #
        # Something like this could be added if an instrument variable were needed
        #
        # "ad2cp_inv_glider": NcVarMeta(
        #     include_in_mission_profile=False,
        #     nc_data_type="c",
        #     attributes={
        #         # "long_name": "underway thermosalinograph",
        #         # "nodc_name": "thermosalinograph",
        #         # "make_model": "unpumped RBR Legato",
        #     },
        #     dims=BaseNetCDF.nc_scalar,
        # ),  # always scalar
    }
    for var_name, f_include in ad2cp_vars.items():
        new_md = convert_to_base_meta(
            var_meta[var_name],
            ("ad2cp_inv_glider_point_info",),
            f_include,
        )
        adds_dict[var_meta[var_name].nc_varname] = new_md

    init_dict[module_name] = {
        "netcdf_metadata_adds": adds_dict,
    }
    return 0


def with_previous_dives(dive_nc_file_names: list[pathlib.Path]) -> list[pathlib.Path]:
    """Adds each dive's previous dive's netCDF file (when it exists) to a list of dive files.

    For next_dive_gps 2: the previous dive is redone with this dive's GPS2, now that this dive's file exists.

    Args:
        dive_nc_file_names: Dive netCDF files (p<sg><dive>.nc).

    Returns:
        The files and their previous dives', each once, sorted.
    """
    files = {pathlib.Path(f) for f in dive_nc_file_names}
    for f in list(files):
        prefix, dive = f.stem[:-4], f.stem[-4:]
        if not dive.isdigit():
            continue
        previous = f.with_name(f"{prefix}{int(dive) - 1:04d}.nc")
        if int(dive) > 0 and previous.exists():
            files.add(previous)
    return sorted(files)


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
            "adcp_config_file": BaseOptsType.options_t(
                "",
                {
                    "Base",
                    "BaseADCP",
                    "Reprocess",
                    "MakeMissionProfile",
                    "MakeDiveProfiles",
                    "MakeMissionTimeSeries",
                },
                ("--adcp_config_file",),
                BaseOpts.FullPathlib,
                {
                    "help": "ADCP configiuration YAML file",
                    "section": "adcp",
                    "option_group": "adcp",
                    "action": BaseOpts.FullPathlibAction,
                },
            ),
            "adcp_var_meta_file": BaseOptsType.options_t(
                pathlib.Path(__file__).parent.joinpath("config/var_meta.yml"),
                {
                    "Base",
                    "BaseADCP",
                    "BaseADCPMission",
                    "BaseParquet",
                    "CTDAdjustment",
                    "Reprocess",
                    "MakeDiveProfiles",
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
            "adcp_include_frame_vel": BaseOptsType.options_t(
                False,
                {
                    "Base",
                    "BaseADCP",
                    "Reprocess",
                    "MakeDiveProfiles",
                    "MakeMissionProfile",
                    "MakeMissionTimeSeries",
                },
                ("--adcp_include_frame_vel",),
                bool,
                {
                    "help": "Include the realtime data adcp frame co-ordinates",
                    "section": "adcp",
                    "option_group": "adcp",
                    "action": argparse.BooleanOptionalAction,
                },
            ),
            "adcp_include_updated_latlon": BaseOptsType.options_t(
                True,
                {
                    "Base",
                    "BaseADCP",
                    "MakeDiveProfiles",
                    "Reprocess",
                    "MakeMissionProfile",
                    "MakeMissionTimeSeries",
                },
                ("--adcp_include_updated_latlon",),
                bool,
                {
                    "help": "Include the glider's lat/lon from the ADCP inverse's track over ground (on by default)",
                    "section": "adcp",
                    "option_group": "adcp",
                    "action": argparse.BooleanOptionalAction,
                },
            ),
        },
    )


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
) -> int:
    """Basestation extension for running ADCP processing.

    Args:
        cmdline_args: Command line arguments, used only if ``base_opts`` is None.
        instrument_id: Unused; accepted for basestation extension interface consistency.
        base_opts: Basestation options. If None, parsed from ``cmdline_args``.
        sg_calib_file_name: Unused; accepted for basestation extension interface consistency.
        dive_nc_file_names: Dive netCDF files to process. If None, collected from
            ``base_opts.mission_dir`` or ``nc_files_created``.
        nc_files_created: Dive netCDF files created by MakeDiveProfiles in this run,
            when called as an extension. In/out: with next_dive_gps 2, the previous dive's file, once
            redone, is appended, so the basestation gives it the per-dive steps (plots, parquet, ...) too.
        processed_other_files: Unused; accepted for basestation extension interface consistency.
        known_mailer_tags: Unused; accepted for basestation extension interface consistency.
        known_ftp_tags: Unused; accepted for basestation extension interface consistency.
        processed_file_names: Unused; accepted for basestation extension interface consistency.

    Returns:
        0 for success (although there may have been individual errors in
            file processing).
        Non-zero for critical problems.
    """
    # pylint: disable=unused-argument
    if base_opts is None:
        add_to_arguments, add_option_groups, additional_arguments = load_additional_arguments()
        base_opts = BaseOpts.BaseOptions(
            "Basestation extension for processing ADCP data files",
            additional_arguments=additional_arguments,
            add_option_groups=add_option_groups,
            add_to_arguments=add_to_arguments,
            cmdline_args=cmdline_args,
        )

    global DEBUG_PDB
    DEBUG_PDB = base_opts.debug_pdb

    BaseLogger(base_opts)  # initializes BaseLog

    if ADCPUtils.check_versions():
        return 1

    if not base_opts.mission_dir and hasattr(base_opts, "netcdf_filename") and base_opts.netcdf_filename:
        # Called from CLI with a single argument
        dive_nc_file_names = [base_opts.netcdf_filename]
    elif base_opts.mission_dir:
        if nc_files_created is not None:
            # Called from MakeDiveProfiles as extension
            dive_nc_file_names = nc_files_created
        elif not dive_nc_file_names:
            # Called from CLI to process whole mission directory
            # Collect up the possible files
            dive_nc_file_names = MakeDiveProfiles.collect_nc_perdive_files(base_opts)
    else:
        log_error("Either mission_dir or netcdf_file must be specified")
        return 1

    # Read the config file
    param, weights = ADCPConfig.ProcessConfigFile(base_opts.adcp_config_file)
    if param is None or weights is None:
        return 1

    var_meta = ADCPConfig.LoadVarMeta(base_opts.adcp_var_meta_file)

    # The previous dives redone here, reported back through nc_files_created
    redone: set[pathlib.Path] = set()
    if param.next_dive_gps == 2 and nc_files_created is not None:
        # In real time: dive N-1 was processed before dive N's file (and its GPS2) existed - redo it
        given = {pathlib.Path(f) for f in nc_files_created}
        dive_nc_file_names = with_previous_dives(dive_nc_file_names)
        redone = {f for f in dive_nc_file_names if f not in given}

    for dive_nc_file_name in dive_nc_file_names:
        # TODO - remove when collect_nc_perdive_files is converted to pathlib
        dive_nc_file_name = pathlib.Path(dive_nc_file_name)

        try:
            ds = Utils.open_netcdf_file(dive_nc_file_name)
        except Exception:
            log_error(f"Failed to open {dive_nc_file_name} - skipping update", "exc")
            continue

        if "ad2cp_time" not in ds.variables and "cp_time" not in ds.variables:
            ds.close()
            continue

        log_info(f"Processing {dive_nc_file_name}")

        if not param.sg_id:
            param.sg_id = ds.glider

        # Read real-time
        try:
            glider, gps, adcp_realtime = ADCPFiles.ADCPReadSGNCF(ds, dive_nc_file_name, param)
        except ADCPFiles.MissingDiveData as e:
            # The dive file lacks the glider data the inverse needs (e.g. a partial
            # file from a failed MakeDiveProfiles run) - say what, not a traceback
            log_error(e.args[0])
            ds.close()
            continue
        except Exception:
            DEBUG_PDB_F()
            log_error("Problem loading data", "exc")
            ds.close()
            continue

        param.time_limits = np.array((np.min(gps.log_gps_time), np.max(gps.log_gps_time)))

        # Transform velocites to instrument frame
        try:
            ADCPRealtime.TransformToInstrument(adcp_realtime, glider, param)
        except Exception:
            DEBUG_PDB_F()
            log_error("Problem transforming compass data", "exc")
            ds.close()
            continue

        # Clean up adcp data
        try:
            if ADCP.CleanADCP(adcp_realtime, glider, param) is None:
                log_error("Failed cleaning realtime adcp data")
                continue
        except Exception:
            DEBUG_PDB_F()
            log_error("Problem cleaning realtime adcp data", "exc")
            ds.close()
            continue

        if not ADCP.enough_for_inverse(adcp_realtime):
            ds.close()
            continue

        # The near-glider time series, from the cleaned data before the inverse (ad2cp_matlab 2026b)
        timeseries = ADCPRaw.near_glider_timeseries(adcp_realtime)

        # Perfrom inverse
        try:
            D, profile, variables_for_plot, inverse_tmp = ADCP.Inverse(adcp_realtime, gps, glider, weights, param, {})
            ADCPRaw.add_speed_ttw(timeseries, D)
            track = ADCP.track_over_ground(D, glider, gps)
        except Exception:
            DEBUG_PDB_F()
            log_error("Problem performing inverse calculation", "exc")
            ds.close()
            continue

        # U == EW == real
        # V == NS == imag

        # This table drives the output in the netcdf file.  Keys here, are the keys in the
        # var_meta dict loaded in from yml
        ad2cp_variable_mapping = {
            # Glider time variables
            # Time for each solution
            "inverse_time": D.time,
            # Depth of glider
            "inverse_depth": D.Z0,
            # Inverse solution of horizontal ocean velocity at the location of the glider.
            "inverse_ocean_velocity_north": D.UVocn_solution.imag,
            "inverse_ocean_velocity_east": D.UVocn_solution.real,
            # Inverse solution of the total glider velocity (throught the water + ocean drift)
            # "inverse_glider_total_velocity_north": D.UVveh_solution.imag,
            # "inverse_glider_total_velocity_east": D.UVveh_solution.real,
            # Inverse solution of horizontal glider velocity through the water
            "inverse_glider_velocity_north": D.UVttw_solution.imag,
            "inverse_glider_velocity_east": D.UVttw_solution.real,
            # Inverse solution of vertical glider velocity at the location of the glider
            "inverse_ocean_velocity_vertical": D.Wocn_solution,
            # Inverse solution of vertical ocean velocity at the location of the glider
            "inverse_glider_velocity_vertical": D.Wttw_solution,
            # ADCP profile variables
            "inverse_profile_depth": profile.z,
            "inverse_profile_velocity_north": profile.UVocn.imag,
            "inverse_profile_velocity_east": profile.UVocn.real,
            "inverse_profile_velocity_vertical": profile.Wocn,
            # ad2cp_matlab 2026b: profiles of the measurements in the glider's frame
            "inverse_profile_amplitude": profile.A,
            "inverse_profile_shear_x": profile.SH_x,
            "inverse_profile_shear_y": profile.SH_y,
            "inverse_profile_shear_z": profile.SH_z,
            "inverse_profile_near_velocity_x": profile.UH_x,
            "inverse_profile_near_velocity_y": profile.UH_y,
            "inverse_profile_near_velocity_vertical": profile.W,
            "inverse_profile_pitch": profile.pitch,
            "inverse_profile_mean_heading": profile.mean_heading,
            # The near-glider time series
            "timeseries_time": timeseries.time,
            "timeseries_velocity_x": timeseries.Ux,
            "timeseries_velocity_y": timeseries.Uy,
            "timeseries_velocity_z": timeseries.Uz,
            "timeseries_speed_ttw": timeseries.speed_ttw_solution,
        }
        # The track over ground, on the inverse's time grid (inverse_time)
        for f in dataclasses.fields(ADCPFiles.TrackOverGround):
            ad2cp_variable_mapping[f"inverse_track_{f.name}"] = track[f.name]

        if base_opts.adcp_include_frame_vel:
            # ADCP velocities in glider frame coordinates
            ad2cp_variable_mapping |= {
                "ad2cp_frame_Ux": adcp_realtime.Ux,
                "ad2cp_frame_Uy": adcp_realtime.Uy,
                "ad2cp_frame_Uz": adcp_realtime.Uz,
                "ad2cp_frame_time": adcp_realtime.time,
            }

        # Updated lat/lon values: the inverse solution's track over ground (ad2cp_matlab 2026b). The geodesic
        # GenerateNewLatLons above is the alternative:
        #     new_lons, new_lats, new_times = GenerateNewLatLons(ds, D)
        #     "ad2cp_longitude": new_lons[1:-1], "ad2cp_latitude": new_lats[1:-1],
        #     "ad2cp_lonlat_time": new_times[1:-1],
        # (its returns include the starting and ending GPS positions, dropped when written)
        if base_opts.adcp_include_updated_latlon:
            ad2cp_variable_mapping |= {
                "ad2cp_longitude": track.longitude_solution,
                "ad2cp_latitude": track.latitude_solution,
                "ad2cp_lonlat_time": D.time,
            }

        strip_meta = {}
        for key_n in ad2cp_variable_mapping:
            strip_meta[key_n] = var_meta[key_n]
        for key_n in weights.keys():  # noqa: SIM118
            strip_meta[key_n] = var_meta[key_n]
        for key_n in param.keys():  # noqa: SIM118
            strip_meta[key_n] = var_meta[key_n]

        # Create temporary output netcdf file
        tmp_filename = dive_nc_file_name.with_suffix(".tmpnc")
        try:
            dso = Utils.open_netcdf_file(tmp_filename, "w")
        except Exception:
            log_error(f"Failed to open tempfile {tmp_filename} - skipping update to {dive_nc_file_name}", "exc")
            ds.close()
            continue

        try:
            ADCPUtils.StripVars(ds, dso, strip_meta)
        except Exception:
            DEBUG_PDB_F()
            log_error(f"Problem stripping old variables from {dive_nc_file_name}", "exc")
            ds.close()
            continue

        try:
            ADCPUtils.CreateNCVars(dso, ad2cp_variable_mapping, var_meta)
        except Exception:
            DEBUG_PDB_F()
            log_error(f"Problem stripping creating variables in {tmp_filename}", "exc")
            ds.close()
            dso.close()
            continue
            # Write out config
        try:
            ADCPUtils.WriteParamsWeights(dso, weights, param, var_meta)
        except Exception:
            DEBUG_PDB_F()
            log_error(f"Problem creating config variables in {tmp_filename}", "exc")
            dso.close()
            return 1

        ds.close()
        dso.sync()
        dso.close()
        shutil.move(tmp_filename, dive_nc_file_name)
        if dive_nc_file_name in redone and nc_files_created is not None:
            nc_files_created.append(dive_nc_file_name)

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
        sys.stderr.write(f"Exception in main {traceback.format_exc()}\n")

    sys.exit(retval)
