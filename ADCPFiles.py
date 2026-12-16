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

"""ADCPFiles.py - Routines to process Seaglider ADCP files."""

import collections
import pathlib
import sys
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

import h5py
import netCDF4
import numpy as np
import numpy.typing as npt
import scipy as sp

import ADCPConfig
import ADCPUtils
import ExtendedDataClass

if "BaseLog" in sys.modules:
    from BaseLog import log_error, log_info, log_warning  # ty: ignore[import-not-found]
else:
    from ADCPLog import log_error, log_info, log_warning


class MissingDiveData(KeyError):
    """A dive file lacks glider data the ADCP processing needs, so the dive is skipped.

    A KeyError, so callers that already skip a dive on KeyError (SGADCP) keep
    doing so. args[0] is the full message, naming the file and what's missing.
    """


def fetch_var(x: netCDF4.Variable) -> Any:  # noqa: ANN401 -- genuinely dynamic: scalar or ndarray depending on x.shape
    """Fetches a netCDF variable's data, filling in FillValue with NaN for arrays.

    Args:
        x: netCDF variable to read.

    Returns:
        The variable's singleton value if ``x`` has an empty shape, otherwise an
        ndarray of its full contents with ``FillValue`` entries replaced by NaN.
    """
    # For netCDF4 datasets, singletons have an empty tuple for the shape
    if not x.shape:
        # Singleton
        return x[0]
    else:
        # Array
        tmp = x[:]
        if "FillValue" in x.ncattrs():
            # Generally, unneeded since by default, the _FillValue for seaglider netcdf files is
            # NaN
            tmp[tmp == x.getncattr("FillValue")] = np.nan
        return tmp
    return x


class SaveToHDF5:
    """Mixin adding HDF5 persistence to a dataclass, for debug output."""

    def save_to_hdf5(self, group_name: str, hdf: h5py.File) -> None:
        """Persists the dataclass fields to a group in a HDF5 file.

        Args:
            group_name: Name of the group to create in ``hdf`` and write fields into.
            hdf: Open HDF5 file to write into.
        """
        grp = hdf.create_group(group_name)
        for var_n in self.__dataclass_fields__:  # ty: ignore[unresolved-attribute]
            d = getattr(self, var_n)
            if sp.sparse.issparse(d):
                d = d.todense()
            grp.create_dataset(var_n, data=d)


map_t = collections.namedtuple("map_t", ("int_name", "map_func", "required"))


@dataclass
class ADCPRealtimeData(ExtendedDataClass.ExtendedDataClass, SaveToHDF5):
    """ADCP Realtime data from the seaglider netcdf file."""

    #
    # From current dive netcdf file
    #

    # Velocities in earth co-ordinates - as reported by instrument
    U0: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    V0: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    W0: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # Compass output from ADCP
    pitch: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    roll: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    heading: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    pressure: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    time: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))

    # ADCP's sound velocity, later glider's soundvelocty interpolated on the adcp grid
    Svel: float | npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))

    blanking: float = 0
    cellSize: float = 0
    coordinateSystem: float = 0  # ENU coordinate, 1 xyz, 2 beam

    #
    # Derived/calculated
    #

    # Velocities in earth co-ordinates (changed during cleanup)
    U: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    V: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    W: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # Velocities in instrument frame co-ordinates
    Ux: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    Uy: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    Uz: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # the Z component of (0,0,1) vector transformed
    TiltFactor: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # Tilt factor for the AD2CP's beams, which are optimized for a pitch of 17.4 degrees (the max tilt mask's test)
    TiltFactor_ad2cp: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # Ranges of each cell
    Range: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # Depth - either from ADCP or from glider - switch dependent
    Z0: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # Depth for each cell for each ensemble
    Z: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # Raw data only: beam correlation and amplitude, averaged over the beams (cells x ensembles)
    C: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty((0, 0))))
    A: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty((0, 0))))

    # Load varaibles from netcdf files
    def adcp_namemapping(self, prefix: str) -> dict[str, map_t]:
        """Builds the mapping from output variable name to netCDF variable/loader for this instrument.

        Args:
            prefix: netCDF variable name prefix for this ADCP instrument (e.g. ``"ad2cp"`` or ``"cp"``).

        Returns:
            Mapping of output variable name to a ``map_t`` describing the source
            netCDF variable name, the loader function to apply, and whether it's required.
        """
        ret_dict = {
            f"{prefix}_velX": map_t("U", lambda x: fetch_var(x).T, True),
            f"{prefix}_velY": map_t("V", lambda x: fetch_var(x).T, True),
            f"{prefix}_velZ": map_t("W", lambda x: fetch_var(x).T, True),
            f"{prefix}_pitch": map_t("pitch", fetch_var, True),
            f"{prefix}_roll": map_t("roll", fetch_var, True),
            f"{prefix}_heading": map_t("heading", fetch_var, True),
            f"{prefix}_cellSize": map_t("cellSize", fetch_var, True),
            f"{prefix}_coordinateSystem": map_t("coordinateSystem", fetch_var, False),
            f"{prefix}_blanking": map_t("blanking", fetch_var, True),
            f"{prefix}_pressure": map_t("pressure", fetch_var, True),
            f"{prefix}_time": map_t("time", fetch_var, True),
            # "ad2cp_foobar": map_t("foobar", fetch_var),  # for testing
        }
        # Ignore for the logdev adcp version
        # TODO - this is probably unneed as we take the sound velocity from the glider
        if prefix == "ad2cp":
            ret_dict[f"{prefix}_soundspeed"] = map_t("Svel", lambda x: fetch_var(x) / 10.0, True)
        return ret_dict

    def set_tilt_factors(self, up_looking: bool) -> None:
        """Sets TiltFactor and TiltFactor_ad2cp from the pitch and roll.

        Args:
            up_looking: The ADCP looks up (TiltFactor is negative for a down-looking one).
        """
        # Tilt factor : the Z component of (0,0,1) vector transformed
        # adcp_realtime.TiltFactor =  cos(pi*adcp_realtime.pitch/180).*cos(pi*adcp_realtime.roll/180);
        self.TiltFactor = np.cos(np.pi * self.pitch / 180.0) * np.cos(np.pi * self.roll / 180)
        if not up_looking:
            self.TiltFactor *= -1.0
        # AD2CP Tilt factor : Nortek ad2cp is optimized for pitch of 17.4 degrees (same sign up- or down-looking)
        # adcp_realtime.TiltFactor_ad2cp =
        #   cos(pi*(adcp_realtime.pitch-sign(adcp_realtime.pitch)*17.4)/180).*cos(pi*adcp_realtime.roll/180);
        self.TiltFactor_ad2cp = np.cos(np.pi * (self.pitch - np.sign(self.pitch) * 17.4) / 180.0) * np.cos(
            np.pi * self.roll / 180.0
        )

    def init(self, ds: netCDF4.Dataset, ncf_name: pathlib.Path, params: ADCPConfig.Params) -> None:
        """Loads ADCP realtime variables from a dive netCDF file into this instance.

        Args:
            ds: Open dive netCDF dataset to read variables from.
            ncf_name: Path to ``ds``, used only for error messages.
            params: Inverse processing parameters (used to orient ``TiltFactor``).

        Raises:
            KeyError: If neither ``ad2cp_time`` nor ``cp_time`` is present in ``ds``,
                or if a required variable for the detected instrument is missing.
        """
        # Load variables from dataset
        if "ad2cp_time" in ds.variables:
            prefix = "ad2cp"
        elif "cp_time" in ds.variables:
            prefix = "cp"
        else:
            raise KeyError(f"Neither ad2cp_time nor cp_time in {ncf_name}")

        # for var_n in self.adcp_namemapping(prefix):
        #     if var_n not in ds.variables:
        #         raise KeyError(f"Could not find {var_n} in {ncf_name}")
        #     self[self.adcp_namemapping(prefix)[var_n][0]]
        #         = self.adcp_namemapping(prefix)[var_n][1](ds.variables[var_n])

        for var_n, (int_name, map_func, required) in self.adcp_namemapping(prefix).items():
            if var_n not in ds.variables:
                if required:
                    raise KeyError(f"Could not find {var_n} in {ncf_name}")
                else:
                    continue
            self[int_name] = map_func(ds.variables[var_n])

        self.set_tilt_factors(params.up_looking)
        # adcp_realtime.Range = (1:size(adcp_realtime.U,1))'*adcp_realtime.cellSize/1000+adcp_realtime.blanking/100;
        self.Range = np.arange(1, np.shape(self.U)[0] + 1) * self.cellSize / 1000.0 + self.blanking / 100.0


@dataclass
class GPSData(ExtendedDataClass.ExtendedDataClass, SaveToHDF5):
    """Glider data from the seaglider netcdf file."""

    log_gps_time: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    #
    # Derived/calculated
    #

    # GPS lat/lon on a complex plane - relative to LL0 once SGData.init has run (latlon2xy shifts it in place)
    LL: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    # The origin: the last fix before the dive, as lon + 1j*lat (set by SGData.init)
    LL0: np.complex128 | None = None
    # Distance from origin point on complex plane
    XY: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))


@dataclass
class SGData(ExtendedDataClass.ExtendedDataClass, SaveToHDF5):
    """Glider data from the seaglider netcdf file and derived values."""

    # From the current dives netcdf file
    dive: int = 0
    longitude: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    latitude: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # longitude_gsm: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # latitude_gsm: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    ctd_depth: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    ctd_time: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    temperature: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    salinity: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    speed: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    vert_speed: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    speed_gsm: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    vert_speed_gsm: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    sound_velocity: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    log_gps_time: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    log_gps_lat: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    log_gps_lon: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # CONSIDER - rename to sg_time or eng_time for clarity
    time: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    eng_head: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    eng_pitchAng: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    eng_rollAng: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    magnetic_variation: float = 0
    # NaN when the dive has none, or the gsm speeds are used (as ad2cp_matlab 2025b)
    depth_avg_curr_east: float = np.nan
    depth_avg_curr_north: float = np.nan

    #
    # Derived/Calulated/Gathered from other dives
    #

    #  horizontal velocity of glider, with DAC in it, in ENU coordinate
    UV0: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    #   vertical velocity of glider, from dp/dp
    W0: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # horizontal velocity of glider, without DAC in it, in ENU coordinate
    UV1: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # total horizontal displacement of the glider, with DAC, from the active model.
    xy: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))

    # vertical speed of the glider from active model
    Wmod: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # Time for last GPS fix before dive
    time0: np.float64 = np.float64(0)
    # Time for first GPS fix after dive
    time1: np.float64 = np.float64(0)

    def load_vars(self) -> list[str]:
        """Lists the variables to be loaded from the netcdf file.

        Returns:
            Names of the netcdf/instance variables loaded by ``init``.
        """
        return [
            "dive",
            "longitude",
            "latitude",
            # "longitude_gsm",
            # "latitude_gsm",
            "ctd_depth",
            "ctd_time",
            "temperature",
            "salinity",
            "speed",
            "vert_speed",
            "speed_gsm",
            "vert_speed_gsm",
            "sound_velocity",
            "log_gps_time",
            "log_gps_lat",
            "log_gps_lon",
            "time",
            "eng_head",
            "eng_pitchAng",
            "eng_rollAng",
            "magnetic_variation",
            "depth_avg_curr_east",
            "depth_avg_curr_north",
        ]

    @staticmethod
    def uses_gsm(param: ADCPConfig.Params, available: Collection[str]) -> bool:
        """Whether the glider's speeds come from the gsm rather than the flight model, as ad2cp_matlab_files.m.

        ``strcmp(param.VEHICLE_MODEL,'gsm') || (~isfield(glider,'speed') && isfield(glider,'speed_gsm'))``: the
        gsm when asked for, or when the dive has no flight model speed but has the gsm's (2025b).

        Args:
            param: Inverse processing parameters (the vehicle model asked for).
            available: The dive file's variable names.

        Returns:
            True for the gsm speeds.
        """
        return param.VEHICLE_MODEL == "gsm" or ("speed" not in available and "speed_gsm" in available)

    def required_vars(self, param: ADCPConfig.Params, available: Collection[str]) -> list[str]:
        """Lists the dive file variables the ADCP processing can't do without.

        The rest of load_vars() is optional: position, temperature and salinity
        only feed mission-level products, the other vehicle model's speeds go
        unused, eng_pitchAng/eng_rollAng are only used with use_glider_compass
        on instrument-frame data, the depth-averaged current only with
        W_MODEL_DAC, and without sound_velocity the sound-speed correction is
        skipped (2025b). A dive without them is still processed.

        Args:
            param: Inverse processing parameters (the vehicle model asked for).
            available: The dive file's variable names (a dive without the flight model's speeds uses the gsm's).

        Returns:
            Variable names, with "trajectory" standing in for ``dive``.
        """
        speeds = ["speed_gsm", "vert_speed_gsm"] if self.uses_gsm(param, available) else ["speed", "vert_speed"]
        return [
            "trajectory",
            "ctd_time",
            "ctd_depth",
            "time",
            "eng_head",
            "magnetic_variation",
            "log_gps_time",
            "log_gps_lat",
            "log_gps_lon",
            *speeds,
        ]

    def init(self, ds: netCDF4.Dataset, ncf_name: pathlib.Path, param: ADCPConfig.Params, gps: GPSData) -> None:
        """Loads glider variables from a dive netCDF file and derives GPS/flight-model quantities.

        Also updates ``gps`` in place: sets ``LL``/``log_gps_time`` from this dive
        (and the next dive's first GPS fix, if available), and derives ``XY``, this
        instance's ``time0``/``time1``/``Wmod``/``UV1``.

        Args:
            ds: Open dive netCDF dataset to read variables from.
            ncf_name: Path to ``ds``, used to locate the next dive's netCDF file.
            param: Inverse processing parameters (selects the vehicle flight model).
            gps: GPS data for the dive, updated in place.

        Raises:
            MissingDiveData: The dive lacks a required variable (e.g. no CTD
                results after MakeDiveProfiles bailed out - sg267's dead Legato),
                or has no GPS fix before or after the dive.
        """
        missing = [v for v in self.required_vars(param, ds.variables) if v not in ds.variables]
        if missing:
            raise MissingDiveData(f"{ncf_name.name}: no {', '.join(missing)} - skipping ADCP processing for this dive")

        absent_optional = []
        for var_n in self.load_vars():
            v = self[var_n]
            if var_n != "dive" and var_n not in ds.variables:
                # Optional - required ones were checked above. Arrays stay empty, scalars NaN.
                absent_optional.append(var_n)
                continue
            if isinstance(v, np.ndarray):
                try:
                    self[var_n] = ds.variables[var_n][:]
                except Exception:
                    log_error(f"Failed to load {var_n} from {ncf_name}", "exc")
                    continue
                if var_n.endswith("_qc"):
                    self[var_n] = np.array(list(map(ord, self[var_n])), np.float64) - ord("0")
                else:
                    # Generally, unneeded since by default, the _FillValue for seaglider netcdf files is NaN
                    if "_FillValue" in ds.variables[var_n].ncattrs():
                        self[var_n][self[var_n] == ds.variables[var_n].getncattr("_FillValue")] = np.nan
            elif var_n == "dive":
                self[var_n] = ds.variables["trajectory"][0]
            elif isinstance(v, int | float):
                self[var_n] = ds.variables[var_n][0]
            else:
                log_error(f"Don't know how to handle {var_n}")
        if absent_optional:
            log_warning(f"{ncf_name.name}: no {', '.join(absent_optional)} - continuing without them")
        for var_n in self.load_vars():
            if var_n.endswith("_qc"):
                continue
            qc_var = f"{var_n}_qc"
            if qc_var in self:
                # TODO - apply QC to data - need corresponding change in matlab code
                pass

        # Derived/calculated

        # gps.LL = glider.log_gps_lon+1i*glider.log_gps_lat;
        # gps.Mtime = glider.log_gps_time/86400+datenum(1970,1,1);
        gps.LL = self.log_gps_lon + 1j * self.log_gps_lat
        gps.log_gps_time = self.log_gps_time

        # % get one (two?) more GPS fix from the next dive (if available)
        # fn_g1 = sprintf('p%d%04d.nc',param.sg,dive+1);
        # if exist([param.dir_profiles, fn_g1],'file')
        #   G1 = read_netcdf([param.dir_profiles, fn_g1],{'log_gps_lon','log_gps_lat','log_gps_time'});
        #   if ~isempty(G1)
        #     ige = 2; % extra GPS fixe(s)
        #     gps.LL = [gps.LL;G1.log_gps_lon(ige)+1i*G1.log_gps_lat(ige)];
        #     gps.Mtime = [gps.Mtime;G1.log_gps_time(ige)/86400+datenum(1970,1,1)];
        #   end
        # end
        # The next dive's GPS2, when param.next_dive_gps asks for it
        next_dive_ncf = ncf_name.parent / f"p{param.sg_id:03d}{self.dive + 1:04d}.nc"
        if param.next_dive_gps and next_dive_ncf.exists():
            next_ds = ADCPUtils.open_netcdf_file(next_dive_ncf)
            if next_ds:
                try:
                    gps.LL = np.hstack((gps.LL, next_ds["log_gps_lon"][1] + 1j * next_ds["log_gps_lat"][1]))
                    gps.log_gps_time = np.hstack((gps.log_gps_time, next_ds["log_gps_time"][1]))
                finally:
                    next_ds.close()

        # LLgsm = glider.longitude_gsm+1i*glider.latitude_gsm;
        # LL = glider.longitude+1i*glider.latitude; % best estimate? includes dac.

        # glider.Mtime = glider.ctd_time/86400+datenum(1970,1,1);

        # % last GPS before the dive...
        # ig1 = find(gps.Mtime<glider.Mtime(1),1,'last');
        # % first GPS after the dive...
        # ig2 = find(gps.Mtime>glider.Mtime(end),1,'first');
        # % for_each_field gps '*=*([ig1 ig2]);'
        # LL0 = gps.LL(ig1); % origin...
        # glider.Mtime0 = gps.Mtime(ig1);
        # glider.Mtime1 = gps.Mtime(ig2);
        # gps.XY = latlon2xy(gps.LL,LL0)*1e3; % m

        # Last GPS before the dive
        before = np.where(gps.log_gps_time < self.ctd_time[0])[0]
        # First GPS after the dive
        after = np.where(gps.log_gps_time > self.ctd_time[-1])[0]
        if not before.size or not after.size:
            # e.g. sg267 dive 20 (2026-07-18): no fix after the last ctd_time
            raise MissingDiveData(
                f"{ncf_name.name}: no GPS fix {'before' if not before.size else 'after'} the dive"
                " - skipping ADCP processing for this dive"
            )
        ig1 = before.max()
        ig2 = after.min()
        # Origin
        LL0 = gps.LL[ig1]
        gps.LL0 = LL0
        self.time0 = gps.log_gps_time[ig1]
        self.time1 = gps.log_gps_time[ig2]
        gps.XY = ADCPUtils.latlon2xy(gps.LL, LL0) * 1e3  # in meters

        # if strcmp(param.VEHICLE_MODEL,'gsm')
        #   xy = latlon2xy(LLgsm,LL0);
        #   glider.Wmod = glider.vert_speed_gsm/100;
        #   % from the flight model:
        #   h = course_interp(glider.time/86400+datenum(1970,1,1),glider.eng_head,glider.Mtime)
        #     +glider.magnetic_variation;
        #   glider.UV1 = sqrt(glider.speed_gsm.^2-glider.vert_speed_gsm.^2)/100.*cos((90-h)*pi/180)
        #     + 1i*sqrt(glider.speed_gsm.^2-glider.vert_speed_gsm.^2)/100.*sin((90-h)*pi/180);
        # elseif strcmp(param.VEHICLE_MODEL, 'FlightModel')
        #   xy = latlon2xy(LL,LL0);
        #   glider.Wmod = glider.vert_speed/100;
        #   % from the flight model:
        #   h = course_interp(glider.time/86400+datenum(1970,1,1),glider.eng_head,glider.Mtime)
        #     +glider.magnetic_variation;
        #   glider.UV1 = sqrt(glider.speed.^2-glider.vert_speed.^2)/100.*cos((90-h)*pi/180)
        #     + 1i*sqrt(glider.speed.^2-glider.vert_speed.^2)/100.*sin((90-h)*pi/180);
        # end

        h = ADCPUtils.course_interp(self.time, self.eng_head, self.ctd_time) + self.magnetic_variation
        if self.uses_gsm(param, ds.variables):
            if param.VEHICLE_MODEL != "gsm":
                log_info(f"{ncf_name.name}: no flight model speed - using the gsm's")
            vert_speed_var = "vert_speed_gsm"
            speed_var = "speed_gsm"
            # As ad2cp_matlab_files.m (2025b), whenever the gsm's speeds are used: no depth-averaged current, and the
            # position from the GPS fixes if the dive has none
            self.depth_avg_curr_east = np.nan
            self.depth_avg_curr_north = np.nan
            if "latitude" not in ds.variables:
                # latlon2xy above left gps.LL relative to LL0 (MATLAB's copy stays in degrees)
                ll = gps.LL + gps.LL0
                self.longitude = np.interp(self.ctd_time, gps.log_gps_time, ll.real, left=np.nan, right=np.nan)
                self.latitude = np.interp(self.ctd_time, gps.log_gps_time, ll.imag, left=np.nan, right=np.nan)
        else:
            vert_speed_var = "vert_speed"
            speed_var = "speed"

        self.Wmod = self[vert_speed_var] / 100.0
        # from the flight model:
        self.UV1 = np.sqrt(self[speed_var] ** 2 - self[vert_speed_var] ** 2) / 100 * np.cos(
            (90 - h) * np.pi / 180
        ) + 1j * np.sqrt(self[speed_var] ** 2 - self[vert_speed_var] ** 2) / 100 * np.sin((90 - h) * np.pi / 180)

        # Vertical speed of the glider from dp/dt, centered and smoothed - as ad2cp_matlab_files:
        # W0 = -(diff(glider.ctd_depth))./diff(glider.time);
        # W0 = [W0(1) ; 0.5*(W0(1:end-1)+W0(2:end)) ; W0(end)];
        # glider.W0 = conv2(W0,ones(3,1)/3,'same');
        w0 = -np.diff(self.ctd_depth) / np.diff(self.ctd_time)
        w0 = np.concatenate(([w0[0]], 0.5 * (w0[:-1] + w0[1:]), [w0[-1]]))
        self.W0 = np.convolve(w0, np.ones(3) / 3, mode="same")


# For full ADCP data sets
@dataclass
class ADCPData(ExtendedDataClass.ExtendedDataClass, SaveToHDF5):
    """Placeholder for a full (non-realtime) ADCP data set. Currently unused/empty."""


def ADCPReadSGNCFGlider(
    ds: netCDF4.Dataset, ncf_name: pathlib.Path, param: ADCPConfig.Params
) -> tuple[SGData, GPSData]:
    """Reads and initializes the glider and GPS data from a dive netCDF file - all the raw processing needs.

    Args:
        ds: Open dive netCDF dataset to read variables from.
        ncf_name: Path to ``ds``.
        param: Inverse processing parameters.

    Returns:
        A tuple ``(glider, gps)`` of the initialized data objects.
    """
    glider = SGData()
    gps = GPSData()
    glider.init(ds, ncf_name, param, gps)
    return (glider, gps)


def ADCPReadSGNCF(
    ds: netCDF4.Dataset, ncf_name: pathlib.Path, param: ADCPConfig.Params
) -> tuple[SGData, GPSData, ADCPRealtimeData]:
    """Reads and initializes glider, GPS, and ADCP realtime data from a dive netCDF file.

    Args:
        ds: Open dive netCDF dataset to read variables from.
        ncf_name: Path to ``ds``.
        param: Inverse processing parameters.

    Returns:
        A tuple ``(glider, gps, adcp_realtime_data)`` of the initialized data objects.
    """
    adcp_realtime_data = ADCPRealtimeData()
    adcp_realtime_data.init(ds, ncf_name, param)

    glider, gps = ADCPReadSGNCFGlider(ds, ncf_name, param)

    # adcp_raw = ADCPData()
    # adcp_raw.init()

    # TODO in 2019, missing fields - this might be needed out here
    # if ~isfield(adcp_realtime,'cellSize')
    #  adcp_realtime.Range=double(adcp_raw.Range);
    # else
    #  adcp_realtime.Range = (1:size(adcp_realtime.U,1))'*adcp_realtime.cellSize/1000+adcp_realtime.blanking/100;
    # end

    return (glider, gps, adcp_realtime_data)


@dataclass
class ADCPProfile(ExtendedDataClass.ExtendedDataClass, SaveToHDF5):
    """ADCP profile results."""

    z: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    UVocn: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    UVttw_solution: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    UVttw_model: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    time: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    UVerr: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    Wocn: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    Wttw_solution: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    Wttw_model: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # ad2cp_matlab 2026b, down and up profiles (depth x 2) except mean_heading (2):
    # acoustic amplitude, binned on every measurement's depth
    A: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # shear of the measured velocity (per ensemble, a linear fit over bins 2-8), in the glider's direction (x),
    # across it (y) and vertical (z) - binned on the glider's depth
    SH_x: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    SH_y: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    SH_z: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # measured horizontal velocity next to the glider (bins 2-3), in and across the glider's direction
    UH_x: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    UH_y: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # measured vertical velocity next to the glider (bins 2-3)
    W: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # glider pitch
    pitch: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # mean heading of the dive and of the climb
    mean_heading: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))


@dataclass
class ADCPInverseResults(ExtendedDataClass.ExtendedDataClass, SaveToHDF5):
    """Results of the ADCP inverse processing at the glider location."""

    time: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    Z0: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # observed horizontal velocity (relative)
    UV: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    # observed vertical velocity (relative)
    W: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # observed depth
    Z: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # Boolean array to identify down and upcasts
    upcast: npt.NDArray[np.bool_] = field(default_factory=(lambda: np.empty(0, dtype=np.bool_)))
    # horizontal velocity of glider, without DAC in it, in ENU coordinate - on the ADCP time grid
    UVttw_model: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # vertical speed of the glider from active model - on the ADCP time grid
    Wttw_model: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # U_drift = Ocean velocity at the glider
    UVocn_solution: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    #  Glider speed through the water
    UVttw_solution: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    # % Total vehicle speed: U_ttw (speed through the water) + U_drift (ocean speed at the glider).
    UVveh_solution: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    UVocn_adcp: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    UVerr: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    Wttw_solution: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    Wocn_solution: npt.NDArray[np.complex128] = field(default_factory=(lambda: np.empty(0, dtype=np.complex128)))
    # ad2cp_matlab 2026b, on the time grid (NaN between ensembles): heading and pitch, acoustic amplitude
    # (bins x time; NaN without amplitude, as realtime data), the measured horizontal velocity turned into the
    # glider's direction (x along, y across; bins x time), and the shear of a linear fit over bins 2-8
    heading: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    pitch: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    A: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    UH_x: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    UH_y: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    SH_x: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    SH_y: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    SH_z: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))


@dataclass
class TrackOverGround(ExtendedDataClass.ExtendedDataClass, SaveToHDF5):
    """The dive's track over ground on the inverse's time grid (ad2cp_matlab 2026b's ad2cp_matlab_processing.m).

    x east and y north, in m from the position at the last GPS fix before the dive; the latitude/longitude from
    them on a flat earth. ``ttw`` is the glider's motion through the water, ``total`` that plus the current: the
    flight model's (with its depth-averaged current) and the inverse solution's.
    """

    x_ttw_model: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    y_ttw_model: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    x_total_model: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    y_total_model: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    x_total_solution: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    x_ttw_solution: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    y_total_solution: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    y_ttw_solution: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    latitude_model: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    longitude_model: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    latitude_solution: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    longitude_solution: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))


@dataclass
class GPSConstraints(ExtendedDataClass.ExtendedDataClass, SaveToHDF5):
    """GPS constraints."""

    dac: dict = field(default_factory=(dict))
    TL: dict = field(default_factory=(dict))
    UVbt: dict = field(default_factory=(dict))
