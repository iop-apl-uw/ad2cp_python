#! /usr/bin/env python
# -*- python-fmt -*-
## Copyright (c) 2023, 2024, 2026  University of Washington.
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

"""CompareToMat.py - Compares the Python ADCP processing with the MATLAB reference (ad2cp_matlab), stage by stage.

The reference outputs are .mat files written by tools/matlab/make_reference.m (``make matlab-ref``): for each
fixture dive, one file per processing stage, named ``<fixture>_<stage>.mat``. Each holds that stage's MATLAB
structs plus ``ref_info`` (fixture, ad2cp_matlab commit), ``param_in`` and ``weights_in`` (the settings the
reference ran with). This module runs the Python processing on the same dive with the same settings and
compares the variables listed in ``STAGE_VARS``. tests/test_matlab_reference.py runs it for every fixture;
the command line prints the comparison for ad hoc checks.
"""

import argparse
import copy
import dataclasses
import pathlib
import sys
from collections.abc import Callable
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt

import ADCP
import ADCPConfig
import ADCPFiles
import ADCPRaw
import ADCPRealtime
import ADCPUtils

TESTDATA_DIR = pathlib.Path(__file__).parent / "testdata"
REF_DIR = TESTDATA_DIR / "matlab_ref"

# The stages, in processing order. The raw stages run only for fixtures with raw files (sc<dive>*/ad2cp.dao).
REALTIME_STAGES = ("realtime_files", "realtime_clean", "realtime_inverse")
RAW_STAGES = ("raw_nortek", "raw_load", "raw_clean", "raw_inverse")
# What ad2cp_matlab_processing itself returns, after both inverses: the track over ground (2026b). Every fixture.
PROCESSING_STAGE = "processing"
STAGES = REALTIME_STAGES + RAW_STAGES + (PROCESSING_STAGE,)

# Default tolerances: np.isclose(py, mat, rtol, atol) - pure arithmetic agrees to rounding
RTOL = 1e-9
ATOL = 1e-12
# The inverse's results: both solve directly, but by different factorizations (Python a sparse LU of the augmented
# system, MATLAB a sparse QR, A\B), so they agree only to rounding - in the raw sweep up to ~1e-9 m/s on systems of
# condition ~2e5, on values near zero, where ATOL decides. 1e-9 m/s is far below any real difference seen (>= 1e-5)
# and the ADCP's precision (~1e-3).
INVERSE_ATOL = 1e-9


def read_matlab(filename: pathlib.Path) -> dict[str, Any]:
    """Loads a matlab v7.3 (HDF5-based) .mat file into a nested dict.

    Args:
        filename: Path to the .mat file to load.

    Returns:
        Nested dict mirroring the file's HDF5 group structure; leaf values are
        ndarrays (axes reversed - HDF5 holds MATLAB's column-major arrays in reverse order - so they index as in
        MATLAB), str for MATLAB char arrays, or lists of resolved object references for cell/struct arrays.
    """

    def conv(path: str = "") -> dict[str, Any]:
        p = path or "/"
        paths[p] = ret = {}
        for k, v in f[p].items():
            if type(v).__name__ == "Group":
                ret[k] = conv(f"{path}/{k}")  # Nested struct
                continue
            matlab_class = v.attrs.get("MATLAB_class", b"")
            v = v[()]  # It's a Numpy array now
            if matlab_class == b"char":
                # Character codes (uint16, as are MATLAB's uint16 arrays - hence the class check)
                ret[k] = "".join(map(chr, np.asarray(v).T.ravel()))
            elif v.dtype == "object":
                # HDF5ObjectReferences are converted into a list of actual pointers.
                # The isinstance(r, bytes) check excludes vars that are bytearrays
                # (strings) - r.dtype isn't reliable here since h5py returns plain
                # bytes/h5py.h5r.Reference objects, neither of which has a .dtype
                # attribute (unlike the numpy.bytes_ scalars this was written against).
                ret[k] = [not isinstance(r, bytes) and r and paths.get(f[r].name, f[r].name) for r in v.flat]
            else:
                # Matrices and other numeric arrays
                ret[k] = v if v.ndim < 2 else v.T
        return ret

    paths = {}
    with h5py.File(filename, "r") as f:
        return conv()


def mat_value(value: Any) -> Any:  # noqa: ANN401 -- an ndarray, complex ndarray or str, from read_matlab's leaves
    """Converts a leaf from read_matlab to the form the Python processing uses.

    MATLAB stores complex arrays as a compound of real and imaginary parts; they are converted. Numeric arrays
    are squeezed, as MATLAB has no 1-D arrays; strings (read_matlab's char arrays) pass through.

    Args:
        value: A leaf value from read_matlab.

    Returns:
        A complex ndarray, a str, or the squeezed ndarray.
    """
    if isinstance(value, str):
        return value
    arr = np.asarray(value)
    if arr.dtype.names and "real" in arr.dtype.names and "imag" in arr.dtype.names:
        return np.squeeze(arr["real"] + 1j * arr["imag"])
    return np.squeeze(arr)


def mat_lookup(ref: dict[str, Any], path: str) -> Any:  # noqa: ANN401 -- see mat_value
    """Looks up a dotted path ("glider.ctd_depth") in a read_matlab result.

    Args:
        ref: The nested dict read_matlab returned.
        path: Struct fields separated by dots.

    Returns:
        The leaf, converted by mat_value. A field missing from the reference raises KeyError.
    """
    node: Any = ref
    for part in path.split("."):
        node = node[part]
    return mat_value(node)


def read_reference(fixture: str, stage: str, ref_dir: pathlib.Path = REF_DIR) -> dict[str, Any]:
    """Reads one reference file.

    Args:
        fixture: The fixture label, as make_reference.m names it (sg219_SMODE1_d0275).
        stage: The stage name.
        ref_dir: Directory holding the reference files.

    Returns:
        The file's contents, as read_matlab returns them.
    """
    return read_matlab(ref_dir / f"{fixture}_{stage}.mat")


def list_fixtures(ref_dir: pathlib.Path = REF_DIR) -> list[str]:
    """Lists the fixtures that have reference files.

    Args:
        ref_dir: Directory holding the reference files.

    Returns:
        The fixture labels, sorted.
    """
    return sorted(p.name.removesuffix("_realtime_files.mat") for p in ref_dir.glob("*_realtime_files.mat"))


def settings_from_reference(ref: dict[str, Any]) -> tuple[ADCPConfig.Params, ADCPConfig.Weights]:
    """Builds the Python settings matching the ones a reference ran with.

    Args:
        ref: A reference file's contents (any stage: each holds param_in and weights_in).

    Returns:
        The Params and Weights. MATLAB's index_bins are 1-based; the Python ones 0-based.

    Raises:
        KeyError: The reference has a weight the Python Weights don't.
    """
    p = {k: mat_value(v) for k, v in ref["param_in"].items()}
    param = ADCPConfig.Params(
        sg_id=int(p["sg"]),
        dz=float(p["dz"]),
        depth_max=float(p["max_z"]),
        sfc_blank=float(p["sfc_blank"]),
        index_bins=np.atleast_1d(p["index_bins"]).astype(int) - 1,
        VEHICLE_MODEL=p["VEHICLE_MODEL"],
        use_glider_pressure=bool(p["use_glider_pressure"]),
        MAX_TILT=float(p["MAX_TILT"]),
        WMAX_error=float(p["WMAX_error"]),
        UMAX=float(p["UMAX"]),
        up_looking=bool(p["UP_LOOKING"]),
        Cmin=float(p["Cmin"]),
        # load_raw takes 0 when the config sets none
        dheading=float(p.get("dheading", 0.0)),
        dpitch=float(p.get("dpitch", 0.0)),
        droll=float(p.get("droll", 0.0)),
    )
    weights = ADCPConfig.Weights()
    for name, value in ref["weights_in"].items():
        if not hasattr(weights, name):
            raise KeyError(f"MATLAB weight {name} has no Python counterpart")
        setattr(weights, name, float(mat_value(value)))
    return param, weights


def dive_netcdf(ref: dict[str, Any], testdata_dir: pathlib.Path = TESTDATA_DIR) -> pathlib.Path:
    """Finds the dive netCDF file a reference was made from.

    Args:
        ref: The realtime_files reference (it holds glider.dive).
        testdata_dir: The testdata directory the reference's input_dir is relative to.

    Returns:
        Path to the p<sg><dive>.nc file.
    """
    sg = int(mat_value(ref["param_in"]["sg"]))
    dive = int(mat_value(ref["glider"]["dive"]))
    return testdata_dir / mat_value(ref["ref_info"]["input_dir"]) / f"p{sg:03d}{dive:04d}.nc"


@dataclasses.dataclass
class PythonDive:
    """The Python processing's state after each stage, for comparison."""

    glider: ADCPFiles.SGData
    gps: ADCPFiles.GPSData
    files: ADCPFiles.ADCPRealtimeData
    clean: ADCPFiles.ADCPRealtimeData
    D: ADCPFiles.ADCPInverseResults | None
    profile: ADCPFiles.ADCPProfile | None
    # The raw files (relative to the testdata directory) and what read_nortek made of them, keyed as the
    # raw_nortek reference: N_<file>_<part>, counted from 1
    raw_files: list[str] = dataclasses.field(default_factory=list)
    nortek: dict[str, ADCPRaw.NortekAverage] = dataclasses.field(default_factory=dict)
    # The raw data loaded (load_raw) and cleaned (None when there are no raw files)
    raw_load: ADCPFiles.ADCPRealtimeData | None = None
    raw_clean: ADCPFiles.ADCPRealtimeData | None = None
    # The raw inverse (None when there is no raw data, or cleaning left too few ensembles) and the time series
    raw_D: ADCPFiles.ADCPInverseResults | None = None
    raw_profile: ADCPFiles.ADCPProfile | None = None
    timeseries: ADCPRaw.NearGliderTimeseries | None = None
    # The realtime near-glider time series and the tracks over ground (2026b; None without the inverse)
    realtime_timeseries: ADCPRaw.NearGliderTimeseries | None = None
    track: ADCPFiles.TrackOverGround | None = None
    raw_track: ADCPFiles.TrackOverGround | None = None


def run_raw(
    result: PythonDive,
    raw_dir: pathlib.Path,
    dive: int,
    testdata_dir: pathlib.Path,
    param: ADCPConfig.Params,
    weights: ADCPConfig.Weights,
) -> None:
    """Runs the raw processing on one dive, adding each stage's result to ``result``.

    Args:
        result: The realtime processing's state, filled in further.
        raw_dir: The directory holding the dive's sc<dive>*/ad2cp.dao files.
        dive: The dive number.
        testdata_dir: The directory the file names in the result are relative to.
        param: Processing parameters, as the realtime run left them (time_limits set).
        weights: Inverse weights.

    Raises:
        RuntimeError: The cleaning fails.
    """
    files = ADCPRaw.dive_files(raw_dir, dive)
    for k, filename in enumerate(files, 1):
        result.raw_files.append(filename.relative_to(testdata_dir).as_posix())
        for c, part in enumerate(ADCPRaw.read_nortek(filename), 1):
            result.nortek[f"N_{k}_{c}"] = part
    adcp = ADCPRaw.load_raw(files, param, result.glider)
    if adcp is None:
        return
    result.raw_load = copy.deepcopy(adcp)
    if ADCP.CleanADCP(adcp, result.glider, param) is None:
        raise RuntimeError(f"Cleaning failed for the raw data in {raw_dir}")
    result.raw_clean = copy.deepcopy(adcp)
    if not ADCP.enough_for_inverse(adcp):
        return
    result.raw_D, result.raw_profile, _, _ = ADCP.Inverse(adcp, result.gps, result.glider, weights, param, None)
    result.timeseries = ADCPRaw.near_glider_timeseries(result.raw_clean)
    ADCPRaw.add_speed_ttw(result.timeseries, result.raw_D)
    result.raw_track = ADCP.track_over_ground(result.raw_D, result.glider, result.gps)


def run_realtime(ncf_name: pathlib.Path, param: ADCPConfig.Params, weights: ADCPConfig.Weights) -> PythonDive:
    """Runs the realtime processing on one dive as SGADCP does, keeping each stage's result.

    Args:
        ncf_name: The dive's netCDF file.
        param: Processing parameters.
        weights: Inverse weights.

    Returns:
        The state after loading (files), cleaning (clean) and the inverse (D, profile; None when cleaning
        left too few ensembles for it, as SGADCP skips it).

    Raises:
        RuntimeError: The file can't be opened or the cleaning fails.
    """
    ds = ADCPUtils.open_netcdf_file(ncf_name)
    if ds is None:
        raise RuntimeError(f"Cannot open {ncf_name}")
    try:
        glider, gps, adcp = ADCPFiles.ADCPReadSGNCF(ds, ncf_name, param)
    finally:
        ds.close()
    param.time_limits = np.array((np.min(gps.log_gps_time), np.max(gps.log_gps_time)))
    ADCPRealtime.TransformToInstrument(adcp, glider, param)
    files = copy.deepcopy(adcp)
    if ADCP.CleanADCP(adcp, glider, param) is None:
        raise RuntimeError(f"Cleaning failed for {ncf_name}")
    clean = copy.deepcopy(adcp)
    if not ADCP.enough_for_inverse(adcp):
        return PythonDive(glider=glider, gps=gps, files=files, clean=clean, D=None, profile=None)
    timeseries = ADCPRaw.near_glider_timeseries(clean)
    D, profile, _, _ = ADCP.Inverse(adcp, gps, glider, weights, param, None)
    ADCPRaw.add_speed_ttw(timeseries, D)
    return PythonDive(
        glider=glider,
        gps=gps,
        files=files,
        clean=clean,
        D=D,
        profile=profile,
        realtime_timeseries=timeseries,
        track=ADCP.track_over_ground(D, glider, gps),
    )


# A comparison: the MATLAB variable (dotted path in the stage's reference file), the Python value, and the
# tolerances (rtol, atol) when the defaults don't fit
type Accessor = Callable[[PythonDive], Any]


@dataclasses.dataclass(frozen=True)
class StageVar:
    """One variable compared in a stage."""

    mat_path: str
    python: Accessor
    rtol: float = RTOL
    atol: float = ATOL


def _var(mat_path: str, python: Accessor, rtol: float = RTOL, atol: float = ATOL) -> StageVar:
    return StageVar(mat_path, python, rtol, atol)


_D_VARS = (
    "time",
    "Z0",
    "UV",
    "W",
    "Z",
    "upcast",
    "UVttw_model",
    "Wttw_model",
    "UVocn_solution",
    "UVttw_solution",
    "UVveh_solution",
    "UVocn_adcp",
    "UVerr",
    "Wttw_solution",
    "Wocn_solution",
    # 2026b
    "heading",
    "pitch",
    "A",
    "UH_x",
    "UH_y",
    "SH_x",
    "SH_y",
    "SH_z",
)
# The profiles' 2026b fields (ad2cp_inv.profile_<name>; mean_heading has no profile_ prefix)
_PROFILE_2026B = ("A", "SH_x", "SH_y", "SH_z", "UH_x", "UH_y", "W", "pitch")


def _raw(r: PythonDive, stage: str) -> ADCPFiles.ADCPRealtimeData:
    """The loaded or cleaned raw data, for the raw stages' accessors.

    Args:
        r: The Python processing's state.
        stage: raw_load or raw_clean.

    Returns:
        The data.

    Raises:
        ValueError: Python found no raw data.
    """
    adcp = r.raw_load if stage == "raw_load" else r.raw_clean
    if adcp is None:
        raise ValueError(f"no Python {stage}")
    return adcp


# The raw data's MATLAB names, where they differ from the Python ones (ad2cp_matlab 2026 lower-cased them)
_RAW_NAMES = {"svel": "Svel", "range": "Range", "cellsize": "cellSize"}
_RAW_LOAD_VARS = (
    "U", "V", "W", "Z", "Z0", "time", "TiltFactor", "TiltFactor_ad2cp", "C", "A", "Ux", "Uy", "Uz",
    "heading", "pitch", "roll", "svel", "range", "cellsize",
)  # fmt: skip


def _inverse(r: PythonDive, raw: bool = False) -> tuple[ADCPFiles.ADCPInverseResults, ADCPFiles.ADCPProfile]:
    """The inverse's results, for the inverse stages' accessors (compare_stage checks they exist first).

    Args:
        r: The Python processing's state.
        raw: The raw data's inverse, not the realtime one.

    Returns:
        D and profile.

    Raises:
        ValueError: The inverse wasn't run.
    """
    D, profile = (r.raw_D, r.raw_profile) if raw else (r.D, r.profile)
    if D is None or profile is None:
        raise ValueError("no Python inverse")
    return D, profile


def _timeseries(r: PythonDive, raw: bool) -> ADCPRaw.NearGliderTimeseries:
    """The near-glider time series, for the inverse stages' accessors.

    Args:
        r: The Python processing's state.
        raw: The raw data's, not the realtime data's.

    Returns:
        The time series.

    Raises:
        ValueError: That inverse wasn't run.
    """
    ts = r.timeseries if raw else r.realtime_timeseries
    if ts is None:
        raise ValueError("no Python time series")
    return ts


def _inverse_vars(raw: bool) -> tuple[StageVar, ...]:
    """The inverse stage's variables: D (variables_for_plots) and the profile (ad2cp_inv).

    Args:
        raw: The raw inverse's, not the realtime one's.

    Returns:
        The variables, compared to the solver's rounding (INVERSE_ATOL).
    """
    return (
        *(
            _var(
                f"variables_for_plots.D.{name}",
                lambda r, name=name: getattr(_inverse(r, raw)[0], name),
                atol=INVERSE_ATOL,
            )
            for name in _D_VARS
        ),
        _var("ad2cp_inv.profile_z", lambda r: _inverse(r, raw)[1].z, atol=INVERSE_ATOL),
        _var("ad2cp_inv.profile_uocn", lambda r: np.real(_inverse(r, raw)[1].UVocn), atol=INVERSE_ATOL),
        _var("ad2cp_inv.profile_vocn", lambda r: np.imag(_inverse(r, raw)[1].UVocn), atol=INVERSE_ATOL),
        _var("ad2cp_inv.profile_wocn", lambda r: _inverse(r, raw)[1].Wocn, atol=INVERSE_ATOL),
        *(
            _var(
                f"ad2cp_inv.profile_{name}",
                lambda r, name=name: getattr(_inverse(r, raw)[1], name),
                atol=INVERSE_ATOL,
            )
            for name in _PROFILE_2026B
        ),
        _var("ad2cp_inv.mean_heading", lambda r: _inverse(r, raw)[1].mean_heading, atol=INVERSE_ATOL),
        *(
            _var(f"timeseries_adcp.{name}", lambda r, name=name: _timeseries(r, raw)[name])
            for name in ("time", "Ux", "Uy", "Uz", "speed_ttw_solution")
        ),
    )


STAGE_VARS: dict[str, tuple[StageVar, ...]] = {
    "realtime_files": (
        _var("glider.ctd_depth", lambda r: r.glider.ctd_depth),
        _var("glider.time", lambda r: r.glider.ctd_time),
        _var("glider.latitude", lambda r: r.glider.latitude),
        _var("glider.longitude", lambda r: r.glider.longitude),
        _var("glider.sound_velocity", lambda r: r.glider.sound_velocity),
        _var("glider.model_wttw", lambda r: r.glider.Wmod),
        _var("glider.W0", lambda r: r.glider.W0),
        _var("glider.model_uttw", lambda r: np.real(r.glider.UV1)),
        _var("glider.model_vttw", lambda r: np.imag(r.glider.UV1)),
        _var("gps.time", lambda r: r.gps.log_gps_time),
        _var("gps.XY", lambda r: r.gps.XY),
        _var("adcp_realtime.time", lambda r: r.files.time),
        _var("adcp_realtime.pitch", lambda r: r.files.pitch),
        _var("adcp_realtime.roll", lambda r: r.files.roll),
        _var("adcp_realtime.heading", lambda r: r.files.heading),
        _var("adcp_realtime.range", lambda r: r.files.Range),
        _var("adcp_realtime.TiltFactor", lambda r: r.files.TiltFactor),
        _var("adcp_realtime.TiltFactor_ad2cp", lambda r: r.files.TiltFactor_ad2cp),
        _var("adcp_realtime.Ux", lambda r: r.files.Ux),
        _var("adcp_realtime.Uy", lambda r: r.files.Uy),
        _var("adcp_realtime.Uz", lambda r: r.files.Uz),
    ),
    "realtime_clean": tuple(
        _var(f"adcp_realtime.{name}", lambda r, name=name: getattr(r.clean, name))
        for name in ("time", "Z0", "Z", "U0", "V0", "W0", "U", "V", "W")
    ),
    **{
        stage: tuple(
            _var(
                f"adcp_raw.{name}",
                lambda r, name=name, stage=stage: getattr(_raw(r, stage), _RAW_NAMES.get(name, name)),
            )
            for name in _RAW_LOAD_VARS + (("U0", "V0", "W0") if stage == "raw_clean" else ())
        )
        for stage in ("raw_load", "raw_clean")
    },
    "realtime_inverse": _inverse_vars(raw=False),
    "raw_inverse": _inverse_vars(raw=True),
}


@dataclasses.dataclass
class Mismatch:
    """A variable whose Python and MATLAB values differ beyond the tolerances."""

    name: str
    reason: str
    count: int = 0
    total: int = 0
    max_abs: float = 0.0
    nan_diffs: int = 0

    def __str__(self) -> str:
        """One line for a report.

        Returns:
            The variable's name and how it differs.
        """
        if self.reason != "values":
            return f"{self.name}: {self.reason}"
        return (
            f"{self.name}: {self.count}/{self.total} values differ (max abs diff {self.max_abs:.3g}), "
            f"{self.nan_diffs} NaN pattern differences"
        )


def compare_arrays(
    name: str, python: npt.ArrayLike, matlab: npt.ArrayLike, rtol: float = RTOL, atol: float = ATOL
) -> Mismatch | None:
    """Compares a Python value with its MATLAB counterpart.

    Both are squeezed first: MATLAB has no 1-D arrays, so a Python vector is a MATLAB row or column.
    NaNs compare equal to NaNs; a NaN on one side only is a difference.

    Args:
        name: The variable's name, for the report.
        python: The Python value.
        matlab: The MATLAB value (from mat_lookup).
        rtol: Relative tolerance (np.isclose).
        atol: Absolute tolerance (np.isclose).

    Returns:
        None when they agree, otherwise what differs.
    """
    py = np.squeeze(np.asarray(python))
    mat = np.squeeze(np.asarray(matlab))
    if py.shape != mat.shape:
        return Mismatch(name, f"shape differs (python {py.shape}, matlab {mat.shape})")
    if py.dtype == np.bool_ or mat.dtype == np.bool_:
        py = py.astype(np.float64)
        mat = mat.astype(np.float64)
    close = np.isclose(py, mat, rtol=rtol, atol=atol, equal_nan=True)
    if close.all():
        return None
    py_nan = np.isnan(py)
    mat_nan = np.isnan(mat)
    both = ~py_nan & ~mat_nan
    max_abs = float(np.max(np.abs(py[both] - mat[both]))) if both.any() else 0.0
    return Mismatch(
        name,
        "values",
        count=int(np.count_nonzero(~close)),
        total=int(close.size),
        max_abs=max_abs,
        nan_diffs=int(np.count_nonzero(py_nan != mat_nan)),
    )


def _compare_nortek(ref: dict[str, Any], result: PythonDive) -> list[Mismatch]:
    """Compares the raw_nortek stage: the files, then every field of each part's Average ensembles.

    Args:
        ref: The raw_nortek reference file contents.
        result: The Python processing's state.

    Returns:
        The variables that differ; empty when the stage matches.
    """
    mismatches = []
    mat_files = mat_value(ref["files"]).split(";")
    if mat_files != result.raw_files:
        mismatches.append(Mismatch("files", f"python {result.raw_files}, matlab {mat_files}"))
    mat_parts = sorted(k for k in ref if k.startswith("N_"))
    for extra in sorted(set(result.nortek) - set(mat_parts)):
        mismatches.append(Mismatch(extra, "not in the reference"))
    for part in mat_parts:
        if part not in result.nortek:
            mismatches.append(Mismatch(part, "not read by Python"))
            continue
        for name, value in ref[part]["Average"].items():
            path = f"{part}.Average.{name}"
            if name not in result.nortek[part]:
                mismatches.append(Mismatch(path, "no Python counterpart"))
                continue
            mismatch = compare_arrays(path, result.nortek[part][name], mat_value(value))
            if mismatch is not None:
                mismatches.append(mismatch)
    return mismatches


# The track over ground's fields (ad2cp_matlab_processing.m 2026b), in m (x/y) or degrees (latitude/longitude)
TRACK_FIELDS = tuple(f.name for f in dataclasses.fields(ADCPFiles.TrackOverGround))
# x/y sum the inverse's velocities over a dive (~1e4 s), so its rounding (~1e-9 m/s) can grow to ~1e-5 m:
# ad2cp_matlab's own goldens moved by 7.9e-6 m between CPUs. Measured 2026-12-16 (arm64): 6e-10 m, 1.4e-14 deg.
# 0.1 mm either way; latitude/longitude are those over ~1e5 m per degree.
TRACK_XY_ATOL = 1e-4
TRACK_LATLON_ATOL = 1e-9


def _compare_processing(ref: dict[str, Any], result: PythonDive) -> list[Mismatch]:
    """Compares the tracks over ground, realtime and raw, each where MATLAB or Python made one.

    Args:
        ref: The processing stage's reference file contents (adcp_inv_realtime, adcp_inv_raw - [] when not run).
        result: The Python processing's state.

    Returns:
        The variables that differ; empty when the tracks match.
    """
    mismatches = []
    for name, track in (("adcp_inv_realtime", result.track), ("adcp_inv_raw", result.raw_track)):
        matlab = ref.get(name)
        has_matlab = isinstance(matlab, dict)
        if not has_matlab and track is None:
            continue
        if not has_matlab or track is None:
            side = "MATLAB" if has_matlab else "Python"
            mismatches.append(Mismatch(name, f"only {side} made a track over ground"))
            continue
        for field_n in TRACK_FIELDS:
            path = f"{name}.{field_n}"
            try:
                mat = mat_lookup(ref, path)
            except KeyError:
                mismatches.append(Mismatch(path, "not in the reference"))
                continue
            latlon = field_n.startswith(("latitude", "longitude"))
            mismatch = compare_arrays(
                path, track[field_n], mat, 0.0 if latlon else RTOL, TRACK_LATLON_ATOL if latlon else TRACK_XY_ATOL
            )
            if mismatch is not None:
                mismatches.append(mismatch)
    return mismatches


def python_stages(result: PythonDive) -> set[str]:
    """The stages the Python processing reached, by STAGES' names.

    The realtime load and clean always run (run_realtime raises when they can't), and so does the processing
    stage's track comparison (which checks each side's track itself).

    Args:
        result: The Python processing's state.

    Returns:
        The stages reached.
    """
    reached = {"realtime_files", "realtime_clean", PROCESSING_STAGE}
    for stage, produced in (
        ("realtime_inverse", result.D is not None),
        ("raw_nortek", bool(result.raw_files)),
        ("raw_load", result.raw_load is not None),
        ("raw_clean", result.raw_clean is not None),
        ("raw_inverse", result.raw_D is not None),
    ):
        if produced:
            reached.add(stage)
    return reached


def compare_stage(ref: dict[str, Any], result: PythonDive, stage: str) -> list[Mismatch]:
    """Compares one stage's variables.

    Args:
        ref: The stage's reference file contents.
        result: The Python processing's state.
        stage: The stage name (one of STAGES).

    Returns:
        The variables that differ; empty when the stage matches.
    """
    if stage == "raw_nortek":
        return _compare_nortek(ref, result)
    if stage == PROCESSING_STAGE:
        return _compare_processing(ref, result)
    if stage in ("raw_load", "raw_clean") and getattr(result, stage) is None:
        return [Mismatch(stage, "MATLAB has raw data; Python found none")]
    if stage == "raw_inverse" and result.raw_D is None:
        return [Mismatch("inverse", "MATLAB ran it; Python didn't (no raw data, or too few ensembles after cleaning)")]
    if stage == "realtime_inverse" and result.D is None:
        return [Mismatch("inverse", "MATLAB ran it; Python skipped it (too few ensembles after cleaning)")]
    mismatches = []
    for var in STAGE_VARS[stage]:
        try:
            matlab = mat_lookup(ref, var.mat_path)
        except KeyError:
            mismatches.append(Mismatch(var.mat_path, "not in the reference"))
            continue
        mismatch = compare_arrays(var.mat_path, var.python(result), matlab, var.rtol, var.atol)
        if mismatch is not None:
            mismatches.append(mismatch)
    return mismatches


def compare_fixture(
    fixture: str, ref_dir: pathlib.Path = REF_DIR, testdata_dir: pathlib.Path = TESTDATA_DIR
) -> dict[str, list[Mismatch]]:
    """Runs the Python processing on a fixture dive and compares every stage.

    Args:
        fixture: The fixture label.
        ref_dir: Directory holding the reference files.
        testdata_dir: The testdata directory holding the fixture's input files.

    Returns:
        For each stage either side produced, the variables that differ. A stage only the Python produced (MATLAB
        stopped before it) is one mismatch; one only MATLAB produced is reported by compare_stage.
    """
    files_ref = read_reference(fixture, "realtime_files", ref_dir)
    param, weights = settings_from_reference(files_ref)
    result = run_realtime(dive_netcdf(files_ref, testdata_dir), param, weights)
    raw_dir = testdata_dir / mat_value(files_ref["ref_info"]["input_dir"])
    run_raw(result, raw_dir, int(mat_value(files_ref["glider"]["dive"])), testdata_dir, param, weights)
    report = {}
    reached = python_stages(result)
    for stage in STAGES:
        if (ref_dir / f"{fixture}_{stage}.mat").exists():
            ref = files_ref if stage == "realtime_files" else read_reference(fixture, stage, ref_dir)
            report[stage] = compare_stage(ref, result, stage)
        elif stage in reached:
            report[stage] = [Mismatch(stage, "Python produced it; MATLAB didn't")]
    return report


def main(cmdline_args: list[str] = sys.argv[1:]) -> int:
    """Command line driver: compares the Python processing with the MATLAB reference for fixture dives.

    Args:
        cmdline_args: Command line arguments to parse.

    Returns:
        0 when every stage matches, 1 otherwise.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref_dir", type=pathlib.Path, default=REF_DIR, help="directory of the reference .mat files")
    ap.add_argument(
        "--testdata_dir", type=pathlib.Path, default=TESTDATA_DIR, help="directory the fixture inputs are under"
    )
    ap.add_argument("fixtures", nargs="*", help="fixture labels (default: every fixture in --ref_dir)")
    args = ap.parse_args(cmdline_args)

    fixtures = args.fixtures or list_fixtures(args.ref_dir)
    ret_val = 0
    for fixture in fixtures:
        print(fixture)
        for stage, mismatches in compare_fixture(fixture, args.ref_dir, args.testdata_dir).items():
            print(f"  {stage}: {'matches' if not mismatches else f'{len(mismatches)} variable(s) differ'}")
            for mismatch in mismatches:
                print(f"    {mismatch}")
            if mismatches:
                ret_val = 1
    return ret_val


if __name__ == "__main__":
    sys.exit(main())
