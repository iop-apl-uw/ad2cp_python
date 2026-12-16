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

"""ADCPRaw.py - Post-mission processing of the raw AD2CP files (scicon ``ad2cp.dao``), ported from ad2cp_matlab.

The functions follow ad2cp_matlab's ``Nortek_to_mat_quiet.m`` (the file reader), ``Nortek_Rotate_LR.m`` (beam to
glider to Earth) and ``ad2cp_matlab_load_raw.m`` (one dive's files, ready for ``ADCP.CleanADCP``).
"""

import pathlib
import sys
import warnings
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

import ADCPConfig
import ADCPFiles
import ADCPRealtime
import ADCPUtils
import ExtendedDataClass

if "BaseLog" in sys.modules:
    from BaseLog import log_warning  # ty: ignore[import-not-found]
else:
    from ADCPLog import log_warning

SYNC = 0xA5
HEADER_SIZE = 10
FAMILY = 0x10
ID_AVERAGE = 0x16
ID_TEXT = 0xA0
# A Text record whose first byte is 0x10 is the instrument configuration; Nortek_to_mat gives it this made-up ID
ID_CONFIG = 0xFF
# Header checksum: the low byte of Nortek's 0xB58C seed plus the header's even bytes
HEADER_CHECKSUM_SEED = 140
# MATLAB datenum of 1970-01-01
DATENUM_1970 = 719529.0

# Beam to glider (x forward, y port, z up) transformations for the glider AD2CP's three slanted beams, by beam map:
# the descent's beams 1, 2 and 4 (0x421) and the climb's 2, 3 and 4 (0x432). The scicon's copy of the instrument
# configuration (which would hold the matrix) is always cut short, so these are always the ones used.
BEAM_MAP_DESCENT = 0x421
BEAM_MAP_CLIMB = 0x432
XFAVG_DESCENT = np.array([[1.3564, -0.5056, -0.5056], [0.0, -1.1831, 1.1831], [0.0, 0.5518, 0.5518]])
XFAVG_CLIMB = np.array([[0.5056, -1.3564, 0.5056], [-1.1831, 0.0, 1.1831], [0.5518, 0.0, 0.5518]])
# Before 2023 the AD2CP was mounted facing backwards: heading turned 180 degrees, pitch and roll negated
BACKWARDS_MOUNT_BEFORE = 1672531200.0  # 2023-01-01T00:00:00Z
# Files smaller than this hold no useful data (load_raw skips them)
MIN_FILE_BYTES = 10000
# The AD2CP's beams are optimized for a pitch of 17.4 degrees
AD2CP_DESIGN_PITCH = 17.4


@dataclass
class NortekAverage(ExtendedDataClass.ExtendedDataClass):
    """One chunk's Average ensembles, as ``Nortek_to_mat_quiet.m`` returns them (MATLAB's field names).

    Per-cell arrays are cells x ensembles (x beams); per-ensemble ones have one value for each ensemble.
    """

    time: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    Svel: npt.NDArray[np.float32] = field(default_factory=(lambda: np.empty(0, dtype=np.float32)))
    Temperature: npt.NDArray[np.float32] = field(default_factory=(lambda: np.empty(0, dtype=np.float32)))
    Pressure: npt.NDArray[np.float32] = field(default_factory=(lambda: np.empty(0, dtype=np.float32)))
    Heading: npt.NDArray[np.float32] = field(default_factory=(lambda: np.empty(0, dtype=np.float32)))
    Pitch: npt.NDArray[np.float32] = field(default_factory=(lambda: np.empty(0, dtype=np.float32)))
    Roll: npt.NDArray[np.float32] = field(default_factory=(lambda: np.empty(0, dtype=np.float32)))
    NCells: int = 0
    CY: npt.NDArray[np.uint8] = field(default_factory=(lambda: np.empty(0, dtype=np.uint8)))
    NBeams: int = 0
    CellSize: np.float32 = field(default_factory=(lambda: np.float32(np.nan)))
    BlankingDistance: np.float32 = field(default_factory=(lambda: np.float32(np.nan)))
    NominalCorr: npt.NDArray[np.uint8] = field(default_factory=(lambda: np.empty(0, dtype=np.uint8)))
    Battery: npt.NDArray[np.uint16] = field(default_factory=(lambda: np.empty(0, dtype=np.uint16)))
    Magnetometer: npt.NDArray[np.int16] = field(default_factory=(lambda: np.empty((3, 0), dtype=np.int16)))
    Accelerometer: npt.NDArray[np.float32] = field(default_factory=(lambda: np.empty((3, 0), dtype=np.float32)))
    AmbiguityVel: npt.NDArray[np.float32] = field(default_factory=(lambda: np.empty(0, dtype=np.float32)))
    Beam_map: npt.NDArray[np.uint16] = field(default_factory=(lambda: np.empty(0, dtype=np.uint16)))
    Error: npt.NDArray[np.uint16] = field(default_factory=(lambda: np.empty(0, dtype=np.uint16)))
    Status0: npt.NDArray[np.uint16] = field(default_factory=(lambda: np.empty(0, dtype=np.uint16)))
    Status: npt.NDArray[np.uint32] = field(default_factory=(lambda: np.empty(0, dtype=np.uint32)))
    zUP: bool = False
    EnsembleCount: npt.NDArray[np.uint32] = field(default_factory=(lambda: np.empty(0, dtype=np.uint32)))
    # cells x ensembles x beams; NaN where the instrument flagged no data
    Vel: npt.NDArray[np.float32] = field(default_factory=(lambda: np.empty((0, 0, 0), dtype=np.float32)))
    Amp: npt.NDArray[np.uint8] = field(default_factory=(lambda: np.empty((0, 0, 0), dtype=np.uint8)))
    Cor: npt.NDArray[np.uint8] = field(default_factory=(lambda: np.empty((0, 0, 0), dtype=np.uint8)))
    # Distance of each cell from the instrument (the first cell is one CellSize past the blanking distance)
    Range: npt.NDArray[np.float32] = field(default_factory=(lambda: np.empty(0, dtype=np.float32)))
    RecSize: int = 0


def _u16(data: npt.NDArray[np.uint8], at: npt.NDArray[np.int64]) -> npt.NDArray[np.uint16]:
    """Little-endian unsigned 16-bit values at byte offsets ``at``."""
    return (data[at].astype(np.uint16) | (data[at + 1].astype(np.uint16) << 8)).astype(np.uint16)


def _i16(data: npt.NDArray[np.uint8], at: npt.NDArray[np.int64]) -> npt.NDArray[np.int16]:
    """Little-endian signed 16-bit values at byte offsets ``at``."""
    return _u16(data, at).astype(np.int16)  # wraps, as a C cast: the two's complement value


def _u32(data: npt.NDArray[np.uint8], at: npt.NDArray[np.int64]) -> npt.NDArray[np.uint32]:
    """Little-endian unsigned 32-bit values at byte offsets ``at``."""
    out = np.zeros(np.shape(at), dtype=np.uint32)
    for k in range(4):
        out |= data[at + k].astype(np.uint32) << np.uint32(8 * k)
    return out


def _scaled(raw: npt.NDArray, factor: float) -> npt.NDArray[np.float32]:
    """``single(raw) * factor`` as MATLAB computes it: a single times a double is worked in double, then rounded.

    Args:
        raw: The integer values.
        factor: The scale factor.

    Returns:
        The scaled values, single precision.
    """
    return (raw.astype(np.float32).astype(np.float64) * factor).astype(np.float32)


def _matlab_round(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Rounds half away from zero, as MATLAB's integer conversion does (numpy rounds half to even)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _datenum(fields: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """MATLAB's ``datenum`` of rows ``[year month day hour minute second]``.

    Months and days out of range roll over, as in MATLAB (numpy's month and day arithmetic).
    """
    year = fields[:, 0].astype(np.int64)
    month = fields[:, 1].astype(np.int64)
    day = fields[:, 2].astype(np.int64)
    months = (year - 1970) * 12 + (month - 1)
    first = np.datetime64("1970-01", "M") + months.astype("timedelta64[M]")
    days = (first.astype("datetime64[D]") - np.datetime64("1970-01-01", "D")).astype(np.int64) + (day - 1)
    seconds = fields[:, 3] * 3600.0 + fields[:, 4] * 60.0 + fields[:, 5]
    return (days + DATENUM_1970) + seconds / 86400.0


def _record_starts(data: npt.NDArray[np.uint8]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Finds the records of an AD2CP file: their start offsets and sizes (header included).

    As ``Nortek_to_mat_quiet.m``: sync bytes with the header size and family bytes, the header checksum's low
    byte, then drops records whose size doesn't reach the next record (a spurious sync byte, or a record cut short
    - the scicon's copy of the configuration always is) and a record running past the end of the file.

    Args:
        data: The file's bytes.

    Returns:
        The records' start offsets and sizes.
    """
    ii = np.nonzero(data == SYNC)[0].astype(np.int64)
    # Room for the header and the first data byte (MATLAB drops only the last sync byte this close to the end)
    ii = ii[ii < data.size - HEADER_SIZE]
    ii = ii[(data[ii + 1] == HEADER_SIZE) & (data[ii + 3] == FAMILY)]
    checksum = (HEADER_CHECKSUM_SEED + data[ii].astype(np.int64) + data[ii + 2] + data[ii + 4] + data[ii + 6]) % 256
    bad = checksum != data[ii + 8]
    if np.any(bad):
        log_warning(f"{np.count_nonzero(bad)} bad header checksum(s)")
        ii = ii[~bad]
    sz = _u16(data, ii + 4).astype(np.int64) + HEADER_SIZE
    # A record must end where the next one starts
    broken = np.concatenate((np.diff(ii) != sz[:-1], np.zeros(min(ii.size, 1), dtype=bool)))
    ii, sz = ii[~broken], sz[~broken]
    # ... and inside the file
    past_end = ii + sz > data.size
    if np.any(past_end):
        log_warning("An incomplete record at the end of the file")
        ii, sz = ii[~past_end], sz[~past_end]
    return ii, sz


def _chunks(record_id: npt.NDArray[np.uint8]) -> list[tuple[int, int]]:
    """Splits the records at each configuration record, as ``Nortek_to_mat_quiet.m`` (merging empty chunks).

    Args:
        record_id: Each record's ID (``ID_CONFIG`` for a configuration).

    Returns:
        Each chunk's first and last-plus-one record index.
    """
    starts = np.unique(np.concatenate(([0], np.nonzero(record_id == ID_CONFIG)[0])))
    # A configuration right after another starts no new chunk
    keep = np.unique(np.concatenate(([0], np.nonzero(np.diff(starts) > 1)[0] + 1)))
    starts = np.unique(np.concatenate(([0], starts[keep], [record_id.size])))
    return [(int(a), int(b)) for a, b in zip(starts[:-1], starts[1:], strict=True)]


def _decode_average(data: npt.NDArray[np.uint8], iii: npt.NDArray[np.int64], rec_size: int) -> NortekAverage:
    """Decodes one chunk's Average records (AD2CP data record format, as ``Nortek_to_mat_quiet.m``).

    Args:
        data: The file's bytes.
        iii: The records' start offsets.
        rec_size: Their size (header included).

    Returns:
        The decoded ensembles.
    """
    d = NortekAverage()
    n = iii.size
    h = iii + HEADER_SIZE  # data starts after the header
    cfg = data[h + 2]
    has_vel = bool(cfg[0] & (1 << 5))
    has_amp = bool(cfg[0] & (1 << 6))
    has_cor = bool(cfg[0] & (1 << 7))
    has_echo = bool(data[h[0] + 3] & (1 << 3))

    # Time: year since 1900, month from 0, day, hour, minute, second, then hundreds of microseconds
    t = np.stack([data[h + 8 + k].astype(np.float64) for k in range(6)], axis=1)
    t[:, 0] += 1900
    t[:, 1] += 1
    hundred_us = data[h + 14].astype(np.float64) + 256.0 * data[h + 15]
    mtime = _datenum(t) + hundred_us * 100.0 / 1e6 / 86400.0
    d.time = (mtime - DATENUM_1970) * 86400.0

    f32 = np.float32
    d.Svel = _scaled(_i16(data, h + 16), 0.1)
    d.Temperature = _scaled(_i16(data, h + 18), 0.01)
    d.Pressure = _scaled(_u32(data, h + 20), 0.001)
    d.Heading = _scaled(_u16(data, h + 24), 0.01)
    d.Pitch = _scaled(_i16(data, h + 26), 0.01)
    d.Roll = _scaled(_i16(data, h + 28), 0.01)

    if not has_echo:
        d.NCells = int(_u16(data, h[:1] + 30)[0]) % 1024
        d.CY = np.unique((data[h + 31] & 12) // 4 + 1).astype(np.uint8)
        d.NBeams = int(data[h[0] + 31] & 240) // 16
    else:
        d.NCells = int(_u16(data, h[:1] + 30)[0])

    cell_size = np.unique(_u16(data, h + 32))
    if cell_size.size > 1:
        log_warning("Cell size varies - using the median")
        cell_size = np.median(_u16(data, h + 32))
    d.CellSize = _scaled(np.asarray(cell_size).ravel()[:1], 1e-3)[0]
    blanking = np.unique(_u16(data, h + 34))
    if blanking.size > 1:
        log_warning("Blanking distance varies - using the median")
        blanking = np.median(_u16(data, h + 34))
    # cm for the regular ensembles, mm for Echo
    d.BlankingDistance = _scaled(np.asarray(blanking).ravel()[:1], 1e-3 if has_echo else 1e-2)[0]
    d.NominalCorr = np.unique(data[h + 36])
    d.Battery = _u16(data, h + 38)
    d.Magnetometer = np.stack([_i16(data, h + 40 + 2 * k) for k in range(3)])
    d.Accelerometer = np.stack([_i16(data, h + 46 + 2 * k).astype(f32) / f32(16384) for k in range(3)])
    # The velocity scaling (a power of ten) can change between records
    scale = np.power(f32(10), data[h + 58].view(np.int8).astype(f32))
    amb = _u16(data, h + 52).astype(f32)
    finest = scale == scale.min()
    d.AmbiguityVel = np.unique(amb[finest] * scale[finest])
    d.Beam_map = _u16(data, h + 54)
    d.Error = _u16(data, h + 64)
    d.Status0 = _u16(data, h + 66)
    d.Status = _u32(data, h + 68)
    # Orientation, bits 25-27 (ZUP = 4); MATLAB's Status/2^25 rounds to the nearest integer
    orientation = np.mod(_matlab_round(d.Status.astype(np.float64) / 2.0**25), 8)
    d.zUP = bool(np.mean(orientation == 4) > 0.5)
    d.EnsembleCount = _u32(data, h + 72)

    at = h + 76
    cells_beams = d.NCells * d.NBeams
    if has_vel:
        # MATLAB reshapes each record's values cells-first, then beams: (cells, beams, records) in Fortran order
        idx = at[np.newaxis, :] + 2 * np.arange(cells_beams)[:, np.newaxis]
        raw = _i16(data, idx).reshape((d.NCells, d.NBeams, n), order="F")
        vel = raw.astype(f32)
        vel[raw == -32768] = np.nan
        d.Vel = np.transpose(vel, (0, 2, 1)) * scale[np.newaxis, :, np.newaxis]
        at = at + 2 * cells_beams
    if has_amp:
        idx = at[np.newaxis, :] + np.arange(cells_beams)[:, np.newaxis]
        d.Amp = np.transpose(data[idx].reshape((d.NCells, d.NBeams, n), order="F"), (0, 2, 1))
        at = at + cells_beams
    if has_cor:
        idx = at[np.newaxis, :] + np.arange(cells_beams)[:, np.newaxis]
        d.Cor = np.transpose(data[idx].reshape((d.NCells, d.NBeams, n), order="F"), (0, 2, 1))
        at = at + cells_beams
    # Echo and AHRS data follow; the raw processing uses neither (and the gliders' AD2CPs record neither)

    d.Range = d.BlankingDistance + d.CellSize * np.arange(1, d.NCells + 1, dtype=f32)
    d.RecSize = rec_size
    return d


def dive_files(raw_dir: pathlib.Path, dive: int) -> list[pathlib.Path]:
    """Lists a dive's raw AD2CP files: ``sc<dive>*/ad2cp.dao`` (the dive's halves, a and b), sorted.

    Args:
        raw_dir: The directory holding the scicon dive directories.
        dive: The dive number.

    Returns:
        The files, sorted by name; empty when there are none.
    """
    return sorted(raw_dir.glob(f"sc{dive % 10000:04d}*/ad2cp.dao"))


def read_nortek(filename: pathlib.Path) -> list[NortekAverage]:
    """Reads an AD2CP file's Average ensembles, as ``Nortek_to_mat_quiet.m`` (``N{k}.Average``).

    The file splits into chunks at each configuration record, and each chunk into the two measurement plans when
    the alternate plan is in use; each part's ensembles are returned separately, in MATLAB's order (chunk, then
    plan). Burst, Echo and Text records are skipped - the raw processing uses only the Average ones.

    Args:
        filename: The AD2CP file (a scicon ``ad2cp.dao``).

    Returns:
        One ``NortekAverage`` per chunk and plan that has Average ensembles; empty when the file has none.
    """
    data = np.fromfile(filename, dtype=np.uint8)
    ii, sz = _record_starts(data)
    if ii.size == 0:
        return []
    record_id = data[ii + 2].copy()
    record_id[(record_id == ID_TEXT) & (data[ii + HEADER_SIZE] == FAMILY)] = ID_CONFIG

    # The alternate-plan flag: bit 0 of the status' third byte (data offset 70), for the data records
    plan = np.zeros(ii.size, dtype=np.uint8)
    non_text = record_id < ID_TEXT
    plan[non_text] = data[ii[non_text] + HEADER_SIZE + 70] & 1
    n_plans = 2 if np.any(plan > 0) else 1

    out = []
    for first, end in _chunks(record_id):
        for p in range(n_plans):
            ix = np.nonzero((record_id == ID_AVERAGE) & (plan == p))[0]
            ix = ix[(ix >= first) & (ix < end)]
            if ix.size == 0:
                continue
            # The record size can't change within a chunk: drop the odd ones out
            if np.unique(sz[ix]).size > 1:
                odd = sz[ix] != np.median(sz[ix])
                log_warning(f"{filename}: the ensemble size changes - ignoring {np.count_nonzero(odd)} outlier(s)")
                ix = ix[~odd]
                if ix.size == 0:
                    continue
            out.append(_decode_average(data, ii[ix], int(sz[ix[0]])))
    return out


def _fma_f32(
    a: npt.NDArray[np.float32], b: npt.NDArray[np.float32], c: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """Fused multiply-add in single precision, ``a * b + c`` rounded once, the same on every platform.

    A single x single product is exact in double. The sum with ``c`` is made exact too (TwoSum: the double
    sum plus its rounding error), then rounded to odd in double - nudged one double ulp toward the error when
    it isn't exact and lands on an even mantissa - so the rounding to single gives the correctly rounded
    fused result (round-to-odd at 53 bits >= 24 + 2 can't double-round).

    Args:
        a: First factors.
        b: Second factors.
        c: Addends.

    Returns:
        The fused results, single.
    """
    prod = a.astype(np.float64) * b.astype(np.float64)
    add = np.broadcast_to(c, prod.shape).astype(np.float64)
    total = prod + add
    virtual = total - prod
    err = (prod - (total - virtual)) + (add - virtual)
    even = np.bitwise_and(total.view(np.int64), 1) == 0
    total = np.where((err != 0) & even, np.nextafter(total, np.copysign(np.inf, err)), total)
    return total.astype(np.float32)


def _matvec_f32(m: npt.NDArray[np.float32], v: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Multiplies 3x3 matrices by 3-vectors in single precision, as MATLAB does on arm64.

    MATLAB (on Apple silicon) sums with fused multiply-adds: ``fma(m2, v2, fma(m1, v1, m0 v0))``. numpy's
    ``einsum`` does the same on arm64 but not on x86_64, where its last bit differs from MATLAB's - so the
    chain is spelled out, with each fused step emulated exactly (``_fma_f32``).

    Args:
        m: The matrices, ... x 3 x 3 (broadcast against ``v``).
        v: The vectors, ... x 3.

    Returns:
        The products, ... x 3.
    """
    v = v[..., np.newaxis, :]
    out = m[..., 0] * v[..., 0]
    out = _fma_f32(m[..., 1], v[..., 1], out)
    return _fma_f32(m[..., 2], v[..., 2], out)


def rotate(
    vel: npt.NDArray[np.float32],
    heading: npt.NDArray[np.float64],
    pitch: npt.NDArray[np.float64],
    roll: npt.NDArray[np.float64],
    xfavg: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Rotates beam velocities to the glider frame, then to Earth, as ``Nortek_Rotate_LR.m``.

    In single precision, as MATLAB computes it: the velocities are single, so each transformation matrix is
    rounded to single and multiplied in single.

    Args:
        vel: Beam velocities, cells x ensembles x beams (3).
        heading: Heading of each ensemble, degrees.
        pitch: Pitch of each ensemble, degrees.
        roll: Roll of each ensemble, degrees.
        xfavg: The 3x3 beam to glider (x forward, y port, z up) transformation.

    Returns:
        The glider-frame (XYZ) and Earth-frame (ENU) velocities, cells x ensembles x 3, and each ensemble's tilt
        factor (the z component of the rotated vertical: cos(pitch) cos(roll)).
    """
    f32 = np.float32
    vel_xyz = _matvec_f32(xfavg.astype(f32), vel.astype(f32))
    xyz2enu = np.empty((vel.shape[1], 3, 3))
    for nn in range(vel.shape[1]):
        H, P = ADCPRealtime._heading_tilt_matrices(
            np.pi * (heading[nn] - 90.0) / 180.0, np.pi * pitch[nn] / 180.0, np.pi * roll[nn] / 180.0
        )
        xyz2enu[nn] = H @ P
    vel_enu = _matvec_f32(xyz2enu.astype(f32), vel_xyz)
    tilt = (np.cos(np.pi * pitch / 180.0) * np.cos(np.pi * roll / 180.0)).astype(f32)
    return vel_xyz, vel_enu, tilt


def _glider_angles(
    avg: NortekAverage, glider: ADCPFiles.SGData, param: ADCPConfig.Params
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The heading, pitch and roll for each ensemble, as ``ad2cp_matlab_load_raw.m`` sets them.

    With ``use_glider_compass`` (the default), the glider's own, interpolated onto the ensembles; otherwise the
    AD2CP's, with the magnetic variation added. Before 2023 the instrument faced backwards. The mission-long
    corrections are added last.

    Args:
        avg: The ensembles.
        glider: The glider's data (engineering heading, pitch and roll, magnetic variation).
        param: Processing parameters.

    Returns:
        Heading, pitch and roll, degrees.
    """
    backwards = avg.time.size > 0 and np.min(avg.time) < BACKWARDS_MOUNT_BEFORE
    sign = -1.0 if backwards else 1.0
    if param.use_glider_compass:
        turn = 180.0 if backwards else 0.0
        heading = ADCPUtils.course_interp(glider.time, glider.eng_head + glider.magnetic_variation + turn, avg.time)
        # MATLAB's interp1: NaN outside the glider's data
        pitch = np.interp(avg.time, glider.time, sign * glider.eng_pitchAng, left=np.nan, right=np.nan)
        roll = np.interp(avg.time, glider.time, sign * glider.eng_rollAng, left=np.nan, right=np.nan)
    else:
        heading = avg.Heading.astype(np.float64) + glider.magnetic_variation
        pitch = avg.Pitch.astype(np.float64)
        roll = avg.Roll.astype(np.float64)
        if backwards:
            # MATLAB tests a field it has removed (Mtime) here and fails; this is what it means to do
            heading = ADCPUtils.course_interp(avg.time, heading + 180.0, avg.time)
            pitch = -pitch
            roll = -roll
    return heading + param.dheading, pitch + param.dpitch, roll + param.droll


def load_raw(
    files: list[pathlib.Path], param: ADCPConfig.Params, glider: ADCPFiles.SGData
) -> ADCPFiles.ADCPRealtimeData | None:
    """Loads a dive's raw AD2CP files into Earth-frame velocities, as ``ad2cp_matlab_load_raw.m``.

    Each file's ensembles are rotated with the glider's heading, pitch and roll, using the descent or climb beam
    transformation by each ensemble's beam map (others - a firmware fault gave some 0x321 - are left NaN), and
    those within ``param.time_limits`` are kept. Depth is from the AD2CP's pressure (``CleanADCP`` replaces it
    with the glider's, by default).

    Args:
        files: The dive's ``ad2cp.dao`` files (``dive_files``).
        param: Processing parameters (``time_limits`` set).
        glider: The glider's data for the dive.

    Returns:
        The data, laid out as the realtime data (cells x ensembles) for ``ADCP.CleanADCP``; None when no file has
        any ensembles.
    """
    parts: dict[str, list[npt.NDArray]] = {
        name: []
        for name in (
            "U",
            "V",
            "W",
            "Z",
            "Z0",
            "time",
            "TiltFactor",
            "C",
            "A",
            "Ux",
            "Uy",
            "Uz",
            "heading",
            "pitch",
            "roll",
            "Svel",
            "pressure",
        )
    }
    last: NortekAverage | None = None
    for filename in files:
        if filename.stat().st_size < MIN_FILE_BYTES:
            continue
        for avg in read_nortek(filename):
            heading, pitch, roll = _glider_angles(avg, glider, param)
            n_cells, n_ens = avg.Vel.shape[:2]
            vel_xyz = np.full((n_cells, n_ens, 3), np.nan, dtype=np.float32)
            vel_enu = np.full((n_cells, n_ens, 3), np.nan, dtype=np.float32)
            tilt = np.full(n_ens, np.nan, dtype=np.float32)
            for beam_map, xfavg in ((BEAM_MAP_DESCENT, XFAVG_DESCENT), (BEAM_MAP_CLIMB, XFAVG_CLIMB)):
                mapped = avg.Beam_map == beam_map
                if not mapped.any():
                    continue
                xyz, enu, tf = rotate(avg.Vel[:, mapped, :], heading[mapped], pitch[mapped], roll[mapped], xfavg)
                vel_xyz[:, mapped, :] = xyz
                vel_enu[:, mapped, :] = enu
                tilt[mapped] = tf
            ia = (avg.time >= param.time_limits[0]) & (avg.time <= param.time_limits[1])
            # A quick depth from the pressure; single, as in MATLAB (each step worked in double, then rounded)
            z0 = _scaled(_scaled(_scaled(avg.Pressure, 1e4), 1 / 1030), 1 / 9.8)
            zup = np.float32(1.0 if avg.zUP else -1.0)
            z = z0[np.newaxis, :] - (avg.Range[:, np.newaxis] * zup) * tilt[np.newaxis, :]
            parts["U"].append(vel_enu[:, ia, 0])
            parts["V"].append(vel_enu[:, ia, 1])
            parts["W"].append(vel_enu[:, ia, 2])
            # MATLAB averages the correlation and amplitude over the beams for every ensemble, not just those
            # within the time limits (see ADCP.CleanADCP's correlation mask)
            parts["C"].append(np.mean(avg.Cor.astype(np.float64), axis=2))
            parts["A"].append(np.mean(avg.Amp.astype(np.float64), axis=2))
            parts["Ux"].append(vel_xyz[:, ia, 0])
            parts["Uy"].append(vel_xyz[:, ia, 1])
            parts["Uz"].append(vel_xyz[:, ia, 2])
            parts["Z"].append(z[:, ia])
            parts["Z0"].append(z0[ia])
            parts["time"].append(avg.time[ia])
            parts["TiltFactor"].append(tilt[ia])
            parts["heading"].append(heading[ia])
            parts["pitch"].append(pitch[ia])
            parts["roll"].append(roll[ia])
            parts["Svel"].append(avg.Svel.astype(np.float64)[ia])
            parts["pressure"].append(avg.Pressure.astype(np.float64)[ia])
            last = avg
    if last is None:
        return None

    adcp = ADCPFiles.ADCPRealtimeData()
    for name, pieces in parts.items():
        adcp[name] = np.concatenate(pieces, axis=pieces[0].ndim - 1).astype(np.float64)
    adcp.coordinateSystem = 1  # the velocities are rotated here: U/V/W Earth, Ux/Uy/Uz glider frame
    adcp.Range = last.Range.astype(np.float64)
    adcp.cellSize = float(last.CellSize)
    adcp.blanking = float(last.BlankingDistance)
    adcp.TiltFactor_ad2cp = np.cos(np.pi * (adcp.pitch - np.sign(adcp.pitch) * AD2CP_DESIGN_PITCH) / 180.0) * np.cos(
        np.pi * adcp.roll / 180.0
    )
    # Negative when looking down (by definition)
    if not param.up_looking:
        adcp.TiltFactor = -adcp.TiltFactor
        adcp.TiltFactor_ad2cp = -adcp.TiltFactor_ad2cp
    return adcp


@dataclass
class NearGliderTimeseries(ExtendedDataClass.ExtendedDataClass, ADCPFiles.SaveToHDF5):
    """The raw data's velocities next to the glider, in the glider's frame: one value per ensemble."""

    time: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    Ux: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    Uy: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    Uz: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))
    # The inverse's speed through the water at each ensemble (ad2cp_matlab 2025b): see add_speed_ttw
    speed_ttw_solution: npt.NDArray[np.float64] = field(default_factory=(lambda: np.empty(0)))


# The bins averaged for the near-glider time series (MATLAB's iz = 1:2)
NEAR_GLIDER_BINS = slice(0, 2)


def near_glider_timeseries(adcp: ADCPFiles.ADCPRealtimeData) -> NearGliderTimeseries:
    """The glider-frame velocities closest to the glider, as ``ad2cp_matlab_processing.m``'s ``timeseries_adcp``.

    The mean, ignoring NaNs, of the first two bins (of those kept) of the cleaned raw data's Ux, Uy and Uz.

    Args:
        adcp: The cleaned raw data.

    Returns:
        The time series; NaN for an ensemble with neither bin.
    """
    ts = NearGliderTimeseries(time=adcp.time.copy())
    with warnings.catch_warnings():
        # MATLAB's mean(..., 'omitnan') of nothing is NaN, quietly
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for name in ("Ux", "Uy", "Uz"):
            ts[name] = np.nanmean(adcp[name][NEAR_GLIDER_BINS, :], axis=0)
    return ts


def add_speed_ttw(ts: NearGliderTimeseries, D: ADCPFiles.ADCPInverseResults) -> None:
    """Adds the inverse's speed through the water to the time series, as ``ad2cp_matlab_processing.m`` (2025b).

    ``interp1(glider_time, sqrt(uttw.^2+vttw.^2+wttw.^2), adcp_raw.time)``: the speed of the inverse's
    solution, on its time grid, interpolated to the ensembles' times; NaN outside the grid, as interp1.

    Args:
        ts: The near-glider time series, updated in place.
        D: The inverse's results for the same data.
    """
    speed = np.sqrt(np.real(D.UVttw_solution) ** 2 + np.imag(D.UVttw_solution) ** 2 + D.Wttw_solution**2)
    ts.speed_ttw_solution = np.interp(ts.time, D.time, speed, left=np.nan, right=np.nan)
