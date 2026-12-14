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
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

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
