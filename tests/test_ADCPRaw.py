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

import fractions
import pathlib

import numpy as np
import pytest

import ADCPConfig
import ADCPFiles
import ADCPRaw

# A small real file: one (truncated) configuration record, then 10 Average records of 266 bytes
DAO = pathlib.Path(__file__).parent.parent / "testdata" / "downward" / "sc0001b" / "ad2cp.dao"


def _bytes() -> np.ndarray:
    return np.fromfile(DAO, dtype=np.uint8).copy()


def _starts(data: np.ndarray) -> np.ndarray:
    return ADCPRaw._record_starts(data)[0]


def _write(tmp_path: pathlib.Path, data: np.ndarray | bytes) -> pathlib.Path:
    path = tmp_path / "ad2cp.dao"
    path.write_bytes(bytes(data))
    return path


def _fix_header_checksum(data: np.ndarray, i: int) -> None:
    words = sum(int(data[i + k]) + 256 * int(data[i + k + 1]) for k in (0, 2, 4, 6))
    checksum = (ADCPRaw.HEADER_CHECKSUM_SEED + words) % 65536
    data[i + 8 : i + 10] = np.frombuffer(checksum.to_bytes(2, "little"), np.uint8)


def _config_record(text: bytes = b"GETXFAVG,ROWS=3,COLS=3\r\n") -> bytes:
    payload = bytes([ADCPRaw.FAMILY]) + text
    header = bytearray([ADCPRaw.SYNC, ADCPRaw.HEADER_SIZE, 0xA0, ADCPRaw.FAMILY])  # a text record
    header += len(payload).to_bytes(2, "little") + b"\0\0\0\0"
    rec = np.frombuffer(bytes(header) + payload, dtype=np.uint8).copy()
    _fix_header_checksum(rec, 0)
    return bytes(rec)


def test_read_nortek_real_file():
    (avg,) = ADCPRaw.read_nortek(DAO)
    assert avg.time.size == 10
    assert avg.Vel.shape == (avg.NCells, 10, avg.NBeams)
    assert avg.Amp.shape == avg.Cor.shape == avg.Vel.shape
    assert avg.Range[0] == pytest.approx(avg.BlankingDistance + avg.CellSize)


def test_read_nortek_no_records_returns_empty(tmp_path: pathlib.Path):
    assert ADCPRaw.read_nortek(_write(tmp_path, bytes(100))) == []


def test_read_nortek_bad_header_checksum_drops_the_record(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]):
    data = _bytes()
    data[_starts(data)[4] + 8] ^= 0xFF
    (avg,) = ADCPRaw.read_nortek(_write(tmp_path, data))
    # The record goes, and the one before it no longer reaches the next record
    assert avg.time.size == 8
    assert "bad header checksum" in capsys.readouterr().err


def test_read_nortek_header_checksum_high_byte_is_checked(tmp_path: pathlib.Path):
    # The whole 16-bit checksum counts, not only its low byte
    data = _bytes()
    data[_starts(data)[4] + 9] ^= 0x01
    (avg,) = ADCPRaw.read_nortek(_write(tmp_path, data))
    assert avg.time.size == 8


def test_read_nortek_sync_bytes_only_returns_empty(tmp_path: pathlib.Path):
    assert ADCPRaw.read_nortek(_write(tmp_path, bytes([ADCPRaw.SYNC] * 20000))) == []


def test_read_nortek_record_cut_off_at_the_end_is_dropped(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]):
    data = _bytes()
    # The file has a few bytes after its last record: cut into the record itself
    (avg,) = ADCPRaw.read_nortek(_write(tmp_path, data[: _starts(data)[-1] + 100]))
    assert avg.time.size == 9
    assert "incomplete record at the end" in capsys.readouterr().err


def test_read_nortek_varying_cell_size_and_blanking_use_the_median(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
):
    data = _bytes()
    base = ADCPRaw.read_nortek(DAO)[0]
    i = _starts(data)[3] + ADCPRaw.HEADER_SIZE
    data[i + 32] += 1  # cell size, mm
    data[i + 34] += 1  # blanking, cm
    (avg,) = ADCPRaw.read_nortek(_write(tmp_path, data))
    assert avg.CellSize == base.CellSize
    assert avg.BlankingDistance == base.BlankingDistance
    err = capsys.readouterr().err
    assert "Cell size varies" in err and "Blanking distance varies" in err


def test_read_nortek_echo_sounder_ensembles_are_not_read(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]):
    data = _bytes()
    for i in _starts(data):
        data[i + ADCPRaw.HEADER_SIZE + 3] |= 1 << 3  # the Echo sounder flag
    assert ADCPRaw.read_nortek(_write(tmp_path, data)) == []
    assert "echo sounder" in capsys.readouterr().err


def test_read_nortek_alternate_plan_is_skipped(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]):
    data = _bytes()
    for i in _starts(data)[6:]:
        data[i + ADCPRaw.HEADER_SIZE + 70] |= 1
    (avg,) = ADCPRaw.read_nortek(_write(tmp_path, data))
    assert avg.time.size == 6
    assert "4 ensemble(s) of the alternate plan" in capsys.readouterr().err


def test_read_nortek_odd_sized_ensemble_is_dropped(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]):
    data = _bytes()
    i = int(_starts(data)[5])
    size = int(data[i + 4]) + 256 * int(data[i + 5])
    record = data[i : i + ADCPRaw.HEADER_SIZE + size].copy()
    record[4:6] = np.frombuffer((size + 2).to_bytes(2, "little"), dtype=np.uint8)
    _fix_header_checksum(record, 0)
    grown = np.concatenate((data[:i], record, [0, 0], data[i + ADCPRaw.HEADER_SIZE + size :])).astype(np.uint8)
    (avg,) = ADCPRaw.read_nortek(_write(tmp_path, grown))
    assert avg.time.size == 9
    assert "ignoring 1 outlier" in capsys.readouterr().err


def test_read_nortek_only_odd_sizes_left_returns_nothing(tmp_path: pathlib.Path):
    # Two records, two sizes: the median matches neither, so both are dropped
    data = _bytes()
    starts = _starts(data)
    i = int(starts[1])
    size = int(data[i + 4]) + 256 * int(data[i + 5])
    record = data[i : i + ADCPRaw.HEADER_SIZE + size].copy()
    record[4:6] = np.frombuffer((size + 2).to_bytes(2, "little"), dtype=np.uint8)
    _fix_header_checksum(record, 0)
    two = np.concatenate((data[starts[0] : starts[1]], record, [0, 0])).astype(np.uint8)
    assert ADCPRaw.read_nortek(_write(tmp_path, two)) == []


def test_read_nortek_whole_configuration_records_are_skipped(tmp_path: pathlib.Path):
    # A configuration that isn't cut short doesn't split the file (Nortek_to_mat_quiet.m made chunks of it)
    data = _bytes()
    cut = int(_starts(data)[4])
    split = bytes(data[:cut]) + _config_record() + _config_record() + bytes(data[cut:])
    (avg,) = ADCPRaw.read_nortek(_write(tmp_path, split))
    assert avg.time.size == 10


def test_datenum_rolls_months_and_days_over_as_matlab():
    # MATLAB: datenum([2022 13 1 0 0 0]) is 2023-01-01; datenum([2022 3 0 12 0 0]) is 2022-02-28 12:00
    rows = np.array([[2022, 13, 1, 0, 0, 0], [2023, 1, 1, 0, 0, 0], [2022, 3, 0, 12, 0, 0]], dtype=float)
    out = ADCPRaw._datenum(rows)
    assert out[0] == out[1] == 738887.0
    assert out[2] == 738580.5


def test_matlab_round_halves_away_from_zero():
    np.testing.assert_array_equal(ADCPRaw._matlab_round(np.array([0.5, 1.5, 2.5, -0.5])), [1.0, 2.0, 3.0, -1.0])


def test_dive_files_sorted_by_half(tmp_path: pathlib.Path):
    for half in ("b", "a"):
        (tmp_path / f"sc0042{half}").mkdir()
        (tmp_path / f"sc0042{half}" / "ad2cp.dao").write_bytes(b"")
    (tmp_path / "sc0043a").mkdir()
    (tmp_path / "sc0043a" / "ad2cp.dao").write_bytes(b"")
    assert [p.parent.name for p in ADCPRaw.dive_files(tmp_path, 42)] == ["sc0042a", "sc0042b"]
    assert ADCPRaw.dive_files(tmp_path, 7) == []


def test_read_nortek_configuration_after_the_data_is_skipped(tmp_path: pathlib.Path):
    data = _bytes()
    end = int(_starts(data)[-1]) + 266
    (avg,) = ADCPRaw.read_nortek(_write(tmp_path, bytes(data[:end]) + _config_record()))
    assert avg.time.size == 10


# Larger files (the load skips files under 10 kB): 2022 (backwards mount) and 2024
SG219 = pathlib.Path(__file__).parent.parent / "testdata" / "sg219_SMODE1" / "sc0275a" / "ad2cp.dao"
SG265 = pathlib.Path(__file__).parent.parent / "testdata" / "downward" / "sc0004a" / "ad2cp.dao"


def _instrument_compass(dheading: float = 0.0, dpitch: float = 0.0, droll: float = 0.0) -> ADCPConfig.Params:
    return ADCPConfig.Params(
        use_glider_compass=False, time_limits=np.array([0.0, 2e9]), dheading=dheading, dpitch=dpitch, droll=droll
    )


def _glider(magnetic_variation: float = 0.0) -> ADCPFiles.SGData:
    glider = ADCPFiles.SGData()
    glider.magnetic_variation = magnetic_variation
    return glider


@pytest.mark.parametrize(("path", "backwards"), [(SG219, True), (SG265, False)])
def test_load_raw_instrument_compass_flips_the_backwards_mount(path: pathlib.Path, backwards: bool):
    (avg,) = ADCPRaw.read_nortek(path)
    adcp = ADCPRaw.load_raw([path], _instrument_compass(), _glider(magnetic_variation=10.0))
    assert adcp is not None
    sign = -1.0 if backwards else 1.0
    np.testing.assert_allclose(adcp.pitch, sign * avg.Pitch.astype(np.float64))
    np.testing.assert_allclose(adcp.roll, sign * avg.Roll.astype(np.float64))
    turned = np.mod(avg.Heading.astype(np.float64) + 10.0 + (180.0 if backwards else 0.0), 360.0)
    np.testing.assert_allclose(np.mod(adcp.heading, 360.0), turned, atol=1e-9)


def test_load_raw_mission_corrections_are_added():
    base = ADCPRaw.load_raw([SG265], _instrument_compass(), _glider())
    corrected = ADCPRaw.load_raw([SG265], _instrument_compass(dheading=1.0, dpitch=2.0, droll=3.0), _glider())
    assert base is not None and corrected is not None
    np.testing.assert_allclose(corrected.heading - base.heading, 1.0)
    np.testing.assert_allclose(corrected.pitch - base.pitch, 2.0)
    np.testing.assert_allclose(corrected.roll - base.roll, 3.0)


def test_load_raw_skips_small_files_and_returns_none_without_data():
    # DAO is 5.6 kB
    assert ADCPRaw.load_raw([DAO], _instrument_compass(), _glider()) is None
    assert ADCPRaw.load_raw([], _instrument_compass(), _glider()) is None


def test_load_raw_unknown_beam_map_is_left_nan(tmp_path: pathlib.Path):
    data = np.fromfile(SG265, dtype=np.uint8).copy()
    starts = _starts(data)
    for i in starts[:3]:
        data[i + ADCPRaw.HEADER_SIZE + 54 : i + ADCPRaw.HEADER_SIZE + 56] = [0x21, 0x03]  # 0x321
    adcp = ADCPRaw.load_raw([_write(tmp_path, data)], _instrument_compass(), _glider())
    assert adcp is not None
    assert np.isnan(adcp.U[:, :3]).all() and np.isnan(adcp.Ux[:, :3]).all() and np.isnan(adcp.TiltFactor[:3]).all()
    assert np.isfinite(adcp.TiltFactor[3:]).all()


def test_load_raw_keeps_the_time_limits_and_looks_down():
    (avg,) = ADCPRaw.read_nortek(SG265)
    limits = np.array([avg.time[10], avg.time[-11]])
    param = ADCPConfig.Params(use_glider_compass=False, time_limits=limits, up_looking=False)
    adcp = ADCPRaw.load_raw([SG265], param, _glider())
    assert adcp is not None
    assert adcp.time.size == avg.time.size - 20
    assert adcp.U.shape == (avg.NCells, avg.time.size - 20)
    # The correlation isn't cut to the time limits (MATLAB's load_raw)
    assert adcp.C.shape == (avg.NCells, avg.time.size)
    assert (adcp.TiltFactor < 0).all()


def test_rotate_level_north_is_identity_after_the_beam_transform():
    vel = np.ones((2, 1, 3), dtype=np.float32)
    xyz, enu, tilt = ADCPRaw.rotate(vel, np.array([90.0]), np.array([0.0]), np.array([0.0]), np.eye(3))
    np.testing.assert_allclose(xyz, vel)
    # Heading 90 (east): x forward points east, y (port) north
    np.testing.assert_allclose(enu[:, 0, :], [[1.0, 1.0, 1.0]] * 2, atol=1e-6)
    np.testing.assert_allclose(tilt, [1.0])


def _exact_fma_f32(a: np.float32, b: np.float32, c: np.float32) -> np.float32:
    # Exact a * b + c, rounded once to single (round half to even): bracket it between neighbouring singles
    exact = fractions.Fraction(float(a)) * fractions.Fraction(float(b)) + fractions.Fraction(float(c))
    near = np.float32(float(exact))
    lo, hi = (
        (np.nextafter(near, np.float32(-np.inf)), near)
        if fractions.Fraction(float(near)) > exact
        else (near, np.nextafter(near, np.float32(np.inf)))
    )
    d_lo, d_hi = exact - fractions.Fraction(float(lo)), fractions.Fraction(float(hi)) - exact
    if d_lo != d_hi:
        return lo if d_lo < d_hi else hi
    return lo if int(lo.view(np.int32)) % 2 == 0 else hi


def test_fma_f32_is_the_exact_fused_result():
    rng = np.random.default_rng(42)
    a, b, c = ((rng.standard_normal(2000) * 10.0 ** rng.integers(-3, 3, 2000)).astype(np.float32) for _ in range(3))
    got = ADCPRaw._fma_f32(a, b, c)
    assert got.dtype == np.float32
    expected = [_exact_fma_f32(x, y, z) for x, y, z in zip(a, b, c, strict=True)]
    np.testing.assert_array_equal(got, expected)


def test_fma_f32_does_not_double_round():
    # (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 lands exactly halfway between two singles; + 2^-80 is just above it,
    # so the fused result rounds up. Rounding to double first would lose the 2^-80 and round the tie to even
    # (down).
    a = np.array([1 + 2.0**-12], dtype=np.float32)
    c = np.array([2.0**-80], dtype=np.float32)
    assert ADCPRaw._fma_f32(a, a, c)[0] == np.float32(1 + 2.0**-11 + 2.0**-23)
    assert ADCPRaw._fma_f32(a, a, -c)[0] == np.float32(1 + 2.0**-11)
    # Naive double rounding gets the first one wrong
    assert np.float32(float(a[0]) * float(a[0]) + float(c[0])) == np.float32(1 + 2.0**-11)


def test_matvec_f32_sums_as_fused_multiply_adds_in_order():
    rng = np.random.default_rng(7)
    m = rng.standard_normal((50, 3, 3)).astype(np.float32)
    v = rng.standard_normal((50, 3)).astype(np.float32)
    got = ADCPRaw._matvec_f32(m, v)
    for n in range(50):
        for i in range(3):
            t = m[n, i, 0] * v[n, 0]
            t = _exact_fma_f32(m[n, i, 1], v[n, 1], t)
            assert got[n, i] == _exact_fma_f32(m[n, i, 2], v[n, 2], t)


def test_near_glider_timeseries_means_the_first_two_bins_ignoring_nan():
    adcp = ADCPFiles.ADCPRealtimeData()
    adcp.time = np.array([1.0, 2.0, 3.0])
    adcp.Ux = np.array([[1.0, np.nan, np.nan], [3.0, 4.0, np.nan], [100.0, 100.0, 100.0]])
    adcp.Uy = adcp.Ux * 2
    adcp.Uz = adcp.Ux * 3
    ts = ADCPRaw.near_glider_timeseries(adcp)
    np.testing.assert_array_equal(ts.Ux, [2.0, 4.0, np.nan])
    np.testing.assert_array_equal(ts.Uz, [6.0, 12.0, np.nan])
    np.testing.assert_array_equal(ts.time, adcp.time)


def test_add_speed_ttw_interpolates_the_solution_speed_nan_outside():
    ts = ADCPRaw.NearGliderTimeseries(time=np.array([0.0, 15.0, 25.0, 40.0]))
    D = ADCPFiles.ADCPInverseResults()
    D.time = np.array([10.0, 20.0, 30.0])
    D.UVttw_solution = np.array([3.0 + 4.0j, 0.0 + 0.0j, 6.0 + 8.0j])  # |UV| 5, 0, 10
    D.Wttw_solution = np.array([0.0, 0.0, 0.0])
    ADCPRaw.add_speed_ttw(ts, D)
    np.testing.assert_array_equal(ts.speed_ttw_solution, [np.nan, 2.5, 5.0, np.nan])
