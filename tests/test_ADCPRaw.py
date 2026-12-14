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

import numpy as np
import pytest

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
    data[i + 8] = (ADCPRaw.HEADER_CHECKSUM_SEED + sum(int(data[i + k]) for k in (0, 2, 4, 6))) % 256


def _config_record(text: bytes = b"GETXFAVG,ROWS=3,COLS=3\r\n") -> bytes:
    payload = bytes([ADCPRaw.FAMILY]) + text
    header = bytearray([ADCPRaw.SYNC, ADCPRaw.HEADER_SIZE, ADCPRaw.ID_TEXT, ADCPRaw.FAMILY])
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


def test_read_nortek_echo_records_take_the_full_cell_count(tmp_path: pathlib.Path):
    data = _bytes()
    for i in _starts(data):
        data[i + ADCPRaw.HEADER_SIZE + 3] |= 1 << 3  # the Echo sounder flag
    (avg,) = ADCPRaw.read_nortek(_write(tmp_path, data))
    assert avg.NCells == int(data[_starts(data)[0] + 40]) + 256 * int(data[_starts(data)[0] + 41])
    assert avg.NBeams == 0
    assert avg.CY.size == 0


def test_read_nortek_alternate_plan_is_returned_separately(tmp_path: pathlib.Path):
    data = _bytes()
    for i in _starts(data)[6:]:
        data[i + ADCPRaw.HEADER_SIZE + 70] |= 1
    first, second = ADCPRaw.read_nortek(_write(tmp_path, data))
    assert (first.time.size, second.time.size) == (6, 4)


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


def test_read_nortek_a_configuration_record_starts_a_new_chunk(tmp_path: pathlib.Path):
    data = _bytes()
    cut = int(_starts(data)[4])
    # Two configurations in a row make one break, not two
    split = bytes(data[:cut]) + _config_record() + _config_record() + bytes(data[cut:])
    first, second = ADCPRaw.read_nortek(_write(tmp_path, split))
    assert (first.time.size, second.time.size) == (4, 6)


def test_chunks_merges_configurations_without_data_between():
    ids = np.array([0xFF, 0xFF, 0x16, 0x16, 0xFF, 0x16], dtype=np.uint8)
    assert ADCPRaw._chunks(ids) == [(0, 4), (4, 6)]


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


def test_read_nortek_chunk_without_average_records_is_skipped(tmp_path: pathlib.Path):
    data = _bytes()
    end = int(_starts(data)[-1]) + 266
    (avg,) = ADCPRaw.read_nortek(_write(tmp_path, bytes(data[:end]) + _config_record()))
    assert avg.time.size == 10
