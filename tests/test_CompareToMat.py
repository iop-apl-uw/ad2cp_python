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
import types

import h5py
import numpy as np
import pytest

import ADCPFiles
import ADCPRaw
import CompareToMat

_COMPLEX_FIELD_DTYPE = np.dtype([("real", "f8"), ("imag", "f8")])


def test_read_matlab_nested_group_and_2d_swapaxes(tmp_path: pathlib.Path):
    path = tmp_path / "test.mat"
    with h5py.File(path, "w") as f:
        grp = f.create_group("adcp")
        grp.create_dataset("Z", data=np.arange(12).reshape(3, 4).astype(np.float64))
        grp.create_dataset("Z0", data=np.array([1.0, 2.0, 3.0]))

    result = CompareToMat.read_matlab(path)
    assert set(result) == {"adcp"}
    # 2D arrays are swapaxes'd (FORTRAN -> C order).
    np.testing.assert_array_equal(result["adcp"]["Z"], np.arange(12).reshape(3, 4).T)
    # 1D arrays pass through unchanged.
    np.testing.assert_array_equal(result["adcp"]["Z0"], np.array([1.0, 2.0, 3.0]))


def test_read_matlab_object_reference_cell_resolves_to_path(tmp_path: pathlib.Path):
    path = tmp_path / "test.mat"
    with h5py.File(path, "w") as f:
        target = f.create_dataset("target_data", data=np.array([1.0, 2.0, 3.0]))
        ref_dtype = h5py.special_dtype(ref=h5py.Reference)
        refs = f.create_dataset("cell_refs", (2,), dtype=ref_dtype)
        refs[0] = target.ref
        refs[1] = target.ref

    result = CompareToMat.read_matlab(path)
    assert result["cell_refs"] == ["/target_data", "/target_data"]


def test_read_matlab_string_cell_excluded(tmp_path: pathlib.Path):
    path = tmp_path / "test.mat"
    with h5py.File(path, "w") as f:
        vlen_dtype = h5py.special_dtype(vlen=bytes)
        strs = f.create_dataset("str_cell", (2,), dtype=vlen_dtype)
        strs[0] = b"hello"
        strs[1] = b"world"

    result = CompareToMat.read_matlab(path)
    # String/bytes cell entries are excluded (False), not resolved as references.
    assert result["str_cell"] == [False, False]


def test_mat_value_converts_complex_strings_and_squeezes():
    cplx = np.zeros((1, 3), dtype=_COMPLEX_FIELD_DTYPE)
    cplx["real"] = [1, 2, 3]
    cplx["imag"] = [4, 5, 6]
    np.testing.assert_array_equal(CompareToMat.mat_value(cplx), np.array([1 + 4j, 2 + 5j, 3 + 6j]))
    assert CompareToMat.mat_value("abc") == "abc"
    assert CompareToMat.mat_value(np.array([[2.5]])).shape == ()
    # uint16 data stays numeric (read_matlab decodes the char arrays)
    np.testing.assert_array_equal(CompareToMat.mat_value(np.array([[1057, 1074]], dtype=np.uint16)), [1057, 1074])


def test_read_matlab_char_by_class_uint16_numeric_3d_in_matlab_order(tmp_path: pathlib.Path):
    path = tmp_path / "test.mat"
    with h5py.File(path, "w") as f:
        # MATLAB writes a 1x3 char as a 3x1 uint16 dataset marked char, and a uint16 array the same way unmarked
        f.create_dataset("name", data=np.array([[ord(c)] for c in "abc"], dtype=np.uint16))
        f["name"].attrs["MATLAB_class"] = np.bytes_("char")
        f.create_dataset("beam_map", data=np.array([[1057], [1074]], dtype=np.uint16))
        f["beam_map"].attrs["MATLAB_class"] = np.bytes_("uint16")
        # MATLAB's cells x ensembles x beams (2x3x4) arrives with its axes reversed
        f.create_dataset("vel", data=np.arange(24.0).reshape(2, 3, 4, order="F").T)

    result = CompareToMat.read_matlab(path)
    assert result["name"] == "abc"
    np.testing.assert_array_equal(np.squeeze(result["beam_map"]), [1057, 1074])
    np.testing.assert_array_equal(result["vel"], np.arange(24.0).reshape(2, 3, 4, order="F"))


def test_mat_lookup_follows_dotted_path():
    ref = {"glider": {"ctd_depth": np.array([[1.0], [2.0]])}}
    np.testing.assert_array_equal(CompareToMat.mat_lookup(ref, "glider.ctd_depth"), [1.0, 2.0])
    with pytest.raises(KeyError):
        CompareToMat.mat_lookup(ref, "glider.missing")


def test_compare_arrays_match_shape_values_and_nans():
    assert CompareToMat.compare_arrays("x", [1.0, np.nan], [[1.0], [np.nan]]) is None
    assert CompareToMat.compare_arrays("b", np.array([True, False]), np.array([1, 0], dtype=np.uint8)) is None

    shape = CompareToMat.compare_arrays("x", [1.0, 2.0], [1.0, 2.0, 3.0])
    assert shape is not None
    assert "shape differs" in str(shape)

    values = CompareToMat.compare_arrays("x", [1.0, 2.0, np.nan, 4.0], [1.0, 2.5, 3.0, np.nan])
    assert values is not None
    assert (values.count, values.total, values.nan_diffs) == (3, 4, 2)
    assert values.max_abs == pytest.approx(0.5)
    assert "3/4 values differ" in str(values)

    all_nan = CompareToMat.compare_arrays("x", [np.nan], [1.0])
    assert all_nan is not None
    assert all_nan.max_abs == 0.0


def test_inverse_stage_allows_solver_rounding_others_stay_strict():
    # lsqr vs MATLAB's direct solve agree to ~5e-11 m/s on near-zero values; load and clean match exactly
    for stage, stage_vars in CompareToMat.STAGE_VARS.items():
        for v in stage_vars:
            solved = stage.endswith("_inverse") and not v.mat_path.startswith("timeseries_adcp.")
            assert v.atol == (CompareToMat.INVERSE_ATOL if solved else CompareToMat.ATOL), v.mat_path
    assert CompareToMat.compare_arrays("x", [5e-11], [0.0], atol=CompareToMat.INVERSE_ATOL) is None
    assert CompareToMat.compare_arrays("x", [5e-11], [0.0]) is not None


def test_compare_stage_reports_variables_missing_from_the_reference():
    # A stage whose reference holds none of the variables: each is reported, nothing is run
    mismatches = CompareToMat.compare_stage({}, None, "realtime_clean")  # ty: ignore[invalid-argument-type]
    assert [m.reason for m in mismatches] == ["not in the reference"] * len(CompareToMat.STAGE_VARS["realtime_clean"])


def test_run_realtime_unreadable_netcdf_raises(tmp_path: pathlib.Path):
    bad = tmp_path / "p0010001.nc"
    bad.write_text("not netcdf")
    with pytest.raises(RuntimeError, match="Cannot open"):
        CompareToMat.run_realtime(bad, *CompareToMat.settings_from_reference(_reference_settings()))


def test_run_realtime_failed_clean_raises(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(CompareToMat.ADCP, "CleanADCP", lambda *args: None)
    fixture = CompareToMat.list_fixtures()[0]
    ref = CompareToMat.read_reference(fixture, "realtime_files")
    with pytest.raises(RuntimeError, match="Cleaning failed"):
        CompareToMat.run_realtime(CompareToMat.dive_netcdf(ref), *CompareToMat.settings_from_reference(ref))


def test_run_realtime_too_few_ensembles_skips_the_inverse(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(CompareToMat.ADCP, "enough_for_inverse", lambda *args: False)
    ref = _reference_settings()
    result = CompareToMat.run_realtime(CompareToMat.dive_netcdf(ref), *CompareToMat.settings_from_reference(ref))
    assert result.D is None
    assert result.profile is None
    # MATLAB ran the inverse, Python didn't: one mismatch for the stage, and the accessors refuse
    [mismatch] = CompareToMat.compare_stage({}, result, "realtime_inverse")
    assert mismatch.reason.startswith("MATLAB ran it; Python skipped it")
    with pytest.raises(ValueError, match="no Python inverse"):
        CompareToMat._inverse(result)


def _reference_settings() -> dict:
    return CompareToMat.read_reference(CompareToMat.list_fixtures()[0], "realtime_files")


def test_settings_from_reference_converts_index_bins_to_0_based():
    param, weights = CompareToMat.settings_from_reference(_reference_settings())
    np.testing.assert_array_equal(param.index_bins, np.arange(15))
    assert param.depth_max == 1000.0
    assert weights.W_OCN_DNUP == 10.0


def test_settings_from_reference_unknown_weight_raises():
    ref = _reference_settings()
    ref["weights_in"] = {**ref["weights_in"], "W_NOT_A_WEIGHT": np.array([[1.0]])}
    with pytest.raises(KeyError, match="W_NOT_A_WEIGHT"):
        CompareToMat.settings_from_reference(ref)


def test_main_reports_each_stage_and_fails_on_differences(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # lsqr (the fallback) at its default tolerance leaves the inverse ~1e-5 off MATLAB's direct solve - a real
    # difference to report
    monkeypatch.setattr(CompareToMat.ADCP, "_solve_direct", lambda a, b: None)
    monkeypatch.setattr(CompareToMat.ADCP, "LSQR_TOL", 1e-8)
    fixture = CompareToMat.list_fixtures()[0]
    assert CompareToMat.main([fixture]) == 1
    out = capsys.readouterr().out
    assert "realtime_files: matches" in out
    assert "realtime_clean: matches" in out
    assert "realtime_inverse: " in out
    assert "variables_for_plots.D.UVocn_solution" in out


def test_main_all_fixtures_match_returns_0(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(CompareToMat, "compare_fixture", lambda *args: {"realtime_files": []})
    monkeypatch.setattr(CompareToMat, "list_fixtures", lambda *args: ["a", "b"])
    assert CompareToMat.main([]) == 0
    assert capsys.readouterr().out.count("realtime_files: matches") == 2


def test_compare_nortek_reports_files_parts_and_fields():
    avg = ADCPRaw.read_nortek(CompareToMat.TESTDATA_DIR / "downward" / "sc0001b" / "ad2cp.dao")[0]
    result = types.SimpleNamespace(raw_files=["downward/sc0001b/ad2cp.dao"], nortek={"N_1_1": avg, "N_2_1": avg})
    ref = {
        "files": "downward/sc0001a/ad2cp.dao;downward/sc0001b/ad2cp.dao",
        "N_1_1": {"Average": {"Pitch": avg.Pitch + 1, "Roll": avg.Roll, "AHRSGyro": np.zeros(3)}},
        "N_3_1": {"Average": {"Pitch": avg.Pitch}},
    }
    mismatches = {m.name: m.reason for m in CompareToMat.compare_stage(ref, result, "raw_nortek")}  # ty: ignore[invalid-argument-type]
    assert mismatches.keys() == {"files", "N_2_1", "N_1_1.Average.Pitch", "N_1_1.Average.AHRSGyro", "N_3_1"}
    assert mismatches["N_2_1"] == "not in the reference"
    assert mismatches["N_3_1"] == "not read by Python"
    assert mismatches["N_1_1.Average.AHRSGyro"] == "no Python counterpart"
    assert mismatches["N_1_1.Average.Pitch"] == "values"


def test_raw_stage_without_python_data_is_reported_not_raised():
    empty = types.SimpleNamespace(raw_load=None, raw_clean=None)
    for stage in ("raw_load", "raw_clean"):
        (mismatch,) = CompareToMat.compare_stage({}, empty, stage)  # ty: ignore[invalid-argument-type]
        assert mismatch.reason == "MATLAB has raw data; Python found none"
        with pytest.raises(ValueError, match=f"no Python {stage}"):
            CompareToMat._raw(empty, stage)  # ty: ignore[invalid-argument-type]


def test_run_raw_failed_clean_raises(monkeypatch: pytest.MonkeyPatch):
    label = "sg265_Shilshole_Jul24_d0005"
    ref = CompareToMat.read_reference(label, "realtime_files")
    param, weights = CompareToMat.settings_from_reference(ref)
    result = CompareToMat.run_realtime(CompareToMat.dive_netcdf(ref), param, weights)
    monkeypatch.setattr(CompareToMat.ADCP, "CleanADCP", lambda *a: None)
    with pytest.raises(RuntimeError, match="Cleaning failed for the raw data"):
        CompareToMat.run_raw(
            result, CompareToMat.TESTDATA_DIR / "downward", 5, CompareToMat.TESTDATA_DIR, param, weights
        )
    assert result.raw_load is not None and result.raw_clean is None


def test_run_raw_too_few_ensembles_skips_the_inverse_and_reports_it(monkeypatch: pytest.MonkeyPatch):
    label = "sg265_Shilshole_Jul24_d0005"
    ref = CompareToMat.read_reference(label, "realtime_files")
    param, weights = CompareToMat.settings_from_reference(ref)
    result = CompareToMat.run_realtime(CompareToMat.dive_netcdf(ref), param, weights)
    monkeypatch.setattr(CompareToMat.ADCP, "enough_for_inverse", lambda adcp: False)
    CompareToMat.run_raw(result, CompareToMat.TESTDATA_DIR / "downward", 5, CompareToMat.TESTDATA_DIR, param, weights)
    assert result.raw_clean is not None and result.raw_D is None and result.timeseries is None
    (mismatch,) = CompareToMat.compare_stage({}, result, "raw_inverse")
    assert mismatch.name == "inverse"
    with pytest.raises(ValueError, match="no Python time series"):
        CompareToMat._timeseries(result, raw=True)


def _track_result(track: object = None, raw_track: object = None) -> types.SimpleNamespace:
    return types.SimpleNamespace(track=track, raw_track=raw_track)


def test_processing_reports_a_track_only_one_side_made():
    track = ADCPFiles.TrackOverGround(**{f: np.zeros(2) for f in CompareToMat.TRACK_FIELDS})
    (only_python,) = CompareToMat.compare_stage({"adcp_inv_realtime": np.empty(0)}, _track_result(track), "processing")  # ty: ignore[invalid-argument-type]
    assert only_python.name == "adcp_inv_realtime" and "only Python" in only_python.reason
    ref = {"adcp_inv_raw": {f: np.zeros(2) for f in CompareToMat.TRACK_FIELDS}}
    (only_matlab,) = CompareToMat.compare_stage(ref, _track_result(), "processing")  # ty: ignore[invalid-argument-type]
    assert only_matlab.name == "adcp_inv_raw" and "only MATLAB" in only_matlab.reason


def test_processing_reports_missing_and_differing_track_fields():
    track = ADCPFiles.TrackOverGround(**{f: np.zeros(2) for f in CompareToMat.TRACK_FIELDS})
    fields = {f: np.zeros(2) for f in CompareToMat.TRACK_FIELDS if f != "y_ttw_model"}
    fields["latitude_solution"] = np.array([0.0, 1e-6])  # 0.1 m: beyond the 1e-9 degree tolerance
    fields["x_ttw_solution"] = np.array([0.0, 5e-5])  # 0.05 mm: within the 0.1 mm one
    mismatches = CompareToMat.compare_stage({"adcp_inv_realtime": fields}, _track_result(track), "processing")  # ty: ignore[invalid-argument-type]
    assert [m.name for m in mismatches] == ["adcp_inv_realtime.y_ttw_model", "adcp_inv_realtime.latitude_solution"]


def test_realtime_time_series_missing_is_reported():
    with pytest.raises(ValueError, match="no Python time series"):
        CompareToMat._timeseries(types.SimpleNamespace(realtime_timeseries=None), raw=False)  # ty: ignore[invalid-argument-type]


def test_python_stages_realtime_only_and_full():
    label = "sg265_Shilshole_Jul24_d0005"
    ref = CompareToMat.read_reference(label, "realtime_files")
    param, weights = CompareToMat.settings_from_reference(ref)
    result = CompareToMat.run_realtime(CompareToMat.dive_netcdf(ref), param, weights)
    assert CompareToMat.python_stages(result) == set(CompareToMat.STAGES) - set(CompareToMat.RAW_STAGES)
    result.D = None
    assert "realtime_inverse" not in CompareToMat.python_stages(result)
    CompareToMat.run_raw(result, CompareToMat.TESTDATA_DIR / "downward", 5, CompareToMat.TESTDATA_DIR, param, weights)
    assert CompareToMat.python_stages(result) >= set(CompareToMat.RAW_STAGES)


def test_compare_fixture_flags_stages_only_python_produced(tmp_path: pathlib.Path):
    # Regression: MATLAB stopped at raw_nortek (e.g. it rejected the raw data) while the Python went on - the
    # stages without a reference file counted as matching
    label = "sg265_Shilshole_Jul24_d0005"
    python_only = ("raw_load", "raw_clean", "raw_inverse")
    for stage in CompareToMat.STAGES:
        if stage not in python_only:
            (tmp_path / f"{label}_{stage}.mat").symlink_to(CompareToMat.REF_DIR / f"{label}_{stage}.mat")
    report = CompareToMat.compare_fixture(label, tmp_path)
    for stage in python_only:
        assert [(m.name, m.reason) for m in report[stage]] == [(stage, "Python produced it; MATLAB didn't")]
    assert all(not report[stage] for stage in CompareToMat.STAGES if stage not in python_only)
