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

import ADCPConfig


def _write_yaml(tmp_path: pathlib.Path, name: str, text: str) -> pathlib.Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def test_process_config_file_no_file_returns_defaults():
    params, weights = ADCPConfig.ProcessConfigFile("")
    assert params is not None
    assert weights is not None
    assert params.dz == 5.0
    assert weights.W_MEAS == 1


def test_process_config_file_missing_file_logged_returns_defaults(tmp_path: pathlib.Path):
    missing = tmp_path / "does_not_exist.yml"
    params, weights = ADCPConfig.ProcessConfigFile(missing)
    # Failure to open/parse is logged and swallowed; cfg_dict falls back to {}
    # for both keys, so this still returns valid, all-default objects.
    assert params is not None
    assert weights is not None


def test_process_config_file_malformed_yaml_logged_returns_defaults(tmp_path: pathlib.Path):
    bad = _write_yaml(tmp_path, "bad.yml", "params: [1, 2\n")
    params, weights = ADCPConfig.ProcessConfigFile(bad)
    assert params is not None
    assert weights is not None


def test_process_config_file_unknown_param_key_raises_validation_error(tmp_path: pathlib.Path):
    cfg = _write_yaml(tmp_path, "cfg.yml", "params:\n  bogus_key: 1\n")
    params, weights = ADCPConfig.ProcessConfigFile(cfg)
    assert (params, weights) == (None, None)


def test_process_config_file_weights_null_returns_none_none(tmp_path: pathlib.Path):
    cfg = _write_yaml(tmp_path, "cfg.yml", "weights:\nparams:\n  dz: 10.0\n")
    params, weights = ADCPConfig.ProcessConfigFile(cfg)
    assert (params, weights) == (None, None)


def test_process_config_file_valid_overrides_applied(tmp_path: pathlib.Path):
    cfg = _write_yaml(
        tmp_path,
        "cfg.yml",
        "params:\n  dz: 10.0\n  sg_id: 686\nweights:\n  W_MEAS: 3\n",
    )
    params, weights = ADCPConfig.ProcessConfigFile(cfg)
    assert params is not None
    assert weights is not None
    assert params.dz == 10.0
    assert params.sg_id == 686
    assert weights.W_MEAS == 3


def test_params_rejects_non_ndarray_time_limits():
    # pydantic's arbitrary_types_allowed enforces isinstance(value, np.ndarray) before
    # __post_init__ runs, so a raw list is rejected here - which is why __post_init__
    # doesn't convert time_limits.
    with pytest.raises(Exception, match="instance of ndarray"):
        ADCPConfig.Params(time_limits=[[1, 2], [3]])  # ty: ignore[invalid-argument-type]


def test_params_post_init_leaves_valid_ndarray_time_limits_unchanged():
    arr = np.array([1, 2, 3], dtype=np.int32)
    params = ADCPConfig.Params(time_limits=arr)  # ty: ignore[invalid-argument-type] - an int array is the test
    assert params.time_limits is arr


def test_load_var_meta_missing_file_logged_returns_empty(tmp_path: pathlib.Path):
    missing = tmp_path / "does_not_exist.yml"
    assert ADCPConfig.LoadVarMeta(missing) == {}


def test_load_var_meta_non_dict_entry_skipped(tmp_path: pathlib.Path):
    vm = _write_yaml(tmp_path, "var_meta.yml", "some_var: not_a_dict\n")
    assert ADCPConfig.LoadVarMeta(vm) == {}


def test_load_var_meta_validation_error_entry_skipped(tmp_path: pathlib.Path):
    vm = _write_yaml(
        tmp_path,
        "var_meta.yml",
        "some_var:\n  nc_varname: foo\n  nc_dimensions: ['x']\n  nc_type: f\n  decimal_pts: 2\n",
    )
    # Missing required nc_attribs -> ValidationError, entry skipped.
    assert ADCPConfig.LoadVarMeta(vm) == {}


def test_load_var_meta_valid_entry_loaded(tmp_path: pathlib.Path):
    vm = _write_yaml(
        tmp_path,
        "var_meta.yml",
        (
            "some_var:\n"
            "  nc_varname: foo\n"
            "  nc_dimensions: ['x']\n"
            "  nc_attribs:\n"
            "    FillValue: -999\n"
            "    description: A var\n"
            "    units: m\n"
            "    coverage_content_type: physicalMeasurement\n"
            "  nc_type: f\n"
            "  decimal_pts: 2\n"
        ),
    )
    result = ADCPConfig.LoadVarMeta(vm)
    assert set(result) == {"some_var"}
    assert result["some_var"].nc_varname == "foo"


def test_load_global_meta_no_local_override_loads_package_default():
    global_meta = ADCPConfig.LoadGlobalMeta(None)
    assert "global_attributes" in global_meta


def test_load_global_meta_missing_local_override_logged(tmp_path: pathlib.Path):
    missing = tmp_path / "does_not_exist.yml"
    global_meta = ADCPConfig.LoadGlobalMeta(missing)
    # Package default still loaded; local override failure is logged and swallowed.
    assert "global_attributes" in global_meta


def test_load_global_meta_merges_local_override(tmp_path: pathlib.Path):
    local = _write_yaml(
        tmp_path,
        "global_meta_local.yml",
        'global_attributes:\n  institution: "Test Institution"\n',
    )
    global_meta = ADCPConfig.LoadGlobalMeta(local)
    assert global_meta["global_attributes"]["institution"] == "Test Institution"
    # Package default keys are still present (merged, not replaced).
    assert "platform" in global_meta["global_attributes"]


def test_merge_dict_recurses_nested_dicts():
    a = {"a": {"x": 1}}
    b = {"a": {"y": 2}}
    assert ADCPConfig.MergeDict(a, b) == {"a": {"x": 1, "y": 2}}


def test_merge_dict_same_leaf_value_is_noop():
    a = {"a": 1}
    b = {"a": 1}
    assert ADCPConfig.MergeDict(a, b) == {"a": 1}


def test_merge_dict_new_key_added():
    a = {"a": 1}
    b = {"b": 2}
    assert ADCPConfig.MergeDict(a, b) == {"a": 1, "b": 2}


def test_merge_dict_allow_override_replaces_conflicting_leaf():
    a = {"a": 1}
    b = {"a": 2}
    assert ADCPConfig.MergeDict(a, b, allow_override=True) == {"a": 2}


def test_merge_dict_nested_conflict_with_allow_override_replaces():
    # Regression: the recursion dropped allow_override, so a nested conflict raised even when it was True
    a = {"a": {"x": 1, "y": {"z": 1}}}
    b = {"a": {"x": 2, "y": {"z": 3}}}
    assert ADCPConfig.MergeDict(a, b, allow_override=True) == {"a": {"x": 2, "y": {"z": 3}}}


def test_merge_dict_nested_conflict_raises_with_its_path():
    with pytest.raises(Exception, match=r"Conflict at a\.y\.z"):
        ADCPConfig.MergeDict({"a": {"y": {"z": 1}}}, {"a": {"y": {"z": 3}}})


def test_merge_dict_conflict_raises_without_override():
    a = {"a": 1}
    b = {"a": 2}
    with pytest.raises(Exception, match="Conflict at a"):
        ADCPConfig.MergeDict(a, b)


def test_sample_config_is_the_defaults() -> None:
    """docs/sg000.yml documents every parameter "with their default values": it must load and match the code.

    Regression: it had ``sg:`` (the field is ``sg_id``), so it failed validation, and its weights
    predated 00f1f0f's update to the latest MATLAB values.
    """
    sample = pathlib.Path(__file__).resolve().parent.parent / "docs" / "sg000.yml"
    param, weights = ADCPConfig.ProcessConfigFile(sample)
    assert param is not None
    assert weights is not None
    defaults = ADCPConfig.Params()
    for name in defaults.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(param, name), getattr(defaults, name), err_msg=name)
    assert weights == ADCPConfig.Weights()


def test_params_index_bins_list_converted():
    params = ADCPConfig.Params(index_bins=[1, 2, 3])
    assert isinstance(params.index_bins, np.ndarray)
    assert params.index_bins.dtype == np.int32


def test_params_index_bins_bad_value_logged(capsys: pytest.CaptureFixture[str]):
    # Logged, not raised - and the value is left as given
    params = ADCPConfig.Params(index_bins=["first", "second"])
    assert 'Failed to convert "index_bins"' in capsys.readouterr().err
    assert params.index_bins == ["first", "second"]


def test_load_global_meta_unreadable_package_default_logged(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    def _raise(_stream: object) -> None:
        raise ValueError("bad yaml")

    monkeypatch.setattr(ADCPConfig.yaml, "safe_load", _raise)
    assert ADCPConfig.LoadGlobalMeta(None) == {}
    assert "Could not process" in capsys.readouterr().err


@pytest.mark.parametrize("value", [0, 1, 2])
def test_next_dive_gps_accepts_its_three_settings(tmp_path: pathlib.Path, value: int):
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"params:\n  next_dive_gps: {value}\n")
    params, _ = ADCPConfig.ProcessConfigFile(cfg)
    assert params is not None and params.next_dive_gps == value


def test_next_dive_gps_rejects_other_values(tmp_path: pathlib.Path):
    cfg = tmp_path / "cfg.yml"
    cfg.write_text("params:\n  next_dive_gps: 3\n")
    assert ADCPConfig.ProcessConfigFile(cfg) == (None, None)


def test_next_dive_gps_defaults_to_redoing_the_previous_dive():
    assert ADCPConfig.Params().next_dive_gps == 2
