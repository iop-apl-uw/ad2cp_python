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
import scipy as sp

import ADCP
import ADCPConfig
import ADCPFiles
import ADCPRealtime
import ADCPUtils

DIVE_NCF = pathlib.Path("testdata/downward/p2650001.nc")


def _load_raw() -> tuple[ADCPFiles.ADCPRealtimeData, ADCPFiles.SGData, ADCPFiles.GPSData, ADCPConfig.Params]:
    """Loads one real dive's data through the same pipeline SGADCP.main() uses.

    Real (not synthetic) fixture data, per this repo's existing test convention -
    hand-building minimal-but-valid synthetic arrays satisfying every shape/
    finiteness assumption in Inverse() would be far more fragile than reusing
    a real, already-processed dive.
    """
    param = ADCPConfig.Params()
    ds = ADCPUtils.open_netcdf_file(DIVE_NCF, mode="r")
    assert ds is not None
    glider, gps, adcp_realtime = ADCPFiles.ADCPReadSGNCF(ds, DIVE_NCF, param)
    param.time_limits = np.array((np.min(gps.log_gps_time), np.max(gps.log_gps_time)))
    ADCPRealtime.TransformToInstrument(adcp_realtime, glider, param)
    ds.close()
    return adcp_realtime, glider, gps, param


def _load_cleaned() -> tuple[ADCPFiles.ADCPRealtimeData, ADCPFiles.GPSData, ADCPFiles.SGData, ADCPConfig.Params]:
    adcp_realtime, glider, gps, param = _load_raw()
    cleaned = ADCP.CleanADCP(adcp_realtime, glider, param)
    assert cleaned is not None
    return cleaned, gps, glider, param


def test_clean_adcp_glider_pressure_branch():
    adcp_realtime, glider, gps, param = _load_raw()
    result = ADCP.CleanADCP(adcp_realtime, glider, param)
    assert result is not None
    assert "Z" in result


def test_clean_adcp_adcp_pressure_branch():
    adcp_realtime, glider, gps, param = _load_raw()
    param.use_glider_pressure = False
    result = ADCP.CleanADCP(adcp_realtime, glider, param)
    assert result is not None
    assert "Z" in result


def test_clean_adcp_scales_velocities_by_sound_speed_ratio():
    # Regression: adcp.Svel was overwritten with the glider's sound speed before the ratio, so the
    # correction was always 1. A glider sound speed 1% above the ADCP's must scale every velocity by 1.01.
    adcp_realtime, glider, gps, param = _load_raw()
    adcp_svel = float(adcp_realtime.Svel)
    glider.sound_velocity = np.full_like(glider.sound_velocity, adcp_svel * 1.01)
    param.MAX_TILT = 0.0  # keep every ensemble: only the scaling is under test
    param.WMAX_error = np.inf
    param.UMAX = np.inf
    param.sfc_blank = -np.inf
    U0 = np.copy(adcp_realtime.U)[np.asarray(param.index_bins), :]
    result = ADCP.CleanADCP(adcp_realtime, glider, param)
    assert result is not None
    np.testing.assert_allclose(result.U, U0 * 1.01)
    assert result.Svel == adcp_svel


def test_clean_adcp_sound_speed_gaps_filled_as_matlab():
    # As ad2cp_matlab: interpolate in time over the glider's finite values only; ensembles outside them
    # get the median of the rest (Python used to interpolate by ensemble index and copy the end values)
    adcp_realtime, glider, gps, param = _load_raw()
    adcp_svel = float(adcp_realtime.Svel)
    t0, t1 = adcp_realtime.time[0], adcp_realtime.time[-1]
    glider.sound_velocity = np.interp(glider.ctd_time, [t0, t1], [adcp_svel, adcp_svel * 1.02])
    # No glider sound speed for the first and last tenth of the ADCP's time: those ensembles take the median
    edge = (glider.ctd_time < t0 + 0.1 * (t1 - t0)) | (glider.ctd_time > t1 - 0.1 * (t1 - t0))
    glider.sound_velocity[edge] = np.nan
    glider.sound_velocity[len(glider.sound_velocity) // 2] = np.nan  # an interior gap: interpolated over in time
    param.MAX_TILT = 0.0
    param.WMAX_error = np.inf
    param.UMAX = np.inf
    param.sfc_blank = -np.inf
    U0 = np.copy(adcp_realtime.U)[np.asarray(param.index_bins), :]

    good = np.isfinite(glider.sound_velocity)
    expected = np.interp(
        adcp_realtime.time, glider.ctd_time[good], glider.sound_velocity[good], left=np.nan, right=np.nan
    )
    assert np.isnan(expected).any()
    expected[np.isnan(expected)] = np.nanmedian(expected)

    result = ADCP.CleanADCP(adcp_realtime, glider, param)
    assert result is not None
    np.testing.assert_allclose(result.U, U0 * expected / adcp_svel)


def test_clean_adcp_tilt_mask_tests_the_ad2cp_tilt_factor():
    # As ad2cp_matlab: the max-tilt mask tests TiltFactor_ad2cp (the AD2CP's beams are set for a 17.4 degree
    # pitch), not TiltFactor. Give two mid-dive ensembles opposite answers under the two tests.
    adcp_realtime, glider, gps, param = _load_raw()
    param.MAX_TILT = 0.8
    param.WMAX_error = np.inf
    param.UMAX = np.inf
    param.sfc_blank = -np.inf
    param.depth_max = np.inf
    mid = adcp_realtime.time.size // 2
    kept, masked = mid, mid + 1
    adcp_realtime.TiltFactor[kept], adcp_realtime.TiltFactor_ad2cp[kept] = -0.7, 0.95  # old test masked it
    adcp_realtime.TiltFactor[masked], adcp_realtime.TiltFactor_ad2cp[masked] = -0.95, 0.7  # old test kept it
    t_kept, t_masked = adcp_realtime.time[kept], adcp_realtime.time[masked]
    result = ADCP.CleanADCP(adcp_realtime, glider, param)
    assert result is not None
    (i_kept,) = np.nonzero(result.time == t_kept)[0]
    assert np.isfinite(result.U[:, i_kept]).any()
    assert t_masked not in result.time  # all-NaN ensembles are dropped


def test_clean_adcp_surface_blank_includes_its_depth():
    # As ad2cp_matlab: blank Z <= sfc_blank (Python had Z < sfc_blank). Set sfc_blank to a measured depth:
    # that bin is blanked, deeper ones aren't.
    def clean(sfc_blank: float) -> ADCPFiles.ADCPRealtimeData:
        adcp_realtime, glider, gps, param = _load_raw()
        param.MAX_TILT = 0.0
        param.WMAX_error = np.inf
        param.UMAX = np.inf
        param.depth_max = np.inf
        param.sfc_blank = sfc_blank
        result = ADCP.CleanADCP(adcp_realtime, glider, param)
        assert result is not None
        return result

    unblanked = clean(-np.inf)
    good = np.isfinite(unblanked.U) & np.isfinite(unblanked.Z)
    j = int(np.nanargmax(np.where(good, unblanked.Z, np.nan).max(axis=0)))  # the deepest-reaching ensemble
    i = int(np.nanargmin(np.where(good[:, j], unblanked.Z[:, j], np.nan)))  # its shallowest good bin
    depth = float(unblanked.Z[i, j])
    blanked = clean(depth)
    # Ensembles left with no good bins are dropped, so match by time
    (k,) = np.nonzero(blanked.time == unblanked.time[j])[0]
    assert np.isnan(blanked.U[i, k])
    deeper = good[:, j] & (unblanked.Z[:, j] > depth)
    assert deeper.any()
    np.testing.assert_array_equal(blanked.U[deeper, k], unblanked.U[deeper, j])


def test_clean_adcp_without_sound_velocity_skips_the_correction(monkeypatch: pytest.MonkeyPatch):
    # 2025b: a dive file without sound_velocity is processed, uncorrected
    logged: list[str] = []
    monkeypatch.setattr(ADCP, "log_info", lambda s, *_a, **_k: logged.append(str(s)))
    adcp_realtime, glider, gps, param = _load_raw()
    glider.sound_velocity = np.empty(0)
    param.MAX_TILT = 0.0  # keep every ensemble: only the scaling is under test
    param.WMAX_error = np.inf
    param.UMAX = np.inf
    param.sfc_blank = -np.inf
    U0 = np.copy(adcp_realtime.U)[np.asarray(param.index_bins), :]
    result = ADCP.CleanADCP(adcp_realtime, glider, param)
    assert result is not None
    np.testing.assert_array_equal(result.U, U0)
    assert any("no sound speed correction" in m for m in logged)


def test_clean_adcp_all_nan_sound_velocity_returns_none(capsys: pytest.CaptureFixture[str]):
    adcp_realtime, glider, gps, param = _load_raw()
    glider.sound_velocity = np.full_like(glider.sound_velocity, np.nan)
    result = ADCP.CleanADCP(adcp_realtime, glider, param)
    assert result is None
    assert "Failed interpolation of nans in sound velocity" in capsys.readouterr().err


def test_clean_adcp_warns_when_deeper_than_depth_max_but_keeps_the_data(capsys: pytest.CaptureFixture[str]):
    # As ad2cp_matlab (since 2024f): data deeper than depth_max is only warned about, not removed
    def clean(depth_max: float) -> ADCPFiles.ADCPRealtimeData:
        adcp_realtime, glider, gps, param = _load_raw()
        param.depth_max = depth_max
        result = ADCP.CleanADCP(adcp_realtime, glider, param)
        assert result is not None
        return result

    unlimited = clean(np.inf)
    assert "deeper than ocean grid" not in capsys.readouterr().err
    limited = clean(0.0)
    assert "deeper than ocean grid" in capsys.readouterr().err
    assert (unlimited.Z > 0.0)[np.isfinite(unlimited.U)].any()
    for var_n in ["U", "V", "W"]:
        np.testing.assert_array_equal(limited[var_n], unlimited[var_n])


@pytest.mark.parametrize("n_ens,enough", [(0, False), (2, False), (3, True)])
def test_enough_for_inverse_needs_three_ensembles(n_ens: int, enough: bool, capsys: pytest.CaptureFixture[str]):
    # As ad2cp_matlab_processing.m: the inverse runs only when cleaning left more than two ensembles
    cleaned, _gps, _glider, _param = _load_cleaned()
    cleaned.U = cleaned.U[:, :n_ens]
    assert ADCP.enough_for_inverse(cleaned) is enough
    assert ("no inverse for this dive" in capsys.readouterr().err) is not enough


def test_enough_for_inverse_corrupt_velocities_cleaned_away(capsys: pytest.CaptureFixture[str]):
    # sg180 SMODE2 from dive 162: realtime velocities of ~1e255 - UMAX removes every ensemble, so the dive is
    # skipped with a warning (the inverse used to fail on the empty data)
    adcp_realtime, glider, _gps, param = _load_raw()
    adcp_realtime.U[:] = 1e255
    cleaned = ADCP.CleanADCP(adcp_realtime, glider, param)
    assert cleaned is not None
    assert cleaned.U.shape[1] == 0
    assert not ADCP.enough_for_inverse(cleaned)
    assert "0 ADCP ensemble(s) left after cleaning" in capsys.readouterr().err


def test_inverse_populates_inverse_tmp_debug_dict():
    cleaned, gps, glider, param = _load_cleaned()
    weights = ADCPConfig.Weights()
    inverse_tmp: dict = {}
    D, profile, plot_vars, returned_tmp = ADCP.Inverse(cleaned, gps, glider, weights, param, inverse_tmp)
    # The GPS constraints (MATLAB's variables_for_plots.gps_constraints): each window's times and velocity
    assert set(plot_vars.TL) == set(plot_vars.UVbt) == set(plot_vars.dac) and plot_vars.TL
    assert 1 in plot_vars.dac.values()
    assert returned_tmp is inverse_tmp
    assert "d_adcp" in inverse_tmp
    assert "Av" in inverse_tmp
    assert D.UV.shape[0] == cleaned.U.shape[0]


@pytest.mark.parametrize(
    "overrides",
    [
        {"W_SURFACE": 0},
        {"W_OCN_DNUP": 0},
        {"W_MODEL_DAC": 1},
        {"W_MODEL": 1},
        {"W_deep": 1, "W_deep_z0": 10.0},
        {"W_MODEL_bottom": True},
        {"OCN_SMOOTH": 0},
    ],
    ids=[
        "w_surface_off",
        "w_ocn_dnup_off",
        "w_model_dac_on",
        "w_model_on",
        "w_deep_on",
        "w_model_bottom_on",
        "ocn_smooth_off",
    ],
)
def test_inverse_weight_toggle_branches(overrides: dict):
    cleaned, gps, glider, param = _load_cleaned()
    weights = ADCPConfig.Weights()
    for k, v in overrides.items():
        setattr(weights, k, v)
    D, profile, _plot_vars, _inverse_tmp = ADCP.Inverse(cleaned, gps, glider, weights, param, {})
    assert D.UVttw_solution.shape[0] > 0
    assert profile.z.shape[0] > 0


def test_inverse_w_ocn_dnup_nonconvergence_raises(monkeypatch: pytest.MonkeyPatch):
    cleaned, gps, glider, param = _load_cleaned()
    weights = ADCPConfig.Weights()
    monkeypatch.setattr(ADCPUtils, "interp_nm", lambda *_args, **_kwargs: None)
    with pytest.raises(ValueError, match="interp_nm failed to converge"):
        ADCP.Inverse(cleaned, gps, glider, weights, param, None)


def test_dense_b_list_drops_empty_and_densifies_sparse():
    dense = np.array([1.0, 2.0])
    sparse_col = sp.sparse.csr_array(np.array([[3.0], [4.0]]))
    result = ADCP._dense_b_list([dense, [], sparse_col])
    assert len(result) == 2
    np.testing.assert_array_equal(np.hstack(result), [1.0, 2.0, 3.0, 4.0])


def test_solve_matches_a_direct_least_squares_solve():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((40, 10))
    b = rng.standard_normal(40)
    m = ADCP._solve(sp.sparse.csr_array(a), b, "Test")
    np.testing.assert_allclose(m, np.linalg.lstsq(a, b, rcond=None)[0], rtol=1e-12, atol=1e-14)


def _conditioned(n: int, log_cond: float) -> tuple[np.ndarray, np.ndarray]:
    """A 2n x n matrix with condition number 10**log_cond, and a right-hand side."""
    rng = np.random.default_rng(0)
    u, _ = np.linalg.qr(rng.standard_normal((2 * n, n)))
    v, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return u @ np.diag(np.logspace(0, -log_cond, n)) @ v.T, rng.standard_normal(2 * n)


def test_solve_is_exact_where_lsqr_does_not_converge():
    # sg180 SMODE2 dives 66-81 (raw inverse, condition ~2e5): lsqr stopped at 20 x unknowns with the horizontal
    # solution off by up to 1.1 m/s; MATLAB's A\B and the direct solve agree. Here condition 1e5: lsqr misses by
    # hundreds, the direct solve matches lstsq.
    a, b = _conditioned(60, 5)
    expected = np.linalg.lstsq(a, b, rcond=None)[0]
    tol = {"atol": ADCP.LSQR_TOL, "btol": ADCP.LSQR_TOL, "conlim": ADCP.LSQR_CONLIM}
    x, istop = sp.sparse.linalg.lsqr(sp.sparse.csr_array(a), b, iter_lim=ADCP.LSQR_ITER_LIM_FACTOR * 60, **tol)[:2]
    assert istop == 7
    assert np.abs(x - expected).max() > 1.0
    m = ADCP._solve(sp.sparse.csr_array(a), b, "Test")
    np.testing.assert_allclose(m, expected, rtol=1e-9, atol=1e-9 * np.abs(expected).max())


def test_solve_handles_a_complex_right_hand_side():
    a, b = _conditioned(20, 3)
    bc = b + 1j * b[::-1]
    m = ADCP._solve(sp.sparse.csr_array(a), bc, "Test")
    np.testing.assert_allclose(m, np.linalg.lstsq(a.astype(complex), bc, rcond=None)[0], rtol=1e-10, atol=1e-12)


def test_solve_falls_back_to_lsqr_on_a_rank_deficient_matrix(monkeypatch: pytest.MonkeyPatch):
    warnings: list[str] = []
    monkeypatch.setattr(ADCP, "log_warning", lambda msg, *args, **kwargs: warnings.append(msg))
    a = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])  # rank 1: no unique solution
    b = np.array([1.0, 2.0, 3.0])
    m = ADCP._solve(sp.sparse.csr_array(a), b, "Test")
    np.testing.assert_allclose(m, np.linalg.lstsq(a, b, rcond=None)[0])  # lsqr's minimum-norm answer
    assert warnings == ["Test inverse: the constraint matrix is rank-deficient - solving with lsqr"]


def test_solve_uses_lsqr_when_there_are_fewer_rows_than_unknowns():
    a = np.array([[1.0, 2.0, 3.0]])
    m = ADCP._solve(sp.sparse.csr_array(a), np.array([6.0]), "Test")
    np.testing.assert_allclose(m, np.linalg.lstsq(a, [6.0], rcond=None)[0])


def test_solve_warns_when_lsqr_stops_early(monkeypatch: pytest.MonkeyPatch):
    warnings: list[str] = []
    monkeypatch.setattr(ADCP, "log_warning", lambda msg, *args, **kwargs: warnings.append(msg))
    monkeypatch.setattr(ADCP, "_solve_direct", lambda a, b: None)  # take the lsqr path
    monkeypatch.setattr(ADCP, "LSQR_CONLIM", 1.0)  # any real matrix exceeds it: istop 3
    ADCP._solve(sp.sparse.csr_array(np.diag([1.0, 1e-3])), np.array([1.0, 1.0]), "Test")
    assert len(warnings) == 2
    assert "Test inverse: lsqr stopped early (istop 3" in warnings[1]


def test_clean_adcp_masks_ux_uy_where_u_was_cleaned_out():
    # 2026b: Ux/Uy get the Earth-frame velocity's mask (Uz doesn't)
    adcp_realtime, glider, gps, param = _load_raw()
    result = ADCP.CleanADCP(adcp_realtime, glider, param)
    assert result is not None
    masked = np.isnan(result.U)
    assert masked.any() and not masked.all()
    assert np.isnan(result.Ux[masked]).all() and np.isnan(result.Uy[masked]).all()


def _shear_case(nz: int) -> ADCPFiles.ADCPInverseResults:
    """Two ensembles whose velocities change linearly with depth: u 0.01, v -0.02, w 0.005 per m."""
    z = 10.0 + np.arange(nz, dtype=float)[:, np.newaxis] * np.ones((1, 2))
    adcp = ADCPFiles.ADCPRealtimeData(
        Z=z,
        U=0.01 * z,
        V=-0.02 * z,
        W=0.005 * z,
        heading=np.array([90.0, 0.0]),  # east: x along U; north: x along V
        pitch=np.array([-20.0, 20.0]),
    )
    D = ADCPFiles.ADCPInverseResults(time=np.arange(4.0))
    ADCP._glider_frame_fields(D, adcp, np.array([0, 2]))
    return D


def test_glider_frame_fields_turn_velocity_and_fit_shear():
    D = _shear_case(10)
    np.testing.assert_array_equal(D.heading, [90.0, np.nan, 0.0, np.nan])
    np.testing.assert_array_equal(D.pitch, [-20.0, np.nan, 20.0, np.nan])
    assert np.isnan(D.A).all()  # no amplitude (realtime data)
    # Heading east: along-track is east, across (to port) north; heading north: along is north, across west
    np.testing.assert_allclose(D.SH_x[[0, 2]], [0.01, -0.02], atol=1e-12)
    np.testing.assert_allclose(D.SH_y[[0, 2]], [-0.02, -0.01], atol=1e-12)
    np.testing.assert_allclose(D.SH_z[[0, 2]], [0.005, 0.005], atol=1e-12)
    np.testing.assert_allclose(D.UH_x[:, 0], 0.01 * (10.0 + np.arange(10)), atol=1e-12)
    assert np.isnan(D.SH_x[[1, 3]]).all()


def test_glider_frame_fields_fit_the_bins_there_are():
    # MATLAB indexes bins 2-8 outright and fails with fewer; four usable bins (2-5) still fit, three don't
    np.testing.assert_allclose(_shear_case(5).SH_x[0], 0.01, atol=1e-12)
    assert np.isnan(_shear_case(4).SH_x).all()


def test_glider_frame_profiles_mean_heading_wraps_around_north():
    profile = ADCPFiles.ADCPProfile()
    for name in ("A", "SH_x", "SH_y", "SH_z", "UH_x", "UH_y", "W", "pitch"):
        profile[name] = np.full((4, 2), np.nan)
    profile.mean_heading = np.full(2, np.nan)
    ones = np.ones((3, 4))
    D = ADCPFiles.ADCPInverseResults(
        Z=ones, A=ones, UH_x=ones, UH_y=ones, W=ones,
        Z0=np.array([1.0, 2.0, 2.0, 1.0]), pitch=np.ones(4), SH_x=np.ones(4), SH_y=np.ones(4), SH_z=np.ones(4),
        heading=np.array([359.0, 1.0, 170.0, 190.0]),
    )  # fmt: skip
    ADCP._glider_frame_profiles(profile, D, np.array([0, 1]), np.array([2, 3]), np.arange(4.0), np.arange(4))
    assert abs((profile.mean_heading[0] + 180.0) % 360.0 - 180.0) < 1e-9
    np.testing.assert_allclose(profile.mean_heading[1], 180.0)
    np.testing.assert_array_equal(profile.A[:, 0], [np.nan, 1.0, np.nan, np.nan])


def _track_case(dac: float) -> tuple[ADCPFiles.TrackOverGround, np.ndarray]:
    """1 m/s east through the water, the current 0.5 m/s east; the dive starts (GPS) at t=100 at 45N 10E."""
    t = np.arange(0.0, 1001.0, 10.0)
    glider = ADCPFiles.SGData(
        ctd_time=t, UV1=np.ones(t.size, dtype=complex), depth_avg_curr_east=dac, depth_avg_curr_north=0.0,
        time0=np.float64(100.0),
    )  # fmt: skip
    gt = np.arange(0.0, 1001.0, 20.0)
    D = ADCPFiles.ADCPInverseResults(
        time=gt, UVttw_solution=np.ones(gt.size, dtype=complex), UVocn_solution=np.full(gt.size, 0.5 + 0j)
    )
    gps = ADCPFiles.GPSData(
        log_gps_time=np.array([100.0, 1000.0]), LL=np.array([0j, 0.01 + 0j]), LL0=np.complex128(10.0 + 45.0j)
    )
    return ADCP.track_over_ground(D, glider, gps), gt


def test_track_over_ground_sums_the_velocities_from_the_dive_start():
    track, gt = _track_case(0.5)
    np.testing.assert_allclose(track.x_ttw_solution, gt - 100.0)
    np.testing.assert_allclose(track.x_total_solution, 1.5 * (gt - 100.0))
    np.testing.assert_array_equal(track.y_total_solution, np.zeros(gt.size))
    np.testing.assert_allclose(track.latitude_solution, 45.0)
    np.testing.assert_allclose(
        track.longitude_solution, 10.0 + 1.5 * (gt - 100.0) / (ADCP.M_PER_DEG_LAT * np.cos(np.pi / 4))
    )
    # The flight model's, on the CTD times binned to the grid: near zero at the start, 1.5x the through-water one
    assert abs(track.x_ttw_model[5]) < 10.0
    np.testing.assert_allclose(track.x_total_model, 1.5 * track.x_ttw_model)


def test_track_over_ground_without_dac_has_a_zero_total_model_track():
    # gsm speeds: no depth-averaged current, so cumsum 'omitnan' drops every term - as MATLAB's
    track, _ = _track_case(np.nan)
    np.testing.assert_array_equal(track.x_total_model, 0.0)
    assert np.nanmax(track.x_ttw_model) > 0


def test_track_over_ground_needs_the_gps_origin():
    with pytest.raises(ValueError, match="gps.LL0 is not set"):
        ADCP.track_over_ground(ADCPFiles.ADCPInverseResults(), ADCPFiles.SGData(), ADCPFiles.GPSData())
