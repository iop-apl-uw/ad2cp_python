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

"""ADCP.py - Main caclulation functions."""

# TODO - review all code blocks and pull out the tight intermixed matlab

import sys
import warnings

import numpy as np
import scipy as sp

import ADCPConfig
import ADCPFiles
import ADCPUtils

if "BaseLog" in sys.modules:
    from BaseLog import log_error, log_info, log_warning  # ty: ignore[import-not-found]
else:
    from ADCPLog import log_error, log_info, log_warning


def CleanADCP(
    adcp: ADCPFiles.ADCPRealtimeData,
    glider: ADCPFiles.SGData,
    param: ADCPConfig.Params,
) -> ADCPFiles.ADCPRealtimeData | None:
    """Performs some housekeeping cleanup on the adcp data.

    Backs up the raw velocities, computes depth (``Z``/``Z0``) either from the glider's
    CTD pressure or the ADCP's own pressure, and rescales velocities for sound speed
    using the glider's sound velocity estimate.

    Args:
        adcp: Realtime ADCP data, updated in place.
        glider: Glider (CTD/flight) data for the dive.
        param: Inverse processing parameters.

    Returns:
        The same ``adcp`` object, updated in place, or None if sound-velocity
        interpolation failed (all-NaN result).
    """
    # ruff: noqa: SIM118

    # index_bins = param.index_bins;

    # adcp.U0 = adcp.U;
    # adcp.V0 = adcp.V;
    # adcp.W0 = adcp.W;
    # Back up originals
    for vv in ["U", "V", "W"]:
        adcp[f"{vv}0"] = np.copy(adcp[vv])

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # % I'm not sure I trust the pressure on the ADCP. Use the glider one instead
    # adcp.Z0 = interp1(glider.Mtime, glider.ctd_depth, adcp.Mtime);
    # adcp.Z0(isnan(adcp.Z0))=0;
    # adcp.Z = adcp.Z0 - adcp.Range.*adcp.TiltFactor;
    if param.use_glider_pressure:
        f = sp.interpolate.interp1d(
            glider.ctd_time,
            glider.ctd_depth,
            bounds_error=False,
            # fill_value="extrapolate",
        )
        adcp.Z0 = f(adcp.time)
        adcp.Z0[np.isnan(adcp.Z0)] = 0.0
        # If the ADCP is downlooking, TiltFactor should be negative.
        adcp.Z = adcp.Z0 - np.atleast_2d(adcp.Range).T * adcp.TiltFactor
    else:
        adcp.Z0 = adcp.pressure * 1e4 / 1030 / 9.8  # quick way to calculate depth from pressure
        adcp.Z = adcp.Z0 - np.atleast_2d(adcp.Range).T * adcp.TiltFactor

    # % fix soundspeed
    # if isfield(adcp,'Svel')
    #   ii = find(isfinite(glider.sound_velocity));
    #   Svel = interp1(glider.time(ii),glider.sound_velocity(ii),adcp.time); Svel(isnan(Svel))=median(Svel,'omitnan');
    #   adcp.U = adcp.U.*(Svel./adcp.Svel);
    #   adcp.V = adcp.V.*(Svel./adcp.Svel);
    #   adcp.W = adcp.W.*(Svel./adcp.Svel);
    # end

    # Fix sound speed - using the glider's estimate, interpolated in time over its finite values. Ensembles
    # outside the glider's data get the median of the rest. A dive file without sound_velocity skips it
    # (ad2cp_matlab 2025b: isfield(glider,'sound_velocity')).
    if glider.sound_velocity.size == 0:
        log_info("No sound_velocity in the dive file - no sound speed correction")
    else:
        good = np.isfinite(glider.sound_velocity)
        if not good.any():
            log_error("Failed interpolation of nans in sound velocity - the glider has no sound velocity")
            return None
        Svel = np.interp(adcp.time, glider.ctd_time[good], glider.sound_velocity[good], left=np.nan, right=np.nan)
        Svel[np.isnan(Svel)] = np.nanmedian(Svel)

        # Scale by the glider's sound speed over the ADCP's own (adcp.Svel, left as the instrument reported it)
        scale_v = Svel / adcp.Svel
        for var_n in ["U", "V", "W"]:
            adcp[var_n] *= scale_v

    # % trim range bins
    # names = fieldnames(adcp);
    # NB = size(adcp.U,1);
    # for nv = 1:length(names)
    #   if size(adcp.(names{nv}),1)==NB
    #     adcp.(names{nv})=adcp.(names{nv})(index_bins,:);
    #   end
    # end

    # Trim range bins as specified
    NB = np.shape(adcp.U)[0]
    for var_n in adcp.keys():
        var_s = np.shape(adcp[var_n])
        if len(var_s) > 1 and var_s[0] == NB:
            adcp[var_n] = adcp[var_n][param.index_bins, :]

    # % Correlation mask
    # if isfield(adcp,'C')
    #   if size(adcp.C,2)==size(adcp.U,2)
    #   mask = adcp.C<param.Cmin;
    #   adcp.U(mask) = NaN;
    #   adcp.V(mask) = NaN;
    #   end
    # end
    # Raw data only (the realtime files carry no correlation). MATLAB's load_raw averages C over every ensemble,
    # not just those within the time limits; when some fall outside, the sizes differ and the mask is skipped.
    if adcp.C.ndim == 2 and adcp.C.shape[1] == np.shape(adcp.U)[1] and adcp.C.size:
        corr_mask = adcp.C < param.Cmin  # noqa: SIM300 - ruff takes adcp.C for a constant
        for var_n in ["U", "V"]:
            adcp[var_n][corr_mask] = np.nan

    # % surface mask
    # % mask = adcp.Z<(adcp.Z0*0.1+adcp.CellSize) | adcp.Z<sfc_blank;
    # mask = (adcp.Z<=param.sfc_blank);
    # adcp.U(mask) = NaN;
    # adcp.V(mask) = NaN;
    # adcp.W(mask) = NaN;
    surf_mask = adcp.Z <= param.sfc_blank  # noqa: SIM300 - ruff takes adcp.Z for a constant
    for var_n in ["U", "V", "W"]:
        adcp[var_n][surf_mask] = np.nan

    # % DO NOT remove the bins deeper than the ADCP grid, but post a warning.
    # mask = (adcp.Z>param.max_z);
    # if sum(mask(:))>0
    #   fprintf(' ** ADCP data deeper than ocean grid: adjust param.max_z ** \r')
    #   fprintf(['   dive ',num2str(glider.dive,'%0.4i')])
    # end
    # % adcp.U(mask) = NaN;
    # % adcp.V(mask) = NaN;
    # % adcp.W(mask) = NaN;
    # % adcp.Z(mask) = NaN;
    # The inverse's grid reaches the deepest measurement, so the deep bins still go into the solution; only the
    # output profile stops at depth_max.
    if np.any(adcp.Z > param.depth_max):  # noqa: SIM300 - ruff takes adcp.Z for a constant
        log_warning(
            f"ADCP data (max:{np.nanmax(adcp.Z):.2f}) deeper than ocean grid "
            + f"(max: {param.depth_max:.2f}) -  adjust param.depth_max"
        )

    # % Note the absolute value for tilt factor (for down-looking case).
    # if ~isfield(adcp,'TiltFactor_ad2cp')
    #   adcp.TiltFactor_ad2cp=adcp.TiltFactor; % ad2cp is optimized for pitch of 17.4, but assuming that all beams
    #                                           % are oriented the same way is okay (0.95 TiltFactor)
    # end
    # mask = abs(adcp.TiltFactor_ad2cp)<param.MAX_TILT;
    # adcp.U(:,mask) = NaN;
    # adcp.V(:,mask) = NaN;
    # adcp.W(:,mask) = NaN;

    # Maximum tilt, against the AD2CP's own (17.4 degree) beam geometry. The loaders always set TiltFactor_ad2cp,
    # so MATLAB's fallback to TiltFactor isn't needed.
    tilt_mask = np.abs(adcp.TiltFactor_ad2cp) < param.MAX_TILT
    for var_n in ["U", "V", "W"]:
        adcp[var_n][:, tilt_mask] = np.nan

    # % W error?
    # WMAX_error = 0.05; % difference between vertical velocity measured by ADCP and vertical motion of the glider.
    # % aW0 = interp1(mpoint(glider.Mtime),W0,aMtime);
    # % compare the vertcal velocity to what is expected from the model...
    # aW0 = interp1(glider.Mtime,glider.Wmod,adcp.Mtime);
    # mask = abs(adcp.W + aW0)>WMAX_error;
    # adcp.U(mask) = NaN;
    # adcp.V(mask) = NaN;
    # adcp.W(mask) = NaN;

    # W error?
    # difference between vertical velocity measured by ADCP and vertical motion of the glider.
    f = sp.interpolate.interp1d(
        glider.ctd_time,
        glider.Wmod,
        bounds_error=False,
        # fill_value="extrapolate",
    )
    aW0 = f(adcp.time)
    w_mask = np.abs(adcp.W + aW0) > param.WMAX_error
    for var_n in ["U", "V", "W"]:
        adcp[var_n][w_mask] = np.nan

    # % maximum relative velocity?
    # UMAX = 0.5;
    # mask = sqrt(adcp.U.^2+adcp.V.^2)>UMAX;
    # adcp.U(mask) = NaN;
    # adcp.V(mask) = NaN;
    # adcp.W(mask) = NaN;

    # maximum relative velocity?
    rel_vel_mask = np.sqrt(adcp.U**2 + adcp.V**2) > param.UMAX
    for var_n in ["U", "V", "W"]:
        adcp[var_n][rel_vel_mask] = np.nan

    # % delete empty profiles
    # ie = all(isnan(adcp.U));
    # names = fieldnames(adcp);
    # nens = size(adcp.U,2);
    # for nv = 1:length(names)
    #   tmp = adcp.(names{nv});
    #   if size(tmp,2)==nens
    #     adcp.(names{nv})(:,ie)=[];
    #   end
    # end

    # delete empty profiles
    ine = np.logical_not(np.all(np.isnan(adcp.U), axis=0))
    nens = np.shape(adcp.U)[1]
    for var_n in adcp.keys():
        var_s = np.shape(adcp[var_n])
        if len(var_s) == 1 and var_s[0] == nens:
            adcp[var_n] = adcp[var_n][ine]
        elif len(var_s) > 1 and var_s[1] == nens:
            adcp[var_n] = adcp[var_n][:, ine]

    # % Apply the same filters to Ux and Uy (glider coordinate)
    # adcp.Ux( isnan(adcp.U)) = NaN;
    # adcp.Uy( isnan(adcp.U)) = NaN;
    # (ad2cp_matlab 2026b - Uz is left as it is)
    for var_n in ["Ux", "Uy"]:
        if np.shape(adcp[var_n]) == np.shape(adcp.U):
            adcp[var_n][np.isnan(adcp.U)] = np.nan

    return adcp


# ad2cp_matlab_processing.m runs the inverse only when the cleaned data has more than two ensembles
MIN_ENSEMBLES = 3


def enough_for_inverse(adcp: ADCPFiles.ADCPRealtimeData) -> bool:
    """Checks that cleaning left enough ADCP ensembles for the inverse, as ad2cp_matlab does.

    A dive can lose every ensemble to cleaning (e.g. corrupt realtime velocities, all over UMAX); MATLAB then
    skips the inverse, and so does Python, with a warning rather than an error.

    Args:
        adcp: The cleaned realtime ADCP data.

    Returns:
        True when there are at least MIN_ENSEMBLES ensembles.
    """
    n_ens = adcp.U.shape[1] if adcp.U.ndim == 2 else 0
    if n_ens < MIN_ENSEMBLES:
        log_warning(
            f"{n_ens} ADCP ensemble(s) left after cleaning (the inverse needs {MIN_ENSEMBLES}) - "
            "no inverse for this dive"
        )
        return False
    return True


def _dense_b_list(b_vars: list) -> list[np.ndarray]:
    """Builds the right-hand side pieces for lsqr from an inverse's constraint vectors.

    Empty constraints (the empty list a weight of 0 leaves) are dropped and sparse ones made dense.

    Args:
        b_vars: The constraint vectors, in the order their rows appear in the A matrix.

    Returns:
        The vectors as ndarrays, ready for np.hstack.
    """
    b_list = []
    for b_var in b_vars:
        if isinstance(b_var, list):
            continue
        if isinstance(b_var, (sp.sparse.sparray, sp.sparse.spmatrix)):  # sp.sparse.issparse, but narrows
            b_list.append(np.squeeze(np.asarray(b_var.todense())))
        else:
            b_list.append(b_var)
    return b_list


# MATLAB solves the inverse directly (A\B). _solve does too, through the augmented system (below); lsqr is the
# fallback for a matrix the direct solve can't factor (rank-deficient, on degenerate dives). lsqr's stopping
# tolerances: its defaults (1e-8) stop with errors up to ~1e-4 m/s, while 1e-15 brings it to the direct answer.
LSQR_TOL = 1e-15
LSQR_CONLIM = 1e12
# lsqr's iteration limit, as a multiple of the unknowns. Its default (2x) stops short on some dives (sg135 NORSE_Sep21
# dive 25: ~5x needed, the horizontal solution off by up to 10 m/s at 2x).
LSQR_ITER_LIM_FACTOR = 20


def _solve_direct(A: sp.sparse.csr_array, B: np.ndarray) -> np.ndarray | None:
    """Solves the least-squares problem ``A @ M = B`` exactly, by a sparse LU of the augmented system.

    ``[[I, A], [A.T, 0]] @ [r; M] = [B; 0]`` holds exactly when ``r = B - A @ M`` and ``A.T @ r = 0`` - the
    least-squares conditions. Its conditioning is A's, not A's squared as with the normal equations, and it stays
    sparse.

    Args:
        A: The weighted constraint matrix (more rows than columns).
        B: The weighted right-hand side.

    Returns:
        The solution ``M``, or None when the system is singular (A rank-deficient).
    """
    m, n = A.shape
    K = sp.sparse.block_array([[sp.sparse.eye_array(m), A], [A.T, None]], format="csc")
    rhs = np.concatenate([B, np.zeros(n, dtype=B.dtype)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sp.sparse.linalg.MatrixRankWarning)  # singular: all NaN, checked below
        x = sp.sparse.linalg.spsolve(K, rhs)
    if not np.all(np.isfinite(x)):
        return None
    return x[m:]


def _solve(A: sp.sparse.csr_array, B: np.ndarray, which: str) -> np.ndarray:
    """Solves the least-squares problem ``A @ M = B`` to MATLAB's direct answer.

    The direct solve gives the answer exactly; on a rank-deficient A it can't, and lsqr (run to convergence) gives
    the minimum-norm one instead.

    Args:
        A: The weighted constraint matrix.
        B: The weighted right-hand side.
        which: Which inverse this is (for the log).

    Returns:
        The solution ``M``.
    """
    if A.shape[0] >= A.shape[1]:
        M = _solve_direct(A, B)
        if M is not None:
            return M
        log_warning(f"{which} inverse: the constraint matrix is rank-deficient - solving with lsqr")
    M, istop, itn = sp.sparse.linalg.lsqr(
        A, B, atol=LSQR_TOL, btol=LSQR_TOL, conlim=LSQR_CONLIM, iter_lim=LSQR_ITER_LIM_FACTOR * A.shape[1]
    )[:3]
    # istop 1/2: solved to the tolerances; 4/5: solved to machine precision. 3/6: condition limit; 7: iteration limit
    if istop in (3, 6, 7):
        log_warning(f"{which} inverse: lsqr stopped early (istop {istop}, {itn} iterations) - results less certain")
    return M


# Matches ad2cp_inverse6 from matlab code
# ad2cp_matlab 2026b: bins for the shear fit (MATLAB's index = 2:8) and the near-glider means (bins_to_average = 2:3)
SHEAR_FIT_BINS = slice(1, 8)
NEAR_GLIDER_PROFILE_BINS = slice(1, 3)
# A shear fit needs more than this many finite bins
SHEAR_FIT_MIN_BINS = 3


def _shear_slope(z: np.ndarray, v: np.ndarray) -> float:
    """The slope of a straight-line fit of v against z (MATLAB's polyfit(z, v, 1)'s first term).

    Args:
        z: Depths.
        v: Values at those depths, all finite.

    Returns:
        dv/dz.
    """
    return float(np.polyfit(z, v, 1)[0])


def _glider_frame_fields(D: ADCPFiles.ADCPInverseResults, adcp: ADCPFiles.ADCPRealtimeData, idx: np.ndarray) -> None:
    """Fills the inverse's per-ensemble heading, pitch, amplitude, glider-direction velocity and shear (2026b).

    As ``ad2cp_matlab_inverse.m``: the measured horizontal velocity is turned into the glider's direction
    (``(U+iV)*exp(-i*theta)``, theta = 90 - heading), and each ensemble's shear is the slope of a straight line
    fitted against depth over bins 2-8 when more than three are finite. MATLAB indexes bins 2-8 outright, so it
    fails on data with fewer than 8 bins; this fits the bins there are.

    Args:
        D: The inverse's results, updated in place (time grid already set).
        adcp: The cleaned ADCP data.
        idx: Each ensemble's index on the time grid.
    """
    # D.heading = nan(1,length(D.time)); D.heading(:,in) =  adcp.heading;
    # D.pitch = nan(1,length(D.time)); D.pitch(:,in) =  adcp.pitch;
    nt = np.shape(D.time)[0]
    nz = np.shape(adcp.Z)[0]
    D.heading = np.full(nt, np.nan)
    D.heading[idx] = adcp.heading
    D.pitch = np.full(nt, np.nan)
    D.pitch[idx] = adcp.pitch

    # D.A = nan(size(adcp.Z,1),length(D.time));
    # if isfield(adcp,'A')
    #   D.A(:,in) = adcp.A;    % acoustic intensity
    # end
    D.A = np.full((nz, nt), np.nan)
    if np.shape(adcp.A) == np.shape(adcp.Z):
        D.A[:, idx] = adcp.A

    # theta = (90 - adcp.heading)*pi/180;
    # UU = (adcp.U + 1i*adcp.V).*(ones(size(adcp.U,1),1)*exp(-1i*theta));
    theta = (90.0 - adcp.heading) * np.pi / 180.0
    UU = (adcp.U + 1j * adcp.V) * np.exp(-1j * theta)[np.newaxis, :]
    D.UH_x = np.full((nz, nt), np.nan)
    D.UH_y = np.full((nz, nt), np.nan)
    D.UH_x[:, idx] = UU.real
    D.UH_y[:, idx] = UU.imag

    # for k=1:size(UU,2)
    #   index = 2:8;
    #   ii = find(isfinite(real(UU(index,k))));
    #   if length(ii)>3
    #     P=polyfit(adcp.Z(index(ii),k), real(UU(index(ii),k)),1); D.SH_x(1,in(k))=P(1);
    #     ... imag(UU) -> SH_y, adcp.W -> SH_z
    D.SH_x = np.full(nt, np.nan)
    D.SH_y = np.full(nt, np.nan)
    D.SH_z = np.full(nt, np.nan)
    rows = np.arange(nz)[SHEAR_FIT_BINS]
    for k in range(np.shape(UU)[1]):
        good = rows[np.isfinite(UU[rows, k].real)]
        if good.size > SHEAR_FIT_MIN_BINS:
            z = adcp.Z[good, k]
            D.SH_x[idx[k]] = _shear_slope(z, UU[good, k].real)
            D.SH_y[idx[k]] = _shear_slope(z, UU[good, k].imag)
            D.SH_z[idx[k]] = _shear_slope(z, adcp.W[good, k])


def _glider_frame_profiles(
    profile: ADCPFiles.ADCPProfile,
    D: ADCPFiles.ADCPInverseResults,
    idn: np.ndarray,
    iup: np.ndarray,
    gz: np.ndarray,
    itmp: np.ndarray,
) -> None:
    """Bins 2026b's per-ensemble fields into the down and up profiles, as ``ad2cp_matlab_inverse.m``.

    Amplitude on every measurement's depth; the near-glider velocities and W from the mean of bins 2-3 on their
    mean depth; pitch and shear on the glider's depth; and the mean heading of each cast, averaged as unit vectors.

    Args:
        profile: The profiles, updated in place.
        D: The inverse's results.
        idn: Time-grid indices of the dive.
        iup: Time-grid indices of the climb.
        gz: The profile depths being filled (the ocean grid within the profile's).
        itmp: Their rows in the profile.
    """
    with warnings.catch_warnings():
        # MATLAB's mean(..., 'omitnan') of nothing is NaN, quietly
        warnings.simplefilter("ignore", category=RuntimeWarning)
        # tmp_x = cos((90-D.heading)*pi/180); tmp_y = sin((90-D.heading)*pi/180);
        # profile.mean_heading(1,1)=90-atan2(mean(tmp_y(idn),'omitnan'),mean(tmp_x(idn),'omitnan'))*180/pi;
        tmp_x = np.cos((90.0 - D.heading) * np.pi / 180.0)
        tmp_y = np.sin((90.0 - D.heading) * np.pi / 180.0)
        for c, ii in enumerate((idn, iup)):
            profile.mean_heading[c] = 90.0 - np.arctan2(np.nanmean(tmp_y[ii]), np.nanmean(tmp_x[ii])) * 180.0 / np.pi

            # tmp_z = D.Z(:,idn); tmp_A = D.A(:,idn);
            # profile.A(itmp,1)=bindata(tmp_z(:), tmp_A(:), gz(iiz));
            profile.A[itmp, c] = ADCPUtils.bindata(D.Z[:, ii].flatten(order="F"), D.A[:, ii].flatten(order="F"), gz)[0]

            # bins_to_average = 2:3;
            # tmp_z = mean(D.Z(bins_to_average,idn),1,'omitnan');
            # tmp_Ux = mean(D.UH_x(bins_to_average,idn),1,'omitnan'); ... UH_y, W
            tmp_z = np.nanmean(D.Z[NEAR_GLIDER_PROFILE_BINS, ii], axis=0)
            for var_n in ("UH_x", "UH_y", "W"):
                profile[var_n][itmp, c] = ADCPUtils.bindata(
                    tmp_z, np.nanmean(D[var_n][NEAR_GLIDER_PROFILE_BINS, ii], axis=0), gz
                )[0]

            # profile.pitch(itmp,1)=bindata(D.Z0(idn), D.pitch(idn), gz(iiz)); ... SH_x, SH_y, SH_z
            for var_n in ("pitch", "SH_x", "SH_y", "SH_z"):
                profile[var_n][itmp, c] = ADCPUtils.bindata(D.Z0[ii], D[var_n][ii], gz)[0]


def Inverse(
    adcp: ADCPFiles.ADCPRealtimeData,
    gps: ADCPFiles.GPSData,
    glider: ADCPFiles.SGData,
    weights: ADCPConfig.Weights,
    param: ADCPConfig.Params,
    inverse_tmp: dict | None = None,
) -> tuple[ADCPFiles.ADCPInverseResults, ADCPFiles.ADCPProfile, ADCPFiles.GPSConstraints, dict | None]:
    """Performs the ADCP shear-based inverse calculation for a single dive.

    Matches ``ad2cp_inverse6`` from the original matlab code.

    Args:
        adcp: Realtime ADCP data for the dive.
        gps: GPS fix data for the dive.
        glider: Glider (CTD/flight) data for the dive.
        weights: Inverse weighting configuration.
        param: Inverse processing parameters.
        inverse_tmp: If not None, populated with intermediate matrices/vectors for debugging.

    Returns:
        A tuple ``(D, profile, gps_constraints, inverse_tmp)``:
            D: Inverse results on the ADCP ensemble time grid.
            profile: Inverse results on the glider profile depth grid.
            gps_constraints: The GPS constraints - each window between two fixes and the velocity over ground the
                fixes give (MATLAB's ``variables_for_plots.gps_constraints``).
            inverse_tmp: The same dict passed in, if any, now populated.

    Raises:
        ValueError: If the ``W_OCN_DNUP`` weighting's CTD-time interpolation fails to converge.
    """
    # gz = param.gz
    # dz = param.dz

    # DEBUG np.set_printoptions(precision=4, linewidth=200)

    profile = ADCPFiles.ADCPProfile()

    profile.z = np.arange(0, param.depth_max + param.dz, param.dz)
    profile.UVocn = np.zeros((len(profile.z), 2), dtype=np.complex128) * np.nan
    profile.UVttw_solution = np.zeros((len(profile.z), 2), dtype=np.complex128) * np.nan
    profile.UVttw_model = np.zeros((len(profile.z), 2), dtype=np.complex128) * np.nan
    profile.time = np.zeros((len(profile.z), 2)) * np.nan
    profile.UVerr = np.zeros((len(profile.z), 2)) * np.nan
    profile.Wocn = np.zeros((len(profile.z), 2)) * np.nan
    profile.Wttw_solution = np.zeros((len(profile.z), 2)) * np.nan
    profile.Wttw_model = np.zeros((len(profile.z), 2)) * np.nan
    # ad2cp_matlab 2026b
    for var_n in ("A", "SH_x", "SH_y", "SH_z", "UH_x", "UH_y", "W", "pitch"):
        profile[var_n] = np.zeros((len(profile.z), 2)) * np.nan
    profile.mean_heading = np.zeros(2) * np.nan

    # Make a new regular time grid, from the first to the last gps fixes, which
    # has the same time interval as most ADCP emsembles.

    # typical ADCP interval
    tmp = np.diff(adcp.time)
    #  largest of 15 seconds or ADCP intervals
    dt = max(15, np.median(tmp[tmp > 2]))

    D = ADCPFiles.ADCPInverseResults()

    # D.time = param.time_limits(1):dt:param.time_limits(end);
    # D.Z0 = interp1(glider.time, glider.ctd_depth, D.time);
    D.time = ADCPUtils.colon(param.time_limits[0], dt, param.time_limits[-1])

    # Note - this is the first place we get differences in code - it comes down to the matlab handling
    # of interp1d for out-of-bounds values (tails of D.time are outside glider.ctd_time).  Pushing ahead
    # to see of its an issue.
    D.Z0 = sp.interpolate.interp1d(
        glider.ctd_time,
        glider.ctd_depth,
        bounds_error=False,
        # fill_value="extrapolate",
        fill_value=np.nan,
    )(D.time)

    # % align (assign each ADCP ensemble to the nearest regular time grid).
    # in = find_nearest(D.Mtime,adcp.Mtime);
    # toff = adcp.Mtime-D.Mtime(in);

    # align (assign each ADCP ensemble to the nearest regular time grid).
    idx = np.zeros(adcp.time.shape[0], np.int32)
    for ii in range(idx.shape[0]):
        idx[ii] = np.argmin(np.abs(D.time - adcp.time[ii]))
    toff = adcp.time - D.time[idx]
    # D.time = D.time+median(toff); % if the regular time is constantly off by a few seconds, shift the regular time.

    # if the regular time is constantly off by a few seconds, shift the regular time.
    D.time = D.time + np.median(toff)

    # D.Mtime(in) = adcp.Mtime; % now some of the times match, and others are close
    # % observed horizontal velocity (relative)
    # D.UV = nan(size(adcp.Z,1),length(D.Mtime)); D.UV(:,in) = (adcp.U+1i*adcp.V);
    # % observed vertical velocity (relative)
    # D.W = nan(size(adcp.Z,1),length(D.Mtime)); D.W(:,in) =  adcp.W;
    # D.Z = nan(size(adcp.Z,1),length(D.Mtime));D.Z(:,in) = adcp.Z;

    # now some of the times match, and others are close
    D.time[idx] = adcp.time
    # observed horizontal velocity (relative)
    D.UV = np.full((np.shape(adcp.Z)[0], np.shape(D.time)[0]), np.nan * 1j * np.nan)
    D.UV[:, idx] = adcp.U + 1j * adcp.V
    # observed vertical velocity (relative)
    D.W = np.full((np.shape(adcp.Z)[0], np.shape(D.time)[0]), np.nan)
    D.W[:, idx] = adcp.W
    D.Z = np.full((np.shape(adcp.Z)[0], np.shape(D.time)[0]), np.nan)
    D.Z[:, idx] = adcp.Z
    _glider_frame_fields(D, adcp, idx)

    # D.Z0(in) = adcp.Z0;
    # ii = find(isfinite(D.Z0));
    # D.Z0 = interp1(D.Mtime(ii),D.Z0(ii),D.Mtime);    % depth of the ADCP (glider).
    # % peg the surface intervals
    # D.Z0(D.Z0<1 | isnan(D.Z0)) = 0;
    # % separate down/up casts
    # [~,ibot] = max(D.Z0);
    # D.upcast = (1:length(D.Mtime))>ibot;

    # Earlier differences in D.Z0 interp  are eliminated by this overwriting of problem locations
    D.Z0[idx] = adcp.Z0
    ii = np.nonzero(np.isfinite(D.Z0))[0]
    D.Z0 = sp.interpolate.interp1d(
        D.time[ii],
        D.Z0[ii],
        bounds_error=False,
        # fill_value="extrapolate",
        fill_value=np.nan,
    )(D.time)

    # peg the surface intervals
    D.Z0[np.logical_or(D.Z0 < 1, np.isnan(D.Z0))] = 0
    # separate down/up casts
    ibot = np.argmax(D.Z0)
    D.upcast = np.arange(D.time.shape[0]) > ibot

    # % model velocity
    # % UV1 does not include DAC
    # D.UVttw_model = interp1(glider.Mtime, glider.UV1, D.Mtime); % make sure the model is available at all times
    # D.UVttw_model(isnan(D.UVttw_model)) = 0;

    # D.Wttw_model = interp1(glider.Mtime, glider.Wmod, D.Mtime); % make sure the model is available at all times

    # model velocity
    # UV1 does not include DAC
    # make sure the model is available at all times
    D.UVttw_model = sp.interpolate.interp1d(
        glider.ctd_time,
        glider.UV1,
        bounds_error=False,
        # fill_value="extrapolate",
        fill_value=np.nan,
    )(D.time)
    D.UVttw_model[np.isnan(D.UVttw_model)] = 0

    # make sure the model is available at all times
    D.Wttw_model = sp.interpolate.interp1d(
        glider.ctd_time,
        glider.Wmod,
        bounds_error=False,
        # fill_value="extrapolate",
        fill_value=np.nan,
    )(D.time)

    ## prepare the inverse
    # the unknown state vector consists of U_ttw (one for each ping) and
    # U_ocean (on a regular vertical grid gz), down- and up-casts back-to-front
    # Vehicle velocity is TTW, Ocean velocity is Earth-referenced,
    # So,
    # ADCP measurement = U_ocean - (U_ttw+U_drift);
    # Total vehicle motion = (U_ttw+U_drift)
    # through-the-water motion =  U_ttw;
    # where U_drift is U_ocean interpolated onto the vehicle location

    # gz = transpose(0:dz:max([max(glider.ctd_depth) max(adcp.Z(:))]));
    # Nz = numel(gz);

    # ocean vertical grid (gz) reaches the maximum measured depth (not just the maximum glider depth)
    # Adding param.dz to end of range to ensure the largest value in gz exceeds maximum observed depth
    gz = np.arange(0, max(np.max(glider.ctd_depth), np.nanmax(adcp.Z)) + param.dz, param.dz)
    # Note: gz might be smaller, or larger, than profile.z because it is
    #  optimized for this dive only, while profile.z is the same for the whole mission.

    Nz = gz.size
    (Nbin, Nt) = np.shape(D.UV)

    # dc = D.UV;

    # measured speed relative to the glider.
    dc = D.UV

    # ia = ~isnan(dc);
    # d_adcp = W_MEAS*dc(ia);

    # select valid data
    ia = np.logical_not(np.isnan(dc))
    # RHS, long vector of weighted measured velocities
    # *matlab* - transpose to preserve matlab order
    # FORTRAN order of unrolling
    d_adcp = weights.W_MEAS * dc.T[ia.T]
    Na = d_adcp.size
    if inverse_tmp is not None:
        inverse_tmp["d_adcp"] = d_adcp

    # dw_adcp = W_MEAS*D.W(ia);

    # RHS, long vector of weighted measured vertical velocities
    # *matlab* - transpose to preserve matlab order
    dw_adcp = weights.W_MEAS * D.W.T[ia.T]

    if inverse_tmp is not None:
        inverse_tmp["dw_adcp"] = dw_adcp
    # z = D.Z(ia); % ...and depth
    # D.T=ones(size(dc,1),1)*D.Mtime; % Time of each observations
    # TT=D.T(ia);
    # Z0 = ones(size(D.Z,1),1)*D.Z0; % depth of the glider at each observation
    # Z0 = Z0(ia);

    # *matlab* - transpose to preserve matlab order
    z = D.Z.T[ia.T]  # ...and depth
    # Time of each observations
    # *matlab* - transpose to preserve matlab order
    TT = (np.atleast_2d(np.ones(np.shape(dc)[0])).T * D.time).T[ia.T]
    # depth of the glider at each observation
    # *matlab* - transpose to preserve matlab order
    Z0 = (np.atleast_2d(np.ones(np.shape(D.Z)[0])).T * D.Z0).T[ia.T]

    if inverse_tmp is not None:
        inverse_tmp["z"] = z
        inverse_tmp["TT"] = TT
        inverse_tmp["Z0"] = Z0

    # upcast = repmat(D.upcast,size(D.Z,1),1);
    # upcast = upcast(ia);
    # Na = numel(d_adcp);

    upcast = np.tile(D.upcast, (np.shape(D.Z)[0], 1)).T[ia.T]
    if inverse_tmp is not None:
        inverse_tmp["upcast"] = upcast

    # %%%%%%%%%%
    # % Av is matrix selecting the vehicle ttw velocity at the time of each ADCP measurement
    # jprof = cumsum(ones(Nbin,Nt),2);  %corresponding profile number (i.e. U_ttw index)
    # jprof = jprof (ia);
    # Av = sparse(1:Na, jprof, ones(1,Na),Na,Nt);

    # corresponding profile number (i.e. U_ttw index)
    jprof = np.cumsum(np.ones((Nbin, Nt)), 1)
    jprof = jprof.T[ia.T]

    # *matlab* - jprof - 1 to convert from matlab to python indexing
    Av = ADCPUtils.sparse(np.arange(Na), jprof - 1, np.ones(Na), Na, Nt)
    if inverse_tmp is not None:
        inverse_tmp["jprof"] = jprof
        inverse_tmp["Av"] = Av.todense()

    # %%%%%%%%%%
    # % AiM is a matrix assigning the vertical (ocean profile) grid to the measurement position

    # % Since the bins don't exactly match the ocean grid, we use 'fractional'
    # % indices to indicate how much each ocean bin contributes to the
    # % measurements. In the end, sum(AiM,2)==1 everywhere.

    # % % interpolation from the vertical grid to the measurement positions
    # rz = (z(:)-gz(1))/param.dz; % fractional z-index
    # iz = [floor(rz)+1,floor(rz)+2]; % interpolant indices
    # wz = [1-(rz-floor(rz)), rz-floor(rz)]; % interpolant weights
    # % to allow for down-/up-cast...
    # iz(upcast,:) = iz(upcast,:)+Nz;
    # % Two ocean profiles
    # AiM = sparse(repmat( (1:Na)',1,2 ), iz, wz,Na,2*Nz);

    # interpolation from the vertical grid to the measurement positions
    rz = (z - gz[0]) / param.dz  # fractional z-index
    iz = np.array((np.floor(rz) + 1, np.floor(rz) + 2)).T  # interpolant indices - one (matlab) based
    # to allow for down-/up-cast...
    iz[upcast, :] = iz[upcast, :] + Nz
    wz = np.array((1 - (rz - np.floor(rz)), rz - np.floor(rz))).T  # interpolant weights

    if inverse_tmp is not None:
        inverse_tmp["rz"] = rz
        inverse_tmp["iz"] = iz
        inverse_tmp["wz"] = wz

    # Two ocean profiles
    # *matlab* - reshape needed because python sparse only allows 1d for initialization
    # *matlab* - iz is indexes that are one based
    # pdb.set_trace()
    AiM = ADCPUtils.sparse(
        np.tile(np.atleast_2d(np.arange(Na)).T, 2).reshape(2 * Na),
        iz.reshape(2 * Na) - 1,
        wz.reshape(2 * Na),
        Na,
        2 * Nz,
    )
    if inverse_tmp is not None:
        inverse_tmp["AiM"] = AiM.todense()

    # AiO is a matrix assigning the vertical (ocean profile) grid at the vehicle position
    # AiG is a matrix assigning the vertical (ocean profile) grid at the vehicle position,
    #     expressed at every measurement position

    # interpolation from the vertical grid to the vehicle position
    # rz = (D.Z0(:)-gz(1))/param.dz; % fractional z-index
    # iz = [floor(rz)+1,floor(rz)+2]; % interpolant indices ** this shouldn't be larger than Nz,
    # but technically can!?!
    # iz(D.upcast,:) = iz(D.upcast,:)+Nz;
    # wz = [1-(rz-floor(rz)), rz-floor(rz)]; % interpolant weights

    # interpolation from the vertical grid to the vehicle position
    rrz = (D.Z0 - gz[0]) / param.dz  # fractional z-index
    # interpolant indices ** this shouldn't be larger than Nz,
    # but technically can!?!
    iiz = np.array((np.floor(rrz) + 1, np.floor(rrz) + 2)).T
    # to allow for down-/up-cast...
    iiz[D.upcast, :] = iiz[D.upcast, :] + Nz
    wwz = np.array((1 - (rrz - np.floor(rrz)), rrz - np.floor(rrz))).T  # interpolant weights

    if inverse_tmp is not None:
        inverse_tmp["rrz"] = rrz
        inverse_tmp["iiz"] = iiz
        inverse_tmp["wwz"] = wwz

    # Two ocean profiles, each with Nz depths
    # Ai0 = sparse(repmat( (1:Nt)',1,2 ), iz, wz,Nt, 2*Nz);
    # AiG = Av * Ai0
    Ai0 = ADCPUtils.sparse(
        np.tile(np.atleast_2d(np.arange(Nt)).T, 2).reshape(2 * Nt),
        iiz.reshape(2 * Nt) - 1,
        wwz.reshape(2 * Nt),
        Nt,
        2 * Nz,
    )
    AiG = Av @ Ai0
    if inverse_tmp is not None:
        inverse_tmp["Ai0"] = Ai0.todense()
        inverse_tmp["AiG"] = AiG.todense()

    # %%%%%%%%%%

    # % G_adcp = W_MEAS*[-Av, AiM];  % "G" matrix (Eq. B4; in Todd et al. 2011)
    # G_adcp = W_MEAS*[-Av, AiM-Av*Ai0];  %
    G_adcp = weights.W_MEAS * sp.sparse.hstack([-Av, AiM - Av @ Ai0])
    if inverse_tmp is not None:
        inverse_tmp["G_adcp"] = G_adcp.todense()

    # %% CONSTRAINTS

    # SURFACE and GPS
    # Note that we may have multiple GPS fixes - add a constraint per each
    # pair. This may automatically constrain the surface velocity!

    # Constrain the glider speed to be zero before and after the dive.

    # if W_SURFACE~=0
    #   ii_surface = find(D.Z0<=param.sfc_blank);
    #   G_sfc = sparse(length(ii_surface),Nt+2*Nz);
    #   for kk=1:length(ii_surface)
    #     G_sfc(kk,ii_surface(kk))=1;
    #   end
    #   d_sfc = zeros(length(ii_surface),1);
    # else
    #   G_sfc =[];
    #   d_sfc =[];
    # end

    if weights.W_SURFACE:
        ii_surface = np.nonzero(param.sfc_blank >= D.Z0)[0]  # ty: ignore[no-matching-overload]
        G_sfc = sp.sparse.lil_array((ii_surface.shape[0], Nt + 2 * Nz))
        for kk in range(ii_surface.shape[0]):
            G_sfc[kk, ii_surface[kk]] = 1
        G_sfc.tocsr()
        d_sfc = np.zeros(ii_surface.shape[0])
    else:
        G_sfc = []
        d_sfc = []
    if inverse_tmp is not None:
        inverse_tmp["G_sfc"] = G_sfc.todense() if sp.sparse.issparse(G_sfc) else G_sfc  # ty: ignore[unresolved-attribute]

    # clear gps_constraints
    # for k=1:length(gps.Mtime)-1 % all GPS
    #     %  for k=length(gps.Mtime)-1% just two last GPS
    #     Dt = diff(gps.Mtime([k k+1]))*86400; % sec, dive time
    #     UVbt = diff(gps.XY([k k+1]))./Dt; % mean velocity during this segment (vehicle + ocean)
    #     ii = find(within(D.Mtime,gps.Mtime([k k+1])));
    #     if length(ii)<5
    #       continue
    #     end
    #     if Dt>3600 || max(D.Z0(ii))==max(D.Z0)
    #       % dive DAC

    #       gps_constraints.dac(k) = 1;
    #       gps_constraints.TL(k,1:2) = D.Mtime(ii([1 end]));
    #       gps_constraints.UVbt(k) = UVbt;

    #       dti = diff(D.Mtime(ii))*86400;
    #       % make it so that the individual weights *average* (or sum?) to 1
    #       % (needs to be consistent below!)
    #       %     dt = dt/mean(dt)*WBT ; %AVG! This is a stronger constatint (I think...)
    #       dti = dti/sum(dti) ; %SUM!

    #       % time-average using trapezoid rule
    #       w = D.Mtime*0;
    #       w(ii(1:end-1)) = 0.5*dti;
    #       w(ii(2:end)) = w(ii(2:end)) + 0.5*dti; % "w" is non zero only during the time of these measurements...

    #       G_dac = [+w w*Ai0]*W_DAC;
    #       d_dac = UVbt*W_DAC;

    #     elseif Dt<3600 && W_SURFACE~=0
    #       % Surface drift (-> Constrain OCEAN VELOCITY to be like drift, glider speed to be zero)

    #       gps_constraints.dac(k) = 0;
    #       gps_constraints.UVbt(k) = UVbt;
    #       gps_constraints.TL(k,1:2) = D.Mtime(ii([1 end]));

    #       dti = diff(D.Mtime(ii))*86400;
    #       dti = dti/sum(dti) ; %SUM!
    #       % time-average using trapezoid rule
    #       w = D.Mtime*0;
    #       w(ii(1:end-1)) = 0.5*dti;
    #       w(ii(2:end)) = w(ii(2:end)) + 0.5*dti; % "w" is non zero only during the time of these measurements...

    #       G_sfc = [G_sfc ; [zeros(size(w)) w*Ai0]*W_SURFACE];
    #       d_sfc = [d_sfc ; UVbt*W_SURFACE ];
    #     end
    # end

    # TODO - change so this is array, not dictionary based,  so comparisions work
    gps_constraints = ADCPFiles.GPSConstraints()

    for k in range(gps.log_gps_time.shape[0] - 1):
        Dt = np.diff(gps.log_gps_time[np.r_[k, k + 1]])
        UVbt = np.diff(gps.XY[np.r_[k, k + 1]]) / Dt  # mean velocity during this segment (vehicle + ocean)
        ii = np.nonzero(np.logical_and(D.time >= gps.log_gps_time[k], D.time <= gps.log_gps_time[k + 1]))[0]
        if ii.shape[0] < 5:
            continue

        if Dt > 3600 or max(D.Z0[ii]) == max(D.Z0):
            # dive DAC

            gps_constraints.dac[k] = 1
            gps_constraints.TL[k] = D.time[ii[[np.r_[0, -1]]]]
            gps_constraints.UVbt[k] = UVbt

            dti = np.diff(D.time[ii])
            # make it so that the individual weights *average* (or sum?) to 1
            # (needs to be consistent below!)
            #     dt = dt/mean(dt)*WBT ; %AVG! This is a stronger constatint (I think...)
            dti = dti / np.sum(dti)  # SUM!

            # time-average using trapezoid rule
            w = D.time * 0
            w[ii[:-1]] = 0.5 * dti
            w[ii[1:]] = w[ii[1:]] + 0.5 * dti  # "w" is non zero only during the time of these measurements...

            # G_dac = [+w w*Ai0]*W_DAC;
            # d_dac = UVbt*W_DAC;
            G_dac = sp.sparse.csr_array(np.atleast_2d(np.hstack([+w, w @ Ai0]) * weights.W_DAC))
            d_dac = sp.sparse.csr_array(np.atleast_2d(UVbt * weights.W_DAC))
            if inverse_tmp is not None:
                inverse_tmp["G_dac"] = G_dac.todense()
                inverse_tmp["d_dac"] = d_dac.todense()

        elif Dt < 3600 and weights.W_SURFACE:
            # Surface drift (-> Constrain OCEAN VELOCITY to be like drift, glider speed to be zero)

            gps_constraints.dac[k] = 0
            gps_constraints.TL[k] = D.time[ii[[np.r_[0, -1]]]]
            gps_constraints.UVbt[k] = UVbt

            dti = np.diff(D.time[ii])
            dti = dti / np.sum(dti)  # SUM!
            # time-average using trapezoid rule
            w = D.time * 0
            w[ii[:-1]] = 0.5 * dti
            w[ii[1:]] = w[ii[1:]] + 0.5 * dti  # "w" is non zero only during the time of these measurements...

            # G_sfc = [G_sfc ; [zeros(size(w)) w*Ai0]*W_SURFACE];
            # d_sfc = [d_sfc ; UVbt*W_SURFACE ];
            G_sfc = sp.sparse.vstack(
                [
                    G_sfc,
                    sp.sparse.csr_array(np.atleast_2d(np.hstack((np.zeros(w.shape[0]), w @ Ai0)) * weights.W_SURFACE)),
                ]
            )
            d_sfc = np.hstack((d_sfc, UVbt * weights.W_SURFACE))
            if inverse_tmp is not None:
                inverse_tmp["G_sfc"] = G_sfc.todense()
                inverse_tmp["d_sfc"] = d_sfc

    # %% %%%%%%  % Flight model dac
    # if exist('W_MODEL_DAC','var')

    #   ii = find(D.Z0)>3;
    #   % time-average using trapezoid rule
    #   dti = diff(D.Mtime(ii))*86400;
    #   dti = dti/sum(dti) ; %SUM!
    #   w = D.Mtime*0;
    #   w(ii(1:end-1)) = 0.5*dti;
    #   w(ii(2:end)) = w(ii(2:end)) + 0.5*dti; % "w" is non zero only during the time of these measurements...

    #   MODEL_DAC = glider.depth_avg_curr_east+1i*glider.depth_avg_curr_north;

    #   G_dac = [G_dac ; [+w*0 w*Ai0]*W_MODEL_DAC]; % averaged ocean velocity is the flight model dac
    #   d_dac = [d_dac ; MODEL_DAC*W_MODEL_DAC];
    # end

    if weights.W_MODEL_DAC:
        ii = np.nonzero(D.Z0 > 3)[0]
        # time-average using trapezoid rule
        dti = np.diff(D.time[ii])
        dti = dti / np.sum(dti)  # SUM!
        w = D.time * 0
        w[ii[:-1]] = 0.5 * dti
        w[ii[1:]] = w[ii[1:]] + 0.5 * dti  # "w" is non zero only during the time of these mes...

        MODEL_DAC = glider.depth_avg_curr_east + 1j * glider.depth_avg_curr_north

        # G_dac = [G_dac ; [+w*0 w*Ai0]*W_MODEL_DAC];
        # d_dac = [d_dac ; MODEL_DAC*W_MODEL_DAC];

        # averaged ocean velocity is the flight model dac
        G_dac = sp.sparse.vstack(
            [G_dac, sp.sparse.csr_array(np.atleast_2d(np.hstack([+w * 0, w @ Ai0]) * weights.W_MODEL_DAC))]
        )
        d_dac = sp.sparse.vstack([d_dac, np.atleast_2d(MODEL_DAC * weights.W_MODEL_DAC)])
        if inverse_tmp is not None:
            inverse_tmp["G_dac"] = G_dac.todense()
            inverse_tmp["d_dac"] = d_dac.todense()

    # %% %% REGULARIZATION
    # % regularization of ocean velocity profile
    # % dd = spdiags(repmat([-1 1]/param.dz, 2*Nz-1,1),[0 1], 2*Nz-1,2*Nz); % d/param.dz
    # % % instead of Nz:Nz+1 continuity at the bottom of the profile (Nz+1 is surface!), enforce Nz,2*Nz continuity:
    # % dd(Nz,:) = 0;
    # % dd(Nz,Nz) = -0.5; dd(Nz,2*Nz) = +0.5;
    # % Do = [ sparse(2*Nz-1,Nt), dd ]*OCN_SMOOTH;
    # % clear dd

    # if OCN_SMOOTH~=0
    #   % Smoothness of ocean velocity
    #   dd = spdiags(repmat([-1 2 -1]/param.dz, 2*Nz-2,1),[0 1 2], 2*Nz-2,2*Nz);
    #   dd(Nz,:) = 0;
    #   dd(Nz,Nz-1) = -1/param.dz; dd(Nz,Nz) = 2/param.dz; dd(Nz,2*Nz) = -1/param.dz;
    #   Do = [ sparse(2*Nz-2,Nt), dd ]*OCN_SMOOTH;
    # else
    #   Do = [];
    # end

    if weights.OCN_SMOOTH:
        #   Smoothness of ocean velocity
        #   dd = spdiags(repmat([-1 2 -1]/param.dz, 2*Nz-2,1),[0 1 2], 2*Nz-2,2*Nz);
        #   dd(Nz,:) = 0;
        diags = np.tile(np.array([-1, 2, -1]) / param.dz, (2 * Nz - 2, 1))
        # Note - don't use this (the matrix format) - it doesn't handle the ends of the matrix correctly
        # dd = sp.sparse.spdiags(diags.T, [0, 1, 2], 2 * Nz - 2, 2 * Nz).tolil()
        dd = sp.sparse.diags_array(diags.T, offsets=[0, 1, 2], shape=(2 * Nz - 2, 2 * Nz)).tolil()
        dd[Nz - 1, :] = 0
        #   dd(Nz,Nz-1) = -1/param.dz;
        #   dd(Nz,Nz) = 2/param.dz;
        #   dd(Nz,2*Nz) = -1/param.dz;
        dd[Nz - 1, Nz - 2] = -1 / param.dz
        dd[Nz - 1, Nz - 1] = 2 / param.dz
        dd[Nz - 1, (2 * Nz) - 1] = -1 / param.dz
        #   Do = [ sparse(2*Nz-2,Nt), dd ]*OCN_SMOOTH;
        dd = dd.tocsr()
        Do = sp.sparse.hstack([sp.sparse.csr_array((2 * Nz - 2, Nt)), dd]) * weights.OCN_SMOOTH
        if inverse_tmp is not None:
            inverse_tmp["dd"] = dd.todense()
    else:
        Do = []
    if inverse_tmp is not None:
        inverse_tmp["Do"] = Do.todense() if sp.sparse.issparse(Do) else Do  # ty: ignore[unresolved-attribute]

    # % Up and down ocean profile should be similar... (weighted by time interval)
    # if exist('W_OCN_DNUP','var')
    #   dd = speye(Nz,Nz);
    #   [~,imax]=max(glider.ctd_depth);
    #   time1 = interp_nm(glider.ctd_depth(1:imax), glider.Mtime(1:imax), gz);
    #   time2 = interp_nm(glider.ctd_depth(imax:end), glider.Mtime(imax:end), gz);
    #   ss = 1-(time2-time1); % 1-diff in days
    #   ss(ss<0)=0; % limit to zero.
    #   for k=1:length(ss)
    #     dd(k,k)=ss(k);
    #   end
    #   ii = find(ss>0 & isfinite(ss));
    #   dd=dd(ii,:);
    #   % dd = diag(ss);
    #   % constrait (weight) is effectively less as time increases.
    #   Do2 = [sparse(length(ii),Nt) dd/param.dz -dd/param.dz]*W_OCN_DNUP;
    # else
    #   Do2 = [];
    # end

    # if exist('W_OCN_DNUP','var')
    if weights.W_OCN_DNUP:
        #   dd_dnup = speye(Nz,Nz);
        dd_dnup = sp.sparse.eye(Nz, Nz).tolil()
        #   [~,imax]=max(glider.ctd_depth);
        imax = np.argmax(glider.ctd_depth)
        #   time1 = interp_nm(glider.ctd_depth(1:imax), glider.Mtime(1:imax), gz);
        #   time2 = interp_nm(glider.ctd_depth(imax:end), glider.Mtime(imax:end), gz);
        time1 = ADCPUtils.interp_nm(glider.ctd_depth[: imax + 1], glider.ctd_time[: imax + 1], gz, fill_value=np.nan)
        time2 = ADCPUtils.interp_nm(glider.ctd_depth[imax:], glider.ctd_time[imax:], gz, fill_value=np.nan)
        if time1 is None or time2 is None:
            raise ValueError("interp_nm failed to converge for W_OCN_DNUP weighting")
        #   ss = 1-(time2-time1); % 1-diff in days
        #   ss(ss<0)=0; % limit to zero.
        #   for k=1:length(ss)
        #     dd_dnup(k,k)=ss(k);
        #   end
        ss = 1 - (time2 / 86400.0 - time1 / 86400.0)  # 1-diff in days
        ss[ss < 0] = 0  # limit to zero
        for k in range(len(ss)):
            dd_dnup[k, k] = ss[k]
        #   ii = find(ss>0 & isfinite(ss));
        #   dd_dnup=dd_dnup(ii,:);
        ii = np.nonzero(np.logical_and(ss > 0, np.isfinite(ss)))[0]
        # dd_dnup = dd_dnup[ii, :]
        # But we get "IndexError: index results in >2 dimensions" - which seems to be
        # an issue with fancy indexing in sparse along multiple dimensions.  Update scipy and see if things
        # are improved.  Meantime....
        dd_dnup = sp.sparse.csr_array(np.squeeze(dd_dnup.todense()[ii, :]))
        dd_dnup.eliminate_zeros()
        #   % dd_dnup = diag(ss);
        #   % constrait (weight) is effectively less as time increases.
        #   Do2 = [sparse(length(ii),Nt) dd_dnup/param.dz -dd_dnup/param.dz]*W_OCN_DNUP;
        Do2 = (
            sp.sparse.hstack([sp.sparse.csr_array((ii.shape[0], Nt)), dd_dnup / param.dz, -dd_dnup / param.dz])
            * weights.W_OCN_DNUP
        )
        if inverse_tmp is not None:
            inverse_tmp["time1"] = time1
            inverse_tmp["time2"] = time2
            inverse_tmp["dd_dnup"] = dd_dnup.todense()
    else:
        Do2 = []
    if inverse_tmp is not None:
        inverse_tmp["Do2"] = Do2.todense() if sp.sparse.issparse(Do2) else Do2  # ty: ignore[unresolved-attribute]

    # % Smoothness of vehicle velocity
    # Dv = [spdiags(repmat([-1 2 -1], Nt-2,1),[0 1 2], Nt-2,Nt), sparse(Nt-2,2*Nz) ]*VEH_SMOOTH  ; % d/dt

    diags = np.tile(np.array([-1, 2, -1]), (Nt - 2, 1))
    dd_dv = sp.sparse.diags_array(diags.T, offsets=[0, 1, 2], shape=(Nt - 2, Nt), dtype=np.float64)
    Dv = sp.sparse.hstack([dd_dv, sp.sparse.csr_array((Nt - 2, 2 * Nz))]) * weights.VEH_SMOOTH  # d/dt
    if inverse_tmp is not None:
        inverse_tmp["Dv"] = Dv.todense()

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # %% %%EXTRA CONSTRAINTS

    # % % Make the vehicle speed close to the model solution
    # %       THIS is pretty unstable, because there isn't much contraining the
    # %       low-frequency ocean velocity. The ADCP data is all about the
    # %       relative velocity...
    # %
    # % However, I use this to make the vehicle speed close to the fligth model
    # % solution if I don't have ADCP data there (one-way profile)

    # if exist('W_MODEL','var')

    #   ii_no_adcp = find(isnan(mean(real(D.UV),1,'omitnan')));
    #   G_model = sparse(length(ii_no_adcp),Nt+2*Nz);
    #   for kk=1:length(ii_no_adcp)
    #     G_model(kk,ii_no_adcp(kk))=1;
    #   end
    #   d_model = W_MODEL*transpose(D.UVttw_model(ii_no_adcp));
    # else
    #   G_model = [];
    #   d_model = [];
    # end

    if weights.W_MODEL:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ii_no_adcp = np.nonzero(np.isnan(np.nanmean(np.real(D.UV), axis=0)))[0]
        G_model = sp.sparse.lil_array((ii_no_adcp.shape[0], Nt + 2 * Nz))
        for kk in range(ii_no_adcp.shape[0]):
            G_model[kk, ii_no_adcp[kk]] = 1
        G_model = G_model.tocsr()
        d_model = D.UVttw_model[ii_no_adcp] * weights.W_MODEL
    else:
        G_model = []
        d_model = []

    if inverse_tmp is not None:
        inverse_tmp["G_model"] = G_model.todense() if sp.sparse.issparse(G_model) else G_model  # ty: ignore[unresolved-attribute]
        inverse_tmp["d_model"] = d_model

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # % Make deep ocean velocity small...
    # % That can be useful to make the velocity profiles look nice, to get rid of
    # % large mean shear bias.

    # if exist('W_deep','var')
    #   ii = find(gz>W_deep_z0); % depths above the place were we minimize deep velocities
    #   tmp = hanning(length(ii)*2);
    #   ww = [tmp(1:length(ii)) ; ones(Nz-length(ii),1)];
    #   dd = speye(Nz,Nz);
    #   for k=1:length(ww)
    #     dd(k,k)=ww(k);
    #   end
    #   dd=dd(ii,:);
    #   G_deep = [sparse(length(ii),Nt) dd dd]*W_deep;
    #   d_deep=zeros(size(G_deep,1),1);
    # else
    #   G_deep=[];
    #   d_deep=[];
    # end

    if weights.W_deep and weights.W_deep_z0:
        # TODO - untested
        ii = np.nonzero(gz > weights.W_deep_z0)[0]  # depths above the place were we minimize deep velocities
        tmp = np.hanning(ii.shape[0] * 2)
        ww = np.hstack([tmp[np.arange(ii.shape[0])], np.ones(Nz - ii.shape[0])])
        dd = sp.sparse.eye(Nz, Nz).tolil()
        for k in range(ww.shape[0]):
            dd[k, k] = ww[k]
        dd = dd[ii, :].tocsr()
        G_deep = sp.sparse.hstack([sp.sparse.csr_array((ii.shape[0], Nt)), dd, dd]) * weights.W_deep
        d_deep = np.zeros(G_deep.shape[0])
    else:
        G_deep = []
        d_deep = []

    if inverse_tmp is not None:
        inverse_tmp["G_deep"] = G_deep.todense() if sp.sparse.issparse(G_deep) else G_deep  # ty: ignore[unresolved-attribute]
        inverse_tmp["d_deep"] = d_deep
    # Good to here
    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    # % % Make the ttw speed zero at the bottom (when the flight model says it's zero)
    # if exist('W_MODEL_bottom','var')
    #   ii = find(D.UVttw_model==0 & D.Z0>0.5*max(D.Z0));
    #   G_bottom = zeros(length(ii), size(G_adcp,2));
    #   for k=1:length(ii)
    #     G_bottom(k,ii(k))=W_MODEL_bottom;
    #   end
    #   d_bottom = zeros(length(ii),1);
    # else
    #   G_bottom = [];
    #   d_bottom = [];
    # end

    if weights.W_MODEL_bottom:
        ii = np.nonzero(np.logical_and(D.UVttw_model == 0, D.Z0 > 0.5 * np.max(D.Z0)))[0]  # noqa: SIM300
        G_bottom = np.zeros(ii.shape[0] * G_adcp.shape[1]).reshape((ii.shape[0], G_adcp.shape[1]))
        for k in range(ii.shape[0]):
            G_bottom[k, ii[k]] = weights.W_MODEL_bottom
        d_bottom = np.zeros(ii.shape[0])
    else:
        G_bottom = []
        d_bottom = []

    if inverse_tmp is not None:
        inverse_tmp["G_bottom"] = G_bottom
        inverse_tmp["d_bottom"] = d_bottom

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    # %% so we have a LSQ problem
    # % [H;D;Dv]*M-[d;0;0] = 0

    # M = [G_adcp;G_dac;G_sfc;Do;Do2;Dv;G_model;G_deep;G_bottom]\
    # [d_adcp;d_dac;d_sfc;zeros(size(Do,1)+size(Do2,1)+size(Dv,1),1);d_model; d_deep; d_bottom];

    # Iterate through the A matrix, eliminating any empty list entries
    A_vars = [G_adcp, G_dac, G_sfc, Do, Do2, Dv, G_model, G_deep, G_bottom]
    A_list = []
    for ii in range(len(A_vars)):
        if isinstance(A_vars[ii], list):
            continue
        else:
            A_list.append(A_vars[ii])

    # Iterate through the B matrix, eliminating any empty list entries and converting
    # everything to np.ndarrays (needed to the call to lsqr()
    B_vars = [
        d_adcp,
        d_dac,
        d_sfc,
        np.zeros(
            (Do.shape[0] if not isinstance(Do, list) else 0)
            + (Do2.shape[0] if not isinstance(Do2, list) else 0)
            + (Dv.shape[0] if not isinstance(Dv, list) else 0)
        ),
        d_model,
        d_deep,
        d_bottom,
    ]
    B_list = _dense_b_list(B_vars)

    A = sp.sparse.vstack(A_list).tocsr()
    B = np.hstack(B_list)
    M = _solve(A, B, "Horizontal")

    # UVttw = transpose(M(1:Nt)); % solved-for TTW component
    UVttw = M[:Nt]  # solved-for TTW component
    if inverse_tmp is not None:
        inverse_tmp["UVttw"] = UVttw

    # UVocn = transpose(M(Nt+1:end));
    # UVocn = reshape(UVocn,[],2);
    UVocn = M[Nt:].reshape(-1, 2, order="F")

    if inverse_tmp is not None:
        inverse_tmp["UVocn"] = UVocn

    # % INVERSE SOLUTION

    # % U_drift = Ocean velocity at the glider
    # D.UVocn_solution = transpose(Ai0*UVocn(:));
    D.UVocn_solution = Ai0 @ np.squeeze(UVocn.reshape(1, -1, order="F"))

    # % Glider speed through the water
    # D.UVttw_solution = UVttw
    D.UVttw_solution = UVttw

    # % Total vehicle speed: U_ttw (speed through the water) + U_drift (ocean speed at the glider).
    # D.UVveh_solution =  UVttw+transpose(Ai0*UVocn(:));
    D.UVveh_solution = UVttw + (Ai0 @ np.squeeze(UVocn.reshape(1, -1, order="F")))

    # % ADCP measurement (D.UV) = u_ocean(t,z) - u_drift( u_ocean @ glider) - u_ttw(@ glider)
    # % Ocean velocity at the measurement location:
    # D.UVocn_adcp= D.UV+D.UVttw_solution + D.UVocn_solution; % Measured ocean velocity measurements
    D.UVocn_adcp = D.UV + D.UVttw_solution + D.UVocn_solution  # Measured ocean velocity measurements

    # D.UVerr = D.UVocn_adcp-D.UVocn_solution;
    D.UVerr = D.UVocn_adcp - D.UVocn_solution

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # %%  Vertical velocity inverse

    # Gv_adcp = W_MEAS*[-Av, AiM-Av*Ai0];  % same as the horizontal velocity.
    Gv_adcp = sp.sparse.hstack([-Av, AiM - Av @ Ai0]) * weights.W_MEAS

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # % Make vertical ocean velocity small... and here close to the glider measured
    # % vertical velocity ('W0' from dp/dt) minus flight model.
    #
    # W_VERT_VEL = 0.5;
    #
    #   ii = find(gz<=max(gz));
    #   ww = [ones(length(ii),1) ; zeros(Nz-length(ii),1)];
    #   dd = speye(Nz,Nz);
    #   for k=1:length(ww)
    #     dd(k,k)=ww(k);
    #   end
    #   dd=dd(ii,:);
    #   G_small = [sparse(length(ii),Nt) dd dd]*W_VERT_VEL;
    #   d_small= bindata(glider.ctd_depth,glider.W0-glider.model_wttw,gz(ii))*W_VERT_VEL;
    #   d_small(isnan(d_small))=0;
    # gz <= max(gz) holds for every gz, so dd is the Nz x Nz identity: each down- and up-cast ocean W is pulled
    # toward the binned glider dp/dt minus the flight model's vertical speed.
    W_VERT_VEL = 0.5
    dd = sp.sparse.eye(Nz, format="csr")
    G_small = sp.sparse.hstack([sp.sparse.csr_array((Nz, Nt)), dd, dd]) * W_VERT_VEL
    d_small = ADCPUtils.bindata(glider.ctd_depth, glider.W0 - glider.Wmod, gz)[0] * W_VERT_VEL
    d_small[np.isnan(d_small)] = 0

    # M = [Gw_adcp;G_dac;G_sfc;Do;Do2;Dv;G_small]\
    #     [dw_adcp;0*d_dac;0*d_sfc;zeros(size(Do,1)+size(Do2,1)+size(Dv,1),1);d_small];
    A_vars = [Gv_adcp, G_dac, G_sfc, Do, Do2, Dv, G_small]
    A_list = []
    for ii in range(len(A_vars)):
        if isinstance(A_vars[ii], list):
            continue
        else:
            A_list.append(A_vars[ii])

    # Iterate through the B matrix, eliminating any empty list entries and converting
    # everything to np.ndarrays (needed to the call to lsqr()
    # B_vars = [dw_adcp, 0 * d_dac, 0 * d_sfc, np.zeros(Do.shape[0] + Do2.shape[0] + Dv.shape[0])]
    B_vars = [
        dw_adcp,
        np.zeros(d_dac.shape[0] if not isinstance(d_dac, list) else 0),
        np.zeros(d_sfc.shape[0] if not isinstance(d_sfc, list) else 0),
        np.zeros(
            (Do.shape[0] if not isinstance(Do, list) else 0)
            + (Do2.shape[0] if not isinstance(Do2, list) else 0)
            + (Dv.shape[0] if not isinstance(Dv, list) else 0)
        ),
        d_small,
    ]
    B_list = _dense_b_list(B_vars)

    A = sp.sparse.vstack(A_list).tocsr()
    B = np.hstack(B_list)
    M = _solve(A, B, "Vertical")

    # % Glider speed through the water
    # D.Wttw_solution = transpose(M(1:Nt)); % solved-for TTW component
    # Imaginary compoents are all 0 - matches matlab
    D.Wttw_solution = M[:Nt]

    # % Ocean velocity

    # Wocn = M(Nt+1:end);
    # Wocn = reshape(Wocn,[],2);
    # Imaginary components are all 0 - matches matlab
    Wocn = M[Nt:].reshape(-1, 2, order="F")

    # % U_drift = Ocean velocity at the glider
    # D.Wocn_solution = transpose(Ai0*Wocn(:));
    D.Wocn_solution = Ai0 @ np.squeeze(Wocn.reshape(1, -1, order="F"))

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # %% Gridded version (on the ocean vertical grid).

    # [~,iiz, itmp] = intersect(gz, profile.z);
    _, iiz, itmp = np.intersect1d(gz, profile.z, return_indices=True)
    profile.UVocn[itmp, :] = UVocn[iiz, :]
    idn = np.nonzero(D.upcast == 0)[0]
    iup = np.nonzero(D.upcast == 1)[0]

    profile.UVttw_solution[itmp, 0] = ADCPUtils.bindata(D.Z0[idn], D.UVttw_solution[idn], gz[iiz])[0]
    profile.UVttw_solution[itmp, 1] = ADCPUtils.bindata(D.Z0[iup], D.UVttw_solution[iup], gz[iiz])[0]
    profile.UVttw_model[itmp, 0] = ADCPUtils.bindata(D.Z0[idn], D.UVttw_model[idn], gz[iiz])[0]
    profile.UVttw_model[itmp, 1] = ADCPUtils.bindata(D.Z0[iup], D.UVttw_model[iup], gz[iiz])[0]

    profile.time[itmp, 0] = ADCPUtils.bindata(D.Z0[idn], D.time[idn], gz[iiz])[0]
    profile.time[itmp, 1] = ADCPUtils.bindata(D.Z0[iup], D.time[iup], gz[iiz])[0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        profile.UVerr[itmp, 0] = ADCPUtils.bindata(D.Z0[idn], np.nanstd(D.UVerr[:, idn], 0), gz[iiz])[0]
        profile.UVerr[itmp, 1] = ADCPUtils.bindata(D.Z0[iup], np.nanstd(D.UVerr[:, iup], 0), gz[iiz])[0]

    profile.Wttw_solution[itmp, 0] = ADCPUtils.bindata(D.Z0[idn], D.Wttw_solution[idn], gz[iiz])[0]
    profile.Wttw_solution[itmp, 1] = ADCPUtils.bindata(D.Z0[iup], D.Wttw_solution[iup], gz[iiz])[0]
    profile.Wttw_model[itmp, 0] = ADCPUtils.bindata(D.Z0[idn], D.Wttw_model[idn], gz[iiz])[0]
    profile.Wttw_model[itmp, 1] = ADCPUtils.bindata(D.Z0[iup], D.Wttw_model[iup], gz[iiz])[0]

    profile.Wocn[itmp, :] = Wocn[iiz, :]
    _glider_frame_profiles(profile, D, idn, iup, gz[iiz], itmp)

    # %% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # variables_for_plots.gps_constraints = gps_constraints;
    # variables_for_plots.TT=TT;
    # variables_for_plots.G_adcp = G_adcp;
    # variables_for_plots.M = M;
    # variables_for_plots.AiM = AiM;
    # variables_for_plots.AiG = AiG;
    # variables_for_plots.Av = Av;
    # variables_for_plots.Nt = Nt;
    # variables_for_plots.Nz = Nz;

    return (D, profile, gps_constraints, inverse_tmp)


# Metres per degree of latitude, as ad2cp_matlab_processing.m's flat-earth track (dlat = 1/111320)
M_PER_DEG_LAT = 111320.0


def _centered_dt(t: np.ndarray) -> np.ndarray:
    """Each sample's share of the time: half the steps either side, the full step at the ends.

    ``dt = diff(t); dt = [dt(1) 0.5*(dt(1:end-1)+dt(2:end)) dt(end)];``

    Args:
        t: Times, in s.

    Returns:
        The intervals, in s, one per sample.
    """
    dt = np.diff(t)
    return np.concatenate(([dt[0]], 0.5 * (dt[:-1] + dt[1:]), [dt[-1]]))


def track_over_ground(
    D: ADCPFiles.ADCPInverseResults, glider: ADCPFiles.SGData, gps: ADCPFiles.GPSData
) -> ADCPFiles.TrackOverGround:
    """The dive's track over ground, as ``ad2cp_matlab_processing.m`` (2026b) works it out after each inverse.

    Velocities are summed over time (NaNs skipped, MATLAB's ``cumsum(..., 'omitnan')``) from the sample nearest
    the last GPS fix before the dive: the flight model's on the CTD times, binned to the inverse's time grid, and
    the inverse solution's on that grid. Positions come from the fix nearest it on a flat earth (111320 m per
    degree, longitude scaled by the cosine of its latitude).

    With the gsm's speeds there is no depth-averaged current (NaN), so every term of the total model track is
    skipped and it comes out zero - as MATLAB's.

    Args:
        D: The inverse's results (its time grid and solution).
        glider: The dive's glider data (CTD times, flight model, depth-averaged current, ``time0``).
        gps: The dive's GPS fixes (``LL`` relative to the origin fix, ``XY``'s - see ``SGData.init``).

    Returns:
        The track.

    Raises:
        ValueError: ``gps.LL0`` isn't set (``SGData.init`` sets it).
    """
    if gps.LL0 is None:
        raise ValueError("gps.LL0 is not set - the GPS data didn't come through SGData.init")
    track = ADCPFiles.TrackOverGround()
    gx = D.time

    # Flight model, on the CTD times then binned to the inverse's grid
    dt = _centered_dt(glider.ctd_time)
    i0 = int(np.argmin(np.abs(glider.ctd_time - glider.time0)))
    for name, vel in (
        ("x_ttw_model", glider.UV1.real),
        ("y_ttw_model", glider.UV1.imag),
        ("x_total_model", glider.UV1.real + glider.depth_avg_curr_east),
        ("y_total_model", glider.UV1.imag + glider.depth_avg_curr_north),
    ):
        cum = np.nancumsum(vel * dt)
        track[name] = ADCPUtils.bindata(glider.ctd_time, cum - cum[i0], gx)[0]

    # Solution, on the inverse's grid
    dt = _centered_dt(gx)
    i0 = int(np.argmin(np.abs(gx - glider.time0)))
    uttw, vttw = D.UVttw_solution.real, D.UVttw_solution.imag
    uocn, vocn = D.UVocn_solution.real, D.UVocn_solution.imag
    # MATLAB's glider_vttw/glider_vocn are NaN where the east component is (ad2cp_matlab_inverse.m's last lines)
    vttw = np.where(np.isnan(uttw), np.nan, vttw)
    vocn = np.where(np.isnan(uocn), np.nan, vocn)
    for name, vel in (
        ("x_total_solution", uttw + uocn),
        ("x_ttw_solution", uttw),
        ("y_total_solution", vttw + vocn),
        ("y_ttw_solution", vttw),
    ):
        cum = np.nancumsum(vel * dt)
        track[name] = cum - cum[i0]

    # [~,ii]=min(abs(glider.gps.time-glider.time0)); lat0 = imag(glider.gps.LL(ii,1)); lon0 = real(...)
    # gps.LL holds positions relative to the origin fix (latlon2xy shifts it in place), so add that back
    ll = gps.LL + gps.LL0
    ii = int(np.argmin(np.abs(gps.log_gps_time - glider.time0)))
    lat0 = ll[ii].imag
    lon0 = ll[ii].real
    dlat = 1.0 / M_PER_DEG_LAT
    dlon = 1.0 / (M_PER_DEG_LAT * np.cos(lat0 * np.pi / 180.0))
    track.latitude_model = lat0 + track.y_total_model * dlat
    track.longitude_model = lon0 + track.x_total_model * dlon
    track.latitude_solution = lat0 + track.y_total_solution * dlat
    track.longitude_solution = lon0 + track.x_total_solution * dlon
    return track
