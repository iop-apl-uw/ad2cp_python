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

"""ADCPDivePlots.py - per-dive plots of the inverse, after ad2cp_matlab's ``ad2cp_matlab_plot_dive_results.m``.

Three figures for one dive, from a mission file (SGADCP's, or the basestation's - they carry the same variables):
velocity against dive time, velocity against depth, and the track over ground.
"""

import dataclasses
from typing import Any

import netCDF4
import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# MATLAB's colours
BLUE = "blue"
RED = "red"
BLACK = "black"
OCEAN_W = "rgb(102, 179, 153)"  # [0.4 0.7 0.6]
LIGHT_RED = "rgb(255, 128, 128)"  # [1 0.5 0.5]
LIGHT_BLUE = "rgb(128, 128, 255)"  # [0.5 0.5 1]
# MATLAB's axis limits (m/s)
UOCN_LIM = (-0.5, 0.5)
UTTW_LIM = (-0.5, 0.5)
W_LIM = (-0.25, 0.25)

Array = npt.NDArray[np.float64]


@dataclasses.dataclass
class DivePlotData:
    """One dive's inverse results, as the plots need them."""

    dive: int
    title: str  # the mission, for the titles
    model_label: str  # the flight model's name (MATLAB's param.VEHICLE_MODEL)
    # At the glider, on the inverse's time grid
    time: Array
    depth: Array
    uttw: Array
    vttw: Array
    wttw: Array
    uocn: Array
    vocn: Array
    wocn: Array
    uttw_model: Array
    vttw_model: Array
    wttw_model: Array
    x_total: Array
    y_total: Array
    x_ttw: Array
    y_ttw: Array
    x_total_model: Array
    y_total_model: Array
    x_ttw_model: Array
    y_ttw_model: Array
    # The profiles: depth, and (depth, down/up) velocities
    profile_depth: Array
    profile_uocn: Array
    profile_vocn: Array
    # The GPS fixes, in metres from the origin
    gps_x: Array
    gps_y: Array
    # The GPS constraints (windows)
    window_start: Array
    window_end: Array
    window_u: Array
    window_v: Array
    window_dac: npt.NDArray[np.int32]


def _values(ds: netCDF4.Dataset, name: str, index: Any = slice(None)) -> Array:  # noqa: ANN401 -- a numpy index
    return np.ma.filled(ds.variables[name][:].astype(np.float64), np.nan)[index]


def from_mission(ds: netCDF4.Dataset, dive: int) -> DivePlotData | None:
    """Picks one dive's results out of a mission file.

    Args:
        ds: The open mission file (SGADCP's realtime or raw file, or the basestation's).
        dive: The dive to plot.

    Returns:
        The dive's data, or None when the file doesn't hold the dive.
    """
    glider_i = np.ma.filled(ds.variables["ad2cp_inv_glider_dive"][:], -1) == dive
    profile_i = np.ma.filled(ds.variables["ad2cp_inv_profile_dive"][:], -1) == dive
    if not glider_i.any() or not profile_i.any():
        return None
    gps_i = np.ma.filled(ds.variables["ad2cp_inv_gps_dive"][:], -1) == dive
    window_i = np.ma.filled(ds.variables["ad2cp_inv_constraint_dive"][:], -1) == dive
    model = "model"
    if "ad2cp_param_VEHICLE_MODEL" in ds.variables:
        model = b"".join(ds.variables["ad2cp_param_VEHICLE_MODEL"][:].compressed()).decode()
    glider = {
        field: _values(ds, f"ad2cp_inv_glider_{name}", glider_i)
        for field, name in (
            ("time", "time"),
            ("depth", "depth"),
            ("uttw", "uttw"),
            ("vttw", "vttw"),
            ("wttw", "wttw"),
            ("uocn", "uocn"),
            ("vocn", "vocn"),
            ("wocn", "wocn"),
            ("uttw_model", "uttw_model"),
            ("vttw_model", "vttw_model"),
            ("wttw_model", "wttw_model"),
            ("x_total", "x_total"),
            ("y_total", "y_total"),
            ("x_ttw", "x_ttw"),
            ("y_ttw", "y_ttw"),
            ("x_total_model", "x_total_model"),
            ("y_total_model", "y_total_model"),
            ("x_ttw_model", "x_ttw_model"),
            ("y_ttw_model", "y_ttw_model"),
        )
    }
    return DivePlotData(
        dive=dive,
        title=ds.getncattr("summary") if "summary" in ds.ncattrs() else "",
        model_label=model,
        **glider,
        profile_depth=_values(ds, "ad2cp_inv_profile_depth"),
        profile_uocn=_values(ds, "ad2cp_inv_profile_uocn", (slice(None), profile_i)),
        profile_vocn=_values(ds, "ad2cp_inv_profile_vocn", (slice(None), profile_i)),
        gps_x=_values(ds, "ad2cp_inv_gps_x", gps_i),
        gps_y=_values(ds, "ad2cp_inv_gps_y", gps_i),
        window_start=_values(ds, "ad2cp_inv_constraint_time_start", window_i),
        window_end=_values(ds, "ad2cp_inv_constraint_time_end", window_i),
        window_u=_values(ds, "ad2cp_inv_constraint_u", window_i),
        window_v=_values(ds, "ad2cp_inv_constraint_v", window_i),
        window_dac=np.ma.filled(ds.variables["ad2cp_inv_constraint_dac"][:], 0)[window_i].astype(np.int32),
    )


def _time0(data: DivePlotData) -> float:
    """The dive's start: where its DAC window (underwater) begins, else its first inverse time."""
    dac = np.nonzero(data.window_dac == 1)[0]
    return float(data.window_start[dac[0]]) if dac.size else float(data.time[0])


def _minutes(data: DivePlotData, t: Array) -> Array:
    return (t - _time0(data)) / 60.0


def _dpdt(data: DivePlotData) -> Array:
    """The glider's vertical speed from its depth (MATLAB's glider.W0: -dz/dt, centred, 3-point mean)."""
    if data.time.size < 2:
        return np.full(data.time.size, np.nan)
    w0 = -np.diff(data.depth) / np.diff(data.time)
    w0 = np.concatenate(([w0[0]], 0.5 * (w0[:-1] + w0[1:]), [w0[-1]]))
    return np.convolve(w0, np.ones(3) / 3, mode="same")


def _windows(data: DivePlotData) -> list[tuple[npt.NDArray[np.intp], float, float, float, float]]:
    """Each GPS window: its points, and the DAC the fixes imply against the inverse's mean ocean velocity.

    MATLAB's: ``UVbt - mean(glider_uttw)`` (the fixes' velocity over ground less the glider's through the water)
    against ``mean(glider_uocn)``, over the window's points; the same for v.
    """
    out = []
    for start, end, u, v in zip(data.window_start, data.window_end, data.window_u, data.window_v, strict=True):
        ii = np.nonzero((data.time >= start) & (data.time <= end))[0]
        if ii.size == 0:
            continue
        out.append(
            (
                ii,
                float(u - np.nanmean(data.uttw[ii])),
                float(np.nanmean(data.uocn[ii])),
                float(v - np.nanmean(data.vttw[ii])),
                float(np.nanmean(data.vocn[ii])),
            )
        )
    return out


def _line(
    x: Array | list[float],
    y: Array | list[float],
    name: str,
    color: str,
    width: float = 1,
    dash: str = "solid",
    show: bool = True,
) -> go.Scatter:
    return go.Scatter(
        x=x, y=y, name=name, mode="lines", line={"color": color, "width": width, "dash": dash}, showlegend=show
    )


def _one_legend_entry_each(fig: go.Figure) -> go.Figure:
    """Lists each trace name once in the legend - plotly has one for all the panels; grouped, so it toggles them all."""
    seen = set()
    for trace in fig.data:
        trace.legendgroup = trace.name
        if trace.name in seen:
            trace.showlegend = False
        seen.add(trace.name)
    return fig


def _title(data: DivePlotData, what: str) -> str:
    return f"{data.title}<br>Dive {data.dive} - {what}"


def velocity_vs_time(data: DivePlotData) -> go.Figure:
    """MATLAB's figure 1: the glider's velocity through the water, and the ocean's at the glider, against time.

    Args:
        data: The dive's data.

    Returns:
        The figure: u, v and w through the water (the flight model against the inverse, and dP/dt for w), and the
        ocean's u, v and w with each GPS window's DAC constraint (dashed) and solution (dotted).
    """
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "u ttw of the glider",
            "v ttw of the glider",
            "w ttw of the glider",
            "Ocean u,v,w at the glider",
        ),
        shared_xaxes=True,
    )
    t = _minutes(data, data.time)
    model = data.model_label
    for col, (inverse, flight_model) in enumerate(
        ((data.uttw, data.uttw_model), (data.vttw, data.vttw_model)), start=1
    ):
        fig.add_trace(_line(t, flight_model, model, BLUE), row=1, col=col)
        fig.add_trace(_line(t, inverse, "Inverse ttw", RED, 2), row=1, col=col)
        fig.update_yaxes(range=UTTW_LIM, title_text="U (m/s)", row=1, col=col)
    fig.add_trace(_line(t, data.wttw_model, model, BLUE), row=2, col=1)
    fig.add_trace(_line(t, _dpdt(data), "dPdt", BLACK), row=2, col=1)
    fig.add_trace(_line(t, data.wttw, "Inverse ttw", RED, 2), row=2, col=1)
    fig.update_yaxes(range=W_LIM, title_text="W (m/s)", row=2, col=1)

    fig.add_trace(_line(t, data.uocn, "u ocean inverse", RED, 2), row=2, col=2)
    fig.add_trace(_line(t, data.vocn, "v ocean inverse", BLACK, 2), row=2, col=2)
    fig.add_trace(_line(t, data.wocn, "w ocean inverse", OCEAN_W, 2), row=2, col=2)
    for k, (ii, u_dac, u_sol, v_dac, v_sol) in enumerate(_windows(data)):
        first = k == 0
        tw = t[ii]
        fig.add_trace(_line(tw, np.full(ii.size, u_dac), "constrain u dac", RED, 1, "dash", first), row=2, col=2)
        fig.add_trace(_line(tw, np.full(ii.size, u_sol), "solution u dac", RED, 2, "dot", first), row=2, col=2)
        fig.add_trace(_line(tw, np.full(ii.size, v_dac), "constrain v dac", BLACK, 1, "dash", first), row=2, col=2)
        fig.add_trace(_line(tw, np.full(ii.size, v_sol), "solution v dac", BLACK, 2, "dot", first), row=2, col=2)
    fig.update_yaxes(range=UOCN_LIM, title_text="U (m/s)", row=2, col=2)
    fig.update_xaxes(title_text="dive time [min]", row=2)
    fig.update_xaxes(range=[float(np.nanmin(t)), float(np.nanmax(t))])
    fig.update_layout(title_text=_title(data, "glider and ocean velocity"), height=800)
    return _one_legend_entry_each(fig)


def velocity_vs_depth(data: DivePlotData) -> go.Figure:
    """MATLAB's figure 2: the glider's velocity through the water on the down cast, and the ocean profiles.

    Args:
        data: The dive's data.

    Returns:
        The figure: u and v through the water on the down cast (the inverse against the flight model), and the
        ocean's u and v profiles (down and up) with the DAC constraint (dashed) and solution (dotted) of the dive's
        GPS window.
    """
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("u ttw (dncast only)", "v ttw (dncast only)", "Ocean u at the glider", "Ocean v at the glider"),
        shared_yaxes=True,
    )
    imax = int(np.nanargmax(data.depth)) + 1 if np.isfinite(data.depth).any() else data.depth.size
    down = slice(0, imax)
    model = data.model_label
    for col, (inverse, flight_model) in enumerate(
        ((data.uttw, data.uttw_model), (data.vttw, data.vttw_model)), start=1
    ):
        fig.add_trace(_line(inverse[down], data.depth[down], "Inverse", RED), row=1, col=col)
        fig.add_trace(_line(flight_model[down], data.depth[down], model, BLUE), row=1, col=col)
        fig.update_xaxes(range=UTTW_LIM, row=1, col=col)

    windows = dict(enumerate(_windows(data)))
    dac = [windows[k] for k in windows if data.window_dac[k] == 1] if windows else []
    for col, (profile, name) in enumerate(((data.profile_uocn, "u"), (data.profile_vocn, "v")), start=1):
        for cast in range(2):
            if cast < profile.shape[1]:
                fig.add_trace(
                    _line(profile[:, cast], data.profile_depth, "Ocean (down and up)", RED, 2), row=2, col=col
                )
        for ii, u_dac, u_sol, v_dac, v_sol in dac:
            zz = [float(np.nanmin(data.depth[ii])), float(np.nanmax(data.depth[ii]))]
            dac_value, solution = (u_dac, u_sol) if name == "u" else (v_dac, v_sol)
            fig.add_trace(_line([dac_value] * 2, zz, "constrain dac", BLACK, 1, "dash"), row=2, col=col)
            fig.add_trace(_line([solution] * 2, zz, "solution dac", RED, 2, "dot"), row=2, col=col)
        fig.update_xaxes(range=UOCN_LIM, title_text="[m/s]", row=2, col=col)
    fig.update_yaxes(autorange="reversed", title_text="depth [m]", col=1)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title_text=_title(data, "glider and ocean velocity against depth"), height=900)
    return _one_legend_entry_each(fig)


def track(data: DivePlotData) -> go.Figure:
    """MATLAB's figure 3: the track over ground.

    Args:
        data: The dive's data.

    Returns:
        The figure: the GPS fixes, the inverse's total and through-water tracks and the flight model's, in metres
        from the last fix before the dive; the total track while underwater (the dive's GPS window) drawn thicker.
    """
    model = data.model_label
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data.gps_x,
            y=data.gps_y,
            name="GPS",
            mode="lines+markers",
            marker={"symbol": "diamond", "size": 8},
            line={"dash": "dot"},
        )
    )
    fig.add_trace(_line(data.x_total, data.y_total, "Inverse total speed of glider", BLUE, 2))
    fig.add_trace(_line(data.x_total_model, data.y_total_model, f"{model} total speed of glider", RED, 2))
    fig.add_trace(_line(data.x_ttw, data.y_ttw, "Inverse ttw", LIGHT_RED))
    fig.add_trace(_line(data.x_ttw_model, data.y_ttw_model, f"{model} ttw", LIGHT_BLUE))
    dac = np.nonzero(data.window_dac == 1)[0]
    if dac.size:
        ii = (data.time >= data.window_start[dac[0]]) & (data.time <= data.window_end[dac[0]])
        fig.add_trace(_line(data.x_total[ii], data.y_total[ii], "Underwater", BLUE, 4, show=False))
    fig.update_xaxes(title_text="Easting [m]")
    fig.update_yaxes(title_text="Northing [m]", scaleanchor="x", scaleratio=1)
    fig.update_layout(title_text=_title(data, "track over ground"), height=800)
    return fig


# Each plot: file name suffix -> figure maker
PLOTS = {"velocity_time": velocity_vs_time, "velocity_depth": velocity_vs_depth, "track": track}
