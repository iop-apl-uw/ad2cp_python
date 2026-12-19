# Seaglider Nortek ADCP Processing

Shore side processing software for the Nortek Signature 1000 ADCP system ([Nortek Group](https://www.nortekgroup.com/))
used on the [Seaglider](https://iop.apl.washington.edu/seaglider.php) buoyancy driven autonomous underwater vehicles,
developed at the University of Washington and maintained by the
[IOP group at APL-UW](https://iop.apl.washington.edu/index.php).

It solves for the ocean velocity, and the glider's velocity through the water, from two kinds of data:

| Data         | What it is                                                                                               | Where it's processed                     |
|:-------------|:---------------------------------------------------------------------------------------------------------|:-----------------------------------------|
| **Realtime** | Averaged on board, uploaded over Iridium during the mission, and stored in the per-dive netCDF files      | Stand-alone, or on a Seaglider basestation |
| **Raw**      | The complete ADCP dataset, copied from the SD card of the Seaglider's scicon after recovery              | Stand-alone                              |

The documentation site - this ReadMe, the guides in `docs/` and the API reference - is at
<https://iop-apl-uw.github.io/ad2cp_python/>. [Seaglider ADCP Processing](docs/Seaglider_ADCP_processing.pdf)
(Rainville et al. 2024) describes the method.

# Current status

- Both realtime and raw processing work, and are tested against the MATLAB version this code is derived from
  (see [Comparing with MATLAB](#comparing-with-matlab)).
- Upward and downward looking ADCPs are supported. For a downward looking one, set `up_looking: False` in the
  [configuration](#configuration). Known issue: for a downward looking ADCP's realtime data recorded in Earth
  coordinates, the velocities in the glider's frame have the wrong sign across the glider and in the vertical (e.g.
  `ad2cp_timeseries_uy` and `_uz`); along the glider, and the ocean velocities, are right.
- Velocities recorded in beam coordinates are not supported in the realtime data.

**Mission files made by `SGADCP.py` from before 2026-12-13 (release 0.0.2 and earlier, and some copies marked 0.0.3)
have the east and north velocities swapped.** Update the code and reprocess the mission to correct them. The
basestation's files were not affected.

# Relation to the MATLAB version

This code is directly derived from the MATLAB version authored by Luc Rainville, which is available at
[ad2cp_matlab](https://github.com/iop-apl-uw/ad2cp_matlab). The overall structure and naming conventions are kept the
same to help with readability and insight.

# Installation

## Stand-alone

Python 3.14 is required. The dependencies are listed in `pyproject.toml`, and [uv](https://github.com/astral-sh/uv)
is highly recommended for installing them:

    git clone https://github.com/iop-apl-uw/ad2cp_python
    cd ad2cp_python
    uv sync
    uv run SGADCP.py --help

Without uv, install the dependencies into a Python 3.14 environment and use `python` in place of `uv run` below.
The plots' image files are drawn with kaleido, which needs Chrome or Chromium installed.

## On a basestation

This code runs as a set of extensions to [basestation3](https://github.com/iop-apl-uw/basestation3). It needs a
basestation3 newer than release 3.0.9, so update basestation3 first, or both together. basestation3's own Python
environment includes the packages needed here.

1. Place a copy of this code in `/usr/local/basestation3/adcp`.

2. Compile the program that converts the uploaded data, `sc2mat`, if it isn't already:

        cd /usr/local/basestation3/Sensors
        make sc2mat

3. Add the extensions to a `.extensions` file:

        [postnetcdf]
        adcp/BaseADCP.py

        [missionearly]
        adcp/BaseADCPMission.py

    `BaseADCP.py` processes each dive, and adds the results to its netCDF file. `BaseADCPMission.py` is optional: it
    gathers the dives into a mission file, which the whole mission section plots need.

    Use any of these `.extensions` files:

    | File                                         | Comment                                                |
    |:---------------------------------------------|:-------------------------------------------------------|
    | `/usr/local/basestation3/etc/.extensions`    | For any glider on the basestation server (recommended) |
    | `~sgXXX/.extensions`                         | For a particular glider                                |
    | `.extensions` in the `--group_etc` directory | For a particular group of gliders                      |

    Dives without ADCP data are ignored, so enabling it for every glider is safe.

4. To add the plots, link the plotting code into the basestation's `Plotting/local` directory:

        mkdir -p /usr/local/basestation3/Plotting/local
        cd /usr/local/basestation3/Plotting/local
        ln -s /usr/local/basestation3/adcp/DiveOcean.py DiveOcean.py
        ln -s /usr/local/basestation3/adcp/MissionOcean.py MissionOcean.py

    `DiveOcean.py` plots each dive. `MissionOcean.py` plots sections from the mission file, and also needs entries in
    the mission's `sections.yml` - see [Section plots](#section-plots).

# Stand-alone use

`SGADCP.py` processes a mission and `SGADCPPlot.py` plots the result. Run either with `--help` for all the options.
Neither changes the Seaglider per-dive netCDF files.

## Realtime data

`--mission_dir` is the directory holding the per-dive netCDF files (`pXXXYYYY.nc`, where XXX is the glider id and YYYY
the dive number):

    uv run SGADCP.py --mission_dir ~/sg171/mission

This writes `<mission>-adcp-realtime.nc` to the mission directory. To process only some of the dives, name their files
after the options:

    uv run SGADCP.py --mission_dir ~/sg171/mission p1710031.nc p1710032.nc

## Raw data

After recovery, copy the scicon's per-dive directories from its SD card. `--adcp_raw_dir` is the directory that holds
them:

    <adcp_raw_dir>/
        sc0031a/ad2cp.dao
        sc0031b/ad2cp.dao
        sc0032a/ad2cp.dao
        ...

The per-dive netCDF files are still needed, for the glider's CTD, compass, flight model and GPS data:

    uv run SGADCP.py --mission_dir ~/sg171/mission --adcp_raw_dir ~/sg171/sd_card --process raw

This writes `<mission>-adcp-raw.nc` to the mission directory. `--process both` does the realtime and the raw data in
one run, each to its own file. A dive doesn't need realtime ADCP data for its raw data to be processed.

Only the instrument's Average records are read; Burst and echo sounder data are skipped.

## Other options

| Option                   | Effect                                                                                          |
|:-------------------------|:------------------------------------------------------------------------------------------------|
| `--adcp_config_file`     | Processing settings - see [Configuration](#configuration)                                       |
| `--include_glider_vars`  | Adds the glider's CTD time, depth, temperature, salinity and position to the mission file       |
| `--save_details`         | Writes each dive's intermediate results to `pXXXYYYY.hdf5` (realtime) or `pXXXYYYY_raw.hdf5`     |
| `--global_meta_filename` | Your own global attributes (creator, institution, ...) - start from [this example](config/global_meta_local_example.yml) |
| `--var_meta_filename`    | Replaces the variables' metadata, [config/var_meta.yml](config/var_meta.yml)                     |

## Plots

    uv run SGADCPPlot.py ~/sg171/mission/<mission>-adcp-raw.nc

plots the ocean velocity over the mission, as html and webp files in a `plots` directory next to the mission file
(`--plot_directory` changes it). `--min_plot_depth` and `--max_plot_depth` set the depth range.

`--dives` also plots dives one by one, as ad2cp_matlab does: the velocities against time and against depth, and the
track over ground. It takes dive numbers and first:last ranges:

    uv run SGADCPPlot.py ~/sg171/mission/<mission>-adcp-raw.nc --dives 100:105,110

# Basestation use

Once installed, the extensions run as part of the normal processing:

- `BaseADCP.py` adds its results to each new dive's netCDF file. By default it also redoes the dive before, which can
  now use the new dive's GPS fix (see `next_dive_gps` under [Configuration](#configuration)).
- `BaseADCPMission.py` writes the mission file, `<mission>_adcp_profile_timeseries.nc`. It carries the same variables
  as the stand-alone `<mission>-adcp-realtime.nc`.

They can also be run from the command line, for instance to reprocess a mission with other settings. Run `BaseADCP.py`
first; it updates the per-dive netCDF files:

    /opt/basestation/bin/python /usr/local/basestation3/adcp/BaseADCP.py --mission_dir ~sg171
    /opt/basestation/bin/python /usr/local/basestation3/adcp/BaseADCPMission.py --mission_dir ~sg171

The options can be given on the command line, or in the `[adcp]` section of the glider's basestation configuration
file:

| Option                         | Effect                                                                                      |
|:-------------------------------|:--------------------------------------------------------------------------------------------|
| `adcp_config_file`             | Processing settings - see [Configuration](#configuration)                                   |
| `adcp_include_updated_latlon`  | Adds the glider's position from the ADCP solution (`ad2cp_latitude`, `ad2cp_longitude`, on `ad2cp_lonlat_time`). On by default |
| `adcp_include_frame_vel`       | Adds the measured velocities in the glider's frame, for every bin (`ad2cp_Ux`, `ad2cp_Uy`, `ad2cp_Uz`, on `ad2cp_frame_time`). Off by default |
| `adcp_global_meta_filename`    | Your own global attributes for the mission file                                             |
| `adcp_var_meta_file`           | Replaces the variables' metadata                                                            |

## Section plots

`MissionOcean.py` plots the sections defined in the mission's `sections.yml`, for the variables listed there under
`adcp_variables` - see the sample [sections.yml](docs/sections.yml). The keys are the same as for basestation's own
`variables`. A bad key or value is reported (`SECTIONS_CONFIG` alert) and ignored. To check a file, run this from the
basestation directory:

    /opt/basestation/bin/python SectionsModel.py check sections.yml

# Configuration

The processing settings are read from the yaml file given with `--adcp_config_file`; any setting left out keeps its
default. [docs/sg000.yml](docs/sg000.yml) lists them all, with their defaults. The file has two sections:
`params`, the processing parameters, and `weights`, the weight of each constraint in the inverse.

For example, for a downward looking ADCP and a finer vertical grid:

    params:
      up_looking: False
      dz: 2.0

The parameters most likely to need changing:

| Parameter                       | Default       | Meaning                                                                                   |
|:--------------------------------|:--------------|:------------------------------------------------------------------------------------------|
| `up_looking`                    | `True`        | `False` for a downward looking ADCP                                                       |
| `dz`                            | 5             | Vertical grid spacing of the solution, in meters                                          |
| `depth_max`                     | 1000          | Deepest point of the output profiles, in meters                                           |
| `index_bins`                    | 0 to 14       | Which of the ADCP's range bins to use, counting from 0                                    |
| `VEHICLE_MODEL`                 | `FlightModel` | The glider's speed model: `FlightModel`, or `gsm` for the glide slope model               |
| `use_glider_compass`            | `True`        | Take heading, pitch and roll from the glider's compass rather than the ADCP's. Realtime data recorded in Earth coordinates ignores this |
| `next_dive_gps`                 | 2             | Whether the next dive's last GPS fix before diving is used, which adds the surface drift after this dive. 0: not used. 1: used if the next dive's file exists. 2: the same, and `BaseADCP.py` redoes each dive when the next one arrives |
| `Cmin`                          | 20            | Raw data only: drop bins with a beam correlation below this, in percent                   |
| `dheading`, `dpitch`, `droll`   | 0             | Raw data only: corrections added to the heading, pitch and roll, in degrees                |

The settings used are recorded in the output files, as `ad2cp_param_*` and `ad2cp_weight_*`.

# Output files

| File                                     | Written by           | Contents                                                        |
|:-----------------------------------------|:---------------------|:----------------------------------------------------------------|
| `<mission>-adcp-realtime.nc`             | `SGADCP.py`          | The mission, from the realtime data                             |
| `<mission>-adcp-raw.nc`                  | `SGADCP.py`          | The mission, from the raw data                                  |
| `pXXXYYYY.nc`                            | `BaseADCP.py`        | The basestation's per-dive file, with the dive's results added  |
| `<mission>_adcp_profile_timeseries.nc`   | `BaseADCPMission.py` | The mission, from the per-dive files                            |

All of them name the variables the same way. The main ones are below; every variable's description and units are in
the files themselves, and in [config/var_meta.yml](config/var_meta.yml).

## Profiles

Gridded in depth, with two profiles for each dive: down, then up.

| Variable                                           | Description                                                                                     |
|:---------------------------------------------------|:------------------------------------------------------------------------------------------------|
| `ad2cp_inv_profile_depth`                          | Depth of the grid                                                                               |
| `ad2cp_inv_profile_time`                           | Time at each depth                                                                              |
| `ad2cp_inv_profile_uocn`, `_vocn`, `_wocn`         | **Ocean velocity**: east, north and vertical                                                    |
| `ad2cp_inv_profile_uverr`                          | Estimate of the velocity error                                                                  |
| `ad2cp_inv_profile_uttw_solution`, `_vttw_solution`, `_wttw_solution` | Glider velocity through the water                                            |
| `ad2cp_inv_profile_dive`, `_latitude`, `_longitude` | Each profile's dive and mean position (mission files only)                                     |

There are also the flight model's velocity (`_uttw_model`, ...), and profiles of the measurements in the glider's
frame: shear (`_shear_x`, ...), velocity near the glider (`_uh_x`, `_uh_y`, `_w`), pitch, mean heading, and acoustic
amplitude (raw data only).

## At the glider

The solution along the glider's path, on the inverse's time grid.

| Variable                                         | Description                                                                    |
|:-------------------------------------------------|:-------------------------------------------------------------------------------|
| `ad2cp_inv_glider_time`, `_depth`                | Time, and the glider's depth                                                   |
| `ad2cp_inv_glider_uocn`, `_vocn`, `_wocn`        | **Ocean velocity** at the glider: east, north and vertical                     |
| `ad2cp_inv_glider_uttw`, `_vttw`, `_wttw`        | Glider velocity through the water                                              |
| `ad2cp_inv_glider_latitude`, `_longitude`        | The glider's track over ground, from the last GPS fix before the dive          |
| `ad2cp_inv_glider_dive`                          | Dive number of each point                                                      |

There are also the track in meters (`_x_total`, `_y_total`), the part of it through the water (`_x_ttw`, `_y_ttw`), and
the flight model's version of the velocity and track (`_uttw_model`, `_latitude_model`, ...).

## Near-glider time series

The measured velocity in the two bins nearest the glider, for every ADCP ensemble, in the glider's frame.

| Variable                                   | Description                                                                      |
|:-------------------------------------------|:---------------------------------------------------------------------------------|
| `ad2cp_timeseries_time`                    | Time of the ensemble                                                             |
| `ad2cp_timeseries_ux`, `_uy`, `_uz`        | Velocity along the ADCP's X, Y and Z axes                                        |
| `ad2cp_timeseries_speed_ttw`               | The solution's glider speed through the water                                    |

## GPS fixes and constraints

`ad2cp_inv_gps_*` holds the GPS fixes the inverse used. `ad2cp_inv_constraint_*` holds each window between two fixes,
and the velocity over ground the fixes give for it.

# Comparing with MATLAB

`testdata/matlab_ref` holds ad2cp_matlab's results for a set of dives, at each stage of the processing.
`CompareToMat.py` runs the same dives through this code and reports any differences:

    uv run CompareToMat.py

The test suite makes the same comparison. MATLAB is needed only to remake the reference files, after a change to
ad2cp_matlab or the test dives. `AD2CP_MATLAB` is a checkout of ad2cp_matlab, and `MATLAB` the MATLAB program:

    make matlab-ref AD2CP_MATLAB=../ad2cp_matlab MATLAB=/path/to/matlab

# Development

    uv sync --all-extras

installs the development tools. `make test` runs the tests, `make rufflint`, `make typecheck` and `make doclint` check
the code, and `make doc` builds the documentation site. See the [coding standards](docs/dev/CodingStandards.md). Changes
are listed in the [changelog](CHANGELOG.md).
