# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- ReadMe brought up to date and reorganized: raw processing, configuration, output files and variables, plots,
  basestation installation and options, and the comparison with MATLAB. `pyproject.toml` names it correctly
  (`ReadMe.md`).
- The raw file reader (`ADCPRaw.read_nortek`) follows ad2cp_matlab's new `ad2cp_matlab_read_dao.m`, which
  replaces `Nortek_to_mat_quiet.m`: it reads the Average records only, as one set per file. A whole configuration
  record no longer splits the file, and alternate-plan and echo sounder ensembles are skipped with a warning (the
  scicon files have none). The header checksum is checked in full (16 bits), not only its low byte. The output
  is unchanged on all 14,240 raw files in the Seaglider_ADCP archive.
- The realtime mission files from the two paths - the basestation's `<mission>_adcp_profile_timeseries.nc`
  (BaseADCP, then BaseADCPMission) and SGADCP's `<mission>-adcp-realtime.nc` - carry the same variables, with the
  same values. Every writer takes them from one list (`ADCPMissionVars`), and a test runs both paths and compares
  the files:
  - SGADCP's files (realtime and raw) gain the inverse's solution at the glider (`ad2cp_inv_glider_depth`,
    `_uocn`/`_vocn`/`_wocn`, `_uttw`/`_vttw`/`_wttw`).
  - BaseADCP's per-dive files and BaseADCPMission's mission file gain the profile time, the through-water
    solution and model, and the velocity error (`ad2cp_inv_profile_time`, `_uttw/_vttw/_wttw_solution`,
    `_uttw/_vttw/_wttw_model`, `_uverr`); dive files from before them get NaN.
  - BaseADCPMission writes the processing settings (`ad2cp_param_*`, `ad2cp_weight_*`): the latest dive's, as
    each dive file records them, with a warning naming the dives processed with different ones.
- The recorded processing settings are no longer rounded (`decimal_pts: -1` in var_meta.yml): `WMAX_error`'s
  default 0.05 was written as 0.0, and settings beyond 1 or 2 decimals lost their precision.
- Follows ad2cp_matlab 2026b (tag drop-2026b); the MATLAB references are regenerated from it, with a
  `processing` stage (the track over ground) and a glider-frame (XYZ) realtime fixture (sg197 RIOT_Aug26 dive 7):
  - Realtime, Earth-coordinate data: the heading gets the magnetic declination (after the instrument-frame
    velocities are worked out). Realtime Ux/Uy/Uz are compared with MATLAB again (2026b undoes 2025b's
    declination on them).
  - Glider-frame (XYZ) realtime data with `use_glider_compass`: the tilt factors come from the glider's pitch and
    roll, as the rotation does (they used the ADCP's). Changes the depth of each bin, and so the results.
  - Cleaning masks the glider-frame Ux/Uy where the Earth-frame velocity was cleaned out.
  - The realtime processing makes the near-glider time series as well (it was raw only).
- BaseADCP: `--adcp_include_updated_latlon` is on by default, and the updated lat/lon
  (`ad2cp_longitude`/`ad2cp_latitude`, now double, 6 decimals) is the inverse solution's track over ground on the
  inverse's time grid (ad2cp_matlab 2026b's flat-earth track from the last GPS fix before the dive). The geodesic
  dead reckoning from GPS2 to the final fix it replaces (`GenerateNewLatLons`) is kept, commented out, as the
  alternative.
- BaseADCPMission: a dive file without the variables added here (processed before) keeps its dive in the mission
  file, with NaN for them; it was dropped for any missing variable.
- Follows ad2cp_matlab 2026 (tag drop-2026): a reorganisation (`ad2cp_matlab_adcp_data.m`) and lower-case
  field names, with no change to the numbers. The MATLAB references are regenerated from it (values identical to
  2025b's); `CompareToMat` and `tools/matlab/reference_dive.m` follow the new names and order. No change to the
  Python processing. (2026 fails on a dive without CTD data; the Python skips such a dive, as before.)
- Follows ad2cp_matlab 2025b (tag drop-2025b); the MATLAB references in `testdata/matlab_ref` are regenerated
  from it:
  - Realtime: the Earth-coordinate U/V are turned from magnetic to true north by the dive's
    `magnetic_variation` (the onboard processing leaves the declination out). This changes `-adcp-realtime.nc`
    velocities. The instrument-frame Ux/Uy/Uz are worked out before the rotation, with the ADCP's own magnetic
    heading, so they don't change; 2025b turns them too, which ad2cp_matlab 2026b undoes, so the reference test
    leaves the realtime Ux/Uy/Uz out until the port of 2026b.
  - A dive without the flight model's `speed` uses the gsm's speeds (as with `VEHICLE_MODEL: gsm`), with no
    depth-averaged current, and its positions from the GPS fixes when it has no `latitude`/`longitude`. It was
    skipped.
  - A dive without `sound_velocity` is processed without the sound-speed correction. It was skipped.
  - `depth_avg_curr_east`/`depth_avg_curr_north` are optional (used only with `W_MODEL_DAC`); NaN when missing.
- Realtime processing now matches GitHub ad2cp_matlab (iop-apl-uw/ad2cp_matlab 30b360a) on the three
  fixture dives, stage by stage (load, clean, inverse). This changes `-adcp-realtime.nc` results:
  - Sound-speed gaps: the glider's sound speed is interpolated in time over its finite values only;
    ensembles outside them take the median. Changes velocities next to gaps (sg219 dive 275: 7 of 342
    ensembles, one by about 2%).
  - Maximum-tilt mask: tests the AD2CP tilt factor (`TiltFactor_ad2cp`, pitch measured from the instrument's
    17.4 degree design pitch, now computed when loading) instead of `TiltFactor`. With the default `MAX_TILT`
    0.7 and no roll, ensembles are masked beyond about 63 degrees of pitch instead of about 46.
  - Surface blank: bins at exactly `sfc_blank` are blanked too (`Z <= sfc_blank`, was `<`).
  - Depth limit: data deeper than `depth_max` is kept (still with a warning); it was removed. The inverse
    already solves down to the deepest measurement; the output profile still stops at `depth_max`.
  - Inverse time grid: shifted by the median ensemble offset (was the mean), and it includes the end of
    the time limits when that lies on the grid (MATLAB's `a:dt:b`, `ADCPUtils.colon`).
  - Vertical inverse: ocean W is pulled toward the glider's dp/dt (`glider.W0`, now computed) minus the
    flight model's vertical speed (MATLAB's `W_VERT_VEL` 0.5 constraint), and its smoothness rows take
    GitHub MATLAB's weights. Vertical velocities change by up to a few cm/s.
  - Both inverse solves are direct, as MATLAB's `A\B`: a sparse LU of the least-squares augmented system
    (`ADCP._solve_direct`). lsqr (run to tolerance 1e-15) is only the fallback for a rank-deficient matrix,
    with a warning; its default tolerance (1e-8) had left errors up to ~1e-4 m/s.
- Test coverage of the standalone modules is 100% and enforced (`fail_under`).
- Documentation site built with Zensical instead of MkDocs/Material, as in basestation3:
  `mkdocs/gen_pages.py` writes the pages into `docs_build/` before the build (replacing the
  mkdocs-gen-files plugin), and `make doc` / `make doc-serve` run it, then `zensical build` / `serve`.
  The docs tools are a new `docs` extra.
- The basestation extension (`BaseADCP.py`) declares its netCDF variables as basestation3's `NcVarMeta`
  instead of tuples. This needs a basestation3 that has `NcVarMeta.py`: update basestation3 first, or both
  together.

### Added

- Per-dive plots, after ad2cp_matlab's `ad2cp_matlab_plot_dive_results.m`: `SGADCPPlot.py --dives 100:105,110`
  draws, for each dive, the velocity against dive time (`<file>_dive<NNNN>_velocity_time`), against depth
  (`_velocity_depth`) and the track over ground (`_track`), from SGADCP's mission file (new module
  `ADCPDivePlots`). A mission file from before this change gets a message to reprocess it with SGADCP. The
  basestation's plots are unchanged.
- The mission files from both paths gain what those plots need:
  - each glider point's dive (`ad2cp_inv_glider_dive`) and the flight model at the glider
    (`ad2cp_inv_glider_uttw_model`/`_vttw_model`/`_wttw_model`);
  - the GPS fixes the inverse used (`ad2cp_inv_gps_dive`, `_time`, `_latitude`, `_longitude`, `_x`, `_y`, on
    `ad2cp_inv_gps_point`);
  - the GPS constraints, one per window between fixes (`ad2cp_inv_constraint_dive`, `_time_start`,
    `_time_end`, `_u`, `_v`, `_dac`, on `ad2cp_inv_constraint`).
  In the basestation's mission file, a dive file from before these gets its own dive for the glider points and no
  fixes or windows.
- `ADCP.Inverse` returns the GPS constraints (MATLAB's `variables_for_plots.gps_constraints`) in the slot that
  was always None.

- ad2cp_matlab 2026b outputs, in SGADCP's realtime and raw files and the basestation's per-dive and mission
  files: profiles of the shear (a linear fit over bins 2-8), the near-glider velocity along and across the
  glider's heading and W (bins 2-3), pitch and acoustic amplitude (`ad2cp_inv_profile_shear_x/_y/_z`, `_uh_x/_y`,
  `_w`, `_pitch`, `_amplitude`), each profile's mean heading (`ad2cp_inv_profile_mean_heading`), and the track over
  ground on the inverse's time grid (`ad2cp_inv_glider_latitude/_longitude` and `_model`, `_x/_y_total`,
  `_x/_y_ttw`, and the flight model's; `ADCP.track_over_ground`). The realtime file gets the near-glider time
  series too. The shear fit uses the bins there are when fewer than 8 (MATLAB fails).
- `ad2cp_timeseries_speed_ttw` (`-adcp-raw.nc`): the raw inverse's speed through the water at each ensemble
  (ad2cp_matlab 2025b's `timeseries_adcp.speed_ttw_solution`).
- `next_dive_gps` (adcp config `params:`): whether a dive's GPS window is closed by the next dive's GPS2 (its last
  fix before diving), which adds the surface drift after the dive. 0 - not used (as ad2cp_matlab 2024d onward,
  which Luc confirms is a bug); 1 - used when the next dive's netCDF file exists (the behaviour until now);
  2 (the default) - as 1, and BaseADCP also redoes dive N-1 when it processes dive N. In real time dive N's
  file doesn't exist yet when dive N-1 is processed, so with 1 the live results lack the fix and only a
  reprocessing adds it; 2 makes each dive's results complete one dive later. BaseADCP reports the redone
  dive N-1 back in `nc_files_created`; a basestation that reads it back (basestation3 after 3.0.9) then
  remakes that dive's per-dive plots, database rows, parquet files and `.nc.gz` too. With an older
  basestation only the mission ADCP file and its plots pick it up. Copies already sent aren't resent.
  Written to the output as `ad2cp_param_next_dive_gps`.
- `CompareToMat.py` and `tools/matlab/make_reference.m` (`make matlab-ref`): golden `.mat` files from
  ad2cp_matlab for seven fixture dives (`testdata/matlab_ref`), and tests comparing the Python processing
  with them stage by stage. MATLAB is needed only to regenerate the golden files; `make matlab-ref ONLY=...`
  regenerates just the named fixtures. The inverse stage allows 1e-9 m/s for solver rounding (two
  different direct solves); the other stages 1e-12. The fixtures span 2021-2026, up- and down-looking, from
  several groups' missions; five also hold the raw SD-card `ad2cp.dao` files and raw-stage references.
- `tools/matlab/sweep_reference.m`: runs ad2cp_matlab over many dives of a mission, writing the same stage files
  as `make matlab-ref` to a scratch directory, for hand-run comparisons beyond the fixtures (one dive's run is
  now `reference_dive.m`, shared with `make_reference.m`).
- Docs workflow: publishes the site to GitHub Pages on every push to master.
- `ADCPRaw.py`, the start of the post-mission raw processing: `read_nortek` reads a scicon `ad2cp.dao` file's
  Average ensembles as ad2cp_matlab's `Nortek_to_mat_quiet.m` does, matching it exactly on the five raw
  fixtures (`raw_nortek` stage). The scicon's copy of the instrument configuration is always cut short, so, as
  in MATLAB, it is dropped; Burst, Echo and Text records are skipped. `CompareToMat` reads MATLAB char arrays by
  their class (uint16 data stays numeric) and gives 3-D arrays in MATLAB's axis order.
- `ADCPRaw.load_raw` (with `rotate`): a dive's raw files to Earth-frame velocities, as ad2cp_matlab's
  `ad2cp_matlab_load_raw.m` and `Nortek_Rotate_LR.m` - the glider's heading, pitch and roll (turned for the
  pre-2023 backwards mount), the fixed descent/climb beam transformations by beam map (others left NaN), single
  precision as in MATLAB. It and `ADCP.CleanADCP` on the raw data match MATLAB on the five raw fixtures
  (`raw_load`, `raw_clean` stages; velocities, depths and correlations exactly).
- `SGADCP.py` processes the raw ADCP data, post-mission: `--process {realtime,raw,both}` (default realtime, as
  before) and `--adcp_raw_dir` (the root of the scicon's `sc<dive>*/ad2cp.dao` directories). The raw results go
  to `<mission>-adcp-raw.nc`: the same profile variables as `-adcp-realtime.nc` (their comments say raw data),
  plus the near-glider time series (`ad2cp_timeseries_time`, `_ux`, `_uy`, `_uz`). `--save_details` writes the
  raw processing to `p<glider><dive>_raw.hdf5`. A dive whose netCDF file has no realtime ADCP data is still
  processed from its raw data (a warning, not a skipped dive), and the realtime data isn't read for `raw`.
  `ADCPFiles.ADCPReadSGNCFGlider` reads just the glider and GPS data.
- `ADCPRaw.near_glider_timeseries`: the cleaned raw data's glider-frame velocities in the two bins nearest the
  glider (ad2cp_matlab's `timeseries_adcp`). With `ADCP.Inverse` on the cleaned raw data, the `raw_inverse`
  stage matches MATLAB on the five raw fixtures - every stage of the raw processing now does. As for the realtime
  data, the raw inverse runs only with at least three ensembles left after cleaning (MATLAB has no such check
  for the raw data).
- `ADCP.CleanADCP`: the correlation mask (bins below `Cmin` dropped from U and V) for data that carries beam
  correlations - the raw data; the realtime data has none and is unchanged.
- Settings for the raw processing: `Cmin` (default 20 percent) and the mission-long corrections `dheading`,
  `dpitch`, `droll` (degrees, default 0).

### Fixed

- `ADCPConfig.MergeDict` keeps `allow_override` when it merges nested dicts: a nested conflict raised even with
  `allow_override=True`. Its one caller uses the default, so nothing changed in practice.
- CompareToMat reports a stage only the Python produced - a raw load, clean or inverse where MATLAB stopped
  before it - as a mismatch. Before, only the stages MATLAB wrote were compared, so these counted as matching.
- BaseADCPMission keeps a dive whose data ends at its deepest point (no up cast) in the mission file, as SGADCP
  does; it dropped it. The check dated from before `ADCPUtils.bindata` handled a single point.
- Raw processing: the beam-to-glider and glider-to-Earth rotations gave a slightly different last bit on
  x86_64 than on arm64 (numpy's `einsum` sums differently by CPU), so the raw stages matched ad2cp_matlab only
  on arm64 - GitHub CI failed. They now sum the way MATLAB does, as fused multiply-adds in order, emulated
  exactly, and match on both.
- The next dive's netCDF file, opened for its GPS fix, is closed again (it was left open).
- `SGADCP.py`'s `-adcp-realtime.nc`: the east and north velocities were swapped - u (east) was written to the
  `*_vocn`/`*_vttw_*` (north) variables and v (north) to the `*_uocn`/`*_uttw_*` (east) ones, for the ocean,
  glider and model velocities - since the standalone output's first version. The basestation's output
  (`BaseADCP.py`) was right. Files made by SGADCP before this fix have u and v the other way round; so do
  SGADCPPlot's plots of them. And `--include_glider_vars` wrote the glider's time into every glider variable
  (depth, temperature, salinity, latitude, longitude).
- `ADCPUtils.interp_nm` (the down/up-cast time pairing in the inverse) now matches MATLAB's: tied depths keep
  their order in a descending sort (they were swapped - sg528 EKAMSAT_Apr24 dive 197's up cast was up to 26 s
  off), the sort covers only the finite points (it ran over all of x, misaligning rows when depths had NaNs),
  and a cast whose depths are all the same (sg196 ARCTERX_Jan25 dive 18) gets the mean time, where numpy's
  polyfit failed and the dive was lost.
- The inverse's least-squares solve (lsqr) could stop at its iteration limit before converging (sg135
  NORSE_Sep21 and several SMODE2 dives: velocities off by up to 10 m/s, with an "lsqr stopped early" warning).
  Raising the limit to 20x the unknowns wasn't enough for the raw inverse, which has more unknowns (sg180 SMODE2
  dives 66-81, condition ~2e5: the glider's through-water velocity off by up to 4 m/s after 39,000 iterations).
  The inverse is now solved directly, as MATLAB does, and these dives match ad2cp_matlab; it's also faster (the
  raw inverse of sg180 SMODE2 dive 66 in 0.3 s, from 10 s).
- One NaN in a dive's `eng_head` made the flight-model velocity NaN for the rest of the dive: the heading
  interpolation's phase unwrap spread the NaN. `ADCPUtils.unwrap` skips NaNs as MATLAB's unwrap does.
- A dive that cleaning leaves with fewer than three ADCP ensembles (e.g. corrupt realtime velocities, all over
  `UMAX`) skips the inverse with a warning, as ad2cp_matlab does (`ADCP.enough_for_inverse`). SGADCP logged a
  traceback for it, the basestation extension checked only for none left, and CompareToMat failed.
- The sound-speed correction in CleanADCP was a no-op: the ADCP's own sound speed was overwritten with the
  glider's before the ratio was taken, so velocities were never rescaled.
- A scalar NaN is written to netCDF as the variable's FillValue (`CreateNCVar`); the NaN check never matched.
- The basestation programs BaseParquet, WholeMissionModel and CTDAdjustment, run on their own, now get the
  `adcp_var_meta_file` option (in both BaseADCP and BaseADCPMission). Without it the extension's
  `init_extension` logged a traceback and the `ad2cp_inv_glider_*` variables had no metadata, so BaseParquet
  skipped them and left their parquet files out of date.
- Optional attributes not set in `var_meta.yml` are no longer handed to the basestation as None, which netCDF4
  can't write (`ad2cp_inv_glider_wttw` has no `standard_name`).

### Removed

- `ADCPUtils.intnan`, no longer used.

## [0.0.2] - 2026-07-23

### Added

- Support for reading "logdev" ADCP files (`cp_*` variable prefix), in
  addition to the existing `ad2cp_*` real-time files.
- Support for the ADCP `coordinateSystem` variable: ENU and XYZ instrument
  coordinate systems are now handled explicitly in the earth/instrument
  frame transform, and beam-coordinate data is rejected with a clear error
  instead of being silently mishandled.
- Optional-variable handling in the netCDF name-mapping table, so files
  missing non-essential variables (e.g. `coordinateSystem`) no longer fail
  to load.

### Changed

- Switched command-line path arguments from a custom `FullPathAction` to
  `FullPathlibAction`, returning `pathlib.Path` objects instead of strings,
  in line with the project's `pathlib`-first conventions.
- Updated type hints and fixed a plotting function signature in
  `DiveOcean.py` and `MissionOcean.py`.

### Fixed

- Satisfied ruff lint checks on the new ADCP file-loading code.

## [0.0.1] - 2026-05-09

Initial release. This version ports the MATLAB ADCP inversion processing
(originally authored by Luc Rainville) to Python and integrates it with the
Seaglider basestation3 pipeline.

### Added

- Core ADCP inversion processing: earth/instrument frame conversion, sparse
  least-squares inversion (`bindata_AS`, `interp_nm`), and profile gridding,
  ported from the MATLAB reference implementation and validated against it.
- Real-time ADCP data processing from data uploaded over the Iridium
  satellite link.
- Stand-alone processing of the complete ADCP dataset recovered from the
  Seaglider's scicon (`SGADCP.py`).
- Downward-looking ADCP support, in addition to the upward-looking case.
- Basestation3 extensions:
  - `BaseADCP.py` — per-dive processing, invoked via the `[postnetcdf]`
    extension hook.
  - `BaseADCPMission.py` — whole-mission netCDF file generation, invoked via
    the `[missionearly]` extension hook.
- Output products:
  - Ocean and glider velocity timeseries and gridded profile variables
    written into the Seaglider per-dive netCDF file (see the Output columns
    tables in `ReadMe.md`).
  - Whole-mission timeseries and gridded netCDF files for stand-alone runs.
- Plotting:
  - `DiveOcean.py` — per-dive ocean velocity vs. depth plots, with isopycnal
    overlays and configurable colormap ranges.
  - `SGADCPPlot.py` — stand-alone plotting driver.
  - `MissionOcean.py` — whole-mission ocean velocity section plots, driven
    by `sections.yml`.
  - Experimental 3D ocean velocity plot (behind a feature switch).
- Configuration:
  - `var_meta.yml` for netCDF variable metadata, validated with pydantic
    models.
  - ADCP processing configuration file, with documentation.
  - Support for ADCP pressure sensor option, `MAX_TILT`, `WMAX_error`, and
    `UMAX` as configurable parameters.
  - `--debug_pdb` command-line option for interactive debugging.
- Test suite (pytest) and CI pipeline (ruff, mypy, GitHub Actions) covering
  `SGADCP.py` and supporting modules.
- Documentation: installation and usage instructions in `ReadMe.md`, sample
  `sections.yml`, and the "Seaglider ADCP Processing" reference paper
  (Rainville et al. 2024) under `docs/`.

### Known limitations

- Only real-time data processing is supported when run as part of the
  basestation3 pipeline; the stand-alone path does not yet save all output
  products for the full ADCP dataset.
- Downward-looking ADCP processing is not yet fully correct; a fix is in
  progress.
