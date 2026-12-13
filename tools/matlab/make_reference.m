% Copyright (c) 2026  University of Washington.
%
% Redistribution and use in source and binary forms, with or without
% modification, are permitted provided that the following conditions are met:
%
% 1. Redistributions of source code must retain the above copyright notice, this
%    list of conditions and the following disclaimer.
%
% 2. Redistributions in binary form must reproduce the above copyright notice,
%    this list of conditions and the following disclaimer in the documentation
%    and/or other materials provided with the distribution.
%
% 3. Neither the name of the University of Washington nor the names of its
%    contributors may be used to endorse or promote products derived from this
%    software without specific prior written permission.
%
% THIS SOFTWARE IS PROVIDED BY THE UNIVERSITY OF WASHINGTON AND CONTRIBUTORS "AS
% IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
% IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
% DISCLAIMED. IN NO EVENT SHALL THE UNIVERSITY OF WASHINGTON OR CONTRIBUTORS BE
% LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
% CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
% GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
% HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
% LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
% OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

function make_reference(ad2cp_matlab_dir, testdata_dir, only)
% make_reference - writes the ad2cp_matlab reference outputs the Python port is tested against
%
% Runs the reference MATLAB processing (ad2cp_matlab, unmodified) on each fixture dive and saves the
% output of every stage, so tests/test_matlab_reference.py can compare the Python stage by stage
% without MATLAB. The steps follow utils/ad2cp_matlab_processing.m exactly; only the saves are added.
%
%   make_reference(ad2cp_matlab_dir, testdata_dir)
%   make_reference(ad2cp_matlab_dir, testdata_dir, only)
%
%   ad2cp_matlab_dir - checkout of iop-apl-uw/ad2cp_matlab (its commit is recorded in every file)
%   testdata_dir     - adcp/testdata: fixture inputs are read from here, the results written to
%                      <testdata_dir>/matlab_ref/<fixture>_<stage>.mat (v7.3, read by CompareToMat.read_matlab)
%   only             - optional: run only these fixtures (labels, e.g. {'sg219_SMODE1_d0275'}), leaving the
%                      other reference files as they are
%
% Stages (realtime, then raw when the fixture has scicon data):
%   realtime_files   - glider, gps, adcp_realtime as ad2cp_matlab_files returns them
%   realtime_clean   - adcp_realtime after ad2cp_matlab_clean_adcp, and the per-dive param
%   realtime_inverse - ad2cp_inv, variables_for_plots, param after ad2cp_matlab_inverse
%   raw_nortek       - each ad2cp.dao file as Nortek_to_mat_quiet decodes it (N_<k>_<chunk>)
%   raw_load         - adcp_raw from ad2cp_matlab_load_raw
%   raw_clean        - adcp_raw after ad2cp_matlab_clean_adcp
%   raw_inverse      - ad2cp_inv, variables_for_plots, timeseries_adcp
%
% Every file also holds ref_info (fixture, ad2cp_matlab commit, MATLAB version) and the fixture's
% param and weights before processing, so the Python side runs with the same settings.
%
% Run by "make matlab-ref" in adcp/, by hand, when the reference or the fixtures change.

addpath(fullfile(ad2cp_matlab_dir, 'utils'));

[status, commit] = system(sprintf('git -C "%s" rev-parse HEAD', ad2cp_matlab_dir));
if status ~= 0
  error('make_reference:commit', 'Cannot get the ad2cp_matlab commit: %s', commit);
end
commit = strtrim(commit);
[status, dirty] = system(sprintf('git -C "%s" status --porcelain -- utils', ad2cp_matlab_dir));
if status == 0 && ~isempty(strtrim(dirty))
  commit = [commit, '-dirty'];
end

out_dir = fullfile(testdata_dir, 'matlab_ref');
if ~exist(out_dir, 'dir')
  mkdir(out_dir);
end

% sg, mission, dive, input directory (under testdata_dir), up-looking, max_z (the mission's depth_max)
fixtures = {
  219, 'SMODE1',            275, 'sg219_SMODE1',            1, 1000
  265, 'Shilshole_Jul24',     5, 'downward',                0, 1000
  258, 'Shilshole_05Apr25',   2, 'sg258_Shilshole_05Apr25', 1, 1000
  526, 'NORSE_Sep21',        42, 'sg526_NORSE_Sep21',       1, 1000 % the oldest MATLAB can load (below)
  528, 'EKAMSAT_Apr24',     160, 'sg528_EKAMSAT_Apr24',     1, 1000
  171, 'RIOT_18Mar26',       31, 'sg171_RIOT_18Mar26',      1, 1000
  265, 'M03JAN2026',        108, 'sg265_M03JAN2026',        0, 1025 % sg265_adcp.yml
};
% Not 2019 dives (NISKINe_May19): their netCDF has no ad2cp_cellSize/blanking, and ad2cp_matlab_files' "in 2019"
% fallback reads adcp_raw, which it never loads - it fails in every ad2cp_matlab version. The Python loader
% needs cellSize too, and skips them.
% Nor cp_* dives (sg248 NORSE_Jun23 dive 89, sg284 2026): ad2cp_matlab reads only ad2cp_* variables, and cp_*
% files carry no cellSize/blanking, so the Python loader skips them as well.

for f = 1:size(fixtures, 1)
  label = sprintf('sg%03d_%s_d%04d', fixtures{f, 1}, fixtures{f, 2}, fixtures{f, 3});
  if nargin < 3 || any(strcmp(label, cellstr(only)))
    run_fixture(fixtures(f, :), testdata_dir, out_dir, commit);
  end
end
end


function run_fixture(fixture, testdata_dir, out_dir, commit)
[sg, mission, dive, in_dir, up_looking, max_z] = fixture{:};
label = sprintf('sg%03d_%s_d%04d', sg, mission, dive);
fprintf('%s\n', label);

% As SEAGLIDER_ADCP_PROCESSING.m sets up a run
ad2cp_matlab_config; % param, weights
param.sg = sg;
param.MISSION = mission;
param.UP_LOOKING = up_looking;
param.dir_profiles = [fullfile(testdata_dir, in_dir), filesep];
param.dir_data_adcp = [fullfile(testdata_dir, in_dir), filesep];
param.max_z = max_z;
param.process_realtime_raw = [1 1];

ref_info.fixture = label;
ref_info.ad2cp_matlab_commit = commit;
ref_info.matlab_version = version;
ref_info.input_dir = in_dir;
param_in = param;
weights_in = weights;
save_stage = @(stage, vars) save_vars(fullfile(out_dir, [label, '_', stage, '.mat']), vars, ...
                                      ref_info, param_in, weights_in);

%% From here on, ad2cp_matlab_processing.m with the saves added

[glider, gps, adcp_realtime] = ad2cp_matlab_files(dive, param);
if ~isfield(glider, 'ctd_time')
  error('make_reference:ctd', '%s has no CTD data', label);
end
save_stage('realtime_files', struct('glider', glider, 'gps', gps, 'adcp_realtime', adcp_realtime));

glider.gps = gps;
if ~isempty(adcp_realtime)
  adcp_realtime = ad2cp_matlab_clean_adcp(adcp_realtime, glider, param);
end
if ~isempty(adcp_realtime) && size(adcp_realtime.U, 2) == 0
  adcp_realtime = [];
end

param.Mag_Dec = glider.magnetic_variation;
param.time_limits = [min(gps.time) max(gps.time)];
param.lat0 = mean(glider.log_gps_lat);
param.dive = dive;
if ~isempty(adcp_realtime)
  save_stage('realtime_clean', struct('adcp_realtime', adcp_realtime, 'param', param));
end

% Raw: load and clean (the processing does both before either inverse)
adcp_raw = [];
fn_a = {};
if exist(param.dir_data_adcp, 'dir')
  fn_a = expand_wildcard(sprintf([param.dir_data_adcp, 'sc%04d*/ad2cp.dao'], mod(dive, 1e4)));
end
if ~isempty(fn_a)
  nortek = struct();
  for k = 1:length(fn_a)
    N = Nortek_to_mat_quiet(fn_a{k});
    if ~iscell(N)
      N = {N};
    end
    for c = 1:length(N)
      nortek.(sprintf('N_%d_%d', k, c)) = N{c};
    end
  end
  % File names relative to testdata (sc<dive><x>/ad2cp.dao), not this machine's paths
  rel = cell(size(fn_a));
  for k = 1:length(fn_a)
    [sc_dir, name, ext] = fileparts(fn_a{k});
    [~, sc_name] = fileparts(sc_dir);
    rel{k} = [in_dir, '/', sc_name, '/', name, ext];
  end
  nortek.files = strjoin(rel, ';');
  save_stage('raw_nortek', nortek);

  adcp_raw = ad2cp_matlab_load_raw(fn_a, param, glider);
  if isempty(adcp_raw.U)
    adcp_raw = [];
  else
    save_stage('raw_load', struct('adcp_raw', adcp_raw));
    adcp_raw = ad2cp_matlab_clean_adcp(adcp_raw, glider, param);
  end
end
if ~isempty(adcp_raw) && size(adcp_raw.U, 2) == 0
  adcp_raw = [];
end
if ~isempty(adcp_raw)
  save_stage('raw_clean', struct('adcp_raw', adcp_raw));
end

if ~isempty(adcp_realtime) && size(adcp_realtime.U, 2) > 2
  [ad2cp_inv, param, variables_for_plots] = ad2cp_matlab_inverse(adcp_realtime, gps, glider, weights, param);
  save_stage('realtime_inverse', struct('ad2cp_inv', ad2cp_inv, 'variables_for_plots', variables_for_plots, ...
                                        'param', param));
end

if ~isempty(adcp_raw)
  [ad2cp_inv, param, variables_for_plots] = ad2cp_matlab_inverse(adcp_raw, gps, glider, weights, param);
  iz = 1:2;
  timeseries_adcp.time = adcp_raw.time;
  timeseries_adcp.Ux = mean(adcp_raw.Ux(iz, :), 1, 'omitnan');
  timeseries_adcp.Uy = mean(adcp_raw.Uy(iz, :), 1, 'omitnan');
  timeseries_adcp.Uz = mean(adcp_raw.Uz(iz, :), 1, 'omitnan');
  save_stage('raw_inverse', struct('ad2cp_inv', ad2cp_inv, 'variables_for_plots', variables_for_plots, ...
                                   'timeseries_adcp', timeseries_adcp, 'param', param));
end
end


function save_vars(filename, vars, ref_info, param_in, weights_in)
% Saves each field of vars as its own variable, with the run's provenance and settings.
% The input directories are stored relative to testdata (as ref_info.input_dir), not as this machine's paths.
names = fieldnames(vars);
for n = 1:length(names)
  if strcmp(names{n}, 'param')
    vars.param = relative_dirs(vars.param, ref_info.input_dir);
  end
end
param_in = relative_dirs(param_in, ref_info.input_dir);
vars.ref_info = ref_info;
vars.param_in = param_in;
vars.weights_in = weights_in;
save(filename, '-struct', 'vars', '-v7.3');
fprintf('  wrote %s\n', filename);
end


function param = relative_dirs(param, input_dir)
% Replaces the absolute input directories with the fixture's directory under testdata
for name = {'dir_profiles', 'dir_data_adcp'}
  if isfield(param, name{1})
    param.(name{1}) = [input_dir, '/'];
  end
end
end
