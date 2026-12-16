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

commit = reference_commit(ad2cp_matlab_dir);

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
  197, 'RIOT_Aug26',          7, 'xyz_frame',               1, 1000 % realtime in glider (XYZ) coordinates, 2026b
};
% Not 2019 dives (NISKINe_May19): their netCDF has no ad2cp_cellSize/blanking, and ad2cp_matlab_files' "in 2019"
% fallback reads adcp_raw, which it never loads - it fails in every ad2cp_matlab version. The Python loader
% needs cellSize too, and skips them.
% Nor cp_* dives (sg248 NORSE_Jun23 dive 89, sg284 2026): ad2cp_matlab reads only ad2cp_* variables, and cp_*
% files carry no cellSize/blanking, so the Python loader skips them as well.

for f = 1:size(fixtures, 1)
  label = sprintf('sg%03d_%s_d%04d', fixtures{f, 1}, fixtures{f, 2}, fixtures{f, 3});
  if nargin < 3 || any(strcmp(label, cellstr(only)))
    reference_dive(fixtures(f, :), testdata_dir, out_dir, commit);
  end
end
end
