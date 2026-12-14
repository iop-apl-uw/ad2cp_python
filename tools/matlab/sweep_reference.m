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

function sweep_reference(ad2cp_matlab_dir, in_dir, out_dir, sg, mission, dives, up_looking, max_z)
% sweep_reference - runs ad2cp_matlab over many dives of one mission, for a hand-run comparison sweep
%
%   sweep_reference(ad2cp_matlab_dir, in_dir, out_dir, sg, mission, dives, up_looking, max_z)
%
%   ad2cp_matlab_dir - checkout of iop-apl-uw/ad2cp_matlab
%   in_dir           - absolute path of the mission's p<sg><dive>.nc files (raw stages too, if it holds
%                      sc<dive>*/ad2cp.dao)
%   out_dir          - where <label>_<stage>.mat are written, as make_reference does - a scratch directory,
%                      not testdata
%   sg, mission      - glider and mission name, for the labels
%   dives            - the dives to run
%   up_looking       - 1 up-looking, 0 down-looking
%   max_z            - the mission's depth_max
%
% A dive whose processing fails gets <label>_error.txt (the MATLAB error) instead, and the sweep goes on.
% Compare with CompareToMat.compare_fixture(label, ref_dir=out_dir, testdata_dir=Path("/")).

addpath(fullfile(ad2cp_matlab_dir, 'utils'));
commit = reference_commit(ad2cp_matlab_dir);
if ~exist(out_dir, 'dir')
  mkdir(out_dir);
end
for dive = dives(:)'
  label = sprintf('sg%03d_%s_d%04d', sg, mission, dive);
  if ~exist(fullfile(in_dir, sprintf('p%03d%04d.nc', sg, dive)), 'file')
    continue
  end
  try
    reference_dive({sg, mission, dive, in_dir, up_looking, max_z}, '', out_dir, commit);
  catch err
    fid = fopen(fullfile(out_dir, [label, '_error.txt']), 'w');
    fprintf(fid, '%s\n', getReport(err, 'extended', 'hyperlinks', 'off'));
    fclose(fid);
    fprintf('  FAILED: %s\n', err.message);
  end
end
end
