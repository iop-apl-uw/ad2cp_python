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
## THIS SOFTWARE IS PROVIDED BY THE UNIVERSITY OF WASHINGTON AND CONTRIBUTORS "AS
## IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
## IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
## DISCLAIMED. IN NO EVENT SHALL THE UNIVERSITY OF WASHINGTON OR CONTRIBUTORS BE
## LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
## CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
## GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
## HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
## LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
## OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""The Python processing, stage by stage, against the MATLAB reference (testdata/matlab_ref, make matlab-ref)."""

import functools

import pytest

import CompareToMat

FIXTURES = CompareToMat.list_fixtures()

# Fixture stages known to differ from the reference, and why. Strict xfails: a fix that makes one match fails
# its test until it comes off this list.
_INVERSE = "the lsqr stopping tolerance (MATLAB solves directly) - see the plan"
KNOWN_DIFFERENCES = {
    **{(fixture, "realtime_inverse"): _INVERSE for fixture in FIXTURES},
}


@functools.cache
def _compare(fixture: str) -> dict[str, list[CompareToMat.Mismatch]]:
    return CompareToMat.compare_fixture(fixture)


def test_every_fixture_has_a_reference():
    assert len(FIXTURES) == 3


@pytest.mark.parametrize("stage", CompareToMat.REALTIME_STAGES)
@pytest.mark.parametrize("fixture", FIXTURES)
def test_stage_matches_matlab(fixture: str, stage: str, request: pytest.FixtureRequest):
    if (fixture, stage) in KNOWN_DIFFERENCES:
        request.applymarker(pytest.mark.xfail(reason=KNOWN_DIFFERENCES[fixture, stage], strict=True))
    report = _compare(fixture)
    assert stage in report, f"no {stage} reference for {fixture}"
    mismatches = report[stage]
    assert not mismatches, "\n".join(str(m) for m in mismatches)


@pytest.mark.parametrize("fixture", FIXTURES)
def test_inverse_time_grid_matches_matlab(fixture: str):
    # The regular time grid (end point, median ensemble offset) matches even while the rest of the inverse differs
    mismatches = [m for m in _compare(fixture)["realtime_inverse"] if m.name == "variables_for_plots.D.time"]
    assert not mismatches, "\n".join(str(m) for m in mismatches)


_VERTICAL = ("variables_for_plots.D.Wttw_solution", "variables_for_plots.D.Wocn_solution", "ad2cp_inv.profile_wocn")


@pytest.mark.parametrize("fixture", FIXTURES)
def test_inverse_vertical_velocity_close_to_matlab(fixture: str):
    # With MATLAB's W-toward-glider-dp/dt constraint, the vertical solution is left with only the solver's
    # tolerance (it was off by up to 0.036 m/s without it)
    worst = {m.name: m.max_abs for m in _compare(fixture)["realtime_inverse"] if m.name in _VERTICAL}
    assert all(diff < 1e-4 for diff in worst.values()), worst
