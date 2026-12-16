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
KNOWN_DIFFERENCES: dict[tuple[str, str], str] = {}


@functools.cache
def _compare(fixture: str) -> dict[str, list[CompareToMat.Mismatch]]:
    return CompareToMat.compare_fixture(fixture)


def test_every_fixture_has_a_reference():
    assert len(FIXTURES) == 8


# Every fixture has the realtime stages and processing; the raw ones only those with raw files
STAGE_CASES = [
    (fixture, stage)
    for fixture in FIXTURES
    for stage in CompareToMat.STAGES
    if stage in (*CompareToMat.REALTIME_STAGES, CompareToMat.PROCESSING_STAGE)
    or (CompareToMat.REF_DIR / f"{fixture}_{stage}.mat").exists()
]


def test_the_raw_fixtures_have_raw_references():
    raw = sorted(f for f, s in STAGE_CASES if s == "raw_nortek")
    assert raw == [
        "sg171_RIOT_18Mar26_d0031",
        "sg219_SMODE1_d0275",
        "sg265_Shilshole_Jul24_d0005",
        "sg526_NORSE_Sep21_d0042",
        "sg528_EKAMSAT_Apr24_d0160",
    ]


@pytest.mark.parametrize(("fixture", "stage"), STAGE_CASES)
def test_stage_matches_matlab(fixture: str, stage: str, request: pytest.FixtureRequest):
    if (fixture, stage) in KNOWN_DIFFERENCES:
        request.applymarker(pytest.mark.xfail(reason=KNOWN_DIFFERENCES[fixture, stage], strict=True))
    report = _compare(fixture)
    assert stage in report, f"no {stage} reference for {fixture}"
    mismatches = report[stage]
    assert not mismatches, "\n".join(str(m) for m in mismatches)
