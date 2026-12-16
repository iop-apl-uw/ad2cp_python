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

import argparse
import pathlib

import pytest

import ADCPOpts


def _parser(nargs: str | None = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", action=ADCPOpts.FullPathlibAction, nargs=nargs, default="")
    return ap


def test_full_pathlib_action_empty_string_stays_empty():
    assert _parser().parse_args(["--path", ""]).path == ""


def test_full_pathlib_action_single_path_made_absolute():
    assert _parser().parse_args(["--path", "~/x"]).path == pathlib.Path("~/x").expanduser().absolute()


def test_full_pathlib_action_list_of_paths(tmp_path: pathlib.Path):
    paths = _parser(nargs="+").parse_args(["--path", "a", str(tmp_path)]).path
    assert paths == [pathlib.Path("a").absolute(), tmp_path]


def test_adcp_options_unknown_calling_module_returns_none(capsys: pytest.CaptureFixture[str]):
    assert ADCPOpts.ADCPOptions("test", "NotAModule", []) is None
    assert "Unknown calling_module NotAModule" in capsys.readouterr().err


def test_dive_list_numbers_and_ranges():
    assert ADCPOpts.dive_list("100:102, 110") == [100, 101, 102, 110]
    assert ADCPOpts.dive_list("5") == [5]


@pytest.mark.parametrize("text", ["a", "1:b", "1;2"])
def test_dive_list_rejects_what_is_not_a_dive(text: str):
    with pytest.raises(argparse.ArgumentTypeError, match="not a dive number"):
        ADCPOpts.dive_list(text)
