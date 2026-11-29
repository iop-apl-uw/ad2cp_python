#! /usr/bin/env python
# -*- python-fmt -*-
## Copyright (c) 2023, 2024, 2026  University of Washington.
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

"""ADCPLog.py - Logging infrastructure.

Designed to be a subeset of the logging support in the Seaglider Basestation
"""

import argparse
import collections
import inspect
import logging
import os
import sys
import traceback
from pathlib import Path

_stack_options = ["caller", "caller", "caller", "caller", "exc"]  # default

if "BaseLog" in sys.modules:
    raise SystemError("Internal error - ADCPLog should not be included")


class ADCPLogger:
    """ADCPLog: for use by all basestation code and utilities."""

    self: ADCPLogger | None = None  # the global instance
    is_initialized = False
    opts: argparse.Namespace | None = None  # whatever starting options
    log: logging.Logger | None = None  # the logger
    # Turns out that calling the logging calls is expensive
    # it always generates its own line info for a logging record before
    # finally handing it off to each handler
    # But we know what we want so record locallyand use to short-circuit these calls

    # warnings, errors, and criticals are always enabled
    # -v turns on log_info, ---debug turns on log_debug
    debug_enabled = info_enabled = False
    debug_loc, info_loc, warning_loc, error_loc, critical_loc = _stack_options

    def __init__(self, opts: argparse.Namespace | None, include_time: bool = False) -> None:
        """Initializes a logging.Logger object, according to options (opts).

        Args:
            opts: Command line options (``adcp_log``, ``debug``, ``verbose``); None for console-only defaults.
            include_time: Prefix each log line with a timestamp.
        """
        if not ADCPLogger.is_initialized:
            ADCPLogger.self = self
            ADCPLogger.opts = opts

            calling_module = Path(inspect.stack()[1].filename).stem

            # create logger
            ADCPLogger.log = logging.getLogger(calling_module)
            ADCPLogger.log.setLevel(logging.DEBUG)

            # create a file handler if log filename is specified in opts
            if opts is not None and opts.adcp_log is not None and opts.adcp_log != "":
                fh = logging.FileHandler(opts.adcp_log)
                # fh.setLevel(logging.NOTSET) # messages of all levels will be recorded
                self.setHandler(fh, opts, include_time)

            # always create a console handler
            sh = logging.StreamHandler()
            self.setHandler(sh, opts, include_time)

            # Catch warning, error and critical

            ADCPLogger.is_initialized = True
            log_info(f"Process id = {os.getpid():d}")  # report our process id

    def setHandler(self, handle: logging.Handler, opts: argparse.Namespace | None, include_time: bool) -> None:
        """Set a logging handle.

        Args:
            handle: The handler to format and attach to the logger.
            opts: Command line options (``debug``, ``verbose``) setting the levels; None leaves the defaults.
            include_time: Prefix each log line with a timestamp.

        Raises:
            RuntimeError: ``ADCPLogger.log`` is not set (called outside ``__init__``, before any logger was created).
        """
        if include_time:
            formatter = logging.Formatter("%(asctime)s: %(levelname)s: %(message)s", "%H:%M:%S %d %b %Y %Z")
        else:
            # Remove timestamps for easier log comparison and reading
            formatter = logging.Formatter("%(levelname)s: %(message)s")

        if opts is not None:
            if opts.debug:
                ADCPLogger.debug_enabled = True
                ADCPLogger.info_enabled = True
                handle.setLevel(logging.DEBUG)
            elif opts.verbose:
                ADCPLogger.info_enabled = True
                handle.setLevel(logging.INFO)
            else:
                handle.setLevel(logging.WARNING)

        else:
            handle.setLevel(logging.WARNING)

        handle.setFormatter(formatter)
        if ADCPLogger.log is None:
            raise RuntimeError("ADCPLogger.log is not set - ADCPLogger() was not created")
        ADCPLogger.log.addHandler(handle)

        logging.captureWarnings(True)
        warnings_logger = logging.getLogger("py.warnings")
        warnings_logger.addHandler(handle)

    def getLogger(self) -> logging.Logger:
        """Access function to the log (static member).

        Returns:
            The shared ``ADCPLogger.log`` logger instance.

        Raises:
            RuntimeError: ``ADCPLogger.log`` is not set (no ADCPLogger was created).
        """
        if not ADCPLogger.is_initialized:
            # error condition
            pass

        if ADCPLogger.log is None:
            raise RuntimeError("ADCPLogger.log is not set - ADCPLogger() was not created")
        return ADCPLogger.log


def __log_caller_info(s: object, loc: str | None) -> str:
    """Adds stack or module/line number info for the log caller to a given string.

    Args:
        s: String to be logged.
        loc: Location info to add: ``"caller"``/``"parent"`` for module(line), ``"exc"``
            for the current exception traceback, ``"stack"`` for the full call stack,
            or None for no location info.

    Returns:
        ``s``, with possible location information appended.
    """
    s = str(s)
    if loc:
        try:
            # skip our local callers
            offset = 3
            # __log_caller_info(); log_XXXX; <caller>
            if loc in ["caller", "parent"]:
                if loc == "parent":  # A utlity routine
                    offset = offset + 1
                frame = traceback.extract_stack(None, offset)[0]
                module, lineno, function, _ = frame
                module = Path(module).name  # lose extension
                s = f"{module}({lineno:d}): {s}"
            elif loc == "exc":
                # traceback.format_exc() returns the literal string "NoneType: None\n"
                # (not an empty string) when there's no active exception
                if sys.exc_info()[0] is not None:
                    exc = traceback.format_exc()
                    s = f"{s}:\n{exc}"
            elif loc == "stack":
                # frame_num = 0
                prefix = ">"
                stack = ""
                frames = traceback.extract_stack()
                # normally from bottom to top; reverse this so most recent call first
                frames.reverse()
                for frame in frames[offset - 1 : -1]:  # drop our callers
                    module, lineno, function, _ = frame  # avoid the source code text
                    module = Path(module).name  # lose extension
                    stack = f"{stack}\n{prefix} {module}({lineno:d}) {function}()"
                    prefix = " "
                s = f"{s}:{stack}"
            else:  # unknown location request
                s = f"({loc}?): {s}"
        except Exception:
            pass
    return s


def log_critical(s: object, loc: str | None = ADCPLogger.critical_loc, alert: str | None = None) -> None:
    """Reports a string to baselog as a CRITICAL error.

    Args:
        s: String (or object convertible to one) to log.
        loc: Location info to prepend/append; see ``__log_caller_info``.
        alert: Unused; accepted for interface consistency with the other log_* functions.
    """
    s = __log_caller_info(s, loc)
    if ADCPLogger.log:
        ADCPLogger.log.critical(s)
    else:
        sys.stderr.write(f"CRITICAL: {s}\n")


log_error_max_count: collections.defaultdict[str, int] = collections.defaultdict(int)


def log_error(
    s: object, loc: str | None = ADCPLogger.error_loc, alert: str | None = None, max_count: int | None = None
) -> None:
    """Reports a string to baselog as an ERROR.

    Args:
        s: String (or object convertible to one) to log.
        loc: Location info to prepend/append; see ``__log_caller_info``.
        alert: Unused; accepted for interface consistency with the other log_* functions.
        max_count: If set, suppresses this message (by its prefix before the first
            ``:``) once it has been logged more than ``max_count`` times.
    """
    s = __log_caller_info(s, loc)

    if max_count:
        k = s.split(":")[0]
        log_error_max_count[k] += 1
        if log_error_max_count[k] == max_count:
            s += " (Max message count exceeded)"
        elif log_error_max_count[k] > max_count:
            return

    if ADCPLogger.log:
        ADCPLogger.log.error(s)
    else:
        sys.stderr.write(f"ERROR: {s}\n")


log_warning_max_count: collections.defaultdict[str, int] = collections.defaultdict(int)


def log_warning(
    s: object, loc: str | None = ADCPLogger.warning_loc, alert: str | None = None, max_count: int | None = None
) -> None:
    """Reports a string to baselog as a WARNING.

    Args:
        s: String (or object convertible to one) to log.
        loc: Location info to prepend/append; see ``__log_caller_info``.
        alert: Unused; accepted for interface consistency with the other log_* functions.
        max_count: If set, suppresses this message once it has been issued more than
            ``abs(max_count)`` times. If positive, counted by message prefix (module
            name and line number) alone; if negative, counted by prefix plus the full message.
    """
    s = __log_caller_info(s, loc)

    if max_count:
        k = s.split(":")[0]
        if max_count < 0:
            k = f"{k}:{s}"
        log_warning_max_count[k] += 1
        if log_warning_max_count[k] == abs(max_count):
            s += " (Max message count exceeded)"
        elif log_warning_max_count[k] > abs(max_count):
            return

    if ADCPLogger.log:
        ADCPLogger.log.warning(s)
    else:
        sys.stderr.write(f"WARNING: {s}\n")


log_info_max_count: collections.defaultdict[str, int] = collections.defaultdict(int)


def log_info(
    s: object, loc: str | None = ADCPLogger.info_loc, alert: str | None = None, max_count: int | None = None
) -> None:
    """Reports a string to baselog as INFO.

    Args:
        s: String (or object convertible to one) to log.
        loc: Location info to prepend/append; see ``__log_caller_info``.
        alert: Unused; accepted for interface consistency with the other log_* functions.
        max_count: If set, suppresses this message (by its prefix before the first
            ``:``) once it has been logged more than ``max_count`` times.
    """
    if not ADCPLogger.info_enabled:
        return
    s = __log_caller_info(s, loc)

    if max_count:
        k = s.split(":")[0]
        log_info_max_count[k] += 1
        if log_info_max_count[k] == max_count:
            s += " (Max message count exceeded)"
        elif log_info_max_count[k] > max_count:
            return

    if ADCPLogger.log:
        ADCPLogger.log.info(s)
    else:
        sys.stderr.write(f"INFO: {s}\n")


log_debug_max_count: collections.defaultdict[str, int] = collections.defaultdict(int)


def log_debug(
    s: object, loc: str | None = ADCPLogger.debug_loc, alert: str | None = None, max_count: int | None = None
) -> None:
    """Reports a string to baselog as DEBUG info.

    Args:
        s: String (or object convertible to one) to log.
        loc: Location info to prepend/append; see ``__log_caller_info``.
        alert: Unused; accepted for interface consistency with the other log_* functions.
        max_count: If set, suppresses this message (by its prefix before the first
            ``:``) once it has been logged more than ``max_count`` times.
    """
    if not ADCPLogger.debug_enabled:
        return
    s = __log_caller_info(s, loc)

    if max_count:
        k = s.split(":")[0]
        log_debug_max_count[k] += 1
        if log_debug_max_count[k] == max_count:
            s += " (Max message count exceeded)"
        elif log_debug_max_count[k] > max_count:
            return

    if ADCPLogger.log:
        ADCPLogger.log.debug(s)
    else:
        sys.stderr.write(f"DEBUG: {s}\n")
