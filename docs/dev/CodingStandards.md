# Coding Standards

adcp targets Python 3.14 and follows the same standards as the Seaglider basestation (basestation3), whose
venv runs adcp's basestation extensions. New and changed code follows the rules below; `ruff`, `ty` and
`pydoclint` enforce most of them.

## Checking your changes

| Command          | What it checks                                                                 |
|------------------|--------------------------------------------------------------------------------|
| `make rufflint`  | ruff: style, imports, annotations (ANN), Google docstrings (D), pathlib (PTH)  |
| `make rufffmt`   | sorts imports and formats the code (`ruff format`, 120 columns)               |
| `make typecheck` | ty: type checking                                                              |
| `make doclint`   | pydoclint: docstring `Args:`/`Returns:`/`Raises:` match the signature and body |
| `make test`      | the test suite, in parallel, with coverage                                     |
| `make doc`       | builds the documentation site (the API reference comes from the docstrings)   |

The tools are extras, not dependency groups: install them with `uv sync --all-extras` (a plain `uv sync`
removes them). Their versions are pinned in `pyproject.toml` and `uv.lock`. Packages shared with
basestation3 are locked at basestation3's versions, since the extensions run in its venv - when either lock
moves, re-align with `uv lock -P name==<basestation3's version>`.

## Type hints

- Every function, method and argument is annotated.
- Use the built-in collections (`list`, `dict`, `set`, `tuple`) and `|` for unions: `list[str] | None`,
  not `Optional[List[str]]`.
- Generics use PEP 695 syntax: `def first[T](items: list[T]) -> T:`, not `TypeVar("T")`.
- Annotations are evaluated lazily (Python 3.14), so `from __future__ import annotations` isn't used.
- When a type error can't be refactored away (dynamic code), silence that one rule with
  `# ty: ignore[rule-name]` - never a bare `# type: ignore`.

## Docstrings

Google style. Every public function has:

- a one-line summary;
- `Args:` for its parameters;
- `Returns:` (or `Yields:`) when it returns something;
- `Raises:` listing each exception a caller may need to handle, as `ExceptionType: when`. Leave the section
  out when the function raises nothing - no `Raises: None.`

Types go in the signature, not the docstring. A function that raises and catches its own exception (a
bail-out) marks it with `# noqa: DOC501,DOC503 - why` on the docstring's closing line rather than being
restructured for the linter.

## Paths

Filesystem paths are `pathlib.Path`: join with `/`, check with `.exists()`/`.is_file()`/`.is_dir()`, read
and write with `.read_text()`/`.write_text()`/`.read_bytes()`, and glob with `.glob()`/`.rglob()`. No
`os.path`, string concatenation, or raw strings to `os.system`/`shutil`. Where a third-party API needs a
`str`, convert at the call with `str(path)` and a short comment.

## Values not yet set

For attributes and module globals that start out without a value:

1. **Empty container** (`[]`, `{}`) when empty means the same as unset, so processing falls through.
   Prefer this for collections. Never use `0` or `0.0` as "unset" for numbers or times - they silently
   take wrong branches.
2. Otherwise **`x: T | None = None`**, with a real check at each use. Don't hide it with a bare `x: T` or
   `x: T = None  # ty: ignore`.

A missing value is handled by logging and returning where the caller can carry on; otherwise raise an
error that names the variable. Don't use a bare `assert` - `python -O` strips it.

ty only makes each use say what happens if the value is missing - it doesn't catch a use before it's set.
One guard covers the rest of a function, except inner functions and lambdas; `None in (a, b)` doesn't
narrow either value.

Values assigned at import, and required fields of dataclasses, `NamedTuple`s and `TypedDict`s, aren't
"not yet set" and stay as they are. Building an object whole is better still, but that's a refactor of its
own.

## Functions returning a collection

- Return **`None`** when the result means failure and the caller has to stop - the type checker then
  makes every caller handle it. Also `None` when empty is a valid, different answer (a file with nothing in
  it, nothing active).
- Return **empty** when the caller just loops over the result, so processing falls through.

## Tests

- pytest with pytest-cov; new behavior comes with a test, and a bug fix with a regression test.
- Tests write only under pytest's `tmp_path` (a mission run in `tmp_path / "mission_dir"`), never inside
  `testdata/<fixture>/` - fixtures are shared and the suite runs in parallel, so another worker could wipe
  it mid-test.
- The basestation extension tests skip unless basestation3 is on the path. From a basestation3 checkout
  with adcp inside it: `PYTHONPATH=.. ../.venv/bin/pytest -n auto tests/test_BaseADCP.py
  tests/test_BaseADCPMission.py`.

## Files not fully checked here

**`pyproject.toml` is the authoritative list.** As of this writing:

- **The basestation extensions** - `BaseADCP.py`, `BaseADCPMission.py`, `DiveOcean.py`, `MissionOcean.py`
  - are excluded from adcp's own ty run (`[tool.ty.src] exclude`): they import basestation3 and can't be
  type-checked standalone. They follow these standards in full and are type-checked from a basestation3
  checkout. Their test coverage is likewise measured from basestation3's suite.
- **Tests** (`tests/`) don't need module, class or function docstrings or test-function return annotations
  (`[tool.ruff.lint.per-file-ignores]`), and aren't doc-linted (`make doclint` leaves them out).

A new file is checked automatically - the lists only exclude.
