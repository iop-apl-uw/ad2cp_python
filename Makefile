# For source checking, testing

all: rufffmt rufflint typecheck test

rufflint:
	uv run ruff check .

rufffmt:
	uv run ruff check --select I --fix *py tests/*py
	uv run ruff format *py tests/*py 

# pydoclint (docstring Args/Returns/Raises - what ruff's D rules don't check); tests are left out
doclint:
	uv run pydoclint --quiet --config pyproject.toml *py mkdocs/*py

typecheck:
	uv run ty check --output-format github 2>/dev/null

# Tests run in parallel across all cores (pytest-xdist), as in basestation3. --dist worksteal lets
# idle workers take queued tests from busy ones. Tests must write only under tmp_path for this to be safe.
PYTEST_PARALLEL = -n auto --dist worksteal
# One BLAS thread per worker: the inverse's sparse solve calls BLAS, and on Linux (OpenBLAS) a thread pool per
# worker oversubscribes the cores - make act stalled for 20 minutes. Serial runs keep the default.
PYTEST_BLAS = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

test:
	$(PYTEST_BLAS) uv run pytest -rsx $(PYTEST_PARALLEL) --cov --cov-report term-missing tests/

# Serial run - for debugging ordering/state issues, or comparing with parallel
test-serial:
	uv run pytest -rsx tests/

testpdb:
	uv run pytest --pdb -rsx tests/

testhtml:
	$(PYTEST_BLAS) uv run pytest -rsx $(PYTEST_PARALLEL) --cov --cov-report html tests/

# MATLAB reference outputs for tests/test_matlab_reference.py: runs ad2cp_matlab (a checkout of
# iop-apl-uw/ad2cp_matlab) on the fixture dives through tools/matlab/make_reference.m and writes
# testdata/matlab_ref/*.mat. By hand only, when the reference or the fixtures change - CI uses the committed files.
MATLAB ?= /Applications/MATLAB_R2023b.app/bin/matlab
AD2CP_MATLAB ?= ../../ad2cp_matlab

# ONLY: fixture labels to (re)make, e.g. make matlab-ref ONLY="sg219_SMODE1_d0275"; default all
ONLY ?=
comma := ,
matlab-ref:
	$(MATLAB) -batch "addpath('tools/matlab'); make_reference('$(abspath $(AD2CP_MATLAB))', '$(abspath testdata)'$(if $(ONLY),$(comma) {$(foreach f,$(ONLY),'$(f)' )}))"

# Documentation site, as in basestation3: mkdocs/gen_pages.py writes the pages into docs_build/, then Zensical
# builds site/ (it reads mkdocs.yml). doc-serve watches docs_build/ only - rerun make doc after editing docs/.
doc:
	uv run python mkdocs/gen_pages.py
	uv run zensical build

doc-serve:
	uv run python mkdocs/gen_pages.py
	uv run zensical serve

# Requires act tool to be installed
# For MacOS
# brew install act
# Runs github workflow locally
act:
	act -j check --container-daemon-socket -  --container-architecture linux/aarch64 push
