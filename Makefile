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

test:
	uv run pytest -rsx $(PYTEST_PARALLEL) --cov --cov-report term-missing tests/

# Serial run - for debugging ordering/state issues, or comparing with parallel
test-serial:
	uv run pytest -rsx tests/

testpdb:
	uv run pytest --pdb -rsx tests/

testhtml:
	uv run pytest -rsx $(PYTEST_PARALLEL) --cov --cov-report html tests/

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
