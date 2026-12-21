# Contributing

## Local development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). From
the repository root, run the following commands.

```sh
uv sync
uv run ruff format
uv run ruff check
uv run ty check
uv run pytest
```

`uv sync` installs the package in editable mode with the `dev` dependency
group. CI runs the same checks against the committed `uv.lock` on Python 3.11,
3.12, 3.13 and 3.14. To test another version locally, pass `--python`, for
example `uv run --python 3.11 pytest`.

The Python 3.13 job posts branch coverage to the workflow summary. To
reproduce the report locally, run the following from the repository root.

```sh
uv run --with coverage==7.10.7 coverage run --branch --source=pipecat_reson8 -m pytest
uv run --with coverage==7.10.7 coverage report --show-missing
```

A separate Python 3.13 job resolves Pipecat 1.17.0 on PRs, pushes and release
checks. The weekly run uses the latest compatible version instead. Both use
the local fake server and leave the committed lockfile unchanged. Keep the
minimum in [CI](.github/workflows/ci.yml) aligned with `pyproject.toml`.

To run the formatter and linter on every commit, install the pre-commit hooks.

```sh
uvx pre-commit install
```

## End-to-end tests

The tests in `tests/e2e` run a Pipecat voice bot against the live Reson8 API.
[CI](.github/workflows/ci.yml) runs **Test E2E** on pushes to `main`, during
release verification before publishing to PyPI, and on pull requests from
this repository, including Dependabot updates.

`uv run pytest` skips them. To run them, put `RESON8_API_KEY` in `.env` and
run the following command.

```sh
uv run pytest -m e2e -rP
```

## Dependencies

Change dependencies with `uv add` and `uv remove`, and commit the updated
`uv.lock`. Keep the `pipecat-ai` lower bound at the oldest version the plugin
supports, and update the tested version in the README when it changes.
Dependabot opens weekly PRs for uv and GitHub Actions updates.

CI pins the uv version and its checksum in `ci.yml` and `release-please.yml`.
Update both files together.

## Packaging

Run `uv build` to build the sdist and wheel into `dist/`. CI builds the
package on every PR and imports the wheel in a clean environment.

## Pull requests

We squash-merge PRs. Use a [Conventional Commit](https://www.conventionalcommits.org/)
title so the resulting commit describes the change.

- `feat: add a language option`
- `fix: close the WebSocket when the pipeline is cancelled`
- `docs: update the example bot`

For breaking changes, add `!` after the type or scope and describe the
migration in the PR.

Claude reviews PRs from branches in this repository and posts its findings as
a single comment. When it reviews a new push, its earlier comment is hidden.

## Releases

[Release Please](https://github.com/googleapis/release-please) tracks changes
on `main`. A `fix` triggers a patch release and a `feat` a minor release. A
breaking change triggers a minor release before 1.0.0 and a major release
after. Leave version bumps to the release PR.

1. Review the generated `CHANGELOG.md` and the version updates in
   `pyproject.toml`, `uv.lock` and the release manifest. If GitHub asks for
   approval to run CI on the bot's PR, select **Approve workflows to run**.
2. Merge the release PR when ready to publish. The [Release workflow](.github/workflows/release-please.yml)
   creates the GitHub Release and tag (for example, `v0.1.0`).
3. CI runs against the tag and builds the sdist and wheel. Once it passes, a
   designated reviewer approves the `pypi` deployment in GitHub Actions. The
   workflow then generates PEP 740 attestations and publishes the tested build
   to PyPI with trusted publishing.

If publishing fails, check whether the version is already on PyPI before
retrying. If it isn't, fix the cause and select **Re-run failed jobs** on the
original Release run. PyPI never accepts the same version twice. If a broken
version was published, yank it on PyPI and release a fix.
