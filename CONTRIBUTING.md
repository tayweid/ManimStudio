# Working on ManimStudio

ManimStudio is alpha software with a single maintainer, developed in the
open. Issues and small fixes are welcome; large changes are worth an
issue first, because the architecture is opinionated and in motion
(`DECISIONS.md` records why it is the way it is, and `TODO.md` says where
it is going). Scene
files are trusted Python programs, but browser clients and requested
filesystem paths are not; changes must preserve the boundaries
documented in `SECURITY.md`.

## Development setup

Install [uv](https://docs.astral.sh/uv/) and create the locked
development environment:

```console
uv sync --locked
```

Install editable so the `manimcanvas` command runs your working tree
(`pip install -e . --no-deps`). Before debugging anything user-visible,
check that it still does: a `--force-reinstall` from git replaces the
editable link with a copy. From outside the repository,
`python -c "import manimcanvas; print(manimcanvas.__file__)"` must name this
checkout.

## Tests

The full display-independent suite:

```console
python -m unittest discover -s tests -t .
```

Two of its cases draw episodes of the course these animations are made for,
and fail without that repository. `MANIMS_EPISODES=` before the command says
there is none.

CI's job definitions in `.github/workflows/ci.yml` are the canonical
list of what runs where — when adding a test module, add it there. The
current developer preview targets macOS; CI runs on macOS 15, and the
windowed interactive suite (`MANIMS_WINDOW_TESTS=1`) is run manually
before a release. Windows and Linux testing returns after the WebGPU
renderer transition and cross-platform packaging work.

## ManimCE compatibility

ManimStudio targets current ManimCE behavior. The checked-in public API
reference is harvested from ManimCE source with Python's AST; upstream
code is not imported or executed. The example assumes a local reference
clone in `../ManimLab/manimce`. You can also pass a different checkout path.

```console
python -m tests.ce_conformance.extract_ce_names ../ManimLab/manimce --check
```

When upstream API drift is reviewed deliberately, regenerate
`tests/ce_conformance/ce_api_names.txt`. Update
`tests/ce_conformance/supported_names.txt` only when ManimStudio's
supported surface intentionally changes. Compatibility fixes should
include a minimal scene or regression test.

## Changes

- Explain user-visible behavior and compatibility implications; commit
  messages here are prose that says why.
- Test the smallest relevant surface, including native and browser paths
  when both are affected.
- Add a changelog entry for user-visible changes.
- Do not commit generated media, environments, or secrets.
- Report vulnerabilities privately as described in `SECURITY.md`.
