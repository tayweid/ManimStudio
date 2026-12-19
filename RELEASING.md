# Release process

The [release workflow](.github/workflows/release-candidate.yml) is manual.
The default run only builds a candidate. For a release, run it on `main`
with **publish** checked. Review the candidate before approving TestPyPI.
A separate job downloads the graphics package from TestPyPI, compares it
byte for byte with the candidate and tests a fresh install. Approve the
production environment only after the first-release checks below.

## One-time account setup

1. In [GitHub environments](https://github.com/tayweid/ManimStudio/settings/environments),
   create `testpypi` and `pypi`. Restrict deployments to `main` and require
   approval for each. A sole maintainer must be able to approve their own run.
2. On [TestPyPI](https://test.pypi.org/manage/account/publishing/) and
   [PyPI](https://pypi.org/manage/account/publishing/), register a
   [pending trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   for each of `manims`, `manims-quickjs` and `manims-studio`. Use the same
   settings for all three on each index.

| Field | Value |
| --- | --- |
| Owner | `tayweid` |
| Repository | `ManimStudio` |
| Workflow filename | `release-candidate.yml` |
| Environment | `testpypi` on TestPyPI, `pypi` on PyPI |

The upload jobs use short-lived credentials. They download the same
artifact by ID and run without a source checkout. Never share a token.
A pending publisher does not reserve a name.

## What gets installed

A normal notebook uses `%pip install manims`. The default installation
handles still graphics, statistical models and equations. Studio adds
animation to those same objects when requested with `manims[studio]`.

Desktop Python can build the graphics package from source.
[Browser Python](https://micropip.pyodide.org/en/stable/project/api.html)
requires a prebuilt wheel. Both use the same graphics code. The installer
chooses the matching QuickJS dependency. A universal `uv lock` resolves
that dependency even on a Mac, so it must be available before `manims`.

## Build the packages locally

Use an empty `dist/packages/` for each candidate. The checkout's
`pyproject.toml` describes the full editable installation and desktop
engine. A plain `uv build` at the root produces that full installation
under the same name as the graphics package. Keep it out of release artifacts.

```sh
uv sync --locked --extra gl
uv run --script tools/build_distributions.py
uv run --script tools/build_pyodide.py
.venv/bin/python -m twine check --strict dist/packages/*
.venv/bin/python tests/check_wheel.py --require-pyodide --load-native --load-gl --load-wgpu dist/packages
```

The builder copies tracked sources into temporary directories. It reads
the version, dependencies and package data from the checkout and pins
ManimPango to the desktop lock. The graphics and Studio distributions
each get a source archive. The universal graphics wheel needs no native
mesh helper. The matching `manims-studio` wheel contains the helper and
owns the console scripts. The Mac-specific Studio wheel stays in the
review artifact. PyPI gets the Studio source archive, so installing the
optional engine requires Rust. Use `--graphics-only` for a graphics build
without Rust.

The [QuickJS build](tools/mathjax/README.md#quickjs-for-pyodide) produces
two WebAssembly wheels, one per supported Pyodide ABI. Their version tracks
`quickjs-ng`. For the first release, make both available under
`manims-quickjs` before publishing `manims`. For later releases, reuse
already published wheels for the same binding version and ABI. The
publisher skips files whose hashes already match. A changed build needs
a new version or the exact earlier file.

Smoke-test the artifacts outside the checkout. Select the Python version
that built the Studio wheel. These commands use a local package directory
and let pip resolve the remaining dependencies.

```sh
repo="$PWD"
work=$(mktemp -d)
uv venv --seed --python 3.13 "$work/notebook"
uv venv --seed --python .venv/bin/python "$work/studio"
cd "$work"
notebook/bin/python -m pip install --only-binary=:all: "$repo"/dist/packages/manims-*-py3-none-any.whl
notebook/bin/python -I "$repo/tests/check_install.py"
studio/bin/python -m pip install "$repo"/dist/packages/manims-*-py3-none-any.whl "$repo"/dist/packages/manims_studio-*.tar.gz
studio/bin/python -I "$repo/tests/check_install.py" --studio
```

Run the [Pyodide install checks](tools/mathjax/README.md#test-the-candidates).
Compare the equation SVGs with desktop Python and repeat the Studio
text comparison in the [notebook graphics plan](docs/notebook_graphics_plan.md#phase-2-status).

## Initial project release checklist

These are repository conventions. PyPI does not require a conduct contact.

1. Confirm CI and CodeQL pass on the release commit.
2. Publish a project-specific code of conduct with a private maintainer contact;
   do not point reports at ManimCommunity's moderators.
3. Enable GitHub private vulnerability reporting and verify the instructions in
   `SECURITY.md` work for a non-maintainer.
4. Run the full windowed interactive suite on macOS.
5. Run `uv audit --locked` against the resolved development environment and
   address or document every known vulnerability.
6. Update the version and `CHANGELOG.md`.
7. Run **Build release candidate** on `main` with **publish** checked.
8. Download the artifact and inspect all four wheels and both source archives.
9. Test both install configurations in clean Python 3.11 and 3.14 environments.
   Run one native, one browser, one render, and one export smoke scene.
10. Approve TestPyPI and check the verification job. The upload includes
    the three graphics and QuickJS wheels and both source archives.
11. Create an annotated release tag from the reviewed commit.
12. Approve production publishing through a protected `pypi` GitHub
    environment using PyPI Trusted Publishing.

Never publish from an unreviewed working tree, rebuild after approval, or use a
long-lived PyPI API token.

## After the first release

In a fresh Colab CPU runtime, run `%pip install manims` and the
[regression example](README.md#graphics-in-a-notebook-or-script). Check that
the observations, fitted line and a `MathTex` equation display inline.
