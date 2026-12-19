# Release process

ManimStudio doesn't publish automatically. The current release workflow builds a
candidate artifact for manual inspection only. Add a PyPI publishing job after
the protected GitHub environment and PyPI Trusted Publisher are configured
for `manims`, `manims-studio` and the temporary `manims-quickjs` dependency
and the initial release gate below is satisfied.

## Build the packages locally

Use an empty `dist/packages/` for each candidate. The checkout's
`pyproject.toml` describes the full editable installation and desktop
engine. A plain `uv build` at the root produces that full installation
under the same name as the student package. Keep it out of release artifacts.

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
owns the console scripts. Use `--graphics-only` for a student build
without Rust.

The [QuickJS build](tools/mathjax/README.md#quickjs-for-pyodide) produces
two WebAssembly wheels, one per supported Pyodide ABI. Their version tracks
`quickjs-ng`. For the first release, make both available under
`manims-quickjs` before publishing `manims`. For later releases, reuse
already published wheels for the same binding version and ABI. Upload
only new builds. Keep the original `quickjs_ng` distribution under
upstream ownership.

Smoke-test the artifacts outside the checkout. Select the Python version
that built the Studio wheel. These commands use a local package directory
and let pip resolve the remaining dependencies.

```sh
repo="$PWD"
work=$(mktemp -d)
uv venv --seed --python 3.13 "$work/student"
uv venv --seed --python .venv/bin/python "$work/studio"
cd "$work"
student/bin/python -m pip install --only-binary=:all: "$repo"/dist/packages/manims-*-py3-none-any.whl
student/bin/python -I "$repo/tests/check_install.py"
base=$(echo "$repo"/dist/packages/manims-*-py3-none-any.whl)
studio/bin/python -m pip install --find-links "$repo/dist/packages" "${base}[studio]"
studio/bin/python -I "$repo/tests/check_install.py" --studio
```

Run the [Pyodide install checks](tools/mathjax/README.md#test-the-candidates).
In Knuth, use a test index with the graphics wheel and both QuickJS builds.
Verify that a plain import selects the compatible binding. Render a
regression plot and an equation and compare the SVG output with the
student install. Repeat the Studio
text comparison in the [notebook graphics plan](docs/notebook_graphics_plan.md#phase-2-status).

## Initial public-release gate

1. Confirm CI and CodeQL pass on the release commit.
2. Publish a project-specific code of conduct with a private maintainer contact;
   do not point reports at ManimCommunity's moderators.
3. Enable GitHub private vulnerability reporting and verify the instructions in
   `SECURITY.md` work for a non-maintainer.
4. Run the full windowed interactive suite on macOS.
5. Run `uv audit --locked` against the resolved development environment and
   address or document every known vulnerability.
6. Update the version and `CHANGELOG.md`.
7. Run the **Build release candidate** workflow.
8. Download the artifact and inspect all four wheels and both source archives.
9. Test both install configurations in clean Python 3.11 and 3.14 environments.
   Run one native, one browser, one render, and one export smoke scene.
10. Publish the exact candidate to TestPyPI and repeat the clean installation
   smoke test from TestPyPI.
11. Create an annotated release tag from the reviewed commit.
12. Approve production publishing through a protected `pypi` GitHub
    environment using PyPI Trusted Publishing.

Never publish from an unreviewed working tree, rebuild after approval, or use a
long-lived PyPI API token.

## After the first release

In a fresh Colab CPU runtime, run `%pip install manims` and the
[regression example](README.md#graphics-in-a-notebook-or-script). Check that
the observations, fitted line and a `MathTex` equation display inline.
