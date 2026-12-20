# Release process

The [release workflow](.github/workflows/release-candidate.yml) is manual.
The default run only builds a candidate. For a release, run it on `main`
with **publish** checked. Review the candidate before approving TestPyPI.
A separate job downloads the universal wheel from TestPyPI, compares it
byte for byte with the candidate and tests a fresh install. Approve the
production environment only after the first-release checks below.

## One-time account setup

1. In [GitHub environments](https://github.com/tayweid/ManimStudio/settings/environments),
   create `testpypi` and `pypi`. Restrict deployments to `main` and require
   approval for each. A sole maintainer must be able to approve their own run.
2. On [TestPyPI](https://test.pypi.org/manage/account/publishing/) and
   [PyPI](https://pypi.org/manage/account/publishing/), register a
   [pending trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   for `manims`, the one project.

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

There is one project, `manims`, and it carries all of the Python code. A
notebook uses `%pip install manims`: drawing objects, plots, models, text
and equations, displayed as SVG, with no GPU, Rust, TeX or Node.
`manims[studio]` adds the dependencies animation needs (the WebGPU
renderer, the viewer's socket, sound, Pango, Earcut); it adds no code.

A release is three files:

| File | Who gets it |
| --- | --- |
| `manims-X-py3-none-any.whl` | Every Python no platform wheel matches, and browser Python. No compiled code. |
| `manims-X-py3-none-macosx_11_0_arm64.whl` | pip on an Apple silicon Mac. The same package plus the Lyon mesh helper, built in CI, so nobody installing needs Rust. |
| `manims-X.tar.gz` | The source. Building it compiles the helper and needs Rust. |

The helper is a C library that makes Phase A's fill meshes, loaded
through ctypes when the first mesh is asked for. Stills never touch it,
and neither does the default renderer, which fills on the GPU: with the
helper hidden a 2D and a 3D scene render pixel for pixel the same. So
`manims[studio]` from the universal wheel animates on any platform
`wgpu` supports, and only Phase A and `MANIMS_FILL=meshes` name the
missing helper. The release builds it for Apple silicon, where the app
runs; add a platform's wheel by building on it (below).

[Browser Python](https://micropip.pyodide.org/en/stable/project/api.html)
installs the universal wheel. `quickjs-ng`, which runs the bundled MathJax
for equations on desktop Python, has no WebAssembly wheel, so the
dependency is skipped there (`sys_platform != 'emscripten'`) and the same
MathJax runs in the JavaScript engine Pyodide itself runs in. The SVG is
the same.

## Build the packages locally

Use an empty `dist/packages/` for each candidate. `setup.py` declares the
helper; `MANIMS_UNIVERSAL=1` leaves it out.

```sh
uv sync --locked --extra gl
uv build --out-dir dist/packages                              # source and this platform's wheel
MANIMS_UNIVERSAL=1 uv build --wheel --out-dir dist/packages   # the universal wheel
.venv/bin/python -m twine check --strict dist/packages/*
.venv/bin/python tests/check_wheel.py --load-native --load-gl --load-wgpu dist/packages
```

The wheel check holds the two wheels to the same files but for the
helper, the dependencies and extras to what installers will resolve, and
ManimPango and QuickJS to the app's lock.

Smoke-test the artifacts outside the checkout. pip resolves the
remaining dependencies, and by name takes the platform wheel where one
matches.

```sh
repo="$PWD"
work=$(mktemp -d)
uv venv --seed --python 3.13 "$work/basic"
uv venv --seed --python 3.11 "$work/studio"
cd "$work"
basic/bin/python -m pip install "$repo"/dist/packages/manims-*-py3-none-any.whl
basic/bin/python -I "$repo/tests/check_install.py"
studio/bin/python -m pip install --find-links "$repo/dist/packages" --only-binary manims 'manims[studio]'
studio/bin/python -I "$repo/tests/check_install.py" --studio
```

Run the [Pyodide install check](tools/mathjax/README.md#test-the-candidate),
and repeat the Studio text comparison in the
[notebook graphics plan](docs/notebook_graphics_plan.md#phase-2-status).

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
8. Download the artifact and inspect both wheels and the source archive.
9. Test both install configurations in clean Python 3.11 and 3.14 environments.
   Run one native, one browser, one render, and one export smoke scene.
10. Approve TestPyPI and check the verification job. The upload is the
    two wheels and the source archive.
11. Create an annotated release tag from the reviewed commit.
12. Approve production publishing through a protected `pypi` GitHub
    environment using PyPI Trusted Publishing.

Never publish from an unreviewed working tree, rebuild after approval, or use a
long-lived PyPI API token.

## After the first release

In a fresh Colab CPU runtime, run `%pip install manims` and the
[regression example](README.md#graphics-in-a-notebook-or-script). Check that
the observations, fitted line and a `MathTex` equation display inline.
