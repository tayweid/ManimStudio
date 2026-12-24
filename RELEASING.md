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
   for `manimcanvas`, the one project.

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

There is one project, `manimcanvas`, and it carries all of the Python code. A
notebook uses `%pip install manimcanvas`: drawing objects, plots, models, text
and equations, displayed as SVG, with no GPU, Rust, TeX or Node.
`manimcanvas[studio]` adds the dependencies animation needs (the WebGPU
renderer, the viewer's socket, sound, Pango, Earcut); it adds no code.

A release is two files:

| File | Who gets it |
| --- | --- |
| `manimcanvas-X-py3-none-any.whl` | Every installer, on every platform, and browser Python. No compiled code. |
| `manimcanvas-X.tar.gz` | The source. Building it compiles nothing. |

The renderer fills on the GPU, so `manimcanvas[studio]` animates on any
platform `wgpu` supports. Phase A, the mesh renderer the tests compare it
with, is under `tests/phase_a` and is not in the wheel. It needs the Lyon
helper, a C library `python tools/lyon_fill/build.py` builds into
`tests/lyon/` for a checkout's tests and benchmarks.

[Browser Python](https://micropip.pyodide.org/en/stable/project/api.html)
installs the universal wheel. `quickjs-ng`, which runs the bundled MathJax
for equations on desktop Python, has no WebAssembly wheel, so the
dependency is skipped there (`sys_platform != 'emscripten'`) and the same
MathJax runs in the JavaScript engine Pyodide itself runs in. The SVG is
the same.

## Compare the pictures

CI holds the bytes and the arithmetic; the tests that draw with a GPU and
compare the pictures with Phase A's, the frozen GL references' and the true
surfaces' run only where they are asked for. Run the whole suite with them on
a Mac before a release (about 13 minutes):

```sh
python tools/lyon_fill/build.py           # once per checkout; Rust 1.97.0
MANIMS_TEST_GPU=1 uv run python -m unittest discover -s tests -t .
```

## Build the packages locally

Use an empty `dist/packages/` for each candidate.

```sh
uv sync --locked
uv build --out-dir dist/packages          # the source and the wheel
.venv/bin/python -m twine check --strict dist/packages/*
.venv/bin/python tests/check_wheel.py --load-wgpu dist/packages
```

The wheel check holds the wheel to its files and to carrying nothing
compiled, the dependencies and extras to what installers will resolve, and
ManimPango and QuickJS to the app's lock; `--load-wgpu` draws from the
extracted wheel.

Smoke-test the artifacts outside the checkout. pip resolves the
remaining dependencies.

```sh
repo="$PWD"
work=$(mktemp -d)
uv venv --seed --python 3.13 "$work/basic"
uv venv --seed --python 3.11 "$work/studio"
cd "$work"
basic/bin/python -m pip install "$repo"/dist/packages/manimcanvas-*-py3-none-any.whl
basic/bin/python -I "$repo/tests/check_install.py"
studio/bin/python -m pip install --find-links "$repo/dist/packages" --only-binary manimcanvas 'manimcanvas[studio]'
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
7. Run **Build release candidate** on `main` with **publish** unchecked: it
   builds and inspects, and uploads nothing.
8. Download the artifact and inspect the wheel and the source archive.
9. Test both install configurations in clean Python 3.11 and 3.14 environments.
   Run one native, one browser, one render, and one export smoke scene.
10. Publish by pushing an annotated tag of the reviewed commit, named for
    the version: `git tag -a v0.0.1 -m "manimcanvas 0.0.1"` and
    `git push origin v0.0.1` (that one tag: the checkout also holds
    upstream Manim's `v0.x` tags, which are not this project's and must
    never be pushed). The workflow refuses a tag that does not match
    `pyproject.toml`'s version or is not on `main`, uploads to TestPyPI,
    installs from there, and then uploads to PyPI through the `pypi`
    GitHub environment using PyPI Trusted Publishing. A manual run with
    **publish** checked does the same from `main` without a tag.
11. If the `pypi` environment has required reviewers, approve the upload
    when the run pauses for it.

Never publish from an unreviewed working tree, rebuild after approval, or use a
long-lived PyPI API token.

## After the first release

In a fresh Colab CPU runtime, run `%pip install manimcanvas` and the
[regression example](README.md#graphics-in-a-notebook-or-script). Check that
the observations, fitted line and a `MathTex` equation display inline.
