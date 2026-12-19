# Handoff to Claude Fable · Notebook installation and PyPI

19 December 2026 · ManimStudio · Local `main` at `26325b4a` before this note

**Publication is paused.** Taylor approved one Python distribution. I
implemented three without clearing that change with him and kept working
when he questioned it. The release workflow and Phase 3 documentation
describe the rejected design. Nothing was published to PyPI or TestPyPI.
Do not run the upload jobs, configure publishers for the split packages,
or push to GitHub. Taylor handles pushes.

## What Taylor agreed to

- One PyPI project, `manims`. In a regular Python notebook the intended
  setup is `%pip install manims`, then `import manims as m`. Keep guidance
  general. Knuth and Colab are examples of hosts.
- Ship the Python code together. `manims[studio]` should add optional
  dependencies for animation. The basic install must import and render
  stills without a GPU, Rust compiler, system TeX or separate Node install.
- Keep one implementation of each mobject, including statistical plots.
  A final cell expression displays SVG. Studio animates those same objects
  with `.animate` and `play()`. Preserve existing Studio text and math.
- Avoid host detection, Knuth-specific code and a separately maintained
  browser package. Taylor prefers to omit unnecessary wheels. A wheel is
  a file format. The design issue is how many projects Taylor must maintain.

Taylor already made this decision. If a technical constraint forces a
tradeoff, explain it plainly and pause before changing the design. The
last request in this session was to leave this note only.

## Where the split happened

| Commit | What to inspect |
| --- | --- |
| `70dc49ee` | Portable MathJax through QuickJS. Useful comparison point before the split. |
| `583bc6e8` | [Build script](../tools/build_distributions.py) separates `manims` and `manims-studio`. Already in the local `origin/main` history. |
| `602ba3c4` | Adds a third distribution, `manims-quickjs`, selected on Emscripten. |
| `26325b4a` | Adds opt-in [publishing jobs](../.github/workflows/release-candidate.yml) and instructions for all three projects. |

Undoing just the last two commits would leave the original split in place.
Use `git diff 70dc49ee..26325b4a` to separate the packaging changes from
useful import guards, graphics fixes and tests. Preserve unrelated work.

## Suggested first investigation

1. Trace the basic import. [The root module](../manims/__init__.py)
   infers `_HAS_STUDIO` from the presence of `manims.scene`. That will
   always be present with the agreed layout. Check lazy exports, star
   imports, [animation access](../manims/mobject/mobject.py) and
   [text selection](../manims/mobject/svg/text_backend.py) with optional
   dependencies absent.
2. Inspect [pyproject.toml](../pyproject.toml). A plain root build currently
   installs the full engine and compiles the Lyon mesh helper. Python
   extras select dependencies, so moving dependencies alone won't make
   that build step optional. Establish how to keep the existing app and
   native rendering working without requiring compilation for stills.
3. Treat browser Python as a separate compatibility question. Portable
   math uses bundled MathJax via `quickjs-ng`. At handoff, upstream lacked
   WebAssembly wheels. A local upstream patch worked in both tested
   Pyodide versions. It was never submitted. On the original Mac, look for
   `quickjs-ng-pyodide.patch` under `~/.codex/visualizations/2026/12/19/`.
   Recheck upstream availability before proposing any workaround.

## Evidence to keep

- Both `pip install` and `uv pip install` worked from source on macOS.
  Universal `uv lock` failed in the source-only test because the candidate
  still declared `manims-quickjs` for Emscripten and the test index lacked
  it. This says nothing about whether ordinary Python needs published wheels.
- The split build passed 88 focused tests. All 17 Studio reference frames
  had zero changed pixels. All 33 portable equation SVGs matched between
  desktop Python and the browser kernel. Live Colab testing was deferred.
- Recheck fresh installs outside the checkout, with and without the extra.
  Update [install checks](../tests/check_install.py), [wheel checks](../tests/check_wheel.py),
  browser tests, CI and release docs that currently assume separate packages.
  Preserve the preview notebook's local install path until it has a replacement.
