# Rebuild portable math

The Python package ships `manims/fonts/mathjax/tex-svg.js`. Only maintainers
rebuilding this file need Node and npm. Run these commands from the repo root.

```sh
cd tools/mathjax
npm ci --ignore-scripts
npm run build
```

Evaluating the bundle returns a function `render(source, display = true)`
that produces a standalone SVG string. Pass TeX as an argument. The JS
expression is always the same trusted package resource. Each instance owns
its MathJax document and needs no page globals, DOM or external fonts.

The build maps MathJax’s `#default-font` import to the TeX font to avoid
shipping a second set of outlines. When updating the versions in
`package.json`, refresh the lockfile and check the copyright and license
information in `manims/fonts/mathjax/`. The font terms are recorded in the
font package’s `def/mathjax-tex.ts`.

## QuickJS for Pyodide

Desktop Python and Pyodide install the same universal `manims` wheel.
The package metadata selects `quickjs-ng` on desktop Python and
`manims-quickjs` on Emscripten. Both provide the same `quickjs.Context`
API. No notebook code, host JavaScript or security policy changes are
needed.

Until [quickjs-ng](https://pypi.org/project/quickjs-ng/#files) ships
[PyEmscripten wheels](https://pyodide.org/en/stable/development/abi.html),
build its pinned source release for each supported runtime.

```sh
uv run --script tools/build_pyodide.py
```

The script downloads temporary compiler kits for Pyodide 0.29.5
(Python 3.13, ABI 2025.0) and 314.0.8 (Python 3.14, ABI 2026.0).
It copies the compiled extension and Python wrapper unchanged into
`manims_quickjs` wheels in `dist/packages/` with both license notices.
Check `tools/quickjs-ng-LICENSE.txt` against the engine sources when
updating the pin in `pyproject.toml`.

Once upstream supplies both wheels, keep the original `quickjs-ng`
dependency in `tools/build_distributions.py` for every platform.
Remove the temporary build step, update the wheel checks and run the
install tests against the upstream packages. The renderer needs no edits.

## Test the candidates

After [building the packages](../../RELEASING.md#build-the-packages-locally),
run from the repository root with Node 22 and npm. Node hosts the test
runtimes only. Students need neither tool.

```sh
for runtime in 0.29.5 314.0.8; do
  work=$(mktemp -d)
  npm install --prefix "$work" --ignore-scripts --no-save --no-package-lock "pyodide@$runtime"
  NODE_PATH="$work/node_modules" node tests/check_pyodide.cjs \
    dist/packages/manims-*-py3-none-any.whl dist/packages/manims_quickjs-*.whl
done
```

The test serves the three candidate files from a local index. Each
runtime's own `micropip` installs `manims` by name and resolves the
remaining dependencies from Pyodide and PyPI. The test checks the exact
files downloaded, renders a regression plot and an equation, selects a
term and verifies that the animation engine is absent. Pyodide 0.28.3's
bundled installer missed the WebAssembly tag in testing.
