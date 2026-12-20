# Rebuild portable math

The Python package ships `manimcanvas/fonts/mathjax/tex-svg.js`. Only maintainers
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
information in `manimcanvas/fonts/mathjax/`. The font terms are recorded in the
font package’s `def/mathjax-tex.ts`.

## Browser Python

Desktop Python and Pyodide install the same universal `manimcanvas` wheel.
MathJax needs a JavaScript engine. Desktop Python brings one, QuickJS.
[quickjs-ng](https://pypi.org/project/quickjs-ng/#files) ships no
WebAssembly wheel (checked 2026-12-19) and micropip cannot build one, so
the dependency carries `sys_platform != 'emscripten'`. Browser Python
already runs inside a JavaScript engine: where `quickjs` is absent,
`portable_math.py` evaluates the same bundle with `pyodide.code.run_js`.
The choice is by what imports, not by host. On five test equations the
SVG was byte-identical to desktop QuickJS. We publish no build of QuickJS
of our own.

## Test the candidate

After [building the packages](../../RELEASING.md#build-the-packages-locally),
run from the repository root with Node 22 and npm. Node hosts the test
runtimes only.

```sh
for runtime in 0.29.5 314.0.8; do
  work=$(mktemp -d)
  npm install --prefix "$work" --ignore-scripts --no-save --no-package-lock "pyodide@$runtime"
  NODE_PATH="$work/node_modules" node tests/check_pyodide.cjs dist/packages/manimcanvas-*-py3-none-any.whl
done
```
