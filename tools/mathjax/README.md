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

## Pyodide wheel

Portable equations always use the Python `quickjs-ng` binding. For the
browser distribution, build that same dependency for the target Pyodide
ABI. This is a packaging step for maintainers. It needs no changes to the
host's JavaScript, security policy or notebook cells.

Start at the repository root with a [graphics wheel](../../RELEASING.md#build-the-packages-locally)
in `dist/packages`. The following commands use the 0.28.3 compiler kit
for the [2025.0 ABI](https://pyodide.org/en/stable/development/abi.html).
The first build downloads a cross-compiler into a temporary directory.

```sh
work=$(mktemp -d)
export PYODIDE_XBUILDENV_PATH="$work/xbuild"
uvx --python 3.13 --from 'pyodide-build[resolve]==0.39.4' pyodide xbuildenv install 0.28.3
uvx --python 3.13 --from 'pyodide-build[resolve]==0.39.4' pyodide build 'quickjs-ng==0.18.0.2' -o "$work/bindings"
uv run --script tools/build_pyodide.py dist/packages/manims-*-py3-none-any.whl "$work"/bindings/quickjs_ng-*-pyemscripten_2025_0_wasm32.whl
```

The helper embeds the binding and its license notices in a second
`manims` wheel with the standard `pyemscripten_2025_0_wasm32` tag.
Keep the QuickJS version, wrapper and engine notices in sync when
updating the pinned dependency. Only the resulting `manims` wheel
belongs in the candidate directory.

Test installation by name with the universal and browser wheels together.
Pyodide 0.29.5 ships a `micropip` that selects this tag. The older
0.28.3 installer misses it. Verify with `m.MathTex` on a page without MathJax and
compare the resulting `_repr_svg_()` to the same equation constructed
inside `m.portable_text()` on desktop Python.
