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

The following commands build the version pinned in `pyproject.toml` for
Pyodide 0.28.3. Run them in a clean build directory. The first build
downloads a cross-compiler.

```sh
export PYODIDE_XBUILDENV_PATH="$PWD/xbuild"
uvx --python 3.13 --from 'pyodide-build[resolve]==0.39.4' pyodide xbuildenv install 0.28.3
uvx --python 3.13 --from 'pyodide-build[resolve]==0.39.4' pyodide build 'quickjs-ng==0.18.0.2' -o dist
uvx wheel tags --platform-tag +pyodide_2025_0_wasm32 dist/*pyemscripten_2025_0_wasm32.whl
```

Use the file with both platform tags. The additional tag lets the
`micropip` shipped with Pyodide 0.28.3 recognize the same 2025.0 ABI.
Serve that wheel alongside the other Python dependencies when testing a
browser package. Verify with `m.MathTex` on a page without MathJax and
compare the resulting `_repr_svg_()` to the same equation constructed
inside `m.portable_text()` on desktop Python.
