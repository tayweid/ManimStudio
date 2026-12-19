# One set of mobjects for notebooks and ManimStudio

2026-12-19. This updates the install priorities in
[the plotting plan](plot_package_plan.md) and [the notebook plan](notebook_and_plot_plan.md).
Make the graphics library usable by students before expanding the
[regression API](model_plots_plan.md).

## What a student writes

```python
import manims as m

model = m.lm("wages ~ education", df)
figure = m.plot(model)
figure
```

The last expression displays the figure in a notebook. A script can call
`figure.save("wages.svg")`. A plot is a VGroup. It uses the same coordinate
system, layout methods and output path as a drawing made by hand.
`manims.plotting` remains available to existing callers.

An instructor can put those exact construction lines in a scene and add
time. The explicit animation import also works alongside the graphics API.

```python
import manims as m
import manims.animation as anim

@anim.Scene
def Wages():
    model = m.lm("wages ~ education", df)
    figure = m.plot(model)
    anim.add(figure.axes, figure.labels, figure.points)
    anim.play(anim.Create(figure.line))
```

Both examples assume the same data frame `df`. The scene runs in ManimStudio.
There is no implicit live scene in a notebook.

## Boundaries

* **Objects** own geometry, style, layout, groups and identity. Constructing
  a shape, transforming it in place or fitting and drawing a model must work
  without importing scenes, animation, camera, audio, viewer or GPU code.
  Keep the same classes and module paths for checkpoints and saved code.
* **Stills** traverse those objects and write SVG. No camera, window, native
  mesh helper or background process. Keep checking the common 2D features
  against rendered pixels. Make page colors a display choice so displaying a
  figure never changes its authored colors.
* **Animation** adds a clock, scene state, playback and checkpoints.
  Describing a change with `.animate` needs no graphics device. A renderer
  needs one when drawing frames. Preserve headless simulation and replay.
* **Coverage** is separate from construction. The current SVG writer supports
  flat vector objects and dot clouds. Images, perspective, depth, shaded
  surfaces and custom shaders need explicit coverage decisions and tests.
  Report unsupported output instead of silently flattening geometry.

## Import compatibility

Python resolves every name in `__all__` during a star import. A lazy package
alone cannot make `from manims import *` both skip animation imports and
bind the real `Scene` class. Existing scene modules use that class at import
time, even outside the CLI. Preserve their full star import on the Studio
install. Include `plot` and `lm` there too.

The base wheel exports graphics through `from manims import *`.
The Studio install adds the legacy animation names to that list. Decide
availability from the packaged runtime, never from whether a GPU is present
or which module happened to load first. Named graphics imports and
`import manims as m` work identically in both environments. No
`manims.static` or global mode switch. Use `import manims.animation as anim`
for qualified calls, or import names directly from it.

### Phase 1 status

The checkout still installs the full environment. Graphics imports load
their providers on first access. The root checks for the `scene` package
on its own path when building `__all__`. A test copies the package without
the runtime and exercises the graphics star import. The installed wheel
test also resolves every graphics name in a clean environment.

The animation module reuses the root's export table. The source map
recognizes explicit module imports such as `import manims.animation as anim`,
including `anim.Scene()` in flat files and `anim.pause()` at a checkpoint.
The loader resolves all advertised names for scenes with implicit imports.

Notebook previews use the configured camera background without constructing
a camera. SVG file output stays transparent by default. Knuth's Python
session and IPython can consume the same SVG. The light page theme
remains ahead.

### Phase 2 status

The notebook package layout uses portable text automatically. A Studio
installation keeps Pango for text and the existing compiler and dvisvgm
for LaTeX. Missing ManimPango selects portable typography. Missing TeX
tools select portable math. A native rendering error still surfaces so a
broken scene cannot change fonts silently.

To reproduce the notebook look in Studio, put just the construction lines
in a local `with m.portable_text()` block. It applies to tick labels,
numbers and equations created inside the block. Its scope is local to the
current execution context. The same objects can later be animated outside
the block. Here is a complete example with illustrative data.

```python
import manims as m

data = {"education": [10, 12, 13, 14, 15, 16, 18, 20],
        "wage": [14, 17, 19, 18, 21, 20, 22, 28]}
model = m.lm("wage ~ education", data)
b = model.coefficients
with m.portable_text():
    figure = m.plot(model)
    equation = m.MathTex(
        rf"\widehat{{\text{{wage}}}} = {b['(Intercept)']:.2f} + {b['education']:.2f}\,\text{{education}}",
        color=m.YELLOW, font_size=36,
    )
    title = m.Text("Wages and years of education", font_size=40)
    drawing = m.VGroup(title, equation, figure).arrange(m.DOWN, buff=0.24)
drawing
```

**What stays identical.** Display, export and animation reuse the same
geometry. The portable fonts are fixed across machines. The original
Studio fonts still depend on the host. Rebuilding old Times New Roman
or TeX labels with the portable fonts will change their outlines. For an
exact still of an existing scene, save its SVG on the original machine.
To recreate the portable geometry in Studio, use the block above.

* Plain `m.Text` and plot labels use [fontTools](https://fonttools.readthedocs.io/en/latest/ttLib/ttFont.html)
  with bundled [Tinos](https://ctan.org/pkg/tinos). [Go Mono](https://ctan.org/pkg/gofonts)
  handles code. The font notices ship in `manims/fonts`. The portable path
  supports simple left-to-right text, accents, kerning, bold and italic,
  explicit newlines, alignment and basic styled spans. Use Pango for
  system fonts, complex shaping, ligatures, wrapping and richer markup.
* `m.MathTex(r"\hat{y}_i = \beta_0 + \beta_1 x_i")` uses the
  [MathJax SVG renderer](https://docs.mathjax.org/en/stable/output/svg.html)
  and its TeX outlines. It supports common LaTeX math, including
  fractions, sums, roots, accents, subscripts, aligned equations and
  matrices. An augmented matrix can use a rule between columns,
  as in `\begin{array}{cc|c}`.
  `m.Tex(r"Hourly wage $w_i$")` mixes prose and math. `m.Text("$15")`
  keeps the dollar sign literal. Custom templates, preambles and full
  LaTeX typesetting still need the Studio toolchain.

**One portable renderer.** The first portable equation loads the packaged
MathJax program into a thread-local QuickJS context. Each formula gets
fresh TeX definitions. The input string is a function argument, and the
resulting SVG becomes ordinary mobject paths. A notebook only needs to
display the resulting SVG. There is no page script, font download or
notebook-specific rendering code.

The same `quickjs-ng` Python binding runs on CPython and Pyodide. The
graphics wheel declares [which QuickJS build to install](../tools/mathjax/README.md#quickjs-for-pyodide).
The renderer never needs to identify the notebook host.

**Animating a term.** Use `isolate=` to label complete terms at construction.
This works with both renderers and avoids a second lookup when animating.
For example, in a Studio scene you can rename a numerator while keeping
the fraction bar and denominator in place.

```python
before = m.MathTex(r"\frac{x_i}{n}", isolate="x_i")
after = m.MathTex(r"\frac{y_i}{n}", isolate="y_i")
self.add(before)
self.play(m.TransformMatchingTex(before, after, key_map={"x_i": "y_i"}))
```

You can also select the original paths with `before.get_part_by_tex("x_i")`.
Select a whole command and its arguments when they form one term, such as
`\hat{\beta}_1`. The two renderers may draw individual paths in a different
order, especially around limits on large operators.

**Verification.** The notebook tests cover a runtime-free source tree and
a separate environment without the native dependencies. The Linux CI job
uses the latter. For cross-platform checks, run the same cells inside
Knuth's Pyodide session and desktop Python with portable typography.
Compare the SVG bytes, then rasterize both with the same renderer. Different
rasterizers can antialias the same outline differently.

For a change to Studio typography, run the helper with an empty cache
against the old checkout first, then compare in the new checkout. Keep
the host, fonts, GPU and TeX installation fixed. The helper compares
individual SVG files and every RGBA pixel of the rendered frames,
including intermediate frames of `Write`.

```sh
python -m tools.check_studio_text --record /tmp/studio-before
python -m tools.check_studio_text /tmp/studio-before
```

### Phase 3 status

The [release build](../RELEASING.md#build-the-packages-locally) produces
one universal graphics wheel and a separate Studio wheel. Only the
QuickJS dependency needs WebAssembly builds. The candidates are local.
Installing by name in a public notebook still depends on publication.

| Install | What it provides |
| --- | --- |
| `pip install manims` or Colab `%pip install manims` | 2D graphics, plots, SVG, portable text and math. Python installs QuickJS as a dependency. |
| `import manims as m` in Knuth with Pyodide 0.29.5 | Knuth can install the same graphics wheel on import. Its installer selects the WebAssembly build of QuickJS. |
| `pip install 'manims[studio]'` | The same graphics package plus the matching `manims-studio` wheel with scenes, animation, cameras, CLI, viewer and native mesh helper. |

Each file belongs to one distribution. Removing the Studio companion
leaves the drawing classes and plots installed. Restart Python after
changing the install so it rebuilds the export list. The `gl` and `webgpu`
extras still include Studio. The app and editable checkout keep using the
complete source tree and locked environment.

The graphics package keeps `isosurfaces` for 2D implicit curves. Native
mesh triangulation needs the Studio extra. A request for `.animate` in
a graphics install reports how to add Studio before creating a target.
The Studio wheel pins ManimPango to the app lock because a newer release
changed glyph paths and intermediate animation frames in the comparison.

Use a fresh environment for each install. The Linux job exercises the
student wheel outside the repository. The macOS job checks both wheels
together and removes the companion. The release workflow tests installation
by name in Pyodide 0.29.5 and 314.0.8. During local browser validation the
Knuth kernel resolved `manims` from a test index and all 33 equation SVGs
matched desktop Python. Test the public package in Colab after the first
release so the check uses the same one-line install students will use.

### Compatibility review

Keep a single list of providers for lazy names. The animation package
must itself be safe to initialize while a scene imports one of its
submodules. Resolve the existing CE wrappers (including `Rotate` and
`Write`) and bind the CE config object after loading the configuration
module. The CLI also supplies names outside the star list, including
`np` and `TexText`. Check a file with no imports in a fresh process.
In Knuth, inspect only the last expression for an SVG representation.
Save its displayed drawing through the existing unnamed figure mechanism.

## Migration and checks

1. **Separate imports.** Make the root light and load the animation API
   on demand. Keep ordinary classes, CE aliases and the `maniml` shim.
   Resolve the whole scene namespace explicitly in the loader, including
   for files without imports. Test in fresh interpreters with runtime
   imports forbidden, then animate the same objects in a full installation.
   Exercise the CLI, scene discovery, checkpoints, viewer and renderer
   suites on every change to this boundary.
2. **Portable text.** Share glyph outlines and metrics across both paths.
   Prototype a bundled, redistributable font and fontTools for common text
   and plot labels. Check spacing, accents, symbols, layout and output on
   macOS, Linux and Pyodide. Keep complex shaping, markup and TeX requirements
   explicit. Protect existing scene typography while measuring parity.
3. **Lightweight install.** Build a Python wheel for `manims` and prototype
   `manims[studio]` with the runtime and native Lyon build outside the base
   wheel. Extras only add dependencies. Audit transitive imports such as
   earcut and isosurfaces. Check clean installs, including a real Colab cell
   and Pyodide, and run graphics tests with the runtime absent. Keep the
   desktop app fully provisioned and test its pinned engine requirements.
4. **Notebook presentation.** Give white and dark pages readable defaults.
   Check sizing, accessibility, transparent file exports, images and the
   notebook fallback for unsupported objects. Compare identical objects
   before and after display.
5. **Knuth.** Start the independent SVG display change alongside phase 1.
   Use the last value's `_repr_svg_` through Knuth's existing figure path,
   preserving matplotlib, text fallback, sanitization and saved outputs.
   Test the same cell locally and in the browser once the wheel is portable.
6. **Compatibility before rollout.** Run both install configurations in CI.
   Check that a scene written before this split still plays, rewinds,
   reloads and exports. Keep a fixture going from notebook SVG to animated
   mobject without rebuilding the figure. Only then resume model features.
