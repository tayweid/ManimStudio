# One set of mobjects for notebooks and ManimStudio

2026-12-19. This updates the install priorities in
[the plotting plan](plot_package_plan.md) and [the notebook plan](notebook_and_plot_plan.md).
Make the graphics library usable by students before expanding the
[regression API](model_plots_plan.md).

## What a student writes

```python
from manims import lm, plot

model = lm("wages ~ education", df)
figure = plot(model)
figure
```

The last expression displays the figure in a notebook. A script can call
`figure.save("wages.svg")`. A plot is a VGroup. It uses the same coordinate
system, layout methods and output path as a drawing made by hand.
`manims.plotting` remains available to existing callers.

An instructor can put those exact construction lines in a scene and add
time. The explicit animation import also works alongside the graphics API.

```python
from manims import lm, plot
from manims.animation import Scene, add, play, Create

@Scene
def Wages():
    model = lm("wages ~ education", df)
    figure = plot(model)
    add(figure.axes, figure.labels, figure.points)
    play(Create(figure.line))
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

The proposed base wheel exports graphics through `from manims import *`.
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
the runtime and exercises the graphics star import. This tests the proposed
layout, not installation of a published wheel. The test still has development
dependencies available. Text construction still needs ManimPango.

The animation module reuses the root's export table. The source map
recognizes explicit module imports such as `import manims.animation as anim`,
including `anim.Scene()` in flat files and `anim.pause()` at a checkpoint.
The loader resolves all advertised names for scenes with implicit imports.

Notebook previews use the configured camera background without constructing
a camera. SVG file output stays transparent by default. Knuth's Python
session and IPython can consume the same SVG. The light page theme and
browser installation checks remain ahead.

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
