# Plots, built from maniml's own objects

Written 2026-11-26. Rewritten 2026-11-27 after a second review with Taylor,
against `main` at `4ae9450`. Read `notebook_and_plot_plan.md` first.

The first version of this file planned a separate pure-Python package named
`anscombe`, with its own marks, layout and text, published to PyPI, and a
bridge into maniml. That is set aside. "What changed" at the end says why.

## Goal

Taylor, 2026-11-27: "I want it to be built off the basics of maniml's
animation engine, but for static frames, much like how we build static frames
already. but in a way that doesn't require all the heavy machinery for
animations, if that's possible. that's the goal."

And the constraint, the same day: "i don't want to make any decisions that
block or make harder students being able to run it themselves."

So:

- `plot("wage ~ educ", df)` returns ordinary maniml mobjects. It shows a
  statistical model with its data, as flexplot does: "to be able to visualize
  statistical models like flexplot, better than lmplot".
- The same object animates in a scene and draws as a still picture with no
  scene, no viewer and no GPU.
- It is for Taylor's lectures first. Students installing it comes later, and
  nothing here may make that harder.

## Why this is possible

Measured on Taylor's Mac, 2026-11-27, in maniml's own environment: axes, 50
dots, a fitted curve and a text label, built from `Axes`, `Dot`, `ax.plot`
and `Text` with no scene running, took about 400 ms including
`import maniml`. Nothing under `maniml.web` was loaded, and neither `wgpu`
nor `websockets`.

The objects are already light. What is heavy is drawing them: a still goes
through the WebGPU renderer and the Lyon helper today. So the missing piece is
a second, small way to draw.

## The two pieces

### 1. An SVG writer for mobjects

A function that turns mobjects into SVG text, with no renderer.

- A `VMobject`'s points are quadratic Béziers stored anchor, handle, anchor.
  SVG's `Q` path command draws them one for one.
- Fill and stroke colour and opacity carry across directly. Stroke width
  matches maniml (Taylor, 2026-11-27: "match maniml"): read the unit
  conversion out of the renderer (`stroke.wgsl` and the camera's frame), so a
  still and the viewer agree on line weight, and hold it with the comparison
  test.
- Draw order is the renderer's: `assemble_draw_batches` in
  `maniml/utils/family_ops.py`.
- The frame becomes the `viewBox`: 8.0 units high, origin at the centre, y up.
- Text and Tex are already paths, so they need nothing special.
- `DotCloud` becomes circles. An image becomes an `<image>`. Surfaces and
  other 3D objects are refused with a clear message. This is for flat figures.
- A light theme for a white page comes from `maniml/utils/print_colors.py`,
  which already moves a dark-background scene onto white for the print stills
  and imports only numpy.

What it offers:

- `save("name.svg")` on a mobject or group, for course materials.
- `_repr_svg_`, so a notebook that honours it shows the object. Knuth does not
  today (see "Knuth" below). That is not needed for lectures.

Hold it to the renderer with a test: draw a few fixtures both ways, rasterise
the SVG in the test environment, and compare within a tolerance. The
rasteriser is a development dependency only.

### 2. `plot()`

Built on what maniml has: `Axes`, `NumberLine`, `Dot`, `DotCloud`, `Text`,
`VGroup`.

```python
p = plot("wage ~ educ", df)          # scatter with a fitted line
q = plot("wage ~ educ + union | region", df)
q.next_to(p, RIGHT)
p.line.set_color(RED)
p.save("wage.svg")
```

- **The formula follows flexplot.** `y ~ x` puts `x` on the axis. `+ z` adds a
  second variable as colour and one line per group. `| w` splits into panels.
- **Parts have names.** `p.points`, `p.line`, `p.axes`, `p.labels`, so a part
  can be restyled or animated by name.
- **Parts have stable keys**, such as `("point", row)` and `("line", group)`.
  A later animation can then move one plot into another by matching keys.
  Keys cost nothing now and cannot be added cleanly later.
- **A figure is a group.** Combining plots is `VGroup(p, q)` after positioning
  them, as with any mobjects.

The first version covers five cases:

| Formula | Picture |
| --- | --- |
| `y ~ 1` | the distribution of `y`: a histogram, or bars if categorical |
| `y ~ x`, numeric `x` | scatter with a fitted line and its band |
| `y ~ g`, categorical `g` | jittered points with each group's centre and interval |
| `y ~ x + g` | scatter coloured by group, one line per group |
| `... \| w` | any of the above, one panel per level of `w` |

Then `plot(model)` for a fitted model: the same pictures, with the model's own
predictions in place of the default line.

Rules that come from maniml's dependency list (`DECISIONS.md`, "The dependency
trim"):

- **pandas is accepted, never required.** Take anything that gives a column by
  name: a DataFrame, a dict of arrays, a numpy structured array. Never import
  pandas at module top.
- **Fitting is least squares with numpy.** Where an interval needs a
  distribution quantile, write the small routine and hold it to scipy's numbers
  in the tests, as `tests/test_trimmed_dependencies.py` does. scipy stays a
  development dependency.
- **A fitted model object from elsewhere is drawn, not refitted.** A scene
  whose header names statsmodels can fit with it and hand the result over.
- **No formula library.** The grammar is small.

**The points are one kind of object at every size.** The first version of this
file switched from separate `Dot`s to one `DotCloud` at 1,000 points. An
animation written against one breaks on the other when the data grows, so
pick one. Recommended: separate `Dot`s, since teaching datasets are small and
only separate dots animate one by one, with `DotCloud` chosen by an explicit
argument. Measure on the Mac first. The only timing on record is from Linux:
1,000 `Dot`s in 190 ms and 10,000 in 2.4 s.

## Keeping student install open

Lectures come first, so nothing is published and there is no second package.
These five rules keep the later step small. Each is cheap now and expensive to
retrofit.

1. **The plot code and the SVG writer import only the object layer.** Never
   `maniml.scene`, `maniml.web`, the camera or the renderer. A test imports
   them in a fresh interpreter and checks what was loaded, the way
   `tests/test_headless_import.py` already does.
2. **Labels go through one function.** `manimpango` has no Linux wheel, which
   is what keeps maniml off Colab. It is imported in exactly one file,
   `maniml/mobject/svg/text_mobject.py`. `plot()` makes every label through a
   single helper, so a second text route (outlines read with fontTools, which
   maniml already depends on) can replace it without touching the plot code.
3. **No new compiled dependency.** numpy only. This also keeps Pyodide
   possible, which is what Knuth's hosted mode runs.
4. **The SVG path never needs the Lyon helper or `wgpu`.** A pure-Python wheel
   of the object layer could then be built without Rust.
5. **The object displays itself.** `plot()` returns a value with
   `_repr_svg_`. No hidden current figure, no `show()`.

What student install would then take, when it is wanted. None of it is needed
now:

- A wheel that carries the object layer, the plot code and the SVG writer, and
  leaves out the renderer, the viewer and the app. Either maniml's
  dependencies split into a core and an extra, or a second distribution is
  built from the same source.
- A text route that works on Linux.
- A name on PyPI, and a release workflow. This is where a uv workspace and
  PyPI come in, and the only place.
- `import maniml` loads `PIL`, `pydub`, `pygments`, `mapbox_earcut`,
  `svgelements`, `isosurfaces` and `manimpango` today. All but `manimpango`
  publish Linux and Windows wheels, so trimming them is an install-size
  question, not a blocker.

## Build order

1. The SVG writer for `VMobject`s, with `save` and the comparison test.
2. `plot("y ~ x", df)`: scatter, least-squares line and band, as a mobject
   with named, keyed parts. Use it in a lecture.
3. The other four cases, in whatever order the lectures ask for them.
4. `plot(model)`.
5. `DotCloud` and images in the SVG writer, and the light theme.
6. The import test of rule 1, and the label helper of rule 2. Write these with
   step 1 and 2, not after.

## Knuth

Read from Knuth's repository on 2026-11-27 (`python/knuth/session.py`,
`python/knuth/kernel.py`):

- A cell's last expression is shown as `repr(value)`. `_repr_svg_` is not
  called.
- Figures are captured only from matplotlib's pyplot (`capture_open_figures`).
- The same session code runs in the local kernel and in Pyodide.

So a plot would not display in Knuth without a change there. With lectures
first, and scene files no longer run in Knuth's kernel (`flat_cells_plan.md`),
that change can wait for student install.

## Non-goals

- No separate package, PyPI release or uv workspace yet.
- No second object model, and no bridge.
- No matplotlib or seaborn compatibility layer.
- No interactive output such as hover or zoom.
- No 3D in the SVG writer.
- Not a full port of flexplot.

## Open questions for Taylor

1. The default line for `y ~ x`: straight least squares, or a smoother.
   flexplot defaults to loess.
2. Separate `Dot`s or one `DotCloud` for the points.
3. Where `plot` lives and whether `from maniml import *` exports it. maniml's
   namespace tracks ManimCE's, so read `tests/ce_conformance/` first.

## What changed from the first version

- **One object model.** The separate package reimplemented positioning,
  axes, ticks and text that maniml has, then held the copy to the original
  with fixtures. Building on maniml's objects removes the copy and the bridge.
- **The first animated plot comes first.** The earlier order reached it at
  step 6, after a PyPI publish.
- **The packaging went with the package.** The workspace, the
  `-e ./packages/...` export problem and the release workflow were all costs
  of the second package.
- **The name `anscombe` is unused.** Keep it in mind for the student wheel.
