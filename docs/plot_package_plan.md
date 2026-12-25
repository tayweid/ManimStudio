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

Built on 2026-11-28, with flexplot's rules read from its source
(github.com/dustinfife/flexplot, `R/flexplot.R` and its helpers). Taylor:
"if there's an easy way to copy flexplot for this, that would be great. i
want arbitrary models to eventually be included, including interaction
terms and such."

| Formula | Picture |
| --- | --- |
| `y ~ 1`, numeric `y` | a histogram: half as many bins as distinct values, thirty at most |
| `y ~ 1`, categorical `y` | bars of counts, the most common first |
| `y ~ x`, numeric `x` | scatter with a loess curve and its band |
| `y ~ x`, categorical `x` | jittered points, each level's median and quartiles, levels in order of their medians |
| `y ~ x + g` | the same coloured by `g`, a curve for each group (or its centres joined), a legend |
| `... \| a + b` | a panel per level: `a` across, `b` down, on shared axes |

The rules, as flexplot has them:

- **Roles by position.** The first variable after `~` is the x axis, the
  second is colour, the first after `|` is panel columns and the second
  panel rows.
- **A numeric variable in a colour or panel slot is binned**: three
  equal-count bins (`bins=`), labelled "low-high".
- **A number with fewer than five distinct values is categories**, in
  its own order.
- **`method=`** is the curve through a numeric x: `"loess"` (the default,
  local quadratics over three quarters of the points), `"lm"`,
  `"quadratic"`, `"cubic"`.
- **`se=`**: the band shows for one curve and not for several, unless
  asked.
- **`spread=`** marks a categorical x's levels: `"quartiles"` (median and
  quartiles), `"stdev"`, `"sterr"`.
- **Each group and each panel gets a curve of its own.** No curve is
  shared.

### Models

Rewritten 2026-12-24: `model_plots_plan.md`, "What is built", describes how
a model is drawn now. The two paragraphs below are as of 2026-11-28; since
then what a plot does not show is averaged over the sample, and `plot(m)`
chooses by the model's interactions.

`plot("y ~ x + g | a", data, model=m)` draws a fitted model's predictions
in place of the plot's own curve (flexplot's `compare.fits`). A model is
anything with `predict(table)`, which a statsmodels formula result is, or
a plain function of a table. The plot asks it along the x axis in each
group and panel, a binned variable at its bin's mean, and every column
the plot does not show held still: a number at its mean, anything else at
its first value. An interaction shows as lines of different slopes.

`lm("wage ~ educ * union + region", data)` is the one fitter that lives
here: least squares with numpy, by a formula with `+`, `:` and `*`,
categories coded as indicators against their first level. It is there so
a model with an interaction can be fitted and drawn with nothing else
installed. `plot(m)` for one of these chooses the plot's formula by
flexplot's rule: numeric predictors first, then the categories with the
most levels; the first on the axis, the next two as panels, a fourth as
colour.

### What of flexplot is not here

Built 2026-12-24: the logistic curve for an outcome of two values, two
models on one plot, a model's band, `sample`, paired rows (`unit=`),
`visualize()`'s residual plots, added-variable and partial residual plots.
Left:

- The association plot, a categorical outcome of several levels against a
  predictor. It says so.
- `ghost.line`, the reference panel's curve repeated in the others.
- `method="rlm"`, `"poisson"`, `"Gamma"` as curves of the plot's own (a
  fitted one is drawn); `plot.type` density and boxplot.

Where this departs from it:

- A model's predictions are asked for on an even grid of the x axis.
  flexplot predicts at the observed rows and averages within bins.
- `sterr` divides by the square root of n. flexplot's code divides by
  n - 1.
- A panel's first variable is always columns. flexplot's automatic
  formula for a model puts its second-ranked predictor on rows; here it
  is the first panel variable.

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

1. The SVG writer for `VMobject`s, with `save`. Done 2026-11-27, and held
   to the renderer pixel for pixel since 2026-11-28 (resvg, a development
   dependency).
2. `plot("y ~ x", df)` as a mobject with named, keyed parts. Done
   2026-11-27.
3. The other cases, groups and panels, by flexplot's rules. Done
   2026-11-28.
4. `plot(..., model=m)`, `lm` and `plot(m)`. Done 2026-11-28.
5. Models read whole, their pictures by kind, `TransformPlot` and the light
   theme (`save(..., light=True)`). Done 2026-12-24
   (`model_plots_plan.md`).
6. Left: images in the SVG writer, and the list under "What of flexplot is
   not here".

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
- Not a full port of flexplot: its formula and defaults, not every option.

## Open questions for Taylor

1. Which of "What of flexplot is not here" the lectures need first.

Settled: the default curve is loess, flexplot's (2026-11-28). The points
are separate `Dot`s at every size, since only separate dots animate one by
one; a `DotCloud` option waits for a dataset that needs it. `plot` and
`lm` are exported by `from maniml import *`.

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
