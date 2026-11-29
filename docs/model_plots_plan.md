# Plots that follow the model, not only the data

Written 2026-11-28, against `main` at `a1e3560` (plot() follows flexplot).
Read `plot_package_plan.md` first: this is what comes after it.

## Why

`plot()` copies flexplot's formula and defaults. Taylor, 2026-11-28: "i'm a
little worried flexplot doesn't do it always the way we would want when
building linear model." And, of a numeric outcome alone: "what if i want a
stripplot for y ~ 1 numeric? that seems a little more natural, with it on the
vertical."

The worry holds. flexplot is built for looking at data before a model is
chosen. Several of its defaults work against a lecture that builds and
teaches one particular linear model. This file says where, and what to build.

What is said of flexplot's behaviour here was read from its source on
2026-11-28 (`R/flexplot.R`, `compare.fits.R`, `visualize.R` and their
helpers). What is said of what a regression lecture needs is judgment, and
Taylor's to correct.

## The principle

Keep flexplot's formula for giving each variable its role. That is the part
worth copying, and it carries over unchanged. Then let two things set the
defaults:

- **`plot(formula, data)` explores.** It stays flexplot's: a smoother, medians
  and quartiles, a curve of its own for every group. Nothing is assumed about
  a model.
- **`plot(m)` and `plot(formula, data, model=m)` show a model.** Everything on
  the plot that can come from the model does.

## Where flexplot's defaults disagree with a linear model

Each of these is true of `plot()` today when no model is given, because it is
true of flexplot.

| Default | Why it is wrong for a model | With a model |
| --- | --- | --- |
| The curve is loess | The picture shows a smoother and the table shows a line | Built: the curve is the model's |
| Each group and panel has its own fit | That is the fully interacted model, shown without being named. Parallel lines and an interaction look alike | Built: the lines are the model's, so an additive model draws parallel lines |
| A categorical x shows medians and quartiles | A regression on indicators estimates means | Half built: the model's predictions are joined, but no mark stands at each level |
| Levels are ordered by their median | A model has a reference level and an order of its own | Not built: the order is still the data's |
| A numeric moderator is cut into three bins | The bins depend on the data, and a continuous interaction becomes three unrelated lines | Half built: the model is asked at each bin's mean |

## What to build

In the order a regression lecture would use them.

### 1. A numeric outcome alone, as a strip

Written on 2026-11-28 and not committed: `plot("wage ~ 1", df, kind="strip")`
in `maniml/plotting/plot.py`. It has no tests yet.

The points sit on the vertical axis, jittered sideways, with their median and
quartiles. flexplot has no such picture: for an outcome alone it offers a
histogram, a density, a QQ plot and a boxplot, all with the outcome on the
horizontal.

The strip keeps the outcome where `y ~ x` has it: the same axis, the same
scale, the same key on each point. A strip can then become a scatter by
sliding the points sideways, which is the first move of a regression lecture.

To finish: tests, a mean in place of the median when asked (see 3), and the
decision in "Open questions" on whether it is the default.

### 2. Residuals

The pieces of a regression that a lecture points at. None exists today.

- **Residual segments**: a line from each point to the fitted line, keyed by
  the point's row, so they can be drawn in one by one or all together.
- **Squared residuals**: the square on each segment, for "least squares" said
  with a picture.
- **The mean line**: the horizontal line at the outcome's mean, with its own
  segments, so total and residual variation can be set side by side.

As parts of the plot, by name: `p.residuals`, `p.squares`, `p.mean_line`.
They are made when asked for, since a plot of 200 points should not carry 200
hidden lines.

### 3. The model's own marks at a categorical x

With a model, a categorical x should show what the model estimates: a mark at
each level's predicted mean, the levels in the model's order with the
reference level first, and the gap between two levels available as a part
(`p.gaps`), since a coefficient on an indicator is that gap.

Without a model, add `spread="mean"` beside flexplot's three, for the mean
with no whisker.

### 4. The partial plot

When a control is added, flexplot draws the adjusted line over the unadjusted
points, so the line can miss the cloud. The honest picture removes the
controls from both variables first:

- residualise the outcome on the other predictors;
- residualise the plotted predictor on the other predictors;
- plot one against the other. The slope of the line through them is the
  model's coefficient on that predictor.

`plot(m, partial="educ")`, for a model from `lm`, which has the design matrix
to do it with. Each point keeps its row's key, so the plain scatter can be
animated into the partial one: the picture of "controlling for".

For a model that is only a `predict()`, this cannot be done from outside, and
it should say so.

### 5. Continuous moderators without bins

For `y ~ x + z` with numeric `z` and a model: lines at chosen values of `z`
(its mean, and a standard deviation either side, or values the caller names)
in place of bins. The model is continuous in `z`, and the plot should not
pretend otherwise. The points can stay coloured by bin, or by a gradient.

### 6. Uncertainty from the model

- A band around a model's line, from the model's own covariance. `lm` models
  have `mean_interval` already; `plot()` does not draw it for a model yet.
- A prediction interval, for a new observation, beside the band of the mean.
- A model that brings its own standard errors (robust, clustered) should be
  able to hand its band over. This needs one more optional method in the
  protocol, beside `predict(table)`.

### 7. Transformed variables

`lm("log(wage) ~ educ + I(educ^2)", df)` and a log axis. Today a term is a
bare column name. This is a formula question first (which functions are
read) and an axis question second (maniml's `Axes` and tick labels on a log
scale).

## Econ pictures flexplot does not have

Each is its own small project, and none is needed for the regression
lectures above. Listed so they have a place.

- **Binned scatter**: the mean of y within equal-count bins of x, for data
  too large to show every point. The binning in `plotting/data.py` already
  does the cut.
- **Regression discontinuity**: a separate fit either side of a cutoff, with
  the cutoff drawn.
- **Difference in differences and event studies**: group means over time,
  with the treatment date drawn.
- **Anything over time**: flexplot has no ordered x beyond a scatter.

## Rules that carry over

From `plot_package_plan.md`, unchanged:

- Everything is ordinary mobjects with named, keyed parts.
- numpy is the only compiled dependency. The statistics are written here and
  held to scipy in tests.
- The plotting code imports only the object layer, and makes text through
  `plotting/labels.py` alone.
- A model is anything with `predict(table)`. Where a feature needs more than
  that, as the partial plot does, it works for `lm` models and says plainly
  that it cannot for others.

## Build order

1. Finish the strip (tests, commit).
2. Residual segments, squares and the mean line.
3. The model's marks at a categorical x, and `spread="mean"`.
4. A band around a model's line.
5. The partial plot.
6. Continuous moderators without bins.
7. Transformed variables.

Steps 1 to 4 are small and independent. Step 5 is the one with the most to
teach with. Steps 6 and 7 can wait for a lecture that needs them.

## Non-goals

- No change to the formula's roles.
- No change to what `plot(formula, data)` draws with no model, beyond the
  strip option and `spread="mean"`.
- No second fitter. `lm` stays least squares.
- No animations in this plan. It makes the parts; the lectures animate them.

## Open questions for Taylor

1. Should a numeric `y ~ 1` be a strip by default, with the histogram as the
   option? That departs from flexplot, and it suits the lectures.
2. With no model given, should `plot("y ~ x", df)` stay loess, or should the
   default be the least-squares line, since that is what the course fits?
3. For the partial plot: the name of the argument, and whether the axes are
   labelled as residuals ("educ, given union and region").
4. Which of the econ pictures comes first, if any.
