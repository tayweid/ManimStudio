# Plots that follow the model, not only the data

Written 2026-11-28, against `main` at `a1e3560` (plot() follows flexplot).
Read `plot_package_plan.md` first: this is what comes after it.

Everything under "What to build" was built on 2026-12-24, and most of what
flexplot has beyond it. "What is built" below describes it as it is; the
sections after it are the plan as written.

## What is built

`plot(m)` takes a fitted model, statsmodels' or `lm`'s, and draws its data
and its line. `manimcanvas/plotting/fitted.py` reads the model (its columns,
its terms and which it lets interact, the rows it used, its design matrix
and covariance), and `checks.choose` picks the picture:

| The model | The picture |
| --- | --- |
| `y ~ 1` | every point, the mean and its interval |
| `y ~ g`, two groups | two columns of points, the means joined, the difference bracketed |
| `y ~ g`, more groups | a mean and interval at each, the baseline first |
| `y ~ x` | the scatter and the line; on a log axis for `np.log(x)` |
| `y ~ x + g`, `y ~ x * g` | the number on the axis, a coloured line for each group |
| `y ~ g * after` | the four means, and where the treated would have gone. A few far points do not set the axis: up to one in twenty may be left out, and the plot says how many |
| `y ~ year * t + x`, only the year interacting | the years on the axis, or the periods counted from an event where the model has those |
| `y ~ g * x * h` | the third variable in panels, since it changes the picture |
| `y ~ x + firm`, many firms | both variables with each firm's own level taken out, the slope within them |
| anything more | held still, and named on the outcome's axis: "adjusted for" |
| a logit or a probit | curves of probability, with the shares they should pass near |

`plot(m, "educ + union")` names the variables instead. `kind=` asks for
another picture:

| `kind` | What it is |
| --- | --- |
| `"partial"` | a picture for each piece of the model no term joins to another (Fife and Mendoza's visual partitions): partial residuals, the model's line and a loess |
| `"added"` | outcome and predictor with the controls taken out of both; the slope is the coefficient. For two models, what the added terms change against what the smaller one missed |
| `"controls"` | one predictor before the controls and after, on one scale |
| `"effect"` | the difference one variable makes, along another; each year against the one left out; or every variable's at once. A number's is the average of the rows' own slopes (the average marginal effect), so age beside age squared has one. Where a term jumps, as `I(educ >= 16)` does, it is what one more does, taken half a unit either way |
| `"residuals"`, `"qq"`, `"diagnostics"`, `"lag"` | what the model left over. Under a logit or a count, the means of the residuals in bins, with the bounds the model's own chances give them |
| `"coefficients"` | estimates and intervals, of one model or several |
| `"test"` | t, F or z on its distribution when nothing is there |
| `"variation"` | what share of the variation each model explains |
| `"mse"` | the squared error at other values of a coefficient |

Options that go with them: `gap=12` (the difference between two lines, at an
x), `at={"educ": 12}`, `prediction=`, `residuals=`, `squares=`, `mean=`,
`zero=`, `means=` (binned means), `unit=` (join a unit's rows),
`point_names=`, `labels=` and `levels=`. `TransformPlot(p, q)` moves one plot
into another, each row's point to its own new place. An option a picture has
no use for is an error (`plot.USES`, `pictures._NO_USE`), and so is a name
the model does not have. `at=` holds a variable at one value; a list in it
chooses the values of a number in the colours or the panels. An expression
is a scale on the axis, and in a colour or a panel the column it reads. One
`labels=` dictionary, or one order of `levels=`, may serve
every plot of a lecture; only a name that misses a variable by its capitals
is refused.

The rules behind the pictures:

- **What is not shown is averaged over**, not set to its mean or its first
  value: the line is the model's prediction for the sample as it is. In a
  linear model that is each hidden column of the design at its mean, so
  age's square is at the mean of the squares. With a logit's link it is the
  mean of the rows' own probabilities, and its interval is made on the
  link's scale.
- **A line is the model's or it is not drawn.** The line is rebuilt from the
  design, so it is checked against the model's own fitted values. A table
  changed since the fit raises.
- **A point is adjusted for what is not shown.** It stands at the line plus
  its own residual, so the distances in the picture are the model's. With
  nothing hidden the points are the data.
- **The errors are the model's own.** Robust, clustered, autocorrelated and
  weighted fits keep theirs in every band, interval and test.
- **What the rows do not decide is left out, and said.** A state beside its
  own stores' indicators has no effect to draw, and an empty cell of an
  interaction no mean. A robust error has nothing to say of a row that has a
  coefficient to itself, so what rests on that row has no interval and no
  test. More terms than there are clusters are not tested together, and a
  model with no constant is not stacked on one that has it: their R² are
  shares of two totals.
- **A row of no known unit is a unit by itself.** It is joined to no other,
  and is in no pair of `kind="lag"`, which asks for `unit=` where a time is
  seen twice.
- **Two models are compared on the rows both used.** With missing values
  they are fitted again on those first, as an F test needs.
- **Past 3,000 rows, 2,000 are drawn**, and the plot says so. The fits use
  every row. With `unit=`, whole units are drawn.
- **A line under the plot says what a reader has to be told**: what the dot
  and bar are, how many rows a log left out, what an average runs over.

Chosen without Taylor, each a small change to undo:

1. A numeric `y ~ 1` is a histogram for data and a strip for a model.
2. With no model the curve is still loess.
3. The partial plot of this plan is `kind="added"`; `kind="partial"` is
   the partial residual plot. Axes read "educ, after union, region".
4. A 0/1 column is two groups, without `C()`. Any other number is a number.
5. Red is a model, blue a curve of the data, green a residual, yellow a
   difference.
6. A number in the colours of a model's picture is drawn at its mean and a
   standard deviation either side, or at its lowest or highest where that is
   past them, each point with the nearest. Data alone
   is still cut into three equal groups. Years are written whole.
7. A slope beside a category of more than eight levels is drawn within the
   levels by default. `plot(m, "x")` is the picture before them.
8. Without a model, a date seen many times gets the line of its means.
9. Up to ten colours, then an error that suggests panels or fewer levels; up
   to sixty names along an axis.
10. Categories that have an order (years, quarters, age bands, low to high)
   keep it in a model's picture. Only the others have the baseline first.
11. Categories that are years with uneven gaps are not joined by a line,
   which would bend where the model's does not. `kind="effect"` puts each
   year in its own place.
12. Models of different outcomes can share a `"coefficients"` or an
   `"effect"` picture, named by their outcomes; the axis then says "each
   model's own outcome".
13. Past 2,000 rows a loess is of neighbours averaged into about 1,000
   groups, and beside a pile of points at one x it is held back from
   shooting off.

Left: regression discontinuity (a fit either side of a cutoff) and models
of an outcome with several categories. "Event studies" are `kind="effect"`
of a model with a category of periods, against the period it leaves out.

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
