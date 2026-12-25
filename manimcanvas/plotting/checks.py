"""The pictures of a fitted model that are not the data with its line.

Each function here takes what `plot` read and returns a `Sheet`. By
`kind`:

- "partial": one picture for each independent piece of the model, every
  other piece averaged over, a loess of the points beside the model's line
  (Fife and Mendoza's visual partitions; component plus residual).
- "added": a predictor and the outcome with everything else taken out of
  both, whose slope is the coefficient (Frisch, Waugh and Lovell). For two
  nested models, what the added terms change against what the smaller one
  missed.
- "controls": a predictor before the controls and after them, on one scale.
- "residuals", "qq", "diagnostics", "lag": what the model left over.
- "coefficients", "effect": estimates and their intervals.
- "test": a statistic on the distribution it has when nothing is there.
- "variation": the shares of the outcome's variation each model explains.
- "mse": the mean squared error at other values of a coefficient.
"""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np

from manimcanvas.constants import DOWN, LEFT, ORIGIN, RIGHT, UP
from manimcanvas.plotting import labels as text
from manimcanvas.plotting import marks
from manimcanvas.plotting.data import (
    Variable, _text, category_labels, column, column_names, is_numeric, level_order, reorder,
    variable)
from manimcanvas.plotting.fitted import Fitted, ReadError, _names_in
from manimcanvas.plotting.formula import Formula, _pieces
from manimcanvas.plotting.marks import Categories, Entry, Frame, Legend, Numeric, Sheet
from manimcanvas.plotting.model import Factor, ModelError
from manimcanvas.plotting.pictures import (
    CURVE_NAMES, MANY_ROWS, SAMPLE_DRAWN, ModelLayer, NoLevel, Picture, along_rows, around_mean,
    for_model, point_words, read, sheet, timelike)
from manimcanvas.plotting.stats import (
    COVARIANCE_NAMES, _inverse, critical_value, equal_bins, f_density, f_quantile, f_sf, has_constant,
    left_after, normal_density, normal_quantile, rank, t_density, two_sided_p, unique,
    unit_columns)

RESIDUAL, FITTED, PREVIOUS, SIZE = ("(residual)", "(fitted)", "(previous residual)",
                                    "(size of residual)")
MANY_LEVELS = 8            # a category with more is a control, not something to show
MOST_GROUPS = 6
MANY_TIMES = 40            # but times are read in a row, along an axis


# Choosing what to show

def _levels(fitted: Fitted, name: str) -> int | None:
    """How many levels a predictor is drawn at, or None for a number."""
    if name in fitted.categorical:
        return len(fitted.baselines.get(name, []))
    values = fitted._rows_of([name])[name]
    if is_numeric(values) and values.dtype.kind != "b":
        distinct = len(np.unique(values[np.isfinite(values.astype(float))]))
        return None if distinct > 2 else distinct
    return len(level_order(fitted.data, name, fitted.rows))


def choose(fitted: Fitted, among=None) -> tuple[tuple, tuple]:
    """(predictors, panels): the picture a model gets when none is named.

    A number goes on the x axis, the first the formula names, and a
    categorical variable gives the colours: one that interacts with x
    before one that does not. In a model of categories alone a variable
    that reads as time takes the x axis, and so it does where it interacts
    and no number does: the change over time is then what the model is of.
    A third variable gets panels only where the model lets it change the
    picture, by interacting with what is shown; any other is held still
    and named in the title. A category of many levels, a set of fixed
    effects, is held still too.
    """
    if fitted.unread:
        raise ReadError(fitted.unread)
    names = list(among if among is not None else fitted.predictors)
    levels = {name: _levels(fitted, name) for name in names}
    # What takes one value in these rows has nothing to show
    names = [n for n in names if levels[n] != 1] or names
    if not names:
        return (), ()
    numbers = [n for n in names if levels[n] is None]
    small = [n for n in names if levels[n] is not None and levels[n] <= MANY_LEVELS]
    times = [n for n in names if (levels[n] or MANY_TIMES + 1) <= MANY_TIMES
             and (timelike(n) or _counts_down(fitted, n))]
    # The periods round an event before the years they fall in
    times.sort(key=lambda n: not _counts_down(fitted, n))
    joins = lambda n: any(fitted.interacts([n], [other]) for other in names if other != n)
    if numbers and not (times and joins(times[0]) and not any(map(joins, numbers))):
        x = numbers[0]
    elif times:
        x = times[0]
    else:
        pool = small or names
        x = max(pool, key=lambda n: levels[n]) if len(pool) > 1 else pool[0]
    rest = [n for n in names if n != x]
    groups = [n for n in small if n != x and levels[n] <= MOST_GROUPS]
    joined = [n for n in groups if fitted.interacts([x], [n])]
    joined += [n for n in numbers if n != x and fitted.interacts([x], [n])]
    chosen = [x] + (joined[:1] or groups[:1])
    panels = [n for n in rest if n not in chosen
              and (levels[n] is None or levels[n] <= MOST_GROUPS)
              and fitted.interacts(chosen, [n])][:2]
    return tuple(chosen), tuple(panels)


def _counts_down(fitted: Fitted, name: str) -> bool:
    """Whether a category is counted from some event: -2, -1, 0, 1."""
    if name not in fitted.categorical:
        return False
    try:
        return min(float(level) for level in fitted.baselines.get(name) or [0]) < 0
    except ValueError:
        return False


def held(models: list, at, shown=()) -> tuple[dict, dict]:
    """(values held still, values chosen for a colour or a panel) of what
    `at` gives, each checked against the column it is for. The first of
    what is `shown` is on the axis."""
    if at is None:
        return {}, {}
    if not hasattr(at, "items"):
        raise TypeError(f"at= gives a value to each variable by its name, as in "
                        f"at={{'educ': 12}}, not {at!r}")
    still, several = {}, {}
    # A function says nothing of what it reads: any column may be it
    uses = {id(f): f.predictors or column_names(f.data) for f in models}
    known = list(dict.fromkeys(n for fitted in models for n in uses[id(fitted)]))
    for name, given in at.items():
        if name not in known:
            raise ValueError(f"at={{{name!r}: ...}}: the model has no {name!r} (it has "
                             f"{', '.join(known)})")
        if shown and name == shown[0]:
            raise ValueError(f"at={{{name!r}: ...}}: {name!r} is on the axis, so it is drawn at "
                             f"every value. at= holds another variable still, or chooses the "
                             f"values of a number in the colours or the panels")
        owner = next(f for f in models if name in uses[id(f)])
        category = _levels(owner, name) is not None and (
            name in owner.categorical or not is_numeric(owner._rows_of([name])[name]))
        values = [_checked(owner, name, value, category) for value in
                  (given if isinstance(given, (list, tuple, np.ndarray)) else [given])]
        if len(values) == 1 and name not in shown:
            still[name] = values[0]
        elif not values:
            raise ValueError(f"at={{{name!r}: []}} gives no value")
        elif name not in shown:
            raise ValueError(f"at={{{name!r}: {list(given)}}}: a list chooses the lines drawn for "
                             f"a number in the colours or the panels, and {name!r} is in "
                             f"neither: name it after the variable on the axis, as in "
                             f"plot(model, '{next(n for n in (*shown, *known, 'x') if n != name)}"
                             f" + {name}', at=...)")
        elif not isinstance(given, (list, tuple, np.ndarray)):
            raise ValueError(f"at={{{name!r}: ...}} holds {name!r} still, and it is shown. "
                             f"Give a list to choose the values of a colour or a panel")
        elif category:
            raise ValueError(f"at={{{name!r}: ...}}: {name!r} is a category, and every level of "
                             f"it is drawn")
        else:
            several[name] = values
    return still, several


def _checked(fitted: Fitted, name: str, value, category: bool):
    """A value a variable can be held at, as the model's data has it."""
    if category:
        own = fitted._rows_of([name])[name]
        labels, _ = category_labels(own)
        places = np.flatnonzero(labels == _text(value))
        if not len(places):
            raise ValueError(f"{name!r} has no level {value!r} (it has "
                             f"{', '.join(level_order(fitted.data, name, fitted.rows))})")
        return own[places[0]]
    if isinstance(value, (bool, np.bool_)):
        value = int(value)
    if not isinstance(value, (int, float, np.number)) or not np.isfinite(value):
        raise ValueError(f"at={{{name!r}: {value!r}}}: {name!r} is a number, and this is not one")
    return value


def same_outcome(name) -> str:
    """An outcome's name as two libraries would both write it."""
    name = re.sub(r"""Q\(\s*(['"])(.+?)\1\s*\)|`(.+?)`""",
                  lambda m: m.group(2) or m.group(3), str(name))
    return "".join(name.replace("numpy.", "").replace("np.", "").split())


def _known(models: list, asked, coefficients: bool) -> None:
    """A sentence for a name the models do not have, be the others right."""
    for name in asked or ():
        if not any(name in f.predictors or coefficients and name in f.names for _, f in models):
            fitted = models[-1][1]
            raise ValueError(f"{fitted.describe()} has no {name!r}: its predictors are "
                             f"{', '.join(fitted.predictors)}" + (
                                 f", its coefficients {', '.join(fitted.names)}"
                                 if coefficients else ""))


def given_options(options: dict) -> list[str]:
    """The options a user gave, of all there are."""
    return [name for name, value in options.items() if name != "seed" and (
        value not in (0.95, None) if name == "level" else
        value is not None and (value is not False or name == "se"))]


def only_uses(options: dict, uses, what: str) -> None:
    """Refuse what a picture has no use for: drawn as if nothing had been
    asked, it would say that what was asked made no difference."""
    spare = [name for name in given_options(options) if name not in uses]
    if spare:
        raise ValueError(f"{what} has no use for {', '.join(f'{name}=' for name in spare)}: " + (
            f"it takes {', '.join(f'{name}=' for name in uses)}" if uses else
            "it takes no options") + (
                ". method= and spread= are for data" if {"method", "spread"} & set(spare) else ""))


def axis_name(fitted: Fitted, name: str) -> str:
    """How a predictor goes on the axis: as the one logarithm the model
    reads it through, so its line is straight, or as itself."""
    written = _written_terms(fitted, name)
    if len(written) == 1:
        try:
            factor = Factor(written[0], written[0])
        except ModelError:
            return name
        if factor.tree is not None and any(
                written[0].startswith(p + f + "(") for p in ("", "np.", "numpy.")
                for f in ("log", "log2", "log10")) and factor.columns == (name,):
            return written[0]
    return name


def reads(expression: str, columns) -> list[str]:
    """Which of some columns an expression reads."""
    return _names_in(str(expression), [str(name) for name in columns])


def _written_terms(fitted: Fitted, name: str) -> list[str]:
    """The different expressions a model reads a column through."""
    if not fitted.formula or "~" not in fitted.formula:
        return [name]
    pieces = [piece for part in _pieces(fitted.formula.split("~", 1)[1], "+*:")
              for piece in [part.strip()] if piece]
    return list(dict.fromkeys(p for p in pieces if reads(p, [name])))


def absorbed(fitted: Fitted, name: str) -> list[str]:
    """The categories of many levels a number is compared within, where it
    has one slope: firms, countries. Its raw values differ mostly between
    them, and what the slope is read from is how they differ within one."""
    own = [span for term, span in zip(fitted.terms, fitted.spans) if name in term]
    if (not fitted.least_squares or _levels(fitted, name) is not None or len(own) != 1
            or own[0].stop - own[0].start != 1):
        return []
    return [n for n in fitted.predictors if (_levels(fitted, n) or 0) > MANY_LEVELS]


def model_picture(fitted: Fitted, formula: Formula, options: dict, names,
                  layers=None, **more) -> Picture:
    """The data and the model's line for the variables a formula names."""
    shown = formula.predictors + formula.panels
    data, models = fitted.data, [layer.fitted for layer in layers or []] or [fitted]
    roles = {name: for_model(fitted, name) for name in shown}
    still, given = held(models, options.get("at"), [var.column for var in roles.values()])
    options = {**options, "at": still}
    for place, name in enumerate(shown):
        # A number the model does not use is cut into groups, as for data
        if place and any(roles[name].column in f.predictors for f in models):
            roles[name] = around_mean(roles[name], fitted.rows, given.get(roles[name].column))
    outcome = formula.outcome
    size = len(next(iter(roles.values())).present) if roles else (
        len(column(data, column_names(data)[0])))
    y = np.full(size, np.nan)
    y[fitted.rows] = fitted.y
    roles[outcome] = Variable(outcome, values=y)
    raw = {**options, **more}
    if not shown:
        raw["kind"] = "strip"
    picture = Picture(formula, data, variables=roles, names=names,
                      adjusted=len(layers or [0]) == 1, layers=layers or [ModelLayer(fitted)],
                      **raw)
    if fitted.one is not None:
        picture.one = fitted.one
    return picture


def written_formula(outcome: str, predictors, panels=()) -> Formula:
    right = " + ".join(predictors) or "1"
    if panels:
        right += " | " + " + ".join(panels)
    return Formula(outcome, tuple(predictors), tuple(panels), f"{outcome} ~ {right}")


def _need(fitted: Fitted, *what):
    """Say plainly what a model that only predicts cannot be asked for."""
    if fitted.residuals is None:
        raise ReadError(f"{fitted.describe()} only predicts: this picture needs the rows it "
                        f"was fitted to and what it left over, as lm and statsmodels keep")
    if "design" in what and not fitted.has_design:
        raise ReadError(f"{fitted.describe()} has no design matrix to take apart")


def _grid(frames: list, columns: int | None = None) -> list[list]:
    count = len(frames)
    columns = columns or (count if count <= 3 else int(np.ceil(np.sqrt(count))))
    rows = [frames[i:i + columns] for i in range(0, count, columns)]
    rows[-1] += [None] * (len(rows[0]) - len(rows[-1]))
    return rows


def _join(sheets: list[Sheet], formula, description: str, columns=None, legends=None) -> Sheet:
    frames = [frame for sheet_ in sheets for row in sheet_.frames for frame in row]
    if legends is None:
        legends, seen = [], set()
        for sheet_ in sheets:
            for legend in sheet_.legends:
                mark = (legend.title, tuple(e.name for e in legend.entries))
                if mark not in seen:
                    seen.add(mark)
                    legends.append(legend)
    fits = {}
    for sheet_ in sheets:
        fits.update(sheet_.fits)
    return Sheet(_grid(frames, columns), formula, legends=legends, description=description,
                 fits=fits, subtitle=next((s.subtitle for s in sheets if s.subtitle), ""))


def _one_height(frames) -> None:
    """The same y axis in every frame, where they are of the same kind."""
    if len({type(frame.y) for frame in frames}) == 1 and type(frames[0].y) is not Numeric:
        return
    if all(isinstance(frame.y, (Numeric, marks.Shares)) for frame in frames):
        low = min(f.y.start if isinstance(f.y, marks.Shares) else f.y.low for f in frames)
        high = max(f.y.end if isinstance(f.y, marks.Shares) else f.y.high for f in frames)
        for frame in frames:
            frame.y = Numeric(low, high)


# The model a piece at a time

def partial(fitted: Fitted, names, options, asked=None) -> Sheet:
    _need(fitted)
    _known([(None, fitted)], asked, False)
    at = dict(options.get("at") or {})
    # A list is for the one piece that shows its variable in colours, and
    # what is held at one value is in no piece
    lists = {n: v for n, v in at.items() if np.ndim(v)}
    still = held([fitted], {n: v for n, v in at.items() if n not in lists})[0]
    parts = [[name for name in part if name not in still] for part in fitted.parts()]
    if asked:
        parts = [part for part in parts if set(part) & set(asked)]
    drawn = []
    for part in parts:
        small = [n for n in part if (_levels(fitted, n) or 0) <= 2 * MANY_LEVELS]
        if small:
            drawn.append(small)
    if not drawn:
        raise ValueError(f"{fitted.describe()}: nothing to draw a part at a time")
    own = dict(options)
    smooth = own.pop("smooth", None)
    chosen = [choose(fitted, part)[0] for part in drawn]
    held([fitted], {n: v for n, v in lists.items() if not any(
        n in shown[1:] for shown in chosen)})
    sheets, untold = [], []
    for part, predictors in zip(drawn[:9], chosen):
        own["at"] = {**still, **{n: v for n, v in lists.items() if n in predictors[1:]}}
        predictors = (axis_name(fitted, predictors[0]),) + predictors[1:]
        formula = written_formula(fitted.outcome, predictors)
        try:
            sheets.append(sheet(model_picture(
                fitted, formula, own, names, key=(part[0],), smooth=(smooth or "loess")
                if smooth is not False and len(predictors) == 1 else None)))
        except NoLevel:
            # A firm's own size beside every firm: the rest is still worth it
            untold.append(" and ".join(map(names.of, part)))
            if len(untold) == len(drawn[:9]):
                raise
    if len(sheets) > 1:
        frames = [s.frames[0][0] for s in sheets]
        _one_height(frames)
        for i, frame in enumerate(frames):
            frame.y_title = ("" if i % len(_grid(frames)[0]) else
                             names.of(fitted.outcome) + " adjusted for the rest"
                             + (_at_words(names, still) if fitted.linear else ""))
    # Each group's colours are its own frame's, so a legend says whose
    made = _join(sheets, written_formula(fitted.outcome, fitted.predictors),
                 f"{fitted.outcome} against "
                 + (f"{' and against '.join(' and '.join(p) for p in chosen[:9])} in "
                    if len(drawn) > 9 else "each part of ")
                 + f"{fitted.describe()}, the rest of the model averaged over."
                 + (f" Without {', '.join(untold)}." if untold else ""))
    made.subtitle = "; ".join(filter(None, [
        _first_nine(len(drawn)),
        untold and f"without {', '.join(untold)}: the rows do not say",
        made.subtitle]))
    return made


def _first_nine(count: int) -> str:
    return f"the first 9 of {count} drawn: name others to see them" if count > 9 else ""


def _columns(fitted: Fitted, name: str) -> list[int]:
    """The columns of the design named: a coefficient's, or every column
    of the terms that read a predictor."""
    if name in fitted.names:
        spans = [span for term, span in zip(fitted.terms, fitted.spans) if name in term]
        if len(spans) <= 1:
            return [fitted.names.index(name)]
    return [i for term, span in zip(fitted.terms, fitted.spans) if name in term
            for i in range(span.start, span.stop)]


def _block(fitted: Fitted, name: str) -> list[int]:
    """`_columns`, and a sentence where there are none."""
    found = _columns(fitted, name)
    if not found and name in fitted.predictors:
        raise ValueError(f"{name!r} takes one value in the rows of {fitted.describe()}, so it "
                         f"has no coefficient")
    if not found:
        raise ValueError(f"{fitted.describe()} has no {name!r}: its predictors are "
                         f"{', '.join(fitted.predictors)}, its coefficients "
                         f"{', '.join(fitted.names)}")
    return found


def _left_after(fitted, names, name, columns) -> str:
    """What was taken out, the variable's own other terms among it."""
    kept = [(term, span) for term, span in zip(fitted.terms, fitted.spans)
            if not set(range(span.start, span.stop)) <= set(columns)]
    others = [names.of(n) for n in fitted.predictors
              if n != name and any(n in term for term, _ in kept)]
    others += [names.coefficient(fitted.names[i]) for term, span in kept if set(term) == {name}
               for i in range(span.start, span.stop) if i not in columns][:3]
    if not others:
        return "after the mean"
    return ("after " + ", ".join(others) if len(others) <= 4 else f"after {len(others)} others")


def _sampled(drawn, n: int) -> str:
    return f"{len(drawn):,} of {n:,} rows drawn" if len(drawn) < n else ""


def within(fitted: Fitted, names, options, name: str, groups: list) -> Sheet:
    """A number beside fixed effects: the predictor and the outcome each
    with its groups' own levels taken out and its mean put back, so the
    points differ only as the slope compares them."""
    place = _block(fitted, name)[0]
    x, y = fitted.x[:, place], fitted.y
    others = np.delete(fitted.x, place, axis=1)
    xs, ys = (left_after(others, v, fitted.weights) + v.mean() for v in (x, y))
    slope, error = float(fitted.estimates[place]), _error(fitted, place)
    rest = [names.of(n) for n in fitted.predictors if n != name and n not in groups]
    words = "within " + " and ".join(names.of(n) for n in groups) + (
        ", after " + (", ".join(rest) if len(rest) <= 3 else f"{len(rest)} others")
        if rest else "")
    frame = _added_frame(fitted, xs, ys, slope, error, name, options,
                         f"{names.coefficient(fitted.names[place])}, {words}",
                         f"{names.of(fitted.outcome)}, {words}", centre=(x.mean(), y.mean()))
    return Sheet([[frame]], written_formula(fitted.outcome, (name,)),
                 subtitle=_sampled(_draws(len(y), options), len(y)),
                 description=f"{fitted.outcome} against {name} {words}: each less its groups' "
                             f"own means, the slope that of {fitted.describe()}.")


def _error(fitted: Fitted, place: int) -> float:
    return float(np.sqrt(max(fitted.covariance[place, place], 0)))


def added(fitted: Fitted, names, options, asked=None) -> Sheet:
    _need(fitted, "design")
    fitted.need_least_squares("the outcome with the controls taken out")
    chosen = list(asked or [])
    if not fitted.predictors:
        raise ValueError(f"{fitted.describe()} has no predictor to take the others out of")
    if not chosen:
        chosen = [n for n in fitted.predictors if (_levels(fitted, n) or 0) <= 2
                  and len(_columns(fitted, n)) == 1]
        if not chosen:
            raise ValueError(f"{fitted.describe()}: every predictor is in more than one "
                             f"coefficient; name one of {', '.join(fitted.names)}")
    pairs = []
    for name in chosen:
        block = _block(fitted, name)
        if len(block) > 1 and asked:
            pairs += [(name, i, fitted.names[i]) for i in block]
        else:
            pairs.append((name, block[0], name if name in fitted.predictors
                          else fitted.names[block[0]]))
    frames = []
    for name, place, written in pairs[:9]:
        others = np.delete(fitted.x, place, axis=1)
        # Taken out as the model was fitted, its weights and all
        xs, ys = (left_after(others, v, fitted.weights)
                  for v in (fitted.x[:, place], fitted.y))
        if np.abs(xs).max() < 1e-7 * (np.abs(fitted.x[:, place]).max() or 1.0):
            raise ValueError(f"{written!r} is already said by the other terms of "
                             f"{fitted.describe()}: nothing of it is left after them")
        slope, error = float(fitted.estimates[place]), _error(fitted, place)
        after = _left_after(fitted, names, name, [place])
        # A slope per unit of log(gdp) stands over an axis of it
        term = written if "[" in fitted.names[place] else fitted.names[place]
        frames.append(_added_frame(
            fitted, xs, ys, slope, error, written, options,
            f"{names.coefficient(term)} {after}", f"{names.of(fitted.outcome)} {after}"))
    left_out = [n for n in fitted.predictors if n not in chosen
                and _columns(fitted, n)] if not asked else []
    notes = [_first_nine(len(pairs)),
             _sampled(_draws(len(fitted.y), options), len(fitted.y)),
             f"not drawn, more than one coefficient each: "
             f"{', '.join(names.of(n) for n in left_out)}" if left_out else ""]
    return Sheet(_grid(frames), written_formula(fitted.outcome, [p[2] for p in pairs]),
                 subtitle="; ".join(n for n in notes if n),
                 description=f"Added-variable plots of {', '.join(p[2] for p in pairs[:9])} in "
                             f"{fitted.describe()}: each slope is the coefficient.")


def _draws(n: int, options) -> np.ndarray:
    return _drawn(n, options.get("sample"), np.random.default_rng(options.get("seed", 0)))


def _added_frame(fitted, xs, ys, slope, error, key, options, x_title, y_title, note=None,
                 centre=(0.0, 0.0)):
    level = options.get("level", 0.95) or 0.95
    drawn = _draws(len(xs), options)
    line = lambda x: centre[1] + slope * (x - centre[0])

    def draw(pen):
        if centre == (0.0, 0.0):
            pen.rule("zero", y=0.0)
            pen.rule("zero x", x=0.0)
        ends = np.linspace(xs.min(), xs.max(), 41)
        if options.get("se") is not False:
            reach = critical_value(level, fitted.reference_df) * error * np.abs(ends - centre[0])
            pen.band(ends, line(ends) - reach, line(ends) + reach, key, marks.MODEL_COLOR)
        pen.points(xs[drawn], ys[drawn], fitted.rows[drawn], marks.POINT_COLOR,
                   marks.SCATTER_OPACITY)
        ends = np.array([xs.min(), xs.max()])
        pen.line(ends, line(ends), key, marks.MODEL_COLOR)
        pen.values = dict(zip(fitted.rows.tolist(), line(xs).tolist()))
        _name_rows(pen, fitted, options, fitted.rows[drawn], xs[drawn], ys[drawn],
                   np.abs(ys - line(xs))[drawn])
    return Frame(Numeric(xs.min(), xs.max()), Numeric(ys.min(), ys.max()), draw, (key,),
                 x_title, y_title,
                 note or f"slope {text.short(slope)} (SE {text.short(error, 2)})")


def _name_rows(pen, fitted, options, rows, places, heights, away) -> None:
    """The names of the rows farthest away, by the column asked for."""
    if options.get("point_names"):
        name, most = options["point_names"]
        words = point_words(fitted.data, name)[rows]
        marks.name_points(pen, words, rows, places, heights, away, most)


def _drawn(n: int, sample, rng) -> np.ndarray:
    if sample is None and n > MANY_ROWS:
        sample = SAMPLE_DRAWN
    if sample is None or sample >= n:
        return np.arange(n)
    return np.sort(rng.choice(n, int(sample), replace=False))


def controls(fitted: Fitted, names, options, asked=None) -> Sheet:
    """Before the controls and after them: the same rows and the same
    scale, so what the controls did is what moved."""
    _need(fitted, "design")
    if not fitted.predictors:
        raise ValueError(f"{fitted.describe()} has no predictor, so nothing is controlled for")
    _known([(None, fitted)], asked, False)
    name = (asked or [choose(fitted)[0][0]])[0]
    shown = [name] + list(asked[1:] if asked else ())
    at = dict(options.get("at") or {})
    still = held([fitted], at, shown)[0]
    before = fitted.only(shown)
    hidden = [n for n in fitted.predictors if n not in shown]
    if not hidden:
        raise ValueError(f"{fitted.describe()} controls for nothing beside {', '.join(shown)}")
    if not before.predictors:
        raise ValueError(f"{name!r} is in no term of its own in {fitted.describe()}")
    # The logarithm the model reads it through, where there is one
    formula = written_formula(fitted.outcome, [axis_name(fitted, name), *shown[1:]])
    pictures = []
    for which, key in ((before, "before"), (fitted, "after")):
        own = {n: v for n, v in at.items() if n in which.predictors}
        pictures.append(model_picture(which, formula, {**options, "at": own}, names, key=(key,)))
    sheets = [sheet(p) for p in pictures]
    _one_height([s.frames[0][0] for s in sheets])
    for s, p, model in zip(sheets, pictures, (before, fitted)):
        frame = s.frames[0][0]
        block = _block(model, name) if _levels(fitted, name) is None else ()
        words = ("no controls" if p is pictures[0] else
                 f"adjusted for {len(hidden)} others" if len(hidden) > 3 else
                 "adjusted for " + ", ".join(names.of(n) for n in hidden))
        if model is fitted and still:
            words += _at_words(names, still)
        term = names.coefficient(model.names[block[0]]) if len(block) == 1 else ""
        on = "" if term == names.of(name) else f"on {term} "
        slope = (f": slope {on}{text.short(model.estimates[block[0]])} "
                 f"(SE {text.short(_error(model, block[0]), 2)})" if len(block) == 1 else "")
        frame.heading = words + slope
        # One outcome on one scale, so its name stands once
        frame.y_title = names.of(fitted.outcome) if p is pictures[0] else ""
    return _join(sheets, formula, f"{fitted.outcome} against {name}, before {', '.join(hidden)} "
                                  f"are controlled for and after.")


# What the model left over

def _with_residuals(fitted: Fitted) -> dict:
    """The rows the model used, with its fitted values and residuals."""
    table = {name: column(fitted.data, name)[fitted.rows] for name in column_names(fitted.data)}
    table[RESIDUAL], table[FITTED] = fitted.residuals, fitted.fitted
    table[SIZE] = np.sqrt(np.abs(_standardised(fitted)))
    return table


def _standardised(fitted: Fitted) -> np.ndarray:
    """Residuals over their own standard deviations, the leverage in it."""
    if fitted.x is None or not fitted.linear:
        spread = fitted.residuals.std() or 1.0
        return fitted.residuals / spread
    x = unit_columns(fitted.weighed(fitted.x))
    leverage = np.einsum("ij,ji->i", x, _inverse(x))
    df = fitted.residual_df or max(len(fitted.y) - fitted.x.shape[1], 1)
    s = np.sqrt(fitted.unexplained / df) or 1.0
    return (fitted.weighed(fitted.residuals)
            / (s * np.sqrt(np.clip(1.0 - leverage, 1e-9, None))))


def _own_names(names):
    """The plot's names with the residuals' own among them."""
    own = text.Names(names.labels, names.levels)
    own.orders = names.orders
    own.labels = {**names.labels}
    for key, written in ((RESIDUAL, "residual"), (FITTED, "fitted value"),
                         (PREVIOUS, "previous residual"),
                         (SIZE, "√|standardized residual|")):
        own.labels.setdefault(key, written)
    return own


def _binned_frame(fitted: Fitted, names, options, along: str, key=()) -> Frame:
    """The residuals of a share or a count, averaged in bins: one by one
    they lie on a line for each outcome whatever the model, and their means
    are what a right one keeps near zero (Gelman's binned residual plot)."""
    if along == FITTED:
        x, title = fitted.fitted, f"predicted {_outcome_words(fitted, names)}"
    else:
        x, title = fitted._rows_of([along])[along].astype(float), names.of(along)
    count = options.get("means")
    if count is None or count is True:
        count = np.clip(round(np.sqrt(len(x))), 5, 40)
    bins = [rows for rows in equal_bins(x, int(count)) if len(rows) > 1]
    weights = np.ones(len(x)) if fitted.counts is None else fitted.counts
    mean = lambda values, rows: np.average(values[rows], weights=weights[rows])
    places = np.array([mean(x, rows) for rows in bins])
    means = np.array([mean(fitted.residuals, rows) for rows in bins])
    # As far as the model's own chances would take a bin's mean: where a
    # one is rare a bin may have none, and its own scatter says nothing
    variance = _own_variance(fitted)
    if variance is None:
        reach = np.array([2 * fitted.residuals[rows].std(ddof=1) / np.sqrt(len(rows))
                          for rows in bins])
    else:
        reach = np.array([2 * np.sqrt((weights * variance)[rows].sum()) / weights[rows].sum()
                          for rows in bins])
    most = max(np.abs(means).max(), reach.max())

    def draw(pen):
        pen.rule("zero", y=0.0)
        pen.line(places, reach, "above", marks.RULE_COLOR, 2, True)
        pen.line(places, -reach, "below", marks.RULE_COLOR, 2, True)
        for i, (at, mean, far) in enumerate(zip(places, means, np.abs(means) > reach)):
            dot = marks.Dot(pen.at(at, mean), radius=0.06,
                            fill_color=marks.GAP_COLOR if far else marks.POINT_COLOR)
            pen.add("means", dot, "mean", i)
    return Frame(Numeric(places.min(), places.max()), Numeric(-most, most), draw, key, title,
                 "mean residual")


def _own_variance(fitted: Fitted) -> np.ndarray | None:
    """The variance a model gives one observation in each row, where it
    says: its family's, times the scale it was given or estimated, over
    what the row was weighted by."""
    model = getattr(fitted.source, "model", None)
    family = getattr(model, "family", None)
    if fitted.family == "binary":
        variance = fitted.fitted * (1 - fitted.fitted)
    elif family is not None:
        variance = np.asarray(family.variance(fitted.fitted))
    else:
        return fitted.fitted if type(model).__name__ == "Poisson" else None
    if family is None:
        return variance
    scale, trials = getattr(fitted.source, "scale", None), getattr(model, "n_trials", None)
    if scale is None:
        # A regularized fit estimates none: a chance or a count needs none
        if type(family).__name__ not in ("Binomial", "Poisson", "NegativeBinomial"):
            return None
        scale = 1.0
    if (fitted.family == "binary" and np.size(trials) == len(variance)
            and str(getattr(model, "scaletype", "")).lower() == "x2"):
        # statsmodels' Pearson scale is of a row's share, not of a trial;
        # its deviance scale, or a number it is given, is of a trial
        variance = variance * trials
    weights = getattr(model, "var_weights", None)
    return variance * scale / (weights if np.size(weights) == len(variance) else 1.0)


def _binned_sheet(fitted: Fitted, names, options, asked=None) -> Sheet:
    numbers = [n for n in fitted.predictors if _levels(fitted, n) is None]
    along = list(asked) if asked else [FITTED] + numbers[:3]
    frames = [_binned_frame(fitted, names, options, name, key=(name,)) for name in along]
    return Sheet(_grid(frames, 2 if len(frames) == 4 else None),
                 Formula(RESIDUAL, tuple(along), (), f"residuals of {fitted.describe()}"),
                 subtitle="each dot is the mean residual of a bin; about 19 in 20 lie between the "
                          "dashed lines if the model is right",
                 description=f"Binned residuals of {fitted.describe()} against "
                             f"{', '.join(names.of(n) if n != FITTED else 'the prediction' for n in along)}.")


def residuals(fitted: Fitted, names, options, asked=None, panels=(), key=()) -> Sheet:
    _need(fitted)
    roles = {name: _role(fitted, name) for name in (*(asked or (FITTED,)), *panels)}
    if not fitted.linear and not panels and all(
            roles[n].values is not None and (not roles[n].categorical) for n in asked or ()):
        only_uses(options, ("means",), f"the residual plot of {fitted.describe()}, of means of "
                                       f"bins,")
        return _binned_sheet(fitted, names, options, asked)
    own = _own_names(names)
    table = _with_residuals(fitted)
    shown = tuple(asked or (FITTED,))
    formula = written_formula(RESIDUAL, shown, tuple(panels))
    asked_method = options.get("method")
    if shown[0] == FITTED and len(np.unique(np.round(fitted.fitted, 9))) < 4:
        # The groups' own means, which leave nothing to bend
        asked_method = asked_method or "none"
    picture = Picture(formula, table, names=own, keys=fitted.rows,
                      variables=roles, key=key,
                      **{**options, "zero": True, "method": asked_method or "loess",
                         "spread": "mean", "se": options.get("se") or False})
    found = sheet(picture)
    found.formula = Formula(RESIDUAL, shown, tuple(panels),
                            f"residuals of {fitted.describe()}")
    found.description = (f"Residuals of {fitted.describe()} against {own.of(shown[0])}, with "
                         f"zero" + ("." if picture.kind != "scatter" or asked_method == "none"
                                    else f" and a {CURVE_NAMES[asked_method or 'loess']}."))
    return found


def _role(fitted, name) -> Variable:
    """A variable beside residuals, in the rows the model used: its levels
    in the order they have, and not by what is left over in each."""
    if name == FITTED:
        return Variable(name, values=fitted.fitted)
    var = for_model(fitted, name) if name in fitted.predictors else read(fitted.data, name)
    var = var.take(fitted.rows)
    if var.categorical:
        var.ordered = True
    return var


def scale_location(fitted: Fitted, names, options, key=()) -> Sheet:
    formula = written_formula(SIZE, (FITTED,))
    return sheet(Picture(formula, _with_residuals(fitted), names=_own_names(names),
                         keys=fitted.rows, key=key, method="loess",
                         **{**{k: v for k, v in options.items() if k != "method"},
                            "se": False}))


def residual_histogram(fitted: Fitted, names, options, key=()) -> Frame:
    values = fitted.residuals
    count = int(np.clip(round(np.sqrt(len(values))), 6, 30))
    edges = np.linspace(values.min(), values.max(), count + 1)
    counts = np.histogram(values, bins=edges)[0]
    df = fitted.residual_df or len(values) - 1
    s = np.sqrt(float(values @ values) / max(df, 1))
    curve = np.linspace(values.min(), values.max(), 81)
    expected = len(values) * (edges[1] - edges[0]) * normal_density(curve / s) / s if s else None

    def draw(pen):
        for i, n in enumerate(counts):
            if n:
                pen.bar(edges[i], edges[i + 1], 0, n, i, marks.LINE_COLOR)
        if expected is not None:
            pen.line(curve, expected, "normal", marks.MODEL_COLOR, 3)
        pen.rule("zero", x=0.0)
    top = max(counts.max(), 0 if expected is None else expected.max())
    return Frame(Numeric(edges[0], edges[-1]), Numeric(0, top, True), draw, key,
                 "residual", "count")


def qq_frame(fitted: Fitted, names, options, key=()) -> Frame:
    """Each residual against the place it would have among as many draws
    from the normal."""
    values = _standardised(fitted)
    n = len(values)
    order = np.argsort(values, kind="stable")
    a = 0.375 if n <= 10 else 0.5
    # The farthest out are always among those drawn: they are what is looked at
    drawn = np.union1d(_drawn(n, options.get("sample"),
                              np.random.default_rng(options.get("seed", 0))), [0, n - 1])
    places = np.array([normal_quantile(p) for p in (drawn + 1 - a) / (n + 1 - 2 * a)])
    rows = fitted.rows[order][drawn]

    def draw(pen):
        low, high = max(pen.x.start, pen.y.start), min(pen.x.end, pen.y.end)
        pen.line([low, high], [low, high], "normal", marks.MODEL_COLOR, 3)
        pen.points(places, values[order][drawn], rows, marks.POINT_COLOR, marks.SCATTER_OPACITY)
        pen.values = dict(zip(rows.tolist(), places.tolist()))
        shown = values[order][drawn]
        _name_rows(pen, fitted, options, rows, places, shown, np.abs(shown - places))
    return Frame(Numeric(places[0], places[-1]), Numeric(values.min(), values.max()), draw, key,
                 "normal quantile", "standardized residual")


def qq(fitted: Fitted, names, options, asked=None) -> Sheet:
    _need(fitted)
    if not fitted.linear:
        raise ValueError(f"the residuals of {fitted.describe()} are not meant to be normal: "
                         f"plot(model, kind='residuals') draws what they should be")
    return Sheet([[qq_frame(fitted, names, options)]],
                 Formula(RESIDUAL, (), (), f"residuals of {fitted.describe()}"),
                 description=f"Standardized residuals of {fitted.describe()} against the "
                             f"normal's quantiles.")


def diagnostics(fitted: Fitted, names, options, asked=None) -> Sheet:
    _need(fitted)
    only_uses(options, ("jitter", "sample") if fitted.linear else ("means",),
              f"kind='diagnostics' of {fitted.describe()}")
    if not fitted.linear:
        return _binned_sheet(fitted, names, options)
    plain = {k: v for k, v in options.items() if k in ("level", "seed", "sample", "jitter")}
    several = len(np.unique(np.round(fitted.fitted, 9))) > 1
    first = residuals(fitted, names, plain, key=("residuals",)).frames[0][0] if several else None
    spread = (scale_location(fitted, names, plain, key=("size",)).frames[0][0]
              if several else None)
    frames = [frame for frame in (
        first, residual_histogram(fitted, names, plain, key=("histogram",)), spread,
        qq_frame(fitted, names, plain, key=("quantiles",))) if frame is not None]
    for frame, heading in zip(frames, (
            ["look for a curve", "look for a bell", "look for a fan", "look for the line"]
            if several else ["look for a bell", "look for the line"])):
        frame.heading = heading
    return Sheet(_grid(frames, 2), Formula(RESIDUAL, (), (), f"residuals of {fitted.describe()}"),
                 subtitle=_sampled(_draws(len(fitted.y), options), len(fitted.y)),
                 description=f"Diagnostics of {fitted.describe()}: residuals against fitted "
                             f"values, their histogram, their size and their quantiles.")


def _dated(fitted: Fitted, time: str) -> np.ndarray:
    """A column of times as numbers a step apart: dates, numbers, and
    words that have an order."""
    when = column(fitted.data, time)
    if is_numeric(when):
        return when[fitted.rows].astype(float)
    if when.dtype.kind != "M":
        try:
            return when[fitted.rows].astype(float)      # years written as text
        except ValueError:
            pass
        var = variable(fitted.data, time)
        if var.categorical and var.ordered:
            return var.codes[fitted.rows].astype(float)
        when = var.values
        if when is not None:
            when = np.where(np.isfinite(when), 86400 * when, 0).astype("datetime64[s]")
    if when is not None:
        when = when[fitted.rows].astype("datetime64[s]")
        days = when.astype("datetime64[D]")
        if (days == when).all() and np.is_busday(days).all() and len(np.unique(days)) > 10:
            # A market's days: Monday comes after Friday
            return np.busday_count(days.min(), days).astype(float)
        return when.astype(float) / 86400.0
    else:
        raise ValueError(f"time={time!r} is text with no order: give a number, a date or a "
                         f"pandas Categorical in its order") from None


def lag(fitted: Fitted, names, options, asked=None, unit=None, time=None) -> Sheet:
    """Each residual against the one before it, within a unit where the
    data has several, and never across a gap in time."""
    _need(fitted)
    values = fitted.residuals
    if time is None:
        if unit is not None:
            raise ValueError("kind='lag' with unit= needs time=, the column that orders a unit")
        # The table's own order, a row left out for a missing value a gap in it
        dated = fitted.rows.astype(float)
    else:
        dated = _dated(fitted, time)
    units = np.zeros(len(values), dtype=int)
    if unit is not None:
        own, gaps = category_labels(column(fitted.data, unit)[fitted.rows])
        # A row of nobody knows whom follows no other
        own[gaps] = [f"\0{i}" for i in np.flatnonzero(gaps)]
        units = np.unique(own.astype(str), return_inverse=True)[1]
    seen = np.column_stack([units, dated])[np.isfinite(dated)]
    if len(np.unique(seen, axis=0)) < len(seen):
        raise ValueError(f"{time!r} repeats, so which residual comes before which is not known: "
                         + ("name whose rows they are with unit=" if unit is None else
                            f"give a time= that is seen once for each {unit!r}"))
    order = np.lexsort((dated, units))
    same = units[order][1:] == units[order][:-1]
    steps = dated[order][1:] - dated[order][:-1]
    if same.any():
        forward = steps[same & (steps > 0)]
        # The shortest step that is at all common: months are not all one
        # length, so one within half of it is the same step
        usual = float(np.quantile(forward, 0.1)) if len(forward) else 0.0
        follows = same & (steps > 0.5 * usual) & (steps < 1.5 * usual)
    else:
        follows = same
    now, before = order[1:][follows], order[:-1][follows]
    if len(now) < 3:
        raise ValueError("no residual follows another: is each unit seen more than once?")
    table = {RESIDUAL: values[now], PREVIOUS: values[before]}
    if options.get("point_names"):
        name = options["point_names"][0]
        table[name] = point_words(fitted.data, name)[fitted.rows][now]
    r = float(np.corrcoef(table[RESIDUAL], table[PREVIOUS])[0, 1])
    picture = Picture(written_formula(RESIDUAL, (PREVIOUS,)), table, names=_own_names(names),
                      keys=fitted.rows[now],
                      **{**options, "zero": "both", "method": options.get("method") or "lm"})
    found = sheet(picture)
    found.subtitle = ", ".join(filter(None, [
        f"r = {_correlation(r)}, {len(now):,} pairs", found.subtitle]))
    found.formula = Formula(RESIDUAL, (PREVIOUS,), (), f"residuals of {fitted.describe()}")
    found.description = (f"Each residual of {fitted.describe()} against the one before it, "
                         f"{len(now)} pairs, correlation {_correlation(r)}.")
    return found


def _correlation(r: float) -> str:
    """To two digits, and more of them before it is written as one."""
    digits = next((d for d in range(2, 7) if abs(float(f"{r:.{d}g}")) < 1), 2)
    return text.short(r, digits)


# Estimates

def _rows_frame(rows, scale_title: str):
    """Estimates and intervals, one row each, from the top down. A row is
    (key, written, [(series, estimate, low, high, color)])."""
    values = [v for _, _, marks_ in rows for m in marks_ for v in m[1:4] if np.isfinite(v)]
    low, high = min(values + [0.0]), max(values + [0.0])
    keys = [key for key, _, _ in rows][::-1]
    written = [w for _, w, _ in rows][::-1]
    # Each series at its own height in every row, those a row lacks too
    names = list(dict.fromkeys(m[0] for _, _, marks_ in rows for m in marks_))
    offsets = (dict(zip(names, np.linspace(0.2, -0.2, len(names))))
               if any(len(marks_) > 1 for _, _, marks_ in rows) else {})
    most = max(len(marks_) for _, _, marks_ in rows)

    def draw(pen):
        pen.rule("zero", x=0.0)
        for place, (key, _, series) in enumerate(rows[::-1]):
            for name, estimate, below, above, color in series:
                y = place + 1 + offsets.get(name, 0.0)
                pen.estimate(y, estimate, below, above, key, name, color=color, across=True,
                             hollow=np.isnan(below))
                pen.note(text.short(estimate), pen.at(pen.x.end, y), RIGHT, "estimate", key, name,
                         size=17 if most == 1 else 14)
    return Frame(Numeric(low, high), Categories(keys, written), draw, (), scale_title)


def coefficients(models: list, names, options, asked=None) -> Sheet:
    level = options.get("level", 0.95) or 0.95
    _known(models, asked, True)
    rows: dict = {}
    dropped, hollow, lone = [], [], False
    against: dict = {}
    several = len(models) > 1
    for i, (label, fitted) in enumerate(models):
        color = marks.group_color(i) if several else marks.MODEL_COLOR
        many = {name for name in fitted.categorical
                if (_levels(fitted, name) or 0) > MANY_LEVELS and not asked}
        if many == set(fitted.predictors) and len(many) == 1:
            many = set()        # it is all there is
        alone = unique(fitted.x)
        hollow += [names.coefficient(n) for n, own in zip(fitted.names, alone)
                   if not own and names.coefficient(n) not in hollow]
        dropped += [n for n in fitted.predictors if n in many and n not in dropped]
        reads = {j: set(term) for term, span in zip(fitted.terms, fitted.spans)
                 for j in range(span.start, span.stop)}
        order = {n: k for k, n in enumerate(fitted.predictors)}
        found = list(enumerate(fitted.coefficients(level)))
        # As the formula has them, a variable's terms together and its
        # interactions after, where a library puts every category first
        found.sort(key=lambda each: (len(reads.get(each[0], ())), min(
            (order[n] for n in reads.get(each[0], ()) if n in order), default=-1), each[0]))
        for j, c in found:
            if not alone[j]:
                continue
            if asked is not None and len(asked):
                if c.name not in asked and not reads.get(j, set()) & set(asked):
                    continue
            elif j not in reads or reads[j] & many:
                continue
            key = names.coefficient(c.name)
            against.update({n: fitted.baselines[n][0] for n in reads.get(j, ())
                            if fitted.baselines.get(n) and not _coded_in_full(fitted, n)})
            rows.setdefault(key, (key, key, []))[2].append(
                (label, c.estimate, c.low, c.high, color))
            lone |= np.isnan(c.low)
    if not rows and dropped:
        raise ValueError(f"{', '.join(dropped)} have more than {MANY_LEVELS} levels each; name "
                         f"one to draw it: plot(model, {dropped[0]!r}, kind='coefficients')")
    if not rows:
        raise ValueError("no coefficient to draw beside the intercept")
    first = models[0][1]
    scales = {fitted.scale for _, fitted in models}
    if len(scales) > 1:
        raise ValueError("these models' coefficients are on different scales ("
                         + ", ".join(sorted(s or "the outcome's own" for s in scales))
                         + "): kind='effect' puts one variable's in the outcome's own units")
    changed = ("the " if first.scale else "") + scale_words(first, names)
    if _outcomes_differ(models):
        changed = "each model's own outcome"
    kinds = {fitted.cov_type for _, fitted in models}
    errors = "" if kinds == {"nonrobust"} else (
        f", {COVARIANCE_NAMES.get(first.cov_type, first.cov_type)} errors")
    frame = _rows_frame(list(rows.values()),
                        f"change in {changed}, with its "
                        f"{100 * level:g}% interval{errors if len(kinds) == 1 else ''}")
    legends = ([Legend("model", [Entry(label, str(label), marks.group_color(i))
                                 for i, (label, _) in enumerate(models)])] if several else [])
    notes = ["against " + ", ".join(f"{names.of(n)} {names.level(n, level_)}"
                                    for n, level_ in against.items())] if against else []
    notes += [f"not shown: {', '.join(names.of(n) for n in dropped)}"] if dropped else []
    notes += [f"no value of their own: {', '.join(hollow)}"] if hollow and len(hollow) < 5 else (
        [f"{len(hollow)} coefficients not drawn: other terms say the same"] if hollow else [])
    notes += ["no interval where one rests on one row"] if lone else []
    return Sheet([[frame]], Formula(first.outcome, (), (), first.formula or ""), legends=legends,
                 subtitle="; ".join(notes),
                 description="Coefficients and their intervals: " + "; ".join(
                     f"{f.describe()}" for _, f in models) + ".")


def _outcomes_differ(models: list) -> bool:
    return len({same_outcome(fitted.outcome) for _, fitted in models}) > 1


def scale_words(fitted: Fitted, names) -> str:
    """What a model's coefficients add up to: the outcome, or the log odds
    of it."""
    if not fitted.scale:
        return names.of(fitted.outcome)
    one = fitted.modelled or (fitted.one if fitted.counts is not None else None)
    return f"{fitted.scale} of {names.of(fitted.outcome)}" + (f" = {one}" if one else "")


def _coded_in_full(fitted: Fitted, name: str) -> bool:
    """Whether a category's first level has a coefficient too, so that none
    is measured from it."""
    first = fitted.baselines[name][0]
    return any(re.search(rf"\b{re.escape(name)}\b[^:]*\[{re.escape(first)}(\.0)?\]", n)
               for n in fitted.names)


def effect(models: list, names, options, asked=None, at=None, panels=()) -> Sheet:
    """How much the outcome changes with one variable, along another, or
    along itself where its slope is not one number. The change is the
    outcome's own: a share's for a logit, a count's for a Poisson, averaged
    over the rows."""
    level = options.get("level", 0.95) or 0.95
    fitted = models[0][1]
    for _, each in models:
        _need(each, "design")
    if not fitted.predictors:
        raise ValueError(f"{fitted.describe()} has no variable, so nothing has an effect in it")
    if not asked and all(_levels(fitted, n) == 1 for n in fitted.predictors):
        asked = fitted.predictors[:1]
    more = [*(asked or ()), *panels]
    _known([(None, fitted)], more, False)
    if len(more) > 2:
        raise ValueError(f"kind='effect' draws one variable's effect along one other: "
                         f"plot(model, '{more[0]} | {more[1]}', kind='effect')")
    for each, value in (at.items() if hasattr(at, "items") else ()):
        if np.ndim(value) and np.size(value) > 1:
            raise ValueError(f"at={{{each!r}: {list(value)}}}: an effect is taken with the rest "
                             f"held at one value each, or along all of one: plot(model, "
                             f"'{next((n for n in more if n != each), 'x')} | {each}', "
                             f"kind='effect')")
    at = held([each for _, each in models], at)[0]
    name = along = None
    if asked:
        name = asked[0]
        along = more[1] if len(more) > 1 else None
        if along in at:
            raise ValueError(f"at={{{along!r}: ...}}: the effect runs along {along!r}, so it is "
                             f"drawn at every value of it")
        if name in at and _changes(fitted, name)[0][1] is not None:
            raise ValueError(f"at={{{name!r}: ...}}: the effect of {name!r} is the difference "
                             f"between its levels, so it is held at none of them")
        if _levels(fitted, name) == 1:
            raise ValueError(f"{name!r} takes one value in the rows of {fitted.describe()}, so "
                             f"it has no effect to draw")
        if along is None and len(models) == 1 and name not in at and (
                _bends(fitted, name) or _runs(fitted, name)):
            along = name
    elif len(models) == 1:
        # What is held at a value is not what is shown
        free = [n for n in fitted.predictors if n not in at]
        predictors = choose(fitted, free)[0] if free else ()
        if len(predictors) > 1 and fitted.interacts([predictors[0]], [predictors[1]]):
            along, name = predictors
        elif len(fitted.predictors) == 1 and not at and (
                _bends(fitted, predictors[0]) or _runs(fitted, predictors[0])):
            along = name = predictors[0]
    if len(models) > 1 or along is None:
        if along is not None:
            raise ValueError("several models show one effect at one place: give the rest "
                             "with at=, as in at={'EDU': 12}")
        if name is None and len(models) > 1:
            raise ValueError(f"name the variable whose effect to compare, as in "
                             f"plot(models, {fitted.predictors[0]!r}, kind='effect')")
        return _effect_rows(models, names, level, name, at)
    changes = _changes(fitted, name)
    title = f"change in {_outcome_words(fitted, names)}"
    var = for_model(fitted, along)
    if along == name and var.categorical:
        # Each level against the baseline, along the levels in their own
        # order: an event study, where the baseline is the period before
        changes = [((_compared(fitted, name).levels[0],), None)]
    rows = fitted.rows
    several = len(changes) > 1
    if var.categorical:
        grid = np.asarray(var.level_values())
        xs = np.arange(1, len(grid) + 1, dtype=float)
        written = [names.level(var.column, v) for v in var.levels]
        x_scale = Categories(var.levels, written)
        if is_numeric(grid) and len(grid) > 2 and np.ptp(np.diff(grid.astype(float))) > 1e-9:
            # Years with a gap among them each stand at their own
            xs = grid.astype(float)
            x_scale = marks.Times(xs, written)
    else:
        seen = var.values[rows][np.isfinite(var.values[rows])]
        grid = xs = along_rows(seen)
        x_scale = Numeric(seen.min(), seen.max())
    lines = []
    for i, (change, pair) in enumerate(changes):
        if var.categorical and along == name:
            base = _compared(fitted, name).level_values()[0]
            centre, low, high = (np.concatenate(v) for v in zip(*(fitted.change(
                name, (base, value), _held_at(fitted, at, (), 1), level)
                for value in var.level_values())))
        else:
            centre, low, high = fitted.change(
                name, pair,
                {var.column: grid, **_held_at(fitted, at, [var.column], len(grid))}, level)
        lines.append((change, centre, low, high,
                      marks.group_color(i) if several else marks.MODEL_COLOR))
    values = np.concatenate([v for _, c, lo, hi, _ in lines for v in (c, lo, hi)] + [[0.0]])
    values = values[np.isfinite(values)]
    if not any(np.isfinite(centre).any() for _, centre, *_ in lines):
        raise ReadError(f"{fitted.describe()}: its other terms say all that {name!r} does, so its "
                        f"effect is not decided")
    apart = np.diff(np.sort(xs)).min() if var.categorical and len(xs) > 1 else 1.0

    def draw(pen):
        pen.rule("zero", y=0.0)
        spread = apart * np.linspace(-0.15, 0.15, len(lines)) if several else [0.0]
        for (change, centre, low, high, color), offset in zip(lines, spread):
            if not var.categorical:
                pen.band(xs, low, high, change, color)
                pen.line(xs, centre, change, color)
                continue
            if timelike(along) or var.ordered and not isinstance(var.raw[0], str):
                pen.line(xs + offset, centre, change, color, 2)
            for i, place in enumerate(xs + offset):
                if not np.isfinite(centre[i]):
                    continue
                pen.estimate(place, centre[i], low[i], high[i], var.levels[i], change,
                             color=color, hollow=not high[i] - low[i] > 1e-12)
    legends = ([Legend(names.of(name), [Entry(change, _change_words(names, name, change),
                                              marks.group_color(i), "line")
                                        for i, (change, *_) in enumerate(changes)])]
               if several else [])
    frame = Frame(x_scale, Numeric(values.min(), values.max()), draw, (), names.of(along),
                  title if several else
                  _change_title(names, _outcome_words(fitted, names), name, changes[0][0]))
    return Sheet([[frame]], Formula(fitted.outcome, (name,), (along,),
                                    f"effect of {name} along {along}"), legends=legends,
                 subtitle=f"with its {100 * level:g}% interval{_at_words(names, at)}",
                 description=f"The change in {fitted.outcome} with {name} at each {along}, "
                             f"from {fitted.describe()}, with its {100 * level:g}% interval.")


def _effect_rows(models, names, level, name, at) -> Sheet:
    """A variable's effect as one number and its interval: in each of
    several models, or of every variable in one."""
    fitted = models[0][1]
    outcome = ("each model's own outcome" if _outcomes_differ(models) else
               _outcome_words(fitted, names))
    title = f"change in {outcome}"
    legends, rows, undecided = [], [], []
    if len(models) > 1:
        changes = [c for c, _ in _changes(fitted, name)]
        several = len(changes) > 1
        colors = {c: marks.group_color(i) if several else marks.MODEL_COLOR
                  for i, c in enumerate(changes)}
        for label, each in models:
            row = []
            for change, pair in _changes(each, name):
                found = each.change(name, pair, _held_at(each, at, (), 1), level)
                if not np.isfinite(found[0][0]):
                    continue
                row.append((change, *(float(v[0]) for v in found),
                            colors.setdefault(change, marks.group_color(len(colors)))))
            if row:
                rows.append((str(label), str(label), row))
        if several:
            legends = [Legend(names.of(name), [Entry(c, _change_words(names, name, c), color)
                                               for c, color in colors.items()])]
        else:
            title = _change_title(names, outcome, name, changes[0])
    else:
        shown = [name] if name else [
            n for n in fitted.predictors if _levels(fitted, n) != 1
            and n not in at and (len(fitted.predictors) == 1
                                 or (_levels(fitted, n) or 0) <= MANY_LEVELS)]
        # With every variable held, the numbers have a slope there
        shown = shown or [n for n in at if n in fitted.predictors
                          and _changes(fitted, n)[0][1] is None]
        if not shown and at:
            raise ValueError(f"at={{{next(iter(at))!r}: ...}}: every variable that could have an "
                             f"effect is held still by it")
        if not shown:
            raise ValueError(f"every variable of {fitted.describe()} has more than {MANY_LEVELS} "
                             f"levels; name one: plot(model, {(fitted.predictors or ['x'])[0]!r}, "
                             f"kind='effect')")
        for each in shown:
            for change, pair in _changes(fitted, each):
                found = fitted.change(each, pair, _held_at(fitted, at, (), 1), level)
                if not np.isfinite(found[0][0]):
                    undecided.append(names.of(each))
                    continue
                key = _change_words(names, each, change)
                if change is not None and not name and not key.startswith(names.of(each)):
                    key = f"{names.of(each)}: {key}"
                rows.append((key, key, [(None, *(float(v[0]) for v in found),
                                         marks.MODEL_COLOR)]))
    if not rows:
        raise ReadError(f"{fitted.describe()}: its other terms say all that "
                        f"{name or ', '.join(undecided)} does, so its effect is not decided")
    frame = _rows_frame(rows, title + _at_words(names, at))
    return Sheet([[frame]], Formula(fitted.outcome, (name,) if name else (), (),
                                    f"effect of {name or 'each variable'}"), legends=legends,
                 subtitle=(f"not decided beside the other terms: "
                           f"{', '.join(dict.fromkeys(undecided))}" if undecided else ""),
                 description=f"The change in {fitted.outcome} with "
                             f"{name or 'each variable'} in " + "; ".join(
                                 f.describe() for _, f in models) + ".")


def _outcome_words(fitted, names) -> str:
    """The outcome as a picture of changes names it: a share is one."""
    written = names.of(fitted.outcome)
    if fitted.family != "binary":
        return written
    return f"{written} (share)" if fitted.one is None else (
        f"{written}: share {names.level(fitted.outcome, fitted.one)}")


def _bends(fitted: Fitted, name: str) -> bool:
    """Whether a number's slope in a linear model changes along itself."""
    if _changes(fitted, name)[0][1] is not None or fitted.link is not None:
        return False
    values = fitted._rows_of([name])[name].astype(float)
    ends = fitted.change(name, None, {name: np.array([values.min(), values.max()])})[0]
    return bool(abs(ends[1] - ends[0]) > 1e-6 * np.abs(ends).max())


def _compared(fitted: Fitted, name: str) -> Variable:
    """A variable with the level its effect is measured from first."""
    var, base = for_model(fitted, name), fitted.baselines.get(name)
    if not var.categorical or not base or base[0] not in var.levels:
        return var
    first = var.levels.index(base[0])
    return reorder(var, [first] + [i for i in range(len(var.levels)) if i != first])


def _changes(fitted: Fitted, name: str) -> list[tuple]:
    """The comparisons a variable's effect is made of, each with the two
    levels it is between: every level against the baseline, or one more of
    a number, which has no two."""
    var = _compared(fitted, name)
    if not var.categorical:
        return [(None, None)]
    raw = var.level_values()
    return [((var.levels[i], var.levels[0]), (raw[0], raw[i])) for i in range(1, len(raw))]


def _runs(fitted: Fitted, name: str) -> bool:
    """Whether a category's levels are times, three or more."""
    var = for_model(fitted, name)
    return var.categorical and len(var.levels) > 2 and (
        timelike(name) or min(v if isinstance(v, (int, np.integer)) else 0
                              for v in var.raw or [0]) < 0)


def _change_title(names, outcome: str, name, change) -> str:
    if change is not None and len(change) == 1:
        return f"change in {outcome} against {names.said(name, names.level(name, change[0]))}"
    if change is None:
        return f"change in {outcome} per one more {names.of(name)}"
    return f"change in {outcome}, {_change_words(names, name, change)}"


def _change_words(names, name, change) -> str:
    if change is None:
        return f"one more {names.of(name)}"
    first, last = (names.level(name, level) for level in change)
    return (f"{first} − {last}" if names.said(name, first) == first else
            f"{names.of(name)}: {first} − {last}")


def _at_words(names, at) -> str:
    return ("" if not at else ", at " + ", ".join(
        f"{names.of(n)} = {names.level(n, v)}" for n, v in at.items()))


def _held_at(fitted, at, shown, count) -> dict:
    return {n: np.repeat(np.asarray([v]), count) for n, v in at.items()
            if n in fitted.predictors and n not in shown}


# A test, and the variation behind it

def _on_rows(model: Fitted, rows) -> Fitted:
    keep = np.isin(model.rows, rows)
    x, y = model.x[keep], model.y[keep]
    return replace(model, rows=model.rows[keep], refit=None, **model.fit(x, y, keep))


def nested(models: list) -> list:
    """The models from smallest to largest, on shared rows, each inside
    the next."""
    ordered = sorted(models, key=lambda m: m[1].x.shape[1])
    for _, fitted in ordered:
        _need(fitted, "design")
        fitted.need_least_squares("a comparison of squared residuals")
    rows = ordered[0][1].rows
    for _, fitted in ordered[1:]:
        rows = np.intersect1d(rows, fitted.rows)
    ordered = [(label, f if len(f.rows) == len(rows) else _on_rows(f, rows))
               for label, f in ordered]
    for (_, small), (_, full) in zip(ordered, ordered[1:]):
        if not np.allclose(small.y, full.y):
            raise ValueError(f"{small.describe()} and {full.describe()} have different outcomes in "
                             f"the same rows: fit both to one table (a row with a gap in it is "
                             f"left out of each by itself)")
        inner = unit_columns(small.x)
        if np.abs(left_after(full.x, inner)).max() > 1e-6 * np.abs(inner).max():
            raise ValueError(f"{small.describe()} is not inside {full.describe()}: the "
                             f"larger model must have every term of the smaller one")
    return ordered


def variation(models: list, names, options, asked=None) -> Sheet:
    _need(models[0][1], "design")
    models[0][1].need_least_squares("the share of the variation it explains")
    if np.ptp(models[0][1].y) <= 1e-9 * np.abs(models[0][1].y).max():
        raise ValueError(f"{models[0][1].outcome} is the same in every row: it has no variation "
                         f"to explain")
    ordered = nested(models) if len(models) > 1 else models
    if len({has_constant(fitted.x) for _, fitted in ordered}) > 1:
        without = next(f for _, f in ordered if not has_constant(f.x))
        raise ValueError(f"{without.describe()} has no constant, so its R² is a share of the "
                         f"squares about zero, and the other's about the mean: they do not "
                         f"stack. plot([...], kind='test') compares the two")
    shares = [fitted.rsquared for _, fitted in ordered]
    labels = [str(label) for label, _ in ordered]

    def draw(pen):
        for place, _ in enumerate(ordered):
            y, foot = len(ordered) - place, 0.0
            for i in range(place + 1):
                head = shares[i]
                _across(pen, y, foot, head, labels[place], labels[i], marks.group_color(i))
                if head - foot > 0.05:
                    pen.note(text.share(head - foot), pen.at((foot + head) / 2, y), ORIGIN,
                             labels[place], labels[i])
                foot = head
            _across(pen, y, foot, 1.0, labels[place], "left over", marks.REST_COLOR)
            small = place and shares[place] - shares[place - 1] <= 0.05
            if foot < 0.8:
                pen.note(f"R² {text.short(foot, 2)}" + (
                    f" (+{text.share(shares[place] - shares[place - 1])})" if small else ""),
                    pen.at(foot, y), RIGHT, labels[place], "total")
    frame = Frame(Numeric(0, 1, True, ends=(0.0, 1.0)), Categories(labels[::-1]), draw, (),
                  f"share of the variation in {names.of(ordered[0][1].outcome)}", "")
    entries = [Entry(labels[0], "explained" if len(ordered) == 1 else labels[0],
                     marks.group_color(0), "bar")]
    for i, ((_, small), (label, full)) in enumerate(zip(ordered, ordered[1:])):
        # A name the user gave stands; a formula is cut to what is new in it
        new = [names.coefficient(c) for c in full.names if c not in small.names]
        plain = names.terms((full.formula or "~").split("~", 1)[1].strip())
        words = str(label) if str(label) != plain or not new else (
            " + ".join(new) if len(new) <= 3 else f"{len(new)} more terms")
        entries.append(Entry(str(label), f"added by {words}", marks.group_color(i + 1), "bar"))
    entries.append(Entry("left over", "left over", marks.REST_COLOR, "bar"))
    return Sheet([[frame]], Formula(ordered[0][1].outcome, (), (), "variation explained"),
                 legends=[Legend("", entries)],
                 description="R squared: " + ", ".join(
                     f"{label} {share:.4f}" for label, share in zip(labels, shares)) + ".")


def _across(pen, y, left, right, bar, part, color):
    if right - left > 1e-9:
        pen.bar(left, right, y - 0.3, y + 0.3, bar, color, marks.BAR_OPACITY, part)


def f_test(small: Fitted, full: Fitted) -> tuple[float, int, float, float]:
    """(F, q, residual df, p) of the terms the full model adds."""
    return _beside(full, small.x)


def _beside(full: Fitted, rest) -> tuple[float, int, float, float]:
    """(F, q, df, p) of all a model has that these columns do not say."""
    q = rank(full.x) - rank(rest)
    if q <= 0:
        raise ValueError("the two models fit the same thing: nothing was added to test")
    # The full model's coefficients meet the smaller one's claim where what
    # they predict has nothing left once the smaller design is taken out.
    # Tested with the full model's own covariance this is the F of the two
    # sums of squares for classical errors, and Wald's for robust ones
    x = full.weighed(full.x)
    length = np.sqrt((x ** 2).sum(axis=0))
    length[length == 0] = 1.0
    spare = left_after(full.weighed(rest), x / length)
    # Claims about the coefficients of the columns as they are, not scaled
    turn = np.linalg.svd(spare, full_matrices=False)[2][:q]
    claims = turn * length
    # Each coefficient's own part in what is claimed: the claims themselves
    # are any mix of the coefficients, a little of the one row in each
    tested = np.abs(spare).max(axis=0) > 1e-9
    if full.on_one_row((turn.T @ turn)[tested] * length):
        raise Untestable(
            f"some of what is tested in {full.describe()} rests on one row, and "
            f"{full.cov_type} errors have nothing to say of it: fit it with classical errors, "
            f"or leave the levels with one row out")
    return _wald(full, claims)


def _block_test(fitted: Fitted, block) -> tuple[float, int, float, float]:
    """(F, q, df, p) of some of a model's columns: all it has that the
    others do not already say, so firms' indicators beside something fixed
    within each firm count for one less than there are."""
    rest = np.delete(fitted.x, block, axis=1)
    if has_constant(fitted.x) and not has_constant(rest):
        # A mean for each category holds the constant between them, and
        # the claim is that they are one, not that each is nothing
        rest = np.column_stack([np.ones(len(rest)), rest])
    return _beside(fitted, rest)


class Untestable(ValueError):
    """Raised where a model's covariance cannot judge so many terms."""


def _wald(fitted: Fitted, claims) -> tuple[float, int, float, float]:
    """(F, q, df, p) that these sums of the coefficients are all zero."""
    if fitted.linear and np.ptp(fitted.y) <= 1e-9 * np.abs(fitted.y).max():
        raise ValueError(f"{fitted.outcome} is the same in every row: nothing to test")
    # Each claim at the size of its own standard error, or a coefficient of
    # income beside one of zeros and ones makes the matrix look singular
    size = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", claims, fitted.covariance, claims),
                           1e-300, None))
    claims = claims / size[:, None]
    gap = claims @ fitted.estimates
    q = len(claims)
    spread = claims @ fitted.covariance @ claims.T
    if q > 1 and np.linalg.eigvalsh(spread)[0] < 1e-9:
        raise Untestable(
            f"the {fitted.cov_type if fitted.cov_type != 'nonrobust' else 'model'} errors of "
            f"{fitted.describe()} cannot test {q} terms at once: they rest on fewer groups than "
            f"that, or tie some of the terms together. Name one: plot(model, "
            f"{fitted.predictors[0]!r}, kind='test')")
    f = float(gap @ np.linalg.solve(spread, gap)) / q
    # A model read against the normal has no residual degrees of freedom
    df = fitted.test_df or np.inf
    return f, q, df, f_sf(f, q, min(df, 1e9))


def _blocks(fitted: Fitted, asked) -> list[int]:
    return sorted({i for name in asked for i in _block(fitted, name)})


def test(models: list, names, options, asked=None) -> Sheet:
    if len(models) > 1:
        (_, small), (_, full) = nested(models)[-2:]
        f, q, df, p = f_test(small, full)
        added = [c for c in full.names if c not in small.names]
        return _null_sheet("F", f, p, q, df, names, options,
                           "do these add anything: " + ", ".join(
                               names.coefficient(c) for c in added)
                           if added and len(added) <= 6 else f"do the {q} added terms matter")
    fitted = models[0][1]
    if fitted.covariance is None:
        raise ReadError(f"{fitted.describe()} has no standard errors to test with")
    in_terms = [i for span in fitted.spans for i in range(span.start, span.stop)]
    if not asked and len(in_terms) > 1:
        subject = "do the predictors explain anything, all together"
        many = [n for n in fitted.predictors if (_levels(fitted, n) or 0) > MANY_LEVELS]
        rest = [n for n in fitted.predictors if n not in many]
        try:
            f, q, df, p = _block_test(fitted, in_terms)
        except Untestable:
            # Errors clustered by firm say nothing of the firms themselves
            if not many or not rest:
                raise
            f, q, df, p = _block_test(fitted, _blocks(fitted, rest))
            subject = (f"do {', '.join(names.of(n) for n in rest)} explain anything, beside "
                       f"{', '.join(names.of(n) for n in many)}")
        return _null_sheet("F", f, p, q, df, names, options, subject)
    if not asked:
        place = in_terms[-1] if len(in_terms) >= 1 else 0
    else:
        block = _blocks(fitted, asked)
        if len(block) > 1:
            f, q, df, p = _block_test(fitted, block)
            return _null_sheet("F", f, p, q, df, names, options, "every term with " + " or ".join(
                names.of(name) for name in asked))
        place = block[0]
    if not unique(fitted.x)[place]:
        raise ValueError(f"{fitted.names[place]} has no coefficient of its own in "
                         f"{fitted.describe()}: other terms say the same thing")
    estimate, error = float(fitted.estimates[place]), _error(fitted, place)
    if not error > 1e-13 * np.abs(fitted.y).max():
        raise ValueError(f"{fitted.outcome} does not vary about {fitted.describe()}: there is "
                         f"nothing to test it against")
    if fitted.on_one_row(np.eye(len(fitted.names))[place]):
        raise Untestable(f"{fitted.names[place]} rests on one row, and {fitted.cov_type} errors "
                         f"have nothing to say of it: fit the model with classical errors to "
                         f"test it")
    letter = "t" if fitted.reference_df else "z"
    statistic = estimate / error
    word = "mean" if not fitted.terms else names.coefficient(fitted.names[place])
    return _null_sheet(letter, statistic, two_sided_p(statistic, fitted.reference_df), None,
                       fitted.reference_df, names, options,
                       f"{word}: {text.short(estimate)} (SE {text.short(error)})")


def _null_sheet(letter, value, p, q, df, names, options, subject) -> Sheet:
    level = options.get("level", 0.95) or 0.95
    written_df = "∞" if df == np.inf else f"{df or 0:g}"
    df = None if df is None else min(df, 1e9)
    if letter == "F":
        critical = f_quantile(level, q, df)
        high = max(1.25 * value, 1.6 * critical) if value < 6 * critical else 1.12 * value
        xs = np.linspace(1e-3 if q > 2 else 0.02, high, 400)
        density = f_density(xs, q, df)
        ceiling = min(density.max(), 1.15)
        scale, tails = Numeric(0, high, True), [(max(value, xs[0]), high)]
        under = f"F({q}, {written_df}) if they did nothing"
    else:
        critical = critical_value(level, df)
        high = max(4.0, 1.15 * abs(value))
        xs = np.linspace(-high, high, 401)
        density = t_density(xs, df) if df else normal_density(xs)
        ceiling = density.max()
        scale = Numeric(-high, high)
        tails = [(-high, -abs(value)), (abs(value), high)]
        under = (f"t with {written_df} degrees of freedom, if the truth were zero" if df
                 else "z, if the truth were zero")
    height = lambda x: (f_density(x, q, df) if letter == "F"
                        else t_density(x, df) if df else normal_density(x))

    def draw(pen):
        pen.area(xs, density, "null", marks.REST_COLOR, 0.45)
        for i, (a, b) in enumerate(tails):
            if b - a > 1e-9:
                along = np.linspace(a, b, 120)
                pen.area(along, height(along), ("tail", i), marks.GAP_COLOR, 0.6)
        pen.line(xs, np.minimum(density, pen.y.end), "null", marks.POINT_COLOR, 2)
        for i, edge in enumerate([critical] if letter == "F" else [-critical, critical]):
            pen.rule(("critical", i), x=edge)
            # On its outer side, unless the statistic stands just there
            outer = -1 if edge < 0 else 1
            taken = 0 <= outer * (value - edge) < 0.12 * (pen.x.end - pen.x.start)
            pen.note(text.number(edge, 0.01), pen.at(edge, pen.y.end) + 0.14 * DOWN,
                     (-outer if taken else outer) * RIGHT, "critical", i, color=text.TICK_COLOR,
                     size=17, buff=0.1)
        pen.rule("observed", x=value, color=marks.MODEL_COLOR, dash=False, width=4)
    frame = Frame(scale, Numeric(0, ceiling, True, ends=(0.0, 1.12 * ceiling)), draw, (), under,
                  "density", f"{letter} = {text.short(value)}, {text.p_value(p)}")
    return Sheet([[frame]], Formula(letter, (), (), subject), subtitle=subject,
                 description=f"{subject}: {letter} = {value:.4g}, {text.p_value(p)}, on its "
                             f"distribution when nothing is there.")


def compared_blocks(models: list, names, options) -> Sheet:
    """Two nested models in one scatter: what the added terms change in
    the prediction against what the smaller model missed. The slope is
    one, the distance from it the larger model's residual and the distance
    from the flat line the smaller one's (Sall's leverage plot)."""
    (_, small), (_, full) = nested(models)[-2:]
    f, q, df, p = f_test(small, full)
    level = options.get("level", 0.95) or 0.95
    moved = full.fitted - small.fitted
    error = 1.0 / np.sqrt(f) * np.sqrt(f_quantile(level, q, df)) / critical_value(
        level, full.reference_df) if f > 0 else 0.0
    frame = _added_frame(full, moved, small.residuals, 1.0, error, "added", options,
                         "change in the prediction from the added terms",
                         f"{names.of(full.outcome)} left over by the smaller model",
                         note=f"F({q}, {df:g}) = {text.short(f)}, {text.p_value(p)}")
    return Sheet([[frame]], Formula(full.outcome, (), (), full.formula or ""),
                 description=f"What {full.describe()} adds to {small.describe()}: "
                             f"F({q}, {df:g}) = {f:.4g}.")


def mse(fitted: Fitted, names, options, asked=None) -> Sheet:
    """The mean squared error with one coefficient moved off its estimate
    and the others left to do their best."""
    _need(fitted, "design")
    fitted.need_least_squares("the mean squared error it makes least")
    if len(asked or ()) > 1:
        raise ValueError(f"kind='mse' moves one coefficient: name one of {', '.join(asked)}")
    alone = unique(fitted.x)
    place = _block(fitted, asked[0])[0] if asked else (
        next((i for span in fitted.spans for i in range(span.start, span.stop) if alone[i]), 0))
    if not alone[place]:
        raise ValueError(f"{fitted.names[place]!r} is already said by the other terms of "
                         f"{fitted.describe()}: nothing of it is left after them")
    x = fitted.weighed(fitted.x)
    alone = left_after(np.delete(x, place, axis=1), x[:, place])
    inverse = 1.0 / float(alone @ alone)
    # A weight's units are no part of a mean
    n = len(fitted.y) if fitted.weights is None else float(fitted.weights.sum())
    estimate = float(fitted.estimates[place])
    least = fitted.unexplained / n
    at = lambda b: least + (b - estimate) ** 2 / inverse / n
    error = np.sqrt(least * inverse)
    reach = max(4 * error, 1.15 * abs(estimate))
    grid = np.linspace(estimate - reach, estimate + reach, 121)
    word = "the prediction for everyone" if not fitted.terms else names.coefficient(
        fitted.names[place])

    def draw(pen):
        pen.line(grid, at(grid), "mse", marks.POINT_COLOR, 3)
        pen.whisker(estimate, pen.y.start, least, "estimate", color=marks.MODEL_COLOR)
        for value, name, color in ((0.0, "zero", marks.RESIDUAL_COLOR),
                                   (estimate, "estimate", marks.MODEL_COLOR)):
            if grid[0] <= value <= grid[-1]:
                pen.centre(value, at(value), name, color=color)
                pen.note(f"{text.short(value)}: {text.short(at(value), 4)}",
                         pen.at(value, at(value)), UP if name == "estimate" else
                         (LEFT if value < estimate else RIGHT), name, color=color, buff=0.16)
    heights = at(grid)
    return Sheet([[Frame(Numeric(grid[0], grid[-1]),
                         Numeric(least - 0.08 * np.ptp(heights), heights.max()), draw, (),
                         word, "mean squared error")]],
                 Formula(fitted.outcome, (), (), fitted.formula or ""),
                 description=f"The mean squared error of {fitted.describe()} at other values "
                             f"of {word}, least at {estimate:.4g}.")
