"""What a plot is drawn with: axes, the marks in them, and the page.

A picture is described before it is drawn. A `Frame` is one set of axes:
what they run over, what they are called, and a function that draws in
them with a `Pen`. A `Sheet` is a grid of frames with the headings and
the keys to its colours, and `compose` makes the mobjects and sets them
out. Nothing here knows what a model is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from manimcanvas.constants import DOWN, LEFT, ORIGIN, PI, RIGHT, UP
from manimcanvas.mobject.coordinate_systems import Axes
from manimcanvas.mobject.geometry import Dot, Line
from manimcanvas.mobject.number_line import NumberLine
from manimcanvas.mobject.types.vectorized_mobject import VGroup, VMobject
from manimcanvas.plotting import labels as text
from manimcanvas.plotting.stats import nice_ticks

# The look, in one place to restyle. The colours are manimcanvas's own
# (constants.py) by value.
AXIS_COLOR = "#888888"     # GREY_C: the axes sit behind the data
RULE_COLOR = "#888888"     # a zero line, a mean, a 45 degree line
POINT_COLOR = "#FFFFFF"
LINE_COLOR = "#58C4DD"     # BLUE: a curve or a centre read off the data
MODEL_COLOR = "#FC6255"    # RED: what a model says
RESIDUAL_COLOR = "#83C167"  # GREEN: what a model leaves over
GAP_COLOR = "#FFFF00"      # YELLOW: a difference being pointed at
REST_COLOR = "#666666"
GROUND = "#212121"         # what the rings and halos over crowded points are cut with
# BLUE, ORANGE, PINK, GREEN, YELLOW, PURPLE: a group's colour by its
# level, neighbours told apart by colour-blind readers too, and the first
# two apart from the model's red and the residuals' green. The last four
# are for the nine regions of a country; panels tell more apart
GROUP_COLORS = ("#58C4DD", "#FF862F", "#D147BD", "#83C167", "#FFFF00", "#9A72AC",
                "#FFFFFF", "#4A86E8", "#B5713C", "#F7B6C2")

POINT_RADIUS = 0.05
CENTRE_RADIUS = 0.08
SCATTER_OPACITY = 0.8
STRIP_OPACITY = 0.55
BAND_OPACITY = 0.2
BAR_OPACITY = 0.7
CURVE_WIDTH = 4
RULE_WIDTH = 2
AXIS_WIDTH = 2
TICK_LENGTH = 0.07
CROWDED = 150              # past this many points they shrink and fade
PANEL_GAP = 0.45
FRAME_GAP = 0.55


def group_color(index: int) -> str:
    return GROUP_COLORS[index % len(GROUP_COLORS)]


def keyed(mobject, *key):
    mobject.key = tuple(key)
    return mobject


# Scales: what an axis runs over, and the numbers along it

class Numeric:
    """Round numbers that cover `low` to `high`. `ends` sets where the
    axis itself stops, past the last tick or short of it; `whole` numbers
    have no ticks between them."""
    categorical = False

    def __init__(self, low: float, high: float, from_zero: bool = False, ends=None,
                 target: int = 5, whole: bool = False):
        if from_zero:
            low = min(0.0, low)
        low, high = float(low), float(high)
        if high - low <= 1e-9 * max(abs(low), abs(high)):
            # One value, its last digit rounding: room either side of it
            low = high = 0.5 * (low + high)
            if low and not 0.5 <= abs(low) <= 50:
                low, high = sorted((0.9 * low, 1.1 * low))
        self.low, self.high, self.ends, self.whole = low, high, ends, whole
        self.fit(target)

    def fit(self, target: int) -> "Numeric":
        """Choose the ticks for about `target` of them: a short axis in a
        grid of panels takes fewer."""
        self.first, self.last, self.step = nice_ticks(self.low, self.high, target)
        if self.whole and self.step < 1:
            alone = float(self.high <= self.low)
            self.first, self.last = np.floor(self.low) - alone, np.ceil(self.high) + alone
            self.step = 1.0
        # Out to the next round number unless that wastes a fifth of the axis
        spare, short = 0.2 * (self.high - self.low), 0.04 * (self.high - self.low)
        self.start = self.first if self.low - self.first <= spare else self.low - short
        self.end = self.last if self.last - self.high <= spare else self.high + short
        if self.high <= self.low:
            self.start, self.end = self.first, self.last
        if self.ends:
            self.start, self.end = self.ends
        return self

    @property
    def range(self):
        return (self.start, self.end, self.step)

    def ticks(self):
        count = int(round((self.last - self.first) / self.step)) + 1
        values = [float(v) for v in self.first + self.step * np.arange(count)
                  if self.start - 1e-9 * self.step <= v <= self.end + 1e-9 * self.step]
        return list(zip(values, text.tick_labels(values, self.step)))

    def clip(self, values):
        return np.clip(values, self.start, self.end)

    def holds(self, values):
        spare = 1e-9 * (self.end - self.start)
        values = np.asarray(values, dtype=float)
        return (values >= self.start - spare) & (values <= self.end + spare)


class Shares(Numeric):
    """Zero to one, with room past each end for the points that sit there."""

    def __init__(self, room: float = 0.08):
        super().__init__(0.0, 1.0, ends=(-room, 1.0 + room))

    def fit(self, target: int) -> "Shares":
        self.first, self.last, self.step = 0.0, 1.0, 0.25 if target >= 4 else 0.5
        self.start, self.end = self.ends
        return self

    def ticks(self):
        return [(v, text.number(v, self.step)) for v in np.arange(0, 1.001, self.step)]


class Logs(Numeric):
    """An axis of logarithms, its ticks written as what was logged."""

    def __init__(self, low: float, high: float, base: float):
        self.base = base
        if high - low <= 1e-9:
            # One value: half of it to twice it
            low, high = low - np.log(2) / np.log(base), high + np.log(2) / np.log(base)
        super().__init__(low, high)

    def fit(self, target: int) -> "Logs":
        low, high = self.base ** self.low, self.base ** self.high
        powers = np.arange(np.floor(np.log10(low)) - 1, np.ceil(np.log10(high)) + 2)
        for steps in ((1,), (1, 3), (1, 2, 5), None):
            if steps is None:
                # Less than a power of ten is read by ordinary round numbers
                first, last, step = nice_ticks(low, high, target)
                values = first + step * np.arange(int(round((last - first) / step)) + 1)
                self._over(values[values > 0])
            else:
                self._over(np.outer(10.0 ** powers, steps).reshape(-1))
            if len(self.values) >= 3:
                break
        if len(self.values) > target + 2:
            self.values = self.values[::int(np.ceil(len(self.values) / (target + 1)))]
        self.first, self.last = self._logged(self.values[[0, -1]]).tolist()
        self.step = 1.0
        return self

    def _logged(self, values) -> np.ndarray:
        return np.log(values) / np.log(self.base)

    def _over(self, values) -> None:
        """Set the ends by these round numbers, and keep the ones between:
        out to the next of them where that costs little room, else a
        little past the data."""
        at, span = self._logged(values), self.high - self.low
        below, above = at[at <= self.low + 1e-9], at[at >= self.high - 1e-9]
        self.start, self.end = self.low - 0.04 * span, self.high + 0.04 * span
        if len(below) and self.low - below[-1] < 0.12 * span:
            self.start = min(below[-1], self.low)
        if len(above) and above[0] - self.high < 0.12 * span:
            self.end = max(above[0], self.high)
        self.values = values[self.holds(at)]

    def ticks(self):
        return list(zip(self._logged(self.values).tolist(),
                        text.log_labels(self.values.tolist())))


class Dates(Numeric):
    """Days, with ticks at the starts of years, months or days."""

    def fit(self, target: int) -> "Dates":
        low, high = self.low, max(self.high, self.low + 1)
        span = high - low
        day = lambda stamp: float(stamp.astype("datetime64[D]").astype(int))
        first = np.datetime64(int(np.floor(low)), "D")
        self.marks = []
        years = span / 365.25
        if years >= 2 * target / 5 and years >= 2:
            step = max(1, int(nice_ticks(0, years, target)[2]))
            year = int(str(first.astype("datetime64[Y]")))
            year -= year % step
            while year <= 1 + int(str(np.datetime64(int(high), "D").astype("datetime64[Y]"))):
                self.marks.append((day(np.datetime64(f"{year:04d}-01-01")), str(year)))
                year += step
        elif span >= 60:
            step = next((s for s in (1, 2, 3, 6, 12) if span / 30.4 / s <= target + 1), 12)
            month = first.astype("datetime64[M]")
            while day(month) <= high:
                index = int(str(month)[5:7]) - 1
                if index % step == 0:
                    self.marks.append((day(month), str(month)))
                month += np.timedelta64(1, "M")
        else:
            step = max(1, int(np.ceil(span / max(target, 1))))
            self.marks = [(float(d), str(np.datetime64(int(d), "D"))[5:])
                          for d in range(int(np.floor(low)), int(high) + 1, step)]
        self.first, self.last, self.step = low, high, span
        self.start, self.end = self.ends or (low - 0.02 * span, high + 0.02 * span)
        return self

    def ticks(self):
        return [(v, name) for v, name in self.marks if self.start <= v <= self.end]


class Times(Numeric):
    """Levels that are numbers with uneven gaps, the years of a census:
    each at its own place, and only they have ticks."""

    def __init__(self, places, names):
        self.places = np.asarray(places, dtype=float)
        self.names = [str(name) for name in names]
        self.least = float(np.diff(np.sort(self.places)).min())
        ends = (self.places.min() - 0.5 * self.least, self.places.max() + 0.5 * self.least)
        super().__init__(*ends, ends=ends)

    def ticks(self):
        # As far apart as their names need, the closest first to go
        kept, apart = [], (self.end - self.start) / 12
        for place, name in sorted(zip(self.places.tolist(), self.names)):
            if not kept or place - kept[-1][0] >= apart:
                kept.append((place, name))
        return kept


class Categories:
    categorical = True

    def __init__(self, levels, names=None):
        self.levels = [str(level) for level in levels]
        self.names = [str(name) for name in (names if names is not None else self.levels)]
        self.start, self.end, self.step = 0.5, len(self.levels) + 0.5, 1.0

    def fit(self, target: int) -> "Categories":
        return self

    @property
    def range(self):
        return (self.start, self.end, self.step)

    def ticks(self):
        return [(float(i + 1), name) for i, name in enumerate(self.names)]

    def clip(self, values):
        return np.asarray(values, dtype=float)

    def holds(self, values):
        return np.ones(np.shape(values), dtype=bool)


class PlotAxes(Axes):
    """Axes that meet at their lower left corner whatever they run over,
    with short ticks outside them: a zero that matters is drawn as a line
    of its own, not by moving the axis into the data."""

    def __init__(self, x_scale, y_scale, width: float, height: float):
        super().__init__(
            x_range=x_scale.range, y_range=y_scale.range, width=width, height=height,
            axis_config=dict(color=AXIS_COLOR, stroke_width=AXIS_WIDTH))
        self.ticks = VGroup()
        for value, _ in ([] if x_scale.categorical else x_scale.ticks()):
            at = self.c2p(value, y_scale.start)
            self.ticks.add(self._tick(at, at + TICK_LENGTH * DOWN, "x", value))
        for value, _ in ([] if y_scale.categorical else y_scale.ticks()):
            at = self.c2p(x_scale.start, value)
            self.ticks.add(self._tick(at, at + TICK_LENGTH * LEFT, "y", value))
        self.add(self.ticks)

    @staticmethod
    def _tick(start, end, *key):
        return keyed(Line(start, end, stroke_color=AXIS_COLOR, stroke_width=AXIS_WIDTH),
                     "tickmark", *key)

    def create_axis(self, range_terms, axis_config, length, rotation=0.0):
        """A line as long as asked, whatever numbers it stands for: the
        base class builds one as long as its range and scales it, which
        single precision loses for a range in the hundreds of millions."""
        config = {k: v for k, v in axis_config.items()
                  if k in ("color", "stroke_width", "unit_size")}
        axis = NumberLine((0.0, 1.0, 1.0), width=length, include_ticks=False, **config)
        axis.x_min, axis.x_max = float(range_terms[0]), float(range_terms[1])
        axis.x_step = float(range_terms[2])
        axis.x_range = (axis.x_min, axis.x_max, axis.x_step)
        axis.shift(-axis.get_points()[0])
        if rotation:
            axis.rotate(rotation, about_point=ORIGIN)
        return axis

    @staticmethod
    def _origin_shift(axis) -> float:
        return axis.x_min

    def get_axes(self):
        # Not the group the base class keeps, which a copy still shares
        # with the axes it was copied from
        return [self.x_axis, self.y_axis]

    @property
    def middle(self) -> np.ndarray:
        """The centre of the box the axes span, ticks left out."""
        return 0.5 * (self.c2p(self.x_axis.x_min, self.y_axis.x_min)
                      + self.c2p(self.x_axis.x_max, self.y_axis.x_max))


def halo(word):
    """Words that lie over points, cut out of them: a copy in the
    ground's colour under them all, so no letter's edge covers the next."""
    return VGroup(word.copy().set_fill(GROUND).set_stroke(GROUND, 6), word)


def polyline(points, **style):
    shape = VMobject(**style)
    shape.set_points_as_corners([np.asarray(p, dtype=float) for p in points])
    return shape


def dashed(points, color, width: float = RULE_WIDTH, dash: float = 0.1, gap: float = 0.08):
    """A dashed path as one mobject of many subpaths, so it is styled,
    matched and animated as the one line it is."""
    points = np.asarray(points, dtype=float)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    total = along[-1]
    shape = VMobject(stroke_color=color, stroke_width=width, fill_opacity=0)
    if total <= 0:
        return shape
    count = max(1, int(round((total + gap) / (dash + gap))))
    scale = total / (count * (dash + gap) - gap)
    at = lambda s: np.array([np.interp(s, along, points[:, i]) for i in range(3)])
    for i in range(count):
        start = i * (dash + gap) * scale
        end = min(start + dash * scale, total)
        inner = along[(along > start) & (along < end)]
        shape.start_new_path(at(start))
        for s in [*inner, end]:
            shape.add_line_to(at(s))
    return shape


# Drawing in one set of axes

class Pen:
    """Draws in one set of axes, by the data's own coordinates, and keeps
    what it draws in the parts of a Panel, each mark with its key."""

    def __init__(self, axes: PlotAxes, frame: "Frame"):
        self.axes, self.frame, self.key = axes, frame, frame.key
        self.x, self.y = frame.x, frame.y
        self.parts: dict[str, VGroup] = {}
        self.values: dict = {}      # a point's row: what it is measured from

    def at(self, x, y):
        return self.axes.c2p(x, y)

    def add(self, part: str, mobject, *key):
        group = self.parts.get(part)
        if group is None:
            group = self.parts[part] = keyed(VGroup(), part, *self.key)
        group.add(keyed(mobject, *key, *self.key))
        return mobject

    def points(self, xs, ys, rows, colors, opacity: float, radius: float | None = None,
               crowd: int | None = None):
        """A dot for each row, smaller and fainter where there are many."""
        crowd = len(xs) if crowd is None else crowd
        thin = min(1.0, (CROWDED / max(crowd, 1)) ** 0.25)
        radius = POINT_RADIUS * thin if radius is None else radius
        opacity = opacity * max(thin, 0.45)
        group = self.parts["points"] = keyed(VGroup(), "points", *self.key)
        if len(xs) == 0:
            return group
        places = np.asarray(self.at(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)))
        same = isinstance(colors, str)
        templates: dict = {}
        dots = []
        for i, place in enumerate(places):
            color = colors if same else colors[i]
            template = templates.get(color)
            if template is None:
                template = templates[color] = Dot(ORIGIN, radius=radius, fill_color=color,
                                                  fill_opacity=opacity)
            dot = template.copy()
            dot.shift(place)
            dots.append(keyed(dot, "point", int(rows[i])))
        group.add(*dots)
        return group

    def line(self, xs, ys, name, color, width: float = CURVE_WIDTH, dash: bool = False,
             part: str = "lines", kind: str = "line"):
        """A line through (xs, ys), left out where it leaves the axes."""
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        good = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = _within(xs[good], ys[good], self.y)
        if len(xs) < 2:
            return None
        points = np.asarray(self.at(xs, ys))
        if dash:
            shape = dashed(points, color, width)
        elif len(points) == 2:
            shape = Line(points[0], points[1], stroke_color=color, stroke_width=width)
        else:
            shape = polyline(points, stroke_color=color, stroke_width=width)
        return self.add(part, shape, kind, name)

    def band(self, xs, lower, upper, name, color, opacity: float = BAND_OPACITY):
        """What lies between two curves, where both are known."""
        xs, lower, upper = (np.asarray(v, dtype=float) for v in (xs, lower, upper))
        known = np.isfinite(lower) & np.isfinite(upper)
        if known.sum() < 2:
            return None
        xs, lower, upper = xs[known], self.y.clip(lower[known]), self.y.clip(upper[known])
        outline = np.concatenate([np.asarray(self.at(xs, upper)),
                                  np.asarray(self.at(xs[::-1], lower[::-1]))])
        return self.add("bands", polyline(
            [*outline, outline[0]], fill_color=color, fill_opacity=opacity,
            stroke_width=0), "band", name)

    def area(self, xs, heights, name, color, opacity: float = 0.6, part: str = "areas"):
        """What is under a curve, down to the foot of the axes."""
        xs = np.asarray(xs, dtype=float)
        top = np.asarray(self.at(xs, self.y.clip(np.asarray(heights))))
        foot = [self.at(xs[-1], self.y.start), self.at(xs[0], self.y.start)]
        return self.add(part, polyline(
            [*top, *foot, top[0]], fill_color=color, fill_opacity=opacity, stroke_width=0),
            "area", name)

    def bar(self, left, right, foot, head, name, color, opacity: float = BAR_OPACITY, *key):
        corners = [self.at(left, foot), self.at(left, head), self.at(right, head),
                   self.at(right, foot), self.at(left, foot)]
        return self.add("bars", polyline(
            corners, fill_color=color, fill_opacity=opacity, stroke_color=color,
            stroke_width=1), "bar", name, *key)

    def whisker(self, x, low, high, *key, color, across: bool = False, width: float = 3):
        """An interval, with an arrow's head at an end the axes cut off
        and a cap at each end of one its own dot would nearly hide."""
        scale = self.x if across else self.y
        shown = [float(v) for v in scale.clip([low, high])]
        ends = [self.at(v, x) if across else self.at(x, v) for v in shown]
        shape = Line(*ends, stroke_color=color, stroke_width=width)
        cut = [(end, sign) for end, sign, a, b in zip(ends, (-1, 1), shown, (low, high))
               if a != b]
        short = np.linalg.norm(ends[1] - ends[0]) < 5 * CENTRE_RADIUS
        if cut or short:
            shape = VMobject(stroke_color=color, stroke_width=width, fill_opacity=0)
            shape.set_points_as_corners(ends)
            along, side = (RIGHT, UP) if across else (UP, RIGHT)
            for end in ends if short else ():
                shape.start_new_path(end - 1.4 * CENTRE_RADIUS * side)
                shape.add_line_to(end + 1.4 * CENTRE_RADIUS * side)
            for end, sign in cut:
                for wing in (-1, 1):
                    shape.start_new_path(end + 0.09 * (wing * side - sign * along))
                    shape.add_line_to(end)
        return self.add("whiskers", shape, "whisker", *key)

    def estimate(self, x, y, low, high, *key, color, across: bool = False, width: float = 3,
                 hollow: bool = False):
        """An estimate and its interval, `y` and its ends along the
        interval's own axis. The dot is no longer than the interval, down
        to a size that is still a dot, so a short one is not hidden."""
        radius = CENTRE_RADIUS
        if low is not None and high > low:
            line = self.whisker(x, low, high, *key, color=color, across=across, width=width)
            radius = float(np.clip(0.3 * (line.get_width() if across else line.get_height()),
                                   0.6 * CENTRE_RADIUS, CENTRE_RADIUS))
        place = (float(self.x.clip(y)), x) if across else (x, float(self.y.clip(y)))
        return self.centre(*place, *key, color=color, radius=radius, hollow=hollow)

    def centre(self, x, y, *key, color, radius: float = CENTRE_RADIUS, hollow: bool = False):
        dot = Dot(self.at(x, y), radius=radius, fill_color=color)
        dot.set_stroke(GROUND, 1.5)     # a ring that lifts it off the points
        if hollow:
            dot.set_fill(color, 0).set_stroke(color, 3)
        return self.add("centres", dot, "centre", *key)

    def rule(self, name, *, y=None, x=None, color=RULE_COLOR, dash: bool = True,
             width: float = RULE_WIDTH):
        """A line right across at one value: zero, a mean."""
        if y is not None:
            if not self.y.holds(y):
                return None
            ends = [self.at(self.x.start, y), self.at(self.x.end, y)]
        else:
            if not self.x.holds(x):
                return None
            ends = [self.at(x, self.y.start), self.at(x, self.y.end)]
        shape = (dashed(ends, color, width) if dash
                 else Line(*ends, stroke_color=color, stroke_width=width))
        return self.add("rules", shape, "rule", name)

    def gap(self, x, low, high, *key, written: str = "", color=GAP_COLOR, side=RIGHT):
        """A difference between two heights at one x, with its size."""
        ends = [self.at(x, float(self.y.clip(low))), self.at(x, float(self.y.clip(high)))]
        cap = 0.07 * RIGHT
        shape = VMobject(stroke_color=color, stroke_width=CURVE_WIDTH, fill_opacity=0)
        for a, b in ((ends[0] - cap, ends[0] + cap), (ends[0], ends[1]),
                     (ends[1] - cap, ends[1] + cap)):
            shape.start_new_path(a)
            shape.add_line_to(b)
        edge = shape.copy().set_stroke(GROUND, CURVE_WIDTH + 4)
        self.add("gaps", VGroup(edge, shape), "gap", *key)
        if written:
            word = text.label(written, color=color)
            word.next_to(0.5 * (ends[0] + ends[1]), side, buff=0.16)
            self.add("notes", halo(word), "note", "gap", *key)
        return shape

    def note(self, written, place, direction=ORIGIN, *key, color=text.TITLE_COLOR,
             size: float = text.TICK_SIZE, buff: float = 0.12):
        word = text.label(written, size, color=color)
        word.next_to(place, direction, buff=buff) if np.any(direction) else word.move_to(place)
        return self.add("notes", word, "note", *key)

    def corner(self, written: str, *key, side=RIGHT, color=text.TITLE_COLOR):
        """A note in an upper corner of the axes."""
        x = self.x.end if side[0] > 0 else self.x.start
        word = text.label(written, color=color)
        word.move_to(self.at(x, self.y.end) - 0.12 * side + 0.1 * DOWN, aligned_edge=UP + side)
        return self.add("notes", word, "note", *key)


def name_points(pen: Pen, words, keys, places, heights, away, most: int) -> None:
    """The names of the `most` points farthest `away`, each on the side
    where it covers the fewest others, and none over another name or the
    axes' numbers. A point with no name, or no room for it, is passed by."""
    placed = []
    named = [i for i in np.argsort(-away) if str(words[i])]
    dots = np.asarray(pen.at(places, heights))[:, :2]
    low, high = pen.at(pen.x.start, pen.y.start), pen.at(pen.x.end, pen.y.end)
    for i in named[:3 * most]:
        if len(placed) >= most:
            break
        word = text.label(str(words[i]), 17, color=text.TITLE_COLOR)
        best = None
        for side in (RIGHT, LEFT, UP, DOWN):
            word.next_to(pen.at(places[i], heights[i]), side, buff=0.09)
            box = (*word.get_corner([-1, -1, 0])[:2], *word.get_corner([1, 1, 0])[:2])
            if any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]
                   for b in placed) or box[0] < low[0] or box[1] < low[1]:
                continue
            covered = int(((dots > np.array(box[:2]) - 0.07)
                           & (dots < np.array(box[2:]) + 0.07)).all(axis=1).sum())
            cost = covered + 50 * (box[2] > high[0] + 0.3)
            if best is None or cost < best[0]:
                best = (cost, side, box)
        if best is None:
            continue
        word.next_to(pen.at(places[i], heights[i]), best[1], buff=0.09)
        placed.append(best[2])
        pen.add("notes", halo(word), "name", int(keys[i]))


def _within(xs, ys, scale):
    """A line's points inside the scale's ends, cut where it crosses
    them: the longest stretch that shows."""
    inside = scale.holds(ys)
    if inside.all():
        return xs, ys
    runs, run = [], []
    for i in range(len(xs)):
        if i and inside[i] != inside[i - 1]:
            edge = scale.end if max(ys[i], ys[i - 1]) > scale.end else scale.start
            part = (edge - ys[i - 1]) / (ys[i] - ys[i - 1])
            cut = (xs[i - 1] + part * (xs[i] - xs[i - 1]), edge)
            run.append(cut)
            if not inside[i]:
                runs.append(run)
                run = []
        if inside[i]:
            run.append((xs[i], ys[i]))
    runs.append(run)
    best = max(runs, key=len)
    if len(best) < 2:
        return np.empty(0), np.empty(0)
    best = np.array(best)
    return best[:, 0], best[:, 1]


# The parts of a picture, by name

class Panel(VGroup):
    """One set of axes and what is drawn in it.

    Parts by name, each None where the plot has none: ``axes``,
    ``points``, ``lines`` and ``bands`` (one of each for every group, or
    one in all), ``bars``, ``centres`` and ``whiskers``, ``rules`` (a
    zero line, a mean), ``links`` (the rows of one unit joined),
    ``residuals`` and ``squares``, ``means`` (the centres of bins of x),
    ``gaps``, ``areas`` and ``notes``. ``line`` and ``band`` are the one
    line and band when there is exactly one.
    """

    PARTS = ("axes", "areas", "bands", "squares", "bars", "rules", "links", "residuals",
             "points", "whiskers", "lines", "centres", "means", "gaps", "notes")

    def __init__(self, parts: dict, values: dict | None = None, **kwargs):
        super().__init__(*(parts[name] for name in self.PARTS if parts.get(name) is not None),
                         **kwargs)
        for name in self.PARTS:
            setattr(self, name, parts.get(name))
        self.values = values or {}
        self.line = self.lines[0] if self.lines is not None and len(self.lines) == 1 else None
        self.band = self.bands[0] if self.bands is not None and len(self.bands) == 1 else None

    def _measured(self):
        """Each dot with the height its row is measured from."""
        for dot in self.points if self.points is not None else ():
            value = self.values.get(dot.key[1])
            if value is not None and np.isfinite(value):
                centre = dot.get_center()
                x, _ = self.axes.p2c(centre)
                low, high = self.axes.y_axis.x_min, self.axes.y_axis.x_max
                yield dot, centre, self.axes.c2p(x, float(np.clip(value, low, high)))

    def get_residuals(self, color=RESIDUAL_COLOR, dash: bool = False):
        """A segment from each point to the line, the curve or the centre
        it is measured from. Asked for after the plot is made, they are
        for the scene to add."""
        group = keyed(VGroup(), "residuals", *getattr(self, "key", ("panel",))[1:])
        for dot, centre, foot in self._measured():
            if np.linalg.norm(centre - foot) < 1e-6:
                continue
            shape = (dashed([centre, foot], color, 2, 0.05, 0.04) if dash
                     else Line(centre, foot, stroke_color=color, stroke_width=2))
            shape.set_stroke(opacity=0.8)
            group.add(keyed(shape, "residual", *dot.key[1:]))
        return group

    def get_squares(self, color=RESIDUAL_COLOR, opacity: float = 0.15):
        """Each residual squared: the areas least squares adds up."""
        group = keyed(VGroup(), "squares", *getattr(self, "key", ("panel",))[1:])
        middle = self.axes.middle[0]
        for dot, centre, foot in self._measured():
            side = np.linalg.norm(centre - foot)
            if side < 1e-6:
                continue
            # Toward the middle of the axes, so a square at the edge stays in
            over = side * (RIGHT if centre[0] <= middle else LEFT)
            shape = polyline([centre, foot, foot + over, centre + over, centre],
                             fill_color=color, fill_opacity=opacity,
                             stroke_color=color, stroke_width=1)
            shape.set_stroke(opacity=0.6)
            group.add(keyed(shape, "square", *dot.key[1:]))
        return group

    def get_mean_line(self, color=POINT_COLOR, dash: bool = True):
        """The mean of the points, right across the axes."""
        low, high = self.axes.x_axis.x_min, self.axes.x_axis.x_max
        heights = [self.axes.p2c(dot.get_center())[1] for dot in self.points or ()]
        if not heights:
            return VGroup()
        ends = [self.axes.c2p(x, float(np.mean(heights))) for x in (low, high)]
        shape = (dashed(ends, color, RULE_WIDTH) if dash
                 else Line(*ends, stroke_color=color, stroke_width=RULE_WIDTH))
        return keyed(shape, "rule", "mean", *getattr(self, "key", ("panel",))[1:])


class Plot(VGroup):
    """A plot: a group whose parts have names.

    ``panels`` holds each set of axes with what is drawn in it (a Panel),
    ``labels`` the tick numbers, the titles and the panels' headings, and
    ``legend`` the key to the colours. A plot with one panel also has
    that panel's parts as its own: ``axes``, ``points``, ``line``,
    ``band``, ``lines``, ``bands``, ``bars``, ``centres``, ``whiskers``
    and the rest of ``Panel.PARTS``. With several panels reach them
    through ``panels[i]``.

    Every part carries a ``key``, such as ``("point", 12)`` or
    ``("line", "yes")``, that is the same in two plots of the same data,
    so one plot's parts can be matched to another's (``TransformPlot``).
    """

    def __init__(self, formula, panels: list, labels, legend=None,
                 fits: dict | None = None, description: str = "", **kwargs):
        self.panels = VGroup(*panels)
        self.panels.key = ("panels",)
        super().__init__(*(part for part in (self.panels, labels, legend) if part is not None),
                         **kwargs)
        self.labels = labels
        self.legend = legend
        self.formula = formula
        self.fits = fits or {}
        self.fit = next(iter(self.fits.values())) if len(self.fits) == 1 else None
        self.description = description
        only = panels[0] if len(panels) == 1 else None
        for name in Panel.PARTS + ("line", "band"):
            setattr(self, name, getattr(only, name) if only is not None else None)

    def _each(self, method: str, **options):
        parts = [getattr(panel, method)(**options) for panel in self.panels]
        return parts[0] if len(parts) == 1 else VGroup(*parts)

    def get_residuals(self, **options):
        """A segment from each point to what it is measured from
        (``Panel.get_residuals``), for the scene to add."""
        return self._each("get_residuals", **options)

    def get_squares(self, **options):
        """Each residual squared (``Panel.get_squares``)."""
        return self._each("get_squares", **options)

    def get_mean_line(self, **options):
        """The mean of the points, across the axes."""
        return self._each("get_mean_line", **options)

    def to_svg(self, *others, **options) -> str:
        options.setdefault("title", getattr(self.formula, "text", None) or str(self.formula))
        options.setdefault("description", self.description)
        return super().to_svg(*others, **options)


# The page

@dataclass
class Frame:
    """One set of axes before it is drawn."""
    x: object
    y: object
    draw: object = None             # called with the frame's Pen
    key: tuple = ()
    x_title: str = ""
    y_title: str = ""
    heading: str = ""


@dataclass
class Entry:
    name: str                       # in the key
    written: str
    color: str
    mark: str = "dot"               # or "line", "dash", "bar"


@dataclass
class Legend:
    title: str
    entries: list[Entry] = field(default_factory=list)


@dataclass
class Sheet:
    """A grid of frames. `shared` says they are the panels of one plot:
    one pair of scales, numbers on the outer axes and one pair of titles."""
    frames: list[list]
    formula: object
    shared: bool = False
    legends: list[Legend] = field(default_factory=list)
    columns: list = field(default_factory=list)     # (level, heading) of each
    rows: list = field(default_factory=list)
    title: str = ""
    subtitle: str = ""
    description: str = ""
    fits: dict = field(default_factory=dict)
    square: bool = False            # x and y are the same thing


def _target(length: float) -> int:
    return int(np.clip(round(length * 1.3), 2, 6))


def _x_target(scale, length: float) -> int:
    """As many ticks along the foot as their numbers leave room for."""
    target = _target(length)
    while target > 2:
        scale.fit(target)
        widest = max((len(name) for _, name in scale.ticks()), default=1)
        if len(scale.ticks()) * (widest * 0.115 + 0.18) <= length + 0.3:
            break
        target -= 1
    return target


def _x_numbers(panel, scale, y_scale, width: float, key: tuple):
    group = VGroup()
    ticks = [(value, name) for value, name in scale.ticks() if name]
    slot = 0.94 * width / max(len(scale.ticks()), 1)
    made = []
    for value, name in ticks:
        word = (text.lines_of(name, slot, color=text.TICK_COLOR) if scale.categorical
                else text.label(name, color=text.TICK_COLOR))
        made.append((value, name, word))
    crowded = scale.categorical and any(word.get_width() > slot * 1.04 for *_, word in made)
    for index, (value, name, word) in enumerate(made):
        foot = panel.axes.c2p(value, y_scale.start)
        if crowded:
            word = text.label(name, color=text.TICK_COLOR).rotate(PI / 4)
            word.move_to(foot + 0.14 * DOWN + 0.05 * RIGHT, aligned_edge=UP + RIGHT)
        else:
            word.next_to(foot, DOWN, buff=0.18)
        level = scale.levels[int(value) - 1] if scale.categorical else value
        group.add(keyed(word, "tick", "x", level, *key))
    return group


def _y_numbers(panel, scale, x_scale, height: float, key: tuple):
    group = VGroup()
    for value, name in scale.ticks():
        word = (text.lines_of(name, 2.6, color=text.TICK_COLOR) if scale.categorical
                else text.label(name, color=text.TICK_COLOR))
        word.next_to(panel.axes.c2p(x_scale.start, value), LEFT, buff=0.18)
        level = scale.levels[int(value) - 1] if scale.categorical else value
        group.add(keyed(word, "tick", "y", level, *key))
    return group


def _box(axes):
    low = axes.c2p(axes.x_axis.x_min, axes.y_axis.x_min)
    high = axes.c2p(axes.x_axis.x_max, axes.y_axis.x_max)
    return low, high


def _below(group, low):
    """The point under the numbers, or under the axes where there are none."""
    return min(group.get_bottom()[1], low[1] - 0.2) if len(group) else low[1] - 0.12


def _before(group, low):
    return min(group.get_left()[0], low[0] - 0.2) if len(group) else low[0] - 0.12


def _x_title(written, center, foot, room: float, key: tuple):
    word = keyed(text.lines_of(written, room, text.TITLE_SIZE, color=text.TITLE_COLOR),
                 "title", "x", *key)
    return word.move_to([center, foot - 0.18, 0], aligned_edge=UP)


def _y_title(written, center, side, room: float, key: tuple):
    word = keyed(text.lines_of(written, room, text.TITLE_SIZE, color=text.TITLE_COLOR),
                 "title", "y", *key)
    word.rotate(PI / 2)
    return word.move_to([side - 0.18, center, 0], aligned_edge=RIGHT)


def _reach(mobjects, low, high):
    """How far a frame's labels stand out past its axes: left, right,
    below, above."""
    boxes = [m for m in mobjects if m is not None and len(m.get_family()) and m.has_points()
             or m is not None and any(part.has_points() for part in m.get_family())]
    if not boxes:
        return np.zeros(4)
    left = min(m.get_left()[0] for m in boxes)
    right = max(m.get_right()[0] for m in boxes)
    bottom = min(m.get_bottom()[1] for m in boxes)
    top = max(m.get_top()[1] for m in boxes)
    return np.maximum([low[0] - left, right - high[0], low[1] - bottom, top - high[1]], 0.0)


LEGEND_ROWS = 14           # a longer legend goes on in another column


def _legend_block(legend: Legend):
    block = VGroup()
    if legend.title:
        block.add(keyed(text.lines_of(legend.title, 2.4, color=text.TITLE_COLOR),
                        "legend", "title", legend.title))
    for entry in legend.entries:
        if entry.mark == "dot":
            swatch = Dot(radius=0.07, fill_color=entry.color)
        elif entry.mark == "bar":
            swatch = polyline([[0, 0, 0], [0.2, 0, 0], [0.2, 0.2, 0], [0, 0.2, 0], [0, 0, 0]],
                              fill_color=entry.color, fill_opacity=BAR_OPACITY, stroke_width=0)
        elif entry.mark == "dash":
            swatch = dashed([[0, 0, 0], [0.34, 0, 0]], entry.color, 3)
        else:
            swatch = Line([0, 0, 0], [0.34, 0, 0], stroke_color=entry.color,
                          stroke_width=CURVE_WIDTH)
        word = text.lines_of(entry.written, 2.4, color=text.TICK_COLOR)
        word.next_to(swatch, RIGHT, buff=0.15)
        block.add(keyed(VGroup(swatch, word), "legend", entry.name))
    if len(legend.entries) <= LEGEND_ROWS:
        block.arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        return block
    entries = [m for m in block if m.key[1] != "title"]
    top, left = 0.0, 0.0
    if legend.title:
        block[0].move_to(ORIGIN, aligned_edge=UP + LEFT)
        top = block[0].get_bottom()[1] - 0.15
    pitch = max(m.get_height() for m in entries) + 0.15
    for start in range(0, len(entries), LEGEND_ROWS):
        column = entries[start:start + LEGEND_ROWS]
        for i, entry in enumerate(column):
            entry.move_to([left, top - i * pitch, 0], aligned_edge=UP + LEFT)
        left = max(m.get_right()[0] for m in column) + 0.3
    return block


def compose(sheet: Sheet, width: float, height: float) -> Plot:
    """The mobjects of a sheet, the frames sharing `width` by `height`
    and everything written outside them."""
    n_rows, n_cols = len(sheet.frames), max(len(row) for row in sheet.frames)
    gap = PANEL_GAP if sheet.shared else FRAME_GAP
    frame_width = (width - gap * (n_cols - 1)) / n_cols
    frame_height = (height - gap * (n_rows - 1)) / n_rows
    if frame_width <= 0.5 or frame_height <= 0.5:
        raise ValueError(
            f"{n_rows * n_cols} panels are too many for {width:g} by {height:g}: they need "
            f"width={np.ceil(max(width, n_cols * (0.9 + gap))):g}, "
            f"height={np.ceil(max(height, n_rows * (0.9 + gap))):g}, or keep a few of the "
            f"levels (data[data.g.isin([...])])")
    for row in sheet.frames:
        for frame in row:
            if frame is not None:
                frame.x.fit(_x_target(frame.x, frame_width))
                frame.y.fit(_target(frame_height))

    drawn = []
    for r, row in enumerate(sheet.frames):
        line = []
        for c, frame in enumerate(row):
            if frame is None:
                line.append(None)
                continue
            axes = keyed(PlotAxes(frame.x, frame.y, frame_width, frame_height),
                         "axes", *frame.key)
            pen = Pen(axes, frame)
            if frame.draw is not None:
                frame.draw(pen)
            panel = keyed(Panel(dict(pen.parts, axes=axes), pen.values), "panel", *frame.key)
            panel.shift(-axes.middle)
            line.append((frame, panel))
        drawn.append(line)

    written = _shared_labels(sheet, drawn, frame_width, frame_height) if sheet.shared \
        else _own_labels(sheet, drawn, frame_width, frame_height)
    panels = [cell[1] for line in drawn for cell in line if cell is not None]
    legend = _legend(sheet, panels, written)
    _headline(sheet, panels, written, legend)
    result = Plot(sheet.formula, panels, written, legend, sheet.fits, sheet.description)
    result.move_to(ORIGIN)
    return result


def _group_labels(x_numbers, y_numbers, x_titles, y_titles, strips):
    group = VGroup()
    if len(x_numbers):
        group.add(x_numbers)
    if len(y_numbers):
        group.add(y_numbers)
    group.add(*x_titles, *y_titles)
    if len(strips):
        group.add(strips)
    group.x_numbers, group.y_numbers = x_numbers, y_numbers
    group.x_title = x_titles[0] if x_titles else None
    group.y_title = y_titles[0] if y_titles else None
    group.strips = strips if len(strips) else None
    group.title = None
    return keyed(group, "labels")


def _shared_labels(sheet, drawn, width, height):
    """Panels in a grid: numbers on the outer axes, the two titles once,
    and a heading for each column and row."""
    pitch_x, pitch_y = width + PANEL_GAP, height + PANEL_GAP
    for r, line in enumerate(drawn):
        for c, (_, panel) in enumerate(line):
            panel.shift([c * pitch_x, -r * pitch_y, 0])
    x_numbers, y_numbers, strips = VGroup(), VGroup(), VGroup()
    last = len(drawn) - 1
    for c, (frame, panel) in enumerate(drawn[last]):
        x_numbers.add(*_x_numbers(panel, frame.x, frame.y, width, (c,)))
    for r, line in enumerate(drawn):
        frame, panel = line[0]
        y_numbers.add(*_y_numbers(panel, frame.y, frame.x, height, (r,)))
    first = drawn[0][0][0]
    low = _box(drawn[last][0][1].axes)[0]
    high = _box(drawn[0][-1][1].axes)[1]
    middle = 0.5 * (low + high)
    x_titles = [_x_title(first.x_title, middle[0], _below(x_numbers, low),
                         high[0] - low[0] + 1, ())] if first.x_title else []
    y_titles = [_y_title(first.y_title, middle[1], _before(y_numbers, low),
                         high[1] - low[1] + 0.6, ())] if first.y_title else []
    for c, (level, heading) in enumerate(sheet.columns):
        word = text.lines_of(heading, width + 0.8 * PANEL_GAP, color=text.TITLE_COLOR)
        top = _box(drawn[0][c][1].axes)[1]
        strips.add(keyed(word, "strip", "col", level).move_to(
            [top[0] - width / 2, top[1] + 0.2 - text.hang(word), 0], aligned_edge=DOWN))
    for r, (level, heading) in enumerate(sheet.rows):
        word = text.lines_of(heading, height + 0.8 * PANEL_GAP, color=text.TITLE_COLOR)
        word.rotate(-PI / 2)
        top = _box(drawn[r][-1][1].axes)[1]
        strips.add(keyed(word, "strip", "row", level).move_to(
            [top[0] + 0.15, top[1] - height / 2, 0], aligned_edge=LEFT))
    return _group_labels(x_numbers, y_numbers, x_titles, y_titles, strips)


def _own_labels(sheet, drawn, width, height):
    """Frames each with numbers and titles of its own, set apart by as
    much as those need."""
    alone = sum(cell is not None for line in drawn for cell in line) == 1
    pieces = {}
    for r, line in enumerate(drawn):
        for c, cell in enumerate(line):
            if cell is None:
                continue
            frame, panel = cell
            key = (0,) if alone and not frame.key else frame.key
            numbers = (_x_numbers(panel, frame.x, frame.y, width, key),
                       _y_numbers(panel, frame.y, frame.x, height, key))
            low, high = _box(panel.axes)
            x_title = (_x_title(frame.x_title, 0.0, _below(numbers[0], low), width + 0.5,
                                frame.key) if frame.x_title else None)
            y_title = (_y_title(frame.y_title, 0.0, _before(numbers[1], low), height + 0.4,
                                frame.key) if frame.y_title else None)
            heading = None
            if frame.heading:
                heading = keyed(text.lines_of(frame.heading, width + 0.5,
                                              color=text.TITLE_COLOR), "strip", *frame.key)
                heading.move_to([0, high[1] + 0.2 - text.hang(heading), 0], aligned_edge=DOWN)
            words = [*numbers, x_title, y_title, heading, panel.notes, panel.gaps]
            pieces[r, c] = (panel, numbers, x_title, y_title, heading,
                            _reach([m for m in words if m is not None and len(m)], low, high))
    n_rows, n_cols = len(drawn), max(len(line) for line in drawn)
    column = lambda c, side: max((p[5][side] for (_, at), p in pieces.items() if at == c),
                                 default=0.0)
    row = lambda r, side: max((p[5][side] for (at, _), p in pieces.items() if at == r),
                              default=0.0)
    lefts, tops = [0.0], [0.0]
    for c in range(1, n_cols):
        lefts.append(lefts[-1] + width + column(c - 1, 1) + column(c, 0) + 0.35)
    for r in range(1, n_rows):
        tops.append(tops[-1] - height - row(r - 1, 2) - row(r, 3) - 0.35)
    x_numbers, y_numbers, strips = VGroup(), VGroup(), VGroup()
    x_titles, y_titles = [], []
    for (r, c), (panel, numbers, x_title, y_title, heading, _) in pieces.items():
        for part in (panel, *numbers, x_title, y_title, heading):
            if part is not None and (part is panel or len(part)):
                part.shift([lefts[c], tops[r], 0])
        x_numbers.add(*numbers[0])
        y_numbers.add(*numbers[1])
        x_titles += [x_title] if x_title is not None else []
        y_titles += [y_title] if y_title is not None else []
        if heading is not None:
            strips.add(heading)
    return _group_labels(x_numbers, y_numbers, x_titles, y_titles, strips)


def _legend(sheet, panels, written):
    blocks = [_legend_block(legend) for legend in sheet.legends if legend.entries]
    if not blocks:
        return None
    group = VGroup(*blocks) if len(blocks) > 1 else blocks[0]
    if len(blocks) > 1:
        group.arrange(DOWN, aligned_edge=LEFT, buff=0.35)
    # Beside everything drawn so far, level with the top of the axes
    right = max([written.get_right()[0]] + [panel.get_right()[0] for panel in panels])
    top = max(_box(panel.axes)[1][1] for panel in panels)
    group.move_to([right + 0.4, top, 0], aligned_edge=UP + LEFT)
    return keyed(group, "legend")


def _headline(sheet, panels, written, legend):
    """The plot's own title, and a line under it, over the axes."""
    if not (sheet.title or sheet.subtitle):
        return
    lows, highs = zip(*(_box(panel.axes) for panel in panels))
    left, right = min(p[0] for p in lows), max(p[0] for p in highs)
    top = max([written.get_top()[1]] + [p[1] for p in highs]
              + [panel.get_top()[1] for panel in panels])
    room = right - left + 1.2
    words = VGroup()
    if sheet.title:
        words.add(keyed(text.lines_of(sheet.title, room, text.HEADING_SIZE,
                                      color=text.TITLE_COLOR), "title", "plot"))
    if sheet.subtitle:
        words.add(keyed(text.lines_of(sheet.subtitle, room, color=text.TICK_COLOR),
                        "title", "under"))
    words.arrange(DOWN, buff=0.14)
    words.move_to([0.5 * (left + right), top + 0.22, 0], aligned_edge=DOWN)
    written.add(*words)
    written.title = words
